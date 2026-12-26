"""Software-grade online update checker, file-level incremental patcher, and EXE self-updater."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import copy
from dataclasses import dataclass, field
import hashlib
import ipaddress
import json
import logging
import os
from pathlib import Path, PurePosixPath
import shutil
import ssl
import subprocess
import sys
import tempfile
from threading import Lock
import time
from typing import Callable
import urllib.error
from urllib.parse import urlsplit
import urllib.request
import uuid
import zipfile

from launcher.release_manifest import REQUIRED_MODEL_FILES

APP_VERSION = "1.3.10-bugfixed-2"
APP_BUILD = 2026122701
GITHUB_REPO = "guhechudaisuki/-Voice-Extractor"
DEFAULT_MANIFEST_URLS: tuple[str, ...] = (
    f"https://github.com/{GITHUB_REPO}/releases/latest/download/update_manifest.json",
    f"https://raw.githubusercontent.com/{GITHUB_REPO}/main/launcher/update_manifest.json",
)


def _build_ssl_context() -> ssl.SSLContext | None:
    try:
        return ssl.create_default_context()
    except Exception:
        return None


_SSL_CONTEXT = _build_ssl_context()


def _normalized_proxies(proxies: dict) -> dict:
    normalized = proxies.copy()
    for protocol, proxy in proxies.items():
        if not proxy.lower().startswith("https://"):
            continue
        endpoint = urlsplit(proxy)
        host = endpoint.hostname or ""
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = host.lower() == "localhost"
        if loopback:
            normalized[protocol] = endpoint._replace(scheme="http").geturl()
    return normalized


def _urlopen(req: urllib.request.Request, timeout: float):
    if not req.has_header("Connection"):
        req.add_header("Connection", "close")
    proxies = urllib.request.getproxies()
    normalized = _normalized_proxies(proxies)
    open_request = urllib.request.urlopen
    options = {}
    if normalized != proxies:
        open_request = urllib.request.build_opener(
            urllib.request.ProxyHandler(normalized), urllib.request.HTTPSHandler(context=_SSL_CONTEXT),
        ).open
    elif req.type == "https" and _SSL_CONTEXT is not None:
        options["context"] = _SSL_CONTEXT
    deadline = time.monotonic() + timeout
    for attempts_left in (2, 1):
        try:
            # ProxyHandler mutates the request's CONNECT target. Retry a fresh copy.
            remaining = max(0.001, deadline - time.monotonic())
            return open_request(copy(req), timeout=remaining / attempts_left, **options)
        except urllib.error.HTTPError:
            raise
        except OSError:
            if attempts_left == 1:
                raise


def _use_curl(url: str, error: OSError) -> bool:
    if os.name != "nt" or urlsplit(url).scheme != "https" or isinstance(error, urllib.error.HTTPError):
        return False
    reason = error.reason if isinstance(error, urllib.error.URLError) else error
    return isinstance(reason, (ssl.SSLError, ConnectionError, TimeoutError)) or (
        isinstance(reason, OSError) and (reason.errno is not None or str(reason).startswith("Tunnel connection failed"))
    )


def _curl_command(url: str, timeout: float, headers: dict) -> list[str]:
    curl = shutil.which("curl.exe") or str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "curl.exe")
    args = [curl, "--disable", "-fsSL", "--connect-timeout", str(timeout), "--max-time", str(timeout),
            "--proto", "=https", "--proto-redir", "=https"]
    target = urlsplit(url)
    proxies = _normalized_proxies(urllib.request.getproxies())
    proxy = proxies.get(target.scheme) or proxies.get("all")
    if urllib.request.proxy_bypass(target.netloc):
        args.extend(["--noproxy", "*"])
    elif proxy:
        args.extend(["--proxy", proxy])
    for name, value in headers.items():
        args.extend(["-H", f"{name}: {value}"])
    return [*args, "--", url]


def _curl_fetch_bytes(url: str, timeout: float, headers: dict) -> bytes:
    result = subprocess.run(_curl_command(url, timeout, headers), capture_output=True,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode:
        raise OSError(f"curl 下载失败（退出码 {result.returncode}）")
    return result.stdout


def _write_download(stream, dest: Path, reporter) -> str:
    digest = hashlib.sha256()
    with dest.open("wb") as out:
        for block in iter(lambda: stream.read(256 * 1024), b""):
            out.write(block)
            digest.update(block)
            if reporter is not None:
                reporter(len(block))
    return digest.hexdigest()


def _curl_download_file(url: str, dest: Path, timeout: float, reporter) -> str:
    headers = {"User-Agent": f"VoiceExtractor/{APP_VERSION}", "Connection": "close"}
    with subprocess.Popen(_curl_command(url, timeout, headers), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          creationflags=subprocess.CREATE_NO_WINDOW) as process:
        try:
            digest = _write_download(process.stdout, dest, reporter)
            if process.wait() != 0:
                raise OSError(f"curl 下载失败（退出码 {process.returncode}）")
            return digest
        finally:
            if process.poll() is None:
                process.kill()

# Directories inside resource/ owned by user environment/models/caches — never touched by file-removal sync.
PROTECTED_RESOURCE_PREFIXES: tuple[str, ...] = (
    "python/",
    "python_packages/",
    "model/",
    "cache/",
    "temp/",
    "runtime/",
)
PROTECTED_RESOURCE_FILES: frozenset[str] = frozenset(
    {
        "program_manifest.json",
        "update_state.json",
        "voice_extractor_settings.json",
        "voice_extractor_installation.json",
    }
)
SKIP_MANIFEST_SYNC_FILES: frozenset[str] = frozenset(
    {
        "launcher/release_manifest.py",
        "launcher/update_manifest.json",
    }
)


@dataclass(frozen=True)
class FileDelta:
    path: str
    sha256: str
    size: int
    url: str
    in_patch: bool = False
    action: str = "modify"


@dataclass(frozen=True)
class ExeDelta:
    version: str
    build: int
    url: str
    sha256: str
    size: int


@dataclass(frozen=True)
class RuntimeMigrationDelta:
    from_profile: str
    to_profile: str
    from_label: str
    to_label: str
    reason: str
    gpu_name: str = ""
    compute_cap: str = ""
    driver_warning: str = ""
    estimated_bytes: int = 0
    archive_url: str = ""
    archive_sha256: str = ""
    archive_size: int = 0


@dataclass
class UpdatePlan:
    current_version: str
    current_build: int
    remote_version: str
    remote_build: int
    published_at: str = ""
    commit: str = ""
    changelog: list[str] = field(default_factory=list)
    changed_files: list[FileDelta] = field(default_factory=list)
    removed_files: list[str] = field(default_factory=list)
    exe_update: ExeDelta | None = None
    patch_archive: dict | None = None
    use_patch_archive: bool = False
    manifest: dict = field(default_factory=dict)
    runtime_compat: dict = field(default_factory=dict)
    runtime_migration: RuntimeMigrationDelta | None = None
    case_renames: list[tuple[str, str]] = field(default_factory=list)

    @property
    def is_newer_version(self) -> bool:
        return self.remote_build > self.current_build

    @property
    def has_code_update(self) -> bool:
        return bool(self.is_newer_version or self.changed_files or self.removed_files
                    or self.case_renames or self.exe_update)

    @property
    def has_update(self) -> bool:
        return self.has_code_update or (self.runtime_migration is not None and not self.runtime_migration.driver_warning)

    @property
    def runtime_download_bytes(self) -> int:
        if self.runtime_migration is None:
            return 0
        return self.runtime_migration.archive_size or self.runtime_migration.estimated_bytes

    @property
    def download_bytes(self) -> int:
        total = 0
        if self.use_patch_archive and self.patch_archive:
            total += int(self.patch_archive.get("size") or 0)
            total += sum(f.size for f in self.changed_files if not f.in_patch)
        else:
            total += sum(f.size for f in self.changed_files)
        if self.exe_update is not None:
            total += self.exe_update.size
        return total


def format_bytes(num_bytes: int | float) -> str:
    val = float(max(0, num_bytes))
    if val < 1024:
        return f"{int(val)} B"
    if val < 1024 * 1024:
        return f"{val / 1024:.1f} KB"
    return f"{val / (1024 * 1024):.2f} MB"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resource_key(rel: str) -> str:
    return rel.replace("\\", "/").casefold()


def _syncable_resource(rel: str) -> bool:
    key = _resource_key(rel)
    return (key not in SKIP_MANIFEST_SYNC_FILES and key not in PROTECTED_RESOURCE_FILES
            and not key.startswith(PROTECTED_RESOURCE_PREFIXES))


def _is_safe_rel_path(rel: str) -> bool:
    if not rel or "\\" in rel or ":" in rel or "\0" in rel:
        return False
    pure = PurePosixPath(rel)
    if pure.is_absolute() or not pure.parts:
        return False
    return not any(p in {"", ".", ".."} for p in rel.split("/"))


def _is_within_root(path: Path, root: Path) -> bool:
    try:
        return path.resolve().is_relative_to(root.resolve())
    except (OSError, ValueError):
        return False


def update_state_path(install_root: Path) -> Path:
    return install_root / "resource" / "update_state.json"


def _read_json_dict(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def load_update_state(install_root: Path) -> dict:
    return _read_json_dict(update_state_path(install_root))


def save_update_state(install_root: Path, state: dict) -> Path:
    return _save_json(update_state_path(install_root), state)


def _save_json(path: Path, state: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(state, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return path


def cleanup_old_exe_backups(install_root: Path) -> int:
    """Remove leftover prev_VoiceExtractor_*.bak files from previous self-updates."""
    removed = 0
    for folder in (install_root / "resource" / "temp", install_root):
        if not folder.is_dir():
            continue
        for item in folder.glob("prev_VoiceExtractor_*.bak"):
            try:
                item.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
    return removed


def _safe_int(value: object, default: int = 0) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def local_version_info(install_root: Path) -> dict[str, object]:
    state = load_update_state(install_root)
    state_build = _safe_int(state.get("build"), 0)
    if state_build >= APP_BUILD and state.get("version"):
        return {
            "version": str(state["version"]),
            "build": state_build,
            "updated_at": str(state.get("updated_at") or ""),
            "last_checked_at": str(state.get("last_checked_at") or ""),
        }
    return {
        "version": APP_VERSION,
        "build": APP_BUILD,
        "updated_at": str(state.get("updated_at") or ""),
        "last_checked_at": str(state.get("last_checked_at") or ""),
    }


def validate_manifest(data: object) -> dict:
    if not isinstance(data, dict):
        raise ValueError("更新清单格式无效")
    version = str(data.get("version") or "").strip()
    build = int(data.get("build") or 0)
    files = data.get("files")
    if not version or build <= 0 or not isinstance(files, dict) or not files:
        raise ValueError("更新清单缺少版本号或文件校验表")
    for rel, meta in files.items():
        if not _is_safe_rel_path(str(rel)) or not isinstance(meta, dict):
            raise ValueError(f"更新清单包含非法路径：{rel}")
        digest = str(meta.get("sha256") or "").lower()
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"更新清单文件校验值无效：{rel}")
    return data


def fetch_remote_manifest(urls: tuple[str, ...] = DEFAULT_MANIFEST_URLS, timeout: float = 8.0) -> dict:
    """Fetch and validate remote update_manifest.json, using primary Release channel first with fallback."""
    errors: list[str] = []
    cache_buster = f"t={int(time.time())}"
    for raw_url in urls:
        sep = "&" if "?" in raw_url else "?"
        url = f"{raw_url}{sep}{cache_buster}"
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": f"VoiceExtractor/{APP_VERSION}",
                "Accept": "application/json",
                "Cache-Control": "no-cache",
            },
        )
        deadline = time.monotonic() + timeout
        # Share the per-URL budget between two urllib attempts and native curl.
        open_timeout = timeout * 2 / 3 if os.name == "nt" and req.type == "https" else timeout
        try:
            try:
                with _urlopen(req, timeout=open_timeout) as resp:
                    raw = resp.read()
            except OSError as exc:
                if not _use_curl(url, exc):
                    raise
                raw = _curl_fetch_bytes(url, max(0.1, deadline - time.monotonic()), dict(req.header_items()))
            payload = validate_manifest(json.loads(raw.decode("utf-8")))
            payload["_source_url"] = raw_url
            return payload
        except Exception as exc:
            errors.append(f"{raw_url}: {exc}")
    detail = errors[0] if errors else "未知网络错误"
    raise RuntimeError(f"无法连接更新服务器，请检查网络后重试（{detail}）")


def _stat_cache_key(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        return path.as_posix()


def _cached_local_sha256(path: Path, root: Path, stat_cache: dict[str, list]) -> tuple[str | None, str]:
    rel_key = _stat_cache_key(path, root)
    if not path.is_file():
        return None, rel_key
    st = path.stat()
    cached = stat_cache.get(rel_key)
    if cached is None:
        cached = stat_cache.get(path.as_posix())
    if (
        isinstance(cached, list)
        and len(cached) == 3
        and cached[0] == st.st_size
        and cached[1] == st.st_mtime_ns
        and isinstance(cached[2], str)
        and len(cached[2]) == 64
    ):
        stat_cache[rel_key] = cached
        return cached[2], rel_key
    digest = sha256_file(path)
    stat_cache[rel_key] = [st.st_size, st.st_mtime_ns, digest]
    return digest, rel_key


def runtime_archive_for(manifest: dict, profile: str) -> dict:
    archives = manifest.get("runtime_archives")
    archive = archives.get(profile) if isinstance(archives, dict) else None
    if not isinstance(archive, dict):
        return {}
    return {
        "url": str(archive.get("url") or "").strip(),
        "sha256": str(archive.get("sha256") or "").strip().lower(),
        "size": max(0, _safe_int(archive.get("size"))),
    }


def _runtime_migration(compat: dict, manifest: dict) -> RuntimeMigrationDelta | None:
    if not compat.get("mismatch"):
        return None
    target = compat["recommended_profile"]
    archive = runtime_archive_for(manifest, target)
    nvidia = compat.get("nvidia") or {}
    return RuntimeMigrationDelta(
        from_profile=str(compat.get("installed_profile") or ""),
        to_profile=target,
        from_label=str(compat.get("installed_label") or ""),
        to_label=str(compat.get("recommended_label") or target),
        reason=str(compat.get("recommendation_reason") or ""),
        gpu_name=str(nvidia.get("primary_gpu") or nvidia.get("gpu_name") or ""),
        compute_cap=str(nvidia.get("max_compute_cap") or nvidia.get("compute_cap") or ""),
        driver_warning=str(compat.get("driver_warning") or ""),
        estimated_bytes=max(0, _safe_int(compat.get("estimated_download_mb"))) * 1024 * 1024,
        archive_url=archive.get("url", ""),
        archive_sha256=archive.get("sha256", ""),
        archive_size=archive.get("size", 0),
    )


def compute_update_plan(
    install_root: Path,
    manifest: dict,
    *,
    include_exe: bool | None = None,
    allow_repair: bool = False,
) -> UpdatePlan:
    """Compute exact file-level delta between local installation and remote manifest."""
    validate_manifest(manifest)
    root = install_root.resolve()
    if not getattr(sys, "frozen", False) and (root / ".git").exists() and not (root / "resource").is_dir():
        raise RuntimeError("当前运行在 Git 源码仓库目录下，请直接使用 git pull 更新代码。")
    resource = root / "resource"
    info = local_version_info(root)
    cur_ver = str(info["version"])
    cur_build = _safe_int(info["build"], APP_BUILD)
    rem_ver = str(manifest["version"])
    rem_build = _safe_int(manifest["build"], 0)

    state = load_update_state(root)
    raw_sc = state.get("stat_cache")
    old_stat_cache: dict[str, list] = dict(raw_sc) if isinstance(raw_sc, dict) else {}

    def save_check(stat_cache: dict[str, list]) -> None:
        try:
            save_update_state(
                root,
                {
                    **state,
                    "version": cur_ver,
                    "build": cur_build,
                    "stat_cache": stat_cache,
                    "last_checked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
            )
        except OSError:
            pass

    patch_meta = manifest.get("patch_archive") if isinstance(manifest.get("patch_archive"), dict) else None
    plan = UpdatePlan(
        current_version=cur_ver,
        current_build=cur_build,
        remote_version=rem_ver,
        remote_build=rem_build,
        published_at=str(manifest.get("published_at") or ""),
        commit=str(manifest.get("commit") or ""),
        changelog=[str(x) for x in (manifest.get("changelog") or ()) if str(x).strip()],
        patch_archive=patch_meta,
        manifest=manifest,
    )
    try:
        from launcher.runtime_profile import inspect_installed_runtime

        plan.runtime_compat = inspect_installed_runtime(root)
        plan.runtime_migration = _runtime_migration(plan.runtime_compat, manifest)
    except Exception:
        logging.getLogger(__name__).warning("检测运行库兼容性失败，继续检查程序更新", exc_info=True)
    if rem_build < cur_build:
        save_check(old_stat_cache)
        return plan

    update_resources = plan.is_newer_version or allow_repair
    partial_install = (update_resources and not allow_repair and
                       _read_json_dict(resource / "voice_extractor_installation.json").get("partial_install") is True)
    active_stat_cache: dict[str, list] = {}
    raw_base = str(manifest.get("raw_base_url") or "").rstrip("/")
    remote_files: dict[str, dict] = manifest["files"]
    previous = {}
    if update_resources:
        installed = _read_json_dict(resource / "program_manifest.json")
        for files in (installed.get("files"), state.get("tracked_files")):
            if isinstance(files, list):
                for old_rel in files:
                    if isinstance(old_rel, str) and _is_safe_rel_path(old_rel) and _syncable_resource(old_rel):
                        previous[_resource_key(old_rel)] = old_rel

    for rel, meta in sorted(remote_files.items()):
        if not _syncable_resource(rel):
            continue
        expected_sha = str(meta["sha256"]).lower()
        size = _safe_int(meta.get("size"), 0)
        file_url = str(meta.get("url") or "").strip()
        if not file_url and raw_base:
            file_url = f"{raw_base}/{rel}"
        in_patch = bool(meta.get("in_patch", False))
        # Casing and content are independent: unchanged files need no download.
        old_rel = previous.pop(_resource_key(rel), None)
        rename = old_rel is not None and old_rel != rel and (resource / old_rel).is_file()
        if rename:
            plan.case_renames.append((old_rel, rel))
        local_file = resource / (old_rel if rename else rel)
        local_sha, rel_key = _cached_local_sha256(local_file, root, old_stat_cache)
        if partial_install and local_sha is None and rel in REQUIRED_MODEL_FILES:
            continue
        if local_sha is not None and rel_key in old_stat_cache:
            active_stat_cache[rel_key] = old_stat_cache[rel_key]
        if update_resources and local_sha != expected_sha:
            if not rename and not file_url and not (in_patch and manifest.get("patch_archive")):
                continue
            plan.changed_files.append(
                FileDelta(
                    path=rel,
                    sha256=expected_sha,
                    size=size,
                    url=file_url,
                    in_patch=in_patch,
                    action="modify" if local_sha is not None else "add",
                )
            )

    for old_rel in sorted(previous.values()):
        if (resource / old_rel).is_file():
            plan.removed_files.append(old_rel)

    # Check EXE shell delta (including repairing deferred/unswapped EXE at target build)
    exe_path = root / "VoiceExtractor.exe"
    check_exe = (getattr(sys, "frozen", False) or exe_path.is_file()) if include_exe is None else include_exe
    exe_meta = manifest.get("exe")
    if check_exe and isinstance(exe_meta, dict) and exe_meta.get("url") and exe_meta.get("sha256"):
        expected_exe_sha = str(exe_meta["sha256"]).lower()
        exe_build = _safe_int(exe_meta.get("build"), rem_build)
        # A deferred swap can leave the old shell at the target build. Don't reuse its cached hash.
        local_exe_sha = None
        if exe_path.is_file():
            st_exe = exe_path.stat()
            local_exe_sha = sha256_file(exe_path)
            active_stat_cache[_stat_cache_key(exe_path, root)] = [st_exe.st_size, st_exe.st_mtime_ns, local_exe_sha]
        if local_exe_sha != expected_exe_sha and (
            exe_build > cur_build
            or (rem_build == cur_build and local_exe_sha is not None)
            or (exe_build == cur_build and (state.get("pending_exe") or allow_repair))
        ):
            plan.exe_update = ExeDelta(
                version=str(exe_meta.get("version") or rem_ver),
                build=exe_build,
                url=str(exe_meta["url"]),
                sha256=expected_exe_sha,
                size=_safe_int(exe_meta.get("size"), 0),
            )

    patchable = [f for f in plan.changed_files if f.in_patch]
    if patch_meta and patch_meta.get("url") and patch_meta.get("sha256") and patchable:
        patch_size = _safe_int(patch_meta.get("size"), 0)
        raw_sum = sum(f.size for f in patchable)
        if len(patchable) >= 8 or (patch_size > 0 and raw_sum >= patch_size * 0.75) or any(not f.url for f in patchable):
            plan.use_patch_archive = True

    # Persist pruned portable stat_cache & last_checked_at
    save_check(active_stat_cache)
    return plan


class _ChecksumMismatchError(RuntimeError):
    """Raised when downloaded bytes fail SHA-256 verification (never retried or masked)."""


def _download_verified(
    url: str,
    destination: Path,
    expected_sha256: str,
    on_chunk: Callable[[int], None] | None = None,
    timeout: float = 60.0,
    retries: int = 2,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_suffix(destination.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": f"VoiceExtractor/{APP_VERSION}"})
            try:
                response = _urlopen(req, timeout=timeout)
            except OSError as exc:
                if not _use_curl(url, exc):
                    raise
                actual = _curl_download_file(url, part, timeout, on_chunk)
            else:
                with response as resp:
                    actual = _write_download(resp, part, on_chunk)
            if expected_sha256 and actual != expected_sha256.lower():
                raise _ChecksumMismatchError(
                    f"文件 SHA-256 校验失败：{destination.name}（期望 {expected_sha256[:12]}…，实际 {actual[:12]}…）"
                )
            part.replace(destination)
            return
        except _ChecksumMismatchError:
            part.unlink(missing_ok=True)
            raise
        except Exception as err:
            part.unlink(missing_ok=True)
            last_err = err
            if attempt + 1 < max(1, retries):
                time.sleep(0.6 * (attempt + 1))
    assert last_err is not None
    raise last_err


def _stage_from_patch_archive(
    patch_archive: dict,
    deltas: list[FileDelta],
    stage_dir: Path,
    staged_files_root: Path,
    add_bytes: Callable[[int, str], None],
    report: Callable[[float, str], None],
) -> None:
    patch_url = str(patch_archive["url"])
    patch_sha = str(patch_archive["sha256"]).lower()
    patch_zip = stage_dir / "patch.zip"
    report(0.08, f"正在下载增量补丁包（{format_bytes(int(patch_archive.get('size') or 0))}）……")
    _download_verified(
        patch_url,
        patch_zip,
        patch_sha,
        on_chunk=lambda n: add_bytes(n, "正在下载增量补丁包……"),
        timeout=90.0,
        retries=3,
    )
    needed_in_patch = {f.path: f for f in deltas if f.in_patch}
    with zipfile.ZipFile(patch_zip, "r") as zf:
        names = set(zf.namelist())
        for rel_path, delta in needed_in_patch.items():
            if rel_path not in names:
                continue
            dest = (staged_files_root / rel_path).resolve()
            if not _is_within_root(dest, staged_files_root):
                raise RuntimeError(f"补丁路径越界：{rel_path}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            data = zf.read(rel_path)
            if hashlib.sha256(data).hexdigest().lower() != delta.sha256:
                raise _ChecksumMismatchError(f"补丁内文件校验不匹配：{rel_path}")
            dest.write_bytes(data)


def apply_update_plan(
    install_root: Path,
    plan: UpdatePlan,
    reporter: Callable[[float, str], None] | None = None,
    *,
    apply_runtime_migration: bool = False,
) -> dict[str, object]:
    raw_report = reporter or (lambda _p, _m: None)
    last_progress = 0.0
    progress_lock = Lock()

    def report(value: float, message: str) -> None:
        nonlocal last_progress
        with progress_lock:
            last_progress = max(last_progress, min(1.0, max(0.0, float(value))))
            raw_report(last_progress, message)

    root = install_root.resolve()
    migration = plan.runtime_migration if apply_runtime_migration else None
    if migration is not None:
        if migration.driver_warning:
            raise RuntimeError(migration.driver_warning)
        from launcher.desktop_bootstrap import stage_and_switch_runtime

    if plan.has_code_update:
        code_report = report if migration is None else lambda value, message: report(value * 0.25, message)
        result = _apply_code_update(root, plan, code_report)
    else:
        result = {"version": plan.current_version, "build": plan.current_build,
                  "updated_files": 0, "removed_files": 0, "exe_updated": False}
    if migration is None:
        return result

    start = 0.25 if plan.has_code_update else 0.02

    def sub_report(value: float, message: str) -> None:
        report(start + (0.98 - start) * value, message)

    archive_meta = None
    if migration.archive_url and migration.archive_sha256:
        archive_meta = {"url": migration.archive_url, "sha256": migration.archive_sha256,
                        "size": migration.archive_size}
    sub_report(0.0, f"正在切换运行库至 {migration.to_label}……")
    mig_res = stage_and_switch_runtime(root, migration.to_profile, sub_report, archive_meta=archive_meta)
    save_update_state(root, {**load_update_state(root), "runtime_profile": migration.to_profile})
    report(1.0, f"运行库已切换至 {migration.to_label}！")
    return {**result, "runtime_migrated": True, "runtime_profile": migration.to_profile,
            "runtime_method": mig_res.get("method", "")}


def _rename_resource_case(resource: Path, renames: list[tuple[str, str]], moves: list[tuple[Path, Path]]) -> None:
    # Rename shared package directories once, before their children. Resolving the
    # destination on Windows would replace the requested spelling with the old one.
    renamed = set()
    for old_rel, new_rel in renames:
        if (not _is_safe_rel_path(old_rel) or not _is_safe_rel_path(new_rel)
                or _resource_key(old_rel) != _resource_key(new_rel) or not _syncable_resource(old_rel)):
            raise RuntimeError(f"非法大小写改名：{old_rel} -> {new_rel}")
        parent = resource
        for old, new in zip(old_rel.split("/"), new_rel.split("/")):
            src, dst = parent / old, parent / new
            parent = dst
            if old == new or dst in renamed:
                continue
            renamed.add(dst)
            if not _is_within_root(src, resource) or not _is_within_root(dst, resource):
                raise RuntimeError(f"改名路径越界：{old_rel}")
            if os.path.lexists(dst) and (os.name != "nt" or not src.samefile(dst)):
                raise FileExistsError(f"改名目标已存在：{dst}")
            tmp = src.with_name(f".update_case_{uuid.uuid4().hex}")
            src.rename(tmp)
            moves.append((src, tmp))
            tmp.rename(dst)
            moves.append((tmp, dst))


def _apply_code_update(root: Path, plan: UpdatePlan, report: Callable[[float, str], None]) -> dict[str, object]:
    """Download, verify SHA-256 in staging, and atomically commit an incremental update with rollback."""
    resource = root / "resource"
    temp_root = resource / "temp"
    temp_root.mkdir(parents=True, exist_ok=True)

    total_expected = max(1, plan.download_bytes)
    downloaded_bytes = 0

    def add_bytes(n: int, label: str) -> None:
        nonlocal downloaded_bytes
        downloaded_bytes += n
        frac = min(0.88, 0.05 + 0.83 * min(1.0, downloaded_bytes / total_expected))
        report(frac, label)

    with tempfile.TemporaryDirectory(prefix="update_stage_", dir=temp_root) as stage_str:
        stage_dir = Path(stage_str)
        staged_files_root = stage_dir / "files"
        staged_files_root.mkdir(parents=True, exist_ok=True)
        backup_root = stage_dir / "backup"
        backup_root.mkdir(parents=True, exist_ok=True)

        direct_deltas = list(plan.changed_files)
        can_use_patch = bool(
            plan.patch_archive
            and plan.patch_archive.get("url")
            and plan.patch_archive.get("sha256")
            and any(f.in_patch for f in direct_deltas)
        )

        # 1. Primary Patch ZIP fast-path when selected
        if plan.use_patch_archive and can_use_patch and plan.patch_archive is not None:
            try:
                _stage_from_patch_archive(
                    plan.patch_archive,
                    direct_deltas,
                    stage_dir,
                    staged_files_root,
                    add_bytes,
                    report,
                )
                direct_deltas = [f for f in plan.changed_files if not (staged_files_root / f.path).is_file()]
            except _ChecksumMismatchError:
                raise
            except Exception:
                direct_deltas = [f for f in plan.changed_files if not (staged_files_root / f.path).is_file()]

        # 2. Parallel per-file incremental download & SHA-256 verification (with automatic patch.zip fallback if raw host is blocked)
        if direct_deltas:
            missing_url = [f.path for f in direct_deltas if not f.url]
            if missing_url and not can_use_patch:
                raise RuntimeError(f"缺少增量文件下载地址：{missing_url[0]}")
            completed_count = 0
            total_files = len(direct_deltas)

            def fetch_one(delta: FileDelta) -> str:
                dest = (staged_files_root / delta.path).resolve()
                if not _is_within_root(dest, staged_files_root):
                    raise RuntimeError(f"非法更新路径：{delta.path}")
                _download_verified(
                    delta.url,
                    dest,
                    delta.sha256,
                    on_chunk=lambda n: add_bytes(n, f"正在增量下载 ({completed_count + 1}/{total_files})：{delta.path}"),
                    timeout=15.0,
                    retries=1 if (can_use_patch and delta.in_patch) else 2,
                )
                return delta.path

            try:
                if missing_url:
                    raise urllib.error.URLError(f"Missing direct URL for {missing_url[0]}")
                with ThreadPoolExecutor(max_workers=min(4, len(direct_deltas))) as pool:
                    futures = {pool.submit(fetch_one, d): d for d in direct_deltas}
                    for fut in as_completed(futures):
                        done_path = fut.result()
                        completed_count += 1
                        report(
                            min(0.88, 0.10 + 0.78 * (completed_count / total_files)),
                            f"已校验 ({completed_count}/{total_files})：{done_path}",
                        )
            except _ChecksumMismatchError:
                raise
            except Exception as direct_err:
                remaining = [f for f in plan.changed_files if not (staged_files_root / f.path).is_file()]
                if can_use_patch and plan.patch_archive is not None and all(f.in_patch for f in remaining):
                    _stage_from_patch_archive(
                        plan.patch_archive,
                        remaining,
                        stage_dir,
                        staged_files_root,
                        add_bytes,
                        report,
                    )
                    still_missing = [f.path for f in plan.changed_files if not (staged_files_root / f.path).is_file()]
                    if still_missing:
                        raise RuntimeError(f"增量补丁缺少文件：{still_missing[0]}") from direct_err
                else:
                    raise

        # 3. Optional EXE Shell download & SHA-256 verification
        staged_exe: Path | None = None
        if plan.exe_update is not None:
            staged_exe = stage_dir / "VoiceExtractor.new.exe"
            report(0.86, f"正在下载新版主程序外壳（{format_bytes(plan.exe_update.size)}）……")
            _download_verified(
                plan.exe_update.url,
                staged_exe,
                plan.exe_update.sha256,
                on_chunk=lambda n: add_bytes(n, "正在下载新版主程序外壳……"),
                timeout=120.0,
                retries=3,
            )

        # 4. Atomic Commit into resource/ with rollback protection
        report(0.92, "全部文件 SHA-256 校验通过，正在原子替换更新……")
        replaced_records: list[tuple[Path, Path | None]] = []
        case_moves: list[tuple[Path, Path]] = []

        def backup(dst: Path) -> None:
            bak = None
            if dst.is_file():
                bak = backup_root / dst.relative_to(root)
                bak.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dst, bak)
            replaced_records.append((dst, bak))

        try:
            _rename_resource_case(resource, plan.case_renames, case_moves)
            for delta in plan.changed_files:
                src = staged_files_root / delta.path
                dst = resource / delta.path
                if not _is_within_root(dst, resource):
                    raise RuntimeError(f"目标路径越界：{delta.path}")
                dst.parent.mkdir(parents=True, exist_ok=True)
                backup(dst)
                os.replace(src, dst)

            retained = {_resource_key(rel) for rel in plan.manifest["files"]}
            for rem_rel in plan.removed_files:
                if _resource_key(rem_rel) in retained:
                    continue
                rem_target = (resource / rem_rel).resolve()
                if _is_within_root(rem_target, resource) and rem_target.is_file():
                    backup(rem_target)
                    rem_target.unlink(missing_ok=True)

            exe_swapped = False
            pending_exe_rel: str | None = None
            if staged_exe is not None and staged_exe.is_file():
                live_exe = root / "VoiceExtractor.exe"
                if live_exe.exists():
                    old_bak = temp_root / f"prev_VoiceExtractor_{time.time_ns()}.bak"
                    try:
                        os.replace(live_exe, old_bak)
                    except OSError:
                        # Stage next to temp for deferred swap on restart if OS locked rename
                        deferred = temp_root / "VoiceExtractor.pending.exe"
                        backup(deferred)
                        os.replace(staged_exe, deferred)
                        pending_exe_rel = "resource/temp/VoiceExtractor.pending.exe"
                    else:
                        replaced_records.append((live_exe, old_bak))
                        os.replace(staged_exe, live_exe)
                        exe_swapped = True
                else:
                    os.replace(staged_exe, live_exe)
                    replaced_records.append((live_exe, None))
                    exe_swapped = True

            _commit_update_metadata(root, plan, exe_swapped, pending_exe_rel, backup)
        except BaseException as error:
            # Rollback any partial file mutations
            failures = []
            for dst, bak in reversed(replaced_records):
                try:
                    if bak is not None and bak.is_file():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(bak, dst)
                    elif bak is None and dst.is_file():
                        dst.unlink(missing_ok=True)
                except OSError as exc:
                    # A locked destination may have rejected both the original swap
                    # and the restore while retaining its original contents.
                    if bak is not None and dst.is_file() and bak.is_file():
                        try:
                            if sha256_file(dst) == sha256_file(bak):
                                continue
                        except OSError as check_error:
                            exc = check_error
                    failures.append(f"{dst} ({exc})")
            # Content backups use the new spelling. Undo the two rename steps last,
            # including a lone first step if publishing the new name failed.
            for before, after in reversed(case_moves):
                try:
                    after.rename(before)
                except OSError as exc:
                    failures.append(f"{after} -> {before} ({exc})")
            if failures:
                recovery = temp_root / f"recovery_{time.time_ns()}"
                backup_root.rename(recovery)
                raise RuntimeError(f"热更新失败，回滚受阻，原文件备份保留在 {recovery}：" + "、".join(failures)) from error
            raise

        for sub in ("extractor", "launcher"):
            for pyc in (resource / sub).rglob("__pycache__"):
                shutil.rmtree(pyc, ignore_errors=True)

    report(1.0, f"已成功增量更新至 v{plan.remote_version}！")
    return {
        "version": plan.remote_version,
        "build": plan.remote_build,
        "updated_files": len({f.path for f in plan.changed_files} | {new for _, new in plan.case_renames}),
        "removed_files": len(plan.removed_files),
        "exe_updated": bool(plan.exe_update is not None),
    }


def _commit_update_metadata(root: Path, plan: UpdatePlan, exe_swapped: bool, pending_exe_rel: str | None, backup):
    from launcher.release_manifest import RESOURCE_SHA256

    resource = root / "resource"
    stat_cache: dict[str, list] = {}
    launcher_hashes: dict[str, str] = {}
    tracked_list = sorted(plan.manifest["files"].keys())
    for rel in tracked_list:
        f_path = resource / rel
        if f_path.is_file():
            expected_h = str(plan.manifest["files"][rel]["sha256"]).lower()
            st = f_path.stat()
            stat_cache[_stat_cache_key(f_path, root)] = [st.st_size, st.st_mtime_ns, expected_h]
            if rel.startswith("launcher/") and rel.endswith(".py"):
                launcher_hashes[rel] = expected_h

    live_exe_file = root / "VoiceExtractor.exe"
    if live_exe_file.is_file() and plan.exe_update is not None and exe_swapped:
        st_exe = live_exe_file.stat()
        stat_cache[_stat_cache_key(live_exe_file, root)] = [
            st_exe.st_size,
            st_exe.st_mtime_ns,
            plan.exe_update.sha256,
        ]

    res_arch = plan.manifest.get("resource_archive")
    res_arch_meta = (
        {
            "resource_archive_sha256": str(res_arch["sha256"]).lower(),
            **(
                {"resource_archive_url": str(res_arch["url"])}
                if res_arch.get("url")
                else {}
            ),
        }
        if isinstance(res_arch, dict) and res_arch.get("sha256")
        else {}
    )

    previous_state = load_update_state(root)
    runtime_profile = previous_state.get("runtime_profile")
    if not res_arch_meta:
        res_arch_meta = {key: previous_state[key] for key in ("resource_archive_sha256", "resource_archive_url")
                         if previous_state.get(key)}
    new_state = {
        "schema": 1,
        "version": plan.remote_version,
        "build": plan.remote_build,
        "commit": plan.commit,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "last_checked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "launcher_hashes": launcher_hashes,
        "tracked_files": tracked_list,
        "stat_cache": stat_cache,
        **({"runtime_profile": runtime_profile} if runtime_profile else {}),
        **res_arch_meta,
        **(
            {"pending_exe": pending_exe_rel, "pending_exe_sha256": plan.exe_update.sha256}
            if pending_exe_rel is not None and plan.exe_update is not None
            else {}
        ),
    }
    pm_path = resource / "program_manifest.json"
    previous = _read_json_dict(pm_path)
    archive_sha = res_arch_meta.get("resource_archive_sha256") or previous.get("sha256") or RESOURCE_SHA256
    if archive_sha:
        removed = {_resource_key(rel) for rel in plan.removed_files}
        files = {_resource_key(rel): rel for rel in previous.get("files", ())
                 if isinstance(rel, str) and _is_safe_rel_path(rel) and _resource_key(rel) not in removed}
        files.update((_resource_key(rel), rel) for rel in tracked_list)
        present = sorted(rel for rel in files.values() if (resource / rel).is_file())
        backup(pm_path)
        _save_json(pm_path, {"sha256": archive_sha, "files": present})
    backup(update_state_path(root))
    save_update_state(root, new_state)


def _resolve_pending_exe(root: Path, state: dict) -> Path | None:
    raw_pending = str(state.get("pending_exe") or "").strip()
    if not raw_pending:
        return None
    cand = Path(raw_pending)
    resolved = cand if cand.is_absolute() else (root / cand)
    if not _is_within_root(resolved, root) or not resolved.is_file():
        return None
    if resolved.is_symlink() or resolved.resolve() == (root / "VoiceExtractor.exe").resolve():
        return None
    expected_sha = str(state.get("pending_exe_sha256") or "").strip().lower()
    if not expected_sha or sha256_file(resolved) != expected_sha:
        return None
    return resolved


def _swap_pending_exe(pending_exe: Path, live_exe: Path) -> None:
    try:
        os.replace(pending_exe, live_exe)
        return
    except PermissionError:
        if not live_exe.is_file():
            raise
    # Windows may allow renaming a running executable but deny replacing it in place.
    temp_root = live_exe.parent / "resource" / "temp"
    temp_root.mkdir(parents=True, exist_ok=True)
    old_bak = temp_root / f"prev_VoiceExtractor_{time.time_ns()}.bak"
    os.replace(live_exe, old_bak)
    try:
        os.replace(pending_exe, live_exe)
    except OSError:
        if not live_exe.exists():
            os.replace(old_bak, live_exe)
        raise


def apply_pending_exe_if_ready(install_root: Path) -> bool:
    """Confirm a completed relaunch swap or retry a deferred EXE replacement on startup."""
    root = install_root.resolve()
    state = load_update_state(root)
    expected_sha = str(state.get("pending_exe_sha256") or "").strip().lower()
    if not expected_sha:
        return False
    live_exe = root / "VoiceExtractor.exe"
    try:
        # A successful PowerShell Move-Item has already consumed the staged file.
        if live_exe.is_file() and sha256_file(live_exe) == expected_sha:
            leftover = _resolve_pending_exe(root, state)
            if leftover is not None:
                leftover.unlink(missing_ok=True)
        else:
            pending_exe = _resolve_pending_exe(root, state)
            if pending_exe is None:
                return False
            _swap_pending_exe(pending_exe, live_exe)
            if sha256_file(live_exe) != expected_sha:
                logging.getLogger(__name__).warning("替换后的 VoiceExtractor.exe 校验失败，保留待更新状态")
                return False
        st_exe = live_exe.stat()
    except OSError:
        logging.getLogger(__name__).warning("无法完成 EXE 替换或校验，保留待更新状态", exc_info=True)
        return False
    cleaned = {k: v for k, v in state.items() if k not in {"pending_exe", "pending_exe_sha256"}}
    sc = dict(cleaned["stat_cache"]) if isinstance(cleaned.get("stat_cache"), dict) else {}
    sc[_stat_cache_key(live_exe, root)] = [st_exe.st_size, st_exe.st_mtime_ns, expected_sha]
    cleaned["stat_cache"] = sc
    try:
        save_update_state(root, cleaned)
    except OSError:
        logging.getLogger(__name__).warning("EXE 已更新，下次启动将重试清理待更新状态", exc_info=True)
    return True


def relaunch_application(install_root: Path) -> None:
    """Spawn a fresh instance of VoiceExtractor (applying any deferred EXE swap) and allow caller to exit."""
    root = install_root.resolve()
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
    state = load_update_state(root)
    pending_exe = _resolve_pending_exe(root, state)

    if getattr(sys, "frozen", False):
        live_exe = root / "VoiceExtractor.exe"
        if pending_exe is not None and pending_exe.is_file():
            # Pass paths via environment variables to avoid PowerShell quoting/injection hazards
            env = os.environ.copy()
            env["VE_PID"] = str(os.getpid())
            env["VE_PENDING"] = str(pending_exe.resolve())
            env["VE_LIVE"] = str(live_exe.resolve())
            env["VE_ROOT"] = str(root)
            ps_cmd = (
                "$ErrorActionPreference = 'SilentlyContinue'; "
                "Wait-Process -Id ([int]$env:VE_PID) -Timeout 15; "
                "Move-Item -LiteralPath $env:VE_PENDING -Destination $env:VE_LIVE -Force; "
                "Start-Process -FilePath $env:VE_LIVE -WorkingDirectory $env:VE_ROOT"
            )
            # Keep the pending state until the next launch verifies the live EXE.
            subprocess.Popen(
                ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_cmd],
                cwd=root,
                env=env,
                creationflags=creationflags,
            )
            return
        subprocess.Popen([str(live_exe)], cwd=root, creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
    else:
        entry = Path(__file__).resolve().with_name("app_entry.py")
        if not entry.is_file():
            entry = Path(__file__).resolve().with_name("voice_extractor_desktop.py")
        subprocess.Popen([sys.executable, str(entry)], cwd=root)
