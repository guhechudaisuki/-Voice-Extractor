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
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
from threading import Lock
import time
from types import CodeType
from typing import Callable
import urllib.error
from urllib.parse import urlsplit
import urllib.request
import uuid
import zipfile

try:
    from launcher.release_manifest import REQUIRED_MODEL_FILES, RESOURCE_SHA256, RESOURCE_URL
except ImportError:  # The portable worker may predate the generated release manifest.
    REQUIRED_MODEL_FILES = ()
    RESOURCE_SHA256 = RESOURCE_URL = ""

APP_VERSION = "1.4.4"
APP_BUILD = 2027010104
PACK_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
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
REQUIRED_PROGRAM_FILES = (
    "desktop_worker.py", "extractor/pipeline.py", "extractor/vocal_separator.py",
    "launcher/voice_extractor_desktop.py",
    "launcher/studio_backend.py", "launcher/studio_server.py", "launcher/studio_window.py",
    "launcher/studio_batches.py", "launcher/studio_corpus.py", "launcher/studio_edits.py",
    "launcher/studio_preferences.py", "launcher/studio_runtime.py", "launcher/studio_transcription.py",
    "launcher/desktop_settings.py", "tools/ffmpeg.exe", "tools/ffprobe.exe",
    "dependencies/uvr5/vr.py", "dependencies/eres2net/ERes2NetV2.py",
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
    in_full_archive: bool = False
    pack: str = ""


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
    full_archive: dict | None = None
    update_resources: bool = False
    packs: dict[str, dict] = field(default_factory=dict)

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
        pack_ids = {f.pack for f in self.changed_files if f.pack and f.pack in self.packs}
        total = sum(self.packs[key]["size"] for key in pack_ids)
        if any(f.in_full_archive and f.pack not in pack_ids for f in self.changed_files):
            total += int((self.full_archive or {}).get("size") or 0)
        direct = [f for f in self.changed_files if not f.in_full_archive and f.pack not in pack_ids]
        if self.use_patch_archive and self.patch_archive:
            total += int(self.patch_archive.get("size") or 0)
            total += sum(f.size for f in direct if not f.in_patch)
        else:
            total += sum(f.size for f in direct)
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


def _is_launcher_module(rel: str) -> bool:
    return rel == rel.lower() and rel.startswith("launcher/") and rel.endswith(".py")


def _is_launcher_hash_target(rel: str) -> bool:
    # The 1.4.0 shell skips only non-Python web assets when building its import list.
    if rel.startswith("launcher/web/"):
        return not rel.lower().endswith(".py")
    return _is_launcher_module(rel)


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


def _frozen_runtime_sources():
    """Use the same PyInstaller source order for runtime identity and bytecode lookup."""
    try:
        archive = getattr(sys.modules.get("pyimod02_importers"), "pyz_archive", None)
    except (Exception, SystemExit):
        archive = None
    if archive is not None:
        yield archive, "extract"

    # PyInstaller 6 creates a separate finder for each path prefix.
    for finder in tuple(sys.path_importer_cache.values()):
        if type(finder).__name__ == "PyiFrozenFinder":
            yield finder, "find_spec"

    # The release manifest retains its frozen loader when launcher modules reload.
    try:
        loader = getattr(sys.modules.get("launcher.release_manifest"), "__loader__", None)
    except (Exception, SystemExit):
        loader = None
    if type(loader).__name__ == "PyiFrozenLoader":
        yield loader, "_pyz_archive"

    for finder in sys.meta_path:
        if type(finder).__name__ == "PyiFrozenImporter":
            yield finder, "get_code"
    loader = getattr(sys.modules.get(__name__), "__loader__", None)
    if type(loader).__name__ in ("PyiFrozenLoader", "PyiFrozenImporter"):
        yield loader, "get_code"


def _frozen_runtime_token() -> int | None:
    for provider, _ in _frozen_runtime_sources():
        # Keep the object alive alongside its cached id, which Python could otherwise reuse.
        manifest = sys.modules.get("launcher.release_manifest")
        if manifest is not None:
            vars(manifest).setdefault("_FROZEN_SHELL_RUNTIMES", {})[id(provider)] = provider
        return id(provider)
    return None


def _frozen_app_updater_code() -> CodeType | None:
    """Read the bundled updater without importing or executing it, even after a hot reload."""
    name = "launcher.app_updater"

    def read_code(provider, method: str) -> CodeType | None:
        try:
            if method == "_pyz_archive":
                provider = getattr(provider, "_pyz_archive", None)
                method = "extract"
            read = getattr(provider, method, None)
            code = read(name) if callable(read) else None
            return code if isinstance(code, CodeType) else None
        except (Exception, SystemExit):
            # ZlibArchiveReader exits the process when the running EXE disappears.
            logging.getLogger(__name__).debug("无法从 %s 读取冻结更新模块", type(provider).__name__, exc_info=True)
            return None

    for provider, method in _frozen_runtime_sources():
        if method == "find_spec":
            try:
                loader = getattr(provider.find_spec(name), "loader", None)
            except (Exception, SystemExit):
                loader = None
            if type(loader).__name__ == "PyiFrozenLoader":
                code = read_code(loader, "get_code")
                if code is not None:
                    return code
            method = "_pyz_archive"
        code = read_code(provider, method)
        if code is not None:
            return code
    return None


def _extract_frozen_app_build() -> int | None:
    """Read the literal APP_BUILD assignment in a legacy EXE without executing its module."""
    try:
        code = _frozen_app_updater_code()
        if code is None:
            return None
        import dis

        constant = None
        for instruction in dis.get_instructions(code):
            if (instruction.opname == "STORE_NAME" and instruction.argval == "APP_BUILD"
                    and type(constant) is int and constant > 0):
                return constant
            constant = instruction.argval if instruction.opname == "LOAD_CONST" else None
    except (Exception, SystemExit):
        logging.getLogger(__name__).debug("无法读取冻结更新模块的构建号", exc_info=True)
    return None


def known_builtin_shell_build() -> int | None:
    """Return the running EXE build only when its identity is known."""
    if not getattr(sys, "frozen", False):
        return APP_BUILD
    manifest = sys.modules.get("launcher.release_manifest")
    build = getattr(manifest, "BUILTIN_EXE_BUILD", None)
    if type(build) is int and build > 0:
        return build
    token = _frozen_runtime_token()
    cache = {}
    if manifest is not None and token is not None:
        cache = vars(manifest).setdefault("_FROZEN_SHELL_BUILD_CACHE", {})
    key = (sys.executable, token)
    if key in cache:
        return cache[key]
    build = _extract_frozen_app_build()
    if build is None:
        loader = getattr(sys.modules.get(__name__), "__loader__", None)
        if type(loader).__name__ in ("PyiFrozenLoader", "PyiFrozenImporter"):
            build = APP_BUILD
    if type(build) is int and build > 0:
        return cache.setdefault(key, build)
    return None


def builtin_shell_build() -> int:
    """Compatibility fallback for callers that require a numeric build."""
    return known_builtin_shell_build() or APP_BUILD


_PENDING_EXE_KEYS = ("pending_exe", "pending_exe_sha256", "pending_exe_build")


def _current_state(state: dict) -> dict:
    # Never promote a previous shell's resource pins when saving a routine check.
    shell = known_builtin_shell_build()
    if shell is None:
        return state
    build = _safe_int(state.get("build"))
    if build < shell:
        for key in ("resource_archive_sha256", "resource_archive_url", "launcher_hashes", "stat_cache"):
            state.pop(key, None)
    # A locked shell may be older than its accompanying code update.
    if build < shell or _safe_int(state.get("pending_exe_build"), build) < shell:
        for key in _PENDING_EXE_KEYS:
            state.pop(key, None)
    return state


def load_update_state(install_root: Path) -> dict:
    return _current_state(_read_json_dict(update_state_path(install_root)))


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


def _installed_exe_build(state: dict, local_exe_sha: str | None, cur_build: int) -> int:
    state_exe_build = _safe_int(state.get("exe_build"), 0)
    state_exe_sha = str(state.get("exe_sha256") or "").strip().lower()
    if getattr(sys, "frozen", False):
        shell = known_builtin_shell_build()
        if shell is not None:
            if state_exe_build > shell and local_exe_sha and local_exe_sha == state_exe_sha:
                return state_exe_build
            return shell
    # On legacy shells the last verified build still identifies a damaged EXE for repair.
    return state_exe_build if state_exe_build > 0 else cur_build


def _preserved_exe_identity(root: Path, previous: dict) -> dict:
    """Only preserve a recorded identity if the live EXE still has those exact bytes."""
    build = previous.get("exe_build")
    digest = previous.get("exe_sha256")
    live = root / "VoiceExtractor.exe"
    if (type(build) is int and build > 0 and isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)
            and live.is_file() and sha256_file(live) == digest):
        return {"exe_build": build, "exe_sha256": digest}
    return {}


def _matching_exe_identity(root: Path, exe_meta: object, default_build: int) -> dict:
    """Only associate a build with bytes verified against that build's digest."""
    if not isinstance(exe_meta, dict):
        return {}
    build = _safe_int(exe_meta.get("build"), default_build)
    expected = str(exe_meta.get("sha256") or "").strip().lower()
    return _preserved_exe_identity(root, {"exe_build": build, "exe_sha256": expected})


def local_version_info(install_root: Path) -> dict[str, object]:
    state = load_update_state(install_root)
    state_build = _safe_int(state.get("build"), 0)
    shell = known_builtin_shell_build()
    if state_build >= (shell or 1) and state.get("version"):
        return {
            "version": str(state["version"]),
            "build": state_build,
            "updated_at": str(state.get("updated_at") or ""),
            "last_checked_at": str(state.get("last_checked_at") or ""),
        }
    return {
        "version": APP_VERSION,
        "build": shell or APP_BUILD,
        "updated_at": str(state.get("updated_at") or ""),
        "last_checked_at": str(state.get("last_checked_at") or ""),
    }


def _valid_http_url(url: object) -> bool:
    if not isinstance(url, str) or not url or re.search(r"[\s\\\x00-\x1f\x7f]", url):
        return False
    try:
        parts = urlsplit(url)
        return (parts.scheme in ("http", "https") and bool(parts.netloc) and bool(parts.hostname)
                and parts.port != 0)
    except ValueError:
        return False


def _valid_archive_source(meta: object) -> bool:
    return (isinstance(meta, dict) and _valid_http_url(meta.get("url"))
            and isinstance(meta.get("sha256"), str) and bool(re.fullmatch(r"[0-9a-fA-F]{64}", meta["sha256"])))


def validate_manifest(data: object) -> dict:
    if not isinstance(data, dict):
        raise ValueError("更新清单格式无效")
    version = str(data.get("version") or "").strip()
    build = int(data.get("build") or 0)
    files = data.get("files")
    if not version or build <= 0 or not isinstance(files, dict) or not files:
        raise ValueError("更新清单缺少版本号或文件校验表")
    packs = data.get("packs")
    if packs is None:
        packs = {}
    if not isinstance(packs, dict):
        raise ValueError("更新清单分包表无效")
    for pack_id, pack in packs.items():
        if not isinstance(pack_id, str) or not PACK_ID_PATTERN.fullmatch(pack_id):
            raise ValueError(f"更新清单分包名称无效：{pack_id}")
        if not _valid_archive_source(pack) or pack["sha256"] != pack["sha256"].lower():
            raise ValueError(f"更新清单分包地址或校验值无效：{pack_id}")
        size = pack.get("size")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ValueError(f"更新清单分包大小无效：{pack_id}")
    seen_keys: set[str] = set()
    for rel, meta in files.items():
        if not isinstance(rel, str) or not _is_safe_rel_path(rel) or not isinstance(meta, dict):
            raise ValueError(f"更新清单包含非法路径：{rel}")
        key = _resource_key(rel)
        if key.startswith("launcher/") and key.endswith(".py") and rel != rel.lower():
            raise ValueError(f"更新清单启动器模块完整路径必须为小写：{rel}")
        if key in seen_keys:
            raise ValueError(f"更新清单包含大小写冲突路径：{rel}")
        seen_keys.add(key)
        digest = str(meta.get("sha256") or "").lower()
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"更新清单文件校验值无效：{rel}")
        pack_id = meta.get("pack")
        if pack_id not in (None, "") and (not isinstance(pack_id, str) or pack_id not in packs):
            raise ValueError(f"更新清单文件引用了无效分包：{rel}")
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


def _cached_local_sha256(
    path: Path, root: Path, stat_cache: dict[str, list], *, force_rehash: bool = False,
) -> tuple[str | None, str]:
    rel_key = _stat_cache_key(path, root)
    if not path.is_file():
        return None, rel_key
    st = path.stat()
    if not force_rehash:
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


def _launcher_hash_repairs(files: dict, recorded: object) -> set[str]:
    targets = {rel for rel in files if _syncable_resource(rel) and _is_launcher_hash_target(rel)}
    # An extra entry can also block activation. Rebuild the index from verified targets.
    if not isinstance(recorded, dict) or recorded.keys() - targets:
        return targets
    return {rel for rel in targets if str(recorded.get(rel, "")).lower() != str(files[rel]["sha256"]).lower()}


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
    include_missing_models: bool = False,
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
    full_meta = manifest.get("full_archive") or manifest.get("resource_archive")
    plan = UpdatePlan(
        current_version=cur_ver,
        current_build=cur_build,
        remote_version=rem_ver,
        remote_build=rem_build,
        published_at=str(manifest.get("published_at") or ""),
        commit=str(manifest.get("commit") or ""),
        changelog=[str(x) for x in (manifest.get("changelog") or ()) if str(x).strip()],
        patch_archive=patch_meta,
        full_archive=full_meta if isinstance(full_meta, dict) else None,
        packs={key: {**meta, "sha256": meta["sha256"].lower()}
               for key, meta in (manifest.get("packs") or {}).items()},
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

    installed = _read_json_dict(resource / "program_manifest.json")
    plan.update_resources = plan.is_newer_version or allow_repair or not installed.get("files")
    if not installed.get("files"):
        old_stat_cache.clear()
    installed_keys = {_resource_key(p) for p in (installed.get("files") or ()) if isinstance(p, str)}
    required_model_keys = {_resource_key(p) for p in REQUIRED_MODEL_FILES}
    required_program_keys = {_resource_key(p) for p in REQUIRED_PROGRAM_FILES}
    models_separate = bool(state.get("models_managed_separately"))
    is_partial_install = _read_json_dict(resource / "voice_extractor_installation.json").get("partial_install") is True
    active_stat_cache: dict[str, list] = {}
    raw_base = str(manifest.get("raw_base_url") or "").rstrip("/")
    remote_files: dict[str, dict] = manifest["files"]
    repair_hashes = _launcher_hash_repairs(remote_files, state.get("launcher_hashes")) if allow_repair else set()

    def local_digest(path: Path, cache: dict[str, list]) -> str | None:
        digest, key = _cached_local_sha256(path, root, cache, force_rehash=allow_repair)
        if digest is not None:
            active_stat_cache[key] = cache[key]
        return digest

    previous = {}
    if plan.update_resources:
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
        in_patch = meta.get("in_patch") is True
        pack_id = str(meta.get("pack") or "").strip()
        if pack_id not in plan.packs:
            pack_id = ""
        key = _resource_key(rel)
        media_tool = key in {"tools/ffmpeg.exe", "tools/ffprobe.exe"}
        required_model = key in required_model_keys
        # Older releases list the media tools without a URL or an explicit archive flag.
        in_full = bool(meta.get("in_full_archive")) or (
            not pack_id and not file_url and not in_patch and media_tool
            and bool(plan.full_archive and plan.full_archive.get("url")))
        if in_full and not pack_id:
            file_url = ""
            in_patch = False
        elif not pack_id and not file_url and raw_base:
            file_url = f"{raw_base}/{rel}"
        # Casing and content are independent: unchanged files need no download.
        old_rel = previous.pop(key, None)
        rename = old_rel is not None and old_rel != rel and (resource / old_rel).is_file()
        if rename:
            plan.case_renames.append((old_rel, rel))
        local_file = resource / (old_rel if rename else rel)
        local_sha = local_digest(local_file, old_stat_cache)
        # A code upgrade or repair must not opt the user into additional model groups.
        if (local_sha is None and required_model and not include_missing_models
                and (is_partial_install or models_separate or (installed_keys and key not in installed_keys))):
            continue
        if local_sha == expected_sha and rel in repair_hashes:
            plan.changed_files.append(FileDelta(rel, expected_sha, 0, "", action="repair_metadata"))
            continue
        check_content = plan.update_resources or in_full or required_model or (pack_id and media_tool)
        if check_content and local_sha != expected_sha:
            if in_full and not pack_id:
                if not plan.full_archive or not plan.full_archive.get("url") or not plan.full_archive.get("sha256"):
                    raise ValueError(f"更新清单缺少完整资源包地址或校验值：{rel}")
            elif not pack_id and not file_url and not (in_patch and manifest.get("patch_archive")):
                if not plan.full_archive or not plan.full_archive.get("url") or not plan.full_archive.get("sha256"):
                    raise ValueError(f"更新清单缺少必要文件下载来源：{rel}")
                in_full = True
                in_patch = False
            plan.changed_files.append(
                FileDelta(
                    path=rel,
                    sha256=expected_sha,
                    size=size,
                    url=file_url,
                    in_patch=in_patch,
                    action="modify" if local_sha is not None else "add",
                    in_full_archive=in_full,
                    pack=pack_id,
                )
            )

    for old_rel in sorted(previous.values()):
        if (resource / old_rel).is_file():
            if _resource_key(old_rel) in required_program_keys:
                raise ValueError(f"更新清单缺少必要运行文件：{old_rel}")
            plan.removed_files.append(old_rel)

    # Check EXE shell delta (including repairing deferred/unswapped EXE at target build)
    exe_path = root / "VoiceExtractor.exe"
    check_exe = (getattr(sys, "frozen", False) or exe_path.is_file()) if include_exe is None else include_exe
    exe_meta = manifest.get("exe")
    if check_exe and isinstance(exe_meta, dict) and exe_meta.get("url") and exe_meta.get("sha256"):
        expected_exe_sha = str(exe_meta["sha256"]).strip().lower()
        exe_build = _safe_int(exe_meta.get("build"), rem_build)
        # A deferred swap can leave the old shell at the target build. Don't reuse its cached hash.
        local_exe_sha = local_digest(exe_path, {} if state.get("pending_exe") else old_stat_cache)
        shell_build = _installed_exe_build(state, local_exe_sha, cur_build)
        repair_shell = exe_build == shell_build and (
            local_exe_sha is not None or bool(state.get("pending_exe")) or allow_repair
        )
        if local_exe_sha != expected_exe_sha and (exe_build > shell_build or repair_shell):
            plan.exe_update = ExeDelta(
                version=str(exe_meta.get("version") or rem_ver),
                build=exe_build,
                url=str(exe_meta["url"]),
                sha256=expected_exe_sha,
                size=_safe_int(exe_meta.get("size"), 0),
            )

    patchable = [f for f in plan.changed_files
                 if f.in_patch and not (f.pack and f.pack in plan.packs) and not f.in_full_archive]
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


class UpdateRollbackError(RuntimeError):
    """A failed update left some original files unrestored."""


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


def _verify_staged_file(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise RuntimeError(f"更新暂存文件缺失：{label}")
    if sha256_file(path) != expected.lower():
        raise _ChecksumMismatchError(f"更新暂存文件 SHA-256 校验失败：{label}")


def _pack_groups(deltas: list[FileDelta], packs: dict[str, dict]) -> dict[str, list[FileDelta]]:
    groups: dict[str, list[FileDelta]] = {}
    for delta in deltas:
        if delta.pack and delta.pack in packs:
            groups.setdefault(delta.pack, []).append(delta)
    return groups


def _download_pack(pack_id: str, meta: dict, stage_dir: Path, on_chunk: Callable[[int], None]) -> Path:
    archive = stage_dir / f"pack_{pack_id}.zip"
    _download_verified(meta["url"], archive, expected_sha256=meta["sha256"],
                       on_chunk=on_chunk, timeout=180.0, retries=3)
    return archive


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
    _stage_archive_members(patch_zip, [f for f in deltas if f.in_patch], staged_files_root, allow_missing=True)


def _stage_archive_members(archive: Path, deltas: list[FileDelta], staged_files_root: Path, *,
                           allow_missing: bool = False) -> None:
    with zipfile.ZipFile(archive, "r") as zf:
        names = set(zf.namelist())
        for delta in deltas:
            rel_path = delta.path
            if rel_path not in names:
                if allow_missing:
                    continue
                raise RuntimeError(f"完整资源包缺少文件：{rel_path}")
            dest = (staged_files_root / rel_path).resolve()
            info = zf.getinfo(rel_path)
            if (not _is_safe_rel_path(rel_path) or not _is_within_root(dest, staged_files_root)
                    or info.is_dir() or (info.external_attr >> 16) & 0o170000 == 0o120000):
                raise RuntimeError(f"非法更新包成员：{rel_path}")
            if delta.size > 0 and info.file_size != delta.size:
                raise _ChecksumMismatchError(f"更新包文件大小不匹配：{rel_path}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(dir=dest.parent, suffix=".part")
            part = Path(name)
            try:
                with os.fdopen(fd, "wb") as output, zf.open(rel_path) as source:
                    shutil.copyfileobj(source, output)
                    output.flush()
                    os.fsync(output.fileno())
                _verify_staged_file(part, delta.sha256, rel_path)
                os.replace(part, dest)
            finally:
                part.unlink(missing_ok=True)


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
                  "updated_files": 0, "removed_files": 0, "exe_updated": False, "launcher_updated": False}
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
    required = {_resource_key(rel) for rel in REQUIRED_PROGRAM_FILES}
    for rem_rel in plan.removed_files:
        if _resource_key(rem_rel) in required:
            raise ValueError(f"拒绝删除必要运行文件：{rem_rel}")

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

        payloads = [f for f in plan.changed_files if f.action != "repair_metadata"]

        def unstaged_files() -> list[FileDelta]:
            return [f for f in payloads if not (staged_files_root / f.path).is_file()]

        pack_groups = _pack_groups(payloads, plan.packs)
        direct_fallback = set()
        for pack_id in sorted(pack_groups):
            deltas = pack_groups[pack_id]
            meta = plan.packs[pack_id]
            label = f"正在下载资源分包 {pack_id}（{format_bytes(meta['size'])}）……"
            report(0.05, label)
            try:
                archive = _download_pack(pack_id, meta, stage_dir, lambda n: add_bytes(n, label))
            except _ChecksumMismatchError:
                raise
            except OSError as exc:
                if all(f.in_full_archive for f in deltas) and _valid_archive_source(plan.full_archive):
                    fallback_label = "完整资源包"
                elif all(_valid_http_url(f.url) or (f.in_patch and _valid_archive_source(plan.patch_archive))
                         for f in deltas):
                    direct_fallback.add(pack_id)
                    fallback_label = "增量文件"
                else:
                    raise
                logging.getLogger(__name__).warning("资源分包 %s 下载失败，改用%s：%s", pack_id, fallback_label, exc)
                continue
            _stage_archive_members(archive, deltas, staged_files_root, allow_missing=False)

        full_deltas = [f for f in payloads if f.in_full_archive and f.pack not in direct_fallback
                       and not (staged_files_root / f.path).is_file()]
        if full_deltas:
            full = plan.full_archive
            if not full or not full.get("url") or not full.get("sha256"):
                raise RuntimeError("缺少完整资源包地址或校验值")
            archive = stage_dir / "resources.zip"
            report(0.05, f"正在下载完整资源包（{format_bytes(int(full.get('size') or 0))}）……")

            def fetch_archive(url):
                _download_verified(url, archive, full["sha256"],
                                   on_chunk=lambda n: add_bytes(n, "正在下载完整资源包……"), timeout=120.)

            try:
                fetch_archive(full["url"])
            except OSError:
                fallback = plan.manifest.get("resource_archive")
                if (not isinstance(fallback, dict) or not fallback.get("url") or fallback["url"] == full["url"]
                        or fallback.get("sha256") != full["sha256"]):
                    raise
                fetch_archive(fallback["url"])
            _stage_archive_members(archive, full_deltas, staged_files_root)

        direct_deltas = unstaged_files()
        can_use_patch = bool(
            plan.patch_archive
            and plan.patch_archive.get("url")
            and plan.patch_archive.get("sha256")
            and any(f.in_patch for f in direct_deltas)
        )

        # 1. Primary Patch ZIP fast-path when selected
        needs_patch = plan.use_patch_archive or any(f.in_patch and not f.url for f in direct_deltas)
        if needs_patch and can_use_patch and plan.patch_archive is not None:
            try:
                _stage_from_patch_archive(
                    plan.patch_archive,
                    direct_deltas,
                    stage_dir,
                    staged_files_root,
                    add_bytes,
                    report,
                )
                direct_deltas = unstaged_files()
            except _ChecksumMismatchError:
                raise
            except Exception:
                direct_deltas = unstaged_files()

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
                remaining = unstaged_files()
                if can_use_patch and plan.patch_archive is not None and all(f.in_patch for f in remaining):
                    _stage_from_patch_archive(
                        plan.patch_archive,
                        remaining,
                        stage_dir,
                        staged_files_root,
                        add_bytes,
                        report,
                    )
                    still_missing = [f.path for f in unstaged_files()]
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
        for delta in payloads:
            _verify_staged_file(staged_files_root / delta.path, delta.sha256, delta.path)
        if staged_exe is not None:
            _verify_staged_file(staged_exe, plan.exe_update.sha256, "VoiceExtractor.exe")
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
                if delta.action == "repair_metadata":
                    if not dst.is_file() or sha256_file(dst) != delta.sha256:
                        raise _ChecksumMismatchError(f"启动器文件在检查后发生变化，请重新检查：{delta.path}")
                    continue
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
            if staged_exe is not None and plan.exe_update is not None:
                live_exe = root / "VoiceExtractor.exe"
                preserved = _preserved_exe_identity(root, _read_json_dict(update_state_path(root)))
                if preserved and preserved["exe_build"] > plan.exe_update.build:
                    raise RuntimeError("拒绝将已验证的更高版本主程序外壳降级")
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
                # The running EXE was renamed outside staging. Keep it out of the
                # prev_VoiceExtractor_*.bak sweep on the next launch.
                for dst, bak in replaced_records:
                    if bak is not None and not bak.is_relative_to(backup_root) and bak.is_file():
                        try:
                            shutil.move(str(bak), str(backup_root / dst.relative_to(root)))
                        except OSError as exc:
                            failures.append(f"无法转存备份 {bak} ({exc})")
                try:
                    backup_root.rename(recovery)
                except OSError:
                    try:
                        shutil.copytree(backup_root, recovery)
                    except OSError as exc:
                        failures.append(f"无法完整保存备份至 {recovery} ({exc})")
                        raise UpdateRollbackError("热更新失败，回滚受阻：" + "、".join(failures)) from error
                raise UpdateRollbackError(
                    f"热更新失败，回滚受阻，原文件备份保留在 {recovery}：" + "、".join(failures)
                ) from error
            raise

        for sub in ("extractor", "launcher"):
            for pyc in (resource / sub).rglob("__pycache__"):
                shutil.rmtree(pyc, ignore_errors=True)

    report(1.0, f"已成功增量更新至 v{plan.remote_version}！")
    updated_paths = {f.path for f in plan.changed_files} | {new for _, new in plan.case_renames}
    return {
        "version": plan.remote_version,
        "build": plan.remote_build,
        "updated_files": len(updated_paths),
        "removed_files": len(plan.removed_files),
        "exe_updated": bool(plan.exe_update is not None),
        "launcher_updated": any(_is_launcher_module(_resource_key(rel))
                                for rel in updated_paths.union(plan.removed_files)),
    }


def _commit_update_metadata(root: Path, plan: UpdatePlan, exe_swapped: bool, pending_exe_rel: str | None, backup):
    resource = root / "resource"
    pm_path = resource / "program_manifest.json"
    previous = _read_json_dict(pm_path)
    files = {_resource_key(rel): rel for rel in (previous.get("files") or ())
             if isinstance(rel, str) and _is_safe_rel_path(rel)}
    previously_complete = all(_resource_key(rel) in files for rel in REQUIRED_PROGRAM_FILES)
    missing = [rel for rel in REQUIRED_PROGRAM_FILES if not (resource / rel).is_file()]
    if missing and (previously_complete or (plan.update_resources and len(missing) < len(REQUIRED_PROGRAM_FILES))):
        raise RuntimeError(f"更新后缺少必要运行文件：{missing[0]}")

    model_keys = {_resource_key(rel) for rel in REQUIRED_MODEL_FILES}
    previous_state = load_update_state(root)
    stat_cache: dict[str, list] = {}
    live_exe_file = root / "VoiceExtractor.exe"
    if live_exe_file.is_file() and plan.exe_update is not None and exe_swapped:
        st_exe = live_exe_file.stat()
        stat_cache[_stat_cache_key(live_exe_file, root)] = [
            st_exe.st_size,
            st_exe.st_mtime_ns,
            plan.exe_update.sha256,
        ]

    new_state = {
        "schema": 1,
        "version": plan.remote_version,
        "build": plan.remote_build,
        "commit": plan.commit,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "last_checked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stat_cache": stat_cache,
    }
    if previous_state.get("models_managed_separately"):
        new_state["models_managed_separately"] = True
    if exe_swapped and plan.exe_update is not None:
        new_state.update(exe_build=plan.exe_update.build, exe_sha256=plan.exe_update.sha256)
    else:
        identity = _matching_exe_identity(root, plan.manifest.get("exe"), plan.remote_build)
        if not identity or (identity["exe_sha256"] == previous_state.get("exe_sha256")
                            and identity["exe_build"] < _safe_int(previous_state.get("exe_build"))):
            identity = {k: previous_state[k] for k in ("exe_build", "exe_sha256") if k in previous_state}
        new_state.update(identity)

    previous_pending = {key: previous_state.pop(key) for key in _PENDING_EXE_KEYS if key in previous_state}
    stale_pending = None
    if pending_exe_rel is not None and plan.exe_update is not None:
        new_state.update(pending_exe=pending_exe_rel, pending_exe_sha256=plan.exe_update.sha256,
                         pending_exe_build=plan.exe_update.build)
    elif previous_pending and not exe_swapped and _safe_int(previous_state.get("build")) == plan.remote_build:
        # A same-build tool/resource repair can run before the pending restart.
        if _pending_exe_is_downgrade(root, {**previous_state, **new_state, **previous_pending}):
            stale_pending = previous_pending
        else:
            new_state.update(previous_pending)

    def publish_state(state: dict) -> None:
        backup(update_state_path(root))
        save_update_state(root, state)
        # A failed metadata commit must still be able to roll back to the pending file.
        if stale_pending is not None:
            _discard_stale_pending_exe(root, stale_pending)

    if not (plan.update_resources or plan.is_newer_version):
        # A shell/tool repair cannot certify the rest of the installation.
        if plan.changed_files and isinstance(previous.get("files"), list):
            files.update((_resource_key(delta.path), delta.path) for delta in plan.changed_files)
            installed = sorted(rel for key, rel in files.items() if key not in model_keys or (resource / rel).is_file())
            backup(pm_path)
            _save_json(pm_path, {**previous, "files": installed})
        publish_state({**previous_state, **new_state})
        return

    launcher_hashes: dict[str, str] = {}
    tracked_list = sorted(plan.manifest["files"])
    verified = {delta.path: delta.sha256 for delta in plan.changed_files}
    cached = previous_state.get("stat_cache")
    for rel in tracked_list:
        f_path = resource / rel
        if f_path.is_file():
            key = _stat_cache_key(f_path, root)
            st = f_path.stat()
            prior = cached.get(key) if isinstance(cached, dict) else None
            if rel in verified:
                stat_cache[key] = [st.st_size, st.st_mtime_ns, verified[rel]]
            elif isinstance(prior, list) and prior[:2] == [st.st_size, st.st_mtime_ns]:
                stat_cache[key] = prior
            if _syncable_resource(rel) and _is_launcher_hash_target(rel):
                launcher_hashes[rel] = str(plan.manifest["files"][rel]["sha256"]).lower()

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

    runtime_profile = previous_state.get("runtime_profile")
    if not res_arch_meta:
        res_arch_meta = {key: previous_state[key] for key in ("resource_archive_sha256", "resource_archive_url")
                         if previous_state.get(key)}
    new_state.update(launcher_hashes=launcher_hashes, tracked_files=tracked_list, **res_arch_meta)
    if runtime_profile:
        new_state["runtime_profile"] = runtime_profile
    archive_sha = res_arch_meta.get("resource_archive_sha256") or previous.get("sha256") or RESOURCE_SHA256
    if archive_sha and (previous.get("files") or set(REQUIRED_PROGRAM_FILES).issubset(tracked_list)):
        removed = {_resource_key(rel) for rel in plan.removed_files}
        for key in removed:
            files.pop(key, None)
        files.update((_resource_key(rel), rel) for rel in tracked_list if _syncable_resource(rel))
        installed = []
        for key, rel in files.items():
            if (resource / rel).is_file():
                installed.append(rel)
            elif key not in model_keys and rel in plan.manifest["files"]:
                raise RuntimeError(f"更新后缺少必要运行文件：{rel}")
        backup(pm_path)
        _save_json(pm_path, {"sha256": archive_sha, "files": sorted(installed)})
    publish_state(new_state)


def _pending_exe_is_downgrade(root: Path, state: dict) -> bool:
    """Reject older shells and redundant swaps of the exact verified live EXE."""
    pending_build = _safe_int(state.get("pending_exe_build"), _safe_int(state.get("build"), 0))
    if pending_build <= 0:
        return False
    known = known_builtin_shell_build()
    if known is not None and known > pending_build:
        return True
    preserved = _preserved_exe_identity(root, state)
    if not preserved:
        return False
    pending_sha = str(state.get("pending_exe_sha256") or "").strip().lower()
    return (preserved["exe_build"] > pending_build
            or (preserved["exe_build"] == pending_build and preserved["exe_sha256"] == pending_sha))


def _verified_pending_exe(root: Path, state: dict) -> Path | None:
    """Check the staged path and bytes independently of whether a swap is allowed."""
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


def _discard_stale_pending_exe(root: Path, state: dict) -> None:
    # Stale metadata must never turn an unrelated file into a deletion target.
    staged = root / str(state.get("pending_exe") or "").strip()
    if staged != root / "resource/temp/VoiceExtractor.pending.exe":
        return
    try:
        leftover = _verified_pending_exe(root, state)
        if leftover is not None:
            leftover.unlink(missing_ok=True)
    except OSError:
        logging.getLogger(__name__).warning("无法清理过期的待更新主程序", exc_info=True)


def _resolve_pending_exe(root: Path, state: dict) -> Path | None:
    if not state.get("pending_exe"):
        return None
    try:
        if _pending_exe_is_downgrade(root, state):
            return None
        pending = _verified_pending_exe(root, state)
        if pending is not None:
            return pending
        reason = "待更新文件路径无效、文件缺失或 SHA-256 校验失败"
    except OSError as exc:
        reason = str(exc)
    log = root / "logs" / "desktop_startup.log"
    message = f"已取消换壳，启动现有主程序：{reason}"
    try:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as stream:
            stream.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [EXE update] {message}\n")
    except OSError:
        logging.getLogger(__name__).warning("%s，无法写入启动日志 %s", message, log, exc_info=True)
    return None


def _swap_pending_exe(pending_exe: Path, live_exe: Path) -> None:
    if not live_exe.is_file():
        os.replace(pending_exe, live_exe)
        return
    # Until the replacement succeeds the only original must survive every startup sweep.
    temp_root = live_exe.parent / "resource" / "temp"
    recovery_dir = temp_root / f"recovery_exe_{time.time_ns()}"
    recovery_dir.mkdir(parents=True)
    old_bak = recovery_dir / live_exe.name
    try:
        os.replace(live_exe, old_bak)
        try:
            os.replace(pending_exe, live_exe)
        except OSError:
            if live_exe.exists():
                logging.getLogger(__name__).error("延迟换壳失败，目标已存在，原主程序保留在 %s", old_bak)
            else:
                try:
                    os.replace(old_bak, live_exe)
                except OSError:
                    logging.getLogger(__name__).error(
                        "延迟换壳失败，无法恢复原主程序，备份保留在 %s", old_bak, exc_info=True
                    )
            raise
        try:
            os.replace(old_bak, temp_root / f"prev_VoiceExtractor_{time.time_ns()}.bak")
        except OSError:
            logging.getLogger(__name__).warning("换壳已成功，原主程序备份仍保留在 %s", old_bak, exc_info=True)
    finally:
        try:
            if not old_bak.exists():
                recovery_dir.rmdir()
        except OSError:
            logging.getLogger(__name__).warning("无法清理换壳恢复目录 %s", recovery_dir, exc_info=True)


def apply_pending_exe_if_ready(install_root: Path) -> bool:
    """Confirm a completed relaunch swap or retry a deferred EXE replacement on startup."""
    root = install_root.resolve()
    raw = _read_json_dict(update_state_path(root))
    state = _current_state(raw.copy())
    try:
        has_pending = any(key in state for key in _PENDING_EXE_KEYS)
        if state != raw or (has_pending and _pending_exe_is_downgrade(root, state)):
            for key in _PENDING_EXE_KEYS:
                state.pop(key, None)
            save_update_state(root, state)
            _discard_stale_pending_exe(root, raw)
            return False
    except OSError:
        logging.getLogger(__name__).warning("无法校验或清理旧版本更新状态", exc_info=True)
        return False
    expected_sha = str(state.get("pending_exe_sha256") or "").strip().lower()
    if not expected_sha:
        return False
    live_exe = root / "VoiceExtractor.exe"
    try:
        # A successful PowerShell swap has already consumed the staged file.
        if live_exe.is_file() and sha256_file(live_exe) == expected_sha:
            leftover = _verified_pending_exe(root, state)
            if leftover is not None:
                leftover.unlink(missing_ok=True)
        else:
            pending_exe = _verified_pending_exe(root, state)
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
    cleaned = {k: v for k, v in state.items() if k not in _PENDING_EXE_KEYS}
    legacy_build = _safe_int(state.get("build"), known_builtin_shell_build() or 0)
    pending_build = _safe_int(state.get("pending_exe_build"), legacy_build)
    if pending_build > 0:
        cleaned["exe_build"] = pending_build
    else:
        cleaned.pop("exe_build", None)
    cleaned["exe_sha256"] = expected_sha
    sc = dict(cleaned["stat_cache"]) if isinstance(cleaned.get("stat_cache"), dict) else {}
    sc[_stat_cache_key(live_exe, root)] = [st_exe.st_size, st_exe.st_mtime_ns, expected_sha]
    cleaned["stat_cache"] = sc
    try:
        save_update_state(root, cleaned)
    except OSError:
        logging.getLogger(__name__).warning("EXE 已更新，下次启动将重试清理待更新状态", exc_info=True)
    return True


def _build_pending_exe_relaunch_ps_script() -> str:
    """Return a Windows PowerShell 5.1 script. All installation data comes from the environment."""
    return r"""
$ErrorActionPreference = 'Stop'

function Write-RelaunchLog([string]$message) {
    $line = '{0:yyyy-MM-dd HH:mm:ss.fff} [EXE update] {1}' -f (Get-Date), $message
    try {
        [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($env:VE_LOG))
        [IO.File]::AppendAllText($env:VE_LOG, $line + [Environment]::NewLine)
    } catch {
        Write-Warning ('{0} (cannot write log: {1})' -f $line, $_.Exception.Message)
    }
}

function Assert-ExeHash([string]$exePath) {
    if (-not [IO.File]::Exists($exePath)) { throw ('Missing EXE: ' + $exePath) }
    $digest = (Get-FileHash -LiteralPath $exePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($digest -ne $env:VE_PENDING_SHA256) { throw ('SHA-256 mismatch: ' + $exePath) }
}

try {
    $owner = Get-Process | Where-Object Id -EQ ([int]$env:VE_PID)
    if ($null -ne $owner -and -not $owner.WaitForExit(15000)) {
        Write-RelaunchLog ('Timeout waiting 15 seconds for PID {0}. EXE unchanged.' -f $env:VE_PID)
        exit 0
    }
} catch {
    Write-RelaunchLog ('Cannot wait for PID {0}: {1}' -f $env:VE_PID, $_.Exception.Message)
    exit 1
}

$recoveryDir = $null
$backup = $null
$installed = $false
$phase = 'verify pending EXE'
try {
    Assert-ExeHash $env:VE_PENDING
    if ([IO.File]::Exists($env:VE_LIVE)) {
        $phase = 'back up original EXE'
        $tempRoot = [IO.Path]::Combine($env:VE_ROOT, 'resource', 'temp')
        $stamp = [DateTime]::UtcNow.Ticks
        $recoveryDir = [IO.Path]::Combine($tempRoot, 'recovery_exe_' + $stamp)
        [void][IO.Directory]::CreateDirectory($recoveryDir)
        $original = [IO.Path]::Combine($recoveryDir, 'VoiceExtractor.exe')
        [IO.File]::Move($env:VE_LIVE, $original)
        $backup = $original
    }
    # File.Move never removes an existing destination, even if the source is locked.
    $phase = 'move pending EXE'
    [IO.File]::Move($env:VE_PENDING, $env:VE_LIVE)
    $installed = $true
    $phase = 'verify installed EXE'
    Assert-ExeHash $env:VE_LIVE
    if ($backup) {
        try {
            [IO.File]::Move($backup, [IO.Path]::Combine($tempRoot, 'prev_VoiceExtractor_' + $stamp + '.bak'))
        } catch {
            Write-RelaunchLog ('EXE installed. Backup retained at {0}: {1}' -f $backup, $_.Exception.Message)
        }
    }
} catch {
    $reason = 'EXE swap failed ({0}): {1}' -f $phase, $_.Exception.Message
    try {
        if ($installed -and [IO.File]::Exists($env:VE_LIVE)) {
            [IO.File]::Move($env:VE_LIVE, $env:VE_PENDING)
        }
        if ($backup) {
            [IO.File]::Move($backup, $env:VE_LIVE)
            $reason += ' Original EXE restored.'
        }
    } catch {
        Write-RelaunchLog ('{0} Rollback failed. Backup: {1}. {2}' -f $reason, $backup, $_.Exception.Message)
        exit 1
    }
    Write-RelaunchLog $reason
} finally {
    if ($recoveryDir -and [IO.Directory]::Exists($recoveryDir) -and -not [IO.File]::Exists($backup)) {
        try {
            [IO.Directory]::Delete($recoveryDir)
        } catch {
            Write-RelaunchLog ('Cannot remove {0}: {1}' -f $recoveryDir, $_.Exception.Message)
        }
    }
}

try {
    Start-Process -FilePath $env:VE_LIVE -WorkingDirectory $env:VE_ROOT
} catch {
    Write-RelaunchLog ('Cannot start {0}: {1}' -f $env:VE_LIVE, $_.Exception.Message)
    exit 1
}
""".strip()


def relaunch_application(install_root: Path) -> None:
    """Spawn a fresh instance of VoiceExtractor (applying any deferred EXE swap) and allow caller to exit."""
    root = install_root.resolve()
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
    if getattr(sys, "frozen", False):
        live_exe = root / "VoiceExtractor.exe"
        env = os.environ.copy()
        env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
        state = load_update_state(root)
        pending_exe = _resolve_pending_exe(root, state)
        if pending_exe is not None:
            # Pass paths via environment variables to avoid PowerShell quoting/injection hazards
            env["VE_PID"] = str(os.getpid())
            env["VE_PENDING"] = str(pending_exe)
            env["VE_PENDING_SHA256"] = str(state["pending_exe_sha256"]).strip().lower()
            env["VE_LIVE"] = str(live_exe)
            env["VE_ROOT"] = str(root)
            env["VE_LOG"] = str(root / "logs" / "desktop_startup.log")
            # Keep the pending state until the next launch verifies the live EXE.
            subprocess.Popen(
                ["powershell", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command",
                 _build_pending_exe_relaunch_ps_script()],
                cwd=root,
                env=env,
                creationflags=creationflags,
            )
            return
        subprocess.Popen([str(live_exe)], cwd=root, env=env, creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
    else:
        entry = Path(__file__).resolve().with_name("app_entry.py")
        if not entry.is_file():
            entry = Path(__file__).resolve().with_name("voice_extractor_desktop.py")
        subprocess.Popen([sys.executable, str(entry)], cwd=root)


# Pin the legacy shell while its PYZ is still readable, before any hot reload or EXE replacement.
if (getattr(sys, "frozen", False)
        and not getattr(sys.modules.get("launcher.release_manifest"), "BUILTIN_EXE_BUILD", None)):
    known_builtin_shell_build()
