"""Hot-reloadable PyInstaller entrypoint that activates SHA-256-verified incremental launcher updates."""
from __future__ import annotations

import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import logging
from pathlib import Path
import sys

LOGGER = logging.getLogger(__name__)


class _VerifiedResourceLauncherFinder(importlib.abc.MetaPathFinder):
    """Serve only SHA-256-verified `launcher.*` files from `resource/launcher/` ahead of PyiFrozenImporter."""

    def __init__(self, resource_dir: Path, verified_rels: frozenset[str] | None = None) -> None:
        self.resource_dir = resource_dir.resolve()
        self.launcher_dir = (self.resource_dir / "launcher").resolve()
        self.verified_rels = verified_rels

    def find_spec(self, fullname: str, path=None, target=None):
        if fullname == "launcher":
            if self.verified_rels is not None and "launcher/__init__.py" not in self.verified_rels:
                return None
            init_py = self.launcher_dir / "__init__.py"
            if init_py.is_file():
                return importlib.util.spec_from_file_location(
                    "launcher",
                    str(init_py),
                    submodule_search_locations=[str(self.launcher_dir)],
                )
            return None
        if fullname.startswith("launcher."):
            rel_parts = fullname.split(".")[1:]
            rel_posix = f"launcher/{'/'.join(rel_parts)}.py"
            if self.verified_rels is not None and rel_posix not in self.verified_rels:
                return None
            mod_file = self.launcher_dir.joinpath(*rel_parts).with_suffix(".py")
            if mod_file.is_file():
                return importlib.util.spec_from_file_location(fullname, str(mod_file))
        return None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def _release_manifest():
    try:
        from launcher import release_manifest
    except ImportError:
        return None
    return release_manifest


def _warn_hot_update_failure(install_root: Path, exc: Exception) -> None:
    message = f"启动器热更新校验失败，回退到内置版本（update_state.json，{type(exc).__name__}）：{exc}"
    handler = None
    try:
        log_dir = install_root / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_dir / "desktop_startup.log", encoding="utf-8")
    except OSError as log_error:
        message += f"（启动日志写入失败：{log_error}）"
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        LOGGER.addHandler(handler)
    try:
        LOGGER.warning("%s", message)
    finally:
        if handler is not None:
            LOGGER.removeHandler(handler)
            handler.close()


def _verified_launcher_modules(resource: Path, web_root: Path, hashes: object) -> frozenset[str]:
    from launcher.app_updater import _is_launcher_hash_target, _is_safe_rel_path

    if not isinstance(hashes, dict):
        raise ValueError("update_state.json 缺少 launcher_hashes 或其格式无效")
    entry = "launcher/voice_extractor_desktop.py"
    if entry not in hashes:
        raise ValueError(f"launcher_hashes 缺少入口文件 {entry}")

    verified_rels: set[str] = set()
    for rel, expected in hashes.items():
        if not isinstance(rel, str) or not _is_safe_rel_path(rel):
            raise ValueError(f"launcher_hashes 中的路径无效：{rel!r}")
        if not _is_launcher_hash_target(rel):
            raise ValueError(f"不支持的启动器文件：{rel}")
        web_asset = rel.startswith("launcher/web/")
        target = (resource / rel).resolve()
        if not target.is_relative_to(web_root if web_asset else resource):
            raise ValueError(f"文件路径越界：{rel}")
        if not target.is_file():
            raise ValueError(f"文件不存在：{rel}")
        if _sha256(target) != str(expected).lower():
            raise ValueError(f"SHA-256 不匹配：{rel}")
        if not web_asset:
            verified_rels.add(rel)
    return frozenset(verified_rels)


def _activate_hot_updated_launcher(install_root: Path, builtin_build: int) -> bool:
    release_manifest = _release_manifest()
    if release_manifest is not None:
        vars(release_manifest)["HOT_LAUNCHER_ACTIVE"] = False
        vars(release_manifest)["HOT_WEB_ROOT"] = None

    try:
        resource = (install_root / "resource").resolve()
        state_file = resource / "update_state.json"
        if not state_file.exists():
            return False
        state = json.loads(state_file.read_text(encoding="utf-8"))
        if not isinstance(state, dict):
            raise ValueError("update_state.json 顶层必须是 JSON 对象")
        state_build = int(state.get("build") or 0)
        if state_build <= builtin_build:
            return False
        web_root = (resource / "launcher" / "web").resolve()
        if not web_root.is_relative_to(resource):
            raise ValueError("launcher/web 路径超出 resource 目录")
        # Legacy states only tracked Python modules. They still need a matching UI.
        index = web_root / "index.html"
        if not index.is_file() or not index.resolve().is_relative_to(web_root):
            raise ValueError("launcher/web/index.html 缺失或路径越界")
        verified_rels = _verified_launcher_modules(resource, web_root, state.get("launcher_hashes"))
        finder = _VerifiedResourceLauncherFinder(resource, verified_rels)
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        _warn_hot_update_failure(install_root, exc)
        return False

    sys.meta_path.insert(0, finder)
    if release_manifest is not None:
        vars(release_manifest)["HOT_LAUNCHER_ACTIVE"] = True
        vars(release_manifest)["HOT_WEB_ROOT"] = str(web_root)
    for loaded in [k for k in list(sys.modules) if k == "launcher" or k.startswith("launcher.")]:
        if loaded != "launcher.release_manifest":
            sys.modules.pop(loaded, None)
    return True


def boot() -> int:
    if getattr(sys, "frozen", False):
        install_root = Path(sys.executable).resolve().parent
        from launcher.app_updater import APP_BUILD, apply_pending_exe_if_ready, cleanup_old_exe_backups

        # This module alone survives the launcher reload. Its build belongs to the frozen EXE.
        release_manifest = _release_manifest()
        if release_manifest is not None:
            vars(release_manifest).setdefault("BUILTIN_EXE_BUILD", int(APP_BUILD))

        cleanup_old_exe_backups(install_root)
        apply_pending_exe_if_ready(install_root)
        _activate_hot_updated_launcher(install_root, APP_BUILD)
    else:
        root = str(Path(__file__).resolve().parent.parent)
        if root not in sys.path:
            sys.path.insert(0, root)

    from launcher.voice_extractor_desktop import main

    return main()


if __name__ == "__main__":
    raise SystemExit(boot())
