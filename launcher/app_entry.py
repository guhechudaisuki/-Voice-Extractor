"""Hot-reloadable PyInstaller entrypoint that activates SHA-256-verified incremental launcher updates."""
from __future__ import annotations

import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
from pathlib import Path
import sys


class _VerifiedResourceLauncherFinder(importlib.abc.MetaPathFinder):
    """Serve `launcher` and `launcher.*` from `resource/launcher/` ahead of PyiFrozenImporter."""

    def __init__(self, resource_dir: Path) -> None:
        self.resource_dir = resource_dir.resolve()
        self.launcher_dir = (self.resource_dir / "launcher").resolve()

    def find_spec(self, fullname: str, path=None, target=None):
        if fullname == "launcher":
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


def _activate_hot_updated_launcher(install_root: Path, builtin_build: int) -> bool:
    resource = install_root / "resource"
    state_file = resource / "update_state.json"
    desktop_py = resource / "launcher" / "voice_extractor_desktop.py"
    if not state_file.is_file() or not desktop_py.is_file():
        return False
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
        state_build = int(state.get("build") or 0)
        if state_build <= builtin_build:
            return False
        hashes = state.get("launcher_hashes") or {}
        if not isinstance(hashes, dict) or "launcher/voice_extractor_desktop.py" not in hashes:
            return False
        for rel, expected in hashes.items():
            target = (resource / str(rel)).resolve()
            if not target.is_relative_to(resource.resolve()) or not target.is_file():
                return False
            if _sha256(target) != str(expected).lower():
                return False
    except (OSError, ValueError, TypeError):
        return False

    for p in (str(resource / "launcher"), str(resource)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)

    sys.meta_path.insert(0, _VerifiedResourceLauncherFinder(resource))
    for loaded in [k for k in list(sys.modules) if k == "launcher" or k.startswith("launcher.")]:
        sys.modules.pop(loaded, None)
    return True


def boot() -> int:
    if getattr(sys, "frozen", False):
        install_root = Path(sys.executable).resolve().parent
        from launcher.app_updater import APP_BUILD, cleanup_old_exe_backups

        cleanup_old_exe_backups(install_root)
        _activate_hot_updated_launcher(install_root, APP_BUILD)

    from launcher.voice_extractor_desktop import main

    return main()


if __name__ == "__main__":
    raise SystemExit(boot())
