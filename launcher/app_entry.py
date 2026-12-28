"""Hot-reloadable PyInstaller entrypoint that activates SHA-256-verified incremental launcher updates."""
from __future__ import annotations

import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
from pathlib import Path
import sys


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


def _activate_hot_updated_launcher(install_root: Path, builtin_build: int) -> bool:
    from launcher.app_updater import load_update_state

    resource = install_root / "resource"
    state_file = resource / "update_state.json"
    desktop_py = resource / "launcher" / "voice_extractor_desktop.py"
    if not state_file.is_file() or not desktop_py.is_file():
        return False
    verified_rels: set[str] = set()
    try:
        state = load_update_state(install_root)
        state_build = int(state.get("build") or 0)
        if state_build <= builtin_build:
            return False
        hashes = state.get("launcher_hashes") or {}
        if not isinstance(hashes, dict) or "launcher/voice_extractor_desktop.py" not in hashes:
            return False
        for rel, expected in hashes.items():
            rel_s = str(rel)
            if rel_s.startswith("launcher/web/") and not rel_s.endswith(".py"):
                # Static assets may be tracked alongside modules but are never import candidates.
                continue
            if not (rel_s.startswith("launcher/") and rel_s.endswith(".py")):
                return False
            target = (resource / rel_s).resolve()
            if not target.is_relative_to(resource.resolve()) or not target.is_file():
                return False
            if _sha256(target) != str(expected).lower():
                return False
            verified_rels.add(rel_s)
    except (OSError, ValueError, TypeError):
        return False

    sys.meta_path.insert(0, _VerifiedResourceLauncherFinder(resource, frozenset(verified_rels)))
    for loaded in [k for k in list(sys.modules) if k == "launcher" or k.startswith("launcher.")]:
        if loaded != "launcher.release_manifest":
            sys.modules.pop(loaded, None)
    return True


def boot() -> int:
    if getattr(sys, "frozen", False):
        install_root = Path(sys.executable).resolve().parent
        from launcher.app_updater import APP_BUILD, apply_pending_exe_if_ready, cleanup_old_exe_backups

        # This module alone survives the launcher reload. Its build belongs to the frozen EXE.
        try:
            from launcher import release_manifest
        except ImportError:
            pass
        else:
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
