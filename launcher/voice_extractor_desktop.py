"""Voice Extractor desktop entry: native WinForms + WebView2 Studio window."""
from __future__ import annotations

import importlib.abc
import importlib.util
import os
import sys
import time
from pathlib import Path

_LAUNCHER_DIR = str(Path(__file__).resolve().parent)
if _LAUNCHER_DIR not in sys.path:
    sys.path.insert(0, _LAUNCHER_DIR)

_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)


class _ResourceExtractorFinder(importlib.abc.MetaPathFinder):
    """Serve hot-updated `resource/extractor/` modules ahead of PyiFrozenImporter."""

    _ve_resource_extractor = True

    def __init__(self, extractor_dir: Path) -> None:
        self.extractor_dir = extractor_dir.resolve()

    def find_spec(self, fullname: str, path=None, target=None):
        if fullname != "extractor" and not fullname.startswith("extractor."):
            return None
        parts = fullname.split(".")[1:]
        try:
            resolved = self.extractor_dir.joinpath(*parts).resolve()
        except OSError:
            return None
        if not resolved.is_relative_to(self.extractor_dir):
            return None
        init_py = resolved / "__init__.py"
        if init_py.is_file():
            return importlib.util.spec_from_file_location(
                fullname,
                str(init_py),
                submodule_search_locations=[str(resolved)],
            )
        mod_py = resolved.with_suffix(".py")
        if parts and mod_py.is_file():
            return importlib.util.spec_from_file_location(fullname, str(mod_py))
        return None


def _activate_resource_extractor() -> bool:
    if not getattr(sys, "frozen", False):
        return False
    resource_dir = (Path(sys.executable).resolve().parent / "resource").resolve()
    if Path(_ROOT_DIR).resolve() != resource_dir:
        return False
    extractor_dir = (resource_dir / "extractor").resolve()
    if not (extractor_dir / "__init__.py").is_file():
        return False
    if any(getattr(finder, "_ve_resource_extractor", False) for finder in sys.meta_path):
        return True
    insert_at = 1 if sys.meta_path and type(sys.meta_path[0]).__name__ == "_VerifiedResourceLauncherFinder" else 0
    sys.meta_path.insert(insert_at, _ResourceExtractorFinder(extractor_dir))
    for loaded in [name for name in list(sys.modules) if name == "extractor" or name.startswith("extractor.")]:
        sys.modules.pop(loaded, None)
    return True


_activate_resource_extractor()


def _record_crash(exc_text: str) -> Path | None:
    try:
        base = (
            Path(sys.executable).resolve().parent
            if getattr(sys, "frozen", False)
            else Path(__file__).resolve().parent.parent
        )
        log_dir = base / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        crash_path = log_dir / "desktop_crash.log"
        with crash_path.open("a", encoding="utf-8") as handle:
            handle.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}]\n{exc_text}\n")
        try:
            from launcher.feedback import startup_error
            startup_error(log_dir, exc_text)
        except Exception as exc:
            print(f'启动反馈记录失败：{type(exc).__name__}', file=sys.stderr)
        return crash_path
    except OSError:
        return None


def _show_startup_error(message: str) -> None:
    if sys.platform != "win32":
        print(message, file=sys.stderr)
        return
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(0, message, "Voice Extractor 启动失败", 0x10)
    except Exception:
        pass


def main(argv=None) -> int:
    import argparse
    import traceback

    parser = argparse.ArgumentParser(description="Voice Extractor", allow_abbrev=False)
    parser.add_argument("--dev-port", type=int, default=0, help="Web Studio 本地端口")
    parser.add_argument("--no-browser", action="store_true", help="启动 Web Studio 服务并输出地址")
    args, _ = parser.parse_known_args(argv)

    try:
        from launcher.studio_window import enable_windows_dpi_awareness, run_studio_app

        enable_windows_dpi_awareness()
        if getattr(sys, "frozen", False):
            from launcher.portable_resources import initialize_portable_process

            install_root = Path(sys.executable).resolve().parent
            initialize_portable_process(install_root)
            os.environ["VOICE_EXTRACT_WAVLM_MODEL"] = str(install_root / "resource/model/speaker/wavlm-base-plus-sv")

        from launcher.studio_server import default_web_root

        if not (default_web_root() / "index.html").is_file():
            raise RuntimeError("缺少 Studio 界面入口文件 launcher/web/index.html")
        return run_studio_app(dev_port=args.dev_port, no_browser=args.no_browser)
    except BaseException:
        detail = traceback.format_exc()
        crash_file = _record_crash(detail)
        summary = detail.strip().splitlines()[-1] if detail.strip() else "未知错误"
        hint = f"\n\n详细日志：{crash_file}" if crash_file else ""
        _show_startup_error(f"Voice Extractor 启动时发生错误：\n{summary}{hint}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
