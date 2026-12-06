"""Host Studio in a native Windows WebView2 window."""
from __future__ import annotations

import argparse
import ctypes
from functools import partial
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
import threading

from launcher.desktop_bootstrap import APP_VERSION
from launcher.studio_backend import HEX_COLOR, _is_light_hex, _relative_luminance
from launcher.studio_server import StudioServer


def enable_windows_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _resolve_app_icon() -> Path | None:
    bundle = getattr(sys, "_MEIPASS", None)
    if bundle:
        icon = Path(bundle) / "launcher" / "app_icon.ico"
        if icon.is_file():
            return icon
    icon = Path(__file__).resolve().with_name("app_icon.ico")
    return icon if icon.is_file() else None


def _apply_window_icon(native_form, icon_path: Path):
    try:
        if native_form.InvokeRequired:
            from System import Action
            native_form.BeginInvoke(Action(lambda: _apply_window_icon(native_form, icon_path)))
            return
        from System.Drawing import Icon
        icon = Icon(str(icon_path))
        native_form.Icon = icon
        native_form.ShowIcon = True
        native_form.Disposed += lambda sender, args: icon.Dispose()
    except Exception:
        pass

    try:
        from ctypes import wintypes
        user32 = ctypes.WinDLL("user32")
        load_image = user32.LoadImageW
        load_image.argtypes = (wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT,
                               ctypes.c_int, ctypes.c_int, wintypes.UINT)
        load_image.restype = wintypes.HICON
        send = user32.SendMessageW
        send.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
        send.restype = ctypes.c_ssize_t
        destroy = user32.DestroyIcon
        destroy.argtypes = (wintypes.HICON,)
        handles = []
        def release_handles(sender, args):
            for handle in handles:
                destroy(handle)
        native_form.Disposed += release_handles
        hwnd = native_form.Handle.ToInt64()
        for kind, cx, cy in ((0, 49, 50), (1, 11, 12)):  # ICON_SMALL / ICON_BIG, system icon metrics
            handle = load_image(None, str(icon_path), 1, user32.GetSystemMetrics(cx),
                                user32.GetSystemMetrics(cy), 0x0010)  # IMAGE_ICON, LR_LOADFROMFILE
            if handle:
                handles.append(handle)
                send(hwnd, 0x0080, kind, handle)  # WM_SETICON
    except Exception:
        pass


def _apply_titlebar_theme(hwnd, theme, color=None, text_color=None):
    handle = ctypes.c_void_p(hwnd)
    if not isinstance(color, str) or not HEX_COLOR.fullmatch(color):
        color = "#F4F5F7" if theme == "light" else "#111317"
    dark = not _is_light_hex(color)
    background_luminance = _relative_luminance(color)

    def contrast(candidate):
        luminance = _relative_luminance(candidate)
        return (max(background_luminance, luminance) + 0.05) / (min(background_luminance, luminance) + 0.05)

    if not isinstance(text_color, str) or not HEX_COLOR.fullmatch(text_color) or contrast(text_color) < 4.5:
        text_color = max(("#F3F4F6", "#181A1F"), key=contrast)
    caption = int.from_bytes(bytes.fromhex(color[1:]), "little")
    text = int.from_bytes(bytes.fromhex(text_color[1:]), "little")
    for attribute, value in ((20, dark), (19, dark), (35, caption), (36, text)):
        color = ctypes.c_uint32(value)
        # Older DWM versions ignore unsupported caption/text attributes.
        ctypes.windll.dwmapi.DwmSetWindowAttribute(handle, attribute, ctypes.byref(color), ctypes.sizeof(color))
    ctypes.windll.user32.SetWindowPos(handle, None, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0004 | 0x0020)


def _native_dialog(window, kind, title, **options):
    from System import Action
    from webview import FileDialog

    # create_file_dialog calls ShowDialog(owner) on its calling thread in 6.2.1.
    # Marshal the HTTP request to the owner's STA for the entire modal operation.
    multiple = kind == "askopenfilenames"
    selection = None

    def show():
        nonlocal selection
        filters = []
        extension = options.get("defaultextension", "").lstrip(".")
        for label, patterns in options.get("filetypes", ()):
            globs = patterns.split() if isinstance(patterns, str) else list(patterns)
            if kind == "asksaveasfilename" and extension and extension.isalnum():
                first = "*." + extension
                globs = [first] + [pattern for pattern in globs if pattern != first]
            filters.append(f"{label} ({';'.join(globs)})")

        dialog_type = {"askdirectory": FileDialog.FOLDER, "asksaveasfilename": FileDialog.SAVE}
        selection = window.create_file_dialog(
            dialog_type.get(kind, FileDialog.OPEN),
            directory=options.get("initialdir") or str(Path.home()),
            allow_multiple=multiple, save_filename=options.get("initialfile", ""),
            file_types=filters,
        )

    window.native.Invoke(Action(show))
    if multiple:
        return selection or ()
    return selection[0] if selection else None


def _run_native_window(server):
    if sys.platform != "win32":
        raise RuntimeError("WebView2 桌面窗口需要 Windows")

    enable_windows_dpi_awareness()
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("VoiceExtractor.Desktop")
    import webview
    from webview.dom import DOMEventHandler

    webview.settings["ALLOW_DOWNLOADS"] = False
    webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
    webview.settings["OPEN_DEVTOOLS_IN_DEBUG"] = False
    settings = server.backend.get_settings()
    theme = settings["theme"]
    background = "#F4F5F7" if theme == "light" else "#111317"
    # WebView2 reads ARGB at startup, before the control applies DefaultBackgroundColor.
    os.environ["WEBVIEW2_DEFAULT_BACKGROUND_COLOR"] = "FF" + background[1:]
    window = webview.create_window(
        title=f"Voice Extractor {APP_VERSION}", url=server.url,
        width=1420, height=880, min_size=(1060, 680), resizable=True,
        background_color=background, text_select=True,
    )
    startup_error = None
    icon_path = _resolve_app_icon()

    def require_edge(renderer):
        nonlocal startup_error
        # WinForms can silently choose MSHTML even with gui="edgechromium".
        if renderer != "edgechromium":
            startup_error = "未找到可用的 Microsoft Edge WebView2 Runtime"
            return False

    def initialization_completed(sender, args):
        nonlocal startup_error
        if not args.IsSuccess:
            startup_error = str(args.InitializationException)
            server.shutdown_requested.set()

    def apply_theme(value, backdrop_color="", text_color=""):
        from System import Action

        def apply():
            _apply_titlebar_theme(window.native.Handle.ToInt64(), value, backdrop_color, text_color)

        if window.native.InvokeRequired:
            window.native.BeginInvoke(Action(apply))
        else:
            apply()

    def attach_window():
        if icon_path:
            _apply_window_icon(window.native, icon_path)
        window.native.webview.CoreWebView2InitializationCompleted += initialization_completed
        server.backend.set_native_window_hooks(
            partial(_native_dialog, window), apply_theme,
        )
        _apply_titlebar_theme(window.native.Handle.ToInt64(), theme, settings["backdrop_color"], settings["text_color"])

    def on_drop(event):
        paths = [
            item["pywebviewFullPath"] for item in event.get("dataTransfer", {}).get("files", [])
            if item.get("pywebviewFullPath")
        ]
        if paths:
            detail = json.dumps({"paths": paths})
            window.evaluate_js(f"window.dispatchEvent(new CustomEvent('ve:native-drop', {{detail: {detail}}}))")

    def bind_drop():
        try:
            document = window.dom.document
            # Element.on also works when Chromium omits an event from its enumerated properties.
            document.on("dragover", DOMEventHandler(lambda event: None, True, True))
            document.on("drop", DOMEventHandler(on_drop, True, True))
        except Exception:
            logging.getLogger(__name__).warning("无法注册原生文件拖放", exc_info=True)

    def watch_shutdown():
        if icon_path:
            _apply_window_icon(window.native, icon_path)
        current = server.backend.get_settings()
        apply_theme(current["theme"], current["backdrop_color"], current["text_color"])
        server.shutdown_requested.wait()
        if not window.events.closed.is_set():
            window.destroy()

    window.events.initialized += require_edge
    window.events.before_show += attach_window
    window.events.shown += watch_shutdown
    window.events.loaded += bind_drop
    storage = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "VoiceExtractor" / "webview2"
    if len(str(storage)) > 120:
        storage = Path(tempfile.gettempdir()) / "ve_wv2"
        if len(str(storage)) > 120:
            storage = Path(os.environ.get("SystemDrive", "C:") + "\\Users\\Public\\ve_wv2")
    storage.mkdir(parents=True, exist_ok=True)
    try:
        webview.start(gui="edgechromium", debug=False, storage_path=str(storage), private_mode=False)
        if startup_error is not None:
            raise RuntimeError(startup_error)
    finally:
        server.backend.set_native_window_hooks(None, None)


def run_studio_app(dev_port: int = 0, no_browser: bool = False) -> int:
    server = StudioServer(port=dev_port)
    try:
        server.start()
        threading.Thread(target=server.backend.prewarm_batches, name="studio-batch-prewarm", daemon=True).start()
        if no_browser:
            print(server.url, flush=True)
            while not server.shutdown_requested.wait(0.4):
                pass  # Timed waits allow Ctrl+C to interrupt Event.wait on Windows.
        else:
            try:
                _run_native_window(server)
            except Exception as exc:
                raise RuntimeError(f"无法启动 Microsoft Edge WebView2 桌面窗口：{exc}") from exc
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="Voice Extractor Studio")
    parser.add_argument("--dev-port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    return run_studio_app(args.dev_port, args.no_browser)


if __name__ == "__main__":
    sys.exit(main())
