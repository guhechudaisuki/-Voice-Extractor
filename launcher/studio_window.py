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
from launcher.studio_backend import HEX_COLOR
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


def _set_titlebar_theme(hwnd, theme, backdrop_color=""):
    handle = ctypes.c_void_p(hwnd)
    dark = theme == "dark"
    caption = 0x00171311 if dark else 0x00F7F5F4
    if backdrop_color and HEX_COLOR.fullmatch(backdrop_color):
        caption = int.from_bytes(bytes.fromhex(backdrop_color[1:]), "little")
    text = 0x00F4EFEC if dark else 0x00201814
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

    def apply_theme(value, backdrop_color=""):
        from System import Action

        def apply():
            _set_titlebar_theme(window.native.Handle.ToInt64(), value, backdrop_color)

        if window.native.InvokeRequired:
            window.native.BeginInvoke(Action(apply))
        else:
            apply()

    def attach_window():
        window.native.webview.CoreWebView2InitializationCompleted += initialization_completed
        server.backend.set_native_window_hooks(
            partial(_native_dialog, window), apply_theme,
        )
        _set_titlebar_theme(window.native.Handle.ToInt64(), theme, settings["backdrop_color"] or settings["surface_tint"])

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
        current = server.backend.get_settings()
        apply_theme(current["theme"], current["backdrop_color"] or current["surface_tint"])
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
