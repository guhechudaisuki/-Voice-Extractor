"""Loopback-only HTTP, byte ranges and server-sent events for Web Studio."""
from __future__ import annotations

from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
import os
from pathlib import Path
import queue
import re
import secrets
import subprocess
import sys
import threading
from urllib.parse import parse_qs, unquote, urlsplit

from launcher.studio_backend import (
    AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, MEDIA_EXTENSIONS, SUBTITLE_SUFFIXES, BusyError, StudioBackend,
    ResourceNotFoundError, ReviewConflictError, _relative, media_path, pick_files, pick_folder, pick_save_file,
)

_TYPES = {
    ".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
    ".js": "application/javascript", ".mjs": "application/javascript", ".svg": "image/svg+xml",
    ".png": "image/png", ".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac",
    ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".bmp": "image/bmp",
    ".m4a": "audio/mp4", ".aac": "audio/aac", ".ogg": "audio/ogg", ".wma": "audio/x-ms-wma",
    ".mp4": "video/mp4", ".mkv": "video/x-matroska", ".avi": "video/x-msvideo", ".mov": "video/quicktime",
    ".webm": "video/webm", ".m4v": "video/mp4",
}
_PICK_TYPES = {
    "audio": ("音频文件", AUDIO_EXTENSIONS), "media": ("音频或视频文件", MEDIA_EXTENSIONS),
    "subtitle": ("字幕文件", SUBTITLE_SUFFIXES), "zip": ("ZIP 文件", {".zip"}),
    "image": ("背景图片", IMAGE_EXTENSIONS),
    "json": ("外观预设文件", {".json"}),
    "vocal_model": ("人声分离模型权重", {".pth", ".ckpt", ".safetensors"}),
    "yaml": ("模型配置文件", {".yaml", ".yml"}),
}


def _range(header, size):
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip(), re.IGNORECASE)
    if not match or size <= 0 or not any(match.groups()):
        raise ValueError("无效的字节范围")
    start, end = match.groups()
    if not start:
        amount = int(end)
        if amount < 1:
            raise ValueError("无效的字节范围")
        return max(size - amount, 0), size - 1
    first, last = int(start), min(int(end), size - 1) if end else size - 1
    if first > last or first >= size:
        raise ValueError("请求的范围超过文件大小")
    return first, last


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"不支持的 JSON 类型：{type(value).__name__}")


class _RequestError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def default_web_root() -> Path:
    module_dir = Path(__file__).resolve().parent
    if not getattr(sys, "frozen", False):
        return module_dir / "web"

    manifest = sys.modules.get("launcher.release_manifest")
    if manifest is not None and not hasattr(manifest, "HOT_LAUNCHER_ACTIVE"):
        # The 1.4.0 shell only records activation in its verified import finder.
        for finder in sys.meta_path:
            if (getattr(finder, "launcher_dir", None) == module_dir
                    and "launcher/studio_server.py" in (getattr(finder, "verified_rels", None) or ())):
                manifest.HOT_LAUNCHER_ACTIVE = True
                manifest.HOT_WEB_ROOT = str(module_dir / "web")
                break
    if getattr(manifest, "HOT_LAUNCHER_ACTIVE", False) is True:
        hot_web = getattr(manifest, "HOT_WEB_ROOT", None)
        if hot_web and (Path(hot_web) / "index.html").is_file():
            return Path(hot_web)
    if hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS) / "launcher" / "web"
    return module_dir / "web"


class StudioServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, port: int = 0, *, backend: StudioBackend | None = None, web_root: Path | None = None):
        self.backend = backend if backend is not None else StudioBackend()
        self.token = secrets.token_urlsafe(24)
        self.shutdown_requested = self.backend.shutdown_requested
        self.web_root = (web_root or default_web_root()).resolve()
        self._thread = None
        super().__init__(("127.0.0.1", port), StudioRequestHandler)

    @property
    def origin(self):
        return f"http://127.0.0.1:{self.server_port}"

    @property
    def cookie_name(self):
        # Browsers share cookies across all ports on the same host.
        return f"ve_token_{self.server_port}"

    @property
    def url(self):
        return f"{self.origin}/?token={self.token}"

    def start(self):
        if self._thread is not None:
            raise RuntimeError("本地服务已启动")
        self._thread = threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.2},
                                        name="studio-http", daemon=True)
        self._thread.start()
        return self

    def _signal_shutdown(self):
        self.shutdown_requested.set()
        self.backend.events.publish("heartbeat", {"closing": True})

    def request_shutdown(self):
        self._signal_shutdown()
        threading.Thread(target=self.shutdown, daemon=True).start()

    def close(self):
        self._signal_shutdown()
        if self._thread and self._thread.is_alive():
            self.shutdown()
            self._thread.join()
        self.server_close()
        self.backend.close()


class StudioRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        # Default access logs include the token and private media paths.
        pass

    def _headers(self, status, content_type, size=None, **headers):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        for key, value in headers.items():
            self.send_header(key, str(value))
        if size is not None:
            self.send_header("Content-Length", str(size))
        if self._set_cookie:
            session = f"{self.server.cookie_name}={self.server.token}"
            self.send_header("Set-Cookie", f"{session}; Path=/; HttpOnly; SameSite=Strict")
        self.end_headers()

    def _json(self, status, value, **headers):
        payload = json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=_json_default, allow_nan=False).encode("utf-8")
        self._headers(status, "application/json; charset=utf-8", len(payload), **{"Cache-Control": "no-store", **headers})
        if self.command != "HEAD":
            self.wfile.write(payload)

    def _auth(self, path, query):
        server = self.server
        if self.headers.get("Host") != server.origin[len("http://"):]:
            raise _RequestError(403, "无效的本地主机")
        origin = self.headers.get("Origin")
        if origin is not None and origin != server.origin:
            raise _RequestError(403, "请求来源不匹配")
        def matches(candidate):
            return bool(candidate and candidate.isascii() and secrets.compare_digest(candidate, server.token))
        query_ok = matches(query.get("token", [""])[0])
        cookies = SimpleCookie()
        try:
            cookies.load(self.headers.get("Cookie", ""))
        except CookieError:
            pass
        session = cookies.get(server.cookie_name)
        if not (query_ok or matches(self.headers.get("X-VE-Token")) or (session and matches(session.value))):
            raise _RequestError(403, "会话令牌无效")
        self._set_cookie = path == "/" and query_ok and self.command == "GET"

    def _body(self, path):
        if self.headers.get("Transfer-Encoding"):
            raise _RequestError(400, "不支持分块请求")
        length = int(self.headers.get("Content-Length", "0"))
        max_mib = 36 if path == "/api/themes/save" else 32
        if not 0 <= length <= max_mib * 1024 * 1024:
            raise _RequestError(413, "请求体过大")
        if not length:
            return {}
        if self.headers.get_content_type() != "application/json":
            raise _RequestError(415, "请求体必须为 application/json")
        value = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("请求体必须为 JSON 对象")
        return value

    def _file(self, path, media=False, cache_control=None):
        if not path.is_file():
            raise _RequestError(404, f"文件不存在：{path.name}")
        with path.open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            mime = _TYPES.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self._stream(stream, size, mime, media, cache_control)

    def _stream(self, stream, size, mime, media, cache_control=None):
        cache = {"Cache-Control": cache_control or ("private, no-store" if media else "no-cache")}
        start, end, status = 0, size - 1, 200
        if media:
            cache["Accept-Ranges"] = "bytes"
            if self.headers.get("Range") is not None:
                try:
                    start, end = _range(self.headers["Range"], size)
                except ValueError as exc:
                    self._json(416, {"ok": False, "error": str(exc)}, **{"Content-Range": f"bytes */{size}", **cache})
                    return
                cache["Content-Range"] = f"bytes {start}-{end}/{size}"
                status = 206
        count = end - start + 1
        self._headers(status, mime, count, **cache)
        if self.command != "HEAD":
            stream.seek(start)
            while count:
                block = stream.read(min(256 * 1024, count))
                if not block:
                    self.close_connection = True
                    break
                self.wfile.write(block)
                count -= len(block)

    def _events(self):
        hub = self.server.backend.events
        subscriber = hub.subscribe()
        try:
            self._headers(200, "text/event-stream; charset=utf-8", **{
                "Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no",
            })
            self.wfile.write(b": connected\n\n")
            self.wfile.flush()
            while not self.server.shutdown_requested.is_set():
                try:
                    name, data = subscriber.get(timeout=15)
                except queue.Empty:
                    frame = ": keep-alive\n\n"
                else:
                    payload = json.dumps(data, ensure_ascii=False, default=_json_default, separators=(",", ":"))
                    frame = f"event: {name}\ndata: {payload}\n\n"
                self.wfile.write(frame.encode("utf-8"))
                self.wfile.flush()
        finally:
            self.close_connection = True
            hub.unsubscribe(subscriber)

    def _get(self, path, query):
        backend = self.server.backend
        if path == "/api/bootstrap/state":
            return backend.bootstrap_state()
        if path == "/api/jobs/state":
            return backend.jobs_state()
        if path == "/api/settings":
            return backend.get_settings()
        if path == "/api/themes":
            return backend.list_theme_presets()
        if path == "/api/updates/check":
            repair = query.get("repair", ["0"])[0].strip().lower() in ("1", "true", "yes")
            return backend.check_updates(allow_repair=repair)
        if path == "/api/batches":
            return backend.batches()
        if path == "/api/waveform":
            bounds = {key: float(query[key][0]) for key in ("start", "end") if key in query}
            return backend.get_waveform_peaks(query.get("path", [""])[0], int(query.get("bins", ["480"])[0]), **bounds)
        match = re.fullmatch(r"/api/batches/([^/]+)(/speakers/discover)?", path)
        if match:
            if match[2]:
                return backend.discover_speakers(match[1])
            return backend.batch_detail(match[1])
        raise _RequestError(404, "接口不存在")

    def _post(self, path, data):
        backend = self.server.backend
        if path == "/api/heartbeat":
            return backend.heartbeat()
        if path == "/api/shutdown":
            return {"closing": True}
        if path == "/api/bootstrap/remove-model":
            return backend.remove_asr_model(data)
        if path == "/api/bootstrap/remove-vocal-separator":
            return backend.remove_vocal_separator_model(data)
        if path == "/api/bootstrap/remove-group":
            return backend.remove_model_group(data)
        if path == "/api/asr/test":
            return backend.test_asr_api(data)
        if path == "/api/llm/test":
            return backend.test_llm(data)
        if path in ("/api/bootstrap/scan", "/api/bootstrap/install"):
            return backend.bootstrap(path.rsplit("/", 1)[1], data)
        if path == "/api/dialog/pick-folder":
            return pick_folder(data.get("title") or "选择文件夹", data.get("initial_dir"))
        if path in ("/api/dialog/pick-files", "/api/dialog/save-file"):
            save = path.endswith("/save-file")
            kind = data.get("kind", "zip" if save else "media")
            if kind not in _PICK_TYPES:
                raise ValueError("未知文件类型")
            title, extensions = _PICK_TYPES[kind]
            types = [(title, " ".join("*" + ext for ext in sorted(extensions)))]
            if save:
                default_ext = "." + kind if kind in ("zip", "json") else ""
                return pick_save_file(data.get("title") or "保存文件", data.get("default_ext") or default_ext,
                                      data.get("initial_file") or "", types)
            return pick_files(data.get("title") or "选择文件", types, data.get("multiple", True))
        if path == "/api/open-path":
            if not data.get("path"):
                raise ValueError("请选择路径")
            target = Path(data["path"]).expanduser().resolve(strict=True)
            if os.name != "nt":
                raise ValueError("打开资源管理器需要 Windows")
            # Explorer can shell-execute files. Always reveal files in their parent.
            args = ["/select,", str(target)] if data.get("select") or target.is_file() else [str(target)]
            subprocess.Popen(["explorer.exe", *args])
            return {"path": str(target)}
        if path == "/api/media/probe":
            return backend.probe(data.get("paths"))
        if path == "/api/media/expand-paths":
            return backend.expand_paths(data.get("paths"))
        if path == "/api/media/scan-folder":
            return backend.scan_folder(data.get("folder"))
        if path == "/api/jobs/start":
            return backend.start_job(data)
        if path == "/api/jobs/cancel":
            return backend.cancel_job()
        if path == "/api/maintenance/clear-work":
            return backend.clear_work()
        if path == "/api/settings":
            return backend.set_settings(data)
        if path == "/api/themes/save":
            return backend.save_theme_preset(data)
        if path == "/api/themes/apply":
            return backend.apply_theme_preset(data.get("file"))
        if path == "/api/themes/delete":
            return backend.delete_theme_preset(data.get("file"))
        if path == "/api/themes/import":
            return backend.import_theme_preset(data.get("path"))
        if path == "/api/themes/export":
            return backend.export_theme_preset(data.get("path"), data)
        if path == "/api/background/set":
            return backend.set_background_image(data.get("path"))
        if path == "/api/background/clear":
            return backend.clear_background_image()
        if path == "/api/updates/apply":
            return backend.apply_updates(data)
        if path == "/api/runtime/switch":
            return backend.switch_runtime(data)
        if path == "/api/corpus/merge":
            return backend.merge_corpus(data)
        if path == "/api/batches/import-folder":
            return backend.import_audio_folder(data.get("folder"))
        match = re.fullmatch(r"/api/batches/([^/]+)/(review|stt|llm-correct|seeds|export|undo-edit|segments/(?:split|merge|reassign|create|excise)|speakers/(rename|merge|export-seeds))", path)
        if match:
            name, action, speaker_action = match.groups()
            if action == "undo-edit":
                return backend.undo_batch_edit(name, data["op_id"]) if "op_id" in data else backend.undo_batch_edit(name)
            if action == "llm-correct":
                return backend.correct_batch_with_llm(name, data)
            if action == "stt":
                return backend.transcribe_batch_segments(name, data)
            if action == "review":
                return backend.save_review(name, data)
            if action == "seeds":
                return backend.save_seeds(name, data)
            if action == "export":
                return backend.export(name, data)
            if action == "segments/split":
                return backend.split_segment(name, data)
            if action == "segments/merge":
                return backend.merge_segments(name, data)
            if action == "segments/reassign":
                return backend.reassign_segments(name, data)
            if action == "segments/create":
                return backend.create_segment_from_context(name, data)
            if action == "segments/excise":
                return backend.excise_segment_intervals(name, data)
            if speaker_action == "export-seeds":
                return backend.export_seeds(name, data)
            return backend.change_speaker(name, speaker_action, data)
        raise _RequestError(404, "接口不存在")

    def _dispatch(self):
        self._set_cookie = False
        error_fields = {"ok": False}
        try:
            url = urlsplit(self.path)
            path, query = unquote(url.path, errors="strict"), parse_qs(url.query)
            self._auth(path, query)
            if self.command == "POST":
                data = self._post(path, self._body(path))
            elif path == "/api/background":
                image = self.server.backend.get_background_image_path()
                if image is None:
                    raise _RequestError(404, "未设置背景图片")
                self._file(image, cache_control="private, max-age=300")
                return
            elif path == "/api/media":
                self._file(media_path(query.get("path", [""])[0]), media=True)
                return
            elif path == "/api/media-slice":
                wav = self.server.backend.get_media_slice_wav(
                    query["path"][0], float(query["start"][0]), float(query["end"][0]),
                )
                with io.BytesIO(wav) as stream:
                    self._stream(stream, len(wav), "audio/wav", media=True)
                return
            elif path == "/api/video-slice":
                payload, mime = self.server.backend.get_video_slice_mp4(
                    query["path"][0], float(query["start"][0]), float(query["end"][0]),
                )
                with io.BytesIO(payload) as stream:
                    self._stream(stream, len(payload), mime, media=True)
                return
            elif path == "/api/events" and self.command == "GET":
                self._events()
                return
            elif path.startswith("/api/"):
                data = self._get(path, query)
            else:
                self._file(_relative(self.server.web_root, path[1:] or "index.html"))
                return
            self._json(200, {"ok": True, "data": data})
            if path == "/api/shutdown" and self.command == "POST":
                self.server.request_shutdown()
            return
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
            return
        except _RequestError as exc:
            status, message = exc.status, str(exc)
        except ResourceNotFoundError as exc:
            status, message = 404, str(exc)
        except FileNotFoundError as exc:
            status, message = 500, f"缺少运行所需的文件或程序，请检查安装环境：{exc}"
        except PermissionError as exc:
            status, message = 403, str(exc)
        except ReviewConflictError as exc:
            status, message = HTTPStatus.CONFLICT, str(exc)
            error_fields = {"code": "review_conflict", "review_revision": exc.review_revision}
        except BusyError as exc:
            status, message = 409, str(exc)
        except RuntimeError as exc:
            status, message = 503, str(exc)
        except (ValueError, TypeError, KeyError, NotADirectoryError) as exc:
            status, message = 400, str(exc)
        except Exception as exc:
            status, message = HTTPStatus.INTERNAL_SERVER_ERROR, str(exc)
        self.close_connection = True
        try:
            self._json(status, {"error": message, **error_fields}, Connection="close")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    do_GET = do_HEAD = do_POST = _dispatch
