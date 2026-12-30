"""Local whisper.cpp inference and WAV transport for the frozen Studio and workers."""
from __future__ import annotations

import atexit
import http.client
import io
import json
import logging
import math
import os
from pathlib import Path
import socket
import subprocess
import threading
import time
from typing import Callable
from urllib import error, request
import uuid
import wave

from .languages import normalize_stt_language, resolve_detected_language, whisper_punctuation_prompt


LOGGER = logging.getLogger(__name__)
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_HOST = "127.0.0.1"
_RUNTIME = Path("tools/whisper-vulkan/whisper-server.exe")


def resolve_vulkan_runtime(install_root: Path | None = None) -> Path:
    from . import config

    configured = os.environ.get("VOICE_EXTRACT_WHISPER_VULKAN_BIN") or config.WHISPER_VULKAN_BIN
    candidates = [Path(configured).expanduser(), config.ASSET_ROOT / _RUNTIME]
    if install_root is not None:
        candidates.append(Path(install_root) / "resource" / _RUNTIME)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"未找到 Whisper Vulkan 推理引擎：{candidates[-1]}")


def resolve_ggml_model(model_spec: str = "whisper_turbo_vulkan", model_path: str = "") -> Path:
    from . import config

    if model_path:
        path = Path(model_path).expanduser()
    elif model_spec == "custom":
        raise FileNotFoundError("请指定本地 Whisper GGML 模型文件或目录")
    elif model_spec in ("whisper_turbo_vulkan", "whisper_turbo", "", None):
        path = Path(os.environ.get("VOICE_EXTRACT_WHISPER_TURBO_GGML") or config.WHISPER_TURBO_GGML).expanduser()
    else:
        path = Path(model_spec).expanduser()
    if path.is_file() and path.suffix.lower() in (".bin", ".gguf"):
        return path.resolve()
    if path.is_dir():
        for pattern in ("ggml-*.bin", "*.gguf", "*.bin"):
            for candidate in sorted(path.glob(pattern)):
                if candidate.is_file():
                    return candidate.resolve()
    raise FileNotFoundError(f"未找到 Whisper GGML 模型（.bin 或 .gguf）：{path}")


def _wav(pcm):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        output.writeframes(pcm)
    return stream.getvalue()


def samples_to_wav16k_bytes(samples) -> bytes:
    pcm = (samples.clip(-1, 1) * 32768).round().clip(-32768, 32767).astype("<i2")
    return _wav(pcm.tobytes())


def audio_file_to_wav16k_bytes(audio_path: Path, ffmpeg_path: Path) -> bytes:
    command = [str(ffmpeg_path), "-nostdin", "-v", "error", "-i", str(audio_path), "-map", "0:a:0",
               "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-f", "s16le", "pipe:1"]
    result = subprocess.run(command, capture_output=True, creationflags=_NO_WINDOW, timeout=120)
    if result.returncode or not result.stdout:
        detail = result.stderr.decode("utf-8", errors="replace").strip()[-500:] or "没有可用音频"
        raise RuntimeError(f"FFmpeg 解码失败：{detail}")
    return _wav(result.stdout)


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _multipart(audio, fields):
    boundary = uuid.uuid4().hex
    body = io.BytesIO()
    for name, value in fields.items():
        body.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    body.write(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="clip.wav"\r\n'
               'Content-Type: audio/wav\r\n\r\n'.encode())
    body.write(audio)
    body.write(f"\r\n--{boundary}--\r\n".encode())
    return body.getvalue(), f"multipart/form-data; boundary={boundary}"


def reported_language(result: dict) -> str:
    for key in ("detected_language", "language"):
        try:
            code = normalize_stt_language(result.get(key))
        except ValueError:
            continue
        if code != "auto":
            return code
    return "auto"


def _timed_words(items):
    if not isinstance(items, list):
        return []
    words = []
    for item in items:
        if not isinstance(item, dict):
            continue
        text = item.get("word") or item.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        try:
            start, end = float(item["start"]), float(item["end"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(start) and math.isfinite(end) and end > max(start, 0):
            words.append(dict(text=text, start=max(start, 0.0), end=end, timing_estimated=False))
    return words


def parse_verbose_json(result: dict) -> tuple[str, str, list[dict]]:
    if not isinstance(result, dict):
        raise ValueError("ASR 返回的不是 JSON 对象")
    raw_segments = result.get("segments")
    raw_text = result.get("text")
    segments = [item for item in raw_segments if isinstance(item, dict)] if isinstance(raw_segments, list) else []
    if isinstance(raw_text, str):
        text = raw_text if raw_text.strip() else "".join(
            item["text"] for item in segments if isinstance(item.get("text"), str)
        )
    elif isinstance(raw_segments, list) and all(
        isinstance(item, dict) and isinstance(item.get("text"), str) for item in raw_segments
    ):
        text = "".join(item["text"] for item in raw_segments)
    else:
        raise ValueError("ASR 响应缺少文本字段")
    words = _timed_words(result.get("words"))
    if not words:
        for segment in segments:
            timed = _timed_words(segment.get("words"))
            if timed:
                words.extend(timed)
            else:
                words.extend(dict(item, timing_estimated=True) for item in _timed_words([segment]))
    return text.strip(), reported_language(result), words


class _ServerFailure(RuntimeError):
    """Startup or transport failure eligible for a single no-GPU retry."""


class WhisperVulkanServer:
    def __init__(self, model_path: Path, runtime_path: Path | None = None, *,
                 on_process_started: Callable[[subprocess.Popen], None] | None = None):
        self.model_path = Path(model_path).resolve()
        self.runtime_path = Path(runtime_path).resolve() if runtime_path else resolve_vulkan_runtime()
        self._on_process_started = on_process_started
        self._opener = request.build_opener(request.ProxyHandler({}), _NoRedirect())
        self._request_lock = threading.Lock()
        self._process_lock = threading.RLock()
        self._closed = threading.Event()
        self._process = None
        self._cpu = False
        atexit.register(self.close)

    def _wait_ready(self, proc, url):
        deadline = time.monotonic() + 45.0
        while not self._closed.is_set():
            code = proc.poll()
            if code is not None:
                raise _ServerFailure(f"whisper-server 启动时退出（退出码 {code}）")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise _ServerFailure("whisper-server 启动超时（45 秒）")
            try:
                with self._opener.open(url + "/health", timeout=min(0.5, remaining)) as response:
                    if response.status == 200 and proc.poll() is None:
                        return
            except error.HTTPError as exc:
                exc.close()
                if exc.code == 404 and proc.poll() is None:
                    return
            except (OSError, http.client.HTTPException):
                if proc.poll() is not None:
                    continue
            self._closed.wait(0.1)
        raise RuntimeError("Whisper 服务已关闭")

    def _ensure_server(self) -> str:
        with self._process_lock:
            if self._closed.is_set():
                raise RuntimeError("Whisper 服务已关闭")
            if self._process is not None:
                code = self._process.poll()
                if code is None:
                    return self._url
                self._process = None
                if code and not self._cpu:
                    raise _ServerFailure(f"whisper-server 意外退出（退出码 {code}）")
            with socket.socket() as listener:
                listener.bind((_HOST, 0))
                port = listener.getsockname()[1]
            self._url = f"http://{_HOST}:{port}"
            command = [str(self.runtime_path), "-m", str(self.model_path), "--host", _HOST,
                       "--port", str(port), "--inference-path", "/inference", "-l", "auto"]
            if self._cpu:
                command.append("-ng")
            env = os.environ.copy()
            env.pop("VOICE_EXTRACT_ASR_API_KEY", None)
            env.pop("VOICE_EXTRACT_LLM_API_KEY", None)
            proc = subprocess.Popen(command, cwd=self.runtime_path.parent, env=env, creationflags=_NO_WINDOW,
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self._process = proc
            if self._on_process_started is not None:
                self._on_process_started(proc)
        self._wait_ready(proc, self._url)
        return self._url

    def _inference(self, url, body, mime, timeout):
        message = request.Request(url + "/inference", data=body, headers={"Content-Type": mime})
        try:
            with self._opener.open(message, timeout=timeout) as response:
                return parse_verbose_json(json.load(response))
        except error.HTTPError as exc:
            exc.close()
            if 500 <= exc.code < 600:
                raise _ServerFailure(f"whisper-server 推理失败（HTTP {exc.code}）") from exc
            raise RuntimeError(f"whisper-server 拒绝请求（HTTP {exc.code}）") from exc
        except (OSError, http.client.HTTPException) as exc:
            if isinstance(getattr(exc, "reason", exc), (TimeoutError, socket.timeout)):
                raise TimeoutError(f"Whisper 推理超时（{timeout:g} 秒）") from exc
            raise _ServerFailure(f"whisper-server 连接中断：{exc}") from exc

    def transcribe_wav_bytes(
        self, wav_bytes: bytes, language: str = "auto", timeout: float = 120.0,
    ) -> tuple[str, str, list[dict]]:
        language = normalize_stt_language(language)
        fields = {"response_format": "verbose_json", "temperature": "0.0", "language": language}
        if language != "auto" and (prompt := whisper_punctuation_prompt(language)):
            fields["prompt"] = prompt
        body, mime = _multipart(wav_bytes, fields)
        with self._request_lock:
            while True:
                try:
                    try:
                        url = self._ensure_server()
                    except (OSError, subprocess.SubprocessError) as exc:
                        raise _ServerFailure(f"Whisper 服务启动失败：{exc}") from exc
                    except Exception:
                        self._stop_process()
                        raise
                    text, detected, words = self._inference(url, body, mime, timeout)
                    return text, resolve_detected_language(text, detected, forced_language=language), words
                except TimeoutError:
                    self._stop_process()
                    raise
                except _ServerFailure as exc:
                    self._stop_process()
                    if self._closed.is_set():
                        raise RuntimeError("Whisper 服务已关闭") from exc
                    if self._cpu:
                        raise
                    self._cpu = True
                    LOGGER.warning("%s，禁用 Vulkan 并切换至 CPU（-ng）重试", exc)

    def transcribe_pcm(self, samples, language="auto"):
        return self.transcribe_wav_bytes(samples_to_wav16k_bytes(samples), language)

    def _stop_process(self):
        with self._process_lock:
            proc, self._process = self._process, None
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

    def close(self):
        self._closed.set()
        self._stop_process()
        atexit.unregister(self.close)
