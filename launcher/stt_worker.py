"""ASR worker for Studio's UTF-8 JSON Lines protocol."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time


def _request_lines(stdin_fd):
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        import msvcrt

        msvcrt.setmode(stdin_fd, os.O_BINARY)
        handle = msvcrt.get_osfhandle(stdin_fd)
        peek = ctypes.WinDLL("kernel32", use_last_error=True).PeekNamedPipe
        peek.argtypes = (wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
                         ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD),
                         ctypes.POINTER(wintypes.DWORD))
        peek.restype = wintypes.BOOL
        available = wintypes.DWORD()
    else:
        import select

    pending = bytearray()
    while True:
        newline = pending.find(b"\n")
        if newline >= 0:
            line = pending[:newline]
            del pending[:newline + 1]
            yield line
            continue

        size = 65536
        if os.name == "nt":
            deadline = time.monotonic() + 180
            while True:
                if not peek(handle, None, 0, None, ctypes.byref(available), None):
                    error = ctypes.get_last_error()
                    if error in (109, 233):  # ERROR_BROKEN_PIPE / ERROR_PIPE_NOT_CONNECTED
                        return
                    raise ctypes.WinError(error)
                if available.value:
                    size = min(available.value, size)
                    break
                if time.monotonic() >= deadline:
                    return
                time.sleep(0.05)
        elif not select.select([stdin_fd], [], [], 180)[0]:
            return
        chunk = os.read(stdin_fd, size)
        if not chunk:
            return
        pending.extend(chunk)


def main():
    asr_api_key = os.environ.pop("VOICE_EXTRACT_ASR_API_KEY", "")
    # Isolate the protocol at descriptor level, including native library output.
    output = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", newline="\n")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    model = None
    active_spec = None
    try:
        for line in _request_lines(sys.stdin.fileno()):
            request_id = None
            try:
                request = json.loads(line.decode("utf-8"))
                request_id = request["id"]
                audio = Path(request["audio_path"])
                if not audio.is_absolute() or not audio.is_file():
                    raise ValueError("识别音频不存在或路径无效")
                from extractor.asr_backend import ASRTranscriber
                from extractor.languages import normalize_stt_language
                from extractor.model_pool import MODEL_POOL

                hint = normalize_stt_language(request.get("language"))
                config = request.get("asr_api_config") or {}
                spec = (request.get("asr_engine") or "whisper", request.get("asr_model") or "whisper_turbo",
                        request.get("asr_model_path") or "", config.get("base_url"), config.get("model"))
                if model is None or spec != active_spec:
                    if model is not None:
                        model = None
                        MODEL_POOL.clear()
                    model = ASRTranscriber(asr_engine=spec[0], asr_model=spec[1], asr_model_path=spec[2],
                                           asr_api_config=dict(base_url=spec[3], model=spec[4], api_key=asr_api_key))
                    active_spec = spec
                result = model.transcribe_single_clip(audio, language=hint)
                reply = {"id": request_id, "ok": True, "text": result["text"], "language": result["language"].upper()}
            except Exception as exc:
                reply = {"id": request_id, "ok": False, "error": str(exc)}
            output.write(json.dumps(reply, ensure_ascii=False) + "\n")
            output.flush()
    finally:
        if model is not None:
            from extractor.model_pool import MODEL_POOL

            model = None
            MODEL_POOL.clear()
        output.close()


if __name__ == "__main__":
    main()
