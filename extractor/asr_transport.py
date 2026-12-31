"""WAV and multipart encoding, and verbose JSON parsing shared by ASR backends."""
from __future__ import annotations

import io
import math
from urllib import request
import uuid
import wave

from .languages import normalize_stt_language


def _wav(pcm):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        output.writeframes(pcm)
    return stream.getvalue()


def samples_to_wav16k_bytes(samples) -> bytes:
    pcm = (samples.clip(-1, 1) * 32768).round().clip(-32768, 32767).astype("<i2")
    return _wav(pcm.tobytes())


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
