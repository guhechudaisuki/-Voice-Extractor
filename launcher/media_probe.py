"""Pure-stdlib FFprobe media stream inspection for GUI and extraction pipeline."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

TEXT_SUBTITLE_CODECS: dict[str, str] = {
    "ass": ".ass",
    "ssa": ".ssa",
    "subrip": ".srt",
    "srt": ".srt",
    "webvtt": ".vtt",
    "mov_text": ".srt",
    "text": ".srt",
}

CONTAINER_MEDIA_SUFFIXES = {".mkv", ".mp4", ".m4v", ".mov", ".webm", ".avi", ".ts", ".m2ts", ".vob", ".mpg", ".mpeg"}

_COMMENTARY_MARKERS = re.compile(
    r"\b(?:commentary|cast|director|staff|audio description)\b"
    r"|评论|評論|副音[轨軌声]|コメンタリー|音声解説|解説音声|音声ガイド|解説放送"
)
_JP_LANGS = {"jpn", "ja", "jp"}
_ZH_LANGS = {"chi", "zho", "zh", "chs", "cht"}
_SIGN_SUB_MARKERS = ("signs", "songs", "sign", "karaoke", "特效", "歌词", "screen")


def win_cli_path(path: str | Path) -> str:
    """Format a filesystem path for non-longPathAware Windows CLI tools (ffmpeg/ffprobe)."""
    raw = str(path)
    if os.name != "nt" or not raw or raw.startswith(("\\\\?\\", "\\\\.\\")):
        return raw
    resolved = os.path.abspath(raw)
    if len(resolved) < 240:
        return raw
    if resolved.startswith("\\\\"):
        return "\\\\?\\UNC\\" + resolved[2:]
    return "\\\\?\\" + resolved


def resolve_ffprobe(ffprobe_path: str | Path | None = None) -> Path:
    """Locate ffprobe.exe from explicit path, environment, or sibling of ffmpeg."""
    candidates: list[Path] = []
    if ffprobe_path:
        candidates.append(Path(ffprobe_path))
    env_probe = os.environ.get("VOICE_EXTRACT_FFPROBE")
    if env_probe:
        candidates.append(Path(env_probe))
    env_ffmpeg = os.environ.get("VOICE_EXTRACT_FFMPEG")
    if env_ffmpeg:
        ff = Path(env_ffmpeg)
        candidates.append(ff.with_name("ffprobe.exe" if ff.suffix.lower() == ".exe" else "ffprobe"))
    root = Path(__file__).resolve().parents[1]
    candidates.extend([
        root / "resource" / "tools" / "ffprobe.exe",
        root / "tools" / "ffprobe.exe",
        root.parent / "tools" / "ffprobe.exe",
    ])
    for cand in candidates:
        if cand.is_file():
            return cand
    return Path("ffprobe")


def _format_audio_label(stream: dict) -> str:
    parts = [f"#{stream['stream_index']}"]
    if stream.get("language"):
        parts.append(str(stream["language"]).upper())
    if stream.get("codec"):
        parts.append(str(stream["codec"]).upper())
    if stream.get("channels"):
        parts.append(f"{stream['channels']}ch")
    if stream.get("title"):
        parts.append(str(stream["title"]))
    if stream.get("default"):
        parts.append("[默认]")
    return " · ".join(parts)


def _format_subtitle_label(stream: dict) -> str:
    parts = [f"内封 #{stream['stream_index']}"]
    if stream.get("language"):
        parts.append(str(stream["language"]).upper())
    if stream.get("codec"):
        parts.append(str(stream["codec"]).upper())
    if stream.get("title"):
        parts.append(str(stream["title"]))
    if stream.get("default"):
        parts.append("[默认]")
    return " · ".join(parts)


def parse_ffprobe_streams(payload: dict) -> dict[str, list[dict]]:
    """Parse raw ffprobe JSON stream payload into normalized audio and subtitle lists."""
    audio: list[dict] = []
    subtitles: list[dict] = []
    audio_ordinal = 0
    sub_ordinal = 0
    for raw in payload.get("streams") or ():
        if not isinstance(raw, dict):
            continue
        codec_type = str(raw.get("codec_type") or "").lower()
        tags = raw.get("tags") or {}
        if not isinstance(tags, dict):
            tags = {}
        disp = raw.get("disposition") or {}
        if not isinstance(disp, dict):
            disp = {}
        lang = str(tags.get("language") or tags.get("LANGUAGE") or "").strip().lower()
        title = str(tags.get("title") or tags.get("TITLE") or "").strip()
        codec = str(raw.get("codec_name") or "").strip().lower()
        stream_idx = int(raw.get("index", 0))
        is_default = bool(disp.get("default"))

        if codec_type == "audio":
            entry = {
                "stream_index": stream_idx,
                "audio_ordinal": audio_ordinal,
                "codec": codec,
                "channels": int(raw.get("channels") or 0),
                "sample_rate": int(raw.get("sample_rate") or 0),
                "language": lang,
                "title": title,
                "default": is_default,
                "comment": bool(disp.get("comment")),
                "descriptions": bool(disp.get("descriptions")),
                "visual_impaired": bool(disp.get("visual_impaired")),
            }
            entry["label"] = _format_audio_label(entry)
            audio.append(entry)
            audio_ordinal += 1
        elif codec_type == "subtitle":
            ext = TEXT_SUBTITLE_CODECS.get(codec, "")
            entry = {
                "stream_index": stream_idx,
                "subtitle_ordinal": sub_ordinal,
                "codec": codec,
                "language": lang,
                "title": title,
                "default": is_default,
                "is_text": bool(ext),
                "ext": ext,
            }
            entry["label"] = _format_subtitle_label(entry)
            subtitles.append(entry)
            sub_ordinal += 1
    return {"audio": audio, "subtitles": subtitles}


def probe_media_streams(path: Path, *, ffprobe_path: str | Path | None = None, timeout: float = 15.0) -> dict[str, list[dict]]:
    """Probe audio and subtitle streams of a media file using ffprobe."""
    probe_bin = resolve_ffprobe(ffprobe_path)
    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        result = subprocess.run(
            [
                str(probe_bin),
                "-v",
                "error",
                "-show_entries",
                "stream=index,codec_type,codec_name,channels,sample_rate:stream_tags=language,title"
                ":stream_disposition=default,comment,descriptions,visual_impaired",
                "-of",
                "json",
                win_cli_path(path),
            ],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
            timeout=timeout,
        )
        if result.returncode != 0 or not result.stdout.strip():
            return {"audio": [], "subtitles": []}
        payload = json.loads(result.stdout)
        return parse_ffprobe_streams(payload)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return {"audio": [], "subtitles": []}


def _is_commentary(stream: dict) -> bool:
    title = str(stream.get("title") or "").lower()
    disp = stream.get("disposition") or stream
    return (any(disp.get(flag) for flag in ("comment", "descriptions", "visual_impaired"))
            or _COMMENTARY_MARKERS.search(title) is not None)


def select_default_audio_stream(audio_streams: list[dict]) -> dict | None:
    """Pick Japanese main dialogue track, avoiding commentary tracks when possible."""
    if not audio_streams:
        return None

    def rank(item: dict) -> tuple[int, int, int, int]:
        commentary = 1 if _is_commentary(item) else 0
        lang = str(item.get("language") or "").lower()
        is_jp = 0 if lang in _JP_LANGS else 1
        is_def = 0 if item.get("default") else 1
        return (commentary, is_jp, is_def, int(item.get("stream_index", 0)))

    return min(audio_streams, key=rank)


def select_best_embedded_subtitle(sub_streams: list[dict]) -> dict | None:
    """Pick the best text-based embedded subtitle track (prefer ASS/SSA, JP/ZH, dialogue)."""
    text_subs = [s for s in sub_streams if s.get("is_text")]
    if not text_subs:
        return None

    def rank(item: dict) -> tuple[int, int, int, int, int]:
        title = str(item.get("title") or "").lower()
        signs_only = 1 if any(m in title for m in _SIGN_SUB_MARKERS) else 0
        ext = str(item.get("ext") or "")
        format_rank = 0 if ext in {".ass", ".ssa"} else 1
        lang = str(item.get("language") or "").lower()
        lang_rank = 0 if lang in _JP_LANGS else 1 if lang in _ZH_LANGS else 2
        is_def = 0 if item.get("default") else 1
        return (signs_only, format_rank, lang_rank, is_def, int(item.get("stream_index", 0)))

    return min(text_subs, key=rank)
