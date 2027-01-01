"""Unified atomic Desktop settings store honoring VOICE_EXTRACT_DATA_ROOT."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

from extractor.asr_backend import ASR_ENGINES, ASR_PRESETS
from extractor.languages import normalize_stt_language
from extractor.vocal_separator import VOCAL_SEPARATOR_OVERLAPS, VOCAL_SEPARATOR_PRESETS

DEFAULT_SETTINGS: dict[str, object] = {
    "auto_next_on_rate": True,
    "auto_jump_on_create": True,
    "review_show_bottom_transcript": False,
    "blind_mode": True,
    "check_updates_on_startup": True,
    "speaker_threshold": 0.68,
    "silence_min_seconds": 0.20,
    "silence_max_seconds": 0.85,
    "use_diarization": True,
    "use_target_extract": True,
    "use_stt": True,
    "stt_language": "auto",
    "asr_engine": "whisper",
    "asr_model": "whisper_turbo",
    "asr_model_path": "",
    "vocal_separator_model": "uvr_hp2",
    "vocal_separator_path": "",
    "vocal_separator_config_path": "",
    "vocal_separator_overlap": 2,
    "asr_api_base_url": "",
    "asr_api_model": "",
    "asr_api_key": "",
    "use_llm_correction": False,
    "llm_base_url": "",
    "llm_model": "",
    "llm_api_key": "",
    "use_overlap_detector": True,
    "use_singing_detector": True,
    "export_all_sentences": False,
    "export_video_clips": False,
    "export_sample_rate": 16000,
    "export_fade_ms": 30,
    "export_pad_ms": 50,
    "cleanup_work": False,
}


def mask_api_key(key: str) -> str:
    if not key:
        return ""
    return "••••••••" + (key[-4:] if len(key) > 8 else "")


def public_settings(settings: dict) -> dict:
    public = dict(settings)
    for name in ("llm_api_key", "asr_api_key"):
        key = str(public.pop(name, "") or "")
        public[name + "_set"] = bool(key)
        public[name + "_masked"] = mask_api_key(key)
    return public


def settings_path() -> Path:
    env_root = os.environ.get("VOICE_EXTRACT_DATA_ROOT")
    if env_root:
        base = Path(env_root)
    else:
        app_root = Path(__file__).resolve().parent.parent
        base = (app_root / "resource") if (app_root / "resource").is_dir() else app_root
    return base / "voice_extractor_settings.json"


def _clamp_float(value: object, low: float, high: float, default: float) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if num != num:  # NaN
        return default
    return max(low, min(high, num))


def sanitize_settings(raw: dict | None) -> dict[str, object]:
    merged = dict(DEFAULT_SETTINGS)
    if isinstance(raw, dict):
        merged.update(raw)
    threshold = _clamp_float(merged.get("speaker_threshold"), 0.50, 0.90, 0.68)
    s_min = _clamp_float(merged.get("silence_min_seconds"), 0.0, 3.0, 0.20)
    s_max = _clamp_float(merged.get("silence_max_seconds"), 0.0, 3.0, 0.85)
    if s_max < s_min:
        s_max = s_min
    try:
        rate = int(merged.get("export_sample_rate", 16000))
    except (TypeError, ValueError):
        rate = 16000
    if rate not in {16000, 24000, 32000, 44100, 48000}:
        rate = 16000
    use_diarization = bool(merged.get("use_diarization", True))
    try:
        language = normalize_stt_language(merged.get("stt_language"))
    except ValueError:
        language = "auto"
    engine = merged.get("asr_engine")
    if engine not in ASR_ENGINES:
        engine = "whisper"
    model = str(merged.get("asr_model") or "").strip()
    if isinstance(raw, dict) and "asr_model" not in raw and "asr_engine" in raw:
        model = next((name for name, spec in ASR_PRESETS.items() if spec["engine"] == engine), "custom")
    if model not in ("custom", ""):
        if model not in ASR_PRESETS:
            model = "whisper_turbo"
        engine = ASR_PRESETS[model]["engine"]
    vocal_model = str(merged.get("vocal_separator_model") or "").strip()
    if vocal_model not in (*VOCAL_SEPARATOR_PRESETS, "custom"):
        vocal_model = DEFAULT_SETTINGS["vocal_separator_model"]
    vocal_overlap = merged.get("vocal_separator_overlap")
    if type(vocal_overlap) is not int or vocal_overlap not in VOCAL_SEPARATOR_OVERLAPS:
        vocal_overlap = DEFAULT_SETTINGS["vocal_separator_overlap"]
    return {
        "use_diarization": use_diarization,
        "use_target_extract": use_diarization and bool(merged.get("use_target_extract", True)),
        "use_stt": bool(merged.get("use_stt", True)),
        "stt_language": language,
        "asr_engine": engine,
        "asr_model": model,
        "asr_model_path": str(merged.get("asr_model_path") or "").strip(),
        "vocal_separator_model": vocal_model,
        "vocal_separator_path": str(merged.get("vocal_separator_path") or "").strip(),
        "vocal_separator_config_path": str(merged.get("vocal_separator_config_path") or "").strip(),
        "vocal_separator_overlap": vocal_overlap,
        "asr_api_base_url": str(merged.get("asr_api_base_url") or "").strip(),
        "asr_api_model": str(merged.get("asr_api_model") or "").strip(),
        "asr_api_key": str(merged.get("asr_api_key") or "").strip(),
        "use_llm_correction": bool(merged.get("use_llm_correction")),
        "llm_base_url": str(merged.get("llm_base_url") or "").strip(),
        "llm_model": str(merged.get("llm_model") or "").strip(),
        "llm_api_key": str(merged.get("llm_api_key") or "").strip(),
        "auto_next_on_rate": bool(merged.get("auto_next_on_rate", True)),
        "auto_jump_on_create": bool(merged.get("auto_jump_on_create", True)),
        "review_show_bottom_transcript": bool(merged.get("review_show_bottom_transcript", False)),
        "blind_mode": bool(merged.get("blind_mode", True)),
        "check_updates_on_startup": bool(merged.get("check_updates_on_startup", True)),
        "speaker_threshold": round(threshold, 2),
        "silence_min_seconds": round(s_min, 2),
        "silence_max_seconds": round(s_max, 2),
        "use_overlap_detector": bool(merged.get("use_overlap_detector", True)),
        "use_singing_detector": bool(merged.get("use_singing_detector", True)),
        "export_all_sentences": bool(merged.get("export_all_sentences", False)),
        "export_video_clips": bool(merged.get("export_video_clips", False)),
        "export_sample_rate": rate,
        "export_fade_ms": int(_clamp_float(merged["export_fade_ms"], 0, 200, 30)),
        "export_pad_ms": int(_clamp_float(merged["export_pad_ms"], 0, 500, 50)),
        "cleanup_work": bool(merged.get("cleanup_work", False)),
    }


def load_settings() -> dict[str, object]:
    path = settings_path()
    legacy = path.parent.parent / "voice_extractor_settings.json" if path.parent.name == "resource" else None
    if not path.is_file() and legacy is not None and legacy.is_file():
        try:
            data = json.loads(legacy.read_text(encoding="utf-8"))
            cleaned = sanitize_settings(data if isinstance(data, dict) else None)
            save_settings(cleaned)
            legacy.unlink(missing_ok=True)
            return cleaned
        except (OSError, ValueError):
            pass
    if not path.is_file():
        return dict(DEFAULT_SETTINGS)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return dict(DEFAULT_SETTINGS)
    return sanitize_settings(data if isinstance(data, dict) else None)


def save_settings(values: dict[str, object]) -> Path:
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_settings(values)
    descriptor, tmp_name = tempfile.mkstemp(prefix=".settings_", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(clean, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return path
