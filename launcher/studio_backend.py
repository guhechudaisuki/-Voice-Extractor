"""Business adapter for the authenticated local Web Studio."""
from __future__ import annotations

import array
import base64
import copy
import ctypes
from ctypes import wintypes
from collections import Counter, OrderedDict, defaultdict, deque
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from functools import lru_cache, partial
import hashlib
import io
import json
import logging
import math
import os
from pathlib import Path, PureWindowsPath
import queue
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from types import MappingProxyType
import uuid
from typing import Mapping, Sequence
from urllib.parse import unquote
import wave
import weakref

try:
    from audioop import max as _signed_pcm_max
except ImportError:  # Python 3.13+ no longer ships audioop.
    _signed_pcm_max = None

from extractor.asr_backend import (
    ASR_ENGINES, _ASRApi, detect_local_asr_engine, normalize_audio_transcriptions_url, resolve_asr_model,
    test_asr_api_connection, validate_asr_api_config,
)
from extractor.languages import (
    STT_LANGUAGE_CATALOG, normalize_stt_language, normalize_transcript_punctuation, resolve_detected_language,
)
from extractor.llm_correction import (
    SubtitleContextIndex, correct_transcripts_with_llm, normalize_chat_completions_url, test_llm_connection,
)
from extractor.subtitles import SUBTITLE_SUFFIXES, SubtitleGuide, discover_subtitle_for_target, discover_subtitles_for_target
from extractor.types import TimeSpan, new_batch_id
from extractor.whisper_vulkan import (
    WhisperVulkanServer, audio_file_to_wav16k_bytes, parse_verbose_json, resolve_ggml_model, resolve_vulkan_runtime,
)
from launcher import corpus_worker, review_store
from launcher.audio_export import (
    _edit_intervals, _effective_audio_source, _partial_keeps_orig, _pcm_wav_options, stt_edit_signature as _stt_edit_signature,
    validate_export_destination, video_start_offset,
)
from launcher.feedback import BatchFeedback, sync_reviews
from launcher.app_updater import (
    APP_BUILD, apply_update_plan, compute_update_plan, fetch_remote_manifest,
    format_bytes, load_update_state, local_version_info, relaunch_application, runtime_archive_for, save_update_state,
)
from launcher.corpus_worker import (
    _row_speaker as _speaker, audio_sidecar_text, execute, invoke, load_batch_manifest, manifest_path,
    parse_merge_entry, resolve_batch_merge_reviews, summarize_batch_speakers, validate_annotation_audio,
    validate_review_audio,
)
from launcher.desktop_bootstrap import (
    APP_VERSION, ASR_BY_ID, ASR_MODELS, BootstrapContext, COMPONENTS, FEATURE_GROUPS, InstallLayout, MODULE_PACKAGES,
    bundle_source_root, components_ready, remove_asr_model as uninstall_asr_model,
    remove_model_group as uninstall_model_group,
    CUDA_OFFICIAL_URL, PYTORCH_OFFICIAL_URL, PYTHON_DOWNLOAD_MB, PYTHON_PORTABLE_TORCH_MB,
    discover_any_python, discover_python, expand_selected_components, probe_modules, python_free_selection, scan_assets,
    finalize_inspected_context, inspect_installation, install_python_runtime,
    load_cached_context, prepare_context, prepare_portable_context, quick_component_snapshot, suggested_install_root,
)
from launcher.desktop_settings import (
    DEFAULT_SETTINGS, _clamp_float, load_settings, public_settings, sanitize_settings, save_settings, settings_path,
)
from launcher.media_probe import probe_media_streams, resolve_ffprobe, select_best_embedded_subtitle, select_default_audio_stream, win_cli_path
from launcher.portable_resources import resolve_frozen_python
from launcher.review_store import batch_file_lock, existing_review_path, review_path
from launcher.runtime_profile import PROFILE_CU118, PROFILE_CU128, inspect_installed_runtime, runtime_driver_warning
from launcher.training_material import (
    _resolve_stem_for_row, _sanitize_seed_folder_name, discover_batch_speakers, export_batch_seeds,
    aligned_words, clean_reviews, edited_language, high_confidence_borderline, information_rank,
    LABELS, partial_intervals, partial_keep_segments, review_rank, reviewable, validate_review_item,
)

AUDIO_EXTENSIONS = frozenset(".wav .mp3 .flac .m4a .aac .ogg .wma .opus".split())
VIDEO_EXTENSIONS = frozenset(".mp4 .mkv .avi .mov .webm .m4v".split())
MEDIA_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
_MAX_IMAGE_BYTES = 25 * 1024 * 1024
_MAX_PRESET_BYTES = 36 * 1024 * 1024
_IMAGE_MIMES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".webp": "image/webp", ".bmp": "image/bmp"}
_STUDIO_SETTINGS = "voice_extractor_studio_settings.json"
HEX_COLOR = re.compile(r"#[0-9A-Fa-f]{6}")
_EDIT_SUFFIXES = re.compile(r"(?:_(?:[pm]\d+|cut|merge|edit|meta|old)_[0-9a-f]{6})+$", re.I)
_APPEARANCE_RANGES = (("panel_opacity", 0.45, 0.96, 0.78), ("bg_blur", 0, 24, 2),
                      ("bg_opacity", 0.05, 1.00, 0.85), ("bg_brightness", 0.20, 1.00, 0.72))
_FILE_FIELDS = ("audio_file", "text_file", "video_file")
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_STT_LOG_MAX_BYTES = 8 * 1024 * 1024
_STT_FLUSH_COUNT = 10
_STT_FLUSH_INTERVAL = 2.0
_DIRECT_STT_ENGINES = ("whisper_vulkan", "openai_api")
_STT_SETTING_NAMES = ("asr_engine", "asr_model", "asr_model_path", "asr_api_base_url", "asr_api_model", "stt_language")
_REMOTE_STT_CHANGED = "ASR 接口地址或凭据已变更，已取消旧任务，请重新转写"
_REASSIGN_LABELS = {"wrong", "wrong_speaker", "singing", "overlap", "rejected", "skip"}


def _path(value):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("缺少路径")
    return Path(value).expanduser()


class ResourceNotFoundError(FileNotFoundError):
    """A requested user resource is missing, as opposed to a runtime dependency."""


_UNSET_OP_ID = object()


class ReviewConflictError(Exception):
    def __init__(self, review_revision: int, message="标注已被后台任务或其他操作更新，请先同步最新状态"):
        super().__init__(message)
        self.review_revision = review_revision


def _existing_media(path: Path) -> Path:
    try:
        return path.resolve(strict=True)
    except FileNotFoundError as exc:
        raise ResourceNotFoundError(f"媒体文件不存在：{path}") from exc


def media_path(value) -> Path:
    path = _existing_media(_path(value))
    if path.suffix.lower() not in MEDIA_EXTENSIONS or not path.is_file():
        raise ValueError("请选择支持的音频或视频文件")
    if os.name == "nt" and any(":" in part for part in path.parts[1:]):
        raise ValueError("不支持数据流路径")
    return path


def _linked(path: Path) -> bool:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def _relative(root: Path, value) -> Path:
    """Reject links (including NT junctions), drives, ADS and parent references before I/O."""
    raw = str(value or "").replace("\\", "/").strip()
    rel = PureWindowsPath(raw)
    if not rel.parts or rel.anchor or ".." in rel.parts or any(
        p.endswith((" ", ".")) or ":" in p or PureWindowsPath(p).is_reserved() for p in rel.parts
    ):
        raise ValueError(f"批次相对路径无效：{raw}")
    current = root
    for part in rel.parts:
        current = current / part
        if _linked(current):
            raise ValueError(f"批次路径包含符号链接或目录连接：{raw}")
    if root not in current.resolve().parents:
        raise ValueError("批次路径越界")
    return current


def _atomic_json(path: Path, data: dict):
    descriptor, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def themes_dir() -> Path:
    return settings_path().parent / "themes"


def _plain_path(path: Path) -> Path:
    parts = path.parts[1:] if path.anchor else path.parts
    if (path.anchor.startswith(("\\\\?\\", "\\\\.\\")) or any(":" in part for part in parts)
            or _linked(path) or any(_linked(parent) for parent in path.parents)):
        raise ValueError("不支持链接、设备或数据流路径")
    return path.absolute()


def _check_image_header(ext: str, header: bytes):
    if ext == ".webp":
        valid = header.startswith(b"RIFF") and header[8:12] == b"WEBP"
    else:
        signature = {".png": b"\x89PNG\r\n\x1a\n", ".jpg": b"\xff\xd8\xff",
                     ".jpeg": b"\xff\xd8\xff", ".bmp": b"BM"}.get(ext)
        valid = signature is not None and header.startswith(signature)
    if not valid:
        raise ValueError("背景图片内容与图片格式不符")


def _decode_image_data_uri(data_uri: str) -> tuple[str, bytes]:
    if not isinstance(data_uri, str):
        raise ValueError("背景图片须为 data URI")
    match = re.match(r"data:image/(png|jpeg|jpg|webp|bmp);base64,", data_uri)
    if not match:
        raise ValueError("背景图片 data URI 格式无效")
    if len(data_uri) - match.end() > 4 * ((_MAX_IMAGE_BYTES + 2) // 3):
        raise ValueError("背景图片不能超过 25 MiB")
    content = base64.b64decode(data_uri[match.end():], validate=True)
    if not 0 < len(content) <= _MAX_IMAGE_BYTES:
        raise ValueError("背景图片为空或超过 25 MiB")
    ext = ".jpg" if match[1] == "jpeg" else "." + match[1]
    _check_image_header(ext, content[:12])
    return ext, content


def _image_file(path: Path, *, header_only=False) -> bytes:
    path = _plain_path(path)
    if path.suffix.lower() not in IMAGE_EXTENSIONS or not path.is_file():
        raise ValueError("请选择支持的图片文件")
    with path.open("rb") as stream:
        if not 0 < os.fstat(stream.fileno()).st_size <= _MAX_IMAGE_BYTES:
            raise ValueError("背景图片为空或超过 25 MiB")
        content = stream.read(12 if header_only else _MAX_IMAGE_BYTES + 1)
    if len(content) > _MAX_IMAGE_BYTES:
        raise ValueError("背景图片不能超过 25 MiB")
    _check_image_header(path.suffix.lower(), content[:12])
    return content


def _encode_image_data_uri(path: Path) -> str:
    encoded = base64.b64encode(_image_file(path)).decode("ascii")
    return f"data:{_IMAGE_MIMES[path.suffix.lower()]};base64,{encoded}"


def _atomic_image(path: Path, content: bytes):
    descriptor, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _preset_path(filename: str) -> Path:
    if (not isinstance(filename, str) or filename != filename.strip() or PureWindowsPath(filename).name != filename
            or Path(filename).suffix.lower() != ".json"):
        raise ValueError("请选择预设目录中的 JSON 文件")
    return _relative(_plain_path(themes_dir()).resolve(), filename)


def _read_preset(path: Path) -> dict:
    with path.open("rb") as stream:
        if os.fstat(stream.fileno()).st_size > _MAX_PRESET_BYTES:
            raise ValueError("预设文件不能超过 36 MiB")
        content = stream.read(_MAX_PRESET_BYTES + 1)
    if len(content) > _MAX_PRESET_BYTES:
        raise ValueError("预设文件不能超过 36 MiB")
    raw = json.loads(content.decode("utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("外观预设必须是 JSON 对象")
    return raw


def _preset_image_path(root: Path, value) -> Path | None:
    if not value:
        return None
    if not isinstance(value, str) or value != value.strip() or PureWindowsPath(value).suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError("预设背景图片路径无效")
    return _relative(_plain_path(root).resolve(), value)


def _preset_metadata(path: Path, raw: dict, *, valid_inline=False) -> dict:
    cleaned = _clean_theme_preset(raw)
    relative = ""
    try:
        image = _preset_image_path(path.parent, raw.get("bg_image"))
        if image:
            _image_file(image, header_only=True)
            relative = image.relative_to(path.parent).as_posix()
    except (OSError, ValueError):
        pass
    has_image = bool(relative) or valid_inline
    if not has_image and raw.get("bg_image_data"):
        try:
            _decode_image_data_uri(raw["bg_image_data"])
            has_image = True
        except ValueError:
            pass
    return {**cleaned, "file": path.name, "bg_image": relative, "has_bg_image": has_image,
            "bg_enabled": bool(raw.get("bg_enabled", has_image))}


def _remove_unused_assets(root: Path, candidates: set[Path]):
    assets = root / "assets"
    candidates = {p for p in candidates if assets in p.parents and not _linked(p) and p.is_file()}
    if not candidates:
        return
    for preset in root.glob("*.json"):
        if _linked(preset) or not preset.is_file():
            continue
        try:
            referenced = _preset_image_path(root, _read_preset(preset).get("bg_image"))
        except (ValueError, RecursionError):
            continue
        except OSError:
            return
        candidates.discard(referenced)
        if not candidates:
            return
    for path in candidates:
        path.unlink(missing_ok=True)


def _relative_luminance(hex_color: str) -> float:
    channels = (channel / 255 for channel in bytes.fromhex(hex_color[1:]))
    red, green, blue = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _is_light_hex(hex_color: str) -> bool:
    return _relative_luminance(hex_color) >= 0.42


def _clean_theme_preset(raw: dict) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("外观预设必须是 JSON 对象")
    name = raw.get("name")
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 64:
        raise ValueError("外观预设名称须为 1 至 64 个字符")
    if "theme" in raw and raw["theme"] not in ("dark", "light"):
        raise ValueError("theme 须为 dark 或 light")
    cleaned = {"name": name.strip()}
    for key in ("accent_color", "wave_color", "backdrop_color"):
        value = raw.get(key)
        if not isinstance(value, str) or not HEX_COLOR.fullmatch(value):
            raise ValueError(f"{key} 须为 #RRGGBB 颜色")
        cleaned[key] = value
    for key in ("panel_color", "text_color"):
        value = raw.get(key, "")
        if value != "" and (not isinstance(value, str) or not HEX_COLOR.fullmatch(value)):
            raise ValueError(f"{key} 须为空或 #RRGGBB 颜色")
        cleaned[key] = value
    effective_color = cleaned["panel_color"] or cleaned["backdrop_color"]
    cleaned["theme"] = raw.get("theme", "light" if _is_light_hex(effective_color) else "dark")
    for key, low, high, _ in _APPEARANCE_RANGES:
        value = raw.get(key)
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError(f"{key} 须在 {low} 至 {high} 之间")
        cleaned[key] = value
    return cleaned


def _stored_background(root, name):
    if not isinstance(name, str) or not name:
        return None
    if name != name.strip() or PureWindowsPath(name).name != name or Path(name).suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError("背景图片必须是设置目录内的图片文件名")
    path = _relative(root.resolve(), name)
    return path if path.is_file() else None


def _appearance(values, root, *, strict=False):
    def checked(key, default, valid):
        value = values.get(key, default)
        if valid(value):
            return value
        if strict:
            raise ValueError(f"{key} 的值无效")
        return default

    result = {
        "theme": checked("theme", "dark", lambda v: v in ("light", "dark")),
        "merge_audio_mode": checked("merge_audio_mode", "timeline", lambda v: v in ("timeline", "concat")),
        "accent_preset": checked("accent_preset", "", lambda v: isinstance(v, str) and (len(v) <= 64 or
                                 (len(v) <= 255 and PureWindowsPath(v).name == v and v.lower().endswith(".json")))),
    }
    for key, default in (("accent_color", "#E5A54B"), ("wave_color", "#8BA3C7")):
        result[key] = checked(key, default, lambda v: isinstance(v, str) and HEX_COLOR.fullmatch(v))
    for key in ("surface_tint", "panel_color", "text_color"):
        result[key] = checked(key, "", lambda v: isinstance(v, str) and (v == "" or HEX_COLOR.fullmatch(v)))
    result["backdrop_color"] = checked("backdrop_color", result["surface_tint"] or "#111317",
                                       lambda v: isinstance(v, str) and HEX_COLOR.fullmatch(v))
    for key, low, high, default in _APPEARANCE_RANGES:
        value = checked(key, default, lambda v: type(v) in (int, float) and
                        (isinstance(v, int) or math.isfinite(v)))
        result[key] = float(max(low, min(high, value)))
    name = checked("bg_image", "", lambda v: isinstance(v, str))
    try:
        image = _stored_background(root, name)
    except (ValueError, OSError):
        if strict:
            raise
        image = None
    result["bg_image"] = name if image else ""
    result["bg_enabled"] = checked("bg_enabled", bool(image), lambda v: isinstance(v, bool)) and bool(image)
    return result, image


def _remove_background_files(root, keep=None):
    for path in root.glob("custom_background.*"):
        if path != keep and (path.is_symlink() or path.is_file()):
            path.unlink(missing_ok=True)


def _speaker_labels(manifest):
    return {_speaker(row) for key in ("speakers", "sentences") for row in manifest.get(key) or () if isinstance(row, dict)}


def _edit_target_speaker(manifest, value):
    label = str(value or "").strip()
    if (not manifest.get("speakers") or label in {"", "其他人物", "_minor_speakers", "_excluded"}
            or label not in _speaker_labels(manifest)):
        raise ValueError("请先切换到一个具体角色后再收录片段")
    return label


def _update_speaker_totals(speaker, members):
    speaker["accepted_count"] = len(members)
    speaker["total_duration"] = round(sum(float(r["end"]) - float(r["start"]) for r in members), 3)


def _finite_number(value):
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _suspicion_score(segment, diagnostics):
    row = segment["row"]
    view = segment["view"]
    total = 0.0
    if view == "B":
        total += 0.28 if segment["high_confidence_borderline"] else 0.42
    elif view in ("removed", "remaining"):
        total += 0.45
    if any(diagnostics.get(key) for key in
           ("cluster_outlier", "discovery_outlier", "suspected_cross_speaker", "cohort_defeat")):
        total += 0.32
    score = _finite_number(row.get("speaker_score"))
    total += 0.12 if score is None else max(0.0, min(0.32, (0.78 - score) * 0.85))
    margins = (_finite_number(diagnostics.get(key)) for key in
               ("distinctiveness_margin", "cohort_margin_p", "excluded_primary_direct_margin"))
    margin = min((value for value in margins if value is not None), default=0.08)
    total += max(0.0, min(0.28, (0.08 - margin) * 2.0))
    qc = diagnostics.get("acoustic_qc") or row.get("acoustic_qc") or {}
    if isinstance(qc, dict):
        total += {"Review": 0.12, "Silver": 0.04}.get(qc.get("quality_grade"), 0.0)
    contamination = max((_finite_number(source.get(key)) or 0.0
                         for source in (row, diagnostics) for key in ("overlap_score", "singing_score")))
    total += min(0.18, max(0.0, contamination) * 0.35)
    if segment["duration"] < 1.1 or segment["duration"] > 11.0:
        total += 0.05
    return round(min(1.0, max(0.0, total)), 4)


def _is_rejected_seed_label(label):
    return bool(label) and label not in ("correct", "partial")


def _batch_seed_data(manifest, rows, reviews):
    """Share the reviewable rows and speaker grouping without loading media context on save."""
    if manifest is None or not rows:
        return [], {}, set()
    segments = [{"ordinal": i, "row": row, "relative": relative, "speaker_label": _speaker(row),
                 "review": reviews.get(str(i), {}), "score": row.get("speaker_score"),
                 "view": "A" if row.get("accepted") else "removed",
                 "duration": max(0.0, float(row.get("end") or 0) - float(row.get("start") or 0))}
                for i, row, _, relative in rows]
    labels = dict.fromkeys(s["speaker_label"] for s in segments if s["speaker_label"])
    speakers = {}
    if len(labels) > 1 or (labels and manifest.get("speakers")):
        speakers = {_speaker(s): dict(s) for s in manifest.get("speakers") or () if isinstance(s, dict)}
        for label in labels:
            speakers.setdefault(label, {"speaker_label": label})
    return segments, speakers, _auto_seed_ordinals(segments, speakers)


def _auto_seed_ordinals(segments, speakers):
    groups = {}
    for segment in segments:
        if _is_rejected_seed_label((segment.get("review") or {}).get("label")):
            continue
        label = segment["speaker_label"]
        if label != "_minor_speakers" and (label or not speakers):
            groups.setdefault(label if speakers else "", []).append(segment)

    chosen = set()
    for label, group in groups.items():
        by_file = {PureWindowsPath(s["relative"]): s for s in group}
        selected = {}
        for seed in speakers.get(label, {}).get("top_seeds") or ():
            if isinstance(seed, dict):
                match = by_file.get(PureWindowsPath(str(seed.get("audio_file") or "")))
                span = seed.get("span") or (seed.get("start"), seed.get("end"))
            else:
                match, span = None, seed
            if match is None and isinstance(span, (list, tuple)) and len(span) == 2:
                start, end = map(_finite_number, span)
                if start is not None and end is not None:
                    match = next((s for s in group
                                  if abs(float(s["row"].get("start") or 0) - start) <= 0.05 + 1e-9
                                  and abs(float(s["row"].get("end") or 0) - end) <= 0.05 + 1e-9), None)
            if match is not None:
                selected[match["ordinal"]] = match
                if len(selected) == 4:
                    break

        candidates = {s["ordinal"]: s for s in group if s["view"] == "A" and s["ordinal"] not in selected}
        centers = {s["ordinal"]: float(s["row"].get("start") or 0) + s["duration"] / 2 for s in group}
        spread = max(centers.values()) - min(centers.values())

        def priority(ordinal):
            segment = candidates[ordinal]
            score = _finite_number(segment["score"]) or 0.0
            distance = min((abs(centers[ordinal] - centers[i]) for i in selected), default=0.0)
            return (1.5 <= segment["duration"] <= 6.5, score + (distance / spread if spread else 0.0), score)

        while len(selected) < 4 and candidates:
            ordinal = max(candidates, key=priority)
            selected[ordinal] = candidates.pop(ordinal)
        chosen.update(selected)
    return chosen


def _set_speaker(row, label):
    row["speaker_label"] = label
    if not isinstance(row.get("diagnostics"), dict):
        row["diagnostics"] = {}
    row["diagnostics"]["speaker_label"] = label


def _is_remaining_sentence(row):
    diag = row.get("diagnostics") or {}
    return (row.get("speaker_kind") == "remaining" or diag.get("speaker_kind") == "remaining"
            or bool(diag.get("remaining_sentence_export")))


def _desktop_annotation(annotation: dict) -> dict:
    reviews = clean_reviews(annotation.get("reviews", {}))
    for item in reviews.values():
        if item.get("label") == "partial" and item.get("partial_end") is not None:
            item["partial_intervals"] = _edit_intervals(item)
    return {**annotation, "reviews": reviews}


def read_review(batch, *, preserve_fields=False, manifest=None):
    annotation = review_store.read_review(batch, preserve_fields=True)
    if manifest is not None:
        validate_annotation_audio(manifest, annotation)
    return annotation if preserve_fields or not annotation else _desktop_annotation(annotation)


def write_review(batch, annotation, *, preserve_fields=False, manifest=None, expected_revision=None,
                 bump_review_revision=True):
    if manifest is not None and "seed_overrides" in annotation:
        rows = manifest["sentences"]
        annotation["seed_audio_rel"] = {key: _row_audio(rows[int(key) - 1])
                                        for key in annotation.get("seed_overrides") or {}}
    payload = annotation if preserve_fields else _desktop_annotation(annotation)
    try:
        saved = review_store.write_review(batch, payload, preserve_fields=True, expected_revision=expected_revision,
                                          bump_review_revision=bump_review_revision)
    except review_store.RevisionConflictError as exc:
        raise ReviewConflictError(exc.current_revision) from exc
    annotation["revision"] = payload["revision"]
    if "seed_revision" in payload:
        annotation["seed_revision"] = payload["seed_revision"]
    return saved


def _manual_stt_text(review):
    if review.get("label") != "partial":
        return not review.get("boundary_stt_auto") and bool(str(review.get("revised_text") or "").strip())
    if review.get("partial_stt_auto"):
        return False
    return bool(str(review.get("partial_text") or "").strip() or any(
        str(piece.get("text") or "").strip() for piece in review.get("partial_texts") or ()
        if isinstance(piece, dict)
    ))


class _STTCancelled(RuntimeError):
    pass


@dataclass(frozen=True, eq=False)
class _RawSTT:
    settings: Mapping[str, object]
    force: bool = False
    task_id: str | None = None


@dataclass
class _STTBatchWrites:
    deadline: float
    count: int = 0
    raw_changes: dict[tuple[int, str, str | None], dict | None] = field(default_factory=dict)
    feedback_dirty: bool = False
    timer: threading.Timer | None = None


@dataclass(frozen=True)
class _EffectiveSTT:
    edit_sig: str
    queued_target: str
    queued_text: str | None
    queued_partial_texts: list[dict] | None
    settings: Mapping[str, object]
    auto: bool = False
    task_id: str = field(default_factory=lambda: uuid.uuid4().hex, compare=False)

    def matches(self, review):
        # Text is independent of the audio edit signature and can change while queued.
        return (not (self.auto and _manual_stt_text(review))
                and _stt_edit_signature(review) == self.edit_sig
                and review.get(self.queued_target) == self.queued_text
                and (self.queued_target != "partial_text" or review.get("partial_texts") == self.queued_partial_texts))


def _stt_event(batch, relative, ordinal, queued=None):
    event = {"batch": batch.name, "batch_path": str(batch), "audio_file": relative, "ordinal": ordinal,
             "audio_sig": queued.edit_sig if queued else ""}
    if queued:
        event.update(edit_sig=queued.edit_sig, target_field=queued.queued_target, auto=bool(queued.auto))
    return event


def _mark_stt_pending(row):
    row.update(stt_pending=True, stt_task_id=uuid.uuid4().hex)


def _clear_stt_pending(row):
    row.pop("stt_pending", None)
    row.pop("stt_task_id", None)


def _preserve_auto_stt(reviews, existing_reviews, manual_raw):
    """Merge completed STT only for unchanged audio and text the user did not edit."""
    has_manual_hint = isinstance(manual_raw, (list, set))
    manual_keys = {str(x) for x in manual_raw} if has_manual_hint else set()
    for key, incoming in reviews.items():
        if not isinstance(incoming, dict):
            continue
        signature = _stt_edit_signature(incoming)
        existing = existing_reviews.get(key, {})
        # Undo can restore a signed STT snapshot after a boundary reset was saved.
        if (signature and key not in manual_keys and incoming.get("stt_edit_sig") == signature
                and (incoming.get("boundary_stt_auto") or incoming.get("partial_stt_auto"))):
            existing = incoming.copy()
        incoming.pop("language", None)
        incoming.pop("language_sig", None)
        incoming.pop("stt_edit_sig", None)
        # A full, untrimmed concatenation has an explicitly empty STT signature.
        same_edit = (isinstance(existing, dict) and (bool(signature) or existing.get("stt_edit_sig") == "")
                     and signature == _stt_edit_signature(existing))
        if signature and same_edit and existing.get("language_sig") == signature and existing.get("language"):
            incoming.update(language=existing["language"], language_sig=signature)
        valid_stt = same_edit and existing.get("stt_edit_sig", existing.get("language_sig", signature)) == signature
        for marker, fields in (("boundary_stt_auto", ("revised_text",)),
                               ("partial_stt_auto", ("partial_text", "partial_texts"))):
            marked = incoming.pop(marker, False)
            if not valid_stt:
                # Removing the marker alone would turn stale STT into a manual transcript.
                if marked:
                    for field in fields:
                        incoming.pop(field, None)
                continue
            if key in manual_keys:
                continue
            if not existing.get(marker) or not any(existing.get(field) is not None for field in fields):
                continue
            # Older clients have no manual edit list. Preserve their unmarked text.
            if not has_manual_hint and not marked and any(incoming.get(field) for field in fields):
                continue
            for field in fields:
                if field in existing:
                    incoming[field] = existing[field]
                else:
                    incoming.pop(field, None)
            incoming[marker] = True
            if existing.get("stt_edit_sig") == signature:
                incoming["stt_edit_sig"] = signature


def _segment_stt_language(row, settings):
    language = settings["stt_language"]
    if language == "auto":
        try:
            return normalize_stt_language(row.get("language") or row.get("language_code"))
        except ValueError:
            return "auto"
    return language


_reviewable_segments = reviewable


def _remaining_destination(batch: Path, dst: Path, old: Path, key: str) -> Path | None:
    folder = {"audio_file": "audio", "text_file": "text"}.get(key)
    parts = old.relative_to(batch).parts
    if folder and len(parts) == 3 and parts[1].casefold() == f"remaining_{folder}":
        return dst / parts[0] / folder / parts[2]
    return None


def _manifest_output_path(batch: Path) -> Path:
    # manifest_path also returns the legacy name for a WAV-only batch.
    current = manifest_path(batch)
    return _relative(batch, current.name if current.is_file() else "batch_manifest.json")


def _import_loose_reviews(src, dest, files, sentences):
    # The shared store takes precedence over the batch-local review_v2.json.
    if not _plain_path(existing_review_path(src)).is_file():
        return None
    annotation = read_review(src, preserve_fields=True)
    reviews = annotation["reviews"]
    overrides = _object(annotation.get("seed_overrides", {}), "seed_overrides")
    bindings = _object(annotation.get("seed_audio_rel", {}), "seed_audio_rel")
    if bindings.keys() - overrides.keys() or any(type(v) is not bool for v in overrides.values()):
        raise ValueError("选种音频记录无效")

    # A loose batch numbers only top-level WAVs, sorted by name. Import also
    # includes subfolders and transcoded files, with possible suffix collisions.
    ordinals = {PureWindowsPath(p.relative_to(src)): i for i, p in enumerate(files, 1)}
    wavs = sorted((p for p in ordinals if len(p.parts) == 1 and p.suffix.lower() == ".wav"), key=lambda p: p.name)
    source_rows = [{"audio_file": p.name} for p in wavs] + [None] * (len(files) - len(wavs))
    mapped_reviews, mapped_seeds, mapped_bindings = {}, {}, {}
    for key in reviews.keys() | overrides.keys():
        item = _object(reviews.get(key, {}), "标注")
        identity = item.get("audio_rel") or bindings.get(key) or item.get("filename")
        source = PureWindowsPath(identity) if isinstance(identity, str) else None
        ordinal = ordinals.get(source)
        if (not ordinal or not key.isdecimal() or not 1 <= int(key) <= len(files)
                or str(ordinal) in mapped_reviews or str(ordinal) in mapped_seeds):
            raise ValueError(f"第 {key} 段标注与音频不对应，请核对源文件名和选种绑定")
        if len(source.parts) > 1 or source.suffix.lower() != ".wav":
            # Only an explicit source path can identify files outside the loose WAV list.
            source_rows[int(key) - 1] = {"audio_file": source.as_posix()}
        row = sentences[ordinal - 1]
        relative = row["audio_file"]
        if key in reviews:
            review = {**item, "ordinal": ordinal, "filename": Path(relative).name, "audio_rel": relative}
            validate_review_item(ordinal, row, dest / relative, review)
            mapped_reviews[str(ordinal)] = review
        if key in overrides:
            mapped_seeds[str(ordinal)] = overrides[key]
            mapped_bindings[str(ordinal)] = relative
    validate_annotation_audio({"sentences": source_rows}, annotation)
    return {**annotation, "batch_id": dest.name, "batch_dir": str(dest), "reviews": mapped_reviews,
            "seed_overrides": mapped_seeds, "seed_audio_rel": mapped_bindings}


def _manifest_root(batch_dir):
    if _linked(Path(batch_dir)):
        raise ValueError("批次路径包含链接")
    root = Path(batch_dir).resolve(strict=True)
    return root, _manifest_output_path(root)


def _clean_speaker_label(value: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", str(value or "").strip()).strip(" .")


def _rename_speaker_directory(src: Path, dst: Path) -> None:
    # On NTFS the two spellings can name the same directory, even during undo.
    if dst.exists():
        if not src.samefile(dst):
            raise ValueError("新人物目录已存在，请使用其他名称")
    elif src.name.casefold() != dst.name.casefold():
        src.rename(dst)
        return
    temporary = src.with_name(f".speaker_rename_{uuid.uuid4().hex}")
    src.rename(temporary)
    try:
        temporary.rename(dst)
    except Exception:
        temporary.rename(src)
        raise


def apply_speaker_rename_manifest(batch_dir: Path, manifest: dict, old_label: str, new_label: str,
                                  *, out_moves: list[tuple[Path, Path]] | None = None, commit=None) -> dict:
    root, output = _manifest_root(batch_dir)
    label = _clean_speaker_label(new_label)
    labels = _speaker_labels(manifest)
    if not old_label or old_label not in labels:
        raise ValueError("原人物不存在")
    if not label or label.casefold() in {"其他人物", "_minor_speakers", "_excluded"} or PureWindowsPath(label).is_reserved():
        raise ValueError("新人物名称无效或为系统保留名称")
    if label == old_label:
        return manifest
    if any(s != old_label and s.casefold() == label.casefold() for s in labels):
        raise ValueError("新人物已存在，请使用合并功能")
    updated = copy.deepcopy(manifest)
    moves = []
    prefixes = {}
    with ExitStack() as rollback:
        for speaker in updated.get("speakers") or ():
            if _speaker(speaker) != old_label:
                continue
            speaker["speaker_label"] = label
            if not speaker.get("rel_dir"):
                continue
            src = _relative(root, speaker["rel_dir"])
            dst = _relative(root, (src.parent / label).relative_to(root))
            if src.is_dir() and src.name != dst.name:
                _rename_speaker_directory(src, dst)
                moves.append((src, dst))
                rollback.callback(_rename_speaker_directory, dst, src)
                before = src.relative_to(root).as_posix() + "/"
                after = dst.relative_to(root).as_posix() + "/"
                prefixes[before] = after
                speaker["rel_dir"] = after.rstrip("/")
                for seed in speaker.get("top_seeds") or ():
                    if isinstance(seed, dict):
                        value = str(seed.get("audio_file") or "").replace("\\", "/")
                        if value.startswith(before):
                            seed["audio_file"] = after + value[len(before):]
        for row in updated.get("sentences") or ():
            if not isinstance(row, dict) or _speaker(row) != old_label:
                continue
            _set_speaker(row, label)
            for key in _FILE_FIELDS:
                value = str(row.get(key) or "").replace("\\", "/")
                for before, after in prefixes.items():
                    if value.startswith(before):
                        row[key] = after + value[len(before):]
                        break
        (commit or _atomic_json)(output, updated)
        rollback.pop_all()
    if out_moves is not None:
        out_moves.extend(moves)
    return updated


def _clean_episode_metadata(root, source, remove_metadata):
    stale = {"manifest.json", "manifest.csv", "transcript.srt", "stage_audit.json"}
    trash = root / "_edit_trash"
    trashed_meta: list[tuple[Path, Path]] = []
    if source.is_relative_to(trash):
        return trashed_meta
    # Prune junctions before descending (followlinks=False alone misses older Windows junctions).
    dirs = []
    for parent, children, files in os.walk(source):
        directory = Path(parent)
        children[:] = [name for name in children if directory / name != trash and not _linked(directory / name)]
        dirs.append(directory)
        if remove_metadata:
            for name in stale.intersection(files):
                file = directory / name
                try:
                    if not _linked(file) and file.is_file():
                        target = _relative(root, trash.relative_to(root) / file.relative_to(root))
                        if target.exists():
                            target = _edit_destination(target, "meta")
                        target.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(file, target)
                        trashed_meta.append((file, target))
                except (OSError, ValueError):
                    continue
    for directory in reversed(dirs):
        if root in directory.parents:
            try:
                directory.rmdir()
            except OSError:
                pass
    return trashed_meta


def apply_speaker_merge_manifest(batch_dir: Path, manifest: dict, source_label: str, target_label: str,
                                 *, out_moves: list[tuple[Path, Path]] | None = None, out_copies=None, commit=None) -> dict:
    root, output = _manifest_root(batch_dir)
    labels = _speaker_labels(manifest)
    if not source_label or not target_label or source_label == target_label or not {source_label, target_label} <= labels:
        raise ValueError("请选择两个不同的已有人物")
    updated = copy.deepcopy(manifest)
    speakers = [s for s in updated.get("speakers") or () if isinstance(s, dict)]
    entries = {_speaker(s): s for s in speakers}
    source, target = entries.get(source_label, {}), entries.get(target_label, {})
    src = _relative(root, source["rel_dir"]) if source.get("rel_dir") else None
    dst = _relative(root, target["rel_dir"]) if target.get("rel_dir") else None
    move = src and dst and src != dst and src not in dst.parents and dst not in src.parents
    shared = {root / str(row[key]).replace("\\", "/") for row in updated.get("sentences") or ()
              if isinstance(row, dict) and _speaker(row) != source_label for key in _FILE_FIELDS if row.get(key)}
    transferred, copied = {}, []
    with ExitStack() as rollback:
        created_dirs = set()
        rollback.callback(_prune_transfer_dirs, created_dirs)
        for row in updated.get("sentences") or ():
            if not isinstance(row, dict) or _speaker(row) != source_label:
                continue
            _set_speaker(row, target_label)
            if source_label == "_minor_speakers" and target_label != "_minor_speakers":
                for metadata in (row, row["diagnostics"]):
                    if metadata.get("speaker_kind") == "minor":
                        metadata.pop("speaker_kind")
            if not move:
                continue
            for key in _FILE_FIELDS:
                if not row.get(key):
                    continue
                old = _relative(root, row[key])
                if src not in old.parents:
                    continue
                if old not in transferred and old.is_file():
                    candidate = dst / old.relative_to(src)
                    new = _relative(root, candidate.relative_to(root))
                    number = 0
                    while new.exists():
                        number += 1
                        new = _relative(root, candidate.with_name(
                            f"{candidate.stem}_merged_{number}{candidate.suffix}"
                        ).relative_to(root))
                    for directory in new.parents:
                        if directory == root or directory.exists():
                            break
                        created_dirs.add(directory)
                    new.parent.mkdir(parents=True, exist_ok=True)
                    if old in shared:
                        with new.open("xb") as handle:
                            rollback.callback(new.unlink, missing_ok=True)
                            with old.open("rb") as source_file:
                                shutil.copyfileobj(source_file, handle)
                        copied.append(new)
                    else:
                        old.rename(new)
                        rollback.callback(new.rename, old)
                    transferred[old] = new
                if old in transferred:
                    row[key] = transferred[old].relative_to(root).as_posix()
        if source and target:
            target["accepted_count"] = int(target.get("accepted_count", 0)) + int(source.get("accepted_count", 0))
            target["total_duration"] = round(float(target.get("total_duration", 0)) + float(source.get("total_duration", 0)), 3)
            seeds, seen = [], set()
            for seed in list(target.get("top_seeds") or ()) + list(source.get("top_seeds") or ()):
                if not isinstance(seed, dict) or not seed.get("audio_file"):
                    continue
                try:
                    path = _relative(root, seed["audio_file"])
                except ValueError:
                    continue
                path = transferred.get(path, path)
                if path not in seen and path.is_file():
                    seeds.append({**seed, "audio_file": path.relative_to(root).as_posix()})
                    seen.add(path)
                    if len(seeds) == 6:
                        break
            target["top_seeds"] = seeds
        updated["speakers"] = [s for s in speakers if _speaker(s) != source_label]
        (commit or _atomic_json)(output, updated)
        rollback.pop_all()
    if out_moves is not None:
        out_moves.extend((old, new) for old, new in transferred.items() if old not in shared)
    if out_copies is not None:
        out_copies.extend(copied)
    if move and src.is_dir():
        prefix = src.relative_to(root).as_posix() + "/"
        referenced = any(str(row.get(k) or "").replace("\\", "/").removeprefix("./").startswith(prefix)
                         for row in updated.get("sentences") or () if isinstance(row, dict) for k in _FILE_FIELDS)
        try:
            trashed_meta = _clean_episode_metadata(root, src, bool(transferred) and not referenced)
            if out_moves is not None:
                out_moves.extend(trashed_meta)
        except OSError:
            pass  # File operations and the manifest have already committed.
    return updated


class EventHub:
    def __init__(self):
        self._lock = threading.Lock()
        self._queues = set()

    def subscribe(self):
        events = queue.Queue(maxsize=256)
        with self._lock:
            self._queues.add(events)
        return events

    def unsubscribe(self, events):
        with self._lock:
            self._queues.discard(events)

    def publish(self, name, data):
        with self._lock:
            for events in self._queues:
                if events.full():
                    try:
                        events.get_nowait()
                    except queue.Empty:
                        pass
                events.put_nowait((name, data))


_dialog_lock = threading.Lock()
# The HTTP routes use the module-level pickers. A desktop process owns one window.
_native_dialog_provider = None


def _dialog(kind, title, **options):
    with _dialog_lock:
        provider = _native_dialog_provider
        if provider is not None:
            return provider(kind, title, **options)

        try:
            import tkinter as tk
            from tkinter import filedialog
        except ImportError as exc:
            raise RuntimeError("当前未运行原生桌面窗口，无法打开系统文件对话框") from exc

        root = tk.Tk()
        try:
            root.withdraw()
            root.attributes("-topmost", True)
            root.update_idletasks()
            return getattr(filedialog, kind)(parent=root, title=title, **options)
        finally:
            root.destroy()


def pick_files(title, filetypes, multiple=True) -> list[str]:
    value = _dialog("askopenfilenames" if multiple else "askopenfilename", title, filetypes=filetypes)
    return list(value) if multiple else ([str(value)] if value else [])


def pick_folder(title, initial_dir=None) -> str | None:
    return _dialog("askdirectory", title, initialdir=initial_dir or "") or None


def pick_save_file(title, default_ext, initial_file, filetypes) -> str | None:
    return _dialog("asksaveasfilename", title, defaultextension=default_ext, initialfile=initial_file, filetypes=filetypes) or None



class _JobLimits(ctypes.Structure):
    _fields_ = [
        ("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
        ("flags", wintypes.DWORD), ("min_working_set", ctypes.c_size_t),
        ("max_working_set", ctypes.c_size_t), ("active_processes", wintypes.DWORD),
        ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD), ("scheduling", wintypes.DWORD),
    ]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [("basic", _JobLimits), ("io", ctypes.c_uint64 * 6), ("memory", ctypes.c_size_t * 4)]


class _WorkerJob:
    """A private kill-on-close job for one worker and its ffmpeg/model descendants."""
    def __init__(self, process):
        self.handle = None
        if os.name != "nt":
            return
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
        kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        self.kernel = kernel
        self.handle = kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        info = _ExtendedLimits()
        info.basic.flags = 0x2000
        if not (kernel.SetInformationJobObject(self.handle, 9, ctypes.byref(info), ctypes.sizeof(info))
                and kernel.AssignProcessToJobObject(self.handle, int(process._handle))):
            error = ctypes.WinError(ctypes.get_last_error())
            self.close()
            raise error

    def close(self):
        if self.handle is not None:
            self.kernel.CloseHandle(self.handle)
            self.handle = None


def _pcm_peak(block, width):
    if not block:
        return 0.0
    if width == 1:
        return max(128 - min(block), max(block) - 128) / 128
    if _signed_pcm_max is not None and sys.byteorder == "little":
        return _signed_pcm_max(block, width) / (1 << (8 * width - 1))
    if width == 3:
        # Left-align each 24-bit sample in a signed int32 (including the sign bit).
        padded = bytearray((len(block) // 3) * 4)
        for pos in range(3):
            padded[pos + 1::4] = block[pos::3]
        block, width = padded, 4
    samples = array.array({2: "h", 4: "i"}[width])
    samples.frombytes(block)
    if sys.byteorder != "little":
        samples.byteswap()
    return max(-min(samples), max(samples)) / (1 << (8 * width - 1))


def _wave_envelope(path, bins):
    with wave.open(str(path), "rb") as wav:
        rate, channels, width, frames = wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getnframes()
        if width not in (1, 2, 3, 4) or wav.getcomptype() != "NONE":
            raise wave.Error("Unsupported PCM encoding")
        peaks = []
        count = min(frames, bins)
        consumed = 0
        for index in range(count):
            stop = (index + 1) * frames // count
            peak = 0.0
            while consumed < stop:
                chunk = wav.readframes(min(stop - consumed, 65536))
                actual = len(chunk) // (width * channels)
                if not actual:
                    raise wave.Error("Truncated WAV")
                peak = max(peak, _pcm_peak(chunk, width))
                consumed += actual
            peaks.append(peak)
        return {"peaks": peaks, "duration": frames / rate, "sample_rate": rate, "channels": channels}


@lru_cache(maxsize=256)
def _stem_duration(path, mtime_ns):
    with wave.open(str(path), "rb") as wav:
        return wav.getnframes() / wav.getframerate()


def _slice_bounds(start, end):
    if start is None or end is None:
        raise ValueError("请同时指定切片的 start 和 end")
    start, end = float(start), float(end)
    if not (0 <= start < end and end - start <= 120.0):
        raise ValueError("切片起点必须非负，时长须大于 0 且不超过 120 秒")
    return start, end


def _video_path(value) -> Path:
    path = _path(value)
    windows_path = PureWindowsPath(path)
    if windows_path.drive and not windows_path.is_absolute():
        raise ValueError("请使用完整的视频文件路径")
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError("请选择支持的视频文件")
    try:
        path = _existing_media(_plain_path(path))
    except ValueError as exc:
        raise ValueError("视频文件路径无效") from exc
    if not path.is_file():
        raise ValueError("请选择普通视频文件")
    return path


def _resolve_segment_video(batch: Path, manifest: dict, row: dict, duration: float) -> dict:
    empty = {"has_video_source": False, "video_path": "", "video_filename": "",
             "video_is_clip": False, "video_start": 0.0, "video_end": 0.0}
    diag = row.get("diagnostics")
    diag = diag if isinstance(diag, dict) else {}
    if diag.get("is_merged_clip"):
        return empty
    if row.get("video_file"):
        try:
            clip = Path(row["video_file"])
            relative = clip.relative_to(batch) if clip.is_absolute() else clip
            clip = _video_path(_relative(batch, relative))
            return {"has_video_source": True, "video_path": str(clip), "video_filename": clip.name,
                    "video_is_clip": True, "video_start": 0.0, "video_end": round(duration, 4)}
        except (TypeError, ValueError, OSError):
            pass

    span = diag.get("source_span") or (row.get("start"), row.get("end"))
    try:
        start, end = map(float, span)
        if not (0 <= start < end and math.isfinite(end)):
            return empty
    except (TypeError, ValueError):
        return empty
    source_map = manifest.get("source_media_map") or {}
    for value in (row.get("source_media"), diag.get("source_media"),
                  source_map.get(row.get("target") or ""), manifest.get("source_media")):
        if not value:
            continue
        try:
            source = Path(value)
            if not source.is_absolute():
                source = _relative(batch, source)
            if source.suffix.lower() in AUDIO_EXTENSIONS:
                return empty
            source = _video_path(source)
        except (TypeError, ValueError, OSError):
            continue
        return {"has_video_source": True, "video_path": str(source), "video_filename": source.name,
                "video_is_clip": False, "video_start": round(start, 4), "video_end": round(end, 4)}
    return empty


def _edit_seconds(value):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("编辑位置必须是有限秒数")
    return float(value)


def _snapshot_batch_metadata(batch: Path) -> list[tuple[Path, bytes | None]]:
    current = review_path(batch)
    legacy = _relative(batch, "review_v2.json")
    if not current.exists():
        legacy = existing_review_path(batch)
    paths = (_manifest_output_path(batch), legacy, current)
    unique = {path.resolve(): path for path in paths}
    return [(path, path.read_bytes() if path.is_file() else None) for path in unique.values()]


@dataclass
class _BatchUndoEntry:
    action: str
    metadata_snapshots: list[tuple[Path, bytes | None]]
    created_files: list[Path]
    moved_paths: list[tuple[Path, Path]]
    transfer_dirs: set[Path] | None = None
    affected_ordinals: frozenset[int] = frozenset()
    audio_after: dict[int, str] | None = None
    op_id: str = ""
    post_structure_revision: str = ""


def _restore_metadata_file(path, content):
    if content is None:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _restore_changed_metadata(path, content):
    # A locked target can reject a write without changing the previous file.
    if (path.read_bytes() if path.is_file() else None) != content:
        _restore_metadata_file(path, content)


def _row_audio(row):
    return str(row.get("audio_file") or "").replace("\\", "/") if isinstance(row, dict) else ""


def _structure_signature(manifest):
    rows = [(i, _row_audio(row), _speaker(row) if isinstance(row, dict) else "")
            for i, row in enumerate(manifest.get("sentences") or (), 1)]
    encoded = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _same_audio_rel(expected, actual):
    return (isinstance(expected, str) and bool(actual)
            and PureWindowsPath(expected).as_posix().casefold() == PureWindowsPath(actual).as_posix().casefold())


def _check_edit_targets(manifest, annotation, data, ordinals):
    revision = annotation.get("revision", 0)
    if ("expected_structure_revision" in data
            and data["expected_structure_revision"] != _structure_signature(manifest)):
        raise ReviewConflictError(revision, "批次片段结构已变化，请刷新后再试")
    rows = manifest.get("sentences") or ()

    def check(ordinal, expected):
        if (type(ordinal) is not int or not 1 <= ordinal <= len(rows)
                or not _same_audio_rel(expected, _row_audio(rows[ordinal - 1]))):
            raise ReviewConflictError(revision, "片段路径已变化，请刷新后再试")

    if "expected_audio_rel" in data:
        check(ordinals[0] if ordinals else None, data["expected_audio_rel"])
    if "expected_audio_files" in data:
        expected = data["expected_audio_files"]
        if isinstance(expected, dict):
            for key, path in expected.items():
                check(int(key) if str(key).isdecimal() else None, path)
        elif isinstance(expected, list) and len(expected) == len(ordinals):
            for ordinal, path in zip(ordinals, expected):
                check(ordinal, path)
        else:
            raise ReviewConflictError(revision, "片段路径已变化，请刷新后再试")


def _undo_speaker_row(original, current, *, reassign=False):
    """Restore only the fields changed by speaker operations, retaining later STT data."""
    restored = dict(current)
    fields = (*_FILE_FIELDS, "speaker_label", "speaker_kind")
    if reassign:
        fields += ("accepted", "reject_reason")
    for key in fields:
        if key in original:
            restored[key] = original[key]
        else:
            restored.pop(key, None)
    diagnostics = dict(current.get("diagnostics") or {})
    old_diagnostics = original.get("diagnostics")
    diag_fields = ("speaker_label", "speaker_kind")
    if reassign:
        diag_fields += ("remaining_sentence_export", "all_sentence_export", "review_only",
                        "export_group", "speaker_gate_bypassed")
    for key in diag_fields:
        if isinstance(old_diagnostics, dict) and key in old_diagnostics:
            diagnostics[key] = old_diagnostics[key]
        else:
            diagnostics.pop(key, None)
    if diagnostics or isinstance(old_diagnostics, dict):
        restored["diagnostics"] = diagnostics
    elif "diagnostics" in original:
        restored["diagnostics"] = old_diagnostics
    else:
        restored.pop("diagnostics", None)
    return restored


def _undo_review(original, current, ordinal, old_audio, current_audio, *, reassign=False):
    review = dict(current)
    if current_audio != old_audio:
        if review.get("filename") == Path(current_audio).name:
            review["filename"] = Path(old_audio).name
        if "audio_rel" in review:
            review["audio_rel"] = old_audio
    if (reassign and review.get("label") == "correct"
            and (not original.get("label") or original["label"] in _REASSIGN_LABELS)):
        # Reassign promotes rejected/unlabelled rows. Undo only that promotion.
        if "label" in original:
            review["label"] = original["label"]
        else:
            review.pop("label")
    if not original and not review.keys() - {"ordinal", "filename", "audio_rel"}:
        return None
    if "ordinal" in review:
        review["ordinal"] = ordinal
        if "ordinal" not in original and {k: v for k, v in review.items() if k != "ordinal"} == original:
            return original
    return review


def _remove_committed_backup(directory):
    # Recursive cleanup is irreversible. A lock here must not roll back a committed edit.
    try:
        shutil.rmtree(directory)
    except OSError:
        logging.getLogger(__name__).warning("已提交，暂存文件仍被占用：%s", directory, exc_info=True)


def _discard_undo_stage(stage, staged_files, rollback):
    """Keep a link to each file until even a partially failed rmtree can be undone."""
    if not staged_files:
        stage.rmdir()
        return None
    recovery = Path(tempfile.mkdtemp(prefix=".undo_recovery_", dir=stage.parent))
    rollback.callback(_prune_transfer_dirs, {recovery})

    def restore(staged, saved):
        if staged.exists():
            saved.unlink()
        else:
            stage.mkdir(exist_ok=True)
            os.replace(saved, staged)

    for staged in staged_files:
        saved = recovery / staged.name
        try:
            os.link(staged, saved)
        except OSError:
            # Removable/exFAT installations may not support hard links.
            shutil.copy2(staged, saved)
        rollback.callback(restore, staged, saved)
    shutil.rmtree(stage)
    return recovery


def _prune_transfer_dirs(directories):
    for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
        try:
            directory.rmdir()
        except OSError:
            # A later edit or an external file may still need this directory.
            continue


@dataclass
class _EditSource:
    ordinal: int
    row: dict
    clip: Path
    context: dict
    start: float
    end: float

    def audio_interval(self, left, right):
        """Return source, effective bounds on that source, and the clip's time origin."""
        if self.context["available"] and (left < -0.0001 or right > 0.0001):
            return (Path(self.context["stem_path"]), max(0., self.start + left),
                    min(self.context["stem_duration"], self.end + right), self.start)
        duration = self.end - self.start
        return self.clip, max(0., left), min(duration, duration + right), 0.


def _edited_row(source, relative, start, end, *, concat=False):
    row = copy.deepcopy(source)
    row.update(audio_file=relative, video_file="", text_file="", start=start, end=end,
               duration=round(end - start, 6), text="", whisper_text="")
    _mark_stt_pending(row)
    if not isinstance(row.get("diagnostics"), dict):
        row["diagnostics"] = {}
    diag = row["diagnostics"]
    for key in ("acoustic_qc", "quality_grade", "snr_db", "word_timestamps", "stt_fragments",
                "transcription_fragments", "acoustic_identity_audit", "local_identity_audit",
                "review_navigation", "clean_core_certificate"):
        row.pop(key, None)
        diag.pop(key, None)
    diag["source_span"] = [start, end]
    diag.pop("subtitle_context", None)
    diag.pop("llm_correction", None)
    if concat:
        diag["is_merged_clip"] = True
    return row


def _edit_source_media(row, manifest):
    diagnostics = row.get("diagnostics")
    return (row.get("source_media") or (diagnostics.get("source_media") if isinstance(diagnostics, dict) else None)
            or (manifest.get("source_media_map") or {}).get(row.get("target")) or manifest.get("source_media"))


def _project_exclusions(intervals, kept, duration, *, minimum=0.01):
    projected = []
    offset = 0.0
    for start, end in kept:
        for a, b in intervals:
            left = max(start, a)
            right = min(end, b)
            if right <= left:
                continue
            lo = max(0., offset + left - start)
            hi = min(duration, offset + right - start)
            if projected and lo <= projected[-1][1] + 1e-9:
                projected[-1][1] = max(projected[-1][1], hi)
            else:
                projected.append([lo, hi])
        offset += end - start
    return [[round(a, 6), round(b, 6)] for a, b in projected if b - a >= minimum - 1e-9]


def _retain_excised_words(row, review, kept, edited):
    """Any cut through a word invalidates the training label for the whole new clip."""
    from extractor.timed_text import slice_timed_text

    text = str(review["revised_text"] if review.get("revised_text") is not None
               else row.get("text") or row.get("whisper_text") or "").strip()
    start, end = float(row.get("start") or 0), float(row.get("end") or 0)
    if not text or kept[0][0] < -1e-6 or start + kept[-1][1] > end + 1e-6:
        return
    words = aligned_words(row, text, start, end)
    if not words:
        return
    parts, mapped = [], []
    offset = edited["start"]
    for a, b in kept:
        lo, hi = start + a, start + b
        selected = [word for word in words if min(hi, word["end"]) > max(lo, word["start"]) + 1e-9]
        if selected:
            part = slice_timed_text(text, words, (lo, hi))
            if not part:
                return
            parts.append(part)
            mapped.extend(dict(word, start=max(offset, offset + word["start"] - lo),
                               end=min(edited["end"], offset + word["end"] - lo)) for word in selected)
        offset += b - a
    if parts:
        kept_text = (" " if any(c.isspace() for c in text) else "").join(parts)
        edited.update(text=kept_text, whisper_text=kept_text)
        edited["diagnostics"]["word_timestamps"] = mapped


def _keep_edit_source_info(row, manifest):
    media = _edit_source_media(row, manifest)
    if media:
        row["source_media"] = media
    track = row.get("audio_stream_index", row["diagnostics"].get("audio_stream_index", manifest.get("audio_stream_index")))
    if track is not None:
        row["audio_stream_index"] = track


def _edit_destination(source, suffix):
    base = _EDIT_SUFFIXES.sub("", source.stem)[:100].rstrip(" .") or "clip"
    while True:
        path = source.with_name(f"{base}_{suffix}_{uuid.uuid4().hex[:6]}.wav")
        if not os.path.lexists(path):
            return path


def _pcm_format(path):
    try:
        with wave.open(str(path), "rb") as wav:
            if wav.getcomptype() == "NONE" and wav.getsampwidth() in (1, 2, 3, 4):
                return wav.getframerate(), wav.getnchannels(), wav.getsampwidth()
    except (wave.Error, EOFError):
        pass
    return None


def _fade_edit_edges(pcm, rate, channels, fade_in, fade_out):
    """Apply a seven-millisecond half-cosine ramp only at internal PCM16 joins."""
    frames = min(round(rate * 0.007), len(pcm) // (4 * channels))
    if frames < 2:
        return pcm
    size = frames * channels * 2
    result = bytearray(pcm)
    for offset, rising in ((0, True), (len(pcm) - size, False)):
        if not (fade_in if rising else fade_out):
            continue
        samples = array.array("h", pcm[offset:offset + size])
        if sys.byteorder != "little":
            samples.byteswap()
        for frame in range(frames):
            gain = (1.0 - math.cos(math.pi * frame / (frames - 1))) / 2.0
            first = (frame if rising else frames - 1 - frame) * channels
            for channel in range(first, first + channels):
                samples[channel] = round(samples[channel] * gain)
        if sys.byteorder != "little":
            samples.byteswap()
        result[offset:offset + size] = samples.tobytes()
    return result


def _trash_edit_sources(batch, sources, sentences):
    trashed: list[tuple[Path, Path]] = []
    remaining = {Path(src.context["stem_path"]) for src in sources if src.context["available"]}
    for row in sentences:
        if isinstance(row, dict) and isinstance(row.get("audio_file"), str) and row["audio_file"]:
            try:
                remaining.add((batch / row["audio_file"]).resolve())
            except (ValueError, OSError, RuntimeError):
                continue
    for src in sources:
        if src.clip in remaining:
            continue
        try:
            rel = Path("_edit_trash") / src.clip.relative_to(batch)
            target = _relative(batch, rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                target = _edit_destination(target, "old")
            os.replace(src.clip, target)
            trashed.append((src.clip, target))
        except (OSError, ValueError):
            pass
    return trashed


def _audio_track(path, ffprobe):
    streams = probe_media_streams(path, ffprobe_path=ffprobe)
    track = select_default_audio_stream(streams["audio"])
    if not track:
        raise ValueError("媒体中没有可解码的音轨")
    rate, channels = int(track["sample_rate"]), int(track["channels"])
    if rate <= 0 or channels <= 0:
        raise ValueError("音轨参数无效")
    return track["stream_index"], rate, channels


def _decoded_envelope(path, bins, ffmpeg, ffprobe):
    stream_index, rate, channels = _audio_track(path, ffprobe)
    # Stream native-rate PCM. Folding adjacent bins bounds memory even on feature-length video.
    command = [str(ffmpeg), "-nostdin", "-v", "error", "-i", win_cli_path(path), "-map", f"0:{stream_index}",
               "-acodec", "pcm_s16le", "-f", "s16le", "pipe:1"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=_NO_WINDOW) as process:
        frame_size = channels * 2
        peaks = []
        frames = 0
        span = 1
        tail = b""
        try:
            while True:
                chunk = process.stdout.read(65536)
                if not chunk:
                    break
                data = tail + chunk
                pos = 0
                while pos + span * frame_size <= len(data):
                    end = pos + span * frame_size
                    peaks.append(_pcm_peak(data[pos:end], 2))
                    pos = end
                    frames += span
                    if len(peaks) == 2 * bins:
                        peaks = [max(peaks[i], peaks[i + 1]) for i in range(0, len(peaks), 2)]
                        span *= 2
                tail = data[pos:]
            if tail:
                extra = len(tail) // frame_size
                if extra:
                    peaks.append(_pcm_peak(tail[:extra * frame_size], 2))
                    frames += extra
            if process.wait() != 0:
                raise ValueError("FFmpeg 音轨解码失败")
        finally:
            if process.poll() is None:
                process.kill()
    if len(peaks) > bins:
        # Map the variable-width final block onto the same timeline as the other bins.
        merged = []
        for index in range(bins):
            first = index * frames // (bins * span)
            end = ((index + 1) * frames + bins * span - 1) // (bins * span)
            merged.append(max(peaks[first:end]))
        peaks = merged
    return {"peaks": peaks, "duration": frames / rate, "sample_rate": rate, "channels": channels}


def _read_dict(path):
    with path.open(encoding="utf-8") as stream:
        result = json.load(stream)
    if not isinstance(result, dict):
        raise ValueError(f"文件格式无效：{path.name}")
    return result


def _object(value, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} 必须为对象")
    return value


def _list(value, name):
    if not isinstance(value, list):
        raise ValueError(f"{name} 必须为列表")
    return value


def _same_api_url(left, right, normalize):
    left = str(left or "").strip()
    right = str(right or "").strip()
    if left == right:
        return True
    if not left or not right:
        return False
    try:
        return normalize(left) == normalize(right)
    except ValueError:
        return False


def _api_secrets(settings):
    # Local API servers often use short placeholders such as "0" and "test".
    return {key for key in (settings.get("asr_api_key"), settings.get("llm_api_key"),
                            os.getenv("VOICE_EXTRACT_ASR_API_KEY"), os.getenv("VOICE_EXTRACT_LLM_API_KEY"))
            if key and len(key) >= 8}


def _contains_api_key(value, secrets):
    return any(key in value or key in unquote(value) for key in secrets)


def _job_has_credentials(value, secrets):
    if isinstance(value, dict):
        for key, item in value.items():
            name = str(key).strip().lower().replace("-", "_")
            if (name.endswith(("api_key", "apikey"))
                    or name in {"authorization", "proxy_authorization", "secret", "client_secret", "password",
                                "token", "access_token"}):
                return True
            if name in {"asr_api_config", "llm_config"}:
                if (not isinstance(item, dict) or item.keys() != {"base_url", "model"}
                        or any(not isinstance(v, str) or _contains_api_key(v, secrets) for v in item.values())):
                    return True
            elif _job_has_credentials(item, secrets):
                return True
    elif isinstance(value, (list, tuple)):
        return any(_job_has_credentials(item, secrets) for item in value)
    return isinstance(value, str) and value in secrets


class BusyError(RuntimeError):
    """An incompatible operation already owns the installation or output."""


class _BatchChanges:
    """Skip the metadata scan when Windows reports no output or annotation changes."""
    def __init__(self, directory):
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.FindFirstChangeNotificationW.argtypes = (wintypes.LPCWSTR, wintypes.BOOL, wintypes.DWORD)
        self.kernel.FindFirstChangeNotificationW.restype = wintypes.HANDLE
        self.kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        self.kernel.FindNextChangeNotification.argtypes = (wintypes.HANDLE,)
        self.kernel.FindCloseChangeNotification.argtypes = (wintypes.HANDLE,)
        # File/directory names, attributes (including reparse points), size and last write.
        self.handle = self.kernel.FindFirstChangeNotificationW(str(directory), True, 0x1F)
        if self.handle == ctypes.c_void_p(-1).value:
            self.handle = None

    def unchanged(self):
        if self.handle is None:
            return False
        result = self.kernel.WaitForSingleObject(self.handle, 0)
        if result == 258:  # WAIT_TIMEOUT
            return True
        if result != 0 or not self.kernel.FindNextChangeNotification(self.handle):
            self.close()
        return False

    def close(self):
        if self.handle is not None:
            self.kernel.FindCloseChangeNotification(self.handle)
            self.handle = None


def _file_signature(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    return (path.name, info.st_mtime_ns, info.st_size, info.st_ino, info.st_mode,
            getattr(info, "st_file_attributes", 0))


_VIDEO_SLICE_ENCODERS = (
    ("h264_nvenc", "video/mp4", ".mp4", ["-c:v", "h264_nvenc", "-preset", "p1", "-cq", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]),
    ("h264_mf", "video/mp4", ".mp4", ["-c:v", "h264_mf", "-b:v", "1800k", "-pix_fmt", "nv12", "-movflags", "+faststart"]),
    ("libx264", "video/mp4", ".mp4", ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]),
    ("libvpx", "video/webm", ".webm", ["-c:v", "libvpx", "-b:v", "1200k", "-deadline", "realtime", "-cpu-used", "8", "-pix_fmt", "yuv420p"]),
)


class StudioBackend:
    def __init__(self, install_root: Path | None = None):
        self.lock = threading.RLock()
        self._bg_seq = 0
        self.batch_lock = threading.RLock()
        self._batch_ready = threading.Condition(self.batch_lock)
        self._busy_batches: Counter[Path] = Counter()
        self._batch_undo_stacks: dict[str, deque[_BatchUndoEntry]] = {}
        self._last_edit_id = 0
        self._batch_cache: dict[str, tuple[tuple, dict]] = {}
        self._batch_cache_root = None
        self._batch_changes = None
        self.events = EventHub()
        self.shutdown_requested = threading.Event()
        self.install_root = (install_root or suggested_install_root()).resolve()
        self.context: BootstrapContext | None = load_cached_context(self.install_root)
        self.output_root = self.context.layout.output if self.context else self.install_root / "output"
        self.inspection = {}
        self._verified_python: Path | None = None
        self._activity = None
        self._active_extraction_batch: Path | None = None
        self._background = None
        self._corpus_activity = self._corpus_thread = None
        self._task_state = {}
        self._plans = {}
        self._checking_updates = False
        self._peaks = OrderedDict()
        self._media_slices = OrderedDict()
        self._video_slices = OrderedDict()
        self._video_slice_encoder = None
        self._logs = deque(maxlen=1500)
        self._job = {"running": False, "status": "idle", "progress": 0, "message": "", "rows": []}
        self._job_rejected_count: int = 0
        self._job_completed_episodes: list[int] = []
        self._process = self._process_job = self._reader = None
        self._stt_queue = queue.Queue()
        self._running_stt = None
        self._settings_epoch = 0
        self._asr_credentials_epoch = 0
        self._pending_stt: dict[tuple[Path, str], dict[int, _RawSTT]] = {}
        self._effective_stt_pending: dict[tuple[Path, str, int], _EffectiveSTT] = {}
        self._stt_writes: dict[Path, _STTBatchWrites] = {}
        self._stt_owner_id = f"{os.getpid()}:{uuid.uuid4().hex[:12]}"
        review_store._LIVE_STT_OWNERS.add(self._stt_owner_id)
        self._release_stt_owner = weakref.finalize(self, review_store._LIVE_STT_OWNERS.discard, self._stt_owner_id)
        self._stt_lease_batches: set[Path] = set()
        self._stt_queue_edits = {}
        self._stt_heartbeat = None
        self._stt_ready = threading.Condition(self.lock)
        self._runtime_switching = False
        self._stt_proc = self._stt_job = self._stt_replies = self._stt_thread = None
        self._vulkan_job_lock = threading.Lock()
        self._vulkan_server = self._vulkan_job = self._vulkan_spec = None
        self._cancelled = False
        self._last_heartbeat = None
        self._on_theme_changed = None

    def set_native_window_hooks(self, dialog_provider, on_theme_changed):
        global _native_dialog_provider
        with self.lock:
            _native_dialog_provider = dialog_provider
            self._on_theme_changed = on_theme_changed

    def heartbeat(self):
        with self.lock:
            self._last_heartbeat = time.monotonic()
        self.events.publish("heartbeat", {"time": time.time()})
        return {"alive": True}

    @property
    def last_heartbeat(self):
        with self.lock:
            return self._last_heartbeat

    def _claim(self, name):
        active = self._activity or (self._corpus_activity if name not in ("llm_correction", "export_seeds") else None)
        if self.shutdown_requested.is_set() or active:
            raise BusyError(f"当前操作尚未结束：{active or '关闭中'}")
        if self._checking_updates and name in ("update", "runtime_switch", "install"):
            raise BusyError("正在检查更新，请稍后再试")
        if name in ("export", "merge"):
            self._corpus_activity = name
        else:
            self._activity = name

    def _background_task(self, name, event, work, **metadata):
        if name == "llm_correction":
            metadata["job_id"] = uuid.uuid4().hex

        def release():
            if name in ("export", "merge"):
                self._corpus_thread = self._corpus_activity = None
            else:
                self._activity = None
                self._runtime_switching = False
            self._stt_ready.notify_all()

        def publish(status, value, message, **extra):
            data = dict(operation=name, status=status, progress=value, message=str(message), **metadata, **extra)
            with self.lock:
                self._task_state[event] = data
                self.events.publish(event, data)

        def run():
            try:
                result = work(lambda value, message: publish("running", value, message))
            except Exception as exc:
                status, message, extra = "error", str(exc), {"error": str(exc)}
            else:
                status, message, extra = "complete", "完成", {"result": result}
                if isinstance(result, dict) and "review_revision" in result:
                    extra["review_revision"] = result["review_revision"]
            with self._stt_ready:
                release()
                publish(status, 1, message, **extra)

        with self.lock:
            self._claim(name)
            try:
                publish("running", 0, "已开始")
                self._background = threading.Thread(target=run, name=f"studio-{name}")
                if name in ("export", "merge"):
                    self._corpus_thread = self._background
                self._background.start()
            except Exception:
                release()
                raise
        return {"started": True, "operation": name, **metadata}

    def _read_appearance(self):
        path = settings_path().with_name(_STUDIO_SETTINGS)
        try:
            stored = _read_dict(path)
        except (OSError, ValueError):
            stored = {}
        return _appearance(stored, path.parent)

    def get_settings(self):
        with self.lock:
            appearance, image = self._read_appearance()
            st = image.stat() if image else None
            return {**public_settings(load_settings()), **appearance, "has_bg_image": image is not None,
                    "bg_version": f"{st.st_mtime_ns}-{st.st_size}-{self._bg_seq}" if st else self._bg_seq}

    @staticmethod
    def _select_asr_options(options, changes, stored):
        engine = options["asr_engine"]
        if engine not in ASR_ENGINES:
            raise ValueError("未知 ASR 引擎")
        model = options["asr_model"]
        if not isinstance(model, str) or (model not in ASR_BY_ID and model not in ("custom", "")):
            raise ValueError("未知 ASR 模型")
        if "asr_model" not in changes and model != "custom" and engine != stored["asr_engine"]:
            model = next((item["id"] for item in ASR_MODELS if item["engine"] == engine), "custom")
            options["asr_model"] = model
        if model in ASR_BY_ID:
            options["asr_engine"] = ASR_BY_ID[model]["engine"]

    def set_settings(self, changes):
        cancel_before = None
        with self.lock:
            path = settings_path().with_name(_STUDIO_SETTINGS)
            current, _ = self._read_appearance()
            values = {**current, **changes}
            if "bg_image" in changes and changes["bg_image"] != current["bg_image"] and "bg_enabled" not in changes:
                del values["bg_enabled"]
            appearance, _ = _appearance(values, path.parent, strict=True)
            if "theme" not in changes and any(appearance[k] != current[k] for k in ("panel_color", "backdrop_color")):
                effective_color = appearance["panel_color"] or appearance["backdrop_color"]
                appearance["theme"] = "light" if _is_light_hex(effective_color) else "dark"
            if (DEFAULT_SETTINGS.keys() & changes.keys() or changes.get("llm_clear_api_key") is True
                    or changes.get("asr_clear_api_key") is True):
                stored = load_settings()
                updated = {**stored, **changes}
                for prefix, url_field, normalize in (
                        ("llm", "llm_base_url", normalize_chat_completions_url),
                        ("asr", "asr_api_base_url", normalize_audio_transcriptions_url)):
                    field = prefix + "_api_key"
                    key = changes.get(field)
                    if changes.get(prefix + "_clear_api_key") is True:
                        updated[field] = ""
                    elif not isinstance(key, str) or not key.strip():
                        updated[field] = stored[field]
                        if stored[field] and not _same_api_url(stored[url_field], updated[url_field], normalize):
                            if str(updated[url_field] or "").strip():
                                raise ValueError("接口地址已变更，请重新填写新服务的 API Key（或先清除旧密钥）")
                            updated[field] = ""
                if "stt_language" in changes:
                    updated["stt_language"] = normalize_stt_language(changes["stt_language"])
                self._select_asr_options(updated, changes, stored)
                clean = sanitize_settings(updated)
                if clean["llm_base_url"]:
                    normalize_chat_completions_url(clean["llm_base_url"])
                if clean["asr_api_base_url"]:
                    normalize_audio_transcriptions_url(clean["asr_api_base_url"])
                secrets = _api_secrets(clean)
                if any(_contains_api_key(clean[field], secrets) for field in (
                        "llm_base_url", "llm_model", "asr_api_base_url", "asr_api_model", "asr_model_path")):
                    raise ValueError("接口地址、模型名称和路径不能包含 API Key")
                save_settings(clean)
                asr_changed = any(clean[name] != stored[name] for name in clean if name.startswith("asr_"))
                if asr_changed or clean["stt_language"] != stored["stt_language"]:
                    self._settings_epoch += 1
                if (clean["asr_api_key"] != stored["asr_api_key"]
                        or not _same_api_url(clean["asr_api_base_url"], stored["asr_api_base_url"],
                                             normalize_audio_transcriptions_url)):
                    cancel_before = self._asr_credentials_epoch = self._settings_epoch
                if asr_changed:
                    self._stop_stt_worker()
            path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_json(path, appearance)
            theme_keys = ("theme", "surface_tint", "backdrop_color", "panel_color", "text_color")
            if self._on_theme_changed and any(current[k] != appearance[k] for k in theme_keys):
                self._on_theme_changed(appearance["theme"], appearance["backdrop_color"], appearance["text_color"])
            result = self.get_settings()
        if cancel_before is not None:
            # Queue producers acquire batch_lock before self.lock.
            self._cancel_remote_stt(cancel_before)
        return result

    def list_theme_presets(self) -> list[dict]:
        presets = []
        with self.lock:
            try:
                root = _plain_path(themes_dir()).resolve()
            except (ValueError, OSError):
                return presets
            for path in root.glob("*.json"):
                try:
                    if not _linked(path) and path.is_file():
                        presets.append(_preset_metadata(path, _read_preset(path)))
                except (ValueError, OSError, RecursionError):
                    continue
        return sorted(presets, key=lambda preset: (preset["name"].casefold(), preset["file"]))

    def save_theme_preset(self, data: dict) -> dict:
        cleaned = _clean_theme_preset(data)
        with self.lock:
            root = _plain_path(themes_dir()).resolve()
            root.mkdir(parents=True, exist_ok=True)
            for path in root.glob("*.json"):
                try:
                    if not _linked(path) and path.is_file() and _read_preset(path).get("name") == cleaned["name"]:
                        dest = _preset_path(path.name)
                        break
                except (ValueError, OSError, RecursionError):
                    continue
            else:
                base_stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", cleaned["name"]).strip(" .") or "_"
                if PureWindowsPath(base_stem + ".json").is_reserved():
                    base_stem = "_" + base_stem
                dest = _preset_path(base_stem + ".json")
                suffix = 2
                while dest.exists():
                    dest = _preset_path(f"{base_stem}_{suffix}.json")
                    suffix += 1
            stem = dest.stem
            assets = _relative(root, "assets")
            content = None
            enabled = False
            if data.get("bg_image_data"):
                ext, content = _decode_image_data_uri(data["bg_image_data"])
                enabled = bool(data.get("bg_enabled", True))
            elif bool(data.get("include_background", True)):
                current, image = self._read_appearance()
                if image and (current["bg_enabled"] or data.get("bg_enabled") is True):
                    ext, content = image.suffix.lower(), _image_file(image)
                    enabled = True

            obsolete = {p for p in assets.glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS
                        and p.with_suffix("") == assets / stem}
            relative = ""
            if content is not None:
                relative = f"assets/{stem}{ext}"
                image = _relative(root, relative)
                assets.mkdir(exist_ok=True)
                _atomic_image(image, content)
                obsolete.discard(image)
            cleaned.update(bg_image=relative, bg_enabled=enabled)
            _atomic_json(dest, cleaned)
            _remove_unused_assets(root, obsolete)
            return {**cleaned, "file": dest.name, "has_bg_image": bool(relative)}

    def apply_theme_preset(self, filename: str) -> dict:
        with self.lock:
            path = _preset_path(filename)
            raw = _read_preset(path)
            inline = raw.get("bg_image_data")
            content = None
            if inline:
                ext, content = _decode_image_data_uri(inline)
            preset = _preset_metadata(path, raw, valid_inline=content is not None)
            if content is None and preset["bg_image"]:
                image = _preset_image_path(path.parent, preset["bg_image"])
                ext, content = image.suffix.lower(), _image_file(image)

            changes = {key: preset[key] for key in ("theme", "accent_color", "wave_color", "backdrop_color",
                                                     "panel_color", "text_color",
                                                     "bg_opacity", "panel_opacity", "bg_blur", "bg_brightness")}
            changes.update(surface_tint=preset["backdrop_color"], accent_preset=filename, bg_enabled=False)
            if content is not None:
                root = _plain_path(settings_path().parent).resolve()
                dest = _relative(root, f"custom_background{ext}")
                _atomic_image(dest, content)
                self._bg_seq += 1
                changes.update(bg_image=dest.name, bg_enabled=preset["bg_enabled"])
            settings = self.set_settings(changes)
            if content is not None:
                _remove_background_files(root, keep=dest)
            return {"preset": preset, "settings": settings}

    def delete_theme_preset(self, filename: str) -> dict:
        with self.lock:
            path = _preset_path(filename)
            try:
                image = _preset_image_path(path.parent, _read_preset(path).get("bg_image"))
            except (FileNotFoundError, ValueError, RecursionError):
                image = None
            path.unlink(missing_ok=True)
            if image:
                _remove_unused_assets(path.parent, {image})
            return {"deleted": filename}

    def import_theme_preset(self, source_path: str) -> dict:
        source = _plain_path(_path(source_path))
        if source.suffix.lower() != ".json" or not source.is_file():
            raise ValueError("请选择 JSON 预设文件")
        with self.lock:
            raw = _read_preset(source)
            if not raw.get("bg_image_data"):
                image = _preset_image_path(source.parent, raw.get("bg_image"))
                if image:
                    raw["bg_image_data"] = _encode_image_data_uri(image)
            saved = self.save_theme_preset({**raw, "include_background": False})
            return self.apply_theme_preset(saved["file"])

    def export_theme_preset(self, dest_path: str, data: dict) -> dict:
        dest = _plain_path(_path(dest_path))
        if dest.suffix.lower() != ".json":
            raise ValueError("外观预设导出路径必须为 .json 文件")
        with self.lock:
            include = bool(data.get("include_background", True))
            name = data.get("name")
            if name is not None and not isinstance(name, str):
                raise ValueError("外观预设名称须为字符串")
            name = (name or "").strip()
            payload = ""
            if data.get("file"):
                path = _preset_path(data["file"])
                raw = _read_preset(path)
                cleaned = _clean_theme_preset({**raw, "name": name or raw.get("name")})
                if include and raw.get("bg_image_data"):
                    _decode_image_data_uri(raw["bg_image_data"])
                    payload = raw["bg_image_data"]
                elif include:
                    image = _preset_image_path(path.parent, raw.get("bg_image"))
                    if image and image.is_file():
                        payload = _encode_image_data_uri(image)
            else:
                current, image = self._read_appearance()
                active = current["accent_preset"]
                if active and not name:
                    for preset in self.list_theme_presets():
                        if active in (preset["file"], preset["name"]):
                            name = preset["name"]
                            break
                cleaned = _clean_theme_preset({**current, **data, "name": name or dest.stem})
                if include and image and current["bg_enabled"]:
                    payload = _encode_image_data_uri(image)
            cleaned["bg_enabled"] = bool(payload)
            if payload:
                cleaned["bg_image_data"] = payload
            _atomic_json(dest, cleaned)
            return {"path": str(dest), "has_bg_image": bool(payload)}

    def get_background_image_path(self) -> Path | None:
        with self.lock:
            _, image = self._read_appearance()
            return image

    def set_background_image(self, source_path: str | Path) -> dict:
        source = _path(source_path)
        parts = source.parts[1:] if source.anchor else source.parts
        if any(":" in part for part in parts) or _linked(source) or any(_linked(p) for p in source.parents):
            raise ValueError("背景图片不支持链接或数据流路径")
        ext = source.suffix.lower()
        if ext not in IMAGE_EXTENSIONS or not source.is_file():
            raise ValueError("请选择 PNG、JPEG、WebP 或 BMP 图片文件")
        if source.stat().st_size > _MAX_IMAGE_BYTES:
            raise ValueError("背景图片不能超过 25 MB")
        with self.lock:
            root = settings_path().parent.resolve()
            root.mkdir(parents=True, exist_ok=True)
            dest = root / f"custom_background{ext}"
            fd, temp = tempfile.mkstemp(dir=root, suffix=".tmp")
            try:
                with os.fdopen(fd, "wb") as output, source.open("rb") as stream:
                    header = stream.read(12)
                    _check_image_header(ext, header)
                    output.write(header)
                    while block := stream.read(256 * 1024):
                        if output.tell() + len(block) > _MAX_IMAGE_BYTES:
                            raise ValueError("背景图片不能超过 25 MB")
                        output.write(block)
                os.replace(temp, dest)
                self._bg_seq += 1
            finally:
                Path(temp).unlink(missing_ok=True)
            settings = self.set_settings({"bg_image": dest.name, "bg_enabled": True})
            _remove_background_files(root, keep=dest)
            return settings

    def clear_background_image(self) -> dict:
        with self.lock:
            self._bg_seq += 1
            settings = self.set_settings({"bg_image": "", "bg_enabled": False})
            _remove_background_files(settings_path().parent)
            return settings

    def _activity_state(self):
        return {"activity": self._activity or self._corpus_activity,
                "export_activity": self._corpus_activity,
                "export_progress": self._task_state.get("export_progress")}

    def bootstrap_state(self):
        with self.lock:
            root, ctx, scan = self.install_root, self.context, self.inspection
            if "component_rows" not in scan:
                quick = quick_component_snapshot(root, ctx.python if ctx else None)
                self.inspection = scan = {**quick, **scan}
            runtime = scan.get("runtime") or {}
            gpu = scan.get("nvidia") or {}
            version = local_version_info(root)
            state = {
                "version": version.get("version", APP_VERSION), "build": version.get("build", APP_BUILD),
                "status": "ready" if ctx else "needs_setup", "install_root": str(root),
                "python": str((ctx.python if ctx else scan.get("python") or scan.get("any_python")) or ""),
                "installed_assets": sorted(ctx.assets if ctx else scan.get("assets") or {}),
                "partial_install": bool(ctx and (ctx.python is None or not components_ready(ctx.assets))),
                "runtime": runtime, "gpu": gpu, "cuda": runtime.get("cuda_build") or gpu.get("cuda_toolkit"),
                "cuda_url": CUDA_OFFICIAL_URL, "pytorch_url": PYTORCH_OFFICIAL_URL,
                "directories": {"output": str(self.output_root), "work": str(root / "work"),
                                "logs": str(root / "logs"), "seeds": str(root / "seeds")},
                "inspection": scan, "settings": self.get_settings(), "tasks": dict(self._task_state),
                "stt_languages": STT_LANGUAGE_CATALOG, **self._activity_state(),
            }
        compat = scan.get("runtime_compat")
        if not compat:
            compat = self._inspect_runtime(root)
            if compat:
                with self.lock:
                    if self.install_root == root and self.inspection is scan:
                        self.inspection["runtime_compat"] = compat
        state["runtime_compat"] = compat
        return state

    @staticmethod
    def _inspect_runtime(root):
        try:
            return inspect_installed_runtime(root)
        except Exception:
            logging.getLogger(__name__).warning("无法读取运行库兼容性信息", exc_info=True)
            return {}

    @staticmethod
    def _runtime_profile(value):
        profile = str(value or "").strip() or None
        if profile not in (None, "auto", PROFILE_CU118, PROFILE_CU128):
            raise ValueError("运行库版本仅支持 auto、cu118 或 cu128")
        return profile

    def bootstrap(self, action, data):
        root = _path(data.get("install_root") or self.install_root).resolve()
        mode = data.get("mode", "portable")
        runtime_profile = self._runtime_profile(data.get("runtime_profile")) if action == "install" else None
        selection = {key: _list(data[key], key) for key in ("selected_groups", "component_keys", "asr_models")
                     if action == "install" and key in data}
        models = selection.get("asr_models") or []
        if any(not isinstance(model_id, str) or model_id not in ASR_BY_ID for model_id in models):
            raise ValueError("未知 ASR 模型")
        zero_entry = selection.get("selected_groups") == [] and "component_keys" not in selection and not models
        def run(report):
            if action == "scan":
                inspection = inspect_installation(root, reporter=report)
                if inspection["ready"]:
                    context = finalize_inspected_context(root, inspection, report)
                else:
                    layout = InstallLayout(root)
                    context = None
                    cached = load_cached_context(root)
                    if cached and (cached.python is None or not components_ready(cached.assets)
                                   or (layout.settings_path.is_file()
                                       and _read_dict(layout.settings_path).get("partial_install") is True)):
                        cached.python = inspection.get("python") or inspection.get("any_python") or cached.python
                        cached.assets = dict(inspection["assets"])
                        context = cached
            else:
                if mode in ("portable", "python", "resources") and not zero_entry:
                    self._pause_runtime_worker()
                if mode == "portable":
                    context = prepare_portable_context(root, report, runtime_profile=runtime_profile, **selection)
                elif mode in ("python", "resources"):
                    python = (install_python_runtime(root, report, runtime_profile=runtime_profile)
                              if mode == "python" and not zero_entry
                              and not python_free_selection(expand_selected_components(**selection)) else None)
                    context = prepare_context(root, python, report, runtime_profile=runtime_profile, **selection)
                else:
                    raise ValueError("未知安装方式")
                inspection = inspect_installation(root, preferred_python=context.python, reporter=report)
                self._select_installed_asr(context.assets, models[0] if len(models) == 1 else None)
            # Expose simple JSON, including the human-readable missing component rows.
            scan = {k: v for k, v in inspection.items() if k != "missing"}
            scan["missing"] = [item.key for item in inspection.get("missing", [])]
            with self.lock:
                if self.install_root != root:
                    self._stop_stt_worker()
                    self.output_root = root / "output"
                self.context, self.install_root, self.inspection = context, root, scan
                self._verified_python = None
                if action == "install":
                    self._discard_update_plans(root)
            result = {"status": "ready" if context else "needs_setup"}
            if zero_entry:
                result["zero_model_entry"] = True
            return result
        return self._background_task(action, "bootstrap_progress", run)

    def _select_installed_asr(self, assets, preferred=None):
        with self.lock:
            settings = load_settings()
            current = settings["asr_model"]
            if current == "custom":
                return
            installed = [model for model in ASR_MODELS if set(model["component_keys"]).issubset(assets)]
            if any(model["id"] == current for model in installed):
                return
            selected = next((model for model in installed if not preferred or model["id"] == preferred), None)
            if selected:
                settings.update(asr_engine=selected["engine"], asr_model=selected["id"], asr_model_path="")
            elif not installed and current:
                settings.update(asr_model="", asr_engine="auto")
            else:
                return
            save_settings(settings)
            self._settings_epoch += 1
            self._stop_stt_worker()

    def remove_asr_model(self, data):
        model_id = str(data.get("model_id") or "")
        if model_id not in ASR_BY_ID:
            raise ValueError("未知 ASR 模型")
        return self._remove_models(uninstall_asr_model, model_id)

    def remove_model_group(self, data):
        group_key = str(data.get("group_key") or "")
        if group_key not in {"diarize", "target_extract", "all_models"}:
            raise ValueError("未知模型组件组")
        return self._remove_models(uninstall_model_group, group_key)

    def _remove_models(self, uninstall, key):
        with self._stt_ready:
            self._require_runtime_idle()
            self._claim("remove_model")
            root = self.install_root
        try:
            self._pause_runtime_worker()
            result = uninstall(root, key)
            scan = quick_component_snapshot(root, self.context.python if self.context else None)
            assets = {key: Path(value) for key, value in scan["assets"].items()}
            with self.lock:
                inspection = {**scan, **self.inspection}
                for key in ("assets", "missing", "component_rows", "feature_groups", "asr_models",
                            "model_missing_mb", "ready"):
                    inspection[key] = scan[key]
                inspection["missing_mb"] = inspection["model_missing_mb"] + inspection["runtime_missing_mb"]
                self.inspection = inspection
                if self.context:
                    self.context.assets = assets
                self._select_installed_asr(assets)
            return {**result, "inspection": inspection}
        finally:
            with self._stt_ready:
                self._runtime_switching = False
                self._activity = None
                self._stt_ready.notify_all()

    def probe(self, paths):
        with self.lock:
            probe = self.context.ffprobe if self.context else None
        items = []
        for value in _list(paths, "paths"):
            path = media_path(value)
            streams = probe_media_streams(path, ffprobe_path=probe)
            selected = select_default_audio_stream(streams["audio"])
            candidates = discover_subtitles_for_target(path)
            best_sub = select_best_embedded_subtitle(streams["subtitles"])
            items.append({
                "path": str(path), **streams,
                "default_audio_track": selected["stream_index"] if selected else None,
                "subtitle": str(candidates[0]) if candidates else None,
                "subtitle_candidates": [str(p) for p in candidates],
                "default_subtitle_track": best_sub["stream_index"] if best_sub else None,
            })
        return items

    def scan_folder(self, folder):
        return [str(media_path(p)) for p in sorted(_path(folder).iterdir(), key=lambda p: p.name.casefold())
                if p.suffix.lower() in MEDIA_EXTENSIONS and p.is_file()]

    def expand_paths(self, raw_paths):
        items = []
        for raw in _list(raw_paths, "paths"):
            path = _path(raw)
            if ".." in path.parts or (path.drive and not path.is_absolute()):
                raise ValueError("媒体路径包含无效的目录引用")
            path = _plain_path(path).resolve(strict=True)
            is_dir = path.is_dir()
            if not is_dir and not path.is_file():
                raise ValueError("请选择普通文件或文件夹")
            item = {"input": str(path), "is_dir": is_dir, "name": path.name if is_dir else path.stem,
                    "audio_files": [], "video_files": [], "subtitle_files": []}
            files = sorted(path.iterdir(), key=lambda p: tuple(
                int(part) if part.isdecimal() else part for part in re.split(r"(\d+)", p.name.casefold())
            )) if is_dir else (path,)
            for file in files:
                ext = file.suffix.lower()
                if ext in AUDIO_EXTENSIONS:
                    key = "audio_files"
                elif ext in VIDEO_EXTENSIONS:
                    key = "video_files"
                elif ext in SUBTITLE_SUFFIXES:
                    key = "subtitle_files"
                else:
                    continue
                if is_dir:
                    file = _relative(path, file.name)
                if file.is_file():
                    item[key].append(str(file))
            items.append(item)
        return {"items": items, "seeds_root": str((self.install_root / "seeds").resolve())}

    def _installed_audio_tool(self, filename):
        for directory in (self.install_root / "resource" / "tools", self.install_root / "tools"):
            candidate = directory / filename
            if candidate.is_file():
                return candidate
        return None

    def _audio_tools(self):
        with self.lock:
            context = self.context
        if context:
            ffmpeg, probe = context.ffmpeg, context.ffprobe
        else:
            ffmpeg = os.environ.get("VOICE_EXTRACT_FFMPEG")
            if not ffmpeg or not Path(ffmpeg).is_file():
                ffmpeg = self._installed_audio_tool("ffmpeg.exe")
            probe = os.environ.get("VOICE_EXTRACT_FFPROBE")
            if not probe or not Path(probe).is_file():
                probe = self._installed_audio_tool("ffprobe.exe") or resolve_ffprobe()
                if not probe.is_file():
                    probe = shutil.which("ffprobe") or probe
        if not ffmpeg:
            sibling = Path(probe).with_name("ffmpeg" + Path(probe).suffix)
            ffmpeg = sibling if sibling.is_file() else shutil.which("ffmpeg")
        if not ffmpeg:
            raise FileNotFoundError("未找到 FFmpeg")
        return ffmpeg, probe

    def _read_pcm_slice(self, path, start, end):
        if path.suffix.lower() == ".wav":
            try:
                with wave.open(str(path), "rb") as wav:
                    rate, channels, width = wav.getframerate(), wav.getnchannels(), wav.getsampwidth()
                    if width not in (1, 2, 3, 4) or wav.getcomptype() != "NONE":
                        raise wave.Error("Unsupported PCM encoding")
                    first = round(start * rate)
                    stop = min(round(end * rate), wav.getnframes())
                    if first >= stop:
                        raise ValueError("指定范围内没有音频帧")
                    wav.setpos(first)
                    pcm = wav.readframes(stop - first)
                    if len(pcm) != (stop - first) * width * channels:
                        raise wave.Error("Truncated WAV")
                    return pcm, rate, channels, width, first / rate
            except (wave.Error, EOFError):
                pass
        ffmpeg, probe = self._audio_tools()
        stream_index, rate, channels = _audio_track(path, probe)
        command = [str(ffmpeg), "-nostdin", "-v", "error", "-ss", str(start), "-i", win_cli_path(path),
                   "-map", f"0:{stream_index}", "-t", str(end - start), "-acodec", "pcm_s16le",
                   "-f", "s16le", "pipe:1"]
        decoded = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_NO_WINDOW)
        if decoded.returncode or not decoded.stdout:
            raise ValueError("指定范围内没有可解码的音频")
        return decoded.stdout, rate, channels, 2, round(start * rate) / rate

    def _write_edit_audio(self, output, intervals, *, minimum=0., gap_seconds=0.12, smooth_joins=False,
                          piece_spans=None):
        if any(start < 0 or end <= start for _, start, end in intervals):
            raise ValueError("调整后的音频区间为空")
        formats = {_pcm_format(path) for path, _, _ in intervals} if len(intervals) > 1 else set()
        convert = len(formats) > 1 or None in formats

        def read_pcm(path, start, end):
            if not convert:
                return self._read_pcm_slice(path, start, end)[:4]
            ffmpeg, _ = self._audio_tools()
            command = [str(ffmpeg), "-nostdin", "-v", "error", "-ss", str(start), "-i", win_cli_path(path),
                       "-t", str(end - start), "-map", "0:a:0", "-ar", "48000", "-ac", "2",
                       "-c:a", "pcm_s16le", "-f", "s16le", "pipe:1"]
            result = subprocess.run(command, capture_output=True, creationflags=_NO_WINDOW)
            if result.returncode or not result.stdout:
                raise ValueError("FFmpeg 无法解码所选音频区间")
            return result.stdout, 48000, 2, 2

        chunks = (read_pcm(*interval) for interval in intervals)
        pcm, rate, channels, width = next(chunks)
        frame_size = width * channels
        frames = len(pcm) // frame_size
        gap = round(rate * gap_seconds)
        silence = bytes([128 if width == 1 else 0]) * (gap * frame_size)
        descriptor, name = tempfile.mkstemp(dir=output.parent, suffix=".tmp")
        try:
            with os.fdopen(descriptor, "wb") as stream, wave.open(stream, "wb") as wav:
                wav.setparams((channels, width, rate, 0, "NONE", "not compressed"))
                if smooth_joins and width == 2 and len(intervals) > 1:
                    pcm = _fade_edit_edges(pcm, rate, channels, False, True)
                wav.writeframesraw(pcm)
                if piece_spans is not None:
                    piece_spans.append((0., frames / rate))
                for index, (pcm, part_rate, part_channels, part_width) in enumerate(chunks, 1):
                    if (rate, channels, width) != (part_rate, part_channels, part_width):
                        raise ValueError("片段音频格式发生变化")
                    if smooth_joins and width == 2:
                        pcm = _fade_edit_edges(pcm, rate, channels, True, index < len(intervals) - 1)
                    wav.writeframesraw(silence)
                    wav.writeframesraw(pcm)
                    first_frame = frames + gap
                    frames = first_frame + len(pcm) // frame_size
                    if piece_spans is not None:
                        piece_spans.append((first_frame / rate, frames / rate))
            if frames < math.floor(minimum * rate):
                raise ValueError(f"每段音频至少需要 {minimum:.2f} 秒")
            os.replace(name, output)
            return frames / rate
        finally:
            Path(name).unlink(missing_ok=True)

    def get_media_slice_wav(self, audio_path, start: float, end: float) -> bytes:
        path = media_path(audio_path)
        start, end = _slice_bounds(start, end)
        key = (path, path.stat().st_mtime_ns, round(start, 3), round(end, 3))
        with self.lock:
            if key in self._media_slices:
                self._media_slices.move_to_end(key)
                return self._media_slices[key]
        pcm, rate, channels, width, _ = self._read_pcm_slice(path, start, end)
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setparams((channels, width, rate, 0, "NONE", "not compressed"))
            wav.writeframes(pcm)
        payload = buffer.getvalue()
        limit = 12 * 1024 * 1024
        if len(payload) <= limit:
            with self.lock:
                self._media_slices[key] = payload
                self._media_slices.move_to_end(key)
                while len(self._media_slices) > 24 or sum(map(len, self._media_slices.values())) > limit:
                    self._media_slices.popitem(last=False)
        return payload

    def get_video_slice_mp4(self, path_str: str, start: float, end: float) -> tuple[bytes, str]:
        src = _video_path(path_str)
        start, end = _slice_bounds(start, end)
        st = src.stat()
        key = (str(src), st.st_mtime_ns, st.st_size, round(start, 3), round(end, 3))
        with self.lock:
            if key in self._video_slices:
                self._video_slices.move_to_end(key)
                return self._video_slices[key]
            preferred = self._video_slice_encoder
        ffmpeg, ffprobe = self._audio_tools()
        seek = start + video_start_offset(src, ffprobe)
        with tempfile.TemporaryDirectory(prefix="voice_video_slice_") as directory:
            candidates = sorted(_VIDEO_SLICE_ENCODERS, key=lambda candidate: candidate[0] != preferred)
            for encoder, mime, suffix, options in candidates:
                output = Path(directory) / (encoder + suffix)
                command = [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{seek:.6f}",
                           "-i", win_cli_path(src), "-t", f"{end - start:.4f}", "-map", "0:V:0", "-an", "-sn", "-dn",
                           "-vf", "scale=w='min(854,max(2,trunc(iw/2)*2))':h=-2", *options, win_cli_path(output)]
                try:
                    result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                                            timeout=30, creationflags=_NO_WINDOW)
                except subprocess.TimeoutExpired as exc:
                    detail = "编码超过 30 秒 " + (exc.stderr or b"").decode("utf-8", "replace")[-1000:]
                else:
                    if result.returncode == 0 and output.is_file() and output.stat().st_size:
                        payload = output.read_bytes()
                        break
                    detail = result.stderr.decode("utf-8", "replace").strip()[-1000:] or f"退出码 {result.returncode}，无可用视频切片"
                with self.lock:
                    if self._video_slice_encoder == encoder:
                        self._video_slice_encoder = None
            else:
                raise ValueError(f"FFmpeg 已尝试所有候选编码器，仍无法生成视频切片。{encoder}：{detail}")
        limit = 32 * 1024 * 1024
        with self.lock:
            self._video_slice_encoder = encoder
            if len(payload) <= limit:
                self._video_slices[key] = (payload, mime)
                self._video_slices.move_to_end(key)
                while len(self._video_slices) > 16 or sum(len(data) for data, _ in self._video_slices.values()) > limit:
                    self._video_slices.popitem(last=False)
        return payload, mime

    def get_waveform_peaks(self, audio_path: Path, bins: int = 480, start=None, end=None) -> dict:
        path = media_path(audio_path)
        if not 1 <= bins <= 8192:
            raise ValueError("bins 必须在 1 到 8192 之间")
        sliced = start is not None or end is not None
        if sliced:
            start, end = _slice_bounds(start, end)
        key = (path, path.stat().st_mtime_ns, bins, round(start, 3) if sliced else None, round(end, 3) if sliced else None)
        with self.lock:
            if key in self._peaks:
                self._peaks.move_to_end(key)
                return self._peaks[key]
        result = None
        if sliced:
            pcm, rate, channels, width, actual_start = self._read_pcm_slice(path, start, end)
            samples = memoryview(pcm)
            stride = channels * width
            frames = len(samples) // stride
            count = min(frames, bins)
            peaks = []
            first = 0
            for index in range(count):
                stop = ((index + 1) * frames // count) * stride
                peaks.append(_pcm_peak(samples[first:stop], width))
                first = stop
            duration = frames / rate
            result = {"peaks": peaks, "duration": duration, "sample_rate": rate, "channels": channels,
                      "start": actual_start, "end": actual_start + duration}
        elif path.suffix.lower() == ".wav":
            try:
                result = _wave_envelope(path, bins)
            except (wave.Error, EOFError):
                pass
        if result is None:
            result = _decoded_envelope(path, bins, *self._audio_tools())
        if not sliced:
            result.update(start=0.0, end=result["duration"])
        with self.lock:
            self._peaks[key] = result
            self._peaks.move_to_end(key)
            if len(self._peaks) > 128:
                self._peaks.popitem(last=False)
        return result
 

    def _batch_dir(self, identifier, root=None):
        root = (root or self.output_root).resolve()
        path = _path(identifier)
        if path.is_absolute() and path.parent == root:
            path = Path(path.name)
        if len(PureWindowsPath(str(path)).parts) != 1 or path.name in (".", ".."):
            raise ValueError("无效的批次名称")
        batch = _relative(root, str(path))
        if not batch.is_dir():
            raise ResourceNotFoundError("批次不存在")
        return batch

    @contextmanager
    def _locked_batch(self, identifier):
        with self.batch_lock:
            batch = self._batch_dir(identifier)
            with batch_file_lock(batch):
                yield batch

    @staticmethod
    def _batch_completed(batch):
        try:
            return _read_dict(_relative(batch, "batch_state.json")).get("status") == "completed"
        except FileNotFoundError:
            return True  # Imported and legacy batches have no extraction checkpoint.
        except (OSError, ValueError):
            return False

    @staticmethod
    def _batch_pending_regroup(batch):
        try:
            state = _read_dict(_relative(batch, "batch_state.json"))
        except (OSError, ValueError):
            return False
        count = state.get("target_count")
        return (state.get("status") != "completed" and type(count) is int and count > 1
                and (state.get("mode") or "single") in ("zero_ref", "target_plus_all")
                and state.get("archive_ready") is not True)

    def _ensure_batch_editable(self, batch, *, structural=False, ordinal_write=False):
        if self._busy_batches[batch]:
            raise ValueError("该批次正在导出或合批中，请稍候再编辑")
        if structural and not self._batch_completed(batch):
            raise ValueError("该批次尚未完成提取或归档，暂不支持切分、合并或改归等结构编辑")
        if ordinal_write and self._batch_pending_regroup(batch):
            raise ValueError("多集发现批次尚未完成全集人物重整，请等待提取完成后再标注或选种")

    def _wait_for_batch_write(self, batch):
        # A recognition started before export still owns a valid result.
        self._batch_ready.wait_for(lambda: not self._busy_batches[batch] or self.shutdown_requested.is_set())
        self._ensure_batch_editable(batch, ordinal_write=True)

    def _resume_info(self, batch):
        state_path = _relative(batch, "batch_state.json")
        if not state_path.is_file():
            return None
        state = _read_dict(state_path)
        if state.get("status") == "completed" or not state.get("targets"):
            return None
        return {"name": batch.name, "path": str(batch), "mtime": state_path.stat().st_mtime,
                "completed": len(state.get("completed_indexes") or ()), "total": len(state["targets"])}

    def jobs_state(self):
        with self.lock:
            state = {**self._job, "rows": list(self._job["rows"]), "logs": list(self._logs),
                     **self._activity_state(), "rejected_count": self._job_rejected_count,
                     "completed_episodes": list(self._job_completed_episodes)}
            root = self.output_root
        incomplete = []
        for path in root.glob("*/batch_state.json"):
            try:
                batch = self._batch_dir(path.parent.name, root)
                info = self._resume_info(batch)
                if info:
                    incomplete.append(info)
            except (OSError, ValueError):
                continue
        state["incomplete"] = sorted(incomplete, key=lambda r: r["mtime"], reverse=True)
        return state

    @staticmethod
    def _archive_only(batch, state):
        if state.get("status") != "finalizing":
            return False

        # The worker owns any journal replay and the full sentence/fingerprint checks.
        count = state.get("target_count")
        archive_ok = (state.get("archive_ready") is True or count == 1
                      or (state.get("mode") or "single") not in ("zero_ref", "target_plus_all"))
        targets, done = state.get("targets"), state.get("completed_indexes")
        if (type(count) is not int or count < 1 or not isinstance(targets, list) or len(targets) != count
                or any(not isinstance(target, str) or not target for target in targets)
                or not isinstance(done, list) or len(done) != count
                or any(type(idx) is not int or idx != i for i, idx in enumerate(done, 1))
                or not archive_ok):
            return False
        manifest = _read_dict(_relative(batch, "batch_manifest.json"))
        episodes = manifest.get("targets")
        if (not isinstance(episodes, list) or len(episodes) != count or not isinstance(manifest.get("sentences"), list)
                or any(not isinstance(ep, dict) or ep.get("target_index", i) != i
                       or not isinstance(ep.get("target"), str)
                       or os.path.normcase(ep["target"]) != os.path.normcase(Path(targets[i - 1]).name)
                       for i, ep in enumerate(episodes, 1))):
            raise ValueError("批次清单与已提交集的顺序或数量不符")
        return True

    def _job_request(self, data, output):
        resume = data.get("resume_batch_dir")
        if resume:
            batch = self._batch_dir(resume, output)
            with self.batch_lock:
                self._ensure_batch_editable(batch)
                self._flush_stt_batch(batch)
            data = _read_dict(_relative(batch, "batch_state.json"))
            if data.get("status") == "completed":
                raise ValueError("批次已经完成")
            if self._archive_only(batch, data):
                # The worker reads the original extraction settings from the checkpoint.
                fields = ("targets", "references", "target_roles", "negative_groups", "export_all_speakers")
                return {"archive_only": True, "resume_batch_dir": str(batch), "output_root": str(output),
                        "options": {}, **{key: data[key] for key in fields if key in data}}
        targets = [str(media_path(p)) for p in _list(data.get("targets"), "targets")]
        if not targets:
            raise ValueError("请至少添加一个待提取文件")
        prefs = load_settings()
        excluded = {"blind_mode", "auto_next_on_rate", "auto_jump_on_create", "check_updates_on_startup",
                    "export_fade_ms", "export_pad_ms", "llm_base_url", "llm_model", "llm_api_key",
                    "asr_api_base_url", "asr_api_model", "asr_api_key"}
        options = {key: prefs[key] for key in DEFAULT_SETTINGS if key not in excluded}
        options["cluster_identity_mode"] = "enforce"
        extra = {"cluster_bootstrap", "cluster_bootstrap_max_rounds", "cluster_target_margin",
                 "cluster_keep_narration", "cluster_embedding_cache", "cluster_require_dominant",
                 "cluster_wavlm_channel", "cluster_wespeaker_arbitration", "cluster_raw_crosscheck",
                 "cluster_cross_episode_pool", "silence_split_seconds", "normalize_lufs", "target_lufs"}
        supplied = _object(data.get("options", {}), "options")
        options.update((key, value) for key, value in supplied.items() if key in options or key in extra)
        options["stt_language"] = normalize_stt_language(options["stt_language"])
        self._select_asr_options(options, supplied, prefs)
        if options["asr_model"] != "custom" or options["asr_engine"] == "openai_api":
            options["asr_model_path"] = ""
        for key in ("use_diarization", "use_target_extract", "use_stt"):
            options[key] = bool(options.get(key, True))
        options["use_target_extract"] = options["use_diarization"] and options["use_target_extract"]
        roles, groups = [], []
        if options["use_target_extract"]:
            raw_roles = data.get("target_roles") or [{"references": data.get("references") or []}]
            for i, role in enumerate(_list(raw_roles, "target_roles"), 1):
                refs = [str(media_path(p)) for p in _list(_object(role, "role").get("references", []), "references")]
                if refs:
                    roles.append({"name": str(role.get("name") or f"角色 {i}"), "references": refs})
            groups = [[str(media_path(p)) for p in _list(g, "排除参考")] for g in _list(data.get("negative_groups", []), "negative_groups") if g]
        subtitles = {}
        for target, name in _object(data.get("subtitles", {}), "subtitles").items():
            path = _path(name).resolve(strict=True)
            if path.suffix.lower() not in SUBTITLE_SUFFIXES or not path.is_file():
                raise ValueError(f"无效字幕：{name}")
            subtitles[str(media_path(target))] = str(path)
        tracks = {str(media_path(k)): int(v) for k, v in _object(data.get("audio_tracks", {}), "audio_tracks").items()}
        sub_tracks = {str(media_path(k)): int(v) for k, v in _object(data.get("subtitle_tracks", {}), "subtitle_tracks").items()}
        disabled_subs = sorted({str(media_path(p)) for p in _list(data.get("disabled_subtitles", []), "disabled_subtitles") if p})
        target_set = set(targets)
        if (set(subtitles) | set(tracks)) - target_set or any(v < 0 for v in tracks.values()):
            raise ValueError("字幕或音轨绑定无效")
        if (set(sub_tracks) | set(disabled_subs)) - target_set or any(v < 0 for v in sub_tracks.values()):
            raise ValueError("字幕轨或禁用字幕绑定无效")
        for target in disabled_subs:
            subtitles.pop(target, None)
            sub_tracks.pop(target, None)
        for target in subtitles:
            sub_tracks.pop(target, None)
        if not 0.50 <= float(options["speaker_threshold"]) <= 0.90:
            raise ValueError("声纹阈值应在 0.50 到 0.90 之间")
        if options.get("cluster_bootstrap") and options.get("export_all_sentences"):
            raise ValueError("单集自适应扩充参考与输出全部单句不能同时开启")
        request = {"targets": targets, "target_roles": roles, "references": roles[0]["references"] if roles else [],
                   "subtitles": subtitles, "subtitle_tracks": sub_tracks, "disabled_subtitles": disabled_subs,
                   "audio_tracks": tracks, "negative_groups": groups,
                   "export_all_speakers": options["use_diarization"] and bool(data.get("export_all_speakers") or not roles),
                   "options": options, "output_root": str(output)}
        if options["use_stt"] and options["asr_engine"] == "openai_api":
            request["asr_api_config"] = self._asr_public_config(prefs)
        if options.get("use_llm_correction"):
            if prefs["llm_base_url"]:
                normalize_chat_completions_url(prefs["llm_base_url"])
            request["llm_config"] = {"base_url": prefs["llm_base_url"], "model": prefs["llm_model"]}
        if resume:
            request["resume_batch_dir"] = str(batch)
        return request

    def _check_runtime_and_components(self, required_component_keys: Sequence[str], *,
                                      suggested_install_keys: Sequence[str] | None = None,
                                      reason: str = "", requires_python: bool = True,
                                      python_only: bool = False) -> dict | None:
        layout = InstallLayout(self.install_root)
        ctx = self.context
        ready_assets = {}
        if not python_only:
            ready_assets, _ = scan_assets(layout, None, quick=not requires_python)
            if ctx:
                with self.lock:
                    ctx.assets = ready_assets
        runtime_mb = 0
        if requires_python:
            python = ctx.python if ctx and ctx.python and ctx.python.is_file() else None
            if python_only:
                python = discover_any_python(python, install_root=self.install_root)
            elif python is None:
                python = discover_python(None, install_root=self.install_root)
            if python is None or (not python_only and self._verified_python != python):
                paths = [layout.packages, (ctx.source_root if ctx else layout.resource) / "vendor"]
                modules = probe_modules(python, paths) if python else {}
                if not (modules.get("torch") and modules.get("torchaudio")):
                    runtime_mb = PYTHON_PORTABLE_TORCH_MB if getattr(sys, "frozen", False) else PYTHON_DOWNLOAD_MB
                elif not all(modules.get(name) for name in MODULE_PACKAGES):
                    runtime_mb = 120
                self._verified_python = None if runtime_mb else python
            if ctx and python:
                ctx.python = python
        if not runtime_mb and all(k in ready_assets for k in required_component_keys):
            return None
        requested = set(suggested_install_keys or required_component_keys)
        missing_specs = [s for s in COMPONENTS if s.key in requested and s.key not in ready_assets]
        missing_keys = [s.key for s in missing_specs]
        groups = [g for g in FEATURE_GROUPS if requested.issuperset(g.component_keys)]
        if not groups:
            groups = [g for g in FEATURE_GROUPS if requested.intersection(g.component_keys) - {"vad_model"}]
        missing_groups = [g.label for g in groups if any(k in missing_keys for k in g.component_keys)]
        if any(set(model["own_component_keys"]).intersection(missing_keys) for model in ASR_MODELS):
            label = next(group.label for group in FEATURE_GROUPS if group.key == "stt")
            if label not in missing_groups:
                missing_groups.append(label)
        install_keys = missing_keys or list(dict.fromkeys(required_component_keys))
        if runtime_mb and not missing_keys and python_free_selection(tuple(install_keys)):
            install_keys = []
        return {"started": False, "needs_install": True, "missing_runtime": bool(runtime_mb),
                "runtime_download_mb": runtime_mb, "missing_groups": missing_groups,
                "missing_components": [{"key": s.key, "label": s.label, "download_mb": s.estimate_mb}
                                       for s in missing_specs],
                "component_keys": install_keys,
                "total_download_mb": runtime_mb + sum(s.estimate_mb for s in missing_specs), "reason": reason}

    @staticmethod
    def _asr_public_config(settings):
        return {"base_url": settings["asr_api_base_url"], "model": settings["asr_api_model"]}

    @staticmethod
    def _asr_api_settings(settings, overrides=None):
        overrides = overrides or {}
        base_url = str(overrides.get("base_url") or overrides.get("asr_api_base_url")
                       or settings["asr_api_base_url"]).strip()
        model = str(overrides.get("model") or overrides.get("asr_api_model") or settings["asr_api_model"]).strip()
        key = str(overrides.get("api_key") or overrides.get("asr_api_key") or "").strip()
        if not key and base_url and not _same_api_url(
                base_url, settings["asr_api_base_url"], normalize_audio_transcriptions_url):
            raise ValueError("测试其他 ASR 接口时请重新填写 API Key")
        return validate_asr_api_config(dict(base_url=base_url, model=model, api_key=key or settings["asr_api_key"]))

    def test_asr_api(self, data):
        return test_asr_api_connection(**self._asr_api_settings(load_settings(), data))

    def _asr_components(self, options, settings=None):
        model_id = options.get("asr_model", "whisper_turbo")
        if not model_id:
            raise ValueError("请先选择已安装的 ASR 模型或配置自定义识别引擎")
        if model_id == "custom":
            engine = options.get("asr_engine", "auto")
            if engine == "openai_api":
                self._asr_api_settings(settings or load_settings())
            else:
                try:
                    path = options.get("asr_model_path")
                    if engine == "auto" and path:
                        engine = detect_local_asr_engine(path)
                        options["asr_engine"] = engine
                    if engine == "whisper_vulkan":
                        self._vulkan_paths(options)
                    else:
                        resolve_asr_model(engine, model_id, path)
                except OSError as exc:
                    raise ValueError(str(exc)) from exc
            return []
        if model_id not in ASR_BY_ID:
            raise ValueError("未知 ASR 模型")
        return list(ASR_BY_ID[model_id]["own_component_keys"])

    def _job_components(self, request):
        if request.get("archive_only"):
            return [], ()
        options = request["options"]
        required = []
        if (options["use_diarization"] or not options["use_stt"]
                or options.get("asr_model") not in ("custom", "whisper_turbo_vulkan")):
            required.append("vad_model")
        if options["use_stt"]:
            required.extend(self._asr_components(options))
        if options["use_diarization"] or not options["use_stt"]:
            required.append("uvr_model")
            if options.get("use_singing_detector", True):
                required.append("panns_model")
            if options.get("use_overlap_detector", True):
                required.append("overlap_model")
        if options["use_diarization"]:
            required.extend(("sv_model", "camplus_model", "anime_char_model", "anime_va_model"))
            if options["use_target_extract"] and request["target_roles"]:
                required.extend(("wavlm_model", "wespeaker_model", "classifier_v2"))
        return required, tuple(required)

    def _release_extraction(self):
        self._process = self._process_job = None
        self._activity = self._active_extraction_batch = None
        self._stt_ready.notify_all()

    def start_job(self, data):
        with self.lock:
            self._claim("extraction")
            ctx = self.context
        try:
            output = _path(data.get("output_root") or self.output_root).resolve()
            # Keep resume validation and reservation atomic with STT manifest writes.
            with self.batch_lock:
                request = self._job_request(data, output)
                if request.get('resume_batch_dir'):
                    batch = Path(request['resume_batch_dir']).resolve()
                    if self._has_pending_stt(batch, include_external=True):
                        raise BusyError("该批次仍有语音识别任务正在进行，请等待识别完成后再继续未完成批次")
                else:
                    request['reserved_batch_id'] = new_batch_id()
                    batch = output / request['reserved_batch_id']
                with self.lock:
                    self._active_extraction_batch = batch.resolve()
            required, suggested = self._job_components(request)
            archive_only = request.pop("archive_only", False)
            reason = "补写 ZIP 需要先安装 Python 运行环境" if archive_only else "本次提取需要先安装缺失的运行环境或模型"
            check = self._check_runtime_and_components(required, suggested_install_keys=suggested,
                                                      python_only=archive_only, reason=reason)
            if check is not None:
                with self._stt_ready:
                    self._release_extraction()
                return check
            if not ctx:
                raise ValueError("请先完成安装或环境扫描")
        except Exception:
            with self._stt_ready:
                self._release_extraction()
            raise
        with self.lock:
            process = job = request_path = log = feedback = None
            try:
                if self.shutdown_requested.is_set():
                    raise BusyError("工作室已关闭")
                stored = {} if archive_only else load_settings()
                if _job_has_credentials(request, _api_secrets(stored)):
                    raise ValueError("任务参数不能包含 API Key")
                self._stop_stt_worker()
                env = ctx.backend_environment(output)
                env.pop("VOICE_EXTRACT_ASR_API_KEY", None)
                env.pop("VOICE_EXTRACT_LLM_API_KEY", None)
                if not archive_only:
                    if request.get("asr_api_config"):
                        if self._asr_public_config(stored) != request["asr_api_config"]:
                            raise ValueError("ASR 接口配置已变更，请重新启动提取")
                        env["VOICE_EXTRACT_ASR_API_KEY"] = self._asr_api_settings(stored)["api_key"]
                    if request.get("llm_config"):
                        if stored["llm_base_url"] != request["llm_config"]["base_url"]:
                            raise ValueError("LLM 接口配置已变更，请重新启动提取")
                        env["VOICE_EXTRACT_LLM_API_KEY"] = (stored["llm_api_key"]
                                                            or os.getenv("VOICE_EXTRACT_LLM_API_KEY", ""))
                feedback = BatchFeedback(ctx.layout.logs, batch, request)
                request['report_runtime'] = True
                output.mkdir(parents=True, exist_ok=True)
                ctx.layout.requests.mkdir(parents=True, exist_ok=True)
                ctx.layout.logs.mkdir(parents=True, exist_ok=True)
                job_id = uuid.uuid4().hex
                request_path = ctx.layout.requests / f"request_{job_id}.json"
                _atomic_json(request_path, request)
                log = (ctx.layout.logs / f"job_{job_id}.log").open("w", encoding="utf-8", buffering=1)
                if not request["options"].get("cleanup_work", False):
                    env.setdefault("VOICE_EXTRACT_PERSIST_CACHE", "1")
                process = subprocess.Popen(
                    [str(ctx.python), "-u", str(ctx.source_root / "desktop_worker.py"), str(request_path)],
                    cwd=ctx.source_root, env=env, stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                    creationflags=_NO_WINDOW | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
                )
                job = _WorkerJob(process)
                self._process, self._process_job, self._cancelled = process, job, False
                self.output_root = output
                self._logs.clear()
                self._job_rejected_count = 0
                self._job_completed_episodes = []
                self._job = {"running": True, "status": "running", "progress": 0, "message": "提取任务已启动",
                             "rows": [], "id": job_id, "log_path": log.name, "started_at": time.time()}
                self._reader = threading.Thread(target=self._read_worker, args=(process, job, request_path, log, feedback),
                                                name="studio-extraction")
                self._reader.start()
                return {"started": True, "id": job_id}
            except Exception as exc:
                self._release_extraction()
                self._job.update(running=False, status="idle")
                if feedback is not None:
                    feedback.finish('failed', f'{type(exc).__name__}: {exc}')
                if job:
                    job.close()
                if process:
                    process.kill()
                    process.wait()
                    process.stdout.close()
                if log:
                    log.close()
                if request_path:
                    request_path.unlink(missing_ok=True)
                raise

    def _read_worker(self, process, job, request_path, log, feedback):
        terminal = None
        try:
            with log, process.stdout as stream:
                for raw in stream:
                    log.write(raw)
                    line = raw.rstrip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except ValueError:
                        event = None
                    kind = event.get("type") if isinstance(event, dict) else None
                    if kind == 'feedback_runtime':
                        feedback.runtime(event)
                        continue
                    if kind == 'progress':
                        feedback.progress(event.get('value', 0), event.get('message', ''))
                    elif kind == 'episode_complete':
                        feedback.episode(event)
                    elif kind is None:
                        feedback.worker_line(line)
                    with self.lock:
                        if kind == "progress":
                            self._job.update(progress=event.get("value", 0), message=event.get("message", ""))
                            self._logs.append(self._job["message"])
                            self.events.publish("job_progress", event)
                        elif kind == "episode_complete":
                            episode_index = event.get("episode_index")
                            if isinstance(episode_index, str) and episode_index.isdecimal():
                                episode_index = int(episode_index)
                            if type(episode_index) is int and episode_index not in self._job_completed_episodes:
                                self._job_completed_episodes.append(episode_index)
                            self._job["rows"].extend(event.get("rows") or [])
                            self._job_rejected_count += event.get("rejected_count", 0)
                            self.events.publish("job_episode", event)
                        elif kind in ("complete", "error"):
                            if kind == "complete":
                                self._job_rejected_count = event.get("rejected_count", self._job_rejected_count)
                            terminal = event
                        else:
                            self._logs.append(line)
                            self.events.publish("job_log", {"message": line})
        except Exception as exc:
            terminal = {"type": "error", "message": str(exc)}
            if process.poll() is None:
                process.kill()
        finally:
            code = process.wait()
            if self._cancelled:
                terminal = {"type": "error", "message": "任务已取消", "cancelled": True}
            elif terminal is None or (code and terminal.get("type") == "complete"):
                terminal = {"type": "error", "message": f"提取进程未正常完成（退出码 {code}）"}
            success = terminal['type'] == 'complete'
            status = 'completed' if success else ('cancelled' if self._cancelled else 'failed')
            feedback.finish(status, terminal.get('traceback') or terminal.get('message', ''), code)
            try:
                request_path.unlink(missing_ok=True)
            finally:
                with self.lock:
                    job.close()
                    if success:
                        self._job.update(progress=1, rows=terminal.get("rows") or [])
                    self._job.update(running=False, status="idle", message=terminal.get("message", "提取完成"),
                                     result=terminal)
                    self._logs.append(self._job["message"])
                    self._release_extraction()
                    self.events.publish("job_complete" if success else "job_error", terminal)

    def cancel_job(self):
        with self.lock:
            process = self._process
            if process is None or process.poll() is not None:
                return {"cancelled": False}
            self._cancelled = True
            self._job.update(message="正在停止任务")
            try:
                process.terminate()
            finally:
                self._process_job.close()
            return {"cancelled": True}

    def _summarize_batch(self, batch):
        if _linked(batch) or not batch.is_dir():
            return None
        info = batch.stat()
        mpath = manifest_path(batch)
        review = existing_review_path(batch)
        signature = (info.st_mtime_ns, _file_signature(mpath), _file_signature(review),
                     _file_signature(batch / "batch_state.json"), _file_signature(review_store.stt_lease_path(batch)))
        cached = self._batch_cache.get(batch.name)
        if cached is not None and cached[0] == signature and not cached[1]["stt_pending"]:
            return cached

        with batch_file_lock(batch):
            mpath = _relative(batch, mpath.name)
            incomplete = self._resume_info(batch)
            if mpath.is_file():
                manifest = _read_dict(mpath)
            elif next(batch.glob("*.wav"), None):
                manifest = load_batch_manifest(batch)
            elif incomplete:
                manifest = {}
            else:
                return None
            rows = manifest.get("sentences") or []
            accepted = manifest.get("accepted_count")
            try:
                reviews = read_review(batch, manifest=manifest).get("reviews", {})
            except (OSError, ValueError):
                reviews = {}
            active = self._active_stt_ordinals(batch, manifest, reviews)
        summary = summarize_batch_speakers(batch, manifest, reviews)
        pending_speakers = {_speaker(rows[ordinal - 1]) for ordinal in active}
        for speaker in summary["speakers"]:
            speaker["stt_pending"] = speaker["speaker_label"] in pending_speakers
        speakers = manifest.get("speakers")
        if summary["speakers"]:
            count = len(summary["speakers"])
        elif isinstance(speakers, list) and speakers:
            count = sum(_speaker(s) not in ("", "_excluded") for s in speakers if isinstance(s, dict))
        else:
            count = len(_speaker_labels(manifest) - {"", "_excluded"})
        return signature, {
            "name": batch.name, "path": str(batch), "mtime": info.st_mtime,
            "mode": manifest.get("mode", "single"),
            "accepted_count": accepted if accepted is not None else sum(bool(r.get("accepted")) for r in rows),
            "speaker_count": count, "incomplete": bool(incomplete), **summary,
            "regroup_pending": self._batch_pending_regroup(batch), "stt_pending": bool(active),
        }

    def batches(self):
        with self.batch_lock:
            self._flush_all_stt_batches()
            root = self.output_root
            if self._batch_cache_root != root:
                if self._batch_changes is not None:
                    self._batch_changes.close()
                self._batch_changes = None
                self._batch_cache.clear()
                self._batch_cache_root = root
            unchanged = self._batch_changes is not None and self._batch_changes.unchanged()
            # A process can exit without changing any files. Recheck cached live leases.
            if not unchanged or any(row["stt_pending"] for _, row in self._batch_cache.values()):
                if not root.is_dir():
                    self._batch_cache.clear()
                    return []
                if os.name == "nt":
                    if _linked(root) or _linked(root.parent / "annotations"):
                        if self._batch_changes is not None:
                            self._batch_changes.close()
                            self._batch_changes = None
                    elif self._batch_changes is None:
                        self._batch_changes = _BatchChanges(root.parent)
                entries = {}
                for batch in root.iterdir():
                    if self.shutdown_requested.is_set():
                        return []
                    try:
                        entry = self._summarize_batch(batch)
                    except (OSError, ValueError):
                        continue
                    if entry is not None:
                        entries[batch.name] = entry
                self._batch_cache = entries
            return sorted((row.copy() for _, row in self._batch_cache.values()),
                          key=lambda row: row["mtime"], reverse=True)

    list_batches = batches

    def import_audio_folder(self, folder):
        src = _plain_path(_path(folder)).resolve(strict=True)
        if not src.is_dir() or _linked(src):
            raise ValueError("请选择本地音频文件夹")
        root = _plain_path(self.output_root).resolve()
        if src == root:
            raise ValueError("请选择一个批次或音频目录")
        root.mkdir(parents=True, exist_ok=True)
        with self.batch_lock:
            self._flush_stt_batch(src)
            in_place = src.parent == root
            if in_place:
                self._ensure_batch_editable(src)
            has_manifest = _relative(src, manifest_path(src).name).is_file()
            if has_manifest and not in_place and not self._batch_completed(src):
                raise ValueError("所选目录为未完成提取的断点批次，暂不支持跨目录导入；请先在原目录点击「继续未完成批次」完成提取后再导入")
            if not has_manifest:
                files = []
                for entry in sorted(src.iterdir()):
                    if _linked(entry):
                        continue
                    if entry.is_dir():
                        files.extend(p for p in sorted(entry.iterdir()) if not _linked(p)
                                     and p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS)
                    elif entry.is_file() and entry.suffix.lower() in AUDIO_EXTENSIONS:
                        files.append(entry)
                if not files:
                    raise ValueError("所选文件夹中未找到可导入的音频文件")
            dest = src
            if not in_place:
                safe_stem = re.sub(r'[^\w.-]+', "_", src.name).strip(" .") or "audio"
                name = time.strftime("%Y%m%d_%H%M%S") + "_import_" + safe_stem
                dest = root / name
                index = 1
                while dest.exists() or existing_review_path(dest).exists():
                    index += 1
                    dest = root / f"{name}_{index}"
                dest.mkdir()
            added = []
            saved_review = None
            try:
                if has_manifest and not in_place:
                    self._copy_imported_batch(src, dest)
                elif not has_manifest and not (in_place and all(
                        p.parent == src and p.suffix.lower() == ".wav" and _pcm_format(p)
                        for p in files)):
                    sentences = self._import_audio_files(src, dest, files, added)
                    annotation = _import_loose_reviews(src, dest, files, sentences)
                    if annotation is not None:
                        if in_place:
                            path = review_path(dest)
                            saved_review = (path, path.read_bytes() if path.is_file() else None)
                            write_review(dest, annotation, preserve_fields=True)
                        else:
                            _atomic_json(_relative(dest, "review_v2.json"), annotation)
                if has_manifest and not in_place:
                    for row in self._manifest(dest).get("sentences") or ():
                        if isinstance(row, dict):
                            for key in _FILE_FIELDS:
                                if row.get(key):
                                    _relative(dest, row[key])
                count = len(self.batch_detail(dest.name)["segments"])
                if self._batch_changes is not None:
                    self._batch_changes.close()
                    self._batch_changes = None
                self._batch_cache.pop(dest.name, None)
                batches = self.batches()
                self._batch_undo_stacks.pop(str(dest.resolve()), None)
                return {"name": dest.name, "imported_count": count, "batches": batches}
            except Exception:
                if in_place:
                    for path in reversed(added):
                        path.unlink(missing_ok=True)
                    if saved_review:
                        _restore_changed_metadata(*saved_review)
                else:
                    shutil.rmtree(dest)
                raise

    def _copy_imported_batch(self, src, dest):
        # Preserve episode directories, masters and annotation filenames. Never follow links.
        json_files = []
        for directory, subdirs, names in os.walk(src):
            base = Path(directory)
            subdirs[:] = [n for n in subdirs if not _linked(base / n)
                          and base / n not in {dest, self.output_root}]
            for name in names:
                path = base / name
                if _linked(path) or not path.is_file():
                    continue
                rel = path.relative_to(src)
                out = _relative(dest, rel)
                if path.suffix.lower() == ".json":
                    json_files.append((path, out))
                elif path.suffix.lower() in AUDIO_EXTENSIONS | VIDEO_EXTENSIONS | {".txt", ".lab", ".srt"}:
                    out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, out)

        def relocate(value, key="", directory=dest):
            if isinstance(value, dict):
                return {k: relocate(v, k, directory) for k, v in value.items()}
            if isinstance(value, list):
                return [relocate(v, key, directory) for v in value]
            if not isinstance(value, str) or not Path(value).is_absolute():
                return value
            path = Path(value)
            if path.is_relative_to(src):
                relative = path.relative_to(src)
            else:
                # A copied batch may still refer to its original installation.
                relative = next((Path(*path.parts[i:]) for i in range(1, len(path.parts))
                                 if (dest / Path(*path.parts[i:])).is_file()), None)
                if relative is None:
                    return value
            absolute = dest / relative
            if key in _FILE_FIELDS and absolute.is_relative_to(directory):
                return absolute.relative_to(directory).as_posix()
            return str(absolute)

        for path, out in json_files:
            out.parent.mkdir(parents=True, exist_ok=True)
            with path.open(encoding="utf-8-sig") as stream:
                _atomic_json(out, relocate(json.load(stream), directory=out.parent))
        annotation = existing_review_path(src)
        if annotation.is_file() and annotation.parent != src:
            _atomic_json(_relative(dest, "review_v2.json"), relocate(_read_dict(_plain_path(annotation))))

    def _import_audio_files(self, src, dest, files, added):
        sentences, speakers = [], {}
        for source in files:
            relative = source.relative_to(src)
            label = "" if source.parent == src else source.parent.name
            target = _relative(dest, relative.with_suffix(".wav"))
            pcm = source.suffix.lower() == ".wav" and _pcm_format(source)
            if not (pcm and source == target):
                target.parent.mkdir(parents=True, exist_ok=True)
                index = 1
                while target.exists():
                    index += 1
                    target = target.with_name(f"{source.stem}_{index}.wav")
                added.append(target)
                if pcm:
                    shutil.copy2(source, target)
                else:
                    ffmpeg, ffprobe = self._audio_tools()
                    proc = subprocess.run([str(ffmpeg), "-nostdin", "-v", "error", "-i", win_cli_path(source),
                                           "-map", "0:a:0", *_pcm_wav_options(source, ffprobe), win_cli_path(target)],
                                          capture_output=True, creationflags=_NO_WINDOW)
                    if proc.returncode:
                        raise ValueError(f"无法导入音频 {source.name}：" + proc.stderr.decode("utf-8", "replace")[-500:])
            duration = corpus_worker._wav_duration(target)
            text = audio_sidecar_text(source)
            sentences.append({"audio_file": target.relative_to(dest).as_posix(), "speaker_label": label,
                              "accepted": True, "start": 0.0, "end": duration, "text": text})
            if label:
                speaker = speakers.setdefault(label, {"speaker_label": label, "accepted_count": 0,
                                                      "total_duration": 0.0})
                speaker["accepted_count"] += 1
                speaker["total_duration"] += duration
        manifest = _manifest_output_path(dest)
        _atomic_json(manifest, {"mode": "imported", "accepted_count": len(sentences), "rejected_count": 0,
                                "speakers": list(speakers.values()), "sentences": sentences})
        added.append(manifest)
        return sentences

    def prewarm_batches(self):
        self.batches()

    def _cluster_summary(self, batch):
        result = []
        for path in sorted(batch.rglob("cluster_report.json")):
            _relative(batch, path.relative_to(batch))
            if path.stat().st_size > 8 * 1024 * 1024:
                with path.open(encoding="utf-8") as stream:
                    head = stream.read(65536)
                count = re.search(r'"cluster_count"\s*:\s*(\d+)', head)
                target = re.search(r'"target_cluster_id"\s*:\s*(\d+)', head)
                total, target_id = int(count[1]) if count else None, int(target[1]) if target else None
            else:
                try:
                    report = _read_dict(path)
                except (OSError, ValueError):
                    continue
                total = report.get("cluster_count")
                target_id = next((c.get("cluster_id") for c in report.get("clusters", []) if c.get("is_target")),
                                 report.get("target_cluster_id"))
            result.append({"episode": path.parent.relative_to(batch).as_posix(), "cluster_count": total, "target_cluster_id": target_id})
        return result

    @staticmethod
    def _read_manifest(batch):
        _relative(batch, manifest_path(batch).name)
        try:
            return load_batch_manifest(batch)
        except FileNotFoundError as exc:
            raise ResourceNotFoundError(str(exc)) from exc

    def _manifest(self, batch):
        with self.batch_lock:
            self._flush_stt_batch(batch)
            return self._read_manifest(batch)

    def _has_pending_stt(self, batch, *, include_external=False):
        if (any(key[0] == batch for key in self._pending_stt)
                or any(key[0] == batch for key in self._effective_stt_pending)):
            return True
        if not include_external:
            return False
        with review_store.stt_leases(batch) as shared:
            return bool(shared)

    def _local_stt_leases(self, batch):
        raw = {(ordinal, audio, token.task_id)
               for (root, audio), pending in self._pending_stt.items() if root == batch
               for ordinal, token in pending.items()}
        # A completed result still owns its manifest flag until the coalesced write succeeds.
        writes = self._stt_writes.get(batch)
        if writes:
            raw.update(key for key, result in writes.raw_changes.items() if result is not None)
        for ordinal, audio, task_id in raw:
            yield dict(kind="raw", ordinal=ordinal, audio_rel=audio, task_id=task_id)
        for (root, audio, ordinal), token in self._effective_stt_pending.items():
            if root == batch:
                yield dict(kind="effective", ordinal=ordinal, audio_rel=audio,
                           edit_sig=token.edit_sig, task_id=token.task_id)

    def _schedule_stt_heartbeat(self):
        if not self._stt_lease_batches or self.shutdown_requested.is_set():
            if self._stt_heartbeat is not None:
                self._stt_heartbeat.cancel()
                self._stt_heartbeat = None
        elif self._stt_heartbeat is None:
            timer = threading.Timer(60, StudioBackend._renew_stt_leases, args=(weakref.ref(self),))
            timer.daemon = True
            self._stt_heartbeat = timer
            timer.start()

    @staticmethod
    def _renew_stt_leases(owner_ref):
        owner = owner_ref()
        if owner is None:
            return
        with owner.batch_lock:
            if owner._stt_heartbeat is not threading.current_thread():
                return
            owner._stt_heartbeat = None
            for batch in tuple(owner._stt_lease_batches):
                try:
                    owner._sync_stt_leases(batch)
                except (OSError, ValueError):
                    logging.getLogger(__name__).exception("批次 %s 的转写任务续期失败", batch)
            owner._schedule_stt_heartbeat()

    def _sync_stt_leases(self, batch, *, remap=None):
        local = list(self._local_stt_leases(batch))
        if not local and batch not in self._stt_lease_batches and remap is None:
            return
        with review_store.stt_leases(batch) as leases:
            if remap is not None:
                leases[:] = [entry for entry in leases if remap(entry)]
            # Another window may have moved a surviving raw task while its result was buffered.
            positions = {entry["task_id"]: (entry["ordinal"], entry["audio_rel"]) for entry in leases
                         if entry["owner_id"] == self._stt_owner_id and entry.get("task_id")}
            leases[:] = [entry for entry in leases if entry["owner_id"] != self._stt_owner_id]
            now = time.time()
            for entry in local:
                if entry.get("task_id") in positions:
                    entry["ordinal"], entry["audio_rel"] = positions[entry["task_id"]]
                entry.update(owner_id=self._stt_owner_id, pid=os.getpid(), updated_at=now)
            leases.extend(local)
        if local:
            self._stt_lease_batches.add(batch)
        else:
            self._stt_lease_batches.discard(batch)
        self._schedule_stt_heartbeat()

    @contextmanager
    def _stt_queue_update(self, batch, *, remap=None):
        """Publish a bulk enqueue or remap once, before another window can inspect the manifest."""
        with self.batch_lock:
            if batch in self._stt_queue_edits:
                yield self._stt_queue_edits[batch]
                return
            with batch_file_lock(batch), ExitStack() as rollback:
                jobs = []

                def enqueue(audio, ordinal, token):
                    if isinstance(token, _RawSTT):
                        if (batch, audio) not in self._pending_stt:
                            rollback.callback(self._pending_stt.pop, (batch, audio), None)
                        pending, key = self._pending_stt.setdefault((batch, audio), {}), ordinal
                    else:
                        pending, key = self._effective_stt_pending, (batch, audio, ordinal)
                    if key in pending:
                        rollback.callback(pending.__setitem__, key, pending[key])
                    else:
                        rollback.callback(pending.pop, key, None)
                    pending[key] = token
                    jobs.append((batch, audio, ordinal, token))

                self._stt_queue_edits[batch] = enqueue
                try:
                    yield enqueue
                    if jobs or remap is not None:
                        self._sync_stt_leases(batch, remap=remap)
                finally:
                    del self._stt_queue_edits[batch]
                rollback.pop_all()
                for job in jobs:
                    self._stt_queue.put(job)

    def _active_stt_ordinals(self, batch, manifest, reviews):
        """Called with the batch locked, using the same manifest snapshot as the caller."""
        rows = manifest.get("sentences") or ()
        with review_store.stt_leases(batch) as shared:
            leases = [*shared, *self._local_stt_leases(batch)]
        raw, active = set(), set()
        for entry in leases:
            ordinal, audio = entry["ordinal"], entry["audio_rel"]
            if entry["kind"] == "raw":
                raw.add((ordinal, audio, entry.get("task_id")))
            elif (1 <= ordinal <= len(rows) and _row_audio(rows[ordinal - 1]) == audio
                  and entry["edit_sig"] == _stt_edit_signature(reviews.get(str(ordinal), {}))):
                active.add(ordinal)
        cleared = False
        for ordinal, row in enumerate(rows, 1):
            if not isinstance(row, dict) or not row.get("stt_pending"):
                continue
            if (ordinal, _row_audio(row), row.get("stt_task_id")) in raw:
                active.add(ordinal)
            else:
                row["stt_pending"] = False
                row.pop("stt_task_id", None)
                cleared = True
        if cleared:
            _atomic_json(_manifest_output_path(batch), manifest)
        return active

    def _stage_stt_change(self, batch, *, raw=None):
        writes = self._stt_writes.get(batch)
        if writes is None:
            writes = self._stt_writes[batch] = _STTBatchWrites(time.monotonic() + _STT_FLUSH_INTERVAL)
        writes.count += 1
        if raw is not None:
            ordinal, relative, task_id, result = raw
            writes.raw_changes[ordinal, relative, task_id] = result
        else:
            writes.feedback_dirty = True
        return writes

    @contextmanager
    def _stt_write(self, batch):
        with self.batch_lock:
            self._wait_for_batch_write(batch)
            with batch_file_lock(batch):
                yield

    def _commit_stt_changes(self, batch, writes, *, manifest_only):
        # Other windows can edit the batch during the flush interval. Only apply the
        # completed deltas to their original WAVs, never publish a cached manifest.
        with batch_file_lock(batch):
            manifest = self._read_manifest(batch)
            rows = manifest["sentences"]
            dirty = False
            tasks = {row["stt_task_id"]: row for row in rows if isinstance(row, dict) and row.get("stt_task_id")}
            for (ordinal, relative, task_id), result in writes.raw_changes.items():
                row = rows[ordinal - 1] if 1 <= ordinal <= len(rows) else None
                if task_id:
                    # A different window can insert, move or supersede a row while this result waits.
                    row = tasks.get(task_id)
                if not isinstance(row, dict) or not row.get("stt_pending") or row.get("stt_task_id") != task_id:
                    continue
                if _row_audio(row) != relative and not task_id:
                    continue
                if result is not None and _row_audio(row) == relative:
                    row.update(**result, whisper_text=result["text"])
                    (row.get("diagnostics") or {}).pop("llm_correction", None)
                _clear_stt_pending(row)
                dirty = True
            if dirty:
                _atomic_json(_manifest_output_path(batch), manifest)
            if writes.raw_changes:
                writes.raw_changes.clear()
                self._sync_stt_leases(batch)
            if writes.feedback_dirty and not manifest_only:
                sync_reviews(self.install_root / "logs", batch, manifest)

    def _timed_stt_flush(self, batch):
        with self.batch_lock:
            writes = self._stt_writes.get(batch)
            if writes is None or writes.timer is not threading.current_thread():
                return
            try:
                self._flush_stt_batch(batch)
            except Exception:
                # Keep the pending writes for the next result, external read or shutdown.
                logging.getLogger(__name__).exception("批次 %s 的转写结果定时保存失败", batch)

    def _flush_stt_batch(self, batch, *, force=True, manifest_only=False):
        """Called under batch_lock. External readers always force a fresh disk snapshot."""
        writes = self._stt_writes.get(batch)
        if writes is None:
            return
        pending = self._has_pending_stt(batch)
        if not writes.count:
            if not pending:
                del self._stt_writes[batch]
            return
        delay = writes.deadline - time.monotonic()
        if not force and pending and writes.count < _STT_FLUSH_COUNT and delay > 0:
            if writes.timer is None:
                # Recognition of the next sentence may block well past the deadline.
                writes.timer = threading.Timer(delay, self._timed_stt_flush, args=(batch,))
                writes.timer.daemon = True
                writes.timer.start()
            return
        if writes.raw_changes or (writes.feedback_dirty and not manifest_only):
            self._commit_stt_changes(batch, writes, manifest_only=manifest_only)
        if manifest_only:
            return
        if writes.timer is not None:
            writes.timer.cancel()
        if pending:
            self._stt_writes[batch] = _STTBatchWrites(time.monotonic() + _STT_FLUSH_INTERVAL)
        else:
            del self._stt_writes[batch]

    def _flush_all_stt_batches(self):
        # A failed write in one batch must not skip the others during shutdown.
        with ExitStack() as flushes:
            for batch in self._stt_writes:
                flushes.callback(self._flush_stt_batch, batch)

    def _finish_stt_event(self, batch, event, status, **result):
        try:
            try:
                self._flush_stt_batch(batch, force=False)
            finally:
                self._sync_stt_leases(batch)
        except Exception as exc:
            status, result = "error", {"error": str(exc)}
        self.events.publish("segment_stt", {**event, "status": status, **result})

    def _stt_selection(self):
        settings = load_settings()
        ctx = self.context
        assets = ctx.assets if ctx else {}
        model_id = settings["asr_model"]
        if model_id == "custom":
            self._asr_components(settings, settings)
            return settings, [], True
        model = ASR_BY_ID.get(model_id)
        if not model or not set(model["own_component_keys"]).issubset(assets):
            assets, _ = scan_assets(InstallLayout(self.install_root), None, quick=True)
            if ctx:
                ctx.assets = assets
            if not model_id:
                model = next((entry for entry in ASR_MODELS
                              if set(entry["own_component_keys"]).issubset(assets)), None)
        if not model:
            raise ValueError("没有可用的 ASR 模型，请安装模型或配置自定义识别引擎")
        settings.update(asr_engine=model["engine"], asr_model=model["id"], asr_model_path="")
        required = list(model["own_component_keys"])
        return settings, required, set(required).issubset(assets)

    def _stt_ffmpeg(self) -> Path:
        ffmpeg, _ = self._audio_tools()
        if not Path(ffmpeg).is_file():
            raise FileNotFoundError("未找到 FFmpeg，无法解码审听音频")
        return Path(ffmpeg)

    def _stt_available(self, selection=None) -> bool:
        ctx = self.context
        try:
            settings, _, available = selection or self._stt_selection()
            if not available:
                return False
            if settings["asr_engine"] in _DIRECT_STT_ENGINES:
                self._stt_ffmpeg()
                return True
        except (OSError, ValueError):
            return False

        python = ctx.python if ctx and ctx.python and ctx.python.is_file() else None
        if python is None:
            runtime = resolve_frozen_python(self.install_root)[0]
            if runtime.is_file():
                python = runtime
            elif not getattr(sys, "frozen", False):
                executable = Path(sys.executable)
                if executable.is_file():
                    python = executable
            if ctx and python is not None:
                ctx.python = python
        return python is not None

    def _stt_snapshot(self, settings=None):
        with self.lock:
            if settings is None:
                settings, _, _ = self._stt_selection()
            values = {name: settings.get(name, DEFAULT_SETTINGS[name]) for name in _STT_SETTING_NAMES}
            return MappingProxyType({**values, "settings_epoch": self._settings_epoch})

    def _auto_stt_snapshot(self):
        with self.lock:
            try:
                selection = self._stt_selection()
            except (OSError, ValueError):
                return None
            return self._stt_snapshot(selection[0]) if self._stt_available(selection) else None

    def _remote_stt_settings(self, settings):
        # Called under self.lock. Credentials stay in the settings store until dispatch.
        stored = load_settings()
        if (settings["settings_epoch"] < self._asr_credentials_epoch
                or not _same_api_url(settings["asr_api_base_url"], stored["asr_api_base_url"],
                                     normalize_audio_transcriptions_url)):
            raise _STTCancelled(_REMOTE_STT_CHANGED)
        return stored

    def _check_stt_request(self, settings):
        if self.shutdown_requested.is_set():
            raise _STTCancelled("工作室正在关闭，已取消转写")
        if settings["asr_engine"] == "openai_api":
            with self.lock:
                self._remote_stt_settings(settings)

    def _vulkan_paths(self, settings):
        assets = self.context.assets if self.context else scan_assets(InstallLayout(self.install_root), quick=True)[0]
        runtime_dir = assets.get("whisper_vulkan_runtime")
        runtime = Path(runtime_dir) / "whisper-server.exe" if runtime_dir else None
        if not runtime or not runtime.is_file():
            runtime = resolve_vulkan_runtime(self.install_root)
        model_path = settings.get("asr_model_path") or ""
        if not model_path and settings["asr_model"] == "whisper_turbo_vulkan":
            folder = assets.get("whisper_turbo_ggml")
            if folder:
                model_path = str(Path(folder) / "ggml-large-v3-turbo-q5_0.bin")
        return runtime, resolve_ggml_model(settings["asr_model"], model_path)

    def _bind_vulkan_job(self, proc):
        with self._vulkan_job_lock:
            previous = self._vulkan_job
            self._vulkan_job = _WorkerJob(proc)
            if previous is not None:
                previous.close()

    def _get_vulkan_server(self, settings):
        spec = self._vulkan_paths(settings)
        if self._vulkan_server is None or self._vulkan_spec != spec:
            self._stop_stt_worker()
            runtime, model = spec
            self._vulkan_server = WhisperVulkanServer(model, runtime, on_process_started=self._bind_vulkan_job)
            self._vulkan_spec = spec
        return self._vulkan_server

    def _stop_vulkan_server(self):
        with self.lock:
            server = self._vulkan_server
            self._vulkan_server = self._vulkan_spec = None
            try:
                if server is not None:
                    server.close()
            finally:
                with self._vulkan_job_lock:
                    job = self._vulkan_job
                    self._vulkan_job = None
                if job is not None:
                    job.close()

    def _start_stt_worker(self):
        python, resource, environment, preamble = resolve_frozen_python(self.install_root)
        if self.context and self.context.python:
            python = self.context.python
        if not getattr(sys, "frozen", False):
            source = Path(__file__).resolve().parent.parent
            if not python.is_file():
                python = Path(sys.executable)
            preamble += f"sys.path.insert(0, {str(source)!r}); "
            resource = source
        if self.context:
            environment.update(self.context.backend_environment(self.output_root))
        environment.pop("VOICE_EXTRACT_LLM_API_KEY", None)
        environment.pop("VOICE_EXTRACT_ASR_API_KEY", None)
        environment["PYTHONIOENCODING"] = "utf-8"
        script = preamble + "from launcher.stt_worker import main; main()"
        log_path = _plain_path(self.install_root / "logs" / "stt_worker.log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if log_path.is_file() and log_path.stat().st_size >= _STT_LOG_MAX_BYTES:
            try:
                log_path.replace(log_path.with_suffix(".log.1"))
            except OSError:
                logging.getLogger(__name__).warning("STT 日志轮转失败，将继续追加到原日志", exc_info=True)
        # Popen duplicates the handle for the child, so the parent can close its copy immediately.
        with log_path.open("ab") as stderr:
            proc = subprocess.Popen([str(python), "-B", "-X", "utf8", "-u", "-c", script],
                                    cwd=resource, env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=stderr, encoding="utf-8", creationflags=_NO_WINDOW)
        replies = queue.Queue()

        def read_replies():
            try:
                with proc.stdout as stream:
                    for line in stream:
                        replies.put(line)
            finally:
                replies.put(None)

        job = None
        try:
            job = _WorkerJob(proc)
            threading.Thread(target=read_replies, name="studio-stt-output", daemon=True).start()
        except Exception:
            if job:
                job.close()
            proc.kill()
            proc.wait()
            proc.stdin.close()
            proc.stdout.close()
            raise
        self._stt_proc, self._stt_job, self._stt_replies = proc, job, replies

    def _stop_stt_worker(self):
        # Called with self.lock held. The stdout reader never takes this lock.
        self._stop_vulkan_server()
        proc, job = self._stt_proc, self._stt_job
        self._stt_proc = self._stt_job = self._stt_replies = None
        if proc is None:
            return
        try:
            try:
                proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        finally:
            job.close()

    def _wait_for_stt(self):
        self._stt_ready.wait_for(lambda: self.shutdown_requested.is_set() or (
            self._activity != "extraction" and not self._runtime_switching))
        if self.shutdown_requested.is_set():
            raise RuntimeError("工作室已关闭")

    def _request_direct_stt(self, audio, language, settings):
        language = normalize_stt_language(language)
        with self._stt_ready:
            self._wait_for_stt()
            ffmpeg = self._stt_ffmpeg()
            server = self._get_vulkan_server(settings) if settings["asr_engine"] == "whisper_vulkan" else None
        wav_bytes = audio_file_to_wav16k_bytes(Path(win_cli_path(audio)), ffmpeg)
        if server is None:
            with self._stt_ready:
                self._wait_for_stt()
                stored = self._remote_stt_settings(settings)
                api = _ASRApi(self._asr_api_settings(stored, settings))
            text, reported, _ = parse_verbose_json(api.send(wav_bytes, language))
            detected = resolve_detected_language(text, reported, forced_language=language)
        else:
            while True:
                try:
                    text, detected, _ = server.transcribe_wav_bytes(wav_bytes, language)
                    break
                except RuntimeError:
                    with self._stt_ready:
                        if server is self._vulkan_server:
                            raise
                        self._wait_for_stt()
                        server = self._get_vulkan_server(settings)
        if text:
            text = normalize_transcript_punctuation(text, detected)
        return {"text": text, "language": detected.upper()}

    def _request_stt(self, audio, language, settings):
        if settings["asr_engine"] in _DIRECT_STT_ENGINES:
            return self._request_direct_stt(audio, language, settings)
        request_id = uuid.uuid4().hex
        payload = {"id": request_id, "audio_path": str(audio), "language": language,
                   "asr_engine": settings["asr_engine"], "asr_model": settings["asr_model"],
                   "asr_model_path": settings["asr_model_path"]}
        line = json.dumps(payload) + "\n"
        failures = 0
        while True:
            proc = None
            try:
                with self._stt_ready:
                    self._wait_for_stt()
                    if self._stt_proc is None or self._stt_proc.poll() is not None:
                        self._stop_stt_worker()
                        self._start_stt_worker()
                    proc, replies = self._stt_proc, self._stt_replies
                    proc.stdin.write(line)
                    proc.stdin.flush()
                response = replies.get(timeout=120)
                if response is None:
                    raise BrokenPipeError("语音识别进程意外退出")
            except (OSError, queue.Empty) as exc:
                with self.lock:
                    if proc is not None and proc is not self._stt_proc:
                        continue  # Extraction preempted this request. Resume after it finishes.
                    self._stop_stt_worker()
                if isinstance(exc, queue.Empty):
                    raise TimeoutError("语音识别超时（120 秒）") from exc
                if proc is None or failures:
                    raise
                failures += 1
                continue
            reply = json.loads(response)
            if reply.get("id") != request_id:
                raise ValueError("语音识别响应编号不匹配")
            if not reply.get("ok"):
                raise ValueError(reply.get("error") or "语音识别失败")
            return {"text": reply["text"], "language": reply["language"]}

    def _stt_segment(self, batch, relative, ordinal, token, force: bool = False):
        event = _stt_event(batch, relative, ordinal)

        def locate(manifest):
            rows = manifest.get("sentences") or ()
            row = rows[ordinal - 1] if 0 < ordinal <= len(rows) else None
            if self._pending_stt.get((batch, relative), {}).get(ordinal) is token:
                if (isinstance(row, dict) and _row_audio(row) == relative and row.get("stt_pending")
                        and row.get("stt_task_id") == token.task_id):
                    return row
                if token.task_id:
                    self._stage_stt_change(batch, raw=(ordinal, relative, token.task_id, None))
            self.events.publish("segment_stt", {**event, "status": "cancelled"})
            return None

        with self.batch_lock, batch_file_lock(batch):
            if self.shutdown_requested.is_set():
                return
            manifest = self._read_manifest(batch)
            row = locate(manifest)
            if row is None:
                return
            original = read_review(batch, preserve_fields=True, manifest=manifest).get("reviews", {}).get(str(ordinal), {})
            original_revised = original.get("revised_text")
            unedited = not _stt_edit_signature(original)
            has_plain_revised = original_revised is not None and unedited
            empty_override = original_revised == "" and unedited
            auto_override = bool(original.get("boundary_stt_auto")) and unedited
            self._sync_stt_leases(batch)
            self.events.publish("segment_stt", {**event, "status": "running"})
        try:
            audio = _relative(batch, relative)
            settings = token.settings
            language = _segment_stt_language(row, settings)
            self._check_stt_request(settings)
            result = self._request_stt(audio, language, settings)
            status = "error" if "error" in result else "done"
        except _STTCancelled as exc:
            status, result = "cancelled", {"error": str(exc)}
        except Exception as exc:
            status, result = "error", {"error": str(exc)}
        with self._stt_write(batch):
            manifest = self._read_manifest(batch)
            row = locate(manifest)
            if row is None:
                return
            writes = self._stage_stt_change(batch, raw=(ordinal, relative, token.task_id,
                                                       result if status == "done" else None))
            forced_override = force and has_plain_revised
            if (empty_override or auto_override or forced_override) and "error" not in result:
                # Commit the replacement before clearing the review. Keep feedback on the batch timer.
                self._flush_stt_batch(batch, manifest_only=True)
                annotation = read_review(batch, preserve_fields=True, manifest=manifest)
                review = annotation.get("reviews", {}).get(str(ordinal), {})
                clear_auto = auto_override and review.get("boundary_stt_auto")
                if (review.get("revised_text") == original_revised and not _stt_edit_signature(review)
                        and (empty_override or clear_auto or forced_override)):
                    review.pop("revised_text", None)
                    if empty_override:
                        event["cleared_empty_override"] = True
                    else:
                        review.pop("boundary_stt_auto", None)
                        review.pop("stt_edit_sig", None)
                        event["cleared_auto_override" if clear_auto else "cleared_revised_override"] = True
                    if not review.get("label") and review.keys() <= {"ordinal", "filename", "audio_rel", "label"}:
                        del annotation["reviews"][str(ordinal)]
                    annotation["updated_at"] = time.time()
                    write_review(batch, annotation, preserve_fields=True, expected_revision=annotation.get("revision", 0))
                    writes.feedback_dirty = True
                    event["review_revision"] = annotation["revision"]
            pending = self._pending_stt[batch, relative]
            del pending[ordinal]
            if not pending:
                del self._pending_stt[batch, relative]
            self._finish_stt_event(batch, event, status, **result)

    def _transcribe_effective_audio(self, batch, relative, row, review, queued, ordinal):
        from launcher.audio_export import native_clip

        partial = review.get("label") == "partial"
        with tempfile.TemporaryDirectory(prefix="studio_stt_") as directory:
            scratch = Path(directory)
            adjusted = scratch / "adjusted.wav"
            # Boundary-only recognition can render directly to its final 16 kHz WAV.
            # For partials keep the original rate until all retained spans are known.
            try:
                source, duration, applied_left, _ = _effective_audio_source(
                    batch, row, review, _relative(batch, relative), adjusted,
                    sample_rate=None if partial else 16000, fast_clip=True)
            except ValueError as exc:
                return {"error": str(exc)}
            orig_lo, orig_hi = applied_left, applied_left + duration
            if partial:
                keeps_orig = _partial_keeps_orig(orig_lo, orig_hi, partial_intervals(row, review))
                if not keeps_orig:
                    return {"text": "", "partial_texts": [],
                            "language": row.get("language") or row.get("language_code") or "auto"}
            else:
                keeps_orig = [(orig_lo, orig_hi)]

            settings = queued.settings
            language = _segment_stt_language(row, settings)
            detected = language
            piece_texts = []
            for index, (a, b) in enumerate(keeps_orig):
                with self.batch_lock:
                    if self._effective_stt_pending.get((batch, relative, ordinal)) is not queued:
                        return None
                piece = source
                if partial or source != adjusted:
                    keep_src = (max(0.0, a - applied_left), min(duration, b - applied_left))
                    piece = scratch / f"piece_{index}.wav"
                    native_clip(source, piece, *keep_src, sample_rate=16000, normalize_level=True)
                    with self.batch_lock:
                        if self._effective_stt_pending.get((batch, relative, ordinal)) is not queued:
                            return None
                self._check_stt_request(settings)
                result = self._request_stt(piece, language, settings)
                piece_texts.append(str(result["text"] or "").strip())
                detected = result.get("language") or detected

        if not partial:
            return {"text": piece_texts[0], "language": detected}
        texts = [{"start": round(a, 4), "end": round(b, 4), "text": text}
                 for (a, b), text in zip(keeps_orig, piece_texts)]
        return {"text": " ;; ".join(piece_texts) if any(piece_texts) else "",
                "language": detected, "partial_texts": texts}

    def _stt_effective_segment(self, batch, relative, queued: _EffectiveSTT, ordinal):
        key = (batch, relative, ordinal)
        target = queued.queued_target
        event = _stt_event(batch, relative, ordinal, queued)

        def finish(status, **result):
            if self._effective_stt_pending.get(key) is not queued:
                return
            self._effective_stt_pending.pop(key, None)
            self._finish_stt_event(batch, event, status, **result)

        def current():
            # Structural edits remap queued ordinals under the same lock.
            if self._effective_stt_pending.get(key) is not queued:
                return None
            manifest = self._read_manifest(batch)
            rows = manifest["sentences"]
            annotation = read_review(batch, manifest=manifest)
            if 1 <= ordinal <= len(rows) and _row_audio(rows[ordinal - 1]) == relative:
                review = (annotation.get("reviews") or {}).get(str(ordinal), {})
                if queued.matches(review) and _relative(batch, relative).is_file():
                    return manifest, annotation, rows[ordinal - 1], review
            finish("cancelled", review_revision=annotation.get("revision", 0))
            return None

        try:
            with self.batch_lock, batch_file_lock(batch):
                if self.shutdown_requested.is_set():
                    return
                snapshot = current()
                if snapshot is None:
                    return
                row, review = snapshot[2:]
                self._sync_stt_leases(batch)
                self.events.publish("segment_stt", {**event, "status": "running"})

            try:
                self._check_stt_request(queued.settings)
                result = self._transcribe_effective_audio(batch, relative, row, review, queued, ordinal)
            except _STTCancelled as exc:
                with self.batch_lock:
                    finish("cancelled", error=str(exc))
                return
            except Exception as exc:
                result = {"error": str(exc)}
            if result is None:
                with self.batch_lock:
                    finish("cancelled")
                return
            with self._stt_write(batch):
                latest = current()
                if latest is None:
                    return
                if "error" in result:
                    finish("error", **result)
                    return
                manifest, annotation, _, review = latest
                review[target] = result["text"]
                review.update(language=result.get("language"), language_sig=queued.edit_sig, stt_edit_sig=queued.edit_sig)
                if target == "partial_text":
                    review.update(partial_texts=result["partial_texts"], partial_stt_auto=True)
                else:
                    review["boundary_stt_auto"] = True
                annotation["updated_at"] = time.time()
                write_review(batch, annotation, expected_revision=annotation.get("revision", 0))
                self._stage_stt_change(batch)
                finish("done", review_revision=annotation["revision"], language_sig=queued.edit_sig,
                       stt_edit_sig=queued.edit_sig, **result)
        except Exception as exc:
            # Failure to read or atomically save the annotation must also end
            # this task, without clearing a newer edit queued in the meantime.
            with self.batch_lock:
                finish("error", error=str(exc))

    def _consume_stt(self):
        while True:
            task = self._stt_queue.get()
            try:
                if task is None:
                    return
                batch, relative, ordinal, token = task
                if self.shutdown_requested.is_set():
                    with self.batch_lock:
                        self._cancel_stt_queue()
                    return
                with self.batch_lock:
                    self._running_stt = token
                if isinstance(token, _RawSTT):
                    key = (batch, relative)
                    with self.batch_lock:
                        if self._pending_stt.get(key, {}).get(ordinal) is not token:
                            continue
                    try:
                        self._stt_segment(batch, relative, ordinal, token, force=token.force)
                    finally:
                        with self.batch_lock:
                            pending = self._pending_stt.get(key, {})
                            if not self.shutdown_requested.is_set() and pending.get(ordinal) is token:
                                pending.pop(ordinal)
                                if not pending:
                                    del self._pending_stt[key]
                                self._cancel_raw_write(batch, relative, ordinal, token)
                                self._flush_stt_batch(batch, force=False)
                                self._sync_stt_leases(batch)
                else:
                    self._stt_effective_segment(batch, relative, token, ordinal)
            except Exception as exc:
                event = _stt_event(batch, relative, ordinal, token if isinstance(token, _EffectiveSTT) else None)
                self.events.publish("segment_stt", {**event, "status": "error", "error": str(exc)})
            finally:
                with self.batch_lock:
                    self._running_stt = None
                self._stt_queue.task_done()

    def _cancel_remote_stt(self, epoch):
        def obsolete(token):
            return (token is not self._running_stt and token.settings["asr_engine"] == "openai_api"
                    and token.settings["settings_epoch"] < epoch)

        def notify(event):
            self.events.publish("segment_stt", {**event, "status": "cancelled", "error": _REMOTE_STT_CHANGED})

        with self.batch_lock:
            changed = set()
            for (batch, relative), pending in list(self._pending_stt.items()):
                for ordinal, token in list(pending.items()):
                    if obsolete(token):
                        del pending[ordinal]
                        self._stage_stt_change(batch, raw=(ordinal, relative, token.task_id, None))
                        changed.add(batch)
                        notify(_stt_event(batch, relative, ordinal))
                if not pending:
                    del self._pending_stt[batch, relative]
            for key, token in list(self._effective_stt_pending.items()):
                if obsolete(token):
                    del self._effective_stt_pending[key]
                    changed.add(key[0])
                    notify(_stt_event(*key, token))
            for batch in changed:
                with batch_file_lock(batch):
                    self._flush_stt_batch(batch)
                    self._sync_stt_leases(batch)

    def _cancel_raw_write(self, batch, relative, ordinal, token):
        writes = self._stt_writes.get(batch)
        if writes is None or (ordinal, relative, token.task_id) not in writes.raw_changes:
            self._stage_stt_change(batch, raw=(ordinal, relative, token.task_id, None))

    def _cancel_stt_queue(self):
        """Drop queued work under batch_lock and clear owned flags in the same writes as completed results."""
        while True:
            try:
                self._stt_queue.get_nowait()
            except queue.Empty:
                break
            self._stt_queue.task_done()
        for (batch, relative), pending in self._pending_stt.items():
            for ordinal, token in pending.items():
                self._cancel_raw_write(batch, relative, ordinal, token)
        self._pending_stt.clear()
        self._effective_stt_pending.clear()
        for batch in tuple(self._stt_lease_batches):
            try:
                self._sync_stt_leases(batch)
            except (OSError, ValueError):
                # Let shutdown stop the worker even if a lease file is temporarily unavailable.
                logging.getLogger(__name__).exception("批次 %s 的转写任务清理失败", batch)

    def _ensure_stt_consumer(self):
        if self._stt_thread is None:
            self._stt_thread = threading.Thread(target=self._consume_stt, name="studio-stt", daemon=True)
            self._stt_thread.start()

    def _queue_raw_stt(self, batch, relative, ordinal, force: bool = False, *, settings=None, task_id=None):
        with self._stt_queue_update(batch) as enqueue:
            if self.shutdown_requested.is_set():
                self._stage_stt_change(batch, raw=(ordinal, relative, task_id, None))
                return
            pending = self._pending_stt.get((batch, relative), {}).get(ordinal)
            if pending is None or (force and not pending.force) or pending.task_id != task_id:
                enqueue(relative, ordinal, _RawSTT(settings or self._stt_snapshot(), force, task_id))

    def _enqueue_stt(self, batch, rows, force: bool = False, *, settings=None):
        # Segment edits and close() serialize queue producers under batch_lock.
        if not rows:
            return
        settings = settings or self._auto_stt_snapshot()
        if settings is None or self.shutdown_requested.is_set():
            with batch_file_lock(batch):
                manifest = self._manifest(batch)
                for ordinal, row in rows:
                    _clear_stt_pending(manifest["sentences"][ordinal - 1])
                    _clear_stt_pending(row)
                _atomic_json(_manifest_output_path(batch), manifest)
            return
        with self._stt_queue_update(batch):
            self._ensure_stt_consumer()
            for ordinal, row in rows:
                self._queue_raw_stt(batch, _row_audio(row), ordinal, force=force, settings=settings,
                                    task_id=row.get("stt_task_id"))

    def _enqueue_effective_stt(self, batch, relative, ordinal, edit_sig, review=None, *, auto=False, settings=None) -> bool:
        if review is None:
            review = (read_review(batch).get("reviews") or {}).get(str(ordinal), {})
        if auto and _manual_stt_text(review):
            return False
        target = "partial_text" if review.get("label") == "partial" else "revised_text"
        partial_texts = copy.deepcopy(review.get("partial_texts")) if target == "partial_text" else None
        queued = _EffectiveSTT(edit_sig, target, review.get(target), partial_texts, settings or self._stt_snapshot(), auto)
        return self._schedule_effective_stt(batch, relative, ordinal, queued)

    def _schedule_effective_stt(self, batch, relative, ordinal, queued: _EffectiveSTT) -> bool:
        key = (batch, relative, ordinal)
        with self._stt_queue_update(batch) as enqueue:
            if self.shutdown_requested.is_set() or self._effective_stt_pending.get(key) == queued:
                return False
            self._ensure_stt_consumer()
            enqueue(relative, ordinal, queued)
            return True

    def _remap_stt(self, batch, sentences, mapping, annotation, manual=()):
        """Rebind surviving work after a committed edit. Remove old keys before reusing ordinals."""
        reviews = annotation.get("reviews") or {}
        moved = []

        def destination(ordinal):
            index = mapping.get(ordinal) if mapping is not None else ordinal
            if index is None or not 1 <= index <= len(sentences):
                return None, None
            return index, _row_audio(sentences[index - 1])

        def cancel(relative, ordinal, queued=None):
            event = _stt_event(batch, relative, ordinal, queued)
            self.events.publish("segment_stt", {**event, "status": "cancelled",
                                                "review_revision": annotation.get("revision", 0)})

        def remap_lease(entry):
            index, audio = destination(entry["ordinal"])
            if not audio:
                return False
            if entry["kind"] == "raw":
                row = sentences[index - 1]
                if not row.get("stt_pending") or row.get("stt_task_id") != entry.get("task_id"):
                    return False
            elif str(index) in manual or _stt_edit_signature(reviews.get(str(index), {})) != entry["edit_sig"]:
                return False
            entry.update(ordinal=index, audio_rel=audio)
            return True

        for (root, relative), pending in list(self._pending_stt.items()):
            if root != batch:
                continue
            for ordinal, token in list(pending.items()):
                index, audio = destination(ordinal)
                if (audio and sentences[index - 1].get("stt_pending")
                        and sentences[index - 1].get("stt_task_id") == token.task_id):
                    if (index, audio) == (ordinal, relative):
                        continue
                    moved.append((audio, index, token))
                else:
                    cancel(relative, ordinal)
                pending.pop(ordinal)
            if not pending:
                del self._pending_stt[root, relative]
        for key, queued in list(self._effective_stt_pending.items()):
            root, relative, ordinal = key
            if root != batch:
                continue
            index, audio = destination(ordinal)
            item = reviews.get(str(index), {})
            if audio and str(index) not in manual and isinstance(item, dict) and queued.matches(item):
                if (index, audio) == (ordinal, relative):
                    continue
                moved.append((audio, index, queued))
            else:
                cancel(relative, ordinal, queued)
            del self._effective_stt_pending[key]
        with self._stt_queue_update(batch, remap=remap_lease):
            for audio, index, queued in moved:
                if isinstance(queued, _RawSTT):
                    self._queue_raw_stt(batch, audio, index, force=queued.force, settings=queued.settings,
                                        task_id=queued.task_id)
                else:
                    self._schedule_effective_stt(batch, audio, index, queued)
            self._flush_stt_batch(batch, force=False)

    def _ensure_batch_transcribable(self, batch):
        with self.lock:
            if self._activity == "extraction" and self._active_extraction_batch == batch.resolve():
                raise ValueError("当前批次正在提取中，请等待提取完成后再补跑语音识别")
        self._ensure_batch_editable(batch, ordinal_write=True)

    def transcribe_batch_segments(self, identifier, data):
        with self.batch_lock:
            batch = self._batch_dir(identifier)
            self._ensure_batch_transcribable(batch)
        auto = data.get("auto") is True
        force = data.get("force") is True and not auto
        if auto:
            settings = self._auto_stt_snapshot()
            if settings is None:
                return {"started": False, "queued": 0, "ordinals": [], "reason": "stt_unavailable"}
        else:
            with self.lock:
                selected_settings, required, available = self._stt_selection()
                settings = self._stt_snapshot(selected_settings)
            direct = settings["asr_engine"] in _DIRECT_STT_ENGINES
            if not direct or not available:
                check = self._check_runtime_and_components(
                    required, suggested_install_keys=required, requires_python=not direct,
                    reason="台词识别需要先安装 STT 语音识别组件")
                if check is not None:
                    return check
            if direct:
                self._stt_ffmpeg()
        speaker = data.get("speaker_label_filter") or data.get("speaker")
        speaker = speaker.strip() if isinstance(speaker, str) else ""
        # Only legacy requests without a scope use a speaker name as the unassigned sentinel.
        scope = str(data.get("scope") or ("missing_unassigned" if speaker == "__remaining__" else "missing_target"))
        if scope not in {"current", "missing_target", "all_missing", "missing_unassigned"}:
            raise ValueError("未知台词识别范围")
        remaining = scope == "missing_unassigned"
        if scope != "missing_target":
            speaker = ""
        selected = None
        if "ordinals" in data:
            values = _list(data["ordinals"], "ordinals")
            if any(type(i) is not int or i < 1 for i in values):
                raise ValueError("ordinals 必须全部为正整数")
            selected = set(values)
        current = None
        if scope == "current":
            try:
                current = int(data.get("ordinal"))
            except (TypeError, ValueError):
                raise ValueError("请选择当前句") from None
        with self._stt_queue_update(batch):
            if self.shutdown_requested.is_set():
                raise BusyError("工作室正在关闭")
            self._ensure_batch_transcribable(batch)
            manifest = self._manifest(batch)
            reviews = read_review(batch, manifest=manifest).get("reviews") or {}
            active = self._active_stt_ordinals(batch, manifest, reviews)
            queued, ordinals = [], []
            for ordinal, row in enumerate(manifest["sentences"], 1):
                if not isinstance(row, dict) or not row.get("audio_file"):
                    continue
                relative = _row_audio(row)
                if selected is not None and ordinal not in selected:
                    continue
                if current is not None and current != ordinal:
                    continue
                if remaining and (_speaker(row) or not _is_remaining_sentence(row)):
                    continue
                if speaker and _speaker(row) != speaker:
                    continue
                review = reviews.get(str(ordinal), {})
                if auto and _manual_stt_text(review):
                    if current is not None:
                        return {"started": False, "queued": 0, "ordinals": [], "reason": "manual_text"}
                    continue
                if ordinal in active:
                    if current is not None:
                        return {"started": False, "queued": 0, "ordinals": [], "reason": "stt_pending"}
                    continue
                edit_sig = _stt_edit_signature(review)
                if current is None:
                    if (force or scope == "missing_target" or remaining) and review.get("label") in _REASSIGN_LABELS:
                        continue
                    if not force:
                        if review.get("label") == "partial":
                            texts = (review.get("partial_text"),)
                        elif edit_sig or review.get("revised_text") is not None:
                            texts = (review.get("revised_text"),)
                        else:
                            texts = (row.get("text"), row.get("whisper_text"))
                        if any(str(text or "").strip() for text in texts):
                            continue
                if not _relative(batch, relative).is_file():
                    continue
                if edit_sig:
                    enqueued = self._enqueue_effective_stt(batch, relative, ordinal, edit_sig, review,
                                                           auto=auto, settings=settings)
                    if current is None and not enqueued:
                        continue
                elif current is not None and auto:
                    return {"started": False, "queued": 0, "ordinals": [], "reason": "no_edit"}
                else:
                    _mark_stt_pending(row)
                    queued.append((ordinal, row))
                ordinals.append(ordinal)
                if current is not None:
                    break
            if current is not None and not ordinals:
                raise ValueError("当前句不存在或缺少音频")
            if queued:
                _atomic_json(_manifest_output_path(batch), manifest)
                self._enqueue_stt(batch, queued, force=force or (current is not None and not auto), settings=settings)
            return {"started": True, "queued": len(ordinals), "ordinals": ordinals}

    def _resolve_segment_context(self, batch: Path, row: dict, audio_path: Path) -> dict:
        diag = row.get("diagnostics") or {}
        if not isinstance(diag, dict):
            diag = {}
        if diag.get("is_merged_clip"):
            return {"available": False}
        span = diag.get("source_span") or [row.get("start", 0.0), row.get("end", 0.0)]
        try:
            core_start, core_end = map(float, span)
            if not (math.isfinite(core_start) and math.isfinite(core_end) and core_end > core_start):
                return {"available": False}
            stem = _resolve_stem_for_row(batch, row, audio_path)
            if stem is None:
                return {"available": False}
            duration = _stem_duration(stem, stem.stat().st_mtime_ns)
        except (TypeError, ValueError, OSError, wave.Error, EOFError):
            return {"available": False}
        return {"available": True, "stem_path": str(stem), "core_start": round(core_start, 4),
                "core_end": round(core_end, 4), "stem_duration": round(duration, 4),
                "default_pad": 0.8, "max_pad": 30.0}

    def batch_detail(self, identifier):
        with self._locked_batch(identifier) as batch:
            # Read before the manifest so a concurrent regroup cannot unlock an old snapshot.
            regroup_pending = self._batch_pending_regroup(batch)
            batch_completed = not regroup_pending and self._batch_completed(batch)
            manifest = self._manifest(batch)
            annotation = read_review(batch, manifest=manifest)
            reviews = annotation.get("reviews", {})
            active = self._active_stt_ordinals(batch, manifest, reviews)
            seed_overrides = annotation.get("seed_overrides") or {}
            rows = _reviewable_segments(batch, manifest)
            segments, speakers, auto_seed_ordinals = _batch_seed_data(manifest, rows, reviews)
            languages = set()
            for (ordinal, row, path, relative), segment in zip(rows, segments):
                diagnostics = row.get("diagnostics") or {}
                if not isinstance(diagnostics, dict):
                    diagnostics = {}
                item = segment["review"]
                rank = review_rank(row)
                text = row.get("text") or row.get("whisper_text") or ""
                language = edited_language(item) or row.get("language") or row.get("language_code") or ""
                if language:
                    languages.add(language)
                if segment["view"] != "A":
                    if _is_remaining_sentence(row):
                        segment["view"] = "remaining"
                    elif diagnostics.get("cluster_tier") == "B":
                        segment["view"] = "B"
                duration, label = segment["duration"], segment["speaker_label"]
                if label and speakers:
                    speaker = speakers[label]
                    speaker["reviewable_count"] = speaker.get("reviewable_count", 0) + 1
                    speaker["reviewable_duration"] = speaker.get("reviewable_duration", 0) + duration
                segment.update({"path": str(path), "file": str(path), "filename": path.name,
                                "context": self._resolve_segment_context(batch, row, path),
                                **_resolve_segment_video(batch, manifest, row, duration),
                                "stt_pending": ordinal in active, "audio_file": str(path), "text": text,
                                "raw_text": text, "language": language,
                                "speaker_kind": row.get("speaker_kind") or diagnostics.get("speaker_kind", ""),
                                "tier": diagnostics.get("speaker_tier", ""),
                                "review_rank": rank if math.isfinite(rank) else None,
                                "information_rank": information_rank(row),
                                "high_confidence_borderline": high_confidence_borderline(row)})
                segment["suspicion_score"] = _suspicion_score(segment, diagnostics)
                if item.get("label") == "partial":
                    segment["partial_intervals"] = partial_intervals(row, item)
                    segment["partial_keep_segments"] = partial_keep_segments(row, item)
                segment["seed_auto"] = ordinal in auto_seed_ordinals
                segment["is_seed"] = seed_overrides.get(str(ordinal), segment["seed_auto"]) is True
            for speaker in speakers.values():
                if speaker.get("accepted_count") is None:
                    speaker["accepted_count"] = speaker.get("reviewable_count") or 0
                if speaker.get("total_duration") is None:
                    speaker["total_duration"] = round(speaker.get("reviewable_duration") or 0.0, 3)
            stack = self._batch_undo_stacks.get(str(batch.resolve()), ())
            return {"name": batch.name, "path": str(batch), "manifest": manifest, "reviews": reviews,
                    "review_revision": int(annotation.get("revision") or 0),
                    "structure_revision": _structure_signature(manifest),
                    "seed_revision": annotation.get("seed_revision", 0),
                    "seed_overrides": dict(seed_overrides), "batch_completed": batch_completed,
                    "regroup_pending": regroup_pending,
                    "undo_depth": len(stack), "structure_undo_ids": [entry.op_id for entry in stack],
                    "default_speaker_name": str(manifest.get("speaker") or manifest.get("target_name") or "target"),
                    "seeds_root": str((self.install_root / "seeds").resolve()),
                    "batch_has_video": any(segment["has_video_source"] for segment in segments),
                    "review_path": str(review_path(batch)), "segments": segments, "speakers": list(speakers.values()),
                    "cluster_summary": self._cluster_summary(batch), "languages": sorted(languages)}

    @staticmethod
    def _llm_settings(data=None):
        settings = load_settings()
        overrides = data or {}
        base_url = str(overrides.get("base_url") or settings["llm_base_url"]).strip()
        model = str(overrides.get("model") or settings["llm_model"]).strip()
        key = str(overrides.get("api_key") or "").strip()
        if not key and base_url and not _same_api_url(base_url, settings["llm_base_url"], normalize_chat_completions_url):
            raise ValueError("接口地址已变更，请重新填写 API Key 后再测试")
        key = key or settings["llm_api_key"].strip()
        if not base_url or not key or not model:
            raise ValueError("请先配置 LLM 接口地址、模型名称和 API Key")
        normalize_chat_completions_url(base_url)
        if len(key) >= 8 and (_contains_api_key(base_url, (key,)) or _contains_api_key(model, (key,))):
            raise ValueError("接口地址和模型名称不能包含 API Key")
        return dict(base_url=base_url, model=model, api_key=key)

    def test_llm(self, data):
        return test_llm_connection(**self._llm_settings(data))

    def correct_batch_with_llm(self, identifier, data):
        with self.batch_lock:
            batch = self._batch_dir(identifier)
            self._ensure_batch_editable(batch, ordinal_write=True)
        config = self._llm_settings()
        scope = str(data.get("scope") or "all")
        if scope not in {"all", "current", "unreviewed", "speaker"}:
            raise ValueError("未知纠偏范围")
        speaker = str(data.get("speaker") or "").strip()
        if scope == "speaker" and not speaker:
            raise ValueError("请选择待纠偏的说话人")
        current = None
        if scope == "current":
            try:
                current = int(data.get("ordinal"))
            except (TypeError, ValueError):
                raise ValueError("请选择当前句") from None
        subtitle = None
        if data.get("subtitle_path"):
            subtitle = _path(data["subtitle_path"]).resolve(strict=True)
            if not subtitle.is_file() or subtitle.suffix.lower() not in SUBTITLE_SUFFIXES:
                raise ValueError("字幕仅支持 ASS、SSA、SRT、VTT")

        def source_text(row, review):
            if review.get("label") == "partial":
                return str(review.get("partial_text") or "")
            if review.get("revised_text") is not None:
                return str(review["revised_text"])
            if _stt_edit_signature(review):
                return ""  # A correction of the old whole sentence is not a transcript of the new cut.
            return str(row.get("text") or row.get("whisper_text") or "")

        def part_count(value):
            parts = value.replace("；；", ";;").split(";;")
            return len(parts) if len(parts) > 1 else len(value.splitlines())

        def selected(ordinal, row, review):
            if scope == "current":
                return ordinal == current
            if scope == "speaker":
                return _speaker(row) == speaker
            if scope == "unreviewed":
                return not review.get("label")
            return True

        def run(report):
            with self.batch_lock, batch_file_lock(batch):
                self._ensure_batch_editable(batch, ordinal_write=True)
                manifest = self._manifest(batch)
                annotation = read_review(batch, manifest=manifest)
                reviews = annotation.get("reviews", {})
                rows = _reviewable_segments(batch, manifest)

            def timeline(row):
                diag = row.get("diagnostics")
                if row.get("is_merged_clip") or (isinstance(diag, dict) and diag.get("is_merged_clip")):
                    return None
                media = _edit_source_media(row, manifest)
                # Older manifests may identify an episode without storing its original path.
                if media:
                    return Path(media)
                return row.get("target_index"), row.get("target") or row.get("episode")

            # Calibration needs speech outside the correction scope, including unreviewed rows.
            spans = defaultdict(list)
            for row in manifest["sentences"]:
                if not isinstance(row, dict):
                    continue
                media = timeline(row)
                a, b = _finite_number(row.get("start")), _finite_number(row.get("end"))
                if media is not None and a is not None and b is not None and b > a:
                    spans[media].append(TimeSpan(a, b))

            def load_index(media):
                path = subtitle
                if path is None and isinstance(media, Path) and media.is_file():
                    path = discover_subtitle_for_target(media)
                if not path:
                    return None
                try:
                    guide = SubtitleGuide.load(path)
                    guide.calibrate(spans[media])
                    status = guide.report.get("status")
                    if subtitle is not None and status == "timeline_mismatch":
                        report(0, "指定字幕与源媒体时间轴不匹配，已保留片段原有的字幕上下文")
                        return None
                    return SubtitleContextIndex(
                        guide, allow_uncalibrated=subtitle is not None and status == "insufficient_anchors")
                except (OSError, ValueError):
                    if subtitle is not None:
                        raise
                    report(0, "同目录字幕无法读取，继续仅按原文纠偏")
                    return None

            guides = {}
            originals = {}
            items = []
            skipped_untranscribed = 0
            for ordinal, row, _clip, relative in rows:
                review = reviews.get(str(ordinal), {})
                if not selected(ordinal, row, review):
                    continue
                start = float(row.get("start") or 0)
                end = float(row.get("end") or 0)
                text = source_text(row, review)
                if _stt_edit_signature(review) and not text.strip():
                    skipped_untranscribed += 1
                    continue
                diagnostics = row.get("diagnostics")
                context = diagnostics.get("subtitle_context") if isinstance(diagnostics, dict) else None
                if not isinstance(context, dict):
                    context = None
                media = timeline(row)
                if media is not None and text and (subtitle is not None or not context):
                    if media not in guides:
                        guides[media] = load_index(media)
                    if guides[media] is not None:
                        context = guides[media].context(start, end)
                originals[ordinal] = (relative, start, end, text, review.get("revised_text"), _stt_edit_signature(review))
                items.append(dict(id=ordinal, text=text, start=start, end=end,
                                  language=edited_language(review) or row.get("language") or row.get("language_code") or "auto",
                                  subtitle_context=context))
            if not items and not skipped_untranscribed and scope == "current":
                raise ValueError("当前句不存在或缺少音频")
            if not items:
                return {"batch": batch.name, "total_count": skipped_untranscribed, "updated_count": 0,
                        "unchanged_count": 0, "skipped_count": skipped_untranscribed, "failed_batches": 0,
                        "errors": [], "subtitle_used": 0, "reviews": reviews, "review_revision": annotation.get("revision", 0)}
            result = correct_transcripts_with_llm(items, progress=report, **config)
            with self.batch_lock, batch_file_lock(batch):
                self._ensure_batch_editable(batch, ordinal_write=True)
                latest = self._manifest(batch)
                annotation = read_review(batch, preserve_fields=True, manifest=latest)
                reviews = annotation.setdefault("reviews", {})
                live = {ordinal: (row, clip, relative) for ordinal, row, clip, relative in _reviewable_segments(batch, latest)}
                active = self._active_stt_ordinals(batch, latest, reviews)
                for ordinal, correction in result["corrections"].items():
                    if not correction["changed"]:
                        continue
                    key = str(ordinal)
                    review = reviews.get(key, {})
                    if ordinal in live:
                        row, clip, relative = live[ordinal]
                        identity = (relative, float(row.get("start") or 0), float(row.get("end") or 0),
                                    source_text(row, review), review.get("revised_text"), _stt_edit_signature(review))
                        partial = review.get("label") == "partial"
                        after = correction["after"]
                        if (identity == originals[ordinal] and selected(ordinal, row, review)
                                and ordinal not in active
                                and (not partial or part_count(after) == part_count(review["partial_text"]))):
                            updated = {**review, "ordinal": ordinal, "filename": clip.name, "audio_rel": relative}
                            updated.pop("stt_edit_sig", None)
                            if partial:
                                updated["partial_text"] = after
                                updated.pop("partial_stt_auto", None)
                                updated.pop("partial_texts", None)
                            else:
                                updated["revised_text"] = after
                                updated.pop("boundary_stt_auto", None)
                            reviews[key] = updated
                            continue
                    result["updated_count"] -= 1
                    result["skipped_count"] += 1
                if result["updated_count"]:
                    annotation.update(version="2.0", batch_id=batch.name, updated_at=time.time())
                    annotation.setdefault("reviewer", "desktop_user")
                    write_review(batch, annotation, preserve_fields=True, expected_revision=annotation.get("revision", 0))
                    self._remap_stt(batch, latest["sentences"], None, annotation)
                    sync_reviews(self.install_root / "logs", batch, latest, reviews)
            return {"batch": batch.name, "total_count": len(items) + skipped_untranscribed,
                    "updated_count": result["updated_count"], "unchanged_count": result["unchanged_count"],
                    "skipped_count": result["skipped_count"] + skipped_untranscribed,
                    "failed_batches": result["failed_batches"], "errors": result["errors"],
                    "subtitle_used": sum(entry["used_subtitle"] for entry in result["corrections"].values()),
                    "reviews": reviews, "review_revision": annotation.get("revision", 0)}

        return self._background_task("llm_correction", "llm_correction_progress", run,
                                     batch=batch.name, batch_path=str(batch))

    def save_review(self, identifier, data):
        with self._locked_batch(identifier) as batch:
            self._ensure_batch_editable(batch, ordinal_write=True)
            manifest = self._manifest(batch)
            existing_annotation = read_review(batch)
            current_revision = existing_annotation.get("revision", 0)
            if "base_revision" in data:
                base_revision = data["base_revision"]
                if type(base_revision) is not int:
                    raise ValueError("base_revision 必须为整数")
                if base_revision != current_revision:
                    raise ReviewConflictError(current_revision)
            raw = _object(data.get("reviews"), "reviews")
            reviews = _desktop_annotation({"reviews": raw})["reviews"]
            reviewable_rows = _reviewable_segments(batch, manifest) if manifest is not None else []
            if raw:
                rows = {str(i): (i, row, clip) for i, row, clip, _ in reviewable_rows}
                for key, item in raw.items():
                    if (isinstance(item, dict) and "audio_rel" in item
                            and (key not in rows or not _same_audio_rel(item["audio_rel"], _row_audio(rows[key][1])))):
                        raise ReviewConflictError(current_revision, "片段路径已变化，请刷新后再试")
                    if key not in rows:
                        raise ValueError("标注中含有无法对应到片段的序号")
                    # Keep invalid entries visible to validation even if cleaning omitted them.
                    validate_review_item(*rows[key], reviews.get(key, item))
                    reviews[key]["audio_rel"] = _row_audio(rows[key][1])
                validate_review_audio(manifest, reviews)
            if manifest is not None:
                validate_annotation_audio(manifest, existing_annotation)
            existing_reviews = existing_annotation.get("reviews") or {}
            manual_raw = data.get("manual_text_ordinals")
            _preserve_auto_stt(reviews, existing_reviews, manual_raw)
            manual = {str(i) for i in manual_raw} if isinstance(manual_raw, (list, set)) else set()
            payload = {**existing_annotation, "version": "2.0", "batch_id": batch.name, "reviewer": "desktop_user",
                       "updated_at": time.time(), "reviews": reviews}
            _, _, auto_seed_ordinals = _batch_seed_data(manifest, reviewable_rows, reviews)
            cleared = False
            # The pending request may belong to another desktop process.
            for ordinal, row in enumerate(manifest["sentences"], 1):
                if not isinstance(row, dict) or not row.get("stt_pending"):
                    continue
                key = str(ordinal)
                item = reviews.get(key, {})
                if (key in manual or _stt_edit_signature(item)
                        or item.get("revised_text") != existing_reviews.get(key, {}).get("revised_text")):
                    _clear_stt_pending(row)
                    cleared = True
            if cleared:
                saved = self._save_segment_edit(batch, _snapshot_batch_metadata(batch), manifest, payload,
                                                preserve_fields=True, manual=manual)
            else:
                saved = write_review(batch, payload, preserve_fields=True, expected_revision=current_revision)
                if manifest is not None:
                    self._remap_stt(batch, manifest["sentences"], None, payload, manual)
                sync_reviews(self.install_root / 'logs', batch, manifest, reviews)
            return {"ok": True, "review_revision": payload["revision"], "path": str(saved), "count": len(reviews),
                    "auto_seed_ordinals": sorted(auto_seed_ordinals)}

    def save_seeds(self, identifier, data):
        updates = _object(data.get("seed_overrides"), "seed_overrides")
        audio_file = data.get("audio_file")
        if audio_file is not None and not isinstance(audio_file, str):
            raise ValueError("audio_file 必须为字符串")
        with self._locked_batch(identifier) as batch:
            self._ensure_batch_editable(batch, ordinal_write=True)
            manifest = self._manifest(batch)
            rows = _reviewable_segments(batch, manifest) if manifest is not None else []
            valid = {i: relative for i, _, _, relative in rows}
            expected = PureWindowsPath(batch, audio_file) if audio_file else None
            annotation = read_review(batch, manifest=manifest)
            overrides = {} if data.get("replace") is True else dict(annotation.get("seed_overrides") or {})
            for key, value in updates.items():
                try:
                    ordinal = int(str(key))
                except ValueError:
                    raise ValueError(f"选种序号无效：{key}") from None
                if expected and (ordinal not in valid or PureWindowsPath(batch, valid[ordinal]) != expected):
                    raise ValueError("片段列表已变化，请刷新后再设置种子")
                if ordinal not in valid:
                    raise ValueError(f"选种序号无效：{key}")
                key = str(ordinal)
                if value is None:
                    overrides.pop(key, None)
                elif type(value) is bool:
                    overrides[key] = value
                else:
                    raise ValueError("选种状态须为布尔值或 null")
            annotation["seed_overrides"] = overrides
            _, _, auto_seed_ordinals = _batch_seed_data(manifest, rows, annotation.get("reviews", {}))
            write_review(batch, annotation, manifest=manifest, bump_review_revision=False)
            return {"ok": True, "seed_overrides": overrides, "seed_revision": annotation["seed_revision"],
                    "auto_seed_ordinals": sorted(auto_seed_ordinals)}

    def _edit_metadata(self, batch, data, ordinals=None, *, preserve_fields=False):
        if self.shutdown_requested.is_set():
            raise BusyError("工作室正在关闭")
        self._ensure_batch_editable(batch, structural=True)
        manifest = self._read_manifest(batch)
        annotation = read_review(batch, preserve_fields=preserve_fields)
        if ordinals is None:
            source = data.get("old_label") or data.get("source_label")
            ordinals = [i for i, row in enumerate(manifest["sentences"], 1)
                        if isinstance(row, dict) and _speaker(row) == source]
        _check_edit_targets(manifest, annotation, data, ordinals)
        validate_annotation_audio(manifest, annotation)
        if batch in self._stt_writes:
            manifest = self._manifest(batch)
        return manifest, annotation

    def _edit_sources(self, batch, data, ordinals):
        manifest, annotation = self._edit_metadata(batch, data, ordinals)
        rows = {i: (row, clip, rel) for i, row, clip, rel in _reviewable_segments(batch, manifest)}
        sources = []
        for ordinal in sorted(set(ordinals)):
            if ordinal not in rows:
                raise ValueError(f"第 {ordinal} 段没有可编辑的音频")
            row, clip, relative = rows[ordinal]
            _relative(batch, relative)
            context = self._resolve_segment_context(batch, row, clip)
            diagnostics = row.get("diagnostics") or {}
            span = diagnostics.get("source_span") if isinstance(diagnostics, dict) else None
            start, end = span or (row.get("start", 0.), row.get("end"))
            start, end = _edit_seconds(start), _edit_seconds(end)
            if start < 0 or end <= start:
                raise ValueError(f"第 {ordinal} 段的原始时间范围无效")
            sources.append(_EditSource(ordinal, row, clip, context, start, end))
        return manifest, annotation, sources

    def _commit_edit(self, batch, manifest, annotation, sources, new_rows, *, meta_snap, insert_ordinal=None,
                     edited_reviews=()):
        first = sources[0].ordinal if insert_ordinal is None else insert_ordinal
        selected = {src.ordinal for src in sources}
        sentences, mapping = [], {}
        for i, row in enumerate(manifest["sentences"], 1):
            if i == first:
                sentences.extend(new_rows)
            if i not in selected:
                sentences.append(row)
                mapping[i] = len(sentences)
        if first == len(manifest["sentences"]) + 1:
            sentences.extend(new_rows)

        reviews = annotation.get("reviews", {})
        remapped = {}
        for key, item in reviews.items():
            ordinal = int(key)
            if ordinal in selected:
                continue
            if ordinal not in mapping:
                raise ValueError(f"标注中含有无法对应到片段的序号：{key}")
            current = mapping[ordinal]
            remapped[str(current)] = {**item, "ordinal": current}
        for index, review in enumerate(edited_reviews):
            if review:
                ordinal = first + index
                remapped[str(ordinal)] = {**review, "ordinal": ordinal, "audio_rel": _row_audio(new_rows[index]),
                                          "filename": Path(new_rows[index]["audio_file"]).name}

        updated = {**manifest, "sentences": sentences}
        accepted = [row for row in sentences if isinstance(row, dict) and row.get("accepted")]
        if "accepted_count" in updated or insert_ordinal is not None:
            updated["accepted_count"] = len(accepted)
        if "rejected_count" in updated or insert_ordinal is not None:
            updated["rejected_count"] = len(sentences) - len(accepted)
        updated["remaining_count"] = sum(
            1 for row in sentences if isinstance(row, dict) and not row.get("accepted") and _is_remaining_sentence(row)
        )
        if manifest.get("speakers"):
            affected = {_speaker(src.row) for src in sources} | {_speaker(row) for row in new_rows}
            speakers = copy.deepcopy(manifest["speakers"])
            for speaker in speakers:
                if not isinstance(speaker, dict) or _speaker(speaker) not in affected:
                    continue
                members = [r for r in accepted if _speaker(r) == _speaker(speaker)]
                _update_speaker_totals(speaker, members)
            updated["speakers"] = speakers

        updated_annotation = dict(annotation)
        if "seed_overrides" in annotation:
            overrides = annotation.get("seed_overrides") or {}
            updated_annotation["seed_overrides"] = {str(new): overrides[str(old)] for old, new in mapping.items()
                                                   if str(old) in overrides}
            if sources and len(new_rows) == 1:
                value = overrides.get(str(first))
                if isinstance(value, bool) and all(overrides.get(str(src.ordinal)) is value for src in sources[1:]):
                    updated_annotation["seed_overrides"][str(first)] = value
            elif len(sources) == 1 and len(new_rows) > 1 and overrides.get(str(sources[0].ordinal)) is False:
                for offset in range(len(new_rows)):
                    updated_annotation["seed_overrides"][str(first + offset)] = False
        updated_annotation["reviews"] = remapped
        self._save_segment_edit(batch, meta_snap, updated, updated_annotation, mapping=mapping)
        return updated

    def _save_segment_edit(self, batch, meta_snap, updated, annotation, *, preserve_fields=False, mapping=None, manual=()):
        # Rollback restores bytes, including the original revision and legacy lookup.
        with batch_file_lock(batch), ExitStack() as rollback:
            manifest_path, previous = meta_snap[0]
            _atomic_json(manifest_path, updated)
            rollback.callback(_restore_changed_metadata, manifest_path, previous)
            annotation.update(version="2.0", batch_id=batch.name, updated_at=time.time())
            saved = write_review(batch, annotation, preserve_fields=preserve_fields, manifest=updated,
                                 expected_revision=annotation.get("revision", 0))
            # A failed version check has not written the annotation and must not roll it back.
            rollback.callback(_restore_changed_metadata, saved, dict(meta_snap)[saved])
            self._invalidate_batch_cache(batch)
            rollback.pop_all()
        self._remap_stt(batch, updated["sentences"], mapping, annotation, manual)
        return saved

    def _invalidate_batch_cache(self, batch):
        sync_reviews(self.install_root / 'logs', batch)
        self._batch_cache.pop(batch.name, None)
        if self._batch_changes is not None:
            self._batch_changes.close()
            self._batch_changes = None

    def _record_batch_edit(self, batch, manifest, entry: _BatchUndoEntry):
        stack = self._batch_undo_stacks.setdefault(str(batch.resolve()), deque(maxlen=30))
        self._last_edit_id = max(time.time_ns(), self._last_edit_id + 1)
        entry.op_id = str(self._last_edit_id)
        entry.post_structure_revision = _structure_signature(manifest)
        stack.append(entry)

    def _edit_result(self, identifier, **fields):
        detail = self.batch_detail(identifier)
        return {"detail": detail, "structure_undo_ids": detail["structure_undo_ids"], **fields}

    def _undo_metadata(self, batch, entry, current, latest):
        (output, raw), (_, legacy), (annotation_path, flat) = entry.metadata_snapshots
        # For a WAV-only batch the original files are now back in place.
        manifest = json.loads(raw) if raw is not None else corpus_worker.wav_batch_manifest(batch)
        original = json.loads(flat or legacy or b"{}")
        if raw is None:
            validate_annotation_audio(manifest, original)
        annotation = dict(original)
        for field in ("reviews", "seed_overrides"):
            annotation[field] = dict(original.get(field) or {})

        # Speaker edits preserve ordinals, including copies of a shared source WAV.
        # Other structural edits preserve the order of surviving WAV occurrences.
        speaker_edit = entry.audio_after is not None
        if speaker_edit and len(manifest["sentences"]) != len(current["sentences"]):
            raise ValueError("片段列表已变化，无法安全撤销人物操作")
        live = defaultdict(deque)
        for i, row in enumerate(current["sentences"], 1):
            relative = _row_audio(row)
            if speaker_edit:
                original_audio = _row_audio(manifest["sentences"][i - 1])
                if entry.audio_after.get(i, original_audio) != relative:
                    raise ValueError(f"第 {i} 段音频已变化，无法安全撤销人物操作")
                relative = original_audio
            if relative:
                live[relative].append((str(i), row))

        changed = False
        mapping = {}
        for i, row in enumerate(manifest["sentences"], 1):
            relative = _row_audio(row)
            if not isinstance(row, dict):
                continue
            active = False
            if (speaker_edit or i not in entry.affected_ordinals) and live.get(relative):
                key, surviving = live[relative].popleft()
                current_audio = _row_audio(surviving)
                reassigned = entry.action == "reassign" and i in entry.affected_ordinals
                if speaker_edit and (reassigned or current_audio != relative or _speaker(row) != _speaker(surviving)):
                    surviving = _undo_speaker_row(row, surviving, reassign=reassigned)
                if _speaker(row) == _speaker(surviving):
                    mapping[int(key)] = i
                    active = bool(surviving.get("stt_pending"))
                    if surviving != row:
                        if row.get("stt_pending") and not surviving.get("stt_pending"):
                            surviving["stt_pending"] = False
                        changed = True
                        row = manifest["sentences"][i - 1] = surviving
                    for field in ("reviews", "seed_overrides"):
                        values = latest.get(field) or {}
                        if key not in values:
                            annotation[field].pop(str(i), None)
                        elif field == "reviews":
                            review = _undo_review(annotation[field].get(str(i), {}), values[key], i, relative,
                                                  current_audio, reassign=reassigned)
                            if review is None:
                                annotation[field].pop(str(i), None)
                            else:
                                annotation[field][str(i)] = review
                        else:
                            annotation[field][str(i)] = values[key]
            if row.get("stt_pending") and not active:
                _clear_stt_pending(row)
                changed = True

        if changed:
            raw = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
        annotation.update(version="2.0", batch_id=batch.name, updated_at=time.time())
        return (output, raw), (annotation_path, annotation), manifest, mapping

    def undo_batch_edit(self, identifier, op_id=_UNSET_OP_ID):
        with self._locked_batch(identifier) as batch:
            self._ensure_batch_editable(batch, structural=True)
            stack = self._batch_undo_stacks.get(str(batch.resolve()))
            if op_id is not _UNSET_OP_ID and (not stack or op_id != stack[-1].op_id):
                raise ReviewConflictError(read_review(batch).get("revision", 0), "撤销记录已变化，请刷新后再试")
            if not stack:
                raise ValueError("当前没有可撤销的片段修改")
            entry = stack[-1]
            current = self._manifest(batch)
            latest = read_review(batch, preserve_fields=True)
            if entry.post_structure_revision and _structure_signature(current) != entry.post_structure_revision:
                raise ReviewConflictError(latest.get("revision", 0), "批次片段结构已被其他窗口修改，无法安全撤销，请刷新后再试")
            validate_annotation_audio(current, latest)
            self._active_stt_ordinals(batch, current, latest.get("reviews") or {})
            previous = dict(_snapshot_batch_metadata(batch))
            stage = Path(tempfile.mkdtemp(prefix="_undo_stage_", dir=batch))
            with ExitStack() as rollback:
                # Never recursively delete the recovery copies on a failed rollback.
                created_dirs = {stage}
                rollback.callback(_prune_transfer_dirs, created_dirs)
                staged_files = []
                for index, created in enumerate(reversed(entry.created_files)):
                    if created.exists():
                        staged = stage / str(index)
                        os.replace(created, staged)
                        staged_files.append(staged)
                        rollback.callback(os.replace, staged, created)
                for before, after in reversed(entry.moved_paths):
                    if not after.exists():
                        raise ValueError(f"无法撤销，缺少待恢复的文件：{after.name}")
                    for parent in before.parents:
                        if parent == batch or parent.exists():
                            break
                        created_dirs.add(parent)
                    before.parent.mkdir(parents=True, exist_ok=True)
                    move = _rename_speaker_directory if entry.action == "speaker_rename" else os.replace
                    if entry.action != "speaker_rename" and os.path.lexists(before):
                        raise ValueError(f"无法撤销，原位置已有同名文件：{before.name}")
                    move(after, before)
                    rollback.callback(move, before, after)
                (output, raw), (annotation_path, annotation), manifest, mapping = self._undo_metadata(
                    batch, entry, current, latest)
                if previous[output] != raw:
                    _restore_metadata_file(output, raw)
                    rollback.callback(_restore_metadata_file, output, previous[output])
                # Undo restores the old content, but must not revive its revision.
                write_review(batch, annotation, preserve_fields=True, manifest=manifest,
                             expected_revision=latest.get("revision", 0))
                rollback.callback(_restore_metadata_file, annotation_path, previous[annotation_path])
                recovery = _discard_undo_stage(stage, staged_files, rollback)
                rollback.pop_all()

            self._remap_stt(batch, manifest["sentences"], mapping, annotation)
            stack.pop()
            if recovery is not None:
                _remove_committed_backup(recovery)

            directories = {after.parent for _, after in entry.moved_paths}
            directories.update(created.parent for created in entry.created_files)
            if entry.transfer_dirs is not None:
                # Keep pre-existing speaker/episode directories, even when originally empty.
                _prune_transfer_dirs(entry.transfer_dirs)
                directories = {path for path in directories if path.is_relative_to(batch / "_edit_trash")}
            for directory in directories:
                while batch in directory.parents:
                    try:
                        directory.rmdir()
                    except OSError:
                        break
                    directory = directory.parent

            self._invalidate_batch_cache(batch)
            return self._edit_result(identifier, undone_action=entry.action, undo_depth=len(stack))

    def _replace_segments(self, batch, manifest, annotation, sources, edits, *, action, concat=False,
                          exclusions=(), has_gap=False, has_overlap=False):
        first = sources[0]
        source_reviews = [annotation.get("reviews", {}).get(str(src.ordinal), {}) for src in sources]
        labels = {review.get("label") or "" for review in source_reviews}
        label = next(iter(labels)) if len(labels) == 1 else None
        notes = source_reviews[0].get("notes")
        if not all(item.get("notes") == notes for item in source_reviews):
            notes = None
        splitting = action == "split"
        if splitting and label != "wrong" and (label == "partial" or _edit_intervals(source_reviews[0])):
            label = "partial"
            try:
                exclusions = partial_intervals(first.row, source_reviews[0])
            except ValueError:
                # Neither child can be trusted when the old red region is unmappable.
                exclusions = ()
        created, new_rows, edited_reviews = [], [], []
        meta_snap = _snapshot_batch_metadata(batch)
        try:
            for suffix, start, end, intervals in edits:
                path = _edit_destination(first.clip, suffix)
                spans = [] if exclusions and not splitting else None
                duration = self._write_edit_audio(path, intervals, minimum=0.15 if len(sources) == 1 else 0.,
                                                  piece_spans=spans)
                created.append(path)
                # Check the requested bounds before PCM frame rounding changes the end.
                inside_source = start >= first.start - 1e-6 and end <= first.end + 1e-6
                if concat or splitting:
                    end = round(start + duration, 6)
                row = _edited_row(first.row, path.relative_to(batch).as_posix(), start, end, concat=concat)
                row.pop("revised_text", None)
                if not concat:
                    _keep_edit_source_info(row, manifest)
                residual = []
                if splitting:
                    bounds = (start - first.start, end - first.start)
                    residual = _project_exclusions(exclusions, [bounds], duration, minimum=0.000001)
                elif exclusions:
                    # Use decoded frame counts, including inter-piece silence and any short final reads.
                    projected = []
                    for index, a, b in exclusions:
                        offset, stop = spans[index]
                        projected.append((offset + a, min(stop, offset + b)))
                    residual = _project_exclusions(sorted(projected), [(0., duration)], duration)
                next_review = {}
                if residual:
                    if splitting and not _partial_keeps_orig(0., row["duration"], residual):
                        next_review["label"] = "wrong"
                    else:
                        next_review.update(label="partial", partial_intervals=residual)
                    _clear_stt_pending(row)
                elif (splitting and labels == {"partial"} and exclusions and inside_source
                      and _partial_keeps_orig(0., row["duration"], residual)):
                    next_review["label"] = "correct"
                elif label in LABELS - {"partial"} and not (label == "correct" and has_gap):
                    next_review["label"] = label
                if ((concat or (not splitting and not has_gap and not has_overlap and not exclusions))
                        and labels <= {"", "correct"} and len({_speaker(src.row) for src in sources}) == 1
                        and not any(r.get("boundary_adjust") or _edit_intervals(r) for r in source_reviews)):
                    parts = []
                    manual = False
                    pairs = zip(sources, source_reviews)
                    if not concat:
                        pairs = sorted(pairs, key=lambda pair: (pair[0].start, pair[0].end))
                    for src, review in pairs:
                        if review.get("revised_text") is not None:
                            text = review["revised_text"]
                            if not review.get("boundary_stt_auto"):
                                manual = True
                        else:
                            text = src.row.get("text") or src.row.get("whisper_text") or ""
                        parts.append(str(text).strip())
                    if all(parts):
                        next_review["revised_text"] = " ".join(parts)
                        if not manual:
                            next_review.update(boundary_stt_auto=True, stt_edit_sig="")
                            row["text"] = next_review["revised_text"]
                        _clear_stt_pending(row)
                if notes:
                    next_review["notes"] = notes
                # Preserve automatic trust only for a gap-free merge of accepted, unlabelled rows.
                row["accepted"] = next_review.get("label") == "correct" or (
                    not splitting and not has_gap and labels == {""} and all(src.row.get("accepted") for src in sources)
                )
                if row["accepted"]:
                    row["diagnostics"].pop("review_only", None)
                else:
                    row["diagnostics"]["review_only"] = True
                new_rows.append(row)
                edited_reviews.append(next_review)
            updated = self._commit_edit(batch, manifest, annotation, sources, new_rows, meta_snap=meta_snap,
                                        edited_reviews=edited_reviews)
        except Exception:
            for path in created:
                path.unlink(missing_ok=True)
            raise
        trashed = _trash_edit_sources(batch, sources, updated["sentences"])
        self._record_batch_edit(batch, updated, _BatchUndoEntry(
            action, meta_snap, created, trashed, affected_ordinals=frozenset(s.ordinal for s in sources)))
        raw, queued = [], 0
        settings = self._auto_stt_snapshot() if any(r.get("label") == "partial" for r in edited_reviews) else None
        for ordinal, (row, review) in enumerate(zip(new_rows, edited_reviews), first.ordinal):
            if row.get("stt_pending"):
                raw.append((ordinal, row))
            elif (settings and review.get("label") == "partial"
                  and _partial_keeps_orig(0., row["duration"], review["partial_intervals"])):
                queued += self._enqueue_effective_stt(batch, row["audio_file"], ordinal,
                                                      _stt_edit_signature(review), review, auto=True, settings=settings)
        self._enqueue_stt(batch, raw, settings=settings)
        return queued + sum(1 for _, row in raw if row.get("stt_pending"))

    def split_segment(self, identifier, data):
        ordinal = data.get("ordinal")
        if type(ordinal) is not int or ordinal < 1:
            raise ValueError("ordinal 必须为正整数")
        split = _edit_seconds(data.get("split_time"))
        left = _edit_seconds(data.get("start_adjust", 0.))
        right = _edit_seconds(data.get("end_adjust", 0.))
        with self._locked_batch(identifier) as batch:
            manifest, annotation, sources = self._edit_sources(batch, data, [ordinal])
            src = sources[0]
            path, start, end, origin = src.audio_interval(left, right)
            cut = origin + split
            if cut - start < 0.15 - 1e-9 or end - cut < 0.15 - 1e-9:
                raise ValueError("切分点两侧均须保留至少 0.15 秒")
            split_at = src.start + split
            edits = [("p1", src.start + (start - origin), split_at, [(path, start, cut)]),
                     ("p2", split_at, src.start + (end - origin), [(path, cut, end)])]
            queued = self._replace_segments(batch, manifest, annotation, sources, edits, action="split")
            return self._edit_result(identifier, created_ordinals=[ordinal, ordinal + 1], stt_queued=queued)

    def merge_segments(self, identifier, data):
        raw = _list(data.get("ordinals"), "ordinals")
        if any(type(i) is not int or i < 1 for i in raw):
            raise ValueError("ordinals 必须全部为正整数")
        ordinals = sorted(set(raw))
        if not 2 <= len(ordinals) <= 30:
            raise ValueError("请选择 2 至 30 段音频合并")
        mode = data["mode"] if "mode" in data else self.get_settings()["merge_audio_mode"]
        if mode not in ("timeline", "concat"):
            raise ValueError("合并模式无效")
        with self._locked_batch(identifier) as batch:
            manifest, annotation, sources = self._edit_sources(batch, data, raw)
            unassigned = {"", "_minor_speakers", "_excluded", "其他人物"}
            speakers = {"" if (src.row.get("speaker_kind") in {"minor", "remaining"}
                               or (src.row.get("diagnostics") or {}).get("speaker_kind") in {"minor", "remaining"})
                        else _speaker(src.row) for src in sources}
            named = speakers - unassigned
            if named and named != speakers:
                raise ValueError("不能将具名人物片段与未归属散句直接合并，请先改归人物")
            if len(named) > 1:
                raise ValueError("不能跨不同人物合并片段")
            reviews = annotation.get("reviews", {})
            intervals, timeline, exclusions = [], [], []
            for index, src in enumerate(sources):
                review = reviews.get(str(src.ordinal), {})
                adjustment = review.get("boundary_adjust") or {}
                left = _edit_seconds(adjustment.get("left_delta", 0.))
                right = _edit_seconds(adjustment.get("right_delta", 0.))
                path, start, end, origin = src.audio_interval(left, right)
                if end <= start:
                    raise ValueError(f"第 {src.ordinal} 段调整后的音频区间为空")
                intervals.append((path, start, end))
                if review.get("label") == "partial":
                    for a, b in partial_intervals(src.row, review):
                        lo, hi = max(start, origin + a), min(end, origin + b)
                        if hi > lo:
                            exclusions.append((index, lo - start, hi - start))
                if src.context["available"]:
                    timeline.append((Path(src.context["stem_path"]), src.start + (start - origin),
                                     src.start + (end - origin)))

            # A partial review exports its complement even when accepted is false.
            # Keep rejected neighbours out of that complement.
            if exclusions:
                for index, src in enumerate(sources):
                    label = reviews.get(str(src.ordinal), {}).get("label")
                    if label in _REASSIGN_LABELS or (not label and not src.row.get("accepted")):
                        _, a, b = intervals[index]
                        exclusions.append((index, 0., b - a))
            reason = ""
            if mode == "timeline":
                if len(timeline) != len(sources) or len({path for path, _, _ in timeline}) != 1:
                    reason = "所选片段跨集或缺少整集母带，已自动直接拼接"
                else:
                    start = max(0., min(a for _, a, _ in timeline))
                    end = min(sources[0].context["stem_duration"], max(b for _, _, b in timeline))
                    if end - start > 120.0:
                        reason = "时间轴跨度超过 120 秒，已自动直接拼接"
                    elif end - start < 0.15 - 1e-9:
                        reason = "时间轴跨度不足 0.15 秒，已自动直接拼接"
                    else:
                        intervals = [(timeline[0][0], start, end)]
            concat = mode == "concat" or bool(reason)
            has_gap = has_overlap = False
            if concat:
                start = end = 0.
            else:
                # Timeline mode renders one continuous stem interval, including gaps and overlaps.
                exclusions = [(0, timeline[i][1] - start + a, timeline[i][1] - start + b)
                              for i, a, b in exclusions]
                cursor = start
                for _, a, b in sorted(timeline, key=lambda span: span[1]):
                    if a > cursor + 1e-6:
                        has_gap = True
                        if exclusions:
                            exclusions.append((0, cursor - start, a - start))
                    elif a < cursor - 1e-6:
                        has_overlap = True
                    cursor = max(cursor, b)
            edits = [(f"m{len(sources)}", start, end, intervals)]
            queued = self._replace_segments(batch, manifest, annotation, sources, edits, action="merge",
                                            concat=concat, exclusions=exclusions, has_gap=has_gap,
                                            has_overlap=has_overlap)
            return self._edit_result(identifier, merged_ordinal=ordinals[0], actual_mode="concat" if concat else "timeline",
                                     fallback_reason=reason, stt_queued=queued)

    def reassign_segments(self, identifier, data):
        raw = _list(data.get("ordinals", [data.get("ordinal")]), "ordinals")
        if any(type(i) is not int or i < 1 for i in raw):
            raise ValueError("ordinals 必须全部为正整数")
        selected = set(raw)
        ordinals = sorted(selected)
        if not 1 <= len(ordinals) <= 200:
            raise ValueError("请选择 1 至 200 段音频归入角色")
        with self._locked_batch(identifier) as batch:
            manifest, annotation = self._edit_metadata(batch, data, raw)
            label = _edit_target_speaker(manifest, data.get("target_speaker"))
            valid = {i for i, _, _, _ in _reviewable_segments(batch, manifest)}
            if not selected <= valid:
                raise ValueError("所选片段中含有无法审听的序号")
            entries = {_speaker(s): s for s in manifest["speakers"] if isinstance(s, dict)}
            if label not in entries:
                entries[label] = {"speaker_label": label}
                manifest["speakers"].append(entries[label])
            target_rel = entries[label].get("rel_dir")
            dst = _relative(batch, target_rel) if target_rel else None
            sentences = manifest["sentences"]
            source_dirs = {}
            remaining_ordinals = set()
            for i in ordinals:
                row = sentences[i - 1]
                old_label = _speaker(row)
                if not old_label and _is_remaining_sentence(row):
                    remaining_ordinals.add(i)
                elif old_label != label and old_label not in source_dirs:
                    rel = entries.get(old_label, {}).get("rel_dir")
                    source_dirs[old_label] = _relative(batch, rel) if rel else None

            # A single clip or sidecar can also belong to an unselected sentence.
            transfers, still_used = {}, set()
            remaining_dst = dst if remaining_ordinals and dst and dst.is_dir() else None
            for i, row in enumerate(sentences, 1):
                if not isinstance(row, dict):
                    continue
                src = source_dirs.get(_speaker(row)) if i in selected else None
                can_move = src and dst and src != dst and src not in dst.parents and dst not in src.parents
                from_remaining = i in remaining_ordinals and remaining_dst is not None
                for key in _FILE_FIELDS:
                    if not row.get(key):
                        continue
                    old = (_relative(batch, row[key]) if can_move or from_remaining
                           else batch / str(row[key]).replace("\\", "/"))
                    candidate = None
                    if from_remaining:
                        candidate = _remaining_destination(batch, remaining_dst, old, key)
                    elif can_move and src in old.parents:
                        candidate = dst / old.relative_to(src)
                    if candidate is not None and old.is_file():
                        transfers.setdefault(old, (candidate, []))[1].append((row, key))
                    else:
                        still_used.add(old)

            reviews = dict(annotation.get("reviews") or {})
            moved, copied = [], []
            empty_dirs = []
            transfer_dirs = set()
            meta_snap = _snapshot_batch_metadata(batch)
            try:
                for old, (candidate, fields) in transfers.items():
                    new = _relative(batch, candidate.relative_to(batch))
                    number = 0
                    while new.exists():
                        number += 1
                        new = _relative(batch, candidate.with_name(
                            f"{candidate.stem}_reassigned_{number}{candidate.suffix}"
                        ).relative_to(batch))
                    for directory in new.parents:
                        if directory == batch or directory.exists():
                            break
                        transfer_dirs.add(directory)
                    new.parent.mkdir(parents=True, exist_ok=True)
                    if old in still_used:
                        with new.open("xb") as output:
                            copied.append(new)
                            with old.open("rb") as source:
                                shutil.copyfileobj(source, output)
                    else:
                        old.rename(new)
                        moved.append((old, new))
                    for row, key in fields:
                        row[key] = new.relative_to(batch).as_posix()

                for i in ordinals:
                    row = sentences[i - 1]
                    _set_speaker(row, label)
                    row["accepted"] = True
                    for metadata in (row, row["diagnostics"]):
                        if i in remaining_ordinals or metadata.get("speaker_kind") in ("minor", "remaining"):
                            metadata.pop("speaker_kind", None)
                    if i in remaining_ordinals:
                        row["reject_reason"] = ""
                        for key in ("remaining_sentence_export", "all_sentence_export", "review_only",
                                    "export_group", "speaker_gate_bypassed"):
                            row["diagnostics"].pop(key, None)
                    review = dict(reviews.get(str(i)) or {})
                    if not review.get("label") or review["label"] in _REASSIGN_LABELS:
                        review["label"] = "correct"
                    review["audio_rel"] = _row_audio(row)
                    reviews[str(i)] = {**review, "ordinal": i, "filename": Path(row["audio_file"]).name}

                members = {}
                for row in sentences:
                    if isinstance(row, dict):
                        members.setdefault(_speaker(row), []).append(row)
                manifest["accepted_count"] = sum(1 for rows in members.values() for r in rows if r.get("accepted"))
                manifest["rejected_count"] = len(sentences) - manifest["accepted_count"]
                manifest["remaining_count"] = sum(
                    1 for r in sentences if isinstance(r, dict) and not r.get("accepted") and _is_remaining_sentence(r)
                )
                kept_speakers = []
                for speaker in manifest["speakers"]:
                    speaker_label = _speaker(speaker)
                    if speaker_label in source_dirs and speaker_label not in members:
                        if source_dirs[speaker_label]:
                            empty_dirs.append(source_dirs[speaker_label])
                        continue
                    accepted = [r for r in members.get(speaker_label, ()) if r.get("accepted")]
                    _update_speaker_totals(speaker, accepted)
                    if "top_seeds" in speaker:
                        files = {Path(r["audio_file"]) for r in accepted if r.get("audio_file")}
                        speaker["top_seeds"] = [s for s in speaker["top_seeds"] or () if isinstance(s, dict)
                                                and s.get("audio_file") and Path(s["audio_file"]) in files]
                    kept_speakers.append(speaker)
                manifest["speakers"] = kept_speakers
                self._save_segment_edit(batch, meta_snap, manifest, {**annotation, "reviews": reviews})
            except Exception:
                for old, new in reversed(moved):
                    new.rename(old)
                for new in copied:
                    new.unlink(missing_ok=True)
                _prune_transfer_dirs(transfer_dirs)
                raise
            remaining_dirs = [batch / s["rel_dir"] for s in kept_speakers if s.get("rel_dir")]
            trashed_meta = []
            for src in empty_dirs:
                if any(src == directory or src in directory.parents or directory in src.parents for directory in remaining_dirs):
                    continue
                try:
                    if src.is_dir():
                        trashed_meta.extend(_clean_episode_metadata(batch, src, not any(src in path.parents for path in still_used)))
                except OSError:
                    pass
            self._record_batch_edit(batch, manifest, _BatchUndoEntry(
                "reassign", meta_snap, copied, [*moved, *trashed_meta], transfer_dirs, frozenset(selected),
                {i: _row_audio(sentences[i - 1]) for i in ordinals}))
            return self._edit_result(identifier, moved_ordinals=ordinals, target_speaker=label)

    def create_segment_from_context(self, identifier, data):
        ordinal = data.get("anchor_ordinal")
        if type(ordinal) is not int or ordinal < 1:
            raise ValueError("anchor_ordinal 必须为正整数")
        with self._locked_batch(identifier) as batch:
            manifest, annotation, sources = self._edit_sources(batch, data, [ordinal])
            anchor = sources[0]
            use_stem = bool(anchor.context.get("available"))
            if use_stem:
                stem_path = Path(anchor.context["stem_path"])
                if not stem_path.is_file():
                    if not anchor.clip.is_file():
                        raise ValueError("当前片段的母轨文件不存在")
                    use_stem = False
            if use_stem:
                source_audio = stem_path
                start = max(0.0, anchor.start + _edit_seconds(data.get("rel_start")))
                end = min(float(anchor.context["stem_duration"]), anchor.start + _edit_seconds(data.get("rel_end")))
            else:
                if not anchor.clip.is_file():
                    raise ValueError("当前片段缺少可供补录的音频文件")
                clip_duration = max(0.0, float(anchor.end - anchor.start))
                if clip_duration <= 0:
                    clip_duration = _stem_duration(anchor.clip, anchor.clip.stat().st_mtime_ns)
                source_audio = anchor.clip
                start = max(0.0, _edit_seconds(data.get("rel_start")))
                end = min(clip_duration, _edit_seconds(data.get("rel_end")))
            if not 0.20 - 1e-6 <= end - start <= 60.0:
                raise ValueError("圈选补录区间时长须在 0.20 秒到 60 秒之间")
            label = ""
            if manifest.get("speakers"):
                raw_target = str(data.get("target_speaker") or "").strip()
                if not raw_target or raw_target == "_minor_speakers":
                    anchor_spk = _speaker(anchor.row)
                    if anchor_spk and anchor_spk != "_minor_speakers":
                        raw_target = anchor_spk
                label = _edit_target_speaker(manifest, raw_target)

            target = anchor.row.get("target")
            media = _edit_source_media(anchor.row, manifest)
            first_in_episode = last_before = None
            directory = None if label else anchor.clip.parent
            for i, row in enumerate(manifest["sentences"], 1):
                if not isinstance(row, dict):
                    continue
                if not (i == ordinal or (target and row.get("target") == target)
                        or (media and _edit_source_media(row, manifest) == media)):
                    continue
                if use_stem:
                    if first_in_episode is None:
                        first_in_episode = i
                    row_start = _finite_number(row.get("start"))
                    if row_start is not None and row_start <= start:
                        last_before = i
                if directory is None and _speaker(row) == label and row.get("audio_file"):
                    clip = _relative(batch, row["audio_file"])
                    if clip.is_file():
                        directory = clip.parent
            created_ordinal = ordinal + 1
            if use_stem:
                created_ordinal = last_before + 1 if last_before is not None else (first_in_episode or ordinal)
            if label:
                entries = {_speaker(s): s for s in manifest["speakers"] if isinstance(s, dict)}
                if label not in entries:
                    entries[label] = {"speaker_label": label}
                    manifest["speakers"].append(entries[label])
                if directory is None:
                    target_rel = entries[label].get("rel_dir")
                    target_dir = _relative(batch, target_rel) if target_rel else batch
                    source_rel = entries.get(_speaker(anchor.row), {}).get("rel_dir")
                    source_dir = _relative(batch, source_rel) if source_rel else None
                    if source_dir and anchor.clip.is_relative_to(source_dir):
                        directory = target_dir / anchor.clip.parent.relative_to(source_dir)
                    else:
                        directory = target_dir / "audio"
            if directory.name == "remaining_audio":
                directory = directory.parent / "audio"
            while True:
                filename = f"manual_{int(round(start * 100)):06d}_{uuid.uuid4().hex[:6]}.wav"
                dest = _relative(batch, (directory / filename).relative_to(batch))
                if not os.path.lexists(dest):
                    break
            meta_snap = _snapshot_batch_metadata(batch)
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                duration = self._write_edit_audio(dest, [(source_audio, start, end)], minimum=0.20)
                relative = dest.relative_to(batch).as_posix()
                if use_stem:
                    new_row = _edited_row(anchor.row, relative, round(start, 4), round(start + duration, 4), concat=False)
                    new_row["diagnostics"].pop("is_merged_clip", None)
                    if dest.parent != anchor.clip.parent:
                        new_row["diagnostics"]["aligned_vocal_audio"] = str(stem_path)
                else:
                    anchor_diag = anchor.row.get("diagnostics")
                    continuous_source = not (isinstance(anchor_diag, dict) and anchor_diag.get("is_merged_clip"))
                    new_start = max(0.0, round(anchor.start + start, 4)) if continuous_source else 0.0
                    new_end = round(new_start + duration, 4)
                    new_row = _edited_row(anchor.row, relative, new_start, new_end, concat=not continuous_source)
                    if continuous_source:
                        new_row["diagnostics"].pop("is_merged_clip", None)
                    new_row["diagnostics"].pop("aligned_vocal_audio", None)
                new_row["accepted"] = True
                new_row.pop("speaker_kind", None)
                new_row.pop("reject_reason", None)
                diag = new_row["diagnostics"]
                for key in ("speaker_kind", "remaining_sentence_export", "review_only", "reject_reason"):
                    diag.pop(key, None)
                diag["manual_context_extract"] = True
                _keep_edit_source_info(new_row, manifest)
                if label:
                    _set_speaker(new_row, label)
                updated = self._commit_edit(batch, manifest, annotation, [], [new_row], meta_snap=meta_snap,
                                            insert_ordinal=created_ordinal, edited_reviews=({"label": "correct"},))
            except Exception:
                dest.unlink(missing_ok=True)
                raise
            self._record_batch_edit(batch, updated, _BatchUndoEntry("create", meta_snap, [dest], []))
            self._enqueue_stt(batch, [(created_ordinal, new_row)])
            return self._edit_result(identifier, created_ordinal=created_ordinal,
                                     anchor_ordinal=ordinal + int(ordinal >= created_ordinal),
                                     stt_queued=int(bool(new_row.get("stt_pending"))))

    def excise_segment_intervals(self, identifier, data):
        ordinal = data.get("ordinal")
        if type(ordinal) is not int or ordinal < 1:
            raise ValueError("ordinal 必须为正整数")
        with self._locked_batch(identifier) as batch:
            manifest, annotation, sources = self._edit_sources(batch, data, [ordinal])
            src = sources[0]
            review = (annotation.get("reviews") or {}).get(str(ordinal), {})
            adjustment = review.get("boundary_adjust") or {}
            left = data.get("start_adjust")
            right = data.get("end_adjust")
            path, start, end, origin = src.audio_interval(
                _edit_seconds(left if left is not None else adjustment.get("left_delta", 0.0)),
                _edit_seconds(right if right is not None else adjustment.get("right_delta", 0.0)),
            )

            cuts = []
            for interval in _list(data.get("intervals"), "intervals"):
                if not isinstance(interval, list) or len(interval) != 2:
                    raise ValueError("每个剪除区间须包含起点和终点")
                a = max(start, origin + _edit_seconds(interval[0]))
                b = min(end, origin + _edit_seconds(interval[1]))
                if b - a >= 0.02 - 1e-9:
                    cuts.append((a, b))
            if not cuts:
                raise ValueError("请先框选要剪除的区间")
            # Advancing the cursor over sorted cuts also coalesces overlapping cuts.
            kept = []
            cursor = start
            for a, b in sorted(cuts):
                if a - cursor >= 0.02 - 1e-9:
                    kept.append((path, cursor, a))
                cursor = max(cursor, b)
            if end - cursor >= 0.02 - 1e-9:
                kept.append((path, cursor, end))
            est_dur = sum(b - a for _, a, b in kept)
            if est_dur < 0.20 - 1e-6:
                raise ValueError("剪除后剩余有效语音不足 0.20 秒；若整句无需保留请选「非目标」")

            kept_relative = [(a - origin, b - origin) for _, a, b in kept]
            label = review.get("label")
            exclusions = partial_intervals(src.row, review) if label == "partial" else []

            def checked_residual(duration, span=math.inf):
                residual = _project_exclusions(exclusions, kept_relative, min(duration, span))
                if residual and not _partial_keeps_orig(0.0, duration, residual):
                    raise ValueError("剪除后该片段剩余音频均落入污染区间（有效保留段不足 0.35 秒），请先调整混入区间或改标「非目标」")
                return residual

            if exclusions:
                checked_residual(est_dur)
            settings = self._auto_stt_snapshot()
            stt_ok = settings is not None
            dest = _edit_destination(src.clip, "cut")
            meta_snap = _snapshot_batch_metadata(batch)
            try:
                if len(kept) == 1:
                    duration = self._write_edit_audio(dest, kept, minimum=0.20)
                else:
                    duration = self._write_edit_audio(dest, kept, minimum=0.20, gap_seconds=0., smooth_joins=True)
                src_diag = src.row.get("diagnostics") if isinstance(src.row.get("diagnostics"), dict) else {}
                continuous_source = not src_diag.get("is_merged_clip")
                if len(kept) == 1 and continuous_source:
                    new_start = max(0.0, round(src.start + (kept[0][1] - origin), 4))
                    new_end = round(new_start + duration, 4)
                    concat = False
                else:
                    new_start, new_end, concat = 0.0, round(duration, 6), True
                new_row = _edited_row(src.row, dest.relative_to(batch).as_posix(), new_start, new_end, concat=concat)
                _keep_edit_source_info(new_row, manifest)
                next_review = {"notes": review["notes"]} if "notes" in review else {}
                residual = checked_residual(duration, new_end - new_start)
                if residual:
                    next_review.update(label="partial", partial_intervals=residual)
                elif label:
                    next_review["label"] = "correct" if label == "partial" else label
                elif (not _is_remaining_sentence(src.row) and src.row.get("accepted", True)
                      and (not manifest.get("speakers") or _speaker(src.row) not in {"", "_minor_speakers"})):
                    next_review["label"] = "correct"
                if residual or not stt_ok:
                    _clear_stt_pending(new_row)
                if not stt_ok:
                    new_row.pop("revised_text", None)
                    _retain_excised_words(src.row, review, kept_relative, new_row)
                updated = self._commit_edit(batch, manifest, annotation, sources, [new_row], meta_snap=meta_snap,
                                            edited_reviews=(next_review,))
            except Exception:
                dest.unlink(missing_ok=True)
                raise
            trashed = _trash_edit_sources(batch, sources, updated["sentences"])
            self._record_batch_edit(batch, updated, _BatchUndoEntry(
                "excise", meta_snap, [dest], trashed, affected_ordinals=frozenset({ordinal})))
            if stt_ok and residual:
                queued = self._enqueue_effective_stt(batch, new_row["audio_file"], ordinal,
                                                     _stt_edit_signature(next_review), next_review, settings=settings)
            elif stt_ok:
                self._enqueue_stt(batch, [(ordinal, new_row)], settings=settings)
                queued = bool(new_row.get("stt_pending"))
            else:
                queued = False
            return self._edit_result(identifier, ordinal=ordinal, duration=round(duration, 4), stt_queued=int(queued))

    def change_speaker(self, identifier, action, data):
        with self._locked_batch(identifier) as batch:
            manifest, annotation = self._edit_metadata(batch, data, preserve_fields=True)
            meta_snap = _snapshot_batch_metadata(batch)
            out_moves, out_copies, audio_after = [], [], {}
            moved_pending = []

            def commit(_output, updated):
                reviews = annotation.setdefault("reviews", {})
                for index, (old, new) in enumerate(zip(manifest["sentences"], updated["sentences"]), 1):
                    if not isinstance(old, dict) or old.get("audio_file") == new.get("audio_file"):
                        continue
                    old_rel = str(old["audio_file"]).replace("\\", "/")
                    new_rel = str(new["audio_file"]).replace("\\", "/")
                    audio_after[index] = new_rel
                    review = reviews.get(str(index))
                    name = Path(new_rel).name
                    if isinstance(review, dict) and review.get("filename") == Path(old_rel).name:
                        review["filename"] = name
                    if isinstance(review, dict):
                        review["audio_rel"] = new_rel
                    if new.get("stt_pending") and not new.get("stt_task_id"):
                        moved_pending.append((index, new))
                self._save_segment_edit(batch, meta_snap, updated, annotation, preserve_fields=True)

            if action == "rename":
                updated = apply_speaker_rename_manifest(batch, manifest, data.get("old_label"), data.get("new_label"),
                                                        out_moves=out_moves, commit=commit)
            else:
                updated = apply_speaker_merge_manifest(batch, manifest, data.get("source_label"), data.get("target_label"),
                                                       out_moves=out_moves, out_copies=out_copies, commit=commit)
            if updated is not manifest:
                self._record_batch_edit(batch, updated, _BatchUndoEntry(
                    f"speaker_{action}", meta_snap, out_copies, out_moves, audio_after=audio_after))
                if moved_pending:
                    self._enqueue_stt(batch, moved_pending)
            detail = self.batch_detail(identifier)
            if action == "rename":
                detail["renamed_to"] = _clean_speaker_label(data.get("new_label"))
            return detail

    def discover_speakers(self, identifier):
        with self.batch_lock:
            batch = self._batch_dir(identifier)
            rejected = set()
            if manifest_path(batch).is_file():
                manifest = self._manifest(batch)
                annotation = read_review(batch, manifest=manifest)
                overrides = annotation.get("seed_overrides") or {}
                rejected = {PureWindowsPath(_row_audio(manifest["sentences"][int(key) - 1]))
                            for key, review in annotation.get("reviews", {}).items()
                            if _is_rejected_seed_label(review.get("label")) and overrides.get(key) is not True}
        cards = discover_batch_speakers(batch, install_root=self.install_root)
        for card in cards:
            seeds = [seed for seed in card.get("recommended_seeds") or ()
                     if not isinstance(seed, dict) or PureWindowsPath(seed.get("audio_file") or "") not in rejected]
            card.update(recommended_seeds=seeds, top_seeds=seeds)
        return cards

    def _seed_audio_source(self, batch, segment, scratch):
        clip = _relative(batch, segment["relative"])
        row, review = segment["row"], segment["review"]
        adjustment = review.get("boundary_adjust") or {}
        left = _edit_seconds(adjustment.get("left_delta", 0.0))
        right = _edit_seconds(adjustment.get("right_delta", 0.0))
        partial = review.get("label") == "partial"
        if not (left or right or partial):
            return clip

        context = segment["context"]
        source = _EditSource(segment["ordinal"], row, clip, context,
                             float(context.get("core_start", row.get("start") or 0.0)),
                             float(context.get("core_end", row.get("end") or 0.0)))
        path, start, end, origin = source.audio_interval(left, right)
        intervals = []
        cursor = start
        for a, b in partial_intervals(row, review) if partial else ():
            stop = min(end, origin + a)
            if stop > cursor:
                intervals.append((path, cursor, stop))
            cursor = max(cursor, origin + b)
        if end > cursor:
            intervals.append((path, cursor, end))
        if not intervals:
            raise ValueError(f"第 {segment['ordinal']} 段调整后没有可用的种子音频")
        cropped = scratch / f"clip_{segment['ordinal']}.wav"
        self._write_edit_audio(cropped, intervals, gap_seconds=0.0)
        return cropped

    def _has_portable_python(self) -> bool:
        if not getattr(sys, "frozen", False):
            return True
        if self.context and self.context.python and self.context.python.is_file():
            return True
        return resolve_frozen_python(self.install_root)[0].is_file()

    def _export_runner(self, needs_python=False):
        if self._has_portable_python():
            if getattr(sys, "frozen", False):
                return partial(invoke, install_root=self.install_root, cancel_event=self.shutdown_requested)
            return execute
        if needs_python:
            raise ValueError("3-10s 智能切拼与多批次响度母带合并需要先安装 Python 运行环境")
        source = bundle_source_root()
        if (source / "launcher").is_dir():
            if str(source) not in sys.path:
                sys.path.append(str(source))
            # Both packages are already loaded from the EXE. Submodules use their __path__.
            for name in ("launcher", "extractor"):
                directory = source / name
                paths = sys.modules[name].__path__
                if directory.is_dir() and str(directory) not in paths:
                    paths.append(str(directory))
        tool_vars = ("VOICE_EXTRACT_FFMPEG", "VOICE_EXTRACT_FFPROBE")
        missing = []
        for key, filename in zip(tool_vars, ("ffmpeg.exe", "ffprobe.exe")):
            current = os.environ.get(key)
            if current and Path(current).is_file():
                continue
            candidate = self._installed_audio_tool(filename)
            if candidate is not None:
                os.environ[key] = str(candidate)
            else:
                missing.append(key)
        if missing:
            try:
                resolved = self._audio_tools()
            except FileNotFoundError:
                return execute
            for key, candidate in zip(tool_vars, resolved):
                if key in missing and candidate and Path(candidate).is_file():
                    os.environ[key] = str(candidate)
        return execute

    def export_seeds(self, identifier, data):
        with self.batch_lock:
            self._ensure_batch_editable(self._batch_dir(identifier), ordinal_write="ordinals" in data)
        with self.lock:
            self._claim("export_seeds")
        try:
            return self._export_seeds(identifier, data)
        finally:
            with self.lock:
                self._activity = None

    def _export_seeds(self, identifier, data):
        label = str(data.get("speaker_label") or "").strip()
        safe_name = _sanitize_seed_folder_name(str(data.get("speaker_name") or label or "target"), 1)
        seeds_root = _plain_path(_path(data.get("destination") or self.install_root / "seeds")).resolve()
        role_dir = _relative(seeds_root, safe_name)
        validate_export_destination(role_dir, (), work_root=self.install_root / "work")
        with self._locked_batch(identifier) as batch:
            self._ensure_batch_editable(batch, ordinal_write="ordinals" in data)
            try:
                detail = self.batch_detail(identifier)
                segments = detail["segments"]
                batch_manifest = detail["manifest"]
            except FileNotFoundError:
                if manifest_path(batch).exists():
                    raise
                segments = []  # Older discovery-only batches can contain just per-episode reports.
                batch_manifest = None
            scoped = {s["ordinal"]: s for s in segments if not label or s["speaker_label"] == label}
            annotation = read_review(batch, manifest=batch_manifest)
            if (batch_manifest is not None and "expected_structure_revision" in data
                    and data["expected_structure_revision"] != _structure_signature(batch_manifest)):
                raise ReviewConflictError(review_revision=annotation.get("revision", 0),
                                          message="批次片段结构已在后台变化，已取消导出种子，请刷新后重试")
            overrides = dict(annotation.get("seed_overrides") or {})
            reviews = annotation.get("reviews") or {}
            blocked = {i for i in scoped if _is_rejected_seed_label(reviews.get(str(i), {}).get("label"))
                       and overrides.get(str(i)) is not True}
            explicit = "ordinals" in data
            if explicit:
                requested = _list(data["ordinals"], "ordinals")
                if any(type(i) is not int or i not in scoped for i in requested):
                    raise ValueError("种子序号无效或不属于所选角色")
            else:
                requested = [i for i, s in scoped.items() if s["is_seed"]]
            ordinals = [i for i in dict.fromkeys(requested) if i not in blocked]
            if not ordinals and blocked and (requested or not explicit):
                raise ValueError("没有可用的种子片段，已跳过未手动选为种子的非目标音频")
            if explicit:
                selected = set(ordinals)
                selected_labels = {scoped[i]["speaker_label"] for i in ordinals}
                for i, segment in scoped.items():
                    if i in blocked or (selected_labels and segment["speaker_label"] not in selected_labels):
                        continue
                    # The UI includes recommendations in the export snapshot. Only a
                    # saved manual choice may keep a recommendation after a rejection.
                    if i in selected and segment["seed_auto"] and overrides.get(str(i)) is not True:
                        overrides.pop(str(i), None)
                        continue
                    overrides[str(i)] = i in selected

            runner = self._export_runner(data.get("condition_duration"))
            seeds_root.mkdir(parents=True, exist_ok=True)
            warnings = []
            result = {"output_dir": str(role_dir), "seeds_root": str(seeds_root), "speaker_name": safe_name,
                      "warnings": warnings, "seed_revision": annotation.get("seed_revision", 0),
                      "seed_overrides": dict(overrides)}
            skipped = len(blocked.intersection(requested))
            if skipped:
                warnings.append(f"已跳过 {skipped} 个标为非目标且未手动选为种子的片段")
            with tempfile.TemporaryDirectory(prefix=".seed_export_", dir=seeds_root) as tmp:
                scratch = Path(tmp)
                inputs = [self._seed_audio_source(batch, scoped[i], scratch) for i in ordinals]
                if not inputs and not explicit and not any(str(i) in overrides for i in scoped):
                    legacy_root = _relative(batch, "discovered_seeds")
                    legacy = export_batch_seeds(batch, [label] if label else None, install_root=self.install_root)
                    inputs = [_relative(legacy_root, Path(p).relative_to(legacy_root)) for p in legacy["paths"]]
                    warnings.extend(legacy.get("warnings") or ())
                    if not inputs:
                        return {**result, "paths": [], "count": 0}

                staged_dir = scratch / "prepared"
                staged_dir.mkdir()
                staged = [staged_dir / f"{safe_name}_{n:02d}.wav" for n in range(1, len(inputs) + 1)]
                if inputs:
                    runner("prepare_seeds", {"files": [(str(src), str(dest)) for src, dest in zip(inputs, staged)]})

                role_dir = _relative(seeds_root, safe_name)
                role_dir.mkdir(parents=True, exist_ok=True)
                managed = _relative(role_dir, ".managed_seeds.json")
                old_names = []
                if managed.is_file():
                    record = json.loads(managed.read_text(encoding="utf-8"))
                    old_names = record.get("files") if isinstance(record, dict) else record
                    if not isinstance(old_names, list) or any(
                        not isinstance(name, str) or name != name.strip() or PureWindowsPath(name).name != name or
                        not name.lower().endswith(".wav") for name in old_names
                    ):
                        raise ValueError("种子受管清单无效，已取消导出以保护原文件")
                managed_keys = {name.casefold() for name in old_names}
                previous = [managed]
                reserved = set()
                for path in role_dir.iterdir():
                    key = path.name.casefold()
                    if key in managed_keys:
                        if key in reserved:
                            raise ValueError("种子受管文件存在大小写重名，已取消导出以保护原文件")
                        previous.append(_relative(role_dir, path.name))
                    reserved.add(key)
                reserved.difference_update(managed_keys)
                names = []
                number = 0
                while len(names) < len(staged):
                    number += 1
                    name = f"{safe_name}_{number:02d}.wav"
                    if name.casefold() not in reserved:
                        names.append(name)
                originals = {Path(s["path"]) for s in segments}
                if any(p in originals or (p.exists() and not p.is_file()) for p in previous):
                    raise ValueError("种子输出目录与原始切片或同名目录冲突")
                manifest = staged_dir / managed.name
                _atomic_json(manifest, {"files": names})
                written = []
                # Keep backups outside the auto-cleaned scratch dir if Windows blocks rollback itself.
                backup = Path(tempfile.mkdtemp(prefix=".seed_backup_", dir=seeds_root))
                with ExitStack() as rollback:
                    rollback.callback(_prune_transfer_dirs, {backup})
                    for old in previous:
                        if old.is_file():
                            saved = old.replace(backup / old.name)
                            rollback.callback(saved.replace, old)
                    for prepared, name in zip(staged, names):
                        dest = _relative(role_dir, name)
                        # Do not overwrite a manual seed created after the directory snapshot.
                        if os.name == "nt":
                            prepared.rename(dest)
                        else:
                            os.link(prepared, dest)
                        rollback.callback(dest.unlink)
                        written.append(dest)
                    manifest.replace(managed)
                    rollback.callback(managed.replace, manifest)
                    if explicit:
                        saved_annotation = {**annotation, "seed_overrides": overrides}
                        write_review(batch, saved_annotation, manifest=batch_manifest, bump_review_revision=False)
                        result["seed_revision"] = saved_annotation["seed_revision"]
                    rollback.pop_all()
                _remove_committed_backup(backup)
            return {**result, "paths": [str(p) for p in written], "count": len(written)}
 

    def _export_edges(self, options):
        settings = self.get_settings()
        return {name: _clamp_float(options.get(name, settings["export_" + name]), 0, limit,
                                   settings["export_" + name])
                for name, limit in (("fade_ms", 200), ("pad_ms", 500))}

    def _check_corpus_stt(self, batch, manifest, reviews, export_format):
        # _manifest has flushed completed results. Never wait for a worker once export owns the batch.
        active = self._active_stt_ordinals(batch, manifest, reviews)
        if export_format == "rvc":
            return
        for key, review in reviews.items():
            if review.get("label") not in {"correct", "partial"}:
                continue
            if int(key) in active:
                raise BusyError(f"所选批次「{batch.name}」仍有台词识别正在进行，请等待识别完成后再导出或合并")

    def _start_corpus_task(self, name, batches, snapshot, runner):
        batches = tuple(batches)
        with self.batch_lock:
            payload = snapshot()
            self._busy_batches.update(batches)

        def release():
            nonlocal batches
            with self._batch_ready:
                for batch in batches:
                    self._busy_batches[batch] -= 1
                    if not self._busy_batches[batch]:
                        del self._busy_batches[batch]
                batches = ()
                self._batch_ready.notify_all()

        def run(report):
            try:
                merge = name == "merge"
                report(0.05, "正在合并所选语料" if merge else "正在导出复核数据集")
                return runner("merge" if merge else "export_review", payload)
            finally:
                release()

        try:
            return self._background_task(name, "export_progress", run)
        except BaseException:
            release()
            raise

    def export(self, identifier, data):
        batch = self._batch_dir(identifier)
        dest = _path(data.get("destination")).resolve()
        validate_export_destination(dest, (batch,), folder=data.get("output_mode") == "folder",
                                    work_root=self.install_root / "work")
        runner = self._export_runner(data.get("condition_duration"))
        edges = self._export_edges(data)
        quality = data.get("quality")
        options = {**edges, "speaker": data.get("speaker") or "target", "language": data.get("language") or "JA",
                   "min_quality_grade": None if quality in (None, "", "全部质量", "all") else quality,
                   "export_format": data.get("export_format") or "standard", "output_mode": data.get("output_mode") or "zip",
                   "export_video_clips": bool(data.get("export_video_clips", False)),
                   "condition_duration": bool(data.get("condition_duration")), "gpt_sovits_list": bool(data.get("gpt_list", True))}

        def snapshot():
            with batch_file_lock(batch):
                manifest = self._manifest(batch)
                reviews = read_review(batch, manifest=manifest).get("reviews", {})
                label = data.get("speaker_label_filter")
                reviews = {str(i): reviews[str(i)] for i, row, _, _ in reviewable(batch, manifest)
                           if (not label or _speaker(row) == label) and str(i) in reviews}
                self._check_corpus_stt(batch, manifest, reviews, options["export_format"])
            return {"batch": str(batch), "manifest": manifest, "reviews": reviews,
                    "options": options, "destination": str(dest)}

        return self._start_corpus_task("export", (batch,), snapshot, runner)

    def merge_corpus(self, data):
        selections = {}
        for entry in _list(data.get("batches"), "batches"):
            identifier, speakers = parse_merge_entry(entry)
            batch = self._batch_dir(identifier)
            if self._batch_pending_regroup(batch):
                raise ValueError(f"批次「{batch.name}」尚未完成全集人物重整，暂不能参与合并导出")
            if batch in selections and bool(selections[batch]) != bool(speakers):
                raise ValueError(f"批次「{batch.name}」不能同时整批合并和按说话人合并")
            selections.setdefault(batch, []).extend(speakers)
        if not selections:
            raise ValueError("请选择批次")
        dest = _path(data.get("destination")).resolve()
        options = _object(data.get("options", {}), "options")
        validate_export_destination(dest, selections, folder=options.get("output_mode") == "folder",
                                    work_root=self.install_root / "work")
        runner = self._export_runner(needs_python=True)
        options = {**options, **self._export_edges(options)}

        def snapshot():
            batches = []
            for batch, speakers in selections.items():
                with batch_file_lock(batch):
                    manifest = self._manifest(batch)
                    try:
                        raw_reviews = read_review(batch, manifest=manifest).get("reviews", {})
                    except (OSError, ValueError) as exc:
                        raise ValueError(f"批次「{batch.name}」标注读取失败：{exc}") from exc
                    effective, resolved, _ = resolve_batch_merge_reviews(batch, manifest, raw_reviews, speakers)
                    self._check_corpus_stt(batch, manifest, effective, options.get("export_format"))
                batches.append({"batch": str(batch), "speakers": resolved or None})
            return {"batches": batches, "destination": str(dest), "options": options}

        return self._start_corpus_task("merge", selections, snapshot, runner)

    def clear_work(self):
        with self.lock:
            self._claim("clear-work")
        try:
            root = self.install_root.resolve()
            work = _relative(root, "work")
            if self.output_root.resolve().is_relative_to(work) or work.is_relative_to(self.output_root.resolve()):
                raise ValueError("工作目录与输出目录重叠")
            removed = 0
            if work.is_dir():
                for path in work.iterdir():
                    if _linked(path):
                        continue
                    if path.is_dir() and re.fullmatch(
                        r"\d{8}_\d{6}_(?:batch_[0-9a-f]{6}_(?:\d{3,}|shared_refs)|[0-9a-f]{6})", path.name
                    ):
                        shutil.rmtree(path)
                    elif path.is_file() and re.fullmatch(r"python-\d+\.\d+\.\d+-amd64\.exe(?:\.part)?", path.name):
                        path.unlink()
                    else:
                        continue
                    removed += 1
            requests = _relative(work, "desktop_requests")
            requests.mkdir(parents=True, exist_ok=True)
            for path in requests.iterdir():
                if not _linked(path) and path.is_file() and re.fullmatch(r"request_[0-9a-f]{32}\.json", path.name):
                    path.unlink()
                    removed += 1
            return {"removed": removed, "path": str(work)}
        finally:
            with self.lock:
                self._activity = None

    def _discard_update_plans(self, root):
        for repair in (False, True):
            self._plans.pop((root, repair), None)

    def check_updates(self, *, allow_repair: bool = False):
        allow_repair = bool(allow_repair)
        manifest = fetch_remote_manifest()
        with self.lock:
            if self._checking_updates or self._activity in ("update", "runtime_switch", "install"):
                raise BusyError("正在检查更新、安装或切换运行库，请稍后再试")
            root = self.install_root
            self._checking_updates = True
        try:
            plan = compute_update_plan(root, manifest, allow_repair=allow_repair)
            with self.lock:
                self._plans[root, allow_repair] = plan
        finally:
            with self.lock:
                self._checking_updates = False
        repair_verified = allow_repair and int(plan.remote_build or 0) >= int(plan.current_build or 0)
        return {"repair_mode": allow_repair, "repair_verified": repair_verified,
                "repair_skip_reason": "远端清单版本低于本地，未执行完整性校验" if allow_repair and not repair_verified else "",
                "has_update": plan.has_update, "is_newer_version": plan.is_newer_version,
                "has_code_update": plan.has_code_update, "runtime_compat": plan.runtime_compat,
                "runtime_migration": asdict(plan.runtime_migration) if plan.runtime_migration else None,
                "runtime_download_bytes": plan.runtime_download_bytes,
                "runtime_download_size": format_bytes(plan.runtime_download_bytes),
                "current_version": plan.current_version, "current_build": plan.current_build,
                "remote_version": plan.remote_version, "remote_build": plan.remote_build,
                "changelog": plan.changelog, "published_at": plan.published_at,
                "download_bytes": plan.download_bytes, "download_size": format_bytes(plan.download_bytes),
                "changed_files": [asdict(f) for f in plan.changed_files], "removed_files": plan.removed_files,
                "exe_update": asdict(plan.exe_update) if plan.exe_update else None}

    def _require_runtime_idle(self):
        if self._process is not None or self._corpus_activity or self._activity in ("extraction", "export_seeds"):
            raise BusyError("当前有正在运行的提取或导出任务，请先等待完成或取消后再切换运行环境")

    def _pause_runtime_worker(self):
        with self._stt_ready:
            self._runtime_switching = True
            self._stop_stt_worker()

    def _refresh_runtime(self, root):
        with self.lock:
            self._verified_python = None
            self._discard_update_plans(root)
            self.inspection = {}
            previous = self.context
        python = InstallLayout(root).python
        context = load_cached_context(root) or previous
        scan = quick_component_snapshot(root, python)
        compat = scan.get("runtime_compat") or self._inspect_runtime(root)
        scan["runtime_compat"] = compat
        scan["python"] = str(python)
        scan["runtime"] = {key: compat.get(key, "") for key in ("python_version", "torch_version", "cuda_build")}
        scan["runtime"]["version"] = compat.get("python_version", "")
        with self.lock:
            if context is not None:
                context.python = python
            self.context, self.inspection = context, scan

    def apply_updates(self, data):
        data = data or {}
        allow_repair = bool(data.get("allow_repair", False))
        apply_runtime_migration = bool(data.get("apply_runtime_migration", False))

        def run(report):
            with self.lock:
                root = self.install_root
                plan = self._plans.pop((root, allow_repair), None)
            if plan is None or plan.current_build != local_version_info(root)["build"]:
                plan = compute_update_plan(root, fetch_remote_manifest(), allow_repair=allow_repair)
            migrate = apply_runtime_migration and plan.runtime_migration is not None
            if not plan.has_code_update and not migrate:
                return {"updated_files": 0, "version": plan.current_version}
            if migrate:
                if plan.runtime_migration.driver_warning:
                    raise RuntimeError(plan.runtime_migration.driver_warning)
                self._pause_runtime_worker()
            with self.lock:
                self._discard_update_plans(root)
            result = apply_update_plan(root, plan, reporter=report, apply_runtime_migration=apply_runtime_migration)
            if result.get("runtime_migrated"):
                self._refresh_runtime(root)
            if data.get("relaunch"):
                relaunch_application(root)
                self.shutdown_requested.set()
            return result
        with self.lock:
            if apply_runtime_migration:
                self._require_runtime_idle()
            return self._background_task("update", "update_progress", run)

    def switch_runtime(self, data):
        target = self._runtime_profile(data.get("target_profile")) or "auto"

        def run(report):
            from launcher.desktop_bootstrap import stage_and_switch_runtime

            with self.lock:
                root = self.install_root
                plan = self._plans.get((root, False)) or self._plans.get((root, True))
            compat = inspect_installed_runtime(root)
            resolved = compat["recommended_profile"] if target == "auto" else target
            warning = compat.get("driver_warning") if resolved == compat["recommended_profile"] else ""
            warning = warning or runtime_driver_warning(resolved, compat.get("nvidia") or {})
            if warning:
                raise RuntimeError(warning)
            archive = runtime_archive_for(plan.manifest, resolved) if plan else {}
            archive_meta = archive if archive.get("url") and archive.get("sha256") else None
            self._pause_runtime_worker()
            result = stage_and_switch_runtime(root, resolved, report, archive_meta=archive_meta)
            self._refresh_runtime(root)
            save_update_state(root, {**load_update_state(root), "runtime_profile": resolved})
            if data.get("relaunch"):
                relaunch_application(root)
                self.shutdown_requested.set()
            return {**result, "runtime_migrated": True, "runtime_profile": resolved,
                    "runtime_method": result.get("method", "")}
        with self.lock:
            self._require_runtime_idle()
            return self._background_task("runtime_switch", "runtime_progress", run)

    def close(self):
        self.shutdown()

    def shutdown(self):
        self.shutdown_requested.set()
        try:
            self._shutdown()
        finally:
            with self.batch_lock:
                self._schedule_stt_heartbeat()
                self._release_stt_owner()

    def _shutdown(self):
        corpus_worker.terminate_active_workers()
        with self.batch_lock:
            self._batch_ready.notify_all()
            self._cancel_stt_queue()
            if self._stt_thread is not None and self._stt_thread.is_alive():
                self._stt_queue.put(None)
        with self._stt_ready:
            self._stop_stt_worker()
            self._stt_ready.notify_all()
        self.cancel_job()
        with self.batch_lock:
            if self._batch_changes is not None:
                self._batch_changes.close()
            try:
                self._flush_all_stt_batches()
            except OSError:
                logging.getLogger(__name__).exception("保存转写结果失败，等待后台任务退出后重试")
        with self.lock:
            threads = {self._reader, self._background, self._corpus_thread, self._stt_thread}
        for thread in threads:
            if thread and thread.is_alive() and thread != threading.current_thread():
                thread.join()
        with self.batch_lock:
            # The consumer may have seen shutdown just before the wake-up sentinel was posted.
            self._cancel_stt_queue()
            self._flush_all_stt_batches()
