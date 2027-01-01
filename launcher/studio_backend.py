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
from extractor.vocal_separator import resolve_vocal_separator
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
    VOCAL_SEPARATOR_BY_ID, VOCAL_SEPARATOR_MODELS, remove_vocal_separator_model as uninstall_vocal_separator_model,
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

# Explicit re-exports keep the original import and patch points stable.
from launcher.studio_preferences import (
    StudioPreferencesMixin, IMAGE_EXTENSIONS, _MAX_IMAGE_BYTES, _MAX_PRESET_BYTES, _IMAGE_MIMES,
    _STUDIO_SETTINGS, HEX_COLOR, _APPEARANCE_RANGES, themes_dir, _check_image_header, _decode_image_data_uri,
    _image_file, _encode_image_data_uri, _atomic_image, _preset_path, _read_preset, _preset_image_path,
    _preset_metadata, _remove_unused_assets, _relative_luminance, _is_light_hex, _clean_theme_preset,
    _stored_background, _appearance, _remove_background_files, _same_api_url, _api_secrets, _contains_api_key,
    _job_has_credentials,
)
from launcher.studio_runtime import StudioRuntimeMixin, _JobLimits, _ExtendedLimits, _WorkerJob
from launcher.studio_corpus import StudioCorpusMixin
from launcher.studio_transcription import (
    StudioTranscriptionMixin, _STT_LOG_MAX_BYTES, _STT_FLUSH_COUNT, _STT_FLUSH_INTERVAL, _DIRECT_STT_ENGINES,
    _STT_SETTING_NAMES, _REMOTE_STT_CHANGED, _manual_stt_text, _STTCancelled, _RawSTT, _STTBatchWrites,
    _EffectiveSTT, _stt_event, _mark_stt_pending, _clear_stt_pending, _preserve_auto_stt, _segment_stt_language,
)
from launcher.studio_batches import (
    StudioBatchesMixin, _speaker_labels, _finite_number, _suspicion_score, _is_rejected_seed_label,
    _batch_seed_data, _auto_seed_ordinals, _is_remaining_sentence, _desktop_annotation, read_review,
    write_review, _reviewable_segments, _manifest_output_path, _import_loose_reviews, _video_path,
    _resolve_segment_video, _row_audio, _BatchChanges, _file_signature,
)
from launcher.studio_edits import (
    StudioEditsMixin, recover_pending_edit_wal, _EDIT_SUFFIXES, _UNSET_OP_ID, _VIDEO_SLICE_ENCODERS, _edit_target_speaker,
    _update_speaker_totals, _set_speaker, _remaining_destination, _manifest_root, _clean_speaker_label,
    _rename_speaker_directory, apply_speaker_rename_manifest, _clean_episode_metadata,
    apply_speaker_merge_manifest, _pcm_peak, _wave_envelope, _stem_duration, _slice_bounds, _edit_seconds,
    _snapshot_batch_metadata, _BatchUndoEntry, _restore_metadata_file, _restore_changed_metadata,
    _structure_signature, _same_audio_rel, _check_edit_targets, _undo_speaker_row, _undo_review,
    _remove_committed_backup, _discard_undo_stage, _prune_transfer_dirs, _EditSource, _edited_row,
    _edit_source_media, _project_exclusions, _retain_excised_words, _keep_edit_source_info, _edit_destination,
    _pcm_format, _fade_edit_edges, _trash_edit_sources, _audio_track, _decoded_envelope,
)

AUDIO_EXTENSIONS = frozenset(".wav .mp3 .flac .m4a .aac .ogg .wma .opus".split())
VIDEO_EXTENSIONS = frozenset(".mp4 .mkv .avi .mov .webm .m4v".split())
MEDIA_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS
_FILE_FIELDS = ("audio_file", "text_file", "video_file")
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_REASSIGN_LABELS = {"wrong", "wrong_speaker", "singing", "overlap", "rejected", "skip"}


def _path(value):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("缺少路径")
    return Path(value).expanduser()


class ResourceNotFoundError(FileNotFoundError):
    """A requested user resource is missing, as opposed to a runtime dependency."""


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


def _plain_path(path: Path) -> Path:
    parts = path.parts[1:] if path.anchor else path.parts
    if (path.anchor.startswith(("\\\\?\\", "\\\\.\\")) or any(":" in part for part in parts)
            or _linked(path) or any(_linked(parent) for parent in path.parents)):
        raise ValueError("不支持链接、设备或数据流路径")
    return path.absolute()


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

        # The frozen shell supplies native pickers and does not ship Tcl/Tk.
        unavailable = "当前未运行原生桌面窗口，无法打开系统文件对话框"
        if getattr(sys, "frozen", False):
            raise RuntimeError(unavailable)
        try:
            from importlib import import_module
            tk = import_module("tkinter")
            filedialog = import_module("tkinter.filedialog")
        except ImportError as exc:
            raise RuntimeError(unavailable) from exc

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


class BusyError(RuntimeError):
    """An incompatible operation already owns the installation or output."""


class StudioBackend(
    StudioPreferencesMixin, StudioRuntimeMixin, StudioCorpusMixin,
    StudioTranscriptionMixin, StudioBatchesMixin, StudioEditsMixin,
):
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
