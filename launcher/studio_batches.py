"""Batch discovery, review persistence, media probing and seed selection."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from contextlib import ExitStack, contextmanager
import errno
import json
import logging
import math
from pathlib import Path, PureWindowsPath
import re
import shutil
import subprocess
import threading
import time
import wave

from extractor.subtitles import SUBTITLE_SUFFIXES, discover_subtitles_for_target
from launcher import corpus_worker, review_store
from launcher.audio_export import _edit_intervals, _pcm_wav_options, stt_edit_signature as _stt_edit_signature
from launcher.corpus_worker import (
    _row_speaker as _speaker, audio_sidecar_text, manifest_path, summarize_batch_speakers,
    validate_annotation_audio, validate_review_audio,
)
from launcher.media_probe import (
    probe_media_streams, select_best_embedded_subtitle, select_default_audio_stream, win_cli_path,
)
from launcher.training_material import (
    _resolve_stem_for_row, clean_reviews, edited_language, high_confidence_borderline, information_rank,
    partial_intervals, partial_keep_segments, review_rank, reviewable, validate_review_item,
)


def _sb():
    """Resolve shared collaborators at call time so the facade stays replaceable."""
    from launcher import studio_backend
    return studio_backend


_accessing_batches = threading.local()


@contextmanager
def _batch_access(batch):
    """Check the journal once per locked operation, never during its own nested writes."""
    active = _accessing_batches.__dict__.setdefault("active", set())
    if batch in active:
        yield
        return
    with _sb().batch_file_lock(batch):
        _sb().recover_pending_edit_wal(batch)
        active.add(batch)
        try:
            yield
        finally:
            active.remove(batch)


def _speaker_labels(manifest):
    return {_speaker(row) for key in ("speakers", "sentences") for row in manifest.get(key) or () if isinstance(row, dict)}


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
    if batch not in getattr(_accessing_batches, "active", ()):
        _sb().recover_pending_edit_wal(batch)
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
        with _batch_access(batch):
            saved = review_store.write_review(batch, payload, preserve_fields=True, expected_revision=expected_revision,
                                              bump_review_revision=bump_review_revision)
    except review_store.RevisionConflictError as exc:
        raise _sb().ReviewConflictError(exc.current_revision) from exc
    annotation["revision"] = payload["revision"]
    if "seed_revision" in payload:
        annotation["seed_revision"] = payload["seed_revision"]
    return saved


_reviewable_segments = reviewable


def _manifest_output_path(batch: Path) -> Path:
    # manifest_path also returns the legacy name for a WAV-only batch.
    current = manifest_path(batch)
    return _sb()._relative(batch, current.name if current.is_file() else "batch_manifest.json")


def _lock_import_source(src, locks):
    try:
        locks.enter_context(_sb().batch_file_lock(src))
    except OSError as exc:
        # ERROR_WRITE_PROTECT / EROFS means the medium itself cannot be edited.
        # A sharing violation or access denial alone is not proof of that.
        if exc.errno != errno.EROFS and getattr(exc, "winerror", None) != 19:
            raise
        if _sb().os.path.lexists(review_store.edit_wal_path(src)):
            raise


def _import_loose_reviews(src, dest, files, sentences):
    # The shared store takes precedence over the batch-local review_v2.json.
    if not _sb()._plain_path(_sb().existing_review_path(src)).is_file():
        return None
    annotation = _sb().read_review(src, preserve_fields=True)
    reviews = annotation["reviews"]
    overrides = _sb()._object(annotation.get("seed_overrides", {}), "seed_overrides")
    bindings = _sb()._object(annotation.get("seed_audio_rel", {}), "seed_audio_rel")
    if bindings.keys() - overrides.keys() or any(type(v) is not bool for v in overrides.values()):
        raise ValueError("选种音频记录无效")

    # A loose batch numbers only top-level WAVs, sorted by name. Import also
    # includes subfolders and transcoded files, with possible suffix collisions.
    ordinals = {PureWindowsPath(p.relative_to(src)): i for i, p in enumerate(files, 1)}
    wavs = sorted((p for p in ordinals if len(p.parts) == 1 and p.suffix.lower() == ".wav"), key=lambda p: p.name)
    source_rows = [{"audio_file": p.name} for p in wavs] + [None] * (len(files) - len(wavs))
    mapped_reviews, mapped_seeds, mapped_bindings = {}, {}, {}
    for key in reviews.keys() | overrides.keys():
        item = _sb()._object(reviews.get(key, {}), "标注")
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


def _video_path(value) -> Path:
    path = _sb()._path(value)
    windows_path = PureWindowsPath(path)
    if windows_path.drive and not windows_path.is_absolute():
        raise ValueError("请使用完整的视频文件路径")
    if path.suffix.lower() not in _sb().VIDEO_EXTENSIONS:
        raise ValueError("请选择支持的视频文件")
    try:
        path = _sb()._existing_media(_sb()._plain_path(path))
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
            clip = _video_path(_sb()._relative(batch, relative))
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
                source = _sb()._relative(batch, source)
            if source.suffix.lower() in _sb().AUDIO_EXTENSIONS:
                return empty
            source = _video_path(source)
        except (TypeError, ValueError, OSError):
            continue
        return {"has_video_source": True, "video_path": str(source), "video_filename": source.name,
                "video_is_clip": False, "video_start": round(start, 4), "video_end": round(end, 4)}
    return empty


def _row_audio(row):
    return str(row.get("audio_file") or "").replace("\\", "/") if isinstance(row, dict) else ""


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


class StudioBatchesMixin:
    def probe(self, paths):
        with self.lock:
            probe = self.context.ffprobe if self.context else None
        items = []
        for value in _sb()._list(paths, "paths"):
            path = _sb().media_path(value)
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
        return [str(_sb().media_path(p)) for p in sorted(_sb()._path(folder).iterdir(), key=lambda p: p.name.casefold())
                if p.suffix.lower() in _sb().MEDIA_EXTENSIONS and p.is_file()]

    def expand_paths(self, raw_paths):
        items = []
        for raw in _sb()._list(raw_paths, "paths"):
            path = _sb()._path(raw)
            if ".." in path.parts or (path.drive and not path.is_absolute()):
                raise ValueError("媒体路径包含无效的目录引用")
            path = _sb()._plain_path(path).resolve(strict=True)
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
                if ext in _sb().AUDIO_EXTENSIONS:
                    key = "audio_files"
                elif ext in _sb().VIDEO_EXTENSIONS:
                    key = "video_files"
                elif ext in SUBTITLE_SUFFIXES:
                    key = "subtitle_files"
                else:
                    continue
                if is_dir:
                    file = _sb()._relative(path, file.name)
                if file.is_file():
                    item[key].append(str(file))
            items.append(item)
        return {"items": items, "seeds_root": str((self.install_root / "seeds").resolve())}

    def _batch_dir(self, identifier, root=None):
        root = (root or self.output_root).resolve()
        path = _sb()._path(identifier)
        if path.is_absolute() and path.parent == root:
            path = Path(path.name)
        if len(PureWindowsPath(str(path)).parts) != 1 or path.name in (".", ".."):
            raise ValueError("无效的批次名称")
        batch = _sb()._relative(root, str(path))
        if not batch.is_dir():
            raise _sb().ResourceNotFoundError("批次不存在")
        return batch

    @contextmanager
    def _locked_batch(self, identifier):
        with self.batch_lock:
            batch = self._batch_dir(identifier)
            with _batch_access(batch):
                yield batch

    @staticmethod
    def _batch_completed(batch):
        try:
            return _sb()._read_dict(_sb()._relative(batch, "batch_state.json")).get("status") == "completed"
        except FileNotFoundError:
            return True  # Imported and legacy batches have no extraction checkpoint.
        except (OSError, ValueError):
            return False

    @staticmethod
    def _batch_pending_regroup(batch):
        try:
            state = _sb()._read_dict(_sb()._relative(batch, "batch_state.json"))
        except (OSError, ValueError):
            return False
        count = state.get("target_count")
        return (state.get("status") != "completed" and type(count) is int and count > 1
                and (state.get("mode") or "single") in ("zero_ref", "target_plus_all")
                and state.get("archive_ready") is not True)

    def _ensure_batch_editable(self, batch, *, structural=False, ordinal_write=False):
        if self._busy_batches[batch] or review_store.batch_busy(batch):
            raise ValueError("该批次正在导出或合批中，请稍候再编辑")
        if structural and not self._batch_completed(batch):
            raise ValueError("该批次尚未完成提取或归档，暂不支持切分、合并或改归等结构编辑")
        if ordinal_write and self._batch_pending_regroup(batch):
            raise ValueError("多集发现批次尚未完成全集人物重整，请等待提取完成后再标注或选种")

    def _wait_for_batch_write(self, batch):
        # A recognition started before export still owns a valid result.
        while not self.shutdown_requested.is_set():
            if self._busy_batches[batch]:
                self._batch_ready.wait()
            elif review_store.batch_busy(batch):
                # Other desktop processes cannot notify our condition variable.
                self._batch_ready.wait(timeout=0.25)
            else:
                break
        self._ensure_batch_editable(batch, ordinal_write=True)

    def _summarize_batch(self, batch):
        if _sb()._linked(batch) or not batch.is_dir():
            return None
        with _batch_access(batch):
            info = batch.stat()
            mpath = manifest_path(batch)
            review = _sb().existing_review_path(batch)
            signature = (info.st_mtime_ns, _file_signature(mpath), _file_signature(review),
                         _file_signature(batch / "batch_state.json"), _file_signature(review_store.stt_lease_path(batch)))
            cached = self._batch_cache.get(batch.name)
            if cached is not None and cached[0] == signature and not cached[1]["stt_pending"]:
                return cached

            mpath = _sb()._relative(batch, mpath.name)
            incomplete = self._resume_info(batch)
            if mpath.is_file():
                manifest = _sb()._read_dict(mpath)
            elif next(batch.glob("*.wav"), None):
                manifest = _sb().load_batch_manifest(batch)
            elif incomplete:
                manifest = {}
            else:
                return None
            rows = manifest.get("sentences") or []
            accepted = manifest.get("accepted_count")
            try:
                reviews = _sb().read_review(batch, manifest=manifest).get("reviews", {})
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
                if _sb().os.name == "nt":
                    if _sb()._linked(root) or _sb()._linked(root.parent / "annotations"):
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
                    except (OSError, ValueError) as exc:
                        logging.getLogger(__name__).warning("读取或恢复批次 %s 失败：%s", batch.name, exc)
                        continue
                    if entry is not None:
                        entries[batch.name] = entry
                self._batch_cache = entries
            return sorted((row.copy() for _, row in self._batch_cache.values()),
                          key=lambda row: row["mtime"], reverse=True)

    list_batches = batches

    def import_audio_folder(self, folder):
        src = _sb()._plain_path(_sb()._path(folder)).resolve(strict=True)
        if not src.is_dir() or _sb()._linked(src):
            raise ValueError("请选择本地音频文件夹")
        root = _sb()._plain_path(self.output_root).resolve()
        if src == root:
            raise ValueError("请选择一个批次或音频目录")
        root.mkdir(parents=True, exist_ok=True)
        with self.batch_lock, ExitStack() as source_locks:
            in_place = src.parent == root
            # A crashed edit can temporarily add or remove a loose folder's manifest.
            has_manifest = _sb()._relative(src, manifest_path(src).name).is_file()
            if in_place or has_manifest or _sb().os.path.lexists(review_store.edit_wal_path(src)):
                if not in_place:
                    _lock_import_source(src, source_locks)
                _sb().recover_pending_edit_wal(src)
                has_manifest = _sb()._relative(src, manifest_path(src).name).is_file()
            self._flush_stt_batch(src)
            if in_place:
                self._ensure_batch_editable(src)
            if has_manifest and not in_place and not self._batch_completed(src):
                raise ValueError("所选目录为未完成提取的断点批次，暂不支持跨目录导入；请先在原目录点击「继续未完成批次」完成提取后再导入")
            if not has_manifest:
                files = []
                for entry in sorted(src.iterdir()):
                    if _sb()._linked(entry):
                        continue
                    if entry.is_dir():
                        files.extend(p for p in sorted(entry.iterdir()) if not _sb()._linked(p)
                                     and p.is_file() and p.suffix.lower() in _sb().AUDIO_EXTENSIONS)
                    elif entry.is_file() and entry.suffix.lower() in _sb().AUDIO_EXTENSIONS:
                        files.append(entry)
                if not files:
                    raise ValueError("所选文件夹中未找到可导入的音频文件")
            dest = src
            if not in_place:
                safe_stem = re.sub(r'[^\w.-]+', "_", src.name).strip(" .") or "audio"
                name = time.strftime("%Y%m%d_%H%M%S") + "_import_" + safe_stem
                dest = root / name
                index = 1
                while dest.exists() or _sb().existing_review_path(dest).exists():
                    index += 1
                    dest = root / f"{name}_{index}"
                dest.mkdir()
            added = []
            saved_review = None
            try:
                if has_manifest and not in_place:
                    self._copy_imported_batch(src, dest)
                elif not has_manifest and not (in_place and all(
                        p.parent == src and p.suffix.lower() == ".wav" and _sb()._pcm_format(p)
                        for p in files)):
                    sentences = self._import_audio_files(src, dest, files, added)
                    annotation = _import_loose_reviews(src, dest, files, sentences)
                    if annotation is not None:
                        if in_place:
                            path = _sb().review_path(dest)
                            saved_review = (path, path.read_bytes() if path.is_file() else None)
                            _sb().write_review(dest, annotation, preserve_fields=True)
                        else:
                            _sb()._atomic_json(_sb()._relative(dest, "review_v2.json"), annotation)
                # Never hold a source lock while opening the destination or enumerating other batches.
                source_locks.close()
                if has_manifest and not in_place:
                    for row in self._manifest(dest).get("sentences") or ():
                        if isinstance(row, dict):
                            for key in _sb()._FILE_FIELDS:
                                if row.get(key):
                                    _sb()._relative(dest, row[key])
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
                        _sb()._restore_changed_metadata(*saved_review)
                else:
                    shutil.rmtree(dest)
                raise

    def _copy_imported_batch(self, src, dest):
        # Preserve episode directories, masters and annotation filenames. Never follow links.
        json_files = []
        for directory, subdirs, names in _sb().os.walk(src):
            base = Path(directory)
            subdirs[:] = [n for n in subdirs if not _sb()._linked(base / n)
                          and base / n not in {dest, self.output_root}]
            for name in names:
                path = base / name
                if _sb()._linked(path) or not path.is_file():
                    continue
                rel = path.relative_to(src)
                out = _sb()._relative(dest, rel)
                if path.suffix.lower() == ".json":
                    json_files.append((path, out))
                elif path.suffix.lower() in _sb().AUDIO_EXTENSIONS | _sb().VIDEO_EXTENSIONS | {".txt", ".lab", ".srt"}:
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
            if key in _sb()._FILE_FIELDS and absolute.is_relative_to(directory):
                return absolute.relative_to(directory).as_posix()
            return str(absolute)

        for path, out in json_files:
            out.parent.mkdir(parents=True, exist_ok=True)
            with path.open(encoding="utf-8-sig") as stream:
                _sb()._atomic_json(out, relocate(json.load(stream), directory=out.parent))
        annotation = _sb().existing_review_path(src)
        if annotation.is_file() and annotation.parent != src:
            _sb()._atomic_json(_sb()._relative(dest, "review_v2.json"), relocate(_sb()._read_dict(_sb()._plain_path(annotation))))

    def _import_audio_files(self, src, dest, files, added):
        sentences, speakers = [], {}
        for source in files:
            relative = source.relative_to(src)
            label = "" if source.parent == src else source.parent.name
            target = _sb()._relative(dest, relative.with_suffix(".wav"))
            pcm = source.suffix.lower() == ".wav" and _sb()._pcm_format(source)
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
                                          capture_output=True, creationflags=_sb()._NO_WINDOW)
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
        _sb()._atomic_json(manifest, {"mode": "imported", "accepted_count": len(sentences), "rejected_count": 0,
                                "speakers": list(speakers.values()), "sentences": sentences})
        added.append(manifest)
        return sentences

    def prewarm_batches(self):
        self.batches()

    def _cluster_summary(self, batch):
        result = []
        for path in sorted(batch.rglob("cluster_report.json")):
            _sb()._relative(batch, path.relative_to(batch))
            if path.stat().st_size > 8 * 1024 * 1024:
                with path.open(encoding="utf-8") as stream:
                    head = stream.read(65536)
                count = re.search(r'"cluster_count"\s*:\s*(\d+)', head)
                target = re.search(r'"target_cluster_id"\s*:\s*(\d+)', head)
                total, target_id = int(count[1]) if count else None, int(target[1]) if target else None
            else:
                try:
                    report = _sb()._read_dict(path)
                except (OSError, ValueError):
                    continue
                total = report.get("cluster_count")
                target_id = next((c.get("cluster_id") for c in report.get("clusters", []) if c.get("is_target")),
                                 report.get("target_cluster_id"))
            result.append({"episode": path.parent.relative_to(batch).as_posix(), "cluster_count": total, "target_cluster_id": target_id})
        return result

    @staticmethod
    def _read_manifest(batch):
        _sb()._relative(batch, manifest_path(batch).name)
        try:
            return _sb().load_batch_manifest(batch)
        except FileNotFoundError as exc:
            raise _sb().ResourceNotFoundError(str(exc)) from exc

    def _manifest(self, batch):
        with self.batch_lock, _batch_access(batch):
            self._flush_stt_batch(batch)
            return self._read_manifest(batch)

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
            duration = _sb()._stem_duration(stem, stem.stat().st_mtime_ns)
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
            annotation = _sb().read_review(batch, manifest=manifest)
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
                    "structure_revision": _sb()._structure_signature(manifest),
                    "seed_revision": annotation.get("seed_revision", 0),
                    "seed_overrides": dict(seed_overrides), "batch_completed": batch_completed,
                    "regroup_pending": regroup_pending,
                    "undo_depth": len(stack), "structure_undo_ids": [entry.op_id for entry in stack],
                    "default_speaker_name": str(manifest.get("speaker") or manifest.get("target_name") or "target"),
                    "seeds_root": str((self.install_root / "seeds").resolve()),
                    "batch_has_video": any(segment["has_video_source"] for segment in segments),
                    "review_path": str(_sb().review_path(batch)), "segments": segments, "speakers": list(speakers.values()),
                    "cluster_summary": self._cluster_summary(batch), "languages": sorted(languages)}

    def save_review(self, identifier, data):
        with self._locked_batch(identifier) as batch:
            self._ensure_batch_editable(batch, ordinal_write=True)
            manifest = self._manifest(batch)
            existing_annotation = _sb().read_review(batch)
            current_revision = existing_annotation.get("revision", 0)
            if "base_revision" in data:
                base_revision = data["base_revision"]
                if type(base_revision) is not int:
                    raise ValueError("base_revision 必须为整数")
                if base_revision != current_revision:
                    raise _sb().ReviewConflictError(current_revision)
            raw = _sb()._object(data.get("reviews"), "reviews")
            reviews = _desktop_annotation({"reviews": raw})["reviews"]
            reviewable_rows = _reviewable_segments(batch, manifest) if manifest is not None else []
            if raw:
                rows = {str(i): (i, row, clip) for i, row, clip, _ in reviewable_rows}
                for key, item in raw.items():
                    if (isinstance(item, dict) and "audio_rel" in item
                            and (key not in rows or not _sb()._same_audio_rel(item["audio_rel"], _row_audio(rows[key][1])))):
                        raise _sb().ReviewConflictError(current_revision, "片段路径已变化，请刷新后再试")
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
            _sb()._preserve_auto_stt(reviews, existing_reviews, manual_raw)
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
                    _sb()._clear_stt_pending(row)
                    cleared = True
            if cleared:
                saved = self._save_segment_edit(batch, _sb()._snapshot_batch_metadata(batch), manifest, payload,
                                                preserve_fields=True, manual=manual)
            else:
                saved = _sb().write_review(batch, payload, preserve_fields=True, expected_revision=current_revision)
                if manifest is not None:
                    self._remap_stt(batch, manifest["sentences"], None, payload, manual)
                _sb().sync_reviews(self.install_root / 'logs', batch, manifest, reviews)
            return {"ok": True, "review_revision": payload["revision"], "path": str(saved), "count": len(reviews),
                    "auto_seed_ordinals": sorted(auto_seed_ordinals)}

    def save_seeds(self, identifier, data):
        updates = _sb()._object(data.get("seed_overrides"), "seed_overrides")
        audio_file = data.get("audio_file")
        if audio_file is not None and not isinstance(audio_file, str):
            raise ValueError("audio_file 必须为字符串")
        with self._locked_batch(identifier) as batch:
            self._ensure_batch_editable(batch, ordinal_write=True)
            manifest = self._manifest(batch)
            rows = _reviewable_segments(batch, manifest) if manifest is not None else []
            valid = {i: relative for i, _, _, relative in rows}
            expected = PureWindowsPath(batch, audio_file) if audio_file else None
            annotation = _sb().read_review(batch, manifest=manifest)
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
            _sb().write_review(batch, annotation, manifest=manifest, bump_review_revision=False)
            return {"ok": True, "seed_overrides": overrides, "seed_revision": annotation["seed_revision"],
                    "auto_seed_ordinals": sorted(auto_seed_ordinals)}
