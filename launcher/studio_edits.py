"""Media slicing, speaker and segment edits, crash recovery and undo."""
from __future__ import annotations

import array
import base64
import copy
from collections import defaultdict, deque
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import lru_cache, partial
import hashlib
import io
import json
import logging
import math
from pathlib import Path, PureWindowsPath
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Callable
import uuid
import wave

from launcher import corpus_worker, review_store
from launcher.audio_export import (
    _edit_intervals, _partial_keeps_orig, stt_edit_signature as _stt_edit_signature, video_start_offset,
)
from launcher.corpus_worker import _row_speaker as _speaker, validate_annotation_audio
from launcher.media_probe import probe_media_streams, resolve_ffprobe, select_default_audio_stream, win_cli_path
from launcher.training_material import aligned_words, LABELS, partial_intervals
from launcher.studio_batches import (
    _batch_access, _finite_number, _is_remaining_sentence, _manifest_output_path, _reviewable_segments, _row_audio, _sb,
    _speaker_labels, _video_path,
)
from launcher.studio_transcription import _clear_stt_pending, _mark_stt_pending


_EDIT_SUFFIXES = re.compile(r"(?:_(?:[pm]\d+|cut|merge|edit|meta|old)_[0-9a-f]{6})+$", re.I)
_UNSET_OP_ID = object()
_VIDEO_SLICE_ENCODERS = (
    ("h264_nvenc", "video/mp4", ".mp4", ["-c:v", "h264_nvenc", "-preset", "p1", "-cq", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]),
    ("h264_mf", "video/mp4", ".mp4", ["-c:v", "h264_mf", "-b:v", "1800k", "-pix_fmt", "nv12", "-movflags", "+faststart"]),
    ("libx264", "video/mp4", ".mp4", ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]),
    ("libvpx", "video/webm", ".webm", ["-c:v", "libvpx", "-b:v", "1200k", "-deadline", "realtime", "-cpu-used", "8", "-pix_fmt", "yuv420p"]),
)


def _edit_target_speaker(manifest, value):
    label = str(value or "").strip()
    if (not manifest.get("speakers") or label in {"", "其他人物", "_minor_speakers", "_excluded"}
            or label not in _speaker_labels(manifest)):
        raise ValueError("请先切换到一个具体角色后再收录片段")
    return label


def _update_speaker_totals(speaker, members):
    speaker["accepted_count"] = len(members)
    speaker["total_duration"] = round(sum(float(r["end"]) - float(r["start"]) for r in members), 3)


def _set_speaker(row, label):
    row["speaker_label"] = label
    if not isinstance(row.get("diagnostics"), dict):
        row["diagnostics"] = {}
    row["diagnostics"]["speaker_label"] = label


def _remaining_destination(batch: Path, dst: Path, old: Path, key: str) -> Path | None:
    folder = {"audio_file": "audio", "text_file": "text"}.get(key)
    parts = old.relative_to(batch).parts
    if folder and len(parts) == 3 and parts[1].casefold() == f"remaining_{folder}":
        return dst / parts[0] / folder / parts[2]
    return None


def _checked_batch_root(batch_dir):
    if _sb()._linked(Path(batch_dir)):
        raise ValueError("批次路径包含链接")
    return Path(batch_dir).resolve(strict=True)


def _manifest_root(batch_dir):
    root = _checked_batch_root(batch_dir)
    return root, _manifest_output_path(root)


def _clean_speaker_label(value: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", str(value or "").strip()).strip(" .")


def _rename_intermediate(src):
    # A stable name makes the first half of a Windows case-only rename reversible after a crash.
    token = hashlib.sha256(src.name.casefold().encode("utf-8")).hexdigest()[:24]
    return src.with_name(f".speaker_rename_{token}")


def _rename_speaker_directory(src: Path, dst: Path) -> None:
    # On NTFS the two spellings can name the same directory, even during undo.
    if dst.exists():
        if not src.samefile(dst):
            raise ValueError("新人物目录已存在，请使用其他名称")
    elif src.name.casefold() != dst.name.casefold():
        src.rename(dst)
        return
    temporary = _rename_intermediate(src)
    if _sb().os.path.lexists(temporary):
        raise FileExistsError(f"人物改名暂存目录已存在：{temporary}")
    src.rename(temporary)
    try:
        temporary.rename(dst)
    except Exception:
        temporary.rename(src)
        raise


@dataclass
class _SpeakerCommit:
    """Share one pre-edit snapshot between the disk journal and the in-memory undo entry."""
    manifest: dict
    annotation: dict
    entry: _BatchUndoEntry
    save: Callable
    moved_pending: list = field(default_factory=list)

    def __call__(self, _output, updated):
        reviews = self.annotation.setdefault("reviews", {})
        for index, (old, new) in enumerate(zip(self.manifest["sentences"], updated["sentences"]), 1):
            if not isinstance(old, dict) or old.get("audio_file") == new.get("audio_file"):
                continue
            old_rel = str(old["audio_file"]).replace("\\", "/")
            new_rel = str(new["audio_file"]).replace("\\", "/")
            self.entry.audio_after[index] = new_rel
            review = reviews.get(str(index))
            name = Path(new_rel).name
            if isinstance(review, dict) and review.get("filename") == Path(old_rel).name:
                review["filename"] = name
            if isinstance(review, dict):
                review["audio_rel"] = new_rel
            if new.get("stt_pending") and not new.get("stt_task_id"):
                self.moved_pending.append((index, new))
        self.save(updated, self.annotation, preserve_fields=True)


def _speaker_snapshot(batch, commit):
    if isinstance(commit, _SpeakerCommit):
        return commit.entry.metadata_snapshots
    return _snapshot_batch_metadata(batch)


def apply_speaker_rename_manifest(batch_dir: Path, manifest: dict, old_label: str, new_label: str,
                                  *, out_moves: list[tuple[Path, Path]] | None = None, commit=None) -> dict:
    root = _checked_batch_root(batch_dir)
    with _batch_access(root):
        output = _manifest_output_path(root)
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
        for speaker in updated.get("speakers") or ():
            if _speaker(speaker) != old_label:
                continue
            speaker["speaker_label"] = label
            if not speaker.get("rel_dir"):
                continue
            src = _sb()._relative(root, speaker["rel_dir"])
            dst = _sb()._relative(root, (src.parent / label).relative_to(root))
            if src.is_dir() and src.name != dst.name:
                if dst.exists() and not src.samefile(dst):
                    raise ValueError("新人物目录已存在，请使用其他名称")
                moves.append((src, dst))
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
            for key in _sb()._FILE_FIELDS:
                value = str(row.get(key) or "").replace("\\", "/")
                for before, after in prefixes.items():
                    if value.startswith(before):
                        row[key] = after + value[len(before):]
                        break
        metadata = _speaker_snapshot(root, commit)
        with _edit_transaction(root, "speaker_rename", metadata, moved=moves):
            for src, dst in moves:
                _sb()._rename_speaker_directory(src, dst)
            (commit or _sb()._atomic_json)(output, updated)
        if out_moves is not None:
            out_moves.extend(moves)
        return updated


def _transfer_destination(root, candidate, suffix, reserved):
    new = _sb()._relative(root, candidate.relative_to(root))
    number = 0
    # Reserve names in memory before publishing the complete move list.
    while new in reserved or new.exists():
        number += 1
        name = f"{candidate.stem}_{suffix}_{number}{candidate.suffix}"
        new = _sb()._relative(root, candidate.with_name(name).relative_to(root))
    reserved.add(new)
    return new


def _transfer_files(destinations, shared):
    for old, new in destinations.items():
        new.parent.mkdir(parents=True, exist_ok=True)
        if old in shared:
            with new.open("xb") as output, old.open("rb") as source:
                shutil.copyfileobj(source, output)
        else:
            old.rename(new)


def _trash_destination(root, file, suffix):
    target = _sb()._relative(root, Path("_edit_trash") / file.relative_to(root))
    return _edit_destination(target, suffix) if target.exists() else target


def _move_to_trash(moves):
    for before, after in moves:
        after.parent.mkdir(parents=True, exist_ok=True)
        _sb().os.replace(before, after)


def _episode_cleanup_plan(root, source, remove_metadata, transferred=()):
    stale = {"manifest.json", "manifest.csv", "transcript.srt", "stage_audit.json"}
    trash = root / "_edit_trash"
    moves, directories = [], []
    if source.is_relative_to(trash):
        return moves, directories
    # Prune junctions before descending (followlinks=False alone misses older Windows junctions).
    for parent, children, files in _sb().os.walk(source):
        directory = Path(parent)
        children[:] = [name for name in children if directory / name != trash and not _sb()._linked(directory / name)]
        if root in directory.parents:
            directories.append(directory)
        if remove_metadata:
            for name in stale.intersection(files):
                file = directory / name
                if file not in transferred and not _sb()._linked(file) and file.is_file():
                    moves.append((file, _trash_destination(root, file, "meta")))
    return moves, directories


def _clean_episode_metadata(root, source, remove_metadata):
    moves, directories = _episode_cleanup_plan(root, source, remove_metadata)
    _move_to_trash(moves)
    _prune_transfer_dirs(directories)
    return moves


def apply_speaker_merge_manifest(batch_dir: Path, manifest: dict, source_label: str, target_label: str,
                                 *, out_moves: list[tuple[Path, Path]] | None = None, out_copies=None, commit=None) -> dict:
    root = _checked_batch_root(batch_dir)
    with _batch_access(root):
        output = _manifest_output_path(root)
        labels = _speaker_labels(manifest)
        if not source_label or not target_label or source_label == target_label or not {source_label, target_label} <= labels:
            raise ValueError("请选择两个不同的已有人物")
        updated = copy.deepcopy(manifest)
        speakers = [s for s in updated.get("speakers") or () if isinstance(s, dict)]
        entries = {_speaker(s): s for s in speakers}
        source, target = entries.get(source_label, {}), entries.get(target_label, {})
        src = _sb()._relative(root, source["rel_dir"]) if source.get("rel_dir") else None
        dst = _sb()._relative(root, target["rel_dir"]) if target.get("rel_dir") else None
        move = src and dst and src != dst and src not in dst.parents and dst not in src.parents
        shared = {root / str(row[key]).replace("\\", "/") for row in updated.get("sentences") or ()
                  if isinstance(row, dict) and _speaker(row) != source_label for key in _sb()._FILE_FIELDS if row.get(key)}
        transferred, reserved = {}, set()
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
            for key in _sb()._FILE_FIELDS:
                if not row.get(key):
                    continue
                old = _sb()._relative(root, row[key])
                if src not in old.parents:
                    continue
                if old not in transferred and old.is_file():
                    candidate = dst / old.relative_to(src)
                    transferred[old] = _transfer_destination(root, candidate, "merged", reserved)
                if old in transferred:
                    row[key] = transferred[old].relative_to(root).as_posix()
        moved = [(old, new) for old, new in transferred.items() if old not in shared]
        copied = [new for old, new in transferred.items() if old in shared]
        trashed, directories = [], []
        if move and src.is_dir():
            prefix = src.relative_to(root).as_posix() + "/"
            referenced = any(str(row.get(k) or "").replace("\\", "/").removeprefix("./").startswith(prefix)
                             for row in updated.get("sentences") or () if isinstance(row, dict)
                             for k in _sb()._FILE_FIELDS)
            trashed, directories = _episode_cleanup_plan(root, src, bool(transferred) and not referenced, transferred)
        snapshot = _speaker_snapshot(root, commit)
        with _edit_transaction(root, "speaker_merge", snapshot, created=copied, moved=moved + trashed):
            _transfer_files(transferred, shared)
            if source and target:
                target["accepted_count"] = int(target.get("accepted_count", 0)) + int(source.get("accepted_count", 0))
                target["total_duration"] = round(float(target.get("total_duration", 0)) + float(source.get("total_duration", 0)), 3)
                seeds, seen = [], set()
                for seed in list(target.get("top_seeds") or ()) + list(source.get("top_seeds") or ()):
                    if not isinstance(seed, dict) or not seed.get("audio_file"):
                        continue
                    try:
                        path = _sb()._relative(root, seed["audio_file"])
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
            (commit or _sb()._atomic_json)(output, updated)
            _move_to_trash(trashed)
        _prune_transfer_dirs(directories)
        if out_moves is not None:
            out_moves.extend(moved + trashed)
        if out_copies is not None:
            out_copies.extend(copied)
        return updated


def _pcm_peak(block, width):
    if not block:
        return 0.0
    if width == 1:
        return max(128 - min(block), max(block) - 128) / 128
    if _sb()._signed_pcm_max is not None and sys.byteorder == "little":
        return _sb()._signed_pcm_max(block, width) / (1 << (8 * width - 1))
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


def _edit_seconds(value):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("编辑位置必须是有限秒数")
    return float(value)


def _snapshot_batch_metadata(batch: Path) -> list[tuple[Path, bytes | None]]:
    current = _sb().review_path(batch)
    legacy = _sb()._relative(batch, "review_v2.json")
    if not current.exists():
        legacy = _sb().existing_review_path(batch)
    paths = (_manifest_output_path(batch), legacy, current)
    if any(_sb()._linked(path) for path in paths):
        raise ValueError("批次清单或标注文件不能是符号链接")
    return [(path, path.read_bytes() if path.is_file() else None) for path in paths]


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
        with _sb().os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            _sb().os.fsync(stream.fileno())
        _sb().os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _restore_changed_metadata(path, content):
    # A locked target can reject a write without changing the previous file.
    if (path.read_bytes() if path.is_file() else None) != content:
        _restore_metadata_file(path, content)


_EDIT_ACTIONS = {"split", "merge", "create", "excise", "reassign", "speaker_rename", "speaker_merge", "undo"}
_edit_transactions = threading.local()


def _missing_transfer_dirs(batch, targets):
    directories = set()
    for target in targets:
        for parent in target.parents:
            if parent == batch or parent in directories or parent.exists():
                break
            directories.add(parent)
    return directories


def _undo_backup(stage):
    # Keep even the short-lived post-commit cleanup outside the exported batch.
    suffix = stage.name.removeprefix("_undo_stage_")
    return _sb().review_path(stage.parent).with_suffix(f".undo_recovery_{suffix}")


def _edit_wal(batch, action, metadata, created, moved, directories, stage, staged, undo_action):
    def relative(path):
        return path.relative_to(batch).as_posix()

    (manifest, raw), (legacy, old), (annotation, current) = metadata
    record = {
        "schema": 1, "action": action, "manifest_rel": relative(manifest),
        "annotation_kind": "primary", "legacy_kind": "batch_v2",
        "created_files": [relative(path) for path in created],
        "moved_paths": [[relative(before), relative(after)] for before, after in moved],
        "transfer_dirs": sorted(relative(directory) for directory in directories),
        "undo_action": undo_action, "undo_stage_rel": relative(stage) if stage else "",
        "undo_staged_files": [[relative(original), relative(saved)] for original, saved in staged],
    }
    if legacy != batch / "review_v2.json":
        record.update(legacy_kind="annotations_file", legacy_name=legacy.name)
    if _wal_review_paths(batch, record) != (annotation, legacy):
        raise ValueError("编辑恢复记录与批次标注路径不符")
    for key, content in (("manifest", raw), ("annotation", current), ("legacy", old)):
        record[key + "_existed"] = content is not None
        record[key + "_b64"] = base64.b64encode(content or b"").decode("ascii")
    return record


def _wal_review_paths(batch, record):
    annotation = _sb().review_path(batch)
    root = annotation.parent
    if _sb()._linked(root) or _sb()._linked(annotation):
        raise ValueError("编辑恢复记录中的标注路径无效")
    if "annotation_path" in record or "legacy_path" in record:
        # Old journals are only valid at their original location. Never follow a stored absolute path.
        if (record.get("annotation_path") != str(annotation) or not isinstance(record.get("legacy_path"), str)
                or record.keys() & {"annotation_kind", "legacy_kind", "legacy_name"}):
            raise ValueError("编辑恢复记录中的标注路径无效")
        legacy = Path(record["legacy_path"])
        if legacy == batch / "review_v2.json":
            kind, name = "batch_v2", None
        elif legacy.parent == root:
            kind, name = "annotations_file", legacy.name
        else:
            raise ValueError("编辑恢复记录中的旧标注路径无效")
    else:
        if record.get("annotation_kind") != "primary":
            raise ValueError("编辑恢复记录中的标注类型无效")
        kind, name = record.get("legacy_kind"), record.get("legacy_name")
    if kind == "batch_v2" and name is None:
        return annotation, _sb()._relative(batch, "review_v2.json")
    if (kind == "annotations_file" and isinstance(name, str)
            and re.fullmatch(re.escape(batch.name) + r"(?:\.[0-9a-f]{16})?\.json", name)
            and root / name != annotation):
        return annotation, _sb()._relative(root, name)
    raise ValueError("编辑恢复记录中的旧标注路径无效")


def _wal_metadata(batch, record):
    # Only the two manifest names and this batch's own review files can be restored.
    if record.get("manifest_rel") not in ("batch_manifest.json", "manifest.json"):
        raise ValueError("编辑恢复记录中的清单路径无效")
    manifest = _sb()._relative(batch, record["manifest_rel"])
    annotation, legacy = _wal_review_paths(batch, record)
    metadata = []
    for key, path in (("manifest", manifest), ("annotation", annotation), ("legacy", legacy)):
        existed, encoded = record.get(key + "_existed"), record.get(key + "_b64")
        if type(existed) is not bool or not isinstance(encoded, str) or (not existed and encoded):
            raise ValueError(f"编辑恢复记录中的文件快照无效：{key}")
        metadata.append((path, base64.b64decode(encoded, validate=True) if existed else None))
    return metadata


def _wal_paths(batch, record):
    def path(value):
        if not isinstance(value, str) or value.strip() != value:
            raise ValueError("编辑恢复记录中的相对路径无效")
        return _sb()._relative(batch, value)

    def pairs(key):
        result = []
        for item in _sb()._list(record.get(key), key):
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError(f"编辑恢复记录中的文件移动路径无效：{key}")
            result.append((path(item[0]), path(item[1])))
        return result

    created = [path(value) for value in _sb()._list(record.get("created_files"), "created_files")]
    moved = pairs("moved_paths")
    directories = [path(value) for value in _sb()._list(record.get("transfer_dirs"), "transfer_dirs")]
    staged = pairs("undo_staged_files")
    stage = backup = None
    if record["action"] == "undo":
        stage = path(record.get("undo_stage_rel"))
        if (stage.parent != batch or not re.fullmatch(r"_undo_stage_[\w-]+", stage.name)
                or any(saved.parent != stage or not saved.name.isdecimal() for _, saved in staged)):
            raise ValueError("编辑恢复记录中的撤销暂存路径无效")
        backup = _undo_backup(stage)
        if _sb()._linked(backup):
            raise ValueError("撤销备份目录不能是链接")
        for _, saved in staged:
            _sb()._relative(backup, saved.name)
    elif staged or record.get("undo_stage_rel"):
        raise ValueError("非撤销操作含有暂存文件")
    rename = record["action"] == "speaker_rename" or (
        record["action"] == "undo" and record.get("undo_action") == "speaker_rename")
    if rename:
        for before, after in moved:
            if before.parent != after.parent:
                raise ValueError("编辑恢复记录中的人物改名路径无效")
            if before.name.casefold() == after.name.casefold():
                path(_rename_intermediate(before).relative_to(batch).as_posix())
    return created, moved, directories, stage, backup, staged, rename


def _restore_move(before, after, rename):
    if rename and before.name.casefold() == after.name.casefold():
        temporary = _rename_intermediate(before)
        if temporary.exists():
            if before.exists() or after.exists():
                raise FileExistsError(f"人物改名暂存目录冲突：{temporary}")
            _sb()._rename_speaker_directory(temporary, before)
            return
        if before.exists() and after.exists() and before.samefile(after):
            # A case-insensitive lookup succeeds for both spellings on Windows.
            if not any(child.name == before.name for child in before.parent.iterdir()):
                _sb()._rename_speaker_directory(after, before)
            return
    if before.exists():
        if after.exists():
            raise FileExistsError(f"无法恢复编辑，原位置已有同名文件：{before}")
        return
    if not after.exists():
        raise FileNotFoundError(f"无法恢复编辑，缺少待还原的文件：{after}")
    before.parent.mkdir(parents=True, exist_ok=True)
    if rename:
        _sb()._rename_speaker_directory(after, before)
    else:
        _sb().os.replace(after, before)


def _restore_undo_files(staged, backup):
    for original, saved in staged:
        copy = backup / saved.name
        if original.exists():
            if saved.exists():
                raise FileExistsError(f"无法恢复撤销，原位置已有同名文件：{original}")
        else:
            source = saved if saved.exists() else copy
            if not source.is_file():
                raise FileNotFoundError(f"无法恢复撤销，暂存音频丢失：{original}")
            original.parent.mkdir(parents=True, exist_ok=True)
            _sb().os.replace(source, original)
        copy.unlink(missing_ok=True)


def _rollback_edit_wal(batch, record, *, keep_annotation=False):
    if (not isinstance(record, dict) or type(record.get("schema")) is not int or record["schema"] != 1
            or not isinstance(record.get("action"), str) or record["action"] not in _EDIT_ACTIONS):
        raise ValueError("编辑恢复记录格式或版本无效")
    # Validate the entire journal, including snapshots and backup paths, before the first mutation.
    metadata = _wal_metadata(batch, record)
    created, moved, directories, stage, backup, staged, rename = _wal_paths(batch, record)
    if stage:
        _restore_undo_files(staged, backup)
    for before, after in reversed(moved):
        _restore_move(before, after, rename)
    restored = {before for before, _ in moved} | {original for original, _ in staged}
    for path in created:
        if path not in restored:
            path.unlink(missing_ok=True)
    if keep_annotation:
        metadata = metadata[:1]
    for path, content in metadata:
        _restore_changed_metadata(path, content)
    if stage:
        directories.extend((stage, backup))
    for directory in sorted(directories, key=lambda item: len(item.parts), reverse=True):
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()
    review_store.remove_edit_wal(batch)


def recover_pending_edit_wal(batch: Path) -> bool:
    """Restore an interrupted edit before opening a batch. A failed replay keeps its journal."""
    batch = Path(batch)
    path = review_store.edit_wal_path(batch)
    if not path.is_file():
        return False
    if _sb()._linked(batch) or _sb()._linked(path.parent):
        raise ValueError("编辑恢复目录不能包含符号链接或目录连接")
    batch = batch.resolve(strict=True)
    with _sb().batch_file_lock(batch):
        if not path.is_file():  # A concurrent opener may already have completed recovery.
            return False
        if _sb()._linked(path):
            raise ValueError("编辑恢复记录不能是符号链接")
        try:
            record = _sb()._read_dict(path)
            _rollback_edit_wal(batch, record)
        except (OSError, ValueError):
            logging.getLogger(__name__).exception("批次 %s 的编辑恢复失败，已保留恢复记录：%s", batch, path)
            raise
        logging.getLogger(__name__).warning("已恢复批次 %s 中断的结构编辑：%s", batch, record["action"])
        return True


@contextmanager
def _edit_transaction(batch, action, metadata, *, created=(), moved=(), stage=None, staged=(), undo_action=""):
    """Publish the full write set before creating, transferring or replacing any batch file."""
    directories = _missing_transfer_dirs(batch, [*created, *(after for _, after in moved)])
    if stage is not None:
        if _sb().os.path.lexists(stage) or _sb().os.path.lexists(_undo_backup(stage)):
            raise FileExistsError("撤销暂存目录已存在")
        # An earlier operation may be undone after a user has replaced a directory with a junction.
        for pair in (*staged, *moved):
            for path in pair:
                _sb()._relative(batch, path.relative_to(batch))
    if action == "speaker_rename" or undo_action == "speaker_rename":
        for before, after in moved:
            if (before.name.casefold() == after.name.casefold()
                    and _sb().os.path.lexists(_rename_intermediate(before))):
                raise FileExistsError("人物改名暂存目录已存在")
    record = _edit_wal(batch, action, metadata, created, moved, directories, stage, staged, undo_action)

    def rollback_edit(_kind, error, _traceback):
        # A failed revision comparison did not write the newer annotation.
        _rollback_edit_wal(batch, record, keep_annotation=isinstance(error, _sb().ReviewConflictError))

    with _batch_access(batch), ExitStack() as rollback:
        review_store.write_edit_wal(batch, record)
        rollback.push(rollback_edit)
        active = _edit_transactions.__dict__.setdefault("callbacks", {})
        post_commit = active[batch] = []
        try:
            yield directories
        finally:
            del active[batch]
        review_store.remove_edit_wal(batch)
        rollback.pop_all()
        # Keep the batch locked until surviving STT jobs match the committed ordinals.
        for callback in post_commit:
            callback()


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
        raise _sb().ReviewConflictError(revision, "批次片段结构已变化，请刷新后再试")
    rows = manifest.get("sentences") or ()

    def check(ordinal, expected):
        if (type(ordinal) is not int or not 1 <= ordinal <= len(rows)
                or not _same_audio_rel(expected, _row_audio(rows[ordinal - 1]))):
            raise _sb().ReviewConflictError(revision, "片段路径已变化，请刷新后再试")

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
            raise _sb().ReviewConflictError(revision, "片段路径已变化，请刷新后再试")


def _undo_speaker_row(original, current, *, reassign=False):
    """Restore only the fields changed by speaker operations, retaining later STT data."""
    restored = dict(current)
    fields = (*_sb()._FILE_FIELDS, "speaker_label", "speaker_kind")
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
            and (not original.get("label") or original["label"] in _sb()._REASSIGN_LABELS)):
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
    recovery = _undo_backup(stage)
    recovery.mkdir()
    rollback.callback(_prune_transfer_dirs, {recovery})

    def restore(staged, saved):
        if staged.exists():
            saved.unlink()
        else:
            stage.mkdir(exist_ok=True)
            _sb().os.replace(saved, staged)

    for staged in staged_files:
        saved = recovery / staged.name
        try:
            _sb().os.link(staged, saved)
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
        if not _sb().os.path.lexists(path):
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


def _source_trash_plan(batch, sources, sentences):
    remaining = {Path(src.context["stem_path"]) for src in sources if src.context["available"]}
    for row in sentences:
        if isinstance(row, dict) and isinstance(row.get("audio_file"), str) and row["audio_file"]:
            try:
                remaining.add((batch / row["audio_file"]).resolve())
            except (ValueError, OSError, RuntimeError):
                continue
    # A shared WAV may be selected more than once. Move it only after its last reference is gone.
    return [(clip, _trash_destination(batch, clip, "old")) for clip in dict.fromkeys(src.clip for src in sources)
            if clip not in remaining]


def _trash_edit_sources(batch, sources, sentences):
    moves = _source_trash_plan(batch, sources, sentences)
    _move_to_trash(moves)
    return moves


def _replacement_trash(batch, manifest, sources):
    selected = {src.ordinal for src in sources}
    remaining = (row for i, row in enumerate(manifest["sentences"], 1) if i not in selected)
    return _source_trash_plan(batch, sources, remaining)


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
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=_sb()._NO_WINDOW) as process:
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


class StudioEditsMixin:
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
            ffmpeg = _sb().os.environ.get("VOICE_EXTRACT_FFMPEG")
            if not ffmpeg or not Path(ffmpeg).is_file():
                ffmpeg = self._installed_audio_tool("ffmpeg.exe")
            probe = _sb().os.environ.get("VOICE_EXTRACT_FFPROBE")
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
        decoded = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_sb()._NO_WINDOW)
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
            result = subprocess.run(command, capture_output=True, creationflags=_sb()._NO_WINDOW)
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
            with _sb().os.fdopen(descriptor, "wb") as stream, wave.open(stream, "wb") as wav:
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
            _sb().os.replace(name, output)
            return frames / rate
        finally:
            Path(name).unlink(missing_ok=True)

    def get_media_slice_wav(self, audio_path, start: float, end: float) -> bytes:
        path = _sb().media_path(audio_path)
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
                                            timeout=30, creationflags=_sb()._NO_WINDOW)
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
        path = _sb().media_path(audio_path)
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

    def _edit_metadata(self, batch, data, ordinals=None, *, preserve_fields=False):
        if self.shutdown_requested.is_set():
            raise _sb().BusyError("工作室正在关闭")
        self._ensure_batch_editable(batch, structural=True)
        manifest = self._read_manifest(batch)
        annotation = _sb().read_review(batch, preserve_fields=preserve_fields)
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
            _sb()._relative(batch, relative)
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
        with _batch_access(batch), ExitStack() as rollback:
            manifest_path, previous = meta_snap[0]
            _sb()._atomic_json(manifest_path, updated)
            rollback.callback(_restore_changed_metadata, manifest_path, previous)
            annotation.update(version="2.0", batch_id=batch.name, updated_at=time.time())
            saved = _sb().write_review(batch, annotation, preserve_fields=preserve_fields, manifest=updated,
                                       expected_revision=annotation.get("revision", 0))
            # A failed version check has not written the annotation and must not roll it back.
            rollback.callback(_restore_changed_metadata, saved, dict(meta_snap)[saved])
            self._invalidate_batch_cache(batch)
            rollback.pop_all()
        post_commit = getattr(_edit_transactions, "callbacks", {}).get(batch)
        remap = partial(self._remap_stt, batch, updated["sentences"], mapping, annotation, manual)
        if post_commit is None:
            remap()
        else:
            post_commit.append(remap)
        return saved

    def _invalidate_batch_cache(self, batch):
        _sb().sync_reviews(self.install_root / 'logs', batch)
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
                raise _sb().ReviewConflictError(_sb().read_review(batch).get("revision", 0), "撤销记录已变化，请刷新后再试")
            if not stack:
                raise ValueError("当前没有可撤销的片段修改")
            entry = stack[-1]
            current = self._manifest(batch)
            latest = _sb().read_review(batch, preserve_fields=True)
            if entry.post_structure_revision and _structure_signature(current) != entry.post_structure_revision:
                raise _sb().ReviewConflictError(latest.get("revision", 0), "批次片段结构已被其他窗口修改，无法安全撤销，请刷新后再试")
            validate_annotation_audio(current, latest)
            metadata = _snapshot_batch_metadata(batch)
            stage = batch / f"_undo_stage_{uuid.uuid4().hex}"
            staged = [(created, stage / str(index)) for index, created in enumerate(reversed(entry.created_files))
                      if created.exists()]
            moves = [(after, before) for before, after in reversed(entry.moved_paths)]
            rename = entry.action == "speaker_rename"
            for source, target in moves:
                if not source.exists():
                    raise ValueError(f"无法撤销，缺少待恢复的文件：{source.name}")
                if _sb().os.path.lexists(target) and not (rename and source.samefile(target)):
                    raise ValueError(f"无法撤销，原位置已有同名文件：{target.name}")

            with _edit_transaction(batch, "undo", metadata, moved=moves, stage=stage, staged=staged,
                                   undo_action=entry.action), ExitStack() as rollback:
                self._active_stt_ordinals(batch, current, latest.get("reviews") or {})
                stage.mkdir()
                for original, saved in staged:
                    _sb().os.replace(original, saved)
                for source, target in moves:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    move = _sb()._rename_speaker_directory if rename else _sb().os.replace
                    move(source, target)
                (output, raw), (_, annotation), manifest, mapping = self._undo_metadata(
                    batch, entry, current, latest)
                _restore_changed_metadata(output, raw)
                # Undo restores the old content, but must not revive its revision.
                _sb().write_review(batch, annotation, preserve_fields=True, manifest=manifest,
                                   expected_revision=latest.get("revision", 0))
                recovery = _discard_undo_stage(stage, [saved for _, saved in staged], rollback)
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
        new_rows, edited_reviews = [], []
        meta_snap = _snapshot_batch_metadata(batch)
        created = [_edit_destination(first.clip, suffix) for suffix, *_ in edits]
        trashed = _replacement_trash(batch, manifest, sources)
        with _edit_transaction(batch, action, meta_snap, created=created, moved=trashed):
            for path, (_, start, end, intervals) in zip(created, edits):
                spans = [] if exclusions and not splitting else None
                duration = self._write_edit_audio(path, intervals, minimum=0.15 if len(sources) == 1 else 0.,
                                                  piece_spans=spans)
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
            _move_to_trash(trashed)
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
        raw = _sb()._list(data.get("ordinals"), "ordinals")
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
                    if label in _sb()._REASSIGN_LABELS or (not label and not src.row.get("accepted")):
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
        raw = _sb()._list(data.get("ordinals", [data.get("ordinal")]), "ordinals")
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
            dst = _sb()._relative(batch, target_rel) if target_rel else None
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
                    source_dirs[old_label] = _sb()._relative(batch, rel) if rel else None

            # A single clip or sidecar can also belong to an unselected sentence.
            transfers, still_used = {}, set()
            remaining_dst = dst if remaining_ordinals and dst and dst.is_dir() else None
            for i, row in enumerate(sentences, 1):
                if not isinstance(row, dict):
                    continue
                src = source_dirs.get(_speaker(row)) if i in selected else None
                can_move = src and dst and src != dst and src not in dst.parents and dst not in src.parents
                from_remaining = i in remaining_ordinals and remaining_dst is not None
                for key in _sb()._FILE_FIELDS:
                    if not row.get(key):
                        continue
                    old = (_sb()._relative(batch, row[key]) if can_move or from_remaining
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
            destinations, reserved = {}, set()
            for old, (candidate, fields) in transfers.items():
                new = _transfer_destination(batch, candidate, "reassigned", reserved)
                destinations[old] = new
                for row, key in fields:
                    row[key] = new.relative_to(batch).as_posix()

            empty_dirs = []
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
                if not review.get("label") or review["label"] in _sb()._REASSIGN_LABELS:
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
            remaining_dirs = [batch / s["rel_dir"] for s in kept_speakers if s.get("rel_dir")]
            moved = [(old, new) for old, new in destinations.items() if old not in still_used]
            copied = [new for old, new in destinations.items() if old in still_used]
            trashed_meta, directories = [], []
            for src in empty_dirs:
                if any(src == directory or src in directory.parents or directory in src.parents for directory in remaining_dirs):
                    continue
                if src.is_dir():
                    cleanup, folders = _episode_cleanup_plan(
                        batch, src, not any(src in path.parents for path in still_used), destinations)
                    trashed_meta.extend(cleanup)
                    directories.extend(folders)
            meta_snap = _snapshot_batch_metadata(batch)
            with _edit_transaction(batch, "reassign", meta_snap, created=copied,
                                   moved=moved + trashed_meta) as transfer_dirs:
                _transfer_files(destinations, still_used)
                self._save_segment_edit(batch, meta_snap, manifest, {**annotation, "reviews": reviews})
                _move_to_trash(trashed_meta)
            _prune_transfer_dirs(directories)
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
                    clip = _sb()._relative(batch, row["audio_file"])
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
                    target_dir = _sb()._relative(batch, target_rel) if target_rel else batch
                    source_rel = entries.get(_speaker(anchor.row), {}).get("rel_dir")
                    source_dir = _sb()._relative(batch, source_rel) if source_rel else None
                    if source_dir and anchor.clip.is_relative_to(source_dir):
                        directory = target_dir / anchor.clip.parent.relative_to(source_dir)
                    else:
                        directory = target_dir / "audio"
            if directory.name == "remaining_audio":
                directory = directory.parent / "audio"
            while True:
                filename = f"manual_{int(round(start * 100)):06d}_{uuid.uuid4().hex[:6]}.wav"
                dest = _sb()._relative(batch, (directory / filename).relative_to(batch))
                if not _sb().os.path.lexists(dest):
                    break
            meta_snap = _snapshot_batch_metadata(batch)
            with _edit_transaction(batch, "create", meta_snap, created=[dest]):
                dest.parent.mkdir(parents=True, exist_ok=True)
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
            self._record_batch_edit(batch, updated, _BatchUndoEntry("create", meta_snap, [dest], []))
            self._enqueue_stt(batch, [(created_ordinal, new_row)])
            return self._edit_result(identifier, created_ordinal=created_ordinal,
                                     anchor_ordinal=ordinal + int(ordinal >= created_ordinal),
                                     stt_queued=int(bool(new_row.get("stt_pending"))))

    create_segment_from_span = create_segment_from_context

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
            for interval in _sb()._list(data.get("intervals"), "intervals"):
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
            trashed = _replacement_trash(batch, manifest, sources)
            with _edit_transaction(batch, "excise", meta_snap, created=[dest], moved=trashed):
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
                _move_to_trash(trashed)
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
            snapshot = _snapshot_batch_metadata(batch)
            entry = _BatchUndoEntry(f"speaker_{action}", snapshot, [], [], audio_after={})
            commit = _SpeakerCommit(manifest, annotation, entry, partial(self._save_segment_edit, batch, snapshot))
            if action == "rename":
                updated = _sb().apply_speaker_rename_manifest(
                    batch, manifest, data.get("old_label"), data.get("new_label"),
                    out_moves=entry.moved_paths, commit=commit)
            else:
                updated = _sb().apply_speaker_merge_manifest(
                    batch, manifest, data.get("source_label"), data.get("target_label"),
                    out_moves=entry.moved_paths, out_copies=entry.created_files, commit=commit)
            if updated is not manifest:
                self._record_batch_edit(batch, updated, entry)
                if commit.moved_pending:
                    self._enqueue_stt(batch, commit.moved_pending)
            detail = self.batch_detail(identifier)
            if action == "rename":
                detail["renamed_to"] = _clean_speaker_label(data.get("new_label"))
            return detail
