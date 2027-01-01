"""Run audio corpus operations in the packaged Python, outside frozen Tk."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import wave

from launcher import review_store
from launcher.media_probe import resolve_ffprobe, win_cli_path
from launcher.training_material import LABELS, reviewable


if os.name == "nt":
    import ctypes
    from ctypes import wintypes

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
    """Keep the portable worker and its ffmpeg descendants in one private Windows job."""

    def __init__(self, process):
        self.handle = None
        if os.name != "nt":
            return
        try:
            self._attach(int(process._handle))
        except OSError as exc:
            # A restrictive parent job can disallow nesting.
            self.close()
            logging.getLogger(__name__).warning("无法将批次进程绑定到 Windows Job，继续运行：%s", exc)

    def _attach(self, process_handle):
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
        limits = _ExtendedLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not (kernel.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits))
                and kernel.AssignProcessToJobObject(self.handle, process_handle)):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        if self.handle is not None:
            if not self.kernel.CloseHandle(self.handle):
                logging.getLogger(__name__).warning("关闭批次进程 Job 失败：%s", ctypes.WinError(ctypes.get_last_error()))
            self.handle = None


_EXPORTABLE_LABELS = {"correct", "partial"}
_active_workers: dict[subprocess.Popen, _WorkerJob] = {}
_workers_lock = threading.Lock()


def manifest_path(batch: Path) -> Path:
    path = Path(batch) / "batch_manifest.json"
    return path if path.is_file() else Path(batch) / "manifest.json"


def load_batch_manifest(batch: Path, fallback: dict | None = None) -> dict:
    path = manifest_path(batch)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    if isinstance(fallback, dict) and isinstance(fallback.get("sentences"), list):
        return fallback
    return wav_batch_manifest(batch)


def _wav_duration(wav: Path) -> float:
    try:
        with wave.open(str(wav), "rb") as sound:
            if sound.getframerate() > 0 and sound.getnframes() > 0:
                return sound.getnframes() / sound.getframerate()
    except (OSError, EOFError, wave.Error):
        pass  # Python 3.9 wave does not decode IEEE float or WAVE_FORMAT_EXTENSIBLE.
    bundled = Path(sys.executable).parent / "resource/tools/ffprobe.exe" if getattr(sys, "frozen", False) else None
    try:
        result = subprocess.run(
            [str(resolve_ffprobe(bundled)), "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", win_cli_path(wav)],
            stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        duration = float(result.stdout)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("时长无效")
        return duration
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise ValueError(f"无法读取 WAV 时长：{wav.name}（{exc}）") from exc


def wav_batch_manifest(batch: Path) -> dict:
    wavs = sorted(Path(batch).glob("*.wav"), key=lambda p: p.name)
    if not wavs:
        raise FileNotFoundError(f"未找到批次清单或 WAV 音频：{batch}")
    sentences = []
    for wav in wavs:
        text = audio_sidecar_text(wav)
        sentences.append(
            {
                "accepted": True,
                "audio_file": wav.name,
                "start": 0.0,
                "end": _wav_duration(wav),
                "text": text,
            }
        )
    return {"sentences": sentences}


def audio_sidecar_text(audio: Path) -> str:
    from launcher.training_material import _is_link_or_junction

    for suffix in (".txt", ".lab"):
        sidecar = audio.with_suffix(suffix)
        if sidecar.is_file() and not _is_link_or_junction(sidecar):
            lines = sidecar.read_text(encoding="utf-8-sig").splitlines()
            text = " ".join(line.strip() for line in lines if line.strip())
            if text:
                return text
    return ""


def _row_speaker(row: dict) -> str:
    return str(row.get("speaker_label") or (row.get("diagnostics") or {}).get("speaker_label") or "").strip()


def _minor_speaker(label, metadata) -> bool:
    return label == "_minor_speakers" or metadata.get(label, {}).get("kind") == "minor"


def _human_reviewed(item) -> bool:
    return item.get("human_reviewed", not item.get("auto_trusted")) is True


def _review_label(item, *, minor=False) -> str:
    if not isinstance(item, dict) or (minor and not _human_reviewed(item)):
        return ""
    return str(item.get("label") or "")


def _finite_number(value) -> float | None:
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def summarize_batch_speakers(batch: Path, manifest: dict, reviews: dict, *, rows=None) -> dict:
    if rows is None:
        rows = reviewable(batch, manifest)
    metadata = {label: speaker for speaker in manifest.get("speakers") or ()
                if isinstance(speaker, dict) and (label := _row_speaker(speaker))}
    available, accepted, reviewed, exportable = Counter(), Counter(), Counter(), Counter()
    durations = defaultdict(float)
    for ordinal, row, _, _ in rows:
        speaker = _row_speaker(row)
        decision = _review_label(reviews.get(str(ordinal)), minor=_minor_speaker(speaker, metadata))
        available[speaker] += 1
        accepted[speaker] += bool(row.get("accepted"))
        reviewed[speaker] += decision in LABELS
        exportable[speaker] += decision in _EXPORTABLE_LABELS
        start = _finite_number(row.get("start")) or 0.0
        end = _finite_number(row.get("end")) or 0.0
        durations[speaker] += max(0.0, end - start)

    row_labels = set(available) - {""}
    has_tree = bool(row_labels) and (len(row_labels) > 1 or bool(metadata) or "_minor_speakers" in row_labels)
    speakers = []
    if has_tree:
        def speaker_order(label):
            info = metadata.get(label, {})
            kind = info.get("kind")
            rank = 2 if _minor_speaker(label, metadata) else 0 if kind == "target" else 1
            duration = _finite_number(info.get("total_duration"))
            return rank, -(duration if duration is not None else durations[label]), label

        for label in sorted((row_labels | metadata.keys()) - {"_excluded"}, key=speaker_order):
            has_review = reviewed[label] > 0
            fallback = not has_review and not _minor_speaker(label, metadata) and accepted[label] > 0
            speakers.append({
                "speaker_label": label, "kind": str(metadata.get(label, {}).get("kind") or ""),
                "accepted_count": accepted[label], "reviewable_count": available[label],
                "reviewed_count": reviewed[label], "exportable_reviewed_count": exportable[label],
                "has_review": has_review, "trust_main_fallback": fallback,
                "exportable_count": accepted[label] if fallback else exportable[label],
            })

    reviewed_count = sum(reviewed.values())
    accepted_count = sum(accepted.values())
    exportable_reviewed_count = sum(exportable.values())
    exportable_count = exportable_reviewed_count if reviewed_count else accepted_count
    if has_tree:
        exportable_count = sum(speaker["exportable_count"] for speaker in speakers)
    return {
        "has_speaker_tree": has_tree, "speakers": speakers,
        "reviewed_count": reviewed_count, "exportable_reviewed_count": exportable_reviewed_count,
        "accepted_reviewable_count": accepted_count, "has_review": reviewed_count > 0,
        "trust_main_fallback": not has_tree and not reviewed_count and accepted_count > 0,
        "exportable_count": exportable_count,
    }


def _normalize_speakers(value: list[str] | None) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(label, str) for label in value):
        raise ValueError("批次的 speakers 必须是说话人名称列表")
    return list(dict.fromkeys(label.strip() for label in value if label.strip()))


def parse_merge_entry(entry: str | dict) -> tuple[str, list[str]]:
    if isinstance(entry, str):
        entry = {"batch": entry}
    if not isinstance(entry, dict) or not isinstance(entry.get("batch"), str) or not entry["batch"].strip():
        raise ValueError("合并批次必须是非空路径或包含 batch 路径的对象")
    if "speakers" in entry and "speaker_labels" in entry:
        raise ValueError("同一批次不能同时指定 speakers 和 speaker_labels")
    return entry["batch"], _normalize_speakers(entry.get("speakers", entry.get("speaker_labels")))


def validate_review_audio(manifest: dict, reviews: dict) -> None:
    """A WAV-only directory can be re-sorted independently of its saved ordinals."""
    rows = manifest.get("sentences") or ()
    for key, item in reviews.items():
        if not isinstance(item, dict):
            continue
        try:
            ordinal = int(key)
        except (TypeError, ValueError):
            raise ValueError(f"标注序号无效：{key}") from None
        row = rows[ordinal - 1] if 0 < ordinal <= len(rows) else None
        relative = str(row.get("audio_file") or "").replace("\\", "/") if isinstance(row, dict) else ""
        filename = item.get("filename")
        if (not relative or str(key) != str(ordinal) or str(item.get("ordinal", key)) != str(ordinal)
                or ("audio_rel" in item and Path(str(item["audio_rel"]).replace("\\", "/")) != Path(relative))
                or (filename and os.path.normcase(str(filename)) != os.path.normcase(Path(relative).name))):
            raise ValueError(f"第 {ordinal} 段标注与音频不对应，请刷新批次并核对标注")


def validate_annotation_audio(manifest: dict, annotation: dict) -> None:
    validate_review_audio(manifest, annotation.get("reviews") or {})
    bindings = annotation.get("seed_audio_rel") or {}
    overrides = annotation.get("seed_overrides") or {}
    if not isinstance(bindings, dict) or not isinstance(overrides, dict):
        raise ValueError("选种音频记录无效")
    if overrides:
        validate_review_audio(manifest, {key: {"audio_rel": bindings[key]} if key in bindings else {}
                                         for key in overrides})


def resolve_batch_merge_reviews(batch: Path, manifest: dict, raw_reviews: dict,
                                selected_speakers: list[str] | None = None) -> tuple[dict, list[str], list[str]]:
    validate_review_audio(manifest, raw_reviews)
    rows = reviewable(batch, manifest)
    summary = summarize_batch_speakers(batch, manifest, raw_reviews, rows=rows)
    has_tree = summary["has_speaker_tree"]
    resolved = _normalize_speakers(selected_speakers)
    if has_tree and not resolved:
        raise ValueError(f"批次「{batch.name}」为多人物/无参考批次，请展开后明确选择要合并的说话人")

    speaker_meta = {speaker["speaker_label"]: speaker for speaker in summary["speakers"]}
    if resolved:
        valid = speaker_meta if has_tree else {_row_speaker(row) for _, row, _, _ in rows}
        for label in resolved:
            if label not in valid:
                raise ValueError(f"批次「{batch.name}」中不存在说话人「{label}」")
        groups = {label: [] for label in resolved}
        for entry in rows:
            label = _row_speaker(entry[1])
            if label in groups:
                groups[label].append(entry)
    else:
        groups = {None: rows}

    effective, trusted = {}, []
    for label, members in groups.items():
        subject = f"批次「{batch.name}」"
        if has_tree:
            subject += f"的说话人「{label}」"
        minor = _minor_speaker(label, speaker_meta)
        has_review = speaker_meta[label]["has_review"] if has_tree else any(
            _review_label(raw_reviews.get(str(ordinal))) in LABELS for ordinal, _, _, _ in members)
        fallback = not minor and not has_review
        before = len(effective)
        for ordinal, row, clip, _ in members:
            key = str(ordinal)
            item = raw_reviews.get(key)
            if not fallback:
                if _review_label(item, minor=minor) in _EXPORTABLE_LABELS:
                    effective[key] = {**item, "human_reviewed": _human_reviewed(item)}
            elif row.get("accepted"):
                draft = item if isinstance(item, dict) else {}
                effective[key] = {**draft, "ordinal": ordinal, "filename": clip.name, "label": "correct",
                                  "human_reviewed": False}
        if len(effective) == before:
            if minor:
                raise ValueError(f"{subject}为零散人物分组，不支持自动信任，请先在单批审听中逐句确认后再合并")
            if has_review:
                raise ValueError(f"{subject}已复核但没有标为目标或部分混入的可导出片段")
            reason = "没有可信任的主输出片段" if has_tree else "没有可导出的主输出片段"
            raise ValueError(f"{subject}{reason}")
        if fallback:
            trusted.append(label if has_tree else "__batch__")
    return effective, resolved, trusted


def _release_worker(process):
    # Cancellation and communicate() can race. Neither may return before the job is closed.
    with _workers_lock:
        job = _active_workers.pop(process, None)
        if job is not None:
            job.close()


def terminate_active_workers() -> None:
    with _workers_lock:
        workers = tuple(_active_workers)
    for process in workers:
        try:
            if process.poll() is None:
                process.terminate()
        except ProcessLookupError:
            continue  # The worker exited between poll() and terminate().
        finally:
            _release_worker(process)
    for process in workers:
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def invoke(operation: str, payload: dict, *, install_root=None, cancel_event=None) -> dict:
    from launcher.portable_resources import resolve_frozen_python

    python_exe, resource, environment, preamble = resolve_frozen_python(install_root)
    # Redirect before importing any worker code, including native libraries writing to fd 1.
    script = (
        "import os, sys\n"
        "proto_fd = os.dup(1)\n"
        "os.dup2(2, 1)\n"
        "sys.stdout = sys.stderr\n"
        + preamble + "\n"
        "import json\n"
        "from launcher.corpus_worker import execute\n"
        "with os.fdopen(proto_fd, 'w', encoding='utf-8', newline='\\n') as output:\n"
        "    result = execute(sys.argv[1], json.load(sys.stdin))\n"
        "    print(json.dumps(result, ensure_ascii=False), file=output)\n"
    )
    request = json.dumps(payload, ensure_ascii=False)
    process = None
    scratch = None
    try:
        if operation in ("merge", "export_review"):
            # A terminated worker cannot clean up its own temporary WAVs.
            scratch = tempfile.TemporaryDirectory(prefix="voice_corpus_worker_", dir=environment.get("TEMP"))
            environment = dict(environment, TMPDIR=scratch.name, TEMP=scratch.name, TMP=scratch.name)
        with _workers_lock:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("工作室正在关闭")
            process = subprocess.Popen(
                [str(python_exe), "-B", "-X", "utf8", "-c", script, operation],
                cwd=resource, env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            # execute() cannot start until communicate() sends the request.
            _active_workers[process] = _WorkerJob(process)
        try:
            stdout, stderr = process.communicate(request, timeout=7200)
        finally:
            _release_worker(process)
    except BaseException:
        if process is not None:
            process.kill()
            process.communicate()
        raise
    finally:
        if scratch is not None:
            try:
                scratch.cleanup()
            except OSError as exc:
                shutil.rmtree(scratch.name, ignore_errors=True)
                if Path(scratch.name).exists():
                    logging.getLogger(__name__).warning("无法清理批次临时目录 %s：%s", scratch.name, exc)
    if process.returncode:
        raise RuntimeError("批次处理失败：" + (stderr or stdout or "操作已终止")[-1500:])
    return json.loads(stdout)


def select_export_reviews(batch, manifest, reviews, label):
    return {str(i): reviews[str(i)] for i, row, _, _ in reviewable(batch, manifest)
            if (not label or _row_speaker(row) == label) and str(i) in reviews}


def _read_corpus_source(batch, fallback=None):
    from launcher.studio_edits import recover_pending_edit_wal

    recovered = recover_pending_edit_wal(batch)
    manifest = load_batch_manifest(batch, None if recovered else fallback)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("sentences"), list):
        raise ValueError(f"批次「{batch.name}」的清单格式无效")
    annotation = review_store.read_review(batch)
    validate_annotation_audio(manifest, annotation)
    return manifest, annotation.get("reviews", {}), recovered


def _export_snapshot(batch, payload):
    supplied = payload.get("manifest")
    manifest, saved, recovered = _read_corpus_source(batch, supplied)
    reviews = payload.get("reviews")
    if recovered or supplied != manifest or not isinstance(reviews, dict):
        reviews = select_export_reviews(batch, manifest, saved, payload.get("speaker_label_filter"))
    else:
        validate_review_audio(manifest, reviews)
    return manifest, reviews


def _merge_snapshot(selections):
    batches = []
    for path, speakers in selections:
        manifest, reviews, _ = _read_corpus_source(path)
        effective, resolved, trusted = resolve_batch_merge_reviews(path, manifest, reviews, speakers)
        batches.append((path, manifest, effective, {
            "selected_speakers": resolved, "trusted_main_speakers": trusted,
        }))
    return batches


def execute(operation: str, payload: dict) -> dict:
    if operation == "prepare_seeds":
        from launcher.training_material import prepare_training_audio

        for source, destination in payload["files"]:
            prepare_training_audio(Path(source), Path(destination), fade_ms=15.0, pad_ms=0.0)
        return {}

    if operation == "export_review":
        from launcher.review_export import export_review_zip

        batch = Path(payload["batch"])
        destination = Path(payload["destination"])
        options = payload.get("options") or {}
        stats: dict = {}
        with review_store.corpus_snapshot((batch,), lambda: _export_snapshot(batch, payload)) as (manifest, reviews):
            count = export_review_zip(
                batch, manifest, reviews, destination,
                include_material=False,
                gpt_sovits_list=bool(options.get("gpt_sovits_list", True)),
                min_quality_grade=options.get("min_quality_grade"),
                speaker=str(options.get("speaker", "target")),
                language=str(options.get("language") or "JA"),
                stats=stats,
                export_format=str(options.get("export_format", "standard")),
                output_mode=str(options.get("output_mode", "zip")),
                condition_duration=bool(options.get("condition_duration", False)),
                export_video_clips=bool(options.get("export_video_clips", False)),
                min_duration=float(options.get("min_duration", 3.0)),
                max_duration=float(options.get("max_duration", 10.0)),
                fade_ms=float(options.get("fade_ms", 20.0)),
                pad_ms=float(options.get("pad_ms", 0.0)),
            )
        return {"count": count, "stats": stats}

    if operation == "merge":
        from launcher.dataset_merger import merge_datasets

        selections = [(Path(name), speakers) for name, speakers in map(parse_merge_entry, payload["batches"])]
        paths = [path for path, _ in selections]
        supported = {"speaker", "language", "target_lufs", "true_peak", "min_quality_grade",
                     "restore_high_frequencies", "export_format", "output_mode", "fade_ms", "pad_ms"}
        options = {key: value for key, value in (payload.get("options") or {}).items() if key in supported}
        with review_store.corpus_snapshot(paths, lambda: _merge_snapshot(selections)) as batches:
            return merge_datasets(batches, Path(payload["destination"]), **options)

    raise ValueError("未知批次操作")
