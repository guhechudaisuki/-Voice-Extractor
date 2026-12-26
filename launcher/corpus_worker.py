"""Run audio corpus operations in the packaged Python, outside frozen Tk."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import wave

from launcher.training_material import LABELS, reviewable


_EXPORTABLE_LABELS = {"correct", "partial"}
_active_workers: set[subprocess.Popen] = set()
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


def wav_batch_manifest(batch: Path) -> dict:
    wavs = sorted(Path(batch).glob("*.wav"), key=lambda p: p.name)
    if not wavs:
        raise FileNotFoundError(f"未找到批次清单或 WAV 音频：{batch}")
    sentences = []
    for wav in wavs:
        text = audio_sidecar_text(wav)
        duration = 0.0
        try:
            with wave.open(str(wav), "rb") as sound:
                rate = sound.getframerate()
                duration = sound.getnframes() / rate if rate > 0 else 0.0
        except (OSError, EOFError, wave.Error):
            pass
        sentences.append(
            {
                "accepted": True,
                "audio_file": wav.name,
                "start": 0.0,
                "end": duration,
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


def _review_label(item) -> str:
    return str(item.get("label") or "") if isinstance(item, dict) else ""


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
        decision = _review_label(reviews.get(str(ordinal)))
        available[speaker] += 1
        accepted[speaker] += bool(row.get("accepted"))
        reviewed[speaker] += decision in LABELS
        exportable[speaker] += decision in _EXPORTABLE_LABELS
        start = _finite_number(row.get("start")) or 0.0
        end = _finite_number(row.get("end")) or 0.0
        durations[speaker] += max(0.0, end - start)

    row_labels = set(available) - {""}
    has_tree = bool(row_labels) and not (len(row_labels) == 1 and not metadata)
    speakers = []
    if has_tree:
        def speaker_order(label):
            info = metadata.get(label, {})
            kind = info.get("kind")
            minor = label == "_minor_speakers" or kind == "minor"
            rank = 2 if minor else 0 if kind == "target" else 1
            duration = _finite_number(info.get("total_duration"))
            return rank, -(duration if duration is not None else durations[label]), label

        for label in sorted((row_labels | metadata.keys()) - {"_excluded"}, key=speaker_order):
            has_review = reviewed[label] > 0
            speakers.append({
                "speaker_label": label, "kind": str(metadata.get(label, {}).get("kind") or ""),
                "accepted_count": accepted[label], "reviewable_count": available[label],
                "reviewed_count": reviewed[label], "exportable_reviewed_count": exportable[label],
                "has_review": has_review, "trust_main_fallback": not has_review and accepted[label] > 0,
                "exportable_count": exportable[label] if has_review else accepted[label],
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


def resolve_batch_merge_reviews(batch: Path, manifest: dict, raw_reviews: dict,
                                selected_speakers: list[str] | None = None) -> tuple[dict, list[str], list[str]]:
    rows = reviewable(batch, manifest)
    summary = summarize_batch_speakers(batch, manifest, raw_reviews, rows=rows)
    has_tree = summary["has_speaker_tree"]
    resolved = _normalize_speakers(selected_speakers)
    if has_tree and not resolved:
        raise ValueError(f"批次「{batch.name}」为多人物/无参考批次，请展开后明确选择要合并的说话人")

    if resolved:
        valid = ({speaker["speaker_label"] for speaker in summary["speakers"]} if has_tree else
                 {_row_speaker(row) for _, row, _, _ in rows})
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
        has_review = any(_review_label(raw_reviews.get(str(ordinal))) in LABELS for ordinal, _, _, _ in members)
        before = len(effective)
        for ordinal, row, clip, _ in members:
            key = str(ordinal)
            item = raw_reviews.get(key)
            if has_review:
                if _review_label(item) in _EXPORTABLE_LABELS:
                    effective[key] = dict(item)
            elif row.get("accepted"):
                draft = item if isinstance(item, dict) else {}
                effective[key] = {**draft, "ordinal": ordinal, "filename": clip.name, "label": "correct"}
        if len(effective) == before:
            if has_review:
                raise ValueError(f"{subject}已复核但没有标为目标或部分混入的可导出片段")
            reason = "没有可信任的主输出片段" if has_tree else "没有可导出的主输出片段"
            raise ValueError(f"{subject}{reason}")
        if not has_review:
            trusted.append(label if has_tree else "__batch__")
    return effective, resolved, trusted


def terminate_active_workers() -> None:
    with _workers_lock:
        workers = tuple(_active_workers)
    for process in workers:
        try:
            if process.poll() is None:
                process.terminate()
        except ProcessLookupError:
            continue  # The worker exited between poll() and terminate().
    for process in workers:
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def invoke(operation: str, payload: dict, *, install_root=None, cancel_event=None) -> dict:
    from launcher.portable_resources import resolve_frozen_python

    python_exe, resource, environment, preamble = resolve_frozen_python(install_root)
    script = (
        preamble
        + "import json,sys; from launcher.corpus_worker import execute; "
        + "print(json.dumps(execute(sys.argv[1],json.loads(sys.stdin.read())),ensure_ascii=False))"
    )
    request = json.dumps(payload, ensure_ascii=False)
    with _workers_lock:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("工作室正在关闭")
        process = subprocess.Popen(
            [str(python_exe), "-B", "-X", "utf8", "-c", script, operation],
            cwd=resource, env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        _active_workers.add(process)
    try:
        try:
            stdout, stderr = process.communicate(request, timeout=7200)
        except BaseException:
            process.kill()
            process.communicate()
            raise
    finally:
        with _workers_lock:
            _active_workers.discard(process)
    if process.returncode:
        raise RuntimeError("批次处理失败：" + (stderr or stdout or "操作已终止")[-1500:])
    return json.loads(stdout.strip().splitlines()[-1])


def execute(operation: str, payload: dict) -> dict:
    if operation == "prepare_seeds":
        from launcher.training_material import prepare_training_audio

        for source, destination in payload["files"]:
            prepare_training_audio(Path(source), Path(destination), fade_ms=15.0, pad_ms=0.0)
        return {}

    if operation == "export_review":
        from launcher.review_export import export_review_zip

        batch = Path(payload["batch"])
        manifest = load_batch_manifest(batch, payload.get("manifest"))
        reviews = payload.get("reviews")
        if not isinstance(reviews, dict):
            from launcher.review_store import read_review
            reviews = read_review(batch).get("reviews", {})
        destination = Path(payload["destination"])
        options = payload.get("options") or {}
        stats: dict = {}
        count = export_review_zip(
            batch,
            manifest,
            reviews,
            destination,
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
        from launcher.review_store import read_review

        batches = []
        for entry in payload["batches"]:
            identifier, selected_speakers = parse_merge_entry(entry)
            path = Path(identifier)
            manifest = load_batch_manifest(path)
            raw_reviews = read_review(path).get("reviews", {})
            effective, resolved, trusted = resolve_batch_merge_reviews(path, manifest, raw_reviews, selected_speakers)
            batches.append((path, manifest, effective, {
                "selected_speakers": resolved, "trusted_main_speakers": trusted,
            }))
        supported = {"speaker", "language", "target_lufs", "true_peak", "min_quality_grade",
                     "restore_high_frequencies", "export_format", "output_mode", "fade_ms", "pad_ms"}
        options = {key: value for key, value in (payload.get("options") or {}).items() if key in supported}
        return merge_datasets(batches, Path(payload["destination"]), **options)

    raise ValueError("未知批次操作")
