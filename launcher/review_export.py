"""Export reviewed audio and optional portable material without a web service."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import logging
import math
import tempfile
import unicodedata
import wave
import zipfile

from launcher.training_material import (export_package, partial_intervals, partial_keep_segments,
                                        reviewable, validated_rows, training_text,
                                        prepare_training_audio, write_training_manifests, export_language,
                                        _resolve_stem_for_row)
from extractor.recall import MIN_TARGET_SECONDS

_QUALITY_RANK = {'Review': 0, 'Silver': 1, 'Gold': 2}

VALID_EXPORT_FORMATS = (
    "standard",
    "gpt_sovits",
    "cosyvoice2",
    "fish_speech",
    "f5_tts",
    "rvc",
    "cleaned_srt",
)


class _FolderSink:
    """Drop-in ZipFile-compatible writer targeting a plain directory."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _member_path(self, name: str, *, existing: bool = False) -> Path:
        relative = Path(name.replace("\\", "/"))
        if relative.anchor or ".." in relative.parts or ":" in name or "\0" in name:
            raise ValueError(f"导出路径无效：{name!r}")
        path = (self.root / relative).resolve()
        if self.root not in path.parents:
            raise ValueError(f"导出路径越界：{name!r}")
        if existing and not path.is_file():
            raise KeyError(name)
        return path

    def getinfo(self, name: str) -> zipfile.ZipInfo:
        self._member_path(name, existing=True)
        return zipfile.ZipInfo(name.replace("\\", "/"))

    def read(self, name) -> bytes:
        filename = name if isinstance(name, str) else name.filename
        return self._member_path(filename, existing=True).read_bytes()

    def write(self, filename: Path | str, arcname: str) -> None:
        import shutil
        dest = self._member_path(arcname)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(str(filename), str(dest))

    def writestr(self, arcname: str, data: str | bytes) -> None:
        dest = self._member_path(arcname)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)


def _srt_timestamp(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _episode_scope(source_relative: str, batch_name: str = "") -> str | None:
    rel = str(source_relative or "").replace("\\", "/").strip()
    if not rel:
        return batch_name or None
    parent = Path(rel).parent
    if parent.name in {"audio", "remaining_audio", "rejected_audio"}:
        parent = parent.parent
    suffix = parent.as_posix() if parent.parts else ""
    if batch_name:
        return f"{batch_name}/{suffix}" if suffix else batch_name
    return suffix or None


def _write_framework_manifests(sink, records: list[dict], speaker: str, export_format: str) -> None:
    """Write extra framework-specific index files when opted into a non-standard format."""
    if export_format in {"standard", "gpt_sovits"}:
        return
    if export_format == "cosyvoice2":
        wav_lines, text_lines, utt2spk_lines, meta_lines = [], [], [], []
        utt_ids = []
        for idx, rec in enumerate(records, start=1):
            if not rec.get("valid_text"):
                continue
            utt = f"{speaker}_{idx:06d}"
            utt_ids.append(utt)
            wav_lines.append(f"{utt} {rec['path']}")
            text_lines.append(f"{utt} {rec['text']}")
            utt2spk_lines.append(f"{utt} {speaker}")
            meta_lines.append(json.dumps({
                "utt": utt,
                "wav": rec["path"],
                "text": rec["text"],
                "speaker": speaker,
                "language": rec["language"],
                "duration": rec["duration_seconds"],
            }, ensure_ascii=False, allow_nan=False))
        sink.writestr("wav.scp", "\n".join(wav_lines) + ("\n" if wav_lines else ""))
        sink.writestr("text", "\n".join(text_lines) + ("\n" if text_lines else ""))
        sink.writestr("utt2spk", "\n".join(utt2spk_lines) + ("\n" if utt2spk_lines else ""))
        sink.writestr("spk2utt", f"{speaker} {' '.join(utt_ids)}\n" if utt_ids else "")
        sink.writestr("cosyvoice_metadata.jsonl", "\n".join(meta_lines) + ("\n" if meta_lines else ""))
    elif export_format == "fish_speech":
        list_lines = []
        for rec in records:
            if not rec.get("valid_text"):
                continue
            lab_entry = str(Path(rec["path"]).with_suffix(".lab")).replace("\\", "/")
            sink.writestr(lab_entry, rec["text"])
            list_lines.append(f"{rec['path']}|{speaker}|{rec['language']}|{rec['text']}")
        sink.writestr("fish_filelist.txt", "\n".join(list_lines) + ("\n" if list_lines else ""))
    elif export_format == "f5_tts":
        rows = ["audio_file|text"]
        for rec in records:
            if rec.get("valid_text"):
                rows.append(f"{rec['path']}|{rec['text']}")
        sink.writestr("metadata.csv", "\n".join(rows) + "\n")
    elif export_format == "rvc":
        lines = [f"{rec['path']}|{speaker}" for rec in records if rec.get("duration_seconds", 0.0) > 0]
        sink.writestr("rvc_filelist.txt", "\n".join(lines) + ("\n" if lines else ""))
    elif export_format == "cleaned_srt":
        srt_blocks = []
        last_end = 0.0
        episode_offset = 0.0
        prev_scope = None
        for idx, rec in enumerate(records, start=1):
            scope = rec.get("confidence_scope")
            if not scope:
                scope = _episode_scope(rec.get("source_audio") or rec.get("path") or "")
            dur = max(0.1, float(rec.get("duration_seconds") or 0.0))
            if scope:
                if prev_scope is not None and scope != prev_scope:
                    episode_offset = last_end + 0.2
                prev_scope = scope

            if rec.get("source_start") is not None:
                raw_st = float(rec["source_start"])
                raw_en = float(rec["source_end"]) if rec.get("source_end") is not None else raw_st + dur
                st = episode_offset + raw_st
                en = episode_offset + raw_en
                if st < last_end:
                    st = last_end + (0.2 if last_end > 0 else 0.0)
                    en = st + max(0.1, raw_en - raw_st if raw_en > raw_st else dur)
            else:
                st = last_end + (0.2 if last_end > 0 else 0.0)
                en = st + dur
            if en <= st:
                en = st + dur
            last_end = max(last_end, en)
            txt = rec.get("text") or ""
            srt_blocks.append(f"{idx}\n{_srt_timestamp(st)} --> {_srt_timestamp(en)}\n{txt}\n")
        sink.writestr("cleaned_verified.srt", "\n".join(srt_blocks))


def _split_long_audio_valleys(audio: Path, text: str, scratch: Path, prefix: str,
                              min_dur: float, max_dur: float) -> list[tuple[Path, str, float]]:
    import numpy as np
    import soundfile as sf

    samples, rate = sf.read(str(audio), dtype="float32", always_2d=True)
    dur = len(samples) / rate
    if dur <= max_dur:
        return [(audio, text, 0.0)]
    mono = samples.mean(axis=1)
    hop = max(1, round(0.02 * rate))
    frame = max(1, round(0.04 * rate))
    if len(mono) < frame:
        return [(audio, text, 0.0)]
    rms = np.array([
        float(np.sqrt(np.mean(mono[pos : pos + frame] ** 2)))
        for pos in range(0, len(mono) - frame + 1, hop)
    ])
    p85 = float(np.percentile(rms, 85)) if len(rms) else 0.0
    p10 = float(np.percentile(rms, 10)) if len(rms) else 0.0
    quiet_th = max(0.0035, min(max(0.01, p10 * 1.6), p85 * 0.14))
    quiet = rms <= quiet_th
    valleys: list[float] = []
    idx = 0
    while idx < len(quiet):
        if quiet[idx]:
            end_idx = idx
            while end_idx < len(quiet) and quiet[end_idx]:
                end_idx += 1
            if end_idx - idx >= 7:
                v_idx = idx + int(np.argmin(rms[idx:end_idx]))
                valleys.append((v_idx * hop + frame // 2) / rate)
            idx = end_idx
        else:
            idx += 1
    cuts = [0.0]
    cur = 0.0
    while dur - cur > max_dur:
        win = [t for t in valleys if cur + min_dur <= t <= cur + max_dur]
        if win:
            nxt = win[-1]
        else:
            later = [t for t in valleys if cur + 1.2 <= t < dur - 1.0]
            nxt = min(later, key=lambda t: abs(t - (cur + max_dur * 0.75))) if later else min(dur - min_dur, cur + max_dur * 0.85)
            if nxt - cur < 1.2:
                break
        cuts.append(nxt)
        cur = nxt
    cuts.append(dur)
    if len(cuts) <= 2:
        return [(audio, text, 0.0)]
    # Only distribute text if multiple sub-parts can align cleanly by punctuation clauses; else leave empty for safe re-ASR
    import re
    clauses = [c.strip() for c in re.split(r"(?<=[。！？!?.,，、])", text) if c.strip()] if text else []
    use_clauses = len(clauses) >= len(cuts) - 1
    out: list[tuple[Path, str, float]] = []
    clause_pos = 0
    for seg_i, (a, b) in enumerate(zip(cuts, cuts[1:])):
        s0, s1 = max(0, round(a * rate)), min(len(samples), round(b * rate))
        if s1 - s0 < round(0.5 * rate):
            continue
        seg_path = scratch / f"{prefix}_split_{seg_i:02d}.wav"
        sf.write(str(seg_path), samples[s0:s1], rate, subtype="PCM_16")
        if not text:
            seg_txt = ""
        elif use_clauses:
            remaining_segs = (len(cuts) - 1) - seg_i
            take = max(1, (len(clauses) - clause_pos) // max(1, remaining_segs)) if remaining_segs > 1 else len(clauses) - clause_pos
            seg_txt = "".join(clauses[clause_pos : clause_pos + take]).strip()
            clause_pos += take
        else:
            seg_txt = ""
        out.append((seg_path, seg_txt, s0 / rate))
    return out or [(audio, text, 0.0)]


def _conditioned_item(item, audio, duration, text, relative, *, keep=None):
    """Measure the new waveform and retain timing only for a single source interval."""
    qc = _quality(item["row"], audio, cropped=True, recompute=True)
    return {
        **item, "audio": audio, "duration": duration, "text": text, "relative": relative,
        "qc": qc, "grade": _quality_grade(qc), "cropped": True, "whole_clip": False,
        "keep": keep, "video_window": keep if item.get("video_window") is not None else None,
        "word_audit": item.get("word_audit") if keep is not None else None,
    }


def _condition_duration_items(items: list[dict], scratch: Path, min_dur: float, max_dur: float) -> tuple[list[dict], dict]:
    """Split overlong monologues at quiet valleys and concatenate short (<min_dur) turns cleanly."""
    import numpy as np
    import soundfile as sf

    expanded: list[dict] = []
    split_count = 0
    for idx, item in enumerate(items):
        dur = float(item["duration"])
        if dur > max_dur:
            parts = _split_long_audio_valleys(item["audio"], item["text"], scratch, f"cond_{idx:05d}", min_dur, max_dur)
            if len(parts) > 1:
                split_count += 1
                for p_idx, (p_wav, p_txt, offset) in enumerate(parts):
                    info = sf.info(str(p_wav))
                    duration = info.frames / max(1, info.samplerate)
                    keep_orig = None
                    if item.get("keep") is not None:
                        start = item["keep"][0] + offset
                        keep_orig = (start, start + duration)
                    relative = f"conditioned/{item['ordinal']:06d}_p{item.get('piece_index', 1):02d}_s{p_idx:02d}.wav"
                    expanded.append(_conditioned_item(item, p_wav, duration, p_txt, relative, keep=keep_orig))
                continue
        expanded.append(item)

    merged: list[dict] = []
    concat_count = 0
    buf: list[dict] = []

    def _flush_buf() -> None:
        nonlocal concat_count
        if not buf:
            return
        if len(buf) == 1:
            merged.append(buf[0])
            buf.clear()
            return
        concat_count += 1
        waves = []
        target_sr = None
        for entry in buf:
            data, sr = sf.read(str(entry["audio"]), dtype="float32", always_2d=True)
            if target_sr is None:
                target_sr = sr
            elif sr != target_sr:
                import torch, torchaudio
                data = torchaudio.functional.resample(torch.from_numpy(data.T), sr, target_sr).T.numpy()
            if data.shape[1] > 1:
                data = data.mean(axis=1, keepdims=True)
            waves.append(data)
        gap = np.zeros((round(0.25 * target_sr), 1), dtype=np.float32)
        joined = np.concatenate([part for i, w in enumerate(waves) for part in ((gap, w) if i else (w,))], axis=0)
        out_path = scratch / f"concat_{len(merged):06d}.wav"
        sf.write(str(out_path), joined, target_sr, subtype="PCM_16")
        combined_text = " ".join(e["text"] for e in buf if e["text"]).strip()
        first = buf[0]
        relative = f"conditioned/{first['ordinal']:06d}_c{concat_count:04d}_{len(buf):02d}.wav"
        merged.append(_conditioned_item(first, out_path, len(joined) / target_sr, combined_text, relative))
        buf.clear()

    buf_dur = 0.0
    for item in expanded:
        dur = float(item["duration"])
        if dur >= min_dur:
            _flush_buf()
            merged.append(item)
            buf_dur = 0.0
            continue
        if buf and (buf[0]["language"] != item["language"] or buf_dur + 0.25 + dur > max_dur):
            _flush_buf()
            buf_dur = 0.0
        buf.append(item)
        buf_dur = sum(e["duration"] for e in buf) + 0.25 * max(0, len(buf) - 1)
        if buf_dur >= min_dur:
            _flush_buf()
            buf_dur = 0.0
    _flush_buf()
    return merged, {"enabled": True, "min_seconds": min_dur, "max_seconds": max_dur,
                    "split_count": split_count, "concat_count": concat_count}


def _list_text(text: str) -> str:
    # GPT-SoVITS 训练清单按行解析，文本中的竖线与换行会破坏格式。
    return ' '.join(text.replace('|', '／').splitlines()).strip()


def _partial_keeps_orig(orig_lo: float, orig_hi: float,
                        raw_bad: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Subtract sorted, merged exclusions on the original sentence timeline, including extensions."""
    cursor = orig_lo
    keeps = []
    for start, end in raw_bad:
        if start >= orig_hi:
            break
        if start - cursor >= MIN_TARGET_SECONDS - 1e-9:
            keeps.append((cursor, start))
        cursor = max(cursor, end)
    if orig_hi - cursor >= MIN_TARGET_SECONDS - 1e-9:
        keeps.append((cursor, orig_hi))
    return keeps


def _partial_clip_text(row: dict, review: dict, keep: tuple[float, float],
                       raw_keep: tuple[float, float] | None = None,
                       keeps_orig: list[tuple[float, float]] | None = None) -> str:
    """Use explicit crop text or complete, genuinely timed ASR units only.

    Missing text keeps the WAV available for transcription; it must never
    invent a training label from duration ratios or translated subtitles.
    """
    candidates = (keep, raw_keep) if raw_keep is not None else (keep,)
    if raw_keep is not None:
        # Text entered before expanding a boundary is keyed by the original clean interval.
        duration = float(row.get('end') or 0) - float(row.get('start') or 0)
        original = (max(0.0, raw_keep[0]), min(duration, raw_keep[1]))
        if original != raw_keep and original[0] < original[1]:
            candidates += (original,)
    explicit = str(review.get("partial_text") or "").strip()
    if explicit:
        # A manual edit can supersede the individual STT results. Match it to
        # the retained intervals before word-boundary refinement.
        keeps = keeps_orig if keeps_orig is not None else partial_keep_segments(row, review)
        parts = explicit.replace('；；', ';;').split(';;')
        if len(parts) == 1:
            if len(keeps) == 1 and max(keep[0], keeps[0][0]) < min(keep[1], keeps[0][1]):
                return _list_text(explicit)
            parts = explicit.splitlines()
        if len(parts) == len(keeps):
            for cand in candidates:
                if cand in keeps:
                    return _list_text(parts[keeps.index(cand)])
    for item in review.get('partial_texts') or ():
        if not isinstance(item, dict) or item.get('text') is None:
            continue
        item_start, item_end = item.get('start'), item.get('end')
        for cand in candidates:
            if (item_start == cand[0] and item_end == cand[1]) or (
                isinstance(item_start, (int, float)) and isinstance(item_end, (int, float))
                and abs(float(item_start) - cand[0]) <= 0.05 and abs(float(item_end) - cand[1]) <= 0.05
            ):
                return _list_text(str(item['text']))
    abs_start = float(row.get("start") or 0) + float(keep[0])
    abs_end = float(row.get("start") or 0) + float(keep[1])
    full = (_list_text(str(review['revised_text'])) if review.get('revised_text') is not None
            else training_text(row, review))
    from extractor.timed_text import complete_timing, slice_timed_text
    diagnostics = row.get("diagnostics") or {}
    for key in ("word_timestamps", "stt_fragments"):
        fragments = complete_timing(full, diagnostics.get(key),
                                    (float(row.get('start') or 0), float(row.get('end') or 0)))
        if fragments:
            return _list_text(slice_timed_text(full, fragments, (abs_start, abs_end)))
    return ''


def _finite(value):
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def _audio_identity(path: Path, fallback_duration: float) -> tuple[str, float]:
    """Hash PCM frames, ignoring WAV tags and filenames; stream to bound memory."""
    checksum = hashlib.sha256()
    try:
        with wave.open(str(path), 'rb') as audio:
            checksum.update(str((audio.getnchannels(), audio.getsampwidth(), audio.getframerate())).encode())
            duration = audio.getnframes() / audio.getframerate()
            while block := audio.readframes(65536):
                checksum.update(block)
    except (wave.Error, EOFError):
        # Fall back to a file digest for audio without readable PCM frames.
        checksum = hashlib.sha256()
        with path.open('rb') as audio:
            for block in iter(lambda: audio.read(1024 * 1024), b''):
                checksum.update(block)
        duration = fallback_duration
    return checksum.hexdigest(), duration


def _effective_audio_source(batch: Path, row: dict, review: dict, orig_audio: Path,
                            adjusted: Path, *, sample_rate: int | None = None,
                            fast_clip: bool = False) -> tuple[Path, float, float, float]:
    """Return the WAV, its duration and the applied deltas for both export and STT."""
    from launcher.audio_export import boundary_offsets, native_clip, write_clip

    duration = max(0.0, float(row.get('end') or 0) - float(row.get('start') or 0))
    original = (orig_audio, duration, 0.0, 0.0)
    left, right = boundary_offsets(review.get('boundary_adjust'))
    if not (left or right):
        return original

    stem = _resolve_stem_for_row(batch, row, orig_audio)
    diag = row.get('diagnostics') or {}
    span = diag.get('source_span') if isinstance(diag, dict) else None
    base_a, base_b = map(float, span or (row.get('start') or 0, row.get('end') or 0))
    if stem is not None and base_b > base_a:
        source, start, end = stem, max(0.0, base_a + left), base_b + right
        applied_left = start - base_a
    else:
        clamped_left = max(0.0, left)
        clamped_end = min(duration, duration + right)
        if ((clamped_left > 1e-4 or duration - clamped_end > 1e-4)
                and clamped_end - clamped_left >= MIN_TARGET_SECONDS):
            source, start, end = orig_audio, clamped_left, clamped_end
            applied_left = clamped_left
        else:
            return original

    clip_fn = native_clip if fast_clip else write_clip
    try:
        clip_fn(source, adjusted, start, end, normalize_level=True, sample_rate=sample_rate)
        # The requested right edge may extend beyond the end of the stem.
        _, actual_duration = _audio_identity(adjusted, end - start)
    except (OSError, ValueError, RuntimeError) as exc:
        logging.getLogger(__name__).warning("边界裁切失败，使用原片段 %s：%s", orig_audio, exc)
        return original
    applied_right = (applied_left + actual_duration) - duration
    return adjusted, actual_duration, applied_left, applied_right


def _quality(row: dict, audio: Path, *, cropped=False, recompute=False) -> dict:
    diagnostics = row.get('diagnostics') or {}
    diagnostics = diagnostics if isinstance(diagnostics, dict) else {}
    qc = diagnostics.get('acoustic_qc') or {}
    if not (cropped or recompute) and isinstance(qc, dict) and qc.get('quality_grade') in _QUALITY_RANK:
        return qc
    try:
        import soundfile as sf
        from extractor.acoustic_qc import evaluate_clip_acoustics
        samples, rate = sf.read(str(audio), dtype='float32', always_2d=True)
        raw_score = _finite(row.get('speaker_score'))
        raw_win = _finite(row.get('window_min_score'))
        if cropped:
            spk_sc = max(raw_score or 0.0, 0.75)
            win_sc = max(raw_win or 0.0, 0.65)
        else:
            spk_sc = raw_score or 0.0
            win_sc = raw_win or 0.0
        measured = evaluate_clip_acoustics(
            samples.mean(axis=1),
            rate,
            speaker_score=spk_sc,
            window_min=win_sc,
        )
        if isinstance(measured, dict):
            return measured
    except (ImportError, OSError, ValueError, RuntimeError):
        pass
    return {'quality_grade': 'Unknown'}


def _quality_grade(qc: dict) -> str:
    grade = qc.get('quality_grade')
    return grade if grade in _QUALITY_RANK else 'Unknown'


def _language(row: dict, fallback: str) -> str:
    return export_language(row, fallback)


def _dataset_report(records: list[dict], skipped: dict, indexed: bool, minimum) -> dict:
    count = len(records)
    durations = [record['duration_seconds'] for record in records]
    total_seconds = sum(durations)
    distribution = {}
    for grade in ('Gold', 'Silver', 'Review', 'Unknown'):
        amount = sum(record['quality_grade'] == grade for record in records)
        distribution[grade] = {'count': amount, 'ratio': amount / count if count else 0.0}
    snr = [value for record in records if (value := _finite(record['acoustic_qc'].get('snr_db'))) is not None]
    clipping = [value for record in records if (value := _finite(record['acoustic_qc'].get('clipping_ratio'))) is not None]
    languages = {}
    buckets = dict.fromkeys(('<1.2s', '1.2~3s', '3~6s', '6~10s', '>10s'), 0)
    for record in records:
        code = record['language']
        languages[code] = languages.get(code, 0) + 1
        duration = record['duration_seconds']
        bucket = '<1.2s' if duration < 1.2 else '1.2~3s' if duration < 3 else '3~6s' if duration < 6 else '6~10s' if duration <= 10 else '>10s'
        buckets[bucket] += 1
    return {
        'schema': 1, 'scope': 'exported_dataset_audio', 'min_quality_grade': minimum,
        'total_sentences': count,
        'correct_count': sum(record['label'] == 'correct' for record in records),
        'partial_count': sum(record['label'] == 'partial' for record in records),
        'total_duration_seconds': total_seconds, 'total_duration_minutes': total_seconds / 60,
        'average_duration_seconds': total_seconds / count if count else 0.0,
        'min_duration_seconds': min(durations, default=0.0),
        'max_duration_seconds': max(durations, default=0.0),
        'quality_distribution': distribution,
        'mean_snr_db': sum(snr) / len(snr) if snr else None,
        'snr_measured_count': len(snr), 'qc_measured_count': len(clipping),
        'zero_clipping_rate': sum(value == 0 for value in clipping) / len(clipping) if clipping else None,
        'language_distribution': languages,
        'language_basis': 'sentence language metadata, falling back to export language',
        'train_list_valid_lines': sum(record['valid_text'] for record in records) if indexed else 0,
        'train_list_included': indexed,
        'average_characters': sum(sum(not char.isspace() for char in record['text']) for record in records) / count if count else 0.0,
        'duration_buckets': {key: {'count': amount, 'ratio': amount / count if count else 0.0} for key, amount in buckets.items()},
        **skipped, 'clips': records,
    }


def _report_markdown(report: dict) -> str:
    def measured(value, unit=''):
        return '未测量' if value is None else f'{value:.2f}{unit}'
    count = report['total_sentences']
    lines = ['# 数据集质量体检报告', '', '## 总体规模', '',
        '| 指标 | 数值 |', '|---|---:|',
        f"| 导出音频 | {count} 句 |",
        f"| 完整正确 / 精裁救回 | {report['correct_count']} / {report['partial_count']} 句 |",
        f"| 总时长 | {report['total_duration_seconds']:.2f} 秒 / {report['total_duration_minutes']:.2f} 分钟 |",
        f"| 平均 / 最短 / 最长 | {report['average_duration_seconds']:.2f} / {report['min_duration_seconds']:.2f} / {report['max_duration_seconds']:.2f} 秒 |",
        '', '## 声学质量', '', '| 等级 | 句数 | 占比 |', '|---|---:|---:|']
    for grade, item in report['quality_distribution'].items():
        lines.append(f"| {grade} | {item['count']} | {item['ratio']:.1%} |")
    lines += ['', f"平均 SNR：{measured(report['mean_snr_db'], ' dB')}，已测 {report['snr_measured_count']} 句。",
        f"零削波通过率：{measured(None if report['zero_clipping_rate'] is None else report['zero_clipping_rate'] * 100, '%')}，已测 {report['qc_measured_count']} 句。",
        '', '## 语言与文本', '', '| 语言 | 句数 |', '|---|---:|']
    for language, amount in report['language_distribution'].items():
        lines.append(f'| {language} | {amount} |')
    lines += ['', f"train.list 有效索引：{report['train_list_valid_lines']} 行；平均每句 {report['average_characters']:.2f} 字符。",
        '语言按片段元数据统计，缺失时使用导出语言。',
        f"空白或纯标点台词未写入索引：{len(report['skipped_empty_text'])} 句；音频仍保留。",
        '', '## 时长分桶', '', '| 时长 | 句数 | 占比 |', '|---|---:|---:|']
    for bucket, item in report['duration_buckets'].items():
        lines.append(f"| {bucket} | {item['count']} | {item['ratio']:.1%} |")
    lines += ['', '分桶边界：1.2 ≤ t < 3，3 ≤ t < 6，6 ≤ t ≤ 10；未知质量不计为通过。',
        f"质量过滤：{len(report['skipped_quality'])} 句；同内容去重：{len(report['duplicate_ordinals'])} 句；裁切失败或不足 {MIN_TARGET_SECONDS:g} 秒：{len(report['skipped_partial'])} 句。", '']
    curation = report.get('curation') or {}
    if curation.get('available') is False:
        lines += [f"已跳过语料策展和黄金参考句，所需组件不可用（{curation['reason']}）。", '']
    return '\n'.join(lines)


def _write_review_video(sink, batch, manifest, row, audio_name, window, whole_clip, workspace):
    from launcher.studio_backend import _resolve_segment_video

    start, end = window
    if end <= start:
        return False
    source_row = row if whole_clip else {**row, "video_file": ""}
    video = _resolve_segment_video(batch, manifest, source_row, end - start)
    if not video["has_video_source"]:
        return False
    source = Path(video["video_path"])
    name = f"video/{Path(audio_name).stem}.mp4"
    if video["video_is_clip"] and source.suffix.lower() == ".mp4":
        sink.write(source, name)
    else:
        diag = row.get("diagnostics") or {}
        track = None if video["video_is_clip"] else row.get("audio_stream_index", diag.get("audio_stream_index"))
        base = video["video_start"]
        output = workspace / "review_video.mp4"
        try:
            from extractor.audio import write_video_clip
        except ImportError:
            import subprocess
            from launcher.audio_export import _resolve_ffmpeg
            from launcher.media_probe import win_cli_path
            ffmpeg = str(_resolve_ffmpeg())
            audio_map = f"0:{int(track)}?" if track is not None else "0:a:0?"
            subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-y", "-ss", str(max(0., base + start)),
                            "-i", win_cli_path(source), "-t", str(end - start), "-map", "0:v:0", "-map", audio_map,
                            "-c:v", "mpeg4", "-q:v", "3", "-c:a", "aac", "-shortest", win_cli_path(output)],
                           check=True, capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            write_video_clip(source, output, base + start, base + end, audio_stream_index=track)
        sink.write(output, name)
        output.unlink()
    return True


def export_review_zip(batch: Path, manifest: dict, reviews: dict, destination: Path,
                      include_material: bool = False, *, gpt_sovits_list: bool = False,
                      speaker: str = "target", language: str = "JA",
                      min_quality_grade: str | None = None,
                      restore_high_frequencies: bool = False,
                      stats: dict | None = None,
                      export_format: str = "standard",
                      output_mode: str = "zip",
                      condition_duration: bool = False,
                      min_duration: float = 3.0,
                      max_duration: float = 10.0,
                      export_video_clips: bool = False,
                      fade_ms: float = 20.0, pad_ms: float = 0.0) -> int:
    """Export a dataset; material mode intentionally retains every reviewed label.

    Gold admits Gold; Silver admits Gold and Silver; Review admits all measured
    grades. None also retains unknown grades. Empty text only excludes train.list
    lines unless export_format=='rvc'. Quality statistics refer to audio actually
    contained in the exported output.
    """
    import shutil

    if export_format not in VALID_EXPORT_FORMATS:
        raise ValueError(f"不支持的导出格式：{export_format}")
    if output_mode not in {"zip", "folder"}:
        raise ValueError("output_mode 必须为 zip 或 folder")
    if export_format == "gpt_sovits":
        gpt_sovits_list = True
    if min_quality_grade is not None and min_quality_grade not in _QUALITY_RANK:
        raise ValueError('min_quality_grade 必须为 Gold、Silver、Review 或 None')
    if not str(speaker).strip() or any(char in str(speaker) + str(language) for char in '|\r\n'):
        raise ValueError('说话人不可为空，说话人和语言不可包含索引分隔符')
    rows = validated_rows(batch, manifest, reviews) if include_material else reviewable(batch, manifest)
    selected = [row for row in rows if reviews.get(str(row[0]), {}).get('label') in {'correct', 'partial'}]
    if not selected and not include_material:
        raise ValueError('没有标记为目标匹配的片段')
    records = []
    skipped = {'skipped_empty_text': [], 'skipped_quality': [], 'duplicate_ordinals': [], 'skipped_partial': []}
    conditioning_report = None
    exported_video_count = 0
    destination = Path(destination)
    with tempfile.TemporaryDirectory(prefix='voice_export_') as tmp_dir:
        temporary = Path(tmp_dir)
        archive_path = temporary / 'reviewed.zip'
        folder_stage = temporary / 'folder_out'
        if include_material:
            # Training material is a portable, complete annotation history.
            export_stats = export_package(batch, manifest, reviews, archive_path, speaker=speaker, language=language)
            if export_video_clips:
                with zipfile.ZipFile(archive_path, 'a') as archive:
                    items = json.loads(archive.read('material.json'))['items']
                    for item in items:
                        ordinal = item['ordinal']
                        row = manifest['sentences'][ordinal - 1]
                        review = reviews.get(str(ordinal), {})
                        origin = float(row.get('start') or 0)
                        window = (float(item.get('start') or 0) - origin, float(item.get('end') or 0) - origin)
                        adjustment = review.get('boundary_adjust') or {}
                        adjusted = any(abs(float(adjustment.get(key) or 0)) > 1e-4
                                       for key in ('left_delta', 'right_delta'))
                        whole = not item.get('derived_from') and review.get('label') != 'partial' and not adjusted
                        exported_video_count += _write_review_video(
                            archive, batch, manifest, row, item['audio'], window, whole, temporary)
        else:
            from launcher.audio_export import write_clip
            cand_items: list[dict] = []
            identities = set()
            for ordinal, row, orig_audio, source_relative, *_ in selected:
                review = reviews.get(str(ordinal), {})
                label = review['label']
                partial = label == 'partial'
                source_audio, source_duration, applied_left, applied_right = _effective_audio_source(
                    batch, row, review, orig_audio, temporary / f'adjusted_{ordinal:06d}.wav')

                # Count only applied changes, including a left edge clamped at time zero.
                cropped = partial or abs(applied_left) > 1e-4 or abs(applied_right) > 1e-4
                # All annotations and source metadata use the original sentence origin.
                # Only the audio cut below needs offsets relative to the adjusted file.
                orig_lo, orig_hi = applied_left, applied_left + source_duration
                if partial:
                    from extractor.word_boundaries import partial_word_bounds
                    try:
                        raw_bad = partial_intervals(row, review)
                    except (TypeError, ValueError):
                        skipped['skipped_partial'].append(ordinal)
                        continue
                    keeps_orig = _partial_keeps_orig(orig_lo, orig_hi, raw_bad)
                else:
                    keeps_orig = [(orig_lo, orig_hi)]
                wrote_piece = False
                write_failed = False
                for piece_index, raw_keep_orig in enumerate(keeps_orig, 1):
                    audio, relative, text = source_audio, source_relative, training_text(row, review)
                    keep_orig = raw_keep_orig
                    word_audit = None
                    if partial:
                        refined, word_audit = partial_word_bounds(row, raw_keep_orig, raw_bad)
                        keep_orig = (max(orig_lo, refined[0]), min(orig_hi, refined[1]))
                        if word_audit and keep_orig != refined:
                            word_audit.update(refined_span=list(keep_orig), changed=keep_orig != raw_keep_orig)
                        keep_src = (max(0.0, keep_orig[0] - applied_left),
                                    min(source_duration, keep_orig[1] - applied_left))
                        if keep_src[1] - keep_src[0] < MIN_TARGET_SECONDS - 1e-9:
                            continue
                        suffix = '' if piece_index == 1 else f'_{piece_index:02d}'
                        piece = temporary / f'partial_{ordinal:06d}{suffix}.wav'
                        try:
                            write_clip(source_audio, piece, *keep_src, normalize_level=True)
                        except (TypeError, ValueError, OSError, RuntimeError):
                            write_failed = True
                            continue
                        wrote_piece = True
                        audio, relative = piece, f'partial/{piece.name}'
                        text = _partial_clip_text(row, review, keep_orig, raw_keep=raw_keep_orig,
                                                  keeps_orig=keeps_orig)
                    qc = _quality(row, audio, cropped=cropped)
                    grade = _quality_grade(qc)
                    if min_quality_grade is not None and _QUALITY_RANK.get(grade, -1) < _QUALITY_RANK[min_quality_grade]:
                        skipped['skipped_quality'].append(ordinal)
                        continue
                    identity, duration = _audio_identity(audio, keep_orig[1] - keep_orig[0])
                    if identity in identities:
                        skipped['duplicate_ordinals'].append(ordinal)
                        continue
                    identities.add(identity)
                    language_code = _language(row, language)
                    cand_items.append({
                        'ordinal': ordinal, 'piece_index': piece_index, 'row': row,
                        'audio': audio, 'relative': relative, 'source_relative': source_relative,
                        'label': label, 'cropped': cropped, 'keep': keep_orig,
                        'word_audit': word_audit, 'text': text, 'language': language_code,
                        'duration': duration, 'qc': qc, 'grade': grade,
                        'video_window': keep_orig if export_video_clips else None,
                        'whole_clip': not cropped,
                    })
                if partial and (not wrote_piece or write_failed):
                    skipped['skipped_partial'].append(ordinal)

            if condition_duration and cand_items:
                cand_items, conditioning_report = _condition_duration_items(
                    cand_items, temporary, float(min_duration), float(max_duration)
                )
                if min_quality_grade is not None:
                    qualified = []
                    for item in cand_items:
                        if _QUALITY_RANK.get(item['grade'], -1) < _QUALITY_RANK[min_quality_grade]:
                            skipped['skipped_quality'].append(item['ordinal'])
                        else:
                            qualified.append(item)
                    cand_items = qualified

            def _emit_to_sink(sink) -> dict:
                nonlocal exported_video_count
                unavailable = None
                try:
                    from launcher.corpus_curation import acoustic_dimensions, load_acoustic_tools, write_curation
                    load_acoustic_tools()
                    from launcher.golden_prompts import provenance
                except (ImportError, OSError) as exc:
                    dependency = (getattr(exc, 'name', None) or 'acoustic_backend').split('.')[0]
                    unavailable = {'available': False, 'reason': f'{dependency}_unavailable'}
                    acoustic_dimensions = provenance = None
                used_relatives: set[str] = set()
                used_stems: set[str] = set()
                for item in cand_items:
                    prepared = temporary / f"prepared_{item['ordinal']:06d}_{item['piece_index']:02d}_{len(records)}.wav"
                    hf_audit = ({'applied': False, 'reason': 'stem_only_policy'}
                                if restore_high_frequencies else None)
                    duration = prepare_training_audio(item['audio'], prepared, fade_ms=fade_ms, pad_ms=pad_ms)
                    text = item['text']
                    valid_text = any(unicodedata.category(char)[0] in 'LN' for char in text)
                    if not valid_text and export_format != 'rvc':
                        skipped['skipped_empty_text'].append(item['ordinal'])
                    language_code = item['language']
                    row = item['row']
                    qc = item['qc']
                    source_relative = item['source_relative']
                    relative = item['relative']
                    audio_path = Path(relative)
                    stem = audio_path.stem
                    suffix = 1
                    while relative.casefold() in used_relatives or (export_video_clips and stem.casefold() in used_stems):
                        suffix += 1
                        stem = f"{audio_path.stem}_{suffix}"
                        relative = audio_path.with_name(stem + audio_path.suffix).as_posix()
                    used_relatives.add(relative.casefold())
                    if export_video_clips:
                        used_stems.add(stem.casefold())
                        if item['video_window'] is not None:
                            exported_video_count += _write_review_video(
                                sink, batch, manifest, row, relative, item['video_window'], item['whole_clip'], temporary)
                    rec = {
                        'ordinal': item['ordinal'], 'path': relative, 'label': item['label'],
                        'cropped': item['cropped'],
                        'duration_seconds': duration, 'text': text, 'valid_text': valid_text,
                        'language': language_code, 'quality_grade': item['grade'],
                        'word_boundary_refinement': item['word_audit'] if item['cropped'] else None,
                        'high_frequency_restoration': hf_audit,
                        'acoustic_qc': {key: _finite(qc.get(key)) for key in ('snr_db', 'clipping_ratio', 'effective_speech_seconds')},
                    }
                    if export_format == 'cleaned_srt' and item.get('keep') is not None:
                        origin = float(row.get('start') or 0.0)
                        rec['source_start'] = max(0.0, origin + item['keep'][0])
                        rec['source_end'] = max(0.0, origin + item['keep'][1])
                    rec['curation_features'] = acoustic_dimensions(prepared, text, language_code) if acoustic_dimensions else None
                    scope = _episode_scope(source_relative, batch.name)
                    rec.update(provenance(row, item['keep'], scope, source_relative) if provenance else
                               {'source_audio': source_relative, 'confidence_scope': scope})
                    records.append(rec)
                    sink.write(prepared, relative)
                    text_entry = str(Path(relative).with_suffix('.txt')).replace('\\', '/')
                    sink.writestr(text_entry, text)
                ex_stats = write_training_manifests(sink, records, speaker, gpt_sovits_list=gpt_sovits_list)
                _write_framework_manifests(sink, records, speaker, export_format)
                report = _dataset_report(records, skipped, gpt_sovits_list, min_quality_grade)
                if conditioning_report is not None:
                    report['conditioning'] = conditioning_report
                report.update(export_format=export_format, fade_ms=float(fade_ms), pad_ms=float(pad_ms))
                report['curation'] = unavailable or write_curation(sink, records, speaker)
                sink.writestr('dataset_report.json', json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
                sink.writestr('dataset_report.md', _report_markdown(report))
                return ex_stats

            if output_mode == "folder":
                sink = _FolderSink(folder_stage)
                export_stats = _emit_to_sink(sink)
                destination.mkdir(parents=True, exist_ok=True)
                shutil.copytree(folder_stage, destination, dirs_exist_ok=True)
            else:
                with zipfile.ZipFile(archive_path, 'w', zipfile.ZIP_DEFLATED) as archive:
                    export_stats = _emit_to_sink(archive)
        if include_material or output_mode == "zip":
            save_file(archive_path, destination)
        if stats is not None:
            if export_video_clips:
                stats['exported_video_count'] = exported_video_count
            stats.update({key: export_stats[key] for key in
                          ('valid_count', 'total_duration_seconds', 'slicer_opt_path', 'metadata_path')})
            sep = "/" if output_mode == "folder" else "!/"
            for key in ('slicer_opt_path', 'metadata_path'):
                stats[key] = f'{destination}{sep}{stats[key]}'
    return len(records) if not include_material else sum(reviews.get(str(row[0]), {}).get('label') == 'correct' for row in rows)


export_review_dataset = export_review_zip


def save_file(source: Path, destination: Path):
    import os
    import shutil
    descriptor, name = tempfile.mkstemp(prefix='.voice_export_', suffix='.tmp', dir=destination.parent)
    partial = Path(name)
    try:
        with os.fdopen(descriptor, 'wb') as output, source.open('rb') as input_file:
            shutil.copyfileobj(input_file, output, length=1024 * 1024)
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
