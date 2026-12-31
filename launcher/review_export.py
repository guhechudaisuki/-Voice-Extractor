"""Export reviewed audio and optional portable material without a web service."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import json
import math
import os
import re
import tempfile
import unicodedata
import zipfile

from launcher.audio_export import (_audio_identity, _effective_audio_source, _partial_keeps_orig,
                                   stt_edit_signature as _stt_edit_signature, validate_export_destination)
from launcher.corpus_worker import _row_speaker, validate_review_audio
from launcher.training_material import (aligned_words, export_package, partial_intervals, partial_keep_segments,
                                        reviewable, validated_rows, training_text,
                                        prepare_training_audio, write_training_manifests, export_language)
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


@contextmanager
def _folder_export(destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.voice_export_', dir=destination.parent) as directory:
        staged = Path(directory) / 'dataset'
        yield _FolderSink(staged)
        # The user may have populated the directory while the export was running.
        validate_export_destination(destination, (), folder=True)
        existed = destination.exists()
        if existed:
            destination.rmdir()
        try:
            os.replace(staged, destination)
        except BaseException:
            if existed:
                destination.mkdir(exist_ok=True)
            raise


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


def _kaldi_speaker(speaker: str) -> str:
    return re.sub(r"\s+", "_", speaker.strip()) or "target"


def _srt_timing(item: dict, manifest=None, media_ids=None) -> dict:
    row = item['row']
    diag = row.get('diagnostics') or {}
    manifest = manifest or {}
    media = str(row.get('source_media') or diag.get('source_media')
                or (manifest.get('source_media_map') or {}).get(row.get('target'))
                or manifest.get('source_media') or '').strip()
    episode = row.get('target_index')
    if episode is None:
        episode = row.get('target') or row.get('episode') or media
        if episode:
            episode = Path(str(episode).replace('\\', '/')).name
        else:
            parent = Path(_episode_scope(item['source_relative']) or "")
            label = row.get("speaker_label") or diag.get("speaker_label")
            episode = parent.parent.name if parent.name == label else parent.name
    timing = {'episode': episode}
    if item['keep'] is not None and not (row.get('is_merged_clip') or diag.get('is_merged_clip')):
        origin = float(row.get('start') or 0.0)
        # Retain the untrimmed origin. A local cut into a loose WAV is not a media timestamp.
        timing['source_origin'] = origin
        if media:
            # Share an opaque ID across speakers without publishing local paths in the report.
            media = Path(media)
            timing['source_media_id'] = (media_ids.setdefault(media, len(media_ids) + 1)
                                         if media_ids is not None else media.name)
        timing['source_start'] = max(0.0, origin + item['keep'][0])
        timing['source_end'] = max(0.0, origin + item['keep'][1])
    return timing


def _write_framework_manifests(sink, records: list[dict], speaker: str, export_format: str) -> None:
    """Write extra framework-specific index files when opted into a non-standard format."""
    if export_format in {"standard", "gpt_sovits"}:
        return
    if export_format == "cosyvoice2":
        speaker = _kaldi_speaker(speaker)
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
        episodes = {}
        for rec in records:
            if not str(rec.get("text") or "").strip():
                continue
            # Only a shared media file gives clips a common clock. Loose WAVs keep input order.
            media = rec.get("source_media_id") or str(rec.get("source_media") or "").strip()
            episode = rec.get("episode") if media else None
            if media and episode is None:
                scope = rec.get("confidence_scope") or _episode_scope(rec.get("source_audio") or rec.get("path"))
                episode = Path(scope or "").name
            episodes.setdefault((rec.get("batch_id"), episode, media), []).append(rec)
        for (_, _, media), group in episodes.items():
            episode_offset = last_end + 0.2 if srt_blocks else 0.0
            if media:
                group.sort(key=lambda r: r["source_start"] if r.get("source_start") is not None
                           and not r.get("is_merged_clip") else math.inf)
            for rec in group:
                start = rec.get("source_start")
                stop = rec.get("source_end")
                span = float(stop) - float(start) if start is not None and stop is not None else 0.0
                dur = max(0.1, float(rec.get("duration_seconds") or span))
                if not media or start is None or rec.get("is_merged_clip"):
                    st = last_end + (0.2 if srt_blocks else 0.0)
                else:
                    st = episode_offset + float(start)
                    if span > 0:
                        dur = span
                end = st + dur
                last_end = max(last_end, end)
                txt = str(rec["text"]).strip()
                srt_blocks.append(f"{len(srt_blocks)+1}\n{_srt_timestamp(st)} --> {_srt_timestamp(end)}\n{txt}\n")
        sink.writestr("cleaned_verified.srt", "\n".join(srt_blocks))


def _has_valid_text(text: str) -> bool:
    return any(unicodedata.category(char)[0] in 'LN' for char in text)


def _split_long_audio_valleys(audio: Path, text: str, scratch: Path, prefix: str,
                              min_dur: float, max_dur: float, *, words=()) -> list[tuple[Path, str, float]]:
    import numpy as np
    import soundfile as sf
    from extractor.timed_text import slice_timed_text

    if text and not words:
        return [(audio, text, 0.0)]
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
    # Only the gaps between two verified words are legal cuts for labelled audio.
    gaps = [(a["end"], b["start"]) for a, b in zip(words, words[1:])]
    cuts = [0.0]
    cur = 0.0
    while dur - cur > max_dur:
        limit = min(cur + max_dur, dur - 0.5)
        win = [t for t in valleys if cur + min_dur <= t <= limit
               and (not words or any(cur < a <= t <= b for a, b in gaps))]
        if win:
            nxt = win[-1]
        elif words:
            candidates = [min(limit, (a + b) / 2) for a, b in gaps
                          if cur < a <= limit and (a + b) / 2 >= cur + 0.5]
            if not candidates:
                break
            nxt = candidates[-1]
        else:
            nxt = min(limit, max(cur + min_dur, min(dur - min_dur, cur + max_dur * 0.85)))
        if nxt - cur < 0.5:
            break
        cuts.append(nxt)
        cur = nxt
    cuts.append(dur)
    if len(cuts) <= 2:
        return [(audio, text, 0.0)]
    spans = list(zip(cuts, cuts[1:]))
    texts = [slice_timed_text(text, words, span) for span in spans] if words else [""] * len(spans)
    if words and not all(_has_valid_text(part) for part in texts):
        return [(audio, text, 0.0)]
    out: list[tuple[Path, str, float]] = []
    for seg_i, (a, b) in enumerate(spans):
        s0, s1 = max(0, round(a * rate)), min(len(samples), round(b * rate))
        seg_path = scratch / f"{prefix}_split_{seg_i:02d}.wav"
        sf.write(str(seg_path), samples[s0:s1], rate, subtype="PCM_16")
        out.append((seg_path, texts[seg_i], s0 / rate))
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


def _condition_duration_items(items: list[dict], scratch: Path, min_dur: float, max_dur: float,
                              allow_concat: bool = True, *, srt_context=None) -> tuple[list[dict], dict]:
    """Split overlong monologues at quiet valleys and concatenate short (<min_dur) turns cleanly."""
    import numpy as np
    import soundfile as sf

    expanded: list[dict] = []
    split_count = unsplit_no_word_timing = 0
    if not (math.isfinite(max_dur) and 0 < min_dur <= max_dur):
        raise ValueError("规整时长范围无效")
    for idx, item in enumerate(items):
        dur = float(item["duration"])
        if dur > max_dur:
            window = item.get("keep") or item.get("video_window")
            text = item["text"]
            words = []
            if text:
                row = item["row"]
                offset = float(row.get("start") or 0) + (window or (0,))[0]
                words = aligned_words(row, text, offset, offset + dur)
                if not words:
                    unsplit_no_word_timing += 1
                    expanded.append(item)
                    continue
                words = [dict(w, start=w["start"]-offset, end=w["end"]-offset) for w in words]
            parts = _split_long_audio_valleys(item["audio"], text, scratch, f"cond_{idx:05d}",
                                              min_dur, max_dur, words=words)
            if len(parts) > 1:
                split_count += 1
                for p_idx, (p_wav, p_txt, offset) in enumerate(parts):
                    info = sf.info(str(p_wav))
                    duration = info.frames / max(1, info.samplerate)
                    keep_orig = None
                    if window is not None:
                        start = window[0] + offset
                        keep_orig = (start, start + duration)
                    relative = f"conditioned/{item['ordinal']:06d}_p{item.get('piece_index', 1):02d}_s{p_idx:02d}.wav"
                    expanded.append(_conditioned_item(item, p_wav, duration, p_txt, relative, keep=keep_orig))
                continue
        expanded.append(item)

    # Capture each source interval after splitting, before training clips can join unrelated turns.
    if srt_context is not None:
        manifest, media_ids = srt_context
        for item in expanded:
            item["srt_cues"] = [{**_srt_timing(item, manifest, media_ids),
                                 "duration_seconds": item["duration"], "text": item["text"]}]

    report = {"enabled": True, "min_seconds": min_dur, "max_seconds": max_dur,
              "split_count": split_count, "concat_count": 0, "unsplit_no_word_timing": unsplit_no_word_timing}
    if not allow_concat:
        return expanded, {**report, "concat_skipped_for_video": True}

    merged: list[dict] = []
    buf: list[dict] = []

    def _flush_buf() -> None:
        if not buf:
            return
        if len(buf) == 1:
            merged.append(buf[0])
            buf.clear()
            return
        report["concat_count"] += 1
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
        relative = f"conditioned/{first['ordinal']:06d}_c{report['concat_count']:04d}_{len(buf):02d}.wav"
        merged.append(_conditioned_item(first, out_path, len(joined) / target_sr, combined_text, relative))
        merged[-1]["human_reviewed"] = all(entry.get("human_reviewed") is True for entry in buf)
        if srt_context is not None:
            merged[-1]["srt_cues"] = [cue for entry in buf for cue in entry["srt_cues"]]
        buf.clear()

    buf_dur = 0.0
    for item in expanded:
        dur = float(item["duration"])
        if dur >= min_dur or not _has_valid_text(item["text"]):
            _flush_buf()
            merged.append(item)
            buf_dur = 0.0
            continue
        if buf and (buf[0].get("speaker_label") != item.get("speaker_label")
                    or buf[0]["language"] != item["language"] or buf_dur + 0.25 + dur > max_dur):
            _flush_buf()
            buf_dur = 0.0
        buf.append(item)
        buf_dur = sum(e["duration"] for e in buf) + 0.25 * max(0, len(buf) - 1)
        if buf_dur >= min_dur:
            _flush_buf()
            buf_dur = 0.0
    _flush_buf()
    return merged, report


def _list_text(text: str) -> str:
    # GPT-SoVITS 训练清单按行解析，文本中的竖线与换行会破坏格式。
    return ' '.join(text.replace('|', '／').splitlines()).strip()


def _boundary_clip_text(row, review, keep, *, extended):
    """A whole-sentence transcript is usable only when its words prove the retained text."""
    from extractor.timed_text import complete_timing, slice_timed_text
    from extractor.word_boundaries import real_words

    # An explicitly cleared transcript is a decision, even when the original has timed words.
    if review.get("revised_text") is not None and (
            not review.get("boundary_stt_auto") or review.get("stt_edit_sig") == _stt_edit_signature(review)):
        revised = _list_text(str(review["revised_text"]))
        return revised if _has_valid_text(revised) else ""
    diagnostics = row.get("diagnostics") or {}
    if extended or row.get("timing_estimated") or diagnostics.get("timing_estimated"):
        return ""
    raw = diagnostics.get("word_timestamps") or row.get("word_timestamps")
    if not isinstance(raw, list) or not raw:
        return ""
    words = real_words(raw)
    if len(words) != len(raw):
        return ""
    start, end = float(row.get("start") or 0), float(row.get("end") or 0)
    full = training_text(row)
    timed = complete_timing(full, words, (start, end))
    if not timed:
        return ""
    return _list_text(slice_timed_text(full, timed, (start + keep[0], start + keep[1])))


def _partial_text_parts(review: dict) -> list[str]:
    explicit = str(review.get("partial_text") or "").strip()
    if not explicit:
        return []
    parts = explicit.replace('；；', ';;').split(';;')
    if len(parts) == 1:
        lines = [line.strip() for line in explicit.splitlines() if line.strip()]
        if len(lines) > 1:
            return lines
    return parts


def _partial_clip_text(row: dict, review: dict, keep: tuple[float, float],
                       raw_keep: tuple[float, float] | None = None,
                       keeps_orig: list[tuple[float, float]] | None = None,
                       raw_slots: list[tuple[float, float]] | None = None,
                       parts: list[str] | None = None) -> str:
    """Prefer explicit crop text and complete, genuinely timed ASR units.

    A superseded auto transcript falls back to the source transcript. Never
    infer text from duration ratios or translated subtitles.
    """
    candidates = (keep, raw_keep) if raw_keep is not None else (keep,)
    if raw_keep is not None:
        # Text entered before expanding a boundary is keyed by the original clean interval.
        duration = float(row.get('end') or 0) - float(row.get('start') or 0)
        original = (max(0.0, raw_keep[0]), min(duration, raw_keep[1]))
        if original != raw_keep and original[0] < original[1]:
            candidates += (original,)
    stale_auto = (review.get("partial_stt_auto") and "stt_edit_sig" in review
                  and review["stt_edit_sig"] != _stt_edit_signature(review))
    if stale_auto:
        parts = []
    elif parts is None:
        parts = _partial_text_parts(review)
    if parts:
        # A manual edit can supersede the individual STT results. Match it to
        # the retained intervals before word-boundary refinement.
        keeps = keeps_orig if keeps_orig is not None else partial_keep_segments(row, review)
        if len(parts) == len(keeps):
            for cand in candidates:
                if cand in keeps:
                    return _list_text(parts[keeps.index(cand)])
            if len(parts) == 1 and max(keep[0], keeps[0][0]) < min(keep[1], keeps[0][1]):
                return _list_text(parts[0])
        elif raw_slots and len(parts) == len(raw_slots):
            start, end = raw_keep or keep
            overlaps = [min(end, b) - max(start, a) for a, b in raw_slots]
            best = max(overlaps)
            if best > 0 and overlaps.count(best) == 1:
                return _list_text(parts[overlaps.index(best)])
    pieces = () if stale_auto else review.get('partial_texts') or ()
    for item in pieces:
        if not isinstance(item, dict) or item.get('text') is None:
            continue
        item_start, item_end = item.get('start'), item.get('end')
        for cand in candidates:
            if (item_start == cand[0] and item_end == cand[1]) or (
                isinstance(item_start, (int, float)) and isinstance(item_end, (int, float))
                and abs(float(item_start) - cand[0]) <= 0.05 and abs(float(item_end) - cand[1]) <= 0.05
            ):
                text = _list_text(str(item['text']))
                if text or not parts:
                    return text
    abs_start = float(row.get("start") or 0) + float(keep[0])
    abs_end = float(row.get("start") or 0) + float(keep[1])
    full = (_list_text(str(review['revised_text'])) if review.get('revised_text') is not None
            and not (stale_auto and review.get('boundary_stt_auto'))
            else training_text(row, review))
    from extractor.timed_text import complete_timing, slice_timed_text
    diagnostics = row.get("diagnostics") or {}
    for key in ("word_timestamps", "stt_fragments"):
        fragments = complete_timing(full, diagnostics.get(key),
                                    (float(row.get('start') or 0), float(row.get('end') or 0)))
        if fragments:
            text = _list_text(slice_timed_text(full, fragments, (abs_start, abs_end)))
            if text or not parts:
                return text
    return full if stale_auto else ''


def _finite(value):
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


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


def _language(row: dict, fallback: str, review=None) -> str:
    return export_language(row, fallback, review)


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
        'language_basis': 'matching edit language, sentence language metadata, then export language',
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
        '语言优先取当前编辑音频的识别结果，其次取原片段元数据，缺失时使用导出语言。',
        f"空白或纯标点台词未写入索引：{len(report['skipped_empty_text'])} 句；音频仍保留。",
        '', '## 时长分桶', '', '| 时长 | 句数 | 占比 |', '|---|---:|---:|']
    for bucket, item in report['duration_buckets'].items():
        lines.append(f"| {bucket} | {item['count']} | {item['ratio']:.1%} |")
    lines += ['', '分桶边界：1.2 ≤ t < 3，3 ≤ t < 6，6 ≤ t ≤ 10；未知质量不计为通过。',
        f"质量过滤：{len(report['skipped_quality'])} 句；同内容去重：{len(report['duplicate_ordinals'])} 句；裁切失败或不足 {MIN_TARGET_SECONDS:g} 秒：{len(report['skipped_partial'])} 句。", '']
    skipped_boundary = report.get('skipped_boundary')
    if skipped_boundary:
        skipped = (skipped_boundary if isinstance(skipped_boundary, dict) else
                   (f"{item['batch_id']} 第 {item['ordinal']} 段" for item in skipped_boundary))
        lines += [f"边界裁切失败，已跳过片段 {', '.join(map(str, skipped))}。", '']
    if report.get('pending_boundary_text'):
        ordinals = ', '.join(map(str, report['pending_boundary_text']))
        lines += [f"调整边界后缺少可靠台词，已保留音频，片段 {ordinals} 需补录台词。", '']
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
    if (not video["has_video_source"] and not whole_clip and row.get("video_file")
            and start >= 0 and end <= float(row.get("end") or 0) - float(row.get("start") or 0) + .001):
        # A portable batch may retain just the sentence MP4, with its own zero origin.
        video = _resolve_segment_video(batch, manifest, row, end - start)
    if not video["has_video_source"]:
        return False
    source = Path(video["video_path"])
    name = f"video/{Path(audio_name).stem}.mp4"
    if whole_clip and video["video_is_clip"] and source.suffix.lower() == ".mp4":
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
            from launcher.audio_export import _resolve_ffmpeg, video_start_offset
            from launcher.media_probe import win_cli_path
            ffmpeg = str(_resolve_ffmpeg())
            audio_map = f"0:{int(track)}?" if track is not None else "0:a:0?"
            seek = max(0., base + start) + video_start_offset(source)
            subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-y", "-ss", f"{seek:.6f}",
                            "-i", win_cli_path(source), "-t", str(end - start), "-map", "0:V:0", "-map", audio_map,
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
                      fade_ms: float = 20.0, pad_ms: float = 0.0,
                      allow_empty: bool = False) -> int:
    """Export a dataset; material mode intentionally retains every reviewed label.

    Gold admits Gold; Silver admits Gold and Silver; Review admits all measured
    grades. None also retains unknown grades. Empty text only excludes train.list
    lines unless export_format=='rvc'. Quality statistics refer to audio actually
    contained in the exported output.
    """
    if export_format not in VALID_EXPORT_FORMATS:
        raise ValueError(f"不支持的导出格式：{export_format}")
    if output_mode not in {"zip", "folder"}:
        raise ValueError("output_mode 必须为 zip 或 folder")
    validate_export_destination(destination, (batch,), folder=output_mode == "folder")
    if export_format == "gpt_sovits":
        gpt_sovits_list = True
    elif export_format == "cosyvoice2":
        speaker = _kaldi_speaker(speaker)
    if min_quality_grade is not None and min_quality_grade not in _QUALITY_RANK:
        raise ValueError('min_quality_grade 必须为 Gold、Silver、Review 或 None')
    if not str(speaker).strip() or any(char in str(speaker) + str(language) for char in '|\r\n'):
        raise ValueError('说话人不可为空，说话人和语言不可包含索引分隔符')
    validate_review_audio(manifest, reviews)
    rows = validated_rows(batch, manifest, reviews) if include_material else reviewable(batch, manifest)
    selected = [row for row in rows if reviews.get(str(row[0]), {}).get('label') in {'correct', 'partial'}]
    if not selected and not include_material and not allow_empty:
        raise ValueError('没有标记为目标匹配的片段')
    records = []
    skipped = {'skipped_empty_text': [], 'skipped_quality': [], 'duplicate_ordinals': [], 'skipped_partial': []}
    conditioning_report = None
    exported_video_count = 0
    destination = Path(destination)
    with tempfile.TemporaryDirectory(prefix='voice_export_') as tmp_dir:
        temporary = Path(tmp_dir)
        archive_path = temporary / 'reviewed.zip'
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
            pad_disabled_for_video = export_video_clips and float(pad_ms) > 0
            if export_video_clips:
                pad_ms = 0.0
            cand_items: list[dict] = []
            identities = set()
            for ordinal, row, orig_audio, source_relative, *_ in selected:
                review = reviews.get(str(ordinal), {})
                label = review['label']
                partial = label == 'partial'
                try:
                    source_audio, source_duration, applied_left, applied_right = _effective_audio_source(
                        batch, row, review, orig_audio, temporary / f'adjusted_{ordinal:06d}.wav')
                except ValueError as exc:
                    skipped.setdefault('skipped_boundary', {})[ordinal] = str(exc)
                    continue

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
                    parts = _partial_text_parts(review)
                    # A boundary trim or the duration filter can remove entire original slots.
                    raw_slots = partial_keep_segments(row, review) if parts and len(parts) != len(keeps_orig) else []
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
                                                  keeps_orig=keeps_orig, raw_slots=raw_slots, parts=parts)
                        if (export_format != 'rvc' and not text and parts and not review.get("partial_stt_auto")
                                and len(parts) not in (len(keeps_orig), len(raw_slots))):
                            raise ValueError(f"第 {ordinal} 段部分混入的手工台词分段数（{len(parts)}）"
                                             f"与保留段数（{len(keeps_orig)}）不一致，请先重新对齐台词后再导出")
                    elif cropped:
                        text = _boundary_clip_text(row, review, keep_orig,
                                                   extended=applied_left < -1e-4 or applied_right > 1e-4)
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
                    if cropped and not partial and not _has_valid_text(text) and export_format != 'rvc':
                        skipped.setdefault('pending_boundary_text', []).append(ordinal)
                    language_code = _language(row, language, review)
                    cand_items.append({
                        'ordinal': ordinal, 'piece_index': piece_index, 'row': row,
                        'speaker_label': _row_speaker(row),
                        'human_reviewed': review.get('human_reviewed', not review.get('auto_trusted')) is True,
                        'audio': audio, 'relative': relative, 'source_relative': source_relative,
                        'label': label, 'cropped': cropped, 'keep': keep_orig,
                        'word_audit': word_audit, 'text': text, 'language': language_code,
                        'duration': duration, 'qc': qc, 'grade': grade,
                        'video_window': keep_orig if export_video_clips else None,
                        'whole_clip': not cropped,
                    })
                if partial and (not wrote_piece or write_failed):
                    skipped['skipped_partial'].append(ordinal)

            srt_records = None
            media_ids = {}
            if condition_duration and cand_items:
                cand_items, conditioning_report = _condition_duration_items(
                    cand_items, temporary, float(min_duration), float(max_duration), allow_concat=not export_video_clips,
                    srt_context=(manifest, media_ids) if export_format == 'cleaned_srt' else None
                )
                if min_quality_grade is not None:
                    qualified = []
                    for item in cand_items:
                        if _QUALITY_RANK.get(item['grade'], -1) < _QUALITY_RANK[min_quality_grade]:
                            skipped['skipped_quality'].append(item['ordinal'])
                        else:
                            qualified.append(item)
                    cand_items = qualified
                if export_format == 'cleaned_srt':
                    srt_records = [cue for item in cand_items for cue in item['srt_cues']]

            if not cand_items and not allow_empty:
                if skipped.get('skipped_boundary'):
                    ordinal, error = next(iter(skipped['skipped_boundary'].items()))
                    raise ValueError(f"筛选后没有可导出的音频片段，第 {ordinal} 段{error}")
                raise ValueError("筛选后没有可导出的音频片段，请检查质量门槛和部分混入区间")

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
                    duration = prepare_training_audio(item['audio'], prepared, fade_ms=fade_ms, pad_ms=pad_ms)
                    text = item['text']
                    valid_text = _has_valid_text(text)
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
                        written = _write_review_video(
                            sink, batch, manifest, row, relative, item['video_window'], item['whole_clip'], temporary)
                        exported_video_count += int(bool(written))
                    rec = {
                        'ordinal': item['ordinal'], 'path': relative, 'label': item['label'],
                        'human_reviewed': item['human_reviewed'],
                        'cropped': item['cropped'],
                        'duration_seconds': duration, 'text': text, 'valid_text': valid_text,
                        'language': language_code, 'quality_grade': item['grade'],
                        'word_boundary_refinement': item['word_audit'] if item['cropped'] else None,
                        'acoustic_qc': {key: _finite(qc.get(key)) for key in ('snr_db', 'clipping_ratio', 'effective_speech_seconds')},
                    }
                    if export_format == 'cleaned_srt':
                        rec.update(_srt_timing(item, manifest, media_ids))
                    rec['curation_features'] = acoustic_dimensions(prepared, text, language_code) if acoustic_dimensions else None
                    scope = _episode_scope(source_relative, batch.name)
                    rec.update(provenance(row, item['keep'], scope, source_relative) if provenance else
                               {'source_audio': source_relative, 'confidence_scope': scope})
                    records.append(rec)
                    sink.write(prepared, relative)
                    text_entry = str(Path(relative).with_suffix('.txt')).replace('\\', '/')
                    sink.writestr(text_entry, text)
                ex_stats = write_training_manifests(sink, records, speaker, gpt_sovits_list=gpt_sovits_list)
                _write_framework_manifests(sink, srt_records if srt_records is not None else records, speaker, export_format)
                report = _dataset_report(records, skipped, gpt_sovits_list, min_quality_grade)
                if conditioning_report is not None:
                    report['conditioning'] = conditioning_report
                report.update(export_format=export_format, fade_ms=float(fade_ms), pad_ms=float(pad_ms))
                if pad_disabled_for_video:
                    report['pad_disabled_for_video'] = True
                report['curation'] = unavailable or write_curation(sink, records, speaker)
                sink.writestr('dataset_report.json', json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
                sink.writestr('dataset_report.md', _report_markdown(report))
                return ex_stats

            if output_mode == "folder":
                with _folder_export(destination) as sink:
                    export_stats = _emit_to_sink(sink)
            else:
                with zipfile.ZipFile(archive_path, 'w', zipfile.ZIP_DEFLATED) as archive:
                    export_stats = _emit_to_sink(archive)
        if include_material and output_mode == "folder":
            with _folder_export(destination) as sink, zipfile.ZipFile(archive_path) as material:
                for member in material.infolist():
                    if not member.is_dir():
                        sink.writestr(member.filename, material.read(member))
        elif output_mode == "zip":
            save_file(archive_path, destination)
        if stats is not None:
            if conditioning_report is not None:
                stats['unsplit_no_word_timing'] = conditioning_report['unsplit_no_word_timing']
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
    import shutil
    descriptor, name = tempfile.mkstemp(prefix='.voice_export_', suffix='.tmp', dir=destination.parent)
    partial = Path(name)
    try:
        with os.fdopen(descriptor, 'wb') as output, source.open('rb') as input_file:
            shutil.copyfileobj(input_file, output, length=1024 * 1024)
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
