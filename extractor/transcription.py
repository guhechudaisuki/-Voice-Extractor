from __future__ import annotations

import gc
import heapq
import logging
import math
import os
import re
import zlib
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

from .audio import load_mono, probe_duration
from .config import FFMPEG, PARAFORMER_MODEL, PUNC_MODEL, VAD_MODEL, whisper_snapshot
from .languages import WHISPER_LANGUAGE_CODES, normalize_stt_language, resolve_detected_language
from .types import CandidateSentence, TimeSpan


STRONG_END_RE = re.compile(r"[。！？!?]+[\"'”’）】》]*$")
FRAGMENT_RE = re.compile(r".*?[。！？!?]+|.+$", re.S)


def transcribe_wave_batch(engine, transcribe, waves, language, progress, raise_api_errors):
    """Keep completed requests, but never return a failed batch as empty speech."""
    from .asr_backend import LOGGER, _ASRApiError

    results, languages, timestamps = {}, {}, {}
    for number, (index, samples) in enumerate(waves.items(), 1):
        try:
            results[index], languages[index], timestamps[index] = transcribe(samples, language)
        except _ASRApiError as exc:
            engine.last_batch_errors += 1
            LOGGER.warning("ASR 第 %d 句转写失败（累计 %d/%d）：%s",
                           index + 1, engine.last_batch_errors, len(waves), exc)
            if raise_api_errors or exc.fatal:
                raise
            if not results and (engine.last_batch_errors >= 3 or number == len(waves)):
                raise _ASRApiError(f"ASR 连续 {number} 次请求全部失败，已停止本批转写：{exc}") from exc
        if progress:
            progress(number / len(waves), f"{engine.engine} 转写 {number}/{len(waves)}")
    if engine.last_batch_errors:
        warning = f"ASR 部分失败，已保留 {len(results)} 次成功请求，失败 {engine.last_batch_errors} 次"
        LOGGER.warning(warning)
        if progress:
            progress(1.0, warning)
    return results, languages, timestamps


class _TimedPart(tuple):
    """Four-value tuple with provenance for timestamps synthesized by us.

    Preserve the tuple interface used by existing callers while retaining the
    distinction between Whisper timestamps and text-length interpolation.
    """

    def __new__(cls, text, start, end, language, *, timing_estimated=False):
        part = super().__new__(cls, (text, start, end, language))
        part.timing_estimated = bool(timing_estimated)
        return part


def is_complete_text(text: str) -> bool:
    return bool(text.strip() and STRONG_END_RE.search(text.strip()))


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", "", text or "").strip()


def infer_language(text: str, reported: str = "auto", *, forced_language=None) -> str:
    return resolve_detected_language(text, reported, forced_language=forced_language)


def _split_timed_chunk(text: str, start: float, end: float) -> list[tuple[str, float, float]]:
    fragments = [part for part in FRAGMENT_RE.findall(text) if part]
    if len(fragments) <= 1:
        return [(text, start, end)]
    weights = [max(1, len(re.sub(r"[。！？!?\s]", "", part))) for part in fragments]
    total = sum(weights)
    cursor = start
    output: list[tuple[str, float, float]] = []
    for index, (fragment, weight) in enumerate(zip(fragments, weights)):
        fragment_end = end if index == len(fragments) - 1 else cursor + (end - start) * weight / total
        output.append((fragment, cursor, fragment_end))
        cursor = fragment_end
    return output


def _deduplicate_timed_parts(windows, tolerance: float = 0.35):
    """Match each retained word at most once, only at a shared window seam."""
    retained = []
    previous_end = -math.inf
    for (_, left, right), parts in sorted(windows.items()):
        tail = [p for p in retained[-1] if p[2] > left] if left < previous_end else []
        current = []
        for part in parts:
            text, start, end, language = part
            if start < previous_end:
                for i, (old_text, a, b, old_language) in enumerate(tail):
                    if language != old_language or _clean_text(text) != _clean_text(old_text):
                        continue
                    overlap = min(end, b) > max(start, a)
                    close = abs(start - a) <= tolerance and abs(end - b) <= max(tolerance * 2, 0.75)
                    if overlap or close:
                        tail.pop(i)
                        break
                else:
                    current.append(part)
                continue
            current.append(part)
        retained.append(current)
        previous_end = right
    # Merge timelines without reordering words within any one model response.
    return list(heapq.merge(*retained, key=lambda p: p[1]))


def _word_coverage(parts, start, active):
    """Count a voiced frame once, even if Whisper aligned several words to it."""
    covered = np.zeros_like(active)
    for part in parts:
        if part.timing_estimated or not any(c.isalnum() for c in part[0]):
            continue
        a = max(0, round((part[1] - start) * 50))
        b = min(len(active), round((part[2] - start) * 50))
        if b > a:
            covered[a:b] = True
    return covered & active


def _retry_boundaries(rms, samples):
    """Cut the ASR input only, at low-energy valleys close to evenly spaced anchors."""
    count = max(2, math.ceil(samples / (9 * 16000)))
    width = len(rms) / count
    envelope = np.convolve(rms, np.full(5, .2), mode="same")
    cuts = [0]
    for index in range(1, count):
        center = index * width
        radius = min(100, width * .3)
        lo, hi = round(center - radius), round(center + radius)
        region = envelope[lo:hi + 1]
        low = float(region.min())
        choices = np.flatnonzero(region <= low * 1.01 + 1e-8) + lo
        cuts.append(int(choices[np.argmin(abs(choices - center))]) * 320)
    return [*cuts, samples]


def _unaligned_text(result, parts):
    reported = str(result.get("text") or "").strip()
    assembled = "".join(part[0] for part in parts).strip()
    if reported and re.sub(r"[\W_]", "", reported) != re.sub(r"[\W_]", "", assembled):
        return {"reported": reported, "assembled": assembled}
    return None


def _compact_retry_text(text):
    return re.sub(r"[\W_]+", "", text).casefold()


def _preserves_retry_tail(original_text, parts, retried):
    original = _compact_retry_text(original_text)
    if not original:
        return True
    start = min(part[1] for part in parts) - .25
    end = max(part[2] for part in parts) + .25
    overlap = _compact_retry_text("".join(p[0] for p in retried if p[1] < end and p[2] > start))
    if not overlap:
        return False
    if original in overlap:
        return True
    if len(original) < 3:
        return any(ch in overlap for ch in original)
    matcher = SequenceMatcher(None, original, overlap)
    return (matcher.ratio() >= .55
            or sum(block.size for block in matcher.get_matching_blocks()) >= .60 * len(original))


def _repetitive_retry(text):
    from .llm_correction import is_runaway_repetition

    encoded = text.encode("utf-8")
    compact = _compact_retry_text(text)
    return (len(encoded) > 2.4 * len(zlib.compress(encoded)) or is_runaway_repetition(text)
            or bool(re.search(r"(.{2,16}?)\1{3,}", compact)))


class WhisperSegmenter:
    def __init__(self, device: str = "cuda", model_spec="whisper_turbo", model_path="") -> None:
        self.model_spec = model_spec
        self.model_path = model_path
        self.device = 0 if device == "cuda" and torch.cuda.is_available() else -1

    def transcribe(
        self,
        audio_path: Path,
        max_gap: float = 1.2,
        progress: Callable[[float, str], None] | None = None,
        window_seconds: float = 60.0,
        overlap_seconds: float = 8.0,
    ) -> list[CandidateSentence]:
        return self.transcribe_spans(
            audio_path, [TimeSpan(0., probe_duration(audio_path))], max_gap=max_gap,
            progress=progress, window_seconds=window_seconds, overlap_seconds=overlap_seconds)

    @staticmethod
    def _normalise_indexed_spans(
        spans: Sequence[TimeSpan | Sequence[float]],
        duration: float,
    ) -> list[tuple[int, TimeSpan]]:
        """Return valid, ordered (original_index, TimeSpan) pairs without losing caller index mapping."""
        normalised: list[tuple[int, TimeSpan]] = []
        for orig_idx, item in enumerate(spans):
            try:
                start = float(item.start)
                end = float(item.end)
            except (AttributeError, TypeError, ValueError):
                try:
                    start = float(item[0])  # type: ignore[index]
                    end = float(item[1])  # type: ignore[index]
                except (IndexError, TypeError, ValueError):
                    continue
            if not math.isfinite(start) or not math.isfinite(end):
                continue
            start = max(0.0, start)
            end = min(max(0.0, duration), end)
            if end <= start:
                continue
            normalised.append((orig_idx, TimeSpan(start, end)))
        return sorted(normalised, key=lambda pair: (pair[1].start, pair[1].end, pair[0]))

    @classmethod
    def _normalise_spans(
        cls,
        spans: Sequence[TimeSpan | Sequence[float]],
        duration: float,
    ) -> list[TimeSpan]:
        """Return valid, ordered spans without merging neighbouring turns."""
        return [sp for _, sp in cls._normalise_indexed_spans(spans, duration)]

    @staticmethod
    def _window_plan(
        spans: list[TimeSpan],
        window_seconds: float,
        overlap_seconds: float,
    ) -> list[tuple[int, int, float, float]]:
        """Expand spans into bounded Whisper windows.

        The first two tuple fields are the source-span and window indexes.  A
        separate plan lets progress be based on actual model calls and keeps
        the model lifetime independent from the number of spans.
        """
        if window_seconds <= 0 or overlap_seconds < 0 or overlap_seconds >= window_seconds:
            raise ValueError("Whisper 分块参数无效")
        step = window_seconds - overlap_seconds
        plan: list[tuple[int, int, float, float]] = []
        for span_index, span in enumerate(spans):
            span_duration = span.end - span.start
            count = max(1, int(math.ceil(max(0.0, span_duration - window_seconds) / step)) + 1)
            for window_index in range(count):
                start = span.start + window_index * step
                end = min(span.end, start + window_seconds)
                # The count formula should guarantee this, but guarding here
                # avoids an accidental zero-length FFmpeg invocation after
                # floating-point rounding.
                if end > start:
                    plan.append((span_index, window_index, start, end))
        return plan

    @staticmethod
    def _timed_parts_for_result(
        result: dict[str, Any],
        window_start: float,
        window_end: float,
        span: TimeSpan,
    ) -> list[tuple[str, float, float, str]]:
        """Convert one Whisper result to global, span-clamped timed parts."""
        language = str(result.get("language") or "auto").lower()
        chunks = result.get("chunks") or []
        timed: list[tuple[str, float, float, str]] = []
        untimed: list[str] = []

        def flush_untimed(following=None):
            if not untimed:
                return
            left = timed[-1][2] if timed else max(span.start, window_start)
            right = following[1] if following else min(span.end, window_end)
            if right <= left:
                # Adjacent real words may leave no gap. Share a neighbour's
                # interval and retain token order without shifting its timestamps.
                left, right = (timed[-1] if timed else following)[1:3]
            step = (right - left) / len(untimed)
            for i, word in enumerate(untimed):
                timed.append(_TimedPart(word, left + i * step, left + (i + 1) * step,
                                        language, timing_estimated=True))
            untimed.clear()

        for chunk in chunks:
            if not isinstance(chunk, dict):
                continue
            text = str(chunk.get("text") or "")
            if not _clean_text(text):
                continue
            timestamp = chunk.get("timestamp")
            if not timestamp or not isinstance(timestamp, (tuple, list)) or len(timestamp) < 2:
                untimed.append(text)
                continue
            local_start, local_end = timestamp[0], timestamp[1]
            try:
                local_start = None if local_start is None else float(local_start)
                local_end = None if local_end is None else float(local_end)
            except (TypeError, ValueError):
                local_start = local_end = None
            if local_start is None or not math.isfinite(local_start):
                untimed.append(text)
                continue
            if local_end is not None and not math.isfinite(local_end):
                local_end = None
            timing_estimated = (bool(chunk.get('timing_estimated'))
                                or local_end is None or local_end <= local_start)
            start = window_start + max(0.0, local_start)
            if local_end is None:
                # Whisper occasionally omits the final timestamp.  Estimate a
                # small duration from the token count, then let the span clamp
                # below provide the hard boundary.
                estimated = max(0.25, min(1.0, len(_clean_text(text)) * 0.18))
                end = start + estimated
            else:
                end = window_start + max(local_start, local_end)
            start = max(span.start, min(span.end, start))
            end = max(span.start, min(span.end, end))
            if end <= start:
                timing_estimated = True
                end = min(span.end, start + max(0.05, min(0.5, window_end - window_start)))
            if end > start:
                part = _TimedPart(text, start, end, language, timing_estimated=timing_estimated)
                flush_untimed(part)
                timed.append(part)

        # Some pipeline versions return only ``text`` (or return a mixture of
        # timed and untimed chunks).  Never lose non-empty text just because a
        # terminal timestamp was absent: cover the current window and let the
        # per-span assembly handle it independently.
        if not timed:
            fallback_text = str(result.get("text") or "")
            if not _clean_text(fallback_text) and untimed:
                fallback_text = "".join(untimed)
            if _clean_text(fallback_text):
                timed.append(_TimedPart(
                    fallback_text, span.start if window_start <= span.start else window_start,
                    span.end if window_end >= span.end else window_end, language,
                    timing_estimated=True))
        else:
            flush_untimed()
        return timed

    @staticmethod
    def _candidates_from_span_parts(
        parts: list[tuple[str, float, float, str]],
        span: TimeSpan,
        max_gap: float,
        span_index: int,
        forced_language: str | None = None,
    ) -> list[CandidateSentence]:
        """Assemble one span only; never carry a buffer into another span."""
        if not parts:
            return []
        merged = [part if isinstance(part, _TimedPart) else _TimedPart(*part) for part in parts]
        timed_parts: list[tuple[str, float, float, str]] = []
        for part in merged:
            text, start, end, language = part
            fragments = _split_timed_chunk(text, start, end)
            # Punctuation inside one timestamped chunk is not a timed boundary.
            # Keep the existing sentence assembly, but never offer its invented
            # proportional timestamps to the audio/text synchronized splitter.
            estimated = part.timing_estimated or len(fragments) > 1
            for fragment, fragment_start, fragment_end in fragments:
                fragment_start = max(span.start, min(span.end, fragment_start))
                fragment_end = max(span.start, min(span.end, fragment_end))
                if fragment_end > fragment_start and _clean_text(fragment):
                    timed_parts.append(_TimedPart(fragment, fragment_start, fragment_end,
                                                  language, timing_estimated=estimated))

        candidates: list[CandidateSentence] = []
        buffer: list[str] = []
        buffer_languages: list[str] = []
        buffer_parts: list[dict] = []
        sentence_start: float | None = None
        previous_end: float | None = None

        def flush(*, tail: bool) -> None:
            nonlocal buffer, buffer_languages, buffer_parts, sentence_start, previous_end
            if not buffer or sentence_start is None or previous_end is None:
                buffer = []
                buffer_languages = []
                buffer_parts = []
                sentence_start = None
                return
            text = " ".join("".join(buffer).split())
            if text and previous_end > sentence_start:
                language = max(set(buffer_languages), key=buffer_languages.count) if buffer_languages else "auto"
                candidate = CandidateSentence(
                    start=max(span.start, sentence_start),
                    end=min(span.end, previous_end),
                    whisper_text=text,
                    language=infer_language(text, language, forced_language=forced_language),
                )
                candidate.diagnostics["transcription_span_index"] = span_index
                candidate.diagnostics["timing_estimated"] = any(
                    part["timing_estimated"] for part in buffer_parts)
                candidate.diagnostics["transcription_fragments"] = buffer_parts
                candidate.diagnostics['word_timestamps'] = [
                    {'text':part[0],'start':part[1],'end':part[2],'timing_estimated':False}
                    for part in merged if not part.timing_estimated
                    and part[1] < candidate.end and part[2] > candidate.start]
                if tail:
                    candidate.diagnostics["transcription_tail"] = True
                candidates.append(candidate)
            buffer = []
            buffer_languages = []
            buffer_parts = []
            sentence_start = None

        for part in timed_parts:
            text, start, end, language = part
            if previous_end is not None and start - previous_end > max_gap + 1e-6:
                # A gap is a sentence/turn boundary even when Whisper omitted
                # punctuation.  Flush rather than discarding the preceding
                # text, then start a fresh buffer inside this same span.
                flush(tail=True)
                previous_end = None
            if sentence_start is None:
                sentence_start = start
            buffer.append(text)
            buffer_languages.append(language)
            buffer_parts.append({
                "text": _clean_text(text), "start": start, "end": end,
                "timing_estimated": part.timing_estimated,
            })
            previous_end = end
            if is_complete_text(_clean_text("".join(buffer))):
                flush(tail=False)
                previous_end = None
        # Crucially, an unterminated final turn is still a valid result because
        # its speaker boundary was supplied by the caller.
        flush(tail=True)
        return candidates

    @classmethod
    def _retry_partial_window(cls, pipe, samples, start, end, parts, language):
        from .acoustic_qc import speech_energy_frames, transcript_gap_reason

        first = next((part for part in parts if any(c.isalnum() for c in part[0])), None)
        # A missing end time need not invalidate a late, explicit start. Fully untimed
        # transcripts start at the window edge and never pass this check.
        if first is None or first[1] - start < 1.0 - 1e-9:
            return parts, None
        delay = first[1] - start
        rms, active = speech_energy_frames(samples)
        before = int((delay + 1e-9) * 50)
        voiced, leading = np.count_nonzero(active) / 50, np.count_nonzero(active[:before]) / 50
        original_text = "".join(part[0] for part in parts)
        reason = transcript_gap_reason(original_text, end - start, voiced, delay, leading)
        if not reason:
            return parts, None

        edges = _retry_boundaries(rms, len(samples))
        ranges = list(zip(edges, edges[1:]))
        old = _word_coverage(parts, start, active)
        audit = {
            "span": [start, end], "reason": reason, "adopted": False,
            "voiced_seconds": voiced, "uncovered_lead_seconds": leading,
            "covered_before": np.count_nonzero(old) / 50,
            "original_estimated_parts": [
                {"text": p[0], "start": p[1], "end": p[2], "timing_estimated": True}
                for p in parts if p.timing_estimated
            ],
        }
        try:
            results = pipe.recognize_many([samples[a:b] for a, b in ranges], language=language)
        except (OSError, RuntimeError, ValueError) as exc:
            logging.getLogger(__name__).warning("Whisper 分段补识失败，保留原文 [%.3f, %.3f]：%s", start, end, exc)
            audit["rejected"] = "recognition_error"
            return parts, audit
        if len(results) != len(ranges):
            audit["rejected"] = "incomplete_batch"
            return parts, audit
        retried = []
        previous_text = ""
        for (a, b), result in zip(ranges, results):
            if not isinstance(result, dict):
                audit["rejected"] = "invalid_result"
                return parts, audit
            left, right = start + a / 16000, min(end, start + b / 16000)
            chunk = cls._timed_parts_for_result(result, left, right, TimeSpan(left, right))
            if _unaligned_text(result, chunk) or float(result.get("compression_ratio") or 0) > 2.4:
                audit["rejected"] = "unreliable_alignment_or_compression"
                return parts, audit
            chunk_text = "".join(part[0] for part in chunk)
            compact = _compact_retry_text(chunk_text)
            if _repetitive_retry(chunk_text) or (len(compact) >= 5 and compact == previous_text):
                audit["rejected"] = "repetition"
                return parts, audit
            previous_text = compact
            retried.extend(chunk)

        new = _word_coverage(retried, start, active)
        audit["covered_after"] = np.count_nonzero(new) / 50
        new_text = "".join(part[0] for part in retried)
        gain = audit["covered_after"] - audit["covered_before"]
        # Filling a gap cannot justify losing the already recognized end of the utterance.
        if _repetitive_retry(new_text):
            audit["rejected"] = "repetition"
        elif (gain < max(.75, .12 * voiced) or np.count_nonzero(new[:before]) < 35
              or np.count_nonzero(new & old) < .65 * np.count_nonzero(old)
              or sum(c.isalnum() for c in new_text) <= sum(c.isalnum() for c in original_text)):
            audit["rejected"] = "insufficient_word_coverage"
        elif not _preserves_retry_tail(original_text, parts, retried):
            audit["rejected"] = "tail_text_mismatch"
        else:
            audit["adopted"] = True
            return retried, audit
        return parts, audit

    def transcribe_spans(
        self,
        audio_path: Path,
        spans: Sequence[TimeSpan | Sequence[float]],
        max_gap: float = 1.2,
        progress: Callable[[float, str], None] | None = None,
        window_seconds: float = 60.0,
        overlap_seconds: float = 8.0,
        waveform: torch.Tensor | None = None,
        language: str | None = None,
    ) -> list[CandidateSentence]:
        """Transcribe each supplied speaker span as an independent unit.

        ``spans`` are hard fences: Whisper output from one span is assembled
        and flushed before the next span is processed.  The Whisper pipeline
        is created exactly once per call and reused for all windows.  A
        non-empty result without terminal punctuation is kept because the
        caller's span boundary, rather than punctuation, defines the end of
        the target speaker turn.

        The longest spans supply the language prior for short replies. Empty
        windows get one retry with silence around the original waveform;
        timestamps remain confined to the caller's speaker boundaries.
        """
        progress = progress or (lambda _value, _message: None)
        audio_path = Path(audio_path)
        requested = normalize_stt_language(language)
        if not spans:
            progress(1.0, "Whisper：没有待识别的目标段")
            return []
        duration = (len(waveform) / 16000.0) if waveform is not None else probe_duration(audio_path)
        indexed_spans = self._normalise_indexed_spans(list(spans), duration)
        normalised_spans = [sp for _, sp in indexed_spans]
        if not normalised_spans:
            progress(1.0, "Whisper：没有有效的目标段")
            return []
        plan = self._window_plan(normalised_spans, window_seconds, overlap_seconds)
        if not plan:
            progress(1.0, "Whisper：没有可识别的目标窗口")
            return []

        from .whisper_backend import whisper_backend

        def stage_progress(start, end):
            return lambda value, message: progress(start + (end - start) * value, message)

        ffmpeg_dir = str(FFMPEG.parent)
        current_path = os.environ.get("PATH", "")
        if ffmpeg_dir not in current_path.split(os.pathsep):
            os.environ["PATH"] = ffmpeg_dir + os.pathsep + current_path
        snapshot = whisper_snapshot(self.model_spec, self.model_path)
        whisper_dev = 'cuda' if self.device >= 0 else 'cpu'
        progress(0.0, f"Whisper：正在加载模型（{len(normalised_spans)} 个目标段，{len(plan)} 个窗口）")
        pipe = whisper_backend(snapshot, whisper_dev, progress=stage_progress(0.0, 0.15))

        if waveform is None:
            waveform = load_mono(audio_path, 16000)

        parts_by_window: dict[int, dict[tuple, list]] = {
            index: {} for index in range(len(normalised_spans))
        }
        window_language: dict[tuple, str] = {}
        padding_retries: set[int] = set()
        coverage_retries = {}
        text_differences = {}

        def supersede_alignment(index, start, end):
            for previous in text_differences.get(index, ()):
                if previous["span"] == [start, end]:
                    previous["superseded"] = True

        def remember_alignment(index, start, end, result, parts):
            supersede_alignment(index, start, end)
            difference = _unaligned_text(result, parts)
            if difference:
                text_differences.setdefault(index, []).append({"span": [start, end], **difference})

        forced_language = None if requested == "auto" else requested
        locked_language = forced_language
        try:
            results = pipe.recognize_many([
                waveform[round(start * 16000):round(end * 16000)].numpy()
                for _, _, start, end in plan], language=locked_language,
                progress=stage_progress(0.15, 0.88))
            progress(0.88, f"Whisper：首轮转写完成（共 {len(plan)} 个窗口），正在整理时间戳")
            for plan_index, (span_index, window_index, start, end) in enumerate(plan):
                span = normalised_spans[span_index]
                result = results[plan_index]
                if not isinstance(result, dict):
                    result = {}
                parts = self._timed_parts_for_result(result, start, end, span)
                parts_by_window[span_index][(window_index, start, end)] = parts
                remember_alignment(span_index, start, end, result, parts)
                window_language[(span_index, window_index)] = str(
                    result.get("language") or "auto").lower()

            # Short utterances do not carry enough evidence for reliable language detection.
            if forced_language is None:
                longest_spans = sorted(
                    range(len(normalised_spans)),
                    key=lambda index: normalised_spans[index].duration, reverse=True)[:3]
                votes: dict[str, int] = {}
                for span_index in longest_spans:
                    for (vote_span, _window), detected in window_language.items():
                        if vote_span == span_index and detected in WHISPER_LANGUAGE_CODES:
                            votes[detected] = votes.get(detected, 0) + 1
                if votes:
                    locked_language = max(votes, key=votes.get)
            redo = []
            if forced_language is None and locked_language is not None:
                redo = [
                    (span_index, window_index, start, end)
                    for span_index, window_index, start, end in plan
                    if window_language.get((span_index, window_index)) != locked_language
                ]
            if redo:
                progress(0.88, f"Whisper：语言锁定 {locked_language}，重转写 {len(redo)} 个短窗口")
            redo_progress = stage_progress(0.88, 0.95)
            for redo_index, (span_index, window_index, start, end) in enumerate(redo):
                span = normalised_spans[span_index]
                result = pipe(
                    {"raw": waveform[round(start * 16000):round(end * 16000)].numpy(), "sampling_rate": 16000},
                    return_timestamps="word",
                    return_language=True,
                    batch_size=1,
                    generate_kwargs={
                        "task": "transcribe", "language": locked_language},
                )
                if not isinstance(result, dict):
                    result = {}
                retried_parts = self._timed_parts_for_result(result, start, end, span)
                if retried_parts:
                    parts_by_window[span_index][(window_index, start, end)] = retried_parts
                    remember_alignment(span_index, start, end, result, retried_parts)
                redo_progress(
                    (redo_index + 1) / len(redo),
                    f"Whisper：语言锁定重转写 {redo_index + 1}/{len(redo)}",
                )

            # Nonempty but demonstrably incomplete windows get one bounded pass. Neither
            # subsegment edges nor the retry's timestamps change the caller's audio fences.
            for span_index, window_index, start, end in plan:
                key = (window_index, start, end)
                parts = parts_by_window[span_index][key]
                if not parts or end - start < 5.0 - 1e-9:
                    continue
                samples = waveform[round(start * 16000):round(end * 16000)].numpy()
                selected, audit = self._retry_partial_window(pipe, samples, start, end, parts, locked_language)
                if audit is not None:
                    if audit["adopted"]:
                        supersede_alignment(span_index, start, end)
                    parts_by_window[span_index][key] = selected
                    coverage_retries.setdefault(span_index, []).append(audit)
                    outcome = "采用补识" if audit["adopted"] else "保留原文"
                    progress(.95, f"Whisper：前段漏转复核 {start:.2f}–{end:.2f}s，{outcome}")

            empty_windows = [
                item for item in plan
                if not parts_by_window[item[0]][(item[1], item[2], item[3])]
            ]
            retry_progress = stage_progress(0.95, 1.0)
            for retry_index, (span_index, window_index, start, end) in enumerate(empty_windows):
                span = normalised_spans[span_index]
                clip_waveform = waveform[round(start * 16000):round(end * 16000)]
                if clip_waveform.numel() == 0 or not bool(torch.isfinite(clip_waveform).all()):
                    continue
                if float(clip_waveform.square().mean()) <= 1e-8:
                    continue
                padding = 0.30
                samples = int(padding * 16000)
                padded = torch.nn.functional.pad(clip_waveform, (samples, samples))
                generate_kwargs = {
                    "task": "transcribe", "no_speech_threshold": 0.1,
                    "logprob_threshold": -2.0,
                }
                if locked_language is not None:
                    generate_kwargs["language"] = locked_language
                result = pipe(
                    {"raw": padded.cpu().numpy(), "sampling_rate": 16000},
                    return_timestamps="word", return_language=True, batch_size=1,
                    generate_kwargs=generate_kwargs,
                )
                padding_retries.add(span_index)
                if isinstance(result, dict):
                    parts = self._timed_parts_for_result(
                        result, start - padding, end + padding, TimeSpan(start, end),
                    )
                    parts_by_window[span_index][(window_index, start, end)] = parts
                    remember_alignment(span_index, start, end, result, parts)
                retry_progress(
                    (retry_index + 1) / len(empty_windows),
                    f"Whisper：短句静音垫重试 {retry_index + 1}/{len(empty_windows)}",
                )
        finally:
            pipe.close()

        candidates: list[CandidateSentence] = []
        for span_index, span in enumerate(normalised_spans):
            orig_span_index = indexed_spans[span_index][0]
            timed_parts = _deduplicate_timed_parts(parts_by_window.get(span_index, {}))
            span_candidates = self._candidates_from_span_parts(
                timed_parts, span, max_gap=max_gap, span_index=orig_span_index, forced_language=forced_language
            )
            for candidate in span_candidates:
                if span_index in padding_retries:
                    candidate.diagnostics["transcription_silence_padding_retry"] = True
                if span_index in coverage_retries:
                    candidate.diagnostics["transcription_coverage_retry"] = coverage_retries[span_index]
                if span_index in text_differences:
                    candidate.diagnostics["transcription_text_mismatch"] = text_differences[span_index]
            candidates.extend(span_candidates)
        candidates.sort(key=lambda candidate: (candidate.start, candidate.end))
        progress(1.0, f"Whisper：目标段识别完成，得到 {len(candidates)} 条文本")
        return candidates


def _vad_window_samples(window_seconds: float, overlap_seconds: float) -> tuple[int, int]:
    if not math.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("VAD 分块时长必须大于 0 秒")
    if not 0 <= overlap_seconds < window_seconds:
        raise ValueError("VAD 重叠时长必须非负且小于分块时长")
    return max(1, round(window_seconds * 16000)), max(1, round((window_seconds - overlap_seconds) * 16000))


def _vad_offsets(samples: int, window: int, step: int) -> range:
    """Stop as soon as one window covers the last sample, including exact fits."""
    if samples <= 0:
        return range(0)
    return range(0, max(0, samples - window) + step, step)


def _vad_chunk(model, waveform, offset: int, window: int) -> tuple[float, float, list[TimeSpan]]:
    chunk = waveform[offset:offset + window]
    result = model.generate(input=chunk, batch_size_s=60, fs=16000)
    values = result[0].get("value", []) if result else []
    start = offset / 16000
    spans = [TimeSpan(start + float(a) / 1000, start + float(b) / 1000) for a, b in values]
    return start, (offset + len(chunk)) / 16000, spans


def _stitch_vad_chunk_spans(
    chunk_results: Sequence[tuple[float, float, Sequence[TimeSpan]]], duration: float,
) -> list[TimeSpan]:
    """Stitch in chunk order, taking the onset from the left and the offset from the right."""
    output: list[TimeSpan] = []
    last_chunk = -1
    tolerance = .05
    for index, (low, high, spans) in enumerate(chunk_results):
        left_seam = (low + chunk_results[index - 1][1]) * .5 if index else None
        right_seam = (high + chunk_results[index + 1][0]) * .5 if index + 1 < len(chunk_results) else None
        owned = []
        for span in spans:
            if not (math.isfinite(span.start) and math.isfinite(span.end)):
                continue
            start, end = max(0., low, span.start), min(duration, high, span.end)
            if (end <= start or (left_seam is not None and end <= left_seam)
                    or (right_seam is not None and start >= right_seam)):
                continue
            owned.append((start, end))

        owned.sort()
        for start, end in owned:
            previous = output[-1] if output else None
            if left_seam is not None and last_chunk < index:
                if previous is not None and previous.end >= left_seam - tolerance:
                    if start <= previous.end + tolerance and end > previous.start:
                        # The right chunk can also correct an overlong left tail.
                        output[-1] = TimeSpan(previous.start, end)
                        last_chunk = index
                        continue
                elif start <= low + tolerance or (previous is not None and start < previous.end):
                    # Protect silence before the seam but keep isolated, non-edge onsets.
                    start = max(start, left_seam)

            # Trim duplicate coverage without joining pauses within a chunk.
            if previous is not None:
                start = max(start, previous.end)
            if end <= start:
                continue
            output.append(TimeSpan(start, end))
            last_chunk = index
    return output


class FunASRTools:
    def __init__(self, device: str = "cuda", *, model_path=PARAFORMER_MODEL, punc_path=PUNC_MODEL) -> None:
        self.model_path = model_path
        self.punc_path = punc_path if punc_path and (punc_path / "model.pt").is_file() else None
        self.device = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"

    def vad(self, audio_path: Path, progress: Callable[[float, str], None] | None = None) -> list[TimeSpan]:
        return self.vad_many([audio_path], progress=progress).get(audio_path, [])

    def vad_many(
        self,
        audio_paths: list[Path],
        progress: Callable[[float, str], None] | None = None,
        window_seconds: float = 60.0,
        overlap_seconds: float = 4.0,
    ) -> dict[Path, list[TimeSpan]]:
        window, step = _vad_window_samples(window_seconds, overlap_seconds)
        if not audio_paths:
            return {}
        from .funasr_backend import FunASRBackend

        progress = progress or (lambda _value, _message: None)
        durations = [probe_duration(path) for path in audio_paths]
        chunk_counts = [len(_vad_offsets(round(duration * 16000), window, step)) for duration in durations]
        total_chunks = sum(chunk_counts)
        completed = 0
        progress(0.0, f"VAD：正在加载模型（共 {total_chunks} 个分块）")
        from .model_pool import MODEL_POOL, resource_key
        model = MODEL_POOL.get((resource_key('fsmn-vad', VAD_MODEL), self.device), lambda: FunASRBackend(
            model=str(VAD_MODEL),
            device=self.device,
            disable_pbar=True,
            disable_update=True,
            check_latest=False,
        ), device=self.device)
        output: dict[Path, list[TimeSpan]] = {}
        try:
            for file_index, (audio_path, duration, estimated_count) in enumerate(
                zip(audio_paths, durations, chunk_counts),
                start=1,
            ):
                chunks = []
                waveform = load_mono(audio_path, 16000).numpy()[:round(duration * 16000)]
                offsets = _vad_offsets(len(waveform), window, step)
                total_chunks += len(offsets) - estimated_count
                for chunk_index, offset in enumerate(offsets):
                    label = (
                        f"VAD 文件 {file_index}/{len(audio_paths)}，"
                        f"块 {chunk_index + 1}/{len(offsets)}"
                    )
                    progress(completed / max(1, total_chunks), f"{label}：开始")
                    chunks.append(_vad_chunk(model, waveform, offset, window))
                    completed += 1
                    progress(completed / max(1, total_chunks), f"{label}：完成")
                output[audio_path] = _stitch_vad_chunk_spans(chunks, duration)
            return output
        finally:
            model.close()

    def transcribe_files(
        self,
        paths: list[Path],
        progress: Callable[[float, str], None] | None = None,
    ) -> dict[Path, str]:
        return self.transcribe_waveforms(
            {path: load_mono(path, 16000).numpy() for path in paths}, progress=progress)

    def vad_waveforms(self, waveforms, progress=None, window_seconds: float = 60.0, overlap_seconds: float = 4.0):
        """Task-local 16 kHz arrays, with offsets relative to each supplied clip."""
        window, step = _vad_window_samples(window_seconds, overlap_seconds)
        if not waveforms:
            return {}
        from .funasr_backend import FunASRBackend
        from .model_pool import MODEL_POOL, resource_key
        model = MODEL_POOL.get((resource_key('fsmn-vad', VAD_MODEL), self.device), lambda: FunASRBackend(
            model=str(VAD_MODEL), device=self.device, disable_pbar=True,
            disable_update=True, check_latest=False), device=self.device)
        progress = progress or (lambda *_: None)
        output = {}
        try:
            for index,(key,wave) in enumerate(waveforms.items()):
                array = (wave.detach().float().cpu().numpy() if isinstance(wave,torch.Tensor)
                         else np.asarray(wave,dtype=np.float32)).reshape(-1)
                chunks = [_vad_chunk(model, array, offset, window)
                          for offset in _vad_offsets(len(array), window, step)]
                output[key] = _stitch_vad_chunk_spans(chunks, len(array) / 16000)
                progress((index+1)/len(waveforms),f'字幕窗内 VAD 补检 {index+1}/{len(waveforms)}')
            return output
        finally:
            model.close()

    def transcribe_waveforms(self, waveforms, progress=None):
        from .funasr_backend import FunASRBackend

        if not waveforms:
            return {}
        paths = list(waveforms)
        progress = progress or (lambda _value, _message: None)
        progress(0.0, f"中文 STT：正在加载模型（共 {len(paths)} 句）")
        from .model_pool import MODEL_POOL, resource_key
        paths_for_key = [self.model_path] + ([self.punc_path] if self.punc_path else [])
        model = MODEL_POOL.get((resource_key('paraformer', *paths_for_key), self.device), lambda: FunASRBackend(
            model=str(self.model_path),
            punc_model=str(self.punc_path) if self.punc_path else None,
            device=self.device,
            disable_pbar=True,
            disable_update=True,
            check_latest=False,
        ), device=self.device)
        output: dict[Path, str] = {}
        self.word_timestamps = {}
        try:
            for index, path in enumerate(paths, start=1):
                progress((index - 1) / len(paths), f"中文 STT {index}/{len(paths)}：开始")
                result = model.generate(input=waveforms[path], fs=16000, batch_size_s=60, hotword="")
                output[path] = _clean_text(result[0].get("text", "")) if result else ""
                payload = result[0] if result else {}
                stamps = payload.get('timestamp') or payload.get('cif_timestamp') or []
                tokens = payload.get('tokens') or payload.get('token') or []
                if isinstance(tokens,str): tokens=tokens.split()
                if not tokens:
                    tokens = re.findall(r'[\u3400-\u9fff]|[A-Za-z0-9]+',output[path])
                if len(stamps) == len(tokens) + 1 and payload.get('cif_timestamp'):
                    stamps = stamps[:-1]
                if len(tokens) == len(stamps):
                    self.word_timestamps[path] = [
                        dict(text=str(token), start=float(pair[0]) / 1000, end=float(pair[1]) / 1000,
                             timing_estimated=not bool(payload.get('timestamp')))
                        for token, pair in zip(tokens, stamps) if isinstance(pair, (list, tuple)) and len(pair) == 2
                        and all(isinstance(value, (float, int)) and math.isfinite(value) for value in pair)
                        and pair[1] > pair[0] >= 0]
                progress(index / len(paths), f"中文 STT {index}/{len(paths)}：完成")
            return output
        finally:
            model.close()


def align_candidates_to_vad(
    candidates: list[CandidateSentence],
    spans: list[TimeSpan],
    audio_duration: float,
    padding: float = 0.10,
    max_extension: float = 0.25,
) -> list[CandidateSentence]:
    aligned: list[CandidateSentence] = []
    for candidate in candidates:
        overlaps = [span for span in spans if span.end > candidate.start and span.start < candidate.end]
        if not overlaps:
            candidate.reject_reason = "时间范围内未检测到讲话"
            aligned.append(candidate)
            continue
        first, last = overlaps[0], overlaps[-1]
        start_extension = min(max_extension, max(0.0, candidate.start - first.start))
        end_extension = min(max_extension, max(0.0, last.end - candidate.end))
        candidate.start = max(0.0, candidate.start - start_extension - padding)
        candidate.end = min(audio_duration, candidate.end + end_extension + padding)
        aligned.append(candidate)
    return aligned
