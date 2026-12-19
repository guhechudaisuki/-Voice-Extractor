"""Recall policies shared by the acoustic candidate and export stages."""
from __future__ import annotations

import math

from .types import TimeSpan

MIN_TARGET_SECONDS = .35


def subtract_intervals(spans, blocked):
    """Subtract a union of half-open intervals without rounding their edges."""
    barriers = sorted(blocked)
    result = []
    for start, end in spans:
        cursor = start
        for a, b in barriers:
            if b <= cursor:
                continue
            if a >= end:
                break
            if a > cursor:
                result.append((cursor, min(a, end)))
            cursor = max(cursor, b)
            if cursor >= end:
                break
        if cursor < end:
            result.append((cursor, end))
    return result


def certificate_matches(start, end, spans, minimum=MIN_TARGET_SECONDS):
    if end - start < minimum - 1e-9:
        return False
    return any(max(0., min(end, b) - max(start, a))
               / max(end - start, b - a, 1e-9) >= .75 for a, b in spans)


def stem_has_valid_speech(
    waveform,
    start: float,
    end: float,
    sample_rate: int = 16000,
    *,
    min_rms_db: float = -52.0,
    min_active_seconds: float = 0.15,
    frame_seconds: float = 0.02,
) -> tuple[bool, float, float]:
    """Measure level and active time on the actual stem samples to be exported."""
    import numpy as np

    invalid = (False, -240.0, 0.0)
    if (sample_rate <= 0 or frame_seconds <= 0 or not math.isfinite(frame_seconds)
            or not math.isfinite(start) or not math.isfinite(end)
            or waveform.ndim not in (1, 2) or 0 in waveform.shape):
        return invalid
    # Accept channels-first tensors and samples-first audio arrays. Slice before
    # moving tensor data to the CPU, even for a full episode on the GPU.
    if waveform.ndim == 2 and waveform.shape[0] > waveform.shape[1]:
        waveform = waveform.T
    first = max(0, round(start * sample_rate))
    last = min(waveform.shape[-1], round(end * sample_rate))
    if last <= first:
        return invalid
    samples = waveform[..., first:last]
    if hasattr(samples, "detach"):
        samples = samples.detach().float().cpu().numpy()
    samples = np.asarray(samples, dtype=np.float32)
    if not np.isfinite(samples).all():
        return invalid
    if samples.ndim == 2:
        samples = samples.mean(axis=0)

    power = np.square(samples, dtype=np.float64)
    rms_db = 20.0 * math.log10(max(math.sqrt(power.mean()), 1e-12))
    frame_size = max(1, round(frame_seconds * sample_rate))
    starts = np.arange(0, power.size, frame_size)
    # Count the final partial frame at its real length, without padding.
    lengths = np.minimum(frame_size, power.size - starts)
    frame_rms = np.sqrt(np.add.reduceat(power, starts) / lengths)
    frame_thr = max(10.0 ** (min_rms_db / 20.0), 0.05 * frame_rms.max())
    active_seconds = int(lengths[frame_rms > frame_thr].sum()) / sample_rate
    required = min(min_active_seconds, max(0.08, power.size / sample_rate * 0.35))
    valid = rms_db >= min_rms_db and active_seconds >= required
    return bool(valid), round(rms_db, 2), round(active_seconds, 4)


def recover_raw_vad(
    stem_spans,
    raw_spans,
    blocked=(),
    *,
    stem_waveform=None,
    sample_rate: int = 16000,
    min_rms_db: float = -52.0,
    min_active_seconds: float = 0.15,
):
    """Only add missing islands, optionally requiring audible speech on the stem."""
    pieces = subtract_intervals(((s.start, s.end) for s in raw_spans),
                               [(s.start, s.end) for s in [*stem_spans, *blocked]])
    recovered = []
    for a, b in pieces:
        if b - a < MIN_TARGET_SECONDS - 1e-9:
            continue
        if stem_waveform is not None and not stem_has_valid_speech(
            stem_waveform, a, b, sample_rate,
            min_rms_db=min_rms_db, min_active_seconds=min_active_seconds,
        )[0]:
            continue
        recovered.append(TimeSpan(a, b))
    return sorted([*stem_spans, *recovered], key=lambda s: (s.start, s.end)), recovered


def annotate_raw_recovery(candidates, recovered):
    for candidate in candidates:
        spans = [[max(candidate.start, s.start), min(candidate.end, s.end)]
                 for s in recovered if min(candidate.end, s.end) > max(candidate.start, s.start)]
        if spans:
            candidate.diagnostics.update(raw_vad_recovered=True, raw_recovered_spans=spans,
                                         recovery_identity_source='raw', recovery_audio_source='stem')
