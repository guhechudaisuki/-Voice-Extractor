"""Waveform boundary refinement, text-safe long-turn splitting and export QC."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Sequence
from copy import deepcopy
import math
import re
from typing import Any, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch


def _wave(waveform) -> np.ndarray:
    if hasattr(waveform, "detach"):
        waveform = waveform.detach().cpu().numpy()
    # Keep float32 episode arrays as views: this function is also called once
    # per crop, and copying a full episode for every boundary is prohibitive.
    wave = np.asarray(waveform, dtype=np.float32)
    if wave.ndim == 2:
        channel_axis = 0 if wave.shape[0] <= 8 and wave.shape[1] > wave.shape[0] else 1
        wave = wave.mean(axis=channel_axis)
    return wave.reshape(-1)


def _rms_at(wave: np.ndarray, indices: np.ndarray, frame: int) -> np.ndarray:
    """Centered 10 ms energy, evaluated at sample/1 ms resolution."""
    if not len(indices):
        return np.empty(0)
    left = np.maximum(0, indices - frame // 2)
    right = np.minimum(len(wave), indices + max(1, frame - frame // 2))
    # Restrict the cumulative sum to the requested neighborhood: long episodes
    # must not allocate a full-duration envelope for each sentence boundary.
    origin, finish = int(left.min()), int(right.max())
    local = np.nan_to_num(wave[origin:finish], nan=0., posinf=0., neginf=0.)
    cumulative = np.r_[0., np.cumsum(np.square(local), dtype=np.float64)]
    return np.sqrt(np.maximum(0., cumulative[right - origin] - cumulative[left - origin])
                   / np.maximum(1, right - left))


def _zero_crossing(wave, index, low, high, radius):
    low, high = max(low, index - radius), min(high, index + radius)
    if high <= low:
        return int(np.clip(index, low, high))
    # A slice's exclusive end may be exactly one sample past the waveform.
    points = np.arange(low, min(len(wave), high + 1))
    values = np.nan_to_num(wave[points], nan=0., posinf=0., neginf=0.)
    exact = points[np.abs(values) <= 1e-10]
    changes = points[1:][np.signbit(values[1:]) != np.signbit(values[:-1])]
    choices = np.r_[exact, changes]
    if len(choices):
        return int(choices[np.argmin(np.abs(choices - index))])
    # No crossing exists (e.g. a DC offset): do not invent one far away.
    return int(np.clip(index, low, high))


def _export_intervals(spans):
    for span in spans:
        start, end = (span.start, span.end) if hasattr(span, "start") else span
        start, end = float(start), float(end)
        if not (math.isfinite(start) and math.isfinite(end) and start <= end):
            raise ValueError("Invalid export interval")
        yield start, end


def _export_frame_rms(samples: np.ndarray, frame: int) -> np.ndarray:
    """Disjoint frames, including the partial frame up to a hard stop."""
    starts = np.arange(0, len(samples), frame)
    energy = np.add.reduceat(np.square(samples, dtype=np.float64), starts)
    return np.sqrt(energy / np.minimum(frame, len(samples) - starts))


def speech_energy_frames(samples, sample_rate=16000):
    """Return the 20 ms energy envelope and the active frames used for coverage estimates."""
    rms = _export_frame_rms(samples, max(1, round(.02 * sample_rate)))
    signal = float(np.percentile(rms, 85)) if rms.size else 0.
    return rms, rms > max(10 ** (-50 / 20), signal * 10 ** (-18 / 20))


def transcript_gap_reason(text, duration, voiced, delay, leading_voice):
    """A late first timestamp by itself may describe genuine leading silence."""
    if duration < 5.0 - 1e-9:
        return ""
    if delay > .30 * duration + 1e-9 and leading_voice >= 2.0 - 1e-9:
        return "late_first_word"
    characters = re.sub(r"[\W_]+", "", text)
    if (voiced >= 3.5 - 1e-9 and leading_voice >= 1.0 - 1e-9 and len(characters) < 2 * voiced
            and re.search(r"[\u3040-\u30ff\u3400-\u9fff]", characters)):
        return "sparse_leading_speech"
    return ""


def _safe_padding_edge_with_reason(
    wave, edge, limit, direction, inside_rms, quiet_thr, rise_thr, rate,
) -> tuple[int, str]:
    """Follow a decaying tail to quiet, stopping before a new onset or a sustained rise."""
    if (limit - edge) * direction <= 0:
        return edge, "fence"
    samples = wave[edge:limit] if direction > 0 else wave[limit:edge][::-1]
    frame = max(1, round(rate * .01))
    seen_quiet = inside_rms <= quiet_thr
    last_quiet = 0
    min_rms, min_end = inside_rms, 0
    width = len(samples)
    reason = "quiet_cap" if seen_quiet else "decay_cap"
    if seen_quiet:
        width = min(width, round(rate * (.05 if direction > 0 else .03)))
    for i, rms in enumerate(_export_frame_rms(samples[:width], frame)):
        offset = i * frame
        if offset >= width:
            break
        if not math.isfinite(rms):
            width = offset if seen_quiet else min_end
            reason = "non_finite"
            break
        if rms <= quiet_thr:
            if not seen_quiet:
                seen_quiet = True
                linger = (.05 if offset == 0 else .04) if direction > 0 else .03
                width = min(width, offset + round(rate * linger))
                reason = "reached_quiet"
            last_quiet = min(width, offset + frame)
        elif seen_quiet:
            if rms >= rise_thr:
                width = last_quiet
                reason = "onset_stop"
                break
        elif rms < min_rms:
            min_rms = rms
            min_end = min(width, offset + frame)
        elif rms >= max(rise_thr, min_rms * 1.35) or rms >= min_rms * 1.6:
            width = min_end
            reason = "rising_stop"
            break

    # A loud edge earns padding only up to a substantial decay, never on a plateau.
    if not seen_quiet and reason != "non_finite":
        flat = min_rms >= inside_rms * 0.85
        width = 0 if flat else min_end
        if reason != "rising_stop":
            reason = "flat_loud_stop" if flat else "decay_min"

    target = edge + direction * width
    if not width:
        return target, reason
    snapped = _zero_crossing(wave, target, min(edge, target), max(edge, target), round(.005 * rate))
    return snapped, reason


def _safe_padding_edge(wave, edge, limit, direction, inside_rms, quiet_thr, rise_thr, rate) -> int:
    target, _ = _safe_padding_edge_with_reason(wave, edge, limit, direction, inside_rms, quiet_thr, rise_thr, rate)
    return target


def apply_safe_export_padding(
    candidates: Sequence[Any],
    waveform: np.ndarray | torch.Tensor,
    *,
    pad_seconds: float,
    blocked_spans: Sequence[Any] = (),
    other_speech_spans: Sequence[Any] = (),
    sample_rate: int = 16000,
) -> int:
    """Extend selected cuts in place without sharing newly acquired audio."""
    if pad_seconds <= 0 or not candidates:
        return 0
    wave = _wave(waveform)
    if not len(wave):
        return 0
    if sample_rate <= 0 or not math.isfinite(pad_seconds):
        raise ValueError("Invalid export sample rate or padding")
    pad = min(.25, float(pad_seconds))
    rate = sample_rate
    duration = len(wave) / rate
    frame = max(1, round(rate * .01))

    # Coalesce only hard masks. Keep each speech interval intact so we can
    # distinguish external neighbors from fragments inside the candidate.
    blocks = []
    for a, b in sorted(set(_export_intervals(blocked_spans))):
        if blocks and a <= blocks[-1][1]:
            blocks[-1] = (blocks[-1][0], max(b, blocks[-1][1]))
        else:
            blocks.append((a, b))
    block_ends = [b for _, b in blocks]
    speech = set(_export_intervals(other_speech_spans))
    speech_by_end = sorted(speech, key=lambda item: (item[1], item[0]))
    speech_ends = [b for _, b in speech_by_end]
    speech_by_start = sorted(speech, key=lambda item: (item[0], item[1]))
    speech_starts = [a for a, _ in speech_by_start]

    # Snapshot all boundaries before mutating candidates. Each pair splits
    # its gap at the same midpoint, independent of processing order.
    ordered = sorted(candidates, key=lambda c: (c.start, c.end))
    bounds = list(_export_intervals(ordered))
    previous_end = None
    changed = 0
    for index, (candidate, (start, end)) in enumerate(zip(ordered, bounds)):
        low = max(0., start - min(.08, pad))
        high = min(duration, end + pad)
        if previous_end is not None:
            low = max(low, (previous_end + start) * .5)
            if previous_end >= end:
                high = end
        previous_end = max(previous_end, end) if previous_end is not None else end
        if index + 1 < len(bounds):
            high = min(high, (end + bounds[index + 1][0]) * .5)

        for j in range(bisect_left(block_ends, low), len(blocks)):
            a, b = blocks[j]
            if a >= high:
                break
            if b <= start + 1e-4:
                low = max(low, b)
            elif a >= end - 1e-4:
                high = min(high, a)
            elif a > start and b < end:
                low, high = start, end
                break
            else:
                if a <= start:
                    low = start
                if b >= end:
                    high = end

        for j in range(bisect_right(speech_ends, start + .02) - 1, -1, -1):
            a, b = speech_by_end[j]
            if b <= low:
                break
            if a < start - .02:
                low = max(low, min(start, b + min(.02, max(0., start - b) * .5)))
                break
        for j in range(bisect_left(speech_starts, end - .02), len(speech_by_start)):
            a, b = speech_by_start[j]
            if a >= high:
                break
            if b > end + .02:
                high = min(high, max(end, a - min(.02, max(0., a - end) * .5)))
                break

        first, last = max(0, round(start * rate)), min(len(wave), round(end * rate))
        if last <= first:
            continue
        original_span = [round(start, 4), round(end, 4)]
        if low >= start and high <= end:
            candidate.diagnostics["export_safe_pad"] = {
                "from": original_span, "to": original_span.copy(),
                "left_reason": "fence", "right_reason": "fence",
            }
            continue
        body = wave[first:last]
        levels = _export_frame_rms(body, frame)
        ref_rms = float(np.percentile(levels, 80))
        if not math.isfinite(ref_rms):
            continue
        quiet_thr = max(1e-4, ref_rms * 10 ** (-22 / 20))
        rise_thr = max(quiet_thr * 2.5, ref_rms * .22)
        # Anchor the last inside frame at the actual end, even for a partial frame.
        tail_rms = float(np.sqrt(np.mean(np.square(body[-frame:], dtype=np.float64))))
        new_first, left_reason = _safe_padding_edge_with_reason(
            wave, first, math.ceil(low * rate), -1, levels[0], quiet_thr, rise_thr, rate,
        )
        new_last, right_reason = _safe_padding_edge_with_reason(
            wave, last, math.floor(high * rate), 1, tail_rms, quiet_thr, rise_thr, rate,
        )
        new_start = new_first / rate if new_first < first else start
        new_end = new_last / rate if new_last > last else end
        candidate.diagnostics["export_safe_pad"] = {
            "from": original_span,
            "to": [round(new_start, 4), round(new_end, 4)],
            "left_reason": left_reason,
            "right_reason": right_reason,
        }
        if new_first != first or new_last != last:
            candidate.start, candidate.end = new_start, new_end
            changed += 1
    return changed


def _valley(wave, center, low, high, rate, body_reference: float | None = None):
    """Return a deep energy valley and the contiguous quiet range around it."""
    step, frame = max(1, round(rate * .001)), max(1, round(rate * .01))
    if high < low:
        return None
    indices = np.arange(low, high + 1, step, dtype=np.int64)
    if not len(indices):
        return None
    rms = _rms_at(wave, indices, frame)
    minimum, typical = float(rms.min()), float(np.percentile(rms, 80))
    if minimum > max(1e-5, typical * .7):
        return None
    ref_for_quiet = typical
    if body_reference is not None and math.isfinite(body_reference) and body_reference > 0:
        if minimum > max(1e-5, body_reference * 0.32):
            return None
        ref_for_quiet = min(typical, body_reference)
    # Center the closest contiguous minimum plateau, avoiding the first-bin
    # bias that otherwise puts every cut at the leading edge of a silence.
    minima = np.flatnonzero(rms <= minimum + max(1e-10, minimum * .01))
    groups = np.split(minima, np.flatnonzero(np.diff(minima) > 1) + 1)
    group = min(groups, key=lambda g: abs(float(indices[g].mean()) - center))
    chosen = int(group[len(group) // 2])
    quiet = rms <= max(1e-5, ref_for_quiet * 10 ** (-18 / 20))
    if not quiet[chosen]:
        quiet = rms <= minimum * 1.05 + 1e-10
    first = last = chosen
    while first > 0 and quiet[first - 1]:
        first -= 1
    while last + 1 < len(indices) and quiet[last + 1]:
        last += 1
    return int(indices[chosen]), int(indices[first]), int(indices[last])


def snap_crop_boundaries_to_valley(
    waveform: np.ndarray, start: float, end: float, sample_rate: int = 16000,
    max_shift: float = .18, pad_seconds: float = .04,
    hard_bounds: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Snap mechanical crop edges while preserving hard parent/blocked bounds.

    Call only for mechanically cropped candidates. Already quiet edges move at
    most 5 ms to a zero crossing. Padding stays inside the selected quiet valley,
    so a 40 ms pause is never turned back into a cut through neighboring speech.
    """
    if sample_rate <= 0 or max_shift < 0 or pad_seconds < 0:
        raise ValueError("Invalid sample rate or boundary refinement limits")
    wave = _wave(waveform)
    if not len(wave):
        return start, end
    duration = len(wave) / sample_rate
    low, high = hard_bounds if hard_bounds is not None else (0., duration)
    low, high = max(0., low), min(duration, high)
    if not (np.isfinite([start, end, low, high]).all() and low < high and start < end):
        raise ValueError("Invalid crop or hard bounds")
    start, end = max(low, start), min(high, end)
    if start >= end:
        raise ValueError("Crop does not intersect hard bounds")
    rate = sample_rate
    lower = int(np.ceil(low * rate))
    upper = min(len(wave) - 1, int(np.floor(high * rate)))
    frame, step = max(1, round(rate * .01)), max(1, round(rate * .001))
    interior = np.arange(round(start * rate), min(len(wave), round(end * rate)), frame)
    reference = float(np.percentile(_rms_at(wave, interior, frame), 80)) if len(interior) else 0.
    quiet_threshold = max(1e-5, reference * 10 ** (-18 / 20))

    def snap(boundary, direction):
        index = int(np.clip(round(boundary * rate), lower, upper))
        radius = round(max_shift * rate)
        lo, hi = max(lower, index - radius), min(upper, index + radius)
        local_rms = float(_rms_at(wave, np.array([index]), frame)[0])
        if local_rms <= quiet_threshold:
            return _zero_crossing(wave, index, lo, hi, round(.005 * rate)) / rate
        valley = _valley(wave, index, lo, hi, rate, body_reference=reference)
        if valley is None:
            return boundary
        point, quiet_low, quiet_high = valley
        padded = int(np.clip(point + direction * round(pad_seconds * rate), quiet_low, quiet_high))
        return _zero_crossing(wave, padded, quiet_low, quiet_high, step * 5) / rate

    snapped = (snap(start, -1), snap(end, 1))
    if snapped[0] >= snapped[1]:
        return start, end
    return snapped


def find_outward_speech_valley(
    waveform: np.ndarray,
    boundary: float,
    direction: int,
    *,
    body_start: float,
    body_end: float,
    hard_limit: float,
    sample_rate: int = 16000,
    max_shift: float = 0.35,
    min_quiet_seconds: float = 0.02,
    pad_seconds: float = 0.03,
) -> tuple[float, str]:
    """Recover a cut syllable up to the first sustained pause on the requested side."""
    values = (boundary, body_start, body_end, hard_limit, sample_rate, max_shift, min_quiet_seconds, pad_seconds)
    if (not all(math.isfinite(v) for v in values) or sample_rate <= 0 or direction not in (-1, 1)
            or max_shift < 0 or min_quiet_seconds <= 0 or pad_seconds < 0 or body_end <= body_start):
        raise ValueError("Invalid outward valley search parameters")

    boundary = float(boundary)
    wave = _wave(waveform)
    duration = len(wave) / sample_rate
    if not len(wave) or not 0.0 <= boundary <= duration:
        return boundary, "no_valley"
    start = max(0, round(body_start * sample_rate))
    end = min(len(wave), round(body_end * sample_rate))
    if start >= end:
        return boundary, "no_valley"
    frame = max(1, round(0.01 * sample_rate))
    levels = _export_frame_rms(wave[start:end], frame)
    if not len(levels):
        return boundary, "no_valley"
    ref_rms, p10 = map(float, np.percentile(levels, (80, 10)))
    if not math.isfinite(ref_rms) or not math.isfinite(p10) or ref_rms <= 0:
        return boundary, "no_valley"
    quiet_thr = max(1e-4, min(ref_rms * 0.22, max(ref_rms * 10 ** (-18 / 20), p10 * 1.35)))

    # Round the hard stop toward the clip, even for a sub-sample gap midpoint.
    if direction > 0:
        limit_sec = min(duration, float(hard_limit), boundary + max_shift)
        lim_idx = math.floor(limit_sec * sample_rate)
    else:
        limit_sec = max(0.0, float(hard_limit), boundary - max_shift)
        lim_idx = math.ceil(limit_sec * sample_rate)
    edge_idx = round(boundary * sample_rate)
    local_rms = _rms_at(wave, np.array([edge_idx]), frame)[0]
    if (limit_sec - boundary) * direction <= 1e-6 or (lim_idx - edge_idx) * direction <= 0:
        return boundary, "already_quiet" if local_rms <= quiet_thr else "no_valley"

    radius = round(0.005 * sample_rate)
    if local_rms <= quiet_thr:
        lo, hi = sorted((edge_idx, lim_idx))
        snapped = _zero_crossing(wave, edge_idx, lo, hi, radius) / sample_rate
        # Rounding a fractional-sample boundary must not turn a nudge inward.
        if not 0.0 <= (snapped - boundary) * direction <= 0.005 + 1e-12:
            snapped = boundary
        return snapped, "already_quiet"

    step = max(1, radius)
    hop = direction * step
    indices = np.arange(edge_idx + hop, lim_idx, hop, dtype=np.int64)
    indices = np.append(indices, lim_idx)
    rms = _rms_at(wave, indices, frame)
    quiet = rms <= quiet_thr
    # Each pair is a complete quiet run [first, stop), in outward order.
    runs = np.flatnonzero(np.diff(np.r_[False, quiet, False])).reshape(-1, 2)
    min_quiet_samples = max(1, round(min_quiet_seconds * sample_rate))
    for first, stop in runs:
        q_start, q_end = int(indices[first]), int(indices[stop - 1])
        run_len = abs(q_end - q_start)
        if min(run_len + frame, abs(lim_idx - q_start) + frame // 2) < min_quiet_samples:
            continue
        resumed_speech = np.any(rms[stop:] > quiet_thr)
        max_pad_samples = run_len // 2 if resumed_speech else run_len
        offset = min(round(pad_seconds * sample_rate), max_pad_samples)
        target = q_start + direction * offset
        bound_far = q_start + direction * max_pad_samples
        lo, hi = sorted((q_start, bound_far))
        chosen = _zero_crossing(wave, target, lo, hi, radius)
        return chosen / sample_rate, "outward_valley"
    return boundary, "no_valley"


def _longest_voiced_run(mask: np.ndarray, hop: int, frame: int, rate: int) -> float:
    longest = current = 0
    for voiced in mask:
        current = current + 1 if voiced else 0
        longest = max(longest, current)
    return (longest * hop + frame - hop) / rate if longest else 0.


def estimate_voiced_f0_stats(waveform, sample_rate: int = 16000) -> dict:
    """Estimate voiced pitch with YIN differences and a periodicity check.

    Unvoiced frames do not contribute a zero pitch. Missing estimates remain
    explicit, so callers cannot confuse silence with a low-register speaker.
    The first credible period is used to avoid selecting its octave multiples.
    """
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    wave = np.nan_to_num(_wave(waveform), nan=0., posinf=0., neginf=0.)
    result = {
        "f0_median_hz": None,
        "f0_p15_hz": None,
        "f0_p85_hz": None,
        "voiced_seconds": 0.,
        "voiced_ratio": 0.,
        "voiced_run_seconds": 0.,
        "f0_low_register_run_seconds": 0.,
        "f0_high_register_run_seconds": 0.,
        "f0_periodicity": 0.,
        "f0_stable": False,
    }
    frame, hop = max(8, round(.05 * sample_rate)), max(1, round(.01 * sample_rate))
    min_lag = max(2, int(sample_rate / 650))
    max_lag = min(frame - 2, int(np.ceil(sample_rate / 65)))
    if len(wave) < frame or max_lag <= min_lag:
        return result
    starts = np.arange(0, len(wave) - frame + 1, hop)
    powers = _rms_at(wave, starts + frame // 2, frame)
    energy_floor = max(.003, float(np.percentile(powers, 85)) * .08)
    pitches = np.full(len(starts), np.nan)
    periodicities = np.full(len(starts), np.nan)
    lags = np.arange(1, max_lag + 1)
    fft_size = 1 << (2 * frame - 1).bit_length()
    active = np.flatnonzero(powers >= energy_floor)
    for begin in range(0, len(active), 256):
        indices = active[begin:begin + 256]
        frames = wave[starts[indices, None] + np.arange(frame)]
        frames = frames.astype(np.float64)
        frames -= frames.mean(axis=1, keepdims=True)
        spectrum = np.fft.rfft(frames, n=fft_size, axis=1)
        autocorrelation = np.fft.irfft(spectrum * spectrum.conj(), n=fft_size, axis=1)
        energy = np.column_stack((np.zeros(len(frames)), np.cumsum(frames ** 2, axis=1)))
        left_energy = energy[:, frame - lags]
        right_energy = energy[:, -1, None] - energy[:, lags]
        difference = np.maximum(0., left_energy + right_energy - 2 * autocorrelation[:, lags])
        normalized = difference * lags / np.maximum(np.cumsum(difference, axis=1), 1e-20)
        periodicity = autocorrelation[:, lags] / np.sqrt(np.maximum(left_energy * right_energy, 1e-20))
        for row, output_index in enumerate(indices):
            curve = normalized[row]
            # Index k represents lag k + 1. Only local minima inside the
            # requested pitch range are eligible for parabolic interpolation.
            minima = np.flatnonzero((curve[1:-1] <= curve[:-2]) & (curve[1:-1] < curve[2:])) + 1
            minima = minima[(minima + 1 >= min_lag) & (curve[minima] <= .20)
                            & (periodicity[row, minima] >= .75)]
            if not len(minima):
                continue
            selected = int(minima[0])
            before, center, after = curve[selected - 1:selected + 2]
            curvature = before - 2 * center + after
            offset = .5 * (before - after) / curvature if curvature > 1e-12 else 0.
            period = selected + 1 + float(np.clip(offset, -.5, .5))
            frequency = sample_rate / period
            if 65 <= frequency <= 650:
                pitches[output_index] = frequency
                periodicities[output_index] = periodicity[row, selected]
    voiced = np.isfinite(pitches)
    if not voiced.any():
        return result
    median, low, high = np.percentile(pitches[voiced], [50, 15, 85])
    continuity = float(np.median(periodicities[voiced]))
    # Count the union of voiced frame intervals, including overlap across
    # isolated unvoiced frames without counting those samples twice.
    voiced_starts = starts[voiced]
    voiced_seconds = (frame + np.minimum(frame, np.diff(voiced_starts)).sum()) / sample_rate
    result.update({
        "f0_median_hz": round(float(median), 2),
        "f0_p15_hz": round(float(low), 2),
        "f0_p85_hz": round(float(high), 2),
        "voiced_seconds": round(voiced_seconds, 3),
        "voiced_ratio": round(float(voiced.mean()), 4),
        "voiced_run_seconds": round(_longest_voiced_run(voiced, hop, frame, sample_rate), 3),
        "f0_low_register_run_seconds": round(_longest_voiced_run(voiced & (pitches < 145), hop, frame, sample_rate), 3),
        "f0_high_register_run_seconds": round(_longest_voiced_run(voiced & (pitches > 235), hop, frame, sample_rate), 3),
        "f0_periodicity": round(continuity, 4),
        "f0_stable": bool(high / max(low, 1.) <= 1.8 and continuity >= .8),
    })
    return result


_SPEAKER_CHANGE_WINDOW = .6


def _speaker_change_starts(start, end):
    if end - start < 2.2:
        return np.empty(0)
    last = end - _SPEAKER_CHANGE_WINDOW
    starts = np.arange(start, last + 1e-8, .2)
    if last - starts[-1] > 1e-6:
        starts = np.r_[starts, last]
    return starts


def _speaker_window_bounds(num_samples, starts, sample_rate):
    win_samples = round(_SPEAKER_CHANGE_WINDOW * sample_rate)
    last = num_samples - win_samples
    indices = (min(round(start * sample_rate), last) for start in starts)
    return [(index, index + win_samples) for index in indices]


def _speaker_window_slices(wave, starts, sample_rate):
    return [wave[a:b] for a, b in _speaker_window_bounds(len(wave), starts, sample_rate)]


def speaker_change_window_bounds(num_samples, start, end, sample_rate=16000) -> list[tuple[int, int]]:
    """Return the detector's half-open sample intervals on the original recording."""
    starts = _speaker_change_starts(max(0., start), min(num_samples / sample_rate, end))
    return _speaker_window_bounds(num_samples, starts, sample_rate)


def speaker_change_windows(waveform, start, end, sample_rate=16000):
    """Collect the detector's fixed-length windows for batched embedding."""
    wave = _wave(waveform)
    return [wave[a:b] for a, b in speaker_change_window_bounds(len(wave), start, end, sample_rate)]


def detect_speaker_change_valleys(
    waveform, start: float = 0., end: float | None = None, *,
    embed_windows: Callable | None = None, target_centroid=None, target_threshold: float = .55,
    sample_rate: int = 16000, precomputed_embeddings: np.ndarray | None = None,
) -> list[float]:
    """Locate speaker changes with 600 ms embeddings every 200 ms.

    ``embed_windows`` receives a list of mono NumPy slices and returns an N x D
    matrix. Cuts use absolute source times. A target-affinity change requires
    at least one second of target support; a cosine drop above 0.30 is also
    sufficient. Every child still needs independent identity verification.
    """
    if sample_rate <= 0 or not np.isfinite([start, target_threshold]).all():
        raise ValueError("Invalid sample rate or speaker-change limits")
    wave = _wave(waveform)
    duration = len(wave) / sample_rate
    end = duration if end is None else end
    if not np.isfinite(end) or end < start:
        raise ValueError("Invalid speaker-change span")
    start, end = max(0., start), min(duration, end)
    starts = _speaker_change_starts(start, end)
    if not len(starts):
        return []
    window = _SPEAKER_CHANGE_WINDOW
    embeddings = precomputed_embeddings
    if embeddings is None:
        if embed_windows is None:
            raise TypeError("embed_windows or precomputed_embeddings is required")
        embeddings = embed_windows(_speaker_window_slices(wave, starts, sample_rate))
    if hasattr(embeddings, "detach"):
        embeddings = embeddings.detach().cpu().numpy()
    embeddings = np.asarray(embeddings, dtype=np.float64)
    if embeddings.ndim != 2 or len(embeddings) != len(starts):
        raise ValueError("embed_windows must return one embedding per window")
    norms = np.linalg.norm(embeddings, axis=1)
    valid = np.isfinite(embeddings).all(axis=1) & (norms > 1e-8)
    embeddings = embeddings / np.maximum(norms[:, None], 1e-8)
    affinity = None
    if target_centroid is not None:
        if hasattr(target_centroid, "detach"):
            target_centroid = target_centroid.detach().cpu().numpy()
        centroid = np.asarray(target_centroid, dtype=np.float64).reshape(-1)
        if len(centroid) != embeddings.shape[1]:
            raise ValueError("Target centroid and window embedding dimensions differ")
        norm = float(np.linalg.norm(centroid))
        if np.isfinite(centroid).all() and norm > 1e-8:
            affinity = embeddings @ (centroid / norm)
    centers = starts + window / 2
    candidates = []
    for index in range(len(starts) - 1):
        center = float((centers[index] + centers[index + 1]) / 2)
        if center - start < .6 or end - center < .6:
            continue
        similarity = float(embeddings[index] @ embeddings[index + 1])
        drop = 1. - similarity if valid[index:index + 2].all() else 0.
        affinity_jump = 0.
        if affinity is not None:
            left = np.flatnonzero((starts + window <= center + 1e-6) & (starts >= center - 1.2))
            right = np.flatnonzero((starts >= center - 1e-6) & (starts + window <= center + 1.2))
            for target, other in ((left, right), (right, left)):
                if not len(target) or not len(other) or not valid[np.r_[target, other]].all():
                    continue
                coverage = starts[target[-1]] + window - starts[target[0]]
                if coverage < 1. - 1e-6 or float(affinity[target].min()) < target_threshold:
                    continue
                target_score, other_score = float(np.median(affinity[target])), float(np.median(affinity[other]))
                if other_score <= target_threshold - .12 and target_score - other_score >= .20:
                    affinity_jump = max(affinity_jump, target_score - other_score)
        if drop > .30 or affinity_jump > 0:
            candidates.append((max(drop, affinity_jump), center))
    cuts = []
    for strength, center in sorted(candidates, reverse=True):
        low, high = max(start + .6, center - .18), min(end - .6, center + .18)
        if high < low:
            continue
        first = int(np.ceil(low * sample_rate))
        last = min(len(wave) - 1, int(np.floor(high * sample_rate)))
        if first > last:
            continue
        cut, _ = snap_crop_boundaries_to_valley(
            wave, center, end, sample_rate, max_shift=.18, pad_seconds=0., hard_bounds=(low, end))
        cut = float(np.clip(cut, low, high))
        if abs(cut - center) < 1 / sample_rate:
            # Seamless handoffs may have no deep silence. Their identity change
            # still supplies the cut; use the least energetic 10 ms nearby.
            points = np.arange(first, last + 1, max(1, round(.001 * sample_rate)))
            energy = _rms_at(wave, points, max(1, round(.01 * sample_rate)))
            minimum = energy.min()
            choices = points[energy <= minimum + max(1e-10, minimum * .01)]
            point = int(choices[np.argmin(abs(choices / sample_rate - center))])
            cut = _zero_crossing(wave, point, first, last, round(.005 * sample_rate)) / sample_rate
        else:
            cut = _zero_crossing(wave, round(cut * sample_rate), first, last,
                                 round(.005 * sample_rate)) / sample_rate
        if all(abs(cut - previous) >= .6 for previous in cuts):
            cuts.append(cut)
    return sorted(cuts)


def _fragment_value(fragment, name, default=None):
    return fragment.get(name, default) if isinstance(fragment, dict) else getattr(fragment, name, default)


def _estimated(fragment):
    return bool(_fragment_value(fragment, "timing_estimated", False)
                or (_fragment_value(fragment, "diagnostics", {}) or {}).get("timing_estimated"))


def _text_cuts(text, fragments):
    """Map fragment boundaries onto original text without changing any character."""
    normalized = re.sub(r"\s+", "", text)
    parts = [re.sub(r"\s+", "", str(_fragment_value(f, "whisper_text", None)
                                   or _fragment_value(f, "text", ""))) for f in fragments]
    if not all(parts) or "".join(parts) != normalized:
        return None
    positions = [index for index, character in enumerate(text) if not character.isspace()]
    offsets, consumed = [0], 0
    for part in parts[:-1]:
        consumed += len(part)
        offsets.append(positions[consumed])
    return offsets + [len(text)]


def split_overlong_sentences(
    accepted: list, stem_waveform: np.ndarray, by_turn_fragments: dict,
    sample_rate: int = 16000, max_seconds: float = 12., min_part_seconds: float | None = None,
    *, preserve_scores: bool = False,
) -> list:
    """Recursively split only at timestamped, text-aligned acoustic boundaries.

    No inferred character-time proportions are accepted. Corrected text which
    cannot be mapped exactly to the original fragments is retained for review.
    By default children require new identity scoring. Direct exports can keep
    the parent's scores as provenance, without claiming exact verification.
    """
    if min_part_seconds is None:
        min_part_seconds = min(2.2, max_seconds / 2)
    if sample_rate <= 0 or min_part_seconds <= 0 or max_seconds < 2 * min_part_seconds:
        raise ValueError("Invalid long-sentence split limits")
    wave = _wave(stem_waveform)
    output = []

    def split(candidate, fragments, origin):
        if candidate.end - candidate.start <= max_seconds + 1e-9:
            return [candidate]
        # Mixed timed/untimed Whisper windows can include an estimated fragment
        # spanning the whole turn. Checking only the two adjacent fragments
        # would then assign its text to one half while its audio spans both.
        invalid_timing = any(_estimated(fragment) for fragment in fragments)
        invalid_timing = invalid_timing or any(
            float(_fragment_value(left, "end")) > float(_fragment_value(right, "start")) + .001
            for left, right in zip(fragments, fragments[1:]))
        if invalid_timing:
            candidate.diagnostics["overlong_unsplit"] = True
            candidate.diagnostics["overlong_unsplit_reason"] = "estimated_or_overlapping_timestamps"
            return [candidate]
        text = candidate.text or candidate.whisper_text
        text_offsets = _text_cuts(text, fragments)
        whisper_offsets = _text_cuts(candidate.whisper_text or text, fragments)
        reason = "no_reliable_timed_fragments"
        if len(fragments) >= 2 and text_offsets is not None and whisper_offsets is not None:
            from .word_boundaries import real_words

            words = real_words(candidate.diagnostics.get("word_timestamps", ()))
            choices = []
            midpoint = (candidate.start + candidate.end) / 2
            for index in range(1, len(fragments)):
                left, right = fragments[index - 1:index + 1]
                if any(_estimated(f) for f in (left, right)):
                    continue
                left_end = float(_fragment_value(left, "end"))
                right_start = float(_fragment_value(right, "start"))
                left_text = str(_fragment_value(left, "whisper_text", "") or _fragment_value(left, "text", ""))
                if right_start < left_end - .001:
                    continue
                if right_start - left_end < .04 - 1e-8 and not re.search(r"[。！？!?][\"'”’）】》]*$", left_text.strip()):
                    continue
                center = (left_end + right_start) / 2
                low = max(candidate.start + min_part_seconds, center - .25)
                high = min(candidate.end - min_part_seconds, center + .25, len(wave) / sample_rate)
                if right_start - left_end >= .01:
                    low, high = max(low, left_end), min(high, right_start)
                if words:
                    # A valley outside a whole word can still move it to the wrong text half.
                    left_limit = max((w["end"] for w in words if w["end"] <= left_end + .005), default=low)
                    right_limit = min((w["start"] for w in words if w["start"] >= right_start - .005), default=high)
                    low, high = max(low, left_limit), min(high, right_limit)
                if low > high:
                    continue
                valley = _valley(wave, round(center * sample_rate),
                                 max(0, int(np.ceil(low * sample_rate))),
                                 min(len(wave) - 1, int(np.floor(high * sample_rate))), sample_rate)
                if valley is None:
                    continue
                point, qlow, qhigh = valley
                cut = _zero_crossing(wave, point, qlow, qhigh, round(.005 * sample_rate)) / sample_rate
                # A nearby vowel minimum can lie inside a word. Preserve the
                # shared boundary and both text halves; never duplicate a word.
                crossing = next((w for w in words if w["start"] < cut < w["end"]), None)
                if crossing is not None:
                    options = [edge for edge in (crossing["start"], crossing["end"])
                               if abs(edge - cut) <= .08 and left_end - .001 <= edge <= right_start + .001
                               and low <= edge <= high
                               and not any(w["start"] < edge < w["end"] for w in words)]
                    if not options:
                        continue
                    cut = min(options, key=lambda edge: abs(edge - cut))
                choices.append((abs(cut - midpoint), index, cut))
            if choices:
                _, index, cut = min(choices)
                children = []
                for begin, finish, a, b in ((candidate.start, cut, 0, index),
                                           (cut, candidate.end, index, len(fragments))):
                    child = deepcopy(candidate)
                    child.start, child.end = begin, finish
                    child.text = text[text_offsets[a]:text_offsets[b]]
                    whisper = candidate.whisper_text or text
                    child.whisper_text = whisper[whisper_offsets[a]:whisper_offsets[b]]
                    child.audio_file = child.text_file = child.video_file = ""
                    if preserve_scores:
                        child.diagnostics["scores_inherited_from_overlong_split"] = True
                    else:
                        for field in ('speaker_score', 'window_min_score', 'window_p20_score',
                                      'speaker_vote_ratio', 'window_vote_ratio'):
                            setattr(child, field, 0.)
                    for key in ('acoustic_identity_audit', 'ledger_candidate_key', 'review_navigation'):
                        child.diagnostics.pop(key, None)
                    child.diagnostics['exact_audio_verified'] = False
                    for key in ('word_timestamps', 'stt_fragments', 'transcription_fragments', 'estimated_word_timestamps'):
                        entries = child.diagnostics.get(key)
                        if isinstance(entries, list):
                            child.diagnostics[key] = [entry for entry in entries
                                if isinstance(entry, dict)
                                and isinstance(entry.get('start'), (int, float))
                                and isinstance(entry.get('end'), (int, float))
                                and begin <= entry['start'] < entry['end'] <= finish]
                            if any(isinstance(entry, dict)
                                   and isinstance(entry.get('start'), (int, float))
                                   and isinstance(entry.get('end'), (int, float))
                                   and min(finish, entry['end']) > max(begin, entry['start'])
                                   and entry not in child.diagnostics[key] for entry in entries):
                                child.diagnostics['split_timing_incomplete'] = True
                    if "estimated_word_timestamps" in child.diagnostics:
                        child.diagnostics["timing_estimated"] = bool(child.diagnostics["estimated_word_timestamps"])
                    child.diagnostics.pop("acoustic_qc", None)
                    child.diagnostics.pop("overlong_unsplit", None)
                    child.diagnostics.pop("overlong_unsplit_reason", None)
                    child.diagnostics["overlong_split_from"] = list(origin)
                    child.diagnostics["overlong_split_cut"] = cut
                    child.diagnostics["stt_fragment_count"] = b - a
                    children.extend(split(child, fragments[a:b], origin))
                return children
            reason = "no_safe_acoustic_fragment_boundary"
        elif fragments and (text_offsets is None or whisper_offsets is None):
            reason = "fragment_text_mismatch"
        candidate.diagnostics["overlong_unsplit"] = True
        candidate.diagnostics["overlong_unsplit_reason"] = reason
        return [candidate]

    for candidate in accepted:
        if candidate.end - candidate.start <= max_seconds + 1e-9:
            output.append(candidate)
            continue
        key = (candidate.start, candidate.end)
        fragments = by_turn_fragments.get(key)
        if fragments is None:
            index = candidate.diagnostics.get("transcription_span_index")
            fragments = by_turn_fragments.get(index, [])
        # The segmenter may join several genuinely timestamped chunks into one
        # sentence. Preserve their real pause boundaries, while its proportional
        # punctuation splits remain explicitly estimated and cannot drive cuts.
        expanded = []
        for fragment in fragments or []:
            nested = (_fragment_value(fragment, "diagnostics", {}) or {}).get("transcription_fragments")
            expanded.extend(nested if nested else [fragment])
        fragments = expanded
        fragments = sorted(fragments or [], key=lambda f: (float(_fragment_value(f, "start")),
                                                           float(_fragment_value(f, "end"))))
        fragments = [f for f in fragments
                     if float(_fragment_value(f, "start")) >= candidate.start - .05
                     and float(_fragment_value(f, "end")) <= candidate.end + .05]
        output.extend(split(candidate, fragments, key))
    return output


def _effective_bandwidth_khz(wave: np.ndarray, sample_rate: int, frame_rms: np.ndarray, starts: np.ndarray, frame: int) -> float:
    if len(wave) < 64 or sample_rate <= 0:
        return 0.0
    if len(frame_rms):
        peak_rms = float(np.max(frame_rms))
        active_idx = [int(i) for i, r in enumerate(frame_rms) if r >= max(0.005, peak_rms * 0.25)]
    else:
        active_idx = []
    if active_idx:
        chunks = [wave[int(starts[i]) : min(len(wave), int(starts[i]) + frame)] for i in active_idx[:120]]
        seg = np.concatenate([c for c in chunks if len(c) > 0])
    else:
        seg = wave
    if len(seg) < 64:
        return 0.0
    spec = np.abs(np.fft.rfft((seg - seg.mean()) * np.hanning(len(seg)))) ** 2
    if len(spec) < 2:
        return 0.0
    spec[0] = 0.0
    total = float(np.sum(spec))
    if total <= 1e-20:
        return 0.0
    cdf = np.cumsum(spec) / total
    idx95 = int(np.searchsorted(cdf, 0.95))
    freqs = np.fft.rfftfreq(len(seg), d=1.0 / sample_rate)
    return round(float(freqs[min(idx95, len(freqs) - 1)]) / 1000.0, 2)


def evaluate_clip_acoustics(
    waveform: np.ndarray, sample_rate: int = 16000,
    speaker_score: float = 0., window_min: float = 0.,
    *,
    raw_waveform: np.ndarray | None = None,
) -> dict:
    """Grade the exported WAV and measure its difference from the original mix."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    raw = _wave(waveform)
    invalid = not np.isfinite(raw).all()
    wave = np.nan_to_num(_wave(waveform), nan=0., posinf=0., neginf=0.)
    duration = len(wave) / sample_rate
    peak = float(np.max(np.abs(wave))) if len(wave) else 0.
    clipping = float(np.mean(np.abs(wave) >= .985)) if len(wave) else 0.
    frame = max(1, round(.02 * sample_rate))
    starts = np.arange(0, len(wave), frame)
    rms, voiced_frames = speech_energy_frames(wave, sample_rate)
    lead = wave[:max(1, round(.025 * sample_rate))]
    lead_rms = float(np.sqrt(np.mean(np.square(lead, dtype=np.float64)))) if len(lead) else 0.
    snr, effective = 0., 0.
    if len(rms):
        signal = float(np.percentile(rms, 85))
        noise = max(.001, float(np.percentile(rms, 10)))
        if signal > .001 and noise > signal * .5:
            # Analyze a representative voiced frame sequence, bounded to 1 s.
            center = int(starts[int(np.argmax(rms))])
            segment = wave[max(0, center - sample_rate // 2):min(len(wave), center + sample_rate // 2)]
            if len(segment) >= 8:
                spectrum = np.abs(np.fft.rfft((segment - segment.mean()) * np.hanning(len(segment)))) ** 2
                spectrum = spectrum[1:]
                flatness = float(np.exp(np.mean(np.log(np.maximum(spectrum, 1e-20))))
                                 / max(float(spectrum.mean()), 1e-20))
                noise = max(.001, signal * np.sqrt(min(1., flatness)))
        snr = max(0., 20 * np.log10(max(signal, .001) / noise))
        effective = np.minimum(frame, len(wave) - starts[voiced_frames]).sum() / sample_rate
    bw_khz = _effective_bandwidth_khz(wave, sample_rate, rms, starts, frame)
    raw_clipping = 0.0
    raw_difference = 0.0
    if raw_waveform is not None and len(wave):
        raw_arr = np.nan_to_num(_wave(raw_waveform), nan=0., posinf=0., neginf=0.)
        n_common = min(len(wave), len(raw_arr))
        if n_common > 0:
            raw_clipping = float(np.mean(np.abs(raw_arr[:n_common]) >= .985))
            w_c = wave[:n_common]
            r_c = raw_arr[:n_common]
            stem_energy = float(np.dot(w_c, w_c))
            if stem_energy > 1e-8:
                alpha = float(np.clip(np.dot(r_c, w_c) / stem_energy, 0.1, 10.0))
                proj = alpha * w_c
                residual = r_c - proj
                med_rms = float(np.median(rms)) if len(rms) else 0.0
                active_mask = np.zeros(n_common, dtype=bool)
                for idx_s, start in enumerate(starts):
                    s0 = int(start)
                    if s0 >= n_common:
                        break
                    if rms[idx_s] >= max(0.004, med_rms):
                        active_mask[s0 : min(n_common, s0 + frame)] = True
                if np.any(active_mask):
                    proj_rms = float(np.sqrt(np.mean(proj[active_mask] ** 2)))
                    res_rms = float(np.sqrt(np.mean(residual[active_mask] ** 2)))
                    # The removed component says nothing about music still in the stem.
                    raw_difference = float(res_rms / max(proj_rms, 1e-6))
    grade = "Review"
    if not invalid and effective >= .15:
        if (speaker_score >= .70 and window_min >= .60 and snr >= 18
                and clipping < .001 and 1.5 <= duration <= 10.):
            grade = "Silver" if raw_clipping >= 0.005 else "Gold"
        elif speaker_score >= .55 and snr >= 12 and clipping < .005 and duration >= .25:
            grade = "Silver"
    return {
        **estimate_voiced_f0_stats(wave, sample_rate),
        "snr_db": round(float(snr), 2),
        "clipping_ratio": round(clipping, 6),
        "effective_speech_seconds": round(float(effective), 3),
        "quality_grade": grade,
        "duration_seconds": round(duration, 3),
        "peak_dbfs": round(float(20 * np.log10(max(peak, 1e-10))), 2),
        "lead_rms_dbfs_25ms": float(20 * np.log10(max(lead_rms, 1e-10))),
        "effective_bandwidth_khz": bw_khz,
        "raw_clipping_ratio": round(raw_clipping, 6),
        "raw_difference_ratio": round(raw_difference, 4),
    }


def _speaker_purity_risk(candidate):
    diagnostics = candidate.diagnostics
    if diagnostics.get("excluded_role_rejected") or diagnostics.get("speaker_purity_flag"):
        return True
    exact = diagnostics.get("exact_multichannel_certificate") or {}
    if exact.get("positive_conflict") and exact.get("span") == [candidate.start, candidate.end]:
        return True
    # Both neighbours retain the join decision. Flag only the one containing the suspect voice.
    return any(
        min(candidate.end, b) - max(candidate.start, a) >= .35 - 1e-9
        for decision in diagnostics.get("touching_merge_rejections", ())
        for row in decision["windows"] for a, b in [row["span"]]
    )


def annotate_clip_review(candidate, *, use_stt):
    """Combine actual WAV measurements and timeline evidence without changing audio or acceptance."""
    from .word_boundaries import real_words

    diagnostics = candidate.diagnostics
    qc = diagnostics["acoustic_qc"]
    text = candidate.whisper_text or candidate.text
    words = [word for word in real_words(diagnostics.get("word_timestamps", ()))
             if word["start"] < candidate.end and word["end"] > candidate.start
             and any(c.isalnum() for c in word.get("text", ""))]
    voiced = qc["effective_speech_seconds"]
    delay = max(0., words[0]["start"] - candidate.start) if words else 0.
    # At least this much speech must have occurred before the first aligned word.
    leading = max(0., voiced - (candidate.duration - delay))
    gap = transcript_gap_reason(text, candidate.duration, voiced, delay, leading) if words else ""
    if use_stt and not text.strip() and voiced >= 3.5 and candidate.duration >= 5.:
        gap = "missing_transcript"
    for retry in diagnostics.get("transcription_coverage_retry", ()):
        a, b = retry["span"]
        if not retry["adopted"] and candidate.start <= a + .001 and candidate.end >= b - .001:
            gap = retry["reason"]
            break

    estimated_lead = any(
        _estimated(part) and part["start"] <= words[0]["start"] + 1e-6
        for part in diagnostics.get("estimated_word_timestamps", diagnostics.get("transcription_fragments", ()))
    ) if words else False
    aligned = bool(words and not estimated_lead and re.sub(r"[\W_]", "", text).startswith(
        re.sub(r"[\W_]", "", words[0]["text"])))
    lead_risk = bool(use_stt and (not aligned or gap) and qc["lead_rms_dbfs_25ms"] > -32.)
    purity = _speaker_purity_risk(candidate)
    coverage = None
    if use_stt:
        mismatch = any(not row.get("superseded") and row["span"][0] < candidate.end
                       and row["span"][1] > candidate.start
                       for row in diagnostics.get("transcription_text_mismatch", ()))
        coverage = bool(aligned and not gap and not mismatch and not diagnostics.get("timing_estimated")
                        and not diagnostics.get("split_timing_incomplete"))
    flags = {"lead_clipped_risk": lead_risk, "transcript_coverage_ok": coverage, "speaker_purity_flag": purity}
    if gap and use_stt:
        flags["transcript_coverage_reason"] = gap
    diagnostics.update(flags)
    qc.update(flags)
    if purity or (gap and use_stt):
        qc["quality_grade"] = "Review"
    issues = acoustic_qc_flags(qc)
    if issues:
        diagnostics["acoustic_qc_flags"] = issues


def acoustic_qc_flags(qc: dict) -> list[str]:
    flags: list[str] = []
    bw = float(qc.get("effective_bandwidth_khz") or 0.0)
    if 0.0 < bw < 4.5:
        flags.append("narrow_bandwidth")
    if float(qc.get("raw_clipping_ratio") or 0.0) >= 0.002:
        flags.append("raw_clipping")
    if qc.get("lead_clipped_risk"):
        flags.append("lead_clipped_risk")
    if qc.get("transcript_coverage_ok") is False:
        flags.append("transcript_coverage_incomplete")
    if qc.get("speaker_purity_flag"):
        flags.append("speaker_purity_flag")
    return flags
