"""Find recurring opening and ending music directly on the selected audio tracks."""
from __future__ import annotations

import hashlib
import logging
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from . import config
from .types import TimeSpan

LOGGER = logging.getLogger(__name__)
_RATE = 8000
_WINDOW = _RATE
_HOP = _RATE // 2
_STEP = _HOP / _RATE
_BANDS = 32
_SHINGLE_LEN = 8
_MAX_MATRIX_ELEMENTS = 16 * 1024 * 1024  # 64 MiB of float32 per pair


@dataclass(frozen=True)
class _Fingerprint:
    features: np.ndarray
    active: np.ndarray
    duration: float
    shingle_len: int = _SHINGLE_LEN


def theme_spans_digest(spans: Sequence[TimeSpan]) -> str:
    """Canonical order and sample precision keep equivalent masks on the same key."""
    if not spans:
        return ""
    intervals = sorted((round(s.start * 32000), round(s.end * 32000)) for s in spans)
    return hashlib.sha256(repr(intervals).encode("ascii")).hexdigest()[:16]


def _mel_filters() -> np.ndarray:
    # Equal steps in log(1 + Hz / 700) give equal mel spacing.
    edges = 700.0 * np.expm1(np.linspace(0.0, np.log1p(_RATE / 1400.0), _BANDS + 2))
    hz = np.fft.rfftfreq(_WINDOW, 1 / _RATE)[:, None]
    rising = (hz - edges[:-2]) / (edges[1:-1] - edges[:-2])
    falling = (edges[2:] - hz) / (edges[2:] - edges[1:-1])
    return np.maximum(0.0, np.minimum(rising, falling)).astype(np.float32)


def _fingerprint(
    samples: np.ndarray, filters: np.ndarray, shingle_len: int = _SHINGLE_LEN,
) -> _Fingerprint:
    frames = np.lib.stride_tricks.sliding_window_view(samples, _WINDOW)[::_HOP]
    window = np.hanning(_WINDOW).astype(np.float32)
    rms = np.empty(len(frames), dtype=np.float32)
    log_mel = np.empty((len(frames), _BANDS), dtype=np.float32)
    for first in range(0, len(frames), 128):
        block = frames[first:first + 128]
        section = slice(first, first + len(block))
        rms[section] = np.sqrt(np.mean(block * block, axis=1))
        spectrum = np.fft.rfft(block * window, axis=1)
        power = np.abs(spectrum).astype(np.float32)
        np.square(power, out=power)
        log_mel[section] = np.log1p(power @ filters)

    # A phrase encodes changes in spectral shape across shingle_len + 1 source frames.
    delta = log_mel[1:] - log_mel[:-1]
    phrases = np.lib.stride_tricks.sliding_window_view(delta, shingle_len, axis=0)
    features = phrases.swapaxes(1, 2).copy().reshape(len(phrases), shingle_len * _BANDS)
    features -= features.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(features, axis=1)
    audible = rms >= max(1e-3, 0.03 * np.percentile(rms, 95))
    coverage = np.lib.stride_tricks.sliding_window_view(audible, shingle_len + 1)
    active = (coverage.mean(axis=1) >= 0.75) & (norms > 1e-6)
    features /= np.maximum(norms[:, None], 1e-6)
    features[~active] = 0.0
    return _Fingerprint(features, active, len(samples) / _RATE, shingle_len)


def _decode_episode(
    path: Path, track: int | None, filters: np.ndarray, min_duration: float,
) -> _Fingerprint | None:
    command = [str(config.FFMPEG), "-nostdin", "-hide_banner", "-loglevel", "error",
               "-threads", "1", "-i", str(path)]
    try:
        if track is not None:
            # Project track selectors are absolute stream indices, including video.
            command.extend(["-map", f"0:{int(track)}"])
        command.extend(["-vn", "-sn", "-dn", "-ac", "1", "-ar", str(_RATE),
                        "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1"])
        result = subprocess.run(
            command, capture_output=True, check=True, shell=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        samples = np.frombuffer(result.stdout, dtype="<f4")
        if not samples.size or not np.isfinite(samples).all():
            raise ValueError("音轨为空或包含非有限采样")
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        stderr = getattr(error, "stderr", None)
        reason = stderr.decode("utf-8", errors="replace").strip() if stderr else str(error)
        LOGGER.warning("跨文件重复曲目扫描跳过无法解码的音轨 %s：%s", path, reason)
        return None
    shingle_len = _SHINGLE_LEN
    if min_duration < 5.0:
        shingle_len = min(_SHINGLE_LEN, max(2, int(round(min_duration / _STEP / 2))))
    if samples.size < max(_WINDOW + shingle_len * _HOP, math.ceil(min_duration * _RATE)):
        return None
    return _fingerprint(samples, filters, shingle_len)


def _candidate_offsets(
    left: np.ndarray, right: np.ndarray, similarity: np.ndarray | None, min_hits: int,
) -> np.ndarray:
    """Count j - i votes in blocks so a dense chorus never needs two full index grids."""
    rows, columns = len(left), len(right)
    counts = np.zeros(rows + columns - 1, dtype=np.intp)
    for first in range(0, rows, 128):
        stop = min(rows, first + 128)
        if similarity is None:
            block = left[first:stop] @ right.T
        else:
            block = similarity[first:stop]
        r_idx, c_idx = np.nonzero(block >= 0.72)
        counts += np.bincount(c_idx - (r_idx + first) + (rows - 1), minlength=counts.size)
    # Keep the strongest alignment within ±2 frames. Break ties toward zero shift.
    padded = np.pad(counts, 2)
    nearby = np.lib.stride_tricks.sliding_window_view(padded, 5)
    candidates = np.flatnonzero((counts > 0) & (counts == nearby.max(axis=1))
                                & (nearby.sum(axis=1) >= min_hits))
    blocked = np.zeros(counts.size, dtype=bool)
    offsets = []
    order = np.lexsort((np.abs(candidates - (rows - 1)), -counts[candidates]))
    for index in candidates[order]:
        if not blocked[index]:
            offsets.append(index - (rows - 1))
            blocked[max(0, index - 2):index + 3] = True
    return np.asarray(offsets, dtype=np.intp)


def _aligned_scores(
    left: np.ndarray, right: np.ndarray, similarity: np.ndarray | None, delta: int,
) -> np.ndarray:
    """Take the best of three diagonals, recomputing only these dots for long files."""
    i, j = max(0, -delta), max(0, delta)
    length = min(len(left) - i, len(right) - j)
    best = np.full(length, -np.inf, dtype=np.float32)
    for shift in (0, -1, 1):
        first, stop = max(0, -j - shift), min(length, len(right) - j - shift)
        if stop <= first:
            continue
        rows = slice(i + first, i + stop)
        columns = slice(j + first + shift, j + stop + shift)
        if similarity is None:
            diagonal = np.einsum("ij,ij->i", left[rows], right[columns])
        else:
            diagonal = similarity[rows, columns].diagonal()
        np.maximum(best[first:stop], diagonal, out=best[first:stop])
    return best


def _coverage(count, shingle_len: int):
    """Audio covered by consecutive phrases, including the last full FFT window."""
    return (count - 1 + shingle_len) * _STEP + _WINDOW / _RATE


def _runs(
    mask: np.ndarray, gap: float, min_duration: float, shingle_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return half-open phrase runs whose source audio meets the duration floor."""
    hits = np.flatnonzero(mask)
    if not hits.size:
        return hits, hits
    breaks = np.flatnonzero(np.diff(hits) > 1 + int(gap / _STEP))
    starts = hits[np.concatenate(([0], breaks + 1))]
    stops = hits[np.concatenate((breaks, [len(hits) - 1]))] + 1
    keep = _coverage(stops - starts, shingle_len) >= min_duration
    return starts[keep], stops[keep]


def _match_pair(
    left: _Fingerprint, right: _Fingerprint, min_duration: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Union every matching alignment before casting one vote per other episode."""
    a = np.zeros_like(left.active)
    b = np.zeros_like(right.active)
    similarity = None
    if len(a) * len(b) <= _MAX_MATRIX_ELEMENTS:
        similarity = left.features @ right.features.T
    shingle_len = left.shingle_len
    min_phrases = 1 + math.ceil((min_duration - _coverage(1, shingle_len)) / _STEP)
    offsets = _candidate_offsets(left.features, right.features, similarity, max(1, int(min_phrases * 0.60)))
    smoothing = np.full(5, 0.2, np.float32)
    for delta in offsets:
        i, j = max(0, -delta), max(0, delta)
        length = min(len(a) - i, len(b) - j)
        if _coverage(length, shingle_len) < min_duration:
            continue
        if a[i:i + length].all() and b[j:j + length].all():
            continue
        diagonal = _aligned_scores(left.features, right.features, similarity, delta)
        # Replicate endpoints to avoid losing a short theme flush with the file boundary.
        smooth = np.convolve(np.pad(diagonal, 2, mode="edge"), smoothing, "valid")
        starts, stops = _runs(smooth >= 0.68, 3.0, min_duration, shingle_len)
        for start, stop in zip(starts, stops):
            if diagonal[start:stop].mean() < 0.72:
                continue
            left_slice = slice(i + start, i + stop)
            right_slice = slice(j + start, j + stop)
            active = left.active[left_slice] & right.active[right_slice]
            if active.mean() < 0.75:
                continue
            a[left_slice] |= active
            b[right_slice] |= active
    return a, b


def _episode_pairs(count: int) -> list[tuple[int, int]]:
    if count <= 20:
        return list(combinations(range(count), 2))
    # Sample six evenly spaced distances in each direction on a ring. Unlike a
    # fixed reference subset this also bounds the workload of the sampled files.
    distances = np.linspace(1, (count - 1) // 2, 6, dtype=int)
    return [(i, (i + int(distance)) % count) for i in range(count) for distance in distances]


def detect_repeated_theme_spans(
    target_paths: Sequence[Path],
    *,
    audio_tracks: dict[Path, int] | None = None,
    min_episodes: int = 3,
    min_duration: float = 35.0,
    progress: Callable[[float, str], None] | None = None,
) -> dict[Path, list[TimeSpan]]:
    """Return only timeline ranges supported by distinct other episodes."""
    results: dict[Path, list[TimeSpan]] = {path: [] for path in target_paths}
    if len(results) < min_episodes:
        return results
    if min_episodes < 2 or not math.isfinite(min_duration) or min_duration <= 0:
        raise ValueError("重复曲检测至少需要两集且最短时长必须为正")

    filters = _mel_filters()
    tracks = audio_tracks or {}
    episodes: list[tuple[Path, _Fingerprint]] = []

    def decode(path: Path) -> _Fingerprint | None:
        return _decode_episode(path, tracks.get(path), filters, min_duration)

    with ThreadPoolExecutor(max_workers=min(3, len(results))) as pool:
        for index, (path, fingerprint) in enumerate(zip(results, pool.map(decode, results)), 1):
            if fingerprint is not None and fingerprint.active.any():
                episodes.append((path, fingerprint))
            if progress:
                progress(0.5 * index / len(results), f"提取跨文件重复曲目指纹 {index}/{len(results)}")

    if len(episodes) >= min_episodes:
        votes = [np.zeros(len(fp.active), dtype=np.int32) for _, fp in episodes]
        pairs = _episode_pairs(len(episodes))
        for index, (i, j) in enumerate(pairs, 1):
            a, b = _match_pair(episodes[i][1], episodes[j][1], min_duration)
            votes[i] += a
            votes[j] += b
            if progress:
                progress(0.5 + 0.5 * index / len(pairs), f"比对跨文件重复曲目 {index}/{len(pairs)}")
        for (path, fp), counts in zip(episodes, votes):
            starts, stops = _runs(counts >= min_episodes - 1, 2.5, min_duration, fp.shingle_len)
            results[path] = [
                TimeSpan(float(start * _STEP), min(fp.duration, float(_coverage(stop, fp.shingle_len))))
                for start, stop in zip(starts, stops)
            ]
    if progress:
        progress(1.0, f"跨文件重复曲目扫描完成，命中 {sum(map(len, results.values()))} 段")
    return results
