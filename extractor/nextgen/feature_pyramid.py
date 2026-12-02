"""Sample-aligned window pyramid, sharing the normal content-addressed cache.

Windows are observations, not independent votes. The trajectory normalizes each
scale separately; a wide window must not mask a local speaker change.
"""
import math

from .embedding_cache import canonical_interval

MICRO_SECONDS = .5
MICRO_HOP = .1
MIN_MICRO_SECONDS = .35


def _grid_starts(start: float, end: float, width: float, hop: float) -> list[float]:
    """Generate window start times on a shared 100 ms / 10 ms phase-0 sample grid."""
    if end - start <= width:
        return [start]
    hop_ds = max(1, round(hop * 10.0))
    g0_ds = math.ceil(start * 10.0 - 1e-9)
    g1_ds = math.floor((end - width) * 10.0 + 1e-9)
    starts: list[float] = []
    if g0_ds - start * 10.0 >= 0.2:
        e0 = math.ceil(start * 100.0 - 1e-9) / 100.0
        if e0 + width <= end + 1e-9:
            starts.append(e0)
    if g0_ds <= g1_ds:
        for ds in range(g0_ds, g1_ds + 1, hop_ds):
            starts.append(ds / 10.0)
    tail_target = end - width
    last_start = starts[-1] if starts else start - 1.0
    if tail_target - last_start >= 0.02:
        e1 = math.floor(tail_target * 100.0 + 1e-9) / 100.0
        if e1 >= start - 1e-9 and (not starts or e1 - starts[-1] >= 1e-4):
            starts.append(e1)
    if not starts:
        starts.append(round(start * 100.0) / 100.0)
    return starts


def pyramid_spans(start, end):
    start, end = canonical_interval(start, end)
    seen = set()
    levels = []
    for name, width, hop in (("micro", MICRO_SECONDS, MICRO_HOP), ("meso", 1.8, .9)):
        spans = []
        if end - start <= width:
            raw_spans = [(start, end)]
        else:
            raw_spans = [(a, min(end, a + width)) for a in _grid_starts(start, end, width, hop)]
        for a, b in raw_spans:
            span = canonical_interval(a, b)
            if span not in seen and span[1] - span[0] >= MIN_MICRO_SECONDS - 1e-9:
                spans.append(span)
                seen.add(span)
        levels.append((name, spans))
    return levels
