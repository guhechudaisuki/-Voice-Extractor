"""Schedule unchanged exact-window work by engine, entirely within a task."""
from .embedding_cache import MEMORY_CACHE_MAX_ENTRIES, cache_key, canonical_interval, sample_bounds
from .feature_pyramid import MIN_MICRO_SECONDS, pyramid_spans


def window_quality(miner, start, end):
    """Share measured acoustics only. Duration and cast belong to the current window."""
    key = (start, end)
    if key in miner.quality_cache:
        return miner.quality_cache[key]
    from .quality_fusion import measure_quality

    analyzer = miner.analyzer
    raw = getattr(analyzer, "raw_waveform", None)
    noise_floor = getattr(miner, "noise_floor", None)
    competitors = len(miner.competitors)
    shared = getattr(analyzer, "_shared_caches", None)
    source_hash = getattr(analyzer, "source_hash", None)
    raw_hash = getattr(analyzer, "raw_hash", None) if raw is not None else None
    if shared is None or not source_hash or (raw is not None and not raw_hash):
        quality = measure_quality(analyzer.waveform, start, end, raw, competitors, noise_floor=noise_floor)
    else:
        cache = shared.setdefault("quality_physical", {})
        physical_key = (source_hash, raw_hash, sample_bounds(start, end), noise_floor)
        if physical_key not in cache:
            values = measure_quality(analyzer.waveform, start, end, raw, noise_floor=noise_floor)
            cache[physical_key] = {name: values[name] for name in
                                   ("snr_db", "voiced_fraction", "high_band_loss") if name in values}
        quality = {"duration": end - start, **cache[physical_key], "competitors": competitors}
    miner.quality_cache[key] = quality
    return quality


def _needs_scan(miner, turn):
    return miner._eligible(turn) and not (miner.previous and miner.previous[0].membership[turn.index])


def _pyramid_windows(turn):
    for _, level in pyramid_spans(turn.start, turn.end):
        yield from level


def _memory_limit(cache):
    if cache is None or getattr(cache, "persist", False):
        return None
    return getattr(cache, "max_memory_entries", MEMORY_CACHE_MAX_ENTRIES)


def turn_prefetch_batches(miner):
    """Keep each scan's unique sample-aligned windows within the in-memory cache."""
    limit = _memory_limit(getattr(miner.analyzer, "cache", None))
    if limit is None:
        yield miner.turns
        return

    budget = max(1, int(limit * .75))
    batch, windows = [], set()
    for turn in miner.turns:
        if _needs_scan(miner, turn):
            spans = {canonical_interval(turn.start, turn.end), *_pyramid_windows(turn)}
            if batch and len(windows) + len(spans - windows) > budget:
                yield batch
                batch, windows = [], set()
            windows.update(spans)
        batch.append(turn)
        if len(windows) > budget:  # One oversized turn still needs its own scan.
            yield batch
            batch, windows = [], set()
    if batch:
        yield batch


def prefetch_temporal_windows(miner, turns=None):
    analyzer = miner.analyzer
    # Lightweight test/replay analyzers can retain their scalar implementation.
    if not hasattr(analyzer, '_prefetch_vectors') or not getattr(analyzer, 'encoders', None):
        return

    def tertiary_needed(start, end):
        if end - start < MIN_MICRO_SECONDS - 1e-9:
            return False
        if not miner.competitors or (start, end) in whole:
            return True
        profile = miner.profile
        pair = analyzer.embed(start, end)
        result = analyzer.scores(*pair, profile)
        scores, _ = result
        anime = analyzer.anime_scores(start, end)
        if getattr(analyzer, "profile", None) is profile:
            key = (start, end)
            window_scores = getattr(miner, "window_scores", None)
            # A coincident turn may have its own evidence (including a prior pass).
            if window_scores is not None and key not in getattr(miner, "turn_vectors", {}):
                embeddings = getattr(miner, "embeddings", None)
                if embeddings is None or embeddings.setdefault(key, pair) is pair:
                    window_scores.setdefault((start, end, id(profile)), result)
            anime_cache = getattr(miner, "anime", None)
            if anime_cache is not None:
                anime_cache.setdefault(key, anime)
        return (scores[0] >= profile.primary_reference_floor - .06
                or scores[1] >= profile.secondary_reference_floor - .06
                or (anime is not None and (anime[0] >= profile.anime_char_reference_floor
                                          or anime[1] >= profile.anime_va_reference_floor)))

    if turns is None:
        turns = miner.turns
    eligible_turns = [turn for turn in turns if _needs_scan(miner, turn)]
    if not eligible_turns:
        return
    whole = {canonical_interval(turn.start, turn.end) for turn in eligible_turns}

    def _raw_spans_for(intervals):
        raw_list = []
        # Do not load raw audio here: its availability is part of the existing
        # quality measurement contract. Reuse only the already aligned RAM track.
        if getattr(analyzer, "waveform", None) is not None and getattr(analyzer, "raw_waveform", None) is not None:
            for start, end in dict.fromkeys(intervals):
                if window_quality(miner, start, end).get('high_band_loss', 0.) > .15:
                    raw_list.append((start, end))
        return raw_list

    spans = []
    for turn in eligible_turns:
        spans.append((turn.start, turn.end))
        spans.extend(_pyramid_windows(turn))
    analyzer.prefetch(spans, raw_spans=_raw_spans_for(spans), tertiary_filter=tertiary_needed)
    prefetched = getattr(miner, "_prefetched_turn_indexes", None)
    if prefetched is None:
        return
    cache = getattr(analyzer, "cache", None)
    limit = _memory_limit(cache)
    if (limit is not None and hasattr(cache, "memory") and len(cache.memory) >= limit
            and hasattr(analyzer, "source_hash") and hasattr(analyzer, "model_hash")):
        # Whole turns already have vectors. Only missing pyramid windows need a batch retry.
        for turn in eligible_turns:
            if all(cache_key(analyzer.source_hash, a, b, analyzer.model_hash) in cache.memory
                   for a, b in _pyramid_windows(turn)):
                prefetched.add(turn.index)
            else:
                prefetched.discard(turn.index)
    else:
        prefetched.update(turn.index for turn in eligible_turns)
