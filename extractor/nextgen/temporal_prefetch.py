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


def _can_prefetch(analyzer):
    return (hasattr(analyzer, '_prefetch_vectors') and getattr(analyzer, 'encoders', None)
            and callable(getattr(analyzer, 'prefetch', None)))


def _has_raw_audio(analyzer):
    return (getattr(analyzer, "waveform", None) is not None
            and getattr(analyzer, "raw_waveform", None) is not None)


def _memory_caches(analyzer):
    """Use the same source and model namespaces as ClusterAnalyzer.prefetch."""
    source = getattr(analyzer, "source_hash", None)
    model = getattr(analyzer, "model_hash", None)
    caches = {"dual": (getattr(analyzer, "cache", None), source, model)}
    if getattr(analyzer, "anime_encoders", None):
        caches["anime"] = (getattr(analyzer, "anime_cache", None), source, getattr(analyzer, "anime_hash", None))
    if _has_raw_audio(analyzer):
        caches["raw"] = (getattr(analyzer, "raw_cache", None), getattr(analyzer, "raw_hash", None), model)
    if getattr(analyzer, "tertiary", None) is not None:
        caches["tertiary"] = (getattr(analyzer, "tertiary_cache", None), source,
                              getattr(analyzer, "tertiary_hash", None))
    return {name: (cache, src, digest) for name, (cache, src, digest) in caches.items()
            if hasattr(cache, "memory") and src is not None and digest is not None}


def _resident(caches, name, interval):
    if name not in caches:
        return True
    cache, source, model = caches[name]
    return cache_key(source, *interval, model) in cache.memory


def _limit(cache):
    return getattr(cache, "max_memory_entries", MEMORY_CACHE_MAX_ENTRIES)


def _window_batches(turns, caches, windows_for):
    """Keep each turn intact and leave space for unrelated cache entries."""
    if not caches:
        yield turns
        return

    limit = min(_limit(cache) for cache, _, _ in caches.values())
    budget = max(1, int(limit * .75))
    batch, windows = [], set()
    for turn in turns:
        spans = set(windows_for(turn))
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


def turn_prefetch_batches(miner):
    def windows(turn):
        if _needs_scan(miner, turn):
            yield canonical_interval(turn.start, turn.end)
            yield from _pyramid_windows(turn)

    return _window_batches(miner.turns, _memory_caches(miner.analyzer), windows)


def has_target_support(profile, scores, anime):
    char_score, va_score = anime if anime is not None else (None, None)
    return (scores[0] >= profile.primary_reference_floor - .06
            or scores[1] >= profile.secondary_reference_floor - .06
            or (char_score is not None and char_score >= profile.anime_char_reference_floor)
            or (va_score is not None and va_score >= profile.anime_va_reference_floor))


def _raw_spans_for(miner, spans):
    # Only use an aligned track already in RAM. Loading it here would change quality measurements.
    if not _has_raw_audio(miner.analyzer):
        return []
    return [(a, b) for a, b in dict.fromkeys(spans)
            if window_quality(miner, a, b).get('high_band_loss', 0.) > .15]


def _probe_target_support(miner, start, end):
    analyzer = miner.analyzer
    profile = miner.profile
    pair = analyzer.embed(start, end)
    result = analyzer.scores(*pair, profile)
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
    return has_target_support(profile, result[0], anime)


def prefetch_temporal_windows(miner, turns=None):
    analyzer = miner.analyzer
    # Lightweight test/replay analyzers can retain their scalar implementation.
    if not _can_prefetch(analyzer):
        return

    if turns is None:
        turns = miner.turns
    eligible_turns = [turn for turn in turns if _needs_scan(miner, turn)]
    if not eligible_turns:
        return
    whole = {canonical_interval(turn.start, turn.end) for turn in eligible_turns}
    tertiary = set()

    def tertiary_needed(start, end):
        if end - start < MIN_MICRO_SECONDS - 1e-9:
            return False
        if miner.competitors and (start, end) not in whole and not _probe_target_support(miner, start, end):
            return False
        tertiary.add((start, end))
        return True

    spans = []
    for turn in eligible_turns:
        spans.append((turn.start, turn.end))
        spans.extend(_pyramid_windows(turn))
    raw_spans = _raw_spans_for(miner, spans)
    analyzer.prefetch(spans, raw_spans=raw_spans, tertiary_filter=tertiary_needed)
    prefetched = getattr(miner, "_prefetched_turn_indexes", None)
    if prefetched is None:
        return
    full = {name: entry for name, entry in _memory_caches(analyzer).items()
            if len(entry[0].memory) >= _limit(entry[0])}
    if not full:
        prefetched.update(turn.index for turn in eligible_turns)
        return

    raw = set(raw_spans)
    for turn in eligible_turns:
        if all(_resident(full, "dual", span) and _resident(full, "anime", span)
               and (span not in raw or _resident(full, "raw", span))
               and (span not in tertiary or _resident(full, "tertiary", span))
               for span in _pyramid_windows(turn)):
            prefetched.add(turn.index)
        else:
            prefetched.discard(turn.index)


def prefetch_missing_turn(miner, turn, levels):
    if turn.index in getattr(miner, "_prefetched_turn_indexes", ()):
        return
    analyzer = miner.analyzer
    prefetch = getattr(analyzer, "prefetch", None)
    if not callable(prefetch):
        return
    if _can_prefetch(analyzer) and _memory_caches(analyzer).keys() - {"dual"}:
        # Auxiliary encoders can also have lost the whole turn.
        prefetch_temporal_windows(miner, (turn,))
    else:
        prefetch([span for _, spans in levels for span in spans])


def _scene_needs_tertiary(miner, row, interval):
    start, end = row["span"]
    if end - start < MIN_MICRO_SECONDS - 1e-9:
        return False
    turn = miner._turn_by_canonical.get(interval)
    if turn is not None:
        return turn.tertiary is None
    if not miner.competitors:
        return True
    # A successful bootstrap expansion may have replaced the row's scores.
    result = miner.window_scores.get((start, end, id(miner.profile)))
    scores = result[0] if result is not None else (row["primary"], row["secondary"])
    anime = miner.anime.get((start, end), (row.get("anime_char_score"), row.get("anime_va_score")))
    return has_target_support(miner.profile, scores, anime)


def _has_dry_vectors(miner, interval):
    return interval in miner.turn_vectors or interval in miner.embeddings


def _scene_cached(miner, caches, row):
    start, end = row["span"]
    interval = canonical_interval(start, end)
    if not _has_dry_vectors(miner, interval) and not _resident(caches, "dual", interval):
        return False
    if "anime" in caches:
        key = (start, end)
        has_anime = (miner.anime[key] is not None if key in miner.anime else
                     row.get("anime_char_score") is not None or row.get("anime_va_score") is not None)
        if has_anime and not _resident(caches, "anime", interval):
            return False
    if "raw" in caches:
        quality = miner.quality_cache.get((start, end))
        if quality is None:
            quality = row.get("identity_evidence", {}).get("physical_quality", {})
        if quality.get("high_band_loss", 0.) > .15 and not _resident(caches, "raw", interval):
            return False
    return ("tertiary" not in caches or not _scene_needs_tertiary(miner, row, interval)
            or _resident(caches, "tertiary", interval))


def scene_prefetch_batches(miner, turns):
    """Probe without touching LRU order. Refill each batch just before its scene pass."""
    if not turns:
        return
    analyzer = miner.analyzer
    caches = _memory_caches(analyzer) if _can_prefetch(analyzer) else {}
    if not caches or all(_scene_cached(miner, caches, row)
                         for turn in turns for row in miner.local[str(turn.index)]):
        yield turns
        return

    def windows(turn):
        return (canonical_interval(*row["span"]) for row in miner.local[str(turn.index)])

    has_tertiary = getattr(analyzer, "tertiary", None) is not None
    for batch in _window_batches(turns, caches, windows):
        rows = (row for turn in batch for row in miner.local[str(turn.index)])
        spans = []
        tertiary = set()
        needs_dry = False
        for row in rows:
            span = tuple(row["span"])
            spans.append(span)
            interval = canonical_interval(*span)
            needs_dry = needs_dry or not _has_dry_vectors(miner, interval)
            if has_tertiary and _scene_needs_tertiary(miner, row, interval):
                tertiary.add(interval)
        analyzer.prefetch(spans, raw_spans=_raw_spans_for(miner, spans), dry_dual=needs_dry,
                          tertiary_filter=lambda a, b, needed=tertiary: (a, b) in needed)
        yield batch
