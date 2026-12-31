"""Schedule unchanged exact-window work by engine, entirely within a task."""
from .embedding_cache import canonical_interval
from .feature_pyramid import MIN_MICRO_SECONDS, pyramid_spans


def prefetch_temporal_windows(miner):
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
        scores, _ = analyzer.scores(*analyzer.embed(start, end), profile)
        anime = analyzer.anime_scores(start, end)
        return (scores[0] >= profile.primary_reference_floor - .06
                or scores[1] >= profile.secondary_reference_floor - .06
                or (anime is not None and (anime[0] >= profile.anime_char_reference_floor
                                          or anime[1] >= profile.anime_va_reference_floor)))

    eligible_turns = [
        turn for turn in miner.turns
        if miner._eligible(turn) and not (miner.previous and miner.previous[0].membership[turn.index])
    ]
    if not eligible_turns:
        return
    whole = {canonical_interval(turn.start, turn.end) for turn in eligible_turns}

    def _raw_spans_for(intervals):
        raw_list = []
        # Do not load raw audio here: its availability is part of the existing
        # quality measurement contract. Reuse only the already aligned RAM track.
        if analyzer.waveform is not None and analyzer.raw_waveform is not None:
            from .quality_fusion import measure_quality
            for start, end in dict.fromkeys(intervals):
                key = (start, end)
                if key not in miner.quality_cache:
                    miner.quality_cache[key] = measure_quality(
                        analyzer.waveform, start, end, analyzer.raw_waveform, len(miner.competitors),
                        noise_floor=getattr(miner, 'noise_floor', None))
                if miner.quality_cache[key].get('high_band_loss', 0.) > .15:
                    raw_list.append(key)
        return raw_list

    spans = []
    for turn in eligible_turns:
        spans.append((turn.start, turn.end))
        spans.extend(span for _, level in pyramid_spans(turn.start, turn.end) for span in level)
    analyzer.prefetch(spans, raw_spans=_raw_spans_for(spans), tertiary_filter=tertiary_needed)
