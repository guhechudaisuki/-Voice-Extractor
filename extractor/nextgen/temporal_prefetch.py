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
                        analyzer.waveform, start, end, analyzer.raw_waveform, len(miner.competitors))
                if miner.quality_cache[key].get('high_band_loss', 0.) > .15:
                    raw_list.append(key)
        return raw_list

    # Simple test fixtures without competitors/profile keep single-pass behavior.
    profile = getattr(miner, 'profile', None)
    if not getattr(miner, 'competitors', None) or profile is None:
        spans = []
        for turn in eligible_turns:
            spans.append((turn.start, turn.end))
            spans.extend(span for _, level in pyramid_spans(turn.start, turn.end) for span in level)
        if not spans:
            return
        analyzer.prefetch(spans, raw_spans=_raw_spans_for(spans), tertiary_filter=tertiary_needed)
        return

    # Two-stage hierarchical prefetch: Stage 1 computes whole + meso (1.8s),
    # then Stage 2 prunes 0.5s micro-pyramid work on clearly non-target turns.
    stage1_spans = []
    turn_levels = {}
    for turn in eligible_turns:
        levels = dict(pyramid_spans(turn.start, turn.end))
        turn_levels[turn.index] = levels
        stage1_spans.append((turn.start, turn.end))
        stage1_spans.extend(levels.get('meso', ()))
    analyzer.prefetch(stage1_spans, raw_spans=_raw_spans_for(stage1_spans), tertiary_filter=tertiary_needed)

    change_points = getattr(analyzer, 'confirmed_change_points', ()) or ()
    membership = getattr(getattr(miner, 'candidates', None), 'membership', ())
    borderline = getattr(miner, 'borderline', ())
    raw_rescued = getattr(miner, 'raw_rescued', ()) or ()
    p_cut = profile.primary_reference_floor - 0.14
    s_cut = profile.secondary_reference_floor - 0.14
    ac_cut = (profile.anime_char_reference_floor - 0.10) if profile.anime_char_centroid is not None else None
    av_cut = (profile.anime_va_reference_floor - 0.10) if profile.anime_va_centroid is not None else None

    stage2_spans = []
    for turn in eligible_turns:
        keep_micro = (
            (turn.index < len(membership) and bool(membership[turn.index]))
            or (turn.index < len(borderline) and bool(borderline[turn.index]))
            or turn.index in raw_rescued
            or (turn.end - turn.start) <= 1.85
            or any(turn.start < cp < turn.end for cp in change_points)
        )
        if not keep_micro:
            probe_spans = [(turn.start, turn.end), *turn_levels[turn.index].get('meso', ())]
            for sa, sb in probe_spans:
                sc, _ = analyzer.scores(*analyzer.embed(sa, sb), profile)
                if sc[0] >= p_cut or sc[1] >= s_cut:
                    keep_micro = True
                    break
                if ac_cut is not None and av_cut is not None:
                    an = analyzer.anime_scores(sa, sb)
                    if an is not None and (an[0] >= ac_cut or an[1] >= av_cut):
                        keep_micro = True
                        break
        if keep_micro:
            stage2_spans.extend(turn_levels[turn.index].get('micro', ()))
    if stage2_spans:
        analyzer.prefetch(stage2_spans, raw_spans=_raw_spans_for(stage2_spans), tertiary_filter=tertiary_needed)
