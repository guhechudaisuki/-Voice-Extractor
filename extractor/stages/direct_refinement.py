"""Self-calibrated boundary purification, shard filtering, and complete-sentence restoration."""
from __future__ import annotations

import math

from ..sentence_policy import has_strong_meso_consensus
from ..types import CandidateSentence


def cropped_parent_bounds(
    start: float, end: float, source_turns: list[tuple[float, float]],
) -> tuple[float | None, float | None]:
    """Return the tightest containing bound per cut, or None for a natural/unknown edge."""
    left = [sa for sa, sb in source_turns if sa <= start + 0.02 and sb > start]
    right = [sb for sa, sb in source_turns if sb >= end - 0.02 and sa < end]
    low = high = None
    if not any(abs(start - sa) <= 0.02 for sa in left):
        low = max((sa for sa in left if sa < start - 0.02), default=None)
    if not any(abs(end - sb) <= 0.02 for sb in right):
        high = min((sb for sb in right if sb > end + 0.02), default=None)
    return low, high


def _span_pair(span) -> tuple[float, float] | None:
    if not isinstance(span, (list, tuple)) or len(span) != 2:
        return None
    try:
        a, b = float(span[0]), float(span[1])
    except (TypeError, ValueError, OverflowError):
        return None
    return (a, b) if math.isfinite(a) and math.isfinite(b) and a < b else None


def _inter_utterance_pause_spans(
    wave_np, start: float, end: float, sr: int = 16000, min_edge_seconds: float = 0.52,
) -> list[tuple[float, float, float]]:
    """Return each sustained pause's cut and the full extent of its quiet frames."""
    import numpy as np

    s0, s1 = max(0, round(start * sr)), min(len(wave_np), round(end * sr))
    seg = wave_np[s0:s1]
    if len(seg) < int(1.1 * sr):
        return []
    frame, hop = int(0.04 * sr), int(0.02 * sr)
    frames = np.lib.stride_tricks.sliding_window_view(seg, frame)[::hop]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    p10 = float(np.percentile(rms, 10))
    p85 = float(np.percentile(rms, 85))
    quiet_thresh = max(0.0035, min(max(0.010, p10 * 1.45), p85 * 0.12))
    quiet = rms <= quiet_thresh
    pauses: list[tuple[float, float, float]] = []
    idx = 0
    while idx < len(quiet):
        if quiet[idx]:
            end_idx = idx
            while end_idx < len(quiet) and quiet[end_idx]:
                end_idx += 1
            if end_idx - idx >= 10:
                # Center the longest minimum plateau so a silent pause is shared by both utterances.
                seg_rms = rms[idx:end_idx]
                min_val = float(seg_rms.min())
                minima = np.flatnonzero(seg_rms <= min_val + max(1e-10, min_val * 0.01))
                groups = np.split(minima, np.flatnonzero(np.diff(minima) > 1) + 1)
                group = max(groups, key=len)
                valley_idx = idx + int(group[len(group) // 2])
                cut_time = start + (valley_idx * hop + frame // 2) / sr
                if start + min_edge_seconds <= cut_time <= end - min_edge_seconds:
                    quiet_start = start + (idx * hop) / sr
                    quiet_end = start + ((end_idx - 1) * hop + frame) / sr
                    pauses.append((round(cut_time, 4), quiet_start, quiet_end))
            idx = end_idx
        else:
            idx += 1
    return pauses


def _inter_utterance_pauses(
    wave_np, start: float, end: float, sr: int = 16000, min_edge_seconds: float = 0.52,
) -> list[float]:
    """Locate genuine inter-utterance pauses, ignoring brief plosive dips."""
    return [cut for cut, _, _ in _inter_utterance_pause_spans(wave_np, start, end, sr, min_edge_seconds)]


def _boundary_valley_rms(wave_np, center: float, sr: int = 16000, half: float = 0.10, win: float = 0.06) -> float:
    """Return minimum short-window RMS around a candidate cut boundary."""
    import numpy as np

    vals: list[float] = []
    half_win = win * 0.5
    t = center - half
    while t <= center + half + 1e-6:
        s0 = max(0, round((t - half_win) * sr))
        s1 = min(len(wave_np), round((t + half_win) * sr))
        if s1 > s0:
            seg = wave_np[s0:s1]
            vals.append(float(np.sqrt(np.mean(seg * seg) + 1e-12)))
        t += 0.02
    return min(vals) if vals else 0.0


def _trim_outer_silence(
    wave_np,
    start: float,
    end: float,
    keep_start: float,
    keep_end: float,
    audio_duration: float,
    sr: int = 16000,
) -> tuple[float, float]:
    """Trim outer dead air on an expanded envelope without encroaching on [keep_start, keep_end]."""
    import numpy as np

    start = max(0.0, min(start, keep_start))
    end = min(audio_duration, max(end, keep_end))
    s0, s1 = max(0, round(start * sr)), min(len(wave_np), round(end * sr))
    seg = wave_np[s0:s1]
    frame, hop = int(0.03 * sr), int(0.01 * sr)
    if len(seg) < frame:
        return round(start, 4), round(end, 4)
    frames = np.lib.stride_tricks.sliding_window_view(seg, frame)[::hop]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    noise_floor = max(0.0035, min(0.012, float(np.percentile(rms, 8)) * 1.6))
    voiced = np.flatnonzero(rms >= noise_floor)
    if len(voiced) == 0:
        return round(keep_start, 4), round(keep_end, 4)
    v_start = max(start, start + (int(voiced[0]) * hop) / sr - 0.04)
    v_end = min(audio_duration, end, start + (int(voiced[-1]) * hop + frame) / sr + 0.05)
    return round(min(keep_start, v_start), 4), round(max(keep_end, v_end), 4)


def _touching_conflict(left, right, wave, measure, prefetch, p_floor, s_floor):
    """Use disjoint probes so one weak syllable cannot count as two failed windows."""
    import numpy as np

    width = 9600  # 600 ms at 16 kHz, up to 1.2 s on either side of the seam.
    probes = []
    for turn, at_end in ((left, True), (right, False)):
        start, end = max(0, round(turn.start * 16000)), min(len(wave), round(turn.end * 16000))
        count = min(2, (end - start) // width)
        first = end - count * width if at_end else start
        for i in range(count):
            a = first + i * width
            probes.append((a / 16000, (a + width) / 16000))
    prefetch(probes)
    failures = []
    for a, b in probes:
        metrics = measure(a, b)
        if not metrics["voiced"]:
            failures.clear()
            continue
        # A single transient in an otherwise quiet pause is insufficient voice evidence.
        samples = wave[round(a * 16000):round(b * 16000)]
        power = np.mean(np.square(samples.reshape(-1, 320)), axis=1)
        if np.count_nonzero(power >= 0.004 ** 2) < 10:
            failures.clear()
            continue
        row = {"span": [a, b], "primary": round(metrics["p"], 5), "secondary": round(metrics["s"], 5)}
        if metrics["excl"]:
            return "excluded_role", [row]
        if (metrics.get("dual", True) and not metrics.get("accepted")
                and metrics["p"] < p_floor - 0.12 and metrics["s"] < s_floor - 0.12):
            failures.append(row)
            if len(failures) >= 2:
                return "sustained_dual_mismatch", failures
        else:
            failures.clear()
    return None


def refine_direct_selections(
    candidates: list[CandidateSentence],
    *,
    waveform,
    verifier,
    profile,
    exclusions,
    references=(),
    negative_references=(),
    guide=None,
    blocked_spans=(),
    reports=(),
    confirmed_change_points=(),
    rejected: list[CandidateSentence] | None = None,
    speaker_threshold: float = 0.68,
    min_output_seconds: float = 0.35,
    max_sentence_seconds: float = 15.0,
    silence_split_seconds: float = 0.85,
    precomputed_anime: dict | None = None,
) -> tuple[list[CandidateSentence], list[dict]]:
    """Self-calibrated boundary purification, shard filtering, and complete-sentence restoration."""
    from copy import deepcopy
    import numpy as np
    import torch
    from ..acoustic_qc import find_outward_speech_valley, snap_crop_boundaries_to_valley
    from ..audio import load_mono
    from ..extraction_guards import subtitle_atomic_spans
    from ..nextgen.pyramid_batching import anime_batch
    from ..types import TimeSpan

    if not candidates or waveform is None or len(waveform) == 0:
        return candidates, []

    audio_duration = len(waveform) / 16000.0
    wave_np = waveform.detach().float().cpu().numpy()
    sec_profile = verifier._ensure_secondary(profile)
    anime_pair = (verifier.anime_pair() if hasattr(verifier, "anime_pair")
                  and not (precomputed_anime or {}).get("disabled") else None)

    p_floor = float(getattr(getattr(profile, "primary", None), "reference_floor", 0.52) or 0.52)
    if sec_profile is not None and getattr(sec_profile, "reference_scores", None):
        s_floor = float(np.clip(np.quantile(sec_profile.reference_scores, 0.10) - 0.26, 0.48, 0.64))
    else:
        s_floor = float(getattr(getattr(profile, "secondary", None), "reference_floor", 0.48) or 0.48)
    ac_floor: float | None = None
    av_floor: float | None = None
    reports = tuple(rep for rep in reports if rep and rep.get("mode", "enforce") == "enforce")
    for rep in reports:
        floors = (rep or {}).get("diagnostics", {}).get("profile_floors") or {}
        if "primary" in floors and "secondary" in floors:
            p_floor = float(floors["primary"])
            s_floor = float(floors["secondary"])
            if floors.get("anime_char") is not None:
                ac_floor = float(floors["anime_char"])
            if floors.get("anime_va") is not None:
                av_floor = float(floors["anime_va"])
            break

    raw_refs = [p for p in (references or ()) if p]
    ref_idxs = getattr(getattr(profile, "primary", None), "reference_indexes", None) or ()
    kept_refs = [raw_refs[i] for i in ref_idxs if 0 <= i < len(raw_refs)] or raw_refs
    single_ref_mode = (len(kept_refs) == 1) or (
        not kept_refs and len(getattr(getattr(profile, "primary", None), "reference_scores", ()) or ()) == 1
    )
    if single_ref_mode:
        # With 1 reference, self-cosine is identically 1.0; avoid ceiling-capped floors.
        p_floor = min(p_floor, 0.58)
        s_floor = min(s_floor, 0.52)
        if ac_floor is not None:
            ac_floor = min(ac_floor, 0.38)
        if av_floor is not None:
            av_floor = min(av_floor, 0.30)
    elif len(kept_refs) == 2:
        p_floor = min(p_floor, 0.62)
        s_floor = min(s_floor, 0.56)

    char_cent = va_cent = None
    neg_char_cents: list[np.ndarray] = []
    neg_va_cents: list[np.ndarray] = []
    if precomputed_anime and precomputed_anime.get("char_cent") is not None and precomputed_anime.get("va_cent") is not None:
        char_cent = precomputed_anime["char_cent"]
        va_cent = precomputed_anime["va_cent"]
        neg_char_cents = list(precomputed_anime.get("neg_char_cents") or ())
        neg_va_cents = list(precomputed_anime.get("neg_va_cents") or ())
        if ac_floor is None and precomputed_anime.get("ac_floor") is not None:
            ac_floor = float(precomputed_anime["ac_floor"])
        if av_floor is None and precomputed_anime.get("av_floor") is not None:
            av_floor = float(precomputed_anime["av_floor"])
    elif anime_pair and kept_refs:
        ref_waves = [load_mono(p, 16000) for p in kept_refs]
        ref_ap = anime_batch(anime_pair, ref_waves) if ref_waves else []
        valid_ref = [x for x in ref_ap if x is not None]
        anime_reliable = True
        if len(valid_ref) >= 2:
            c_mat = np.stack([x[0] / max(float(np.linalg.norm(x[0])), 1e-12) for x in valid_ref])
            v_mat = np.stack([x[1] / max(float(np.linalg.norm(x[1])), 1e-12) for x in valid_ref])
            tri = np.triu_indices(len(valid_ref), k=1)
            if float(np.median(c_mat[tri[0]] * c_mat[tri[1]] @ np.ones(c_mat.shape[1]))) < 0.20 and float(
                np.median(v_mat[tri[0]] * v_mat[tri[1]] @ np.ones(v_mat.shape[1]))
            ) < 0.18:
                anime_reliable = False
        if valid_ref and anime_reliable:
            cc = np.mean([x[0] for x in valid_ref], axis=0)
            vc = np.mean([x[1] for x in valid_ref], axis=0)
            char_cent = cc / max(float(np.linalg.norm(cc)), 1e-12)
            va_cent = vc / max(float(np.linalg.norm(vc)), 1e-12)
            if ac_floor is None:
                c_scores = [float(x[0] @ char_cent) for x in valid_ref]
                ac_floor = float(np.clip(np.quantile(c_scores, 0.10) - 0.30, 0.35, 0.55))
                if len(valid_ref) < 2:
                    ac_floor = min(ac_floor, 0.38)
            if av_floor is None:
                v_scores = [float(x[1] @ va_cent) for x in valid_ref]
                av_floor = float(np.clip(np.quantile(v_scores, 0.10) - 0.35, 0.25, 0.50))
                if len(valid_ref) < 2:
                    av_floor = min(av_floor, 0.30)
            for grp in negative_references or ():
                grp_waves = [load_mono(p, 16000) for p in grp if p]
                if not grp_waves:
                    continue
                gp = [x for x in anime_batch(anime_pair, grp_waves) if x is not None]
                if gp:
                    nc = np.mean([x[0] for x in gp], axis=0)
                    nv = np.mean([x[1] for x in gp], axis=0)
                    neg_char_cents.append(nc / max(float(np.linalg.norm(nc)), 1e-12))
                    neg_va_cents.append(nv / max(float(np.linalg.norm(nv)), 1e-12))

    blocks = [
        (float(b.start), float(b.end)) if hasattr(b, "start") else (float(b[0]), float(b[1]))
        for b in (blocked_spans or ())
    ]
    change_points = sorted(set(confirmed_change_points) | {
        float(cp) for rep in reports
        for cp in ((rep.get("diagnostics") or {}).get("confirmed_change_points") or ())
    })

    # Pre-collect aligned speech cues & natural single-sentence envelopes once per episode
    speech_cues: list[tuple[float, float]] = []
    actor_cues: list[tuple[float, float, str]] = []
    cue_overlaps: list[tuple[float, float]] = []
    if guide is not None and getattr(guide, "aligned", False) and getattr(guide, "cues", None):
        cue_overlaps = [(float(s.start), float(s.end)) for s in guide.overlapping_speech_spans()]
        for cue in guide.cues:
            if getattr(cue, "kind", "speech") != "speech":
                continue
            sp = guide.cue_span(cue)
            actor = str(getattr(cue, "actor", "") or "").strip()
            if actor:
                # An unsupported local offset must not provide positive evidence
                # for joining different named actors on the aligned timeline.
                bounds = sp or TimeSpan(cue.start + guide.offset, cue.end + guide.offset)
                actor_cues.append((float(bounds.start), float(bounds.end), actor))
            if sp is None:
                continue
            ca, cb = max(0.0, float(sp.start)), min(audio_duration, float(sp.end))
            if cb > ca:
                speech_cues.append((ca, cb))

    def actor_conflict(a: float, b: float) -> bool:
        return len({actor for start, end, actor in actor_cues if start < b and end > a}) > 1

    raw_envelopes: list[tuple[float, float]] = []
    for ca, cb in speech_cues:
        if 0.8 <= cb - ca <= 5.0 and not any(min(cb, ob) > max(ca, oa) for oa, ob in cue_overlaps):
            raw_envelopes.append((round(ca, 4), round(cb, 4)))
    for rep in reports:
        for cl in rep.get("clusters") or ():
            for m in cl.get("members") or ():
                sp = m.get("span")
                if (
                    isinstance(sp, (list, tuple))
                    and len(sp) == 2
                    and m.get("accepted_by_cluster") is True
                    and 0.8 <= float(sp[1]) - float(sp[0]) <= 4.5
                ):
                    ea, eb = max(0.0, float(sp[0])), min(audio_duration, float(sp[1]))
                    if eb > ea:
                        raw_envelopes.append((round(ea, 4), round(eb, 4)))
    natural_envelopes = list(dict.fromkeys(raw_envelopes))

    # Pre-index rival-dominated partial parents, target parent turns & zero-local-support spans
    rival_raw_parents: list[tuple[float, float, bool]] = []
    target_parent_turns: list[tuple[float, float]] = []
    zero_local_spans: list[tuple[float, float]] = []
    for rep in reports:
        diag = rep.get("diagnostics") or {}
        raw_rescued_set = {str(x) for x in (diag.get("raw_rescued_turns") or ())}
        tertiary_promoted_set = {str(x) for x in (diag.get("tertiary_promoted") or ())}
        clean_map = diag.get("turn_clean_spans") or {}
        lw_map = rep.get("local_windows") or {}
        trs_map = diag.get("turn_reference_scores") or {}
        for cl in rep.get("clusters") or ():
            if cl.get("is_target"):
                for m in cl.get("members") or ():
                    sp = m.get("span")
                    if isinstance(sp, (list, tuple)) and len(sp) == 2 and float(sp[1]) > float(sp[0]):
                        target_parent_turns.append((float(sp[0]), float(sp[1])))
            elif int(cl.get("member_count") or 0) >= 3:
                for m in cl.get("members") or ():
                    m_idx = str(m.get("index"))
                    sp = m.get("span") or (0.0, 0.0)
                    if not isinstance(sp, (list, tuple)) or len(sp) != 2:
                        continue
                    pa, pb = float(sp[0]), float(sp[1])
                    trs = trs_map.get(m_idx) or {}
                    if (
                        float(m.get("primary_cluster_score") or 0.0) - float(trs.get("primary") or 0.0) >= 0.08
                        and float(m.get("secondary_cluster_score") or 0.0) - float(trs.get("secondary") or 0.0) >= 0.08
                    ):
                        is_raw = m_idx in raw_rescued_set
                        has_partial_clean = (m_idx not in tertiary_promoted_set) and any(
                            isinstance(cs, (list, tuple))
                            and len(cs) == 2
                            and (pb - pa) - (float(cs[1]) - float(cs[0])) >= 0.50
                            for cs in (clean_map.get(m_idx) or ())
                        )
                        has_short_rival_clean = (
                            m_idx not in tertiary_promoted_set
                            and (pb - pa) < 1.80
                            and bool(clean_map.get(m_idx))
                        )
                        if is_raw or has_partial_clean or has_short_rival_clean:
                            rival_raw_parents.append((pa, pb, is_raw))
        for tk, spans in clean_map.items():
            if str(tk) in raw_rescued_set:
                continue
            t_rows = lw_map.get(tk) or lw_map.get(str(tk)) or ()
            for sp in spans or ():
                if not isinstance(sp, (list, tuple)) or len(sp) != 2:
                    continue
                sa, sb = float(sp[0]), float(sp[1])
                if any(
                    isinstance(r, dict)
                    and (r.get("raw_identity_audit") or {}).get("passed") is True
                    and len((r.get("raw_identity_audit") or {}).get("span") or ()) == 2
                    and abs(float(r["raw_identity_audit"]["span"][0]) - sa) <= 0.03
                    and abs(float(r["raw_identity_audit"]["span"][1]) - sb) <= 0.03
                    for r in t_rows
                ):
                    continue
                subturn_r = [
                    r
                    for r in t_rows
                    if isinstance(r, dict)
                    and "accepted" in r
                    and (sb - sa) - (float(r["span"][1]) - float(r["span"][0])) >= 0.05
                    and (float(r["span"][1]) - float(r["span"][0])) <= 1.85
                    and sa - 0.05 <= float(r["span"][0]) < float(r["span"][1]) <= sb + 0.05
                ]
                if (any((float(r["span"][1]) - float(r["span"][0])) >= 1.20 for r in subturn_r)
                        and not any(r.get("accepted") for r in subturn_r)
                        and not has_strong_meso_consensus(subturn_r)):
                    zero_local_spans.append((sa, sb))

    can_fast_embed = (
        hasattr(verifier, "primary")
        and hasattr(verifier.primary, "_embeddings_from_waveforms")
        and getattr(verifier, "secondary", None) is not None
        and hasattr(verifier.secondary, "_embeddings_from_waveforms")
        and sec_profile is not None
        and getattr(getattr(profile, "primary", None), "centroid", None) is not None
    )

    span_cache: dict[tuple[int, int], dict] = {}
    anime_span_cache: dict[tuple[int, int], tuple[float, float, float, float]] = {}

    def measure_anime(a: float, b: float) -> tuple[float, float, float, float]:
        if anime_pair is None or char_cent is None or va_cent is None:
            return 0.0, 0.0, -1.0, -1.0
        s0, s1 = max(0, round(a * 16000)), min(len(waveform), round(b * 16000))
        key = (s0, s1)
        if key in anime_span_cache:
            return anime_span_cache[key]
        sub = waveform[s0:s1]
        ac = av = 0.0
        ac_neg = av_neg = -1.0
        if sub.numel() >= 5600:
            ap = anime_batch(anime_pair, [sub])[0]
            if ap is not None:
                ac = float(ap[0] @ char_cent)
                av = float(ap[1] @ va_cent)
                if neg_char_cents:
                    ac_neg = max(float(ap[0] @ nc) for nc in neg_char_cents)
                if neg_va_cents:
                    av_neg = max(float(ap[1] @ nv) for nv in neg_va_cents)
        res_ap = (ac, av, ac_neg, av_neg)
        anime_span_cache[key] = res_ap
        return res_ap

    def prefetch_anime_spans(intervals) -> None:
        if anime_pair is None or char_cent is None or va_cent is None:
            return
        pending_keys: list[tuple[int, int]] = []
        pending_waves = []
        seen_keys: set[tuple[int, int]] = set()
        for ia, ib in intervals:
            s0, s1 = max(0, round(ia * 16000)), min(len(waveform), round(ib * 16000))
            key = (s0, s1)
            if key in anime_span_cache or key in seen_keys:
                continue
            seen_keys.add(key)
            sub = waveform[s0:s1]
            if sub.numel() < 5600:
                anime_span_cache[key] = (0.0, 0.0, -1.0, -1.0)
            else:
                pending_keys.append(key)
                pending_waves.append(sub)
        if not pending_waves:
            return
        aps = anime_batch(anime_pair, pending_waves)
        for key, ap in zip(pending_keys, aps):
            if ap is None:
                anime_span_cache[key] = (0.0, 0.0, -1.0, -1.0)
            else:
                ac = float(ap[0] @ char_cent)
                av = float(ap[1] @ va_cent)
                ac_neg = max((float(ap[0] @ nc) for nc in neg_char_cents), default=-1.0)
                av_neg = max((float(ap[1] @ nv) for nv in neg_va_cents), default=-1.0)
                anime_span_cache[key] = (ac, av, ac_neg, av_neg)

    def _build_span_result(rms: float, p_emb, s_emb) -> dict:
        p = float(p_emb @ profile.primary.centroid)
        s = float(s_emb @ sec_profile.centroid)
        p_neg = -1.0
        excl = False
        if exclusions:
            t_p_max = float((profile.primary.embeddings @ p_emb).max())
            t_s_max = float((sec_profile.embeddings @ s_emb).max())
            for e in exclusions:
                if getattr(getattr(e, "primary", None), "centroid", None) is None:
                    continue
                np_sc = float(p_emb @ e.primary.centroid)
                if np_sc > p_neg:
                    p_neg = np_sc
                if getattr(getattr(e, "secondary", None), "centroid", None) is None:
                    continue
                ns_sc = float(s_emb @ e.secondary.centroid)
                np_max = float((e.primary.embeddings @ p_emb).max())
                ns_max = float((e.secondary.embeddings @ s_emb).max())
                if (
                    p - np_sc <= 0.02
                    and t_p_max - np_max <= 0.02
                    and s - ns_sc <= 0.02
                    and t_s_max - ns_max <= 0.02
                ):
                    excl = True
        return {
            "voiced": True,
            "rms": rms,
            "p": p,
            "s": s,
            "p_neg": p_neg,
            "excl": excl,
        }

    def prefetch_measure_spans(intervals) -> None:
        if not can_fast_embed:
            return
        pending: list[tuple[tuple[int, int], float, torch.Tensor]] = []
        seen_keys: set[tuple[int, int]] = set()
        for ia, ib in intervals:
            s0, s1 = max(0, round(ia * 16000)), min(len(waveform), round(ib * 16000))
            key = (s0, s1)
            if key in span_cache or key in seen_keys:
                continue
            seen_keys.add(key)
            sub = waveform[s0:s1]
            if sub.numel() < 5600:
                span_cache[key] = {"voiced": False, "rms": 0.0}
                continue
            rms = float(torch.sqrt(sub.square().mean() + 1e-12))
            if rms < 0.004:
                span_cache[key] = {"voiced": False, "rms": rms}
                continue
            pending.append((key, rms, sub))
        if len(pending) < 2:
            return
        waves = [item[2] for item in pending]
        p_embs = verifier.primary._embeddings_from_waveforms(waves)
        s_embs = verifier.secondary._embeddings_from_waveforms(waves)
        for (key, rms, _), p_emb, s_emb in zip(pending, p_embs, s_embs):
            span_cache[key] = _build_span_result(rms, p_emb, s_emb)

    def measure_span(a: float, b: float) -> dict:
        s0, s1 = max(0, round(a * 16000)), min(len(waveform), round(b * 16000))
        key = (s0, s1)
        if key in span_cache:
            return span_cache[key]
        sub = waveform[s0:s1]
        if sub.numel() < 5600:
            res = {"voiced": False, "rms": 0.0}
            span_cache[key] = res
            return res
        rms = float(torch.sqrt(sub.square().mean() + 1e-12))
        if rms < 0.004:
            res = {"voiced": False, "rms": rms}
            span_cache[key] = res
            return res

        p_neg = -1.0
        excl = False
        if can_fast_embed:
            p_emb = verifier.primary._embeddings_from_waveforms([sub])[0]
            s_emb = verifier.secondary._embeddings_from_waveforms([sub])[0]
            res = _build_span_result(rms, p_emb, s_emb)
            span_cache[key] = res
            return res
        else:
            match = verifier.verify_waveform(sub, profile, threshold=speaker_threshold, duration=(s1 - s0) / 16000)
            p = float(match.primary.score)
            s = float(match.secondary.score) if match.secondary is not None else 0.0
            if exclusions and hasattr(verifier, "exclusion_audit"):
                ex = verifier.exclusion_audit(match, profile, exclusions) or {}
                excl = bool(ex.get("excluded_role_rejected"))
                p_neg = max(
                    (
                        float(match.primary.embedding @ e.primary.centroid)
                        for e in exclusions
                        if getattr(match.primary, "embedding", None) is not None
                        and hasattr(e, "primary")
                        and getattr(e.primary, "centroid", None) is not None
                    ),
                    default=-1.0,
                )

        res = {
            "voiced": True,
            "rms": rms,
            "dual": match.secondary is not None,
            "accepted": bool(match.accepted),
            "p": p,
            "s": s,
            "p_neg": p_neg,
            "excl": excl,
        }
        span_cache[key] = res
        return res

    def eval_subspan(
        seg_a: float,
        seg_b: float,
        *,
        body_a: float | None = None,
        body_b: float | None = None,
        clip_abuts_block: bool = False,
        in_overhang: bool = False,
    ) -> dict:
        m = measure_span(seg_a, seg_b)
        if not m.get("voiced"):
            return {"voiced": False, "impostor": False, "rms": m.get("rms", 0.0)}
        p, s = m["p"], m["s"]
        p_neg, excl = m["p_neg"], m["excl"]
        seg_dur = seg_b - seg_a
        acf = ac_floor if ac_floor is not None else 0.32
        avf = av_floor if av_floor is not None else 0.26

        can_rival = (
            char_cent is not None
            and bool(neg_char_cents)
            and (p_neg - p >= -0.06 or s < s_floor - 0.01)
            and (in_overhang or p < p_floor - 0.04)
        )
        can_absent = (
            seg_dur >= 0.52
            and p < (p_floor if in_overhang else p_floor - 0.03)
            and s < s_floor - 0.12
        )
        can_excl = (
            excl
            and p_neg >= 0.52
            and s < s_floor - 0.20
            and (in_overhang or p < p_floor - 0.04)
        )
        bm = None
        can_cliff = False
        dp = ds = 0.0
        if seg_dur >= 0.52 and p < p_floor and body_a is not None and body_b is not None and body_b - body_a >= 0.95:
            bm = measure_span(body_a, body_b)
            if bm.get("voiced") and bm["p"] >= p_floor + 0.04:
                dp = bm["p"] - p
                ds = bm["s"] - s
                s_dropped = (ds >= 0.16 and (s < s_floor - 0.05 or dp >= 0.24)) or s < s_floor - 0.30
                can_cliff = dp >= 0.11 and s_dropped

        ac = av = 0.0
        ac_neg = av_neg = -1.0
        if (can_rival or can_absent or can_excl or can_cliff) and char_cent is not None:
            ac, av, ac_neg, av_neg = measure_anime(seg_a, seg_b)

        rival_wins = (
            can_rival
            and ac_neg - ac >= 0.07
            and av_neg - av >= 0.07
            and max(ac_neg, av_neg) >= 0.25
        )
        self_calibrated_absent = can_absent and (
            char_cent is None
            or (ac < (acf - 0.14 if in_overhang else acf - 0.22) and av < avf - 0.22)
        )
        excl_and_weak_cam = can_excl and (char_cent is None or av < avf - 0.20 or clip_abuts_block)
        body_cliff_drop = False
        if can_cliff:
            if char_cent is None:
                body_cliff_drop = True
            else:
                b_ac, b_av, _, _ = measure_anime(body_a, body_b)
                dac = b_ac - ac
                dav = b_av - av
                body_cliff_drop = (dac >= 0.24 and dav >= 0.24 and av < avf - 0.20) or (
                    clip_abuts_block and dp >= 0.22 and ds >= 0.35 and s < s_floor - 0.25 and dac >= 0.22
                )

        reason = (
            "rival"
            if rival_wins
            else "absent_self_floor"
            if self_calibrated_absent
            else "excl_cam"
            if excl_and_weak_cam
            else "body_cliff_drop"
            if body_cliff_drop
            else ""
        )
        return {
            "voiced": True,
            "impostor": bool(reason),
            "reason": reason,
            "p": round(p, 4),
            "s": round(s, 4),
            "ac": round(ac, 4),
            "av": round(av, 4),
            "excl": excl,
        }

    def _short_pause_reason(
        seg_a: float, seg_b: float, body_a: float, body_b: float, *, clip_abuts_block: bool, in_overhang: bool,
    ) -> str:
        info = eval_subspan(
            seg_a, seg_b, body_a=body_a, body_b=body_b, clip_abuts_block=clip_abuts_block, in_overhang=in_overhang,
        )
        if info.get("impostor"):
            return info["reason"]
        pm = measure_span(seg_a, seg_b)
        if not (pm.get("voiced") and pm["s"] < s_floor - 0.25 and pm["p"] < p_floor):
            return ""
        bm = measure_span(body_a, body_b)
        if not (bm.get("voiced") and bm["p"] >= p_floor):
            return ""
        if char_cent is not None:
            acf = ac_floor if ac_floor is not None else 0.32
            avf = av_floor if av_floor is not None else 0.26
            p_ac, p_av, _, _ = measure_anime(seg_a, seg_b)
            if not (p_ac < acf - 0.15 and p_av < avf - 0.15):
                return ""
        return "short_pause_collapse"

    refined: list[CandidateSentence] = []
    refinement_audit: list[dict] = []
    freshly_verified_ids: set[int] = set()
    threshold = max(
        speaker_threshold,
        float(getattr(getattr(profile, "primary", None), "suggested_threshold", 0.0) or 0.0),
    )

    def _extension_accepted(fresh, audit=None) -> bool:
        if fresh is None or not fresh.accepted or getattr(fresh, "tier", None) == "rejected":
            return False
        if not exclusions:
            return True
        result = verifier.exclusion_audit(fresh, profile, exclusions)
        if result is None:
            return False
        if audit is not None:
            audit.update(result)
        return not result.get("excluded_role_rejected")

    def _trim_rejection(fresh) -> str:
        audit = {}
        if not _extension_accepted(fresh, audit):
            return "裁切后命中排除角色" if audit.get("excluded_role_rejected") else "裁切后声纹复核未通过"
        score = float(fresh.primary.score)
        return "" if math.isfinite(score) and score >= max(0.38, p_floor - 0.12) else "裁切后声纹支持不足"

    def _set_candidate_span(target_cand: CandidateSentence, start_s: float, end_s: float) -> None:
        target_cand.start = start_s
        target_cand.end = end_s
        if isinstance(target_cand.diagnostics.get("timeline_union"), dict):
            target_cand.diagnostics["timeline_union"]["span"] = [start_s, end_s]
        if isinstance(target_cand.diagnostics.get("timeline_selection"), dict):
            target_cand.diagnostics["timeline_selection"]["span"] = [start_s, end_s]

    def _apply_fresh_metrics(target_cand: CandidateSentence, start_s: float, end_s: float, fresh_match) -> None:
        _set_candidate_span(target_cand, start_s, end_s)
        target_cand.speaker_score = round(float(fresh_match.primary.score), 5)
        target_cand.window_min_score = round(float(fresh_match.primary.window_min_score), 5)
        target_cand.window_p20_score = round(float(fresh_match.primary.window_p20_score), 5)
        target_cand.speaker_vote_ratio = round(float(fresh_match.primary.vote_ratio), 5)
        target_cand.window_vote_ratio = round(float(fresh_match.primary.window_vote_ratio), 5)
        target_cand.speaker_threshold = round(threshold, 5)
        if getattr(fresh_match, "tier", None):
            target_cand.diagnostics["speaker_tier"] = fresh_match.tier

    all_orig_spans = [(float(c.start), float(c.end)) for c in candidates]
    effective_max_seconds = float(max_sentence_seconds)
    post_trim_min_seconds = max(0.35, min(0.50, float(min_output_seconds)))

    # Pre-batch initial candidate & overhang spans before entering per-clip refinement loops.
    prebatch_spans: list[tuple[float, float]] = []
    prebatch_anime: list[tuple[float, float]] = []
    for c_item in candidates:
        ca, cb = float(c_item.start), float(c_item.end)
        prebatch_spans.append((ca, cb))
        if cb - ca < 0.95:
            prebatch_anime.append((ca, cb))
        u_info = (c_item.diagnostics or {}).get("timeline_union") or {}
        r_parts = [
            tuple(part["span"])
            for part in (u_info.get("parts") or ())
            if isinstance(part, dict) and isinstance(part.get("span"), (list, tuple)) and len(part["span"]) == 2
        ] or [(ca, cb)]
        if len(r_parts) > 1:
            for cut_a in sorted({round(x[0], 4) for x in r_parts if x[0] - ca >= 0.35}):
                if cb - cut_a >= 0.45:
                    prebatch_spans.extend([(ca, cut_a), (cut_a, cb)])
                    prebatch_anime.extend([(ca, cut_a), (cut_a, cb)])
            for cut_b in sorted({round(x[1], 4) for x in r_parts if cb - x[1] >= 0.35}, reverse=True):
                if cut_b - ca >= 0.45:
                    prebatch_spans.extend([(cut_b, cb), (ca, cut_b)])
                    prebatch_anime.extend([(cut_b, cb), (ca, cut_b)])
        in_any_target_parent_pre = any(pa - 0.08 <= ca and cb <= pb + 0.08 for pa, pb in target_parent_turns)
        if any(
            pa - 0.05 <= ca < cb <= pb + 0.05
            and (is_raw or not in_any_target_parent_pre)
            for pa, pb, is_raw in rival_raw_parents
        ):
            for k in range(max(1, int((cb - ca - 0.45) / 0.2) + 1)):
                ma = ca + 0.2 * k
                mb = min(audio_duration, ma + 0.5)
                if mb - ma >= 0.35:
                    prebatch_anime.append((ma, mb))
    if prebatch_spans:
        prefetch_measure_spans(prebatch_spans)
    if prebatch_anime:
        prefetch_anime_spans(prebatch_anime)

    for idx_cand, candidate in enumerate(candidates):
        orig_a, orig_b = float(candidate.start), float(candidate.end)
        a, b = orig_a, orig_b
        union_info = (candidate.diagnostics or {}).get("timeline_union") or {}
        raw_parts = [
            tuple(part["span"])
            for part in (union_info.get("parts") or ())
            if isinstance(part, dict) and isinstance(part.get("span"), (list, tuple)) and len(part["span"]) == 2
        ] or [(a, b)]

        # 1. Structural cluster-ownership & sub-turn zero-local-support guard
        in_any_target_parent = any(pa - 0.08 <= a and b <= pb + 0.08 for pa, pb in target_parent_turns)
        rival_cluster_hijack = False
        if any(
            pa - 0.05 <= a < b <= pb + 0.05
            and (is_raw or not in_any_target_parent)
            for pa, pb, is_raw in rival_raw_parents
        ):
            avf = av_floor if av_floor is not None else 0.26
            micro_bounds = [
                (a + 0.2 * k, min(audio_duration, a + 0.2 * k + 0.5))
                for k in range(max(1, int((b - a - 0.45) / 0.2) + 1))
            ]
            micro_bounds = [(ma, mb) for ma, mb in micro_bounds if round(mb * 16000) - max(0, round(ma * 16000)) >= 5600]
            child_locally_supported = True
            if micro_bounds and anime_pair is not None and va_cent is not None:
                m_aps = [measure_anime(ma, mb) for ma, mb in micro_bounds]
                max_m_av = max((ap[1] for ap in m_aps if ap[1] != 0.0 or ap[0] != 0.0), default=-1.0)
                child_locally_supported = max_m_av >= avf
            elif micro_bounds and can_fast_embed:
                micro_waves = [waveform[max(0, round(ma * 16000)) : min(len(waveform), round(mb * 16000))] for ma, mb in micro_bounds]
                m_ps = (verifier.primary._embeddings_from_waveforms(micro_waves) @ profile.primary.centroid).tolist()
                m_ss = (verifier.secondary._embeddings_from_waveforms(micro_waves) @ sec_profile.centroid).tolist()
                child_locally_supported = min(m_ps) >= p_floor and min(m_ss) >= s_floor
            elif micro_bounds:
                micro_waves = [waveform[max(0, round(ma * 16000)) : min(len(waveform), round(mb * 16000))] for ma, mb in micro_bounds]
                m_ps = [
                    float(verifier.verify_waveform(mw, profile, threshold=speaker_threshold, duration=0.5).primary.score)
                    for mw in micro_waves
                ]
                child_locally_supported = min(m_ps) >= p_floor
            if not child_locally_supported:
                rival_cluster_hijack = True

        zero_local = not rival_cluster_hijack and any(
            abs(sa - a) < 0.05 and abs(sb - b) < 0.05 for sa, sb in zero_local_spans
        )
        if rival_cluster_hijack or zero_local:
            candidate.accepted = False
            candidate.reject_reason = "归属非目标说话人簇" if rival_cluster_hijack else "局部微窗全否定否决"
            if rejected is not None:
                rejected.append(candidate)
            refinement_audit.append(
                {
                    "span": [orig_a, orig_b],
                    "decision": "rejected_rival_cluster" if rival_cluster_hijack else "rejected_zero_local_windows",
                }
            )
            continue

        # 2. Mid-utterance broken shard guard: sub-second slices cut straight through continuous speech without multi-channel support
        if b - a < 0.95:
            sm = measure_span(a, b)
            if sm.get("voiced"):
                self_rms = float(sm.get("rms") or 0.0)
                l_val = _boundary_valley_rms(wave_np, a)
                r_val = _boundary_valley_rms(wave_np, b)
                l_cp = any(abs(a - cp) <= 0.08 for cp in change_points)
                r_cp = any(abs(b - cp) <= 0.08 for cp in change_points)
                mid_speech_cut = (not l_cp and l_val > max(0.008, 0.35 * self_rms)) or (
                    not r_cp and r_val > max(0.008, 0.35 * self_rms)
                )
                if mid_speech_cut and float(sm.get("s") or 0.0) < s_floor:
                    acf = ac_floor if ac_floor is not None else 0.32
                    avf = av_floor if av_floor is not None else 0.26
                    weak_multichannel = True
                    if char_cent is not None:
                        s_ac, s_av, _, _ = measure_anime(a, b)
                        weak_multichannel = s_ac < acf and s_av < avf
                    if weak_multichannel:
                        candidate.accepted = False
                        candidate.reject_reason = "语流中段残片不完整"
                        if rejected is not None:
                            rejected.append(candidate)
                        refinement_audit.append({"span": [orig_a, orig_b], "decision": "rejected_mid_utterance_shard"})
                        continue

        # 2b. Verify sub-1.35s slices freshly produced by change-point splits in dual-track union
        if (candidate.diagnostics or {}).get("split_by_change_point") and b - a < 1.35 and b - a >= 0.52:
            cp_eval = eval_subspan(a, b, clip_abuts_block=any(abs(b - ba) <= 0.08 or abs(a - bb) <= 0.08 for ba, bb in blocks), in_overhang=True)
            if cp_eval.get("impostor"):
                candidate.accepted = False
                candidate.reject_reason = "换人切分前奏非目标角色"
                if rejected is not None:
                    rejected.append(candidate)
                refinement_audit.append({"span": [orig_a, orig_b], "decision": "rejected_split_change_point_impostor"})
                continue

        abuts_block = any(abs(b - ba) <= 0.08 or abs(a - bb) <= 0.08 for ba, bb in blocks)
        trimmed_left = trimmed_right = restored = False
        steps: list[dict] = []

        overhang_left_limit = max((x[0] for x in raw_parts), default=a)
        overhang_right_limit = min((x[1] for x in raw_parts), default=b)

        # 3. Cross-track overhang verification (with outer cue/pause snapping so micro-windows never clip words)
        if len(raw_parts) > 1:
            overhang_pauses: list[float] | None = None

            def _sliver_ok(sl_a: float, sl_b: float, ref_a: float, ref_b: float, orig_cut: float, snapped_cut: float) -> bool:
                if sl_b <= sl_a:
                    return False
                if any(min(sl_b, bb) > max(sl_a, ba) for ba, bb in blocks):
                    return False
                if any(sl_a < cp < sl_b for cp in change_points):
                    return False
                s0_sl, s1_sl = max(0, round(sl_a * 16000)), min(len(wave_np), round(sl_b * 16000))
                sl_seg = wave_np[s0_sl:s1_sl]
                sl_rms = float(np.sqrt(np.mean(sl_seg * sl_seg) + 1e-12)) if len(sl_seg) > 0 else 0.0
                if sl_rms < 0.004:
                    return False
                if sl_b - sl_a >= 0.35:
                    sl_m = measure_span(sl_a, sl_b)
                    if not sl_m.get("voiced") or (sl_m.get("excl") and float(sl_m.get("p_neg") or -1.0) >= 0.52):
                        return False
                if sl_b - sl_a >= 0.52 and eval_subspan(
                    sl_a, sl_b, body_a=ref_a, body_b=ref_b, clip_abuts_block=False, in_overhang=True
                ).get("impostor"):
                    return False
                mid_speech = _boundary_valley_rms(wave_np, orig_cut) > max(
                    0.008, 1.5 * _boundary_valley_rms(wave_np, snapped_cut)
                )
                anime_ok = False
                if char_cent is not None and sl_b - sl_a >= 0.35:
                    s_ac, s_av, s_ac_neg, s_av_neg = measure_anime(sl_a, sl_b)
                    anime_ok = (
                        s_ac > s_ac_neg
                        and s_av > s_av_neg
                        and max(s_ac, s_av) >= min(ac_floor or 0.32, av_floor or 0.26)
                    )
                return mid_speech or anime_ok

            for cut_a in sorted({round(x[0], 4) for x in raw_parts if x[0] - a >= 0.35}):
                if b - cut_a < 0.45:
                    continue
                info = eval_subspan(a, cut_a, body_a=cut_a, body_b=b, clip_abuts_block=abuts_block, in_overhang=True)
                if info.get("impostor"):
                    if overhang_pauses is None:
                        overhang_pauses = _inter_utterance_pauses(wave_np, a, b)
                    alt_starts = sorted(
                        {
                            round(t, 4)
                            for t in ([ca for ca, _ in speech_cues] + overhang_pauses)
                            if max(a + 0.52, cut_a - 0.85) <= t < cut_a - 0.12
                        }
                    )
                    for alt_a in alt_starts:
                        sa, _ = snap_crop_boundaries_to_valley(
                            wave_np, alt_a, b, max_shift=0.14, pad_seconds=0.03, hard_bounds=(a + 0.45, cut_a - 0.08)
                        )
                        if sa >= cut_a - 0.05 or b - sa < 0.45:
                            continue
                        sa_info = eval_subspan(
                            a, sa, body_a=sa, body_b=b, clip_abuts_block=abuts_block, in_overhang=True
                        )
                        if sa_info.get("impostor") and _sliver_ok(sa, cut_a, cut_a, b, cut_a, sa):
                            cut_a = sa
                            break
                    steps.append(
                        {"kind": "trim_left_overhang", "removed": [round(a, 4), round(cut_a, 4)], "reason": info["reason"]}
                    )
                    a = cut_a
                    trimmed_left = True
                    break
            for cut_b in sorted({round(x[1], 4) for x in raw_parts if b - x[1] >= 0.35}, reverse=True):
                if cut_b - a < 0.45:
                    continue
                info = eval_subspan(cut_b, b, body_a=a, body_b=cut_b, clip_abuts_block=abuts_block, in_overhang=True)
                if info.get("impostor"):
                    if overhang_pauses is None:
                        overhang_pauses = _inter_utterance_pauses(wave_np, a, b)
                    alt_ends = sorted(
                        {
                            round(t, 4)
                            for t in ([cb for _, cb in speech_cues] + overhang_pauses)
                            if cut_b + 0.12 < t <= min(b - 0.52, cut_b + 0.85)
                        },
                        reverse=True,
                    )
                    for alt_b in alt_ends:
                        _, sb = snap_crop_boundaries_to_valley(
                            wave_np, a, alt_b, max_shift=0.14, pad_seconds=0.03, hard_bounds=(cut_b + 0.08, b - 0.45)
                        )
                        if sb <= cut_b + 0.05 or b - sb < 0.45:
                            continue
                        sb_info = eval_subspan(
                            sb, b, body_a=a, body_b=sb, clip_abuts_block=abuts_block, in_overhang=True
                        )
                        if sb_info.get("impostor") and _sliver_ok(cut_b, sb, a, cut_b, cut_b, sb):
                            cut_b = sb
                            break
                    steps.append(
                        {
                            "kind": "trim_right_overhang",
                            "removed": [round(cut_b, 4), round(b, 4)],
                            "reason": info["reason"],
                        }
                    )
                    b = cut_b
                    trimmed_right = True
                    break

        # 3b. Cross-cue short overhang [0.20s, 0.52s) guard using 0.40s boundary-anchored acoustics
        if len(raw_parts) > 1 and speech_cues:
            acf = ac_floor if ac_floor is not None else 0.32
            avf = av_floor if av_floor is not None else 0.26
            if not trimmed_left:
                for cut_a in sorted({round(x[0], 4) for x in raw_parts if 0.20 <= x[0] - a < 0.52}):
                    if b - cut_a < 0.60:
                        continue
                    if not any(
                        min(cut_a, cb) - max(a, ca) >= 0.12 and min(b, cb) - max(cut_a, ca) <= 0.10
                        for ca, cb in speech_cues
                    ):
                        continue
                    pa, pb = a, min(b, a + 0.40)
                    pm = measure_span(pa, pb)
                    if not pm.get("voiced"):
                        continue
                    anime_collapse = True
                    if char_cent is not None:
                        p_ac, p_av, _, _ = measure_anime(pa, pb)
                        anime_collapse = p_ac < acf - 0.15 and p_av < avf - 0.15
                    if pm["s"] < s_floor - 0.25 and pm["p"] < p_floor and anime_collapse:
                        steps.append(
                            {
                                "kind": "trim_left_short_overhang",
                                "removed": [round(a, 4), round(cut_a, 4)],
                                "reason": "cross_cue_short_overhang",
                            }
                        )
                        a = cut_a
                        trimmed_left = True
                        break
            if not trimmed_right:
                for cut_b in sorted({round(x[1], 4) for x in raw_parts if 0.20 <= b - x[1] < 0.52}, reverse=True):
                    if cut_b - a < 0.60:
                        continue
                    if not any(
                        min(b, cb) - max(cut_b, ca) >= 0.12 and min(cut_b, cb) - max(a, ca) <= 0.10
                        for ca, cb in speech_cues
                    ):
                        continue
                    pa, pb = max(a, b - 0.40), b
                    pm = measure_span(pa, pb)
                    if not pm.get("voiced"):
                        continue
                    anime_collapse = True
                    if char_cent is not None:
                        p_ac, p_av, _, _ = measure_anime(pa, pb)
                        anime_collapse = p_ac < acf - 0.15 and p_av < avf - 0.15
                    if pm["s"] < s_floor - 0.25 and pm["p"] < p_floor and anime_collapse:
                        steps.append(
                            {
                                "kind": "trim_right_short_overhang",
                                "removed": [round(cut_b, 4), round(b, 4)],
                                "reason": "cross_cue_short_overhang",
                            }
                        )
                        b = cut_b
                        trimmed_right = True
                        break

        # 4. Subtitle handoff & acoustic pause relative-drop edge trim
        if b - a >= 1.35:
            cue_atomics = (
                subtitle_atomic_spans(guide, [TimeSpan(a, b)])
                if guide is not None and getattr(guide, "aligned", False)
                else [TimeSpan(a, b)]
            )
            pause_cuts = _inter_utterance_pauses(wave_np, a, b)
            cand_cuts = sorted(
                {
                    round(t, 4)
                    for t in ([s.start for s in cue_atomics] + [s.end for s in cue_atomics] + pause_cuts + change_points)
                    if a + 0.52 <= t <= b - 0.52
                }
            )
            changed = True
            while changed and b - a >= 0.80:
                changed = False
                for cut in [t for t in cand_cuts if a + 0.52 <= t <= min(a + 3.2, b - 0.45)]:
                    in_ov = len(raw_parts) > 1 and cut <= overhang_left_limit + 0.05
                    info = eval_subspan(a, cut, body_a=cut, body_b=b, clip_abuts_block=abuts_block, in_overhang=in_ov)
                    if info.get("impostor"):
                        snapped_a, _ = snap_crop_boundaries_to_valley(
                            wave_np, cut, b, max_shift=0.18, pad_seconds=0.03, hard_bounds=(a, b)
                        )
                        steps.append(
                            {
                                "kind": "trim_left_cue",
                                "removed": [round(a, 4), round(snapped_a, 4)],
                                "reason": info["reason"],
                            }
                        )
                        a = snapped_a
                        trimmed_left = True
                        changed = True
                        break
            changed = True
            while changed and b - a >= 0.80:
                changed = False
                for cut in sorted([t for t in cand_cuts if max(b - 3.5, a + 0.45) <= t <= b - 0.52], reverse=True):
                    in_ov = len(raw_parts) > 1 and cut >= overhang_right_limit - 0.05
                    info = eval_subspan(cut, b, body_a=a, body_b=cut, clip_abuts_block=abuts_block, in_overhang=in_ov)
                    if info.get("impostor"):
                        _, snapped_b = snap_crop_boundaries_to_valley(
                            wave_np, a, cut, max_shift=0.18, pad_seconds=0.03, hard_bounds=(a, b)
                        )
                        steps.append(
                            {
                                "kind": "trim_right_cue",
                                "removed": [round(snapped_b, 4), round(b, 4)],
                                "reason": info["reason"],
                            }
                        )
                        b = snapped_b
                        trimmed_right = True
                        changed = True
                        break

        # 4a. For edges shorter than 350 ms, extend the probe into the pause
        # only if the full 400 ms window stays clear of the retained speech.
        if b - a >= 1.25 and (not trimmed_left or not trimmed_right):
            short_pauses = _inter_utterance_pause_spans(wave_np, a, b, min_edge_seconds=0.20)
            if not trimmed_left:
                for t, _, q_end in short_pauses:
                    if not (a + 0.20 <= t < a + 0.52 and b - t >= 0.80):
                        continue
                    probe_b = t
                    if t - a < 0.35:
                        probe_b = a + 0.40
                        if probe_b > q_end:
                            continue
                    in_ov = len(raw_parts) > 1 and t <= overhang_left_limit + 0.05
                    reason = _short_pause_reason(a, probe_b, t, b, clip_abuts_block=abuts_block, in_overhang=in_ov)
                    if not reason:
                        continue
                    # Keep the full retained body for RMS calibration and enforce duration after snapping.
                    snapped_a, _ = snap_crop_boundaries_to_valley(
                        wave_np, t, b, max_shift=0.14, pad_seconds=0.03, hard_bounds=(a + 0.18, b),
                    )
                    if not (snapped_a - a >= 0.18 and b - snapped_a >= 0.80):
                        snapped_a = t
                    steps.append({
                        "kind": "trim_left_short_pause",
                        "removed": [round(a, 4), round(snapped_a, 4)],
                        "reason": reason,
                    })
                    a = snapped_a
                    trimmed_left = True
                    break
            if not trimmed_right:
                for t, q_start, _ in reversed(short_pauses):
                    if not (b - 0.52 < t <= b - 0.20 and t - a >= 0.80):
                        continue
                    probe_a = t
                    if b - t < 0.35:
                        probe_a = b - 0.40
                        if probe_a < q_start:
                            continue
                    in_ov = len(raw_parts) > 1 and t >= overhang_right_limit - 0.05
                    reason = _short_pause_reason(probe_a, b, a, t, clip_abuts_block=abuts_block, in_overhang=in_ov)
                    if not reason:
                        continue
                    _, snapped_b = snap_crop_boundaries_to_valley(
                        wave_np, a, t, max_shift=0.14, pad_seconds=0.03, hard_bounds=(a, b - 0.18),
                    )
                    if not (b - snapped_b >= 0.18 and snapped_b - a >= 0.80):
                        snapped_b = t
                    steps.append({
                        "kind": "trim_right_short_pause",
                        "removed": [round(snapped_b, 4), round(b, 4)],
                        "reason": reason,
                    })
                    b = snapped_b
                    trimmed_right = True
                    break

        # 4b. Interior impostor excision between disjoint raw_parts
        if len(raw_parts) >= 2 and b - a >= 2.2:
            sub_parts: list[list[float]] = []
            for rp_a, rp_b in sorted(
                (max(a, float(rp[0])), min(b, float(rp[1])))
                for rp in raw_parts
                if (float(rp[1]) - float(rp[0])) < 0.90 * (b - a)
            ):
                if rp_b <= rp_a + 0.05:
                    continue
                if sub_parts and rp_a <= sub_parts[-1][1] + 0.05:
                    sub_parts[-1][1] = max(sub_parts[-1][1], rp_b)
                else:
                    sub_parts.append([rp_a, rp_b])
            if len(sub_parts) >= 2:
                s0_clip, s1_clip = max(0, round(a * 16000)), min(len(wave_np), round(b * 16000))
                clip_seg = wave_np[s0_clip:s1_clip]
                clip_rms = float(np.sqrt(np.mean(clip_seg * clip_seg) + 1e-12)) if len(clip_seg) > 0 else 0.0
                bad_gaps: list[tuple[float, float]] = []
                for k_sub in range(len(sub_parts) - 1):
                    ga, gb = float(sub_parts[k_sub][1]), float(sub_parts[k_sub + 1][0])
                    if gb - ga < 0.50 or ga < a + 0.60 or gb > b - 0.60:
                        continue
                    s0_g, s1_g = max(0, round(ga * 16000)), min(len(wave_np), round(gb * 16000))
                    gap_seg = wave_np[s0_g:s1_g]
                    gap_rms = float(np.sqrt(np.mean(gap_seg * gap_seg) + 1e-12)) if len(gap_seg) > 0 else 0.0
                    if gap_rms < max(0.015, 0.35 * clip_rms):
                        continue
                    gap_m = measure_span(ga, gb)
                    gap_info = eval_subspan(
                        ga, gb, body_a=a, body_b=ga, clip_abuts_block=abuts_block, in_overhang=True
                    )
                    if gap_info.get("impostor") and float(gap_m.get("s") or 0.0) < s_floor - 0.30:
                        bad_gaps.append((ga, gb))
                if bad_gaps:
                    snapped_gaps: list[tuple[float, float]] = []
                    cur_left = a
                    for ga, gb in bad_gaps:
                        _, s_ga = snap_crop_boundaries_to_valley(
                            wave_np, cur_left, ga, max_shift=0.14, pad_seconds=0.03,
                            hard_bounds=(cur_left + 0.35, min(gb - 0.10, ga + 0.14)),
                        )
                        s_gb, _ = snap_crop_boundaries_to_valley(
                            wave_np, gb, b, max_shift=0.14, pad_seconds=0.03,
                            hard_bounds=(max(s_ga + 0.10, gb - 0.14), b - 0.35),
                        )
                        snapped_gaps.append((round(s_ga, 4), round(s_gb, 4)))
                        cur_left = s_gb
                    piece_bounds: list[tuple[float, float]] = []
                    cursor_p = a
                    for s_ga, s_gb in snapped_gaps:
                        if s_ga - cursor_p >= post_trim_min_seconds:
                            piece_bounds.append((round(cursor_p, 4), round(s_ga, 4)))
                        cursor_p = s_gb
                    if b - cursor_p >= post_trim_min_seconds:
                        piece_bounds.append((round(cursor_p, 4), round(b, 4)))
                    for pa_p, pb_p in piece_bounds:
                        sub_p = waveform[max(0, round(pa_p * 16000)) : min(len(waveform), round(pb_p * 16000))]
                        fresh_p = verifier.verify_waveform(sub_p, profile, threshold=threshold, duration=pb_p - pa_p)
                        piece_cand = deepcopy(candidate)
                        piece_cand.reject_reason = _trim_rejection(fresh_p)
                        if piece_cand.reject_reason:
                            _set_candidate_span(piece_cand, pa_p, pb_p)
                            piece_cand.accepted = False
                            if rejected is not None:
                                rejected.append(piece_cand)
                            continue
                        piece_cand.accepted = True
                        _apply_fresh_metrics(piece_cand, pa_p, pb_p, fresh_p)
                        freshly_verified_ids.add(id(piece_cand))
                        piece_cand.diagnostics["direct_refinement"] = {
                            "original_span": [orig_a, orig_b],
                            "refined_span": [pa_p, pb_p],
                            "steps": [
                                *steps,
                                {
                                    "kind": "excise_interior_impostor",
                                    "removed": [[x, y] for x, y in snapped_gaps],
                                },
                            ],
                        }
                        refined.append(piece_cand)
                    candidate.accepted = False
                    candidate.reject_reason = "中段混入非目标角色已拆分"
                    if rejected is not None:
                        rejected.append(candidate)
                    refinement_audit.append(
                        {
                            "original_span": [orig_a, orig_b],
                            "excised_gaps": [[x, y] for x, y in snapped_gaps],
                            "pieces": [[pa_p, pb_p] for pa_p, pb_p in piece_bounds],
                            "decision": "excised_interior_impostor",
                        }
                    )
                    continue

        # 5. Complete-sentence restoration: recover soft trailing/leading words inside a clean single-sentence envelope
        if not trimmed_left and not trimmed_right and 0.45 <= b - a <= min(3.5, effective_max_seconds):
            restore_cap = min(4.5, effective_max_seconds)
            neighbor_spans = [(float(c.start), float(c.end)) for c in refined] + all_orig_spans[idx_cand + 1 :]
            best_restore: tuple[float, float] | None = None
            for env_a, env_b in natural_envelopes:
                if not (env_a <= a + 0.15 and env_b >= b - 0.15):
                    continue
                cand_a = max(0.0, env_a, a - 0.35)
                cand_b = min(audio_duration, env_b, b + 1.15)
                cand_a, cand_b = _trim_outer_silence(wave_np, cand_a, cand_b, a, b, audio_duration)
                ext_left = a - cand_a
                ext_right = cand_b - b
                if ext_left + ext_right < 0.20 or cand_b - cand_a > restore_cap:
                    continue
                if any(min(cand_b, bb) > max(cand_a, ba) for ba, bb in blocks):
                    continue
                if any(min(cand_b, ob) > max(cand_a, oa) for oa, ob in cue_overlaps):
                    continue
                if any(cand_a < cp < cand_b for cp in change_points):
                    continue
                if any(min(cand_b, ob + 0.02) > max(cand_a, oa - 0.02) for oa, ob in neighbor_spans):
                    continue
                # Do not cross into a neighboring subtitle cue that didn't substantially overlap [a, b]
                if speech_cues and any(
                    min(b, cb) - max(a, ca) <= 0.10 and min(cand_b, cb) - max(cand_a, ca) >= 0.15
                    for ca, cb in speech_cues
                ):
                    continue
                full_m = measure_span(cand_a, cand_b)
                if not full_m.get("voiced") or full_m.get("excl"):
                    continue
                if not (full_m["p"] >= p_floor + 0.08 and full_m["s"] >= s_floor + 0.08):
                    continue
                acf = ac_floor if ac_floor is not None else 0.32
                avf = av_floor if av_floor is not None else 0.26
                if char_cent is not None:
                    f_ac, f_av, _, _ = measure_anime(cand_a, cand_b)
                    if not (f_ac >= acf + 0.05 and f_av >= avf + 0.05):
                        continue
                ext_ok = True
                for is_left, (ea, eb) in ((True, (cand_a, a)), (False, (b, cand_b))):
                    if eb - ea >= 0.20:
                        s0_e, s1_e = max(0, round(ea * 16000)), min(len(wave_np), round(eb * 16000))
                        ext_seg = wave_np[s0_e:s1_e]
                        ext_rms = float(np.sqrt(np.mean(ext_seg * ext_seg) + 1e-12)) if len(ext_seg) > 0 else 0.0
                        if ext_rms < 0.004:
                            ext_ok = False
                            break
                        if eb - ea >= 0.52:
                            ext_eval = eval_subspan(ea, eb, body_a=a, body_b=b, clip_abuts_block=False, in_overhang=True)
                            if ext_eval.get("impostor"):
                                ext_ok = False
                                break
                            if char_cent is not None:
                                e_ac, e_av, _, _ = measure_anime(ea, eb)
                                if max(e_ac, e_av) < min(acf, avf) - 0.12:
                                    ext_ok = False
                                    break
                        else:
                            # Close the [0.20s, 0.52s) blindspot with a >=0.40s boundary-anchored identity check
                            pa, pb = (
                                (ea, min(cand_b, ea + 0.40)) if is_left else (max(cand_a, eb - 0.40), eb)
                            )
                            pm = measure_span(pa, pb)
                            if not pm.get("voiced") or pm.get("excl"):
                                ext_ok = False
                                break
                            has_support = pm.get("p", 0.0) >= p_floor - 0.12 or pm.get("s", 0.0) >= s_floor - 0.10
                            if not has_support and char_cent is not None:
                                p_ac, p_av, _, _ = measure_anime(pa, pb)
                                has_support = max(p_ac, p_av) >= min(acf, avf) - 0.05
                            if not has_support:
                                ext_ok = False
                                break
                if ext_ok and (best_restore is None or (cand_b - cand_a) > (best_restore[1] - best_restore[0])):
                    best_restore = (cand_a, cand_b)
            if best_restore is not None:
                steps.append(
                    {
                        "kind": "restore_complete_sentence",
                        "from": [round(a, 4), round(b, 4)],
                        "to": [round(best_restore[0], 4), round(best_restore[1], 4)],
                    }
                )
                a, b = best_restore
                restored = True

        # 6. Physical truncation completeness guard: zero neural calls, check RMS only when trimmed next to a block
        truncated_fragment = False
        if b - a < 1.50 and (trimmed_left or trimmed_right):
            abuts_right_block = trimmed_left and any(abs(b - ba) <= 0.08 for ba, _ in blocks)
            abuts_left_block = trimmed_right and any(abs(a - bb) <= 0.08 for _, bb in blocks)
            if abuts_right_block or abuts_left_block:
                s0_c, s1_c = max(0, round(a * 16000)), min(len(wave_np), round(b * 16000))
                c_seg = wave_np[s0_c:s1_c]
                cur_rms = float(np.sqrt(np.mean(c_seg * c_seg) + 1e-12)) if len(c_seg) > 0 else 0.0
                if abuts_right_block and _boundary_valley_rms(wave_np, b) > max(0.006, 0.22 * cur_rms):
                    truncated_fragment = True
                if abuts_left_block and _boundary_valley_rms(wave_np, a) > max(0.006, 0.22 * cur_rms):
                    truncated_fragment = True

        required_min = post_trim_min_seconds if (trimmed_left or trimmed_right) else 0.35
        if b - a < required_min or truncated_fragment:
            candidate.start = a
            candidate.end = b
            candidate.accepted = False
            candidate.reject_reason = "重叠截断导致残句不完整" if truncated_fragment else "说话回合过短"
            candidate.diagnostics["direct_refinement"] = {"original_span": [orig_a, orig_b], "steps": steps}
            if rejected is not None:
                rejected.append(candidate)
            refinement_audit.append({"span": [orig_a, orig_b], "decision": "rejected_incomplete_fragment", "steps": steps})
            continue

        if abs(a - orig_a) > 1e-4 or abs(b - orig_b) > 1e-4:
            sub = waveform[max(0, round(a * 16000)) : min(len(waveform), round(b * 16000))]
            fresh = verifier.verify_waveform(sub, profile, threshold=threshold, duration=b - a)
            if restored and not _extension_accepted(fresh):
                refined.append(candidate)
                continue
            if trimmed_left or trimmed_right:
                reason = _trim_rejection(fresh)
                if reason:
                    _set_candidate_span(candidate, a, b)
                    candidate.accepted = False
                    candidate.reject_reason = reason
                    candidate.diagnostics["direct_refinement"] = {"original_span": [orig_a, orig_b], "steps": steps}
                    if rejected is not None:
                        rejected.append(candidate)
                    refinement_audit.append({"span": [orig_a, orig_b], "decision": "rejected_post_trim_identity", "steps": steps})
                    continue
            _apply_fresh_metrics(candidate, a, b, fresh)
            freshly_verified_ids.add(id(candidate))
            candidate.diagnostics["direct_refinement"] = {
                "original_span": [orig_a, orig_b],
                "refined_span": [a, b],
                "steps": steps,
            }
            decision_tag = "restored_complete_sentence" if restored and not (trimmed_left or trimmed_right) else "trimmed_boundary_impostor"
            refinement_audit.append(
                {"original_span": [orig_a, orig_b], "span": [a, b], "decision": decision_tag, "steps": steps}
            )

        refined.append(candidate)

    # Check original spans (including failed restorations) before any merge can bridge them.
    if exclusions:
        kept = []
        for cand in refined:
            a, b = float(cand.start), float(cand.end)
            if id(cand) in freshly_verified_ids or not measure_span(a, b).get("excl"):
                kept.append(cand)
                continue
            cand.accepted = False
            cand.reject_reason = "命中排除角色"
            if rejected is not None:
                rejected.append(cand)
            blocks.append((a, b))
            refinement_audit.append({"span": [a, b], "decision": "rejected_excluded_role"})
        refined = kept

    def _trimmed_edge(cand: CandidateSentence, prefix: str) -> bool:
        steps = ((cand.diagnostics or {}).get("direct_refinement") or {}).get("steps") or ()
        return any(
            isinstance(st, dict) and (
                str(st.get("kind", "")).startswith(prefix) or st.get("kind") == "excise_interior_impostor"
            )
            for st in steps
        )

    # Gap healing keeps the left candidate's diagnostics but adopts the right
    # candidate's end. Carry its trim veto through successive merges.
    inherited_right_trims: set[int] = set()

    def _merge_verified_parts(left: CandidateSentence, right: CandidateSentence, fresh) -> None:
        if id(right) in inherited_right_trims or _trimmed_edge(right, "trim_right"):
            inherited_right_trims.add(id(left))
        else:
            inherited_right_trims.discard(id(left))
        sources = sorted(set(left.diagnostics.get("track_sources", ())) | set(right.diagnostics.get("track_sources", ())))
        if sources:
            left.diagnostics["track_sources"] = sources
            left.diagnostics["track_provenance"] = "dual_track_merged" if len(sources) > 1 else sources[0]
        union = left.diagnostics.get("timeline_union")
        right_parts = (right.diagnostics.get("timeline_union") or {}).get("parts")
        if isinstance(union, dict) and right_parts:
            union.setdefault("parts", []).extend(right_parts)
        _apply_fresh_metrics(left, float(left.start), float(right.end), fresh)
        freshly_verified_ids.add(id(left))

    # Reserve touching turns for whole-waveform verification after score hydration.
    touching_gap = min(0.06 + 1e-9, silence_split_seconds)
    short_pause_limit = min(0.32, silence_split_seconds)
    monologue_gap_limit = min(2.0, silence_split_seconds)

    # 7. Intra-monologue gap healing: rejoin fragments of the same target parent turn across short pure interior speech
    def gap_healing_blocked(a1: float, b2: float) -> bool:
        return (
            actor_conflict(a1, b2)
            or any(min(b2, bb) > max(a1, ba) for ba, bb in blocks)
            or any(min(b2, ob) > max(a1, oa) for oa, ob in cue_overlaps)
            or any(a1 < cp < b2 for cp in change_points)
            or any(pa - 0.05 <= a1 and b2 <= pb + 0.05 for pa, pb, _ in rival_raw_parents)
        )

    if len(refined) >= 2 and target_parent_turns:
        refined.sort(key=lambda item: (item.start, item.end))
        gap_candidates: list[list[tuple[float, float]]] = []
        for gi in range(len(refined) - 1):
            l_c, r_c = refined[gi], refined[gi + 1]
            ga1, gb1, ga2, gb2 = float(l_c.start), float(l_c.end), float(r_c.start), float(r_c.end)
            ggap = ga2 - gb1
            if not (touching_gap < ggap <= monologue_gap_limit and gb2 - ga1 <= effective_max_seconds):
                continue
            if not any(pa - 0.05 <= ga1 and gb2 <= pb + 0.05 for pa, pb in target_parent_turns):
                continue
            if gap_healing_blocked(ga1, gb2):
                continue
            spans = [(gb1, ga2), (ga1, gb2)]
            if ggap >= 0.80:
                gmid = (gb1 + ga2) * 0.5
                spans.extend((ha, hb) for ha, hb in ((gb1, gmid), (gmid, ga2)) if hb - ha >= 0.35)
            gap_candidates.append(spans)
        if gap_candidates:
            gap_measure_spans = [span for spans in gap_candidates for span in spans]
            prefetch_measure_spans(gap_measure_spans)
            if char_cent is not None:
                gap_anime_spans = []
                for spans in gap_candidates:
                    gap_m = measure_span(*spans[0])
                    if gap_m.get("voiced") and not gap_m.get("excl"):
                        gap_anime_spans.extend(spans)
                prefetch_anime_spans(gap_anime_spans)
        acf = ac_floor if ac_floor is not None else 0.32
        avf = av_floor if av_floor is not None else 0.26
        idx_heal = 0
        while idx_heal + 1 < len(refined):
            left, right = refined[idx_heal], refined[idx_heal + 1]
            a1, b1 = float(left.start), float(left.end)
            a2, b2 = float(right.start), float(right.end)
            gap = a2 - b1
            if not (touching_gap < gap <= monologue_gap_limit and b2 - a1 <= effective_max_seconds):
                idx_heal += 1
                continue
            if not any(pa - 0.05 <= a1 and b2 <= pb + 0.05 for pa, pb in target_parent_turns):
                idx_heal += 1
                continue
            if gap_healing_blocked(a1, b2):
                idx_heal += 1
                continue
            gap_m = measure_span(b1, a2)
            if not gap_m.get("voiced") or gap_m.get("excl"):
                idx_heal += 1
                continue
            if eval_subspan(b1, a2, body_a=a1, body_b=b1, clip_abuts_block=False, in_overhang=True).get("impostor"):
                idx_heal += 1
                continue
            gap_dual_ok = gap_m["p"] >= p_floor and gap_m["s"] >= s_floor
            gap_anime_ok = False
            if not gap_dual_ok and char_cent is not None:
                g_ac, g_av, g_ac_neg, g_av_neg = measure_anime(b1, a2)
                gap_anime_ok = (
                    g_ac >= acf + 0.08
                    and g_av >= avf + 0.06
                    and (not neg_char_cents or g_ac - g_ac_neg >= 0.10)
                    and (not neg_va_cents or g_av - g_av_neg >= 0.10)
                    and max(gap_m["p"], gap_m["s"]) >= max(p_floor, s_floor)
                    and min(gap_m["p"], gap_m["s"]) >= min(p_floor, s_floor) - 0.05
                )
            if not (gap_dual_ok or gap_anime_ok):
                idx_heal += 1
                continue
            half_ok = True
            if gap >= 0.80:
                mid = (b1 + a2) * 0.5
                for ha, hb in ((b1, mid), (mid, a2)):
                    if hb - ha < 0.35:
                        continue
                    hm = measure_span(ha, hb)
                    if hm.get("excl"):
                        half_ok = False
                        break
                    if hb - ha >= 0.52 and eval_subspan(
                        ha, hb, body_a=a1, body_b=b1, clip_abuts_block=False, in_overhang=True
                    ).get("impostor"):
                        half_ok = False
                        break
                    if char_cent is not None and neg_char_cents:
                        h_ac, h_av, h_ac_neg, h_av_neg = measure_anime(ha, hb)
                        if h_ac_neg - h_ac >= 0.07 and h_av_neg - h_av >= 0.07:
                            half_ok = False
                            break
            if not half_ok:
                idx_heal += 1
                continue
            full_m = measure_span(a1, b2)
            full_ok = bool(
                full_m.get("voiced")
                and not full_m.get("excl")
                and full_m["p"] >= p_floor + 0.05
                and full_m["s"] >= s_floor + 0.05
            )
            if full_ok and char_cent is not None:
                f_ac, f_av, _, _ = measure_anime(a1, b2)
                full_ok = f_ac >= acf + 0.05 and f_av >= avf + 0.05
            if not full_ok:
                idx_heal += 1
                continue
            sub = waveform[max(0, round(a1 * 16000)) : min(len(waveform), round(b2 * 16000))]
            fresh = verifier.verify_waveform(sub, profile, threshold=threshold, duration=b2 - a1)
            if not _extension_accepted(fresh):
                idx_heal += 1
                continue
            _merge_verified_parts(left, right, fresh)
            left.diagnostics.setdefault("healed_monologue_gaps", []).append([round(b1, 4), round(a2, 4)])
            refinement_audit.append(
                {
                    "decision": "healed_monologue_gap",
                    "from": [[round(a1, 4), round(b1, 4)], [round(a2, 4), round(b2, 4)]],
                    "span": [round(a1, 4), round(b2, 4)],
                    "gap": [round(b1, 4), round(a2, 4)],
                }
            )
            del refined[idx_heal + 1]

    # 7b. Short quiet inter-clause pause healing (<=0.32s pause between adjacent short clauses <=5.5s combined)
    if len(refined) >= 2:
        def short_gap_rms(b1: float, a2: float) -> float:
            gap_seg = wave_np[max(0, round(b1 * 16000)) : min(len(wave_np), round(a2 * 16000))]
            return float(np.sqrt(np.mean(gap_seg * gap_seg) + 1e-12)) if len(gap_seg) > 0 else 0.0

        refined.sort(key=lambda item: (item.start, item.end))
        short_heal_max_seconds = min(5.5, effective_max_seconds)
        short_gap_spans: list[tuple[float, float]] = []
        for gi in range(len(refined) - 1):
            l_c, r_c = refined[gi], refined[gi + 1]
            ga1, gb1, ga2, gb2 = float(l_c.start), float(l_c.end), float(r_c.start), float(r_c.end)
            ggap = ga2 - gb1
            if (
                touching_gap < ggap <= short_pause_limit
                and (gb1 - ga1) <= 3.0
                and (gb2 - ga2) <= 3.0
                and gb2 - ga1 <= short_heal_max_seconds
                and not gap_healing_blocked(ga1, gb2)
                and short_gap_rms(gb1, ga2) < 0.015
            ):
                short_gap_spans.append((ga1, gb2))
        if short_gap_spans:
            prefetch_measure_spans(short_gap_spans)
            if char_cent is not None:
                short_anime_spans = []
                for ga1, gb2 in short_gap_spans:
                    full_m = measure_span(ga1, gb2)
                    if full_m.get("voiced") and not full_m.get("excl"):
                        short_anime_spans.append((ga1, gb2))
                prefetch_anime_spans(short_anime_spans)
        acf = ac_floor if ac_floor is not None else 0.32
        avf = av_floor if av_floor is not None else 0.26
        idx_heal = 0
        while idx_heal + 1 < len(refined):
            left, right = refined[idx_heal], refined[idx_heal + 1]
            a1, b1 = float(left.start), float(left.end)
            a2, b2 = float(right.start), float(right.end)
            gap = a2 - b1
            if not (
                touching_gap < gap <= short_pause_limit
                and (b1 - a1) <= 3.0
                and (b2 - a2) <= 3.0
                and b2 - a1 <= short_heal_max_seconds
            ):
                idx_heal += 1
                continue
            if gap_healing_blocked(a1, b2):
                idx_heal += 1
                continue
            if short_gap_rms(b1, a2) >= 0.015:
                idx_heal += 1
                continue
            full_m = measure_span(a1, b2)
            full_ok = bool(
                full_m.get("voiced")
                and not full_m.get("excl")
                and full_m["p"] >= p_floor + 0.05
                and full_m["s"] >= s_floor + 0.05
            )
            if full_ok and char_cent is not None:
                f_ac, f_av, _, _ = measure_anime(a1, b2)
                full_ok = f_ac >= acf + 0.05 and f_av >= avf + 0.05
            if not full_ok:
                idx_heal += 1
                continue
            sub = waveform[max(0, round(a1 * 16000)) : min(len(waveform), round(b2 * 16000))]
            fresh = verifier.verify_waveform(sub, profile, threshold=threshold, duration=b2 - a1)
            if not _extension_accepted(fresh):
                idx_heal += 1
                continue
            _merge_verified_parts(left, right, fresh)
            left.diagnostics.setdefault("healed_short_pause_gaps", []).append([round(b1, 4), round(a2, 4)])
            refinement_audit.append(
                {
                    "decision": "healed_short_pause_gap",
                    "from": [[round(a1, 4), round(b1, 4)], [round(a2, 4), round(b2, 4)]],
                    "span": [round(a1, 4), round(b2, 4)],
                    "gap": [round(b1, 4), round(a2, 4)],
                }
            )
            del refined[idx_heal + 1]

    # 8. Enforce configured min_output_seconds AFTER restoration and monologue healing
    effective_min_output = max(0.35, float(min_output_seconds))
    kept_after_min: list[CandidateSentence] = []
    for cand in refined:
        if (float(cand.end) - float(cand.start)) + 1e-6 < effective_min_output:
            cand.accepted = False
            cand.reject_reason = "说话回合过短"
            if rejected is not None and not any(old is cand for old in rejected):
                rejected.append(cand)
            refinement_audit.append(
                {
                    "span": [round(float(cand.start), 4), round(float(cand.end), 4)],
                    "decision": "rejected_below_min_output_seconds",
                }
            )
            continue
        kept_after_min.append(cand)
    refined = kept_after_min

    # 9. Hydrate exact primary metrics on unchanged clips for accurate Gold/Silver/Review QC
    pending_hydrate = [cand for cand in refined if id(cand) not in freshly_verified_ids]
    if pending_hydrate and can_fast_embed and getattr(profile.primary, "embeddings", None) is not None:
        window_size = int(1.8 * 16000)
        hop_samples = int(0.9 * 16000)
        wave_batch: list[torch.Tensor] = []
        hydrate_plan: list[tuple[CandidateSentence, int, list[int]]] = []
        for cand in pending_hydrate:
            ca, cb = float(cand.start), float(cand.end)
            sub = waveform[max(0, round(ca * 16000)) : min(len(waveform), round(cb * 16000))]
            if sub.numel() <= 0:
                continue
            whole_idx = len(wave_batch)
            wave_batch.append(sub)
            if sub.numel() <= window_size:
                win_indices = [whole_idx]
            else:
                starts = list(range(0, max(1, sub.numel() - window_size + 1), hop_samples))
                last = sub.numel() - window_size
                if not starts or starts[-1] != last:
                    starts.append(last)
                win_indices = []
                for w_st in starts:
                    part = sub[w_st : w_st + window_size]
                    rms_w = torch.sqrt(torch.mean(part.square()) + 1e-12)
                    if float(20.0 * torch.log10(rms_w + 1e-12)) > -48.0:
                        win_indices.append(len(wave_batch))
                        wave_batch.append(part)
                if not win_indices:
                    win_indices = [whole_idx]
            hydrate_plan.append((cand, whole_idx, win_indices))
        if hydrate_plan:
            embs = torch.as_tensor(
                verifier.primary._embeddings_from_waveforms(wave_batch),
                dtype=torch.float32,
            )
            centroid_t = torch.as_tensor(profile.primary.centroid, dtype=torch.float32)
            ref_embs_t = torch.as_tensor(profile.primary.embeddings, dtype=torch.float32)
            for cand, whole_idx, win_indices in hydrate_plan:
                whole_emb = embs[whole_idx]
                score_w = float(whole_emb @ centroid_t)
                ref_scores_t = ref_embs_t @ whole_emb
                vote_ratio_w = float((ref_scores_t >= threshold - 0.10).float().mean())
                win_tensor = torch.tensor(
                    [float(embs[wi] @ centroid_t) for wi in win_indices],
                    dtype=torch.float32,
                )
                cand.speaker_score = round(score_w, 5)
                cand.window_min_score = round(float(win_tensor.min()), 5)
                cand.window_p20_score = round(float(torch.quantile(win_tensor, 0.20)), 5)
                cand.speaker_vote_ratio = round(vote_ratio_w, 5)
                cand.window_vote_ratio = round(float((win_tensor >= threshold - 0.12).float().mean()), 5)
                cand.speaker_threshold = round(threshold, 5)
    elif pending_hydrate and hasattr(verifier, "verify_waveform"):
        for cand in pending_hydrate:
            ca, cb = float(cand.start), float(cand.end)
            sub = waveform[max(0, round(ca * 16000)) : min(len(waveform), round(cb * 16000))]
            if sub.numel() <= 0:
                continue
            fresh = verifier.verify_waveform(sub, profile, threshold=threshold, duration=cb - ca)
            if (
                fresh is not None
                and getattr(fresh, "primary", None) is not None
                and hasattr(fresh.primary, "vote_ratio")
            ):
                _apply_fresh_metrics(cand, ca, cb, fresh)

    # 9b. Recover mechanically cropped speech only after hydrating the original
    # identity score. All neighbours share the same pre-snap gap midpoints.
    all_report_spans = sorted({
        span
        for rep in reports if rep
        for cluster in rep.get("clusters") or ()
        for member in cluster.get("members") or ()
        if (span := _span_pair(member.get("span"))) is not None
    })
    refined.sort(key=lambda item: (item.start, item.end))
    snap_bounds = [(float(c.start), float(c.end)) for c in refined]
    snap_blocks = [*blocks, *cue_overlaps]
    acf = ac_floor if ac_floor is not None else 0.32
    avf = av_floor if av_floor is not None else 0.26

    def _cropped_edge_info(cand: CandidateSentence) -> tuple[float | None, float | None]:
        """A natural edge on either track vetoes snapping. Never undo an impostor trim."""
        a, b = float(cand.start), float(cand.end)
        diag = cand.diagnostics or {}
        left_trimmed = _trimmed_edge(cand, "trim_left")
        right_trimmed = id(cand) in inherited_right_trims or _trimmed_edge(cand, "trim_right")
        if left_trimmed and right_trimmed:
            return None, None
        raw_parts = (diag.get("timeline_union") or {}).get("parts")
        parts = []
        if isinstance(raw_parts, list):
            for part in raw_parts:
                if not isinstance(part, dict):
                    continue
                span = _span_pair(part.get("span"))
                if span is not None:
                    selection = part.get("selection")
                    parts.append((*span, selection if isinstance(selection, dict) else {}))
        if not parts:
            parts = [(a, b, diag)]

        legacy_bounds = None

        def part_bound(sel: dict, left: bool) -> float | None:
            nonlocal legacy_bounds
            key = "cropped_left" if left else "cropped_right"
            side = 0 if left else 1
            fallback = 0.0 if left else audio_duration
            ts = sel.get("timeline_selection")
            if isinstance(ts, dict) and key in ts:
                if not ts[key]:
                    return None
                parent = _span_pair(ts.get("source_parent_span"))
                return parent[side] if parent else fallback
            if sel.get("cluster_cropped"):
                parent = _span_pair(sel.get("cluster_parent_span"))
                if parent and (a > parent[0] + 0.02 if left else b < parent[1] - 0.02):
                    return parent[side]
                return None
            if sel.get("cluster_span_synthesized"):
                return fallback
            if isinstance(ts, dict) and ts.get("method") == "continuous_decoder":
                if legacy_bounds is None:
                    legacy_bounds = cropped_parent_bounds(a, b, all_report_spans)
                return legacy_bounds[side]
            return None

        lows = [part_bound(sel, True) for pa, pb, sel in parts if pa <= a + 0.02 and pb > a]
        highs = [part_bound(sel, False) for pa, pb, sel in parts if pb >= b - 0.02 and pa < b]
        low = max(lows) if lows and None not in lows and not left_trimmed else None
        high = min(highs) if highs and None not in highs and not right_trimmed else None
        return low, high

    def _outward_probe_ok(pa: float, pb: float) -> bool:
        pm = measure_span(pa, pb)
        if not pm.get("voiced") or pm.get("excl"):
            return False
        has_support = pm.get("p", 0.0) >= p_floor - 0.12 or pm.get("s", 0.0) >= s_floor - 0.10
        if char_cent is not None:
            p_ac, p_av, p_ac_neg, p_av_neg = measure_anime(pa, pb)
            if (neg_char_cents and p_ac_neg - p_ac >= 0.07 and p_av_neg - p_av >= 0.07
                    and max(p_ac_neg, p_av_neg) >= 0.25):
                return False
            has_support = has_support or max(p_ac, p_av) >= min(acf, avf) - 0.05
        return has_support

    def _snap_cropped_candidate(idx: int, cand: CandidateSentence) -> None:
        parent_low, parent_high = _cropped_edge_info(cand)
        if parent_low is None and parent_high is None:
            return
        orig_a, orig_b = snap_bounds[idx]
        orig_score = float(cand.speaker_score or 0.0)
        hard_low = max(0.0, parent_low, orig_a - 0.35) if parent_low is not None else orig_a
        hard_high = min(audio_duration, parent_high, orig_b + 0.35) if parent_high is not None else orig_b
        if idx:
            hard_low = max(hard_low, (snap_bounds[idx - 1][1] + orig_a) * 0.5)
        if idx + 1 < len(snap_bounds):
            hard_high = min(hard_high, (orig_b + snap_bounds[idx + 1][0]) * 0.5)
        for ba, bb in snap_blocks:
            if bb <= orig_a + 1e-4:
                hard_low = max(hard_low, bb)
            elif ba >= orig_b - 1e-4:
                hard_high = min(hard_high, ba)
            else:
                if ba <= orig_a:
                    hard_low = orig_a
                if bb >= orig_b:
                    hard_high = orig_b
        for cp in change_points:
            if cp <= orig_a + 1e-4:
                hard_low = max(hard_low, cp)
            if cp >= orig_b - 1e-4:
                hard_high = min(hard_high, cp)
        for sa, sb in all_report_spans:
            if sb <= orig_a + 0.02 and sa < orig_a - 0.02:
                hard_low = max(hard_low, sb)
            if sa >= orig_b - 0.02 and sb > orig_b + 0.02:
                hard_high = min(hard_high, sa)
        own_actors = {actor for ca, cb, actor in actor_cues if ca < orig_b and cb > orig_a}
        if own_actors:
            for ca, cb, actor in actor_cues:
                if actor not in own_actors:
                    if cb <= orig_a + 0.02:
                        hard_low = max(hard_low, cb)
                    if ca >= orig_b - 0.02:
                        hard_high = min(hard_high, ca)
        hard_low, hard_high = min(orig_a, hard_low), max(orig_b, hard_high)

        def within_bounds(pa: float, pb: float) -> bool:
            if not (hard_low <= pa < pb <= hard_high
                    and effective_min_output - 1e-6 <= pb - pa <= effective_max_seconds + 1e-6):
                return False
            if any(pa < cp < pb for cp in change_points):
                return False
            # Only newly included samples can introduce a blocked overlap.
            if any(min(orig_a, bb) > max(pa, ba) or min(pb, bb) > max(orig_b, ba)
                   for ba, bb in snap_blocks):
                return False
            return not own_actors or not any(
                actor not in own_actors and ca < pb and cb > pa for ca, cb, actor in actor_cues
            )

        def _verify_snap(pa: float, pb: float, *, is_outward: bool, trims_impostor: bool):
            if not within_bounds(pa, pb):
                return None
            sub = waveform[max(0, round(pa * 16000)) : min(len(waveform), round(pb * 16000))]
            fresh = verifier.verify_waveform(sub, profile, threshold=threshold, duration=pb - pa)
            if fresh is None or getattr(fresh, "primary", None) is None:
                return None
            reason = _trim_rejection(fresh)
            if reason:
                if rejected is not None and (pa > orig_a or pb < orig_b):
                    rejected.append(CandidateSentence(
                        pa, pb, "", accepted=False, reject_reason=reason,
                        diagnostics={"cropped_boundary_snap": {"from": [orig_a, orig_b], "to": [pa, pb]}},
                    ))
                return None
            score = float(fresh.primary.score)
            if (is_outward or trims_impostor) and math.isfinite(orig_score) and orig_score > 0:
                max_drop = 0.03 if trims_impostor else 0.05
                if score < orig_score - max_drop:
                    return None
            return fresh

        def propose(edge: float, direction: int, limit: float) -> tuple[float, str, str]:
            point, mode = find_outward_speech_valley(
                wave_np, edge, direction, body_start=orig_a, body_end=orig_b, hard_limit=limit,
                max_shift=0.35, min_quiet_seconds=0.02, pad_seconds=0.03,
            )
            if mode == "no_valley" and (limit - edge) * direction <= 1e-6:
                return edge, mode, "fence_blocked"
            if mode == "outward_valley" and (point - edge) * direction > 0.005:
                if direction < 0:
                    probe = (point, min(orig_b, max(orig_a, point + 0.45)))
                else:
                    probe = (max(orig_a, min(orig_b, point - 0.45)), point)
                if not _outward_probe_ok(*probe):
                    return edge, "no_valley", "probe_rejected"
            return point, mode, mode

        prop_a, left_mode, left_reason = (
            propose(orig_a, -1, hard_low) if parent_low is not None else (orig_a, "unchanged", "not_cropped")
        )
        prop_b, right_mode, right_reason = (
            propose(orig_b, 1, hard_high) if parent_high is not None else (orig_b, "unchanged", "not_cropped")
        )

        def impostor_valley(edge: float, direction: int, reason: str) -> float | None:
            if reason != "probe_rejected":
                return None
            # A brief dip inside an impostor can precede the first sustained pause.
            if direction > 0:
                limit = min(orig_b - effective_min_output, orig_a + 0.65)
            else:
                limit = max(orig_a + effective_min_output, orig_b - 0.65)
            ext, ext_mode = find_outward_speech_valley(
                wave_np, edge, direction, body_start=orig_a, body_end=orig_b, hard_limit=limit,
                max_shift=0.65, min_quiet_seconds=0.04, pad_seconds=0.015,
            )
            removed = (ext - edge) * direction
            if ext_mode != "outward_valley" or removed <= 0.05 or (ext - limit) * direction > 1e-6:
                return None
            if direction > 0:
                probe = (orig_a, ext if removed >= 0.35 else min(orig_b, orig_a + 0.45))
            else:
                probe = (ext if removed >= 0.35 else max(orig_a, orig_b - 0.45), orig_b)
            return None if _outward_probe_ok(*probe) else ext

        def inward_options(
            edge: float, mode: str, extended: float | None, standard: float,
        ) -> list[tuple[float, str]]:
            options = []
            if extended is not None:
                options.append((extended, "inward_impostor_valley"))
            if mode in ("no_valley", "outward_valley") and abs(standard - edge) > 0.005:
                # Never retry the same audio under the weaker standard guard.
                if extended is None or round(standard * 16000) != round(extended * 16000):
                    options.append((standard, "inward_valley"))
            else:
                options.append((edge, "unchanged"))
            return options

        def variants():
            # Carry the mode with each coordinate so mixed inward/outward
            # proposals use the strictest applicable identity guard.
            modes = (left_mode, right_mode)
            out_left = left_mode if prop_a != orig_a else "unchanged"
            out_right = right_mode if prop_b != orig_b else "unchanged"
            if "no_valley" not in modes:
                yield prop_a, prop_b, out_left, out_right
                if "outward_valley" not in modes:
                    return
                if prop_a < orig_a and prop_b > orig_b:
                    if left_mode == "outward_valley":
                        yield prop_a, orig_b, out_left, "unchanged"
                    if right_mode == "outward_valley":
                        yield orig_a, prop_b, "unchanged", out_right
            ext_a = impostor_valley(orig_a, 1, left_reason)
            ext_b = impostor_valley(orig_b, -1, right_reason)
            std_a, std_b = snap_crop_boundaries_to_valley(
                wave_np, orig_a, orig_b, max_shift=0.18, pad_seconds=0.03, hard_bounds=(orig_a, orig_b),
            )
            left_options = inward_options(orig_a, left_mode, ext_a, std_a)
            right_options = inward_options(orig_b, right_mode, ext_b, std_b)
            # Try both sustained cuts first, then one at a time, then the
            # standard pair. A successful outward proposal stays eligible.
            for in_a, in_left in left_options:
                for in_b, in_right in right_options:
                    if left_mode == "no_valley" and prop_b != orig_b:
                        yield in_a, prop_b, in_left, out_right
                    if right_mode == "no_valley" and prop_a != orig_a:
                        yield prop_a, in_b, out_left, in_right
                    if max(abs(in_a - orig_a), abs(in_b - orig_b)) > 1e-4:
                        yield in_a, in_b, in_left, in_right

        rejected_left = rejected_right = False
        applied_left = applied_right = "unchanged"
        verified = False
        for final_a, final_b, final_left, final_right in variants():
            if (final_a, final_b) == (orig_a, orig_b):
                continue
            if (final_left in ("unchanged", "already_quiet") and final_right in ("unchanged", "already_quiet")
                    and max(abs(final_a - orig_a), abs(final_b - orig_b)) <= 0.005 + 1e-12):
                if within_bounds(final_a, final_b):
                    _set_candidate_span(cand, final_a, final_b)
                    applied_left, applied_right = final_left, final_right
                    break
            else:
                fresh = _verify_snap(
                    final_a, final_b, is_outward=final_a < orig_a or final_b > orig_b,
                    trims_impostor="inward_impostor_valley" in (final_left, final_right),
                )
                if fresh is not None:
                    _apply_fresh_metrics(cand, final_a, final_b, fresh)
                    applied_left, applied_right = final_left, final_right
                    verified = True
                    break
            rejected_left |= final_a != orig_a
            rejected_right |= final_b != orig_b

        snap = {
            "from": [round(orig_a, 4), round(orig_b, 4)],
            "to": [round(float(cand.start), 4), round(float(cand.end), 4)],
            "left_mode": applied_left,
            "right_mode": applied_right,
            "left_reason": "verify_rejected" if rejected_left and applied_left == "unchanged" else left_reason,
            "right_reason": "verify_rejected" if rejected_right and applied_right == "unchanged" else right_reason,
        }
        cand.diagnostics["cropped_boundary_snap"] = snap
        if verified:
            refinement_audit.append({"decision": "snapped_cropped_boundaries", "span": snap["to"], **snap})

    for idx, cand in enumerate(refined):
        _snap_cropped_candidate(idx, cand)

    # 10. A change point alone can be a false alarm. Recheck the entire
    # proposed utterance, including the gap, at every link in a touching run.
    def verify_touching(left: CandidateSentence, right: CandidateSentence) -> bool:
        a, b = float(left.start), float(right.end)
        if not (left.accepted and right.accepted and 0.0 <= right.start - left.end <= touching_gap
                and 0.0 < b - a <= min(20.0, float(max_sentence_seconds))):
            return False
        if any(start < b and end > a for start, end in blocks):
            return False
        if actor_conflict(a, b):
            return False
        sub = waveform[max(0, round(a * 16000)):min(len(waveform), round(b * 16000))]
        fresh = verifier.verify_waveform(sub, profile, threshold=threshold, duration=b - a)
        audit = {}
        if not _extension_accepted(fresh, audit):
            return False
        scores = (float(left.speaker_score), float(right.speaker_score))
        score = float(fresh.primary.score)
        if not np.isfinite((*scores, score)).all() or score < min(scores) - 0.05:
            return False

        parts = [[a, float(left.end)], [float(right.start), b]]
        conflict = _touching_conflict(left, right, wave_np, measure_span, prefetch_measure_spans, p_floor, s_floor)
        if conflict:
            reason, windows = conflict
            detail = {
                "decision": "rejected_touching_merge", "reason": reason, "from": parts,
                "speaker_score": score, "windows": windows, "floors": [p_floor, s_floor],
            }
            refinement_audit.append(detail)
            for turn in (left, right):
                turn.diagnostics.setdefault("touching_merge_rejections", []).append(detail)
            return False
        left.diagnostics.setdefault("merged_touching_parts", [parts[0]]).append(parts[1])
        _merge_verified_parts(left, right, fresh)
        union = left.diagnostics.get("timeline_union")
        if isinstance(union, dict):
            union["additional_validation"] = "touching_whole_waveform"
        refinement_audit.append({
            "decision": "merged_touching_parts", "from": parts, "span": [a, b],
            "part_scores": list(scores), "speaker_score": left.speaker_score,
            "speaker_threshold": left.speaker_threshold, "exclusion_audit": audit,
        })
        return True

    joined: list[CandidateSentence] = []
    for candidate in sorted(refined, key=lambda item: (item.start, item.end)):
        if not joined or not verify_touching(joined[-1], candidate):
            joined.append(candidate)
    return joined, refinement_audit
