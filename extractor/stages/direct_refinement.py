"""Self-calibrated boundary purification, shard filtering, and complete-sentence restoration."""
from __future__ import annotations

from ..types import CandidateSentence


def _inter_utterance_pauses(wave_np, start: float, end: float, sr: int = 16000) -> list[float]:
    """Locate genuine inter-utterance pauses, ignoring brief plosive dips."""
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
    cuts: list[float] = []
    idx = 0
    while idx < len(quiet):
        if quiet[idx]:
            end_idx = idx
            while end_idx < len(quiet) and quiet[end_idx]:
                end_idx += 1
            if end_idx - idx >= 10:
                valley_idx = idx + int(np.argmin(rms[idx:end_idx]))
                cut_time = start + (valley_idx * hop + frame // 2) / sr
                if start + 0.52 <= cut_time <= end - 0.52:
                    cuts.append(round(cut_time, 4))
            idx = end_idx
        else:
            idx += 1
    return cuts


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
    rejected: list[CandidateSentence] | None = None,
    speaker_threshold: float = 0.68,
    min_output_seconds: float = 0.35,
    max_sentence_seconds: float = 15.0,
) -> tuple[list[CandidateSentence], list[dict]]:
    """Self-calibrated boundary purification, shard filtering, and complete-sentence restoration."""
    import numpy as np
    import torch
    from ..acoustic_qc import snap_crop_boundaries_to_valley
    from ..audio import load_mono
    from ..extraction_guards import subtitle_atomic_spans
    from ..nextgen.pyramid_batching import anime_batch
    from ..types import TimeSpan

    if not candidates or waveform is None or len(waveform) == 0:
        return candidates, []

    audio_duration = len(waveform) / 16000.0
    wave_np = waveform.detach().float().cpu().numpy()
    sec_profile = verifier._ensure_secondary(profile)
    anime_pair = verifier.anime_pair() if hasattr(verifier, "anime_pair") else None

    p_floor = float(getattr(getattr(profile, "primary", None), "reference_floor", 0.52) or 0.52)
    if sec_profile is not None and getattr(sec_profile, "reference_scores", None):
        s_floor = float(np.clip(np.quantile(sec_profile.reference_scores, 0.10) - 0.26, 0.48, 0.64))
    else:
        s_floor = float(getattr(getattr(profile, "secondary", None), "reference_floor", 0.48) or 0.48)
    ac_floor: float | None = None
    av_floor: float | None = None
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
    if anime_pair and kept_refs:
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
    change_points = sorted(
        {
            float(cp)
            for rep in reports
            if rep
            for cp in ((rep.get("diagnostics") or {}).get("confirmed_change_points") or ())
        }
    )

    # Pre-collect aligned speech cues & natural single-sentence envelopes once per episode
    speech_cues: list[tuple[float, float]] = []
    cue_overlaps: list[tuple[float, float]] = []
    if guide is not None and getattr(guide, "aligned", False) and getattr(guide, "cues", None):
        cue_overlaps = [(float(s.start), float(s.end)) for s in guide.overlapping_speech_spans()]
        for cue in guide.cues:
            if getattr(cue, "kind", "speech") != "speech":
                continue
            sp = guide.cue_span(cue)
            if sp is None:
                continue
            ca, cb = max(0.0, float(sp.start)), min(audio_duration, float(sp.end))
            if cb > ca:
                speech_cues.append((ca, cb))

    raw_envelopes: list[tuple[float, float]] = []
    for ca, cb in speech_cues:
        if 0.8 <= cb - ca <= 5.0 and not any(min(cb, ob) > max(ca, oa) for oa, ob in cue_overlaps):
            raw_envelopes.append((round(ca, 4), round(cb, 4)))
    for rep in reports:
        if not rep:
            continue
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

    # Pre-index rival raw-rescued parent turns & zero-local-support spans (live & slimmed report compatible)
    rival_raw_parents: list[tuple[float, float]] = []
    zero_local_spans: list[tuple[float, float]] = []
    for rep in reports:
        if not rep:
            continue
        diag = rep.get("diagnostics") or {}
        raw_rescued_set = {str(x) for x in (diag.get("raw_rescued_turns") or ())}
        clean_map = diag.get("turn_clean_spans") or {}
        lw_map = rep.get("local_windows") or {}
        trs_map = diag.get("turn_reference_scores") or {}
        for cl in rep.get("clusters") or ():
            if not cl.get("is_target") and int(cl.get("member_count") or 0) >= 3:
                for m in cl.get("members") or ():
                    m_idx = str(m.get("index"))
                    sp = m.get("span") or (0.0, 0.0)
                    if m_idx in raw_rescued_set and len(sp) == 2:
                        trs = trs_map.get(m_idx) or {}
                        if (
                            float(m.get("primary_cluster_score") or 0.0) - float(trs.get("primary") or 0.0) >= 0.08
                            and float(m.get("secondary_cluster_score") or 0.0) - float(trs.get("secondary") or 0.0) >= 0.08
                        ):
                            rival_raw_parents.append((float(sp[0]), float(sp[1])))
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
                if any((float(r["span"][1]) - float(r["span"][0])) >= 1.20 for r in subturn_r) and not any(
                    r.get("accepted") for r in subturn_r
                ):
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
            p = float(p_emb @ profile.primary.centroid)
            s = float(s_emb @ sec_profile.centroid)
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
        else:
            match = verifier.verify_waveform(sub, profile, threshold=speaker_threshold, duration=(s1 - s0) / 16000)
            p = float(match.primary.score)
            s = float(match.secondary.score) if match.secondary is not None else 0.0
            if exclusions and hasattr(verifier, "exclusion_audit"):
                try:
                    ex = verifier.exclusion_audit(match, profile, exclusions) or {}
                    excl = bool(ex.get("excluded_role_rejected"))
                except AttributeError:
                    excl = False
                p_neg = max(
                    (
                        float(match.primary.embedding @ e.primary.centroid)
                        for e in exclusions
                        if match.primary.embedding is not None
                        and hasattr(e, "primary")
                        and getattr(e.primary, "centroid", None) is not None
                    ),
                    default=-1.0,
                )

        res = {
            "voiced": True,
            "rms": rms,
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

    refined: list[CandidateSentence] = []
    refinement_audit: list[dict] = []
    threshold = max(
        speaker_threshold,
        float(getattr(getattr(profile, "primary", None), "suggested_threshold", 0.0) or 0.0),
    )
    all_orig_spans = [(float(c.start), float(c.end)) for c in candidates]
    effective_max_seconds = max(1.0, float(max_sentence_seconds))
    post_trim_min_seconds = max(0.35, min(0.50, float(min_output_seconds)))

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
        rival_cluster_hijack = False
        if any(pa - 0.05 <= a < b <= pb + 0.05 for pa, pb in rival_raw_parents):
            avf = av_floor if av_floor is not None else 0.26
            micro_waves = [
                waveform[max(0, round((a + 0.2 * k) * 16000)) : min(len(waveform), round((a + 0.2 * k + 0.5) * 16000))]
                for k in range(max(1, int((b - a - 0.45) / 0.2) + 1))
            ]
            micro_waves = [mw for mw in micro_waves if mw.numel() >= 5600]
            child_locally_supported = True
            if micro_waves and anime_pair is not None and va_cent is not None:
                m_aps = [x for x in anime_batch(anime_pair, micro_waves) if x is not None]
                max_m_av = max((float(x[1] @ va_cent) for x in m_aps), default=-1.0)
                child_locally_supported = max_m_av >= avf
            elif micro_waves and can_fast_embed:
                m_ps = (verifier.primary._embeddings_from_waveforms(micro_waves) @ profile.primary.centroid).tolist()
                m_ss = (verifier.secondary._embeddings_from_waveforms(micro_waves) @ sec_profile.centroid).tolist()
                child_locally_supported = min(m_ps) >= p_floor and min(m_ss) >= s_floor
            elif micro_waves:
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

        # 3. Cross-track overhang verification
        if len(raw_parts) > 1:
            for cut_a in sorted({round(x[0], 4) for x in raw_parts if x[0] - a >= 0.35}):
                if b - cut_a < 0.45:
                    continue
                info = eval_subspan(a, cut_a, body_a=cut_a, body_b=b, clip_abuts_block=abuts_block, in_overhang=True)
                if info.get("impostor"):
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

        # 5. Complete-sentence restoration: recover soft trailing/leading words inside a clean single-sentence envelope
        if not trimmed_left and not trimmed_right and 0.75 <= b - a <= min(3.5, effective_max_seconds):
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
            if trimmed_left or trimmed_right:
                excl_res = (
                    (verifier.exclusion_audit(fresh, profile, exclusions) or {})
                    if (exclusions and hasattr(verifier, "exclusion_audit"))
                    else {}
                )
                post_trim_drop = float(fresh.primary.score) < max(0.38, p_floor - 0.12)
                if excl_res.get("excluded_role_rejected") or post_trim_drop:
                    candidate.start = a
                    candidate.end = b
                    candidate.accepted = False
                    candidate.reject_reason = (
                        "裁切后命中排除角色" if excl_res.get("excluded_role_rejected") else "裁切后声纹支持不足"
                    )
                    candidate.diagnostics["direct_refinement"] = {"original_span": [orig_a, orig_b], "steps": steps}
                    if rejected is not None:
                        rejected.append(candidate)
                    refinement_audit.append({"span": [orig_a, orig_b], "decision": "rejected_post_trim_identity", "steps": steps})
                    continue
            candidate.start = a
            candidate.end = b
            candidate.speaker_score = round(float(fresh.primary.score), 5)
            candidate.window_min_score = round(float(fresh.primary.window_min_score), 5)
            candidate.window_p20_score = round(float(fresh.primary.window_p20_score), 5)
            candidate.speaker_vote_ratio = round(float(fresh.primary.vote_ratio), 5)
            candidate.window_vote_ratio = round(float(fresh.primary.window_vote_ratio), 5)
            candidate.speaker_threshold = round(threshold, 5)
            if getattr(fresh, "tier", None):
                candidate.diagnostics["speaker_tier"] = fresh.tier
            candidate.diagnostics["direct_refinement"] = {
                "original_span": [orig_a, orig_b],
                "refined_span": [a, b],
                "steps": steps,
            }
            if isinstance(candidate.diagnostics.get("timeline_union"), dict):
                candidate.diagnostics["timeline_union"]["span"] = [a, b]
            if isinstance(candidate.diagnostics.get("timeline_selection"), dict):
                candidate.diagnostics["timeline_selection"]["span"] = [a, b]
            decision_tag = "restored_complete_sentence" if restored and not (trimmed_left or trimmed_right) else "trimmed_boundary_impostor"
            refinement_audit.append(
                {"original_span": [orig_a, orig_b], "span": [a, b], "decision": decision_tag, "steps": steps}
            )

        refined.append(candidate)

    return refined, refinement_audit
