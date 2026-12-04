"""Exact sentence evidence, separated from timing-only cut proposals."""
from __future__ import annotations


def positive_conflict(rows, start, end, change_points=()):
    """Only an observation wholly inside a proposal can localize its impostor.

    Pooled scores belong to their measured interval. An overlapping mixed
    parent (or a window crossing the boundary) cannot say which side contains
    another voice; the proposal still needs its own exact acoustic check.
    """
    if any(start < point < end for point in change_points):
        return True
    for row in rows:
        a, b = row.get('span', (0., 0.))
        if b <= a or a < start or b > end:
            continue
        evidence = row.get('identity_evidence') or {}
        if (row.get('micro_state') == 'other' or row.get('hard_veto')
                or row.get('confirmed_speaker_change') or row.get('exclusion_conflict')
                or evidence.get('exclusion_evidence', {}).get('conflict')
                or evidence.get('same_va', {}).get('conflict')
                or evidence.get('vocal_geometry', {}).get('extreme_conflict')):
            return True
    return False


def _has_voiced_interior_collapse(rows, start, end) -> bool:
    """Detect a sustained voiced impostor dip strictly inside a longer turn."""
    micros = []
    for r in rows:
        if r.get('scale') != 'micro':
            continue
        sp = r.get('span') or (0.0, 0.0)
        if not isinstance(sp, (list, tuple)) or len(sp) != 2:
            continue
        ra, rb = float(sp[0]), float(sp[1])
        if (end - start) - (rb - ra) >= 0.05 and start - 1e-3 <= ra < rb <= end + 1e-3:
            micros.append((ra, rb, r))
    if len(micros) < 4:
        return False
    micros.sort(key=lambda item: (item[0], item[1]))
    run: list[tuple[float, float]] = []
    for ra, rb, r in micros:
        rel_e = r.get('relative_energy')
        voiced_rel = True if rel_e is None else float(rel_e) >= 0.45
        p_sc = r.get('primary')
        s_sc = r.get('secondary')
        ac = r.get('anime_char_score')
        av = r.get('anime_va_score')
        anime_low = True if (ac is None or av is None) else (float(ac) < 0.25 and float(av) < 0.15)
        is_collapse = (
            not r.get('accepted')
            and voiced_rel
            and s_sc is not None and float(s_sc) <= 0.10
            and p_sc is not None and float(p_sc) <= 0.35
            and anime_low
        )
        if is_collapse:
            run.append((ra, rb))
            if len(run) >= 4:
                run_start, run_end = run[0][0], run[-1][1]
                if (
                    run_end - run_start >= 0.75
                    and run_start >= start + 0.50
                    and run_end <= end - 0.50
                ):
                    return True
        else:
            run.clear()
    return False


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def has_strong_meso_consensus(local_parts) -> bool:
    """Return True if at least one sub-turn meso window has unanimous 5-model consensus."""
    for r in local_parts or ():
        if not isinstance(r, dict):
            continue
        sp = r.get('span')
        if r.get('scale') == 'meso':
            pass
        elif (not r.get('scale')
              and isinstance(sp, (list, tuple))
              and len(sp) == 2
              and 1.20 <= float(sp[1]) - float(sp[0]) <= 1.85):
            pass
        else:
            continue
        ie = r.get('identity_evidence') or {}
        if (r.get('exclusion_conflict')
                or (ie.get('exclusion_evidence') or {}).get('conflict')
                or (ie.get('same_va') or {}).get('conflict')
                or (ie.get('vocal_geometry') or {}).get('extreme_conflict')):
            continue
        cm_p, cm_s = r.get('cm_p'), r.get('cm_s')
        if not (_is_finite_number(cm_p) and _is_finite_number(cm_s)):
            continue
        if float(cm_p) < 0.05 or float(cm_s) < 0.05:
            continue
        primary, secondary = r.get('primary'), r.get('secondary')
        if not (_is_finite_number(primary) and _is_finite_number(secondary)):
            continue
        if float(primary) < 0.58 or float(secondary) < 0.62:
            continue
        ac, av = r.get('anime_char_score'), r.get('anime_va_score')
        if _is_finite_number(ac) and _is_finite_number(av):
            if float(ac) < 0.45 or float(av) < 0.40:
                continue
        tertiary = r.get('tertiary') if r.get('tertiary') is not None else r.get('tertiary_score')
        if _is_finite_number(tertiary) and float(tertiary) < 0.88:
            continue
        return True
    return False


def whole_sentence_evidence(rows, start, end, *, blocked=(), change_points=()):
    """Uncertain phonemes abstain; any positive impostor evidence wins."""
    if any(min(end, b) > max(start, a) for a, b in blocked):
        return None
    if positive_conflict(rows, start, end, change_points):
        return None
    if _has_voiced_interior_collapse(rows, start, end):
        return None
    local_parts = []
    for r in rows:
        if r.get('scale') not in ('micro', 'meso') or 'accepted' not in r:
            continue
        sp = r.get('span') or (0.0, 0.0)
        ra, rb = float(sp[0]), float(sp[1])
        if (end - start) - (rb - ra) >= 0.05 and start - 1e-3 <= ra < rb <= end + 1e-3:
            local_parts.append(r)
    has_subturn_meso = any(r.get('scale') == 'meso' for r in local_parts)
    no_dry_local_support = (
        has_subturn_meso
        and not any(r.get('accepted') for r in local_parts)
    )
    strong_meso_consensus = has_strong_meso_consensus(local_parts) if no_dry_local_support else False
    for row in rows:
        raw = row.get('raw_identity_audit') or {}
        raw_sp = raw.get('span') or (0.0, 0.0)
        raw_verified = (raw.get('passed') is True
                        and len(raw_sp) == 2
                        and abs(float(raw_sp[0]) - start) <= 1e-3
                        and abs(float(raw_sp[1]) - end) <= 1e-3
                        and raw.get('exclusion_checked') is True
                        and raw.get('competitors_checked') is True)
        if no_dry_local_support and not raw_verified and not (
            row.get('formal_whole_verified') is True and strong_meso_consensus
        ):
            continue
        row_sp = row.get('span') or (0.0, 0.0)
        if (row.get('scale') == 'whole'
                and len(row_sp) == 2
                and abs(float(row_sp[0]) - start) <= 1e-3
                and abs(float(row_sp[1]) - end) <= 1e-3
                and row.get('accepted') is True
                and (row.get('formal_whole_verified') is True or raw_verified
                     or (row.get('identity_evidence', {}).get('accepted') is True
                         and row.get('exclusion_margins_passed') is True))):
            # formal_whole_verified is installed only after this exact full
            # audio passed dual identity AND formal excluded-role review.
            # Statistical ambiguity cannot erase it; positive conflicts above
            # remain authoritative, including those inside a protected tail.
            # A calibrated manifold certificate likewise already establishes
            # exclusion and competitor separation in its own evidence space.
            return row
    return None


def exact_certificate(candidate):
    """A flag, copied parent audit, or union of parts is not a new certificate."""
    from .nextgen.cluster_gate import HARD_VETOES
    d = candidate.diagnostics
    if d.get('review_only') or any(d.get(k) for k in (*HARD_VETOES, 'pitch_register_mismatch')):
        return None
    audit = d.get('acoustic_identity_audit') or {}
    local = d.get('local_identity_audit') or {}
    if (local.get('method') == 'subtitle_acoustic_completion' and local.get('passed') is True
            and local.get('span') == [candidate.start,candidate.end]
            and local.get('source_span') in (None, [candidate.start,candidate.end])
            and [candidate.start,candidate.end] in local.get('verified_spans', ())):
        return dict(local, authority='subtitle_acoustic')
    if (audit.get('passed') is not True or audit.get('span') != [candidate.start, candidate.end]
            or audit.get('source_span') not in (None, [candidate.start, candidate.end])
            or audit.get('method') == 'certified_contiguous_union'):
        return None
    if ((d.get('cluster_identity') is True
            and d.get('identity_trajectory', {}).get('accepted') is True)
            or audit.get('authority') == 'multichannel'):
        exact = d.get('exact_multichannel_certificate') or {}
        if (exact.get('passed') is True and not exact.get('positive_conflict')
                and not exact.get('blocked') and exact.get('span') == [candidate.start,candidate.end]):
            return dict(audit, authority='multichannel')
    if audit.get('authority') in ('dual', 'wavlm', 'subtitle_acoustic'):
        return audit
    return None
