"""Independent acoustic/cue identity tracks sharing task-local media and engines."""
from dataclasses import replace
import re

import numpy as np

from ..types import TimeSpan, CandidateSentence
from ..sentence_policy import positive_conflict
from .s05_identity import ContinuousIdentityStage, IdentityOutput, certify_exact


def _trim_cue_dead_silence_edges(
    wave, a, b, *, sample_rate=16000, frame_seconds=0.02, min_gap_seconds=0.50,
    max_bleed_seconds=0.40, bleed_ratio=0.25, pad_seconds=0.08, min_body_seconds=0.45,
) -> tuple[float, float]:
    """Trim edge silence, including a short, faint tail isolated across the gap."""
    seg = wave[max(0, round(a * sample_rate)):min(len(wave), round(b * sample_rate))]
    step = max(1, round(sample_rate * frame_seconds))
    n_f = len(seg) // step
    if n_f < int(round((min_gap_seconds + min_body_seconds) / frame_seconds)) or not n_f:
        return a, b
    frames = seg[:n_f * step].reshape(n_f, step)
    rms = np.sqrt(np.mean(np.square(frames), axis=1))
    peak = float(rms.max())
    if peak < 1e-3:
        return a, b

    silent = rms < max(0.0015, peak * 0.02)
    # Each pair bounds a half-open run, including runs touching a cue boundary.
    edges = np.flatnonzero(np.diff(silent, prepend=False, append=False)).reshape(-1, 2)
    runs = edges[(edges[:, 1] - edges[:, 0]) * frame_seconds >= min_gap_seconds]
    if not len(runs):
        return a, b

    def faint(edge, body):
        return (edge.max() <= body.max() * bleed_ratio
                and np.sqrt(np.mean(edge ** 2)) <= np.sqrt(np.mean(body ** 2)) * bleed_ratio)

    new_a, new_b = a, b
    r0, r1 = runs[0]
    if (r0 * frame_seconds <= max_bleed_seconds and r1 < n_f
            and (n_f - r1) * frame_seconds >= min_body_seconds
            and (r0 == 0 or faint(rms[:r0], rms[r1:]))):
        cand_a = max(a, a + r1 * frame_seconds - pad_seconds)
        if b - cand_a >= min_body_seconds:
            new_a = round(cand_a * 100.0) / 100.0

    r0, r1 = runs[-1]
    if ((n_f - r1) * frame_seconds <= max_bleed_seconds and r0 > 0
            and r0 * frame_seconds >= min_body_seconds
            and a + r0 * frame_seconds >= new_a + min_body_seconds):
        # Only retained frames contribute to the trailing edge's reference level.
        first_body = (round((new_a - a) * sample_rate) + step - 1) // step
        if r1 == n_f or faint(rms[r1:], rms[first_body:r0]):
            cand_b = min(b, a + r0 * frame_seconds + pad_seconds)
            if cand_b - new_a >= min_body_seconds:
                new_b = round(cand_b * 100.0) / 100.0
    return new_a, new_b


def cue_units(guide, waveform, *, vad_tools=None, acoustic_vad=(), audit=None):
    """Timing proposals only; no text, actor name or score grants identity."""
    if guide is None or not guide.aligned:
        return []
    from ..acoustic_qc import snap_crop_boundaries_to_valley
    duration = len(waveform)/16000
    wave = waveform.detach().float().cpu().numpy()
    units, limits = [], {}
    trimmed_count = 0
    for cue in guide.cues:
        if cue.kind != 'speech':
            continue
        # Two dash-led dialogue rows are a multi-speaker caption, not one cue.
        if len(re.findall(r'(?:^|\n)\s*[-–—]\s*\S', cue.text)) > 1:
            continue
        span = guide.cue_span(cue)
        if span is None:
            continue
        a,b = max(0.,span.start), min(duration,span.end)
        if b-a < .35:
            continue
        bounds = (max(0.,a-.25),min(duration,b+.25))
        a,b = snap_crop_boundaries_to_valley(wave,a,b,max_shift=.25,pad_seconds=.04,
            hard_bounds=bounds)
        a = max(0.0, min(duration, round(a * 100.0) / 100.0))
        b = max(0.0, min(duration, round(b * 100.0) / 100.0))
        trimmed = _trim_cue_dead_silence_edges(wave, a, b)
        if trimmed != (a, b):
            a, b = (max(0.0, min(duration, t)) for t in trimmed)
            bounds = (max(0.0, a - 0.25), min(duration, b + 0.25))
            trimmed_count += 1
        if b-a >= .35:
            unit = TimeSpan(a,b)
            units.append(unit)
            limits[unit] = bounds
    if audit is not None and trimmed_count:
        audit['subtitle_edge_silence_trimmed'] = trimmed_count
    if vad_tools is not None:
        import torch
        # Silence padding gives FSMN context for soft cues missed by the blind
        # scan. Its result can extend a cue, never trim an existing phoneme.
        missing = [s for s in units if sum(max(0.,min(s.end,v.end)-max(s.start,v.start))
                   for v in acoustic_vad) < .5*s.duration]
        windows = {i:torch.nn.functional.pad(waveform[round(limits[s][0]*16000):round(limits[s][1]*16000)],
                    (8000,8000)) for i,s in enumerate(missing)}
        detected = vad_tools.vad_waveforms(windows) if windows else {}
        replacements = {}
        for i,s in enumerate(missing):
            lo,hi = limits[s]
            origin = round(lo*16000)/16000-.5
            support = [TimeSpan(max(lo,v.start+origin),min(hi,v.end+origin))
                for v in detected.get(i,()) if min(hi,v.end+origin)>max(lo,v.start+origin)]
            if support:
                a,b = min(s.start,min(v.start for v in support)),max(s.end,max(v.end for v in support))
                a,b = snap_crop_boundaries_to_valley(wave,a,b,max_shift=.025,pad_seconds=.04,
                    hard_bounds=(lo,hi))
                a = max(lo, min(hi, round(a * 100.0) / 100.0))
                b = max(lo, min(hi, round(b * 100.0) / 100.0))
                replacements[s] = TimeSpan(min(a,s.start),max(b,s.end))
        units = [replacements.get(s,s) for s in units]
        if audit is not None:
            audit['subtitle_vad_retry'] = {'in_memory':True,'windows':len(windows),
                'speech_windows':sum(bool(rows) for rows in detected.values()),
                'identity_authority':False}
        # Retain complete cue envelopes even when a soft tail has no VAD
        # response; exact acoustic identity and purity gates decide admission.
    return sorted(set(units),key=lambda s:(s.start,s.end))


def merge_tracks(first, second, *, maximum_gap, maximum_seconds, blocked, rows, changes,
                 verify_union, gap_verified, rejected=None):
    """Keep exact containment; independently certify every newly formed envelope."""
    candidates = sorted([*first,*second],key=lambda c:(c.start,-c.end))
    output, audit = [], []
    for candidate in candidates:
        physical_veto = any(min(candidate.end,b)>max(candidate.start,a) for a,b in blocked)
        # A newly confirmed local impostor/change supersedes an earlier track
        # certificate. A different parent whole-span verdict does not transfer
        # to a clean child; uncertainty alone supplies no veto.
        # The ownership-aware helper ignores mixed parent/cross-boundary
        # measurements but retains negative whole units inside this candidate.
        identity_veto = positive_conflict(rows,candidate.start,candidate.end,changes)
        if physical_veto or identity_veto:
            decision = 'shared_physical_veto' if physical_veto else 'shared_identity_veto'
            candidate.accepted = False
            candidate.reject_reason = '双路共享污染边界否决' if physical_veto else '双路共享换人或外人证据否决'
            candidate.diagnostics[decision] = True
            candidate.audio_file = candidate.text_file = candidate.video_file = ''
            if rejected is not None:
                rejected.append(candidate)
            audit.append({'span':[candidate.start,candidate.end],'decision':decision})
            continue
        if not output:
            output.append(candidate)
            continue
        left = output[-1]
        if left.start <= candidate.start and left.end >= candidate.end:
            # The full interval already owns its certificate; no new bounds.
            left.diagnostics.setdefault('track_sources',[]).extend(candidate.diagnostics.get('track_sources',[]))
            left.diagnostics['track_sources'] = sorted(set(left.diagnostics['track_sources']))
            if len(left.diagnostics['track_sources']) > 1:
                left.diagnostics['track_provenance'] = 'dual_track_merged'
            audit.append({'parts':[[left.start,left.end],[candidate.start,candidate.end]],'decision':'contained'})
            continue
        gap = candidate.start-left.end
        a,b = left.start,max(left.end,candidate.end)
        conflict = (any(min(b,y)>max(a,x) for x,y in blocked)
                    or positive_conflict(rows,a,b,changes))
        joinable = (gap <= maximum_gap and b-a <= maximum_seconds and not conflict
                    and (gap <= 0 or gap_verified(left,candidate)))
        joined = None
        if joinable:
            proposal = CandidateSentence(a,b,'',diagnostics={
                'target_locator_recovery': True,
                'track_provenance':'dual_track_merged',
                'track_sources':sorted(set(left.diagnostics.get('track_sources',[])
                                          +candidate.diagnostics.get('track_sources',[]))),
                'track_merge_parts':[[left.start,left.end],[candidate.start,candidate.end]]})
            joined = verify_union(proposal)
        if joined is not None:
            output[-1] = joined
            audit.append({'span':[a,b],'decision':'independently_verified_union'})
        elif gap < 0:
            # Do not export duplicate overlapping audio after a failed union.
            output[-1] = max((left,candidate),key=lambda c:c.duration)
            audit.append({'span':[a,b],'decision':'kept_longer_certified_interval'})
        else:
            output.append(candidate)
    return output,audit


def _uncovered_spans(spans, covered):
    if not covered:
        return list(spans)
    return [
        s for s in spans
        if not any(v.start <= s.start + 0.05 and v.end >= s.end - 0.05 for v in covered)
    ]


def _finalize_direct_selection(value, first_accepted, second_accepted, *, guide, change_points, reports):
    from .export_timeline import union_selected, refine_direct_selections
    from ..speaker import DualSpeakerVerifier, SpeakerMatchProfile

    p = value.pipeline
    accepted, merge_audit = union_selected(first_accepted, second_accepted, change_points=change_points)
    if isinstance(value.verifier, DualSpeakerVerifier) and isinstance(value.profile, SpeakerMatchProfile):
        blocked = [
            *p._raw_blocked_spans,
            *(TimeSpan(*s) for s in getattr(p.options, 'user_excluded_spans', ())),
        ]
        accepted, refine_audit = refine_direct_selections(
            accepted,
            waveform=value.waveform,
            verifier=value.verifier,
            profile=value.profile,
            exclusions=value.exclusions,
            references=value.references,
            negative_references=value.negative_references,
            guide=guide,
            blocked_spans=blocked,
            reports=reports,
            rejected=value.rejected,
            speaker_threshold=p.options.speaker_threshold,
            min_output_seconds=getattr(p.options, 'min_output_seconds', 0.35),
            max_sentence_seconds=getattr(p.options, 'max_sentence_seconds', 15.0),
            precomputed_anime=getattr(p, '_last_anime_ref_centroids', None),
        )
        if refine_audit:
            merge_audit = [*merge_audit, *refine_audit]
    return accepted, merge_audit


def run_tracks(value, guide, pre_singing, *, vad_tools=None,
               track1_singing=None, track1_overlap=None,
               precomputed_cue_spans=None, precomputed_cue_audit=None,
               track2_extra_singing=None, track2_extra_overlap=None,
               preserve_shared_caches: bool = False):
    from .. import pipeline_common as common
    p = value.pipeline
    if not (preserve_shared_caches and isinstance(getattr(p, '_episode_shared_caches', None), dict)):
        p._episode_shared_caches = {}
    p._last_anime_ref_centroids = None
    try:
        return _run_tracks_inner(
            value, guide, pre_singing,
            vad_tools=vad_tools,
            track1_singing=track1_singing,
            track1_overlap=track1_overlap,
            precomputed_cue_spans=precomputed_cue_spans,
            precomputed_cue_audit=precomputed_cue_audit,
            track2_extra_singing=track2_extra_singing,
            track2_extra_overlap=track2_extra_overlap,
        )
    finally:
        if not preserve_shared_caches:
            shared = getattr(p, '_episode_shared_caches', None)
            if isinstance(shared, dict):
                vt_grid = shared.pop('vt_grid', None)
                if vt_grid is not None and hasattr(vt_grid, 'clear'):
                    vt_grid.clear()
                shared.clear()
            p._episode_shared_caches = None
        p._last_anime_ref_centroids = None


def _run_tracks_inner(value, guide, pre_singing, *, vad_tools=None,
                      track1_singing=None, track1_overlap=None,
                      precomputed_cue_spans=None, precomputed_cue_audit=None,
                      track2_extra_singing=None, track2_extra_overlap=None):
    from .. import pipeline_common as common
    p = value.pipeline
    p._subtitle_guide = None
    first = ContinuousIdentityStage().run(value)
    for c in first.accepted:
        c.diagnostics.update(track_provenance='track1_acoustic',track_sources=['track1_acoustic'])
    raw_track1_count = len(first.accepted)
    first_report, first_audit = p._cluster_report, p._stage_audit
    first_changes = p._speaker_change_points
    raw_recovered = getattr(p,'_raw_vad_recovered',())
    shared_anchors = p._candidate_cut_anchors
    physical_blocks = p._raw_blocked_spans
    if guide is None or not guide.aligned:
        union_decisions = None
        if not getattr(p.options, 'branch_validation', True):
            first.accepted, union_decisions = _finalize_direct_selection(
                value,
                first.accepted,
                [],
                guide=None,
                change_points=first_changes,
                reports=(first_report,),
            )
            p._cluster_accepted_spans = [(c.start, c.end) for c in first.accepted]
        if first_audit is not None:
            tracks_info = {
                'track1_acoustic': {'accepted_count': raw_track1_count},
                'track2_subtitle': {'enabled': False},
                'merged_count': len(first.accepted),
                'branch_validation': getattr(p.options, 'branch_validation', True),
            }
            if union_decisions is not None:
                tracks_info['union_decisions'] = union_decisions
            first_audit['tracks'] = tracks_info
        return first

    # The subtitle path has independent decisions, filters and episode manifold.
    # Accepted/rejected labels and target prototypes never cross between paths.
    p._subtitle_guide = guide
    p._cluster_report = None
    p._cluster_accepted_spans = None
    p._speaker_change_points = ()
    p._raw_vad_recovered = []
    p._verified_fallback_registry = {}
    p._verified_fallback_anchors = []
    p._stage_audit = {'schema_version':1,'stages':{},'source_duration_seconds':len(value.waveform)/16000}
    track_rejected = []
    if precomputed_cue_spans is not None:
        cue_spans = list(precomputed_cue_spans)
        if precomputed_cue_audit is not None and 'subtitle_vad_retry' in precomputed_cue_audit:
            p._stage_audit['subtitle_vad_retry'] = dict(precomputed_cue_audit['subtitle_vad_retry'])
    else:
        cue_spans = cue_units(guide,value.waveform,vad_tools=vad_tools,
            acoustic_vad=value.vad,audit=p._stage_audit)
    p._candidate_cut_anchors = tuple(sorted(set(shared_anchors)
        | {t for s in cue_spans for t in (s.start,s.end)}))
    p._trace_spans('subtitle_cue_units',cue_spans)
    clean = cue_spans
    singing_evidence = list(pre_singing)
    overlap_evidence = []
    if clean and p.options.use_singing_detector:
        if track2_extra_singing is not None:
            if track1_singing is not None:
                singing_evidence.extend(track1_singing)
            singing_evidence.extend(track2_extra_singing)
            new_singing_spans = []
        elif track1_singing is not None:
            singing_evidence.extend(track1_singing)
            new_singing_spans = _uncovered_spans(clean, value.vad)
        else:
            new_singing_spans = clean
        if new_singing_spans:
            detector = common.pooled_encoder(common.SingingDetector,p.device,common.PANNS_MODEL)
            _,residual = detector.clean_spans(value.stem,new_singing_spans,p.options.singing_threshold,
                source_mode="stem", detect_instrumental=True, waveform=value.waveform, sample_rate=16000,
                raw_waveform=getattr(p, "_raw_target_waveform", None),
                progress=lambda v,m:value.progress(.72+.02*v,'字幕第二路：'+m))
            singing_evidence.extend(residual)
    if singing_evidence:
        clean,removed = p._partition_tainted_spans(clean,singing_evidence,
            minimum_overlap_seconds=.20,waveform=value.waveform)
        track_rejected.extend(CandidateSentence(s.start,s.end,'',reject_reason='检测到有人唱歌') for s in removed)
    if clean and p.options.use_overlap_detector:
        if track2_extra_overlap is not None:
            if track1_overlap is not None:
                overlap_evidence.extend(track1_overlap)
            overlap_evidence.extend(track2_extra_overlap)
            new_overlap_spans = []
        elif track1_overlap is not None:
            overlap_evidence.extend(track1_overlap)
            new_overlap_spans = _uncovered_spans(cue_spans, value.vad)
        else:
            new_overlap_spans = cue_spans
        if new_overlap_spans:
            detector = common.pooled_encoder(common.OverlapDetector,p.device,common.OVERLAP_MODEL)
            _,extra_overlap = detector.clean_spans(value.stem,new_overlap_spans,p.options.overlap_threshold,
                padding=0.,progress=lambda v,m:value.progress(.74+.02*v,'字幕第二路：'+m),
                waveform=value.waveform)
            overlap_evidence.extend(extra_overlap)
    overlaps = guide.overlapping_speech_spans()
    clean,removed = p._partition_tainted_spans(clean,[*overlap_evidence,*overlaps],
        minimum_overlap_seconds=.08,waveform=value.waveform)
    track_rejected.extend(CandidateSentence(s.start,s.end,'',reject_reason='检测到多人同时发声') for s in removed)
    p._raw_blocked_spans = tuple([*physical_blocks,*singing_evidence,*overlap_evidence,*overlaps])
    p._trace_spans('residual_singing_evidence',singing_evidence)
    p._trace_spans('overlap_evidence',overlap_evidence)
    p._trace_spans('subtitle_overlap_evidence',overlaps)
    # The cue itself gets evaluated even if blind VAD missed a soft utterance.
    # Relative energy and all acoustic identity gates still reject silence.
    clean = p._merge_short_silence_same_speaker(clean,value.verifier,value.profile,value.waveform,
        progress=lambda v,m:value.progress(.76+.01*v,'字幕第二路：'+m),
        maximum_silence_seconds=p.options.silence_split_seconds,forbidden_joins=p._raw_blocked_spans)
    review_spans = p._split_micro_window_changes(clean,value.verifier,value.profile,value.waveform,
        progress=lambda v,m:value.progress(.77+.01*v,'字幕第二路：'+m))
    p._stage_audit['sentence_first'] = {'natural_sentences':len(clean),
        'confirmed_change_points':list(p._speaker_change_points),'anchors_split_preverification':False}
    second_value = replace(value,spans=clean,vad=cue_spans,rejected=track_rejected,
        progress=lambda v,m:value.progress(.78+.02*min(1.,max(0.,v)),'字幕第二路：'+m))
    second = ContinuousIdentityStage().run(second_value) if clean else IdentityOutput([],first.ledger)
    second_report, second_audit = p._cluster_report,p._stage_audit
    for c in second.accepted:
        c.diagnostics.update(track_provenance='track2_subtitle',track_sources=['track2_subtitle'])
    for c in track_rejected:
        c.diagnostics['track_provenance'] = 'track2_subtitle'
    # Physical model vetoes are shared. Subtitle overlaps constrain only the
    # subtitle path; they never retroactively cut the pure acoustic path.
    p._raw_blocked_spans = tuple([*physical_blocks,*singing_evidence,*overlap_evidence])
    p._speaker_change_points = tuple(sorted(set(first_changes)|set(p._speaker_change_points)))
    if getattr(p.options, 'branch_validation', True):
        rows = [r for report in (first_report,second_report) if report
                for group in report.get('local_windows',{}).values() for r in group]
        blocks = [(s.start,s.end) for s in p._raw_blocked_spans]
        from ..utterance_assembly import gap_verifier
        gap = gap_verifier(value.waveform,regions=[],sources=[*first.accepted,*second.accepted],blocked=blocks)
        def verify_union(candidate):
            checked = certify_exact(p,[candidate],[],value.verifier,value.profile,value.waveform,
                value.exclusions,ledger=first.ledger,origin='dual_track_union_exact_audio')
            if checked:
                candidate.diagnostics['whole_sentence_protection'] = {
                    'span':[candidate.start,candidate.end],'passed':True,
                    'method':'independent_union_and_no_positive_impostor'}
            return checked[0] if checked else None
        accepted,merge_audit = merge_tracks(first.accepted,second.accepted,
            maximum_gap=p.options.silence_split_seconds,maximum_seconds=min(20.,p.options.max_sentence_seconds),
            blocked=blocks,rows=rows,changes=p._speaker_change_points,verify_union=verify_union,gap_verified=gap,
            rejected=value.rejected)
    else:
        accepted, merge_audit = _finalize_direct_selection(
            value,
            first.accepted,
            second.accepted,
            guide=guide,
            change_points=p._speaker_change_points,
            reports=(first_report, second_report),
        )
    value.rejected.extend(track_rejected)
    p._cluster_report = dict(first_report or second_report or {})
    p._cluster_report['tracks'] = {'track2_subtitle':second_report}
    p._stage_audit = first_audit
    p._stage_audit['tracks'] = {
        'track1_acoustic':{'accepted_count':raw_track1_count},
        'track2_subtitle':{'enabled':True,'accepted_count':len(second.accepted),'audit':second_audit},
        'merged_count':len(accepted),'union_decisions':merge_audit}
    p._stage_audit['tracks']['branch_validation'] = getattr(p.options, 'branch_validation', True)
    p._cluster_accepted_spans = [(c.start,c.end) for c in accepted]
    p._subtitle_guide = guide
    p._raw_vad_recovered = raw_recovered
    return IdentityOutput(accepted,first.ledger,review_spans=list(review_spans))
