"""Independent acoustic/cue identity tracks sharing task-local media and engines."""
from dataclasses import replace
import re

import numpy as np

from ..types import TimeSpan, CandidateSentence
from .identity_support import guard_merged_selection
from .s05_identity import ContinuousIdentityStage, IdentityOutput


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


def _merged_cue_support(spans):
    """Overlapping subtitle windows can detect the same speech. Preserve separate touching turns."""
    merged = []
    for span in sorted(spans, key=lambda s: (s.start, s.end)):
        if merged and span.start < merged[-1].end:
            merged[-1] = TimeSpan(merged[-1].start, max(merged[-1].end, span.end))
        else:
            merged.append(span)
    return merged


def cue_units(guide, waveform, *, vad_tools=None, acoustic_vad=(), audit=None):
    """Timing proposals only; no text, actor name or score grants identity."""
    if audit is not None:
        audit["vad_speech_spans"] = []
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
        replacements, detected_speech = {}, []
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
                unit = replacements[s] = TimeSpan(min(a,s.start),max(b,s.end))
                if audit is not None:
                    # Keep only the VAD samples inside the cue screened by the second track.
                    detected_speech.extend(
                        TimeSpan(max(v.start, unit.start), min(v.end, unit.end)) for v in support
                        if v.start < unit.end and v.end > unit.start
                    )
        units = [replacements.get(s,s) for s in units]
        if audit is not None:
            audit["vad_speech_spans"] = _merged_cue_support(detected_speech)
            audit['subtitle_vad_retry'] = {'in_memory':True,'windows':len(windows),
                'speech_windows':sum(bool(rows) for rows in detected.values()),
                'identity_authority':False}
        # Retain complete cue envelopes even when a soft tail has no VAD
        # response; exact acoustic identity and purity gates decide admission.
    return sorted(set(units),key=lambda s:(s.start,s.end))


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
        enforce = p.options.cluster_identity_mode == "enforce"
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
            reports=reports if enforce else (),
            confirmed_change_points=change_points,
            rejected=value.rejected,
            speaker_threshold=p.options.speaker_threshold,
            min_output_seconds=getattr(p.options, 'min_output_seconds', 0.35),
            max_sentence_seconds=getattr(p.options, 'max_sentence_seconds', 15.0),
            silence_split_seconds=p.options.silence_split_seconds,
            precomputed_anime=getattr(p, '_last_anime_ref_centroids', None) if enforce else None,
        )
        if refine_audit:
            merge_audit = [*merge_audit, *refine_audit]
    return accepted, merge_audit


def _reject_short_remainders(accepted, rejected, rejected_before_merge, short_parts, minimum):
    def still_short(candidate):
        # Union and refinement can move either edge of a pre-cut piece.
        return candidate.duration < minimum - 1e-9 and any(
            a < candidate.end and candidate.start < b for a, b in short_parts
        )

    # Refinement may already have applied the duration limit. Keep more
    # specific identity or contamination decisions intact.
    too_short, other_rejections = [], []
    for candidate in rejected[rejected_before_merge:]:
        if candidate.reject_reason == "说话回合过短" and still_short(candidate):
            too_short.append(candidate)
        else:
            other_rejections.append(candidate)
    rejected[rejected_before_merge:] = other_rejections
    kept = []
    for candidate in accepted:
        if still_short(candidate):
            too_short.append(candidate)
        else:
            kept.append(candidate)
    rejected_spans = {(c.start, c.end) for c in rejected}
    for candidate in too_short:
        span = (candidate.start, candidate.end)
        if span not in rejected_spans:
            candidate.accepted = False
            candidate.reject_reason = "封锁后剩余片段过短"
            candidate.diagnostics["temporal_blocked"] = True
            rejected.append(candidate)
            rejected_spans.add(span)
    return kept


def run_tracks(value, guide, pre_singing, *, vad_tools=None,
               track1_singing=None, track1_overlap=None,
               precomputed_cue_spans=None, precomputed_cue_audit=None,
               track2_extra_singing=None, track2_extra_overlap=None,
               preserve_shared_caches: bool = False, bootstrap_root=None):
    p = value.pipeline
    if not (preserve_shared_caches and isinstance(getattr(p, '_episode_shared_caches', None), dict)):
        p._episode_shared_caches = {}
    shared = p._episode_shared_caches
    shared.setdefault("quality_physical", {})
    shared.setdefault("physiology_probe", {})
    p._last_anime_ref_centroids = None
    try:
        result = _run_tracks_inner(
            value, guide, pre_singing,
            vad_tools=vad_tools,
            track1_singing=track1_singing,
            track1_overlap=track1_overlap,
            precomputed_cue_spans=precomputed_cue_spans,
            precomputed_cue_audit=precomputed_cue_audit,
            track2_extra_singing=track2_extra_singing,
            track2_extra_overlap=track2_extra_overlap,
            bootstrap_root=bootstrap_root,
        )
        # Track two can veto audio even when no cue survives to run its analyzer.
        # The single-role runner clears its masks before the episode is committed.
        if getattr(p, '_last_episode_cross_vectors', ()):
            from ..nextgen.temporal_mining import unblocked_prototypes
            p._last_episode_cross_vectors = unblocked_prototypes(p._last_episode_cross_vectors, [
                *((s.start, s.end) for s in p._raw_blocked_spans),
                *p.options.user_excluded_spans, *p._direct_identity_blocks,
            ])
        return result
    finally:
        for probe in shared.pop("physiology_probe", {}).values():
            probe.close()
        shared.pop("quality_physical", {}).clear()
        if not preserve_shared_caches:
            vt_grid = shared.pop('vt_grid', None)
            if vt_grid is not None and hasattr(vt_grid, 'clear'):
                vt_grid.clear()
            shared.clear()
            p._episode_shared_caches = None
        p._last_anime_ref_centroids = None


def _run_tracks_inner(value, guide, pre_singing, *, vad_tools=None,
                      track1_singing=None, track1_overlap=None,
                      precomputed_cue_spans=None, precomputed_cue_audit=None,
                      track2_extra_singing=None, track2_extra_overlap=None, bootstrap_root=None):
    from .. import pipeline_common as common
    p = value.pipeline
    dual_track = guide is not None and guide.aligned

    def run_identity(track_value, subdir):
        if not dual_track and bootstrap_root is None:
            return ContinuousIdentityStage().run(track_value)
        missing = object()
        previous = getattr(p, '_bootstrap_subdir', missing)
        subdir = subdir if dual_track else "bootstrap"
        p._bootstrap_subdir = bootstrap_root.resolve() / subdir if bootstrap_root is not None else subdir
        try:
            result = ContinuousIdentityStage().run(track_value)
            if bootstrap_root is not None:
                # The bootstrap writer receives an absolute path, reports stay portable.
                for report in (p._stage_audit, (p._cluster_report or {}).get("diagnostics")):
                    if report and "bootstrap_report_path" in report:
                        report["bootstrap_report_path"] = f"{subdir}/bootstrap_report.json"
            return result
        finally:
            if previous is missing:
                del p._bootstrap_subdir
            else:
                p._bootstrap_subdir = previous

    p._subtitle_guide = None
    first = run_identity(value, 'bootstrap/track1_acoustic')
    for c in first.accepted:
        c.diagnostics.update(track_provenance='track1_acoustic',track_sources=['track1_acoustic'])
    raw_track1_count = len(first.accepted)
    first_report, first_audit = p._cluster_report, p._stage_audit
    first_changes = p._speaker_change_points
    raw_recovered = getattr(p,'_raw_vad_recovered',())
    shared_anchors = p._candidate_cut_anchors
    physical_blocks = p._raw_blocked_spans
    if not dual_track:
        first.accepted, union_decisions = _finalize_direct_selection(
            value, first.accepted, [], guide=None, change_points=first_changes, reports=(first_report,),
        )
        p._cluster_accepted_spans = [(c.start, c.end) for c in first.accepted]
        if first_audit is not None:
            first_audit['tracks'] = {
                'track1_acoustic': {'accepted_count': raw_track1_count},
                'track2_subtitle': {'enabled': False},
                'merged_count': len(first.accepted),
                'union_decisions': union_decisions,
            }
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
        cue_audit = precomputed_cue_audit or {}
        if 'subtitle_vad_retry' in cue_audit:
            p._stage_audit['subtitle_vad_retry'] = dict(cue_audit['subtitle_vad_retry'])
    else:
        cue_audit = p._stage_audit
        cue_spans = cue_units(guide,value.waveform,vad_tools=vad_tools,
            acoustic_vad=value.vad,audit=cue_audit)
    if "vad_speech_spans" in cue_audit:
        p._stage_audit["vad_speech_spans"] = [
            [s.start, s.end] for s in cue_audit["vad_speech_spans"]
        ]
    p._candidate_cut_anchors = tuple(sorted(set(shared_anchors)
        | {t for s in cue_spans for t in (s.start,s.end)}))
    p._trace_spans('subtitle_cue_units',cue_spans)
    clean = cue_spans
    singing_evidence = list(pre_singing)
    overlap_evidence = []
    if (clean or track2_extra_singing) and p.options.use_singing_detector:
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
    if (clean or track2_extra_overlap) and p.options.use_overlap_detector:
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
    second = run_identity(second_value, 'bootstrap/track2_subtitle') if clean else IdentityOutput([],first.ledger)
    second_report, second_audit = p._cluster_report,p._stage_audit
    for c in second.accepted:
        c.diagnostics.update(track_provenance='track2_subtitle',track_sources=['track2_subtitle'])
    for c in track_rejected:
        c.diagnostics['track_provenance'] = 'track2_subtitle'
    # Physical model vetoes are shared. Subtitle overlaps constrain only the
    # subtitle path; they never retroactively cut the pure acoustic path.
    p._raw_blocked_spans = tuple([*physical_blocks,*singing_evidence,*overlap_evidence])
    p._speaker_change_points = tuple(sorted(set(first_changes)|set(p._speaker_change_points)))
    value.rejected.extend(track_rejected)
    short_parts = []
    if singing_evidence or overlap_evidence:
        # Cut pollution before refinement, but let clean edges join a subtitle cue.
        first.accepted = guard_merged_selection(p, first.accepted, value.rejected, min_output_seconds=0.0)
        short_parts = [
            (c.start, c.end) for c in first.accepted
            if "source_span_before_block" in c.diagnostics and c.duration < p.options.min_output_seconds - 1e-9
        ]
    rejected_before_merge = len(value.rejected)
    accepted, merge_audit = _finalize_direct_selection(
        value, first.accepted, second.accepted, guide=guide,
        change_points=p._speaker_change_points, reports=(first_report, second_report),
    )
    if short_parts:
        accepted = _reject_short_remainders(
            accepted, value.rejected, rejected_before_merge, short_parts, p.options.min_output_seconds,
        )
    p._cluster_report = dict(first_report or second_report or {})
    p._cluster_report['tracks'] = {'track2_subtitle':second_report}
    p._stage_audit = first_audit
    p._stage_audit['tracks'] = {
        'track1_acoustic':{'accepted_count':raw_track1_count},
        'track2_subtitle':{'enabled':True,'accepted_count':len(second.accepted),'audit':second_audit},
        'merged_count':len(accepted),'union_decisions':merge_audit}
    p._cluster_accepted_spans = [(c.start,c.end) for c in accepted]
    p._subtitle_guide = guide
    p._raw_vad_recovered = raw_recovered
    return IdentityOutput(accepted,first.ledger,review_spans=list(review_spans))
