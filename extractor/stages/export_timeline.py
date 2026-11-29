"""Direct selection union and transcription that cannot change audio coverage."""
from copy import deepcopy
from collections import Counter

from ..types import CandidateSentence


def union_selected(first, second):
    """Union only overlapping/touching selected intervals, never fill a gap.

    This is an explicit export selection, not a new acoustic certificate.
    Evidence of each source interval remains auditable without being inherited.
    """
    groups = []
    for candidate in sorted([*first,*second],key=lambda c:(c.start,c.end)):
        if not candidate.accepted or candidate.end <= candidate.start:
            continue
        if groups and candidate.start <= max(c.end for c in groups[-1]):
            groups[-1].append(candidate)
        else:
            groups.append([candidate])
    output, audit = [], []
    for group in groups:
        start,end=min(c.start for c in group),max(c.end for c in group)
        sources=sorted({source for c in group for source in c.diagnostics.get('track_sources',())})
        provenance='dual_track_merged' if len(sources)>1 else sources[0] if sources else 'track1_acoustic'
        parts=[{'span':[c.start,c.end], 'track_sources':c.diagnostics.get('track_sources',[]),
                'selection':deepcopy(c.diagnostics)} for c in group]
        scored = [c for c in group if c.speaker_score > 0.0]
        total_dur = sum(max(1e-6, c.duration) for c in scored)
        speaker_score = (
            round(sum(c.speaker_score * max(1e-6, c.duration) for c in scored) / total_dur, 5)
            if scored else 0.0
        )
        win_min_vals = [c.window_min_score for c in scored if c.window_min_score > 0.0]
        window_min_score = round(min(win_min_vals), 5) if win_min_vals else speaker_score
        win_p20_vals = [c.window_p20_score for c in scored if c.window_p20_score > 0.0]
        window_p20_score = round(min(win_p20_vals), 5) if win_p20_vals else window_min_score
        vote_vals = [c.speaker_vote_ratio for c in scored if c.speaker_vote_ratio > 0.0]
        window_vote_vals = [c.window_vote_ratio for c in scored if c.window_vote_ratio > 0.0]
        thresh_vals = [c.speaker_threshold for c in scored if c.speaker_threshold > 0.0]
        candidate=CandidateSentence(
            start, end, '',
            speaker_score=speaker_score,
            window_min_score=window_min_score,
            window_p20_score=window_p20_score,
            speaker_vote_ratio=round(min(vote_vals), 5) if vote_vals else 0.0,
            window_vote_ratio=round(min(window_vote_vals), 5) if window_vote_vals else 0.0,
            speaker_threshold=round(max(thresh_vals), 5) if thresh_vals else 0.0,
            accepted=True,
            diagnostics={
                'branch_validation':False, 'export_group':'target',
                'track_provenance':provenance, 'track_sources':sources,
                'timeline_union':{'span':[start,end],'method':'selected_interval_union',
                                  'additional_validation':'disabled','parts':parts},
            },
        )
        output.append(candidate)
        audit.append({'span':[start,end],'decision':'direct_selected_union',
                      'parts':[[c.start,c.end] for c in group]})
    return output,audit


def attach_transcripts(candidates, fragments):
    """Attach actual ASR text/words by input index; keep every audio fence."""
    from .s06_transcription import S06TranscriptionMethods
    from ..pipeline_common import _language_from_text
    grouped={}
    for fragment in fragments:
        index=int(fragment.diagnostics.get('transcription_span_index',-1))
        grouped.setdefault(index,[]).append(fragment)
    for index,candidate in enumerate(candidates):
        parts=sorted(grouped.get(index,()),key=lambda c:(c.start,c.end))
        kept_parts=[]
        text=''
        for part in parts:
            raw_part = (part.whisper_text or part.text or '').strip()
            if raw_part and S06TranscriptionMethods._HALLUCINATION_PATTERN.match(raw_part):
                continue
            kept_parts.append(part)
            text=S06TranscriptionMethods._join_transcript_text(text,raw_part)
        languages=Counter(p.language for p in kept_parts if p.language and p.language!='auto')
        cleaned = text.strip()
        candidate.text=candidate.whisper_text=cleaned
        base_lang=languages.most_common(1)[0][0] if languages else 'auto'
        candidate.language=_language_from_text(cleaned, base_lang)
        candidate.diagnostics.update(transcript_pending=not bool(cleaned),
            stt_fragment_count=len(kept_parts),word_timestamps=[word for part in kept_parts
                for word in part.diagnostics.get('word_timestamps',())])
    return candidates
