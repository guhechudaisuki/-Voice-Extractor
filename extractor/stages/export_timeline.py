"""Direct selection union and transcription attachment."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy

from ..types import CandidateSentence
from .direct_refinement import refine_direct_selections


def union_selected(first, second, *, change_points=()):
    """Union only overlapping/touching selected intervals, never fill a gap.

    This is an explicit export selection, not a new acoustic certificate.
    Evidence of each source interval remains auditable without being inherited.
    Intervals separated by a confirmed speaker-change point stay split.
    """
    groups = []
    for raw_candidate in sorted([*first, *second], key=lambda c: (c.start, c.end)):
        if not raw_candidate.accepted or raw_candidate.end <= raw_candidate.start:
            continue
        candidate = deepcopy(raw_candidate)
        if groups:
            grp_start = min(c.start for c in groups[-1])
            prev_end = max(c.end for c in groups[-1])
            split_cps = [
                cp
                for cp in change_points
                if max(grp_start + 0.05, candidate.start - 0.05) <= cp <= min(candidate.end - 0.05, prev_end + 0.05)
            ]
            if candidate.start <= prev_end and not split_cps:
                groups[-1].append(candidate)
                continue
            if candidate.start < prev_end and split_cps:
                cut_cp = split_cps[0]
                clamped_prev = []
                for c in groups[-1]:
                    if c.start >= cut_cp - 0.05:
                        continue
                    c = deepcopy(c)
                    if c.end > cut_cp:
                        c.end = cut_cp
                        c.diagnostics["split_by_change_point"] = True
                    clamped_prev.append(c)
                if clamped_prev:
                    groups[-1] = clamped_prev
                else:
                    groups.pop()
                if candidate.start < cut_cp < candidate.end - 0.05:
                    candidate.start = cut_cp
                    candidate.diagnostics["split_by_change_point"] = True
        groups.append([candidate])
    output, audit = [], []
    for group in groups:
        start, end = min(c.start for c in group), max(c.end for c in group)
        if end <= start:
            continue
        sources = sorted({source for c in group for source in c.diagnostics.get("track_sources", ())})
        provenance = "dual_track_merged" if len(sources) > 1 else sources[0] if sources else "track1_acoustic"
        parts = [
            {"span": [c.start, c.end], "track_sources": c.diagnostics.get("track_sources", []), "selection": deepcopy(c.diagnostics)}
            for c in group
        ]
        scored = [
            c
            for c in group
            if c.speaker_score != 0.0 or c.window_min_score != 0.0 or c.speaker_threshold > 0.0
        ]
        total_dur = sum(max(1e-6, c.duration) for c in scored)
        speaker_score = (
            round(sum(c.speaker_score * max(1e-6, c.duration) for c in scored) / total_dur, 5)
            if scored
            else 0.0
        )
        window_min_score = round(min(c.window_min_score for c in scored), 5) if scored else speaker_score
        window_p20_score = round(min(c.window_p20_score for c in scored), 5) if scored else window_min_score
        vote_vals = [c.speaker_vote_ratio for c in scored]
        window_vote_vals = [c.window_vote_ratio for c in scored]
        thresh_vals = [c.speaker_threshold for c in scored if c.speaker_threshold > 0.0]
        tiers = [c.diagnostics.get("speaker_tier") for c in group if c.diagnostics.get("speaker_tier")]
        extra_diag = {"speaker_tier": tiers[0]} if tiers else {}
        if any(c.diagnostics.get("split_by_change_point") for c in group):
            extra_diag["split_by_change_point"] = True
        candidate = CandidateSentence(
            start,
            end,
            "",
            speaker_score=speaker_score,
            window_min_score=window_min_score,
            window_p20_score=window_p20_score,
            speaker_vote_ratio=round(min(vote_vals), 5) if vote_vals else 0.0,
            window_vote_ratio=round(min(window_vote_vals), 5) if window_vote_vals else 0.0,
            speaker_threshold=round(max(thresh_vals), 5) if thresh_vals else 0.0,
            accepted=True,
            diagnostics={
                "branch_validation": False,
                "export_group": "target",
                "track_provenance": provenance,
                "track_sources": sources,
                **extra_diag,
                "timeline_union": {
                    "span": [start, end],
                    "method": "selected_interval_union",
                    "additional_validation": "disabled",
                    "parts": parts,
                },
            },
        )
        output.append(candidate)
        audit.append(
            {
                "span": [start, end],
                "decision": "direct_selected_union",
                "parts": [[c.start, c.end] for c in group],
            }
        )
    return output, audit


def attach_transcripts(candidates, fragments, *, forced_language=None):
    """Attach actual ASR text/words by input index; keep every audio fence."""
    from .s06_transcription import S06TranscriptionMethods
    from ..pipeline_common import _language_from_text

    grouped = {}
    for fragment in fragments:
        index = int(fragment.diagnostics.get("transcription_span_index", -1))
        grouped.setdefault(index, []).append(fragment)
    for index, candidate in enumerate(candidates):
        parts = sorted(grouped.get(index, ()), key=lambda c: (c.start, c.end))
        kept_parts = []
        text = ""
        for part in parts:
            raw_part = (part.whisper_text or part.text or "").strip()
            if raw_part and S06TranscriptionMethods._is_hallucinated_text(raw_part):
                continue
            kept_parts.append(part)
            text = S06TranscriptionMethods._join_transcript_text(text, raw_part)
        languages = Counter(p.language for p in kept_parts if p.language and p.language != "auto")
        cleaned = text.strip()
        candidate.text = candidate.whisper_text = cleaned
        base_lang = languages.most_common(1)[0][0] if languages else "auto"
        candidate.language = _language_from_text(cleaned, base_lang, forced_language=forced_language)
        candidate.diagnostics.update(
            transcript_pending=not bool(cleaned),
            stt_fragment_count=len(kept_parts),
            word_timestamps=[
                word for part in kept_parts for word in part.diagnostics.get("word_timestamps", ())
            ],
        )
    return candidates


__all__ = ["union_selected", "refine_direct_selections", "attach_transcripts"]
