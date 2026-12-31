"""Direct selection union and transcription attachment."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from copy import deepcopy

from ..languages import normalize_transcript_punctuation
from ..types import CandidateSentence
from .direct_refinement import refine_direct_selections


def union_selected(first, second, *, change_points=()):
    """Union only overlapping/touching selected intervals, never fill a gap.

    This is an explicit export selection, not a new acoustic certificate.
    Evidence of each source interval remains auditable without being inherited.
    Intervals separated by a confirmed speaker-change point stay split.
    """
    groups = []
    group_end = 0.0
    for candidate in sorted([*first, *second], key=lambda c: (c.start, c.end)):
        if not candidate.accepted or candidate.end <= candidate.start:
            continue
        if not groups or candidate.start > group_end:
            groups.append([candidate])
            group_end = candidate.end
        else:
            groups[-1].append(candidate)
            group_end = max(group_end, candidate.end)

    changes = sorted(set(change_points))
    output, audit = [], []
    for group in groups:
        group_start, group_end = group[0].start, max(c.end for c in group)
        cuts = changes[bisect_right(changes, group_start + 0.05):bisect_left(changes, group_end - 0.05)]
        boundaries = [group_start, *cuts, group_end]
        sources = sorted({source for c in group for source in c.diagnostics.get("track_sources", ())})
        provenance = "dual_track_merged" if len(sources) > 1 else sources[0] if sources else "track1_acoustic"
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
        if cuts or any(c.diagnostics.get("split_by_change_point") for c in group):
            extra_diag["split_by_change_point"] = True
        for start, end in zip(boundaries, boundaries[1:]):
            # Refinement uses local fences. Keep the original evidence spans in the audit.
            parts = [
                {
                    "span": [max(start, c.start), min(end, c.end)],
                    "track_sources": list(c.diagnostics.get("track_sources", ())),
                    "selection": deepcopy(c.diagnostics),
                }
                for c in group if c.start < end and c.end > start
            ]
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
                    "track_sources": sources.copy(),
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


def normalize_candidate_punctuation(candidates):
    for candidate in candidates:
        if candidate.text:
            candidate.text = candidate.whisper_text = normalize_transcript_punctuation(
                candidate.text, candidate.language)


def attach_transcripts(candidates, fragments, *, forced_language=None, normalize_punctuation: bool = True):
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
        base_lang = languages.most_common(1)[0][0] if languages else "auto"
        candidate.language = _language_from_text(cleaned, base_lang, forced_language=forced_language)
        candidate.text = candidate.whisper_text = cleaned
        if normalize_punctuation:
            normalize_candidate_punctuation((candidate,))
        candidate.diagnostics.update(
            transcript_pending=not bool(candidate.text),
            stt_fragment_count=len(kept_parts),
            word_timestamps=[
                word for part in kept_parts for word in part.diagnostics.get("word_timestamps", ())
            ],
        )
    return candidates


__all__ = ["union_selected", "refine_direct_selections", "attach_transcripts", "normalize_candidate_punctuation"]
