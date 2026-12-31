"""local classifier target rescue; composed by ExtractionPipeline."""
from __future__ import annotations

from .. import pipeline_common as common


class LocalIslandsMethods:
    def _classifier_target_rescue(
        self,
        accepted_turns: list[common.CandidateSentence],
        rejected: list[common.CandidateSentence],
        stem_waveform: common.torch.Tensor,
        progress: common.ProgressCallback,
        *,
        scorer=None,
        threshold: float | None = None,
    ) -> int:
        """Accept identity-gate rejects that the reference-conditioned classifier
        confidently scores as the target speaker.

        Its vote is additional evidence for fragments the voiceprint models left
        below threshold, never a replacement for the formal gates. Overlap- and
        singing-blocked turns, structurally rejected turns and user-marked spans
        stay excluded.
        """
        loaded = None
        if scorer is None:
            loaded = self._ensure_tail_scorer()
            if loaded is None:
                return 0
            threshold = loaded[3]
        elif threshold is None:
            raise ValueError("Custom scorer requires an explicit threshold")

        from ..local_identity_classifier import window_starts

        sr = 16000
        window = int(0.5 * sr)
        excluded_spans = [
            common.TimeSpan(start, end)
            for start, end in self.options.user_excluded_spans
        ]
        excluded_spans.extend(self._raw_blocked_spans)
        eligible_items: list[tuple[common.CandidateSentence, common.TimeSpan, common.torch.Tensor, list[int]]] = []
        for candidate in list(rejected):
            if candidate.reject_reason != "声纹匹配不足":
                continue
            if candidate.diagnostics.get("structural_hard_reject"):
                continue
            if candidate.diagnostics.get("excluded_role_rejected"):
                continue
            if not (
                common.MIN_TARGET_SECONDS - 1e-9
                <= candidate.duration
                <= self.options.max_sentence_seconds
            ):
                continue
            span = common.TimeSpan(candidate.start, candidate.end)
            if any(
                min(span.end, excluded.end) - max(span.start, excluded.start) > 1e-9
                for excluded in excluded_spans
            ):
                continue
            if any(
                min(span.end, accepted.end) - max(span.start, accepted.start) > 0.10
                for accepted in accepted_turns
            ):
                continue
            wave = self._waveform_span(stem_waveform, span)
            if wave.numel() < round(common.MIN_TARGET_SECONDS * sr) - 1:
                continue
            starts = window_starts(wave.numel()) or [0]
            eligible_items.append((candidate, span, wave, starts))

        batched_scores: list[float] | None = None
        if scorer is None and eligible_items:
            flat_waves = [
                wave[pos : pos + window]
                for _cand, _span, wave, starts in eligible_items
                for pos in starts
            ]
            batched_scores = self._score_local_windows(loaded, flat_waves, batch_size=None)

        accepted_count = 0
        cursor = 0
        for candidate, span, wave, starts in eligible_items:
            if batched_scores is not None:
                raw_slice = batched_scores[cursor : cursor + len(starts)]
                cursor += len(starts)
                if any(v is None or not common.math.isfinite(v) for v in raw_slice):
                    continue
                scores = list(raw_slice)
            else:
                # Re-check overlap against any fragments rescued earlier in this loop
                if any(
                    min(span.end, accepted.end) - max(span.start, accepted.start) > 0.10
                    for accepted in accepted_turns
                ):
                    continue
                scores = []
                for pos in starts:
                    value = scorer(
                        common.TimeSpan(span.start + pos / sr, min(span.end, span.start + (pos + window) / sr)),
                        wave[pos : pos + window],
                    )
                    if value is None or not common.math.isfinite(value):
                        scores = []
                        break
                    scores.append(value)
            if not scores:
                continue
            if batched_scores is not None and any(
                min(span.end, accepted.end) - max(span.start, accepted.start) > 0.10
                for accepted in accepted_turns
            ):
                continue
            mean_score = sum(scores) / len(scores)
            if mean_score < threshold:
                continue
            candidate.accepted = True
            candidate.reject_reason = ""
            candidate.diagnostics["classifier_target_rescue"] = {
                "mean_score": round(mean_score, 3),
                "threshold": threshold,
                "windows": len(scores),
            }
            accepted_turns.append(candidate)
            rejected.remove(candidate)
            accepted_count += 1
        if accepted_count:
            progress(
                0.80,
                f"分类器目标救援：恢复 {accepted_count} 段声纹不足碎片",
            )
        return accepted_count
