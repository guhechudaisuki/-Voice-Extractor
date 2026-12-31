"""Frozen local voice features and conservative negative-window evidence."""

from __future__ import annotations

import logging
import math

import torch

from .model_pool import (ModelPool, adaptive_batch_size, batch_size_for_length, cuda_with_fp32_retry,
                         is_memory_error, reduced_batch_budget, run_single_torch_cpu)
from .types import CandidateSentence

LOGGER = logging.getLogger(__name__)


def window_starts(sample_count: int, window: int = 8000, hop: int = 4000) -> list[int]:
    if window <= 0 or hop <= 0:
        raise ValueError("Window and hop must be positive")
    if sample_count < window:
        return []
    starts = list(range(0, sample_count - window + 1, hop))
    if starts[-1] != sample_count - window:
        starts.append(sample_count - window)
    return starts


@torch.no_grad()
def pooled_features(encoder, processor, device, wave: torch.Tensor) -> torch.Tensor:
    return pooled_features_batch(encoder, processor, device, [wave], batch_size=1)[0]


@torch.no_grad()
def pooled_features_batch(
    encoder,
    processor,
    device,
    waves: list[torch.Tensor],
    batch_size: int | None = None,
) -> torch.Tensor:
    cur_device = torch.device('cpu' if getattr(encoder, '_local_force_cpu_fallback', False) else device)
    if not waves:
        return torch.empty((0, 0), device=cur_device)
    groups: dict[int, list[tuple[int, torch.Tensor]]] = {}
    for idx, wave in enumerate(waves):
        flat = wave.detach().float().cpu().flatten()
        groups.setdefault(flat.numel(), []).append((idx, flat))
    outputs: list[torch.Tensor | None] = [None] * len(waves)

    def infer(fp32, target=None):
        target = cur_device if target is None else target
        if fp32 and target.type == 'cuda' and not getattr(encoder, '_local_disable_cudnn', False):
            encoder.float()
        output = encoder.wavlm(
            data.input_values.to(target, dtype=torch.float32),
            output_hidden_states=encoder.config.use_weighted_layer_sum,
            return_dict=True,
        )
        if encoder.config.use_weighted_layer_sum:
            layers = torch.stack(output.hidden_states, dim=1)
            weights = encoder.layer_weights.softmax(dim=0)[None, :, None, None]
            frames = (layers * weights).sum(dim=1)
        else:
            frames = output.last_hidden_state
        frames = encoder.projector(frames)
        for layer in encoder.tdnn:
            frames = layer(frames)
        pooled = torch.cat(
            [frames.mean(dim=1), frames.max(dim=1).values, frames.std(dim=1)],
            dim=-1,
        )
        if not bool(torch.isfinite(pooled).all()):
            raise RuntimeError(f'WavLM 局部身份特征在 {target} 上含 NaN/Inf')
        return pooled

    base_step = (adaptive_batch_size(cur_device, 32, tier_8gb=64, tier_16gb=96, tier_24gb=128)
                 if batch_size is None else max(1, int(batch_size)))
    for length, group in sorted(groups.items(), reverse=True):
        step = base_step
        if batch_size is None and cur_device.type == 'cuda':
            step = batch_size_for_length(step, length, getattr(encoder, '_oom_sample_budget', None))
        offset = 0
        while offset < len(group):
            chunk = group[offset : offset + step]
            data = processor(
                [w.numpy() for _, w in chunk],
                sampling_rate=16000,
                return_tensors="pt",
            )
            if cur_device.type == 'cuda':
                try:
                    pooled, encoder._local_disable_cudnn = cuda_with_fp32_retry(
                        infer, disable_cudnn=getattr(encoder, '_local_disable_cudnn', False),
                        label='WavLM 局部身份特征', logger=LOGGER)
                except Exception as err:
                    oom = is_memory_error(err)
                    if not oom and not isinstance(err, RuntimeError):
                        raise
                    if not oom:
                        LOGGER.warning('WavLM 局部身份特征禁用 cuDNN 后仍异常，永久切换至 FP32 CPU：%s', err)
                    pooled = None
                if pooled is None:
                    if oom and len(chunk) > 1:
                        step = ModelPool._halve_cuda_batch(len(chunk), 'WavLM 局部身份特征')
                        encoder._oom_sample_budget = reduced_batch_budget(
                            getattr(encoder, '_oom_sample_budget', None), step, length)
                        continue
                    if oom:
                        pooled, cur_device = run_single_torch_cpu(
                            encoder, cur_device, 'WavLM 局部身份特征', lambda cpu: infer(True, cpu))
                    else:
                        encoder.to("cpu", dtype=torch.float32)
                        cur_device = torch.device("cpu")
                        encoder._local_force_cpu_fallback = True
                        ModelPool._release_cuda_cache()
                        pooled = infer(True)
            else:
                pooled = infer(True)
            for (orig_idx, _), vec in zip(chunk, pooled):
                outputs[orig_idx] = vec
            offset += len(chunk)
    return torch.stack([vector.to(cur_device) for vector in outputs if vector is not None], dim=0)


@torch.no_grad()
def score_window(models: tuple, wave: torch.Tensor) -> float:
    return score_windows(models, [wave], batch_size=1)[0]


@torch.no_grad()
def score_windows(models: tuple, waves: list[torch.Tensor], batch_size: int | None = None) -> list[float]:
    if not waves:
        return []
    encoder, processor, classifier, _threshold, device = models
    padded = []
    for w in waves:
        flat = w.flatten()
        padded.append(torch.nn.functional.pad(flat, (0, 8000 - flat.numel())) if flat.numel() < 8000 else flat)
    if getattr(encoder, '_local_identity_engine', False):
        return encoder.score_batch(classifier, padded, batch_size=batch_size)
    pooled = pooled_features_batch(encoder, processor, device, padded, batch_size=batch_size)
    classifier.to(pooled.device)
    logits = classifier(pooled).detach().float().cpu().flatten()
    return [float(v) for v in logits]


class ReferenceConditionedClassifier(torch.nn.Module):
    """A universal metric: the same query changes identity with its reference.

    No speaker ID or reference hash is baked into the checkpoint. Calibration
    thresholds operate on the shared projected query/reference cosine scale.
    """
    def __init__(self, projection, reference_vectors, *, calibration=None, relational=False):
        super().__init__()
        self.projection = projection
        self.register_buffer('references', torch.nn.functional.normalize(reference_vectors, dim=-1), persistent=False)
        self.calibration = calibration
        self.relational = relational

    def forward(self, pooled):
        width = pooled.shape[-1] // 3
        stats = torch.cat((pooled[..., :width], pooled[..., -width:]), dim=-1)
        query = torch.nn.functional.normalize(self.projection(stats), dim=-1)
        from .set_relational import SetRelationalScorer, calibrated_logits
        if self.relational:
            score = SetRelationalScorer()(query, self.references)
        else:
            scores = query @ self.references.T
            score = scores.topk(min(2, len(self.references)), dim=-1).values.mean(-1)
        return calibrated_logits(score, self.calibration)


@torch.no_grad()
def reference_conditioned_classifier(encoder, processor, device, paths, *, calibration=None, relational=False):
    from .audio import load_mono
    ref_slices = []
    for path in paths:
        wave = load_mono(path, 16000)
        if wave.numel() < 8000:
            wave = torch.nn.functional.pad(wave, (0, 8000 - wave.numel()))
        for offset in window_starts(len(wave), window=min(28800, len(wave)), hop=14400):
            ref_slices.append(wave[offset:offset+28800])
    if not ref_slices:
        raise ValueError('参考音频没有可用的声纹特征')
    ref_batch = adaptive_batch_size(device, 16, tier_8gb=32, tier_16gb=48, tier_24gb=64)
    pooled_all = pooled_features_batch(encoder, processor, device, ref_slices, batch_size=ref_batch)
    width = pooled_all.shape[-1] // 3
    encoder.feature_extractor.to(pooled_all.device)
    vectors = [
        encoder.feature_extractor(torch.cat((row[:width], row[-width:])))
        for row in pooled_all
    ]
    return ReferenceConditionedClassifier(encoder.feature_extractor, torch.stack(vectors),
        calibration=calibration, relational=relational).to(pooled_all.device).eval()


def negative_window_evidence(windows: list[dict]) -> float | None:
    """Require two adjacent voiced windows, never a loud whole-clip mean."""
    pairs = []
    for left, right in zip(windows, windows[1:]):
        if not left["voiced"] or not right["voiced"]:
            continue
        if right["start"] > left["end"] or right["start"] <= left["start"]:
            continue
        scores = (left["score"], right["score"])
        if all(score is not None and math.isfinite(score) for score in scores):
            pairs.append(max(scores))
    return min(pairs) if pairs else None


def audit_candidates(
    accepted: list[CandidateSentence], rejected: list[CandidateSentence],
    waveform: torch.Tensor, scorer, threshold: float, *, model_sha256: str = "",
    min_output_seconds: float = 1.2,
) -> tuple[int, list[dict]]:
    """Withdraw a candidate only for calibrated, sustained negative evidence.

    When the veto fires but the clip also contains a sustained positive run
    long enough to stand alone, a trim proposal is returned so the caller can
    re-verify and keep the clean part instead of losing it with the whole
    clip. No timestamps, review labels or transcript text enter the decision.
    The caller must bind the classifier to the current target reference files.
    """
    if not math.isfinite(threshold):
        raise ValueError("Negative threshold must be finite")
    removed = 0
    proposals: list[dict] = []
    for candidate in list(accepted):
        start = max(0, int(candidate.start * 16000))
        end = min(len(waveform), int(candidate.end * 16000))
        wave = waveform[start:end]
        windows = []
        for offset in window_starts(len(wave)):
            local = wave[offset:offset + 8000]
            voiced = bool(torch.isfinite(local).all()) and float(local.square().mean()) >= 1e-8
            score = float(scorer(local)) if voiced else None
            windows.append({
                "start": candidate.start + offset / 16000,
                "end": candidate.start + (offset + 8000) / 16000,
                "score": score if score is not None and math.isfinite(score) else None,
                "voiced": voiced,
            })
        evidence = negative_window_evidence(windows)
        veto = evidence is not None and evidence <= threshold
        candidate.diagnostics["local_classifier_audit"] = {
            "model_sha256": model_sha256, "span": [candidate.start, candidate.end],
            "reject_threshold": threshold, "negative_evidence": evidence,
            "rejected": veto, "windows": windows,
        }
        if not veto:
            continue
        proposal = positive_run_proposal(candidate, windows, threshold,
                                         min_output_seconds)
        candidate.accepted = False
        candidate.reject_reason = "局部声学分类器确认持续非目标声音"
        if proposal is not None:
            candidate.diagnostics["classifier_trim_proposal"] = proposal
        candidate.audio_file = candidate.text_file = candidate.video_file = ""
        accepted.remove(candidate)
        rejected.append(candidate)
        removed += 1
        if proposal is not None:
            proposals.append({
                "source": candidate,
                "span": proposal["span"],
                "parent_span": [candidate.start, candidate.end],
                "windows": proposal["windows"],
            })
    return removed, proposals


def positive_run_proposal(
    candidate: CandidateSentence, windows: list[dict], threshold: float,
    min_output_seconds: float,
) -> dict | None:
    """Longest sustained above-threshold window run inside a vetoed clip.

    Only windows scoring above the veto threshold count toward the run; the
    returned span covers exactly that run, so the sustained negative region
    the veto found is never carried into the proposed export.
    """
    best: list[dict] = []
    run: list[dict] = []
    for window in windows:
        score = window.get("score")
        if (window.get("voiced") and score is not None
                and math.isfinite(score) and score > threshold):
            run.append(window)
            continue
        if len(run) > len(best):
            best = run
        run = []
    if len(run) > len(best):
        best = run
    if len(best) < 2:
        return None
    span_start, span_end = best[0]["start"], best[-1]["end"]
    if span_end - span_start < min_output_seconds:
        return None
    if span_start <= candidate.start + 0.02 and span_end >= candidate.end - 0.02:
        # The run covers the whole clip; nothing would be removed.
        return None
    return {"span": [span_start, span_end], "windows": len(best)}
