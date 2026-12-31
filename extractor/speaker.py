from __future__ import annotations

import contextlib
import copy
import gc
import logging
import math
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Iterable, Literal, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

from .config import CAMPLUS_MODEL, SV_CODE, SV_MODEL, WAVLM_SV_MODEL, WESPEAKER_MODEL
from .audio import load_mono
from .model_pool import (ModelPool, adaptive_batch_size, batch_size_for_length, is_memory_error,
                         is_ort_fallback_error, onnx_primary_provider, pooled_encoder, reduced_batch_budget,
                         run_single_onnx_cpu, run_single_torch_cpu)
from .feature_bus import shared_fbank, shared_fbank_centered
from .types import TimeSpan


LOGGER = logging.getLogger(__name__)


def optional_speaker_call(model, operation, *args, **kwargs):
    """Keep a failed optional encoder from changing the base speaker decision."""
    try:
        return operation(*args, **kwargs)
    except Exception as exc:
        LOGGER.warning("%s 可选声纹复核不可用，跳过本次补救：%s", model, exc)
        return None


def wavlm_features(factory, waves, **kwargs):
    pair = optional_speaker_call("WavLM", factory)
    if pair is None:
        return None
    encoder, profile = pair
    embeddings = optional_speaker_call("WavLM", encoder._embeddings_from_waveforms, waves, **kwargs)
    return (profile, embeddings) if embeddings is not None else None


SpeakerMatchTier = Literal[
    "short_strong",
    "strong",
    "balanced",
    "tertiary",
    "raw_rescue",
    "recall",
    "weak",
    "rejected",
]


@dataclass
class SpeakerProfile:
    embeddings: torch.Tensor
    centroid: torch.Tensor
    reference_scores: list[float]
    suggested_threshold: float
    reference_floor: float
    calibration_base: float
    reference_indexes: tuple[int, ...] = ()


@dataclass
class SpeakerDecision:
    accepted: bool
    score: float
    window_min_score: float
    window_p20_score: float
    vote_ratio: float
    window_vote_ratio: float
    window_scores: list[float]
    reference_median_score: float = 0.0
    reference_max_score: float = 0.0
    reference_spread: float = 0.0
    embedding: torch.Tensor | None = field(default=None, repr=False, compare=False)


@dataclass
class SpeakerMatchDecision:
    accepted: bool
    primary: SpeakerDecision
    match_mode: str
    secondary: SpeakerDecision | None = None
    tier: SpeakerMatchTier = "rejected"
    merge_only: bool = False
    paired_reference_median: float = 0.0
    diagnostics: dict[str, float | str | bool] = field(default_factory=dict)
    # ``primary`` and ``secondary`` always refer to the UVR/stem channel so
    # existing callers remain stem-authoritative.  These optional fields hold
    # evidence from the corresponding original (unseparated) clip.
    raw_primary: SpeakerDecision | None = field(
        default=None, repr=False, compare=False
    )
    raw_secondary: SpeakerDecision | None = field(
        default=None, repr=False, compare=False
    )
    raw_tier: SpeakerMatchTier | None = field(default=None, compare=False)


@dataclass
class SpeakerMatchProfile:
    primary: SpeakerProfile
    reference_paths: list[Path]
    base_threshold: float
    # Independent profile made from original references.  It is optional so
    # old callers can continue using the UVR-only profile and explicitly opt
    # into dual-channel rescue when raw references are available.
    raw_primary: SpeakerProfile | None = None
    raw_secondary: CAMPlusProfile | None = None
    raw_reference_paths: list[Path] = field(default_factory=list)


@dataclass
class CAMPlusProfile:
    embeddings: torch.Tensor
    centroid: torch.Tensor
    reference_scores: list[float]
    reference_indexes: tuple[int, ...] = ()


@dataclass
class WavLMProfile:
    embeddings: torch.Tensor
    centroid: torch.Tensor
    reference_scores: list[float]
    acceptance_floor: float
    reference_indexes: tuple[int, ...] = ()


@dataclass
class WavLMDecision:
    score: float
    reference_median_score: float
    reference_max_score: float
    window_min_score: float
    window_p20_score: float
    window_scores: list[float]


@dataclass
class WeSpeakerProfile:
    embeddings: torch.Tensor
    centroid: torch.Tensor
    reference_scores: list[float]
    reference_indexes: tuple[int, ...] = ()


@dataclass
class WeSpeakerDecision:
    score: float
    reference_max_score: float
    window_min_score: float
    window_p20_score: float
    window_scores: list[float]


@dataclass
class ExclusionSpeakerProfile:
    label: str
    primary: SpeakerProfile
    secondary: CAMPlusProfile
    reference_paths: list[Path] = field(default_factory=list)
    quaternary: WeSpeakerProfile | None = None
    # Optional original-channel negative profile.  Raw rescue is never
    # allowed to bypass a supplied exclusion person, so the two channels are
    # tracked independently here as well.
    raw_primary: SpeakerProfile | None = None
    raw_secondary: CAMPlusProfile | None = None
    raw_reference_paths: list[Path] = field(default_factory=list)


@dataclass(frozen=True)
class SpeakerBoundary:
    """A locally detected change of speaker.

    ``primary_similarity`` and ``secondary_similarity`` are cosine scores
    between the audio immediately before and after ``time``.  They are kept
    in the result so callers can inspect borderline decisions without having
    to run the expensive embedding pass again.
    """

    time: float
    primary_similarity: float
    secondary_similarity: float | None
    confidence: float
    primary_drop: float = 0.0
    secondary_drop: float = 0.0
    scale_votes: int = 1
    scale_contexts: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "time": round(float(self.time), 5),
            "primary_similarity": round(float(self.primary_similarity), 5),
            "secondary_similarity": (
                None
                if self.secondary_similarity is None
                else round(float(self.secondary_similarity), 5)
            ),
            "confidence": round(float(self.confidence), 5),
            "primary_drop": round(float(self.primary_drop), 5),
            "secondary_drop": round(float(self.secondary_drop), 5),
            "scale_votes": int(self.scale_votes),
            "scale_contexts": [
                round(float(value), 3) for value in self.scale_contexts
            ],
        }


@dataclass(frozen=True)
class SpeakerSplitResult:
    """Detailed result for diagnostics; ``split_speaker_spans`` returns only spans."""

    spans: tuple[TimeSpan, ...]
    boundaries: tuple[SpeakerBoundary, ...]


from .embedding_reuse import cached_batch, configure_cache


def _sanitize_waveform_for_embedding(waveform: torch.Tensor) -> torch.Tensor:
    wave = waveform.detach().float().cpu().flatten()
    if wave.numel() == 0 or bool(torch.isfinite(wave).all()):
        return wave
    LOGGER.warning("声纹输入波形含 NaN/Inf，将异常采样点置零 (samples=%d)", wave.numel())
    return torch.nan_to_num(wave, nan=0.0, posinf=0.0, neginf=0.0)


def _validate_state_dict_tensors(state: object, model_label: str, path: Path, *,
                                 sanitize_num_batches_tracked: bool = True):
    if not isinstance(state, dict):
        return state
    checked = copy.copy(state)  # Keep OrderedDict state_dict version metadata.
    damaged = []
    for key, tensor in state.items():
        if not isinstance(tensor, torch.Tensor):
            continue
        if sanitize_num_batches_tracked and (key == "num_batches_tracked"
                                             or key.endswith(".num_batches_tracked")):
            if tensor.is_floating_point() or not bool(torch.isfinite(tensor).all()):
                checked[key] = torch.zeros((), dtype=torch.long)
        elif not bool(torch.isfinite(tensor).all()):
            damaged.append(key)
            if len(damaged) == 5:
                break
    if damaged:
        raise RuntimeError(f"{model_label} 权重含非有限值 ({', '.join(damaged)})：{path}。"
                           "模型权重文件可能已损坏，请在设置页重新下载或修复。")
    return checked


def _autocast_off(device: torch.device):
    if device.type == "cuda":
        return torch.autocast("cuda", enabled=False)
    return contextlib.nullcontext()


def _valid_embedding_mask(raw: torch.Tensor) -> torch.Tensor:
    norms = raw.float().norm(p=2, dim=1)
    return torch.isfinite(raw).all(dim=1) & torch.isfinite(norms) & (norms > 1e-8)


def _runtime_device_summary(device: torch.device | str) -> str:
    gpu = "CPU-only"
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(device if str(device).startswith("cuda:") else None)
    return (f"device={device}, torch={torch.__version__}, cuda={torch.version.cuda}, "
            f"cudnn={torch.backends.cudnn.version()}, gpu={gpu}")


def _embedding_failure_detail(raw: torch.Tensor, *, label: str, device: torch.device | str,
                              input_shape: tuple[int, ...], extra: str = "") -> str:
    values = raw.detach().float().cpu()
    if values.ndim == 2 and values.shape[0] > 1:
        norm = f"min_norm={values.norm(p=2, dim=1).min().item():.6g}"
    else:
        norm = f"norm={values.norm().item():.6g}"
    detail = (f"{label}, {_runtime_device_summary(device)}, input_shape={tuple(input_shape)}, "
              f"output_shape={tuple(values.shape)}, nan_count={values.isnan().sum().item()}, "
              f"inf_count={values.isinf().sum().item()}, {norm}")
    return f"{detail}, {extra}" if extra else detail


def _pin_torch_encoder_cpu(owner, model: torch.nn.Module) -> torch.device:
    device = torch.device("cpu")
    model.to(device="cpu", dtype=torch.float32)
    if owner is not None:
        owner.device = device
        owner._force_cpu_fallback = True
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return device


def _torch_embedding_device(owner, model, device) -> torch.device:
    run_device = torch.device("cpu" if getattr(owner, "_force_cpu_fallback", False) else device)
    if run_device.type == "cpu" and isinstance(model, torch.nn.Module):
        parameter = next(model.parameters(), None)
        if parameter is not None and parameter.is_cuda:
            model.to(device="cpu", dtype=torch.float32)
    return run_device


@torch.inference_mode()
def _checked_torch_batch(model, owner, device, label, inputs, *, forward, single_input):
    """Run CPU input tensors as one batch. Rebuild only failed rows for retries."""
    def infer(cpu_inputs, *, without_cudnn=False):
        cudnn = (torch.backends.cudnn.flags(enabled=False, allow_tf32=False)
                 if without_cudnn else contextlib.nullcontext())
        with _autocast_off(device), cudnn:
            return forward(*(value.to(device) for value in cpu_inputs)).float()

    batch_without_cudnn = device.type == "cuda" and getattr(owner, "_disable_cudnn", False)
    batch_len = len(inputs[0])
    try:
        raw = infer(inputs, without_cudnn=batch_without_cudnn)
    except RuntimeError as exc:
        if device.type != "cuda" or is_memory_error(exc) or batch_len == 0:
            raise
        LOGGER.warning("%s CUDA 批量推理异常 (cuDNN disabled=%s)，进入逐条恢复：%s",
                       label, batch_without_cudnn, exc)
        batch_error = str(exc)
        failed = range(batch_len)
        failed_rows = None
        embeddings = None
    else:
        valid = _valid_embedding_mask(raw)
        embeddings = F.normalize(raw, p=2, dim=1).cpu()
        if bool(valid.all()):
            return embeddings, device
        failed = (~valid).nonzero(as_tuple=True)[0].tolist()
        failed_rows = raw[~valid].cpu()
        del raw

    for position, index in enumerate(failed):
        single = single_input(index)
        previous = failed_rows[position:position + 1] if failed_rows is not None else None
        recovered = None
        if device.type == "cuda" and not batch_without_cudnn:
            retry_with_cudnn = failed_rows is not None and batch_len > 1 and not getattr(owner, "_disable_cudnn", False)
            for without_cudnn in ((False, True) if retry_with_cudnn else (True,)):
                try:
                    candidate = infer(single, without_cudnn=without_cudnn)
                    if bool(_valid_embedding_mask(candidate).all()):
                        recovered = candidate.cpu()
                    else:
                        previous = candidate.cpu()
                except RuntimeError as exc:
                    if is_memory_error(exc):
                        raise
                    LOGGER.warning("%s 单条 CUDA 推理失败 (cuDNN disabled=%s): %s",
                                   label, without_cudnn, exc)
                if recovered is not None:
                    if without_cudnn and not getattr(owner, "_disable_cudnn", False):
                        owner._disable_cudnn = True
                        LOGGER.warning("%s 禁用 cuDNN 后恢复有效声纹，后续 GPU 推理将禁用 cuDNN", label)
                    break
        if recovered is None:
            if device.type == "cuda":
                if previous is None:
                    detail = (f"{label}, device={device}, input_shape={tuple(single[0].shape)}, "
                              f"batch_row={index}, batch_error={batch_error}")
                else:
                    detail = _embedding_failure_detail(previous, label=label, device=device,
                                                       input_shape=single[0].shape, extra=f"batch_row={index}")
                LOGGER.warning("CUDA 声纹异常，将此编码器固定至 FP32 CPU：%s", detail)
                device = _pin_torch_encoder_cpu(owner, model)
            recovered = infer(single)
            if not bool(_valid_embedding_mask(recovered).all()):
                detail = _embedding_failure_detail(recovered, label=label, device=device,
                                                   input_shape=single[0].shape, extra=f"batch_row={index}")
                raise ValueError(f"FP32 CPU 声纹仍无效：{detail}")
        if embeddings is None:
            embeddings = recovered.new_empty((batch_len, recovered.shape[-1]))
        embeddings[index] = F.normalize(recovered, p=2, dim=1)[0]
    return embeddings, device


def _torch_embedding_batch(model, owner, device, label, inputs, *, forward, single_input):
    def checked(target):
        return _checked_torch_batch(model, owner, target, label, inputs,
                                    forward=forward, single_input=single_input)

    try:
        return checked(device)
    except Exception as error:
        if device.type != "cuda" or getattr(owner, "_force_cpu_fallback", False) or not is_memory_error(error):
            raise
        if len(inputs[0]) > 1:
            return None, device
    return run_single_torch_cpu(model, device, label, lambda cpu: checked(cpu)[0], owner=owner)


def _embed_fbank_batches(model, device, waveforms, fbank, batch_size, progress, *,
                         owner=None, model_name: str = ""):
    """Batch identical fbank shapes and return vectors in waveform order."""
    if not waveforms:
        return torch.empty((0, 0))
    if owner is None:
        owner = SimpleNamespace()
    label = model_name or type(model).__name__
    run_device = _torch_embedding_device(owner, model, device)
    groups: dict[int, list[tuple[int, torch.Tensor]]] = {}
    for index, waveform in enumerate(waveforms):
        wave = _sanitize_waveform_for_embedding(waveform)
        if wave.numel() < 8000:
            wave = F.pad(wave, (0, 8000 - wave.numel()))
        feature = fbank(wave)
        if not bool(torch.isfinite(feature).all()):
            feature = fbank(wave.clone())
            if not bool(torch.isfinite(feature).all()):
                raise ValueError(
                    f"{label} fbank 独立重算后仍含 NaN/Inf (waveform={index}, samples={wave.numel()}, "
                    f"nan_count={torch.isnan(feature).sum().item()}, inf_count={torch.isinf(feature).sum().item()})"
                )
            LOGGER.warning("%s fbank 含 NaN/Inf，绕过共享特征总线独立重算后已恢复 (waveform=%d, samples=%d)",
                           label, index, wave.numel())
        groups.setdefault(feature.shape[0], []).append((index, feature))

    output = [None] * len(waveforms)
    base_step = owner._default_batch_size() if batch_size is None else max(1, int(batch_size))
    completed = 0
    with torch.inference_mode():
        for frames in sorted(groups, reverse=True):
            step = base_step
            if batch_size is None and run_device.type == "cuda":
                step = batch_size_for_length(step, frames, getattr(owner, "_oom_frame_budget", None))
            group = groups[frames]
            offset = 0
            while offset < len(group):
                batch = group[offset:offset + step]
                features_cpu = torch.stack([feature for _, feature in batch]).float().contiguous()
                embeddings, run_device = _torch_embedding_batch(
                    model, owner, run_device, label, (features_cpu,), forward=model,
                    single_input=lambda i: (features_cpu[i:i + 1].contiguous(),),
                )
                del features_cpu
                if embeddings is None:
                    step = ModelPool._halve_cuda_batch(len(batch), label)
                    if batch_size is None:
                        owner._oom_frame_budget = reduced_batch_budget(
                            getattr(owner, "_oom_frame_budget", None), step, frames)
                    continue
                for (index, _), embedding in zip(batch, embeddings):
                    output[index] = embedding
                offset += len(batch)
                completed += len(batch)
                if progress is not None:
                    progress(completed, len(waveforms))
    return torch.stack(output)


class SpeakerVerifier:
    _supports_variable_wave_batch = True

    def __init__(self, device: str = "cuda") -> None:
        self.device = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else "cpu")
        code_path = str(SV_CODE)
        if code_path not in sys.path:
            sys.path.insert(0, code_path)
        from ERes2NetV2 import ERes2NetV2

        self.kaldi = __import__("kaldi")
        state = torch.load(SV_MODEL, map_location="cpu", weights_only=False)
        state = _validate_state_dict_tensors(state, "ERes2NetV2", SV_MODEL)
        model = ERes2NetV2(baseWidth=24, scale=4, expansion=4)
        model.load_state_dict(state)
        self.model = model.float().eval().to(self.device)
        configure_cache(self, SV_MODEL)

    def _default_batch_size(self) -> int:
        return adaptive_batch_size(self.device, 48, tier_8gb=96, tier_16gb=160, tier_24gb=256)

    def close(self) -> None:
        if hasattr(self, "model"):
            del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @cached_batch
    def _embeddings_from_waveforms(
        self,
        waveforms: Sequence[torch.Tensor],
        batch_size: int | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> torch.Tensor:
        def feature(waveform):
            return shared_fbank(waveform, lambda wave: self.kaldi.fbank(
                wave.unsqueeze(0), num_mel_bins=80, sample_frequency=16000, dither=0,
            ), 'eres-kaldi-80-v1')

        return _embed_fbank_batches(self.model, self.device, waveforms, feature, batch_size, progress,
                                    owner=self, model_name=type(self).__name__)

    def _embedding_from_waveform(self, waveform: torch.Tensor) -> torch.Tensor:
        return self._embeddings_from_waveforms([waveform], batch_size=1)[0]

    def embedding_from_file(self, path: Path) -> torch.Tensor:
        return self._embedding_from_waveform(load_mono(path, 16000))

    def build_profile(self, reference_paths: list[Path], base_threshold: float) -> SpeakerProfile:
        if not reference_paths:
            raise ValueError("至少需要一段参考音频")
        raw = torch.stack([self.embedding_from_file(path) for path in reference_paths])
        reference_indexes = torch.arange(len(raw))
        keep = self._reference_core_mask(raw, floor=0.50)
        if int(keep.sum()) >= 2:
            raw = raw[keep]
            reference_indexes = reference_indexes[keep]
        centroid = F.normalize(raw.mean(dim=0), dim=0)
        scores = raw @ centroid

        low_reference = float(torch.quantile(scores, 0.10)) if len(scores) > 1 else float(scores[0])
        # Cross-language dialogue, emotional delivery and vocal separation can
        # lower target scores substantially. Calibrate from reference cohesion
        # while letting the UI strictness add only a small conservative bias.
        reference_floor = min(0.68, max(0.52, low_reference - 0.22))
        calibration_base = min(0.70, max(0.66, low_reference - 0.14))
        suggested = max(base_threshold, calibration_base)
        return SpeakerProfile(
            embeddings=raw,
            centroid=centroid,
            reference_scores=[round(float(value), 5) for value in scores],
            suggested_threshold=round(suggested, 4),
            reference_floor=round(reference_floor, 4),
            calibration_base=round(calibration_base, 4),
            reference_indexes=tuple(int(value) for value in reference_indexes.tolist()),
        )

    @staticmethod
    def _reference_core_mask(raw: torch.Tensor, floor: float) -> torch.Tensor:
        """Keep references that agree with the rest of the reference set.

        Centroid filtering is self-reinforcing: one bad clip moves the centroid
        toward itself and makes good clips look less similar.  A leave-one-out
        pairwise median is robust to that failure and gives both speaker models
        the same definition of a usable reference core.
        """

        count = int(raw.shape[0])
        if count < 4:
            return torch.ones(count, dtype=torch.bool)
        pairwise = raw @ raw.T
        diagonal = torch.eye(count, dtype=torch.bool, device=raw.device)
        pairwise = pairwise.masked_fill(diagonal, float("nan"))
        cohesion = torch.nanmedian(pairwise, dim=1).values
        center = torch.median(cohesion)
        mad = torch.median(torch.abs(cohesion - center))
        cutoff = max(float(floor), float(center - max(0.08, 3.0 * float(mad))))
        keep = cohesion >= cutoff
        if int(keep.sum()) < 2:
            _, indexes = torch.topk(cohesion, k=min(2, count))
            keep = torch.zeros(count, dtype=torch.bool, device=raw.device)
            keep[indexes] = True
        return keep

    def verify(
        self,
        candidate_path: Path,
        profile: SpeakerProfile,
        threshold: float,
        window_seconds: float = 1.8,
        hop_seconds: float = 0.9,
    ) -> SpeakerDecision:
        return self.verify_waveform(
            load_mono(candidate_path, 16000),
            profile,
            threshold,
            window_seconds=window_seconds,
            hop_seconds=hop_seconds,
        )

    def verify_waveform(
        self,
        waveform: torch.Tensor,
        profile: SpeakerProfile,
        threshold: float,
        window_seconds: float = 1.8,
        hop_seconds: float = 0.9,
    ) -> SpeakerDecision:
        whole = self._embedding_from_waveform(waveform)
        score = float(whole @ profile.centroid)
        reference_scores = profile.embeddings @ whole
        reference_median = float(reference_scores.median())
        reference_max = float(reference_scores.max())
        vote_floor = threshold - 0.10
        vote_ratio = float((reference_scores >= vote_floor).float().mean())

        window_size = int(window_seconds * 16000)
        hop = int(hop_seconds * 16000)
        windows: list[torch.Tensor] = []
        if waveform.numel() <= window_size:
            windows = [waveform]
        else:
            starts = list(range(0, max(1, waveform.numel() - window_size + 1), hop))
            last = waveform.numel() - window_size
            if not starts or starts[-1] != last:
                starts.append(last)
            for start in starts:
                part = waveform[start : start + window_size]
                rms = torch.sqrt(torch.mean(part.square()) + 1e-12)
                if float(20 * torch.log10(rms + 1e-12)) > -48.0:
                    windows.append(part)
        if not windows:
            windows = [waveform]

        window_embeddings = self._embeddings_from_waveforms(windows)
        window_scores = [float(value) for value in window_embeddings @ profile.centroid]
        window_tensor = torch.tensor(window_scores)
        minimum = float(window_tensor.min())
        p20 = float(torch.quantile(window_tensor, 0.20))
        window_vote_ratio = float((window_tensor >= threshold - 0.12).float().mean())
        accepted = (
            score >= threshold
            and p20 >= threshold - 0.18
            and window_vote_ratio >= 0.55
            and vote_ratio >= 0.40
        )
        return SpeakerDecision(
            accepted=accepted,
            score=round(score, 5),
            window_min_score=round(minimum, 5),
            window_p20_score=round(p20, 5),
            vote_ratio=round(vote_ratio, 5),
            window_vote_ratio=round(window_vote_ratio, 5),
            window_scores=[round(value, 5) for value in window_scores],
            reference_median_score=round(reference_median, 5),
            reference_max_score=round(reference_max, 5),
            reference_spread=round(reference_max - reference_median, 5),
            embedding=whole,
        )


class CAMPlusVerifier:
    """Independent VoxCeleb verifier used only for conservative border cases."""

    _supports_variable_wave_batch = True

    def __init__(self, device: str = "cuda") -> None:
        self.device = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else "cpu")
        from funasr.models.campplus.model import CAMPPlus

        state = torch.load(CAMPLUS_MODEL, map_location="cpu", weights_only=False)
        if (
            isinstance(state, dict)
            and isinstance(state.get("state_dict"), dict)
            and "xvector.dense.linear.weight" not in state
        ):
            state = state["state_dict"]
        state = _validate_state_dict_tensors(state, "CAM++", CAMPLUS_MODEL)
        dense_w = state.get("xvector.dense.linear.weight") if isinstance(state, dict) else None
        embedding_size = (
            int(dense_w.shape[0])
            if isinstance(dense_w, torch.Tensor) and dense_w.ndim >= 1 and int(dense_w.shape[0]) > 0
            else 512
        )
        self.embedding_size = embedding_size
        model = CAMPPlus(feat_dim=80, embedding_size=embedding_size)
        model.load_state_dict(state)
        self.model = model.float().eval().to(self.device)
        configure_cache(self, CAMPLUS_MODEL)

    def _default_batch_size(self) -> int:
        return adaptive_batch_size(self.device, 64, tier_8gb=128, tier_16gb=192, tier_24gb=256)

    def close(self) -> None:
        if hasattr(self, "model"):
            del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @cached_batch
    def _embeddings_from_waveforms(
        self,
        waveforms: Sequence[torch.Tensor],
        batch_size: int | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> torch.Tensor:
        def feature(waveform):
            return shared_fbank_centered(waveform, lambda wave: torchaudio.compliance.kaldi.fbank(
                wave.unsqueeze(0), num_mel_bins=80, sample_frequency=16000,
            ), 'torchaudio-kaldi-80-v1')

        return _embed_fbank_batches(self.model, self.device, waveforms, feature, batch_size, progress,
                                    owner=self, model_name=type(self).__name__)

    def _embedding_from_waveform(self, waveform: torch.Tensor) -> torch.Tensor:
        return self._embeddings_from_waveforms([waveform], batch_size=1)[0]

    def embedding_from_file(self, path: Path) -> torch.Tensor:
        return self._embedding_from_waveform(load_mono(path, 16000))

    def build_profile(
        self,
        reference_paths: list[Path],
        reference_indexes: Sequence[int] | None = None,
    ) -> CAMPlusProfile:
        all_raw = torch.stack([self.embedding_from_file(path) for path in reference_paths])
        if reference_indexes is None:
            selected = SpeakerVerifier._reference_core_mask(all_raw, floor=0.35)
            reference_indexes_tensor = torch.arange(len(all_raw))[selected]
        else:
            reference_indexes_tensor = torch.tensor(
                list(reference_indexes), dtype=torch.long
            )
            if reference_indexes_tensor.numel() == 0:
                raise ValueError("至少需要一段有效参考音频")
            selected = reference_indexes_tensor
        raw = all_raw[selected]
        centroid = F.normalize(raw.mean(dim=0), dim=0)
        scores = raw @ centroid
        return CAMPlusProfile(
            embeddings=raw,
            centroid=centroid,
            reference_scores=[round(float(value), 5) for value in scores],
            reference_indexes=tuple(int(value) for value in reference_indexes_tensor.tolist()),
        )

    def verify(
        self,
        candidate_path: Path,
        profile: CAMPlusProfile,
        threshold: float,
        window_seconds: float = 1.8,
        hop_seconds: float = 0.9,
    ) -> SpeakerDecision:
        return self.verify_waveform(
            load_mono(candidate_path, 16000),
            profile,
            threshold,
            window_seconds=window_seconds,
            hop_seconds=hop_seconds,
        )

    def verify_waveform(
        self,
        waveform: torch.Tensor,
        profile: CAMPlusProfile,
        threshold: float,
        window_seconds: float = 1.8,
        hop_seconds: float = 0.9,
    ) -> SpeakerDecision:
        whole = self._embedding_from_waveform(waveform)
        score = float(whole @ profile.centroid)
        reference_scores = profile.embeddings @ whole
        reference_median = float(reference_scores.median())
        reference_max = float(reference_scores.max())
        vote_ratio = float((reference_scores >= threshold - 0.08).float().mean())

        window_size = int(window_seconds * 16000)
        hop = int(hop_seconds * 16000)
        if waveform.numel() <= window_size:
            windows = [waveform]
        else:
            starts = list(range(0, max(1, waveform.numel() - window_size + 1), hop))
            last = waveform.numel() - window_size
            if not starts or starts[-1] != last:
                starts.append(last)
            windows = []
            for start in starts:
                part = waveform[start : start + window_size]
                rms = torch.sqrt(torch.mean(part.square()) + 1e-12)
                if float(20 * torch.log10(rms + 1e-12)) > -48.0:
                    windows.append(part)
        if not windows:
            windows = [waveform]

        window_embeddings = self._embeddings_from_waveforms(windows)
        window_scores = [float(value) for value in window_embeddings @ profile.centroid]
        window_tensor = torch.tensor(window_scores)
        minimum = float(window_tensor.min())
        p20 = float(torch.quantile(window_tensor, 0.20))
        window_vote_ratio = float((window_tensor >= threshold - 0.06).float().mean())
        accepted = (
            len(window_scores) >= 2
            and score >= threshold
            and p20 >= threshold - 0.04
            and window_vote_ratio >= 0.75
            and vote_ratio >= 0.40
        )
        return SpeakerDecision(
            accepted=accepted,
            score=round(score, 5),
            window_min_score=round(minimum, 5),
            window_p20_score=round(p20, 5),
            vote_ratio=round(vote_ratio, 5),
            window_vote_ratio=round(window_vote_ratio, 5),
            window_scores=[round(value, 5) for value in window_scores],
            reference_median_score=round(reference_median, 5),
            reference_max_score=round(reference_max, 5),
            reference_spread=round(reference_max - reference_median, 5),
            embedding=whole,
        )


class WavLMSpeakerVerifier:
    """WavLM x-vector verifier used only for dual-model disagreements."""

    def __init__(self, device: str = "cuda", *, role_key=None) -> None:
        from transformers import AutoFeatureExtractor, WavLMForXVector
        from .model_store import active_speaker_path

        self.device = torch.device(
            "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
        )
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            str(WAVLM_SV_MODEL), local_files_only=True
        )
        self.model = WavLMForXVector.from_pretrained(
            str(WAVLM_SV_MODEL), local_files_only=True,
            use_safetensors=active_speaker_path(WAVLM_SV_MODEL).suffix == '.safetensors'
        ).float().eval().to(self.device)
        configure_cache(self, active_speaker_path(WAVLM_SV_MODEL))

    def _default_batch_size(self) -> int:
        return adaptive_batch_size(self.device, 16, tier_8gb=32, tier_16gb=48, tier_24gb=64)

    def close(self) -> None:
        if hasattr(self, "model"):
            del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @cached_batch
    def _embeddings_from_waveforms(
        self,
        waveforms: Sequence[torch.Tensor],
        batch_size: int | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> torch.Tensor:
        if not waveforms:
            return torch.empty((0, 0))
        # Cache-free callers must also keep the scalar padding contract.
        by_length: dict[int, list[tuple[int, torch.Tensor]]] = {}
        for index, waveform in enumerate(waveforms):
            value = _sanitize_waveform_for_embedding(waveform)
            if value.numel() < 8000:
                value = F.pad(value, (0, 8000 - value.numel()))
            by_length.setdefault(value.numel(), []).append((index, value))

        def extract(batch):
            inputs = self.feature_extractor(
                [value.numpy() for value in batch],
                sampling_rate=16000,
                padding=True,
                return_tensors="pt",
            )
            attention_mask = inputs.get("attention_mask")
            values = (inputs["input_values"].float(),)
            return values if attention_mask is None else (*values, attention_mask)

        def forward(input_values, attention_mask=None):
            return self.model(input_values=input_values, attention_mask=attention_mask).embeddings

        run_device = _torch_embedding_device(self, self.model, self.device)
        if batch_size is None:
            resolved = self._default_batch_size()
            budget_seconds = adaptive_batch_size(run_device, 48, tier_8gb=96, tier_16gb=144, tier_24gb=192)
        else:
            resolved = max(1, int(batch_size))
        output = [None] * len(waveforms)
        completed = 0
        for length, prepared in sorted(by_length.items(), reverse=True):
            step = resolved
            if batch_size is None:
                step = batch_size_for_length(step, length, budget_seconds * 16000)
                if run_device.type == "cuda":
                    step = batch_size_for_length(step, length, getattr(self, "_oom_sample_budget", None))
            offset = 0
            while offset < len(prepared):
                rows = prepared[offset:offset + step]
                batch = [wave for _, wave in rows]
                embeddings, run_device = _torch_embedding_batch(
                    self.model, self, run_device, type(self).__name__, extract(batch),
                    forward=forward, single_input=lambda i: extract([batch[i]]),
                )
                if embeddings is None:
                    step = ModelPool._halve_cuda_batch(len(batch), type(self).__name__)
                    if batch_size is None:
                        self._oom_sample_budget = reduced_batch_budget(
                            getattr(self, "_oom_sample_budget", None), step, length)
                    continue
                for (index, _), embedding in zip(rows, embeddings):
                    output[index] = embedding
                offset += len(batch)
                completed += len(batch)
                if progress is not None:
                    progress(completed, len(waveforms))
        return torch.stack(output)

    def _embedding_from_waveform(self, waveform: torch.Tensor) -> torch.Tensor:
        return self._embeddings_from_waveforms([waveform], batch_size=1)[0]

    def build_profile(
        self,
        reference_paths: list[Path],
        reference_indexes: Sequence[int] | None = None,
    ) -> WavLMProfile:
        all_raw = self._embeddings_from_waveforms(
            [load_mono(path, 16000) for path in reference_paths]
        )
        if reference_indexes is None:
            selected = SpeakerVerifier._reference_core_mask(all_raw, floor=0.72)
            indexes = torch.arange(len(all_raw))[selected]
        else:
            indexes = torch.tensor(list(reference_indexes), dtype=torch.long)
            if indexes.numel() == 0:
                raise ValueError("至少需要一段有效参考音频")
        raw = all_raw[indexes]
        centroid = F.normalize(raw.mean(dim=0), p=2, dim=0)
        scores = raw @ centroid
        low_reference = (
            float(torch.quantile(scores, 0.10)) if len(scores) > 1 else float(scores[0])
        )
        # WavLM x-vector scores are tightly clustered near one for clean
        # references. Keep a bounded channel/emotion allowance for separated
        # episode audio; final rescue still requires CAM++ dominance.
        acceptance_floor = max(0.82, min(0.90, low_reference - 0.10))
        return WavLMProfile(
            embeddings=raw,
            centroid=centroid,
            reference_scores=[round(float(value), 5) for value in scores],
            acceptance_floor=round(acceptance_floor, 5),
            reference_indexes=tuple(int(value) for value in indexes.tolist()),
        )

    def verify_waveform(
        self,
        waveform: torch.Tensor,
        profile: WavLMProfile,
        window_seconds: float = 1.8,
        hop_seconds: float = 0.9,
    ) -> WavLMDecision:
        whole = self._embedding_from_waveform(waveform)
        score = float(whole @ profile.centroid)
        reference_scores = profile.embeddings @ whole

        window_size = int(window_seconds * 16000)
        hop = int(hop_seconds * 16000)
        if waveform.numel() <= window_size:
            windows = [waveform]
        else:
            starts = list(range(0, waveform.numel() - window_size + 1, hop))
            last = waveform.numel() - window_size
            if not starts or starts[-1] != last:
                starts.append(last)
            windows = []
            for start in starts:
                part = waveform[start : start + window_size]
                rms = torch.sqrt(torch.mean(part.square()) + 1e-12)
                if float(20 * torch.log10(rms + 1e-12)) > -48.0:
                    windows.append(part)
        if not windows:
            windows = [waveform]
        window_embeddings = self._embeddings_from_waveforms(windows)
        window_scores = window_embeddings @ profile.centroid
        return WavLMDecision(
            score=round(score, 5),
            reference_median_score=round(float(reference_scores.median()), 5),
            reference_max_score=round(float(reference_scores.max()), 5),
            window_min_score=round(float(window_scores.min()), 5),
            window_p20_score=round(float(torch.quantile(window_scores, 0.20)), 5),
            window_scores=[round(float(value), 5) for value in window_scores],
        )


class _InvalidEmbeddingError(ValueError):
    """WeSpeaker returned an invalid embedding batch."""


class WeSpeakerVerifier:
    """ONNX verifier with CUDA acceleration and CPU fallback."""

    SAMPLE_RATE = 16000
    MIN_FBANK_SAMPLES = 3200
    WINDOW_SECONDS = 3.0
    HOP_SECONDS = 1.5

    def __init__(self, device: str = "cuda") -> None:
        import onnxruntime
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = max(1, min(4, (torch.get_num_threads() or 1)))
        options.log_severity_level = 3
        options.enable_mem_pattern = False
        self._model_path = WESPEAKER_MODEL
        self._sess_options = options
        self._cpu_session = None
        self._force_cpu_fallback = False
        self._cuda_provider_options = {
            "cudnn_conv_algo_search": "HEURISTIC",
            "arena_extend_strategy": "kSameAsRequested",
        }
        providers: list = ["CPUExecutionProvider"]
        cuda_requested = str(device).startswith("cuda")
        if cuda_requested and "CUDAExecutionProvider" in onnxruntime.get_available_providers():
            providers.insert(0, ("CUDAExecutionProvider", self._cuda_provider_options))
        try:
            self.session = onnxruntime.InferenceSession(
                str(self._model_path), sess_options=self._sess_options, providers=providers)
        except Exception as exc:
            if len(providers) == 1 or is_memory_error(exc):
                raise
            self.session = self._new_cpu_session()
            self._force_cpu_fallback = True
            LOGGER.warning("WeSpeaker CUDA 会话初始化异常，永久切换至 CPU：%s", exc)
        self.device = self._ensure_provider()
        if cuda_requested and self.device != "CUDAExecutionProvider" and not self._force_cpu_fallback:
            self._force_cpu_fallback = True
            LOGGER.warning("WeSpeaker 初始化时 ORT 未启用 CUDA，永久切换至 CPU")
        configure_cache(self, self._model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def _default_batch_size(self) -> int:
        return adaptive_batch_size(self.device, 64, tier_8gb=128, tier_16gb=192, tier_24gb=256)

    def _primary_provider(self) -> str:
        return onnx_primary_provider(self.session)

    def _ensure_provider(self) -> str:
        provider = self._primary_provider()
        if provider:
            return provider
        LOGGER.warning("WeSpeaker 的 ORT 会话已失效，重新创建 CPU 会话")
        self.cpu_fallback()
        return self.device

    def _new_cpu_session(self):
        import onnxruntime
        session = onnxruntime.InferenceSession(
            str(self._model_path), sess_options=self._sess_options, providers=["CPUExecutionProvider"])
        if onnx_primary_provider(session) != "CPUExecutionProvider":
            raise RuntimeError(f"WeSpeaker 无法创建 CPU 会话：{self._model_path}")
        return session

    def _get_cpu_session(self):
        if self._primary_provider() == "CPUExecutionProvider":
            return self.session
        if self._cpu_session is None:
            self._cpu_session = self._new_cpu_session()
        return self._cpu_session

    def cpu_fallback(self) -> None:
        # set_providers can destroy the primary session before raising. Only the
        # separate CPU retry session, if any, is safe to promote here.
        self.session = self._cpu_session if self._cpu_session is not None else self._new_cpu_session()
        self._cpu_session = None
        self.device = "CPUExecutionProvider"

    def run_features_cpu(self, batch: np.ndarray) -> np.ndarray:
        return self._get_cpu_session().run([self.output_name], {self.input_name: batch})[0]

    def close(self) -> None:
        self._cpu_session = None
        if hasattr(self, "session"):
            del self.session
        gc.collect()

    @classmethod
    def _windows(cls, waveform: torch.Tensor) -> list[torch.Tensor]:
        value = _sanitize_waveform_for_embedding(waveform)
        window = int(round(cls.WINDOW_SECONDS * cls.SAMPLE_RATE))
        hop = int(round(cls.HOP_SECONDS * cls.SAMPLE_RATE))
        if value.numel() <= window:
            return [value]
        starts = list(range(0, value.numel() - window + 1, hop))
        last = value.numel() - window
        if not starts or starts[-1] != last:
            starts.append(last)
        return [value[start : start + window] for start in starts]

    @classmethod
    def _fbank(cls, waveform: torch.Tensor) -> torch.Tensor:
        wave = _sanitize_waveform_for_embedding(waveform)
        if wave.numel() < cls.MIN_FBANK_SAMPLES:
            wave = F.pad(wave, (0, cls.MIN_FBANK_SAMPLES - wave.numel()))
        features = torchaudio.compliance.kaldi.fbank(
            (wave * 32768.0).unsqueeze(0),
            num_mel_bins=80,
            frame_length=25.0,
            frame_shift=10.0,
            dither=0.0,
            sample_frequency=float(cls.SAMPLE_RATE),
            window_type="hamming",
            use_energy=False,
        )
        return features - features.mean(dim=0, keepdim=True)

    def _window_embeddings(self, waveforms, batch_size: int | None = None, progress=None):
        windows, ranges = [], []
        for waveform in waveforms:
            start = len(windows)
            windows.extend(self._windows(waveform))
            ranges.append((start, len(windows)))
        return self._encode_windows(windows, batch_size=batch_size, progress=progress), ranges

    @cached_batch
    def _encode_windows(self, waveforms, batch_size: int | None = None, progress=None):
        return self._window_embeddings_uncached(waveforms, batch_size=batch_size, progress=progress)[0]

    def _checked_window_batch(self, batch: np.ndarray) -> torch.Tensor:
        def checked(embeddings, provider):
            raw = torch.from_numpy(embeddings).float()
            if raw.ndim == 2 and len(raw) == len(batch) and bool(_valid_embedding_mask(raw).all()):
                return F.normalize(raw, p=2, dim=1)
            detail = _embedding_failure_detail(raw, label=type(self).__name__, device=provider,
                                               input_shape=batch.shape)
            raise _InvalidEmbeddingError(f"WeSpeaker 声纹无效：{detail}")

        provider = self._ensure_provider()
        if provider != "CPUExecutionProvider" and not getattr(self, "_force_cpu_fallback", False):
            try:
                embeddings = self.session.run([self.output_name], {self.input_name: batch})[0]
                actual_provider = self._ensure_provider()
                if actual_provider != "CUDAExecutionProvider":
                    self.device = actual_provider
                    self._force_cpu_fallback = True
                    LOGGER.warning("WeSpeaker 推理时 ORT 已自动回退，永久切换至 CPU")
                return checked(embeddings, actual_provider)
            except Exception as exc:
                if getattr(self, "_force_cpu_fallback", False) or is_memory_error(exc):
                    raise
                if not isinstance(exc, _InvalidEmbeddingError) and not is_ort_fallback_error(exc):
                    raise
                recovered = checked(self.run_features_cpu(batch), "CPUExecutionProvider")
                LOGGER.warning("WeSpeaker CUDA 推理异常，CPU 重试成功，将此编码器固定至 CPU (input_shape=%s)：%s",
                               batch.shape, exc)
                self.cpu_fallback()
                self._force_cpu_fallback = True
                return recovered
        return checked(self.run_features_cpu(batch), "CPUExecutionProvider")

    def _window_embeddings_uncached(
        self,
        waveforms: Sequence[torch.Tensor],
        batch_size: int | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[int, int]]]:
        features: list[torch.Tensor] = []
        ranges: list[tuple[int, int]] = []
        for waveform in waveforms:
            start = len(features)
            features.extend(self._fbank(window) for window in self._windows(waveform))
            ranges.append((start, len(features)))
        if not features:
            return torch.empty((0, 0)), ranges

        output: list[torch.Tensor | None] = [None] * len(features)
        groups: dict[int, list[int]] = {}
        for index, feature in enumerate(features):
            groups.setdefault(feature.shape[0], []).append(index)
        base_step = self._default_batch_size() if batch_size is None else max(1, int(batch_size))
        completed = 0
        for frame_count in sorted(groups, reverse=True):
            step = base_step
            if batch_size is None and self._primary_provider() == "CUDAExecutionProvider":
                step = batch_size_for_length(step, frame_count, getattr(self, "_oom_frame_budget", None))
            indexes = groups[frame_count]
            offset = 0
            while offset < len(indexes):
                batch_indexes = indexes[offset:offset + step]
                batch = torch.stack([features[index] for index in batch_indexes]).numpy()
                try:
                    values = self._checked_window_batch(batch)
                except Exception as exc:
                    if not is_memory_error(exc) or self._primary_provider() != "CUDAExecutionProvider":
                        raise
                    values = None
                if values is None and len(batch_indexes) > 1:
                    step = ModelPool._halve_cuda_batch(len(batch_indexes), "WeSpeaker")
                    if batch_size is None:
                        self._oom_frame_budget = reduced_batch_budget(
                            getattr(self, "_oom_frame_budget", None), step, frame_count)
                    continue
                if values is None:
                    values = run_single_onnx_cpu(self, lambda: self._checked_window_batch(batch))
                for index, value in zip(batch_indexes, values):
                    output[index] = value
                offset += len(batch_indexes)
                completed += len(values)
                if progress is not None:
                    progress(completed, len(features))
        if any(value is None for value in output):
            raise RuntimeError("WeSpeaker 批量嵌入结果不完整")
        return torch.stack([value for value in output if value is not None]), ranges

    def embeddings_from_waveforms(
        self,
        waveforms: Sequence[torch.Tensor],
        batch_size: int | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> torch.Tensor:
        window_embeddings, ranges = self._window_embeddings(
            waveforms,
            batch_size=batch_size,
            progress=progress,
        )
        if not ranges:
            return torch.empty((0, 0))
        return torch.stack(
            [
                F.normalize(window_embeddings[start:end].mean(dim=0), p=2, dim=0)
                for start, end in ranges
            ]
        )

    def build_profile(
        self,
        reference_paths: list[Path],
        reference_indexes: Sequence[int] | None = None,
    ) -> WeSpeakerProfile:
        all_embeddings = self.embeddings_from_waveforms(
            [load_mono(path, self.SAMPLE_RATE) for path in reference_paths]
        )
        if reference_indexes is None:
            indexes = torch.arange(len(all_embeddings))
        else:
            indexes = torch.tensor(list(reference_indexes), dtype=torch.long)
        if indexes.numel() == 0:
            raise ValueError("至少需要一段有效参考音频")
        embeddings = all_embeddings[indexes]
        centroid = F.normalize(embeddings.mean(dim=0), p=2, dim=0)
        scores = embeddings @ centroid
        return WeSpeakerProfile(
            embeddings=embeddings,
            centroid=centroid,
            reference_scores=[round(float(value), 5) for value in scores],
            reference_indexes=tuple(int(value) for value in indexes.tolist()),
        )

    def verify_waveform(
        self,
        waveform: torch.Tensor,
        profile: WeSpeakerProfile,
    ) -> WeSpeakerDecision:
        window_embeddings, ranges = self._window_embeddings([waveform])
        start, end = ranges[0]
        windows = window_embeddings[start:end]
        whole = F.normalize(windows.mean(dim=0), p=2, dim=0)
        scores = windows @ profile.centroid
        return WeSpeakerDecision(
            score=round(float(whole @ profile.centroid), 5),
            reference_max_score=round(float((profile.embeddings @ whole).max()), 5),
            window_min_score=round(float(scores.min()), 5),
            window_p20_score=round(float(torch.quantile(scores, 0.20)), 5),
            window_scores=[round(float(value), 5) for value in scores],
        )


class DualSpeakerVerifier:
    """Classify target-speaker turns using ERes2Net and CAM++ consensus."""

    SHORT_MIN_DURATION = 0.35
    FULL_MIN_DURATION = 2.20
    BALANCED_MIN_DURATION = 3.00

    @staticmethod
    def _window_continuity(
        primary: SpeakerDecision,
        secondary: SpeakerDecision,
        duration: float,
        threshold: float,
    ) -> bool:
        """Reject turns containing a sustained low-evidence speaker window."""

        pairs = list(zip(primary.window_scores, secondary.window_scores))
        if not pairs or duration < 1.8:
            return True
        primary_floor = max(0.32, threshold - 0.35)
        secondary_floor = max(0.28, threshold - 0.38)
        low_windows = sum(
            primary_score < primary_floor and secondary_score < secondary_floor
            for primary_score, secondary_score in pairs
        )
        # One uncertain window can be a breath, overlap residue, or a quiet
        # phoneme. More than 20% low windows is usually a speaker switch.
        return low_windows / len(pairs) <= 0.20

    @staticmethod
    def _paired_reference_median(
        primary: SpeakerDecision,
        secondary: SpeakerDecision,
        primary_profile: SpeakerProfile,
        secondary_profile: CAMPlusProfile,
    ) -> float:
        """Pair scores from the same source reference before taking the median."""

        if primary.embedding is None or secondary.embedding is None:
            return (
                primary.reference_median_score + secondary.reference_median_score
            ) / 2.0

        primary_scores = primary_profile.embeddings @ primary.embedding
        secondary_scores = secondary_profile.embeddings @ secondary.embedding
        primary_indexes = primary_profile.reference_indexes or tuple(range(len(primary_scores)))
        secondary_indexes = secondary_profile.reference_indexes or tuple(
            range(len(secondary_scores))
        )
        secondary_by_index = {
            index: float(score)
            for index, score in zip(secondary_indexes, secondary_scores)
        }
        paired_scores = [
            (float(score) + secondary_by_index[index]) / 2.0
            for index, score in zip(primary_indexes, primary_scores)
            if index in secondary_by_index
        ]
        if not paired_scores:
            return (
                primary.reference_median_score + secondary.reference_median_score
            ) / 2.0
        return float(torch.tensor(paired_scores).median())

    @classmethod
    def _classify_match(
        cls,
        duration: float,
        primary: SpeakerDecision,
        secondary: SpeakerDecision,
        paired_reference_median: float,
        threshold: float = 0.70,
    ) -> SpeakerMatchTier:
        if not cls._window_continuity(primary, secondary, duration, threshold):
            return "rejected"
        short_strong = (
            cls.SHORT_MIN_DURATION <= duration < cls.FULL_MIN_DURATION
            and primary.score >= max(0.70, threshold)
            and secondary.score >= max(0.68, threshold - 0.02)
            and primary.reference_median_score >= 0.58
            and secondary.reference_median_score >= 0.56
            and paired_reference_median >= 0.58
            and primary.reference_spread <= 0.12
            and secondary.reference_spread <= 0.12
        )
        if short_strong:
            return "short_strong"

        strong = (
            duration >= cls.FULL_MIN_DURATION
            and primary.score >= max(0.58, threshold - 0.10)
            and secondary.score >= max(0.60, threshold - 0.08)
            and paired_reference_median >= max(0.50, threshold - 0.20)
            and primary.reference_spread <= 0.15
        )
        if strong:
            return "strong"

        balanced = (
            duration >= cls.BALANCED_MIN_DURATION
            and primary.score >= max(0.54, threshold - 0.14)
            and secondary.score >= max(0.54, threshold - 0.14)
            and primary.reference_median_score >= max(0.47, threshold - 0.23)
            and secondary.reference_median_score >= max(0.46, threshold - 0.24)
            and paired_reference_median >= max(0.48, threshold - 0.22)
            and primary.reference_spread <= 0.13
        )
        if balanced:
            return "balanced"

        # Recall tier: both independent models still need direct evidence from
        # the reference set, but this accepts natural cross-language/emotional
        # variation that misses the conservative balanced tier.  It is not a
        # global threshold drop because the reference medians, spreads and
        # local window evidence remain mandatory.
        recall = (
            duration >= max(.55, cls.SHORT_MIN_DURATION)
            and primary.score >= max(0.54, threshold - 0.16)
            and secondary.score >= max(0.46, threshold - 0.24)
            and paired_reference_median >= max(0.43, threshold - 0.27)
            and primary.reference_median_score >= 0.42
            and secondary.reference_median_score >= 0.36
            and primary.reference_max_score >= 0.50
            and secondary.reference_max_score >= 0.40
            and primary.reference_spread <= 0.20
            and secondary.reference_spread <= 0.22
            and max(primary.window_p20_score, secondary.window_p20_score) >= 0.34
            and max(primary.window_vote_ratio, secondary.window_vote_ratio) >= 0.25
        )
        if recall:
            return "recall"

        weak = (
            duration >= cls.FULL_MIN_DURATION
            and primary.score >= 0.62
            and secondary.score >= 0.40
            and primary.reference_median_score >= 0.52
            and paired_reference_median >= 0.47
            and primary.reference_spread <= 0.14
        )
        return "weak" if weak else "rejected"

    def __init__(
        self,
        device: str = "cuda",
        status: Callable[[str], None] | None = None,
        *, role_key=None, cache_enabled=True,
    ) -> None:
        self.device = device
        self.role_key = role_key
        self.cache_enabled = cache_enabled
        self.status = status or (lambda _message: None)
        self.primary = self._cache_model(pooled_encoder(SpeakerVerifier, device, SV_MODEL))
        self.anime_encoders = None
        self.secondary: CAMPlusVerifier | None = None
        self.secondary_profile: CAMPlusProfile | None = None
        self.tertiary: WavLMSpeakerVerifier | None = None
        self.tertiary_profile: WavLMProfile | None = None
        self.tertiary_target_spans: list[TimeSpan] = []
        self.quaternary: WeSpeakerVerifier | None = None
        self.quaternary_profile: WeSpeakerProfile | None = None
        # Boundary detection can run before a reference profile is built.  Keep
        # its CAM++ instance separate until ``_ensure_secondary`` can attach a
        # profile, then reuse the same model to avoid loading it twice.
        self.boundary_secondary: CAMPlusVerifier | None = None

    def _cache_model(self, encoder):
        cache = getattr(encoder, 'feature_cache', None)
        if cache is not None:
            cache.enabled = getattr(self, 'cache_enabled', True)
        return encoder

    def anime_pair(self):
        if self.anime_encoders is None:
            from .config import ASSET_ROOT
            from .nextgen.anime_embedding import AnimeSpeakerOnnx, _MODEL_FILES
            if not all((ASSET_ROOT / "models" / p).is_file() for p in _MODEL_FILES.values()):
                return None
            encoders = []
            try:
                for variant in ("char", "va"):
                    from .model_pool import MODEL_POOL, resource_key
                    key = resource_key('anime-' + variant, ASSET_ROOT / 'models' / _MODEL_FILES[variant])
                    encoders.append(self._cache_model(MODEL_POOL.get(
                        (key, self.device),
                        lambda v=variant: AnimeSpeakerOnnx(ASSET_ROOT / 'models', v, device=self.device),
                        device=self.device)))
            except Exception:
                for encoder in encoders:
                    encoder.close()
                raise
            self.anime_encoders = tuple(encoders)
        return self.anime_encoders

    def close(self) -> None:
        for encoder in self.anime_encoders or ():
            encoder.close()
        self.anime_encoders = None
        self.primary.close()
        closed: set[int] = set()
        for verifier in (self.secondary, self.boundary_secondary):
            if verifier is not None and id(verifier) not in closed:
                verifier.close()
                closed.add(id(verifier))
        if self.tertiary is not None:
            self.tertiary.close()
        if self.quaternary is not None:
            self.quaternary.close()

    def build_profile(self, reference_paths: list[Path], base_threshold: float) -> SpeakerMatchProfile:
        return SpeakerMatchProfile(
            primary=self.primary.build_profile(reference_paths, base_threshold),
            reference_paths=list(reference_paths),
            base_threshold=base_threshold,
        )

    def build_channel_profile(
        self,
        reference_paths: Sequence[Path],
        raw_reference_paths: Sequence[Path] | None,
        base_threshold: float,
    ) -> SpeakerMatchProfile:
        """Build independent target profiles for UVR and original channels.

        ``reference_paths`` are separated (UVR) clips and
        ``raw_reference_paths`` are the corresponding original clips.  The
        raw profile is optional and is used only by the dual-channel rescue
        path; the returned profile's normal ``primary`` fields stay UVR
        authoritative for backwards compatibility.
        """

        uvr_paths = [Path(path) for path in reference_paths if path]
        profile = self.build_profile(uvr_paths, base_threshold)
        raw_paths = [Path(path) for path in (raw_reference_paths or []) if path]
        if not raw_paths:
            return profile

        raw_primary = self.primary.build_profile(raw_paths, base_threshold)
        self._ensure_secondary(profile)
        assert self.secondary is not None
        raw_secondary = self.secondary.build_profile(
            raw_paths,
            reference_indexes=raw_primary.reference_indexes,
        )
        profile.raw_primary = raw_primary
        profile.raw_secondary = raw_secondary
        profile.raw_reference_paths = raw_paths
        return profile

    def build_exclusion_profiles(
        self,
        reference_groups: Sequence[Sequence[Path]],
        target_profile: SpeakerMatchProfile,
        raw_reference_groups: Sequence[Sequence[Path]] | None = None,
    ) -> list[ExclusionSpeakerProfile]:
        """Build anonymous per-role profiles used only as negative boundaries.

        When ``raw_reference_groups`` is provided, each role also gets an
        independent original-channel profile.  It is consulted only to veto a
        raw rescue; the UVR profiles remain the primary exclusion gate.
        """

        self._ensure_secondary(target_profile)
        assert self.secondary is not None
        raw_groups = list(raw_reference_groups or [])
        output: list[ExclusionSpeakerProfile] = []
        for index, paths in enumerate(reference_groups, start=1):
            group = [Path(path) for path in paths if path]
            if not group:
                continue
            primary = self.primary.build_profile(group, target_profile.base_threshold)
            secondary = self.secondary.build_profile(
                group,
                reference_indexes=primary.reference_indexes,
            )
            raw_group: list[Path] = []
            if index - 1 < len(raw_groups):
                raw_group = [Path(path) for path in raw_groups[index - 1] if path]
            raw_primary: SpeakerProfile | None = None
            raw_secondary: CAMPlusProfile | None = None
            if raw_group:
                raw_primary = self.primary.build_profile(
                    raw_group,
                    target_profile.base_threshold,
                )
                raw_secondary = self.secondary.build_profile(
                    raw_group,
                    reference_indexes=raw_primary.reference_indexes,
                )
            output.append(
                ExclusionSpeakerProfile(
                    label=f"排除角色 {index}",
                    primary=primary,
                    secondary=secondary,
                    reference_paths=group,
                    raw_primary=raw_primary,
                    raw_secondary=raw_secondary,
                    raw_reference_paths=raw_group,
                )
            )
        return output

    def build_channel_exclusion_profiles(
        self,
        reference_groups: Sequence[Sequence[Path]],
        target_profile: SpeakerMatchProfile,
        raw_reference_groups: Sequence[Sequence[Path]] | None = None,
    ) -> list[ExclusionSpeakerProfile]:
        """Build negative profiles for both the UVR and original channels."""

        return self.build_exclusion_profiles(
            reference_groups,
            target_profile,
            raw_reference_groups=raw_reference_groups,
        )

    def exclusion_audit(
        self,
        match: SpeakerMatchDecision,
        target_profile: SpeakerMatchProfile,
        exclusion_profiles: Sequence[ExclusionSpeakerProfile],
        *,
        tertiary_recovery: bool = False,
    ) -> dict[str, float | str | bool] | None:
        """Reject when both speaker models prefer the same excluded role."""

        secondary = match.secondary
        if (
            not exclusion_profiles
            or match.primary.embedding is None
            or secondary is None
            or secondary.embedding is None
        ):
            return None
        target_secondary = self._ensure_secondary(target_profile)
        primary_embedding = match.primary.embedding
        secondary_embedding = secondary.embedding
        target_primary_score = float(primary_embedding @ target_profile.primary.centroid)
        target_secondary_score = float(secondary_embedding @ target_secondary.centroid)
        target_primary_max = float(
            (target_profile.primary.embeddings @ primary_embedding).max()
        )
        target_secondary_max = float(
            (target_secondary.embeddings @ secondary_embedding).max()
        )

        # Raw-channel scores are optional.  They are only used as an extra
        # negative veto when both the target and the exclusion role have
        # independently built raw profiles.  Missing raw references never
        # weaken the canonical UVR audit.
        raw_primary_decision = getattr(match, "raw_primary", None)
        raw_secondary_decision = getattr(match, "raw_secondary", None)
        raw_target_primary = getattr(target_profile, "raw_primary", None)
        raw_target_secondary = getattr(target_profile, "raw_secondary", None)
        raw_audit_available = (
            raw_primary_decision is not None
            and raw_secondary_decision is not None
            and raw_primary_decision.embedding is not None
            and raw_secondary_decision.embedding is not None
            and raw_target_primary is not None
            and raw_target_secondary is not None
        )
        raw_target_primary_score = 0.0
        raw_target_secondary_score = 0.0
        raw_target_primary_max = 0.0
        raw_target_secondary_max = 0.0
        if raw_audit_available:
            assert raw_primary_decision is not None
            assert raw_secondary_decision is not None
            assert raw_target_primary is not None
            assert raw_target_secondary is not None
            raw_target_primary_score = float(
                raw_primary_decision.embedding @ raw_target_primary.centroid
            )
            raw_target_secondary_score = float(
                raw_secondary_decision.embedding @ raw_target_secondary.centroid
            )
            raw_target_primary_max = float(
                (raw_target_primary.embeddings @ raw_primary_decision.embedding).max()
            )
            raw_target_secondary_max = float(
                (raw_target_secondary.embeddings @ raw_secondary_decision.embedding).max()
            )

        strongest: dict[str, float | str | bool] | None = None
        strongest_margin = float("inf")
        for exclusion in exclusion_profiles:
            negative_primary_score = float(primary_embedding @ exclusion.primary.centroid)
            negative_secondary_score = float(
                secondary_embedding @ exclusion.secondary.centroid
            )
            negative_primary_max = float(
                (exclusion.primary.embeddings @ primary_embedding).max()
            )
            negative_secondary_max = float(
                (exclusion.secondary.embeddings @ secondary_embedding).max()
            )
            primary_margin = target_primary_score - negative_primary_score
            secondary_margin = target_secondary_score - negative_secondary_score
            primary_direct_margin = target_primary_max - negative_primary_max
            secondary_direct_margin = target_secondary_max - negative_secondary_max
            primary_negative_vote = (
                primary_margin <= 0.02 and primary_direct_margin <= 0.02
            )
            secondary_negative_vote = (
                secondary_margin <= 0.02 and secondary_direct_margin <= 0.02
            )
            raw_primary_margin: float | None = None
            raw_secondary_margin: float | None = None
            raw_primary_direct_margin: float | None = None
            raw_secondary_direct_margin: float | None = None
            raw_primary_negative_vote = False
            raw_secondary_negative_vote = False
            if (
                raw_audit_available
                and exclusion.raw_primary is not None
                and exclusion.raw_secondary is not None
            ):
                assert raw_primary_decision is not None
                assert raw_secondary_decision is not None
                assert raw_primary_decision.embedding is not None
                assert raw_secondary_decision.embedding is not None
                raw_primary_margin = raw_target_primary_score - float(
                    raw_primary_decision.embedding @ exclusion.raw_primary.centroid
                )
                raw_secondary_margin = raw_target_secondary_score - float(
                    raw_secondary_decision.embedding @ exclusion.raw_secondary.centroid
                )
                raw_primary_direct_margin = raw_target_primary_max - float(
                    (exclusion.raw_primary.embeddings @ raw_primary_decision.embedding).max()
                )
                raw_secondary_direct_margin = raw_target_secondary_max - float(
                    (exclusion.raw_secondary.embeddings @ raw_secondary_decision.embedding).max()
                )
                raw_primary_negative_vote = (
                    raw_primary_margin <= 0.02
                    and raw_primary_direct_margin <= 0.02
                )
                raw_secondary_negative_vote = (
                    raw_secondary_margin <= 0.02
                    and raw_secondary_direct_margin <= 0.02
                )
            # A WavLM rescue is deliberately used only for dual-model
            # disagreements.  If one lightweight model still votes for a
            # supplied exclusion person, the other model must beat that person
            # by a clear margin in both centroid and direct-reference space.
            # This keeps genuine cross-model rescues while preventing WavLM
            # from overturning a near-tie against a known negative voice.
            tertiary_conflict = (tertiary_recovery or match.tier == "tertiary") and (
                (
                    primary_negative_vote
                    and (
                        secondary_margin < 0.15
                        or secondary_direct_margin < 0.15
                    )
                )
                or (
                    secondary_negative_vote
                    and (
                        primary_margin < 0.15
                        or primary_direct_margin < 0.15
                    )
                )
            )
            raw_negative_vote = raw_primary_negative_vote and raw_secondary_negative_vote
            # The diagonal rescue combines original-channel ERes2Net with
            # stem-channel CAM++.  If those same two witnesses both prefer a
            # supplied exclusion role, the rescue must be vetoed even though
            # neither single channel has two negative votes by itself.
            diagonal_negative_vote = (
                match.tier == "raw_rescue"
                and raw_primary_negative_vote
                and secondary_negative_vote
            )
            rejected = (
                primary_negative_vote and secondary_negative_vote
            ) or tertiary_conflict or raw_negative_vote or diagonal_negative_vote
            combined_margin = primary_margin + secondary_margin
            diagnostics: dict[str, float | str | bool] = {
                "excluded_role_rejected": rejected,
                "excluded_role": exclusion.label,
                "excluded_primary_margin": round(primary_margin, 5),
                "excluded_secondary_margin": round(secondary_margin, 5),
                "excluded_primary_direct_margin": round(primary_direct_margin, 5),
                "excluded_secondary_direct_margin": round(secondary_direct_margin, 5),
                "excluded_primary_vote": primary_negative_vote,
                "excluded_secondary_vote": secondary_negative_vote,
                "excluded_tertiary_conflict": tertiary_conflict,
                "excluded_raw_available": bool(
                    raw_primary_margin is not None and raw_secondary_margin is not None
                ),
                "excluded_raw_primary_vote": raw_primary_negative_vote,
                "excluded_raw_secondary_vote": raw_secondary_negative_vote,
                "excluded_raw_vote": raw_negative_vote,
                "excluded_diagonal_vote": diagonal_negative_vote,
            }
            if raw_primary_margin is not None:
                diagnostics.update(
                    {
                        "excluded_raw_primary_margin": round(raw_primary_margin, 5),
                        "excluded_raw_secondary_margin": round(
                            raw_secondary_margin or 0.0, 5
                        ),
                        "excluded_raw_primary_direct_margin": round(
                            raw_primary_direct_margin or 0.0, 5
                        ),
                        "excluded_raw_secondary_direct_margin": round(
                            raw_secondary_direct_margin or 0.0, 5
                        ),
                    }
                )
            if rejected:
                return diagnostics
            if combined_margin < strongest_margin:
                strongest_margin = combined_margin
                strongest = diagnostics
        return strongest

    @staticmethod
    def _profile_cache_key(profile: SpeakerMatchProfile) -> tuple:
        refs = tuple(str(Path(p).resolve()) for p in (profile.reference_paths or ()))
        idxs = tuple(getattr(profile.primary, "reference_indexes", ()) or ())
        return (refs, idxs)

    def _ensure_secondary(self, profile: SpeakerMatchProfile) -> CAMPlusProfile:
        if self.secondary is None:
            self.status("边界候选出现：正在加载 CAM++ 二次声纹模型")
            self.secondary = self.boundary_secondary or self._cache_model(pooled_encoder(CAMPlusVerifier, self.device, CAMPLUS_MODEL))
            self.boundary_secondary = self.secondary
            self.status("CAM++ 二次声纹模型已就绪")
        key = self._profile_cache_key(profile)
        if self.secondary_profile is None or (profile.reference_paths and getattr(self, "_secondary_profile_key", None) != key):
            # Reuse the primary model's retained source indexes. Filtering the
            # two models independently can pair different clips and makes an
            # extra, outlier reference reduce matching accuracy.
            self.secondary_profile = self.secondary.build_profile(
                profile.reference_paths,
                reference_indexes=profile.primary.reference_indexes,
            )
            self._secondary_profile_key = key
        assert self.secondary_profile is not None
        return self.secondary_profile

    def _ensure_tertiary(self, profile: SpeakerMatchProfile) -> WavLMProfile:
        if self.tertiary is None:
            self.status("检测到双模型歧义：正在加载 WavLM 第三声纹模型")
            self.tertiary = self._cache_model(pooled_encoder(WavLMSpeakerVerifier, self.device, WAVLM_SV_MODEL))
            self.status("WavLM 第三声纹模型已就绪")
        key = self._profile_cache_key(profile)
        if self.tertiary_profile is None or (profile.reference_paths and getattr(self, "_tertiary_profile_key", None) != key):
            self.tertiary_profile = self.tertiary.build_profile(
                profile.reference_paths,
                reference_indexes=profile.primary.reference_indexes,
            )
            self._tertiary_profile_key = key
        assert self.tertiary_profile is not None
        return self.tertiary_profile

    def _tertiary_pair(
        self, profile: SpeakerMatchProfile
    ) -> tuple[WavLMSpeakerVerifier, WavLMProfile]:
        tertiary_profile = self._ensure_tertiary(profile)
        assert self.tertiary is not None
        return self.tertiary, tertiary_profile

    def quaternary_pair(
        self, profile: SpeakerMatchProfile
    ) -> tuple[WeSpeakerVerifier, WeSpeakerProfile]:
        if self.quaternary is None:
            self.status("正在加载 WeSpeaker 第四声纹裁决模型")
            self.quaternary = self._cache_model(pooled_encoder(WeSpeakerVerifier, self.device, WESPEAKER_MODEL))
            self.status("WeSpeaker 第四声纹裁决模型已就绪")
        key = self._profile_cache_key(profile)
        if self.quaternary_profile is None or (profile.reference_paths and getattr(self, "_quaternary_profile_key", None) != key):
            self.quaternary_profile = self.quaternary.build_profile(
                profile.reference_paths,
                reference_indexes=profile.primary.reference_indexes,
            )
            self._quaternary_profile_key = key
        assert self.quaternary_profile is not None
        return self.quaternary, self.quaternary_profile

    def multimodel_exclusion_audit(
        self,
        match: SpeakerMatchDecision,
        target_profile: SpeakerMatchProfile,
        fourth_embedding: torch.Tensor,
        fourth_target: WeSpeakerProfile,
        exclusion_profiles: Sequence[ExclusionSpeakerProfile],
    ) -> dict[str, float | str | bool] | None:
        """Veto late recovery when two of three models prefer one exclusion."""

        secondary = match.secondary
        if (
            not exclusion_profiles
            or match.primary.embedding is None
            or secondary is None
            or secondary.embedding is None
        ):
            return None
        assert self.quaternary is not None
        target_secondary = self._ensure_secondary(target_profile)
        primary_embedding = match.primary.embedding
        secondary_embedding = secondary.embedding
        target_scores = {
            "primary_centroid": float(
                primary_embedding @ target_profile.primary.centroid
            ),
            "primary_direct": float(
                (target_profile.primary.embeddings @ primary_embedding).max()
            ),
            "secondary_centroid": float(
                secondary_embedding @ target_secondary.centroid
            ),
            "secondary_direct": float(
                (target_secondary.embeddings @ secondary_embedding).max()
            ),
            "fourth_centroid": float(fourth_embedding @ fourth_target.centroid),
            "fourth_direct": float(
                (fourth_target.embeddings @ fourth_embedding).max()
            ),
        }
        strongest: dict[str, float | str | bool] | None = None
        strongest_margin = float("inf")
        all_models_clear = True
        for exclusion in exclusion_profiles:
            if exclusion.quaternary is None:
                exclusion.quaternary = self.quaternary.build_profile(
                    exclusion.reference_paths
                )
            negative_fourth = exclusion.quaternary
            margins = {
                "primary_centroid": target_scores["primary_centroid"]
                - float(primary_embedding @ exclusion.primary.centroid),
                "primary_direct": target_scores["primary_direct"]
                - float((exclusion.primary.embeddings @ primary_embedding).max()),
                "secondary_centroid": target_scores["secondary_centroid"]
                - float(secondary_embedding @ exclusion.secondary.centroid),
                "secondary_direct": target_scores["secondary_direct"]
                - float(
                    (exclusion.secondary.embeddings @ secondary_embedding).max()
                ),
                "fourth_centroid": target_scores["fourth_centroid"]
                - float(fourth_embedding @ negative_fourth.centroid),
                "fourth_direct": target_scores["fourth_direct"]
                - float((negative_fourth.embeddings @ fourth_embedding).max()),
            }
            primary_vote = (
                margins["primary_centroid"] <= 0.02
                and margins["primary_direct"] <= 0.02
            )
            secondary_vote = (
                margins["secondary_centroid"] <= 0.02
                and margins["secondary_direct"] <= 0.02
            )
            fourth_vote = (
                margins["fourth_centroid"] <= 0.02
                and margins["fourth_direct"] <= 0.02
            )
            vote_count = sum((primary_vote, secondary_vote, fourth_vote))
            role_all_models_clear = all(value >= 0.02 for value in margins.values())
            all_models_clear = all_models_clear and role_all_models_clear
            diagnostics: dict[str, float | str | bool] = {
                "excluded_role_rejected": vote_count >= 2,
                "excluded_all_models_clear": role_all_models_clear,
                "excluded_role": exclusion.label,
                "excluded_primary_margin": round(
                    margins["primary_centroid"], 5
                ),
                "excluded_secondary_margin": round(
                    margins["secondary_centroid"], 5
                ),
                "excluded_wespeaker_margin": round(
                    margins["fourth_centroid"], 5
                ),
                "excluded_primary_direct_margin": round(
                    margins["primary_direct"], 5
                ),
                "excluded_secondary_direct_margin": round(
                    margins["secondary_direct"], 5
                ),
                "excluded_wespeaker_direct_margin": round(
                    margins["fourth_direct"], 5
                ),
                "excluded_primary_vote": primary_vote,
                "excluded_secondary_vote": secondary_vote,
                "excluded_wespeaker_vote": fourth_vote,
                "excluded_multimodel_vote_count": vote_count,
            }
            if vote_count >= 2:
                return diagnostics
            total_margin = (
                margins["primary_centroid"]
                + margins["secondary_centroid"]
                + margins["fourth_centroid"]
            )
            if total_margin < strongest_margin:
                strongest_margin = total_margin
                strongest = diagnostics
        if strongest is not None:
            strongest["excluded_all_models_clear"] = all_models_clear
        return strongest

    def promote_with_tertiary(
        self,
        waveform: torch.Tensor,
        profile: SpeakerMatchProfile,
        match: SpeakerMatchDecision,
        duration: float,
    ) -> SpeakerMatchDecision | None:
        """Recover only CAM++-dominant turns independently supported by WavLM."""

        secondary = match.secondary
        if (
            secondary is None
            or match.accepted
            or match.tier not in {"recall", "rejected"}
            or not 2.20 <= duration <= 15.0
            or match.primary.score < 0.40
            or secondary.score < 0.53
            or secondary.score - match.primary.score < 0.03
            or match.primary.reference_max_score < 0.38
            or secondary.reference_max_score < 0.48
        ):
            return None
        tertiary_profile = self._ensure_tertiary(profile)
        assert self.tertiary is not None
        decision = self.tertiary.verify_waveform(waveform, tertiary_profile)
        floor = tertiary_profile.acceptance_floor
        if (
            decision.score < floor
            or decision.reference_max_score < floor
            or decision.window_p20_score < floor - 0.08
        ):
            return None
        diagnostics = {
            **match.diagnostics,
            "speaker_tier": "tertiary",
            "wavlm_rescue": True,
            "wavlm_score": decision.score,
            "wavlm_reference_median": decision.reference_median_score,
            "wavlm_reference_max": decision.reference_max_score,
            "wavlm_window_p20": decision.window_p20_score,
            "wavlm_acceptance_floor": floor,
        }
        return SpeakerMatchDecision(
            accepted=True,
            primary=match.primary,
            match_mode="tertiary",
            secondary=secondary,
            tier="tertiary",
            merge_only=False,
            paired_reference_median=match.paired_reference_median,
            diagnostics=diagnostics,
            # Keep original-channel evidence attached to a promoted
            # decision.  Exclusion-role audits run after promotion and must
            # see the same raw evidence that was available before recovery.
            raw_primary=match.raw_primary,
            raw_secondary=match.raw_secondary,
            raw_tier=match.raw_tier,
        )

    def promote_local_with_tertiary(
        self,
        waveform: torch.Tensor,
        profile: SpeakerMatchProfile,
        match: SpeakerMatchDecision,
        duration: float,
    ) -> SpeakerMatchDecision | None:
        """Confirm a boundary fragment without weakening the global speaker gate.

        Local change detection can split one target utterance into sub-two-second
        phonetic fragments.  Their ERes2Net/CAM++ whole-clip scores are less
        stable than a complete sentence, so WavLM may confirm them only when
        both lightweight models still provide minimum direct support.  Callers
        must separately apply any supplied exclusion-speaker profiles before
        using this recovery path.
        """

        secondary = match.secondary
        if (
            secondary is None
            or match.accepted
            or not 0.75 <= duration <= 8.0
            or match.primary.score < 0.48
            or secondary.score < 0.44
            or match.primary.reference_max_score < 0.43
            or secondary.reference_max_score < 0.40
        ):
            return None
        tertiary_profile = self._ensure_tertiary(profile)
        assert self.tertiary is not None
        window_seconds = min(1.2, max(0.8, duration))
        hop_seconds = min(0.45, max(0.25, duration / 2.0))
        decision = self.tertiary.verify_waveform(
            waveform,
            tertiary_profile,
            window_seconds=window_seconds,
            hop_seconds=hop_seconds,
        )
        floor = tertiary_profile.acceptance_floor
        if (
            decision.score < floor
            or decision.reference_max_score < floor
            or decision.window_p20_score < floor - 0.05
        ):
            return None
        diagnostics = {
            **match.diagnostics,
            "speaker_tier": "tertiary",
            "wavlm_local_rescue": True,
            "wavlm_score": decision.score,
            "wavlm_reference_median": decision.reference_median_score,
            "wavlm_reference_max": decision.reference_max_score,
            "wavlm_window_p20": decision.window_p20_score,
            "wavlm_acceptance_floor": floor,
        }
        return SpeakerMatchDecision(
            accepted=True,
            primary=match.primary,
            match_mode="tertiary",
            secondary=secondary,
            tier="tertiary",
            merge_only=False,
            paired_reference_median=match.paired_reference_median,
            diagnostics=diagnostics,
            raw_primary=match.raw_primary,
            raw_secondary=match.raw_secondary,
            raw_tier=match.raw_tier,
        )

    def promote_contrastive_edge_with_tertiary(
        self,
        core_waveform: torch.Tensor,
        residual_waveform: torch.Tensor,
        profile: SpeakerMatchProfile,
        core_match: SpeakerMatchDecision,
        residual_match: SpeakerMatchDecision,
        core_duration: float,
        residual_duration: float,
    ) -> SpeakerMatchDecision | None:
        """Confirm a target core only when its short edge is clearly another voice."""

        core_secondary = core_match.secondary
        residual_secondary = residual_match.secondary
        if (
            core_secondary is None
            or residual_secondary is None
            or residual_match.accepted
            or not 0.25 <= residual_duration <= 0.90
            or residual_match.primary.reference_max_score > 0.42
            or residual_secondary.reference_max_score > 0.35
        ):
            return None

        primary_score_margin = (
            core_match.primary.score - residual_match.primary.score
        )
        primary_direct_margin = (
            core_match.primary.reference_max_score
            - residual_match.primary.reference_max_score
        )
        secondary_score_margin = core_secondary.score - residual_secondary.score
        secondary_direct_margin = (
            core_secondary.reference_max_score
            - residual_secondary.reference_max_score
        )
        if min(
            primary_score_margin,
            primary_direct_margin,
            secondary_score_margin,
            secondary_direct_margin,
        ) < 0.15:
            return None

        promoted = self.promote_local_with_tertiary(
            core_waveform,
            profile,
            core_match,
            core_duration,
        )
        if promoted is None:
            return None

        assert self.tertiary is not None
        tertiary_profile = self._ensure_tertiary(profile)
        residual_window = min(0.80, max(0.40, residual_duration))
        residual_hop = min(0.30, max(0.20, residual_duration / 2.0))
        residual_tertiary = self.tertiary.verify_waveform(
            residual_waveform,
            tertiary_profile,
            window_seconds=residual_window,
            hop_seconds=residual_hop,
        )
        floor = tertiary_profile.acceptance_floor
        core_tertiary_score = float(promoted.diagnostics["wavlm_score"])
        core_tertiary_direct = float(
            promoted.diagnostics["wavlm_reference_max"]
        )
        if (
            residual_tertiary.reference_max_score > floor - 0.15
            or core_tertiary_score - residual_tertiary.score < 0.25
            or core_tertiary_direct - residual_tertiary.reference_max_score < 0.25
        ):
            return None

        diagnostics = {
            **promoted.diagnostics,
            "contrastive_edge_tertiary_passed": True,
            "contrastive_primary_score_margin": round(primary_score_margin, 5),
            "contrastive_primary_direct_margin": round(primary_direct_margin, 5),
            "contrastive_secondary_score_margin": round(secondary_score_margin, 5),
            "contrastive_secondary_direct_margin": round(
                secondary_direct_margin, 5
            ),
            "contrastive_residual_eres_score": residual_match.primary.score,
            "contrastive_residual_eres_reference_max": (
                residual_match.primary.reference_max_score
            ),
            "contrastive_residual_camplus_score": residual_secondary.score,
            "contrastive_residual_camplus_reference_max": (
                residual_secondary.reference_max_score
            ),
            "contrastive_residual_wavlm_score": residual_tertiary.score,
            "contrastive_residual_wavlm_reference_max": (
                residual_tertiary.reference_max_score
            ),
            "contrastive_wavlm_score_margin": round(
                core_tertiary_score - residual_tertiary.score, 5
            ),
            "contrastive_wavlm_direct_margin": round(
                core_tertiary_direct - residual_tertiary.reference_max_score,
                5,
            ),
        }
        return SpeakerMatchDecision(
            accepted=True,
            primary=promoted.primary,
            match_mode="tertiary",
            secondary=promoted.secondary,
            tier="tertiary",
            merge_only=False,
            paired_reference_median=promoted.paired_reference_median,
            diagnostics=diagnostics,
            raw_primary=promoted.raw_primary,
            raw_secondary=promoted.raw_secondary,
            raw_tier=promoted.raw_tier,
        )

    def verify(
        self,
        candidate_path: Path,
        profile: SpeakerMatchProfile,
        threshold: float,
        duration: float,
        window_seconds: float = 1.8,
        hop_seconds: float = 0.9,
    ) -> SpeakerMatchDecision:
        return self.verify_waveform(
            load_mono(candidate_path, 16000),
            profile,
            threshold,
            duration=duration,
            window_seconds=window_seconds,
            hop_seconds=hop_seconds,
        )

    def _verify_channel_waveform(
        self,
        waveform: torch.Tensor,
        primary_profile: SpeakerProfile,
        secondary_profile: CAMPlusProfile,
        threshold: float,
        duration: float,
        window_seconds: float = 1.8,
        hop_seconds: float = 0.9,
    ) -> SpeakerMatchDecision:
        """Run the two lightweight speaker models against one channel.

        Keeping this operation profile-agnostic lets the dual-channel API run
        the exact same scoring logic against an independent original profile
        without temporarily mutating the verifier's cached UVR profile.
        """

        primary = self.primary.verify_waveform(
            waveform,
            primary_profile,
            threshold,
            window_seconds=window_seconds,
            hop_seconds=hop_seconds,
        )
        if self.secondary is None:
            raise RuntimeError("CAM++ 声纹模型尚未初始化通道")
        secondary_threshold = max(0.56, min(0.62, threshold - 0.12))
        secondary = self.secondary.verify_waveform(
            waveform,
            secondary_profile,
            secondary_threshold,
            window_seconds=window_seconds,
            hop_seconds=hop_seconds,
        )
        paired_reference_median = self._paired_reference_median(
            primary,
            secondary,
            primary_profile,
            secondary_profile,
        )
        tier = self._classify_match(
            duration,
            primary,
            secondary,
            paired_reference_median,
            threshold,
        )
        # Recall is diagnostic-only. Weak candidates must not enter a training
        # dataset merely because an episode-local centroid happened to agree.
        accepted = tier in {"short_strong", "strong", "balanced"}
        diagnostics: dict[str, float | str | bool] = {
            "duration": round(float(duration), 5),
            "speaker_tier": tier,
            "merge_only": tier == "weak",
            "eres_score": primary.score,
            "camplus_score": secondary.score,
            "eres_reference_median": primary.reference_median_score,
            "eres_reference_max": primary.reference_max_score,
            "eres_reference_spread": primary.reference_spread,
            "camplus_reference_median": secondary.reference_median_score,
            "camplus_reference_max": secondary.reference_max_score,
            "camplus_reference_spread": secondary.reference_spread,
            "paired_reference_median": round(paired_reference_median, 5),
        }
        return SpeakerMatchDecision(
            accepted=accepted,
            primary=primary,
            match_mode=tier,
            secondary=secondary,
            tier=tier,
            merge_only=tier == "weak",
            paired_reference_median=round(paired_reference_median, 5),
            diagnostics=diagnostics,
        )

    def verify_waveform(
        self,
        waveform: torch.Tensor,
        profile: SpeakerMatchProfile,
        threshold: float,
        duration: float,
        window_seconds: float = 1.8,
        hop_seconds: float = 0.9,
    ) -> SpeakerMatchDecision:
        """Verify a UVR/stem waveform using the canonical dual-model gate."""

        secondary_profile = self._ensure_secondary(profile)
        return self._verify_channel_waveform(
            waveform,
            profile.primary,
            secondary_profile,
            threshold,
            duration,
            window_seconds=window_seconds,
            hop_seconds=hop_seconds,
        )

    @staticmethod
    def _channel_diagnostics(
        prefix: str,
        decision: SpeakerMatchDecision,
    ) -> dict[str, float | str | bool]:
        """Flatten one channel's decision into manifest-friendly diagnostics."""

        primary = decision.primary
        secondary = decision.secondary
        result: dict[str, float | str | bool] = {
            f"{prefix}_accepted": bool(decision.accepted),
            f"{prefix}_tier": decision.tier,
            f"{prefix}_match_mode": decision.match_mode,
            f"{prefix}_eres_score": primary.score,
            f"{prefix}_eres_window_min": primary.window_min_score,
            f"{prefix}_eres_window_p20": primary.window_p20_score,
            f"{prefix}_eres_window_count": float(len(primary.window_scores)),
            f"{prefix}_eres_window_vote_ratio": primary.window_vote_ratio,
            f"{prefix}_eres_reference_vote_ratio": primary.vote_ratio,
            f"{prefix}_eres_reference_median": primary.reference_median_score,
            f"{prefix}_eres_reference_max": primary.reference_max_score,
            f"{prefix}_eres_reference_spread": primary.reference_spread,
            f"{prefix}_paired_reference_median": decision.paired_reference_median,
        }
        if secondary is None:
            result[f"{prefix}_camplus_available"] = False
            return result
        result.update(
            {
                f"{prefix}_camplus_available": True,
                f"{prefix}_camplus_score": secondary.score,
                f"{prefix}_camplus_window_min": secondary.window_min_score,
                f"{prefix}_camplus_window_p20": secondary.window_p20_score,
                f"{prefix}_camplus_window_count": float(len(secondary.window_scores)),
                f"{prefix}_camplus_window_vote_ratio": secondary.window_vote_ratio,
                f"{prefix}_camplus_reference_vote_ratio": secondary.vote_ratio,
                f"{prefix}_camplus_reference_median": secondary.reference_median_score,
                f"{prefix}_camplus_reference_max": secondary.reference_max_score,
                f"{prefix}_camplus_reference_spread": secondary.reference_spread,
            }
        )
        return result

    @staticmethod
    def _cross_channel_reference_support(
        uvr_match: SpeakerMatchDecision,
        raw_match: SpeakerMatchDecision,
        uvr_primary_profile: SpeakerProfile,
        uvr_secondary_profile: CAMPlusProfile,
        raw_primary_profile: SpeakerProfile,
        raw_secondary_profile: CAMPlusProfile,
    ) -> tuple[int, float, float]:
        """Find references that support both channels for both models.

        Returns ``(common_reference_count, best_primary_pair,
        best_secondary_pair)``.  A pair score is the weaker of the UVR and
        raw cosine scores for one reference.  Requiring this shared-reference
        evidence prevents two unrelated centroids from accidentally forming a
        rescue consensus.
        """

        if (
            uvr_match.primary.embedding is None
            or uvr_match.secondary is None
            or uvr_match.secondary.embedding is None
            or raw_match.primary.embedding is None
            or raw_match.secondary is None
            or raw_match.secondary.embedding is None
        ):
            return 0, 0.0, 0.0
        uvr_primary_scores = uvr_primary_profile.embeddings @ uvr_match.primary.embedding
        uvr_secondary_scores = (
            uvr_secondary_profile.embeddings @ uvr_match.secondary.embedding
        )
        raw_primary_scores = raw_primary_profile.embeddings @ raw_match.primary.embedding
        raw_secondary_scores = (
            raw_secondary_profile.embeddings @ raw_match.secondary.embedding
        )
        uvr_primary_indexes = uvr_primary_profile.reference_indexes or tuple(
            range(len(uvr_primary_scores))
        )
        uvr_secondary_indexes = uvr_secondary_profile.reference_indexes or tuple(
            range(len(uvr_secondary_scores))
        )
        raw_primary_indexes = raw_primary_profile.reference_indexes or tuple(
            range(len(raw_primary_scores))
        )
        raw_secondary_indexes = raw_secondary_profile.reference_indexes or tuple(
            range(len(raw_secondary_scores))
        )
        up = {
            index: float(score)
            for index, score in zip(uvr_primary_indexes, uvr_primary_scores)
        }
        us = {
            index: float(score)
            for index, score in zip(uvr_secondary_indexes, uvr_secondary_scores)
        }
        rp = {
            index: float(score)
            for index, score in zip(raw_primary_indexes, raw_primary_scores)
        }
        rs = {
            index: float(score)
            for index, score in zip(raw_secondary_indexes, raw_secondary_scores)
        }
        common = sorted(set(up) & set(us) & set(rp) & set(rs))
        if not common:
            return 0, 0.0, 0.0
        best_primary = max(min(up[index], rp[index]) for index in common)
        best_secondary = max(min(us[index], rs[index]) for index in common)
        return len(common), float(best_primary), float(best_secondary)

    @staticmethod
    def _diagonal_reference_support(
        uvr_match: SpeakerMatchDecision,
        raw_match: SpeakerMatchDecision,
        uvr_secondary_profile: CAMPlusProfile,
        raw_primary_profile: SpeakerProfile,
        raw_primary_floor: float,
        uvr_secondary_floor: float,
    ) -> tuple[int, float]:
        """Pair raw ERes2Net with UVR CAM++ on the same reference clip.

        UVR can remove speaker harmonics that ERes2Net relies on while CAM++
        remains stable on the separated stem.  A diagonal rescue is therefore
        allowed only when the original-channel ERes2Net score and the
        stem-channel CAM++ score point to the *same* source reference.  This is
        deliberately different from taking two unrelated per-model maxima.
        """

        if (
            raw_match.primary.embedding is None
            or uvr_match.secondary is None
            or uvr_match.secondary.embedding is None
        ):
            return 0, 0.0
        raw_scores = raw_primary_profile.embeddings @ raw_match.primary.embedding
        uvr_scores = (
            uvr_secondary_profile.embeddings @ uvr_match.secondary.embedding
        )
        raw_indexes = raw_primary_profile.reference_indexes or tuple(
            range(len(raw_scores))
        )
        uvr_indexes = uvr_secondary_profile.reference_indexes or tuple(
            range(len(uvr_scores))
        )
        raw_by_index = {
            index: float(score) for index, score in zip(raw_indexes, raw_scores)
        }
        uvr_by_index = {
            index: float(score) for index, score in zip(uvr_indexes, uvr_scores)
        }
        common = sorted(set(raw_by_index) & set(uvr_by_index))
        supported = [
            index
            for index in common
            if raw_by_index[index] >= raw_primary_floor
            and uvr_by_index[index] >= uvr_secondary_floor
        ]
        if supported:
            best_pair = max(
                min(raw_by_index[index], uvr_by_index[index])
                for index in supported
            )
            return len(supported), float(best_pair)

        # A separator can alter the relative ordering of reference clips even
        # though both channels still point at the same target voice.  Retain a
        # weaker shared anchor in that case, while leaving the independent
        # direct-score/gain floors in ``_raw_rescue_gate`` as the hard safety
        # checks.  This recovers clips such as a quiet target utterance whose
        # raw ERes2Net and stem CAM++ maxima land on adjacent references.
        weak_supported = [
            index
            for index in common
            if raw_by_index[index] >= max(0.42, raw_primary_floor - 0.10)
            and uvr_by_index[index] >= max(0.46, uvr_secondary_floor - 0.10)
        ]
        if not weak_supported:
            return 0, 0.0
        best_pair = min(max(raw_by_index.values()), max(uvr_by_index.values()))
        return len(weak_supported), float(best_pair)

    @staticmethod
    def _raw_rescue_stem_floors(threshold):
        threshold = float(threshold)
        return (
            max(0.38, threshold - 0.24), max(0.36, threshold - 0.28),
            max(0.42, threshold - 0.28), max(0.38, threshold - 0.30),
            max(0.36, threshold - 0.32), max(0.28, threshold - 0.36),
        )

    @classmethod
    def _raw_rescue_gate(
        cls,
        uvr_match: SpeakerMatchDecision,
        raw_match: SpeakerMatchDecision,
        threshold: float,
        duration: float,
        *,
        clean_gate: bool,
        allow_raw_rescue: bool,
        channel_duration_delta: float,
        max_channel_duration_delta: float,
        cross_channel_reference_count: int | None = None,
        cross_channel_primary_pair: float | None = None,
        cross_channel_secondary_pair: float | None = None,
        diagonal_reference_count: int | None = None,
        diagonal_reference_pair: float | None = None,
    ) -> tuple[bool, str, dict[str, float | str | bool]]:
        """Apply a conservative original-channel rescue policy.

        The original channel may recover speech detail removed by UVR, but it
        cannot act as an independent identity gate.  A rescue therefore needs
        (1) a caller-confirmed clean/overlap-free segment, (2) a strict raw
        two-model match, (3) minimum direct evidence from *both* UVR models,
        and (4) a measurable raw-channel gain over the failed UVR decision.
        """

        # Floors are intentionally expressed relative to the UI threshold but
        # bounded below.  This prevents a low user threshold from converting
        # the raw channel into a permissive single-route classifier.
        (uvr_primary_floor, uvr_secondary_floor, uvr_primary_max_floor,
         uvr_secondary_max_floor, uvr_pair_floor, uvr_p20_floor) = cls._raw_rescue_stem_floors(threshold)
        raw_primary_floor = max(0.64, float(threshold) - 0.06)
        raw_secondary_floor = max(0.60, float(threshold) - 0.08)
        raw_primary_max_floor = max(0.58, float(threshold) - 0.10)
        raw_secondary_max_floor = max(0.54, float(threshold) - 0.12)
        raw_pair_floor = max(0.52, float(threshold) - 0.14)
        raw_p20_floor = max(0.40, float(threshold) - 0.22)
        diagonal_raw_primary_floor = max(0.54, float(threshold) - 0.14)
        diagonal_uvr_secondary_floor = max(0.56, float(threshold) - 0.12)
        diagonal_uvr_primary_floor = max(0.44, float(threshold) - 0.24)
        diagonal_raw_secondary_floor = max(0.46, float(threshold) - 0.22)
        diagonal_raw_primary_max_floor = max(0.55, float(threshold) - 0.13)
        diagonal_uvr_secondary_max_floor = max(0.56, float(threshold) - 0.12)
        diagonal_raw_primary_p20_floor = max(0.45, float(threshold) - 0.23)
        diagonal_uvr_secondary_p20_floor = max(0.40, float(threshold) - 0.28)
        diagonal_pair_floor = max(0.48, float(threshold) - 0.20)
        diagonal_gain_floor = 0.05

        details: dict[str, float | str | bool] = {
            "raw_rescue_uvr_primary_floor": round(uvr_primary_floor, 5),
            "raw_rescue_uvr_secondary_floor": round(uvr_secondary_floor, 5),
            "raw_rescue_uvr_primary_max_floor": round(uvr_primary_max_floor, 5),
            "raw_rescue_uvr_secondary_max_floor": round(uvr_secondary_max_floor, 5),
            "raw_rescue_uvr_pair_floor": round(uvr_pair_floor, 5),
            "raw_rescue_uvr_p20_floor": round(uvr_p20_floor, 5),
            "raw_rescue_raw_primary_floor": round(raw_primary_floor, 5),
            "raw_rescue_raw_secondary_floor": round(raw_secondary_floor, 5),
            "raw_rescue_raw_primary_max_floor": round(raw_primary_max_floor, 5),
            "raw_rescue_raw_secondary_max_floor": round(raw_secondary_max_floor, 5),
            "raw_rescue_raw_pair_floor": round(raw_pair_floor, 5),
            "raw_rescue_raw_p20_floor": round(raw_p20_floor, 5),
            "raw_rescue_diagonal_raw_primary_floor": round(
                diagonal_raw_primary_floor, 5
            ),
            "raw_rescue_diagonal_uvr_secondary_floor": round(
                diagonal_uvr_secondary_floor, 5
            ),
            "raw_rescue_diagonal_uvr_primary_floor": round(
                diagonal_uvr_primary_floor, 5
            ),
            "raw_rescue_diagonal_raw_secondary_floor": round(
                diagonal_raw_secondary_floor, 5
            ),
            "raw_rescue_diagonal_raw_primary_max_floor": round(
                diagonal_raw_primary_max_floor, 5
            ),
            "raw_rescue_diagonal_uvr_secondary_max_floor": round(
                diagonal_uvr_secondary_max_floor, 5
            ),
            "raw_rescue_diagonal_raw_primary_p20_floor": round(
                diagonal_raw_primary_p20_floor, 5
            ),
            "raw_rescue_diagonal_uvr_secondary_p20_floor": round(
                diagonal_uvr_secondary_p20_floor, 5
            ),
            "raw_rescue_diagonal_pair_floor": round(diagonal_pair_floor, 5),
            "raw_rescue_diagonal_gain_floor": round(diagonal_gain_floor, 5),
            "raw_rescue_channel_duration_delta": round(
                float(channel_duration_delta), 5
            ),
            "raw_rescue_max_channel_duration_delta": round(
                float(max_channel_duration_delta), 5
            ),
        }
        if cross_channel_reference_count is not None:
            details.update(
                {
                    "raw_rescue_cross_reference_count": float(
                        cross_channel_reference_count
                    ),
                    "raw_rescue_cross_primary_pair": round(
                        float(cross_channel_primary_pair or 0.0), 5
                    ),
                    "raw_rescue_cross_secondary_pair": round(
                        float(cross_channel_secondary_pair or 0.0), 5
                    ),
                }
            )
        if diagonal_reference_count is not None:
            details.update(
                {
                    "raw_rescue_diagonal_reference_count": float(
                        diagonal_reference_count
                    ),
                    "raw_rescue_diagonal_reference_pair": round(
                        float(diagonal_reference_pair or 0.0), 5
                    ),
                }
            )

        if not allow_raw_rescue:
            return False, "disabled", details
        if not clean_gate:
            return False, "clean_gate_disabled", details
        if channel_duration_delta > max_channel_duration_delta:
            return False, "channel_duration_mismatch", details
        if duration < cls.SHORT_MIN_DURATION:
            return False, "duration_too_short", details
        if raw_match.secondary is None or uvr_match.secondary is None:
            return False, "missing_secondary_decision", details
        # A sustained low window in the UVR stem usually means a speaker
        # switch/overlap rather than harmless separator damage.  Do not let
        # the raw channel bridge that identity boundary.
        if not cls._window_continuity(
            uvr_match.primary,
            uvr_match.secondary,
            duration,
            threshold,
        ):
            return False, "uvr_discontinuous", details

        uvr_primary = uvr_match.primary
        uvr_secondary = uvr_match.secondary
        raw_primary = raw_match.primary
        raw_secondary = raw_match.secondary
        uvr_evidence = (
            uvr_primary.score >= uvr_primary_floor
            and uvr_secondary.score >= uvr_secondary_floor
            and uvr_primary.reference_max_score >= uvr_primary_max_floor
            and uvr_secondary.reference_max_score >= uvr_secondary_max_floor
            and uvr_match.paired_reference_median >= uvr_pair_floor
            and max(uvr_primary.window_p20_score, uvr_secondary.window_p20_score)
            >= uvr_p20_floor
        )
        details["raw_rescue_uvr_partial_evidence"] = uvr_evidence
        if not uvr_evidence:
            return False, "uvr_insufficient_evidence", details

        strict_raw_evidence = (
            raw_match.accepted
            and raw_match.tier in {"short_strong", "strong", "balanced"}
            and raw_primary.score >= raw_primary_floor
            and raw_secondary.score >= raw_secondary_floor
            and raw_primary.reference_max_score >= raw_primary_max_floor
            and raw_secondary.reference_max_score >= raw_secondary_max_floor
            and raw_match.paired_reference_median >= raw_pair_floor
            and max(raw_primary.window_p20_score, raw_secondary.window_p20_score)
            >= raw_p20_floor
        )
        details["raw_rescue_raw_strong_evidence"] = strict_raw_evidence

        diagonal_evidence = (
            raw_primary.score - uvr_primary.score >= diagonal_gain_floor
            and raw_primary.score >= diagonal_raw_primary_floor
            and uvr_secondary.score >= diagonal_uvr_secondary_floor
            and uvr_primary.score >= diagonal_uvr_primary_floor
            and raw_secondary.score >= diagonal_raw_secondary_floor
            and raw_primary.reference_max_score
            >= diagonal_raw_primary_max_floor
            and uvr_secondary.reference_max_score
            >= diagonal_uvr_secondary_max_floor
            and raw_primary.window_p20_score
            >= diagonal_raw_primary_p20_floor
            and uvr_secondary.window_p20_score
            >= diagonal_uvr_secondary_p20_floor
            and max(
                raw_match.paired_reference_median,
                uvr_match.paired_reference_median,
            )
            >= diagonal_pair_floor
            and int(diagonal_reference_count or 0) > 0
            and float(diagonal_reference_pair or 0.0) >= diagonal_pair_floor
        )
        details["raw_rescue_diagonal_evidence"] = diagonal_evidence
        details["raw_rescue_diagonal_primary_gain"] = round(
            raw_primary.score - uvr_primary.score, 5
        )

        if not strict_raw_evidence and not diagonal_evidence:
            return False, "raw_and_diagonal_evidence_below_floor", details

        if strict_raw_evidence and cross_channel_reference_count is not None:
            shared_primary_floor = min(uvr_primary_floor, raw_primary_floor)
            shared_secondary_floor = min(uvr_secondary_floor, raw_secondary_floor)
            shared_reference = (
                cross_channel_reference_count > 0
                and float(cross_channel_primary_pair or 0.0) >= shared_primary_floor
                and float(cross_channel_secondary_pair or 0.0)
                >= shared_secondary_floor
            )
            details["raw_rescue_cross_reference_support"] = shared_reference
            if not shared_reference:
                return False, "cross_channel_reference_mismatch", details

        gains = {
            "primary": raw_primary.score - uvr_primary.score,
            "secondary": raw_secondary.score - uvr_secondary.score,
            "paired": raw_match.paired_reference_median
            - uvr_match.paired_reference_median,
        }
        details.update(
            {
                "raw_rescue_primary_gain": round(gains["primary"], 5),
                "raw_rescue_secondary_gain": round(gains["secondary"], 5),
                "raw_rescue_paired_gain": round(gains["paired"], 5),
            }
        )
        if strict_raw_evidence and max(gains.values()) < 0.03:
            return False, "raw_gain_insufficient", details
        details["raw_rescue_mode"] = (
            "strict_raw" if strict_raw_evidence else "diagonal"
        )
        return (
            True,
            "accepted" if strict_raw_evidence else "accepted_diagonal",
            details,
        )

    @classmethod
    def _raw_rescue_prefilter(
        cls,
        uvr_match: SpeakerMatchDecision,
        threshold: float,
        duration: float,
    ) -> tuple[bool, str]:
        """Reject obviously impossible rescues before loading the raw clip.

        A failed stem decision can only be rescued when it still contains a
        minimum amount of evidence.  Applying this inexpensive check before
        the original-channel models avoids running two extra encoders for
        every background/noise VAD island while retaining the lower floors
        needed by the diagonal rescue path.
        """

        if duration < cls.SHORT_MIN_DURATION:
            return False, "duration_too_short"
        secondary = uvr_match.secondary
        if secondary is None:
            return False, "missing_secondary_decision"
        primary = uvr_match.primary
        if not cls._window_continuity(primary, secondary, duration, threshold):
            return False, "uvr_discontinuous"
        (primary_floor, secondary_floor, primary_max_floor,
         secondary_max_floor, pair_floor, p20_floor) = cls._raw_rescue_stem_floors(threshold)
        possible = (
            primary.score >= primary_floor
            and secondary.score >= secondary_floor
            and primary.reference_max_score >= primary_max_floor
            and secondary.reference_max_score >= secondary_max_floor
            and uvr_match.paired_reference_median >= pair_floor
            and max(primary.window_p20_score, secondary.window_p20_score)
            >= p20_floor
        )
        return (True, "eligible") if possible else (False, "uvr_prefilter_below_floor")

    def verify_dual_channel_waveform(
        self,
        uvr_waveform: torch.Tensor,
        raw_waveform: torch.Tensor | None,
        profile: SpeakerMatchProfile,
        threshold: float,
        duration: float,
        window_seconds: float = 1.8,
        hop_seconds: float = 0.9,
        *,
        clean_gate: bool = False,
        allow_raw_rescue: bool = True,
        audit_raw_on_uvr_accept: bool = False,
        audit_raw_channel: bool = False,
        max_channel_duration_delta: float = 0.25,
    ) -> SpeakerMatchDecision:
        """Verify a stem and its time-aligned original waveform together.

        The UVR/stem result is always returned as ``primary``/``secondary``.
        Original-channel scores are attached as ``raw_*`` fields and scalar
        diagnostics.  Only a failed UVR decision can enter the raw rescue gate;
        a clean-gate assertion from the caller is mandatory because this class
        cannot itself determine whether music or singing remains in the raw
        waveform.  Accepted UVR decisions skip raw inference by default;
        ``audit_raw_on_uvr_accept=True`` enables it for diagnostic A/B runs.
        ``audit_raw_channel=True`` also collects evidence after a failed UVR
        result without bypassing the separate rescue decision gate.
        """

        secondary_profile = self._ensure_secondary(profile)
        uvr_match = self._verify_channel_waveform(
            uvr_waveform,
            profile.primary,
            secondary_profile,
            threshold,
            duration,
            window_seconds=window_seconds,
            hop_seconds=hop_seconds,
        )

        diagnostics = dict(uvr_match.diagnostics)
        diagnostics.update(self._channel_diagnostics("uvr", uvr_match))
        diagnostics.update(
            {
                "dual_channel": True,
                "dual_channel_primary": "uvr",
                "raw_rescue": False,
                "raw_rescue_reason": "uvr_accepted"
                if uvr_match.accepted
                else "pending",
                "raw_channel_available": False,
                "raw_profile_available": False,
                "raw_clean_gate": bool(clean_gate),
                "raw_rescue_enabled": bool(allow_raw_rescue),
                "raw_audit_on_uvr_accept": bool(audit_raw_on_uvr_accept),
                "raw_explicit_audit": bool(audit_raw_channel),
                "raw_channel_skipped": False,
            }
        )

        # The original channel exists to recover separator-damaged rejects.
        # Running it for a clean UVR acceptance roughly doubles the speaker
        # inference cost without changing the decision.  Diagnostic A/B runs
        # can opt in explicitly when both-channel scores are needed.
        if uvr_match.accepted and not (
            audit_raw_on_uvr_accept or audit_raw_channel
        ):
            diagnostics["raw_rescue_reason"] = "skipped_uvr_accepted"
            diagnostics["raw_channel_skipped"] = True
            return replace(
                uvr_match,
                diagnostics=diagnostics,
                raw_tier=None,
            )

        raw_primary_profile = getattr(profile, "raw_primary", None)
        raw_secondary_profile = getattr(profile, "raw_secondary", None)
        if raw_primary_profile is None or raw_secondary_profile is None:
            diagnostics["raw_rescue_reason"] = (
                "uvr_accepted" if uvr_match.accepted else "raw_profile_unavailable"
            )
            return replace(
                uvr_match,
                diagnostics=diagnostics,
                raw_tier=None,
            )

        # This floor belongs to rescuing a failed stem, not to auditing an
        # accepted stem.  Short accepted turns still need the original-channel
        # evidence when a final exclusion-person review explicitly asks for it.
        if not uvr_match.accepted and not audit_raw_channel:
            possible, prefilter_reason = self._raw_rescue_prefilter(
                uvr_match,
                threshold,
                duration,
            )
            if not possible:
                diagnostics["raw_rescue_reason"] = prefilter_reason
                diagnostics["raw_channel_skipped"] = True
                return replace(
                    uvr_match,
                    diagnostics=diagnostics,
                    raw_tier=None,
                )

        if raw_waveform is None:
            diagnostics["raw_rescue_reason"] = (
                "uvr_accepted" if uvr_match.accepted else "raw_waveform_unavailable"
            )
            return replace(
                uvr_match,
                diagnostics=diagnostics,
                raw_tier=None,
            )

        raw_value = raw_waveform.detach().float().flatten()
        uvr_value = uvr_waveform.detach().float().flatten()
        raw_duration = float(raw_value.numel()) / 16000.0
        uvr_duration = float(uvr_value.numel()) / 16000.0
        duration_delta = abs(raw_duration - uvr_duration)
        diagnostics.update(
            {
                "raw_channel_available": bool(raw_value.numel()),
                "raw_profile_available": True,
                "uvr_waveform_samples": float(uvr_value.numel()),
                "raw_waveform_samples": float(raw_value.numel()),
                "uvr_waveform_duration": round(uvr_duration, 5),
                "raw_waveform_duration": round(raw_duration, 5),
                "raw_waveform_duration_delta": round(duration_delta, 5),
            }
        )
        if not raw_value.numel():
            diagnostics["raw_rescue_reason"] = (
                "uvr_accepted" if uvr_match.accepted else "raw_waveform_empty"
            )
            return replace(uvr_match, diagnostics=diagnostics, raw_tier=None)

        raw_match = self._verify_channel_waveform(
            raw_value,
            raw_primary_profile,
            raw_secondary_profile,
            threshold,
            duration,
            window_seconds=window_seconds,
            hop_seconds=hop_seconds,
        )
        diagnostics.update(self._channel_diagnostics("raw", raw_match))
        # Reference indexes only have cross-channel meaning when the caller
        # supplied the same number/order of UVR and raw reference clips.  A
        # mismatched list is still useful for diagnostics, but it must not be
        # treated as an implicit correspondence for rescue.
        if len(profile.reference_paths) != len(profile.raw_reference_paths):
            cross_reference_count, cross_primary_pair, cross_secondary_pair = (
                0,
                0.0,
                0.0,
            )
            diagonal_reference_count, diagonal_reference_pair = 0, 0.0
        else:
            cross_reference_count, cross_primary_pair, cross_secondary_pair = (
                self._cross_channel_reference_support(
                    uvr_match,
                    raw_match,
                    profile.primary,
                    secondary_profile,
                    raw_primary_profile,
                    raw_secondary_profile,
                )
            )
            diagonal_reference_count, diagonal_reference_pair = (
                self._diagonal_reference_support(
                    uvr_match,
                    raw_match,
                    secondary_profile,
                    raw_primary_profile,
                    max(0.55, float(threshold) - 0.13),
                    max(0.56, float(threshold) - 0.12),
                )
            )
        diagnostics.update(
            {
                "raw_rescue_cross_reference_count": float(cross_reference_count),
                "raw_rescue_cross_primary_pair": round(cross_primary_pair, 5),
                "raw_rescue_cross_secondary_pair": round(cross_secondary_pair, 5),
                "raw_rescue_diagonal_reference_count": float(
                    diagonal_reference_count
                ),
                "raw_rescue_diagonal_reference_pair": round(
                    diagonal_reference_pair, 5
                ),
            }
        )

        # A clean UVR decision remains authoritative.  We still compute and
        # expose raw evidence so callers can audit separator damage without
        # changing an already accepted result.
        if uvr_match.accepted:
            diagnostics["raw_rescue_reason"] = "uvr_accepted"
            return replace(
                uvr_match,
                diagnostics=diagnostics,
                raw_primary=raw_match.primary,
                raw_secondary=raw_match.secondary,
                raw_tier=raw_match.tier,
            )

        rescued, reason, gate_details = self._raw_rescue_gate(
            uvr_match,
            raw_match,
            threshold,
            duration,
            clean_gate=clean_gate,
            allow_raw_rescue=allow_raw_rescue,
            channel_duration_delta=duration_delta,
            max_channel_duration_delta=max_channel_duration_delta,
            cross_channel_reference_count=cross_reference_count,
            cross_channel_primary_pair=cross_primary_pair,
            cross_channel_secondary_pair=cross_secondary_pair,
            diagonal_reference_count=diagonal_reference_count,
            diagonal_reference_pair=diagonal_reference_pair,
        )
        diagnostics.update(gate_details)
        diagnostics["raw_rescue_reason"] = reason
        diagnostics["raw_rescue"] = rescued
        if rescued:
            diagnostics["speaker_tier"] = "raw_rescue"
            diagnostics["speaker_match_mode"] = "raw_rescue"
            return replace(
                uvr_match,
                accepted=True,
                match_mode="raw_rescue",
                tier="raw_rescue",
                merge_only=False,
                diagnostics=diagnostics,
                raw_primary=raw_match.primary,
                raw_secondary=raw_match.secondary,
                raw_tier=raw_match.tier,
            )
        return replace(
            uvr_match,
            diagnostics=diagnostics,
            raw_primary=raw_match.primary,
            raw_secondary=raw_match.secondary,
            raw_tier=raw_match.tier,
        )

    def verify_dual_channel(
        self,
        uvr_candidate_path: Path,
        raw_candidate_path: Path,
        profile: SpeakerMatchProfile,
        threshold: float,
        duration: float,
        window_seconds: float = 1.8,
        hop_seconds: float = 0.9,
        *,
        clean_gate: bool = False,
        allow_raw_rescue: bool = True,
        audit_raw_on_uvr_accept: bool = False,
        audit_raw_channel: bool = False,
        max_channel_duration_delta: float = 0.25,
    ) -> SpeakerMatchDecision:
        """Path-based convenience wrapper for :meth:`verify_dual_channel_waveform`."""

        return self.verify_dual_channel_waveform(
            load_mono(uvr_candidate_path, 16000),
            load_mono(raw_candidate_path, 16000),
            profile,
            threshold,
            duration,
            window_seconds=window_seconds,
            hop_seconds=hop_seconds,
            clean_gate=clean_gate,
            allow_raw_rescue=allow_raw_rescue,
            audit_raw_on_uvr_accept=audit_raw_on_uvr_accept,
            audit_raw_channel=audit_raw_channel,
            max_channel_duration_delta=max_channel_duration_delta,
        )

    def embedding_pair(self, candidate_path: Path) -> tuple[torch.Tensor, torch.Tensor]:
        """Return normalized embeddings from both verifier models."""

        waveform = load_mono(candidate_path, 16000)
        if self.secondary is None:
            raise RuntimeError("CAM++ 声纹模型尚未建立参考 profile")
        return (
            self.primary._embedding_from_waveform(waveform),
            self.secondary._embedding_from_waveform(waveform),
        )

    def split_speaker_spans(
        self,
        audio_path: Path,
        spans: Sequence[TimeSpan],
        *,
        progress: Callable[[float, str], None] | None = None,
        **kwargs: float,
    ) -> list[TimeSpan]:
        """Split VAD spans at local speaker changes before transcription."""

        splitter = LocalSpeakerTurnSplitter(
            self.primary,
            secondary_factory=self._boundary_secondary_factory,
        )
        return splitter.split_speaker_spans(audio_path, spans, progress=progress, **kwargs)

    def locate_target_spans(
        self,
        audio_path: Path,
        spans: Sequence[TimeSpan],
        profile: SpeakerMatchProfile,
        *,
        progress: Callable[[float, str], None] | None = None,
        use_wavlm: bool = True,
        **kwargs: float,
    ) -> list[TimeSpan]:
        """Find continuous target-speaker regions before transcription."""

        secondary_profile = self._ensure_secondary(profile)
        assert self.secondary is not None
        locator = TargetSpeakerSpanLocator(
            self.primary,
            self.secondary,
            profile.primary,
            secondary_profile,
            tertiary_factory=(lambda: self._tertiary_pair(profile)) if use_wavlm else None,
        )
        located = locator.locate(audio_path, spans, progress=progress, **kwargs)
        self.tertiary_target_spans = list(locator.tertiary_target_spans)
        return located

    def _boundary_secondary_factory(self) -> CAMPlusVerifier:
        if self.boundary_secondary is None:
            self.status("检测到疑似换人：正在加载 CAM++ 边界模型")
            self.boundary_secondary = self.secondary or self._cache_model(pooled_encoder(CAMPlusVerifier, self.device, CAMPLUS_MODEL))
            self.status("CAM++ 边界模型已就绪")
        return self.boundary_secondary


class TargetSpeakerSpanLocator:
    """Classify local windows as target/non-target and form target turns.

    This is deliberately narrower than generic diarization: the application
    only needs boundaries where the target speaker starts or stops. Acoustic
    changes inside one target-speaker turn therefore do not create output
    fragments unless the local target evidence itself disappears.
    """

    SAMPLE_RATE = 16000

    def __init__(
        self,
        primary: SpeakerVerifier,
        secondary: CAMPlusVerifier,
        primary_profile: SpeakerProfile,
        secondary_profile: CAMPlusProfile,
        tertiary_factory: Callable[
            [], tuple[WavLMSpeakerVerifier, WavLMProfile]
        ]
        | None = None,
    ) -> None:
        self.primary = primary
        self.secondary = secondary
        self.primary_profile = primary_profile
        self.secondary_profile = secondary_profile
        self.tertiary_factory = tertiary_factory
        self.tertiary_target_spans: list[TimeSpan] = []

    @staticmethod
    def _normalize_spans(spans: Sequence[TimeSpan], duration: float) -> list[TimeSpan]:
        output: list[TimeSpan] = []
        for span in sorted(spans, key=lambda item: (item.start, item.end)):
            start = max(0.0, min(duration, float(span.start)))
            end = max(start, min(duration, float(span.end)))
            if end > start:
                output.append(TimeSpan(start, end))
        return output

    @staticmethod
    def _smooth(states: list[bool]) -> list[bool]:
        if len(states) < 3:
            return states
        output = list(states)
        for index in range(1, len(states) - 1):
            if states[index - 1] == states[index + 1] != states[index]:
                output[index] = states[index - 1]
        return output

    def locate(
        self,
        audio_path: Path,
        spans: Sequence[TimeSpan],
        *,
        window_seconds: float = 1.80,
        hop_seconds: float = 0.45,
        primary_floor: float = 0.54,
        secondary_floor: float = 0.46,
        strong_primary: float = 0.64,
        strong_secondary: float = 0.60,
        minimum_target_seconds: float = 1.0,
        bridge_seconds: float = 0.65,
        progress: Callable[[float, str], None] | None = None,
    ) -> list[TimeSpan]:
        if window_seconds <= 0 or hop_seconds <= 0 or hop_seconds > window_seconds:
            raise ValueError("目标声纹滑窗参数无效")
        progress = progress or (lambda _value, _message: None)
        self.tertiary_target_spans = []
        waveform = (audio_path if isinstance(audio_path, torch.Tensor)
                    else load_mono(audio_path, self.SAMPLE_RATE))
        duration = waveform.numel() / self.SAMPLE_RATE
        normalized = self._normalize_spans(spans, duration)

        plans: list[tuple[int, float, float]] = []
        for span_index, span in enumerate(normalized):
            if span.duration <= window_seconds:
                plans.append((span_index, span.start, span.end))
                continue
            starts: list[float] = []
            cursor = span.start
            while cursor + window_seconds < span.end:
                starts.append(cursor)
                cursor += hop_seconds
            last = max(span.start, span.end - window_seconds)
            if not starts or abs(starts[-1] - last) > 1e-6:
                starts.append(last)
            plans.extend((span_index, start, min(span.end, start + window_seconds)) for start in starts)
        if not plans:
            progress(1.0, "目标声纹定位完成：没有讲话窗口")
            return []

        windows = [
            waveform[int(round(start * self.SAMPLE_RATE)) : int(round(end * self.SAMPLE_RATE))]
            for _span_index, start, end in plans
        ]
        progress(0.0, f"目标声纹定位：ERes2Net 0/{len(windows)}")
        primary_embeddings = self.primary._embeddings_from_waveforms(
            windows,
            progress=lambda completed, total: progress(
                0.45 * completed / max(1, total),
                f"目标声纹定位：ERes2Net {completed}/{total}",
            ),
        )
        progress(0.45, f"目标声纹定位：CAM++ 0/{len(windows)}")
        secondary_embeddings = self.secondary._embeddings_from_waveforms(
            windows,
            progress=lambda completed, total: progress(
                0.45 + 0.45 * completed / max(1, total),
                f"目标声纹定位：CAM++ {completed}/{total}",
            ),
        )

        primary_scores = primary_embeddings @ self.primary_profile.centroid
        secondary_scores = secondary_embeddings @ self.secondary_profile.centroid
        primary_reference = primary_embeddings @ self.primary_profile.embeddings.T
        secondary_reference = secondary_embeddings @ self.secondary_profile.embeddings.T
        primary_max = primary_reference.max(dim=1).values
        secondary_max = secondary_reference.max(dim=1).values

        states: list[bool] = []
        ambiguous_indexes: list[int] = []
        for index, (p_score, s_score, p_max, s_max) in enumerate(
            zip(primary_scores, secondary_scores, primary_max, secondary_max)
        ):
            p_value = float(p_score)
            s_value = float(s_score)
            p_reference = float(p_max)
            s_reference = float(s_max)
            balanced = (
                p_value >= primary_floor
                and s_value >= secondary_floor
                and p_reference >= primary_floor - 0.02
                and s_reference >= secondary_floor - 0.02
            )
            # CAM++ is the main protection against ERes2Net confusing a
            # similar voice; ERes2Net must still provide minimum support.
            strong = s_value >= strong_secondary and p_value >= primary_floor
            standard = balanced or strong
            states.append(standard)
            if (
                not standard
                and self.tertiary_factory is not None
                and p_value >= 0.38
                and s_value >= 0.46
                and s_value - p_value >= 0.02
                and s_reference >= 0.44
            ):
                ambiguous_indexes.append(index)

        standard_counts: dict[int, int] = {}
        plan_counts: dict[int, int] = {}
        for plan_index, (span_index, _start, _end) in enumerate(plans):
            plan_counts[span_index] = plan_counts.get(span_index, 0) + 1
            if states[plan_index]:
                standard_counts[span_index] = standard_counts.get(span_index, 0) + 1
        # WavLM may repair a genuinely missed island, but it must not fill
        # holes inside an already well-supported target region. Filling those
        # holes can bridge another speaker or expand a correct sentence edge.
        ambiguous_indexes = [
            index
            for index in ambiguous_indexes
            if standard_counts.get(plans[index][0], 0) <= 1
            and standard_counts.get(plans[index][0], 0)
            / max(1, plan_counts.get(plans[index][0], 1))
            <= 0.25
        ]

        tertiary_indexes: set[int] = set()
        review = None
        if ambiguous_indexes and self.tertiary_factory is not None:
            progress(0.90, f"双模型歧义窗口：WavLM 复核 0/{len(ambiguous_indexes)}")
            review = wavlm_features(
                self.tertiary_factory, [windows[index] for index in ambiguous_indexes],
                progress=lambda completed, total: progress(
                    0.90 + 0.10 * completed / max(1, total),
                    f"双模型歧义窗口：WavLM 复核 {completed}/{total}",
                ),
            )
        if review is not None:
            tertiary_profile, tertiary_embeddings = review
            tertiary_scores = tertiary_embeddings @ tertiary_profile.centroid
            tertiary_max = (
                tertiary_embeddings @ tertiary_profile.embeddings.T
            ).max(dim=1).values
            floor = tertiary_profile.acceptance_floor
            for index, wavlm_score, wavlm_max in zip(
                ambiguous_indexes, tertiary_scores, tertiary_max
            ):
                p_value = float(primary_scores[index])
                s_value = float(secondary_scores[index])
                s_reference = float(secondary_max[index])
                if (
                    p_value >= 0.40
                    and s_value >= 0.50
                    and s_value - p_value >= 0.03
                    and s_reference >= 0.46
                    and float(wavlm_score) >= floor - 0.05
                    and float(wavlm_max) >= floor
                ):
                    states[index] = True
                    tertiary_indexes.add(index)
        else:
            progress(1.0, "目标声纹定位：没有需要第三模型复核的窗口")

        by_span: dict[int, list[int]] = {}
        for plan_index, (span_index, _start, _end) in enumerate(plans):
            by_span.setdefault(span_index, []).append(plan_index)

        target_spans: list[TimeSpan] = []
        tertiary_target_spans: list[TimeSpan] = []
        half = window_seconds / 2.0
        for span_index, indexes in by_span.items():
            span = normalized[span_index]
            local_states = self._smooth([states[index] for index in indexes])
            intervals: list[TimeSpan] = []
            for plan_index, state in zip(indexes, local_states):
                if not state:
                    continue
                _item_span, start, end = plans[plan_index]
                center = (start + end) / 2.0
                interval = TimeSpan(
                    max(span.start, center - half),
                    min(span.end, center + half),
                )
                if intervals and interval.start <= intervals[-1].end + bridge_seconds:
                    intervals[-1] = TimeSpan(intervals[-1].start, max(intervals[-1].end, interval.end))
                else:
                    intervals.append(interval)
            target_spans.extend(item for item in intervals if item.duration >= minimum_target_seconds)
            tertiary_intervals: list[TimeSpan] = []
            for plan_index in indexes:
                if plan_index not in tertiary_indexes:
                    continue
                _item_span, start, end = plans[plan_index]
                center = (start + end) / 2.0
                interval = TimeSpan(
                    max(span.start, center - half),
                    min(span.end, center + half),
                )
                if (
                    tertiary_intervals
                    and interval.start <= tertiary_intervals[-1].end + bridge_seconds
                ):
                    tertiary_intervals[-1] = TimeSpan(
                        tertiary_intervals[-1].start,
                        max(tertiary_intervals[-1].end, interval.end),
                    )
                else:
                    tertiary_intervals.append(interval)
            tertiary_target_spans.extend(tertiary_intervals)
        self.tertiary_target_spans = tertiary_target_spans
        progress(1.0, f"目标声纹定位完成：找到 {len(target_spans)} 个目标人物回合")
        return target_spans


class LocalSpeakerTurnSplitter:
    """Detect local speaker changes without assigning global speaker clusters.

    The splitter compares audio immediately to the left and right of each
    scan point.  ERes2Net proposes candidates; CAM++ independently confirms
    them.  Confirmed nearby candidates are collapsed into one boundary and
    each input VAD span is returned as continuous single-speaker ``TimeSpan``
    objects.  It deliberately does not label or globally cluster speakers.

    Parameters are conservative defaults for dialogue after vocal separation.
    ``scan_hop_seconds`` controls boundary precision, while
    ``context_seconds`` controls how much speech each model sees on either
    side.  Near VAD edges the context may be as short as 0.4 seconds; both
    embedding front ends pad those windows before inference.
    """

    SAMPLE_RATE = 16000

    def __init__(
        self,
        primary: SpeakerVerifier,
        secondary: CAMPlusVerifier | None = None,
        secondary_factory: Callable[[], CAMPlusVerifier] | None = None,
    ) -> None:
        self.primary = primary
        self.secondary = secondary
        self.secondary_factory = secondary_factory

    def _ensure_secondary(self) -> CAMPlusVerifier:
        if self.secondary is None:
            if self.secondary_factory is not None:
                self.secondary = self.secondary_factory()
            else:
                device = "cuda" if self.primary.device.type == "cuda" else "cpu"
                self.secondary = CAMPlusVerifier(device)
        return self.secondary

    @staticmethod
    def _normalize_spans(spans: Iterable[TimeSpan], duration: float) -> list[TimeSpan]:
        normalized: list[TimeSpan] = []
        for span in sorted(spans, key=lambda item: (item.start, item.end)):
            start = max(0.0, min(float(span.start), duration))
            end = max(start, min(float(span.end), duration))
            if end > start:
                normalized.append(TimeSpan(start, end))
        return normalized

    @staticmethod
    def _rms_db(waveform: torch.Tensor) -> float:
        rms = torch.sqrt(torch.mean(waveform.square()) + 1e-12)
        return float(20.0 * torch.log10(rms + 1e-12))

    @staticmethod
    def _embedding_similarity(
        verifier: SpeakerVerifier | CAMPlusVerifier,
        waveform: torch.Tensor,
        left_start: int,
        boundary: int,
        right_end: int,
    ) -> float:
        left = verifier._embedding_from_waveform(waveform[left_start:boundary])
        right = verifier._embedding_from_waveform(waveform[boundary:right_end])
        return float(left @ right)

    @staticmethod
    def _confidence(primary_similarity: float, secondary_similarity: float) -> float:
        primary_strength = max(0.0, min(1.0, (0.72 - primary_similarity) / 0.42))
        secondary_strength = max(0.0, min(1.0, (0.60 - secondary_similarity) / 0.38))
        return round((primary_strength + secondary_strength) / 2.0, 5)

    @staticmethod
    def _is_confirmed_change(
        primary_similarity: float,
        secondary_similarity: float,
        primary_drop: float,
        secondary_drop: float,
        primary_threshold: float,
        secondary_threshold: float,
        minimum_similarity_drop: float,
    ) -> bool:
        """Require low cross-model similarity plus corroborated local drop."""

        low_cross_similarity = (
            primary_similarity <= primary_threshold
            and secondary_similarity <= secondary_threshold
        )
        # A prosody change can make one embedding dip even when the speaker
        # has not changed.  Require the second model to corroborate at least
        # part of the drop instead of accepting any non-negative value.
        corroborated_drop = (
            primary_drop >= minimum_similarity_drop
            and secondary_drop >= minimum_similarity_drop * 0.25
        ) or (
            secondary_drop >= minimum_similarity_drop
            and primary_drop >= minimum_similarity_drop * 0.25
        )
        return low_cross_similarity and corroborated_drop

    def confirm_boundary_proposals(
        self, waveform: torch.Tensor, span: TimeSpan, proposals: Iterable[float],
        *, context_seconds: float = 1.2, minimum_context_seconds: float = .35,
        primary_threshold: float = .68, secondary_threshold: float = .52,
        minimum_similarity_drop: float = .06, silence_db: float = -60.,
    ) -> list[float]:
        """Confirm proposed cuts using both models and within-side baselines.

        Neighbouring proposals bound each context, so a brief intervening
        speaker is never averaged together with speech beyond the next cut.
        An invalid or silent context supplies no evidence for a hard boundary.
        """
        return self.confirm_many_boundary_proposals(
            waveform, [(span, proposals)], context_seconds=context_seconds,
            minimum_context_seconds=minimum_context_seconds, primary_threshold=primary_threshold,
            secondary_threshold=secondary_threshold, minimum_similarity_drop=minimum_similarity_drop,
            silence_db=silence_db,
        )[0]

    def confirm_many_boundary_proposals(
        self, waveform: torch.Tensor, items: Sequence[tuple[TimeSpan, Iterable[float]]],
        *, context_seconds: float = 1.2, minimum_context_seconds: float = .35,
        primary_threshold: float = .68, secondary_threshold: float = .52,
        minimum_similarity_drop: float = .06, silence_db: float = -60.,
    ) -> list[list[float]]:
        """Score unique contexts once per encoder, keeping each span's neighbouring cuts."""
        if not (0 < minimum_context_seconds <= context_seconds):
            raise ValueError("Invalid boundary confirmation context")
        wave = waveform.detach().reshape(-1)
        confirmed = [[] for _ in items]
        plans = []
        for item_index, (span, proposals) in enumerate(items):
            points = sorted({float(point) for point in proposals
                             if math.isfinite(float(point))
                             and span.start + minimum_context_seconds <= float(point)
                             <= span.end - minimum_context_seconds})
            edges = [span.start, *points, span.end]
            for index, point in enumerate(points, 1):
                left = max(edges[index - 1], point - context_seconds)
                right = min(edges[index + 1], point + context_seconds)
                if min(point - left, right - point) < minimum_context_seconds - 1e-9:
                    continue
                a, b, c = [round(value * self.SAMPLE_RATE) for value in (left, point, right)]
                if not 0 <= a < b < c <= wave.numel():
                    continue
                middle_left, middle_right = (a + b) // 2, (b + c) // 2
                ranges = ((a, b), (b, c), (a, middle_left), (middle_left, b),
                          (b, middle_right), (middle_right, c))
                if any(end <= start or not bool(torch.isfinite(wave[start:end]).all())
                       or self._rms_db(wave[start:end]) <= silence_db for start, end in ranges):
                    continue
                plans.append(((item_index, point), ranges))
        if not plans:
            return confirmed

        def similarities(encoder, active):
            ranges = list(dict.fromkeys(pair for _, pairs in active for pair in pairs))
            # The encoders' cached batches also reuse these views later in the run.
            embeddings = torch.as_tensor(encoder._embeddings_from_waveforms(
                [wave[start:end] for start, end in ranges])).float().cpu()
            if embeddings.ndim != 2 or len(embeddings) != len(ranges):
                raise ValueError("One embedding is required for each boundary context")
            valid = torch.isfinite(embeddings).all(dim=1) & (embeddings.norm(dim=1) > 1e-8)
            embeddings = F.normalize(embeddings, dim=1)
            cache = {key: (embedding if ok else None)
                     for key, embedding, ok in zip(ranges, embeddings, valid)}
            scores = {}
            for key, pairs in active:
                rows = [cache[pair] for pair in pairs]
                if any(row is None for row in rows):
                    continue
                cross = float(rows[0] @ rows[1])
                baseline = min(float(rows[2] @ rows[3]), float(rows[4] @ rows[5]))
                scores[key] = cross, baseline - cross
            return scores

        primary = similarities(self.primary, plans)
        candidates = [(key, pairs) for key, pairs in plans if key in primary
                      and primary[key][0] <= primary_threshold
                      and primary[key][1] >= minimum_similarity_drop * .25]
        if not candidates:
            return confirmed
        secondary = similarities(self._ensure_secondary(), candidates)
        for key, _ in candidates:
            if key in secondary and self._is_confirmed_change(
                    primary[key][0], secondary[key][0], primary[key][1], secondary[key][1],
                    primary_threshold, secondary_threshold, minimum_similarity_drop):
                item_index, point = key
                confirmed[item_index].append(point)
        return confirmed

    @staticmethod
    def _collapse_candidates(
        candidates: list[SpeakerBoundary],
        minimum_separation_seconds: float,
    ) -> list[SpeakerBoundary]:
        if not candidates:
            return []
        groups: list[list[SpeakerBoundary]] = [[candidates[0]]]
        for candidate in candidates[1:]:
            if candidate.time - groups[-1][-1].time <= minimum_separation_seconds:
                groups[-1].append(candidate)
            else:
                groups.append([candidate])
        output: list[SpeakerBoundary] = []
        for group in groups:
            representative = min(
                group,
                key=lambda item: (
                    (item.primary_similarity + (item.secondary_similarity or 1.0)) / 2.0,
                    -item.confidence,
                ),
            )
            output.append(
                SpeakerBoundary(
                    # Use the strongest local observation instead of the
                    # arithmetic center; asymmetric speech around a turn can
                    # otherwise move the cut noticeably toward one speaker.
                    time=representative.time,
                    primary_similarity=representative.primary_similarity,
                    secondary_similarity=representative.secondary_similarity,
                    confidence=max(item.confidence for item in group),
                    primary_drop=representative.primary_drop,
                    secondary_drop=representative.secondary_drop,
                )
            )
        return output

    def detect_speaker_boundaries(
        self,
        audio_path: Path,
        spans: Sequence[TimeSpan],
        *,
        context_seconds: float = 1.20,
        scan_hop_seconds: float = 0.25,
        primary_threshold: float = 0.68,
        secondary_threshold: float = 0.52,
        primary_candidate_threshold: float = 0.74,
        minimum_similarity_drop: float = 0.06,
        minimum_separation_seconds: float = 0.55,
        silence_db: float = -48.0,
        progress: Callable[[float, str], None] | None = None,
    ) -> list[SpeakerBoundary]:
        """Return locally confirmed speaker-change boundaries.

        A boundary is accepted only when both embedding models have low
        cross-boundary similarity and at least one model sees a meaningful
        local drop while the other corroborates part of that drop. Low
        similarity alone is never enough to split a turn.
        """

        if context_seconds < 0.30:
            raise ValueError("说话人边界上下文至少需要 0.3 秒")
        if scan_hop_seconds <= 0.0:
            raise ValueError("说话人边界扫描步长必须大于 0 秒")
        if primary_candidate_threshold < primary_threshold:
            raise ValueError("ERes2Net 候选阈值不能低于确认阈值")
        if minimum_separation_seconds < 0.0:
            raise ValueError("换人边界最小间隔不能小于 0 秒")
        progress = progress or (lambda _value, _message: None)
        waveform = (audio_path if isinstance(audio_path, torch.Tensor)
                    else load_mono(audio_path, self.SAMPLE_RATE))
        duration = waveform.numel() / self.SAMPLE_RATE
        normalized = self._normalize_spans(spans, duration)
        context = max(1, int(round(context_seconds * self.SAMPLE_RATE)))
        hop = max(1, int(round(scan_hop_seconds * self.SAMPLE_RATE)))

        plans: list[tuple[TimeSpan, int]] = []
        for span in normalized:
            span_start = int(round(span.start * self.SAMPLE_RATE))
            span_end = int(round(span.end * self.SAMPLE_RATE))
            first = span_start + context
            last = span_end - context
            if last < first:
                continue
            positions = list(range(first, last + 1, hop))
            if positions and positions[-1] != last:
                positions.append(last)
            plans.extend((span, position) for position in positions)
        if not plans:
            progress(1.0, "说话人边界检测完成：没有足够长的讲话段")
            return []

        active_plans: list[tuple[int, int, int]] = []
        primary_ranges: list[tuple[int, int]] = []
        for _span, position in plans:
            left_start = position - context
            right_end = position + context
            if min(
                self._rms_db(waveform[left_start:position]),
                self._rms_db(waveform[position:right_end]),
            ) <= silence_db:
                continue
            active_plans.append((position, left_start, right_end))
            quarter = max(1, context // 2)
            primary_ranges.extend(
                [
                    (left_start, position),
                    (position, right_end),
                    (left_start, position - quarter),
                    (position - quarter, position),
                    (position, position + quarter),
                    (position + quarter, right_end),
                ]
            )
        unique_primary_ranges = list(dict.fromkeys(primary_ranges))
        progress(0.0, f"说话人边界：ERes2Net 批量提取 0/{len(unique_primary_ranges)}")
        primary_embeddings = self.primary._embeddings_from_waveforms(
            [waveform[start:end] for start, end in unique_primary_ranges],
            progress=lambda completed, total: progress(
                0.55 * completed / max(1, total),
                f"说话人边界：ERes2Net 批量提取 {completed}/{total}",
            ),
        )
        primary_cache = {
            key: embedding for key, embedding in zip(unique_primary_ranges, primary_embeddings)
        }
        primary_records: list[tuple[int, float, float, float]] = []
        for position, left_start, right_end in active_plans:
            quarter = max(1, context // 2)
            cross = float(primary_cache[(left_start, position)] @ primary_cache[(position, right_end)])
            if cross > primary_candidate_threshold:
                continue
            left_internal = float(
                primary_cache[(left_start, position - quarter)]
                @ primary_cache[(position - quarter, position)]
            )
            right_internal = float(
                primary_cache[(position, position + quarter)]
                @ primary_cache[(position + quarter, right_end)]
            )
            local_baseline = min(left_internal, right_internal)
            primary_records.append((position, cross, local_baseline, local_baseline - cross))

        if not primary_records:
            progress(1.0, "说话人边界检测完成：未发现换人")
            return []

        secondary = self._ensure_secondary()
        total = len(primary_records)
        secondary_ranges: list[tuple[int, int]] = []
        for position, _primary_score, _primary_baseline, _primary_drop in primary_records:
            left_start = position - context
            right_end = position + context
            quarter = max(1, context // 2)
            secondary_ranges.extend(
                [
                    (left_start, position),
                    (position, right_end),
                    (left_start, position - quarter),
                    (position - quarter, position),
                    (position, position + quarter),
                    (position + quarter, right_end),
                ]
            )
        unique_secondary_ranges = list(dict.fromkeys(secondary_ranges))
        progress(0.55, f"说话人边界：CAM++ 批量核验 0/{len(unique_secondary_ranges)}")
        secondary_embeddings = secondary._embeddings_from_waveforms(
            [waveform[start:end] for start, end in unique_secondary_ranges],
            progress=lambda completed, count: progress(
                0.55 + 0.45 * completed / max(1, count),
                f"说话人边界：CAM++ 批量核验 {completed}/{count}",
            ),
        )
        secondary_cache = {
            key: embedding for key, embedding in zip(unique_secondary_ranges, secondary_embeddings)
        }
        confirmed: list[SpeakerBoundary] = []
        for position, primary_score, primary_baseline, primary_drop in primary_records:
            left_start = position - context
            right_end = position + context
            secondary_score = float(
                secondary_cache[(left_start, position)]
                @ secondary_cache[(position, right_end)]
            )
            quarter = max(1, context // 2)
            secondary_left = float(
                secondary_cache[(left_start, position - quarter)]
                @ secondary_cache[(position - quarter, position)]
            )
            secondary_right = float(
                secondary_cache[(position, position + quarter)]
                @ secondary_cache[(position + quarter, right_end)]
            )
            secondary_baseline = min(secondary_left, secondary_right)
            secondary_drop = secondary_baseline - secondary_score
            if self._is_confirmed_change(
                primary_score,
                secondary_score,
                primary_drop,
                secondary_drop,
                primary_threshold,
                secondary_threshold,
                minimum_similarity_drop,
            ):
                confirmed.append(
                    SpeakerBoundary(
                        time=position / self.SAMPLE_RATE,
                        primary_similarity=round(primary_score, 5),
                        secondary_similarity=round(secondary_score, 5),
                        confidence=self._confidence(primary_score, secondary_score),
                        primary_drop=round(primary_baseline - primary_score, 5),
                        secondary_drop=round(secondary_baseline - secondary_score, 5),
                    )
                )
        output = self._collapse_candidates(confirmed, minimum_separation_seconds)
        progress(1.0, f"说话人边界检测完成：确认 {len(output)} 个换人点")
        return output

    @staticmethod
    def _cluster_multiscale_boundaries(
        detections: Sequence[tuple[float, SpeakerBoundary]],
        *,
        cluster_seconds: float,
        minimum_context_votes: int,
    ) -> list[SpeakerBoundary]:
        if not detections:
            return []
        ordered = sorted(detections, key=lambda item: item[1].time)
        groups: list[list[tuple[float, SpeakerBoundary]]] = [[ordered[0]]]
        for context, boundary in ordered[1:]:
            if boundary.time - groups[-1][-1][1].time <= cluster_seconds:
                groups[-1].append((context, boundary))
            else:
                groups.append([(context, boundary)])

        output: list[SpeakerBoundary] = []
        for group in groups:
            contexts = sorted({round(float(context), 3) for context, _ in group})
            if len(contexts) < minimum_context_votes:
                continue
            representative = min(
                (boundary for _context, boundary in group),
                key=lambda item: (
                    item.primary_similarity
                    + (item.secondary_similarity or 1.0),
                    -item.confidence,
                ),
            )
            output.append(
                SpeakerBoundary(
                    time=representative.time,
                    primary_similarity=representative.primary_similarity,
                    secondary_similarity=representative.secondary_similarity,
                    confidence=max(item.confidence for _context, item in group),
                    primary_drop=representative.primary_drop,
                    secondary_drop=representative.secondary_drop,
                    scale_votes=len(contexts),
                    scale_contexts=tuple(contexts),
                )
            )
        return output

    def detect_multiscale_speaker_boundaries(
        self,
        audio_path: Path,
        spans: Sequence[TimeSpan],
        *,
        contexts: Sequence[float] = (0.70, 0.90, 1.10),
        cluster_seconds: float = 0.40,
        minimum_context_votes: int = 2,
        scan_hop_seconds: float = 0.10,
        primary_threshold: float = 0.68,
        secondary_threshold: float = 0.52,
        primary_candidate_threshold: float = 0.78,
        minimum_similarity_drop: float = 0.06,
        minimum_separation_seconds: float = 0.20,
        progress: Callable[[float, str], None] | None = None,
    ) -> list[SpeakerBoundary]:
        """Keep only speaker changes reproduced at multiple context sizes."""

        if not contexts:
            return []
        if cluster_seconds < 0.0:
            raise ValueError("multiscale boundary cluster must be non-negative")
        if minimum_context_votes < 1:
            raise ValueError("multiscale boundaries need at least one context vote")
        progress = progress or (lambda _value, _message: None)
        unique_contexts = tuple(sorted({float(value) for value in contexts}))
        detections: list[tuple[float, SpeakerBoundary]] = []
        screening_context = unique_contexts[len(unique_contexts) // 2]
        screen_boundaries = self.detect_speaker_boundaries(
            audio_path,
            spans,
            context_seconds=screening_context,
            scan_hop_seconds=scan_hop_seconds,
            primary_threshold=primary_threshold,
            secondary_threshold=secondary_threshold,
            primary_candidate_threshold=primary_candidate_threshold,
            minimum_similarity_drop=minimum_similarity_drop,
            minimum_separation_seconds=minimum_separation_seconds,
            progress=lambda value, message: progress(
                0.45 * value,
                f"multiscale boundary {screening_context:.2f}s: {message}",
            ),
        )
        detections.extend(
            (screening_context, boundary) for boundary in screen_boundaries
        )
        if not screen_boundaries:
            progress(1.0, "multiscale boundary audit: no candidate")
            return []
        suspicious_spans = [
            span
            for span in spans
            if any(
                span.start < boundary.time < span.end
                for boundary in screen_boundaries
            )
        ]
        remaining_contexts = [
            context for context in unique_contexts if context != screening_context
        ]
        for index, context in enumerate(remaining_contexts, start=1):
            boundaries = self.detect_speaker_boundaries(
                audio_path,
                suspicious_spans,
                context_seconds=context,
                scan_hop_seconds=scan_hop_seconds,
                primary_threshold=primary_threshold,
                secondary_threshold=secondary_threshold,
                primary_candidate_threshold=primary_candidate_threshold,
                minimum_similarity_drop=minimum_similarity_drop,
                minimum_separation_seconds=minimum_separation_seconds,
                progress=lambda value, message, context=context, index=index: progress(
                    0.45
                    + 0.55 * ((index - 1) + value)
                    / max(1, len(remaining_contexts)),
                    f"multiscale boundary {context:.2f}s: {message}",
                ),
            )
            detections.extend((context, boundary) for boundary in boundaries)
        output = self._cluster_multiscale_boundaries(
            detections,
            cluster_seconds=cluster_seconds,
            minimum_context_votes=minimum_context_votes,
        )
        progress(1.0, f"multiscale boundary audit: {len(output)} stable")
        return output

    def analyze(
        self,
        audio_path: Path,
        spans: Sequence[TimeSpan],
        *,
        minimum_turn_seconds: float = 0.30,
        progress: Callable[[float, str], None] | None = None,
        **boundary_kwargs: float,
    ) -> SpeakerSplitResult:
        """Return split spans and boundary diagnostics in one result."""

        if minimum_turn_seconds < 0.0:
            raise ValueError("最短说话回合不能小于 0 秒")
        waveform = load_mono(audio_path, self.SAMPLE_RATE)
        duration = waveform.numel() / self.SAMPLE_RATE
        normalized = self._normalize_spans(spans, duration)
        boundaries = self.detect_speaker_boundaries(
            audio_path,
            normalized,
            progress=progress,
            **boundary_kwargs,
        )
        turns: list[TimeSpan] = []
        for span in normalized:
            cuts = [
                boundary.time
                for boundary in boundaries
                if (span.start + minimum_turn_seconds - 1e-6 <= boundary.time
                    <= span.end - minimum_turn_seconds + 1e-6)
            ]
            cursor = span.start
            span_turns: list[TimeSpan] = []
            for cut in cuts:
                if cut - cursor + 1e-6 >= minimum_turn_seconds:
                    span_turns.append(TimeSpan(cursor, cut))
                cursor = cut
            if span.end - cursor + 1e-6 >= minimum_turn_seconds:
                span_turns.append(TimeSpan(cursor, span.end))
            elif span_turns:
                previous = span_turns[-1]
                span_turns[-1] = TimeSpan(previous.start, span.end)
            elif span.duration + 1e-6 >= minimum_turn_seconds:
                span_turns.append(span)
            turns.extend(span_turns)
        return SpeakerSplitResult(tuple(turns), tuple(boundaries))

    def split_speaker_spans(
        self,
        audio_path: Path,
        spans: Sequence[TimeSpan],
        *,
        minimum_turn_seconds: float = 0.30,
        progress: Callable[[float, str], None] | None = None,
        **boundary_kwargs: float,
    ) -> list[TimeSpan]:
        """Return VAD spans split into continuous local-speaker turns."""

        return list(
            self.analyze(
                audio_path,
                spans,
                minimum_turn_seconds=minimum_turn_seconds,
                progress=progress,
                **boundary_kwargs,
            ).spans
        )

    # Short alias for callers that already make the speaker context explicit.
    split_spans = split_speaker_spans
