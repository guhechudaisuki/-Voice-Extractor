from __future__ import annotations

import csv
import gc
import json
import logging
import math
import struct
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from .audio import load_mono
from .config import OVERLAP_MODEL, PANNS_LABELS, PANNS_MODEL
from .subtitles import SubtitleGuide
from .types import TimeSpan
from .model_pool import (ModelPool, adaptive_batch_size, batch_size_for_length, cuda_with_fp32_retry,
                         is_cuda_runtime_error, is_memory_error, is_ort_fallback_error, reduced_batch_budget,
                         run_single_onnx_cpu)

LOGGER = logging.getLogger(__name__)


def _merge_spans(spans: list[TimeSpan], gap: float = 0.08) -> list[TimeSpan]:
    if not spans:
        return []
    ordered = sorted(spans, key=lambda item: (item.start, item.end))
    output = [ordered[0]]
    for span in ordered[1:]:
        previous = output[-1]
        if span.start <= previous.end + gap:
            output[-1] = TimeSpan(previous.start, max(previous.end, span.end))
        else:
            output.append(span)
    return output


def _subtract_spans(
    source: list[TimeSpan],
    removed: list[TimeSpan],
    minimum_seconds: float = 0.30,
) -> list[TimeSpan]:
    removed = _merge_spans(removed)
    output: list[TimeSpan] = []
    for span in source:
        cursors = [span.start]
        ends: list[float] = []
        for cut in removed:
            if cut.end <= span.start or cut.start >= span.end:
                continue
            ends.append(max(span.start, cut.start))
            cursors.append(min(span.end, cut.end))
        ends.append(span.end)
        for start, end in zip(cursors, ends):
            if end - start >= minimum_seconds:
                output.append(TimeSpan(start, end))
    return output


def protect_pre_uvr_dialogue(spans: list[TimeSpan], guide: SubtitleGuide) -> list[TimeSpan]:
    lyrics_spans = [TimeSpan(c.start, c.end) for c in guide.cues if c.kind == "lyrics"]
    speech_guard = [
        TimeSpan(max(0.0, c.start - 0.15), c.end + 0.15)
        for c in guide.cues
        if c.kind == "speech" and not any(c.start < s.end and s.start < c.end for s in lyrics_spans)
    ]
    short = _subtract_spans([s for s in spans if s.duration < 20.0], speech_guard, minimum_seconds=0.40)
    long = [s for s in spans if s.duration >= 20.0]
    return sorted(short + long, key=lambda s: s.start)


@dataclass
class OverlapDecision:
    rejected: bool
    score: float
    peak: float
    active_fraction: float


class OverlapDetector:
    SAMPLE_RATE = 16000
    WINDOW_SAMPLES = 160000

    def __init__(self, device: str = 'cuda', batch_size: int | None = None) -> None:
        self._force_cpu_fallback = False
        self._oom_batch_cap: int | None = None
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, min(4, (torch.get_num_threads() or 1)))
        options.log_severity_level = 3
        self.options = options
        self._cuda_provider_options = {
            'arena_extend_strategy': 'kSameAsRequested',
            'cudnn_conv_algo_search': 'HEURISTIC',
        }
        providers: list = ['CPUExecutionProvider']
        cuda_requested = str(device).startswith('cuda')
        if cuda_requested and 'CUDAExecutionProvider' in ort.get_available_providers():
            providers.insert(0, ('CUDAExecutionProvider', self._cuda_provider_options))
        try:
            self.session = ort.InferenceSession(str(OVERLAP_MODEL), sess_options=options, providers=providers)
        except Exception as error:
            if len(providers) == 1 or not is_ort_fallback_error(error):
                raise
            self._cpu_session()
            self._force_cpu_fallback = True
            LOGGER.warning('OverlapDetector CUDA 会话初始化异常，永久切换至 CPU：%s', error)
        self.device = 'cuda' if self._primary_provider() == 'CUDAExecutionProvider' else 'cpu'
        if cuda_requested and self.device != 'cuda' and not self._force_cpu_fallback:
            self._force_cpu_fallback = True
            LOGGER.warning('OverlapDetector 初始化时 ORT 未启用 CUDA，永久切换至 CPU')
        if batch_size is None:
            self.batch_size = adaptive_batch_size(self.device, 16, tier_8gb=32, tier_16gb=48, tier_24gb=64)
        else:
            self.batch_size = max(1, int(batch_size))
        # Some distributed pyannote graphs have a fixed batch dimension.
        shape = self.session.get_inputs()[0].shape
        if isinstance(shape[0], int):
            self.batch_size = 1

    def _primary_provider(self) -> str:
        provider = self.session.get_providers()[0]
        return provider[0] if isinstance(provider, tuple) else provider

    def _cpu_session(self):
        self.session = ort.InferenceSession(str(OVERLAP_MODEL), sess_options=self.options,
                                           providers=['CPUExecutionProvider'])
        self.device = 'cpu'

    def cpu_fallback(self) -> None:
        self._cpu_session()

    def _infer_windows(self, waveform, plans):
        offset = 0
        while offset < len(plans):
            limit = self.batch_size if self._oom_batch_cap is None else min(self.batch_size, self._oom_batch_cap)
            batch = plans[offset:offset + limit]
            waves, ratios = [], []
            for start, end in batch:
                part = waveform[round(start * self.SAMPLE_RATE):round(end * self.SAMPLE_RATE)]
                ratios.append(min(1., len(part) / self.WINDOW_SAMPLES))
                waves.append(np.pad(part[:self.WINDOW_SAMPLES],
                                    (0, max(0, self.WINDOW_SAMPLES - len(part)))))
            inputs = {'x': np.stack(waves)[:, None].astype(np.float32)}
            try:
                values = self.session.run(None, inputs)[0]
            except Exception as error:
                if self.device != 'cuda':
                    raise
                if is_memory_error(error):
                    if len(batch) > 1:
                        new_step = ModelPool._halve_cuda_batch(len(batch), 'OverlapDetector')
                        self._oom_batch_cap = (new_step if self._oom_batch_cap is None
                                               else min(self._oom_batch_cap, new_step))
                        continue
                    values = None
                elif is_ort_fallback_error(error):
                    LOGGER.warning('OverlapDetector CUDA/cuDNN 推理异常，永久切换至 CPU：%s', error)
                    self._cpu_session()
                    self._force_cpu_fallback = True
                    values = self.session.run(None, inputs)[0]
                else:
                    raise
            temporary_cpu = values is None
            if temporary_cpu:
                values = run_single_onnx_cpu(self, lambda: self.session.run(None, inputs)[0])
            if self.device == 'cuda' and self._primary_provider() != 'CUDAExecutionProvider':
                self.device = 'cpu'
                self._force_cpu_fallback = True
                LOGGER.warning('OverlapDetector 推理时 ORT 已自动回退，永久切换至 CPU')
            if not np.isfinite(values).all():
                if self.device == 'cuda' and not temporary_cpu:
                    LOGGER.warning('OverlapDetector CUDA 输出含 NaN/Inf，永久切换至 CPU')
                    self._cpu_session()
                    self._force_cpu_fallback = True
                    values = self.session.run(None, inputs)[0]
                if not np.isfinite(values).all():
                    raise ValueError('OverlapDetector CPU 推理输出含 NaN/Inf，无法判断重叠语音')
            for plan, output, ratio in zip(batch, values, ratios):
                probabilities = self._softmax(output)
                yield plan, probabilities[:max(1, round(len(probabilities) * ratio))]
            offset += len(batch)

    @staticmethod
    def _softmax(value: np.ndarray) -> np.ndarray:
        value = value - value.max(axis=-1, keepdims=True)
        exp = np.exp(value)
        return exp / exp.sum(axis=-1, keepdims=True)

    def analyze(self, path: Path, threshold: float = 0.35) -> OverlapDecision:
        return self.analyze_waveform(load_mono(path, self.SAMPLE_RATE), threshold)

    def analyze_waveform(self, waveform: torch.Tensor, threshold: float = 0.35) -> OverlapDecision:
        waveform = waveform.detach().float().cpu().numpy()
        duration_samples = len(waveform)
        hop = self.WINDOW_SAMPLES // 2
        scores: list[np.ndarray] = []
        plans = []
        for start in range(0, max(1, duration_samples), hop):
            plans.append((start / self.SAMPLE_RATE,
                          min(duration_samples, start + self.WINDOW_SAMPLES) / self.SAMPLE_RATE))
            if start + self.WINDOW_SAMPLES >= duration_samples:
                break
        for _, probabilities in self._infer_windows(waveform, plans):
            speech_probability = 1.0 - probabilities[:, 0]
            overlap_probability = probabilities[:, 4:7].sum(axis=1)
            active = speech_probability >= 0.20
            if active.any():
                scores.append(overlap_probability[active])

        if not scores:
            return OverlapDecision(False, 0.0, 0.0, 0.0)
        values = np.concatenate(scores)
        score = float(np.quantile(values, 0.95))
        peak = float(values.max())
        active_fraction = float((values >= threshold).mean())
        rejected = (score >= threshold and active_fraction >= 0.02) or peak >= max(0.68, threshold + 0.25)
        return OverlapDecision(rejected, round(score, 5), round(peak, 5), round(active_fraction, 5))

    def clean_spans(
        self,
        path: Path,
        spans: list[TimeSpan],
        threshold: float = 0.35,
        progress: Callable[[float, str], None] | None = None,
        minimum_overlap_seconds: float = 0.10,
        padding: float = 0.06,
        waveform: torch.Tensor | np.ndarray | None = None,
    ) -> tuple[list[TimeSpan], list[TimeSpan]]:
        """Remove only frame ranges with simultaneous speakers."""

        progress = progress or (lambda _value, _message: None)
        if not spans:
            return [], []
        if waveform is None:
            waveform = load_mono(path, self.SAMPLE_RATE).numpy()
        elif isinstance(waveform, torch.Tensor):
            waveform = waveform.detach().float().cpu().numpy()
        else:
            waveform = np.asarray(waveform, dtype=np.float32)
        plans: list[tuple[float, float]] = []
        hop_seconds = 8.0
        for span in sorted(spans, key=lambda s: (s.start, s.end)):
            if span.end <= span.start:
                continue
            if span.end - span.start <= 10.0:
                # Pack nearby short VAD islands into shared 10s scan windows so we don't zero-pad 90% of each island.
                if plans and span.start >= plans[-1][0] and (max(plans[-1][1], span.end) - plans[-1][0]) <= 10.0:
                    plans[-1] = (plans[-1][0], max(plans[-1][1], span.end))
                else:
                    plans.append((span.start, span.end))
                continue
            cursor = span.start
            while cursor < span.end:
                if cursor + 10.0 >= span.end:
                    start_w = max(span.start, span.end - 10.0)
                    if not plans or plans[-1] != (start_w, span.end):
                        plans.append((start_w, span.end))
                    break
                plans.append((cursor, cursor + 10.0))
                cursor += hop_seconds

        dirty: list[TimeSpan] = []
        frame_shift = 270 / self.SAMPLE_RATE
        frame_offset = 991 / (2 * self.SAMPLE_RATE)
        progress(0.0, f"多人重叠扫描 0/{len(plans)}")
        for plan_index, ((start, end), probabilities) in enumerate(self._infer_windows(waveform, plans), 1):
            values = probabilities[:, 4:7].sum(axis=1)
            active = values >= threshold
            run_start: int | None = None
            for frame_index in range(len(active) + 1):
                is_active = frame_index < len(active) and bool(active[frame_index])
                if is_active and run_start is None:
                    run_start = frame_index
                elif not is_active and run_start is not None:
                    overlap_start = start + frame_offset + run_start * frame_shift
                    overlap_end = start + frame_offset + frame_index * frame_shift
                    if overlap_end - overlap_start >= minimum_overlap_seconds:
                        dirty.append(
                            TimeSpan(
                                max(start, overlap_start - padding),
                                min(end, overlap_end + padding),
                            )
                        )
                    run_start = None
            progress(plan_index / len(plans), f"多人重叠扫描 {plan_index}/{len(plans)}")
        dirty = _merge_spans(dirty, gap=0.12)
        return _subtract_spans(spans, dirty), dirty


_CED_SAMPLE_RATE = 16000


def _read_safetensors(path: Path) -> dict[str, torch.Tensor]:
    """Read dense little-endian tensors when the optional safetensors package is absent."""
    dtypes = {"F32": "<f4", "F16": "<f2", "BF16": "<i2", "I64": "<i8", "I32": "<i4"}
    with path.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError(f"权重文件头不完整：{path}")
        header_size = struct.unpack("<Q", prefix)[0]
        if not 0 < header_size <= min(path.stat().st_size - 8, 100_000_000):
            raise ValueError(f"权重文件头长度无效：{path}")
        header = json.loads(stream.read(header_size))
        data = bytearray(stream.read())

    state = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        kind = info["dtype"]
        if kind not in dtypes:
            raise ValueError(f"不支持的权重类型 {kind}：{name}")
        dtype = np.dtype(dtypes[kind])
        start, end = info["data_offsets"]
        shape = tuple(info["shape"])
        count = math.prod(shape)
        if (not 0 <= start <= end <= len(data) or any(dim < 0 for dim in shape)
                or end - start != count * dtype.itemsize):
            raise ValueError(f"权重数据范围与形状不符：{name}")
        array = np.frombuffer(data, dtype=dtype, count=count, offset=start).reshape(shape)
        tensor = torch.from_numpy(array)
        state[name] = tensor.view(torch.bfloat16) if kind == "BF16" else tensor
    return state


def _load_safetensors_state_dict(path: Path) -> dict[str, torch.Tensor]:
    if path.suffix.lower() != ".safetensors":
        raise ValueError(f"歌声检测模型已升级为 CED-Mini，请将权重更新为 ced_mini.safetensors：{path}")
    try:
        from safetensors.torch import load_file
    except ImportError:
        state = _read_safetensors(path)
    else:
        state = load_file(str(path), device="cpu")
    # BatchNorm's num_batches_tracked is an integer buffer.
    return {name: value.float() if value.is_floating_point() else value for name, value in state.items()}


# Inference adaptation of mispeech/ced-mini (Apache-2.0).
# Copyright 2023 Xiaomi Corporation and The HuggingFace Inc. team.
# https://www.apache.org/licenses/LICENSE-2.0
class _CedAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Linear(256, 3 * 256, bias=True)
        self.proj = nn.Linear(256, 256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, 4, dim // 4)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(batch, tokens, dim))


class _CedBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(256, eps=1e-6)
        self.attn = _CedAttention()
        self.norm2 = nn.LayerNorm(256, eps=1e-6)
        self.mlp = nn.Sequential(OrderedDict(
            fc1=nn.Linear(256, 1024),
            act=nn.GELU(),
            fc2=nn.Linear(1024, 256),
        ))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class _CedEncoder(nn.Module):
    TARGET_LENGTH = 1012

    def __init__(self) -> None:
        super().__init__()
        self.init_bn = nn.BatchNorm2d(64, momentum=0.01)
        self.patch_embed = nn.Sequential(OrderedDict(proj=nn.Conv2d(1, 256, kernel_size=16, stride=16)))
        self.time_pos_embed = nn.Parameter(torch.zeros(1, 256, 1, self.TARGET_LENGTH // 16))
        self.freq_pos_embed = nn.Parameter(torch.zeros(1, 256, 4, 1))
        self.blocks = nn.Sequential(*(_CedBlock() for _ in range(12)))
        self.norm = nn.LayerNorm(256, eps=1e-6)

    def _features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = x + self.time_pos_embed[..., :x.shape[-1]] + self.freq_pos_embed
        return self.norm(self.blocks(x.flatten(2).transpose(1, 2)))

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = self.init_bn(mel.unsqueeze(2)).transpose(1, 2)
        if x.shape[-1] <= self.TARGET_LENGTH:
            return self._features(x)

        # Pad only a partial final block, after BatchNorm. Keep the batch axis
        # intact and reduce each equal-sized block before processing the next.
        pooled = []
        for block in x.split(self.TARGET_LENGTH, dim=-1):
            if block.shape[-1] < self.TARGET_LENGTH:
                block = F.pad(block, (0, self.TARGET_LENGTH - block.shape[-1]))
            pooled.append(self._features(block).mean(1))
        return torch.stack(pooled, dim=1)


class CedMini(nn.Module):
    """16 kHz waveform to 527 AudioSet probabilities, using the official CED-Mini keys."""

    def __init__(self) -> None:
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=_CED_SAMPLE_RATE, n_fft=512, win_length=512, hop_length=160,
            f_min=0, f_max=8000, n_mels=64, center=True,
        )
        self.to_db = torchaudio.transforms.AmplitudeToDB(top_db=120)
        # Reconstructible STFT and mel buffers follow .to() but are absent from the checkpoint.
        for layer in self.mel.modules():
            for name, buffer in layer.named_buffers(recurse=False):
                layer.register_buffer(name, buffer, persistent=False)
        self.encoder = _CedEncoder()
        self.outputlayer = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 527))

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        with torch.autocast('cuda', enabled=False):
            waveform = waveform.float()
            if waveform.shape[-1] < _CED_SAMPLE_RATE:
                waveform = F.pad(waveform, (0, _CED_SAMPLE_RATE - waveform.shape[-1]))
            # An explicit channel axis makes the dB floor independent for each clip.
            mel = self.to_db(self.mel(waveform).unsqueeze(1)).squeeze(1)
        x = self.encoder(mel)
        return torch.sigmoid(self.outputlayer(x.mean(1)))


@dataclass
class SingingDecision:
    rejected: bool
    singing_score: float
    speech_score: float
    top_labels: list[tuple[str, float]]
    music_score: float = 0.0
    instrument_score: float = 0.0


class AcousticScores(NamedTuple):
    singing: float
    speech: float
    music: float
    instrument: float
    expression: float


class DualViewDecision(NamedTuple):
    rejected: bool
    reason: str
    ctx: AcousticScores
    clip: AcousticScores
    stem: AcousticScores


_EMPTY_SCORES = AcousticScores(0.0, 0.0, 0.0, 0.0, 0.0)


def _dual_view_reason(
    span: TimeSpan,
    ctx: AcousticScores,
    clip: AcousticScores,
    stem: AcousticScores,
    threshold: float,
    has_raw: bool,
) -> str:
    acapella_th = max(threshold, 0.28)
    acapella = (
        stem.singing >= acapella_th
        and stem.singing >= stem.speech * 1.20
        and stem.speech < 0.30
    )
    if acapella:
        return "检测到有人唱歌"
    if not has_raw:
        if stem.speech < 0.10 and max(stem.music, stem.instrument) >= 0.35:
            return "检测到纯音乐或器乐残留"
        if stem.speech < 0.02 and stem.expression < 0.04:
            return "干声无有效人声"
        return ""

    base = (
        ctx.speech < 0.18
        and ctx.expression < 0.30
        and clip.speech < 0.25
        and clip.expression < 0.30
        and (
            ctx.music >= 0.50
            or ctx.singing >= 0.05
            or ctx.instrument >= 0.35
            or stem.speech < 0.15
        )
    )
    short_ok = (
        span.duration >= 1.2
        or (
            clip.speech < 0.12
            and clip.expression < 0.15
            and (clip.singing >= 0.05 or clip.music >= 0.50 or clip.instrument >= 0.35)
        )
    )
    music_or_singing = (
        base and short_ok
        and (ctx.music >= 0.30 or ctx.instrument >= 0.35 or stem.singing >= acapella_th)
    )
    if music_or_singing:
        if ctx.singing >= 0.05 or clip.singing >= 0.05 or stem.singing >= 0.10:
            return "检测到有人唱歌"
        return "检测到纯音乐或器乐残留"
    pure_non_voice = (
        stem.speech < 0.02
        and stem.expression < 0.04
        and clip.speech < 0.04
        and clip.expression < 0.04
        and ctx.speech < 0.05
    )
    return "干声无有效人声" if pure_non_voice else ""


def _scan_windows(span: TimeSpan, window: float, hop: float) -> list[TimeSpan]:
    """Anchor the last window at the end, without a duplicate from float drift."""
    first = round(span.start * _CED_SAMPLE_RATE)
    last = round(span.end * _CED_SAMPLE_RATE) - round(window * _CED_SAMPLE_RATE)
    plans = [
        TimeSpan(i / _CED_SAMPLE_RATE, i / _CED_SAMPLE_RATE + window)
        for i in range(first, last, round(hop * _CED_SAMPLE_RATE))
    ]
    plans.append(TimeSpan(max(span.start, span.end - window), span.end))
    return plans


def _stem_cell_windows(span: TimeSpan) -> list[tuple[TimeSpan, TimeSpan]]:
    """Pair each decision cell with a full two-second window inside the stem span."""
    hop = 0.25
    cells = []
    cell_start = span.start
    while cell_start < span.end:
        cell_end = min(span.end, span.start + (len(cells) + 1) * hop)
        center = (cell_start + cell_end) / 2
        win_start = max(span.start, min(center - 1.0, span.end - 2.0))
        window = TimeSpan(win_start, min(span.end, win_start + 2.0))
        cells.append((TimeSpan(cell_start, cell_end), window))
        cell_start = cell_end
    return cells


def _is_dirty_stem_edge(stem: AcousticScores, clip: AcousticScores | None, threshold: float) -> bool:
    acapella_th = max(threshold, 0.28)
    if (
        stem.singing >= acapella_th
        and stem.singing >= stem.speech * 1.20
        and stem.speech < 0.30
    ):
        return True
    silent_stem = stem.speech < 0.02 and stem.expression < 0.04
    if clip is None:
        return silent_stem or (stem.speech < 0.10 and max(stem.music, stem.instrument) >= 0.35)
    return (
        clip.speech < 0.20
        and clip.expression < 0.28
        and stem.speech < 0.35
        and (
            clip.music >= 0.45
            or clip.singing >= 0.05
            or clip.instrument >= 0.35
            or stem.speech < 0.15
        )
    ) or (silent_stem and clip.speech < 0.04 and clip.expression < 0.04)


def _clip_to_stem_spans(regions: list[TimeSpan], spans: list[TimeSpan]) -> list[TimeSpan]:
    """Do not mask unscanned gaps between separate stem clips."""
    clipped = []
    first = 0
    for span in _merge_spans(spans, gap=0.0):
        while first < len(regions) and regions[first].end <= span.start:
            first += 1
        for index in range(first, len(regions)):
            region = regions[index]
            if region.start >= span.end:
                break
            clipped.append(TimeSpan(max(span.start, region.start), min(span.end, region.end)))
    return clipped


class SingingDetector:
    SAMPLE_RATE = _CED_SAMPLE_RATE
    SINGING_LABELS = {
        "Singing",
        "Choir",
        "Male singing",
        "Female singing",
        "Child singing",
        "Synthetic singing",
        "Vocal music",
        "A capella",
    }
    SPEECH_LABELS = {
        "Speech",
        "Male speech, man speaking",
        "Female speech, woman speaking",
        "Child speech, kid speaking",
    }
    VOCAL_EXPRESSION_LABELS = {
        "Conversation", "Narration, monologue", "Whispering",
        "Laughter", "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle",
        "Crying, sobbing", "Whimper", "Wail, moan", "Sigh", "Gasp", "Pant",
        "Shout", "Bellow", "Whoop", "Yell", "Battle cry", "Children shouting",
        "Screaming", "Groan", "Grunt",
    }
    MUSIC_LABELS = {
        "Music", "Pop music", "Rock music", "Song", "Theme music", "Soundtrack music",
        "Background music", "Music of Asia", "Electronic music", "Dance music",
        "Electronic dance music", "Jazz", "Classical music", "Opera",
    }
    INSTRUMENT_LABELS = {
        "Musical instrument", "Orchestra", "Brass instrument", "French horn",
        "Trumpet", "Trombone", "Bowed string instrument", "String section",
        "Violin, fiddle", "Cello", "Double bass", "Wind instrument, woodwind instrument",
        "Flute", "Saxophone", "Clarinet", "Keyboard (musical)", "Piano", "Electric piano",
        "Plucked string instrument", "Guitar", "Electric guitar", "Acoustic guitar",
        "Bass guitar", "Harp", "Percussion", "Drum kit", "Drum", "Synthesizer",
    }

    def __init__(self, device: str = "cpu") -> None:
        self.device = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else "cpu")
        self._disable_cudnn = False
        self._force_cpu_fallback = False
        self._oom_budget_samples: int | None = None
        state = _load_safetensors_state_dict(PANNS_MODEL)
        with PANNS_LABELS.open("r", encoding="utf-8-sig") as handle:
            rows = sorted(csv.DictReader(handle), key=lambda row: int(row["index"]))
        if [int(row["index"]) for row in rows] != list(range(527)):
            raise ValueError(f"AudioSet 标签文件 {PANNS_LABELS} 必须包含完整的 0–526 类别索引")
        self.labels = [row["display_name"] for row in rows]
        required = (self.SINGING_LABELS | self.SPEECH_LABELS | self.VOCAL_EXPRESSION_LABELS
                    | self.MUSIC_LABELS | self.INSTRUMENT_LABELS)
        missing = required.difference(self.labels)
        if missing:
            raise ValueError(f"AudioSet 标签文件 {PANNS_LABELS} 缺少标签：{', '.join(sorted(missing))}")
        self.singing_indices = [index for index, label in enumerate(self.labels) if label in self.SINGING_LABELS]
        self.speech_indices = [index for index, label in enumerate(self.labels) if label in self.SPEECH_LABELS]
        self.expression_indices = [i for i, label in enumerate(self.labels) if label in self.VOCAL_EXPRESSION_LABELS]
        self.music_indices = [index for index, label in enumerate(self.labels) if label in self.MUSIC_LABELS]
        self.instrument_indices = [index for index, label in enumerate(self.labels) if label in self.INSTRUMENT_LABELS]
        model = CedMini()
        model.load_state_dict(state, strict=True)
        self.model = model.eval()
        try:
            self.model.to(self.device)
        except RuntimeError as error:
            if self.device.type != 'cuda':
                raise
            if is_cuda_runtime_error(error):
                self._force_cpu_fallback = True
                LOGGER.warning('SingingDetector CUDA 初始化异常，永久切换至 FP32 CPU：%s', error)
            elif is_memory_error(error):
                self._initialized_after_oom = True
            else:
                raise
            self.cpu_fallback()

    def cpu_fallback(self) -> None:
        self.model.cpu().float()
        self.device = torch.device('cpu')
        self._oom_budget_samples = None
        ModelPool._release_cuda_cache()

    @torch.inference_mode()
    def _scores(self, batch):
        def infer(fp32):
            inputs = chunk.to(self.device, dtype=torch.float32)
            if not fp32:
                with torch.autocast('cuda', enabled=True):
                    scores = self.model(inputs).float().cpu()
                if bool(torch.isfinite(scores).all()):
                    return scores
            with torch.autocast('cuda', enabled=False):
                scores = self.model(inputs).float().cpu()
            if not bool(torch.isfinite(scores).all()):
                if self.device.type == 'cpu':
                    raise ValueError('SingingDetector CPU 推理输出含 NaN/Inf，无法判断歌声')
                raise RuntimeError('SingingDetector GPU FP32 推理输出含 NaN/Inf')
            return scores

        chunk = batch
        if self.device.type != 'cuda' or not len(batch):
            return infer(True)
        samples = int(batch.shape[-1])
        offset, parts = 0, []
        while offset < len(batch):
            step = batch_size_for_length(len(batch) - offset, samples, self._oom_budget_samples)
            chunk = batch[offset:offset + step]
            if self.device.type == 'cuda':
                try:
                    scores, self._disable_cudnn = cuda_with_fp32_retry(
                        infer, disable_cudnn=self._disable_cudnn, label='SingingDetector', logger=LOGGER)
                except RuntimeError as error:
                    permanent = not is_memory_error(error)
                    if permanent:
                        LOGGER.warning('SingingDetector 禁用 cuDNN 后仍推理异常，永久切换至 FP32 CPU：%s', error)
                    scores = None
                if scores is None:
                    if not permanent and len(chunk) > 1:
                        step = ModelPool._halve_cuda_batch(len(chunk), 'SingingDetector')
                        self._oom_budget_samples = reduced_batch_budget(self._oom_budget_samples, step, samples)
                        continue
                    self.cpu_fallback()
                    if permanent:
                        self._force_cpu_fallback = True
            if self.device.type == 'cpu':
                scores = infer(True)
            parts.append(scores)
            offset += len(chunk)
        return parts[0] if len(parts) == 1 else torch.cat(parts)

    def close(self) -> None:
        if hasattr(self, "model"):
            del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def analyze(self, path: Path, threshold: float = 0.22) -> SingingDecision:
        return self.analyze_waveform(load_mono(path, self.SAMPLE_RATE), threshold)

    def _metrics(self, scores: torch.Tensor) -> list[AcousticScores]:
        groups = (
            self.singing_indices, self.speech_indices, self.music_indices,
            self.instrument_indices, self.expression_indices,
        )
        peaks = [scores[:, indices].amax(dim=1).tolist() for indices in groups]
        return [AcousticScores(*values) for values in zip(*peaks)]

    def analyze_waveform(self, waveform: torch.Tensor, threshold: float = 0.22) -> SingingDecision:
        mono = self._mono_16k(waveform, self.SAMPLE_RATE)
        scores = self._scores(mono.unsqueeze(0))
        metrics = self._metrics(scores)[0]
        top = torch.topk(scores[0], k=6)
        top_labels = [(self.labels[int(index)], round(float(value), 5)) for value, index in zip(top.values, top.indices)]
        rejected = metrics.singing >= threshold and metrics.singing >= metrics.speech * 0.80
        return SingingDecision(
            rejected, round(metrics.singing, 5), round(metrics.speech, 5), top_labels,
            round(metrics.music, 5), round(metrics.instrument, 5),
        )

    @staticmethod
    def _mono_16k(source: Path | str | torch.Tensor | np.ndarray, sample_rate: int) -> torch.Tensor:
        if isinstance(source, (Path, str)):
            return load_mono(Path(source), _CED_SAMPLE_RATE)
        waveform = torch.as_tensor(source).detach().cpu().float()
        if waveform.ndim == 2:
            waveform = waveform.mean(dim=0)
        if sample_rate != _CED_SAMPLE_RATE:
            waveform = torchaudio.functional.resample(waveform, int(sample_rate), _CED_SAMPLE_RATE)
        return waveform

    def _score_views(
        self,
        views: list[tuple[torch.Tensor, list[TimeSpan]]],
        progress: Callable[[float, str], None] | None = None,
    ) -> list[list[AcousticScores]]:
        """Batch equal sample counts across views, keeping one peak per input span."""
        results = [[_EMPTY_SCORES] * len(spans) for _, spans in views]
        buckets: dict[int, list[tuple[int, int, torch.Tensor]]] = {}
        limit = 10 * self.SAMPLE_RATE
        for view, (waveform, spans) in enumerate(views):
            for index, span in enumerate(spans):
                start = max(0, round(span.start * self.SAMPLE_RATE))
                end = min(waveform.numel(), round(span.end * self.SAMPLE_RATE))
                if start >= end:
                    continue
                # Anchor the final 10 s window at the right fence, including a short tail.
                while True:
                    stop = min(start + limit, end)
                    part = waveform[start:stop]
                    samples = max(self.SAMPLE_RATE, part.numel())
                    buckets.setdefault(samples, []).append((view, index, part))
                    if stop == end:
                        break
                    start = min(stop, end - limit)

        total = sum(len(items) for items in buckets.values())
        completed = 0
        max_batch = adaptive_batch_size(self.device, 16, tier_8gb=48, tier_16gb=96, tier_24gb=128)
        budget_seconds = adaptive_batch_size(self.device, 48, tier_8gb=192, tier_16gb=384, tier_24gb=640)
        for samples, items in sorted(buckets.items(), reverse=True):
            batch_size = batch_size_for_length(max_batch, samples, budget_seconds * self.SAMPLE_RATE)
            offset = 0
            while offset < len(items):
                batch_size = batch_size_for_length(batch_size, samples, self._oom_budget_samples)
                batch = items[offset:offset + batch_size]
                parts = [
                    part if part.numel() == samples else F.pad(part, (0, samples - part.numel()))
                    for _, _, part in batch
                ]
                scores = self._metrics(self._scores(torch.stack(parts)))
                for (view, index, _), score in zip(batch, scores):
                    previous = results[view][index]
                    results[view][index] = AcousticScores(*map(max, previous, score))
                offset += len(batch)
                completed += len(batch)
                if progress:
                    progress(completed / total, f"歌声扫描 {completed}/{total}")
        return results

    def score_spans(
        self,
        waveform: torch.Tensor,
        spans: list[TimeSpan],
        *,
        sample_rate: int = 16000,
        include_expression: bool = False,
    ) -> list[tuple[float, float, float, float]] | list[tuple[float, float, float, float, float]]:
        """Peak singing, speech, music, instrument and optionally expression over 10 s clips."""
        if not spans:
            return []
        mono = self._mono_16k(waveform, sample_rate)
        scores, = self._score_views([(mono, spans)])
        return [tuple(row) for row in scores] if include_expression else [row[:4] for row in scores]

    def score_dual_view(
        self,
        stem_waveform: Path | str | torch.Tensor | np.ndarray,
        spans: list[TimeSpan],
        raw_waveform: Path | str | torch.Tensor | np.ndarray | None = None,
        *,
        sample_rate: int = 16000,
        threshold: float = 0.22,
        progress: Callable[[float, str], None] | None = None,
    ) -> list[DualViewDecision]:
        """Compare each separated clip with the original mix and its four-second context."""
        if not spans:
            return []
        stem = self._mono_16k(stem_waveform, sample_rate)
        if raw_waveform is None:
            stem_scores, = self._score_views([(stem, spans)], progress)
            ctx_scores = clip_scores = [_EMPTY_SCORES] * len(spans)
        else:
            raw = self._mono_16k(raw_waveform, sample_rate)
            duration = raw.numel() / self.SAMPLE_RATE
            contexts = []
            for span in spans:
                center = (span.start + span.end) / 2
                start = max(0.0, min(center - 2.0, duration - 4.0))
                contexts.append(TimeSpan(start, min(duration, start + 4.0)))
            ctx_scores, clip_scores, stem_scores = self._score_views(
                [(raw, contexts), (raw, spans), (stem, spans)], progress,
            )

        decisions = []
        for span, ctx, clip, dry in zip(spans, ctx_scores, clip_scores, stem_scores):
            reason = _dual_view_reason(span, ctx, clip, dry, threshold, raw_waveform is not None)
            decisions.append(DualViewDecision(bool(reason), reason, ctx, clip, dry))
        return decisions

    def _raw_music_spans(
        self,
        waveform: torch.Tensor,
        spans: list[TimeSpan],
        threshold: float,
        window: float,
        hop: float,
        progress: Callable[[float, str], None],
    ) -> list[TimeSpan]:
        duration = waveform.numel() / self.SAMPLE_RATE
        coarse = [
            plan for span in spans
            if max(0.0, span.start) < min(duration, span.end)
            for plan in _scan_windows(TimeSpan(max(0.0, span.start), min(duration, span.end)), window, hop)
        ]
        coarse_scores, = self._score_views(
            [(waveform, coarse)], lambda value, message: progress(0.65 * value, message),
        )
        music = [
            plan for plan, w in zip(coarse, coarse_scores)
            if (w.music >= 0.60 or w.singing >= min(threshold, 0.10) or w.instrument >= 0.55)
            and w.speech < 0.18 and w.expression < 0.25
        ]
        regions = [s for s in _merge_spans(music, gap=2.0) if s.duration >= 8.0]
        if not regions:
            return []

        fine = []
        for region in regions:
            expanded = TimeSpan(max(0.0, region.start - 1.5), min(duration, region.end + 1.5))
            fine.extend(_scan_windows(expanded, 1.0, 0.25))
        fine_scores, = self._score_views(
            [(waveform, fine)], lambda value, message: progress(0.65 + 0.35 * value, message),
        )
        guards = [
            TimeSpan(max(0.0, plan.start - 0.85), min(duration, plan.end + 0.85))
            for plan, w in zip(fine, fine_scores)
            if w.speech >= 0.20 or w.expression >= 0.28
        ]
        # Leave both transition edges to the post-UVR check, even at episode boundaries.
        interior = [
            TimeSpan(s.start + 1.0, s.end - 1.0)
            for s in _subtract_spans(regions, guards, minimum_seconds=4.0)
        ]
        return [s for s in interior if s.duration >= 4.0]

    def _refine_stem_spans(
        self,
        stem: torch.Tensor,
        raw: torch.Tensor | None,
        mixed: list[tuple[TimeSpan, list[TimeSpan]]],
        threshold: float,
        progress: Callable[[float, str], None],
    ) -> list[TimeSpan]:
        """Use coarse cuts only to confirm nearby runs of dirty center cells."""
        groups = [(_stem_cell_windows(span), coarse_dirty) for span, coarse_dirty in mixed]
        fine = list(dict.fromkeys(window for cells, _ in groups for _, window in cells))
        if raw is None:
            stem_scores, = self._score_views([(stem, fine)], progress)
            clip_scores = [None] * len(fine)
        else:
            clip_scores, stem_scores = self._score_views([(raw, fine), (stem, fine)], progress)
        dirty_windows = {
            w for w, dry, clip in zip(fine, stem_scores, clip_scores)
            if _is_dirty_stem_edge(dry, clip, threshold)
        }
        refined = []
        for cells, coarse_dirty in groups:
            dirty_cells = [cell for cell, window in cells if window in dirty_windows]
            # Advance through sorted coarse cuts without restarting for each fine run.
            index = 0
            for region in _merge_spans(dirty_cells, gap=0.26):
                if region.duration < 0.75:
                    continue
                while index < len(coarse_dirty) and coarse_dirty[index].end + 0.50 < region.start:
                    index += 1
                if index == len(coarse_dirty):
                    break
                if coarse_dirty[index].start <= region.end + 0.50:
                    refined.append(region)
        return refined

    def clean_spans(
        self,
        path: Path,
        spans: list[TimeSpan],
        threshold: float = 0.22,
        progress: Callable[[float, str], None] | None = None,
        window_seconds: float = 4.0,
        hop_seconds: float = 1.5,
        waveform: torch.Tensor | np.ndarray | None = None,
        sample_rate: int = 16000,
        *,
        source_mode: str = "auto",
        detect_instrumental: bool = False,
        raw_waveform: torch.Tensor | np.ndarray | None = None,
    ) -> tuple[list[TimeSpan], list[TimeSpan]]:
        """Mask sustained music before separation, then review speech islands after it.

        detect_instrumental is retained for existing callers. Both passes now check instruments.
        """
        if not spans:
            return [], []
        progress = progress or (lambda _value, _message: None)
        if source_mode == "auto":
            whole = len(spans) == 1 and spans[0].start <= 0.5 and spans[0].duration >= 60.0
            source_mode = "raw" if whole and raw_waveform is None else "stem"
        if source_mode not in ("raw", "stem"):
            raise ValueError(f"未知歌声扫描来源：{source_mode}")
        if any(not math.isfinite(v) or round(v * self.SAMPLE_RATE) <= 0 for v in (window_seconds, hop_seconds)):
            raise ValueError("歌声扫描窗长和步长必须为正")

        source = path if waveform is None else waveform
        if source_mode == "raw":
            dirty = self._raw_music_spans(
                self._mono_16k(source, sample_rate), spans, threshold, window_seconds, hop_seconds, progress,
            )
        else:
            clips = []
            short_indices = []
            long_groups = []
            for span in spans:
                if span.duration > 6.0:
                    first = len(clips)
                    clips.extend(_scan_windows(span, 3.0, 1.5))
                    long_groups.append((span, range(first, len(clips))))
                elif span.duration > 0:
                    short_indices.append(len(clips))
                    clips.append(span)
            coarse_progress = progress
            if long_groups:
                # Reuse the same mono audio for both passes, including file and resampled inputs.
                source = self._mono_16k(source, sample_rate)
                if raw_waveform is not None:
                    raw_waveform = self._mono_16k(raw_waveform, sample_rate)
                sample_rate = self.SAMPLE_RATE
                coarse_progress = lambda value, message: progress(0.65 * value, message)
            decisions = self.score_dual_view(
                source, clips, raw_waveform=raw_waveform, sample_rate=sample_rate,
                threshold=threshold, progress=coarse_progress,
            )
            rejected = [clips[i] for i in short_indices if decisions[i].rejected]
            mixed = []
            for span, indices in long_groups:
                span_rejected = [clips[i] for i in indices if decisions[i].rejected]
                if not span_rejected:
                    continue
                if len(span_rejected) == len(indices):
                    rejected.append(span)
                else:
                    mixed.append((span, _merge_spans(span_rejected, gap=0.03)))
            if mixed:
                rejected.extend(self._refine_stem_spans(
                    source, raw_waveform, mixed, threshold,
                    lambda value, message: progress(0.65 + 0.35 * value, message),
                ))
            dirty = _clip_to_stem_spans(_merge_spans(rejected, gap=0.03), spans)
        progress(1.0, f"歌声扫描完成：{len(dirty)} 段局部污染")
        return _subtract_spans(spans, dirty), dirty
