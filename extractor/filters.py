from __future__ import annotations

import csv
import gc
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from .audio import load_mono
from .config import OVERLAP_MODEL, PANNS_LABELS, PANNS_MODEL, VENDOR_ROOT
from .subtitles import SubtitleGuide
from .types import TimeSpan
from .model_pool import (ModelPool, cuda_with_fp32_retry, is_cuda_runtime_error,
                         is_memory_error, is_ort_fallback_error)

LOGGER = logging.getLogger(__name__)


def _merge_spans(spans: list[TimeSpan], gap: float = 0.08) -> list[TimeSpan]:
    if not spans:
        return []
    output = [min(spans, key=lambda item: item.start)]
    for span in sorted(spans, key=lambda item: (item.start, item.end))[1:]:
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

    def __init__(self, device: str = 'cuda', batch_size: int = 16) -> None:
        self.device = device
        self._force_cpu_fallback = False
        self.batch_size = max(1, int(batch_size))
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
            batch = plans[offset:offset + self.batch_size]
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
                    if self.batch_size > 1:
                        self.batch_size = max(1, self.batch_size // 2)
                        continue
                    self._cpu_session()
                elif is_ort_fallback_error(error):
                    LOGGER.warning('OverlapDetector CUDA/cuDNN 推理异常，永久切换至 CPU：%s', error)
                    self._cpu_session()
                    self._force_cpu_fallback = True
                else:
                    raise
                values = self.session.run(None, inputs)[0]
            if self.device == 'cuda' and self._primary_provider() != 'CUDAExecutionProvider':
                self.device = 'cpu'
                self._force_cpu_fallback = True
                LOGGER.warning('OverlapDetector 推理时 ORT 已自动回退，永久切换至 CPU')
            if not np.isfinite(values).all():
                if self.device == 'cuda':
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


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, value: torch.Tensor, pool_size: tuple[int, int]) -> torch.Tensor:
        value = F.relu_(self.bn1(self.conv1(value)))
        value = F.relu_(self.bn2(self.conv2(value)))
        return F.avg_pool2d(value, kernel_size=pool_size)


class Cnn10(nn.Module):
    def __init__(self, classes_num: int = 527) -> None:
        super().__init__()
        vendor = str(VENDOR_ROOT)
        if vendor not in sys.path:
            sys.path.insert(0, vendor)
        from torchlibrosa.stft import LogmelFilterBank, Spectrogram

        self.spectrogram_extractor = Spectrogram(
            n_fft=1024,
            hop_length=320,
            win_length=1024,
            window="hann",
            center=True,
            pad_mode="reflect",
            freeze_parameters=True,
        )
        self.logmel_extractor = LogmelFilterBank(
            sr=32000,
            n_fft=1024,
            n_mels=64,
            fmin=50,
            fmax=14000,
            ref=1.0,
            amin=1e-10,
            top_db=None,
            freeze_parameters=True,
        )
        self.bn0 = nn.BatchNorm2d(64)
        self.conv_block1 = ConvBlock(1, 64)
        self.conv_block2 = ConvBlock(64, 128)
        self.conv_block3 = ConvBlock(128, 256)
        self.conv_block4 = ConvBlock(256, 512)
        self.fc1 = nn.Linear(512, 512)
        self.fc_audioset = nn.Linear(512, classes_num)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        # Squared STFT magnitudes overflow FP16 before the logarithm. Keep the
        # acoustic frontend in FP32; convolutional inference can use autocast.
        with torch.autocast('cuda', enabled=False):
            value = self.spectrogram_extractor(waveform.float())
            value = self.logmel_extractor(value)
        value = value.transpose(1, 3)
        value = self.bn0(value)
        value = value.transpose(1, 3)
        value = F.dropout(self.conv_block1(value, (2, 2)), p=0.2, training=False)
        value = F.dropout(self.conv_block2(value, (2, 2)), p=0.2, training=False)
        value = F.dropout(self.conv_block3(value, (2, 2)), p=0.2, training=False)
        value = F.dropout(self.conv_block4(value, (2, 2)), p=0.2, training=False)
        value = torch.mean(value, dim=3)
        maximum, _ = torch.max(value, dim=2)
        value = maximum + torch.mean(value, dim=2)
        value = F.relu_(self.fc1(value))
        return torch.sigmoid(self.fc_audioset(value))


@dataclass
class SingingDecision:
    rejected: bool
    singing_score: float
    speech_score: float
    top_labels: list[tuple[str, float]]


class SingingDetector:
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

    def __init__(self, device: str = "cpu") -> None:
        self.device = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else "cpu")
        self._disable_cudnn = False
        self._force_cpu_fallback = False
        with PANNS_LABELS.open("r", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.labels = [row["display_name"] for row in rows]
        self.singing_indices = [index for index, label in enumerate(self.labels) if label in self.SINGING_LABELS]
        self.speech_indices = [index for index, label in enumerate(self.labels) if label in self.SPEECH_LABELS]
        model = Cnn10(len(self.labels))
        checkpoint = torch.load(PANNS_MODEL, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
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
        ModelPool._release_cuda_cache()

    @torch.inference_mode()
    def _scores(self, batch):
        def infer(fp32):
            inputs = batch.to(self.device, dtype=torch.float32)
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

        if self.device.type != 'cuda':
            return infer(True)
        try:
            scores, self._disable_cudnn = cuda_with_fp32_retry(
                infer, disable_cudnn=self._disable_cudnn, label='SingingDetector', logger=LOGGER)
            return scores
        except RuntimeError as error:
            permanent = not is_memory_error(error)
            if permanent:
                LOGGER.warning('SingingDetector 禁用 cuDNN 后仍推理异常，永久切换至 FP32 CPU：%s', error)
        if not permanent and len(batch) > 1:
            middle = len(batch) // 2
            return torch.cat((self._scores(batch[:middle]), self._scores(batch[middle:])))
        self.cpu_fallback()
        if permanent:
            self._force_cpu_fallback = True
        return infer(True)

    def close(self) -> None:
        if hasattr(self, "model"):
            del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def analyze(self, path: Path, threshold: float = 0.22) -> SingingDecision:
        return self.analyze_waveform(load_mono(path, 32000), threshold)

    def analyze_waveform(self, waveform: torch.Tensor, threshold: float = 0.22) -> SingingDecision:
        minimum = 32000
        if waveform.numel() < minimum:
            waveform = F.pad(waveform, (0, minimum - waveform.numel()))
        scores = self._scores(waveform.unsqueeze(0))[0]
        singing = float(scores[self.singing_indices].max())
        speech = float(scores[self.speech_indices].max())
        top = torch.topk(scores, k=6)
        top_labels = [(self.labels[int(index)], round(float(value), 5)) for value, index in zip(top.values, top.indices)]
        rejected = singing >= threshold and singing >= speech * 0.80
        return SingingDecision(rejected, round(singing, 5), round(speech, 5), top_labels)

    def clean_spans(
        self,
        path: Path,
        spans: list[TimeSpan],
        threshold: float = 0.22,
        progress: Callable[[float, str], None] | None = None,
        window_seconds: float = 3.0,
        hop_seconds: float = 1.5,
        waveform: torch.Tensor | None = None,
        sample_rate: int = 32000,
    ) -> tuple[list[TimeSpan], list[TimeSpan]]:
        """Remove local singing windows while preserving nearby dialogue."""

        progress = progress or (lambda _value, _message: None)
        if not spans:
            return [], []
        if waveform is None:
            waveform = load_mono(path, 32000)
        elif sample_rate != 32000:
            import torchaudio
            waveform = torchaudio.functional.resample(waveform, int(sample_rate), 32000)
        plans: list[tuple[float, float]] = []
        for span in spans:
            if span.duration <= window_seconds:
                plans.append((span.start, span.end))
                continue
            cursor = span.start
            while cursor + window_seconds < span.end:
                plans.append((cursor, cursor + window_seconds))
                cursor += hop_seconds
            plans.append((max(span.start, span.end - window_seconds), span.end))

        coarse_scores = self._window_scores(
            waveform, plans, window_seconds,
            lambda value, message: progress(0.65 * value, message),
        )
        dirty = [TimeSpan(start, end) for start, end, singing, speech in coarse_scores
                 if singing >= threshold and singing >= speech * 0.80]
        regions = _merge_spans(dirty, gap=0.0)
        local_plans: list[tuple[float, float]] = []
        region_ends: list[int] = []
        for region in regions:
            cursor = region.start
            while cursor + 0.8 < region.end:
                local_plans.append((cursor, cursor + 0.8))
                cursor += 0.2
            local_plans.append((max(region.start, region.end - 0.8), region.end))
            region_ends.append(len(local_plans))
        local_scores = self._window_scores(
            waveform, local_plans, 0.8,
            lambda value, message: progress(0.65 + 0.35 * value, message),
        )
        dirty = []
        first = 0
        for region, stop in zip(regions, region_ends):
            region_scores = local_scores[first:stop]
            first = stop
            confirmed = [TimeSpan(start, end) for start, end, singing, speech in region_scores
                         if singing >= threshold and singing >= speech * 0.80]
            if confirmed:
                dirty.extend(confirmed)
                continue
            max_local_singing = max(singing for _, _, singing, _ in region_scores)
            max_local_speech = max(speech for _, _, _, speech in region_scores)
            if max_local_speech < 0.28 and max_local_singing >= max_local_speech * 0.75:
                dirty.append(region)
        dirty = _merge_spans(dirty, gap=0.03)
        progress(1.0, f"歌声扫描完成：{len(dirty)} 段局部污染")
        return _subtract_spans(spans, dirty), dirty

    def _window_scores(
        self,
        waveform: torch.Tensor,
        plans: list[tuple[float, float]],
        window_seconds: float,
        progress: Callable[[float, str], None],
    ) -> list[tuple[float, float, float, float]]:
        target_samples = max(32000, int(round(window_seconds * 32000)))
        window_scores: list[tuple[float, float, float, float]] = []
        batch_size = 16
        for offset in range(0, len(plans), batch_size):
            batch_plans = plans[offset : offset + batch_size]
            parts: list[torch.Tensor] = []
            for start, end in batch_plans:
                part = waveform[round(start * 32000):round(end * 32000)]
                part = F.pad(part, (0, max(0, target_samples - part.numel())))
                parts.append(part[:target_samples])
            scores = self._scores(torch.stack(parts))
            for (start, end), values in zip(batch_plans, scores):
                singing = float(values[self.singing_indices].max())
                speech = float(values[self.speech_indices].max())
                window_scores.append((start, end, singing, speech))
            completed = min(len(plans), offset + len(batch_plans))
            progress(completed / len(plans), f"歌声扫描 {completed}/{len(plans)}")
        return window_scores
