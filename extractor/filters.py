from __future__ import annotations

import csv
import gc
import logging
import math
import sys
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Callable, NamedTuple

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
    music_score: float = 0.0
    instrument_score: float = 0.0


class _ScoredWindow(NamedTuple):
    start: float
    end: float
    singing: float
    speech: float
    music: float
    instrument: float
    expression: float = 0.0

    def direct_singing(self, threshold: float) -> bool:
        return self.singing >= threshold and self.singing >= self.speech * 0.80

    def music_singing(self, threshold: float) -> bool:
        return (
            self.music >= 0.72 and self.speech <= 0.18
            and self.singing >= min(threshold * 0.35, 0.075)
            and self.singing >= self.speech * 0.60
        ) or (self.music >= 0.82 and self.speech <= 0.12 and self.singing >= 0.055)

    def pure_instrumental(self) -> bool:
        strength = max(self.music, self.instrument)
        return self.speech < 0.12 and strength >= 0.45 and strength >= self.speech * 3.5


def _scan_windows(span: TimeSpan, window: float, hop: float) -> list[tuple[float, float]]:
    """Anchor the last window at the end, without a duplicate from float drift."""
    first = round(span.start * 32000)
    last = round(span.end * 32000) - round(window * 32000)
    plans = [(i / 32000, i / 32000 + window) for i in range(first, last, round(hop * 32000))]
    plans.append((max(span.start, span.end - window), span.end))
    return plans


def _dialogue_guards(windows: list[_ScoredWindow]) -> list[TimeSpan]:
    """Require consecutive positive decisions even when individual windows overlap."""
    def is_dialogue(w: _ScoredWindow) -> bool:
        if w.speech < w.singing * 2.0:
            return False
        return w.speech >= 0.42 and w.speech >= w.music * 0.75

    guards = []
    for positive, group in groupby(windows, key=is_dialogue):
        if not positive:
            continue
        run = list(group)
        if len(run) >= 2 and run[-1].end - run[0].start >= 0.60:
            guards.append(TimeSpan(max(0.0, run[0].start - 0.05), run[-1].end + 0.05))
    return guards


def _singing_regions(
    direct: list[_ScoredWindow], music: list[_ScoredWindow],
) -> list[TimeSpan]:
    """Weak vocals under a loud mix need support across multiple coarse windows."""
    regions = [TimeSpan(w.start, w.end) for w in direct]
    first = 0
    while first < len(music):
        start, end = music[first].start, music[first].end
        stop = first + 1
        while stop < len(music) and music[stop].start <= end + 3.5:
            end = max(end, music[stop].end)
            stop += 1
        count = stop - first
        if (count >= 3 and end - start >= 7.5) or (
            count >= 2 and any(w.start < end and start < w.end for w in direct)
        ):
            regions.append(TimeSpan(start, end))
        first = stop
    return _merge_spans(regions, gap=2.0)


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
        with PANNS_LABELS.open("r", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.labels = [row["display_name"] for row in rows]
        required = (self.SINGING_LABELS | self.SPEECH_LABELS | self.VOCAL_EXPRESSION_LABELS
                    | self.MUSIC_LABELS | self.INSTRUMENT_LABELS)
        missing = required.difference(self.labels)
        if missing:
            raise ValueError(f"PANNs 标签文件 {PANNS_LABELS} 缺少标签：{', '.join(sorted(missing))}")
        self.singing_indices = [index for index, label in enumerate(self.labels) if label in self.SINGING_LABELS]
        self.speech_indices = [index for index, label in enumerate(self.labels) if label in self.SPEECH_LABELS]
        self.expression_indices = [i for i, label in enumerate(self.labels) if label in self.VOCAL_EXPRESSION_LABELS]
        self.music_indices = [index for index, label in enumerate(self.labels) if label in self.MUSIC_LABELS]
        self.instrument_indices = [index for index, label in enumerate(self.labels) if label in self.INSTRUMENT_LABELS]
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

    def _metrics(self, scores: torch.Tensor) -> tuple[float, float, float, float]:
        return (
            float(scores[self.singing_indices].max()),
            float(scores[self.speech_indices].max()),
            float(scores[self.music_indices].max()),
            float(scores[self.instrument_indices].max()),
        )

    def analyze_waveform(self, waveform: torch.Tensor, threshold: float = 0.22) -> SingingDecision:
        minimum = 32000
        if waveform.numel() < minimum:
            waveform = F.pad(waveform, (0, minimum - waveform.numel()))
        scores = self._scores(waveform.unsqueeze(0))[0]
        singing, speech, music, instrument = self._metrics(scores)
        top = torch.topk(scores, k=6)
        top_labels = [(self.labels[int(index)], round(float(value), 5)) for value, index in zip(top.values, top.indices)]
        rejected = singing >= threshold and singing >= speech * 0.80
        return SingingDecision(rejected, round(singing, 5), round(speech, 5), top_labels,
                               round(music, 5), round(instrument, 5))

    @staticmethod
    def _mono_32k(source: Path | str | torch.Tensor | np.ndarray, sample_rate: int) -> torch.Tensor:
        if isinstance(source, (Path, str)):
            return load_mono(Path(source), 32000)
        waveform = torch.as_tensor(source).detach().cpu().float()
        if waveform.ndim == 2:
            waveform = waveform.mean(dim=0)
        if sample_rate != 32000:
            import torchaudio
            waveform = torchaudio.functional.resample(waveform, int(sample_rate), 32000)
        return waveform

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
        waveform = self._mono_32k(waveform, sample_rate)
        duration = waveform.numel() / 32000
        # Bucket to one STFT hop so unrelated clips cannot change the padding.
        buckets: dict[int, list[tuple[int, float, float]]] = {}
        for index, span in enumerate(spans):
            start, end = max(0.0, span.start), min(duration, span.end)
            if start >= end:
                continue
            for left, right in _scan_windows(TimeSpan(start, end), 10.0, 10.0):
                samples = round(right * 32000) - round(left * 32000)
                ticks = max(100, (samples + 319) // 320)
                buckets.setdefault(ticks, []).append((index, left, right))
        results = [(0.0, 0.0, 0.0, 0.0, 0.0)] * len(spans)
        for ticks, items in buckets.items():
            plans = [(left, right) for _, left, right in items]
            windows = self._window_scores(waveform, plans, ticks / 100, None)
            for (index, _, _), window in zip(items, windows):
                singing, speech, music, instrument, expression = results[index]
                results[index] = (max(singing, window.singing), max(speech, window.speech),
                                  max(music, window.music), max(instrument, window.instrument),
                                  max(expression, window.expression))
        return results if include_expression else [row[:4] for row in results]

    def _scan_regions(
        self,
        waveform: torch.Tensor,
        regions: list[TimeSpan],
        window: float,
        hop: float,
        progress: Callable[[float, str], None] | None = None,
    ) -> dict[TimeSpan, list[_ScoredWindow]]:
        plans = []
        slices = {}
        for region in regions:
            if region not in slices:
                first = len(plans)
                plans.extend(_scan_windows(region, window, hop))
                slices[region] = slice(first, len(plans))
        scores = self._window_scores(waveform, plans, window, progress)
        return {region: scores[section] for region, section in slices.items()}

    def filter_theme_spans_for_dialogue(
        self,
        path_or_waveform: Path | str | torch.Tensor | np.ndarray,
        theme_spans: list[TimeSpan],
        *,
        sample_rate: int = 32000,
    ) -> list[TimeSpan]:
        """Protect dialogue at theme transitions and sustained foreground speech within the song."""
        if not theme_spans:
            return []
        waveform = self._mono_32k(path_or_waveform, sample_rate)
        duration = waveform.numel() / 32000
        regions = _merge_spans([
            TimeSpan(max(0.0, s.start), min(s.end, duration)) for s in theme_spans
            if max(0.0, s.start) < min(s.end, duration)
        ], gap=0.0)
        window, hop = 0.8, 0.25
        plans = []
        sections = {}
        for region in regions:
            scan_span = TimeSpan(max(0.0, region.start - window), min(duration, region.end + window))
            # Anchor the hop grid to the original start. Stepping from -0.8s would
            # shift every interior window by 50ms. Pin just the outermost window.
            grid_start = region.start - math.floor((region.start - scan_span.start) / hop) * hop
            offset = len(plans)
            if grid_start > scan_span.start:
                plans.append((scan_span.start, min(scan_span.end, scan_span.start + window)))
            plans.extend(_scan_windows(TimeSpan(grid_start, scan_span.end), window, hop))
            sections[region] = slice(offset, len(plans))

        scores = self._window_scores(waveform, plans, window, None)
        masks = []
        for region, section in sections.items():
            # Expanded scans can overlap. Keep evidence and guards local to the original region.
            windows = scores[section]
            guards, music = [], []
            previous_strong = None
            previous_dialogue = False
            for i, w in enumerate(windows):
                if w.music >= 0.55 or w.singing >= 0.08:
                    music.append(w)
                if w.start < region.start + 4.5 or w.end > region.end - 4.5:
                    previous_strong = None
                    dialogue = ((w.speech >= 0.25 and w.speech >= w.singing * 1.5)
                                or (w.expression >= 0.30 and w.singing < 0.15))
                    # Only a normal dialogue window can carry a fade into the next weak window.
                    tail = (w.speech >= 0.15 and w.singing < 0.03 and w.speech >= w.singing * 4.0
                            and (previous_dialogue or any(
                                v.speech >= 0.25 for v in windows[max(0, i - 1):i + 2]
                            )))
                    if dialogue or tail:
                        padding = 0.85 if tail else 0.55
                        guards.append(TimeSpan(max(0.0, w.start - 0.35), min(duration, w.end + padding)))
                    previous_dialogue = dialogue
                    continue

                previous_dialogue = False
                if w.speech >= 0.52 and w.speech >= w.singing * 2.5 and w.speech >= w.music * 0.75:
                    # Adjacent pairs coalesce into a single guard in _subtract_spans.
                    if previous_strong is not None:
                        guards.append(TimeSpan(max(0.0, previous_strong.start - 0.15),
                                               min(duration, w.end + 0.15)))
                    previous_strong = w
                else:
                    previous_strong = None

            # Require a full music window inside each remainder of the original region.
            first = 0
            for span in _subtract_spans([region], guards, minimum_seconds=3.0):
                while first < len(music) and music[first].start < span.start:
                    first += 1
                if first < len(music) and music[first].end <= span.end:
                    masks.append(span)
        return masks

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
        *,
        source_mode: str = "auto",
        detect_instrumental: bool = False,
    ) -> tuple[list[TimeSpan], list[TimeSpan]]:
        """Confirm music over coarse windows, then protect dialogue at fine resolution."""

        progress = progress or (lambda _value, _message: None)
        if not spans:
            return [], []
        if source_mode == "auto":
            whole = len(spans) == 1 and spans[0].start <= 0.5 and spans[0].duration >= 60.0
            source_mode = "raw" if whole else "stem"
        if source_mode not in ("raw", "stem"):
            raise ValueError(f"未知歌声扫描来源：{source_mode}")
        if any(not math.isfinite(v) or round(v * 32000) <= 0 for v in (window_seconds, hop_seconds)):
            raise ValueError("歌声扫描窗长和步长必须为正")
        waveform = self._mono_32k(path if waveform is None else waveform, sample_rate)
        plans = sorted({plan for span in spans if span.duration > 0
                        for plan in _scan_windows(span, window_seconds, hop_seconds)})
        coarse_scores = self._window_scores(
            waveform, plans, window_seconds,
            lambda value, message: progress(0.65 * value, message),
        )
        direct = [w for w in coarse_scores if w.direct_singing(threshold)]
        regions = _singing_regions(direct, [w for w in coarse_scores if w.music_singing(threshold)])
        instruments = _merge_spans([
            TimeSpan(w.start, w.end) for w in coarse_scores if detect_instrumental and w.pure_instrumental()
        ], gap=0.0)
        local = self._scan_regions(
            waveform, regions + instruments, 0.8, 0.2,
            lambda value, message: progress(0.65 + 0.35 * value, message),
        )
        dirty: list[TimeSpan] = []
        guards: list[TimeSpan] = []
        for region in regions:
            windows = local[region]
            if region.duration >= 6.0:
                # Zero padding weakens short-window singing scores even throughout a song.
                dirty.append(region)
                guards.extend(_dialogue_guards(windows))
                continue
            confirmed = [TimeSpan(w.start, w.end) for w in windows if w.direct_singing(threshold)]
            if confirmed:
                dirty.extend(confirmed)
                continue
            coarse = [w for w in direct if w.start < region.end and region.start < w.end]
            if (coarse and max(w.singing for w in coarse) >= threshold
                    and max(w.speech for w in coarse) < 0.25
                    and max(w.speech for w in windows) < 0.35):
                dirty.append(region)
        for region in instruments:
            speech = [TimeSpan(w.start, w.end) for w in local[region] if w.speech >= 0.22]
            dirty.extend(_subtract_spans([region], speech, minimum_seconds=0.01))
        dirty = _merge_spans(dirty, gap=0.03)
        if guards:
            dirty = _subtract_spans(dirty, guards, minimum_seconds=0.01)
        if source_mode == "stem" and dirty:
            dirty = _clip_to_stem_spans(dirty, spans)
        progress(1.0, f"歌声扫描完成：{len(dirty)} 段局部污染")
        return _subtract_spans(spans, dirty), dirty

    def _window_scores(
        self,
        waveform: torch.Tensor,
        plans: list[tuple[float, float]],
        window_seconds: float,
        progress: Callable[[float, str], None] | None,
    ) -> list[_ScoredWindow]:
        target_samples = max(32000, int(round(window_seconds * 32000)))
        window_scores: list[_ScoredWindow] = []
        batch_size = min(16, max(1, 48 * 32000 // target_samples))
        for offset in range(0, len(plans), batch_size):
            batch_plans = plans[offset : offset + batch_size]
            parts: list[torch.Tensor] = []
            for start, end in batch_plans:
                part = waveform[max(0, round(start * 32000)):max(0, round(end * 32000))]
                part = F.pad(part, (0, max(0, target_samples - part.numel())))
                parts.append(part[:target_samples])
            scores = self._scores(torch.stack(parts))
            expressions = scores[:, self.expression_indices].amax(dim=1).tolist()
            for (start, end), values, expression in zip(batch_plans, scores, expressions):
                window_scores.append(_ScoredWindow(start, end, *self._metrics(values), expression))
            if progress:
                completed = offset + len(batch_plans)
                progress(completed / len(plans), f"歌声扫描 {completed}/{len(plans)}")
        return window_scores
