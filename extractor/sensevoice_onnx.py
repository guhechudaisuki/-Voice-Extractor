"""SenseVoice CTC inference for sherpa-onnx exports."""
from __future__ import annotations

from collections import Counter
import logging
from pathlib import Path
import re

from .model_pool import MODEL_POOL, resource_key

LOGGER = logging.getLogger(__name__)
_LANGUAGES = ("auto", "zh", "en", "yue", "ja", "ko")
_CONTROL = re.compile(r"<\|[^>]*?\|>")
_CJK = r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]"
_SAMPLE_RATE = 16000


def model_files(directory: Path) -> tuple[Path, Path]:
    tokens = directory / "tokens.txt"
    for name in ("model.int8.onnx", "model.onnx"):
        model = directory / name
        if model.is_file() and tokens.is_file():
            return model, tokens
    raise FileNotFoundError(f"SenseVoice 目录须包含 model.int8.onnx 或 model.onnx 及 tokens.txt：{directory}")


def _sentence(text):
    text = " ".join(text.replace("▁", " ").split())
    return re.sub(rf"(?<={_CJK}) +| +(?={_CJK}|[，。！？、；：])", "", text)


class _SenseVoice:
    def __init__(self, model, tokens, device):
        import numpy as np

        self.model_path = model
        self.to_device(device)
        meta = self.session.get_modelmeta().custom_metadata_map
        required = {"neg_mean", "inv_stddev", "with_itn", "without_itn"}
        required.update("lang_" + lang for lang in _LANGUAGES)
        missing = required.difference(meta)
        if missing:
            raise ValueError("SenseVoice 模型缺少元数据：" + "、".join(sorted(missing)))
        self.window = int(meta.get("lfr_window_size", 7))
        self.shift = int(meta.get("lfr_window_shift", 6))
        self.scale = 32768.0 if meta.get("normalize_samples", "0") == "0" else 1.0
        self.lang_ids = {lang: int(meta["lang_" + lang]) for lang in _LANGUAGES}
        self.itn_ids = (int(meta["without_itn"]), int(meta["with_itn"]))
        self.mean, self.scale_inv = (
            np.asarray(meta[name].replace(",", " ").split(), dtype=np.float32)
            for name in ("neg_mean", "inv_stddev"))
        if self.window < 1 or self.shift < 1 or any(
                array.size != 80 * self.window or not np.isfinite(array).all()
                for array in (self.mean, self.scale_inv)):
            raise ValueError("SenseVoice 模型的 LFR 或 CMVN 元数据无效")
        self.tokens = {}
        for line in tokens.read_text(encoding="utf-8-sig").splitlines():
            if line.strip():
                token, token_id = line.rsplit(maxsplit=1)
                self.tokens[int(token_id)] = token

    def to_device(self, device):
        import onnxruntime as ort

        providers = ["CPUExecutionProvider"]
        if device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        try:
            self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        except Exception as exc:
            if len(providers) == 1:
                raise
            LOGGER.warning("SenseVoice CUDA 加载失败，切换到 CPU：%s", exc)
            self.session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        self.device = "cuda" if self.session.get_providers()[0] == "CUDAExecutionProvider" else "cpu"
        if device == "cuda" and self.device == "cpu":
            self._force_cpu_fallback = True

    def close(self):
        self.session = None

    def _features(self, wave):
        import numpy as np
        import torch
        from torchaudio.compliance.kaldi import fbank

        samples = torch.as_tensor(wave, dtype=torch.float32).reshape(1, -1) * self.scale
        frames = fbank(samples, sample_frequency=_SAMPLE_RATE, num_mel_bins=80,
                       frame_length=25.0, frame_shift=10.0, window_type="hamming",
                       dither=0.0, snip_edges=True).numpy()
        centers = np.arange(0, len(frames), self.shift)[:, None]
        indices = centers + np.arange(self.window) - (self.window - 1) // 2
        stacked = frames[indices.clip(0, len(frames) - 1)].reshape(len(centers), -1)
        return ((stacked + self.mean) * self.scale_inv)[None, :, :]

    def _decode(self, logits, length, duration, offset):
        frames = logits[0].argmax(axis=-1)
        prefix = max(0, len(frames) - length)
        pieces, words = [], []
        language = "auto"
        previous = None
        for frame, token_id in enumerate(frames):
            repeated = previous == token_id
            previous = token_id
            if repeated or token_id == 0:
                continue
            token = self.tokens[token_id]
            if not words and token[2:-2] in _LANGUAGES and _CONTROL.fullmatch(token):
                language = token[2:-2]
            token = _CONTROL.sub("", token)
            pieces.append(token)
            text = _sentence(token)
            if not text:
                continue
            start = max(0, frame - prefix) * self.shift * 0.01
            end = min(duration, start + self.shift * 0.01)
            if end > start:
                units = list(text) if re.fullmatch(rf"{_CJK}+", text) else [text]
                interval = (end - start) / len(units)
                for index, unit in enumerate(units):
                    words.append(dict(text=unit, start=offset + start + index * interval,
                                      end=offset + start + (index + 1) * interval, timing_estimated=True))
        return _sentence("".join(pieces)), language, words

    def transcribe(self, wave, language, use_itn=True):
        import numpy as np

        step = _SAMPLE_RATE * 30
        texts, words, votes = [], [], Counter()
        for offset in range(0, len(wave), step):
            chunk = wave[offset:offset + step]
            if len(chunk) < 400:
                continue
            features = self._features(chunk)
            inputs = dict(x=features, x_length=np.array([features.shape[1]], dtype=np.int32),
                          language=np.array([self.lang_ids.get(language, self.lang_ids["auto"])], dtype=np.int32),
                          text_norm=np.array([self.itn_ids[use_itn]], dtype=np.int32))
            try:
                logits = self.session.run(None, inputs)[0]
            except Exception as exc:
                if self.device != "cuda":
                    raise
                LOGGER.warning("SenseVoice CUDA 推理失败，切换到 CPU：%s", exc)
                self._force_cpu_fallback = True
                self.to_device("cpu")
                logits = self.session.run(None, inputs)[0]
            text, detected, timestamps = self._decode(
                logits, features.shape[1], len(chunk) / _SAMPLE_RATE, offset / _SAMPLE_RATE)
            if text:
                texts.append(text)
                words.extend(timestamps)
                if detected != "auto":
                    votes[detected] += len(text)
        return _sentence(" ".join(texts)), max(votes, key=votes.get, default="auto"), words


def sensevoice_backend(directory: Path, device: str):
    model, tokens = model_files(directory)
    key = resource_key("sensevoice-onnx", model, tokens)
    return MODEL_POOL.get(key, lambda: _SenseVoice(model, tokens, device), device=device)
