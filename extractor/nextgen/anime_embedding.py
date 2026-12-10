"""Local anime speaker encoders with checkpoint-compatible acoustic features."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


_MODEL_FILES = {
    "char": "anime-speaker-char/anime_speaker_char_ecapa.onnx",
    "va": "anime-speaker-va/anime_speaker_va_ecapa.onnx",
}


class InsufficientSpeech(ValueError):
    """Audio contains too little speech to produce an identity embedding."""


_HAMMING_400 = torch.hamming_window(400)
_MEL_EDGES = torch.linspace(0.0, 2595.0 * float(np.log10(1.0 + 8000.0 / 700.0)), 82)
_HZ_EDGES = 700.0 * (torch.pow(10.0, _MEL_EDGES / 2595.0) - 1.0)
_MEL_CENTERS = _HZ_EDGES[1:-1, None]
_MEL_LEFT_BANDS = (_HZ_EDGES[1:-1] - _HZ_EDGES[:-2])[:, None]
_MEL_FREQS = torch.linspace(0.0, 8000.0, 201)[None, :]
_MEL_SLOPE = (_MEL_FREQS - _MEL_CENTERS) / _MEL_LEFT_BANDS
_MEL_FILTERS = torch.minimum(_MEL_SLOPE + 1.0, 1.0 - _MEL_SLOPE).clamp_min_(0.0).transpose(0, 1).contiguous()


def speechbrain_compatible_fbank(waveform: torch.Tensor) -> torch.Tensor:
    """Return 80-bin features using the checkpoint's 16 kHz SpeechBrain frontend."""
    samples = torch.as_tensor(waveform, dtype=torch.float32, device="cpu")
    if samples.ndim != 1 or not torch.isfinite(samples).all():
        raise ValueError("Expected finite mono audio at 16 kHz")
    if samples.numel() < 3200:
        raise InsufficientSpeech("Expected at least 0.2 s of audio")
    if float(samples.square().mean().sqrt()) < 1e-5:
        raise InsufficientSpeech("Silent audio cannot provide speaker identity evidence")
    peak = samples.abs().amax()
    if peak > 1.0:
        samples = samples / peak
    # The checkpoint frontend expects int16-scale amplitudes.
    samples = samples * 32768.0

    spectrum = torch.stft(
        samples.unsqueeze(0), n_fft=400, hop_length=160, win_length=400,
        window=_HAMMING_400, center=True, pad_mode="constant",
        normalized=False, onesided=True, return_complex=True,
    )
    power = (spectrum.real.square() + spectrum.imag.square()).transpose(1, 2)

    features = 10.0 * torch.log10((power @ _MEL_FILTERS).clamp_min_(1e-10))
    features = torch.maximum(features, features.amax(dim=(-2, -1), keepdim=True) - 80.0)
    return features[0].contiguous()


class AnimeSpeakerOnnx:
    """Frozen char/va embeddings; no network access and no checkpoint writes."""

    def __init__(self, models_root: str | Path, variant: str, *, device="cpu"):
        if variant not in _MODEL_FILES:
            raise ValueError(f"Unknown anime speaker variant: {variant}")
        path = Path(models_root) / _MODEL_FILES[variant]
        if not path.is_file():
            raise FileNotFoundError(path)

        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.log_severity_level = 3
        options.enable_mem_pattern = False
        self._options = options
        self._cpu_session = None
        self._cuda_provider_options = {
            "cudnn_conv_algo_search": "HEURISTIC",
            "arena_extend_strategy": "kSameAsRequested",
        }
        providers: list = ["CPUExecutionProvider"]
        if str(device).startswith("cuda") and "CUDAExecutionProvider" in ort.get_available_providers():
            # HEURISTIC + enable_mem_pattern=False avoids per-shape cuDNN search and multi-GB memory-pattern retention.
            providers.insert(0, ("CUDAExecutionProvider", self._cuda_provider_options))
        try:
            self.session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
        except Exception:
            if providers == ["CPUExecutionProvider"]:
                raise
            self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (len(inputs) != 1 or inputs[0].name != "features"
                or inputs[0].shape[-1] != 80 or len(outputs) != 1
                or outputs[0].shape[-1] != 192):
            raise ValueError("Unexpected anime speaker ONNX input/output contract")
        self.variant = variant
        self.path = path
        self.device = self.session.get_providers()[0]
        from ..embedding_reuse import configure_cache
        configure_cache(self, path, implementation=__file__)

    def cpu_fallback(self) -> None:
        session = getattr(self, "session", None)
        if session is not None and hasattr(session, "set_providers"):
            try:
                session.set_providers(["CPUExecutionProvider"])
                self.device = "CPUExecutionProvider"
                return
            except Exception:
                pass
        path = getattr(self, "path", None)
        if path is None:
            raise RuntimeError("AnimeSpeakerOnnx cannot fall back to CPU without a session or model path")
        import onnxruntime as ort
        options = getattr(self, "_options", None)
        self.session = ort.InferenceSession(str(path), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.device = self.session.get_providers()[0]

    def encode(self, waveform: torch.Tensor, *, sample_rate: int) -> np.ndarray:
        if sample_rate != 16000:
            raise ValueError("Anime speaker encoder requires resampled 16 kHz audio")
        from ..embedding_reuse import waveform_key
        cache = getattr(self, "feature_cache", None)
        if cache is None:
            return self._encode(waveform)
        key = waveform_key(self.feature_version, waveform)
        def compute():
            vector = self._encode(waveform)
            return vector, vector
        return cache.get_or_compute(key, compute)[0]

    def _encode(self, waveform):
        features = speechbrain_compatible_fbank(waveform)
        feat_batch = features.numpy()[None]
        for run in (self.run_features, self.run_features_cpu):
            vector = np.asarray(run(feat_batch), dtype=np.float32).reshape(-1)
            if vector.shape == (192,) and np.isfinite(vector).all():
                norm = float(np.linalg.norm(vector))
                if norm > 1e-8:
                    return vector / norm
        raise InsufficientSpeech("Anime speaker ONNX returned a degenerate embedding")

    def run_features(self, features: np.ndarray) -> np.ndarray:
        """Keep batched session calls inside the owning model-pool lease."""
        return self.session.run(None, {"features": features})[0]

    def run_features_cpu(self, features: np.ndarray) -> np.ndarray:
        session = getattr(self, "session", None)
        providers = session.get_providers() if hasattr(session, "get_providers") else []
        if providers:
            preferred = providers[0]
            if isinstance(preferred, tuple):
                preferred = preferred[0]
            if preferred == "CPUExecutionProvider":
                return session.run(None, {"features": features})[0]

        if getattr(self, "_cpu_session", None) is None:
            path = getattr(self, "path", None)
            if path is None:
                self.cpu_fallback()
                return self.session.run(None, {"features": features})[0]
            if not Path(path).is_file():
                raise FileNotFoundError(path)
            import onnxruntime as ort
            self._cpu_session = ort.InferenceSession(
                str(path), sess_options=getattr(self, "_options", None), providers=["CPUExecutionProvider"]
            )
        return self._cpu_session.run(None, {"features": features})[0]

    def close(self) -> None:
        self.session = None
        self._cpu_session = None
