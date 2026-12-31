"""CPU-only tests for the extraction pipeline and its durable checkpoints."""
from __future__ import annotations

import argparse
import ast
from contextlib import ContextDecorator, ExitStack, nullcontext
import csv
import hashlib
import importlib.util
import inspect
import io
import json
import ntpath
import os
from pathlib import Path
import shlex
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
import zipfile
import zlib

import numpy as np
import soundfile as sf

from extractor import acoustic_qc, asr_backend, subtitles, whisper_vulkan
from extractor.nextgen import bootstrap_bank, embedding_cache
from extractor.stages import s07_export
from extractor.types import CandidateSentence, PipelineResult, TimeSpan, new_batch_id


ROOT = Path(__file__).resolve().parents[1]
CLOUD = ROOT.parent / "VoiceExtractor-Cloud"


class Samples(np.ndarray):
    """Small CPU tensor adapter for the operations on decoded mono PCM."""

    def numel(self):
        return self.size

    def abs(self):
        return np.abs(self)

    def square(self):
        return np.square(self)

    def unfold(self, axis, size, step):
        return np.lib.stride_tricks.sliding_window_view(self, size, axis=axis)[::step].view(Samples)

    def mean(self, dim=None, keepdim=False):
        result = self.numpy().mean(axis=dim, keepdims=keepdim)
        return result.view(Samples) if keepdim else result

    def isfinite(self):
        return np.isfinite(self)

    def numpy(self):
        return np.asarray(self)

    def detach(self):
        return self

    contiguous = cpu = float = detach


def setUpModule():
    global audio, common, media_cache, transcription, multi, s01_media, s02_separation, IdentityInput
    # Retain the optional CPU FFT implementation before installing the model guards.
    global cpu_torch
    try:
        import torch as cpu_torch
    except (ImportError, OSError):
        cpu_torch = None

    # Replace model entry points before importing the real stage modules. A call
    # to any unavailable encoder must fail immediately, even on a GPU host.
    def unexpected(*args, **kwargs):
        raise AssertionError("A regression check attempted model inference")

    # Direct selection checks the model types before attempting refinement.
    class UnavailableSpeakerModel:
        __init__ = unexpected

    speaker = SimpleNamespace(**{name: unexpected for name in (
        "CAMPlusProfile", "ExclusionSpeakerProfile", "LocalSpeakerTurnSplitter",
        "SpeakerBoundary", "SpeakerMatchDecision", "SpeakerProfile", "optional_speaker_call",
        "wavlm_features",
    )})
    speaker.DualSpeakerVerifier = speaker.SpeakerMatchProfile = UnavailableSpeakerModel
    modules = patch.dict(sys.modules, {
        "torch": SimpleNamespace(Tensor=Samples, maximum=np.maximum, sqrt=np.sqrt, from_numpy=lambda a: a.view(Samples)),
        "torchaudio": SimpleNamespace(load=unexpected),
        "extractor.filters": SimpleNamespace(OverlapDetector=unexpected, SingingDetector=unexpected,
                                             protect_pre_uvr_dialogue=unexpected),
        "extractor.speaker": speaker,
    })
    modules.start()
    unittest.addModuleCleanup(modules.stop)
    from extractor import audio, media_cache, pipeline_common as common, transcription
    from extractor.stages import multi_speaker as multi, s01_media, s02_separation
    from extractor.stages.s05_identity import IdentityInput


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_bytes(json.dumps(data, ensure_ascii=False).encode("utf-8"))


class _BatchDevice:
    def __init__(self, value):
        self.type, _, index = str(value).partition(":")
        self.index = int(index) if index else None

    def __str__(self):
        return self.type if self.index is None else f"{self.type}:{self.index}"


class _BatchTensor(Samples):
    """Keep tensors on the CPU even when testing a simulated CUDA device."""
    device = "cpu"

    def to(self, device=None, **kwargs):
        result = self.view(_BatchTensor)
        result.device = self.device if device is None else device
        return result

    @staticmethod
    def stack(rows, dim=0):
        result = np.stack(rows, axis=dim).view(_BatchTensor)
        result.device = getattr(rows[0], "device", "cpu")
        return result

    def half(self):
        return self.astype(np.float16)


class _NoGrad(nullcontext, ContextDecorator):
    pass


class _BatchModel:
    def __init__(self):
        self.device = _BatchDevice("cuda:1")
        self.dtype = np.float16
        self.moves = []
        self.fail_restore = False

    def parameters(self):
        return iter((self,))

    def to(self, device, *, dtype):
        self.device, self.dtype = _BatchDevice(device), dtype
        self.moves.append((str(device), dtype))
        if self.fail_restore and self.device.type == "cuda":
            raise RuntimeError("CUDA out of memory while restoring weights")
        return self


class _BatchLimit:
    """Return the input row IDs, failing oversized model calls before any output."""
    def __init__(self, limit, *, measure=len):
        self.limit = limit
        self.measure = measure
        self.calls = []

    def __call__(self, batch):
        self.calls.append(len(batch))
        if self.measure(batch) > self.limit:
            raise RuntimeError("CUDA out of memory")
        return batch.reshape(len(batch), -1)[:, :1]


class _BatchOrtSession:
    def __init__(self, providers=None):
        self.providers = providers if providers is not None else ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.moves = []
        self.fail_restore = False
        self.failed_providers = None

    def get_providers(self):
        return self.providers

    def set_providers(self, providers, options=None):
        self.moves.append(providers[0])
        self.providers = self.failed_providers
        if self.fail_restore and providers[0] == "CUDAExecutionProvider":
            raise RuntimeError("CUDA out of memory while restoring session")
        self.providers = providers

    def get_inputs(self):
        return [SimpleNamespace(name="x", shape=[None, 1, 160000])]

    def get_outputs(self):
        return [SimpleNamespace(name="embedding")]


def _wave(row, samples=8000):
    return np.broadcast_to(np.float32(row), (samples,)).view(_BatchTensor)


class AdaptiveBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load the real batching code in isolation from setUpModule's model guards.
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        nn = SimpleNamespace(Module=type("Module", (), {}), functional=SimpleNamespace())
        cls.torch = SimpleNamespace(
            Tensor=_BatchTensor, nn=nn, device=_BatchDevice, cuda=SimpleNamespace(is_available=lambda: False),
            float16=np.float16, float32=np.float32, float64=np.float64, isfinite=np.isfinite, get_num_threads=lambda: 1,
            no_grad=_NoGrad, inference_mode=_NoGrad, autocast=lambda *a, **kw: nullcontext(),
            from_numpy=lambda array: array.view(_BatchTensor),
            stack=_BatchTensor.stack,
            cat=lambda rows, dim=0: np.concatenate(rows, axis=dim).view(_BatchTensor),
        )
        cls.ort = SimpleNamespace(SessionOptions=SimpleNamespace,
                                  get_available_providers=lambda: ["CUDAExecutionProvider"])
        stack.enter_context(patch.dict(sys.modules, {
            "torch": cls.torch, "torch.nn": nn, "torch.nn.functional": nn.functional, "onnxruntime": cls.ort,
        }))
        for name in ("filters", "speaker", "uvr_memory", "local_identity_classifier"):
            spec = importlib.util.spec_from_file_location(f"extractor.{name}", ROOT / "extractor" / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            setattr(cls, name, module)

    def setUp(self):
        env = patch.dict(os.environ, {"VOICE_EXTRACT_VRAM_GB": "24", "VOICE_EXTRACT_BATCH_SCALE": "1"})
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("VOICE_EXTRACT_GPU_MODEL_LIMIT", None)

    def test_vram_tiers_device_selection_and_overrides(self):
        from extractor.model_pool import adaptive_batch_size, cuda_vram_gb

        for device in (None, "cpu", "CPUExecutionProvider", "parked", "unloaded"):
            self.assertEqual(cuda_vram_gb(device), 0.0)
            self.assertEqual(adaptive_batch_size(device, 5), 5)
        for gb, default, custom in ((4, 5, 5), (7.6, 10, 13), (15.6, 15, 21), (23.6, 20, 34), (32, 20, 34)):
            os.environ["VOICE_EXTRACT_VRAM_GB"] = str(gb)
            self.assertEqual(cuda_vram_gb("CUDAExecutionProvider"), gb)
            self.assertEqual(adaptive_batch_size("cuda", 5), default)
            self.assertEqual(adaptive_batch_size("cuda", 5, tier_8gb=13, tier_16gb=21, tier_24gb=34), custom)
        for scale, expected in (("0.01", 5), ("1.25", 25), ("8", 80), ("0", 20), ("-1", 20),
                                ("bad", 20), ("nan", 20), ("inf", 20)):
            os.environ["VOICE_EXTRACT_BATCH_SCALE"] = scale
            self.assertEqual(adaptive_batch_size("cuda", 5), expected)
        os.environ["VOICE_EXTRACT_BATCH_SCALE"] = "0.25"
        self.assertEqual(adaptive_batch_size("cpu", 8), 2)
        self.assertEqual(adaptive_batch_size("cpu", 0), 1)

        properties = Mock(side_effect=lambda i: SimpleNamespace(total_memory=(i + 1) * 1024 ** 3))
        cuda = SimpleNamespace(is_available=lambda: True, current_device=lambda: 2, get_device_properties=properties)
        with patch.object(self.torch, "cuda", cuda):
            for invalid in ("", "bad", "0", "-1", "nan", "inf"):
                os.environ["VOICE_EXTRACT_VRAM_GB"] = invalid
                self.assertEqual(cuda_vram_gb("CUDAExecutionProvider"), 3.0)
            del os.environ["VOICE_EXTRACT_VRAM_GB"]
            self.assertEqual(cuda_vram_gb("cuda:1"), 2.0)
            self.assertEqual(cuda_vram_gb("CUDA:1"), 2.0)
            self.assertEqual(cuda_vram_gb(" cuda:0 "), 1.0)
            self.assertEqual(cuda_vram_gb(_BatchDevice("cuda:0")), 1.0)
            self.assertEqual(cuda_vram_gb(_BatchDevice("cuda")), 3.0)
            properties.side_effect = RuntimeError("device unavailable")
            self.assertEqual(cuda_vram_gb(), 0.0)

    def test_gpu_residency_limit_is_lazy_and_follows_vram_unless_overridden(self):
        from extractor.model_pool import MODEL_POOL, ModelPool

        with patch("extractor.model_pool.cuda_vram_gb", side_effect=AssertionError("eager CUDA probe")):
            pool = ModelPool()
            fixed = ModelPool(max_gpu_models=8)
            self.assertEqual(fixed.max_gpu_models, 8)
        for gb, expected in ((4, 3), (7, 5), (12, 5), (14, 10), (24, 10)):
            os.environ["VOICE_EXTRACT_VRAM_GB"] = str(gb)
            self.assertEqual(MODEL_POOL.max_gpu_models, expected)
            self.assertEqual(pool.max_gpu_models, expected)
        del os.environ["VOICE_EXTRACT_VRAM_GB"]
        self.assertEqual(pool.max_gpu_models, 10)
        os.environ["VOICE_EXTRACT_GPU_MODEL_LIMIT"] = "6"
        self.assertEqual(pool.max_gpu_models, 6)
        self.assertEqual(fixed.max_gpu_models, 8)
        pool.max_gpu_models = 2
        self.assertEqual(pool.max_gpu_models, 2)

    def test_pool_clears_episode_limits_but_keeps_permanent_cpu_fallback(self):
        from extractor.model_pool import ModelPool, effective_device

        pool = ModelPool()
        raw = SimpleNamespace(device="cpu", _initialized_after_oom=True, feature_cache=SimpleNamespace(memory={"k": 1}),
                              _oom_batch_cap=2, _oom_budget_samples=32000, _oom_sample_budget=16000,
                              _oom_frame_budget=64, _uvr_batch_size=1, _oom_batch_reduced=True)
        raw.model = SimpleNamespace(**vars(raw))
        engine = pool.get("encoder", lambda: raw, device="cuda")
        self.assertEqual(effective_device(engine), "cpu")
        pool.clear_task_state()
        self.assertEqual(effective_device(engine), "cuda")
        self.assertEqual(effective_device(raw), "cpu")
        self.assertEqual(raw.feature_cache.memory, {})
        for attr in ("_oom_batch_cap", "_oom_budget_samples", "_oom_sample_budget", "_oom_frame_budget",
                     "_uvr_batch_size"):
            self.assertIsNone(getattr(raw, attr), attr)
            self.assertIsNone(getattr(raw.model, attr), attr)
        self.assertIs(raw._oom_batch_reduced, False)
        raw.device = "CUDAExecutionProvider"
        self.assertEqual(effective_device(raw), raw.device)
        raw._force_cpu_fallback = True
        pool.clear_task_state()
        self.assertEqual(effective_device(engine), "cpu")
        self.assertEqual(effective_device(raw), "cpu")

    def test_uvr_matches_single_windows_and_retries_without_losing_frames(self):
        infer = self.uvr_memory._uvr_inference
        spectrum = np.arange(2 * 3 * 29, dtype=np.float32).reshape(2, 3, 29) * (1 + 2j)
        calls, reductions = [], []
        limit = 4

        def predict(batch, aggressiveness):
            calls.append(len(batch))
            if len(batch) > limit:
                raise RuntimeError("CUDA out of memory")
            return batch[..., 2:-2] * np.arange(1, 7, dtype=np.float32)

        model = SimpleNamespace(offset=2, parameters=lambda: iter(()), eval=Mock(), predict=predict)
        device = _BatchDevice("cuda")
        for tta in (False, True):
            data = {"window_size": 10, "tta": tta}
            single = infer(spectrum, device, model, None, data, batch_size=1)
            calls.clear()
            packed = infer(spectrum, device, model, None, data, batch_size=4)
            self.assertEqual(calls, [4, 1, 4, 2] if tta else [4, 1])
            for actual, expected in zip(packed, single):
                np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
            weights = np.arange(29) % 6 + 1
            if tta:
                weights = (weights + (np.arange(29) + 3) % 6 + 1) * 0.5
            np.testing.assert_allclose(packed[0], np.abs(spectrum) * weights, rtol=1e-6)
            np.testing.assert_allclose(packed[1] * packed[2], spectrum, rtol=1e-6)

        limit = 1
        calls.clear()
        retried = infer(spectrum, device, model, None, data, batch_size=4, on_oom_batch=reductions.append)
        self.assertEqual(reductions, [2, 1])
        self.assertEqual(calls, [4, 2] + [1] * 11)
        np.testing.assert_allclose(retried[0], single[0], rtol=1e-6, atol=1e-7)
        calls.clear()
        for silent in (np.zeros_like(spectrum), spectrum[:, :, :0]):
            pred, mag, phase = infer(silent, device, model, None, data)
            np.testing.assert_array_equal(pred, np.abs(silent))
            self.assertTrue(np.isfinite(phase).all())
        self.assertFalse(calls)
        limit = 0
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            infer(spectrum, device, model, None, data, batch_size=1)

    def test_uvr_cpu_istft_reconstructs_stereo_in_double_precision(self):
        if not hasattr(cpu_torch, "istft"):
            self.skipTest("PyTorch CPU FFT is unavailable")
        n_fft, hop = 320, 80
        phase = np.arange(640) * 2 * np.pi / 37
        stereo = .25 * np.stack([np.sin(phase), np.cos(phase)])
        padded = np.pad(stereo, ((0, 0), (n_fft // 2, n_fft // 2)), mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft, axis=-1)[:, ::hop]
        spectrum = np.fft.rfft(frames * np.hanning(n_fft + 1)[:-1]).transpose(0, 2, 1)
        band = dict(n_fft=n_fft, hl=hop, sr=7350, crop_start=0, crop_stop=161, hpf_start=0)
        mp = SimpleNamespace(param=dict(band={1: band}, mid_side=False, mid_side_b2=False, reverse=False))
        uvr = self.uvr_memory
        with patch.dict(sys.modules, {"torch": cpu_torch}), patch.object(uvr, "torch", cpu_torch), \
                patch.object(uvr, "_HANN_WINDOWS", {}):
            result = uvr._cmb_spectrogram_to_wave(spectrum, mp, 0, None, SimpleNamespace())
            self.assertEqual(uvr._HANN_WINDOWS[n_fft].device.type, "cpu")
            self.assertEqual(uvr._HANN_WINDOWS[n_fft].dtype, cpu_torch.float64)
        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_allclose(result, stereo.T, rtol=0, atol=1e-12)

    def test_uvr_reuses_hann_window_skips_equal_rates_and_falls_back(self):
        uvr = self.uvr_memory
        band = dict(n_fft=8, hl=2, sr=7350, crop_start=0, crop_stop=5, hpf_start=0, hpf_stop=1,
                    lpf_start=4, lpf_stop=5)
        bands = {1: band, 2: band, 3: dict(band, sr=14700, hl=4)}
        mp = SimpleNamespace(param=dict(band=bands, mid_side=False, mid_side_b2=False, reverse=False))
        spectrum = np.ones((2, 15, 3), dtype=np.complex128) * (1 + 2j)
        librosa = SimpleNamespace(resample=Mock(side_effect=lambda wave, **kw: np.repeat(wave, 2, axis=1)))

        def reconstruct(spec, hop):
            return np.repeat(spec[:, :1, 0].real, hop * 2, axis=1).view(_BatchTensor)

        legacy = SimpleNamespace(spectrogram_to_wave=Mock(side_effect=lambda spec, hop, *flags: reconstruct(spec, hop)))
        hann = Mock(return_value=object())
        istft = Mock(side_effect=lambda spec, **kw: reconstruct(spec, kw["hop_length"]))
        with patch.dict(sys.modules, {"librosa": librosa}), patch.object(uvr, "_HANN_WINDOWS", {}):
            expected = uvr._cmb_spectrogram_to_wave(spectrum, mp, 0, None, legacy)
            self.assertEqual(legacy.spectrogram_to_wave.call_count, 3)
            librosa.resample.assert_called_once()
            self.assertEqual(librosa.resample.call_args.kwargs, dict(orig_sr=7350, target_sr=14700, res_type="scipy"))
            legacy.spectrogram_to_wave.reset_mock()
            with patch.object(self.torch, "hann_window", hann, create=True), \
                    patch.object(self.torch, "istft", istft, create=True):
                actual = uvr._cmb_spectrogram_to_wave(spectrum, mp, 0, None, legacy)
                np.testing.assert_array_equal(actual, expected)
                legacy.spectrogram_to_wave.assert_not_called()
                hann.assert_called_once_with(8, dtype=self.torch.float64, device="cpu")
                self.assertEqual(istft.call_count, 3)
                for call, hop in zip(istft.call_args_list, (2, 2, 4)):
                    self.assertTrue(call.args[0].flags.c_contiguous)
                    self.assertEqual(call.args[0].dtype, np.complex128)
                    self.assertEqual(call.kwargs, dict(n_fft=8, hop_length=hop, window=hann.return_value))
                mp.param["band"] = {1: band}
                istft.side_effect = RuntimeError("FFT unavailable")
                with self.assertLogs(uvr.LOGGER, level="WARNING"):
                    result = uvr._cmb_spectrogram_to_wave(spectrum, mp, 0, None, legacy)
                np.testing.assert_array_equal(result, np.ones((4, 2)))
                legacy.spectrogram_to_wave.assert_called_once()
                istft.reset_mock()
                for flag in ("mid_side", "mid_side_b2", "reverse"):
                    mp.param[flag] = True
                    uvr._cmb_spectrogram_to_wave(spectrum, mp, 0, None, legacy)
                    self.assertEqual(legacy.spectrogram_to_wave.call_args.args[2:],
                                     tuple(name == flag for name in ("mid_side", "mid_side_b2", "reverse")))
                    mp.param[flag] = False
                istft.assert_not_called()

    def test_whisper_and_overlap_use_actual_device_and_respect_graph_shape(self):
        from extractor import whisper_backend

        detector = self.filters.OverlapDetector
        session = Mock()
        session.get_providers.return_value = ["CUDAExecutionProvider"]
        session.get_inputs.return_value = [SimpleNamespace(shape=[None, 1, 160000])]
        backend = whisper_backend.FasterWhisperBackend
        with patch.object(whisper_backend, "converted_model", return_value=ROOT), patch.object(backend, "_load_model"), \
                patch.object(self.ort, "InferenceSession", return_value=session, create=True):
            for gb, expected in (("4", 16), ("8", 32), ("16", 48), ("24", 64)):
                os.environ["VOICE_EXTRACT_VRAM_GB"] = gb
                self.assertEqual(backend(ROOT, "cuda").batch_size, expected)
                self.assertEqual(detector().batch_size, expected)
            self.assertEqual(detector(batch_size=7).batch_size, 7)
            session.get_providers.return_value = ["CPUExecutionProvider"]
            self.assertEqual(detector().batch_size, 16)
            session.get_providers.return_value = ["CUDAExecutionProvider"]
            session.get_inputs.return_value[0].shape[0] = 1
            self.assertEqual(detector(batch_size=7).batch_size, 1)

    def test_overlap_caps_actual_tail_for_one_task_and_recovers_after_a_single_oom(self):
        from extractor.model_pool import ModelPool

        session = _BatchOrtSession()
        calls = []
        limit = 1

        def run(_, inputs):
            rows = inputs["x"][:, 0, 0]
            calls.append((detector.device, len(rows)))
            self.assertEqual(session.providers[0], detector.device.upper() + "ExecutionProvider")
            if detector.device == "cuda" and (len(rows) > limit or rows[0] == 1):
                raise RuntimeError("CUDA out of memory")
            return [np.stack((rows, np.zeros_like(rows)), axis=-1)[:, None, :]]

        session.run = run
        with patch.object(self.ort, "InferenceSession", return_value=session, create=True):
            detector = self.filters.OverlapDetector(batch_size=64)
        detector.SAMPLE_RATE = detector.WINDOW_SAMPLES = 1
        pool = ModelPool()
        pool.get("overlap", lambda: detector, device="cuda")
        waveform = np.arange(3, dtype=np.float32)
        plans = [(i, i + 1) for i in range(3)]
        with pool.lease("overlap", "cuda"):
            result = list(detector._infer_windows(waveform, plans))
        self.assertEqual([plan for plan, _ in result], plans)
        np.testing.assert_allclose([p[0, 0] for _, p in result], 1 / (1 + np.exp(-waveform)))
        self.assertEqual(calls, [("cuda", 3), ("cuda", 1), ("cuda", 1), ("cpu", 1), ("cuda", 1)])
        self.assertEqual((detector.batch_size, detector._oom_batch_cap), (64, 1))
        self.assertNotIn("overlap", pool._cpu_pinned)
        self.assertFalse(detector._force_cpu_fallback)
        pool.clear_task_state()
        limit = 3
        self.assertIsNone(detector._oom_batch_cap)
        self.assertEqual(len(list(detector._infer_windows(waveform, plans))), 3)
        self.assertEqual(calls[-1], ("cuda", 3))
        session.fail_restore = True
        cpu = _BatchOrtSession(["CPUExecutionProvider"])
        with patch.object(self.ort, "InferenceSession", return_value=cpu, create=True), pool.lease("overlap", "cuda"):
            self.assertEqual(len(list(detector._infer_windows(waveform, plans[1:2]))), 1)
        self.assertIsNone(session.providers)
        self.assertIs(detector.session, cpu)
        self.assertEqual((detector.device, cpu.providers), ("cpu", ["CPUExecutionProvider"]))
        self.assertIn("overlap", pool._cpu_pinned)

    def test_whisper_vulkan_reuses_process_until_idle_eviction_then_restarts(self):
        from extractor.model_pool import ModelPool, resource_key

        pool = ModelPool()
        self.addCleanup(pool.clear)
        runtime, model = ROOT / "whisper-server.exe", ROOT / "ggml-test.bin"
        key = resource_key("whisper-vulkan", runtime, model)
        server = whisper_vulkan.WhisperVulkanServer(model, runtime)
        backend = pool.get(key, lambda: server)
        first, second = Mock(), Mock()
        first.poll.return_value = second.poll.return_value = None
        samples = np.zeros(1600, dtype=np.float32)
        with patch.object(whisper_vulkan, "socket") as sockets, \
                patch.object(whisper_vulkan.subprocess, "Popen", side_effect=[first, second]) as start, \
                patch.object(server, "_wait_ready"), \
                patch.object(server, "_inference", return_value=("你好", "zh", [])), \
                patch.object(server, "_stop_process", wraps=server._stop_process) as stop:
            sockets.socket.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 12345)
            backend.transcribe_pcm(samples)
            with pool.lease(key, "cpu"):
                pool.evict_all_gpu()
            pool.evict_all_gpu(exclude=key)
            backend.transcribe_pcm(samples)
            start.assert_called_once()
            stop.assert_not_called()

            pool.evict_all_gpu()
            first.terminate.assert_called_once_with()
            first.wait.assert_called_once()
            self.assertIsNone(server._process)
            self.assertFalse(server._closed.is_set())
            self.assertFalse(server.release_vram())

            self.assertEqual(backend.transcribe_pcm(samples)[0], "你好")
            self.assertEqual(start.call_count, 2)
            self.assertIs(server._process, second)
            second.poll.return_value = 0
            self.assertFalse(server.release_vram())
            stop.assert_called_once_with()

    def test_whisper_initial_oom_evicts_only_inactive_models_before_retrying_cuda(self):
        from extractor import whisper_backend
        from extractor.model_pool import ModelPool

        pool = ModelPool()
        events = []
        for key in ("active", "idle"):
            raw = SimpleNamespace(device="cuda")

            def move(device, model=raw, name=key):
                events.append((name, device))
                model.device = device

            raw.to_device = move
            pool.get(key, lambda: raw, device="cuda")

        def load(device):
            events.append(("load", device))
            if len(events) == 1:
                raise RuntimeError("CUDA out of memory")
            return object()

        with patch.object(whisper_backend, "MODEL_POOL", pool), \
                patch.object(whisper_backend, "converted_model", return_value=ROOT), \
                patch.object(whisper_backend.FasterWhisperBackend, "_load_model", side_effect=load), \
                pool.lease("active", "cuda"):
            pipe = whisper_backend.whisper_backend(Path(__file__), "cuda")
        self.assertEqual(events, [("load", "cuda"), ("idle", "cpu"), ("load", "cuda")])
        self.assertEqual((pipe.device, pipe.batch_size), ("cuda", 64))
        self.assertNotIn(pipe._key, pool._cpu_pinned)

    def test_whisper_reloads_at_the_gpu_tier_and_keeps_reductions_until_task_end(self):
        from extractor import whisper_backend
        from extractor.model_pool import ModelPool

        cls = whisper_backend.FasterWhisperBackend
        pool = ModelPool()
        with patch.object(whisper_backend, "MODEL_POOL", pool), \
                patch.object(whisper_backend, "converted_model", return_value=ROOT), \
                patch.object(cls, "_load_model", side_effect=[
                    RuntimeError("CUDA out of memory"), MemoryError(), object(), Mock()]) as load:
            backend = cls(ROOT, "cuda")
            self.assertEqual([call.args[0] for call in load.call_args_list], ["cuda", "cuda", "cpu"])
            self.assertEqual((backend.device, backend.batch_size), ("cpu", 16))
            pool.get("whisper", lambda: backend, device="cuda")
            self.assertIn("whisper", pool._cpu_pinned)
            pool.clear_task_state()
            self.assertTrue(backend.to_device("cuda"))
            self.assertEqual(backend.batch_size, 64)
            expected = [{"text": str(i)} for i in range(4)]
            backend._batch = Mock(side_effect=[RuntimeError("CUDA out of memory"), expected[:2], expected[2:]])
            self.assertEqual(backend.recognize_many([_wave(i) for i in range(4)], language="en"), expected)
            self.assertEqual([call.kwargs["batch_size"] for call in backend._batch.call_args_list], [4, 2, 2])
            self.assertTrue(backend._oom_batch_reduced)
            self.assertTrue(backend.to_device("cpu"))
            self.assertTrue(backend.to_device("cuda"))
            self.assertEqual(backend.batch_size, 2)
            pool.clear_task_state()
            self.assertFalse(backend._oom_batch_reduced)
            self.assertEqual(backend.batch_size, 64)

    def test_whisper_evicts_other_models_only_below_14_gib_on_cuda(self):
        from extractor import whisper_backend

        for device, gb, evict in (("cuda", 13.9, True), ("cuda", 14, False), ("cuda", 24, False), ("cpu", 8, False)):
            with self.subTest(device=device, gb=gb), patch.object(whisper_backend, "MODEL_POOL") as pool:
                os.environ["VOICE_EXTRACT_VRAM_GB"] = str(gb)
                whisper_backend.whisper_backend(Path(__file__), device)
                if evict:
                    pool.evict_all_gpu.assert_called_once_with(exclude=pool.get.call_args.args[0])
                else:
                    pool.evict_all_gpu.assert_not_called()

    def test_singing_limits_audio_seconds_and_remembers_oom_in_the_same_scan(self):
        cls = self.filters.SingingDetector
        detector = cls.__new__(cls)
        detector.device = _BatchDevice("cuda")
        detector._disable_cudnn = False
        detector._oom_budget_samples = None
        detector.SAMPLE_RATE = 8
        detector._metrics = lambda scores: [self.filters._EMPTY_SCORES] * len(scores)
        detector.model = _BatchLimit(128)
        wave = _wave(1, detector.SAMPLE_RATE * 10)
        for gb, short, long in (("4", 12, 4), ("24", 128, 64)):
            os.environ["VOICE_EXTRACT_VRAM_GB"] = gb
            spans = [TimeSpan(0, 4)] * (short + 1) + [TimeSpan(0, 10)] * (long + 1)
            detector.model.calls.clear()
            detector._score_views([(wave, spans)])
            self.assertEqual(detector.model.calls, [long, 1, short, 1])
        os.environ["VOICE_EXTRACT_VRAM_GB"] = "4"
        detector.model = _BatchLimit(6 * 4 * detector.SAMPLE_RATE, measure=np.size)
        spans = [TimeSpan(0, 2)] * 13 + [TimeSpan(0, 4)] * 28
        scores, = detector._score_views([(wave, spans)])
        self.assertEqual(len(scores), len(spans))
        self.assertEqual(detector.model.calls, [12, 6, 6, 6, 6, 4, 12, 1])
        self.assertEqual(detector._oom_budget_samples, 6 * 4 * detector.SAMPLE_RATE)
        detector._score_views([(wave, [TimeSpan(0, 4)] * 7)])
        self.assertEqual(detector.model.calls[-2:], [6, 1])
        detector._oom_budget_samples = None
        detector.model = _BatchLimit(4)
        rows = np.arange(64, dtype=np.float32)[:, None].view(_BatchTensor)
        np.testing.assert_array_equal(detector._scores(rows), rows)
        self.assertEqual(detector.model.calls, [64, 32, 16, 8] + [4] * 16)
        detector.model = Mock()
        detector.cpu_fallback()
        self.assertIsNone(detector._oom_budget_samples)

    def test_cached_speaker_defaults_follow_device_and_explicit_batches(self):
        from extractor.embedding_reuse import cached_batch

        seen = []

        @cached_batch
        def encode(owner, waves, batch_size=None, progress=None):
            seen.append((batch_size, [wave.numel() for wave in waves]))
            return self.torch.stack([wave[:1] for wave in waves])

        waves = [_wave(1), _wave(2, 16000), _wave(1)]
        owner = SimpleNamespace(feature_version="test", feature_cache=SimpleNamespace(
            get_many=lambda keys: {}, put_many=Mock()))
        np.testing.assert_array_equal(encode(owner, waves).ravel(), [1, 2, 1])
        self.assertEqual(seen, [(None, [16000]), (None, [8000])])
        owner.feature_cache = None
        encode(owner, waves, batch_size=1)
        self.assertEqual(seen[-1][0], 1)

        for cls, cpu, gpu in ((self.speaker.SpeakerVerifier, 48, 256), (self.speaker.CAMPlusVerifier, 64, 256),
                              (self.speaker.WavLMSpeakerVerifier, 16, 64), (self.speaker.WeSpeakerVerifier, 64, 256)):
            verifier = cls.__new__(cls)
            verifier.device = "CUDAExecutionProvider" if cls is self.speaker.WeSpeakerVerifier else _BatchDevice("cuda")
            self.assertEqual(verifier._default_batch_size(), gpu)
            verifier.device = _BatchDevice("cpu")
            self.assertEqual(verifier._default_batch_size(), cpu)

    def test_fbank_oom_preserves_frame_groups_output_order_and_progress(self):
        os.environ["VOICE_EXTRACT_VRAM_GB"] = "4"
        cls = self.speaker.SpeakerVerifier
        owner = cls.__new__(cls)
        owner.device = _BatchDevice("cuda")
        limit = _BatchLimit(3 * 40, measure=np.size)
        done = []

        def checked(model, owner, device, label, inputs, **kwargs):
            return limit(inputs[0]), device

        def embed(waves, batch_size=None):
            return self.speaker._embed_fbank_batches(
                object(), owner.device, waves, lambda w: w[:w.numel() // 4000, None],
                batch_size, lambda n, total: done.append(n), owner=owner)

        lengths = [8000] * 49 + [80000] * 7 + [160000] * 6
        waves = [_wave(i, n) for i, n in enumerate(lengths)]
        with patch.object(self.speaker, "_checked_torch_batch", checked):
            np.testing.assert_array_equal(embed(waves).ravel(), np.arange(len(waves)))
            self.assertEqual(limit.calls, [6, 3, 3, 6, 1, 48, 1])
            self.assertEqual(done, [3, 6, 12, 13, 61, 62])
            self.assertEqual(owner._oom_frame_budget, 3 * 40)
            limit.calls.clear()
            embed(waves[-4:])
            embed(waves[:2], batch_size=1)
            self.assertEqual(limit.calls, [3, 1, 1, 1])

    def test_wavlm_limits_long_sentences_and_retries_only_the_failed_batch(self):
        cls = self.speaker.WavLMSpeakerVerifier
        verifier = cls.__new__(cls)
        verifier.model, verifier.device = _BatchModel(), _BatchDevice("cuda")
        verifier.feature_extractor = lambda waves, **kw: {
            "input_values": np.stack(waves).view(_BatchTensor)}
        limit = _BatchLimit(9 * 160000, measure=np.size)
        lengths = [8000] * 65 + [80000] * 19 + [160000] * 20
        waves = [_wave(i, n) for i, n in enumerate(lengths)]

        def checked(model, owner, device, label, inputs, **kwargs):
            return limit(inputs[0]), device

        with patch.object(self.speaker, "_checked_torch_batch", checked):
            results = verifier._embeddings_from_waveforms(waves)
            np.testing.assert_array_equal(results.ravel(), np.arange(len(waves)))
            self.assertEqual(limit.calls, [19, 9, 9, 2, 18, 1, 64, 1])
            self.assertEqual(verifier._oom_sample_budget, 9 * 160000)
            limit.limit = 20 * 160000
            verifier._embeddings_from_waveforms(waves[-20:], batch_size=20)
            self.assertEqual(limit.calls[-1], 20)
            mixed = verifier._embeddings_from_waveforms([_wave(1), _wave(2, 16000), _wave(3)])
            np.testing.assert_array_equal(mixed.ravel(), [1, 2, 3])
            self.assertEqual(limit.calls[-2:], [1, 2])
            limit.limit = 0
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                verifier._embedding_from_waveform(waves[0])
            self.assertEqual(verifier.device.type, "cuda")

    def test_torch_speakers_restore_device_and_dtype_after_one_oversized_row(self):
        from extractor.model_pool import ModelPool

        waves = [_wave(0), _wave(1, 16000), _wave(2)]
        for cls in (self.speaker.SpeakerVerifier, self.speaker.CAMPlusVerifier, self.speaker.WavLMSpeakerVerifier):
            pool = ModelPool()
            raw = cls.__new__(cls)
            raw.model = _BatchModel()
            raw.device = raw.model.device
            raw.feature_extractor = lambda waves, **kw: {"input_values": np.stack(waves).view(_BatchTensor)}
            calls = []

            def checked(model, owner, device, label, inputs, **kwargs):
                self.assertEqual(str(device), str(model.device))
                self.assertEqual(str(device), str(owner.device))
                calls.append((str(device), len(inputs[0])))
                if device.type == "cuda" and inputs[0].shape[1] > 8000:
                    raise RuntimeError("CUDA out of memory")
                return inputs[0].reshape(len(inputs[0]), -1)[:, :1], device

            def fbank(wave, *args):
                return wave[:, None]

            engine = pool.get("speaker", lambda: raw, device="cuda")
            with self.subTest(encoder=cls.__name__), patch.object(self.speaker, "_checked_torch_batch", checked), \
                    patch.object(self.speaker, "shared_fbank", fbank), \
                    patch.object(self.speaker, "shared_fbank_centered", fbank):
                np.testing.assert_array_equal(engine._embeddings_from_waveforms(waves).ravel(), [0, 1, 2])
                engine._embedding_from_waveform(waves[0])
                self.assertEqual(calls, [("cuda:1", 1), ("cpu", 1), ("cuda:1", 2), ("cuda:1", 1)])
                self.assertEqual(raw.model.moves, [("cpu", np.float32), ("cuda:1", np.float16)])
                self.assertNotIn("speaker", pool._cpu_pinned)
                self.assertFalse(getattr(raw, "_force_cpu_fallback", False))
                raw.model.fail_restore = True
                engine._embedding_from_waveform(waves[1])
                self.assertIn("speaker", pool._cpu_pinned)
                self.assertEqual((str(raw.device), str(raw.model.device), raw.model.dtype), ("cpu", "cpu", np.float32))
                engine._embedding_from_waveform(waves[0])
                self.assertEqual(calls[-1], ("cpu", 1))

    def test_uncaught_oom_still_pins_the_engine_for_the_task(self):
        from extractor.model_pool import ModelPool

        pool = ModelPool()
        raw = SimpleNamespace(device="cuda", run=Mock(side_effect=[RuntimeError("CUDA out of memory"), 1, 2]))
        raw.to_device = lambda device: setattr(raw, "device", device)
        engine = pool.get("unbatched", lambda: raw, device="cuda")
        self.assertEqual(engine.run(), 1)
        self.assertIn("unbatched", pool._cpu_pinned)
        self.assertEqual(engine.run(), 2)
        self.assertEqual(raw.device, "cpu")

    def test_wespeaker_single_oom_restores_onnx_before_shorter_windows(self):
        from extractor.model_pool import ModelPool

        cls = self.speaker.WeSpeakerVerifier
        raw = cls.__new__(cls)
        raw.session = _BatchOrtSession()
        raw.device = raw._primary_provider()
        raw._fbank = lambda wave: wave[:wave.numel() // 4000, None]
        calls = []

        def checked(batch):
            calls.append((raw._primary_provider(), len(batch)))
            if raw._primary_provider() == "CUDAExecutionProvider" and batch.shape[1] > 2:
                raise RuntimeError("CUDA out of memory")
            return batch[:, 0, :]

        raw._checked_window_batch = checked
        pool = ModelPool()
        engine = pool.get("we", lambda: raw, device="cuda")
        waves = [_wave(0), _wave(1, 16000), _wave(2)]
        vectors, _ = engine._window_embeddings_uncached(waves)
        np.testing.assert_array_equal(vectors.ravel(), [0, 1, 2])
        engine._window_embeddings_uncached(waves[:1])
        self.assertEqual(calls, [("CUDAExecutionProvider", 1), ("CPUExecutionProvider", 1),
                                 ("CUDAExecutionProvider", 2), ("CUDAExecutionProvider", 1)])
        self.assertEqual(raw.device, "CUDAExecutionProvider")
        self.assertNotIn("we", pool._cpu_pinned)

    def test_wespeaker_rebuilds_cpu_session_after_cuda_oom_across_episodes(self):
        from extractor.model_pool import ModelPool, effective_device

        model = ROOT / "test-wespeaker.onnx"

        def create_session(path, *, sess_options, providers):
            session = _BatchOrtSession(providers)
            session.fail_restore = True
            session.failed_providers = cleared
            return session

        def checked(batch):
            if raw._primary_provider() == "CUDAExecutionProvider":
                raise RuntimeError("CUDA out of memory")
            self.assertEqual(raw._primary_provider(), "CPUExecutionProvider")
            return batch[:, 0, :]

        for cleared in (None, []):
            with self.subTest(cleared=cleared), patch.object(
                    self.ort, "InferenceSession", side_effect=create_session, create=True) as create:
                with patch.object(self.speaker, "WESPEAKER_MODEL", model), patch.object(self.speaker, "configure_cache"):
                    raw = self.speaker.WeSpeakerVerifier()
                options = create.call_args.kwargs["sess_options"]
                raw._fbank = lambda wave: wave[:2, None]
                raw._checked_window_batch = checked
                pool = ModelPool()
                engine = pool.get("we", lambda: raw, device="cuda")
                for episode in range(2):
                    if episode:
                        pool.clear_task_state()
                    self.assertEqual(effective_device(engine), "cuda")
                    previous = raw.session
                    vectors, _ = engine._window_embeddings_uncached([_wave(3)])
                    np.testing.assert_array_equal(vectors.ravel(), [3])
                    self.assertIn("CUDAExecutionProvider", previous.moves)
                    self.assertIs(previous.get_providers(), cleared)
                    self.assertIsNot(raw.session, previous)
                    create.assert_called_with(str(model), sess_options=options, providers=["CPUExecutionProvider"])
                    self.assertIs(create.call_args.kwargs["sess_options"], options)
                    self.assertFalse(raw._force_cpu_fallback)
                    self.assertEqual(effective_device(engine), "cpu")
                    self.assertEqual(engine._primary_provider(), "CPUExecutionProvider")
                    self.assertEqual(raw.session.moves, [])

    def test_wespeaker_and_pooled_anime_retry_on_cuda_before_cpu_fallback(self):
        from extractor.model_pool import ModelPool
        from extractor.nextgen.pyramid_batching import anime_batch

        waves = [_wave(i) for i in range(5)]
        cls = self.speaker.WeSpeakerVerifier
        verifier = cls.__new__(cls)
        verifier.device = "CUDAExecutionProvider"
        verifier._primary_provider = lambda: verifier.device
        verifier._fbank = lambda wave: wave[:wave.numel() // 4000, None]
        verifier._checked_window_batch = _BatchLimit(2 * 6, measure=np.size)
        mixed = waves + [_wave(i, 24000) for i in range(5, 10)]
        vectors, ranges = verifier._window_embeddings_uncached(mixed)
        np.testing.assert_array_equal(vectors.ravel(), np.arange(len(mixed)))
        self.assertEqual(ranges, [(i, i + 1) for i in range(len(mixed))])
        self.assertEqual(verifier._checked_window_batch.calls, [5, 2, 2, 1, 5])
        self.assertEqual(verifier._oom_frame_budget, 2 * 6)

        limit = _BatchLimit(2)
        eye = np.eye(192, dtype=np.float32)
        raw = SimpleNamespace(
            device="CUDAExecutionProvider", feature_version="anime",
            feature_cache=SimpleNamespace(memory={}, get_many=lambda keys: {}, put_many=Mock()),
            run_features=lambda batch: eye[limit(batch).ravel().astype(int)],
            cpu_fallback=Mock(side_effect=AssertionError("Unexpected CPU fallback")),
        )
        raw.to_device = lambda device: setattr(raw, "device", device.upper() + "ExecutionProvider")
        pool = ModelPool()
        encoder = pool.get("anime", lambda: raw, device="cuda")
        frontend = SimpleNamespace(speechbrain_compatible_fbank=verifier._fbank, InsufficientSpeech=ValueError)
        with patch.dict(sys.modules, {"extractor.nextgen.anime_embedding": frontend}):
            pairs = anime_batch([encoder], waves)
            self.assertEqual(limit.calls, [5, 2, 2, 1])
            self.assertEqual(raw._oom_frame_budget, 4)
            np.testing.assert_array_equal([pair[0] for pair in pairs], eye[:5])
            raw.cpu_fallback.assert_not_called()
            pool.evict_all_gpu()
            self.assertEqual(raw.device, "CPUExecutionProvider")
            limit.limit = 192
            limit.calls.clear()
            pairs = anime_batch([encoder], waves)
            self.assertEqual(raw.device, "CUDAExecutionProvider")
            self.assertEqual(limit.calls, [2, 2, 1])
            np.testing.assert_array_equal([pair[0] for pair in pairs], eye[:5])
            pool.clear_task_state()
            self.assertIsNone(raw._oom_frame_budget)
            limit.calls.clear()
            pairs = anime_batch([encoder], [_wave(i) for i in range(192)])
            self.assertEqual(limit.calls, [192])
            np.testing.assert_array_equal([pair[0] for pair in pairs], eye)
            limit.limit = 12
            limit.measure = np.size
            limit.calls.clear()
            pairs = anime_batch([encoder], mixed)
            self.assertEqual(limit.calls, [5, 2, 2, 1, 5])
            self.assertEqual(raw._oom_frame_budget, 12)
            np.testing.assert_array_equal([pair[0] for pair in pairs], eye[:10])
            limit.limit = 0
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                anime_batch([raw], waves[:1])
            limit.limit = 4
            raw.run_features_cpu = Mock(return_value=eye[[1]])
            limit.calls.clear()
            pairs = anime_batch([encoder], [waves[0], _wave(1, 24000), waves[2]])
            np.testing.assert_array_equal([pair[0] for pair in pairs], eye[:3])
            self.assertEqual(limit.calls, [1, 2])
            self.assertEqual(raw.run_features_cpu.call_args.args[0].shape, (1, 6, 1))
            self.assertEqual(len(raw.feature_cache.put_many.call_args.args[0]), 3)
            self.assertNotIn("anime", pool._cpu_pinned)
            self.assertEqual(raw.device, "CUDAExecutionProvider")
            self.assertFalse(getattr(raw, "_force_cpu_fallback", False))
            raw.cpu_fallback.assert_not_called()

    def test_prefetch_clusters_variable_lengths_and_preserves_scalar_padding(self):
        from extractor.nextgen.cluster_runtime import ClusterAnalyzer

        batches = []

        def embed(waves, batch_size):
            batches.append((batch_size, [w.numel() for w in waves]))
            return np.array([[w[0]] for w in waves]).view(Samples)

        encoder = SimpleNamespace(_supports_variable_wave_batch=True, _default_batch_size=lambda: 96,
                                  _embeddings_from_waveforms=embed, device="cuda")
        missing = [(i, _wave(i, (8000, 28800, 6400)[i % 3])) for i in range(401)]
        expected = {key: key for key, _ in missing}
        vectors = ClusterAnalyzer._prefetch_vectors(encoder, missing)
        self.assertEqual({key: int(v[0]) for key, v in vectors.items()}, expected)
        self.assertEqual([(size, len(lengths)) for size, lengths in batches], [(None, 384), (None, 17)])
        self.assertEqual([n for _, lengths in batches for n in lengths],
                         sorted((w.numel() for _, w in missing), reverse=True))
        batches.clear()
        encoder._supports_variable_wave_batch = False
        vectors = ClusterAnalyzer._prefetch_vectors(encoder, missing)
        self.assertEqual({key: int(v[0]) for key, v in vectors.items()}, expected)
        self.assertTrue(all(size is None and len(lengths) <= 96 for size, lengths in batches))
        self.assertEqual(batches[0][1][0], 28800)
        for _, lengths in batches:
            self.assertEqual(len({max(8000, n) for n in lengths}), 1)
        del encoder._default_batch_size
        ClusterAnalyzer._prefetch_vectors(encoder, missing[:1])
        self.assertEqual(batches[-1][0], 96)
        ClusterAnalyzer._prefetch_vectors(encoder, missing[:1], batch_size=3)
        self.assertEqual(batches[-1][0], 3)

    def test_temporal_prefetch_batches_whole_meso_and_micro_with_raw_and_tertiary(self):
        from extractor.nextgen.feature_pyramid import pyramid_spans
        from extractor.nextgen.temporal_prefetch import prefetch_temporal_windows

        turns = [SimpleNamespace(index=i, start=3 * i, end=3 * i + 2.5) for i in range(4)]
        analyzer = SimpleNamespace(encoders=(object(),), _prefetch_vectors=Mock(), prefetch=Mock(),
                                   waveform=object(), raw_waveform=object(), embed=Mock(return_value=(1, 2)),
                                   scores=Mock(return_value=((.1, .1), None)), anime_scores=Mock(return_value=None))
        miner = SimpleNamespace(
            analyzer=analyzer, turns=turns, competitors=[object()], _eligible=lambda turn: turn.index != 2,
            previous=[SimpleNamespace(membership=[False, True, False, False])], quality_cache={},
            profile=SimpleNamespace(primary_reference_floor=.6, secondary_reference_floor=.6))
        expected = []
        for turn in (turns[0], turns[3]):
            expected.append((turn.start, turn.end))
            levels = dict(pyramid_spans(turn.start, turn.end))
            expected.extend(levels["micro"])
            expected.extend(levels["meso"])
        with patch("extractor.nextgen.quality_fusion.measure_quality", return_value={"high_band_loss": .2}):
            prefetch_temporal_windows(miner)
        analyzer.prefetch.assert_called_once()
        args, kwargs = analyzer.prefetch.call_args
        self.assertCountEqual(args[0], expected)
        self.assertCountEqual(kwargs["raw_spans"], expected)
        analyzer.embed.assert_not_called()
        self.assertTrue(kwargs["tertiary_filter"](0, 2.5))
        self.assertFalse(kwargs["tertiary_filter"](0, .5))
        analyzer.embed.assert_called_once_with(0, .5)

    def test_prefetch_releases_cuda_only_between_torch_and_missing_anime(self):
        from extractor.nextgen.cluster_runtime import ClusterAnalyzer
        from extractor.nextgen import pyramid_batching

        analyzer = ClusterAnalyzer.__new__(ClusterAnalyzer)
        analyzer.source_hash, analyzer.raw_hash = "stem", "raw"
        analyzer.model_hash, analyzer.anime_hash, analyzer.tertiary_hash = "dual", "anime", "wavlm"
        analyzer.waveform = analyzer.raw_waveform = _wave(1, 32000)
        analyzer.encoders = (object(), object())
        analyzer.anime_encoders, analyzer.tertiary = (object(), object()), object()
        caches = [embedding_cache.EmbeddingCache(ROOT, enabled=False) for _ in range(4)]
        analyzer.cache, analyzer.raw_cache, analyzer.anime_cache, analyzer.tertiary_cache = caches
        for cache in caches:
            cache.put_many = Mock(wraps=cache.put_many)
        vector = np.ones(2, dtype=np.float32)
        analyzer._prefetch_vectors = Mock(side_effect=lambda encoder, missing, **kw: {
            key: vector for key, _ in missing})
        cuda = SimpleNamespace(is_available=lambda: True, empty_cache=Mock())
        spans = [(0, 1), (1, 2)]

        def prefetch():
            analyzer.prefetch(spans, raw_spans=spans, tertiary_filter=lambda a, b: True)

        with patch.object(self.torch, "cuda", cuda), patch.object(
                pyramid_batching, "anime_batch", return_value=[(vector, vector)] * len(spans)) as anime:
            prefetch()
            cuda.empty_cache.assert_called_once_with()
            self.assertEqual(analyzer._prefetch_vectors.call_count, 5)
            anime.assert_called_once()
            for cache in caches:
                cache.put_many.assert_called_once()
                cache.put_many.reset_mock()
            cuda.empty_cache.reset_mock()
            analyzer._prefetch_vectors.reset_mock()
            anime.reset_mock()
            prefetch()
            cuda.empty_cache.assert_not_called()
            analyzer._prefetch_vectors.assert_not_called()
            anime.assert_not_called()
            for cache in caches:
                cache.put_many.assert_not_called()
            analyzer.anime_cache.memory.clear()
            prefetch()
            anime.assert_called_once()
            cuda.empty_cache.assert_not_called()
            analyzer._prefetch_vectors.assert_not_called()
            analyzer.cache.memory.clear()
            prefetch()
            self.assertEqual(analyzer._prefetch_vectors.call_count, 2)
            cuda.empty_cache.assert_not_called()

    def test_local_identity_batches_follow_device_and_explicit_scalar_requests(self):
        local = self.local_identity_classifier
        calls = []

        def processor(waves, **kwargs):
            calls.append(len(waves))
            return SimpleNamespace(input_values=np.array([[w[0]] for w in waves]).view(_BatchTensor))

        def wavlm(values, **kwargs):
            frames = SimpleNamespace(mean=lambda dim: values, max=lambda dim: SimpleNamespace(values=values),
                                     std=lambda dim: values * 0)
            return SimpleNamespace(last_hidden_state=frames)

        encoder = SimpleNamespace(config=SimpleNamespace(use_weighted_layer_sum=False),
                                  wavlm=wavlm, projector=lambda x: x, tdnn=[])
        classifier = Mock(side_effect=lambda pooled: pooled[:, :1])
        models = (encoder, processor, classifier, 0.0, "cuda")
        waves = [_wave(i) for i in range(130)]
        for gb, expected in (("4", [32, 32, 32, 32, 2]), ("24", [128, 2])):
            os.environ["VOICE_EXTRACT_VRAM_GB"] = gb
            calls.clear()
            pooled = local.pooled_features_batch(encoder, processor, "cuda", waves, batch_size=None)
            np.testing.assert_array_equal(pooled[:, 0], np.arange(130))
            self.assertEqual(calls, expected)
            calls.clear()
            self.assertEqual(local.score_windows(models, waves), list(range(130)))
            self.assertEqual(calls, expected)
        calls.clear()
        self.assertEqual(local.score_windows(models, waves[:3], batch_size=1), [0, 1, 2])
        self.assertEqual(calls, [1, 1, 1])
        encoder.to = Mock()
        with patch.object(local, "cuda_with_fp32_retry", side_effect=RuntimeError("CUDA error")) as gpu:
            self.assertEqual(local.score_windows(models, waves[:2]), [0, 1])
            self.assertEqual(local.score_windows(models, waves[:1]), [0])
            gpu.assert_called_once()
        self.assertTrue(encoder._local_force_cpu_fallback)
        encoder.to.assert_called_once_with("cpu", dtype=self.torch.float32)

    def test_local_identity_shares_wavlm_without_pinning_it_after_one_long_row(self):
        from extractor import model_pool
        from extractor.local_identity_engine import LocalIdentityEngine

        encoder = _BatchModel()
        encoder.config = SimpleNamespace(use_weighted_layer_sum=False)
        encoder.projector, encoder.tdnn = lambda x: x, []
        calls = []

        def processor(waves, **kwargs):
            return SimpleNamespace(input_values=np.stack(waves).view(_BatchTensor))

        def wavlm(values, **kwargs):
            self.assertEqual(str(values.device), str(encoder.device))
            calls.append((str(values.device), *values.shape))
            if values.device.type == "cuda" and values.size > 16:
                raise RuntimeError("CUDA out of memory")
            row = values[:, :1]
            frames = SimpleNamespace(mean=lambda dim: row, max=lambda dim: SimpleNamespace(values=row),
                                     std=lambda dim: row * 0)
            return SimpleNamespace(last_hidden_state=frames)

        encoder.wavlm = wavlm
        owner = SimpleNamespace(model=encoder, device=encoder.device, feature_extractor=processor)
        pool = model_pool.ModelPool()
        local = LocalIdentityEngine.__new__(LocalIdentityEngine)
        local._shared_verifier = pool.get("wavlm", lambda: owner, device="cuda")
        classifier = Mock(side_effect=lambda pooled: pooled[:, :1])
        lengths = [4, 8, 8, 24, 4, 8, 8, 4, 4, 4]
        waves = [_wave(i, n) for i, n in enumerate(lengths)]
        with patch.object(model_pool, "MODEL_POOL", pool):
            self.assertEqual(local.score_batch(classifier, waves), list(range(10)))
            self.assertEqual(calls, [("cuda:1", 1, 24), ("cpu", 1, 24), ("cuda:1", 4, 8),
                                     ("cuda:1", 2, 8), ("cuda:1", 2, 8), ("cuda:1", 4, 4), ("cuda:1", 1, 4)])
            self.assertEqual(encoder.moves, [("cpu", np.float32), ("cuda:1", np.float16)])
            self.assertEqual(str(classifier.to.call_args.args[0]), "cuda:1")
            self.assertEqual(str(owner.device), "cuda:1")
            self.assertNotIn("wavlm", pool._cpu_pinned)
            self.assertEqual(encoder._oom_sample_budget, 16)
            calls.clear()
            local.score_batch(classifier, [_wave(i, 8) for i in range(3)])
            self.assertEqual(calls, [("cuda:1", 2, 8), ("cuda:1", 1, 8)])
            pool.clear_task_state()
            self.assertIsNone(encoder._oom_sample_budget)
            encoder.fail_restore = True
            self.assertEqual(local.score_batch(classifier, [waves[3], waves[0]]), [3, 0])
            self.assertEqual(str(owner.device), "cpu")
            self.assertIn("wavlm", pool._cpu_pinned)
            self.assertFalse(getattr(encoder, "_local_force_cpu_fallback", False))


class Workspace(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory())).resolve()


class MediaTests(Workspace):
    def test_remaining_sentences_drop_silent_cues_but_keep_quiet_speech(self):
        from extractor.stages.runner import remaining_sentences

        samples = np.zeros(5 * 16000, dtype=np.float32)
        samples[48000:72000] = .005 * np.sin(2 * np.pi * 220 * np.arange(24000) / 16000)
        stem = self.root / "stem.wav"
        sf.write(str(stem), samples, 16000)
        guide = subtitles.SubtitleGuide([
            subtitles.SubtitleCue(1, 0, 2, "转场"),
            subtitles.SubtitleCue(2, 3, 4.5, "轻声对白"),
        ], "episode.srt", aligned=True, anchors=[(1, 0), (4, 0)])
        pipeline = SimpleNamespace(options=common.PipelineOptions(use_stt=False, export_all_sentences=True))
        rows = remaining_sentences(pipeline, [guide.cue_span(c) for c in guide.cues], [], [], stem,
                                   samples.view(Samples), guide, common._noop_progress, change_points=[])
        self.assertEqual([(r.start, r.end) for r in rows], [(3, 4.5)])
        self.assertTrue(rows[0].diagnostics["remaining_sentence_export"])

    def test_sparse_dialogue_is_not_silence(self):
        path = self.root / "sparse.wav"
        samples = np.zeros(20 * 16000 + 8000, dtype=np.float32)

        with patch.object(audio.torchaudio, "load", side_effect=ImportError("torchcodec")) as fallback:
            # The whole-file RMS of this voice burst falls below -55 dB.
            for peak, expected in ((0, True), (0.0003, True), (0.012, False)):
                with self.subTest(peak=peak):
                    samples[-8000:] = peak * np.sin(np.arange(8000) * 2 * np.pi * 220 / 16000)
                    sf.write(str(path), samples, 16000, subtype="PCM_16")
                    self.assertIs(audio.is_effectively_silent(path), expected)
            np.testing.assert_allclose(audio.load_mono(path).numpy(), samples, atol=1 / 32768)
            fallback.assert_not_called()

    def test_removed_background_is_not_residual_noise(self):
        phase = 2 * np.pi * np.arange(32000) / 16000
        voice = .18 * np.sin(200 * phase)
        voice[:4000] = voice[-4000:] = 0
        mix = voice + .32 * np.sin(600 * phase)
        qc = acoustic_qc.evaluate_clip_acoustics(voice, speaker_score=.9, window_min=.8, raw_waveform=mix)
        self.assertGreater(qc["raw_difference_ratio"], 1)
        self.assertEqual(qc["quality_grade"], "Gold")
        self.assertFalse(any("bgm" in flag for flag in acoustic_qc.acoustic_qc_flags(qc)))

    def test_export_review_separates_loud_head_missing_text_and_local_foreign_voice(self):
        wave = .18 * np.sin(2 * np.pi * 200 * np.arange(6 * 16000) / 16000)
        wave[-16000:] = 0.
        for first, estimated, foreign, enabled, expected in (
            (0., False, False, True, (False, True, False, "Gold")),
            (0., True, False, True, (True, False, False, "Gold")),
            (3., False, False, True, (True, False, False, "Review")),
            (0., False, True, True, (False, True, True, "Review")),
            (0., False, False, False, (False, None, False, "Gold")),
        ):
            with self.subTest(first=first, estimated=estimated, foreign=foreign, enabled=enabled):
                candidate = CandidateSentence(10, 16, "おはよう" if enabled else "", accepted=True,
                                              speaker_score=.9, window_min_score=.8)
                diag = candidate.diagnostics
                if enabled:
                    diag["word_timestamps"] = [dict(text="おはよう", start=10 + first, end=15,
                                                    timing_estimated=estimated)]
                window = [12., 12.6] if foreign else [16., 16.6]
                diag["touching_merge_rejections"] = [{"windows": [{"span": window}]}]
                common._record_acoustic_quality(candidate, self.root / "clip.wav",
                                                clip_waveform=wave, clip_sample_rate=16000)
                acoustic_qc.annotate_clip_review(candidate, use_stt=enabled)
                self.assertEqual((diag["lead_clipped_risk"], diag["transcript_coverage_ok"],
                                  diag["speaker_purity_flag"], common._manifest_record(candidate)["quality_grade"]),
                                 expected)
                self.assertEqual((candidate.start, candidate.end, candidate.accepted), (10, 16, True))
                if foreign:
                    self.assertIn("speaker_purity_flag", diag["acoustic_qc_flags"])

    def test_padded_references_share_clip_coordinates_and_indices(self):
        stems = [self.root / name for name in ("short.wav", "long.wav")]
        raw = [p.with_name("raw_" + p.name) for p in stems]
        for stem, original, frames in zip(stems, raw, (9600, 48000)):
            sf.write(str(stem), np.linspace(-.5, .5, frames), 16000, subtype="PCM_16")
            original.write_bytes(stem.read_bytes())
            audio.pad_for_separator(original)
        spans = {stems[0]: [TimeSpan(0, .6)], stems[1]: [TimeSpan(.1, 1), TimeSpan(2, 2.9)]}
        clips, originals = s01_media.S01MediaMethods()._make_paired_reference_clips(
            stems, raw, spans, self.root / "dry", self.root / "raw")
        self.assertEqual([p.name for p in clips], ["reference_001_001.wav", "reference_002_001.wav",
                                                  "reference_002_002.wav"])
        self.assertEqual([p.name for p in originals], [p.name for p in clips])
        self.assertEqual(sf.info(str(clips[0])).frames, 9600)
        for stem, original in zip(clips, originals):
            self.assertEqual(original.read_bytes(), stem.read_bytes())

    def test_alignment_uses_selected_audio_relative_to_video(self):
        from launcher.media_probe import parse_ffprobe_streams, select_default_audio_stream

        tracks = parse_ffprobe_streams({"streams": [
            dict(index=i, codec_type="audio", tags=dict(language=lang, title=title), disposition={"default": default})
            for i, (lang, title, default) in enumerate([
                ("jpn", "Cast Commentary", 1), ("eng", "English Dub", 0), ("jpn", "Japanese Broadcast Audio", 1),
            ])
        ]})["audio"]
        self.assertEqual(select_default_audio_stream(tracks)["stream_index"], 2)
        # Any missed commentary marker would give that stream the Japanese-language advantage.
        tracks = parse_ffprobe_streams({"streams": [
            dict(index=1, codec_type="audio", tags={"title": "本編"}, disposition={"default": 1}),
            dict(index=2, codec_type="audio", tags={"language": "jpn", "title": "オーディオコメンタリー"}),
            dict(index=3, codec_type="audio", tags={"language": "jpn", "title": "副音声"}),
            dict(index=4, codec_type="audio", tags={"language": "jpn"}, disposition={"comment": 1}),
        ]})["audio"]
        self.assertEqual(select_default_audio_stream(tracks)["stream_index"], 1)

        self.assertEqual(media_cache.SCHEMA_VERSION, 12)
        sync = "asetpts=PTS-STARTPTS,aresample=async=1:min_comp=0.100:min_hard_comp=0.100:first_pts=0"
        for container, video, start, offset, expected in (
            (5, 7, 9, 2, sync + ",adelay=2000:all=1"),
            (6.5, 7, 6.5, .5, sync + ",atrim=start=0.500000,asetpts=PTS-STARTPTS"),
            (1000, 1000, 1000, 0, sync), (0, 0, -0.021333, 0, sync),
        ):
            with self.subTest(video=video, start=start):
                # Each probe is cached by the source path and its stat metadata.
                source = self.root / f"ep-{start}.ts"
                source.touch()
                streams = [
                    dict(index=0, codec_type="video", start_time=str(video)),
                    dict(index=1, codec_type="audio", start_time=str(container), disposition={"default": 1}),
                    dict(index=3, codec_type="audio", start_time=str(start)),
                ]
                probe = SimpleNamespace(stdout=json.dumps({"streams": streams, "format": {"start_time": str(container)}}))
                with patch.object(audio, "_run", return_value=probe) as run:
                    audio.normalize_audio(source, self.root / "out.wav", audio_stream_index=3)
                    cmd = run.call_args.args[0]
                    self.assertEqual(audio.video_start_offset(source), offset)
                    audio.write_video_clip(source, self.root / "out.mp4", 1.25, 3)
                    clip = run.call_args.args[0]
                self.assertEqual(cmd[cmd.index("-map") + 1], "0:3")
                self.assertEqual(cmd[cmd.index("-af") + 1] if "-af" in cmd else None, expected)
                self.assertEqual(float(clip[clip.index("-ss") + 1]), 1.25 + offset)

    def test_embedded_mov_text_and_external_casefold(self):
        from extractor.shot_boundaries import shot_cut_proposals

        movie = self.root / "Ep01.m2ts"
        track = dict(stream_index=4, codec_name="mov_text", is_text=True, ext=".srt")

        def extract(cmd):
            Path(cmd[-1]).write_bytes(b"1\n00:00:00,000 --> 00:00:00,500\nbefore\n\n"
                                      b"2\n00:00:01,000 --> 00:00:03,000\nhello\n")

        self.stack.enter_context(patch.object(audio, "video_start_offset", return_value=1.5))
        with patch.object(audio, "probe_media_streams", return_value={"subtitles": [track]}), \
                patch.object(audio, "_run", side_effect=extract) as run:
            result = audio.extract_embedded_subtitle(movie, self.root, 4)
        self.assertEqual(result.suffix, ".srt")
        cue, = subtitles.read_subtitles(result)
        self.assertEqual((cue.start, cue.end, cue.text), (0, 1.5, "hello"))
        with patch.object(media_cache, "CACHE_ROOT", self.root), patch.object(audio, "has_video_stream", return_value=True), \
                patch.object(audio, "_run", return_value=SimpleNamespace(stderr="pts_time:0.5 pts_time:3.25")):
            self.assertEqual(shot_cut_proposals(movie, "a" * 64), [1.75])
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[cmd.index("-map") + 1], "0:4")
        self.assertEqual(cmd[cmd.index("-c:s") + 1], "srt")
        match = self.root / "eP01.JA.ASS"
        match.touch()
        (self.root / "ep010.ass").touch()
        self.assertEqual(subtitles.discover_subtitles_for_target(movie), [match])

    def test_ass_dialogue_styles_only_supply_llm_context_when_aligned(self):
        from extractor.llm_correction import SubtitleContextIndex, build_subtitle_context_for_span

        path = self.root / "ep.ass"
        styles = ("Subtitle", "Subtitles", "Subtitle-CHS", "Title")
        path.write_text(
            "[Script Info]\nScriptType: v4.00+\n[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            + "".join(f"Dialogue: 0,0:00:0{i}.00,0:00:0{i+1}.00,{style},,0,0,0,,台词{i}\n"
                      for i, style in enumerate(styles)), encoding="utf-8")
        cues = subtitles.read_subtitles(path)
        self.assertEqual([c.kind for c in cues], ["speech", "speech", "speech", "screen_text"])
        guide = SimpleNamespace(aligned=True, cues=cues, cue_span=lambda c: TimeSpan(c.start, c.end))
        self.assertEqual(build_subtitle_context_for_span(.4, .6, guide)["matched"], ["台词0"])
        guide = subtitles.SubtitleGuide(cues, path.name)
        guide.calibrate([TimeSpan(0, 1)])
        self.assertIsNone(build_subtitle_context_for_span(.4, .6, guide))
        explicit = SubtitleContextIndex(guide, allow_uncalibrated=True)
        self.assertEqual(explicit.context(.4, .6)["matched"], ["台词0"])
        self.assertIsNone(explicit.context(3.4, 3.6))  # Title is not spoken dialogue.
        guide.report["status"] = "timeline_mismatch"
        self.assertIsNone(SubtitleContextIndex(guide, allow_uncalibrated=True).context(.4, .6))

    def test_auto_subtitle_skips_higher_priority_signs_only_track(self):
        movie = self.root / "ep01.mkv"
        signs, dialogue = self.root / "ep01.signs.ass", self.root / "ep01.ja.srt"
        signs.write_text(
            "[Script Info]\nScriptType: v4.00+\n[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            "Dialogue: 0,0:00:01.00,0:00:02.00,Signs,,0,0,0,,入口\n", encoding="utf-8")
        dialogue.write_text("1\n00:00:01,000 --> 00:00:02,000\nおはよう\n", encoding="utf-8")
        self.assertEqual(subtitles.discover_subtitles_for_target(movie), [signs, dialogue])
        self.assertEqual(subtitles.discover_subtitle_for_target(movie), dialogue)

    def test_identity_source_is_selected_unseparated_track(self):
        # Bind actual call sites to the live dataclass signature. No identity
        # encoder or diarization pipeline needs to be constructed.
        for name in ("runner", "multi_speaker"):
            path = ROOT / "extractor" / "stages" / (name + ".py")
            with self.subTest(path=path):
                tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
                calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                         and isinstance(n.func, ast.Name) and n.func.id == "IdentityInput"]
                self.assertTrue(calls)
                for call in calls:
                    bound = inspect.signature(IdentityInput).bind(*call.args, **{v.arg: v.value for v in call.keywords})
                    self.assertEqual(ast.unparse(bound.arguments["target"]), "raw_original", f"{path}:{call.lineno}")
                    self.assertEqual(ast.unparse(bound.arguments["source_name"]), "target.name", f"{path}:{call.lineno}")
                normalized = [(n.targets[0].id, n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign)
                              and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Call)
                              and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == "normalize_audio"]
                self.assertTrue(any(key == "target_normalized" and ast.unparse(expr.args[0]) == "target"
                                    and any(k.arg == "audio_stream_index" and ast.unparse(k.value) == k.arg
                                            for k in expr.keywords) for key, expr in normalized))
                self.assertTrue(any(key == "raw_original" and ast.unparse(expr.args[0]) == "target_normalized"
                                    for key, expr in normalized))

    def _identity_input(self, **options):
        from extractor.stages import s03_guards
        from extractor.stages.identity_support import IdentitySupportMethods

        class Pipeline(IdentitySupportMethods, s03_guards.S03GuardsMethods):
            pass

        pipeline = Pipeline()
        pipeline.options = common.PipelineOptions(cluster_cross_episode_pool=False, cluster_wavlm_channel=False,
                                                  cluster_wespeaker_arbitration=False, **options)
        pipeline.device, pipeline._stage_audit, pipeline._pitch_guard = "cpu", None, None
        pipeline._reference_sha256 = pipeline._speaker_change_points = pipeline._raw_blocked_spans = ()
        pipeline._trace_spans = Mock()
        spans = [TimeSpan(0, 1)]
        return IdentityInput(
            pipeline=pipeline, waveform=np.ones(16000, dtype=np.float32).view(Samples), spans=spans, vad=spans,
            verifier=Mock(), profile=SimpleNamespace(primary=SimpleNamespace(suggested_threshold=.7)),
            exclusions=[], rejected=[], stem=self.root / "target_vocals.wav", references=[], negative_references=[],
            target=self.root / "target_raw_16k.wav", source_sha256="a" * 64, job_id="ep01",
            progress=common._noop_progress, source_name="ep01.mkv",
        )

    def test_cluster_report_names_media_while_analyzing_raw_track(self):
        from extractor.nextgen import cluster_runtime
        from extractor.nextgen.identity_cluster import AssignResult
        from extractor.stages import s05_identity

        value = self._identity_input()
        with patch.object(s05_identity, "resource_key", return_value=()), \
                patch.object(cluster_runtime, "ClusterAnalyzer") as analyzer:
            analyzer.return_value.analyze.return_value = ([], AssignResult((), None, (), (), "no_turns"), {})
            s05_identity.ContinuousIdentityStage().run(value)
        self.assertEqual(analyzer.call_args.kwargs["raw_stem"], value.target)
        self.assertEqual(value.pipeline._cluster_report["meta"]["source_name"], "ep01.mkv")

    def test_dual_track_bootstrap_reports_are_isolated_and_single_track_keeps_legacy_path(self):
        from extractor.nextgen import cluster_runtime
        from extractor.nextgen.identity_cluster import AssignResult
        from extractor.stages import dual_track, s05_identity

        value = self._identity_input(cluster_bootstrap=True, use_singing_detector=False, use_overlap_detector=False)
        pipeline = value.pipeline
        pipeline._job_paths = lambda job_id: {"output": self.root / job_id}
        pipeline._candidate_cut_anchors = ()
        pipeline._stage_audit = {}
        pipeline._merge_short_silence_same_speaker = pipeline._split_micro_window_changes = lambda spans, *a, **kw: spans
        guide = SimpleNamespace(aligned=True, overlapping_speech_spans=lambda: [])
        # Exercise the real bootstrap writer with a distinct empty clustering result per pass.
        analyzer = Mock(source_hash=value.source_sha256)
        analyzer.profile = SimpleNamespace(primary_reference_floor=.7, secondary_reference_floor=.6)
        analyzer.bank_context.return_value = {}
        analyzer.analyze.return_value = ([], None, {})
        analyzer.verify_temporal.side_effect = [
            (AssignResult((), None, (), (), reason), {}) for reason in ("acoustic", "subtitle", "single")
        ]
        with patch.object(s05_identity, "resource_key", return_value=()), \
                patch.object(cluster_runtime, "ClusterAnalyzer", return_value=analyzer):
            dual_track.run_tracks(value, guide, [], precomputed_cue_spans=[TimeSpan(.2, .9)])
            dual_audit = pipeline._stage_audit
            pipeline._stage_audit = {}
            dual_track.run_tracks(value, None, [])

        subtitle_audit = dual_audit["tracks"]["track2_subtitle"]["audit"]
        for audit, directory, reason in (
            (dual_audit, "bootstrap/track1_acoustic", "acoustic"),
            (subtitle_audit, "bootstrap/track2_subtitle", "subtitle"),
            (pipeline._stage_audit, "bootstrap", "single"),
        ):
            with self.subTest(track=reason):
                relative = directory + "/bootstrap_report.json"
                self.assertEqual(audit["bootstrap_report_path"], relative)
                self.assertEqual(read_json(self.root / value.job_id / relative)["qualification"]["reason"], reason)

    def test_raw_rescue_prefilter_matches_final_stem_gate(self):
        # Load the real policy without constructing either encoder.
        nn = SimpleNamespace(functional=SimpleNamespace())
        spec = importlib.util.spec_from_file_location("extractor._speaker_policy", ROOT / "extractor/speaker.py")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: module, "torch.nn": nn, "torch.nn.functional": nn.functional}), \
                patch.object(audio.torch, "nn", nn, create=True), \
                patch.object(audio.torch, "inference_mode", return_value=lambda fn: fn, create=True):
            spec.loader.exec_module(module)
        verifier = module.DualSpeakerVerifier
        threshold = .68
        floors = verifier._raw_rescue_stem_floors(threshold)
        np.testing.assert_allclose(floors, [.44, .40, .42, .38, .36, .32])

        def decision(p, s, p_max, s_max, pair, p20, *, accepted=False):
            return SimpleNamespace(accepted=accepted, tier="strong" if accepted else "rejected", paired_reference_median=pair,
                                   primary=SimpleNamespace(score=p, reference_max_score=p_max, window_p20_score=p20),
                                   secondary=SimpleNamespace(score=s, reference_max_score=s_max, window_p20_score=p20))

        raw = decision(*([.9] * 6), accepted=True)
        with patch.object(verifier, "_window_continuity", return_value=True):
            for index in [None, *range(len(floors))]:
                values = list(floors)
                if index is not None:
                    values[index] -= .001
                stem = decision(*values)
                with self.subTest(below_floor=index):
                    eligible, _ = verifier._raw_rescue_prefilter(stem, threshold, 3.)
                    passed, reason, _ = verifier._raw_rescue_gate(
                        stem, raw, threshold, 3., clean_gate=True, allow_raw_rescue=True,
                        channel_duration_delta=0., max_channel_duration_delta=.25)
                    self.assertEqual((eligible, passed), (index is None, index is None), reason)

    def test_null_cache_metadata_recomputes_separation(self):
        from extractor.stages.base import ArtifactCache, ArtifactKey

        cache = ArtifactCache(self.root)
        key = ArtifactKey("test", "src", "impl", "settings")
        cache.write(key, b"content")
        write_json(self.root / key.digest / "artifact.json", None)
        self.assertIsNone(cache.read(key))

        source, dest = self.root / "in.wav", self.root / "vocals.wav"
        sf.write(str(source), np.ones(1600), 16000)
        value = s02_separation.SeparationInput([(source, dest)], "cpu", common._noop_progress)
        with patch.dict(os.environ, VOICE_EXTRACT_PERSIST_CACHE="1"), \
                patch.object(media_cache, "CACHE_ROOT", self.root), \
                patch.object(s02_separation, "file_sha256", return_value="a" * 64), \
                patch.object(common, "UVR5Separator") as separator:
            separate = separator.return_value.separate_many
            separate.side_effect = lambda *args, **kwargs: dest.write_bytes(source.read_bytes())
            stage = s02_separation.SeparationStage()
            stage.run(value)
            with patch.object(ArtifactCache, "read", return_value=b"null"):
                stage.run(value)
            self.assertEqual(separate.call_count, 2)

    def test_truncated_ct2_model_invalidates_conversion(self):
        from extractor.whisper_backend import _is_valid_ct2_dir

        model = self.root / "model.bin"
        model.write_bytes(b"converted")
        for name in ("tokenizer.json", "vocabulary.json"):
            write_json(self.root / name, {})
        write_json(self.root / "conversion.json", dict(source="local", model_size=model.stat().st_size,
                                                       model_sha256=hashlib.sha256(model.read_bytes()).hexdigest()))
        self.assertTrue(_is_valid_ct2_dir(self.root, "local", verify_digest=True))
        model.write_bytes(b"conv")
        self.assertFalse(_is_valid_ct2_dir(self.root, "local"))

    def test_windows_role_names(self):
        roles = multi._unique_role_specs([(name, ["ref.wav"]) for name in ("Con", "LPT1.wav", "con", "Connor")])
        self.assertEqual([role.name for role in roles], ["role_Con", "role_LPT1_wav", "role_con_2", "Connor"])

    def test_corrupt_bank_and_unavailable_sqlite_preserve_memory(self):
        with patch.object(np, "load", side_effect=zlib.error("bad deflate")), \
                self.assertLogs(bootstrap_bank.__name__, level="WARNING"):
            self.assertEqual(bootstrap_bank.load(self.root / "bank.npz"), ({}, []))
        for operation, exc in (("get_many", sqlite3.DatabaseError("malformed")),
                               ("put_many", sqlite3.OperationalError("readonly database"))):
            with self.subTest(operation=operation), self.assertLogs(embedding_cache.__name__, level="WARNING"):
                cache = embedding_cache.EmbeddingCache(self.root)
                cache.persist = True
                cache.store = Mock(spec=embedding_cache.FeatureStore)
                cache.store.get_many.return_value = {}
                failed = getattr(cache.store, operation)
                failed.side_effect = exc
                compute = Mock(return_value=([1, 0], [0, 1]))
                cache.get_or_compute("abcd", compute)
                values = cache.get_or_compute("abcd", compute)
                self.assertFalse(cache.persist)
                failed.assert_called_once()
                compute.assert_called_once()
                self.assertEqual([v.tolist() for v in values], [[1, 0], [0, 1]])


class TranscriptionTests(unittest.TestCase):
    def test_explicit_asr_engine_must_match_preset_in_pipeline_and_cli(self):
        args = ["extract_cli.py", "-r", "ref.wav", "-t", "ep.wav", "--asr-engine"]
        with self.assertRaisesRegex(ValueError, "不匹配"):
            common.PipelineOptions(asr_engine="funasr", asr_model="whisper_turbo")
        for key in ("silence_min_seconds", "silence_split_seconds", "silence_max_seconds"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "有限值"):
                common.PipelineOptions(**{key: float("nan")})
        pipeline = SimpleNamespace(PipelineOptions=common.PipelineOptions, ExtractionPipeline=Mock())
        with patch.dict(sys.modules, {"extractor.pipeline": pipeline, "launcher.feedback": SimpleNamespace(BatchFeedback=Mock())}), \
                patch.dict(os.environ), patch.object(sys, "path", sys.path[:]):
            import extract_cli
            for flags, reason in ((["funasr", "--asr-model", "whisper_turbo"], "不匹配"),
                                  (["auto", "--asr-api-model", "remote"], "--asr-engine openai_api")):
                with self.subTest(flags=flags), patch.object(sys, "argv", args + flags), \
                        patch.object(sys, "stderr", new_callable=io.StringIO) as errors:
                    with self.assertRaises(SystemExit) as stopped:
                        extract_cli.main()
                    self.assertEqual(stopped.exception.code, 2)
                    self.assertIn(reason, errors.getvalue())
            pipeline.ExtractionPipeline.assert_not_called()

    def test_dialogue_cleaning_preserves_times_and_rechecks_subtitle_similarity(self):
        from extractor.stages.s06_transcription import S06TranscriptionMethods

        stage = S06TranscriptionMethods()
        self.assertEqual(subtitles.clean_dialogue_text("集合は10:30です。"), "集合は10:30です。")
        text = "お姉ちゃん待って"
        cue = SimpleNamespace(text="【お姉ちゃん】待って")
        guide = SimpleNamespace(aligned=True, cues=[cue], cue_span=lambda _: TimeSpan(0, 2))
        self.assertGreaterEqual(stage._text_similarity(text, cue.text), .70)
        self.assertLess(stage._text_similarity(text, subtitles.clean_dialogue_text(cue.text)), .70)
        self.assertEqual(stage._correct_text_with_subtitle(text, "ja", 0, 2, guide), (text, None))
        for phrase, outro in (("谢谢", False), ("感谢", False), ("谢谢观看", True)):
            self.assertIs(stage._is_hallucinated_text(phrase), outro, phrase)

    def test_japanese_spelling_correction_requires_one_cue_of_comparable_extent(self):
        from extractor.stages.s06_transcription import S06TranscriptionMethods

        stage = S06TranscriptionMethods()
        guide = subtitles.SubtitleGuide([], "episode.srt", aligned=True, anchors=[(0, 0), (2, 0)])

        def correct(text, *cues):
            guide.cues = [subtitles.SubtitleCue(i, *cue) for i, cue in enumerate(cues, 1)]
            return stage._correct_text_with_subtitle(text, "ja", 0, 2, guide)

        # The first cue alone passes even the stricter duration and length gates.
        first = "ちょっと待ってください！"
        full = first + "まだ！"
        self.assertGreater(stage._text_similarity(full, first, min_length_ratio=.80), .70)
        self.assertEqual(correct(full, (0, 1.6, first), (1.6, 2, "まだ！")), (full, None))
        heard = "ちょっとまってください！"
        fixed, evidence = correct(heard, (0, 1.5, first))
        self.assertEqual(fixed, first)
        self.assertEqual(evidence["subtitle_text_correction"]["stt_text"], heard)
        for start, end in ((0, 1.4), (0, 3)):
            self.assertEqual(correct(heard, (start, end, first)), (heard, None))
        short = "ちょっと待って！"
        for text, cue in ((short, first), (first, short)):
            self.assertGreater(stage._text_similarity(text, cue), .70)
            self.assertEqual(correct(text, (0, 2, cue)), (text, None))

    def test_japanese_spelling_correction_does_not_restore_trimmed_words(self):
        from extractor.stages.s06_transcription import S06TranscriptionMethods

        stage = S06TranscriptionMethods()
        full = "これは本当ですか"
        guide = subtitles.SubtitleGuide([subtitles.SubtitleCue(1, 10, 13, full)], "episode.srt",
                                        aligned=True, anchors=[(10, 0), (13, 0)])
        heard = "これは本当です"
        self.assertEqual(stage._correct_text_with_subtitle(heard, "ja", 10, 12.4, guide), (heard, None))
        # The same timing still admits a spelling fix inside the spoken phrase.
        typo = "これは本党ですか"
        fixed, evidence = stage._correct_text_with_subtitle(typo, "ja", 10, 12.4, guide)
        self.assertEqual(fixed, full)
        self.assertEqual(evidence["subtitle_text_correction"]["stt_text"], typo)
        guide.cues = [subtitles.SubtitleCue(1, 10, 13, "でも" + full)]
        self.assertEqual(stage._correct_text_with_subtitle(full, "ja", 10.6, 13, guide), (full, None))

    def test_long_turn_keeps_final_word_on_its_text_side_of_the_cut(self):
        # The deepest valley precedes 走. The quieter gap at the punctuation is safe.
        wave = np.full(14000, .2, dtype=np.float32)
        wave[6800:6860] = 0
        wave[6986:7014] = .001
        words = [dict(text="走", start=6.9, end=6.97), dict(text="再", start=7.03, end=7.2)]
        turn = CandidateSentence(0, 14, "先走。再见。", diagnostics={"word_timestamps": words})
        fragments = [CandidateSentence(0, 7, "先走。"), CandidateSentence(7, 14, "再见。")]
        left, right = acoustic_qc.split_overlong_sentences([turn], wave, {(0, 14): fragments}, sample_rate=1000)
        self.assertEqual((left.text, right.text), ("先走。", "再见。"))
        self.assertEqual(left.end, right.start)
        self.assertGreaterEqual(left.end, words[0]["end"])
        self.assertLessEqual(right.start, words[1]["start"])
        self.assertEqual(left.diagnostics["word_timestamps"], words[:1])
        self.assertEqual(right.diagnostics["word_timestamps"], words[1:])

    def test_overlong_split_inherits_scores_only_when_requested(self):
        wave = np.full(32000, .2, dtype=np.float32)
        wave[9900:10100] = 0
        scores = dict(speaker_score=.91, window_min_score=.77, window_p20_score=.83,
                      speaker_vote_ratio=.96, window_vote_ratio=.93, speaker_threshold=.68)
        long = CandidateSentence(0, 20, "先走。再见。", accepted=True, **scores)
        normal = CandidateSentence(20, 32, "原句。", accepted=True, diagnostics={"cluster_id": 7}, **scores)
        original = normal.to_dict()
        parts = {(0, 20): [CandidateSentence(0, 9.9, "先走。"), CandidateSentence(10.1, 20, "再见。")]}
        for preserve in (True, False):
            with self.subTest(preserve=preserve):
                left, right, unchanged = acoustic_qc.split_overlong_sentences(
                    [long, normal], wave, parts, sample_rate=1000, max_seconds=12, preserve_scores=preserve)
                self.assertIs(unchanged, normal)
                self.assertEqual(normal.to_dict(), original)
                self.assertEqual((left.text, right.text), ("先走。", "再见。"))
                self.assertEqual(left.end, right.start)
                self.assertTrue(9.9 <= left.end <= 10.1)
                for child in (left, right):
                    for name, value in scores.items():
                        expected = value if preserve or name == "speaker_threshold" else 0.
                        self.assertEqual(getattr(child, name), expected, name)
                    self.assertIs(child.diagnostics.get("scores_inherited_from_overlong_split", False), preserve)
                    self.assertIs(child.diagnostics["exact_audio_verified"], False)

    @staticmethod
    def _direct_transcription_audio():
        pipeline = s07_export.S07ExportMethods()
        pipeline.options = common.PipelineOptions(max_sentence_seconds=12, stt_language="zh")
        rate = 16000
        wave = np.random.default_rng(17).normal(0, .1, 22 * rate).astype(np.float32).view(Samples)
        wave[:rate] = wave[2 * rate:3 * rate]
        wave[round(11.9 * rate):round(12.1 * rate)] = 0
        return pipeline, wave

    def test_direct_transcripts_keep_original_asr_indexes_after_removing_an_early_copy(self):
        from extractor.stages.export_timeline import attach_transcripts
        from extractor.stages.runner import finalize_direct_transcripts

        pipeline, wave = self._direct_transcription_audio()
        copy = CandidateSentence(0, 1, "", accepted=True)
        long = CandidateSentence(2, 22, "", accepted=True, speaker_score=.89)
        accepted, rejected = [copy, long], []
        fragments = [
            CandidateSentence(12.1, 22, "明天回来。", diagnostics={"transcription_span_index": 1}),
            CandidateSentence(0, 1, "重复片段。", diagnostics={"transcription_span_index": 0}),
            CandidateSentence(2, 11.9, "我们先走。", diagnostics={"transcription_span_index": 1}),
        ]
        attach_transcripts(accepted, fragments, forced_language=pipeline.options.stt_language)
        finalize_direct_transcripts(pipeline, [(accepted, rejected)], fragments, wave, progress=common._noop_progress)
        self.assertEqual(rejected, [copy])
        self.assertFalse(copy.accepted)
        self.assertEqual(copy.diagnostics["content_duplicate_of"], [2, 22])
        left, right = accepted
        self.assertEqual((left.text, right.text), ("我们先走。", "明天回来。"))
        self.assertEqual((left.start, left.end, right.end), (2, right.start, 22))
        self.assertTrue(11.9 <= left.end <= 12.1)
        self.assertEqual([c.speaker_score for c in accepted], [.89, .89])

    def test_direct_transcripts_punctuate_each_part_after_splitting_at_silence(self):
        from extractor.stages.export_timeline import attach_transcripts
        from extractor.stages.runner import finalize_direct_transcripts

        pipeline, wave = self._direct_transcription_audio()
        accepted = [CandidateSentence(2, 22, "", accepted=True)]
        fragments = [
            CandidateSentence(2, 11.9, "我们先走", diagnostics={"transcription_span_index": 0}),
            CandidateSentence(12.1, 22, "明天回来吗", diagnostics={"transcription_span_index": 0}),
        ]
        attach_transcripts(accepted, fragments, forced_language=pipeline.options.stt_language,
                           normalize_punctuation=False)
        self.assertEqual(accepted[0].text, "我们先走明天回来吗")
        finalize_direct_transcripts(pipeline, [(accepted, [])], fragments, wave, progress=common._noop_progress)
        left, right = accepted
        self.assertEqual(left.end, right.start)
        self.assertTrue(11.9 <= left.end <= 12.1)
        self.assertEqual([(c.text, c.whisper_text) for c in accepted],
                         [("我们先走。", "我们先走。"), ("明天回来吗？", "明天回来吗？")])

    def test_no_stt_deduplicates_waveforms_per_role_without_splitting_the_kept_turn(self):
        from extractor.stages import runner

        pipeline, wave = self._direct_transcription_audio()
        pipeline.options.use_stt = False
        bundles = [
            dict(kind=kind, accepted=[CandidateSentence(0, 1, "", accepted=True),
                                      CandidateSentence(2, 22, "", accepted=True)], rejected=[])
            for kind in ("target", "discovered")
        ]
        with patch.object(runner, "_split_direct_transcripts") as split, \
                patch.object(runner, "normalize_candidate_punctuation") as punctuate:
            final = multi._finalize_speaker_transcripts(pipeline, bundles, (), wave, progress=common._noop_progress)
        split.assert_not_called()
        punctuate.assert_not_called()
        self.assertEqual([(c.start, c.end) for c in final], [(2, 22), (2, 22)])
        for bundle in bundles:
            copy, = bundle["rejected"]
            self.assertEqual(copy.diagnostics["content_duplicate_of"], [2, 22])

    def test_direct_speaker_bundles_keep_separate_audio_and_original_discovery_evidence(self):
        from extractor.stages.export_timeline import attach_transcripts

        pipeline, wave = self._direct_transcription_audio()
        named = [CandidateSentence(2, 22, "", accepted=True)]
        named_outputs = {"Alice": (named, [], None, None)}
        bundles = [dict(kind="target", accepted=named, rejected=named_outputs["Alice"][1])]
        vector = np.array([1., 0.], dtype=np.float32)
        spans = [TimeSpan(0, 1), TimeSpan(2, 22)]
        clusters = multi._review_discovery([
            multi._export_cluster(i, spans, [(vector, vector, None, None)] * 2, minor=(i == 2))
            for i in (1, 2)
        ], 1, wave, None, .22, [])
        for cluster, kind, label in zip(clusters, ("discovered", "minor"), ("speaker_01", "_minor_speakers")):
            for c in cluster.candidates:
                c.diagnostics.update(speaker_label=label, speaker_kind=kind)
            bundles.append(dict(kind=kind, accepted=list(cluster.candidates), rejected=[]))

        turns = [c for b in bundles for c in b["accepted"]]
        fragments = []
        for i, c in enumerate(turns):
            if c.start == 2:
                fragments.extend([
                    CandidateSentence(2, 11.9, f"第{i}句。", diagnostics={"transcription_span_index": i}),
                    CandidateSentence(12.1, 22, "后半句。", diagnostics={"transcription_span_index": i}),
                ])
        attach_transcripts(turns, fragments, forced_language=pipeline.options.stt_language)
        final = multi._finalize_speaker_transcripts(
            pipeline, bundles, fragments, wave, progress=common._noop_progress)
        self.assertEqual([c.text for c in final[::2]], ["第0句。", "第2句。", "第4句。"])
        self.assertEqual([len(b["rejected"]) for b in bundles], [0, 1, 1])
        limits = multi._role_padding_limits(named_outputs, {"Alice": [(0, 1), (23, 24)]})
        self.assertEqual(len(limits), 2)
        for i, (c, _, _) in enumerate(limits):
            self.assertIs(c, final[i])

        rows = []
        for cluster, bundle in zip(clusters, bundles[1:]):
            for c in bundle["accepted"] + bundle["rejected"]:
                self.assertEqual(c.diagnostics["cluster_id"], cluster.cluster_id)
                rows.append(dict(c.to_dict(), target_index=1, speaker_kind=bundle["kind"],
                                 speaker_label=c.diagnostics["speaker_label"]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            multi._save_discovery_state(root, 1, clusters)
            local, minor = multi._load_discovery_state(root, 1)
            multi._validate_discovery_exports(rows, local, minor, 1)
            gallery, next_id = multi._rebuild_gallery(root, 1, rows)
        self.assertEqual((len(local[0].member_keys), len(minor)), (2, 2))
        self.assertEqual((gallery[0]["speaker_label"], gallery[0]["total_seconds"], next_id), ("speaker_01", 21, 2))

    def test_nested_turn_does_not_truncate_its_parent(self):
        from extractor.stages.sentence_assembly import SentenceAssemblyMethods

        turns = [CandidateSentence(a, b, "", accepted=True, diagnostics={"speaker_turn_index": i, "speech_block_index": 1})
                 for i, (a, b) in enumerate(((0, 4), (1, 2)))]
        merged, = SentenceAssemblyMethods._merge_adjacent_target_turns(turns, minimum_seconds=.35)
        self.assertEqual((merged.start, merged.end), (0, 4))

    def test_direct_extension_requires_fresh_acceptance_despite_high_scores(self):
        from extractor.stages.direct_refinement import refine_direct_selections

        wave = np.full(19200, .1, dtype=np.float32).view(Samples)
        guide = SimpleNamespace(aligned=True, cues=[TimeSpan(0, 1.2)], cue_span=lambda cue: cue,
                                overlapping_speech_spans=lambda: [])
        scores = SimpleNamespace(score=.9, window_min_score=.8, window_p20_score=.85, vote_ratio=1, window_vote_ratio=1)
        for allow_extension, end in ((False, .8), (True, 1.2)):
            def verify(sub, profile, *, threshold, duration):
                return SimpleNamespace(primary=scores, secondary=scores, accepted=duration <= .8 or allow_extension)

            verifier = SimpleNamespace(_ensure_secondary=lambda _: None, verify_waveform=Mock(side_effect=verify))
            with self.subTest(allow_extension=allow_extension):
                kept, _ = refine_direct_selections(
                    [CandidateSentence(0, .8, "", accepted=True)], waveform=wave, verifier=verifier,
                    profile=SimpleNamespace(), exclusions=(), guide=guide)
                self.assertIn(1.2, [call.kwargs["duration"] for call in verifier.verify_waveform.call_args_list])
                self.assertEqual([(s.start, s.end, s.accepted) for s in kept], [(0, end, True)])

    def test_direct_trim_requires_a_fresh_positive_verdict_despite_high_scores(self):
        from extractor.stages.direct_refinement import refine_direct_selections

        wave = np.full(32000, .1, dtype=np.float32).view(Samples)
        for accepted, tier in ((False, "strong"), (True, "rejected"), (True, "strong")):
            def verify(sub, profile, *, threshold, duration):
                # The first 750 ms are a different speaker. Only the retained body scores highly.
                scores = SimpleNamespace(score=.1 if duration == .75 else .9, window_min_score=.8,
                                         window_p20_score=.85, vote_ratio=1, window_vote_ratio=1)
                return SimpleNamespace(primary=scores, secondary=scores, accepted=accepted, tier=tier)

            with self.subTest(accepted=accepted, tier=tier):
                rejected = []
                kept, _ = refine_direct_selections(
                    [CandidateSentence(0, 2, "", accepted=True)], waveform=wave, profile=SimpleNamespace(),
                    verifier=SimpleNamespace(_ensure_secondary=lambda _: None, verify_waveform=verify),
                    exclusions=(), confirmed_change_points=(.75,), rejected=rejected)
                if accepted and tier != "rejected":
                    self.assertEqual([(c.start, c.end) for c in kept], [(.75, 2)])
                else:
                    self.assertEqual(kept, [])
                    cut, = rejected
                    self.assertEqual((cut.start, cut.end, cut.accepted), (.75, 2, False))
                    self.assertIn("声纹复核", cut.reject_reason)

    def test_direct_exclusion_blocks_rejoining_across_an_unchanged_turn(self):
        from extractor.stages.direct_refinement import refine_direct_selections

        target, rival = np.array([1., 0.]), np.array([.8, .6])

        def role(vector):
            ref = SimpleNamespace(centroid=vector, embeddings=vector[None, :])
            return SimpleNamespace(primary=ref, secondary=ref)

        def embed(waves, **kwargs):
            # Both encoders prefer the same rival only on the middle turn. The
            # wider gap and the entire parent would pass the join checks.
            return np.stack([rival if w.min() > .15 else target for w in waves])

        def tensor(values, dtype):
            return np.asarray(values, dtype=dtype).view(Samples)

        encoder = SimpleNamespace(_embeddings_from_waveforms=embed)
        scores = SimpleNamespace(score=1., window_min_score=1., window_p20_score=1., vote_ratio=1., window_vote_ratio=1.)
        verifier = SimpleNamespace(
            primary=encoder, secondary=encoder, _ensure_secondary=lambda p: p.secondary,
            verify_waveform=Mock(return_value=SimpleNamespace(accepted=True, primary=scores, secondary=scores)),
            exclusion_audit=lambda *args: {"excluded_role_rejected": False},
        )
        turns = [CandidateSentence(a, b, "", accepted=True) for a, b in ((0, 1), (1.05, 1.55), (1.6, 2.6))]
        wave = np.full(round(turns[-1].end * 16000), .1, dtype=np.float32).view(Samples)
        wave[round(turns[1].start * 16000):round(turns[1].end * 16000)] = .2
        parent = {"clusters": [{"is_target": True, "members": [{"span": [0, 2.6]}]}]}
        rejected = []
        with patch.multiple(sys.modules["torch"], create=True, as_tensor=tensor, tensor=tensor,
                            float32=np.float32, quantile=np.quantile):
            kept, _ = refine_direct_selections(turns, waveform=wave, verifier=verifier, profile=role(target),
                                                exclusions=[role(rival)], reports=[parent], rejected=rejected)
        self.assertEqual([(c.start, c.end, c.accepted) for c in kept], [(0, 1, True), (1.6, 2.6, True)])
        excluded, = rejected
        self.assertEqual((excluded.start, excluded.end, excluded.accepted), (1.05, 1.55, False))
        self.assertIn("排除角色", excluded.reject_reason)

    def test_subtitle_actor_conflict_blocks_touching_quiet_and_parent_joins(self):
        from extractor.stages.direct_refinement import refine_direct_selections

        scores = SimpleNamespace(score=.9, window_min_score=.8, window_p20_score=.85, vote_ratio=1, window_vote_ratio=1)
        verifier = SimpleNamespace(_ensure_secondary=lambda _: None,
                                   verify_waveform=Mock(return_value=SimpleNamespace(
                                       primary=scores, secondary=scores, accepted=True)))
        for gap, parent in ((.04, False), (.20, False), (.40, True)):
            for actor, count in (("甲", 1), ("乙", 2)):
                with self.subTest(gap=gap, actor=actor):
                    right, end = 1.5 + gap, 3 + gap
                    wave = np.full(round(end * 16000), .08, dtype=np.float32).view(Samples)
                    if not parent:
                        wave[24000:round(right * 16000)] = 0
                    turns = [CandidateSentence(a, b, "", accepted=True) for a, b in ((0, 1.5), (right, end))]
                    guide = subtitles.SubtitleGuide([
                        subtitles.SubtitleCue(1, 0, 1.5, "先走", actor="甲"),
                        subtitles.SubtitleCue(2, right, end, "知道了", actor=actor),
                    ], "episode.ass", aligned=True, anchors=[(0, 0), (4, 0)])
                    reports = [{"clusters": [{"is_target": True, "members": [{"span": [0, end]}]}]}] if parent else []
                    kept, _ = refine_direct_selections(turns, waveform=wave, verifier=verifier,
                                                        profile=SimpleNamespace(), exclusions=(), guide=guide,
                                                        reports=reports)
                    self.assertEqual(len(kept), count)

    def test_touching_join_needs_sustained_voiced_dual_failures_or_a_local_exclusion(self):
        from extractor.stages.direct_refinement import refine_direct_selections

        for low_count, secondary, rival, expected in (
            (2, .10, False, 2), (1, .10, False, 1), (2, .80, False, 1), (1, .80, True, 2),
        ):
            with self.subTest(low_count=low_count, secondary=secondary, rival=rival):
                wave = np.full(64000, .08, dtype=np.float32).view(Samples)
                wave[32000:32000 + low_count * 9600] = .2

                def score(value):
                    return SimpleNamespace(score=value, window_min_score=value, window_p20_score=value,
                                           vote_ratio=1, window_vote_ratio=1)

                def verify(sub, profile, *, threshold, duration):
                    local = len(sub) == 9600 and sub.min() > .15
                    return SimpleNamespace(primary=score(.1 if local else .823),
                                           secondary=score(secondary if local else .82),
                                           accepted=not local, rival=bool(local and rival))

                verifier = SimpleNamespace(
                    _ensure_secondary=lambda _: None, verify_waveform=verify,
                    exclusion_audit=lambda match, *_: {"excluded_role_rejected": match.rival},
                )
                turns = [CandidateSentence(a, b, "", accepted=True) for a, b in ((0, 2), (2, 4))]
                kept, audit = refine_direct_selections(turns, waveform=wave, verifier=verifier,
                                                       profile=SimpleNamespace(), exclusions=[object()] if rival else [],
                                                       confirmed_change_points=(2.,))
                self.assertEqual(len(kept), expected)
                self.assertTrue(all(c.accepted for c in kept))
                if expected == 2:
                    self.assertEqual(audit[-1]["decision"], "rejected_touching_merge")
                    self.assertEqual(audit[-1]["reason"], "excluded_role" if rival else "sustained_dual_mismatch")
                    self.assertEqual([acoustic_qc._speaker_purity_risk(c) for c in kept], [False, True])

    def test_named_overlaps_keep_the_longest_side_and_invalidate_parent_evidence_unless_mostly_covered(self):
        def candidate(start, end, score):
            return CandidateSentence(start, end, "", speaker_score=score, accepted=True,
                                     diagnostics={"exact_audio_verified": True, "ledger_candidate_key": "parent"})

        for a, b, kept, removed in (
            (candidate(10, 17.5, .74), candidate(17, 17.9, .82), (10, 17), (17, 17.5)),
            (candidate(10, 18, .70), candidate(11, 12, .85), (12, 18), (10, 12)),
            (candidate(10, 12, .70), candidate(11.98, 13, .85), (10, 11.98), (11.98, 12)),
            (candidate(10, 11, .70), candidate(10, 10.6, .85), None, (10, 11)),
        ):
            with self.subTest(winner=(b.start, b.end)):
                outputs = {"A": ([a], []), "B": ([b], [])}
                lost = multi._resolve_named_overlaps(outputs, minimum=.85)
                self.assertEqual(lost["A"], [removed])
                self.assertEqual(outputs["B"], ([b], []))
                self.assertTrue(b.diagnostics["exact_audio_verified"])
                if kept is None:
                    self.assertEqual(outputs["A"], ([], [a]))
                    self.assertIn("归属更高分目标角色", a.reject_reason)
                else:
                    self.assertEqual(outputs["A"], ([a], []))
                    self.assertEqual((a.start, a.end), kept)
                    self.assertFalse(a.diagnostics["exact_audio_verified"])
                    self.assertNotIn("ledger_candidate_key", a.diagnostics)

    def test_named_crop_rechecks_role_and_reorders_before_any_tail_is_claimed(self):
        from extractor.stages.identity_support import IdentitySupportMethods

        pipeline = IdentitySupportMethods()
        pipeline.options = common.PipelineOptions()
        profile = SimpleNamespace(primary=SimpleNamespace(suggested_threshold=.7, reference_floor=.5, calibration_base=.6))
        exclusions = [object()]
        wave = np.arange(80000, dtype=np.float32).view(Samples)
        for passed, excluded, score, tail_owner in (
            (False, False, .2, "C"), (True, True, .94, "C"), (True, False, .72, "C"), (True, False, .91, "B"),
        ):
            with self.subTest(passed=passed, excluded=excluded, score=score):
                winner = CandidateSentence(0, 2, "", accepted=True, speaker_score=.96)
                cropped = CandidateSentence(0, 5, "", accepted=True, speaker_score=.76 if tail_owner == "B" else .89)
                tail = CandidateSentence(2, 5, "", accepted=True, speaker_score=.8)
                outputs = {"A": ([winner], []), "B": ([cropped], []), "C": ([tail], [])}
                decision = SimpleNamespace(score=score, window_min_score=.6, window_p20_score=.7,
                                           window_vote_ratio=.8, vote_ratio=.9, reference_median_score=.8,
                                           reference_max_score=.9, reference_spread=.1)
                match = SimpleNamespace(primary=decision, secondary=decision, accepted=passed,
                                        match_mode="balanced", tier="balanced", diagnostics={},
                                        paired_reference_median=.7)
                verifier = SimpleNamespace(verify_waveform=Mock(return_value=match),
                                           exclusion_audit=Mock(return_value={"excluded_role_rejected": excluded}))

                def reverify(name, candidate, start, end):
                    self.assertEqual((name, start, end), ("B", 2, 5))
                    return multi._reverify_named_crop(pipeline, verifier, wave, profile, exclusions, candidate, start, end)

                lost = multi._resolve_named_overlaps(outputs, .85, reverify=reverify)
                self.assertEqual([name for name, (kept, _) in outputs.items() if kept], ["A", tail_owner])
                self.assertEqual(lost["B"], [(0, 2)] if tail_owner == "B" else [(0, 5)])
                verifier.exclusion_audit.assert_called_once_with(match, profile, exclusions)
                np.testing.assert_array_equal(verifier.verify_waveform.call_args.args[0], wave[32000:])
                self.assertEqual((cropped.speaker_score, cropped.diagnostics["camplus_score"]), (score, score))
                if excluded or not passed:
                    self.assertIn("裁剪后", cropped.reject_reason)

    def test_short_remainders_claim_no_samples_but_speaker_changes_still_cut(self):
        from extractor.stages.remainder_export import remaining_spans

        self.assertEqual(remaining_spans([(9.95, 10.75), (10, 11.5)], [], minimum_seconds=.85),
                         [TimeSpan(10, 11.5)])
        self.assertEqual(remaining_spans([(9.95, 12)], [], minimum_seconds=.85, change_points=[10.75]),
                         [TimeSpan(10.75, 12)])

    def test_overlapping_remainders_extend_short_tails_only_across_continuous_speech(self):
        from extractor.stages.remainder_export import remaining_spans

        clean = [(9.90, 11.25), (10, 11.80)]
        self.assertEqual(remaining_spans(clean, [], minimum_seconds=.85), [TimeSpan(9.90, 11.80)])
        for spans, fences in ((clean, {"change_points": [11.25]}),
                              (clean + [(11.25, 11.80)], {}),
                              (clean, {"blocked": [(11.25, 11.30)]})):
            with self.subTest(spans=spans, fences=fences):
                self.assertEqual(remaining_spans(spans, [], minimum_seconds=.85, **fences),
                                 [TimeSpan(9.90, 11.25)])

    def test_overlong_track_union_keeps_both_ends_until_transcription(self):
        from extractor.stages.export_timeline import union_selected

        acoustic = CandidateSentence(0, 25, "", accepted=True)
        subtitle = CandidateSentence(24.95, 48, "", accepted=True)
        selected, _ = union_selected([acoustic], [subtitle])
        self.assertEqual([(c.start, c.end) for c in selected], [(0, 48)])

    def test_direct_union_partitions_the_entire_selection_at_speaker_changes(self):
        from extractor.stages.export_timeline import union_selected

        for end, inner_end, change in ((5, 3.5, 2), (4, 3.05, 3)):
            with self.subTest(change=change):
                selected, _ = union_selected([CandidateSentence(0, end, "", accepted=True)],
                                             [CandidateSentence(2, inner_end, "", accepted=True)],
                                             change_points=[change])
                self.assertEqual([(c.start, c.end) for c in selected], [(0, change), (change, end)])

    def _run_subtitle_veto(self, mode, acoustic, cues=(), *, singing=(), overlap=()):
        from extractor.stages import dual_track, s03_guards

        guide = SimpleNamespace(aligned=True, overlapping_speech_spans=lambda: [])
        pipeline = s03_guards.S03GuardsMethods()
        pipeline.options = common.PipelineOptions(cluster_identity_mode=mode, min_output_seconds=.85)
        pipeline._direct_identity_blocks = set()
        pipeline._stage_audit, pipeline._cluster_report = {}, None
        pipeline._speaker_change_points = pipeline._candidate_cut_anchors = pipeline._raw_blocked_spans = ()
        pipeline._trace_spans = Mock()
        pipeline._merge_short_silence_same_speaker = pipeline._split_micro_window_changes = lambda spans, *a, **kw: spans
        value = IdentityInput(pipeline, np.zeros(64000).view(Samples), [acoustic], [acoustic], None, None, [], [],
                              Path("stem.wav"), [], [], Path("raw.wav"), "a" * 64, "job", common._noop_progress)

        def accept_clean(track):
            return dual_track.IdentityOutput([CandidateSentence(s.start, s.end, "", accepted=True)
                                              for s in track.spans], None)

        with patch.object(dual_track.ContinuousIdentityStage, "run", side_effect=accept_clean):
            output = dual_track.run_tracks(value, guide, [], precomputed_cue_spans=cues,
                                           track2_extra_singing=singing, track2_extra_overlap=overlap)
        accepted = [(c.start, c.end) for c in output.accepted]
        self.assertEqual(pipeline._cluster_accepted_spans, accepted)
        return accepted, [(c.start, c.end, c.accepted, c.reject_reason) for c in value.rejected]

    def test_subtitle_track_physical_veto_trims_acoustic_track_even_without_cluster_enforcement(self):
        for mode, detector in (("off", "overlap"), ("audit", "overlap"), ("enforce", "singing")):
            with self.subTest(mode=mode):
                accepted, _ = self._run_subtitle_veto(mode, TimeSpan(0, 4), **{detector: [TimeSpan(1, 2)]})
                self.assertEqual(accepted, [(0, 1), (2, 4)])

    def test_subtitle_veto_applies_minimum_to_clean_remainders_after_union(self):
        for mode in ("off", "audit", "enforce"):
            with self.subTest(mode=mode, adjacent=True):
                accepted, rejected = self._run_subtitle_veto(
                    mode, TimeSpan(1, 3), [TimeSpan(0, 1.25)], singing=[TimeSpan(1.75, 3.25)])
                self.assertEqual(accepted, [(0, 1.75)])
                self.assertEqual(rejected, [])
            with self.subTest(mode=mode, adjacent=False):
                accepted, rejected = self._run_subtitle_veto(mode, TimeSpan(1, 3), singing=[TimeSpan(1.5, 3.25)])
                self.assertEqual(accepted, [])
                self.assertEqual(rejected, [(1, 1.5, False, "封锁后剩余片段过短")])

    def test_subtitle_singing_veto_records_exact_rejection_only_once(self):
        span = TimeSpan(1, 3)
        for mode in ("off", "audit", "enforce"):
            with self.subTest(mode=mode):
                accepted, rejected = self._run_subtitle_veto(mode, span, [span], singing=[span])
                self.assertEqual(accepted, [])
                self.assertEqual(rejected, [(1, 3, False, "检测到有人唱歌")])

    def test_asr_api_key_in_public_fields_is_rejected_from_eight_characters(self):
        url = "http://127.0.0.1:8888/v1"
        config = dict(base_url=url, model="whisper", api_key="0")
        self.assertEqual(asr_backend.validate_asr_api_config(config),
                         dict(config, base_url=url + "/audio/transcriptions"))
        short = dict(config, api_key="local07", model="whisper-local07")
        self.assertEqual(asr_backend.validate_asr_api_config(short)["model"], short["model"])
        for field, value in (("base_url", url + "/local008"), ("model", "whisper-local008")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "不能包含 API Key"):
                asr_backend.validate_asr_api_config(dict(config, api_key="local008", **{field: value}))

    def test_openai_batch_failure_policy(self):
        engine = asr_backend.ASRTranscriber(asr_engine="openai_api", asr_api_config={
            "base_url": "https://offline.invalid/v1", "api_key": "local-test-key", "model": "speech",
        })
        waveform = np.full(64000, 0.1, dtype=np.float32).view(Samples)
        spans = [TimeSpan(i, i + 1) for i in range(4)]

        def error(status):
            return HTTPError(engine.backend.url, status, "test", {}, io.BytesIO())

        def response(text):
            return io.BytesIO(json.dumps({"text": text, "language": "zh"}).encode())

        for code, attempts in ((401, 1), (403, 1), (503, 3)):
            with self.subTest(code=code), self.assertLogs(asr_backend.LOGGER, level="WARNING"), \
                    patch.object(engine.backend.opener, "open", side_effect=[error(code) for _ in spans]) as send:
                with self.assertRaisesRegex(asr_backend._ASRApiError, str(code)):
                    engine.transcribe_spans(None, spans, waveform=waveform)
                self.assertEqual((send.call_count, engine.last_batch_errors), (attempts, attempts))

        for code in (503, 429):
            replies = [response("我们走吧"), error(code), response("好的")]
            with self.subTest(partial_failure=code), self.assertLogs(asr_backend.LOGGER, level="WARNING"), \
                    patch.object(engine.backend.opener, "open", side_effect=replies):
                results = engine.transcribe_spans(None, spans[:3], waveform=waveform)
                self.assertEqual([(r.start, r.text) for r in results], [(0, "我们走吧"), (2, "好的")])
                self.assertEqual(engine.last_batch_errors, 1)
                self.assertEqual([r.diagnostics["asr_batch_errors"] for r in results], [1, 1])

    def test_whisper_punctuation_prompt_languages(self):
        from extractor.languages import whisper_punctuation_prompt

        self.assertIn("えっ、本当！？そうだよ。", whisper_punctuation_prompt("Japanese"))
        self.assertIn("标点符号", whisper_punctuation_prompt("zh"))
        self.assertEqual(whisper_punctuation_prompt("zh-hk"), whisper_punctuation_prompt("zh"))
        self.assertIn("exclamation marks", whisper_punctuation_prompt("en"))
        self.assertIn("느낌표", whisper_punctuation_prompt("ko"))
        for language in (None, "auto", "fr", "unknown"):
            with self.subTest(language=language):
                self.assertIsNone(whisper_punctuation_prompt(language))

    def test_transcript_punctuation(self):
        from extractor.languages import normalize_transcript_punctuation

        for language, raw, expected in (
            ("auto", "  ", ""),
            ("auto", "「ねえ,どこへ行くの」", "「ねえ、どこへ行くの？」"),
            ("ja", "そんな...嘘でしょ", "そんな……嘘でしょ！"),
            ("ja", "待って", "待って！"),
            ("ja", "吹かないでよ。お姉ちゃんこそ大学生にもなって、いちいち帰ってこないでよ。",
             "吹かないでよ！お姉ちゃんこそ大学生にもなって、いちいち帰ってこないでよ！"),
            ("ja", "ふざけないで", "ふざけないで！"),
            ("ja", "信じられない", "信じられない！"),
            ("ja", "ふざけないで。信じられない。", "ふざけないで！信じられない！"),
            ("ja", "大会が始まって", "大会が始まって。"),
            ("ja", "大会が始まって。", "大会が始まって。"),
            ("ja", "まって", "まって！"),
            ("ja", "ちょっとまって。", "ちょっとまって！"),
            ("ja", "待って。", "待って！"),
            ("ja", "本当ですか", "本当ですか？"),
            ("ja", "本当ですか。", "本当ですか？"),
            ("ja", "なんでここにいるの。", "なんでここにいるの？"),
            ("ja", "行くものか", "行くものか。"),
            ("ja", "行くのか。行くものか。", "行くのか？行くものか。"),
            ("ja", "わかってるよ。", "わかってるよ。"),
            ("ja", "明日は雨でしょう。", "明日は雨でしょう。"),
            ("ja", "いいかな。", "いいかな。"),
            ("ja", "いいかな", "いいかな？"),
            ("ja", "『えっ?!』", "『えっ！？』"),
            ("ja", "本当に！？いや・・・", "本当に！？いや……"),
            ("ja", "集合は10:30で、距離は62.5キロです", "集合は10:30で、距離は62.5キロです。"),
            ("zh", "别走!你听得到吗", "别走！你听得到吗？"),
            ("zh", "别走。你听得到吗。", "别走！你听得到吗？"),
            ("zh", "等等,你怎么来了", "等等，你怎么来了？"),
            ("zh", "有没有什么办法", "有没有什么办法？"),
            ("zh", "没有什么办法", "没有什么办法。"),
            ("zh", "没有什么办法。", "没有什么办法。"),
            ("zh", "你是谁？我不知道他是谁", "你是谁？我不知道他是谁。"),
            ("zh", "他说 Hello, world! 然后走了", "他说 Hello, world! 然后走了。"),
            ("zh", "小心", "小心！"),
            ("zh", "“真的？！不可能……”", "“真的？！不可能……”"),
            ("zh", "10:30", "10:30"),
            ("yue", "真係咩", "真係咩？"),
            ("yue", "真係咩。", "真係咩？"),
            ("ko", "같이 갈까", "같이 갈까?"),
            ("ko", "좋아요", "좋아요."),
            ("en", "We're ready for round 2", "We're ready for round 2."),
            ("en", "Hello, world!", "Hello, world!"),
            ("en", "OK", "OK"),
        ):
            with self.subTest(language=language, raw=raw):
                self.assertEqual(normalize_transcript_punctuation(raw, language), expected)
                self.assertEqual(normalize_transcript_punctuation(expected, language), expected)

        for raw, expected in (
            ("え?ちょっと待って", "え？ちょっと待って"),
            ("誰？ 私の。待って。えっ！うん……まだ", "誰？ 私の。待って！えっ！うん……まだ"),
        ):
            with self.subTest(raw=raw, ensure_terminal=False):
                self.assertEqual(normalize_transcript_punctuation(raw, "ja", ensure_terminal=False), expected)
                self.assertEqual(normalize_transcript_punctuation(expected, "ja", ensure_terminal=False), expected)

    def test_studio_direct_stt_normalizes_punctuation_for_detected_language(self):
        from launcher import studio_backend

        backend = Mock(spec=studio_backend.StudioBackend)
        backend._stt_ready = nullcontext()
        backend._get_vulkan_server.return_value.transcribe_wav_bytes.return_value = ("같이 갈까", "ko", [])
        with patch.object(studio_backend, "audio_file_to_wav16k_bytes", return_value=b"wav"), \
                patch.object(studio_backend, "load_settings") as load_settings, \
                patch.object(studio_backend, "_ASRApi") as api:
            api.return_value.send.return_value = {"text": "先生,本当?", "language": "ja"}
            for engine, expected, language in (("openai_api", "先生、本当？", "JA"),
                                               ("whisper_vulkan", "같이 갈까?", "KO")):
                with self.subTest(engine=engine):
                    settings = {"asr_engine": engine}
                    load_settings.return_value = settings
                    result = studio_backend.StudioBackend._request_direct_stt(backend, Path("clip.wav"), "auto", settings)
                    self.assertEqual(result, {"text": expected, "language": language})

    def test_whisper_batch_punctuation_prompt(self):
        from extractor.languages import whisper_punctuation_prompt
        from extractor.whisper_backend import FasterWhisperBackend

        backend = FasterWhisperBackend.__new__(FasterWhisperBackend)
        backend.model, backend.batch_size = object(), 1
        transcribe = Mock(return_value=([], None))
        pipeline = SimpleNamespace(transcribe=transcribe)
        module = SimpleNamespace(__version__="1.1.1", BatchedInferencePipeline=Mock(return_value=pipeline))
        waves = [np.zeros(160, dtype=np.float32)]
        with patch.dict(sys.modules, {"faster_whisper": module}):
            backend._batch(waves, "ja")
            self.assertEqual(transcribe.call_args.kwargs["initial_prompt"], whisper_punctuation_prompt("ja"))
            backend._batch(waves, "zh", initial_prompt="")
            self.assertEqual(transcribe.call_args.kwargs["initial_prompt"], whisper_punctuation_prompt("zh"))
            backend._batch(waves, "ja", initial_prompt="固有名詞の指定")
            self.assertEqual(transcribe.call_args.kwargs["initial_prompt"], "固有名詞の指定")
            backend._batch(waves, "auto")
            self.assertNotIn("initial_prompt", transcribe.call_args.kwargs)

    def test_english_only_whisper_skips_language_detection_in_auto_mode(self):
        from extractor.whisper_backend import FasterWhisperBackend

        backend = FasterWhisperBackend.__new__(FasterWhisperBackend)
        backend.device, backend.batch_size = "cpu", 1
        backend.model = SimpleNamespace(model=SimpleNamespace(is_multilingual=False),
                                        detect_language=Mock(return_value=("ja", 1.)))
        backend._batch = Mock(return_value=[{"text": "hello"}])
        backend.recognize_many([np.full(16000, .1, dtype=np.float32)], language="auto")
        backend.model.detect_language.assert_not_called()
        self.assertEqual(backend._batch.call_args.args[1], "en")

    def test_whisper_preserves_repetitions_and_mixed_timestamp_order(self):
        chunks = [{"text": "哈", "timestamp": [0, .15]}, {"text": "哈", "timestamp": [.15, .3]},
                  {"text": "真"}, {"text": "好", "timestamp": [.5, .8]}, {"text": "啊"}]
        parts = transcription.WhisperSegmenter._timed_parts_for_result(
            {"language": "zh", "chunks": chunks}, 0, 1, TimeSpan(0, 1))
        second = [("好", .5, .8, "zh"), ("呀", 1, 1.2, "zh")]
        result = transcription._deduplicate_timed_parts({(0, 0, 1): parts, (1, .4, 1.2): second})
        self.assertEqual("".join(word[0] for word in result), "哈哈真好啊呀")
        self.assertEqual([p.timing_estimated for p in parts], [False, False, True, False, True])
        self.assertEqual(parts[3][1:3], (.5, .8))

    def test_whisper_retries_voiced_missing_prefix_and_keeps_original_on_repetition(self):
        from extractor.stages.runner import attach_episode_transcripts

        def result(text, a, b):
            return {"text": text, "language": "ja", "chunks": [{"text": text, "timestamp": [a, b]}]}

        span = TimeSpan(2., 18.96)
        wave = np.full(19 * 16000, .1, dtype=np.float32).view(Samples)
        wave[round(10.24 * 16000):round(10.72 * 16000)] = 0
        original = result("最後の言葉だけ", 13.5, 16.8)
        original["chunks"].append({"text": "ね"})
        original["text"] = "未整列の文と最後の言葉だけね"
        for repeated, silent in ((False, False), (True, False), (False, True)):
            with self.subTest(repeated=repeated, silent=silent):
                samples = wave.copy()
                if silent:
                    samples[:round(15.5 * 16000)] = 0
                retry = [result("繰り返し" * 12 if repeated else "朝から駅で待っていた", .1, 7.8),
                         result("今日は最後の言葉だけね", .15, 8.45)]
                pipe = Mock()
                pipe.recognize_many.side_effect = [[original], retry]
                backend = SimpleNamespace(whisper_backend=Mock(return_value=pipe))
                with patch.dict(sys.modules, {"extractor.whisper_backend": backend}), patch.dict(os.environ), \
                        patch.object(transcription, "whisper_snapshot", return_value=Path("offline")):
                    fragments = transcription.WhisperSegmenter(device="cpu").transcribe_spans(
                        Path("offline.wav"), [span], waveform=samples, language="ja")
                pipe.close.assert_called_once()
                self.assertEqual(pipe.recognize_many.call_count, 1 if silent else 2)
                turn = CandidateSentence(span.start, span.end, "", accepted=True)
                attach_episode_transcripts([turn], fragments, forced_language="ja", normalize_punctuation=False)
                self.assertEqual((turn.start, turn.end, turn.accepted), (span.start, span.end, True))
                self.assertIn("transcription_text_mismatch", turn.diagnostics)
                mismatch, = turn.diagnostics["transcription_text_mismatch"]
                self.assertEqual(bool(mismatch.get("superseded")), not (silent or repeated))
                if not silent:
                    cuts = pipe.recognize_many.call_args.args[0]
                    self.assertEqual([len(part) for part in cuts], [round(8.48 * 16000)] * 2)
                    audit, = turn.diagnostics["transcription_coverage_retry"]
                    self.assertEqual(audit["adopted"], not repeated)
                    self.assertTrue(audit["original_estimated_parts"][0]["timing_estimated"])
                if silent or repeated:
                    self.assertEqual(turn.whisper_text, "最後の言葉だけね")
                    self.assertTrue(turn.diagnostics["timing_estimated"])
                    self.assertEqual(turn.diagnostics["estimated_word_timestamps"][0]["text"], "ね")
                else:
                    self.assertEqual(turn.whisper_text, "朝から駅で待っていた今日は最後の言葉だけね")
                    words = turn.diagnostics["word_timestamps"]
                    self.assertAlmostEqual(words[0]["start"], 2.1)
                    self.assertAlmostEqual(words[-1]["start"], 10.63)
                    self.assertLessEqual(words[-1]["end"], span.end)

    def test_sparse_whisper_retry_requires_uncovered_voice_and_real_timestamp_gain(self):
        segmenter = transcription.WhisperSegmenter
        samples = np.full(6 * 16000, .08, dtype=np.float32)
        pipe = Mock()
        pipe.recognize_many.return_value = [{"text": "没有真实的词时间戳"}, {"text": "不采用估算时间"}]
        original = [transcription._TimedPart("尾声", 1.2, 5., "zh")]
        selected, audit = segmenter._retry_partial_window(pipe, samples, 0., 6., original, "zh")
        self.assertIs(selected, original)
        self.assertEqual((audit["reason"], audit["adopted"]), ("sparse_leading_speech", False))
        self.assertEqual(audit["covered_after"], 0.)
        for start, end in ((0., 6.), (2.5, 4.99)):
            parts = [transcription._TimedPart("尾声", start, end, "zh")]
            _, audit = segmenter._retry_partial_window(pipe, samples[:round(end * 16000)], 0., end, parts, "zh")
            self.assertIsNone(audit)
        pipe.recognize_many.assert_called_once()

    def test_whisper_retry_must_preserve_the_original_words_at_their_time(self):
        samples = np.full(6 * 16000, .08, dtype=np.float32)
        original = [transcription._TimedPart("快去找医生！", 3.5, 5.8, "zh")]
        pipe = Mock()
        for prefix, tail, adopted in (("快去找医生", "欢迎订阅我们的频道", False),
                                      ("刚才那个人", "快去找医生", True)):
            with self.subTest(tail=tail):
                pipe.recognize_many.return_value = [
                    {"text": text, "chunks": [{"text": text, "timestamp": [.1, 2.9]}]}
                    for text in (prefix, tail)
                ]
                selected, audit = transcription.WhisperSegmenter._retry_partial_window(
                    pipe, samples, 0., 6., original, "zh")
                self.assertGreater(audit["covered_after"], audit["covered_before"])
                self.assertIs(audit["adopted"], adopted)
                if adopted:
                    self.assertEqual("".join(part[0] for part in selected), "刚才那个人快去找医生")
                else:
                    self.assertIs(selected, original)
                    self.assertEqual(audit["rejected"], "tail_text_mismatch")

    def test_remote_word_timing_is_explicit(self):
        words = whisper_vulkan._timed_words([{"word": "yes", "start": 0, "end": .25}])
        self.assertIs(words[0]["timing_estimated"], False)


class CheckpointTests(Workspace):
    def setUp(self):
        super().setUp()
        self.stack.enter_context(patch.multiple(common, OUTPUT_ROOT=self.root, WORK_ROOT=self.root / "work"))
        self.targets = [self.root / "first.wav", self.root / "second.wav"]
        self.ref = self.root / "ref.wav"
        for i, path in enumerate(self.targets + [self.ref], 1):
            sf.write(str(path), np.full(16000, i / 10), 16000)
        self.options = common.PipelineOptions(use_singing_detector=False, use_overlap_detector=False,
                                              cluster_cross_episode_pool=False)

    def checkpoint(self, mode="single", resume=None, **remote):
        return s07_export.BatchCheckpoint(
            mode, self.targets, [self.ref] if mode == "single" else [], [], self.options, common._noop_progress,
            resume_batch_dir=resume, reserved_batch_id=None, subtitles=None, audio_tracks=None,
            subtitle_tracks=None, disabled_subtitles=None, roles=None if mode == "single" else [], export_all=mode != "single",
            **remote,
        )

    def archive(self, directory, destination):
        state, manifest = s07_export.load_batch_checkpoint(directory)
        self.assertEqual(state["status"], "finalizing")
        self.assertEqual(state["completed_indexes"], [1, 2])
        self.assertEqual(state["mode"], manifest["mode"])
        self.assertTrue(s07_export.archive_ready(state))
        self.assertFalse(destination.exists())
        # Use the real writer saved before the call-site patch.
        self.writer(directory, destination)
        self.assertEqual(read_json(directory / "batch_state.json")["status"], "completed")
        with zipfile.ZipFile(destination) as archive:
            self.assertIn("batch_manifest.json", archive.namelist())
            self.assertNotIn("batch_state.json", archive.namelist())
            self.assertIsNone(archive.testzip())

    def test_runner_and_batch_choose_the_same_vob_and_mpg_audio_stream_without_probing_plain_audio(self):
        from extractor.stages import runner

        class Pipeline(runner.RunnerMethods, s01_media.S01MediaMethods):
            pass

        class BeforeDecode(Exception):
            pass

        containers = [self.root / "first.vob", self.root / "second.mpg"]
        self.targets = [*containers, self.targets[0], self.root / "music.mp3"]
        for path in self.targets:
            path.touch()
        streams = [dict(stream_index=1, language="eng", default=True), dict(stream_index=4, language="jpn")]
        probe = Mock(return_value={"audio": streams})
        decode = Mock(side_effect=BeforeDecode)
        pipeline = Pipeline()
        pipeline.options = self.options
        pipeline._invalidate_changed_tail_scorer = Mock()
        pipeline._prepare_references = Mock(return_value=([self.ref], [1.0], True))
        with patch.object(runner, "media_cache_dependencies", return_value={}), \
                patch.multiple(common, probe_media_streams=probe, normalize_audio=decode, MODEL_POOL=Mock(),
                               media_cache_hit=Mock(return_value=None), media_cache_dir=Mock(return_value=self.root)):
            batch = self.checkpoint()
            self.assertCountEqual([call.args[0] for call in probe.call_args_list], containers)
            self.assertEqual(batch.audio_tracks, {path: 4 for path in containers})
            self.assertEqual(batch.state["audio_tracks"], {str(path): 4 for path in containers})
            probe.reset_mock()
            for target in self.targets:
                with self.subTest(target=target.name):
                    with self.assertRaises(BeforeDecode):
                        pipeline.run([self.ref], target, job_id="decode-" + target.name, disable_subtitle=True)
                    self.assertEqual(decode.call_args.args[0], target)
                    self.assertEqual(decode.call_args.kwargs.get("audio_stream_index"), batch.audio_tracks.get(target))
            self.assertCountEqual([call.args[0] for call in probe.call_args_list], containers)

    def test_shared_work_and_output_root_only_cleans_scratch_files(self):
        from extractor.stages.runner import cleanup_work

        with patch.object(common, "WORK_ROOT", common.OUTPUT_ROOT):
            paths = s01_media.S01MediaMethods()._job_paths("job")
            paths["output"].mkdir()
            result = paths["output"] / "voice.wav"
            result.write_bytes(b"finished")
            paths["root"].mkdir(parents=True)
            paths["normalized_target"].touch()
            cleanup_work(paths["root"], paths["output"])
            self.assertFalse(paths["root"].exists())
            with self.assertLogs(common.LOGGER, level="WARNING"):
                cleanup_work(paths["output"], paths["output"])
            self.assertEqual(result.read_bytes(), b"finished")

    def test_single_resume_rejects_mode_and_same_size_input_changes(self):
        source = self.targets[0]
        sf.write(str(source), np.zeros(3 * 1024 * 512, dtype=np.int16), 16000)
        cp = self.checkpoint()
        state = read_json(cp.directory / "batch_state.json")
        self.assertEqual(state["mode"], "single")
        with self.assertRaisesRegex(ValueError, "模式"):
            self.checkpoint("zero_ref", cp.directory)
        with patch.object(self.options, "export_sample_rate", 44100), self.assertRaisesRegex(ValueError, "export_sample_rate"):
            self.checkpoint(resume=cp.directory)
        fingerprint = state["input_fingerprints"][str(source)]
        self.assertEqual(fingerprint["sha256"], hashlib.sha256(source.read_bytes()).hexdigest())
        state["input_fingerprints"][str(source)] = {"size": fingerprint["size"], "sample_sha256": "a" * 64}
        with self.assertRaisesRegex(ValueError, "完整 SHA-256"):
            s07_export.validate_batch_fingerprints(state)
        original = source.stat()
        with source.open("r+b") as stream:
            stream.seek(original.st_size // 2)
            stream.write(b"\x01")
        os.utime(source, ns=(original.st_atime_ns, original.st_mtime_ns))
        self.assertNotEqual(media_cache.file_fingerprint(source)["sha256"], fingerprint["sha256"])
        with self.assertRaisesRegex(ValueError, "指纹"):
            self.checkpoint(resume=cp.directory)

    def test_windows_resume_and_archive_match_target_names_case_insensitively(self):
        source = self.targets[0].rename(self.root / "EP01.mkv")
        self.targets = [source]
        with patch.object(common, "probe_media_streams", return_value={"audio": []}):
            cp = self.checkpoint()
        root = cp.directory
        episode = root / "001_EP01"
        (episode / "audio").mkdir(parents=True)
        row = dict(start=0, end=1, accepted=True, text="旧稿", audio_file="audio/1.wav")
        (episode / row["audio_file"]).write_bytes(source.read_bytes())
        child = dict(target="ep01.MKV", sentences=[row])
        write_json(episode / "manifest.json", child)
        saved = dict(row, target_index=1, target=source.name, source_media=str(source),
                     audio_file="001_EP01/audio/1.wav", text="工作台新稿")
        summary = dict(target="ep01.MKV", output_dir=episode.name)
        manifest = dict(batch_id=root.name, mode="single", targets=[summary], sentences=[saved])
        s07_export._write_transcript_files(root, [saved], mode="single")
        cp.save("finalizing", [1])
        with patch.object(os.path, "normcase", ntpath.normcase):
            write_json(root / "batch_manifest.json", dict(manifest, targets=[dict(summary, target="EP02.mkv")]))
            with self.assertRaisesRegex(ValueError, "批次清单"):
                s07_export.recover_batch_checkpoint(root)
            with self.assertRaisesRegex(ValueError, "已提交集的清单"):
                s07_export._read_child_manifest(episode, "EP02.mkv")

            write_json(root / "batch_manifest.json", manifest)
            state, recovered = s07_export.recover_batch_checkpoint(root)
            self.assertEqual(recovered, manifest)
            self.assertEqual(s07_export._read_child_manifest(episode, source.name), child)
            result = s07_export.resume_archive(root, self.root, state, recovered)
        with zipfile.ZipFile(result.archive_path) as archive:
            self.assertEqual(json.loads(archive.read("001_EP01/manifest.json"))["sentences"][0]["text"], saved["text"])

    def test_resume_binds_available_filters_without_rejecting_legacy_checkpoints(self):
        class BeforeMedia(Exception):
            pass

        pipeline = multi.MultiSpeakerMethods()
        pipeline.options = common.PipelineOptions(use_diarization=False, use_stt=True)
        (self.root / "model.pt").touch()
        missing = self.root / "missing"
        # Stop after the real checkpoint has been created or reopened, before loading any model.
        self.stack.enter_context(patch.object(multi, "work_directory", side_effect=BeforeMedia))
        self.stack.enter_context(patch.multiple(common, VAD_MODEL=self.root, PANNS_MODEL=self.ref, OVERLAP_MODEL=self.ref))
        self.stack.enter_context(patch("extractor.config.PANNS_LABELS", self.ref))
        for mode, uvr, changed in (("stt_only", missing, "VAD_MODEL"), ("preprocess", self.ref, "OVERLAP_MODEL")):
            with self.subTest(mode=mode), patch.object(common, "UVR_MODEL", uvr):
                directory = self.root / new_batch_id()
                with self.assertRaises(BeforeMedia):
                    pipeline.run_multi_many([], self.targets, reserved_batch_id=directory.name)
                path = directory / "batch_state.json"
                state = read_json(path)
                self.assertEqual(state["mode"], mode)
                full = mode == "preprocess"
                self.assertEqual(state["effective_filters"], {
                    "use_vad": True, "use_uvr": full, "use_singing": full, "use_overlap": full,
                })
                with self.assertRaises(BeforeMedia):
                    pipeline.run_multi_many([], self.targets, resume_batch_dir=directory)
                with patch.object(common, changed, missing):
                    with self.assertRaisesRegex(ValueError, "过滤器不一致"):
                        pipeline.run_multi_many([], self.targets, resume_batch_dir=directory)
                    del state["effective_filters"]
                    state["options"]["branch_validation"] = True
                    write_json(path, state)
                    with self.assertRaises(BeforeMedia):
                        pipeline.run_multi_many([], self.targets, resume_batch_dir=directory)

    def test_resume_binds_remote_models_and_endpoints_but_allows_key_rotation(self):
        self.options = common.PipelineOptions(asr_engine="openai_api", use_llm_correction=True)
        services = {
            "asr_api_config": dict(base_url="https://asr.example/v1", model="transcriber", api_key="private-asr"),
            "llm_config": dict(base_url="https://llm.example/v1", model="editor", api_key="private-llm"),
        }
        directory = self.checkpoint(**services).directory
        state = read_json(directory / "batch_state.json")
        self.assertEqual(set(state["remote_fingerprints"]), {"asr", "llm"})
        for config in services.values():
            self.assertNotIn(config["api_key"], json.dumps(state))
            config["api_key"] += "-rotated"
        resumed = self.checkpoint(resume=directory, **services)
        self.assertEqual(resumed.state["remote_fingerprints"], state["remote_fingerprints"])
        for name, config in services.items():
            for field, value in (("model", "replacement"), ("base_url", "https://other.example/v1")):
                changed = {**services, name: {**config, field: value}}
                with self.subTest(service=name, field=field), self.assertRaisesRegex(ValueError, name[:3].upper()):
                    self.checkpoint(resume=directory, **changed)

    def empty_child(self, refs, target, *, job_id, _episode_output, **kwargs):
        output = _episode_output
        output.mkdir()
        manifest = output / "manifest.json"
        write_json(manifest, {"target": target.name, "sentences": []})
        return PipelineResult(job_id, output, output.with_suffix(".zip"), [], [], manifest, output / "transcript.srt")

    def test_single_resume_reuses_committed_child_and_replaces_uncommitted_tree(self):
        cp = self.checkpoint()
        folder = cp.directory / "001_first"
        (folder / "audio").mkdir(parents=True)
        (folder / "audio" / "take.wav").write_bytes(self.targets[0].read_bytes())
        row = dict(audio_file="audio/take.wav", start=0, end=1, accepted=True, text="", language="auto",
                   diagnostics={"transcript_pending": True})
        old = dict(row, audio_file="audio/again.wav", text="旧台词", whisper_text="旧识别", language="zh",
                   diagnostics={"language_code": "zh"})
        (folder / old["audio_file"]).write_bytes(self.targets[0].read_bytes())
        write_json(folder / "manifest.json", {"target": "first.wav", "sentences": [row, old]})
        # The workbench writes its transcript only to the batch snapshot.
        saved = dict(row, target="first.wav", target_index=1, audio_file="001_first/audio/take.wav",
                     text="補完した台詞", language="ja", language_code="ja")
        revised = dict(saved, audio_file="001_first/audio/again.wav", text="再認識した台詞",
                       whisper_text="再認識した台詞", diagnostics={"transcript_pending": False})
        write_json(cp.directory / "batch_manifest.json", {
            "batch_id": cp.directory.name, "mode": "single", "sentences": [saved, revised],
            "targets": [{"target": "first.wav"}],
        })
        cp.save("running", [1])
        stale = cp.directory / "002_second"
        stale.mkdir()
        (stale / "stale.wav").touch()
        backup = cp.directory / "002_人工备份" / "take.wav"
        backup.parent.mkdir()
        backup.write_bytes(b"manual take")

        def child(refs, target, **kwargs):
            self.assertEqual(target, self.targets[1])
            self.assertFalse(stale.exists())
            return self.empty_child(refs, target, **kwargs)

        pipeline = s07_export.S07ExportMethods()
        pipeline.options, pipeline.run = self.options, Mock(side_effect=child)
        self.writer = s07_export.write_batch_archive
        with patch.object(s07_export, "write_batch_archive", side_effect=self.archive) as writer:
            result = pipeline.run_many([self.ref], self.targets, resume_batch_dir=cp.directory)
        writer.assert_called_once()
        pipeline.run.assert_called_once()
        self.assertEqual([r.output_dir for r in result.results], [folder, stale])
        restored = read_json(result.manifest_path)["sentences"]
        self.assertEqual([(r["text"], r["whisper_text"], r["language"], r["language_code"]) for r in restored],
                         [(r["text"], r["text"], "ja", "ja") for r in (saved, revised)])
        for row in restored:
            self.assertIs(row["diagnostics"]["transcript_pending"], False)
        self.assertFalse((stale / "stale.wav").exists())
        self.assertEqual(backup.read_bytes(), b"manual take")

    def test_single_resume_new_zip_root_survives_a_second_interruption(self):
        cp = self.checkpoint()
        output = self.root / "elsewhere"
        unrelated = output / f"{cp.directory.name}_002" / "manual.wav"
        unrelated.parent.mkdir(parents=True)
        unrelated.write_bytes(b"someone else's audio")
        pending = cp.directory / "002_second"
        pipeline = s07_export.S07ExportMethods()
        pipeline.options = self.options

        def first_attempt(refs, target, **kwargs):
            self.assertEqual(kwargs["_episode_output"].parent, cp.directory)
            if target == self.targets[1]:
                kwargs["_episode_output"].mkdir()
                (pending / "unfinished.wav").touch()
                raise InterruptedError("interrupted during second episode")
            return self.empty_child(refs, target, **kwargs)

        with patch.object(common, "OUTPUT_ROOT", output):
            pipeline.run = first_attempt
            with self.assertLogs(common.LOGGER, level="ERROR"), self.assertRaises(InterruptedError):
                pipeline.run_many([self.ref], self.targets, resume_batch_dir=cp.directory)
            self.assertEqual(read_json(cp.directory / "batch_state.json")["completed_indexes"], [1])
            pipeline.run = Mock(side_effect=self.empty_child)
            batch = pipeline.run_many([self.ref], self.targets, resume_batch_dir=cp.directory)
        pipeline.run.assert_called_once()
        self.assertEqual(pipeline.run.call_args.kwargs["_episode_output"], pending)
        self.assertFalse((pending / "unfinished.wav").exists())
        self.assertEqual(unrelated.read_bytes(), b"someone else's audio")
        self.assertEqual(batch.archive_path, output / f"{cp.directory.name}.zip")
        with zipfile.ZipFile(batch.archive_path) as archive:
            self.assertEqual(json.loads(archive.read("batch_manifest.json"))["target_count"], 2)

    def test_resume_and_archive_only_recovery_refresh_episode_transcripts(self):
        self._check_transcript_recovery(["续跑主句", "续跑余句"], ["归档主句", "归档余句"])

    def test_empty_retranscription_supersedes_stale_episode_text_on_resume_and_archive(self):
        self.assertTrue(s07_export._has_transcript({"text": "", "stt_pending": False}))
        self.assertFalse(s07_export._has_transcript({"text": "", "stt_pending": True}))
        # Clear a different previously nonempty transcript on each recovery path.
        self._check_transcript_recovery(["续跑主句", ""], ["", "归档余句"])

    def _check_transcript_recovery(self, resumed, archived):
        self.options.export_all_sentences = True
        cp = self.checkpoint()
        root = cp.directory
        episode = root / "001_first"
        rows = [
            dict(start=0, end=1, text="旧主句", accepted=True, audio_file="audio/1.wav", text_file="text/1.txt"),
            dict(start=1, end=2, text="旧余句", accepted=False, audio_file="remaining_audio/1.wav",
                 text_file="remaining_text/1.txt", diagnostics={"remaining_sentence_export": True}),
        ]
        for row in rows:
            row.update(whisper_text="旧识别", language="zh")
            wav, txt = (episode / row[k] for k in ("audio_file", "text_file"))
            wav.parent.mkdir(parents=True)
            txt.parent.mkdir()
            wav.write_bytes(self.targets[0].read_bytes())
            txt.write_bytes(row["text"].encode("utf-8"))
        write_json(episode / "manifest.json", dict(target="first.wav", sentences=rows))
        write_json(episode / "remaining_manifest.json", dict(count=1, sentences=rows[1:]))
        s07_export._write_transcript_files(episode, rows)
        manifest = dict(batch_id=root.name, mode="single", targets=[dict(target="first.wav", output_dir=episode.name)],
                        sentences=[dict(r, target="first.wav", target_index=1,
                                        audio_file=f"{episode.name}/{r['audio_file']}",
                                        text_file=f"{episode.name}/{r['text_file']}") for r in rows])
        pipeline = s07_export.S07ExportMethods()
        pipeline.options, pipeline.run = self.options, self.empty_child

        # A second workbench edit after the final snapshot must also reach an archive-only retry.
        for status, texts, language in (("running", resumed, "ja"), ("finalizing", archived, "en")):
            with self.subTest(status=status):
                for row, text in zip(manifest["sentences"], texts):
                    row.update(text=text, whisper_text=text, language=language, stt_pending=False)
                write_json(root / "batch_manifest.json", manifest)
                if status == "running":
                    cp.save(status, [1])
                    result = pipeline.run_many([self.ref], self.targets, resume_batch_dir=root)
                else:
                    cp.save(status, [1, 2])
                    result = s07_export.resume_archive(root, self.root, *s07_export.load_batch_checkpoint(root))
                manifest = read_json(result.manifest_path)
                child = read_json(episode / "manifest.json")["sentences"]
                for records in (manifest["sentences"], child):
                    self.assertEqual([(r["text"], r["whisper_text"], r["language"]) for r in records],
                                     [(text, text, language) for text in texts])
                self.assertEqual(read_json(episode / "remaining_manifest.json"), dict(count=1, sentences=child[1:]))
                for original, updated in zip(rows, child):
                    for key in ("audio_file", "text_file"):
                        self.assertEqual(updated[key], original[key])
                    self.assertEqual((episode / updated["text_file"]).read_text(encoding="utf-8"), updated["text"])
                for directory, prefix, title in ((root, "batch_", "[first.wav] "), (episode, "", "")):
                    with (directory / f"{prefix}manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
                        self.assertEqual([r["text"] for r in csv.DictReader(stream)], texts)
                    srt = (directory / f"{prefix}transcript.srt").read_text(encoding="utf-8")
                    self.assertEqual(srt.splitlines(), ["1", "00:00:00,000 --> 00:00:01,000", title + texts[0]])
                with zipfile.ZipFile(result.archive_path) as archive:
                    for path in [result.manifest_path, root / "batch_manifest.csv", result.transcript_path,
                                 episode / "manifest.json", episode / "manifest.csv", episode / "transcript.srt",
                                 episode / "remaining_manifest.json", *(episode / r["text_file"] for r in rows)]:
                        self.assertEqual(archive.read(path.relative_to(root).as_posix()), path.read_bytes())

    def test_multi_target_resume_refreshes_only_committed_role_transcripts(self):
        class Pipeline(multi.MultiSpeakerMethods, s01_media.S01MediaMethods):
            device = "cpu"

        pipeline = Pipeline()
        pipeline.options = self.options
        other_ref = self.root / "other.wav"
        sf.write(str(other_ref), np.full(16000, .4), 16000)
        roles = [common.TargetRoleSpec("Alice", (self.ref,)), common.TargetRoleSpec("Bob", (other_ref,))]
        cp = s07_export.BatchCheckpoint(
            "multi_target", self.targets, roles[0].references, [], self.options, common._noop_progress,
            resume_batch_dir=None, reserved_batch_id=None, subtitles=None, audio_tracks=None,
            subtitle_tracks=None, disabled_subtitles=None, roles=roles,
        )
        root = cp.directory
        episode = root / "Alice" / "001_first"
        row = dict(start=0, end=1, accepted=True, text="旧稿", audio_file="audio/1.wav", text_file="text/1.txt")
        for key, data in (("audio_file", self.targets[0].read_bytes()), ("text_file", row["text"].encode())):
            file = episode / row[key]
            file.parent.mkdir(parents=True)
            file.write_bytes(data)
        write_json(episode / "manifest.json", dict(target="first.wav", sentences=[row]))
        s07_export._write_transcript_files(episode, [row])
        saved = dict(row, target="first.wav", target_index=1, speaker_label="Alice", speaker_kind="target",
                     audio_file="Alice/001_first/audio/1.wav", text_file="Alice/001_first/text/1.txt", text="续跑新稿")
        # The batch snapshot can be one episode ahead of the durable commit. Its child is incomplete.
        pending = root / "Bob" / "002_second"
        pending.mkdir(parents=True)
        (pending / "manifest.json").write_bytes(b"{")
        stale = dict(saved, target="second.wav", target_index=2, speaker_label="Bob", text="未提交稿",
                     audio_file="Bob/002_second/audio/1.wav", text_file="Bob/002_second/text/1.txt")
        write_json(root / "batch_manifest.json", dict(
            batch_id=root.name, mode="multi_target", targets=[dict(target=p.name) for p in self.targets],
            sentences=[saved, stale],
        ))
        cp.save("running", [1])

        # A silent cached stem lets the pending episode finish without loading any models.
        completed = Mock()
        with patch.dict(os.environ, VOICE_EXTRACT_PERSIST_CACHE="1"), \
                patch.object(pipeline, "_prepare_shared_reference_clips", return_value=({}, [], [])), \
                patch.object(multi, "media_cache_dependencies", return_value={}), \
                patch.multiple(common, MODEL_POOL=Mock(), media_cache_hit=Mock(return_value=self.root),
                               load_media_cache=Mock(return_value=dict(target_duration=1, pre_singing_spans=[])),
                               load_mono=Mock(return_value=np.zeros(16000).view(Samples))), \
                self.assertLogs(common.LOGGER, level="WARNING"):
            result = pipeline.run_multi_many(roles, self.targets, resume_batch_dir=root, on_episode_complete=completed)
        completed.assert_called_once()
        self.assertEqual(completed.call_args.args[0]["episode_index"], 2)
        self.assertFalse(pending.exists())
        restored, = read_json(result.manifest_path)["sentences"]
        self.assertEqual((restored["target_index"], restored["text"]), (1, saved["text"]))
        child, = read_json(episode / "manifest.json")["sentences"]
        self.assertEqual((child["text"], child["text_file"]), (saved["text"], row["text_file"]))
        self.assertEqual((episode / row["text_file"]).read_text(encoding="utf-8"), saved["text"])
        with (episode / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
            self.assertEqual([r["text"] for r in csv.DictReader(stream)], [saved["text"]])
        self.assertEqual((episode / "transcript.srt").read_text(encoding="utf-8").splitlines(),
                         ["1", "00:00:00,000 --> 00:00:01,000", saved["text"]])
        with zipfile.ZipFile(result.archive_path) as archive:
            self.assertEqual(archive.read(saved["text_file"]).decode(), saved["text"])

    def test_desktop_zip_resume_publishes_staged_snapshot_before_archiving(self):
        cp = self.checkpoint("zero_ref")
        staging = cp.directory / "_reorg_staging"
        snapshot = staging / "_snapshot"
        snapshot.mkdir(parents=True)
        cp.save("finalizing", [1, 2], destination=snapshot, ready=True)
        manifest = dict(batch_id=cp.directory.name, mode="zero_ref", sentences=[],
                        targets=[{"target": p.name} for p in self.targets])
        write_json(snapshot / "batch_manifest.json", manifest)
        (snapshot / "batch_manifest.csv").touch()
        (snapshot / "batch_transcript.srt").touch()
        write_json(staging / "_publish.json", {"prefix": ".", "old": [], "new": []})
        request = self.root / "resume.json"
        write_json(request, {"resume_batch_dir": str(cp.directory), "output_root": str(self.root)})
        with patch.object(sys, "path", sys.path.copy()), patch.object(sys, "argv", ["desktop_worker", str(request)]), \
                patch.dict(os.environ), patch.dict(sys.modules, {"extractor.pipeline": None}):
            import desktop_worker
            with patch.object(desktop_worker, "emit") as emit, \
                    patch.object(s07_export, "recover_batch_checkpoint", wraps=s07_export.recover_batch_checkpoint) as recover:
                self.assertEqual(desktop_worker.main(), 0, emit.call_args)
            recover.assert_called_once_with(cp.directory)
        self.assertFalse(staging.exists())
        with zipfile.ZipFile(cp.directory.with_suffix(".zip")) as archive:
            self.assertEqual(json.loads(archive.read("batch_manifest.json")), manifest)

    def test_zip_replace_failure_preserves_finalizing_and_resumes(self):
        directory = self.root / new_batch_id()
        destination = directory.with_suffix(".zip")
        with zipfile.ZipFile(destination, "w") as archive:
            archive.writestr("previous.txt", b"previous export")
        previous = destination.read_bytes()
        pipeline = s07_export.S07ExportMethods()
        pipeline.options, pipeline.run = self.options, Mock(side_effect=self.empty_child)
        replace = os.replace
        locked = True

        def replace_once(src, dst, **kwargs):
            nonlocal locked
            if locked and Path(dst) == destination:
                locked = False
                raise PermissionError("ZIP in use")
            return replace(src, dst, **kwargs)

        with ExitStack() as stack:
            stack.enter_context(patch.object(os, "replace", replace_once))
            # Python 3.9 caches os.replace on pathlib's shared accessor.
            if hasattr(destination, "_accessor"):
                stack.enter_context(patch.object(destination._accessor, "replace", os.replace))
            with self.assertLogs(common.LOGGER, level="ERROR"), self.assertRaisesRegex(PermissionError, "ZIP in use"):
                pipeline.run_many([self.ref], self.targets, reserved_batch_id=directory.name)

        self.assertEqual(destination.read_bytes(), previous)
        state = read_json(directory / "batch_state.json")
        self.assertEqual(state["status"], "finalizing")
        self.assertEqual(state["completed_indexes"], [1, 2])

        unrelated = self.root / "someone_else.zip"
        unrelated.write_bytes(previous)
        with self.assertRaisesRegex(FileExistsError, "拒绝覆盖"):
            s07_export.write_batch_archive(directory, unrelated)
        self.assertEqual(unrelated.read_bytes(), previous)
        self.assertEqual(read_json(directory / "batch_state.json"), state)

        pipeline.run.reset_mock()
        result = pipeline.run_many([self.ref], self.targets, resume_batch_dir=directory)
        pipeline.run.assert_not_called()
        with zipfile.ZipFile(destination) as archive:
            self.assertIsNone(archive.testzip())
            self.assertNotIn("previous.txt", archive.namelist())
            self.assertEqual(archive.read("batch_manifest.json"), result.manifest_path.read_bytes())
        self.assertEqual(read_json(directory / "batch_state.json")["status"], "completed")

    def _multi_export_pipeline(self, acoustic_spans, review_spans=()):
        from extractor import audio_mastering
        from extractor.stages import dual_track, s04_features

        class Pipeline(multi.MultiSpeakerMethods, s01_media.S01MediaMethods):
            device = "cpu"

        pipeline = Pipeline()
        pipeline.options = self.options
        self.options.use_stt = self.options.use_shot_boundaries = False
        roles = [common.TargetRoleSpec("Alice", (self.ref,)), common.TargetRoleSpec("Bob", (self.targets[1],))]
        clips = {role.name: (role.references, role.references) for role in roles}
        pipeline._prepare_shared_reference_clips = Mock(return_value=(clips, [], []))
        pipeline._merge_short_silence_same_speaker = Mock(return_value=acoustic_spans)
        pipeline._split_micro_window_changes = Mock(return_value=acoustic_spans)
        pipeline._invalidate_changed_tail_scorer = Mock()
        pipeline._finish_transcripts = Mock()
        pipeline._write_outputs = Mock(return_value=(None, None, None))
        vad = [[s.start, s.end] for s in acoustic_spans]
        cache = dict(target_duration=5, initial_vad=vad, raw_initial_vad=[], detector_spans=vad, pre_singing_spans=[])
        wave = (.05 * np.sin(2 * np.pi * 220 * np.arange(80000) / 16000)).astype(np.float32).view(Samples)
        stem = self.root / "target_vocals.wav"
        sf.write(str(stem), np.asarray(wave), 16000)
        enter = self.stack.enter_context
        enter(patch.dict(os.environ, VOICE_EXTRACT_PERSIST_CACHE="1"))
        enter(patch.object(multi, "media_cache_dependencies", return_value={}))
        enter(patch.multiple(common, media_cache_hit=Mock(return_value=self.root), load_media_cache=Mock(return_value=cache),
                             load_mono=Mock(return_value=wave), MODEL_POOL=Mock(), FunASRTools=Mock(),
                             DualSpeakerVerifier=Mock(), PitchRegisterGuard=Mock(), SubtitleJoinGuard=Mock()))
        enter(patch.object(s04_features.FrameFeatureStage, "run", return_value=ExitStack()))
        enter(patch.object(dual_track, "run_tracks", return_value=SimpleNamespace(accepted=[], review_spans=review_spans)))
        enter(patch.object(audio_mastering, "prepare_masters", return_value=(stem, None)))
        enter(patch.object(multi, "write_batch_archive"))
        return pipeline, roles

    def test_multi_target_raw_cues_protect_padding_without_entering_remaining_sentences(self):
        from extractor.stages import dual_track

        acoustic, reviewed, raw = TimeSpan(0, 1.5), TimeSpan(3, 4.5), TimeSpan(1, 3.5)
        pipeline, roles = self._multi_export_pipeline([acoustic], [reviewed])
        self.options.export_all_sentences = True
        target = self.targets[0]
        target.with_suffix(".srt").write_bytes(b"1\n00:00:01,000 --> 00:00:03,500\noverlap\n")
        guide = subtitles.SubtitleGuide([subtitles.SubtitleCue(1, raw.start, raw.end, "重叠对白")],
                                        "episode.srt", aligned=True, anchors=[(0, 0), (5, 0)])
        with patch.object(common.SubtitleGuide, "load", return_value=guide), \
                patch.object(common.SubtitleGuide, "calibrate"), patch.object(dual_track, "cue_units", return_value=[raw]), \
                patch.object(acoustic_qc, "apply_safe_export_padding") as pad:
            result = pipeline.run_multi_many(roles, [target])
        self.assertEqual(result.mode, "multi_target")
        self.assertIn(raw, pad.call_args.kwargs["other_speech_spans"])
        # The raw cue bridges the two clean turns with 1.5 seconds of overlapping dialogue.
        remaining, = result.results
        self.assertEqual([(c.start, c.end) for c in remaining.rejected], [(0, 1.5), (3, 4.5)])
        self.assertTrue(all(c.diagnostics["remaining_sentence_export"] for c in remaining.rejected))

    def test_target_plus_all_forwards_video_export_for_accepted_discovered_and_minor_speakers(self):
        spans = [TimeSpan(0, 1.5), TimeSpan(3, 4.5)]
        pipeline, roles = self._multi_export_pipeline(spans)
        self.options.export_video_clips = True
        vector = np.array([1., 0.], dtype=np.float32)
        pipeline._prepare_discovery_pool_spans = Mock(return_value=spans)
        pipeline._discover_remaining_speakers = Mock(return_value=[
            multi._export_cluster(i, [span], [(vector, vector, None, None)], minor=(i == 2))
            for i, span in enumerate(spans, 1)
        ])
        result = pipeline.run_multi_many(roles, [self.targets[0]], export_all_speakers=True)
        self.assertEqual(result.mode, "target_plus_all")
        exported = {}
        for call in pipeline._write_outputs.call_args_list:
            candidate, = call.args[0]
            self.assertTrue(candidate.accepted)
            exported[candidate.diagnostics["speaker_kind"]] = call.kwargs["export_video_override"]
        self.assertEqual(exported, {"discovered": True, "minor": True})

    def test_discovery_keeps_exact_minimum_after_subtraction_cue_split_and_embedding_filter(self):
        pipeline = multi.MultiSpeakerMethods()
        pipeline.options = self.options
        wave = np.full(12 * 16000, .08, dtype=np.float32).view(Samples)
        exact = TimeSpan(10., 10.85)
        short = TimeSpan(11., 11.85 - 1 / 16000)
        pool = pipeline._subtract_claimed_spans([TimeSpan(9., 10.85), short], [TimeSpan(9., 10.)], .85)
        self.assertEqual(pool, [exact])
        with patch.object(common.torch, "as_tensor", lambda a: a, create=True):
            for guide in (None, SimpleNamespace(aligned=True, cues=[])):
                selected = pipeline._prepare_discovery_pool_spans(
                    [*pool, short], wave, None, guide, [], min_output_seconds=.85)
                self.assertEqual(selected, [exact])
        vector = np.array([1., 0.], dtype=np.float32)
        pipeline._discovery_vectors = Mock(return_value=[(vector, vector, None, None)])
        pipeline._matches_global_exclusion = Mock(return_value="排除角色")
        rejected = []
        pipeline._discover_remaining_speakers([exact, short], wave, None, None, [], rejected, min_output_seconds=.85)
        self.assertEqual(pipeline._discovery_vectors.call_args.args[0], [exact])
        self.assertEqual(rejected[0].diagnostics["global_exclusion_role"], "排除角色")

    def test_cached_acoustic_evidence_still_checks_uncovered_subtitle_audio(self):
        from extractor.stages import s03_guards, s04_features

        class Pipeline(multi.MultiSpeakerMethods, s01_media.S01MediaMethods, s03_guards.S03GuardsMethods):
            device = "cpu"

        class BeforeEmbeddings(Exception):
            pass

        pipeline = Pipeline()
        pipeline.options = common.PipelineOptions(use_shot_boundaries=False, cluster_cross_episode_pool=False)
        target = self.targets[0]
        wave = np.full(7 * 16000, .1, dtype=np.float32).view(Samples)
        wave[6 * 16000:] = 0.
        sf.write(str(target), np.asarray(wave), 16000)
        target.with_suffix(".srt").write_bytes(
            b"1\n00:00:00,000 --> 00:00:01,000\ncovered\n\n"
            b"2\n00:00:01,500 --> 00:00:02,500\nsong\n\n3\n00:00:03,000 --> 00:00:04,000\noverlap\n"
        )
        covered, song, overlap = TimeSpan(0, 1), TimeSpan(1.5, 2.5), TimeSpan(3, 4)
        soft_cue, soft_voice, silent = TimeSpan(4.25, 5.75), TimeSpan(4.5, 5.5), TimeSpan(6., 7.)
        cues = [covered, song, overlap, soft_cue, silent]
        cache = dict(target_duration=7, initial_vad=[[0, 1]], raw_initial_vad=[], detector_spans=[[0, 1]],
                     pre_singing_spans=[], residual_singing=[], overlap_evidence=[])
        detectors = {common.PANNS_MODEL: Mock(), common.OVERLAP_MODEL: Mock()}
        detectors[common.PANNS_MODEL].clean_spans.return_value = ([], [song])
        detectors[common.OVERLAP_MODEL].clean_spans.return_value = ([], [overlap])
        pipeline._merge_short_silence_same_speaker = Mock(return_value=[covered])
        pipeline._split_micro_window_changes = Mock(side_effect=lambda spans, *_args, **_kwargs: list(spans))
        pipeline._prepare_discovery_pool_spans = Mock(side_effect=lambda spans, *_args, **_kwargs: list(spans))
        pipeline._discover_remaining_speakers = Mock(side_effect=BeforeEmbeddings)
        enter = self.stack.enter_context
        enter(patch.dict(os.environ, VOICE_EXTRACT_PERSIST_CACHE="1"))
        enter(patch.object(multi, "media_cache_dependencies", return_value={}))
        guide = Mock(aligned=True)
        guide.cues = [SimpleNamespace(span=s, kind="speech", text="对白") for s in cues]
        guide.cue_span.side_effect = lambda cue: cue.span
        guide.overlapping_speech_spans.return_value = []
        vad = Mock()
        vad.vad_waveforms.return_value = {
            0: [TimeSpan(.75, 1.75)], 1: [TimeSpan(.75, 1.75)], 2: [TimeSpan(1., 2.)], 3: [],
        }
        enter(patch.object(common.SubtitleGuide, "load", return_value=guide))
        enter(patch.object(common.torch, "nn", SimpleNamespace(functional=SimpleNamespace(pad=np.pad)), create=True))
        enter(patch.object(acoustic_qc, "snap_crop_boundaries_to_valley", lambda wave, a, b, **kw: (a, b)))
        enter(patch.object(s04_features.FrameFeatureStage, "run", return_value=ExitStack()))
        enter(patch.multiple(
            common, media_cache_hit=Mock(return_value=self.root), load_media_cache=Mock(return_value=cache),
            load_mono=Mock(return_value=wave),
            DualSpeakerVerifier=Mock(), MODEL_POOL=Mock(), FunASRTools=Mock(return_value=vad),
            pooled_encoder=lambda cls, device, model: detectors[model],
        ))
        with patch.object(multi, "_carve_discovery_track2", wraps=multi._carve_discovery_track2) as carve, \
                self.assertRaises(BeforeEmbeddings):
            pipeline.run_multi_many([], [target], export_all_speakers=True)
        for detector in detectors.values():
            detector.clean_spans.assert_called_once()
            self.assertEqual(detector.clean_spans.call_args.args[1], [song, overlap, soft_cue, silent])
        self.assertEqual(pipeline._split_micro_window_changes.call_args.args[0], [song, overlap, soft_voice])
        self.assertEqual(pipeline._prepare_discovery_pool_spans.call_args.args[0], [covered, song, overlap, soft_voice])
        self.assertEqual(carve.call_args.kwargs["track2_extra_singing"], [song])
        self.assertEqual(carve.call_args.kwargs["track2_extra_overlap"], [overlap])
        self.assertEqual(pipeline._discover_remaining_speakers.call_args.args[0], [covered, soft_voice])

        # Reuse the same cached speech for preprocessing. Only aligned lyrics with detection enabled can cut it.
        pipeline.options.use_diarization = pipeline.options.use_stt = False
        pipeline.options.use_overlap_detector = False
        guide.lyrics_spans.return_value = [covered]
        pipeline._preprocess_sentences = Mock(side_effect=BeforeEmbeddings)
        for aligned, detect, expected in ((False, True, [covered]), (True, False, [covered]), (True, True, [])):
            with self.subTest(aligned=aligned, detect=detect):
                guide.aligned = aligned
                pipeline.options.use_singing_detector = detect
                pipeline._preprocess_sentences.reset_mock()
                with self.assertRaises(BeforeEmbeddings):
                    pipeline.run_multi_many([], [target])
                pipeline._preprocess_sentences.assert_called_once()
                self.assertEqual(pipeline._preprocess_sentences.call_args.args[0], expected)

    def test_uvr_failure_and_silent_stem_commit_empty_episodes_and_regroup(self):
        class Pipeline(multi.MultiSpeakerMethods, s01_media.S01MediaMethods):
            device = "cpu"

        pipeline = Pipeline()
        pipeline.options = self.options
        cp = self.checkpoint("zero_ref")
        stale = cp.directory / "speaker_01" / "002_second"
        stale.mkdir(parents=True)
        (stale / "old.wav").touch()
        (cp.directory / "_reorg_staging" / "_snapshot").mkdir(parents=True)
        self.stack.enter_context(patch.dict(os.environ, VOICE_EXTRACT_PERSIST_CACHE="1"))
        self.stack.enter_context(patch.object(multi, "media_cache_dependencies", return_value={}))
        self.stack.enter_context(patch.multiple(
            common, media_cache_hit=Mock(return_value=None), normalize_audio=lambda src, dst, **kw: dst,
            probe_duration=lambda path: 1, pad_for_separator=Mock(), trim_audio_in_place=Mock(),
            _cache_waveforms_ready=lambda *args: True, MODEL_POOL=Mock(),
        ))
        cache = self.stack.enter_context(patch.object(common, "save_media_cache"))
        load = self.stack.enter_context(patch.object(common, "load_mono", return_value=np.zeros(16000).view(Samples)))
        stem = self.root / "silent-vocals.wav"
        separate = self.stack.enter_context(patch.object(
            s02_separation.SeparationStage, "run", side_effect=[ValueError("没有有效信号"), [stem]]))
        self.writer = s07_export.write_batch_archive
        with patch.object(multi, "write_batch_archive", side_effect=self.archive) as writer, \
                patch.object(multi, "_stage_discovery_exports", wraps=multi._stage_discovery_exports) as regroup, \
                self.assertLogs(common.LOGGER, level="WARNING"):
            result = pipeline.run_multi_many([], self.targets, resume_batch_dir=cp.directory,
                                             export_all_speakers=True, audio_tracks={})
        self.assertEqual(separate.call_count, 2)
        load.assert_called_once_with(stem, 16000)
        cache.assert_not_called()
        regroup.assert_called_once()
        writer.assert_called_once()
        self.assertEqual(read_json(result.manifest_path)["sentences"], [])
        self.assertFalse(stale.exists())
        self.assertFalse((cp.directory / "_reorg_staging").exists())

    def stage_speaker_replacement(self, cp):
        root = cp.directory
        clip = root / "speaker_01" / "001_first" / "audio" / "take.wav"
        clip.parent.mkdir(parents=True)
        clip.write_bytes(self.targets[0].read_bytes())
        row = dict(speaker_kind="discovered", speaker_label="speaker_01", target_index=1, target=self.targets[0].name,
                   audio_file=clip.relative_to(root).as_posix(), start=0, end=1, accepted=True)
        write_json(clip.parent.parent / "manifest.json", {"sentences": [dict(row, audio_file="audio/take.wav")]})
        write_json(root / "batch_manifest.json", {
            "batch_id": root.name, "mode": "zero_ref", "targets": [{"target": p.name} for p in self.targets],
            "sentences": [row],
        })
        (root / "batch_manifest.csv").touch()
        (root / "batch_transcript.srt").touch()
        staging = root / "_reorg_staging"
        (staging / "_snapshot").mkdir(parents=True)
        (staging / "speaker_01").mkdir()
        (staging / "speaker_01" / "new.wav").touch()
        return clip

    def test_regroup_keeps_rejected_duplicate_audio_out_of_the_transcript(self):
        episode = s07_export.episode_directory(1, self.targets)
        original = Path("speaker_01") / episode
        source = self.root / original
        for folder in ("audio", "text", "rejected_audio"):
            (source / folder).mkdir(parents=True)
        write_json(source / "manifest.json", {})
        for folder in ("audio", "rejected_audio"):
            (source / folder / "take.wav").write_bytes(self.targets[0].read_bytes())
        (source / "text" / "take.txt").write_text("保留。", encoding="utf-8")
        keep = CandidateSentence(0, 1, "保留。", accepted=True, audio_file=(original / "audio/take.wav").as_posix(),
                                 text_file=(original / "text/take.txt").as_posix(),
                                 diagnostics={"discovery_turn_key": "001:0:1"})
        copy = CandidateSentence(2, 3, "重复。", reject_reason="重复音频",
                                 audio_file=(original / "rejected_audio/take.wav").as_posix(),
                                 diagnostics={"discovery_turn_key": "001:2:3", "content_duplicate_of": [0, 1]})
        rows = [dict(c.to_dict(), speaker_kind="discovered", speaker_label="speaker_01",
                     target_index=1, target=self.targets[0].name) for c in (keep, copy)]
        write_json(self.root / "batch_state.json", {"targets": [str(t) for t in self.targets]})
        write_json(self.root / "batch_manifest.json", {"sentences": rows})
        multi._check_discovery_replacements(self.root, [source.parent])
        assignment = multi._Assignment("speaker_02", "discovered", .9)
        results = []
        multi._stage_discovery_exports(self.root, Path("."), rows, {"001:0:1": assignment, "001:2:3": assignment},
                                       {}, results, self.targets)
        staged = self.root / "_reorg_staging"
        destination = staged / "speaker_02" / episode
        manifest = read_json(destination / "manifest.json")
        self.assertEqual((manifest["accepted_count"], manifest["rejected_count"]), (1, 1))
        self.assertEqual(manifest["reject_summary"], {"重复音频": 1})
        self.assertNotIn("重复。", (destination / "transcript.srt").read_text(encoding="utf-8"))
        rejected, = results[0].rejected
        self.assertEqual((staged / rejected.audio_file).read_bytes(), self.targets[0].read_bytes())

    def test_regroup_refuses_to_replace_speaker_with_unmanaged_subtree(self):
        for relative, unexpected in (("002_人工备份/keep.txt", "002_人工备份"), ("001_first/stage_audit.json", "stage_audit.json")):
            with self.subTest(path=relative):
                cp = self.checkpoint("zero_ref")
                cp.save("finalizing", [1, 2])
                clip = self.stage_speaker_replacement(cp)
                speaker = cp.directory / "speaker_01"
                extra = speaker / relative
                extra.parent.mkdir(exist_ok=True)
                extra.write_bytes(b'{"keep":true}')
                with self.assertRaisesRegex(ValueError, "清单外") as blocked:
                    multi._publish_reorganization(cp.directory, Path("."), {speaker.name}, {speaker.name})
                self.assertIn(unexpected, str(blocked.exception))
                self.assertEqual(extra.read_bytes(), b'{"keep":true}')
                self.assertEqual(clip.read_bytes(), self.targets[0].read_bytes())
                self.assertFalse((speaker / "new.wav").exists())

    @unittest.skipUnless(CLOUD.is_dir(), "Cloud checkout unavailable")
    def test_cloud_notebooks_resume_archive_without_keys_and_honor_explicit_target(self):
        state = dict(mode="zero_ref", target_count=2, status="finalizing",
                     options=dict(asr_engine="openai_api", use_llm_correction=True))
        for platform, field in (("colab", str.lower), ("kaggle", str.upper)):
            with self.subTest(platform=platform):
                path = CLOUD / "notebooks" / (platform + ".ipynb")
                cells = ("".join(c["source"]) for c in read_json(path)["cells"] if c["cell_type"] == "code")
                tree = ast.parse(next(src for src in cells if "def run_extraction(" in src), str(path))
                # Exercise only the form defaults and command builders, without starting a cloud session.
                tree.body = [n for n in tree.body if (isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant))
                             or (isinstance(n, ast.FunctionDef) and n.name in {"load_batch_options", "run_extraction"})]
                helpers = SimpleNamespace(runtime_python=lambda _: sys.executable, runtime_env=lambda *_: {},
                                          run_live=Mock())
                env = dict(REPO_DIR=CLOUD, TEMP_BASE=self.root, output_dir=self.root, audio_dir=self.root,
                           ref_dir=None, negative_dir=None, helpers=helpers, Path=Path, json=json, shlex=shlex,
                           argparse=argparse, importlib=importlib, print=Mock(),
                           require_secret=Mock(side_effect=AssertionError("unexpected cloud key request")))
                exec(compile(tree, str(path), "exec"), env)
                env[field("dry_run")] = True
                env[field("extra_args")] = "--target ep01.mkv"
                env["run_extraction"]()
                cmd = helpers.run_live.call_args.args[0]
                self.assertEqual(cmd[cmd.index("--target") + 1], "ep01.mkv")
                self.assertNotIn("--audio-dir", cmd)

                write_json(self.root / "batch_state.json", state)
                self.assertFalse(env["load_batch_options"](self.root)[1])
                write_json(self.root / "batch_state.json", dict(state, archive_ready=True))
                env[field("resume_batch_dir")] = str(self.root)
                env[field("extra_args")] = ""
                env["run_extraction"]()
                self.assertIn("--resume", helpers.run_live.call_args.args[0])
                env["require_secret"].assert_not_called()

                env[field("dry_run")] = False
                env[field("extra_args")] = "--dry-run"
                env["output_dir"] = self.root / "read-only"
                self.assertIsNone(env["run_extraction"]())
                self.assertFalse(env["output_dir"].exists())
                env["output_dir"] = self.root
                env[field("extra_args")] = ""

                cp = self.checkpoint("zero_ref")
                cp.state["options"].update(asr_engine="openai_api", use_stt=True, use_llm_correction=True)
                cp.save("running", [])
                staging = cp.directory / "_reorg_staging"
                snapshot = staging / "_snapshot"
                snapshot.mkdir(parents=True)
                cp.save("finalizing", [1, 2], destination=snapshot, ready=True)
                write_json(snapshot / "batch_manifest.json", {
                    "batch_id": cp.directory.name, "mode": "zero_ref", "sentences": [],
                    "targets": [{"target": target.name} for target in self.targets],
                })
                write_json(staging / "_publish.json", {"prefix": ".", "old": [], "new": []})
                helpers.run_live.reset_mock()
                self.assertFalse(env["load_batch_options"](cp.directory, dry_run=True)[1])
                helpers.run_live.assert_not_called()
                self.assertTrue((staging / "_publish.json").is_file())

                def live(command, cwd, environ):
                    self.assertNotIn("VOICE_EXTRACT_ASR_API_KEY", environ)
                    if command[1] == "-c":
                        runtime = SimpleNamespace(resume_checkpoint=s07_export.recover_batch_checkpoint)
                        with patch.dict(sys.modules, {"run": runtime}), patch.object(sys, "argv", command[1:2] + command[3:]):
                            exec(command[2], {})
                    else:
                        self.assertFalse(staging.exists())
                        self.assertIn("--resume", command)
                        with zipfile.ZipFile(cp.directory.with_suffix(".zip"), "w") as archive:
                            archive.write(cp.directory / "batch_manifest.json", "batch_manifest.json")

                helpers.run_live.side_effect = live
                env[field("resume_batch_dir")] = str(cp.directory)
                self.assertEqual(env["run_extraction"](), cp.directory.with_suffix(".zip"))
                env["require_secret"].assert_not_called()

    @unittest.skipUnless(CLOUD.is_dir(), "Cloud checkout unavailable")
    def test_kaggle_republishes_crc_checked_completed_zip_after_disk_full(self):
        path = CLOUD / "notebooks" / "kaggle.ipynb"
        tree = ast.parse("".join(read_json(path)["cells"][4]["source"]), str(path))
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "republish_completed_zips"]
        helpers = SimpleNamespace(zip_archives=lambda root: list(root.glob("*.zip")))
        env = dict(helpers=helpers, export=s07_export, json=json, zipfile=zipfile, zlib=zlib, Path=Path, print=Mock())
        exec(compile(tree, str(path), "exec"), env)
        publish = env["republish_completed_zips"]
        cp = self.checkpoint("zero_ref")
        cp.save("completed", [1, 2])
        archive = cp.directory.with_suffix(".zip")
        with zipfile.ZipFile(archive, "w") as saved:
            take = "speaker_01/001_first/audio/take.wav"
            saved.writestr("batch_manifest.json", json.dumps({
                "batch_id": cp.directory.name, "mode": "zero_ref",
                "sentences": [
                    dict(speaker_kind="discovered", speaker_label="speaker_01", target_index=1, audio_file=take),
                    dict(speaker_kind="excluded", audio_file="excluded.wav"),
                ],
                "targets": [{"target": target.name} for target in self.targets],
            }))
            saved.writestr("batch_manifest.csv", b"payload")
            saved.writestr("batch_transcript.srt", b"")
            saved.writestr("speaker_01/001_first/manifest.json", b"{}")
            saved.write(self.targets[0], take)
        working = self.root / "working"
        working.mkdir()
        existing = working / archive.name
        existing.write_bytes(b"unrelated")
        with patch.object(s07_export.shutil, "copyfile", side_effect=OSError(28, "No space left on device")):
            with self.assertRaises(OSError):
                s07_export.publish_zip(archive, working)
        self.assertEqual(list(working.iterdir()), [existing])
        publish(self.root, working)
        copy = working / f"{archive.stem}_2.zip"
        self.assertEqual(copy.read_bytes(), archive.read_bytes())
        self.assertEqual(existing.read_bytes(), b"unrelated")
        with patch.object(s07_export.shutil, "copyfile", side_effect=AssertionError("duplicate copy")):
            publish(self.root, working)
            archive.write_bytes(archive.read_bytes().replace(b"payload", b"damaged"))
            publish(self.root, working)
            self.assertIn("损坏", env["print"].call_args.args[0])
        self.assertCountEqual(working.iterdir(), [copy, existing])

    @unittest.skipUnless((CLOUD / "run.py").is_file(), "Cloud checkout unavailable")
    def test_cloud_exclusion_only_checks_discovery_assets_without_target_models(self):
        from extractor import config

        empty = self.root / "no-references"
        empty.mkdir()
        base = SimpleNamespace(path=Path("speaker"))
        models = SimpleNamespace(DIARIZE=[base], VAD=object(), TARGET_EXTRACT=[object()],
                                 asr_assets=Mock(), verify=Mock())
        with patch.dict(sys.modules, {"download_models": models}), patch.dict(os.environ), \
                patch.object(sys, "path", sys.path[:]), \
                patch.multiple(config, FFMPEG=Path(sys.executable), FFPROBE=Path(sys.executable)):
            spec = importlib.util.spec_from_file_location("_cloud_resource_check", CLOUD / "run.py")
            cloud = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = cloud
            spec.loader.exec_module(cloud)
            args = cloud.cli().parse_args(["--target", str(self.targets[0]), "--ref-dir", str(empty),
                                           "--exclude-role", str(self.ref), "--no-stt"])
            inputs = cloud.scan(args)
            options = cloud.options_for(args, inputs)
            self.assertEqual(inputs.negative, [[self.ref]])
            self.assertTrue(inputs.export_all)
            self.assertEqual(cloud.resources(inputs, options), [])
            self.assertEqual([call.args[0] for call in models.verify.call_args_list], [base, models.VAD])
            inputs.roles = [{"name": "target", "references": [self.targets[1]]}]
            cloud.resources(inputs, options)
            models.verify.assert_any_call(models.TARGET_EXTRACT[0], quick=True)

    @unittest.skipUnless((CLOUD / "run.py").is_file(), "Cloud checkout unavailable")
    def test_cloud_resume_replays_journal_and_accepts_only_one_uncommitted_episode(self):
        cp = self.checkpoint("zero_ref")
        root = cp.directory
        staging = root / "_reorg_staging"
        snapshot = staging / "_snapshot"
        cp.save("running", [1])
        clip = self.stage_speaker_replacement(cp)
        write_json(staging / "_publish.json", {"prefix": ".", "old": ["speaker_01"], "new": ["speaker_01"]})
        cp.save("running", [1], destination=snapshot)
        write_json(snapshot / "batch_manifest.json", {
            "batch_id": root.name, "mode": "zero_ref", "targets": [{"target": p.name} for p in self.targets],
            "sentences": [],
        })
        args = SimpleNamespace(resume=root, dry_run=True)
        # run.py uses absolute imports. Give it its own extractor package so
        # the desktop module cache cannot conceal a Cloud-only regression.
        with patch.dict(sys.modules), patch.dict(os.environ), patch.object(sys, "path", sys.path[:]), \
                patch.object(sys, "argv", ["run.py", "--resume", str(root), "--branch-validation"]):
            for name in list(sys.modules):
                if name.partition(".")[0] in {"extractor", "launcher"} and name not in {"extractor.filters", "extractor.speaker"}:
                    del sys.modules[name]
            spec = importlib.util.spec_from_file_location("_voice_cloud_run", CLOUD / "run.py")
            cloud = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = cloud
            spec.loader.exec_module(cloud)
            inputs, options = cloud.resume(args)
            self.assertEqual(inputs.targets, self.targets)
            self.assertFalse(inputs.single)
            self.assertEqual(options["use_diarization"], True)
            self.assertNotIn("branch_validation", options)
            self.assertEqual(clip.read_bytes(), self.targets[0].read_bytes())
            self.assertTrue((staging / "speaker_01" / "new.wav").is_file())
            self.assertTrue((staging / "_publish.json").is_file())
            args.dry_run = False
            cloud.resume(args)
            self.assertFalse(staging.exists())
            self.assertTrue((root / "speaker_01" / "new.wav").is_file())
            self.assertEqual(read_json(root / "batch_state.json")["completed_indexes"], [1])
            remote = sys.modules["extractor.asr_backend"]
            self.assertEqual(Path(remote.__file__).resolve(), CLOUD / "extractor" / "asr_backend.py")
            self.assertIs(remote._timed_words([dict(word="yes", start=0, end=1)])[0]["timing_estimated"], False)
            cp.save("running", [])
            with self.assertRaisesRegex(ValueError, "顺序或数量"):
                cloud.resume(args)
