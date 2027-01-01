"""Offline separation checks with small CPU tensors, synthetic audio and a temporary installation."""
from __future__ import annotations

from contextlib import ExitStack, nullcontext
from dataclasses import replace
import hashlib
import importlib
import json
import os
from pathlib import Path
import pickle
import runpy
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

import numpy as np
import soundfile as sf

from extractor import config, model_pool, vocal_separator as vocal
from launcher import desktop_bootstrap as bootstrap, desktop_settings as settings
from launcher import studio_backend as studio, studio_server


ROOT = Path(__file__).resolve().parents[1]
CLOUD = ROOT.parent / "VoiceExtractor-Cloud"
BS = "bs_roformer_resurrection"
MEL = "mel_band_roformer_kim"


def setUpModule():
    # Bind the CPU stack after other suites have released their module doubles.
    global torch, torchaudio, common, audio, uvr, media_cache, stage, runner, multi, export
    import torch
    import torchaudio

    unittest.addModuleCleanup(torch.set_num_threads, torch.get_num_threads())
    torch.set_num_threads(1)
    deps = patch.dict(sys.modules, {"onnxruntime": SimpleNamespace()})
    deps.start()
    unittest.addModuleCleanup(deps.stop)
    audio = importlib.import_module("extractor.audio")
    uvr = importlib.import_module("extractor.uvr_memory")
    common = importlib.import_module("extractor.pipeline_common")
    media_cache = importlib.import_module("extractor.media_cache")
    stage = importlib.import_module("extractor.stages.s02_separation")
    runner = importlib.import_module("extractor.stages.runner")
    multi = importlib.import_module("extractor.stages.multi_speaker")
    export = importlib.import_module("extractor.stages.s07_export")


class Workspace(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.enter = stack.enter_context
        self.root = Path(self.enter(tempfile.TemporaryDirectory())).resolve()

    def file(self, name, content=b"weights"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode("utf-8") if isinstance(content, str) else content)
        return path


class SeparatorSelectionTests(Workspace):
    def test_rejects_unsafe_archives_and_pickle_streams_before_torch_load(self):
        path = self.root / "voice.pth"
        safe = pickle.dumps({}, protocol=2)
        with patch.object(torch, "load") as load:
            with tarfile.open(path, "w") as archive:
                archive.addfile(tarfile.TarInfo("pickle"))
            with self.assertRaisesRegex(ValueError, "TAR"):
                vocal.load_separator_weights(path)
            for name in ("archive/code/__torch__.py", "code/core", "archive/helper.py", "archive/constants.pkl"):
                with self.subTest(name=name):
                    with zipfile.ZipFile(path, "w") as archive:
                        archive.writestr("archive/data.pkl", safe)
                        archive.writestr(name, safe)
                    with self.assertRaisesRegex(ValueError, "TorchScript"):
                        vocal.load_separator_weights(path)
            for data, error in (
                    (b"cos\nsystem\n.", "os.system"),
                    (pickle.dumps(eval, protocol=4), "builtins.eval"),
                    (b"ctorch.storage\n_load_from_bytes\n.", "torch.storage._load_from_bytes"),
                    (b"\x80\x04\x8c\x02os\x940h\x00\x8c\x06system\x93.", "os.system"),
                    (b"\x80\x04\x8c\x08builtinscbuiltins\nset\n)R\x93.", "STACK_GLOBAL"),
                    (b"\x80\x02\x82\x01.", "EXT1"),
                    (safe + b"cos\nsystem\n.", "os.system"),
                    (safe[:-1], "STOP")):
                for zipped in (False, True):
                    with self.subTest(error=error, zipped=zipped):
                        if zipped:
                            with zipfile.ZipFile(path, "w") as archive:
                                archive.writestr("archive/data.pkl", safe)
                                archive.writestr("archive/other.pkl", data)
                        else:
                            path.write_bytes(data)
                        with self.assertRaisesRegex(ValueError, error):
                            vocal.load_separator_weights(path)
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("archive/version", b"3")
            with self.assertRaisesRegex(ValueError, "缺少 pickle"):
                vocal.load_separator_weights(path)
            load.assert_not_called()

    def test_safe_torch_state_dict_and_static_literal_memo_references(self):
        path = self.root / "state.ckpt"
        state = torch.nn.Linear(2, 1).state_dict()
        torch.save(state, str(path))
        with patch.object(torch, "load", wraps=torch.load) as load:
            loaded = vocal.load_separator_weights(path)
        load.assert_called_once_with(str(path), map_location="cpu", weights_only=True)
        self.assertEqual(loaded.keys(), state.keys())
        for key, tensor in state.items():
            self.assertTrue(torch.equal(loaded[key], tensor))
        # Protocol 4 can fetch both names from memo instead of repeating the literals.
        vocal._scan_pickle_bytes(b"\x80\x04\x8c\x08builtins\x940\x8c\x05slice\x940h\x00h\x01\x93.", path)

    def test_safe_loader_is_local_and_frozen_preflight_does_not_import_yaml(self):
        import yaml

        weight = self.file("bs.ckpt")
        path = self.file("bs.yaml", "model:\n  freqs_per_bands: !!python/tuple [2, 4]\n"
                         "  multi_stft_resolutions_window_sizes: [512, 256]\n")
        model = vocal.load_roformer_yaml(path)["model"]
        self.assertEqual(model["freqs_per_bands"], (2, 4))
        self.assertEqual(model["multi_stft_resolutions_window_sizes"], (512, 256))
        with self.assertRaises(yaml.YAMLError):
            yaml.safe_load("!!python/tuple [1, 2]")
        with patch.dict(sys.modules, {"yaml": None, "torch": None}):
            self.assertEqual(vocal.resolve_vocal_separator("custom", weight).kind, "bs_roformer")
        self.file("bs.yaml", "model: {freqs_per_bands: [2, 4]}")
        self.assertEqual(vocal.load_roformer_yaml(path)["model"]["freqs_per_bands"], (2, 4))
        self.file("bs.yaml", "model: {num_bands: 60}\nunsafe: !!python/object/apply:builtins.str [1]")
        for full in (False, True):
            with self.subTest(full=full), self.assertRaises(ValueError):
                vocal.resolve_vocal_separator("custom", weight, parse_yaml=full)
        self.file("bs.yaml", "[1, 2, 3]")
        with self.assertRaisesRegex(ValueError, "字典"):
            vocal.load_roformer_yaml(path)

    def test_presets_use_exact_weight_and_config_sources(self):
        hp2 = self.file("HP2_all_vocals.pth")
        with patch.multiple(config, UVR_MODEL=hp2, BS_ROFORMER_RESURRECTION_DIR=self.root / BS,
                            MEL_ROFORMER_KIM_DIR=self.root / MEL):
            self.assertEqual(vocal.resolve_vocal_separator(), vocal.VocalSeparatorSpec("uvr_hp2", "uvr_vr", hp2))
            bs = vocal.resolve_vocal_separator(BS, overlap=4)
            self.assertEqual((bs.kind, bs.overlap, bs.builtin_config_id), ("bs_roformer", 4, BS))
            self.assertEqual(bs.model_path, self.root / BS / "BS-Roformer-Resurrection.ckpt")
            path = self.file(f"{BS}/BS-Roformer-Resurrection-Config.yaml", "model: {freqs_per_bands: [2, 4]}")
            self.assertEqual(vocal.resolve_vocal_separator(BS, parse_yaml=True).config_path, path)
            kim = vocal.resolve_vocal_separator(MEL)
            self.assertEqual((kim.kind, kim.model_path, kim.config_path, kim.builtin_config_id),
                             ("mel_band_roformer", self.root / MEL / "MelBandRoformer.ckpt", None, MEL))

    def test_custom_matching_priority_and_checked_builtin_fallback(self):
        vr = self.file("HP3_custom.PTH")
        self.assertTrue(vocal.resolve_vocal_separator("custom", vr).is_hp3)
        weight = self.file("voice.ckpt")
        unrelated = self.file("train.yml", "model: {num_bands: 12}")
        self.assertEqual(vocal.resolve_vocal_separator("custom", weight).config_path, unrelated)
        self.assertEqual(vocal.resolve_vocal_separator("custom", vr).kind, "uvr_vr")
        self.file("other.yaml", "model: {num_bands: 60}")
        with self.assertRaisesRegex(ValueError, "配套 .yaml"):
            vocal.resolve_vocal_separator("custom", weight)
        for name in ("config_voice.yaml", "voice_config.yaml", "voice-Config.yaml", "voice.yml", "voice.yaml"):
            expected = self.file(name, "model:\n  freqs_per_bands: [1, 2]")
            spec = vocal.resolve_vocal_separator("custom", weight)
            self.assertEqual((spec.kind, spec.config_path), ("bs_roformer", expected))
        spec = vocal.resolve_vocal_separator("custom", weight, unrelated)
        self.assertEqual((spec.kind, spec.config_path), ("mel_band_roformer", unrelated))
        self.file("HP3_custom.yaml", "model: {num_bands: 60}")
        self.assertEqual(vocal.resolve_vocal_separator("custom", vr).kind, "mel_band_roformer")
        known = self.file("clean/renamed.safetensors", b"known")
        wrong = self.file("clean/wrong.ckpt", b"wrong")
        with patch.dict(vocal.VOCAL_SEPARATOR_PRESETS[MEL],
                        weight_size=5, sha256=hashlib.sha256(b"known").hexdigest()):
            self.assertEqual(vocal.resolve_vocal_separator("custom", known).builtin_config_id, MEL)
            with self.assertRaisesRegex(ValueError, "配套 .yaml"):
                vocal.resolve_vocal_separator("custom", wrong)

    def test_invalid_choices_and_malformed_files(self):
        weight = self.file("voice.safetensors")
        for path, cfg, error in (
                ("", "", "请选择"), (self.root, "", "普通文件"), (self.file("a.onnx"), "", "MDX-Net"),
                (self.file("a.bin"), "", "仅支持"), (weight, "", "配套 .yaml"),
                (weight, self.root / "missing.yml", "配置文件"), (weight, self.file("a.txt"), "配置文件"),
                (weight, self.file("broken/model.yml", "model:\n  depth: 4  # num_bands: 60\n"
                                   "training:\n  num_bands: 60"), "架构")):
            with self.subTest(path=path, cfg=cfg), self.assertRaisesRegex(ValueError, error):
                vocal.resolve_vocal_separator("custom", path, cfg)
        for options in (dict(vocal_separator_model="scnet"), dict(vocal_separator_overlap=3),
                        dict(vocal_separator_overlap=4.0), dict(vocal_separator_overlap="2")):
            with self.subTest(options=options), self.assertRaises(ValueError):
                common.PipelineOptions(**options)
        options = common.PipelineOptions(vocal_separator_model=BS, vocal_separator_path=str(weight))
        self.assertEqual(options.vocal_separator_model, "custom")

    def test_assets_require_only_the_selected_separator_and_normalize_checkpoint_paths(self):
        weight, yaml = self.file("voice.ckpt"), self.file("voice.yaml", "model: {num_bands: 60}")
        options = common.PipelineOptions(use_diarization=False, use_stt=False, use_singing_detector=False,
                                         use_overlap_detector=False, vocal_separator_path=str(weight))
        self.file("model.pt")
        with patch.multiple(config, UVR_MODEL=self.root / "absent.pth", FFMPEG=self.file("ffmpeg"),
                            VAD_MODEL=self.root, OUTPUT_ROOT=self.root / "output", WORK_ROOT=self.root / "work",
                            MEL_ROFORMER_KIM_DIR=self.root):
            config.ensure_local_assets(options)
            self.assertEqual(vocal.ensure_vocal_separator_assets("custom", weight).config_path, yaml)
            with self.assertRaisesRegex(FileNotFoundError, "missing.pth"):
                vocal.ensure_vocal_separator_assets("custom", self.root / "missing.pth")
            with self.assertRaisesRegex(FileNotFoundError, "为空"):
                vocal.ensure_vocal_separator_assets("custom", self.file("empty.pth", b""))
            with self.assertRaisesRegex(FileNotFoundError, "MelBandRoformer.ckpt"):
                config.ensure_local_assets(replace(options, vocal_separator_model=MEL, vocal_separator_path=""))
            self.file("voice.yaml", "model: {num_bands: [}")
            with self.assertRaisesRegex(ValueError, "配置文件"):
                config.ensure_local_assets(options)
        legacy = export._content_options({})
        self.assertEqual(legacy, export._content_options(dict(vocal_separator_model="uvr_hp2",
                                                             vocal_separator_overlap=2)))
        normalized = export._content_options(dict(vocal_separator_path=str(self.root / "dir/../voice.ckpt"),
                                                   vocal_separator_config_path=str(self.root / "dir/../voice.yaml")))
        self.assertEqual((normalized["vocal_separator_path"], normalized["vocal_separator_config_path"]),
                         (str(weight), str(yaml)))

    @unittest.skipUnless((CLOUD / "run.py").is_file(), "Cloud checkout unavailable")
    def test_cloud_config_sync_and_shared_separator_preflight(self):
        adapt = runpy.run_path(str(CLOUD / "scripts/sync_from_desktop.py"))["adapt_config"]
        desktop = (ROOT / "extractor/config.py").read_text(encoding="utf-8")
        self.assertEqual((CLOUD / "extractor/config.py").read_bytes(), adapt(desktop).encode("utf-8"))
        models = SimpleNamespace(DIARIZE=[SimpleNamespace(path=config.UVR_MODEL)], VAD=object(),
                                 TARGET_EXTRACT=[], asr_assets=Mock(), verify=Mock())
        self.enter(patch.dict(sys.modules, {"download_models": models}))
        self.enter(patch.dict(os.environ))
        self.enter(patch.object(sys, "path", sys.path.copy()))
        self.enter(patch.multiple(config, FFMPEG=Path(sys.executable), FFPROBE=Path(sys.executable),
                                  BS_ROFORMER_RESURRECTION_DIR=self.root / BS))
        ensure = self.enter(patch.object(vocal, "ensure_vocal_separator_assets", wraps=vocal.ensure_vocal_separator_assets))
        resources = runpy.run_path(str(CLOUD / "run.py"))["resources"]
        options = dict(use_diarization=True, use_stt=False, use_overlap_detector=False, use_singing_detector=False,
                       vocal_separator_model=BS, vocal_separator_overlap=4)
        self.file(f"{BS}/BS-Roformer-Resurrection.ckpt")
        self.assertEqual(resources(SimpleNamespace(roles=[]), options), [])
        ensure.assert_called_once_with(BS, "", "", 4)
        models.verify.assert_called_once_with(models.VAD, quick=True)


def _tiny_roformer():
    class TinyRoformer(torch.nn.Module):
        def __init__(self, *, num_bands=None, freqs_per_bands=None, stereo=True, num_stems=1):
            super().__init__()
            self.gain = torch.nn.Parameter(torch.zeros(()))
            self.num_stems = num_stems
            self.batches = []

        def forward(self, mix):
            self.batches.append(tuple(mix.shape))
            result = mix * self.gain + mix[..., :1] * 0.125 + mix[..., -1:] * 0.0625
            if self.num_stems == 2:
                return torch.stack((torch.zeros_like(result), result), dim=1)
            return result

    return TinyRoformer


def _full_track(samples, size, overlap):
    """Independent, non-streaming reference with position-dependent predictions."""
    step = size // overlap
    border = size - step if len(samples) > 2 * (size - step) else 0
    padded = np.pad(samples, ((border, border), (0, 0)), mode="reflect")
    mixed = np.zeros_like(padded, dtype=np.float64)
    weight = np.zeros((len(padded), 1), dtype=np.float64)
    fade = size // 10
    for start in range(0, len(padded), step):
        data = padded[start:start + size]
        window = np.ones((size, 1))
        if start:
            window[:fade, 0] = np.linspace(0, 1, fade)
        if start + step < len(padded):
            window[-fade:, 0] = np.linspace(1, 0, fade)
        if np.abs(data).max() >= 1.5e-4:
            mode = "reflect" if len(data) > size // 2 + 1 else "constant"
            end = np.pad(data, ((0, size - len(data)), (0, 0)), mode=mode)[-1:]
            estimate = data * 0.75 + data[:1] * 0.125 + end * 0.0625
            mixed[start:start + size] += estimate * window[:len(data)]
        weight[start:start + size] += window[:len(data)]
    return (mixed / weight)[border:border + len(samples)]


class RoformerTests(Workspace):
    def setUp(self):
        super().setUp()
        self.enter(patch.object(sys, "path", list(sys.path)))
        model_class = _tiny_roformer()
        self.enter(patch.dict(sys.modules, {
            "bs_roformer": SimpleNamespace(),
            "bs_roformer.bs_roformer": SimpleNamespace(BSRoformer=model_class),
            "bs_roformer.mel_band_roformer": SimpleNamespace(MelBandRoformer=model_class),
        }))
        self.source, self.output = self.root / "source.wav", self.root / "result.wav"

    def engine(self, *, size=64, rate=16000, target="Vocals", stereo=True, overlap=2, bs=False,
               wrapper="state_dict", extra=None, bad_weights=False):
        model = dict(stereo=stereo, num_stems=1 if target else 2, sage_attention=True, training_only=False)
        model.update({"freqs_per_bands": [2, 4]} if bs else {"num_bands": 60})
        model.update(extra or {})
        cfg = dict(model=model, audio=dict(chunk_size=size, sample_rate=rate),
                   training=dict(target_instrument=target, instruments=["other", "VOCALS"]))
        path = self.file("test.yaml", json.dumps(cfg))
        weight = self.root / "test.ckpt"
        state = {"module.missing" if bad_weights else "module.gain": torch.tensor(0.75)}
        torch.save({wrapper: state} if wrapper else state, str(weight))
        spec = vocal.resolve_vocal_separator("custom", weight, path, overlap)
        return vocal.RoformerEngine(spec, "cpu")

    def separate(self, engine, samples, rate=16000):
        sf.write(str(self.source), samples, rate, subtype="FLOAT")
        progress = []
        self.assertEqual(engine.separate_file(self.source, self.output,
                                             lambda fraction, message: progress.append(fraction)), self.output)
        self.assertEqual(progress, sorted(progress))
        self.assertEqual(progress[-1], 1.0)
        info = sf.info(str(self.output))
        self.assertEqual((info.channels, info.subtype, info.format), (2, "PCM_16", "WAV"))
        return sf.read(str(self.output), dtype="float32", always_2d=True)

    def test_stream_matches_full_track_at_edges_batch_boundaries_and_short_tails(self):
        rng = np.random.default_rng(321)
        for count, overlap in ((11, 2), (61, 2), (86, 4), (192, 2), (231, 4)):
            with self.subTest(count=count, overlap=overlap):
                engine = self.engine(overlap=overlap, bs=overlap == 4)
                samples = rng.uniform(-0.65, 0.65, size=(count, 2)).astype(np.float32)
                with patch.object(engine, "_batch_size", return_value=3):
                    actual, rate = self.separate(engine, samples)
                self.assertEqual((rate, actual.shape), (16000, samples.shape))
                np.testing.assert_allclose(actual, _full_track(samples, 64, overlap), atol=1 / 32768)
                self.assertTrue(all(shape[1:] == (2, 64) for shape in engine.model.batches))
                if count >= 61:
                    self.assertGreater(engine.model.batches[0][0], 1)

    def test_multi_stem_instrumental_and_unsupported_targets(self):
        samples = np.full((118, 2), 0.25, dtype=np.float32)
        for target, wrapper in ((None, "model_state_dict"), ("", "model"), ("Instrumental", None)):
            with self.subTest(target=target):
                engine = self.engine(target=target, wrapper=wrapper)
                actual, _ = self.separate(engine, samples)
                expected = _full_track(samples, 64, 2)
                self.assertEqual(engine.stem_index, 0 if target else 1)
                np.testing.assert_allclose(actual, samples - expected if target else expected, atol=1 / 32768)
        with self.assertRaisesRegex(ValueError, "不是人声或伴奏"):
            self.engine(target="drums")

    def test_resampling_preserves_global_sinc_phase_length_and_mono_model_channels(self):
        rng = np.random.default_rng(1)
        for source_rate, target_rate in ((16000, 44100), (48000, 16000)):
            with self.subTest(source_rate=source_rate):
                samples = rng.uniform(-0.5, 0.5, (3253, 2)).astype(np.float32)
                engine = self.engine(size=512, rate=target_rate, stereo=False)
                engine.model.forward = lambda batch: batch
                actual, rate = self.separate(engine, samples, source_rate)
                frames = round(len(samples) * target_rate / source_rate)
                full = torchaudio.functional.resample(
                    torch.from_numpy(samples.mean(axis=1)), source_rate, target_rate).numpy()[:frames]
                self.assertEqual((rate, actual.shape), (target_rate, (frames, 2)))
                np.testing.assert_allclose(actual[:, 0], full, atol=1 / 32768)
                np.testing.assert_array_equal(actual[:, 1], actual[:, 0])

    def test_silent_windows_keep_their_weight_and_failed_writes_preserve_previous_output(self):
        engine = self.engine()
        samples = np.full((197, 2), 0.0001, dtype=np.float32)
        actual, _ = self.separate(engine, samples)
        self.assertFalse(engine.model.batches)
        self.assertFalse(np.any(actual))
        samples[63] = 0.5
        with patch.object(engine, "_batch_size", return_value=4):
            actual, _ = self.separate(engine, samples)
        np.testing.assert_allclose(actual, _full_track(samples, 64, 2), atol=1 / 32768)
        before = self.output.read_bytes()
        for invalid in (float("nan"), float("inf")):
            with self.subTest(invalid=invalid), patch.object(
                    engine.model, "forward", side_effect=lambda x: torch.full_like(x, invalid)):
                with self.assertRaisesRegex(RuntimeError, "NaN/Inf"):
                    engine.separate_file(self.source, self.output)
            self.assertEqual(self.output.read_bytes(), before)
            self.assertFalse(list(self.root.glob(".roformer-*")))
        with patch.object(vocal.os, "replace", side_effect=PermissionError("locked")), self.assertRaises(PermissionError):
            engine.separate_file(self.source, self.output)
        self.assertEqual(self.output.read_bytes(), before)
        self.assertFalse(list(self.root.glob(".roformer-*")))

    def test_strict_weights_and_config_checks_and_safetensors(self):
        from safetensors.torch import save_file

        with self.assertRaisesRegex(ValueError, "不兼容.*new_layers"):
            self.engine(extra={"new_layers": 2})
        with self.assertRaisesRegex(ValueError, "不兼容"):
            self.engine(bad_weights=True)
        engine = self.engine(extra={"checkpoint": None, "auxiliary_heads": 0})
        self.assertEqual(engine._pool_gpu_dtype, torch.float32)
        self.assertEqual(engine.device, torch.device("cpu"))
        self.assertFalse(engine.model.training)
        weight = self.root / "test.safetensors"
        save_file({"module.gain": torch.tensor(0.5)}, str(weight))
        engine = vocal.RoformerEngine(replace(engine.spec, model_path=weight), "cpu")
        self.assertEqual(engine.model.gain.item(), 0.5)

    def test_pool_reuses_weights_but_honors_each_jobs_overlap_without_a_full_file_read(self):
        engine = self.engine()
        samples = np.random.default_rng(19).uniform(-0.5, 0.5, (309, 2)).astype(np.float32)
        sf.write(str(self.source), samples, 16000, subtype="FLOAT")
        self.enter(patch.object(model_pool, "MODEL_POOL", model_pool.ModelPool()))
        factory = self.enter(patch.object(audio, "RoformerEngine", return_value=engine))
        original_read = sf.SoundFile.read

        def bounded_read(stream, frames, *args, **kwargs):
            self.assertTrue(0 < frames <= 64)
            return original_read(stream, frames, *args, **kwargs)

        for overlap in (2, 4):
            separator = audio.UVR5Separator("cpu", separator_spec=replace(engine.spec, overlap=overlap))
            with patch.object(sf.SoundFile, "read", bounded_read):
                separator.separate(self.source, self.output)
            actual, _ = sf.read(str(self.output))
            np.testing.assert_allclose(actual, _full_track(samples, 64, overlap), atol=1 / 32768)
        factory.assert_called_once()

    def test_oom_retries_only_unfinished_windows_and_pins_cpu_for_the_task(self):
        engine = self.engine()
        engine.device = torch.device("cuda")
        engine._pool_key = "active"
        windows = [(n, 64, np.full((2, 64), n, dtype=np.float32)) for n in range(1, 5)]
        attempts = []

        def infer(parts, fp32):
            items = tuple(int(part[0, 0]) for part in parts)
            attempts.append((engine.device.type, items))
            if engine.device.type == "cuda" and items != (1,):
                raise RuntimeError("CUDA out of memory")
            return np.stack(parts)

        self.enter(patch.object(engine, "_predict", side_effect=infer))
        self.enter(patch.object(vocal, "adaptive_batch_size", return_value=4))
        self.enter(patch.object(model_pool.ModelPool, "_release_cuda_cache"))
        evict = self.enter(patch.object(vocal.MODEL_POOL, "evict_all_gpu"))
        with self.assertLogs(level="WARNING"):
            results = engine._predict_batch(windows)
        self.assertEqual(attempts, [("cuda", (1, 2, 3, 4)), ("cuda", (1, 2)), ("cuda", (1,)),
                                    ("cuda", (2,)), ("cpu", (2,)), ("cpu", (3,)), ("cpu", (4,))])
        evict.assert_called_with(exclude="active")
        self.assertEqual([item[0, 0] for item in results], [1, 2, 3, 4])
        self.assertIsNone(engine._roformer_batch_size)
        self.assertFalse(engine._force_cpu_fallback)

    def test_cuda_error_retries_in_fp32_then_permanently_switches_to_cpu(self):
        engine = self.engine()
        engine.device = torch.device("cuda")
        parts = [(0, 64, np.ones((2, 64), dtype=np.float32))]
        calls = []

        def infer(batch, fp32):
            calls.append((engine.device.type, fp32))
            if engine.device.type == "cuda" and len(calls) != 2:
                raise RuntimeError("cuDNN error: CUDNN_STATUS_EXECUTION_FAILED")
            return np.stack(batch)

        self.enter(patch.object(engine, "_predict", side_effect=infer))
        self.enter(patch.object(vocal, "adaptive_batch_size", return_value=1))
        self.enter(patch.object(model_pool.ModelPool, "_release_cuda_cache"))
        flags = self.enter(patch.object(torch.backends.cudnn, "flags", side_effect=lambda **kw: nullcontext()))
        with self.assertLogs(vocal.LOGGER, level="WARNING"):
            engine._predict_batch(parts)
            self.assertTrue(engine._disable_cudnn)
            engine._predict_batch(parts)
        flags.assert_called_with(enabled=False, allow_tf32=False)
        self.assertEqual(calls, [("cuda", False), ("cuda", True), ("cuda", True), ("cpu", True)])
        self.assertTrue(engine._force_cpu_fallback)
        self.assertEqual(engine.device.type, "cpu")


class VRAndCacheTests(Workspace):
    def test_resume_binds_actual_separator_weights_and_discovered_yaml_but_accepts_legacy_hp2(self):
        self.enter(patch.object(common, "OUTPUT_ROOT", self.root))
        target, reference = self.file("episode.wav"), self.file("ref.wav")
        weight = self.file("voice.ckpt")
        yaml = self.file("voice.yaml", "model: {num_bands: 60}")

        def checkpoint(options, resume=None, filters=None):
            mode = "single" if filters is None else ("preprocess" if filters["use_uvr"] else "stt_only")
            return export.BatchCheckpoint(
                mode, [target], [reference] if mode == "single" else [], [], options, common._noop_progress,
                resume_batch_dir=resume, reserved_batch_id=None, subtitles=None, audio_tracks=None,
                subtitle_tracks=None, disabled_subtitles=None, roles=None if mode == "single" else [],
                effective_filters=filters,
            )

        options = common.PipelineOptions(vocal_separator_path=str(weight))
        original = checkpoint(options)
        expected = vocal.separator_cache_identity(vocal.separator_from_options(options))[0]
        self.assertEqual(original.state["vocal_separator_fingerprint"], expected)
        checkpoint(options, original.directory)
        weight.write_bytes(b"replaced weights")
        with self.assertRaisesRegex(ValueError, "人声分离模型权重或配置内容已变更"):
            checkpoint(options, original.directory)

        stt = replace(options, use_diarization=False, use_stt=True)
        filtered = checkpoint(stt, filters={"use_uvr": True})
        yaml.write_bytes(b"model: {num_bands: 42}")
        with self.assertRaisesRegex(ValueError, "人声分离模型权重或配置内容已变更"):
            checkpoint(stt, filtered.directory, {"use_uvr": True})
        disabled = checkpoint(replace(stt, vocal_separator_path=str(self.root / "absent.pth")),
                              filters={"use_uvr": False})
        self.assertEqual(disabled.state["vocal_separator_fingerprint"], "")

        hp2 = self.file("HP2_all_vocals.pth")
        self.enter(patch.object(config, "UVR_MODEL", hp2))
        defaults = common.PipelineOptions()
        legacy = checkpoint(defaults)
        del legacy.state["vocal_separator_fingerprint"]
        for key in list(legacy.state["options"]):
            if key.startswith("vocal_separator_"):
                del legacy.state["options"][key]
        legacy.save("running", [])
        resumed = checkpoint(defaults, legacy.directory)
        self.assertEqual(resumed.state["vocal_separator_fingerprint"], hashlib.sha256(hp2.read_bytes()).hexdigest())

    def test_vr_spectrum_direction_and_rejection_of_incompatible_weights(self):
        params = dict(sr=44100, bins=2, pre_filter_start=2, pre_filter_stop=2, mid_side=False,
                      mid_side_b2=False, reverse=False,
                      band={1: dict(sr=44100, hl=2, n_fft=4, crop_stop=2)})
        spectrum = np.full((2, 2, 4), 0.75, dtype=np.complex64)
        utils = SimpleNamespace(wave_to_spectrogram_mt=Mock(return_value=spectrum),
                                combine_spectrograms=Mock(return_value=spectrum), mirroring=Mock())
        self.enter(patch.dict(sys.modules, {
            "lib": SimpleNamespace(),
            "lib.lib_v5": SimpleNamespace(spec_utils=utils),
            "lib.lib_v5.model_param_init": SimpleNamespace(ModelParameters=lambda p: SimpleNamespace(param=params)),
            "lib.lib_v5.nets_61968KB": SimpleNamespace(CascadedASPPNet=lambda bins: torch.nn.Linear(1, 1, bias=False)),
        }))
        self.enter(patch.object(uvr, "_uvr_inference",
                                return_value=(np.full_like(spectrum.real, 0.25), spectrum.real, np.ones_like(spectrum))))
        self.enter(patch.object(uvr, "_cmb_spectrogram_to_wave", side_effect=lambda spec, *a: spec[:, 0].real.T))
        path = self.root / "vr.pth"
        torch.save({"weight": torch.ones(1, 1)}, str(path))
        for hp3, expected in ((False, 0.5), (True, 0.25)):
            model = uvr.MemoryUVR(path, "cpu", is_hp3=hp3)
            samples, rate = model.separate(np.ones((4, 2), dtype=np.float32), 44100)
            self.assertEqual(rate, 44100)
            np.testing.assert_array_equal(samples, np.full((4, 2), expected))
        for key, message in (("module.band_split.layers.0", "配套.*yaml"), ("invalid", "4band_v2")):
            torch.save({"state_dict": {key: torch.ones(1)}}, str(path))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                uvr.MemoryUVR(path, "cpu")

    def test_legacy_hp2_media_and_stage_artifacts_are_reused(self):
        hp2 = self.file("hp2.pth", b"HP2")
        self.enter(patch.object(config, "UVR_MODEL", hp2))
        digest, tag = vocal.separator_cache_identity(vocal.resolve_vocal_separator(overlap=4))
        self.assertEqual((digest, tag), (hashlib.sha256(b"HP2").hexdigest(), "hp2-60s-2s"))
        flags = dict(use_singing=False, use_overlap=False, use_vad=False)
        original = media_cache.media_cache_dependencies(None, **flags)
        explicit = media_cache.media_cache_dependencies(None, vocal_separator_digest=digest, **flags)
        self.assertEqual(original, explicit)
        source, dest = self.file("in.wav", b"input"), self.root / "vocals.wav"
        self.enter(patch.dict(os.environ, VOICE_EXTRACT_PERSIST_CACHE="1"))
        self.enter(patch.object(media_cache, "CACHE_ROOT", self.root))
        cache = stage.ArtifactCache(self.root / "stages" / stage.SeparationStage.name)
        version = hashlib.sha256((stage._PRESET_HP2_LEGACY_CODE + digest).encode()).hexdigest()
        key = stage.ArtifactKey(stage.SeparationStage.name, stage.file_sha256(source), version, tag)
        stem = cache.root / key.digest / "vocals.wav"
        stem.parent.mkdir(parents=True)
        stem.write_bytes(b"previous HP2 result")
        cache.write(key, json.dumps({"audio_sha256": stage.file_sha256(stem)}).encode())
        with patch.object(common, "UVR5Separator") as separator:
            stage.SeparationStage().run(stage.SeparationInput([(source, dest)], "cpu", common._noop_progress))
        separator.assert_not_called()
        self.assertEqual(dest.read_bytes(), stem.read_bytes())

    def test_custom_weights_config_and_overlap_partition_media_stage_and_reference_caches(self):
        weight = self.file("custom.pth")
        vr = vocal.resolve_vocal_separator("custom", weight)
        self.assertEqual(vocal.separator_cache_identity(vr), vocal.separator_cache_identity(replace(vr, overlap=4)))
        config_path = self.file("mix.yml", "model: {num_bands: 60}")
        roformer = vocal.resolve_vocal_separator("custom", weight, config_path)
        other = self.file("other.pth", b"other")
        self.enter(patch.dict(os.environ, VOICE_EXTRACT_PERSIST_CACHE="1"))
        self.enter(patch.object(media_cache, "CACHE_ROOT", self.root))
        source = self.file("source.wav", b"shared reference")
        cache_dir = self.root / "references"
        cache_dir.mkdir()
        pipeline = SimpleNamespace(device="cpu", _batch_ref_stem_dir=cache_dir, _batch_ref_stem_cache={})
        factory = self.enter(patch.object(common, "UVR5Separator"))
        media_keys = set()

        def separate(items, progress):
            for _, dest in items:
                dest.write_bytes(str(factory.call_count).encode())

        factory.return_value.separate_many.side_effect = separate
        specs = [vr, replace(vr, is_hp3=True), replace(vr, model_path=other), roformer,
                 replace(roformer, overlap=4), roformer]
        for index, spec in enumerate(specs, 1):
            if index == len(specs):
                self.file("mix.yml", "model: {num_bands: 42}")
            digest, _ = vocal.separator_cache_identity(spec)
            deps = media_cache.media_cache_dependencies(None, use_singing=False, use_overlap=False,
                                                        use_vad=False, vocal_separator_digest=digest)
            media_keys.add(media_cache.media_cache_key("same", 0.22, False, False, **deps))
            dest = self.root / f"ref-{index}.wav"
            runner._separate_stems(pipeline, [(source, dest)], None, digest, common._noop_progress,
                                   separator_spec=spec)
            self.assertEqual(dest.read_bytes(), str(index).encode())
            self.assertEqual(factory.call_args.kwargs["separator_spec"], spec)
        self.assertEqual(len(media_keys), len(specs))
        self.assertEqual(len(pipeline._batch_ref_stem_cache), len(specs))
        fresh = self.root / "same.wav"
        stage.SeparationStage().run(stage.SeparationInput([(source, fresh)], "cpu", common._noop_progress, roformer))
        self.assertEqual(factory.call_count, len(specs))
        self.assertEqual(fresh.read_bytes(), str(len(specs)).encode())

    def test_stt_only_skips_uninstalled_presets_but_uses_selected_local_weights(self):
        with patch.object(config, "MEL_ROFORMER_KIM_DIR", self.root / MEL):
            options = common.PipelineOptions(use_diarization=False, use_stt=True, vocal_separator_model=MEL)
            self.assertIsNone(multi._batch_separator(options, use_vad=True))
            weight = self.file(f"{MEL}/MelBandRoformer.ckpt")
            self.assertEqual(multi._batch_separator(options, use_vad=True).model_path, weight)
            self.assertIsNone(multi._batch_separator(options, use_vad=False))


class DesktopSeparatorTests(Workspace):
    def setUp(self):
        super().setUp()
        self.enter(patch.dict(os.environ, VOICE_EXTRACT_DATA_ROOT=str(self.root)))
        self.enter(patch.object(studio, "load_cached_context", return_value=None))
        self.backend = studio.StudioBackend(self.root)
        self.addCleanup(self.backend.close)
        self.target = self.file("episode.wav")
        self.data = {"targets": [str(self.target)], "options": {
            "use_diarization": False, "use_stt": False, "use_singing_detector": False, "use_overlap_detector": False,
        }}

    def request(self, **changes):
        data = {**self.data, "options": {**self.data["options"], **changes}}
        return self.backend._job_request(data, self.backend.output_root)

    def test_packaging_and_program_readiness_require_vocal_separator(self):
        from launcher import app_updater, portable_resources

        module = "extractor/vocal_separator.py"
        with patch.object(sys, "path", sys.path.copy()):
            packager = runpy.run_path(str(ROOT / "scripts/package_resources.py"))
        self.assertIn(module, packager["REQUIRED_RUNTIME_FILES"])
        for name in app_updater.REQUIRED_PROGRAM_FILES:
            if name != module:
                self.file(name)
        self.file("program_manifest.json", json.dumps({"sha256": "a" * 64, "files": []}))
        with patch.object(portable_resources, "RESOURCE_SHA256", "a" * 64):
            self.assertFalse(portable_resources.program_ready(self.root))
            self.file(module)
            self.assertTrue(portable_resources.program_ready(self.root))

    def test_preferences_and_task_overrides_validate_before_sanitizing_and_preserve_custom_paths(self):
        clean = settings.sanitize_settings(dict(vocal_separator_model="unknown", vocal_separator_overlap=3))
        self.assertEqual((clean["vocal_separator_model"], clean["vocal_separator_overlap"]), ("uvr_hp2", 2))
        for invalid in (dict(vocal_separator_model="mdx"), dict(vocal_separator_overlap=1),
                        dict(vocal_separator_overlap="4"), dict(vocal_separator_overlap=2.0)):
            for apply in (self.backend.set_settings, lambda args: self.request(**args)):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    apply(invalid)
        key = "private-key-1234"
        self.backend.set_settings({"asr_api_key": key})
        for name in ("vocal_separator_path", "vocal_separator_config_path"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "API Key"):
                self.backend.set_settings({name: f"folder/{key}.yaml"})
        weight = self.file("vocal.ckpt")
        config_path = self.file("vocal.yaml", "model: {num_bands: 60}")
        saved = self.backend.set_settings(dict(vocal_separator_model="custom", vocal_separator_path=str(weight),
                                               vocal_separator_config_path=str(config_path), vocal_separator_overlap=4))
        self.assertEqual(saved["vocal_separator_path"], str(weight))
        override = self.request(vocal_separator_model=BS)["options"]
        self.assertEqual((override["vocal_separator_path"], override["vocal_separator_config_path"]), ("", ""))
        self.assertEqual(override["vocal_separator_overlap"], 4)
        self.assertEqual(self.request()["options"]["vocal_separator_path"], str(weight))
        with patch.dict(sys.modules, {"yaml": None}):
            self.assertEqual(self.backend._job_components(self.request())[0], ["vad_model"])
        with self.assertRaisesRegex(ValueError, "不存在"):
            self.backend._job_components(self.request(vocal_separator_path=str(self.root / "missing.pth")))
        with self.assertRaisesRegex(ValueError, "yaml"):
            self.backend._job_components(self.request(vocal_separator_config_path=str(weight)))
        with patch.object(studio, "resolve_vocal_separator", side_effect=AssertionError("unneeded")):
            required, _ = self.backend._job_components(self.request(use_stt=True))
            self.assertNotIn("uvr_model", required)

    def test_missing_optional_model_prompts_for_only_the_requested_install(self):
        self.enter(patch.object(studio, "scan_assets", return_value=({"vad_model": self.root}, [])))
        self.enter(patch.object(studio, "discover_python", return_value=Path(sys.executable)))
        self.backend._verified_python = Path(sys.executable)
        self.assertIn("uvr_model", self.backend._job_components(self.request())[0])
        for model, mb in ((BS, 196), (MEL, 871)):
            self.data["options"]["vocal_separator_model"] = model
            result = self.backend.start_job(self.data)
            self.assertTrue(result["needs_install"])
            self.assertEqual(result["component_keys"], [model])
            self.assertEqual(result["vocal_separator_models"], [model])
            self.assertEqual(result["total_download_mb"], mb)
            self.assertIn("人声分离模型", result["missing_groups"])
            self.assertIsNone(self.backend._activity)

    def test_component_choices_mirrors_environment_and_inspection(self):
        self.assertEqual([m["id"] for m in bootstrap.VOCAL_SEPARATOR_MODELS], ["uvr_hp2", BS, MEL])
        self.assertIsNone(bootstrap.expand_selected_components())
        self.assertEqual(bootstrap.expand_selected_components([], vocal_separator_models=[BS]), (BS,))
        self.assertCountEqual(bootstrap.expand_selected_components(
            component_keys=[MEL, "whisper_small"], asr_models=["sensevoice_small"], vocal_separator_models=[BS]),
            [BS, MEL, "sensevoice_small", "vad_model"])
        with self.assertRaisesRegex(ValueError, "未知人声分离模型"):
            self.backend.bootstrap("install", {"vocal_separator_models": ["custom"]})
        with self.assertRaises(ValueError):
            bootstrap.expand_selected_components(vocal_separator_models=["unknown"])
        base = {item.key: self.root for item in bootstrap.COMPONENTS if not item.optional}
        base["whisper_cache"] = self.root
        self.assertTrue(bootstrap.components_ready(base))
        base[BS] = self.root / BS
        self.enter(patch.object(bootstrap, "scan_assets", return_value=(base, [])))
        self.enter(patch.object(bootstrap, "inspect_local_tools", return_value={"missing": [], "rows": {}}))
        self.enter(patch.object(bootstrap, "inspect_python_runtimes", return_value=[]))
        self.enter(patch.object(bootstrap, "inspect_nvidia_environment", return_value={}))
        self.enter(patch.object(bootstrap, "inspect_installed_runtime", return_value={"mismatch": False}))
        for inspect in (bootstrap.quick_component_snapshot, bootstrap.inspect_installation):
            scan = inspect(self.root)
            statuses = scan["vocal_separator_models"]
            self.assertEqual([(m["ready"], m["missing_mb"]) for m in statuses], [(True, 0), (True, 0), (False, 871)])
            self.assertEqual(scan["model_missing_mb"], 0)
        layout = bootstrap.InstallLayout(self.root)
        ctx = bootstrap.BootstrapContext(self.root, layout, None, base, self.root, self.root, self.root, self.root)
        with patch.dict(os.environ, VOICE_EXTRACT_MEL_ROFORMER_KIM_MODEL="stale", HF_ENDPOINT=""):
            env = ctx.backend_environment()
            self.assertNotIn("VOICE_EXTRACT_MEL_ROFORMER_KIM_MODEL", env)
            self.assertEqual(env["VOICE_EXTRACT_BS_ROFORMER_RESURRECTION_MODEL"], str(base[BS]))
            for item in bootstrap.COMPONENTS:
                if item.key not in (BS, MEL):
                    continue
                self.assertTrue(item.optional)
                self.assertEqual([file.expected_size for file in item.files],
                                 [204510749, 2633] if item.key == BS else [913106900])
                for file in item.files:
                    mirror, origin = bootstrap._candidate_urls(file)
                    self.assertTrue(mirror.startswith("https://hf-mirror.com/"))
                    self.assertTrue(origin.startswith("https://huggingface.co/"))
                    self.assertRegex(origin, r"/resolve/[0-9a-f]{40}/")
                    self.assertRegex(file.expected_hash, r"^[0-9a-f]{64}$")

    def test_install_selection_forwards_models_even_when_no_group_is_checked(self):
        def immediate(name, event, work):
            return work(lambda *args: None)

        self.enter(patch.object(self.backend, "_background_task", side_effect=immediate))
        select_asr = self.enter(patch.object(self.backend, "_select_installed_asr",
                                             wraps=self.backend._select_installed_asr))
        self.enter(patch.object(self.backend, "_pause_runtime_worker"))
        self.enter(patch.object(studio, "inspect_installation", return_value={"missing": []}))
        prepare = self.enter(patch.object(studio, "prepare_portable_context",
                                          return_value=SimpleNamespace(python=None, assets={BS: self.root})))
        settings.save_settings({"asr_model": "whisper_turbo", "asr_engine": "whisper"})
        for selection in ({"selected_groups": [], "vocal_separator_models": [BS]}, {"component_keys": [BS]}):
            with self.subTest(selection=selection):
                result = self.backend.bootstrap("install", selection)
                self.assertNotIn("zero_model_entry", result)
                for key, value in selection.items():
                    self.assertEqual(prepare.call_args.kwargs[key], value)
                select_asr.assert_not_called()
                saved = settings.load_settings()
                self.assertEqual((saved["asr_model"], saved["asr_engine"]), ("whisper_turbo", "whisper"))
        assets = {"whisper_small": self.root, "vad_model": self.root}
        prepare.return_value.assets = assets
        self.backend.bootstrap("install", {"component_keys": ["whisper_small"]})
        select_asr.assert_called_once_with(assets, None)
        self.assertEqual(settings.load_settings()["asr_model"], "whisper_small")

    def test_remove_route_only_removes_managed_files_and_falls_back_to_hp2(self):
        handler = SimpleNamespace(server=SimpleNamespace(backend=self.backend))
        with self.assertRaisesRegex(ValueError, "HP2"):
            self.backend.remove_vocal_separator_model({"model_id": "uvr_hp2"})
        with self.assertRaisesRegex(ValueError, "HP2"):
            bootstrap.remove_vocal_separator_model(self.root, "uvr_hp2")
        with self.assertRaises(ValueError):
            bootstrap.remove_vocal_separator_model(self.root, "custom")
        self.enter(patch.object(bootstrap, "inspect_local_tools", return_value={"missing": []}))
        path = self.file(f"resource/models/uvr5/{BS}/BS-Roformer-Resurrection.ckpt")
        config_file = self.file(f"resource/models/uvr5/{BS}/BS-Roformer-Resurrection-Config.yaml")
        custom = self.file(f"resource/models/uvr5/{BS}/custom.pth")
        self.backend.set_settings({"vocal_separator_model": BS})
        self.backend.inspection = {"vocal_separator_models": [{"id": BS, "ready": True}]}
        result = studio_server.StudioRequestHandler._post(
            handler, "/api/bootstrap/remove-vocal-separator", {"model_id": BS})
        self.assertFalse(path.exists() or config_file.exists())
        self.assertTrue(custom.exists())
        self.assertEqual(result["removed_keys"], [BS])
        self.assertFalse(result["inspection"]["vocal_separator_models"][1]["ready"])
        self.assertEqual(settings.load_settings()["vocal_separator_model"], "uvr_hp2")
        self.file(f"resource/models/uvr5/{MEL}/MelBandRoformer.ckpt")
        self.backend.set_settings({"vocal_separator_model": MEL})
        result = self.backend.remove_model_group({"group_key": "all_models"})
        self.assertIn(MEL, result["removed_keys"])
        self.assertEqual(settings.load_settings()["vocal_separator_model"], "uvr_hp2")
        self.assertTrue(custom.exists())

    def test_model_and_yaml_file_dialog_filters(self):
        handler = SimpleNamespace(server=SimpleNamespace(backend=self.backend))
        for kind, label, pattern in (("vocal_model", "人声分离模型权重", "*.ckpt *.pth *.safetensors"),
                                     ("yaml", "模型配置文件", "*.yaml *.yml")):
            with self.subTest(kind=kind), patch.object(studio_server, "pick_files") as pick:
                studio_server.StudioRequestHandler._post(handler, "/api/dialog/pick-files",
                                                        {"kind": kind, "multiple": False})
                pick.assert_called_once_with("选择文件", [(label, pattern)], False)

    def test_hot_launcher_finder_resolves_new_resource_extractor_module(self):
        from launcher import voice_extractor_desktop as desktop

        resource_dir = self.root / "resource"
        init_py = self.file("resource/extractor/__init__.py", "# pkg\n")
        mod_py = self.file("resource/extractor/vocal_separator.py", "SENTINEL = 1\n")
        finder = desktop._ResourceExtractorFinder(resource_dir / "extractor")
        pkg_spec = finder.find_spec("extractor")
        mod_spec = finder.find_spec("extractor.vocal_separator")
        self.assertIsNotNone(pkg_spec)
        self.assertEqual(Path(pkg_spec.origin).resolve(), init_py.resolve())
        self.assertIsNotNone(mod_spec)
        self.assertEqual(Path(mod_spec.origin).resolve(), mod_py.resolve())
        self.assertIsNone(finder.find_spec("extractor.does_not_exist"))
        self.assertIsNone(finder.find_spec("other.module"))



if __name__ == "__main__":
    unittest.main()
