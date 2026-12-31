"""Offline CPU checks for model residency, batched features and episode-local caches."""
from __future__ import annotations

from contextlib import ExitStack, nullcontext
from copy import deepcopy
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from extractor import acoustic_qc, model_pool, whisper_backend
from extractor.nextgen import blas_guard, identity_cluster, pyramid_batching, quality_fusion
from extractor.nextgen.cluster_runtime import ClusterAnalyzer
from extractor.nextgen.embedding_cache import EmbeddingCache, cache_key
from extractor.nextgen.episode_manifold import Anchor, EpisodeManifold
from extractor.nextgen.identity_cluster import AssignResult, Cluster, TargetProfile, TurnEvidence
from extractor.nextgen.scene_dialogue import SceneDialogue
from extractor.nextgen.score_calibration import AdaptiveLLR
from extractor.nextgen.temporal_mining import TemporalMiner
from extractor.nextgen.temporal_prefetch import prefetch_temporal_windows, scene_prefetch_batches, window_quality
from extractor.types import TimeSpan


def setUpModule():
    # Other suites install their own torch doubles after discovery. Bind the real CPU
    # frontend and stage modules only when this suite starts.
    global torch, anime, common, runner, dual_track, s02_separation, WhisperModel
    import torch
    from faster_whisper import WhisperModel

    unittest.addModuleCleanup(torch.set_num_threads, torch.get_num_threads())
    torch.set_num_threads(1)
    import extractor.nextgen.anime_embedding as anime

    backends = patch.dict(sys.modules, {"torchaudio": SimpleNamespace(), "onnxruntime": SimpleNamespace()})
    backends.start()
    unittest.addModuleCleanup(backends.stop)
    import extractor.pipeline_common as common
    import extractor.stages.runner as runner
    import extractor.stages.dual_track as dual_track
    import extractor.stages.s02_separation as s02_separation


class _Resident:
    device = "cuda"

    def to_device(self, device):
        self.device = device
        return True


class WhisperBudgetTests(unittest.TestCase):
    OOM = "CUDA out of memory"
    INVALID_DEVICE = "parallel_for failed: cudaErrorInvalidDevice: invalid device ordinal"

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        enter = stack.enter_context
        enter(patch.dict(os.environ, VOICE_EXTRACT_BATCH_SCALE="1"))
        os.environ.pop("VOICE_EXTRACT_VRAM_GB", None)
        enter(patch("gc.collect", return_value=0))
        self.trace = []
        self.free_gib = 12
        self.peer = _Resident()
        gib = 1024 ** 3

        def memory_info(index):
            self.trace.append(("free", self.peer.device))
            freed = 1. if self.peer.device == "cpu" else 0.
            return int((self.free_gib + freed) * gib), 16 * gib

        cuda = SimpleNamespace(
            is_available=lambda: True, device_count=lambda: 1, current_device=lambda: 0,
            get_device_properties=lambda index: SimpleNamespace(total_memory=16 * gib),
            mem_get_info=memory_info, empty_cache=Mock(),
        )
        enter(patch.object(torch, "cuda", cuda))
        self.pool = model_pool.ModelPool(max_gpu_models=3)
        enter(patch.object(whisper_backend, "MODEL_POOL", self.pool))
        enter(patch.object(whisper_backend, "converted_model", return_value=Path("local-ct2")))
        self.pool.get("peer", lambda: self.peer, device="cuda")
        evict = self.pool.evict_all_gpu

        def record_eviction(exclude=None):
            self.trace.append(("evict", exclude))
            evict(exclude=exclude)

        def load(path, *, device, compute_type, local_files_only):
            self.assertTrue(local_files_only)
            self.trace.append(("load", device, compute_type))
            return SimpleNamespace(device=device)

        self.pool.evict_all_gpu = record_eviction
        enter(patch.dict(sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=load)}))
        self.backend = whisper_backend.FasterWhisperBackend("local-ct2", "cuda")
        self.engine = self.pool.get("whisper", lambda: self.backend, device="cuda")
        self.trace.clear()

    def recognize(self, *errors):
        failures = iter(errors)

        def batch(waves, language, *, batch_size):
            self.assertEqual(batch_size, len(waves))
            self.trace.append((self.backend.model.device, batch_size))
            failure = next(failures, None)
            if failure:
                raise RuntimeError(failure)
            return [{"text": str(int(w[0]))} for w in waves]

        self.backend._batch = batch
        waves = [np.full(32 + i, i, dtype=np.float32) for i in range(8)]
        results = self.engine.recognize_many(waves, language="en")
        self.assertEqual([row["text"] for row in results], list(map(str, range(8))))

    def test_vram_override_disables_live_free_memory_queries(self):
        with patch.dict(os.environ, VOICE_EXTRACT_VRAM_GB="8"):
            self.assertIsNone(model_pool.cuda_free_vram_gb("cuda:0"))
        self.assertEqual(self.trace, [])
        self.assertEqual(model_pool.cuda_free_vram_gb("cuda:0"), self.free_gib)

    def test_tight_budget_evicts_peers_then_limits_only_this_call(self):
        default = self.backend._default_batch_size()
        self.free_gib = 1.2  # Eviction raises the live budget to 2.2 GiB.
        self.recognize()
        self.assertEqual(self.trace, [
            ("free", "cuda"), ("evict", "whisper"), ("free", "cpu"),
            ("cuda", 3), ("cuda", 3), ("cuda", 2),
        ])
        self.assertEqual(self.backend.batch_size, default)
        self.assertEqual(self.backend._default_batch_size(), default)
        self.assertFalse(self.backend._oom_batch_reduced)
        self.trace.clear()
        self.free_gib = 12
        self.recognize()
        self.assertEqual(self.trace, [("free", "cpu"), ("cuda", 8)])

    def test_whisper_seek_preserves_words_and_long_sentence_splits_across_batch_sizes(self):
        from extractor.transcription import WhisperSegmenter

        pulse = np.ones(16000, dtype=np.float32)
        pulse[12000:] = 0.
        waves = [np.resize(pulse, round(duration * 16000)) for duration in (60., 59., 46.07, 46.)]
        batches = []

        def transcribe(audio, *, clip_timestamps, batch_size, **kwargs):
            batches.append(batch_size)
            segments = []
            for clip in clip_timestamps:
                start_time = clip["start"] / 16000.
                seek = int(start_time * 100)
                self.assertEqual(clip["start"] % 4000, 0)
                self.assertEqual(seek, start_time * 100)
                origin = seek / 100.
                seconds = (clip["end"] - clip["start"]) // 16000
                words = [SimpleNamespace(word=f" w{i}", start=origin + i,
                                         end=origin + (i + .75 if i + 1 < seconds else seconds))
                         for i in range(seconds)]
                segments.append(SimpleNamespace(seek=seek, words=words, text="".join(w.word for w in words)))
            return segments, None

        module = sys.modules["faster_whisper"]
        module.__version__ = "1.1.1"
        module.BatchedInferencePipeline = lambda model: SimpleNamespace(transcribe=transcribe)

        def recognize(free_gib, expected_batches):
            batches.clear()
            with patch.object(whisper_backend, "cuda_free_vram_gb", return_value=free_gib):
                results = self.engine.recognize_many(waves, language="en")
            self.assertEqual(batches, expected_batches)
            self.assertEqual([len(row["chunks"]) for row in results], [60, 59, 46, 46])
            self.assertFalse(any(w["timing_estimated"] for row in results for w in row["chunks"]))
            span = TimeSpan(0., 46.)
            parts = WhisperSegmenter._timed_parts_for_result(results[-1], 0., 46., span)
            sentence, = WhisperSegmenter._candidates_from_span_parts(parts, span, max_gap=1.2, span_index=3)
            self.assertEqual((sentence.start, sentence.end), (0., 46.))
            split = acoustic_qc.split_overlong_sentences([sentence], waves[-1], {3: [sentence]})
            self.assertGreater(len(split), 1)
            self.assertTrue(all(part.duration <= 12. for part in split))
            self.assertEqual("".join(part.whisper_text for part in split), sentence.whisper_text)
            return results, split

        self.assertEqual(recognize(2.50, [4]), recognize(1.99, [2, 2]))

        for shift in (-1, 1):
            seek = 100 + shift  # The second one-second clip starts at frame 100.
            origin = seek / 100.
            words = [SimpleNamespace(word="ok", start=origin, end=origin + .5),
                     SimpleNamespace(word="late", start=origin + .75, end=origin + 1.1)]
            segment = SimpleNamespace(seek=seek, text="ok late", words=words)
            self.backend._batched_pipeline.transcribe = Mock(return_value=([segment], None))
            valid, late = self.backend._batch([pulse, pulse], "en")[1]["chunks"]
            self.assertEqual(valid["timestamp"], (0., .5))
            self.assertFalse(valid["timing_estimated"])
            self.assertEqual(late["timestamp"], (.75, 1.))
            self.assertTrue(late["timing_estimated"])

    def test_word_alignment_isolates_inputs_preserves_continuations_and_exact_gap(self):
        from extractor import transcription

        model = WhisperModel.__new__(WhisperModel)
        model.frames_per_second = 100
        original_add = model.add_word_timestamps
        tokenizer = SimpleNamespace(eot=100)
        # The 600 ms opening word exceeds twice the median but follows no pause.
        points = [(0., .6), (.6, .8), (.8, 1.), (1., 1.2), (2.4, 2.6)]

        def find_alignment(tokenizer, text_tokens, encoder_output, frames):
            aligned = []
            for tokens, size in zip(text_tokens, frames):
                self.assertEqual(tokens, list(range(5)))
                times = points if size < 3000 else [*points[:-1], (29.8, 30.)]
                aligned.append([dict(word=f" w{i}", tokens=[i], start=a, end=b, probability=1.)
                                for i, (a, b) in enumerate(times)])
            return aligned

        model.find_alignment = align = Mock(side_effect=find_alignment)
        pipeline = SimpleNamespace(last_speech_timestamp=0.)

        def decode(clips, batch_size):
            for first in range(0, len(clips), batch_size):
                segments, frames = [], []
                for clip in clips[first:first + batch_size]:
                    start, end = clip["start"] / 16000., clip["end"] / 16000.
                    frames.append(round((end - start) * 100))
                    segments.append([dict(seek=int(start * 100), start=start, end=end,
                                          tokens=[*range(5), tokenizer.eot])])
                pipeline.last_speech_timestamp = model.add_word_timestamps(
                    segments, tokenizer, None, frames, "", "", pipeline.last_speech_timestamp)
                for (sub,) in segments:
                    words = [SimpleNamespace(**word) for word in sub["words"]]
                    yield SimpleNamespace(seek=sub["seek"], words=words, text="".join(w.word for w in words))

        pipeline.transcribe = lambda audio, **kw: (decode(kw["clip_timestamps"], kw["batch_size"]), None)
        module = sys.modules["faster_whisper"]
        module.__version__ = "1.1.1"
        module.BatchedInferencePipeline = lambda _: pipeline
        self.backend.model = model
        wave = np.ones(196800, dtype=np.float32)  # 12.30 seconds
        solo = self.backend.recognize_many([wave, wave], language="en", batch_size=1)[1]
        paired = self.backend.recognize_many([wave, wave], language="en", batch_size=2)[1]
        self.assertEqual([len(call.args[1]) for call in align.call_args_list], [1, 1, 2])
        self.assertEqual(solo["chunks"][0]["timestamp"], (0., .6))
        self.assertEqual(paired, solo)
        long_wave = np.ones(480000 + len(wave), dtype=np.float32)
        for size in (1, 2):
            chunks = self.backend._batch([long_wave], "en", batch_size=size)[0]["chunks"]
            self.assertEqual([word["timestamp"] for word in chunks[4:6]], [(29.8, 30.), (30., 30.6)])

        spans = [TimeSpan(i * 13., i * 13. + 12.3) for i in range(17)]
        audio = torch.ones(round(spans[-1].end * 16000))

        def sentences(free_gib, batches):
            align.reset_mock()
            with patch.object(whisper_backend, "cuda_free_vram_gb", return_value=free_gib), \
                    patch.object(whisper_backend, "whisper_backend", return_value=self.engine), \
                    patch.object(transcription, "whisper_snapshot", return_value=Path("local-ct2")):
                rows = transcription.WhisperSegmenter().transcribe_spans(
                    Path("offline.wav"), spans, waveform=audio, max_gap=1.2, language="en")
            self.assertEqual([len(call.args[1]) for call in align.call_args_list], batches)
            self.assertEqual([(r.start, r.end) for r in rows], [(s.start, s.start + 2.6) for s in spans])
            return [r.diagnostics["word_timestamps"] for r in rows]

        self.assertEqual(sentences(4.5, [16, 1]), sentences(9.5, [17]))
        align.side_effect = None
        align.return_value = [[{}]]
        with self.assertRaises(KeyError):
            self.backend._batch([wave], "en")
        self.assertEqual(model.add_word_timestamps, original_add)
        self.assertIs(model.find_alignment, align)

    def test_ct2_without_unload_drops_both_references_and_reloads_on_cuda(self):
        self.backend.model.model = object()
        self.backend._batched_pipeline = SimpleNamespace(model=self.backend.model)
        self.pool.evict_all_gpu()
        self.assertEqual(self.backend.device, "unloaded")
        self.assertFalse(self.pool._on_gpu(self.backend))
        self.assertIsNone(self.backend.model)
        self.assertIsNone(self.backend._batched_pipeline)
        self.assertTrue(self.backend.to_device("cuda"))
        self.assertEqual((self.backend.device, self.backend.model.device), ("cuda", "cuda"))
        self.assertEqual(self.trace, [("evict", None), ("load", "cuda", "float16")])

    def test_oom_halves_after_eviction_and_recovers_once_on_cuda(self):
        self.recognize(self.OOM, self.INVALID_DEVICE)
        self.assertEqual(self.trace, [
            ("free", "cuda"), ("cuda", 8), ("evict", "whisper"), ("cuda", 4),
            ("evict", "whisper"), ("load", "cuda", "float16"), *[("cuda", 2)] * 4,
        ])
        self.assertEqual(self.peer.device, "cpu")
        self.assertEqual(self.backend.device, "cuda")
        self.assertFalse(self.backend._force_cpu_fallback)
        self.assertTrue(self.backend._oom_batch_reduced)
        self.assertEqual(self.backend.batch_size, 2)

    def test_second_cuda_error_after_rebuild_pins_cpu_int8_across_tasks(self):
        self.recognize(self.OOM, self.INVALID_DEVICE, self.INVALID_DEVICE)
        self.assertEqual(self.trace, [
            ("free", "cuda"), ("cuda", 8), ("evict", "whisper"), ("cuda", 4),
            ("evict", "whisper"), ("load", "cuda", "float16"), ("cuda", 2),
            ("load", "cpu", "int8"), *[("cpu", 2)] * 4,
        ])
        self.assertTrue(self.backend._force_cpu_fallback)
        self.pool.clear_task_state()
        self.trace.clear()
        self.recognize()
        self.assertEqual(self.trace, [("cpu", 4), ("cpu", 4)])
        self.assertEqual(model_pool.effective_device(self.engine), "cpu")


class EpisodeResidencyTests(unittest.TestCase):
    def test_selective_eviction_protects_whitelist_exclusion_and_active_lease(self):
        class Kept(_Resident):
            pass

        pool = model_pool.ModelPool(max_gpu_models=6)
        engines = dict(idle=_Resident(), kept=Kept(), active=_Resident(), excluded=_Resident())
        for key, engine in engines.items():
            pool.get(key, lambda engine=engine: engine, device="cuda")
        with patch.object(model_pool.ModelPool, "_release_cuda_cache"), patch("gc.collect"):
            with pool.lease("active", "cuda"):
                self.assertTrue(pool.evict_idle_except(keep_types=(Kept,), exclude="excluded"))
                self.assertEqual({k: v.device for k, v in engines.items()},
                                 dict(idle="cpu", kept="cuda", active="cuda", excluded="cuda"))
                self.assertFalse(pool.evict_idle_except(keep_types=(Kept,), exclude="excluded"))
            self.assertTrue(pool.evict_idle_except(keep_types=(Kept,), exclude="excluded"))
            self.assertEqual(engines["active"].device, "cpu")

    def test_identity_stage_keeps_both_verifiers_at_14_gib(self):
        from extractor.speaker import CAMPlusVerifier, SpeakerVerifier
        import extractor.stages.multi_speaker as multi_speaker

        with patch.object(common, "MODEL_POOL") as pool, patch.object(runner, "cuda_vram_gb") as vram:
            vram.return_value = 13.99
            runner.prepare_identity_models()
            pool.evict_all_gpu.assert_called_once_with()
            pool.evict_idle_except.assert_not_called()
            pool.reset_mock()
            vram.return_value = 14.
            multi_speaker.prepare_identity_models()
            pool.evict_idle_except.assert_called_once_with(keep_types=(SpeakerVerifier, CAMPlusVerifier))
            pool.evict_all_gpu.assert_not_called()

    def test_finish_episode_always_clears_state_and_keeps_only_healthy_large_gpu_between_episodes(self):
        for gib, has_next, failure, keep in (
            (14., True, None, True), (13.99, True, None, False),
            (24., False, None, False), (24., True, "episode", False), (24., True, "close", False),
        ):
            with self.subTest(gib=gib, has_next=has_next, failure=failure), \
                    patch.object(common, "MODEL_POOL") as pool, patch.object(runner, "gc"), \
                    patch.object(runner, "cuda_vram_gb", return_value=gib):
                pipeline = SimpleNamespace(options=SimpleNamespace(cleanup_work=False),
                                           _pitch_span_cache={1: 2}, _subtitle_join_guard=None)
                verifier, context, detector = Mock(), Mock(), Mock()
                if failure == "close":
                    verifier.close.side_effect = RuntimeError("interrupted")
                with self.assertRaisesRegex(RuntimeError, "interrupted") if failure else nullcontext():
                    try:
                        if failure == "episode":
                            raise RuntimeError("interrupted")
                    finally:
                        runner.finish_episode(pipeline, verifier, context, detector,
                                              has_next=has_next, root=None, output=None)
                pool.clear_task_state.assert_called_once_with()
                self.assertEqual(pool.evict_all_gpu.call_count, int(not keep))
                self.assertEqual(pipeline._pitch_span_cache, {})
                for resource in (verifier, context, detector):
                    resource.close.assert_called_once_with()

    def test_batch_reuses_untrimmed_reference_bytes_but_always_separates_target(self):
        from extractor.stages.s07_export import S07ExportMethods

        pipeline = S07ExportMethods()
        pipeline.device = "cpu"
        calls = []

        def separate(value):
            calls.append([src for src, _ in value.items])
            for src, dest in value.items:
                dest.write_bytes(bytes([len(calls)]) + src.read_bytes())

        def episodes(refs, targets, *args, **kwargs):
            for i, (ref, target) in enumerate(zip(refs, targets), 1):
                stem, output = root / f"ref-{i}.wav", root / f"target-{i}.wav"
                runner._separate_stems(pipeline, [(ref, stem)], (target, output), "uvr", common._noop_progress)
                self.assertEqual(stem.read_bytes(), b"\x01reference\x00\xff")
                self.assertEqual(output.read_bytes(), bytes([i]) + b"target")
                stem.write_bytes(b"trimmed")
            self.assertEqual(len(pipeline._batch_ref_stem_cache), 1)
            return pipeline._batch_ref_stem_dir

        with tempfile.TemporaryDirectory() as folder, patch.object(common, "MODEL_POOL") as pool, \
                patch.object(s02_separation.SeparationStage, "run", side_effect=separate):
            root = Path(folder)
            first, second, target = (root / name for name in ("a.wav", "b.wav", "episode.wav"))
            for path in (first, second):
                path.write_bytes(b"reference\x00\xff")
            target.write_bytes(b"target")
            pipeline._run_many = episodes
            cache_dir = pipeline.run_many([first, second], [target, target])
            self.assertEqual(calls, [[first, target], [target]])
            self.assertFalse(cache_dir.exists())
            self.assertIsNone(pipeline._batch_ref_stem_cache)
            self.assertIsNone(pipeline._batch_ref_stem_dir)
            pool.evict_all_gpu.assert_called_once_with()


class CpuEquivalenceTests(unittest.TestCase):
    def test_overlapping_blas_guards_preserve_last_callers_openmp_threads(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from threadpoolctl import ThreadpoolController

        first_inside, second_inside = Event(), Event()
        blas = ThreadpoolController().select(user_api="blas")
        self.assertTrue(blas.lib_controllers)

        def counts():
            return [lib.num_threads for lib in blas.lib_controllers]

        def first():
            torch.set_num_threads(1)
            with blas_guard.single_thread_blas():
                first_inside.set()
                self.assertTrue(second_inside.wait(10))

        def second(first_done):
            with blas_guard.single_thread_blas():
                second_inside.set()
                first_done.result(timeout=10)
                self.assertEqual(counts(), [1] * len(blas.lib_controllers))
                torch.set_num_threads(4)
            # OpenMP settings can be thread-local. Read them on the thread that restored BLAS.
            return torch.get_num_threads(), counts()

        original = torch.get_num_threads()
        try:
            with blas.limit(limits=2), ThreadPoolExecutor(max_workers=2) as workers:
                before = counts()
                first_done = workers.submit(first)
                self.assertTrue(first_inside.wait(10))
                threads, after = workers.submit(second, first_done).result(timeout=15)
                self.assertEqual(threads, 4)
                self.assertEqual(after, before)
        finally:
            torch.set_num_threads(original)

    def test_blas_limits_restore_once_after_nested_and_exceptional_exits(self):
        with blas_guard.single_thread_blas():
            self.assertEqual(blas_guard._users, 1)
        self.assertEqual(blas_guard._users, 0)
        levels = [6]
        library = SimpleNamespace(openblas_get_num_threads=lambda: levels[-1],
                                  openblas_set_num_threads=lambda count: levels.append(count))
        # Exercise the bundled fallback without changing the host's native BLAS.
        with patch.dict(sys.modules, {"threadpoolctl": None}), \
                patch.object(blas_guard, "_loaded_libraries", return_value=[library]):
            for fail in (False, True):
                with self.assertRaisesRegex(ValueError, "body") if fail else nullcontext():
                    with blas_guard.single_thread_blas():
                        with blas_guard.single_thread_blas():
                            self.assertEqual(levels[-1], 1)
                        self.assertEqual(levels[-1], 1)
                        if fail:
                            raise ValueError("body")
                self.assertEqual(levels[-1], 6)
        self.assertEqual(levels, [6, 1, 6, 1, 6])

    def test_adaptive_llr_cached_and_leave_one_out_normalizations_match_direct_statistics(self):
        llr = AdaptiveLLR([[3, 2, 1], [1, 0, 0], [3, -1, 1]],
                          [[1, 0, 0], [0, 1, 0], [1, 1, 2], [0, 0, 1], [-1, 1, 0]],
                          floor=.55, scale=.07, top_k=3)
        # Constructor priors already queried the default center.
        llr._center_stats = None
        other_center = llr.references[1:].mean(axis=0)
        other_center /= np.linalg.norm(other_center)
        probe = np.array([2., 3., 1.])
        score = .63

        def standardize(scores):
            top = np.sort(scores)[-llr.top_k:]
            return (score - top.mean()) / max(top.std(), llr.scale)

        with patch.object(llr, "_stats", wraps=llr._stats) as stats:
            for options in ({}, {}, {"center": other_center}, {"cohorts": llr.cohorts[1:]}, {}):
                center = options.get("center", llr.center)
                cohort = options.get("cohorts", llr.cohorts)
                expected = (standardize(cohort @ center)
                            + standardize(cohort @ (probe / np.linalg.norm(probe)))) / 2
                self.assertLess(abs(llr.normalize(score, probe, **options) - expected), 1e-12)
            # Five probe statistics, one default center and two leave-one-out centers.
            self.assertEqual(stats.call_count, 8)

    def test_profile_score_uses_current_contents_even_after_in_place_edits(self):
        probe = np.array([3., 4., 0.], dtype=np.float32)
        center = np.array([0., 0., 2.], dtype=np.float32)
        rows = np.array([[3., 4., 0.], [0., 2., 0.], [0., 0., 7.]], dtype=np.float32)

        def cosine(a, b):
            a, b = a.astype(float), b.astype(float)
            return float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))

        def check():
            best = sorted(cosine(probe, row) for row in rows)[-2:]
            expected = max(cosine(probe, center), sum(best) / 2 - .02)
            self.assertLess(abs(identity_cluster.profile_score(probe, center, rows) - expected), 1e-12)

        check()
        hits = identity_cluster._normalized_snapshot.cache_info().hits
        check()
        self.assertEqual(identity_cluster._normalized_snapshot.cache_info().hits, hits + 2)
        rows[0] *= -1
        check()
        center[:] = probe
        check()
        probe *= -1
        check()

    def test_geometry_and_scene_caches_isolate_anchor_spans_rival_sets_and_queries(self):
        target, rival, third = np.eye(3)
        profile = TargetProfile(target, target, .55, .55)
        turns = [TurnEvidence(i, 2. * i, 2. * i + 2., 2., v, v)
                 for i, v in enumerate((target, rival, third) * 2)]
        clusters = [Cluster(9, (1, 4), rival, rival, 1., 1., 4.),
                    Cluster(11, (2, 5), third, third, 1., 1., 4.)]
        anchors = [Anchor(t.index, t.start, t.end, target, target, 1., {},
                          supports=(("stem", t.start, t.end),)) for t in (turns[0], turns[3])]
        manifold = EpisodeManifold(profile, None, None, .06)
        manifold.fit_competitors(turns, clusters)
        manifold.fit(anchors)
        scene = SceneDialogue(turns, clusters, profile, anchors, manifold.scales)
        probe = .6 * target + .8 * rival
        query = (probe, probe, 2.2, 3.)

        def evaluate(span=None, excluded=()):
            opts = dict(exclude_span=span, excluded_cluster_ids=excluded)
            return manifold.geometry(*query, **opts), scene.evaluate(*query, **opts)

        full = deepcopy(evaluate())
        clipped = deepcopy(evaluate((0., 6.)))
        masked = deepcopy(evaluate(excluded={9}))
        self.assertEqual(full[0]["supports"], [[0., 2.], [6., 8.]])
        self.assertEqual(clipped[0]["supports"], [[6., 8.]])
        self.assertEqual(clipped[0]["support_sources"], [("stem", 6., 8.)])
        self.assertNotEqual(full[0]["margin"], masked[0]["margin"])
        self.assertNotEqual(full[1]["transition_observations"], clipped[1]["transition_observations"])
        self.assertIn("9", full[1]["active_cast"])
        self.assertNotIn("9", masked[1]["active_cast"])
        self.assertEqual(scene.evaluate(*query), masked[1])
        self.assertIsNone(evaluate(excluded={9, 11})[1])
        self.assertNotEqual(scene.evaluate(target, target, 2.2, 3., excluded_cluster_ids=())["acoustic_log_odds"],
                            full[1]["acoustic_log_odds"])
        self.assertEqual(evaluate((0., 6.)), clipped)
        self.assertEqual(evaluate(excluded={9}), masked)
        self.assertEqual(evaluate(), full)
        manifold.fit(anchors[::-1])
        self.assertEqual(evaluate()[0]["supports"], [[6., 8.], [0., 2.]])

    def test_batched_fbank_matches_scalar_for_mixed_lengths_peaks_and_silence(self):
        rng = torch.Generator().manual_seed(73)

        def noise(n):
            return torch.rand(n, generator=rng) * 2 - 1

        waves = [.2 * noise(4960), torch.zeros(4960), noise(7520), 4 * noise(4960),
                 .0002 * noise(4960), noise(3199)]
        self.assertGreater(float(waves[3].abs().max()), 1.)
        with patch.object(anime, "_equal_length_fbank", wraps=anime._equal_length_fbank) as compute:
            rows = anime.speechbrain_compatible_fbank_batch(waves)
            self.assertCountEqual([tuple(c.args[0].shape) for c in compute.call_args_list], [(3, 4960), (1, 7520)])
        self.assertEqual(len(rows), len(waves))
        for i, (wave, row) in enumerate(zip(waves, rows)):
            with self.subTest(index=i):
                if i in (1, 5):
                    self.assertIsNone(row)
                    with self.assertRaises(anime.InsufficientSpeech):
                        anime.speechbrain_compatible_fbank(wave)
                else:
                    expected = anime.speechbrain_compatible_fbank(wave)
                    self.assertEqual(row.shape, expected.shape)
                    # Values sit near ~100 dB in float32 (1 ULP = 7.63e-6); allow 2 ULPs for batched SGEMM order.
                    torch.testing.assert_close(row, expected, rtol=1e-6, atol=2e-5)

    def test_anime_encoders_share_one_feature_batch_and_reject_corrupt_pcm(self):
        encoders = [SimpleNamespace(device="cpu", feature_version=name,
                                    feature_cache=EmbeddingCache(Path("."), enabled=False),
                                    run_features=Mock(return_value=np.ones((1, 192), dtype=np.float32)))
                    for name in ("char", "va")]
        waves = [torch.zeros(3200), torch.linspace(-.5, .5, 3200)]
        with patch.object(anime, "speechbrain_compatible_fbank_batch",
                          wraps=anime.speechbrain_compatible_fbank_batch) as frontend:
            results = pyramid_batching.anime_batch(encoders, waves)
            frontend.assert_called_once()
        self.assertIsNone(results[0])
        self.assertEqual(len(results[1]), 2)
        for encoder in encoders:
            encoder.run_features.assert_called_once()
        with self.assertRaisesRegex(ValueError, "finite mono"):
            pyramid_batching.anime_batch(encoders, [torch.full((3200,), float("nan"))])


def _exhaustive_joins(spans, primary, secondary, forbidden, limit):
    """Score every pair up front and apply the gap test to the actual accumulated span."""
    same = (primary @ primary.T >= .76) & (secondary @ secondary.T >= .64)
    joined = [spans[0]]
    for i, right in enumerate(spans[1:], 1):
        left = joined[-1]
        blocked = any(min(right.start, b.end) - max(left.end, b.start) > .01
                      and not (b.start <= spans[i - 1].start + .02 and b.end >= right.end - .02)
                      for b in forbidden)
        merged = TimeSpan(left.start, max(left.end, right.end))
        if same[i - 1, i] and not blocked and right.start - left.end <= .85 and merged.duration <= limit:
            joined[-1] = merged
        else:
            joined.append(right)
    return joined


class SpeakerWindowTests(unittest.TestCase):
    def test_prefilter_and_camplus_cascade_match_exhaustive_adjacent_scores(self):
        from extractor.stages.sentence_assembly import SentenceAssemblyMethods

        spans = [TimeSpan(a, b) for a, b in [
            (0., 1.), (1.2, 2.), (2.4, 3.),       # short gap, then primary veto
            (5., 7.5), (7.6, 9.5),                 # combined duration exceeds limit
            (11., 12.), (12.3, 13.),               # forbidden gap
            (15., 18.), (15.4, 16.), (18.25, 18.8),  # nested middle hides the true left end
            (20., 21.), (21.1, 22.),               # secondary veto
        ]]
        forbidden = [TimeSpan(12.05, 12.2)]
        primary = np.tile([1., 0.], (len(spans), 1))
        secondary = primary.copy()
        primary[2] = secondary[-1] = [0., 1.]
        expected = _exhaustive_joins(spans, primary, secondary, forbidden, 4.)
        by_sample = {round(s.start * 16000): i for i, s in enumerate(spans)}
        calls = []

        def encoder(name, vectors):
            def embed(parts, progress):
                indexes = [by_sample[p.storage_offset()] for p in parts]
                calls.append((name, indexes))
                return vectors[indexes]
            return SimpleNamespace(_embeddings_from_waveforms=embed)

        verifier = SimpleNamespace(primary=encoder("primary", primary), secondary=encoder("CAM++", secondary),
                                   _ensure_secondary=Mock())
        pipeline = SentenceAssemblyMethods()
        pipeline.options = SimpleNamespace(max_sentence_seconds=4.)
        pipeline._identity_join_allowed = lambda *args: True
        wave = torch.zeros(22 * 16000)
        actual = pipeline._merge_short_silence_same_speaker(
            spans[::-1], verifier, None, wave, common._noop_progress, forbidden_joins=forbidden)
        self.assertEqual(actual, expected)
        self.assertEqual(calls, [("primary", [0, 1, 2, 7, 8, 9, 10, 11]), ("CAM++", [0, 1, 7, 8, 9, 10, 11])])

        calls.clear()
        pair = spans[1:3]
        self.assertEqual(pipeline._merge_short_silence_same_speaker(
            pair, verifier, object(), wave, common._noop_progress), pair)
        self.assertEqual(calls, [("primary", [1, 2])])
        verifier._ensure_secondary.assert_not_called()

    def test_micro_windows_match_sample_bounds_and_reuse_the_parent_feature_bus(self):
        from extractor.feature_bus import feature_scope, shared_fbank
        from extractor.stages.s03_guards import S03GuardsMethods

        wave = torch.arange(80013, dtype=torch.float32)[13:]
        spans = [TimeSpan(0., 2.35), TimeSpan(2.4, 2.6), TimeSpan(2.626, 5.3)]
        expected = []
        for span in spans:
            bounds = acoustic_qc.speaker_change_window_bounds(wave.numel(), span.start, span.end)
            windows = acoustic_qc.speaker_change_windows(wave, span.start, span.end)
            self.assertEqual(len(windows), len(bounds))
            for (a, b), window in zip(bounds, windows):
                self.assertEqual(b - a, 9600)
                np.testing.assert_array_equal(window, wave[a:b].numpy())
            expected.extend(bounds)
        self.assertEqual(expected[:10], [(i, i + 9600) for i in [*range(0, 25601, 3200), 28000]])
        self.assertEqual(expected[-1], (70400, 80000))

        def embed(windows):
            self.assertEqual([bus.bounds(w) for w in windows], expected)
            for w in windows:
                self.assertEqual(w.untyped_storage().data_ptr(), wave.untyped_storage().data_ptr())
                shared_fbank(w, lambda part: part.unfold(0, 400, 160), "test")
            return np.ones((len(windows), 2))

        verifier = SimpleNamespace(primary=SimpleNamespace(_embeddings_from_waveforms=embed),
                                   secondary=None, _boundary_secondary_factory=None)
        with feature_scope(wave) as (bus,), patch.object(common, "LocalSpeakerTurnSplitter") as splitter:
            splitter.return_value.confirm_many_boundary_proposals.side_effect = (
                lambda pcm, proposals: [points for _, points in proposals])
            output = S03GuardsMethods()._split_micro_window_changes(
                spans, verifier, None, wave, common._noop_progress)
            self.assertEqual(output, spans)
            frames_per_window = 1 + (9600 - bus.SUPPORT) // bus.HOP
            self.assertEqual(bus.reused_frames, frames_per_window * len(expected))


def _analyzer(shared=None):
    analyzer = ClusterAnalyzer.__new__(ClusterAnalyzer)
    target = np.array([1., 0.])
    analyzer.profile = TargetProfile(target, target, .55, .55)
    analyzer.negatives = ()
    analyzer.stem, analyzer.raw_stem = Path("stem.wav"), Path("raw.wav")
    analyzer.source_hash, analyzer.raw_hash, analyzer.model_hash = "stem", "raw", "encoder"
    analyzer.cache = EmbeddingCache(Path("."), enabled=False)
    analyzer.raw_waveform = torch.cos(torch.arange(24000, dtype=torch.float32) * 2.5)
    analyzer.waveform = .5 * analyzer.raw_waveform
    analyzer._shared_caches = shared
    analyzer._shared_caches_borrowed = shared is not None
    analyzer.owns_encoders = analyzer.owns_tertiary = analyzer.owns_anime = False
    return analyzer


class TemporalCacheTests(unittest.TestCase):
    def _multichannel_miner(self, *, match, turn_count=4):
        analyzer = _analyzer()
        target, rival = np.eye(2, dtype=np.float32)
        character, drift = np.eye(2, 192, dtype=np.float32)
        vector = target if match else rival
        analyzer.profile = TargetProfile(target, target, .55, .55, tertiary_centroid=target,
                                         anime_char_centroid=character, anime_va_centroid=character)
        analyzer.raw_waveform = analyzer.raw_waveform.repeat(8)
        analyzer.waveform = analyzer.raw_waveform * .5
        analyzer.anime_hash, analyzer.tertiary_hash = "anime", "wavlm"
        for name in ("cache", "anime_cache", "raw_cache", "tertiary_cache"):
            setattr(analyzer, name, EmbeddingCache(Path("."), enabled=False, max_memory_entries=64))
        scalar = Mock(side_effect=AssertionError("unexpected single-window inference"))

        def batch_embed(parts, *, batch_size):
            return torch.from_numpy(vector).expand(len(parts), -1)

        def encoder():
            return SimpleNamespace(device="cpu", _embedding_from_waveform=scalar, encode=scalar,
                                   _embeddings_from_waveforms=batch_embed)

        analyzer.encoders = (encoder(), encoder())
        analyzer.tertiary = encoder()
        analyzer.anime_encoders = (encoder(), encoder())
        anime_pair = (drift, character if match else drift)
        batches = patch.object(pyramid_batching, "anime_batch",
                               side_effect=lambda encoders, waves: [anime_pair if w.any() else None for w in waves])
        batches.start()
        self.addCleanup(batches.stop)
        turns = [TurnEvidence(i, 3. * i, 3. * i + 2.5, 2.5, vector, vector) for i in range(turn_count)]
        candidates = AssignResult((), None, (False,) * len(turns), (-1,) * len(turns), "no_target")
        miner = TemporalMiner(analyzer, turns, candidates, .06, (), None)
        return miner, scalar, drift

    @patch.dict(os.environ, VOICE_EXTRACT_PERSIST_CACHE="0")
    def test_evicted_anchor_character_survives_bank_roundtrip_and_rejects_drift(self):
        from extractor.nextgen.bootstrap_bank import evidence_spans, merge_profile
        from extractor.stages.identity_support import CrossEpisodeBank

        miner, scalar, drift = self._multichannel_miner(match=True)
        analyzer = miner.analyzer
        miner._cohort = lambda *args: (.5, .5)
        analyzer.prefetch = Mock(wraps=analyzer.prefetch)
        collect = miner._collect_prototypes

        def collect_without_inference():
            key = cache_key(analyzer.source_hash, 0., 1.8, analyzer.anime_hash)
            self.assertNotIn(key, analyzer.anime_cache.memory)
            with patch.object(analyzer, "embed_anime", side_effect=AssertionError("re-encoded anchor")):
                collect()

        with patch.object(miner, "_collect_prototypes", side_effect=collect_without_inference):
            miner.run()
        self.assertEqual(analyzer.prefetch.call_count, 2)
        scalar.assert_not_called()
        first = next(v for v in miner.prototypes if (v.start, v.end) == (0., 1.8))
        np.testing.assert_array_equal(first.anime_char, drift)
        context = {"references": ["target"]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bank.npz"
            CrossEpisodeBank(path, (), ()).update([first], context=context)
            loaded = CrossEpisodeBank(path, (), ()).vectors_for(context)
        self.assertEqual(len(loaded), 1)
        np.testing.assert_array_equal(loaded[0].anime_char, drift)
        self.assertIs(merge_profile(miner.profile, loaded), miner.profile)
        self.assertEqual(evidence_spans(loaded, profile=miner.profile), ())

    @patch.dict(os.environ, VOICE_EXTRACT_PERSIST_CACHE="0")
    def test_silent_micro_window_does_not_trigger_scene_prefetch(self):
        miner, scalar, _ = self._multichannel_miner(match=False, turn_count=2)
        analyzer = miner.analyzer
        analyzer.waveform[:8000].zero_()
        analyzer.anime_encoders[0].encode = Mock(side_effect=anime.InsufficientSpeech)
        with patch.object(analyzer, "prefetch", wraps=analyzer.prefetch) as request:
            _, rows = miner.run()
        self.assertIsNone(miner.anime[(0., .5)])
        self.assertTrue(any("scene_probe" in row for row in rows["0"]))
        request.assert_called_once()
        scalar.assert_not_called()

    @patch.dict(os.environ, VOICE_EXTRACT_PERSIST_CACHE="0")
    def test_lru_refresh_and_batched_scene_refill_across_all_encoders(self):
        cache = EmbeddingCache(Path("."), enabled=False, max_memory_entries=16)
        pair = tuple(np.eye(2, dtype=np.float32))
        cache.put_many((i, pair) for i in range(16))
        cache.get_many(range(4))
        cache.put_many((i, pair) for i in range(16, 28))
        self.assertEqual(list(cache.memory), [*range(4), *range(16, 28)])

        miner, scalar, _ = self._multichannel_miner(match=False)
        analyzer = miner.analyzer
        prefetch = analyzer.prefetch
        batches = {False: [], True: []}

        def record(spans, *, raw_spans, tertiary_filter, dry_dual=True):
            self.assertEqual(blas_guard._users, 0)
            self.assertCountEqual(spans, raw_spans)
            scene = miner.dialogue is not None
            batches[scene].append(len(set(spans)))
            self.assertEqual(dry_dual, not scene)
            prefetch(spans, raw_spans=raw_spans, tertiary_filter=tertiary_filter, dry_dual=dry_dual)

        analyzer.prefetch = record
        _, rows = miner.run()
        self.assertTrue(all(any("scene_probe" in row for row in local) for local in rows.values()))
        self.assertEqual(batches, {False: [48, 48], True: [48, 48]})
        # With persistence disabled, each cache miss requires a fresh encoding.
        self.assertEqual(analyzer.cache.misses, sum(batches[False]))
        for auxiliary in (analyzer.anime_cache, analyzer.raw_cache, analyzer.tertiary_cache):
            self.assertGreater(auxiliary.misses, analyzer.cache.misses)
        scalar.assert_not_called()
        # A warm scene probe must not reorder the LRU or issue another prefetch.
        warm = miner.turns[-2:]
        order = list(analyzer.anime_cache.memory)
        with patch.object(analyzer, "prefetch") as request:
            self.assertEqual(list(scene_prefetch_batches(miner, warm)), [warm])
            self.assertEqual(list(analyzer.anime_cache.memory), order)
            request.assert_not_called()
            # Simulate two independent evictions while the primary cache still hits.
            for turn, cache, source, digest in (
                    (warm[0], analyzer.anime_cache, analyzer.source_hash, analyzer.anime_hash),
                    (warm[1], analyzer.raw_cache, analyzer.raw_hash, analyzer.model_hash)):
                key = cache_key(source, turn.start, turn.start + .5, digest)
                cache.memory["other"] = cache.memory.pop(key)
            prefetch_temporal_windows(miner, warm)
            self.assertTrue(miner._prefetched_turn_indexes.isdisjoint(t.index for t in warm))

    @patch.dict(os.environ, VOICE_EXTRACT_PERSIST_CACHE="0")
    def test_long_episode_batches_before_eviction_and_reprefetches_missing_turns(self):
        from extractor.nextgen.feature_pyramid import pyramid_spans

        vector = np.array([1., 0.], dtype=np.float32)
        turns = [TurnEvidence(i, i * 2., i * 2. + 2., 2., vector, vector) for i in range(12)]
        candidates = AssignResult((), None, (False,) * len(turns), (-1,) * len(turns), "no_target")
        # ClusterAnalyzer.embed also handles cache hits. Count only actual scalar inference.
        scalar_embed = Mock(side_effect=AssertionError("unexpected single-window inference"))

        def batch_embed(parts, *, batch_size):
            return torch.from_numpy(vector).expand(len(parts), -1)

        def make_miner():
            analyzer = _analyzer()
            analyzer.cache = EmbeddingCache(Path("."), enabled=False, max_memory_entries=64)
            analyzer.waveform = torch.ones(round(turns[-1].end * 16000))
            analyzer.raw_waveform = None
            analyzer.encoders = [SimpleNamespace(device="cpu", _embeddings_from_waveforms=batch_embed,
                                                _embedding_from_waveform=scalar_embed) for _ in range(2)]
            analyzer.prefetch = Mock(wraps=analyzer.prefetch)
            return TemporalMiner(analyzer, turns, candidates, .06, (), None)

        def windows(turn):
            return [span for _, level in pyramid_spans(turn.start, turn.end) for span in level]

        expected = {(turn.start, turn.end) for turn in turns}
        expected.update(span for turn in turns for span in windows(turn))
        miner = make_miner()
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, VOICE_EXTRACT_PERSIST_CACHE="1"):
            miner.analyzer.cache = EmbeddingCache(Path(directory), max_memory_entries=64)
            _, rows = miner.run()
            self.assertTrue(miner.analyzer.cache.persist)
        self.assertEqual(list(rows), [str(turn.index) for turn in turns])
        batches = [call.args[0] for call in miner.analyzer.prefetch.call_args_list]
        self.assertGreater(len(batches), 1)
        self.assertTrue(all(0 < len(set(batch)) <= 48 for batch in batches))
        self.assertCountEqual([span for batch in batches for span in batch], expected)
        self.assertEqual(miner.analyzer.cache.misses, len(expected))
        scalar_embed.assert_not_called()

        direct = make_miner()
        prefetch_temporal_windows(direct)
        analyzer = direct.analyzer
        early = windows(turns[0])
        self.assertEqual(len(analyzer.cache.memory), 64)
        self.assertTrue(all(cache_key(analyzer.source_hash, a, b, analyzer.model_hash)
                            not in analyzer.cache.memory for a, b in early))
        self.assertNotIn(turns[0].index, direct._prefetched_turn_indexes)
        self.assertIn(turns[-1].index, direct._prefetched_turn_indexes)
        direct._scan(turns[0])
        self.assertEqual(analyzer.prefetch.call_count, 2)
        self.assertCountEqual(analyzer.prefetch.call_args.args[0], early)
        scalar_embed.assert_not_called()

    def test_unsorted_nested_turn_lookups_match_linear_scan_in_input_order(self):
        analyzer = _analyzer()
        vector = analyzer.profile.primary_centroid
        spans = [(2., 5.), (0., 10.), (1., 1.5), (4., 4.2), (10., 12.)]
        turns = [TurnEvidence(i, a, b, b - a, vector, vector) for i, (a, b) in enumerate(spans)]
        clusters = tuple(Cluster(i, (i,), vector, vector, 1., 1., b - a) for i, (a, b) in enumerate(spans))
        result = AssignResult(clusters, None, (False,) * len(turns), tuple(range(len(turns))), "no_target")
        miner = TemporalMiner(analyzer, turns, result, .06, (), None)
        for start, end in [(4., 4.2), (1.5, 2.), (7., 8.), (10., 11.), (11., 13.)]:
            with self.subTest(start=start, end=end):
                parent = next((t for t in turns if t.start <= start and t.end >= end), None)
                overlapping = {t.index for t in turns if t.end > start and t.start < end}
                self.assertIs(miner._parent_turn(start, end), parent)
                self.assertEqual(miner._excluded_clusters(start, end), overlapping)

    def test_raw_prefetch_batches_misses_and_exposes_pcm_only_at_first_miss(self):
        analyzer = _analyzer()
        vector = analyzer.profile.primary_centroid
        turns = [TurnEvidence(i, i / 2, (i + 1) / 2, .5, vector, vector) for i in range(3)]
        result = AssignResult((), None, (False,) * 3, (-1,) * 3, "no_target")
        analyzer.raw_cache = EmbeddingCache(Path("."), enabled=False)
        hit = cache_key(analyzer.raw_hash, 0., .5, analyzer.model_hash)
        analyzer.raw_cache.put_many([(hit, (vector, vector))])
        raw, analyzer.raw_waveform = analyzer.raw_waveform, None
        analyzer.encoders = [SimpleNamespace(device="cpu", _embeddings_from_waveforms=Mock(
            return_value=torch.tensor([[1., 0.], [1., 0.]]))) for _ in range(2)]
        observed = []
        analyzer.physiology_evidence = lambda a, b: observed.append(analyzer.raw_waveform is raw)
        with patch("extractor.audio.load_mono", return_value=raw) as decode:
            checked = analyzer._apply_raw_crosscheck(turns, result)
            decode.assert_called_once_with(analyzer.raw_stem, 16000)
        self.assertEqual(checked.membership, (True, True, True))
        self.assertEqual(observed, [False, True, True])
        for encoder in analyzer.encoders:
            encoder._embeddings_from_waveforms.assert_called_once()
            clips = encoder._embeddings_from_waveforms.call_args.args[0]
            self.assertEqual([c.storage_offset() for c in clips], [8000, 16000])

    def test_quality_reuses_physical_samples_but_keeps_exact_duration_and_cast_per_track(self):
        shared = {}
        analyzer = _analyzer(shared)
        vector = analyzer.profile.primary_centroid
        turn = TurnEvidence(0, .125, .625, .5, vector, vector)
        result = AssignResult((), None, (False,), (-1,), "no_target")
        first = TemporalMiner(analyzer, [turn], result, .06, (), None)
        analyzer.encoders, analyzer.prefetch = (object(), object()), Mock()
        second = SimpleNamespace(analyzer=_analyzer(shared), quality_cache={}, competitors=(9, 11),
                                 noise_floor=first.noise_floor)
        start, end = .125001, .624998  # Same rounded samples, different duration.
        expected = quality_fusion.measure_quality(analyzer.waveform, turn.start, turn.end,
                                                  analyzer.raw_waveform, noise_floor=first.noise_floor)
        with patch.object(quality_fusion, "measure_quality", wraps=quality_fusion.measure_quality) as measure:
            prefetch_temporal_windows(first)
            rows = first._scan(turn)
            acoustic = rows[0]["identity_evidence"]["physical_quality"]
            subtitle = window_quality(second, start, end)
            measure.assert_called_once()
        analyzer.prefetch.assert_called_once()
        self.assertEqual(analyzer.prefetch.call_args.kwargs["raw_spans"], [(turn.start, turn.end)])
        self.assertEqual(acoustic, expected)
        self.assertEqual(subtitle, dict(expected, duration=end - start, competitors=2))
        self.assertNotEqual(acoustic["duration"], subtitle["duration"])
        self.assertEqual(acoustic["snr_db"], subtitle["snr_db"])
        self.assertEqual(acoustic["high_band_loss"], subtitle["high_band_loss"])
        physical, = shared["quality_physical"].values()
        self.assertEqual(set(physical), {"snr_db", "voiced_fraction", "high_band_loss"})

    def test_tracks_borrow_one_probe_retry_failures_and_release_measurements_even_on_error(self):
        import extractor.nextgen.physiology_runtime as physiology
        from extractor.stages.s05_identity import IdentityInput

        for preserve in (False, True):
            with self.subTest(preserve=preserve):
                pipeline = SimpleNamespace(
                    options=common.PipelineOptions(use_singing_detector=False, use_overlap_detector=False),
                    _episode_shared_caches={"role_data": 1}, _cluster_report=None, _stage_audit={},
                    _speaker_change_points=(), _candidate_cut_anchors=(), _raw_blocked_spans=(),
                    _trace_spans=Mock(), _partition_tainted_spans=lambda spans, *a, **kw: (spans, []),
                    _merge_short_silence_same_speaker=lambda spans, *a, **kw: spans,
                    _split_micro_window_changes=lambda spans, *a, **kw: spans,
                )
                spans = [TimeSpan(0., .5)]
                value = IdentityInput(pipeline, torch.zeros(24000), spans, spans, None, None, [], [],
                                      Path("stem.wav"), [], [], Path("raw.wav"), "stem", "job", common._noop_progress)
                guide = SimpleNamespace(aligned=True, overlapping_speech_spans=lambda: [])
                probes, physical = [], []
                good = dict(available=True, reliability=.9, artifact_confidence=.4, formants=[450., 800.])

                def verify(track):
                    shared = track.pipeline._episode_shared_caches
                    physical.append(shared["quality_physical"])
                    physical[-1]["window"] = {"snr_db": 20.}
                    analyzer = _analyzer(shared)
                    start = 0. if not probes else .000001
                    row = analyzer.physiology_evidence(start, .5)
                    probes.append(analyzer._physiology_probe)
                    retry = analyzer.physiology_evidence(.5, 1.)
                    if len(probes) == 1:
                        row["formants"][0] = -1.
                        self.assertFalse(retry["available"])
                    else:
                        self.assertIs(probes[0], probes[1])
                        self.assertEqual(row["span"], [start, .5])
                        self.assertEqual(row["formants"], [450., 800.])
                        self.assertTrue(retry["available"])
                        report = probes[-1].diagnostics()
                        self.assertEqual((report["cache_hits"], report["computed"], report["unavailable"]), (1, 1, 0))
                    analyzer.close()
                    self.assertTrue(probes[-1].memory)
                    if preserve and len(probes) == 2:
                        raise RuntimeError("second track interrupted")
                    return dual_track.IdentityOutput([], None)

                with patch.object(physiology, "analyze_pair", side_effect=[good, OSError("temporary"), good]) as analyze, \
                        patch.object(dual_track.ContinuousIdentityStage, "run", side_effect=verify):
                    with self.assertRaisesRegex(RuntimeError, "second track interrupted") if preserve else nullcontext():
                        dual_track.run_tracks(value, guide, [], precomputed_cue_spans=spans,
                                              preserve_shared_caches=preserve)
                    self.assertEqual(analyze.call_count, 3)
                self.assertEqual(len(probes), 2)
                self.assertIs(physical[0], physical[1])
                self.assertEqual(physical[0], {})
                self.assertEqual(probes[0].decoded, {})
                self.assertEqual(probes[0].memory, {})
                self.assertEqual(pipeline._episode_shared_caches, {"role_data": 1} if preserve else None)


if __name__ == "__main__":
    unittest.main()
