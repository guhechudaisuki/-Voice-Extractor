"""CPU-only tests for the extraction pipeline and its durable checkpoints."""

import ast
from contextlib import ExitStack
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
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

from extractor import asr_backend, subtitles, whisper_vulkan
from extractor.nextgen import bootstrap_bank, embedding_cache
from extractor.stages import s07_export
from extractor.types import PipelineResult, TimeSpan, new_batch_id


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

    def mean(self, dim=None):
        return self.numpy().mean(axis=dim)

    def isfinite(self):
        return np.isfinite(self)

    def numpy(self):
        return np.asarray(self)

    def detach(self):
        return self

    cpu = float = detach


def setUpModule():
    global audio, common, media_cache, transcription, multi, s01_media, s02_separation, IdentityInput
    # Replace model entry points before importing the real stage modules. A call
    # to any unavailable encoder must fail immediately, even on a GPU host.
    def unexpected(*args, **kwargs):
        raise AssertionError("A regression check attempted model inference")

    speaker = SimpleNamespace(**{name: unexpected for name in (
        "CAMPlusProfile", "DualSpeakerVerifier", "ExclusionSpeakerProfile", "LocalSpeakerTurnSplitter",
        "SpeakerBoundary", "SpeakerMatchDecision", "SpeakerMatchProfile", "SpeakerProfile",
    )})
    modules = patch.dict(sys.modules, {
        "torch": SimpleNamespace(Tensor=Samples, maximum=np.maximum),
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


class Workspace(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory())).resolve()


class MediaTests(Workspace):
    def test_sparse_dialogue_is_not_silence(self):
        path = self.root / "sparse.wav"
        samples = np.zeros(20 * 16000 + 8000, dtype=np.float32)

        def decode(source, rate):
            pcm, actual = sf.read(str(source), dtype="float32")
            self.assertEqual(actual, rate)
            return pcm.view(Samples)

        with patch.object(audio, "load_mono", side_effect=decode):
            # The whole-file RMS of this voice burst falls below -55 dB.
            for peak, expected in ((0, True), (0.0003, True), (0.012, False)):
                with self.subTest(peak=peak):
                    samples[-8000:] = peak * np.sin(np.arange(8000) * 2 * np.pi * 220 / 16000)
                    sf.write(str(path), samples, 16000, subtype="PCM_16")
                    self.assertIs(audio.is_effectively_silent(path), expected)

    def test_alignment_uses_selected_audio_relative_to_video(self):
        self.assertEqual(media_cache.SCHEMA_VERSION, 11)
        for container, video, start, offset, expected in (
            (5, 7, 9, 2, "adelay=2000:all=1"),
            (6.5, 7, 6.5, .5, "asetpts=PTS-STARTPTS,atrim=start=0.500000,asetpts=PTS-STARTPTS"),
            (1000, 1000, 1000, 0, None), (0, 0, -0.021333, 0, None),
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
        movie = self.root / "Ep01.mp4"
        track = dict(stream_index=4, codec_name="mov_text", is_text=True, ext=".srt")
        with patch.object(audio, "probe_media_streams", return_value={"subtitles": [track]}), \
                patch.object(audio, "_run") as run, patch.object(subtitles, "read_subtitles", return_value=[1]):
            result = audio.extract_embedded_subtitle(movie, self.root, 4)
        self.assertEqual(result.suffix, ".srt")
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[cmd.index("-map") + 1], "0:4")
        self.assertEqual(cmd[cmd.index("-c:s") + 1], "srt")
        match = self.root / "eP01.JA.ASS"
        match.touch()
        (self.root / "ep010.ass").touch()
        self.assertEqual(subtitles.discover_subtitles_for_target(movie), [match])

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

    def test_cluster_report_names_media_while_analyzing_raw_track(self):
        from extractor.nextgen import cluster_runtime
        from extractor.nextgen.identity_cluster import AssignResult
        from extractor.stages import s05_identity
        from extractor.stages.identity_support import IdentitySupportMethods

        pipeline = IdentitySupportMethods()
        pipeline.options = common.PipelineOptions(cluster_cross_episode_pool=False, cluster_wavlm_channel=False,
                                                  cluster_wespeaker_arbitration=False, branch_validation=False)
        pipeline.device, pipeline._stage_audit, pipeline._pitch_guard = "cpu", None, None
        pipeline._reference_sha256 = pipeline._speaker_change_points = pipeline._raw_blocked_spans = ()
        pipeline._trace_spans = Mock()
        spans = [TimeSpan(0, 1)]
        value = IdentityInput(
            pipeline=pipeline, waveform=np.ones(16000, dtype=np.float32).view(Samples), spans=spans, vad=spans,
            verifier=Mock(), profile=SimpleNamespace(primary=SimpleNamespace(suggested_threshold=.7)),
            exclusions=[], rejected=[], stem=self.root / "target_vocals.wav", references=[], negative_references=[],
            target=self.root / "target_raw_16k.wav", source_sha256="a" * 64, job_id="ep01",
            progress=common._noop_progress, source_name="ep01.mkv",
        )
        with patch.object(s05_identity, "resource_key", return_value=()), \
                patch.object(cluster_runtime, "ClusterAnalyzer") as analyzer:
            analyzer.return_value.analyze.return_value = ([], AssignResult((), None, (), (), "no_turns"), {})
            s05_identity.ContinuousIdentityStage().run(value)
        self.assertEqual(analyzer.call_args.kwargs["raw_stem"], value.target)
        self.assertEqual(pipeline._cluster_report["meta"]["source_name"], "ep01.mkv")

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

    def checkpoint(self, mode="single", resume=None):
        return s07_export.BatchCheckpoint(
            mode, self.targets, [self.ref] if mode == "single" else [], [], self.options, common._noop_progress,
            resume_batch_dir=resume, reserved_batch_id=None, subtitles=None, audio_tracks=None,
            subtitle_tracks=None, disabled_subtitles=None, roles=None if mode == "single" else [], export_all=mode != "single",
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

    def test_single_resume_rejects_mode_and_same_size_input_changes(self):
        cp = self.checkpoint()
        self.assertEqual(read_json(cp.directory / "batch_state.json")["mode"], "single")
        with self.assertRaisesRegex(ValueError, "模式"):
            self.checkpoint("zero_ref", cp.directory)
        source = self.targets[0]
        original = source.stat()
        with source.open("r+b") as stream:
            stream.seek(-1, os.SEEK_END)
            stream.write(b"\x01")
        os.utime(source, ns=(original.st_atime_ns, original.st_mtime_ns))
        with self.assertRaisesRegex(ValueError, "指纹"):
            self.checkpoint(resume=cp.directory)

    def empty_child(self, refs, target, *, job_id, **kwargs):
        output = self.root / job_id
        output.mkdir()
        manifest = output / "manifest.json"
        write_json(manifest, {"target": target.name, "sentences": []})
        return PipelineResult(job_id, output, output.with_suffix(".zip"), [], [], manifest, output / "transcript.srt")

    def test_single_resume_reuses_committed_child_and_replaces_uncommitted_tree(self):
        cp = self.checkpoint()
        folder = cp.directory / "001_first"
        folder.mkdir()
        write_json(folder / "manifest.json", {"target": "first.wav", "sentences": []})
        write_json(cp.directory / "batch_manifest.json", {
            "batch_id": cp.directory.name, "mode": "single", "sentences": [], "targets": [{"target": "first.wav"}],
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
        self.assertFalse((stale / "stale.wav").exists())
        self.assertEqual(backup.read_bytes(), b"manual take")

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

        pipeline.run.reset_mock()
        result = pipeline.run_many([self.ref], self.targets, resume_batch_dir=directory)
        pipeline.run.assert_not_called()
        with zipfile.ZipFile(destination) as archive:
            self.assertIsNone(archive.testzip())
            self.assertNotIn("previous.txt", archive.namelist())
            self.assertEqual(archive.read("batch_manifest.json"), result.manifest_path.read_bytes())
        self.assertEqual(read_json(directory / "batch_state.json")["status"], "completed")

    def test_cached_acoustic_evidence_still_checks_uncovered_subtitle_audio(self):
        from extractor.stages import dual_track, s03_guards, s04_features

        class Pipeline(multi.MultiSpeakerMethods, s01_media.S01MediaMethods, s03_guards.S03GuardsMethods):
            device = "cpu"

        class BeforeEmbeddings(Exception):
            pass

        pipeline = Pipeline()
        pipeline.options = common.PipelineOptions(use_shot_boundaries=False, cluster_cross_episode_pool=False)
        target = self.targets[0]
        wave = np.full(64000, .1, dtype=np.float32).view(Samples)
        sf.write(str(target), np.asarray(wave), 16000)
        target.with_suffix(".srt").write_bytes(
            b"1\n00:00:00,000 --> 00:00:01,000\ncovered\n\n"
            b"2\n00:00:01,500 --> 00:00:02,500\nsong\n\n3\n00:00:03,000 --> 00:00:04,000\noverlap\n"
        )
        covered, song, overlap = TimeSpan(0, 1), TimeSpan(1.5, 2.5), TimeSpan(3, 4)
        cues = [covered, song, overlap]
        cache = dict(target_duration=4, initial_vad=[[0, 1]], raw_initial_vad=[], detector_spans=[[0, 1]],
                     pre_singing_spans=[], residual_singing=[], overlap_evidence=[])
        detectors = {common.PANNS_MODEL: Mock(), common.OVERLAP_MODEL: Mock()}
        detectors[common.PANNS_MODEL].clean_spans.return_value = ([], [song])
        detectors[common.OVERLAP_MODEL].clean_spans.return_value = ([], [overlap])
        pipeline._merge_short_silence_same_speaker = Mock(return_value=[covered])
        pipeline._split_micro_window_changes = Mock(return_value=[covered])
        pipeline._prepare_discovery_pool_spans = Mock(return_value=cues)
        pipeline._discover_remaining_speakers = Mock(side_effect=BeforeEmbeddings)
        enter = self.stack.enter_context
        enter(patch.dict(os.environ, VOICE_EXTRACT_PERSIST_CACHE="1"))
        enter(patch.object(multi, "media_cache_dependencies", return_value={}))
        enter(patch.object(common.SubtitleGuide, "load", return_value=Mock(aligned=True)))
        enter(patch.object(dual_track, "cue_units", return_value=cues))
        enter(patch.object(s04_features.FrameFeatureStage, "run", return_value=ExitStack()))
        enter(patch.multiple(
            common, media_cache_hit=Mock(return_value=self.root), load_media_cache=Mock(return_value=cache),
            load_mono=Mock(return_value=wave),
            DualSpeakerVerifier=Mock(), MODEL_POOL=Mock(), FunASRTools=Mock(),
            pooled_encoder=lambda cls, device, model: detectors[model],
        ))
        with patch.object(multi, "_carve_discovery_track2", wraps=multi._carve_discovery_track2) as carve, \
                self.assertRaises(BeforeEmbeddings):
            pipeline.run_multi_many([], [target], export_all_speakers=True)
        for detector in detectors.values():
            detector.clean_spans.assert_called_once()
            self.assertEqual(detector.clean_spans.call_args.args[1], [song, overlap])
        self.assertEqual(carve.call_args.kwargs["track2_extra_singing"], [song])
        self.assertEqual(carve.call_args.kwargs["track2_extra_overlap"], [overlap])
        self.assertEqual(pipeline._discover_remaining_speakers.call_args.args[0], [covered])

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
        row = dict(speaker_kind="discovered", speaker_label="speaker_01", target_index=1,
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

    @unittest.skipUnless((CLOUD / "run.py").is_file(), "Cloud checkout unavailable")
    def test_cloud_resume_replays_journal_and_accepts_only_one_uncommitted_episode(self):
        cp = self.checkpoint("zero_ref")
        root = cp.directory
        staging = root / "_reorg_staging"
        snapshot = staging / "_snapshot"
        cp.save("running", [1])
        self.stage_speaker_replacement(cp)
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
                patch.object(sys, "argv", ["run.py", "--resume", str(root)]):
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
            self.assertFalse(staging.exists())
            self.assertTrue((root / "speaker_01" / "new.wav").is_file())
            self.assertEqual(read_json(root / "batch_state.json")["completed_indexes"], [1])
            remote = sys.modules["extractor.asr_backend"]
            self.assertEqual(Path(remote.__file__).resolve(), CLOUD / "extractor" / "asr_backend.py")
            self.assertIs(remote._timed_words([dict(word="yes", start=0, end=1)])[0]["timing_estimated"], False)
            cp.save("running", [])
            with self.assertRaisesRegex(ValueError, "顺序或数量"):
                cloud.resume(args)
