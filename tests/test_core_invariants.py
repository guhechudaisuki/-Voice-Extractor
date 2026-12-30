"""CPU-only tests for the extraction pipeline and its durable checkpoints."""
from __future__ import annotations

import argparse
import ast
from contextlib import ExitStack, nullcontext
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
    # Replace model entry points before importing the real stage modules. A call
    # to any unavailable encoder must fail immediately, even on a GPU host.
    def unexpected(*args, **kwargs):
        raise AssertionError("A regression check attempted model inference")

    speaker = SimpleNamespace(**{name: unexpected for name in (
        "CAMPlusProfile", "DualSpeakerVerifier", "ExclusionSpeakerProfile", "LocalSpeakerTurnSplitter",
        "SpeakerBoundary", "SpeakerMatchDecision", "SpeakerMatchProfile", "SpeakerProfile", "optional_speaker_call",
        "wavlm_features",
    )})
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
                                                  cluster_wespeaker_arbitration=False, branch_validation=False, **options)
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
                patch.object(cluster_runtime, "ClusterAnalyzer", return_value=analyzer), \
                patch.object(dual_track, "_finalize_direct_selection", return_value=([], [])):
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

    def test_named_overlaps_trim_and_recertify_the_longest_side_unless_mostly_covered(self):
        def candidate(start, end, score):
            return CandidateSentence(start, end, "", speaker_score=score, accepted=True)

        for a, b, kept, removed in (
            (candidate(10, 17.5, .74), candidate(17, 17.9, .82), (10, 17), (17, 17.5)),
            (candidate(10, 18, .70), candidate(11, 12, .85), (12, 18), (10, 12)),
            (candidate(10, 11, .70), candidate(10, 10.6, .85), None, (10, 11)),
        ):
            with self.subTest(winner=(b.start, b.end)):
                outputs = {"A": ([a], []), "B": ([b], [])}
                verified = []

                def recertify(name, part):
                    verified.append((name, part.start, part.end))
                    return True

                lost = multi._resolve_named_overlaps(outputs, minimum=.85, recertify=recertify)
                self.assertEqual(lost["A"], [removed])
                self.assertEqual(outputs["B"], ([b], []))
                if kept is None:
                    self.assertEqual(outputs["A"], ([], [a]))
                    self.assertIn("归属更高分目标角色", a.reject_reason)
                    self.assertEqual(verified, [])
                else:
                    self.assertEqual(outputs["A"], ([a], []))
                    self.assertEqual((a.start, a.end), kept)
                    self.assertEqual(verified, [("A", *kept)])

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

    def test_overlong_track_union_certifies_only_the_shorter_tracks_remainder(self):
        from extractor.stages.dual_track import merge_tracks

        longer = CandidateSentence(9.95, 21, "", accepted=True)
        for approve in (True, False):
            def certify(part):
                part.accepted = approve
                return part if approve else None

            verify = Mock(side_effect=certify)
            rejected = []
            with self.subTest(approve=approve):
                kept, _ = merge_tracks(
                    [CandidateSentence(0, 10, "", accepted=True)], [longer], maximum_gap=.5, maximum_seconds=20,
                    blocked=(), rows=(), changes=(), verify_union=verify, gap_verified=None, rejected=rejected)
                verify.assert_called_once()
                part, = verify.call_args.args
                self.assertEqual((part.start, part.end), (0, 9.95))
                expected = [(0, 9.95), (9.95, 21)] if approve else [(9.95, 21)]
                self.assertEqual([(c.start, c.end) for c in kept], expected)
                self.assertEqual(rejected, [] if approve else [part])

    def test_direct_union_partitions_the_entire_selection_at_speaker_changes(self):
        from extractor.stages.export_timeline import union_selected

        for end, inner_end, change in ((5, 3.5, 2), (4, 3.05, 3)):
            with self.subTest(change=change):
                selected, _ = union_selected([CandidateSentence(0, end, "", accepted=True)],
                                             [CandidateSentence(2, inner_end, "", accepted=True)],
                                             change_points=[change])
                self.assertEqual([(c.start, c.end) for c in selected], [(0, change), (change, end)])

    def test_subtitle_track_physical_veto_trims_acoustic_track_even_without_cluster_enforcement(self):
        from extractor.stages import dual_track, s03_guards

        guide = SimpleNamespace(aligned=True, overlapping_speech_spans=lambda: [])
        for mode in ("off", "audit"):
            pipeline = s03_guards.S03GuardsMethods()
            pipeline.options = common.PipelineOptions(cluster_identity_mode=mode, branch_validation=True)
            pipeline._stage_audit, pipeline._cluster_report = {}, None
            pipeline._speaker_change_points = pipeline._candidate_cut_anchors = pipeline._raw_blocked_spans = ()
            pipeline._trace_spans = Mock()
            pipeline._merge_short_silence_same_speaker = pipeline._split_micro_window_changes = Mock(return_value=[])
            first = dual_track.IdentityOutput([CandidateSentence(0, 4, "", accepted=True)], None)
            value = IdentityInput(pipeline, np.zeros(64000).view(Samples), [], [], None, None, [], [],
                                  Path("stem.wav"), [], [], Path("raw.wav"), "a" * 64, "job", common._noop_progress)
            with self.subTest(mode=mode), patch.object(dual_track.ContinuousIdentityStage, "run", return_value=first), \
                    patch.object(dual_track, "certify_exact", side_effect=lambda p, parts, *a, **kw: parts):
                output = dual_track.run_tracks(value, guide, [], precomputed_cue_spans=[],
                                               track2_extra_overlap=[TimeSpan(1, 2)])
                self.assertEqual([(c.start, c.end) for c in output.accepted], [(0, 1), (2, 4)])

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

    def empty_child(self, refs, target, *, job_id, **kwargs):
        output = self.root / job_id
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
        guide = Mock(aligned=True)
        enter(patch.object(common.SubtitleGuide, "load", return_value=guide))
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
