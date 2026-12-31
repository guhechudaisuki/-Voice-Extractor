"""Exercise desktop transactions using PCM files, with no UI, GPU or network."""

import base64
from contextlib import ExitStack
import errno
import hashlib
from http.client import HTTPConnection
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import stat
import struct
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch
from urllib.parse import urlencode
import wave
import zipfile

from extractor import acoustic_qc
from launcher import app_updater as updater
from launcher import audio_export
from launcher import corpus_worker, dataset_merger, desktop_bootstrap, golden_prompts, portable_resources
from launcher import review_export, review_store, runtime_profile, studio_backend as studio
from launcher.audio_export import _effective_audio_source, _partial_keeps_orig
from launcher.studio_server import StudioRequestHandler, StudioServer
from launcher.training_material import aligned_words


ROOT = Path(__file__).resolve().parents[1]


def pcm(path, seconds=3, level=1800):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        out.writeframes(level.to_bytes(2, "little", signed=True) * round(seconds * 16000))
    return path


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    path.write_bytes(json.dumps(value, ensure_ascii=False).encode("utf-8"))


def snapshot(directory):
    return {p.relative_to(directory).as_posix(): p.read_bytes() for p in directory.rglob("*") if p.is_file()}


def synchronous(name, event, work, **metadata):
    return work(lambda *args: None)


def review(index, label="correct", **fields):
    return dict(ordinal=index, filename=f"{index}.wav", label=label, **fields)


class Workspace(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.enter = stack.enter_context
        self.root = Path(self.enter(tempfile.TemporaryDirectory())).resolve()
        self.enter(patch.dict(os.environ, VOICE_EXTRACT_DATA_ROOT=str(self.root)))


class StudioTests(Workspace):
    def setUp(self):
        super().setUp()
        self.enter(patch.object(studio, "sync_reviews"))
        self.backend = studio.StudioBackend(self.root)
        self.enter(patch.object(self.backend, "_stt_available", return_value=False))
        self.batch = self.backend.output_root / "batch"
        self.manifest = self.batch / "batch_manifest.json"
        self.rows = []
        for i, speaker in enumerate(("Alice", "Bob"), 1):
            relative = f"{speaker}/001_ep/audio/{i}.wav"
            pcm(self.batch / relative, level=1600 * i)
            self.rows.append(dict(audio_file=relative, speaker_label=speaker, accepted=True, target_index=1,
                                  start=4 * i, end=4 * i + 3, text=f"台词{i}", language="zh",
                                  diagnostics={"acoustic_qc": {"quality_grade": "Review"}}))
        self.save_manifest()

    def save_manifest(self):
        write_json(self.manifest, {"batch_id": self.batch.name, "sentences": self.rows})

    def stt_events(self):
        events = self.backend.events.subscribe()
        self.addCleanup(self.backend.events.unsubscribe, events)
        return events

    def drain_stt(self):
        self.backend._stt_queue.put(None)
        self.backend._consume_stt()

    def test_frozen_audio_helpers_clamp_to_available_pcm(self):
        row = self.rows[0]
        original = self.batch / row["audio_file"]
        adjusted = self.root / "adjusted.wav"
        item = {"boundary_adjust": {"left_delta": -.25, "right_delta": -.5}}
        self.assertEqual(_effective_audio_source(self.batch, row, item, original, adjusted, fast_clip=True),
                         (adjusted, 2.5, 0, -.5))
        self.assertEqual(_partial_keeps_orig(-.2, 2.5, [(0, .5), (1, 1.25)]), [(.5, 1), (1.25, 2.5)])
        with patch("launcher.audio_export.native_clip", side_effect=OSError("PCM locked")), \
                self.assertRaisesRegex(ValueError, "PCM locked"):
            _effective_audio_source(self.batch, row, item, original, adjusted, fast_clip=True)
        item["boundary_adjust"] = {"left_delta": 2.81, "right_delta": 0}
        with self.assertRaisesRegex(ValueError, r"不足 0\.20 秒"):
            _effective_audio_source(self.batch, row, item, original, adjusted, fast_clip=True)

    def test_video_seek_preserves_offsets_over_a_minute(self):
        source = self.root / "episode.ts"
        source.touch()
        probe = {"format": {"start_time": "5.25"}, "streams": [{"codec_type": "video", "start_time": "72.75"}]}
        with patch.object(audio_export.subprocess, "run", return_value=SimpleNamespace(stdout=json.dumps(probe))):
            self.assertEqual(audio_export.video_start_offset(source), 67.5)

    def test_surround_extensible_import_and_playback_decode_to_standard_pcm(self):
        import numpy as np
        import soundfile as sf

        folder = self.root / "surround"
        folder.mkdir()
        source = folder / "scene.wav"
        # Extensible float also exercises the fallback on Python versions that read extensible integer PCM.
        sf.write(str(source), np.full((96000, 6), .1, dtype=np.float32), 96000, format="WAVEX", subtype="FLOAT")
        playback = self.root / "preview.wav"

        def transcode(cmd, **kwargs):
            self.assertEqual(Path(cmd[cmd.index("-i") + 1]), source)
            self.assertEqual(cmd[cmd.index("-c:a") + 1], "pcm_s16le")
            channels, rate = (int(cmd[cmd.index(flag) + 1]) for flag in ("-ac", "-ar"))
            self.assertEqual((channels, rate), (2, 48000))
            seconds = float(cmd[cmd.index("-t") + 1]) if "-t" in cmd else 1
            with wave.open(cmd[-1], "wb") as wav:
                wav.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
                wav.writeframes(b"\x10\x01" * channels * round(rate * seconds))
            return SimpleNamespace(returncode=0)

        tools = self.root / "ffmpeg.exe", self.root / "ffprobe.exe"
        with patch.object(self.backend, "_audio_tools", return_value=tools), \
                patch.object(audio_export, "_resolve_ffmpeg", return_value=tools[0]), \
                patch.object(audio_export, "probe_media_streams", return_value={"audio": [{"channels": 6, "sample_rate": 96000}]}), \
                patch.object(audio_export.subprocess, "run", side_effect=transcode):
            imported = self.backend.import_audio_folder(str(folder))
            self.assertEqual(audio_export.prepare_playback_wav(source, playback, start=.25, end=.75), .5)
        for path, frames in ((self.backend.output_root / imported["name"] / source.name, 48000), (playback, 24000)):
            with wave.open(str(path), "rb") as wav:
                self.assertEqual(wav.getparams()[:4], (2, 2, 48000, frames))

    def test_output_folder_must_be_disjoint_from_every_source(self):
        data = read_json(self.manifest)
        for destination in (self.batch, self.batch / "subfolder", self.batch.parent):
            with self.subTest(path=destination):
                with self.assertRaisesRegex(ValueError, "互相包含"):
                    review_export.export_review_zip(self.batch, data, {}, destination, output_mode="folder")
                with self.assertRaisesRegex(ValueError, "互相包含"):
                    dataset_merger.merge_datasets([(self.root / "other", {}, {}), (self.batch, data, {})],
                                                  destination, output_mode="folder")

        existing = self.root / "published"
        existing.mkdir()
        keep = existing / "keep.txt"
        keep.write_bytes(b"mine")
        with self.assertRaisesRegex(ValueError, "非空"):
            review_export.export_review_zip(self.batch, data, {}, existing, output_mode="folder")
        with self.assertRaisesRegex(ValueError, "非空"):
            dataset_merger.merge_datasets([(self.batch, data, {})], existing, output_mode="folder")
        self.assertEqual(snapshot(existing), {"keep.txt": b"mine"})
        keep.unlink()
        replace = os.replace
        published = []

        def publish(src, dst):
            if Path(dst) == destination:
                self.assertEqual(Path(src).parent.parent, destination.parent)
                self.assertFalse(destination.exists())
                published.append(snapshot(Path(src)))
            return replace(src, dst)

        with patch.object(os, "replace", publish), patch.dict(sys.modules, {"launcher.corpus_curation": None}):
            for destination in (existing, self.root / "new"):
                count = review_export.export_review_zip(self.batch, data, {"1": review(1)}, destination,
                                                        output_mode="folder", fade_ms=0)
                self.assertEqual(count, 1)
                self.assertIn("dataset_report.json", published[-1])
                self.assertEqual(snapshot(destination), published[-1])
        self.assertEqual(len(published), 2)

    def test_loose_wav_reordering_blocks_export_and_merge(self):
        loose = self.batch.with_name("loose")
        pcm(loose / "2.wav")
        self.backend.save_review("loose", {"reviews": {"1": dict(review(2), ordinal=1)}})
        self.assertEqual(studio.read_review(loose)["reviews"]["1"]["audio_rel"], "2.wav")
        pcm(loose / "1.wav")
        options = {"destination": str(self.root / "out.zip"), "batches": ["loose"]}
        runner = Mock()
        with patch.object(self.backend, "_export_runner", return_value=runner), \
                patch.object(self.backend, "_export_edges", return_value={}):
            with self.assertRaisesRegex(ValueError, "标注与音频不对应"):
                self.backend.export("loose", options)
            with self.assertRaisesRegex(ValueError, "标注与音频不对应"):
                self.backend.merge_corpus(options)
        runner.assert_not_called()

    def test_loose_import_remaps_reviews_and_seed_bindings_or_rolls_back(self):
        src = self.root / "archive" / "loose"
        pcm(src / "0-extra" / "1.wav", level=700)  # Same basename, before both top-level WAVs.
        pcm(src / "1.wav")
        pcm(src / "2.wav")
        legacy = dict(reviews={"1": review(1, revised_text="校对稿")},
                      seed_overrides={"1": False, "2": True}, seed_audio_rel={"1": "1.wav", "2": "2.wav"})
        write_json(src / "review_v2.json", legacy)
        result = self.backend.import_audio_folder(str(src))
        dest = self.backend.output_root / result["name"]
        saved = studio.read_review(dest, manifest=read_json(dest / "batch_manifest.json"))
        self.assertEqual(saved["reviews"], {"2": dict(legacy["reviews"]["1"], ordinal=2, audio_rel="1.wav")})
        self.assertEqual(saved["seed_overrides"], {"2": False, "3": True})
        self.assertEqual(saved["seed_audio_rel"], {"2": "1.wav", "3": "2.wav"})
        self.assertEqual(Path(saved["batch_dir"]), dest)

        before = set(self.backend.output_root.iterdir())
        (src / "2.wav").rename(src / "renamed.wav")
        with self.assertRaisesRegex(ValueError, "标注与音频不对应"):
            self.backend.import_audio_folder(str(src))
        self.assertEqual(set(self.backend.output_root.iterdir()), before)
        self.assertEqual(read_json(src / "review_v2.json"), legacy)

    def test_review_and_seed_saves_return_recomputed_auto_seeds(self):
        self._use_same_speaker()
        for i in range(3, 6):
            relative = f"Alice/001_ep/audio/{i}.wav"
            pcm(self.batch / relative, level=1600 * i)
            self.rows.append(dict(self.rows[0], audio_file=relative, start=4 * i, end=4 * i + 3))
        speaker = dict(speaker_label="Alice", top_seeds=[{"audio_file": r["audio_file"]} for r in self.rows[:4]])
        write_json(self.manifest, dict(batch_id="batch", sentences=self.rows, speakers=[speaker]))
        initial = self.backend.save_seeds("batch", {"seed_overrides": {"5": False}})
        self.assertEqual(initial["auto_seed_ordinals"], [1, 2, 3, 4])

        saved = self.backend.save_review("batch", {"reviews": {"1": review(1, "wrong")}})
        self.assertEqual(saved["auto_seed_ordinals"], [2, 3, 4, 5])
        reset = self.backend.save_seeds("batch", {"seed_overrides": {"5": None}})
        self.assertEqual(reset["seed_overrides"], {})
        self.assertEqual(reset["auto_seed_ordinals"], [2, 3, 4, 5])

    def test_removing_last_review_restores_recommended_seeds_in_save_response(self):
        rejected = self.backend.save_review("batch", {"reviews": {"1": review(1, "wrong")}})
        self.assertEqual(rejected["auto_seed_ordinals"], [2])
        cleared = self.backend.save_review("batch", {"reviews": {}, "base_revision": rejected["review_revision"]})
        self.assertEqual(cleared["auto_seed_ordinals"], [1, 2])
        detail = self.backend.batch_detail("batch")
        self.assertEqual(detail["reviews"], {})
        self.assertEqual([s["ordinal"] for s in detail["segments"] if s["seed_auto"]], cleared["auto_seed_ordinals"])

    def test_seed_publication_replaces_owned_files_and_rolls_back_after_manifest(self):
        role = self.root / "seeds" / "Voice"
        manual = pcm(role / "Voice_01.wav", level=321)
        published = pcm(role / "Voice_02.wav", level=543)
        old = pcm(role / "Voice_03.wav", level=432)
        managed = role / ".managed_seeds.json"
        write_json(managed, {"files": [published.name, old.name]})
        initial = snapshot(role)
        request = {"speaker_name": "Voice", "ordinals": [1]}

        def fail_annotation(*args, **kwargs):
            self.assertEqual(read_json(managed)["files"], [published.name])
            self.assertFalse(old.exists())
            raise PermissionError("locked annotation")

        with patch.object(studio, "write_review", side_effect=fail_annotation):
            with self.assertRaisesRegex(PermissionError, "locked annotation"):
                self.backend.export_seeds("batch", request)
        self.assertEqual(snapshot(role), initial)
        self.assertEqual(studio.read_review(self.batch), {})
        result = self.backend.export_seeds("batch", request)
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["paths"], [str(published)])
        self.assertEqual(read_json(managed), {"files": [published.name]})
        self.assertNotEqual(published.read_bytes(), initial[published.name])
        self.assertEqual(manual.read_bytes(), initial[manual.name])
        self.assertFalse(old.exists())

        # Reusing the previous export snapshot must not turn an automatic pick into a manual override.
        self.backend.save_seeds("batch", {"seed_overrides": {"2": False}})
        for label in sorted(studio.LABELS - {"correct", "partial"}):
            with self.subTest(label=label):
                self.backend.save_review("batch", {"reviews": {"1": review(1, label), "2": review(2, label)}})
                detail = self.backend.batch_detail("batch")
                self.assertEqual(detail["seed_overrides"], {"2": False})
                self.assertFalse(any(s["seed_auto"] or s["is_seed"] for s in detail["segments"]))
                with self.assertRaisesRegex(ValueError, "未手动选为种子"):
                    self.backend.export_seeds("batch", request)
        self.backend.save_seeds("batch", {"seed_overrides": {"1": True}})
        result = self.backend.export_seeds("batch", request)
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["seed_revision"], studio.read_review(self.batch)["seed_revision"])
        self.assertNotIn("review_revision", result)
        self.assertEqual(result["seed_overrides"], {"1": True, "2": False})

    def test_unfinished_batches_allow_review_but_block_structural_edits(self):
        checkpoint = self.batch / "batch_state.json"
        write_json(checkpoint, dict(status="running", mode="zero_ref", target_count=2, targets=["a.wav", "b.wav"]))
        self.assertIs(self.backend.batch_detail("batch")["regroup_pending"], True)
        summary, = self.backend.batches()
        if self.backend._batch_changes is not None:
            self.addCleanup(self.backend._batch_changes.close)
        self.assertIs(summary["regroup_pending"], True)
        with self.assertRaisesRegex(ValueError, "人物重整"):
            self.backend.merge_corpus({"batches": ["batch"], "destination": str(self.root / "out.zip")})
        with self.assertRaisesRegex(ValueError, "人物重整"):
            self.backend.save_review("batch", {"reviews": {"1": review(1, revised_text="草稿")}})
        with self.assertRaisesRegex(ValueError, "人物重整"):
            self.backend.save_seeds("batch", {"seed_overrides": {"1": True}, "audio_file": self.rows[0]["audio_file"]})
        self.assertEqual(studio.read_review(self.batch), {})

        edits = (
            (self.backend.split_segment, {"ordinal": 1, "split_time": 1}),
            (self.backend.merge_segments, {"ordinals": [1, 2], "mode": "concat"}),
            (self.backend.excise_segment_intervals, {"ordinal": 1, "intervals": [[.5, 1]]}),
            (self.backend.change_speaker, "rename", {"old_label": "Alice", "new_label": "Carol"}),
            (self.backend.undo_batch_edit,),
        )
        for status, mode, count in (("running", "zero_ref", 1), ("finalizing", "single", 2)):
            write_json(checkpoint, dict(status=status, mode=mode, target_count=count))
            for edit, *args in edits:
                with self.subTest(status=status, edit=edit.__name__), self.assertRaisesRegex(ValueError, "尚未完成"):
                    edit("batch", *args)
            text = f"{status} 期间的人工稿"
            self.backend.save_review("batch", {"reviews": {"1": review(1, revised_text=text)}})
            detail = self.backend.batch_detail("batch")
            self.assertIs(detail["batch_completed"], False)
            self.assertIs(detail["regroup_pending"], False)
            self.assertEqual(detail["reviews"]["1"]["revised_text"], text)
            self.assertEqual([seg["relative"] for seg in detail["segments"]], [r["audio_file"] for r in self.rows])

    def test_pending_stt_prevents_resume_and_unfinished_checkpoint_cannot_be_imported(self):
        target = pcm(self.root / "episode.wav")
        write_json(self.batch / "batch_state.json", dict(status="running", mode="single", targets=[str(target)]))
        external = self.root / "archive" / "unfinished"
        shutil.copytree(self.batch, external)
        with self.assertRaisesRegex(ValueError, "未完成.*跨目录导入"):
            self.backend.import_audio_folder(str(external))
        self.assertFalse((self.backend.output_root / external.name).exists())

        # Both a raw transcription and a boundary re-transcription own their respective batches.
        edited = self.batch.with_name("edited")
        shutil.copytree(self.batch, edited)
        item = review(1, boundary_adjust={"left_delta": .25, "right_delta": 0})
        studio.write_review(edited, {"reviews": {"1": item}})
        self.rows[0]["text"] = ""
        self.save_manifest()
        with patch.object(self.backend, "_stt_available", return_value=True), \
                patch.object(self.backend, "_ensure_stt_consumer"), \
                patch.object(self.backend, "_check_runtime_and_components") as runtime:
            for batch in (self.batch, edited):
                with self.subTest(batch=batch.name):
                    queued = self.backend.transcribe_batch_segments(
                        batch.name, {"auto": True, "scope": "all_missing", "ordinals": [1]})
                    self.assertEqual(queued["ordinals"], [1])
                    with self.assertRaisesRegex(studio.BusyError, "语音识别"):
                        self.backend.start_job({"resume_batch_dir": batch.name})
            runtime.assert_not_called()
            self.assertIsNone(self.backend.jobs_state()["activity"])

    def test_legacy_branch_validation_is_ignored_when_loading_settings(self):
        write_json(studio.settings_path(), {"branch_validation": True, "export_all_sentences": True})
        stored = studio.load_settings()
        self.assertTrue(stored["export_all_sentences"])
        self.assertNotIn("branch_validation", stored)
        self.assertNotIn("branch_validation", studio.DEFAULT_SETTINGS)
        self.assertNotIn("branch_validation", self.backend.get_settings())

    def test_saved_api_keys_are_reused_only_for_equivalent_endpoints(self):
        saved = dict(llm_base_url="https://chat.invalid/v1", llm_model="chat", llm_api_key="old-chat-key",
                     asr_api_base_url="https://speech.invalid/v1", asr_api_model="speech", asr_api_key="old-asr-key")
        self.backend.set_settings(saved)
        for prefix, url_field, suffix, connect, transport in (
            ("llm", "llm_base_url", "/chat/completions", self.backend.test_llm, "test_llm_connection"),
            ("asr", "asr_api_base_url", "/audio/transcriptions", self.backend.test_asr_api, "test_asr_api_connection"),
        ):
            key_field = prefix + "_api_key"
            other = "https://other.invalid/v1"
            with self.subTest(service=prefix), patch.object(studio, transport) as send:
                with self.assertRaisesRegex(ValueError, "重新填写.*API Key"):
                    self.backend.set_settings({url_field: other, key_field: " "})
                stored = studio.load_settings()
                self.assertEqual((stored[url_field], stored[key_field]), (saved[url_field], saved[key_field]))
                with self.assertRaisesRegex(ValueError, "重新填写.*API Key"):
                    connect({"base_url": other, "api_key": ""})
                send.assert_not_called()

                equivalent = saved[url_field] + suffix
                connect({"base_url": equivalent})
                send.assert_called_once_with(base_url=equivalent, api_key=saved[key_field],
                                             model=saved["llm_model" if prefix == "llm" else "asr_api_model"])
                self.backend.set_settings({url_field: equivalent, key_field: ""})
                stored = studio.load_settings()
                self.assertEqual((stored[url_field], stored[key_field]), (equivalent, saved[key_field]))

        local = dict(base_url="http://127.0.0.1:8000/v1", api_key="0", model="local")
        self.assertEqual(self.backend._llm_settings(local), local)

    def test_theme_preset_filename_collisions_do_not_share_backgrounds(self):
        defaults = self.backend.get_settings()
        root = studio.themes_dir()

        def save(name, blue):
            # One 24-bit BMP pixel with a padded scanline, different for each save.
            header = struct.pack("<2sIHHIIiiHHIIiiII", b"BM", 58, 0, 0, 54, 40, 1, 1, 1, 24, 0, 4, 0, 0, 0, 0)
            image = header + bytes((blue, 0, 0, 0))
            uri = "data:image/bmp;base64," + base64.b64encode(image).decode("ascii")
            preset = self.backend.save_theme_preset(dict(defaults, name=name, bg_enabled=True, bg_image_data=uri))
            return preset, image

        first, first_image = save("蓝/夜", 50)
        second, second_image = save("蓝_夜", 100)
        self.assertNotEqual(first["file"], second["file"])
        self.assertNotEqual(first["bg_image"], second["bg_image"])
        for preset, image in ((first, first_image), (second, second_image)):
            stored = read_json(root / preset["file"])
            self.assertEqual(stored["name"], preset["name"])
            self.assertEqual((root / stored["bg_image"]).read_bytes(), image)

        updated, new_image = save("蓝_夜", 200)
        self.assertEqual(updated["file"], second["file"])
        self.assertEqual((root / updated["bg_image"]).read_bytes(), new_image)
        self.backend.delete_theme_preset(updated["file"])
        self.assertFalse((root / updated["bg_image"]).exists())
        self.assertEqual(self.backend.list_theme_presets(), [first])
        self.assertEqual((root / first["bg_image"]).read_bytes(), first_image)

    def test_local_asr_placeholder_keys_do_not_reject_jobs_but_credential_fields_do(self):
        class BeforeWorker(Exception):
            pass

        target = pcm(self.root / "test" / "audio0.wav")
        self.backend.context = SimpleNamespace(layout=SimpleNamespace(logs=self.root / "logs"),
                                               backend_environment=lambda output: {})
        self.enter(patch.object(self.backend, "_check_runtime_and_components", return_value=None))
        # Stop immediately after start_job validates the worker request and builds its environment.
        launch = self.enter(patch.object(studio, "BatchFeedback", side_effect=BeforeWorker))
        for key, use_stt in (("0", False), ("test", True)):
            with self.subTest(key=key, use_stt=use_stt):
                settings = self.backend.set_settings({
                    "asr_engine": "openai_api", "asr_model": "custom", "asr_model_path": str(target.parent),
                    "asr_api_base_url": "http://127.0.0.1:8000/v1", "asr_api_model": "whisper", "asr_api_key": key,
                })
                self.assertTrue(settings["asr_api_key_set"])
                self.assertEqual(studio.load_settings()["asr_api_key"], key)
                data = {"targets": [str(target)], "options": {"use_stt": use_stt, "export_sample_rate": 16000}}
                with self.assertRaises(BeforeWorker):
                    self.backend.start_job(data)
                request = launch.call_args.args[2]
                self.assertEqual(request["targets"], [str(target)])
                self.assertEqual(request["options"]["export_sample_rate"], 16000)
                self.assertEqual("asr_api_config" in request, use_stt)
                self.assertNotIn("api_key", request.get("asr_api_config", {}))

        # The input whitelist drops unknown fields. Inject the leak at the worker-request boundary.
        leaked = dict(request, options=dict(request["options"], api_key="test"))
        with patch.object(self.backend, "_job_request", return_value=leaked), \
                self.assertRaisesRegex(ValueError, "任务参数不能包含 API Key"):
            self.backend.start_job(data)
        self.assertEqual(launch.call_count, 2)

    def test_finalizing_resume_only_requires_python(self):
        target = self.root / "ep01.mkv"
        write_json(self.batch / "batch_state.json", {
            "status": "finalizing", "targets": [str(target)], "target_count": 1, "completed_indexes": [1],
            "options": {"use_diarization": True, "use_stt": True, "asr_engine": "openai_api", "asr_model": "custom"},
        })
        write_json(self.manifest, {"targets": [{"target": target.name}], "sentences": self.rows})
        # Stop at the real runtime gate, before any worker can be launched.
        with patch.object(studio, "discover_any_python", return_value=None) as python, \
                patch.object(studio, "scan_assets") as scan, patch.object(self.backend, "_asr_api_settings") as keys:
            result = self.backend.start_job({"resume_batch_dir": "batch"})
        python.assert_called_once()
        scan.assert_not_called()
        keys.assert_not_called()
        self.assertTrue(result["missing_runtime"])
        self.assertEqual(result["component_keys"], [])

    def test_rename_rejects_stale_seed_and_undo_keeps_stt_from_moved_directory(self):
        original = self.rows[0]["audio_file"]
        self.rows[0]["stt_pending"] = True
        write_json(self.manifest, {"sentences": self.rows, "speakers": [{"speaker_label": "Alice", "rel_dir": "Alice"}]})
        with patch.object(self.backend, "_stt_available", return_value=True), \
                patch.object(self.backend, "_ensure_stt_consumer"):
            renamed = self.backend.change_speaker("batch", "rename", {"old_label": "Alice", "new_label": "Carol"})
        moved = renamed["segments"][0]["relative"]
        self.assertEqual(moved, "Carol/001_ep/audio/1.wav")
        with self.assertRaisesRegex(ValueError, "片段列表已变化"):
            self.backend.save_seeds("batch", {"seed_overrides": {"1": True}, "audio_file": original})
        self.assertFalse(studio.read_review(self.batch).get("seed_overrides"))
        self.backend.save_seeds("batch", {"seed_overrides": {"1": True}, "audio_file": moved})
        with patch.object(self.backend, "_stt_selection", return_value=({"stt_language": "zh"}, None, None)), \
                patch.object(self.backend, "_request_stt", return_value={"text": "改名后识别"}) as transcribe:
            self.drain_stt()
        self.assertEqual(transcribe.call_args.args[0], self.batch / moved)
        detail = self.backend.undo_batch_edit("batch")["detail"]
        seg = detail["segments"][0]
        self.assertEqual((seg["speaker_label"], seg["relative"], seg["text"]), ("Alice", original, "改名后识别"))
        self.assertFalse(seg["stt_pending"])
        self.assertEqual(detail["seed_overrides"], {"1": True})

    def test_reassign_undo_restores_ownership_without_discarding_later_review(self):
        speakers = [dict(speaker_label=name, rel_dir=name) for name in ("Alice", "Bob")]
        write_json(self.manifest, {"sentences": self.rows, "speakers": speakers})
        self.backend.save_review("batch", {"reviews": {"1": review(1, "wrong")}})
        changed = self.backend.reassign_segments("batch", {"ordinal": 1, "target_speaker": "Bob"})["detail"]
        moved = changed["segments"][0]["relative"]
        self.assertEqual((moved, changed["reviews"]["1"]["label"]), ("Bob/001_ep/audio/1.wav", "correct"))
        edited = dict(changed["reviews"]["1"], revised_text="改归后修订", notes="保留备注")
        self.backend.save_review("batch", {"reviews": {"1": edited}, "manual_text_ordinals": [1]})
        self.backend.save_seeds("batch", {"seed_overrides": {"1": True}, "audio_file": moved})
        restored = self.backend.undo_batch_edit("batch")["detail"]
        segment = restored["segments"][0]
        self.assertEqual((segment["speaker_label"], segment["relative"]), ("Alice", self.rows[0]["audio_file"]))
        self.assertEqual(restored["reviews"]["1"], dict(edited, label="wrong", audio_rel=self.rows[0]["audio_file"]))
        self.assertEqual(restored["seed_overrides"], {"1": True})

    def test_speaker_merge_rolls_back_files_and_manifest_if_review_write_fails(self):
        speakers = [dict(speaker_label=name, rel_dir=name) for name in ("Alice", "Bob")]
        write_json(self.manifest, {"sentences": self.rows, "speakers": speakers})
        original = self.batch / self.rows[0]["audio_file"]
        moved = self.batch / "Bob/001_ep/audio/1.wav"
        before = snapshot(self.batch)

        def fail_save(*args, **kwargs):
            self.assertFalse(original.exists())
            self.assertEqual(moved.read_bytes(), before[self.rows[0]["audio_file"]])
            self.assertEqual(read_json(self.manifest)["sentences"][0]["speaker_label"], "Bob")
            raise PermissionError("review locked")

        with patch.object(studio, "write_review", side_effect=fail_save), \
                self.assertRaisesRegex(PermissionError, "review locked"):
            self.backend.change_speaker("batch", "merge", {"source_label": "Alice", "target_label": "Bob"})
        self.assertEqual(snapshot(self.batch), before)
        self.assertEqual(self.backend.batch_detail("batch")["undo_depth"], 0)

        self.rows[1]["audio_file"] = self.rows[0]["audio_file"]
        write_json(self.manifest, {"sentences": self.rows, "speakers": speakers})
        self.backend.change_speaker("batch", "merge", {"source_label": "Alice", "target_label": "Bob"})
        first, second = read_json(self.manifest)["sentences"]
        self.assertEqual((self.batch / first["audio_file"], self.batch / second["audio_file"]), (moved, original))
        self.assertEqual(moved.read_bytes(), before[self.rows[0]["audio_file"]])
        self.assertEqual(original.read_bytes(), moved.read_bytes())
        self.backend.undo_batch_edit("batch")
        self.assertFalse(moved.exists())
        self.assertEqual(original.read_bytes(), before[self.rows[0]["audio_file"]])

    def test_promoting_minor_speakers_clears_both_minor_markers(self):
        row = self.rows[0]
        row.update(speaker_label="_minor_speakers", speaker_kind="minor")
        row["diagnostics"].update(speaker_label="_minor_speakers", speaker_kind="minor")
        self.save_manifest()
        self.backend.change_speaker("batch", "merge", {"source_label": "_minor_speakers", "target_label": "Bob"})
        merged = read_json(self.manifest)["sentences"][0]
        for metadata in (merged, merged["diagnostics"]):
            self.assertEqual(metadata["speaker_label"], "Bob")
            self.assertNotIn("speaker_kind", metadata)

    def test_structural_undo_recovers_after_partial_delete_and_keeps_later_edits(self):
        for row in self.rows:
            row["stt_pending"] = True
        self.save_manifest()
        original = self.batch / self.rows[0]["audio_file"]
        before = original.read_bytes()
        split = self.backend.split_segment("batch", {"ordinal": 1, "split_time": 1})
        self.assertEqual(split["stt_queued"], 0)
        self.assertFalse(original.exists())
        self.assertEqual(len(split["detail"]["segments"]), 3)
        op_id, = split["detail"]["structure_undo_ids"]
        stale = self.post_request("/api/batches/batch/undo-edit", {"op_id": "obsolete"})
        stale._dispatch()
        status, conflict = stale._json.call_args.args
        self.assertEqual((status, conflict["code"]), (409, "review_conflict"))
        work = self.root / "work"
        scratch = work / "20261227_120000_batch_abcdef_001"
        scratch.mkdir(parents=True)
        export = pcm(work / "exports" / "voice.wav")
        contents = export.read_bytes()
        self.backend.clear_work()
        self.assertFalse(scratch.exists())
        self.assertEqual(export.read_bytes(), contents)
        self.assertEqual(self.backend.batch_detail("batch")["structure_undo_ids"], [op_id])
        # Original sentence 2 is now sentence 3. STT and the reviewer both
        # finish while the split is still on the undo stack.
        manifest = read_json(self.manifest)
        manifest["sentences"][2].update(text="新识别", stt_pending=False)
        write_json(self.manifest, manifest)
        self.backend.save_review("batch", {"reviews": {"3": dict(review(2, revised_text="人工修改"), ordinal=3)}})
        self.backend.save_seeds("batch", {"seed_overrides": {"3": True}})
        files = snapshot(self.batch)
        annotation = studio.read_review(self.batch)
        remove = shutil.rmtree

        def locked(path, *args, **kwargs):
            if Path(path).name.startswith("_undo_stage_"):
                next(Path(path).iterdir()).unlink()
                raise PermissionError("WAV in use")
            return remove(path, *args, **kwargs)

        with patch.object(shutil, "rmtree", side_effect=locked):
            with self.assertRaisesRegex(PermissionError, "WAV in use"):
                self.backend.undo_batch_edit("batch")
        self.assertEqual(snapshot(self.batch), files)
        self.assertEqual(studio.read_review(self.batch), annotation)
        self.assertEqual(self.backend.batch_detail("batch")["undo_depth"], 1)

        undone = self.backend.undo_batch_edit("batch", op_id)
        self.assertEqual((undone["undone_action"], undone["undo_depth"]), ("split", 0))
        self.assertEqual(original.read_bytes(), before)
        detail = undone["detail"]
        self.assertEqual(len(detail["segments"]), 2)
        self.assertFalse(any(s["stt_pending"] for s in detail["segments"]))
        self.assertEqual(detail["segments"][1]["text"], "新识别")
        self.assertEqual(detail["reviews"]["2"]["revised_text"], "人工修改")
        self.assertEqual(detail["reviews"]["2"]["ordinal"], 2)
        self.assertEqual(detail["seed_overrides"], {"2": True})

    def test_excise_rejects_partial_with_no_valid_clean_remainder_before_writing(self):
        item = review(1, "partial", partial_intervals=[[0, 1], [2, 3]])
        studio.write_review(self.batch, {"reviews": {"1": item}})
        before = snapshot(self.batch)
        # The joined recording is over two seconds long, but contains at most 0.34 s of clean speech.
        with patch.object(self.backend, "_write_edit_audio") as write_audio:
            for end in (2, 1.66):
                with self.subTest(end=end), self.assertRaisesRegex(ValueError, r"污染区间.*0\.35"):
                    self.backend.excise_segment_intervals("batch", {"ordinal": 1, "intervals": [[1, end]]})
            write_audio.assert_not_called()
        self.assertEqual(snapshot(self.batch), before)

    def test_excise_without_stt_drops_unaligned_text_and_projects_remaining_exclusions(self):
        item = review(1, "partial", partial_intervals=[[.5, 1], [2, 2.5]], partial_text="旧保留台词")
        self.rows[0]["whisper_text"] = "旧识别"
        self.save_manifest()
        studio.write_review(self.batch, {"reviews": {"1": item}})
        # The second cut leaves 15 ms of the original red interval behind.
        first = self.backend.excise_segment_intervals("batch", {"ordinal": 1, "intervals": [[.5, 1], [2.015, 2.5]]})
        self.assertEqual(first["stt_queued"], 0)
        seg = first["detail"]["segments"][0]
        self.assertEqual((seg["text"], seg["row"]["whisper_text"]), ("", ""))
        self.assertNotIn("partial_text", seg["review"])
        self.assertEqual(seg["review"]["label"], "partial")
        self.assertEqual(seg["review"]["partial_intervals"], [[1.5, 1.515]])
        second = self.backend.excise_segment_intervals("batch", {"ordinal": 1, "intervals": [[1.5, 1.55]]})
        final = second["detail"]["reviews"]["1"]
        self.assertEqual(final["label"], "correct")
        self.assertNotIn("partial_intervals", final)

    def test_excise_without_stem_preserves_video_time_only_for_continuous_audio(self):
        video = self.root / "episode.mp4"
        video.touch()
        self.rows[0].update(start=120., end=124., source_media=str(video))
        pcm(self.batch / self.rows[0]["audio_file"], seconds=4)
        self.save_manifest()

        def excise(start, end):
            result = self.backend.excise_segment_intervals("batch", {"ordinal": 1, "intervals": [[start, end]]})
            return result["detail"]["segments"][0]

        trimmed = excise(0, .5)
        self.assertFalse(trimmed["context"]["available"])
        row = trimmed["row"]
        self.assertFalse(row["diagnostics"].get("is_merged_clip"))
        self.assertAlmostEqual(row["start"], 120.5, delta=.001)
        self.assertAlmostEqual(row["end"], 124., delta=.001)
        self.assertEqual((trimmed["video_start"], trimmed["video_end"]), (row["start"], row["end"]))

        # Removing the middle breaks continuity. Trimming that join cannot restore it.
        for start, end in ((1.5, 2.5), (0, .5)):
            joined = excise(start, end)
            self.assertEqual(joined["row"]["start"], 0.)
            self.assertIs(joined["row"]["diagnostics"]["is_merged_clip"], True)
            self.assertFalse(joined["has_video_source"])

    def test_context_without_stem_keeps_video_time_only_for_continuous_sources(self):
        video = self.root / "episode.mp4"
        video.touch()
        self.rows[0].update(start=120., end=125., source_media=str(video))
        pcm(self.batch / self.rows[0]["audio_file"], seconds=5)
        self.rows[1].update(start=0., end=3., source_media=str(video))
        self.rows[1]["diagnostics"]["is_merged_clip"] = True
        self.save_manifest()

        # Insert after the later anchor first so the earlier ordinal remains stable.
        for ordinal, start, merged in ((2, 0., True), (1, 121., False)):
            with self.subTest(ordinal=ordinal):
                result = self.backend.create_segment_from_context(
                    "batch", dict(anchor_ordinal=ordinal, rel_start=1., rel_end=3.))
                segment = result["detail"]["segments"][result["created_ordinal"] - 1]
                row = segment["row"]
                self.assertAlmostEqual(row["start"], start, delta=.001)
                self.assertAlmostEqual(row["end"], start + 2, delta=.001)
                self.assertIs(bool(row["diagnostics"].get("is_merged_clip")), merged)
                self.assertIs(segment["has_video_source"], not merged)

    def test_repeated_split_and_excise_replace_the_previous_filename_suffix(self):
        source = self.batch / "001_原句.wav"
        for suffix in ("p1", "cut", "p2") * 10:
            source = studio._edit_destination(source, suffix)
            self.assertEqual(source.stem.rsplit("_", 2)[:2], ["001_原句", suffix])
            self.assertLess(len(source.name), 128)

    def test_split_inherits_only_explicit_seed_exclusions_and_rebinds_each_wav(self):
        path = review_store.review_path(self.batch)
        self.backend.save_seeds("batch", {"seed_overrides": {"1": False}})
        split = self.backend.split_segment("batch", {"ordinal": 1, "split_time": 2})
        left, right = split["detail"]["segments"][:2]
        saved = read_json(path)
        for key in ("1", "2"):
            self.assertIs(saved["seed_overrides"][key], False)
        self.assertEqual(saved["seed_audio_rel"], {"1": left["relative"], "2": right["relative"]})

        # Explicitly select the left child and split it again. Only its untouched sibling stays excluded.
        self.backend.save_seeds("batch", {"seed_overrides": {"1": True}})
        self.backend.split_segment("batch", {"ordinal": 1, "split_time": 1})
        saved = read_json(path)
        self.assertEqual(saved["seed_overrides"], {"3": False})
        self.assertEqual(saved["seed_audio_rel"], {"3": right["relative"]})

    def test_split_projects_red_regions_and_keeps_wrong_speech_out_of_auto_seeds(self):
        studio.write_review(self.batch, {"reviews": {
            "1": review(1, "partial", partial_intervals=[[.75, 1.5]]), "2": review(2, "wrong"),
        }})
        first, second = self.backend.batch_detail("batch")["segments"]
        self.assertTrue(first["seed_auto"])
        self.assertFalse(second["seed_auto"])
        split = self.backend.split_segment("batch", {"ordinal": 1, "split_time": 1})
        left, right = split["detail"]["segments"][:2]
        self.assertEqual([(s["review"]["label"], s["review"]["partial_intervals"]) for s in (left, right)],
                         [("partial", [[.75, 1]]), ("partial", [[0, .5]])])
        split = self.backend.split_segment("batch", {"ordinal": 3, "split_time": 1})
        self.assertEqual([s["review"]["label"] for s in split["detail"]["segments"][2:]], ["wrong", "wrong"])
        split = self.backend.split_segment("batch", {"ordinal": 2, "split_time": .5})
        red = split["detail"]["segments"][1]
        self.assertEqual(red["review"]["label"], "wrong")
        self.assertIs(red["row"]["accepted"], False)

    def test_split_trusts_the_clean_child_of_a_partial_review(self):
        self.rows[0].update(start=0, end=6, accepted=False)
        self.rows[0]["diagnostics"]["review_only"] = True
        pcm(self.batch / self.rows[0]["audio_file"], seconds=6)
        self.save_manifest()
        studio.write_review(self.batch, {"reviews": {"1": review(1, "partial", partial_intervals=[[4, 5]])}})
        split = self.backend.split_segment("batch", {"ordinal": 1, "split_time": 2.0})
        left, right = split["detail"]["segments"][:2]
        self.assertEqual(left["review"]["label"], "correct")
        self.assertIs(left["row"]["accepted"], True)
        self.assertNotIn("partial_intervals", left["review"])
        self.assertEqual((right["review"]["label"], right["review"]["partial_intervals"]), ("partial", [[2, 3]]))

    def test_concat_rejects_conflicting_speakers_before_editing(self):
        for label, reason in (("Bob", "跨不同人物"), ("_minor_speakers", "未归属散句"), ("", "未归属散句")):
            with self.subTest(label=label):
                self.rows[1]["speaker_label"] = label
                self.save_manifest()
                before = snapshot(self.batch)
                with self.assertRaisesRegex(ValueError, reason):
                    self.backend.merge_segments("batch", {"ordinals": [1, 2], "mode": "concat"})
                self.assertEqual(snapshot(self.batch), before)
                self.assertEqual(self.backend.batch_detail("batch")["undo_depth"], 0)

    def _use_same_speaker(self):
        second = self.batch / self.rows[1]["audio_file"]
        same_speaker = (self.batch / self.rows[0]["audio_file"]).with_name(second.name)
        second.rename(same_speaker)
        self.rows[1].update(speaker_label=self.rows[0]["speaker_label"], audio_file=same_speaker.relative_to(self.batch).as_posix())
        self.save_manifest()

    def test_concat_keeps_complete_manual_transcripts_in_audio_order(self):
        for i, row in enumerate(self.rows, 1):
            pcm(self.batch / row["audio_file"], seconds=1, level=1000 * i)
            row["end"] = row["start"] + 1
        self._use_same_speaker()
        studio.write_review(self.batch, {"reviews": {
            "1": review(1, revised_text="校对前句"), "2": review(2, revised_text="校对后句"),
        }})
        result = self.backend.merge_segments("batch", {"ordinals": [2, 1], "mode": "concat"})
        merged = result["detail"]["reviews"]["1"]
        self.assertEqual(merged["revised_text"], "校对前句 校对后句")
        self.assertFalse(merged.get("boundary_stt_auto"))
        self.assertEqual(result["stt_queued"], 0)

    def test_timeline_keeps_manual_text_only_for_contiguous_clips_in_stem_order(self):
        self._use_same_speaker()
        pcm(self.batch / "_masters_ep" / "001_ep" / "target_vocals.wav", seconds=12)
        studio.write_review(self.batch, {"reviews": {
            "1": review(1, revised_text="后半句"), "2": review(2, revised_text="前半句"),
        }})
        self.enter(patch.object(self.backend, "_stt_available", return_value=True))
        self.enter(patch.object(self.backend, "_ensure_stt_consumer"))
        # Reverse manifest order so that the transcript must follow the stem timeline.
        self.rows[1].update(start=4, end=7)
        for offset in (0, .25, -.25):
            with self.subTest(offset=offset):
                self.rows[0].update(start=7 + offset, end=10 + offset)
                self.save_manifest()
                result = self.backend.merge_segments("batch", {"ordinals": [1, 2], "mode": "timeline"})
                self.assertEqual(result["actual_mode"], "timeline")
                merged, = result["detail"]["segments"]
                if offset == 0:
                    self.assertEqual(merged["review"]["revised_text"], "前半句 后半句")
                    self.assertFalse(merged["review"].get("boundary_stt_auto"))
                    self.assertEqual(result["stt_queued"], 0)
                    self.assertFalse(merged["stt_pending"])
                else:
                    self.assertNotIn("revised_text", merged["review"])
                    self.assertEqual(merged["text"], "")
                self.backend.undo_batch_edit("batch")

    def test_concat_does_not_publish_an_incomplete_transcript(self):
        self.rows[1]["text"] = "   "
        self._use_same_speaker()
        studio.write_review(self.batch, {"reviews": {"1": review(1, revised_text="仅有前句"), "2": review(2)}})
        result = self.backend.merge_segments("batch", {"ordinals": [1, 2], "mode": "concat"})
        merged, = result["detail"]["segments"]
        self.assertNotIn("revised_text", merged["review"])
        self.assertEqual(merged["text"], "")

    def test_concat_does_not_restore_text_explicitly_cleared_by_the_reviewer(self):
        self.rows[0]["text"], self.rows[1]["text"] = "错字台词", "后半句"
        self._use_same_speaker()
        studio.write_review(self.batch, {"reviews": {
            "1": review(1, revised_text="", boundary_stt_auto=False), "2": review(2),
        }})
        result = self.backend.merge_segments("batch", {"ordinals": [1, 2], "mode": "concat"})
        merged, = result["detail"]["segments"]
        self.assertNotIn("revised_text", merged["review"])
        self.assertEqual(merged["text"], "")

    def test_concat_projects_partial_intervals_after_trimming_and_inserting_silence(self):
        self._use_same_speaker()
        studio.write_review(self.batch, {"reviews": {
            "1": review(1, "partial", partial_intervals=[[.5, 1]], boundary_adjust={"right_delta": -.5}),
            "2": review(2, "partial", partial_intervals=[[.5, 1]], boundary_adjust={"left_delta": .25}),
        }})
        result = self.backend.merge_segments("batch", {"ordinals": [1, 2], "mode": "concat"})
        merged = result["detail"]["reviews"]["1"]
        self.assertEqual(merged["label"], "partial")
        # Second piece starts after 2.5 s of PCM and the 120 ms join.
        self.assertEqual(merged["partial_intervals"], [[.5, 1], [2.87, 3.37]])

    def test_explicit_subtitle_calibration_allows_short_clips_but_warns_on_mismatch(self):
        original = {"matched": ["原字幕"], "prev": "", "next": ""}
        self.rows[0]["diagnostics"]["subtitle_context"] = original
        self.save_manifest()
        subtitle = self.root / "episode.srt"
        report = Mock()
        self.enter(patch.object(self.backend, "_background_task", lambda name, event, work, **kw: work(report)))
        self.enter(patch.object(self.backend, "_llm_settings", return_value={}))
        correct = self.enter(patch.object(studio, "correct_transcripts_with_llm", return_value=dict(
            corrections={}, updated_count=0, unchanged_count=1, skipped_count=0, failed_batches=0, errors=[])))
        request = {"scope": "current", "ordinal": 1, "subtitle_path": str(subtitle)}
        # Both files overlap the selected sentence. Only the longer file has enough cues to reject its timeline.
        cues = [f"{i}\n00:00:{t:02d},000 --> 00:00:{t + 3:02d},000\n外挂字幕{i}\n"
                for i, t in enumerate((4, 15, 21, 27, 33, 39), 1)]
        subtitle.write_text(cues[0], encoding="utf-8")
        self.backend.correct_batch_with_llm("batch", request)
        self.assertEqual(correct.call_args.args[0][0]["subtitle_context"]["matched"], ["外挂字幕1"])
        report.assert_not_called()
        subtitle.write_text("\n".join(cues), encoding="utf-8")
        self.backend.correct_batch_with_llm("batch", request)
        self.assertIn("时间轴不匹配", report.call_args.args[1])
        self.assertEqual(correct.call_args.args[0][0]["subtitle_context"], original)

    def test_llm_only_corrects_available_partial_text(self):
        words = [dict(text="台词2", start=8.2, end=9, timing_estimated=False)]
        self.rows[0]["stt_pending"] = True  # No live task owns this stale on-disk flag.
        self.rows[1]["diagnostics"]["word_timestamps"] = words
        self.save_manifest()
        originals = {"1": review(1, "partial", partial_intervals=[[0, .5]], partial_text="保留区"),
                     "2": review(2, "partial", partial_intervals=[[2, 3]])}
        studio.write_review(self.batch, {"reviews": originals})

        # A separate writer edits the second partial while its STT and the first correction are in flight.
        relative = self.rows[1]["audio_file"]
        with patch.object(self.backend, "_ensure_stt_consumer"):
            self.backend._enqueue_effective_stt(self.batch, relative, 2, studio._stt_edit_signature(originals["2"]))
        events = self.stt_events()

        def correct(items, **kwargs):
            self.assertEqual([(i["id"], i["text"]) for i in items], [(1, "保留区")])
            current = studio.read_review(self.batch)
            current["reviews"]["2"]["partial_text"] = "另存的手工稿"
            studio.write_review(self.batch, current)
            return dict(corrections={1: dict(changed=True, after="纠正后", used_subtitle=False)},
                        updated_count=1, unchanged_count=0, skipped_count=0, failed_batches=0, errors=[])

        corrections = []

        def recognize(*args):
            corrections.append(self.backend.correct_batch_with_llm("batch", {}))
            return {"text": "迟到的识别稿"}

        with patch.object(self.backend, "_background_task", synchronous), \
                patch.object(self.backend, "_llm_settings", return_value={}), \
                patch.object(self.backend, "_stt_selection", return_value=({"stt_language": "zh"}, [], True)), \
                patch.object(self.backend, "_request_stt", side_effect=recognize), \
                patch.object(studio, "correct_transcripts_with_llm", side_effect=correct):
            self.drain_stt()
        result, = corrections
        for status in ("running", "cancelled"):
            name, event = events.get_nowait()
            self.assertEqual((name, event["ordinal"], event["status"]), ("segment_stt", 2, status))
        self.assertTrue(events.empty())
        self.assertEqual((result["updated_count"], result["skipped_count"]), (1, 1))
        saved = studio.read_review(self.batch)["reviews"]
        self.assertEqual(saved["1"]["partial_text"], "纠正后")
        self.assertNotIn("revised_text", saved["1"])
        self.assertEqual(saved["2"], dict(originals["2"], partial_text="另存的手工稿"))
        corrected, row = read_json(self.manifest)["sentences"]
        self.assertFalse(corrected.get("stt_pending"))
        self.assertEqual(aligned_words(row, row["text"], 8, 11), words)

    def test_auto_partial_stt_protects_only_the_retained_text_and_reports_its_edit(self):
        item = review(1, "partial", partial_intervals=[[0, .5]], revised_text="整句手工稿")
        protected = review(2, "partial", partial_intervals=[[0, .5]], partial_text="保留区手工稿")
        studio.write_review(self.batch, {"reviews": {"1": item, "2": protected}})
        events = self.stt_events()
        with patch.object(self.backend, "_stt_available", return_value=True), \
                patch.object(self.backend, "_ensure_stt_consumer"), \
                patch.object(self.backend, "_stt_selection", return_value=({"stt_language": "auto"}, [], True)), \
                patch.object(self.backend, "_request_stt", return_value={"text": "保留区识别稿", "language": "ja"}):
            request = {"auto": True, "scope": "current"}
            blocked = self.backend.transcribe_batch_segments("batch", dict(request, ordinal=2))
            self.assertEqual((blocked["queued"], blocked["reason"]), (0, "manual_text"))
            self.assertEqual(self.backend.transcribe_batch_segments("batch", dict(request, ordinal=1))["ordinals"], [1])
            self.drain_stt()
        signature = studio._stt_edit_signature(item)
        for status in ("running", "done"):
            name, event = events.get_nowait()
            self.assertEqual((name, event["status"], event["ordinal"], event["target_field"]),
                             ("segment_stt", status, 1, "partial_text"))
            self.assertIs(event["auto"], True)
        self.assertEqual((event["language"], event["language_sig"], event["stt_edit_sig"]), ("ja", signature, signature))
        saved = studio.read_review(self.batch)["reviews"]
        self.assertEqual(saved["1"], dict(item, partial_text="保留区识别稿", partial_stt_auto=True,
                                          partial_texts=[dict(start=.5, end=3, text="保留区识别稿")],
                                          language="ja", language_sig=signature, stt_edit_sig=signature))
        self.assertEqual(saved["2"], protected)

    def test_manual_partial_text_does_not_turn_stale_boundary_stt_into_a_full_manual_transcript(self):
        original = review(1, boundary_adjust={"left_delta": .25, "right_delta": 0},
                          boundary_stt_auto=True, revised_text="A")
        original["stt_edit_sig"] = studio._stt_edit_signature(original)
        studio.write_review(self.batch, {"reviews": {"1": original}})
        partial = dict(original, label="partial", partial_intervals=[[.25, 1]], partial_text="B")
        self.backend.save_review("batch", {"reviews": {"1": partial}, "manual_text_ordinals": [1]})
        saved = studio.read_review(self.batch, preserve_fields=True)["reviews"]["1"]
        self.assertEqual((saved["label"], saved["partial_text"]), ("partial", "B"))
        for field in ("revised_text", "boundary_stt_auto", "partial_stt_auto", "stt_edit_sig"):
            self.assertNotIn(field, saved)

    def test_undo_saved_reset_restores_signed_boundary_stt_and_language(self):
        item = review(1, boundary_adjust={"left_delta": .25, "right_delta": 0},
                      revised_text="边界识别稿", boundary_stt_auto=True)
        signature = studio._stt_edit_signature(item)
        item.update(stt_edit_sig=signature, language="ja", language_sig=signature)
        studio.write_review(self.batch, {"reviews": {"1": item}})
        reset = self.backend.save_review("batch", {"reviews": {"1": review(1)}, "manual_text_ordinals": []})
        self.assertEqual(studio.read_review(self.batch)["reviews"]["1"], dict(review(1), audio_rel=self.rows[0]["audio_file"]))
        self.backend.save_review("batch", {"reviews": {"1": item}, "manual_text_ordinals": [],
                                           "base_revision": reset["review_revision"]})
        self.assertEqual(studio.read_review(self.batch)["reviews"]["1"], dict(item, audio_rel=self.rows[0]["audio_file"]))

    def test_stt_blocks_only_the_batch_currently_being_extracted(self):
        for row in self.rows:
            row["text"] = ""
        self.save_manifest()
        self.enter(patch.object(self.backend, "_stt_available", return_value=True))
        self.enter(patch.object(self.backend, "_ensure_stt_consumer"))
        self.backend._activity = "extraction"
        self.backend._active_extraction_batch = self.batch.resolve()
        request = dict(auto=True, scope="missing_target")
        with self.assertRaisesRegex(ValueError, "当前批次正在提取中"):
            self.backend.transcribe_batch_segments("batch", request)
        self.assertTrue(self.backend._stt_queue.empty())
        for ordinal, active in enumerate((self.root / "other", None), 1):
            self.backend._active_extraction_batch = active
            result = self.backend.transcribe_batch_segments("batch", dict(request, ordinals=[ordinal]))
            self.assertEqual(result["ordinals"], [ordinal])
        self.assertEqual(self.backend._stt_queue.qsize(), 2)

    def test_raw_stt_clears_only_a_still_automatic_concat_transcript(self):
        annotation = {"reviews": {str(i): review(i, revised_text="旧拼", boundary_stt_auto=True, stt_edit_sig="")
                                  for i in (1, 2)}}
        studio.write_review(self.batch, annotation)
        for i, row in enumerate(self.rows, 1):
            row["stt_pending"] = True
            self.backend._queue_raw_stt(self.batch, row["audio_file"], i)
        self.save_manifest()
        events = self.stt_events()

        def recognize(path, *args):
            if path.name == "2.wav":
                # Manual confirmation can revoke the auto flag without changing a single character.
                live = studio.read_review(self.batch)
                live["reviews"]["2"] = review(2, revised_text="旧拼")
                studio.write_review(self.batch, live)
            return {"text": "新词"}

        with patch.object(self.backend, "_stt_selection", return_value=({"stt_language": "zh"}, [], True)), \
                patch.object(self.backend, "_request_stt", side_effect=recognize):
            self.drain_stt()
        self.assertEqual([r["text"] for r in read_json(self.manifest)["sentences"]], ["新词", "新词"])
        self.assertEqual(studio.read_review(self.batch)["reviews"], {"1": review(1), "2": review(2, revised_text="旧拼")})
        for ordinal in (1, 2):
            for status in ("running", "done"):
                name, event = events.get_nowait()
                self.assertEqual((name, event["ordinal"], event["status"]), ("segment_stt", ordinal, status))
            if ordinal == 1:
                self.assertIs(event["cleared_auto_override"], True)
                self.assertEqual(event["review_revision"], annotation["revision"] + 1)
            else:
                self.assertNotIn("cleared_auto_override", event)

    def test_manual_stt_forces_current_or_all_but_preserves_edits_made_while_running(self):
        for i, text in ((3, "拒收句"), (4, ""), (5, "已有台词")):
            relative = f"Alice/001_ep/audio/{i}.wav"
            pcm(self.batch / relative)
            self.rows.append(dict(self.rows[0], audio_file=relative, start=4 * i, end=4 * i + 3, text=text))
        self.save_manifest()
        annotation = {"reviews": {"1": review(1, revised_text="旧手改稿"), "2": review(2, revised_text="原稿"),
                                  "3": review(3, "wrong")}}
        studio.write_review(self.batch, annotation)
        settings = {"asr_engine": "openai_api", "stt_language": "zh"}
        self.enter(patch.object(self.backend, "_stt_selection", return_value=(settings, [], True)))
        self.enter(patch.object(self.backend, "_stt_ffmpeg"))
        self.enter(patch.object(self.backend, "_stt_available", return_value=True))
        self.enter(patch.object(self.backend, "_ensure_stt_consumer"))
        events = self.stt_events()
        for i in (1, 2):
            result = self.backend.transcribe_batch_segments("batch", {"scope": "current", "ordinal": i})
            self.assertEqual((result["queued"], result["ordinals"]), (1, [i]))
        missing = self.backend.transcribe_batch_segments("batch", {"scope": "all_missing", "force": False})
        self.assertEqual((missing["queued"], missing["ordinals"]), (1, [4]))
        forced = self.backend.transcribe_batch_segments("batch", {"scope": "all_missing", "force": True})
        self.assertEqual((forced["queued"], forced["ordinals"]), (1, [5]))

        def recognize(path, *args):
            if path.name == "2.wav":
                # An independent writer changes the manual draft without cancelling the live queue token.
                live = studio.read_review(self.batch)
                live["reviews"]["2"]["revised_text"] = "识别期间的新稿"
                studio.write_review(self.batch, live)
            return {"text": f"重识{path.stem}"}

        with patch.object(self.backend, "_request_stt", side_effect=recognize), \
                patch.object(self.backend, "_stt_segment", wraps=self.backend._stt_segment) as worker:
            self.drain_stt()
        self.assertEqual([(call.args[2], call.kwargs["force"]) for call in worker.call_args_list],
                         [(1, True), (2, True), (4, False), (5, True)])
        done = {}
        for i in (1, 2, 4, 5):
            for status in ("running", "done"):
                name, event = events.get_nowait()
                self.assertEqual((name, event["ordinal"], event["status"]), ("segment_stt", i, status))
            done[i] = event
        self.assertTrue(events.empty())
        self.assertIs(done[1]["cleared_revised_override"], True)
        self.assertEqual(done[1]["review_revision"], annotation["revision"] + 1)
        self.assertNotIn("cleared_revised_override", done[2])
        saved = studio.read_review(self.batch)["reviews"]
        self.assertEqual(saved["1"], review(1))
        self.assertEqual(saved["2"]["revised_text"], "识别期间的新稿")
        self.assertEqual([r["text"] for r in read_json(self.manifest)["sentences"]],
                         ["重识1", "重识2", "拒收句", "重识4", "重识5"])

    def test_missing_target_stt_queues_only_requested_speaker(self):
        self.rows[0]["text"] = ""
        self.rows[1].update(text="旧错词", whisper_text="旧错词")
        self.rows[1]["stt_pending"] = True  # Left by an earlier process with no live worker.
        self.save_manifest()
        annotation = {"reviews": {"2": review(2, revised_text="")}}
        studio.write_review(self.batch, annotation)
        self.assertIs(self.backend.batch_detail("batch")["segments"][1]["stt_pending"], False)
        self.enter(patch.object(self.backend, "_ensure_stt_consumer"))
        settings = {"asr_engine": "openai_api", "stt_language": "zh"}
        self.enter(patch.object(self.backend, "_stt_selection", return_value=(settings, [], True)))
        with patch.object(self.backend, "_stt_available", return_value=True):
            result = self.backend.transcribe_batch_segments(
                "batch", {"auto": True, "scope": "missing_target", "speaker": "Bob"})
        self.assertEqual((result["queued"], result["ordinals"]), (1, [2]))
        self.assertIs(self.backend.batch_detail("batch")["segments"][1]["stt_pending"], True)
        self.assertEqual(self.backend._stt_queue.qsize(), 1)
        self.assertFalse(read_json(self.manifest)["sentences"][0].get("stt_pending"))
        events = self.stt_events()
        with patch.object(self.backend, "_request_stt", return_value={"text": "补识台词"}):
            self.drain_stt()
        for status in ("running", "done"):
            name, event = events.get_nowait()
            self.assertEqual((name, event["status"], event["ordinal"], event["audio_file"]),
                             ("segment_stt", status, 2, self.rows[1]["audio_file"]))
        self.assertTrue(events.empty())
        self.assertIs(event["cleared_empty_override"], True)
        saved = studio.read_review(self.batch, preserve_fields=True)
        self.assertEqual(saved["revision"], annotation["revision"] + 1)
        self.assertEqual(event["review_revision"], saved["revision"])
        self.assertEqual(saved["reviews"]["2"], review(2))
        self.assertEqual(read_json(self.manifest)["sentences"][1]["text"], "补识台词")

        # Only the transcript changes between enqueue and dequeue, not the audio edit signature.
        relative = self.rows[0]["audio_file"]
        item = review(1, boundary_adjust={"left_delta": .2, "right_delta": 0}, revised_text="排队时的台词")
        signature = studio._stt_edit_signature(item)
        edited = dict(item, revised_text="排队期间的手工稿", audio_rel=relative)
        self.enter(patch.object(self.backend, "_stt_ffmpeg"))
        for retry in (False, True):
            with self.subTest(retry=retry):
                self.backend.save_review("batch", {"reviews": {"1": item}})
                self.assertTrue(self.backend._enqueue_effective_stt(self.batch, relative, 1, signature))
                events = self.stt_events()
                self.backend.save_review("batch", {"reviews": {"1": edited}, "manual_text_ordinals": [1]})
                key = (self.batch, relative, 1)
                name, event = events.get_nowait()
                self.assertEqual((name, event["status"], event["ordinal"], event["audio_file"]),
                                 ("segment_stt", "cancelled", 1, relative))
                self.assertNotIn(key, self.backend._effective_stt_pending)
                if retry:
                    with patch.object(self.backend, "_stt_available", return_value=True):
                        auto = self.backend.transcribe_batch_segments("batch", {"auto": True, "scope": "current", "ordinal": 1})
                    self.assertEqual((auto["queued"], auto["reason"]), (0, "manual_text"))
                    self.assertNotIn(key, self.backend._effective_stt_pending)
                    self.assertEqual(studio.read_review(self.batch)["reviews"]["1"], edited)
                    self.backend.transcribe_batch_segments("batch", {"scope": "current", "ordinal": 1})
                    queued = self.backend._effective_stt_pending[key]
                    self.assertEqual(queued.queued_text, edited["revised_text"])

                with patch.object(self.backend, "_request_stt", return_value={"text": "主动重识结果"}) as recognize:
                    self.drain_stt()
                for status in (("running", "done") if retry else ()):
                    name, event = events.get_nowait()
                    self.assertEqual((name, event["status"], event["audio_file"]), ("segment_stt", status, relative))
                    self.assertIs(event["auto"], False)
                self.assertTrue(events.empty())
                self.assertNotIn(key, self.backend._effective_stt_pending)
                self.assertEqual(recognize.call_count, 1 if retry else 0)
                expected = dict(edited, revised_text="主动重识结果", boundary_stt_auto=True,
                                stt_edit_sig=studio._stt_edit_signature(edited),
                                language="zh", language_sig=studio._stt_edit_signature(edited)) if retry else edited
                self.assertEqual(studio.read_review(self.batch)["reviews"]["1"], expected)

    def test_shared_wav_boundary_stt_is_scoped_to_the_ordinal(self):
        relative = self.rows[0]["audio_file"]
        self.rows[1]["audio_file"] = relative
        self.save_manifest()
        reviews = {str(i): dict(review(1, boundary_adjust={"left_delta": .2 * i, "right_delta": 0}), ordinal=i)
                   for i in (1, 2)}
        self.backend.save_review("batch", {"reviews": reviews})

        def recognize(path, *args):
            with wave.open(str(path), "rb") as audio:
                return {"text": str(audio.getnframes())}

        with patch.object(self.backend, "_stt_available", return_value=True), \
                patch.object(self.backend, "_ensure_stt_consumer"), \
                patch.object(self.backend, "_stt_selection", return_value=({"stt_language": "zh"}, [], True)), \
                patch.object(self.backend, "_request_stt", side_effect=recognize):
            result = self.backend.transcribe_batch_segments("batch", {"scope": "all_missing", "auto": True})
            self.assertEqual(result["ordinals"], [1, 2])
            self.assertEqual(set(self.backend._effective_stt_pending), {(self.batch, relative, i) for i in (1, 2)})
            self.drain_stt()
        saved = studio.read_review(self.batch)["reviews"]
        self.assertEqual([saved[k]["revised_text"] for k in ("1", "2")], ["44800", "41600"])
        self.assertFalse(self.backend._effective_stt_pending)

    def test_corpus_work_protects_sources_without_locking_other_batches(self):
        other = self.batch.with_name("other")
        shutil.copytree(self.batch, other)
        options = {"destination": str(self.root / "dataset.zip"),
                   "batches": [{"batch": "batch", "speakers": ["Alice"]}]}
        self.enter(patch.object(self.backend, "_export_edges", return_value={}))
        for operation in ("export_review", "merge"):
            started, release = threading.Event(), threading.Event()

            def run_worker(name, payload):
                self.assertEqual(name, operation)
                started.set()
                if not release.wait(3):
                    raise TimeoutError("Main thread could not edit an unrelated batch")
                return {}

            with self.subTest(operation=operation), patch.object(self.backend, "_export_runner", return_value=run_worker):
                if operation == "merge":
                    self.backend.merge_corpus(options)
                else:
                    self.backend.export("batch", options)
                thread = self.backend._background
                try:
                    self.assertTrue(started.wait(2), self.backend._task_state)
                    with patch.object(self.backend, "_activity", "llm_correction"):
                        state = self.backend.jobs_state()
                    self.assertEqual(state["activity"], "llm_correction")
                    self.assertEqual(state["export_activity"], "merge" if operation == "merge" else "export")
                    self.assertTrue(self.backend.batch_lock.acquire(timeout=.5), "Global batch lock held by exporter")
                    self.backend.batch_lock.release()
                    with self.assertRaisesRegex(ValueError, "导出或合批"):
                        self.backend.split_segment("batch", {"ordinal": 1, "split_time": 1})
                    changed = self.backend.split_segment("other", {"ordinal": 1, "split_time": .5})
                    self.assertEqual(changed["created_ordinals"], [1, 2])
                    self.backend.undo_batch_edit("other")
                    data = {"reviews": {"1": review(1, revised_text=f"{operation} 期间修改", audio_rel=self.rows[0]["audio_file"])}}
                    with self.assertRaisesRegex(ValueError, "导出或合批"):
                        self.backend.save_review("batch", data)
                    self.backend.save_review("other", data)
                    self.assertEqual(studio.read_review(other)["reviews"], data["reviews"])
                    self.assertFalse(studio.read_review(self.batch).get("reviews"))
                    self.assertTrue(thread.is_alive())
                finally:
                    release.set()
                    thread.join(2)
                self.assertFalse(thread.is_alive())
                self.assertEqual(self.backend._task_state["export_progress"]["status"], "complete")
                self.assertIsNone(self.backend.jobs_state()["export_activity"])
                self.assertFalse(self.backend._busy_batches)

    def test_frozen_worker_install_root_and_termination(self):
        executable = self.root / "resource" / "python" / "python.exe"
        executable.parent.mkdir(parents=True, exist_ok=True)
        executable.touch()
        process = Mock(returncode=-1)
        process.poll.return_value = None

        def communicate(data, timeout):
            self.assertIn(process, corpus_worker._active_workers)
            corpus_worker.terminate_active_workers()
            job.return_value.close.assert_called_once_with()
            return "", "stopped"

        process.communicate.side_effect = communicate
        resolve = portable_resources.resolve_frozen_python
        with patch.object(sys, "frozen", True, create=True), \
                patch.object(studio, "resolve_frozen_python", wraps=resolve) as check, \
                patch.object(portable_resources, "resolve_frozen_python", wraps=resolve) as resolve_worker, \
                patch.object(corpus_worker, "_WorkerJob") as job, \
                patch.object(corpus_worker.subprocess, "Popen", return_value=process):
            runner = self.backend._export_runner(needs_python=True)
            with self.assertRaisesRegex(RuntimeError, "stopped"):
                runner("merge", {})
        check.assert_called_once_with(self.root)
        resolve_worker.assert_called_once_with(self.root)
        job.assert_called_once_with(process)
        job.return_value.close.assert_called_once_with()
        process.terminate.assert_called_once()
        process.wait.assert_called_once_with(timeout=3)
        self.assertNotIn(process, corpus_worker._active_workers)

    def test_corpus_worker_isolates_stdout_and_releases_job(self):
        preamble = (
            "import atexit, os, sys\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "from launcher import corpus_worker\n"
            "def noisy(operation, payload):\n"
            "    print('Python noise', end='', flush=True)\n"
            "    os.write(1, b'native noise')\n"
            "    atexit.register(os.write, 1, b'exit noise')\n"
            "    return {'operation': operation, 'payload': payload}\n"
            "corpus_worker.execute = noisy\n"
        )
        runtime = (sys.executable, ROOT, os.environ.copy(), preamble)
        communicate = corpus_worker.subprocess.Popen.communicate
        captured = []

        def capture(process, *args, **kwargs):
            job = corpus_worker._active_workers[process]
            job.close = Mock(wraps=job.close)
            stdout, stderr = communicate(process, *args, **kwargs)
            captured.append((process, job, stdout, stderr))
            return stdout, stderr

        payload = {"text": "第一行\u2028第二行"}
        expected = {"operation": "merge", "payload": payload}
        with patch.object(portable_resources, "resolve_frozen_python", return_value=runtime), \
                patch.object(corpus_worker.subprocess.Popen, "communicate", capture):
            self.assertEqual(corpus_worker.invoke("merge", payload), expected)
        (process, job, stdout, stderr), = captured
        self.assertEqual(stdout, json.dumps(expected, ensure_ascii=False) + "\n")
        for noise in ("Python noise", "native noise", "exit noise"):
            self.assertIn(noise, stderr)
        job.close.assert_called_once_with()
        self.assertIsNone(job.handle)
        self.assertNotIn(process, corpus_worker._active_workers)

    def test_parent_cleans_merge_audio_after_abrupt_worker_exit(self):
        marker = self.root / "scratch.txt"
        preamble = (
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "from pathlib import Path\n"
            "from launcher import dataset_merger\n"
            "def abort(batch, manifest, reviews, destination, **options):\n"
            "    destination.mkdir()\n"
            "    (destination / 'clip.wav').write_bytes(b'unfinished')\n"
            f"    Path({str(marker)!r}).write_text(str(destination.parent), encoding='utf-8')\n"
            "    os._exit(7)\n"
            "dataset_merger.export_review_zip = abort\n"
        )
        runtime = (sys.executable, ROOT, dict(os.environ, TEMP=str(self.root)), preamble)
        payload = {"batches": [{"batch": str(self.batch), "speakers": ["Alice"]}],
                   "destination": str(self.root / "dataset.zip")}
        with patch.object(portable_resources, "resolve_frozen_python", return_value=runtime), \
                self.assertRaisesRegex(RuntimeError, "批次处理失败"):
            corpus_worker.invoke("merge", payload)
        merge_dir = Path(marker.read_text(encoding="utf-8"))
        worker_dir = merge_dir.parent
        self.assertEqual(worker_dir.parent, self.root)
        self.assertFalse(worker_dir.exists())
        self.assertTrue(self.manifest.is_file())

    def test_studio_cookies_authorize_audio_ranges_on_both_ports(self):
        (self.root / "index.html").write_bytes(b"Studio")
        sessions, cookies = [], []
        for _ in range(2):
            server = StudioServer(backend=studio.StudioBackend(self.root), web_root=self.root).start()
            self.addCleanup(server.close)
            client = HTTPConnection(*server.server_address, timeout=3)
            self.addCleanup(client.close)
            client.request("GET", f"/?token={server.token}")
            with client.getresponse() as response:
                self.assertEqual(response.status, 200)
                cookie = response.getheader("Set-Cookie")
                self.assertEqual(cookie, f"ve_token_{server.server_port}={server.token}; Path=/; HttpOnly; SameSite=Strict")
                response.read()
            sessions.append((server, client))
            cookies.append(cookie.split(";", 1)[0])

        media = "/api/media?" + urlencode({"path": str(self.batch / self.rows[0]["audio_file"])})
        for server, client in sessions:
            with self.subTest(port=server.server_port):
                client.request("GET", media, headers={"Cookie": "; ".join(cookies), "Range": "bytes=0-3"})
                with client.getresponse() as response:
                    self.assertEqual(response.status, 206)
                    self.assertEqual(response.read(), b"RIFF")

        first, client = sessions[0]
        other_port = sessions[1][0].server_port
        client.request("GET", media, headers={"Cookie": f"ve_token_{other_port}={first.token}"})
        with client.getresponse() as response:
            self.assertEqual(response.status, 403)

    def post_request(self, path, body):
        request = object.__new__(StudioRequestHandler)
        request.server = SimpleNamespace(backend=self.backend)
        request.command = "POST"
        request._auth = Mock()
        request.path = path
        request._body = Mock(return_value=body)
        request._json = Mock()
        return request

    def test_stale_review_is_rejected_by_backend_and_http_without_losing_newer_text(self):
        base = self.backend.batch_detail("batch")["review_revision"]
        self.assertEqual(base, 0)
        draft = {"base_revision": base, "reviews": {"1": review(1, revised_text="本地稿")}}
        self.assertEqual(self.backend.save_review("batch", draft)["review_revision"], 1)
        # A background writer uses the store directly and advances the same revision.
        updated = review_store.read_review(self.batch)
        updated["reviews"]["2"] = review(2, revised_text="后台纠偏")
        review_store.write_review(self.batch, updated)
        self.assertEqual(updated["revision"], 2)
        draft["base_revision"] = 1
        with self.assertRaises(studio.ReviewConflictError) as conflict:
            self.backend.save_review("batch", draft)
        self.assertEqual(conflict.exception.review_revision, 2)
        request = self.post_request("/api/batches/batch/review", draft)
        request._dispatch()
        status, data = request._json.call_args.args
        self.assertEqual((status, data["code"], data["review_revision"]), (409, "review_conflict", 2))
        self.assertEqual(review_store.read_review(self.batch), updated)
        legacy = self.backend.save_review("batch", {"reviews": updated["reviews"]})
        self.assertEqual(legacy["review_revision"], 3)
        self.assertEqual(self.backend.batch_detail("batch")["review_revision"], 3)

        # Sibling custom roots may both contain a batch with the default batch's name.
        self.assertEqual(review_store.review_path(self.batch), self.batch.parent.parent / "annotations/batch.json")
        custom = [self.batch.parent.parent / name / self.batch.name for name in ("work-a", "work-b")]
        for batch in custom:
            batch.mkdir(parents=True)
            self.assertEqual(review_store.read_review(batch), {})
            review_store.write_review(batch, {"reviews": {"1": review(1, notes=batch.parent.name)}})
        self.assertNotEqual(review_store.review_path(custom[0]), review_store.review_path(custom[1]))
        self.assertEqual([review_store.read_review(b)["reviews"]["1"]["notes"] for b in custom], ["work-a", "work-b"])
        self.assertEqual(review_store.read_review(self.batch)["revision"], 3)

    def test_portable_move_migrates_default_and_legacy_custom_review_ownership(self):
        old, new = self.root / "portable", self.root / "moved"
        for folder in ("output", "work-a", "work-b"):
            batch = old / folder / "batch"
            batch.mkdir(parents=True)
            path = review_store.write_review(batch, {"reviews": {"1": review(1, notes=folder)}})
            if folder != "output":
                # Older installations hashed the absolute output root, including the drive.
                digest = hashlib.sha256(os.path.normcase(str(batch.parent)).encode()).hexdigest()[:16]
                path.rename(path.with_name(f"batch.{digest}.json"))
        old.rename(new)
        for folder in ("output", "work-b", "work-a"):
            batch = new / folder / "batch"
            data = review_store.read_review(batch)
            self.assertEqual(data["reviews"]["1"]["notes"], folder)
            self.assertFalse(Path(data["batch_dir"]).exists())
            path = review_store.write_review(batch, data)
            self.assertEqual(path, review_store.review_path(batch))
            migrated = read_json(path)
            self.assertEqual((Path(migrated["batch_dir"]), migrated["revision"]), (batch, 2))
            self.assertEqual(migrated["reviews"]["1"]["notes"], folder)

        # A portable copy keeps the original output and annotations alive as a backup.
        copied = self.root / "copy"
        shutil.copytree(new, copied)
        for folder in ("output", "work-a", "work-b"):
            data = review_store.read_review(copied / folder / "batch")
            self.assertEqual(data["reviews"]["1"]["notes"], folder)
            self.assertEqual(Path(data["batch_dir"]), new / folder / "batch")
        first, second = (copied / folder / "batch" for folder in ("work-a", "work-b"))
        review_store.write_review(first, {"reviews": {"1": review(1, notes="副本修改")}})
        self.assertEqual(review_store.read_review(new / "work-a" / "batch")["reviews"]["1"]["notes"], "work-a")
        shutil.copyfile(review_store.review_path(first), review_store.review_path(second))
        with self.assertRaisesRegex(ValueError, "属于其他批次"):
            review_store.read_review(second)

    def test_frozen_runtime_errors_are_distinct_from_missing_batch(self):
        request = self.post_request("/api/batches/batch/export",
                                    {"destination": str(self.root / "out.zip"), "condition_duration": True})
        with patch.object(sys, "frozen", True, create=True):
            request._dispatch()
            status, data = request._json.call_args.args
            self.assertEqual(status, 400)
            self.assertIn("Python", data["error"])
            with patch.object(studio, "resolve_frozen_python", side_effect=FileNotFoundError("python.exe")):
                request._dispatch()
                status, data = request._json.call_args.args
                self.assertEqual(status, 500)
                self.assertIn("python.exe", data["error"])
            request.path = "/api/batches/missing/export"
            request._dispatch()
            self.assertEqual(request._json.call_args.args[0], 404)

    def test_whisper_removal_accepts_only_snapshot_file_links_to_its_own_blobs(self):
        spec = next(s for s in desktop_bootstrap.COMPONENTS if s.key == "whisper_small")
        self.enter(patch.object(desktop_bootstrap, "scan_assets", return_value=({}, [])))

        def link_snapshot(stack, link, target, junction):
            directory = target.is_dir()
            if not junction:
                try:
                    link.symlink_to(os.path.relpath(target, link.parent), target_is_directory=directory)
                    return
                except OSError as exc:
                    privileges = (errno.EPERM, errno.EACCES, errno.ENOTSUP)
                    if getattr(exc, "winerror", 0) != 1314 and exc.errno not in privileges:
                        raise
            # Model Windows junctions and hosts without symlink privileges. Only this entry is virtual.
            if directory:
                link.mkdir()
            else:
                link.touch()
            attrs = stat.FILE_ATTRIBUTE_REPARSE_POINT | (stat.FILE_ATTRIBUTE_DIRECTORY if directory else 0)
            info = SimpleNamespace(st_mode=stat.S_IFDIR if junction else stat.S_IFLNK, st_file_attributes=attrs)
            lstat, resolve = Path.lstat, Path.resolve
            stack.enter_context(patch.object(Path, "lstat", lambda path: info if path == link else lstat(path)))
            stack.enter_context(patch.object(Path, "resolve", lambda path, strict=False:
                                             target if path == link else resolve(path, strict=strict)))

        for kind in ("file", "directory", "junction", "other_repo"):
            with self.subTest(kind=kind), ExitStack() as stack:
                layout = desktop_bootstrap.InstallLayout(self.root / kind)
                cache = layout.resource / spec.relative_path
                repo = cache / ("models--" + spec.model_id.replace("/", "--"))
                blob = repo / "blobs" / "weights"
                foreign = cache / "models--other--whisper" / "blobs" / "weights"
                link = repo / "snapshots" / "revision" / "model.safetensors"
                for path in (blob, foreign, link):
                    path.parent.mkdir(parents=True, exist_ok=True)
                blob.write_bytes(b"x" * 65536)
                foreign.write_bytes(b"other model")
                target = foreign if kind == "other_repo" else blob if kind == "file" else blob.parent
                link_snapshot(stack, link, target, kind == "junction")
                if kind == "file":
                    result = desktop_bootstrap._remove_components(layout, {spec.key})
                    self.assertEqual(result["removed_keys"], [spec.key])
                    self.assertEqual(result["freed_mb"], round(65536 / 1048576, 2))
                    self.assertFalse(repo.exists())
                else:
                    with self.assertRaisesRegex(ValueError, "快照链接|符号链接|联接目录"):
                        desktop_bootstrap._remove_components(layout, {spec.key})
                    self.assertTrue(blob.is_file())
                self.assertEqual(foreign.read_bytes(), b"other model")

    def test_modelscope_requires_companion_files_and_publishes_only_complete_downloads(self):
        layout = desktop_bootstrap.InstallLayout(self.root)
        specs = {spec.key: spec for spec in desktop_bootstrap.COMPONENTS if spec.kind == "modelscope"}
        weights = b"x" * (1024 * 1024)
        config = {"configuration.json": b'{"model": {}}', "config.yaml": b"model: test\n"}
        tokens = {"tokens.json": b'["a", "b"]'}
        cmvn = {"am.mvn": b"<AddShift>"}

        def assert_ready(spec, folder, expected):
            self.assertEqual(desktop_bootstrap._component_ready(spec, folder), expected)
            self.assertEqual(desktop_bootstrap._component_quick_ready(spec, folder), expected)

        for key, extra in (("paraformer_model", {**cmvn, **tokens}), ("punc_model", tokens), ("vad_model", cmvn)):
            with self.subTest(model=key):
                spec = specs[key]
                folder = layout.resource / spec.relative_path
                folder.mkdir(parents=True)
                (folder / "model.pt").write_bytes(weights)
                assert_ready(spec, folder, False)
                companions = {**config, **extra}
                for name, data in companions.items():
                    (folder / name).write_bytes(data)
                assert_ready(spec, folder, True)
                for name, data in companions.items():
                    with self.subTest(invalid=name):
                        invalid = {"configuration.json": b"{", "tokens.json": b"null"}.get(name, b"")
                        (folder / name).write_bytes(invalid)
                        assert_ready(spec, folder, False)
                        (folder / name).write_bytes(data)

        spec = specs["vad_model"]
        destination = layout.resource / spec.relative_path
        (destination / "am.mvn").unlink()
        original = snapshot(destination)
        args = (layout.python, spec, destination, layout, self.root, Mock(), 0.5)

        def download(command, *_):
            staging = Path(command[-1])
            self.assertEqual(staging.parent, destination.parent)
            self.assertNotEqual(staging, destination)
            (staging / "model.pt").write_bytes(b"y" * len(weights))
            if mode == "interrupted":
                raise RuntimeError("download interrupted")
            if mode != "incomplete":
                for name, data in {**config, **cmvn}.items():
                    (staging / name).write_bytes(data)

        with patch.object(desktop_bootstrap, "_stream_process", side_effect=download):
            for mode in ("interrupted", "incomplete", "locked"):
                with self.subTest(mode=mode):
                    if mode == "locked":
                        with patch.object(Path, "replace", side_effect=PermissionError("publish locked")), \
                                self.assertRaisesRegex(PermissionError, "publish locked"):
                            desktop_bootstrap._download_modelscope(*args)
                    else:
                        with self.assertRaisesRegex(RuntimeError, "download interrupted|下载不完整"):
                            desktop_bootstrap._download_modelscope(*args)
                    self.assertEqual(snapshot(destination), original)
                    self.assertFalse(list(destination.parent.glob(".*")))
            mode = "complete"
            desktop_bootstrap._download_modelscope(*args)
        assert_ready(spec, destination, True)
        self.assertEqual((destination / "model.pt").read_bytes(), b"y" * len(weights))
        self.assertFalse(list(destination.parent.glob(".*")))

    def test_vulkan_runtime_needs_the_complete_ggml_family(self):
        spec = next(s for s in desktop_bootstrap.COMPONENTS if s.key == "whisper_vulkan_runtime")
        libraries = ("ggml.dll", "ggml-base.dll", "ggml-cpu-x64.dll")
        for name in (spec.check_file, "whisper-cli.exe", "whisper.dll", "ggml-vulkan.dll", *libraries):
            (self.root / name).write_bytes(b"MZ")
        self.assertTrue(desktop_bootstrap._component_ready(spec, self.root))
        for name in libraries:
            with self.subTest(missing=name):
                (self.root / name).unlink()
                self.assertFalse(desktop_bootstrap._component_ready(spec, self.root))
                (self.root / name).write_bytes(b"MZ")

    def test_full_scan_requires_onnx_cuda_and_prefers_a_ready_runtime(self):
        cpu = dict(runnable=True, torch=True, torchaudio=True, cuda_available=True,
                   candidate=str(self.root / "cpu.exe"), ort_providers=["CPUExecutionProvider"])
        gpu = dict(cpu, candidate=str(self.root / "gpu.exe"), ort_providers=["CUDAExecutionProvider"])
        assets = {s.key: self.root / s.key for s in desktop_bootstrap.COMPONENTS}
        with patch.multiple(desktop_bootstrap,
                            inspect_python_runtimes=Mock(side_effect=[[cpu], [cpu, gpu]]),
                            probe_modules=Mock(side_effect=lambda *_: {"onnxruntime": True}),
                            scan_assets=Mock(return_value=(assets, [])), inspect_local_tools=Mock(return_value={"missing": []}),
                            inspect_nvidia_environment=Mock(), inspect_installed_runtime=Mock(return_value={"mismatch": False})):
            missing = desktop_bootstrap.inspect_installation(self.root)
            self.assertFalse(missing["runtime_ready"])
            self.assertIn("onnxruntime", missing["missing_modules"])
            ready = desktop_bootstrap.inspect_installation(self.root)
            self.assertTrue(ready["runtime_ready"])
            self.assertEqual(ready["python"], Path(gpu["candidate"]))
            self.assertNotIn("onnxruntime", ready["missing_modules"])

    def test_cu128_install_and_switch_enforce_same_driver_boundary(self):
        gpu = dict(name="RTX 5090", is_blackwell=True, major=12, minor=0, compute_cap="12.0")
        with patch.object(runtime_profile, "_query_gpus", return_value=[dict(gpu, driver_version="569.99")]):
            info = runtime_profile.detect_nvidia_gpus()
        with self.assertRaisesRegex(RuntimeError, r"570\.00") as install:
            desktop_bootstrap._checked_install_profile("cu128", info)
        compat = {"recommended_profile": "cu118", "nvidia": info}
        with patch.object(studio, "inspect_installed_runtime", return_value=compat), \
                patch.object(self.backend, "_background_task", synchronous), \
                patch.object(desktop_bootstrap, "stage_and_switch_runtime") as migrate:
            with self.assertRaises(RuntimeError) as switch:
                self.backend.switch_runtime({"target_profile": "cu128"})
            self.assertEqual(str(switch.exception), str(install.exception))
            migrate.assert_not_called()
        with patch.object(runtime_profile, "_query_gpus", return_value=[dict(gpu, driver_version="570.00")]):
            self.assertEqual(desktop_bootstrap._checked_install_profile("cu128", runtime_profile.detect_nvidia_gpus()),
                             "cu128")

    def test_partial_export_aligns_original_slots_and_blocks_ambiguous_manual_text(self):
        pcm(self.batch / self.rows[1]["audio_file"], seconds=8)
        self.rows[1].update(end=self.rows[1]["start"] + 8)
        self.save_manifest()
        manifest = read_json(self.manifest)
        archive = self.root / "partial.zip"
        self.enter(patch.dict(sys.modules, {"launcher.corpus_curation": None}))
        self.enter(patch.object(acoustic_qc, "evaluate_clip_acoustics", return_value={"quality_grade": "Review"}))
        # Trimming leaves only 0.20 s of the first slot. The surviving audio still belongs to slot two.
        for text in ("好 ;; 我来处理", "好\n我来处理"):
            with self.subTest(text=text):
                item = review(1, "partial", partial_intervals=[[.7, 1.2]], partial_text=text,
                              boundary_adjust={"left_delta": .5, "right_delta": 0})
                review_export.export_review_zip(self.batch, manifest, {"1": item}, archive)
                with zipfile.ZipFile(archive) as z:
                    clip, = json.loads(z.read("dataset_report.json"))["clips"]
                    self.assertEqual(clip["text"], "我来处理")
                    self.assertEqual(z.read(Path(clip["path"]).with_suffix(".txt").as_posix()).decode(), "我来处理")
                    with wave.open(io.BytesIO(z.read(clip["path"])), "rb") as wav:
                        self.assertAlmostEqual(wav.getnframes() / wav.getframerate(), 1.8, places=3)

        mismatch = review(2, "partial", partial_intervals=[[2, 3], [5, 6]], partial_text="第一句 ;; 第二句")
        for fmt in ("standard", "fish_speech"):
            with self.subTest(export_format=fmt), self.assertRaisesRegex(
                    ValueError, r"第 2 段.*手工台词分段数（2）.*保留段数（3）不一致"):
                review_export.export_review_zip(self.batch, manifest, {"2": mismatch}, archive, export_format=fmt)

    def test_legacy_remaining_srt_cosyvoice_and_zero_output_preserve_zip(self):
        self.rows[0].update(accepted=False, speaker_kind="remaining")
        self.rows[0]["diagnostics"]["remaining_sentence_export"] = True
        # Reverse the episode timeline across speakers to catch per-role SRT offsets.
        self.rows[0].update(start=8, end=11, source_media="episode.mp4")
        self.rows[1].update(start=1, end=4, source_media="episode.mp4")
        self.save_manifest()
        manifest = read_json(self.manifest)
        reviews = {"1": review(1), "2": review(2)}
        archive = self.root / "export.zip"
        self.enter(patch.dict(sys.modules, {"launcher.corpus_curation": None}))
        # Different speakers must keep separate waveforms, with both cues before the long third line.
        tail = dict(self.rows[1], audio_file="Bob/001_ep/audio/3.wav", start=15, end=20, text="末句")
        pcm(self.batch / tail["audio_file"], seconds=5)
        with patch.object(acoustic_qc, "evaluate_clip_acoustics", return_value={"quality_grade": "Review"}):
            count = review_export.export_review_zip(
                self.batch, dict(manifest, sentences=[*self.rows, tail]), {**reviews, "3": review(3)}, archive,
                export_format="cleaned_srt", condition_duration=True, min_duration=4, fade_ms=0,
            )
        self.assertEqual(count, 3)
        with zipfile.ZipFile(archive) as z:
            clips = {clip["text"]: clip["path"] for clip in json.loads(z.read("dataset_report.json"))["clips"]}
            for row in self.rows:
                with wave.open(io.BytesIO(z.read(clips[row["text"]])), "rb") as out, \
                        wave.open(str(self.batch / row["audio_file"]), "rb") as source:
                    self.assertEqual(out.readframes(out.getnframes()), source.readframes(source.getnframes()))
            srt = z.read("cleaned_verified.srt").decode()
            self.assertIn("00:00:01,000 --> 00:00:04,000\n台词2", srt)
            self.assertIn("00:00:08,000 --> 00:00:11,000\n台词1", srt)
            self.assertIn("00:00:15,000 --> 00:00:20,000\n末句", srt)
            self.assertLess(srt.index("台词2"), srt.index("台词1"))
            self.assertLess(srt.index("台词1"), srt.index("末句"))
        review_export.export_review_zip(self.batch, manifest, reviews, archive,
                                        export_format="cosyvoice2", speaker="New Voice")
        with zipfile.ZipFile(archive) as z:
            self.assertEqual(z.read("utt2spk").decode().splitlines(),
                             ["New_Voice_000001 New_Voice", "New_Voice_000002 New_Voice"])
            self.assertEqual(z.read("spk2utt").decode().split(), ["New_Voice", "New_Voice_000001", "New_Voice_000002"])
        prior = archive.read_bytes()
        with self.assertRaisesRegex(ValueError, "筛选后没有"):
            review_export.export_review_zip(self.batch, manifest, reviews, archive, min_quality_grade="Gold")
        self.assertEqual(archive.read_bytes(), prior)
        clip = self.batch / self.rows[0]["audio_file"]
        clip.with_suffix(".txt").write_bytes("第一行\n\n 第二行 \n".encode())
        self.assertEqual(corpus_worker.audio_sidecar_text(clip), "第一行 第二行")

    def test_video_export_splits_long_speech_but_keeps_separate_short_scenes(self):
        archive = self.root / "paired.zip"
        source = self.batch / "episode.mp4"
        source.touch()
        rows = []
        for index, (start, duration, text) in enumerate(((1, 1.5, "前"), (15, 1.5, "后"), (30, 11, "甲乙")), 1):
            audio = pcm(self.batch / f"{index}.wav", duration, level=1000 * index)
            rows.append(dict(self.rows[0], audio_file=audio.name, start=start, end=start + duration,
                             text=text, source_media=str(source)))
        rows[-1]["word_timestamps"] = [dict(text="甲", start=30, end=35, timing_estimated=False),
                                       dict(text="乙", start=36, end=41, timing_estimated=False)]

        def render(video, output, start, end, **kwargs):
            self.assertEqual(video, source)
            write_json(output, [start, end])

        with patch.dict(sys.modules, {"launcher.corpus_curation": None,
                                      "extractor.audio": SimpleNamespace(write_video_clip=render)}), \
                patch.object(acoustic_qc, "evaluate_clip_acoustics", return_value={"quality_grade": "Review"}):
            review_export.export_review_zip(
                self.batch, {"sentences": rows}, {str(i): review(i) for i in (1, 2, 3)}, archive,
                condition_duration=True, min_duration=3, max_duration=10, export_video_clips=True, pad_ms=120)
        with zipfile.ZipFile(archive) as z:
            report = json.loads(z.read("dataset_report.json"))
            self.assertEqual(report["pad_ms"], 0.0)
            self.assertIs(report["pad_disabled_for_video"], True)
            self.assertEqual([c["text"] for c in report["clips"]], ["前", "后", "甲", "乙"])
            windows = []
            for clip in report["clips"]:
                start, end = json.loads(z.read(f"video/{Path(clip['path']).stem}.mp4"))
                with wave.open(io.BytesIO(z.read(clip["path"])), "rb") as wav:
                    self.assertEqual(wav.getnframes() / wav.getframerate(), end - start)
                windows.append((start, end))
            self.assertEqual(windows, [(1, 2.5), (15, 16.5), (30, 35.5), (35.5, 41)])

    def test_conditioned_export_keeps_excised_audio_but_propagates_video_render_errors(self):
        source = self.root / "episode.mp4"
        source.touch()
        for row in self.rows:
            row["source_media"] = str(source)
        self.save_manifest()
        result = self.backend.excise_segment_intervals("batch", {"ordinal": 1, "intervals": [[1, 2]]})
        manifest = read_json(self.manifest)
        reviews = {"1": dict(result["detail"]["reviews"]["1"], revised_text="剪后"), "2": review(2)}
        archive = self.root / "edited.zip"
        stats = {}

        def export():
            return review_export.export_review_zip(self.batch, manifest, reviews, archive, stats=stats,
                                                   condition_duration=True, export_video_clips=True)

        render = Mock(side_effect=lambda video, output, *args, **kw: output.write_bytes(b"paired"))
        with patch.dict(sys.modules, {"launcher.corpus_curation": None,
                                      "extractor.audio": SimpleNamespace(write_video_clip=render)}), \
                patch.object(acoustic_qc, "evaluate_clip_acoustics", return_value={"quality_grade": "Review"}):
            self.assertEqual(export(), 2)
            self.assertEqual(stats["exported_video_count"], 1)
            render.assert_called_once()
            render.side_effect = RuntimeError("视频裁剪失败")
            with self.assertRaisesRegex(RuntimeError, "视频裁剪失败"):
                export()
        with zipfile.ZipFile(archive) as z:
            clips = {c["ordinal"]: c["path"] for c in json.loads(z.read("dataset_report.json"))["clips"]}
            with wave.open(io.BytesIO(z.read(clips[1])), "rb") as wav:
                self.assertAlmostEqual(wav.getnframes() / wav.getframerate(), 2, delta=.001)
            self.assertNotIn(f"video/{Path(clips[1]).stem}.mp4", z.namelist())
            self.assertEqual(z.read(f"video/{Path(clips[2]).stem}.mp4"), b"paired")

    def test_loose_wav_srt_sequences_clips_and_drops_stale_partial_stt(self):
        loose = self.batch.with_name("loose")
        for i in (1, 2):
            pcm(loose / f"{i}.wav", level=1200 * i).with_suffix(".txt").write_text(f"原稿{i}", encoding="utf-8")
        partial = review(1, "partial", partial_intervals=[[0, .49]], partial_stt_auto=True,
                         partial_text="过期自动稿", partial_texts=[dict(start=.49, end=3, text="过期分段稿")])
        partial["stt_edit_sig"] = studio._stt_edit_signature(partial)
        partial["partial_intervals"] = [[0, .5]]
        archive = self.root / "loose.zip"
        with patch.dict(sys.modules, {"launcher.corpus_curation": None}), \
                patch.object(audio_export, "write_clip", audio_export.native_clip), \
                patch.object(acoustic_qc, "evaluate_clip_acoustics", return_value={"quality_grade": "Review"}):
            review_export.export_review_zip(loose, corpus_worker.wav_batch_manifest(loose),
                                            {"1": partial, "2": review(2)}, archive, export_format="cleaned_srt")
        with zipfile.ZipFile(archive) as z:
            self.assertEqual(z.read("cleaned_verified.srt").decode(),
                             "1\n00:00:00,000 --> 00:00:02,500\n原稿1\n\n2\n00:00:02,700 --> 00:00:05,700\n原稿2\n")
            clips = json.loads(z.read("dataset_report.json"))["clips"]
            self.assertEqual([clip["text"] for clip in clips], ["原稿1", "原稿2"])

    def test_cleaned_srt_and_audio_drop_only_the_low_quality_tail_after_duration_split(self):
        row = dict(self.rows[0], start=30, end=41, text="甲乙", source_media="episode.mp4",
                   diagnostics={"acoustic_qc": {"quality_grade": "Gold"}},
                   word_timestamps=[dict(text="甲", start=30, end=35, timing_estimated=False),
                                    dict(text="乙", start=36, end=41, timing_estimated=False)])
        frames = round(5.5 * 16000)
        head = struct.pack("<h", 1600) * frames
        tail = struct.pack("<h", -1600) * frames
        with wave.open(str(self.batch / row["audio_file"]), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(head + tail)

        def measure(samples, rate, **kwargs):
            return {"quality_grade": "Gold" if samples[0] > 0 else "Review"}

        archive = self.root / "filtered.zip"
        with patch.dict(sys.modules, {"launcher.corpus_curation": None}), \
                patch.object(acoustic_qc, "evaluate_clip_acoustics", side_effect=measure):
            review_export.export_review_zip(self.batch, {"sentences": [row]}, {"1": review(1)}, archive,
                                            export_format="cleaned_srt", condition_duration=True, max_duration=10,
                                            min_quality_grade="Silver", fade_ms=0)
        with zipfile.ZipFile(archive) as z:
            report = json.loads(z.read("dataset_report.json"))
            self.assertEqual(report["conditioning"]["split_count"], 1)
            self.assertEqual(report["skipped_quality"], [1])
            clip, = report["clips"]
            self.assertEqual(clip["text"], "甲")
            self.assertEqual([name for name in z.namelist() if name.endswith(".wav")], [clip["path"]])
            with wave.open(io.BytesIO(z.read(clip["path"])), "rb") as audio:
                self.assertEqual(audio.readframes(audio.getnframes()), head)
            self.assertEqual(z.read("cleaned_verified.srt").decode(), "1\n00:00:30,000 --> 00:00:35,500\n甲\n")

    def test_cleaned_srt_sequences_loose_wavs_after_a_split(self):
        loose = self.batch.with_name("loose")
        pcm(loose / "1.wav")
        pcm(loose / "2.wav", level=3200)
        detail = self.backend.split_segment("loose", {"ordinal": 1, "split_time": 1})["detail"]
        reviews = {str(seg["ordinal"]): dict(ordinal=seg["ordinal"], filename=seg["filename"],
                                             label="correct", revised_text=text)
                   for seg, text in zip(detail["segments"], ("前半", "后半", "另一条"))}
        archive = self.root / "split.zip"
        with patch.dict(sys.modules, {"launcher.corpus_curation": None}), \
                patch.object(acoustic_qc, "evaluate_clip_acoustics", return_value={"quality_grade": "Review"}):
            review_export.export_review_zip(loose, detail["manifest"], reviews, archive, export_format="cleaned_srt")
        with zipfile.ZipFile(archive) as z:
            self.assertEqual(z.read("cleaned_verified.srt").decode(),
                             "1\n00:00:00,000 --> 00:00:01,000\n前半\n\n"
                             "2\n00:00:01,200 --> 00:00:03,200\n后半\n\n"
                             "3\n00:00:03,400 --> 00:00:06,400\n另一条\n")

    def test_cleaned_srt_keeps_overlapping_dialogue_and_ignores_blank_cues(self):
        records = [dict(episode=1, source_media="episode.mp4", source_start=a, source_end=b, text=text, speaker=speaker)
                   for a, b, text, speaker in ((2, 3, "插话", "Bob"), (1, 5, "发言", "Alice"), (4, 6, "  ", "Bob"))]
        sink = Mock()
        review_export._write_framework_manifests(sink, records, "target", "cleaned_srt")
        sink.writestr.assert_called_once_with(
            "cleaned_verified.srt", "1\n00:00:01,000 --> 00:00:05,000\n发言\n\n2\n00:00:02,000 --> 00:00:03,000\n插话\n")

    def _merge_with_cpu_master(self, batches, archive, *, after_master=None, **options):
        from launcher import corpus_curation

        def master(source, destination, **kwargs):
            shutil.copyfile(source, destination)
            if after_master is not None:
                after_master(source, destination)
            return {"output_lufs": kwargs["target_lufs"], "target_reached": True}

        with patch.object(dataset_merger, "master_loudness", side_effect=master), \
                patch.object(acoustic_qc, "evaluate_clip_acoustics", return_value={"quality_grade": "Gold"}), \
                patch.multiple(corpus_curation, load_acoustic_tools=Mock(), acoustic_dimensions=Mock(return_value={}),
                               write_curation=Mock(return_value={})):
            return dataset_merger.merge_datasets(batches, archive, **options)

    def test_merge_requires_human_confirmation_for_minor_label_and_minor_kind(self):
        self.rows[0]["speaker_label"] = "_minor_speakers"
        manifest = dict(batch_id="batch", sentences=self.rows, speakers=[dict(speaker_label="Bob", kind="minor")])
        labels = ["_minor_speakers", "Bob"]
        reviews = {"2": review(2, auto_trusted=True)}
        summary = corpus_worker.summarize_batch_speakers(self.batch, manifest, reviews)
        self.assertEqual(summary["exportable_count"], 0)
        speakers = {s["speaker_label"]: s for s in summary["speakers"]}
        for label in labels:
            with self.subTest(label=label):
                self.assertEqual(speakers[label]["accepted_count"], 1)
                self.assertIs(speakers[label]["trust_main_fallback"], False)
                self.assertEqual(speakers[label]["exportable_count"], 0)
                with self.assertRaisesRegex(ValueError, "不支持自动信任"):
                    corpus_worker.resolve_batch_merge_reviews(self.batch, manifest, reviews, [label])

        confirmed = {"1": review(1), "2": review(2)}
        effective, selected, trusted = corpus_worker.resolve_batch_merge_reviews(
            self.batch, manifest, confirmed, labels)
        self.assertEqual((selected, trusted), (labels, []))
        self.assertEqual(effective, {k: dict(item, human_reviewed=True) for k, item in confirmed.items()})
        archive = self.root / "confirmed.zip"
        self._merge_with_cpu_master([(self.batch, manifest, effective)], archive)
        with zipfile.ZipFile(archive) as z:
            clips = json.loads(z.read("dataset_report.json"))["clips"]
            self.assertEqual([c["text"] for c in clips], ["台词1", "台词2"])
            for clip in clips:
                self.assertIn(clip["path"], z.namelist())

    def test_gold_merge_skips_filtered_batch_and_publishes_later_clips(self):
        other = self.batch.with_name("B")
        gold = dict(self.rows[0], text="乙批台词", diagnostics={"acoustic_qc": {"quality_grade": "Gold"}})
        pcm(other / gold["audio_file"])
        invalid = review(2, boundary_adjust={"left_delta": -.5, "right_delta": 0})
        batches = [(self.batch, read_json(self.manifest), {"1": review(1), "2": invalid}),
                   (other, {"batch_id": other.name, "sentences": [gold]}, {"1": review(1)})]
        archive = self.root / "gold.zip"

        with patch.object(dataset_merger, "ThreadPoolExecutor") as pool:
            result = self._merge_with_cpu_master(batches, archive, min_quality_grade="Gold")
        pool.assert_not_called()
        with zipfile.ZipFile(archive) as z:
            report = json.loads(z.read("dataset_report.json"))
            self.assertEqual([(b["batch_id"], b["selected"]) for b in report["batches"]], [("batch", 0), ("B", 1)])
            self.assertEqual(report["batches"][0]["skipped_quality"], [1])
            error = report["batches"][0]["skipped_boundary"]["2"]
            self.assertIn("缺少母带", error)
            self.assertEqual(report["skipped_boundary"], [{"batch_id": "batch", "ordinal": 2, "error": error}])
            self.assertEqual(result["skipped_boundary"], report["skipped_boundary"])
            clip, = report["clips"]
            self.assertEqual((clip["batch_id"], clip["text"], clip["quality_grade"]), ("B", "乙批台词", "Gold"))
            self.assertIn(clip["path"], z.namelist())

    def test_parallel_merge_matches_serial_order_and_only_deduplicates_passing_clips(self):
        from concurrent.futures import ThreadPoolExecutor
        import soundfile as sf

        batches = []
        for name, levels in (("A", (1000, 2000, 3000, 1000, 3000)), ("B", (3000, 4000, 1000))):
            batch = self.batch.with_name(name)
            rows, reviews = [], {}
            for i, level in enumerate(levels, 1):
                audio = pcm(batch / f"{i}.wav", seconds=1, level=level)
                if i in (4, 5):
                    # Distinct input PCM becomes identical only after the review export converts to PCM16.
                    samples, rate = sf.read(str(audio))
                    sf.write(str(audio), samples, rate, subtype="PCM_24")
                rows.append(dict(audio_file=audio.name, accepted=True, start=0, end=1, text=f"{name}{i}",
                                 language="zh", diagnostics={"acoustic_qc": {"quality_grade": "Gold"}}))
                reviews[str(i)] = review(i)
            batches.append((batch, {"sentences": rows}, reviews))

        def quality(row, audio, **kwargs):
            return {"quality_grade": "Review" if row["text"] == "A3" else "Gold"}

        second_done = threading.Event()
        mastered = []

        def finish(source, destination):
            if source.name == "1.wav":
                self.assertTrue(second_done.wait(5), "第二句未能与第一句并发处理")
            mastered.append((source.name, destination))
            if source.name == "2.wav":
                second_done.set()

        folder, serial = self.root / "parallel", self.root / "serial.zip"
        with patch.object(dataset_merger, "_quality", side_effect=quality), \
                patch.object(dataset_merger, "export_review_zip", wraps=review_export.export_review_zip) as export:
            result = self._merge_with_cpu_master(batches, folder, output_mode="folder", min_quality_grade="Gold",
                                                 after_master=finish)
            self.assertEqual([call.kwargs["output_mode"] for call in export.call_args_list], ["folder", "folder"])
            with patch.object(dataset_merger, "ThreadPoolExecutor", lambda max_workers: ThreadPoolExecutor(1)):
                baseline = self._merge_with_cpu_master(batches, serial, min_quality_grade="Gold")
        self.assertEqual(result, baseline)
        with zipfile.ZipFile(serial) as archive:
            self.assertEqual(snapshot(folder), {name: archive.read(name) for name in archive.namelist()})
        self.assertCountEqual([name for name, _ in mastered], ["1.wav", "2.wav", "3.wav", "5.wav", "2.wav"])
        self.assertEqual(len({path for _, path in mastered}), len(mastered))
        report = read_json(folder / "dataset_report.json")
        self.assertEqual([(c["text"], c["path"]) for c in report["clips"]],
                         [(text, f"audio/{i:06d}.wav") for i, text in enumerate(("A1", "A2", "A5", "B2"), 1)])
        self.assertEqual(report["duplicate_clips"], [{"batch_id": name, "ordinal": i}
                                                    for name, i in (("A", 4), ("B", 1), ("B", 3))])
        self.assertEqual(report["skipped_quality"], [
            dict(batch_id="A", ordinal=3, quality_grade="Review", reason="post_mastering_quality")])
        self.assertEqual(report["batches"][0]["skipped_quality"], [3])

    def test_parallel_merge_failure_preserves_destination_and_cleans_temporary_audio(self):
        archive = self.root / "existing.zip"
        archive.write_bytes(b"previous")
        batches = [(self.batch, read_json(self.manifest), {"1": review(1), "2": review(2)})]
        scratch = []

        def fail_second(source, destination):
            if source.name == "2.wav":
                scratch.append(destination.parent)
                raise RuntimeError("第二句响度标准化失败")

        with self.assertRaisesRegex(RuntimeError, "第二句响度标准化失败"):
            self._merge_with_cpu_master(batches, archive, after_master=fail_second, temp_root=self.root)
        self.assertEqual(archive.read_bytes(), b"previous")
        directory, = scratch
        self.assertEqual(directory.parent, self.root)
        self.assertFalse(directory.exists())


class ExportTests(Workspace):
    def test_mastering_reports_the_faded_and_padded_pcm(self):
        source = pcm(self.root / "source.wav", seconds=1)
        dest = self.root / "master.wav"

        def loudnorm(command, **kwargs):
            audio = Path(command[command.index("-i") + 1])
            if audio == dest:
                with wave.open(str(dest), "rb") as delivered:
                    self.assertEqual(delivered.getnframes(), 16000 + 2 * 160)
                    self.assertEqual(delivered.readframes(161), b"\0" * 322)
                    self.assertNotEqual(delivered.readframes(160), b"\0" * 320)
                report = dict(input_i=-24.2, input_tp=-2.7)
            else:
                report = dict(input_i=-30., input_tp=-8., input_lra=3., input_thresh=-40., target_offset=0.)
                if command[-1] == str(dest):
                    shutil.copyfile(source, dest)
                    report.update(output_i=-23., output_tp=-1.5, normalization_type="linear")
            return SimpleNamespace(returncode=0, stderr=json.dumps(report))

        with patch.object(dataset_merger.subprocess, "run", side_effect=loudnorm):
            audit = dataset_merger.master_loudness(source, dest, fade_ms=10, pad_ms=10)
        self.assertEqual((audit["input_lufs"], audit["output_lufs"], audit["true_peak_dbtp"]), (-30., -24.2, -2.7))

    def test_golden_prompt_requires_human_review_even_when_acoustics_pass(self):
        row = dict(valid_text=True, label="correct", text="台词", source_span=[0., 4.], duration_seconds=4.,
                   word_timestamps=[dict(text="台词", start=0., end=4., timing_estimated=False)],
                   quality_grade="Gold", acoustic_qc=dict(snr_db=32., clipping_ratio=0.),
                   speaker_confidence=.95, confidence_scope="episode", confidence_method="cosine",
                   curation_features=dict(longest_internal_pause_seconds=.1, f0_median_hz=180., f0_range_hz=50.,
                                          syllables_per_second=3., rms_db=-22., spectral_tilt_db=-6.))
        result = golden_prompts.select_golden([dict(row, human_reviewed=v) for v in (False, True)], [[0.] * 5] * 2)
        self.assertEqual(result["golden"], [1])
        self.assertEqual(result["golden_audit"][0]["reasons"], ["not_reviewed_complete_sentence"])

    def test_duration_conditioning_respects_words_empty_labels_and_short_tail(self):
        def item(i, text, duration, row=None):
            return dict(ordinal=i, audio=pcm(self.root / f"{i}.wav", duration), row=row or {},
                        text=text, duration=duration, language="zh", keep=(0, duration))

        words = [dict(text="甲", start=.1, end=5, timing_estimated=False),
                 dict(text="乙", start=5.5, end=10, timing_estimated=False)]
        items = [item(1, "前", 1), item(2, "", 1), item(3, "后", 1), item(4, "句", 1.75),
                 item(5, "甲乙", 10.25, {"word_timestamps": words}), item(6, "不可乱切", 11),
                 item(7, "", 10.25)]
        # A quiet valley near 10 s used to leave a discarded <0.5 s tail.
        # Give the last quarter-second distinct PCM so padding cannot hide a loss.
        rate = 16000
        samples = b"\x08\x07" * int(9.8 * rate) + b"\0\0" * int(.2 * rate) + b"\x00\x10" * (rate // 4)
        with wave.open(str(items[-1]["audio"]), "wb") as out:
            out.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            out.writeframes(samples)
        with patch.object(acoustic_qc, "evaluate_clip_acoustics", return_value={"quality_grade": "Silver"}) as measure:
            result, stats = review_export._condition_duration_items(items, self.root, 3, 10)
        self.assertEqual([r["text"] for r in result], ["前", "", "后 句", "甲", "乙", "不可乱切", "", ""])
        self.assertEqual([r["duration"] for r in result[:6]], [1, 1, 3, 5.25, 5, 11])
        self.assertEqual([stats[k] for k in ("concat_count", "split_count", "unsplit_no_word_timing")], [1, 2, 1])
        self.assertEqual(result[5]["audio"], items[5]["audio"])
        pieces = []
        for part in result[6:]:
            with wave.open(str(part["audio"]), "rb") as stream:
                pieces.append(stream.readframes(stream.getnframes()))
        self.assertEqual(b"".join(pieces), samples)
        self.assertEqual(result[3]["keep"], (0, 5.25))
        self.assertEqual(result[4]["keep"], (5.25, 10.25))
        # Manual cropping intentionally retains the 0.75 speaker confidence floor.
        self.assertEqual(measure.call_args.kwargs["speaker_score"], .75)
        self.assertEqual(measure.call_args.kwargs["window_min"], .65)

    def test_patch_member_is_verified_on_disk_before_publication(self):
        staged = self.root / "files"
        staged.mkdir()
        dest = staged / "main.py"
        dest.write_bytes(b"prior")
        data = b"valid"
        delta = updater.FileDelta(dest.name, hashlib.sha256(data).hexdigest(), len(data), "", in_patch=True)
        with zipfile.ZipFile(self.root / "patch.zip", "w") as archive:
            archive.writestr(dest.name, data)

        # The ZIP member is valid. Corrupt only the flushed temporary file.
        def corrupt(fd):
            part, = staged.glob("*.part")
            self.assertEqual(part.read_bytes(), data)
            os.write(fd, b"!")

        with patch.object(updater, "_download_verified"), patch.object(os, "fsync", corrupt), \
                self.assertRaises(updater._ChecksumMismatchError):
            updater._stage_from_patch_archive({"url": "offline", "sha256": "a" * 64}, [delta],
                                              self.root, staged, Mock(), Mock())
        self.assertEqual(snapshot(staged), {dest.name: b"prior"})

    def test_offline_bundle_checks_probed_python_cuda_and_required_modules(self):
        spec = importlib.util.spec_from_file_location("_offline_bundle", ROOT / "scripts" / "package_offline_bundle.py")
        bundle = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {spec.name: bundle}), patch.object(sys, "path", sys.path[:]):
            spec.loader.exec_module(bundle)

        python = self.root / "resource" / "python" / "python.exe"
        python.parent.mkdir(parents=True)
        python.write_bytes(b"stub")
        profile = bundle.PROFILE_CU118
        modules = list(bundle.PROFILES[profile].module_packages)
        ready = dict(version="3.9.13", modules=modules, errors={}, torch_version="2.0.0+cu118", cuda_build="11.8",
                     ort_providers=["CUDAExecutionProvider"])
        for reason, probe in (
            ("torch", dict(version="3.9.13", modules=[], errors={"torch": "missing", "torchaudio": "missing"})),
            ("CPU", dict(ready, torch_version="2.0.0+cpu", cuda_build=None)),
            ("faster_whisper", dict(ready, modules=[m for m in modules if m != "faster_whisper"])),
            (r"3\.11\.9", dict(ready, version="3.11.9")),
        ):
            with self.subTest(reason=reason), patch.object(bundle, "_probe_runtime", return_value=probe):
                with self.assertRaisesRegex(ValueError, reason):
                    bundle.resolve_runtime(self.root, profile=profile)
        with patch.object(bundle, "_probe_runtime", return_value=ready) as probe:
            self.assertEqual(bundle.resolve_runtime(self.root), bundle.RuntimeSource(profile, python.parent, None))
            probe.assert_called_once_with(python, [])

        profile = bundle.PROFILE_CU128
        ready = dict(ready, version="3.11.9", modules=list(bundle.PROFILES[profile].module_packages),
                     torch_version="2.7.1+cu128", cuda_build="12.8", arch_list=["sm_120"])
        for reason, mismatch in (
            (r"12\.6", dict(cuda_build="12.6", torch_version="2.7.1+cu126")),
            ("sm_120", dict(arch_list=["sm_90"])),
            ("CUDAExecutionProvider", dict(ort_providers=["CPUExecutionProvider"])),
        ):
            with self.subTest(reason=reason), patch.object(bundle, "_probe_runtime", return_value={**ready, **mismatch}):
                with self.assertRaisesRegex(ValueError, reason):
                    bundle.resolve_runtime(self.root, profile=profile)
        with patch.object(bundle, "_probe_runtime", return_value=ready):
            self.assertEqual(bundle.resolve_runtime(self.root, profile=profile),
                             bundle.RuntimeSource(profile, python.parent, None))

        # Exercise the actual embedded probe. A build machine without an NVIDIA device reports no live arches.
        flags = Mock(return_value="sm_89 sm_120")
        modules = {name: SimpleNamespace() for name in ready["modules"]}
        modules["torch"] = SimpleNamespace(
            __version__=ready["torch_version"], version=SimpleNamespace(cuda=ready["cuda_build"]),
            cuda=SimpleNamespace(get_arch_list=lambda: []), _C=SimpleNamespace(_cuda_getArchFlags=flags),
        )
        modules["onnxruntime"] = SimpleNamespace(get_available_providers=lambda: ready["ort_providers"])

        def run_probe(command, **kwargs):
            index = command.index("-c") + 1
            output = io.StringIO()
            with patch.object(sys, "argv", ["-c", *command[index + 1:]]), patch.object(sys, "path", sys.path[:]), \
                    patch("platform.python_version", return_value=ready["version"]), \
                    patch.object(importlib, "import_module", side_effect=modules.__getitem__):
                exec(command[index], {"print": output.write})
            return SimpleNamespace(returncode=0, stdout=output.getvalue())

        with patch.object(bundle.subprocess, "run", side_effect=run_probe):
            self.assertEqual(bundle.resolve_runtime(self.root, profile=profile),
                             bundle.RuntimeSource(profile, python.parent, None))
            flags.assert_called_once_with()
            flags.return_value = "sm_89"
            with self.assertRaisesRegex(ValueError, "sm_120"):
                bundle.resolve_runtime(self.root, profile=profile)

    def test_native_close_defers_js_and_retries_after_a_failed_flush(self):
        from launcher import studio_window

        window = MagicMock()
        window.events.loaded.is_set.return_value = True
        window.events.closed.is_set.return_value = False
        closing = window.events.closing
        studio_window._bind_close_flush(window, threading.Event())
        on_closing = closing.__iadd__.call_args.args[0]
        finish = window.expose.call_args.args[0]
        # Drive the worker explicitly, without WebView2, real threads or timeout sleeps.
        with patch.object(studio_window, "threading") as threads:
            for ok in (None, False, True):
                threads.reset_mock()
                window.evaluate_js.reset_mock()
                self.assertIs(on_closing(), False)
                self.assertIs(on_closing(), False)
                threads.Thread.return_value.start.assert_called_once_with()
                window.evaluate_js.assert_not_called()
                job = threads.Thread.call_args.kwargs
                token, done = job["args"]
                done.wait.return_value = ok is not None
                if ok is None:
                    window.evaluate_js.return_value = True
                    with self.assertLogs(studio_window.__name__, level="WARNING"):
                        job["target"](*job["args"])
                    done.set.assert_not_called()
                else:
                    window.evaluate_js.side_effect = lambda js: finish(token, ok) or True
                    job["target"](*job["args"])
                    done.set.assert_called_once_with()
                self.assertIn(f"__veStartCloseFlush({json.dumps(token)})", window.evaluate_js.call_args.args[0])
                done.wait.assert_called_once_with(timeout=15.0)
                if ok is not True:
                    window.destroy.assert_not_called()
        window.destroy.assert_called_once_with()
        self.assertIsNone(on_closing())

    def test_generated_full_archive_is_verified_before_atomic_tool_replacement(self):
        spec = importlib.util.spec_from_file_location("generate_update_manifest", ROOT / "scripts" / "generate_update_manifest.py")
        generator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(generator)

        relative, content = "tools/ffmpeg.exe", b"new ffmpeg"
        live = self.root / "resource" / relative
        live.parent.mkdir(parents=True)
        live.write_bytes(b"old ffmpeg")
        module = "launcher/studio_backend.py"
        required = self.root / "resource" / module
        required.parent.mkdir(parents=True)
        required.write_bytes(b"installed")
        program = self.root / "resource/program_manifest.json"
        # This local requirement is absent from the repair download.
        live.with_name("ffprobe.exe").write_bytes(b"installed probe")
        installed = {"sha256": "a" * 64, "files": [module, relative, "tools/ffprobe.exe"]}
        write_json(program, installed)
        full, delta = self.root / "VoiceExtractor_resources.zip", self.root / "VoiceExtractor_patch.zip"
        with zipfile.ZipFile(full, "w") as package, zipfile.ZipFile(delta, "w"):
            package.writestr(relative, content)
            package.writestr(module, required.read_bytes())
        exe = self.root / "VoiceExtractor.exe"
        exe.write_bytes(b"shell")
        with patch.object(generator, "git_tracked_set", return_value={module}), \
                patch.object(generator, "current_git_commit", return_value="offline"):
            manifest = generator.generate(release_tag="test", resources_zip=full, patch_zip=delta, exe_file=exe,
                                          output_manifest=self.root / "update.json", dist_manifest=self.root / "dist.json")
        raw = f"https://raw.githubusercontent.com/{generator.GITHUB_REPO}/test"
        self.assertEqual(manifest["raw_base_url"], raw)
        self.assertEqual(manifest["files"][module]["url"], f"{raw}/{module}")
        meta = manifest["full_archive"]
        self.assertEqual((meta["url"].rsplit("/", 1)[1], meta["sha256"]),
                         (full.name, hashlib.sha256(full.read_bytes()).hexdigest()))
        self.assertTrue(manifest["files"][relative]["in_full_archive"])
        with patch.object(runtime_profile, "inspect_installed_runtime", return_value={}):
            plan = updater.compute_update_plan(self.root, manifest, include_exe=False)
        self.assertFalse(plan.update_resources)
        tool, = plan.changed_files
        self.assertEqual((tool.path, tool.in_full_archive, tool.url), (relative, True, ""))
        self.assertEqual(plan.download_bytes, full.stat().st_size)

        # Even a readable ZIP with identical members must match the archive digest.
        archive = full.read_bytes()
        responses = [io.BytesIO(archive + b"!"), io.BytesIO(archive)]
        replace = os.replace
        published = []

        def publish(src, dst):
            if Path(dst) == live:
                published.append((live.read_bytes(), Path(src).read_bytes()))
            return replace(src, dst)

        with patch.object(updater, "_urlopen", side_effect=responses) as fetch, patch.object(os, "replace", publish):
            with self.assertRaises(updater._ChecksumMismatchError):
                updater._apply_code_update(self.root, plan, Mock())
            self.assertEqual(live.read_bytes(), b"old ffmpeg")
            updater._apply_code_update(self.root, plan, Mock())
        self.assertEqual([c.args[0].full_url for c in fetch.call_args_list], [meta["url"]] * 2)
        self.assertEqual(published, [(b"old ffmpeg", content)])
        self.assertEqual(live.read_bytes(), content)
        self.assertEqual(read_json(program), installed)

    def test_newer_builtin_shell_discards_a_verified_pending_downgrade(self):
        live = self.root / "VoiceExtractor.exe"
        live.write_bytes(b"current shell")
        relative = "resource/temp/VoiceExtractor.pending.exe"
        pending = self.root / relative
        pending.parent.mkdir(parents=True)
        pending.write_bytes(b"old shell")
        state = updater.update_state_path(self.root)
        repair = dict(build=updater.APP_BUILD, pending_exe=relative,
                      pending_exe_sha256=hashlib.sha256(pending.read_bytes()).hexdigest())
        self.assertEqual(updater._current_state(repair.copy()), repair)
        write_json(state, dict(repair, build=updater.APP_BUILD - 1))
        self.assertFalse(updater.apply_pending_exe_if_ready(self.root))
        self.assertEqual(live.read_bytes(), b"current shell")
        self.assertFalse(pending.exists())
        self.assertTrue({"pending_exe", "pending_exe_sha256"}.isdisjoint(read_json(state)))

    def test_portable_repair_rolls_back_locked_publish_and_keeps_case_alias(self):
        resource = self.root / "resource"
        resource.mkdir()
        worker, stale = resource / "desktop_worker.py", resource / "obsolete.py"
        alias = resource / "Desktop_Worker.py"
        marker = resource / "program_manifest.json"
        worker.write_bytes(b"old")
        if not alias.exists():  # Also exercise the case-insensitive inventory on case-sensitive hosts.
            alias.write_bytes(b"old")
        stale.write_bytes(b"obsolete")
        write_json(marker, {"files": [alias.name, stale.name]})
        before = snapshot(resource)
        files = ("desktop_worker.py", "extractor/pipeline.py", "launcher/voice_extractor_desktop.py",
                 "launcher/studio_backend.py", "launcher/studio_server.py", "launcher/studio_window.py",
                 "launcher/desktop_settings.py", "tools/ffmpeg.exe", "tools/ffprobe.exe",
                 "dependencies/uvr5/vr.py", "dependencies/eres2net/ERes2NetV2.py")

        def download(url, archive, *args):
            with zipfile.ZipFile(archive, "w") as package:
                for name in files:
                    package.writestr(name, b"new")

        replace = os.replace

        def locked(src, dst):
            if dst == marker:
                self.assertFalse(stale.exists())
                self.assertTrue(alias.is_file())
                self.assertEqual(worker.read_bytes(), b"new")
                raise PermissionError("manifest locked")
            replace(src, dst)

        self.enter(patch.object(sys, "frozen", True, create=True))
        self.enter(patch.object(portable_resources, "RESOURCE_SHA256", "b" * 64))
        self.enter(patch.object(portable_resources, "download", side_effect=download))
        with patch.object(os, "replace", locked), self.assertRaisesRegex(PermissionError, "manifest locked"):
            portable_resources.ensure_program_files(self.root, Mock())
        self.assertEqual(snapshot(resource), before)
        portable_resources.ensure_program_files(self.root, Mock())
        self.assertEqual(worker.read_bytes(), b"new")
        self.assertFalse(stale.exists())
        self.assertCountEqual(read_json(marker)["files"], files)

    def test_update_rolls_back_both_metadata_files_and_preserves_case_only_rename(self):
        resource = self.root / "resource"
        live = resource / "launcher" / "Main.py"
        live.parent.mkdir(parents=True)
        live.write_bytes(b"old")
        same = live.with_name("Helper.py")
        same.write_bytes(b"unchanged")
        obsolete = resource / "obsolete.py"
        obsolete.write_bytes(b"old module")
        old_name, new_name = "launcher/Main.py", "launcher/main.py"
        same_old, same_new = "launcher/Helper.py", "launcher/helper.py"
        tracked = [old_name, same_old, obsolete.name]
        program, state = resource / "program_manifest.json", resource / "update_state.json"
        write_json(program, {"sha256": "a" * 64, "files": tracked})
        write_json(state, {"tracked_files": tracked, "runtime_profile": "cu118"})
        payload = b"new"
        digest = hashlib.sha256(payload).hexdigest()
        manifest = dict(version="test", build=updater.APP_BUILD + 1, files={
            new_name: dict(sha256=digest, size=len(payload), url="https://offline.invalid/main"),
            same_new: dict(sha256=hashlib.sha256(same.read_bytes()).hexdigest(), size=same.stat().st_size),
        })
        self.enter(patch.object(runtime_profile, "inspect_installed_runtime", return_value={}))
        plan = updater.compute_update_plan(self.root, manifest, include_exe=False)
        self.assertEqual(plan.removed_files, [obsolete.name])
        self.assertEqual([d.path for d in plan.changed_files], [new_name])
        self.assertCountEqual(plan.case_renames, [(same_old, same_new), (old_name, new_name)])
        # Even a stale removal list from a previous planner cannot remove the new file.
        plan.removed_files.append(old_name)

        def download(url, dest, sha, **kwargs):
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(payload)

        self.enter(patch.object(updater, "_download_verified", side_effect=download))
        initial = snapshot(resource)
        rename = Path.rename
        moves = []

        last_publish = Path(plan.case_renames[-1][1]).name

        def locked_publish(src, dst):
            if src.parent == live.parent:
                moves.append((src.name, dst.name))
                if dst.name == last_publish:
                    raise PermissionError("case publish locked")
            return rename(src, dst)

        with patch.object(Path, "rename", locked_publish), self.assertRaisesRegex(PermissionError, "case publish locked"):
            updater._apply_code_update(self.root, plan, lambda *args: None)
        self.assertEqual(snapshot(resource), initial)
        # Compare spellings, since WindowsPath equality ignores case.
        for before, after in (("Helper.py", "helper.py"), ("Main.py", "main.py")):
            temp = next(dst for src, dst in moves if src == before)
            self.assertNotEqual(temp.casefold(), before.casefold())
            self.assertIn((temp, after), moves)

        save = updater._save_json
        for fail_path in (program, state):
            def fail_after_publish(path, data):
                save(path, data)
                if path == fail_path:
                    raise PermissionError(path.name)

            with self.subTest(path=fail_path), patch.object(updater, "_save_json", side_effect=fail_after_publish):
                with self.assertRaisesRegex(PermissionError, fail_path.name):
                    updater._apply_code_update(self.root, plan, lambda *args: None)
                self.assertEqual(snapshot(resource), initial)
        updater._apply_code_update(self.root, plan, lambda *args: None)
        self.assertEqual(snapshot(live.parent), {"helper.py": b"unchanged", "main.py": payload})
        self.assertFalse(obsolete.exists())
        self.assertEqual(read_json(program)["files"], [same_new, new_name])
        self.assertEqual(read_json(state)["tracked_files"], [same_new, new_name])

        # Repair the shell at the installed build while a local resource has drifted.
        exe = self.root / "VoiceExtractor.exe"
        exe.write_bytes(b"old shell")
        (resource / new_name).write_bytes(b"local edit")
        manifest["exe"] = dict(sha256=digest, size=len(payload), url="https://offline.invalid/shell")
        shell = updater.compute_update_plan(self.root, manifest)
        self.assertEqual(shell.changed_files, [])
        updater._apply_code_update(self.root, shell, Mock())
        self.assertEqual(exe.read_bytes(), payload)
        self.assertNotIn("resource/" + new_name, read_json(state)["stat_cache"])
        repair = updater.compute_update_plan(self.root, manifest, allow_repair=True)
        self.assertEqual([delta.path for delta in repair.changed_files], [new_name])
        with patch.object(sys, "frozen", True, create=True), patch.object(updater.subprocess, "Popen") as spawn:
            updater.relaunch_application(self.root)
        self.assertEqual(spawn.call_args.kwargs["env"]["PYINSTALLER_RESET_ENVIRONMENT"], "1")
