"""Exercise desktop transactions using PCM files, with no UI, GPU or network."""

from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave
import zipfile

from extractor import acoustic_qc
from launcher import app_updater as updater
from launcher import corpus_worker, dataset_merger, desktop_bootstrap, portable_resources
from launcher import review_export, runtime_profile, studio_backend as studio
from launcher.audio_export import _effective_audio_source, _partial_keeps_orig
from launcher.studio_server import StudioRequestHandler
from launcher.training_material import aligned_words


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

    def test_frozen_audio_helpers_clamp_to_available_pcm(self):
        row = self.rows[0]
        original = self.batch / row["audio_file"]
        adjusted = self.root / "adjusted.wav"
        item = {"boundary_adjust": {"left_delta": -.25, "right_delta": -.5}}
        self.assertEqual(_effective_audio_source(self.batch, row, item, original, adjusted, fast_clip=True),
                         (adjusted, 2.5, 0, -.5))
        self.assertEqual(_partial_keeps_orig(-.2, 2.5, [(0, .5), (1, 1.25)]), [(.5, 1), (1.25, 2.5)])

    def test_output_folder_must_be_disjoint_from_every_source(self):
        data = read_json(self.manifest)
        for destination in (self.batch, self.batch / "subfolder", self.batch.parent):
            with self.subTest(path=destination):
                with self.assertRaisesRegex(ValueError, "互相包含"):
                    review_export.export_review_zip(self.batch, data, {}, destination, output_mode="folder")
                with self.assertRaisesRegex(ValueError, "互相包含"):
                    dataset_merger.merge_datasets([(self.root / "other", {}, {}), (self.batch, data, {})],
                                                  destination, output_mode="folder")

    def test_seed_publication_replaces_owned_files_and_rolls_back_after_manifest(self):
        role = self.root / "seeds" / "Voice"
        manual = pcm(role / "Voice_09.wav", level=321)
        old = pcm(role / "Voice_02.wav", level=432)
        previous = pcm(role / "Voice_01.wav", level=543).read_bytes()
        managed = role / ".managed_seeds.json"
        write_json(managed, {"files": ["Voice_01.wav", old.name]})
        initial = snapshot(role)
        request = {"speaker_name": "Voice", "ordinals": [1]}

        def fail_annotation(*args, **kwargs):
            self.assertEqual(read_json(managed)["files"], ["Voice_01.wav"])
            self.assertFalse(old.exists())
            raise PermissionError("locked annotation")

        with patch.object(studio, "write_review", side_effect=fail_annotation):
            with self.assertRaisesRegex(PermissionError, "locked annotation"):
                self.backend.export_seeds("batch", request)
        self.assertEqual(snapshot(role), initial)
        self.assertEqual(studio.read_review(self.batch), {})
        result = self.backend.export_seeds("batch", request)
        self.assertEqual(result["count"], 1)
        self.assertEqual(read_json(managed), {"files": ["Voice_01.wav"]})
        self.assertNotEqual(Path(result["paths"][0]).read_bytes(), previous)
        self.assertEqual(manual.read_bytes(), initial[manual.name])
        self.assertFalse(old.exists())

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

        undone = self.backend.undo_batch_edit("batch")
        self.assertEqual((undone["undone_action"], undone["undo_depth"]), ("split", 0))
        self.assertEqual(original.read_bytes(), before)
        detail = undone["detail"]
        self.assertEqual(len(detail["segments"]), 2)
        self.assertFalse(any(s["stt_pending"] for s in detail["segments"]))
        self.assertEqual(detail["segments"][1]["text"], "新识别")
        self.assertEqual(detail["reviews"]["2"]["revised_text"], "人工修改")
        self.assertEqual(detail["reviews"]["2"]["ordinal"], 2)
        self.assertEqual(detail["seed_overrides"], {"2": True})

    def test_excise_without_stt_drops_unaligned_text_and_projects_remaining_exclusions(self):
        item = review(1, "partial", partial_intervals=[[.5, 1], [2, 2.5]], partial_text="旧保留台词")
        self.rows[0]["whisper_text"] = "旧识别"
        self.save_manifest()
        studio.write_review(self.batch, {"reviews": {"1": item}})
        first = self.backend.excise_segment_intervals("batch", {"ordinal": 1, "intervals": [[.5, 1]]})
        self.assertEqual(first["stt_queued"], 0)
        seg = first["detail"]["segments"][0]
        self.assertEqual((seg["text"], seg["row"]["whisper_text"]), ("", ""))
        self.assertNotIn("partial_text", seg["review"])
        self.assertEqual(seg["review"]["label"], "partial")
        self.assertEqual(seg["review"]["partial_intervals"], [[1.5, 2]])
        second = self.backend.excise_segment_intervals("batch", {"ordinal": 1, "intervals": [[1.5, 2]]})
        final = second["detail"]["reviews"]["1"]
        self.assertEqual(final["label"], "correct")
        self.assertNotIn("partial_intervals", final)

    def test_llm_only_corrects_available_partial_text(self):
        words = [dict(text="台词2", start=8.2, end=9, timing_estimated=False)]
        self.rows[1]["diagnostics"]["word_timestamps"] = words
        self.save_manifest()
        originals = {"1": review(1, "partial", partial_intervals=[[0, .5]], partial_text="保留区"),
                     "2": review(2, "partial", partial_intervals=[[2, 3]])}
        studio.write_review(self.batch, {"reviews": originals})

        def correct(items, **kwargs):
            self.assertEqual([(i["id"], i["text"]) for i in items], [(1, "保留区")])
            return dict(corrections={1: dict(changed=True, after="纠正后", used_subtitle=False)},
                        updated_count=1, unchanged_count=0, skipped_count=0, failed_batches=0, errors=[])

        with patch.object(self.backend, "_background_task", synchronous), \
                patch.object(self.backend, "_llm_settings", return_value={}), \
                patch.object(studio, "correct_transcripts_with_llm", side_effect=correct):
            result = self.backend.correct_batch_with_llm("batch", {})
        self.assertEqual((result["updated_count"], result["skipped_count"]), (1, 1))
        saved = studio.read_review(self.batch)["reviews"]
        self.assertEqual(saved["1"]["partial_text"], "纠正后")
        self.assertNotIn("revised_text", saved["1"])
        self.assertEqual(saved["2"], originals["2"])
        row = read_json(self.manifest)["sentences"][1]
        self.assertEqual(aligned_words(row, row["text"], 8, 11), words)

    def test_missing_target_stt_queues_only_requested_speaker(self):
        for row in self.rows:
            row["text"] = ""
        self.save_manifest()
        with patch.object(self.backend, "_stt_available", return_value=True), \
                patch.object(self.backend, "_ensure_stt_consumer"):
            result = self.backend.transcribe_batch_segments(
                "batch", {"auto": True, "scope": "missing_target", "speaker": "Bob"})
        self.assertEqual((result["queued"], result["ordinals"]), (1, [2]))
        self.assertEqual(self.backend._stt_queue.get_nowait(), (self.batch, self.rows[1]["audio_file"]))
        self.assertTrue(self.backend._stt_queue.empty())
        self.assertFalse(read_json(self.manifest)["sentences"][0].get("stt_pending"))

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
                    self.assertTrue(self.backend.batch_lock.acquire(timeout=.5), "Global batch lock held by exporter")
                    self.backend.batch_lock.release()
                    with self.assertRaisesRegex(ValueError, "导出或合批"):
                        self.backend.split_segment("batch", {"ordinal": 1, "split_time": 1})
                    changed = self.backend.split_segment("other", {"ordinal": 1, "split_time": .5})
                    self.assertEqual(changed["created_ordinals"], [1, 2])
                    self.backend.undo_batch_edit("other")
                    data = {"reviews": {"1": review(1, revised_text=f"{operation} 期间修改")}}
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
            return "", "stopped"

        process.communicate.side_effect = communicate
        resolve = portable_resources.resolve_frozen_python
        with patch.object(sys, "frozen", True, create=True), \
                patch.object(studio, "resolve_frozen_python", wraps=resolve) as check, \
                patch.object(portable_resources, "resolve_frozen_python", wraps=resolve) as resolve_worker, \
                patch.object(corpus_worker.subprocess, "Popen", return_value=process):
            runner = self.backend._export_runner(needs_python=True)
            with self.assertRaisesRegex(RuntimeError, "stopped"):
                runner("merge", {})
        check.assert_called_once_with(self.root)
        resolve_worker.assert_called_once_with(self.root)
        process.terminate.assert_called_once()
        process.wait.assert_called_once_with(timeout=3)
        self.assertNotIn(process, corpus_worker._active_workers)

    def test_frozen_runtime_errors_are_distinct_from_missing_batch(self):
        request = object.__new__(StudioRequestHandler)
        request.server = SimpleNamespace(backend=self.backend)
        request.command = "POST"
        request._auth = Mock()
        request._body = Mock(return_value={"destination": str(self.root / "out.zip"), "condition_duration": True})
        request._json = Mock()
        with patch.object(sys, "frozen", True, create=True):
            request.path = "/api/batches/batch/export"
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

    def test_legacy_remaining_srt_cosyvoice_and_zero_output_preserve_zip(self):
        self.rows[0].update(accepted=False, speaker_kind="remaining")
        self.rows[0]["diagnostics"]["remaining_sentence_export"] = True
        # Reverse the episode timeline across speakers to catch per-role SRT offsets.
        self.rows[0].update(start=8, end=11)
        self.rows[1].update(start=1, end=4)
        self.save_manifest()
        manifest = read_json(self.manifest)
        reviews = {"1": review(1), "2": review(2)}
        archive = self.root / "export.zip"
        self.enter(patch.dict(sys.modules, {"launcher.corpus_curation": None}))
        count = review_export.export_review_zip(self.batch, manifest, reviews, archive, export_format="cleaned_srt")
        self.assertEqual(count, 2)
        with zipfile.ZipFile(archive) as z:
            srt = z.read("cleaned_verified.srt").decode()
            self.assertIn("00:00:01,000 --> 00:00:04,000\n台词2", srt)
            self.assertIn("00:00:08,000 --> 00:00:11,000\n台词1", srt)
            self.assertLess(srt.index("台词2"), srt.index("台词1"))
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


class ExportTests(Workspace):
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

    def test_update_rolls_back_both_metadata_files_and_preserves_case_only_rename(self):
        resource = self.root / "resource"
        live = resource / "launcher" / "Main.py"
        live.parent.mkdir(parents=True)
        live.write_bytes(b"old")
        obsolete = resource / "obsolete.py"
        obsolete.write_bytes(b"old module")
        old_name, new_name = "launcher/Main.py", "launcher/main.py"
        tracked = [old_name, obsolete.name]
        program, state = resource / "program_manifest.json", resource / "update_state.json"
        write_json(program, {"sha256": "a" * 64, "files": tracked})
        write_json(state, {"tracked_files": tracked, "runtime_profile": "cu118"})
        payload = b"new"
        digest = hashlib.sha256(payload).hexdigest()
        manifest = dict(version="test", build=updater.APP_BUILD + 1,
                        files={new_name: dict(sha256=digest, size=len(payload), url="https://offline.invalid/main")})
        with patch.object(runtime_profile, "inspect_installed_runtime", return_value={}):
            plan = updater.compute_update_plan(self.root, manifest, include_exe=False)
        self.assertEqual(plan.removed_files, [obsolete.name])
        self.assertEqual([d.path for d in plan.changed_files], [new_name])
        # Even a stale removal list from a previous planner cannot remove the new file.
        plan.removed_files.append(old_name)

        def download(url, dest, sha, **kwargs):
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(payload)

        self.enter(patch.object(updater, "_download_verified", side_effect=download))
        initial = snapshot(resource)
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
        self.assertEqual((resource / new_name).read_bytes(), payload)
        self.assertFalse(obsolete.exists())
        self.assertEqual(read_json(program)["files"], [new_name])
        self.assertEqual(read_json(state)["tracked_files"], [new_name])
