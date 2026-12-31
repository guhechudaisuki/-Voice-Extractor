"""Offline desktop safety checks with real annotation files and short PCM clips."""

from contextlib import ExitStack
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave
import zipfile

from launcher import audio_export, desktop_settings, review_export, review_store, studio_backend as studio
from launcher.studio_server import StudioRequestHandler


def _review(ordinal=1, **extra):
    return {"ordinal": ordinal, "filename": "0001_嗯.wav", "label": "correct", **extra}


def _concurrent_save(root, barrier, results, text):
    backend = studio.StudioBackend(Path(root))
    with patch.object(studio, "sync_reviews"):
        barrier.wait(timeout=20)
        try:
            saved = backend.save_review("batch", {
                "base_revision": 0, "reviews": {"1": _review(revised_text=text)},
            })
        except studio.ReviewConflictError as exc:
            results.put(("conflict", exc.review_revision, text))
        else:
            results.put(("saved", saved["review_revision"], text))


def _run_now(name, event, work, **metadata):
    return work(lambda *args: None)


def _queue_offline(backend, **request):
    with patch.object(backend, "_ensure_stt_consumer"), \
            patch.object(backend, "_stt_available", return_value=True), \
            patch.object(backend, "_stt_selection", side_effect=lambda: (studio.load_settings(), [], True)), \
            patch.object(backend, "_check_runtime_and_components", return_value=None), \
            patch.object(backend, "_stt_ffmpeg"):
        return backend.transcribe_batch_segments("batch", request)


def _leave_unfinished_stt(root, ready, release):
    backend = studio.StudioBackend(Path(root))
    _queue_offline(backend, scope="current", ordinal=1)
    ready.set()
    if not release.wait(timeout=30):
        raise TimeoutError("等待另一个窗口读取转写状态超时")
    # Exit without calling shutdown, as if the desktop process had been interrupted.


class StudioSafetyTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        stack.enter_context(patch.dict(os.environ, VOICE_EXTRACT_DATA_ROOT=str(self.root)))
        stack.enter_context(patch.object(studio, "sync_reviews"))
        self.backend = studio.StudioBackend(self.root)
        self.batch = self.backend.output_root / "batch"
        self.manifest = self.batch / "batch_manifest.json"
        self.rows = []
        for i, name in enumerate(("Alice", "Bob"), 1):
            relative = f"{name}/audio/0001_嗯.wav"
            audio = self.batch / relative
            audio.parent.mkdir(parents=True)
            with wave.open(str(audio), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                stream.writeframes((4000 * i).to_bytes(2, "little", signed=True) * 48000)
            self.rows.append(dict(audio_file=relative, accepted=True, start=10, end=13, text="甲乙丙",
                                  language="zh", diagnostics={}))
        self._save_manifest()

    def _save_manifest(self):
        self.manifest.write_bytes(json.dumps({"sentences": self.rows}, ensure_ascii=False).encode("utf-8"))

    def _queue(self, **request):
        return _queue_offline(self.backend, **request)

    def _consume(self):
        self.backend._stt_queue.put(None)
        self.backend._consume_stt()

    def test_review_binds_the_full_relative_path_even_on_first_save(self):
        self.backend.save_review("batch", {"reviews": {"1": _review()}})
        path = self.rows[0]["audio_file"]
        self.assertEqual(review_store.read_review(self.batch)["reviews"]["1"]["audio_rel"], path)
        item = _review(audio_rel=path.upper().replace("/", "\\"))
        self.backend.save_review("batch", {"base_revision": 1, "reviews": {"1": item}})
        before = review_store.read_review(self.batch)
        self.assertEqual(before["reviews"]["1"]["audio_rel"], path)
        item["audio_rel"] = self.rows[1]["audio_file"]
        with self.assertRaisesRegex(studio.ReviewConflictError, "片段路径已变化") as conflict:
            self.backend.save_review("batch", {"base_revision": 2, "reviews": {"1": item}})
        self.assertEqual(conflict.exception.review_revision, 2)
        self.assertEqual(review_store.read_review(self.batch), before)

    def test_seed_save_and_export_never_advance_a_stale_review_baseline(self):
        stale = studio.StudioBackend(self.root)
        base = stale.batch_detail("batch")["review_revision"]
        self.backend.save_review("batch", {"base_revision": base, "reviews": {"1": _review(revised_text="新校对")}})
        selected = stale.save_seeds("batch", {"seed_overrides": {"1": True}})
        self.assertNotIn("review_revision", selected)
        self.assertEqual(selected["seed_revision"], 1)

        def prepare(operation, payload):
            self.assertEqual(operation, "prepare_seeds")
            for src, dest in payload["files"]:
                shutil.copyfile(src, dest)

        with patch.object(stale, "_export_runner", return_value=prepare):
            exported = stale.export_seeds("batch", {"ordinals": [1]})
        self.assertNotIn("review_revision", exported)
        self.assertEqual(exported["seed_revision"], 2)
        live = review_store.read_review(self.batch)
        self.assertEqual((live["revision"], live["seed_revision"], live["reviews"]["1"]["revised_text"]),
                         (1, 2, "新校对"))
        request = object.__new__(StudioRequestHandler)
        request.server = SimpleNamespace(backend=stale)
        request.command, request.path = "POST", "/api/batches/batch/review"
        request._auth, request._json = Mock(), Mock()
        request._body = Mock(return_value={"base_revision": base, "reviews": {"1": _review(revised_text="旧稿")}})
        request._dispatch()
        status, data = request._json.call_args.args
        self.assertEqual((status, data["code"], data["review_revision"]), (409, "review_conflict", 1))
        with self.assertRaises(review_store.RevisionConflictError) as conflict:
            review_store.write_review(self.batch, {"reviews": {}}, expected_revision=base)
        self.assertEqual(conflict.exception.current_revision, 1)
        self.assertEqual(review_store.read_review(self.batch), live)

    def test_two_processes_cannot_both_commit_revision_zero(self):
        ctx = multiprocessing.get_context("spawn")
        barrier, results = ctx.Barrier(2), ctx.Queue()
        processes = [ctx.Process(target=_concurrent_save, args=(str(self.root), barrier, results, text))
                     for text in ("第一份", "第二份")]
        try:
            for proc in processes:
                proc.start()
            for proc in processes:
                proc.join(timeout=30)
                self.assertEqual(proc.exitcode, 0, "并发保存进程异常退出或未能释放锁")
            outcomes = sorted(results.get(timeout=3) for _ in processes)
        finally:
            for proc in processes:
                if proc.is_alive():
                    proc.terminate()
                    proc.join()
                proc.close()
            results.close()
        self.assertEqual([(status, rev) for status, rev, _ in outcomes], [("conflict", 1), ("saved", 1)])
        live = review_store.read_review(self.batch)
        self.assertEqual((live["revision"], live["reviews"]["1"]["revised_text"]), (1, outcomes[1][2]))

    def test_stale_edit_and_undo_are_rejected_before_touching_wavs(self):
        other = studio.StudioBackend(self.root)
        initial = self.backend.batch_detail("batch")["structure_revision"]
        request = {"ordinal": 1, "split_time": 1.5, "expected_structure_revision": initial,
                   "expected_audio_rel": self.rows[0]["audio_file"]}
        with patch.object(studio.StudioBackend, "_auto_stt_snapshot", return_value=None):
            first = self.backend.split_segment("batch", request)["detail"]
            self.assertNotEqual(first["structure_revision"], initial)
            self.backend.save_seeds("batch", {"seed_overrides": {"1": False, "2": True}})
            before = review_store.read_review(self.batch)
            destination = self.root / "stale-seeds"
            with patch.object(other, "_export_runner") as runner, \
                    self.assertRaisesRegex(studio.ReviewConflictError, "已取消导出种子") as conflict:
                other.export_seeds("batch", {"ordinals": [1], "destination": str(destination),
                                             "expected_structure_revision": initial})
            self.assertEqual(conflict.exception.review_revision, before["revision"])
            runner.assert_not_called()
            self.assertFalse(destination.exists())
            self.assertEqual(review_store.read_review(self.batch), before)
            with self.assertRaises(studio.ReviewConflictError):
                other.split_segment("batch", dict(request, split_time=.75))
            with self.assertRaisesRegex(studio.ReviewConflictError, "片段路径"):
                other.merge_segments("batch", {"ordinals": [1, 2], "mode": "concat",
                                               "expected_audio_files": {"1": self.rows[0]["audio_file"]}})
            other.split_segment("batch", {"ordinal": 1, "split_time": .75,
                                          "expected_structure_revision": first["structure_revision"]})

        def wavs():
            return {p.relative_to(self.batch): p.read_bytes() for p in self.batch.rglob("*.wav")}

        before = wavs()
        with patch.object(studio.os, "replace", wraps=os.replace) as move, \
                self.assertRaisesRegex(studio.ReviewConflictError, "无法安全撤销"):
            self.backend.undo_batch_edit("batch", first["structure_undo_ids"][-1])
        move.assert_not_called()
        self.assertEqual(wavs(), before)

    def test_boundary_export_uses_only_whole_timed_words_or_a_new_transcript(self):
        self.rows[0]["diagnostics"]["word_timestamps"] = [
            dict(text=char, start=10.1 + i, end=10.8 + i, timing_estimated=False)
            for i, char in enumerate("甲乙丙")
        ]
        reviews = {"1": _review(boundary_adjust={"left_delta": 1}),
                   "2": _review(2, boundary_adjust={"right_delta": -.5})}
        archive = self.root / "dataset.zip"
        with patch.object(audio_export, "write_clip", audio_export.native_clip), \
                patch.object(review_export, "_quality", return_value={"quality_grade": "Gold"}), \
                patch("launcher.corpus_curation.acoustic_dimensions", return_value={}):
            review_export.export_review_zip(self.batch, {"sentences": self.rows}, reviews, archive, gpt_sovits_list=True)
        with zipfile.ZipFile(archive) as package:
            report = json.loads(package.read("dataset_report.json"))
            timed, untimed = report["clips"]
            self.assertEqual((timed["text"], timed["valid_text"]), ("乙丙", True))
            self.assertEqual((untimed["text"], untimed["valid_text"]), ("", False))
            self.assertIn(untimed["path"], package.namelist())
            self.assertEqual(report["pending_boundary_text"], [2])
            self.assertEqual(report["skipped_empty_text"], [2])
            indexes = ["train.list", "slicer_opt.list"]
            if "curation/Core-300.list" in package.namelist():
                indexes.extend(["curation/Core-300.list", "curation/Extended-1000.list"])
            for name in indexes:
                self.assertEqual([line.split("|")[-1] for line in package.read(name).decode().splitlines()], ["乙丙"])
        clip_text = review_export._boundary_clip_text
        self.assertEqual(clip_text(self.rows[0], reviews["1"], (1.5, 3), extended=False), "")
        self.assertEqual(clip_text(self.rows[0], reviews["1"], (-.5, 3), extended=True), "")
        self.assertEqual(clip_text(self.rows[1], _review(2, revised_text="新台词"), (0, 2.5), extended=False), "新台词")
        automatic = dict(reviews["1"], revised_text="", boundary_stt_auto=True)
        automatic["stt_edit_sig"] = studio._stt_edit_signature(automatic)
        self.assertEqual(clip_text(self.rows[0], automatic, (1, 3), extended=False), "")
        for item in (dict(automatic, stt_edit_sig="stale"), dict(reviews["1"], revised_text=None)):
            self.assertEqual(clip_text(self.rows[0], item, (1, 3), extended=False), "乙丙")

    def test_boundary_export_honors_explicitly_cleared_and_replaced_text(self):
        for row in self.rows:
            row["diagnostics"]["word_timestamps"] = [
                dict(text=char, start=10.1 + i, end=10.8 + i, timing_estimated=False)
                for i, char in enumerate("甲乙丙")
            ]
        self._save_manifest()
        reviews = {str(i): _review(i, boundary_adjust={"left_delta": 1}, revised_text=text)
                   for i, text in enumerate(("", "人工新稿"), 1)}
        self.backend.save_review("batch", {"reviews": reviews, "manual_text_ordinals": [1, 2]})
        detail = self.backend.batch_detail("batch")
        archive = self.root / "edited.zip"
        with patch.object(audio_export, "write_clip", audio_export.native_clip), \
                patch.object(review_export, "_quality", return_value={"quality_grade": "Gold"}), \
                patch("launcher.corpus_curation.acoustic_dimensions", return_value={}):
            review_export.export_review_zip(self.batch, detail["manifest"], detail["reviews"], archive,
                                            gpt_sovits_list=True)
        with zipfile.ZipFile(archive) as package:
            report = json.loads(package.read("dataset_report.json"))
            self.assertEqual([(clip["text"], clip["valid_text"]) for clip in report["clips"]],
                             [("", False), ("人工新稿", True)])
            self.assertEqual(report["skipped_empty_text"], [1])
            for name in ("train.list", "slicer_opt.list"):
                self.assertEqual([line.split("|")[-1] for line in package.read(name).decode().splitlines()], ["人工新稿"])

    def test_corpus_checks_all_selected_speakers_before_claiming_batches(self):
        for row, speaker in zip(self.rows, ("Alice", "Bob")):
            row["speaker_label"] = speaker
        self._save_manifest()
        shutil.copytree(self.batch, self.batch.with_name("other"))
        self.backend.save_review("batch", {"reviews": {"1": _review(), "2": _review(2)}})
        self._queue(scope="current", ordinal=1)
        self.backend.batch_detail("other")
        batches = [{"batch": name, "speakers": ["Alice"]} for name in ("batch", "other")]
        dest = str(self.root / "merged.zip")
        runner = Mock(return_value={"ok": True})
        with patch.object(self.backend, "_export_runner", return_value=runner), \
                patch.object(self.backend, "_background_task", side_effect=_run_now):
            with self.assertRaisesRegex(studio.BusyError, "batch.*识别"):
                self.backend.merge_corpus({"batches": batches, "destination": dest})
            with self.assertRaises(studio.BusyError):
                self.backend.export("batch", {"destination": dest, "speaker_label_filter": "Alice"})
            runner.assert_not_called()
            self.assertFalse(self.backend._busy_batches)
            self.backend.export("batch", {"destination": dest, "speaker_label_filter": "Bob"})
            self.backend.merge_corpus({"batches": batches, "destination": dest, "options": {"export_format": "rvc"}})
            self.assertEqual(runner.call_count, 2)
        self.assertFalse(self.backend._busy_batches)

    def test_another_window_sees_running_boundary_and_partial_stt(self):
        for row, label in zip(self.rows, ("Alice", "Bob")):
            row["speaker_label"] = label
        self._save_manifest()
        self.backend.save_review("batch", {"reviews": {
            "1": _review(boundary_adjust={"left_delta": .5}),
            "2": _review(2, label="partial", partial_intervals=[[0, .5]]),
        }})
        peer = studio.StudioBackend(self.root)
        self.addCleanup(peer.close)
        self.addCleanup(self.backend.close)
        dest = str(self.root / "dataset.zip")
        lease_path = review_store.review_path(self.batch).with_suffix(".stt.json")
        before = {p.relative_to(self.batch): p.read_bytes() for p in self.batch.rglob("*") if p.is_file()}
        runner = Mock(return_value={"ok": True})
        with patch.object(peer, "_export_runner", return_value=runner), \
                patch.object(peer, "_background_task", side_effect=_run_now):
            for ordinal, label in enumerate(("Alice", "Bob"), 1):
                running, release = threading.Event(), threading.Event()

                def recognize(*args):
                    running.set()
                    if not release.wait(timeout=10):
                        raise TimeoutError("等待另一个窗口检查转写状态超时")
                    return {"text": "识别完成", "language": "zh"}

                self.assertEqual(self._queue(scope="current", ordinal=ordinal)["queued"], 1)
                self.assertTrue(peer.batch_detail("batch")["segments"][ordinal - 1]["stt_pending"])
                with patch.object(self.backend, "_request_stt", side_effect=recognize):
                    worker = threading.Thread(target=self._consume, daemon=True)
                    worker.start()
                    try:
                        self.assertTrue(running.wait(timeout=5))
                        lease, = json.loads(lease_path.read_bytes())["effective"]
                        self.assertEqual((lease["ordinal"], lease["owner_id"]), (ordinal, self.backend._stt_owner_id))
                        self.assertTrue(peer.batch_detail("batch")["segments"][ordinal - 1]["stt_pending"])
                        summary, = peer.batches()
                        self.assertTrue(summary["stt_pending"])
                        self.assertEqual([s["speaker_label"] for s in summary["speakers"] if s["stt_pending"]], [label])
                        self.assertEqual(_queue_offline(peer, scope="current", ordinal=ordinal)["queued"], 0)
                        with self.assertRaises(studio.BusyError):
                            peer.export("batch", {"destination": dest, "speaker_label_filter": label})
                        with self.assertRaises(studio.BusyError):
                            peer.merge_corpus({"batches": [{"batch": "batch", "speakers": [label]}],
                                               "destination": dest})
                        runner.assert_not_called()
                    finally:
                        release.set()
                        worker.join(timeout=10)
                self.assertFalse(worker.is_alive())
                self.assertFalse(lease_path.exists())
                self.assertFalse(peer.batches()[0]["stt_pending"])
                segment = peer.batch_detail("batch")["segments"][ordinal - 1]
                self.assertFalse(segment["stt_pending"])
                self.assertEqual(segment["review"]["revised_text" if ordinal == 1 else "partial_text"], "识别完成")
        self.assertEqual({p.relative_to(self.batch): p.read_bytes() for p in self.batch.rglob("*") if p.is_file()}, before)

    def test_dead_process_releases_raw_stt_even_when_batch_summary_is_cached(self):
        self.addCleanup(self.backend.close)
        self.backend.save_review("batch", {"reviews": {"1": _review()}})
        files = set(self.batch.rglob("*"))
        dest = str(self.root / "merged.zip")
        ctx = multiprocessing.get_context("spawn")
        ready, release = ctx.Event(), ctx.Event()
        process = ctx.Process(target=_leave_unfinished_stt, args=(str(self.root), ready, release))
        process.start()
        try:
            self.assertTrue(ready.wait(timeout=20))
            self.assertTrue(self.backend.batch_detail("batch")["segments"][0]["stt_pending"])
            self.assertTrue(self.backend.batches()[0]["stt_pending"])
            with patch.object(self.backend, "_export_runner"), self.assertRaises(studio.BusyError):
                self.backend.export("batch", {"destination": dest})
            self.assertEqual(self._queue(scope="all_missing", force=True, ordinals=[1])["queued"], 0)
            self.assertEqual(set(self.batch.rglob("*")), files)
        finally:
            release.set()
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
                process.join()
            exitcode = process.exitcode
            process.close()
        self.assertEqual(exitcode, 0)
        self.assertFalse(self.backend.batches()[0]["stt_pending"])
        row = json.loads(self.manifest.read_bytes())["sentences"][0]
        self.assertIs(row["stt_pending"], False)
        self.assertNotIn("stt_task_id", row)
        self.assertFalse(review_store.review_path(self.batch).with_suffix(".stt.json").exists())
        self.assertEqual(set(self.batch.rglob("*")), files)

    def test_closed_owner_and_orphan_task_ids_do_not_block_export_merge_or_retranscription(self):
        self.rows[0]["text"] = ""
        self._save_manifest()
        self.backend.save_review("batch", {"reviews": {"1": _review()}})
        self._queue(scope="current", ordinal=1)
        lease_path = review_store.review_path(self.batch).with_suffix(".stt.json")
        pending, leases = self.manifest.read_bytes(), lease_path.read_bytes()
        old_id = json.loads(pending)["sentences"][0]["stt_task_id"]
        self.backend.close()
        self.assertFalse(lease_path.exists())
        peer = studio.StudioBackend(self.root)
        self.addCleanup(peer.close)
        dest = str(self.root / "clean.zip")
        runner = Mock(return_value={"ok": True})
        with patch.object(peer, "_export_runner", return_value=runner), \
                patch.object(peer, "_background_task", side_effect=_run_now):
            with review_store.batch_file_lock(self.batch):
                self.manifest.write_bytes(pending)
                lease_path.write_bytes(leases)
            peer.export("batch", {"destination": dest})
            self.assertFalse(lease_path.exists())
            self.manifest.write_bytes(pending)
            peer.merge_corpus({"batches": ["batch"], "destination": dest})
            self.assertEqual(runner.call_count, 2)
            self.assertNotIn("stt_task_id", json.loads(self.manifest.read_bytes())["sentences"][0])
        self.manifest.write_bytes(pending)
        self.assertEqual(_queue_offline(peer, scope="all_missing")["ordinals"], [1])
        replacement = json.loads(self.manifest.read_bytes())["sentences"][0]
        self.assertNotEqual(replacement["stt_task_id"], old_id)
        self.assertTrue(peer.batch_detail("batch")["segments"][0]["stt_pending"])

    def test_raw_and_edited_stt_share_the_enqueue_time_model_and_language(self):
        self.rows[0]["text"] = ""
        self._save_manifest()
        self.backend.set_settings({"asr_model": "whisper_turbo", "stt_language": "zh"})
        self.backend.save_review("batch", {"reviews": {"2": _review(2, boundary_adjust={"left_delta": .5})}})
        self.assertEqual(self._queue(scope="all_missing", auto=True)["queued"], 2)
        calls = []

        def recognize(audio, language, settings):
            calls.append((language, settings))
            if len(calls) == 1:
                self.backend.set_settings({"asr_model": "sensevoice_small", "stt_language": "ja"})
            return {"text": "识别完成", "language": language}

        with patch.object(self.backend, "_request_stt", side_effect=recognize):
            self._consume()
        self.assertEqual([(lang, s["asr_engine"], s["asr_model"]) for lang, s in calls],
                         [("zh", "whisper", "whisper_turbo")] * 2)
        self.assertEqual(calls[0][1]["settings_epoch"], calls[1][1]["settings_epoch"])
        self.assertLess(calls[1][1]["settings_epoch"], self.backend._settings_epoch)
        with self.assertRaises(TypeError):
            calls[0][1]["stt_language"] = "en"
        self.assertEqual(review_store.read_review(self.batch)["reviews"]["2"]["revised_text"], "识别完成")
        self.assertEqual(json.loads(self.manifest.read_bytes())["sentences"][0]["text"], "识别完成")

    def test_remote_queue_cancels_after_endpoint_change_without_carrying_credentials(self):
        self.backend.set_settings({"asr_engine": "openai_api", "asr_model": "custom", "asr_api_model": "speech",
                                   "asr_api_base_url": "https://old.invalid/v1", "asr_api_key": "offline-old-key"})
        events = self.backend.events.subscribe()
        self._queue(scope="current", ordinal=1)
        token = self.backend._pending_stt[self.batch, self.rows[0]["audio_file"]][1]
        self.assertNotIn("asr_api_key", token.settings)
        self.assertNotIn("offline-old-key", repr(token))
        self.backend.set_settings({"asr_api_base_url": "https://new.invalid/v1", "asr_api_key": "offline-new-key"})
        self.assertFalse(self.backend._pending_stt)
        self.assertFalse(json.loads(self.manifest.read_bytes())["sentences"][0].get("stt_pending"))
        with patch.object(self.backend, "_request_stt") as request:
            self._consume()
        request.assert_not_called()
        messages = [events.get_nowait()[1] for _ in range(events.qsize())]
        self.assertEqual(messages[-1]["status"], "cancelled")
        self.assertIn("接口地址", messages[-1]["error"])

    def test_shutdown_discards_200_waiting_items_in_one_manifest_write(self):
        self.rows = [dict(self.rows[i % 2]) for i in range(200)]
        self._save_manifest()
        self.assertEqual(self._queue(scope="all_missing", force=True)["queued"], 200)
        self.assertEqual(self.backend._stt_queue.qsize(), 200)

        def delayed_consumer():
            if self.backend.shutdown_requested.wait(timeout=5):
                self.backend._consume_stt()

        with patch.object(self.backend, "_request_stt") as request, \
                patch.object(studio, "_atomic_json", wraps=studio._atomic_json) as save:
            self.backend._stt_thread = threading.Thread(target=delayed_consumer, daemon=True)
            self.backend._stt_thread.start()
            start = time.monotonic()
            self.backend.shutdown()
            self.assertLess(time.monotonic() - start, 2)
        request.assert_not_called()
        self.assertEqual(save.call_count, 1)
        self.assertTrue(self.backend._stt_queue.empty())
        self.assertFalse(self.backend._pending_stt or self.backend._effective_stt_pending or self.backend._stt_writes)
        self.assertEqual(json.loads(self.manifest.read_bytes())["sentences"], self.rows)

    def test_shutdown_merges_a_finished_result_into_another_windows_new_structure(self):
        self._queue(scope="all_missing", force=True)
        relative = self.rows[1]["audio_file"]
        token = self.backend._pending_stt[self.batch, relative][2]
        other = studio.StudioBackend(self.root)
        try:
            with patch.object(studio, "_STT_FLUSH_INTERVAL", 60), \
                    patch.object(self.backend, "_request_stt", return_value={"text": "第二句新稿"}):
                self.backend._stt_segment(self.batch, relative, 2, token, force=True)
            with patch.object(other, "_auto_stt_snapshot", return_value=None):
                edited = other.split_segment("batch", {"ordinal": 1, "split_time": 1.5})["detail"]
        finally:
            self.backend.shutdown()
        saved = json.loads(self.manifest.read_bytes())
        self.assertEqual(studio._structure_signature(saved), edited["structure_revision"])
        self.assertEqual([row["text"] for row in saved["sentences"]], ["", "", "第二句新稿"])
        self.assertFalse(any(row.get("stt_pending") or row.get("stt_task_id") for row in saved["sentences"]))

    def test_bottom_transcript_preference_is_persisted(self):
        key = "review_show_bottom_transcript"
        self.assertIs(self.backend.get_settings()[key], False)
        self.assertIs(self.backend.set_settings({key: True})[key], True)
        self.assertIs(studio.StudioBackend(self.root).get_settings()[key], True)
        self.backend.set_settings({key: 0})
        self.assertIs(desktop_settings.load_settings()[key], False)
