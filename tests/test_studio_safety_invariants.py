"""Offline desktop safety checks with real annotation files and short PCM clips."""

from contextlib import ExitStack
import errno
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave
import zipfile

from launcher import app_entry, app_updater, audio_export, corpus_worker, dataset_merger, desktop_settings
from launcher import review_export, review_store, studio_backend as studio, studio_edits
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


def _crash_during_edit(root, action):
    root = Path(root)
    backend = studio.StudioBackend(root)
    batch = backend.output_root / "batch"
    split = {"ordinal": 1, "split_time": 1.5}
    with patch.object(studio, "sync_reviews"), patch.object(backend, "_auto_stt_snapshot", return_value=None):
        if action == "split":
            # The new manifest is visible, but the review has not been replaced.
            with patch.object(studio, "write_review", side_effect=lambda *args, **kwargs: os._exit(42)):
                backend.split_segment("batch", split)
        elif action in ("reassign", "speaker_rename"):
            rename = Path.rename

            def stop_after_move(source, target):
                result = rename(source, target)
                if source.suffix == ".wav" or Path(target).name.startswith(".speaker_rename_"):
                    os._exit(42)
                return result

            with patch.object(Path, "rename", stop_after_move):
                if action == "reassign":
                    backend.reassign_segments("batch", {"ordinals": [1, 2], "target_speaker": "Carol"})
                else:
                    backend.change_speaker("batch", "rename", {"old_label": "Alice", "new_label": "alice"})
        elif action == "undo":
            backend.split_segment("batch", split)
            shutil.copytree(batch, root / "before-undo")
            shutil.copyfile(review_store.review_path(batch), root / "before-undo.json")
            remove = shutil.rmtree

            def stop_during_cleanup(path, *args, **kwargs):
                if Path(path).name.startswith("_undo_stage_"):
                    next(Path(path).iterdir()).unlink()
                    os._exit(42)
                return remove(path, *args, **kwargs)

            with patch.object(shutil, "rmtree", side_effect=stop_during_cleanup):
                backend.undo_batch_edit("batch")
    raise AssertionError(f"未触发预期的中断位置：{action}")


def _batch_snapshot(directory):
    return {path.relative_to(directory): path.read_bytes() if path.is_file() else None
            for path in directory.rglob("*")}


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


def _hold_corpus_task(root, operation, ready, release):
    backend = studio.StudioBackend(Path(root))
    destination = str(Path(root) / "dataset.zip")

    def run(name, payload):
        if not review_store.batch_busy(backend.output_root / "batch"):
            raise AssertionError("工作进程启动前未登记导出占用")
        return corpus_worker.execute(name, payload)

    def process_audio(*args, **kwargs):
        ready.set()
        if not release.wait(timeout=20):
            raise TimeoutError("等待另一个窗口读取批次超时")
        if operation == "merge":
            os._exit(42)  # Both the desktop and worker claims must be reaped.
        return 0

    with patch.object(backend, "_background_task", side_effect=_run_now), \
            patch.object(backend, "_export_runner", return_value=run), \
            patch.object(review_export, "export_review_zip", side_effect=process_audio), \
            patch.object(dataset_merger, "merge_datasets", side_effect=process_audio):
        if operation == "merge":
            backend.merge_corpus({"batches": ["other", "batch"], "destination": destination})
        else:
            backend.export("batch", {"destination": destination})
    backend.close()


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

    def _crash_edit(self, action):
        proc = multiprocessing.get_context("spawn").Process(target=_crash_during_edit, args=(str(self.root), action))
        proc.start()
        try:
            proc.join(timeout=30)
            self.assertEqual(proc.exitcode, 42, f"{action} 未在预期位置强制退出")
        finally:
            if proc.is_alive():
                proc.terminate()
                proc.join()
            proc.close()
        journal = review_store.edit_wal_path(self.batch)
        self.assertEqual(journal, self.root / "annotations" / "batch.edit_wal.json")
        record = json.loads(journal.read_bytes())
        self.assertEqual((record["schema"], record["action"]), (1, action))
        return record

    def _reopen_after_crash(self, expected_files, expected_review):
        backend = studio.StudioBackend(self.root)
        self.addCleanup(backend.close)
        with self.assertLogs("launcher.studio_edits", level="WARNING"):
            detail = backend.batch_detail("batch")
        self.assertEqual(_batch_snapshot(self.batch), expected_files)
        self.assertEqual(review_store.review_path(self.batch).read_bytes(), expected_review)
        self.assertFalse(review_store.edit_wal_path(self.batch).exists())
        self.assertFalse(studio.recover_pending_edit_wal(self.batch))
        return detail

    def test_split_crash_after_manifest_restores_original_files_and_manual_reviews(self):
        self.backend.save_review("batch", {"reviews": {"1": _review(revised_text="人工原稿", notes="原备注")}})
        self.backend.save_seeds("batch", {"seed_overrides": {"1": True, "2": False}})
        before = _batch_snapshot(self.batch)
        review = review_store.review_path(self.batch).read_bytes()
        record = self._crash_edit("split")
        self.assertEqual(len(json.loads(self.manifest.read_bytes())["sentences"]), 3)
        self.assertEqual(len(record["created_files"]), 2)
        self.assertTrue(all((self.batch / name).is_file() for name in record["created_files"]))
        detail = self._reopen_after_crash(before, review)
        self.assertEqual(len(detail["segments"]), 2)
        self.assertEqual(detail["reviews"]["1"]["revised_text"], "人工原稿")
        self.assertEqual(detail["seed_overrides"], {"1": True, "2": False})

    def test_interrupted_split_survives_moving_the_entire_installation(self):
        self.backend.save_review("batch", {"reviews": {"1": _review(revised_text="迁移前的原稿")}})
        before = _batch_snapshot(self.batch)
        review = review_store.review_path(self.batch).read_bytes()
        self.backend.close()
        record = self._crash_edit("split")
        self.assertEqual((record["annotation_kind"], record["legacy_kind"]), ("primary", "batch_v2"))
        self.assertFalse(record.keys() & {"annotation_path", "legacy_path"})
        with tempfile.TemporaryDirectory() as folder, ExitStack() as cleanup:
            moved = self.root.rename(Path(folder).resolve() / "迁移后的便携目录")
            cleanup.callback(moved.rename, self.root)
            cleanup.enter_context(patch.dict(os.environ, VOICE_EXTRACT_DATA_ROOT=str(moved)))
            backend = studio.StudioBackend(moved)
            cleanup.callback(backend.close)
            batch = backend.output_root / "batch"
            with self.assertLogs("launcher.studio_edits", level="WARNING"):
                self.assertEqual([item["name"] for item in backend.batches()], ["batch"])
            self.assertEqual(backend.batch_detail("batch")["reviews"]["1"]["revised_text"], "迁移前的原稿")
            self.assertEqual(_batch_snapshot(batch), before)
            self.assertEqual(review_store.review_path(batch).read_bytes(), review)
            self.assertFalse(review_store.edit_wal_path(batch).exists())

    def test_failed_split_keeps_running_stt_bound_to_the_second_wav(self):
        self.addCleanup(self.backend.close)
        self.assertEqual(self._queue(scope="current", ordinal=2)["ordinals"], [2])
        relative = self.rows[1]["audio_file"]
        token = self.backend._pending_stt[self.batch, relative][2]
        lease_path = review_store.stt_lease_path(self.batch)
        running, release = threading.Event(), threading.Event()

        def recognize(*args):
            running.set()
            if not release.wait(timeout=10):
                raise TimeoutError("等待拆分回滚超时")
            return {"text": "第二句识别完成", "language": "zh"}

        with patch.object(self.backend, "_request_stt", side_effect=recognize):
            worker = threading.Thread(target=self._consume, daemon=True)
            worker.start()
            try:
                self.assertTrue(running.wait(timeout=5))
                before = _batch_snapshot(self.batch)
                with patch.object(studio_edits, "_move_to_trash", side_effect=PermissionError("旧 WAV 被占用")), \
                        patch.object(self.backend, "_remap_stt", wraps=self.backend._remap_stt) as remap, \
                        self.assertRaisesRegex(PermissionError, "旧 WAV 被占用"):
                    self.backend.split_segment("batch", {"ordinal": 1, "split_time": 1.5})
                remap.assert_not_called()
                self.assertEqual(_batch_snapshot(self.batch), before)
                self.assertFalse(review_store.edit_wal_path(self.batch).exists())
                self.assertEqual(self.backend._pending_stt[self.batch, relative], {2: token})
                lease, = json.loads(lease_path.read_bytes())["raw"]
                self.assertEqual((lease["ordinal"], lease["audio_rel"], lease["task_id"]), (2, relative, token.task_id))
            finally:
                release.set()
                worker.join(timeout=10)
        self.assertFalse(worker.is_alive())
        self.assertFalse(lease_path.exists())
        saved = json.loads(self.manifest.read_bytes())["sentences"]
        self.assertEqual([row["text"] for row in saved], ["甲乙丙", "第二句识别完成"])
        self.assertFalse(saved[1].get("stt_pending"))

    def _prepare_speaker_edit(self):
        speakers = [{"speaker_label": label, "rel_dir": label} for label in ("Alice", "Bob", "Carol")]
        for row, speaker in zip(self.rows, speakers):
            row["speaker_label"] = speaker["speaker_label"]
        self.manifest.write_bytes(json.dumps({"sentences": self.rows, "speakers": speakers}).encode("utf-8"))
        self.backend.save_review("batch", {"reviews": {"1": _review(revised_text="原声"), "2": _review(2)}})
        return _batch_snapshot(self.batch), review_store.review_path(self.batch).read_bytes()

    def test_case_only_rename_crash_restores_the_original_spelling(self):
        before, review = self._prepare_speaker_edit()
        self._crash_edit("speaker_rename")
        self.assertTrue(any(path.name.startswith(".speaker_rename_") for path in self.batch.iterdir()))
        self._reopen_after_crash(before, review)
        self.assertIn("Alice", {path.name for path in self.batch.iterdir()})

    def test_reassign_crash_after_first_move_recovers_both_same_named_wavs(self):
        before, review = self._prepare_speaker_edit()
        record = self._crash_edit("reassign")
        self.assertEqual(len(record["moved_paths"]), 2)
        self.assertEqual(len(list((self.batch / "Carol").rglob("*.wav"))), 1)
        detail = self._reopen_after_crash(before, review)
        self.assertEqual([item["speaker_label"] for item in detail["segments"]], ["Alice", "Bob"])

    def test_corpus_workers_recover_moved_audio_before_resolving_reviews(self):
        before, review = self._prepare_speaker_edit()
        source = str(self.batch)

        def master(audio, destination, **kwargs):
            shutil.copyfile(audio, destination)
            return {"output_lufs": -23.0, "target_reached": True}

        for operation in ("export_review", "merge"):
            with self.subTest(operation=operation):
                self._crash_edit("reassign")
                self.assertFalse((self.batch / self.rows[0]["audio_file"]).exists())
                archive = self.root / f"{operation}.zip"
                payload = {"destination": str(archive)}
                if operation == "export_review":
                    # A pre-recovery snapshot must not override the restored review or widen the selection.
                    payload.update(batch=source, manifest=json.loads(self.manifest.read_bytes()),
                                   reviews={"2": _review(2, revised_text="错误的中间稿")}, speaker_label_filter="Alice")
                    expected = [(1, "原声")]
                else:
                    payload["batches"] = [{"batch": source, "speakers": ["Alice", "Bob"]}]
                    expected = [(1, "原声"), (2, "甲乙丙")]
                with patch.object(dataset_merger, "master_loudness", side_effect=master), \
                        patch.object(dataset_merger, "_quality", return_value={"quality_grade": "Gold"}), \
                        patch.object(review_export, "_quality", return_value={"quality_grade": "Gold"}), \
                        patch("launcher.corpus_curation.acoustic_dimensions", return_value={}), \
                        self.assertLogs("launcher.studio_edits", level="WARNING"):
                    corpus_worker.execute(operation, payload)
                with zipfile.ZipFile(archive) as package:
                    clips = json.loads(package.read("dataset_report.json"))["clips"]
                    self.assertEqual([(clip["ordinal"], clip["text"]) for clip in clips], expected)
                    for clip in clips:
                        self.assertTrue(package.read(clip["path"]).startswith(b"RIFF"))
                self.assertEqual(_batch_snapshot(self.batch), before)
                self.assertEqual(review_store.review_path(self.batch).read_bytes(), review)
                self.assertFalse(review_store.edit_wal_path(self.batch).exists())
                self.assertFalse(review_store.busy_lease_path(self.batch).exists())

    def test_cross_directory_import_recovers_before_copying_moved_audio(self):
        before, review = self._prepare_speaker_edit()
        self._crash_edit("reassign")
        target = studio.StudioBackend(self.root / "second-install")
        self.addCleanup(target.close)
        copy = target._copy_imported_batch

        def copy_locked(src, dest):
            key = (os.getpid(), review_store.review_path(src).with_suffix(".lock"))
            self.assertIn(key, review_store._held_locks.paths)
            self.assertFalse(review_store.edit_wal_path(src).exists())
            copy(src, dest)

        with patch.object(target, "_copy_imported_batch", side_effect=copy_locked), \
                self.assertLogs("launcher.studio_edits", level="WARNING"):
            result = target.import_audio_folder(str(self.batch))
        self.assertEqual(result["imported_count"], 2)
        self.assertEqual(_batch_snapshot(self.batch), before)
        self.assertEqual(review_store.review_path(self.batch).read_bytes(), review)
        self.assertFalse(review_store.edit_wal_path(self.batch).exists())
        detail = target.batch_detail(result["name"])
        self.assertEqual(detail["reviews"]["1"]["revised_text"], "原声")
        self.assertEqual([s["relative"] for s in detail["segments"]], [row["audio_file"] for row in self.rows])
        for row in self.rows:
            audio = Path(row["audio_file"])
            self.assertEqual((target.output_root / result["name"] / audio).read_bytes(), before[audio])

    def test_read_only_import_never_skips_a_pending_journal_or_a_sharing_error(self):
        target = studio.StudioBackend(self.root / "second-install")
        self.addCleanup(target.close)

        def lock(batch):
            if batch == self.batch:
                raise error
            return review_store.batch_file_lock(batch)

        with patch.object(studio, "batch_file_lock", side_effect=lock):
            error = PermissionError(errno.EACCES, "共享冲突")
            with self.assertRaisesRegex(PermissionError, "共享冲突"):
                target.import_audio_folder(str(self.batch))
            error = OSError(errno.EROFS, "介质只读")
            self.assertEqual(target.import_audio_folder(str(self.batch))["imported_count"], 2)
            review_store.write_edit_wal(self.batch, {"unreadable": True})
            with self.assertRaisesRegex(OSError, "介质只读"):
                target.import_audio_folder(str(self.batch))
        self.assertTrue(review_store.edit_wal_path(self.batch).exists())
        self.assertEqual(len(list(target.output_root.iterdir())), 1)

    def test_undo_crash_during_partial_stage_removal_restores_split_and_trash(self):
        self.backend.save_review("batch", {"reviews": {"2": _review(2, revised_text="仍保留此句")}})
        record = self._crash_edit("undo")
        stage = self.batch / record["undo_stage_rel"]
        self.assertEqual(len(record["undo_staged_files"]), 2)
        self.assertEqual(len(list(stage.iterdir())), 1)
        detail = self._reopen_after_crash(_batch_snapshot(self.root / "before-undo"),
                                          (self.root / "before-undo.json").read_bytes())
        self.assertEqual(len(detail["segments"]), 3)
        self.assertEqual(detail["reviews"]["3"]["revised_text"], "仍保留此句")

    def test_invalid_wal_is_retained_and_checked_in_full_before_recovery(self):
        self.addCleanup(self.backend.close)
        journal = review_store.edit_wal_path(self.batch)
        captured = {}

        def fail_review(*args, **kwargs):
            captured.update(json.loads(journal.read_bytes()))
            raise PermissionError("标注被占用")

        before = _batch_snapshot(self.batch)
        with patch.object(studio, "write_review", side_effect=fail_review), self.assertRaises(PermissionError):
            self.backend.split_segment("batch", {"ordinal": 1, "split_time": 1.5})
        self.assertFalse(journal.exists())
        self.assertEqual(_batch_snapshot(self.batch), before)
        legacy = {key: value for key, value in captured.items() if key not in {"annotation_kind", "legacy_kind"}}
        legacy.update(annotation_path=str(review_store.review_path(self.batch)),
                      legacy_path=str(self.batch / "review_v2.json"))
        review_store.write_edit_wal(self.batch, legacy)
        with self.assertLogs("launcher.studio_edits", level="WARNING"):
            self.assertTrue(studio.recover_pending_edit_wal(self.batch))
        self.assertEqual(_batch_snapshot(self.batch), before)
        # A bad final path must not permit even the first deletion.
        captured["created_files"] = [self.rows[0]["audio_file"], "../outside.wav"]
        review_store.write_edit_wal(self.batch, captured)
        with self.assertLogs("launcher.studio_edits", level="ERROR"), self.assertRaises(ValueError):
            self.backend.batch_detail("batch")
        with self.assertLogs("launcher", level="WARNING") as messages:
            self.assertEqual(self.backend.batches(), [])
        self.assertTrue(any("读取或恢复批次 batch 失败" in message for message in messages.output))
        self.assertTrue(journal.is_file())
        self.assertEqual(_batch_snapshot(self.batch), before)

    def test_portable_legacy_review_is_confined_to_its_own_annotations_directory(self):
        batch = self.root / "custom" / "batch"
        shutil.copytree(self.batch, batch)
        primary = review_store.review_path(batch)
        primary.parent.mkdir(exist_ok=True)
        legacy = primary.with_name("batch.json")
        legacy.write_bytes(json.dumps({"batch_dir": str(batch), "reviews": {"1": _review()}}).encode("utf-8"))
        metadata = studio._snapshot_batch_metadata(batch)
        record = studio_edits._edit_wal(batch, "split", metadata, (), (), (), None, (), "")
        self.assertEqual((record["legacy_kind"], record["legacy_name"]), ("annotations_file", legacy.name))
        self.assertEqual(studio_edits._wal_metadata(batch, record)[2], (legacy, legacy.read_bytes()))
        for name in (primary.name, "../batch.json", "other.json", "batch.abcdef.json"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                studio_edits._wal_metadata(batch, dict(record, legacy_name=name))

    def test_flat_studio_modules_load_through_verified_finder_and_preserve_facade(self):
        root = Path(studio.__file__).resolve().parents[1]
        exports = {
            "preferences": ("HEX_COLOR", "_is_light_hex", "_relative_luminance"),
            "runtime": ("_WorkerJob", "_JobLimits"),
            "corpus": ("StudioCorpusMixin",),
            "transcription": ("_RawSTT", "_EffectiveSTT", "_STTBatchWrites", "_STT_FLUSH_INTERVAL"),
            "batches": ("_resolve_segment_video", "read_review", "write_review", "_BatchChanges"),
            "edits": ("_BatchUndoEntry", "_EditSource", "_structure_signature", "recover_pending_edit_wal"),
        }
        rels = frozenset(f"launcher/studio_{name}.py" for name in exports)
        package_spec = importlib.util.spec_from_file_location("package_resources", root / "scripts/package_resources.py")
        packager = importlib.util.module_from_spec(package_spec)
        with patch.object(sys, "path", sys.path.copy()):
            package_spec.loader.exec_module(packager)
        self.assertLessEqual(rels, set(app_updater.REQUIRED_PROGRAM_FILES))
        self.assertLessEqual(rels, set(packager.REQUIRED_RUNTIME_FILES))
        finder = app_entry._VerifiedResourceLauncherFinder(root, rels)
        self.assertFalse((root / "launcher" / "studio").is_dir())
        self.assertEqual(len(studio.StudioBackend.__bases__), len(exports))
        filenames = {entry.name for entry in (root / "launcher").iterdir()}
        for (name, symbols), mixin in zip(exports.items(), studio.StudioBackend.__bases__):
            fullname = f"launcher.studio_{name}"
            spec = finder.find_spec(fullname)
            self.assertIsNotNone(spec)
            path = Path(spec.origin)
            self.assertEqual(path.relative_to(root).as_posix(), f"launcher/studio_{name}.py")
            self.assertIn(path.name, filenames)
            self.assertEqual(mixin.__module__, fullname)
            self.assertIs(getattr(studio, mixin.__name__), mixin)
            original = sys.modules[fullname]
            for symbol in symbols:
                self.assertIs(getattr(studio, symbol), getattr(original, symbol))
            module = importlib.util.module_from_spec(spec)
            with patch.dict(sys.modules, {fullname: module}):
                spec.loader.exec_module(module)
            self.assertEqual(getattr(module, mixin.__name__).__module__, fullname)

    def test_vulkan_review_is_ready_but_full_extraction_needs_python(self):
        model = studio.ASR_BY_ID["whisper_turbo_vulkan"]
        assets = dict.fromkeys(model["component_keys"], True)
        request = {"targets": [str(self.batch / self.rows[0]["audio_file"])],
                   "options": {"use_stt": True, "use_diarization": False, "asr_model": model["id"]}}
        with patch.object(studio, "discover_python", return_value=None), \
                patch.object(studio, "scan_assets", return_value=(assets, [])):
            result = self.backend.start_job(request)
        self.assertTrue(result["missing_runtime"])
        self.assertEqual(result["missing_components"], [])
        self.assertEqual(result["reason"], "Vulkan 引擎已就绪（可用于审听台词识别），"
                                           "但运行完整音视频提取流水线仍需先安装 Python / PyTorch 运行环境")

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
            runner.side_effect = RuntimeError("导出任务失败")
            with self.assertRaisesRegex(RuntimeError, "导出任务失败"):
                self.backend.merge_corpus({"batches": batches, "destination": dest, "options": {"export_format": "rvc"}})
        self.assertFalse(self.backend._busy_batches)
        self.assertFalse(list((self.root / "annotations").glob("*.busy.json")))

    def test_other_process_export_and_merge_allow_reads_but_block_edits_until_release_or_exit(self):
        self.addCleanup(self.backend.close)
        other = self.batch.with_name("other")
        shutil.copytree(self.batch, other)
        self.backend.save_review("batch", {"reviews": {"1": _review()}})
        ctx = multiprocessing.get_context("spawn")
        for operation in ("export_review", "merge"):
            with self.subTest(operation=operation):
                ready, release = ctx.Event(), ctx.Event()
                process = ctx.Process(target=_hold_corpus_task, args=(str(self.root), operation, ready, release))
                process.start()
                sources = [self.batch, other] if operation == "merge" else [self.batch]
                try:
                    self.assertTrue(ready.wait(timeout=20))
                    self.assertEqual({item["name"] for item in self.backend.batches()}, {"batch", "other"})
                    for source in sources:
                        lease = review_store.busy_lease_path(source)
                        self.assertEqual(lease.parent, self.root / "annotations")
                        self.assertEqual({entry["pid"] for entry in json.loads(lease.read_bytes())}, {process.pid})
                        self.assertEqual(len(self.backend.batch_detail(source.name)["segments"]), 2)
                        with self.assertRaisesRegex(ValueError, "导出或合批"):
                            self.backend.split_segment(source.name, {"ordinal": 1, "split_time": 1.5})
                        with self.assertRaisesRegex(ValueError, "导出或合批"):
                            self.backend.save_review(source.name, {"reviews": {}})
                    self.assertTrue(process.is_alive(), "读取批次被阻塞至导出超时")
                finally:
                    release.set()
                    process.join(timeout=10)
                    if process.is_alive():
                        process.terminate()
                        process.join()
                    exitcode = process.exitcode
                    process.close()
                self.assertEqual(exitcode, 42 if operation == "merge" else 0)
                for source in sources:
                    lease = review_store.busy_lease_path(source)
                    self.assertEqual(lease.exists(), operation == "merge")
                    self.backend.save_review(source.name, {"reviews": {"1": _review()}})
                    self.assertFalse(lease.exists())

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
