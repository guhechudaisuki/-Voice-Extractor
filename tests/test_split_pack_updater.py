"""Offline split-archive updates and frozen first-install transactions."""
from __future__ import annotations

import hashlib
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec, spec_from_file_location
import io
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if not sys.path or sys.path[0] != str(ROOT):
    sys.path.insert(0, str(ROOT))

from launcher import app_entry, app_updater as updater, desktop_bootstrap, portable_resources as portable
from launcher import release_manifest, runtime_profile, studio_backend, studio_server


def metadata(data, **extra):
    return dict(sha256=hashlib.sha256(data).hexdigest(), size=len(data), **extra)


def archive(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as package:
        for name, content in files.items():
            package.writestr(zipfile.ZipInfo(name), content)
    return stream.getvalue()


def snapshot(directory):
    return {p.relative_to(directory).as_posix(): p.read_bytes() if p.is_file() else None
            for p in directory.rglob("*")}


def frozen_archive(build):
    code = compile(f"APP_BUILD = {build}\nraise AssertionError('must not run')\n",
                   "<frozen launcher.app_updater>", "exec")
    return SimpleNamespace(extract=Mock(return_value=code))


class PyiFrozenLoader:
    def __init__(self, archive):
        self._pyz_archive = archive

    def get_code(self, fullname):
        return self._pyz_archive.extract(fullname)


class PyiFrozenFinder:
    def __init__(self, loader=None):
        self.loader = loader

    def find_spec(self, fullname):
        if self.loader is None:
            raise ModuleNotFoundError(fullname)
        return ModuleSpec(fullname, self.loader)


class SplitPackTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.resource = self.root / "resource"
        self.resource.mkdir()
        self.marker = self.resource / "program_manifest.json"
        self.state = self.resource / "update_state.json"
        self.requests = []
        self.sources = {}
        self.report = Mock()
        self.start(patch.object(sys, "frozen", True, create=True))
        self.start(patch.dict(vars(release_manifest), BUILTIN_EXE_BUILD=updater.APP_BUILD))
        self.start(patch.object(runtime_profile, "inspect_installed_runtime", return_value={}))
        self.fetch = self.start(patch.object(updater, "fetch_remote_manifest"))
        self.start(patch.object(updater, "_urlopen", side_effect=self.open_source))
        self.start(patch.object(updater, "_use_curl", return_value=False))
        self.start(patch.object(updater.time, "sleep"))
        self.start(patch.object(portable.urllib.request, "urlopen", side_effect=self.open_source))

    def start(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def open_source(self, request, timeout):
        self.requests.append(request.full_url)
        content = self.sources[request.full_url]
        if isinstance(content, Exception):
            raise content
        response = io.BytesIO(content)
        response.getcode = lambda: 200
        response.headers = {"Content-Length": str(len(content))}
        return response

    def source(self, name, content):
        url = "https://offline.invalid/" + name
        self.sources[url] = content
        return metadata(content, url=url)

    def manifest(self, files, **extra):
        return dict(version="1.4.1", build=updater.APP_BUILD + 1, files=files, **extra)

    def tool_release(self):
        self.tools = {"tools/ffmpeg.exe": b"new ffmpeg", "tools/ffprobe.exe": b"new probe"}
        self.pack = self.source("tools.zip", archive(self.tools))
        self.full = self.source("full.zip", archive({**self.tools, "other": b"not needed"}))
        return self.manifest({rel: metadata(data, pack="tools", in_full_archive=True)
                              for rel, data in self.tools.items()},
                             packs={"tools": self.pack}, full_archive=self.full)

    def program_release(self, updater_source=None):
        manifest = self.tool_release()
        hot = {rel: rel.encode("utf-8") for rel in updater.REQUIRED_PROGRAM_FILES if rel not in self.tools}
        hot.update({"launcher/web/index.html": b"<html>Studio</html>", "launcher/web/review/UI.js": b"render()",
                    "launcher/web/ignored.py": b"# not a launcher module"})
        if updater_source is not None:
            hot["launcher/app_updater.py"] = updater_source
        theme = {"themes/bg.webp": b"image"}
        labels = "models/panns/class_labels_indices.csv"
        self.program = {**hot, **self.tools, **theme, labels: b"labels"}
        self.patch = self.source("patch.zip", archive(hot))
        self.theme = self.source("themes.zip", archive(theme))
        self.direct = self.source(labels, self.program[labels])
        self.baseline = self.source("VoiceExtractor_resources.zip", archive(self.program))
        self.start(patch.object(portable, "RESOURCE_URL", self.baseline["url"]))
        self.start(patch.object(portable, "RESOURCE_SHA256", self.baseline["sha256"]))
        manifest.update(resource_archive=self.baseline, full_archive=self.baseline, patch_archive=self.patch,
                        commit="offline")
        manifest["packs"]["themes"] = self.theme
        manifest["files"].update({rel: metadata(data, in_patch=True) for rel, data in hot.items()})
        manifest["files"].update({rel: metadata(data, pack="themes") for rel, data in theme.items()})
        manifest["files"][labels] = self.direct
        for rel in (*updater.REQUIRED_MODEL_FILES, *updater.SKIP_MANIFEST_SYNC_FILES,
                    "python/embedded.exe", "voice_extractor_settings.json"):
            manifest["files"][rel] = metadata(b"not program content", in_full_archive=True)
        self.fetch.return_value = manifest
        return manifest

    def legacy_release(self, updater_source=None):
        self.program_release(updater_source)
        manifest = self.manifest({rel: metadata(body) for rel, body in self.program.items()},
                                 resource_archive=self.baseline)
        self.fetch.return_value = manifest
        return manifest

    def assert_launcher_hashes(self, state):
        expected = {p for p in self.program if p.startswith("launcher/") and p.endswith(".py")
                    and not p.startswith("launcher/web/")}
        expected.update(("launcher/web/index.html", "launcher/web/review/UI.js"))
        self.assertEqual(state["launcher_hashes"], {
            p: metadata((self.resource / p).read_bytes())["sha256"] for p in expected
        })

    def test_theme_export_requires_json_before_replacing_an_existing_file(self):
        backend = studio_backend.StudioBackend(self.root)
        self.start(patch.dict(os.environ, VOICE_EXTRACT_DATA_ROOT=str(self.root)))
        for name in ("theme.txt", "theme.exe", "theme"):
            with self.subTest(name=name):
                dest = self.root / name
                dest.write_bytes(b"original")
                with self.assertRaisesRegex(ValueError, r"外观预设导出路径必须为 \.json 文件"):
                    backend.export_theme_preset(str(dest), {})
                self.assertEqual(dest.read_bytes(), b"original")
        for name in ("theme.json", "theme.JSON"):
            dest = self.root / name
            backend.export_theme_preset(str(dest), {"name": "测试预设"})
            self.assertEqual(json.loads(dest.read_text(encoding="utf-8"))["name"], "测试预设")

    def test_studio_update_check_repairs_same_build_only_when_requested(self):
        backend = studio_backend.StudioBackend(self.root)
        rel = "launcher/web/index.html"
        manifest = self.manifest({rel: self.source(rel, b"restored")})
        manifest["build"] = updater.APP_BUILD
        self.marker.write_text(json.dumps({"files": [rel]}), encoding="utf-8")
        self.start(patch.object(studio_backend, "fetch_remote_manifest", return_value=manifest))
        plan = self.start(patch.object(studio_backend, "compute_update_plan", wraps=updater.compute_update_plan))
        normal = backend.check_updates()
        self.assertIs(normal["repair_mode"], False)
        self.assertIs(normal["repair_verified"], False)
        self.assertEqual(normal["changed_files"], [])
        plan.assert_called_once_with(self.root, manifest, allow_repair=False)
        repaired = backend.check_updates(allow_repair=True)
        plan.assert_called_with(self.root, manifest, allow_repair=True)
        self.assertIs(repaired["repair_mode"], True)
        self.assertIs(repaired["repair_verified"], True)
        self.assertEqual([item["path"] for item in repaired["changed_files"]], [rel])

        handler = object.__new__(studio_server.StudioRequestHandler)
        handler.server = SimpleNamespace(backend=backend)
        handler.command = "GET"
        handler._auth = Mock()
        handler._json = Mock()
        for query, expected in (("?repair=1", True), ("?repair=%20YES%20", True), ("", False)):
            with self.subTest(query=query):
                handler.path = "/api/updates/check" + query
                handler.do_GET()
                status, response = handler._json.call_args.args
                self.assertEqual(status, 200, response)
                self.assertIs(response["data"]["repair_mode"], expected)
                plan.assert_called_with(self.root, manifest, allow_repair=expected)
        self.assertEqual(self.requests, [])

        # The last request was a silent check. The earlier repair must still be ready to apply.
        plan.reset_mock()
        self.start(patch.object(backend, "_background_task", side_effect=lambda name, event, work: work(self.report)))
        url = manifest["files"][rel]["url"]
        with patch.dict(self.sources, {url: OSError("下载中断")}), self.assertRaisesRegex(OSError, "下载中断"):
            backend.apply_updates({"allow_repair": True})
        plan.assert_not_called()
        result = backend.apply_updates({"allow_repair": True})
        plan.assert_called_once_with(self.root, manifest, allow_repair=True)
        self.assertEqual(result["updated_files"], 1)
        self.assertEqual((self.resource / rel).read_bytes(), b"restored")

        for hashes in (None, {rel: "0" * 64}):
            with self.subTest(launcher_hashes=hashes):
                state = updater.load_update_state(self.root)
                if hashes is None:
                    state.pop("launcher_hashes")
                else:
                    state["launcher_hashes"] = hashes
                updater.save_update_state(self.root, state)
                self.requests.clear()
                result = backend.check_updates(allow_repair=True)
                self.assertEqual([item["path"] for item in result["changed_files"]], [rel])
                self.assertTrue(result["has_code_update"])
                backend.apply_updates({"allow_repair": True})
                self.assertEqual(self.requests, [])
                self.assertEqual(updater.load_update_state(self.root)["launcher_hashes"],
                                 {rel: manifest["files"][rel]["sha256"]})

        manifest["build"] = updater.APP_BUILD - 1
        skipped = backend.check_updates(allow_repair=True)
        self.assertIs(skipped["repair_verified"], False)
        self.assertIn("低于本地", skipped["repair_skip_reason"])

    def test_explicit_repair_rehashes_same_size_files_with_unchanged_mtime(self):
        manifest = self.program_release()
        live = self.root / "VoiceExtractor.exe"
        live.write_bytes(b"shell")
        manifest["exe"] = dict(self.source("shell.exe", b"shell"), build=updater.APP_BUILD)
        portable.ensure_program_files(self.root, self.report)
        self.assertFalse(updater.compute_update_plan(self.root, manifest).has_code_update)

        damaged = ("desktop_worker.py", "launcher/web/index.html", "tools/ffmpeg.exe")
        paths = [live, *(self.resource / rel for rel in damaged)]
        for path in paths:
            info = path.stat()
            path.write_bytes(b"!" + path.read_bytes()[1:])
            os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))

        with patch.object(updater, "sha256_file", wraps=updater.sha256_file) as digest:
            normal = updater.compute_update_plan(self.root, manifest, allow_repair=False)
            self.assertFalse(normal.has_code_update)
            digest.assert_not_called()
        repair = updater.compute_update_plan(self.root, manifest, allow_repair=True)
        self.assertCountEqual([delta.path for delta in repair.changed_files], damaged)
        self.assertEqual(repair.exe_update.sha256, manifest["exe"]["sha256"])
        cache = updater.load_update_state(self.root)["stat_cache"]
        for path in paths:
            self.assertEqual(cache[path.relative_to(self.root).as_posix()][2], updater.sha256_file(path))

    def test_direct_model_downloads_require_sha256(self):
        direct = {spec.key: spec.files for spec in desktop_bootstrap.COMPONENTS if spec.kind == "direct"}
        self.assertTrue({"uvr_model", "sv_model", "wavlm_model", "panns_model", "sensevoice_small"} <= direct.keys())
        for key, files in direct.items():
            self.assertTrue(files, key)
            for item in files:
                with self.subTest(component=key, filename=item.filename):
                    self.assertRegex(item.expected_hash or "", r"^[0-9a-fA-F]{64}$")

    def queued_stt_batch(self, *, reviews=None, flush_interval=60.0):
        backend = studio_backend.StudioBackend(self.root)
        self.addCleanup(backend.close)
        batch = backend.output_root / "batch"
        batch.mkdir(parents=True)
        rows = [dict(audio_file=f"{i}.wav", accepted=True, start=i, end=i + 1, text="旧稿") for i in range(1, 16)]
        for row in rows:
            (batch / row["audio_file"]).touch()
        manifest = batch / "batch_manifest.json"
        manifest.write_text(json.dumps({"sentences": rows}), encoding="utf-8")
        if reviews:
            studio_backend.write_review(batch, {"reviews": reviews})
        settings = {"asr_engine": "openai_api", "stt_language": "zh"}
        self.start(patch.object(backend, "_stt_selection", return_value=(settings, [], True)))
        self.start(patch.object(backend, "_stt_ffmpeg"))
        self.start(patch.object(backend, "_ensure_stt_consumer"))
        self.start(patch.object(backend, "_request_stt", side_effect=lambda path, *_: {"text": f"新稿{path.stem}"}))
        self.start(patch.object(studio_backend, "_STT_FLUSH_INTERVAL", flush_interval))
        queued = backend.transcribe_batch_segments(batch.name, {"scope": "all_missing", "force": True})
        self.assertEqual(queued["queued"], len(rows))
        return backend, manifest

    def test_batch_stt_coalesces_manifest_without_overrides(self):
        backend, manifest = self.queued_stt_batch()
        with patch.object(studio_backend, "_atomic_json", wraps=studio_backend._atomic_json) as writes:
            backend._stt_queue.put(None)
            backend._consume_stt()
        self.assertEqual(writes.call_count, 2)
        rows = json.loads(manifest.read_text(encoding="utf-8"))["sentences"]
        self.assertEqual([row["text"] for row in rows], [f"新稿{i}" for i in range(1, 16)])

    def test_forced_stt_keeps_manual_text_when_manifest_write_fails(self):
        manual = dict(ordinal=1, filename="1.wav", label="correct", revised_text="人工修订")
        backend, manifest = self.queued_stt_batch(reviews={"1": manual})
        batch = manifest.parent
        token = backend._pending_stt[batch, "1.wav"][1]
        original = studio_backend.review_path(batch).read_bytes()
        with patch.object(studio_backend, "_atomic_json", side_effect=OSError("清单写入失败")), \
                self.assertRaisesRegex(OSError, "清单写入失败"):
            backend._stt_segment(batch, "1.wav", 1, token, force=token.force)
        self.assertEqual(studio_backend.review_path(batch).read_bytes(), original)
        self.assertEqual(studio_backend.read_review(batch)["reviews"]["1"]["revised_text"], "人工修订")

    def test_forced_stt_commits_each_override_and_coalesces_feedback(self):
        reviews = {str(i): dict(ordinal=i, filename=f"{i}.wav", label="correct", revised_text="旧标注")
                   for i in range(1, 16)}
        backend, manifest = self.queued_stt_batch(reviews=reviews)
        events = backend.events.subscribe()
        writes = self.start(patch.object(studio_backend, "_atomic_json", wraps=studio_backend._atomic_json))
        feedback = self.start(patch.object(studio_backend, "sync_reviews"))
        backend._stt_queue.put(None)
        backend._consume_stt()
        self.assertEqual(writes.call_count, len(reviews))
        self.assertEqual(feedback.call_count, 2)
        rows = json.loads(manifest.read_text(encoding="utf-8"))["sentences"]
        self.assertEqual([row["text"] for row in rows], [f"新稿{i}" for i in range(1, 16)])
        self.assertFalse(any(row.get("stt_pending") for row in rows))
        saved = studio_backend.read_review(manifest.parent)
        self.assertFalse(any("revised_text" in item for item in saved["reviews"].values()))
        for i in range(1, 16):
            for status in ("running", "done"):
                name, event = events.get_nowait()
                self.assertEqual((name, event["ordinal"], event["status"]), ("segment_stt", i, status))
            self.assertEqual(event["review_revision"], i + 1)
        self.assertEqual(event["review_revision"], saved["revision"])

    def test_batch_stt_deadline_flushes_while_the_next_result_is_outstanding(self):
        backend, manifest = self.queued_stt_batch(flush_interval=0.05)
        saved = threading.Event()
        write = studio_backend._atomic_json

        def record_save(path, data):
            write(path, data)
            saved.set()

        token = backend._pending_stt[manifest.parent, "1.wav"][1]
        with patch.object(studio_backend, "_atomic_json", side_effect=record_save):
            backend._stt_segment(manifest.parent, "1.wav", 1, token, force=token.force)
            self.assertTrue(saved.wait(timeout=3), "转写仍在排队时未按时写入清单")
        rows = json.loads(manifest.read_text(encoding="utf-8"))["sentences"]
        self.assertEqual(rows[0]["text"], "新稿1")
        self.assertTrue(rows[1]["stt_pending"])

    def test_batch_stt_flushes_before_detail_save_and_close_while_work_remains(self):
        backend, manifest = self.queued_stt_batch()
        batch = manifest.parent
        manual = dict(ordinal=1, filename="1.wav", label="correct", revised_text="人工修订")
        for i in range(1, 10):
            relative = f"{i}.wav"
            token = backend._pending_stt[batch, relative][i]
            backend._stt_segment(batch, relative, i, token, force=token.force)
            if i == 3:
                detail = backend.batch_detail(batch.name)
                self.assertEqual(detail["segments"][i - 1]["text"], f"新稿{i}")
            elif i == 6:
                backend.save_review(batch.name, {"reviews": {"1": manual}, "manual_text_ordinals": [1]})
            elif i == 9:
                backend.close()
            else:
                continue
            rows = json.loads(manifest.read_text(encoding="utf-8"))["sentences"]
            self.assertEqual([row["text"] for row in rows[:i]], [f"新稿{j}" for j in range(1, i + 1)])
            self.assertFalse(any(row.get("stt_pending") for row in rows[:i]))
            if i == 9:
                self.assertFalse(any(row.get("stt_pending") for row in rows[i:]))
            else:
                self.assertTrue(all(row.get("stt_pending") for row in rows[i:]))
        self.assertEqual(studio_backend.read_review(batch)["reviews"]["1"], {**manual, "audio_rel": "1.wav"})

    def test_manifest_rejects_unsafe_or_inconsistent_pack_metadata(self):
        manifest = self.tool_release()
        self.assertIs(updater.validate_manifest(manifest), manifest)
        for packs in ([], {"tools": self.pack, "../tools": self.pack}, {"tools": self.pack, "a" * 65: self.pack},
                      {"tools": None},
                      *({"tools": {**self.pack, key: value}} for key, value in (
                          ("url", "file:///tools.zip"), ("url", "https:///missing-host"),
                          ("sha256", "g" * 64), ("sha256", "A" * 64), ("size", -1), ("size", True),
                          ("size", "12")))):
            with self.subTest(packs=packs), self.assertRaises(ValueError):
                updater.validate_manifest({**manifest, "packs": packs})
        for ref in ("unknown", 7, ["tools"]):
            with self.subTest(ref=ref), self.assertRaises(ValueError):
                updater.validate_manifest({**manifest, "files": {"a": metadata(b"a", pack=ref)}})
        legacy = self.manifest({"a": metadata(b"a")}, packs=None)
        self.assertIs(updater.validate_manifest(legacy), legacy)

    def test_manifest_rejects_case_collisions_and_unloadable_launcher_paths(self):
        with self.assertRaisesRegex(ValueError, "大小写冲突路径"):
            updater.validate_manifest(self.manifest({"Image.png": metadata(b"a"), "image.png": metadata(b"b")}))
        for name in ("launcher/Voice_Extractor_Desktop.py", "Launcher/app.py", "launcher/Panel.PY"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "启动器模块完整路径必须为小写"):
                updater.validate_manifest(self.manifest({name: metadata(b"module")}))

    def test_planner_counts_shared_packs_once_and_excludes_them_from_patch_selection(self):
        manifest = self.tool_release()
        theme = self.source("themes.zip", archive({"theme": b"bg"}))
        manifest["packs"]["themes"] = theme
        manifest["patch_archive"] = self.source("patch.zip", archive({"theme": b"bg"}))
        manifest["files"]["theme"] = metadata(b"bg", in_patch=True, pack="themes")
        manifest["files"]["small"] = dict(self.source("small", b"raw"), in_patch="true")
        plan = updater.compute_update_plan(self.root, manifest)
        self.assertFalse(next(f for f in plan.changed_files if f.path == "small").in_patch)
        self.assertFalse(plan.use_patch_archive)
        self.assertEqual(plan.download_bytes, self.pack["size"] + theme["size"] + 3)

    def test_same_build_tool_repair_needs_only_one_pack_and_no_full_archive(self):
        manifest = self.tool_release()
        manifest.pop("full_archive")
        manifest["build"] = updater.APP_BUILD
        for meta in manifest["files"].values():
            meta.pop("in_full_archive")
        self.marker.write_text(json.dumps({"files": sorted(self.tools)}), encoding="utf-8")
        probe = self.resource / "tools/ffprobe.exe"
        probe.parent.mkdir()
        probe.write_bytes(b"damaged")
        plan = updater.compute_update_plan(self.root, manifest)
        self.assertFalse(plan.update_resources)
        self.assertEqual([(d.path, d.action) for d in plan.changed_files],
                         [("tools/ffmpeg.exe", "add"), ("tools/ffprobe.exe", "modify")])
        result = updater._apply_code_update(self.root, plan, self.report)
        self.assertEqual(self.requests, [self.pack["url"]])
        self.assertFalse(result["launcher_updated"])
        self.assertEqual({rel: (self.resource / rel).read_bytes() for rel in self.tools}, self.tools)

    def test_bad_pack_or_bad_member_never_falls_back_or_publishes(self):
        manifest = self.tool_release()
        first = self.resource / "tools/ffmpeg.exe"
        first.parent.mkdir()
        first.write_bytes(b"installed")
        wrong_member = archive({**self.tools, "tools/ffprobe.exe": b"BAD probe"})
        for checked_archive in (False, True):
            with self.subTest(archive_hash_ok=checked_archive):
                self.sources[self.pack["url"]] = wrong_member
                if checked_archive:
                    self.pack.update(metadata(wrong_member))
                plan = updater.compute_update_plan(self.root, manifest)
                self.requests.clear()
                with self.assertRaises(updater._ChecksumMismatchError):
                    updater._apply_code_update(self.root, plan, self.report)
                self.assertEqual(self.requests, [self.pack["url"]])
                self.assertEqual(first.read_bytes(), b"installed")
                self.assertFalse(first.with_name("ffprobe.exe").exists())

    def test_pack_io_failure_uses_verified_full_archive(self):
        manifest = self.tool_release()
        for rel in updater.REQUIRED_PROGRAM_FILES:
            if rel not in self.tools:
                installed = self.resource / rel
                installed.parent.mkdir(parents=True, exist_ok=True)
                installed.write_bytes(b"installed")
                manifest["files"][rel] = metadata(b"installed")
        self.sources[self.pack["url"]] = OSError("offline")
        plan = updater.compute_update_plan(self.root, manifest)
        updater._apply_code_update(self.root, plan, self.report)
        self.assertEqual(self.requests, [self.pack["url"]] * 3 + [self.full["url"]])
        self.assertEqual({rel: (self.resource / rel).read_bytes() for rel in self.tools}, self.tools)
        self.assertFalse((self.resource / "other").exists())

    def test_pack_io_failure_requires_a_source_for_every_member(self):
        pack = self.source("cold.zip", b"unreachable")
        self.sources[pack["url"]] = OSError("offline")
        direct = self.source("raw", b"raw")
        module = "launcher/panel.py"
        files = {module: metadata(b"code", pack="cold"), "asset": dict(direct, pack="cold")}
        manifest = self.manifest(files, packs={"cold": pack})
        with self.assertRaisesRegex(OSError, "offline"):
            updater._apply_code_update(self.root, updater.compute_update_plan(self.root, manifest), self.report)
        self.assertNotIn(direct["url"], self.requests)
        files[module]["in_patch"] = True
        patch_meta = self.source("patch.zip", archive({module: b"code"}))
        manifest["patch_archive"] = patch_meta
        result = updater._apply_code_update(self.root, updater.compute_update_plan(self.root, manifest), self.report)
        self.assertTrue(result["launcher_updated"])
        self.assertEqual(self.requests[-2:], [patch_meta["url"], direct["url"]])
        self.assertEqual((self.resource / module).read_bytes(), b"code")
        self.assertEqual((self.resource / "asset").read_bytes(), b"raw")

    def test_launcher_case_rename_alone_requests_reload(self):
        old, new = "launcher/Panel.PY", "launcher/panel.py"
        (self.resource / "launcher").mkdir()
        (self.resource / old).write_bytes(b"same")
        self.marker.write_text(json.dumps({"files": [old]}), encoding="utf-8")
        manifest = self.manifest({new: metadata(b"same")})
        plan = updater.compute_update_plan(self.root, manifest)
        self.assertEqual(plan.changed_files, [])
        result = updater._apply_code_update(self.root, plan, self.report)
        self.assertTrue(result["launcher_updated"])
        self.assertEqual(self.requests, [])

    def test_hot_launcher_verifies_modules_and_web_assets_before_activation(self):
        self.start(patch.dict(sys.modules))
        self.start(patch.object(sys, "meta_path", sys.meta_path[:]))
        entry = "launcher/voice_extractor_desktop.py"
        asset = "launcher/web/index.html"
        web = self.resource / "launcher/web"
        web.mkdir(parents=True)
        files = {entry: b"# desktop", asset: b"<html>Studio</html>", "launcher/web/app.js": b"render()"}
        for rel, data in files.items():
            (self.resource / rel).write_bytes(data)
        hashes = {rel: metadata(data)["sha256"] for rel, data in files.items()}
        build = updater.APP_BUILD + 1
        updater.save_update_state(self.root, dict(build=build, launcher_hashes=hashes))
        release_manifest.HOT_LAUNCHER_ACTIVE = True
        release_manifest.HOT_WEB_ROOT = str(web)

        for rel, data in files.items():
            with self.subTest(damaged=rel), patch.dict(vars(release_manifest)):
                (self.resource / rel).write_bytes(b"damaged")
                with self.assertLogs(app_entry.__name__, level="WARNING") as logs:
                    self.assertFalse(app_entry._activate_hot_updated_launcher(self.root, updater.APP_BUILD))
                self.assertIn(rel, logs.output[0])
                self.assertIn("SHA-256", logs.output[0])
                self.assertIs(release_manifest.HOT_LAUNCHER_ACTIVE, False)
                self.assertIsNone(release_manifest.HOT_WEB_ROOT)
            (self.resource / rel).write_bytes(data)

        self.assertFalse(app_entry._activate_hot_updated_launcher(self.root, build))
        self.assertIs(release_manifest.HOT_LAUNCHER_ACTIVE, False)
        self.assertIsNone(release_manifest.HOT_WEB_ROOT)
        self.assertTrue(app_entry._activate_hot_updated_launcher(self.root, updater.APP_BUILD))
        self.assertIs(sys.modules["launcher.release_manifest"], release_manifest)
        self.assertIs(release_manifest.HOT_LAUNCHER_ACTIVE, True)
        self.assertEqual(release_manifest.HOT_WEB_ROOT, str(web.resolve()))
        self.assertEqual(sys.meta_path[0].verified_rels, {entry})

    def test_hot_launcher_logs_invalid_state_and_requires_index_even_for_legacy_hashes(self):
        self.start(patch.dict(sys.modules))
        self.start(patch.object(sys, "meta_path", sys.meta_path[:]))
        entry = "launcher/voice_extractor_desktop.py"
        web = self.resource / "launcher/web"
        web.mkdir(parents=True)
        (self.resource / entry).write_bytes(b"# desktop")
        modules = {entry: metadata(b"# desktop")["sha256"]}
        current = {**modules, "launcher/web/index.html": metadata(b"Studio")["sha256"]}

        def state(hashes):
            return json.dumps(dict(build=updater.APP_BUILD + 1, launcher_hashes=hashes))

        for data, reason in (
            ("{", "JSONDecodeError"),
            ("[]", "JSON 对象"),
            (state(modules), "launcher/web/index.html"),
            (state(current), "launcher/web/index.html"),
        ):
            with self.subTest(state=data):
                self.state.write_text(data, encoding="utf-8")
                release_manifest.HOT_LAUNCHER_ACTIVE = True
                release_manifest.HOT_WEB_ROOT = str(web)
                with self.assertLogs(app_entry.__name__, level="WARNING") as logs:
                    self.assertFalse(app_entry._activate_hot_updated_launcher(self.root, updater.APP_BUILD))
                self.assertIn(reason, logs.output[0])
                self.assertIs(release_manifest.HOT_LAUNCHER_ACTIVE, False)
                self.assertIsNone(release_manifest.HOT_WEB_ROOT)
        self.assertIn("JSONDecodeError", (self.root / "logs/desktop_startup.log").read_text(encoding="utf-8"))
        (web / "index.html").write_bytes(b"Studio")
        self.state.write_text(state(modules), encoding="utf-8")
        self.assertTrue(app_entry._activate_hot_updated_launcher(self.root, updater.APP_BUILD))

    def test_frozen_web_root_follows_activation_even_with_update_hashes_on_disk(self):
        bundle = self.root / "_MEIPASS"
        builtin_web = bundle / "launcher/web"
        hot_web = self.resource / "launcher/web"
        for web in (builtin_web, hot_web):
            web.mkdir(parents=True)
            (web / "index.html").write_bytes(b"Studio")
        self.start(patch.object(sys, "executable", str(self.root / "VoiceExtractor.exe")))
        self.start(patch.object(sys, "_MEIPASS", str(bundle), create=True))
        updater.save_update_state(self.root, dict(build=updater.APP_BUILD + 1, launcher_hashes={
            "launcher/voice_extractor_desktop.py": metadata(b"# desktop")["sha256"],
        }))

        for active, module_web, expected in (
            (False, builtin_web, builtin_web),
            (False, hot_web, builtin_web),
            (True, builtin_web, hot_web),
            (None, builtin_web, builtin_web),
            (None, hot_web, builtin_web),
        ):
            module = module_web.parent / "studio_server.py"
            with self.subTest(active=active, module=module), patch.object(studio_server, "__file__", str(module)):
                if active is None:
                    vars(release_manifest).pop("HOT_LAUNCHER_ACTIVE", None)
                    vars(release_manifest).pop("HOT_WEB_ROOT", None)
                else:
                    release_manifest.HOT_LAUNCHER_ACTIVE = active
                    release_manifest.HOT_WEB_ROOT = str(hot_web)
                self.assertEqual(studio_server.default_web_root(), expected)

        finder = app_entry._VerifiedResourceLauncherFinder(self.resource, frozenset({"launcher/studio_server.py"}))
        with patch.object(sys, "meta_path", [finder, *sys.meta_path]), \
                patch.object(studio_server, "__file__", str(hot_web.parent / "studio_server.py")):
            self.assertEqual(studio_server.default_web_root(), hot_web)
            (hot_web / "index.html").unlink()
            self.assertEqual(studio_server.default_web_root(), builtin_web)

    def test_required_worker_cannot_be_removed_by_manifest_or_stale_plan(self):
        manifest = self.program_release()
        portable.ensure_program_files(self.root, self.report)
        manifest["build"] += 1
        worker = "desktop_worker.py"
        meta = manifest["files"].pop(worker)
        with self.assertRaisesRegex(ValueError, "更新清单缺少必要运行文件：desktop_worker.py"):
            updater.compute_update_plan(self.root, manifest)

        # A stale plan must not bypass the second check at publication time.
        manifest["files"][worker] = meta
        plan = updater.compute_update_plan(self.root, manifest)
        plan.manifest["files"].pop(worker)
        plan.removed_files.append(worker)
        before = self.marker.read_bytes(), self.state.read_bytes()
        for update_resources in (True, False):
            with self.subTest(update_resources=update_resources):
                plan.update_resources = update_resources
                if not update_resources:
                    plan.remote_build = plan.current_build
                    self.marker.unlink()
                with self.assertRaisesRegex(ValueError, "拒绝删除必要运行文件：desktop_worker.py"):
                    updater.apply_update_plan(self.root, plan)
                self.assertEqual((self.resource / worker).read_bytes(), self.program[worker])
                self.assertEqual(self.state.read_bytes(), before[1])
                if update_resources:
                    self.assertEqual(self.marker.read_bytes(), before[0])
                else:
                    self.assertFalse(self.marker.exists())

    def test_frozen_importer_reads_only_the_literal_build_without_running_the_module(self):
        del release_manifest.BUILTIN_EXE_BUILD
        shell = updater.APP_BUILD
        self.start(patch.object(updater, "APP_BUILD", shell + 1))
        code = compile(f"APP_BUILD = True\nother = 12345\nAPP_BUILD = other\nAPP_BUILD = {shell}\n"
                       "raise AssertionError('must not run')\n", "<frozen launcher.app_updater>", "exec")

        class PyiFrozenImporter:
            find_spec = Mock(return_value=None)
            get_code = Mock(return_value=code)

        finder = PyiFrozenImporter()
        with patch.object(sys, "meta_path", [finder, *sys.meta_path]):
            self.assertEqual(updater.known_builtin_shell_build(), shell)
            finder.get_code.side_effect = ImportError("bytecode unavailable")
            self.assertEqual(updater.known_builtin_shell_build(), shell)
            finder.get_code.assert_called_once_with("launcher.app_updater")
        unavailable = PyiFrozenImporter()
        with patch.object(sys, "meta_path", [unavailable, *sys.meta_path]):
            self.assertIsNone(updater.known_builtin_shell_build())
            with patch.object(updater, "__loader__", unavailable):
                self.assertEqual(updater.known_builtin_shell_build(), updater.APP_BUILD)

    def test_pyinstaller6_archive_and_loader_fallbacks_without_builtin_build(self):
        del release_manifest.BUILTIN_EXE_BUILD
        shell = updater.APP_BUILD
        archive = frozen_archive(shell)
        importer = SimpleNamespace(pyz_archive=archive)
        finder = PyiFrozenFinder()
        finder._pyz_archive = archive
        with patch.object(updater, "APP_BUILD", shell + 2):
            with patch.dict(sys.modules, {"pyimod02_importers": importer}):
                self.assertEqual(updater.known_builtin_shell_build(), shell)
                archive.extract.assert_called_once_with("launcher.app_updater")
                # A different runtime has no cached identity. A missing PYZ must allow loader fallback.
                importer.pyz_archive = SimpleNamespace(extract=Mock(side_effect=SystemExit(1)))
                with patch.dict(sys.path_importer_cache, {
                    "unrelated-prefix": PyiFrozenFinder(),
                    "launcher-prefix": PyiFrozenFinder(PyiFrozenLoader(archive)),
                }):
                    self.assertEqual(updater.known_builtin_shell_build(), shell)
                    importer.pyz_archive.extract.assert_called_once_with("launcher.app_updater")
            with patch.dict(sys.path_importer_cache, {"pyz-prefix": finder}):
                self.assertEqual(updater.known_builtin_shell_build(), shell)
            with patch.object(release_manifest, "__loader__", PyiFrozenLoader(archive)):
                self.assertEqual(updater.known_builtin_shell_build(), shell)
        with patch.object(updater, "__loader__", PyiFrozenLoader(None)):
            self.assertEqual(updater.known_builtin_shell_build(), shell)

    def test_legacy_shell_repairs_the_locked_exe_across_code_builds_then_upgrades(self):
        del release_manifest.BUILTIN_EXE_BUILD
        shell = updater.APP_BUILD
        manifest = self.program_release()
        hot = manifest["build"]
        archive = frozen_archive(shell)
        # Import a distinct startup module. Only release_manifest survives into the hot updater.
        spec = spec_from_file_location("launcher._startup_updater", updater.__file__)
        startup = module_from_spec(spec)
        self.start(patch.dict(sys.modules, {
            spec.name: startup,
            "pyimod02_importers": SimpleNamespace(pyz_archive=archive),
        }))
        spec.loader.exec_module(startup)
        archive.extract.assert_called_once_with("launcher.app_updater")
        self.start(patch.object(updater, "APP_BUILD", hot))
        live = self.root / "VoiceExtractor.exe"
        live.write_bytes(b"pinned")
        pinned = dict(self.source("pinned.exe", b"pinned"), build=shell)
        future = dict(self.source("future.exe", b"future"), build=shell + 2)
        manifest["exe"] = pinned
        portable.ensure_program_files(self.root, self.report)
        self.assertNotIn(self.baseline["url"], self.requests)
        for build, exe, failure in (
            (hot, pinned, None),
            (hot + 1, pinned, OSError("unreadable archive")),
            (hot + 1, pinned, SystemExit(1)),
            (hot + 1, future, None),
        ):
            case = self.subTest(code_build=build, exe_build=exe["build"], failure=failure)
            with case, patch.object(updater, "APP_BUILD", build):
                if exe is pinned:
                    archive.extract.return_value = None
                    archive.extract.side_effect = failure
                    live.write_bytes(b"damaged")
                    # Old check records may contain only the hot code build.
                    updater.save_update_state(self.root, dict(version=manifest["version"], build=build))
                self.assertEqual(updater.known_builtin_shell_build(), shell)
                manifest.update(build=build, exe=exe)
                plan = updater.compute_update_plan(self.root, manifest)
                self.assertEqual(plan.exe_update.build, exe["build"])
                updater.apply_update_plan(self.root, plan)
                state = updater.load_update_state(self.root)
                self.assertEqual((state["build"], state["exe_build"], state["exe_sha256"]),
                                 (build, exe["build"], exe["sha256"]))
                self.assertEqual(live.read_bytes(), self.sources[exe["url"]])
        archive.extract.assert_called_once_with("launcher.app_updater")

    def test_locked_shell_repair_matching_shell_and_skipped_upgrade(self):
        exe = self.root / "VoiceExtractor.exe"
        exe.write_bytes(b"damaged")
        worker = self.resource / "desktop_worker.py"
        worker.write_bytes(b"code")
        shell = dict(self.source("shell.exe", b"pinned"), build=updater.APP_BUILD)
        manifest = self.manifest({worker.name: metadata(b"code")}, exe=shell)
        state = dict(version=manifest["version"], build=manifest["build"])
        updater.save_update_state(self.root, state)
        self.assertEqual(updater.compute_update_plan(self.root, manifest).exe_update.build, updater.APP_BUILD)
        exe.write_bytes(b"pinned")
        current = updater.compute_update_plan(self.root, manifest)
        self.assertIsNone(current.exe_update)
        self.assertEqual(current.download_bytes, 0)
        exe.write_bytes(b"old")
        manifest["build"] = updater.APP_BUILD
        self.assertIsNone(updater.compute_update_plan(self.root, manifest, allow_repair=True).exe_update)
        manifest["build"] = updater.APP_BUILD + 2
        updater.save_update_state(self.root, dict(state, pending_exe="resource/temp/VoiceExtractor.pending.exe"))
        self.assertEqual(updater.compute_update_plan(self.root, manifest).exe_update.build, updater.APP_BUILD)
        updater.save_update_state(self.root, dict(state, build=updater.APP_BUILD))
        shell["build"] = updater.APP_BUILD + 1
        self.assertEqual(updater.compute_update_plan(self.root, manifest).exe_update.build, shell["build"])

    def test_shell_identity_survives_code_updates_repairs_and_a_deferred_upgrade(self):
        shell_build = updater.APP_BUILD
        live = self.root / "VoiceExtractor.exe"
        live.write_bytes(b"pinned")
        manifest = self.program_release()
        manifest["build"] = shell_build
        portable.ensure_program_files(self.root, self.report)
        self.assertEqual(updater.load_update_state(self.root)["exe_build"], shell_build)

        manifest["build"] += 1
        manifest["exe"] = dict(self.source("older.exe", b"older"), build=shell_build - 1)
        self.assertIsNone(updater.compute_update_plan(self.root, manifest, allow_repair=True).exe_update)
        shell = dict(self.source("pinned.exe", b"pinned"), build=shell_build)
        manifest["exe"] = shell
        live.write_bytes(b"damaged")
        repair = updater.compute_update_plan(self.root, manifest)
        self.assertEqual(repair.exe_update.build, shell_build)
        self.assertTrue(updater.apply_update_plan(self.root, repair)["exe_updated"])
        state = updater.load_update_state(self.root)
        self.assertEqual((state["build"], state["exe_build"], state["exe_sha256"]),
                         (manifest["build"], shell_build, shell["sha256"]))
        live.write_bytes(b"damaged again")
        self.assertEqual(updater.compute_update_plan(self.root, manifest).exe_update.build, shell_build)

        # A deferred EXE may have a different build from both the live shell and the new code.
        future = dict(self.source("future.exe", b"future"), build=shell_build + 2)
        manifest.update(build=shell_build + 3, exe=future)
        upgrade = updater.compute_update_plan(self.root, manifest)
        self.assertEqual(upgrade.exe_update.build, future["build"])
        replace = os.replace

        def locked(src, dst):
            if Path(src) == live:
                raise PermissionError("running")
            return replace(src, dst)

        with patch.object(os, "replace", locked):
            updater.apply_update_plan(self.root, upgrade)
        pending = updater.load_update_state(self.root)
        self.assertEqual((pending["exe_build"], pending["pending_exe_build"]), (shell_build, future["build"]))
        self.assertTrue(updater.apply_pending_exe_if_ready(self.root))
        state = updater.load_update_state(self.root)
        self.assertEqual((state["exe_build"], state["exe_sha256"]), (future["build"], future["sha256"]))
        self.assertNotIn("pending_exe_build", state)
        manifest["exe"] = shell
        self.assertIsNone(updater.compute_update_plan(self.root, manifest).exe_update)

    def test_pack_repair_preserves_upgraded_exe_and_commit_rejects_a_forced_downgrade(self):
        shell = updater.APP_BUILD
        live = self.root / "VoiceExtractor.exe"
        live.write_bytes(b"pinned")
        pinned = dict(self.source("pinned.exe", b"pinned"), build=shell)
        future = dict(self.source("future.exe", b"upgraded"), build=shell + 2)
        manifest = self.program_release()
        manifest["exe"] = pinned
        portable.ensure_program_files(self.root, self.report)

        # The old process continues to run after the new EXE has landed on disk.
        manifest.update(build=future["build"], exe=future)
        updater.apply_update_plan(self.root, updater.compute_update_plan(self.root, manifest))
        self.assertEqual(live.read_bytes(), b"upgraded")
        manifest["exe"] = pinned
        worker = self.resource / "desktop_worker.py"
        worker.unlink()
        self.requests.clear()
        portable.ensure_program_files(self.root, self.report, sync_on_repair=True)
        self.assertIn(self.pack["url"], self.requests)
        state = updater.load_update_state(self.root)
        self.assertEqual((state["exe_build"], state["exe_sha256"]), (future["build"], future["sha256"]))

        manifest["files"][worker.name] = self.source("worker.py", b"changed")
        plan = updater.compute_update_plan(self.root, manifest, allow_repair=True)
        self.assertIsNone(plan.exe_update)
        self.assertEqual([f.path for f in plan.changed_files], [worker.name])
        plan.exe_update = updater.ExeDelta(version=manifest["version"], **pinned)
        before = self.state.read_bytes()
        with self.assertRaisesRegex(RuntimeError, "拒绝将已验证的更高版本主程序外壳降级"):
            updater.apply_update_plan(self.root, plan)
        self.assertEqual(live.read_bytes(), b"upgraded")
        self.assertEqual(worker.read_bytes(), self.program[worker.name])
        self.assertEqual(self.state.read_bytes(), before)

    def test_verified_exe_rejects_stale_pending_swap_on_relaunch_startup_and_tool_repair(self):
        shell = updater.APP_BUILD
        live = self.root / "VoiceExtractor.exe"
        live.write_bytes(b"already upgraded")
        pending_rel = "resource/temp/VoiceExtractor.pending.exe"
        pending = self.root / pending_rel
        pending.parent.mkdir()
        manifest = self.tool_release()
        manifest["build"] = shell + 2
        self.marker.write_text(json.dumps({"files": sorted(self.tools)}), encoding="utf-8")
        identity = dict(exe_build=shell + 2, exe_sha256=updater.sha256_file(live))
        for action, build, content in (
            ("startup", shell + 1, b"obsolete"),
            ("tool repair", shell + 1, b"obsolete"),
            ("already installed", shell + 2, b"already upgraded"),
        ):
            with self.subTest(action=action):
                pending.write_bytes(content)
                state = dict(version=manifest["version"], build=manifest["build"], **identity,
                             pending_exe=pending_rel, pending_exe_build=build,
                             pending_exe_sha256=updater.sha256_file(pending))
                updater.save_update_state(self.root, state)
                if action == "tool repair":
                    plan = updater.compute_update_plan(self.root, manifest)
                    self.assertFalse(plan.update_resources)
                    updater.apply_update_plan(self.root, plan)
                    tool = "tools/ffmpeg.exe"
                    self.assertEqual((self.resource / tool).read_bytes(), self.tools[tool])
                else:
                    with patch.object(updater.subprocess, "Popen") as spawn:
                        updater.relaunch_application(self.root)
                    spawn.assert_called_once()
                    self.assertEqual(spawn.call_args.args[0], [str(live)])
                    self.assertFalse(updater.apply_pending_exe_if_ready(self.root))
                saved = json.loads(self.state.read_text(encoding="utf-8"))
                self.assertTrue(set(updater._PENDING_EXE_KEYS).isdisjoint(saved))
                self.assertEqual({key: saved[key] for key in identity}, identity)
                self.assertFalse(pending.exists())
                self.assertEqual(live.read_bytes(), b"already upgraded")

    def test_blocked_exe_restore_keeps_original_in_reported_recovery_directory(self):
        live = self.root / "VoiceExtractor.exe"
        live.write_bytes(b"original")
        future = dict(self.source("future.exe", b"upgraded"), build=updater.APP_BUILD + 1)
        manifest = self.manifest({"asset": self.source("asset", b"asset")}, exe=future)
        plan = updater.compute_update_plan(self.root, manifest)
        replace = os.replace
        save_json = updater._save_json

        def publish(path, state):
            if path == self.state:
                raise PermissionError("cannot publish state")
            return save_json(path, state)

        def locked(src, dst):
            if Path(dst) == live and Path(src).suffix == ".bak":
                raise PermissionError("cannot restore EXE")
            return replace(src, dst)

        with patch.object(updater, "_save_json", publish), patch.object(os, "replace", locked):
            with self.assertRaises(updater.UpdateRollbackError) as failure:
                updater.apply_update_plan(self.root, plan)
        recovery, = (self.resource / "temp").glob("recovery_*")
        self.assertEqual(str(failure.exception.__cause__), "cannot publish state")
        self.assertIn(str(recovery), str(failure.exception))
        self.assertIn("cannot restore EXE", str(failure.exception))
        updater.cleanup_old_exe_backups(self.root)
        self.assertEqual((recovery / live.name).read_bytes(), b"original")

    @unittest.skipUnless(os.name == "nt", "Requires Windows PowerShell and Windows file sharing")
    def test_powershell_relaunch_restores_locked_pending_exe_then_swaps_and_keeps_backup(self):
        live = self.root / "VoiceExtractor.exe"
        live.write_bytes(b"original")
        temp = self.resource / "temp"
        temp.mkdir()
        pending = temp / "VoiceExtractor.pending.exe"
        pending.write_bytes(b"upgraded")
        log = self.root / "logs" / "desktop_startup.log"
        state = dict(build=updater.APP_BUILD + 1, pending_exe=pending.relative_to(self.root).as_posix())
        for digest in ("", "0" * 64):
            with self.subTest(invalid_digest=digest), patch.object(updater.subprocess, "Popen") as spawn:
                updater.save_update_state(self.root, dict(state, pending_exe_sha256=digest))
                updater.relaunch_application(self.root)
                self.assertEqual(spawn.call_args.args[0], [str(live)])

        expected = updater.sha256_file(pending)
        updater.save_update_state(self.root, dict(state, pending_exe_sha256=expected))
        with patch.object(updater.subprocess, "Popen") as spawn:
            updater.relaunch_application(self.root)
        command = spawn.call_args.args[0]
        env = spawn.call_args.kwargs["env"]
        self.assertEqual(command[-1], updater._build_pending_exe_relaunch_ps_script())
        self.assertEqual(env["VE_PENDING_SHA256"], expected)
        self.assertEqual(env["VE_PID"], str(os.getpid()))
        env["VE_PID"] = "2147483647"  # No running owner. Never wait on the test runner.

        def run_relaunch(*, locked=False):
            # Keep all real file operations. Only intercept the launch of our dummy binary.
            preamble = """
function Start-Process([string]$FilePath, [string]$WorkingDirectory) {
    if ($FilePath -ne $env:VE_LIVE -or $WorkingDirectory -ne $env:VE_ROOT) { throw 'Unexpected launch' }
    [IO.File]::ReadAllText($FilePath)
}
"""
            if locked:
                preamble += "$held = [IO.File]::OpenRead($env:VE_PENDING)\n"
            result = subprocess.run([*command[:-1], preamble + command[-1]], cwd=self.root, env=env,
                                    capture_output=True, timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), live.read_bytes())
            self.assertFalse(list(temp.glob("recovery_exe_*")))

        pending.write_bytes(b"changed after Python verification")
        run_relaunch()
        self.assertEqual(live.read_bytes(), b"original")
        self.assertIn("SHA-256 mismatch", log.read_text(encoding="utf-8"))
        pending.write_bytes(b"upgraded")
        run_relaunch(locked=True)
        self.assertEqual(live.read_bytes(), b"original")
        self.assertEqual(pending.read_bytes(), b"upgraded")
        messages = log.read_text(encoding="utf-8")
        self.assertIn("move pending EXE", messages)
        self.assertIn("Original EXE restored", messages)
        self.assertFalse(list(temp.glob("prev_VoiceExtractor_*.bak")))

        run_relaunch()
        self.assertEqual(live.read_bytes(), b"upgraded")
        self.assertFalse(pending.exists())
        backup, = temp.glob("prev_VoiceExtractor_*.bak")
        self.assertEqual(backup.read_bytes(), b"original")

    def test_pending_swap_and_restore_failures_preserve_original_across_cleanup(self):
        live = self.root / "VoiceExtractor.exe"
        live.write_bytes(b"original")
        temp = self.resource / "temp"
        temp.mkdir()
        pending = temp / "VoiceExtractor.pending.exe"
        pending.write_bytes(b"upgraded")
        replace = os.replace
        moves = []

        def locked(src, dst):
            moves.append((Path(src), Path(dst)))
            if Path(dst) == live:
                if Path(src) == pending:
                    raise PermissionError("cannot install EXE")
                raise PermissionError("cannot restore EXE")
            return replace(src, dst)

        with patch.object(os, "replace", locked), patch.object(updater.shutil, "move", side_effect=OSError) as transfer:
            with self.assertLogs(updater.__name__, level="ERROR") as logs, self.assertRaisesRegex(
                PermissionError, "cannot install EXE"
            ):
                updater._swap_pending_exe(pending, live)
        recovery, = temp.glob("recovery_exe_*/VoiceExtractor.exe")
        self.assertEqual(moves, [(live, recovery), (pending, live), (recovery, live)])
        transfer.assert_not_called()
        self.assertIn(str(recovery), "\n".join(logs.output))
        updater.cleanup_old_exe_backups(self.root)
        self.assertFalse(live.exists())
        self.assertEqual(recovery.read_bytes(), b"original")
        self.assertEqual(pending.read_bytes(), b"upgraded")

    def test_renamed_shell_cannot_overwrite_verified_newer_installed_exe(self):
        renamed = self.root / "old-shell.exe"
        renamed.write_bytes(b"old")
        live = self.root / "VoiceExtractor.exe"
        live.write_bytes(b"upgraded")
        identity = dict(exe_build=updater.APP_BUILD + 2, exe_sha256=updater.sha256_file(live))
        updater.save_update_state(self.root, identity)
        layout = desktop_bootstrap.InstallLayout(self.root)
        self.start(patch.object(sys, "executable", str(renamed)))
        for known in (True, False):
            with self.subTest(known=known), patch.dict(vars(release_manifest)):
                if not known:
                    del release_manifest.BUILTIN_EXE_BUILD
                self.assertEqual(desktop_bootstrap.install_executable(layout), live)
                self.assertEqual(live.read_bytes(), b"upgraded")
        live.write_bytes(b"damaged")
        desktop_bootstrap.install_executable(layout)
        self.assertEqual(live.read_bytes(), renamed.read_bytes())

    def test_bootstrap_needs_complete_program_coverage_without_the_full_archive(self):
        manifest = self.program_release()
        manifest["packs"]["media"] = manifest["packs"].pop("tools")
        files = manifest["files"]
        for rel in self.tools:
            files[rel]["pack"] = "media"
        files["Desktop_Worker.py"] = files.pop("desktop_worker.py")
        self.assertTrue(portable._can_bootstrap_from_packs(manifest))
        for change in (dict(build=updater.APP_BUILD - 1), dict(patch_archive={}),
                       dict(files={k: v for k, v in files.items() if k != "Desktop_Worker.py"}),
                       dict(files={**files, "extra": metadata(b"extra", in_full_archive=True)})):
            with self.subTest(change=change.keys()):
                self.assertFalse(portable._can_bootstrap_from_packs({**manifest, **change}))

    def test_fresh_install_assembles_packs_patch_and_direct_files_with_no_model_download(self):
        manifest = self.program_release()
        (self.root / "VoiceExtractor.exe").write_bytes(b"shell")
        manifest["exe"] = dict(self.source("shell.exe", b"shell"), build=updater.APP_BUILD)
        updater.save_update_state(self.root, {"runtime_profile": "cu118"})
        resource = portable.ensure_program_files(self.root, self.report)
        self.assertTrue(portable.program_ready(resource))
        self.assertEqual(self.requests, [d["url"] for d in (self.theme, self.pack, self.patch, self.direct)])
        self.assertEqual({p.relative_to(resource).as_posix(): p.read_bytes() for p in resource.rglob("*")
                          if p.is_file() and p not in (self.marker, self.state)}, self.program)
        marker = json.loads(self.marker.read_text(encoding="utf-8"))
        state = updater.load_update_state(self.root)
        self.assertEqual(marker, {"files": sorted(self.program), "sha256": self.baseline["sha256"]})
        self.assertEqual(state["tracked_files"], marker["files"])
        self.assertEqual(state["resource_archive_sha256"], marker["sha256"])
        self.assertEqual(state["resource_archive_url"], self.baseline["url"])
        self.assertEqual(state["runtime_profile"], "cu118")
        self.assertEqual((state["exe_build"], state["exe_sha256"]), (updater.APP_BUILD, manifest["exe"]["sha256"]))
        self.assertEqual(state["build"], manifest["build"])
        self.assert_launcher_hashes(state)
        self.assertEqual(set(state["stat_cache"]), {"resource/" + rel for rel in self.program})
        plan = updater.compute_update_plan(self.root, manifest)
        self.assertFalse(plan.has_update)
        self.assertEqual(plan.download_bytes, 0)
        portable.ensure_program_files(self.root, self.report)
        self.fetch.assert_called_once()

    def test_pack_install_preserves_model_selection_across_updates_and_repairs(self):
        manifest = self.program_release()
        portable.ensure_program_files(self.root, self.report)
        self.assertTrue(updater.load_update_state(self.root)["models_managed_separately"])
        installation = self.resource / "voice_extractor_installation.json"
        self.requests.clear()
        for newer, partial, repair in product((False, True), repeat=3):
            with self.subTest(newer=newer, partial=partial, allow_repair=repair):
                installation.write_text(json.dumps({"partial_install": partial}), encoding="utf-8")
                remote = dict(manifest, build=manifest["build"] + int(newer))
                plan = updater.compute_update_plan(self.root, remote, allow_repair=repair)
                self.assertEqual(plan.changed_files, [])
                self.assertEqual(plan.download_bytes, 0)
                self.assertEqual(plan.is_newer_version, newer)
        explicit = updater.compute_update_plan(self.root, manifest, include_missing_models=True)
        self.assertCountEqual([f.path for f in explicit.changed_files], updater.REQUIRED_MODEL_FILES)

        selected = min(updater.REQUIRED_MODEL_FILES)
        local = self.resource / selected
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(b"old model")
        manifest["files"][selected] = self.source("selected.model", b"updated model")
        manifest["build"] += 1
        plan = updater.compute_update_plan(self.root, manifest)
        self.assertEqual([(f.path, f.action) for f in plan.changed_files], [(selected, "modify")])
        updater.apply_update_plan(self.root, plan)
        self.assertEqual(self.requests, [manifest["files"][selected]["url"]])
        self.assertEqual(local.read_bytes(), b"updated model")
        self.assertTrue(updater.load_update_state(self.root)["models_managed_separately"])
        files = json.loads(self.marker.read_text(encoding="utf-8"))["files"]
        self.assertEqual(set(files).intersection(updater.REQUIRED_MODEL_FILES), {selected})

    def test_locked_marker_restores_files_stale_entries_and_update_state(self):
        manifest = self.program_release()
        manifest.pop("resource_archive")
        self.start(patch.object(portable, "RESOURCE_SHA256", ""))
        stale = self.resource / "obsolete.py"
        stale.write_bytes(b"obsolete")
        old = self.resource / "desktop_worker.py"
        old.write_bytes(b"old")
        self.marker.write_text(json.dumps({"files": [stale.name, "Desktop_Worker.py"]}), encoding="utf-8")
        updater.save_update_state(self.root, {"runtime_profile": "cpu"})
        original = snapshot(self.resource)
        replace = os.replace

        def locked(src, dst):
            if Path(dst) == self.marker:
                self.assertFalse(stale.exists())
                self.assertEqual(old.read_bytes(), self.program[old.name])
                marker = json.loads(Path(src).read_text(encoding="utf-8"))
                self.assertRegex(marker["sha256"], r"^[0-9a-f]{64}$")
                self.assertEqual(updater.load_update_state(self.root)["resource_archive_sha256"], marker["sha256"])
                raise PermissionError("marker locked")
            return replace(src, dst)

        with patch.object(os, "replace", locked), self.assertRaisesRegex(PermissionError, "marker locked"):
            portable.ensure_program_files(self.root, self.report, sync_on_repair=True)
        self.assertEqual(snapshot(self.resource), original)
        self.assertNotIn(self.baseline["url"], self.requests)

    def test_unreachable_release_channel_keeps_the_verified_baseline_usable(self):
        self.program_release()
        self.fetch.side_effect = OSError("offline")
        resource = portable.ensure_program_files(self.root, self.report)
        self.assertTrue(portable.program_ready(resource))
        self.assertEqual(self.requests, [self.baseline["url"]])
        self.fetch.assert_called_once_with(timeout=8.0)
        self.assertFalse(self.state.exists())

    def test_bootstrap_checksum_failure_discards_staging_before_baseline_install(self):
        self.program_release()
        self.sources[self.pack["url"]] += b"tampered"
        resource = portable.ensure_program_files(self.root, self.report)
        self.fetch.assert_called_once_with(timeout=8.0)
        self.report.assert_any_call(0.0, "远端分包校验失败，已切换至内置校验基线安装包……")
        self.assertEqual(self.requests, [self.theme["url"], self.pack["url"], self.baseline["url"]])
        self.assertTrue(portable.program_ready(resource))
        self.assertFalse(any(resource.glob("program_packs_*")))
        self.assertFalse(self.state.exists())

    def test_missing_pack_member_installs_baseline_without_retrying_the_broken_release(self):
        manifest = self.program_release()
        missing = "tools/ffmpeg.exe"
        manifest["files"][missing] = metadata(b"newer than baseline", pack="tools", in_full_archive=True)
        incomplete = archive({name: data for name, data in self.tools.items() if name != missing})
        self.pack.update(self.source("tools.zip", incomplete))
        resource = portable.ensure_program_files(self.root, self.report)
        self.assertEqual(self.requests, [self.theme["url"], self.pack["url"], self.baseline["url"]])
        self.assertEqual((resource / missing).read_bytes(), self.tools[missing])
        self.assertFalse(self.state.exists())

    def test_older_or_unknown_shell_blocks_pack_bootstrap_and_baseline_hotfix(self):
        shell = updater.APP_BUILD
        manifest = self.program_release()
        manifest.update(build=shell + 2, exe=dict(self.source("new.exe", b"new shell"), build=shell + 1))
        manifest["files"]["desktop_worker.py"] = self.source("worker.py", b"requires new shell")
        self.start(patch.object(updater, "APP_BUILD", shell + 1))
        live = self.root / "VoiceExtractor.exe"
        live.write_bytes(b"already upgraded on disk")
        identity = dict(exe_build=shell + 2, exe_sha256=updater.sha256_file(live))
        planner = self.start(patch.object(updater, "compute_update_plan", wraps=updater.compute_update_plan))
        for cached, recorded in product((True, False), repeat=2):
            with self.subTest(cached=cached, recorded=recorded), patch.dict(vars(release_manifest)):
                if not cached:
                    del release_manifest.BUILTIN_EXE_BUILD
                self.requests.clear()
                self.marker.unlink(missing_ok=True)
                self.state.unlink(missing_ok=True)
                if recorded:
                    updater.save_update_state(self.root, dict(version=manifest["version"], build=shell + 1, **identity))
                self.assertFalse(portable._can_bootstrap_from_packs(manifest, root=self.root))
                resource = portable.ensure_program_files(self.root, self.report)
                self.assertTrue(portable.program_ready(resource))
                self.assertEqual(self.requests, [self.baseline["url"]])
                planner.assert_not_called()
                if recorded:
                    state = updater.load_update_state(self.root)
                    self.assertEqual({key: state[key] for key in identity}, identity)
                else:
                    self.assertFalse(self.state.exists())

    def test_repair_under_hot_launcher_restores_baseline_then_reactivates_hotfix(self):
        shell, version = updater.APP_BUILD, updater.APP_VERSION
        source = (f'APP_VERSION = "{version}"\nAPP_BUILD: int = {shell}\n'
                  'raise AssertionError("archive code must never run")\n').encode("utf-8")
        manifest = self.legacy_release(source)
        module = "launcher/app_updater.py"
        hot = 'APP_VERSION = "{}"\nAPP_BUILD = {}\n'.format(manifest["version"], manifest["build"]).encode("utf-8")
        manifest["files"][module] = self.source("hot.py", hot)
        self.start(patch.object(updater, "APP_BUILD", manifest["build"]))
        self.start(patch.object(updater, "APP_VERSION", manifest["version"]))
        (self.root / "VoiceExtractor.exe").write_bytes(b"shell")
        stale = dict(launcher_hashes={module: metadata(hot)["sha256"]}, stat_cache={"old": []},
                     pending_exe="resource/temp/VoiceExtractor.pending.exe", pending_exe_sha256="a" * 64,
                     pending_exe_build=shell, models_managed_separately=True)
        compute = updater.compute_update_plan

        def record_baseline(root, remote, **kwargs):
            baselines.append(json.loads(self.state.read_text(encoding="utf-8")))
            self.assertEqual(updater.load_update_state(root), baselines[-1])
            plans.append(compute(root, remote, **kwargs))
            return plans[-1]

        self.start(patch.object(updater, "compute_update_plan", record_baseline))
        for cached, sync in product((True, False), (False, True)):
            with self.subTest(cached=cached, sync_on_repair=sync), patch.dict(vars(release_manifest)):
                self.fetch.reset_mock()
                identity = dict(runtime_profile="cu118")
                if cached:
                    # A verified on-disk upgrade must also survive a full baseline repair.
                    identity.update(exe_build=shell + 2, exe_sha256=metadata(b"shell")["sha256"])
                else:
                    del release_manifest.BUILTIN_EXE_BUILD
                expected_exe = identity.get("exe_build", shell)
                baselines, plans = [], []
                self.marker.write_text(json.dumps({"sha256": self.baseline["sha256"], "files": sorted(self.program)}),
                                       encoding="utf-8")
                (self.resource / "desktop_worker.py").unlink(missing_ok=True)
                updater.save_update_state(self.root, dict(version=manifest["version"], build=manifest["build"],
                                                          **identity, **stale))
                portable.ensure_program_files(self.root, self.report, sync_on_repair=sync)
                if sync:
                    self.fetch.assert_called_once_with(timeout=8.0)
                else:
                    self.fetch.assert_not_called()
                    updater.apply_update_plan(self.root, updater.compute_update_plan(self.root, manifest))

                baseline, = baselines
                self.assertEqual((baseline["version"], baseline["build"], baseline["exe_build"]),
                                 (version, shell, expected_exe))
                self.assertTrue(stale.keys().isdisjoint(baseline))
                self.assertEqual({k: baseline[k] for k in identity}, identity)
                plan, = plans
                self.assertEqual((plan.current_build, plan.remote_build), (shell, manifest["build"]))
                self.assertTrue(plan.is_newer_version)
                state = updater.load_update_state(self.root)
                self.assertEqual((state["build"], state["exe_build"]), (manifest["build"], expected_exe))
                self.assertEqual((self.resource / module).read_bytes(), hot)
                self.assert_launcher_hashes(state)

    def test_baseline_with_an_incomplete_updater_cannot_inherit_hot_build(self):
        self.legacy_release(b'APP_VERSION = "1.4.0"\n')
        previous = dict(version="1.4.1", build=updater.APP_BUILD + 1)
        updater.save_update_state(self.root, previous)
        with self.assertRaisesRegex(RuntimeError, "程序版本或构建号无效"):
            portable.ensure_program_files(self.root, self.report)
        self.assertEqual(updater.load_update_state(self.root), previous)
        self.assertFalse(self.marker.exists())

    def test_baseline_sync_propagates_incomplete_rollback(self):
        manifest = self.legacy_release()
        manifest["files"]["desktop_worker.py"] = self.source("worker.py", b"hotfix")
        failure = updater.UpdateRollbackError("回滚受阻")
        with patch.object(updater, "apply_update_plan", side_effect=failure), self.assertRaises(
                updater.UpdateRollbackError) as raised:
            portable.ensure_program_files(self.root, self.report)
        self.assertIs(raised.exception, failure)

    def test_legacy_baseline_gets_latest_hotfix_without_downloading_an_exe(self):
        manifest = self.legacy_release()
        updater.save_update_state(self.root, dict(version=manifest["version"], build=manifest["build"]))
        worker = "desktop_worker.py"
        hotfix = self.source("worker.py", b"latest")
        manifest["files"][worker] = hotfix
        (self.root / "VoiceExtractor.exe").write_bytes(b"pinned")
        manifest["exe"] = dict(self.source("shell.exe", b"pinned"), build=updater.APP_BUILD)
        resource = portable.ensure_program_files(self.root, self.report)
        self.fetch.assert_called_once_with(timeout=8.0)
        self.assertEqual(updater.load_update_state(self.root)["exe_sha256"], manifest["exe"]["sha256"])
        self.assertEqual(self.requests, [self.baseline["url"], hotfix["url"]])
        self.assertEqual((resource / worker).read_bytes(), b"latest")
        self.assertEqual(updater.local_version_info(self.root)["build"], manifest["build"])
        self.assertTrue(portable.program_ready(resource))

    def test_post_install_sync_skips_full_archive_plans(self):
        manifest = self.legacy_release()
        manifest["files"]["tools/ffmpeg.exe"] = metadata(b"changed", in_full_archive=True)
        resource = portable.ensure_program_files(self.root, self.report)
        self.assertEqual(self.requests, [self.baseline["url"]])
        self.assertTrue(portable.program_ready(resource))
        self.assertEqual(updater.local_version_info(self.root)["build"], updater.APP_BUILD)

    def test_post_install_pack_outage_never_downloads_the_baseline_twice(self):
        manifest = self.legacy_release()
        manifest["packs"] = {"tools": self.pack}
        manifest["files"]["tools/ffmpeg.exe"] = metadata(b"changed", pack="tools", in_full_archive=True)
        self.sources[self.pack["url"]] = OSError("offline")
        resource = portable.ensure_program_files(self.root, self.report)
        self.assertEqual(self.requests, [self.baseline["url"]] + [self.pack["url"]] * 3)
        self.assertTrue(portable.program_ready(resource))
        self.assertEqual((resource / "tools/ffmpeg.exe").read_bytes(), self.tools["tools/ffmpeg.exe"])
