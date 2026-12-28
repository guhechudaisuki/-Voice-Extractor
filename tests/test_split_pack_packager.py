"""Offline release and hotfix contracts, using only a temporary source tree."""
from __future__ import annotations

from contextlib import ExitStack, redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.parse import urlsplit
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:] = [str(ROOT)] + [path for path in sys.path if path != str(ROOT)]

from launcher import app_updater, portable_resources, release_manifest, runtime_profile

# Leave any third-party "scripts" package cached by the portable runtime untouched.
_scripts = sys.modules.get("scripts")
if _scripts is not None and Path(getattr(_scripts, "__file__", "") or "").resolve() != ROOT / "scripts/__init__.py":
    _spec = importlib.util.spec_from_file_location("generate_update_manifest", ROOT / "scripts/generate_update_manifest.py")
    generator = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(generator)
else:
    from scripts import generate_update_manifest as generator

packager = generator.resources


ENTRY = "launcher/app_entry.py"
PIN = "launcher/release_manifest.py"
MODEL = "models/anime-speaker-char/anime_speaker_char_ecapa.onnx"
LABELS = "models/panns/class_labels_indices.csv"
WALLPAPER = "themes/assets/background.png"
THEME = "themes/config.json"
TOOL = "tools/ffmpeg.exe"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class SplitPackPackager(unittest.TestCase):
    def setUp(self):
        stack = self.stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "source/repo"
        self.root.mkdir(parents=True)
        self.dist = self.root / "dist"
        self.cold = self.root / "scripts/cold_packs.json"
        self.base = self.root / "launcher/update_manifest.json"
        self.full = self.dist / "VoiceExtractor_resources.zip"
        self.delta = self.dist / "VoiceExtractor_patch.zip"
        self.output = self.dist / "update_manifest.json"
        self.spec = self.root / "VoiceExtractor.spec"
        self.spec.write_bytes(b"Analysis(['launcher/app_entry.py'])\n")
        self.entries = {}
        self.tracked = set()
        for name, data in {
            ENTRY: b"import sys\r\n",
            PIN: b"# existing release pin\n",
            "desktop_worker.py": b"import os\n",
            "dependencies/pkg.dist-info/METADATA": b"Name: pkg\r\n",
            "dependencies/LICENSE.GPT-SoVITS": b"license\r\n",
            TOOL: b"\xff\r\nffmpeg",
            "tools/ffprobe.exe": b"ffprobe",
            MODEL: b"onnx",
            LABELS: b"id,label\r\n1,voice\r\n",
            WALLPAPER: hashlib.shake_256(b"wallpaper").digest(16384),
            THEME: b'{"color": "blue"}\r\n',
        }.items():
            self.put(name, data)
        for name in (*app_updater.REQUIRED_PROGRAM_FILES, *packager.MODEL_FILES):
            if name not in self.entries:
                self.put(name, f"# {name}\n".encode("utf-8"))
        for module in (packager, generator):
            stack.enter_context(patch.object(module, "ROOT", self.root))
        self.mock_sources = stack.enter_context(ExitStack())
        self.mock_sources.enter_context(patch.object(packager, "collect_files", return_value=self.entries))
        self.mock_sources.enter_context(patch.object(generator, "git_tracked_set", return_value=self.tracked))
        stack.enter_context(patch.object(generator, "current_git_commit", return_value="a1234567"))
        stack.enter_context(patch.object(generator, "APP_VERSION", "1.4.1"))
        stack.enter_context(patch.object(generator, "APP_BUILD", 101))

    def put(self, name, data):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        self.entries[name] = path
        if not name.startswith(("dependencies/", "tools/")) and name not in generator.DIRECT_ASSET_URLS:
            self.tracked.add(name)

    def cold_packs(self):
        with redirect_stdout(io.StringIO()):
            packager.main(["--cold-packs"])
        return json.loads(self.cold.read_bytes())

    def baseline(self, release_tag="v1.4.0", *, build=100):
        with patch.object(app_updater, "APP_BUILD", build):
            packager.build(None, self.full, release_tag=release_tag)
        exe = self.dist / "VoiceExtractor.exe"
        exe.write_bytes(b"baseline shell")
        runtime = self.dist / "cu118.zip"
        with zipfile.ZipFile(runtime, "w") as archive:
            archive.writestr("python/python.exe", b"runtime")
        with patch.object(generator, "APP_BUILD", build), patch.object(generator, "APP_VERSION", "1.4.0"):
            return generator.generate(release_tag=release_tag, resources_zip=self.full, patch_zip=self.delta,
                                      exe_file=exe, output_manifest=self.base, dist_manifest=self.output,
                                      runtime_cu118_zip=runtime)

    def patch_only(self):
        packager.build_patch_only(None, self.delta)

    def hotfix(self, *, release_tag="v1.4.1", **kwargs):
        return generator.generate_code_hotfix(
            release_tag=release_tag, patch_zip=self.delta, output_manifest=self.root / "hotfix.json",
            dist_manifest=self.output, **kwargs,
        )

    def test_reproducible_cold_archives_and_immutable_urls(self):
        pin = self.entries[PIN].read_bytes()
        descriptor = self.cold_packs()
        self.assertEqual(packager.load_cold_packs(self.cold), descriptor)
        self.assertEqual((descriptor["schema"], descriptor["release_tag"]), (1, "assets-v1"))
        groups = {"tools": {TOOL, "tools/ffprobe.exe"}, "themes": {WALLPAPER, THEME}}
        self.assertEqual(set(descriptor["packs"]), set(groups))
        for key, names in groups.items():
            meta = descriptor["packs"][key]
            asset = f"VoiceExtractor_{key}_v1.zip"
            self.assertEqual(meta["asset_name"], asset)
            self.assertEqual(meta["url"], f"https://github.com/{generator.GITHUB_REPO}/releases/download/assets-v1/{asset}")
            archive = self.dist / asset
            self.assertEqual((meta["sha256"], meta["size"]), (digest(archive.read_bytes()), archive.stat().st_size))
            with zipfile.ZipFile(archive) as package:
                self.assertEqual(package.namelist(), sorted(names))
                for name in names:
                    data = b'{"color": "blue"}\n' if name == THEME else self.entries[name].read_bytes()
                    self.assertEqual(package.read(name), data)
                    self.assertEqual(meta["files"][name], {"sha256": digest(data), "size": len(data)})
                    info = package.getinfo(name)
                    self.assertEqual((info.date_time, info.external_attr), ((2026, 1, 1, 0, 0, 0), 0o644 << 16))
        self.assertEqual(self.cold_packs(), descriptor)
        self.put(THEME, b"{}")
        with self.assertRaisesRegex(ValueError, "cold-version"):
            self.cold_packs()
        self.assertEqual(json.loads(self.cold.read_bytes()), descriptor)
        # Upgrade a legacy v1 descriptor, then attempt a rollback with the modified theme.
        del descriptor["history"]
        self.cold.write_bytes(packager.json_bytes(descriptor))
        second = packager.build_cold_packs(None, self.dist, self.cold, cold_tag="assets-v2", cold_version="v2")
        self.assertEqual(second["history"], {
            pack["url"]: pack["sha256"] for release in (descriptor, second) for pack in release["packs"].values()
        })
        with self.assertRaisesRegex(ValueError, r"不可覆盖历史.*themes_v1\.zip.*assets-v1.*cold-version"):
            self.cold_packs()
        self.assertEqual(packager.load_cold_packs(self.cold), second)
        self.assertFalse(self.full.exists() or self.delta.exists())
        self.assertEqual(self.entries[PIN].read_bytes(), pin)

    def test_cold_packs_reject_case_collisions_in_sources_and_descriptor(self):
        # Supply distinct ZIP names without requiring a case-sensitive temporary filesystem.
        upper, lower = "themes/A.png", "themes/a.png"
        self.entries[upper] = self.entries[WALLPAPER]
        descriptor = self.cold_packs()
        self.entries[lower] = self.entries[THEME]
        with self.assertRaisesRegex(ValueError, f"大小写冲突文件.*{lower}"):
            packager.build_cold_packs(None, self.dist, self.cold)
        files = descriptor["packs"]["themes"]["files"]
        files[lower] = files[upper]
        self.cold.write_bytes(packager.json_bytes(descriptor))
        with self.assertRaisesRegex(ValueError, f"冷分包成员无效或重复.*{lower}"):
            packager.load_cold_packs(self.cold)

    def test_full_release_uses_only_matching_packs(self):
        self.cold_packs()
        for name in packager.TOOL_FILES:
            self.put(name, b"new " + name.encode("ascii"))
        self.put(THEME, b"{}")
        manifest = self.baseline()
        self.assertEqual(set(manifest["packs"]), {"themes"})
        self.assertNotIn("pack", manifest["files"][TOOL])
        self.assertTrue(manifest["files"][TOOL]["in_full_archive"])
        self.assertEqual(manifest["files"][WALLPAPER]["pack"], "themes")
        with zipfile.ZipFile(self.delta) as patch_zip, zipfile.ZipFile(self.full) as full_zip:
            self.assertIn(WALLPAPER, full_zip.namelist())
            self.assertNotIn(WALLPAPER, patch_zip.namelist())
            self.assertEqual(patch_zip.read(THEME), b"{}")
            self.assertNotIn(PIN, patch_zip.namelist())

    def test_full_release_only_links_original_onnx_assets_to_v10(self):
        va_model = "models/anime-speaker-va/anime_speaker_va_ecapa.onnx"
        pins = {
            MODEL: "d4e0ce7d55501fbb1a71d18ae7d3146d6fbd2d5aee8369d3171a82418f44d3a8",
            va_model: "9d2d285e55cb5eb4ba09fe703119cfec4ae715ba3ba4df89a97cfec606e3d986",
        }
        read_archive = generator._archive_files

        def original_models(path, **kwargs):
            members = read_archive(path, **kwargs)
            if path == self.full:
                # Supply the published digests without shipping the two model binaries in the fixture.
                for name, sha in pins.items():
                    members[name] = (sha, members[name][1])
            return members

        with patch.object(generator, "_archive_files", side_effect=original_models):
            original = self.baseline()["files"]
        for name in pins:
            self.assertEqual(original[name]["url"],
                             f"https://github.com/{generator.GITHUB_REPO}/releases/download/v1.0/{Path(name).name}")
            self.put(name, b"retrained " + name.encode("ascii"))
        self.tracked.add(va_model)
        changed = self.baseline(release_tag="v1.4.1", build=101)
        model = changed["files"][MODEL]
        self.assertEqual((model["in_full_archive"], model["url"]), (True, ""))
        self.assertEqual(changed["files"][va_model]["url"], f"{changed['raw_base_url']}/{va_model}")

    def test_full_release_protects_cold_tags_builds_and_published_artifacts(self):
        self.cold_packs()
        base = self.baseline()
        args = ["--tag", base["release_tag"]]
        overrides = ["--allow-same-tag", "--allow-same-build"]
        with redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "冷分包.*assets-v1"):
                generator.main(["--tag", "assets-v1", "--allow-same-tag"])
            # An unchanged set of artifacts can be reissued under the current tag.
            generator.main(args)
            self.assertEqual(json.loads(self.base.read_bytes())["build"], 101)
            (self.dist / "VoiceExtractor.exe").write_bytes(b"changed shell")
            with self.assertRaisesRegex(ValueError, "APP_BUILD.*101"):
                generator.main([*args, "--allow-same-tag"])
            with self.assertRaisesRegex(ValueError, r"既有发布标签.*v1\.4\.0.*--allow-same-tag"):
                generator.main([*args, "--allow-same-build"])
            with patch.object(generator, "APP_BUILD", 100), self.assertRaisesRegex(ValueError, "APP_BUILD.*101"):
                generator.main([*args, *overrides])
            generator.main([*args, *overrides])
        updated = json.loads(self.output.read_bytes())
        self.assertEqual(updated["exe"]["sha256"], digest(b"changed shell"))

    def test_full_release_rejects_new_patch_with_stale_resources(self):
        args = ["--tag", "v1.4.1-b101"]
        with redirect_stdout(io.StringIO()):
            packager.main(args)
        (self.dist / "VoiceExtractor.exe").write_bytes(b"shell")
        self.put("desktop_worker.py", b"import re\n")  # Same length as the original member.
        self.patch_only()
        with self.assertRaisesRegex(ValueError, r"补丁与完整资源包不一致：desktop_worker\.py"):
            generator.main(args)
        self.assertFalse(self.base.exists() or self.output.exists())

    def test_hotfix_keeps_cross_tag_assets_and_patches_only_changed_themes(self):
        changed = "themes/assets/existing.jpg"
        self.put(changed, b"old wallpaper")
        base = self.baseline()
        original_size = self.delta.stat().st_size
        pin = self.entries[PIN].read_bytes()
        descriptor = self.cold_packs()
        self.put(changed, b"revised wallpaper")
        new = "themes/assets/new.jpg"
        self.put(new, b"new wallpaper")
        with redirect_stdout(io.StringIO()) as output:
            packager.main(["--patch-only"])
            generator.main(["--code-hotfix", "--tag", "v1.4.1"])
        self.assertIn("packs=tools,themes", output.getvalue())
        self.assertEqual(self.entries[PIN].read_bytes(), pin)
        self.assertLess(self.delta.stat().st_size, original_size // 2)
        with zipfile.ZipFile(self.delta) as archive:
            required = set(app_updater.REQUIRED_PROGRAM_FILES) - set(packager.TOOL_FILES)
            self.assertEqual(set(archive.namelist()), required | {
                ENTRY, changed, new, "dependencies/pkg.dist-info/METADATA", "dependencies/LICENSE.GPT-SoVITS",
            })
            self.assertEqual(archive.read("dependencies/pkg.dist-info/METADATA"), b"Name: pkg\n")
            self.assertEqual(archive.read("dependencies/LICENSE.GPT-SoVITS"), b"license\n")
            self.assertEqual(archive.read(changed), b"revised wallpaper")
        self.assertEqual(self.output.read_bytes(), self.base.read_bytes())
        manifest = app_updater.validate_manifest(json.loads(self.output.read_bytes()))
        self.assertEqual((manifest["release_tag"], manifest["build"]), ("v1.4.1", 101))
        for key in ("exe", "resource_archive", "full_archive", "runtime_archives"):
            self.assertEqual(manifest[key], base[key])
        self.assertEqual(manifest["patch_archive"], {
            "url": f"https://github.com/{generator.GITHUB_REPO}/releases/download/v1.4.1/VoiceExtractor_patch.zip",
            "size": self.delta.stat().st_size, "sha256": digest(self.delta.read_bytes()),
        })
        self.assertEqual(manifest["packs"], {
            key: {field: meta[field] for field in ("url", "size", "sha256")}
            for key, meta in descriptor["packs"].items()
        })
        files = manifest["files"]
        raw = f"https://raw.githubusercontent.com/{generator.GITHUB_REPO}/v1.4.1"
        for name in packager.TOOL_FILES:
            self.assertEqual((files[name]["pack"], files[name]["in_full_archive"], files[name]["url"]),
                             ("tools", True, ""))
        for name in (WALLPAPER, THEME):
            self.assertEqual(files[name]["pack"], "themes")
            self.assertNotIn("in_patch", files[name])
        for name in (changed, new):
            self.assertTrue(files[name]["in_patch"])
            self.assertNotIn("pack", files[name])
        for name in (ENTRY, THEME, changed, new, WALLPAPER, LABELS):
            self.assertEqual(files[name]["url"], f"{raw}/{name}")
        self.assertEqual((files[MODEL]["in_full_archive"], files[MODEL]["url"]), (True, ""))
        self.assertEqual(files[LABELS]["sha256"], digest(b"id,label\n1,voice\n"))

    def test_hotfix_rejects_incomplete_or_stale_code_before_publishing(self):
        self.baseline()
        original = self.output.read_bytes()
        worker = "desktop_worker.py"
        with patch.dict(self.entries):
            del self.entries[worker]
            self.patch_only()
            with self.assertRaisesRegex(ValueError, "必要运行文件.*desktop_worker.py"):
                self.hotfix()
        with self.assertRaisesRegex(ValueError, "缺失.*desktop_worker.py.*--patch-only"):
            self.hotfix()

        with patch.dict(self.entries):
            self.put("extractor/retired.py", b"# obsolete\n")
            self.patch_only()
        with self.assertRaisesRegex(ValueError, "多余.*extractor/retired.py.*--patch-only"):
            self.hotfix()

        self.patch_only()
        self.put(worker, b"import re\n")  # Same size as the archived source.
        with self.assertRaisesRegex(ValueError, "内容或大小.*desktop_worker.py.*--patch-only"):
            self.hotfix()
        self.assertEqual(self.output.read_bytes(), original)
        self.assertFalse((self.root / "hotfix.json").exists())

    def test_same_tag_requires_explicit_override_only_for_changed_patch(self):
        base = self.baseline()
        tag = base["release_tag"]
        with patch.object(generator, "APP_BUILD", 100):
            self.assertEqual(self.hotfix(release_tag=tag, allow_same_build=True)["patch_archive"],
                             base["patch_archive"])
        self.put("desktop_worker.py", b"import time\n")
        self.patch_only()
        with self.assertRaisesRegex(ValueError, "既有发布标签.*--tag.*--allow-same-tag"):
            self.hotfix(release_tag=tag)
        new_tag = self.hotfix(release_tag="v1.4.0-b101")
        self.assertIn("/v1.4.0-b101/", new_tag["patch_archive"]["url"])
        with redirect_stdout(io.StringIO()) as output:
            generator.main(["--code-hotfix", "--tag", tag, "--allow-same-tag"])
        overridden = json.loads(self.output.read_bytes())
        self.assertEqual(overridden["patch_archive"]["url"], base["patch_archive"]["url"])
        self.assertEqual(overridden["patch_archive"]["sha256"], new_tag["patch_archive"]["sha256"])
        self.assertIn("packs=none", output.getvalue())
        self.assertRegex(output.getvalue(), r"commit.*VoiceExtractor_patch\.zip.*最后.*update_manifest\.json")

        # An old snapshot with the same tag and matching bytes cannot undo the published override.
        snapshot = self.root / "original.json"
        snapshot.write_bytes(packager.json_bytes(base))
        self.put("desktop_worker.py", b"import os\n")
        self.patch_only()
        with patch.object(generator, "APP_BUILD", 102), self.assertRaisesRegex(ValueError, f"{tag}.*受保护"):
            generator.main(["--code-hotfix", "--base-manifest", str(snapshot), "--tag", tag])

    def test_hotfix_protects_original_and_intermediate_tags_across_releases(self):
        cold_tag = self.cold_packs()["release_tag"]
        original = self.baseline(build=2026122803)["release_tag"]
        snapshot = self.root / "original.json"
        shutil.copyfile(self.base, snapshot)
        first, second = "v1.4.0-b2026122804", "v1.4.0-b2026122805"
        self.put("desktop_worker.py", b"import time\n")
        self.patch_only()
        with patch.object(generator, "APP_VERSION", "1.4.0"), redirect_stdout(io.StringIO()):
            with patch.object(generator, "APP_BUILD", 2026122804):
                generator.main(["--code-hotfix", "--tag", first])
            self.put("desktop_worker.py", b"import re\n")
            self.patch_only()
            with patch.object(generator, "APP_BUILD", 2026122805):
                with self.assertRaisesRegex(ValueError, r"v1\.4\.0.*受保护.*--tag.*--allow-same-tag"):
                    generator.main(["--code-hotfix"])
                # Pin the original full release for assets while retaining the newer published tag.
                old_base = ["--code-hotfix", "--base-manifest", str(snapshot)]
                with self.assertRaisesRegex(ValueError, f"{first}.*受保护"):
                    generator.main([*old_base, "--tag", first])
                generator.main([*old_base, "--tag", second])
            with patch.object(generator, "APP_BUILD", 2026122804), \
                    self.assertRaisesRegex(ValueError, "APP_BUILD.*2026122804.*2026122805"):
                generator.main([*old_base, "--tag", "v1.4.0-retry", "--allow-same-build"])
            with patch.object(generator, "APP_BUILD", 2026122806):
                # Even byte-identical patches may only reuse the immediate predecessor's tag.
                with self.assertRaisesRegex(ValueError, f"{first}.*受保护"):
                    self.hotfix(release_tag=first)
                for override in (False, True):
                    with self.subTest(override=override), self.assertRaisesRegex(ValueError, f"冷分包.*{cold_tag}"):
                        self.hotfix(release_tag=cold_tag, allow_same_tag=override)
                reused = self.hotfix(release_tag=first, allow_same_tag=True)
        self.assertEqual(reused["release_tag"], first)
        self.assertEqual(reused["protected_tags"], sorted([original, first, second, cold_tag]))

    def test_cold_tags_survive_missing_descriptor_and_full_republication(self):
        tag = self.cold_packs()["release_tag"]
        base = self.baseline()
        self.assertEqual(base["cold_pack_tags"], [tag])
        self.cold.unlink()
        self.patch_only()
        # Legacy manifests only identify cold releases through the pack URLs.
        del base["protected_tags"], base["cold_pack_tags"]
        self.base.write_bytes(packager.json_bytes(base))
        with self.assertRaisesRegex(ValueError, f"冷分包.*{tag}"):
            self.hotfix(release_tag=tag, allow_same_tag=True)

        self.put(THEME, b"{}")
        with self.assertRaisesRegex(ValueError, r"不可覆盖历史.*themes_v1\.zip.*assets-v1"):
            packager.build_cold_packs(None, self.dist, self.cold)
        self.assertFalse(self.cold.exists())

        updated = self.baseline(release_tag="v1.4.1", build=101)
        self.assertNotIn("packs", updated)
        self.assertEqual(updated["cold_pack_tags"], [tag])
        self.assertEqual(updated["protected_tags"], sorted([tag, "v1.4.0", "v1.4.1"]))
        with self.assertRaisesRegex(ValueError, f"冷分包.*{tag}"):
            self.hotfix(release_tag=tag, allow_same_tag=True, allow_same_build=True)
        with self.assertRaisesRegex(ValueError, "assets-v1.*历史摘要.*--cold-tag"):
            self.cold_packs()
        with redirect_stdout(io.StringIO()):
            packager.main(["--cold-packs", "--cold-tag", "assets-v2"])
        self.assertEqual(packager.load_cold_packs(self.cold)["release_tag"], "assets-v2")

    def test_packaging_and_manifest_reject_mixed_case_launcher_paths(self):
        self.baseline(release_tag="v1.4.1")
        mixed = "launcher/Voice_Extractor_Desktop.py"
        for name in ("launcher/Panel.PY", "Launcher/Panel.py", mixed):
            with self.subTest(name=name), patch.dict(self.entries):
                self.entries[name] = self.entries[ENTRY]
                with self.assertRaisesRegex(ValueError, f"启动器模块完整路径必须为小写.*{name}"):
                    packager.build(None, self.full)
                with self.assertRaisesRegex(ValueError, f"启动器模块完整路径必须为小写.*{name}"):
                    self.patch_only()

        # A separately supplied ZIP must not bypass the source-side checks.
        with zipfile.ZipFile(self.full, "a") as archive:
            archive.writestr(mixed, b"import sys\n")
        with self.assertRaisesRegex(ValueError, f"启动器模块完整路径必须为小写.*{mixed}"):
            generator.generate(release_tag="v1.4.1", resources_zip=self.full, patch_zip=self.delta,
                               exe_file=self.dist / "VoiceExtractor.exe", output_manifest=self.base,
                               dist_manifest=self.output)

    def test_encoded_release_urls_and_legacy_baseline_protection(self):
        tag, encoded = "v1.4.0#b2026122804", "v1.4.0%23b2026122804"
        cold = packager.build_cold_packs(None, self.dist, self.cold, cold_tag="assets#v1")
        self.assertIn("/assets%23v1/", cold["packs"]["tools"]["url"])
        manifest = self.baseline(release_tag=tag)
        self.assertEqual(manifest["release_tag"], tag)
        resource_url = manifest["resource_archive"]["url"].encode("ascii")
        with zipfile.ZipFile(self.full) as archive:
            self.assertIn(resource_url, archive.read(PIN))
        self.assertIn(resource_url, self.entries[PIN].read_bytes())
        with self.assertRaisesRegex(ValueError, "RESOURCE_URL.*--tag"):
            generator.main(["--tag", "v1.4.1"])
        urls = [manifest["raw_base_url"], manifest["files"][ENTRY]["url"],
                manifest["runtime_archives"]["cu118"]["url"]]
        urls.extend(manifest[key]["url"] for key in ("patch_archive", "exe", "resource_archive", "full_archive"))
        for url in urls:
            with self.subTest(url=url):
                parsed = urlsplit(url)
                self.assertIn(encoded, parsed.path.split("/"))
                self.assertEqual(parsed.fragment, "")
        for invalid in ("", "bad tag", "v1\x7f", "v1/sub", "v1\\sub"):
            with self.subTest(tag=invalid), self.assertRaisesRegex(ValueError, "发布标签无效"):
                self.hotfix(release_tag=invalid)

        # Pre-history manifests only retain the original tag in the inherited download URLs.
        legacy = self.hotfix()
        del legacy["protected_tags"]
        self.base.write_bytes(packager.json_bytes(legacy))
        (self.root / "hotfix.json").unlink()
        with patch.object(generator, "APP_BUILD", 102), self.assertRaisesRegex(ValueError, "受保护"):
            self.hotfix(release_tag=tag)

        # Recover the canonical URL even if the only available history has an unescaped '#'.
        self.cold.unlink()
        tool = legacy["packs"]["tools"]
        encoded_url = tool["url"]
        tool["url"] = encoded_url.replace("%23", "#")
        snapshot = self.root / "legacy.json"
        snapshot.write_bytes(packager.json_bytes(legacy))
        with redirect_stdout(io.StringIO()):
            packager.main(["--cold-packs", "--cold-tag", "assets-v2", "--base-manifest", str(snapshot)])
        history = packager.load_cold_packs(self.cold)["history"]
        self.assertEqual(history[tool["url"]], tool["sha256"])
        self.assertEqual(history[encoded_url], tool["sha256"])

    def test_cold_theme_requires_a_tracked_percent_encoded_fallback(self):
        name = "themes/assets/雨 天.png"
        self.put(name, b"rain")
        self.cold_packs()
        self.baseline()
        manifest = self.hotfix()
        entry = manifest["files"][name]
        self.assertEqual(entry["pack"], "themes")
        self.assertEqual(entry["url"], manifest["raw_base_url"] + "/themes/assets/%E9%9B%A8%20%E5%A4%A9.png")
        self.tracked.remove(name)
        with self.assertRaisesRegex(ValueError, "老客户端无法回退下载.*雨 天.png"):
            self.hotfix(release_tag="v1.4.2", allow_same_build=True)

    def test_both_steps_reject_cold_changes_additions_and_deletions(self):
        base = self.baseline()
        self.cold_packs()

        def assert_blocked(name):
            for action in (self.patch_only, self.hotfix):
                with self.subTest(name=name, step=action.__name__), self.assertRaisesRegex(ValueError, name):
                    action()

        for name in (TOOL, MODEL):
            original = self.entries[name].read_bytes()
            self.put(name, b"changed")
            assert_blocked(name)
            self.put(name, original)
        extra = "models/extra.onnx"
        self.put(extra, b"extra")
        assert_blocked(extra)
        del self.entries[extra]
        labels = self.entries.pop(LABELS)
        assert_blocked(LABELS)
        self.entries[LABELS] = labels

        # A matching base manifest cannot override a different pinned tools archive.
        self.put(TOOL, b"other tool")
        base["files"][TOOL].update(sha256=digest(b"other tool"), size=len(b"other tool"))
        self.base.write_bytes(json.dumps(base).encode("utf-8"))
        assert_blocked(TOOL)

    def test_entry_override_and_spec_guard_for_current_and_legacy_baselines(self):
        base = self.baseline()
        original_entry = self.entries[ENTRY].read_bytes()
        self.put(ENTRY, b"import os\n")
        self.patch_only()
        with self.assertRaisesRegex(ValueError, "app_entry.py.*EXE"):
            self.hotfix()
        allowed = self.hotfix(allow_entry_change=True)
        self.assertEqual(allowed["exe"], base["exe"])
        self.assertEqual(allowed["files"][ENTRY]["sha256"], digest(b"import os\n"))

        self.stack.enter_context(patch.object(generator, "APP_BUILD", 102))
        self.put(ENTRY, original_entry)
        self.patch_only()
        old_spec = self.spec.read_bytes()
        self.spec.write_bytes(old_spec + b"# changed\n")
        with self.assertRaisesRegex(ValueError, "VoiceExtractor.spec.*EXE"):
            self.hotfix()
        del base["spec_sha256"]
        self.base.write_bytes(json.dumps(base).encode("utf-8"))
        with patch.object(generator.subprocess, "check_output", return_value=old_spec), \
                self.assertRaisesRegex(ValueError, "VoiceExtractor.spec.*EXE"):
            self.hotfix()
        with patch.object(generator.subprocess, "check_output", side_effect=subprocess.CalledProcessError(128, "git show")):
            with self.assertRaisesRegex(ValueError, "无法校验基线 VoiceExtractor.spec.*--allow-entry-change"):
                self.hotfix()
            self.assertEqual(self.hotfix(release_tag="v1.4.2", allow_entry_change=True)["exe"], base["exe"])

    def test_build_override_never_allows_downgrade_or_invalid_baseline_assets(self):
        base = self.baseline()
        with patch.object(generator, "APP_BUILD", 100):
            with self.assertRaisesRegex(ValueError, "APP_BUILD"):
                self.hotfix()
            self.assertEqual(self.hotfix(allow_same_build=True)["build"], 100)
        with patch.object(generator, "APP_BUILD", 99), self.assertRaisesRegex(ValueError, "APP_BUILD"):
            self.hotfix(allow_same_build=True)
        for key, field, value in (("exe", "url", "relative.exe"), ("resource_archive", "size", 0),
                                  ("full_archive", "sha256", "abc")):
            invalid = {**base, key: {**base[key], field: value}}
            self.base.write_bytes(json.dumps(invalid).encode("utf-8"))
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.hotfix()

    def prepare_source_tree(self):
        # Exercise collect_files and the model pin check with a self-contained portable tree.
        self.mock_sources.close()
        for name in ("extract_cli.py", "README.md", "LICENSE", "requirements-extra.txt"):
            self.put(name, b"# source\n")
        self.put(LABELS, b"id,label\n1,voice\n")
        self.put("launcher/app_updater.py", b"APP_BUILD = 100\n")
        classifier = self.entries["models/anime_t3/classifier_v2.pt"]
        pin = f'DirectFile("{classifier.name}", [], "{digest(classifier.read_bytes())}")\n'
        self.put("launcher/desktop_bootstrap.py", pin.encode("utf-8"))
        for folder in ("dependencies", "tools"):
            shutil.copytree(self.root / folder, self.root.parent / "resource" / folder)

        untracked = "themes/assets/local only.png"
        self.put(untracked, b"local wallpaper")
        self.tracked.remove(untracked)

        def git_ls_files(args, *, cwd):
            self.assertEqual(cwd, self.root)
            self.assertEqual(args[:2], ["git", "ls-files"])
            names = self.tracked.copy()
            if "--others" in args:
                names.add(untracked)
            if "--" in args:
                folders = args[args.index("--") + 1:]
                names = {name for name in names if name.partition("/")[0] in folders}
            return ("\0".join(sorted(names)) + "\0").encode("utf-8")

        self.stack.enter_context(patch.object(subprocess, "check_output", side_effect=git_ls_files))

    def test_end_to_end_packager_to_bootstrap_and_hotfix_update(self):
        self.prepare_source_tree()
        self.baseline()
        descriptor = packager.build_cold_packs(None, self.dist, self.cold)
        self.assertEqual(set(descriptor["packs"]["themes"]["files"]), {WALLPAPER, THEME})
        launcher = "launcher/app_updater.py"
        self.put(launcher, b"APP_BUILD = 101\n")
        packager.build_patch_only(None, self.delta)
        generator.generate_code_hotfix(release_tag="v1.4.1", patch_zip=self.delta,
                                        output_manifest=self.base, dist_manifest=self.output)
        manifest = app_updater.validate_manifest(json.loads(self.output.read_bytes()))
        self.assertTrue(set(app_updater.REQUIRED_PROGRAM_FILES).issubset(manifest["files"]))
        self.assertTrue(set(packager.MODEL_FILES).issubset(manifest["files"]))

        install = self.root.parent / "installed"
        install.mkdir()
        shutil.copyfile(self.dist / "VoiceExtractor.exe", install / "VoiceExtractor.exe")
        shell_build = manifest["exe"]["build"]
        self.stack.enter_context(patch.object(app_updater, "APP_BUILD", shell_build))
        self.stack.enter_context(patch.object(release_manifest, "BUILTIN_EXE_BUILD", shell_build, create=True))
        self.stack.enter_context(patch.object(runtime_profile, "inspect_installed_runtime", return_value={}))
        self.assertTrue(portable_resources._can_bootstrap_from_packs(manifest))
        sources = {pack["url"]: self.dist / pack["asset_name"] for pack in descriptor["packs"].values()}
        sources[manifest["patch_archive"]["url"]] = self.delta
        sources[manifest["files"][LABELS]["url"]] = self.entries[LABELS]
        downloads = []

        def open_asset(request, timeout):
            downloads.append(request.full_url)
            return sources[request.full_url].open("rb")

        # Keep the client's real streaming checksum, extraction and atomic publication paths.
        self.stack.enter_context(patch.object(app_updater, "_urlopen", side_effect=open_asset))
        report = Mock()
        resource = portable_resources._install_program_from_packs(install, manifest, report)
        self.assertCountEqual(downloads, sources.keys())
        self.assertTrue(portable_resources.program_ready(resource))
        self.assertEqual((resource / WALLPAPER).read_bytes(), self.entries[WALLPAPER].read_bytes())
        self.assertEqual((resource / TOOL).read_bytes(), self.entries[TOOL].read_bytes())
        self.assertFalse(any((resource / name).exists() for name in packager.MODEL_FILES))
        for repair in (False, True):
            with self.subTest(allow_repair=repair):
                same = app_updater.compute_update_plan(install, manifest, allow_repair=repair)
                self.assertEqual((same.current_build, same.remote_build), (101, 101))
                self.assertFalse(same.has_update)
                self.assertEqual(same.download_bytes, 0)

        # A compressible lookup table makes the real planner prefer the patch over individual Raw files.
        worker = "desktop_worker.py"
        self.put(worker, f"OFFSETS = {list(range(4096))}\n".encode("ascii"))
        build = manifest["build"] + 1
        self.put(launcher, f"APP_BUILD = {build}\n".encode("ascii"))
        with patch.object(generator, "APP_BUILD", build), redirect_stdout(io.StringIO()):
            packager.main(["--patch-only"])
            generator.main(["--code-hotfix", "--tag", f"v1.4.1-b{build}"])
        updated = app_updater.validate_manifest(json.loads(self.output.read_bytes()))
        plan = app_updater.compute_update_plan(install, updated)
        self.assertEqual((plan.current_build, plan.remote_build), (101, build))
        self.assertEqual({delta.path for delta in plan.changed_files}, {launcher, worker})
        self.assertEqual(plan.removed_files, [])
        self.assertTrue(plan.use_patch_archive)
        self.assertEqual(plan.download_bytes, updated["patch_archive"]["size"])
        downloads.clear()
        patch_url = updated["patch_archive"]["url"]
        sources = {patch_url: self.delta}
        result = app_updater._apply_code_update(install, plan, report)
        self.assertEqual(downloads, [patch_url])
        self.assertEqual((result["build"], result["updated_files"], result["removed_files"]), (build, 2, 0))
        self.assertIs(result["launcher_updated"], True)
        self.assertIs(result["exe_updated"], False)
        for name in (worker, launcher):
            self.assertEqual((resource / name).read_bytes(), self.entries[name].read_bytes())
        self.assertTrue(portable_resources.program_ready(resource))
        self.assertEqual(app_updater.load_update_state(install)["launcher_hashes"][launcher],
                         updated["files"][launcher]["sha256"])


if __name__ == "__main__":
    unittest.main()
