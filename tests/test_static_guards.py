"""Release contracts that must hold before the frozen UI starts."""

import ast
import codecs
import hashlib
from importlib.util import resolve_name
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
CLOUD = ROOT.parent / "VoiceExtractor-Cloud"
OBSOLETE = ("check_global_workbench.py", "check_peripheral_workbench.py", "check_peripheral_webui.cjs")
BUILD_SCRIPTS = {ROOT / "scripts" / name for name in ("build_launcher.ps1", "package_release.ps1", "package_hotfix.ps1")}

# Only these specific lazy dependencies belong to portable workers. Never
# exempt an entire module, or a new import in an existing worker function.
WORKER_IMPORTS = {
    "launcher.corpus_worker.execute": {"launcher.review_export", "launcher.dataset_merger"},
    "launcher.training_material.write_material": {"launcher.review_export"},
    "launcher.training_material._fade_edges": {"numpy"},
    "launcher.training_material._pad_silence": {"numpy"},
    "launcher.feedback.runtime_info": {"torch"},  # optional probe inside _isolated()
    "extractor.__getattr__": {"extractor.pipeline"},
    "extractor.asr_backend._TransformersASR.__init__": {"transformers"},
    "extractor.asr_backend._TransformersASR.to_device": {"torch"},
    "extractor.asr_backend._TransformersASR.transcribe": {"torch", "torchaudio", "extractor.stages.s06_transcription"},
    "extractor.asr_backend.ASRTranscriber.__init__": {"extractor.transcription", "torch"},
    "extractor.asr_backend.ASRTranscriber.transcribe_spans": {
        "extractor.audio", "extractor.transcription", "extractor.stages.s06_transcription",
    },
    "extractor.asr_backend.ASRTranscriber.transcribe_single_clip": {
        "extractor.audio", "extractor.stages.s06_transcription",
    },
    "extractor.sensevoice_onnx._SenseVoice.__init__": {"numpy"},
    "extractor.sensevoice_onnx._SenseVoice.to_device": {"onnxruntime"},
    "extractor.sensevoice_onnx._SenseVoice._features": {"numpy", "torch", "torchaudio"},
    "extractor.sensevoice_onnx._SenseVoice.transcribe": {"numpy"},
    "extractor.recall.stem_has_valid_speech": {"numpy"},
    "extractor.word_boundaries.snap_boundaries": {"numpy"},
    "extractor.model_pool.cuda_with_fp32_retry": {"torch"},
    "extractor.model_pool.ModelPool._move": {"torch"},
    "extractor.model_pool.ModelPool._release_cuda_cache": {"torch"},
    "extractor.model_store.read_checkpoint_metadata": {"torch", "safetensors"},
}


def module_path(name):
    if name.split(".")[0] in ("extractor", "launcher"):
        path = ROOT.joinpath(*name.split("."))
        for candidate in (path.with_suffix(".py"), path / "__init__.py"):
            if candidate.is_file():
                return candidate
    return None


def imported_names(node, package):
    if isinstance(node, ast.Import):
        for alias in node.names:
            yield alias.name
    else:
        base = resolve_name("." * node.level + (node.module or ""), package)
        if node.module:
            yield base
        # Also catch "from launcher import review_export" and "from . import audio".
        for alias in node.names:
            if alias.name != "*":
                yield base + "." + alias.name


def frozen_value(test):
    """Return the known truth value in the EXE, or None for an unknown condition."""
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        value = frozen_value(test.operand)
        return None if value is None else not value
    if isinstance(test, ast.Call) and isinstance(test.func, ast.Name) and test.func.id == "getattr":
        if (len(test.args) in (2, 3) and isinstance(test.args[0], ast.Name) and test.args[0].id == "sys"
                and isinstance(test.args[1], ast.Constant) and test.args[1].value == "frozen"):
            return True
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return False
    if isinstance(test, ast.Attribute) and isinstance(test.value, ast.Name):
        if (test.value.id, test.attr) == ("typing", "TYPE_CHECKING"):
            return False
        if (test.value.id, test.attr) == ("sys", "frozen"):
            return True
    return None


def import_sites(statements, scope, optional=False):
    for node in statements:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield node, scope, optional
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield from import_sites(node.body, scope + "." + node.name)
        elif isinstance(node, ast.If):
            value = frozen_value(node.test)
            if value is not False:
                yield from import_sites(node.body, scope, optional)
            if value is not True:
                yield from import_sites(node.orelse, scope, optional)
            # Several worker dispatchers return early when sys.frozen is true.
            active = node.body if value is True else node.orelse if value is False else []
            if active and isinstance(active[-1], (ast.Return, ast.Raise)):
                break
        elif isinstance(node, ast.Try):
            guarded = any(
                isinstance(name, ast.Name) and name.id in {"ImportError", "ModuleNotFoundError"}
                for handler in node.handlers if handler.type is not None
                for name in ast.walk(handler.type)
            )
            yield from import_sites(node.body, scope, optional or guarded)
            for handler in node.handlers:
                yield from import_sites(handler.body, scope, optional)
            yield from import_sites(node.orelse, scope, optional)
            yield from import_sites(node.finalbody, scope, optional)
        elif isinstance(node, (ast.With, ast.AsyncWith, ast.While, ast.For, ast.AsyncFor)):
            yield from import_sites(node.body, scope, optional)
            yield from import_sites(getattr(node, "orelse", ()), scope, optional)


def sources(root):
    # Only first-party source trees. In particular, do not parse installed
    # runtimes, vendor packages, build outputs or external UVR dependencies.
    for folder in ("extractor", "launcher", "scripts", "tests", "notebooks"):
        yield from (root / folder).rglob("*.*")
    if root == ROOT:
        yield root / "desktop_worker.py"
        yield root / "extract_cli.py"
    else:
        yield from root.glob("*.*")


class StaticGuards(unittest.TestCase):
    def test_frozen_import_closure(self):
        spec = ROOT / "VoiceExtractor.spec"
        tree = ast.parse(spec.read_text(encoding="utf-8"), str(spec))
        analysis, = (n for n in ast.walk(tree) if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Name) and n.func.id == "Analysis")
        options = {kw.arg: set(ast.literal_eval(kw.value)) for kw in analysis.keywords
                   if kw.arg in ("hiddenimports", "excludes")}
        excluded = options["excludes"]
        pending = {name for name in options["hiddenimports"]
                   if name.partition(".")[0] in ("launcher", "extractor")}
        pending.update(("launcher.app_entry", "launcher.studio_backend"))
        # Importing a hidden submodule also executes each package initializer.
        for name in tuple(pending):
            while "." in name:
                name = name.rpartition(".")[0]
                if module_path(name):
                    pending.add(name)
        self.assertFalse(pending & excluded, "A hidden import is explicitly excluded")
        seen, failures = set(), []
        while pending:
            module = pending.pop()
            if module in seen:
                continue
            seen.add(module)
            path = module_path(module)
            self.assertIsNotNone(path, f"{spec}: missing local module {module}")
            package = module if path.name == "__init__.py" else module.rpartition(".")[0]
            tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
            if module == "launcher.studio_backend":
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Import, ast.ImportFrom)):
                        for name in imported_names(node, package):
                            if ".".join(name.split(".")[:2]) in {"launcher.review_export", "launcher.dataset_merger"}:
                                self.fail(f"{path}:{node.lineno}: forbidden direct import {name}")
            for node, scope, optional in import_sites(tree.body, module):
                if optional:
                    continue
                for name in imported_names(node, package):
                    if any(name == dep or name.startswith(dep + ".") for dep in WORKER_IMPORTS.get(scope, ())):
                        continue
                    parts = name.split(".")
                    for i in range(1, len(parts) + 1):
                        prefix = ".".join(parts[:i])
                        if prefix in excluded:
                            failures.append(f"{path}:{node.lineno}: {scope} imports excluded {prefix}")
                            break
                        if prefix not in seen and module_path(prefix):
                            pending.add(prefix)
        self.assertFalse(failures, "\n" + "\n".join(sorted(set(failures))))

    @unittest.skipUnless((CLOUD / "extractor").is_dir(), "Cloud checkout unavailable")
    def test_shared_extractor(self):
        def hashes(base):
            base = base / "extractor"
            return {p.relative_to(base).as_posix(): hashlib.sha256(p.read_bytes()).digest()
                    for p in base.rglob("*.py")}

        repo, cloud = hashes(ROOT), hashes(CLOUD)
        shared = repo.keys() & cloud.keys()
        self.assertEqual(sorted(cloud.keys() - repo.keys()), [])
        self.assertEqual(sorted(repo.keys() - cloud.keys()), ["whisper_vulkan.py"])
        self.assertEqual({name for name in shared if repo[name] != cloud[name]}, {"asr_backend.py", "config.py"})
        self.assertGreaterEqual(len(shared) - 2, 94, "Shared source files were lost in both checkouts")

    def test_source_format_and_python39(self):
        for root in (ROOT, CLOUD):
            if not root.is_dir():
                continue
            for path in sources(root):
                if path not in BUILD_SCRIPTS and path.suffix not in (".py", ".js", ".mjs"):
                    continue
                if not path.is_file():
                    continue
                with self.subTest(file=str(path)):
                    data = path.read_bytes()
                    self.assertFalse(data.startswith(codecs.BOM_UTF8), "UTF-8 BOM")
                    self.assertFalse(b"\r" in data, "Expected LF line endings")
                    source = data.decode("utf-8")
                    if path.suffix == ".py":
                        ast.parse(source, str(path), feature_version=(3, 9))

    def test_retired_checks_stay_removed(self):
        for name in OBSOLETE:
            path = ROOT / "scripts" / name
            self.assertFalse(path.exists() or path.is_symlink(), str(path))
