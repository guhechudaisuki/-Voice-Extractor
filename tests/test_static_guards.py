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
PY310_KEYWORDS = {
    "builtins.zip": {"strict"},
    "dataclasses.dataclass": {"slots", "kw_only", "match_args"},
    "dataclasses.field": {"kw_only"},
    "dataclasses.make_dataclass": {"slots", "kw_only", "match_args"},
}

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
    "extractor.vocal_separator.load_roformer_yaml": {"yaml"},
    "extractor.vocal_separator.separator_cache_identity": {"extractor.media_cache", "extractor.nextgen.embedding_cache"},
    "extractor.vocal_separator.load_separator_weights": {"torch", "safetensors", "safetensors.torch"},
    "extractor.vocal_separator._create_roformer": {"bs_roformer.bs_roformer", "bs_roformer.mel_band_roformer"},
    "extractor.vocal_separator._read_frames": {"numpy", "torch", "torchaudio"},
    "extractor.vocal_separator._windows": {"numpy"},
    "extractor.vocal_separator._StemWriter.__init__": {"numpy"},
    "extractor.vocal_separator._StemWriter.add": {"numpy"},
    "extractor.vocal_separator.RoformerEngine.__init__": {"torch"},
    "extractor.vocal_separator.RoformerEngine.cpu_fallback": {"torch"},
    "extractor.vocal_separator.RoformerEngine._predict": {"numpy", "torch"},
    "extractor.vocal_separator.RoformerEngine._predict_batch": {"numpy"},
    "extractor.vocal_separator.RoformerEngine.separate_file": {"soundfile"},
    "extractor.sensevoice_onnx._SenseVoice.__init__": {"numpy"},
    "extractor.sensevoice_onnx._SenseVoice.to_device": {"onnxruntime"},
    "extractor.sensevoice_onnx._SenseVoice._features": {"numpy", "torch", "torchaudio"},
    "extractor.sensevoice_onnx._SenseVoice.transcribe": {"numpy"},
    "extractor.recall.stem_has_valid_speech": {"numpy"},
    "extractor.word_boundaries.snap_boundaries": {"numpy"},
    "extractor.model_pool.cuda_with_fp32_retry": {"torch"},
    "extractor.model_pool.run_single_torch_cpu": {"torch"},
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
        yield from root.glob("*.sh")
    else:
        yield from root.glob("*.*")


class _Python39Keywords(ast.NodeVisitor):
    """Resolve calls in their own namespace. Methods do not close over class attributes."""

    def __init__(self, enclosing=None, *, class_body=False):
        self.names = {"zip": "builtins.zip"} if enclosing is None else enclosing.copy()
        self.enclosing = enclosing if class_body else self.names
        self.errors = []

    def visit_Import(self, node):
        for alias in node.names:
            root = alias.name.partition(".")[0]
            self.names[alias.asname or root] = alias.name if alias.asname else root

    def visit_ImportFrom(self, node):
        module = "." * node.level + (node.module or "")
        for alias in node.names:
            if alias.name == "*":
                for name in PY310_KEYWORDS:
                    if name.startswith(module + "."):
                        self.names[name.rpartition(".")[2]] = name
            else:
                self.names[alias.asname or alias.name] = f"{module}.{alias.name}"

    def _resolve(self, func):
        if isinstance(func, ast.Name):
            return self.names.get(func.id)
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            module = self.names.get(func.value.id)
            if module in ("builtins", "dataclasses"):
                return f"{module}.{func.attr}"
        return None

    def visit_Name(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.names.pop(node.id, None)

    def visit_Assign(self, node):
        if isinstance(node, ast.AnnAssign):
            self.visit(node.annotation)
        if node.value is not None:
            self.visit(node.value)
        name = self._resolve(node.value)
        for target in node.targets if isinstance(node, ast.Assign) else (node.target,):
            self.visit(target)
            if name and isinstance(target, ast.Name):
                self.names[target.id] = name

    visit_AnnAssign = visit_NamedExpr = visit_Assign

    def visit_For(self, node):
        self.visit(node.iter)
        self.visit(node.target)
        for statement in (*node.body, *node.orelse):
            self.visit(statement)

    visit_AsyncFor = visit_For

    def _function_body(self, args, body):
        scope = _Python39Keywords(self.enclosing)
        for arg in ast.iter_child_nodes(args):
            if isinstance(arg, ast.arg):
                scope.names.pop(arg.arg, None)
        for statement in body:
            scope.visit(statement)
        self.errors.extend(scope.errors)

    def visit_FunctionDef(self, node):
        # Decorators, defaults and annotations are evaluated in the defining scope.
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, ast.stmt):
                self.visit(child)
        self.names.pop(node.name, None)
        self._function_body(node.args, node.body)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node):
        self.visit(node.args)
        self._function_body(node.args, (node.body,))

    def visit_ClassDef(self, node):
        for expr in (*node.decorator_list, *node.bases, *node.keywords):
            self.visit(expr)
        scope = _Python39Keywords(self.enclosing, class_body=True)
        for statement in node.body:
            scope.visit(statement)
        self.errors.extend(scope.errors)
        self.names.pop(node.name, None)

    def visit_ListComp(self, node):
        scope = _Python39Keywords(self.enclosing)
        for i, generator in enumerate(node.generators):
            (scope if i else self).visit(generator.iter)
            scope.visit(generator.target)
            for condition in generator.ifs:
                scope.visit(condition)
        for expr in (node.key, node.value) if isinstance(node, ast.DictComp) else (node.elt,):
            scope.visit(expr)
        self.errors.extend(scope.errors)

    visit_SetComp = visit_DictComp = visit_GeneratorExp = visit_ListComp

    def visit_Call(self, node):
        name = self._resolve(node.func)
        for keyword in node.keywords:
            if keyword.arg in PY310_KEYWORDS.get(name, ()):
                self.errors.append(f"line {keyword.lineno}: {name}(..., {keyword.arg}=...) requires Python 3.10")
        self.generic_visit(node)


def python39_keyword_errors(tree):
    visitor = _Python39Keywords()
    visitor.visit(tree)
    yield from visitor.errors


class StaticGuards(unittest.TestCase):
    def test_python39_keywords_follow_bindings_in_each_scope(self):
        tree = ast.parse("""
import dataclasses as dc
from builtins import zip as pairs
from dataclasses import field as column
def custom(zip, column):
    dc = factory()
    zip(strict=True)
    column(kw_only=True)
    dc.dataclass(slots=True)
class Example:
    pairs = factory()
    pairs(strict=True)
    def method(self):
        return pairs(strict=True)
def build():
    from dataclasses import make_dataclass as record
    return record("Row", [], slots=True, kw_only=True, match_args=False)
def independent(record):
    return record(slots=True)
column(kw_only=True)
""")
        errors = list(python39_keyword_errors(tree))
        self.assertEqual([error.partition(": ")[2] for error in errors], [
            f"{name}(..., {keyword}=...) requires Python 3.10"
            for name, keyword in (("builtins.zip", "strict"), ("dataclasses.make_dataclass", "slots"),
                                  ("dataclasses.make_dataclass", "kw_only"), ("dataclasses.make_dataclass", "match_args"),
                                  ("dataclasses.field", "kw_only"))
        ])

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
        studio_modules = {f"launcher.studio_{name}" for name in (
            "backend", "preferences", "runtime", "corpus", "transcription", "batches", "edits",
        )}
        pending.update(studio_modules)
        pending.add("launcher.app_entry")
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
            if module in studio_modules:
                for node in ast.walk(tree):
                    if isinstance(node, (ast.Import, ast.ImportFrom)):
                        for name in imported_names(node, package):
                            if (name.partition(".")[0] in excluded or ".".join(name.split(".")[:2]) in {
                                    "launcher.review_export", "launcher.dataset_merger"}):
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
        different = {name for name in shared if repo[name] != cloud[name]}
        self.assertEqual(different, {"config.py"})
        self.assertGreaterEqual(len(shared - different), 96, "Shared source files were lost in both checkouts")

    def test_source_format_and_python39(self):
        for root in (ROOT, CLOUD):
            if not root.is_dir():
                continue
            for path in sources(root):
                if path not in BUILD_SCRIPTS and path.suffix not in (".py", ".js", ".mjs", ".sh"):
                    continue
                if not path.is_file():
                    continue
                with self.subTest(file=str(path)):
                    data = path.read_bytes()
                    self.assertFalse(data.startswith(codecs.BOM_UTF8), "UTF-8 BOM")
                    self.assertFalse(b"\r" in data, "Expected LF line endings")
                    source = data.decode("utf-8")
                    if path.suffix == ".py":
                        tree = ast.parse(source, str(path), feature_version=(3, 9))
                        errors = list(python39_keyword_errors(tree))
                        self.assertFalse(errors, "\n".join(errors))

    def test_retired_checks_stay_removed(self):
        for name in OBSOLETE:
            path = ROOT / "scripts" / name
            self.assertFalse(path.exists() or path.is_symlink(), str(path))
