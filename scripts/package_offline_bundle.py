"""封装 Voice Extractor 离线整合包、双分卷或独立运行库升级包。"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from launcher.app_updater import APP_VERSION
from launcher.desktop_bootstrap import (
    ASR_MODELS, CACHE_SCHEMA_VERSION, COMPONENTS, ComponentSpec, _component_ready, components_ready,
)
from launcher.portable_resources import sha256
from launcher.release_manifest import REQUIRED_MODEL_FILES, RESOURCE_SHA256
from launcher.runtime_profile import PROFILE_CU118, PROFILE_CU128, inspect_installed_runtime


DEFAULT_INSTALL_ROOT = Path(r"X:\AboutAI\voice\提取")
PREFIX = "VoiceExtractor/"
SPLIT_GUIDE = (
    "请将包 1 和包 2 分别解压，两次都选择同一个目标文件夹。\r\n"
    "解压完成后，两包的文件会合并到同一个 VoiceExtractor 目录。\r\n"
    "打开该目录，双击 VoiceExtractor.exe 即可离线运行，无需安装或联网下载。\r\n"
).encode("utf-8")
STATE_DIRS = {"output", "work", "logs", "seeds", "cache", "temp", "runtime"}
STATE_FILES = {
    "voice_extractor_settings.json", "voice_extractor_studio_settings.json",
    "voice_extractor_installation.json", "update_state.json", ".portable_bundle.json",
}
TRAINING_WEIGHTS = {
    "models/anime-speaker-char/embedding_model.pth",
    "models/anime-speaker-va/embedding_model.pth",
}
MODELSCOPE_TEMP = {".ds_store", ".msc", ".mv", ".mdl"}


@dataclass(frozen=True)
class RuntimeSource:
    profile: str
    python_dir: Path
    packages_dir: Path | None

    @property
    def bundle_name(self) -> str:
        suffix = "_RTX50_cu128" if self.profile == PROFILE_CU128 else ""
        return f"VoiceExtractor_v{APP_VERSION}{suffix}"

    def contains(self, path: Path) -> bool:
        return path.is_relative_to(self.python_dir) or (
            self.packages_dir is not None and path.is_relative_to(self.packages_dir)
        )


def resolve_runtime(install_root: Path, profile: str = "auto", python_dir: Path | None = None,
                    packages_dir: Path | None = None) -> RuntimeSource:
    resource = install_root / "resource"
    python_dir = (python_dir or resource / "python").resolve()
    python = python_dir / "python.exe"
    if not python.is_file() or not python.stat().st_size:
        raise FileNotFoundError(f"缺少文件或文件为空：{python}")
    if packages_dir is None and python_dir == (resource / "python").resolve():
        if (resource / "python_packages").is_dir():
            packages_dir = resource / "python_packages"
    if packages_dir is not None:
        packages_dir = packages_dir.resolve()
        if not packages_dir.is_dir():
            raise NotADirectoryError(f"附加 Python 依赖目录不存在：{packages_dir}")
        if python_dir.is_relative_to(packages_dir) or packages_dir.is_relative_to(python_dir):
            raise ValueError("--python-dir 与 --packages-dir 不能相同或互相包含")
    detected = inspect_installed_runtime(install_root, python, nvidia_info={})["installed_profile"]
    if profile == "auto":
        profile = detected
    if profile not in (PROFILE_CU118, PROFILE_CU128):
        raise ValueError(f"无法识别受支持的运行库（{detected}）：{python_dir}，请检查环境或明确指定 --profile")
    if detected not in (profile, "unknown"):
        raise ValueError(f"--profile {profile} 与实际运行库 {detected} 不符：{python_dir}")
    return RuntimeSource(profile, python_dir, packages_dir)


def excluded(relative: PurePosixPath) -> bool:
    parts = relative.as_posix().lower().split("/")
    # State directories are relative to the installation/resource root. Packages
    # such as numba/core/runtime contain importable code at deeper levels.
    return (parts[0] in STATE_DIRS or "__pycache__" in parts
            or parts[-1].endswith((".pyc", ".pyo"))
            or parts[-1].startswith("custom_background.") or parts[-1] in STATE_FILES
            or "/".join(parts) in TRAINING_WEIGHTS)


def _bundled_asr(keys: set[str]) -> dict:
    for model in ASR_MODELS:
        if keys.issuperset(model["component_keys"]):
            return model
    raise ValueError("离线整合包至少需要一套完整的本地 ASR 模型及其依赖，请先安装并校验语音识别组件")


def _available_components(resource: Path, *, require_all_optional: bool = False) -> tuple[ComponentSpec, ...]:
    ready = []
    for spec in COMPONENTS:
        path = resource / spec.relative_path
        if _component_ready(spec, path):
            ready.append(spec)
        elif spec.optional and not require_all_optional:
            print(f"跳过未安装或校验未通过的可选组件 {spec.label}（{path}）")
        else:
            raise ValueError(f"{spec.label} 缺失或校验失败：{path}")
    _bundled_asr({spec.key for spec in ready})
    return tuple(ready)


def validate_inputs(install_root: Path, dist_dir: Path, *,
                    require_all_optional: bool = False) -> tuple[ComponentSpec, ...]:
    for path in (dist_dir / "VoiceExtractor.exe", dist_dir / "VoiceExtractor_resources.zip", ROOT / "README.md"):
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"缺少文件或文件为空：{path}")
    archive = dist_dir / "VoiceExtractor_resources.zip"
    actual = sha256(archive)
    if actual != RESOURCE_SHA256:
        raise ValueError(f"{archive} SHA-256 不匹配，清单为 {RESOURCE_SHA256}，实际为 {actual}")
    return _available_components(install_root / "resource", require_all_optional=require_all_optional)


def tree_files(directory: Path, *, modelscope: bool = False):
    def ignore(name: str) -> bool:
        low = name.lower()
        return (low == "__pycache__" or (modelscope and
                (low in MODELSCOPE_TEMP or Path(low).suffix in MODELSCOPE_TEMP)))

    def raise_walk_error(error):
        raise error

    for parent, dirs, files in os.walk(directory, onerror=raise_walk_error):
        dirs[:] = sorted(name for name in dirs if not ignore(name))
        for name in sorted(files):
            if not ignore(name):
                yield Path(parent) / name


def installed_files(resource: Path, components: tuple[ComponentSpec, ...] | None = None):
    if components is None:
        components = _available_components(resource)
    for spec in components:
        directory = resource / spec.relative_path
        if spec.kind == "direct":
            for item in spec.files:
                yield directory / item.filename
        elif spec.kind in ("modelscope", "zip"):
            yield from tree_files(directory, modelscope=spec.kind == "modelscope")
        elif spec.kind == "whisper":
            repo = directory / ("models--" + spec.model_id.replace("/", "--"))
            for subdir in ("refs", "snapshots"):
                if (repo / subdir).is_dir():
                    yield from tree_files(repo / subdir)


def runtime_entries(runtime: RuntimeSource):
    for name, directory in (("python", runtime.python_dir), ("python_packages", runtime.packages_dir)):
        if directory is None:
            continue
        for path in tree_files(directory):
            relative = PurePosixPath(name) / path.relative_to(directory)
            if excluded(relative):
                continue
            source = path.resolve(strict=True) if path.is_symlink() else path
            if not source.is_relative_to(directory) or not source.is_file():
                raise ValueError(f"运行库条目不在指定目录内或不是普通文件：{path}")
            yield relative.as_posix(), source


def bundle_entries(program: zipfile.ZipFile, dist_dir: Path, resource: Path, *,
                   runtime: RuntimeSource, split: bool = False, components: tuple[ComponentSpec, ...] | None = None):
    if components is None:
        components = _available_components(resource)
    keys = {spec.key for spec in components}
    asr = _bundled_asr(keys)
    yield "VoiceExtractor.exe", dist_dir / "VoiceExtractor.exe"
    yield "README.md", ROOT / "README.md"
    if split:
        yield "解压说明_两个压缩包解压到同一目录即可.txt", SPLIT_GUIDE
    files = []
    seen = set()
    for item in program.infolist():
        name = item.filename.removesuffix("/")
        relative = PurePosixPath(name)
        if (not name or name != relative.as_posix() or relative.is_absolute()
                or name.casefold().split("/", 1)[0] in ("python", "python_packages")
                or ".." in relative.parts or "\\" in name or ":" in name
                or name.casefold() == "program_manifest.json" or excluded(relative)
                or (item.external_attr >> 16) & 0o170000 == 0o120000):
            raise ValueError(f"基础资源包包含不适合离线分发的条目：{item.filename}")
        if name.casefold() in seen:
            raise ValueError(f"基础资源包包含重复条目：{name}")
        seen.add(name.casefold())
        if not item.is_dir():
            files.append(name)
        yield "resource/" + item.filename, item
    missing = set(REQUIRED_MODEL_FILES) - set(files)
    if missing:
        raise ValueError("基础资源包缺少必需模型：" + "、".join(sorted(missing)))
    manifest = json.dumps({"sha256": RESOURCE_SHA256, "files": files}).encode("utf-8")
    yield "resource/program_manifest.json", manifest
    # Empty path caches are resolved relative to the unpacked EXE on first launch.
    installation = {"version": APP_VERSION, "cache_schema": CACHE_SCHEMA_VERSION, "complete": True,
                    "runtime_profile": runtime.profile, "partial_install": not components_ready(keys), "assets": {}}
    yield "resource/voice_extractor_installation.json", json.dumps(installation).encode("utf-8")
    if not asr["default"]:
        defaults = {"asr_engine": asr["engine"], "asr_model": asr["id"]}
        yield "resource/voice_extractor_settings.json", json.dumps(defaults).encode("utf-8")
    for path in installed_files(resource, components):
        relative = path.relative_to(resource)
        name = relative.as_posix()
        if excluded(relative) or name.casefold() in seen:
            continue
        seen.add(name.casefold())
        # Read the blob under its snapshot name; never store a symlink in the ZIP.
        source = path.resolve(strict=True) if path.is_symlink() else path
        if not source.is_relative_to(resource) or not source.is_file():
            raise ValueError(f"资源路径不是安装目录内的普通文件：{path}")
        yield "resource/" + name, source
    for name, source in runtime_entries(runtime):
        yield "resource/" + name, source


def entry_size(source: bytes | zipfile.ZipInfo | Path) -> int:
    if isinstance(source, bytes):
        return len(source)
    if isinstance(source, zipfile.ZipInfo):
        return source.file_size
    return source.stat().st_size


def write_entry(program: zipfile.ZipFile | None, package: zipfile.ZipFile, relative: str,
                source: bytes | zipfile.ZipInfo | Path) -> None:
    name = PREFIX + relative if program is not None else relative
    if isinstance(source, bytes):
        package.writestr(name, source)
    elif isinstance(source, zipfile.ZipInfo):
        if source.is_dir():
            package.writestr(name, b"")
        else:
            with program.open(source) as incoming, package.open(name, "w", force_zip64=True) as outgoing:
                shutil.copyfileobj(incoming, outgoing, 1024 * 1024)
    else:
        package.write(source, name)


def write_entries(program: zipfile.ZipFile | None, entries, package: zipfile.ZipFile | None) -> tuple[int, int]:
    count = 0
    total = 0
    for relative, source in entries:
        size = entry_size(source)
        if package is None:
            print(f"{size:>14}  {PREFIX if program is not None else ''}{relative}")
        else:
            write_entry(program, package, relative, source)
        count += 1
        total += size
    return count, total


def write_split_entries(program: zipfile.ZipFile, entries, packages: list[zipfile.ZipFile],
                        staged_paths: list[Path], max_part_bytes: int):
    counts = [0, 0]
    totals = [0, 0]
    estimated_sizes = [0, 0]
    for relative, source in entries:
        size = entry_size(source)
        est_delta = source.compress_size if isinstance(source, zipfile.ZipInfo) else size
        part = 0
        if isinstance(source, Path) and relative.startswith(("resource/model/", "resource/models/")):
            part = 1
        elif isinstance(source, Path) and relative.startswith(("resource/python/", "resource/python_packages/")):
            p0_size = staged_paths[0].stat().st_size if staged_paths else estimated_sizes[0]
            est_delta = int(size * 0.55)
            if p0_size + est_delta >= max_part_bytes - 45_000_000:
                part = 1
        if packages:
            write_entry(program, packages[part], relative, source)
        else:
            estimated_sizes[part] += est_delta
        counts[part] += 1
        totals[part] += size
    return counts, totals


def build(install_root: Path, dist_dir: Path, output: Path, compress_level: int, dry_run: bool,
          *, runtime: RuntimeSource | None = None, runtime_only: bool = False,
          require_all_optional: bool = False) -> None:
    runtime = runtime or resolve_runtime(install_root)
    components = () if runtime_only else validate_inputs(
        install_root, dist_dir, require_all_optional=require_all_optional
    )
    archive = dist_dir / "VoiceExtractor_resources.zip"
    temporary = None
    try:
        with (nullcontext(None) if runtime_only else zipfile.ZipFile(archive)) as program:
            entries = (runtime_entries(runtime) if runtime_only else
                       bundle_entries(program, dist_dir, install_root / "resource",
                                      runtime=runtime, components=components))
            target = nullcontext(None)
            if not dry_run:
                if (output in (archive, dist_dir / "VoiceExtractor.exe") or runtime.contains(output)
                        or output.is_relative_to(install_root / "resource")):
                    raise ValueError(f"输出路径与打包输入冲突：{output}")
                output.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.stem + ".",
                                                 suffix=".zip.part", delete=False) as staging:
                    temporary = Path(staging.name)
                target = zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED,
                                         compresslevel=compress_level, allowZip64=True)
            with target as package:
                count, total = write_entries(program, entries, package)
        print(f"总条目数 {count:,}，压缩前总字节数 {total:,}")
        if temporary is not None:
            length = temporary.stat().st_size
            digest = sha256(temporary)
            temporary.replace(output)
            print(f"{output}\nZIP 大小 {length:,} 字节\nSHA-256 {digest}")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def build_split(install_root: Path, dist_dir: Path, output_dir: Path, compress_level: int,
                dry_run: bool, max_part_bytes: int, *, runtime: RuntimeSource | None = None,
                require_all_optional: bool = False) -> None:
    if not 0 < max_part_bytes <= 4_000_000_000:
        raise ValueError("--max-part-bytes 必须在 1 至 4,000,000,000 字节之间")
    runtime = runtime or resolve_runtime(install_root)
    components = validate_inputs(install_root, dist_dir, require_all_optional=require_all_optional)
    resource = install_root / "resource"
    outputs = [output_dir / f"{runtime.bundle_name}_离线整合包_{label}.zip"
               for label in ("1_主程序与环境", "2_AI模型包")]
    if not dry_run:
        if output_dir.is_relative_to(resource) or runtime.contains(output_dir):
            raise ValueError(f"输出目录与打包输入冲突：{output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)

    with ExitStack() as cleanup:
        staged = []
        with zipfile.ZipFile(dist_dir / "VoiceExtractor_resources.zip") as program, ExitStack() as writers:
            packages = []
            if not dry_run:
                for output in outputs:
                    with tempfile.NamedTemporaryFile(dir=output_dir, prefix=output.stem + ".",
                                                     suffix=".zip.part", delete=False) as temporary:
                        path = Path(temporary.name)
                        cleanup.callback(path.unlink, missing_ok=True)
                    staged.append(path)
                    packages.append(writers.enter_context(zipfile.ZipFile(
                        path, "w", zipfile.ZIP_DEFLATED, compresslevel=compress_level,
                    )))
            entries = bundle_entries(program, dist_dir, resource, runtime=runtime, split=True, components=components)
            counts, totals = write_split_entries(program, entries, packages, staged, max_part_bytes)

        if dry_run:
            print("预计分包采用基础资源 ZIP 中的压缩大小，Python 环境文件按原始大小的 55% 估算，其余文件按原始大小计算。")
            for index, output in enumerate(outputs):
                print(f"包 {index + 1} {output.name}：预计 {counts[index]:,} 个条目，压缩前 {totals[index]:,} 字节")
            return

        sizes = [path.stat().st_size for path in staged]
        for output, size in zip(outputs, sizes):
            if size >= max_part_bytes:
                raise ValueError(f"{output.name} 共 {size:,} 字节，必须严格小于 {max_part_bytes:,} 字节")
        seen = set()
        for path in staged:
            with zipfile.ZipFile(path) as package:
                for name in package.namelist():
                    key = name.casefold()
                    if key in seen:
                        raise ValueError(f"双包包含重复条目：{name}")
                    seen.add(key)
        digests = [sha256(path) for path in staged]
        for path, output in zip(staged, outputs):
            path.replace(output)
        for index, (output, size, digest) in enumerate(zip(outputs, sizes, digests)):
            print(f"包 {index + 1} {output}\n条目数 {counts[index]:,}，ZIP 大小 {size:,} 字节"
                  f"（{size / 2**30:.3f} GiB / {size / 10**9:.3f} GB）\nSHA-256 {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install-root", type=Path, default=DEFAULT_INSTALL_ROOT)
    parser.add_argument("--dist-dir", type=Path, default=ROOT / "dist")
    parser.add_argument("--output", type=Path, help="整包或运行库 ZIP 输出文件，默认按运行库版本命名")
    parser.add_argument("--profile", choices=("auto", PROFILE_CU118, PROFILE_CU128), default="auto",
                        help="默认从待打包的 Python 目录自动识别，不按打包机显卡选择")
    parser.add_argument("--python-dir", type=Path, help="含 python.exe 的目录，默认使用 resource/python")
    parser.add_argument("--packages-dir", type=Path, help="附加依赖目录；独立 Python 环境默认不混入本机依赖")
    parser.add_argument("--compress-level", type=int, choices=range(10), default=1)
    parser.add_argument("--dry-run", action="store_true", help="校验并列出文件与大小")
    parser.add_argument("--require-all-optional", action="store_true", help="整包和双包模式下要求所有可选组件均已安装且校验通过")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--split", action="store_true", help="输出两个可解压到同一目录的独立 ZIP")
    mode.add_argument("--runtime-only", action="store_true", help="仅生成运行库升级包，手动安装时解压至 resource 目录")
    parser.add_argument("--max-part-bytes", type=int, default=3_990_000_000, help="双包模式下每包的严格字节上限")
    parser.add_argument("--output-dir", type=Path, help="ZIP 输出目录，默认使用安装根目录")
    args = parser.parse_args()
    try:
        install_root = args.install_root.resolve()
        output_dir = (args.output_dir or install_root).resolve()
        runtime = resolve_runtime(install_root, args.profile, args.python_dir, args.packages_dir)
        if args.split:
            build_split(install_root, args.dist_dir.resolve(), output_dir, args.compress_level,
                        args.dry_run, args.max_part_bytes, runtime=runtime, require_all_optional=args.require_all_optional)
        else:
            filename = (f"VoiceExtractor_runtime_{runtime.profile}.zip" if args.runtime_only
                        else f"{runtime.bundle_name}_全量离线整合包.zip")
            output = (args.output or output_dir / filename).resolve()
            build(install_root, args.dist_dir.resolve(), output, args.compress_level, args.dry_run,
                  runtime=runtime, runtime_only=args.runtime_only, require_all_optional=args.require_all_optional)
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        parser.exit(1, f"打包失败：{error}\n")
