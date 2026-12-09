"""封装可直接解压运行的 Voice Extractor 全量离线整合包。"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, nullcontext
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
from launcher.desktop_bootstrap import COMPONENTS, _component_ready
from launcher.portable_resources import sha256
from launcher.release_manifest import REQUIRED_MODEL_FILES, RESOURCE_SHA256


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


def excluded(relative: PurePosixPath) -> bool:
    parts = relative.as_posix().lower().split("/")
    # State directories are relative to the installation/resource root. Packages
    # such as numba/core/runtime contain importable code at deeper levels.
    return (parts[0] in STATE_DIRS or "__pycache__" in parts
            or parts[-1].endswith((".pyc", ".pyo"))
            or parts[-1].startswith("custom_background.") or parts[-1] in STATE_FILES
            or "/".join(parts) in TRAINING_WEIGHTS)


def validate_inputs(install_root: Path, dist_dir: Path) -> None:
    for path in (dist_dir / "VoiceExtractor.exe", dist_dir / "VoiceExtractor_resources.zip",
                 install_root / "resource/python/python.exe", ROOT / "README.md"):
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"缺少文件或文件为空：{path}")
    archive = dist_dir / "VoiceExtractor_resources.zip"
    actual = sha256(archive)
    if actual != RESOURCE_SHA256:
        raise ValueError(f"{archive} SHA-256 不匹配，清单为 {RESOURCE_SHA256}，实际为 {actual}")
    for spec in COMPONENTS:
        path = install_root / "resource" / spec.relative_path
        if not _component_ready(spec, path):
            raise ValueError(f"{spec.label} 缺失或校验失败：{path}")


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


def installed_files(resource: Path):
    for spec in COMPONENTS:
        directory = resource / spec.relative_path
        if spec.kind == "direct":
            for item in spec.files:
                yield directory / item.filename
        elif spec.kind == "modelscope":
            yield from tree_files(directory, modelscope=True)
        elif spec.kind == "whisper":
            repo = directory / ("models--" + spec.model_id.replace("/", "--"))
            for subdir in ("refs", "snapshots"):
                if (repo / subdir).is_dir():
                    yield from tree_files(repo / subdir)
    yield from tree_files(resource / "python")
    if (resource / "python_packages").is_dir():
        yield from tree_files(resource / "python_packages")


def bundle_entries(program: zipfile.ZipFile, dist_dir: Path, resource: Path, *, split: bool = False):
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
    for path in installed_files(resource):
        relative = path.relative_to(resource)
        name = relative.as_posix()
        if excluded(relative) or name.casefold() in seen:
            continue
        # Read the blob under its snapshot name; never store a symlink in the ZIP.
        source = path.resolve(strict=True) if path.is_symlink() else path
        if not source.is_relative_to(resource) or not source.is_file():
            raise ValueError(f"资源路径不是安装目录内的普通文件：{path}")
        yield "resource/" + name, source


def entry_size(source: bytes | zipfile.ZipInfo | Path) -> int:
    if isinstance(source, bytes):
        return len(source)
    if isinstance(source, zipfile.ZipInfo):
        return source.file_size
    return source.stat().st_size


def write_entry(program: zipfile.ZipFile, package: zipfile.ZipFile, relative: str,
                source: bytes | zipfile.ZipInfo | Path) -> None:
    name = PREFIX + relative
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


def write_entries(program: zipfile.ZipFile, entries, package: zipfile.ZipFile | None) -> tuple[int, int]:
    count = 0
    total = 0
    for relative, source in entries:
        size = entry_size(source)
        if package is None:
            print(f"{size:>14}  {PREFIX}{relative}")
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


def build(install_root: Path, dist_dir: Path, output: Path, compress_level: int, dry_run: bool) -> None:
    validate_inputs(install_root, dist_dir)
    archive = dist_dir / "VoiceExtractor_resources.zip"
    temporary = None
    try:
        with zipfile.ZipFile(archive) as program:
            entries = bundle_entries(program, dist_dir, install_root / "resource")
            target = nullcontext(None)
            if not dry_run:
                if output in (archive, dist_dir / "VoiceExtractor.exe") or output.is_relative_to(install_root / "resource"):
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
                dry_run: bool, max_part_bytes: int) -> None:
    if not 0 < max_part_bytes <= 4_000_000_000:
        raise ValueError("--max-part-bytes 必须在 1 至 4,000,000,000 字节之间")
    validate_inputs(install_root, dist_dir)
    resource = install_root / "resource"
    outputs = [output_dir / f"VoiceExtractor_v{APP_VERSION}_离线整合包_{label}.zip"
               for label in ("1_主程序与环境", "2_AI模型包")]
    if not dry_run:
        if output_dir.is_relative_to(resource):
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
            entries = bundle_entries(program, dist_dir, resource, split=True)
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
    parser.add_argument("--output", type=Path,
                        default=DEFAULT_INSTALL_ROOT / f"VoiceExtractor_v{APP_VERSION}_全量离线整合包.zip")
    parser.add_argument("--compress-level", type=int, choices=range(10), default=1)
    parser.add_argument("--dry-run", action="store_true", help="校验并列出文件与大小")
    parser.add_argument("--split", action="store_true", help="输出两个可解压到同一目录的独立 ZIP")
    parser.add_argument("--max-part-bytes", type=int, default=3_990_000_000, help="双包模式下每包的严格字节上限")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_INSTALL_ROOT, help="双包模式的输出目录")
    args = parser.parse_args()
    try:
        if args.split:
            build_split(args.install_root.resolve(), args.dist_dir.resolve(), args.output_dir.resolve(),
                        args.compress_level, args.dry_run, args.max_part_bytes)
        else:
            build(args.install_root.resolve(), args.dist_dir.resolve(), args.output.resolve(),
                  args.compress_level, args.dry_run)
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        parser.exit(1, f"打包失败：{error}\n")
