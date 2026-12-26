"""Package runtime files and pin the desktop resource download checksum."""
from __future__ import annotations

import argparse
import ast
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from launcher.app_updater import APP_VERSION, GITHUB_REPO

URL = f'https://github.com/{GITHUB_REPO}/releases/download/v{APP_VERSION}/VoiceExtractor_resources.zip'
EXCLUDED_DIRECTORIES = {'__pycache__', 'bin', 'obj', 'tests', 'test', 'evaluation', 'docs', 'examples'}
EXCLUDED_FILES = {'launcher/update_manifest.json'}
RUNTIME_SUFFIXES = {'.py', '.json', '.yaml', '.yml', '.txt', '.csv', '.html', '.css', '.js',
                    '.svg', '.png', '.jpg', '.jpeg', '.webp', '.bmp', '.ico', '.typed',
                    '.dll', '.pyd', '.so'}
MODEL_FILES = ('models/anime_t3/classifier_v2.pt',
               'models/anime-speaker-char/anime_speaker_char_ecapa.onnx',
               'models/anime-speaker-va/anime_speaker_va_ecapa.onnx')


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def runtime_file(relative: Path) -> bool:
    if any(part.startswith('.') or part.lower() in EXCLUDED_DIRECTORIES for part in relative.parts):
        return False
    if relative.name.lower().startswith(('test_', 'conftest.', 'readme')):
        return False
    return (relative.suffix.lower() in RUNTIME_SUFFIXES
            or relative.name.upper().startswith(('LICENSE', 'COPYING', 'NOTICE'))
            or any(part.endswith('.dist-info') for part in relative.parts))


def validate_model(path: Path) -> None:
    if path.suffix == '.onnx':
        if path.stat().st_size == 0:
            raise ValueError(f'Empty ONNX model: {path}')
        return
    if path.name == 'classifier_v2.pt':
        manifest = ast.parse((ROOT / 'launcher/desktop_bootstrap.py').read_text(encoding='utf-8'))
        for node in ast.walk(manifest):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'DirectFile'):
                continue
            keywords = {kw.arg: kw.value for kw in node.keywords}
            filename = node.args[0] if node.args else keywords.get('filename')
            if not isinstance(filename, ast.Constant) or filename.value != path.name:
                continue
            expected = node.args[2] if len(node.args) > 2 else keywords.get('expected_hash')
            if expected is None:
                raise ValueError(f'Missing expected_hash for {path.name} in the desktop manifest')
            if sha256(path) != ast.literal_eval(expected):
                raise ValueError('The trained classifier does not match the desktop manifest')
            return
        raise ValueError(f'Missing DirectFile for {path.name} in the desktop manifest')
    raise ValueError(f'Unsupported runtime model: {path.name}')


def collect_files(gpt_root: Path) -> dict[str, Path]:
    entries: dict[str, Path] = {}

    def add(file: Path, name: str, source: Path) -> None:
        if file.is_symlink() or not file.resolve().is_relative_to(source.resolve()):
            raise ValueError(f'Runtime file escapes its source directory: {name}')
        if not file.is_file():
            raise FileNotFoundError(file)
        entries[name] = file

    tracked = subprocess.check_output(
        ['git', 'ls-files', '-z', '--cached', '--', 'extractor', 'launcher', 'vendor', 'themes'], cwd=ROOT,
    ).decode('utf-8').split('\0')
    for name in filter(None, tracked):
        if name in EXCLUDED_FILES:
            continue
        if (ROOT / name).is_file() and runtime_file(Path(name)):
            add(ROOT / name, name, ROOT)

    local_resource = next(
        (
            cand
            for cand in (ROOT.parent / 'resource', ROOT.parent.parent / 'resource', ROOT / 'resource')
            if (cand / 'dependencies/uvr5/vr.py').is_file()
        ),
        None,
    )
    if local_resource is not None:
        dep_pairs = (
            (local_resource / 'dependencies/uvr5', 'dependencies/uvr5'),
            (local_resource / 'dependencies/eres2net', 'dependencies/eres2net'),
        )
        license_src = (local_resource / 'dependencies/LICENSE.GPT-SoVITS', local_resource)
        tools_root = local_resource / 'tools'
    else:
        dep_pairs = (
            (gpt_root / 'tools/uvr5', 'dependencies/uvr5'),
            (gpt_root / 'GPT_SoVITS/eres2net', 'dependencies/eres2net'),
        )
        license_src = (gpt_root / 'LICENSE', gpt_root)
        tools_root = gpt_root / 'runtime'

    for source, target in dep_pairs:
        if not source.is_dir():
            raise FileNotFoundError(source)
        for file in sorted(source.rglob('*')):
            relative = file.relative_to(source)
            if file.is_file() and runtime_file(relative) and 'uvr5_weights' not in relative.parts:
                add(file, (Path(target) / relative).as_posix(), source)
    add(license_src[0], 'dependencies/LICENSE.GPT-SoVITS', license_src[1])
    for name in ('ffmpeg.exe', 'ffprobe.exe'):
        add(tools_root / name, f'tools/{name}', tools_root)
    for name in ('desktop_worker.py', 'extract_cli.py', 'README.md', 'LICENSE',
                 'requirements-extra.txt'):
        add(ROOT / name, name, ROOT)
    add(ROOT / 'models/panns/class_labels_indices.csv', 'models/panns/class_labels_indices.csv', ROOT)
    for name in MODEL_FILES:
        file = ROOT / name
        add(file, name, ROOT)
        validate_model(file)
    required = ('extractor/pipeline.py', 'launcher/voice_extractor_desktop.py',
                'launcher/studio_backend.py', 'launcher/studio_server.py',
                'launcher/studio_window.py', 'launcher/desktop_settings.py',
                'launcher/release_manifest.py', 'dependencies/uvr5/vr.py',
                'dependencies/eres2net/ERes2NetV2.py', 'dependencies/LICENSE.GPT-SoVITS')
    for name in required:
        if name not in entries:
            raise FileNotFoundError(f'Missing runtime source: {name}')
    return entries


def build(gpt_root: Path, destination: Path) -> str:
    entries = collect_files(gpt_root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + '.part')
    text_suffixes = {'.py', '.json', '.yaml', '.yml', '.txt', '.csv', '.md',
                     '.html', '.css', '.js', '.svg', '.typed'}
    fixed_dt = (2026, 1, 1, 0, 0, 0)
    try:
        with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as package:
            for name, file in sorted(entries.items()):
                info = zipfile.ZipInfo(name, date_time=fixed_dt)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                if name == 'launcher/release_manifest.py':
                    package.writestr(info, f'RESOURCE_URL = {URL!r}\nRESOURCE_SHA256 = ""\n'
                                     f'REQUIRED_MODEL_FILES = {MODEL_FILES!r}\n')
                elif (file.suffix.lower() in text_suffixes
                      or any(part.endswith('.dist-info') for part in Path(name).parts)
                      or Path(name).name.upper().startswith(('LICENSE', 'COPYING', 'NOTICE'))):
                    content = file.read_bytes()
                    try:
                        content.decode('utf-8')
                        package.writestr(info, content.replace(b'\r\n', b'\n'))
                    except UnicodeDecodeError:
                        package.writestr(info, content)
                else:
                    package.writestr(info, file.read_bytes())
        digest = sha256(temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    (ROOT / 'launcher/release_manifest.py').write_bytes(
        ('"""Generated by scripts/package_resources.py before building the EXE."""\n'
         f'RESOURCE_URL = {URL!r}\nRESOURCE_SHA256 = {digest!r}\n'
         f'REQUIRED_MODEL_FILES = {MODEL_FILES!r}\n').encode('utf-8'))

    # Build lightweight code-only incremental patch archive (~200 KB vs 226 MB full bundle)
    patch_dest = destination.with_name('VoiceExtractor_patch.zip')
    patch_tmp = patch_dest.with_suffix('.zip.part')
    patch_skip_prefixes = ('tools/', 'models/')
    try:
        with zipfile.ZipFile(patch_tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as patch_pkg:
            for name, file in sorted(entries.items()):
                if name == 'launcher/release_manifest.py' or name.startswith(patch_skip_prefixes):
                    continue
                info = zipfile.ZipInfo(name, date_time=fixed_dt)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                if (file.suffix.lower() in text_suffixes
                        or any(part.endswith('.dist-info') for part in Path(name).parts)
                        or Path(name).name.upper().startswith(('LICENSE', 'COPYING', 'NOTICE'))):
                    content = file.read_bytes()
                    try:
                        content.decode('utf-8')
                        patch_pkg.writestr(info, content.replace(b'\r\n', b'\n'))
                    except UnicodeDecodeError:
                        patch_pkg.writestr(info, content)
                else:
                    patch_pkg.writestr(info, file.read_bytes())
        patch_tmp.replace(patch_dest)
    finally:
        patch_tmp.unlink(missing_ok=True)
    return digest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpt-root', type=Path,
                        default=Path(os.environ.get('VOICE_EXTRACT_GPT_ROOT', ROOT.parent / 'GPT-SoVITS')))
    parser.add_argument('--output', type=Path, default=ROOT / 'dist/VoiceExtractor_resources.zip')
    args = parser.parse_args()
    digest = build(args.gpt_root.resolve(), args.output.resolve())
    print(f'{args.output}: {args.output.stat().st_size} bytes; SHA256 {digest}')
