"""Package runtime files and pin the desktop resource download checksum."""
from __future__ import annotations

import argparse
import ast
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import quote, unquote, urlsplit
import zipfile


ROOT = Path(__file__).resolve().parents[1]
sys.path[:] = [str(ROOT)] + [path for path in sys.path if path != str(ROOT)]

from launcher import app_updater
from launcher.app_updater import APP_VERSION, GITHUB_REPO, SKIP_MANIFEST_SYNC_FILES

RELEASE_BASE = f'https://github.com/{GITHUB_REPO}/releases/download'
URL = f'{RELEASE_BASE}/v{APP_VERSION}/VoiceExtractor_resources.zip'
EXCLUDED_DIRECTORIES = {'__pycache__', 'bin', 'obj', 'tests', 'test', 'evaluation', 'docs', 'examples'}
EXCLUDED_FILES = {'launcher/update_manifest.json'}
RUNTIME_SUFFIXES = {'.py', '.json', '.yaml', '.yml', '.txt', '.csv', '.html', '.css', '.js',
                    '.svg', '.png', '.jpg', '.jpeg', '.webp', '.bmp', '.ico', '.typed',
                    '.dll', '.pyd', '.so'}
MODEL_FILES = ('models/anime_t3/classifier_v2.pt',
               'models/anime-speaker-char/anime_speaker_char_ecapa.onnx',
               'models/anime-speaker-va/anime_speaker_va_ecapa.onnx')
TOOL_FILES = ('tools/ffmpeg.exe', 'tools/ffprobe.exe')
COLD_PREFIXES = ('tools/', 'models/')
TEXT_SUFFIXES = {'.py', '.json', '.yaml', '.yml', '.txt', '.csv', '.md',
                 '.html', '.css', '.js', '.svg', '.typed'}
PACK_ID = re.compile(getattr(app_updater, 'PACK_ID_PATTERN', r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}'))
SHA256_HEX = re.compile(r'[0-9a-f]{64}')
REBUILD_HINT = '请升级冷分包或运行完整的 scripts/package_release.ps1。'


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _is_text(name: str) -> bool:
    path = Path(name)
    return (path.suffix.lower() in TEXT_SUFFIXES
            or any(part.endswith('.dist-info') for part in path.parts)
            or path.name.upper().startswith(('LICENSE', 'COPYING', 'NOTICE')))


def normalized_bytes(name: str, file: Path) -> bytes:
    data = file.read_bytes()
    if _is_text(name) and b'\r\n' in data:
        try:
            data.decode('utf-8')
        except UnicodeDecodeError:
            return data
        return data.replace(b'\r\n', b'\n')
    return data


def normalized_file_digest(name: str, file: Path) -> tuple[str, int]:
    # Stream the large tools and models. Text must be hashed as it appears in the ZIP.
    if not _is_text(name):
        return sha256(file), file.stat().st_size
    data = normalized_bytes(name, file)
    return hashlib.sha256(data).hexdigest(), len(data)


@contextmanager
def atomic_output(destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + '.part')
    try:
        yield temporary
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def json_bytes(data: dict) -> bytes:
    return (json.dumps(data, ensure_ascii=False, indent=2) + '\n').encode('utf-8')


def write_json(data: dict, *destinations: Path) -> None:
    encoded = json_bytes(data)
    with ExitStack() as stack:
        for destination in dict.fromkeys(destinations):
            stack.enter_context(atomic_output(destination)).write_bytes(encoded)


def valid_file_metadata(meta: object) -> bool:
    return (isinstance(meta, dict) and isinstance(meta.get('sha256'), str)
            and SHA256_HEX.fullmatch(meta['sha256']) is not None
            and type(meta.get('size')) is int and meta['size'] >= 0)


def validate_release_tag(tag: str) -> None:
    if not isinstance(tag, str) or not tag or re.search(r'[\s/\\\x00-\x1f\x7f-\x9f]', tag):
        raise ValueError(f'发布标签无效，不能为空或包含空白、控制字符、斜杠或反斜杠：{tag!r}')


def read_manifest(path: Path) -> dict:
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError(f'发布清单必须为 JSON 对象：{path}')
    return data


def manifest_tags(manifest: dict, field: str) -> set[str]:
    tags = manifest.get(field, [])
    if not isinstance(tags, list) or not all(isinstance(tag, str) and tag.strip() for tag in tags):
        raise ValueError(f'发布清单 {field} 必须为非空字符串组成的列表')
    return set(tags)


def release_asset_parts(url: str) -> tuple[str, str] | None:
    # Legacy releases interpolated tags verbatim, including '#' and '?' before the asset name.
    match = re.search(r'/releases/download/([^/]+)/([^/?#]+)(?:[?#].*)?$', url)
    return (unquote(match[1]), unquote(match[2])) if match else None


def validate_launcher_module_path(name: str) -> None:
    key = name.casefold()
    if key.startswith('launcher/') and key.endswith('.py') and name != name.lower():
        raise ValueError(f'启动器模块完整路径必须为小写以兼容旧版外壳：{name}')


def validate_asset(name: str, meta: dict) -> None:
    if not valid_file_metadata(meta) or not meta['size']:
        raise ValueError(f'{name} 的 SHA-256 或文件大小无效')
    _validate_download_url(name, meta.get('url'))


def _validate_download_url(name: str, url: object) -> None:
    if not isinstance(url, str) or re.search(r'[\s\\\x00-\x1f\x7f-\x9f]', url):
        raise ValueError(f'{name} 的下载地址无效')
    parts = urlsplit(url)
    if (parts.scheme != 'https' or not parts.hostname or parts.username is not None
            or parts.port == 0 or not parts.path.strip('/')):
        raise ValueError(f'{name} 需要完整的 HTTPS 下载地址')


def load_cold_packs(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None
    if (not isinstance(data, dict) or type(data.get('schema')) is not int or data['schema'] != 1
            or not isinstance(data.get('packs'), dict)):
        raise ValueError(f'冷分包描述符格式无效：{path}')
    validate_release_tag(data.get('release_tag'))
    history = data.get('history', {})
    if not isinstance(history, dict):
        raise ValueError(f'冷分包 history 必须为 URL 到 SHA-256 的映射：{path}')
    for url, digest in history.items():
        _validate_download_url('冷分包 history', url)
        if not isinstance(digest, str) or not SHA256_HEX.fullmatch(digest):
            raise ValueError(f'冷分包 history 中的 SHA-256 无效：{url}')
    members = set()
    for pack_id, pack in data['packs'].items():
        if not PACK_ID.fullmatch(pack_id):
            raise ValueError(f'冷分包 ID 无效：{pack_id}')
        validate_asset(pack_id, pack)
        asset = pack.get('asset_name')
        if (not isinstance(asset, str) or not asset or Path(asset).name != asset
                or not isinstance(pack.get('files'), dict)):
            raise ValueError(f'冷分包文件信息无效：{pack_id}')
        for name, meta in pack['files'].items():
            key = name.casefold()
            prefix = name.partition('/')[0]
            if (key in members or any(part in ('', '.', '..') for part in name.split('/'))
                    or any(char in name for char in ('\\', ':', '\0'))
                    or (prefix != pack_id and ({prefix, pack_id} & {'tools', 'themes'}))
                    or not valid_file_metadata(meta)):
                raise ValueError(f'冷分包成员无效或重复：{pack_id}/{name}')
            members.add(key)
    return data


def matching_pack(cold: dict | None, name: str, digest: str) -> str | None:
    if cold and not name.startswith('models/'):
        for pack_id, pack in cold['packs'].items():
            if pack['files'].get(name, {}).get('sha256') == digest:
                return pack_id
    return None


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


def collect_files(gpt_root: Path | None) -> dict[str, Path]:
    entries: dict[str, Path] = {}

    def add(file: Path, name: str, source: Path) -> None:
        if file.is_symlink() or not file.resolve().is_relative_to(source.resolve()):
            raise ValueError(f'Runtime file escapes its source directory: {name}')
        if not file.is_file():
            raise FileNotFoundError(file)
        entries[name] = file

    tracked = subprocess.check_output(
        ['git', 'ls-files', '-z', '--cached', '--', 'extractor', 'launcher', ':(icase,glob)launcher/**/*.py',
         'vendor', 'themes', 'tools', 'models'],
        cwd=ROOT,
    ).decode('utf-8').split('\0')
    for name in filter(None, tracked):
        if name in EXCLUDED_FILES:
            continue
        if (ROOT / name).is_file() and (name.startswith(COLD_PREFIXES) or runtime_file(Path(name))):
            validate_launcher_module_path(name)
            add(ROOT / name, name, ROOT)

    local_resource = None if gpt_root is not None else next(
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
        gpt_root = (gpt_root or Path(os.environ.get('VOICE_EXTRACT_GPT_ROOT', ROOT.parent / 'GPT-SoVITS'))).resolve()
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
    for name in TOOL_FILES:
        add(tools_root / Path(name).name, name, tools_root)
    for name in ('desktop_worker.py', 'extract_cli.py', 'README.md', 'LICENSE',
                 'requirements-extra.txt'):
        add(ROOT / name, name, ROOT)
    add(ROOT / 'models/panns/class_labels_indices.csv', 'models/panns/class_labels_indices.csv', ROOT)
    model_roots = (ROOT, ROOT / 'resource', ROOT.parent / 'resource', ROOT.parent.parent / 'resource')
    for name in MODEL_FILES:
        source = next((base for base in model_roots if (base / name).is_file()), ROOT)
        file = source / name
        add(file, name, source)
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


def collect_hotfix_files(gpt_root: Path | None, base_files: dict | None, cold: dict | None) -> dict[str, Path]:
    """Both hotfix steps must independently verify the entire bundled cold inventory."""
    try:
        entries = collect_files(gpt_root)
    except (FileNotFoundError, ValueError) as exc:
        raise ValueError(f'轻热更源文件缺失或校验失败：{exc}。{REBUILD_HINT}') from exc

    local = {name for name in entries if name.startswith(COLD_PREFIXES)}
    checks = []
    if base_files is not None:
        checks.append(('基线清单', local, {k: v for k, v in base_files.items() if k.startswith(COLD_PREFIXES)}))
    if cold and 'tools' in cold['packs']:
        checks.append(('tools 冷分包', {k for k in local if k.startswith('tools/')}, cold['packs']['tools']['files']))

    digests = {}
    for source, names, expected in checks:
        mismatch = names.symmetric_difference(expected)
        if mismatch:
            raise ValueError(f'冷文件相对{source}新增或缺失：{", ".join(sorted(mismatch))}。{REBUILD_HINT}')
        for name in sorted(names):
            if name not in digests:
                try:
                    digests[name] = normalized_file_digest(name, entries[name])
                except FileNotFoundError as exc:
                    raise ValueError(f'冷文件缺失：{name}。{REBUILD_HINT}') from exc
            digest, size = digests[name]
            meta = expected[name]
            if not isinstance(meta, dict) or digest != meta.get('sha256') or size != meta.get('size', size):
                raise ValueError(f'冷文件与{source}不一致：{name}。{REBUILD_HINT}')
    return entries


def _patch_candidate(name: str) -> bool:
    key = name.casefold()
    return (key != 'launcher/release_manifest.py' and key not in SKIP_MANIFEST_SYNC_FILES
            and not key.startswith(COLD_PREFIXES))


def _cold_theme(cold: dict | None, name: str, digest: str) -> bool:
    return name.startswith('themes/') and matching_pack(cold, name, digest) == 'themes'


def expected_patch_members(
    entries: dict[str, Path], cold: dict | None,
) -> tuple[dict[str, tuple[str, int]], dict[str, tuple[str, int]]]:
    """Recompute the ZIP inventory from current sources, independently of the supplied patch."""
    expected_patch = {}
    cold_themes = {}
    for name, file in entries.items():
        if not _patch_candidate(name):
            continue
        digest, size = normalized_file_digest(name, file)
        members = cold_themes if _cold_theme(cold, name, digest) else expected_patch
        members[name] = (digest, size)
    return expected_patch, cold_themes


def _write_zip(path: Path, entries: dict[str, Path], level: int, *, skip_themes: dict | None = None,
               resource_url: str = URL) -> dict:
    files = {}
    seen_keys: set[str] = set()
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED, compresslevel=level) as package:
        for name, file in sorted(entries.items()):
            validate_launcher_module_path(name)
            key = name.casefold()
            if key in seen_keys:
                raise ValueError(f'打包输入包含大小写冲突文件：{name}')
            seen_keys.add(key)
            if name == 'launcher/release_manifest.py':
                # Never embed the checksum of the enclosing archive in that archive.
                data = (f'RESOURCE_URL = {resource_url!r}\nRESOURCE_SHA256 = ""\n'
                        f'REQUIRED_MODEL_FILES = {MODEL_FILES!r}\n').encode('utf-8')
            else:
                data = normalized_bytes(name, file)
            digest = hashlib.sha256(data).hexdigest()
            if _cold_theme(skip_themes, name, digest):
                continue
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 0
            info.external_attr = 0o644 << 16
            # ZipInfo overrides the ZipFile default compression level.
            package.writestr(info, data, compresslevel=level)
            files[name] = {'sha256': digest, 'size': len(data)}
            del data
    return {'sha256': sha256(path), 'size': path.stat().st_size, 'files': files}


def build_cold_packs(gpt_root: Path | None, output_dir: Path, cold_manifest: Path,
                     cold_tag: str = 'assets-v1', cold_version: str = 'v1', *,
                     base_manifest: Path | None = None) -> dict:
    if not PACK_ID.fullmatch(cold_version):
        raise ValueError('冷分包版本号无效')
    validate_release_tag(cold_tag)
    encoded_tag = quote(cold_tag, safe='')
    previous = load_cold_packs(cold_manifest)
    history = dict(previous.get('history', {})) if previous else {}
    known_cold_tags = set()

    def remember(url: str, digest: str) -> None:
        if history.setdefault(url, digest) != digest:
            asset = url.rsplit('/', 1)[-1]
            raise ValueError(f'不可覆盖历史上已发布的不可变冷分包 {asset}（{url}），请升级 --cold-version 或 --cold-tag。')

    if previous:
        previous_tag = quote(previous['release_tag'], safe='')
        for old in previous['packs'].values():
            remember(old['url'], old['sha256'])
            # Older descriptors interpolated the tag verbatim. Keep its encoded URL locked across hops.
            remember(f"{RELEASE_BASE}/{previous_tag}/{old['asset_name']}", old['sha256'])

    if base_manifest is None:
        parent = cold_manifest.resolve().parent
        root = parent.parent if parent.name == 'scripts' else parent
        base_manifest = root / 'launcher/update_manifest.json'
    if base_manifest.exists():
        base = read_manifest(base_manifest)
        known_cold_tags = manifest_tags(base, 'cold_pack_tags')
        published = base.get('packs', {})
        if not isinstance(published, dict):
            raise ValueError('发布清单的 packs 必须为 JSON 对象')
        for pack_id, pack in published.items():
            if (not isinstance(pack, dict) or not isinstance(pack.get('sha256'), str)
                    or not SHA256_HEX.fullmatch(pack['sha256'])):
                raise ValueError(f'发布清单的冷分包 {pack_id} SHA-256 无效')
            _validate_download_url(pack_id, pack.get('url'))
            remember(pack['url'], pack['sha256'])
            parts = release_asset_parts(pack['url'])
            if parts:
                tag, asset = parts
                known_cold_tags.add(tag)
                canonical = f"{RELEASE_BASE}/{quote(tag, safe='')}/{quote(asset, safe='')}"
                remember(canonical, pack['sha256'])

    entries = collect_files(gpt_root)
    groups = {
        'tools': {name: entries[name] for name in TOOL_FILES},
        'themes': {name: file for name, file in entries.items() if name.startswith('themes/')},
    }
    packs = {}
    descriptor = {'schema': 1, 'release_tag': cold_tag, 'packs': packs}
    # Stage both archives before publishing either, then replace the descriptor last.
    with ExitStack() as stack:
        manifest_part = stack.enter_context(atomic_output(cold_manifest))
        for pack_id, files in groups.items():
            asset = f'VoiceExtractor_{pack_id}_{cold_version}.zip'
            url = f'{RELEASE_BASE}/{encoded_tag}/{asset}'
            if previous is None and url not in history and cold_tag in known_cold_tags:
                raise ValueError(f'冷分包标签 {cold_tag} 已被占用，无法确认 {asset} 的历史摘要，'
                                 '请恢复原冷分包描述符或升级 --cold-tag。')
            temporary = stack.enter_context(atomic_output(output_dir / asset))
            pack = {'asset_name': asset, 'url': url, **_write_zip(temporary, files, 6)}
            remember(url, pack['sha256'])
            packs[pack_id] = pack
        descriptor['history'] = dict(sorted(history.items()))
        manifest_part.write_bytes(json_bytes(descriptor))
    return descriptor


def _build_patch(entries: dict[str, Path], destination: Path, cold: dict | None) -> str:
    patch = {name: file for name, file in entries.items() if _patch_candidate(name)}
    with atomic_output(destination) as temporary:
        return _write_zip(temporary, patch, 9, skip_themes=cold)['sha256']


def build_patch_only(gpt_root: Path | None, destination: Path, *, cold_packs_path: Path | None = None,
                     base_manifest: Path | None = None) -> str:
    cold = load_cold_packs(cold_packs_path or ROOT / 'scripts/cold_packs.json')
    base_path = base_manifest or ROOT / 'launcher/update_manifest.json'
    base_files = None
    if base_path.exists():
        base = json.loads(base_path.read_text(encoding='utf-8'))
        if not isinstance(base, dict) or not isinstance(base.get('files'), dict):
            raise ValueError(f'基线清单缺少文件校验表：{base_path}')
        base_files = base['files']
    entries = collect_hotfix_files(gpt_root, base_files, cold)
    return _build_patch(entries, destination, cold)


def build(gpt_root: Path | None, destination: Path, *, cold_packs_path: Path | None = None,
          release_tag: str | None = None) -> str:
    tag = release_tag or f'v{APP_VERSION}'
    validate_release_tag(tag)
    encoded_tag = quote(tag, safe='')
    resource_url = f'{RELEASE_BASE}/{encoded_tag}/VoiceExtractor_resources.zip'
    cold = load_cold_packs(cold_packs_path or ROOT / 'scripts/cold_packs.json')
    entries = collect_files(gpt_root)
    with atomic_output(destination) as temporary:
        digest = _write_zip(temporary, entries, 6, resource_url=resource_url)['sha256']
    with atomic_output(ROOT / 'launcher/release_manifest.py') as temporary:
        temporary.write_bytes(
            ('"""Generated by scripts/package_resources.py before building the EXE."""\n'
             f'BUILTIN_EXE_BUILD = {app_updater.APP_BUILD!r}\n'
             f'RESOURCE_URL = {resource_url!r}\nRESOURCE_SHA256 = {digest!r}\n'
             f'REQUIRED_MODEL_FILES = {MODEL_FILES!r}\n').encode('utf-8'))
    _build_patch(entries, destination.with_name('VoiceExtractor_patch.zip'), cold)
    return digest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpt-root', type=Path)
    parser.add_argument('--tag', default=f'v{APP_VERSION}', help='全量资源包及 EXE 内置下载地址的发布标签')
    parser.add_argument('--output', type=Path, default=ROOT / 'dist/VoiceExtractor_resources.zip')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--cold-packs', action='store_true', help='仅生成不可变的工具和主题冷分包')
    modes.add_argument('--patch-only', action='store_true', help='仅构建轻热更补丁')
    parser.add_argument('--cold-tag', default='assets-v1')
    parser.add_argument('--cold-version', default='v1')
    parser.add_argument('--cold-manifest', type=Path, default=ROOT / 'scripts/cold_packs.json')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'dist')
    parser.add_argument('--patch-output', type=Path, default=ROOT / 'dist/VoiceExtractor_patch.zip')
    default_base = ROOT / 'launcher/update_manifest.json'
    parser.add_argument('--base-manifest', type=Path, default=default_base if default_base.exists() else None)
    args = parser.parse_args(argv)
    if args.cold_packs:
        descriptor = build_cold_packs(args.gpt_root, args.output_dir, args.cold_manifest,
                                      args.cold_tag, args.cold_version, base_manifest=args.base_manifest)
        for pack in descriptor['packs'].values():
            print(f"{args.output_dir / pack['asset_name']}: {pack['size']} bytes; SHA256 {pack['sha256']}")
        print(args.cold_manifest)
        return
    if args.patch_only:
        output = args.patch_output
        digest = build_patch_only(args.gpt_root, output.resolve(), cold_packs_path=args.cold_manifest,
                                  base_manifest=args.base_manifest)
    else:
        output = args.output
        digest = build(args.gpt_root, output.resolve(), cold_packs_path=args.cold_manifest, release_tag=args.tag)
    print(f'{output}: {output.stat().st_size} bytes; SHA256 {digest}')


if __name__ == '__main__':
    main()
