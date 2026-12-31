"""Download and contain the portable desktop's program files."""
from __future__ import annotations

import ast
import hashlib
import http.client
import json
import logging
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tempfile
import time
from typing import Callable, Iterable
import urllib.error
from urllib.parse import urlsplit
import urllib.request
import zipfile

from launcher import app_updater
from launcher.app_updater import (
    REQUIRED_MODEL_FILES, REQUIRED_PROGRAM_FILES, RESOURCE_SHA256, RESOURCE_URL, load_update_state,
)
from launcher.runtime_profile import (PROFILE_CU128, PROFILES, PYPI_INDEX_URLS, RuntimeProfileSpec,
    collect_cuda_dll_dirs, get_profile_spec, resolve_runtime_profile, write_runtime_profile_marker)


def runtime_search_path(python: Path, current_path: str) -> str:
    parts = current_path.split(os.pathsep) if current_path else []
    if python.parent.name.startswith('python.staging_'):
        resource = python.parent.parent
        live = (resource / 'python', resource / 'python_packages')
        parts = [part for part in parts if not any(Path(part.strip('"')).is_relative_to(base) for base in live)]
    return os.pathsep.join(dict.fromkeys([*(str(path) for path in collect_cuda_dll_dirs(python)), *parts]))


def isolate_staging_environment(environment: dict[str, str]) -> None:
    for name in ('PYTHONPATH', 'PYTHONHOME', 'PIP_TARGET', 'PIP_PREFIX', 'PIP_USER'):
        environment.pop(name, None)
    environment['PIP_CONFIG_FILE'] = os.devnull
    environment['PYTHONNOUSERSITE'] = '1'


def portable_environment(root: Path, *, python_exe: Path | None = None) -> dict[str, str]:
    resource = root / 'resource'
    cache = resource / 'cache'
    temporary = resource / 'temp'
    tools_dir = resource / 'tools'
    temporary.mkdir(parents=True, exist_ok=True)
    current_path = os.environ.get('PATH', '')
    path_parts = [str(tools_dir)] + ([current_path] if current_path else [])
    return {
        'VOICE_EXTRACT_INSTALL_ROOT': str(root),
        'VOICE_EXTRACT_SOURCE_ROOT': str(resource),
        'VOICE_EXTRACT_DATA_ROOT': str(resource),
        'VOICE_EXTRACT_ASSET_ROOT': str(resource),
        'VOICE_EXTRACT_MODEL_ROOT': str(resource / 'model'),
        'VOICE_EXTRACT_CACHE_ROOT': str(cache),
        'VOICE_EXTRACT_WORK_ROOT': str(root / 'work'),
        'VOICE_EXTRACT_OUTPUT_ROOT': str(root / 'output'),
        'VOICE_EXTRACT_FFMPEG': str(tools_dir / 'ffmpeg.exe'),
        'VOICE_EXTRACT_FFPROBE': str(tools_dir / 'ffprobe.exe'),
        'PATH': runtime_search_path(python_exe or resource / 'python' / 'python.exe', os.pathsep.join(path_parts)),
        'HF_HOME': str(cache / 'huggingface'),
        'HF_HUB_CACHE': str(cache / 'huggingface' / 'hub'),
        'TORCH_HOME': str(cache / 'torch'),
        'MODELSCOPE_CACHE': str(cache / 'modelscope'),
        'XDG_CACHE_HOME': str(cache),
        'PIP_CACHE_DIR': str(cache / 'pip'),
        'PIP_DISABLE_PIP_VERSION_CHECK': '1',
        'PYTHONNOUSERSITE': '1',
        'PYTHONIOENCODING': 'utf-8',
        'TEMP': str(temporary),
        'TMP': str(temporary),
    }


def initialize_portable_process(root: Path) -> None:
    os.environ.update(portable_environment(root))
    tempfile.tempdir = os.environ['TEMP']
    temp_dir = Path(os.environ['TEMP'])
    if temp_dir.is_dir():
        for stale_wav in temp_dir.glob('voice_keep_*.wav'):
            try:
                stale_wav.unlink(missing_ok=True)
            except OSError:
                pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _download_partial(url: str, partial: Path, reporter, label: str) -> None:
    while True:
        offset = partial.stat().st_size if partial.is_file() else 0
        headers = {'User-Agent': 'VoiceExtractor/1.0', 'Accept-Encoding': 'identity'}
        if offset:
            headers['Range'] = f'bytes={offset}-'
        try:
            response = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90)
        except urllib.error.HTTPError as exc:
            exc.close()
            if exc.code != 416 or not offset:
                raise
            partial.unlink()
            continue
        break

    with response:
        resuming = response.getcode() == 206
        received = offset if resuming else 0
        length = response.headers.get('Content-Length')
        total = received + int(length) if length is not None else None
        content_range = response.headers.get('Content-Range')
        if resuming and content_range:
            match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+|\*)', content_range.strip(), re.I)
            if not match or int(match[1]) != offset:
                raise RuntimeError(f'{label} 下载源返回了错误的续传位置')
            end = int(match[2]) + 1
            if end <= offset or (total is not None and total != end):
                raise RuntimeError(f'{label} 下载源返回了错误的续传长度')
            total = end if match[3] == '*' else int(match[3])
            if total < end:
                raise RuntimeError(f'{label} 下载源返回了错误的文件大小')
        with partial.open('ab' if resuming else 'wb') as output:
            while block := response.read(1024 * 1024):
                output.write(block)
                received += len(block)
                reporter(received / total if total else 0, f'正在下载{label}：{received / 1024**2:.1f} MB')
        if not received or (total is not None and received != total):
            raise RuntimeError(f'{label} 下载不完整，请重试')


def download(url: str | Iterable[str], destination: Path, reporter, expected_hash: str = '',
             *, label: str = '运行文件') -> None:
    urls = [url] if isinstance(url, str) else list(dict.fromkeys(url))
    if not urls:
        raise ValueError('缺少下载地址')
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + '.part')
    for index, candidate in enumerate(urls):
        try:
            _download_partial(candidate, partial, reporter, label)
            if expected_hash and sha256(partial).lower() != expected_hash.lower():
                partial.unlink()
                raise RuntimeError(f'{label} SHA-256 校验失败')
        except (OSError, http.client.HTTPException, RuntimeError, ValueError) as exc:
            if index + 1 == len(urls):
                raise
            reporter(0, f'{label} 下载失败，切换到备用源：{exc}')
            continue
        partial.replace(destination)
        return


def extract_checked(archive: Path, destination: Path, *, limit: int = 2 * 1024**3) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as package:
        members = package.infolist()
        if sum(item.file_size for item in members) > limit:
            raise RuntimeError('运行文件解压大小超过限制')
        paths = []
        for item in members:
            name = PurePosixPath(item.filename.replace('\\', '/'))
            target = (root / str(name)).resolve()
            if (name.is_absolute() or '..' in name.parts or ':' in str(name)
                    or not target.is_relative_to(root)
                    or (item.external_attr >> 16) & 0o170000 == 0o120000):
                raise RuntimeError('运行文件压缩包包含非法路径')
            paths.append((item, target))
        written = 0
        for item, target in paths:
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with package.open(item) as source, target.open('wb') as output:
                while block := source.read(1024 * 1024):
                    written += len(block)
                    if written > limit:
                        raise RuntimeError('运行文件解压大小超过限制')
                    output.write(block)


def _accepted_resource_hashes(resource: Path) -> tuple[set[str], str, str]:
    """Return accepted resource archive SHA-256s plus active repair (url, sha256) respecting hot updates."""
    valid_hashes = {RESOURCE_SHA256.lower()} if RESOURCE_SHA256 else set()
    active_url = RESOURCE_URL
    active_sha = RESOURCE_SHA256
    state = load_update_state(resource.parent)
    upd_sha = str(state.get('resource_archive_sha256') or '').strip().lower()
    if len(upd_sha) == 64:
        valid_hashes.add(upd_sha)
        active_sha = upd_sha
        if state.get('resource_archive_url'):
            active_url = str(state['resource_archive_url'])
    return valid_hashes, active_url, active_sha


def program_ready(resource: Path) -> bool:
    try:
        marker = json.loads((resource / 'program_manifest.json').read_text(encoding='utf-8'))
        valid_hashes, _, _ = _accepted_resource_hashes(resource)
        marker_sha = str(marker.get('sha256') or '').lower()
        return (bool(marker_sha) and marker_sha in valid_hashes
                and all((resource / name).is_file() for name in REQUIRED_PROGRAM_FILES)
                and all((resource / file).is_file() for file in marker['files']
                        if Path(file).as_posix() not in REQUIRED_MODEL_FILES))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def portable_bundle_ready(resource: Path) -> bool:
    """Verify portable resource integrity; enforce manifest SHA-256 whenever present."""
    if (resource / 'program_manifest.json').is_file():
        return program_ready(resource)
    return all((resource / name).is_file() for name in REQUIRED_PROGRAM_FILES)


def copy_if_missing(source: Path, destination: Path) -> bool:
    """Copy a supplied file without replacing any existing installation file."""
    if destination.exists() or destination.is_symlink():
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open('rb') as incoming:
        try:
            outgoing = destination.open('xb')
        except FileExistsError:
            return False
        try:
            with outgoing:
                shutil.copyfileobj(incoming, outgoing)
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
    return True


def ensure_source_dependencies(root: Path, reporter) -> None:
    """Install missing tools/backends while keeping the current source and models."""
    if not RESOURCE_SHA256:
        raise RuntimeError('缺少运行文件校验清单，请下载完整发布版本')
    resource = (root / 'resource').resolve()
    resource.mkdir(parents=True, exist_ok=True)
    required = ('tools/ffmpeg.exe', 'tools/ffprobe.exe', 'dependencies/uvr5/vr.py',
                'dependencies/eres2net/ERes2NetV2.py')
    with tempfile.TemporaryDirectory(prefix='dependencies_', dir=resource) as directory:
        temporary = Path(directory)
        archive = temporary / 'program.zip'
        download(RESOURCE_URL, archive, reporter, RESOURCE_SHA256)
        unpacked = temporary / 'unpacked'
        extract_checked(archive, unpacked)
        if not all((unpacked / name).is_file() for name in required):
            raise RuntimeError('运行文件缺少 FFmpeg 或 UVR/ERes2Net 后端')
        for source in unpacked.rglob('*'):
            if not source.is_file():
                continue
            relative = source.relative_to(unpacked)
            if relative.parts[0] != 'dependencies' and relative.as_posix() not in required[:2]:
                continue
            destination = resource / relative
            if not destination.resolve().is_relative_to(resource):
                raise RuntimeError('依赖安装路径超出资源目录')
            copy_if_missing(source, destination)


def _publish_program_files(resource: Path, changes: list[tuple[Path | None, Path]]) -> None:
    # Keep recovery copies outside the auto-cleaned extraction directory.
    backup = Path(tempfile.mkdtemp(prefix='program_backup_', dir=resource))
    replaced = []
    created_dirs = set()
    failures = []
    try:
        for source, target in changes:
            if not _is_within_root(target, resource):
                raise RuntimeError(f'运行文件路径越界：{target}')
            saved = None
            if target.is_file():
                saved = backup / target.relative_to(resource)
                saved.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, saved)
            if source is None:
                target.unlink()
            else:
                parent = target.parent
                while parent != resource and not parent.exists():
                    created_dirs.add(parent)
                    parent = parent.parent
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(source, target)
            replaced.append((target, saved))
    except BaseException as error:
        for target, saved in reversed(replaced):
            try:
                if saved is None:
                    target.unlink(missing_ok=True)
                else:
                    os.replace(saved, target)
            except OSError as exc:
                failures.append(f'{target} ({exc})')
        for directory in sorted(created_dirs, key=lambda path: len(path.parts), reverse=True):
            try:
                directory.rmdir()
            except FileNotFoundError:
                continue
            except OSError as exc:
                failures.append(f'{directory} ({exc})')
        if failures:
            raise RuntimeError(f'运行文件回滚受阻，备份保留在 {backup}：' + '、'.join(failures)) from error
        raise
    finally:
        if not failures:
            shutil.rmtree(backup, ignore_errors=True)


def _program_file(rel: str) -> bool:
    key = app_updater._resource_key(rel)
    return app_updater._syncable_resource(rel) and all(key != app_updater._resource_key(p) for p in REQUIRED_MODEL_FILES)


def _publish_staged_program(resource: Path, staged: Path, files: list[str], archive_sha: str,
                            state: dict | None = None) -> None:
    marker = resource / 'program_manifest.json'
    old_files = app_updater._read_json_dict(marker).get('files')
    retained = {app_updater._resource_key(name) for name in files}
    changes = [(staged / name, resource / name) for name in files]
    for name in old_files if isinstance(old_files, list) else ():
        if not isinstance(name, str):
            continue
        relative = PurePosixPath(name.replace('\\', '/')).as_posix()
        key = app_updater._resource_key(relative)
        if key in retained or not app_updater._is_safe_rel_path(relative) or not _program_file(relative):
            continue
        stale = resource / relative
        if _is_within_root(stale, resource) and stale.is_file():
            changes.append((None, stale))
            retained.add(key)
    if state is not None:
        state_path = staged / 'update_state.json'
        app_updater._save_json(state_path, state)
        changes.append((state_path, resource / state_path.name))
    temporary = staged / marker.name
    app_updater._save_json(temporary, {'sha256': archive_sha, 'files': files})
    changes.append((temporary, marker))
    _publish_program_files(resource, changes)
    for sub in ('extractor', 'launcher'):
        for cache in (resource / sub).rglob('__pycache__'):
            shutil.rmtree(cache, ignore_errors=True)


def _shell_compatible_with_manifest(root: Path | None, manifest: dict) -> bool:
    exe = manifest.get('exe')
    if not isinstance(exe, dict):
        return True
    exe_build = app_updater._safe_int(exe.get('build'), app_updater._safe_int(manifest.get('build'), 0))
    # An EXE already replaced on disk says nothing about the process still running.
    shell = app_updater.known_builtin_shell_build()
    return shell is not None and exe_build <= shell


def _can_bootstrap_from_packs(manifest: dict, root: Path | None = None) -> bool:
    try:
        app_updater.validate_manifest(manifest)
    except (TypeError, ValueError, OverflowError):
        return False
    if (not _shell_compatible_with_manifest(root, manifest) or int(manifest['build']) < app_updater.APP_BUILD
            or not app_updater._valid_archive_source(manifest.get('patch_archive'))):
        return False
    archive = manifest.get('resource_archive') or {}
    if (not isinstance(archive, dict)
            or (archive.get('sha256') and not re.fullmatch(r'[0-9a-fA-F]{64}', str(archive['sha256'])))
            or (archive.get('url') and not app_updater._valid_http_url(archive['url']))):
        return False
    packs = manifest.get('packs')
    if not packs:
        return False
    files = {}
    for rel, meta in manifest['files'].items():
        if not _program_file(rel):
            continue
        key = app_updater._resource_key(rel)
        if not (meta.get('pack') in packs or meta.get('in_patch') is True
                or app_updater._valid_http_url(meta.get('url'))):
            return False
        files[key] = meta
    if not all(app_updater._resource_key(rel) in files for rel in REQUIRED_PROGRAM_FILES):
        return False
    return 'tools' in packs or all(files.get(key, {}).get('pack') in packs
                                   for key in ('tools/ffmpeg.exe', 'tools/ffprobe.exe'))


class _BootstrapSourceError(RuntimeError):
    """A remote source failed before publication. The pinned baseline can still be installed."""


class _BootstrapChecksumError(_BootstrapSourceError):
    """The current release must not be retried during this installation."""


def _stage_bootstrap_files(manifest: dict, directory: Path, staged: Path, reporter) -> dict[str, str]:
    deltas = [
        app_updater.FileDelta(path=rel, sha256=str(meta['sha256']).lower(), size=app_updater._safe_int(meta.get('size')),
                              url=meta.get('url') or '', in_patch=meta.get('in_patch') is True,
                              pack=meta.get('pack') or '')
        for rel, meta in sorted(manifest['files'].items()) if _program_file(rel)
    ]
    packs = manifest['packs']
    groups = app_updater._pack_groups(deltas, packs)
    patch = manifest['patch_archive']
    patched = [delta for delta in deltas if not delta.pack and delta.in_patch]
    direct = [delta for delta in deltas if not delta.pack and not delta.in_patch]
    total = sum(packs[key]['size'] for key in groups) + sum(delta.size for delta in direct)
    if patched:
        total += app_updater._safe_int(patch.get('size'))
    received = 0

    def on_chunk(size: int) -> None:
        nonlocal received
        received += size
        reporter(min(0.95, received / max(1, total)), f'正在下载{label}，已接收 {app_updater.format_bytes(received)}')

    try:
        for pack_id in sorted(groups):
            label = f'资源分包 {pack_id}'
            archive = app_updater._download_pack(pack_id, packs[pack_id], directory, on_chunk)
            app_updater._stage_archive_members(archive, groups[pack_id], staged, allow_missing=False)
        if patched:
            label = '程序补丁包'
            archive = directory / 'patch.zip'
            app_updater._download_verified(patch['url'], archive, patch['sha256'], on_chunk=on_chunk,
                                           timeout=90.0, retries=3)
            app_updater._stage_archive_members(archive, patched, staged, allow_missing=False)
        for delta in direct:
            label = delta.path
            app_updater._download_verified(delta.url, staged / delta.path, delta.sha256, on_chunk=on_chunk)
        for delta in deltas:
            app_updater._verify_staged_file(staged / delta.path, delta.sha256, delta.path)
        if not all((staged / rel).is_file() for rel in REQUIRED_PROGRAM_FILES):
            raise RuntimeError('分包缺少必要运行文件')
    except (OSError, http.client.HTTPException) as exc:
        raise _BootstrapSourceError(str(exc)) from exc
    except (RuntimeError, ValueError, zipfile.BadZipFile, EOFError) as exc:
        # A verified archive missing its declared members will fail again after baseline installation.
        raise _BootstrapChecksumError(str(exc)) from exc
    return {delta.path: delta.sha256 for delta in deltas}


def _program_exe_identity(root: Path, previous: dict, manifest: dict, build: int, *,
                          baseline_build: int | None = None) -> dict:
    """Program-only installs must keep a newer, verified EXE already on disk."""
    preserved = app_updater._preserved_exe_identity(root, previous)
    matched = app_updater._matching_exe_identity(root, manifest.get('exe'), build)
    if preserved and (not matched or preserved['exe_build'] >= matched['exe_build']):
        return preserved
    if matched:
        return matched
    known = app_updater.known_builtin_shell_build()
    if known is not None:
        return {'exe_build': known} if getattr(sys, 'frozen', False) else {}
    previous_build = app_updater._safe_int(previous.get('exe_build'), 0)
    shell = baseline_build or previous_build
    return {'exe_build': shell} if shell > 0 else {}


def _install_program_from_packs(root: Path, manifest: dict, reporter) -> Path:
    resource = root / 'resource'
    resource.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='program_packs_', dir=resource) as directory:
        staged = Path(directory) / 'files'
        staged.mkdir()
        hashes = _stage_bootstrap_files(manifest, Path(directory), staged, reporter)

        archive = manifest.get('resource_archive') or {}
        archive_sha = str(archive.get('sha256') or RESOURCE_SHA256 or '').lower()
        if not archive_sha:
            archive_sha = hashlib.sha256(json.dumps(sorted(hashes.items())).encode('utf-8')).hexdigest()
        stat_cache = {}
        for rel, digest in hashes.items():
            stat = (staged / rel).stat()
            stat_cache[f'resource/{rel}'] = [stat.st_size, stat.st_mtime_ns, digest]
        now = time.strftime('%Y-%m-%d %H:%M:%S')
        files = sorted(hashes)
        state = {
            'schema': 1, 'version': manifest['version'], 'build': int(manifest['build']),
            'commit': str(manifest.get('commit') or ''), 'updated_at': now, 'last_checked_at': now,
            'tracked_files': files, 'stat_cache': stat_cache, 'models_managed_separately': True,
            'launcher_hashes': {rel: digest for rel, digest in hashes.items()
                                if app_updater._is_launcher_hash_target(rel)},
            'resource_archive_sha256': archive_sha, 'resource_archive_url': archive.get('url') or RESOURCE_URL,
        }
        previous = app_updater._read_json_dict(app_updater.update_state_path(root))
        state.update(_program_exe_identity(root, previous, manifest, state['build']))
        if 'runtime_profile' in previous:
            state['runtime_profile'] = previous['runtime_profile']
        reporter(0.98, '运行文件校验通过，正在安装')
        _publish_staged_program(resource, staged, files, archive_sha, state)
    return resource


def _sync_hotfix_after_baseline(root: Path, reporter, *, manifest: dict) -> None:
    if not _shell_compatible_with_manifest(root, manifest):
        return
    try:
        # Planning persists a check record, which a fresh baseline does not need.
        if int(manifest['build']) <= app_updater.local_version_info(root)['build']:
            return
        plan = app_updater.compute_update_plan(root, manifest, include_exe=False)
        if not (plan.is_newer_version and plan.has_code_update):
            return
        if any(f.in_full_archive and not (f.pack and f.pack in plan.packs) for f in plan.changed_files):
            logging.getLogger(__name__).warning('跳过需要重新下载完整资源包的安装后更新')
            return
        # A cold pack network failure must not trigger a second baseline download.
        plan.full_archive = None
        app_updater.apply_update_plan(root, plan, reporter=reporter)
    except app_updater.UpdateRollbackError:
        raise
    except Exception as exc:
        logging.getLogger(__name__).warning('基线已安装，暂时无法同步增量更新：%s', exc)


def _extract_baseline_identity(staged: Path) -> tuple[str, int]:
    """Read top-level literals from the verified archive without importing its launcher."""
    source = staged / 'launcher/app_updater.py'
    if not source.exists():
        return app_updater.APP_VERSION, app_updater.known_builtin_shell_build() or app_updater.APP_BUILD
    tree = ast.parse(source.read_text(encoding='utf-8-sig'), filename=str(source))
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Name) and target.id in ('APP_VERSION', 'APP_BUILD'):
                if not isinstance(node.value, ast.Constant):
                    raise RuntimeError(f'基线安装包中的 {target.id} 必须是字面量')
                values[target.id] = node.value.value
    version, build = values.get('APP_VERSION'), values.get('APP_BUILD')
    if not isinstance(version, str) or not version.strip() or type(build) is not int or build <= 0:
        raise RuntimeError('基线安装包的程序版本或构建号无效')
    return version, build


def ensure_program_files(root: Path, reporter, *, sync_on_repair: bool = False) -> Path:
    if not getattr(sys, 'frozen', False):
        return Path(__file__).resolve().parents[1]
    resource = root / 'resource'
    if program_ready(resource):
        return resource
    # First installs use the release channel. Standalone repairs keep their pinned source
    # unless the installation workflow explicitly requests the latest program files.
    sync_remote = sync_on_repair or not (resource / 'program_manifest.json').is_file()
    fetched_manifest = None
    skip_post_sync = False
    if sync_remote:
        try:
            fetched_manifest = app_updater.fetch_remote_manifest(timeout=8.0)
        except Exception as exc:
            skip_post_sync = True
            logging.getLogger(__name__).warning('无法获取分包清单，改用基线资源包：%s', exc)
        else:
            if _can_bootstrap_from_packs(fetched_manifest, root):
                try:
                    return _install_program_from_packs(root, fetched_manifest, reporter)
                except _BootstrapChecksumError as exc:
                    skip_post_sync = True
                    reporter(0.0, '远端分包校验失败，已切换至内置校验基线安装包……')
                    logging.getLogger(__name__).warning('远端分包校验失败，改用基线资源包并跳过同步：%s', exc)
                except _BootstrapSourceError as exc:
                    logging.getLogger(__name__).warning('分包下载失败，改用基线资源包：%s', exc)
    _, target_url, target_sha = _accepted_resource_hashes(resource)
    if not target_sha:
        raise RuntimeError('EXE 缺少运行文件校验清单，请下载完整发布版本')
    resource.mkdir(parents=True, exist_ok=True)
    archive = resource / 'program.zip'
    download(target_url, archive, reporter, target_sha)
    try:
        with tempfile.TemporaryDirectory(prefix='program_', dir=resource) as directory:
            staged = Path(directory)
            extract_checked(archive, staged)
            if not all((staged / name).is_file() for name in REQUIRED_PROGRAM_FILES):
                raise RuntimeError('运行文件不完整，请重新下载发布版本')
            files = sorted(path.relative_to(staged).as_posix() for path in staged.rglob('*')
                           if path.is_file() and path not in (staged / 'program_manifest.json', staged / 'update_state.json'))
            previous = app_updater._read_json_dict(app_updater.update_state_path(root))
            baseline_state = None
            # A fallback APP_BUILD from hot code cannot establish the legacy EXE's build.
            pinned_source = (target_sha.lower() == RESOURCE_SHA256.lower()
                             and (staged / 'launcher/app_updater.py').is_file())
            if previous or (pinned_source and app_updater.known_builtin_shell_build() is None):
                # A repaired baseline no longer contains the old hotfix. Keeping its
                # build would make the subsequent check skip that very same hotfix.
                version, build = _extract_baseline_identity(staged)
                baseline_state = {
                    'schema': 1, 'version': version, 'build': build,
                    'resource_archive_sha256': target_sha, 'resource_archive_url': target_url,
                    'tracked_files': files, 'updated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
                }
                if 'runtime_profile' in previous:
                    baseline_state['runtime_profile'] = previous['runtime_profile']
                baseline_state.update(_program_exe_identity(
                    root, previous, fetched_manifest or {}, build, baseline_build=build if pinned_source else None))
            _publish_staged_program(resource, staged, files, target_sha, baseline_state)
    finally:
        archive.unlink(missing_ok=True)
    if fetched_manifest is not None and not skip_post_sync:
        _sync_hotfix_after_baseline(root, reporter, manifest=fetched_manifest)
    return resource


def _is_within_root(path: Path, root: Path) -> bool:
    try:
        return path.expanduser().resolve().is_relative_to(root.expanduser().resolve())
    except (OSError, ValueError):
        return False


def resolve_frozen_python(root: Path | None = None) -> tuple[Path, Path, dict[str, str], str]:
    """Resolve the active Python interpreter, resource dir, env, and sys.path preamble strictly inside EXE folder."""
    install_root = Path(root).resolve() if root is not None else Path(sys.executable).resolve().parent
    resource = install_root / 'resource'
    python_candidates: list[Path] = []
    settings: dict = {}
    for cfg in (resource / 'voice_extractor_installation.json', install_root / 'voice_extractor_installation.json'):
        if cfg.is_file():
            try:
                loaded = json.loads(cfg.read_text(encoding='utf-8'))
                if isinstance(loaded, dict):
                    settings = loaded
                    break
            except (OSError, ValueError):
                pass
    if settings.get('python'):
        configured_py = Path(str(settings['python'])).expanduser()
        if _is_within_root(configured_py, install_root):
            python_candidates.append(configured_py)
    python_candidates.extend((
        resource / 'python' / 'python.exe',
        install_root / 'python' / 'python.exe',
        install_root / 'runtime' / 'python.exe',
        resource / 'runtime' / 'python.exe',
    ))
    python_exe = next(
        (p.resolve() for p in python_candidates if p.is_file() and _is_within_root(p, install_root)),
        resource / 'python' / 'python.exe',
    )

    environment = {**os.environ, **portable_environment(install_root, python_exe=python_exe)}
    sys_paths = [
        str(resource),
        str(resource / 'launcher'),
        str(resource / 'vendor'),
        str(resource / 'python_packages'),
        str(resource / 'dependencies'),
    ]
    environment['PYTHONPATH'] = os.pathsep.join(sys_paths)
    environment['VOICE_EXTRACT_WAVLM_MODEL'] = str(resource / 'model/speaker/wavlm-base-plus-sv')
    environment['VOICE_EXTRACT_CLASSIFIER_V2_MODEL'] = str(resource / 'models/anime_t3/classifier_v2.pt')
    sv_cfg = Path(str(settings['sv_code'])).expanduser() if settings.get('sv_code') else None
    if sv_cfg and sv_cfg.is_dir() and _is_within_root(sv_cfg, install_root):
        environment['VOICE_EXTRACT_SV_CODE'] = str(sv_cfg)
    else:
        environment['VOICE_EXTRACT_SV_CODE'] = str(resource / 'dependencies/eres2net')
    uvr_cfg = Path(str(settings['uvr_code'])).expanduser() if settings.get('uvr_code') else None
    if uvr_cfg and uvr_cfg.is_dir() and _is_within_root(uvr_cfg, install_root):
        environment['VOICE_EXTRACT_UVR_ROOT'] = str(uvr_cfg)
    else:
        environment['VOICE_EXTRACT_UVR_ROOT'] = str(resource / 'dependencies/uvr5')
    ffmpeg_cfg = Path(str(settings['ffmpeg'])).expanduser() if settings.get('ffmpeg') else None
    if ffmpeg_cfg and ffmpeg_cfg.is_file() and _is_within_root(ffmpeg_cfg, install_root):
        environment['VOICE_EXTRACT_FFMPEG'] = str(ffmpeg_cfg)
    else:
        environment['VOICE_EXTRACT_FFMPEG'] = str(resource / 'tools/ffmpeg.exe')
    ffprobe_cfg = Path(str(settings['ffprobe'])).expanduser() if settings.get('ffprobe') else None
    if ffprobe_cfg and ffprobe_cfg.is_file() and _is_within_root(ffprobe_cfg, install_root):
        environment['VOICE_EXTRACT_FFPROBE'] = str(ffprobe_cfg)
    else:
        environment['VOICE_EXTRACT_FFPROBE'] = str(resource / 'tools/ffprobe.exe')
    dll_dirs = [str(path) for path in collect_cuda_dll_dirs(python_exe)]
    preamble = (
        f"import os, sys; sys.path[:0] = {sys_paths!r}\n"
        "_voice_dll_handles = []\n"
        "if os.name == 'nt':\n"
        f"    for _dll_dir in {dll_dirs!r}:\n"
        "        try:\n"
        "            _voice_dll_handles.append(os.add_dll_directory(_dll_dir))\n"
        "        except (OSError, AttributeError):\n"
        "            pass\n"
    )
    return python_exe, resource, environment, preamble


def configure_embedded_paths(destination: Path, spec: RuntimeProfileSpec, packages: str = 'python_packages') -> None:
    (destination / spec.pth_filename).write_text(
        f'python{spec.python_short_ver}.zip\n.\nLib/site-packages\n../{packages}\n..\n../vendor\nimport site\n',
        encoding='utf-8',
    )


def install_with_mirrors(sources: tuple[tuple[str, str], ...], install: Callable[[str], None],
                         reporter, progress: float, package: str) -> None:
    if not sources:
        raise ValueError(f'缺少 {package} 安装源')
    for index, (name, url) in enumerate(sources):
        if index:
            reporter(progress, f'{sources[index - 1][0]}安装 {package} 失败，正在切换到{name}')
        else:
            reporter(progress, f'正在使用{name}安装 {package}')
        try:
            install(url)
            return
        except RuntimeError:
            if index + 1 == len(sources):
                raise


def install_embedded_python(root: Path, reporter, *, profile: str | None = None,
                            target_dir: Path | None = None) -> Path:
    """Use the embeddable distribution; no registry or PATH installation."""
    import subprocess

    resource = root / 'resource'
    resolved = resolve_runtime_profile(profile)
    spec = get_profile_spec(resolved)
    destination = target_dir or resource / 'python'
    python = destination / 'python.exe'
    if any((destination / f'python{other.python_short_ver}.dll').is_file()
           for other in PROFILES.values() if other.profile_id != resolved):
        raise RuntimeError('目标目录包含另一版本的 Python，请使用运行库切换功能，避免混装。')
    archive = resource / spec.embed_filename
    marker = destination / '.python-ready'
    if not python.is_file() or not marker.is_file():
        download(spec.embed_urls, archive, reporter, spec.embed_sha256, label=f'Python {spec.python_version}')
        try:
            extract_checked(archive, destination)
            marker.touch()
        finally:
            archive.unlink(missing_ok=True)
    staged = destination != resource / 'python'
    if not staged:
        (resource / 'python_packages').mkdir(parents=True, exist_ok=True)
    configure_embedded_paths(destination, spec, f'python_packages.staging_{resolved}' if staged else 'python_packages')
    environment = {**os.environ, **portable_environment(root, python_exe=python)}
    if staged:
        isolate_staging_environment(environment)

    def run(arguments):
        process = subprocess.Popen([str(python), *arguments], cwd=resource, env=environment,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8',
            errors='replace', creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        for line in process.stdout:
            if line.strip():
                reporter(0.8, line.strip()[-500:])
        if process.wait():
            raise RuntimeError('便携 Python 依赖安装失败；重新点击安装可重试')

    def probe_pip() -> subprocess.CompletedProcess:
        return subprocess.run([str(python), '-m', 'pip', '--version'], cwd=resource, env=environment,
            capture_output=True, text=True, encoding='utf-8', errors='replace',
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), timeout=30)

    def pip_major_version(probe: subprocess.CompletedProcess) -> int:
        version = re.search(r'^pip\s+(\d+)\.', probe.stdout, re.MULTILINE)
        if probe.returncode or not version:
            detail = (probe.stderr or probe.stdout).strip()[-500:]
            raise RuntimeError(f'无法确定便携 Python 的 pip 版本：{detail}')
        return int(version.group(1))

    probe = probe_pip()
    if probe.returncode:
        pip_script = destination / 'get-pip.py'
        download(spec.get_pip_urls, pip_script, reporter, label='get-pip.py')
        try:
            pip_args = [str(pip_script), '--no-warn-script-location', '--timeout', '120']
            install_with_mirrors(PYPI_INDEX_URLS, lambda url: run([*pip_args, '-i', url]),
                                 reporter, 0.8, 'pip')
        finally:
            pip_script.unlink(missing_ok=True)
        if resolved == PROFILE_CU128:
            probe = probe_pip()

    if resolved == PROFILE_CU128 and pip_major_version(probe) < 23:
        def upgrade_pip(url: str) -> None:
            run(['-m', 'pip', 'install', '--no-input', '--no-warn-script-location',
                 '--upgrade', 'pip', 'setuptools', 'wheel', '-i', url])
            if pip_major_version(probe_pip()) < 23:
                raise RuntimeError('当前镜像未能将 pip 升级至 23 或更高版本')

        install_with_mirrors(PYPI_INDEX_URLS, upgrade_pip, reporter, 0.8, 'pip、setuptools 和 wheel')

    reporter(0.8, f'正在安装{spec.short_label} PyTorch 和 torchaudio（预计下载 {spec.estimated_download_mb} MB）')
    torch_args = ['-m', 'pip', 'install', '--no-input', '--no-warn-script-location',
                  '--timeout', '180', '--retries', '5', spec.torch_spec, spec.torchaudio_spec]
    links = [argument for url in spec.torch_find_links for argument in ('--find-links', url)]
    torch_sources = tuple((urlsplit(url).hostname or url, url) for url in spec.torch_index_urls)

    def install_torch(url: str) -> None:
        arguments = [*torch_args, '--index-url', url]
        if urlsplit(url).hostname == 'download.pytorch.org':
            arguments.extend(('--extra-index-url', PYPI_INDEX_URLS[-1][1]))
        else:
            arguments.extend(links)
            for _, extra_url in PYPI_INDEX_URLS[:-1]:
                arguments.extend(('--extra-index-url', extra_url))
        run(arguments)

    install_with_mirrors(torch_sources, install_torch, reporter, 0.8, 'PyTorch 和 torchaudio')
    if staged:
        configure_embedded_paths(destination, spec)
    write_runtime_profile_marker(destination, resolved)
    return python
