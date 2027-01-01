"""Shared annotations, scoped by output root for custom batch directories."""
from contextlib import ExitStack, contextmanager
import errno
from glob import escape
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import uuid

if os.name == 'nt':
    import ctypes
    from ctypes import wintypes
    import msvcrt

    _kernel32 = ctypes.windll.kernel32
    _kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    _kernel32.GetProcessTimes.argtypes = (wintypes.HANDLE,) + (ctypes.POINTER(wintypes.FILETIME),) * 4
    _kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
else:
    import fcntl

from launcher.training_material import clean_reviews

# Always acquire the batch file lock before this process-local write lock.
write_lock = threading.RLock()
_held_locks = threading.local()
_LIVE_STT_OWNERS = set()
_LIVE_BUSY_OWNERS = set()
_STT_LEASE_TIMEOUT = 300


class RevisionConflictError(Exception):
    def __init__(self, current_revision: int):
        super().__init__(f'标注版本已更新至 {current_revision}')
        self.current_revision = current_revision


def _namespace(root: str) -> str:
    return hashlib.sha256(os.path.normcase(root).encode('utf-8')).hexdigest()[:16]


def review_path(batch_dir: Path) -> Path:
    batch = Path(batch_dir).resolve()
    root = batch.parent.parent / 'annotations'
    suffix = ''
    if os.path.normcase(batch.parent.name) != 'output':
        suffix = '.' + _namespace(batch.parent.name)
    path = root / (batch.name + suffix + '.json')
    # The batch is already resolved. Resolving the annotations directory as well
    # would allow a junction to redirect locks and edit recovery to another root.
    if path.resolve().parent != root:
        raise ValueError('标注保存路径无效')
    return path


@contextmanager
def batch_file_lock(batch_dir: Path):
    """Serialize writers across desktop processes, allowing nested calls on the same thread."""
    path = review_path(batch_dir).with_suffix('.lock')
    key = (os.getpid(), path)
    held = _held_locks.__dict__.setdefault('paths', set())
    if key in held:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError('批次锁文件不能是符号链接')
    # Never unlink this file. A waiter may already have opened the same inode.
    with path.open('a+b', buffering=0) as stream:
        fd = stream.fileno()
        while True:
            try:
                if os.name == 'nt':
                    # Another opener can initialize and lock byte zero between stat and write.
                    if not os.fstat(fd).st_size:
                        stream.write(b'\0')
                    stream.seek(0)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                break
            except OSError as exc:
                if exc.errno not in (errno.EINTR, errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                time.sleep(0.025)
        held.add(key)
        try:
            yield
        finally:
            held.remove(key)
            if os.name == 'nt':
                stream.seek(0)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_UN)


def _replace_json(path, payload, *, durable):
    descriptor, name = tempfile.mkstemp(dir=path.parent, suffix='.review.tmp')
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8') as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2 if durable else None)
            if durable:
                stream.flush()
                os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def edit_wal_path(batch_dir: Path) -> Path:
    return review_path(batch_dir).with_suffix('.edit_wal.json')


def _sync_directory(directory: Path) -> None:
    # POSIX needs a separate sync for the directory entry after replace/unlink.
    if os.name != 'nt':
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def write_edit_wal(batch_dir: Path, payload: dict) -> None:
    """Never overwrite a previous edit that still needs recovery."""
    with batch_file_lock(batch_dir):
        path = edit_wal_path(batch_dir)
        if os.path.lexists(path):
            raise ValueError(f'无法创建编辑恢复记录，请检查标注目录及未恢复的编辑：{path}')
        _replace_json(path, payload, durable=True)
        try:
            _sync_directory(path.parent)
        except OSError:
            # No batch file has been touched until publication returns.
            path.unlink(missing_ok=True)
            raise


def remove_edit_wal(batch_dir: Path) -> None:
    with batch_file_lock(batch_dir):
        path = edit_wal_path(batch_dir)
        if path.is_symlink():
            raise ValueError(f'编辑恢复记录路径不能包含链接：{path}')
        path.unlink(missing_ok=True)
        _sync_directory(path.parent)


def stt_lease_path(batch_dir: Path) -> Path:
    return review_path(batch_dir).with_suffix('.stt.json')


def _is_lease_owner_alive(pid, owner_id, updated_at, now, *, busy=False):
    if type(pid) is not int or not 0 < pid <= 0x7fffffff or not isinstance(owner_id, str):
        return False
    if pid == os.getpid():
        return owner_id in (_LIVE_BUSY_OWNERS if busy else _LIVE_STT_OWNERS)
    if not isinstance(updated_at, (int, float)) or not (busy or abs(now - updated_at) <= _STT_LEASE_TIMEOUT):
        return False
    if os.name == 'nt':
        handle = _kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            if busy:
                # A long export has no STT heartbeat. Reject a PID reused after the claim.
                times = [wintypes.FILETIME() for _ in range(4)]
                if not _kernel32.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
                    raise ctypes.WinError()
                created = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
                if created / 10_000_000 - 11_644_473_600 > updated_at:
                    return False
            code = wintypes.DWORD()
            return bool(_kernel32.GetExitCodeProcess(handle, ctypes.byref(code)) and code.value == 259)
        finally:
            _kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError as exc:
        if exc.errno == errno.ESRCH:
            return False
        if exc.errno != errno.EPERM:
            raise
    return True


def busy_lease_path(batch_dir: Path) -> Path:
    return review_path(batch_dir).with_suffix('.busy.json')


@contextmanager
def _busy_leases(batch_dir):
    with batch_file_lock(batch_dir):
        path = busy_lease_path(batch_dir)
        if path.is_symlink():
            raise ValueError('导出任务文件不能是符号链接')
        try:
            saved = json.loads(path.read_text(encoding='utf-8'))
        except FileNotFoundError:
            saved = None
        else:
            if not isinstance(saved, list) or not all(isinstance(item, dict) for item in saved):
                raise ValueError(f'导出任务文件格式无效：{path.name}')
        now = time.time()
        leases = [item for item in saved or ()
                  if _is_lease_owner_alive(item.get('pid'), item.get('owner_id'), item.get('updated_at'), now,
                                           busy=True)]
        yield leases
        if leases and leases != saved:
            _replace_json(path, leases, durable=False)
        elif not leases and saved is not None:
            path.unlink(missing_ok=True)


def batch_busy(batch_dir: Path) -> bool:
    with _busy_leases(batch_dir) as leases:
        return bool(leases)


def _release_busy(batch_dir, owner_id):
    with _busy_leases(batch_dir) as leases:
        leases[:] = [item for item in leases if item['owner_id'] != owner_id]


@contextmanager
def corpus_snapshot(batch_dirs, snapshot):
    """Lock all sources in one order, then keep only read leases while processing audio."""
    batches = sorted({Path(path).resolve() for path in batch_dirs}, key=lambda path: os.path.normcase(str(path)))
    with ExitStack() as release:
        with ExitStack() as locks:
            for batch in batches:
                locks.enter_context(batch_file_lock(batch))
            payload = snapshot()
            owner = uuid.uuid4().hex
            _LIVE_BUSY_OWNERS.add(owner)
            release.callback(_LIVE_BUSY_OWNERS.discard, owner)
            for batch in batches:
                with _busy_leases(batch) as leases:
                    leases.append(dict(owner_id=owner, pid=os.getpid(), updated_at=time.time()))
                release.callback(_release_busy, batch, owner)
        yield payload


@contextmanager
def stt_leases(batch_dir: Path):
    """Read, reap and atomically publish the live tasks of all desktop processes."""
    with batch_file_lock(batch_dir):
        path = stt_lease_path(batch_dir)
        if path.is_symlink():
            raise ValueError('转写任务文件不能是符号链接')
        try:
            saved = json.loads(path.read_text(encoding='utf-8'))
        except FileNotFoundError:
            saved = {}
        if not isinstance(saved, dict) or saved.keys() - {'raw', 'effective'}:
            raise ValueError(f'转写任务文件格式无效：{path.name}')
        now, owners, leases = time.time(), {}, []
        for kind in ('raw', 'effective'):
            entries = saved.get(kind, [])
            if not isinstance(entries, list) or not all(isinstance(item, dict) for item in entries):
                raise ValueError(f'转写任务列表格式无效：{path.name} ({kind})')
            for entry in entries:
                key = (entry.get('pid'), entry.get('owner_id'), entry.get('updated_at'))
                if key not in owners:
                    owners[key] = _is_lease_owner_alive(*key, now)
                if owners[key]:
                    if (type(entry.get('ordinal')) is not int or entry['ordinal'] < 1
                            or not isinstance(entry.get('audio_rel'), str)
                            or (kind == 'effective' and not isinstance(entry.get('edit_sig'), str))):
                        raise ValueError(f'转写任务信息无效：{path.name} ({kind})')
                    leases.append(dict(entry, kind=kind))
        yield leases
        if not leases:
            if saved:
                path.unlink(missing_ok=True)
        else:
            payload = {kind: [entry for entry in leases if entry['kind'] == kind]
                       for kind in ('raw', 'effective')}
            if payload != saved:
                _replace_json(path, payload, durable=False)


def _same_batch(owner: Path, batch: Path, annotation: Path) -> bool:
    owner = owner.resolve()
    if owner == batch:
        return True
    # A portable copy can coexist with the original. Only the local annotations
    # directory and the same output-root/batch pair can establish that identity.
    root = batch.parent.parent
    return (owner.parent.parent != root
            and Path(owner.parent.name, owner.name) == Path(batch.parent.name, batch.name)
            and annotation.resolve().parent == root / 'annotations')


def existing_review_path(batch_dir: Path) -> Path:
    batch = Path(batch_dir).resolve()
    current = review_path(batch)
    if current.exists():
        return current
    legacy = current.with_name(batch.name + '.json')
    if legacy != current:
        # Earlier custom roots used the absolute path hash. Match the recorded
        # root name as well, so a moved sibling's annotation cannot be claimed.
        for path in current.parent.glob(escape(batch.name) + '.' + '?' * 16 + '.json'):
            data = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(data, dict) or not data.get('batch_dir'):
                continue
            owner = Path(data['batch_dir'])
            if (path.stem == batch.name + '.' + _namespace(str(owner.parent))
                    and _same_batch(owner, batch, path)):
                return path
    if legacy != current and legacy.is_file():
        data = json.loads(legacy.read_text(encoding='utf-8'))
        owner = data.get('batch_dir') if isinstance(data, dict) else None
        # A pre-namespace file without an owner is usable only for a unique batch.
        if owner:
            belongs = _same_batch(Path(owner), batch, legacy)
        else:
            belongs = not any(folder != batch.parent and (folder / batch.name).is_dir()
                              for folder in batch.parent.parent.iterdir())
        if belongs:
            return legacy
    return batch / 'review_v2.json'


def read_review(batch_dir: Path, *, preserve_fields: bool = False) -> dict:
    path = existing_review_path(batch_dir)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or not isinstance(data.get('cluster_override', {}), dict):
        raise ValueError('标注格式无效')
    batch = Path(batch_dir).resolve()
    if path.parent != batch and data.get('batch_dir') and not _same_batch(Path(data['batch_dir']), batch, path):
        raise ValueError('标注文件属于其他批次，请核对输出目录')
    if not isinstance(data.setdefault('reviews', {}), dict):
        raise ValueError('标注格式无效')
    if type(data.setdefault('revision', 0)) is not int or data['revision'] < 0:
        raise ValueError('标注版本号无效')
    if type(data.get('seed_revision', 0)) is not int or data.get('seed_revision', 0) < 0:
        raise ValueError('选种版本号无效')
    if not preserve_fields:
        data['reviews'] = clean_reviews(data['reviews'])
    return data


def _review_payload(batch_dir, data, current, preserve_fields):
    payload = {**data, 'revision': current.get('revision', 0) + 1}
    if 'seed_revision' in current:
        payload['seed_revision'] = current['seed_revision']
    if 'seed_overrides' not in data:
        for name in ('seed_overrides', 'seed_audio_rel'):
            if name in current:
                payload[name] = current[name]
    if not preserve_fields:
        payload['reviews'] = clean_reviews(data.get('reviews', {}))
    if payload.get('reviews') and not any((Path(batch_dir) / name).is_file()
                                          for name in ('batch_manifest.json', 'manifest.json')):
        # A loose WAV directory has no persistent ordinal order. Bind every named review.
        payload['reviews'] = {
            key: {**item, 'audio_rel': item['filename']}
            if isinstance(item, dict) and item.get('filename') and 'audio_rel' not in item else item
            for key, item in payload['reviews'].items()
        }
    return payload


def write_review(batch_dir: Path, data: dict, *, preserve_fields: bool = False,
                 expected_revision=None, bump_review_revision=True) -> Path:
    """Compare and publish under one lock. Expose the new revision only after replacement."""
    with batch_file_lock(batch_dir), write_lock:
        path = review_path(batch_dir)
        current = read_review(batch_dir, preserve_fields=True)
        revision = current.get('revision', 0)
        if expected_revision is not None and revision != expected_revision:
            raise RevisionConflictError(revision)
        if bump_review_revision:
            payload = _review_payload(batch_dir, data, current, preserve_fields)
        else:
            overrides = data.get('seed_overrides') or {}
            bindings = data.get('seed_audio_rel', current.get('seed_audio_rel')) or {}
            payload = {**current, 'reviews': current.get('reviews', {}), 'revision': revision,
                       'seed_overrides': overrides, 'seed_revision': current.get('seed_revision', 0) + 1,
                       'seed_audio_rel': {k: bindings[k] for k in overrides if k in bindings}}
        payload['batch_dir'] = str(Path(batch_dir).resolve())
        _replace_json(path, payload, durable=True)
        data.update(revision=payload['revision'], batch_dir=payload['batch_dir'])
        if 'seed_revision' in payload:
            data['seed_revision'] = payload['seed_revision']
    return path
