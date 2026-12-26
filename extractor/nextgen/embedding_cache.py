"""Content-addressed, atomic dual-channel embedding cache."""
from __future__ import annotations

import hashlib
import json
import io
import logging
import os
import sqlite3
import threading
import zlib
from collections import OrderedDict
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from .feature_store import FeatureStore


_DIGEST_CACHE: OrderedDict[tuple[str, int, int], str] = OrderedDict()
_DIGEST_CACHE_MAX = 512
_DIGEST_LOCK = threading.Lock()


def file_digest(path: Path) -> str:
    resolved = Path(path).resolve()
    st = resolved.stat()
    key = (str(resolved), st.st_size, st.st_mtime_ns)
    with _DIGEST_LOCK:
        cached = _DIGEST_CACHE.get(key)
        if cached is not None:
            _DIGEST_CACHE.move_to_end(key)
            return cached
    digest = hashlib.sha256()
    with resolved.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    value = digest.hexdigest()
    with _DIGEST_LOCK:
        _DIGEST_CACHE[key] = value
        if len(_DIGEST_CACHE) > _DIGEST_CACHE_MAX:
            _DIGEST_CACHE.popitem(last=False)
    return value


def cache_key(source_sha256: str, start: float, end: float,
              model_sha256: str, sample_rate: int = 16000) -> str:
    # Exact sample indexes avoid collisions between distinct cuts near a 10ms boundary.
    return hashlib.sha256(json.dumps([
        source_sha256, round(start * sample_rate), round(end * sample_rate),
        model_sha256, sample_rate, "mono-trim20ms-v1",
    ], separators=(",", ":")).encode()).hexdigest()


def canonical_interval(start, end, sample_rate=16000):
    """Half-open sample bounds, with no implicit edge trimming."""
    if not np.isfinite(start) or not np.isfinite(end) or end <= max(0., start):
        raise ValueError("Invalid audio interval")
    return round(max(0., float(start)) * sample_rate) / sample_rate, round(float(end) * sample_rate) / sample_rate


class EmbeddingCache:
    def __init__(self, root: Path, enabled: bool = True, *, writable=True):
        self.root, self.enabled = Path(root), enabled
        self.hits = self.misses = 0
        self.memory = OrderedDict()
        self.store = None
        self.writable = writable
        self.persist = os.environ.get("VOICE_EXTRACT_PERSIST_CACHE") == "1"

    def _store(self):
        if self.store is None:
            self.store = FeatureStore(self.root / "features.sqlite3")
        return self.store

    def _disable_persistence(self, exc):
        self.persist = False
        self.store = None
        logging.getLogger(__name__).warning("声纹缓存不可用，本次仅使用内存缓存：%s：%s", self.root, exc)

    @staticmethod
    def _valid(vectors):
        if len(vectors) != 2:
            return False
        for v in vectors:
            if v.ndim != 1 or not np.isfinite(v).all():
                return False
            norm = float(np.linalg.norm(v))
            if not np.isfinite(norm) or norm <= 0:
                return False
        return True

    @staticmethod
    def _describe_invalid(vectors) -> str:
        details = [f"count={len(vectors)} (expected 2)"]
        for index, vector in enumerate(vectors):
            nan_count = np.isnan(vector).sum()
            inf_count = np.isinf(vector).sum()
            norm_f32 = float(np.linalg.norm(vector.ravel()))
            detail = (
                f"vector[{index}] shape={vector.shape}, ndim={vector.ndim}, "
                f"nan_count={nan_count}, inf_count={inf_count}, norm={norm_f32:.6g}"
            )
            if not np.isfinite(norm_f32) and nan_count == 0 and inf_count == 0:
                norm_f64 = float(np.linalg.norm(vector.astype(np.float64).ravel()))
                if np.isfinite(norm_f64):
                    detail += f", norm_f64={norm_f64:.6g}"
            details.append(detail)
        return "; ".join(details)

    def _remember(self, key, vectors, *, max_entries: int = 32768):
        self.memory[key] = vectors
        self.memory.move_to_end(key)
        while len(self.memory) > max_entries:
            self.memory.popitem(last=False)

    def get_many(self, keys):
        result = {key: self.memory[key] for key in keys if key in self.memory}
        missing = list(dict.fromkeys(key for key in keys if key not in result))
        blobs = {}
        if self.enabled and self.persist and missing:
            try:
                blobs = self._store().get_many(missing)
            except (sqlite3.Error, OSError) as exc:
                self._disable_persistence(exc)
        for key in missing:
            legacy = self.root / key[:2] / (key + ".npz")
            source = io.BytesIO(blobs[key]) if key in blobs else legacy
            if not self.enabled or not self.persist or (key not in blobs and not legacy.is_file()):
                continue
            try:
                with np.load(source, allow_pickle=False) as data:
                    vectors = (data["primary"].copy(), data["secondary"].copy())
                if self._valid(vectors):
                    result[key] = vectors
                    self._remember(key, vectors)
            except (OSError, ValueError, KeyError, EOFError, BadZipFile, zlib.error):
                continue
        self.hits += len(result)
        self.misses += len(set(keys) - result.keys())
        return result

    def put_many(self, values):
        blobs = []
        for key, vectors in values:
            vectors = tuple(np.asarray(v, dtype=np.float32) for v in vectors)
            if not self._valid(vectors):
                raise ValueError(f"Invalid embedding; refusing to cache ({self._describe_invalid(vectors)})")
            self._remember(key, vectors)
            if self.enabled and self.persist and self.writable:
                stream = io.BytesIO()
                np.savez(stream, primary=vectors[0], secondary=vectors[1])
                blobs.append((key, stream.getvalue()))
        if blobs:
            try:
                self._store().put_many(blobs)
            except (sqlite3.Error, OSError) as exc:
                self._disable_persistence(exc)

    def get_or_compute(self, key: str, compute):
        cached = self.get_many([key])
        if key in cached:
            return cached[key]
        vectors = tuple(np.asarray(v, dtype=np.float32) for v in compute())
        self.put_many([(key, vectors)])
        return vectors
