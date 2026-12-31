"""Target embedding banks with validated, content-bound training provenance."""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import logging
import os
import tempfile
import zipfile
import zlib
from pathlib import Path
from typing import Iterable

import numpy as np

from .embedding_cache import sample_bounds


@dataclass(frozen=True)
class BootstrapVector:
    source_sha256: str
    start: float
    end: float
    duration: float
    primary: np.ndarray
    secondary: np.ndarray
    confidence: float = 0.0
    # Transitive evidence used to certify this pseudo-label, excluding itself.
    supports: tuple[tuple[str, float, float], ...] = ()
    anime_char: np.ndarray | None = None


def _unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    if vector.ndim != 1 or not vector.size:
        raise ValueError("bootstrap embedding must be a non-empty vector")
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 1e-8:
        raise ValueError("bootstrap vectors must be finite and non-zero")
    return vector / norm


def deduplicate(vectors: Iterable[BootstrapVector], *, max_items: int = 500,
                cosine_floor: float = 0.95) -> list[BootstrapVector]:
    """Keep high-confidence, duration-weighted evidence while removing repeats."""
    if max_items <= 0 or not 0.0 <= cosine_floor <= 1.0:
        raise ValueError("invalid bootstrap bank limits")
    candidates = sorted(vectors, key=lambda item: (-item.confidence, -item.duration,
                                                   item.source_sha256, item.start, item.end))
    kept: list[BootstrapVector] = []
    primary: list[np.ndarray] = []
    secondary: list[np.ndarray] = []
    anime_shape = None
    for item in candidates:
        if (not np.isfinite([item.start, item.end, item.duration, item.confidence]).all()
                or not item.source_sha256
                or item.start < 0 or item.end <= item.start or item.duration <= 0
                or item.duration > item.end - item.start + 1e-5):
            raise ValueError("invalid bootstrap interval or duration")
        if any(not source or not np.isfinite([a, b]).all() or a < 0 or b <= a
               for source, a, b in item.supports):
            raise ValueError("invalid bootstrap evidence interval")
        p, s = _unit(item.primary), _unit(item.secondary)
        if primary and (p.shape != primary[0].shape or s.shape != secondary[0].shape):
            raise ValueError("bootstrap embedding dimensions are inconsistent")
        anime_char = None
        if item.anime_char is not None:
            anime_char = _unit(item.anime_char)
            if anime_shape is not None and anime_char.shape != anime_shape:
                raise ValueError("bootstrap anime_char dimensions are inconsistent")
            anime_shape = anime_char.shape
        if any(float(p @ other) >= cosine_floor and float(s @ other_s) >= cosine_floor
               for other, other_s in zip(primary, secondary)):
            continue
        kept.append(BootstrapVector(item.source_sha256, float(item.start), float(item.end),
                                    max(0.0, float(item.duration)), p, s,
                                    float(item.confidence), item.supports, anime_char=anime_char))
        primary.append(p)
        secondary.append(s)
        if len(kept) >= max_items:
            break
    return kept


def save(path: Path, vectors: Iterable[BootstrapVector], *, source_ids: Iterable[str],
         schema: int = 1, context: dict | None = None) -> dict:
    selected = deduplicate(vectors)
    if not selected:
        raise ValueError("cannot save an empty bootstrap bank")
    meta = {
        "schema": schema,
        "count": len(selected),
        "source_ids": sorted(set(source_ids)),
        "dedup_cosine_floor": 0.95,
        "purpose": "development_target_evidence_only",
    }
    if context is not None:
        meta.update(schema=2, purpose="automatic_cluster_bootstrap", context=context)
    optional = {}
    characters = [item.anime_char for item in selected if item.anime_char is not None]
    if characters:
        mask = np.array([item.anime_char is not None for item in selected], dtype=bool)
        matrix = np.zeros((len(selected), characters[0].size), dtype=np.float32)
        matrix[mask] = characters
        optional.update(anime_char=matrix, has_anime_char=mask)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, suffix=".npz")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            np.savez_compressed(
                stream,
                source_sha256=np.array([item.source_sha256 for item in selected]),
                start=np.array([item.start for item in selected]),
                end=np.array([item.end for item in selected]),
                duration=np.array([item.duration for item in selected]),
                confidence=np.array([item.confidence for item in selected]),
                primary=np.stack([item.primary for item in selected]),
                secondary=np.stack([item.secondary for item in selected]),
                supports=np.array([json.dumps(item.supports) for item in selected]),
                meta=np.array(json.dumps(meta, ensure_ascii=False)),
                **optional,
            )
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    meta["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return meta


def compatible_bank(profile, vectors):
    """Reject the entire bank before selecting a subset or merging any view."""
    expected = (profile.primary_centroid.shape, profile.secondary_centroid.shape)
    character = getattr(profile, "anime_char_centroid", None)
    for row in vectors:
        actual = (np.shape(row.primary), np.shape(row.secondary))
        if actual != expected:
            logging.getLogger(__name__).warning(
                "声纹库主副通道维度 %s 与当前参考 %s 不匹配，已弃用该库", actual, expected)
            return ()
        if (character is not None and row.anime_char is not None
                and np.shape(row.anime_char) != character.shape):
            logging.getLogger(__name__).warning(
                "声纹库角色通道维度 %s 与当前参考 %s 不匹配，已弃用该库",
                np.shape(row.anime_char), character.shape)
            return ()
    return vectors


def load(path: Path, *, profile=None) -> tuple[dict, list[BootstrapVector]]:
    try:
        meta, vectors = _load_validated(path)
        if profile is not None and not compatible_bank(profile, vectors):
            return {}, []
        return meta, vectors
    except (OSError, ValueError, EOFError, zipfile.BadZipFile, zlib.error,
            KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        logging.getLogger(__name__).warning("声纹库无法读取或校验失败，已回退为空库：%s：%s", path, exc)
        return {}, []


def _load_characters(payload, count):
    if "anime_char" not in payload.files:
        if "has_anime_char" in payload.files:
            mask = payload["has_anime_char"]
            if mask.dtype != np.bool_ or mask.shape not in ((0,), (count,)) or mask.any():
                raise ValueError("bootstrap anime_char matrix missing for mask")
        return [None] * count
    matrix, mask = payload["anime_char"], payload["has_anime_char"]
    if (mask.shape != (count,) or mask.dtype != np.bool_ or matrix.ndim != 2
            or matrix.shape[0] != count or not matrix.shape[1]
            or matrix.dtype.kind not in "fiu" or not np.isfinite(matrix).all()):
        raise ValueError("invalid bootstrap anime_char matrix or mask")
    return [_unit(vector) if present else None for vector, present in zip(matrix, mask)]


def _load_validated(path: Path) -> tuple[dict, list[BootstrapVector]]:
    with np.load(path, allow_pickle=False) as payload:
        meta = json.loads(str(payload["meta"]))
        if not isinstance(meta, dict) or type(meta.get("count")) is not int or meta["count"] <= 0:
            raise ValueError("bootstrap bank must have a positive vector count")
        names = ("source_sha256", "start", "end", "duration", "primary", "secondary", "confidence")
        if any(len(payload[name]) != meta.get("count") for name in names):
            raise ValueError("bootstrap bank array lengths mismatch")
        supports = ([json.loads(str(row)) for row in payload["supports"]]
                    if "supports" in payload else [[] for _ in range(meta["count"])])
        if not supports or len(supports) != meta["count"]:
            raise ValueError("bootstrap bank evidence lengths mismatch")
        characters = _load_characters(payload, meta["count"])
        vectors = [BootstrapVector(str(source), float(start), float(end), float(duration),
                                    _unit(primary), _unit(secondary), float(confidence),
                                    tuple((str(h), float(a), float(b)) for h, a, b in evidence),
                                    anime_char=character)
                   for source, start, end, duration, primary, secondary, confidence, evidence, character in zip(
                       payload["source_sha256"], payload["start"], payload["end"],
                       payload["duration"], payload["primary"], payload["secondary"],
                       payload["confidence"], supports, characters)]
    if meta.get("count") != len(vectors):
        raise ValueError("bootstrap bank metadata count mismatch")
    # Validate every row; do not silently truncate malformed banks.
    deduplicate(vectors, max_items=max(1, len(vectors)))
    return meta, vectors


def independent_vectors(vectors, source_sha256, start, end):
    """Exclude the current turn, overlapping turns and their descendants."""
    left, right = sample_bounds(start, end)
    return [row for row in vectors if not any(
        source == source_sha256 and round(a * 16000) < right and round(b * 16000) > left
        for source, a, b in ((row.source_sha256, row.start, row.end), *row.supports))]


def _consistent_rows(profile, rows):
    character = getattr(profile, "anime_char_centroid", None)
    if character is None or not rows:
        return rows
    target = _unit(character)
    floor = max(0.0, float(getattr(profile, "anime_char_reference_floor", 0.5)) - 0.15)
    return [row for row in rows
            if row.anime_char is None or float(_unit(row.anime_char) @ target) >= floor]


def evidence_spans(vectors, *, profile=None):
    # Rejected character matches must not become dependencies of later turns.
    vectors = _consistent_rows(profile, vectors)
    return tuple(sorted({span for row in vectors
                         for span in ((row.source_sha256, row.start, row.end), *row.supports)}))


def merge_profile(profile, vectors, *, bank_weight: float = 0.30):
    """Blend duration-weighted evidence without changing reference floors."""
    w = float(bank_weight)
    if not 0.0 < w <= 0.5:
        raise ValueError("bank_weight must be in (0, 0.5]")
    rows = _consistent_rows(profile, compatible_bank(profile, list(vectors)))
    if not rows:
        return profile
    weights = np.array([row.duration for row in rows], dtype=np.float64)
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("bootstrap duration weights must be positive and finite")
    weights /= weights.sum()

    def blend(original, matrix, weights):
        return _unit((1.0 - w) * _unit(original) + w * _unit(weights @ matrix))

    centers = {}
    for name in ("primary", "secondary"):
        field = name + "_centroid"
        matrix = np.stack([getattr(row, name) for row in rows])
        centers[field] = blend(getattr(profile, field), matrix, weights)
    character = getattr(profile, "anime_char_centroid", None)
    if character is not None:
        mask = np.array([row.anime_char is not None for row in rows])
        if mask.any():
            matrix = np.stack([row.anime_char for row in rows if row.anime_char is not None])
            subset = weights[mask]
            centers["anime_char_centroid"] = blend(character, matrix, subset / subset.sum())
    return replace(profile, **centers, source="merged")
