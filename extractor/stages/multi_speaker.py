"""Single-pass multi-speaker, zero-reference discovery, and global hard exclusion engine."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .. import pipeline_common as common
from ..nextgen.identity_cluster import trimmed_centroid
from .dual_track import _trim_cue_dead_silence_edges


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12 or not np.isfinite(norm):
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / norm).astype(np.float32, copy=False)


def _mean_unit(vectors: Sequence[np.ndarray]) -> np.ndarray | None:
    valid = [_l2_normalize(v) for v in vectors if v is not None and np.isfinite(v).all()]
    valid = [v for v in valid if float(np.linalg.norm(v)) > 1e-6]
    if not valid:
        return None
    stacked = np.stack(valid, axis=0)
    return _l2_normalize(stacked.mean(axis=0))


def _unique_role_specs(
    target_roles: Sequence[common.TargetRoleSpec | dict | tuple],
) -> list[common.TargetRoleSpec]:
    specs: list[common.TargetRoleSpec] = []
    used_names: set[str] = {"其他人物", "_minor_speakers"}
    for idx, item in enumerate(target_roles, start=1):
        if isinstance(item, common.TargetRoleSpec):
            raw_name = item.name
            raw_refs = item.references
        elif isinstance(item, dict):
            raw_name = str(item.get("name") or f"角色_{idx}")
            raw_refs = item.get("references") or ()
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            raw_name = str(item[0] or f"角色_{idx}")
            raw_refs = item[1] or ()
        else:
            continue
        refs = tuple(Path(p) for p in raw_refs if p)
        if not refs:
            continue
        base = common._safe_name(raw_name.strip(), f"role_{idx}")
        candidate = base
        suffix = 2
        while candidate in used_names:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used_names.add(candidate)
        specs.append(common.TargetRoleSpec(name=candidate, references=refs))
    return specs


@dataclass
class _DiscoveryGroup:
    cluster_id: int
    member_ids: list[int]
    p_vecs: np.ndarray
    s_vecs: np.ndarray
    ac_vecs: np.ndarray | None
    p_cent: np.ndarray
    s_cent: np.ndarray
    ac_cent: np.ndarray | None

    @classmethod
    def from_members(cls, cluster_id, member_ids, vectors):
        member_ids = sorted(member_ids)
        p = np.stack([vectors[m][0] for m in member_ids])
        s = np.stack([vectors[m][1] for m in member_ids])
        ac = [vectors[m][2] for m in member_ids if vectors[m][2] is not None]
        return cls(cluster_id, member_ids, p, s, np.stack(ac) if ac else None,
                   trimmed_centroid(p), trimmed_centroid(s), _mean_unit(ac))

    def merge_score(self, other) -> float | None:
        cent_p = float(self.p_cent @ other.p_cent)
        cent_s = float(self.s_cent @ other.s_cent)
        if cent_p < 0.78 or cent_s < 0.75:
            return None
        avg_p = float((self.p_vecs @ other.p_vecs.T).mean())
        avg_s = float((self.s_vecs @ other.s_vecs.T).mean())
        if avg_p < 0.50 or avg_s < 0.32:
            return None
        if self.ac_cent is None or other.ac_cent is None:
            score = 0.55 * cent_p + 0.45 * cent_s
            return score if score >= 0.78 else None
        cent_ac = float(self.ac_cent @ other.ac_cent)
        avg_ac = float((self.ac_vecs @ other.ac_vecs.T).mean())
        if avg_ac < 0.38 or (cent_ac < 0.62 and not (cent_p >= 0.84 and cent_s >= 0.80 and cent_ac >= 0.58)):
            return None
        score = 0.40 * cent_p + 0.35 * cent_s + 0.25 * cent_ac
        return score if score >= 0.75 else None


@dataclass
class _DiscoveredSpeakerCluster:
    cluster_id: int
    spans: list[common.TimeSpan]
    primary_centroid: np.ndarray
    secondary_centroid: np.ndarray
    anime_char_centroid: np.ndarray | None
    total_speech_seconds: float
    member_scores: list[float]
    seed_indexes: tuple[int, ...]
    speaker_label: str = ""
    is_minor: bool = False


def _save_gallery(npz_path: Path, json_path: Path, gallery: list[dict], next_id: int) -> None:
    arrays: dict[str, np.ndarray] = {}
    meta_rows: list[dict] = []
    for idx, entry in enumerate(gallery):
        arrays[f"p_{idx}"] = np.asarray(entry["p_centroid"], dtype=np.float32)
        arrays[f"s_{idx}"] = np.asarray(entry["s_centroid"], dtype=np.float32)
        if entry.get("ac_centroid") is not None:
            arrays[f"ac_{idx}"] = np.asarray(entry["ac_centroid"], dtype=np.float32)
        meta_rows.append(
            {
                "speaker_label": entry["speaker_label"],
                "total_seconds": float(entry.get("total_seconds", 0.0)),
                "has_ac": entry.get("ac_centroid") is not None,
            }
        )
    if arrays:
        tmp_npz = npz_path.with_name(npz_path.name + ".tmp.npz")
        np.savez(tmp_npz, **arrays)
        os.replace(tmp_npz, npz_path)
    tmp_json = json_path.with_name(json_path.name + ".tmp")
    tmp_json.write_text(
        json.dumps({"next_id": int(next_id), "entries": meta_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp_json, json_path)


def _load_gallery(npz_path: Path, json_path: Path) -> tuple[list[dict], int]:
    if not json_path.is_file():
        return [], 1
    try:
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        next_id = int(meta.get("next_id", 1))
        entries = list(meta.get("entries") or ())
        arrays = np.load(npz_path) if npz_path.is_file() else {}
        loaded: list[dict] = []
        for idx, row in enumerate(entries):
            p_key = f"p_{idx}"
            s_key = f"s_{idx}"
            if p_key not in arrays or s_key not in arrays:
                continue
            ac_key = f"ac_{idx}"
            loaded.append(
                {
                    "speaker_label": str(row["speaker_label"]),
                    "total_seconds": float(row.get("total_seconds", 0.0)),
                    "p_centroid": np.asarray(arrays[p_key], dtype=np.float32),
                    "s_centroid": np.asarray(arrays[s_key], dtype=np.float32),
                    "ac_centroid": np.asarray(arrays[ac_key], dtype=np.float32) if ac_key in arrays else None,
                }
            )
        if hasattr(arrays, "close"):
            arrays.close()
        return loaded, next_id
    except (OSError, ValueError, KeyError):
        return [], 1


class MultiSpeakerMethods:
    """Single-pass multi-character extraction, zero-ref discovery, and global hard exclusion."""

    @staticmethod
    def _build_global_exclusion_bank(
        verifier: common.DualSpeakerVerifier,
        negative_clip_groups: Sequence[Sequence[Path]],
    ) -> list[dict]:
        if not negative_clip_groups:
            return []
        from ..audio import load_mono

        anime_pair = None
        try:
            anime_pair = verifier.anime_pair()
        except Exception:
            anime_pair = None
        anime_char = anime_pair[0] if anime_pair is not None else None
        if verifier.secondary is None:
            verifier.secondary = verifier._boundary_secondary_factory()

        bank: list[dict] = []
        for group_idx, group in enumerate(negative_clip_groups, start=1):
            waves = [load_mono(Path(p), 16000) for p in group if Path(p).is_file()]
            if not waves:
                continue
            p_vecs = [_l2_normalize(v.detach().cpu().numpy()) for v in verifier.primary._embeddings_from_waveforms(waves)]
            s_vecs = [_l2_normalize(v.detach().cpu().numpy()) for v in verifier.secondary._embeddings_from_waveforms(waves)]
            ac_vecs: list[np.ndarray] = []
            if anime_char is not None:
                for w in waves:
                    try:
                        ac_vecs.append(_l2_normalize(anime_char.encode(w, sample_rate=16000)))
                    except Exception:
                        pass
            p_cent = _mean_unit(p_vecs)
            s_cent = _mean_unit(s_vecs)
            if p_cent is None or s_cent is None:
                continue
            ac_cent = _mean_unit(ac_vecs)
            p_floor, s_floor, p_strong, ac_floor = 0.58, 0.50, 0.65, 0.60
            if len(p_vecs) >= 2:
                p_mat = np.stack(p_vecs, axis=0)
                s_mat = np.stack(s_vecs, axis=0)
                p_loo = [float(p_vecs[i] @ _l2_normalize(np.delete(p_mat, i, axis=0).mean(axis=0))) for i in range(len(p_vecs))]
                s_loo = [float(s_vecs[i] @ _l2_normalize(np.delete(s_mat, i, axis=0).mean(axis=0))) for i in range(len(s_vecs))]
                p_self = min(p_loo)
                s_self = min(s_loo)
                p_floor = min(0.60, max(0.54, p_self - 0.10))
                s_floor = min(0.52, max(0.46, s_self - 0.10))
                p_strong = min(0.66, max(0.60, p_self - 0.05))
                if len(ac_vecs) >= 2:
                    ac_mat = np.stack(ac_vecs, axis=0)
                    ac_loo = [float(ac_vecs[i] @ _l2_normalize(np.delete(ac_mat, i, axis=0).mean(axis=0))) for i in range(len(ac_vecs))]
                    ac_floor = min(0.62, max(0.54, min(ac_loo) - 0.10))
            bank.append(
                {
                    "role": f"excl_{group_idx:03d}",
                    "p_centroid": p_cent,
                    "s_centroid": s_cent,
                    "ac_centroid": ac_cent,
                    "p_floor": float(p_floor),
                    "s_floor": float(s_floor),
                    "p_strong": float(p_strong),
                    "ac_floor": float(ac_floor),
                }
            )
        return bank

    @staticmethod
    def _matches_global_exclusion(
        p_vec: np.ndarray,
        s_vec: np.ndarray,
        ac_vec: np.ndarray | None,
        exclusion_bank: Sequence[dict],
        *,
        cluster_level: bool = False,
    ) -> str | None:
        if not exclusion_bank:
            return None
        delta = -0.02 if cluster_level else 0.0
        p_u = _l2_normalize(p_vec)
        s_u = _l2_normalize(s_vec)
        ac_u = _l2_normalize(ac_vec) if ac_vec is not None else None
        for entry in exclusion_bank:
            p_sim = float(p_u @ entry["p_centroid"])
            s_sim = float(s_u @ entry["s_centroid"])
            if p_sim >= entry["p_floor"] + delta and s_sim >= entry["s_floor"] + delta:
                return str(entry["role"])
            if p_sim >= entry["p_strong"] + delta and s_sim >= (entry["s_floor"] - 0.04 + delta):
                return str(entry["role"])
            if ac_u is not None and entry.get("ac_centroid") is not None:
                ac_sim = float(ac_u @ entry["ac_centroid"])
                if ac_sim >= entry["ac_floor"] + delta and p_sim >= (entry["p_floor"] - 0.04 + delta):
                    return str(entry["role"])
        return None

    @staticmethod
    def _subtract_claimed_spans(
        clean_spans: Sequence[common.TimeSpan],
        claimed_spans: Sequence[common.TimeSpan],
        min_seconds: float,
    ) -> list[common.TimeSpan]:
        if not claimed_spans:
            return [s for s in clean_spans if s.duration >= min_seconds]
        sorted_claimed = sorted(claimed_spans, key=lambda s: (s.start, s.end))
        merged_claimed: list[common.TimeSpan] = []
        for c in sorted_claimed:
            if merged_claimed and c.start <= merged_claimed[-1].end + 0.02:
                merged_claimed[-1] = common.TimeSpan(merged_claimed[-1].start, max(merged_claimed[-1].end, c.end))
            else:
                merged_claimed.append(c)

        remaining: list[common.TimeSpan] = []
        for span in clean_spans:
            if span.duration < min_seconds:
                continue
            overlap_total = sum(
                max(0.0, min(span.end, cl.end) - max(span.start, cl.start))
                for cl in merged_claimed
            )
            if overlap_total >= 0.25 or (overlap_total / max(1e-6, span.duration)) >= 0.35:
                # Carve uncovered sub-intervals that are still long enough.
                cursor = span.start
                for cl in merged_claimed:
                    if cl.end <= cursor:
                        continue
                    if cl.start >= span.end:
                        break
                    if cl.start - cursor >= min_seconds:
                        remaining.append(common.TimeSpan(cursor, cl.start))
                    cursor = max(cursor, cl.end)
                if span.end - cursor >= min_seconds:
                    remaining.append(common.TimeSpan(cursor, span.end))
                continue
            remaining.append(span)
        return remaining

    def _prepare_discovery_pool_spans(
        self, remaining_pool, target_waveform, verifier, guide, discovery_rejected, *, min_output_seconds,
    ) -> list[common.TimeSpan]:
        duration = len(target_waveform) / 16000
        pool = [common.TimeSpan(max(0.0, sp.start), min(duration, sp.end)) for sp in remaining_pool]
        pool = [sp for sp in pool if sp.duration >= min_output_seconds]
        if not pool:
            return []
        if guide is None or not guide.aligned:
            return self._split_unaligned_pause_changes(pool, target_waveform, verifier, min_output_seconds)

        if self.options.use_singing_detector:
            lyrics = guide.lyrics_spans()
            if lyrics:
                pool, removed = common.carve_tainted_spans(
                    pool, lyrics, target_waveform, minimum_seconds=min_output_seconds, padding=0.0,
                )
                discovery_rejected.extend(common.CandidateSentence(
                    sp.start, sp.end, "", reject_reason="检测到字幕纯歌词区间",
                ) for sp in removed)

        wave = common.torch.as_tensor(target_waveform).detach().cpu().numpy()
        clean = []
        for sp in common.subtitle_atomic_spans(guide, pool):
            if sp.duration < min_output_seconds:
                continue
            start, end = common.snap_crop_boundaries_to_valley(
                wave, sp.start, sp.end, hard_bounds=(sp.start, sp.end), pad_seconds=0.0,
            )
            a, b = _trim_cue_dead_silence_edges(wave, start, end)
            piece = common.TimeSpan(max(start, a), min(end, b))
            if piece.duration >= min_output_seconds:
                clean.append(piece)
        return clean

    @staticmethod
    def _split_unaligned_pause_changes(spans, target_waveform, verifier, min_output_seconds):
        """Confirm both sides of an internal pause using local, non-overlapping voice samples."""
        audio = common.torch.as_tensor(target_waveform).detach().cpu()
        wave = audio.numpy()
        rate, frame = 16000, 320
        cuts = [[] for _ in spans]
        candidates, probes = [], []
        for idx, sp in enumerate(spans):
            if sp.duration < 2.0:
                continue
            first, last = round(sp.start * rate), round(sp.end * rate)
            segment = wave[first:last]
            n_frames = len(segment) // frame
            frames = segment[:n_frames * frame].reshape(-1, frame)
            rms = np.sqrt(np.mean(frames ** 2, axis=1))
            silent = rms < max(1e-4, 0.06 * float(rms.max()))
            edges = np.flatnonzero(np.diff(silent, prepend=False, append=False)).reshape(-1, 2)
            valleys = edges[edges[:, 1] - edges[:, 0] >= 11] * frame
            for k, (lo, hi) in enumerate(valleys):
                midpoint = first + (lo + hi) // 2
                if min(midpoint - first, last - midpoint) < round(0.65 * rate):
                    continue
                # Listen just outside the silence, without crossing another possible handoff.
                left = max(lo - round(1.5 * rate), valleys[k - 1][1] if k else 0)
                right = min(hi + round(1.5 * rate), valleys[k + 1][0] if k + 1 < len(valleys) else len(segment))
                if lo == left or hi >= n_frames * frame or right <= hi:
                    continue
                probes.extend((audio[first + left:first + lo], audio[first + hi:first + right]))
                candidates.append((idx, midpoint / rate))

        if not probes:
            return list(spans)
        if verifier.secondary is None:
            verifier.secondary = verifier._boundary_secondary_factory()

        def similarities(encoder):
            vectors = encoder._embeddings_from_waveforms(probes)
            return common.torch.nn.functional.cosine_similarity(vectors[::2], vectors[1::2]).tolist()

        for (idx, midpoint), p_sim, s_sim in zip(candidates, similarities(verifier.primary),
                                                 similarities(verifier.secondary)):
            if p_sim < 0.68 or s_sim < 0.52:
                cuts[idx].append(midpoint)
        pieces = []
        for sp, boundaries in zip(spans, cuts):
            if not boundaries:
                pieces.append(sp)
                continue
            endpoints = [sp.start, *boundaries, sp.end]
            for start, end in zip(endpoints, endpoints[1:]):
                # A midpoint leaves at least half of a 220 ms pause at the edge.
                a, b = _trim_cue_dead_silence_edges(wave, start, end, min_gap_seconds=0.10)
                piece = common.TimeSpan(max(start, a), min(end, b))
                if piece.duration >= min_output_seconds:
                    pieces.append(piece)
        return pieces

    @staticmethod
    def _consolidate_discovered_clusters(groups, vectors) -> list[_DiscoveryGroup]:
        groups = list(groups)
        while len(groups) > 1:
            best_score, best_pair = -1.0, None
            for i, left in enumerate(groups):
                for j in range(i + 1, len(groups)):
                    score = left.merge_score(groups[j])
                    if score is not None and score > best_score:
                        best_score, best_pair = score, (i, j)
            if best_pair is None:
                break
            i, j = best_pair
            left, right = groups[i], groups.pop(j)
            groups[i] = _DiscoveryGroup.from_members(left.cluster_id, left.member_ids + right.member_ids, vectors)
        return groups

    @staticmethod
    def _reassign_cluster_outliers(groups, vectors, spans, *, minor_min_turns, minor_min_seconds):
        for _ in range(2):
            major = [g for g in groups if len(g.member_ids) >= minor_min_turns
                     or sum(spans[m].duration for m in g.member_ids) >= minor_min_seconds]
            if len(major) < 2:
                break
            moves = {}
            for source in major:
                for m in source.member_ids:
                    p, s, ac = vectors[m]
                    alternatives = []
                    for dest in major:
                        if dest is source:
                            continue
                        p_alt, s_alt = float(p @ dest.p_cent), float(s @ dest.s_cent)
                        if p_alt >= 0.62 and s_alt >= 0.48:
                            alternatives.append((dest, p_alt, s_alt))
                    if not alternatives:
                        continue
                    own = source
                    if len(source.member_ids) > 1:
                        own = _DiscoveryGroup.from_members(source.cluster_id, [i for i in source.member_ids if i != m], vectors)
                    p_own, s_own = float(p @ own.p_cent), float(s @ own.s_cent)
                    best_margin = 0.0
                    for dest, p_alt, s_alt in alternatives:
                        dp, ds = p_alt - p_own, s_alt - s_own
                        if dp < 0.06 or ds < 0.06:
                            continue
                        if ac is not None and own.ac_cent is not None and dest.ac_cent is not None:
                            if float(ac @ dest.ac_cent) < float(ac @ own.ac_cent) + 0.02:
                                continue
                        if dp + ds > best_margin:
                            best_margin = dp + ds
                            moves[m] = dest.cluster_id
            if not moves:
                break
            # Apply the pass simultaneously so later decisions see the same evidence.
            members = {g.cluster_id: [] for g in groups}
            for g in groups:
                for m in g.member_ids:
                    members[moves.get(m, g.cluster_id)].append(m)
            groups = [_DiscoveryGroup.from_members(cid, ids, vectors) for cid, ids in members.items() if ids]
        return groups

    def _discover_remaining_speakers(
        self,
        remaining_spans: Sequence[common.TimeSpan],
        target_waveform: common.torch.Tensor,
        verifier: common.DualSpeakerVerifier,
        shared_caches: dict | None,
        exclusion_bank: Sequence[dict],
        rejected: list[common.CandidateSentence],
        *,
        min_output_seconds: float,
        minor_min_seconds: float = 2.5,
        minor_min_turns: int = 2,
    ) -> list[_DiscoveredSpeakerCluster]:
        from ..nextgen.identity_cluster import TurnEvidence, cluster_turns

        eligible_spans = [s for s in remaining_spans if s.duration >= max(0.35, min_output_seconds)]
        if not eligible_spans:
            return []
        if verifier.secondary is None:
            verifier.secondary = verifier._boundary_secondary_factory()

        turn_cache = shared_caches.setdefault("turn_vectors", {}) if isinstance(shared_caches, dict) else {}
        anime_pair = None
        try:
            anime_pair = verifier.anime_pair()
        except Exception:
            anime_pair = None
        anime_char = anime_pair[0] if anime_pair is not None else None

        missing_indices: list[int] = []
        missing_waves: list[common.torch.Tensor] = []
        cached_vecs: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {}
        for idx, span in enumerate(eligible_spans):
            key = (round(float(span.start), 4), round(float(span.end), 4))
            if key in turn_cache:
                cached_vecs[idx] = turn_cache[key]
            else:
                missing_indices.append(idx)
                missing_waves.append(self._waveform_span(target_waveform, span))

        if missing_waves:
            p_batch = verifier.primary._embeddings_from_waveforms(missing_waves)
            s_batch = verifier.secondary._embeddings_from_waveforms(missing_waves)
            for pos, idx in enumerate(missing_indices):
                p_vec = _l2_normalize(p_batch[pos].detach().cpu().numpy())
                s_vec = _l2_normalize(s_batch[pos].detach().cpu().numpy())
                ac_vec = None
                if anime_char is not None:
                    try:
                        ac_vec = _l2_normalize(anime_char.encode(missing_waves[pos], sample_rate=16000))
                    except Exception:
                        ac_vec = None
                key = (round(float(eligible_spans[idx].start), 4), round(float(eligible_spans[idx].end), 4))
                turn_cache[key] = (p_vec, s_vec, ac_vec)
                cached_vecs[idx] = turn_cache[key]

        surviving_spans: list[common.TimeSpan] = []
        surviving_vecs: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] = []
        turns: list[TurnEvidence] = []
        for idx, span in enumerate(eligible_spans):
            p_vec, s_vec, ac_vec = cached_vecs[idx]
            matched_excl = self._matches_global_exclusion(
                p_vec, s_vec, ac_vec, exclusion_bank, cluster_level=False
            )
            if matched_excl is not None:
                rejected.append(
                    common.CandidateSentence(
                        span.start,
                        span.end,
                        "",
                        reject_reason="命中全局排除人物",
                        diagnostics={"global_exclusion_role": matched_excl},
                    )
                )
                continue
            turn_idx = len(turns)
            surviving_spans.append(span)
            surviving_vecs.append((p_vec, s_vec, ac_vec))
            turns.append(
                TurnEvidence(
                    index=turn_idx,
                    start=span.start,
                    end=span.end,
                    speech_seconds=span.duration,
                    primary=p_vec,
                    secondary=s_vec,
                    usable=True,
                )
            )

        if not turns:
            return []

        raw_clusters = cluster_turns(
            turns,
            min_members=1,
            min_speech_seconds=min_output_seconds,
        )

        major_clusters: list[_DiscoveredSpeakerCluster] = []
        minor_spans: list[common.TimeSpan] = []
        minor_p: list[np.ndarray] = []
        minor_s: list[np.ndarray] = []
        minor_ac: list[np.ndarray] = []
        minor_scores: list[float] = []

        groups = []
        for cluster in raw_clusters:
            member_ids = [m for m in cluster.members if 0 <= m < len(surviving_spans)]
            if not member_ids:
                continue
            p_cent = _l2_normalize(cluster.primary_centroid)
            s_cent = _l2_normalize(cluster.secondary_centroid)
            ac_cent = _mean_unit([surviving_vecs[m][2] for m in member_ids if surviving_vecs[m][2] is not None])
            matched_excl = self._matches_global_exclusion(
                p_cent, s_cent, ac_cent, exclusion_bank, cluster_level=True
            )
            if matched_excl is not None:
                for m in member_ids:
                    sp = surviving_spans[m]
                    rejected.append(
                        common.CandidateSentence(
                            sp.start,
                            sp.end,
                            "",
                            reject_reason="命中全局排除人物（簇级硬排除）",
                            diagnostics={"global_exclusion_role": matched_excl},
                        )
                    )
                continue
            groups.append(_DiscoveryGroup.from_members(cluster.cluster_id, member_ids, surviving_vecs))

        groups = self._consolidate_discovered_clusters(groups, surviving_vecs)
        groups = self._reassign_cluster_outliers(
            groups, surviving_vecs, surviving_spans, minor_min_turns=minor_min_turns, minor_min_seconds=minor_min_seconds,
        )
        for cluster in groups:
            member_ids = cluster.member_ids
            p_cent, s_cent, ac_cent = cluster.p_cent, cluster.s_cent, cluster.ac_cent
            c_spans = [surviving_spans[m] for m in member_ids]
            c_scores = (cluster.p_vecs @ p_cent).tolist()
            speech_sum = sum(sp.duration for sp in c_spans)
            is_major = (len(c_spans) >= minor_min_turns) or (speech_sum >= minor_min_seconds)
            if is_major:
                # Top-3 purest seed indices within this cluster.
                seed_rank = sorted(
                    range(len(c_spans)),
                    key=lambda i: (
                        1 if 1.5 <= c_spans[i].duration <= 6.0 else 0,
                        c_scores[i],
                        min(c_spans[i].duration, 6.0),
                    ),
                    reverse=True,
                )[:3]
                major_clusters.append(
                    _DiscoveredSpeakerCluster(
                        cluster_id=int(cluster.cluster_id),
                        spans=c_spans,
                        primary_centroid=p_cent,
                        secondary_centroid=s_cent,
                        anime_char_centroid=ac_cent,
                        total_speech_seconds=round(speech_sum, 4),
                        member_scores=c_scores,
                        seed_indexes=tuple(seed_rank),
                    )
                )
            else:
                for m, sc in zip(member_ids, c_scores):
                    minor_spans.append(surviving_spans[m])
                    minor_p.append(surviving_vecs[m][0])
                    minor_s.append(surviving_vecs[m][1])
                    if surviving_vecs[m][2] is not None:
                        minor_ac.append(surviving_vecs[m][2])
                    minor_scores.append(sc)

        major_clusters.sort(key=lambda item: item.total_speech_seconds, reverse=True)
        if minor_spans:
            minor_p_cent = _mean_unit(minor_p)
            minor_s_cent = _mean_unit(minor_s)
            major_clusters.append(
                _DiscoveredSpeakerCluster(
                    cluster_id=999999,
                    spans=minor_spans,
                    primary_centroid=minor_p_cent if minor_p_cent is not None else np.zeros(1, dtype=np.float32),
                    secondary_centroid=minor_s_cent if minor_s_cent is not None else np.zeros(1, dtype=np.float32),
                    anime_char_centroid=_mean_unit(minor_ac),
                    total_speech_seconds=round(sum(sp.duration for sp in minor_spans), 4),
                    member_scores=minor_scores,
                    seed_indexes=(0,),
                    speaker_label="_minor_speakers",
                    is_minor=True,
                )
            )
        return major_clusters

    @staticmethod
    def _link_discovered_speakers_across_episodes(
        episode_clusters: Sequence[_DiscoveredSpeakerCluster],
        gallery: list[dict],
        next_id: int,
    ) -> int:
        majors = [c for c in episode_clusters if not c.is_minor]
        if not majors:
            return next_id

        pairs: list[tuple[float, int, int]] = []
        for c_idx, clust in enumerate(majors):
            for g_idx, entry in enumerate(gallery):
                cos_p = float(clust.primary_centroid @ entry["p_centroid"])
                cos_s = float(clust.secondary_centroid @ entry["s_centroid"])
                if cos_p < 0.56 or cos_s < 0.48:
                    continue
                if clust.anime_char_centroid is not None and entry.get("ac_centroid") is not None:
                    cos_ac = float(clust.anime_char_centroid @ entry["ac_centroid"])
                    sim = 0.55 * cos_p + 0.30 * cos_s + 0.15 * cos_ac
                else:
                    sim = 0.65 * cos_p + 0.35 * cos_s
                if sim >= 0.62:
                    pairs.append((sim, c_idx, g_idx))

        pairs.sort(key=lambda item: item[0], reverse=True)
        matched_c: set[int] = set()
        matched_g: set[int] = set()
        for _sim, c_idx, g_idx in pairs:
            if c_idx in matched_c or g_idx in matched_g:
                continue
            matched_c.add(c_idx)
            matched_g.add(g_idx)
            clust = majors[c_idx]
            entry = gallery[g_idx]
            clust.speaker_label = entry["speaker_label"]
            old_w = max(0.5, float(entry.get("total_seconds", 1.0)))
            new_w = max(0.5, float(clust.total_speech_seconds))
            entry["p_centroid"] = _l2_normalize(entry["p_centroid"] * old_w + clust.primary_centroid * new_w)
            entry["s_centroid"] = _l2_normalize(entry["s_centroid"] * old_w + clust.secondary_centroid * new_w)
            if entry.get("ac_centroid") is not None and clust.anime_char_centroid is not None:
                entry["ac_centroid"] = _l2_normalize(entry["ac_centroid"] * old_w + clust.anime_char_centroid * new_w)
            elif clust.anime_char_centroid is not None:
                entry["ac_centroid"] = clust.anime_char_centroid
            entry["total_seconds"] = old_w + new_w

        for c_idx, clust in enumerate(majors):
            if c_idx in matched_c:
                continue
            label = f"speaker_{next_id:02d}"
            next_id += 1
            clust.speaker_label = label
            gallery.append(
                {
                    "speaker_label": label,
                    "p_centroid": clust.primary_centroid,
                    "s_centroid": clust.secondary_centroid,
                    "ac_centroid": clust.anime_char_centroid,
                    "total_seconds": float(clust.total_speech_seconds),
                }
            )
        return next_id

    def _prepare_shared_reference_clips(
        self,
        role_specs: Sequence[common.TargetRoleSpec],
        negative_groups: Sequence[Sequence[Path]],
        shared_root: Path,
        vad_tools: common.FunASRTools,
        progress: common.ProgressCallback,
    ) -> tuple[dict[str, tuple[list[Path], list[Path]]], list[list[Path]], list[list[Path]]]:
        """Normalize, UVR-separate, and VAD all target + exclusion refs ONCE per batch."""
        role_paths = {
            "normalized_refs": shared_root / "targets_norm",
            "reference_stems": shared_root / "targets_stems",
            "reference_clips": shared_root / "targets_clips",
            "raw_reference_clips": shared_root / "targets_raw_clips",
            "negative_refs": shared_root / "excl_norm",
            "negative_stems": shared_root / "excl_stems",
            "negative_clips": shared_root / "excl_clips",
            "raw_negative_clips": shared_root / "excl_raw_clips",
        }
        separation_items: list[tuple[Path, Path]] = []
        role_meta: dict[str, tuple[list[Path], list[float], list[Path]]] = {}

        for role in role_specs:
            rdir = {
                "normalized_refs": role_paths["normalized_refs"] / role.name,
                "reference_stems": role_paths["reference_stems"] / role.name,
                "reference_clips": role_paths["reference_clips"] / role.name,
                "raw_reference_clips": role_paths["raw_reference_clips"] / role.name,
            }
            rdir["reference_stems"].mkdir(parents=True, exist_ok=True)
            norm_refs, durs, precleaned = self._prepare_references(list(role.references), rdir, progress)
            stems: list[Path] = []
            for idx, npath in enumerate(norm_refs, start=1):
                sp = rdir["reference_stems"] / f"reference_{idx:03d}_vocals.wav"
                if precleaned[idx - 1]:
                    common.shutil.copyfile(npath, sp)
                else:
                    separation_items.append((npath, sp))
                stems.append(sp)
            role_meta[role.name] = (norm_refs, durs, stems)

        norm_neg_groups, neg_dur_groups = self._prepare_negative_references(
            [list(g) for g in negative_groups], role_paths, progress
        )
        neg_stems: list[list[Path]] = []
        for g_idx, grp in enumerate(norm_neg_groups, start=1):
            g_stems: list[Path] = []
            g_dir = role_paths["negative_stems"] / f"role_{g_idx:03d}"
            g_dir.mkdir(parents=True, exist_ok=True)
            for r_idx, npath in enumerate(grp, start=1):
                sp = g_dir / f"reference_{r_idx:03d}_vocals.wav"
                if (g_idx, r_idx) in getattr(self, "_negative_reference_precleaned", ()):
                    common.shutil.copyfile(npath, sp)
                else:
                    separation_items.append((npath, sp))
                g_stems.append(sp)
            neg_stems.append(g_stems)

        if separation_items:
            from .s02_separation import SeparationInput, SeparationStage
            SeparationStage().run(
                SeparationInput(
                    separation_items,
                    self.device,
                    lambda value, message: progress(0.05 + 0.08 * value, f"参考音频分离：{message}"),
                )
            )

        all_ref_stems: list[Path] = []
        for role in role_specs:
            _, durs, stems = role_meta[role.name]
            for sp, orig_dur in zip(stems, durs):
                common.trim_audio_in_place(sp, orig_dur)
            all_ref_stems.extend(stems)
        for durs, stems in zip(neg_dur_groups, neg_stems):
            for sp, orig_dur in zip(stems, durs):
                common.trim_audio_in_place(sp, orig_dur)
            all_ref_stems.extend(stems)

        vad_map = (
            vad_tools.vad_many(all_ref_stems, progress=lambda v, m: progress(0.13 + 0.03 * v, m))
            if all_ref_stems else {}
        )

        role_clips: dict[str, tuple[list[Path], list[Path]]] = {}
        for role in role_specs:
            norm_refs, _durs, stems = role_meta[role.name]
            c_dir = role_paths["reference_clips"] / role.name
            rc_dir = role_paths["raw_reference_clips"] / role.name
            clips = self._make_reference_clips(stems, vad_map, {"reference_clips": c_dir}, output_dir=c_dir)
            raw_vad = {rp: list(vad_map.get(sp, [])) for rp, sp in zip(norm_refs, stems)}
            raw_clips = self._make_reference_clips(norm_refs, raw_vad, {"reference_clips": rc_dir}, output_dir=rc_dir)
            role_clips[role.name] = (clips, raw_clips)

        neg_clips: list[list[Path]] = []
        raw_neg_clips: list[list[Path]] = []
        for g_idx, (raw_grp, stem_grp) in enumerate(zip(norm_neg_groups, neg_stems), start=1):
            nc_dir = role_paths["negative_clips"] / f"role_{g_idx:03d}"
            rnc_dir = role_paths["raw_negative_clips"] / f"role_{g_idx:03d}"
            neg_clips.append(
                self._make_reference_clips(stem_grp, vad_map, {"reference_clips": nc_dir}, output_dir=nc_dir, prefix="negative")
            )
            raw_g_vad = {rp: list(vad_map.get(sp, [])) for rp, sp in zip(raw_grp, stem_grp)}
            raw_neg_clips.append(
                self._make_reference_clips(raw_grp, raw_g_vad, {"reference_clips": rnc_dir}, output_dir=rnc_dir, prefix="negative")
            )
        return role_clips, neg_clips, raw_neg_clips

    def run_multi_many(
        self,
        target_roles: Sequence[common.TargetRoleSpec | dict | tuple],
        targets: Iterable[str | Path],
        negative_references: Iterable[Iterable[str | Path]] | None = None,
        progress: common.ProgressCallback | None = None,
        subtitles: dict[str | Path, str | Path] | None = None,
        *,
        export_all_speakers: bool = False,
        resume_batch_dir: str | Path | None = None,
        audio_tracks: dict[str | Path, int] | None = None,
        on_episode_complete=None,
    ) -> common.BatchPipelineResult:
        """Unified 0 / 1 / N character single-pass extraction + optional remaining-speaker export."""
        import gc
        from contextlib import ExitStack
        from ..config import UVR_MODEL
        from ..nextgen import bootstrap_bank
        from ..nextgen.embedding_cache import file_digest
        from ..stages.export_timeline import attach_transcripts
        from ..stages.s04_features import FrameFeatureStage
        from ..training_context import save_training_context

        progress = progress or common._noop_progress
        role_specs = _unique_role_specs(target_roles)
        effective_export_all = bool(export_all_speakers or len(role_specs) == 0)
        mode = (
            "zero_ref" if len(role_specs) == 0
            else ("target_plus_all" if effective_export_all else "multi_target")
        )
        negative_groups = [
            [Path(p) for p in grp if p]
            for grp in (negative_references or [])
        ]
        negative_groups = [grp for grp in negative_groups if grp]
        target_paths = [Path(p) for p in targets if p]
        if not target_paths:
            raise ValueError("请至少提供一段待提取音频")
        missing = [str(p) for p in target_paths if not p.exists()]
        if missing:
            raise FileNotFoundError("待提取音频不存在：" + "，".join(missing))

        subtitle_paths = common.validate_subtitle_bindings(target_paths, subtitles)
        audio_track_map: dict[Path, int] = {
            Path(k).resolve(): int(v)
            for k, v in (audio_tracks or {}).items()
            if k is not None and v is not None
        }

        resuming = False
        completed_indexes: list[int] = []
        if resume_batch_dir is not None:
            batch_dir = Path(resume_batch_dir).resolve()
            batch_id = batch_dir.name
            batch_dir.mkdir(parents=True, exist_ok=True)
            state_path = batch_dir / "batch_state.json"
            if state_path.is_file():
                try:
                    saved = json.loads(state_path.read_text(encoding="utf-8"))
                    completed_indexes = [int(i) for i in (saved.get("completed_indexes") or ())]
                    resuming = bool(completed_indexes)
                except (OSError, ValueError):
                    completed_indexes = []
        else:
            batch_id = common.time.strftime("%Y%m%d_%H%M%S") + "_batch_" + common.uuid.uuid4().hex[:6]
            batch_dir = common.OUTPUT_ROOT / batch_id
            batch_dir.mkdir(parents=True, exist_ok=False)

        manifest_path = batch_dir / "batch_manifest.json"
        csv_path = batch_dir / "batch_manifest.csv"
        transcript_path = batch_dir / "batch_transcript.srt"
        state_path = batch_dir / "batch_state.json"
        gallery_npz = batch_dir / "_discovered_gallery.npz"
        gallery_json = batch_dir / "_discovered_gallery.json"
        shared_refs_root = common.WORK_ROOT / f"{batch_id}_shared_refs"
        shared_masters_root = batch_dir / "_masters_ep"

        cross_banks: dict[str, list[bootstrap_bank.BootstrapVector]] = {}
        for role in role_specs:
            cb_path = batch_dir / f"_cross_bank_{role.name}.npz"
            if self.options.cluster_cross_episode_pool and cb_path.is_file():
                try:
                    _, vecs = bootstrap_bank.load(cb_path)
                    cross_banks[role.name] = list(vecs)
                except (OSError, ValueError):
                    cross_banks[role.name] = []
            else:
                cross_banks[role.name] = []

        gallery, next_spk_id = _load_gallery(gallery_npz, gallery_json)

        # Resume previously stored records/summaries if resuming an interrupted batch.
        all_episode_results: list[common.PipelineResult] = []
        all_manifest_records: list[dict] = []
        all_target_summaries: list[dict] = []
        speaker_stats: dict[str, dict] = {}
        if resuming and manifest_path.is_file():
            try:
                old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                for row in old_manifest.get("sentences") or ():
                    if isinstance(row, dict):
                        all_manifest_records.append(row)
                for ts in old_manifest.get("targets") or ():
                    if isinstance(ts, dict):
                        all_target_summaries.append(ts)
                for sp in old_manifest.get("speakers") or ():
                    if isinstance(sp, dict) and sp.get("speaker_label"):
                        speaker_stats[str(sp["speaker_label"])] = sp
            except (OSError, ValueError):
                all_manifest_records.clear()
                all_target_summaries.clear()
                speaker_stats.clear()

        def _atomic_write_text(dest: Path, text: str, encoding: str = "utf-8") -> None:
            tmp = dest.with_name(dest.name + ".tmp")
            tmp.write_text(text, encoding=encoding)
            os.replace(tmp, dest)

        def _write_snapshot(status: str, done_idxs: list[int]) -> None:
            accepted_recs = [r for r in all_manifest_records if r.get("accepted")]
            srt_parts = [
                f"{idx}\n{common._srt_time(float(r.get('start', 0.0)))} --> {common._srt_time(float(r.get('end', 0.0)))}\n"
                f"[{r.get('speaker_label', '')} | {r.get('target', '')}] {r.get('text') or r.get('whisper_text') or ''}\n"
                for idx, r in enumerate(accepted_recs, start=1)
            ]
            speakers_list = sorted(
                speaker_stats.values(),
                key=lambda s: (
                    0 if s.get("kind") == "target" else (2 if s.get("kind") == "minor" else 1),
                    -float(s.get("total_duration", 0.0)),
                    str(s.get("speaker_label", "")),
                ),
            )
            _atomic_write_text(
                manifest_path,
                json.dumps(
                    {
                        "batch_id": batch_id,
                        "mode": mode,
                        "export_all_speakers": effective_export_all,
                        "target_count": len(target_paths),
                        "accepted_count": len(accepted_recs),
                        "remaining_count": 0,
                        "rejected_count": len(all_manifest_records) - len(accepted_recs),
                        "options": common.asdict(self.options),
                        "speakers": speakers_list,
                        "targets": all_target_summaries,
                        "sentences": all_manifest_records,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
            )
            fields = [
                "speaker_label", "speaker_kind", "target", "audio_file", "text_file", "video_file",
                "text", "language", "start", "end", "speaker_score", "window_min_score",
                "window_p20_score", "speaker_vote_ratio", "window_vote_ratio",
                "speaker_threshold", "overlap_score", "singing_score",
                "quality_grade", "snr_db", "accepted", "reject_reason",
            ]
            csv_tmp = csv_path.with_name(csv_path.name + ".tmp")
            with csv_tmp.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = common.csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(all_manifest_records)
            os.replace(csv_tmp, csv_path)
            _atomic_write_text(transcript_path, "\n".join(srt_parts))
            _atomic_write_text(
                state_path,
                json.dumps(
                    {
                        "batch_id": batch_id,
                        "mode": mode,
                        "status": status,
                        "target_count": len(target_paths),
                        "completed_indexes": done_idxs,
                        "target_roles": [{"name": r.name, "references": [str(p) for p in r.references]} for r in role_specs],
                        "references": [str(p) for p in (role_specs[0].references if role_specs else ())],
                        "targets": [str(p) for p in target_paths],
                        "subtitles": {str(k): str(v) for k, v in subtitle_paths.items()},
                        "negative_groups": [[str(p) for p in grp] for grp in negative_groups],
                        "audio_tracks": {str(k): v for k, v in audio_track_map.items()},
                        "export_all_speakers": effective_export_all,
                        "options": common.asdict(self.options),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
            )

        vad_tools = common.FunASRTools(self.device)
        try:
            role_clips, neg_clips, raw_neg_clips = self._prepare_shared_reference_clips(
                role_specs, negative_groups, shared_refs_root, vad_tools, progress
            )
            target_count = len(target_paths)

            for target_index, target in enumerate(target_paths, start=1):
                if target_index in completed_indexes and resuming:
                    progress(target_index / target_count, f"断点恢复：跳过第 {target_index} 集 [{target.name}]")
                    continue

                ep_dir_name = f"{target_index:03d}_{common._safe_name(target.stem, 'target')}"
                ep_job_id = f"{batch_id}_{target_index:03d}"
                paths = self._job_paths(ep_job_id)
                paths["root"].mkdir(parents=True, exist_ok=True)
                prefix = f"目标文件 {target_index}/{target_count} [{target.name}]"

                def report_ep(value: float, message: str, *, _p: str = prefix) -> None:
                    overall = ((target_index - 1) + min(1.0, max(0.0, value))) / target_count
                    progress(overall, f"{_p} · {message}")

                audio_stream_index = audio_track_map.get(target.resolve())
                if audio_stream_index is None and target.suffix.lower() in {".mkv", ".mp4", ".m4v", ".mov", ".webm", ".avi", ".ts", ".m2ts"}:
                    stream_info = common.probe_media_streams(target)
                    audio_streams = stream_info.get("audio") or []
                    if len(audio_streams) > 1:
                        chosen = common.select_default_audio_stream(audio_streams)
                        if chosen is not None:
                            audio_stream_index = int(chosen["stream_index"])
                            report_ep(0.01, f"多音轨媒体：自动选择音轨 #{audio_stream_index}")

                subtitle = subtitle_paths.get(target.resolve())
                if subtitle is None:
                    discovered_sub = common.discover_subtitle_for_target(target)
                    if discovered_sub is not None:
                        subtitle = discovered_sub
                    elif target.suffix.lower() in {".mkv", ".mp4", ".m4v", ".mov", ".webm"}:
                        embedded_sub = common.extract_embedded_subtitle(target, paths["root"])
                        if embedded_sub is not None:
                            subtitle = embedded_sub

                guide_for_tracks = common.SubtitleGuide.load(Path(subtitle)) if subtitle else None
                self._subtitle_guide = guide_for_tracks
                self._pitch_guard = None
                self._pitch_span_cache = {}
                self._subtitle_join_guard = None
                self._speaker_change_points = ()
                self._candidate_cut_anchors = ()
                self._raw_vad_recovered = []
                self._raw_blocked_spans = ()
                self._stage_audit = {"schema_version": 1, "stages": {}}
                self._cluster_report = None
                singing_detector = None
                verifier = None
                feature_context = ExitStack()
                try:
                    source_sha = file_digest(target)
                    try:
                        uvr_model_sha256 = file_digest(UVR_MODEL)
                    except OSError:
                        uvr_model_sha256 = "missing_uvr_model"
                    cache_settings = {
                        "uvr_model_sha256": uvr_model_sha256,
                        "overlap_threshold": self.options.overlap_threshold,
                        "audio_stream_index": audio_stream_index,
                    }
                    cache_args = (
                        source_sha,
                        self.options.singing_threshold,
                        self.options.use_singing_detector,
                        self.options.use_overlap_detector,
                    )
                    cache_dir = common.media_cache_dir(*cache_args, **cache_settings)
                    persist_cache = os.environ.get("VOICE_EXTRACT_PERSIST_CACHE") == "1"
                    cache_hit = common.media_cache_hit(*cache_args, **cache_settings) if persist_cache else None
                    cache_data = common.load_media_cache(cache_hit) if cache_hit is not None else {}

                    pre_singing_spans: list[common.TimeSpan] = []
                    if cache_data:
                        target_duration = cache_data["target_duration"]
                        raw_original = cache_hit / "target_raw_16k.wav"
                        stem = cache_hit / "target_vocals.wav"
                        pre_singing_spans = [common.TimeSpan(*sp) for sp in cache_data["pre_singing_spans"]]
                    else:
                        if audio_stream_index is not None:
                            target_normalized = common.normalize_audio(
                                target, paths["normalized_target"], sample_rate=44100, stereo=True,
                                audio_stream_index=audio_stream_index,
                            )
                        else:
                            target_normalized = common.normalize_audio(
                                target, paths["normalized_target"], sample_rate=44100, stereo=True,
                            )
                        target_duration = common.probe_duration(target_normalized)
                        raw_original = common.normalize_audio(
                            target_normalized, paths["root"] / "target_raw_16k.wav",
                            sample_rate=16000, stereo=False,
                        )
                        target_for_separator = target_normalized
                        if self.options.use_singing_detector:
                            singing_detector = common.pooled_encoder(common.SingingDetector, self.device, common.PANNS_MODEL)
                            _, pre_singing_spans = singing_detector.clean_spans(
                                target_normalized,
                                [common.TimeSpan(0.0, target_duration)],
                                self.options.singing_threshold,
                                progress=lambda v, m: report_ep(0.10 + 0.04 * v, m),
                            )
                            if pre_singing_spans:
                                target_for_separator = common.mute_spans(
                                    target_normalized, paths["singing_removed_target"], pre_singing_spans
                                )
                        common.pad_for_separator(target_for_separator)
                        try:
                            from .s02_separation import SeparationInput, SeparationStage
                            separated = SeparationStage().run(
                                SeparationInput(
                                    [(target_for_separator, paths["stems"] / "target_vocals.wav")],
                                    self.device,
                                    lambda v, m: report_ep(0.14 + 0.22 * v, m),
                                )
                            )
                            stem = separated[0]
                            common.trim_audio_in_place(stem, target_duration)
                        except ValueError as exc:
                            if "有效信号" not in str(exc):
                                raise
                            stem = target_normalized

                    vad_inputs = [] if cache_data else [stem, raw_original]
                    vad_map = vad_tools.vad_many(vad_inputs, progress=lambda v, m: report_ep(0.36 + 0.06 * v, m)) if vad_inputs else {}
                    if cache_data:
                        vad_map[stem] = [common.TimeSpan(*sp) for sp in cache_data["initial_vad"]]
                        raw_target_vad = [common.TimeSpan(*sp) for sp in cache_data["raw_initial_vad"]]
                    else:
                        raw_target_vad = list(vad_map.get(raw_original, []))
                    initial_vad = list(vad_map.get(stem, []))
                    if guide_for_tracks is not None:
                        guide_for_tracks.calibrate(initial_vad)
                    combined_vad, raw_recovered = common.recover_raw_vad(initial_vad, raw_target_vad, pre_singing_spans)
                    vad_spans = list(combined_vad)
                    subtitle_track_enabled = bool(guide_for_tracks is not None and guide_for_tracks.aligned)
                    if not vad_spans and not subtitle_track_enabled:
                        all_target_summaries.append({"target": target.name, "accepted_count": 0, "rejected_count": 0})
                        completed_indexes.append(target_index)
                        _write_snapshot("running" if target_index < target_count else "finalizing", completed_indexes)
                        continue

                    detector_spans = [[s.start, s.end] for s in vad_spans]
                    reuse_evidence = bool(cache_data) and cache_data["detector_spans"] == detector_spans
                    if self.options.use_singing_detector and not reuse_evidence and singing_detector is None:
                        singing_detector = common.pooled_encoder(common.SingingDetector, self.device, common.PANNS_MODEL)
                    overlap_detector = (
                        common.pooled_encoder(common.OverlapDetector, self.device, common.OVERLAP_MODEL)
                        if self.options.use_overlap_detector and not reuse_evidence else None
                    )
                    verifier = common.DualSpeakerVerifier(
                        self.device,
                        status=lambda m: report_ep(0.45, m),
                        cache_enabled=self.options.cluster_embedding_cache,
                    )

                    target_waveform = common.load_mono(stem, 16000)
                    raw_target_waveform = common.load_mono(raw_original, 16000)
                    if abs(raw_target_waveform.numel() - target_waveform.numel()) <= 1600:
                        if raw_target_waveform.numel() < target_waveform.numel():
                            raw_target_waveform = common.torch.nn.functional.pad(
                                raw_target_waveform, (0, target_waveform.numel() - raw_target_waveform.numel())
                            )
                        elif raw_target_waveform.numel() > target_waveform.numel():
                            raw_target_waveform = raw_target_waveform[: target_waveform.numel()]
                    self._raw_target_waveform = raw_target_waveform
                    self._episode_waveform = target_waveform

                    feature_buses = feature_context.enter_context(
                        FrameFeatureStage().run((target_waveform, raw_target_waveform))
                    )
                    clean_atomic_spans = list(vad_spans)
                    blocked_join_spans: list[common.TimeSpan] = []
                    residual_singing: list[common.TimeSpan] = []
                    singing_blocks: list[common.TimeSpan] = []
                    base_rejected: list[common.CandidateSentence] = []
                    ran_track1_singing = False
                    if self.options.use_singing_detector:
                        ran_track1_singing = True
                        if reuse_evidence:
                            residual_singing = [common.TimeSpan(*sp) for sp in cache_data["residual_singing"]]
                        else:
                            _, residual_singing = singing_detector.clean_spans(
                                stem, clean_atomic_spans, self.options.singing_threshold,
                                progress=lambda v, m: report_ep(0.46 + 0.03 * v, m),
                            )
                        clean_atomic_spans, singing_blocks = self._partition_tainted_spans(
                            clean_atomic_spans, [*pre_singing_spans, *residual_singing],
                            minimum_overlap_seconds=0.20, minimum_fraction=0.15, waveform=target_waveform,
                        )
                        blocked_join_spans.extend(singing_blocks)
                        base_rejected.extend(
                            common.CandidateSentence(s.start, s.end, "", reject_reason="检测到有人唱歌", singing_score=self.options.singing_threshold)
                            for s in singing_blocks
                        )

                    overlap_evidence: list[common.TimeSpan] = []
                    overlap_blocks: list[common.TimeSpan] = []
                    ran_track1_overlap = False
                    if clean_atomic_spans and self.options.use_overlap_detector:
                        ran_track1_overlap = True
                        if reuse_evidence:
                            overlap_evidence = [common.TimeSpan(*sp) for sp in cache_data["overlap_evidence"]]
                        else:
                            _, overlap_evidence = overlap_detector.clean_spans(
                                stem, vad_spans, self.options.overlap_threshold, padding=0.0,
                                progress=lambda v, m: report_ep(0.49 + 0.03 * v, m), waveform=target_waveform,
                            )
                        clean_atomic_spans, overlap_blocks = self._partition_tainted_spans(
                            clean_atomic_spans, overlap_evidence,
                            minimum_overlap_seconds=0.08, minimum_fraction=0.04, waveform=target_waveform,
                        )
                        blocked_join_spans.extend(overlap_blocks)
                        base_rejected.extend(
                            common.CandidateSentence(s.start, s.end, "", reject_reason="检测到多人同时发声", overlap_score=self.options.overlap_threshold)
                            for s in overlap_blocks
                        )

                    if persist_cache and not cache_data and common._cache_waveforms_ready(stem, raw_original):
                        common.save_media_cache(cache_dir, source_sha, stem, raw_original, {
                            "target_duration": target_duration,
                            "detector_spans": detector_spans,
                            "initial_vad": [[s.start, s.end] for s in initial_vad],
                            "raw_initial_vad": [[s.start, s.end] for s in raw_target_vad],
                            "pre_singing_spans": [[s.start, s.end] for s in pre_singing_spans],
                            "residual_singing": [[s.start, s.end] for s in residual_singing],
                            "singing_blocks": [[s.start, s.end] for s in singing_blocks],
                            "overlap_evidence": [[s.start, s.end] for s in overlap_evidence],
                            "overlap_blocks": [[s.start, s.end] for s in overlap_blocks],
                        })

                    base_raw_blocked = tuple([
                        *blocked_join_spans,
                        *(common.TimeSpan(max(0.0, s.start - 0.03), s.end + 0.03)
                          for s in [*pre_singing_spans, *residual_singing, *overlap_evidence]),
                    ])
                    self._raw_blocked_spans = base_raw_blocked
                    self._raw_vad_recovered = [
                        common.TimeSpan(max(r.start, c.start), min(r.end, c.end))
                        for r in raw_recovered for c in clean_atomic_spans
                        if min(r.end, c.end) - max(r.start, c.start) >= common.MIN_TARGET_SECONDS - 1e-9
                    ]

                    precomputed_cue_spans = None
                    precomputed_cue_audit = None
                    track2_extra_singing = None
                    track2_extra_overlap = None
                    if subtitle_track_enabled:
                        from .dual_track import _uncovered_spans, cue_units
                        precomputed_cue_audit = {}
                        precomputed_cue_spans = cue_units(
                            guide_for_tracks, target_waveform, vad_tools=vad_tools,
                            acoustic_vad=vad_spans, audit=precomputed_cue_audit,
                        )
                        uncovered_cues = _uncovered_spans(precomputed_cue_spans, vad_spans)
                        if uncovered_cues:
                            if self.options.use_singing_detector and not reuse_evidence and singing_detector is not None:
                                _, track2_extra_singing = singing_detector.clean_spans(stem, uncovered_cues, self.options.singing_threshold)
                            if self.options.use_overlap_detector and not reuse_evidence and overlap_detector is not None:
                                _, track2_extra_overlap = overlap_detector.clean_spans(stem, uncovered_cues, self.options.overlap_threshold, padding=0.0, waveform=target_waveform)
                        elif not reuse_evidence:
                            track2_extra_singing = [] if self.options.use_singing_detector else None
                            track2_extra_overlap = [] if self.options.use_overlap_detector else None

                    common.MODEL_POOL.evict_all_gpu()
                    shot_cuts: list[float] = []
                    if self.options.use_shot_boundaries:
                        from ..shot_boundaries import shot_cut_proposals
                        try:
                            shot_cuts = shot_cut_proposals(target, source_sha)
                        except Exception:
                            shot_cuts = []

                    # Ensure primary/secondary + build global hard exclusion bank ONCE.
                    first_clips = role_clips[role_specs[0].name][0] if role_specs else []
                    first_raw_clips = role_clips[role_specs[0].name][1] if role_specs else []
                    base_profile = (
                        verifier.build_channel_profile(first_clips, first_raw_clips, self.options.speaker_threshold)
                        if role_specs else None
                    )
                    exclusion_bank = self._build_global_exclusion_bank(verifier, neg_clips)

                    if not role_specs and subtitle_track_enabled:
                        self._subtitle_guide = guide_for_tracks
                    clean_joined = self._merge_short_silence_same_speaker(
                        clean_atomic_spans, verifier, base_profile, target_waveform,
                        progress=lambda v, m: report_ep(0.53 + 0.01 * v, m),
                        maximum_silence_seconds=self.options.silence_split_seconds,
                        forbidden_joins=base_raw_blocked,
                    )
                    self._candidate_cut_anchors = tuple(sorted(shot_cuts))
                    single_speaker_parts = self._split_micro_window_changes(
                        clean_joined, verifier, base_profile, target_waveform,
                        progress=lambda v, m: report_ep(0.54 + 0.02 * v, m),
                    )
                    shared_change_points = tuple(self._speaker_change_points)
                    base_cut_anchors = tuple(sorted(set(shot_cuts) | set(shared_change_points)))

                    # Episode-long shared cache dict preserved across all roles + discovery.
                    self._episode_shared_caches = {}
                    named_outputs: dict[str, tuple[list[common.CandidateSentence], list[common.CandidateSentence]]] = {}
                    named_claimed_spans: list[common.TimeSpan] = []

                    try:
                        # ── Pass 1: Named Target Characters (1 or N) ──
                        if role_specs:
                            from .dual_track import run_tracks
                            from .s05_identity import IdentityInput

                            for role_idx, role in enumerate(role_specs):
                                report_ep(0.56 + 0.16 * role_idx / len(role_specs), f"识别角色 [{role.name}]")
                                r_clips, r_raw_clips = role_clips[role.name]
                                if role_idx == 0 and base_profile is not None:
                                    r_profile = base_profile
                                else:
                                    r_profile = verifier.build_channel_profile(
                                        r_clips, r_raw_clips, self.options.speaker_threshold
                                    )
                                # Mutual exclusions: every other named target + all global exclusions.
                                mutual_neg_clips = [
                                    *(role_clips[other.name][0] for j, other in enumerate(role_specs) if j != role_idx),
                                    *neg_clips,
                                ]
                                mutual_raw_neg_clips = [
                                    *(role_clips[other.name][1] for j, other in enumerate(role_specs) if j != role_idx),
                                    *raw_neg_clips,
                                ]
                                r_exclusions = (
                                    verifier.build_channel_exclusion_profiles(
                                        mutual_neg_clips, r_profile, raw_reference_groups=mutual_raw_neg_clips
                                    )
                                    if mutual_neg_clips else []
                                )
                                self._reference_audio_paths = list(r_clips)
                                self._reference_sha256 = sorted(file_digest(p) for p in role.references)
                                self._invalidate_changed_tail_scorer()
                                self._tail_scorer_cache = None
                                self._local_score_cache = None
                                self._local_identity_reject_threshold = None
                                self._pitch_guard = common.PitchRegisterGuard(r_clips)
                                self._pitch_span_cache = {}
                                if self._subtitle_join_guard is not None:
                                    self._subtitle_join_guard.close()
                                self._subtitle_join_guard = common.SubtitleJoinGuard(
                                    common.ASSET_ROOT / "models", r_clips, r_raw_clips
                                )
                                self._raw_blocked_spans = base_raw_blocked
                                self._speaker_change_points = shared_change_points
                                self._candidate_cut_anchors = base_cut_anchors
                                self._subtitle_guide = guide_for_tracks
                                self._stage_audit = {
                                    "schema_version": 1,
                                    "stages": {},
                                    "sentence_first": {
                                        "natural_sentences": len(clean_joined),
                                        "cut_anchors": list(base_cut_anchors),
                                        "confirmed_change_points": list(shared_change_points),
                                        "anchors_split_preverification": False,
                                    },
                                }
                                self._cluster_report = None
                                self._active_cross_bank = tuple(cross_banks[role.name]) if self.options.cluster_cross_episode_pool else ()
                                self._last_episode_cross_vectors = ()

                                role_rejected = list(base_rejected)
                                id_res = run_tracks(
                                    IdentityInput(
                                        self, target_waveform, list(single_speaker_parts), vad_spans, verifier,
                                        r_profile, r_exclusions, role_rejected, stem, r_clips,
                                        mutual_neg_clips, target, source_sha, f"{ep_job_id}_{role.name}", report_ep,
                                    ),
                                    guide_for_tracks,
                                    pre_singing_spans,
                                    vad_tools=vad_tools,
                                    track1_singing=residual_singing if ran_track1_singing else None,
                                    track1_overlap=overlap_evidence if ran_track1_overlap else None,
                                    precomputed_cue_spans=precomputed_cue_spans,
                                    precomputed_cue_audit=precomputed_cue_audit,
                                    track2_extra_singing=track2_extra_singing,
                                    track2_extra_overlap=track2_extra_overlap,
                                    preserve_shared_caches=True,
                                )
                                role_accepted = list(id_res.accepted)
                                if self.options.user_excluded_spans:
                                    excl_spans = [common.TimeSpan(*sp) for sp in self.options.user_excluded_spans]
                                    kept = []
                                    for cand in role_accepted:
                                        if any(min(cand.end, b.end) > max(cand.start, b.start) for b in excl_spans):
                                            cand.accepted = False
                                            cand.reject_reason = "用户标记为非目标区间"
                                            role_rejected.append(cand)
                                        else:
                                            kept.append(cand)
                                    role_accepted = kept
                                named_outputs[role.name] = (role_accepted, role_rejected)
                                if self.options.cluster_cross_episode_pool:
                                    new_vec = getattr(self, "_last_episode_cross_vectors", ()) or ()
                                    if new_vec:
                                        cross_banks[role.name] = bootstrap_bank.deduplicate(
                                            [*cross_banks[role.name], *new_vec], max_items=128
                                        )
                                        try:
                                            bootstrap_bank.save(
                                                batch_dir / f"_cross_bank_{role.name}.npz",
                                                cross_banks[role.name],
                                                source_ids=[v.source_sha256 for v in cross_banks[role.name]],
                                            )
                                        except (OSError, ValueError):
                                            pass

                            # Cross-target overlap arbitration (N >= 2): resolve overlaps by higher speaker_score.
                            if len(role_specs) >= 2:
                                role_names = [r.name for r in role_specs]
                                for i in range(len(role_names)):
                                    acc_a, rej_a = named_outputs[role_names[i]]
                                    for j in range(i + 1, len(role_names)):
                                        acc_b, rej_b = named_outputs[role_names[j]]
                                        drop_a: set[int] = set()
                                        drop_b: set[int] = set()
                                        for ia, ca in enumerate(acc_a):
                                            if ia in drop_a:
                                                continue
                                            for ib, cb in enumerate(acc_b):
                                                if ib in drop_b:
                                                    continue
                                                ov = min(ca.end, cb.end) - max(ca.start, cb.start)
                                                min_dur = max(1e-6, min(ca.duration, cb.duration))
                                                if ov > 0.0 and (ov / min_dur) >= 0.50:
                                                    if float(ca.speaker_score) >= float(cb.speaker_score):
                                                        drop_b.add(ib)
                                                        cb.accepted = False
                                                        cb.reject_reason = f"归属更高分目标角色（{role_names[i]}）"
                                                        rej_b.append(cb)
                                                    else:
                                                        drop_a.add(ia)
                                                        ca.accepted = False
                                                        ca.reject_reason = f"归属更高分目标角色（{role_names[j]}）"
                                                        rej_a.append(ca)
                                                        break
                                        if drop_a:
                                            acc_a[:] = [c for idx, c in enumerate(acc_a) if idx not in drop_a]
                                        if drop_b:
                                            acc_b[:] = [c for idx, c in enumerate(acc_b) if idx not in drop_b]

                            for role in role_specs:
                                for cand in named_outputs[role.name][0]:
                                    named_claimed_spans.append(common.TimeSpan(cand.start, cand.end))

                        # ── Pass 2: Remaining / Zero-Ref Discovery (with Global Hard Exclusions) ──
                        discovered_clusters: list[_DiscoveredSpeakerCluster] = []
                        discovery_rejected: list[common.CandidateSentence] = []
                        if effective_export_all:
                            report_ep(0.74, "无监督发现其余人物并执行全局硬排除")
                            pool_spans = list(single_speaker_parts)
                            if self.options.user_excluded_spans:
                                u_excl = [common.TimeSpan(*sp) for sp in self.options.user_excluded_spans]
                                pool_spans = [
                                    sp for sp in pool_spans
                                    if not any(min(sp.end, b.end) > max(sp.start, b.start) for b in u_excl)
                                ]
                            remaining_pool = self._subtract_claimed_spans(
                                pool_spans, named_claimed_spans, self.options.min_output_seconds
                            )
                            remaining_pool = self._prepare_discovery_pool_spans(
                                remaining_pool, target_waveform, verifier, guide_for_tracks, discovery_rejected,
                                min_output_seconds=self.options.min_output_seconds,
                            )
                            discovered_clusters = self._discover_remaining_speakers(
                                remaining_pool,
                                target_waveform,
                                verifier,
                                self._episode_shared_caches,
                                exclusion_bank,
                                discovery_rejected,
                                min_output_seconds=self.options.min_output_seconds,
                            )
                            next_spk_id = self._link_discovered_speakers_across_episodes(
                                discovered_clusters, gallery, next_spk_id
                            )
                            try:
                                _save_gallery(gallery_npz, gallery_json, gallery, next_spk_id)
                            except (OSError, ValueError):
                                pass
                    finally:
                        shared = getattr(self, "_episode_shared_caches", None)
                        if isinstance(shared, dict):
                            vt_grid = shared.pop("vt_grid", None)
                            if vt_grid is not None and hasattr(vt_grid, "clear"):
                                vt_grid.clear()
                            shared.clear()
                        self._episode_shared_caches = None

                    # Release frame buses before Whisper STT to bound RAM.
                    feature_context.close()
                    del feature_buses
                    common.MODEL_POOL.evict_all_gpu()
                    gc.collect()

                    # ── Pass 3: Single Batched Whisper STT on ALL Exported Clips ──
                    speaker_bundles: list[dict] = []
                    for role in role_specs:
                        acc, rej = named_outputs[role.name]
                        for c in acc:
                            c.diagnostics["speaker_label"] = role.name
                            c.diagnostics["speaker_kind"] = "target"
                        speaker_bundles.append(
                            {
                                "speaker_label": role.name,
                                "kind": "target",
                                "root_rel": Path(role.name) / ep_dir_name,
                                "accepted": acc,
                                "rejected": rej,
                                "role_refs": role.references,
                                "seed_indices": (),
                            }
                        )

                    other_prefix = Path("其他人物") if role_specs else Path(".")
                    for clust in discovered_clusters:
                        c_acc: list[common.CandidateSentence] = []
                        for sp, sc in zip(clust.spans, clust.member_scores):
                            cand = common.CandidateSentence(
                                sp.start,
                                sp.end,
                                "",
                                speaker_score=float(sc),
                                window_min_score=float(sc),
                                window_p20_score=float(sc),
                                speaker_vote_ratio=1.0,
                                window_vote_ratio=1.0,
                                speaker_threshold=0.0,
                                accepted=True,
                                diagnostics={
                                    "speaker_label": clust.speaker_label,
                                    "speaker_kind": "minor" if clust.is_minor else "discovered",
                                    "cluster_id": clust.cluster_id,
                                },
                            )
                            c_acc.append(cand)
                        speaker_bundles.append(
                            {
                                "speaker_label": clust.speaker_label,
                                "kind": "minor" if clust.is_minor else "discovered",
                                "root_rel": (other_prefix / clust.speaker_label / ep_dir_name),
                                "accepted": c_acc,
                                "rejected": [],
                                "role_refs": (),
                                "seed_indices": clust.seed_indexes,
                            }
                        )

                    all_stt_candidates = [c for bundle in speaker_bundles for c in bundle["accepted"]]
                    if all_stt_candidates:
                        report_ep(0.78, f"批量 Whisper 转写：共 {len(all_stt_candidates)} 句（全部人物一次完成）")
                        fragments = common.WhisperSegmenter(self.device).transcribe_spans(
                            stem,
                            [common.TimeSpan(c.start, c.end) for c in all_stt_candidates],
                            progress=lambda v, m: report_ep(0.78 + 0.14 * v, m),
                            waveform=target_waveform,
                        )
                        attach_transcripts(all_stt_candidates, fragments)

                    # ── Pass 4: Shared-Master In-Memory Parallel Export ──
                    from ..audio_mastering import prepare_masters
                    ep_master_dir = shared_masters_root / ep_dir_name
                    shared_master_paths = prepare_masters(
                        stem,
                        target,
                        ep_master_dir,
                        self.options.export_sample_rate,
                        preserve_stem=bool(self.options.cleanup_work or self.options.export_sample_rate > 16000 or effective_export_all or len(role_specs) > 1),
                    )
                    preloaded_stem = None
                    if len(all_stt_candidates) >= 4 and Path(shared_master_paths[0]).is_file():
                        try:
                            import soundfile as sf
                            s_wave, s_sr = sf.read(str(shared_master_paths[0]), dtype="float32", always_2d=True)
                            preloaded_stem = (s_wave, int(s_sr))
                        except Exception:
                            preloaded_stem = None

                    ep_rows_for_ui: list[dict[str, object]] = []
                    ep_accepted_total = 0
                    ep_rejected_total = 0
                    for bundle in speaker_bundles:
                        spk_label = bundle["speaker_label"]
                        spk_kind = bundle["kind"]
                        dest_rel = Path(bundle["root_rel"])
                        dest_dir = (batch_dir / dest_rel).resolve()
                        dest_dir.mkdir(parents=True, exist_ok=True)
                        acc = bundle["accepted"]
                        rej = bundle["rejected"]
                        if not acc and not rej:
                            continue
                        if spk_kind == "target" and bundle["role_refs"]:
                            r_clips, _ = role_clips[spk_label]
                            save_training_context(dest_dir, target, r_clips, identity_references=bundle["role_refs"])
                        self._subtitle_guide = guide_for_tracks
                        manifest_f, srt_f, _ = self._write_outputs(
                            acc,
                            rej,
                            stem,
                            target.name,
                            {"output": dest_dir},
                            progress=lambda v, m: report_ep(0.92 + 0.06 * v, f"[{spk_label}] {m}"),
                            create_archive=False,
                            source_media=target,
                            audio_stream_index=audio_stream_index,
                            preloaded_stem=preloaded_stem,
                            shared_master_paths=shared_master_paths,
                            export_video_override=(spk_kind == "target" and self.options.export_video_clips),
                        )
                        rel_prefix = dest_rel.as_posix().lstrip("./")
                        stat = speaker_stats.setdefault(
                            spk_label,
                            {
                                "speaker_label": spk_label,
                                "kind": spk_kind,
                                "rel_dir": (Path(spk_label) if spk_kind == "target" else other_prefix / spk_label).as_posix().lstrip("./"),
                                "accepted_count": 0,
                                "total_duration": 0.0,
                                "top_seeds": [],
                            },
                        )
                        for idx_c, sent in enumerate(acc):
                            sent.diagnostics["target_name"] = target.name
                            if sent.audio_file:
                                sent.audio_file = f"{rel_prefix}/{sent.audio_file}".replace("\\", "/")
                            if sent.text_file:
                                sent.text_file = f"{rel_prefix}/{sent.text_file}".replace("\\", "/")
                            if sent.video_file:
                                sent.video_file = f"{rel_prefix}/{sent.video_file}".replace("\\", "/")
                            rec = common._manifest_record(sent)
                            rec["target"] = target.name
                            rec["speaker_label"] = spk_label
                            rec["speaker_kind"] = spk_kind
                            all_manifest_records.append(rec)
                            stat["accepted_count"] += 1
                            stat["total_duration"] = round(float(stat["total_duration"]) + sent.duration, 3)
                            if idx_c in bundle["seed_indices"] and len(stat["top_seeds"]) < 6:
                                stat["top_seeds"].append(
                                    {
                                        "episode": target.name,
                                        "audio_file": sent.audio_file,
                                        "text": sent.text or sent.whisper_text,
                                        "start": round(sent.start, 3),
                                        "end": round(sent.end, 3),
                                        "duration": round(sent.duration, 3),
                                    }
                                )
                            ep_rows_for_ui.append(
                                {
                                    "speaker_label": spk_label,
                                    "speaker_kind": spk_kind,
                                    "target": target.name,
                                    "text": sent.text or sent.whisper_text,
                                    "language": sent.language,
                                    "start": round(sent.start, 3),
                                    "end": round(sent.end, 3),
                                    "duration": round(sent.duration, 3),
                                    "speaker_score": round(sent.speaker_score, 4),
                                    "audio_file": str((batch_dir / sent.audio_file).resolve()) if sent.audio_file else "",
                                    "video_file": str((batch_dir / sent.video_file).resolve()) if sent.video_file else "",
                                }
                            )
                        for sent in rej:
                            rec = common._manifest_record(sent)
                            rec["target"] = target.name
                            rec["speaker_label"] = spk_label
                            rec["speaker_kind"] = spk_kind
                            all_manifest_records.append(rec)
                        ep_accepted_total += len(acc)
                        ep_rejected_total += len(rej)
                        all_episode_results.append(
                            common.PipelineResult(ep_job_id, dest_dir, batch_dir / f"{ep_job_id}.zip", acc, rej, manifest_f, srt_f)
                        )

                    for sent in discovery_rejected:
                        rec = common._manifest_record(sent)
                        rec["target"] = target.name
                        rec["speaker_label"] = "_excluded"
                        rec["speaker_kind"] = "excluded"
                        all_manifest_records.append(rec)
                        ep_rejected_total += 1

                    all_target_summaries.append(
                        {
                            "target": target.name,
                            "accepted_count": ep_accepted_total,
                            "rejected_count": ep_rejected_total,
                        }
                    )
                    completed_indexes.append(target_index)
                    _write_snapshot("running" if target_index < target_count else "finalizing", completed_indexes)
                    if on_episode_complete is not None:
                        on_episode_complete(
                            {
                                "batch_id": batch_id,
                                "output_dir": str(batch_dir),
                                "episode_index": target_index,
                                "target_count": target_count,
                                "target": target.name,
                                "accepted_count": ep_accepted_total,
                                "rejected_count": ep_rejected_total,
                                "rows": ep_rows_for_ui,
                            }
                        )
                    report_ep(1.0, f"文件完成，共保留 {ep_accepted_total} 句")
                finally:
                    if verifier is not None:
                        verifier.close()
                    feature_context.close()
                    self._episode_waveform = None
                    self._raw_target_waveform = None
                    if self._subtitle_join_guard is not None:
                        self._subtitle_join_guard.close()
                        self._subtitle_join_guard = None
                    self._pitch_guard = None
                    self._pitch_span_cache.clear()
                    self._subtitle_guide = None
                    if singing_detector is not None:
                        singing_detector.close()
                    common.MODEL_POOL.clear_task_state()
                    common.MODEL_POOL.evict_all_gpu()
                    gc.collect()
                    if self.options.cleanup_work:
                        common.shutil.rmtree(paths["root"], ignore_errors=True)

            _write_snapshot("completed", completed_indexes)
            archive_path = common.OUTPUT_ROOT / f"{batch_id}.zip"
            tmp_zip = archive_path.with_suffix(".zip.tmp")
            tmp_zip.unlink(missing_ok=True)
            with common.zipfile.ZipFile(tmp_zip, "w", compression=common.zipfile.ZIP_DEFLATED) as archive:
                for file in batch_dir.rglob("*"):
                    rel_parts = file.relative_to(batch_dir).parts
                    if (
                        file.is_file()
                        and file.suffix.lower() != ".zip"
                        and not file.name.startswith("_cross_bank")
                        and not file.name.startswith("_discovered_gallery")
                        and file.name != "batch_state.json"
                        and "_training" not in rel_parts
                        and "_masters" not in rel_parts
                        and "_masters_ep" not in rel_parts
                    ):
                        archive.write(file, file.relative_to(batch_dir))
            tmp_zip.replace(archive_path)
            speakers_sorted = tuple(
                sorted(
                    speaker_stats.values(),
                    key=lambda s: (
                        0 if s.get("kind") == "target" else (2 if s.get("kind") == "minor" else 1),
                        -float(s.get("total_duration", 0.0)),
                        str(s.get("speaker_label", "")),
                    ),
                )
            )
            progress(1.0, f"多人物批次完成：{len(speakers_sorted)} 个角色目录")
            return common.BatchPipelineResult(
                batch_id=batch_id,
                output_dir=batch_dir,
                archive_path=archive_path,
                results=all_episode_results,
                manifest_path=manifest_path,
                transcript_path=transcript_path,
                speakers=speakers_sorted,
                mode=mode,
            )
        finally:
            if self.options.cleanup_work:
                common.shutil.rmtree(shared_refs_root, ignore_errors=True)
