"""Single-pass multi-speaker, zero-reference discovery, and global hard exclusion engine."""
from __future__ import annotations

import heapq
import json
import os
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .. import pipeline_common as common
from ..audio import is_silent_waveform
from ..filters import protect_pre_uvr_dialogue
from ..media_cache import media_cache_dependencies
from ..vocal_separator import separator_cache_identity, separator_from_options
from . import discovery_clustering as discovery
from .discovery_clustering import _DiscoveryGroup
from .dual_track import _trim_cue_dead_silence_edges
from .identity_support import CrossEpisodeBank, guard_merged_selection, invalidate_exact_audio
from .runner import (
    attach_episode_transcripts, finalize_direct_transcripts, finish_episode, prepare_identity_models, remaining_sentences,
)
from .s01_media import cleanup_work, work_directory
from .s07_export import (
    BatchCheckpoint, _atomic_write_text, _check_directory, _sync_archive_transcripts, episode_directory,
    write_batch_archive,
)


def _batch_separator(options, use_vad):
    if options.use_diarization or not options.use_stt:
        return separator_from_options(options)
    # STT-only jobs opportunistically use an installed separator, never require one.
    if not use_vad:
        return None
    if options.vocal_separator_model == "uvr_hp2":
        return separator_from_options(options) if common.UVR_MODEL.is_file() else None
    try:
        spec = separator_from_options(options)
    except ValueError as exc:
        common.LOGGER.warning("仅转写任务跳过不可用的自定义人声分离模型：%s", exc)
        return None
    return spec if spec.model_path.is_file() else None


def _strict_zip(*sequences):
    """Check lengths up front for Python 3.9, which lacks zip's strict option."""
    if len({len(seq) for seq in sequences}) > 1:
        raise ValueError("zip() argument lengths do not match")
    return zip(*sequences)


def _energy_spans(waveform, pause):
    samples = waveform.detach().cpu().numpy().reshape(-1)
    if not len(samples):
        return []
    length = len(samples) // 320 * 320
    frames = samples[:length].reshape(-1, 320)
    power = np.einsum("ij,ij->i", frames, frames) / 320
    if length < len(samples):
        power = np.append(power, np.mean(np.square(samples[length:])))
    active = np.flatnonzero(power > max(1e-8, np.percentile(power, 95) * 1e-4))
    if not active.size:
        return []
    split = np.flatnonzero(np.diff(active) > max(10, round(pause / 0.02))) + 1
    return [common.TimeSpan(max(0., group[0] * 0.02 - 0.1), min(len(samples) / 16000, group[-1] * 0.02 + 0.12))
            for group in np.split(active, split)]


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
        device = raw_name.strip().split(".", 1)[0].rstrip()
        if any(common.re.fullmatch(r"con|prn|aux|nul|(?:com|lpt)[1-9]", name, common.re.I)
               for name in (device, base)):
            base = f"role_{base}"[:80]
        candidate = base
        suffix = 2
        while candidate.casefold() in used_names:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used_names.add(candidate.casefold())
        specs.append(common.TargetRoleSpec(name=candidate, references=refs))
    return specs


def _reverify_named_crop(pipeline, verifier, waveform, profile, exclusions, candidate, start, end):
    """Score the retained stem with its own role, independent of the last role's pitch guard."""
    threshold = max(pipeline.options.speaker_threshold, profile.primary.suggested_threshold)
    clip = waveform[round(start * 16000):round(end * 16000)]
    match = verifier.verify_waveform(clip, profile, threshold=threshold, duration=end - start)
    audit = verifier.exclusion_audit(match, profile, exclusions) if exclusions else {}
    previous_score = candidate.speaker_score
    pipeline._apply_speaker_match(candidate, match, profile, threshold)
    passed = bool(match.accepted and match.tier != "rejected" and match.secondary is not None
                  and np.isfinite([match.primary.score, match.secondary.score]).all()
                  and audit is not None and not audit.get("excluded_role_rejected"))
    candidate.diagnostics.update(audit or {})
    candidate.diagnostics.update(exact_audio_verified=passed, acoustic_identity_audit={
        "method": "cross_role_crop", "span": [start, end], "passed": passed,
        "authority": "dual", "exclusion_checked": audit is not None and bool(exclusions),
        "score_before_crop": previous_score, "score_after_crop": candidate.speaker_score,
    })
    return passed


def _resolve_named_overlaps(named_outputs, minimum, reverify=None):
    """A crop competes at its new score. The optional callback updates the candidate and returns acceptance."""
    ranked = [(name, c) for name, (accepted, *_) in named_outputs.items() for c in accepted]
    original = [(c.start, c.end) for _, c in ranked]

    def priority(index):
        name, candidate = ranked[index]
        return (-float(candidate.speaker_score), name.casefold(), candidate.start, candidate.end, index)

    # A cut may invert the original score order, so index conflicts in both directions.
    conflicts = defaultdict(list)
    active = []
    for i in sorted(range(len(ranked)), key=lambda index: ranked[index][1].start):
        name, candidate = ranked[i]
        active = [j for j in active if ranked[j][1].end > candidate.start]
        for j in active:
            if ranked[j][0] != name:
                conflicts[i].append(j)
                conflicts[j].append(i)
        active.append(i)

    pending = set(range(len(ranked)))
    queue = [priority(i) for i in pending]
    heapq.heapify(queue)
    pieces = [[span] for span in original]
    measured = original.copy()
    lost = defaultdict(list)
    while queue:
        entry = heapq.heappop(queue)
        j = entry[-1]
        if j not in pending or entry != priority(j):
            continue
        pending.remove(j)
        other_name, winner = ranked[j]
        for i in conflicts.get(j, ()):
            if i not in pending:
                continue
            name, candidate = ranked[i]
            first, last = original[i]
            overlap = min(last, winner.end) - max(first, winner.start)
            if overlap <= 0:
                continue
            if overlap >= 0.5 * (last - first) - 1e-9:
                reason = f"归属更高分目标角色（{other_name}）"
            else:
                # Keep both sides until all higher-ranked claims have been subtracted.
                pieces[i] = [
                    (left, right)
                    for a, b in pieces[i]
                    for left, right in ((a, min(b, winner.start)), (max(a, winner.end), b))
                    if left < right and right - left >= minimum - 1e-9
                ]
                kept = max(pieces[i], key=lambda p: (p[1] - p[0], -p[0]), default=())
                trim = candidate.diagnostics.setdefault("cross_role_overlap_trimmed", {
                    "from": [first, last], "conflicts": [],
                })
                trim["to"] = list(kept)
                trim["conflicts"].append({"speaker_label": other_name, "overlap_seconds": round(overlap, 6),
                                          "boundary_jitter": overlap < 0.05 - 1e-9})
                if kept == (candidate.start, candidate.end):
                    continue
                reason = "跨角色交叠裁剪后不足最短输出时长"
                if kept:
                    candidate.start, candidate.end = kept
                    invalidate_exact_audio(candidate)
                    for key in ("timeline_union", "timeline_selection"):
                        info = candidate.diagnostics.get(key)
                        if isinstance(info, dict):
                            candidate.diagnostics[key] = {**info, "span": list(kept)}
                    # Sub-50 ms boundary jitter still moves the WAV edge. Accumulate repeated shifts.
                    shift = sum(abs(x - y) for x, y in zip(kept, measured[i]))
                    if reverify is None or shift < 0.05 - 1e-9 or reverify(name, candidate, *kept):
                        if shift >= 0.05 - 1e-9:
                            measured[i] = kept
                        heapq.heappush(queue, priority(i))
                        continue
                    reason = ("跨角色交叠裁剪后命中排除角色" if candidate.diagnostics.get("excluded_role_rejected")
                              else "跨角色交叠裁剪后声纹复核未通过")
            pending.remove(i)
            candidate.accepted = False
            candidate.reject_reason = reason
            named_outputs[name][1].append(candidate)
    for (name, candidate), (first, last) in zip(ranked, original):
        if not candidate.accepted:
            lost[name].append((first, last))
        else:
            if first < candidate.start:
                lost[name].append((first, candidate.start))
            if candidate.end < last:
                lost[name].append((candidate.end, last))
    for accepted, *_ in named_outputs.values():
        accepted[:] = [c for c in accepted if c.accepted]
    return lost


def _role_padding_limits(named_outputs, role_vetoes):
    """Keep role-specific pitch barriers out of other speakers' padding and review audio."""
    limits = []
    for name, intervals in role_vetoes.items():
        if not intervals:
            continue
        starts = sorted(a for a, _ in intervals)
        ends = sorted(b for _, b in intervals)
        for c in named_outputs[name][0]:
            left = bisect_right(ends, c.start)
            right = bisect_left(starts, c.end)
            limits.append((c, ends[left - 1] if left else 0.,
                           starts[right] if right < len(starts) else float("inf")))
    return limits


def _finalize_speaker_transcripts(pipeline, bundles, fragments, waveform, *, progress):
    groups = [(bundle["accepted"], bundle["rejected"]) for bundle in bundles]
    finalize_direct_transcripts(pipeline, groups, fragments, waveform, progress=progress)
    # Each part needs a unique export key, but all parts share one pre-STT embedding.
    for bundle in bundles:
        if bundle["kind"] not in ("discovered", "minor"):
            continue
        parts = defaultdict(int)
        for candidate in bundle["accepted"]:
            diagnostics = candidate.diagnostics
            if diagnostics.get("scores_inherited_from_overlong_split"):
                key = diagnostics["discovery_turn_key"]
                parts[key] += 1
                diagnostics["discovery_parent_turn_key"] = key
                diagnostics["discovery_turn_key"] = f"{key}:part:{parts[key]}"
    return [c for accepted, _ in groups for c in accepted]


def _discovery_export_rows(records):
    """Match split clips and rejected copies to their original discovery evidence."""
    for row in records:
        if row.get("speaker_kind") not in ("discovered", "minor"):
            continue
        diagnostics = row["diagnostics"]
        if row.get("accepted") or "content_duplicate_of" in diagnostics:
            yield diagnostics.get("discovery_parent_turn_key", diagnostics["discovery_turn_key"]), row


def _validate_discovery_exports(records, clusters, minor_turns, target_count):
    if any(not 1 <= row["target_index"] <= target_count for row in records):
        raise ValueError("批次清单中集号无效")
    exported, sources = set(), set()
    for source, row in _discovery_export_rows(records):
        key = row["diagnostics"]["discovery_turn_key"]
        prefix = f"{row['target_index']:03d}:"
        if not source.startswith(prefix) or not key.startswith(prefix):
            raise ValueError("发现句柄与集号不匹配")
        if key in exported:
            raise ValueError("发现句柄重复")
        exported.add(key)
        sources.add(source)
    evidence = [key for cluster in clusters for key in cluster.member_keys]
    evidence.extend(key for key, _, _, _ in minor_turns)
    if len(evidence) != len(sources) or set(evidence) != sources:
        raise ValueError("局部证据与导出句柄不一致")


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
    va_centroid: np.ndarray | None = None
    member_vectors: list = field(default_factory=list, repr=False)
    candidates: list[common.CandidateSentence] = field(default_factory=list, repr=False)
    conflict_cluster_ids: frozenset[int] = frozenset()

    @property
    def centers(self):
        return self.primary_centroid, self.secondary_centroid, self.anime_char_centroid, self.va_centroid


def _center_or_zero(center, channel, vectors):
    """Keep the encoder's dimension even when valid members cancel exactly."""
    if center is not None:
        return center
    size = next((np.size(v[channel]) for v in vectors
                 if v is not None and len(v) > channel and v[channel] is not None), 1)
    return np.zeros(size, dtype=np.float32)


def _export_cluster(cluster_id, spans, vectors, *, minor=False, conflict_cluster_ids=frozenset()):
    rows = [discovery._usable_views(v) for v in vectors]
    group = _DiscoveryGroup.from_members(cluster_id, range(len(spans)), rows)
    p, s, ac, va = group.centers
    if minor:
        # A pooled minor centroid is metadata only and never enters the gallery.
        p, s = (_mean_unit([v[ch] for v in rows]) for ch in (0, 1))
        scores = [0.0] * len(rows)
        seed_indexes = ()
    else:
        scores = [float(v[0] @ p) if p is not None and v[0] is not None else 0.0 for v in rows]
        seed_indexes = ()
        if discovery._has_voice(group.centers):
            channels = (discovery.similarities(v, group.centers) for v in rows)
            quality = [discovery.affinity(ch) if discovery._has_voice(ch) else 0.0 for ch in channels]
            seed_indexes = discovery.seed_indexes(spans, quality)

    return _DiscoveredSpeakerCluster(
        cluster_id, spans, _center_or_zero(p, 0, vectors), _center_or_zero(s, 1, vectors), ac,
        round(sum(sp.duration for sp in spans), 4), scores, seed_indexes,
        "_minor_speakers" if minor else "", minor, va, rows,
        conflict_cluster_ids=conflict_cluster_ids,
    )


def _seed_affinities(cluster):
    if not cluster.candidates or len(cluster.candidates) != len(cluster.spans):
        return {}
    centers = discovery._usable_views(cluster.centers)
    affinities = {}
    for i in cluster.seed_indexes:
        vector = discovery._usable_views(cluster.member_vectors[i] if cluster.member_vectors else None)
        channels = discovery.similarities(vector, centers)
        affinities[id(cluster.candidates[i])] = (
            discovery.affinity(channels) if discovery._has_voice(channels) else cluster.member_scores[i]
        )
    return affinities


def _carve_discovery_track2(pool, waveform, discovery_rejected, *, track2_extra_overlap,
                            track2_extra_singing, use_singing, min_output_seconds):
    """Apply uncovered cue masks once, before discovery embedding and export."""
    for masks, reason in (
        (track2_extra_overlap, "检测到双轨多人重叠区间"),
        (track2_extra_singing if use_singing else None, "检测到双轨歌声区间"),
    ):
        if not pool or not masks:
            continue
        pool, removed = common.carve_tainted_spans(
            pool, masks, waveform, minimum_seconds=min_output_seconds, padding=0.0,
        )
        discovery_rejected.extend(
            common.CandidateSentence(sp.start, sp.end, "", reject_reason=reason) for sp in removed
        )
    return pool


def _review_discovery(clusters, episode_index, waveform, detector, threshold, rejected, raw_waveform=None):
    """Score the exact export fences once, before linking or transcribing any turns."""
    spans = [sp for cluster in clusters for sp in cluster.spans]
    decisions = None
    if detector is not None:
        decisions = iter(detector.score_dual_view(
            waveform, spans, raw_waveform=raw_waveform, sample_rate=16000, threshold=threshold,
        ))
    occurrences = defaultdict(int)
    reviewed = []
    for cluster in clusters:
        kept, vectors, candidates = [], [], []
        for sp, vector in _strict_zip(cluster.spans, cluster.member_vectors):
            cand = common.CandidateSentence(sp.start, sp.end, "", diagnostics={"cluster_id": cluster.cluster_id})
            if decisions is not None:
                decision = next(decisions)
                cand.singing_score = round(max(decision.ctx.singing, decision.stem.singing), 5)
                cand.diagnostics.update(
                    ced_ctx_speech=round(decision.ctx.speech, 5),
                    ced_ctx_music=round(decision.ctx.music, 5),
                    ced_clip_speech=round(decision.clip.speech, 5),
                    ced_stem_speech=round(decision.stem.speech, 5),
                    ced_stem_singing=round(decision.stem.singing, 5),
                    ced_ctx_expression=round(decision.ctx.expression, 5),
                )
                if decision.rejected:
                    cand.reject_reason = decision.reason
                    rejected.append(cand)
                    continue
            key = f"{episode_index:03d}:{cand.start:.4f}:{cand.end:.4f}"
            occurrences[key] += 1
            cand.diagnostics["discovery_turn_key"] = key if occurrences[key] == 1 else f"{key}:{occurrences[key]}"
            cand.accepted = True
            cand.speaker_vote_ratio = cand.window_vote_ratio = 1.0
            kept.append(sp)
            vectors.append(vector)
            candidates.append(cand)
        if not kept:
            continue
        if len(kept) != len(cluster.spans):
            cluster = _export_cluster(cluster.cluster_id, kept, vectors, minor=cluster.is_minor,
                                      conflict_cluster_ids=cluster.conflict_cluster_ids)
        cluster.candidates = candidates
        reviewed.append(cluster)
    return reviewed


def _save_discovery_state(root: Path, episode: int, clusters: list[_DiscoveredSpeakerCluster]) -> None:
    """Publish vectors first, then commit their matching metadata, including empty episodes."""
    root.mkdir(parents=True, exist_ok=True)
    base = root / f"ep_{episode:03d}"
    version = common.uuid.uuid4().hex
    metadata = {"episode_index": episode, "generation": version, "clusters": [], "minor_turns": []}
    rows = []
    for cluster in clusters:
        keys = [c.diagnostics["discovery_turn_key"] for c in cluster.candidates]
        durations = [c.duration for c in cluster.candidates]
        first = len(rows)
        rows.extend(cluster.member_vectors)
        if cluster.is_minor:
            metadata["minor_turns"].extend(
                {"turn_key": key, "duration": duration, "vector": first + i}
                for i, (key, duration) in enumerate(zip(keys, durations))
            )
        else:
            metadata["clusters"].append({
                "local_cluster_id": cluster.cluster_id, "member_keys": keys, "member_durations": durations,
                "member_vectors": list(range(first, len(rows))), "centers": len(rows),
                "conflict_cluster_ids": sorted(cluster.conflict_cluster_ids),
            })
            rows.append(cluster.centers)
    # All views can have different dimensions. Store only present rows in each matrix.
    present = np.asarray([[v is not None for v in row] for row in rows], dtype=bool).reshape(-1, 4)
    arrays = {f"view_{ch}": np.stack([rows[i][ch] for i in np.flatnonzero(present[:, ch])])
              for ch in range(4) if present[:, ch].any()}
    tmp = base.with_suffix(".tmp.npz")
    np.savez(tmp, generation=version, present=present, **arrays)
    os.replace(tmp, base.with_suffix(".npz"))
    _atomic_write_text(base.with_suffix(".json"), json.dumps(metadata, ensure_ascii=False, allow_nan=False))


def _load_discovery_state(root: Path, target_count: int):
    clusters, minor = [], []
    for episode in range(1, target_count + 1):
        base = root / f"ep_{episode:03d}"
        data = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
        with np.load(base.with_suffix(".npz"), allow_pickle=False) as arrays:
            if data["episode_index"] != episode or data["generation"] != arrays["generation"].item():
                raise ValueError(f"第 {episode} 集的发现证据版本不一致")
            present = arrays["present"]
            rows = [[None] * 4 for _ in present]
            for ch in range(4):
                ids = np.flatnonzero(present[:, ch])
                if ids.size:
                    for i, value in _strict_zip(ids, arrays[f"view_{ch}"]):
                        rows[i][ch] = value
        vectors = [tuple(row) for row in rows]
        for local in data["clusters"]:
            durations = local["member_durations"]
            clusters.append(discovery.LocalEpisodeCluster(
                episode_index=episode, local_cluster_id=local["local_cluster_id"],
                member_keys=local["member_keys"], member_durations=durations,
                member_vectors=[vectors[i] for i in local["member_vectors"]],
                centers=vectors[local["centers"]], total_seconds=sum(durations),
                turn_count=len(durations),
                conflict_cluster_ids=frozenset(local.get("conflict_cluster_ids") or ()),
            ))
        minor.extend((item["turn_key"], vectors[item["vector"]], item["duration"], episode)
                     for item in data["minor_turns"])
    return clusters, minor


def _save_gallery(npz_path: Path, json_path: Path, gallery: list[dict], next_id: int) -> None:
    arrays: dict[str, np.ndarray] = {}
    meta_rows: list[dict] = []
    for idx, entry in enumerate(gallery):
        arrays[f"p_{idx}"] = np.asarray(entry["p_centroid"], dtype=np.float32)
        arrays[f"s_{idx}"] = np.asarray(entry["s_centroid"], dtype=np.float32)
        if entry.get("ac_centroid") is not None:
            arrays[f"ac_{idx}"] = np.asarray(entry["ac_centroid"], dtype=np.float32)
        if entry.get("va_centroid") is not None:
            arrays[f"va_{idx}"] = np.asarray(entry["va_centroid"], dtype=np.float32)
        meta_rows.append(
            {
                "speaker_label": entry["speaker_label"],
                "total_seconds": float(entry.get("total_seconds", 0.0)),
                "has_ac": entry.get("ac_centroid") is not None,
            }
        )
    tmp_npz = npz_path.with_name(npz_path.name + ".tmp.npz")
    np.savez(tmp_npz, **arrays)
    os.replace(tmp_npz, npz_path)
    _atomic_write_text(json_path, json.dumps({"next_id": int(next_id), "entries": meta_rows},
                                             ensure_ascii=False, indent=2))


def _load_gallery(npz_path: Path, json_path: Path) -> tuple[list[dict], int]:
    if not json_path.is_file():
        return [], 1
    try:
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        next_id = int(meta.get("next_id", 1))
        entries = list(meta.get("entries") or ())
        loaded = []
        with np.load(npz_path, allow_pickle=False) as arrays:
            for idx, row in enumerate(entries):
                loaded.append({
                    "speaker_label": str(row["speaker_label"]),
                    "total_seconds": float(row.get("total_seconds", 0.0)),
                    "p_centroid": np.asarray(arrays[f"p_{idx}"], dtype=np.float32),
                    "s_centroid": np.asarray(arrays[f"s_{idx}"], dtype=np.float32),
                    "ac_centroid": arrays.get(f"ac_{idx}"),
                    "va_centroid": arrays.get(f"va_{idx}"),
                })
        return loaded, next_id
    except (OSError, ValueError, TypeError, KeyError, AttributeError, EOFError, common.zipfile.BadZipFile) as exc:
        common.LOGGER.warning("无法读取预览人物库，将使用已提交的分集证据：%s", exc)
        return [], 1


def _update_gallery_entry(entry, centers, seconds):
    old_seconds = entry["total_seconds"]
    for key, current in zip(("p_centroid", "s_centroid", "ac_centroid", "va_centroid"), centers):
        if current is not None:
            old = entry.get(key)
            entry[key] = current if old is None else _l2_normalize(old_seconds * old + seconds * current)
    entry["total_seconds"] = old_seconds + seconds


def _rebuild_gallery(root, completed_count, records):
    # Keep the already published speaker labels, including several local clusters
    # assigned to one speaker in the same episode. Never read pending episodes.
    labels = {key: row["speaker_label"] for key, row in _discovery_export_rows(records)
              if row["speaker_kind"] == "discovered"}
    if not labels:
        return [], 1
    next_id = 1 + max(int(label.split("_")[-1]) for label in labels.values())
    clusters, _ = _load_discovery_state(root, completed_count)
    groups = defaultdict(list)
    for cluster in clusters:
        for key, vector, seconds in _strict_zip(cluster.member_keys, cluster.member_vectors, cluster.member_durations):
            groups[cluster.episode_index, labels.pop(key)].append((vector, seconds))
    if labels:
        raise ValueError("已提交的分集证据缺少人物片段")
    entries = {}
    for (_, label), members in groups.items():
        vectors, durations = zip(*members)
        centers = _DiscoveryGroup.from_members(0, range(len(vectors)), vectors).centers
        entry = entries.setdefault(label, dict(speaker_label=label, total_seconds=0.0))
        _update_gallery_entry(entry, centers, round(sum(durations), 4))
        for channel, key in enumerate(("p_centroid", "s_centroid")):
            if key not in entry:
                entry[key] = _center_or_zero(None, channel, vectors)
    return list(entries.values()), next_id


@dataclass(frozen=True)
class _Assignment:
    label: str
    kind: str
    score: float
    affinity: float = 0.0
    is_seed: bool = False


def _available_speaker_id(next_id, reserved):
    while f"speaker_{next_id:02d}" in reserved:
        next_id += 1
    return next_id


def _global_assignments(local_clusters, minor_turns, target_count, reserved):
    speakers, demoted = discovery.consolidate_global_clusters(local_clusters, target_count=target_count)
    # The studio indexes speakers by label, even when their parent directories differ.
    next_id = 1
    for speaker in speakers:
        next_id = _available_speaker_id(next_id, reserved)
        speaker.speaker_label = f"speaker_{next_id:02d}"
        next_id += 1
    probes = [*minor_turns, *demoted]
    recovered, remaining = discovery.recover_minor_turns_globally(probes, speakers)
    additions = defaultdict(list)
    for key, vector, duration, _ in probes:
        if key in recovered:
            additions[recovered[key][0]].append((key, vector, duration))

    assignments = {key: _Assignment("_minor_speakers", "minor", 0.0) for key in remaining}
    gallery = []
    for speaker in speakers:
        label = speaker.speaker_label
        members = list(_strict_zip(speaker.member_keys, speaker.member_vectors, speaker.member_durations))
        members.extend(additions[label])
        # Freeze the same centers used for recovery so a recovered turn cannot score itself.
        spans = [common.TimeSpan(0.0, duration) for _, _, duration in members]
        centers = discovery._usable_views(speaker.centers)
        scores, affinities = [], []
        for _, vector, _ in members:
            channels = discovery.similarities(discovery._usable_views(vector), centers)
            scores.append(float(channels[0]) if channels[0] is not None else 0.0)
            affinities.append(discovery.affinity(channels) if discovery._has_voice(channels) else 0.0)
        seeds = set()
        if discovery._has_voice(centers):
            seeds.update(discovery.seed_indexes(spans, affinities))
            # Fill the six preview slots without repeating the first three representatives.
            rest = [i for i in range(len(members)) if i not in seeds]
            if rest:
                extra = discovery.seed_indexes([spans[i] for i in rest], [affinities[i] for i in rest])
                seeds.update(rest[i] for i in extra)
        for i, (key, _, _) in enumerate(members):
            assignments[key] = _Assignment(label, "discovered", scores[i], affinities[i], i in seeds)
        p, s, ac, va = centers
        gallery.append(dict(speaker_label=label, total_seconds=round(sum(sp.duration for sp in spans), 4),
                            p_centroid=_center_or_zero(p, 0, speaker.member_vectors),
                            s_centroid=_center_or_zero(s, 1, speaker.member_vectors),
                            ac_centroid=ac, va_centroid=va))
    return assignments, gallery, next_id


def _write_manifest_csv(path, records, *, batch=False):
    columns = ["speaker_label", "speaker_kind", "target"] if batch else []
    columns.extend((
        "audio_file", "text_file", "video_file", "text", "language", "start", "end",
        "speaker_score", "window_min_score", "window_p20_score", "speaker_vote_ratio", "window_vote_ratio",
        "speaker_threshold", "overlap_score", "singing_score", "quality_grade", "snr_db", "accepted", "reject_reason",
    ))
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = common.csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    os.replace(tmp, path)


def _link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        # Some removable drives and network shares do not support hard links.
        common.shutil.copy2(source, destination)


def _write_regrouped_episode(output, original, records):
    """Retain the source episode's media, subtitle report, options and audit metadata."""
    manifest = json.loads((original / "manifest.json").read_text(encoding="utf-8"))
    accepted = [r for r in records if r["accepted"]]
    reasons = Counter(r.get("reject_reason") or "未知原因" for r in records if not r["accepted"])
    manifest.update(accepted_count=len(accepted), remaining_count=0, rejected_count=len(records) - len(accepted),
                    reject_summary=dict(reasons), sentences=records)
    output.mkdir(parents=True, exist_ok=True)
    if manifest.get("stage_audit_file"):
        _link_or_copy(original / "stage_audit.json", output / "stage_audit.json")
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_manifest_csv(output / "manifest.csv", records)
    parts = [
        f"{i}\n{common._srt_time(r['start'])} --> {common._srt_time(r['end'])}\n{r['text'] or r['whisper_text']}\n"
        for i, r in enumerate(accepted, 1)
    ]
    (output / "transcript.srt").write_text("\n".join(parts), encoding="utf-8")


_SNAPSHOT_FILES = (
    "_discovered_gallery.npz", "_discovered_gallery.json", "batch_manifest.csv",
    "batch_transcript.srt", "batch_manifest.json", "batch_state.json",
)


def _discovery_directory(parent: Path, label: str) -> Path:
    if not common.re.fullmatch(r"speaker_[0-9]{2,}|_minor_speakers", label):
        raise ValueError(f"发现人物目录名无效：{label!r}")
    path = parent / label
    if path.is_symlink() or path.resolve() != parent.resolve() / label:
        raise ValueError(f"发现人物目录不能是链接：{path}")
    return path


def _check_discovery_replacements(batch_dir: Path, originals: Iterable[Path]) -> None:
    """Check every old speaker against the still-live snapshot before moving any of them."""
    root = batch_dir.resolve()
    pending = [path.resolve() for path in originals]
    labels = {path.name for path in pending}
    files = set()

    def add_file(path):
        if path.is_symlink() or path.resolve() != path or not path.is_file():
            raise ValueError(f"旧人物清单文件缺失或路径不安全：{path}")
        files.add(path)

    try:
        state = json.loads((batch_dir / "batch_state.json").read_text(encoding="utf-8"))
        manifest = json.loads((batch_dir / "batch_manifest.json").read_text(encoding="utf-8"))
        targets = [Path(p) for p in state["targets"]]
        prefix = Path("其他人物") if state.get("target_roles") else Path(".")
        episodes = set()
        for row in manifest["sentences"]:
            kind, label = row.get("speaker_kind"), row.get("speaker_label")
            if kind not in ("discovered", "minor") or label not in labels:
                continue
            episode = episode_directory(row["target_index"], targets, prefix, kind, label)
            episodes.add(root / episode)
            for folder in ("audio", "text", "video"):
                value = row.get(f"{folder}_file")
                if value:
                    relative = Path(value)
                    expected = "rejected_audio" if folder == "audio" and not row.get("accepted") else folder
                    if relative.parent != episode / expected or relative.name == "..":
                        raise ValueError(f"切片路径不属于旧人物分集：{relative}")
                    add_file(root / relative)
        for episode in episodes:
            child = episode / "manifest.json"
            add_file(child)
            metadata = json.loads(child.read_text(encoding="utf-8"))
            for name in ("manifest.csv", "transcript.srt"):
                if (episode / name).is_file():
                    add_file(episode / name)
            for report in ("stage_audit", "cluster_report"):
                if metadata.get(f"{report}_file") == f"{report}.json":
                    add_file(episode / f"{report}.json")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError(f"无法核实旧人物目录的原批次清单，已中止重整：{exc}") from exc
    folders = {path.parent for path in files}
    while pending:
        for entry in pending.pop().iterdir():
            if entry in folders:
                pending.append(entry)
            elif entry not in files:
                raise ValueError(f"旧人物目录含清单外的文件或目录，已中止重整，请先移出：{entry}")


def _resume_reorganization(batch_dir: Path) -> None:
    """Finish a journaled switch after interruption. Never sweep the batch root."""
    staging = batch_dir / "_reorg_staging"
    if staging.is_symlink() or staging.resolve() != batch_dir.resolve() / staging.name:
        raise ValueError(f"重整暂存目录不能是链接：{staging}")
    if not staging.exists():
        return
    journal = staging / "_publish.json"
    if not (staging / "_snapshot").is_dir() and not journal.is_file() and any(staging.iterdir()):
        raise ValueError(f"拒绝清理未知的重整暂存目录：{staging}")
    if journal.is_file():
        plan = json.loads(journal.read_text(encoding="utf-8"))
        if plan["prefix"] not in (".", "其他人物"):
            raise ValueError("无效的人物重整目录")
        root = batch_dir / plan["prefix"]
        if root.resolve() != batch_dir.resolve() / plan["prefix"]:
            raise ValueError(f"人物重整目录不能是链接：{root}")
        if plan["new"]:
            root.mkdir(exist_ok=True)
        # Only move labels owned by discovery. A backup also marks a completed
        # rename, even if a new speaker with the very same label is now live.
        backup = staging / "_previous"
        backup.mkdir(exist_ok=True)
        moves = {}
        for label in plan["old"]:
            original = _discovery_directory(root, label)
            previous = _discovery_directory(backup, label)
            if not previous.exists():
                moves[original] = previous
        if moves:
            _check_discovery_replacements(batch_dir, moves)
            for original, previous in moves.items():
                original.rename(previous)
        for label in plan["new"]:
            source = _discovery_directory(staging, label)
            destination = _discovery_directory(root, label)
            if source.exists():
                if destination.exists():
                    raise FileExistsError(f"拒绝覆盖未归档的人物目录：{destination}")
                source.rename(destination)
            elif not destination.is_dir():
                raise FileNotFoundError(f"缺少重整后的人物目录：{destination}")
        # Move the batch state last. Until then resume can replay the journal.
        for name in _SNAPSHOT_FILES:
            source = staging / "_snapshot" / name
            if source.is_file():
                os.replace(source, batch_dir / name)
        journal.unlink()
    # A missing journal means either preparation was interrupted (old outputs
    # untouched) or publication finished and only the backups remain.
    # Keep the ownership marker (_snapshot) until all earlier versions are gone.
    for child in staging.iterdir():
        if child.name != "_snapshot" and child.is_dir():
            common.shutil.rmtree(child)
    common.shutil.rmtree(staging)


def _publish_reorganization(batch_dir, prefix, old_labels, new_labels):
    staging = batch_dir / "_reorg_staging"
    root = batch_dir / prefix
    for label in new_labels - old_labels:
        dest = _discovery_directory(root, label)
        if dest.exists():
            raise FileExistsError(f"拒绝覆盖非发现人物目录：{dest}")
    plan = {"prefix": prefix.as_posix(), "old": sorted(old_labels), "new": sorted(new_labels)}
    _atomic_write_text(staging / "_publish.json", json.dumps(plan, ensure_ascii=False))
    _resume_reorganization(batch_dir)


def _restore_episode_results(batch_dir, targets, other_prefix, records):
    """Restore the same per-role bundles as Pass 4, with batch-relative media paths."""
    candidate_fields = [f.name for f in fields(common.CandidateSentence)]
    bundles = {}
    for row in records:
        episode, label = row["target_index"], row.get("speaker_label", "")
        kind = row.get("speaker_kind") or ("target" if label else "preprocess")
        if kind == "excluded":
            # Global discovery exclusions have a batch record only, no episode directory.
            continue
        key = (episode, kind, label)
        if key not in bundles:
            relative = episode_directory(episode, targets, other_prefix, kind, label)
            dest = (batch_dir / relative).resolve()
            dest.relative_to(batch_dir.resolve())
            job_id = f"{batch_dir.name}_{episode:03d}"
            bundles[key] = common.PipelineResult(
                job_id, dest, batch_dir / f"{job_id}.zip", [], [],
                dest / "manifest.json", dest / "transcript.srt",
            )
        result = bundles[key]
        values = {name: row[name] for name in candidate_fields if name in row}
        values.setdefault("whisper_text", "")
        candidate = common.CandidateSentence(**values)
        candidate.diagnostics = dict(candidate.diagnostics or {})
        candidate.diagnostics.update(speaker_label=label, speaker_kind=kind,
                                     target_name=targets[episode - 1].name)
        for name in ("source_media", "audio_stream_index"):
            if row.get(name) is not None:
                candidate.diagnostics[name] = row[name]
        (result.accepted if candidate.accepted else result.rejected).append(candidate)
    return list(bundles.values())


def _stage_discovery_exports(batch_dir, prefix, records, assignments, speaker_stats, results, targets):
    """Regroup existing media bytes and regenerate episode-relative manifests and batch paths."""
    staging = batch_dir / "_reorg_staging"
    root = batch_dir / prefix
    groups = defaultdict(list)
    old_labels, new_labels = set(), set()
    for key, row in _discovery_export_rows(records):
        assignment = assignments[key]
        old_labels.add(row["speaker_label"])
        new_labels.add(assignment.label)
        groups[row["target_index"], assignment.label].append((row, assignment))

    pending_stats = {k: v for k, v in speaker_stats.items() if v.get("kind") == "target"}
    protected = {(batch_dir / s["rel_dir"]).resolve() for s in pending_stats.values()}
    for label in old_labels | new_labels:
        directory = _discovery_directory(root, label)
        if directory.resolve() in protected:
            raise ValueError(f"发现人物目录与目标角色冲突：{directory}")
    candidate_fields = [f.name for f in fields(common.CandidateSentence)]
    pending_results = [r for r in results if r.output_dir.parent in protected]
    for (episode, label), items in sorted(groups.items()):
        items.sort(key=lambda item: (not item[0]["accepted"], item[0]["start"], item[0]["end"]))
        kind = items[0][1].kind
        ep_name = episode_directory(episode, targets).name
        output = staging / label / ep_name
        dest_rel = prefix / label / ep_name
        stat = pending_stats.setdefault((kind, label), {
            "speaker_label": label, "kind": kind, "rel_dir": (prefix / label).as_posix(),
            "accepted_count": 0, "total_duration": 0.0, "top_seeds": [],
        })
        local_records, accepted, rejected = [], [], []
        original = root / items[0][0]["speaker_label"] / ep_name
        for index, (row, assignment) in enumerate(items, 1):
            source_dir = root / row["speaker_label"] / ep_name
            if source_dir.resolve() != root.resolve() / row["speaker_label"] / ep_name:
                raise ValueError(f"发现人物分集目录不能是链接：{source_dir}")
            if row["accepted"]:
                stem_name = f"{index:04d}_{common._safe_name(row['text'] or row['whisper_text'])}"
                media = (("audio", ".wav"), ("text", ".txt"), ("video", ".mp4"))
            else:
                stem_name = f"{len(rejected) + 1:04d}_{common._safe_name(row['reject_reason'], 'rejected')}"
                media = (("audio", ".wav"),) if row.get("audio_file") else ()
            local_paths = {}
            for name, extension in media:
                field_name = name + "_file"
                if name == "video" and not row.get(field_name):
                    continue
                folder = name if row["accepted"] else "rejected_audio"
                source = batch_dir / row[field_name]
                if (source.resolve().parent != source_dir.resolve() / folder or source.is_symlink()
                        or source.suffix.lower() != extension):
                    raise ValueError(f"发现人物文件路径不符：{source}")
                relative = Path(folder) / (stem_name + extension)
                _link_or_copy(source, output / relative)
                local_paths[field_name] = str(relative)
                row[field_name] = (dest_rel / relative).as_posix()
            row.update(speaker_label=label, speaker_kind=kind, speaker_score=assignment.score,
                       window_min_score=assignment.score, window_p20_score=assignment.score)
            row["diagnostics"].update(speaker_label=label, speaker_kind=kind)
            candidate = common.CandidateSentence(**{k: row[k] for k in candidate_fields if k in row})
            # Keep the acoustic measurements from the original export. Local manifests
            # use paths relative to the episode, batch rows relative to the batch.
            local = {k: row[k] for k in candidate_fields if k in row}
            local.update(local_paths, quality_grade=row.get("quality_grade", ""), snr_db=row.get("snr_db", ""))
            local_records.append(local)
            if not candidate.accepted:
                rejected.append(candidate)
                continue
            accepted.append(candidate)
            stat["accepted_count"] += 1
            stat["total_duration"] += candidate.duration
            if assignment.is_seed:
                stat["top_seeds"].append({
                    "episode": row["target"], "audio_file": candidate.audio_file,
                    "text": candidate.text or candidate.whisper_text,
                    "start": round(candidate.start, 3), "end": round(candidate.end, 3),
                    "duration": round(candidate.duration, 3), "affinity": round(assignment.affinity, 6),
                })
        _write_regrouped_episode(output, original, local_records)
        job_id = f"{batch_dir.name}_{episode:03d}"
        dest = (batch_dir / dest_rel).resolve()
        pending_results.append(common.PipelineResult(
            job_id, dest, batch_dir / f"{job_id}.zip", accepted, rejected,
            dest / "manifest.json", dest / "transcript.srt",
        ))

    for (kind, _), stat in pending_stats.items():
        if kind != "target":
            stat["total_duration"] = round(stat["total_duration"], 3)
            stat["top_seeds"].sort(key=lambda s: (
                1.5 <= s["duration"] <= 6.0, s["affinity"], min(s["duration"], 6.0),
            ), reverse=True)
            del stat["top_seeds"][6:]
    speaker_stats.clear()
    speaker_stats.update(pending_stats)
    order = {key: i for i, key in enumerate(sorted(pending_stats, key=lambda k: (
        {"target": 0, "discovered": 1, "minor": 2}[k[0]], -pending_stats[k]["total_duration"], k[1],
    )))}
    records.sort(key=lambda r: (r["target_index"], order.get((r["speaker_kind"], r["speaker_label"]), len(order)),
                                r["start"], r["end"]))
    result_order = {(batch_dir / s["rel_dir"]).resolve(): order[key] for key, s in pending_stats.items()}
    pending_results.sort(key=lambda r: (int(r.job_id.rsplit("_", 1)[1]), result_order[r.output_dir.parent]))
    results[:] = pending_results
    return old_labels, new_labels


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
        clean, _ = common.carve_tainted_spans(
            clean_spans, claimed_spans, minimum_seconds=min_seconds, padding=0.0)
        return [s for s in clean if s.duration >= min_seconds - 1e-9]

    def _prepare_discovery_pool_spans(
        self, remaining_pool, target_waveform, verifier, guide, discovery_rejected, *, min_output_seconds,
    ) -> list[common.TimeSpan]:
        duration = len(target_waveform) / 16000
        pool = [common.TimeSpan(max(0.0, sp.start), min(duration, sp.end)) for sp in remaining_pool]
        pool = [sp for sp in pool if sp.duration >= min_output_seconds - 1e-9]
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
            if sp.duration < min_output_seconds - 1e-9:
                continue
            start, end = common.snap_crop_boundaries_to_valley(
                wave, sp.start, sp.end, hard_bounds=(sp.start, sp.end), pad_seconds=0.0,
            )
            a, b = _trim_cue_dead_silence_edges(wave, start, end)
            piece = common.TimeSpan(max(start, a), min(end, b))
            if piece.duration >= min_output_seconds - 1e-9:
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
                if piece.duration >= min_output_seconds - 1e-9:
                    pieces.append(piece)
        return pieces

    @staticmethod
    def _consolidate_discovered_clusters(groups, vectors):
        return MultiSpeakerMethods._consolidate_discovered_clusters_with_conflicts(groups, vectors)[0]

    @staticmethod
    def _consolidate_discovered_clusters_with_conflicts(groups, vectors) -> tuple[list, set]:
        groups, conflicts = discovery.build_core_conflicts(groups, vectors)
        groups = discovery.agglomerate(groups, anchor=False, vectors=vectors, conflicts=conflicts)
        groups = discovery.consolidate_fragments(groups, vectors=vectors, conflicts=conflicts)
        return groups, conflicts

    @staticmethod
    def _reassign_cluster_outliers(groups, vectors, spans, *, minor_min_turns, minor_min_seconds):
        major = [g for g in groups if len(g.member_ids) >= minor_min_turns
                 or sum(spans[m].duration for m in g.member_ids) >= minor_min_seconds]
        return discovery.reassign_outliers(groups, vectors, major, loose=None)

    def _discovery_vectors(self, spans, waveform, verifier, shared_caches):
        cache = shared_caches.setdefault("turn_vectors", {}) if isinstance(shared_caches, dict) else {}
        keys = [(round(float(sp.start), 4), round(float(sp.end), 4)) for sp in spans]
        missing = [i for i, key in enumerate(keys) if key not in cache]
        waves = {i: self._waveform_span(waveform, spans[i]) for i in missing}
        if missing:
            if verifier.secondary is None:
                verifier.secondary = verifier._boundary_secondary_factory()
            batch = list(waves.values())
            primary = verifier.primary._embeddings_from_waveforms(batch)
            secondary = verifier.secondary._embeddings_from_waveforms(batch)
            for i, p, s in zip(missing, primary, secondary):
                cache[keys[i]] = (_l2_normalize(p.detach().cpu().numpy()), _l2_normalize(s.detach().cpu().numpy()))

        legacy = [i for i, key in enumerate(keys) if len(cache[key]) < 4]
        encoders = None
        if legacy and waveform.numel():
            try:
                encoders = verifier.anime_pair()
            except Exception:
                pass
        for i in legacy:
            row = list(cache[keys[i]])
            first_missing = len(row)
            row += [None] * (4 - first_missing)
            if encoders is not None:
                wave = waves[i] if i in waves else self._waveform_span(waveform, spans[i])
                for ch in (2, 3):
                    if row[ch] is not None:
                        continue
                    try:
                        vec = _l2_normalize(encoders[ch - 2].encode(wave, sample_rate=16000))
                        row[ch] = vec if vec.any() else None
                    except Exception:
                        continue
            cache[keys[i]] = tuple(row)
        return [cache[key] for key in keys]

    def _discover_remaining_speakers(
        self, remaining_spans: Sequence[common.TimeSpan], target_waveform: common.torch.Tensor,
        verifier: common.DualSpeakerVerifier, shared_caches: dict | None, exclusion_bank: Sequence[dict],
        rejected: list[common.CandidateSentence], *, min_output_seconds: float,
        minor_min_seconds: float | None = None, minor_min_turns: int | None = None,
    ) -> list[_DiscoveredSpeakerCluster]:
        eligible = []
        for sp in remaining_spans:
            valid, rms_db, active = common.stem_has_valid_speech(target_waveform, sp.start, sp.end, 16000)
            if not valid:
                rejected.append(common.CandidateSentence(
                    sp.start, sp.end, "", reject_reason="干声无有效人声",
                    diagnostics={"stem_rms_db": rms_db, "stem_active_seconds": active},
                ))
            elif sp.duration >= max(0.35, min_output_seconds) - 1e-9:
                eligible.append(sp)
        if not eligible:
            return []
        rows = self._discovery_vectors(eligible, target_waveform, verifier, shared_caches)
        spans, raw = [], []
        for sp, row in zip(eligible, rows):
            row = discovery._usable_views(row)
            if not discovery._has_voice(row):
                rejected.append(common.CandidateSentence(sp.start, sp.end, "", reject_reason="声纹特征无效"))
                continue
            role = self._matches_global_exclusion(*row[:3], exclusion_bank, cluster_level=False)
            if role is not None:
                rejected.append(common.CandidateSentence(sp.start, sp.end, "", reject_reason="命中全局排除人物",
                                                         diagnostics={"global_exclusion_role": role}))
            else:
                spans.append(sp)
                raw.append(row)
        if not spans:
            return []

        anchors = [i for i, sp in enumerate(spans) if sp.duration >= 1.5]
        if len(spans) < 15 or len(anchors) < 6:
            anchors = list(range(len(spans)))
        anchor_set = set(anchors)
        loose = [i for i in range(len(spans)) if i not in anchor_set]
        vectors = discovery.informative_views(raw, anchors)
        groups = discovery.agglomerate([_DiscoveryGroup.from_members(i, [i], vectors) for i in anchors],
                                       anchor=True)
        if exclusion_bank:
            kept = []
            for g in groups:
                role = self._matches_global_exclusion(g.p_cent, g.s_cent, _mean_unit([raw[i][2] for i in g.member_ids]),
                                                      exclusion_bank, cluster_level=True)
                if role is None:
                    kept.append(g)
                else:
                    rejected.extend(common.CandidateSentence(spans[i].start, spans[i].end, "",
                                    reject_reason="命中全局排除人物（簇级硬排除）", diagnostics={"global_exclusion_role": role})
                                    for i in g.member_ids)
            groups = kept

        adaptive = 0.0
        if minor_min_turns is None and minor_min_seconds is None and len(spans) >= 15:
            adaptive = min(1.0, max(0.0, (sum(sp.duration for sp in spans) - 60) / 60))

        def supported(g):
            return discovery.major_support(len(g.member_ids), sum(spans[i].duration for i in g.member_ids),
                                           adaptive, 2 if minor_min_turns is None else minor_min_turns,
                                           2.5 if minor_min_seconds is None else minor_min_seconds)

        groups, conflicts = self._consolidate_discovered_clusters_with_conflicts(groups, vectors)
        groups = discovery.reassign_outliers(groups, vectors, [g for g in groups if supported(g)], loose)
        majors = [g for g in groups if supported(g)]
        core_ids_by_cid = {g.cluster_id: g.core_ids for g in majors}
        for g in groups:
            if not supported(g):
                loose.extend(g.member_ids)

        # All loose turns see the same supported centroids, irrespective of input order.
        members = {g.cluster_id: list(g.member_ids) for g in majors}
        minor = []
        for i in loose:
            dest = discovery.attach_loose(vectors[i], majors)
            if dest is not None:
                members[dest].append(i)
            else:
                minor.append(i)

        def export(cid, ids, is_minor=False):
            ids = sorted(ids, key=lambda i: (spans[i].start, spans[i].end))
            blocked = frozenset()
            if not is_minor and conflicts:
                blocked = frozenset(other for other, cores in core_ids_by_cid.items()
                                    if other != cid and discovery.has_core_conflict(
                                        core_ids_by_cid[cid], cores, conflicts))
            return _export_cluster(cid, [spans[i] for i in ids], [vectors[i] for i in ids],
                                   minor=is_minor, conflict_cluster_ids=blocked)

        result = sorted((export(cid, ids) for cid, ids in members.items()), key=lambda c: -c.total_speech_seconds)
        if minor:
            result.append(export(999999, minor, True))
        return result

    @staticmethod
    def _link_discovered_speakers_across_episodes(
        episode_clusters: list[_DiscoveredSpeakerCluster], gallery: list[dict], next_id: int,
        *, reserved=frozenset(),
    ) -> int:
        initial_gallery_len = len(gallery)
        keys = ("p_centroid", "s_centroid", "ac_centroid", "va_centroid")

        def match(left, right, strict):
            scores = discovery.similarities(left, right)
            if not discovery._has_voice(scores):
                return None
            p, s, ac, va = scores
            if ac is not None and va is not None:
                floors = (0.55, 0.50, 0.69, 0.51) if strict else (0.48, 0.40, 0.55, 0.36)
                threshold = 0.68 if strict else 0.59
            else:
                floors = (0.82, 0.77, 0.64, 0.51) if strict else (0.56, 0.48, 0.48, 0.35)
                threshold = 0.79 if strict else 0.62
            if any(v is not None and v < f for v, f in zip(scores, floors)):
                return None
            sim = discovery.affinity(scores)
            return sim if sim >= threshold else None

        def _valid_member_vectors(cluster):
            n = len(cluster.spans)
            rows = cluster.member_vectors
            if rows is None or len(rows) != n:
                return None
            required = n if n < 3 else max(3, (n + 1) // 2)
            valid = sum(discovery._has_voice(discovery._usable_views(v)) for v in rows)
            return rows if valid >= required else None

        def candidates_compatible(left, right):
            left_n = len(left.candidates) if left.candidates else 0
            right_n = len(right.candidates) if right.candidates else 0
            if left_n not in (0, len(left.spans)) or right_n not in (0, len(right.spans)):
                return False
            return bool(left_n) == bool(right_n)

        def compatible_peers(cluster, peer):
            if not candidates_compatible(cluster, peer):
                return False
            if (peer.cluster_id in cluster.conflict_cluster_ids
                    or cluster.cluster_id in peer.conflict_cluster_ids):
                return False
            if match(cluster.centers, peer.centers, True) is None:
                return False
            cluster_rows = _valid_member_vectors(cluster)
            peer_rows = _valid_member_vectors(peer)
            if cluster_rows is None or peer_rows is None:
                return min(len(cluster.spans), len(peer.spans)) < 3
            split = len(cluster_rows)
            vectors = [*cluster_rows, *peer_rows]
            left = _DiscoveryGroup.from_members(cluster.cluster_id, range(split), vectors)
            right = _DiscoveryGroup.from_members(peer.cluster_id, range(split, len(vectors)), vectors)
            return not discovery.are_distinct_identities(left, right, vectors)

        majors = [c for c in episode_clusters if not c.is_minor]
        if not majors:
            return next_id
        # First assign the strongest historical matches against a frozen gallery.
        centers = [tuple(entry.get(k) for k in keys) for entry in gallery]
        choices = {}
        for c in majors:
            candidates = [(score, idx) for idx, old in enumerate(centers)
                          if (score := match(c.centers, old, False)) is not None]
            candidates.sort(reverse=True)
            if candidates and (len(candidates) == 1 or candidates[0][0] - candidates[1][0] >= 0.035):
                choices[c.cluster_id] = candidates[0]

        assigned = {}
        by_id = {}
        for c in sorted(majors, key=lambda item: -choices.get(item.cluster_id, (-1,))[0]):
            idx = choices.get(c.cluster_id, (None, None))[1]
            # Without a historical gallery every local partition gets its own label.
            if initial_gallery_len and (idx in assigned or idx is None):
                # A second fragment needs independent support from the gallery AND
                # every local fragment sharing that label; no single-link chains.
                candidates = []
                for taken, local in assigned.items():
                    if taken >= initial_gallery_len:
                        continue
                    score = match(c.centers, centers[taken], True)
                    if score is not None and all(compatible_peers(c, peer) for peer in local):
                        candidates.append((score, taken))
                candidates.sort(reverse=True)
                idx = candidates[0][1] if candidates and (
                    len(candidates) == 1 or candidates[0][0] - candidates[1][0] >= 0.035) else None
            if idx is None:
                idx = len(gallery)
                next_id = _available_speaker_id(next_id, reserved)
                gallery.append(dict(speaker_label=f"speaker_{next_id:02d}", total_seconds=0.0))
                next_id += 1
            c.speaker_label = gallery[idx]["speaker_label"]
            assigned.setdefault(idx, []).append(c)
            by_id[c.cluster_id] = idx

        combined = {}
        for idx, parts in assigned.items():
            c = parts[0]
            if len(parts) > 1:
                samples = {}
                for part in parts:
                    # Older callers can supply centroids without individual embeddings.
                    n = len(part.spans)
                    rows = part.member_vectors
                    if rows is None or len(rows) != n:
                        rows = [part.centers] * n
                    for i, sp in enumerate(part.spans):
                        cand = part.candidates[i] if part.candidates else None
                        turn_key = cand.diagnostics.get("discovery_turn_key") if cand is not None else None
                        # Equal timestamps alone do not identify a turn in legacy clusters.
                        key = turn_key or f"no_cand:{part.cluster_id}:{i}"
                        samples.setdefault((sp.start, sp.end, key), (sp, rows[i], cand))
                ordered = [samples[key] for key in sorted(samples)]
                c = _export_cluster(
                    c.cluster_id, [item[0] for item in ordered], [item[1] for item in ordered],
                    conflict_cluster_ids=frozenset().union(*(p.conflict_cluster_ids for p in parts)),
                )
                c.candidates = (
                    [cand for _, _, cand in ordered] if all(cand is not None for _, _, cand in ordered) else []
                )
                c.speaker_label = gallery[idx]["speaker_label"]
            combined[idx] = c
            _update_gallery_entry(gallery[idx], c.centers, c.total_speech_seconds)

        # A one-sided conflict may point to a peer absorbed into another bundle.
        id_remap = {cid: combined[idx].cluster_id for cid, idx in by_id.items()}
        for c in combined.values():
            mapped = (id_remap.get(cid, cid) for cid in c.conflict_cluster_ids)
            c.conflict_cluster_ids = frozenset(cid for cid in mapped if cid != c.cluster_id)

        # Preserve episode ordering and produce one export bundle per speaker label.
        emitted = set()
        output = []
        for c in episode_clusters:
            if c.is_minor:
                output.append(c)
            else:
                idx = by_id[c.cluster_id]
                if idx not in emitted:
                    output.append(combined[idx])
                    emitted.add(idx)
        episode_clusters[:] = output
        return next_id

    def _prepare_shared_reference_clips(
        self,
        role_specs: Sequence[common.TargetRoleSpec],
        negative_groups: Sequence[Sequence[Path]],
        shared_root: Path,
        vad_tools: common.FunASRTools,
        progress: common.ProgressCallback,
        *, separator_spec=None,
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
            norm_refs, durs, precleaned = self._prepare_references(
                list(role.references), rdir, progress, separator_spec=separator_spec)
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
            [list(g) for g in negative_groups], role_paths, progress, separator_spec=separator_spec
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
                    separator_spec=separator_spec,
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
            role_clips[role.name] = self._make_paired_reference_clips(
                stems, norm_refs, vad_map,
                role_paths["reference_clips"] / role.name, role_paths["raw_reference_clips"] / role.name,
            )

        neg_clips, raw_neg_clips = self._make_negative_reference_clips(
            neg_stems, norm_neg_groups, vad_map, role_paths,
        )
        return role_clips, neg_clips, raw_neg_clips

    def _preprocess_sentences(self, spans, blocked, target_duration):
        spans = sorted(spans, key=lambda s: (s.start, s.end))
        minimum = self.options.min_output_seconds
        if target_duration <= 30 or all(s.duration < minimum - 1e-9 for s in spans):
            minimum = 0.25
        maximum = self.options.max_sentence_seconds
        if maximum <= 0:
            raise ValueError("最长单句时长必须大于零")
        merged = []
        for span in spans:
            if merged:
                prev = merged[-1]
                if (span.start - prev.end <= self.options.silence_min_seconds
                        and max(span.end, prev.end) - prev.start <= min(15.0, maximum)
                        and not any(b.start < span.start and b.end > prev.end for b in blocked)):
                    merged[-1] = common.TimeSpan(prev.start, max(prev.end, span.end))
                    continue
            merged.append(span)
        result = []
        for span in merged:
            pieces = max(1, common.math.ceil(span.duration / maximum))
            for index in range(pieces):
                start = span.start + span.duration * index / pieces
                end = span.start + span.duration * (index + 1) / pieces
                if end - start >= minimum - 1e-9:
                    result.append(common.CandidateSentence(start, end, "", accepted=True, speaker_score=1.0,
                                  diagnostics={"speaker_kind": "preprocess", "speaker_label": ""}))
        return result

    def _release_episode_state(self) -> None:
        self._tail_scorer_cache = self._local_score_cache = None
        self._cluster_report = self._stage_audit = self._cluster_accepted_spans = None
        self._reference_sha256 = []
        self._reference_audio_paths = []
        self._active_cross_bank = self._last_episode_cross_vectors = ()
        self._last_episode_cross_context = self._last_anime_ref_centroids = None
        self._raw_vad_recovered = []
        self._verified_fallback_registry = {}
        self._verified_fallback_anchors = []
        self._raw_blocked_spans = self._speaker_change_points = self._candidate_cut_anchors = ()
        self._direct_identity_blocks = set()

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
        subtitle_tracks: dict[str | Path, int] | None = None,
        disabled_subtitles: Iterable[str | Path] | None = None,
        on_episode_complete=None,
        reserved_batch_id: str | None = None,
    ) -> common.BatchPipelineResult:
        """Unified 0 / 1 / N character single-pass extraction + optional remaining-speaker export."""
        import gc
        from contextlib import ExitStack
        from ..acoustic_qc import apply_safe_export_padding
        from ..config import PANNS_LABELS
        from ..nextgen.embedding_cache import file_digest
        from ..stages.s04_features import FrameFeatureStage
        from ..training_context import save_training_context

        progress = progress or common._noop_progress
        diarize = self.options.use_diarization
        with_targets = diarize and self.options.use_target_extract
        role_specs = _unique_role_specs(target_roles) if with_targets else []
        reserved_labels = {role.name.casefold() for role in role_specs}
        effective_export_all = diarize and bool(export_all_speakers or not role_specs)
        use_vad = diarize or not self.options.use_stt or (common.VAD_MODEL / "model.pt").is_file()
        separator_spec = _batch_separator(self.options, use_vad)
        use_uvr = separator_spec is not None
        separator_digest = separator_cache_identity(separator_spec)[0] if use_uvr else ""
        use_singing = use_uvr and self.options.use_singing_detector and (
            diarize or (common.PANNS_MODEL.is_file() and PANNS_LABELS.is_file())
        )
        use_overlap = use_uvr and self.options.use_overlap_detector and (diarize or common.OVERLAP_MODEL.is_file())
        mode = (
            "zero_ref" if len(role_specs) == 0
            else ("target_plus_all" if effective_export_all else "multi_target")
        )
        if not diarize:
            mode = "stt_only" if self.options.use_stt and not use_uvr else "preprocess"
        negative_groups = [
            [Path(p) for p in grp if p]
            for grp in ((negative_references or []) if diarize else [])
        ]
        negative_groups = [grp for grp in negative_groups if grp]
        targets = [item for item in targets if item]
        if not targets:
            raise ValueError("请至少提供一段待提取音频")
        target_paths = [common.Path(item).resolve() for item in targets]
        missing = [str(p) for p in target_paths if not p.exists()]
        if missing:
            raise FileNotFoundError("待提取音频不存在：" + "，".join(missing))

        checkpoint = BatchCheckpoint(
            mode, target_paths, role_specs[0].references if role_specs else (), negative_groups,
            self.options, progress, resume_batch_dir=resume_batch_dir, reserved_batch_id=reserved_batch_id,
            subtitles=subtitles, audio_tracks=audio_tracks, subtitle_tracks=subtitle_tracks,
            disabled_subtitles=disabled_subtitles, roles=role_specs, export_all=effective_export_all,
            effective_filters={
                "use_vad": use_vad, "use_uvr": use_uvr,
                "use_singing": use_singing, "use_overlap": use_overlap,
            } if not diarize else None,
            asr_api_config=getattr(self, "_asr_api_config", None), llm_config=getattr(self, "_llm_config", None),
        )
        batch_dir = checkpoint.directory
        batch_id = batch_dir.name
        completed_indexes = checkpoint.completed.copy()
        audio_track_map = checkpoint.audio_tracks
        subtitle_paths = checkpoint.subtitles
        subtitle_track_map = checkpoint.subtitle_tracks
        disabled_subtitle_set = checkpoint.disabled

        manifest_path = batch_dir / "batch_manifest.json"
        csv_path = batch_dir / "batch_manifest.csv"
        transcript_path = batch_dir / "batch_transcript.srt"
        gallery_npz = batch_dir / "_discovered_gallery.npz"
        gallery_json = batch_dir / "_discovered_gallery.json"
        shared_refs_root = work_directory(f"{batch_id}_shared_refs", batch_dir)
        shared_masters_root = batch_dir / "_masters_ep"
        discovery_root = batch_dir / "_discovery_state"
        other_prefix = Path("其他人物") if role_specs else Path(".")
        target_count = len(target_paths)

        cross_banks: dict[str, CrossEpisodeBank] = {}

        gallery, next_spk_id = _load_gallery(gallery_npz, gallery_json) if diarize else ([], 1)

        # Resume previously stored records/summaries if resuming an interrupted batch.
        all_episode_results: list[common.PipelineResult] = []
        all_manifest_records: list[dict] = []
        source_media_map = {target.name: str(target) for target in target_paths}
        all_target_summaries: list[dict] = []
        speaker_stats: dict[tuple[str, str], dict] = {}
        if completed_indexes:
            try:
                old_manifest = checkpoint.manifest
                completed = set(completed_indexes)
                for row in old_manifest.get("sentences") or ():
                    episode = int(row["target_index"])
                    if episode not in completed:
                        continue
                    row["target_index"] = episode
                    source = target_paths[episode - 1]
                    row.setdefault("source_media", str(source))
                    track = (row.get("diagnostics") or {}).get("audio_stream_index", audio_track_map.get(source))
                    if track is not None:
                        row.setdefault("audio_stream_index", int(track))
                    all_manifest_records.append(row)
                all_episode_results.extend(_restore_episode_results(
                    batch_dir, target_paths, other_prefix, all_manifest_records,
                ))
                for index, ts in enumerate(old_manifest.get("targets") or (), 1):
                    if isinstance(ts, dict) and int(ts.get("target_index", index)) in completed:
                        all_target_summaries.append(ts)
                for sp in old_manifest.get("speakers") or ():
                    if isinstance(sp, dict) and sp.get("speaker_label"):
                        speaker_stats[sp.get("kind", ""), sp["speaker_label"]] = sp
                if len(all_manifest_records) != len(old_manifest["sentences"]):
                    # A crash between manifest and state publication can leave an
                    # uncommitted episode in speaker totals as well as in the rows.
                    committed_files = {r.get("audio_file") for r in all_manifest_records if r.get("accepted")}
                    committed_roles = {(r.get("speaker_kind"), r.get("speaker_label")) for r in all_manifest_records}
                    speaker_stats = {k: s for k, s in speaker_stats.items() if k in committed_roles}
                    for stat in speaker_stats.values():
                        stat.update(accepted_count=0, total_duration=0.0,
                                    top_seeds=[s for s in stat.get("top_seeds", ())
                                               if s.get("audio_file") in committed_files])
                    for row in all_manifest_records:
                        stat = speaker_stats.get((row.get("speaker_kind"), row.get("speaker_label")))
                        if stat is not None and row.get("accepted"):
                            stat["accepted_count"] += 1
                            stat["total_duration"] = round(stat["total_duration"] + row["end"] - row["start"], 3)
            except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError) as exc:
                raise ValueError(f"无法恢复已完成集的清单，已保留现有输出：{manifest_path}") from exc
            if not getattr(self.options, "dry_run", False):
                _sync_archive_transcripts(batch_dir, checkpoint.state, {
                    "targets": all_target_summaries, "sentences": all_manifest_records,
                })

        if effective_export_all and not gallery and 0 < len(completed_indexes) < target_count:
            try:
                gallery, next_spk_id = _rebuild_gallery(discovery_root, len(completed_indexes), all_manifest_records)
            except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError, EOFError,
                    common.zipfile.BadZipFile) as exc:
                common.LOGGER.warning("无法重建预览人物库，保留既有编号并为新人物独立编号：%s", exc)
                reserved_labels.update(row["speaker_label"].casefold() for row in all_manifest_records
                                       if row.get("speaker_kind") == "discovered" and row.get("speaker_label"))

        if resume_batch_dir is not None:
            checkpoint.clean_pending(target_paths)

        def _write_snapshot(status: str, done_idxs: list[int], *, destination: Path = batch_dir, ready=False) -> None:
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
                destination / manifest_path.name,
                json.dumps(
                    {
                        "batch_id": batch_id,
                        "mode": mode,
                        "export_all_speakers": effective_export_all,
                        "target_count": len(target_paths),
                        "accepted_count": len(accepted_recs),
                        "remaining_count": sum(
                            bool((r.get("diagnostics") or {}).get("remaining_sentence_export") and r.get("audio_file"))
                            for r in all_manifest_records
                        ),
                        "rejected_count": len(all_manifest_records) - len(accepted_recs),
                        "options": common.asdict(self.options),
                        "speakers": speakers_list,
                        "targets": all_target_summaries,
                        "source_media_map": source_media_map,
                        "sentences": all_manifest_records,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
            )
            _write_manifest_csv(destination / csv_path.name, all_manifest_records, batch=True)
            _atomic_write_text(destination / transcript_path.name, "\n".join(srt_parts))
            checkpoint.save(status, done_idxs, destination=destination, ready=ready)

        def _complete_episode(index, target, accepted, rejected, rows, *, remaining_count=0):
            all_target_summaries.append({
                "target": target.name, "target_index": index, "accepted_count": accepted,
                "rejected_count": rejected, "remaining_count": remaining_count,
            })
            completed_indexes.append(index)
            status = "running" if index < target_count else "finalizing"
            if effective_export_all:
                # Checkpoint the preview gallery and its matching manifest together.
                # An interruption between their renames must not count an episode twice.
                snapshot = batch_dir / "_reorg_staging" / "_snapshot"
                snapshot.mkdir(parents=True)
                _save_gallery(snapshot / gallery_npz.name, snapshot / gallery_json.name, gallery, next_spk_id)
                _write_snapshot(status, completed_indexes, destination=snapshot)
                _publish_reorganization(batch_dir, other_prefix, set(), set())
            else:
                _write_snapshot(status, completed_indexes)
            # Neither failed export nor an interrupted checkpoint may train the next episode.
            if pending_cross_vectors:
                from ..nextgen.temporal_mining import unblocked_prototypes
                shared = {(s.start, s.end) for s in (*export_blocks, *excluded, *discovery_rejected)}
                for name, (vectors, context) in pending_cross_vectors.items():
                    clean = unblocked_prototypes(vectors, [*shared, *role_losses.get(name, ())])
                    cross_banks[name].update(clean, context=context)
            if on_episode_complete is not None:
                on_episode_complete({
                    "batch_id": batch_id, "output_dir": str(batch_dir), "episode_index": index,
                    "target_count": target_count, "target": target.name, "accepted_count": accepted,
                    "rejected_count": rejected, "remaining_count": remaining_count, "rows": rows,
                })

        def _complete_empty(index, target, reason):
            common.LOGGER.warning("%s：%s，跳过本集语音导出", target.name, reason)
            if effective_export_all:
                _save_discovery_state(discovery_root, index, [])
            _complete_episode(index, target, 0, 0, [])

        vad_tools = common.FunASRTools(self.device)
        try:
            role_clips, neg_clips, raw_neg_clips = {}, [], []
            if (role_specs or negative_groups) and len(completed_indexes) < target_count:
                role_clips, neg_clips, raw_neg_clips = self._prepare_shared_reference_clips(
                    role_specs, negative_groups, shared_refs_root, vad_tools, progress, separator_spec=separator_spec
                )
                if self.options.cluster_cross_episode_pool:
                    for role in role_specs:
                        other_refs = [other.references for other in role_specs if other.name != role.name]
                        cross_banks[role.name] = CrossEpisodeBank(
                            batch_dir / f"_cross_bank_{role.name}.npz", role.references,
                            [*other_refs, *negative_groups], role_name=role.name,
                        )
            for target_index, target in enumerate(target_paths, start=1):
                if target_index in completed_indexes:
                    progress(target_index / target_count, f"断点恢复：跳过第 {target_index} 集 [{target.name}]")
                    continue

                pending_cross_vectors = {}
                role_losses = {}
                ep_dir_name = episode_directory(target_index, target_paths).name
                ep_job_id = f"{batch_id}_{target_index:03d}"
                paths = self._job_paths(ep_job_id, batch_dir=batch_dir)
                paths["root"].mkdir(parents=True, exist_ok=True)
                prefix = f"目标文件 {target_index}/{target_count} [{target.name}]"

                def report_ep(value: float, message: str, *, _p: str = prefix) -> None:
                    overall = ((target_index - 1) + min(1.0, max(0.0, value))) / target_count
                    progress(overall, f"{_p} · {message}")

                audio_stream_index = audio_track_map.get(target)
                subtitle = subtitle_paths.get(target)
                if target in disabled_subtitle_set:
                    subtitle = None
                elif subtitle is None and target in subtitle_track_map:
                    subtitle = common.extract_embedded_subtitle(target, paths["root"], stream_index=subtitle_track_map[target])
                elif subtitle is None:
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
                    source_sha = checkpoint.source_digest(target)
                    cache_settings = {
                        **media_cache_dependencies(guide_for_tracks, use_singing=use_singing,
                                                   use_overlap=use_overlap, use_vad=use_vad,
                                                   vocal_separator_digest=separator_digest),
                        "overlap_threshold": self.options.overlap_threshold,
                        "audio_stream_index": audio_stream_index,
                    }
                    cache_args = (
                        source_sha,
                        self.options.singing_threshold,
                        use_singing,
                        use_overlap,
                    )
                    cache_dir = common.media_cache_dir(*cache_args, **cache_settings)
                    persist_cache = use_uvr and os.environ.get("VOICE_EXTRACT_PERSIST_CACHE") == "1"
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
                        if not use_uvr:
                            stem = raw_original = target_normalized
                        else:
                            raw_original = common.normalize_audio(
                                target_normalized, paths["root"] / "target_raw_16k.wav",
                                sample_rate=16000, stereo=False,
                            )
                            target_for_separator = target_normalized
                            if use_singing:
                                singing_detector = common.pooled_encoder(common.SingingDetector, self.device, common.PANNS_MODEL)
                                _, pre_singing_spans = singing_detector.clean_spans(
                                    raw_original,
                                    [common.TimeSpan(0.0, target_duration)],
                                    self.options.singing_threshold,
                                    progress=lambda v, m: report_ep(0.10 + 0.04 * v, m),
                                    source_mode="raw",
                                )
                                if pre_singing_spans and guide_for_tracks is not None:
                                    pre_singing_spans = protect_pre_uvr_dialogue(pre_singing_spans, guide_for_tracks)
                                if pre_singing_spans:
                                    target_for_separator = common.mute_spans(
                                        target_normalized, paths["singing_removed_target"], pre_singing_spans
                                    )
                            if separator_spec.kind == "uvr_vr":
                                common.pad_for_separator(target_for_separator)
                            try:
                                from .s02_separation import SeparationInput, SeparationStage
                                separated = SeparationStage().run(
                                    SeparationInput(
                                        [(target_for_separator, paths["stems"] / "target_vocals.wav")],
                                        self.device,
                                        lambda v, m: report_ep(0.14 + 0.22 * v, m),
                                        separator_spec=separator_spec,
                                    )
                                )
                                stem = separated[0]
                                common.trim_audio_in_place(stem, target_duration)
                            except ValueError as exc:
                                if "有效信号" not in str(exc):
                                    raise
                                _complete_empty(target_index, target, f"人声分离无有效信号：{exc}")
                                continue

                    target_waveform = common.load_mono(stem, 16000)
                    if (use_uvr or target_duration <= 30) and is_silent_waveform(target_waveform):
                        _complete_empty(target_index, target, "分离后干声全静音" if use_uvr else "短音频全静音")
                        continue
                    vad_inputs = [] if cache_data or not use_vad else list(dict.fromkeys((stem, raw_original)))
                    vad_map = vad_tools.vad_many(vad_inputs, progress=lambda v, m: report_ep(0.36 + 0.06 * v, m)) if vad_inputs else {}
                    if not use_vad:
                        report_ep(0.36, "未安装 VAD，按静音间隔切分转写音频")
                        vad_map[stem] = _energy_spans(target_waveform, self.options.silence_split_seconds)
                    if cache_data:
                        vad_map[stem] = [common.TimeSpan(*sp) for sp in cache_data["initial_vad"]]
                        raw_target_vad = [common.TimeSpan(*sp) for sp in cache_data["raw_initial_vad"]]
                    else:
                        raw_target_vad = list(vad_map.get(raw_original, []))
                    initial_vad = list(vad_map.get(stem, []))
                    if guide_for_tracks is not None:
                        guide_for_tracks.calibrate(initial_vad)
                    if use_uvr:
                        vad_spans, raw_recovered = common.recover_raw_vad(
                            initial_vad, raw_target_vad, pre_singing_spans, stem_waveform=target_waveform,
                        )
                    else:
                        vad_spans, raw_recovered = initial_vad, []
                    if not use_uvr and 0 < target_duration <= 30 and not any(s.duration >= 0.25 for s in vad_spans):
                        vad_spans = [common.TimeSpan(0.0, target_duration)]
                    subtitle_track_enabled = bool(guide_for_tracks is not None and guide_for_tracks.aligned)
                    if not vad_spans and not subtitle_track_enabled:
                        _complete_empty(target_index, target, "未检测到语音片段")
                        continue

                    detector_spans = [[s.start, s.end] for s in vad_spans]
                    reuse_evidence = bool(cache_data) and cache_data["detector_spans"] == detector_spans
                    if use_singing and not reuse_evidence and singing_detector is None:
                        singing_detector = common.pooled_encoder(common.SingingDetector, self.device, common.PANNS_MODEL)
                    overlap_detector = (
                        common.pooled_encoder(common.OverlapDetector, self.device, common.OVERLAP_MODEL)
                        if use_overlap and not reuse_evidence else None
                    )
                    if diarize:
                        verifier = common.DualSpeakerVerifier(
                            self.device, status=lambda m: report_ep(0.45, m),
                            cache_enabled=self.options.cluster_embedding_cache,
                        )

                    self._episode_waveform = target_waveform
                    raw_target_waveform = None
                    if diarize or use_singing:
                        raw_target_waveform = common.load_mono(raw_original, 16000)
                        if abs(raw_target_waveform.numel() - target_waveform.numel()) <= 1600:
                            if raw_target_waveform.numel() < target_waveform.numel():
                                raw_target_waveform = common.torch.nn.functional.pad(
                                    raw_target_waveform, (0, target_waveform.numel() - raw_target_waveform.numel())
                                )
                            elif raw_target_waveform.numel() > target_waveform.numel():
                                raw_target_waveform = raw_target_waveform[: target_waveform.numel()]
                    self._raw_target_waveform = raw_target_waveform
                    if diarize:
                        feature_buses = feature_context.enter_context(
                            FrameFeatureStage().run((target_waveform, raw_target_waveform))
                        )
                    clean_atomic_spans = list(vad_spans)
                    blocked_join_spans: list[common.TimeSpan] = []
                    residual_singing: list[common.TimeSpan] = []
                    singing_blocks: list[common.TimeSpan] = []
                    base_rejected: list[common.CandidateSentence] = []
                    ran_track1_singing = False
                    if use_singing:
                        ran_track1_singing = True
                        if reuse_evidence:
                            residual_singing = [common.TimeSpan(*sp) for sp in cache_data["residual_singing"]]
                        else:
                            _, residual_singing = singing_detector.clean_spans(
                                stem, clean_atomic_spans, self.options.singing_threshold,
                                source_mode="stem", detect_instrumental=True, raw_waveform=raw_target_waveform,
                                waveform=target_waveform, sample_rate=16000,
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
                    if clean_atomic_spans and use_overlap:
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
                    if diarize and subtitle_track_enabled:
                        from .dual_track import _uncovered_spans, cue_units
                        precomputed_cue_audit = {}
                        precomputed_cue_spans = cue_units(
                            guide_for_tracks, target_waveform, vad_tools=vad_tools,
                            acoustic_vad=vad_spans, audit=precomputed_cue_audit,
                        )
                        uncovered_cues = _uncovered_spans(precomputed_cue_spans, vad_spans)
                        if uncovered_cues:
                            # Cached evidence covers only the acoustic track's VAD spans.
                            if use_singing:
                                if singing_detector is None:
                                    singing_detector = common.pooled_encoder(
                                        common.SingingDetector, self.device, common.PANNS_MODEL,
                                    )
                                _, track2_extra_singing = singing_detector.clean_spans(
                                    stem, uncovered_cues, self.options.singing_threshold,
                                    source_mode="stem", detect_instrumental=True, raw_waveform=raw_target_waveform,
                                    waveform=target_waveform, sample_rate=16000,
                                )
                            if use_overlap:
                                if overlap_detector is None:
                                    overlap_detector = common.pooled_encoder(
                                        common.OverlapDetector, self.device, common.OVERLAP_MODEL,
                                    )
                                _, track2_extra_overlap = overlap_detector.clean_spans(
                                    stem, uncovered_cues, self.options.overlap_threshold,
                                    padding=0.0, waveform=target_waveform,
                                )
                        else:
                            track2_extra_singing = [] if use_singing else None
                            track2_extra_overlap = [] if use_overlap else None

                    prepare_identity_models()
                    if diarize:
                        shot_cuts: list[float] = []
                        if self.options.use_shot_boundaries:
                            from ..shot_boundaries import shot_cut_proposals
                            try:
                                shot_cuts = shot_cut_proposals(target, source_sha)
                            except Exception:
                                shot_cuts = []

                        # Shared acoustic proposals must not depend on a role or subtitle boundaries.
                        exclusion_bank = self._build_global_exclusion_bank(verifier, neg_clips)
                        self._subtitle_guide = None
                        clean_joined = self._merge_short_silence_same_speaker(
                            clean_atomic_spans, verifier, None, target_waveform,
                            progress=lambda v, m: report_ep(0.53 + 0.01 * v, m),
                            maximum_silence_seconds=self.options.silence_split_seconds,
                            forbidden_joins=base_raw_blocked,
                        )
                        self._candidate_cut_anchors = tuple(sorted(shot_cuts))
                        single_speaker_parts = self._split_micro_window_changes(
                            clean_joined, verifier, None, target_waveform,
                            progress=lambda v, m: report_ep(0.54 + 0.02 * v, m),
                        )
                        shared_change_points = tuple(self._speaker_change_points)
                        base_cut_anchors = tuple(sorted(set(shot_cuts) | set(shared_change_points)))
                        self._subtitle_guide = guide_for_tracks

                    # Episode-long shared cache dict preserved across all roles + discovery.
                    self._episode_shared_caches = {}
                    named_outputs: dict[str, tuple[list[common.CandidateSentence], list[common.CandidateSentence],
                                                   dict | None, dict | None]] = {}
                    named_claimed_spans: list[common.TimeSpan] = []
                    role_vetoes = {}
                    excluded = [common.TimeSpan(*sp) for sp in self.options.user_excluded_spans]
                    export_blocks = [*base_raw_blocked, *(track2_extra_singing or ()), *(track2_extra_overlap or ())]
                    remaining_speech = list(single_speaker_parts if diarize else clean_atomic_spans)
                    padding_only_speech = list(precomputed_cue_spans or ()) if diarize else []
                    review_cuts = set(shared_change_points) if diarize else set()

                    try:
                        # ── Pass 1: Named Target Characters (1 or N) ──
                        if role_specs:
                            from .dual_track import run_tracks
                            from .s05_identity import IdentityInput

                            role_profiles = {}
                            for role_idx, role in enumerate(role_specs):
                                report_ep(0.56 + 0.16 * role_idx / len(role_specs), f"识别角色 [{role.name}]")
                                r_clips, r_raw_clips = role_clips[role.name]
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
                                role_profiles[role.name] = (r_profile, r_exclusions)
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
                                self._active_cross_bank = cross_banks.get(role.name, ())
                                self._last_episode_cross_vectors = ()
                                self._last_episode_cross_context = None
                                self._direct_identity_blocks = set()

                                role_rejected = [replace(c, diagnostics=dict(c.diagnostics)) for c in base_rejected]
                                id_res = run_tracks(
                                    IdentityInput(
                                        self, target_waveform, list(single_speaker_parts), vad_spans, verifier,
                                        r_profile, r_exclusions, role_rejected, stem, r_clips,
                                        mutual_neg_clips, raw_original, source_sha, f"{ep_job_id}_{role.name}", report_ep,
                                        source_name=target.name,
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
                                role_accepted = guard_merged_selection(self, list(id_res.accepted), role_rejected)
                                review_cuts.update(self._speaker_change_points)
                                role_vetoes[role.name] = self._direct_identity_blocks
                                # The next role resets the physical masks to the acoustic track.
                                export_blocks.extend(self._raw_blocked_spans)
                                remaining_speech.extend(id_res.review_spans)
                                if excluded:
                                    kept = []
                                    for cand in role_accepted:
                                        if any(min(cand.end, b.end) > max(cand.start, b.start) for b in excluded):
                                            cand.accepted = False
                                            cand.reject_reason = "用户标记为非目标区间"
                                            role_rejected.append(cand)
                                        else:
                                            kept.append(cand)
                                    role_accepted = kept
                                named_outputs[role.name] = (
                                    role_accepted, role_rejected, self._cluster_report, self._stage_audit,
                                )
                                if self.options.cluster_cross_episode_pool:
                                    pending_cross_vectors[role.name] = (
                                        self._last_episode_cross_vectors, self._last_episode_cross_context,
                                    )

                            if len(role_specs) >= 2:
                                def reverify(name, candidate, start, end):
                                    return _reverify_named_crop(
                                        self, verifier, target_waveform, *role_profiles[name], candidate, start, end,
                                    )

                                role_losses = _resolve_named_overlaps(
                                    named_outputs, self.options.min_output_seconds, reverify=reverify,
                                )

                            for role in role_specs:
                                for cand in named_outputs[role.name][0]:
                                    named_claimed_spans.append(common.TimeSpan(cand.start, cand.end))

                        # ── Pass 2: Remaining / Zero-Ref Discovery (with Global Hard Exclusions) ──
                        discovered_clusters: list[_DiscoveredSpeakerCluster] = []
                        # Named roles already include these rejections in their individual audits.
                        discovery_rejected = list(base_rejected) if diarize and not role_specs else []
                        if effective_export_all:
                            report_ep(0.74, "无监督发现其余人物并执行全局硬排除")
                            pool_spans = list(single_speaker_parts)
                            support = (precomputed_cue_audit or {}).get("vad_speech_spans")
                            if support:
                                extra = self._subtract_claimed_spans(
                                    support, [*pool_spans, *base_raw_blocked, *guide_for_tracks.overlapping_speech_spans()],
                                    self.options.min_output_seconds,
                                )
                                if extra:
                                    self._candidate_cut_anchors = base_cut_anchors
                                    pool_spans.extend(self._split_micro_window_changes(
                                        extra, verifier, None, target_waveform,
                                        progress=lambda v, m: report_ep(0.74 + 0.01 * v, m),
                                    ))
                                    review_cuts.update(self._speaker_change_points)
                                    self._speaker_change_points = tuple(sorted(review_cuts))
                                    pool_spans.sort(key=lambda s: (s.start, s.end))
                            if excluded:
                                pool_spans = [
                                    sp for sp in pool_spans
                                    if not any(min(sp.end, b.end) > max(sp.start, b.start) for b in excluded)
                                ]
                            remaining_pool = self._subtract_claimed_spans(
                                pool_spans, named_claimed_spans, self.options.min_output_seconds
                            )
                            remaining_pool = self._prepare_discovery_pool_spans(
                                remaining_pool, target_waveform, verifier, guide_for_tracks, discovery_rejected,
                                min_output_seconds=self.options.min_output_seconds,
                            )
                            remaining_pool = _carve_discovery_track2(
                                remaining_pool, target_waveform, discovery_rejected,
                                track2_extra_overlap=track2_extra_overlap,
                                track2_extra_singing=track2_extra_singing, use_singing=use_singing,
                                min_output_seconds=self.options.min_output_seconds,
                            )
                            padding_only_speech.extend(remaining_pool)
                            discovered_clusters = self._discover_remaining_speakers(
                                remaining_pool,
                                target_waveform,
                                verifier,
                                self._episode_shared_caches,
                                exclusion_bank,
                                discovery_rejected,
                                min_output_seconds=self.options.min_output_seconds,
                            )
                            if use_singing and discovered_clusters and singing_detector is None:
                                singing_detector = common.pooled_encoder(common.SingingDetector, self.device, common.PANNS_MODEL)
                            discovered_clusters = _review_discovery(
                                discovered_clusters, target_index, target_waveform, singing_detector,
                                self.options.singing_threshold, discovery_rejected,
                                raw_waveform=raw_target_waveform,
                            )
                            # The online gallery may join several local clusters into one preview.
                            _save_discovery_state(discovery_root, target_index, discovered_clusters)
                            next_spk_id = self._link_discovered_speakers_across_episodes(
                                discovered_clusters, gallery, next_spk_id, reserved=reserved_labels,
                            )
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
                    if diarize:
                        del feature_buses
                    common.MODEL_POOL.evict_all_gpu()
                    gc.collect()

                    # ── Pass 3: Single Batched Whisper STT on ALL Exported Clips ──
                    speaker_bundles: list[dict] = []
                    if not diarize:
                        if self.options.use_singing_detector and subtitle_track_enabled:
                            excluded.extend(guide_for_tracks.lyrics_spans())
                        clean, _ = common.carve_tainted_spans(clean_atomic_spans, excluded, minimum_seconds=0.25, padding=0.0)
                        speaker_bundles.append({
                            "speaker_label": "", "kind": "preprocess",
                            "root_rel": Path(ep_dir_name) if target_count > 1 else Path("."),
                            "accepted": self._preprocess_sentences(clean, [*base_raw_blocked, *excluded], target_duration),
                            "rejected": base_rejected, "role_refs": (), "seed_affinities": {},
                            "cluster_report": None, "stage_audit": None,
                        })
                    for role in role_specs:
                        acc, rej, cluster_report, stage_audit = named_outputs[role.name]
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
                                "cluster_report": cluster_report,
                                "stage_audit": stage_audit,
                                "role_refs": role.references,
                                "seed_affinities": {},
                            }
                        )

                    for clust in discovered_clusters:
                        # Export may remove or split turns. Keep the evidence aligned with member_vectors.
                        c_acc = list(clust.candidates)
                        seeds = _seed_affinities(clust)
                        for cand, sc in _strict_zip(c_acc, clust.member_scores):
                            cand.speaker_score = cand.window_min_score = cand.window_p20_score = float(sc)
                            cand.diagnostics.update(speaker_label=clust.speaker_label,
                                                    speaker_kind="minor" if clust.is_minor else "discovered")
                        speaker_bundles.append(
                            {
                                "speaker_label": clust.speaker_label,
                                "kind": "minor" if clust.is_minor else "discovered",
                                "root_rel": (other_prefix / clust.speaker_label / ep_dir_name),
                                "accepted": c_acc,
                                "rejected": [],
                                "cluster_report": None,
                                "stage_audit": None,
                                "role_refs": (),
                                "seed_affinities": {c.diagnostics["discovery_turn_key"]: seeds[id(c)]
                                                    for c in c_acc if id(c) in seeds},
                            }
                        )

                    all_stt_candidates = [c for bundle in speaker_bundles for c in bundle["accepted"]]
                    fragments = ()
                    if not self.options.use_stt:
                        for candidate in all_stt_candidates:
                            candidate.text = candidate.whisper_text = ""
                    elif all_stt_candidates:
                        report_ep(0.78, f"批量 ASR 转写：共 {len(all_stt_candidates)} 句（全部人物一次完成）")
                        fragments = self._transcribe_spans(
                            stem,
                            [common.TimeSpan(c.start, c.end) for c in all_stt_candidates],
                            progress=lambda value, message: report_ep(0.78 + 0.12 * value, message),
                            waveform=target_waveform,
                        )
                        attach_episode_transcripts(all_stt_candidates, fragments, forced_language=self.options.stt_language,
                                                   normalize_punctuation=not diarize)
                    if all_stt_candidates:
                        all_stt_candidates = _finalize_speaker_transcripts(
                            self, speaker_bundles, fragments, target_waveform,
                            progress=lambda _value, message: report_ep(.90, message))
                    self._finish_transcripts(all_stt_candidates, guide_for_tracks,
                                             lambda value, message: report_ep(.90 + .02 * value, message))

                    # Pad once across all roles, including minor speakers. Discovery
                    # keys stay tied to the original evidence during resume/regroup.
                    rejected_speech = [c for bundle in speaker_bundles for c in bundle["rejected"]]
                    pad_limits = _role_padding_limits(named_outputs, role_vetoes) if self.options.pad_seconds else ()
                    apply_safe_export_padding(
                        all_stt_candidates, target_waveform, pad_seconds=float(self.options.pad_seconds),
                        blocked_spans=[*export_blocks, *excluded, *discovery_rejected],
                        other_speech_spans=[*remaining_speech, *padding_only_speech, *rejected_speech, *discovery_rejected],
                    )
                    for candidate, low, high in pad_limits:
                        if candidate.start < low or candidate.end > high:
                            candidate.start = max(candidate.start, low)
                            candidate.end = min(candidate.end, high)
                            candidate.diagnostics["export_safe_pad"].update(
                                to=[round(candidate.start, 4), round(candidate.end, 4)], role_veto_clamped=True)

                    remaining = []
                    if diarize and self.options.export_all_sentences and not effective_export_all:
                        remaining = remaining_sentences(
                            self, remaining_speech, all_stt_candidates, [*export_blocks, *excluded],
                            stem, target_waveform, guide_for_tracks,
                            lambda value, message: report_ep(.92 + .02 * value, message),
                            change_points=review_cuts,
                        )
                        if remaining:
                            # One review bundle per episode, outside all named training directories.
                            speaker_bundles.append({
                                "speaker_label": "", "kind": "remaining",
                                "root_rel": episode_directory(target_index, target_paths, kind="remaining"),
                                "accepted": [], "rejected": remaining, "role_refs": (), "seed_affinities": {},
                                "cluster_report": None, "stage_audit": None,
                            })

                    # ── Pass 4: Shared-Master In-Memory Parallel Export ──
                    from ..audio_mastering import prepare_masters
                    ep_master_dir = shared_masters_root / ep_dir_name
                    if not diarize:
                        ep_master_dir = batch_dir / ep_dir_name if target_count > 1 else batch_dir
                    _check_directory(batch_dir.resolve(), ep_master_dir.absolute())
                    shared_master_paths = prepare_masters(
                        stem,
                        target,
                        ep_master_dir,
                        self.options.export_sample_rate,
                        preserve_stem=bool(not diarize or self.options.cleanup_work or self.options.export_sample_rate > 16000 or effective_export_all or len(role_specs) > 1),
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
                    episode_media = {"target": target.name, "target_index": target_index, "source_media": str(target)}
                    if audio_stream_index is not None:
                        episode_media["audio_stream_index"] = int(audio_stream_index)
                    for bundle in speaker_bundles:
                        spk_label = bundle["speaker_label"]
                        spk_kind = bundle["kind"]
                        dest_rel = Path(bundle["root_rel"])
                        acc = bundle["accepted"]
                        rej = bundle["rejected"]
                        if not acc and not rej:
                            continue
                        dest_dir = batch_dir.resolve() / dest_rel
                        _check_directory(batch_dir.resolve(), dest_dir)
                        # Pending output was cleared before any masters were generated.
                        # Never erase a role that happens to share a review directory's name.
                        dest_dir.mkdir(parents=True, exist_ok=spk_kind == "preprocess")
                        if spk_kind == "target" and bundle["role_refs"]:
                            r_clips, _ = role_clips[spk_label]
                            save_training_context(dest_dir, target, r_clips, identity_references=bundle["role_refs"],
                                                  source_sha256=source_sha)
                        self._subtitle_guide = guide_for_tracks
                        manifest_f, srt_f, _ = self._write_outputs(
                            acc,
                            rej,
                            stem,
                            target.name,
                            {"output": dest_dir},
                            progress=lambda v, m: report_ep(0.94 + 0.05 * v, f"[{spk_label}] {m}"),
                            create_archive=False,
                            source_media=target,
                            audio_stream_index=audio_stream_index,
                            preloaded_stem=preloaded_stem,
                            shared_master_paths=shared_master_paths,
                            cluster_report=bundle["cluster_report"],
                            stage_audit=bundle["stage_audit"],
                            export_video_override=self.options.export_video_clips and (
                                spk_kind in {"target", "preprocess"}
                                or (mode in {"zero_ref", "target_plus_all"} and spk_kind in {"discovered", "minor"})
                            ),
                        )
                        stat = speaker_stats.setdefault(
                            (spk_kind, spk_label),
                            {
                                "speaker_label": spk_label,
                                "kind": spk_kind,
                                "rel_dir": (Path(spk_label) if spk_kind == "target" else other_prefix / spk_label).as_posix().lstrip("./"),
                                "accepted_count": 0,
                                "total_duration": 0.0,
                                "top_seeds": [],
                            },
                        ) if diarize and spk_kind != "remaining" else None
                        for sent in [*acc, *rej]:
                            sent.diagnostics["target_name"] = target.name
                            for field_name in ("audio_file", "text_file", "video_file"):
                                relative = getattr(sent, field_name)
                                if relative:
                                    setattr(sent, field_name, (dest_rel / relative).as_posix())
                        for sent in acc:
                            rec = common._manifest_record(sent)
                            rec.update(episode_media)
                            rec["speaker_label"] = spk_label
                            rec["speaker_kind"] = spk_kind
                            all_manifest_records.append(rec)
                            if stat is not None:
                                stat["accepted_count"] += 1
                                stat["total_duration"] = round(float(stat["total_duration"]) + sent.duration, 3)
                            seed_key = sent.diagnostics.get("discovery_parent_turn_key",
                                                            sent.diagnostics.get("discovery_turn_key"))
                            if seed_key in bundle["seed_affinities"]:
                                stat["top_seeds"].append(
                                    {
                                        "episode": target.name,
                                        "audio_file": sent.audio_file,
                                        "text": sent.text or sent.whisper_text,
                                        "start": round(sent.start, 3),
                                        "end": round(sent.end, 3),
                                        "duration": round(sent.duration, 3),
                                        "affinity": round(bundle["seed_affinities"][seed_key], 6),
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
                        if bundle["seed_affinities"]:
                            stat["top_seeds"].sort(key=lambda seed: (
                                1.5 <= seed.get("duration", 0.0) <= 6, seed.get("affinity", 0.0)
                            ), reverse=True)
                            del stat["top_seeds"][6:]
                        for sent in rej:
                            rec = common._manifest_record(sent)
                            rec.update(episode_media)
                            rec["speaker_label"] = spk_label
                            rec["speaker_kind"] = spk_kind
                            all_manifest_records.append(rec)
                        ep_accepted_total += len(acc)
                        ep_rejected_total += len(rej)
                        all_episode_results.append(
                            common.PipelineResult(ep_job_id, dest_dir, batch_dir / f"{ep_job_id}.zip", acc, rej, manifest_f, srt_f)
                        )

                    for sent in discovery_rejected:
                        sent.diagnostics.update(speaker_label="_excluded", speaker_kind="excluded")
                        rec = common._manifest_record(sent)
                        rec.update(episode_media)
                        rec["speaker_label"] = "_excluded"
                        rec["speaker_kind"] = "excluded"
                        all_manifest_records.append(rec)
                        ep_rejected_total += 1

                    _complete_episode(target_index, target, ep_accepted_total, ep_rejected_total,
                                      ep_rows_for_ui, remaining_count=len(remaining))
                    report_ep(1.0, f"文件完成，共保留 {ep_accepted_total} 句")
                finally:
                    s_wave = preloaded_stem = target_waveform = raw_target_waveform = None
                    named_outputs = speaker_bundles = None
                    self._release_episode_state()
                    finish_episode(self, verifier, feature_context, singing_detector,
                                   has_next=target_index < target_count, root=paths["root"], output=batch_dir)

            reorganize = not checkpoint.ready and effective_export_all and target_count >= 2
            if reorganize:
                progress(0.99, "全集归并人物并回捞零散句子")
                try:
                    local_clusters, minor_turns = _load_discovery_state(discovery_root, target_count)
                    _validate_discovery_exports(all_manifest_records, local_clusters, minor_turns, target_count)
                except (OSError, ValueError, TypeError, KeyError, IndexError, EOFError, common.zipfile.BadZipFile) as exc:
                    common.LOGGER.warning("跳过全集人物重整，保留逐集导出，发现证据缺失或无效：%s", exc)
                    progress(0.99, "历史发现证据缺失或无效，已保留逐集人物目录")
                    reorganize = False
            if reorganize:
                assignments, gallery, next_spk_id = _global_assignments(
                    local_clusters, minor_turns, target_count, reserved_labels,
                )
                snapshot = batch_dir / "_reorg_staging" / "_snapshot"
                snapshot.mkdir(parents=True)
                old_labels, new_labels = _stage_discovery_exports(
                    batch_dir, other_prefix, all_manifest_records, assignments, speaker_stats,
                    all_episode_results, target_paths,
                )
                _save_gallery(snapshot / gallery_npz.name, snapshot / gallery_json.name, gallery, next_spk_id)
                _write_snapshot("finalizing", completed_indexes, destination=snapshot, ready=True)
                _publish_reorganization(batch_dir, other_prefix, old_labels, new_labels)
            elif not checkpoint.ready:
                checkpoint.save("finalizing", completed_indexes, ready=True)
            archive_path = common.OUTPUT_ROOT / f"{batch_id}.zip"
            write_batch_archive(batch_dir, archive_path)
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
            progress(1.0, f"多人物批次完成：{len(speakers_sorted)} 个角色目录" if diarize else "音频分段处理完成")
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
            self._release_episode_state()
            common.MODEL_POOL.clear_task_state()
            common.MODEL_POOL.evict_all_gpu()
            if self.options.cleanup_work:
                cleanup_work(shared_refs_root, batch_dir)
