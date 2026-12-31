"""Freeze reviewed voices once, then replay production identity decisions without audio.

    python tests/benchmark_frozen_embeddings.py freeze --batch-dir output/BATCH --out hard.npz
    python tests/benchmark_frozen_embeddings.py eval --snapshot hard.npz --json-out before.json
    python tests/benchmark_frozen_embeddings.py eval --snapshot hard.npz --baseline before.json
    python tests/benchmark_frozen_embeddings.py self-test

Reviews use the Studio ordinal/filename binding. Optional review or row fields
include emotion, high_emotion, high_energy, same_va and true_speaker. A partial
review contributes separate good and wrong intervals. A wrong speaker's name
must be annotated explicitly. Predicted clusters never supply negative truth.

Each rate counts reviewed clips, not seconds or unreviewed parts of an episode.
Singing and overlap count as contamination. Discovery uses known speaker truth
and one-to-one matching within each episode. Absent denominators are null.
Only freeze imports the audio or model runtimes. Voiceprints remain sensitive.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))

from extractor.nextgen.cluster_runtime import ClusterAnalyzer
from extractor.nextgen.episode_manifold import CHANNELS
from extractor.nextgen.identity_cluster import TARGET_MARGIN_FLOOR, assign_target, cluster_turns
from extractor.nextgen.temporal_mining import TemporalMiner
from extractor.stages import discovery_clustering as discovery


SCHEMA = 1
RATE = 16000
LABELS = {"correct", "wrong", "singing", "overlap"}
METRICS = {
    "precision": "Precision / 纯度",
    "recall": "Recall / 召回率",
    "high_emotion_recall": "High-Emotion Recall / 高情绪召回率",
    "same_va_rejection_rate": "Same-VA Rejection Rate / 同声优拒收率",
    "discovery_cluster_purity": "Discovery Cluster Purity / 聚类纯度",
    "discovery_macro_f1": "Discovery Macro-F1",
}


def _read_json(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} 应为 JSON 对象")
    return data


def _json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        temp = Path(scratch) / "report.json"
        temp.write_bytes(_json_bytes(data))
        temp.replace(path)


def _snapshot_id(meta, matrices):
    digest = hashlib.sha256(_json_bytes(meta))
    for name in CHANNELS:
        values = matrices[name]
        digest.update(f"{name}:{values.shape}".encode("ascii"))
        digest.update(values.astype("<f4", copy=False).tobytes())
    return digest.hexdigest()


def _validate(meta, matrices):
    rows = meta["rows"]
    if meta["schema"] != SCHEMA or not rows or set(matrices) != set(CHANNELS):
        raise ValueError("快照版本、样本或声纹通道不完整")
    for name, matrix in matrices.items():
        if (matrix.dtype.kind != "f" or matrix.dtype.itemsize != 4 or matrix.ndim != 2
                or matrix.shape[0] != len(rows) or matrix.shape[1] < 2
                or not np.isfinite(matrix).all()
                or not np.allclose(np.linalg.norm(matrix, axis=1), 1., atol=1e-3)):
            raise ValueError(f"{name} 必须为每个样本提供一个有限、非零的 float32 单位向量")
    groups = {r["group"] for r in rows if r["label"] == "reference"}
    for i, row in enumerate(rows):
        if row["label"] not in LABELS | {"reference"} or not 0 < row["quality"]["duration"] < math.inf:
            raise ValueError(f"样本 {i} 标签或时长异常")
        if row["group"] is not None and row["group"] not in groups:
            raise ValueError(f"样本 {i} 缺少对应角色的参考声纹")
        if row["label"] != "reference" and not 0 <= row["start"] < math.inf:
            raise ValueError(f"样本 {i} 起点无效")
    if all(r["label"] == "reference" for r in rows):
        raise ValueError("没有可用的人工复核片段")


def _save(path, meta, matrices):
    matrices = {k: np.asarray(v, dtype="<f4") for k, v in matrices.items()}
    _validate(meta, matrices)
    signature = _snapshot_id(meta, matrices)
    sidecar = path.with_suffix(".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
        temp = Path(scratch) / "snapshot.npz"
        temp_json = temp.with_suffix(".json")
        np.savez_compressed(temp, **matrices)
        temp_json.write_bytes(_json_bytes(dict(meta, snapshot_id=signature)))
        # Restore the previous companion on a failed publication. A hard
        # interruption between the two replaces is also detected on load.
        previous = sidecar.read_bytes() if sidecar.exists() else None
        temp_json.replace(sidecar)
        try:
            temp.replace(path)
        except BaseException:
            if previous is None:
                sidecar.unlink()
            else:
                temp_json.write_bytes(previous)
                temp_json.replace(sidecar)
            raise
    return signature


def _load(path):
    meta = _read_json(path.with_suffix(".json"))
    signature = meta.pop("snapshot_id")
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != set(CHANNELS):
            raise ValueError("快照通道不匹配")
        matrices = {name: data[name] for name in CHANNELS}
    _validate(meta, matrices)
    if signature != _snapshot_id(meta, matrices):
        raise ValueError("快照与伴生 JSON 不匹配或内容已改变")
    return signature, meta, matrices


def _field(sources, *names):
    for source in sources:
        for key in names:
            if key in source and source[key] is not None:
                return source[key]
    return None


def _flag(value):
    return str(value).strip().casefold() in {"true", "1", "yes", "high", "是", "高"}


def _truth(row, review, label, identities):
    sources = [review, review.get("metadata") or {}, row, row.get("metadata") or {}]
    # Never interpret the model's same_va conflict diagnostics as a human label.
    speaker = _field(sources, "true_speaker", "ground_truth_speaker", "speaker_truth", "speaker_id")
    if speaker is None and label == "correct":
        speaker = _field([review], "speaker_label", "speaker")
    if review["label"] == "partial":
        speaker = _field(sources, "wrong_speaker") if label == "wrong" else _field(sources, "target_speaker")
    if speaker is None and label == "correct":
        speaker = row.get("speaker_label") or (row.get("diagnostics") or {}).get("speaker_label")
    speaker = "" if speaker is None else str(speaker).strip()
    known = speaker and not speaker.startswith("_") and label in {"correct", "wrong"}
    speaker_id = identities.setdefault(speaker, len(identities)) if known else None
    same_va = _flag(_field(sources, "same_va", "same_voice_actor", "same_va_rival"))
    sources.append(row.get("diagnostics") or {})
    emotion = str(_field(sources, "emotion", "emotion_label") or "").strip().casefold()
    expressive = {"angry", "anger", "excited", "shout", "shouting", "scream", "screaming",
                  "crying", "high", "高情绪", "激动", "愤怒", "呐喊", "喊叫", "尖叫", "哭喊"}
    high_energy = _flag(_field(sources, "high_energy", "is_high_energy", "energy_level"))
    high_emotion = (high_energy or emotion in expressive
                    or _flag(_field(sources, "high_emotion", "is_high_emotion"))
                    or _flag(_field(sources, "is_shout", "short_shout")))
    return dict(speaker=speaker_id, high_emotion=high_emotion, high_energy=high_energy,
                emotion=emotion if emotion in expressive | {"neutral", "calm", "平静"} else None,
                same_va=label == "wrong" and same_va)


def _references(batch, clip, row, state):
    from extractor.model_store import file_sha256
    from extractor.training_context import load_training_context

    if state.get("mode") == "zero_ref" or row.get("speaker_kind") in {"discovered", "minor"}:
        return ()
    directory = clip.parent
    while True:
        if (directory / "_training/context.json").is_file() or (directory / "cluster_report.json").is_file():
            return tuple(load_training_context(directory)["reference_paths"])
        if directory == batch or (directory / "manifest.json").is_file():
            break
        directory = directory.parent
    # A zero-reference speaker has no target profile. It can still contribute
    # to discovery. Never borrow the first role's reference for other roles.
    roles = state.get("target_roles") or []
    if roles:
        files = next((r["references"] for r in roles if r["name"] == row.get("speaker_label")), [])
    else:
        files = state.get("references") or state.get("reference_paths") or []
    refs = []
    for value in files:
        path = (batch / value).resolve()
        fingerprint = (state.get("input_fingerprints") or {}).get(str(path))
        if not path.is_file() or (fingerprint and file_sha256(path) != fingerprint["sha256"]):
            raise ValueError(f"参考音频缺失或已改变 {path}")
        refs.append(path)
    if not refs and state.get("mode", "single") in {"single", "multi_target"}:
        raise ValueError(f"{directory} 缺少目标参考音频，无法评估定向提取")
    return tuple(refs)


def _reviewed(batch):
    from launcher.corpus_worker import validate_review_audio
    from launcher.review_store import read_review
    from launcher.training_material import validated_rows

    manifest = _read_json(batch / "batch_manifest.json")
    state_path = batch / "batch_state.json"
    state = _read_json(state_path) if state_path.exists() else manifest
    if state.get("status", "completed") != "completed":
        raise ValueError("批次尚未完成")
    reviews = read_review(batch, preserve_fields=True).get("reviews", {})
    validate_review_audio(manifest, reviews)
    chosen = {key: item for key, item in reviews.items()
              if item.get("label") not in (None, "", "skip")
              and item.get("human_reviewed", not item.get("auto_trusted")) is True}
    if not chosen:
        raise ValueError("未找到与此批次对应的人工复核标注")
    rows = validated_rows(batch, manifest, chosen)
    missing = set(chosen) - {str(item[0]) for item in rows}
    if missing:
        raise ValueError(f"已标注音频缺失或不可复核，序号 {sorted(missing)[:10]}")
    return state, rows


def _filter_remaining(state, rows):
    """Review-only leftovers in a multi-target batch have no default reference role."""
    if state.get("mode") != "multi_target":
        return rows, 0
    roles = {role["name"] for role in state.get("target_roles") or () if role.get("references")}
    kept = []
    for item in rows:
        row = item[1]
        diagnostics = row.get("diagnostics") or {}
        remaining = row.get("speaker_kind") == "remaining" or diagnostics.get("remaining_sentence_export")
        if remaining and row.get("speaker_label") not in roles:
            continue
        kept.append(item)
    return kept, len(rows) - len(kept)


def _pieces(row, review, wave):
    from launcher.training_material import partial_intervals, partial_keep_segments

    if review["label"] != "partial":
        yield review["label"], 0., wave
        return
    for label, intervals in (("wrong", partial_intervals(row, review)),
                             ("correct", partial_keep_segments(row, review))):
        for start, end in intervals:
            yield label, start, wave[round(start * RATE):round(end * RATE)]


def _episode_source(batch, state, row, stem_path):
    from extractor.audio import load_mono, normalize_audio
    from extractor.model_store import file_sha256

    diagnostics = row.get("diagnostics") or {}
    aligned = _field([row, diagnostics], "aligned_raw_audio")
    if aligned and (batch / aligned).is_file():
        return load_mono(batch / aligned, RATE)
    if stem_path and stem_path.with_name("target_raw_16k.wav").is_file():
        return load_mono(stem_path.with_name("target_raw_16k.wav"), RATE)

    source = (_field([row, diagnostics], "source_media")
              or (state.get("source_media_map") or {}).get(row.get("target")))
    targets = state.get("targets") or []
    episode = int(row.get("target_index", 1))
    if not source and 1 <= episode <= len(targets) and isinstance(targets[episode - 1], str):
        source = targets[episode - 1]
    if not source or not (batch / source).is_file():
        return None
    source = (batch / source).resolve()
    fingerprint = (state.get("input_fingerprints") or {}).get(str(source))
    if fingerprint and file_sha256(source) != fingerprint["sha256"]:
        logging.warning("第 %s 集源媒体已改变，跳过原轨质量测量", episode)
        return None
    stream = _field([row, diagnostics], "audio_stream_index")
    if stream is None:
        stream = (state.get("audio_tracks") or {}).get(str(source))
    # Match the production stream selection, timeline alignment and downmix.
    with tempfile.TemporaryDirectory(prefix="voice_source_") as work:
        stereo = normalize_audio(source, Path(work) / "stereo.wav", audio_stream_index=stream)
        raw = normalize_audio(stereo, Path(work) / "raw.wav", sample_rate=RATE, stereo=False)
        return load_mono(raw, RATE)


def _physical_quality(wave, raw=None, noise_floor=None):
    from extractor.nextgen.quality_fusion import measure_quality

    quality = measure_quality(wave, 0., len(wave) / RATE, raw, noise_floor=noise_floor)
    quality["noise_floor"] = noise_floor
    quality["rms_db"] = 10 * math.log10(max(float(wave.square().mean()), 1e-12))
    return quality


class _EpisodeQuality:
    """Retain only the current episode's audio while freezing its reviewed intervals."""

    def __init__(self, batch, state, reviews):
        from extractor.audio import load_mono
        from extractor.nextgen.physiology import VocalTractGrid
        from extractor.nextgen.quality_fusion import estimate_noise_floor
        from launcher.training_material import _resolve_stem_for_row

        # A merged clip may be listed before an intact clip from the same episode.
        stem_path = None
        for _, row, clip, _, _ in reviews:
            stem_path = _resolve_stem_for_row(batch, row, clip)
            if stem_path:
                break
        try:
            self.stem = load_mono(stem_path, RATE) if stem_path else None
        except (OSError, RuntimeError, ValueError) as exc:
            logging.warning("干声 %s 不可用，改用导出片段测量质量：%s", stem_path, exc)
            self.stem = None
        try:
            self.raw = _episode_source(batch, state, row, stem_path)
        except (OSError, RuntimeError, ValueError) as exc:
            logging.warning("第 %s 集原轨不可用，跳过原轨质量测量：%s", row.get("target_index", 1), exc)
            self.raw = None
        self.noise_floor = estimate_noise_floor(self.stem if self.stem is not None else self.raw)
        self.grid = VocalTractGrid(self.stem) if self.stem is not None else None

    def measure(self, piece, start, guard, *, merged):
        from extractor.nextgen.physiology import vocal_tract_frames

        duration = len(piece) / RATE
        first = round(start * RATE)
        last = first + len(piece)
        # Edited composites have no contiguous source interval.
        aligned = not merged and self.stem is not None and last <= len(self.stem)
        wave = self.stem[first:last] if aligned else piece
        raw = self.raw[first:last] if not merged and self.raw is not None else None
        quality = _physical_quality(wave, raw, self.noise_floor)
        geometry = None
        if guard is not None and duration >= .8:
            frames = self.grid.query(start, start + duration) if aligned else vocal_tract_frames(piece)
            geometry = guard.assess_frames(frames)
        return quality, geometry


def _samples(batch, state, rows, skipped):
    from extractor.audio import load_mono
    from extractor.extraction_guards import VocalTractGeometryGuard

    episodes = defaultdict(list)
    for item in rows:
        episodes[int(item[1].get("target_index", 1))].append(item)
    groups, identities, directories, guards = {}, {}, {}, {}
    for episode, reviews in episodes.items():
        audio = _EpisodeQuality(batch, state, reviews)
        for ordinal, row, clip, _, review in reviews:
            key = (clip.parent, row.get("speaker_label"))
            if key not in directories:
                directories[key] = _references(batch, clip, row, state)
            refs = directories[key]
            if refs and refs not in groups:
                groups[refs] = len(groups)
                guards[refs] = VocalTractGeometryGuard(refs)
                for ref in refs:
                    yield dict(group=groups[refs], label="reference"), load_mono(ref, RATE)
            wave = load_mono(clip, RATE)
            if not bool(wave.isfinite().all()):
                raise ValueError(f"第 {ordinal} 段音频含 NaN 或 Inf")
            for label, offset, piece in _pieces(row, review, wave):
                # Anime's feature extractor requires 200 ms of non-silent input.
                if len(piece) < RATE // 5 or float(piece.square().mean()) < 1e-10:
                    skipped[label] += 1
                    continue
                truth = _truth(row, review, label, identities)
                start = float(row["start"]) + offset
                quality, geometry = audio.measure(piece, start, guards.get(refs),
                                                  merged=(row.get("diagnostics") or {}).get("is_merged_clip"))
                yield dict(ordinal=ordinal, episode=episode, group=groups.get(refs),
                           label=label, source_label=review["label"], start=start,
                           quality=quality, vocal_geometry=geometry, **truth), piece
        del audio


def _encoders(device):
    from extractor import config
    from extractor.model_pool import pooled_encoder
    from extractor.model_store import active_speaker_path, file_sha256
    from extractor.nextgen.anime_embedding import AnimeSpeakerOnnx, _MODEL_FILES
    from extractor.speaker import CAMPlusVerifier, SpeakerVerifier, WavLMSpeakerVerifier

    models = config.ASSET_ROOT / "models"
    specs = {
        "primary": (SpeakerVerifier, config.SV_MODEL, {}),
        "secondary": (CAMPlusVerifier, config.CAMPLUS_MODEL, {}),
        "tertiary": (WavLMSpeakerVerifier, active_speaker_path(config.WAVLM_SV_MODEL), {}),
    }
    for variant in ("char", "va"):
        specs["anime_" + variant] = (AnimeSpeakerOnnx, models / _MODEL_FILES[variant],
                                      dict(models_root=models, variant=variant))
    missing = [str(path) for _, path, _ in specs.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("冻结五通道缺少权重 " + ", ".join(missing))
    encoders = {k: pooled_encoder(factory, device, path, **kwargs)
                for k, (factory, path, kwargs) in specs.items()}
    return encoders, {k: file_sha256(path) for k, (_, path, _) in specs.items()}


def _encode(samples, encoders):
    from itertools import islice
    from extractor.nextgen.physiology import prosody_signature
    from extractor.nextgen.pyramid_batching import anime_batch

    rows, features = [], defaultdict(list)
    while True:
        batch = list(islice(samples, 32))
        if not batch:
            break
        waves = [wave for _, wave in batch]
        for row, wave in batch:
            if not bool(wave.isfinite().all()) or not len(wave):
                raise ValueError(f"第 {len(rows) + 1} 个样本为空或非有限值")
            quality = row.get("quality") or _physical_quality(wave)
            prosody = prosody_signature(wave)
            rows.append(dict(row, quality=quality, prosody=None if prosody is None else prosody.tolist()))
        for name in ("primary", "secondary", "tertiary"):
            features[name].extend(encoders[name]._embeddings_from_waveforms(waves).detach().cpu().numpy())
        pairs = anime_batch((encoders["anime_char"], encoders["anime_va"]), waves)
        for i, pair in enumerate(pairs):
            if pair is None:
                raise ValueError(f"第 {len(rows) - len(batch) + i + 1} 个样本未得到有效的动漫声纹")
            features["anime_char"].append(pair[0])
            features["anime_va"].append(pair[1])
        print(f"已提取 {len(rows)} 个样本的五通道声纹", flush=True)
    return rows, features


def freeze(batch, out):
    from launcher.runtime_profile import collect_cuda_dll_dirs

    if out.suffix.lower() != ".npz":
        raise ValueError("--out 必须使用 .npz 扩展名")
    sidecar = out.with_suffix(".json")
    if sidecar.exists() and "snapshot_id" not in _read_json(sidecar):
        raise ValueError(f"伴生文件会覆盖其他用途的 JSON，请更改 --out 路径 {sidecar}")
    batch = batch.resolve()
    state, reviewed = _reviewed(batch)
    reviewed, skipped_remaining_count = _filter_remaining(state, reviewed)
    print(f"跳过无参考角色的剩余句 skipped_remaining_count={skipped_remaining_count}", flush=True)
    if not reviewed:
        raise ValueError("人工复核记录全部为无归属的剩余句，没有可冻结的样本")
    skipped = Counter()
    with tempfile.TemporaryDirectory(prefix="voice_freeze_") as work:
        assets = Path(os.environ.get("VOICE_EXTRACT_ASSET_ROOT") or ROOT.parents[1] / "resource").expanduser()
        os.environ.update(VOICE_EXTRACT_ASSET_ROOT=str(assets.resolve()), VOICE_EXTRACT_CACHE_ROOT=work,
                          HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        dlls = collect_cuda_dll_dirs(Path(sys.executable))
        os.environ["PATH"] = os.pathsep.join([*map(str, dlls), os.environ.get("PATH", "")])
        import torch
        from extractor.model_pool import MODEL_POOL

        try:
            encoders, weights = _encoders("cuda" if torch.cuda.is_available() else "cpu")
            rows, features = _encode(_samples(batch, state, reviewed, skipped), encoders)
        finally:
            try:
                MODEL_POOL.clear_task_state()
            finally:
                MODEL_POOL.clear()
    meta = dict(schema=SCHEMA, rows=rows, weights=weights, skipped=dict(skipped),
                skipped_remaining_count=skipped_remaining_count)
    signature = _save(out, meta, features)
    print(f"已冻结 {out} 和 {out.with_suffix('.json')}，快照 {signature[:12]}")
    print("样本", dict(Counter(r["label"] for r in rows)), "过短或静音未计入", dict(skipped))


@dataclass(frozen=True)
class _Reference:
    index: int

    @property
    def name(self):
        return f"ref_{self.index}"


class FrozenAnalyzer(ClusterAnalyzer):
    """Supply stored views to the production profile, evidence and scoring code."""

    # TemporalMiner reads its quality cache only for waveform-backed probes.
    # The sentinel makes an accidental PCM read fail instead of fabricating silence.
    waveform = object()
    relative_window_energy = None

    def __init__(self, matrices, references, intervals, rows):
        self.matrices = matrices
        self.references = [_Reference(i) for i in references]
        self.negative_groups = ()
        self.intervals = intervals
        self.rows = rows
        self.tertiary = matrices["tertiary"]
        self.anime_encoders = (matrices["anime_char"], matrices["anime_va"])
        self.progress = logging.getLogger(__name__).debug
        self.profile, self.negatives = self._profiles()

    def _pair(self, i):
        return self.matrices["primary"][i], self.matrices["secondary"][i]

    def _file_embedding(self, ref):
        return self._pair(ref.index)

    def _file_embedding3(self, ref):
        return self.tertiary[ref.index]

    def _anime_references(self, paths):
        return range(len(paths)), [tuple(view[ref.index] for view in self.anime_encoders) for ref in paths]

    def embed(self, start, end):
        return self._pair(self.intervals[start, end])

    def embed3(self, start, end):
        return self.tertiary[self.intervals[start, end]]

    def embed_anime(self, start, end):
        return tuple(view[self.intervals[start, end]] for view in self.anime_encoders)

    def reference_prosody(self):
        return [self.rows[r.index]["prosody"] for r in self.references if self.rows[r.index].get("prosody") is not None]

    def prosody(self, start, end):
        contour = self.rows[self.intervals[start, end]].get("prosody")
        return None if contour is None else np.asarray(contour, dtype=float)

    def vocal_geometry_evidence(self, start, end):
        return self.rows[self.intervals[start, end]].get("vocal_geometry")


def _identity_decision(analyzer, miner, turn, quality):
    if not turn.usable or miner.dominance_conflict:
        return False
    span = (turn.start, turn.end)
    miner.quality_cache[span] = dict(quality, competitors=len(miner.competitors))
    # One production probe per reviewed interval, with no smoothing across unrelated clips.
    decision, = miner._check([span], analyzer.profile)
    if not math.isfinite(decision["llr"]):
        raise ValueError(f"区间 {span} 产生非有限判定分数")
    return decision["accepted"]


def _identity_predictions(rows, matrices):
    refs, episodes = defaultdict(list), defaultdict(list)
    for i, row in enumerate(rows):
        if row["label"] == "reference":
            refs[row["group"]].append(i)
        elif row["group"] is not None:
            episodes[row["group"], row["episode"]].append(i)
    predictions = {}
    for (group, episode), indexes in episodes.items():
        intervals = {}
        for i in sorted(indexes, key=lambda j: rows[j]["start"]):
            start = rows[i]["start"]
            span = (start, start + rows[i]["quality"]["duration"])
            if span in intervals:
                raise ValueError(f"角色组 {group} 第 {episode} 集有重复时间区间 {span}")
            intervals[span] = i
        analyzer = FrozenAnalyzer(matrices, refs[group], intervals, rows)
        turns = analyzer.evidence(list(intervals))
        assigned = assign_target(turns, cluster_turns(turns), analyzer.profile,
                                 margin_floor=TARGET_MARGIN_FLOOR, require_dominant=False)
        # TemporalMiner constructs EpisodeManifold and fits its independent
        # cohorts and same-VA rivals using only the episode and its references.
        miner = TemporalMiner(analyzer, turns, assigned, TARGET_MARGIN_FLOOR, (), None)
        for i, turn in zip(intervals.values(), turns):
            predictions[i] = _identity_decision(analyzer, miner, turn, rows[i]["quality"])
    return predictions


def _discover(indexes, rows, matrices):
    durations = [rows[i]["quality"]["duration"] for i in indexes]
    raw = [tuple(matrices[key][i] for key in ("primary", "secondary", "anime_char", "anime_va"))
           for i in indexes]
    anchors = [i for i, duration in enumerate(durations) if duration >= 1.5]
    if len(raw) < 15 or len(anchors) < 6:
        anchors = list(range(len(raw)))
    loose = sorted(set(range(len(raw))) - set(anchors))
    vectors = discovery.informative_views(raw, anchors)
    seeds = [discovery._DiscoveryGroup.from_members(i, [i], vectors) for i in anchors]
    groups = discovery.agglomerate(seeds, anchor=True)
    groups, conflicts = discovery.build_core_conflicts(groups, vectors)
    groups = discovery.agglomerate(groups, vectors=vectors, conflicts=conflicts)
    groups = discovery.consolidate_fragments(groups, vectors=vectors, conflicts=conflicts)
    adaptive = float(np.clip((sum(durations) - 60) / 60, 0., 1.)) if len(raw) >= 15 else 0.

    def supported(group):
        ids = group.member_ids
        return discovery.major_support(len(ids), sum(durations[i] for i in ids), adaptive, 2, 2.5)

    groups = discovery.reassign_outliers(groups, vectors, [g for g in groups if supported(g)], loose)
    majors = [g for g in groups if supported(g)]
    labels = {indexes[i]: g.cluster_id for g in majors for i in g.member_ids}
    for group in groups:
        if not supported(group):
            loose.extend(group.member_ids)
    for i in loose:
        labels[indexes[i]] = discovery.attach_loose(vectors[i], majors)
    return labels


def _discovery_metrics(rows, matrices):
    episodes = defaultdict(list)
    for i, row in enumerate(rows):
        if row["label"] != "reference":
            episodes[row["episode"]].append(i)
    known = {i: r["speaker"] for i, r in enumerate(rows) if r.get("speaker") is not None}
    counts = dict(discovery_labeled=len(known), discovery_speakers=len(set(known.values())))
    if counts["discovery_speakers"] < 2:
        return None, None, counts
    from scipy.optimize import linear_sum_assignment

    correct, f1_sum, speakers, unassigned = 0, 0., 0, 0
    for indexes in episodes.values():
        # Cluster every candidate before selecting the human-labeled subset.
        predicted = _discover(indexes, rows, matrices)
        truth = {i: known[i] for i in indexes if i in known}
        identities = {speaker: j for j, speaker in enumerate(sorted(set(truth.values())))}
        cluster_ids = sorted({predicted[i] for i in truth if predicted[i] is not None})
        clusters = {cluster: j for j, cluster in enumerate(cluster_ids)}
        speakers += len(identities)
        unassigned += sum(predicted[i] is None for i in truth)
        if not clusters:
            continue
        # Unassigned turns are misses. They cannot earn purity by forming
        # artificial singleton clusters. Unmatched speakers contribute zero F1.
        table = np.zeros((len(identities), len(clusters)), dtype=np.int64)
        totals = Counter(truth.values())
        for i, speaker in truth.items():
            if predicted[i] is not None:
                table[identities[speaker], clusters[predicted[i]]] += 1
        correct += int(table.max(axis=0).sum())
        support = np.array([totals[speaker] for speaker in identities])
        f1 = 2. * table / (support[:, None] + table.sum(axis=0))
        matched = linear_sum_assignment(-f1)
        f1_sum += float(f1[matched].sum())
    counts["discovery_unassigned"] = unassigned
    return correct / len(known), f1_sum / speakers, counts


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _measure(meta, matrices):
    rows = meta["rows"]
    predictions = _identity_predictions(rows, matrices)
    positives = {i for i in predictions if rows[i]["label"] == "correct"}
    accepted = {i for i, keep in predictions.items() if keep}
    emotional = {i for i in positives if rows[i]["high_emotion"]}
    same_va = {i for i in predictions if rows[i]["same_va"] and rows[i]["label"] == "wrong"}
    tp, fp = len(positives & accepted), len(accepted - positives)
    purity, f1, discovery_counts = _discovery_metrics(rows, matrices)
    if not predictions and purity is None:
        raise ValueError("没有目标参考，且缺少至少两位说话人的人工真值，无法计算指标")
    metrics = dict(
        precision=_ratio(tp, len(accepted)), contamination_rate=_ratio(fp, len(accepted)),
        recall=_ratio(tp, len(positives)), high_emotion_recall=_ratio(len(emotional & accepted), len(emotional)),
        same_va_rejection_rate=_ratio(len(same_va - accepted), len(same_va)),
        discovery_cluster_purity=purity, discovery_macro_f1=f1,
    )
    counts = dict(
        evaluated=len(predictions), positives=len(positives), accepted=len(accepted),
        true_positives=tp, false_positives=fp, false_negatives=len(positives) - tp,
        high_emotion=len(emotional), high_emotion_accepted=len(emotional & accepted),
        same_va=len(same_va), same_va_rejected=len(same_va - accepted),
        false_positives_by_label=dict(Counter(rows[i]["label"] for i in accepted - positives)),
        skipped=meta.get("skipped", {}), skipped_remaining_count=meta.get("skipped_remaining_count", 0),
        **discovery_counts,
    )
    return metrics, counts


def _compare(metrics, baseline, max_drop):
    changes, regressions = {}, []
    for key in METRICS:
        old, new = baseline.get(key), metrics[key]
        if old is None:
            continue
        if type(old) not in (int, float) or not 0 <= old <= 1:
            raise ValueError(f"基线指标 {key} 必须在 0 到 1 之间")
        change = None if new is None else new - old
        changes[key] = change
        if change is None or change < -max_drop - 1e-12:
            regressions.append(key)
    if not changes:
        raise ValueError("基线中没有可比较的核心指标")
    return changes, regressions


def _display(value):
    return "N/A" if value is None else f"{value:.2%}"


def evaluate(snapshot, baseline=None, max_drop=.02, json_out=None):
    if not 0 <= max_drop <= 1:
        raise ValueError("--max-drop 应为 0 到 1 的绝对降幅")
    if json_out and json_out.resolve() in {p.resolve() for p in (snapshot, snapshot.with_suffix(".json"), baseline) if p}:
        raise ValueError("报告路径不能覆盖快照、伴生文件或基线")
    signature, meta, matrices = _load(snapshot)
    old = {}
    if baseline:
        previous = _read_json(baseline)
        if previous.get("snapshot_id", signature) != signature:
            raise ValueError("基线和当前快照不是同一批冻结样本")
        old = previous.get("metrics", previous)
        if not isinstance(old, dict):
            raise ValueError("基线 metrics 格式无效")
    metrics, counts = _measure(meta, matrices)
    changes, regressions = _compare(metrics, old, max_drop) if baseline else ({}, [])
    print(f"快照 {signature[:12]}，按人工复核片段统计，未标注片段不计入召回分母")
    for key, title in METRICS.items():
        detail = _display(metrics[key])
        if key in changes:
            change = changes[key]
            delta = "不可用" if change is None else f"{change * 100:+.3f} 个百分点"
            detail = f"{_display(old[key])} -> {detail}  ({delta})"
        print(f"{title}  {detail}" + ("  [退化]" if key in regressions else ""))
    print("误混率", _display(metrics["contamination_rate"]))
    print("样本统计", json.dumps(counts, ensure_ascii=False, sort_keys=True))
    if regressions:
        print(f"退化或指标缺失，允许下降 {max_drop:.2%}，涉及 {', '.join(regressions)}", file=sys.stderr)
    report = dict(schema=SCHEMA, snapshot_id=signature, metrics=metrics, counts=counts, changes=changes,
                  max_drop=max_drop, regressions=regressions)
    if json_out:
        _write_json(json_out, report)
    return report


def _synthetic():
    rng = np.random.default_rng(16303)
    rows = []
    matrices = defaultdict(list)
    # Three roles. The second and the target share a VA direction but
    # diverge in character timbre. Strong emotion changes the two SV views.
    axes = {k: np.linalg.qr(rng.normal(size=(48, 5)))[0].T for k in CHANNELS}

    def add(speaker, label, duration, emotion="neutral"):
        emotional = emotion != "neutral"
        quality = dict(duration=duration, snr_db=16. if emotional else 24.,
                       voiced_fraction=.69 if emotional else .92, rms_db=-12. if emotional else -20.)
        row = dict(group=0, label=label, quality=quality, prosody=None)
        if label != "reference":
            row.update(episode=1, start=3. * len(rows), speaker=speaker if label in {"correct", "wrong"} else None,
                       high_emotion=emotional, high_energy=emotional, emotion=emotion, same_va=speaker == 1)
        rows.append(row)
        for channel in CHANNELS:
            target, rival, other, shout, noise = axes[channel]
            if speaker == 0:
                shift = {"primary": .92, "secondary": 1.2, "anime_char": .58}.get(channel, .24)
                center = target + (shift * shout if emotional else 0.)
            elif speaker == 1:
                similarity = {"primary": .64, "secondary": .51, "tertiary": .85,
                              "anime_char": .04, "anime_va": .98}[channel]
                center = similarity * target + math.sqrt(1. - similarity ** 2) * rival
            else:
                center = other if label == "wrong" else other + .8 * noise
            vector = center + rng.normal(0., .035, target.size)
            matrices[channel].append(vector / np.linalg.norm(vector))

    for _ in range(3):
        add(0, "reference", 2.)
    for i in range(5):
        add(0, "correct", 1.8)
        add(1, "wrong", 1.65)
        add(2, "wrong", 1.9)
        if i < 3:
            add(0, "correct", (.42, .6, 1.15)[i], ("shout", "angry", "excited")[i])
    add(2, "singing", 1.6)
    add(2, "overlap", .8)
    return dict(schema=SCHEMA, rows=rows, synthetic=True), matrices


def _check_single_windows():
    # One reference gives primary/secondary floors of .58/.52. The first micro
    # probe passes only direct agreement, the second only the fused decision.
    direct = dict(primary=.54, secondary=.48, anime_va=0., tertiary=0.)
    fused = dict(primary=.49)
    probes = [direct, fused, {}]
    rows = [dict(group=0, label="reference", quality=dict(duration=2.))]
    for i, duration in enumerate((.6, .6, 2.), 1):
        rows.append(dict(group=0, label="correct", episode=i, start=0., quality=dict(duration=duration)))
    rows[-1]["vocal_geometry"] = {"extreme_conflict": True}
    matrices = {}
    for name in CHANNELS:
        cosines = [1., *(probe.get(name, 1.) for probe in probes)]
        matrices[name] = np.array([(x, math.sqrt(1. - x * x)) for x in cosines], dtype=np.float32)
    if _identity_predictions(rows, matrices) != {1: True, 2: True, 3: False}:
        raise RuntimeError("单窗直接判定、融合判定或声道几何冲突处理异常")


def self_test():
    _check_single_windows()
    state = dict(mode="multi_target", options=dict(export_all_sentences=True),
                 target_roles=[dict(name="Alice", references=["ref.wav"])])
    target = (1, dict(speaker_kind="target", speaker_label="Alice"))
    remaining = (2, dict(speaker_kind="remaining", speaker_label=""))
    kept, skipped = _filter_remaining(state, [target, remaining])
    if kept != [target] or skipped != 1:
        raise RuntimeError("多目标剩余句过滤异常")
    with tempfile.TemporaryDirectory(prefix="voice_benchmark_") as scratch:
        snapshot = Path(scratch) / "synthetic.npz"
        baseline = Path(scratch) / "baseline.json"
        meta, matrices = _synthetic()
        meta["skipped_remaining_count"] = skipped
        _save(snapshot, meta, matrices)
        first = evaluate(snapshot, json_out=baseline)
        repeat = evaluate(snapshot, baseline=baseline)
        if (first["metrics"] != repeat["metrics"] or repeat["regressions"]
                or set(repeat["changes"]) != set(METRICS)
                or repeat["counts"]["skipped_remaining_count"] != 1
                or repeat["counts"]["high_emotion"] != 3 or repeat["counts"]["same_va"] != 5):
            raise RuntimeError("确定性回放、子集统计或基线比较异常")
        # Exercise the strict drop boundary without altering a production score.
        _, failed = _compare(dict(first["metrics"], recall=.77, precision=.78),
                             dict(recall=.8, precision=.8), .02)
        if failed != ["recall"]:
            raise RuntimeError("退化阈值比较异常")
    print("PASS  单窗判定、剩余句统计、合成快照回放、基线比较和退化阈值检查通过")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    save = commands.add_parser("freeze", help="从已复核批次冻结五通道声纹和质量特征")
    save.add_argument("--batch-dir", type=Path, required=True)
    save.add_argument("--out", type=Path, required=True)
    score = commands.add_parser("eval", help="不加载模型，回放冻结快照")
    score.add_argument("--snapshot", type=Path, required=True)
    score.add_argument("--baseline", type=Path)
    score.add_argument("--max-drop", type=float, default=.02, help="允许的绝对降幅，默认 0.02 即 2 个百分点")
    score.add_argument("--json-out", type=Path)
    commands.add_parser("self-test", help="临时生成确定性多角色情绪样本并回放")
    args = parser.parse_args()
    try:
        if args.command == "freeze":
            freeze(args.batch_dir, args.out)
        elif args.command == "self-test":
            self_test()
        else:
            report = evaluate(args.snapshot, args.baseline, args.max_drop, args.json_out)
            return int(bool(report["regressions"]))
    except (ValueError, KeyError, OSError, TypeError, RuntimeError) as exc:
        print(f"FAIL  {args.command}  {type(exc).__name__}  {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
