"""s07 export responsibilities; composed by ExtractionPipeline."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
import csv
import hashlib
import io
import json
import logging
import os
import re
import shutil
import tempfile
import zipfile
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from .. import pipeline_common as common

_UNSET = object()
_BATCH_FILES = ("batch_manifest.json", "batch_manifest.csv", "batch_transcript.srt")
_EPISODE_FILES = ("manifest.json", "manifest.csv", "transcript.srt", "remaining_manifest.json",
                  "stage_audit.json", "cluster_report.json")
_MEDIA_FOLDERS = {
    "audio_file": {"audio", "remaining_audio", "rejected_audio"},
    "text_file": {"text", "remaining_text"},
    "video_file": {"video"},
}
_STT_FIELDS = ("language_code", "word_timestamps", "detected_language")


def _atomic_write_text(dest: Path, text: str, encoding: str = "utf-8") -> None:
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_text(text, encoding=encoding)
    os.replace(tmp, dest)


def _write_manifest_csv(dest: Path, records: list[dict], *, mode: str = "", refresh: bool = False) -> None:
    fields = [
        "audio_file", "text_file", "video_file", "text", "language",
        "start", "end", "speaker_score", "window_min_score", "window_p20_score",
        "speaker_vote_ratio", "window_vote_ratio", "speaker_threshold",
        "overlap_score", "singing_score", "quality_grade", "snr_db",
        "accepted", "reject_reason",
    ]
    if mode:
        fields[:0] = ["target"] if mode == "single" else ["speaker_label", "speaker_kind", "target"]

    def write(handle):
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    tmp = dest.with_name(dest.name + ".tmp")
    if refresh:
        buffer = io.StringIO(newline="")
        write(buffer)
        content = buffer.getvalue().encode("utf-8-sig")
        if dest.read_bytes() == content:
            return
        tmp.write_bytes(content)
    else:
        with tmp.open("w", encoding="utf-8-sig", newline="") as handle:
            write(handle)
    os.replace(tmp, dest)


def _srt_time(seconds: float) -> str:
    # ZIP-only recovery must not import pipeline_common and its model dependencies.
    minutes, millis = divmod(round(max(0.0, float(seconds)) * 1000), 60_000)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{millis // 1000:02d},{millis % 1000:03d}"


def _write_transcript_files(directory: Path, records: list[dict], *, mode: str = "", refresh: bool = False) -> None:
    prefix = "batch_" if mode else ""
    csv_path = directory / f"{prefix}manifest.csv"
    if not refresh or csv_path.is_file():
        _write_manifest_csv(csv_path, records, mode=mode, refresh=refresh)
    srt_path = directory / f"{prefix}transcript.srt"
    if refresh and not srt_path.is_file():
        return
    parts = []
    for row in records:
        if not row.get("accepted"):
            continue
        text = row.get("text")
        if not text and not _has_transcript(row):
            text = row.get("whisper_text") or ""
        if mode:
            role = "" if mode == "single" else f"{row.get('speaker_label', '')} | "
            text = f"[{role}{row.get('target', '')}] {text}"
        parts.append(
            f"{len(parts) + 1}\n{_srt_time(row.get('start', 0.0))} --> {_srt_time(row.get('end', 0.0))}\n{text}\n"
        )
    content = "\n".join(parts)
    if not refresh or srt_path.read_text(encoding="utf-8") != content:
        _atomic_write_text(srt_path, content)


def _save_state(directory, state):
    _atomic_write_text(directory / "batch_state.json", json.dumps(state, ensure_ascii=False, indent=2))


def recover_batch_checkpoint(directory: Path) -> tuple[dict, dict]:
    """Replay interrupted publication only when resuming a writable batch."""
    staging = directory / "_reorg_staging"
    if staging.exists() or staging.is_symlink():
        from .multi_speaker import _resume_reorganization
        _resume_reorganization(directory)
    return load_batch_checkpoint(directory)


def _same_target_name(name: object, expected: str) -> bool:
    return isinstance(name, str) and os.path.normcase(name) == os.path.normcase(expected)


def load_batch_checkpoint(directory: Path) -> tuple[dict, dict]:
    """Read the committed prefix without publishing or cleaning staged files."""
    try:
        state = json.loads((directory / "batch_state.json").read_text(encoding="utf-8"))
        targets = state["targets"]
        done = state["completed_indexes"]
        mode = state.get("mode") or "single"
        if (state["batch_id"] != directory.name or state["status"] not in ("running", "finalizing")
                or mode not in ("single", "multi_target", "target_plus_all", "zero_ref", "stt_only", "preprocess")
                or not isinstance(targets, list) or not targets
                or not all(isinstance(p, str) and p for p in targets)
                or type(state["target_count"]) is not int or state["target_count"] != len(targets)
                or not isinstance(done, list) or len(done) > len(targets)
                or any(type(idx) is not int or idx != i for i, idx in enumerate(done, 1))
                or (state["status"] == "finalizing" and len(done) != len(targets))):
            raise ValueError("批次编号、模式、状态或完成索引无效")
        sources = [Path(p).resolve() for p in targets]
        target_set = set(sources)
        tracks = _track_map(state.get("audio_tracks", {}), target_set)
        _track_map(state.get("subtitle_tracks", {}), target_set)
        if (not isinstance(state.get("references"), list)
                or not isinstance(state.get("negative_groups"), list)
                or not isinstance(state.get("subtitles"), dict)
                or not isinstance(state.get("options"), dict)
                or not isinstance(state.get("remote_fingerprints", {}), dict)
                or not isinstance(state.get("disabled_subtitles", []), list)
                or not all(isinstance(group, list) for group in state["negative_groups"])
                or (mode == "single" and not state["references"])
                or (mode != "single" and not isinstance(state.get("target_roles"), list))
                or any(not isinstance(role.get("name"), str) or not isinstance(role.get("references"), list)
                       for role in state.get("target_roles", ()))
                or any(Path(p).resolve() not in target_set for p in
                       (*state["subtitles"], *state.get("disabled_subtitles", ())))):
            raise ValueError("批次参考音频、提取选项或字幕绑定无效")
        path = directory / "batch_manifest.json"
        if not done and not path.exists():
            return state, {}
        manifest = json.loads(path.read_text(encoding="utf-8"))
        summaries = manifest["targets"]
        if (manifest["batch_id"] != directory.name or (manifest.get("mode") or "single") != mode
                or manifest.get("target_count", len(targets)) != len(targets)
                or not isinstance(summaries, list) or not isinstance(manifest["sentences"], list)
                or not len(done) <= len(summaries) <= min(len(done) + 1, len(targets))
                or any(not _same_target_name(item["target"], Path(targets[i - 1]).name)
                       or item.get("target_index", i) != i
                       for i, item in enumerate(summaries, 1))):
            raise ValueError("批次清单与已提交集的顺序或数量不符")
        for row in manifest["sentences"]:
            idx = row.get("target_index")
            if idx is None and mode == "single":  # legacy single-role manifests
                continue
            if (type(idx) is not int or not 1 <= idx <= len(summaries)
                    or not _same_target_name(row.get("target"), summaries[idx - 1]["target"])):
                raise ValueError("批次句子清单的集号或来源无效")
            source = sources[idx - 1]
            if row.get("source_media") and Path(row["source_media"]) != source:
                raise ValueError(f"第 {idx} 集的源媒体与断点记录不符")
            if (source in tracks and row.get("audio_stream_index") is not None
                    and row["audio_stream_index"] != tracks[source]):
                raise ValueError(f"第 {idx} 集的音轨与断点记录不符")
        return state, manifest
    except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
        raise ValueError(f"无法恢复批次进度，已保留现有输出：{directory}（{exc}）") from exc


def archive_ready(state):
    # The last per-episode commit precedes global speaker regrouping.
    return state["status"] == "finalizing" and (
        state.get("archive_ready") is True or state["target_count"] == 1
        or (state.get("mode") or "single") not in ("zero_ref", "target_plus_all")
    )


def _input_fingerprints(state):
    from ..media_cache import file_fingerprint

    files = [*state["targets"], *state["references"], *state["subtitles"].values()]
    for role in state.get("target_roles", ()):
        files.extend(role["references"])
    for group in state["negative_groups"]:
        files.extend(group)
    return {str(p): file_fingerprint(p) for p in dict.fromkeys(Path(f).resolve() for f in files)}


def validate_batch_fingerprints(state):
    saved = state.get("input_fingerprints")
    if not isinstance(saved, dict) or not saved or any(
        not isinstance(item, dict) or not isinstance(item.get("sha256"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]) for item in saved.values()
    ):
        raise ValueError("断点缺少完整 SHA-256 指纹，旧版首尾采样无法验证文件内容，请新建批次")
    current = _input_fingerprints(state)
    if current != saved:
        changed = next(p for p in current.keys() | saved.keys() if current.get(p, _UNSET) != saved.get(p, _UNSET))
        raise ValueError(f"素材、参考音频或字幕的内容指纹已变更，拒绝混用断点结果：{changed}")
    return current


def remote_fingerprints(options, asr_api_config=None, llm_config=None, *, previous=None):
    """Bind only active endpoints, models and protocol modes. Keys may rotate."""
    def digest(config, normalize, mode=""):
        config = config or {}
        base = str(config.get("base_url") or "").strip()
        url = urlsplit(normalize(base) if base else "")
        port = url.port or (443 if url.scheme == "https" else 80)
        model = str(config.get("model") or "").strip()
        identity = (url.scheme, url.hostname, port, url.path, model, mode)
        return hashlib.sha256(json.dumps(identity).encode("utf-8")).hexdigest()

    current = {}
    if options.get("use_stt") and options.get("asr_engine") == "openai_api":
        from ..asr_backend import normalize_audio_transcriptions_url
        current["asr"] = digest(asr_api_config, normalize_audio_transcriptions_url)
    if options.get("use_stt") and options.get("use_llm_correction"):
        from ..llm_correction import normalize_chat_completions_url
        config = llm_config or {}
        mode = str(config.get("mode") or config.get("llm_mode") or "chat_completions").strip().lower()
        current["llm"] = digest(llm_config, normalize_chat_completions_url, mode)
    if previous is not None and previous != current:
        changed = sorted(k.upper() for k in previous.keys() | current.keys() if previous.get(k) != current.get(k))
        raise ValueError(f"断点批次的远端 {'、'.join(changed)} 服务地址、模型或模式已变更，拒绝混用已有结果")
    return current


def _content_options(options):
    from .. import pipeline_common as common

    runtime = {"cleanup_work", "cluster_embedding_cache", "device", "num_threads", "workers", "log_level"}
    values = {key: value for key, value in options.items() if key not in runtime}
    if (values.get("silence_max_seconds") is not None and "silence_split_seconds" in values
            and values["silence_max_seconds"] != values["silence_split_seconds"]):
        raise ValueError("断点批次的静音切分上限记录不一致")
    try:
        normalized = common.asdict(common.PipelineOptions(**values))
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError(f"无法核对断点批次的提取选项：{exc}") from exc
    for key in ("asr_model_path", "vocal_separator_path", "vocal_separator_config_path"):
        if normalized[key]:
            normalized[key] = str(Path(normalized[key]).expanduser().resolve())
    return normalized


def auto_select_audio_stream(target: Path) -> dict | None:
    from .. import pipeline_common as common

    if target.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg", ".opus", ".aac", ".wma", ".m4a"}:
        return None
    streams = common.probe_media_streams(target).get("audio") or []
    return common.select_default_audio_stream(streams) if len(streams) > 1 else None


def _track_map(tracks, targets):
    result = {}
    for name, index in tracks.items():
        path = Path(name).resolve()
        if path not in targets or type(index) is not int or index < 0:
            raise ValueError(f"音轨或字幕轨绑定无效：{name} #{index}")
        result[path] = index
    return result


class BatchCheckpoint:
    """One input contract for single-role, discovery and transcription batches."""

    def __init__(self, mode, targets, references, negative_groups, options, progress, *,
                 resume_batch_dir, reserved_batch_id, subtitles, audio_tracks, subtitle_tracks,
                 disabled_subtitles, roles=None, export_all=False, asr_api_config=None, llm_config=None,
                 effective_filters=None):
        from .. import pipeline_common as common
        from ..types import new_batch_id

        if len({target.name.casefold() for target in targets}) != len(targets):
            raise ValueError("同一批次的目标文件名不能重复，请重命名后再提取")
        self.manifest = {}
        saved = {}
        if resume_batch_dir is not None:
            self.directory = Path(resume_batch_dir).resolve()
            saved, self.manifest = recover_batch_checkpoint(self.directory)
            if ((saved.get("mode") or "single") != mode
                    or [Path(p).resolve() for p in saved["targets"]] != [p.resolve() for p in targets]):
                raise ValueError("断点批次与当前目标顺序或提取模式不一致，已保留现有输出")
            if "effective_filters" in saved and saved["effective_filters"] != effective_filters:
                raise ValueError("断点批次实际生效的前处理过滤器不一致，拒绝混用已有结果")
        else:
            self.directory = common.OUTPUT_ROOT / new_batch_id(reserved_batch_id)

        target_set = {p.resolve() for p in targets}
        try:
            old_audio = _track_map(saved.get("audio_tracks", {}), target_set)
            old_subs = _track_map(saved.get("subtitle_tracks", {}), target_set)
            self.audio_tracks = old_audio.copy() if audio_tracks is None else _track_map(audio_tracks, target_set)
            self.subtitle_tracks = old_subs if subtitle_tracks is None else _track_map(subtitle_tracks, target_set)
            self.disabled = {Path(p).resolve() for p in (
                saved.get("disabled_subtitles", ()) if disabled_subtitles is None else disabled_subtitles
            )}
            if not self.disabled <= target_set:
                raise ValueError("禁用字幕的目标不在本批次中")
            self.subtitles = common.validate_subtitle_bindings(
                targets, saved.get("subtitles") if subtitles is None else subtitles,
            )
        except (TypeError, AttributeError) as exc:
            raise ValueError("批次音轨或字幕绑定损坏，已保留现有输出") from exc
        for target in targets:
            key = target.resolve()
            if key not in self.subtitles and key not in self.subtitle_tracks and key not in self.disabled:
                external = common.discover_subtitle_for_target(target)
                if external is not None:
                    self.subtitles[key] = external.resolve()
            if key not in self.audio_tracks:
                selected = auto_select_audio_stream(target)
                if selected is not None:
                    self.audio_tracks[key] = int(selected["stream_index"])
                    progress(0.0, f"[{target.name}] 多音轨媒体：自动选择音轨 #{self.audio_tracks[key]}")

        def paths(items):
            return [str(Path(p).resolve()) for p in items]

        self.completed = list(saved.get("completed_indexes", ()))
        self.ready = bool(saved and archive_ready(saved))
        use_uvr = (effective_filters or {}).get("use_uvr", options.use_diarization or not options.use_stt)
        separator_fingerprint = ""
        if use_uvr:
            from ..vocal_separator import separator_cache_identity, separator_from_options

            separator_fingerprint = separator_cache_identity(separator_from_options(options))[0]
        self.state = {
            "batch_id": self.directory.name, "mode": mode, "target_count": len(targets),
            "targets": paths(targets), "references": paths(references),
            "negative_groups": [paths(group) for group in negative_groups],
            "subtitles": {str(k): str(v) for k, v in self.subtitles.items()},
            "subtitle_tracks": {str(k): v for k, v in self.subtitle_tracks.items()},
            "disabled_subtitles": sorted(paths(self.disabled)),
            "audio_tracks": {str(k): v for k, v in self.audio_tracks.items()},
            "options": common.asdict(options),
            "vocal_separator_fingerprint": separator_fingerprint,
        }
        if effective_filters is not None:
            self.state["effective_filters"] = effective_filters
        self.state["remote_fingerprints"] = remote_fingerprints(
            self.state["options"], asr_api_config, llm_config, previous=saved.get("remote_fingerprints"),
        )
        if roles is not None:
            self.state["target_roles"] = [{"name": r.name, "references": paths(r.references)} for r in roles]
            self.state["export_all_speakers"] = export_all
        if saved:
            if ("vocal_separator_fingerprint" in saved
                    and saved["vocal_separator_fingerprint"] != separator_fingerprint):
                raise ValueError("断点批次的人声分离模型权重或配置内容已变更，拒绝混用已有结果")
            original, current = _content_options(saved["options"]), _content_options(self.state["options"])
            changed = [key for key in original if original[key] != current[key]]
            if saved.get("export_all_speakers", False) != export_all:
                changed.append("export_all_speakers")
            if changed:
                raise ValueError(f"断点批次提取选项不一致，拒绝混用已有结果：{'、'.join(changed)}")
            if old_audio != self.audio_tracks:
                raise ValueError("断点批次音轨与当前选择不一致，已保留现有输出")
            if old_subs != self.subtitle_tracks or set(saved.get("disabled_subtitles", ())) != set(self.state["disabled_subtitles"]):
                raise ValueError("断点批次的字幕轨或禁用字幕设置不一致")
            try:
                if (paths(saved["references"]) != self.state["references"]
                        or [paths(g) for g in saved["negative_groups"]] != self.state["negative_groups"]
                        or [{"name": r["name"], "references": paths(r["references"])}
                            for r in saved.get("target_roles", ())] != self.state.get("target_roles", [])):
                    raise ValueError("断点批次的角色或正负参考音频不一致")
                bindings = {Path(k).resolve(): Path(v).resolve() for k, v in saved["subtitles"].items()}
                if bindings != self.subtitles:
                    raise ValueError("断点批次的外挂字幕绑定不一致")
                self.state["input_fingerprints"] = validate_batch_fingerprints(saved)
            except (KeyError, TypeError, AttributeError) as exc:
                raise ValueError("断点批次的输入记录损坏，已保留现有输出") from exc
        else:
            self.state["input_fingerprints"] = _input_fingerprints(self.state)
        self._target_mtimes = {path: Path(path).stat().st_mtime_ns for path in self.state["targets"]}
        if not saved:
            self.directory.mkdir(parents=True, exist_ok=False)
            self.save("running", [])

    def source_digest(self, target):
        """Reuse the digest read at batch start unless the source changed in the meantime."""
        path = target.resolve()
        fingerprint = self.state["input_fingerprints"][str(path)]
        stat = path.stat()
        if stat.st_size != fingerprint["size"] or stat.st_mtime_ns != self._target_mtimes[str(path)]:
            from ..media_cache import file_fingerprint
            if file_fingerprint(path) != fingerprint:
                raise ValueError(f"批次运行期间素材内容已更改：{path}")
        return fingerprint["sha256"]

    def save(self, status, done, *, destination=None, ready=False):
        self.state.update(status=status, completed_indexes=list(done))
        if status == "finalizing" and self.state["target_count"] > 1 and self.state.get("export_all_speakers"):
            self.state["archive_ready"] = ready
        _save_state(destination or self.directory, self.state)

    def clean_pending(self, target_paths=None):
        """Remove only batch-owned episode trees, never user data behind links."""
        if target_paths is None:
            target_paths = [Path(p) for p in self.state["targets"]]
        completed = set(self.completed)
        pending = {episode_directory(idx, target_paths).name
                   for idx in range(1, len(target_paths) + 1) if idx not in completed}
        if not pending:
            return
        root = self.directory.resolve()
        mode = self.state.get("mode") or "single"
        flat_episode = mode in ("preprocess", "stt_only") and len(target_paths) == 1
        role_dirs = {root / r["name"] for r in self.state.get("target_roles", ())}
        parents = set(role_dirs)
        if mode in ("single", "preprocess", "stt_only"):
            if not flat_episode:
                parents.add(root)
        else:
            parents.add(root / "_masters_ep")
            if mode == "multi_target" and self.state["options"].get("export_all_sentences"):
                parents.add(root / "_remaining")
        discovery = set()
        if self.state.get("export_all_speakers"):
            base = root / "其他人物" if role_dirs else root
            if base.is_dir():
                _check_directory(root, base)
                discovery = {p for p in base.iterdir()
                             if re.fullmatch(r"speaker_[0-9]{2,}|_minor_speakers", p.name) and p.is_dir()}
                parents.update(discovery)
        for parent in parents:
            if not parent.is_dir():
                continue
            _check_directory(root, parent)
            for child in parent.iterdir():
                if child.name in pending and child not in parents and child.is_dir():
                    _check_directory(root, child)
                    shutil.rmtree(child)
            if parent in discovery and parent.name.startswith("speaker_") and not any(parent.iterdir()):
                parent.rmdir()
        # A single undiarized episode exports directly into the batch root.
        if flat_episode:
            for name in set().union(*_MEDIA_FOLDERS.values(), {"_masters"}):
                dest = root / name
                if dest.is_dir():
                    _check_directory(root, dest)
                    shutil.rmtree(dest)
            for name in _EPISODE_FILES:
                (root / name).unlink(missing_ok=True)


def _check_directory(root, path):
    path.relative_to(root)
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f"批次输出目录不能是链接或越界路径：{path}")


def episode_directory(episode, targets, other_prefix=Path("."), kind="single", label=""):
    """Keep export, cleanup and ZIP-only recovery on the same model-free naming rule."""
    stem = re.sub(r"[^\w\-\u3040-\u30ff\u3400-\u9fff]+", "_", targets[episode - 1].stem)
    name = f"{episode:03d}_{stem.strip('_.')[:80] or 'target'}"
    if kind == "target":
        return Path(label) / name
    if kind == "remaining":
        return Path("_remaining") / name
    if kind in ("discovered", "minor"):
        return other_prefix / label / name
    if kind == "preprocess" and len(targets) == 1:
        return Path(".")
    return Path(name)


def _media_path(value) -> Path:
    return Path(str(value or "").replace("\\", "/"))


def _archive_layout(state, manifest):
    """Validate episode ownership before updating or archiving any batch files."""
    targets = [Path(p) for p in state["targets"]]
    single = (state.get("mode") or "single") == "single"
    prefix = Path("其他人物") if state.get("target_roles") else Path(".")
    episodes = {}
    files = {Path(name) for name in _BATCH_FILES}
    if single:
        for index, summary in enumerate(manifest["targets"], 1):
            episode = Path(summary["output_dir"])
            if len(episode.parts) != 1 or not episode.name.startswith(f"{index:03d}_"):
                raise ValueError(f"分集输出目录无效：{episode}")
            episodes[episode] = targets[index - 1].name
    for row in manifest["sentences"]:
        if row.get("speaker_kind") == "excluded":
            continue
        if single:
            index = row.get("target_index")
            episode = Path(manifest["targets"][index - 1]["output_dir"]) if index is not None else None
        else:
            label = row.get("speaker_label", "")
            kind = row.get("speaker_kind") or ("target" if label else "preprocess")
            if label and (Path(label).name != label or label in (".", "..")):
                raise ValueError(f"角色目录无效：{label}")
            episode = episode_directory(row["target_index"], targets, prefix, kind, label)
            episodes[episode] = targets[row["target_index"] - 1].name
        for field, folders in _MEDIA_FOLDERS.items():
            if not row.get(field):
                continue
            file = _media_path(row[field])
            owner = file.parent.parent
            if (file.anchor or ".." in file.parts or file.parent.name not in folders
                    or owner not in episodes or (episode is not None and owner != episode)):
                raise ValueError(f"切片路径不属于已提交的分集：{file}")
            files.add(file)
    return episodes, files


def _archive_members(directory, state, manifest):
    """Collect only media explicitly named in the committed sentence list."""
    episodes, files = _archive_layout(state, manifest)
    for episode in episodes:
        for name in _EPISODE_FILES:
            relative = episode / name
            if name == "manifest.json" or (directory / relative).is_file():
                files.add(relative)
    root = directory.resolve()
    for relative in sorted(files):
        file = root / relative
        if file.is_symlink() or file.resolve() != file or not file.is_file():
            raise ValueError(f"归档文件缺失或路径不安全：{relative}")
        yield file, relative


def write_batch_archive(batch_dir, archive_path, *, checkpoint=None):
    """Publish only a complete, CRC-checked archive without internal batch state."""
    if archive_path.is_symlink() or (archive_path.exists() and (
            archive_path.parent.resolve() != batch_dir.parent.resolve() or archive_path.name != f"{batch_dir.name}.zip")):
        raise FileExistsError(f"拒绝覆盖其他批次的压缩包：{archive_path}")
    state, manifest = checkpoint or recover_batch_checkpoint(batch_dir)
    if not archive_ready(state):
        raise ValueError("批次尚未完成分集提交或人物重整，不能归档")
    temporary = archive_path.with_suffix(".zip.tmp")
    temporary.unlink(missing_ok=True)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for file, relative in _archive_members(batch_dir, state, manifest):
                archive.write(file, relative)
        with zipfile.ZipFile(temporary, "r") as check:
            bad_entry = check.testzip()
            if bad_entry is not None:
                raise RuntimeError(f"批次压缩包校验失败：{bad_entry}")
        temporary.replace(archive_path)
        _save_state(batch_dir, {**state, "status": "completed"})
    except BaseException:
        try:
            temporary.unlink(missing_ok=True)
        except OSError as exc:
            logging.getLogger(__name__).warning("无法清理临时压缩包 %s：%s", temporary, exc)
        raise


def validate_completed_zip(archive: Path, state: dict) -> None:
    """Verify a finished ZIP against the same layout used by the writer, without opening source media."""
    if state.get("status") != "completed" or state.get("batch_id") != archive.stem:
        raise ValueError("ZIP 文件名与完成记录中的批次编号不一致")
    with zipfile.ZipFile(archive) as saved:
        manifest = json.loads(saved.read("batch_manifest.json"))
        targets = state["targets"]
        summaries = manifest["targets"]
        if (manifest.get("batch_id") != archive.stem
                or (manifest.get("mode") or "single") != (state.get("mode") or "single")
                or not isinstance(summaries, list) or not isinstance(manifest["sentences"], list)
                or not targets or len(summaries) != len(targets) or len(targets) != state["target_count"]
                or any(not _same_target_name(row["target"], Path(path).name)
                       for row, path in zip(summaries, targets))):
            raise ValueError("ZIP 内清单与完成记录不符")
        episodes, required = _archive_layout(state, manifest)
        required.update(episode / "manifest.json" for episode in episodes)
        if not {path.as_posix() for path in required}.issubset(saved.namelist()):
            raise ValueError("ZIP 缺少清单或清单列出的文件")
        bad_entry = saved.testzip()
        if bad_entry is not None:
            raise ValueError(f"ZIP 内容损坏：{bad_entry}")


def _zip_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.digest()


def publish_zip(archive: Path, output_root: Path) -> Path:
    """Publish an existing archive atomically, reusing identical copies even on a full disk."""
    size = archive.stat().st_size
    if not size:
        raise ValueError(f"空 ZIP，未发布：{archive}")
    staged = None
    digest = None
    number = 1
    try:
        while True:
            name = archive.name if number == 1 else f"{archive.stem}_{number}{archive.suffix}"
            destination = output_root / name
            if destination.is_symlink() or destination.exists():
                if not destination.is_symlink() and destination.is_file() and destination.stat().st_size == size:
                    digest = digest or _zip_sha256(archive)
                    if _zip_sha256(destination) == digest:
                        return destination
                number += 1
                continue
            if staged is None:
                with tempfile.NamedTemporaryFile(dir=output_root, prefix=f".{archive.name}.",
                                                 suffix=".part", delete=False) as handle:
                    staged = Path(handle.name)
                shutil.copyfile(archive, staged)
                if staged.stat().st_size != size:
                    raise OSError(f"ZIP 大小校验失败，未发布。原文件保留在 {archive}")
            try:
                os.link(staged, destination)
                return destination
            except FileExistsError:
                # Another publisher won this name. Recheck its contents before choosing a suffix.
                continue
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def _read_child_manifest(destination: Path, target_name: str) -> dict:
    child_manifest = destination / "manifest.json"
    try:
        if child_manifest.is_symlink():
            raise ValueError("分集清单不能是链接")
        data = json.loads(child_manifest.read_text(encoding="utf-8"))
        if (not isinstance(data.get("sentences"), list) or not _same_target_name(data.get("target"), target_name)
                or not all(isinstance(row, dict) for row in data["sentences"])):
            raise ValueError("分集清单的来源或句子记录异常")
        return data
    except (OSError, ValueError, AttributeError) as exc:
        raise ValueError(f"已提交集的清单丢失或损坏，拒绝覆盖：{child_manifest}") from exc


def _has_transcript(row: dict) -> bool:
    return not row.get("stt_pending") and isinstance(row.get("text"), str)


def _whisper_text(row: dict) -> str | None:
    whisper = row.get("whisper_text")
    return whisper if isinstance(whisper, str) else row.get("text")


def _restore_transcript(row: dict, saved: dict | None) -> bool:
    if saved is None:
        return False
    new_text = saved["text"]
    new_whisper = _whisper_text(saved)
    new_lang = saved.get("language") or saved.get("language_code") or row.get("language")
    transcript_changed = (
        new_text != row.get("text") or new_whisper != _whisper_text(row) or new_lang != row.get("language")
    )
    old_diagnostics = row.get("diagnostics") or {}
    diagnostics = dict(old_diagnostics)
    saved_diagnostics = saved.get("diagnostics") or {}
    for key in _STT_FIELDS:
        if key in saved:
            diagnostics[key] = saved[key]
        elif key in saved_diagnostics:
            diagnostics[key] = saved_diagnostics[key]
    if "llm_correction" not in saved_diagnostics:
        diagnostics.pop("llm_correction", None)
    if new_text or transcript_changed or saved_diagnostics.get("transcript_pending") is False:
        diagnostics["transcript_pending"] = False
    if not transcript_changed and diagnostics == old_diagnostics:
        return False
    row.update(text=new_text, whisper_text=new_whisper, language=new_lang, diagnostics=diagnostics)
    return True


def _write_child_transcripts(destination: Path, data: dict, changed: list[dict]) -> None:
    for row in changed:
        raw_tf = row.get("text_file")
        if raw_tf:
            text_path = (destination / _media_path(raw_tf)).resolve()
            if destination in text_path.parents and text_path.suffix.lower() == ".txt":
                _atomic_write_text(text_path, row["text"])
    _write_transcript_files(destination, data["sentences"], refresh=True)
    remaining_manifest = destination / "remaining_manifest.json"
    if remaining_manifest.is_file():
        remaining_data = json.loads(remaining_manifest.read_text(encoding="utf-8"))
        remaining_data["sentences"] = [
            row for row in data["sentences"]
            if not row.get("accepted") and (row.get("diagnostics") or {}).get("remaining_sentence_export")
        ]
        remaining_data["count"] = len(remaining_data["sentences"])
        _atomic_write_text(remaining_manifest, json.dumps(remaining_data, ensure_ascii=False, indent=2))
    # Commit last so an interrupted refresh is retried on the next resume.
    _atomic_write_text(destination / "manifest.json", json.dumps(data, ensure_ascii=False, indent=2))


def _sync_archive_transcripts(directory: Path, state: dict, manifest: dict) -> None:
    mode = state["mode"]
    single = mode == "single"
    by_episode = {}
    for row in manifest["sentences"]:
        source = (row.get("audio_file") if single else None) or row.get("text_file")
        if not source or row.get("speaker_kind") == "excluded" or not _has_transcript(row):
            continue
        path = _media_path(source)
        episode = path.parent.parent
        by_episode.setdefault(episode, {})[path.relative_to(episode)] = row
    if not by_episode:
        return
    episodes, _ = _archive_layout(state, manifest)
    root = directory.resolve()
    for episode, saved in by_episode.items():
        destination = root / episode
        _check_directory(root, destination)
        if not (destination / "manifest.json").is_file():
            continue
        data = _read_child_manifest(destination, episodes[episode])
        changed = []
        for row in data["sentences"]:
            match = saved.get(_media_path(row.get("audio_file"))) if single else None
            if match is None:
                match = saved.get(_media_path(row.get("text_file")))
            if _restore_transcript(row, match):
                changed.append(row)
        if changed:
            _write_child_transcripts(destination, data, changed)
    _write_transcript_files(root, manifest["sentences"], mode=mode, refresh=True)


def resume_archive(directory, output_root, state, manifest):
    """Re-publish an already prepared snapshot without loading ASR models or keys."""
    from ..types import BatchPipelineResult

    state = {**state, "mode": state.get("mode") or "single",
             "input_fingerprints": validate_batch_fingerprints(state)}
    archive = output_root / f"{directory.name}.zip"
    output_root.mkdir(parents=True, exist_ok=True)
    if archive_ready(state):
        _sync_archive_transcripts(directory, state, manifest)
    write_batch_archive(directory, archive, checkpoint=(state, manifest))
    return BatchPipelineResult(
        directory.name, directory, archive, [], directory / "batch_manifest.json",
        directory / "batch_transcript.srt", speakers=tuple(manifest.get("speakers", ())),
        mode=state.get("mode") or "single",
    )


class S07ExportMethods:
    def _write_outputs(
        self,
        accepted: list[common.CandidateSentence],
        rejected: list[common.CandidateSentence],
        stem: common.Path,
        target_name: str,
        paths: dict[str, common.Path],
        progress: common.ProgressCallback,
        *,
        create_archive: bool = True,
        source_media: common.Path | None = None,
        audio_stream_index: int | None = None,
        preloaded_stem: tuple | None = None,
        shared_master_paths: tuple | None = None,
        export_video_override: bool | None = None,
        cluster_report=_UNSET,
        stage_audit=_UNSET,
    ) -> tuple[common.Path, common.Path, common.Path]:
        from .. import pipeline_common as common
        from ..acoustic_qc import annotate_clip_review

        # Recovery can move the same object through several pools. Normalize
        # that state before any audio is written, so a stale accepted flag in
        # a rejected row cannot masquerade as an actual exported sentence.
        invalid_accepted = [c for c in accepted if not c.accepted or c.reject_reason]
        accepted[:] = [c for c in accepted if c.accepted and not c.reject_reason]
        accepted_ids = {id(c) for c in accepted}
        rejected[:] = list({id(c): c for c in [*rejected, *invalid_accepted]
                           if id(c) not in accepted_ids}.values())
        for candidate in rejected:
            candidate.accepted = False
            candidate.audio_file = candidate.text_file = candidate.video_file = ""
        output_dir = paths["output"]
        output_dir.mkdir(parents=True, exist_ok=True)
        common.annotate_raw_recovery([*accepted, *rejected], getattr(self, '_raw_vad_recovered', ()))
        if shared_master_paths is not None:
            export_stem, raw_master, export_rate = shared_master_paths
        else:
            from ..audio_mastering import prepare_masters
            export_stem, raw_master, export_rate = prepare_masters(
                stem, source_media, output_dir, self.options.export_sample_rate,
                preserve_stem=bool(getattr(self.options, 'cleanup_work', False)))
        media_fields = {}
        if source_media is not None:
            media_fields["source_media"] = str(common.Path(source_media).resolve())
            if audio_stream_index is not None:
                media_fields["audio_stream_index"] = int(audio_stream_index)
        for candidate in [*accepted, *rejected]:
            candidate.diagnostics.update(media_fields)
            candidate.diagnostics['aligned_vocal_audio'] = str(export_stem.resolve())
            if raw_master:
                candidate.diagnostics['aligned_raw_audio'] = str(raw_master.resolve())
            candidate.diagnostics['export_sample_rate'] = export_rate
            candidate.diagnostics['source_span'] = [round(candidate.start, 4), round(candidate.end, 4)]
            candidate.diagnostics['context_pad_max_seconds'] = 0.8
        if cluster_report is _UNSET:
            cluster_report = getattr(self, "_cluster_report", None)
        if cluster_report is not None:
            cluster_report["final_output_count"] = len(accepted)
            if common.os.environ.get("VOICE_EXTRACT_DEBUG_CLUSTER_REPORT") == "1":
                persisted_report = cluster_report
            else:
                # Strip bulky per-window micro/meso diagnostic dumps (~300 MB/ep)
                # while keeping compact scalar certificates on target-cluster turns
                # (~30 KB) so Speaker Discovery retains exact window verification.
                _DISCOVERY_WINDOW_KEYS = (
                    "span", "accepted", "smoothed", "demoted", "primary", "secondary",
                    "cm_p", "cm_s", "anime_char_score", "anime_va_score", "tertiary",
                )
                def _slim_cluster_report(payload):
                    if not isinstance(payload, dict):
                        return payload
                    slim = {k: v for k, v in payload.items() if k != "local_windows"}
                    raw_windows = payload.get("local_windows")
                    if isinstance(raw_windows, dict):
                        slim["local_windows_count"] = {
                            str(k): len(v) if isinstance(v, list) else 0
                            for k, v in raw_windows.items()
                        }
                        target_ids = set(payload.get("diagnostics", {}).get("target_cluster_ids") or ())
                        if payload.get("target_cluster_id") is not None:
                            target_ids.add(payload.get("target_cluster_id"))
                        keep_members = {
                            str(m.get("index"))
                            for c in (payload.get("clusters") or ())
                            if isinstance(c, dict) and (c.get("is_target") or c.get("cluster_id") in target_ids)
                            for m in (c.get("members") or ())
                            if isinstance(m, dict) and m.get("index") is not None
                        }
                        compact_windows = {}
                        for k, rows in raw_windows.items():
                            if str(k) in keep_members and isinstance(rows, list):
                                compact_windows[str(k)] = [
                                    {wk: w[wk] for wk in _DISCOVERY_WINDOW_KEYS if wk in w}
                                    for w in rows if isinstance(w, dict)
                                ]
                        if compact_windows:
                            slim["local_windows"] = compact_windows
                    if isinstance(payload.get("tracks"), dict):
                        slim["tracks"] = {
                            str(k): _slim_cluster_report(v)
                            for k, v in payload["tracks"].items()
                        }
                    return slim
                persisted_report = _slim_cluster_report(cluster_report)
            (output_dir / "cluster_report.json").write_text(
                common.json.dumps(persisted_report, ensure_ascii=False, indent=2), encoding="utf-8")
        audio_dir = output_dir / "audio"
        text_dir = output_dir / "text"
        video_dir = output_dir / "video"
        audio_dir.mkdir(exist_ok=True)
        text_dir.mkdir(exist_ok=True)
        video_source = None
        want_video = self.options.export_video_clips if export_video_override is None else bool(export_video_override)
        if want_video and source_media is not None:
            try:
                if common.has_video_stream(source_media):
                    video_source = source_media
                    video_dir.mkdir(exist_ok=True)
            except (OSError, RuntimeError) as exc:
                common.LOGGER.warning("视频流检测失败，跳过视频片段：%s", exc)
        raw_episode_wave = getattr(self, "_raw_target_waveform", None)
        lufs_opt = (
            float(getattr(self.options, "target_lufs", -23.0))
            if getattr(self.options, "normalize_lufs", False)
            else None
        )
        stem_wave_sr = preloaded_stem
        if stem_wave_sr is None and len(accepted) >= 4 and common.Path(export_stem).is_file():
            try:
                import soundfile as sf
                stem_data, stem_sr = sf.read(str(export_stem), dtype="float32", always_2d=True)
                stem_wave_sr = (stem_data, int(stem_sr))
            except Exception:
                stem_wave_sr = None

        if accepted:
            from concurrent.futures import ThreadPoolExecutor

            prepared_items = []
            for index, candidate in enumerate(accepted, start=1):
                stem_name = f"{index:04d}_{common._safe_name(candidate.text or candidate.whisper_text)}"
                audio_path = audio_dir / f"{stem_name}.wav"
                text_path = text_dir / f"{stem_name}.txt"
                prepared_items.append((index, candidate, stem_name, audio_path, text_path))

            def _export_one(item):
                _idx, candidate, _stem_name, audio_path, text_path = item
                if stem_wave_sr is not None:
                    wave_2d, src_sr = stem_wave_sr
                    _, clip_mono, clip_sr = common.write_clip_from_waveform(
                        wave_2d,
                        src_sr,
                        audio_path,
                        candidate.start,
                        candidate.end,
                        sample_rate=export_rate,
                        normalize_level=True,
                        target_lufs=lufs_opt,
                    )
                    common._record_acoustic_quality(
                        candidate,
                        audio_path,
                        raw_waveform=raw_episode_wave,
                        clip_waveform=clip_mono,
                        clip_sample_rate=clip_sr,
                    )
                else:
                    common.write_clip(
                        export_stem,
                        audio_path,
                        candidate.start,
                        candidate.end,
                        sample_rate=export_rate,
                        normalize_level=True,
                        target_lufs=lufs_opt,
                    )
                    common._record_acoustic_quality(candidate, audio_path, raw_waveform=raw_episode_wave)
                annotate_clip_review(candidate, use_stt=self.options.use_stt)
                text_path.write_text(candidate.text or candidate.whisper_text, encoding="utf-8")
                candidate.audio_file = str(audio_path.relative_to(output_dir))
                candidate.text_file = str(text_path.relative_to(output_dir))
                return item

            if len(prepared_items) >= 4:
                with ThreadPoolExecutor(max_workers=min(4, len(prepared_items))) as pool:
                    for done_idx, item in enumerate(pool.map(_export_one, prepared_items), start=1):
                        _idx, candidate, stem_name, _ap, _tp = item
                        if video_source is not None:
                            video_path = video_dir / f"{stem_name}.mp4"
                            common.write_video_clip(
                                video_source,
                                video_path,
                                candidate.start,
                                candidate.end,
                                audio_stream_index=audio_stream_index,
                            )
                            candidate.video_file = str(video_path.relative_to(output_dir))
                        progress(0.94 + 0.05 * done_idx / len(prepared_items), f"导出句子 {done_idx}/{len(prepared_items)}")
            else:
                for done_idx, item in enumerate(prepared_items, start=1):
                    _export_one(item)
                    _idx, candidate, stem_name, _ap, _tp = item
                    if video_source is not None:
                        video_path = video_dir / f"{stem_name}.mp4"
                        common.write_video_clip(
                            video_source,
                            video_path,
                            candidate.start,
                            candidate.end,
                            audio_stream_index=audio_stream_index,
                        )
                        candidate.video_file = str(video_path.relative_to(output_dir))
                    progress(0.94 + 0.05 * done_idx / len(prepared_items), f"导出句子 {done_idx}/{len(prepared_items)}")

        remaining = [c for c in rejected if self.options.export_all_sentences
                     and c.diagnostics.get('remaining_sentence_export')]
        if remaining:
            remaining_audio = output_dir / 'remaining_audio'
            remaining_text = output_dir / 'remaining_text'
            remaining_audio.mkdir(exist_ok=True)
            remaining_text.mkdir(exist_ok=True)
            for index,candidate in enumerate(remaining,1):
                name=f'{index:04d}_{common._safe_name(candidate.text or candidate.whisper_text)}'
                audio_path=remaining_audio / (name+'.wav')
                text_path=remaining_text / (name+'.txt')
                common.write_clip(export_stem,audio_path,candidate.start,candidate.end,
                                  sample_rate=export_rate,normalize_level=True,target_lufs=lufs_opt)
                common._record_acoustic_quality(candidate,audio_path)
                annotate_clip_review(candidate, use_stt=self.options.use_stt)
                text_path.write_text(candidate.text or candidate.whisper_text,encoding='utf-8')
                candidate.audio_file=str(audio_path.relative_to(output_dir))
                candidate.text_file=str(text_path.relative_to(output_dir))
            (output_dir/'remaining_manifest.json').write_text(common.json.dumps({
                'purpose':'remaining_single_speech_review', 'target_voice_filter':False,
                'count':len(remaining), 'sentences':[common._manifest_record(c) for c in remaining]},
                ensure_ascii=False,indent=2),encoding='utf-8')

        if self.options.keep_rejected and rejected:
            rejected_dir = output_dir / "rejected_audio"
            rejected_dir.mkdir(exist_ok=True)
            for index, candidate in enumerate(rejected, start=1):
                if candidate.diagnostics.get('remaining_sentence_export'):
                    continue
                rejected_path = rejected_dir / f"{index:04d}_{common._safe_name(candidate.reject_reason, 'rejected')}.wav"
                common.write_clip(export_stem, rejected_path, candidate.start, candidate.end, sample_rate=export_rate)
                common._record_acoustic_quality(candidate, rejected_path)
                annotate_clip_review(candidate, use_stt=False)
                candidate.audio_file = str(rejected_path.relative_to(output_dir))
        subtitle_guide = getattr(self, "_subtitle_guide", None)
        if subtitle_guide is not None:
            for candidate in [*accepted, *rejected]:
                subtitle_guide.annotate(candidate)
        if stage_audit is _UNSET:
            stage_audit = getattr(self, "_stage_audit", None)
        if stage_audit is not None:
            (output_dir / "stage_audit.json").write_text(
                common.json.dumps(stage_audit, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        accepted_records = [common._manifest_record(candidate) for candidate in accepted]
        rejected_records = [common._manifest_record(candidate) for candidate in rejected]
        records = [*accepted_records, *rejected_records]
        reject_summary: dict[str, int] = {}
        for candidate in rejected:
            reason = candidate.reject_reason or "未知原因"
            reject_summary[reason] = reject_summary.get(reason, 0) + 1
        manifest = output_dir / "manifest.json"
        manifest.write_text(
            common.json.dumps(
                {
                    "target": target_name,
                    **media_fields,
                    "accepted_count": len(accepted),
                    "remaining_count": len(remaining),
                    "rejected_count": len(rejected),
                    "reject_summary": reject_summary,
                    "options": common.asdict(self.options),
                    **({"stage_audit_file": "stage_audit.json"} if stage_audit is not None else {}),
                    **({"subtitle_assistance": subtitle_guide.report} if subtitle_guide is not None else {}),
                    "sentences": records,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        _write_transcript_files(output_dir, records)
        srt_path = output_dir / "transcript.srt"

        archive_path = common.OUTPUT_ROOT / f"{output_dir.name}.zip"
        if not create_archive:
            return manifest, srt_path, archive_path
        # Never expose a partially written archive to Explorer or the GUI.
        # Windows may try to open the path as soon as it appears, so build the
        # ZIP beside the final path and publish it only after ZipFile closes.
        partial_archive = archive_path.with_name(archive_path.name + ".part")
        partial_archive.unlink(missing_ok=True)
        with common.zipfile.ZipFile(partial_archive, "w", compression=common.zipfile.ZIP_DEFLATED) as archive:
            for file in sorted(output_dir.rglob("*")):
                rel_parts = file.relative_to(output_dir).parts
                if file.is_file() and '_training' not in rel_parts and '_masters' not in rel_parts:
                    archive.write(file, file.relative_to(output_dir))
        partial_archive.replace(archive_path)
        return manifest, srt_path, archive_path

    def run_many(
        self,
        references: common.Iterable[str | common.Path],
        targets: common.Iterable[str | common.Path],
        negative_references: common.Iterable[common.Iterable[str | common.Path]] | None = None,
        progress: common.ProgressCallback | None = None,
        subtitles: dict[str | common.Path, str | common.Path] | None = None,
        *,
        resume_batch_dir: str | common.Path | None = None,
        audio_tracks: dict[str | common.Path, int] | None = None,
        subtitle_tracks: dict[str | common.Path, int] | None = None,
        disabled_subtitles: common.Iterable[str | common.Path] | None = None,
        on_episode_complete=None,
        reserved_batch_id: str | None = None,
    ) -> common.BatchPipelineResult:
        """Process target files sequentially with cross-episode memory and incremental checkpoints."""
        from .. import pipeline_common as common

        try:
            with tempfile.TemporaryDirectory(prefix="voice-extractor-refs-") as directory:
                self._batch_ref_stem_dir = Path(directory)
                self._batch_ref_stem_cache = {}
                return self._run_many(
                    references, targets, negative_references, progress, subtitles,
                    resume_batch_dir=resume_batch_dir, audio_tracks=audio_tracks,
                    subtitle_tracks=subtitle_tracks, disabled_subtitles=disabled_subtitles,
                    on_episode_complete=on_episode_complete, reserved_batch_id=reserved_batch_id,
                )
        finally:
            self._batch_ref_stem_cache = None
            self._batch_ref_stem_dir = None
            common.MODEL_POOL.evict_all_gpu()

    def _run_many(self, references, targets, negative_references, progress, subtitles, *,
                  resume_batch_dir, audio_tracks, subtitle_tracks, disabled_subtitles,
                  on_episode_complete, reserved_batch_id):
        from .. import pipeline_common as common
        from .identity_support import CrossEpisodeBank

        progress = progress or common._noop_progress
        reference_paths = [common.Path(path) for path in references if path]
        negative_reference_groups = [
            [common.Path(path) for path in group if path]
            for group in (negative_references or [])
        ]
        negative_reference_groups = [
            group for group in negative_reference_groups if group
        ]
        if not reference_paths:
            raise ValueError("请至少提供一段参考音频")
        targets = [item for item in targets if item]
        if not targets:
            raise ValueError("请至少提供一段待提取音频")
        target_paths = [common.Path(item).resolve() for item in targets]
        missing = [str(path) for path in target_paths if not path.exists()]
        if missing:
            raise FileNotFoundError("待提取音频不存在：" + "，".join(missing))
        checkpoint = BatchCheckpoint(
            "single", target_paths, reference_paths, negative_reference_groups, self.options, progress,
            resume_batch_dir=resume_batch_dir, reserved_batch_id=reserved_batch_id, subtitles=subtitles,
            audio_tracks=audio_tracks, subtitle_tracks=subtitle_tracks, disabled_subtitles=disabled_subtitles,
            asr_api_config=getattr(self, "_asr_api_config", None), llm_config=getattr(self, "_llm_config", None),
        )
        batch_dir = checkpoint.directory
        batch_id = batch_dir.name
        completed_state = set(checkpoint.completed)
        audio_track_map = checkpoint.audio_tracks

        results: list[common.PipelineResult] = []
        source_media_map = {target.name: str(target) for target in target_paths}
        target_count = len(target_paths)
        manifest_path = batch_dir / "batch_manifest.json"
        transcript_path = batch_dir / "batch_transcript.srt"
        cross_bank = None

        # Legacy rows identify an episode by directory alone. Never borrow a sibling's clip.
        committed_dirs = {episode_directory(i, target_paths): i for i in completed_state}

        def transcript_key(index, audio_file):
            path = Path(os.path.normpath(str(audio_file).replace("\\", "/")))
            if not path.parts or path.anchor or path.parts[0] == "..":
                return None
            episode = committed_dirs.get(Path(path.parts[0]))
            if episode is not None:
                if index is not None and index != episode:
                    return None
                index, path = episode, path.relative_to(path.parts[0])
            return (index, path) if index in completed_state else None

        saved_transcripts = {
            key: row
            for row in checkpoint.manifest.get("sentences", ())
            if row.get("audio_file") and _has_transcript(row)
            and (key := transcript_key(row.get("target_index"), row["audio_file"])) is not None
        }
        # CandidateSentence has no fields for optional top-level STT metadata.
        restored_metadata: dict[str, dict] = {}

        def _write_batch_snapshot(status: str, completed_indexes: list[int]) -> tuple[list[dict], list[dict]]:
            records: list[dict] = []
            target_summaries: list[dict] = []
            for episode, (target_item, res) in enumerate(zip(target_paths, results), 1):
                selected_track = audio_track_map.get(target_item)
                target_summaries.append(
                    {
                        "target": target_item.name,
                        "target_index": episode,
                        "output_dir": res.output_dir.name,
                        "accepted_count": len(res.accepted),
                        "remaining_count": sum(bool(c.diagnostics.get('remaining_sentence_export'))
                                               for c in res.rejected),
                        "rejected_count": len(res.rejected),
                        "reject_summary": {
                            reason: sum((item.reject_reason or "未知原因") == reason for item in res.rejected)
                            for reason in sorted({item.reject_reason or "未知原因" for item in res.rejected})
                        },
                    }
                )
                for sentence in [*res.accepted, *res.rejected]:
                    record = common._manifest_record(sentence)
                    if sentence.audio_file in restored_metadata:
                        record.update(restored_metadata[sentence.audio_file])
                    record["target"] = target_item.name
                    record["target_index"] = episode
                    record["source_media"] = str(target_item)
                    track = sentence.diagnostics.get("audio_stream_index", selected_track)
                    if track is not None:
                        record["audio_stream_index"] = int(track)
                    records.append(record)
            _atomic_write_text(
                manifest_path,
                common.json.dumps(
                    {
                        "batch_id": batch_id,
                        "mode": "single",
                        "target_count": target_count,
                        "accepted_count": sum(len(r.accepted) for r in results),
                        "remaining_count": sum(
                            bool(c.diagnostics.get('remaining_sentence_export'))
                            for r in results for c in r.rejected
                        ),
                        "rejected_count": sum(len(r.rejected) for r in results),
                        "options": common.asdict(self.options),
                        "targets": target_summaries,
                        "source_media_map": source_media_map,
                        "sentences": records,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
            )
            _write_transcript_files(batch_dir, records, mode="single")
            checkpoint.save(status, completed_indexes)
            return records, target_summaries

        def _load_completed_child(destination: common.Path, target_index: int) -> common.PipelineResult:
            _check_directory(batch_dir, destination)
            data = _read_child_manifest(destination, target_paths[target_index - 1].name)
            dest_name = destination.name
            changed = []
            accepted_list: list[common.CandidateSentence] = []
            rejected_list: list[common.CandidateSentence] = []
            for row in data["sentences"]:
                af = str(row.get("audio_file") or "")
                tf = str(row.get("text_file") or "")
                vf = str(row.get("video_file") or "")
                key = transcript_key(target_index, af)
                if key is not None:
                    af = str(common.Path(dest_name) / key[1])
                if tf and not tf.startswith(dest_name + "/") and not tf.startswith(dest_name + "\\"):
                    tf = str(common.Path(dest_name) / tf)
                if vf and not vf.startswith(dest_name + "/") and not vf.startswith(dest_name + "\\"):
                    vf = str(common.Path(dest_name) / vf)
                saved = saved_transcripts.get(key)
                if _restore_transcript(row, saved):
                    changed.append(row)
                if saved is not None:
                    for field in _STT_FIELDS:
                        if field in saved:
                            restored_metadata.setdefault(af, {})[field] = saved[field]
                diagnostics = dict(row.get("diagnostics") or {})
                for key in ("source_media", "audio_stream_index"):
                    if row.get(key) is not None:
                        diagnostics[key] = row[key]
                sent = common.CandidateSentence(
                    start=float(row.get("start", 0.0)),
                    end=float(row.get("end", 0.0)),
                    whisper_text=str(_whisper_text(row) or ""),
                    text=str(row.get("text") or ""),
                    language=str(row.get("language") or "unknown"),
                    speaker_score=float(row.get("speaker_score", 0.0)),
                    window_min_score=float(row.get("window_min_score", 0.0)),
                    window_p20_score=float(row.get("window_p20_score", 0.0)),
                    speaker_vote_ratio=float(row.get("speaker_vote_ratio", 0.0)),
                    window_vote_ratio=float(row.get("window_vote_ratio", 0.0)),
                    speaker_threshold=float(row.get("speaker_threshold", 0.68)),
                    overlap_score=float(row.get("overlap_score", 0.0)),
                    singing_score=float(row.get("singing_score", 0.0)),
                    accepted=bool(row.get("accepted", False)),
                    reject_reason=str(row.get("reject_reason") or ""),
                    audio_file=af,
                    text_file=tf,
                    video_file=vf,
                    diagnostics=diagnostics,
                )
                if sent.accepted:
                    accepted_list.append(sent)
                else:
                    rejected_list.append(sent)
            if changed and not getattr(self.options, "dry_run", False):
                _write_child_transcripts(destination, data, changed)
            return common.PipelineResult(
                f"{batch_id}_{target_index:03d}",
                destination,
                common.OUTPUT_ROOT / f"{batch_id}_{target_index:03d}.zip",
                accepted_list,
                rejected_list,
                destination / "manifest.json",
                destination / "transcript.srt",
            )

        completed_indexes: list[int] = []
        if resume_batch_dir is not None:
            checkpoint.clean_pending(target_paths)
        try:
            for target_index, target in enumerate(target_paths, start=1):
                prefix = f"目标文件 {target_index}/{target_count} [{target.name}]"

                def report_target(value: float, message: str, *, _prefix: str = prefix) -> None:
                    overall = ((target_index - 1) + min(1.0, max(0.0, value))) / target_count
                    progress(overall, f"{_prefix} · {message}")

                destination_name = episode_directory(target_index, target_paths).name
                destination = batch_dir / destination_name
                if target_index in completed_state:
                    reused_result = _load_completed_child(destination, target_index)
                    results.append(reused_result)
                    completed_indexes.append(target_index)
                    report_target(1.0, f"断点恢复：跳过已完成，保留 {len(reused_result.accepted)} 句")
                    continue

                report_target(0.0, "准备处理")
                child_job_id = f"{batch_id}_{target_index:03d}"
                # Until the snapshot commits this index, clean_pending owns exactly this directory.
                # A changed output root only selects the ZIP location, never a sibling scratch tree.
                if destination.exists() or destination.is_symlink():
                    raise FileExistsError(f"拒绝覆盖未清理的分集目录：{destination}")
                if self.options.cluster_cross_episode_pool and cross_bank is None:
                    cross_bank = CrossEpisodeBank(batch_dir / "_cross_bank.npz",
                                                  reference_paths, negative_reference_groups)
                result = self.run(
                    reference_paths,
                    target,
                    negative_references=negative_reference_groups,
                    progress=report_target,
                    job_id=child_job_id,
                    create_archive=False,
                    subtitle=checkpoint.subtitles.get(target),
                    subtitle_stream_index=checkpoint.subtitle_tracks.get(target),
                    disable_subtitle=(target in checkpoint.disabled),
                    cross_bank=cross_bank or (),
                    audio_stream_index=audio_track_map.get(target),
                    _source_sha256=checkpoint.source_digest(target),
                    _has_next_episode=target_index < target_count,
                    _episode_output=destination,
                )
                for sentence in [*result.accepted, *result.rejected]:
                    if sentence.audio_file:
                        sentence.audio_file = str(common.Path(destination_name) / sentence.audio_file)
                    if sentence.text_file:
                        sentence.text_file = str(common.Path(destination_name) / sentence.text_file)
                    if sentence.video_file:
                        sentence.video_file = str(common.Path(destination_name) / sentence.video_file)
                results.append(result)
                completed_indexes.append(target_index)

                _write_batch_snapshot("running" if target_index < target_count else "finalizing", completed_indexes)
                if cross_bank is not None:
                    cross_bank.update(getattr(self, "_last_episode_cross_vectors", ()),
                                      context=getattr(self, "_last_episode_cross_context", None))
                if on_episode_complete is not None:
                    ep_rows = []
                    for sentence in result.accepted:
                        ap = (batch_dir / sentence.audio_file) if sentence.audio_file else None
                        vp = (batch_dir / sentence.video_file) if sentence.video_file else None
                        ep_rows.append({
                            "target": target.name,
                            "text": sentence.text or sentence.whisper_text,
                            "language": sentence.language,
                            "start": round(sentence.start, 3),
                            "end": round(sentence.end, 3),
                            "duration": round(sentence.duration, 3),
                            "speaker_score": round(sentence.speaker_score, 4),
                            "audio_file": str(ap) if ap else "",
                            "video_file": str(vp) if vp else "",
                        })
                    on_episode_complete({
                        "batch_id": batch_id,
                        "output_dir": str(batch_dir),
                        "episode_index": target_index,
                        "target_count": target_count,
                        "target": target.name,
                        "accepted_count": len(result.accepted),
                        "rejected_count": len(result.rejected),
                        "rows": ep_rows,
                    })
                report_target(1.0, f"文件完成，保留 {len(result.accepted)} 句")

            if len(completed_state) == target_count:
                if saved_transcripts and not getattr(self.options, "dry_run", False):
                    _write_transcript_files(batch_dir, checkpoint.manifest["sentences"], mode="single", refresh=True)
                if not checkpoint.ready:
                    checkpoint.save("finalizing", completed_indexes)
            archive_path = common.OUTPUT_ROOT / f"{batch_id}.zip"
            write_batch_archive(batch_dir, archive_path)
            progress(1.0, f"批次完成：{target_count} 个目标文件")
            return common.BatchPipelineResult(
                batch_id=batch_id,
                output_dir=batch_dir,
                archive_path=archive_path,
                results=results,
                manifest_path=manifest_path,
                transcript_path=transcript_path,
            )
        except OSError as exc:
            common.LOGGER.error("批次文件操作失败，已保留断点目录 %s：%s", batch_dir, exc)
            raise

    def _deduplicate_content_clips(
        self,
        accepted_turns: list[common.CandidateSentence],
        stem_waveform: common.torch.Tensor,
        progress: common.ProgressCallback,
        *,
        rejected: list[common.CandidateSentence] | None = None,
    ) -> int:
        from ..content_dedup import deduplicate_content

        removed = deduplicate_content(
            accepted_turns, stem_waveform.detach().cpu().numpy(),
        )
        if rejected is not None:
            rejected.extend(removed)
        if removed:
            progress(0.93, f"音频去重：移除 {len(removed)} 个重复片段，保留完整句边界")
        return len(removed)
