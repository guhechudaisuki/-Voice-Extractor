"""Speaker discovery, seed export, reviewed dataset export and corpus merging."""
from __future__ import annotations

from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path, PureWindowsPath
import sys
import tempfile

from launcher import review_store
from launcher.audio_export import validate_export_destination
from launcher.corpus_worker import (
    manifest_path, parse_merge_entry, resolve_batch_merge_reviews, select_export_reviews,
)
from launcher.desktop_bootstrap import bundle_source_root
from launcher.desktop_settings import _clamp_float
from launcher.training_material import _sanitize_seed_folder_name, partial_intervals
from launcher.studio_batches import _batch_access, _is_rejected_seed_label, _row_audio, _sb
from launcher.studio_edits import (
    _EditSource, _edit_seconds, _prune_transfer_dirs, _remove_committed_backup, _structure_signature,
)


class StudioCorpusMixin:
    def discover_speakers(self, identifier):
        with self._locked_batch(identifier) as batch:
            rejected = set()
            if manifest_path(batch).is_file():
                manifest = self._manifest(batch)
                annotation = _sb().read_review(batch, manifest=manifest)
                overrides = annotation.get("seed_overrides") or {}
                rejected = {PureWindowsPath(_row_audio(manifest["sentences"][int(key) - 1]))
                            for key, review in annotation.get("reviews", {}).items()
                            if _is_rejected_seed_label(review.get("label")) and overrides.get(key) is not True}
        cards = _sb().discover_batch_speakers(batch, install_root=self.install_root)
        for card in cards:
            seeds = [seed for seed in card.get("recommended_seeds") or ()
                     if not isinstance(seed, dict) or PureWindowsPath(seed.get("audio_file") or "") not in rejected]
            card.update(recommended_seeds=seeds, top_seeds=seeds)
        return cards

    def _seed_audio_source(self, batch, segment, scratch):
        clip = _sb()._relative(batch, segment["relative"])
        row, review = segment["row"], segment["review"]
        adjustment = review.get("boundary_adjust") or {}
        left = _edit_seconds(adjustment.get("left_delta", 0.0))
        right = _edit_seconds(adjustment.get("right_delta", 0.0))
        partial = review.get("label") == "partial"
        if not (left or right or partial):
            return clip

        context = segment["context"]
        source = _EditSource(segment["ordinal"], row, clip, context,
                             float(context.get("core_start", row.get("start") or 0.0)),
                             float(context.get("core_end", row.get("end") or 0.0)))
        path, start, end, origin = source.audio_interval(left, right)
        intervals = []
        cursor = start
        for a, b in partial_intervals(row, review) if partial else ():
            stop = min(end, origin + a)
            if stop > cursor:
                intervals.append((path, cursor, stop))
            cursor = max(cursor, origin + b)
        if end > cursor:
            intervals.append((path, cursor, end))
        if not intervals:
            raise ValueError(f"第 {segment['ordinal']} 段调整后没有可用的种子音频")
        cropped = scratch / f"clip_{segment['ordinal']}.wav"
        self._write_edit_audio(cropped, intervals, gap_seconds=0.0)
        return cropped

    def _has_portable_python(self) -> bool:
        if not getattr(sys, "frozen", False):
            return True
        if self.context and self.context.python and self.context.python.is_file():
            return True
        return _sb().resolve_frozen_python(self.install_root)[0].is_file()

    def _export_runner(self, needs_python=False):
        if self._has_portable_python():
            if getattr(sys, "frozen", False):
                return partial(_sb().invoke, install_root=self.install_root, cancel_event=self.shutdown_requested)
            return _sb().execute
        if needs_python:
            raise ValueError("3-10s 智能切拼与多批次响度母带合并需要先安装 Python 运行环境")
        source = bundle_source_root()
        if (source / "launcher").is_dir():
            if str(source) not in sys.path:
                sys.path.append(str(source))
            # Both packages are already loaded from the EXE. Submodules use their __path__.
            for name in ("launcher", "extractor"):
                directory = source / name
                paths = sys.modules[name].__path__
                if directory.is_dir() and str(directory) not in paths:
                    paths.append(str(directory))
        tool_vars = ("VOICE_EXTRACT_FFMPEG", "VOICE_EXTRACT_FFPROBE")
        missing = []
        for key, filename in zip(tool_vars, ("ffmpeg.exe", "ffprobe.exe")):
            current = _sb().os.environ.get(key)
            if current and Path(current).is_file():
                continue
            candidate = self._installed_audio_tool(filename)
            if candidate is not None:
                _sb().os.environ[key] = str(candidate)
            else:
                missing.append(key)
        if missing:
            try:
                resolved = self._audio_tools()
            except FileNotFoundError:
                return _sb().execute
            for key, candidate in zip(tool_vars, resolved):
                if key in missing and candidate and Path(candidate).is_file():
                    _sb().os.environ[key] = str(candidate)
        return _sb().execute

    def export_seeds(self, identifier, data):
        with self.batch_lock:
            self._ensure_batch_editable(self._batch_dir(identifier), ordinal_write="ordinals" in data)
        with self.lock:
            self._claim("export_seeds")
        try:
            return self._export_seeds(identifier, data)
        finally:
            with self.lock:
                self._activity = None

    def _export_seeds(self, identifier, data):
        label = str(data.get("speaker_label") or "").strip()
        safe_name = _sanitize_seed_folder_name(str(data.get("speaker_name") or label or "target"), 1)
        seeds_root = _sb()._plain_path(_sb()._path(data.get("destination") or self.install_root / "seeds")).resolve()
        role_dir = _sb()._relative(seeds_root, safe_name)
        validate_export_destination(role_dir, (), work_root=self.install_root / "work")
        with self._locked_batch(identifier) as batch:
            self._ensure_batch_editable(batch, ordinal_write="ordinals" in data)
            try:
                detail = self.batch_detail(identifier)
                segments = detail["segments"]
                batch_manifest = detail["manifest"]
            except FileNotFoundError:
                if manifest_path(batch).exists():
                    raise
                segments = []  # Older discovery-only batches can contain just per-episode reports.
                batch_manifest = None
            scoped = {s["ordinal"]: s for s in segments if not label or s["speaker_label"] == label}
            annotation = _sb().read_review(batch, manifest=batch_manifest)
            if (batch_manifest is not None and "expected_structure_revision" in data
                    and data["expected_structure_revision"] != _structure_signature(batch_manifest)):
                raise _sb().ReviewConflictError(review_revision=annotation.get("revision", 0),
                                          message="批次片段结构已在后台变化，已取消导出种子，请刷新后重试")
            overrides = dict(annotation.get("seed_overrides") or {})
            reviews = annotation.get("reviews") or {}
            blocked = {i for i in scoped if _is_rejected_seed_label(reviews.get(str(i), {}).get("label"))
                       and overrides.get(str(i)) is not True}
            explicit = "ordinals" in data
            if explicit:
                requested = _sb()._list(data["ordinals"], "ordinals")
                if any(type(i) is not int or i not in scoped for i in requested):
                    raise ValueError("种子序号无效或不属于所选角色")
            else:
                requested = [i for i, s in scoped.items() if s["is_seed"]]
            ordinals = [i for i in dict.fromkeys(requested) if i not in blocked]
            if not ordinals and blocked and (requested or not explicit):
                raise ValueError("没有可用的种子片段，已跳过未手动选为种子的非目标音频")
            if explicit:
                selected = set(ordinals)
                selected_labels = {scoped[i]["speaker_label"] for i in ordinals}
                for i, segment in scoped.items():
                    if i in blocked or (selected_labels and segment["speaker_label"] not in selected_labels):
                        continue
                    # The UI includes recommendations in the export snapshot. Only a
                    # saved manual choice may keep a recommendation after a rejection.
                    if i in selected and segment["seed_auto"] and overrides.get(str(i)) is not True:
                        overrides.pop(str(i), None)
                        continue
                    overrides[str(i)] = i in selected

            runner = self._export_runner(data.get("condition_duration"))
            seeds_root.mkdir(parents=True, exist_ok=True)
            warnings = []
            result = {"output_dir": str(role_dir), "seeds_root": str(seeds_root), "speaker_name": safe_name,
                      "warnings": warnings, "seed_revision": annotation.get("seed_revision", 0),
                      "seed_overrides": dict(overrides)}
            skipped = len(blocked.intersection(requested))
            if skipped:
                warnings.append(f"已跳过 {skipped} 个标为非目标且未手动选为种子的片段")
            with tempfile.TemporaryDirectory(prefix=".seed_export_", dir=seeds_root) as tmp:
                scratch = Path(tmp)
                inputs = [self._seed_audio_source(batch, scoped[i], scratch) for i in ordinals]
                if not inputs and not explicit and not any(str(i) in overrides for i in scoped):
                    legacy_root = _sb()._relative(batch, "discovered_seeds")
                    legacy = _sb().export_batch_seeds(batch, [label] if label else None, install_root=self.install_root)
                    inputs = [_sb()._relative(legacy_root, Path(p).relative_to(legacy_root)) for p in legacy["paths"]]
                    warnings.extend(legacy.get("warnings") or ())
                    if not inputs:
                        return {**result, "paths": [], "count": 0}

                staged_dir = scratch / "prepared"
                staged_dir.mkdir()
                staged = [staged_dir / f"{safe_name}_{n:02d}.wav" for n in range(1, len(inputs) + 1)]
                if inputs:
                    runner("prepare_seeds", {"files": [(str(src), str(dest)) for src, dest in zip(inputs, staged)]})

                role_dir = _sb()._relative(seeds_root, safe_name)
                role_dir.mkdir(parents=True, exist_ok=True)
                managed = _sb()._relative(role_dir, ".managed_seeds.json")
                old_names = []
                if managed.is_file():
                    record = json.loads(managed.read_text(encoding="utf-8"))
                    old_names = record.get("files") if isinstance(record, dict) else record
                    if not isinstance(old_names, list) or any(
                        not isinstance(name, str) or name != name.strip() or PureWindowsPath(name).name != name or
                        not name.lower().endswith(".wav") for name in old_names
                    ):
                        raise ValueError("种子受管清单无效，已取消导出以保护原文件")
                managed_keys = {name.casefold() for name in old_names}
                previous = [managed]
                reserved = set()
                for path in role_dir.iterdir():
                    key = path.name.casefold()
                    if key in managed_keys:
                        if key in reserved:
                            raise ValueError("种子受管文件存在大小写重名，已取消导出以保护原文件")
                        previous.append(_sb()._relative(role_dir, path.name))
                    reserved.add(key)
                reserved.difference_update(managed_keys)
                names = []
                number = 0
                while len(names) < len(staged):
                    number += 1
                    name = f"{safe_name}_{number:02d}.wav"
                    if name.casefold() not in reserved:
                        names.append(name)
                originals = {Path(s["path"]) for s in segments}
                if any(p in originals or (p.exists() and not p.is_file()) for p in previous):
                    raise ValueError("种子输出目录与原始切片或同名目录冲突")
                manifest = staged_dir / managed.name
                _sb()._atomic_json(manifest, {"files": names})
                written = []
                # Keep backups outside the auto-cleaned scratch dir if Windows blocks rollback itself.
                backup = Path(tempfile.mkdtemp(prefix=".seed_backup_", dir=seeds_root))
                with ExitStack() as rollback:
                    rollback.callback(_prune_transfer_dirs, {backup})
                    for old in previous:
                        if old.is_file():
                            saved = old.replace(backup / old.name)
                            rollback.callback(saved.replace, old)
                    for prepared, name in zip(staged, names):
                        dest = _sb()._relative(role_dir, name)
                        # Do not overwrite a manual seed created after the directory snapshot.
                        if _sb().os.name == "nt":
                            prepared.rename(dest)
                        else:
                            _sb().os.link(prepared, dest)
                        rollback.callback(dest.unlink)
                        written.append(dest)
                    manifest.replace(managed)
                    rollback.callback(managed.replace, manifest)
                    if explicit:
                        saved_annotation = {**annotation, "seed_overrides": overrides}
                        _sb().write_review(batch, saved_annotation, manifest=batch_manifest, bump_review_revision=False)
                        result["seed_revision"] = saved_annotation["seed_revision"]
                    rollback.pop_all()
                _remove_committed_backup(backup)
            return {**result, "paths": [str(p) for p in written], "count": len(written)}


    def _export_edges(self, options):
        settings = self.get_settings()
        return {name: _clamp_float(options.get(name, settings["export_" + name]), 0, limit,
                                   settings["export_" + name])
                for name, limit in (("fade_ms", 200), ("pad_ms", 500))}

    def _check_corpus_stt(self, batch, manifest, reviews, export_format):
        # _manifest has flushed completed results. Never wait for a worker once export owns the batch.
        active = self._active_stt_ordinals(batch, manifest, reviews)
        if export_format == "rvc":
            return
        for key, review in reviews.items():
            if review.get("label") not in {"correct", "partial"}:
                continue
            if int(key) in active:
                raise _sb().BusyError(f"所选批次「{batch.name}」仍有台词识别正在进行，请等待识别完成后再导出或合并")

    def _start_corpus_task(self, name, batches, snapshot, runner):
        batches = tuple(batches)
        release = ExitStack()

        def release_local():
            with self._batch_ready:
                for batch in batches:
                    self._busy_batches[batch] -= 1
                    if not self._busy_batches[batch]:
                        del self._busy_batches[batch]
                self._batch_ready.notify_all()

        def claim():
            payload = snapshot()
            self._busy_batches.update(batches)
            release.callback(release_local)
            return payload

        def run(report):
            try:
                merge = name == "merge"
                report(0.05, "正在合并所选语料" if merge else "正在导出复核数据集")
                return runner("merge" if merge else "export_review", payload)
            finally:
                release.close()

        try:
            with self.batch_lock:
                payload = release.enter_context(review_store.corpus_snapshot(batches, claim))
            return self._background_task(name, "export_progress", run)
        except BaseException:
            release.close()
            raise

    def export(self, identifier, data):
        batch = self._batch_dir(identifier)
        dest = _sb()._path(data.get("destination")).resolve()
        validate_export_destination(dest, (batch,), folder=data.get("output_mode") == "folder",
                                    work_root=self.install_root / "work")
        runner = self._export_runner(data.get("condition_duration"))
        edges = self._export_edges(data)
        quality = data.get("quality")
        options = {**edges, "speaker": data.get("speaker") or "target", "language": data.get("language") or "JA",
                   "min_quality_grade": None if quality in (None, "", "全部质量", "all") else quality,
                   "export_format": data.get("export_format") or "standard", "output_mode": data.get("output_mode") or "zip",
                   "export_video_clips": bool(data.get("export_video_clips", False)),
                   "condition_duration": bool(data.get("condition_duration")), "gpt_sovits_list": bool(data.get("gpt_list", True))}

        def snapshot():
            with _batch_access(batch):
                manifest = self._manifest(batch)
                reviews = _sb().read_review(batch, manifest=manifest).get("reviews", {})
                label = data.get("speaker_label_filter")
                reviews = select_export_reviews(batch, manifest, reviews, label)
                self._check_corpus_stt(batch, manifest, reviews, options["export_format"])
            return {"batch": str(batch), "manifest": manifest, "reviews": reviews,
                    "speaker_label_filter": label, "options": options, "destination": str(dest)}

        return self._start_corpus_task("export", (batch,), snapshot, runner)

    def merge_corpus(self, data):
        selections = {}
        for entry in _sb()._list(data.get("batches"), "batches"):
            identifier, speakers = parse_merge_entry(entry)
            batch = self._batch_dir(identifier)
            if self._batch_pending_regroup(batch):
                raise ValueError(f"批次「{batch.name}」尚未完成全集人物重整，暂不能参与合并导出")
            if batch in selections and bool(selections[batch]) != bool(speakers):
                raise ValueError(f"批次「{batch.name}」不能同时整批合并和按说话人合并")
            selections.setdefault(batch, []).extend(speakers)
        if not selections:
            raise ValueError("请选择批次")
        dest = _sb()._path(data.get("destination")).resolve()
        options = _sb()._object(data.get("options", {}), "options")
        validate_export_destination(dest, selections, folder=options.get("output_mode") == "folder",
                                    work_root=self.install_root / "work")
        runner = self._export_runner(needs_python=True)
        options = {**options, **self._export_edges(options)}

        def snapshot():
            batches = []
            for batch, speakers in selections.items():
                with _batch_access(batch):
                    manifest = self._manifest(batch)
                    try:
                        raw_reviews = _sb().read_review(batch, manifest=manifest).get("reviews", {})
                    except (OSError, ValueError) as exc:
                        raise ValueError(f"批次「{batch.name}」标注读取失败：{exc}") from exc
                    effective, resolved, _ = resolve_batch_merge_reviews(batch, manifest, raw_reviews, speakers)
                    self._check_corpus_stt(batch, manifest, effective, options.get("export_format"))
                batches.append({"batch": str(batch), "speakers": resolved or None})
            return {"batches": batches, "destination": str(dest), "options": options}

        return self._start_corpus_task("merge", selections, snapshot, runner)
