"""s01 media responsibilities; composed by ExtractionPipeline."""
from __future__ import annotations

from .. import pipeline_common as common


def work_directory(name: str, output: common.Path) -> common.Path:
    """Keep scratch files separate even when the configured roots overlap."""
    if not name or common.Path(name).name != name or name in (".", ".."):
        raise ValueError(f"任务目录名无效：{name}")
    work = common.WORK_ROOT.resolve()
    exports = common.OUTPUT_ROOT.resolve()
    if work.is_relative_to(exports) or exports.is_relative_to(work):
        work /= ".voice-extractor-work"
    root = work / name
    output = output.resolve()
    if (root.resolve() != root or exports.is_relative_to(root)
            or root.is_relative_to(output) or output.is_relative_to(root)):
        raise ValueError(f"工作目录与输出冲突或指向链接：{root}")
    return root


def cleanup_work(root: common.Path, output: common.Path) -> None:
    try:
        if root != work_directory(root.name, output):
            raise ValueError("工作目录已变更")
        if root.exists():
            common.shutil.rmtree(root)
    except (OSError, RuntimeError, ValueError) as exc:
        common.LOGGER.warning("未清理工作目录 %s：%s", root, exc)


def _reference_duration(path, separator_spec):
    if separator_spec is not None and separator_spec.kind != "uvr_vr":
        return common.probe_duration(path)
    return common.pad_for_separator(path)


class S01MediaMethods:
    def _job_paths(self, job_id: str, *, batch_dir: common.Path | None = None) -> dict[str, common.Path]:
        output = common.OUTPUT_ROOT / job_id
        root = work_directory(job_id, batch_dir or output)
        return {
            "root": root,
            "normalized_refs": root / "references_normalized",
            "reference_stems": root / "reference_stems",
            "reference_clips": root / "reference_voice_clips",
            "raw_reference_clips": root / "reference_original_voice_clips",
            "negative_refs": root / "negative_references_normalized",
            "negative_stems": root / "negative_reference_stems",
            "negative_clips": root / "negative_reference_voice_clips",
            "raw_negative_clips": root / "negative_reference_original_voice_clips",
            "normalized_target": root / "target_normalized.wav",
            "raw_vad_target": root / "target_original_vad_16k.wav",
            "singing_removed_target": root / "target_singing_removed.wav",
            "stems": root / "stems",
            "candidate_clips": root / "candidate_clips",
            "output": output,
        }

    @staticmethod
    def _is_precleaned_reference(path: common.Path) -> bool:
        """已是 16kHz 单声道人声短切片（如本工具切出的 cue 参考）→ 免二次 UVR。"""
        import soundfile as sf
        try:
            info = sf.info(str(path))
        except (OSError, RuntimeError):
            return False
        duration = info.frames / max(1, info.samplerate)
        return info.samplerate == 16000 and info.channels == 1 and duration < 10.0

    @staticmethod
    def _check_reference_signal(source: common.Path, normalized: common.Path, *, negative=False) -> None:
        from ..audio import is_effectively_silent

        if is_effectively_silent(normalized):
            kind = "排除参考音频" if negative else "参考音频"
            raise ValueError(f"{kind}没有可分析的有效信号：{source.name}")

    def _prepare_references(
        self,
        references: list[common.Path],
        paths: dict[str, common.Path],
        progress: common.ProgressCallback,
        *, separator_spec=None,
    ) -> tuple[list[common.Path], list[float], list[bool]]:
        paths["normalized_refs"].mkdir(parents=True, exist_ok=True)
        normalized: list[common.Path] = []
        durations: list[float] = []
        precleaned: list[bool] = []
        for index, reference in enumerate(references, start=1):
            destination = paths["normalized_refs"] / f"reference_{index:03d}.wav"
            if self._is_precleaned_reference(reference):
                # Repeated separation can damage a clean reference's high frequencies.
                common.shutil.copyfile(reference, destination)
                precleaned.append(True)
            else:
                common.normalize_audio(reference, destination, sample_rate=44100, stereo=True)
                precleaned.append(False)
            self._check_reference_signal(reference, destination)
            durations.append(_reference_duration(destination, separator_spec))
            normalized.append(destination)
            progress(0.04 + 0.08 * index / max(1, len(references)), f"规范化参考音频 {index}/{len(references)}")
        return normalized, durations, precleaned

    def _prepare_negative_references(
        self,
        reference_groups: list[list[common.Path]],
        paths: dict[str, common.Path],
        progress: common.ProgressCallback,
        *, separator_spec=None,
    ) -> tuple[list[list[common.Path]], list[list[float]]]:
        normalized_groups: list[list[common.Path]] = []
        duration_groups: list[list[float]] = []
        self._negative_reference_precleaned: set[tuple[int, int]] = set()
        total = sum(len(group) for group in reference_groups)
        completed = 0
        for group_index, group in enumerate(reference_groups, start=1):
            normalized: list[common.Path] = []
            durations: list[float] = []
            group_dir = paths["negative_refs"] / f"role_{group_index:03d}"
            group_dir.mkdir(parents=True, exist_ok=True)
            for reference_index, reference in enumerate(group, start=1):
                destination = group_dir / f"reference_{reference_index:03d}.wav"
                if self._is_precleaned_reference(reference):
                    common.shutil.copyfile(reference, destination)
                    self._negative_reference_precleaned.add((group_index, reference_index))
                else:
                    common.normalize_audio(reference, destination, sample_rate=44100, stereo=True)
                self._check_reference_signal(reference, destination, negative=True)
                durations.append(_reference_duration(destination, separator_spec))
                normalized.append(destination)
                completed += 1
                progress(
                    0.12,
                    f"规范化排除角色 {group_index}：{reference_index}/{len(group)} "
                    f"（总计 {completed}/{max(1, total)}）",
                )
            normalized_groups.append(normalized)
            duration_groups.append(durations)
        return normalized_groups, duration_groups

    def _reference_clip_ranges(
        self, spans: list[common.TimeSpan], duration: float,
    ) -> list[tuple[float, float]]:
        ranges = []
        for span in self._merge_vad_spans(spans, gap=0.35):
            cursor = max(0.0, span.start - 0.05)
            end = min(duration, span.end + 0.05)
            while end - cursor >= 0.8:
                clip_end = min(end, cursor + 8.0)
                ranges.append((cursor, clip_end))
                cursor = clip_end
        # Short references are still useful; the verifier pads them safely.
        return ranges or [(0.0, duration)]

    def _make_paired_reference_clips(
        self,
        stems: list[common.Path],
        raw_refs: list[common.Path],
        spans_by_path: dict[common.Path, list[common.TimeSpan]],
        stem_dir: common.Path,
        raw_dir: common.Path,
        prefix: str = "reference",
    ) -> tuple[list[common.Path], list[common.Path]]:
        if len(stems) != len(raw_refs):
            raise ValueError("参考音频的干声与原声数量不一致")
        if not stems:
            raise ValueError("参考音频中未检测到有效讲话")
        stem_dir.mkdir(parents=True, exist_ok=True)
        raw_dir.mkdir(parents=True, exist_ok=True)
        clips, raw_clips = [], []
        for reference_index, (stem, raw) in enumerate(zip(stems, raw_refs), start=1):
            # Only the stem has been trimmed back after separator padding.
            duration = min(common.probe_duration(stem), common.probe_duration(raw))
            ranges = self._reference_clip_ranges(spans_by_path.get(stem, []), duration)
            for clip_index, (start, end) in enumerate(ranges, start=1):
                name = f"{prefix}_{reference_index:03d}_{clip_index:03d}.wav"
                for source, folder, output in ((stem, stem_dir, clips), (raw, raw_dir, raw_clips)):
                    destination = folder / name
                    common.write_clip(source, destination, start, end, sample_rate=16000)
                    output.append(destination)
        return clips, raw_clips

    def _make_negative_reference_clips(
        self,
        stem_groups: list[list[common.Path]],
        raw_groups: list[list[common.Path]],
        spans_by_path: dict[common.Path, list[common.TimeSpan]],
        paths: dict[str, common.Path],
    ) -> tuple[list[list[common.Path]], list[list[common.Path]]]:
        if len(stem_groups) != len(raw_groups):
            raise ValueError("排除角色的干声与原声组数不一致")
        negative_clips, raw_negative_clips = [], []
        for index, (stems, raw_refs) in enumerate(zip(stem_groups, raw_groups), start=1):
            role = f"role_{index:03d}"
            clips, raw_clips = self._make_paired_reference_clips(
                stems, raw_refs, spans_by_path,
                paths["negative_clips"] / role, paths["raw_negative_clips"] / role, prefix="negative",
            )
            negative_clips.append(clips)
            raw_negative_clips.append(raw_clips)
        return negative_clips, raw_negative_clips

    @staticmethod
    def _merge_vad_spans(spans: list[common.TimeSpan], gap: float = 0.18) -> list[common.TimeSpan]:
        if not spans:
            return []
        spans = sorted(spans, key=lambda item: item.start)
        merged: list[common.TimeSpan] = [spans[0]]
        for span in spans[1:]:
            previous = merged[-1]
            if span.start <= previous.end + gap:
                merged[-1] = common.TimeSpan(previous.start, max(previous.end, span.end))
            else:
                merged.append(span)
        return merged
