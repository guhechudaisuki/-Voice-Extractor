"""runner responsibilities; composed by ExtractionPipeline."""
from __future__ import annotations

import gc
import sys

from .. import pipeline_common as common
from ..filters import protect_pre_uvr_dialogue
from ..media_cache import _atomic_copy, media_cache_dependencies
from ..model_pool import cuda_vram_gb
from ..model_store import file_sha256
from ..vocal_separator import separator_cache_identity, separator_from_options
from .export_timeline import attach_transcripts, normalize_candidate_punctuation
from .identity_support import CrossEpisodeBank, guard_merged_selection
from .s01_media import cleanup_work
from .s07_export import auto_select_audio_stream


def prepare_identity_models():
    if cuda_vram_gb('cuda') >= 14.0:
        from ..speaker import CAMPlusVerifier, SpeakerVerifier
        common.MODEL_POOL.evict_idle_except(keep_types=(SpeakerVerifier, CAMPlusVerifier))
    else:
        common.MODEL_POOL.evict_all_gpu()


def finish_episode(pipeline, verifier, feature_context, singing_detector, *, has_next, root, output):
    """Called in the episode's finally, including early returns and interrupted exports."""
    failed = sys.exc_info()[0] is not None
    keep_gpu = False
    try:
        with common.ExitStack() as cleanup:
            cleanup.callback(common.MODEL_POOL.clear_task_state)
            if singing_detector is not None:
                cleanup.callback(singing_detector.close)
            if pipeline._subtitle_join_guard is not None:
                cleanup.callback(pipeline._subtitle_join_guard.close)
                pipeline._subtitle_join_guard = None
            cleanup.callback(feature_context.close)
            if verifier is not None:
                cleanup.callback(verifier.close)
            pipeline._episode_waveform = pipeline._raw_target_waveform = None
            pipeline._pitch_guard = pipeline._subtitle_guide = None
            pipeline._pitch_span_cache.clear()
        keep_gpu = not failed and has_next and cuda_vram_gb('cuda') >= 14.0
    finally:
        try:
            if not keep_gpu:
                common.MODEL_POOL.evict_all_gpu()
        finally:
            gc.collect()
            common.MODEL_POOL._release_cuda_cache()
            if pipeline.options.cleanup_work:
                cleanup_work(root, output)


def _separate_stems(pipeline, reference_items, target_item, model_sha256, progress, *, separator_spec=None):
    from .s02_separation import SeparationInput, SeparationStage

    cache = getattr(pipeline, '_batch_ref_stem_cache', None)
    pending = {}
    items = []
    for source, destination in reference_items:
        if cache is None:
            items.append((source, destination))
            continue
        key = (file_sha256(source), model_sha256)
        cached = cache.get(key)
        if cached is not None and cached.is_file():
            common.shutil.copyfile(cached, destination)
        else:
            if key not in pending:
                items.append((source, destination))
                pending[key] = []
            pending[key].append(destination)
    if target_item is not None:
        items.append(target_item)
    if items:
        SeparationStage().run(SeparationInput(items, pipeline.device, progress, separator_spec))
    # Publish the untrimmed UVR bytes only after the entire separation stage succeeded.
    for key, destinations in pending.items():
        original = destinations[0]
        cached = pipeline._batch_ref_stem_dir / (common.uuid.uuid4().hex + '.wav')
        _atomic_copy(original, cached)
        cache[key] = cached
        for duplicate in destinations[1:]:
            common.shutil.copyfile(original, duplicate)


def attach_episode_transcripts(candidates, fragments, *, forced_language, normalize_punctuation=True):
    """Keep alignment provenance alongside the real word timestamps used for cutting."""
    from .s06_transcription import S06TranscriptionMethods

    attach_transcripts(candidates, fragments, forced_language=forced_language,
                       normalize_punctuation=normalize_punctuation)
    for fragment in fragments:
        source = fragment.diagnostics
        index = int(source.get("transcription_span_index", -1))
        if not 0 <= index < len(candidates):
            continue
        diagnostics = candidates[index].diagnostics
        for key in ("transcription_coverage_retry", "transcription_text_mismatch", "transcription_silence_padding_retry"):
            if key in source:
                diagnostics[key] = source[key]
        if source.get("timing_estimated") and not S06TranscriptionMethods._is_hallucinated_text(
                fragment.whisper_text or fragment.text):
            diagnostics["timing_estimated"] = True
            diagnostics.setdefault("estimated_word_timestamps", []).extend(
                item for item in source.get("transcription_fragments", ()) if item.get("timing_estimated")
            )


def remaining_sentences(pipeline, speech, selected, blocked, stem, waveform, guide, progress, *, change_points=None):
    """Partition once on the dry master's sample grid, independently of role scores."""
    import soundfile as sf
    from .remainder_export import remaining_spans

    options = pipeline.options
    extra_spans = remaining_spans(
        speech, selected, blocked=blocked, sample_rate=sf.info(str(stem)).samplerate,
        change_points=pipeline._speaker_change_points if change_points is None else change_points,
        minimum_seconds=max(float(options.min_sentence_seconds), float(options.min_output_seconds)),
    )
    if waveform is not None:
        extra_spans = [
            s for s in extra_spans
            if common.stem_has_valid_speech(waveform, s.start, s.end, sample_rate=16000)[0]
        ]
    remaining = [common.CandidateSentence(
        s.start, s.end, "", accepted=False, reject_reason="剩余单句（待人工复核）",
        diagnostics={"all_sentence_export": True, "remaining_sentence_export": True,
                     "review_only": True, "export_group": "remaining", "speaker_gate_bypassed": True},
    ) for s in extra_spans]
    if remaining and options.use_stt:
        progress(0.0, f"导出全部：转写目标结果之外的 {len(remaining)} 个单句")
        fragments = pipeline._transcribe_spans(stem, extra_spans, progress=progress, waveform=waveform)
        attach_episode_transcripts(remaining, fragments, forced_language=options.stt_language, normalize_punctuation=False)
        by_span = {i: [] for i in range(len(remaining))}
        for fragment in fragments:
            index = int(fragment.diagnostics.get("transcription_span_index", -1))
            if index in by_span:
                by_span[index].append(fragment)
        remaining = common.split_overlong_sentences(
            remaining, waveform.cpu().numpy(), {(c.start, c.end): by_span[i] for i, c in enumerate(remaining)},
            max_seconds=options.max_sentence_seconds)
        normalize_candidate_punctuation(remaining)
    if remaining and guide is not None:
        from ..llm_correction import attach_subtitle_context
        attach_subtitle_context(remaining, guide)
    return remaining


def deduplicate_episode_candidates(pipeline, groups, waveform, *, progress):
    """Compare PCM only within a speaker, including when transcription is disabled."""
    for accepted, rejected in groups:
        if len(accepted) > 1:
            pipeline._deduplicate_content_clips(accepted, waveform, progress=progress, rejected=rejected)


def finalize_direct_transcripts(pipeline, groups, fragments, waveform, *, progress):
    """Preserve the original ASR indexes when an earlier clip is a duplicate."""
    original = [c for accepted, _ in groups for c in accepted]
    deduplicate_episode_candidates(pipeline, groups, waveform, progress=progress)
    # Undiarized preprocessing already limits duration and attaches normalized text directly.
    if not pipeline.options.use_stt or not pipeline.options.use_diarization:
        return
    max_seconds = pipeline.options.max_sentence_seconds
    split_groups = []
    for accepted, _ in groups:
        # Both children need at least one sample on the 16 kHz timeline.
        if max_seconds >= 2 / 16000 and any(c.end - c.start > max_seconds + 1e-9 for c in accepted):
            split_groups.append(accepted)
    if split_groups:
        _split_direct_transcripts(split_groups, original, fragments, waveform, max_seconds)
    # Automatic punctuation would break the exact match against timed ASR text.
    for accepted, _ in groups:
        normalize_candidate_punctuation(accepted)


def _split_direct_transcripts(split_groups, original, fragments, waveform, max_seconds):
    from .s06_transcription import S06TranscriptionMethods

    by_candidate = {}
    for fragment in fragments:
        index = int(fragment.diagnostics.get("transcription_span_index", -1))
        if 0 <= index < len(original):
            turn = original[index]
            if turn.end - turn.start <= max_seconds + 1e-9:
                continue
            text = (fragment.whisper_text or fragment.text or "").strip()
            if text and S06TranscriptionMethods._is_hallucinated_text(text):
                continue
            by_candidate.setdefault(id(turn), []).append(fragment)

    wave = waveform.detach().float().cpu().numpy()
    for accepted in split_groups:
        by_turn_fragments = {(c.start, c.end): by_candidate.get(id(c), []) for c in accepted}
        # Named role padding and export both hold this exact list.
        accepted[:] = common.split_overlong_sentences(
            accepted, wave, by_turn_fragments, max_seconds=max_seconds, preserve_scores=True)


class RunnerMethods:
    def run(
        self,
        references: common.Iterable[str | common.Path],
        target: str | common.Path,
        negative_references: common.Iterable[common.Iterable[str | common.Path]] | None = None,
        progress: common.ProgressCallback | None = None,
        job_id: str | None = None,
        create_archive: bool = True,
        subtitle: str | common.Path | None = None,
        cross_bank: tuple | CrossEpisodeBank = (),
        audio_stream_index: int | None = None,
        *,
        subtitle_stream_index: int | None = None,
        disable_subtitle: bool = False,
        _source_sha256: str | None = None,
        _has_next_episode: bool = False,
        _episode_output: common.Path | None = None,
    ) -> common.PipelineResult:
        progress = progress or common._noop_progress
        self._active_cross_bank = cross_bank if isinstance(cross_bank, CrossEpisodeBank) else tuple(cross_bank or ())
        self._last_episode_cross_vectors = ()
        self._last_episode_cross_context = None
        self._direct_identity_blocks = set()
        references = [common.Path(path) for path in references if path]
        negative_reference_groups = [
            [common.Path(path) for path in group if path]
            for group in (negative_references or [])
        ]
        negative_reference_groups = [
            group for group in negative_reference_groups if group
        ]
        target = common.Path(target)
        if not references:
            raise ValueError("请至少提供一段参考音频")
        if not target.exists():
            raise FileNotFoundError(target)
        from ..nextgen.embedding_cache import file_digest

        self._reference_audio_paths = list(references)
        self._local_score_cache = None
        self._raw_vad_recovered = []
        reference_sha256 = sorted(file_digest(path) for path in references)
        self._invalidate_changed_tail_scorer()
        if reference_sha256 != getattr(self, "_reference_sha256", None):
            self._tail_scorer_cache = None
            self._local_identity_reject_threshold = None
            self._local_identity_model_sha256 = ""
            self._reference_sha256 = reference_sha256
        job_id = job_id or common.time.strftime("%Y%m%d_%H%M%S") + "_" + common.uuid.uuid4().hex[:6]
        paths = self._job_paths(job_id, batch_dir=_episode_output)
        if _episode_output is not None:
            paths["output"] = _episode_output
        output = paths["output"]
        if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
            raise FileExistsError(f"任务输出目录已被占用，请更换 job_id：{output}")
        paths["root"].mkdir(parents=True, exist_ok=True)
        if audio_stream_index is None:
            chosen_audio = auto_select_audio_stream(target)
            if chosen_audio is not None:
                audio_stream_index = int(chosen_audio["stream_index"])
                progress(0.01, f"多音轨媒体：自动选择音轨 #{audio_stream_index}（{chosen_audio.get('label', '')}）")
        if disable_subtitle:
            subtitle = None
        elif subtitle is None and subtitle_stream_index is not None:
            embedded = common.extract_embedded_subtitle(target, paths["root"], stream_index=int(subtitle_stream_index))
            if embedded is not None:
                subtitle = embedded
                progress(0.01, f"使用指定内封字幕轨 #{subtitle_stream_index}：{embedded.name}")
        elif subtitle is None:
            # Prefer a matching subtitle alongside the source media.
            discovered = common.discover_subtitle_for_target(target)
            if discovered is not None:
                progress(0.01, f"自动发现同目录字幕：{discovered.name}")
                subtitle = discovered
            elif target.suffix.lower() in {".mkv", ".mp4", ".m4v", ".mov", ".webm"}:
                embedded = common.extract_embedded_subtitle(target, paths["root"])
                if embedded is not None:
                    progress(0.01, f"自动提取容器内封字幕：{embedded.name}")
                    subtitle = embedded
        self._subtitle_guide = common.SubtitleGuide.load(common.Path(subtitle)) if subtitle else None
        guide_for_tracks = self._subtitle_guide
        self._pitch_guard = None
        self._pitch_span_cache = {}
        self._subtitle_join_guard = None
        self._speaker_change_points = ()
        self._candidate_cut_anchors = ()
        self._stage_audit = {"schema_version": 1, "stages": {}}
        self._cluster_report = None
        singing_detector: common.SingingDetector | None = None
        verifier: common.DualSpeakerVerifier | None = None
        feature_context = common.ExitStack()
        try:
            progress(0.01, "检查本地模型")
            separator_spec = separator_from_options(self.options)
            separator_digest, _ = separator_cache_identity(separator_spec)
            normalized_refs, reference_durations, reference_precleaned = self._prepare_references(
                references, paths, progress, separator_spec=separator_spec)
            normalized_negative_groups, negative_duration_groups = (
                self._prepare_negative_references(
                    negative_reference_groups,
                    paths,
                    progress,
                    separator_spec=separator_spec,
                )
            )
            from ..audio import is_effectively_silent

            # Address the original media before any decode, masking or model work.
            source_sha = _source_sha256 or file_digest(target)
            cache_settings = {
                **media_cache_dependencies(guide_for_tracks, use_singing=self.options.use_singing_detector,
                                           use_overlap=self.options.use_overlap_detector,
                                           vocal_separator_digest=separator_digest),
                "overlap_threshold": self.options.overlap_threshold,
                "audio_stream_index": audio_stream_index,
            }
            cache_args = (source_sha, self.options.singing_threshold,
                          self.options.use_singing_detector, self.options.use_overlap_detector)
            cache_dir = common.media_cache_dir(*cache_args, **cache_settings)
            persist_cache = common.os.environ.get('VOICE_EXTRACT_PERSIST_CACHE') == '1'
            cache_hit = common.media_cache_hit(*cache_args, **cache_settings) if persist_cache else None
            cache_data = common.load_media_cache(cache_hit) if cache_hit is not None else {}
            self._media_cache_hit = bool(cache_data)
            self._media_cache_data = cache_data
            self._media_cache_dir = cache_dir
            self._media_cache_src_sha = source_sha
            pre_singing_spans: list[common.TimeSpan] = []
            if cache_data:
                target_duration = cache_data["target_duration"]
                # The unmasked mono source also serves all later raw-channel reads.
                target_normalized = cache_hit / "target_raw_16k.wav"
                raw_original = target_normalized
                stem = cache_hit / "target_vocals.wav"
                target_for_separator = None
                pre_singing_spans = [common.TimeSpan(*span) for span in cache_data['pre_singing_spans']]
                progress(0.16, "媒体缓存命中：已恢复音轨与检测结果")
            else:
                if audio_stream_index is not None:
                    target_normalized = common.normalize_audio(
                        target, paths["normalized_target"], sample_rate=44100, stereo=True,
                        audio_stream_index=audio_stream_index)
                else:
                    target_normalized = common.normalize_audio(
                        target, paths["normalized_target"], sample_rate=44100, stereo=True)
                target_duration = common.probe_duration(target_normalized)
                # Preserve the original identity channel before separation.
                raw_original = common.normalize_audio(
                    target_normalized, paths["root"] / "target_raw_16k.wav",
                    sample_rate=16000, stereo=False)
                target_for_separator = target_normalized
                if self.options.use_singing_detector:
                    singing_detector = common.pooled_encoder(common.SingingDetector, self.device, common.PANNS_MODEL)
                    _non_singing, pre_singing_spans = singing_detector.clean_spans(
                        raw_original, [common.TimeSpan(0., target_duration)],
                        self.options.singing_threshold, source_mode="raw",
                        progress=lambda value, message: progress(.12 + .04 * value, message))
                    if pre_singing_spans and guide_for_tracks is not None:
                        pre_singing_spans = protect_pre_uvr_dialogue(pre_singing_spans, guide_for_tracks)
                    if pre_singing_spans:
                        target_for_separator = common.mute_spans(
                            target_normalized, paths['singing_removed_target'], pre_singing_spans)
                if separator_spec.kind == "uvr_vr":
                    common.pad_for_separator(target_for_separator)
            self._stage_audit["source_duration_seconds"] = round(target_duration, 5)
            self._trace_spans('pre_uvr_singing_mask', pre_singing_spans)
            reference_stems = []
            reference_items = []
            paths["reference_stems"].mkdir(parents=True, exist_ok=True)
            for index, path in enumerate(normalized_refs, start=1):
                stem_path = paths["reference_stems"] / f"reference_{index:03d}_vocals.wav"
                reference_stems.append(stem_path)
                if reference_precleaned[index - 1]:
                    # Reuse the clean mono reference without another separation.
                    common.shutil.copyfile(path, stem_path)
                else:
                    reference_items.append((path, stem_path))
            negative_stem_groups = []
            for group_index, group in enumerate(normalized_negative_groups, start=1):
                group_dir = paths["negative_stems"] / f"role_{group_index:03d}"
                group_dir.mkdir(parents=True, exist_ok=True)
                group_stems = []
                for reference_index, path in enumerate(group, start=1):
                    destination = group_dir / f"reference_{reference_index:03d}_vocals.wav"
                    group_stems.append(destination)
                    if (group_index, reference_index) in getattr(self, "_negative_reference_precleaned", ()):
                        common.shutil.copyfile(path, destination)
                    else:
                        reference_items.append((path, destination))
                negative_stem_groups.append(group_stems)
            target_item = None
            if not cache_data:
                stem = paths["stems"] / "target_vocals.wav"
                target_item = (target_for_separator, stem)
            try:
                _separate_stems(
                    self, reference_items, target_item, separator_digest,
                    lambda value, message: progress(0.16 + 0.24 * value, message), separator_spec=separator_spec)
            except ValueError as exc:
                if (target_for_separator is None or "有效信号" not in str(exc)
                        or not is_effectively_silent(target_for_separator)):
                    raise
                # A fully silent target has no sentence by definition. Return
                # the same empty artifact shape as a music-only target.
                output_dir = paths["output"]
                output_dir.mkdir(parents=True, exist_ok=True)
                manifest, transcript, archive = self._write_outputs(
                    [],
                    [],
                    target_normalized,
                    target.name,
                    paths,
                    progress,
                    create_archive=create_archive,
                )
                progress(1.0, "完成：目标音频没有人声")
                return common.PipelineResult(job_id, output_dir, archive, [], [], manifest, transcript)
            for reference_stem, original_duration in zip(reference_stems, reference_durations):
                common.trim_audio_in_place(reference_stem, original_duration)
            for group_stems, durations in zip(negative_stem_groups, negative_duration_groups):
                for reference_stem, original_duration in zip(group_stems, durations):
                    common.trim_audio_in_place(reference_stem, original_duration)
            if not cache_data:
                common.trim_audio_in_place(stem, target_duration)

            vad_tools = common.FunASRTools(self.device)
            target_vad_inputs = []
            raw_vad_target = None
            if not cache_data:
                # Cache both VAD domains regardless of the current export mode.
                raw_vad_target = raw_original
                target_vad_inputs = [stem, raw_vad_target]
            vad_map = vad_tools.vad_many(
                [*reference_stems,
                 *(item for group in negative_stem_groups for item in group),
                 *target_vad_inputs],
                progress=lambda value, message: progress(0.40 + 0.08 * value, message))
            if cache_data:
                vad_map[stem] = [common.TimeSpan(*span) for span in cache_data["initial_vad"]]
                raw_target_vad = [common.TimeSpan(*span) for span in cache_data["raw_initial_vad"]]
            else:
                raw_target_vad = list(vad_map.get(raw_vad_target, []))
            initial_vad = list(vad_map.get(stem, []))
            self._trace_spans("raw_initial_vad", raw_target_vad)
            self._trace_spans("initial_vad", vad_map.get(stem, []))
            if self._subtitle_guide is not None:
                guide = self._subtitle_guide
                guide.calibrate(vad_map.get(stem, []))
                if guide.aligned:
                    progress(0.48, f"字幕时间轴已对齐：偏移 {guide.offset:+.2f} 秒，{len(guide.anchors)} 个锚点")
                    progress(0.48, "字幕已对齐：纯声学主线独立运行，字幕台词交给第二路审核")
                else:
                    progress(0.48, "字幕与音频时间轴缺少可靠对应，已回退到原始切分流程")
            self._subtitle_guide = None
            self._candidate_cut_anchors = ()
            self._trace_spans("subtitle_assisted_vad", vad_map.get(stem, []))
            reference_clips, raw_reference_clips = self._make_paired_reference_clips(
                reference_stems, normalized_refs, vad_map,
                paths["reference_clips"], paths["raw_reference_clips"],
            )
            negative_reference_clips, raw_negative_reference_clips = self._make_negative_reference_clips(
                negative_stem_groups, normalized_negative_groups, vad_map, paths,
            )
            self._pitch_guard = common.PitchRegisterGuard(reference_clips)
            self._subtitle_join_guard = common.SubtitleJoinGuard(
                common.ASSET_ROOT / "models", reference_clips, raw_reference_clips)
            # Keep VAD boundaries until independent speaker evidence permits a join.
            target_waveform = common.load_mono(stem, 16000)
            combined_vad, raw_recovered = common.recover_raw_vad(
                vad_map.get(stem, []), raw_target_vad, pre_singing_spans, stem_waveform=target_waveform,
            )
            vad_spans = list(combined_vad)
            self._raw_vad_recovered = raw_recovered
            self._trace_spans('raw_vad_recovered', raw_recovered)
            self._trace_spans("atomic_speech_islands", vad_spans)
            subtitle_track_enabled = (guide_for_tracks is not None and guide_for_tracks.aligned)
            if not vad_spans and not subtitle_track_enabled:
                if persist_cache and not cache_data and common._cache_waveforms_ready(stem, raw_original):
                    common.save_media_cache(cache_dir, source_sha, stem, raw_original, {
                        "target_duration": target_duration, "detector_spans": [],
                        "initial_vad": [[v.start, v.end] for v in initial_vad],
                        "raw_initial_vad": [[v.start, v.end] for v in raw_target_vad],
                        "pre_singing_spans": [[v.start, v.end] for v in pre_singing_spans],
                        "residual_singing": [], "singing_blocks": [],
                        "overlap_evidence": [], "overlap_blocks": []})
                manifest, transcript, archive = self._write_outputs(
                    [],
                    [],
                    stem,
                    target.name,
                    paths,
                    progress,
                    create_archive=create_archive,
                )
                progress(1.0, "完成：目标音频未检测到讲话")
                return common.PipelineResult(
                    job_id,
                    paths["output"],
                    archive,
                    [],
                    [],
                    manifest,
                    transcript,
                )

            self._verified_fallback_registry = {}
            self._verified_fallback_anchors = []
            accepted_turns: list[common.CandidateSentence] = []
            rejected: list[common.CandidateSentence] = []
            # Evidence is reusable only for the exact detector input islands.
            # A new subtitle can recover speech outside old VAD coverage; then
            # re-evaluate that evidence without invalidating the UVR/audio cache.
            detector_spans = [[span.start, span.end] for span in vad_spans]
            reuse_evidence = bool(cache_data) and cache_data["detector_spans"] == detector_spans
            if self.options.use_singing_detector and not reuse_evidence and singing_detector is None:
                singing_detector = common.pooled_encoder(common.SingingDetector, self.device, common.PANNS_MODEL)
            overlap_detector = (common.pooled_encoder(common.OverlapDetector, self.device, common.OVERLAP_MODEL)
                                if self.options.use_overlap_detector and not reuse_evidence else None)
            verifier = common.DualSpeakerVerifier(
                self.device,
                status=lambda message: progress(0.49, message),
                cache_enabled=self.options.cluster_embedding_cache,
            )
            try:
                profile = verifier.build_channel_profile(
                    reference_clips,
                    raw_reference_clips,
                    self.options.speaker_threshold,
                )
                if reference_clips:
                    kept_idxs = getattr(profile.primary, "reference_indexes", ()) or ()
                    self._reference_audio_paths = [
                        reference_clips[i] for i in kept_idxs if 0 <= i < len(reference_clips)
                    ] or list(reference_clips)
                    self._tail_scorer_cache = None
                    short_refs = [
                        common.Path(clip).name for clip in reference_clips
                        if common.probe_duration(common.Path(clip)) < 0.8
                    ]
                    dropped_count = max(0, len(reference_clips) - len(kept_idxs)) if kept_idxs else 0
                    ref_warnings = []
                    if dropped_count:
                        ref_warnings.append(f"参考音频体检：剔除 {dropped_count} 条离群参考切片")
                    if short_refs:
                        ref_warnings.append(f"参考音频体检：{len(short_refs)} 条有效讲话不足 0.8s")
                    if len(self._reference_audio_paths) <= 2:
                        ref_warnings.append(f"参考音频体检：有效参考仅 {len(self._reference_audio_paths)} 条，已自动降阶校准")
                    self._stage_audit["reference_audit"] = {
                        "total_clips": len(reference_clips),
                        "kept_clips": len(self._reference_audio_paths),
                        "short_clips": short_refs,
                        "warnings": ref_warnings,
                    }
                    if ref_warnings:
                        progress(0.49, "；".join(ref_warnings))
                exclusion_profiles: list[common.ExclusionSpeakerProfile] = []
                if negative_reference_clips:
                    progress(
                        0.49,
                        f"建立 {len(negative_reference_clips)} 个排除角色声纹边界",
                    )
                    exclusion_profiles = verifier.build_channel_exclusion_profiles(
                        negative_reference_clips,
                        profile,
                        raw_reference_groups=raw_negative_reference_clips,
                    )
                raw_target_waveform = common.load_mono(raw_original, 16000)
                # Normalize tiny decoder/resampler length differences without
                # shifting the shared timeline.  Large mismatches remain
                # visible to the per-span dual-channel duration guard.
                if abs(raw_target_waveform.numel() - target_waveform.numel()) <= 1600:
                    if raw_target_waveform.numel() < target_waveform.numel():
                        raw_target_waveform = common.torch.nn.functional.pad(
                            raw_target_waveform,
                            (0, target_waveform.numel() - raw_target_waveform.numel()),
                        )
                    elif raw_target_waveform.numel() > target_waveform.numel():
                        raw_target_waveform = raw_target_waveform[
                            : target_waveform.numel()
                        ]
                self._raw_target_waveform = raw_target_waveform
                self._episode_waveform = target_waveform
                from .s04_features import FrameFeatureStage
                feature_buses = feature_context.enter_context(
                    FrameFeatureStage().run((target_waveform, raw_target_waveform)))
                # Filter each smallest silence-delimited island before any
                # joining.  Otherwise one overlap elsewhere in a long merged
                # block incorrectly deletes a clean target utterance.
                clean_atomic_spans = list(vad_spans)
                blocked_join_spans: list[common.TimeSpan] = []
                residual_singing: list[common.TimeSpan] = []
                singing_blocks: list[common.TimeSpan] = []
                ran_track1_singing = False
                if self.options.use_singing_detector:
                    ran_track1_singing = True
                    if reuse_evidence:
                        residual_singing = [common.TimeSpan(*span) for span in cache_data["residual_singing"]]
                    else:
                        _post_clean, residual_singing = singing_detector.clean_spans(
                            stem, clean_atomic_spans, self.options.singing_threshold,
                            source_mode="stem", detect_instrumental=True, raw_waveform=raw_target_waveform,
                            waveform=target_waveform, sample_rate=16000,
                            progress=lambda value, message: progress(0.49 + 0.03 * value, message))
                    singing_evidence = [*pre_singing_spans, *residual_singing]
                    clean_atomic_spans, singing_blocks = self._partition_tainted_spans(
                        clean_atomic_spans,
                        singing_evidence,
                        minimum_overlap_seconds=0.20,
                        minimum_fraction=0.15,
                        waveform=target_waveform,
                    )
                    blocked_join_spans.extend(singing_blocks)
                    rejected.extend(
                        common.CandidateSentence(
                            span.start,
                            span.end,
                            "",
                            reject_reason="检测到有人唱歌",
                            singing_score=self.options.singing_threshold,
                        )
                        for span in singing_blocks
                    )
                self._trace_spans("residual_singing_evidence", residual_singing)
                self._trace_spans("singing_blocked_islands", singing_blocks)

                overlap_evidence: list[common.TimeSpan] = []
                overlap_blocks: list[common.TimeSpan] = []
                ran_track1_overlap = False
                if clean_atomic_spans and self.options.use_overlap_detector:
                    ran_track1_overlap = True
                    if reuse_evidence:
                        overlap_evidence = [common.TimeSpan(*span) for span in cache_data["overlap_evidence"]]
                    else:
                        _overlap_clean, overlap_evidence = overlap_detector.clean_spans(
                            stem, vad_spans, self.options.overlap_threshold,
                            padding=0.0,
                            progress=lambda value, message: progress(0.52 + 0.03 * value, message),
                            waveform=target_waveform)
                    clean_atomic_spans, overlap_blocks = self._partition_tainted_spans(
                        clean_atomic_spans,
                        overlap_evidence,
                        minimum_overlap_seconds=0.08,
                        minimum_fraction=0.04,
                        waveform=target_waveform,
                    )
                    blocked_join_spans.extend(overlap_blocks)
                    rejected.extend(
                        common.CandidateSentence(
                            span.start,
                            span.end,
                            "",
                            reject_reason="检测到多人同时发声",
                            overlap_score=self.options.overlap_threshold,
                        )
                        for span in overlap_blocks
                    )
                self._trace_spans("overlap_evidence", overlap_evidence)
                self._trace_spans("subtitle_overlap_evidence", [])
                self._trace_spans("overlap_blocked_islands", overlap_blocks)
                if persist_cache and not cache_data:
                    front_stages = {"target_duration": target_duration,
                                    "detector_spans": detector_spans}
                    front_stages.update({
                        name: [[span.start, span.end] for span in spans]
                        for name, spans in (
                            ('pre_singing_spans', pre_singing_spans),
                            ("initial_vad", initial_vad), ("raw_initial_vad", raw_target_vad),
                            ("residual_singing", residual_singing), ("singing_blocks", singing_blocks),
                            ("overlap_evidence", overlap_evidence), ("overlap_blocks", overlap_blocks))})
                    if common._cache_waveforms_ready(stem, raw_original):
                        common.save_media_cache(cache_dir, source_sha, stem, raw_original, front_stages)

                # Raw VAD contributes coordinates and identity evidence only.
                # Analysis and export continue to use the separated vocal stem.
                raw_recovered = [common.TimeSpan(max(raw.start, clean.start), min(raw.end, clean.end))
                    for raw in raw_recovered for clean in clean_atomic_spans
                    if min(raw.end, clean.end) - max(raw.start, clean.start) >= common.MIN_TARGET_SECONDS - 1e-9]
                self._raw_vad_recovered = raw_recovered
                self._raw_blocked_spans = tuple([
                    *blocked_join_spans,
                    *(common.TimeSpan(max(0., s.start-.03), s.end+.03)
                      for s in [*pre_singing_spans, *residual_singing, *overlap_evidence])])
                clean_atomic_spans = self._merge_short_silence_same_speaker(
                    clean_atomic_spans, verifier, profile, target_waveform,
                    progress=lambda v,m: progress(.54+.005*v,m),
                    maximum_silence_seconds=self.options.silence_split_seconds,
                    forbidden_joins=self._raw_blocked_spans)
                if self.options.use_shot_boundaries:
                    from ..shot_boundaries import shot_cut_proposals
                    try:
                        shots = shot_cut_proposals(target, source_sha)
                    except (OSError, RuntimeError, ValueError) as exc:
                        common.LOGGER.warning('镜头切点不可用，继续声学切分：%s',exc)
                        shots = []
                    self._candidate_cut_anchors = tuple(sorted(set(self._candidate_cut_anchors) | set(shots)))
                    self._stage_audit['shot_boundaries'] = {'proposals':shots,'identity_authority':False}
                # Shots and acoustic valleys are proposals to the same dual
                # encoder confirmer; only confirmed changes permit surgery.
                single_speaker_parts = self._split_micro_window_changes(
                    clean_atomic_spans, verifier, profile, target_waveform,
                    progress=lambda value, message: progress(0.54 + .01 * value, message))
                review_pool = list(single_speaker_parts)
                self._candidate_cut_anchors = tuple(sorted(set(self._candidate_cut_anchors)
                    | set(self._speaker_change_points)))
                self._stage_audit['sentence_first'] = {
                    'natural_sentences': len(clean_atomic_spans),
                    'cut_anchors': list(self._candidate_cut_anchors),
                    'confirmed_change_points': list(self._speaker_change_points),
                    'anchors_split_preverification': False}
                self._trace_spans('raw_vad_recovered_clean', raw_recovered)
                self._trace_spans("clean_speech_islands", clean_atomic_spans)

                progress(
                    0.55,
                    f"最小语音岛过滤完成：剩余 {len(clean_atomic_spans)} 段；"
                    f"舍弃歌声 {sum(item.reject_reason == '检测到有人唱歌' for item in rejected)} 段、"
                    f"多人重叠 {sum(item.reject_reason == '检测到多人同时发声' for item in rejected)} 段",
                )
                if not clean_atomic_spans and not subtitle_track_enabled:
                    manifest, transcript, archive = self._write_outputs(
                        [],
                        rejected,
                        stem,
                        target.name,
                        paths,
                        progress,
                        create_archive=create_archive,
                    )
                    progress(1.0, "完成：过滤后没有单人讲话")
                    return common.PipelineResult(
                        job_id,
                        paths["output"],
                        archive,
                        [],
                        rejected,
                        manifest,
                        transcript,
                    )

                # Pre-run uncovered Track 2 singing/overlap checks BEFORE evicting
                # front-stage detectors from GPU so Track 2 never reloads them.
                precomputed_cue_spans = None
                precomputed_cue_audit = None
                track2_extra_singing = None
                track2_extra_overlap = None
                if subtitle_track_enabled:
                    from .dual_track import cue_units, _uncovered_spans
                    precomputed_cue_audit = {}
                    precomputed_cue_spans = cue_units(
                        guide_for_tracks, target_waveform,
                        vad_tools=vad_tools, acoustic_vad=vad_spans,
                        audit=precomputed_cue_audit,
                    )
                    uncovered_cues = _uncovered_spans(precomputed_cue_spans, vad_spans)
                    if uncovered_cues:
                        if self.options.use_singing_detector and not reuse_evidence and singing_detector is not None:
                            _, track2_extra_singing = singing_detector.clean_spans(
                                stem, uncovered_cues, self.options.singing_threshold,
                                source_mode="stem", detect_instrumental=True, raw_waveform=raw_target_waveform,
                                waveform=target_waveform, sample_rate=16000,
                                progress=lambda value, message: progress(0.545 + 0.002 * value, '字幕预检：' + message),
                            )
                        if self.options.use_overlap_detector and not reuse_evidence and overlap_detector is not None:
                            _, track2_extra_overlap = overlap_detector.clean_spans(
                                stem, uncovered_cues, self.options.overlap_threshold,
                                padding=0.0,
                                progress=lambda value, message: progress(0.547 + 0.002 * value, '字幕预检：' + message),
                                waveform=target_waveform,
                            )
                    elif not reuse_evidence:
                        track2_extra_singing = [] if self.options.use_singing_detector else None
                        track2_extra_overlap = [] if self.options.use_overlap_detector else None

                prepare_identity_models()
                from ..stages.s05_identity import IdentityInput
                from .dual_track import run_tracks
                identity_result = run_tracks(IdentityInput(
                    self, target_waveform, list(clean_atomic_spans), vad_spans, verifier,
                    profile, exclusion_profiles, rejected, stem, reference_clips,
                    negative_reference_clips, raw_original, source_sha, job_id, progress,
                    source_name=target.name),
                    guide_for_tracks, pre_singing_spans, vad_tools=vad_tools,
                    track1_singing=residual_singing if ran_track1_singing else None,
                    track1_overlap=overlap_evidence if ran_track1_overlap else None,
                    precomputed_cue_spans=precomputed_cue_spans,
                    precomputed_cue_audit=precomputed_cue_audit,
                    track2_extra_singing=track2_extra_singing,
                    track2_extra_overlap=track2_extra_overlap, bootstrap_root=_episode_output)
                self._subtitle_guide = guide_for_tracks
                accepted_turns = guard_merged_selection(self, identity_result.accepted, rejected)
                review_pool.extend(identity_result.review_spans)
                self._stage_audit['shared_features'] = [
                    {'computed_frames': bus.computed_frames, 'requested_frames': bus.reused_frames}
                    for bus in feature_buses]
            finally:
                # Release frame feature caches before Whisper STT to keep peak RAM bounded.
                feature_context.close()

            accepted = list(accepted_turns)
            if self.options.user_excluded_spans:
                excluded_spans = [common.TimeSpan(*s) for s in self.options.user_excluded_spans]
                kept_direct = []
                for candidate in accepted:
                    if any(min(candidate.end, b.end) > max(candidate.start, b.start) for b in excluded_spans):
                        candidate.accepted = False
                        candidate.reject_reason = "用户标记为非目标区间"
                        rejected.append(candidate)
                    else:
                        kept_direct.append(candidate)
                accepted = kept_direct
            fragments = ()
            if not self.options.use_stt:
                for candidate in accepted:
                    candidate.text = candidate.whisper_text = ""
            elif accepted:
                progress(.80, f"直接合流：对 {len(accepted)} 个通过区间转写并保留完整音频")
                fragments = self._transcribe_spans(
                    stem, [common.TimeSpan(c.start,c.end) for c in accepted],
                    progress=lambda value,message: progress(.80+.13*value,message),
                    waveform=target_waveform)
                attach_episode_transcripts(accepted, fragments, forced_language=self.options.stt_language,
                                           normalize_punctuation=False)
            finalize_direct_transcripts(
                self, [(accepted, rejected)], fragments, target_waveform,
                progress=lambda _value, message: progress(0.92, message))

            from ..acoustic_qc import apply_safe_export_padding
            export_blocks = [*self._raw_blocked_spans,
                             *(common.TimeSpan(*s) for s in self.options.user_excluded_spans)]
            apply_safe_export_padding(
                accepted, target_waveform, pad_seconds=float(self.options.pad_seconds),
                blocked_spans=[*export_blocks, *self._direct_identity_blocks], other_speech_spans=review_pool,
            )

            if self.options.export_all_sentences:
                from ..review_navigation import annotate_navigation
                remaining = remaining_sentences(
                    self, review_pool, accepted, export_blocks, stem, target_waveform, guide_for_tracks,
                    lambda value, message: progress(.94 + .01 * value, message),
                )
                if remaining:
                    annotate_navigation(remaining,target_waveform,verifier,profile)
                rejected.extend(remaining)
                self._trace_spans('remaining_single_speech',remaining)
                self._stage_audit['remaining_export'] = {
                    'count':len(remaining), 'excluded_target_spans':[[c.start,c.end] for c in accepted],
                    'target_voice_filter':False}
            self._finish_transcripts(accepted, guide_for_tracks,
                                     lambda value, message: progress(.95 + .01 * value, message))
            self._trace_spans("final_accepted", accepted)
            from ..training_context import save_training_context
            save_training_context(paths["output"], target, reference_clips,
                                  identity_references=references, source_sha256=source_sha)
            manifest, transcript, archive = self._write_outputs(
                accepted,
                rejected,
                stem,
                target.name,
                paths,
                progress,
                create_archive=create_archive,
                source_media=target,
                audio_stream_index=audio_stream_index,
            )
            progress(1.0, f"完成：保留 {len(accepted)} 句，舍弃 {len(rejected)} 句")
            return common.PipelineResult(job_id, paths["output"], archive, accepted, rejected, manifest, transcript)
        finally:
            self._tail_scorer_cache = None
            self._reference_sha256 = []
            self._reference_audio_paths = []
            self._cluster_accepted_spans = None
            self._verified_fallback_registry = {}
            self._verified_fallback_anchors = []
            self._local_score_cache = None
            self._raw_blocked_spans = ()
            self._speaker_change_points = ()
            self._candidate_cut_anchors = ()
            self._stage_audit = None
            self._cluster_report = None
            finish_episode(self, verifier, feature_context, singing_detector,
                           has_next=_has_next_episode, root=paths["root"], output=paths["output"])
