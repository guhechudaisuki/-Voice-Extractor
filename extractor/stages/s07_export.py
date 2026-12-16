"""s07 export responsibilities; composed by ExtractionPipeline."""
from __future__ import annotations

from .. import pipeline_common as common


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
    ) -> tuple[common.Path, common.Path, common.Path]:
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
                                  sample_rate=export_rate,normalize_level=True)
                common._record_acoustic_quality(candidate,audio_path)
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
                candidate.audio_file = str(rejected_path.relative_to(output_dir))
        subtitle_guide = getattr(self, "_subtitle_guide", None)
        if subtitle_guide is not None:
            for candidate in [*accepted, *rejected]:
                subtitle_guide.annotate(candidate)
        stage_audit = self._stage_audit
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
        csv_path = output_dir / "manifest.csv"
        fields = [
            "audio_file",
            "text_file",
            "video_file",
            "text",
            "language",
            "start",
            "end",
            "speaker_score",
            "window_min_score",
            "window_p20_score",
            "speaker_vote_ratio",
            "window_vote_ratio",
            "speaker_threshold",
            "overlap_score",
            "singing_score",
            "quality_grade",
            "snr_db",
            "accepted",
            "reject_reason",
        ]
        with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = common.csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)

        srt_path = output_dir / "transcript.srt"
        srt_parts: list[str] = []
        for index, candidate in enumerate(accepted, start=1):
            srt_parts.append(
                f"{index}\n{common._srt_time(candidate.start)} --> {common._srt_time(candidate.end)}\n{candidate.text or candidate.whisper_text}\n"
            )
        srt_path.write_text("\n".join(srt_parts), encoding="utf-8")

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
        import os
        from ..nextgen import bootstrap_bank

        progress = progress or common._noop_progress
        reference_paths = [common.Path(path) for path in references if path]
        negative_reference_groups = [
            [common.Path(path) for path in group if path]
            for group in (negative_references or [])
        ]
        negative_reference_groups = [
            group for group in negative_reference_groups if group
        ]
        target_paths = [common.Path(path) for path in targets if path]
        if not reference_paths:
            raise ValueError("请至少提供一段参考音频")
        if not target_paths:
            raise ValueError("请至少提供一段待提取音频")
        missing = [str(path) for path in target_paths if not path.exists()]
        if missing:
            raise FileNotFoundError("待提取音频不存在：" + "，".join(missing))
        subtitle_paths = common.validate_subtitle_bindings(target_paths, subtitles)
        subtitle_track_map: dict[common.Path, int] = {
            common.Path(path).resolve(): int(index) for path, index in (subtitle_tracks or {}).items()
        }
        disabled_subtitle_set: set[common.Path] = {common.Path(path).resolve() for path in (disabled_subtitles or ())}
        audio_track_map: dict[common.Path, int] = {}
        for k, v in (audio_tracks or {}).items():
            if k is not None and v is not None:
                audio_track_map[common.Path(k).resolve()] = int(v)

        resuming = False
        completed_state: dict[int, dict] = {}
        accumulated_cross: list[bootstrap_bank.BootstrapVector] = []
        if resume_batch_dir is not None:
            batch_dir = common.Path(resume_batch_dir).resolve()
            batch_id = batch_dir.name
            batch_dir.mkdir(parents=True, exist_ok=True)
            state_path = batch_dir / "batch_state.json"
            if state_path.is_file():
                resuming = True
                try:
                    saved_state = common.json.loads(state_path.read_text(encoding="utf-8"))
                    for idx_val in saved_state.get("completed_indexes") or ():
                        completed_state[int(idx_val)] = {}
                except (OSError, ValueError):
                    completed_state = {}
            cross_path = batch_dir / "_cross_bank.npz"
            if self.options.cluster_cross_episode_pool and cross_path.is_file():
                try:
                    _, accumulated_cross = bootstrap_bank.load(cross_path)
                except (OSError, ValueError):
                    accumulated_cross = []
        else:
            from ..types import new_batch_id
            batch_id = new_batch_id(reserved_batch_id)
            batch_dir = common.OUTPUT_ROOT / batch_id
            batch_dir.mkdir(parents=True, exist_ok=False)

        results: list[common.PipelineResult] = []
        source_media_map = {target.name: str(target.resolve()) for target in target_paths}
        target_count = len(target_paths)
        manifest_path = batch_dir / "batch_manifest.json"
        csv_path = batch_dir / "batch_manifest.csv"
        transcript_path = batch_dir / "batch_transcript.srt"
        state_path = batch_dir / "batch_state.json"
        cross_path = batch_dir / "_cross_bank.npz"

        def _atomic_write_text(dest: common.Path, text: str, encoding: str = "utf-8") -> None:
            tmp = dest.with_name(dest.name + ".tmp")
            tmp.write_text(text, encoding=encoding)
            os.replace(tmp, dest)

        def _write_batch_snapshot(status: str, completed_indexes: list[int]) -> tuple[list[dict], list[dict]]:
            records: list[dict] = []
            target_summaries: list[dict] = []
            srt_parts: list[str] = []
            srt_index = 1
            for target_item, res in zip(target_paths, results):
                source_path = target_item.resolve()
                selected_track = audio_track_map.get(source_path)
                target_summaries.append(
                    {
                        "target": target_item.name,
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
                    record["target"] = target_item.name
                    record["source_media"] = str(source_path)
                    track = sentence.diagnostics.get("audio_stream_index", selected_track)
                    if track is not None:
                        record["audio_stream_index"] = int(track)
                    records.append(record)
                for sentence in res.accepted:
                    srt_parts.append(
                        f"{srt_index}\n{common._srt_time(sentence.start)} --> {common._srt_time(sentence.end)}\n"
                        f"[{target_item.name}] {sentence.text or sentence.whisper_text}\n"
                    )
                    srt_index += 1
            _atomic_write_text(
                manifest_path,
                common.json.dumps(
                    {
                        "batch_id": batch_id,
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
            fields = [
                "target", "audio_file", "text_file", "video_file", "text", "language",
                "start", "end", "speaker_score", "window_min_score", "window_p20_score",
                "speaker_vote_ratio", "window_vote_ratio", "speaker_threshold",
                "overlap_score", "singing_score", "quality_grade", "snr_db",
                "accepted", "reject_reason",
            ]
            csv_tmp = csv_path.with_name(csv_path.name + ".tmp")
            with csv_tmp.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = common.csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(records)
            os.replace(csv_tmp, csv_path)
            _atomic_write_text(transcript_path, "\n".join(srt_parts))
            _atomic_write_text(
                state_path,
                common.json.dumps(
                    {
                        "batch_id": batch_id,
                        "status": status,
                        "target_count": target_count,
                        "completed_indexes": completed_indexes,
                        "references": [str(p) for p in reference_paths],
                        "targets": [str(p) for p in target_paths],
                        "subtitles": {str(k): str(v) for k, v in subtitle_paths.items()},
                        "subtitle_tracks": {str(path): index for path, index in subtitle_track_map.items()},
                        "disabled_subtitles": sorted(str(path) for path in disabled_subtitle_set),
                        "negative_groups": [[str(p) for p in grp] for grp in negative_reference_groups],
                        "audio_tracks": {str(k): v for k, v in audio_track_map.items()},
                        "options": common.asdict(self.options),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
            )
            return records, target_summaries

        def _load_completed_child(destination: common.Path, target_index: int) -> common.PipelineResult | None:
            child_manifest = destination / "manifest.json"
            if not child_manifest.is_file():
                return None
            try:
                data = common.json.loads(child_manifest.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            dest_name = destination.name
            accepted_list: list[common.CandidateSentence] = []
            rejected_list: list[common.CandidateSentence] = []
            for row in data.get("sentences") or ():
                if not isinstance(row, dict):
                    continue
                af = str(row.get("audio_file") or "")
                tf = str(row.get("text_file") or "")
                vf = str(row.get("video_file") or "")
                if af and not af.startswith(dest_name + "/") and not af.startswith(dest_name + "\\"):
                    af = str(common.Path(dest_name) / af)
                if tf and not tf.startswith(dest_name + "/") and not tf.startswith(dest_name + "\\"):
                    tf = str(common.Path(dest_name) / tf)
                if vf and not vf.startswith(dest_name + "/") and not vf.startswith(dest_name + "\\"):
                    vf = str(common.Path(dest_name) / vf)
                diagnostics = dict(row.get("diagnostics") or {})
                for key in ("source_media", "audio_stream_index"):
                    if row.get(key) is not None:
                        diagnostics[key] = row[key]
                sent = common.CandidateSentence(
                    start=float(row.get("start", 0.0)),
                    end=float(row.get("end", 0.0)),
                    whisper_text=str(row.get("whisper_text") or row.get("text") or ""),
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
            return common.PipelineResult(
                f"{batch_id}_{target_index:03d}",
                destination,
                common.OUTPUT_ROOT / f"{batch_id}_{target_index:03d}.zip",
                accepted_list,
                rejected_list,
                child_manifest,
                destination / "transcript.srt",
            )

        completed_indexes: list[int] = []
        try:
            for target_index, target in enumerate(target_paths, start=1):
                prefix = f"目标文件 {target_index}/{target_count} [{target.name}]"

                def report_target(value: float, message: str, *, _prefix: str = prefix) -> None:
                    overall = ((target_index - 1) + min(1.0, max(0.0, value))) / target_count
                    progress(overall, f"{_prefix} · {message}")

                destination_name = f"{target_index:03d}_{common._safe_name(target.stem, 'target')}"
                destination = batch_dir / destination_name
                reused_result = (
                    _load_completed_child(destination, target_index)
                    if target_index in completed_state
                    else None
                )
                if reused_result is not None:
                    results.append(reused_result)
                    completed_indexes.append(target_index)
                    report_target(1.0, f"断点恢复：跳过已完成，保留 {len(reused_result.accepted)} 句")
                    continue

                report_target(0.0, "准备处理")
                child_job_id = f"{batch_id}_{target_index:03d}"
                target_key = target.resolve()
                result = self.run(
                    reference_paths,
                    target,
                    negative_references=negative_reference_groups,
                    progress=report_target,
                    job_id=child_job_id,
                    create_archive=False,
                    subtitle=subtitle_paths.get(target_key),
                    subtitle_stream_index=subtitle_track_map.get(target_key),
                    disable_subtitle=(target_key in disabled_subtitle_set),
                    cross_bank=tuple(accumulated_cross) if self.options.cluster_cross_episode_pool else (),
                    audio_stream_index=audio_track_map.get(target_key),
                )
                if destination.exists():
                    common.shutil.rmtree(destination)
                common.shutil.move(str(result.output_dir), str(destination))

                old_output_dir = result.output_dir
                old_output_resolved = old_output_dir.resolve()
                dest_resolved = destination.resolve()
                old_manifest_rel = result.manifest_path.relative_to(old_output_dir)
                old_transcript_rel = result.transcript_path.relative_to(old_output_dir)
                for sentence in [*result.accepted, *result.rejected]:
                    if sentence.audio_file:
                        sentence.audio_file = str(common.Path(destination_name) / sentence.audio_file)
                    if sentence.text_file:
                        sentence.text_file = str(common.Path(destination_name) / sentence.text_file)
                    if sentence.video_file:
                        sentence.video_file = str(common.Path(destination_name) / sentence.video_file)
                    for master_key in ('aligned_vocal_audio', 'aligned_raw_audio'):
                        master_val = sentence.diagnostics.get(master_key)
                        if master_val:
                            try:
                                rel_master = common.Path(master_val).relative_to(old_output_resolved)
                                sentence.diagnostics[master_key] = str(dest_resolved / rel_master)
                            except ValueError:
                                pass
                result.output_dir = destination
                result.manifest_path = destination / old_manifest_rel
                result.transcript_path = destination / old_transcript_rel
                # Keep child manifest aligned_vocal_audio pointing to moved _masters directory.
                if result.manifest_path.is_file() and (dest_resolved / '_masters').is_dir():
                    try:
                        child_data = common.json.loads(result.manifest_path.read_text(encoding='utf-8'))
                        for row in child_data.get('sentences', ()):
                            diag = row.get('diagnostics') or {}
                            for master_key in ('aligned_vocal_audio', 'aligned_raw_audio'):
                                mv = diag.get(master_key)
                                if mv:
                                    try:
                                        rel_master = common.Path(mv).relative_to(old_output_resolved)
                                        diag[master_key] = str(dest_resolved / rel_master)
                                    except ValueError:
                                        pass
                        result.manifest_path.write_text(
                            common.json.dumps(child_data, ensure_ascii=False, indent=2), encoding='utf-8')
                    except (OSError, ValueError):
                        pass
                result.archive_path.unlink(missing_ok=True)
                results.append(result)
                completed_indexes.append(target_index)

                if self.options.cluster_cross_episode_pool:
                    new_cross = getattr(self, "_last_episode_cross_vectors", ()) or ()
                    if new_cross:
                        accumulated_cross = bootstrap_bank.deduplicate(
                            [*accumulated_cross, *new_cross], max_items=128
                        )
                        try:
                            bootstrap_bank.save(
                                cross_path,
                                accumulated_cross,
                                source_ids=[v.source_sha256 for v in accumulated_cross],
                            )
                        except (OSError, ValueError):
                            pass

                _write_batch_snapshot("running" if target_index < target_count else "finalizing", completed_indexes)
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

            _write_batch_snapshot("completed", completed_indexes)
            archive_path = common.OUTPUT_ROOT / f"{batch_id}.zip"
            temporary_archive = archive_path.with_suffix(".zip.tmp")
            temporary_archive.unlink(missing_ok=True)
            with common.zipfile.ZipFile(temporary_archive, "w", compression=common.zipfile.ZIP_DEFLATED) as archive:
                for file in batch_dir.rglob("*"):
                    # A batch download is the single archive for all targets;
                    # never nest a child archive or full-episode _masters WAV inside it.
                    rel_parts = file.relative_to(batch_dir).parts
                    if (file.is_file() and file.suffix.lower() != ".zip"
                            and file.name not in {"batch_state.json", "_cross_bank.npz"}
                            and '_training' not in rel_parts and '_masters' not in rel_parts):
                        archive.write(file, file.relative_to(batch_dir))
            with common.zipfile.ZipFile(temporary_archive, "r") as check:
                bad_entry = check.testzip()
                if bad_entry is not None:
                    raise RuntimeError(f"批次压缩包校验失败：{bad_entry}")
            temporary_archive.replace(archive_path)
            progress(1.0, f"批次完成：{target_count} 个目标文件")
            return common.BatchPipelineResult(
                batch_id=batch_id,
                output_dir=batch_dir,
                archive_path=archive_path,
                results=results,
                manifest_path=manifest_path,
                transcript_path=transcript_path,
            )
        except Exception:
            if not results and not resuming:
                common.shutil.rmtree(batch_dir, ignore_errors=True)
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
