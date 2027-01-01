from __future__ import annotations

import json
import logging
import os
import sys
import traceback
from pathlib import Path


ROOT = Path(__file__).resolve().parent
for _extra in (
    str(ROOT),
    str(ROOT / "launcher"),
    str(ROOT / "vendor"),
    str(ROOT / "python_packages"),
    *(p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p),
):
    if _extra and _extra not in sys.path and Path(_extra).exists():
        sys.path.insert(0, _extra)


def emit(event_type: str, **payload: object) -> None:
    print(
        json.dumps({"type": event_type, **payload}, ensure_ascii=False),
        flush=True,
    )


def _log_runtime_environment() -> None:
    try:
        import torch
        gpu = f"GPU: {torch.cuda.get_device_name()}" if torch.cuda.is_available() else "CPU-only"
        print(f"[运行环境] Python {sys.version.split()[0]} | PyTorch {torch.__version__} | "
              f"CUDA {torch.version.cuda} | cuDNN {torch.backends.cudnn.version()} | {gpu}",
              file=sys.stderr, flush=True)
    except Exception:
        pass


def _report_runtime() -> None:
    try:
        from launcher.feedback import runtime_info
        emit('feedback_runtime', **runtime_info())
    except Exception as exc:
        print(f'反馈运行环境采集失败：{type(exc).__name__}', file=sys.stderr, flush=True)


def _completion_rows(batch, targets, manifest=None):
    """Use the final snapshot, including resumed episodes and regrouped speakers."""
    multi = getattr(batch, "mode", "single") != "single"
    if manifest is None and multi and batch.manifest_path.is_file():
        try:
            manifest = json.loads(batch.manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logging.warning("读取批次清单失败，改用已恢复的分集结果：%s", exc)
    manifest = manifest or {}

    def accepted_records():
        if isinstance(manifest.get("sentences"), list):
            for row in manifest["sentences"]:
                if row.get("accepted"):
                    yield row
            return
        for index, result in enumerate(batch.results):
            for sentence in result.accepted:
                diag = sentence.diagnostics or {}
                yield dict(vars(sentence), target=diag.get("target_name") if multi else targets[index].name,
                           speaker_label=diag.get("speaker_label"), speaker_kind=diag.get("speaker_kind"))

    rows = []
    for record in accepted_records():
        start, end = float(record["start"]), float(record["end"])
        row = {
            "target": str(record.get("target") or ""),
            "text": str(record.get("text") or record.get("whisper_text") or ""),
            "language": str(record.get("language") or "auto"),
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": round(max(0.0, end - start), 3),
            "speaker_score": round(float(record.get("speaker_score") or 0.0), 4),
        }
        for key in ("audio_file", "video_file"):
            row[key] = str(batch.output_dir / record[key]) if record.get(key) else ""
        if multi:
            row.update(speaker_label=str(record.get("speaker_label") or ""),
                       speaker_kind=str(record.get("speaker_kind") or ""))
        rows.append(row)
    rejected = batch.rejected
    remaining_count = manifest.get("remaining_count")
    if remaining_count is None:
        remaining_count = sum(bool(c.diagnostics.get("remaining_sentence_export") and c.audio_file)
                              for c in rejected)
    return rows, int(manifest.get("rejected_count", len(rejected))), int(remaining_count)


def _emit_complete(batch, targets, manifest=None):
    rows, rejected_count, remaining_count = _completion_rows(batch, targets, manifest)
    emit(
        "complete",
        batch_id=batch.batch_id,
        mode=getattr(batch, "mode", "single"),
        speakers=list(getattr(batch, "speakers", ()) or ()),
        output_dir=str(batch.output_dir),
        archive_path=str(batch.archive_path),
        manifest_path=str(batch.manifest_path),
        transcript_path=str(batch.transcript_path),
        accepted_count=len(rows),
        rejected_count=rejected_count,
        remaining_count=remaining_count,
        rows=rows,
    )


def main() -> int:
    if len(sys.argv) != 2:
        emit("error", message="缺少桌面任务配置文件")
        return 2

    request_path = Path(sys.argv[1]).resolve()
    api_key = os.environ.pop("VOICE_EXTRACT_LLM_API_KEY", "")
    asr_api_key = os.environ.pop("VOICE_EXTRACT_ASR_API_KEY", "")
    report_runtime = False
    try:
        request = json.loads(request_path.read_text(encoding="utf-8"))
        report_runtime = bool(request.get('report_runtime'))
        output_root = Path(request["output_root"]).expanduser().resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        os.environ["VOICE_EXTRACT_OUTPUT_ROOT"] = str(output_root)

        resume_mode = None
        if request.get("resume_batch_dir"):
            from extractor.stages.s07_export import archive_ready, recover_batch_checkpoint, resume_archive

            directory = Path(request["resume_batch_dir"]).resolve()
            state, manifest = recover_batch_checkpoint(directory)
            resume_mode = state.get("mode") or "single"
            if archive_ready(state):
                for key in ("targets", "references", "target_roles", "negative_groups", "audio_tracks",
                            "subtitles", "subtitle_tracks", "disabled_subtitles", "export_all_speakers"):
                    if key in state and key in request and request[key] != state[key]:
                        raise ValueError(f"断点批次输入与当前请求不一致：{key}")
                emit("progress", value=0.99, message="已恢复全部分集，仅补写批次 ZIP")
                batch = resume_archive(directory, output_root, state, manifest)
                _emit_complete(batch, [Path(p) for p in state["targets"]], manifest)
                return 0
            del state, manifest

        _log_runtime_environment()
        if report_runtime:
            _report_runtime()
        from extractor.pipeline import ExtractionPipeline, PipelineOptions

        references = [Path(value) for value in request.get("references", [])]
        targets = [Path(value) for value in request.get("targets", [])]
        negative_groups = [
            [Path(value) for value in group]
            for group in request.get("negative_groups", [])
            if group
        ]
        raw_target_roles = request.get("target_roles")
        if isinstance(raw_target_roles, list):
            active_roles = [
                {
                    "name": str(role.get("name") or f"角色_{idx}"),
                    "references": [Path(p) for p in (role.get("references") or ()) if p],
                }
                for idx, role in enumerate(raw_target_roles, start=1)
                if isinstance(role, dict) and any(role.get("references") or ())
            ]
        elif references:
            active_roles = [{"name": "角色 1", "references": references}]
        else:
            active_roles = []
        export_all_speakers = bool(request.get("export_all_speakers", False))
        options_data = request.get("options", {})
        split_seconds = options_data.get("silence_split_seconds")
        max_seconds = options_data.get("silence_max_seconds")
        if split_seconds is None:
            split_seconds = max_seconds if max_seconds is not None else 0.85
        if max_seconds is None:
            max_seconds = split_seconds
        options = PipelineOptions(
            stt_language=options_data.get("stt_language", "auto"),
            asr_engine=options_data.get("asr_engine", "whisper"),
            asr_model=options_data.get("asr_model", "whisper_turbo"),
            asr_model_path=options_data.get("asr_model_path", ""),
            vocal_separator_model=options_data.get("vocal_separator_model", "uvr_hp2"),
            vocal_separator_path=options_data.get("vocal_separator_path", ""),
            vocal_separator_config_path=options_data.get("vocal_separator_config_path", ""),
            vocal_separator_overlap=options_data.get("vocal_separator_overlap", 2),
            use_llm_correction=bool(options_data.get("use_llm_correction", False)),
            use_diarization=bool(options_data.get("use_diarization", True)),
            use_target_extract=bool(options_data.get("use_diarization", True) and options_data.get("use_target_extract", True)),
            use_stt=bool(options_data.get("use_stt", True)),
            cluster_identity_mode=str(options_data.get("cluster_identity_mode",
                "enforce")),
            cluster_bootstrap=bool(options_data.get("cluster_bootstrap", False)),
            cluster_bootstrap_max_rounds=options_data.get("cluster_bootstrap_max_rounds", 3),
            cluster_target_margin=float(options_data.get("cluster_target_margin", .06)),
            cluster_keep_narration=bool(options_data.get("cluster_keep_narration", True)),
            cluster_embedding_cache=bool(options_data.get("cluster_embedding_cache", True)),
            cluster_require_dominant=bool(options_data.get("cluster_require_dominant", False)),
            cluster_wavlm_channel=bool(options_data.get("cluster_wavlm_channel", True)),
            cluster_wespeaker_arbitration=bool(options_data.get("cluster_wespeaker_arbitration", True)),
            cluster_raw_crosscheck=bool(options_data.get("cluster_raw_crosscheck", True)),
            cluster_cross_episode_pool=bool(options_data.get("cluster_cross_episode_pool", True)),
            speaker_threshold=float(options_data.get("speaker_threshold", 0.68)),
            silence_min_seconds=float(options_data.get("silence_min_seconds", 0.20)),
            silence_split_seconds=float(split_seconds),
            silence_max_seconds=float(max_seconds),
            use_overlap_detector=bool(options_data.get("use_overlap_detector", True)),
            use_singing_detector=bool(options_data.get("use_singing_detector", True)),
            export_all_sentences=bool(options_data.get("export_all_sentences", False)),
            export_video_clips=bool(options_data.get("export_video_clips", False)),
            export_sample_rate=int(options_data.get('export_sample_rate', 16000)),
            normalize_lufs=bool(options_data.get("normalize_lufs", False)),
            target_lufs=float(options_data.get("target_lufs", -23.0)),
            cleanup_work=bool(options_data.get("cleanup_work", False)),
        )

        def progress(value: float, message: str) -> None:
            emit(
                "progress",
                value=max(0.0, min(1.0, float(value))),
                message=str(message),
            )

        def on_episode_complete(payload: dict) -> None:
            emit("episode_complete", **payload)

        if not options.use_diarization or not options.use_target_extract:
            active_roles, references, negative_groups = [], [], []
            export_all_speakers = options.use_diarization
        llm_config = dict(request.get("llm_config") or {})
        llm_config["api_key"] = api_key
        asr_api_config = dict(request.get("asr_api_config") or {})
        asr_api_config["api_key"] = asr_api_key
        pipeline = ExtractionPipeline(options=options, llm_config=llm_config, asr_api_config=asr_api_config)
        if (options.use_diarization and len(active_roles) == 1 and not export_all_speakers
                and resume_mode in (None, "single")):
            batch = pipeline.run_many(
                active_roles[0]["references"],
                targets,
                negative_references=negative_groups,
                progress=progress,
                subtitles=request.get("subtitles", {}),
                subtitle_tracks=request.get("subtitle_tracks"),
                disabled_subtitles=request.get("disabled_subtitles"),
                resume_batch_dir=request.get("resume_batch_dir"),
                reserved_batch_id=request.get('reserved_batch_id'),
                audio_tracks=request.get("audio_tracks"),
                on_episode_complete=on_episode_complete,
            )
        else:
            batch = pipeline.run_multi_many(
                active_roles,
                targets,
                negative_references=negative_groups,
                progress=progress,
                subtitles=request.get("subtitles", {}),
                subtitle_tracks=request.get("subtitle_tracks"),
                disabled_subtitles=request.get("disabled_subtitles"),
                export_all_speakers=export_all_speakers,
                resume_batch_dir=request.get("resume_batch_dir"),
                reserved_batch_id=request.get('reserved_batch_id'),
                audio_tracks=request.get("audio_tracks"),
                on_episode_complete=on_episode_complete,
            )
        if report_runtime:
            _report_runtime()
        _emit_complete(batch, targets)
        return 0
    except Exception as exc:
        if report_runtime and 'torch' in sys.modules:
            _report_runtime()
        emit(
            "error",
            message=str(exc),
            traceback=traceback.format_exc(),
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
