from __future__ import annotations

import json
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
        options = PipelineOptions(
            stt_language=options_data.get("stt_language", "auto"),
            asr_engine=options_data.get("asr_engine", "whisper"),
            asr_model=options_data.get("asr_model", "whisper_turbo"),
            asr_model_path=options_data.get("asr_model_path", ""),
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
            silence_split_seconds=float(options_data.get("silence_max_seconds", 0.85)),
            silence_max_seconds=float(options_data.get("silence_max_seconds", 0.85)),
            use_overlap_detector=bool(options_data.get("use_overlap_detector", True)),
            use_singing_detector=bool(options_data.get("use_singing_detector", True)),
            branch_validation=bool(options_data.get("branch_validation", False)),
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
        if options.use_diarization and len(active_roles) == 1 and not export_all_speakers:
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
            rows: list[dict[str, object]] = []
            for target, result in zip(targets, batch.results):
                for sentence in result.accepted:
                    audio_path = (
                        batch.output_dir / sentence.audio_file
                        if sentence.audio_file
                        else None
                    )
                    video_path = (
                        batch.output_dir / sentence.video_file
                        if sentence.video_file
                        else None
                    )
                    rows.append(
                        {
                            "target": target.name,
                            "text": sentence.text or sentence.whisper_text,
                            "language": sentence.language,
                            "start": round(sentence.start, 3),
                            "end": round(sentence.end, 3),
                            "duration": round(sentence.duration, 3),
                            "speaker_score": round(sentence.speaker_score, 4),
                            "audio_file": str(audio_path) if audio_path else "",
                            "video_file": str(video_path) if video_path else "",
                        }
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
            rows = []
            for result in batch.results:
                for sentence in result.accepted:
                    audio_path = (
                        batch.output_dir / sentence.audio_file
                        if sentence.audio_file
                        else None
                    )
                    video_path = (
                        batch.output_dir / sentence.video_file
                        if sentence.video_file
                        else None
                    )
                    diag = sentence.diagnostics or {}
                    rows.append(
                        {
                            "speaker_label": str(diag.get("speaker_label") or ""),
                            "speaker_kind": str(diag.get("speaker_kind") or ""),
                            "target": str(diag.get("target_name") or ""),
                            "text": sentence.text or sentence.whisper_text,
                            "language": sentence.language,
                            "start": round(sentence.start, 3),
                            "end": round(sentence.end, 3),
                            "duration": round(sentence.duration, 3),
                            "speaker_score": round(sentence.speaker_score, 4),
                            "audio_file": str(audio_path) if audio_path else "",
                            "video_file": str(video_path) if video_path else "",
                        }
                    )
            if not rows and batch.manifest_path.is_file():
                try:
                    mdata = json.loads(batch.manifest_path.read_text(encoding="utf-8"))
                    for rec in mdata.get("sentences") or ():
                        if isinstance(rec, dict) and rec.get("accepted"):
                            af = str(rec.get("audio_file") or "")
                            vf = str(rec.get("video_file") or "")
                            rows.append(
                                {
                                    "speaker_label": str(rec.get("speaker_label") or ""),
                                    "speaker_kind": str(rec.get("speaker_kind") or ""),
                                    "target": str(rec.get("target") or ""),
                                    "text": str(rec.get("text") or rec.get("whisper_text") or ""),
                                    "language": str(rec.get("language") or "auto"),
                                    "start": round(float(rec.get("start", 0.0)), 3),
                                    "end": round(float(rec.get("end", 0.0)), 3),
                                    "duration": round(max(0.0, float(rec.get("end", 0.0)) - float(rec.get("start", 0.0))), 3),
                                    "speaker_score": round(float(rec.get("speaker_score", 0.0)), 4),
                                    "audio_file": str(batch.output_dir / af) if af else "",
                                    "video_file": str(batch.output_dir / vf) if vf else "",
                                }
                            )
                except (OSError, ValueError):
                    pass

        manifest_rejected_count = 0
        if getattr(batch, "mode", "single") != "single" and batch.manifest_path.is_file():
            try:
                mdata = json.loads(batch.manifest_path.read_text(encoding="utf-8"))
                manifest_rejected_count = int(mdata.get("rejected_count", 0) or 0)
            except (OSError, ValueError):
                manifest_rejected_count = 0

        if report_runtime:
            _report_runtime()
        emit(
            "complete",
            batch_id=batch.batch_id,
            mode=getattr(batch, "mode", "single"),
            speakers=list(getattr(batch, "speakers", ()) or ()),
            output_dir=str(batch.output_dir),
            archive_path=str(batch.archive_path),
            manifest_path=str(batch.manifest_path),
            transcript_path=str(batch.transcript_path),
            accepted_count=len(rows) if getattr(batch, "mode", "single") != "single" else len(batch.accepted),
            rejected_count=max(len(batch.rejected), manifest_rejected_count) if getattr(batch, "mode", "single") != "single" else len(batch.rejected),
            remaining_count=sum(bool(sentence.diagnostics.get("remaining_sentence_export")
                                     and sentence.audio_file) for sentence in batch.rejected),
            rows=rows,
        )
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
