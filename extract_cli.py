from __future__ import annotations

import argparse
from dataclasses import asdict
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for _extra in (
    str(ROOT),
    str(ROOT / "vendor"),
    str(ROOT / "python_packages"),
    *(p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p),
):
    if _extra and _extra not in sys.path and Path(_extra).exists():
        sys.path.insert(0, _extra)

from extractor.asr_backend import ASR_ENGINES
from extractor.config import OUTPUT_ROOT
from extractor.languages import normalize_stt_language
from extractor.pipeline import ExtractionPipeline, PipelineOptions
from extractor.types import new_batch_id
from extractor.vocal_separator import VOCAL_SEPARATOR_OVERLAPS, VOCAL_SEPARATOR_PRESETS
from launcher.feedback import BatchFeedback


def main() -> int:
    parser = argparse.ArgumentParser(description="按参考音色提取多个目标文件中的完整讲话句子")
    parser.add_argument("--reference", "-r", action="append", required=True, help="参考音频，可重复")
    parser.add_argument("--target", "-t", action="append", required=True, help="待提取音频，可重复")
    parser.add_argument(
        "--subtitle",
        action="append",
        nargs=2,
        default=[],
        metavar=("TARGET", "SUBTITLE"),
        help="可选字幕绑定：指定本批次中的目标路径和对应字幕路径，可重复",
    )
    parser.add_argument(
        "--exclude-role",
        action="append",
        nargs="+",
        default=[],
        metavar="AUDIO",
        help="可选排除角色音频组；同一参数后的文件属于同一人物，可重复使用该参数",
    )
    parser.add_argument("--threshold", type=float, default=0.68, help="声纹阈值，默认 0.68")
    parser.add_argument("--silence-min", type=float, default=0.20, help="静音合并下限（秒），默认 0.20")
    parser.add_argument("--silence-max", type=float, default=0.85, help="静音切分上限（秒），默认 0.85")
    parser.add_argument(
        "--all-sentences",
        action="store_true",
        help="追加导出最终目标结果之外的全部干净单人单句，单独保存供复核",
    )
    parser.add_argument("--branch-validation", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--video-segments", action="store_true", help="目标包含视频时，同时导出对应的视频片段")
    parser.add_argument("--no-overlap", action="store_true", help="关闭多人重叠检测")
    parser.add_argument(
        "--export-sample-rate",
        type=int,
        default=16000,
        choices=(16000, 24000, 32000, 44100, 48000),
        help="导出采样率；高于 16k 时保留母带",
    )
    parser.add_argument("--no-singing", action="store_true", help="关闭唱歌检测")
    parser.add_argument("--language", type=normalize_stt_language, default="auto", help="自动检测或 Whisper 语种码")
    parser.add_argument("--asr-engine", choices=ASR_ENGINES, default="auto")
    parser.add_argument("--asr-model", help="内置模型 ID 或本地模型目录")
    parser.add_argument("--asr-model-path", default="", help="指定本地模型目录，优先于预设")
    parser.add_argument("--vocal-separator", choices=(*VOCAL_SEPARATOR_PRESETS, "custom"), default="uvr_hp2",
                        help="人声分离模型，默认使用 UVR5 HP2")
    parser.add_argument("--vocal-separator-path", default="", help="自定义人声分离权重文件，优先于预设")
    parser.add_argument("--vocal-separator-config", default="", help="Roformer 配套 YAML，留空自动查找")
    parser.add_argument("--vocal-overlap", type=int, choices=VOCAL_SEPARATOR_OVERLAPS, default=2,
                        help="Roformer 重叠倍率，默认 2，UVR5 VR 忽略")
    parser.add_argument("--asr-api-base-url", default="")
    parser.add_argument("--asr-api-model", default="")
    parser.add_argument("--asr-api-key", default=os.environ.pop("VOICE_EXTRACT_ASR_API_KEY", ""),
                        help="推荐改用 VOICE_EXTRACT_ASR_API_KEY，避免密钥进入命令历史")
    parser.add_argument("--llm-correct", action="store_true", help="使用兼容接口进行纯文本纠偏")
    parser.add_argument("--llm-base-url", default="")
    parser.add_argument("--llm-model", default="")
    parser.add_argument("--llm-api-key", default=os.environ.pop("VOICE_EXTRACT_LLM_API_KEY", ""),
                        help="推荐改用 VOICE_EXTRACT_LLM_API_KEY，避免密钥进入命令历史")
    args = parser.parse_args()
    if args.branch_validation:
        print("--branch-validation 已废弃，已忽略该参数。", file=sys.stderr)
    if args.asr_engine != "openai_api" and (args.asr_api_base_url or args.asr_api_model):
        parser.error("使用 ASR 接口请指定 --asr-engine openai_api")
    if not 0.50 <= args.threshold <= 0.90:
        parser.error("声纹阈值应在 0.50 到 0.90 之间")
    if args.silence_min < 0.0 or args.silence_max < args.silence_min:
        parser.error("静音范围无效，下限不能小于 0 或大于上限")
    subtitle_targets = [Path(target).resolve() for target, _subtitle in args.subtitle]
    if len(set(subtitle_targets)) != len(subtitle_targets):
        parser.error("同一个目标只能绑定一份字幕")

    def progress(value: float, message: str) -> None:
        print(f"[{value * 100:5.1f}%] {message}", flush=True)
        feedback.progress(value, message)

    try:
        options = PipelineOptions(
            stt_language=args.language,
            asr_engine=args.asr_engine,
            asr_model=args.asr_model or "",
            asr_model_path=args.asr_model_path,
            vocal_separator_model=args.vocal_separator,
            vocal_separator_path=args.vocal_separator_path,
            vocal_separator_config_path=args.vocal_separator_config,
            vocal_separator_overlap=args.vocal_overlap,
            use_llm_correction=args.llm_correct,
            speaker_threshold=args.threshold,
            silence_min_seconds=args.silence_min,
            silence_split_seconds=args.silence_max,
            silence_max_seconds=args.silence_max,
            use_overlap_detector=not args.no_overlap,
            use_singing_detector=not args.no_singing,
            export_all_sentences=args.all_sentences,
            export_video_clips=args.video_segments,
            export_sample_rate=args.export_sample_rate,
        )
    except ValueError as exc:
        parser.error(str(exc))
    batch_id = new_batch_id()
    install = Path(os.environ.get('VOICE_EXTRACT_INSTALL_ROOT') or (ROOT.parent if ROOT.name == 'resource' else ROOT))
    feedback = BatchFeedback(install / 'logs', OUTPUT_ROOT / batch_id, {
        'targets': args.target, 'target_roles': [{'references': args.reference}],
        'negative_groups': args.exclude_role, 'options': asdict(options),
    })
    with feedback.cli_session():
        llm_config = dict(base_url=args.llm_base_url, model=args.llm_model, api_key=args.llm_api_key)
        asr_api_config = dict(base_url=args.asr_api_base_url, model=args.asr_api_model, api_key=args.asr_api_key)
        batch = ExtractionPipeline(options, llm_config=llm_config, asr_api_config=asr_api_config).run_many(
            [Path(item) for item in args.reference],
            [Path(item) for item in args.target],
            negative_references=[[Path(item) for item in group] for group in args.exclude_role],
            progress=progress,
            subtitles=dict(args.subtitle),
            reserved_batch_id=batch_id,
            on_episode_complete=feedback.episode,
        )
    accepted_count = sum(len(result.accepted) for result in batch.results)
    rejected_count = sum(len(result.rejected) for result in batch.results)
    print(f"批次目录: {batch.output_dir}")
    print(f"批次压缩包: {batch.archive_path}")
    print(f"批次清单: {batch.manifest_path}")
    print(f"批次文本: {batch.transcript_path}")
    print(f"目标文件: {len(batch.results)} 个; 保留: {accepted_count} 句; 舍弃: {rejected_count} 句")
    for target, result in zip(args.target, batch.results):
        print(f"  {Path(target).name}: 保留 {len(result.accepted)} 句; 舍弃 {len(result.rejected)} 句")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
