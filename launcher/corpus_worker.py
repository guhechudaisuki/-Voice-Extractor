"""Run audio corpus operations in the packaged Python, outside frozen Tk."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import wave


def manifest_path(batch: Path) -> Path:
    path = Path(batch) / "batch_manifest.json"
    return path if path.is_file() else Path(batch) / "manifest.json"


def load_batch_manifest(batch: Path, fallback: dict | None = None) -> dict:
    path = manifest_path(batch)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    if isinstance(fallback, dict) and isinstance(fallback.get("sentences"), list):
        return fallback
    wavs = sorted(Path(batch).glob("*.wav"), key=lambda p: p.name)
    if not wavs:
        raise FileNotFoundError(f"未找到批次清单或 WAV 音频：{batch}")
    sentences = []
    for wav in wavs:
        txt_path = wav.with_suffix(".txt")
        text = txt_path.read_text(encoding="utf-8").strip() if txt_path.is_file() else ""
        duration = 0.0
        try:
            with wave.open(str(wav), "rb") as sound:
                rate = sound.getframerate()
                duration = sound.getnframes() / rate if rate > 0 else 0.0
        except (OSError, EOFError, wave.Error):
            pass
        sentences.append(
            {
                "accepted": True,
                "audio_file": wav.name,
                "start": 0.0,
                "end": duration,
                "text": text,
            }
        )
    return {"sentences": sentences}


def invoke(operation: str, payload: dict) -> dict:
    from launcher.portable_resources import resolve_frozen_python

    python_exe, resource, environment, preamble = resolve_frozen_python()
    script = (
        preamble
        + "import json,sys; from launcher.corpus_worker import execute; "
        + "print(json.dumps(execute(sys.argv[1],json.loads(sys.stdin.read())),ensure_ascii=False))"
    )
    result = subprocess.run(
        [
            str(python_exe),
            "-B",
            "-X",
            "utf8",
            "-c",
            script,
            operation,
        ],
        input=json.dumps(payload, ensure_ascii=False),
        cwd=resource,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        timeout=7200,
    )
    if result.returncode:
        raise RuntimeError("批次处理失败：" + (result.stderr or result.stdout)[-1500:])
    return json.loads(result.stdout.strip().splitlines()[-1])


def execute(operation: str, payload: dict) -> dict:
    if operation == "prepare_seeds":
        from launcher.training_material import prepare_training_audio

        for source, destination in payload["files"]:
            prepare_training_audio(Path(source), Path(destination), fade_ms=15.0, pad_ms=0.0)
        return {}

    if operation == "export_review":
        from launcher.review_export import export_review_zip
        from launcher.review_store import read_review

        batch = Path(payload["batch"])
        manifest = load_batch_manifest(batch, payload.get("manifest"))
        reviews = payload.get("reviews")
        if not isinstance(reviews, dict):
            reviews = read_review(batch).get("reviews", {})
        destination = Path(payload["destination"])
        options = payload.get("options") or {}
        stats: dict = {}
        count = export_review_zip(
            batch,
            manifest,
            reviews,
            destination,
            include_material=False,
            gpt_sovits_list=bool(options.get("gpt_sovits_list", True)),
            min_quality_grade=options.get("min_quality_grade"),
            speaker=str(options.get("speaker", "target")),
            language=str(options.get("language", "JA")),
            stats=stats,
            export_format=str(options.get("export_format", "standard")),
            output_mode=str(options.get("output_mode", "zip")),
            condition_duration=bool(options.get("condition_duration", False)),
            export_video_clips=bool(options.get("export_video_clips", False)),
            min_duration=float(options.get("min_duration", 3.0)),
            max_duration=float(options.get("max_duration", 10.0)),
            fade_ms=float(options.get("fade_ms", 20.0)),
            pad_ms=float(options.get("pad_ms", 0.0)),
        )
        return {"count": count, "stats": stats}

    if operation == "merge":
        from launcher.review_store import read_review
        from launcher.dataset_merger import merge_datasets

        paths = [Path(path) for path in payload["batches"]]
        batches = [
            (
                path,
                load_batch_manifest(path),
                read_review(path).get("reviews", {}),
            )
            for path in paths
        ]
        supported = {"speaker", "language", "target_lufs", "true_peak", "min_quality_grade",
                     "restore_high_frequencies", "export_format", "output_mode", "fade_ms", "pad_ms"}
        options = {key: value for key, value in (payload.get("options") or {}).items() if key in supported}
        return merge_datasets(batches, Path(payload["destination"]), **options)

    raise ValueError("未知批次操作")
