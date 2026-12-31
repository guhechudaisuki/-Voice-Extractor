"""Run local model forwards and two short extraction jobs, outside run_all.py.

    python tests/smoke_real_models.py [--device cpu] [--audio speech.wav] [--skip-stt]

CUDA peaks are incremental PyTorch allocations. ORT, CT2 and Vulkan own
separate allocators. Empty ASR text is valid for a deliberately wordless probe.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RATE = 16000
MIB = 1024 ** 2


def _configure(work: Path, device: str) -> Path:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    from launcher.runtime_profile import collect_cuda_dll_dirs

    assets = Path(os.environ.get("VOICE_EXTRACT_ASSET_ROOT") or ROOT.parents[1] / "resource")
    assets = assets.expanduser().resolve()
    cache = Path(os.environ.get("VOICE_EXTRACT_CACHE_ROOT") or assets / "cache")
    # config.py binds these at import. A previous run's feature or media cache
    # must never satisfy a forward check, including on a repeated --audio file.
    os.environ.update(
        VOICE_EXTRACT_ASSET_ROOT=str(assets), VOICE_EXTRACT_CACHE_ROOT=str(work / "cache"),
        VOICE_EXTRACT_WORK_ROOT=str(work / "work"), VOICE_EXTRACT_OUTPUT_ROOT=str(work / "output"),
        VOICE_EXTRACT_DATA_ROOT=str(work), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
    )
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    dlls = collect_cuda_dll_dirs(Path(sys.executable))
    os.environ["PATH"] = os.pathsep.join([*map(str, dlls), str(assets / "tools"), os.environ.get("PATH", "")])
    return cache


def _speech() -> np.ndarray:
    """Excite changing vocal-tract resonances with glottal pulses and breath."""
    from scipy.signal import lfilter

    rng = np.random.default_rng(7351)
    vowels = [(710, 1170, 2580), (300, 2250, 3000), (490, 960, 2410),
              (530, 1850, 2480), (340, 790, 2260), (650, 1550, 2700)]
    lengths = [0.28, 0.23, 0.36, 0.25, 0.37, 0.30, 0.25, 0.40, 0.26, 0.28, 0.34]
    signal = np.zeros(round(3.5 * RATE))
    offset = round(.06 * RATE)
    for i, (length, vowel) in enumerate(zip(lengths, [0, 1, 3, 4, 5, 2, 1, 0, 3, 5, 2])):
        t = np.arange(round(length * RATE)) / RATE
        f0 = np.interp(t / length, [0, .4, 1], rng.uniform([140, 160, 120], [195, 230, 175]))
        phase = np.cumsum(f0 * (1 + .015 * rng.standard_normal(t.size))) / RATE
        pulses = np.diff(np.floor(phase), prepend=0)
        source = lfilter([1], [1, -.90], pulses) + .013 * rng.standard_normal(t.size)
        for frequency, width in zip((*vowels[vowel], 3550), (85, 115, 155, 220)):
            radius = math.exp(-math.pi * width / RATE)
            pole = 2 * radius * math.cos(2 * math.pi * frequency / RATE)
            source = lfilter([1], [1, -pole, radius ** 2], source)
        voice = source / np.max(np.abs(source))
        envelope = np.interp(t / length, [0, .09, .22, .76, .96, 1], [0, .1, 1, .75, 0, 0])
        consonant = np.diff(rng.standard_normal(t.size + 1)) * np.exp(-((t - .027) / .016) ** 2)
        syllable = voice * envelope * rng.uniform(.42, .82) + consonant * (.055 if i % 3 else .015)
        signal[offset:offset + t.size] = syllable
        offset += t.size
        if i == 4:
            offset += round(.10 * RATE)
    return signal.astype(np.float32)


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _inputs(work, audio):
    import soundfile as sf
    import torch
    from extractor.audio import extract_audio_range, load_mono

    if audio is None:
        wave = torch.from_numpy(_speech())
    else:
        path = extract_audio_range(audio.resolve(), work / "source.wav", 0., 3.5)
        wave = load_mono(path, RATE)
    _check(wave.ndim == 1 and len(wave) >= RATE // 2 and bool(wave.isfinite().all())
           and float(wave.square().mean()) > 1e-8, "需要至少 0.5 秒的非静音、有限单声道信号")
    reference, target = work / "reference.wav", work / "dialogue.wav"
    samples = wave.numpy()
    sf.write(str(reference), samples, RATE)
    length = round(2.05 * RATE)
    voiced = np.tile(samples, math.ceil(length / len(samples)))
    first, last = voiced[:length].copy(), voiced[-length:].copy()
    fade = np.linspace(0., 1., RATE // 100)
    for part in (first, last):
        part[:len(fade)] *= fade
        part[-len(fade):] *= fade[::-1]
    pad = np.zeros(RATE // 10)
    sf.write(str(target), np.concatenate([pad, first, np.zeros(round(.7 * RATE)), .9 * last, pad]), RATE)
    return reference, target, wave


class Checks:
    def __init__(self):
        self.rows = []
        self.cuda = None
        self.initial_bytes = 0

    def skip(self, name, detail):
        self.rows.append(dict(name=name, status="SKIP", seconds=None, peak_cuda_mib=None, detail=detail))

    def failure(self, name, error):
        self.rows.append(dict(name=name, status="FAIL", seconds=None, peak_cuda_mib=None,
                              detail=f"{type(error).__name__}: {error}"))
        traceback.print_exc()

    def run(self, name, operation, *, clear=False, measure_cuda=True):
        print(f"[RUN] {name}", flush=True)
        started = time.perf_counter()
        peak = before = None
        try:
            if self.cuda and measure_cuda:
                self.cuda.synchronize()
                self.cuda.reset_peak_memory_stats()
                before = self.cuda.memory_allocated()
            detail = operation()
            if self.cuda and measure_cuda:
                self.cuda.synchronize()
            status = "PASS"
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
            status = "FAIL"
        if before is not None:
            peak = round((self.cuda.max_memory_allocated() - before) / MIB, 3)
        self.rows.append(dict(name=name, status=status, seconds=round(time.perf_counter() - started, 3),
                              peak_cuda_mib=peak, detail=detail))
        if clear:
            self.release(final=False)
        return status == "PASS"

    def release(self, final=True):
        from extractor.model_pool import MODEL_POOL

        try:
            MODEL_POOL.clear_task_state()
            _check(not MODEL_POOL._active and not MODEL_POOL._cpu_pinned, "模型仍在使用或 CPU 临时锁定未释放")
            _check(not any(cache.memory for model in MODEL_POOL._models.values()
                           if (cache := getattr(model, "feature_cache", None)) is not None),
                   "模型仍保留任务声纹")
        finally:
            MODEL_POOL.clear()
        _check(not MODEL_POOL._models, "模型池未清空")
        gc.collect()
        if self.cuda:
            self.cuda.synchronize()
            self.cuda.empty_cache()
            left = self.cuda.memory_allocated() - self.initial_bytes
            if final:
                _check(left <= 0, f"模型释放后仍有 {left / MIB:.3f} MiB 新增 PyTorch 显存")
            return f"模型池已清空，PyTorch 显存 {self.cuda.memory_allocated() / MIB:.3f} MiB"
        return "模型池、临时锁定和任务缓存已清空"

    def summary(self):
        print("\n检查项目                     结果       秒   Torch 峰值增量 MiB   说明")
        print("-" * 94)
        for row in self.rows:
            seconds = "-" if row["seconds"] is None else f"{row['seconds']:.2f}"
            peak = "-" if row["peak_cuda_mib"] is None else f"{row['peak_cuda_mib']:.3f}"
            detail = " ".join(str(row["detail"]).splitlines())
            print(f"{row['name']:<28} {row['status']:4} {seconds:>8} {peak:>17}   {detail}")
        counts = {status: sum(r["status"] == status for r in self.rows) for status in ("PASS", "SKIP", "FAIL")}
        print("   ".join(f"{status} {n}" for status, n in counts.items()))
        if self.cuda:
            print("显存统计仅覆盖 PyTorch 分配，不包含 ONNX Runtime、CTranslate2 或 Vulkan。")
        return counts


def _uvr(wave, device):
    from extractor.config import UVR_MODEL, UVR_ROOT
    from extractor.model_pool import MODEL_POOL, resource_key

    sys.path.insert(0, str(UVR_ROOT))
    from extractor.uvr_memory import MemoryUVR

    # MemoryUVR is constructed on CPU. Its production lease performs the GPU move.
    engine = MODEL_POOL.get((resource_key("uvr-hp2", UVR_MODEL), device),
                            lambda: MemoryUVR(UVR_MODEL, device), device=device)
    stem, rate = engine.separate(wave.numpy(), RATE)
    _check(rate > 0 and stem.ndim == 2 and stem.shape[1] == 2 and len(stem) > 0
           and abs(len(stem) / rate - len(wave) / RATE) < .1 and np.isfinite(stem).all(),
           f"UVR5 输出异常 {stem.shape} @ {rate} Hz")
    return f"{engine.device}  {stem.shape} @ {rate} Hz"


def _check_spans(spans, duration):
    for span in spans:
        _check(0 <= span.start < span.end <= duration + .02, f"时间区间无效 {span.start} ~ {span.end}")


def _vad(wave, device):
    from extractor.config import VAD_MODEL
    from extractor.transcription import FunASRTools

    if not (VAD_MODEL / "model.pt").is_file():
        raise FileNotFoundError(VAD_MODEL / "model.pt")
    spans = FunASRTools(device).vad_waveforms({"probe": wave})["probe"]
    _check_spans(spans, len(wave) / RATE)
    return f"{len(spans)} 个语音区间"


def _speaker(factory, weight, wave, device, *, variant=None):
    from extractor.config import ASSET_ROOT
    from extractor.model_pool import MODEL_POOL, pooled_encoder
    from extractor.speaker import CAMPlusVerifier, WavLMSpeakerVerifier, WeSpeakerVerifier

    kwargs = dict(variant=variant, models_root=ASSET_ROOT / "models") if variant else {}
    encoder = pooled_encoder(factory, device, weight, **kwargs)
    if variant:
        vector = encoder.encode(wave, sample_rate=RATE)
        expected = encoder.embedding_size
    elif factory is WeSpeakerVerifier:
        vector = encoder.embeddings_from_waveforms([wave])[0].detach().cpu().numpy()
        expected = encoder.session.get_outputs()[0].shape[-1]
    else:
        vector = encoder._embedding_from_waveform(wave).detach().cpu().numpy()
        # The pool proxy treats nn.Module as callable. Inspect its config on the lease.
        with MODEL_POOL.lease(encoder._key, device) as raw:
            if factory is CAMPlusVerifier:
                expected = raw.embedding_size
            elif factory is WavLMSpeakerVerifier:
                expected = raw.model.config.xvector_output_dim
            else:
                expected = raw.model.embedding_size
    norm = float(np.linalg.norm(vector))
    _check(vector.ndim == 1 and vector.size > 1 and (not isinstance(expected, int) or vector.size == expected)
           and np.isfinite(vector).all() and abs(norm - 1.) < 1e-3,
           f"声纹异常，预期 {expected} 维，实际 {vector.shape}，范数 {norm}")
    return f"{encoder.device}  {vector.size} 维，范数 {norm:.6f}"


def _detector(wave, device, singing):
    from extractor.config import OVERLAP_MODEL, PANNS_MODEL
    from extractor.filters import OverlapDetector, SingingDetector
    from extractor.model_pool import pooled_encoder

    if singing:
        model = pooled_encoder(SingingDetector, device, PANNS_MODEL)
        values = model._scores(wave.unsqueeze(0)).detach().cpu().numpy()
        _check(values.shape == (1, 527), f"CED-Mini 输出维度异常 {values.shape}")
    else:
        model = pooled_encoder(OverlapDetector, device, OVERLAP_MODEL)
        (_, values), = model._infer_windows(wave.numpy(), [(0., len(wave) / RATE)])
        _check(values.ndim == 2 and values.shape[1] == 7 and len(values)
               and np.allclose(values.sum(axis=1), 1., atol=1e-5), f"pyannote 概率矩阵异常 {values.shape}")
    _check(np.isfinite(values).all() and np.min(values) >= 0 and np.max(values) <= 1, "检测概率无效")
    return f"{model.device}  {values.shape}，最大概率 {float(values.max()):.4f}"


def _acoustic_models(checks, wave, device):
    from functools import partial
    from extractor import config
    from extractor.model_store import active_speaker_path
    from extractor.nextgen.anime_embedding import AnimeSpeakerOnnx, _MODEL_FILES
    from extractor.speaker import CAMPlusVerifier, SpeakerVerifier, WavLMSpeakerVerifier, WeSpeakerVerifier

    checks.run("UVR5 HP2", lambda: _uvr(wave, device), clear=True)
    checks.run("FSMN VAD", lambda: _vad(wave, device), clear=True)
    probes = [
        ("ERes2NetV2", SpeakerVerifier, config.SV_MODEL, None),
        ("CAM++", CAMPlusVerifier, config.CAMPLUS_MODEL, None),
        ("WavLM", WavLMSpeakerVerifier, active_speaker_path(config.WAVLM_SV_MODEL), None),
        ("WeSpeaker", WeSpeakerVerifier, config.WESPEAKER_MODEL, None),
        *((f"Anime {v}", AnimeSpeakerOnnx, config.ASSET_ROOT / "models" / path, v)
          for v, path in _MODEL_FILES.items()),
    ]
    for name, factory, weight, variant in probes:
        if not weight.is_file() and factory not in (SpeakerVerifier, CAMPlusVerifier):
            checks.skip(name, f"未安装 {weight.name}")
            continue
        checks.run(name, partial(_speaker, factory, weight, wave, device, variant=variant), clear=True)
    for name, weight, singing in (("CED-Mini", config.PANNS_MODEL, True),
                                  ("pyannote", config.OVERLAP_MODEL, False)):
        if weight.is_file():
            checks.run(name, partial(_detector, wave, device, singing), clear=True)
        else:
            checks.skip(name, f"未安装 {weight.name}")


def _asr_location(spec, preset):
    from extractor import config

    if preset["engine"] == "whisper":
        root = Path(os.environ.get(f"VOICE_EXTRACT_{spec.upper()}_CACHE") or config.WHISPER_CACHE_ROOT)
        return root / ("models--" + preset["model_id"].replace("/", "--"))
    return {"sensevoice_onnx": config.SENSEVOICE_MODEL, "funasr": config.PARAFORMER_MODEL,
            "whisper_vulkan": config.WHISPER_TURBO_GGML}[preset["engine"]]


def _asr_forward(options, cache, reference, wave, device):
    from extractor.asr_backend import ASRTranscriber, resolve_asr_model
    from extractor.types import TimeSpan

    engine, source = resolve_asr_model(options["asr_engine"], options["asr_model"])
    if engine == "whisper" and not (source / "model.bin").is_file():
        # Reuse only a validated conversion of this exact installed snapshot.
        from extractor.model_pool import resource_key
        from extractor.whisper_backend import _is_valid_ct2_dir

        key = resource_key("ct2-whisper-float16-v1", source)
        digest = hashlib.sha256(repr(key).encode()).hexdigest()
        converted = cache / "whisper_ct2" / digest
        if _is_valid_ct2_dir(converted, digest):
            options["asr_model_path"] = str(converted)
    transcriber = ASRTranscriber(device=device, **options)
    duration = len(wave) / RATE
    results = transcriber.transcribe_spans(reference, [TimeSpan(0., duration)], waveform=wave,
                                           raise_api_errors=True)
    _check(isinstance(results, list) and not transcriber.last_batch_errors, "本地转写发生错误")
    _check_spans(results, duration)
    for item in results:
        _check(isinstance(item.whisper_text, str) and isinstance(item.language, str), "转写结果结构异常")
        for word in item.diagnostics.get("word_timestamps", ()):
            _check(0 <= word["start"] < word["end"] <= duration + .02, "词时间戳无效")
    return f"{len(results)} 条转写"


def _local_asr(checks, cache, reference, wave, device, skip):
    from functools import partial
    from extractor.asr_backend import ASR_PRESETS

    if skip:
        checks.skip("ASR", "--skip-stt")
        return {}
    selected = {}
    for spec, preset in ASR_PRESETS.items():
        engine = preset["engine"]
        if not _asr_location(spec, preset).exists():
            checks.skip(spec, "未安装")
        elif engine == "whisper_vulkan" and device == "cpu":
            checks.skip(spec, "CPU 模式未启用 Vulkan")
        else:
            options = dict(asr_engine=engine, asr_model=spec)
            if checks.run(spec, partial(_asr_forward, options, cache, reference, wave, device), clear=True):
                selected = selected or options
    return selected


def _verify_batch(batch, target, mode):
    from extractor.audio import load_mono
    from extractor.config import OUTPUT_ROOT

    root = batch.output_dir.resolve()
    _check(root == OUTPUT_ROOT.resolve() / batch.batch_id and root.is_dir(), f"批次目录无效 {root}")
    _check(batch.manifest_path == root / "batch_manifest.json" and batch.transcript_path.is_file()
           and (root / "batch_manifest.csv").is_file(), "缺少批次清单或字幕文件")
    state = json.loads((root / "batch_state.json").read_text(encoding="utf-8"))
    _check(state["status"] == "completed" and state["completed_indexes"] == [1]
           and state["mode"] == mode and state["batch_id"] == batch.batch_id, "批次未完成或状态不匹配")
    manifest = json.loads(batch.manifest_path.read_text(encoding="utf-8"))
    rows = manifest["sentences"]
    _check(manifest["batch_id"] == batch.batch_id and manifest["mode"] == mode
           and manifest["target_count"] == len(manifest["targets"]) == 1
           and manifest["targets"][0]["target"] == target.name and isinstance(rows, list), "批次或目标记录错误")
    accepted = sum(row["accepted"] is True for row in rows)
    _check(all(isinstance(row["accepted"], bool) for row in rows)
           and accepted == manifest["accepted_count"] and len(rows) - accepted == manifest["rejected_count"],
           "批次计数和句子记录不一致")
    with zipfile.ZipFile(batch.archive_path) as archive:
        _check(archive.read("batch_manifest.json") == batch.manifest_path.read_bytes(), "归档清单与批次不一致")
    if mode == "single":
        child = batch.results[0].output_dir
        audit = json.loads((child / "stage_audit.json").read_text(encoding="utf-8"))
        _check("final_accepted" in audit["stages"] and audit["stages"]["final_accepted"]["count"] == accepted,
               "定向提取未完成最终判定或结果不一致，请用 --audio 指定清晰人声")
    else:
        _check(manifest["export_all_speakers"] and manifest["speakers"] and accepted,
               "无参考提取没有导出人声，请用 --audio 指定清晰人声")
    for result in batch.results:
        _check(root in result.output_dir.resolve().parents and result.manifest_path.is_file()
               and all((result.output_dir / name).is_dir() for name in ("audio", "text")), "分集输出结构不完整")
    for row in rows:
        _check(row["target_index"] == 1 and 0 <= row["start"] < row["end"] <= 5.05, "句子时间或集号错误")
        if row["accepted"] or row.get("audio_file"):
            path = (root / row["audio_file"]).resolve()
            _check(root in path.parents and path.is_file(), f"导出音频缺失 {path}")
            clip = load_mono(path, RATE)
            _check(len(clip) and bool(clip.isfinite().all()), f"无效的导出音频 {path}")
    return f"{len(rows)} 条记录，保留 {accepted} 条"


def _pipeline(reference, target, device, asr, mode):
    from extractor import config
    from extractor.model_store import active_speaker_path
    from extractor.pipeline import ExtractionPipeline, PipelineOptions

    options = PipelineOptions(
        use_target_extract=mode == "single", use_diarization=True, use_shot_boundaries=False,
        use_llm_correction=False, use_stt=bool(asr), cluster_cross_episode_pool=False,
        use_singing_detector=config.PANNS_MODEL.is_file(), use_overlap_detector=config.OVERLAP_MODEL.is_file(),
        cluster_wavlm_channel=active_speaker_path(config.WAVLM_SV_MODEL).is_file(),
        cluster_wespeaker_arbitration=config.WESPEAKER_MODEL.is_file(), **asr,
    )
    pipeline = ExtractionPipeline(options, device=device)
    if mode == "single":
        batch = pipeline.run_many([reference], [target])
    else:
        batch = pipeline.run_multi_many([], [target], export_all_speakers=True)
    return _verify_batch(batch, target, mode)


def _execute(args, work, checks, report):
    cache = _configure(work, args.device)
    import torch
    from extractor.config import ASSET_ROOT
    available = torch.cuda.is_available()
    _check(args.device != "cuda" or available, "指定了 cuda，但当前 PyTorch 无可用 CUDA 设备")
    device = "cuda" if available and args.device != "cpu" else "cpu"
    report.update(device=device, asset_root=str(ASSET_ROOT), torch_version=torch.__version__,
                  cuda_peak_scope="incremental torch.cuda.max_memory_allocated; excludes ORT/CT2/Vulkan")
    print(f"资源目录 {ASSET_ROOT}    PyTorch {torch.__version__}    设备 {device}", flush=True)
    if device == "cuda":
        checks.cuda = torch.cuda
        # Include the persistent cuBLAS workspace in the baseline before loading any models.
        t = torch.zeros((64, 64), device="cuda")
        _ = t @ t
        del t, _
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        checks.initial_bytes = torch.cuda.memory_allocated()
    try:
        reference, target, wave = _inputs(work, args.audio)
        _acoustic_models(checks, wave, device)
        asr = _local_asr(checks, cache, reference, wave, device, args.skip_stt)
        report["pipeline_asr"] = asr.get("asr_model")
        checks.run("Pipeline single", lambda: _pipeline(reference, target, device, asr, "single"))
        checks.run("Pipeline zero_ref", lambda: _pipeline(reference, target, device, asr, "zero_ref"))
    finally:
        # A prior asynchronous CUDA error must not prevent clearing the pool.
        checks.run("ModelPool release", checks.release, measure_cuda=False)


def _write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        staging = Path(temp.name)
    try:
        staging.write_bytes((json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--audio", type=Path, help="取开头最多 3.5 秒，请提供干净人声")
    parser.add_argument("--skip-stt", action="store_true")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    checks = Checks()
    report = {"checks": checks.rows}
    try:
        with tempfile.TemporaryDirectory(prefix="voice_real_") as folder:
            _execute(args, Path(folder), checks, report)
    except Exception as exc:
        checks.failure("Runtime", exc)
    report["counts"] = checks.summary()
    if args.json_out:
        try:
            _check(not args.audio or args.audio.resolve() != args.json_out.resolve(), "报告不能覆盖输入音频")
            _write_report(args.json_out, report)
        except (OSError, ValueError) as exc:
            print(f"报告写入失败 {args.json_out}，{exc}", file=sys.stderr)
            return 1
    return int(bool(report["counts"]["FAIL"]))


if __name__ == "__main__":
    sys.exit(main())
