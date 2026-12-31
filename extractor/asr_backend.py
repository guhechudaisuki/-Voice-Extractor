"""ASR presets, local format detection and span-bounded inference."""
from __future__ import annotations

import http.client
from importlib.util import find_spec
import json
import logging
import os
from pathlib import Path
import socket
import time
from urllib import error, parse, request

from .asr_transport import (
    _NoRedirect, _multipart, _timed_words, _wav, parse_verbose_json, samples_to_wav16k_bytes,
)
from .languages import (
    normalize_stt_language, normalize_transcript_punctuation, resolve_detected_language, whisper_punctuation_prompt,
)
from .model_pool import MODEL_POOL, resource_key
from .types import CandidateSentence, TimeSpan


LOGGER = logging.getLogger(__name__)
ASR_ENGINES = ("auto", "whisper", "whisper_vulkan", "sensevoice_onnx", "funasr", "transformers", "openai_api")
ASR_PRESETS = {
    "whisper_turbo": dict(engine="whisper", model_id="openai/whisper-large-v3-turbo", component_key="whisper_cache"),
    "whisper_turbo_vulkan": dict(engine="whisper_vulkan", model_id="ggerganov/whisper.cpp/ggml-large-v3-turbo-q5_0.bin",
                                 component_key="whisper_turbo_ggml"),
    "whisper_large_v3": dict(engine="whisper", model_id="openai/whisper-large-v3", component_key="whisper_large_v3"),
    "whisper_small": dict(engine="whisper", model_id="openai/whisper-small", component_key="whisper_small"),
    "anime_whisper": dict(engine="whisper", model_id="litagin/anime-whisper", component_key="anime_whisper"),
    "kotoba_whisper_v2": dict(engine="whisper", model_id="kotoba-tech/kotoba-whisper-v2.0-faster",
                              component_key="kotoba_whisper_v2"),
    "sensevoice_small": dict(engine="sensevoice_onnx",
                             model_id="csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
                             component_key="sensevoice_small"),
    "funasr_paraformer": dict(engine="funasr", model_id="iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
                              component_key="paraformer_model"),
}

# The cloud package omits the desktop-only whisper.cpp server.
_HAS_VULKAN = find_spec(f"{__package__}.whisper_vulkan") is not None
if _HAS_VULKAN:
    from .whisper_vulkan import WhisperVulkanServer, resolve_ggml_model, resolve_vulkan_runtime
else:
    ASR_ENGINES = tuple(engine for engine in ASR_ENGINES if engine != "whisper_vulkan")
    ASR_PRESETS = {name: preset for name, preset in ASR_PRESETS.items() if preset["engine"] in ASR_ENGINES}


def _hf_weights(directory: Path) -> bool:
    return (directory / "config.json").is_file() and any(
        (directory / name).is_file() for name in ("model.safetensors", "pytorch_model.bin"))


def _whisper_weights(directory: Path) -> bool:
    if (directory / "model.bin").is_file():
        return any((directory / name).is_file() for name in ("vocabulary.json", "vocabulary.txt"))
    if not _hf_weights(directory):
        return False
    try:
        metadata = json.loads((directory / "config.json").read_text(encoding="utf-8-sig"))
    except (ValueError, OSError):
        return False
    return isinstance(metadata, dict) and metadata.get("model_type") == "whisper"


def _snapshot(directory, valid):
    if valid(directory):
        return directory.resolve()
    snapshots = directory if directory.name == "snapshots" else directory / "snapshots"
    if snapshots.is_dir():
        candidates = (item for item in snapshots.iterdir() if item.is_dir() and valid(item))
        newest = max(candidates, key=lambda item: (item.stat().st_mtime_ns, item.name), default=None)
        if newest:
            return newest.resolve()
    return None


def detect_local_asr_engine(model_path: str | Path) -> str:
    directory = Path(model_path).expanduser()
    if model_path and directory.is_dir():
        if (directory / "model.bin").is_file() or _snapshot(directory, _whisper_weights):
            return "whisper"
        if (directory / "tokens.txt").is_file() and any(
                (directory / name).is_file() for name in ("model.int8.onnx", "model.onnx")):
            return "sensevoice_onnx"
        if (directory / "model.pt").is_file():
            return "funasr"
        if _snapshot(directory, _hf_weights):
            return "transformers"
        if _HAS_VULKAN and any(
                item.is_file() for pattern in ("ggml-*.bin", "*.gguf") for item in directory.glob(pattern)):
            return "whisper_vulkan"
    elif _HAS_VULKAN and model_path and directory.suffix.lower() in (".bin", ".gguf") and directory.is_file():
        return "whisper_vulkan"
    if not _HAS_VULKAN:
        raise ValueError(f"无法识别本地 ASR 模型目录格式：{directory}，请指定 Whisper、SenseVoice、FunASR 或 HF 模型目录")
    raise ValueError(f"无法识别本地 ASR 模型格式：{directory}，请指定 Whisper、SenseVoice、FunASR、HF 目录或 GGML 模型")


def resolve_whisper_snapshot(model_spec: str = "whisper_turbo", model_path: str = "") -> Path:
    from . import config

    spec = str(model_spec or "whisper_turbo").strip()
    if model_path:
        directory = Path(model_path).expanduser()
    elif spec in ASR_PRESETS:
        preset = ASR_PRESETS[spec]
        if preset["engine"] != "whisper":
            raise ValueError("所选模型不属于 Whisper")
        cache = Path(os.environ.get(f"VOICE_EXTRACT_{spec.upper()}_CACHE") or config.WHISPER_CACHE_ROOT)
        directory = cache / ("models--" + preset["model_id"].replace("/", "--"))
    elif spec == "custom":
        raise FileNotFoundError("请指定本地 Whisper 模型目录")
    elif Path(spec).expanduser().is_dir():
        directory = Path(spec).expanduser()
    else:
        cache_name = spec if spec.startswith("models--") else "models--" + spec.replace("/", "--")
        directory = config.WHISPER_CACHE_ROOT / cache_name
    snapshot = _snapshot(directory, _whisper_weights)
    if snapshot:
        return snapshot
    raise FileNotFoundError(f"未找到有效的本地 Whisper 模型（CT2 或 Hugging Face 快照）：{directory}")


def resolve_funasr_model_paths(model_spec: str = "funasr_paraformer", model_path: str = "") -> tuple[Path, Path | None]:
    from . import config

    if model_spec == "custom" and not model_path:
        raise FileNotFoundError("请指定本地 FunASR 模型目录")
    if not model_path and model_spec not in ("funasr_paraformer", "whisper_turbo", "", None):
        model_path = model_spec
    directory = Path(model_path).expanduser() if model_path else config.PARAFORMER_MODEL
    if not (directory / "model.pt").is_file():
        raise FileNotFoundError(f"未找到本地 FunASR 模型：{directory / 'model.pt'}")
    punc = config.PUNC_MODEL if (config.PUNC_MODEL / "model.pt").is_file() else None
    return directory, punc


def resolve_asr_model(engine, model, model_path=""):
    if engine not in ASR_ENGINES:
        raise ValueError("不支持的 ASR 引擎")
    if engine == "openai_api":
        return engine, None
    if not model_path and model and model not in ASR_PRESETS and model != "custom":
        if Path(model).expanduser().exists():
            model_path = model
    if model == "custom" and not model_path:
        raise ValueError("请指定自定义 ASR 模型文件或目录" if _HAS_VULKAN else "请指定自定义 ASR 模型目录")
    if engine == "auto":
        engine = detect_local_asr_engine(model_path) if model_path else ASR_PRESETS.get(model, {}).get("engine")
    if engine == "whisper":
        return engine, resolve_whisper_snapshot(model, model_path)
    if engine == "whisper_vulkan":
        resolve_vulkan_runtime()
        return engine, resolve_ggml_model(model, model_path)
    if engine == "funasr":
        return engine, resolve_funasr_model_paths(model, model_path)
    if engine == "sensevoice_onnx":
        from . import config
        from .sensevoice_onnx import model_files

        directory = Path(model_path).expanduser() if model_path else config.SENSEVOICE_MODEL
        model_files(directory)
        return engine, directory
    if engine == "transformers" and model_path:
        directory = _snapshot(Path(model_path).expanduser(), _hf_weights)
        if directory:
            return engine, directory
        raise FileNotFoundError("Transformers 模型目录须包含 config.json 与 model.safetensors 或 pytorch_model.bin")
    raise ValueError("请指定 ASR 预设或本地模型目录")


def normalize_audio_transcriptions_url(base_url: str) -> str:
    raw = str(base_url or "").strip()
    try:
        parts = parse.urlsplit(raw)
        if (parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None
                or parts.password is not None or parts.query or parts.fragment or parts.port == 0
                or "\\" in raw or any(char.isspace() or ord(char) < 32 for char in raw)):
            raise ValueError
    except ValueError:
        raise ValueError("ASR 地址须为不含凭据和查询参数的 http:// 或 https:// 地址") from None
    path = parts.path.rstrip("/") or "/v1"
    if not path.endswith("/audio/transcriptions"):
        path += "/transcriptions" if path.endswith("/audio") else "/audio/transcriptions"
    return parse.urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def validate_asr_api_config(settings):
    base_url = normalize_audio_transcriptions_url(settings.get("base_url"))
    model = str(settings.get("model") or "").strip()
    api_key = str(settings.get("api_key") or os.environ.get("VOICE_EXTRACT_ASR_API_KEY", "")).strip()
    if not model or not api_key or not api_key.isascii() or not api_key.isprintable():
        raise ValueError("请填写有效的 ASR 模型和 API Key")
    if len(api_key) >= 8 and (api_key in parse.unquote(base_url) or api_key in model):
        raise ValueError("ASR 地址和模型名不能包含 API Key")
    return dict(base_url=base_url, model=model, api_key=api_key)


class _ASRApiError(RuntimeError):
    def __init__(self, message, *, fatal=False):
        super().__init__(message)
        self.fatal = fatal


def _parse_api_response(result: dict) -> tuple[str, str, list[dict]]:
    try:
        return parse_verbose_json(result)
    except (ValueError, TypeError):
        raise _ASRApiError("ASR 响应缺少文本或结构无效") from None


class _ASRApi:
    def __init__(self, settings, timeout=50.0):
        config = validate_asr_api_config(settings)
        self.url, self.model, self.key = config["base_url"], config["model"], config["api_key"]
        self.timeout = timeout
        self.opener = request.build_opener(_NoRedirect())
        self.format = "verbose_json"

    def send(self, audio, language):
        fields = {"model": self.model, "response_format": self.format}
        if language != "auto":
            fields["language"] = language
            if prompt := whisper_punctuation_prompt(language):
                fields["prompt"] = prompt
        body, mime = _multipart(audio, fields)
        try:
            message = request.Request(self.url, data=body, headers={
                "Content-Type": mime, "Authorization": "Bearer " + self.key})
            with self.opener.open(message, timeout=self.timeout) as response:
                raw = response.read(4 * 1024 * 1024).decode("utf-8-sig")
            result = json.loads(raw)
            if self.key in raw or json.dumps(self.key, ensure_ascii=False)[1:-1] in json.dumps(result, ensure_ascii=False):
                raise _ASRApiError("ASR 响应包含敏感信息，已拒收", fatal=True)
            api_error = result.get("error") if isinstance(result, dict) else None
            if isinstance(api_error, dict) and any(
                str(api_error.get(key)).casefold() in {
                    "401", "403", "404", "invalid_api_key", "authentication_error", "permission_denied",
                    "model_not_found", "invalid_model", "invalid_endpoint",
                } for key in ("code", "type", "status")
            ):
                raise _ASRApiError("ASR 鉴权失败或模型、端点无效，请检查接口配置", fatal=True)
            if not isinstance(result, dict):
                raise _ASRApiError("ASR 响应格式无效")
            return result
        except error.HTTPError as exc:
            exc.close()
            if self.format == "verbose_json" and exc.code in (400, 415, 422):
                self.format = "json"
                return self.send(audio, language)
            reason = {401: "鉴权失败", 403: "无访问权限", 404: "地址或模型不存在", 429: "请求限流"}
            raise _ASRApiError(f"ASR HTTP {exc.code}：{reason.get(exc.code, '请求失败')}",
                               fatal=exc.code in (401, 403, 404, 405, 410)) from None
        except (TimeoutError, socket.timeout, error.URLError, OSError, http.client.HTTPException) as exc:
            if isinstance(getattr(exc, "reason", exc), (TimeoutError, socket.timeout)):
                raise _ASRApiError("ASR 请求超时") from None
            raise _ASRApiError("ASR 网络连接失败，请检查地址和网络") from None
        except (TypeError, ValueError, RecursionError):
            raise _ASRApiError("ASR 请求参数或响应格式不正确") from None

    def transcribe(self, samples, language):
        return _parse_api_response(self.send(samples_to_wav16k_bytes(samples), language))


def test_asr_api_connection(base_url, api_key, model, *, timeout=20.0) -> dict:
    backend = _ASRApi(dict(base_url=base_url, api_key=api_key, model=model), timeout=timeout)
    started = time.monotonic()
    _parse_api_response(backend.send(_wav(bytes(8000 * 2)), "auto"))
    return {"ok": True, "model": backend.model, "latency_ms": round((time.monotonic() - started) * 1000)}


class _TransformersASR:
    def __init__(self, directory):
        import inspect
        from transformers import AutoConfig, AutoModelForCTC, AutoModelForSpeechSeq2Seq, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(str(directory), local_files_only=True)
        metadata = AutoConfig.from_pretrained(str(directory), local_files_only=True)
        self.seq2seq = metadata.is_encoder_decoder
        loader = AutoModelForSpeechSeq2Seq if self.seq2seq else AutoModelForCTC
        self.model = loader.from_pretrained(str(directory), config=metadata, local_files_only=True).float().eval()
        self.device = "cpu"
        self.language_supported = (self.seq2seq and "language" in inspect.signature(self.model.generate).parameters
                                   and getattr(self.model.generation_config, "is_multilingual", True))
        self.rate = getattr(getattr(self.processor, "feature_extractor", self.processor), "sampling_rate", 16000)

    def to_device(self, device):
        import torch

        self.model.to(device=device, dtype=torch.float16 if device == "cuda" else torch.float32)
        self.device = device

    def transcribe(self, samples, language):
        import torch
        from .stages.s06_transcription import S06TranscriptionMethods

        if self.rate != 16000:
            from torchaudio.functional import resample

            samples = resample(torch.from_numpy(samples), 16000, self.rate).numpy()
        text = ""
        step = self.rate * 30
        with torch.inference_mode():
            for offset in range(0, len(samples), step):
                chunk = samples[offset:offset + step]
                if len(chunk) < self.rate // 40:
                    continue
                inputs = self.processor(chunk, sampling_rate=self.rate, return_tensors="pt")
                inputs = {name: tensor.to(device=self.device, dtype=self.model.dtype if tensor.is_floating_point()
                                          else tensor.dtype) for name, tensor in inputs.items()}
                if self.seq2seq:
                    if self.language_supported and language != "auto":
                        inputs["language"] = language
                    ids = self.model.generate(**inputs)
                else:
                    ids = self.model(**inputs).logits.argmax(dim=-1)
                part = self.processor.batch_decode(ids.cpu(), skip_special_tokens=True)[0]
                text = S06TranscriptionMethods._join_transcript_text(text, part)
        return text, "auto", []


class ASRTranscriber:
    def __init__(self, *, device=None, asr_engine="auto", asr_model="whisper_turbo", asr_model_path="",
                 asr_api_config: dict | None = None):
        self.engine, source = resolve_asr_model(asr_engine, asr_model, asr_model_path)
        self.last_batch_errors = 0
        device = device or "cuda"
        if self.engine == "whisper":
            from .transcription import WhisperSegmenter

            self.backend = WhisperSegmenter(device, asr_model, str(source))
        elif self.engine == "whisper_vulkan":
            runtime = resolve_vulkan_runtime()
            self.backend = MODEL_POOL.get(resource_key("whisper-vulkan", runtime, source),
                                          lambda: WhisperVulkanServer(source, runtime))
        elif self.engine == "funasr":
            from .transcription import FunASRTools

            model, punc = source
            self.backend = FunASRTools(device, model_path=model, punc_path=punc)
        elif self.engine == "sensevoice_onnx":
            from .sensevoice_onnx import sensevoice_backend

            self.backend = sensevoice_backend(source, device)
        elif self.engine == "transformers":
            import torch

            device = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
            self.backend = MODEL_POOL.get(resource_key("transformers-asr", source),
                                          lambda: _TransformersASR(source), device=device)
        else:
            self.backend = _ASRApi(asr_api_config or {})

    def transcribe_spans(self, audio_path, spans, *, language="auto", waveform=None, progress=None,
                         raise_api_errors=False, **kwargs):
        from .audio import load_mono
        from .stages.s06_transcription import S06TranscriptionMethods
        from .transcription import WhisperSegmenter, transcribe_wave_batch

        self.last_batch_errors = 0
        language = normalize_stt_language(language, engine=self.engine)
        if self.engine == "whisper":
            return self.backend.transcribe_spans(audio_path, spans, language=language, waveform=waveform,
                                                  progress=progress, **kwargs)
        if waveform is None:
            waveform = load_mono(Path(audio_path), 16000)
        indexed = WhisperSegmenter._normalise_indexed_spans(spans, len(waveform) / 16000)
        waves = {}
        for index, span in indexed:
            clip = waveform[round(span.start * 16000):round(span.end * 16000)].detach().float().cpu()
            if clip.numel() and clip.isfinite().all() and clip.square().mean() > 1e-8:
                waves[index] = clip.numpy()
        if not waves:
            return []
        if self.engine == "funasr":
            results = self.backend.transcribe_waveforms(waves, progress=progress)
            languages = {}
            timestamps = self.backend.word_timestamps
        else:
            transcribe = self.backend.transcribe_pcm if self.engine == "whisper_vulkan" else self.backend.transcribe
            results, languages, timestamps = transcribe_wave_batch(
                self, transcribe, waves, language, progress, raise_api_errors,
            )
        candidates = []
        for index, span in indexed:
            text = results.get(index, "").strip()
            if not text or S06TranscriptionMethods._is_hallucinated_text(text):
                continue
            words = []
            for word in timestamps.get(index, ()):
                start = max(span.start, span.start + word["start"])
                end = min(span.end, span.start + word["end"])
                if start < end:
                    words.append(dict(word, start=start, end=end))
            reported = languages.get(index, "zh" if self.engine == "funasr" else "auto")
            detected = resolve_detected_language(text, reported, forced_language=language)
            candidate = CandidateSentence(span.start, span.end, text, detected, text=text)
            estimated = not words or any(word.get("timing_estimated") for word in words)
            candidate.diagnostics.update(transcription_span_index=index, timing_estimated=estimated,
                                         word_timestamps=words, transcription_fragments=words)
            if self.last_batch_errors:
                candidate.diagnostics["asr_batch_errors"] = self.last_batch_errors
            candidates.append(candidate)
        return candidates

    def transcribe_single_clip(self, audio_path, *, language="auto"):
        from .audio import load_mono
        from .stages.s06_transcription import S06TranscriptionMethods

        waveform = load_mono(Path(audio_path), 16000)
        parts = self.transcribe_spans(audio_path, [TimeSpan(0, len(waveform) / 16000)],
                                      waveform=waveform, language=language, raise_api_errors=True)
        text = ""
        reported = "auto"
        for part in parts:
            if not S06TranscriptionMethods._is_hallucinated_text(part.whisper_text):
                text = S06TranscriptionMethods._join_transcript_text(text, part.whisper_text)
                reported = part.language
        detected = resolve_detected_language(text, reported)
        if text:
            text = normalize_transcript_punctuation(text, detected)
        return {"text": text, "language": detected}


def transcribe_audio_spans(audio_path, spans, *, language="auto", asr_engine="auto", asr_model="whisper_turbo",
                           asr_model_path="", device=None, asr_api_config: dict | None = None, **kwargs):
    engine = ASRTranscriber(device=device, asr_engine=asr_engine, asr_model=asr_model,
                            asr_model_path=asr_model_path, asr_api_config=asr_api_config)
    return engine.transcribe_spans(audio_path, spans, language=language, **kwargs)


def transcribe_single_clip(audio_path, *, language="auto", asr_engine="auto", asr_model="whisper_turbo",
                           asr_model_path="", device=None, asr_api_config: dict | None = None):
    engine = ASRTranscriber(device=device, asr_engine=asr_engine, asr_model=asr_model,
                            asr_model_path=asr_model_path, asr_api_config=asr_api_config)
    return engine.transcribe_single_clip(audio_path, language=language)
