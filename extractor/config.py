from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .pipeline_common import PipelineOptions


TOOL_ROOT = Path(__file__).resolve().parents[1]


def _configured_path(name: str) -> Path | None:
    value = os.environ.get(name)
    if not value:
        return None
    return Path(value).expanduser().resolve()


def _asset_root() -> Path:
    """Locate local assets inside the current installation directory only."""
    if (TOOL_ROOT / "resource").is_dir():
        return (TOOL_ROOT / "resource").resolve()
    return TOOL_ROOT.resolve()


_INSTALL_ROOT = _configured_path("VOICE_EXTRACT_INSTALL_ROOT")
ASSET_ROOT = (
    _configured_path("VOICE_EXTRACT_ASSET_ROOT")
    or ((_INSTALL_ROOT / "resource") if _INSTALL_ROOT and (_INSTALL_ROOT / "resource").is_dir() else _asset_root())
)
CACHE_ROOT = _configured_path("VOICE_EXTRACT_CACHE_ROOT") or ASSET_ROOT / "cache"
MODEL_ROOT = _configured_path("VOICE_EXTRACT_MODEL_ROOT") or ASSET_ROOT / "model"
WORKSPACE_ROOT = _INSTALL_ROOT or ASSET_ROOT.parent
GPT_ROOT = _configured_path("VOICE_EXTRACT_GPT_ROOT") or ASSET_ROOT
GPT_RUNTIME = ASSET_ROOT / "python"
FFMPEG = _configured_path("VOICE_EXTRACT_FFMPEG") or ASSET_ROOT / "tools" / "ffmpeg.exe"
FFPROBE = _configured_path("VOICE_EXTRACT_FFPROBE") or ASSET_ROOT / "tools" / "ffprobe.exe"

UVR_ROOT = _configured_path("VOICE_EXTRACT_UVR_ROOT") or ASSET_ROOT / "dependencies" / "uvr5"
UVR_MODEL = (
    _configured_path("VOICE_EXTRACT_UVR_MODEL")
    or ASSET_ROOT / "models" / "uvr5" / "HP2_all_vocals.pth"
)
BS_ROFORMER_RESURRECTION_DIR = (
    _configured_path("VOICE_EXTRACT_BS_ROFORMER_RESURRECTION_MODEL")
    or ASSET_ROOT / "models" / "uvr5" / "bs_roformer_resurrection"
)
MEL_ROFORMER_KIM_DIR = (
    _configured_path("VOICE_EXTRACT_MEL_ROFORMER_KIM_MODEL")
    or ASSET_ROOT / "models" / "uvr5" / "mel_band_roformer_kim"
)

ASR_MODELS = (
    _configured_path("VOICE_EXTRACT_ASR_MODELS")
    or MODEL_ROOT / "stt"
)
PARAFORMER_MODEL = ASR_MODELS / "speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
SENSEVOICE_MODEL = _configured_path("VOICE_EXTRACT_SENSEVOICE_MODEL") or ASR_MODELS / "sensevoice-small-onnx"
VAD_MODEL = ASR_MODELS / "speech_fsmn_vad_zh-cn-16k-common-pytorch"
PUNC_MODEL = ASR_MODELS / "punc_ct-transformer_zh-cn-common-vocab272727-pytorch"
PARAFORMER_MODEL = _configured_path("VOICE_EXTRACT_PARAFORMER_MODEL") or PARAFORMER_MODEL
VAD_MODEL = _configured_path("VOICE_EXTRACT_VAD_MODEL") or VAD_MODEL
PUNC_MODEL = _configured_path("VOICE_EXTRACT_PUNC_MODEL") or PUNC_MODEL

SV_CODE = (
    _configured_path("VOICE_EXTRACT_SV_CODE")
    or ASSET_ROOT / "dependencies" / "eres2net"
)
SV_MODEL = (
    _configured_path("VOICE_EXTRACT_SV_MODEL")
    or MODEL_ROOT
    / "speaker"
    / "eres2net"
    / "pretrained_eres2netv2w24s4ep4.ckpt"
)
CAMPLUS_MODEL = (
    _configured_path("VOICE_EXTRACT_CAMPLUS_MODEL")
    or MODEL_ROOT / "speaker" / "campplus_voxceleb" / "campplus_voxceleb.bin"
)
WAVLM_SV_MODEL = (
    _configured_path("VOICE_EXTRACT_WAVLM_MODEL")
    or MODEL_ROOT / "speaker" / "wavlm-base-plus-sv"
)
CLASSIFIER_V2_MODEL = (
    _configured_path("VOICE_EXTRACT_CLASSIFIER_V2_MODEL")
    or ASSET_ROOT / "models" / "anime_t3" / "classifier_v2.pt"
)
WESPEAKER_MODEL = (
    _configured_path("VOICE_EXTRACT_WESPEAKER_MODEL")
    or MODEL_ROOT / "speaker" / "wespeaker-resnet34-lm" / "onnx" / "model.onnx"
)

WHISPER_CACHE_ROOT = (
    _configured_path("VOICE_EXTRACT_WHISPER_CACHE")
    or MODEL_ROOT / "stt" / "whisper" / "hf_cache"
)
WHISPER_CACHE = WHISPER_CACHE_ROOT / "models--openai--whisper-large-v3-turbo"
WHISPER_VULKAN_BIN = (
    _configured_path("VOICE_EXTRACT_WHISPER_VULKAN_BIN")
    or ASSET_ROOT / "tools" / "whisper-vulkan" / "whisper-server.exe"
)
WHISPER_TURBO_GGML = (
    _configured_path("VOICE_EXTRACT_WHISPER_TURBO_GGML")
    or MODEL_ROOT / "stt" / "whisper-ggml" / "ggml-large-v3-turbo-q5_0.bin"
)
OVERLAP_MODEL = (
    _configured_path("VOICE_EXTRACT_OVERLAP_MODEL")
    or ASSET_ROOT / "models" / "overlap" / "model.onnx"
)
PANNS_MODEL = (
    _configured_path("VOICE_EXTRACT_SINGING_MODEL")
    or _configured_path("VOICE_EXTRACT_PANNS_MODEL")
    or ASSET_ROOT / "models" / "panns" / "ced_mini.safetensors"
)
SINGING_MODEL = PANNS_MODEL
_panns_labels_path = Path("models/panns/class_labels_indices.csv")
PANNS_LABELS = _configured_path("VOICE_EXTRACT_PANNS_LABELS")
if PANNS_LABELS is None:
    PANNS_LABELS = ASSET_ROOT / _panns_labels_path
    if not PANNS_LABELS.is_file() and (TOOL_ROOT / _panns_labels_path).is_file():
        PANNS_LABELS = TOOL_ROOT / _panns_labels_path

DATA_ROOT = _configured_path("VOICE_EXTRACT_DATA_ROOT") or TOOL_ROOT
WORK_ROOT = _configured_path("VOICE_EXTRACT_WORK_ROOT") or DATA_ROOT / "work"
OUTPUT_ROOT = _configured_path("VOICE_EXTRACT_OUTPUT_ROOT") or DATA_ROOT / "output"


def whisper_snapshot(model_spec: str = "whisper_turbo", model_path: str = "") -> Path:
    from .asr_backend import resolve_whisper_snapshot
    return resolve_whisper_snapshot(model_spec, model_path)


def ensure_local_assets(options: PipelineOptions | None = None) -> None:
    required = {"FFmpeg": FFMPEG}
    if options is not None:
        if (options.use_diarization or not options.use_stt
                or not (options.asr_engine in ("openai_api", "whisper_vulkan")
                        or options.asr_model == "custom" or options.asr_model_path)):
            required["FSMN-VAD"] = VAD_MODEL / "model.pt"
        if options.use_diarization:
            required.update({"ERes2NetV2": SV_MODEL, "CAM++ speaker verifier": CAMPLUS_MODEL})
        if options.use_diarization or not options.use_stt:
            from .vocal_separator import ensure_vocal_separator_assets

            ensure_vocal_separator_assets(
                getattr(options, "vocal_separator_model", "uvr_hp2"), getattr(options, "vocal_separator_path", ""),
                getattr(options, "vocal_separator_config_path", ""), getattr(options, "vocal_separator_overlap", 2),
            )
            if options.use_overlap_detector:
                required["overlap detector"] = OVERLAP_MODEL
            if options.use_singing_detector:
                required.update({"singing detector": PANNS_MODEL, "AudioSet labels": PANNS_LABELS})
    missing = [f"{name}: {path}" for name, path in required.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("缺少本地资源：\n" + "\n".join(missing))
    if options is not None and options.use_stt:
        from .asr_backend import resolve_asr_model

        resolve_asr_model(options.asr_engine, options.asr_model, options.asr_model_path)
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
