from __future__ import annotations

import hashlib
import glob
import http.client
import json
import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable
from urllib.parse import urlsplit

from extractor.vocal_separator import VOCAL_SEPARATOR_PRESETS
from launcher import app_updater
from launcher.app_updater import APP_VERSION
from launcher.portable_resources import (configure_embedded_paths, copy_if_missing, download,
    ensure_program_files, ensure_source_dependencies, extract_checked, install_embedded_python,
    install_with_mirrors, isolate_staging_environment, portable_bundle_ready, portable_environment, program_ready,
    runtime_search_path)
from launcher.runtime_profile import (PROFILE_CU118, PROFILE_CU128, PROFILES, PYPI_INDEX_URLS, RuntimeProfileSpec,
    detect_installed_profile_fast, detect_nvidia_gpus, get_profile_spec, inspect_installed_runtime,
    recommend_runtime_profile, resolve_runtime_profile, runtime_driver_warning, write_runtime_profile_marker)


APP_NAME = "Voice Extractor"
CACHE_SCHEMA_VERSION = 2
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
HF_MIRROR_ENDPOINT = "https://hf-mirror.com"
WHISPER_VULKAN_ZIP_SHA256 = "22735bb743a2ceb9175d16842996ad12a071aa03a53d7b9cf8da73c636c34e64"
PYTHON_FREE_COMPONENTS = frozenset({"whisper_vulkan_runtime", "whisper_turbo_ggml"})
PYTHON_DOWNLOAD_MB = 28
PYTHON_PORTABLE_TORCH_MB = PROFILES[PROFILE_CU118].estimated_download_mb
PYTHON_INSTALLED_MB = 120
PYTORCH_OFFICIAL_URL = "https://pytorch.org/get-started/locally/"
CUDA_OFFICIAL_URL = "https://developer.nvidia.com/cuda-downloads"

Reporter = Callable[[float, str], None]


MODULE_PACKAGES = PROFILES[PROFILE_CU118].module_packages


COMPONENT_ENVIRONMENT_PATHS = {
    "uvr_model": ("VOICE_EXTRACT_UVR_MODEL",),
    "bs_roformer_resurrection": ("VOICE_EXTRACT_BS_ROFORMER_RESURRECTION_MODEL",),
    "mel_band_roformer_kim": ("VOICE_EXTRACT_MEL_ROFORMER_KIM_MODEL",),
    "sv_model": ("VOICE_EXTRACT_SV_MODEL",),
    "camplus_model": ("VOICE_EXTRACT_CAMPLUS_MODEL",),
    "wavlm_model": ("VOICE_EXTRACT_WAVLM_MODEL",),
    "classifier_v2": ("VOICE_EXTRACT_CLASSIFIER_V2_MODEL",),
    "wespeaker_model": ("VOICE_EXTRACT_WESPEAKER_MODEL",),
    "overlap_model": ("VOICE_EXTRACT_OVERLAP_MODEL",),
    "panns_model": (
        "VOICE_EXTRACT_PANNS_MODEL",
        "VOICE_EXTRACT_PANNS_LABELS",
        "VOICE_EXTRACT_SINGING_MODEL",
    ),
    "paraformer_model": ("VOICE_EXTRACT_PARAFORMER_MODEL",),
    "vad_model": ("VOICE_EXTRACT_VAD_MODEL",),
    "punc_model": ("VOICE_EXTRACT_PUNC_MODEL",),
    "whisper_cache": ("VOICE_EXTRACT_WHISPER_CACHE",),
    "whisper_vulkan_runtime": ("VOICE_EXTRACT_WHISPER_VULKAN_BIN",),
    "whisper_turbo_ggml": ("VOICE_EXTRACT_WHISPER_TURBO_GGML",),
    "whisper_large_v3": ("VOICE_EXTRACT_WHISPER_LARGE_V3_CACHE",),
    "whisper_small": ("VOICE_EXTRACT_WHISPER_SMALL_CACHE",),
    "anime_whisper": ("VOICE_EXTRACT_ANIME_WHISPER_CACHE",),
    "kotoba_whisper_v2": ("VOICE_EXTRACT_KOTOBA_WHISPER_V2_CACHE",),
    "sensevoice_small": ("VOICE_EXTRACT_SENSEVOICE_MODEL",),
}


@dataclass(frozen=True)
class DirectFile:
    filename: str
    url: str
    expected_hash: str | None = None
    fallback_urls: tuple[str, ...] = ()
    expected_size: int | None = None


def _candidate_urls(source: DirectFile) -> list[str]:
    urls = []
    hf_prefix = "https://huggingface.co/"
    if source.url.startswith(hf_prefix):
        endpoint = os.environ.get("HF_ENDPOINT") or HF_MIRROR_ENDPOINT
        urls.append(endpoint.rstrip("/") + "/" + source.url[len(hf_prefix):])
    return list(dict.fromkeys([*urls, source.url, *source.fallback_urls]))


REPO_RAW = "https://github.com/guhechudaisuki/-Voice-Extractor/raw/main"


@dataclass(frozen=True)
class ComponentSpec:
    key: str
    label: str
    relative_path: str
    kind: str
    estimate_mb: int
    files: tuple[DirectFile, ...] = ()
    model_id: str = ""
    check_file: str = ""
    resource_only: bool = False
    optional: bool = False
    required_files: tuple[str, ...] = ()


def _roformer_component(model_id, label, estimate_mb, repository, revision):
    preset = VOCAL_SEPARATOR_PRESETS[model_id]
    base = f"https://huggingface.co/{repository}/resolve/{revision}/"
    files = [DirectFile(preset["weight_file"], base + preset["weight_file"] + "?download=true",
                        preset["sha256"], expected_size=preset["weight_size"])]
    if preset["config_file"]:
        files.append(DirectFile(preset["config_file"], base + preset["config_file"] + "?download=true",
                                preset["config_sha256"], expected_size=preset["config_size"]))
    return ComponentSpec(preset["component_key"], label, f"models/uvr5/{model_id}", "direct", estimate_mb,
                         tuple(files), check_file=preset["weight_file"], optional=True)


COMPONENTS = (
    ComponentSpec(
        "uvr_model",
        "UVR5 人声分离模型",
        "models/uvr5",
        "direct",
        65,
        (
            DirectFile(
                "HP2_all_vocals.pth",
                "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/uvr5_weights/HP2_all_vocals.pth?download=true",
                "39796caa5db18d7f9382d8ac997ac967bfd85f7761014bb807d2543cc844ef05",
            ),
        ),
        check_file="HP2_all_vocals.pth",
    ),
    _roformer_component("bs_roformer_resurrection", "BS-Roformer-Resurrection", 196,
                        "pcunwa/BS-Roformer-Resurrection", "8fc1a62f765e3e738db8394d7e87e379acc4c675"),
    _roformer_component("mel_band_roformer_kim", "MelBandRoformer Kim Vocal 2", 871,
                        "KimberleyJSN/melbandroformer", "ac9b0614ab3cd7f77219e18ba494dfd93956c348"),
    ComponentSpec(
        "sv_model",
        "ERes2NetV2 声纹模型",
        "model/speaker/eres2net",
        "direct",
        103,
        (
            DirectFile(
                "pretrained_eres2netv2w24s4ep4.ckpt",
                "https://huggingface.co/lj1995/GPT-SoVITS/resolve/main/sv/pretrained_eres2netv2w24s4ep4.ckpt?download=true",
                "4f5a0bf73c61eb41b174e1bb54e7ee3c83233892be8e0af1f187024e8e581a35",
            ),
        ),
        check_file="pretrained_eres2netv2w24s4ep4.ckpt",
    ),
    ComponentSpec(
        "camplus_model",
        "CAM++ 声纹模型",
        "model/speaker/campplus_voxceleb",
        "direct",
        28,
        (
            DirectFile(
                "campplus_voxceleb.bin",
                "https://modelscope.cn/models/iic/speech_campplus_sv_en_voxceleb_16k/resolve/master/campplus_voxceleb.bin",
                "5b1a88b6f8d85826fabef804779c3372b42f3af21457fa48bd5c097c0686b2de",
                expected_size=29357703,
            ),
        ),
        check_file="campplus_voxceleb.bin",
    ),
    ComponentSpec(
        "wavlm_model",
        "WavLM 声纹模型",
        "model/speaker/wavlm-base-plus-sv",
        "direct",
        386,
        (
            DirectFile(
                "config.json",
                "https://huggingface.co/microsoft/wavlm-base-plus-sv/resolve/feb593a6c23c1cc3d9510425c29b0a14d2b07b1e/config.json?download=true",
                "c6ac8c0ce55b18d4612677931036fe5ce78093e87361c552a173f00a0bb07514",
            ),
            DirectFile(
                "preprocessor_config.json",
                "https://huggingface.co/microsoft/wavlm-base-plus-sv/resolve/feb593a6c23c1cc3d9510425c29b0a14d2b07b1e/preprocessor_config.json?download=true",
                "99272fe8ccfab114b68b478681ea47ee3a1ce62bb788cb92dd6e4f69fb1f1da2",
            ),
            DirectFile(
                "pytorch_model.bin",
                "https://huggingface.co/microsoft/wavlm-base-plus-sv/resolve/feb593a6c23c1cc3d9510425c29b0a14d2b07b1e/pytorch_model.bin?download=true",
                "e906bce2fa42fb497a1d1a9ecf81548adb7e03b12a5644e32d2f42f0d6500fad",
            ),
        ),
        check_file="pytorch_model.bin",
    ),
    ComponentSpec(
        "wespeaker_model",
        "WeSpeaker 声纹复核模型",
        "model/speaker/wespeaker-resnet34-lm/onnx",
        "direct",
        26,
        (
            DirectFile(
                "model.onnx",
                "https://huggingface.co/onnx-community/wespeaker-voxceleb-resnet34-LM/resolve/6a61a1833ff2583aabeba044f5c8221f00b67ceb/onnx/model.onnx?download=true",
                "3955447b0499dc9e0a4541a895df08b03c69098eba4e56c02b5603e9f7f4fcbb",
            ),
        ),
        check_file="model.onnx",
    ),
    ComponentSpec(
        "overlap_model",
        "多人重叠检测模型",
        "models/overlap",
        "direct",
        6,
        (
            DirectFile(
                "model.onnx",
                "https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/resolve/main/model.onnx?download=true",
                "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
            ),
        ),
        check_file="model.onnx",
    ),
    ComponentSpec(
        "panns_model",
        "歌声检测模型 (CED-Mini)",
        "models/panns",
        "direct",
        37,
        (
            DirectFile(
                "ced_mini.safetensors",
                "https://huggingface.co/mispeech/ced-mini/resolve/main/model.safetensors?download=true",
                "e4070d02ca53ec7a1df83bbf779a0e70bc2bbc0a9bacde6330e1dc37c990b215",
                expected_size=38802804,
            ),
            DirectFile(
                "class_labels_indices.csv",
                f"{REPO_RAW}/models/panns/class_labels_indices.csv",
                "cdd1049833c4b86127c2773ac0d14a2754b6a6d0d1798002ed5c66e699708429",
                fallback_urls=("https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv",),
            ),
        ),
        check_file="ced_mini.safetensors",
    ),
    ComponentSpec(
        "paraformer_model",
        "Paraformer 中文识别模型",
        "model/stt/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
        "modelscope",
        950,
        model_id="iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
        check_file="model.pt", optional=True,
        required_files=("model.pt", "configuration.json", "config.yaml", "am.mvn", "tokens.json"),
    ),
    ComponentSpec(
        "vad_model",
        "FSMN 语音活动检测模型",
        "model/stt/speech_fsmn_vad_zh-cn-16k-common-pytorch",
        "modelscope",
        6,
        model_id="iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
        check_file="model.pt",
        required_files=("model.pt", "configuration.json", "config.yaml", "am.mvn"),
    ),
    ComponentSpec(
        "punc_model",
        "CT-Punc 标点模型",
        "model/stt/punc_ct-transformer_zh-cn-common-vocab272727-pytorch",
        "modelscope",
        280,
        model_id="iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch",
        check_file="model.pt", optional=True,
        required_files=("model.pt", "configuration.json", "config.yaml", "tokens.json"),
    ),
    ComponentSpec(
        "classifier_v2",
        "局部身份分类器",
        "models/anime_t3",
        "direct",
        9,
        (
            DirectFile(
                "classifier_v2.pt",
                "https://github.com/guhechudaisuki/-Voice-Extractor/raw/main/models/anime_t3/classifier_v2.pt",
                "a43ed3b3d0285d61b72d52b102ab5b0aae388e5e3e2dc88a26c0f56a108747a4",
            ),
        ),
        check_file="classifier_v2.pt",
    ),
    ComponentSpec(
        "anime_char_model",
        "动画角色声纹模型",
        "models/anime-speaker-char",
        "direct",
        80,
        (DirectFile(
            "anime_speaker_char_ecapa.onnx",
            "https://github.com/guhechudaisuki/-Voice-Extractor/releases/download/v1.0/anime_speaker_char_ecapa.onnx",
            "d4e0ce7d55501fbb1a71d18ae7d3146d6fbd2d5aee8369d3171a82418f44d3a8",
        ),),
        check_file="anime_speaker_char_ecapa.onnx",
        resource_only=True,
    ),
    ComponentSpec(
        "anime_va_model",
        "动画声优声纹模型",
        "models/anime-speaker-va",
        "direct",
        80,
        (DirectFile(
            "anime_speaker_va_ecapa.onnx",
            "https://github.com/guhechudaisuki/-Voice-Extractor/releases/download/v1.0/anime_speaker_va_ecapa.onnx",
            "9d2d285e55cb5eb4ba09fe703119cfec4ae715ba3ba4df89a97cfec606e3d986",
        ),),
        check_file="anime_speaker_va_ecapa.onnx",
        resource_only=True,
    ),
    ComponentSpec(
        "whisper_cache",
        "Whisper large-v3-turbo",
        "model/stt/whisper/hf_cache",
        "whisper",
        1550,
        model_id="openai/whisper-large-v3-turbo", optional=True,
    ),
    ComponentSpec(
        "whisper_vulkan_runtime", "Whisper Vulkan 推理引擎（A卡/核显）", "tools/whisper-vulkan", "zip", 20,
        (DirectFile(
            "whisper-vulkan-win-x64.zip",
            "https://github.com/guhechudaisuki/-Voice-Extractor/releases/download/whisper-vulkan-v1/whisper-vulkan-win-x64.zip",
            WHISPER_VULKAN_ZIP_SHA256,
        ),), check_file="whisper-server.exe", optional=True,
    ),
    ComponentSpec(
        "whisper_turbo_ggml", "Whisper large-v3-turbo GGML（量化）", "model/stt/whisper-ggml", "direct", 574,
        (DirectFile(
            "ggml-large-v3-turbo-q5_0.bin",
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin?download=true",
            "394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2", expected_size=574041195,
        ),), check_file="ggml-large-v3-turbo-q5_0.bin", optional=True,
    ),
    ComponentSpec(
        "whisper_large_v3", "Whisper large-v3（高精度全量）", "model/stt/whisper/hf_cache",
        "whisper", 2950, model_id="openai/whisper-large-v3", optional=True,
    ),
    ComponentSpec(
        "whisper_small", "Whisper small（轻量）", "model/stt/whisper/hf_cache",
        "whisper", 480, model_id="openai/whisper-small", optional=True,
    ),
    ComponentSpec(
        "anime_whisper", "Anime-Whisper（日语动漫专精）", "model/stt/whisper/hf_cache",
        "whisper", 1550, model_id="litagin/anime-whisper", optional=True,
    ),
    ComponentSpec(
        "kotoba_whisper_v2", "Kotoba-Whisper v2.0（日语极速）", "model/stt/whisper/hf_cache",
        "whisper", 1500, model_id="kotoba-tech/kotoba-whisper-v2.0-faster", optional=True,
    ),
    ComponentSpec(
        "sensevoice_small", "SenseVoiceSmall ONNX（中粤英日韩）", "model/stt/sensevoice-small-onnx",
        "direct", 230, tuple(
            DirectFile(name, "https://huggingface.co/csukuangfj/"
                       "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/"
                       f"{name}?download=true", digest)
            for name, digest in (
                ("model.int8.onnx", "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51"),
                ("tokens.txt", "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc"),
            )
        ),
        check_file="model.int8.onnx", optional=True,
    ),
)


@dataclass(frozen=True)
class FeatureGroup:
    key: str
    label: str
    description: str
    depends_on: tuple[str, ...]
    component_keys: tuple[str, ...]


FEATURE_GROUPS = (
    FeatureGroup("diarize", "声纹切人", "按说话人自动切分多人物对白（含人声分离与切句底座）", (),
                 ("uvr_model", "vad_model", "panns_model", "overlap_model", "sv_model",
                  "camplus_model", "anime_char_model", "anime_va_model")),
    FeatureGroup("target_extract", "提取人物", "按参考音频定向提取目标角色（需开启声纹切人）", ("diarize",),
                 ("wavlm_model", "wespeaker_model", "classifier_v2")),
    FeatureGroup("stt", "STT 台词识别", "自动识别多语种台词文本（独立可选，体积较大）", (),
                 ("whisper_cache", "vad_model")),
)


ASR_MODELS = (
    dict(id="whisper_turbo", engine="whisper", label="Whisper large-v3-turbo",
         description="全 100 语种通用，速度快、显存低（推荐）", languages="全 100 语种",
         component_keys=("whisper_cache", "vad_model"), own_component_keys=("whisper_cache",),
         estimate_mb=1550, default=True, requires_python=True),
    dict(id="whisper_turbo_vulkan", engine="whisper_vulkan", label="Whisper large-v3-turbo（A卡/核显 Vulkan）",
         description="AMD 独显/核显与 Intel 核显 Vulkan 加速；审听台词识别免装 2.6 GB Python 运行库（完整音视频提取仍需按需安装）",
         languages="全 100 语种",
         component_keys=("whisper_vulkan_runtime", "whisper_turbo_ggml"),
         own_component_keys=("whisper_vulkan_runtime", "whisper_turbo_ggml"),
         estimate_mb=595, default=False, requires_python=False),
    dict(id="whisper_large_v3", engine="whisper", label="Whisper large-v3（高精度）",
         description="全 100 语种高精度全量版，粤语及小语种更稳", languages="全 100 语种",
         component_keys=("whisper_large_v3", "vad_model"), own_component_keys=("whisper_large_v3",),
         estimate_mb=2950, default=False, requires_python=True),
    dict(id="whisper_small", engine="whisper", label="Whisper small（轻量）",
         description="轻量多语种识别，适合低显存设备", languages="多语种",
         component_keys=("whisper_small", "vad_model"), own_component_keys=("whisper_small",),
         estimate_mb=480, default=False, requires_python=True),
    dict(id="anime_whisper", engine="whisper", label="Anime-Whisper（日语动漫专精）",
         description="针对日语动画对白优化", languages="日语",
         component_keys=("anime_whisper", "vad_model"), own_component_keys=("anime_whisper",),
         estimate_mb=1550, default=False, requires_python=True),
    dict(id="kotoba_whisper_v2", engine="whisper", label="Kotoba-Whisper v2.0（日语极速）",
         description="日语快速识别，预转换 CT2 权重", languages="日语",
         component_keys=("kotoba_whisper_v2", "vad_model"), own_component_keys=("kotoba_whisper_v2",),
         estimate_mb=1500, default=False, requires_python=True),
    dict(id="sensevoice_small", engine="sensevoice_onnx", label="SenseVoiceSmall ONNX（中粤英日韩）",
         description="轻量 ONNX 识别，支持自动语种检测", languages="普通话、粤语、英语、日语、韩语",
         component_keys=("sensevoice_small", "vad_model"), own_component_keys=("sensevoice_small",),
         estimate_mb=230, default=False, requires_python=True),
    dict(id="funasr_paraformer", engine="funasr", label="FunASR Paraformer（普通话）",
         description="纯中文普通话专精，识别极快，含标点模型", languages="中文普通话",
         component_keys=("paraformer_model", "punc_model", "vad_model"),
         own_component_keys=("paraformer_model", "punc_model"), estimate_mb=1230, default=False, requires_python=True),
)
ASR_BY_ID = {model["id"]: model for model in ASR_MODELS}
_DEFAULT_ASR = next(model for model in ASR_MODELS if model["default"])


def _vocal_model(model_id, label, description):
    preset = VOCAL_SEPARATOR_PRESETS[model_id]
    spec = next(item for item in COMPONENTS if item.key == preset["component_key"])
    return dict(id=model_id, engine=preset["engine"], label=label, description=description,
                component_key=spec.key, component_keys=(spec.key,), own_component_keys=(spec.key,),
                estimate_mb=spec.estimate_mb, default=model_id == "uvr_hp2", removable=spec.optional,
                supports_overlap=preset["supports_overlap"], requires_python=True)


VOCAL_SEPARATOR_MODELS = (
    _vocal_model("uvr_hp2", "UVR5 HP2（默认 / 极速）", "默认模型，速度快、显存占用低"),
    _vocal_model("bs_roformer_resurrection", "BS-Roformer-Resurrection（强 BGM 推荐）", "适合从较强的背景音乐中分离人声"),
    _vocal_model("mel_band_roformer_kim", "MelBandRoformer Kim Vocal 2（高保真）", "适合保留人声高频和气声细节"),
)
VOCAL_SEPARATOR_BY_ID = {model["id"]: model for model in VOCAL_SEPARATOR_MODELS}


def expand_selected_components(selected_groups: Iterable[str] | None = None,
                               component_keys: Iterable[str] | None = None,
                               asr_models: Iterable[str] | None = None,
                               vocal_separator_models: Iterable[str] | None = None) -> tuple[str, ...] | None:
    models = tuple(asr_models or ())
    vocal_models = tuple(vocal_separator_models or ())
    if selected_groups is None and component_keys is None and not models and not vocal_models:
        return None
    selected = set(selected_groups or ())
    if "target_extract" in selected:
        selected.add("diarize")
    keys = set(component_keys or ())
    if models:
        keys.difference_update(key for model in ASR_MODELS for key in model["own_component_keys"])
    if "stt" in selected and not models:
        models = (_DEFAULT_ASR["id"],)
    for model_id in models:
        if not isinstance(model_id, str) or model_id not in ASR_BY_ID:
            raise ValueError(f"未知 ASR 模型：{model_id}")
        keys.update(ASR_BY_ID[model_id]["component_keys"])
    for model_id in vocal_models:
        if not isinstance(model_id, str) or model_id not in VOCAL_SEPARATOR_BY_ID:
            raise ValueError(f"未知人声分离模型：{model_id}")
        keys.update(VOCAL_SEPARATOR_BY_ID[model_id]["component_keys"])
    for group in FEATURE_GROUPS:
        if group.key != "stt" and group.key in selected:
            keys.update(group.component_keys)
    return tuple(spec.key for spec in COMPONENTS if spec.key in keys)


def python_free_selection(target_keys: tuple[str, ...] | None) -> bool:
    return bool(target_keys) and PYTHON_FREE_COMPONENTS.issuperset(target_keys)


def components_ready(assets) -> bool:
    return (all(spec.optional or spec.key in assets for spec in COMPONENTS)
            and any(set(model["component_keys"]).issubset(assets) for model in ASR_MODELS))


def _model_status(assets):
    sizes = {spec.key: spec.estimate_mb for spec in COMPONENTS}

    def status(model):
        missing = [key for key in model["component_keys"] if key not in assets]
        return dict(model, ready=not missing, missing_keys=missing, missing_mb=sum(sizes[key] for key in missing))

    models = [status(model) for model in ASR_MODELS]
    vocal_models = [status(model) for model in VOCAL_SEPARATOR_MODELS]
    stt = next((model for model in models if model["ready"]), _DEFAULT_ASR)
    groups = []
    for group in FEATURE_GROUPS:
        keys = stt["component_keys"] if group.key == "stt" else group.component_keys
        missing = [key for key in keys if key not in assets]
        groups.append({
            "key": group.key, "label": group.label, "description": group.description,
            "depends_on": list(group.depends_on), "component_keys": list(keys),
            "ready": not missing, "missing_keys": missing,
            "own_missing_mb": sum(sizes[key] for key in missing),
        })
    required_missing = [spec for spec in COMPONENTS if spec.key not in assets
                        and (not spec.optional or spec.key in stt["component_keys"])]
    return models, vocal_models, groups, required_missing


@dataclass
class InstallLayout:
    root: Path

    @property
    def resource(self) -> Path:
        return self.root / "resource"

    @property
    def python(self) -> Path:
        return self.resource / "python" / "python.exe"

    @property
    def model(self) -> Path:
        return self.resource / "model"

    @property
    def models(self) -> Path:
        return self.resource / "models"

    @property
    def output(self) -> Path:
        return self.root / "output"

    @property
    def seeds(self) -> Path:
        return self.root / "seeds"

    @property
    def work(self) -> Path:
        return self.root / "work"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def tools(self) -> Path:
        return self.resource / "tools"

    @property
    def packages(self) -> Path:
        return self.resource / "python_packages"

    @property
    def requests(self) -> Path:
        return self.work / "desktop_requests"

    @property
    def settings_path(self) -> Path:
        return self.resource / "voice_extractor_installation.json"

    def prepare(self) -> None:
        for path in (
            self.root,
            self.resource,
            self.model,
            self.models,
            self.output,
            self.seeds,
            self.work,
            self.logs,
            self.tools,
            self.packages,
            self.requests,
        ):
            path.mkdir(parents=True, exist_ok=True)


@dataclass
class BootstrapContext:
    source_root: Path
    layout: InstallLayout
    python: Path | None
    assets: dict[str, Path]
    uvr_code: Path
    sv_code: Path
    ffmpeg: Path
    ffprobe: Path
    extra_python_paths: list[Path] = field(default_factory=list)

    def backend_environment(self, output_root: Path | None = None) -> dict[str, str]:
        env = os.environ.copy()
        env.pop("VOICE_EXTRACT_ASR_API_KEY", None)
        if getattr(sys, "frozen", False):
            env.update(portable_environment(self.layout.root))
        python_paths = [
            str(self.source_root),
            str(self.source_root / "vendor"),
            str(self.layout.packages),
            *(str(path) for path in self.extra_python_paths),
        ]
        existing = env.get("PYTHONPATH")
        if existing and not getattr(sys, "frozen", False):
            python_paths.append(existing)
        env["PYTHONPATH"] = os.pathsep.join(python_paths)
        env["PYTHONUNBUFFERED"] = "1"
        env["HF_HUB_OFFLINE"] = "1"
        env["MODELSCOPE_CACHE"] = str(self.layout.model / "modelscope_cache")
        env["VOICE_EXTRACT_DATA_ROOT"] = str(self.layout.resource)
        env["VOICE_EXTRACT_ASSET_ROOT"] = str(self.layout.resource)
        env["VOICE_EXTRACT_MODEL_ROOT"] = str(self.layout.model)
        env["VOICE_EXTRACT_WORK_ROOT"] = str(self.layout.work)
        env["VOICE_EXTRACT_OUTPUT_ROOT"] = str(output_root or self.layout.output)
        env["VOICE_EXTRACT_FFMPEG"] = str(self.ffmpeg)
        env["VOICE_EXTRACT_FFPROBE"] = str(self.ffprobe)
        env["VOICE_EXTRACT_UVR_ROOT"] = str(self.uvr_code)
        env["VOICE_EXTRACT_SV_CODE"] = str(self.sv_code)
        env["VOICE_EXTRACT_SOURCE_ROOT"] = str(self.source_root)
        filenames = {
            "uvr_model": "HP2_all_vocals.pth", "sv_model": "pretrained_eres2netv2w24s4ep4.ckpt",
            "camplus_model": "campplus_voxceleb.bin", "classifier_v2": "classifier_v2.pt",
            "wespeaker_model": "model.onnx", "overlap_model": "model.onnx",
            "panns_model": "ced_mini.safetensors",
            "whisper_vulkan_runtime": "whisper-server.exe",
            "whisper_turbo_ggml": "ggml-large-v3-turbo-q5_0.bin",
        }
        for key, names in COMPONENT_ENVIRONMENT_PATHS.items():
            for name in names:
                env.pop(name, None)
            if key in self.assets:
                env[names[0]] = str(self.assets[key] / filenames.get(key, ""))
        if "panns_model" in self.assets:
            env["VOICE_EXTRACT_PANNS_LABELS"] = str(self.assets["panns_model"] / "class_labels_indices.csv")
        env["VOICE_EXTRACT_ASR_MODELS"] = str(self.layout.model / "stt")
        return env


def bundle_source_root() -> Path:
    if getattr(sys, "frozen", False):
        return current_executable().parent / "resource"
    return Path(__file__).resolve().parents[1]


def current_executable() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve()
    return Path(__file__).resolve()


def _read_json(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _is_within_root(path: Path, root: Path) -> bool:
    try:
        return path.expanduser().resolve().is_relative_to(root.expanduser().resolve())
    except (OSError, ValueError):
        return False


def save_settings(
    layout: InstallLayout,
    python: Path | None,
    assets: dict[str, Path],
    *,
    partial_install: bool = False,
    gpt_root: Path | None = None,
    ffmpeg: Path | None = None,
    ffprobe: Path | None = None,
    uvr_code: Path | None = None,
    sv_code: Path | None = None,
) -> None:
    payload = {
        "version": APP_VERSION,
        "cache_schema": CACHE_SCHEMA_VERSION,
        "complete": True,
        "install_root": str(layout.root),
        "python": str(python) if python else "",
        "runtime_profile": detect_installed_profile_fast(layout.root, python)["installed_profile"] if python else "none",
        "partial_install": bool(partial_install),
        "assets": {key: str(path) for key, path in assets.items()},
        "gpt_root": "",
        "ffmpeg": str(ffmpeg) if ffmpeg else "",
        "ffprobe": str(ffprobe) if ffprobe else "",
        "uvr_code": str(uvr_code) if uvr_code else "",
        "sv_code": str(sv_code) if sv_code else "",
    }
    _write_installation(layout.settings_path, payload)


def _write_installation(target: Path, payload: dict) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".install_", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        tmp_path.replace(target)
    finally:
        tmp_path.unlink(missing_ok=True)


def suggested_install_root() -> Path:
    if getattr(sys, "frozen", False):
        return current_executable().parent
    configured = os.environ.get("VOICE_EXTRACT_INSTALL_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    executable = current_executable()
    return executable.parent.parent.resolve()


def _python_probe_environment(extra_paths: Iterable[Path], python: Path) -> dict[str, str]:
    env = os.environ.copy()
    if python.parent.name.startswith("python.staging_"):
        isolate_staging_environment(env)
    env["PATH"] = runtime_search_path(python, env.get("PATH", ""))
    values = [str(path) for path in extra_paths if path]
    if env.get("PYTHONPATH"):
        values.append(env["PYTHONPATH"])
    if values:
        env["PYTHONPATH"] = os.pathsep.join(values)
    env.pop("HF_HUB_OFFLINE", None)
    return env


def _python_candidates(
    preferred: Path | None = None,
    install_root: Path | None = None,
) -> list[Path]:
    """Only inspect Python runtimes located inside the EXE / installation folder."""
    root = (install_root or suggested_install_root()).expanduser().resolve()
    layout = InstallLayout(root)
    settings = _read_json(layout.settings_path)
    values: list[Path] = []
    if preferred is not None:
        value = preferred.expanduser()
        candidate_pref = value / "python.exe" if value.is_dir() else value
        if _is_within_root(candidate_pref, root):
            values.append(candidate_pref)
    if settings.get("python"):
        stored_py = Path(str(settings["python"])).expanduser()
        if _is_within_root(stored_py, root):
            values.append(stored_py)
    values.extend(
        (
            layout.python,
            layout.resource / "runtime" / "python.exe",
            root / "python" / "python.exe",
            root / "runtime" / "python.exe",
            root / ".venv" / "Scripts" / "python.exe",
        )
    )
    unique: list[Path] = []
    seen: set[Path] = set()
    for candidate in values:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved not in seen and resolved.is_file() and _is_within_root(resolved, root):
            seen.add(resolved)
            unique.append(resolved)
    return unique


def discover_any_python(
    preferred: Path | None = None,
    install_root: Path | None = None,
) -> Path | None:
    """Find any runnable Python inside the EXE installation directory."""

    for candidate in _python_candidates(preferred, install_root=install_root):
        try:
            result = subprocess.run(
                [str(candidate), "-c", "import sys; print(sys.executable)"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=CREATE_NO_WINDOW,
                timeout=15,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0:
            return candidate
    return None


def probe_python_runtime(python: Path) -> dict[str, object]:
    """Check dependency imports and GPU access in a candidate Python runtime."""

    code = r'''
import json
import platform
import sys

result = {
    "runnable": True,
    "executable": sys.executable,
    "version": platform.python_version(),
    "architecture": platform.architecture()[0],
    "pip": False,
    "torch": False,
    "torchaudio": False,
    "cuda_available": False,
    "cuda_build": None,
    "devices": [],
    "arch_list": [],
    "ort_providers": [],
}
try:
    import pip
    result["pip"] = True
except Exception as exc:
    result["pip_error"] = repr(exc)
try:
    import torch
    result["torch"] = True
    result["torch_version"] = str(torch.__version__)
    result["cuda_build"] = torch.version.cuda
    try:
        result["arch_list"] = list(torch.cuda.get_arch_list())
    except Exception as exc:
        result["arch_error"] = repr(exc)
    result["cuda_available"] = bool(torch.cuda.is_available())
    if result["cuda_available"]:
        result["devices"] = [
            torch.cuda.get_device_name(index)
            for index in range(torch.cuda.device_count())
        ]
except Exception as exc:
    result["torch_error"] = repr(exc)
try:
    import torchaudio
    result["torchaudio"] = True
    result["torchaudio_version"] = str(torchaudio.__version__)
except Exception as exc:
    result["torchaudio_error"] = repr(exc)
try:
    import onnxruntime
    result["ort_providers"] = list(onnxruntime.get_available_providers())
except Exception as exc:
    result["ort_error"] = repr(exc)
print(json.dumps(result, ensure_ascii=False))
'''
    failed = {"runnable": False, "executable": str(python), "arch_list": [], "ort_providers": []}
    try:
        completed = subprocess.run(
            [str(python), "-c", code],
            env=_python_probe_environment([], python),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=CREATE_NO_WINDOW,
            timeout=90,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {**failed, "error": str(exc)}
    if completed.returncode:
        return {**failed, "error": (completed.stderr or completed.stdout)[-800:]}
    try:
        result = json.loads(completed.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {**failed, "error": "Python 探测没有返回有效结果"}
    result["candidate"] = str(python)
    return result


def inspect_python_runtimes(
    preferred: Path | None = None,
    reporter: Reporter | None = None,
    *,
    install_root: Path | None = None,
) -> list[dict[str, object]]:
    candidates = _python_candidates(preferred, install_root=install_root)
    if not candidates:
        return []
    if reporter:
        reporter(0.08, f"找到 {len(candidates)} 个目录内 Python 候选，正在验证 PyTorch 与 CUDA")
    output: list[dict[str, object]] = []
    workers = min(4, len(candidates))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="python-probe") as pool:
        pending = {pool.submit(probe_python_runtime, path): path for path in candidates}
        completed_count = 0
        for future in as_completed(pending):
            output.append(future.result())
            completed_count += 1
            if reporter:
                reporter(
                    0.08 + 0.20 * completed_count / len(candidates),
                    f"Python 运行环境验证 {completed_count}/{len(candidates)}",
                )
    order = {str(path): index for index, path in enumerate(candidates)}
    output.sort(key=lambda item: order.get(str(item.get("candidate", "")), 9999))
    return output


def probe_modules(python: Path, extra_paths: Iterable[Path], *, profile: str | None = None) -> dict[str, bool]:
    if profile is None:
        profile = detect_installed_profile_fast(python.parent.parent, python)["installed_profile"]
    modules = PROFILES.get(profile, PROFILES[PROFILE_CU118]).module_packages
    code = r'''
import importlib
import json
import sys
result = {}
for name in sys.argv[1:]:
    try:
        importlib.import_module(name)
        result[name] = True
    except Exception:
        result[name] = False
print(json.dumps(result))
'''
    try:
        result = subprocess.run(
            [str(python), "-c", code, *modules],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_python_probe_environment(extra_paths, python),
            creationflags=CREATE_NO_WINDOW,
            timeout=240,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {name: False for name in modules}
    if result.returncode != 0:
        return {name: False for name in modules}
    try:
        return json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {name: False for name in modules}


def discover_python(
    preferred: Path | None = None,
    install_root: Path | None = None,
) -> Path | None:
    fallback: Path | None = None
    for candidate in _python_candidates(preferred, install_root=install_root):
        state = probe_python_runtime(candidate)
        if state.get("torch") and state.get("torchaudio"):
            if state.get("cuda_available"):
                return candidate
            if fallback is None:
                fallback = candidate
    if fallback is not None:
        return fallback
    return None


def infer_gpt_root(_python: Path | None) -> Path | None:
    return None


def _stream_process(
    command: list[str],
    env: dict[str, str],
    reporter: Reporter,
    progress: float,
) -> None:
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        creationflags=CREATE_NO_WINDOW,
    )
    assert process.stdout is not None
    for line in process.stdout:
        value = line.strip()
        if value:
            reporter(progress, value[-500:])
    return_code = process.wait()
    if return_code:
        raise RuntimeError(f"命令执行失败，退出代码 {return_code}")


def _install_from_pypi(command: list[str], env: dict[str, str], reporter: Reporter) -> None:
    install_with_mirrors(PYPI_INDEX_URLS, lambda url: _stream_process([*command, "-i", url], env, reporter, 0.10),
                         reporter, 0.10, "Python 依赖")


def _ort_gpu_ready(python: Path, env: dict[str, str]) -> bool:
    code = r'''
from importlib.metadata import distribution, PackageNotFoundError
try:
    distribution("onnxruntime")
except PackageNotFoundError:
    try:
        import onnxruntime
        ready = "CUDAExecutionProvider" in onnxruntime.get_available_providers()
    except Exception:
        ready = False
else:
    ready = False
print(int(ready))
'''
    result = subprocess.run([str(python), "-c", code], env=env, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=60, creationflags=CREATE_NO_WINDOW)
    if result.returncode or not result.stdout.strip():
        raise RuntimeError(f"无法检查 ONNX Runtime：{result.stderr[-500:]}")
    return result.stdout.strip().splitlines()[-1] == "1"


def ensure_python_modules(
    python: Path,
    layout: InstallLayout,
    source_root: Path,
    reporter: Reporter,
    *,
    profile: str | None = None,
    packages_dir: Path | None = None,
) -> None:
    installed = detect_installed_profile_fast(layout.root, python)
    current = installed["installed_profile"]
    if profile is None and current in PROFILES:
        profile = current
    resolved = resolve_runtime_profile(profile)
    spec = get_profile_spec(resolved)
    packages = packages_dir or layout.packages
    packages.mkdir(parents=True, exist_ok=True)
    extra_paths = [packages, source_root / "vendor"]
    state = probe_modules(python, extra_paths, profile=resolved)
    critical = [name for name in ("torch", "torchaudio") if not state.get(name)]
    if critical:
        raise RuntimeError(
            "所选 Python 缺少或无法加载 " + "、".join(critical) + "，请重新安装对应的运行库。"
        )
    missing = [
        package
        for name, package in spec.module_packages.items()
        if package and not state.get(name)
    ]
    env = _python_probe_environment(extra_paths, python)
    embedded = packages_dir is not None or getattr(sys, "frozen", False) or (python.parent / spec.pth_filename).is_file()
    target = [] if embedded else ["--target", str(packages)]
    pip = [str(python), "-m", "pip"]
    if missing:
        reporter(0.08, f"正在安装{spec.short_label}缺失的 Python 依赖")
        constraints = (python.parent if embedded else packages) / "runtime-constraints.txt"
        constraints.write_text("\n".join(spec.constraints_lines) + "\n", encoding="utf-8")
        command = [*pip, "install", "--disable-pip-version-check", "--no-input", "--no-warn-script-location",
                   "--timeout", "120", "--retries", "5", *target, "--constraint", str(constraints), *missing]
        _install_from_pypi(command, env, reporter)
        env = _python_probe_environment(extra_paths, python)
    repaired = spec.post_install_gpu_ort_fix and not _ort_gpu_ready(python, env)
    if repaired:
        reporter(0.11, "正在移除冲突的 CPU 版 ONNX Runtime 并恢复 CUDAExecutionProvider")
        _stream_process([*pip, "uninstall", "-y", "onnxruntime"], env, reporter, 0.11)
        command = [*pip, "install", "--no-input", "--no-warn-script-location", "--no-deps",
                   "--force-reinstall", spec.ort_gpu_package, *target]
        if target:
            command.append("--upgrade")
        _install_from_pypi(command, env, reporter)
        if not _ort_gpu_ready(python, _python_probe_environment(extra_paths, python)):
            raise RuntimeError(f"修复 {spec.ort_gpu_package} 后仍有 CPU 版冲突或缺少 CUDAExecutionProvider")
    if missing or repaired:
        state = probe_modules(python, extra_paths, profile=resolved)
    still_missing = [name for name in spec.module_packages if not state.get(name)]
    if still_missing:
        raise RuntimeError("仍缺少 Python 模块：" + "、".join(still_missing))
    if current != "cpu":
        extra = {key: installed[key] for key in ("python_version", "torch_version", "cuda_build") if installed[key]}
        write_runtime_profile_marker(python.parent, resolved, extra)
    reporter(0.12, "Python 依赖检查完成，全部可用")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _valid_file(path: Path, expected_hash: str | None = None, *, validate_json: bool = False) -> bool:
    try:
        if not path.is_file():
            return False
        size = path.stat().st_size
        if validate_json and path.suffix.lower() == ".json":
            if not isinstance(json.loads(path.read_text(encoding="utf-8-sig")), (dict, list)):
                return False
    except (OSError, ValueError, RecursionError):
        return False
    # A verified release file can be a small calibration checkpoint.
    if expected_hash is not None:
        return size > 0 and _sha256(path).lower() == expected_hash.lower()
    minimum = 1
    if path.suffix.lower() in {".pth", ".pt", ".ckpt", ".bin", ".safetensors"}:
        minimum = 1024 * 1024
    elif path.suffix.lower() == ".onnx":
        minimum = 64 * 1024
    elif path.suffix.lower() == ".csv":
        minimum = 128
    if size < minimum:
        return False
    return True


def _ct2_ready(snapshot: Path, valid) -> bool:
    return valid(snapshot / "model.bin") and any(
        valid(snapshot / name) for name in ("vocabulary.json", "vocabulary.txt"))


def _component_ready(spec: ComponentSpec, path: Path) -> bool:
    if spec.kind == "modelscope" and spec.required_files:
        return all(_valid_file(path / name, validate_json=True) for name in spec.required_files)
    if spec.kind == "zip":
        required = (spec.check_file, "whisper-cli.exe", "ggml-vulkan.dll", "ggml.dll", "ggml-base.dll", "whisper.dll")
        return all(_valid_file(path / name) for name in required) and any(
            _valid_file(dll) for dll in path.glob("ggml-cpu*.dll"))
    if spec.kind == "whisper":
        snapshots = path / f"models--{spec.model_id.replace('/', '--')}" / "snapshots"
        for snapshot in snapshots.glob("*"):
            if not snapshot.is_dir():
                continue
            if _ct2_ready(snapshot, _valid_file):
                return True
            model = snapshot / "model.safetensors"
            if not model.is_file():
                model = snapshot / "pytorch_model.bin"
            if (
                _valid_file(model)
                and _valid_file(snapshot / "config.json")
                and (
                    _valid_file(snapshot / "tokenizer.json")
                    or _valid_file(snapshot / "vocab.json")
                )
            ):
                return True
        return False
    if spec.kind == "direct":
        return all(
            _valid_file(path / item.filename, item.expected_hash)
            for item in spec.files
        )
    return _valid_file(path / spec.check_file)


def _component_quick_ready(spec: ComponentSpec, path: Path) -> bool:
    """Check cached file metadata without loading or hashing model weights."""

    if spec.kind in ("zip", "modelscope"):
        return _component_ready(spec, path)
    if spec.kind == "whisper":
        snapshots = path / f"models--{spec.model_id.replace('/', '--')}" / "snapshots"
        return any(
            snapshot.is_dir()
            and (_ct2_ready(snapshot, Path.is_file) or (
                (snapshot / "config.json").is_file() and (
                    (snapshot / "model.safetensors").is_file()
                    or (snapshot / "pytorch_model.bin").is_file())))
            for snapshot in snapshots.glob("*")
        )
    if spec.kind == "direct":
        try:
            for item in spec.files:
                file = path / item.filename
                if not file.is_file() or (
                    item.expected_size is not None and file.stat().st_size != item.expected_size
                ):
                    return False
        except OSError:
            return False
        return True
    return (path / spec.check_file).is_file()


def _normalise_component_candidate(spec: ComponentSpec, value: Path) -> Path:
    value = value.expanduser()
    if spec.kind == "whisper":
        if value.name == f"models--{spec.model_id.replace('/', '--')}":
            return value.parent
        if value.name == "snapshots" and value.parent.name == f"models--{spec.model_id.replace('/', '--')}":
            return value.parent.parent
        return value
    if value.suffix or value.is_file():
        return value.parent
    return value


def _legacy_component_paths(
    spec: ComponentSpec,
    layout: InstallLayout,
    _gpt_root: Path | None = None,
) -> list[Path]:
    """Only check model locations inside the EXE installation directory."""
    candidates = [layout.resource / spec.relative_path]
    if not spec.resource_only:
        candidates.append(layout.root / spec.relative_path)
        for name in COMPONENT_ENVIRONMENT_PATHS.get(spec.key, ()):
            configured = os.environ.get(name)
            if configured:
                candidate = _normalise_component_candidate(spec, Path(configured))
                if _is_within_root(candidate, layout.root):
                    candidates.append(candidate)
    unique: list[Path] = []
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved not in unique and _is_within_root(resolved, layout.root):
            unique.append(resolved)
    return unique


def scan_assets(
    layout: InstallLayout,
    gpt_root: Path | None = None,
    *, quick: bool = False,
) -> tuple[dict[str, Path], list[ComponentSpec]]:
    ready = _component_quick_ready if quick else _component_ready
    assets: dict[str, Path] = {}
    missing: list[ComponentSpec] = []
    stored = _read_json(layout.settings_path).get("assets", {})
    stored = stored if isinstance(stored, dict) else {}
    for spec in COMPONENTS:
        candidates: list[Path] = []
        if stored.get(spec.key) and not spec.resource_only:
            stored_path = Path(str(stored[spec.key])).expanduser()
            if _is_within_root(stored_path, layout.root):
                candidates.append(stored_path)
        candidates.extend(_legacy_component_paths(spec, layout, gpt_root))
        found = next(
            (candidate for candidate in candidates if ready(spec, candidate)),
            None,
        )
        if found is None:
            missing.append(spec)
        else:
            assets[spec.key] = found
    return assets, missing


def _is_model_link(info):
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _checked_model_path(layout, path):
    if (path in (layout.resource, layout.model, layout.models) or not path.is_relative_to(layout.resource)
            or not _is_within_root(path, layout.resource)):
        raise ValueError("拒绝清理资源目录以外的模型或模型根目录")
    for parent in (path, *path.parents):
        if parent == layout.root:
            break
        try:
            info = parent.lstat()
        except FileNotFoundError:
            continue
        if _is_model_link(info):
            raise ValueError(f"拒绝清理符号链接或联接目录：{parent}")
    return path


def _remove_components(layout, keys, *, group=False):
    from extractor.model_pool import resource_key

    targets = {}
    direct_folders = set()
    bundled = _read_json(layout.resource / "program_manifest.json").get("files") or ()

    def add_tree(folder, key, *, allow_hf_blob_links=False):
        _checked_model_path(layout, folder)
        if not folder.is_dir():
            return
        pending = [folder]
        size = 0
        while pending:
            for child in pending.pop().iterdir():
                if allow_hf_blob_links and (folder / "snapshots") in child.parents:
                    info = child.lstat()
                    if _is_model_link(info):
                        resolved = child.resolve(strict=False)
                        if (stat.S_ISDIR(info.st_mode)
                                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_DIRECTORY
                                or (folder / "blobs").resolve() not in resolved.parents
                                or not _checked_model_path(layout, resolved).is_file()):
                            raise ValueError(f"拒绝清理无效的 Whisper 快照链接：{child}")
                        continue  # The regular file is counted once under blobs.
                _checked_model_path(layout, child)
                if child.is_dir():
                    pending.append(child)
                elif child.is_file():
                    size += child.stat().st_size
        targets[folder] = (key, size, True)

    for spec in COMPONENTS:
        if spec.key not in keys:
            continue
        folder = _checked_model_path(layout, layout.resource / spec.relative_path)
        if spec.kind == "whisper":
            folder = folder / ("models--" + spec.model_id.replace("/", "--"))
            add_tree(folder, spec.key, allow_hf_blob_links=True)
            for snapshot in (folder / "snapshots").glob("*"):
                if snapshot.is_dir():
                    cache_key = resource_key("ct2-whisper-float16-v1", snapshot)
                    digest = hashlib.sha256(repr(cache_key).encode()).hexdigest()
                    add_tree(layout.resource / "cache" / "whisper_ct2" / digest, spec.key)
        elif spec.kind == "direct":
            files = [item.filename for item in spec.files]
            if spec.key == "sensevoice_small":
                files.append("model.onnx")
            elif spec.key == "panns_model":
                files.append("Cnn10_mAP=0.380.pth")
            for name in files:
                path = _checked_model_path(layout, folder / name)
                if name == "class_labels_indices.csv" and path.relative_to(layout.resource).as_posix() in bundled:
                    continue
                if path.is_file():
                    targets[path] = (spec.key, path.stat().st_size, False)
                    direct_folders.add(folder)
        else:
            add_tree(folder, spec.key)

    _checked_model_path(layout, layout.settings_path)
    freed = 0
    removed = []
    for path, (key, size, tree) in targets.items():
        _checked_model_path(layout, path)
        if tree:
            shutil.rmtree(path)
        else:
            path.unlink()
        freed += size
        if key not in removed:
            removed.append(key)
    for folder in direct_folders:
        if not any(_checked_model_path(layout, folder).iterdir()):
            folder.rmdir()
    assets, _ = scan_assets(layout)
    record = _read_json(layout.settings_path)
    record.update(assets={key: str(value) for key, value in assets.items()}, complete=True,
                  partial_install=group or not record.get("python") or not components_ready(assets))
    _write_installation(layout.settings_path, record)
    return {"removed": True, "removed_keys": removed, "freed_mb": round(freed / 1048576, 2)}


def _has_vad_dependent_asr(assets):
    return any("vad_model" in model["component_keys"] and model["own_component_keys"][0] in assets
               for model in ASR_MODELS)


def remove_asr_model(install_root: Path, model_id: str) -> dict:
    model = ASR_BY_ID.get(model_id)
    if not model:
        raise ValueError("仅允许清理内置可选 ASR 模型")
    layout = InstallLayout(install_root.expanduser().resolve())
    assets, _ = scan_assets(layout, quick=True)
    keys = set(model["own_component_keys"])
    diarize = next(group for group in FEATURE_GROUPS if group.key == "diarize")
    if ("vad_model" in model["component_keys"] and not _has_vad_dependent_asr(assets.keys() - keys)
            and not set(diarize.component_keys).issubset(assets)):
        keys.add("vad_model")
    return {**_remove_components(layout, keys), "model_id": model_id}


def remove_vocal_separator_model(install_root: Path, model_id: str) -> dict:
    model = VOCAL_SEPARATOR_BY_ID.get(model_id)
    if not model:
        raise ValueError("仅允许清理内置可选人声分离模型")
    if not model["removable"]:
        raise ValueError("UVR5 HP2 是默认人声分离模型，不能单独卸载")
    layout = InstallLayout(install_root.expanduser().resolve())
    return {**_remove_components(layout, set(model["own_component_keys"])), "model_id": model_id}


def remove_model_group(install_root: Path, group_key: str) -> dict:
    if group_key not in {"diarize", "target_extract", "all_models"}:
        raise ValueError("未知模型组件组")
    layout = InstallLayout(install_root.expanduser().resolve())
    groups = {group.key: group.component_keys for group in FEATURE_GROUPS}
    keys = set(groups["target_extract"])
    if group_key == "all_models":
        keys.update(spec.key for spec in COMPONENTS)
    elif group_key == "diarize":
        keys.update(groups["diarize"])
        assets, _ = scan_assets(layout, quick=True)
        if _has_vad_dependent_asr(assets):
            keys.discard("vad_model")
    return {**_remove_components(layout, keys, group=True), "group_key": group_key}


def missing_download_size_mb(missing: Iterable[ComponentSpec]) -> int:
    return sum(spec.estimate_mb for spec in missing)


def quick_component_snapshot(install_root: Path, python: Path | None = None, *,
                             runtime_profile: str | None = None) -> dict[str, object]:
    layout = InstallLayout(install_root.expanduser().resolve())
    assets, _ = scan_assets(layout, None, quick=True)
    asr_models, vocal_models, feature_groups, missing_specs = _model_status(assets)
    asset_paths = {key: str(path) for key, path in assets.items()}
    component_rows = [
        {
            "key": spec.key,
            "label": spec.label,
            "ready": spec.key in assets,
            "path": asset_paths.get(spec.key),
            "download_mb": 0 if spec.key in assets else spec.estimate_mb,
        }
        for spec in COMPONENTS
    ]
    model_missing_mb = missing_download_size_mb(missing_specs)
    has_py = bool(
        (python and python.is_file()) or layout.python.is_file()
        or (layout.root / "python" / "python.exe").is_file()
        or (layout.resource / "runtime" / "python.exe").is_file()
    )
    py_est_mb = PYTHON_DOWNLOAD_MB
    if getattr(sys, "frozen", False):
        installed = detect_installed_profile_fast(layout.root, python)["installed_profile"]
        profile = installed if runtime_profile is None and installed in PROFILES else resolve_runtime_profile(runtime_profile)
        py_est_mb = get_profile_spec(profile).estimated_download_mb
    runtime_missing_mb = 0 if has_py else py_est_mb
    cached = _read_json(layout.settings_path)
    source_root = layout.resource if getattr(sys, "frozen", False) else bundle_source_root()
    tools = inspect_local_tools(layout, source_root, None)
    runtime_ready = has_py and cached.get("complete") is True and bool(cached.get("python"))
    if getattr(sys, "frozen", False):
        runtime_ready = runtime_ready and installed in PROFILES and portable_bundle_ready(layout.resource)
    return {
        "assets": asset_paths,
        "missing": [spec.key for spec in missing_specs],
        "component_rows": component_rows,
        "feature_groups": feature_groups,
        "asr_models": asr_models,
        "vocal_separator_models": vocal_models,
        "model_missing_mb": model_missing_mb,
        "has_py": has_py,
        "py_est_mb": py_est_mb,
        "runtime_missing_mb": runtime_missing_mb,
        "missing_mb": model_missing_mb + runtime_missing_mb,
        "ready": runtime_ready and components_ready(assets) and not tools["missing"],
        "runtime_ready": runtime_ready,
        "scan_complete": False,
    }


def _download_file(
    source: DirectFile,
    destination: Path,
    reporter: Reporter,
    base: float,
    span: float,
    label: str,
) -> None:
    if _valid_file(destination, source.expected_hash):
        return
    download(_candidate_urls(source), destination,
             lambda progress, message: reporter(base + span * progress, message),
             source.expected_hash or "", label=label)


def _verify_python_installer_signature(installer: Path) -> None:
    if os.name != "nt":
        return
    powershell = shutil.which("powershell.exe") or shutil.which("powershell")
    if not powershell:
        raise RuntimeError("无法验证 Python 官方安装包的数字签名")
    env = os.environ.copy()
    env["VOICE_EXTRACT_PYTHON_INSTALLER"] = str(installer)
    script = (
        "$signature = Get-AuthenticodeSignature -LiteralPath "
        "$env:VOICE_EXTRACT_PYTHON_INSTALLER; "
        "Write-Output ($signature.Status.ToString() + '|' + "
        "$signature.SignerCertificate.Subject)"
    )
    result = subprocess.run(
        [powershell, "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        creationflags=CREATE_NO_WINDOW,
        timeout=60,
        check=False,
    )
    signature = result.stdout.strip()
    if (
        result.returncode
        or not signature.startswith("Valid|")
        or "Python Software Foundation" not in signature
    ):
        raise RuntimeError("Python 安装包数字签名无效，已停止安装")


def _checked_install_profile(requested: str | None, nvidia: dict | None = None) -> str:
    if nvidia is None and requested != PROFILE_CU118:
        nvidia = detect_nvidia_gpus()
    resolved = resolve_runtime_profile(requested, nvidia)
    warning = runtime_driver_warning(resolved, nvidia or {})
    if warning:
        raise RuntimeError(warning)
    return resolved


def _select_install_profile(layout: InstallLayout, requested: str | None, python: Path | None,
                            state: dict | None = None) -> tuple[str, bool]:
    if python is None and not layout.python.is_file():
        return _checked_install_profile(requested), False
    compat = inspect_installed_runtime(layout.root, python, probe_result=state)
    current = compat["installed_profile"]
    override = os.environ.get("VOICE_EXTRACT_RUNTIME_PROFILE", "").strip().lower()
    if requested not in (None, "auto") or override in PROFILES:
        resolved = resolve_runtime_profile(requested, compat["nvidia"])
        switch = current != resolved
    else:
        resolved = compat["recommended_profile"]
        switch = compat["mismatch"]
        if not switch and current in PROFILES:
            resolved = current
    if switch:
        _checked_install_profile(resolved, compat["nvidia"])
    return resolved, switch


def install_python_runtime(
    install_root: Path,
    reporter: Reporter,
    *,
    runtime_profile: str | None = None,
) -> Path:
    """Install the official Python distribution for the current user."""

    layout = InstallLayout(install_root.expanduser().resolve())
    existing = layout.python if layout.python.is_file() else None
    resolved, switch = _select_install_profile(layout, runtime_profile, existing)
    spec = get_profile_spec(resolved)
    if switch:
        stage_and_switch_runtime(layout.root, resolved, reporter)
        return layout.python
    layout.prepare()
    if getattr(sys, "frozen", False):
        return install_embedded_python(layout.root, reporter, profile=resolved)
    destination = layout.resource / "python"
    python = destination / "python.exe"
    if python.is_file() and probe_python_runtime(python).get("runnable"):
        reporter(1.0, f"Python 已存在：{python}")
        return python

    version = spec.python_version
    filename = f"python-{version}-amd64.exe"
    installer = layout.work / filename
    reporter(0.02, f"正在下载 Python {version} 官方安装包")
    _download_file(
        DirectFile(filename, f"https://repo.huaweicloud.com/python/{version}/{filename}",
                   fallback_urls=(f"https://registry.npmmirror.com/-/binary/python/{version}/{filename}",
                                  f"https://www.python.org/ftp/python/{version}/{filename}")),
        installer,
        reporter,
        0.02,
        0.58,
        f"Python {version}",
    )
    reporter(0.62, "正在验证 Python 官方数字签名")
    _verify_python_installer_signature(installer)
    reporter(0.68, "正在安装 Python 运行环境")
    command = [
        str(installer),
        "/quiet",
        "InstallAllUsers=0",
        "PrependPath=0",
        "Include_pip=1",
        "Include_launcher=0",
        "InstallLauncherAllUsers=0",
        "Include_doc=0",
        "Include_test=0",
        "Include_debug=0",
        "Include_symbols=0",
        "Shortcuts=0",
        "AssociateFiles=0",
        f"TargetDir={destination}",
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=CREATE_NO_WINDOW,
            timeout=900,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Python 安装超时") from exc
    finally:
        installer.unlink(missing_ok=True)
    if completed.returncode or not python.is_file():
        detail = (completed.stderr or completed.stdout)[-1000:]
        raise RuntimeError(
            f"Python 安装失败，退出代码 {completed.returncode}\n{detail}"
        )
    state = probe_python_runtime(python)
    if not state.get("runnable"):
        raise RuntimeError("Python 安装完成，但运行验证失败")
    reporter(1.0, f"Python {version} 安装完成")
    return python


@contextmanager
def _runtime_switch_lock(resource: Path):
    lock = resource / ".runtime-switch.lock"
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_TEMPORARY", 0)
    try:
        descriptor = os.open(lock, flags, 0o600)
    except FileExistsError as exc:
        raise RuntimeError("已有运行库切换任务正在进行，请稍后再试。") from exc
    try:
        yield
    finally:
        os.close(descriptor)
        if not hasattr(os, "O_TEMPORARY"):
            lock.unlink(missing_ok=True)


def _stage_runtime_archive(meta: dict, staging_py: Path, staging_pkgs: Path,
                           spec: RuntimeProfileSpec, reporter: Reporter) -> bool:
    url = str(meta.get("url") or "").strip()
    digest = str(meta.get("sha256") or "").strip().lower()
    if not url or not re.fullmatch(r"[0-9a-f]{64}", digest):
        return False
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("预打包运行库地址无效")
        with tempfile.TemporaryDirectory(dir=staging_py.parent, prefix=".runtime_") as temporary:
            archive = Path(temporary) / "runtime.zip"
            unpacked = Path(temporary) / "unpacked"
            download(url, archive, reporter, digest, label="预打包运行库")
            reporter(1.0, "正在解压已通过 SHA-256 校验的运行库")
            extract_checked(archive, unpacked, limit=16 * 1024**3)
            source = unpacked / "python" if (unpacked / "python" / "python.exe").is_file() else unpacked
            if not (source / "python.exe").is_file():
                raise ValueError("运行库压缩包缺少 python.exe")
            if any((source / f"python{other.python_short_ver}.dll").is_file()
                   for other in PROFILES.values() if other != spec):
                raise ValueError(f"预打包运行库的 Python 版本与{spec.short_label}不匹配")
            if (unpacked / "python_packages").is_dir():
                (unpacked / "python_packages").rename(staging_pkgs)
            source.rename(staging_py)
        return True
    except (OSError, ValueError, RuntimeError, http.client.HTTPException, zipfile.BadZipFile, EOFError) as exc:
        reporter(0.0, f"预打包运行库下载、校验或解压失败，改用镜像安装：{exc}")
        for path in (staging_py, staging_pkgs):
            if path.exists():
                shutil.rmtree(path)
        return False


def _validate_staged_runtime(python: Path, extra_paths: list[Path], spec: RuntimeProfileSpec) -> dict:
    state = probe_python_runtime(python)
    for field, label in (("runnable", "Python"), ("torch", "PyTorch"), ("torchaudio", "torchaudio")):
        if not state.get(field):
            detail = state.get(f"{field}_error") or state.get("error") or "无法加载"
            raise RuntimeError(f"暂存运行库校验失败：{label} {detail}")
    version = state.get("version")
    if version and str(version).split(".")[:2] != spec.python_version.split(".")[:2]:
        raise RuntimeError(f"暂存运行库 Python 版本不匹配：检测到 {version}，目标为 {spec.python_version}")
    cuda_build = str(state.get("cuda_build") or "")
    expected = "12." if spec.profile_id == PROFILE_CU128 else "11."
    if not cuda_build.startswith(expected):
        raise RuntimeError(f"暂存运行库与{spec.short_label}不符：PyTorch CUDA 构建为 {cuda_build or 'CPU'}")
    if spec.profile_id == PROFILE_CU128 and not any(
        arch in ("sm_120", "compute_120") for arch in (state.get("arch_list") or [])
    ):
        raise RuntimeError("暂存运行库未检测到 sm_120 或 compute_120 支持，请检查 NVIDIA 驱动与 PyTorch 构建。")
    if "CUDAExecutionProvider" not in (state.get("ort_providers") or []):
        raise RuntimeError("暂存运行库 ONNX Runtime 缺少 CUDAExecutionProvider。")
    modules = probe_modules(python, extra_paths, profile=spec.profile_id)
    missing = [name for name in spec.module_packages if not modules.get(name)]
    if missing:
        raise RuntimeError("暂存运行库无法导入：" + "、".join(missing))
    return state


def _swap_runtime(layout: InstallLayout, staging_py: Path, staging_pkgs: Path, profile: str) -> list[Path]:
    payload = {}
    if layout.settings_path.is_file():
        payload = json.loads(layout.settings_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise RuntimeError("安装记录格式错误，已取消切换以保留原有配置。")
    payload.update(python=str(layout.python), runtime_profile=profile)
    timestamp = time.time_ns()
    moves: list[tuple[Path, Path]] = []
    backups = []
    try:
        for live, staged in ((layout.python.parent, staging_py), (layout.packages, staging_pkgs)):
            if live.exists():
                backup = live.with_name(f"{live.name}.bak_{timestamp}")
                live.rename(backup)
                moves.append((live, backup))
                backups.append(backup)
            staged.rename(live)
            moves.append((staged, live))
        _write_installation(layout.settings_path, payload)
    except BaseException as exc:
        errors = []
        for original, moved in reversed(moves):
            try:
                moved.rename(original)
            except OSError as error:
                errors.append(f"{moved} → {original}：{error}")
        status = "回滚未完成，请保留备份并手动恢复：" + "；".join(errors) if errors else "原环境已恢复"
        raise RuntimeError(f"运行库切换失败，请停止后台任务后重试。{status}。原因：{exc}") from exc
    return backups


def stage_and_switch_runtime(
    install_root: Path, target_profile: str, reporter: Reporter, *, archive_meta: dict | None = None,
    source_root: Path | None = None,
) -> dict:
    if target_profile is None:
        raise ValueError("请选择 auto、cu118 或 cu128")
    resolved = _checked_install_profile(target_profile)
    spec = get_profile_spec(resolved)
    layout = InstallLayout(install_root.expanduser().resolve())
    resource = layout.resource
    if resource.resolve() != resource:
        raise RuntimeError("运行库目录不能指向安装目录以外的位置。")
    resource.mkdir(parents=True, exist_ok=True)
    staging_py = resource / f"python.staging_{resolved}"
    staging_pkgs = resource / f"python_packages.staging_{resolved}"
    effective_source = source_root or (resource if getattr(sys, "frozen", False) else bundle_source_root())
    python = staging_py / "python.exe"

    def sub_reporter(progress: float, message: str) -> None:
        reporter(0.02 + 0.65 * progress, message)

    def modules_reporter(progress: float, message: str) -> None:
        reporter(min(0.82, 0.68 + 0.14 * max(0.0, progress)), message)

    def cleanup(path: Path) -> None:
        if path.exists():
            try:
                shutil.rmtree(path)
            except OSError as exc:
                reporter(0.99, f"无法清理 {path}，请停止占用它的任务后手动清理：{exc}")

    with _runtime_switch_lock(resource):
        for path in (layout.python.parent, layout.packages, staging_py, staging_pkgs, layout.settings_path):
            if path.is_symlink() or path.resolve() != path:
                raise RuntimeError(f"运行库切换不允许重定向路径：{path}")
        for path in (staging_py, staging_pkgs):
            if path.exists():
                shutil.rmtree(path)
        try:
            reporter(0.01, f"正在暂存{spec.short_label}，预计下载 {spec.estimated_download_mb} MB")
            from_archive = bool(archive_meta) and _stage_runtime_archive(
                archive_meta, staging_py, staging_pkgs, spec, sub_reporter,
            )
            staging_pkgs.mkdir(exist_ok=True)
            if not from_archive:
                install_embedded_python(layout.root, sub_reporter, profile=resolved, target_dir=staging_py)
            configure_embedded_paths(staging_py, spec, staging_pkgs.name)
            reporter(0.68, "正在检查暂存运行库依赖")
            ensure_python_modules(python, layout, effective_source, modules_reporter,
                                  profile=resolved, packages_dir=staging_pkgs)
            reporter(0.83, "正在验证暂存运行库的 CUDA 架构、ONNX 加速和全部依赖")
            state = _validate_staged_runtime(python, [staging_pkgs, effective_source / "vendor"], spec)
            configure_embedded_paths(staging_py, spec)
            details = {"torch_version": state.get("torch_version") or "", "cuda_build": state["cuda_build"]}
            write_runtime_profile_marker(staging_py, resolved, {**details, "python_version": state.get("version") or spec.python_version})
            reporter(0.96, "验证通过，正在切换 Python 和配套依赖")
            backups = _swap_runtime(layout, staging_py, staging_pkgs, resolved)
        finally:
            cleanup(staging_py)
            cleanup(staging_pkgs)
        for backup in backups:
            cleanup(backup)
    reporter(1.0, f"已切换至{spec.short_label}")
    return {"profile": resolved, "label": spec.label, "python": str(layout.python), **details,
            "method": "archive" if from_archive else "pip"}


def _cleanup_component_directory(path: Path) -> None:
    try:
        if path.exists():
            shutil.rmtree(path)
    except OSError:
        logging.getLogger(__name__).warning("无法清理组件临时目录 %s", path, exc_info=True)


def _publish_component_directory(staging: Path, destination: Path) -> None:
    if not destination.exists():
        staging.replace(destination)
        return
    if not destination.is_dir():
        raise NotADirectoryError(destination)
    # Keep the backup outside staging so a failed rollback survives temporary cleanup.
    previous = destination.rename(destination.with_name(f".{destination.name}.previous-{time.time_ns()}"))
    try:
        staging.replace(destination)
    except BaseException as exc:
        try:
            previous.rename(destination)
        except OSError as restore_error:
            raise RuntimeError(
                f"无法安装到 {destination}，还原失败，原目录保留在 {previous}：{restore_error}"
            ) from exc
        raise
    _cleanup_component_directory(previous)


def _download_modelscope(
    python: Path,
    spec: ComponentSpec,
    destination: Path,
    layout: InstallLayout,
    source_root: Path,
    reporter: Reporter,
    progress: float,
) -> None:
    _checked_model_path(layout, destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    code = (
        "from modelscope import snapshot_download; "
        "import sys; snapshot_download(sys.argv[1], local_dir=sys.argv[2])"
    )
    env = _python_probe_environment([layout.packages, source_root / "vendor"], python)
    env["MODELSCOPE_CACHE"] = str(layout.model / "modelscope_cache")
    staging = Path(tempfile.mkdtemp(dir=destination.parent, prefix=f".{spec.key}-"))
    try:
        _stream_process([str(python), "-c", code, spec.model_id, str(staging)], env, reporter, progress)
        if not _component_ready(spec, staging):
            raise RuntimeError(f"{spec.label} 下载不完整或文件无效，已取消安装")
        _publish_component_directory(staging, destination)
    except BaseException:
        _cleanup_component_directory(staging)
        raise


def _download_whisper(
    python: Path,
    spec: ComponentSpec,
    destination: Path,
    layout: InstallLayout,
    source_root: Path,
    reporter: Reporter,
    progress: float,
) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    code = (
        "from huggingface_hub import snapshot_download; "
        "import sys; snapshot_download(sys.argv[1], cache_dir=sys.argv[2], "
        "allow_patterns=['config.json', 'generation_config.json', 'preprocessor_config.json', "
        "'model.safetensors', 'model.bin', 'vocabulary.json', 'vocabulary.txt', "
        "'tokenizer.json', 'tokenizer_config.json', 'vocab.json', "
        "'merges.txt', 'normalizer.json', 'special_tokens_map.json', 'added_tokens.json'])"
    )
    env = _python_probe_environment([layout.packages, source_root / "vendor"], python)
    env.pop("HF_HUB_OFFLINE", None)
    command = [str(python), "-c", code, spec.model_id, str(destination)]
    if env.get("HF_ENDPOINT"):
        _stream_process(command, env, reporter, progress)
        return
    try:
        _stream_process(command, {**env, "HF_ENDPOINT": HF_MIRROR_ENDPOINT}, reporter, progress)
    except RuntimeError:
        reporter(progress, "Whisper 镜像下载失败，正在重试 Hugging Face 官方源")
        env.pop("HF_ENDPOINT", None)
        _stream_process(command, env, reporter, progress)


def _install_zip_component(spec: ComponentSpec, destination: Path, reporter: Reporter,
                           base: float, span: float) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=f".{spec.key}-") as temporary:
        folder = Path(temporary)
        source, = spec.files
        archive = folder / source.filename
        _download_file(source, archive, reporter, base, span, spec.label)
        staging = folder / "staging"
        extract_checked(archive, staging)
        if not _component_ready(spec, staging):
            children = list(staging.iterdir())
            if len(children) != 1 or not children[0].is_dir() or not _component_ready(spec, children[0]):
                raise RuntimeError(f"{spec.label} 压缩包缺少必要的运行文件")
            staging = children[0]
        _publish_component_directory(staging, destination)


def ensure_assets(
    python: Path | None,
    layout: InstallLayout,
    source_root: Path,
    gpt_root: Path | None,
    reporter: Reporter,
    *,
    required_keys: Iterable[str] | None = None,
) -> dict[str, Path]:
    requested = None if required_keys is None else set(required_keys)
    assets, missing = scan_assets(layout, gpt_root)
    if requested is None:
        requested = {spec.key for spec in COMPONENTS if not spec.optional}
        if not any(set(model["own_component_keys"]).issubset(assets) for model in ASR_MODELS):
            requested.update(_DEFAULT_ASR["component_keys"])
    unknown = requested.difference(spec.key for spec in COMPONENTS)
    if unknown:
        raise ValueError("未知模型组件：" + "、".join(sorted(unknown)))
    missing = [spec for spec in missing if spec.key in requested]
    if not missing:
        reporter(0.92, "所需模型已就绪")
        return assets
    total = len(missing)
    for index, spec in enumerate(missing):
        destination = layout.resource / spec.relative_path
        base = 0.18 + 0.70 * index / total
        span = 0.70 / total
        reporter(base, f"正在安装 {spec.label}（{index + 1}/{total}）")
        if spec.kind == "direct":
            for file_index, item in enumerate(spec.files):
                if spec.key == "panns_model" and item.filename == "class_labels_indices.csv":
                    bundled = source_root / spec.relative_path / item.filename
                    if _valid_file(bundled):
                        copy_if_missing(bundled, destination / item.filename)
                _download_file(
                    item,
                    destination / item.filename,
                    reporter,
                    base + span * file_index / len(spec.files),
                    span / len(spec.files),
                    spec.label,
                )
        elif spec.kind == "zip":
            _install_zip_component(spec, _checked_model_path(layout, destination), reporter, base, span)
        elif python is None:
            raise RuntimeError(f"安装 {spec.label} 需要 Python 运行环境")
        elif spec.kind == "modelscope":
            _download_modelscope(
                python,
                spec,
                destination,
                layout,
                source_root,
                reporter,
                base,
            )
        else:
            _download_whisper(
                python,
                spec,
                destination,
                layout,
                source_root,
                reporter,
                base,
            )
        if not _component_ready(spec, destination):
            raise RuntimeError(f"{spec.label} 安装后仍不完整")
    assets, missing = scan_assets(layout, gpt_root)
    missing = [spec for spec in missing if spec.key in requested]
    if missing:
        raise RuntimeError("仍缺少模型：" + "、".join(spec.label for spec in missing))
    return assets


def ensure_local_tools(
    layout: InstallLayout,
    source_root: Path,
    gpt_root: Path | None,
    reporter: Reporter,
) -> tuple[Path, Path, Path, Path]:
    available = inspect_local_tools(layout, source_root, gpt_root)
    if available["missing"] and not getattr(sys, "frozen", False):
        reporter(0.02, "正在补齐本工具的 FFmpeg 与声学后端")
        ensure_source_dependencies(layout.root, reporter)
        available = inspect_local_tools(layout, source_root, gpt_root)
    if available["missing"]:
        raise RuntimeError("缺少运行依赖：" + "、".join(available["missing"]))
    rows = available["rows"]
    for label, filename in (("FFmpeg", "ffmpeg.exe"), ("FFprobe", "ffprobe.exe")):
        if rows[label] == source_root / "tools" / filename:
            installed = layout.tools / filename
            copy_if_missing(rows[label], installed)
            rows[label] = installed
    return rows["FFmpeg"], rows["FFprobe"], rows["UVR 后端代码"], rows["ERes2Net 后端代码"]


def install_executable(layout: InstallLayout) -> Path:
    executable = current_executable()
    destination = layout.root / "VoiceExtractor.exe"
    if getattr(sys, "frozen", False) and executable != destination:
        try:
            if destination.is_file():
                state = app_updater._read_json_dict(app_updater.update_state_path(layout.root))
                preserved = app_updater._preserved_exe_identity(layout.root, state)
                if preserved:
                    known_shell = app_updater.known_builtin_shell_build()
                    if known_shell is None or preserved["exe_build"] > known_shell:
                        return destination
                digest = preserved.get("exe_sha256") or _sha256(destination)
                if digest == _sha256(executable):
                    return destination
            shutil.copy2(executable, destination)
        except OSError:
            logging.getLogger(__name__).warning("无法校验或安装主程序至 %s", destination, exc_info=True)
    return destination if destination.is_file() else executable


def inspect_local_tools(
    layout: InstallLayout,
    source_root: Path,
    _gpt_root: Path | None = None,
) -> dict[str, object]:
    """Only check FFmpeg and backend code located inside the EXE installation directory."""
    bundled_tools = source_root / "tools"
    ffmpeg_candidates = [
        layout.tools / "ffmpeg.exe",
        bundled_tools / "ffmpeg.exe",
        layout.root / "tools" / "ffmpeg.exe",
    ]
    ffprobe_candidates = [
        layout.tools / "ffprobe.exe",
        bundled_tools / "ffprobe.exe",
        layout.root / "tools" / "ffprobe.exe",
    ]
    ffmpeg = next(
        (path for path in ffmpeg_candidates if path.is_file() and _is_within_root(path, layout.root)),
        None,
    )
    ffprobe = next(
        (path for path in ffprobe_candidates if path.is_file() and _is_within_root(path, layout.root)),
        None,
    )

    uvr_candidates = [
        layout.resource / "dependencies" / "uvr5",
        source_root / "dependencies" / "uvr5",
        layout.root / "dependencies" / "uvr5",
    ]
    sv_candidates = [
        layout.resource / "dependencies" / "eres2net",
        source_root / "dependencies" / "eres2net",
        layout.root / "dependencies" / "eres2net",
    ]
    uvr = next(
        (path for path in uvr_candidates if (path / "vr.py").is_file() and _is_within_root(path, layout.root)),
        None,
    )
    sv = next(
        (path for path in sv_candidates if (path / "ERes2NetV2.py").is_file() and _is_within_root(path, layout.root)),
        None,
    )
    rows = {
        "FFmpeg": ffmpeg,
        "FFprobe": ffprobe,
        "UVR 后端代码": uvr,
        "ERes2Net 后端代码": sv,
    }
    return {
        "rows": rows,
        "missing": [label for label, path in rows.items() if path is None],
    }


def load_cached_context(
    install_root: Path | None = None,
) -> BootstrapContext | None:
    """Restore a successful installation strictly within the EXE installation directory."""

    root = (install_root or suggested_install_root()).expanduser().resolve()
    layout = InstallLayout(root)
    settings = _read_json(layout.settings_path)
    legacy_settings_path = root / "voice_extractor_installation.json"
    if not settings and legacy_settings_path.is_file():
        settings = _read_json(legacy_settings_path)
    if settings.get("complete") is False:
        return None
    schema = settings.get("cache_schema")
    if schema not in (None, CACHE_SCHEMA_VERSION):
        return None

    python_text = str(settings.get("python") or "").strip()
    python_candidates = []
    if python_text:
        python_candidates.append(Path(python_text).expanduser())
    python_candidates.extend(
        (
            layout.python,
            layout.resource / "runtime" / "python.exe",
            root / "python" / "python.exe",
            root / "runtime" / "python.exe",
        )
    )
    python = next(
        (cand.resolve() for cand in python_candidates if cand.is_file() and _is_within_root(cand, root)),
        None,
    )
    partial = settings.get("partial_install") is True and settings.get("complete") is True
    if partial and python is None:
        python = next(iter(_python_candidates(install_root=root)), None)
    if python is None and not partial:
        return None

    stored_assets = settings.get("assets") if settings else {}
    if not isinstance(stored_assets, dict):
        return None
    assets: dict[str, Path] = {}
    resave_needed = str(python or "") != python_text
    for spec in COMPONENTS:
        value = str(stored_assets.get(spec.key) or "").strip()
        candidate_paths: list[Path] = []
        if value:
            candidate_paths.append(Path(value).expanduser())
        candidate_paths.append(layout.resource / spec.relative_path)
        if not spec.resource_only:
            candidate_paths.append(layout.root / spec.relative_path)
        matched: Path | None = None
        for cand in candidate_paths:
            if not _is_within_root(cand, root):
                continue
            if spec.resource_only and cand.resolve() != (layout.resource / spec.relative_path).resolve():
                continue
            if _component_quick_ready(spec, cand):
                matched = cand.resolve()
                break
        if matched is None:
            if partial or spec.optional:
                resave_needed |= bool(value)
                continue
            return None
        if str(matched) != value:
            resave_needed = True
        assets[spec.key] = matched

    if not partial and not components_ready(assets):
        return None
    resave_needed |= partial and python is not None and components_ready(assets)
    source_root = layout.resource if partial and getattr(sys, "frozen", False) else bundle_source_root()
    if getattr(sys, "frozen", False) and not portable_bundle_ready(layout.resource):
        return None
    if not (source_root / "desktop_worker.py").is_file():
        return None

    def cached_file(name: str, fallbacks: Iterable[Path]) -> Path | None:
        value = str(settings.get(name) or "").strip()
        candidates = ([Path(value).expanduser()] if value else []) + list(fallbacks)
        return next(
            (path.resolve() for path in candidates if path.is_file() and _is_within_root(path, root)),
            None,
        )

    bundled_tools = source_root / "tools"
    ffmpeg = cached_file(
        "ffmpeg",
        (
            layout.tools / "ffmpeg.exe",
            bundled_tools / "ffmpeg.exe",
        ),
    )
    ffprobe = cached_file(
        "ffprobe",
        (
            layout.tools / "ffprobe.exe",
            bundled_tools / "ffprobe.exe",
        ),
    )

    def cached_directory(name: str, fallbacks: Iterable[Path], entry: str) -> Path | None:
        value = str(settings.get(name) or "").strip()
        candidates = ([Path(value).expanduser()] if value else []) + list(fallbacks)
        return next(
            (path.resolve() for path in candidates if (path / entry).is_file() and _is_within_root(path, root)),
            None,
        )

    uvr_fallbacks = [layout.resource / "dependencies" / "uvr5", source_root / "dependencies" / "uvr5"]
    sv_fallbacks = [layout.resource / "dependencies" / "eres2net", source_root / "dependencies" / "eres2net"]
    uvr_code = cached_directory("uvr_code", uvr_fallbacks, "vr.py")
    sv_code = cached_directory("sv_code", sv_fallbacks, "ERes2NetV2.py")
    if ffmpeg is None or ffprobe is None or uvr_code is None or sv_code is None:
        return None

    layout.prepare()
    if schema is None or settings.get("complete") is not True or resave_needed:
        try:
            save_settings(
                layout,
                python,
                assets,
                partial_install=partial and (python is None or not components_ready(assets)),
                ffmpeg=ffmpeg,
                ffprobe=ffprobe,
                uvr_code=uvr_code,
                sv_code=sv_code,
            )
        except OSError:
            pass
    return BootstrapContext(
        source_root=source_root,
        layout=layout,
        python=python,
        assets=assets,
        uvr_code=uvr_code,
        sv_code=sv_code,
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
        extra_python_paths=[layout.packages],
    )


def finalize_inspected_context(
    install_root: Path,
    inspection: dict[str, object],
    reporter: Reporter,
) -> BootstrapContext:
    """Cache the results of a completed installation scan."""

    if not inspection.get("ready"):
        raise RuntimeError("当前完整扫描尚未满足全部依赖")
    python_value = inspection.get("python")
    assets_value = inspection.get("assets")
    if not python_value or not isinstance(assets_value, dict):
        raise RuntimeError("完整扫描结果缺少 Python 或模型路径")

    layout = InstallLayout(install_root.expanduser().resolve())
    if getattr(sys, "frozen", False) and portable_bundle_ready(layout.resource):
        source_root = layout.resource
    else:
        source_root = ensure_program_files(layout.root, reporter, sync_on_repair=True)
    layout.prepare()
    reporter(0.15, "正在保存目录内环境检查缓存")
    install_executable(layout)
    python = Path(str(python_value))
    assets = {str(key): Path(str(path)) for key, path in assets_value.items()}
    ffmpeg, ffprobe, uvr_code, sv_code = ensure_local_tools(
        layout,
        source_root,
        None,
        reporter,
    )
    save_settings(
        layout,
        python,
        assets,
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
        uvr_code=uvr_code,
        sv_code=sv_code,
    )
    reporter(1.0, "永久依赖缓存已保存，正在进入主界面")
    return BootstrapContext(
        source_root=source_root,
        layout=layout,
        python=python,
        assets=assets,
        uvr_code=uvr_code,
        sv_code=sv_code,
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
        extra_python_paths=[layout.packages],
    )


def inspect_nvidia_environment() -> dict[str, object]:
    nvidia = detect_nvidia_gpus()
    recommended, reason = recommend_runtime_profile(nvidia)
    result: dict[str, object] = {
        **nvidia,
        "gpus": nvidia["gpu_names"],
        "gpus_detail": nvidia["gpus"],
        "compute_cap": nvidia["max_compute_cap"],
        "recommended_profile": recommended,
        "recommended_label": get_profile_spec(recommended).label,
        "recommendation_reason": reason,
        "cuda_toolkit": "",
    }

    nvcc = shutil.which("nvcc.exe") or shutil.which("nvcc")
    if nvcc:
        try:
            completed = subprocess.run(
                [nvcc, "--version"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=CREATE_NO_WINDOW,
                timeout=20,
                check=False,
            )
            match = re.search(r"release\s+([0-9.]+)", completed.stdout)
            if match:
                result["cuda_toolkit"] = match.group(1)
        except (OSError, subprocess.TimeoutExpired):
            pass
    if not result["cuda_toolkit"] and os.environ.get("CUDA_PATH"):
        match = re.search(r"v([0-9.]+)", os.environ["CUDA_PATH"], re.IGNORECASE)
        result["cuda_toolkit"] = match.group(1) if match else "已设置 CUDA_PATH"
    return result


def prepare_context(
    install_root: Path, preferred_python: Path | None, reporter: Reporter, *,
    selected_groups: Iterable[str] | None = None, component_keys: Iterable[str] | None = None,
    runtime_profile: str | None = None, asr_models: Iterable[str] | None = None,
    vocal_separator_models: Iterable[str] | None = None,
) -> BootstrapContext:
    return _prepare_context(install_root, preferred_python, reporter, portable=False,
                            selected_groups=selected_groups, component_keys=component_keys,
                            runtime_profile=runtime_profile, asr_models=asr_models,
                            vocal_separator_models=vocal_separator_models)


def prepare_portable_context(
    install_root: Path, reporter: Reporter, *, selected_groups: Iterable[str] | None = None,
    component_keys: Iterable[str] | None = None, runtime_profile: str | None = None,
    asr_models: Iterable[str] | None = None,
    vocal_separator_models: Iterable[str] | None = None,
) -> BootstrapContext:
    return _prepare_context(install_root, None, reporter, portable=True,
                            selected_groups=selected_groups, component_keys=component_keys,
                            runtime_profile=runtime_profile, asr_models=asr_models,
                            vocal_separator_models=vocal_separator_models)


def _prepare_context(install_root, preferred_python, reporter, *, portable, selected_groups, component_keys,
                     runtime_profile: str | None = None, asr_models: Iterable[str] | None = None,
                     vocal_separator_models: Iterable[str] | None = None):
    groups = tuple(selected_groups) if selected_groups is not None else None
    target_keys = expand_selected_components(groups, component_keys, asr_models, vocal_separator_models)
    zero_entry = groups == () and component_keys is None and not target_keys
    skip_runtime = zero_entry or python_free_selection(target_keys)
    layout = InstallLayout(install_root.expanduser().resolve())
    layout.prepare()
    if (skip_runtime or portable) and portable_bundle_ready(layout.resource):
        source_root = layout.resource
    else:
        source_root = ensure_program_files(layout.root, reporter, sync_on_repair=True)
    if not portable and not skip_runtime:
        if not (source_root / "desktop_worker.py").is_file():
            raise RuntimeError("运行文件内缺少 desktop_worker.py")
        install_executable(layout)

    if skip_runtime:
        python = discover_any_python(preferred_python, install_root=layout.root)
    else:
        reporter(0.01, "正在复核当前程序目录内的 PyTorch 运行环境")
        state = probe_python_runtime(layout.python) if portable and layout.python.is_file() else {}
        if state.get("torch") and state.get("torchaudio"):
            python = layout.python
        else:
            python = discover_python(preferred_python or layout.python, install_root=layout.root)
        resolved, switch = _select_install_profile(
            layout, runtime_profile, python, state if python == layout.python else None,
        )
        if python is None and layout.python.is_file():
            switch = True
        if switch:
            stage_and_switch_runtime(layout.root, resolved, lambda progress, text: reporter(progress * 0.12, text),
                                     source_root=source_root)
            python = layout.python
        elif python is None:
            python = install_embedded_python(layout.root, reporter, profile=resolved)
        if not portable and target_keys is None and not probe_python_runtime(python).get("cuda_available"):
            raise RuntimeError("已找到 PyTorch，但 CUDA 当前不可用；请使用安装页提供的 PyTorch/CUDA 官方链接。")
        if not switch:
            ensure_python_modules(python, layout, source_root, reporter, profile=resolved)
    ffmpeg, ffprobe, uvr_code, sv_code = ensure_local_tools(layout, source_root, None, reporter)
    if zero_entry:
        assets, _ = scan_assets(layout, None)
    else:
        assets = ensure_assets(python, layout, source_root, None, reporter, required_keys=target_keys)
    save_settings(layout, python, assets, partial_install=python is None or not components_ready(assets),
                  ffmpeg=ffmpeg, ffprobe=ffprobe, uvr_code=uvr_code, sv_code=sv_code)
    reporter(1.0, "安装与资源检查完成")
    return BootstrapContext(source_root, layout, python, assets, uvr_code, sv_code,
                            ffmpeg, ffprobe, [layout.packages])


def inspect_installation(
    install_root: Path,
    preferred_python: Path | None = None,
    reporter: Reporter | None = None,
) -> dict[str, object]:
    layout = InstallLayout(install_root.expanduser().resolve())
    source_root = layout.resource if getattr(sys, "frozen", False) else bundle_source_root()
    preferred = preferred_python or layout.python
    if reporter:
        reporter(0.02, f"正在检测 EXE 所在目录：{layout.root}")
    python_states = inspect_python_runtimes(preferred, reporter, install_root=layout.root)
    runnable_states = [item for item in python_states if item.get("runnable")]
    ml_states = [
        item
        for item in runnable_states
        if item.get("torch") and item.get("torchaudio")
    ]
    gpu_states = [item for item in ml_states if item.get("cuda_available")]
    ready_states = [item for item in gpu_states if "CUDAExecutionProvider" in (item.get("ort_providers") or ())]
    selected_state = next(iter(ready_states or gpu_states or ml_states), None)
    any_state = next(iter(runnable_states), None)
    python = (
        Path(str(selected_state.get("candidate")))
        if selected_state is not None
        else None
    )
    any_python = (
        Path(str(any_state.get("candidate"))) if any_state is not None else None
    )

    if reporter:
        reporter(0.32, "正在验证当前目录内 Python 依赖模块")
    module_state = (
        probe_modules(python, [layout.packages, source_root / "vendor"])
        if python is not None
        else {name: False for name in MODULE_PACKAGES}
    )
    if gpu_states and not ready_states:
        module_state["onnxruntime"] = False
    missing_modules = [name for name, available in module_state.items() if not available]

    if reporter:
        reporter(0.58, "正在检查当前目录内全部模型权重")
    assets, missing = scan_assets(layout, None)
    component_rows = [
        {
            "key": spec.key,
            "label": spec.label,
            "ready": spec.key in assets,
            "path": assets.get(spec.key),
            "download_mb": 0 if spec.key in assets else spec.estimate_mb,
        }
        for spec in COMPONENTS
    ]

    if reporter:
        reporter(0.82, "正在检查当前目录内 FFmpeg、声学后端和显卡驱动")
    tools = inspect_local_tools(layout, source_root, None)
    if getattr(sys, "frozen", False) and not portable_bundle_ready(layout.resource):
        tools["rows"]["核心提取脚本"] = None
        tools["missing"].append("核心提取脚本")
    nvidia = inspect_nvidia_environment()
    runtime_compat = inspect_installed_runtime(layout.root, python, probe_result=selected_state, nvidia_info=nvidia)
    asr_models, vocal_models, feature_groups, missing = _model_status(assets)
    model_mb = missing_download_size_mb(missing)
    python_install_required = any_python is None or (
        getattr(sys, "frozen", False) and selected_state is None
    )
    runtime_ready = bool(ready_states)
    supplementary_missing = [
        name for name in missing_modules if name not in {"torch", "torchaudio"}
    ]
    py_est_mb = runtime_compat["estimated_download_mb"] if getattr(sys, "frozen", False) else PYTHON_DOWNLOAD_MB
    runtime_missing_mb = py_est_mb if selected_state is None else (120 if supplementary_missing else 0)
    if runtime_compat["mismatch"]:
        runtime_missing_mb = runtime_compat["estimated_download_mb"]
    total_download_mb = model_mb + runtime_missing_mb
    ready = (
        runtime_ready
        and components_ready(assets)
        and not supplementary_missing
        and not tools["missing"]
    )
    if reporter:
        reporter(1.0, "EXE 所在文件夹环境、依赖与模型检查完成")
    return {
        "python": python,
        "any_python": any_python,
        "python_states": python_states,
        "runtime": selected_state,
        "module_state": module_state,
        "missing_modules": missing_modules,
        "supplementary_missing": supplementary_missing,
        "python_install_required": python_install_required,
        "runtime_ready": runtime_ready,
        "nvidia": nvidia,
        "runtime_compat": runtime_compat,
        "gpt_root": None,
        "assets": assets,
        "missing": missing,
        "component_rows": component_rows,
        "tools": tools,
        "missing_mb": total_download_mb,
        "model_missing_mb": model_mb,
        "runtime_missing_mb": runtime_missing_mb,
        "feature_groups": feature_groups,
        "asr_models": asr_models,
        "vocal_separator_models": vocal_models,
        "python_download_mb": PYTHON_DOWNLOAD_MB if python_install_required else 0,
        "python_installed_mb": PYTHON_INSTALLED_MB if python_install_required else 0,
        "ready": ready,
        "scan_complete": True,
    }
