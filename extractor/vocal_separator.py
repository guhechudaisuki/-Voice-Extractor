"""Vocal separation presets and worker-only Roformer inference."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import inspect
from itertools import islice
import json
import logging
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from textwrap import dedent

from . import config
from .model_pool import MODEL_POOL, ModelPool, adaptive_batch_size, cuda_with_fp32_retry, is_memory_error
from .model_store import file_sha256

LOGGER = logging.getLogger(__name__)
VOCAL_SEPARATOR_OVERLAPS = (2, 4)
VOCAL_SEPARATOR_PRESETS = {
    "uvr_hp2": dict(engine="uvr_vr", component_key="uvr_model", supports_overlap=False),
    "bs_roformer_resurrection": dict(
        engine="bs_roformer", component_key="bs_roformer_resurrection", supports_overlap=True,
        weight_file="BS-Roformer-Resurrection.ckpt", weight_size=204510749,
        sha256="9dbfe5cb572e4ed32a15ec727d7bd06c8d7aba97509e6fda5bc008bb1e0b2dd5",
        config_file="BS-Roformer-Resurrection-Config.yaml", config_size=2633,
        config_sha256="79c65b6158c8e9236c9f02247cbb2fb6eb0007c42c47799e9de8e86f474556c6",
    ),
    "mel_band_roformer_kim": dict(
        engine="mel_band_roformer", component_key="mel_band_roformer_kim", supports_overlap=True,
        weight_file="MelBandRoformer.ckpt", weight_size=913106900, config_file="",
        sha256="87201f4d31afb5bc79993230fc49446918425574db48c01c405e44f365c7559e",
    ),
}

_MEL_BAND_ROFORMER_KIM_CONFIG = {
    "audio": dict(chunk_size=352800, dim_f=1024, dim_t=256, hop_length=441, n_fft=2048,
                  num_channels=2, sample_rate=44100, min_mean_abs=0.0),
    "model": dict(
        dim=384, depth=6, stereo=True, num_stems=1, time_transformer_depth=1, freq_transformer_depth=1,
        num_bands=60, dim_head=64, heads=8, attn_dropout=0, ff_dropout=0, flash_attn=True,
        dim_freqs_in=1025, sample_rate=44100, stft_n_fft=2048, stft_hop_length=441,
        stft_win_length=2048, stft_normalized=False, mask_estimator_depth=2,
        multi_stft_resolution_loss_weight=1.0, multi_stft_resolutions_window_sizes=(4096, 2048, 1024, 512, 256),
        multi_stft_hop_size=147, multi_stft_normalized=False,
    ),
    "training": dict(instruments=["vocals", "other"], target_instrument="vocals"),
    "inference": dict(batch_size=2, num_overlap=2),
}
_BS_ROFORMER_RESURRECTION_CONFIG = {
    "audio": dict(chunk_size=785920, dim_f=1024, dim_t=1536, hop_length=441, n_fft=2048,
                  num_channels=2, sample_rate=44100, min_mean_abs=0.0),
    "model": dict(
        dim=256, depth=12, stereo=True, num_stems=1, time_transformer_depth=1, freq_transformer_depth=1,
        linear_transformer_depth=0,
        freqs_per_bands=(2,) * 24 + (4,) * 12 + (12,) * 8 + (24,) * 8 + (48,) * 8 + (128, 129),
        dim_head=64, heads=8, attn_dropout=0.0, ff_dropout=0.0, flash_attn=True,
        dim_freqs_in=1025, stft_n_fft=2048, stft_hop_length=512, stft_win_length=2048,
        stft_normalized=False, mask_estimator_depth=2, multi_stft_resolution_loss_weight=1.0,
        multi_stft_resolutions_window_sizes=(4096, 2048, 1024, 512, 256), multi_stft_hop_size=147,
        multi_stft_normalized=False, mlp_expansion_factor=4, use_torch_checkpoint=False, skip_connection=False,
    ),
    "training": dict(instruments=["vocals", "other"], target_instrument="vocals"),
    "inference": dict(batch_size=2, dim_t=1536, num_overlap=2, normalize=False),
}
_BUILTIN_CONFIGS = {
    "bs_roformer_resurrection": _BS_ROFORMER_RESURRECTION_CONFIG,
    "mel_band_roformer_kim": _MEL_BAND_ROFORMER_KIM_CONFIG,
}


@dataclass(frozen=True)
class VocalSeparatorSpec:
    model_id: str
    kind: str
    model_path: Path
    config_path: Path | None = None
    builtin_config_id: str = ""
    overlap: int = 2
    is_hp3: bool = False


def validate_vocal_separator(model: str, overlap: int) -> None:
    if not isinstance(model, str) or model not in (*VOCAL_SEPARATOR_PRESETS, "custom"):
        raise ValueError("未知人声分离模型")
    if type(overlap) is not int or overlap not in VOCAL_SEPARATOR_OVERLAPS:
        raise ValueError("人声分离重叠倍率必须为整数 2 或 4")


def load_roformer_yaml(path: Path) -> dict:
    import yaml

    class RoformerLoader(yaml.SafeLoader):
        pass

    RoformerLoader.add_constructor(
        "tag:yaml.org,2002:python/tuple",
        lambda loader, node: tuple(loader.construct_sequence(node, deep=True)),
    )
    try:
        data = yaml.load(path.read_text(encoding="utf-8-sig"), Loader=RoformerLoader)
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise ValueError(f"无法读取 Roformer 配置文件 {path}：{exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Roformer 配置文件顶层必须为字典：{path}")
    model = data.get("model", {})
    if not isinstance(model, dict):
        raise ValueError(f"Roformer 配置中的 model 必须为字典：{path}")
    for name in ("freqs_per_bands", "multi_stft_resolutions_window_sizes"):
        if isinstance(model.get(name), list):
            model[name] = tuple(model[name])
    return data


def _roformer_kind(model) -> str:
    if "freqs_per_bands" in model:
        return "bs_roformer"
    if "num_bands" in model:
        return "mel_band_roformer"
    raise ValueError("无法识别 Roformer 架构，配置的 model 中需包含 freqs_per_bands 或 num_bands")


def _config_kind(path: Path, parse_yaml: bool) -> str:
    if parse_yaml:
        return _roformer_kind(load_roformer_yaml(path).get("model", {}))
    # The frozen launcher has no PyYAML. Only inspect keys here, never deserialize tags.
    text = dedent(re.sub(r"(?m)(?:^|[ \t])#.*$", "", path.read_text(encoding="utf-8-sig")))
    if re.search(r"(?:!!|!<tag:yaml\.org,2002:)python/(?!tuple\b)", text):
        raise ValueError("Roformer 配置包含不安全的 Python 标签，仅支持 !!python/tuple")
    # Ignore similarly named audio/training options and support inline YAML/JSON mappings.
    section = re.search(r"""(?:^|[{,])\s*["']?model["']?\s*:\s*\{([^}]*)\}""", text, re.M)
    if section is None:
        section = re.search(r"""^["']?model["']?[ \t]*:(.*?)(?=^\S|\Z)""", text, re.M | re.S)
    values = section.group(1) if section else ""
    return _roformer_kind(re.findall(r"""(?:^|,)\s*["']?(freqs_per_bands|num_bands)["']?\s*:""", values, re.M))


def _find_config(weight: Path) -> Path | None:
    stem = weight.stem
    for name in (f"{stem}.yaml", f"{stem}.yml", f"{stem}-Config.yaml", f"{stem}-config.yaml",
                 f"{stem}_config.yaml", f"config_{stem}.yaml"):
        candidate = weight.with_name(name)
        if candidate.is_file():
            return candidate
    if weight.suffix.lower() != ".pth":
        files = (p for p in weight.parent.iterdir() if p.suffix.lower() in (".yaml", ".yml") and p.is_file())
        first = next(files, None)
        if next(files, None) is None:
            return first
    return None


@lru_cache(maxsize=16)
def _known_config(weight: Path, size: int, mtime_ns: int) -> str:
    # Only read an entire local checkpoint if its size matches a verified preset.
    for name, preset in VOCAL_SEPARATOR_PRESETS.items():
        if size == preset.get("weight_size") and file_sha256(weight) == preset["sha256"]:
            return name
    return ""


def _custom_separator(model_path, config_path, overlap, parse_yaml) -> VocalSeparatorSpec:
    if not model_path:
        raise ValueError("请选择自定义人声分离模型权重文件")
    weight = Path(model_path).expanduser().resolve()
    if not weight.is_file():
        raise ValueError(f"人声分离模型不存在或不是普通文件：{weight}")
    suffix = weight.suffix.lower()
    if suffix == ".onnx":
        raise ValueError("暂不支持 MDX-Net (.onnx)，请选择 UVR5 VR (.pth) 或 BS-Roformer / "
                         "MelBandRoformer (.ckpt/.pth/.safetensors) 模型")
    if suffix not in (".pth", ".ckpt", ".safetensors"):
        raise ValueError("人声分离权重仅支持 .pth、.ckpt 或 .safetensors 文件")
    if config_path:
        path = Path(config_path).expanduser().resolve()
        if not path.is_file() or path.suffix.lower() not in (".yaml", ".yml"):
            raise ValueError(f"请选择存在的 .yaml 或 .yml 模型配置文件：{path}")
    else:
        path = _find_config(weight)
    if path is not None:
        return VocalSeparatorSpec("custom", _config_kind(path, parse_yaml), weight, path, overlap=overlap)
    stat = weight.stat()
    known = _known_config(weight, stat.st_size, stat.st_mtime_ns)
    if known:
        return VocalSeparatorSpec("custom", VOCAL_SEPARATOR_PRESETS[known]["engine"], weight,
                                  builtin_config_id=known, overlap=overlap)
    if suffix == ".pth":
        return VocalSeparatorSpec("custom", "uvr_vr", weight, overlap=overlap, is_hp3="hp3" in weight.stem.lower())
    raise ValueError("Roformer 模型需要配套 .yaml 配置文件，请在下方选择或将其放在权重同目录")


def resolve_vocal_separator(model="uvr_hp2", model_path="", config_path="", overlap=2,
                            *, parse_yaml=False) -> VocalSeparatorSpec:
    validate_vocal_separator(model, overlap)
    if model == "custom":
        try:
            return _custom_separator(model_path, config_path, overlap, parse_yaml)
        except (OSError, TypeError, UnicodeError) as exc:
            raise ValueError(f"无法读取自定义人声分离模型或配置文件：{exc}") from exc
    if model == "uvr_hp2":
        return VocalSeparatorSpec(model, "uvr_vr", config.UVR_MODEL, overlap=overlap)
    preset = VOCAL_SEPARATOR_PRESETS[model]
    root = (config.BS_ROFORMER_RESURRECTION_DIR if model == "bs_roformer_resurrection"
            else config.MEL_ROFORMER_KIM_DIR)
    path = root / preset["config_file"] if preset["config_file"] else None
    if path is not None and not path.is_file():
        path = None
    if path is not None and parse_yaml and _config_kind(path, True) != preset["engine"]:
        raise ValueError(f"人声分离模型与配置文件的架构不一致：{path}")
    return VocalSeparatorSpec(model, preset["engine"], root / preset["weight_file"], path,
                              "" if path else model, overlap)


def separator_from_options(options, *, parse_yaml=False) -> VocalSeparatorSpec:
    return resolve_vocal_separator(
        options.vocal_separator_model, options.vocal_separator_path,
        options.vocal_separator_config_path, options.vocal_separator_overlap, parse_yaml=parse_yaml,
    )


def ensure_vocal_separator_assets(model="uvr_hp2", model_path="", config_path="", overlap=2) -> VocalSeparatorSpec:
    """Resolve worker assets, distinguishing absent weights from invalid selections and YAML."""
    # The launcher's resolver reports missing custom paths as form validation errors.
    if (model == "custom" and model_path and isinstance(model_path, (str, os.PathLike))
            and not Path(model_path).expanduser().exists()):
        raise FileNotFoundError(f"人声分离权重不存在：{model_path}")
    spec = resolve_vocal_separator(model, model_path, config_path, overlap, parse_yaml=True)
    if not spec.model_path.is_file() or not spec.model_path.stat().st_size:
        raise FileNotFoundError(f"人声分离权重不存在或为空：{spec.model_path}")
    return spec


def _json_digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def separator_cache_identity(spec: VocalSeparatorSpec) -> tuple[str, str]:
    from .media_cache import _safe_digest
    from .nextgen.embedding_cache import file_digest

    if spec.model_id == "uvr_hp2" and spec.model_path == config.UVR_MODEL:
        return _safe_digest(config.UVR_MODEL, "missing_uvr_model"), "hp2-60s-2s"
    roformer = spec.kind != "uvr_vr"
    config_digest = ""
    if spec.config_path:
        config_digest = file_sha256(spec.config_path)
    elif spec.builtin_config_id:
        config_digest = _json_digest(_BUILTIN_CONFIGS[spec.builtin_config_id])
    digest = _json_digest([spec.kind, file_digest(spec.model_path), config_digest,
                           spec.overlap if roformer else 0, spec.is_hp3])
    tag = f"{spec.kind}-ov{spec.overlap}" if roformer else ("vr-custom-hp3" if spec.is_hp3 else "vr-custom")
    return digest, tag


_MAX_PICKLE_BYTES = 64 * 1024 * 1024
_SAFE_PICKLE_GLOBALS = frozenset({
    ("collections", "OrderedDict"), ("_codecs", "encode"),
    ("builtins", "slice"), ("builtins", "set"), ("builtins", "frozenset"), ("builtins", "complex"),
    ("torch._utils", "_rebuild_tensor"), ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_tensor_v3"), ("torch._utils", "_rebuild_parameter"),
    ("torch._utils", "_rebuild_parameter_with_state"), ("torch._utils", "_rebuild_qtensor"),
    ("torch", "Size"), ("torch", "Storage"), ("torch", "FloatStorage"), ("torch", "DoubleStorage"),
    ("torch", "HalfStorage"), ("torch", "BFloat16Storage"), ("torch", "ByteStorage"), ("torch", "CharStorage"),
    ("torch", "ShortStorage"), ("torch", "IntStorage"), ("torch", "LongStorage"), ("torch", "BoolStorage"),
    ("torch", "ComplexFloatStorage"), ("torch", "ComplexDoubleStorage"),
    ("torch", "float32"), ("torch", "float16"), ("torch", "bfloat16"), ("torch", "float64"),
    ("torch", "int64"), ("torch", "int32"), ("torch", "int16"), ("torch", "int8"),
    ("torch", "uint8"), ("torch", "bool"), ("torch", "contiguous_format"),
})


def _scan_pickle_stream(stream) -> None:
    """Track literal strings only. Never import globals or evaluate reducers."""
    import pickletools

    stack, marks, memo = [], [], {}
    for opcode, arg, _ in pickletools.genops(stream):
        op = opcode.name
        if op in {"EXT1", "EXT2", "EXT4", "PERSID", "INST", "OBJ"}:
            raise ValueError(f"权重文件包含禁止的 pickle 指令 {op}，已拒绝加载")
        if op in {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE",
                  "SHORT_BINSTRING", "BINSTRING", "STRING"}:
            stack.append(arg)
        elif op in {"MEMOIZE", "PUT", "BINPUT", "LONG_BINPUT"}:
            memo[len(memo) if op == "MEMOIZE" else arg] = stack[-1]
        elif op in {"GET", "BINGET", "LONG_BINGET"}:
            stack.append(memo[arg])
        elif op == "DUP":
            stack.append(stack[-1])
        elif op == "MARK":
            marks.append(stack)
            stack = []
        elif op == "POP" and not stack:
            stack = marks.pop()
        elif op in {"GLOBAL", "STACK_GLOBAL"}:
            if op == "GLOBAL":
                module, name = arg.split(" ", 1)
            else:
                if len(stack) < 2 or not isinstance(stack[-1], str) or not isinstance(stack[-2], str):
                    raise ValueError("无法静态确定权重文件中的 STACK_GLOBAL 对象，已拒绝加载")
                module, name = stack[-2:]
                del stack[-2:]
            if (module, name) not in _SAFE_PICKLE_GLOBALS:
                raise ValueError(f"权重文件包含未授权反序列化对象 {module}.{name}，已拒绝加载")
            stack.append(None)
        elif op == "STOP":
            if marks or len(stack) != 1:
                raise ValueError("权重文件的 pickle 栈结构无效，已拒绝加载")
        else:
            # A tuple, container, persistent storage or REDUCE result is never a known string.
            before = opcode.stack_before
            if pickletools.markobject in before:
                stack = marks.pop()
                before = before[:before.index(pickletools.markobject)]
            if len(stack) < len(before):
                raise ValueError(f"权重文件的 pickle 指令 {op} 缺少参数，已拒绝加载")
            if before:
                del stack[-len(before):]
            stack.extend([None] * len(opcode.stack_after))


def _scan_pickle_bytes(data: bytes, path: Path) -> None:
    from io import BytesIO
    import struct

    if not data:
        raise ValueError(f"权重文件的 pickle 数据为空：{path}")
    stream = BytesIO(data)
    try:
        # genops stops at the first STOP. Legacy checkpoints contain multiple pickle streams.
        while stream.tell() < len(data):
            _scan_pickle_stream(stream)
    except (IndexError, KeyError, OverflowError, struct.error) as exc:
        raise ValueError(f"权重文件的 pickle 数据损坏：{path}（{exc}）") from exc


def _verify_safe_torch_archive(path: Path) -> None:
    """Reject formats that bypass weights_only in older PyTorch versions."""
    import tarfile
    import zipfile
    import zlib

    if tarfile.is_tarfile(path):
        raise ValueError("权重文件使用不安全的旧版 TAR 格式，已拒绝加载")
    if not zipfile.is_zipfile(path):
        with path.open("rb") as stream:
            raw = stream.read(_MAX_PICKLE_BYTES + 1)
        if len(raw) > _MAX_PICKLE_BYTES:
            raise ValueError(f"非 ZIP 权重超过 pickle 安全扫描大小上限：{path}")
        _scan_pickle_bytes(raw, path)
        return

    try:
        with path.open("rb") as stream, zipfile.ZipFile(stream) as archive:
            # torch.load detects ZIP by the leading signature, zipfile by the end record.
            stream.seek(0)
            if stream.read(4) != b"PK\x03\x04":
                raise ValueError(f"权重 ZIP 文件头无效：{path}")
            names = archive.namelist()
            pickles = []
            for name in names:
                normalized = name.replace("\\", "/").casefold()
                if ("/code/" in normalized or normalized.startswith("code/") or normalized.endswith(".py")
                        or normalized.rsplit("/", 1)[-1] == "constants.pkl"):
                    raise ValueError("权重文件包含 TorchScript 代码或可执行脚本，已拒绝加载")
                if normalized.endswith(".pkl"):
                    pickles.append(name)
            if len(names) != len(set(names)) or not pickles:
                raise ValueError(f"权重 ZIP 包含重名条目或缺少 pickle 数据：{path}")
            if sum(archive.getinfo(name).file_size for name in pickles) > _MAX_PICKLE_BYTES:
                raise ValueError(f"权重 ZIP 中的 pickle 数据超过安全扫描大小上限：{path}")
            for name in pickles:
                _scan_pickle_bytes(archive.read(name), path)
    except (zipfile.BadZipFile, EOFError, RuntimeError, zlib.error) as exc:
        raise ValueError(f"无法安全读取权重 ZIP {path}：{exc}") from exc


def load_separator_weights(path: Path) -> dict:
    """Read tensor dictionaries only, including common training checkpoint wrappers."""
    import pickle

    if path.suffix.lower() == ".safetensors":
        from safetensors import SafetensorError
        from safetensors.torch import load_file

        try:
            state = load_file(str(path), device="cpu")
        except SafetensorError as exc:
            raise ValueError(f"无法读取 safetensors 人声分离权重 {path}：{exc}") from exc
    else:
        _verify_safe_torch_archive(path)
        import torch

        try:
            state = torch.load(str(path), map_location="cpu", weights_only=True)
        except (pickle.UnpicklingError, EOFError, RuntimeError, ValueError) as exc:
            raise ValueError(f"无法安全读取人声分离模型 {path}，请选择纯权重文件：{exc}") from exc
    for key in ("state_dict", "model_state_dict", "model"):
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
            break
    if not isinstance(state, dict) or not state or not all(isinstance(key, str) for key in state):
        raise ValueError(f"人声分离模型缺少有效的参数字典：{path}")
    return {key.removeprefix("module."): value for key, value in state.items()}


def _output_track(training: dict) -> tuple[str, int]:
    target = str(training.get("target_instrument") or "").strip().casefold()
    if target == "vocals":
        return "direct", 0
    if not target:
        for index, name in enumerate(training.get("instruments") or ()):
            if str(name).strip().casefold() == "vocals":
                return "multi_stem", index
    if target in {"instrumental", "inst", "other", "no_vocals", "accompaniment"}:
        LOGGER.info("该模型输出伴奏，将用原音减去伴奏得到人声")
        return "subtract_inst", 0
    raise ValueError("该自定义模型的目标声部不是人声或伴奏，无法用于人声分离")


def _create_roformer(kind, model_cfg, path):
    if str(config.UVR_ROOT) not in sys.path:
        sys.path.insert(0, str(config.UVR_ROOT))
    if kind == "bs_roformer":
        from bs_roformer.bs_roformer import BSRoformer as model_class
    else:
        from bs_roformer.mel_band_roformer import MelBandRoformer as model_class

    parameters = inspect.signature(model_class.__init__).parameters
    kwargs = {"stereo": True, **model_cfg}
    if kind == "mel_band_roformer" and "match_input_audio_length" in parameters:
        # A custom window need not be a multiple of the STFT hop.
        kwargs["match_input_audio_length"] = True
    incompatible = []
    for key, value in tuple(kwargs.items()):
        if key == "sage_attention" or key not in parameters or key == "self":
            kwargs.pop(key)
            if key != "sage_attention" and value not in (False, None, 0):
                incompatible.append(str(key))
    if incompatible:
        raise ValueError("该自定义权重架构暂不兼容，不支持的模型参数：" + "、".join(incompatible))
    try:
        model = model_class(**kwargs)
    except (AssertionError, TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f"该自定义权重架构暂不兼容，请检查 Roformer 配置：{exc}") from exc
    state = load_separator_weights(path)
    try:
        model.load_state_dict(state, strict=True)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(f"该自定义权重架构暂不兼容，请检查权重与 Roformer 配置是否匹配：{path.name}") from exc
    return model.eval()


def _read_frames(stream, start, stop, rate, stereo):
    """Read an exact target-rate interval with the same sinc phase as a full resample."""
    import numpy as np

    source_rate = stream.samplerate
    left, right = start, stop
    if source_rate != rate:
        # Align the first input frame with an integral output frame. Keep the default
        # torchaudio sinc kernel's support on both sides of every internal boundary.
        period = source_rate // math.gcd(source_rate, rate)
        context = math.ceil(6 * source_rate / (0.99 * min(rate, source_rate))) + 1
        left = max(0, start * source_rate // rate - context) // period * period
        right = min(stream.frames, (stop * source_rate + rate - 1) // rate + context)
    stream.seek(left)
    samples = stream.read(right - left, dtype="float32", always_2d=True).T
    if not stereo:
        samples = samples.mean(axis=0, keepdims=True)
    elif samples.shape[0] == 1:
        samples = np.repeat(samples, 2, axis=0)
    else:
        samples = samples[:2]
    if source_rate != rate:
        import torch
        import torchaudio

        waveform = torch.from_numpy(np.ascontiguousarray(samples))
        resampled = torchaudio.functional.resample(waveform, source_rate, rate).numpy()
        offset = start - left * rate // source_rate
        samples = resampled[:, offset:offset + stop - start]
    if samples.shape[1] != stop - start:
        raise ValueError(f"音频读取或重采样长度不足，目标帧区间为 [{start}, {stop})")
    if not np.isfinite(samples).all():
        raise ValueError("人声分离输入包含 NaN/Inf")
    return samples


def _windows(stream, frames, rate, stereo, chunk_size, step, padding):
    """Read each block once and retain only the overlap needed by the next window."""
    import numpy as np

    start = 0
    buffer = np.empty((2 if stereo else 1, 0), dtype=np.float32)
    for pos in range(0, frames, chunk_size):
        stop = min(frames, pos + chunk_size)
        block = _read_frames(stream, pos, stop, rate, stereo)
        buffer = np.concatenate((buffer, block), axis=1)
        if padding and (pos == 0 or stop == frames):
            edges = (padding if pos == 0 else 0, padding if stop == frames else 0)
            buffer = np.pad(buffer, ((0, 0), edges), mode="reflect")
        while buffer.shape[1] >= chunk_size or (stop == frames and buffer.shape[1]):
            part = buffer[:, :chunk_size]
            length = part.shape[1]
            if length < chunk_size:
                mode = "reflect" if length > chunk_size // 2 + 1 else "constant"
                part = np.pad(part, ((0, 0), (0, chunk_size - length)), mode=mode)
            yield start, length, part
            buffer = buffer[:, step:]
            start += step


class _StemWriter:
    """Overlap-add one window, then immediately publish its non-overlapping prefix."""

    def __init__(self, stream, frames, stereo, chunk_size, step, padding):
        import numpy as np

        self.stream, self.frames, self.padding, self.step = stream, frames, padding, step
        self.mixed = np.zeros((2 if stereo else 1, chunk_size), dtype=np.float32)
        self.counter = np.zeros(chunk_size, dtype=np.float32)
        fade = max(1, chunk_size // 10)
        self.first = np.ones(chunk_size, dtype=np.float32)
        self.last = np.ones_like(self.first)
        self.first[-fade:] = np.linspace(1, 0, fade, dtype=np.float32)
        self.last[:fade] = np.linspace(0, 1, fade, dtype=np.float32)
        self.middle = self.first * self.last

    def add(self, start, length, prediction):
        import numpy as np

        final = start + self.step >= self.frames + 2 * self.padding
        window = self.first if start == 0 else self.last if final else self.middle
        if prediction is not None:
            self.mixed[:, :length] += prediction[:, :length] * window[:length]
        # Silent windows contribute their weight even when inference was skipped.
        self.counter[:length] += window[:length]
        left = max(0, self.padding - start)
        right = min(self.step, length, self.frames + self.padding - start)
        if right > left:
            weights = self.counter[left:right]
            if np.any(weights <= 0):
                raise RuntimeError("Roformer 滑窗未完整覆盖输出音频")
            audio = self.mixed[:, left:right] / weights
            if not np.isfinite(audio).all():
                raise RuntimeError("Roformer 拼接结果包含 NaN/Inf")
            pcm = np.clip(np.rint(audio * 32768.0), -32768, 32767).astype(np.int16)
            if pcm.shape[0] == 1:
                pcm = np.repeat(pcm, 2, axis=0)
            self.stream.write(pcm.T)
        self.mixed[:, :-self.step] = self.mixed[:, self.step:]
        self.mixed[:, -self.step:] = 0
        self.counter[:-self.step] = self.counter[self.step:]
        self.counter[-self.step:] = 0


class RoformerEngine:
    def __init__(self, spec: VocalSeparatorSpec, device: str):
        import torch

        self.spec = spec
        self.config = (load_roformer_yaml(spec.config_path) if spec.config_path
                       else _BUILTIN_CONFIGS[spec.builtin_config_id])
        model_cfg = self.config.get("model", {})
        if _roformer_kind(model_cfg) != spec.kind:
            raise ValueError("Roformer 权重与配置文件的架构不一致")
        if any(not isinstance(self.config.get(key, {}), dict) for key in ("training", "audio")):
            raise ValueError("Roformer 配置中的 training 和 audio 必须为字典")
        self.output_mode, self.stem_index = _output_track(self.config.get("training", {}))
        self.model = _create_roformer(spec.kind, model_cfg, spec.model_path)
        # The pool migrates FP32 weights. Half weights can break torch 2.0 STFT.
        self.device = torch.device("cpu")
        self._pool_gpu_dtype = torch.float32
        self._pool_key = None
        self._roformer_batch_size = None
        self._disable_cudnn = False
        self._force_cpu_fallback = False

    def cpu_fallback(self):
        import torch

        self.model.to(device="cpu", dtype=torch.float32)
        self.device = torch.device("cpu")
        self._roformer_batch_size = None
        ModelPool._release_cuda_cache()

    def _batch_size(self, chunk_size):
        if self.device.type != "cuda":
            return 1
        if chunk_size >= 600000:
            limit = adaptive_batch_size(self.device, 1, tier_8gb=1, tier_16gb=2, tier_24gb=2)
        else:
            limit = adaptive_batch_size(self.device, 1, tier_8gb=2, tier_16gb=3, tier_24gb=4)
        return min(limit, self._roformer_batch_size or limit)

    def _predict(self, parts, fp32):
        import numpy as np
        import torch

        batch = np.stack(parts)
        amp = (torch.amp.autocast("cuda", dtype=torch.float16)
               if self.device.type == "cuda" and not fp32 else nullcontext())
        with torch.inference_mode(), amp:
            result = self.model(torch.from_numpy(batch).to(self.device))
            if result.ndim == 4 and self.stem_index < result.shape[1]:
                result = result[:, self.stem_index]
            elif self.stem_index:
                raise ValueError("Roformer 模型输出缺少配置指定的人声音轨")
            if result.ndim == 2:
                result = result[:, None, :]
            if tuple(result.shape) != batch.shape:
                raise ValueError(f"Roformer 模型输出尺寸 {tuple(result.shape)} 与输入 {batch.shape} 不符，"
                                 "请核对模型配置的声道数及 chunk_size")
            audio = result.detach().float().cpu().numpy()
        if self.output_mode == "subtract_inst":
            audio = batch - audio
        if not np.isfinite(audio).all():
            raise RuntimeError("Roformer 模型输出包含 NaN/Inf")
        return audio

    def _predict_cuda(self, parts, *, evicted):
        try:
            result, self._disable_cudnn = cuda_with_fp32_retry(
                lambda fp32: self._predict(parts, fp32), disable_cudnn=self._disable_cudnn,
                label="Roformer", logger=LOGGER,
            )
            return result
        except (RuntimeError, MemoryError) as exc:
            oom, reason = is_memory_error(exc), str(exc)
        # Drop the failed inference traceback before freeing device allocations.
        if oom:
            MODEL_POOL.evict_all_gpu(exclude=self._pool_key)
            if len(parts) > 1:
                self._roformer_batch_size = ModelPool._halve_cuda_batch(len(parts), "Roformer")
                return None
            if not evicted:
                return None
        self._force_cpu_fallback = not oom
        LOGGER.warning("Roformer CUDA 推理失败，改用 CPU FP32 重试当前窗口：%s", reason)
        self.cpu_fallback()
        return None

    def _predict_batch(self, windows):
        import numpy as np

        active = [i for i, (_, _, part) in enumerate(windows) if np.abs(part).max() >= 1.5e-4]
        predictions = [None] * len(windows)
        evicted = False
        while active:
            indices = active[:self._batch_size(windows[0][2].shape[-1])]
            parts = [windows[i][2] for i in indices]
            result = (self._predict_cuda(parts, evicted=evicted) if self.device.type == "cuda"
                      else self._predict(parts, True))
            if result is None:
                evicted = True
                continue
            for index, prediction in zip(indices, result):
                predictions[index] = prediction
            del active[:len(indices)]
        return predictions

    def separate_file(self, source: Path, output: Path, progress=None, *, overlap=None) -> Path:
        import soundfile as sf

        # Different jobs may lease the same weights with different overlap factors.
        overlap = self.spec.overlap if overlap is None else overlap
        validate_vocal_separator(self.spec.model_id, overlap)
        audio = self.config.get("audio", {})
        rate, size = audio.get("sample_rate", 44100), audio.get("chunk_size", 352800)
        if type(rate) is not int or rate <= 0 or type(size) is not int or size <= 0:
            raise ValueError("Roformer 配置中的 sample_rate 和 chunk_size 必须为正整数")
        stereo = bool(self.config["model"].get("stereo", True))
        step = max(1, size // overlap)
        border = size - step
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=".roformer-", suffix=".wav", dir=output.parent)
        os.close(descriptor)
        try:
            with sf.SoundFile(str(source)) as stream, sf.SoundFile(
                    temporary, "w", samplerate=rate, channels=2, format="WAV", subtype="PCM_16") as dest:
                frames = round(stream.frames * rate / stream.samplerate)
                padding = border if frames > 2 * border and border > 0 else 0
                total = frames + 2 * padding
                writer = _StemWriter(dest, frames, stereo, size, step, padding)
                windows = _windows(stream, frames, rate, stereo, size, step, padding)
                while batch := list(islice(windows, self._batch_size(size))):
                    predictions = self._predict_batch(batch)
                    for (start, length, _), prediction in zip(batch, predictions):
                        writer.add(start, length, prediction)
                    if progress:
                        progress(min(1.0, (batch[-1][0] + step) / total), "Roformer 人声分离")
                if dest.tell() != frames:
                    raise RuntimeError(f"Roformer 输出长度不符，应为 {frames} 帧，实际为 {dest.tell()} 帧")
            os.replace(temporary, output)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return output
