"""Runtime selection and lightweight inspection for the portable launcher."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


PROFILE_CU118 = "cu118"
PROFILE_CU128 = "cu128"
RUNTIME_PROFILE_MARKER = "runtime_profile.json"
MIN_CU128_DRIVER_VERSION = (570, 0)
PYPI_INDEX_URLS: tuple[tuple[str, str], ...] = (
    ("清华镜像", "https://pypi.tuna.tsinghua.edu.cn/simple"),
    ("中科大镜像", "https://pypi.mirrors.ustc.edu.cn/simple"),
    ("阿里云镜像", "https://mirrors.aliyun.com/pypi/simple"),
    ("官方 PyPI", "https://pypi.org/simple"),
)


@dataclass(frozen=True)
class RuntimeProfileSpec:
    profile_id: str
    label: str
    short_label: str
    description: str
    python_version: str
    python_short_ver: str
    pth_filename: str
    embed_filename: str
    embed_urls: tuple[str, ...]
    embed_sha256: str
    get_pip_urls: tuple[str, ...]
    torch_spec: str
    torchaudio_spec: str
    cuda_tag: str
    torch_index_urls: tuple[str, ...]
    torch_find_links: tuple[str, ...]
    constraints_lines: tuple[str, ...]
    module_packages: dict[str, str | None]
    ort_gpu_package: str
    post_install_gpu_ort_fix: bool
    estimated_download_mb: int

    @property
    def get_pip_url(self) -> str:
        return self.get_pip_urls[0]


_STANDARD_MODULES = {
    "torch": None,
    "torchaudio": None,
    "funasr": "funasr==1.0.27",
    "faster_whisper": "faster-whisper==1.1.1",
    "onnxruntime": "onnxruntime-gpu>=1.16,<1.19",
    "soundfile": "soundfile>=0.12",
    "numpy": "numpy<2",
    "scipy": "scipy",
    "modelscope": "modelscope",
    "huggingface_hub": "huggingface-hub",
    "transformers": "transformers==4.43.0",
    "librosa": "librosa>=0.9,<0.11",
    "tqdm": "tqdm>=4.60",
    "psutil": "psutil>=5.9",
}

PROFILES: dict[str, RuntimeProfileSpec] = {
    PROFILE_CU118: RuntimeProfileSpec(
        profile_id=PROFILE_CU118,
        label="标准版（CUDA 11.8 · Python 3.9）",
        short_label="标准版 CUDA 11.8",
        description="适用于 GTX 10 / RTX 20 / 30 / 40 系列显卡及通用环境",
        python_version="3.9.13", python_short_ver="39", pth_filename="python39._pth",
        embed_filename="python-3.9.13-embed-amd64.zip",
        embed_urls=("https://repo.huaweicloud.com/python/3.9.13/python-3.9.13-embed-amd64.zip",
                    "https://registry.npmmirror.com/-/binary/python/3.9.13/python-3.9.13-embed-amd64.zip",
                    "https://www.python.org/ftp/python/3.9.13/python-3.9.13-embed-amd64.zip"),
        embed_sha256="938a1f3b80d580320836260612084d74ce094a261e36f9ff3ac7b9463df5f5e4",
        get_pip_urls=("https://bootstrap.pypa.io/pip/3.9/get-pip.py",),
        torch_spec="torch==2.0.0+cu118", torchaudio_spec="torchaudio==2.0.1+cu118",
        cuda_tag=PROFILE_CU118,
        torch_index_urls=("https://mirror.sjtu.edu.cn/pytorch-wheels/cu118",
                          "https://download.pytorch.org/whl/cu118"),
        torch_find_links=("https://mirrors.aliyun.com/pytorch-wheels/cu118/",),
        constraints_lines=("torch==2.0.0+cu118", "torchaudio==2.0.1+cu118", "numpy<2",
                           "rotary-embedding-torch==0.6.4"),
        module_packages=_STANDARD_MODULES,
        ort_gpu_package="onnxruntime-gpu>=1.16,<1.19", post_install_gpu_ort_fix=True,
        estimated_download_mb=2650,
    ),
    PROFILE_CU128: RuntimeProfileSpec(
        profile_id=PROFILE_CU128,
        label="RTX 50 系专版（CUDA 12.8 · Python 3.11）",
        short_label="50系专版 CUDA 12.8",
        description="原生支持 RTX 50 系列（Blackwell sm_120）满血 GPU 加速，亦兼容 RTX 20/30/40 系",
        python_version="3.11.9", python_short_ver="311", pth_filename="python311._pth",
        embed_filename="python-3.11.9-embed-amd64.zip",
        embed_urls=("https://repo.huaweicloud.com/python/3.11.9/python-3.11.9-embed-amd64.zip",
                    "https://registry.npmmirror.com/-/binary/python/3.11.9/python-3.11.9-embed-amd64.zip",
                    "https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip"),
        embed_sha256="009d6bf7e3b2ddca3d784fa09f90fe54336d5b60f0e0f305c37f400bf83cfd3b",
        get_pip_urls=("https://bootstrap.pypa.io/get-pip.py", "https://mirrors.aliyun.com/pypi/get-pip.py"),
        torch_spec="torch==2.7.1+cu128", torchaudio_spec="torchaudio==2.7.1+cu128",
        cuda_tag=PROFILE_CU128,
        torch_index_urls=("https://mirror.sjtu.edu.cn/pytorch-wheels/cu128",
                          "https://mirrors.nju.edu.cn/pytorch/whl/cu128",
                          "https://download.pytorch.org/whl/cu128"),
        torch_find_links=(),
        constraints_lines=("torch==2.7.1+cu128", "torchaudio==2.7.1+cu128", "numpy<2",
                           "onnxruntime-gpu==1.26.0", "ctranslate2>=4.9.1,<5", "rotary-embedding-torch==0.6.4"),
        module_packages={**_STANDARD_MODULES, "ctranslate2": "ctranslate2>=4.9.1,<5",
                         "onnxruntime": "onnxruntime-gpu==1.26.0", "huggingface_hub": "huggingface-hub<1.0"},
        ort_gpu_package="onnxruntime-gpu==1.26.0", post_install_gpu_ort_fix=True,
        estimated_download_mb=3500,
    ),
}


def get_profile_spec(profile_id: str) -> RuntimeProfileSpec:
    if not isinstance(profile_id, str) or profile_id not in PROFILES:
        raise ValueError(f"不支持的运行库版本：{profile_id}，请选择 cu118 或 cu128")
    return PROFILES[profile_id]


_BLACKWELL_NAME = re.compile(r"RTX\s*50\d{2}|RTX\s*PRO\s*\d+\s*Blackwell|\bG?B[12]00\b", re.I)


def _query_gpus() -> list[dict]:
    executable = shutil.which("nvidia-smi.exe") or shutil.which("nvidia-smi")
    if not executable:
        conventional = (Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
                        / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe")
        if not conventional.is_file():
            return []
        executable = str(conventional)
    for fields in ("name,compute_cap,driver_version", "name,driver_version"):
        try:
            result = subprocess.run(
                [executable, f"--query-gpu={fields}", "--format=csv,noheader"],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=10, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return []
        if result.returncode:
            continue
        gpus = []
        for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
            if len(row) != fields.count(",") + 1 or not row[0].strip():
                continue
            name = row[0].strip()
            cap = re.fullmatch(r"(\d+)\.(\d+)", row[1].strip()) if len(row) == 3 else None
            major, minor = (int(cap[1]), int(cap[2])) if cap else (None, None)
            gpus.append({
                "name": name, "compute_cap": cap[0] if cap else "", "major": major, "minor": minor,
                "driver_version": row[-1].strip(),
                "is_blackwell": bool((major is not None and major >= 12) or _BLACKWELL_NAME.search(name)),
            })
        if gpus:
            return gpus
    return []


def detect_nvidia_gpus() -> dict:
    gpus = _query_gpus()
    drivers = dict.fromkeys(gpu["driver_version"] for gpu in gpus if gpu["driver_version"])
    driver_version = ", ".join(drivers)
    version = re.search(r"\d+(?:\.\d+)+", driver_version)
    driver_tuple = tuple(map(int, version[0].split("."))) if version else ()
    blackwell = [gpu for gpu in gpus if gpu["is_blackwell"]]

    def capability(gpu):
        return gpu["major"] or 0, gpu["minor"] or 0

    return {
        "driver_available": bool(gpus), "driver_version": driver_version, "driver_tuple": list(driver_tuple),
        "gpus": gpus, "gpu_names": [gpu["name"] for gpu in gpus], "has_blackwell": bool(blackwell),
        "has_legacy_pre_volta": not blackwell and any(
            gpu["major"] is not None and gpu["major"] < 7 for gpu in gpus
        ),
        "max_compute_cap": max(gpus, key=capability)["compute_cap"] if gpus else "",
        "primary_gpu": max(blackwell or gpus, key=capability)["name"] if gpus else "",
        "driver_supports_cu128": bool(driver_tuple and driver_tuple >= MIN_CU128_DRIVER_VERSION),
    }


def recommend_runtime_profile(nvidia_info: dict | None = None) -> tuple[str, str]:
    override = os.environ.get("VOICE_EXTRACT_RUNTIME_PROFILE", "").strip().lower()
    if override in PROFILES:
        return override, f"已按环境变量 VOICE_EXTRACT_RUNTIME_PROFILE 选择{PROFILES[override].short_label}"
    nvidia = detect_nvidia_gpus() if nvidia_info is None else nvidia_info
    primary_gpu = nvidia.get("primary_gpu") or "NVIDIA 显卡"
    if nvidia.get("has_blackwell"):
        cap = str(nvidia.get("max_compute_cap") or nvidia.get("compute_cap") or "12.0").replace(".", "")
        return PROFILE_CU128, f"检测到 {primary_gpu}（Blackwell sm_{cap}），推荐使用 50 系专用 CUDA 12.8 运行环境以启用完整 GPU 加速"
    if nvidia.get("driver_available"):
        return PROFILE_CU118, f"检测到 {primary_gpu}，推荐使用兼容性更广的标准版 CUDA 11.8 运行环境"
    return PROFILE_CU118, "未检测到可用的 NVIDIA 驱动，默认使用标准版 CUDA 11.8 运行环境"


def resolve_runtime_profile(profile: str | None, nvidia_info: dict | None = None) -> str:
    if profile is None or profile == "auto":
        return recommend_runtime_profile(nvidia_info)[0]
    return get_profile_spec(profile).profile_id


def write_runtime_profile_marker(python_dir: Path, profile_id: str, extra: dict | None = None) -> Path:
    spec = get_profile_spec(profile_id)
    payload = {"python_version": spec.python_version, "torch_version": spec.torch_spec.split("==")[1],
               "cuda_build": f"{spec.cuda_tag[2:4]}.{spec.cuda_tag[4:]}", **(extra or {}), "profile": profile_id}
    python_dir.mkdir(parents=True, exist_ok=True)
    target = python_dir / RUNTIME_PROFILE_MARKER
    descriptor, name = tempfile.mkstemp(dir=python_dir)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def _build_profile(cuda_build: str, torch_version: str) -> str:
    if cuda_build.startswith("12."):
        return PROFILE_CU128
    if cuda_build.startswith("11."):
        return PROFILE_CU118
    if "+cpu" in torch_version or cuda_build == "cpu":
        return "cpu"
    return next((profile for profile in PROFILES if f"+{profile}" in torch_version), "")


def detect_installed_profile_fast(
    install_root: Path, python_exe: Path | None = None, *, probe_result: dict | None = None,
) -> dict:
    python = python_exe or install_root / "resource" / "python" / "python.exe"
    directory = python.parent
    probe = probe_result or {}
    python_version = str(probe.get("version") or "")
    torch_version = str(probe.get("torch_version") or "")
    cuda_build = str(probe.get("cuda_build") or "")
    profile = _build_profile(cuda_build, torch_version)
    if not profile and (probe.get("torch") or torch_version) and "cuda_build" in probe and not cuda_build:
        profile = "cpu"
    if not profile and not python.is_file() and not (probe.get("runnable") or python_version):
        profile = "none"
    if not profile:
        try:
            marker = json.loads((directory / RUNTIME_PROFILE_MARKER).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            marker = None
        if isinstance(marker, dict):
            candidate = str(marker.get("profile") or marker.get("profile_id") or "")
            if candidate in PROFILES or candidate == "cpu":
                profile = candidate
                python_version = python_version or str(marker.get("python_version") or "")
                torch_version = torch_version or str(marker.get("torch_version") or "")
                cuda_build = cuda_build or str(marker.get("cuda_build") or "")
    if not profile:
        torch_dir = directory / "Lib" / "site-packages" / "torch"
        try:
            with (torch_dir / "version.py").open(encoding="utf-8", errors="replace") as stream:
                source = stream.read(16384)
        except OSError:
            source = ""
        fields = dict(re.findall(r'''(?m)^(__version__|cuda)\s*(?::[^=\n]+)?=\s*['"]([^'"]+)['"]''', source))
        torch_version = torch_version or fields.get("__version__", "")
        cuda_build = cuda_build or fields.get("cuda", "")
        profile = _build_profile(cuda_build, torch_version)
        if not profile and re.search(r"(?m)^cuda\s*(?::[^=\n]+)?=\s*None\b", source):
            profile = "cpu"
        if not profile:
            for dll, candidate in (("cudnn64_9.dll", PROFILE_CU128), ("cudnn64_8.dll", PROFILE_CU118)):
                if (torch_dir / "lib" / dll).is_file():
                    profile = candidate
                    break
    if not python_version and profile != "none":
        for spec in PROFILES.values():
            if (directory / f"python{spec.python_short_ver}.dll").is_file():
                python_version = spec.python_version.rsplit(".", 1)[0]
                break
    if not profile:
        profile = next((key for key, spec in PROFILES.items()
                        if python_version.split(".")[:2] == spec.python_version.split(".")[:2]), "unknown")
    labels = {"none": "未安装", "unknown": "未知运行环境", "cpu": "CPU 版"}
    return {
        "installed_profile": profile, "installed_label": PROFILES[profile].label if profile in PROFILES else labels[profile],
        "python_version": python_version, "torch_version": torch_version, "cuda_build": cuda_build,
        "python_path": str(python),
    }


def runtime_driver_warning(profile: str, nvidia: dict) -> str:
    if profile != PROFILE_CU128 or nvidia.get("driver_supports_cu128") is not False:
        return ""
    major, minor = MIN_CU128_DRIVER_VERSION
    return f"请先安装或更新 NVIDIA 驱动至 {major}.{minor:02d} 及以上，再安装 CUDA 12.8 运行环境。"


def inspect_installed_runtime(
    install_root: Path, python_exe: Path | None = None, *, probe_result: dict | None = None,
    nvidia_info: dict | None = None,
) -> dict:
    installed = detect_installed_profile_fast(install_root, python_exe, probe_result=probe_result)
    nvidia = detect_nvidia_gpus() if nvidia_info is None else nvidia_info
    recommended, reason = recommend_runtime_profile(nvidia)
    current = installed["installed_profile"]
    mismatch = recommended == PROFILE_CU128 and current in {PROFILE_CU118, "cpu"}
    if current == PROFILE_CU128 and nvidia.get("has_legacy_pre_volta") and not nvidia.get("has_blackwell"):
        mismatch = True
        recommended = PROFILE_CU118
        reason = "检测到计算能力低于 7.0 的显卡，当前 CUDA 12.8 运行库不支持该架构，请切换至标准版 CUDA 11.8"
    warning = runtime_driver_warning(recommended, nvidia)
    spec = get_profile_spec(recommended)
    return {
        **installed, "recommended_profile": recommended, "recommended_label": spec.label,
        "recommendation_reason": reason, "mismatch": mismatch, "upgrade_available": mismatch and not warning,
        "driver_warning": warning, "estimated_download_mb": spec.estimated_download_mb, "nvidia": nvidia,
        "available_profiles": [
            {"id": item.profile_id, "label": item.label, "short_label": item.short_label,
             "description": item.description, "estimated_download_mb": item.estimated_download_mb}
            for item in PROFILES.values()
        ],
    }


def collect_cuda_dll_dirs(python_exe: Path) -> list[Path]:
    directory = python_exe.parent
    if directory.name.lower() == "scripts":
        directory = directory.parent
    sites = [directory / "Lib" / "site-packages"]
    if directory.name == "python" or directory.name.startswith("python.staging_"):
        sites.append(directory.with_name(directory.name.replace("python", "python_packages", 1)))
    candidates = [site / "torch" / "lib" for site in sites]
    for site in sites:
        candidates.extend(sorted(site.glob("nvidia/*/bin")))
        candidates.extend((site / "ctranslate2", site / "onnxruntime" / "capi"))
    return [path for path in candidates if path.is_dir()]
