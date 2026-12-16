"""Generate verified update_manifest.json after building resources & EXE."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from launcher.app_updater import APP_BUILD, APP_VERSION, GITHUB_REPO, SKIP_MANIFEST_SYNC_FILES

DEFAULT_CHANGELOG = [
    "新增 RTX 50 系（Blackwell sm_120）显卡自动识别与双运行库管理（标准版 CUDA 11.8 / 50 系专版 CUDA 12.8），安装器与在线更新器可按显卡自动匹配，并支持在更新弹窗与偏好设置中一键无损升级/切换运行库（内置华为云、NPMMirror、上海交大、南京大学、清华、中科大、阿里云国内多镜像级联与失败自动回滚）",
    "全面加固全引擎（重叠检测、歌声扫描、Anime/WeSpeaker 声纹、Whisper、UVR5、WavLM 局部身份与模型池）非 OOM CUDA/cuDNN 异常恢复、ORT 静默降级状态同步及永久 CPU 兜底机制，彻底修复新架构显卡在旧运行库下中途崩溃问题",
    "新增 CTranslate2 4.9+ 与 Transformers 4.43 的 Whisper 首次转换兼容层、Windows CUDA 12 / cuDNN 9 便携 DLL 路径自动注入，并修复更新进度条单调性与现代 pip 自动升级",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def current_git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT)
        return out.decode("utf-8").strip()
    except Exception:
        return ""


def git_tracked_set() -> set[str]:
    try:
        out = subprocess.check_output(["git", "ls-files", "-z", "--cached"], cwd=ROOT)
        return {x for x in out.decode("utf-8").split("\0") if x}
    except Exception:
        return set()


def generate(
    *,
    release_tag: str,
    resources_zip: Path,
    patch_zip: Path,
    exe_file: Path,
    output_manifest: Path,
    dist_manifest: Path,
    runtime_cu118_zip: Path | None = None,
    runtime_cu128_zip: Path | None = None,
) -> dict:
    if not resources_zip.is_file():
        raise FileNotFoundError(resources_zip)
    if not patch_zip.is_file():
        raise FileNotFoundError(patch_zip)
    if not exe_file.is_file():
        raise FileNotFoundError(exe_file)

    release_base = f"https://github.com/{GITHUB_REPO}/releases/download/{release_tag}"
    runtime_archives = {}
    for profile, zip_path in (("cu118", runtime_cu118_zip), ("cu128", runtime_cu128_zip)):
        if zip_path is None:
            continue
        if not zip_path.is_file():
            raise FileNotFoundError(zip_path)
        if not zipfile.is_zipfile(zip_path):
            raise ValueError(f"运行库压缩包无效：{zip_path}")
        runtime_archives[profile] = {
            "url": f"{release_base}/{zip_path.name}",
            "sha256": sha256_file(zip_path),
            "size": zip_path.stat().st_size,
        }
    raw_base = f"https://raw.githubusercontent.com/{GITHUB_REPO}/main"
    tracked = git_tracked_set()

    with zipfile.ZipFile(patch_zip, "r") as pz:
        patch_members = set(pz.namelist())

    direct_asset_urls = {
        "models/anime-speaker-char/anime_speaker_char_ecapa.onnx": (
            f"https://github.com/{GITHUB_REPO}/releases/download/v1.0/anime_speaker_char_ecapa.onnx"
        ),
        "models/anime-speaker-va/anime_speaker_va_ecapa.onnx": (
            f"https://github.com/{GITHUB_REPO}/releases/download/v1.0/anime_speaker_va_ecapa.onnx"
        ),
    }

    files_map: dict[str, dict] = {}
    with zipfile.ZipFile(resources_zip, "r") as rz:
        for info in sorted(rz.infolist(), key=lambda x: x.filename):
            if info.is_dir():
                continue
            name = info.filename
            if name in SKIP_MANIFEST_SYNC_FILES:
                continue
            data = rz.read(name)
            digest = hashlib.sha256(data).hexdigest()
            entry: dict[str, object] = {
                "sha256": digest,
                "size": len(data),
            }
            if name in patch_members:
                entry["in_patch"] = True
            if name in direct_asset_urls:
                entry["url"] = direct_asset_urls[name]
            elif name in tracked:
                entry["url"] = f"{raw_base}/{name}"
            files_map[name] = entry

    exe_sha = sha256_file(exe_file)
    res_sha = sha256_file(resources_zip)
    patch_sha = sha256_file(patch_zip)

    manifest = {
        "schema": 1,
        "version": APP_VERSION,
        "build": APP_BUILD,
        "release_tag": release_tag,
        "published_at": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "commit": current_git_commit(),
        "changelog": DEFAULT_CHANGELOG,
        "raw_base_url": raw_base,
        "exe": {
            "version": APP_VERSION,
            "build": APP_BUILD,
            "url": f"{release_base}/VoiceExtractor.exe",
            "sha256": exe_sha,
            "size": exe_file.stat().st_size,
        },
        "patch_archive": {
            "url": f"{release_base}/VoiceExtractor_patch.zip",
            "sha256": patch_sha,
            "size": patch_zip.stat().st_size,
        },
        "resource_archive": {
            "url": f"{release_base}/VoiceExtractor_resources.zip",
            "sha256": res_sha,
            "size": resources_zip.stat().st_size,
        },
        "files": files_map,
    }

    if runtime_archives:
        manifest["runtime_archives"] = runtime_archives
    encoded = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    output_manifest.write_bytes(encoded)
    dist_manifest.parent.mkdir(parents=True, exist_ok=True)
    dist_manifest.write_bytes(encoded)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="v1.3.5", help="GitHub Release tag for asset URLs")
    parser.add_argument("--dist", type=Path, default=ROOT / "dist")
    parser.add_argument("--runtime-cu118-zip", type=Path, help="标准版 CUDA 11.8 运行库 ZIP")
    parser.add_argument("--runtime-cu128-zip", type=Path, help="RTX 50 系 CUDA 12.8 运行库 ZIP")
    args = parser.parse_args()
    dist_dir = args.dist.resolve()
    result = generate(
        release_tag=args.tag,
        resources_zip=dist_dir / "VoiceExtractor_resources.zip",
        patch_zip=dist_dir / "VoiceExtractor_patch.zip",
        exe_file=dist_dir / "VoiceExtractor.exe",
        output_manifest=ROOT / "launcher" / "update_manifest.json",
        dist_manifest=dist_dir / "update_manifest.json",
        runtime_cu118_zip=args.runtime_cu118_zip,
        runtime_cu128_zip=args.runtime_cu128_zip,
    )
    print(
        f"Generated update_manifest.json (v{result['version']} build {result['build']}): "
        f"{len(result['files'])} tracked files, patch={result['patch_archive']['size']} bytes"
    )
