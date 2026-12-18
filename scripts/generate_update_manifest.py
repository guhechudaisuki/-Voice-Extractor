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
    "全面升级语音识别与多语种支持：Whisper 开放全部 100 语种并修复粤语（yue）映射错误，移除强制普通话二次覆盖，支持按需选择 7 款官方内置 ASR 模型（Whisper large-v3-turbo/large-v3/small、Anime-Whisper、Kotoba-Whisper v2.0、SenseVoiceSmall ONNX、FunASR Paraformer），默认仅安装 Whisper turbo 避免冗余下载",
    "新增 5 种自定义 ASR 引擎与本地目录自动探测：支持自动识别本地模型目录，及 Whisper（CT2/HF）、SenseVoice ONNX、FunASR、Transformers 通用 ASR、OpenAI 兼容转录 API（/v1/audio/transcriptions，含连接测试与密钥脱敏隔离）",
    "新增纯文本 LLM 字幕纠偏能力：兼容任意 OpenAI Chat Completions 接口，支持提取自动纠偏与审听页手动整批/仅未审一键纠偏（结合字幕上下文修复专有名词与同音误识，API Key 脱敏存储且仅通过子进程环境变量传入）",
    "优化模型管理与零模型纯审听工作台：提取页与设置页下拉严格仅显示已安装模型与自定义入口并附带「管理模型」快捷按钮；修复管理弹窗窄屏右侧裁切，支持独立删除声纹切人/提取人物/各 ASR 模型及一键清空全部 AI 模型，零模型下直接保留纯音频审听工作台",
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
    parser.add_argument("--tag", default="v1.3.7", help="GitHub Release tag for asset URLs")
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
