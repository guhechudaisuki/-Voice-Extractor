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
    "修复媒体预处理缓存未绑定字幕预遮罩与前端模型版本的问题，媒体预处理缓存升级至 Schema v10，换字幕或更新模型后不再误复用旧缓存。",
    "修复默认直通微窗解码漏传硬封锁区间（如声道几何异常/污染区间）及跨集参考库同源自证问题，进一步筑牢训练音频纯度防线。",
    "修复多角色提取的报告归属错配、首角色切分偏置、跨角色交叠重复导出、Windows 大小写目录碰撞与续跑统计漏集，并补齐多角色剩余单句导出与 ZIP 完整性校验。",
    "修复近静音参考音频被误报为“目标音频没有人声”及静音切分参数透传丢失问题，兼容 WavLM safetensors 权重失效检测。",
    "修复文件夹模式导出黄金参考句崩溃、无 Python 冻结模式复核导出报错、多批合批双重淡入淡出与低分片段质量评级虚抬，统一 train.list 与 slicer_opt.list 语种标签。",
    "修复桌面端修改无关偏好（如审听页切盲听）覆盖提取页临时参数、切页清空同批次撤销栈、断链重连后忙碌锁卡死、人物改归异步覆盖未保存字幕及边界手柄误触开播。",
    "修复热更新换壳失败无法自愈、同版本损坏 EXE 自动修复、手动切换 CUDA 12.8 旧驱动前置拦截、旧批次双清单分裂、伪图片背景校验与 STT 子进程错误日志保留。",
    "修复同时调整句边界与标记部分混入时的裁剪坐标错位，补齐多角色剩余未归属单句筛选归属、Windows 人物改名大小写碰撞防护、审听台词未保存草稿误覆盖、波形拖拽中断回滚、部分安装更新误重下已删模型及 ASR 仅返回 segments 兼容。",
    "新增审听页编辑自动重跑 STT：调整句边界、标记部分混入及剪除选区后自动按生效音频重识台词（不破坏原句备份，支持重置恢复、防抖去重与手动输入优先），手动「识别本句」亦同步按生效音频识别。",
    "终审加固：修复审听快速切句保存/SSE 重连/跨角色改归时的自动 STT 并发覆盖与挂起残留、批量补跑 STT 漏走生效音频、3-10s 智能切拼重名覆写与降级漏检、多角色分集字幕作用域失真、segments-only 静音探测误报、无母带内缩钳位及打包版自动 STT 免 PyTorch 进程内快速切片。",
    "全面工程与数据安全加固：修复打包冻结版自动 STT 导入缺失、长静音误判与 UVR 异常导出原混音、容器音画偏移同步、多音轨声纹隔离、远端 ASR 鉴权/全批失败静默跳过、断点续跑指纹/残留清理/原子归档及多集重整保护；补齐桌面导出防覆写、受管种子保护、两阶段可逆撤销、剪除红区投影、partial 纠偏、3-10s 空文本隔离与无词时间戳保底、批次级并发锁、热更新元数据事务与大小写改名回滚，以及前端状态机并发防线与永久自动化回归门禁。",
    "NextGen 声纹提取一致性加固：修复已确认他人微窗负证据归零、四视图竞争簇被重并回目标家族、非目标选种混入含目标回合、原轨救回标记丢失、场景几何自身竞争簇偏置、主导冲突残留及 16kHz 采样点精确缓存对齐，并补齐零参考发现双轨重叠/歌声扣除。",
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
    parser.add_argument("--tag", default="v1.3.10-bugfixed-2", help="GitHub Release tag for asset URLs")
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
