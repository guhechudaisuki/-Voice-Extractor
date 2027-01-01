"""Generate verified update_manifest.json after building resources & EXE."""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.parse import quote, urlsplit
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:] = [str(ROOT)] + [path for path in sys.path if path != str(ROOT)]

from launcher.app_updater import (
    APP_BUILD, APP_VERSION, GITHUB_REPO, REQUIRED_PROGRAM_FILES, SKIP_MANIFEST_SYNC_FILES, validate_manifest,
)

if __package__:
    from . import package_resources as resources
else:
    # Direct execution and spec_from_file_location may inherit an unrelated cached "scripts" package.
    _spec = importlib.util.spec_from_file_location("package_resources", ROOT / "scripts/package_resources.py")
    resources = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(resources)

sha256_file = resources.sha256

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
    "极简审听界面与全仓可靠性升级：移除冗余中框与多余按键，支持左侧列表双击原地编辑台词、波形左键定位时间指示器后鼠标中键按播放头切分，顶部「识别字幕」支持单击本句 / Alt+单击补缺词 / Alt+Shift+单击强制重识；同步修复接口换址旧密钥隔离、本地短占位 Key 误杀、Windows Whisper 软链卸载、清洗 SRT 切拼过滤同步、多批合并零散人物防误信、空标注撤销保留推荐种子、关窗刷盘防丢标注及双仓多音轨/字幕正字/断点同步等全链路问题。",
    "审听工作台模块化重构与高并发可靠性加固：将原 1.2 万行审听前端拆分为 16 个职责清晰的 ES 模块，收口统一命令队列、STT 状态机与同步存储，并集中修复剪除失败误清 STT、409 冲突刷盘身份错配、导出前状态复核及关窗排空等边界问题，全量回归验证扩展至 225 项。",
    "零参考发现与 NextGen 身份聚类串人根因修复：引入全 2/3/4 视图通用的双向平均分离量、向量化精确留一胜率与成熟核心冲突记忆传播，彻底修复大簇单位质心余弦虚高引发的跨角色整团误合并，同步封堵单集碎片旁路、Stage 2 池化放大与表达性回收绕过、降级小簇回流冲突角色、单集/历史画廊推翻分离及多竞争者混合视图误迁等问题，全量回归验证扩展至 266 项。",
    "热更新引擎升级为「冷热分包 + 不可变基线」架构：静态工具与默认主题抽离至不可变冷分包（assets-v1），日常热更新增量补丁瘦身至约 1.1 MB；同步增强 PyInstaller 5/6 存量外壳识别、未选模型保护、换壳防降级与失败原子回滚保障，全量回归验证扩展至 317 项。",
    "修复全链路语音标注标点缺失与情绪压平问题：为本地 Faster-Whisper、Vulkan Whisper 及远端 ASR API 按语种注入自然标点提示词，在批量定稿、时间轴装配、单句转写及审听工作台手动重转写统一补全并逐分句还原被压平的疑问/感叹标点（严格幂等且保护时间、小数与内嵌英文），同步强化字幕 LLM 校对标点要求，全量回归验证扩展至 321 项。",
    "全链路性能优化、显存自适应加固与主干收敛：补齐显存自适应批处理与单条超长 OOM 局部回退保护、UVR5 双精度重建、多集 Vulkan 显存释放、批量转写节流刷盘、多批次免中间 ZIP 并发合并、进程组防残留、按端口隔离 Cookie、同版本文件完整性一键校验修复、缺失模型 SHA-256 校验、F2 编辑与下一句内存预取、短促呐喊整集底噪 SNR、跨集声纹池降权与角色漂移过滤、默认路径同集去重与超长句安全切分，统一双仓 ASR 传输层并下线冗余的「双路合流追加校验」老分支，全量回归验证扩展至 384 项。",
    "显存分配与运行性能专项优化：Whisper 按实时空闲显存动态调批并支持显存不足自动清理与单次 CUDA 重建恢复，按 0.25 秒对齐并逐窗隔离词时间后处理（消除批大小变化导致的词时间戳漂移与浮点切句分叉），同时兼容 CT2 3.24 真正卸载释放显存；优化大显存声纹驻留与多集特征复用，超长音频按内存缓存容量分批预取、命中刷新 LRU、完整保留原型动漫角色向量、过滤静音窗误预取并跳过二阶段主副通道重算，限定小型 CPU 矩阵为单线程 BLAS（不影响 OpenMP），全量自动化测试扩展至 412 项。",
    "审听交互升级与全链路可靠性加固（v1.4.3）：审听页统一全部/单角色 6 键决策卡，新增顶部人物胶囊点击与 M 键人物搜索改归弹窗（最近 3 人置顶、支持键盘快速选人）、多选批量改归与左侧片段拖拽至顶部人物胶囊改归，偏好设置新增可选「底部台词直改栏」（默认关闭）；桌面端新增跨进程批级文件锁、标注音频完整路径绑定、选种与标注版本解耦、结构版本与撤销前校验、跨进程 STT 活跃状态同步、裁剪音频台词安全过滤、热更新安全延时换壳、一键修复真实哈希校验与 ModelScope 完整模型文件核验；核心提取与云端同步修复多角色重叠裁剪复核重排、零参考字幕-VAD 补捞、短间隙合并人物冲突、无 STT 声学去重、连读接缝双低校验与 Whisper 前截断补识防错替换，全量自动化测试扩展至 457 项。",
    "桌面端后端模块化拆分与崩溃恢复加固（v1.4.3 build 2027010102）：将原 6,282 行桌面端业务后端平铺拆分为 6 个职责清晰的模块（兼容现有冻结外壳热更新与全部接口），为全部 8 类片段/人物结构编辑及撤销补齐便携式写前恢复日志（WAL）并在异常强杀、便携目录迁移、导出合批及跨目录导入时自动回滚修复，补齐跨进程导出/合批占用租约与事务提交后再重映射 STT，同时在首次安装与弹窗中明确区分 Vulkan 引擎免装 Python 的适用范围，全量自动化测试扩展至 472 项。",
    "新增自定义人声分离模型支持（v1.4.4）：默认保持极速 UVR5 HP2，新增按需下载的两款高级 Roformer 预设（BS-Roformer-Resurrection 强 BGM 推荐 196 MB、MelBandRoformer Kim Vocal 2 高保真 871 MB，HF/hf-mirror 双源 + 固定 commit SHA-256 校验，支持单独安装与卸载回退），并支持加载本地自定义 UVR5 VR（HP2/HP3/HP5，自动识别 HP3 反向）与社区 BS/MelBand Roformer（.ckpt/.pth/.safetensors + 自动匹配或手选 .yaml，支持多轨选人声、纯伴奏自动相减、2/4 倍重叠倍率）；实现单层流式滑窗推理、静音块快跳、FP32 权重 + CUDA FP16 混合精度显存自适应降批与 CPU 回退、安全 YAML 及加载前静态 ZIP/Pickle 白名单预检、全链路缓存与断点指纹隔离、打包外壳热更加载 resource/extractor 兼容及云端 CLI/Colab/Kaggle 同步，全量自动化测试扩展至 504 项。",
]


ENTRY_NAME = "launcher/app_entry.py"
SPEC_NAME = "VoiceExtractor.spec"
BASE_ASSETS = ("exe", "resource_archive", "full_archive")
DIRECT_ASSET_URLS = {
    f"models/anime-speaker-{role}/anime_speaker_{role}_ecapa.onnx": (
        f"https://github.com/{GITHUB_REPO}/releases/download/v1.0/anime_speaker_{role}_ecapa.onnx",
        digest,
    ) for role, digest in (
        ("char", "d4e0ce7d55501fbb1a71d18ae7d3146d6fbd2d5aee8369d3171a82418f44d3a8"),
        ("va", "9d2d285e55cb5eb4ba09fe703119cfec4ae715ba3ba4df89a97cfec606e3d986"),
    )
}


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


def _check_resource_url(source: bytes, encoded_tag: str) -> None:
    # Read the generated constant without executing code from the supplied archive.
    try:
        urls = [
            ast.literal_eval(node.value) for node in ast.parse(source).body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "RESOURCE_URL" for target in node.targets)
        ]
        if len(urls) == 1 and isinstance(urls[0], str):
            match = re.search(r"/releases/download/([^/]+)/[^/]+$", urlsplit(urls[0]).path)
            if match and match[1] == encoded_tag:
                return
    except (SyntaxError, ValueError) as exc:
        raise ValueError("无法解析完整资源包中 launcher/release_manifest.py 的 RESOURCE_URL。") from exc
    raise ValueError(f"完整资源包的 RESOURCE_URL 与发布标签 {encoded_tag} 不一致，请使用相同的 --tag 重新打包。")


def _archive_files(path: Path, *, encoded_tag: str | None = None) -> dict[str, tuple[str, int]]:
    files = {}
    seen = set()
    with zipfile.ZipFile(path, "r") as archive:
        for info in sorted(archive.infolist(), key=lambda item: item.filename):
            if info.is_dir():
                continue
            name = info.filename
            resources.validate_launcher_module_path(name)
            if name.casefold() in seen:
                raise ValueError(f"{path.name} 中存在重复文件：{name}")
            seen.add(name.casefold())
            data = archive.read(info)
            if encoded_tag is not None and name == "launcher/release_manifest.py":
                _check_resource_url(data, encoded_tag)
            files[name] = hashlib.sha256(data).hexdigest(), info.file_size
            del data
    return files


def _file_entry(name: str, digest: str, size: int, *, raw_base: str, tracked: set[str],
                cold: dict | None, in_patch: bool) -> dict:
    entry = {"sha256": digest, "size": size}
    pack_id = resources.matching_pack(cold, name, digest)
    if pack_id:
        entry["pack"] = pack_id
    if in_patch and pack_id != "themes":
        entry["in_patch"] = True
    direct_url, expected_v10_sha = DIRECT_ASSET_URLS.get(name, (None, None))
    if name in resources.TOOL_FILES:
        entry.update(in_full_archive=True, url="")
    elif direct_url and digest == expected_v10_sha:
        entry["url"] = direct_url
    elif name in tracked:
        entry["url"] = f"{raw_base}/{quote(name, safe='/')}"
    elif direct_url or (not in_patch and not pack_id):
        entry.update(in_full_archive=True, url="")
    if "pack" in entry and not (entry.get("in_patch") or entry.get("in_full_archive") or entry.get("url")):
        raise ValueError(f"冷分包文件未纳入 Git 跟踪，老客户端无法回退下载：{name}")
    return entry


def _new_manifest(release_tag: str, patch_zip: Path, protected_tags: set[str],
                  reserved_cold_tags: set[str]) -> dict:
    resources.validate_release_tag(release_tag)
    encoded_tag = quote(release_tag, safe="")
    manifest = {
        "schema": 1,
        "version": APP_VERSION,
        "build": APP_BUILD,
        "release_tag": release_tag,
        "protected_tags": sorted(protected_tags | {release_tag}),
        "published_at": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "commit": current_git_commit(),
        "changelog": DEFAULT_CHANGELOG,
        "raw_base_url": f"https://raw.githubusercontent.com/{GITHUB_REPO}/{encoded_tag}",
        "patch_archive": {
            "url": f"https://github.com/{GITHUB_REPO}/releases/download/{encoded_tag}/VoiceExtractor_patch.zip",
            "sha256": sha256_file(patch_zip),
            "size": patch_zip.stat().st_size,
        },
    }
    if reserved_cold_tags:
        manifest["cold_pack_tags"] = sorted(reserved_cold_tags)
    spec = ROOT / SPEC_NAME
    if spec.is_file():
        manifest["spec_sha256"] = sha256_file(spec)
    return manifest


def _publish(manifest: dict, files: dict, cold: dict | None, output_manifest: Path, dist_manifest: Path) -> dict:
    for name in files:
        resources.validate_launcher_module_path(name)
    used = {meta["pack"] for meta in files.values() if "pack" in meta}
    if cold and used:
        manifest["packs"] = {
            pack_id: {field: cold["packs"][pack_id][field] for field in ("url", "sha256", "size")}
            for pack_id in cold["packs"] if pack_id in used
        }
    manifest["files"] = dict(sorted(files.items()))
    validate_manifest(manifest)
    # The launcher copy is also the default input baseline. Publish it last.
    resources.write_json(manifest, output_manifest, dist_manifest)
    return manifest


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
    cold_packs_path: Path | None = None,
    base_manifest: Path | None = None,
    allow_same_tag: bool = False,
    allow_same_build: bool = False,
) -> dict:
    if not resources_zip.is_file():
        raise FileNotFoundError(resources_zip)
    if not patch_zip.is_file():
        raise FileNotFoundError(patch_zip)
    if not exe_file.is_file():
        raise FileNotFoundError(exe_file)

    sources, existing_output = _release_manifests(output_manifest, base_manifest)
    cold = resources.load_cold_packs(cold_packs_path or ROOT / "scripts/cold_packs.json")
    protected_tags, reserved_cold_tags = _release_tag_history(*sources, cold=cold, release_tag=release_tag)
    if existing_output is not None:
        _check_build(existing_output, allow_same_build=allow_same_build)
    manifest = _new_manifest(release_tag, patch_zip, protected_tags, reserved_cold_tags)
    encoded_tag = quote(release_tag, safe="")
    release_base = f"https://github.com/{GITHUB_REPO}/releases/download/{encoded_tag}"
    runtime_archives = {}
    for profile, zip_path in (("cu118", runtime_cu118_zip), ("cu128", runtime_cu128_zip)):
        if zip_path is None:
            continue
        if not zip_path.is_file():
            raise FileNotFoundError(zip_path)
        if not zipfile.is_zipfile(zip_path):
            raise ValueError(f"运行库压缩包无效：{zip_path}")
        runtime_archives[profile] = {
            "url": f"{release_base}/{quote(zip_path.name, safe='')}",
            "sha256": sha256_file(zip_path),
            "size": zip_path.stat().st_size,
        }
    tracked = git_tracked_set()

    patch_members = _archive_files(patch_zip)
    resource_members = _archive_files(resources_zip, encoded_tag=encoded_tag)
    for name, metadata in patch_members.items():
        if resource_members.get(name) != metadata:
            raise ValueError(f"补丁与完整资源包不一致：{name}，请重新运行打包。")
    files = {}
    for name, (digest, size) in resource_members.items():
        if name in SKIP_MANIFEST_SYNC_FILES:
            continue
        entry = _file_entry(name, digest, size, raw_base=manifest["raw_base_url"], tracked=tracked,
                            cold=cold, in_patch=name in patch_members)
        if (cold and name.startswith("themes/") and "pack" not in entry
                and patch_members.get(name) != (digest, size)):
            raise ValueError(f"补丁缺少新增或已修改的主题资源：{name}，请重新打包。")
        files[name] = entry

    manifest["exe"] = {
        "version": APP_VERSION,
        "build": APP_BUILD,
        "url": f"{release_base}/VoiceExtractor.exe",
        "sha256": sha256_file(exe_file),
        "size": exe_file.stat().st_size,
    }
    manifest["resource_archive"] = {
        "url": f"{release_base}/VoiceExtractor_resources.zip",
        "sha256": sha256_file(resources_zip),
        "size": resources_zip.stat().st_size,
    }
    if existing_output is not None and not allow_same_tag and release_tag in protected_tags:
        if release_tag != existing_output.get("release_tag") or any(
            not isinstance(existing_output.get(key), dict)
            or existing_output[key].get("sha256") != manifest[key]["sha256"]
            for key in ("exe", "resource_archive", "patch_archive")
        ):
            raise ValueError(
                f"既有发布标签 `{release_tag}` 受保护，默认禁止覆盖全量产物。"
                "请通过 `--tag` 指定新发布标签，或显式传入 `--allow-same-tag`。"
            )
    manifest["full_archive"] = manifest["resource_archive"].copy()
    if runtime_archives:
        manifest["runtime_archives"] = runtime_archives
    return _publish(manifest, files, cold, output_manifest, dist_manifest)


def _release_manifests(output_manifest: Path, base_manifest: Path | None) -> tuple[tuple[dict, ...], dict | None]:
    # The selected baseline provides the assets. The published manifest independently protects its history.
    sources = ()
    if base_manifest is not None:
        sources = (resources.read_manifest(base_manifest),)
        if base_manifest.resolve() == output_manifest.resolve():
            return sources, sources[0]
    try:
        published = resources.read_manifest(output_manifest)
    except FileNotFoundError:
        return sources, None
    return (*sources, published), published


def _check_build(*sources: dict, allow_same_build: bool) -> None:
    try:
        min_build = max(int(source["build"]) for source in sources)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("发布清单 build 无效，无法比较构建号。") from exc
    if APP_BUILD < min_build or (APP_BUILD == min_build and not allow_same_build):
        raise ValueError(f"APP_BUILD ({APP_BUILD}) 必须大于基线或已发布的 build ({min_build})，"
                         "请递增构建号。--allow-same-build 只允许同构建号重发，不能降级。")


def _validate_baseline(base: dict, path: Path) -> None:
    if not re.fullmatch(r"[0-9]+", str(base.get("build"))):
        raise ValueError(f"基线清单 build 无效：{path}")
    validate_manifest(base)
    for key in BASE_ASSETS:
        resources.validate_asset(f"基线 {key}", base.get(key))
    exe = base["exe"]
    if (not isinstance(exe.get("version"), str) or not exe["version"].strip()
            or type(exe.get("build")) is not int or not 0 < exe["build"] <= int(base["build"])):
        raise ValueError("基线 exe 的 version 或 build 无效")
    runtimes = base.get("runtime_archives", {})
    if not isinstance(runtimes, dict):
        raise ValueError("基线 runtime_archives 无效")
    for profile, meta in runtimes.items():
        resources.validate_asset(f"基线 runtime_archives.{profile}", meta)


def _extract_release_tag(url: str) -> str | None:
    parts = resources.release_asset_parts(url)
    return parts[0] if parts else None


def _asset_tags(assets: dict) -> set[str]:
    if not isinstance(assets, dict):
        raise ValueError("发布清单的下载资源表必须为 JSON 对象")
    tags = set()
    for name, asset in assets.items():
        if not isinstance(asset, dict) or not isinstance(asset.get("url"), str):
            raise ValueError(f"发布清单的资源地址无效：{name}")
        tag = _extract_release_tag(asset["url"])
        if tag:
            tags.add(tag)
    return tags


def _reserved_cold_tags(*manifests_or_none: dict | None, cold: dict | None = None) -> set[str]:
    reserved = set()
    for source in manifests_or_none:
        if source is not None:
            reserved.update(resources.manifest_tags(source, "cold_pack_tags"))
            reserved.update(_asset_tags(source.get("packs", {})))
    if cold is not None:
        reserved.add(cold["release_tag"])
        reserved.update(_asset_tags(cold["packs"]))
        for url in cold.get("history", {}):
            tag = _extract_release_tag(url)
            if tag:
                reserved.add(tag)
    return reserved


def _release_tag_history(*sources: dict, cold: dict | None, release_tag: str) -> tuple[set[str], set[str]]:
    reserved = _reserved_cold_tags(*sources, cold=cold)
    if release_tag in reserved:
        raise ValueError(
            f"冷分包专用发布标签 `{release_tag}` 禁止用于全量发布或轻热更，即使传入 `--allow-same-tag` 也不能覆盖。"
            "请通过 `--tag` 指定新发布标签。"
        )
    protected = reserved.copy()
    for source in sources:
        protected.update(resources.manifest_tags(source, "protected_tags"))
        if "release_tag" in source:
            resources.validate_release_tag(source["release_tag"])
            protected.add(source["release_tag"])
        # Legacy hotfix manifests still point at the original full release's assets.
        protected.update(_asset_tags({key: source[key] for key in BASE_ASSETS if key in source}))
    return protected, reserved


def _base_spec_digest(base: dict) -> str:
    if "spec_sha256" in base:
        digest = base["spec_sha256"]
        if not isinstance(digest, str) or not resources.SHA256_HEX.fullmatch(digest):
            raise ValueError("基线 spec_sha256 无效")
        return digest
    # Older manifests predate spec_sha256. A shallow checkout may lack this commit.
    commit = str(base.get("commit", ""))
    error = ("无法校验基线 VoiceExtractor.spec（缺少 spec_sha256 且基线提交不可读）；"
             "请补齐完整 Git 历史或确认无外壳变化后显式传入 --allow-entry-change")
    if not re.fullmatch(r"[0-9a-fA-F]{4,64}", commit):
        raise ValueError(error)
    try:
        data = subprocess.check_output(["git", "show", f"{commit}:{SPEC_NAME}"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(error) from exc
    return hashlib.sha256(data).hexdigest()


def _check_patch(patch: dict[str, tuple[str, int]], expected: dict[str, tuple[str, int]]) -> None:
    if patch == expected:
        return
    missing = sorted(expected.keys() - patch.keys())
    extra = sorted(patch.keys() - expected.keys())
    drifted = sorted(name for name in expected.keys() & patch.keys() if patch[name] != expected[name])
    problems = []
    if missing:
        problems.append(f"缺失文件：{', '.join(missing)}")
    if extra:
        problems.append(f"多余或已删除的文件：{', '.join(extra)}")
    if drifted:
        problems.append(f"内容或大小与当前源码不一致的文件：{', '.join(drifted)}")
    raise ValueError(f"轻热更补丁与当前源码不匹配，{'；'.join(problems)}。请重新运行 --patch-only。")


def _check_entry(base: dict, manifest: dict, expected_patch: dict[str, tuple[str, int]],
                 allow_entry_change: bool) -> None:
    if ENTRY_NAME not in expected_patch:
        raise ValueError(f"缺少启动壳入口 {ENTRY_NAME}，请检查源码并重编 EXE。")
    if not allow_entry_change:
        expected_spec = _base_spec_digest(base)
        if expected_patch[ENTRY_NAME][0] != base["files"].get(ENTRY_NAME, {}).get("sha256"):
            raise ValueError(f"启动壳入口 {ENTRY_NAME} 已变动，请运行 scripts/package_release.ps1 重编 EXE。")
        if expected_spec != manifest.get("spec_sha256"):
            raise ValueError(f"启动壳 {SPEC_NAME} 已变动，请运行 scripts/package_release.ps1 重编 EXE。")


def generate_code_hotfix(
    *,
    release_tag: str,
    patch_zip: Path,
    output_manifest: Path,
    dist_manifest: Path,
    base_manifest: Path | None = None,
    cold_packs_path: Path | None = None,
    gpt_root: Path | None = None,
    allow_entry_change: bool = False,
    allow_same_build: bool = False,
    allow_same_tag: bool = False,
) -> dict:
    base_path = base_manifest or ROOT / "launcher/update_manifest.json"
    sources, _ = _release_manifests(output_manifest, base_path)
    base = sources[0]
    _validate_baseline(base, base_path)
    _check_build(*sources, allow_same_build=allow_same_build)

    cold = resources.load_cold_packs(cold_packs_path or ROOT / "scripts/cold_packs.json")
    protected_tags, reserved_cold_tags = _release_tag_history(*sources, cold=cold, release_tag=release_tag)
    entries = resources.collect_hotfix_files(gpt_root, base["files"], cold)
    expected_patch, expected_cold_themes = resources.expected_patch_members(entries, cold)
    manifest = _new_manifest(release_tag, patch_zip, protected_tags, reserved_cold_tags)
    patch = _archive_files(patch_zip)
    _check_patch(patch, expected_patch)
    _check_entry(base, manifest, expected_patch, allow_entry_change)
    unchanged_current_patch = all(
        release_tag == source.get("release_tag") and isinstance(source.get("patch_archive"), dict)
        and manifest["patch_archive"]["sha256"] == source["patch_archive"].get("sha256")
        for source in sources
    )
    if not allow_same_tag and release_tag in protected_tags and not unchanged_current_patch:
        raise ValueError(
            f"既有发布标签 `{release_tag}` 属于受保护的历史、基线或冷包发布标签，默认禁止覆盖补丁内容。"
            f"请通过 `--tag` 指定新发布标签（例如 `v{APP_VERSION}-b{APP_BUILD}`），"
            "或如确需执行同标签原地热更请显式传入 `--allow-same-tag`（并确保先强推标签与补丁、最后上传清单）。"
        )
    for key in (*BASE_ASSETS, "runtime_archives"):
        if key in base:
            manifest[key] = base[key]

    raw_base = manifest["raw_base_url"]
    tracked = git_tracked_set()
    files = {}
    for name, (digest, size) in patch.items():
        files[name] = _file_entry(name, digest, size, raw_base=raw_base, tracked=tracked,
                                  cold=cold, in_patch=True)

    for name, meta in base["files"].items():
        if name.startswith(resources.COLD_PREFIXES):
            if not resources.valid_file_metadata(meta):
                raise ValueError(f"基线冷文件信息无效：{name}")
            files[name] = _file_entry(name, meta["sha256"], meta["size"], raw_base=raw_base,
                                      tracked=tracked, cold=cold, in_patch=False)

    for name, (digest, size) in expected_cold_themes.items():
        files[name] = _file_entry(name, digest, size, raw_base=raw_base, tracked=tracked,
                                  cold=cold, in_patch=False)
    present = {name.casefold() for name in files}
    missing = sorted(name for name in REQUIRED_PROGRAM_FILES if name.casefold() not in present)
    if missing:
        raise ValueError(f"轻热更清单缺少必要运行文件：{', '.join(missing)}。请恢复源码并重新运行 --patch-only。")
    return _publish(manifest, files, cold, output_manifest, dist_manifest)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=f"v{APP_VERSION}", help="GitHub Release tag for asset URLs")
    parser.add_argument("--dist", type=Path, default=ROOT / "dist")
    parser.add_argument("--runtime-cu118-zip", type=Path, help="标准版 CUDA 11.8 运行库 ZIP")
    parser.add_argument("--runtime-cu128-zip", type=Path, help="RTX 50 系 CUDA 12.8 运行库 ZIP")
    parser.add_argument("--code-hotfix", action="store_true", help="仅更新补丁和清单，保留基线 EXE、资源和运行库")
    parser.add_argument("--base-manifest", type=Path, help="热更资产基线或全量发布需额外继承标签历史的清单")
    parser.add_argument("--cold-manifest", type=Path, default=ROOT / "scripts/cold_packs.json")
    parser.add_argument("--allow-entry-change", action="store_true", help="允许启动壳源码变化，仍复用原 EXE")
    parser.add_argument("--allow-same-build", action="store_true", help="允许重新生成同一 build，不允许降级")
    parser.add_argument("--allow-same-tag", action="store_true", help="允许覆盖既有发布标签的产物，冷分包标签除外")
    parser.add_argument("--gpt-root", type=Path)
    args = parser.parse_args(argv)
    dist_dir = args.dist.resolve()
    common = dict(
        release_tag=args.tag,
        patch_zip=dist_dir / "VoiceExtractor_patch.zip",
        output_manifest=ROOT / "launcher" / "update_manifest.json",
        dist_manifest=dist_dir / "update_manifest.json",
        base_manifest=args.base_manifest,
        cold_packs_path=args.cold_manifest,
        allow_same_build=args.allow_same_build,
        allow_same_tag=args.allow_same_tag,
    )
    if args.code_hotfix:
        if args.runtime_cu118_zip or args.runtime_cu128_zip:
            parser.error("轻热更不能替换基线运行库")
        result = generate_code_hotfix(
            **common, gpt_root=args.gpt_root,
            allow_entry_change=args.allow_entry_change,
        )
    else:
        result = generate(
            **common, resources_zip=dist_dir / "VoiceExtractor_resources.zip",
            exe_file=dist_dir / "VoiceExtractor.exe",
            runtime_cu118_zip=args.runtime_cu118_zip, runtime_cu128_zip=args.runtime_cu128_zip,
        )
    packs = ",".join(result.get("packs", {})) or "none"
    print(
        f"Generated update_manifest.json (v{result['version']} build {result['build']}): "
        f"{len(result['files'])} tracked files, patch={result['patch_archive']['size']} bytes, packs={packs}"
    )
    if args.code_hotfix and args.allow_same_tag:
        print(f"同标签原地热更顺序：先推送 commit 并强推标签 {result['release_tag']}，"
              "再上传 VoiceExtractor_patch.zip，最后上传 update_manifest.json。")


if __name__ == "__main__":
    main()
