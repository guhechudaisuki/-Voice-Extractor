# Voice Extractor

根据参考音频，从音频或视频中提取指定说话人的完整讲话，整理为带文本的干净语音数据集。提供 Windows 原生桌面工作台和命令行入口。

> **交流与反馈 QQ 群**：`1137281086`（入群验证答案：**`Voice`**，注意首字母 **`V` 大写**）

## 核心能力

- **纯声学 + 字幕双路协同提取**：纯声学主路与已对齐字幕第二路独立运行并合流，兼顾高召回率与句段完整度；支持 ASS、SSA、SRT、VTT 字幕（仅提供时间轴参考，文本始终由本地语音识别生成）。
- **多模型声纹集成与排除人物**：联合 ERes2NetV2、CAM++、动漫角色/声优 ECAPA、WavLM 与 WeSpeaker，自适应多参考聚类，可添加排除人物参考以降低相近声线误收。
- **物理纯度门控**：自动分离干声（UVR5 HP2），过滤歌声与多人重叠，保护句首句尾完整度；需要人工复核所有人物讲话时，可开启“输出全部单句”。
- **Studio 桌面复核工作台**：内置交互式波形显示、播放指针与鼠标拖拽标记他人混入区间，支持盲听、快捷键（`1`–`6`、`Space`、`R`、`W`/`S`）与防抖文本修订。
- **角色探索与高质量数据集导出**：支持声学质量分级（`Gold`/`Silver`/`Review`）、角色簇探索与参考种子导出、单批次/多批次响度统一总装，以及 GPT-SoVITS `train.list` / `slicer_opt.list` / `metadata.jsonl` 导出。

## 安装与启动

从 [GitHub Releases](https://github.com/guhechudaisuki/-Voice-Extractor/releases) 下载 `VoiceExtractor.exe`，放入长期使用的目录后直接双击启动。环境检查严格限定在 `VoiceExtractor.exe` 所在文件夹内（不扫描外部目录、系统 `PATH` 或注册表），缺失的程序资源、便携 Python 运行时与模型会按需自动下载收纳至同级 `resource/` 文件夹中，保持根目录极致整洁（仅保留 `VoiceExtractor.exe` 与各功能文件夹），整个目录可任意整体移动。

源码启动（需已配置依赖的 Python 环境）：

```powershell
python launcher/app_entry.py
```

```text
VoiceExtractor/
├── VoiceExtractor.exe
├── resource/        程序、运行环境、媒体工具和模型
├── output/          默认提取结果
├── work/            任务中间文件（可在设置中开启完成后自动清理）
└── logs/            运行日志
```

### 本地反馈日志

桌面端和命令行默认在 `logs/feedback/<批次编号>.json` 保存本地反馈，**同一批次只有一个文件**。提取进度、异常、断点续跑和后续复核都更新该文件，无需手动导出，不会自动上传。启动时尚未创建批次的异常单独记录在 `logs/feedback/startup_errors.jsonl`。

反馈包含运行环境、提取参数、按进度估算的阶段耗时、可用的显存峰值、逐句评分和判断、异常分类以及人工标注。`reviews` 按当前句序保存，`original_ordinal` 对应原始判断；无法匹配的剪辑、未标注和跳过的句子不计入已复核数。`summary.coverage` 表示复核覆盖率，不是识别准确率。

反馈不收录音视频、声纹向量、台词、备注、素材名称、文件路径或原始报错文本。需要反馈时请先检查文件，只分享对应批次的 JSON，**不要发送整个 `logs/` 目录**，原始运行日志可能含路径和台词。反馈文件独立于提取结果，任务结束后可自行删除。

## 提取与复核流程

1. 在 **提取工作台** 添加目标人物参考音频（建议选择少配乐、无重叠的纯净片段）与待提取音视频；可选绑定字幕与排除人物参考。
2. 选择导出选项：默认直接合并纯声学与字幕两路已选时间轴；勾选 **双路合流追加声纹检验** 可启用更严格的二次校验；勾选 **输出全部单句** 将额外保存剩余干净单句至 `remaining_audio/` 供人工筛选。
3. 提取完成后点击 **前往复核**，在 **试听与导出** 逐条试听；局部混入他人声音时可直接在波形上拖拽标记污染区间（右键删除）并试听保留段。
4. 按最低质量等级（全部 / `Silver` / `Gold`）导出数据集 ZIP，或使用 **合并多批次数据集** 去重并统一 LUFS 响度。

### 复核快捷键

| 按键 | 操作 |
| --- | --- |
| `1` | 目标匹配 |
| `2` | 整句非目标 |
| `3` | 部分混入他人声音 |
| `4` | 歌声混入 |
| `5` | 多人重叠 |
| `6` | 跳过待查 |
| `Space` / `R` | 播放或停止 / 重播（部分标注时重播保留段） |
| `W` / `↑`、`S` / `↓` | 上一句 / 下一句 |

训练音频始终来自 UVR5 分离后的干声，不做原轨高频回填；局部裁切仅使用人工填写的保留文本或完整覆盖的真实词时间戳，文本未确定时仍保留音频但不写入训练清单。

### 输出文件结构

- `audio/`、`text/`：目标人物 WAV 句段与同名转写文本。
- `remaining_audio/`、`remaining_text/`、`remaining_manifest.json`：开启“输出全部单句”时保存的其余干净单句，须人工标为目标后才进入训练导出。
- `video/`：开启视频片段输出时生成。
- `manifest.json`、`manifest.csv`、`transcript.srt`：时间轴、声纹分、声学质量等级与文本清单。

## 命令行

```powershell
python extract_cli.py `
  --reference reference-a.wav --reference reference-b.wav `
  --target input-01.mp4 --target input-02.wav `
  --subtitle input-01.mp4 input-01.ass `
  --exclude-role other-character.wav `
  --threshold 0.68 --silence-min 0.20 --silence-max 0.85
```

可选参数：`--all-sentences`（追加输出其余单句）、`--branch-validation`（开启合流追加声纹校验）、`--video-segments`（同步输出视频片段）、`--export-sample-rate`（`16000`/`24000`/`32000`/`44100`/`48000`）。

## 构建与资源脚本

```powershell
.\scripts\download_assets.ps1
.\scripts\check_assets.ps1
.\scripts\build_launcher.ps1
```

仓库目录结构（远端仅保留运行与构建所需文件）：

```text
desktop_worker.py    桌面后台提取进程
extract_cli.py       命令行入口
extractor/           纯声学 + 字幕双路提取、聚类与声学处理核心
launcher/            原生桌面 UI、波形复核、数据集导出与安装管理
scripts/             资源检查、打包与安装器构建脚本
vendor/              随源码分发的轻量依赖
```

## 许可

项目源码使用 [MIT License](LICENSE)。第三方代码、预训练模型及输入素材按各自许可使用。
