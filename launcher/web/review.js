/**
 * Voice Extractor Studio — Review & Export Mastering Deck (试听与导出)
 * - 60fps Virtualized Segment List (handles 3000+ clips smoothly)
 * - Speaker Capsule Bar (rename, merge, in-place seed selection & export)
 * - HiDPI WaveformDeck with click-to-seek, master-stem surrounding context expansion (up to ±30s),
 *   draggable boundary handles, one-click reset (0), partial contamination excision & keep-only preview
 * - Full keyboard workflow (Space, W/S/↑/↓, R, 0, 1-6, B, Ctrl+Z) with strict input focus guard
 * - Single-batch Dataset Export & Multi-Batch Corpus Merge Modal
 */

import { WaveformDeck, hasValidKeepSegment, mergeIntervals } from "./waveform.js";

const ROW_HEIGHT = 56;
const OVERSCAN = 6;
const MAX_UNDO = 60;
const PARTIAL_TRANSCRIPT_PLACEHOLDER = "多段以 ;; 分隔，留空自动截取";
const DEFAULT_TRANSCRIPT_PLACEHOLDER = "输入或校对台词";

const DECISIONS = [
  { key: "1", label: "correct", text: "目标", short: "目标" },
  { key: "2", label: "wrong", text: "非目标", short: "非目标" },
  { key: "3", label: "partial", text: "部分混入", short: "部分" },
  { key: "4", label: "singing", text: "歌声", short: "歌声" },
  { key: "5", label: "overlap", text: "重叠", short: "重叠" },
  { key: "6", label: "skip", text: "跳过", short: "跳过" },
];

const DECISION_MAP = Object.fromEntries(DECISIONS.map((d) => [d.label, d]));
const REJECT_LABELS = new Set(["wrong", "singing", "overlap", "skip"]);
const ALL_SPEAKERS_DEFECT_LABELS = new Set(["singing", "overlap", "skip"]);
const ALL_SPEAKERS_DEFECT_DECISIONS = DECISIONS.filter((d) => d.label !== "correct" && d.label !== "wrong");
const REMAINING_SPEAKER_KEY = "__remaining__";
const BATCH_MODE_LABELS = Object.assign(Object.create(null), {
  zero_ref: "无参考",
  multi_target: "多角色",
  target_plus_all: "目标+全发现",
  single: "单角色",
  multi: "多角色",
  discover: "无参考",
  preprocess: "纯分离切句",
  stt_only: "纯台词识别",
  imported: "本地导入",
});

export function initReviewView(container, ctx) {
  const {
    api,
    bus,
    store,
    toast,
    modal,
    escapeHtml,
    basename,
    dirname,
    formatDuration,
    mediaUrl,
    mediaSliceUrl,
    videoSliceUrl,
    waveformUrl,
    updateSettings,
    switchView,
    getSttLanguages,
    openInstallModal,
  } = ctx;

  const INCOMPLETE_BATCH_EDIT_HINT = "该批次尚未完成提取或归档，仅支持只读审听与标注";
  const REGROUP_PENDING_HINT = "多集发现尚未完成全集人物重整，当前仅支持试听预览";

  let pendingSeedSaves = 0;
  let seedQueueHadFailure = false;
  let activeSeedFlush = null;
  let seedOpSeq = 0;
  const seedOpTokens = new Map();
  const seedPendingBaseline = new Map();
  let reviewSaveChain = Promise.resolve(true);
  let pendingReviewSaves = 0;
  let importingFolder = false;
  let mergeModalOpening = false;
  let sttTriggerBusy = false;
  let autoSttSeq = 0;
  let llmCorrectBusy = false;
  let activeLlmCorrectJob = null;
  let activateSyncRaf = 0;
  let activateSyncTimer = null;

  function _clearActivateSync() {
    if (activateSyncRaf) {
      window.cancelAnimationFrame(activateSyncRaf);
      activateSyncRaf = 0;
    }
    if (activateSyncTimer !== null) {
      window.clearTimeout(activateSyncTimer);
      activateSyncTimer = null;
    }
  }

  let allSpkBlurRaf = 0;
  let allSpkBlurTimer = null;

  function _clearAllSpkSelectBlur() {
    if (allSpkBlurRaf) {
      window.cancelAnimationFrame(allSpkBlurRaf);
      allSpkBlurRaf = 0;
    }
    if (allSpkBlurTimer !== null) {
      window.clearTimeout(allSpkBlurTimer);
      allSpkBlurTimer = null;
    }
  }

  function _releaseAllSpkSelectFocus(sel) {
    _clearAllSpkSelectBlur();
    if (sel && document.activeElement === sel) {
      sel.blur();
    }
  }

  function _scheduleAllSpkSelectBlur(sel) {
    _clearAllSpkSelectBlur();
    allSpkBlurTimer = window.setTimeout(() => {
      allSpkBlurTimer = null;
      if (document.activeElement === sel) {
        sel.blur();
      }
    }, 0);
    allSpkBlurRaf = window.requestAnimationFrame(() => {
      allSpkBlurRaf = 0;
      if (document.activeElement === sel) {
        sel.blur();
      }
    });
  }

  const state = {
    batches: [],
    currentBatch: "",
    loadedBatchSummarySig: "",
    detail: null, // { name, path, manifest, reviews, review_path, segments, speakers, cluster_summary, languages }
    reviews: {}, // map of str(ordinal) -> review entry
    seedOverrides: {}, // map of str(ordinal) -> boolean
    activeSpeaker: "", // "" = all speakers, REMAINING_SPEAKER_KEY = unassigned remaining
    filter: "all", // all | unreviewed | correct | rejected | partial | borderline | seeds
    sort: "ordinal", // ordinal | suspicion | score_asc | score_desc | dur_asc
    seedMode: false,
    seedExportBusy: false,
    filterCounts: { all: 0, unreviewed: 0, correct: 0, rejected: 0, partial: 0, borderline: 0, seeds: 0 },
    search: "",
    filteredIndices: [], // array of indices into detail.segments
    currentSegIndex: -1, // index into detail.segments
    undoStack: [], // [{ kind: "review", snapshot: { [ordStr]: prevEntry|undefined }, segIndex } | { kind: "batch_edit", label, prevOrdinal, prevSpeaker, affectedPaths } | { kind: "seeds", prevIsSeed, prevOverrides, segIndex }]
    saving: false,
    saveTimer: null,
    exportBusy: false,
    speed: 1.0,
    markMode: false,
    spanMode: false,
    contextPad: 0.8,
    contextPadCustomized: false,
    activeContextPad: 0.8,
    vScrollRaf: 0,
    selectedSegIndices: new Set(),
    lastAnchorSegIdx: -1,
    hoveredNeighborSegIdx: -1,
    segmentOpBusy: false,
    batchSwitching: false,
    videoPreviewEnabled: true,
    loadedVideoSrc: "",
    videoTimeOffset: 0,
    transcriptDirtyOrd: null,
    transcriptDraftOrd: null,
    transcriptDraftSeq: 0,
    transcriptSavedSeq: 0,
    detailReqSeq: 0,
    reviewDirtySeq: 0,
    reviewSavedSeq: 0,
    reviewSaveSeq: 0,
    seedSaveChain: Promise.resolve(true),
    recentSavedTranscripts: new Map(),
    manualTextVersions: new Map(),
    get pendingManualTextOrds() {
      return this.manualTextVersions;
    },
    recentSttByFile: new Map(),
    mediaVersions: new Map(),
    autoSttTimers: new Map(),
    autoSttRequestDraftSeq: new Map(),
    autoSttPending: new Map(),
    manualEditSeqBySeg: new Map(),
  };

  // ============================================================================
  // Build Static Layout
  // ============================================================================

  container.innerHTML = `
    <div class="review-layout">
      <!-- Top Review Toolbar -->
      <div class="review-toolbar">
        <div class="review-toolbar-left">
          <select class="select select-sm batch-select" id="rev-batch-sel" aria-label="选择批次"></select>
          <button class="btn btn-sm btn-ghost" id="rev-refresh-btn" type="button" title="刷新批次列表与当前批次">刷新</button>
          <button class="btn btn-sm btn-ghost" id="rev-merge-corpus-btn" type="button" title="将多个批次或无参考/多角色说话人响度母带化并合并导出">合并多批次数据集</button>
        </div>
        <div class="review-toolbar-right">
          <span class="pill pill-amber is-hidden" id="rev-incomplete-pill" title="${INCOMPLETE_BATCH_EDIT_HINT}">未完成批次 · 结构编辑已锁定</span>
          <span class="pill mono" id="rev-progress-pill">已复核 0 / 0</span>
          <button class="btn btn-sm btn-ghost" id="rev-trust-main-btn" type="button" title="将未标注的主输出片段一键标为目标">一键信任主输出</button>
          <button class="btn btn-sm btn-ghost" id="rev-llm-correct-btn" type="button" disabled title="使用 LLM 结合对齐字幕批量纠偏台词文本">LLM 字幕纠偏</button>
          <button class="btn btn-sm btn-ghost" id="rev-undo-btn" type="button" disabled title="撤销上一次修改 (Ctrl+Z)">撤销 <span class="kbd">Ctrl+Z</span></button>
          <label class="check-label" title="隐藏声纹分与质量评级以避免主观锚定 (快捷键 B)">
            <input type="checkbox" id="rev-blind-chk" />
            <span>盲听 <span class="kbd">B</span></span>
          </label>
          <label class="check-label" title="打标后自动跳至下一句">
            <input type="checkbox" id="rev-autonext-chk" />
            <span>自动下一句</span>
          </label>
        </div>
      </div>

      <!-- Speaker Capsule Bar (shown when batch has speakers) -->
      <div class="speaker-strip is-hidden" id="rev-speaker-strip">
        <div class="speaker-capsules" id="rev-speaker-capsules"></div>
        <div class="speaker-actions is-hidden" id="rev-speaker-actions">
          <button class="btn btn-xs btn-ghost" id="spk-rename-btn" type="button">重命名</button>
          <button class="btn btn-xs btn-ghost" id="spk-merge-btn" type="button">合并到…</button>
          <button class="btn btn-xs btn-ghost" id="spk-seeds-btn" type="button">导出参考种子</button>
        </div>
      </div>

      <!-- Split Workspace: Left Virtualized Segment List + Right Mastering Deck -->
      <div class="review-workspace">
        <!-- Left Segment List -->
        <aside class="segment-pane">
          <div class="segment-filters">
            <div class="filter-chips" id="rev-filter-chips">
              <button class="filter-chip is-active" data-filter="all" type="button">全部 <span class="filter-chip-count mono" data-fc="all">0</span></button>
              <button class="filter-chip" data-filter="unreviewed" type="button">未审 <span class="filter-chip-count mono" data-fc="unreviewed">0</span></button>
              <button class="filter-chip" data-filter="correct" type="button">目标 <span class="filter-chip-count mono" data-fc="correct">0</span></button>
              <button class="filter-chip" data-filter="rejected" type="button">非目标/剔除 <span class="filter-chip-count mono" data-fc="rejected">0</span></button>
              <button class="filter-chip" data-filter="partial" type="button">部分 <span class="filter-chip-count mono" data-fc="partial">0</span></button>
              <button class="filter-chip" data-filter="borderline" type="button">边界抽检 <span class="filter-chip-count mono" data-fc="borderline">0</span></button>
            </div>
            <div class="segment-search-row">
              <div class="search-box">
                <svg class="search-ico" viewBox="0 0 16 16" fill="none" aria-hidden="true"><circle cx="7" cy="7" r="4.8" stroke="currentColor" stroke-width="1.4"/><path d="M10.8 10.8L14 14" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/></svg>
                <input class="input" id="rev-search-input" type="search" placeholder="搜索台词、说话人、文件名或 #序号…" />
              </div>
              <select class="select select-sm" id="rev-sort-sel" aria-label="列表排序" style="width:104px;flex-shrink:0;">
                <option value="ordinal">默认顺序</option>
                <option value="suspicion">可疑优先</option>
                <option value="score_asc">得分升序</option>
                <option value="score_desc">得分降序</option>
                <option value="dur_asc">时长升序</option>
              </select>
            </div>
          </div>
          <div class="multiselect-bar is-hidden" id="rev-multiselect-bar" role="region" aria-label="多选片段操作">
            <div class="multiselect-info">
              <span class="multiselect-count mono" id="rev-multiselect-count">已选 0 段</span>
              <span class="multiselect-mode-badge" id="rev-multiselect-mode" title="可在「偏好设置」中切换默认合并方式">时间轴跨度</span>
            </div>
            <div class="multiselect-actions">
              <button class="btn btn-xs btn-primary" id="rev-merge-segs-btn" type="button">合并为 1 段</button>
              <button class="btn btn-xs btn-ghost" id="rev-clear-sel-btn" type="button">取消</button>
            </div>
          </div>
          <div class="vlist-viewport" id="rev-vlist-viewport">
            <div class="vlist-spacer" id="rev-vlist-spacer"></div>
          </div>
        </aside>

        <!-- Right Mastering Waveform Deck -->
        <div class="deck-pane">
          <div class="deck-empty" id="rev-deck-empty">
            <div style="font-size:14px;font-weight:600;color:var(--text-secondary);" id="rev-deck-empty-title">暂无可试听片段</div>
            <div style="font-size:12px;" id="rev-deck-empty-sub">请先在左上角选择批次，或直接拖入本地音频文件夹导入。</div>
            <button class="btn btn-sm btn-accent-soft" id="rev-empty-import-btn" type="button" style="margin-top:6px;">导入本地音频目录</button>
          </div>

          <div class="deck-main is-hidden" id="rev-deck-main">
            <!-- Segment Header & Inline Acoustic Telemetry -->
            <div class="deck-header">
              <div class="deck-title-group">
                <span class="deck-ordinal mono" id="deck-ord">#001</span>
                <span class="deck-filename truncate" id="deck-filename">—</span>
                <span class="pill mono" id="deck-dur">0.00s</span>
                <span class="pill is-hidden" id="deck-spk-pill"></span>
              </div>
              <div class="deck-header-right">
                <div class="deck-telemetry mono is-hidden" id="deck-telemetry"></div>
                <label class="check-label video-toggle-chip is-disabled" id="deck-video-toggle-wrap" title="无视频源">
                  <input type="checkbox" id="deck-video-toggle" disabled />
                  <span>视频预览</span>
                </label>
              </div>
            </div>

            <!-- Inline Video Clip Preview (shown when seg.has_video_source === true and video preview enabled) -->
            <div class="deck-video-panel is-hidden" id="deck-video-panel">
              <div class="deck-video-stage" id="deck-video-stage" title="点击视频画面切换播放 / 暂停">
                <video class="deck-video-player" id="deck-video-player" muted playsinline preload="metadata"></video>
              </div>
            </div>

            <!-- Signature HiDPI Mastering Waveform Well -->
            <div class="waveform-shell">
              <div class="waveform-topbar">
                <div class="waveform-topbar-left">
                  <div class="waveform-timecode mono">
                    <span class="tc-cur" id="wave-tc-cur">0.00s</span>
                    <span class="muted"> / </span>
                    <span id="wave-tc-dur">0.00s</span>
                  </div>
                  <div class="context-control is-hidden" id="wave-context-bar">
                    <span class="context-label">上下文</span>
                    <div class="context-stepper" title="前后扩展秒数（可直接输入任意值，范围 0–30s）">
                      <button class="context-step-btn" id="wave-pad-dec" type="button" aria-label="减少上下文秒数" title="减少 0.5s（按住 Shift 减 2s）">−</button>
                      <span class="context-pm mono">±</span>
                      <input class="context-pad-input mono" id="wave-pad-input" type="number" min="0" max="30" step="0.5" value="0.8" aria-label="前后扩展秒数" />
                      <span class="context-unit mono">s</span>
                      <button class="context-step-btn" id="wave-pad-inc" type="button" aria-label="增加上下文秒数" title="增加 0.5s（按住 Shift 加 2s）">+</button>
                    </div>
                    <div class="context-quick-pills" id="wave-context-presets" role="group" aria-label="快捷上下文预设">
                      <button class="context-quick-pill" data-pad="0" type="button" title="仅当前片段">0s</button>
                      <button class="context-quick-pill is-active" data-pad="0.8" type="button" title="前后扩展 ±0.8s">0.8s</button>
                      <button class="context-quick-pill" data-pad="3" type="button" title="前后扩展 ±3.0s">3s</button>
                    </div>
                  </div>
                  <span class="context-unavail-tag is-hidden" id="wave-context-unavail"></span>
                </div>
                <div class="waveform-topbar-right">
                  <span class="boundary-status mono" id="wave-boundary-label">边界: 原始 ±0.00s</span>
                </div>
              </div>
              <div class="waveform-stage">
                <canvas class="waveform-canvas" id="wave-canvas"></canvas>
                <div class="waveform-loading is-hidden" id="wave-loading">正在解析音频波形…</div>
              </div>
              <div class="waveform-hintbar">
                <div class="interval-tags" id="wave-interval-tags">
                  <span class="muted">未标记污染区间</span>
                </div>
                <div class="waveform-hintbar-right">
                  <span class="mono muted" id="wave-sr-info"></span>
                </div>
              </div>
            </div>

            <!-- Span Selection Action Bar -->
            <div class="wave-span-bar is-hidden" id="wave-span-bar" role="region" aria-label="圈选区间操作">
              <div class="wave-span-info mono" id="wave-span-info">选区 0.00s ~ 0.00s（0.00s）</div>
              <div class="wave-span-actions">
                <button class="btn btn-xs btn-ghost" id="btn-span-play" type="button">试听选区</button>
                <button class="btn btn-xs btn-primary" id="btn-span-create" type="button">+ 收录到当前角色</button>
                <button class="btn btn-xs btn-danger" id="btn-span-excise" type="button">剪除选区</button>
                <button class="btn btn-xs btn-ghost" id="btn-span-cancel" type="button">取消</button>
              </div>
            </div>

            <!-- Precision Transport Controls -->
            <div class="transport-bar">
              <div class="transport-group">
                <button class="btn btn-sm" id="tp-prev" type="button" title="上一句 (W / ↑)">上一句 <span class="kbd">W</span></button>
                <button class="btn btn-primary" id="tp-play" type="button" title="播放 / 暂停 (Space)">播放 <span class="kbd" style="color:var(--accent-ink);background:rgba(0,0,0,0.12);border-color:rgba(0,0,0,0.2);">Space</span></button>
                <button class="btn btn-sm" id="tp-replay" type="button" title="重播当前片段或保留段 (R)">重播 <span class="kbd">R</span></button>
                <button class="btn btn-sm" id="tp-next" type="button" title="下一句 (S / ↓)">下一句 <span class="kbd">S</span></button>
              </div>
              <div class="transport-group">
                <div class="speed-pills" id="tp-speed-pills" role="group" aria-label="播放倍速">
                  <button class="speed-pill" data-speed="0.75" type="button">0.75x</button>
                  <button class="speed-pill is-active" data-speed="1" type="button">1.0x</button>
                  <button class="speed-pill" data-speed="1.25" type="button">1.25x</button>
                  <button class="speed-pill" data-speed="1.5" type="button">1.5x</button>
                </div>
                <button class="btn btn-sm btn-ghost" id="tp-keep-play" type="button" disabled title="自动跳过红色污染区间试听保留段">仅听保留段</button>
                <button class="btn btn-sm btn-ghost tool-toggle" id="tp-mark-mode" type="button" title="开启后在波形上任意位置直接拖拽画红区">标记混入</button>
                <button class="btn btn-sm btn-ghost" id="tp-span-mode" type="button" title="左键拖选区间以补录新句或剪除片段（也可直接按住鼠标右键拖选）">圈选区间</button>
                <button class="btn btn-sm btn-ghost split-seg-btn" id="tp-split-seg" type="button" title="按当前播放头位置切分为 2 段（距左右边界至少 0.15 秒）">切分为 2 段</button>
                <button class="btn btn-sm btn-ghost reset-bounds-btn" id="tp-reset-bounds" type="button" disabled title="一键重置左右边界回到原始切割位置 (快捷键 0)">重置边界 <span class="kbd">0</span></button>
                <button class="btn btn-sm btn-ghost" id="tp-clear-partial" type="button" disabled>清除混入</button>
              </div>
            </div>

            <!-- Transcript Editor -->
            <div class="transcript-box">
              <div class="transcript-head">
                <div class="transcript-head-left">
                  <span id="rev-text-label">识别台词</span>
                  <span class="pill mono seg-lang-pill is-hidden" id="rev-lang-pill"></span>
                  <span class="transcript-partial-hint is-hidden" id="rev-partial-full-hint"></span>
                </div>
                <div class="transcript-head-right">
                  <span class="save-indicator" id="rev-save-status">就绪</span>
                  <button class="btn btn-xs btn-ghost is-hidden" id="rev-run-stt-btn" type="button"></button>
                </div>
              </div>
              <textarea class="textarea transcript-input" id="rev-transcript" rows="2" placeholder="输入或校对台词"></textarea>
            </div>

            <!-- 6 Tactile Decision Hotkey Cards -->
            <div class="decision-grid" id="rev-decision-grid">
              ${DECISIONS.map(
                (d) => `
                <button class="decision-pad" data-label="${d.label}" type="button">
                  <div class="decision-pad-top">
                    <span class="kbd">${d.key}</span>
                    <span class="decision-pad-dot" aria-hidden="true"></span>
                  </div>
                  <div class="decision-pad-label">${d.text}</div>
                </button>`
              ).join("")}
            </div>
          </div>

          <!-- Compact Dataset Export Footer -->
          <div class="export-footer" id="rev-export-footer">
            <div class="export-panel" id="normal-export-panel">
              <div class="export-row">
                <label class="export-field">
                  <span>角色名</span>
                  <input class="input input-sm" id="exp-speaker" type="text" value="target" style="width:108px;" />
                </label>
                <label class="export-field">
                  <span>语种</span>
                  <select class="select select-sm mono" id="exp-lang">
                    <option value="JA">JA</option>
                    <option value="ZH">ZH</option>
                    <option value="EN">EN</option>
                    <option value="KO">KO</option>
                    <option value="YUE">YUE</option>
                    <option value="auto">auto</option>
                  </select>
                </label>
                <label class="export-field">
                  <span>格式</span>
                  <select class="select select-sm" id="exp-format">
                    <option value="standard">标准结构</option>
                    <option value="gpt_sovits">GPT-SoVITS</option>
                    <option value="cosyvoice2">CosyVoice2</option>
                    <option value="fish_speech">Fish-Speech</option>
                    <option value="f5_tts">F5-TTS</option>
                    <option value="rvc">RVC</option>
                    <option value="cleaned_srt">含清洗 SRT</option>
                  </select>
                </label>
                <label class="export-field">
                  <span>输出</span>
                  <select class="select select-sm" id="exp-mode">
                    <option value="zip">ZIP 压缩包</option>
                    <option value="folder">文件夹直出</option>
                  </select>
                </label>
                <label class="export-field">
                  <span>质量</span>
                  <select class="select select-sm" id="exp-quality">
                    <option value="全部质量">全部质量</option>
                    <option value="Gold">仅 Gold</option>
                    <option value="Silver">Silver 及以上</option>
                  </select>
                </label>
                <label class="export-field">
                  <span>淡入淡出</span>
                  <select class="select select-sm mono" id="exp-fade-ms">
                    <option value="0">0ms</option>
                    <option value="30" selected>30ms</option>
                    <option value="50">50ms</option>
                    <option value="80">80ms</option>
                  </select>
                </label>
                <label class="export-field">
                  <span>首尾留白</span>
                  <select class="select select-sm mono" id="exp-pad-ms">
                    <option value="0">0ms</option>
                    <option value="50" selected>50ms</option>
                    <option value="100">100ms</option>
                    <option value="150">150ms</option>
                  </select>
                </label>
              </div>
              <div class="export-row" style="justify-content:space-between;">
                <div class="export-row">
                  <label class="check-label"><input type="checkbox" id="exp-cond-dur" /><span>3–10s 智能切拼</span></label>
                  <label class="check-label"><input type="checkbox" id="exp-gpt-list" checked /><span>附带 train.list</span></label>
                  <label class="check-label is-disabled" id="exp-video-clips-wrap" title="当前批次均为纯音频输入，无视频源可导出"><input type="checkbox" id="exp-video-clips" disabled /><span>同步导出视频</span></label>
                  <label class="check-label is-hidden" id="exp-only-spk-wrap"><input type="checkbox" id="exp-only-spk" checked /><span>仅导出当前人物</span></label>
                </div>
                <div class="export-row">
                  <button class="btn btn-sm btn-ghost" id="exp-save-review-btn" type="button" title="立即保存当前审听标注 (Ctrl+S)">保存标注</button>
                  <button class="btn btn-sm btn-ghost" id="exp-open-dir-btn" type="button">打开标注目录</button>
                  <button class="btn btn-sm btn-primary" id="exp-run-btn" type="button">导出数据集</button>
                </div>
              </div>
            </div>
            <div class="export-row seed-export-row is-hidden" id="seed-export-panel">
              <div class="export-row">
                <label class="export-field">
                  <span>角色名</span>
                  <input class="input input-sm" id="seed-exp-name" type="text" style="width:128px;" />
                </label>
                <span class="pill mono" id="seed-exp-stat">已选 0 句 · 0.0s</span>
                <button class="btn btn-xs btn-ghost" id="seed-reset-auto-btn" type="button">恢复推荐</button>
              </div>
              <div class="export-row">
                <button class="btn btn-sm btn-ghost" id="seed-cancel-btn" type="button">返回审听</button>
                <button class="btn btn-primary" id="seed-run-export-btn" type="button">导出种子</button>
              </div>
            </div>
            <div class="export-progress-strip is-hidden" id="exp-progress-strip">
              <div class="progress-track" style="flex:1;"><div class="progress-fill" id="exp-progress-fill"></div></div>
              <span class="mono muted" id="exp-progress-msg" style="font-size:11.5px;">准备中…</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  `;

  // ============================================================================
  // Instantiate WaveformDeck
  // ============================================================================

  const deck = new WaveformDeck(
    container.querySelector("#wave-canvas"),
    container.querySelector("#wave-loading"),
    {
      getMediaUrl: (p) => {
        const base = mediaUrl(p);
        const ver = state.mediaVersions.get(p);
        return ver ? `${base}&v=${ver}` : base;
      },
      getMediaSliceUrl: (p, start, end) =>
        typeof mediaSliceUrl === "function" ? mediaSliceUrl(p, start, end) : mediaUrl(p),
      fetchPeaks: (p, bins, start, end) => api.get(waveformUrl(p, bins, start, end)),
      onTimeUpdate: (cur, activeDur, meta) => {
        const curEl = container.querySelector("#wave-tc-cur");
        const durEl = container.querySelector("#wave-tc-dur");
        if (curEl) curEl.textContent = `${Number(cur || 0).toFixed(2)}s`;
        if (durEl) {
          const coreDur = Number(meta?.coreDuration ?? deck.duration ?? 0);
          const effDur = Number(activeDur || 0);
          if (coreDur > 0 && Math.abs(effDur - coreDur) > 0.01) {
            durEl.textContent = `${effDur.toFixed(2)}s (原 ${coreDur.toFixed(2)}s)`;
          } else {
            durEl.textContent = `${(coreDur > 0 ? coreDur : effDur).toFixed(2)}s`;
          }
        }
        _syncVideoTime(cur);
      },
      onMetaLoaded: ({ sampleRate, channels }) => {
        const srEl = container.querySelector("#wave-sr-info");
        if (srEl) {
          srEl.textContent = sampleRate > 0 ? `${sampleRate} Hz${channels ? ` · ${channels}ch` : ""}` : "";
        }
        _updateBoundaryReadout(deck.leftDelta, deck.rightDelta);
      },
      onPlayStateChange: (playing) => {
        const btn = container.querySelector("#tp-play");
        if (btn) {
          btn.innerHTML = playing
            ? `暂停 <span class="kbd" style="color:var(--accent-ink);background:rgba(0,0,0,0.12);border-color:rgba(0,0,0,0.2);">Space</span>`
            : `播放 <span class="kbd" style="color:var(--accent-ink);background:rgba(0,0,0,0.12);border-color:rgba(0,0,0,0.2);">Space</span>`;
        }
        _syncVideoPlayState(playing);
      },
      onSeek: (targetSec) => _syncVideoSeek(targetSec),
      onNeighborHover: (neighbor) => _handleNeighborHover(neighbor),
      onNeighborContextMenu: (neighbor, pos) => _openWaveCtxMenu(neighbor, pos),
      onSpanSelectChange: () => _renderSpanBar(),
      onBoundaryPreview: (leftDelta, rightDelta) => {
        _updateBoundaryReadout(leftDelta, rightDelta);
        if (Array.isArray(deck.spanSelect)) _renderSpanBar();
      },
      onBoundaryChange: (leftDelta, rightDelta) => _handleBoundaryChange(leftDelta, rightDelta),
      onIntervalsChange: (intervals) => _handleIntervalsChange(intervals),
      onError: (msg) => toast.warn(msg),
    }
  );

  // ============================================================================
  // Data Helpers & Persistence
  // ============================================================================

  function _seg(idx = state.currentSegIndex) {
    if (!state.detail || idx < 0 || idx >= state.detail.segments.length) return null;
    return state.detail.segments[idx];
  }

  function _rev(seg) {
    if (!seg) return null;
    return state.reviews[String(seg.ordinal)] || null;
  }

  function _batchSpeakers() {
    return (state.detail?.speakers || []).filter((s) => s && s.speaker_label);
  }

  function _isMinorSpeakerLabel(label, kind = "") {
    return (
      !label ||
      label === "_minor_speakers" ||
      label === REMAINING_SPEAKER_KEY ||
      kind === "minor" ||
      kind === "remaining"
    );
  }

  function _isRemainingSegment(seg) {
    return Boolean(
      seg &&
        !String(seg.speaker_label || "").trim() &&
        (seg.view === "remaining" || seg.speaker_kind === "remaining")
    );
  }

  function _remainingSegments(segs = state.detail?.segments) {
    return (Array.isArray(segs) ? segs : []).filter(_isRemainingSegment);
  }

  function _isRemainingSpeakerActive(speaker = state.activeSpeaker) {
    return speaker === REMAINING_SPEAKER_KEY;
  }

  function _isNonSeedableSpeaker(speaker) {
    return !speaker || speaker === "_minor_speakers" || speaker === REMAINING_SPEAKER_KEY;
  }

  function _segMatchesActiveSpeaker(seg, activeSpeaker = state.activeSpeaker) {
    if (!activeSpeaker) return true;
    if (activeSpeaker === REMAINING_SPEAKER_KEY) return _isRemainingSegment(seg);
    return seg.speaker_label === activeSpeaker;
  }

  function _isValidActiveSpeaker(speaker, detail = state.detail) {
    if (!speaker) return false;
    const speakers = (detail?.speakers || []).filter((s) => s && s.speaker_label);
    if (speaker === REMAINING_SPEAKER_KEY) {
      return speakers.length > 0 && _remainingSegments(detail?.segments).length > 0;
    }
    return speakers.some((s) => s.speaker_label === speaker);
  }

  function _concreteSpeakers() {
    return _batchSpeakers().filter((s) => !_isMinorSpeakerLabel(s.speaker_label, s.kind));
  }

  function _isAllSpeakersView() {
    return _batchSpeakers().length > 0 && state.activeSpeaker === "";
  }

  function _isSpeakerAttributionView() {
    return (
      _batchSpeakers().length > 0 &&
      (state.activeSpeaker === "" || state.activeSpeaker === REMAINING_SPEAKER_KEY)
    );
  }

  function _hasConcreteSpeakerAttribution(seg, rev = _rev(seg)) {
    return Boolean(
      seg &&
        !_isMinorSpeakerLabel(seg.speaker_label, seg.speaker_kind) &&
        rev?.label !== "wrong" &&
        String(seg.speaker_label || "").trim()
    );
  }

  function _confirmedSpeakerInAllView(seg, rev = _rev(seg)) {
    if (seg && rev?.label === "correct" && !_isMinorSpeakerLabel(seg.speaker_label, seg.speaker_kind)) {
      return String(seg.speaker_label).trim();
    }
    return "";
  }

  function _attributedActiveSpeakerInAllView(seg, rev = _rev(seg)) {
    if ((rev?.label === "correct" || rev?.label === "partial") && _hasConcreteSpeakerAttribution(seg, rev)) {
      return String(seg.speaker_label).trim();
    }
    return "";
  }

  function _hasDraftPayload(entry) {
    if (!entry || typeof entry !== "object") return false;
    if (entry.label) return true;
    if (entry.boundary_adjust && typeof entry.boundary_adjust === "object") {
      const l = Math.abs(Number(entry.boundary_adjust.left_delta) || 0);
      const r = Math.abs(Number(entry.boundary_adjust.right_delta) || 0);
      if (l > 1e-4 || r > 1e-4) return true;
    }
    if (entry.revised_text !== undefined && entry.revised_text !== null && String(entry.revised_text) !== "") {
      return true;
    }
    if (entry.notes !== undefined && entry.notes !== null && String(entry.notes).trim() !== "") {
      return true;
    }
    return false;
  }

  function _padOrd(ord) {
    return String(ord).padStart(3, "0");
  }

  function _isInteractionLocked() {
    return Boolean(state.segmentOpBusy || state.batchSwitching);
  }

  function _isRegroupPending() {
    return Boolean(state.detail && state.detail.regroup_pending === true);
  }

  function _isBatchStructureEditable() {
    return Boolean(state.detail && state.detail.batch_completed !== false && !_isRegroupPending());
  }

  function _structEditLockHint() {
    return _isRegroupPending() ? REGROUP_PENDING_HINT : INCOMPLETE_BATCH_EDIT_HINT;
  }

  function _markReviewDirty() {
    state.reviewDirtySeq += 1;
    return state.reviewDirtySeq;
  }

  function _markManualTextDirty(ord, dirtySeq = state.reviewDirtySeq) {
    const ordNum = Number(ord);
    if (!Number.isFinite(ordNum)) return;
    const prev = state.manualTextVersions.get(ordNum) || 0;
    if (dirtySeq >= prev) {
      state.manualTextVersions.set(ordNum, dirtySeq);
    }
  }

  function _isReviewDirty() {
    return state.reviewDirtySeq > state.reviewSavedSeq || state.manualTextVersions.size > 0;
  }

  function _segSeedAudioFile(seg) {
    if (!seg || typeof seg !== "object") return "";
    return String(seg.relative || seg.row?.audio_file || seg.filename || seg.audio_file || "").replace(/\\/g, "/");
  }

  function _resetSeedSaveTracking() {
    seedQueueHadFailure = false;
    activeSeedFlush = null;
    seedOpTokens.clear();
    seedPendingBaseline.clear();
  }

  function flushSeedSaves() {
    if (activeSeedFlush) {
      return activeSeedFlush;
    }
    if (pendingSeedSaves === 0 && !seedQueueHadFailure) {
      return Promise.resolve(true);
    }
    const run = (async () => {
      try {
        if (pendingSeedSaves > 0) {
          while (pendingSeedSaves > 0) {
            await state.seedSaveChain.catch(() => false);
          }
        } else {
          await Promise.resolve();
        }
        const ok = !seedQueueHadFailure;
        seedQueueHadFailure = false;
        return ok;
      } finally {
        if (activeSeedFlush === run) {
          activeSeedFlush = null;
        }
      }
    })();
    activeSeedFlush = run;
    return run;
  }

  function _buildSeedPayload(overrides, segByOrd) {
    const payload = { seed_overrides: overrides };
    const keys = Object.keys(overrides || {});
    if (keys.length === 1) {
      const seg = segByOrd?.get(Number(keys[0]));
      const audioFile = _segSeedAudioFile(seg);
      if (audioFile) payload.audio_file = audioFile;
    }
    return payload;
  }

  function _enqueueSeedSave({
    batchName,
    overrides,
    nextStates,
    baselineSnapshots,
    segByOrd,
    errorPrefix = "保存选种状态失败",
    onRollbackUndo = null,
  }) {
    const opToken = ++seedOpSeq;
    for (const [ordKey, snap] of Object.entries(baselineSnapshots || {})) {
      if (!seedPendingBaseline.has(ordKey)) {
        seedPendingBaseline.set(ordKey, snap);
      }
      seedOpTokens.set(ordKey, opToken);
    }
    const payload = _buildSeedPayload(overrides, segByOrd);
    pendingSeedSaves += 1;
    const next = state.seedSaveChain
      .catch(() => false)
      .then(async () => {
        try {
          await api.post(`/api/batches/${encodeURIComponent(batchName)}/seeds`, payload);
          if (state.currentBatch === batchName) {
            for (const [ordKey, nextSt] of Object.entries(nextStates || {})) {
              if (seedOpTokens.get(ordKey) === opToken) {
                seedOpTokens.delete(ordKey);
                seedPendingBaseline.delete(ordKey);
              } else if (seedPendingBaseline.has(ordKey)) {
                seedPendingBaseline.set(ordKey, nextSt);
              }
            }
          }
          return true;
        } catch (err) {
          if (state.currentBatch === batchName && state.detail) {
            const liveByOrd = new Map();
            for (const s of state.detail.segments || []) {
              if (s && s.ordinal != null && !liveByOrd.has(Number(s.ordinal))) {
                liveByOrd.set(Number(s.ordinal), s);
              }
            }
            let rolledBack = false;
            for (const ordKey of Object.keys(baselineSnapshots || {})) {
              if (seedOpTokens.get(ordKey) === opToken) {
                const base = seedPendingBaseline.get(ordKey) || baselineSnapshots[ordKey];
                seedOpTokens.delete(ordKey);
                seedPendingBaseline.delete(ordKey);
                const liveSeg = liveByOrd.get(Number(ordKey));
                if (liveSeg && base) {
                  liveSeg.is_seed = Boolean(base.isSeed);
                }
                if (base && base.hadOverride) {
                  state.seedOverrides[ordKey] = Boolean(base.override);
                } else {
                  delete state.seedOverrides[ordKey];
                }
                rolledBack = true;
              }
            }
            if (rolledBack) {
              onRollbackUndo?.();
              _syncUndoButton();
              _rebuildFiltered(true);
              _syncSelectionToFiltered({ autoPlay: false });
              _updateSeedStats();
            }
          }
          seedQueueHadFailure = true;
          toast.error(`${errorPrefix}：${err.message}`);
          return false;
        } finally {
          pendingSeedSaves = Math.max(0, pendingSeedSaves - 1);
        }
      });
    state.seedSaveChain = next;
    return next;
  }

  function _syncSpeakerActionButtons() {
    const locked = _isInteractionLocked();
    const regroupPending = _isRegroupPending();
    const structEditable = _isBatchStructureEditable();
    const lockHint = _structEditLockHint();
    const renameBtn = container.querySelector("#spk-rename-btn");
    const mergeBtn = container.querySelector("#spk-merge-btn");
    const seedsBtn = container.querySelector("#spk-seeds-btn");
    const isMinorActive = state.activeSpeaker === "_minor_speakers";
    const isRemainingActive = state.activeSpeaker === REMAINING_SPEAKER_KEY;
    if (renameBtn) {
      renameBtn.disabled = locked || !structEditable || isMinorActive || isRemainingActive;
      renameBtn.title = !structEditable && state.detail ? lockHint : "重命名当前人物";
    }
    if (mergeBtn) {
      mergeBtn.disabled = locked || !structEditable || isRemainingActive;
      mergeBtn.title = !structEditable && state.detail ? lockHint : "将当前人物合并到其他人物";
    }
    if (seedsBtn) {
      seedsBtn.disabled = locked || regroupPending || isRemainingActive;
      seedsBtn.title = regroupPending ? REGROUP_PENDING_HINT : "";
    }
  }

  function _syncSegmentOpButtons() {
    const locked = _isInteractionLocked();
    const regroupPending = _isRegroupPending();
    const structEditable = _isBatchStructureEditable();
    const structHint = _structEditLockHint();
    deck.setInteractionLocked(locked);
    const incompletePill = container.querySelector("#rev-incomplete-pill");
    if (incompletePill) {
      const showIncomplete = Boolean(state.detail && (regroupPending || state.detail.batch_completed === false));
      incompletePill.classList.toggle("is-hidden", !showIncomplete);
      incompletePill.textContent = regroupPending ? "重整待完成 · 仅试听预览" : "未完成批次 · 结构编辑已锁定";
      incompletePill.title = structHint;
    }
    const curSeg = _seg();
    const curRev = _rev(curSeg);
    const adj = curRev?.boundary_adjust && typeof curRev.boundary_adjust === "object" ? curRev.boundary_adjust : null;
    const hasBounds = Boolean(
      curSeg &&
        ((adj && (Math.abs(Number(adj.left_delta || 0)) > 1e-4 || Math.abs(Number(adj.right_delta || 0)) > 1e-4)) ||
          Math.abs(deck.leftDelta || 0) > 1e-4 ||
          Math.abs(deck.rightDelta || 0) > 1e-4)
    );
    const hasPartial = Boolean(curSeg && curRev?.label === "partial" && _getIntervals(curRev).length > 0);

    const batchSel = container.querySelector("#rev-batch-sel");
    if (batchSel) batchSel.disabled = locked;
    const refreshBtn = container.querySelector("#rev-refresh-btn");
    if (refreshBtn) refreshBtn.disabled = locked;
    const prevBtn = container.querySelector("#tp-prev");
    if (prevBtn) prevBtn.disabled = locked;
    const nextBtn = container.querySelector("#tp-next");
    if (nextBtn) nextBtn.disabled = locked;
    const markBtn = container.querySelector("#tp-mark-mode");
    if (markBtn) {
      markBtn.disabled = locked || regroupPending;
      markBtn.title = regroupPending ? REGROUP_PENDING_HINT : "";
    }
    const spanBtn = container.querySelector("#tp-span-mode");
    if (spanBtn) spanBtn.disabled = locked;
    const resetBoundsBtn = container.querySelector("#tp-reset-bounds");
    if (resetBoundsBtn) {
      resetBoundsBtn.disabled = locked || regroupPending || !hasBounds;
      resetBoundsBtn.title = regroupPending ? REGROUP_PENDING_HINT : "";
    }
    const clearPartialBtn = container.querySelector("#tp-clear-partial");
    if (clearPartialBtn) {
      clearPartialBtn.disabled = locked || regroupPending || !hasPartial;
      clearPartialBtn.title = regroupPending ? REGROUP_PENDING_HINT : "";
    }

    const splitBtn = container.querySelector("#tp-split-seg");
    if (splitBtn) {
      splitBtn.disabled = locked || !curSeg || !structEditable;
      splitBtn.title =
        !structEditable && state.detail
          ? structHint
          : "按当前播放头位置切分为 2 段（距左右边界至少 0.15 秒）";
    }
    const mergeBtn = container.querySelector("#rev-merge-segs-btn");
    if (mergeBtn) {
      mergeBtn.disabled = locked || !structEditable || state.selectedSegIndices.size < 2;
      mergeBtn.title = !structEditable && state.detail ? structHint : "";
    }
    const allSpkSel = container.querySelector("#rev-allspk-select");
    if (allSpkSel) {
      const hasSelectable = _concreteSpeakers().length > 0 || _hasConcreteSpeakerAttribution(curSeg);
      allSpkSel.disabled = locked || !structEditable || !hasSelectable;
      allSpkSel.title = !structEditable && state.detail ? structHint : "";
    }
    container
      .querySelectorAll("#rev-decision-grid button[data-label], #rev-decision-grid button[data-seed-action], #rev-decision-grid button[data-allspk-confirm]")
      .forEach((btn) => {
        btn.disabled = locked || regroupPending;
        if (regroupPending) btn.title = REGROUP_PENDING_HINT;
      });
    container.querySelectorAll("#rev-decision-grid button[data-allspk-pick]").forEach((btn) => {
      btn.disabled = locked || !structEditable;
      btn.title = !structEditable && state.detail ? structHint : "按 2 或点击展开人物下拉框";
    });
    const transcriptEl = container.querySelector("#rev-transcript");
    if (transcriptEl) {
      transcriptEl.readOnly = locked || regroupPending;
      transcriptEl.title = regroupPending ? REGROUP_PENDING_HINT : "";
      transcriptEl.setAttribute("aria-busy", locked ? "true" : "false");
    }
    const saveReviewBtn = container.querySelector("#exp-save-review-btn");
    if (saveReviewBtn) {
      saveReviewBtn.disabled = locked || regroupPending || !state.currentBatch;
      saveReviewBtn.title = regroupPending ? REGROUP_PENDING_HINT : "立即保存当前审听标注 (Ctrl+S)";
    }
    const expRunBtn = container.querySelector("#exp-run-btn");
    if (expRunBtn) {
      expRunBtn.disabled = state.exportBusy || regroupPending;
      expRunBtn.title = regroupPending ? REGROUP_PENDING_HINT : "";
    }
    const seedResetBtn = container.querySelector("#seed-reset-auto-btn");
    if (seedResetBtn) {
      seedResetBtn.disabled = locked || regroupPending;
      seedResetBtn.title = regroupPending ? REGROUP_PENDING_HINT : "";
    }
    const seedExportBtn = container.querySelector("#seed-run-export-btn");
    if (seedExportBtn) {
      seedExportBtn.disabled = state.seedExportBusy || locked || regroupPending;
      seedExportBtn.title = regroupPending ? REGROUP_PENDING_HINT : "";
    }
    _syncSpeakerActionButtons();
    _syncUndoButton();
    _syncLlmCorrectButton();
    _syncTrustMainButton();
    _syncSttButton();
    _renderSpanBar();
  }

  function _clearMultiSelection({ render = true } = {}) {
    if (state.selectedSegIndices.size === 0) return;
    state.selectedSegIndices.clear();
    _renderMultiSelectBar();
    if (render) _renderVirtualRows();
  }

  function _renderMultiSelectBar() {
    const bar = container.querySelector("#rev-multiselect-bar");
    if (!bar) return;
    const count = state.selectedSegIndices.size;
    bar.classList.toggle("is-hidden", count < 2);
    const countEl = container.querySelector("#rev-multiselect-count");
    if (countEl) countEl.textContent = `已选 ${count} 段`;
    const modeEl = container.querySelector("#rev-multiselect-mode");
    if (modeEl) {
      const mergeMode = store.settings.merge_audio_mode === "concat" ? "concat" : "timeline";
      modeEl.textContent = mergeMode === "concat" ? "直接拼接" : "时间轴跨度";
    }
    _syncSegmentOpButtons();
  }

  function _getVideoEl() {
    return container.querySelector("#deck-video-player");
  }

  function _clearVideoPlayer(videoEl = _getVideoEl()) {
    const hadLoaded = Boolean(state.loadedVideoSrc);
    state.loadedVideoSrc = "";
    state.videoTimeOffset = 0;
    if (!videoEl) return;
    videoEl.pause();
    if (hadLoaded || videoEl.hasAttribute("src")) {
      videoEl.removeAttribute("src");
      videoEl.load();
    }
  }

  function _videoTargetTime(curSec) {
    return Number(curSec || 0) - (Number(state.videoTimeOffset) || 0);
  }

  function _syncVideoSource(seg) {
    const wrapEl = container.querySelector("#deck-video-toggle-wrap");
    const chkEl = container.querySelector("#deck-video-toggle");
    const panelEl = container.querySelector("#deck-video-panel");
    const videoEl = _getVideoEl();
    const hasVideo = Boolean(seg && seg.has_video_source === true && String(seg.video_path || "").trim());
    const showVideo = Boolean(hasVideo && state.videoPreviewEnabled);

    if (chkEl) {
      chkEl.disabled = !hasVideo;
      chkEl.checked = showVideo;
    }
    if (wrapEl) {
      wrapEl.classList.toggle("is-disabled", !hasVideo);
      wrapEl.classList.toggle("is-active", showVideo);
      wrapEl.title = hasVideo ? "切换视频预览" : "无视频源";
    }
    if (panelEl) {
      panelEl.classList.toggle("is-hidden", !showVideo);
    }

    if (!showVideo) {
      _clearVideoPlayer(videoEl);
      return;
    }
    if (!videoEl) return;

    const adj = _rev(seg)?.boundary_adjust;
    const leftDelta = adj && typeof adj === "object" ? Number(adj.left_delta || 0) : 0;
    const rightDelta = adj && typeof adj === "object" ? Number(adj.right_delta || 0) : 0;

    let nextSrc = "";
    let nextOffset = 0;
    if (seg.video_is_clip) {
      nextSrc = mediaUrl(seg.video_path);
      nextOffset = 0;
    } else {
      const baseStart = Number(seg.video_start || 0);
      const baseEnd = Number(seg.video_end || 0);
      const vStart = Math.max(0, baseStart + leftDelta);
      const vEnd = Math.max(vStart + 0.15, baseEnd + rightDelta);
      nextSrc =
        typeof videoSliceUrl === "function"
          ? videoSliceUrl(seg.video_path, vStart, vEnd)
          : mediaUrl(seg.video_path);
      nextOffset = vStart - baseStart;
    }

    state.videoTimeOffset = nextOffset;
    if (nextSrc !== state.loadedVideoSrc) {
      state.loadedVideoSrc = nextSrc;
      videoEl.pause();
      videoEl.muted = true;
      videoEl.src = nextSrc;
      videoEl.playbackRate = state.speed;
      videoEl.load();
    } else {
      _syncVideoPlayState(deck.isPlaying());
    }
  }

  function _syncVideoPlayState(playing) {
    const videoEl = _getVideoEl();
    if (!videoEl || !state.loadedVideoSrc) return;
    if (!state.videoPreviewEnabled) {
      videoEl.pause();
      return;
    }
    videoEl.muted = true;
    videoEl.playbackRate = state.speed;
    const rawCur = _videoTargetTime(deck.currentTime);
    const hasDur = Number.isFinite(videoEl.duration) && videoEl.duration > 0;
    const target = Math.max(0, hasDur ? Math.min(videoEl.duration, rawCur) : rawCur);
    if (videoEl.readyState >= 1 && !videoEl.seeking && Math.abs((videoEl.currentTime || 0) - target) > 0.18) {
      try {
        videoEl.currentTime = target;
      } catch {
        // ignore transient seek errors
      }
    }
    if (playing) {
      if (rawCur >= -0.02 && (!hasDur || rawCur <= videoEl.duration + 0.02)) {
        if (videoEl.readyState >= 1 && videoEl.paused) {
          videoEl.play().catch(() => {});
        }
      } else {
        videoEl.pause();
      }
    } else {
      videoEl.pause();
    }
  }

  function _syncVideoSeek(targetSec) {
    const videoEl = _getVideoEl();
    if (!videoEl || !state.loadedVideoSrc || !state.videoPreviewEnabled || videoEl.readyState < 1) return;
    const rawCur = _videoTargetTime(targetSec);
    const hasDur = Number.isFinite(videoEl.duration) && videoEl.duration > 0;
    const clamped = Math.max(0, hasDur ? Math.min(videoEl.duration, rawCur) : rawCur);
    try {
      videoEl.currentTime = clamped;
    } catch {
      // ignore transient seek errors
    }
  }

  function _syncVideoTime(curSec) {
    const videoEl = _getVideoEl();
    if (!videoEl || !state.loadedVideoSrc || !state.videoPreviewEnabled || videoEl.readyState < 1) return;
    const rawCur = _videoTargetTime(curSec);
    const hasDur = Number.isFinite(videoEl.duration) && videoEl.duration > 0;
    const target = Math.max(0, hasDur ? Math.min(videoEl.duration, rawCur) : rawCur);
    if (deck.isPlaying()) {
      if (rawCur < -0.02 || (hasDur && rawCur > videoEl.duration + 0.02)) {
        if (!videoEl.paused) videoEl.pause();
        if (!videoEl.seeking && Math.abs((videoEl.currentTime || 0) - target) > 0.18) {
          try {
            videoEl.currentTime = target;
          } catch {
            // ignore
          }
        }
        return;
      }
      if (videoEl.playbackRate !== state.speed) videoEl.playbackRate = state.speed;
      if (!videoEl.seeking && Math.abs((videoEl.currentTime || 0) - target) > 0.18) {
        try {
          videoEl.currentTime = target;
        } catch {
          // ignore
        }
      }
      if (videoEl.paused) {
        videoEl.play().catch(() => {});
      }
    } else if (!videoEl.seeking && Math.abs((videoEl.currentTime || 0) - target) > 0.18) {
      try {
        videoEl.currentTime = target;
      } catch {
        // ignore
      }
    }
  }

  function _computeDeckNeighbors(seg) {
    if (!seg || !seg.context?.available || !seg.context.stem_path || !state.detail?.segments) {
      return [];
    }
    const stemPath = seg.context.stem_path;
    const coreStart = Number(seg.context.core_start);
    const coreEnd = Number(seg.context.core_end);
    if (!Number.isFinite(coreStart) || !Number.isFinite(coreEnd) || coreEnd <= coreStart) {
      return [];
    }
    const stemDur = Math.max(coreEnd, Number(seg.context.stem_duration) || coreEnd);
    const pad = Math.max(0, Number(state.activeContextPad) || 0);
    const leftPad = Math.min(pad, Math.max(0, coreStart));
    const rightPad = Math.min(pad, Math.max(0, stemDur - coreEnd));
    const winStart = coreStart - leftPad;
    const winEnd = coreEnd + rightPad;
    const neighbors = [];
    const segs = state.detail.segments;
    for (let i = 0; i < segs.length; i++) {
      const other = segs[i];
      if (!other || other.ordinal === seg.ordinal) continue;
      if (!other.context?.available || other.context.stem_path !== stemPath) continue;
      const rawStart = Number(other.context.core_start);
      const rawEnd = Number(other.context.core_end);
      if (!Number.isFinite(rawStart) || !Number.isFinite(rawEnd) || rawEnd <= rawStart) continue;
      const otherStemDur = Math.max(rawEnd, Number(other.context.stem_duration) || stemDur);
      const otherRev = _rev(other);
      const otherAdj =
        otherRev?.boundary_adjust && typeof otherRev.boundary_adjust === "object"
          ? otherRev.boundary_adjust
          : null;
      const oLeftDelta = Number(otherAdj?.left_delta || 0);
      const oRightDelta = Number(otherAdj?.right_delta || 0);
      const oStart = Math.max(0, Math.min(otherStemDur - 0.05, rawStart + oLeftDelta));
      const oEnd = Math.max(oStart + 0.05, Math.min(otherStemDur, rawEnd + oRightDelta));
      if (oEnd <= winStart + 1e-4 || oStart >= winEnd - 1e-4) continue;
      const sameSpk = seg.speaker_label
        ? other.speaker_label === seg.speaker_label
        : !other.speaker_label;
      neighbors.push({
        ordinal: other.ordinal,
        segIdx: i,
        start: Number((oStart - coreStart).toFixed(4)),
        end: Number((oEnd - coreStart).toFixed(4)),
        isAdjusted: Math.abs(oLeftDelta) > 1e-4 || Math.abs(oRightDelta) > 1e-4,
        speaker_label: other.speaker_label || "",
        isSameSpeaker: sameSpk,
        text: _displayText(other),
        duration: _getEffectiveSegmentDuration(other),
      });
    }
    return neighbors;
  }

  function _handleNeighborHover(neighbor) {
    if (neighbor && Number.isInteger(neighbor.segIdx)) {
      state.hoveredNeighborSegIdx = neighbor.segIdx;
      const pos = state.filteredIndices.indexOf(neighbor.segIdx);
      if (pos >= 0) {
        const viewport = container.querySelector("#rev-vlist-viewport");
        if (viewport) {
          const top = pos * ROW_HEIGHT;
          const bottom = top + ROW_HEIGHT;
          const isVisible = top >= viewport.scrollTop && bottom <= viewport.scrollTop + viewport.clientHeight;
          if (!isVisible) {
            _scrollSegIntoView(neighbor.segIdx);
          }
        }
      }
      _renderVirtualRows();
    } else if (state.hoveredNeighborSegIdx !== -1) {
      state.hoveredNeighborSegIdx = -1;
      // Only clear highlight; never jump scrollTop back
      container.querySelectorAll("#rev-vlist-spacer .vlist-row.is-neighbor-hover").forEach((el) => {
        el.classList.remove("is-neighbor-hover");
      });
    }
  }

  function _displayText(seg) {
    const r = _rev(seg);
    if (r?.label === "partial" && r.partial_text !== undefined && r.partial_text !== null && r.partial_text !== "") {
      return String(r.partial_text);
    }
    if (r && r.revised_text !== undefined && r.revised_text !== null) {
      return String(r.revised_text);
    }
    return String(seg.text || seg.raw_text || "");
  }

  function _getIntervals(review) {
    if (!review || review.label !== "partial") return [];
    if (Array.isArray(review.partial_intervals) && review.partial_intervals.length) {
      return review.partial_intervals;
    }
    if (review.partial_end > (review.partial_start || 0)) {
      return [[Number(review.partial_start || 0), Number(review.partial_end)]];
    }
    return [];
  }

  function _formatLanguageDisplay(rawCode) {
    const code = String(rawCode || "").trim().toLowerCase();
    if (!code || code === "auto") return null;
    const langs = typeof getSttLanguages === "function" ? getSttLanguages(store.bootstrap) : [];
    const matched = langs.find((item) => item && item.code === code);
    const short = code.toUpperCase();
    return {
      code,
      short,
      label: matched?.label || short,
    };
  }

  function _syncUndoButton() {
    const undoBtn = container.querySelector("#rev-undo-btn");
    if (undoBtn) {
      const top = state.undoStack[state.undoStack.length - 1];
      const blockedByRegroup = Boolean(_isRegroupPending() && top && top.kind !== "jump_back");
      const blockedByIncomplete = Boolean(top?.kind === "batch_edit" && !_isBatchStructureEditable());
      undoBtn.disabled = state.undoStack.length === 0 || _isInteractionLocked() || blockedByRegroup || blockedByIncomplete;
      undoBtn.title = blockedByRegroup
        ? REGROUP_PENDING_HINT
        : blockedByIncomplete
        ? _structEditLockHint()
        : top?.kind === "jump_back"
        ? "退回原句位置 (Ctrl+Z)"
        : top?.label
        ? `撤销${top.label} (Ctrl+Z)`
        : "撤销上一次修改 (Ctrl+Z)";
    }
  }

  function _pushUndo(ordinals) {
    const snapshot = {};
    for (const ord of ordinals) {
      const k = String(ord);
      snapshot[k] = state.reviews[k] ? JSON.parse(JSON.stringify(state.reviews[k])) : undefined;
    }
    state.undoStack.push({ kind: "review", snapshot, segIndex: state.currentSegIndex });
    if (state.undoStack.length > MAX_UNDO) state.undoStack.shift();
    _syncUndoButton();
  }

  function _pushBatchEditUndo({
    label,
    prevOrdinal = null,
    prevSpeaker = undefined,
    prevFilter = undefined,
    prevSearch = undefined,
    prevSeedMode = undefined,
    prevContextPad = undefined,
    prevContextPadCustomized = undefined,
    affectedPaths = [],
  } = {}) {
    state.undoStack.push({
      kind: "batch_edit",
      label: label || "片段修改",
      prevOrdinal,
      prevSpeaker,
      prevFilter,
      prevSearch,
      prevSeedMode,
      prevContextPad,
      prevContextPadCustomized,
      affectedPaths: Array.isArray(affectedPaths) ? affectedPaths.filter(Boolean) : [],
    });
    if (state.undoStack.length > MAX_UNDO) state.undoStack.shift();
    _syncUndoButton();
  }

  function _pushJumpBackUndo({
    targetOrdinal,
    prevSpeaker,
    prevFilter,
    prevSearch,
    prevSeedMode,
    prevContextPad,
    prevContextPadCustomized,
  } = {}) {
    state.undoStack.push({
      kind: "jump_back",
      label: "退回原句位置",
      targetOrdinal,
      prevSpeaker,
      prevFilter,
      prevSearch,
      prevSeedMode,
      prevContextPad,
      prevContextPadCustomized,
    });
    if (state.undoStack.length > MAX_UNDO) state.undoStack.shift();
    _syncUndoButton();
  }

  async function undoLast() {
    if (!state.undoStack.length || _isInteractionLocked() || !state.currentBatch) return;

    while (state.undoStack.length > 0 && state.undoStack[state.undoStack.length - 1]?.kind === "jump_back") {
      const jumpTop = state.undoStack[state.undoStack.length - 1];
      const segs = state.detail?.segments || [];
      const targetExists =
        jumpTop.targetOrdinal != null &&
        segs.some((s) => Number(s.ordinal) === Number(jumpTop.targetOrdinal));
      const curOrd = _seg()?.ordinal ?? null;
      const sameOrd =
        curOrd !== null &&
        jumpTop.targetOrdinal != null &&
        Number(curOrd) === Number(jumpTop.targetOrdinal);
      const sameSpeaker = jumpTop.prevSpeaker === undefined || state.activeSpeaker === jumpTop.prevSpeaker;
      const sameFilter = jumpTop.prevFilter === undefined || state.filter === jumpTop.prevFilter;
      const sameSearch = jumpTop.prevSearch === undefined || state.search === jumpTop.prevSearch;
      const sameSeedMode =
        jumpTop.prevSeedMode === undefined || Boolean(state.seedMode) === Boolean(jumpTop.prevSeedMode);
      if (!targetExists || (sameOrd && sameSpeaker && sameFilter && sameSearch && sameSeedMode)) {
        state.undoStack.pop();
        _syncUndoButton();
        continue;
      }
      break;
    }
    if (!state.undoStack.length) return;

    const top = state.undoStack[state.undoStack.length - 1];

    if (top.kind === "jump_back") {
      deck.cancelDrag?.();
      deck.pause();
      state.segmentOpBusy = true;
      _syncSegmentOpButtons();
      try {
        const saved = await flushPendingSave();
        if (!saved) return;
        if (state.undoStack[state.undoStack.length - 1] !== top) return;
        state.undoStack.pop();
        _syncUndoButton();

        if (top.prevSpeaker !== undefined) {
          state.activeSpeaker =
            top.prevSpeaker && _isValidActiveSpeaker(top.prevSpeaker, state.detail) ? top.prevSpeaker : "";
        }
        if (top.prevSeedMode !== undefined) {
          state.seedMode = Boolean(top.prevSeedMode && !_isNonSeedableSpeaker(state.activeSpeaker));
        }
        if (top.prevFilter !== undefined) {
          state.filter = top.prevFilter === "seeds" && !state.seedMode ? "all" : top.prevFilter;
        }
        if (top.prevSearch !== undefined) {
          state.search = top.prevSearch;
          const searchInput = container.querySelector("#rev-search-input");
          if (searchInput) searchInput.value = top.prevSearch;
        }

        _clearMultiSelection({ render: false });
        _syncExportSpeakerState();
        if (state.seedMode) _syncSeedExportName();
        _renderSpeakerStrip();
        _renderFilterChips();
        _renderDecisionGrid();
        _renderExportFooter();
        _rebuildFiltered(false);

        const targetIdx = (state.detail?.segments || []).findIndex(
          (s) => Number(s.ordinal) === Number(top.targetOrdinal)
        );
        if (top.prevContextPadCustomized !== undefined) {
          state.contextPadCustomized = top.prevContextPadCustomized;
        }
        if (targetIdx >= 0) {
          selectSegment(targetIdx, false, {
            overridePad: top.prevContextPad !== undefined ? top.prevContextPad : null,
            force: true,
          });
          if (top.prevContextPadCustomized !== undefined) {
            state.contextPadCustomized = top.prevContextPadCustomized;
          }
        }

        const nextTop = state.undoStack[state.undoStack.length - 1];
        if (nextTop?.kind === "batch_edit") {
          toast.info(`已退回原句位置（再按 Ctrl+Z 撤销${nextTop.label || "上一次修改"}）`);
        } else if (nextTop?.kind === "review") {
          toast.info("已退回原句位置（再按 Ctrl+Z 撤销标注修改）");
        } else if (nextTop?.kind === "seeds") {
          toast.info("已退回原句位置（再按 Ctrl+Z 撤销选种修改）");
        } else {
          toast.info("已退回原句位置");
        }
      } finally {
        state.segmentOpBusy = false;
        _syncSegmentOpButtons();
      }
      return;
    }

    if (top.kind === "batch_edit") {
      if (!_isBatchStructureEditable()) {
        toast.warn(_structEditLockHint());
        return;
      }
      const batchId = state.currentBatch;
      const curSeg = _seg();
      const curOrd = curSeg?.ordinal ?? null;
      const curPath = curSeg ? curSeg.path || curSeg.file || curSeg.audio_file || "" : "";
      const activeDeckPath = deck.path || "";

      deck.cancelDrag?.();
      deck.pause();
      state.segmentOpBusy = true;
      _syncSegmentOpButtons();
      try {
        const saved = await flushPendingSave();
        if (!saved) return;
        if (!(await flushSeedSaves())) {
          toast.error("选种状态保存存在失败，已取消撤销结构修改，请确认后重试");
          return;
        }
        _clearAllAutoEditSttTimers({ clearTracking: true });
        const res = await api.post(`/api/batches/${encodeURIComponent(batchId)}/undo-edit`, {});
        state.undoStack.pop();

        const ver = Date.now();
        const bustPaths = new Set();
        if (Array.isArray(top.affectedPaths)) {
          for (const p of top.affectedPaths) {
            if (p) bustPaths.add(p);
          }
        }
        if (curPath) bustPaths.add(curPath);
        if (activeDeckPath) bustPaths.add(activeDeckPath);
        const keepOrd = top.prevOrdinal ?? curOrd;
        if (res?.detail && Array.isArray(res.detail.segments)) {
          const targetOrd = top.prevOrdinal != null ? top.prevOrdinal : keepOrd;
          if (targetOrd != null) {
            const restoredSeg = res.detail.segments.find((s) => Number(s.ordinal) === Number(targetOrd));
            const restoredPath = restoredSeg ? restoredSeg.path || restoredSeg.file || restoredSeg.audio_file || "" : "";
            if (restoredPath) bustPaths.add(restoredPath);
          }
        }
        for (const p of bustPaths) {
          state.mediaVersions.set(p, ver);
          deck.invalidateCache(p);
        }

        if (top.prevSpeaker !== undefined) {
          state.activeSpeaker =
            !res?.detail || (top.prevSpeaker && _isValidActiveSpeaker(top.prevSpeaker, res.detail))
              ? top.prevSpeaker
              : "";
        } else if (res?.detail && state.activeSpeaker && !_isValidActiveSpeaker(state.activeSpeaker, res.detail)) {
          state.activeSpeaker = "";
        }
        if (top.prevSeedMode !== undefined) {
          state.seedMode = Boolean(top.prevSeedMode && !_isNonSeedableSpeaker(state.activeSpeaker));
        } else if (state.seedMode && _isNonSeedableSpeaker(state.activeSpeaker)) {
          state.seedMode = false;
        }
        if (top.prevFilter !== undefined) {
          state.filter = top.prevFilter === "seeds" && !state.seedMode ? "all" : top.prevFilter;
        } else if (state.filter === "seeds" && !state.seedMode) {
          state.filter = "all";
        }
        if (top.prevSearch !== undefined) {
          state.search = top.prevSearch;
          const searchInput = container.querySelector("#rev-search-input");
          if (searchInput) searchInput.value = top.prevSearch;
        }
        if (res?.detail) {
          _applyBatchDetail(res.detail, {
            keepSpeaker: true,
            keepOrdinal: keepOrd,
            preserveContextPad: top.prevContextPad !== undefined ? top.prevContextPad : null,
            preserveUndo: true,
            discardLocalDraft: true,
            autoPlay: false,
          });
          if (top.prevContextPadCustomized !== undefined) {
            state.contextPadCustomized = top.prevContextPadCustomized;
          }
        }
        toast.info(`已撤销${top.label || "上一次片段修改"}`);
      } catch (err) {
        const msg = String(err?.message || err || "");
        if (msg.includes("没有可撤销")) {
          if (state.undoStack.length && state.undoStack[state.undoStack.length - 1] === top) {
            state.undoStack.pop();
          }
          _syncUndoButton();
        }
        toast.error(`撤销修改失败：${msg}`);
      } finally {
        state.segmentOpBusy = false;
        _syncSegmentOpButtons();
      }
      return;
    }

    if (top.kind === "seeds") {
      if (_isRegroupPending()) {
        toast.warn(REGROUP_PENDING_HINT);
        return;
      }
      const item = state.undoStack.pop();
      const segs = state.detail?.segments || [];
      const segByOrd = new Map();
      for (const s of segs) {
        const ord = Number(s.ordinal);
        if (!segByOrd.has(ord)) segByOrd.set(ord, s);
      }
      const prevOverrides = item.prevOverrides || {};
      const baselineSnapshots = {};
      const nextStates = {};
      for (const ordKey of Object.keys(prevOverrides)) {
        const seg = segByOrd.get(Number(ordKey));
        const hadOverride = Object.prototype.hasOwnProperty.call(state.seedOverrides, ordKey);
        baselineSnapshots[ordKey] = {
          isSeed: Boolean(seg?.is_seed),
          hadOverride,
          override: hadOverride ? Boolean(state.seedOverrides[ordKey]) : undefined,
        };
      }
      for (const [ordKey, val] of Object.entries(item.prevIsSeed || {})) {
        const seg = segByOrd.get(Number(ordKey));
        if (seg) seg.is_seed = Boolean(val);
      }
      for (const [ordKey, val] of Object.entries(prevOverrides)) {
        const seg = segByOrd.get(Number(ordKey));
        if (val === null || val === undefined) {
          delete state.seedOverrides[ordKey];
          nextStates[ordKey] = {
            isSeed: Boolean(seg?.is_seed),
            hadOverride: false,
            override: undefined,
          };
        } else {
          state.seedOverrides[ordKey] = Boolean(val);
          nextStates[ordKey] = {
            isSeed: Boolean(seg?.is_seed),
            hadOverride: true,
            override: Boolean(val),
          };
        }
      }
      _syncUndoButton();
      _rebuildFiltered(false);
      if (item.segIndex >= 0 && item.segIndex < segs.length) {
        selectSegment(item.segIndex, false);
      } else {
        _renderDeck();
      }
      _updateSeedStats();

      const batchName = state.currentBatch;
      const undoStackLenAfterPop = state.undoStack.length;
      _enqueueSeedSave({
        batchName,
        overrides: prevOverrides,
        nextStates,
        baselineSnapshots,
        segByOrd,
        errorPrefix: "撤销选种状态保存失败",
        onRollbackUndo: () => {
          if (state.undoStack.length === undoStackLenAfterPop) {
            state.undoStack.push(item);
            if (state.undoStack.length > MAX_UNDO) state.undoStack.shift();
          }
        },
      });
      toast.info("已撤销上一次选种修改");
      return;
    }

    if (_isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }
    const item = state.undoStack.pop();
    if (state.saveTimer) {
      clearTimeout(state.saveTimer);
      state.saveTimer = null;
    }
    state.transcriptDirtyOrd = null;
    state.transcriptDraftOrd = null;
    state.transcriptDraftSeq += 1;
    state.transcriptSavedSeq = state.transcriptDraftSeq;
    const restoredManualOrds = [];
    for (const [k, prev] of Object.entries(item.snapshot || {})) {
      const ordNum = Number(k);
      if (Number.isFinite(ordNum)) {
        restoredManualOrds.push(ordNum);
      }
      const restoredSeg = (state.detail?.segments || []).find((s) => Number(s.ordinal) === ordNum);
      const segKey = restoredSeg ? _segSttKey(restoredSeg) : _resolveSegSttKey(ordNum);
      _cancelAutoEditStt(segKey);
      if (restoredSeg) {
        _clearPendingEditSttState(restoredSeg);
      } else if (segKey) {
        state.autoSttPending.delete(segKey);
        state.autoSttRequestDraftSeq.delete(segKey);
      }
      if (segKey) {
        state.recentSttByFile.delete(segKey);
        state.manualEditSeqBySeg.set(segKey, state.transcriptDraftSeq);
      }
      if (Number.isFinite(ordNum)) {
        state.recentSttByFile.delete(`ord:${ordNum}`);
      }
      for (const [recentKey, recentEntry] of [...state.recentSavedTranscripts.entries()]) {
        if (recentEntry && Number(recentEntry.ordinal) === ordNum) {
          state.recentSavedTranscripts.delete(recentKey);
        }
      }
      if (prev === undefined) delete state.reviews[k];
      else state.reviews[k] = prev;
    }
    if (state.detail) {
      state.detail.reviews = JSON.parse(JSON.stringify(state.reviews));
    }
    const undoDirtySeq = _markReviewDirty();
    for (const ordNum of restoredManualOrds) {
      _markManualTextDirty(ordNum, undoDirtySeq);
    }
    _syncUndoButton();
    _rebuildFiltered(false);
    if (item.segIndex >= 0 && item.segIndex < (state.detail?.segments.length || 0)) {
      selectSegment(item.segIndex, false);
    } else {
      _renderDeck();
    }
    if (!(state.detail?.speakers || []).some((s) => s.speaker_label)) {
      _renderSpeakerStrip();
    }
    await saveReviewsNow(true);
    toast.info(item.label ? `已撤销${item.label}` : "已撤销上一次标注修改");
  }

  function _setSaveIndicator(mode, text) {
    const el = container.querySelector("#rev-save-status");
    if (!el) return;
    el.className = `save-indicator ${mode ? `is-${mode}` : ""}`;
    el.textContent = text;
  }

  function scheduleSaveReviews(delayMs = 350) {
    if (_isRegroupPending()) return;
    if (state.saveTimer) clearTimeout(state.saveTimer);
    _setSaveIndicator("saving", "保存中…");
    state.saveTimer = window.setTimeout(() => {
      state.saveTimer = null;
      saveReviewsNow(true);
    }, delayMs);
  }

  async function saveReviewsNow(silent = false) {
    if (state.saveTimer) {
      clearTimeout(state.saveTimer);
      state.saveTimer = null;
    }
    const batchName = state.currentBatch;
    if (!batchName) return false;
    if (_isRegroupPending()) {
      if (!silent) toast.warn(REGROUP_PENDING_HINT);
      return false;
    }
    const enqueuedDirtySeq = state.reviewDirtySeq;
    pendingReviewSaves += 1;
    state.saving = true;
    _setSaveIndicator("saving", "保存中…");
    const run = async () => {
      try {
        if (state.currentBatch !== batchName) {
          return false;
        }
        if (
          silent &&
          enqueuedDirtySeq > 0 &&
          state.reviewSavedSeq >= state.reviewDirtySeq &&
          state.manualTextVersions.size === 0 &&
          state.transcriptSavedSeq >= state.transcriptDraftSeq
        ) {
          if (!state.saveTimer && pendingReviewSaves <= 1 && !_isReviewDirty()) {
            _setSaveIndicator("saved", "已自动保存");
          }
          return true;
        }

        const payloadReviews = JSON.parse(JSON.stringify(state.reviews || {}));
        const snapshotDirtySeq = state.reviewDirtySeq;
        const snapshotDraftSeq = state.transcriptDraftSeq;
        const manualTextOrdinals = [];
        for (const [ord, ver] of state.manualTextVersions.entries()) {
          if (ver <= snapshotDirtySeq) {
            manualTextOrdinals.push(ord);
          }
        }
        const savedOrdRaw = state.transcriptDraftOrd ?? state.transcriptDirtyOrd;
        let savedTranscriptSnapshot = null;
        if (savedOrdRaw !== null && savedOrdRaw !== undefined) {
          const savedOrd = Number(savedOrdRaw);
          const savedKey = String(savedOrdRaw);
          const savedRev = payloadReviews[savedKey];
          if (Number.isFinite(savedOrd) && savedRev && typeof savedRev === "object") {
            const seg = (state.detail?.segments || []).find((s) => Number(s.ordinal) === savedOrd);
            const savedFilename = String(savedRev.filename || seg?.filename || "");
            const field = savedRev.label === "partial" ? "partial_text" : "revised_text";
            if (
              Object.prototype.hasOwnProperty.call(savedRev, field) &&
              savedRev[field] !== undefined &&
              savedRev[field] !== null
            ) {
              savedTranscriptSnapshot = {
                ordinal: savedOrd,
                filename: savedFilename,
                field,
                value: savedRev[field],
              };
            }
          }
        }

        await api.post(`/api/batches/${encodeURIComponent(batchName)}/review`, {
          reviews: payloadReviews,
          manual_text_ordinals: manualTextOrdinals,
        });
        if (state.currentBatch === batchName) {
          state.reviewSavedSeq = Math.max(state.reviewSavedSeq, snapshotDirtySeq);
          state.transcriptSavedSeq = Math.max(state.transcriptSavedSeq, snapshotDraftSeq);
          for (const [ord, ver] of [...state.manualTextVersions.entries()]) {
            if (ver <= snapshotDirtySeq) {
              state.manualTextVersions.delete(ord);
            }
          }
          if (state.transcriptDraftSeq === state.transcriptSavedSeq) {
            state.transcriptDirtyOrd = null;
            state.transcriptDraftOrd = null;
          }
          state.reviewSaveSeq += 1;
          if (savedTranscriptSnapshot) {
            const recentKey = `${savedTranscriptSnapshot.ordinal}\0${savedTranscriptSnapshot.filename}`;
            if (state.recentSavedTranscripts.has(recentKey)) {
              state.recentSavedTranscripts.delete(recentKey);
            }
            state.recentSavedTranscripts.set(recentKey, {
              ordinal: savedTranscriptSnapshot.ordinal,
              filename: savedTranscriptSnapshot.filename,
              field: savedTranscriptSnapshot.field,
              value: savedTranscriptSnapshot.value,
              saveSeq: state.reviewSaveSeq,
            });
            while (state.recentSavedTranscripts.size > 64) {
              const oldestKey = state.recentSavedTranscripts.keys().next().value;
              if (oldestKey === undefined) break;
              state.recentSavedTranscripts.delete(oldestKey);
            }
          }
          if (!state.saveTimer && pendingReviewSaves <= 1 && !_isReviewDirty()) {
            _setSaveIndicator("saved", "已自动保存");
          }
        }
        if (!silent) toast.success("标注已保存");
        return true;
      } catch (err) {
        if (state.currentBatch === batchName) {
          _setSaveIndicator("error", "保存失败");
        }
        toast.error(`保存标注失败：${err.message}`);
        return false;
      } finally {
        pendingReviewSaves = Math.max(0, pendingReviewSaves - 1);
        state.saving = pendingReviewSaves > 0;
      }
    };
    const next = reviewSaveChain.catch(() => false).then(run);
    reviewSaveChain = next;
    return next;
  }

  async function flushPendingSave() {
    if (!state.currentBatch) return true;
    if (state.saveTimer) {
      return await saveReviewsNow(true);
    }
    if (pendingReviewSaves > 0) {
      let ok = false;
      try {
        ok = await reviewSaveChain;
      } catch {
        ok = false;
      }
      if (!ok) return false;
      if (state.saveTimer) {
        return await saveReviewsNow(true);
      }
    }
    if (_isReviewDirty()) {
      return await saveReviewsNow(true);
    }
    return true;
  }

  // ============================================================================
  // Batch Loading & Speaker Capsule Bar
  // ============================================================================

  function _batchSummarySignature(batch) {
    if (!batch || typeof batch !== "object") return "";
    return JSON.stringify({
      name: batch.name || "",
      mtime: batch.mtime ?? null,
      mode: batch.mode || "",
      accepted_count: batch.accepted_count ?? null,
      speaker_count: batch.speaker_count ?? null,
      incomplete: Boolean(batch.incomplete),
      reviewed_count: batch.reviewed_count ?? null,
      exportable_reviewed_count: batch.exportable_reviewed_count ?? null,
      accepted_reviewable_count: batch.accepted_reviewable_count ?? null,
      has_review: Boolean(batch.has_review),
      exportable_count: batch.exportable_count ?? null,
      speakers: Array.isArray(batch.speakers) ? batch.speakers : null,
    });
  }

  async function loadBatches(
    preferredName = "",
    preloadedBatches = null,
    { forceReload = false, preserveCurrentState = false } = {}
  ) {
    if (Array.isArray(preloadedBatches)) {
      state.batches = preloadedBatches;
    } else {
      try {
        state.batches = await api.get("/api/batches");
      } catch (err) {
        toast.error(`加载批次列表失败：${err.message}`);
        return;
      }
    }
    const sel = container.querySelector("#rev-batch-sel");
    if (!state.batches.length) {
      sel.innerHTML = `<option value="">暂无批次</option><option value="__import__">+ 导入本地音频目录…</option>`;
      sel.value = "";
      state.currentBatch = "";
      state.loadedBatchSummarySig = "";
      state.detail = null;
      state.reviews = {};
      state.seedOverrides = {};
      state.undoStack = [];
      state.seedMode = false;
      if (state.filter === "seeds") state.filter = "all";
      state.filterCounts = { all: 0, unreviewed: 0, correct: 0, rejected: 0, partial: 0, borderline: 0, seeds: 0 };
      state.filteredIndices = [];
      state.currentSegIndex = -1;
      state.selectedSegIndices.clear();
      state.lastAnchorSegIdx = -1;
      state.hoveredNeighborSegIdx = -1;
      state.transcriptDirtyOrd = null;
      state.transcriptDraftOrd = null;
      state.transcriptSavedSeq = state.transcriptDraftSeq;
      state.reviewSavedSeq = state.reviewDirtySeq;
      state.detailReqSeq += 1;
      state.recentSavedTranscripts.clear();
      state.manualTextVersions.clear();
      _resetSeedSaveTracking();
      _clearAllAutoEditSttTimers({ clearTracking: true });
      _syncVideoSource(null);
      deck.setNeighbors([]);
      _renderAll();
      return;
    }

    const targetName =
      (preferredName && state.batches.some((b) => b.name === preferredName) && preferredName) ||
      (state.currentBatch && state.batches.some((b) => b.name === state.currentBatch) && state.currentBatch) ||
      state.batches[0].name;

    sel.innerHTML =
      state.batches
        .map((b) => {
          const modeTag = BATCH_MODE_LABELS[b.mode] || "单角色";
          const spkStr = b.speaker_count ? ` · ${b.speaker_count}人` : "";
          const flags = `${b.has_review ? " · 已审" : ""}${b.incomplete ? " · 未完" : ""}`;
          return `<option value="${escapeHtml(b.name)}" ${b.name === targetName ? "selected" : ""}>${escapeHtml(b.name)} [${modeTag} · ${b.accepted_count || 0}句${spkStr}]${flags}</option>`;
        })
        .join("") + `<option value="__import__">+ 导入本地音频目录…</option>`;

    const targetBatch = state.batches.find((b) => b.name === targetName) || null;
    const nextSummarySig = _batchSummarySignature(targetBatch);
    const sameBatch = Boolean(
      state.currentBatch &&
        state.detail &&
        state.detail.name === targetName &&
        targetName === state.currentBatch
    );

    if (sameBatch) {
      if (
        preserveCurrentState &&
        !forceReload &&
        state.loadedBatchSummarySig &&
        nextSummarySig === state.loadedBatchSummarySig
      ) {
        return;
      }
      await loadBatchDetail(targetName, {
        keepSpeaker: true,
        keepOrdinal: _seg()?.ordinal ?? null,
        preserveContextPad: state.activeContextPad,
        preserveUndo: true,
        preserveSelection: true,
      });
      if (state.currentBatch === targetName) {
        state.loadedBatchSummarySig = nextSummarySig;
      }
      return;
    }

    await loadBatchDetail(targetName);
    if (state.currentBatch === targetName) {
      state.loadedBatchSummarySig = nextSummarySig;
    }
  }

  async function importAudioFolder(folder) {
    const cleanFolder = String(folder || "").trim();
    if (!cleanFolder || importingFolder) return;
    importingFolder = true;
    try {
      const res = await api.post("/api/batches/import-folder", { folder: cleanFolder });
      const batchName = res?.name || "";
      const count = Number(res?.imported_count ?? 0);
      toast.success(
        count > 0
          ? `已导入「${batchName || basename(cleanFolder)}」（共 ${count} 段音频）`
          : `已导入目录「${batchName || basename(cleanFolder)}」`
      );
      await loadBatches(batchName, Array.isArray(res?.batches) ? res.batches : null);
    } catch (err) {
      toast.error(`导入音频目录失败：${err.message}`);
    } finally {
      importingFolder = false;
    }
  }

  async function pickAndImportFolder() {
    try {
      const folder = await api.post("/api/dialog/pick-folder", {
        title: "选择本地音频目录",
        initial_dir: store.bootstrap?.directories?.output || "",
      });
      if (!folder) return;
      await importAudioFolder(folder);
    } catch (err) {
      toast.error(`选择目录失败：${err.message}`);
    }
  }

  async function handleNativeDrop(paths) {
    const clean = (paths || []).map((p) => String(p || "").trim()).filter(Boolean);
    if (!clean.length || importingFolder) return;
    importingFolder = true;
    try {
      const expanded = await api.post("/api/media/expand-paths", { paths: clean });
      const items = Array.isArray(expanded?.items) ? expanded.items : [];
      const dirs = items.filter((it) => it && it.is_dir && it.input);
      if (!dirs.length) {
        toast.warn("请拖入本地音频文件夹进行导入");
        return;
      }
      let lastBatchName = "";
      let lastBatches = null;
      let totalImported = 0;
      for (const dirItem of dirs) {
        const imp = await api.post("/api/batches/import-folder", { folder: dirItem.input });
        if (imp?.name) lastBatchName = imp.name;
        if (Array.isArray(imp?.batches)) lastBatches = imp.batches;
        totalImported += Number(imp?.imported_count ?? 0);
      }
      if (dirs.length === 1) {
        toast.success(
          totalImported > 0
            ? `已导入「${lastBatchName || dirs[0].name}」（共 ${totalImported} 段音频）`
            : `已导入目录「${lastBatchName || dirs[0].name}」`
        );
      } else {
        toast.success(`已导入 ${dirs.length} 个音频目录（共 ${totalImported} 段音频）`);
      }
      await loadBatches(lastBatchName, lastBatches);
    } catch (err) {
      toast.error(`导入音频目录失败：${err.message}`);
    } finally {
      importingFolder = false;
    }
  }

  function _round4(v, zeroEps = 0) {
    const n = Number(v);
    if (!Number.isFinite(n)) return 0;
    if (zeroEps > 0 && Math.abs(n) <= zeroEps) return 0;
    const rounded = Number(n.toFixed(4));
    return Object.is(rounded, -0) ? 0 : rounded;
  }

  function _sttEditSignature(rev) {
    if (!rev || typeof rev !== "object") return "";
    const isPartial = Boolean(rev.label === "partial");
    const adj = rev.boundary_adjust && typeof rev.boundary_adjust === "object" ? rev.boundary_adjust : null;
    const left = _round4(adj?.left_delta, 1e-4);
    const right = _round4(adj?.right_delta, 1e-4);
    const intervals = isPartial
      ? _getIntervals(rev)
          .filter((pair) => Array.isArray(pair) && pair.length >= 2)
          .map(([a, b]) => [_round4(a), _round4(b)])
          .filter(([a, b]) => b > a)
          .sort((x, y) => x[0] - y[0] || x[1] - y[1])
      : [];
    if (!isPartial && left === 0 && right === 0) return "";
    return JSON.stringify([isPartial, left, right, intervals]);
  }

  function _normalizeSttEditSig(sig) {
    if (sig == null || sig === "") return "";
    let parsed = sig;
    if (typeof sig === "string") {
      const trimmed = sig.trim();
      if (!trimmed) return "";
      try {
        parsed = JSON.parse(trimmed);
      } catch {
        return trimmed;
      }
    }
    if (Array.isArray(parsed) && parsed.length === 4) {
      const isPartial = Boolean(parsed[0]);
      const left = _round4(parsed[1], 1e-4);
      const right = _round4(parsed[2], 1e-4);
      const rawIntervals = Array.isArray(parsed[3]) ? parsed[3] : [];
      const intervals = rawIntervals
        .filter((pair) => Array.isArray(pair) && pair.length >= 2)
        .map(([a, b]) => [_round4(a), _round4(b)])
        .filter(([a, b]) => b > a)
        .sort((x, y) => x[0] - y[0] || x[1] - y[1]);
      if (!isPartial && left === 0 && right === 0) return "";
      return JSON.stringify([isPartial, left, right, intervals]);
    }
    return typeof sig === "string" ? sig : JSON.stringify(sig);
  }

  function _sttEditSigMatches(localSig, eventSig) {
    if (!localSig || eventSig == null || eventSig === "") return false;
    if (localSig === eventSig) return true;
    const normLocal = _normalizeSttEditSig(localSig);
    const normEvent = _normalizeSttEditSig(eventSig);
    return Boolean(normLocal && normEvent && normLocal === normEvent);
  }

  function _segSttKey(seg) {
    if (!seg || typeof seg !== "object") return "";
    const p = String(seg.relative || seg.audio_file || seg.path || seg.file || "").replace(/\\/g, "/");
    if (p) return p;
    if (seg.filename) return `file:${seg.filename}`;
    return seg.ordinal != null ? `ord:${seg.ordinal}` : "";
  }

  function _eventSttKey(ev) {
    if (!ev || typeof ev !== "object") return "";
    const p = String(ev.audio_file || "").replace(/\\/g, "/");
    if (p) return p;
    return ev.ordinal != null ? `ord:${ev.ordinal}` : "";
  }

  function _resolveSegSttKey(segOrKey) {
    if (!segOrKey) return "";
    if (typeof segOrKey === "string") return segOrKey;
    if (typeof segOrKey === "object") return _segSttKey(segOrKey);
    const ord = Number(segOrKey);
    if (!Number.isFinite(ord)) return "";
    const live = (state.detail?.segments || []).find((s) => Number(s.ordinal) === ord);
    return live ? _segSttKey(live) : `ord:${ord}`;
  }

  function _locateLiveSegByKey(segKey, fallbackOrd = null, fallbackFilename = "") {
    const segs = state.detail?.segments;
    if (!Array.isArray(segs)) return null;
    if (segKey) {
      const byKey = segs.find((s) => _segSttKey(s) === segKey);
      if (byKey) return byKey;
    }
    if (fallbackOrd != null && Number.isFinite(Number(fallbackOrd)) && fallbackFilename) {
      const ordNum = Number(fallbackOrd);
      return segs.find((s) => Number(s.ordinal) === ordNum && s.filename === fallbackFilename) || null;
    }
    return null;
  }

  function _cacheRecentSttEvent(ev, { blockedManual = false } = {}) {
    const cacheKey = _eventSttKey(ev);
    if (!cacheKey) return;
    const now = Date.now();
    for (const [k, rec] of state.recentSttByFile.entries()) {
      if (now - rec.ts > 15000 || rec.ev?.batch !== state.currentBatch) {
        state.recentSttByFile.delete(k);
      }
    }
    state.recentSttByFile.set(cacheKey, {
      ev,
      ts: now,
      draftSeq: state.transcriptDraftSeq,
      blockedManual: Boolean(blockedManual),
    });
  }

  function _cancelAutoEditStt(segOrKey) {
    const key = _resolveSegSttKey(segOrKey);
    if (!key) return;
    const timer = state.autoSttTimers.get(key);
    if (timer != null) {
      window.clearTimeout(timer);
      state.autoSttTimers.delete(key);
    }
  }

  function _clearPendingEditSttState(seg) {
    if (!seg) return;
    const key = _segSttKey(seg);
    if (!key) return;
    if (state.autoSttPending.has(key)) {
      state.autoSttPending.delete(key);
      seg.stt_pending = false;
    }
    state.autoSttRequestDraftSeq.delete(key);
  }

  function _clearAllAutoEditSttTimers({ clearTracking = false } = {}) {
    for (const timer of state.autoSttTimers.values()) {
      window.clearTimeout(timer);
    }
    state.autoSttTimers.clear();
    if (clearTracking) {
      state.autoSttRequestDraftSeq.clear();
      state.autoSttPending.clear();
      state.manualEditSeqBySeg.clear();
    }
  }

  function _scheduleAutoEditStt(seg, { delayMs = 450 } = {}) {
    if (!seg || !state.currentBatch || _isRegroupPending()) return;
    const batchName = state.currentBatch;
    const segKey = _segSttKey(seg);
    if (!segKey) return;
    const fallbackOrd = Number(seg.ordinal);
    const expectedFilename = seg.filename || "";
    _cancelAutoEditStt(segKey);

    const timerId = window.setTimeout(async () => {
      if (state.autoSttTimers.get(segKey) === timerId) {
        state.autoSttTimers.delete(segKey);
      }
      if (state.currentBatch !== batchName || !state.detail) return;
      const liveBefore = _locateLiveSegByKey(segKey, fallbackOrd, expectedFilename);
      if (!liveBefore) return;
      if (!_sttEditSignature(_rev(liveBefore))) return;

      const saved = await flushPendingSave();
      if (!saved) return;
      if (state.currentBatch !== batchName || !state.detail) return;
      if (state.autoSttTimers.has(segKey)) return;

      const liveSeg = _locateLiveSegByKey(segKey, fallbackOrd, expectedFilename);
      if (!liveSeg) return;
      const liveOrd = Number(liveSeg.ordinal);
      if (!Number.isFinite(liveOrd)) return;
      const activeKey = _segSttKey(liveSeg) || segKey;
      const sig = _sttEditSignature(_rev(liveSeg));
      if (!sig) return;

      const reqToken = ++autoSttSeq;
      state.autoSttRequestDraftSeq.set(activeKey, state.transcriptDraftSeq);
      state.autoSttPending.set(activeKey, { sig, token: reqToken });

      try {
        const res = await api.post(`/api/batches/${encodeURIComponent(batchName)}/stt`, {
          scope: "current",
          ordinal: liveOrd,
          auto: true,
        });
        const pending = state.autoSttPending.get(activeKey);
        if (Number(res?.queued || 0) > 0) {
          if (state.currentBatch !== batchName || !state.detail) return;
          const postSeg = _locateLiveSegByKey(activeKey, liveOrd, liveSeg.filename || expectedFilename);
          if (!postSeg) return;
          if (
            pending &&
            pending.token === reqToken &&
            _sttEditSigMatches(_sttEditSignature(_rev(postSeg)), sig)
          ) {
            postSeg.stt_pending = true;
            _renderVirtualRows();
            if (_segSttKey(_seg()) === activeKey) {
              _setSaveIndicator("stt", "STT 识别中…");
            }
            _syncSttButton();
          }
        } else if (pending && pending.token === reqToken) {
          state.autoSttPending.delete(activeKey);
          state.autoSttRequestDraftSeq.delete(activeKey);
        }
      } catch (err) {
        const pending = state.autoSttPending.get(activeKey);
        if (pending && pending.token === reqToken) {
          state.autoSttPending.delete(activeKey);
          state.autoSttRequestDraftSeq.delete(activeKey);
        }
        console.debug("[review] auto edit STT skipped:", err);
      }
    }, Math.max(0, Number(delayMs) || 0));

    state.autoSttTimers.set(segKey, timerId);
  }

  function _isSegTranscriptEmpty(seg) {
    if (!seg) return false;
    const rev = _rev(seg);
    if (rev?.label === "partial") {
      return !String(rev.partial_text ?? "").trim();
    }
    if (_sttEditSignature(rev)) {
      return !String(rev?.revised_text ?? "").trim();
    }
    const revised = rev && rev.revised_text != null ? String(rev.revised_text).trim() : "";
    const text = seg.text != null ? String(seg.text).trim() : "";
    const whisperVal = seg.whisper_text ?? seg.row?.whisper_text;
    const whisper = whisperVal != null ? String(whisperVal).trim() : "";
    return !revised && !text && !whisper;
  }

  function _isSegCurrentSttEligible(seg) {
    return Boolean(seg && !seg.stt_pending && _isSegTranscriptEmpty(seg));
  }

  function _computeSttNeed() {
    const segs = state.detail?.segments || [];
    let missingCount = 0;
    for (const s of segs) {
      if (!_segMatchesActiveSpeaker(s)) continue;
      const lbl = _rev(s)?.label || "";
      if (REJECT_LABELS.has(lbl)) continue;
      if (s.stt_pending) continue;
      if (_isSegTranscriptEmpty(s)) missingCount++;
    }
    const curSeg = _seg();
    const curEmpty = Boolean(curSeg && _isSegCurrentSttEligible(curSeg));
    const curHasEditSig = Boolean(curSeg && _sttEditSignature(_rev(curSeg)));
    return { missingCount, curEmpty, curHasEditSig, curSeg };
  }

  function _syncSttButton() {
    const btn = container.querySelector("#rev-run-stt-btn");
    if (!btn) return;
    if (!state.currentBatch || !state.detail) {
      btn.classList.add("is-hidden");
      btn.disabled = true;
      return;
    }
    const { missingCount, curEmpty, curHasEditSig } = _computeSttNeed();
    if (missingCount === 0 && !curEmpty) {
      btn.classList.add("is-hidden");
      btn.disabled = true;
      return;
    }
    btn.classList.remove("is-hidden");
    const regroupPending = _isRegroupPending();
    btn.disabled = sttTriggerBusy || _isInteractionLocked() || regroupPending;
    if (regroupPending) {
      btn.textContent = missingCount > 1 ? `补跑 STT (${missingCount}句)` : curEmpty && (missingCount === 1 || missingCount === 0) ? "识别本句" : "补跑 STT (1句)";
      btn.title = REGROUP_PENDING_HINT;
    } else if (missingCount > 1) {
      btn.textContent = `补跑 STT (${missingCount}句)`;
      btn.title = "自动识别当前未填台词的保留片段；按住 Shift 仅识别当前句";
    } else if (curEmpty && (missingCount === 1 || missingCount === 0)) {
      btn.textContent = "识别本句";
      btn.title = curHasEditSig ? "重新识别当前生效音频区间的台词" : "识别当前片段台词";
    } else {
      btn.textContent = "补跑 STT (1句)";
      btn.title = "自动识别当前未填台词的保留片段";
    }
  }

  async function triggerBatchStt(scope = "missing_target", ordinal = null) {
    if (!state.currentBatch || sttTriggerBusy || _isInteractionLocked()) return;
    if (_isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }
    const batchName = state.currentBatch;
    const activeSpeaker = String(state.activeSpeaker || "").trim();
    const targetOrd = scope === "current" && ordinal != null ? Number(ordinal) : null;
    const body = { scope };
    if (scope === "missing_target" && activeSpeaker && activeSpeaker !== REMAINING_SPEAKER_KEY) {
      body.speaker = activeSpeaker;
    }
    const initialTargetSeg =
      targetOrd != null ? (state.detail?.segments || []).find((s) => Number(s.ordinal) === targetOrd) : null;
    let targetKey = initialTargetSeg ? _segSttKey(initialTargetSeg) : "";
    const targetFilename = initialTargetSeg?.filename || "";
    if (targetOrd != null) {
      body.ordinal = targetOrd;
      _cancelAutoEditStt(targetKey || targetOrd);
    }
    sttTriggerBusy = true;
    const btn = container.querySelector("#rev-run-stt-btn");
    if (btn) btn.disabled = true;
    let manualEditToken = 0;
    let manualEditSig = "";
    const clearManualPending = () => {
      if (targetKey && manualEditToken && state.autoSttPending.get(targetKey)?.token === manualEditToken) {
        state.autoSttPending.delete(targetKey);
        state.autoSttRequestDraftSeq.delete(targetKey);
      }
    };
    try {
      const saved = await flushPendingSave();
      if (!saved) return;
      const requestDraftSeq = state.transcriptDraftSeq;
      if (targetOrd != null && state.currentBatch === batchName && state.detail) {
        const targetSeg =
          _locateLiveSegByKey(targetKey, targetOrd, targetFilename) ||
          (state.detail.segments || []).find((s) => Number(s.ordinal) === targetOrd);
        if (targetSeg) {
          targetKey = _segSttKey(targetSeg);
          body.ordinal = Number(targetSeg.ordinal);
          const editSig = _sttEditSignature(_rev(targetSeg));
          if (targetKey) {
            state.autoSttRequestDraftSeq.set(targetKey, requestDraftSeq);
            if (editSig) {
              manualEditToken = ++autoSttSeq;
              manualEditSig = editSig;
              state.autoSttPending.set(targetKey, { sig: editSig, token: manualEditToken });
            }
          }
        }
      }
      const res = await api.post(`/api/batches/${encodeURIComponent(batchName)}/stt`, body);
      if (res && res.needs_install) {
        clearManualPending();
        openInstallModal?.(res, {
          onInstalled: () => triggerBatchStt(scope, ordinal),
        });
        return;
      }
      if (res && res.started) {
        const ordSet = new Set(Array.isArray(res.ordinals) ? res.ordinals.map(Number) : []);
        const queued = Number(res.queued ?? ordSet.size);
        if (body.ordinal != null && queued > 0 && ordSet.size === 0) {
          ordSet.add(Number(body.ordinal));
        }
        if (state.currentBatch === batchName && Array.isArray(state.detail?.segments)) {
          for (const s of state.detail.segments) {
            const sOrd = Number(s.ordinal);
            if (!ordSet.has(sOrd)) continue;
            const sKey = _segSttKey(s);
            if (scope === "current") {
              if (manualEditToken) {
                const pending = sKey ? state.autoSttPending.get(sKey) : null;
                if (
                  sKey === targetKey &&
                  pending &&
                  pending.token === manualEditToken &&
                  _sttEditSigMatches(_sttEditSignature(_rev(s)), manualEditSig)
                ) {
                  s.stt_pending = true;
                }
              } else {
                s.stt_pending = true;
              }
            } else if (_isSegTranscriptEmpty(s)) {
              const editSig = _sttEditSignature(_rev(s));
              if (editSig && sKey) {
                const existingPending = state.autoSttPending.get(sKey);
                if (
                  !state.autoSttTimers.has(sKey) &&
                  (!existingPending || _sttEditSigMatches(existingPending.sig, editSig))
                ) {
                  state.autoSttRequestDraftSeq.set(sKey, requestDraftSeq);
                  state.autoSttPending.set(sKey, { sig: editSig, token: existingPending?.token || ++autoSttSeq });
                  s.stt_pending = true;
                }
              } else {
                s.stt_pending = true;
              }
            }
          }
          _renderVirtualRows();
          const curSeg = _seg();
          if (curSeg && ordSet.has(Number(curSeg.ordinal)) && curSeg.stt_pending) {
            _setSaveIndicator("stt", "STT 识别中…");
          }
        }
        if (queued > 0) {
          toast.info(`已提交 ${queued} 句后台台词识别`, 2400);
        } else {
          clearManualPending();
          toast.info("没有需要补跑识别的片段", 2200);
        }
      } else {
        clearManualPending();
      }
    } catch (err) {
      clearManualPending();
      toast.error(`启动台词识别失败：${err.message}`);
    } finally {
      sttTriggerBusy = false;
      _syncSttButton();
    }
  }

  function _syncBatchSelectValue() {
    const sel = container.querySelector("#rev-batch-sel");
    if (!sel) return;
    const cur = state.currentBatch || "";
    if (sel.value !== cur) {
      sel.value = cur;
    }
  }

  async function loadBatchDetail(batchName, options = {}) {
    if (!batchName) return false;
    const opts = options && typeof options === "object" ? options : {};
    const {
      keepSpeaker = false,
      keepOrdinal = null,
      preserveContextPad = null,
      autoPlay = false,
      preserveUndo = false,
      preserveSelection = false,
      ensureVisible = false,
    } = opts;
    const staleRetry = Number.isFinite(Number(opts._staleRetry)) ? Number(opts._staleRetry) : 0;
    const ownedLock = staleRetry === 0;
    if (ownedLock && _isInteractionLocked()) {
      _syncBatchSelectValue();
      return false;
    }

    const isBatchSwitch = Boolean(state.currentBatch && batchName !== state.currentBatch);
    if (ownedLock) {
      state.batchSwitching = true;
      _closeWaveCtxMenu();
      deck.cancelDrag?.();
      deck.pause();
      _syncSegmentOpButtons();
    }

    let reqId = 0;
    try {
      const saved = await flushPendingSave();
      if (!saved) {
        _syncBatchSelectValue();
        toast.error(
          isBatchSwitch
            ? "当前批次标注尚未保存成功，已阻止切换批次，请先重试保存"
            : "当前批次标注保存失败，已取消刷新以免丢失修改",
          5200
        );
        return false;
      }
      if (!(await flushSeedSaves())) {
        _syncBatchSelectValue();
        toast.error(
          isBatchSwitch
            ? "选种状态保存存在失败，已阻止切换批次，请确认后重试"
            : "选种状态保存存在失败，已取消刷新，请确认后重试",
          5200
        );
        return false;
      }
      if (batchName !== state.currentBatch) {
        _clearAllAutoEditSttTimers({ clearTracking: true });
      }
      deck.stop();
      reqId = ++state.detailReqSeq;
      const saveSeqAtStart = state.reviewSaveSeq;
      const detail = await api.get(`/api/batches/${encodeURIComponent(batchName)}`);
      if (reqId !== state.detailReqSeq) return false;
      if (batchName === state.currentBatch && state.reviewSaveSeq !== saveSeqAtStart) {
        if (staleRetry < 2) {
          return await loadBatchDetail(batchName, { ...opts, _staleRetry: staleRetry + 1 });
        }
        return false;
      }
      _applyBatchDetail(detail, {
        keepSpeaker,
        keepOrdinal,
        preserveContextPad,
        autoPlay,
        preserveUndo,
        preserveSelection,
        ensureVisible,
        _fromLoadDetail: true,
      });
      _syncBatchSelectValue();
      return true;
    } catch (err) {
      if (reqId && reqId !== state.detailReqSeq) return false;
      _syncBatchSelectValue();
      toast.error(`加载批次「${batchName}」失败：${err.message}`);
      return false;
    } finally {
      if (ownedLock) {
        state.batchSwitching = false;
        _syncBatchSelectValue();
        _syncSegmentOpButtons();
      }
    }
  }

  function _applyBatchDetail(
    detail,
    {
      keepSpeaker = false,
      keepOrdinal = null,
      preserveContextPad = null,
      autoPlay = false,
      preserveUndo = false,
      preserveSelection = false,
      ensureVisible = false,
      discardLocalDraft = false,
      _fromLoadDetail = false,
      requestSaveSeq = null,
    } = {}
  ) {
    _closeWaveCtxMenu();
    if (!_fromLoadDetail) {
      state.detailReqSeq += 1;
    }
    const batchChanged = state.currentBatch !== detail.name;
    if (batchChanged) {
      _resetSeedSaveTracking();
      _clearAllAutoEditSttTimers({ clearTracking: true });
    }
    const prevSegs = state.detail?.segments || [];
    const prevSelectedOrdinals = new Set();
    let prevAnchorOrdinal = null;
    if (!batchChanged && preserveSelection) {
      for (const idx of state.selectedSegIndices) {
        const s = prevSegs[idx];
        if (s && s.ordinal != null) prevSelectedOrdinals.add(Number(s.ordinal));
      }
      if (state.lastAnchorSegIdx >= 0 && prevSegs[state.lastAnchorSegIdx]?.ordinal != null) {
        prevAnchorOrdinal = Number(prevSegs[state.lastAnchorSegIdx].ordinal);
      }
    }

    // Protect any unsaved local transcript draft that arrived while detail fetch was in flight
    let pendingDraft = null;
    const hasUnsavedTranscript = state.transcriptDraftSeq > state.transcriptSavedSeq;
    if (!batchChanged && !discardLocalDraft && hasUnsavedTranscript) {
      const dirtyOrd = state.transcriptDraftOrd ?? state.transcriptDirtyOrd;
      if (dirtyOrd !== null && dirtyOrd !== undefined) {
        const dirtyKey = String(dirtyOrd);
        const localRev = state.reviews[dirtyKey];
        if (localRev && typeof localRev === "object") {
          const prevSeg = prevSegs.find((s) => Number(s.ordinal) === Number(dirtyOrd));
          const draftEntry = JSON.parse(JSON.stringify(localRev));
          if (!draftEntry.filename && prevSeg?.filename) {
            draftEntry.filename = prevSeg.filename;
          }
          pendingDraft = {
            ordinal: Number(dirtyOrd),
            key: dirtyKey,
            entry: draftEntry,
            hadTimer: state.saveTimer !== null,
            hasUnsavedTranscript,
            draftSeq: state.transcriptDraftSeq,
          };
        }
      }
    }

    state.currentBatch = detail.name;
    const summaryRow = state.batches.find((b) => b.name === detail.name);
    if (summaryRow) {
      state.loadedBatchSummarySig = _batchSummarySignature(summaryRow);
    } else if (batchChanged) {
      state.loadedBatchSummarySig = "";
    }
    state.detail = detail;
    state.reviews = detail.reviews ? JSON.parse(JSON.stringify(detail.reviews)) : {};
    state.seedOverrides =
      detail.seed_overrides && typeof detail.seed_overrides === "object"
        ? JSON.parse(JSON.stringify(detail.seed_overrides))
        : {};
    if (batchChanged || !preserveUndo) {
      state.undoStack = [];
      const rawUndoDepth = Number(detail.undo_depth || 0);
      const serverUndoDepth = Number.isFinite(rawUndoDepth)
        ? Math.min(MAX_UNDO, Math.max(0, Math.floor(rawUndoDepth)))
        : 0;
      for (let i = 0; i < serverUndoDepth; i++) {
        state.undoStack.push({
          kind: "batch_edit",
          label: "片段修改",
          prevOrdinal: null,
          prevSpeaker: undefined,
          affectedPaths: [],
        });
      }
    }

    state.selectedSegIndices.clear();
    state.lastAnchorSegIdx = -1;
    if (!batchChanged && preserveSelection && prevSelectedOrdinals.size > 0) {
      const nextSegs = detail.segments || [];
      const ordToIdx = new Map();
      for (let i = 0; i < nextSegs.length; i++) {
        if (nextSegs[i]?.ordinal != null) ordToIdx.set(Number(nextSegs[i].ordinal), i);
      }
      for (const ord of prevSelectedOrdinals) {
        const mapped = ordToIdx.get(ord);
        if (mapped !== undefined) state.selectedSegIndices.add(mapped);
      }
      if (prevAnchorOrdinal !== null && ordToIdx.has(prevAnchorOrdinal)) {
        state.lastAnchorSegIdx = ordToIdx.get(prevAnchorOrdinal);
      }
    }

    state.hoveredNeighborSegIdx = -1;
    state.transcriptDirtyOrd = null;
    if (batchChanged || discardLocalDraft) {
      state.transcriptDraftOrd = null;
      state.transcriptSavedSeq = state.transcriptDraftSeq;
      state.reviewSavedSeq = state.reviewDirtySeq;
      state.recentSavedTranscripts.clear();
      state.manualTextVersions.clear();
    }
    if (!batchChanged && (state.autoSttPending.size > 0 || state.autoSttRequestDraftSeq.size > 0)) {
      const liveKeys = new Set((detail.segments || []).map(_segSttKey).filter(Boolean));
      for (const key of [...state.autoSttPending.keys()]) {
        if (!liveKeys.has(key)) state.autoSttPending.delete(key);
      }
      for (const key of [...state.autoSttRequestDraftSeq.keys()]) {
        if (!liveKeys.has(key)) state.autoSttRequestDraftSeq.delete(key);
      }
    }
    const recentSavedAppliedKeys = new Set();
    let mergedPendingDraftKey = "";
    if (
      !batchChanged &&
      !discardLocalDraft &&
      requestSaveSeq !== null &&
      requestSaveSeq !== undefined &&
      state.reviewSaveSeq > requestSaveSeq &&
      state.recentSavedTranscripts.size > 0
    ) {
      const segByKey = new Map();
      for (const s of detail.segments || []) {
        if (s && s.ordinal != null) {
          segByKey.set(`${Number(s.ordinal)}\0${String(s.filename || "")}`, s);
        }
      }
      for (const entry of state.recentSavedTranscripts.values()) {
        if (!entry || entry.saveSeq <= requestSaveSeq) continue;
        const matchKey = `${Number(entry.ordinal)}\0${String(entry.filename || "")}`;
        const targetSeg = segByKey.get(matchKey);
        if (!targetSeg) continue;
        const sKey = _segSttKey(targetSeg);
        if (sKey) recentSavedAppliedKeys.add(sKey);
        const key = String(targetSeg.ordinal);
        const srvRev =
          state.reviews[key] && typeof state.reviews[key] === "object"
            ? state.reviews[key]
            : {
                ordinal: targetSeg.ordinal,
                filename: targetSeg.filename,
              };
        if (entry.value !== undefined && srvRev[entry.field] !== entry.value) {
          const mergedRev = { ...srvRev, [entry.field]: entry.value };
          if (entry.field === "partial_text") {
            delete mergedRev.partial_texts;
            delete mergedRev.partial_stt_auto;
          } else if (entry.field === "revised_text") {
            delete mergedRev.boundary_stt_auto;
          }
          state.reviews[key] = mergedRev;
        }
      }
    }
    if (pendingDraft) {
      const targetSeg = (detail.segments || []).find(
        (s) =>
          Number(s.ordinal) === pendingDraft.ordinal &&
          (!pendingDraft.entry.filename || s.filename === pendingDraft.entry.filename)
      );
      if (targetSeg) {
        const srvRev = state.reviews[pendingDraft.key] || {
          ordinal: targetSeg.ordinal,
          filename: targetSeg.filename,
        };
        const isPartial = srvRev.label === "partial" || pendingDraft.entry.label === "partial";
        const field = isPartial ? "partial_text" : "revised_text";
        const localVal = pendingDraft.entry[field];
        const srvVal = srvRev[field];
        if (localVal !== undefined) {
          mergedPendingDraftKey = _segSttKey(targetSeg);
        }
        if (localVal !== undefined && localVal !== srvVal) {
          const mergedRev = { ...srvRev, [field]: localVal };
          if (isPartial) {
            delete mergedRev.partial_texts;
            delete mergedRev.partial_stt_auto;
          } else {
            delete mergedRev.boundary_stt_auto;
          }
          state.reviews[pendingDraft.key] = mergedRev;
          state.transcriptDirtyOrd = pendingDraft.ordinal;
          state.transcriptDraftOrd = pendingDraft.ordinal;
          const draftDirtySeq = _markReviewDirty();
          _markManualTextDirty(pendingDraft.ordinal, draftDirtySeq);
          scheduleSaveReviews(350);
        } else if (pendingDraft.hasUnsavedTranscript) {
          state.transcriptSavedSeq = Math.max(state.transcriptSavedSeq, pendingDraft.draftSeq);
          if (state.transcriptDraftSeq === state.transcriptSavedSeq) {
            state.transcriptDraftOrd = null;
          }
        }
      } else {
        if (pendingDraft.hasUnsavedTranscript || pendingDraft.hadTimer) {
          const sameOrdSeg = (detail.segments || []).find((s) => Number(s.ordinal) === pendingDraft.ordinal);
          toast.warn(
            sameOrdSeg
              ? `#${_padOrd(pendingDraft.ordinal)} 已变更为其他音频文件，未保存的台词草稿未覆盖到新片段`
              : `#${_padOrd(pendingDraft.ordinal)} 已被更新或移除，未保存的台词草稿未覆盖到新片段`,
            4200
          );
        }
        state.transcriptSavedSeq = Math.max(state.transcriptSavedSeq, pendingDraft.draftSeq);
        if (state.transcriptDraftSeq === state.transcriptSavedSeq) {
          state.transcriptDraftOrd = null;
        }
      }
    }

    if (batchChanged || !(detail.segments || []).length || detail.regroup_pending === true) {
      state.seedMode = false;
      if (state.filter === "seeds") state.filter = "all";
    }
    if (detail.regroup_pending === true && state.markMode) {
      _setToolMode(null);
    }
    if (batchChanged) {
      state.recentSttByFile.clear();
    } else if (state.recentSttByFile.size > 0) {
      const now = Date.now();
      for (const [k, rec] of [...state.recentSttByFile.entries()]) {
        if (now - rec.ts > 15000 || rec.ev?.batch !== detail.name) {
          state.recentSttByFile.delete(k);
          continue;
        }
        const matchedIdx = _findSegmentIndexForSttEvent(rec.ev);
        if (matchedIdx >= 0) {
          const s = detail.segments[matchedIdx];
          const sOrd = Number(s.ordinal);
          const sKey = _segSttKey(s);
          const recTarget = rec.ev.target_field || "text";
          const manualSeq = (sKey && state.manualEditSeqBySeg.get(sKey)) || 0;
          const editedAfterEvent = rec.draftSeq != null && manualSeq > rec.draftSeq;
          const hasPendingManualText = Number.isFinite(sOrd) && state.manualTextVersions.has(sOrd);
          const blockedByLocalManual =
            Boolean(rec.blockedManual) ||
            hasPendingManualText ||
            (mergedPendingDraftKey && sKey === mergedPendingDraftKey) ||
            (sKey && recentSavedAppliedKeys.has(sKey)) ||
            editedAfterEvent;
          if (recTarget === "revised_text" || recTarget === "partial_text") {
            const ordStr = String(s.ordinal);
            const localSig = _sttEditSignature(_rev(s));
            const sigMatches = _sttEditSigMatches(localSig, rec.ev.edit_sig);
            const pendingInfo = sKey ? state.autoSttPending.get(sKey) : undefined;
            const hasNewerPending = Boolean(
              pendingInfo &&
                pendingInfo.sig &&
                rec.ev.edit_sig != null &&
                rec.ev.edit_sig !== "" &&
                !_sttEditSigMatches(pendingInfo.sig, rec.ev.edit_sig)
            );
            if (rec.ev.status === "running" && sigMatches) {
              s.stt_pending = true;
            } else if (rec.ev.status === "done" && !hasNewerPending) {
              if (sKey && pendingInfo && (!rec.ev.edit_sig || _sttEditSigMatches(pendingInfo.sig, rec.ev.edit_sig))) {
                state.autoSttPending.delete(sKey);
                state.autoSttRequestDraftSeq.delete(sKey);
              }
              if (sigMatches) {
                if (!blockedByLocalManual) {
                  const nextText = String(rec.ev.text || "");
                  const srvRev = state.reviews[ordStr];
                  const samePartialTexts =
                    recTarget !== "partial_text" ||
                    (!Array.isArray(rec.ev.partial_texts)
                      ? !Array.isArray(srvRev?.partial_texts)
                      : JSON.stringify(srvRev?.partial_texts || null) === JSON.stringify(rec.ev.partial_texts));
                  const alreadyApplied = Boolean(
                    srvRev &&
                      (recTarget === "revised_text"
                        ? srvRev.revised_text === nextText && Boolean(srvRev.boundary_stt_auto)
                        : srvRev.partial_text === nextText && Boolean(srvRev.partial_stt_auto) && samePartialTexts)
                  );
                  if (!alreadyApplied) {
                    const rev =
                      srvRev && typeof srvRev === "object"
                        ? srvRev
                        : { ordinal: s.ordinal, filename: s.filename };
                    if (!rev.filename && s.filename) rev.filename = s.filename;
                    if (recTarget === "revised_text") {
                      rev.revised_text = nextText;
                      rev.boundary_stt_auto = true;
                    } else {
                      rev.partial_text = nextText;
                      rev.partial_stt_auto = true;
                      if (Array.isArray(rec.ev.partial_texts)) {
                        rev.partial_texts = rec.ev.partial_texts;
                      } else {
                        delete rev.partial_texts;
                      }
                    }
                    state.reviews[ordStr] = rev;
                  }
                }
                s.stt_pending = false;
              } else if (!localSig) {
                s.stt_pending = false;
              }
            } else if ((rec.ev.status === "cancelled" || rec.ev.status === "error") && !hasNewerPending) {
              if (sKey && pendingInfo && (!rec.ev.edit_sig || _sttEditSigMatches(pendingInfo.sig, rec.ev.edit_sig))) {
                state.autoSttPending.delete(sKey);
                state.autoSttRequestDraftSeq.delete(sKey);
              }
              s.stt_pending = false;
            }
          } else if (rec.ev.status === "running" && !s.text) {
            s.stt_pending = true;
          } else if (rec.ev.status === "done") {
            s.stt_pending = false;
            if (!blockedByLocalManual) {
              const nextText = String(rec.ev.text || "");
              s.text = nextText;
              s.raw_text = nextText;
              if (s.row && typeof s.row === "object") s.row.text = nextText;
              if (rec.ev.language) {
                s.language = rec.ev.language;
                if (s.row && typeof s.row === "object") s.row.language = rec.ev.language;
              }
              const rev = _rev(s);
              if (
                nextText &&
                rev &&
                rev.revised_text !== undefined &&
                rev.revised_text !== null &&
                String(rev.revised_text).trim() === ""
              ) {
                delete rev.revised_text;
              }
            }
          } else if (rec.ev.status === "error" || rec.ev.status === "cancelled") {
            s.stt_pending = false;
          }
          state.recentSttByFile.delete(k);
        }
      }
    }
    _syncUndoButton();

    const spkNames = new Set((detail.speakers || []).map((s) => s.speaker_label).filter(Boolean));
    const hasRemainingPool = spkNames.size > 0 && _remainingSegments(detail.segments).length > 0;
    if (
      !keepSpeaker ||
      (state.activeSpeaker &&
        !(state.activeSpeaker === REMAINING_SPEAKER_KEY ? hasRemainingPool : spkNames.has(state.activeSpeaker)))
    ) {
      state.activeSpeaker = "";
    }
    if (state.seedMode && spkNames.size > 0 && _isNonSeedableSpeaker(state.activeSpeaker)) {
      state.seedMode = false;
      if (state.filter === "seeds") state.filter = "all";
    }
    if (ensureVisible && keepOrdinal !== null && keepOrdinal !== undefined) {
      const targetSeg = (detail.segments || []).find((s) => Number(s.ordinal) === Number(keepOrdinal));
      if (targetSeg) {
        if (state.activeSpeaker && !_segMatchesActiveSpeaker(targetSeg)) {
          state.activeSpeaker = spkNames.has(targetSeg.speaker_label)
            ? targetSeg.speaker_label
            : hasRemainingPool && _isRemainingSegment(targetSeg)
            ? REMAINING_SPEAKER_KEY
            : "";
        }
        if (state.seedMode && (_isNonSeedableSpeaker(state.activeSpeaker) || !targetSeg.is_seed)) {
          state.seedMode = false;
          if (state.filter === "seeds") state.filter = "all";
        }
        if (state.filter !== "all" && !_matchesFilter(targetSeg, state.filter)) {
          state.filter = "all";
        }
        const q = state.search.trim().toLowerCase();
        if (q) {
          const hay = `${targetSeg.ordinal} #${targetSeg.ordinal} ${targetSeg.speaker_label || ""} ${targetSeg.filename || ""} ${_displayText(targetSeg)}`.toLowerCase();
          if (!hay.includes(q)) {
            state.search = "";
            const searchInput = container.querySelector("#rev-search-input");
            if (searchInput) searchInput.value = "";
          }
        }
      }
    }

    // Auto-select language hint from batch (supports all 100 Whisper languages)
    const expLangSel = container.querySelector("#exp-lang");
    if (expLangSel) {
      const sovitsLangMap = { ja: "JA", zh: "ZH", en: "EN", ko: "KO", yue: "YUE" };
      const uniqueLangs = [
        ...new Set(
          (Array.isArray(detail.languages) ? detail.languages : [])
            .map((x) => String(x || "").trim().toLowerCase())
            .filter((x) => x && x !== "auto")
        ),
      ];
      if (uniqueLangs.length === 1) {
        const mapped = sovitsLangMap[uniqueLangs[0]];
        if (mapped) {
          expLangSel.value = mapped;
          expLangSel.title = `已按批次语种自动选择 ${mapped}`;
        } else {
          expLangSel.value = "auto";
          const info = _formatLanguageDisplay(uniqueLangs[0]);
          expLangSel.title = `检测到语种 ${info ? info.label : uniqueLangs[0].toUpperCase()}（非 GPT-SoVITS 5 语种，导出自动设为 auto 保留原语种）`;
        }
      } else if (uniqueLangs.length > 1) {
        expLangSel.value = "auto";
        expLangSel.title = `检测到多语种（${uniqueLangs.map((c) => c.toUpperCase()).join(" / ")}），导出自动设为 auto`;
      } else {
        expLangSel.title = "导出语种标记（选 auto 时保留各句检测语种）";
      }
    }

    _syncExportSpeakerState();
    _syncExportVideoState({ resetChecked: batchChanged });
    if (state.seedMode) _syncSeedExportName();
    _renderSpeakerStrip();
    _renderFilterChips();
    _renderDecisionGrid();
    _renderExportFooter();
    _renderMultiSelectBar();
    _rebuildFiltered(false);

    let nextIdx = -1;
    if (keepOrdinal !== null && keepOrdinal !== undefined) {
      nextIdx = detail.segments.findIndex((s) => Number(s.ordinal) === Number(keepOrdinal));
    }
    if (nextIdx >= 0 && state.activeSpeaker === REMAINING_SPEAKER_KEY && !state.filteredIndices.includes(nextIdx)) {
      nextIdx = -1;
    }
    if (nextIdx < 0 && state.filteredIndices.length > 0) {
      nextIdx = state.filteredIndices[0];
    }
    state.currentSegIndex = nextIdx;
    _renderAll();
    if (nextIdx >= 0) {
      selectSegment(nextIdx, autoPlay, { overridePad: preserveContextPad, force: true });
    } else {
      deck.setNeighbors([]);
      deck.load({ path: "" });
      _syncVideoSource(null);
    }
  }

  function _syncExportSpeakerState() {
    const onlyWrap = container.querySelector("#exp-only-spk-wrap");
    const onlyChk = container.querySelector("#exp-only-spk");
    const spkInput = container.querySelector("#exp-speaker");
    if (state.activeSpeaker && state.activeSpeaker !== REMAINING_SPEAKER_KEY) {
      onlyWrap.classList.remove("is-hidden");
      if (onlyChk) onlyChk.checked = true;
      if (state.activeSpeaker !== "_minor_speakers") {
        spkInput.value = state.activeSpeaker;
      }
    } else {
      onlyWrap.classList.add("is-hidden");
    }
  }

  function _syncExportVideoState({ resetChecked = false } = {}) {
    const wrap = container.querySelector("#exp-video-clips-wrap");
    const chk = container.querySelector("#exp-video-clips");
    if (!wrap || !chk) return;
    const batchHasVideo = Boolean(state.detail?.batch_has_video);
    chk.disabled = !batchHasVideo;
    if (!batchHasVideo || resetChecked) {
      chk.checked = false;
    }
    wrap.classList.toggle("is-disabled", !batchHasVideo);
    wrap.title = batchHasVideo
      ? "为导出的数据集同步裁切对应 .mp4 视频片段（纯音频句自动跳过）"
      : "当前批次均为纯音频输入，无视频源可导出";
  }

  function _setSelectNumericOption(sel, rawVal, fallback) {
    if (!sel) return;
    const parsed = Number(rawVal);
    const num = Number.isFinite(parsed) ? Math.round(parsed) : fallback;
    const strVal = String(num);
    let opt = [...sel.options].find((o) => o.value === strVal);
    if (!opt) {
      opt = document.createElement("option");
      opt.value = strVal;
      opt.textContent = `${strVal}ms`;
      sel.appendChild(opt);
    }
    sel.value = strVal;
  }

  function _buildMsOptions(presets, rawVal, fallback) {
    const parsed = Number(rawVal);
    const current = Number.isFinite(parsed) ? Math.round(parsed) : fallback;
    const values = presets.includes(current) ? presets : [...presets, current].sort((a, b) => a - b);
    return values
      .map((v) => `<option value="${v}" ${v === current ? "selected" : ""}>${v}ms</option>`)
      .join("");
  }

  function _syncExportEdgeControls() {
    _setSelectNumericOption(container.querySelector("#exp-fade-ms"), store.settings.export_fade_ms, 30);
    _setSelectNumericOption(container.querySelector("#exp-pad-ms"), store.settings.export_pad_ms, 50);
  }

  function _scopedSegments() {
    const segs = state.detail?.segments || [];
    if (!state.activeSpeaker) return segs;
    return segs.filter((s) => _segMatchesActiveSpeaker(s));
  }

  function _defaultSeedSpeakerName() {
    const spk = !_isNonSeedableSpeaker(state.activeSpeaker) ? state.activeSpeaker : "";
    return (
      spk ||
      (state.detail?.default_speaker_name || "").trim() ||
      container.querySelector("#exp-speaker")?.value?.trim() ||
      "target"
    );
  }

  function _syncSeedExportName() {
    const input = container.querySelector("#seed-exp-name");
    if (input) input.value = _defaultSeedSpeakerName();
  }

  function _updateSeedStats() {
    const statEl = container.querySelector("#seed-exp-stat");
    if (!statEl) return;
    const picked = _scopedSegments().filter((s) => Boolean(s.is_seed));
    const totalSec = picked.reduce((sum, s) => sum + _getEffectiveSegmentDuration(s), 0);
    statEl.textContent = `已选 ${picked.length} 句 · ${totalSec.toFixed(1)}s`;
  }

  function _renderFilterChips() {
    const chipsEl = container.querySelector("#rev-filter-chips");
    if (!chipsEl) return;
    const fc = state.filterCounts || {};
    if (state.seedMode) {
      chipsEl.innerHTML = `
        <button class="filter-chip ${state.filter === "all" ? "is-active" : ""}" data-filter="all" type="button">全部候选 <span class="filter-chip-count mono" data-fc="all">${fc.all ?? 0}</span></button>
        <button class="filter-chip ${state.filter === "seeds" ? "is-active" : ""}" data-filter="seeds" type="button">已选种子 <span class="filter-chip-count mono" data-fc="seeds">${fc.seeds ?? 0}</span></button>
      `;
    } else if (_isSpeakerAttributionView()) {
      chipsEl.innerHTML = `
        <button class="filter-chip ${state.filter === "all" ? "is-active" : ""}" data-filter="all" type="button">全部 <span class="filter-chip-count mono" data-fc="all">${fc.all ?? 0}</span></button>
        <button class="filter-chip ${state.filter === "unreviewed" ? "is-active" : ""}" data-filter="unreviewed" type="button">未标记 <span class="filter-chip-count mono" data-fc="unreviewed">${fc.unreviewed ?? 0}</span></button>
        <button class="filter-chip ${state.filter === "correct" ? "is-active" : ""}" data-filter="correct" type="button">已确认人物 <span class="filter-chip-count mono" data-fc="correct">${fc.correct ?? 0}</span></button>
        <button class="filter-chip ${state.filter === "rejected" ? "is-active" : ""}" data-filter="rejected" type="button">重叠/剔除 <span class="filter-chip-count mono" data-fc="rejected">${fc.rejected ?? 0}</span></button>
        <button class="filter-chip ${state.filter === "partial" ? "is-active" : ""}" data-filter="partial" type="button">部分 <span class="filter-chip-count mono" data-fc="partial">${fc.partial ?? 0}</span></button>
        <button class="filter-chip ${state.filter === "borderline" ? "is-active" : ""}" data-filter="borderline" type="button">边界抽检 <span class="filter-chip-count mono" data-fc="borderline">${fc.borderline ?? 0}</span></button>
      `;
    } else {
      chipsEl.innerHTML = `
        <button class="filter-chip ${state.filter === "all" ? "is-active" : ""}" data-filter="all" type="button">全部 <span class="filter-chip-count mono" data-fc="all">${fc.all ?? 0}</span></button>
        <button class="filter-chip ${state.filter === "unreviewed" ? "is-active" : ""}" data-filter="unreviewed" type="button">未审 <span class="filter-chip-count mono" data-fc="unreviewed">${fc.unreviewed ?? 0}</span></button>
        <button class="filter-chip ${state.filter === "correct" ? "is-active" : ""}" data-filter="correct" type="button">目标 <span class="filter-chip-count mono" data-fc="correct">${fc.correct ?? 0}</span></button>
        <button class="filter-chip ${state.filter === "rejected" ? "is-active" : ""}" data-filter="rejected" type="button">非目标/剔除 <span class="filter-chip-count mono" data-fc="rejected">${fc.rejected ?? 0}</span></button>
        <button class="filter-chip ${state.filter === "partial" ? "is-active" : ""}" data-filter="partial" type="button">部分 <span class="filter-chip-count mono" data-fc="partial">${fc.partial ?? 0}</span></button>
        <button class="filter-chip ${state.filter === "borderline" ? "is-active" : ""}" data-filter="borderline" type="button">边界抽检 <span class="filter-chip-count mono" data-fc="borderline">${fc.borderline ?? 0}</span></button>
      `;
    }
  }

  function _openAllSpkSelectPicker({ warnIfEmpty = true } = {}) {
    if (!_seg()) return false;
    if (!_isBatchStructureEditable()) {
      if (warnIfEmpty) {
        toast.warn(_structEditLockHint());
      }
      return false;
    }
    const sel = container.querySelector("#rev-allspk-select");
    if (!sel) return false;
    if (sel.disabled || !_concreteSpeakers().length) {
      if (warnIfEmpty) {
        toast.info("当前批次暂无可选具体人物", 1800);
      }
      return false;
    }
    _clearAllSpkSelectBlur();
    sel.focus();
    try {
      sel.showPicker?.();
    } catch {
      // Some environments restrict programmatic showPicker; focus is already set
    }
    return true;
  }

  function _handleAllSpkConfirmAction() {
    const seg = _seg();
    if (!seg) return;
    if (_isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }
    const rev = _rev(seg);
    if (_hasConcreteSpeakerAttribution(seg, rev)) {
      assignOrConfirmSpeakerInAllView(seg.speaker_label);
      return;
    }
    if (!_isBatchStructureEditable()) {
      toast.warn(_structEditLockHint());
      return;
    }
    _openAllSpkSelectPicker({ warnIfEmpty: false });
    toast.info(
      _concreteSpeakers().length ? "请先在下拉框中选择归属人物" : "当前批次暂无可选具体人物",
      1800
    );
  }

  function _syncDecisionGridState(seg = _seg(), { allowRender = true } = {}) {
    const rev = _rev(seg) || {};
    if (state.seedMode) {
      container.querySelectorAll("#rev-decision-grid [data-seed-action]").forEach((btn) => {
        const want = btn.dataset.seedAction === "keep";
        btn.classList.toggle("is-selected", Boolean(seg && seg.is_seed) === want);
      });
      return;
    }
    if (_isSpeakerAttributionView()) {
      let pad = container.querySelector("#rev-allspk-pad");
      if (!pad && allowRender) {
        _renderDecisionGrid();
        pad = container.querySelector("#rev-allspk-pad");
      }
      if (pad) {
        const hasAttr = _hasConcreteSpeakerAttribution(seg, rev);
        const activeSpk = _attributedActiveSpeakerInAllView(seg, rev);
        const curSpk = hasAttr ? String(seg.speaker_label).trim() : "";
        const isPartial = rev.label === "partial";
        pad.classList.toggle("is-active", Boolean(activeSpk));
        pad.classList.toggle("is-unattributed", !hasAttr);

        const confirmBtn = pad.querySelector("[data-allspk-confirm]");
        const statusEl = pad.querySelector(".allspk-status-text");
        if (statusEl) {
          statusEl.textContent = activeSpk ? "✓ 已归属" : hasAttr ? "确认归属" : "未归属";
        }
        if (confirmBtn) {
          confirmBtn.title = activeSpk
            ? isPartial
              ? `当前已归属「${activeSpk}」并含部分混入（如需去掉混入请点「清除混入」）`
              : `已确认为「${activeSpk}」（再次按 1 或点击可取消确认）`
            : hasAttr
            ? `确认归属为「${curSpk}」（快捷键 1）`
            : "当前未归属具体人物，请按 1/2 或在下方下拉框选择人物";
        }

        const sel = pad.querySelector("#rev-allspk-select");
        const pickBtn = pad.querySelector("[data-allspk-pick]");
        const structEditable = _isBatchStructureEditable();
        const structHint = _structEditLockHint();
        const locked = _isInteractionLocked();
        if (pickBtn) {
          pickBtn.disabled = locked || !structEditable;
          pickBtn.title = !structEditable && state.detail ? structHint : "按 2 或点击展开人物下拉框";
        }
        if (sel) {
          const concreteSpeakers = _concreteSpeakers();
          const hasConcreteList = concreteSpeakers.length > 0;
          Array.from(sel.options).forEach((opt) => {
            if (opt.dataset.fallbackSpk === "1" && (!hasAttr || opt.value !== curSpk)) {
              opt.remove();
            }
          });
          const placeholder = Array.from(sel.options).find((o) => o.value === "");
          if (!hasAttr) {
            const placeholderText = hasConcreteList ? "未归属 · 请选择人物" : "未归属 · 暂无可选人物";
            if (!placeholder) {
              const opt = document.createElement("option");
              opt.value = "";
              opt.disabled = true;
              opt.textContent = placeholderText;
              sel.insertBefore(opt, sel.firstChild);
            } else if (placeholder.textContent !== placeholderText) {
              placeholder.textContent = placeholderText;
            }
            sel.disabled = !hasConcreteList || locked || !structEditable;
            sel.value = "";
          } else {
            if (placeholder) placeholder.remove();
            if (!Array.from(sel.options).some((o) => o.value === curSpk)) {
              const opt = document.createElement("option");
              opt.value = curSpk;
              opt.dataset.fallbackSpk = "1";
              opt.textContent = curSpk;
              sel.appendChild(opt);
            }
            sel.disabled = locked || !structEditable;
            if (sel.value !== curSpk) {
              sel.value = curSpk;
            }
          }
          sel.title = !structEditable && state.detail ? structHint : "";
        }
      }
    }
    container.querySelectorAll("#rev-decision-grid [data-label]").forEach((btn) => {
      btn.classList.toggle("is-active", Boolean(rev.label) && btn.dataset.label === rev.label);
    });
  }

  function _renderDecisionGrid() {
    const grid = container.querySelector("#rev-decision-grid");
    if (!grid) return;
    const allSpkMode = !state.seedMode && _isSpeakerAttributionView();
    grid.classList.toggle("is-seed-grid", state.seedMode);
    grid.classList.toggle("is-all-speakers-grid", allSpkMode);
    if (state.seedMode) {
      const seg = _seg();
      grid.innerHTML = `
        <button class="decision-pad ${seg && seg.is_seed === true ? "is-selected" : ""}" data-seed-action="keep" type="button">
          <div class="decision-pad-top">
            <span class="kbd">1</span>
            <span class="decision-pad-dot" aria-hidden="true"></span>
          </div>
          <div class="decision-pad-label">设为种子</div>
        </button>
        <button class="decision-pad ${seg && seg.is_seed === false ? "is-selected" : ""}" data-seed-action="remove" type="button">
          <div class="decision-pad-top">
            <span class="kbd">2</span>
            <span class="decision-pad-dot" aria-hidden="true"></span>
          </div>
          <div class="decision-pad-label">移出种子</div>
        </button>
      `;
    } else if (allSpkMode) {
      const seg = _seg();
      const rev = _rev(seg) || {};
      const hasAttr = _hasConcreteSpeakerAttribution(seg, rev);
      const activeSpk = _attributedActiveSpeakerInAllView(seg, rev);
      const curSpk = hasAttr ? String(seg.speaker_label).trim() : "";
      const speakers = _concreteSpeakers();
      const placeholderOption = !hasAttr
        ? `<option value="" disabled selected>${speakers.length ? "未归属 · 请选择人物" : "未归属 · 暂无可选人物"}</option>`
        : "";
      const speakerOptions = speakers
        .map((s) => {
          const cnt = s.reviewable_count ?? s.accepted_count ?? 0;
          const isSel = hasAttr && s.speaker_label === curSpk;
          return `<option value="${escapeHtml(s.speaker_label)}"${isSel ? " selected" : ""}>${escapeHtml(s.speaker_label)} (${cnt}句)</option>`;
        })
        .join("");
      const fallbackOption =
        hasAttr && !speakers.some((s) => s.speaker_label === curSpk)
          ? `<option value="${escapeHtml(curSpk)}" data-fallback-spk="1" selected>${escapeHtml(curSpk)}</option>`
          : "";
      const statusText = activeSpk ? "✓ 已归属" : hasAttr ? "确认归属" : "未归属";
      const speakerPadHtml = `
        <div class="decision-pad allspk-speaker-pad${activeSpk ? " is-active" : ""}${!hasAttr ? " is-unattributed" : ""}" id="rev-allspk-pad">
          <div class="allspk-pad-top">
            <button class="allspk-confirm-trigger" data-allspk-confirm="1" type="button">
              <span class="kbd">1</span>
              <span class="allspk-status-text">${statusText}</span>
            </button>
            <button class="allspk-pick-trigger" data-allspk-pick="1" type="button" title="按 2 或点击展开人物下拉框">
              <span class="kbd">2</span>
              <span>选人物</span>
            </button>
          </div>
          <select class="select allspk-speaker-select" id="rev-allspk-select" aria-label="选择归属人物"${!speakers.length && !hasAttr ? " disabled" : ""}>
            ${placeholderOption}${speakerOptions}${fallbackOption}
          </select>
        </div>
      `;
      const defectHtml = ALL_SPEAKERS_DEFECT_DECISIONS.map(
        (d) => `
          <button class="decision-pad ${Boolean(rev.label) && rev.label === d.label ? "is-active" : ""}" data-label="${d.label}" type="button">
            <div class="decision-pad-top">
              <span class="kbd">${d.key}</span>
              <span class="decision-pad-dot" aria-hidden="true"></span>
            </div>
            <div class="decision-pad-label">${d.text}</div>
          </button>`
      ).join("");
      grid.innerHTML = speakerPadHtml + defectHtml;
      _syncDecisionGridState(seg, { allowRender: false });
    } else {
      const seg = _seg();
      const rev = _rev(seg) || {};
      grid.innerHTML = DECISIONS.map(
        (d) => `
          <button class="decision-pad ${Boolean(rev.label) && rev.label === d.label ? "is-active" : ""}" data-label="${d.label}" type="button">
            <div class="decision-pad-top">
              <span class="kbd">${d.key}</span>
              <span class="decision-pad-dot" aria-hidden="true"></span>
            </div>
            <div class="decision-pad-label">${d.text}</div>
          </button>`
      ).join("");
    }
  }

  function _renderExportFooter() {
    const normalPanel = container.querySelector("#normal-export-panel");
    const seedPanel = container.querySelector("#seed-export-panel");
    if (normalPanel) normalPanel.classList.toggle("is-hidden", state.seedMode);
    if (seedPanel) seedPanel.classList.toggle("is-hidden", !state.seedMode);
    if (state.seedMode) _updateSeedStats();
  }

  function _renderSpeakerStrip() {
    _syncTrustMainButton();
    const strip = container.querySelector("#rev-speaker-strip");
    const caps = container.querySelector("#rev-speaker-capsules");
    const acts = container.querySelector("#rev-speaker-actions");
    const renameBtn = container.querySelector("#spk-rename-btn");
    const mergeBtn = container.querySelector("#spk-merge-btn");
    const seedsBtn = container.querySelector("#spk-seeds-btn");
    const speakers = (state.detail?.speakers || []).filter((s) => s.speaker_label);
    const segs = state.detail?.segments || [];

    if (!speakers.length && !segs.length) {
      strip.classList.add("is-hidden");
      return;
    }

    strip.classList.remove("is-hidden");
    const totalClips = segs.length;

    if (!speakers.length) {
      const singleName = (state.detail?.default_speaker_name || "").trim() || "target";
      const totalDur = segs.reduce((sum, s) => sum + _getEffectiveSegmentDuration(s), 0);
      caps.innerHTML = `
        <button class="speaker-capsule is-active" data-spk="" type="button" title="${escapeHtml(singleName)} · ${totalClips} 句 · ${formatDuration(totalDur)}">
          <span>${escapeHtml(singleName)}</span>
          <span class="speaker-capsule-meta mono">${totalClips}句 · ${formatDuration(totalDur)}</span>
        </button>
      `;
      acts.classList.remove("is-hidden");
      renameBtn.classList.add("is-hidden");
      mergeBtn.classList.add("is-hidden");
      seedsBtn.classList.remove("is-hidden");
      _syncSpeakerActionButtons();
    } else {
      const allPill = `
        <button class="speaker-capsule ${state.activeSpeaker === "" ? "is-active" : ""}" data-spk="" type="button">
          <span>全部人物</span>
          <span class="speaker-capsule-meta mono">(${totalClips})</span>
        </button>
      `;

      const spkPills = speakers
        .map((s) => {
          const label = s.speaker_label;
          const active = state.activeSpeaker === label;
          const isMinor = label === "_minor_speakers" || s.kind === "minor";
          const cnt = s.reviewable_count ?? s.accepted_count ?? 0;
          const dur = s.reviewable_duration ?? s.total_duration ?? 0;
          return `
            <button class="speaker-capsule ${active ? "is-active" : ""} ${isMinor ? "is-minor" : ""}" data-spk="${escapeHtml(label)}" type="button" title="${escapeHtml(label)} · ${cnt} 句 · ${formatDuration(dur)}">
              <span>${escapeHtml(label)}</span>
              <span class="speaker-capsule-meta mono">${cnt}句 · ${formatDuration(dur)}</span>
            </button>
          `;
        })
        .join("");

      const remainingSegs = _remainingSegments(segs);
      const remainingPill = remainingSegs.length
        ? (() => {
            const remCnt = remainingSegs.length;
            const remDur = remainingSegs.reduce((sum, s) => sum + _getEffectiveSegmentDuration(s), 0);
            const active = state.activeSpeaker === REMAINING_SPEAKER_KEY;
            return `
              <button class="speaker-capsule ${active ? "is-active" : ""} is-minor" data-spk="${REMAINING_SPEAKER_KEY}" type="button" title="剩余未归属 · ${remCnt} 句 · ${formatDuration(remDur)}">
                <span>剩余未归属</span>
                <span class="speaker-capsule-meta mono">${remCnt}句 · ${formatDuration(remDur)}</span>
              </button>
            `;
          })()
        : "";

      caps.innerHTML = allPill + spkPills + remainingPill;
      const hasValidSpeaker = speakers.some((s) => s.speaker_label !== "_minor_speakers" && s.kind !== "minor");
      const hasActive = Boolean(state.activeSpeaker);
      const isMinorActive = state.activeSpeaker === "_minor_speakers";
      const isRemainingActive = state.activeSpeaker === REMAINING_SPEAKER_KEY;

      acts.classList.toggle("is-hidden", !hasActive && !hasValidSpeaker);
      renameBtn.classList.toggle("is-hidden", !hasActive);
      mergeBtn.classList.toggle("is-hidden", !hasActive);
      seedsBtn.classList.remove("is-hidden");
      _syncSpeakerActionButtons();
    }

    seedsBtn.textContent = state.seedMode ? "退出选种" : "导出参考种子";
    seedsBtn.classList.toggle("btn-accent-soft", state.seedMode);
    seedsBtn.classList.toggle("btn-ghost", !state.seedMode);

    _syncSpeakerStripFade();
    window.requestAnimationFrame(_syncSpeakerStripFade);
  }

  function _syncSpeakerStripFade() {
    const caps = container.querySelector("#rev-speaker-capsules");
    if (!caps) return;
    const canScrollLeft = caps.scrollLeft > 2;
    const canScrollRight = caps.scrollLeft + caps.clientWidth < caps.scrollWidth - 2;
    caps.classList.toggle("has-fade-left", canScrollLeft);
    caps.classList.toggle("has-fade-right", canScrollRight);
  }

  // ============================================================================
  // Filtering & 60fps Virtualized Segment List
  // ============================================================================

  function _matchesFilter(seg, filterKey) {
    if (filterKey === "seeds") {
      return Boolean(seg.is_seed);
    }
    const rev = _rev(seg);
    const lbl = rev?.label || "";
    if (_isSpeakerAttributionView()) {
      const confirmed = Boolean(_confirmedSpeakerInAllView(seg, rev));
      switch (filterKey) {
        case "unreviewed":
          return !confirmed && lbl !== "partial" && !ALL_SPEAKERS_DEFECT_LABELS.has(lbl);
        case "correct":
          return confirmed;
        case "rejected":
          return ALL_SPEAKERS_DEFECT_LABELS.has(lbl);
        case "partial":
          return lbl === "partial";
        case "borderline":
          return Boolean(seg.high_confidence_borderline || seg.view === "B");
        default:
          return true;
      }
    }
    switch (filterKey) {
      case "unreviewed":
        return !lbl;
      case "correct":
        return lbl === "correct";
      case "rejected":
        return REJECT_LABELS.has(lbl);
      case "partial":
        return lbl === "partial";
      case "borderline":
        return Boolean(seg.high_confidence_borderline || seg.view === "B");
      default:
        return true;
    }
  }

  function _hasNumericScore(seg) {
    return seg && seg.score !== null && seg.score !== undefined && seg.score !== "" && Number.isFinite(Number(seg.score));
  }

  function _rebuildFiltered(keepScroll = true) {
    const segs = state.detail?.segments || [];
    const q = state.search.trim().toLowerCase();
    const counts = { all: 0, unreviewed: 0, correct: 0, rejected: 0, partial: 0, borderline: 0, seeds: 0 };
    const indices = [];

    let reviewedTotal = 0;
    for (let i = 0; i < segs.length; i++) {
      const seg = segs[i];
      if (state.reviews[String(seg.ordinal)]?.label) reviewedTotal++;
      if (!_segMatchesActiveSpeaker(seg)) continue;

      counts.all++;
      if (seg.is_seed) counts.seeds++;
      if (_matchesFilter(seg, "unreviewed")) counts.unreviewed++;
      if (_matchesFilter(seg, "correct")) counts.correct++;
      if (_matchesFilter(seg, "rejected")) counts.rejected++;
      if (_matchesFilter(seg, "partial")) counts.partial++;
      if (_matchesFilter(seg, "borderline")) counts.borderline++;

      if (!_matchesFilter(seg, state.filter)) continue;
      if (q) {
        const hay = `${seg.ordinal} #${seg.ordinal} ${seg.speaker_label || ""} ${seg.filename || ""} ${_displayText(seg)}`.toLowerCase();
        if (!hay.includes(q)) continue;
      }
      indices.push(i);
    }

    if (state.sort && state.sort !== "ordinal" && indices.length > 1) {
      indices.sort((ai, bi) => {
        const aSeg = segs[ai];
        const bSeg = segs[bi];
        let diff = 0;
        if (state.sort === "suspicion") {
          diff = (Number(bSeg.suspicion_score ?? 0) || 0) - (Number(aSeg.suspicion_score ?? 0) || 0);
        } else if (state.sort === "score_asc" || state.sort === "score_desc") {
          const aHas = _hasNumericScore(aSeg);
          const bHas = _hasNumericScore(bSeg);
          if (aHas !== bHas) return aHas ? -1 : 1;
          if (aHas && bHas) {
            diff =
              state.sort === "score_asc"
                ? Number(aSeg.score) - Number(bSeg.score)
                : Number(bSeg.score) - Number(aSeg.score);
          }
        } else if (state.sort === "dur_asc") {
          diff = (Number(aSeg.duration) || 0) - (Number(bSeg.duration) || 0);
        }
        return diff !== 0 ? diff : (aSeg.ordinal || 0) - (bSeg.ordinal || 0);
      });
    }

    state.filteredIndices = indices;
    state.filterCounts = counts;

    // Update progress pill & filter chip counts
    container.querySelector("#rev-progress-pill").textContent = `已复核 ${reviewedTotal} / ${segs.length}`;
    for (const [key, val] of Object.entries(counts)) {
      const el = container.querySelector(`[data-fc="${key}"]`);
      if (el) el.textContent = String(val);
    }
    if (state.seedMode) _updateSeedStats();

    const viewport = container.querySelector("#rev-vlist-viewport");
    const spacer = container.querySelector("#rev-vlist-spacer");
    spacer.style.height = `${Math.max(indices.length * ROW_HEIGHT, 1)}px`;
    if (!keepScroll) viewport.scrollTop = 0;
    _renderVirtualRows();
    _syncSttButton();
    _syncTrustMainButton();
  }

  function _renderVirtualRows() {
    const viewport = container.querySelector("#rev-vlist-viewport");
    const spacer = container.querySelector("#rev-vlist-spacer");
    const indices = state.filteredIndices;
    if (!indices.length) {
      spacer.innerHTML = `<div class="muted" style="padding:28px 14px;text-align:center;font-size:12px;">当前筛选条件下没有片段</div>`;
      return;
    }

    const scrollTop = viewport.scrollTop;
    const viewH = viewport.clientHeight || 500;
    const startPos = Math.max(0, Math.floor(scrollTop / ROW_HEIGHT) - OVERSCAN);
    const endPos = Math.min(indices.length - 1, Math.ceil((scrollTop + viewH) / ROW_HEIGHT) + OVERSCAN);
    const blind = Boolean(store.settings.blind_mode);
    const allSpkView = _isSpeakerAttributionView();
    const segs = state.detail.segments;

    let html = "";
    for (let pos = startPos; pos <= endPos; pos++) {
      const segIdx = indices[pos];
      const seg = segs[segIdx];
      const rev = _rev(seg);
      const dec = rev?.label ? DECISION_MAP[rev.label] : null;
      const isActive = segIdx === state.currentSegIndex;
      const isMultiSel = state.selectedSegIndices.has(segIdx);
      const isNeighborHover = segIdx === state.hoveredNeighborSegIdx;
      const text = _displayText(seg) || "(无文本)";
      const qc = seg.row?.diagnostics?.acoustic_qc || {};
      const grade = qc.quality_grade || "";
      const gradeCls = grade === "Gold" ? "grade-gold" : grade === "Silver" ? "grade-silver" : grade === "Review" ? "grade-review" : "";
      const scoreHtml = !blind && seg.score != null ? `<span class="seg-score mono">${Number(seg.score).toFixed(2)}</span>` : "";
      const gradeHtml = !blind && grade ? `<span class="seg-grade ${gradeCls}">${escapeHtml(grade)}</span>` : "";
      let spkHtml = "";
      if (seg.speaker_label && !(allSpkView && rev?.label === "wrong")) {
        if (allSpkView) {
          const activeSpk = _attributedActiveSpeakerInAllView(seg, rev);
          if (activeSpk) {
            spkHtml = `<span class="seg-spk-tag is-confirmed truncate" title="已归属：${escapeHtml(activeSpk)}">✓ ${escapeHtml(seg.speaker_label)}</span>`;
          } else if (_isMinorSpeakerLabel(seg.speaker_label, seg.speaker_kind)) {
            spkHtml = `<span class="seg-spk-tag is-minor truncate" title="${escapeHtml(seg.speaker_label)}">${escapeHtml(seg.speaker_label)}</span>`;
          } else {
            spkHtml = `<span class="seg-spk-tag truncate" title="${escapeHtml(seg.speaker_label)}">${escapeHtml(seg.speaker_label)}</span>`;
          }
        } else {
          spkHtml = `<span class="seg-spk-tag truncate">${escapeHtml(seg.speaker_label)}</span>`;
        }
      }
      const multiCheckHtml = isMultiSel ? `<span class="seg-multi-check" aria-hidden="true"></span>` : "";
      const textPreviewHtml = seg.stt_pending
        ? `<span class="seg-stt-pending"><span class="stt-pulse-dot" aria-hidden="true"></span>STT 识别中…</span>`
        : `<span class="seg-text-preview truncate">${escapeHtml(text)}</span>`;
      const rowClasses = [
        "vlist-row",
        isActive ? "is-active" : "",
        isMultiSel ? "is-multi-selected" : "",
        isNeighborHover ? "is-neighbor-hover" : "",
      ]
        .filter(Boolean)
        .join(" ");

      let badgeHtml = "";
      if (state.seedMode) {
        badgeHtml = seg.is_seed ? `<span class="dec-badge dec-seed">种子</span>` : "";
      } else if (allSpkView) {
        if (rev?.label === "partial") {
          badgeHtml = `<span class="dec-badge dec-partial">${DECISION_MAP.partial.short}</span>`;
        } else if (rev?.label && ALL_SPEAKERS_DEFECT_LABELS.has(rev.label) && dec) {
          badgeHtml = `<span class="dec-badge dec-${dec.label}">${dec.short}</span>`;
        }
      } else if (dec) {
        badgeHtml = `<span class="dec-badge dec-${dec.label}">${dec.short}</span>`;
      }

      const coreDur = _getSegmentCoreDuration(seg);
      const effDur = _getEffectiveSegmentDuration(seg);
      const hasBounds = Math.abs(effDur - coreDur) > 0.005;
      const durHtml = `<span class="seg-dur mono${hasBounds ? " is-adjusted" : ""}"${hasBounds ? ` title="已调边界: ${effDur.toFixed(2)}s（原始 ${coreDur.toFixed(2)}s）"` : ""}>${effDur.toFixed(2)}s</span>`;

      html += `
        <div class="${rowClasses}" data-seg-idx="${segIdx}" style="top:${pos * ROW_HEIGHT}px;">
          <div class="vlist-row-top">
            <span class="seg-ord mono">#${String(seg.ordinal).padStart(3, "0")}</span>
            ${spkHtml}
            ${gradeHtml}
            ${scoreHtml}
            ${durHtml}
            ${multiCheckHtml}
          </div>
          <div class="vlist-row-bottom">
            ${textPreviewHtml}
            ${badgeHtml}
          </div>
        </div>
      `;
    }
    spacer.innerHTML = html;
  }

  function _scrollSegIntoView(segIdx) {
    const pos = state.filteredIndices.indexOf(segIdx);
    if (pos < 0) return;
    const viewport = container.querySelector("#rev-vlist-viewport");
    const top = pos * ROW_HEIGHT;
    const bottom = top + ROW_HEIGHT;
    if (top < viewport.scrollTop) {
      viewport.scrollTop = Math.max(0, top - 16);
    } else if (bottom > viewport.scrollTop + viewport.clientHeight) {
      viewport.scrollTop = bottom - viewport.clientHeight + 16;
    }
  }

  // ============================================================================
  // Segment Selection & Mastering Deck Rendering
  // ============================================================================

  function _formatPadValue(val) {
    const n = Math.max(0, Number(val) || 0);
    return String(Number(n.toFixed(2)));
  }

  function _formatBoundaryStatus(leftDelta, rightDelta) {
    const l = Number(leftDelta) || 0;
    const r = Number(rightDelta) || 0;
    const hasL = Math.abs(l) > 1e-4;
    const hasR = Math.abs(r) > 1e-4;
    if (!hasL && !hasR) return "边界: 原始 ±0.00s";
    const lStr = !hasL ? "原始" : l < 0 ? `左扩 ${Math.abs(l).toFixed(2)}s` : `左剪 ${l.toFixed(2)}s`;
    const rStr = !hasR ? "原始" : r > 0 ? `右扩 ${r.toFixed(2)}s` : `右剪 ${Math.abs(r).toFixed(2)}s`;
    return `边界: ${lStr} / ${rStr}`;
  }

  function _getSegmentCoreDuration(seg) {
    if (!seg) return 0;
    if (
      seg.context?.available &&
      Number.isFinite(Number(seg.context.core_start)) &&
      Number.isFinite(Number(seg.context.core_end))
    ) {
      const d = Number(seg.context.core_end) - Number(seg.context.core_start);
      if (d > 0) return d;
    }
    return Number(seg.duration || 0);
  }

  function _getEffectiveSegmentDuration(seg) {
    const coreDur = _getSegmentCoreDuration(seg);
    if (coreDur <= 0) return 0;
    const adj = _rev(seg)?.boundary_adjust;
    if (!adj || typeof adj !== "object") return coreDur;
    const lDel = Number(adj.left_delta || 0);
    const rDel = Number(adj.right_delta || 0);
    if (Math.abs(lDel) <= 1e-4 && Math.abs(rDel) <= 1e-4) return coreDur;
    return Math.max(0.05, coreDur - lDel + rDel);
  }

  function _resolvePadForSegment(seg, leftDelta, rightDelta) {
    const ctxInfo = seg?.context;
    if (!ctxInfo || !ctxInfo.available || !ctxInfo.stem_path) return 0;
    const maxPad = Number.isFinite(Number(ctxInfo.max_pad)) ? Math.max(0, Number(ctxInfo.max_pad)) : 30.0;
    const defaultPad = Number.isFinite(Number(ctxInfo.default_pad)) ? Math.max(0, Number(ctxInfo.default_pad)) : 0.8;
    const preferred = Math.min(maxPad, state.contextPadCustomized ? state.contextPad : defaultPad);

    const outwardNeed = Math.max(
      leftDelta < 0 ? Math.abs(leftDelta) : 0,
      rightDelta > 0 ? Math.abs(rightDelta) : 0
    );
    if (outwardNeed <= preferred + 1e-4) {
      return Number(preferred.toFixed(2));
    }

    let expanded;
    if (outwardNeed <= 0.8) expanded = 0.8;
    else if (outwardNeed <= 1.5) expanded = 1.5;
    else if (outwardNeed <= 3.0) expanded = 3.0;
    else expanded = Math.ceil(outwardNeed);
    return Number(Math.min(maxPad, Math.max(outwardNeed, expanded)).toFixed(2));
  }

  function _updateBoundaryReadout(leftDelta, rightDelta, seg = _seg()) {
    const lDel = Number(leftDelta) || 0;
    const rDel = Number(rightDelta) || 0;
    const hasBounds = Math.abs(lDel) > 1e-4 || Math.abs(rDel) > 1e-4;

    const labelEl = container.querySelector("#wave-boundary-label");
    if (labelEl) {
      labelEl.textContent = _formatBoundaryStatus(lDel, rDel);
      labelEl.classList.toggle("is-modified", hasBounds);
    }

    const resetBtn = container.querySelector("#tp-reset-bounds");
    if (resetBtn) {
      resetBtn.disabled = !hasBounds || _isInteractionLocked();
      resetBtn.classList.toggle("is-modified", hasBounds);
    }

    const segPath = seg ? seg.path || seg.file || seg.audio_file || "" : "";
    const deckMatchesSeg = Boolean(segPath && deck.path === segPath && deck.duration > 0);
    const coreDur = deckMatchesSeg ? deck.duration : _getSegmentCoreDuration(seg);
    const activeDur = Math.max(0, coreDur - lDel + rDel);
    const durPill = container.querySelector("#deck-dur");
    if (durPill) {
      durPill.textContent =
        hasBounds && coreDur > 0
          ? `${activeDur.toFixed(2)}s (原 ${coreDur.toFixed(2)}s)`
          : `${coreDur.toFixed(2)}s`;
      durPill.classList.toggle("pill-amber", hasBounds);
    }
  }

  function _renderContextControls(seg) {
    const barEl = container.querySelector("#wave-context-bar");
    const unavailEl = container.querySelector("#wave-context-unavail");
    const hasCtx = Boolean(seg?.context?.available && seg.context.stem_path);

    barEl.classList.toggle("is-hidden", !hasCtx);
    if (unavailEl) unavailEl.classList.add("is-hidden");
    if (!hasCtx) return;

    const maxPad = Number.isFinite(Number(seg.context.max_pad)) ? Math.max(0, Number(seg.context.max_pad)) : 30.0;
    const curPad = Math.max(0, Math.min(maxPad, Number(state.activeContextPad) || 0));

    const inputEl = container.querySelector("#wave-pad-input");
    if (inputEl) {
      inputEl.max = String(maxPad);
      if (document.activeElement !== inputEl) {
        inputEl.value = _formatPadValue(curPad);
      }
    }

    const decBtn = container.querySelector("#wave-pad-dec");
    const incBtn = container.querySelector("#wave-pad-inc");
    if (decBtn) decBtn.disabled = curPad <= 1e-4;
    if (incBtn) incBtn.disabled = curPad >= maxPad - 1e-4;

    container.querySelectorAll("#wave-context-presets [data-pad]").forEach((btn) => {
      const pVal = Number(btn.dataset.pad);
      const disabled = pVal > maxPad + 1e-4;
      btn.disabled = disabled;
      btn.classList.toggle("is-active", !disabled && Math.abs(curPad - pVal) < 1e-4);
    });
  }

  function _loadSegmentIntoDeck(seg, { autoPlay = false } = {}) {
    if (!seg) {
      deck.setNeighbors([]);
      deck.load({ path: "" });
      return;
    }
    const rev = _rev(seg) || {};
    const adj = rev.boundary_adjust && typeof rev.boundary_adjust === "object" ? rev.boundary_adjust : {};
    const lDel = Number(adj.left_delta || 0);
    const rDel = Number(adj.right_delta || 0);
    const intervals = _getIntervals(rev);

    deck.load({
      path: seg.path || seg.file || seg.audio_file,
      durationHint: seg.duration || 0,
      context: seg.context || null,
      contextPad: state.activeContextPad,
      leftDelta: lDel,
      rightDelta: rDel,
      intervals,
      autoPlay: Boolean(autoPlay && store.activeView === "review"),
    });
    deck.setNeighbors(_computeDeckNeighbors(seg));
  }

  function _setContextPad(rawPad, { forceReload = false } = {}) {
    if (_isInteractionLocked()) return;
    const seg = _seg();
    if (!seg || !seg.context?.available || !seg.context.stem_path) return;
    const ctxInfo = seg.context;
    const maxPad = Number.isFinite(Number(ctxInfo.max_pad)) ? Math.max(0, Number(ctxInfo.max_pad)) : 30.0;
    const parsed = Number(rawPad);
    const inputEl = container.querySelector("#wave-pad-input");
    if (!Number.isFinite(parsed) || String(rawPad).trim() === "") {
      if (inputEl) inputEl.value = _formatPadValue(state.activeContextPad);
      _renderContextControls(seg);
      return;
    }

    const targetPad = Number(Math.max(0, Math.min(maxPad, parsed)).toFixed(2));
    const unchanged = !forceReload && Math.abs(targetPad - state.activeContextPad) < 1e-4;
    if (unchanged) {
      if (inputEl) inputEl.value = _formatPadValue(targetPad);
      state.contextPad = targetPad;
      state.contextPadCustomized = true;
      state.activeContextPad = targetPad;
      _renderContextControls(seg);
      return;
    }

    const ordStr = String(seg.ordinal);
    const rev = state.reviews[ordStr];
    const adj = rev?.boundary_adjust && typeof rev.boundary_adjust === "object" ? rev.boundary_adjust : null;
    let lDel = Number(adj?.left_delta || 0);
    let rDel = Number(adj?.right_delta || 0);

    const coreStart = Math.max(0, Number(ctxInfo.core_start) || 0);
    const coreEnd = Math.max(coreStart, Number(ctxInfo.core_end) || coreStart + Number(seg.duration || 0));
    const stemDur = Math.max(coreEnd, Number(ctxInfo.stem_duration) || coreEnd);
    const newEffPadLeft = Math.min(targetPad, coreStart);
    const newEffPadRight = Math.min(targetPad, Math.max(0, stemDur - coreEnd));

    const clampedL = lDel < -newEffPadLeft - 1e-4 ? -newEffPadLeft : lDel;
    const clampedR = rDel > newEffPadRight + 1e-4 ? newEffPadRight : rDel;
    const wasClamped = Math.abs(clampedL - lDel) > 1e-4 || Math.abs(clampedR - rDel) > 1e-4;
    const nextL = Math.abs(clampedL) <= 1e-4 ? 0 : Number(clampedL.toFixed(4));
    const nextR = Math.abs(clampedR) <= 1e-4 ? 0 : Number(clampedR.toFixed(4));

    if (wasClamped && rev && _isRegroupPending()) {
      if (inputEl) inputEl.value = _formatPadValue(state.activeContextPad);
      _renderContextControls(seg);
      toast.warn(`${REGROUP_PENDING_HINT}，无法缩小窗口收敛已有扩展边界`);
      return;
    }

    if (wasClamped && rev && rev.label === "partial") {
      const baseDur =
        coreEnd > coreStart ? coreEnd - coreStart : Number(deck.duration) || Number(seg.duration) || 0;
      if (!hasValidKeepSegment(baseDur, _getIntervals(rev), nextL, baseDur + nextR)) {
        if (inputEl) inputEl.value = _formatPadValue(state.activeContextPad);
        _renderContextControls(seg);
        toast.warn("缩小窗口后边界收敛将使部分混入有效保留段不足 0.35 秒，请先清除混入或放宽窗口");
        return;
      }
    }

    if (inputEl) inputEl.value = _formatPadValue(targetPad);
    state.contextPad = targetPad;
    state.contextPadCustomized = true;
    state.activeContextPad = targetPad;

    if (wasClamped && rev) {
      _pushUndo([ordStr]);
      lDel = nextL;
      rDel = nextR;
      if (lDel === 0 && rDel === 0) {
        _cancelAutoEditStt(seg);
        delete rev.boundary_adjust;
        if (rev.boundary_stt_auto) {
          delete rev.revised_text;
          delete rev.boundary_stt_auto;
        }
        if (!_hasDraftPayload(rev)) {
          delete state.reviews[ordStr];
        }
        if (state.reviews[ordStr]?.label !== "partial") {
          _clearPendingEditSttState(seg);
        }
      } else {
        rev.boundary_adjust = { left_delta: lDel, right_delta: rDel };
      }
      _markReviewDirty();
      scheduleSaveReviews(150);
      if (lDel !== 0 || rDel !== 0 || state.reviews[ordStr]?.label === "partial") {
        _scheduleAutoEditStt(seg);
      }
      toast.info(
        `窗口已调至 ${targetPad > 0 ? `±${_formatPadValue(targetPad)}s` : "仅片段"}，超出范围的边界已收敛（Ctrl+Z 可撤销）`
      );
    }

    _renderDeck();
    _loadSegmentIntoDeck(seg, { autoPlay: false });
    if (wasClamped && !seg.video_is_clip && state.videoPreviewEnabled) {
      _syncVideoSource(seg);
    }
  }

  function _clearCurrentSelection() {
    _closeWaveCtxMenu();
    if (state.saveTimer || _isReviewDirty()) saveReviewsNow(true);
    state.currentSegIndex = -1;
    state.hoveredNeighborSegIdx = -1;
    state.transcriptDirtyOrd = null;
    deck.setNeighbors([]);
    deck.load({ path: "" });
    _syncVideoSource(null);
    _renderDeck();
    _renderSpanBar();
    if (!state.saveTimer && pendingReviewSaves === 0) {
      if (_isReviewDirty()) {
        _setSaveIndicator("error", "存在未保存标注");
      } else {
        _setSaveIndicator("", "就绪");
      }
    }
  }

  function _syncSelectionToFiltered({ autoPlay = false } = {}) {
    if (!state.filteredIndices.length) {
      if (state.currentSegIndex !== -1 || deck.path || deck.contextActive) {
        _clearCurrentSelection();
      } else {
        _renderDeck();
        _renderSpanBar();
      }
      return;
    }
    if (!state.filteredIndices.includes(state.currentSegIndex)) {
      selectSegment(state.filteredIndices[0], autoPlay);
    } else {
      _renderDeck();
      _renderSpanBar();
    }
  }

  function selectSegment(segIdx, autoPlay = true, { overridePad = null, force = false } = {}) {
    if (!force && _isInteractionLocked()) return;
    const segs = state.detail?.segments || [];
    if (segIdx < 0 || segIdx >= segs.length) return;
    _closeWaveCtxMenu();
    // Flush any pending transcript/review save before switching
    if (state.saveTimer || _isReviewDirty()) saveReviewsNow(true);

    state.currentSegIndex = segIdx;
    state.hoveredNeighborSegIdx = -1;
    state.transcriptDirtyOrd = null;
    if (state.selectedSegIndices.size === 0) {
      state.lastAnchorSegIdx = segIdx;
    }
    const seg = segs[segIdx];
    const rev = _rev(seg) || {};
    const adj = rev.boundary_adjust && typeof rev.boundary_adjust === "object" ? rev.boundary_adjust : {};
    const lDel = Number(adj.left_delta || 0);
    const rDel = Number(adj.right_delta || 0);

    if (overridePad !== null && Number.isFinite(Number(overridePad))) {
      const ctxInfo = seg?.context;
      if (ctxInfo && ctxInfo.available && ctxInfo.stem_path) {
        const maxPad = Number.isFinite(Number(ctxInfo.max_pad)) ? Math.max(0, Number(ctxInfo.max_pad)) : 30.0;
        state.activeContextPad = Number(Math.max(0, Math.min(maxPad, Number(overridePad))).toFixed(2));
      } else {
        state.activeContextPad = 0;
      }
    } else {
      state.activeContextPad = _resolvePadForSegment(seg, lDel, rDel);
    }

    _scrollSegIntoView(segIdx);
    _renderVirtualRows();
    _renderDeck();
    _loadSegmentIntoDeck(seg, { autoPlay });
    _syncVideoSource(seg);
    if (seg.stt_pending) {
      _setSaveIndicator("stt", "STT 识别中…");
    } else if (!state.saveTimer && pendingReviewSaves === 0) {
      if (_isReviewDirty()) {
        _setSaveIndicator("error", "存在未保存标注");
      } else {
        _setSaveIndicator("", "就绪");
      }
    }
  }

  function _renderDeck() {
    const seg = _seg();
    const emptyEl = container.querySelector("#rev-deck-empty");
    const mainEl = container.querySelector("#rev-deck-main");
    if (!seg) {
      emptyEl.classList.remove("is-hidden");
      mainEl.classList.add("is-hidden");
      const emptyTitle = container.querySelector("#rev-deck-empty-title");
      const emptySub = container.querySelector("#rev-deck-empty-sub");
      const emptyBtn = container.querySelector("#rev-empty-import-btn");
      if (state.currentBatch) {
        if (emptyTitle) emptyTitle.textContent = "当前筛选条件下无可试听片段";
        if (emptySub) emptySub.textContent = "可切换上方人物胶囊或筛选标签查看其他片段。";
        if (emptyBtn) emptyBtn.classList.add("is-hidden");
      } else {
        if (emptyTitle) emptyTitle.textContent = "暂无可试听片段";
        if (emptySub) emptySub.textContent = "请先在左上角选择批次，或直接拖入本地音频文件夹导入。";
        if (emptyBtn) emptyBtn.classList.remove("is-hidden");
      }
      const taEmpty = container.querySelector("#rev-transcript");
      if (taEmpty) taEmpty.value = "";
      _syncPartialFullHint(null, null, null);
      _syncVideoSource(null);
      _syncSegmentOpButtons();
      _syncSttButton();
      return;
    }
    emptyEl.classList.add("is-hidden");
    mainEl.classList.remove("is-hidden");

    const rev = _rev(seg) || {};
    const blind = Boolean(store.settings.blind_mode);

    container.querySelector("#deck-ord").textContent = `#${String(seg.ordinal).padStart(3, "0")}`;
    container.querySelector("#deck-filename").textContent = seg.filename || basename(seg.path);

    const spkPill = container.querySelector("#deck-spk-pill");
    if (seg.speaker_label && !(_isSpeakerAttributionView() && rev.label === "wrong")) {
      spkPill.textContent = seg.speaker_label;
      spkPill.classList.remove("is-hidden");
    } else {
      spkPill.classList.add("is-hidden");
    }

    // Inline acoustic telemetry (hidden in blind mode)
    const tele = container.querySelector("#deck-telemetry");
    if (blind) {
      tele.classList.add("is-hidden");
    } else {
      const diag = seg.row?.diagnostics || {};
      const qc = diag.acoustic_qc || {};
      const grade = qc.quality_grade || "—";
      const snr = qc.snr_db != null ? `${Number(qc.snr_db).toFixed(1)} dB` : "—";
      const score = seg.score != null ? Number(seg.score).toFixed(3) : "—";
      const viewTag = seg.view === "A" ? "主输出" : seg.view === "B" ? "边界抽检" : seg.view === "remaining" ? "其余单句" : "过滤项";
      tele.innerHTML = `
        <span class="pill ${grade === "Gold" ? "pill-amber" : grade === "Silver" ? "pill-info" : ""}">${escapeHtml(grade)}</span>
        <span>SNR ${escapeHtml(snr)}</span>
        <span class="telemetry-sep">·</span>
        <span>声纹分 ${escapeHtml(score)}</span>
        <span class="telemetry-sep">·</span>
        <span>${escapeHtml(viewTag)}</span>
      `;
      tele.classList.remove("is-hidden");
    }

    // Context controls & boundary readout
    _renderContextControls(seg);
    const adj = rev.boundary_adjust && typeof rev.boundary_adjust === "object" ? rev.boundary_adjust : {};
    const lDel = Number(adj.left_delta || 0);
    const rDel = Number(adj.right_delta || 0);
    _updateBoundaryReadout(lDel, rDel, seg);

    const intervals = _getIntervals(rev);
    const hasPartial = rev.label === "partial" && intervals.length > 0;
    container.querySelector("#tp-keep-play").disabled = !hasPartial;
    container.querySelector("#tp-clear-partial").disabled = !hasPartial;

    const tagsEl = container.querySelector("#wave-interval-tags");
    if (hasPartial) {
      tagsEl.innerHTML =
        `<span class="muted">混入区间:</span>` +
        intervals
          .map(
            ([a, b], idx) =>
              `<span class="interval-tag mono">${Number(a).toFixed(2)}–${Number(b).toFixed(2)}s <button type="button" data-del-interval="${idx}" title="删除此区间">×</button></span>`
          )
          .join("");
    } else {
      tagsEl.innerHTML = `<span class="muted">未标记污染区间</span>`;
    }

    // Transcript box & segment language pill (supports all 100 Whisper languages)
    const langPill = container.querySelector("#rev-lang-pill");
    if (langPill) {
      const langInfo = _formatLanguageDisplay(seg.language || seg.row?.language || "");
      if (langInfo) {
        langPill.textContent = langInfo.short;
        langPill.title = `识别语种：${langInfo.label}`;
        langPill.classList.remove("is-hidden");
      } else {
        langPill.textContent = "";
        langPill.title = "";
        langPill.classList.add("is-hidden");
      }
    }

    const ta = container.querySelector("#rev-transcript");
    const labelEl = container.querySelector("#rev-text-label");
    if (rev.label === "partial") {
      labelEl.textContent = "保留段台词";
      ta.value = rev.partial_text || "";
    } else {
      labelEl.textContent = "识别台词";
      ta.value = rev.revised_text !== undefined && rev.revised_text !== null ? rev.revised_text : seg.text || "";
    }
    _syncPartialFullHint(seg, rev, ta);
    _autoGrowTextarea(ta);

    // Decision / Seed pad highlights
    _syncDecisionGridState(seg);
    const segPath = seg.path || seg.file || seg.audio_file || "";
    if (segPath && deck.path === segPath) {
      deck.setNeighbors(_computeDeckNeighbors(seg));
    }
    _syncSegmentOpButtons();
    _syncSttButton();
  }

  function _resolveFullTranscriptText(seg, rev) {
    const raw =
      rev && rev.revised_text !== undefined && rev.revised_text !== null
        ? String(rev.revised_text)
        : String(seg?.text || "");
    return raw.replace(/[\r\n]+/g, " ").trim();
  }

  function _syncPartialFullHint(seg, rev, ta = container.querySelector("#rev-transcript")) {
    const hintEl = container.querySelector("#rev-partial-full-hint");
    const isPartial = rev?.label === "partial";
    const fullText = isPartial ? _resolveFullTranscriptText(seg, rev) : "";
    if (hintEl) {
      if (isPartial && fullText) {
        hintEl.textContent = `整句参考（留空将自动截取）：${fullText}`;
        hintEl.title = fullText;
        hintEl.classList.remove("is-hidden");
      } else {
        hintEl.textContent = "";
        hintEl.title = "";
        hintEl.classList.add("is-hidden");
      }
    }
    if (ta) {
      if (isPartial) {
        ta.placeholder = fullText
          ? `${PARTIAL_TRANSCRIPT_PLACEHOLDER}（当前整句：${fullText}）`
          : PARTIAL_TRANSCRIPT_PLACEHOLDER;
      } else {
        ta.placeholder = DEFAULT_TRANSCRIPT_PLACEHOLDER;
      }
    }
  }

  function _autoGrowTextarea(ta) {
    if (!ta) return;
    ta.style.height = "auto";
    ta.style.height = `${Math.min(130, Math.max(54, ta.scrollHeight))}px`;
  }

  function _renderAll() {
    container.querySelector("#rev-blind-chk").checked = Boolean(store.settings.blind_mode);
    container.querySelector("#rev-autonext-chk").checked = Boolean(store.settings.auto_next_on_rate);
    _syncExportEdgeControls();
    _syncExportVideoState();
    _renderSpeakerStrip();
    _syncTrustMainButton();
    _syncLlmCorrectButton();
    _renderFilterChips();
    _renderDecisionGrid();
    _renderExportFooter();
    _renderMultiSelectBar();
    _renderVirtualRows();
    _renderDeck();
  }

  // ============================================================================
  // Review Mutations (Decisions, Boundaries, Partial Intervals, Transcript)
  // ============================================================================

  function _segEffectiveBounds(seg, rev) {
    const segPath = seg ? seg.path || seg.file || seg.audio_file || "" : "";
    if (segPath && deck.path === segPath && deck.duration > 0) {
      return { dur: deck.duration, effStart: deck.effectiveStart(), effEnd: deck.effectiveEnd() };
    }
    const dur = Math.max(0, Number(seg?.duration || 0));
    const adj = rev?.boundary_adjust && typeof rev.boundary_adjust === "object" ? rev.boundary_adjust : null;
    const ctx = seg?.context && seg.context.available && seg.context.stem_path ? seg.context : null;
    const lRaw = Number(adj?.left_delta || 0);
    const rRaw = Number(adj?.right_delta || 0);
    const minLeft = ctx ? -Math.max(0, Number(ctx.core_start) || 0) : 0;
    const maxRight = ctx ? Math.max(0, (Number(ctx.stem_duration) || 0) - (Number(ctx.core_end) || 0)) : 0;
    const effStart = Math.max(minLeft, Math.min(dur + maxRight - 0.05, ctx ? lRaw : Math.max(0, lRaw)));
    const effEnd = Math.max(
      effStart + 0.05,
      Math.min(dur + maxRight, dur + (ctx ? rRaw : Math.min(0, rRaw)))
    );
    return { dur, effStart, effEnd };
  }

  function _handleBoundaryChange(leftDelta, rightDelta) {
    const seg = _seg();
    if (!seg || _isInteractionLocked()) return;
    if (_isRegroupPending()) {
      const adj = _rev(seg)?.boundary_adjust;
      deck.setBoundaryDeltas(Number(adj?.left_delta || 0), Number(adj?.right_delta || 0));
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }
    const ordStr = String(seg.ordinal);
    _pushUndo([ordStr]);
    const prev = state.reviews[ordStr];
    const entry = prev
      ? { ...prev }
      : {
          ordinal: seg.ordinal,
          filename: seg.filename,
        };
    const cleanL = Math.abs(Number(leftDelta) || 0) <= 1e-4 ? 0 : Number(Number(leftDelta).toFixed(4));
    const cleanR = Math.abs(Number(rightDelta) || 0) <= 1e-4 ? 0 : Number(Number(rightDelta).toFixed(4));
    const isZero = cleanL === 0 && cleanR === 0;
    if (isZero) {
      _cancelAutoEditStt(seg);
      delete entry.boundary_adjust;
      if (entry.boundary_stt_auto) {
        delete entry.revised_text;
        delete entry.boundary_stt_auto;
      }
      if (!_hasDraftPayload(entry)) {
        delete state.reviews[ordStr];
      } else {
        state.reviews[ordStr] = entry;
      }
      if (state.reviews[ordStr]?.label !== "partial") {
        _clearPendingEditSttState(seg);
      }
    } else {
      entry.boundary_adjust = {
        left_delta: cleanL,
        right_delta: cleanR,
      };
      state.reviews[ordStr] = entry;
    }
    _markReviewDirty();
    _rebuildFiltered(true);
    _renderDeck();
    if (!(state.detail?.speakers || []).some((s) => s.speaker_label)) {
      _renderSpeakerStrip();
    }
    if (!seg.video_is_clip && state.videoPreviewEnabled) {
      _syncVideoSource(seg);
    }
    scheduleSaveReviews(200);
    if (!isZero || state.reviews[ordStr]?.label === "partial") {
      _scheduleAutoEditStt(seg);
    }
  }

  async function _resetBoundaryAdjust() {
    const seg = _seg();
    if (!seg || _isInteractionLocked()) return;
    if (_isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }
    const ordStr = String(seg.ordinal);
    const prev = state.reviews[ordStr];
    const adj = prev?.boundary_adjust && typeof prev.boundary_adjust === "object" ? prev.boundary_adjust : null;
    const hasStored = Boolean(
      adj && (Math.abs(Number(adj.left_delta || 0)) > 1e-4 || Math.abs(Number(adj.right_delta || 0)) > 1e-4)
    );
    const hasDeck = Math.abs(deck.leftDelta || 0) > 1e-4 || Math.abs(deck.rightDelta || 0) > 1e-4;
    if (!hasStored && !hasDeck && !adj) {
      toast.info("当前已是原始边界", 1500);
      return;
    }
    const dur = deck.duration || seg.duration || 0;
    if (prev?.label === "partial" && !hasValidKeepSegment(dur, _getIntervals(prev), 0, dur)) {
      toast.warn("重置回原始边界后与混入区间重叠，剩余有效保留段不足 0.35 秒");
      return;
    }

    _cancelAutoEditStt(seg);
    _pushUndo([ordStr]);
    if (prev) {
      if (prev.boundary_adjust) {
        delete prev.boundary_adjust;
      }
      if (prev.boundary_stt_auto) {
        delete prev.revised_text;
        delete prev.boundary_stt_auto;
      }
      if (!_hasDraftPayload(prev)) {
        delete state.reviews[ordStr];
      }
    }
    _markReviewDirty();
    const stillPartial = Boolean(state.reviews[ordStr]?.label === "partial");
    if (!stillPartial) {
      _clearPendingEditSttState(seg);
    }
    deck.setBoundaryDeltas(0, 0);
    _rebuildFiltered(true);
    _renderDeck();
    if (!(state.detail?.speakers || []).some((s) => s.speaker_label)) {
      _renderSpeakerStrip();
    }
    if (!seg.video_is_clip && state.videoPreviewEnabled) {
      _syncVideoSource(seg);
    }
    await saveReviewsNow(true);
    toast.success("已重置回原始边界", 2000);
    deck.play(0, false, { previewToEdge: false });
    if (stillPartial) {
      _scheduleAutoEditStt(seg);
    }
  }

  function _handleIntervalsChange(intervals) {
    const seg = _seg();
    if (!seg || _isInteractionLocked()) return;
    const ordStr = String(seg.ordinal);
    if (_isRegroupPending()) {
      deck.setIntervals(_getIntervals(state.reviews[ordStr]));
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }
    if (!intervals || !intervals.length) {
      _clearPartialIntervals();
      return;
    }
    if (_isSpeakerAttributionView() && !_hasConcreteSpeakerAttribution(seg, _rev(seg))) {
      deck.setIntervals(_getIntervals(state.reviews[ordStr]));
      toast.warn("请先选择归属人物，再标记部分混入");
      return;
    }
    const prev = state.reviews[ordStr] || {};
    const { dur, effStart, effEnd } = _segEffectiveBounds(seg, prev);
    const merged = mergeIntervals(intervals, dur);
    if (!merged.length) {
      toast.warn("污染区间过短（单段需至少 0.01 秒），未应用标记");
      deck.setIntervals(_getIntervals(state.reviews[ordStr]));
      return;
    }
    if (!hasValidKeepSegment(dur, merged, effStart, effEnd)) {
      toast.warn(
        _isSpeakerAttributionView()
          ? "保留段不足 0.35 秒或污染区间覆盖了整句，请改标重叠或跳过"
          : "保留段不足 0.35 秒或污染区间覆盖了整句，请改选 [2] 非目标"
      );
      deck.setIntervals(_getIntervals(state.reviews[ordStr]));
      return;
    }
    _pushUndo([ordStr]);
    const nextPartialText = prev.partial_stt_auto ? "" : prev.partial_text || "";
    state.reviews[ordStr] = {
      ...(prev.revised_text !== undefined ? { revised_text: prev.revised_text } : {}),
      ...(prev.boundary_stt_auto ? { boundary_stt_auto: true } : {}),
      ...(prev.boundary_adjust ? { boundary_adjust: prev.boundary_adjust } : {}),
      ...(prev.notes !== undefined && prev.notes !== null ? { notes: prev.notes } : {}),
      partial_text: nextPartialText,
      ordinal: seg.ordinal,
      filename: seg.filename,
      label: "partial",
      partial_intervals: merged,
      partial_start: merged[0][0],
      partial_end: merged[0][1],
    };
    _markReviewDirty();
    deck.setIntervals(merged);
    _rebuildFiltered(true);
    _renderDeck();
    scheduleSaveReviews(150);
    _scheduleAutoEditStt(seg);
    toast.success(`已标记污染区间：${merged.map(([a, b]) => `${a.toFixed(2)}–${b.toFixed(2)}s`).join("; ")}`);
  }

  function _clearPartialIntervals() {
    const seg = _seg();
    if (!seg || _isInteractionLocked()) return;
    if (_isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }
    const ordStr = String(seg.ordinal);
    const prev = state.reviews[ordStr];
    _cancelAutoEditStt(seg);
    let hasNonZeroBoundary = false;
    if (prev && prev.label === "partial") {
      _pushUndo([ordStr]);
      const next = { ...prev };
      delete next.label;
      delete next.partial_intervals;
      delete next.partial_start;
      delete next.partial_end;
      delete next.partial_text;
      delete next.partial_texts;
      delete next.partial_stt_auto;
      hasNonZeroBoundary = Boolean(_sttEditSignature(next));
      if (!_hasDraftPayload(next)) {
        delete state.reviews[ordStr];
      } else {
        state.reviews[ordStr] = next;
      }
      _markReviewDirty();
      _clearPendingEditSttState(seg);
      scheduleSaveReviews(150);
    } else if (!_sttEditSignature(prev)) {
      _clearPendingEditSttState(seg);
    }
    deck.setIntervals([]);
    _rebuildFiltered(true);
    _renderDeck();
    if (hasNonZeroBoundary) {
      _scheduleAutoEditStt(seg);
    }
    toast.info("已清除当前片段的污染区间");
  }

  async function applyDecision(label) {
    const seg = _seg();
    if (!seg || _isInteractionLocked()) return;
    if (_isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }
    const ordStr = String(seg.ordinal);
    const prev = state.reviews[ordStr] || {};

    if (label === "partial") {
      if (_isSpeakerAttributionView() && !_hasConcreteSpeakerAttribution(seg, prev)) {
        toast.warn("请先选择归属人物，再标记部分混入");
        return;
      }
      await _openPartialModal(seg, prev);
      return;
    }

    const posBefore = state.filteredIndices.indexOf(state.currentSegIndex);
    const nextCandidate =
      posBefore >= 0 && posBefore + 1 < state.filteredIndices.length
        ? state.filteredIndices[posBefore + 1]
        : posBefore > 0
        ? state.filteredIndices[posBefore - 1]
        : -1;

    _pushUndo([ordStr]);
    const entry = {
      ordinal: seg.ordinal,
      filename: seg.filename,
      label,
    };
    if (prev.revised_text !== undefined && prev.revised_text !== null) entry.revised_text = prev.revised_text;
    if (prev.boundary_stt_auto) entry.boundary_stt_auto = true;
    if (prev.boundary_adjust) entry.boundary_adjust = prev.boundary_adjust;
    if (prev.notes !== undefined && prev.notes !== null) entry.notes = prev.notes;
    state.reviews[ordStr] = entry;
    _markReviewDirty();
    const shouldRetranscribeBoundary = Boolean(
      prev.label === "partial" && !REJECT_LABELS.has(label) && _sttEditSignature(entry)
    );
    if (prev.label === "partial" || REJECT_LABELS.has(label)) {
      _cancelAutoEditStt(seg);
      if (REJECT_LABELS.has(label) || !_sttEditSignature(entry) || shouldRetranscribeBoundary) {
        _clearPendingEditSttState(seg);
      }
    }

    deck.setIntervals([]);
    _rebuildFiltered(true);
    _renderDeck();
    scheduleSaveReviews(200);
    if (shouldRetranscribeBoundary) {
      _scheduleAutoEditStt(seg);
    }

    if (store.settings.auto_next_on_rate) {
      if (state.filteredIndices.includes(state.currentSegIndex)) {
        stepSegment(1);
      } else if (nextCandidate >= 0 && state.filteredIndices.includes(nextCandidate)) {
        selectSegment(nextCandidate, true);
      } else if (state.filteredIndices.length > 0) {
        selectSegment(state.filteredIndices[0], true);
      } else {
        _clearCurrentSelection();
      }
    }
  }

  function clearCurrentDecisionLabel() {
    const seg = _seg();
    if (!seg || _isInteractionLocked()) return;
    if (_isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }
    const ordStr = String(seg.ordinal);
    const prev = state.reviews[ordStr];
    if (!prev?.label) return;

    const wasPartial = prev.label === "partial";
    _cancelAutoEditStt(seg);
    _pushUndo([ordStr]);
    const next = { ...prev };
    delete next.label;
    delete next.partial_intervals;
    delete next.partial_start;
    delete next.partial_end;
    delete next.partial_text;
    delete next.partial_texts;
    delete next.partial_stt_auto;
    const hasNonZeroBoundary = Boolean(_sttEditSignature(next));
    if (!_hasDraftPayload(next)) {
      delete state.reviews[ordStr];
    } else {
      state.reviews[ordStr] = next;
    }
    _markReviewDirty();
    if (wasPartial || !hasNonZeroBoundary) {
      _clearPendingEditSttState(seg);
    }

    deck.setIntervals([]);
    _rebuildFiltered(true);
    _renderDeck();
    scheduleSaveReviews(200);
    if (wasPartial && hasNonZeroBoundary) {
      _scheduleAutoEditStt(seg);
    }
  }

  async function assignOrConfirmSpeakerInAllView(targetSpeaker) {
    const seg = _seg();
    const target = String(targetSpeaker || "").trim();
    if (!state.currentBatch || _isInteractionLocked() || !seg || !target) {
      _syncDecisionGridState();
      return;
    }
    const rev = _rev(seg);
    const isPartial = rev?.label === "partial";
    const isSameConcreteSpeaker =
      !_isMinorSpeakerLabel(seg.speaker_label, seg.speaker_kind) &&
      String(seg.speaker_label || "").trim() === target;

    if (isPartial && isSameConcreteSpeaker) {
      toast.info(`当前已归属「${target}」并含混入区，如需去掉混入请点「清除混入」`, 2400);
      _syncDecisionGridState(seg);
      return;
    }
    if (!isPartial && _confirmedSpeakerInAllView(seg, rev) === target) {
      clearCurrentDecisionLabel();
      return;
    }
    if (!isPartial && isSameConcreteSpeaker) {
      await applyDecision("correct");
      return;
    }
    if (!_isBatchStructureEditable()) {
      toast.warn(_structEditLockHint());
      _syncDecisionGridState();
      return;
    }

    const opSnap = {
      batchId: state.currentBatch,
      ordinal: seg.ordinal,
      target,
      affectedPath: seg.path || seg.file || seg.audio_file || "",
      prevOrd: seg.ordinal,
      prevSpeaker: state.activeSpeaker,
      prevFilter: state.filter,
      prevSearch: state.search,
      prevSeedMode: state.seedMode,
      savedPad: state.activeContextPad,
      savedCust: state.contextPadCustomized,
      isPartial,
    };

    const isRemainingView = _isRemainingSpeakerActive();
    const posBefore = state.filteredIndices.indexOf(state.currentSegIndex);
    const nextSegIdx =
      posBefore >= 0 && posBefore + 1 < state.filteredIndices.length
        ? state.filteredIndices[posBefore + 1]
        : isRemainingView && posBefore > 0
        ? state.filteredIndices[posBefore - 1]
        : -1;
    const shouldAdvance = (!isPartial && store.settings.auto_next_on_rate) || isRemainingView;
    const nextKeepOrd =
      shouldAdvance && nextSegIdx >= 0 && state.detail?.segments?.[nextSegIdx]
        ? state.detail.segments[nextSegIdx].ordinal
        : opSnap.ordinal;

    deck.cancelDrag?.();
    state.segmentOpBusy = true;
    _syncSegmentOpButtons();
    try {
      const saved = await flushPendingSave();
      if (!saved) {
        _syncDecisionGridState();
        return;
      }
      if (!(await flushSeedSaves())) {
        toast.error("选种状态保存存在失败，已取消改归人物，请确认后重试");
        _syncDecisionGridState();
        return;
      }
      const requestSaveSeq = state.reviewSaveSeq;
      const res = await api.post(`/api/batches/${encodeURIComponent(opSnap.batchId)}/segments/reassign`, {
        ordinals: [opSnap.ordinal],
        target_speaker: opSnap.target,
      });
      const updated = res?.detail || res;
      _pushBatchEditUndo({
        label: opSnap.isPartial ? `改归 ${opSnap.target}（保留混入）` : `归入 ${opSnap.target}`,
        prevOrdinal: opSnap.prevOrd,
        prevSpeaker: opSnap.prevSpeaker,
        prevFilter: opSnap.prevFilter,
        prevSearch: opSnap.prevSearch,
        prevSeedMode: opSnap.prevSeedMode,
        prevContextPad: opSnap.savedPad,
        prevContextPadCustomized: opSnap.savedCust,
        affectedPaths: [opSnap.affectedPath].filter(Boolean),
      });
      if (updated) {
        _applyBatchDetail(updated, {
          keepSpeaker: true,
          keepOrdinal: nextKeepOrd,
          preserveUndo: true,
          autoPlay: Boolean(!opSnap.isPartial && store.settings.auto_next_on_rate && nextKeepOrd !== opSnap.ordinal),
          requestSaveSeq,
        });
      }
      toast.success(
        opSnap.isPartial ? `已改归「${opSnap.target}」（保留部分混入）` : `已确认为「${opSnap.target}」`,
        1800
      );
    } catch (err) {
      toast.error(`确认人物失败：${err.message}`);
      _syncDecisionGridState();
    } finally {
      state.segmentOpBusy = false;
      _syncSegmentOpButtons();
    }
  }

  async function _openPartialModal(seg, prev) {
    const existing = _getIntervals(prev);
    const defaultVal = existing.map(([a, b]) => `${Number(a).toFixed(2)}-${Number(b).toFixed(2)}`).join("; ");
    const { dur } = _segEffectiveBounds(seg, prev);

    modal.open({
      title: `标记部分混入 #${String(seg.ordinal).padStart(3, "0")}`,
      bodyHtml: `
        <label style="font-size:12px;font-weight:550;">污染区间</label>
        <input class="input mono" id="pm-intervals" type="text" value="${escapeHtml(defaultVal)}" placeholder="0.50-1.20; 2.80-3.40" />
        <label style="font-size:12px;font-weight:550;">保留段文本</label>
        <input class="input" id="pm-text" type="text" value="${escapeHtml(prev.partial_text || "")}" placeholder="多段以 ;; 分隔，留空自动截取" />
      `,
      footerButtons: [
        {
          label: "改用波形拖拽标记",
          className: "btn-ghost",
          onClick: ({ close }) => {
            close();
            _setToolMode("mark");
            toast.info("已开启「标记混入」模式，直接在波形上按住拖拽即可画出红区");
          },
        },
        { label: "取消", className: "btn-ghost" },
        {
          label: "应用标记",
          className: "btn-primary",
          onClick: ({ body, close }) => {
            if (_isInteractionLocked()) return;
            const raw = body.querySelector("#pm-intervals").value.trim();
            const pText = body.querySelector("#pm-text").value;
            if (!raw) {
              toast.warn("请输入至少一个污染区间，或改用波形拖拽标记");
              return;
            }
            const ordStr = String(seg.ordinal);
            const prevLive = state.reviews[ordStr] || prev || {};
            const { dur: liveDur, effStart, effEnd } = _segEffectiveBounds(seg, prevLive);
            const checkDur = liveDur || dur;
            const parsed = [];
            for (const part of raw.split(/[;；]/)) {
              const m = part.trim().match(/^(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)$/);
              if (!m) {
                toast.error(`区间格式无效：${part}`);
                return;
              }
              const a = Number(m[1]);
              const b = Number(m[2]);
              if (!(0 <= a && a < b && b <= checkDur + 0.02)) {
                toast.error(`区间 ${a}-${b} 超出片段范围 (0–${checkDur.toFixed(2)}s)`);
                return;
              }
              parsed.push([a, Math.min(b, checkDur)]);
            }
            const merged = mergeIntervals(parsed, checkDur);
            if (!merged.length) {
              toast.error("有效污染区间为空或过短（单段需至少 0.01 秒）");
              return;
            }
            if (!hasValidKeepSegment(checkDur, merged, effStart, effEnd)) {
              toast.error(
                _isSpeakerAttributionView()
                  ? "保留段不足 0.35 秒或覆盖了整句，请改标重叠或跳过"
                  : "保留段不足 0.35 秒或覆盖了整句，请改选 [2] 非目标"
              );
              return;
            }
            const prevIntervalsNorm =
              prevLive.label === "partial"
                ? _getIntervals(prevLive)
                    .filter((pair) => Array.isArray(pair) && pair.length >= 2)
                    .map(([a, b]) => [_round4(a), _round4(b)])
                    .filter(([a, b]) => b > a)
                    .sort((x, y) => x[0] - y[0] || x[1] - y[1])
                : [];
            const nextIntervalsNorm = merged
              .map(([a, b]) => [_round4(a), _round4(b)])
              .filter(([a, b]) => b > a)
              .sort((x, y) => x[0] - y[0] || x[1] - y[1]);
            const intervalsChanged =
              prevLive.label !== "partial" ||
              JSON.stringify(prevIntervalsNorm) !== JSON.stringify(nextIntervalsNorm);
            const trimmedPText = String(pText ?? "").trim();
            const unchangedAutoPartial =
              !intervalsChanged &&
              Boolean(prevLive.partial_stt_auto) &&
              pText === (prevLive.partial_text || "");

            _pushUndo([ordStr]);
            const nextReview = {
              ...(prevLive.revised_text !== undefined ? { revised_text: prevLive.revised_text } : {}),
              ...(prevLive.boundary_stt_auto ? { boundary_stt_auto: true } : {}),
              ...(prevLive.boundary_adjust ? { boundary_adjust: prevLive.boundary_adjust } : {}),
              ...(prevLive.notes !== undefined && prevLive.notes !== null ? { notes: prevLive.notes } : {}),
              partial_text: trimmedPText === "" ? "" : pText,
              ordinal: seg.ordinal,
              filename: seg.filename,
              label: "partial",
              partial_intervals: merged,
              partial_start: merged[0][0],
              partial_end: merged[0][1],
            };
            if (unchangedAutoPartial) {
              nextReview.partial_stt_auto = true;
              if (Array.isArray(prevLive.partial_texts)) {
                nextReview.partial_texts = prevLive.partial_texts;
              }
            }
            state.reviews[ordStr] = nextReview;
            const partialDirtySeq = _markReviewDirty();

            const ordNum = Number(seg.ordinal);
            const segKey = _segSttKey(seg);
            if (intervalsChanged && trimmedPText === "") {
              _scheduleAutoEditStt(seg);
            } else if (trimmedPText !== "" && !unchangedAutoPartial) {
              _cancelAutoEditStt(segKey || seg);
              _clearPendingEditSttState(seg);
              state.transcriptDraftSeq += 1;
              state.transcriptDraftOrd = seg.ordinal;
              if (segKey) state.manualEditSeqBySeg.set(segKey, state.transcriptDraftSeq);
              _markManualTextDirty(ordNum, partialDirtySeq);
            } else if (!intervalsChanged && trimmedPText === "") {
              _cancelAutoEditStt(segKey || seg);
              _clearPendingEditSttState(seg);
              if (String(prevLive.partial_text ?? "").trim() !== "") {
                state.transcriptDraftSeq += 1;
                state.transcriptDraftOrd = seg.ordinal;
                if (segKey) state.manualEditSeqBySeg.set(segKey, state.transcriptDraftSeq);
                _markManualTextDirty(ordNum, partialDirtySeq);
              }
            }

            deck.setIntervals(merged);
            _rebuildFiltered(true);
            _renderDeck();
            scheduleSaveReviews(150);
            close();
          },
        },
      ],
      onMount: ({ body }) => {
        body.querySelector("#pm-intervals")?.focus();
      },
    });
  }

  function stepSegment(delta) {
    if (_isInteractionLocked() || !state.filteredIndices.length) return;
    const pos = state.filteredIndices.indexOf(state.currentSegIndex);
    if (pos < 0) {
      selectSegment(state.filteredIndices[0], true);
      return;
    }
    const nextPos = pos + delta;
    if (nextPos >= 0 && nextPos < state.filteredIndices.length) {
      selectSegment(state.filteredIndices[nextPos], true);
    }
  }

  // ============================================================================
  // Trust Main Output, Speaker Operations, Export & Multi-Batch Merge
  // ============================================================================

  function _syncLlmCorrectButton() {
    const btn = container.querySelector("#rev-llm-correct-btn");
    if (!btn) return;
    const regroupPending = _isRegroupPending();
    const hasBatch = Boolean(state.currentBatch && state.detail && (state.detail.segments || []).length > 0);
    btn.disabled = !hasBatch || _isInteractionLocked() || llmCorrectBusy || regroupPending;
    btn.textContent = llmCorrectBusy ? "LLM 纠偏中…" : "LLM 字幕纠偏";
    btn.title = regroupPending ? REGROUP_PENDING_HINT : "使用 LLM 结合对齐字幕批量纠偏台词文本";
  }

  function _hasSubtitleContext(seg) {
    const sc = seg?.row?.diagnostics?.subtitle_context;
    if (!sc) return false;
    if (typeof sc === "string") return sc.trim().length > 0;
    if (Array.isArray(sc)) return sc.length > 0;
    if (typeof sc === "object") return Object.keys(sc).length > 0;
    return Boolean(sc);
  }

  function _handleLlmCorrectionProgress(ev) {
    if (!ev || typeof ev !== "object") return;
    const job = activeLlmCorrectJob;
    const refs = job?.modalRefs && !job.modalRefs.closed ? job.modalRefs : null;

    if (refs) {
      refs.progWrap?.classList.remove("is-hidden", "is-error", "is-complete");
      const pct = Math.max(0, Math.min(100, Math.round((Number(ev.progress) || 0) * 100)));
      if (refs.msgEl && ev.message) refs.msgEl.textContent = ev.message;
      if (refs.pctEl) refs.pctEl.textContent = `${pct}%`;
      if (refs.fillEl) refs.fillEl.style.width = `${pct}%`;
    }

    if (ev.status === "complete") {
      activeLlmCorrectJob = null;
      llmCorrectBusy = false;
      _syncLlmCorrectButton();

      const res = ev.result && typeof ev.result === "object" ? ev.result : {};
      const updatedCount = Number(res.updated_count ?? 0);
      const unchangedCount = Number(res.unchanged_count ?? 0);
      const failedBatches = Number(res.failed_batches ?? 0);
      let mergedHere = false;
      let appliedCount = 0;
      let preservedLocalCount = 0;

      if (job && state.currentBatch === job.batchName && res.reviews && typeof res.reviews === "object") {
        mergedHere = true;
        const serverReviews = res.reviews;
        const baseReviews = job.baselineReviews || {};
        const baseTexts = job.baselineTextByOrd || {};
        const segByOrd = new Map(
          (state.detail?.segments || [])
            .filter((s) => s && s.ordinal != null)
            .map((s) => [String(s.ordinal), s])
        );

        const mergedReviews = JSON.parse(JSON.stringify(state.reviews || {}));
        const undoSnapshot = {};
        const appliedOrds = new Set();
        let needsResave = false;

        const allKeys = new Set([
          ...Object.keys(baseReviews),
          ...Object.keys(mergedReviews),
          ...Object.keys(serverReviews),
        ]);

        for (const k of allKeys) {
          const seg = segByOrd.get(k);
          const baseRev = Object.prototype.hasOwnProperty.call(baseReviews, k) ? baseReviews[k] : undefined;
          const localRev = Object.prototype.hasOwnProperty.call(mergedReviews, k) ? mergedReviews[k] : undefined;
          const srvRev = Object.prototype.hasOwnProperty.call(serverReviews, k) ? serverReviews[k] : undefined;

          const baseInfo = baseTexts[k] || {
            isPartial: baseRev?.label === "partial",
            text:
              baseRev?.label === "partial"
                ? String(baseRev?.partial_text ?? "")
                : baseRev && baseRev.revised_text !== undefined && baseRev.revised_text !== null
                ? String(baseRev.revised_text)
                : String(seg?.text ?? seg?.raw_text ?? ""),
          };

          let srvField = "";
          let srvTextVal = undefined;
          if (srvRev && typeof srvRev === "object") {
            if (
              baseInfo.isPartial &&
              srvRev.partial_text !== undefined &&
              srvRev.partial_text !== null &&
              String(srvRev.partial_text) !== baseInfo.text
            ) {
              srvField = "partial_text";
              srvTextVal = String(srvRev.partial_text);
            } else if (
              !baseInfo.isPartial &&
              srvRev.revised_text !== undefined &&
              srvRev.revised_text !== null &&
              String(srvRev.revised_text) !== baseInfo.text
            ) {
              srvField = "revised_text";
              srvTextVal = String(srvRev.revised_text);
            }
          }

          const localIsPartial = localRev?.label === "partial";
          const localText = localIsPartial
            ? String(localRev?.partial_text ?? "")
            : localRev && localRev.revised_text !== undefined && localRev.revised_text !== null
            ? String(localRev.revised_text)
            : String(seg?.text ?? seg?.raw_text ?? "");
          const segKey = seg ? _segSttKey(seg) : "";
          const segManualSeq = (segKey && state.manualEditSeqBySeg.get(segKey)) || 0;
          const ordNum = Number(k);
          const isActivelyEditingOrd =
            (Number.isFinite(ordNum) && state.manualTextVersions.has(ordNum)) ||
            (state.transcriptDirtyOrd !== null && Number(state.transcriptDirtyOrd) === ordNum) ||
            (state.transcriptDraftSeq > state.transcriptSavedSeq &&
              state.transcriptDraftOrd !== null &&
              Number(state.transcriptDraftOrd) === ordNum);
          const localTextDeviated =
            localIsPartial !== baseInfo.isPartial ||
            localText !== baseInfo.text ||
            segManualSeq > (job.startDraftSeq ?? 0) ||
            isActivelyEditingOrd;

          if (srvField) {
            if (localTextDeviated) {
              if (srvTextVal !== localText) {
                preservedLocalCount += 1;
                needsResave = true;
              }
            } else {
              undoSnapshot[k] = localRev !== undefined ? JSON.parse(JSON.stringify(localRev)) : undefined;
              const nextEntry =
                localRev && typeof localRev === "object"
                  ? { ...localRev }
                  : {
                      ordinal: seg ? seg.ordinal : Number(k),
                      filename: seg?.filename || srvRev?.filename || "",
                    };
              if (!nextEntry.filename && (seg?.filename || srvRev?.filename)) {
                nextEntry.filename = seg?.filename || srvRev?.filename;
              }
              if (srvField === "partial_text") {
                nextEntry.partial_text = srvTextVal;
                delete nextEntry.partial_texts;
                delete nextEntry.partial_stt_auto;
              } else {
                nextEntry.revised_text = srvTextVal;
                delete nextEntry.boundary_stt_auto;
              }
              mergedReviews[k] = nextEntry;
              appliedOrds.add(k);
              appliedCount += 1;
            }
          }

          if (JSON.stringify(mergedReviews[k] ?? null) !== JSON.stringify(srvRev ?? null)) {
            needsResave = true;
          }
        }

        if (appliedCount > 0) {
          state.undoStack.push({
            kind: "review",
            label: "LLM 字幕纠偏",
            snapshot: undoSnapshot,
            segIndex: state.currentSegIndex >= 0 ? state.currentSegIndex : job.segIndex,
          });
          if (state.undoStack.length > MAX_UNDO) state.undoStack.shift();
          _syncUndoButton();
        }

        state.reviews = mergedReviews;
        if (state.detail) {
          state.detail.reviews = JSON.parse(JSON.stringify(mergedReviews));
        }
        for (const ordKey of appliedOrds) {
          const seg = segByOrd.get(ordKey);
          const sKey = seg ? _segSttKey(seg) : "";
          if (sKey) state.recentSttByFile.delete(sKey);
          state.recentSttByFile.delete(`ord:${ordKey}`);
        }
        if (needsResave) {
          _markReviewDirty();
          scheduleSaveReviews(150);
        }
        _rebuildFiltered(true);
        const curSeg = _seg();
        const ta = container.querySelector("#rev-transcript");
        const curKey = curSeg ? String(curSeg.ordinal) : "";
        const keepFocusedTranscript = Boolean(
          ta && document.activeElement === ta && curKey && !appliedOrds.has(curKey)
        );
        if (!keepFocusedTranscript) {
          _renderDeck();
        } else {
          _syncSttButton();
          _syncUndoButton();
          _syncLlmCorrectButton();
        }
      }

      if (refs) {
        refs.closeModal();
      }

      const displayUpdated = mergedHere ? appliedCount : updatedCount;
      const failNote = failedBatches > 0 ? `（${failedBatches} 批失败）` : "";
      const keptNote = preservedLocalCount > 0 ? `，保留 ${preservedLocalCount} 句人工修改` : "";
      if (displayUpdated > 0) {
        toast.success(
          `已纠偏 ${displayUpdated} 句${keptNote}，未变化 ${unchangedCount} 句${failNote}（按 Ctrl+Z 可撤销）`,
          5200
        );
      } else {
        toast.info(`已纠偏 0 句${keptNote}，未变化 ${unchangedCount} 句${failNote}`, 4200);
      }
      return;
    }

    if (ev.status === "error") {
      activeLlmCorrectJob = null;
      llmCorrectBusy = false;
      _syncLlmCorrectButton();
      const errMsg = ev.error || ev.message || "未知错误";
      if (refs) {
        refs.progWrap?.classList.add("is-error");
        if (refs.msgEl) refs.msgEl.textContent = `纠偏失败：${errMsg}`;
        refs.restoreControls();
      }
      toast.error(`LLM 字幕纠偏失败：${errMsg}`, 6500);
    }
  }

  function openLlmCorrectionModal() {
    if (!state.currentBatch || !state.detail || _isInteractionLocked()) return;
    if (_isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }
    if (llmCorrectBusy) {
      toast.info("当前已有 LLM 字幕纠偏任务正在后台运行，请稍候");
      return;
    }

    const segs = state.detail.segments || [];
    const totalSegs = segs.length;
    const withTextAll = segs.filter((s) => !_isSegTranscriptEmpty(s)).length;
    const subCtxCount = segs.filter(_hasSubtitleContext).length;
    const activeSpk = String(state.activeSpeaker || "");
    const hasActiveSpk = Boolean(activeSpk && activeSpk !== REMAINING_SPEAKER_KEY);
    const withTextSpk = hasActiveSpk
      ? segs.filter((s) => s.speaker_label === activeSpk && !_isSegTranscriptEmpty(s)).length
      : 0;
    const withTextUnreviewed = segs.filter((s) => !_rev(s)?.label && !_isSegTranscriptEmpty(s)).length;
    const curSeg = _seg();
    const curSegHasText = Boolean(curSeg && !_isSegTranscriptEmpty(curSeg));

    const s = store.settings || {};
    const llmConfigured = Boolean(
      String(s.llm_base_url || "").trim() && String(s.llm_model || "").trim() && s.llm_api_key_set
    );

    let selectedScope = "all";
    let subtitlePath = "";
    let modalRefs = null;

    modal.open({
      title: "LLM 字幕纯文本纠偏",
      size: "md",
      closeOnBackdrop: true,
      bodyHtml: `
        <div class="llm-correct-modal">
          ${
            llmConfigured
              ? `<div class="llm-endpoint-line">
                  <span class="pill pill-success">接口已就绪</span>
                  <span class="mono truncate" title="${escapeHtml(s.llm_base_url || "")}">${escapeHtml(s.llm_model || "")} · ${escapeHtml(s.llm_base_url || "")}</span>
                </div>`
              : `<div class="llm-warn-banner" role="alert">
                  <div class="llm-warn-banner-text">
                    <strong>尚未完成 LLM 接口配置</strong>
                    <span>请先在「偏好设置」中填写 Base URL、Model 与 API Key。</span>
                  </div>
                  <button class="btn btn-xs btn-accent-soft" id="llm-goto-settings-btn" type="button">前往偏好设置</button>
                </div>`
          }

          <div class="llm-ctx-banner">
            <div class="llm-ctx-head">
              <span>当前批次字幕上下文覆盖</span>
              <span class="pill mono ${subCtxCount > 0 ? "pill-success" : "pill-amber"}">${subCtxCount} / ${totalSegs} 句</span>
            </div>
            <div class="llm-ctx-desc">
              ${
                subCtxCount > 0
                  ? `批次共有台词 ${withTextAll} 句，已对齐 ${subCtxCount} 句字幕上下文；仅发送纯文本，不上传音频。`
                  : `批次共有台词 ${withTextAll} 句，当前无内置字幕上下文；可在下方挂载外挂字幕对照，或由 LLM 仅基于台词文本纠错。`
              }
            </div>
          </div>

          <div class="llm-modal-section">
            <div class="llm-modal-section-title">纠偏范围</div>
            <div class="llm-scope-list" id="llm-scope-list" role="radiogroup" aria-label="纠偏范围">
              <label class="llm-scope-option is-selected" data-scope-opt="all">
                <span class="llm-scope-main">
                  <input type="radio" name="llm-scope" value="all" checked />
                  <span>当前批次全部有台词句</span>
                </span>
                <span class="mono muted">${withTextAll} 句</span>
              </label>
              <label class="llm-scope-option ${hasActiveSpk ? "" : "is-disabled"}" data-scope-opt="speaker">
                <span class="llm-scope-main">
                  <input type="radio" name="llm-scope" value="speaker" ${hasActiveSpk ? "" : "disabled"} />
                  <span class="truncate">仅当前筛选角色${hasActiveSpk ? `：${escapeHtml(activeSpk)}` : ""}</span>
                </span>
                <span class="mono muted">${hasActiveSpk ? `${withTextSpk} 句` : "请先筛选角色"}</span>
              </label>
              <label class="llm-scope-option" data-scope-opt="unreviewed">
                <span class="llm-scope-main">
                  <input type="radio" name="llm-scope" value="unreviewed" />
                  <span>仅未审句</span>
                </span>
                <span class="mono muted">${withTextUnreviewed} 句</span>
              </label>
              <label class="llm-scope-option ${curSeg ? "" : "is-disabled"}" data-scope-opt="current">
                <span class="llm-scope-main">
                  <input type="radio" name="llm-scope" value="current" ${curSeg ? "" : "disabled"} />
                  <span>仅当前句${curSeg ? ` (#${String(curSeg.ordinal).padStart(3, "0")})` : ""}</span>
                </span>
                <span class="mono muted">${curSeg ? (curSegHasText ? "1 句" : "无台词") : "未选中"}</span>
              </label>
            </div>
          </div>

          <div class="llm-modal-section">
            <div class="llm-modal-section-title">外挂字幕文件（可选，.ass / .srt / .vtt）</div>
            <div class="llm-sub-picker-row">
              <input class="input input-sm mono" id="llm-sub-path" type="text" readonly placeholder="留空则默认复用批次已对齐字幕；可临时挂载外挂字幕…" />
              <button class="btn btn-xs" id="llm-sub-browse" type="button">浏览…</button>
              <button class="btn btn-xs btn-ghost" id="llm-sub-clear" type="button" disabled>清除</button>
            </div>
          </div>

          <div class="install-modal-progress is-hidden" id="llm-prog-wrap">
            <div class="install-modal-prog-head">
              <span class="truncate" id="llm-prog-msg">正在准备 LLM 字幕纠偏…</span>
              <span class="mono" id="llm-prog-pct" style="color:var(--accent);">0%</span>
            </div>
            <div class="progress-track"><div class="progress-fill" id="llm-prog-fill"></div></div>
          </div>
        </div>
      `,
      footerButtons: [
        { id: "llm-cancel-btn", label: "取消", className: "btn-ghost" },
        {
          id: "llm-start-btn",
          label: "开始纠偏",
          className: "btn-primary",
          disabled: !llmConfigured,
          onClick: async ({ body, footer, close, button }) => {
            if (!llmConfigured || llmCorrectBusy || !state.currentBatch) return;
            const progWrap = body.querySelector("#llm-prog-wrap");
            const msgEl = body.querySelector("#llm-prog-msg");
            const pctEl = body.querySelector("#llm-prog-pct");
            const fillEl = body.querySelector("#llm-prog-fill");
            const cancelBtn = footer?.querySelector("#llm-cancel-btn");
            const subBrowseBtn = body.querySelector("#llm-sub-browse");
            const subClearBtn = body.querySelector("#llm-sub-clear");

            const setModalDisabled = (disabled) => {
              button.disabled = disabled || !llmConfigured;
              if (cancelBtn) cancelBtn.disabled = disabled;
              if (subBrowseBtn) subBrowseBtn.disabled = disabled;
              if (subClearBtn) subClearBtn.disabled = disabled || !subtitlePath;
              body.querySelectorAll('input[name="llm-scope"]').forEach((r) => {
                if (disabled) {
                  r.disabled = true;
                } else {
                  const val = r.value;
                  r.disabled = (val === "speaker" && !hasActiveSpk) || (val === "current" && !curSeg);
                }
              });
            };

            const restoreControls = () => {
              setModalDisabled(false);
              button.textContent = "开始纠偏";
            };

            // Flush any pending unsaved transcript / label edits before server reads reviews
            const saved = await flushPendingSave();
            if (!saved) {
              toast.error("当前标注尚未保存成功，无法启动 LLM 字幕纠偏");
              return;
            }

            const batchName = state.currentBatch;
            const baselineReviews = JSON.parse(JSON.stringify(state.reviews || {}));
            const baselineTextByOrd = {};
            for (const sItem of state.detail?.segments || []) {
              if (!sItem || sItem.ordinal == null) continue;
              const k = String(sItem.ordinal);
              const revItem = baselineReviews[k];
              const isPartial = revItem?.label === "partial";
              baselineTextByOrd[k] = {
                isPartial,
                text: isPartial
                  ? String(revItem?.partial_text ?? "")
                  : revItem && revItem.revised_text !== undefined && revItem.revised_text !== null
                  ? String(revItem.revised_text)
                  : String(sItem.text ?? sItem.raw_text ?? ""),
              };
            }
            const segIndex = state.currentSegIndex;
            const payload = { scope: selectedScope };
            if (selectedScope === "speaker" && activeSpk) {
              payload.speaker = activeSpk;
            } else if (selectedScope === "current" && curSeg) {
              payload.ordinal = Number(curSeg.ordinal);
            }
            if (subtitlePath) {
              payload.subtitle_path = subtitlePath;
            }

            llmCorrectBusy = true;
            _syncLlmCorrectButton();
            setModalDisabled(true);
            button.textContent = "纠偏中…";
            progWrap?.classList.remove("is-hidden", "is-error", "is-complete");
            if (msgEl) msgEl.textContent = "正在提交 LLM 字幕纠偏任务…";
            if (pctEl) pctEl.textContent = "0%";
            if (fillEl) fillEl.style.width = "0%";

            modalRefs = {
              progWrap,
              msgEl,
              pctEl,
              fillEl,
              startBtn: button,
              cancelBtn,
              restoreControls,
              closeModal: close,
              closed: false,
            };
            activeLlmCorrectJob = {
              batchName,
              baselineReviews,
              baselineTextByOrd,
              startDraftSeq: state.transcriptDraftSeq,
              segIndex,
              modalRefs,
            };

            try {
              await api.post(`/api/batches/${encodeURIComponent(batchName)}/llm-correct`, payload);
            } catch (err) {
              activeLlmCorrectJob = null;
              llmCorrectBusy = false;
              _syncLlmCorrectButton();
              if (modalRefs && !modalRefs.closed) {
                progWrap?.classList.add("is-error");
                if (msgEl) msgEl.textContent = `启动失败：${err.message}`;
                restoreControls();
              }
              toast.error(`启动 LLM 字幕纠偏失败：${err.message}`);
            }
          },
        },
      ],
      onMount: ({ body, close }) => {
        const gotoBtn = body.querySelector("#llm-goto-settings-btn");
        if (gotoBtn) {
          gotoBtn.addEventListener("click", () => {
            close();
            switchView?.("settings", { focusSection: "llm" });
          });
        }

        const scopeList = body.querySelector("#llm-scope-list");
        scopeList?.addEventListener("change", (ev) => {
          const radio = ev.target.closest('input[name="llm-scope"]');
          if (!radio || radio.disabled) return;
          selectedScope = radio.value || "all";
          scopeList.querySelectorAll(".llm-scope-option").forEach((opt) => {
            opt.classList.toggle("is-selected", opt.dataset.scopeOpt === selectedScope);
          });
        });

        const subInput = body.querySelector("#llm-sub-path");
        const subBrowse = body.querySelector("#llm-sub-browse");
        const subClear = body.querySelector("#llm-sub-clear");

        subBrowse?.addEventListener("click", async () => {
          try {
            const picked = await api.post("/api/dialog/pick-files", {
              kind: "subtitle",
              title: "选择外挂字幕文件 (.ass / .srt / .vtt)",
              multiple: false,
            });
            const chosen = Array.isArray(picked) ? picked[0] : typeof picked === "string" ? picked : "";
            if (!chosen) return;
            subtitlePath = String(chosen).trim();
            if (subInput) {
              subInput.value = subtitlePath;
              subInput.title = subtitlePath;
            }
            if (subClear) subClear.disabled = !subtitlePath;
          } catch (err) {
            toast.error(`选择字幕文件失败：${err.message}`);
          }
        });

        subClear?.addEventListener("click", () => {
          subtitlePath = "";
          if (subInput) {
            subInput.value = "";
            subInput.title = "";
          }
          if (subClear) subClear.disabled = true;
        });
      },
      onClose: () => {
        if (modalRefs) {
          modalRefs.closed = true;
        }
      },
    });
  }

  function _syncTrustMainButton() {
    const btn = container.querySelector("#rev-trust-main-btn");
    if (!btn) return;
    const regroupPending = _isRegroupPending();
    const hasSpeakers = _batchSpeakers().length > 0;
    const isAllView = _isAllSpeakersView();
    const isRemainingSelected = hasSpeakers && _isRemainingSpeakerActive();
    const isMinorSelected =
      hasSpeakers && Boolean(state.activeSpeaker) && !isRemainingSelected && _isMinorSpeakerLabel(state.activeSpeaker);
    btn.disabled = _isInteractionLocked() || !state.detail || regroupPending;
    btn.classList.toggle("is-needs-speaker", !regroupPending && (isMinorSelected || isRemainingSelected));
    btn.textContent = "一键信任主输出";
    if (regroupPending) {
      btn.title = REGROUP_PENDING_HINT;
    } else if (isAllView) {
      btn.title = "按程序当前人物分类，将所有具体人物未标注的主输出标为已确认（自动跳过 _minor_speakers）";
    } else if (isRemainingSelected) {
      btn.title = "「剩余未归属」为未归属单句，无法直接信任，请先归入具体人物或切回全部人物";
    } else if (isMinorSelected) {
      btn.title = "「_minor_speakers」为未归属散句，无法直接信任，请先归入具体人物或切回全部人物";
    } else if (hasSpeakers && state.activeSpeaker) {
      btn.title = `仅将「${state.activeSpeaker}」未标注的主输出片段一键标为目标（不影响其他人物）`;
    } else {
      btn.title = "将未标注的主输出片段一键标为目标";
    }
  }

  async function trustMainOutput() {
    if (!state.detail || _isInteractionLocked()) return;
    if (_isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }
    if (_isAllSpeakersView()) {
      const pending = state.detail.segments.filter(
        (seg) =>
          seg.view === "A" &&
          !_isMinorSpeakerLabel(seg.speaker_label, seg.speaker_kind) &&
          Boolean(String(seg.speaker_label || "").trim()) &&
          !state.reviews[String(seg.ordinal)]?.label
      );
      const minorSkipped = state.detail.segments.filter(
        (seg) =>
          seg.view === "A" &&
          _isMinorSpeakerLabel(seg.speaker_label, seg.speaker_kind) &&
          !state.reviews[String(seg.ordinal)]?.label
      ).length;
      if (!pending.length) {
        toast.info(
          minorSkipped > 0
            ? `没有待标注的具体人物主输出片段（已自动跳过 ${minorSkipped} 段 _minor_speakers）`
            : "没有待标注的具体人物主输出片段"
        );
        return;
      }
      const spkCount = new Set(pending.map((seg) => String(seg.speaker_label).trim())).size;
      const skipHint =
        minorSkipped > 0
          ? `自动跳过 ${minorSkipped} 段 _minor_speakers 未归属散句，`
          : "自动跳过 _minor_speakers，";
      const ok = await modal.confirm({
        title: "按各自人物一键信任主输出",
        message: `将按程序当前人物分类，把 ${spkCount} 位具体人物共 ${pending.length} 段未标注主输出标为「已确认人物」（${skipHint}随时可 Ctrl+Z 撤销）。继续？`,
        confirmText: `确认归属 (${pending.length})`,
      });
      if (!ok) return;

      _pushUndo(pending.map((s) => s.ordinal));
      for (const seg of pending) {
        const prev = state.reviews[String(seg.ordinal)];
        state.reviews[String(seg.ordinal)] = {
          ...(prev && typeof prev === "object" ? prev : {}),
          ordinal: seg.ordinal,
          filename: seg.filename,
          label: "correct",
        };
      }
      _markReviewDirty();
      _rebuildFiltered(true);
      _renderDeck();
      await saveReviewsNow(true);
      toast.success(
        minorSkipped > 0
          ? `已按各自人物确认 ${spkCount} 位人物共 ${pending.length} 段主输出（跳过 ${minorSkipped} 段 _minor_speakers）`
          : `已按各自人物确认 ${spkCount} 位人物共 ${pending.length} 段主输出`
      );
      return;
    }

    const targetSpeaker = state.activeSpeaker;
    if (_isRemainingSpeakerActive(targetSpeaker)) {
      toast.warn("「剩余未归属」为未归属单句，无法直接信任，请先归入具体人物或切回全部人物");
      return;
    }
    if (targetSpeaker && _isMinorSpeakerLabel(targetSpeaker)) {
      toast.warn("「_minor_speakers」为未归属散句，无法直接信任，请先归入具体人物或切回全部人物");
      return;
    }
    const pending = state.detail.segments.filter(
      (seg) =>
        seg.view === "A" &&
        (!targetSpeaker || seg.speaker_label === targetSpeaker) &&
        !state.reviews[String(seg.ordinal)]?.label
    );
    if (!pending.length) {
      toast.info(`${targetSpeaker ? `「${targetSpeaker}」` : "当前范围"}没有待标注的主输出片段`);
      return;
    }
    const ok = await modal.confirm({
      title: "一键信任主输出",
      message: targetSpeaker
        ? `将仅把「${targetSpeaker}」的 ${pending.length} 段未标注主输出全部标为「目标」（不影响其他人物），随时可 Ctrl+Z 撤销。继续？`
        : `将把 ${pending.length} 段未标注的主输出全部标为「目标」，随时可 Ctrl+Z 撤销。继续？`,
      confirmText: `标为目标 (${pending.length})`,
    });
    if (!ok) return;

    _pushUndo(pending.map((s) => s.ordinal));
    for (const seg of pending) {
      const prev = state.reviews[String(seg.ordinal)];
      state.reviews[String(seg.ordinal)] = {
        ...(prev && typeof prev === "object" ? prev : {}),
        ordinal: seg.ordinal,
        filename: seg.filename,
        label: "correct",
      };
    }
    _markReviewDirty();
    _rebuildFiltered(true);
    _renderDeck();
    await saveReviewsNow(true);
    toast.success(
      targetSpeaker
        ? `已将「${targetSpeaker}」的 ${pending.length} 段主输出标为「目标」`
        : `已将 ${pending.length} 段主输出标为「目标」`
    );
  }

  async function renameActiveSpeaker() {
    if (
      !state.currentBatch ||
      !state.activeSpeaker ||
      _isRemainingSpeakerActive() ||
      state.activeSpeaker === "_minor_speakers" ||
      _isInteractionLocked()
    ) {
      return;
    }
    if (!_isBatchStructureEditable()) {
      toast.warn(_structEditLockHint());
      return;
    }
    const next = await modal.prompt({
      title: "重命名人物",
      label: `将「${state.activeSpeaker}」重命名为：`,
      hint: "不可使用系统保留名或已存在的人物名（如需合并请使用「合并到…」）",
      value: state.activeSpeaker,
      confirmText: "重命名",
    });
    if (!next || !next.trim() || next.trim() === state.activeSpeaker || _isInteractionLocked()) return;
    if (!_isBatchStructureEditable()) {
      toast.warn(_structEditLockHint());
      return;
    }
    const batchId = state.currentBatch;
    const prevSpeaker = state.activeSpeaker;
    const prevOrd = _seg()?.ordinal ?? null;
    const prevSpeakers = new Set(
      (state.detail?.speakers || []).map((s) => String(s?.speaker_label || "").trim()).filter(Boolean)
    );
    deck.cancelDrag?.();
    state.segmentOpBusy = true;
    _syncSegmentOpButtons();
    try {
      const saved = await flushPendingSave();
      if (!saved) return;
      if (!(await flushSeedSaves())) {
        toast.error("选种状态保存存在失败，已取消重命名人物，请确认后重试");
        return;
      }
      const requestSaveSeq = state.reviewSaveSeq;
      const updated = await api.post(`/api/batches/${encodeURIComponent(batchId)}/speakers/rename`, {
        old_label: prevSpeaker,
        new_label: next.trim(),
      });
      const nextSpeakers = (updated?.speakers || [])
        .map((s) => String(s?.speaker_label || "").trim())
        .filter(Boolean);
      const apiRenamed = String(updated?.renamed_to || "").trim();
      let resolvedName = apiRenamed;
      if (!resolvedName) {
        const addedSpeakers = nextSpeakers.filter((lbl) => !prevSpeakers.has(lbl));
        if (addedSpeakers.length === 1) {
          resolvedName = addedSpeakers[0];
        } else if (addedSpeakers.length > 1) {
          resolvedName = addedSpeakers.find((lbl) => lbl === next.trim()) || addedSpeakers[0];
        } else if (nextSpeakers.includes(prevSpeaker)) {
          resolvedName = prevSpeaker;
        }
      }
      if (!resolvedName) {
        resolvedName = next.trim();
      }
      state.activeSpeaker = resolvedName;
      _applyBatchDetail(updated, { keepSpeaker: true, keepOrdinal: prevOrd, preserveUndo: true, requestSaveSeq });
      const finalName = state.activeSpeaker || resolvedName;
      if (finalName !== prevSpeaker) {
        _pushBatchEditUndo({ label: "重命名人物", prevOrdinal: prevOrd, prevSpeaker });
        toast.success(`人物已重命名为「${finalName}」`);
      } else {
        toast.info(`人物名仍为「${finalName}」，未发生变更`);
      }
    } catch (err) {
      toast.error(`重命名失败：${err.message}`);
    } finally {
      state.segmentOpBusy = false;
      _syncSegmentOpButtons();
    }
  }

  async function mergeActiveSpeaker() {
    if (!state.currentBatch || !state.activeSpeaker || _isRemainingSpeakerActive() || !state.detail || _isInteractionLocked()) {
      return;
    }
    if (!_isBatchStructureEditable()) {
      toast.warn(_structEditLockHint());
      return;
    }
    const others = (state.detail.speakers || [])
      .map((s) => s.speaker_label)
      .filter((lbl) => lbl && lbl !== state.activeSpeaker);
    if (!others.length) {
      toast.info("当前批次没有其他可合并的目标人物");
      return;
    }
    modal.open({
      title: `合并人物「${state.activeSpeaker}」`,
      bodyHtml: `
        <div class="muted" style="font-size:12px;">将「${escapeHtml(state.activeSpeaker)}」的全部切片与标注并入目标人物：</div>
        <select class="select" id="spk-merge-target">
          ${others.map((lbl) => `<option value="${escapeHtml(lbl)}">${escapeHtml(lbl)}</option>`).join("")}
        </select>
      `,
      footerButtons: [
        { label: "取消", className: "btn-ghost" },
        {
          label: "确认合并",
          className: "btn-primary",
          onClick: async ({ body, close }) => {
            if (_isInteractionLocked()) return;
            if (!_isBatchStructureEditable()) {
              toast.warn(_structEditLockHint());
              return;
            }
            const batchId = state.currentBatch;
            const target = body.querySelector("#spk-merge-target").value;
            const prevSpeaker = state.activeSpeaker;
            const prevOrd = _seg()?.ordinal ?? null;
            close();
            deck.cancelDrag?.();
            state.segmentOpBusy = true;
            _syncSegmentOpButtons();
            try {
              const saved = await flushPendingSave();
              if (!saved) return;
              if (!(await flushSeedSaves())) {
                toast.error("选种状态保存存在失败，已取消合并人物，请确认后重试");
                return;
              }
              const requestSaveSeq = state.reviewSaveSeq;
              const updated = await api.post(`/api/batches/${encodeURIComponent(batchId)}/speakers/merge`, {
                source_label: prevSpeaker,
                target_label: target,
              });
              state.activeSpeaker = target;
              _applyBatchDetail(updated, { keepSpeaker: true, keepOrdinal: prevOrd, preserveUndo: true, requestSaveSeq });
              _pushBatchEditUndo({ label: "合并人物", prevOrdinal: prevOrd, prevSpeaker });
              toast.success(`已合并至「${target}」`);
            } catch (err) {
              toast.error(`合并失败：${err.message}`);
            } finally {
              state.segmentOpBusy = false;
              _syncSegmentOpButtons();
            }
          },
        },
      ],
    });
  }

  function exitSeedMode() {
    if (!state.seedMode || _isInteractionLocked()) return;
    state.seedMode = false;
    if (state.filter === "seeds") state.filter = "all";
    _renderSpeakerStrip();
    _renderFilterChips();
    _renderDecisionGrid();
    _renderExportFooter();
    _rebuildFiltered(false);
    _syncSelectionToFiltered({ autoPlay: false });
  }

  function toggleSeedMode() {
    if (!state.currentBatch || !state.detail || _isInteractionLocked()) return;
    if (state.seedMode) {
      exitSeedMode();
      return;
    }
    if (_isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }
    if (_isRemainingSpeakerActive()) {
      return;
    }

    const speakers = (state.detail.speakers || []).filter((s) => s.speaker_label);
    if (speakers.length > 0) {
      if (_isNonSeedableSpeaker(state.activeSpeaker)) {
        const firstValid = speakers.find((s) => s.speaker_label !== "_minor_speakers" && s.kind !== "minor");
        if (!firstValid) {
          toast.warn("当前批次没有可导出种子的有效人物");
          return;
        }
        state.activeSpeaker = firstValid.speaker_label;
        _clearMultiSelection({ render: false });
        _syncExportSpeakerState();
      }
    } else if (!(state.detail.segments || []).length) {
      return;
    }

    state.seedMode = true;
    state.filter = "all";
    _syncSeedExportName();
    _renderSpeakerStrip();
    _renderFilterChips();
    _renderDecisionGrid();
    _renderExportFooter();
    _rebuildFiltered(false);
    _syncSelectionToFiltered({ autoPlay: false });
    _updateSeedStats();
  }

  function setCurrentSeed(isSeed) {
    const seg = _seg();
    if (!seg || !state.currentBatch || _isInteractionLocked()) return;
    if (_isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }

    const posBefore = state.filteredIndices.indexOf(state.currentSegIndex);
    const nextCandidate =
      posBefore >= 0 && posBefore + 1 < state.filteredIndices.length
        ? state.filteredIndices[posBefore + 1]
        : posBefore > 0
        ? state.filteredIndices[posBefore - 1]
        : -1;

    const nextVal = Boolean(isSeed);
    const ordKey = String(seg.ordinal);
    const hadOverride = Object.prototype.hasOwnProperty.call(state.seedOverrides, ordKey);
    const prevOverride = hadOverride
      ? state.seedOverrides[ordKey]
      : Boolean(seg.is_seed) !== Boolean(seg.seed_auto)
      ? Boolean(seg.is_seed)
      : null;
    const prevIsSeed = Boolean(seg.is_seed);
    const baselineSnapshots = {
      [ordKey]: {
        isSeed: prevIsSeed,
        hadOverride,
        override: hadOverride ? Boolean(state.seedOverrides[ordKey]) : undefined,
      },
    };
    const nextStates = {
      [ordKey]: {
        isSeed: nextVal,
        hadOverride: true,
        override: nextVal,
      },
    };
    let pushedUndo = null;
    if (prevIsSeed !== nextVal || prevOverride !== nextVal) {
      pushedUndo = {
        kind: "seeds",
        prevIsSeed: { [ordKey]: prevIsSeed },
        prevOverrides: { [ordKey]: prevOverride },
        segIndex: state.currentSegIndex,
      };
      state.undoStack.push(pushedUndo);
      if (state.undoStack.length > MAX_UNDO) state.undoStack.shift();
      _syncUndoButton();
    }
    state.seedOverrides[ordKey] = nextVal;

    const batchName = state.currentBatch;
    const segByOrd = new Map([[Number(seg.ordinal), seg]]);
    _enqueueSeedSave({
      batchName,
      overrides: { [ordKey]: nextVal },
      nextStates,
      baselineSnapshots,
      segByOrd,
      errorPrefix: "保存选种状态失败",
      onRollbackUndo: () => {
        if (pushedUndo && state.undoStack[state.undoStack.length - 1] === pushedUndo) {
          state.undoStack.pop();
        }
      },
    });

    seg.is_seed = nextVal;
    _rebuildFiltered(true);
    const stillVisible = state.filteredIndices.includes(state.currentSegIndex);
    const autoNext = Boolean(container.querySelector("#rev-autonext-chk")?.checked);

    if (!state.filteredIndices.length) {
      _clearCurrentSelection();
    } else if (!stillVisible) {
      // Removed from the active filter (e.g., un-seeding under "已选种子"):
      // the next item shifted into posBefore, so select nextCandidate once without double-stepping.
      const targetIdx =
        nextCandidate >= 0 && state.filteredIndices.includes(nextCandidate)
          ? nextCandidate
          : state.filteredIndices[0];
      selectSegment(targetIdx, autoNext);
    } else if (autoNext) {
      _renderDeck();
      stepSegment(1);
    } else {
      _renderDeck();
    }
    _updateSeedStats();
  }

  function resetScopedSeedsToAuto() {
    if (!state.currentBatch || !state.detail || _isInteractionLocked()) return;
    if (_isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }
    const scoped = _scopedSegments();
    if (!scoped.length) return;
    const prevIsSeed = {};
    const prevOverrides = {};
    const baselineSnapshots = {};
    const nextStates = {};
    const segByOrd = new Map();
    let hasDiff = false;
    for (const seg of scoped) {
      const ordKey = String(seg.ordinal);
      segByOrd.set(Number(seg.ordinal), seg);
      const hadOverride = Object.prototype.hasOwnProperty.call(state.seedOverrides, ordKey);
      const curIsSeed = Boolean(seg.is_seed);
      const autoIsSeed = Boolean(seg.seed_auto);
      prevIsSeed[ordKey] = curIsSeed;
      prevOverrides[ordKey] = hadOverride ? state.seedOverrides[ordKey] : curIsSeed !== autoIsSeed ? curIsSeed : null;
      baselineSnapshots[ordKey] = {
        isSeed: curIsSeed,
        hadOverride,
        override: hadOverride ? Boolean(state.seedOverrides[ordKey]) : undefined,
      };
      nextStates[ordKey] = {
        isSeed: autoIsSeed,
        hadOverride: false,
        override: undefined,
      };
      if (hadOverride || curIsSeed !== autoIsSeed) {
        hasDiff = true;
      }
    }
    let pushedUndo = null;
    if (hasDiff) {
      pushedUndo = {
        kind: "seeds",
        prevIsSeed,
        prevOverrides,
        segIndex: state.currentSegIndex,
      };
      state.undoStack.push(pushedUndo);
      if (state.undoStack.length > MAX_UNDO) state.undoStack.shift();
      _syncUndoButton();
    }
    const overrides = {};
    for (const seg of scoped) {
      const ordKey = String(seg.ordinal);
      seg.is_seed = Boolean(seg.seed_auto);
      delete state.seedOverrides[ordKey];
      overrides[ordKey] = null;
    }
    _rebuildFiltered(true);
    _syncSelectionToFiltered({ autoPlay: false });
    _updateSeedStats();

    const batchName = state.currentBatch;
    _enqueueSeedSave({
      batchName,
      overrides,
      nextStates,
      baselineSnapshots,
      segByOrd,
      errorPrefix: "恢复推荐种子失败",
      onRollbackUndo: () => {
        if (pushedUndo && state.undoStack[state.undoStack.length - 1] === pushedUndo) {
          state.undoStack.pop();
        }
      },
    });

    toast.info("已恢复推荐种子");
  }

  async function exportSelectedSeeds() {
    if (!state.currentBatch || !state.detail || state.seedExportBusy || _isInteractionLocked()) return;
    if (_isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }

    const batchName = state.currentBatch;
    const speakerLabel = _isRemainingSpeakerActive() ? "" : state.activeSpeaker || "";
    const nameInput = container.querySelector("#seed-exp-name");
    const speakerName =
      nameInput?.value.trim() ||
      (!_isNonSeedableSpeaker(state.activeSpeaker) ? state.activeSpeaker : "") ||
      "target";

    const btn = container.querySelector("#seed-run-export-btn");
    state.seedExportBusy = true;
    if (btn) {
      btn.disabled = true;
      btn.textContent = "导出中…";
    }
    try {
      const saved = await flushPendingSave();
      if (!saved) {
        toast.error("当前标注尚未保存成功，已取消导出种子，请先重试保存");
        return;
      }
      if (!(await flushSeedSaves())) {
        toast.error("选种状态保存存在失败，已取消导出种子，请确认选中项后重试");
        return;
      }
      const ordinals = _scopedSegments()
        .filter((s) => s.is_seed === true)
        .map((s) => Number(s.ordinal))
        .filter(Number.isFinite)
        .sort((a, b) => a - b);
      if (ordinals.length === 0) {
        toast.warn("请至少保留或选择 1 句种子音频");
        return;
      }
      const res = await api.post(`/api/batches/${encodeURIComponent(batchName)}/speakers/export-seeds`, {
        speaker_label: speakerLabel,
        speaker_name: speakerName,
        ordinals,
      });
      const count = res?.count || res?.paths?.length || ordinals.length;
      toast.success(`已导出 ${count} 句参考种子至 ${res?.output_dir || ""}`);
      if (res?.output_dir) {
        api.post("/api/open-path", { path: res.output_dir }).catch(() => {});
      }
    } catch (err) {
      toast.error(`导出种子失败：${err.message}`);
    } finally {
      state.seedExportBusy = false;
      if (btn) {
        btn.disabled = false;
        btn.textContent = "导出种子";
      }
    }
  }

  async function runExportDataset() {
    if (!state.currentBatch || state.exportBusy) return;
    if (_isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }
    if (_isRemainingSpeakerActive()) {
      toast.warn("当前处于「剩余未归属」视图，请先将片段改归至具名角色，再切换至对应角色导出");
      return;
    }
    if (_batchSpeakers().length >= 2 && !state.activeSpeaker) {
      toast.warn(
        "当前批次包含多个说话人，请先在上方人物栏选择单个说话人再导出；如需跨批次合并请使用「合并多批次数据集」"
      );
      return;
    }
    const saved = await saveReviewsNow(true);
    if (!saved) return;

    const outputMode = container.querySelector("#exp-mode").value;
    const speakerName = container.querySelector("#exp-speaker").value.trim() || "target";
    const language = container.querySelector("#exp-lang").value;
    const exportFormat = container.querySelector("#exp-format").value;
    const quality = container.querySelector("#exp-quality").value;
    const conditionDuration = container.querySelector("#exp-cond-dur").checked;
    const gptList = container.querySelector("#exp-gpt-list").checked;
    const expVideoChk = container.querySelector("#exp-video-clips");
    const exportVideoClips = Boolean(expVideoChk && !expVideoChk.disabled && expVideoChk.checked);
    const onlyActiveSpk = Boolean(state.activeSpeaker && container.querySelector("#exp-only-spk").checked);
    const fadeMs = Number(container.querySelector("#exp-fade-ms").value);
    const padMs = Number(container.querySelector("#exp-pad-ms").value);

    let destination = null;
    try {
      if (outputMode === "folder") {
        destination = await api.post("/api/dialog/pick-folder", {
          title: "选择数据集导出目标文件夹",
          initial_dir: state.detail?.path || "",
        });
      } else {
        const suffix = onlyActiveSpk ? `_${state.activeSpeaker}` : "";
        destination = await api.post("/api/dialog/save-file", {
          kind: "zip",
          title: "导出复核数据集 ZIP",
          default_ext: ".zip",
          initial_file: `${state.currentBatch}${suffix}_reviewed.zip`,
        });
      }
    } catch (err) {
      toast.error(err.message);
      return;
    }
    if (!destination) return;

    state.exportBusy = true;
    _setExportProgress(true, 0.05, "正在导出数据集…");
    try {
      await api.post(`/api/batches/${encodeURIComponent(state.currentBatch)}/export`, {
        destination,
        speaker: speakerName,
        language,
        quality,
        export_format: exportFormat,
        output_mode: outputMode,
        condition_duration: conditionDuration,
        gpt_list: gptList,
        export_video_clips: exportVideoClips,
        fade_ms: fadeMs,
        pad_ms: padMs,
        ...(onlyActiveSpk ? { speaker_label_filter: state.activeSpeaker } : {}),
      });
    } catch (err) {
      state.exportBusy = false;
      _setExportProgress(false, 0, "");
      toast.error(`启动导出失败：${err.message}`);
    }
  }

  function _setExportProgress(visible, progress, msg) {
    const strip = container.querySelector("#exp-progress-strip");
    strip.classList.toggle("is-hidden", !visible);
    container.querySelector("#exp-run-btn").disabled = visible || _isRegroupPending();
    if (visible) {
      container.querySelector("#exp-progress-fill").style.width = `${Math.max(4, Math.min(100, Math.round((progress || 0) * 100)))}%`;
      container.querySelector("#exp-progress-msg").textContent = msg || "处理中…";
    }
  }

  function _resolveMergeBatchMeta(b) {
    const accepted = Math.max(0, Number(b.accepted_count ?? 0) || 0);
    const hasReview = Boolean(b.has_review);
    const expReviewed =
      b.exportable_reviewed_count !== undefined && b.exportable_reviewed_count !== null
        ? Math.max(0, Number(b.exportable_reviewed_count) || 0)
        : hasReview
        ? accepted
        : 0;
    const expCount =
      b.exportable_count !== undefined && b.exportable_count !== null
        ? Math.max(0, Number(b.exportable_count) || 0)
        : hasReview
        ? expReviewed
        : accepted;

    if (hasReview && expReviewed > 0) {
      return {
        checked: true,
        disabled: false,
        estCount: expReviewed,
        trustFallback: false,
        statusCls: "is-reviewed",
        statusText: `已审 ${expReviewed}/${accepted}句`,
        statusTitle: "",
      };
    }
    if (hasReview && expReviewed === 0) {
      return {
        checked: false,
        disabled: true,
        estCount: 0,
        trustFallback: false,
        statusCls: "is-empty",
        statusText: "已全排除 0句",
        statusTitle: "该批次已标注片段均被排除，无可导出内容",
      };
    }
    if (!hasReview && expCount > 0) {
      return {
        checked: false,
        disabled: false,
        estCount: expCount,
        trustFallback: true,
        statusCls: "is-fallback",
        statusText: `未审 · 信任主输出 ${expCount}句`,
        statusTitle: "该批次尚未标注，勾选后合并时将自动按主输出导出",
      };
    }
    return {
      checked: false,
      disabled: true,
      estCount: 0,
      trustFallback: false,
      statusCls: "is-empty",
      statusText: "无可用片段",
      statusTitle: "",
    };
  }

  function _resolveMergeSpeakerMeta(s) {
    const accepted = Math.max(0, Number(s.accepted_count ?? 0) || 0);
    const reviewable = Math.max(0, Number(s.reviewable_count ?? 0) || 0);
    const denom = accepted || reviewable || 0;
    const hasReview = Boolean(s.has_review);
    const expReviewed =
      s.exportable_reviewed_count !== undefined && s.exportable_reviewed_count !== null
        ? Math.max(0, Number(s.exportable_reviewed_count) || 0)
        : hasReview
        ? accepted
        : 0;
    const expCount =
      s.exportable_count !== undefined && s.exportable_count !== null
        ? Math.max(0, Number(s.exportable_count) || 0)
        : hasReview
        ? expReviewed
        : accepted;

    if (hasReview && expReviewed > 0) {
      return {
        disabled: false,
        estCount: expReviewed,
        trustFallback: false,
        statusCls: "is-reviewed",
        statusText: `已审 ${expReviewed}/${denom}句`,
        statusTitle: "",
      };
    }
    if (!hasReview && expCount > 0) {
      return {
        disabled: false,
        estCount: expCount,
        trustFallback: true,
        statusCls: "is-fallback",
        statusText: `未审 · 信任主输出 ${expCount}句`,
        statusTitle: "该说话人尚未标注，勾选后合并时将自动按主输出导出",
      };
    }
    if (hasReview && expReviewed === 0) {
      return {
        disabled: true,
        estCount: 0,
        trustFallback: false,
        statusCls: "is-empty",
        statusText: "已全排除 0句",
        statusTitle: "该说话人已标注片段均被排除，无可导出内容",
      };
    }
    return {
      disabled: true,
      estCount: 0,
      trustFallback: false,
      statusCls: "is-empty",
      statusText: "无可用片段",
      statusTitle: "",
    };
  }

  function _buildBatchSearchHaystack(b) {
    const batchName = String(b?.name || "");
    const modeTag = BATCH_MODE_LABELS[b?.mode] || (b?.has_speaker_tree ? "多角色" : "单角色");
    const parts = [batchName, modeTag];
    const dateMatch = batchName.match(/^(\d{4})(\d{2})(\d{2})/);
    if (dateMatch) {
      const [, yyyy, mm, dd] = dateMatch;
      parts.push(
        `${yyyy}-${mm}-${dd}`,
        `${yyyy}/${mm}/${dd}`,
        `${yyyy}.${mm}.${dd}`,
        `${mm}-${dd}`,
        `${mm}/${dd}`,
        `${mm}${dd}`
      );
    }
    return parts.join(" ").toLowerCase();
  }

  function _buildSpeakerSearchHaystack(s) {
    const spkLabel = String(s?.speaker_label || "");
    const isMinor = _isMinorSpeakerLabel(spkLabel, s?.kind || "");
    const parts = [spkLabel];
    if (isMinor) {
      parts.push("零散");
      if (spkLabel !== "_minor_speakers") {
        parts.push("_minor_speakers");
      }
    }
    return parts.join(" ").toLowerCase();
  }

  function _parseMergeSearchTokens(rawQuery) {
    const rawParts = String(rawQuery || "")
      .trim()
      .toLowerCase()
      .split(/\s+/)
      .filter(Boolean);
    return rawParts.map((raw) => {
      let alias = "";
      const zhFull = raw.match(/^(\d{4})年(\d{1,2})月(\d{1,2})[日号]?$/);
      if (zhFull) {
        alias = `${zhFull[1]}-${zhFull[2].padStart(2, "0")}-${zhFull[3].padStart(2, "0")}`;
      } else {
        const zhYm = raw.match(/^(\d{4})年(\d{1,2})月$/);
        if (zhYm) {
          alias = `${zhYm[1]}-${zhYm[2].padStart(2, "0")}`;
        } else {
          const zhMd = raw.match(/^(\d{1,2})月(\d{1,2})[日号]?$/);
          if (zhMd) {
            alias = `${zhMd[1].padStart(2, "0")}-${zhMd[2].padStart(2, "0")}`;
          } else {
            const ymd = raw.match(/^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})$/);
            if (ymd) {
              const mo = Number(ymd[2]);
              const d = Number(ymd[3]);
              if (mo >= 1 && mo <= 12 && d >= 1 && d <= 31) {
                const norm = `${ymd[1]}-${ymd[2].padStart(2, "0")}-${ymd[3].padStart(2, "0")}`;
                if (norm !== raw) alias = norm;
              }
            } else {
              const md = raw.match(/^(\d{1,2})[-/.](\d{1,2})$/);
              if (md) {
                const mo = Number(md[1]);
                const d = Number(md[2]);
                if (mo >= 1 && mo <= 12 && d >= 1 && d <= 31) {
                  const norm = `${md[1].padStart(2, "0")}-${md[2].padStart(2, "0")}`;
                  if (norm !== raw) alias = norm;
                }
              }
            }
          }
        }
      }
      return { raw, alias };
    });
  }

  function _mergeTokenMatches(haystack, tok) {
    if (!haystack) return false;
    return haystack.includes(tok.raw) || (tok.alias !== "" && haystack.includes(tok.alias));
  }

  function _getMergeCheckMatchTargets(listEl, tokens, onlySelected) {
    if (!listEl || !tokens.length || onlySelected) {
      return { kind: "", checkboxes: [] };
    }
    const hitSpeakers = [];
    for (const group of listEl.querySelectorAll(".merge-folder-group:not(.is-empty):not(.is-filter-hidden)")) {
      if (!group.classList.contains("is-open")) continue;
      for (const item of group.querySelectorAll(".merge-speaker-item.is-search-hit:not(.is-filter-hidden)")) {
        const chk = item.querySelector('input[type="checkbox"][data-merge-kind="speaker"]');
        if (chk && !chk.disabled && !chk.checked) {
          hitSpeakers.push(chk);
        }
      }
    }
    if (hitSpeakers.length > 0) {
      return { kind: "speaker", checkboxes: hitSpeakers };
    }

    const hitSingles = [];
    for (const item of listEl.querySelectorAll(".merge-batch-item:not(.is-filter-hidden)")) {
      const chk = item.querySelector('input[type="checkbox"][data-merge-kind="batch"]');
      if (chk && !chk.disabled && !chk.checked) {
        hitSingles.push(chk);
      }
    }
    if (hitSingles.length > 0) {
      return { kind: "batch", checkboxes: hitSingles };
    }
    return { kind: "", checkboxes: [] };
  }

  function _renderMergeBatchNode(b) {
    const batchName = String(b.name || "");
    const batchHay = _buildBatchSearchHaystack(b);
    const rawSpeakers = Array.isArray(b.speakers) ? b.speakers.filter((s) => s && s.speaker_label) : [];
    const chevronSvg = `<svg class="merge-folder-chevron" viewBox="0 0 12 12" fill="none" aria-hidden="true"><path d="M4.2 2.4L7.8 6L4.2 9.6" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
    const folderSvg = `<svg class="merge-folder-icon" viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M1.8 4.2C1.8 3.4 2.45 2.75 3.25 2.75H6.1L7.45 4.25H12.75C13.55 4.25 14.2 4.9 14.2 5.7V11.8C14.2 12.6 13.55 13.25 12.75 13.25H3.25C2.45 13.25 1.8 12.6 1.8 11.8V4.2Z" stroke="currentColor" stroke-width="1.3" stroke-linejoin="round"/></svg>`;

    if (b.has_speaker_tree) {
      const modeTag = BATCH_MODE_LABELS[b.mode] || "多角色";
      if (!rawSpeakers.length) {
        return `
          <div class="merge-folder-group is-empty" data-folder-batch="${escapeHtml(batchName)}" data-search-batch="${escapeHtml(batchHay)}">
            <button class="merge-folder-toggle" type="button" aria-expanded="false" disabled>
              <span class="merge-folder-head-main">
                ${chevronSvg}
                ${folderSvg}
                <span class="merge-folder-name mono truncate" title="${escapeHtml(batchName)}">${escapeHtml(batchName)}</span>
                <span class="merge-mode-badge is-folder">${escapeHtml(modeTag)} · 0人</span>
              </span>
              <span class="merge-meta-badge mono is-empty">无可用人物</span>
            </button>
          </div>
        `;
      }

      const isOpen = batchName === state.currentBatch;
      const childrenHtml = rawSpeakers
        .map((s) => {
          const spkLabel = String(s.speaker_label || "");
          const spkHay = _buildSpeakerSearchHaystack(s);
          const meta = _resolveMergeSpeakerMeta(s);
          const isMinor = _isMinorSpeakerLabel(spkLabel, s.kind || "");
          const titleAttr = meta.statusTitle ? ` title="${escapeHtml(meta.statusTitle)}"` : "";
          return `
            <label class="merge-speaker-item check-label ${meta.disabled ? "is-disabled" : ""}" data-search-speaker="${escapeHtml(spkHay)}"${titleAttr}>
              <span class="merge-item-main">
                <input type="checkbox" data-merge-kind="speaker" data-batch="${escapeHtml(batchName)}" data-speaker="${escapeHtml(spkLabel)}" data-batch-mode="${escapeHtml(b.mode || "")}" data-est-count="${meta.estCount}" data-trust-fallback="${meta.trustFallback ? "1" : "0"}" ${meta.disabled ? "disabled" : ""} />
                <span class="merge-speaker-name truncate" title="${escapeHtml(spkLabel)}">${escapeHtml(spkLabel)}</span>
                ${isMinor ? `<span class="merge-minor-tag">零散</span>` : ""}
              </span>
              <span class="merge-meta-badge mono ${meta.statusCls}"${titleAttr}>${escapeHtml(meta.statusText)}</span>
            </label>
          `;
        })
        .join("");

      return `
        <div class="merge-folder-group ${isOpen ? "is-open" : ""}" data-folder-batch="${escapeHtml(batchName)}" data-search-batch="${escapeHtml(batchHay)}" data-user-open="${isOpen ? "1" : "0"}">
          <button class="merge-folder-toggle" type="button" aria-expanded="${isOpen ? "true" : "false"}">
            <span class="merge-folder-head-main">
              ${chevronSvg}
              ${folderSvg}
              <span class="merge-folder-name mono truncate" title="${escapeHtml(batchName)}">${escapeHtml(batchName)}</span>
              <span class="merge-mode-badge is-folder">${escapeHtml(modeTag)} · ${rawSpeakers.length}人</span>
            </span>
            <span class="merge-folder-count" data-folder-count>${isOpen ? "请选择人物" : "点击展开选人物"}</span>
          </button>
          <div class="merge-folder-children" role="group" aria-label="${escapeHtml(batchName)} 说话人列表">
            ${childrenHtml}
          </div>
        </div>
      `;
    }

    const modeTag = BATCH_MODE_LABELS[b.mode] || "单角色";
    const meta = _resolveMergeBatchMeta(b);
    const titleAttr = meta.statusTitle ? ` title="${escapeHtml(meta.statusTitle)}"` : "";
    return `
      <label class="merge-batch-item check-label ${meta.disabled ? "is-disabled" : ""}" data-search-batch="${escapeHtml(batchHay)}"${titleAttr}>
        <span class="merge-item-main">
          <input type="checkbox" data-merge-kind="batch" data-batch="${escapeHtml(batchName)}" data-est-count="${meta.estCount}" data-trust-fallback="${meta.trustFallback ? "1" : "0"}" ${meta.checked ? "checked" : ""} ${meta.disabled ? "disabled" : ""} />
          <span class="mono truncate" title="${escapeHtml(batchName)}">${escapeHtml(batchName)}</span>
          <span class="merge-mode-badge">${escapeHtml(modeTag)}</span>
        </span>
        <span class="merge-meta-badge mono ${meta.statusCls}"${titleAttr}>${escapeHtml(meta.statusText)}</span>
      </label>
    `;
  }

  function _collectMergeSelections(listEl) {
    const entries = [];
    const folderMap = new Map();
    let singleCount = 0;
    let speakerCount = 0;
    let estClips = 0;
    let fallbackCount = 0;
    const speakerModes = new Set();

    if (!listEl) {
      return { entries, singleCount, speakerCount, totalSources: 0, estClips, fallbackCount, speakerModes };
    }

    for (const chk of listEl.querySelectorAll('input[type="checkbox"]:checked')) {
      if (chk.disabled) continue;
      const kind = chk.dataset.mergeKind;
      const batchName = chk.dataset.batch || "";
      if (!batchName) continue;

      if (kind === "batch") {
        entries.push({ batch: batchName });
        singleCount++;
        estClips += Number(chk.dataset.estCount || 0) || 0;
        if (chk.dataset.trustFallback === "1") fallbackCount++;
      } else if (kind === "speaker") {
        const spk = chk.dataset.speaker || "";
        if (!spk) continue;
        let folderEntry = folderMap.get(batchName);
        if (!folderEntry) {
          folderEntry = { batch: batchName, speakers: [] };
          folderMap.set(batchName, folderEntry);
          entries.push(folderEntry);
        }
        folderEntry.speakers.push(spk);
        speakerCount++;
        estClips += Number(chk.dataset.estCount || 0) || 0;
        if (chk.dataset.trustFallback === "1") fallbackCount++;
        if (chk.dataset.batchMode) speakerModes.add(chk.dataset.batchMode);
      }
    }

    return {
      entries,
      singleCount,
      speakerCount,
      totalSources: singleCount + speakerCount,
      estClips,
      fallbackCount,
      speakerModes,
    };
  }

  async function openCorpusMergeModal() {
    if (mergeModalOpening) return;
    mergeModalOpening = true;
    let batches = state.batches;
    try {
      if (!(await flushPendingSave())) {
        toast.error("当前批次标注尚未保存成功，已取消打开合并多批次，请先重试保存", 5200);
        return;
      }
      try {
        batches = await api.get("/api/batches");
        state.batches = batches;
      } catch {
        // use cached
      }
    } finally {
      mergeModalOpening = false;
    }
    if (!batches.length) {
      toast.info("当前没有可合并的批次");
      return;
    }

    let onlySelected = false;
    let currentRawQuery = "";
    let currentTokens = [];
    let mergeSubmitting = false;

    const applyMergeFilter = (body, { preserveManualToggle = false } = {}) => {
      const listEl = body.querySelector("#cm-batch-list");
      const searchInput = body.querySelector("#cm-search-input");
      const clearBtn = body.querySelector("#cm-search-clear");
      const emptyEl = body.querySelector("#cm-search-empty");
      if (!listEl) return;

      currentRawQuery = searchInput ? String(searchInput.value || "") : "";
      currentTokens = _parseMergeSearchTokens(currentRawQuery);
      if (clearBtn) {
        clearBtn.classList.toggle("is-hidden", currentRawQuery.length === 0);
      }

      let visibleBatches = 0;

      for (const item of listEl.querySelectorAll(".merge-batch-item")) {
        const batchHay = item.dataset.searchBatch || "";
        const chk = item.querySelector('input[type="checkbox"][data-merge-kind="batch"]');
        const isChecked = Boolean(chk && chk.checked && !chk.disabled);
        const matchesTokens =
          currentTokens.length === 0 || currentTokens.every((t) => _mergeTokenMatches(batchHay, t));
        const visible = matchesTokens && (!onlySelected || isChecked);
        item.classList.toggle("is-filter-hidden", !visible);
        if (visible) visibleBatches++;
      }

      for (const group of listEl.querySelectorAll(".merge-folder-group")) {
        const batchHay = group.dataset.searchBatch || "";
        const toggleBtn = group.querySelector(".merge-folder-toggle");

        if (group.classList.contains("is-empty")) {
          const matchesTokens =
            currentTokens.length === 0 || currentTokens.every((t) => _mergeTokenMatches(batchHay, t));
          const visible = !onlySelected && matchesTokens;
          group.classList.toggle("is-filter-hidden", !visible);
          if (visible) visibleBatches++;
          continue;
        }

        const speakerItems = Array.from(group.querySelectorAll(".merge-speaker-item"));
        const speakerStates = speakerItems.map((item) => {
          const chk = item.querySelector('input[type="checkbox"][data-merge-kind="speaker"]');
          const isChecked = Boolean(chk && chk.checked && !chk.disabled);
          const spkHay = item.dataset.searchSpeaker || "";
          return { item, isChecked, spkHay };
        });

        if (currentTokens.length === 0) {
          let checkedSpeakers = 0;
          for (const st of speakerStates) {
            st.item.classList.remove("is-search-hit");
            if (st.isChecked) checkedSpeakers++;
            const showSpk = !onlySelected || st.isChecked;
            st.item.classList.toggle("is-filter-hidden", !showSpk);
          }

          if (onlySelected) {
            const visible = checkedSpeakers > 0;
            group.classList.toggle("is-filter-hidden", !visible);
            if (visible) {
              visibleBatches++;
              if (!preserveManualToggle) {
                group.classList.add("is-open");
                toggleBtn?.setAttribute("aria-expanded", "true");
              }
            }
          } else {
            group.classList.remove("is-filter-hidden");
            visibleBatches++;
            if (!preserveManualToggle) {
              const shouldOpen = group.dataset.userOpen === "1" || checkedSpeakers > 0;
              group.classList.toggle("is-open", shouldOpen);
              toggleBtn?.setAttribute("aria-expanded", shouldOpen ? "true" : "false");
            }
          }
          continue;
        }

        const batchMatchesAll = currentTokens.every((t) => _mergeTokenMatches(batchHay, t));
        let directHitCount = 0;
        for (const st of speakerStates) {
          st.matchesCombined = currentTokens.every(
            (t) => _mergeTokenMatches(batchHay, t) || _mergeTokenMatches(st.spkHay, t)
          );
          st.matchedDirectly =
            st.matchesCombined && currentTokens.some((t) => _mergeTokenMatches(st.spkHay, t));
          if (st.matchedDirectly) directHitCount++;
        }

        if (directHitCount > 0) {
          let visibleSpeakers = 0;
          for (const st of speakerStates) {
            const showSpk = st.matchedDirectly && (!onlySelected || st.isChecked);
            st.item.classList.toggle("is-filter-hidden", !showSpk);
            st.item.classList.toggle("is-search-hit", showSpk);
            if (showSpk) visibleSpeakers++;
          }
          const visible = visibleSpeakers > 0;
          group.classList.toggle("is-filter-hidden", !visible);
          if (visible) {
            visibleBatches++;
            if (!preserveManualToggle) {
              group.classList.add("is-open");
              toggleBtn?.setAttribute("aria-expanded", "true");
            }
          }
        } else if (batchMatchesAll) {
          let visibleSpeakers = 0;
          for (const st of speakerStates) {
            st.item.classList.remove("is-search-hit");
            const showSpk = !onlySelected || st.isChecked;
            st.item.classList.toggle("is-filter-hidden", !showSpk);
            if (showSpk) visibleSpeakers++;
          }
          const visible = visibleSpeakers > 0;
          group.classList.toggle("is-filter-hidden", !visible);
          if (visible) {
            visibleBatches++;
            if (!preserveManualToggle) {
              const shouldOpen = onlySelected ? true : group.dataset.userOpen === "1";
              group.classList.toggle("is-open", shouldOpen);
              toggleBtn?.setAttribute("aria-expanded", shouldOpen ? "true" : "false");
            }
          }
        } else {
          group.classList.add("is-filter-hidden");
          for (const st of speakerStates) {
            st.item.classList.remove("is-search-hit");
            st.item.classList.add("is-filter-hidden");
          }
        }
      }

      if (emptyEl) {
        if (visibleBatches === 0) {
          const trimmed = currentRawQuery.trim();
          if (currentTokens.length > 0 && onlySelected) {
            emptyEl.textContent = `已选项目中未找到匹配「${trimmed}」的批次或说话人`;
          } else if (currentTokens.length > 0) {
            emptyEl.textContent = `未找到匹配「${trimmed}」的批次或说话人`;
          } else {
            emptyEl.textContent = "当前尚未勾选任何批次或说话人";
          }
          emptyEl.classList.remove("is-hidden");
        } else {
          emptyEl.classList.add("is-hidden");
          emptyEl.textContent = "";
        }
      }
    };

    const syncSelectionUI = (body) => {
      const listEl = body.querySelector("#cm-batch-list");
      const summaryEl = body.querySelector("#cm-selection-summary");
      const checkMatchesBtn = body.querySelector("#cm-check-matches-btn");
      if (!listEl || !summaryEl) return;

      for (const group of listEl.querySelectorAll(".merge-folder-group")) {
        if (group.classList.contains("is-empty")) continue;
        const checkedSpeakers = group.querySelectorAll(
          'input[type="checkbox"][data-merge-kind="speaker"]:checked:not(:disabled)'
        ).length;
        const selectableSpeakers = group.querySelectorAll(
          'input[type="checkbox"][data-merge-kind="speaker"]:not(:disabled)'
        ).length;
        const hitVisibleSpeakers = group.querySelectorAll(
          ".merge-speaker-item.is-search-hit:not(.is-filter-hidden)"
        ).length;
        const hasSel = checkedSpeakers > 0;
        const isOpen = group.classList.contains("is-open");
        group.classList.toggle("has-selection", hasSel);
        const countEl = group.querySelector("[data-folder-count]");
        if (countEl) {
          countEl.classList.toggle("has-selection", hasSel);
          countEl.classList.toggle("has-search-hit", !hasSel && selectableSpeakers > 0 && hitVisibleSpeakers > 0);
          if (hasSel) {
            countEl.textContent = `已选 ${checkedSpeakers} 人`;
          } else if (selectableSpeakers === 0) {
            countEl.textContent = "无可用片段";
          } else if (hitVisibleSpeakers > 0) {
            countEl.textContent = `命中 ${hitVisibleSpeakers} 人`;
          } else {
            countEl.textContent = isOpen ? "请选择人物" : "点击展开选人物";
          }
        }
      }

      if (checkMatchesBtn) {
        const targets = _getMergeCheckMatchTargets(listEl, currentTokens, onlySelected);
        if (targets.kind === "speaker") {
          checkMatchesBtn.textContent = `勾选匹配说话人 (${targets.checkboxes.length})`;
          checkMatchesBtn.title = "仅勾选当前搜索直接命中的说话人（不影响其他说话人）";
          checkMatchesBtn.classList.remove("is-hidden");
        } else if (targets.kind === "batch") {
          checkMatchesBtn.textContent = `勾选匹配批次 (${targets.checkboxes.length})`;
          checkMatchesBtn.title = "仅勾选当前搜索命中的单角色批次（不触碰多角色文件夹中的说话人）";
          checkMatchesBtn.classList.remove("is-hidden");
        } else {
          checkMatchesBtn.classList.add("is-hidden");
          checkMatchesBtn.textContent = "";
          checkMatchesBtn.title = "";
        }
      }

      const sel = _collectMergeSelections(listEl);
      const isFiltering = currentTokens.length > 0 || onlySelected;
      let filterHintHtml = "";
      if (isFiltering) {
        const allBatchNodes = listEl.querySelectorAll(".merge-batch-item, .merge-folder-group");
        const totalBatches = allBatchNodes.length;
        let visibleBatches = 0;
        for (const node of allBatchNodes) {
          if (!node.classList.contains("is-filter-hidden")) visibleBatches++;
        }
        let hiddenSelectedCount = 0;
        for (const chk of listEl.querySelectorAll('input[type="checkbox"]:checked:not(:disabled)')) {
          const singleItem = chk.closest(".merge-batch-item");
          if (singleItem) {
            if (singleItem.classList.contains("is-filter-hidden")) hiddenSelectedCount++;
            continue;
          }
          const spkItem = chk.closest(".merge-speaker-item");
          const folderGroup = chk.closest(".merge-folder-group");
          if (
            (spkItem && spkItem.classList.contains("is-filter-hidden")) ||
            (folderGroup && folderGroup.classList.contains("is-filter-hidden"))
          ) {
            hiddenSelectedCount++;
          }
        }
        const hintText =
          hiddenSelectedCount > 0
            ? `筛选显示 ${visibleBatches}/${totalBatches} 个批次 · 含 ${hiddenSelectedCount} 项已选在筛选外`
            : `当前筛选显示 ${visibleBatches}/${totalBatches} 个批次`;
        filterHintHtml = `<span class="merge-summary-filter mono">${escapeHtml(hintText)}</span>`;
      }

      summaryEl.classList.toggle("has-selection", sel.totalSources > 0);
      if (sel.totalSources === 0) {
        summaryEl.innerHTML = `<span class="merge-summary-main">请勾选单角色批次，或展开无参考/多角色文件夹选择具体说话人</span>${filterHintHtml}`;
        return;
      }

      const parts = [];
      if (sel.singleCount > 0) {
        parts.push(`${sel.singleCount} 个单角色批次`);
      }
      if (sel.speakerCount > 0) {
        const modes = [...sel.speakerModes];
        const allZeroRef = modes.length > 0 && modes.every((m) => m === "zero_ref" || m === "discover");
        const allMulti =
          modes.length > 0 && modes.every((m) => m === "multi_target" || m === "multi" || m === "target_plus_all");
        const spkUnit = allZeroRef ? "无参考人物" : allMulti ? "多角色人物" : "分角色人物";
        parts.push(`${sel.speakerCount} 个${spkUnit}`);
      }
      const warnHtml =
        sel.fallbackCount > 0
          ? `<span class="merge-summary-warn">· 其中 ${sel.fallbackCount} 项未标注将自动按主输出导出</span>`
          : "";
      summaryEl.innerHTML = `<span class="merge-summary-main">已选 <strong class="mono">${sel.totalSources}</strong> 项来源（${escapeHtml(parts.join(" · "))}），预计约 <strong class="mono">${sel.estClips}</strong> 句</span>${warnHtml}${filterHintHtml}`;
    };

    modal.open({
      title: "合并多批次数据集",
      size: "lg",
      bodyHtml: `
        <div class="merge-picker-block">
          <div class="merge-search-bar">
            <div class="search-box merge-search-box">
              <svg class="search-ico" viewBox="0 0 16 16" fill="none" aria-hidden="true"><circle cx="7" cy="7" r="4.8" stroke="currentColor" stroke-width="1.4"/><path d="M10.8 10.8L14 14" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/></svg>
              <input class="input input-sm merge-search-input" id="cm-search-input" type="search" autocomplete="off" spellcheck="false" placeholder="搜索批次、日期（如 20261216 / 12-16）或说话人名…" />
              <button class="merge-search-clear is-hidden" id="cm-search-clear" type="button" title="清空搜索" aria-label="清空搜索">×</button>
            </div>
            <div class="merge-search-actions">
              <button class="btn btn-xs btn-ghost is-hidden" id="cm-check-matches-btn" type="button"></button>
              <button class="btn btn-xs btn-ghost merge-filter-chip" id="cm-only-selected-btn" type="button" aria-pressed="false" title="仅显示当前已勾选的批次与说话人">仅看已选</button>
            </div>
          </div>
          <div class="merge-batch-list" id="cm-batch-list">
            ${batches.map((b) => _renderMergeBatchNode(b)).join("")}
            <div class="merge-search-empty is-hidden" id="cm-search-empty" role="status" aria-live="polite"></div>
          </div>
          <div class="merge-selection-summary" id="cm-selection-summary"></div>
        </div>
        <div class="param-grid">
          <div class="param-control">
            <div class="param-control-head"><span>说话人名称</span></div>
            <input class="input input-sm" id="cm-speaker" value="${escapeHtml(container.querySelector("#exp-speaker").value || "target")}" />
          </div>
          <div class="param-control">
            <div class="param-control-head"><span>默认语种</span></div>
            <select class="select select-sm mono" id="cm-lang" title="GPT-SoVITS 5 语种或 auto（其他语种请保持 auto 保留原语种）">
              <option value="JA">JA</option>
              <option value="ZH">ZH</option>
              <option value="EN">EN</option>
              <option value="KO">KO</option>
              <option value="YUE">YUE</option>
              <option value="auto">auto</option>
            </select>
          </div>
          <div class="param-control">
            <div class="param-control-head"><span>导出格式</span></div>
            <select class="select select-sm" id="cm-format">
              <option value="standard">标准结构</option>
              <option value="gpt_sovits">GPT-SoVITS</option>
              <option value="cosyvoice2">CosyVoice2</option>
              <option value="fish_speech">Fish-Speech</option>
              <option value="f5_tts">F5-TTS</option>
              <option value="rvc">RVC</option>
              <option value="cleaned_srt">含清洗 SRT</option>
            </select>
          </div>
          <div class="param-control">
            <div class="param-control-head"><span>输出形式</span></div>
            <select class="select select-sm" id="cm-mode">
              <option value="zip">ZIP 压缩包</option>
              <option value="folder">文件夹直出</option>
            </select>
          </div>
          <div class="param-control">
            <div class="param-control-head"><span>目标响度 (LUFS)</span></div>
            <input class="input input-sm mono" id="cm-lufs" type="number" step="0.5" value="-23.0" />
          </div>
          <div class="param-control">
            <div class="param-control-head"><span>最低质量等级</span></div>
            <select class="select select-sm" id="cm-quality">
              <option value="">全部质量</option>
              <option value="Gold">仅 Gold</option>
              <option value="Silver">Silver 及以上</option>
            </select>
          </div>
          <div class="param-control">
            <div class="param-control-head"><span>淡入淡出</span></div>
            <select class="select select-sm mono" id="cm-fade-ms">
              ${_buildMsOptions([0, 30, 50, 80], store.settings.export_fade_ms, 30)}
            </select>
          </div>
          <div class="param-control">
            <div class="param-control-head"><span>首尾留白</span></div>
            <select class="select select-sm mono" id="cm-pad-ms">
              ${_buildMsOptions([0, 50, 100, 150], store.settings.export_pad_ms, 50)}
            </select>
          </div>
        </div>
      `,
      onMount: ({ body }) => {
        const cmLangSel = body.querySelector("#cm-lang");
        const expLangVal = container.querySelector("#exp-lang")?.value;
        if (cmLangSel && expLangVal) {
          cmLangSel.value = expLangVal;
        }
        const listEl = body.querySelector("#cm-batch-list");
        const searchInput = body.querySelector("#cm-search-input");
        const clearBtn = body.querySelector("#cm-search-clear");
        const onlySelectedBtn = body.querySelector("#cm-only-selected-btn");
        const checkMatchesBtn = body.querySelector("#cm-check-matches-btn");

        const applyFilterAndSync = (opts) => {
          applyMergeFilter(body, opts);
          syncSelectionUI(body);
        };

        if (searchInput) {
          searchInput.addEventListener("input", () => applyFilterAndSync());
          searchInput.addEventListener("search", () => applyFilterAndSync());
          searchInput.addEventListener("keydown", (ev) => {
            if (ev.key !== "Escape") return;
            if (ev.isComposing || ev.keyCode === 229) {
              ev.stopPropagation();
              return;
            }
            if (searchInput.value !== "") {
              ev.preventDefault();
              ev.stopPropagation();
              searchInput.value = "";
              applyFilterAndSync();
            }
          });
        }

        if (clearBtn && searchInput) {
          clearBtn.addEventListener("click", () => {
            searchInput.value = "";
            applyFilterAndSync();
            searchInput.focus();
          });
        }

        if (onlySelectedBtn) {
          onlySelectedBtn.addEventListener("click", () => {
            onlySelected = !onlySelected;
            onlySelectedBtn.classList.toggle("is-active", onlySelected);
            onlySelectedBtn.setAttribute("aria-pressed", onlySelected ? "true" : "false");
            applyFilterAndSync();
          });
        }

        if (checkMatchesBtn && listEl) {
          checkMatchesBtn.addEventListener("click", () => {
            const targets = _getMergeCheckMatchTargets(listEl, currentTokens, onlySelected);
            if (!targets.checkboxes.length) return;
            for (const chk of targets.checkboxes) {
              chk.checked = true;
            }
            syncSelectionUI(body);
            if (checkMatchesBtn.classList.contains("is-hidden") && searchInput) {
              searchInput.focus();
            }
          });
        }

        if (listEl) {
          listEl.addEventListener("click", (ev) => {
            const toggleBtn = ev.target.closest(".merge-folder-toggle");
            if (!toggleBtn || toggleBtn.disabled) return;
            const group = toggleBtn.closest(".merge-folder-group");
            if (!group || group.classList.contains("is-empty")) return;
            const nextOpen = !group.classList.contains("is-open");
            group.classList.toggle("is-open", nextOpen);
            group.dataset.userOpen = nextOpen ? "1" : "0";
            toggleBtn.setAttribute("aria-expanded", nextOpen ? "true" : "false");
            syncSelectionUI(body);
          });
          listEl.addEventListener("change", (ev) => {
            if (ev.target && ev.target.matches('input[type="checkbox"]')) {
              if (onlySelected) {
                applyMergeFilter(body, { preserveManualToggle: true });
              }
              syncSelectionUI(body);
            }
          });
        }
        syncSelectionUI(body);
      },
      footerButtons: [
        { label: "取消", className: "btn-ghost" },
        {
          label: "选择导出路径并合并",
          className: "btn-primary",
          onClick: async ({ body, close }) => {
            if (mergeSubmitting || state.exportBusy) {
              toast.warn("当前已有导出或合并任务正在进行中");
              return;
            }
            const listEl = body.querySelector("#cm-batch-list");
            const sel = _collectMergeSelections(listEl);
            if (!sel.entries.length) {
              toast.warn("请至少勾选一个单角色批次，或展开无参考/多角色批次选择具体说话人");
              return;
            }
            const outputMode = body.querySelector("#cm-mode").value;
            const speaker = body.querySelector("#cm-speaker").value.trim() || "target";
            const language = body.querySelector("#cm-lang").value;
            const exportFormat = body.querySelector("#cm-format").value;
            const targetLufs = Number(body.querySelector("#cm-lufs").value || -23.0);
            const minQuality = body.querySelector("#cm-quality").value || null;
            const fadeMs = Number(body.querySelector("#cm-fade-ms").value);
            const padMs = Number(body.querySelector("#cm-pad-ms").value);

            mergeSubmitting = true;
            let dest = null;
            try {
              if (!(await flushPendingSave())) {
                toast.error("当前批次标注尚未保存成功，已取消合并导出，请先重试保存", 5200);
                return;
              }
              try {
                dest =
                  outputMode === "folder"
                    ? await api.post("/api/dialog/pick-folder", { title: "选择合并数据集导出文件夹" })
                    : await api.post("/api/dialog/save-file", {
                        kind: "zip",
                        title: "保存合并数据集 ZIP",
                        default_ext: ".zip",
                        initial_file: `${speaker}_merged_corpus.zip`,
                      });
              } catch (err) {
                toast.error(err.message);
                return;
              }
              if (!dest) return;
              if (!(await flushPendingSave())) {
                toast.error("当前批次标注尚未保存成功，已取消合并导出，请先重试保存", 5200);
                return;
              }
            } finally {
              mergeSubmitting = false;
            }
            close();

            state.exportBusy = true;
            const progressMsg =
              sel.speakerCount === 0
                ? `正在合并 ${sel.singleCount} 个批次…`
                : `正在合并 ${sel.totalSources} 项来源…`;
            _setExportProgress(true, 0.05, progressMsg);
            try {
              await api.post("/api/corpus/merge", {
                batches: sel.entries,
                destination: dest,
                options: {
                  speaker,
                  language,
                  target_lufs: targetLufs,
                  true_peak: -1.0,
                  min_quality_grade: minQuality,
                  export_format: exportFormat,
                  output_mode: outputMode,
                  fade_ms: fadeMs,
                  pad_ms: padMs,
                },
              });
            } catch (err) {
              state.exportBusy = false;
              _setExportProgress(false, 0, "");
              toast.error(`启动合并失败：${err.message}`);
            }
          },
        },
      ],
    });
  }

  async function splitCurrentSegment() {
    const seg = _seg();
    if (!seg || !state.currentBatch || _isInteractionLocked()) return;
    if (!_isBatchStructureEditable()) {
      toast.warn(_structEditLockHint());
      return;
    }

    const coreDur = deck.duration > 0 ? deck.duration : _getSegmentCoreDuration(seg);
    const splitTime = Number(deck.currentTime || 0);
    const effStart = deck.duration > 0 ? deck.effectiveStart() : Number(deck.leftDelta || 0);
    const effEnd = deck.duration > 0 ? deck.effectiveEnd() : coreDur + Number(deck.rightDelta || 0);

    if (!Number.isFinite(splitTime) || splitTime <= effStart + 0.15 || splitTime >= effEnd - 0.15) {
      toast.warn("请先在波形上单击定位切分点（距左右边界至少 0.15 秒）");
      return;
    }

    const opSnap = {
      batchId: state.currentBatch,
      ordinal: seg.ordinal,
      splitTime: Number(splitTime.toFixed(4)),
      startAdjust: Number((deck.leftDelta || 0).toFixed(4)),
      endAdjust: Number((deck.rightDelta || 0).toFixed(4)),
      prevOrd: seg.ordinal,
      prevSpeaker: state.activeSpeaker,
    };

    deck.cancelDrag?.();
    deck.pause();
    state.segmentOpBusy = true;
    _syncSegmentOpButtons();
    try {
      const saved = await flushPendingSave();
      if (!saved) return;
      if (!(await flushSeedSaves())) {
        toast.error("选种状态保存存在失败，已取消切分片段，请确认后重试");
        return;
      }
      const requestSaveSeq = state.reviewSaveSeq;
      const res = await api.post(`/api/batches/${encodeURIComponent(opSnap.batchId)}/segments/split`, {
        ordinal: opSnap.ordinal,
        split_time: opSnap.splitTime,
        start_adjust: opSnap.startAdjust,
        end_adjust: opSnap.endAdjust,
      });
      const created = Array.isArray(res?.created_ordinals) ? res.created_ordinals : [];
      const keepOrd = created.length ? created[0] : opSnap.ordinal;
      if (res?.detail) {
        _applyBatchDetail(res.detail, { keepSpeaker: true, keepOrdinal: keepOrd, preserveUndo: true, requestSaveSeq });
      }
      _pushBatchEditUndo({ label: "切分片段", prevOrdinal: opSnap.prevOrd, prevSpeaker: opSnap.prevSpeaker });
      const sttHint = Number(res?.stt_queued || 0) > 0 ? "，后台正在静默识别台词…" : "";
      if (created.length >= 2) {
        toast.success(`已切分为 #${_padOrd(created[0])} 与 #${_padOrd(created[1])}${sttHint}`, 4200);
      } else {
        toast.success(`片段已切分${sttHint}`, 4000);
      }
    } catch (err) {
      toast.error(`切分片段失败：${err.message}`);
    } finally {
      state.segmentOpBusy = false;
      _syncSegmentOpButtons();
    }
  }

  async function mergeSelectedSegments() {
    if (!state.currentBatch || !state.detail || _isInteractionLocked()) return;
    if (!_isBatchStructureEditable()) {
      toast.warn(_structEditLockHint());
      return;
    }
    const segs = state.detail.segments || [];
    const ordinalSet = new Set();
    for (const idx of state.selectedSegIndices) {
      const s = segs[idx];
      if (s && s.ordinal != null) ordinalSet.add(Number(s.ordinal));
    }
    const ordinals = [...ordinalSet].filter(Number.isFinite).sort((a, b) => a - b);
    if (ordinals.length < 2) return;

    const opSnap = {
      batchId: state.currentBatch,
      ordinals,
      prevOrd: _seg()?.ordinal ?? ordinals[0],
      prevSpeaker: state.activeSpeaker,
    };

    deck.cancelDrag?.();
    deck.pause();
    state.segmentOpBusy = true;
    _syncSegmentOpButtons();
    try {
      const saved = await flushPendingSave();
      if (!saved) return;
      if (!(await flushSeedSaves())) {
        toast.error("选种状态保存存在失败，已取消合并片段，请确认后重试");
        return;
      }
      const requestSaveSeq = state.reviewSaveSeq;
      const res = await api.post(`/api/batches/${encodeURIComponent(opSnap.batchId)}/segments/merge`, {
        ordinals: opSnap.ordinals,
      });
      const mergedOrd = res?.merged_ordinal ?? opSnap.ordinals[0];
      state.selectedSegIndices.clear();
      _renderMultiSelectBar();
      if (res?.detail) {
        _applyBatchDetail(res.detail, { keepSpeaker: true, keepOrdinal: mergedOrd, preserveUndo: true, requestSaveSeq });
      }
      _pushBatchEditUndo({ label: "合并片段", prevOrdinal: opSnap.prevOrd, prevSpeaker: opSnap.prevSpeaker });
      const n = opSnap.ordinals.length;
      const sttHint = Number(res?.stt_queued || 0) > 0 ? "，后台正在静默识别台词…" : "";
      if (res?.fallback_reason) {
        toast.success(`已合并为 #${_padOrd(mergedOrd)}（${res.fallback_reason}）${sttHint}`, 4800);
      } else if (res?.actual_mode === "timeline") {
        toast.success(`已按时间轴合并 ${n} 段为 #${_padOrd(mergedOrd)}${sttHint}`, 4200);
      } else {
        toast.success(`已直接拼接 ${n} 段为 #${_padOrd(mergedOrd)}${sttHint}`, 4200);
      }
    } catch (err) {
      toast.error(`合并片段失败：${err.message}`);
    } finally {
      state.segmentOpBusy = false;
      _syncSegmentOpButtons();
    }
  }

  let _waveCtxMenuEl = null;

  function _ensureWaveCtxMenu() {
    if (_waveCtxMenuEl && document.body.contains(_waveCtxMenuEl)) return _waveCtxMenuEl;
    const el = document.createElement("div");
    el.className = "wave-ctx-menu is-hidden";
    el.id = "wave-ctx-menu";
    el.setAttribute("role", "menu");
    el.addEventListener("contextmenu", (ev) => ev.preventDefault());
    document.body.appendChild(el);
    _waveCtxMenuEl = el;
    return el;
  }

  function _isWaveCtxMenuOpen() {
    return Boolean(_waveCtxMenuEl && !_waveCtxMenuEl.classList.contains("is-hidden"));
  }

  function _closeWaveCtxMenu() {
    if (!_waveCtxMenuEl) return;
    _waveCtxMenuEl.classList.add("is-hidden");
    _waveCtxMenuEl.innerHTML = "";
  }

  function _hasMultiSpeakers() {
    return (state.detail?.speakers || []).filter((s) => s && s.speaker_label).length > 0;
  }

  function _openWaveCtxMenu(nb, pos) {
    if (!nb || !state.detail || _isInteractionLocked()) return;
    const menu = _ensureWaveCtxMenu();
    const hasMultiSpeakers = _hasMultiSpeakers();
    const structEditable = _isBatchStructureEditable();
    const targetRole = _resolveSpanTargetSpeaker(_seg());
    const hasConcreteActiveRole = hasMultiSpeakers && Boolean(targetRole);
    const alreadyInActiveRole = hasConcreteActiveRole && nb.speaker_label === targetRole;
    const canReassign = !_isInteractionLocked() && structEditable && hasConcreteActiveRole && !alreadyInActiveRole;

    const reassignLabel = hasConcreteActiveRole
      ? alreadyInActiveRole
        ? `已在当前角色（${targetRole}）`
        : `归入当前角色（${targetRole}）`
      : "归入当前角色";

    let reassignTitle = "";
    if (!structEditable) {
      reassignTitle = _structEditLockHint();
    } else if (state.segmentOpBusy) {
      reassignTitle = "正在处理其他片段操作，请稍候";
    } else if (!hasMultiSpeakers) {
      reassignTitle = "当前为单角色批次，无需切换归属";
    } else if (!hasConcreteActiveRole) {
      reassignTitle = "请先在上方切换到一个具体角色";
    } else if (alreadyInActiveRole) {
      reassignTitle = "该片段已在当前角色中";
    } else {
      reassignTitle = `将 #${_padOrd(nb.ordinal)} 归入「${targetRole}」`;
    }

    const metaLine = `#${_padOrd(nb.ordinal)} · ${nb.speaker_label || "当前批次"} · ${Number(nb.duration || 0).toFixed(2)}s`;
    const previewText = String(nb.text || "").trim();

    menu.innerHTML = `
      <div class="wave-ctx-header">
        <div class="wave-ctx-meta mono">${escapeHtml(metaLine)}</div>
        ${previewText ? `<div class="wave-ctx-preview" title="${escapeHtml(previewText)}">${escapeHtml(previewText)}</div>` : ""}
      </div>
      <button class="wave-ctx-item is-primary-action ${!canReassign ? "is-disabled" : ""}" type="button" role="menuitem" data-ctx-action="reassign" ${!canReassign ? "disabled" : ""} title="${escapeHtml(reassignTitle)}">${escapeHtml(reassignLabel)}</button>
      <button class="wave-ctx-item" type="button" role="menuitem" data-ctx-action="play">试听此句</button>
      <button class="wave-ctx-item" type="button" role="menuitem" data-ctx-action="jump">跳转到此句</button>
    `;

    menu.querySelector('[data-ctx-action="reassign"]')?.addEventListener("click", () => {
      if (!canReassign) return;
      _closeWaveCtxMenu();
      reassignNeighborToActiveSpeaker(nb);
    });
    menu.querySelector('[data-ctx-action="play"]')?.addEventListener("click", () => {
      _closeWaveCtxMenu();
      deck.playRange(nb.start, nb.end);
    });
    menu.querySelector('[data-ctx-action="jump"]')?.addEventListener("click", () => {
      _closeWaveCtxMenu();
      _jumpToNeighbor(nb);
    });

    menu.style.visibility = "hidden";
    menu.style.left = "0px";
    menu.style.top = "0px";
    menu.classList.remove("is-hidden");

    const rect = menu.getBoundingClientRect();
    const margin = 8;
    let left = Number(pos?.clientX) || 0;
    let top = Number(pos?.clientY) || 0;
    if (left + rect.width > window.innerWidth - margin) {
      left = Math.max(margin, window.innerWidth - rect.width - margin);
    }
    if (top + rect.height > window.innerHeight - margin) {
      top = Math.max(margin, window.innerHeight - rect.height - margin);
    }
    menu.style.left = `${Math.round(left)}px`;
    menu.style.top = `${Math.round(top)}px`;
    menu.style.visibility = "";
  }

  function _jumpToNeighbor(nb) {
    if (!nb || !state.detail) return;
    const segs = state.detail.segments || [];
    let targetIdx = Number.isInteger(nb.segIdx) ? nb.segIdx : -1;
    if (targetIdx < 0 || !segs[targetIdx] || Number(segs[targetIdx].ordinal) !== Number(nb.ordinal)) {
      targetIdx = segs.findIndex((s) => Number(s.ordinal) === Number(nb.ordinal));
    }
    const targetSeg = targetIdx >= 0 ? segs[targetIdx] : null;
    if (
      state.activeSpeaker &&
      (targetSeg ? !_segMatchesActiveSpeaker(targetSeg) : nb.speaker_label !== state.activeSpeaker)
    ) {
      const nextSpk =
        String(targetSeg?.speaker_label || nb.speaker_label || "").trim() ||
        (_hasMultiSpeakers() && targetSeg && _isRemainingSegment(targetSeg) ? REMAINING_SPEAKER_KEY : "");
      state.activeSpeaker = nextSpk;
      if (state.seedMode && _isNonSeedableSpeaker(state.activeSpeaker)) {
        state.seedMode = false;
        if (state.filter === "seeds") state.filter = "all";
      }
      _clearMultiSelection({ render: false });
      _syncExportSpeakerState();
      if (state.seedMode) _syncSeedExportName();
      _renderSpeakerStrip();
      _renderFilterChips();
      _renderDecisionGrid();
      _renderExportFooter();
      _rebuildFiltered(false);
    }
    if (targetIdx >= 0) {
      _clearMultiSelection({ render: false });
      state.lastAnchorSegIdx = targetIdx;
      selectSegment(targetIdx, true);
    }
  }

  async function reassignNeighborToActiveSpeaker(nb) {
    if (!nb || !state.currentBatch || _isInteractionLocked()) return;
    if (!_isBatchStructureEditable()) {
      toast.warn(_structEditLockHint());
      return;
    }
    const targetRole = _resolveSpanTargetSpeaker(_seg());
    if (!_hasMultiSpeakers() || !targetRole) return;
    if (nb.speaker_label === targetRole) return;

    const curOrd = _seg()?.ordinal ?? null;
    const opSnap = {
      batchId: state.currentBatch,
      ordinal: nb.ordinal,
      targetRole,
      curOrd,
      prevOrd: curOrd,
      prevSpeaker: state.activeSpeaker,
      savedPad: state.activeContextPad,
      savedCust: state.contextPadCustomized,
    };

    deck.cancelDrag?.();
    state.segmentOpBusy = true;
    _syncSegmentOpButtons();
    try {
      const saved = await flushPendingSave();
      if (!saved) return;
      if (!(await flushSeedSaves())) {
        toast.error("选种状态保存存在失败，已取消归入角色，请确认后重试");
        return;
      }
      const requestSaveSeq = state.reviewSaveSeq;
      const res = await api.post(`/api/batches/${encodeURIComponent(opSnap.batchId)}/segments/reassign`, {
        ordinals: [opSnap.ordinal],
        target_speaker: opSnap.targetRole,
      });
      if (res?.detail) {
        _applyBatchDetail(res.detail, {
          keepSpeaker: true,
          keepOrdinal: opSnap.curOrd,
          preserveContextPad: opSnap.savedPad,
          autoPlay: false,
          preserveUndo: true,
          requestSaveSeq,
        });
        state.contextPadCustomized = opSnap.savedCust;
      }
      _pushBatchEditUndo({ label: "归入角色", prevOrdinal: opSnap.prevOrd, prevSpeaker: opSnap.prevSpeaker });
      toast.success(`已将 #${_padOrd(opSnap.ordinal)} 归入「${opSnap.targetRole}」`);
    } catch (err) {
      toast.error(`归入角色失败：${err.message}`);
    } finally {
      state.segmentOpBusy = false;
      _syncSegmentOpButtons();
    }
  }

  function _syncToolModeButtons() {
    const markBtn = container.querySelector("#tp-mark-mode");
    const spanBtn = container.querySelector("#tp-span-mode");
    if (markBtn) {
      markBtn.classList.toggle("is-active", state.markMode);
      markBtn.classList.toggle("btn-accent-soft", state.markMode);
      markBtn.classList.toggle("btn-ghost", !state.markMode);
    }
    if (spanBtn) {
      spanBtn.classList.toggle("is-active", state.spanMode);
      spanBtn.classList.toggle("btn-accent-soft", state.spanMode);
      spanBtn.classList.toggle("btn-ghost", !state.spanMode);
    }
  }

  function _setToolMode(mode) {
    state.markMode = mode === "mark";
    state.spanMode = mode === "span";
    if (state.markMode) {
      deck.setMarkMode(true);
    } else if (state.spanMode) {
      deck.setSpanMode(true);
    } else {
      deck.setMarkMode(false);
      deck.setSpanMode(false);
    }
    _syncToolModeButtons();
  }

  function _resolveSpanTargetSpeaker(seg) {
    if (!_hasMultiSpeakers()) return "";
    if (!_isNonSeedableSpeaker(state.activeSpeaker)) {
      return state.activeSpeaker;
    }
    const segSpk = String(seg?.speaker_label || "").trim();
    if (segSpk && segSpk !== "_minor_speakers") {
      return segSpk;
    }
    return "";
  }

  function _renderSpanBar() {
    const bar = container.querySelector("#wave-span-bar");
    if (!bar) return;
    const span = Array.isArray(deck.spanSelect) && deck.spanSelect.length >= 2 ? deck.spanSelect : null;
    const seg = _seg();
    if (!span || !seg) {
      bar.classList.add("is-hidden");
      return;
    }

    const sA = Number(span[0]);
    const sB = Number(span[1]);
    const spanDur = Math.max(0, sB - sA);
    bar.classList.remove("is-hidden");

    const infoEl = container.querySelector("#wave-span-info");
    if (infoEl) {
      infoEl.textContent = `选区 ${sA >= 0 ? "+" : ""}${sA.toFixed(2)}s ~ ${sB >= 0 ? "+" : ""}${sB.toFixed(2)}s（${spanDur.toFixed(2)}s）`;
    }

    const locked = _isInteractionLocked();
    const structEditable = _isBatchStructureEditable();
    const structHint = _structEditLockHint();
    const playBtn = container.querySelector("#btn-span-play");
    if (playBtn) playBtn.disabled = locked;

    const createBtn = container.querySelector("#btn-span-create");
    if (createBtn) {
      const hasMultiSpeakers = _hasMultiSpeakers();
      const targetSpeaker = _resolveSpanTargetSpeaker(seg);
      const hasCtx = Boolean(seg?.context?.available);
      const clipDur = deck.duration > 0 ? deck.duration : Number(seg?.duration || 0);
      const effSpanDur = hasCtx ? spanDur : Math.max(0, Math.min(sB, clipDur) - Math.max(sA, 0));
      const hasAudioSource = Boolean(hasCtx || (seg && (seg.path || seg.file || seg.audio_file) && clipDur > 0));
      const longEnough = effSpanDur >= 0.20 - 1e-6;
      const autoJumpOnCreate = Boolean(store.settings.auto_jump_on_create ?? true);

      if (hasMultiSpeakers) {
        if (targetSpeaker) {
          createBtn.textContent = `+ 收录到 ${targetSpeaker}`;
          const enabled = !locked && structEditable && hasAudioSource && longEnough;
          createBtn.disabled = !enabled;
          if (!structEditable) {
            createBtn.title = structHint;
          } else if (locked) {
            createBtn.title = "正在处理片段操作，请稍候";
          } else if (!hasAudioSource) {
            createBtn.title = "当前片段无可用音频源，无法收录为新句";
          } else if (!longEnough) {
            createBtn.title = "选区时长需至少 0.20 秒才能收录为新句";
          } else {
            createBtn.title = autoJumpOnCreate
              ? `将圈选区间收录到「${targetSpeaker}」、自动跳至新句并后台识别台词`
              : `将圈选区间收录到「${targetSpeaker}」并后台识别台词`;
          }
        } else {
          createBtn.textContent = "+ 收录到当前角色";
          createBtn.disabled = true;
          createBtn.title = !structEditable ? structHint : "请先在上方切换到一个具体角色";
        }
      } else {
        createBtn.textContent = "+ 收录为新句";
        const enabled = !locked && structEditable && hasAudioSource && longEnough;
        createBtn.disabled = !enabled;
        if (!structEditable) {
          createBtn.title = structHint;
        } else if (locked) {
          createBtn.title = "正在处理片段操作，请稍候";
        } else if (!hasAudioSource) {
          createBtn.title = "当前片段无可用音频源，无法收录为新句";
        } else if (!longEnough) {
          createBtn.title = "选区时长需至少 0.20 秒才能收录为新句";
        } else {
          createBtn.title = autoJumpOnCreate
            ? "将圈选区间收录为新句、自动跳至新句并后台识别台词"
            : "将圈选区间收录为新句并后台识别台词";
        }
      }
    }

    const exciseBtn = container.querySelector("#btn-span-excise");
    if (exciseBtn) {
      const effStart = deck.effectiveStart();
      const effEnd = deck.effectiveEnd();
      const ov = Math.max(0, Math.min(sB, effEnd) - Math.max(sA, effStart));
      const rem = deck.activeDuration() - ov;
      const canExcise = !locked && structEditable && ov >= 0.03 - 1e-6 && rem >= 0.20 - 1e-6;
      exciseBtn.disabled = !canExcise;
      if (!structEditable) {
        exciseBtn.title = structHint;
      } else if (locked) {
        exciseBtn.title = "正在处理片段操作，请稍候";
      } else if (ov < 0.03 - 1e-6) {
        exciseBtn.title = "选区未覆盖当前片段有效区间（至少需重叠 0.03 秒）";
      } else if (rem < 0.20 - 1e-6) {
        exciseBtn.title = "剪除后剩余音频不足 0.20 秒，无法剪除";
      } else {
        exciseBtn.title = "直接从当前片段中剪除该选区并无缝拼接为单句";
      }
    }
  }

  async function createSegmentFromSpan() {
    const seg = _seg();
    const span = Array.isArray(deck.spanSelect) && deck.spanSelect.length >= 2 ? deck.spanSelect : null;
    if (!seg || !span || !state.currentBatch || _isInteractionLocked()) return;
    if (!_isBatchStructureEditable()) {
      toast.warn(_structEditLockHint());
      return;
    }

    const sA = Number(span[0]);
    const sB = Number(span[1]);
    if (!Number.isFinite(sA) || !Number.isFinite(sB)) return;

    const hasCtx = Boolean(seg?.context?.available);
    const clipDur = deck.duration > 0 ? deck.duration : Number(seg?.duration || 0);
    const hasAudioSource = Boolean(hasCtx || (seg && (seg.path || seg.file || seg.audio_file) && clipDur > 0));
    if (!hasAudioSource) return;

    const relStart = hasCtx ? sA : Math.max(0, Math.min(clipDur, sA));
    const relEnd = hasCtx ? sB : Math.max(0, Math.min(clipDur, sB));
    const effSpanDur = Math.max(0, relEnd - relStart);
    if (effSpanDur < 0.20 - 1e-6) return;

    const hasMultiSpeakers = _hasMultiSpeakers();
    const targetSpeaker = _resolveSpanTargetSpeaker(seg);
    if (hasMultiSpeakers && !targetSpeaker) return;

    const opSnap = {
      batchId: state.currentBatch,
      anchorOrdinal: seg.ordinal,
      relStart: Number(relStart.toFixed(4)),
      relEnd: Number(relEnd.toFixed(4)),
      targetSpeaker,
      hasMultiSpeakers,
      prevOrd: seg.ordinal,
      prevSpeaker: state.activeSpeaker,
      prevFilter: state.filter,
      prevSearch: state.search,
      prevSeedMode: state.seedMode,
      savedPad: state.activeContextPad,
      savedCust: state.contextPadCustomized,
    };

    deck.cancelDrag?.();
    deck.pause();
    state.segmentOpBusy = true;
    _syncSegmentOpButtons();
    try {
      const saved = await flushPendingSave();
      if (!saved) return;
      if (!(await flushSeedSaves())) {
        toast.error("选种状态保存存在失败，已取消收录新句，请确认后重试");
        return;
      }
      const requestSaveSeq = state.reviewSaveSeq;
      const res = await api.post(`/api/batches/${encodeURIComponent(opSnap.batchId)}/segments/create`, {
        anchor_ordinal: opSnap.anchorOrdinal,
        rel_start: opSnap.relStart,
        rel_end: opSnap.relEnd,
        target_speaker: opSnap.targetSpeaker,
      });
      deck.clearSpanSelect(false);
      _renderSpanBar();
      const autoJump = Boolean(store.settings.auto_jump_on_create ?? true);
      const shouldJump = autoJump && res?.created_ordinal != null;
      const keepOrd = shouldJump
        ? res.created_ordinal
        : res?.anchor_ordinal != null
        ? res.anchor_ordinal
        : opSnap.anchorOrdinal;
      const createdSeg =
        res?.created_ordinal != null
          ? (res?.detail?.segments || []).find((s) => Number(s.ordinal) === Number(res.created_ordinal))
          : null;
      const createdPath = createdSeg ? createdSeg.path || createdSeg.file || createdSeg.audio_file || "" : "";
      if (res?.detail) {
        state.contextPadCustomized = opSnap.savedCust;
        _applyBatchDetail(res.detail, {
          keepSpeaker: true,
          keepOrdinal: keepOrd,
          preserveContextPad: shouldJump ? null : opSnap.savedPad,
          autoPlay: shouldJump,
          preserveUndo: true,
          ensureVisible: shouldJump,
          requestSaveSeq,
        });
        state.contextPadCustomized = opSnap.savedCust;
      }
      _pushBatchEditUndo({
        label: "收录新句",
        prevOrdinal: opSnap.prevOrd,
        prevSpeaker: opSnap.prevSpeaker,
        prevFilter: opSnap.prevFilter,
        prevSearch: opSnap.prevSearch,
        prevSeedMode: opSnap.prevSeedMode,
        prevContextPad: opSnap.savedPad,
        prevContextPadCustomized: opSnap.savedCust,
        affectedPaths: createdPath ? [createdPath] : [],
      });
      if (shouldJump && res?.detail) {
        _pushJumpBackUndo({
          targetOrdinal: res?.anchor_ordinal != null ? res.anchor_ordinal : opSnap.prevOrd,
          prevSpeaker: opSnap.prevSpeaker,
          prevFilter: opSnap.prevFilter,
          prevSearch: opSnap.prevSearch,
          prevSeedMode: opSnap.prevSeedMode,
          prevContextPad: opSnap.savedPad,
          prevContextPadCustomized: opSnap.savedCust,
        });
      }
      if (res?.created_ordinal != null) {
        const roleHint = opSnap.hasMultiSpeakers && opSnap.targetSpeaker ? `到「${opSnap.targetSpeaker}」` : "";
        const sttHint = Number(res?.stt_queued || 0) > 0 ? "，后台正在静默识别台词…" : "";
        toast.success(`已收录新句 #${_padOrd(res.created_ordinal)}${roleHint}${sttHint}`, 4200);
      } else {
        toast.success("已收录为新句", 3600);
      }
    } catch (err) {
      toast.error(`收录新句失败：${err.message}`);
    } finally {
      state.segmentOpBusy = false;
      _syncSegmentOpButtons();
    }
  }

  async function exciseIntervals(intervals) {
    const seg = _seg();
    if (!seg || !state.currentBatch || _isInteractionLocked()) return;
    if (!_isBatchStructureEditable()) {
      toast.warn(_structEditLockHint());
      return;
    }
    const clean = (Array.isArray(intervals) ? intervals : [])
      .filter((pair) => Array.isArray(pair) && pair.length >= 2)
      .map(([a, b]) => [Number(a), Number(b)])
      .filter(([a, b]) => Number.isFinite(a) && Number.isFinite(b) && Math.abs(b - a) >= 0.03 - 1e-6)
      .map(([a, b]) => (a <= b ? [Number(a.toFixed(4)), Number(b.toFixed(4))] : [Number(b.toFixed(4)), Number(a.toFixed(4))]));
    if (!clean.length) return;

    const opSnap = {
      batchId: state.currentBatch,
      ordinal: seg.ordinal,
      intervals: clean,
      startAdjust: Number((deck.leftDelta || 0).toFixed(4)),
      endAdjust: Number((deck.rightDelta || 0).toFixed(4)),
      oldPath: seg.path || seg.file || seg.audio_file || "",
      segKey: _segSttKey(seg),
      prevOrd: seg.ordinal,
      prevSpeaker: state.activeSpeaker,
    };

    deck.cancelDrag?.();
    deck.pause();
    state.segmentOpBusy = true;
    _syncSegmentOpButtons();
    try {
      _cancelAutoEditStt(seg);
      _clearPendingEditSttState(seg);
      if (opSnap.segKey) state.recentSttByFile.delete(opSnap.segKey);
      state.recentSttByFile.delete(`ord:${opSnap.ordinal}`);
      const saved = await flushPendingSave();
      if (!saved) return;
      if (!(await flushSeedSaves())) {
        toast.error("选种状态保存存在失败，已取消剪除区间，请确认后重试");
        return;
      }
      const requestSaveSeq = state.reviewSaveSeq;
      const res = await api.post(`/api/batches/${encodeURIComponent(opSnap.batchId)}/segments/excise`, {
        ordinal: opSnap.ordinal,
        intervals: opSnap.intervals,
        start_adjust: opSnap.startAdjust,
        end_adjust: opSnap.endAdjust,
      });
      deck.clearSpanSelect(false);
      _renderSpanBar();
      const ver = Date.now();
      if (opSnap.oldPath) {
        state.mediaVersions.set(opSnap.oldPath, ver);
        deck.invalidateCache(opSnap.oldPath);
      }
      const keepOrd = res?.ordinal != null ? res.ordinal : opSnap.ordinal;
      let nextPath = "";
      if (res?.detail) {
        const nextSeg = (res.detail.segments || []).find((s) => Number(s.ordinal) === Number(keepOrd));
        nextPath = nextSeg ? nextSeg.path || nextSeg.file || nextSeg.audio_file || "" : "";
        if (nextPath && nextPath !== opSnap.oldPath) {
          state.mediaVersions.set(nextPath, ver);
          deck.invalidateCache(nextPath);
        }
        // Trust server-projected label & partial_intervals in res.detail verbatim
        _applyBatchDetail(res.detail, {
          keepSpeaker: true,
          keepOrdinal: keepOrd,
          autoPlay: true,
          preserveUndo: true,
          discardLocalDraft: true,
          requestSaveSeq,
        });
      }
      _pushBatchEditUndo({
        label: "剪除选区",
        prevOrdinal: opSnap.prevOrd,
        prevSpeaker: opSnap.prevSpeaker,
        affectedPaths: [opSnap.oldPath, nextPath].filter(Boolean),
      });
      const newDur = Number(res?.duration ?? _seg()?.duration ?? 0);
      const sttHint = Number(res?.stt_queued || 0) > 0 ? "，正在后台重新识别台词…" : "";
      toast.success(`已剪除所选区间并拼接（现长 ${newDur.toFixed(2)}s）${sttHint}`);
    } catch (err) {
      toast.error(`剪除区间失败：${err.message}`);
    } finally {
      state.segmentOpBusy = false;
      _syncSegmentOpButtons();
    }
  }

  function _findSegmentIndexForSttEvent(ev) {
    const segs = state.detail?.segments;
    if (!Array.isArray(segs) || !ev) return -1;
    const norm = (v) => String(v || "").replace(/\\/g, "/");
    const evFile = norm(ev.audio_file);
    const evOrd = ev.ordinal != null && String(ev.ordinal).trim() !== "" ? Number(ev.ordinal) : NaN;
    const matchOrd = (s) => s?.ordinal != null && String(s.ordinal).trim() !== "" && Number(s.ordinal) === evOrd;
    const pick = (indices) => {
      if (indices.length === 1) return indices[0];
      if (indices.length > 1 && Number.isFinite(evOrd)) {
        const hit = indices.find((i) => matchOrd(segs[i]));
        if (hit !== undefined) return hit;
      }
      return -1;
    };
    if (evFile) {
      const matchAll = (pred) => {
        const indices = [];
        for (let i = 0; i < segs.length; i += 1) {
          if (segs[i] && pred(segs[i])) indices.push(i);
        }
        return indices;
      };
      const byExact = matchAll(
        (s) => norm(s.relative) === evFile || norm(s.audio_file) === evFile || norm(s.file) === evFile || norm(s.path) === evFile
      );
      if (byExact.length) return pick(byExact);

      const suffix = evFile.startsWith("/") ? evFile : `/${evFile}`;
      const bySuffix = matchAll((s) => norm(s.path).endsWith(suffix));
      if (bySuffix.length) return pick(bySuffix);

      const evBase = basename(evFile);
      return evBase
        ? pick(matchAll((s) => (s.filename || basename(s.relative || s.path || s.audio_file || "")) === evBase))
        : -1;
    }
    return Number.isFinite(evOrd) ? segs.findIndex(matchOrd) : -1;
  }

  function _handleSegmentSttEvent(ev) {
    if (!ev || ev.batch !== state.currentBatch || !state.detail) return;
    const eventKey = _eventSttKey(ev);
    const segIdx = _findSegmentIndexForSttEvent(ev);
    if (segIdx < 0) {
      _cacheRecentSttEvent(ev);
      return;
    }

    const seg = state.detail.segments[segIdx];
    const segKey = _segSttKey(seg);
    const isCurrent = segIdx === state.currentSegIndex;
    const targetField = ev.target_field || "text";
    const isEditField = targetField === "revised_text" || targetField === "partial_text";

    if (isEditField) {
      const segOrd = Number(seg.ordinal);
      const ordStr = String(seg.ordinal);
      const curRev = state.reviews[ordStr];
      const localSig = _sttEditSignature(curRev);
      const sigMatches = _sttEditSigMatches(localSig, ev.edit_sig);
      const pendingInfo = segKey ? state.autoSttPending.get(segKey) : undefined;
      const hasNewerPending = Boolean(
        pendingInfo &&
          pendingInfo.sig &&
          ev.edit_sig != null &&
          ev.edit_sig !== "" &&
          !_sttEditSigMatches(pendingInfo.sig, ev.edit_sig)
      );

      if (ev.status === "running") {
        if (!sigMatches) return;
        if (eventKey) state.recentSttByFile.delete(eventKey);
        seg.stt_pending = true;
        if (segKey && (!pendingInfo || !_sttEditSigMatches(pendingInfo.sig, ev.edit_sig))) {
          state.autoSttPending.set(segKey, { sig: localSig, token: pendingInfo?.token ?? 0 });
        }
        _renderVirtualRows();
        if (isCurrent) {
          _setSaveIndicator("stt", "STT 识别中…");
        }
        _syncSttButton();
        return;
      }

      if (ev.status === "cancelled") {
        if (hasNewerPending) return;
        if (eventKey) state.recentSttByFile.delete(eventKey);
        seg.stt_pending = false;
        if (segKey && pendingInfo && (!ev.edit_sig || _sttEditSigMatches(pendingInfo.sig, ev.edit_sig))) {
          state.autoSttPending.delete(segKey);
        }
        if (segKey && (sigMatches || !localSig)) {
          state.autoSttRequestDraftSeq.delete(segKey);
        }
        _renderVirtualRows();
        if (isCurrent && !state.saveTimer) {
          _setSaveIndicator("", "就绪");
        }
        _syncSttButton();
        return;
      }

      if (ev.status === "done") {
        if (hasNewerPending) return;
        seg.stt_pending = false;
        if (segKey && pendingInfo && (!ev.edit_sig || _sttEditSigMatches(pendingInfo.sig, ev.edit_sig))) {
          state.autoSttPending.delete(segKey);
        }
        if (!sigMatches) {
          _renderVirtualRows();
          if (isCurrent && !state.saveTimer) {
            _setSaveIndicator("", "就绪");
          }
          _syncSttButton();
          return;
        }

        const reqDraftSeq = segKey ? state.autoSttRequestDraftSeq.get(segKey) : undefined;
        if (segKey) state.autoSttRequestDraftSeq.delete(segKey);
        const segManualSeq = (segKey && state.manualEditSeqBySeg.get(segKey)) || 0;
        const hasPendingManualText = Number.isFinite(segOrd) && state.manualTextVersions.has(segOrd);
        const hasUnsavedDraftOnSeg =
          hasPendingManualText ||
          (state.transcriptDirtyOrd != null && Number(state.transcriptDirtyOrd) === segOrd) ||
          (state.transcriptDraftSeq > state.transcriptSavedSeq &&
            state.transcriptDraftOrd != null &&
            Number(state.transcriptDraftOrd) === segOrd);
        const editedByDraftSeq =
          reqDraftSeq !== undefined &&
          ((state.transcriptDraftSeq !== reqDraftSeq &&
            state.transcriptDraftOrd != null &&
            Number(state.transcriptDraftOrd) === segOrd) ||
            segManualSeq > reqDraftSeq);
        const userEditedSinceRequest = hasUnsavedDraftOnSeg || editedByDraftSeq;

        if (userEditedSinceRequest) {
          _cacheRecentSttEvent(ev, { blockedManual: true });
          _renderVirtualRows();
          if (!state.saveTimer) {
            scheduleSaveReviews(150);
          }
          _syncSttButton();
          return;
        }

        _cacheRecentSttEvent(ev);
        const nextText = String(ev.text || "");
        let rev = state.reviews[ordStr];
        if (!rev || typeof rev !== "object") {
          rev = { ordinal: seg.ordinal, filename: seg.filename };
          state.reviews[ordStr] = rev;
        } else if (!rev.filename && seg.filename) {
          rev.filename = seg.filename;
        }
        if (targetField === "revised_text") {
          rev.revised_text = nextText;
          rev.boundary_stt_auto = true;
        } else if (targetField === "partial_text") {
          rev.partial_text = nextText;
          rev.partial_stt_auto = true;
          if (Array.isArray(ev.partial_texts)) {
            rev.partial_texts = ev.partial_texts;
          } else {
            delete rev.partial_texts;
          }
        }
        const recentSttKey = `${segOrd}\0${String(seg.filename || "")}`;
        const existingRecent = state.recentSavedTranscripts.get(recentSttKey);
        if (existingRecent && existingRecent.field === targetField) {
          state.recentSavedTranscripts.delete(recentSttKey);
        }

        _renderVirtualRows();
        const curSeg = _seg();
        if (curSeg && !isCurrent) {
          const curPath = curSeg.path || curSeg.file || curSeg.audio_file || "";
          if (curPath && deck.path === curPath) {
            deck.setNeighbors(_computeDeckNeighbors(curSeg));
          }
        }
        if (isCurrent) {
          const ta = container.querySelector("#rev-transcript");
          const isPartial = rev.label === "partial";
          if (ta && ((targetField === "partial_text" && isPartial) || (targetField === "revised_text" && !isPartial))) {
            ta.value = nextText;
            _autoGrowTextarea(ta);
          }
          _syncPartialFullHint(seg, rev, ta);
          _setSaveIndicator("saved", "后台 STT 已更新");
        }
        _syncSttButton();
        return;
      }

      if (ev.status === "error") {
        if (hasNewerPending) return;
        if (eventKey) state.recentSttByFile.delete(eventKey);
        if (sigMatches) {
          seg.stt_pending = false;
          if (segKey && pendingInfo && (!ev.edit_sig || _sttEditSigMatches(pendingInfo.sig, ev.edit_sig))) {
            state.autoSttPending.delete(segKey);
          }
          if (segKey) state.autoSttRequestDraftSeq.delete(segKey);
          _renderVirtualRows();
          if (isCurrent) {
            _setSaveIndicator("error", "STT 失败");
          }
          _syncSttButton();
        } else if (segKey && pendingInfo && (!ev.edit_sig || _sttEditSigMatches(pendingInfo.sig, ev.edit_sig))) {
          seg.stt_pending = false;
          state.autoSttPending.delete(segKey);
          _renderVirtualRows();
          _syncSttButton();
        }
        return;
      }
      return;
    }

    if (ev.status === "running") {
      if (eventKey) state.recentSttByFile.delete(eventKey);
      seg.stt_pending = true;
      _renderVirtualRows();
      if (isCurrent) {
        _setSaveIndicator("stt", "STT 识别中…");
      }
      _syncSttButton();
      return;
    }

    if (ev.status === "cancelled") {
      if (eventKey) state.recentSttByFile.delete(eventKey);
      seg.stt_pending = false;
      _renderVirtualRows();
      if (isCurrent && !state.saveTimer) {
        _setSaveIndicator("", "就绪");
      }
      _syncSttButton();
      return;
    }

    if (ev.status === "done") {
      const segOrd = Number(seg.ordinal);
      const hasPendingManualText = Number.isFinite(segOrd) && state.manualTextVersions.has(segOrd);
      _cacheRecentSttEvent(ev, { blockedManual: hasPendingManualText });
      seg.stt_pending = false;
      const nextText = String(ev.text || "");
      seg.text = nextText;
      seg.raw_text = nextText;
      if (seg.row && typeof seg.row === "object") {
        seg.row.text = nextText;
      }
      if (ev.language) {
        seg.language = ev.language;
        if (seg.row && typeof seg.row === "object") {
          seg.row.language = ev.language;
        }
      }
      const rev = _rev(seg);
      if (
        !hasPendingManualText &&
        nextText &&
        rev &&
        rev.revised_text !== undefined &&
        rev.revised_text !== null &&
        String(rev.revised_text).trim() === ""
      ) {
        delete rev.revised_text;
      }
      _renderVirtualRows();
      const curSeg = _seg();
      if (curSeg && !isCurrent) {
        const curPath = curSeg.path || curSeg.file || curSeg.audio_file || "";
        if (curPath && deck.path === curPath) {
          deck.setNeighbors(_computeDeckNeighbors(curSeg));
        }
      }

      if (isCurrent) {
        const ta = container.querySelector("#rev-transcript");
        const isPartial = rev?.label === "partial";
        const hasManualRevision = Boolean(
          hasPendingManualText ||
            (rev && (isPartial ? Boolean(rev.partial_text) : Boolean(String(rev.revised_text ?? "").trim())))
        );
        const isDirty =
          hasPendingManualText ||
          ((state.transcriptDirtyOrd === seg.ordinal ||
            (state.transcriptDraftSeq > state.transcriptSavedSeq && state.transcriptDraftOrd === seg.ordinal)) &&
            Boolean(ta && ta.value.trim()));
        if (isPartial) {
          _syncPartialFullHint(seg, rev, ta);
          if (ta && !hasManualRevision && !isDirty) {
            _setSaveIndicator("saved", "后台 STT 已更新");
          }
        } else if (ta && !hasManualRevision && !isDirty) {
          ta.value = nextText;
          _autoGrowTextarea(ta);
          _setSaveIndicator("saved", "后台 STT 已更新");
        }
        const langPill = container.querySelector("#rev-lang-pill");
        if (langPill) {
          const langInfo = _formatLanguageDisplay(seg.language || seg.row?.language || "");
          if (langInfo) {
            langPill.textContent = langInfo.short;
            langPill.title = `识别语种：${langInfo.label}`;
            langPill.classList.remove("is-hidden");
          }
        }
      }
      _syncSttButton();
      return;
    }

    if (ev.status === "error") {
      if (eventKey) state.recentSttByFile.delete(eventKey);
      seg.stt_pending = false;
      _renderVirtualRows();
      if (isCurrent) {
        _setSaveIndicator("error", "STT 失败");
      }
      _syncSttButton();
    }
  }

  // ============================================================================
  // DOM Event Bindings & Keyboard Shortcuts
  // ============================================================================

  container.querySelector("#rev-batch-sel").addEventListener("change", (ev) => {
    const val = ev.target.value;
    if (_isInteractionLocked()) {
      ev.target.value = state.currentBatch || "";
      return;
    }
    if (val === "__import__") {
      ev.target.value = state.currentBatch || "";
      pickAndImportFolder();
      return;
    }
    if (val) loadBatchDetail(val);
  });

  container.querySelector("#rev-empty-import-btn").addEventListener("click", () => pickAndImportFolder());

  container.querySelector("#rev-run-stt-btn").addEventListener("click", (ev) => {
    const { missingCount, curEmpty, curSeg } = _computeSttNeed();
    if (missingCount > 1) {
      if (ev.shiftKey && curSeg) {
        triggerBatchStt("current", curSeg.ordinal);
      } else {
        triggerBatchStt("missing_target");
      }
    } else if (curEmpty && curSeg && (missingCount === 1 || missingCount === 0)) {
      triggerBatchStt("current", curSeg.ordinal);
    } else if (missingCount > 0) {
      triggerBatchStt("missing_target");
    }
  });

  container.querySelector("#rev-refresh-btn").addEventListener("click", () =>
    loadBatches(state.currentBatch, null, { forceReload: true, preserveCurrentState: true })
  );
  container.querySelector("#rev-merge-corpus-btn").addEventListener("click", openCorpusMergeModal);
  container.querySelector("#rev-trust-main-btn").addEventListener("click", trustMainOutput);
  container.querySelector("#rev-llm-correct-btn").addEventListener("click", openLlmCorrectionModal);
  container.querySelector("#rev-undo-btn").addEventListener("click", undoLast);

  container.querySelector("#rev-blind-chk").addEventListener("change", (ev) => {
    updateSettings({ blind_mode: ev.target.checked }, { silent: true }).catch(() => {});
    _renderVirtualRows();
    _renderDeck();
  });

  container.querySelector("#rev-autonext-chk").addEventListener("change", (ev) => {
    updateSettings({ auto_next_on_rate: ev.target.checked }, { silent: true }).catch(() => {});
  });

  // Speaker strip clicks & horizontal mouse-wheel glide
  const spkCapsEl = container.querySelector("#rev-speaker-capsules");
  spkCapsEl.addEventListener("click", (ev) => {
    if (_isInteractionLocked()) return;
    const cap = ev.target.closest("[data-spk]");
    if (!cap) return;
    const nextSpk = cap.dataset.spk || "";
    if (nextSpk === state.activeSpeaker) return;
    state.activeSpeaker = nextSpk;
    if (state.seedMode && _isNonSeedableSpeaker(nextSpk)) {
      state.seedMode = false;
      if (state.filter === "seeds") state.filter = "all";
    }
    _closeWaveCtxMenu();
    _clearMultiSelection({ render: false });
    _syncExportSpeakerState();
    if (state.seedMode) _syncSeedExportName();
    _renderSpeakerStrip();
    _renderFilterChips();
    _renderDecisionGrid();
    _renderExportFooter();
    _rebuildFiltered(false);
    _syncSelectionToFiltered({ autoPlay: false });
  });
  spkCapsEl.addEventListener(
    "wheel",
    (ev) => {
      if (spkCapsEl.scrollWidth <= spkCapsEl.clientWidth) return;
      if (!ev.deltaY || Math.abs(ev.deltaX) > Math.abs(ev.deltaY)) return;
      ev.preventDefault();
      const unit = ev.deltaMode === 1 ? 24 : ev.deltaMode === 2 ? spkCapsEl.clientWidth : 1;
      spkCapsEl.scrollLeft += ev.deltaY * unit;
      _syncSpeakerStripFade();
    },
    { passive: false }
  );
  spkCapsEl.addEventListener("scroll", _syncSpeakerStripFade, { passive: true });
  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(_syncSpeakerStripFade).observe(spkCapsEl);
  }

  container.querySelector("#spk-rename-btn").addEventListener("click", renameActiveSpeaker);
  container.querySelector("#spk-merge-btn").addEventListener("click", mergeActiveSpeaker);
  container.querySelector("#spk-seeds-btn").addEventListener("click", toggleSeedMode);

  // Filter chips
  container.querySelector("#rev-filter-chips").addEventListener("click", (ev) => {
    if (_isInteractionLocked()) return;
    const chip = ev.target.closest("[data-filter]");
    if (!chip) return;
    state.filter = chip.dataset.filter;
    container.querySelectorAll(".filter-chip").forEach((c) => c.classList.toggle("is-active", c === chip));
    _rebuildFiltered(false);
    _syncSelectionToFiltered({ autoPlay: false });
  });

  // Instant search & sort
  container.querySelector("#rev-search-input").addEventListener("input", (ev) => {
    if (_isInteractionLocked()) return;
    state.search = ev.target.value;
    _rebuildFiltered(false);
    _syncSelectionToFiltered({ autoPlay: false });
  });

  container.querySelector("#rev-sort-sel").addEventListener("change", (ev) => {
    if (_isInteractionLocked()) return;
    state.sort = ev.target.value || "ordinal";
    _rebuildFiltered(false);
  });

  // Virtual scroller
  const vViewport = container.querySelector("#rev-vlist-viewport");
  vViewport.addEventListener(
    "scroll",
    () => {
      if (_isWaveCtxMenuOpen()) _closeWaveCtxMenu();
      if (state.vScrollRaf) return;
      state.vScrollRaf = window.requestAnimationFrame(() => {
        state.vScrollRaf = 0;
        _renderVirtualRows();
      });
    },
    { passive: true }
  );

  container.querySelector("#rev-deck-main")?.addEventListener(
    "scroll",
    () => {
      if (_isWaveCtxMenuOpen()) _closeWaveCtxMenu();
    },
    { passive: true }
  );

  document.addEventListener("pointerdown", (ev) => {
    if (!_isWaveCtxMenuOpen()) return;
    if (_waveCtxMenuEl && _waveCtxMenuEl.contains(ev.target)) return;
    _closeWaveCtxMenu();
  });

  window.addEventListener("resize", _closeWaveCtxMenu);
  window.addEventListener("blur", _closeWaveCtxMenu);

  vViewport.addEventListener("click", (ev) => {
    if (_isInteractionLocked()) return;
    const row = ev.target.closest("[data-seg-idx]");
    if (!row) return;
    const segIdx = Number(row.dataset.segIdx);
    if (!Number.isInteger(segIdx) || segIdx < 0) return;

    if (ev.ctrlKey || ev.metaKey) {
      ev.preventDefault();
      if (
        state.selectedSegIndices.size === 0 &&
        state.currentSegIndex >= 0 &&
        state.currentSegIndex !== segIdx
      ) {
        state.selectedSegIndices.add(state.currentSegIndex);
      }
      if (state.selectedSegIndices.has(segIdx)) {
        state.selectedSegIndices.delete(segIdx);
      } else {
        state.selectedSegIndices.add(segIdx);
      }
      state.lastAnchorSegIdx = segIdx;
      _renderMultiSelectBar();
      _renderVirtualRows();
      return;
    }

    if (ev.shiftKey) {
      ev.preventDefault();
      const anchor = state.lastAnchorSegIdx >= 0 ? state.lastAnchorSegIdx : state.currentSegIndex;
      const posA = state.filteredIndices.indexOf(anchor);
      const posB = state.filteredIndices.indexOf(segIdx);
      if (posA >= 0 && posB >= 0) {
        const lo = Math.min(posA, posB);
        const hi = Math.max(posA, posB);
        for (let p = lo; p <= hi; p++) {
          state.selectedSegIndices.add(state.filteredIndices[p]);
        }
      } else {
        state.selectedSegIndices.add(segIdx);
      }
      if (state.lastAnchorSegIdx < 0) state.lastAnchorSegIdx = anchor >= 0 ? anchor : segIdx;
      _renderMultiSelectBar();
      _renderVirtualRows();
      return;
    }

    _clearMultiSelection({ render: false });
    state.lastAnchorSegIdx = segIdx;
    selectSegment(segIdx, true);
  });

  // Multi-select merge action bar
  container.querySelector("#rev-merge-segs-btn").addEventListener("click", mergeSelectedSegments);
  container.querySelector("#rev-clear-sel-btn").addEventListener("click", () => _clearMultiSelection());

  // Inline video preview toggle & click-to-play/pause
  const videoEl = _getVideoEl();
  if (videoEl) {
    videoEl.muted = true;
    videoEl.addEventListener("loadedmetadata", () => {
      if (!state.loadedVideoSrc || !state.videoPreviewEnabled) return;
      videoEl.muted = true;
      videoEl.playbackRate = state.speed;
      const rawCur = _videoTargetTime(deck.currentTime);
      const hasDur = Number.isFinite(videoEl.duration) && videoEl.duration > 0;
      const clamped = Math.max(0, hasDur ? Math.min(videoEl.duration, rawCur) : rawCur);
      try {
        videoEl.currentTime = clamped;
      } catch {
        // ignore transient seek errors
      }
      if (deck.isPlaying() && state.videoPreviewEnabled && rawCur >= -0.02 && (!hasDur || rawCur <= videoEl.duration + 0.02)) {
        videoEl.play().catch(() => {});
      }
    });
  }

  container.querySelector("#deck-video-toggle").addEventListener("change", (ev) => {
    const seg = _seg();
    if (!seg || seg.has_video_source !== true) {
      ev.target.checked = false;
      return;
    }
    state.videoPreviewEnabled = Boolean(ev.target.checked);
    ev.target.blur();
    _syncVideoSource(seg);
  });

  container.querySelector("#exp-video-clips").addEventListener("change", (ev) => {
    ev.target.blur();
  });

  container.querySelector("#deck-video-stage").addEventListener("click", () => {
    deck.togglePlay();
  });

  // Interval pill delete buttons
  container.querySelector("#wave-interval-tags").addEventListener("click", (ev) => {
    if (_isInteractionLocked()) return;
    if (_isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }
    const btn = ev.target.closest("[data-del-interval]");
    if (!btn) return;
    const idx = Number(btn.dataset.delInterval);
    const seg = _seg();
    if (!seg) return;
    const intervals = _getIntervals(_rev(seg)).filter((_, i) => i !== idx);
    _handleIntervalsChange(intervals);
  });

  // Context window stepper, direct numeric input & quick presets
  container.querySelector("#wave-pad-dec").addEventListener("click", (ev) => {
    const step = ev.shiftKey ? 2.0 : 0.5;
    _setContextPad(Math.max(0, state.activeContextPad - step));
    ev.currentTarget.blur();
  });

  container.querySelector("#wave-pad-inc").addEventListener("click", (ev) => {
    const step = ev.shiftKey ? 2.0 : 0.5;
    _setContextPad(state.activeContextPad + step);
    ev.currentTarget.blur();
  });

  const padInputEl = container.querySelector("#wave-pad-input");
  padInputEl.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      _setContextPad(ev.target.value);
      ev.target.blur();
    } else if (ev.key === "Escape") {
      ev.preventDefault();
      ev.target.value = _formatPadValue(state.activeContextPad);
      ev.target.blur();
    }
  });
  padInputEl.addEventListener("change", (ev) => {
    _setContextPad(ev.target.value);
  });
  padInputEl.addEventListener("blur", (ev) => {
    _setContextPad(ev.target.value);
  });

  container.querySelector("#wave-context-presets").addEventListener("click", (ev) => {
    const pill = ev.target.closest("[data-pad]");
    if (!pill || pill.disabled) return;
    _setContextPad(Number(pill.dataset.pad));
    pill.blur();
  });

  // Span selection bar controls
  container.querySelector("#btn-span-play").addEventListener("click", () => {
    if (Array.isArray(deck.spanSelect) && deck.spanSelect.length >= 2) {
      deck.playRange(deck.spanSelect[0], deck.spanSelect[1]);
    }
  });
  container.querySelector("#btn-span-create").addEventListener("click", createSegmentFromSpan);
  container.querySelector("#btn-span-excise").addEventListener("click", () => {
    if (Array.isArray(deck.spanSelect) && deck.spanSelect.length >= 2) {
      exciseIntervals([[deck.spanSelect[0], deck.spanSelect[1]]]);
    }
  });
  container.querySelector("#btn-span-cancel").addEventListener("click", () => deck.clearSpanSelect(true));

  // Transport controls
  container.querySelector("#tp-prev").addEventListener("click", () => stepSegment(-1));
  container.querySelector("#tp-next").addEventListener("click", () => stepSegment(1));
  container.querySelector("#tp-play").addEventListener("click", () => deck.togglePlay());
  container.querySelector("#tp-replay").addEventListener("click", () => deck.replay());
  container.querySelector("#tp-keep-play").addEventListener("click", () => deck.playKeepOnly());
  container.querySelector("#tp-split-seg").addEventListener("click", splitCurrentSegment);
  container.querySelector("#tp-reset-bounds").addEventListener("click", () => _resetBoundaryAdjust());
  container.querySelector("#tp-clear-partial").addEventListener("click", _clearPartialIntervals);

  container.querySelector("#tp-mark-mode").addEventListener("click", () => {
    if (_isInteractionLocked()) return;
    if (_isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }
    _setToolMode(state.markMode ? null : "mark");
  });

  container.querySelector("#tp-span-mode").addEventListener("click", () => {
    if (_isInteractionLocked()) return;
    _setToolMode(state.spanMode ? null : "span");
  });

  container.querySelector("#tp-speed-pills").addEventListener("click", (ev) => {
    const pill = ev.target.closest("[data-speed]");
    if (!pill) return;
    state.speed = Number(pill.dataset.speed);
    deck.setSpeed(state.speed);
    const v = _getVideoEl();
    if (v) v.playbackRate = state.speed;
    container.querySelectorAll(".speed-pill").forEach((p) => p.classList.toggle("is-active", p === pill));
  });

  // Transcript editor (400ms debounced auto-save to revised_text / partial_text; never auto-assigns label)
  const transcriptEl = container.querySelector("#rev-transcript");
  transcriptEl.addEventListener("input", (ev) => {
    if (_isInteractionLocked() || _isRegroupPending()) return;
    _autoGrowTextarea(ev.target);
    const seg = _seg();
    if (!seg) return;
    const ordStr = String(seg.ordinal);
    if (state.transcriptDirtyOrd !== seg.ordinal) {
      _pushUndo([ordStr]);
      state.transcriptDirtyOrd = seg.ordinal;
    }
    const ordNum = Number(seg.ordinal);
    const segKey = _segSttKey(seg);
    _cancelAutoEditStt(segKey || seg);
    state.transcriptDraftSeq += 1;
    state.transcriptDraftOrd = seg.ordinal;
    if (segKey) state.manualEditSeqBySeg.set(segKey, state.transcriptDraftSeq);
    let rev = state.reviews[ordStr];
    if (!rev) {
      rev = { ordinal: seg.ordinal, filename: seg.filename };
      state.reviews[ordStr] = rev;
    } else if (!rev.filename && seg.filename) {
      rev.filename = seg.filename;
    }
    if (rev.label === "partial") {
      rev.partial_text = ev.target.value;
      delete rev.partial_texts;
      delete rev.partial_stt_auto;
    } else {
      rev.revised_text = ev.target.value;
      delete rev.boundary_stt_auto;
    }
    const textDirtySeq = _markReviewDirty();
    _markManualTextDirty(ordNum, textDirtySeq);
    _renderVirtualRows();
    _syncSttButton();
    if (!state.seedMode) {
      _syncDecisionGridState(seg);
    }
    scheduleSaveReviews(400);
  });
  transcriptEl.addEventListener("blur", () => {
    if (state.transcriptDirtyOrd !== null) {
      state.transcriptDirtyOrd = null;
    }
  });

  // Decision / Seed Hotkey Cards
  const decisionGridEl = container.querySelector("#rev-decision-grid");
  decisionGridEl.addEventListener("click", (ev) => {
    if (_isInteractionLocked()) return;
    if (ev.target.closest("#rev-allspk-select")) {
      ev.stopPropagation();
      return;
    }
    if (state.seedMode) {
      const seedPad = ev.target.closest("[data-seed-action]");
      if (!seedPad) return;
      setCurrentSeed(seedPad.dataset.seedAction === "keep");
      return;
    }
    const pickBtn = ev.target.closest("[data-allspk-pick]");
    if (pickBtn) {
      ev.preventDefault();
      _openAllSpkSelectPicker();
      return;
    }
    const confirmBtn = ev.target.closest("[data-allspk-confirm]");
    if (confirmBtn) {
      if (ev.detail > 0) confirmBtn.blur();
      _handleAllSpkConfirmAction();
      return;
    }
    const pad = ev.target.closest("[data-label]");
    if (!pad) return;
    if (_isSpeakerAttributionView() && pad.dataset.label !== "partial" && _rev(_seg())?.label === pad.dataset.label) {
      clearCurrentDecisionLabel();
      return;
    }
    applyDecision(pad.dataset.label);
  });
  decisionGridEl.addEventListener("change", (ev) => {
    if (_isInteractionLocked()) {
      _syncDecisionGridState();
      return;
    }
    const sel = ev.target.closest("#rev-allspk-select");
    if (!sel) return;
    const targetSpeaker = String(sel.value || "").trim();
    _clearAllSpkSelectBlur();
    sel.blur();
    if (!targetSpeaker) return;
    assignOrConfirmSpeakerInAllView(targetSpeaker);
  });
  decisionGridEl.addEventListener("keydown", (ev) => {
    const sel = ev.target.closest("#rev-allspk-select");
    if (!sel) return;
    if (ev.key === "Escape") {
      ev.preventDefault();
      ev.stopPropagation();
      _releaseAllSpkSelectFocus(sel);
      return;
    }
    if (
      ev.key === "Enter" &&
      !ev.isComposing &&
      !ev.ctrlKey &&
      !ev.metaKey &&
      !ev.altKey &&
      !ev.shiftKey
    ) {
      // Allow native <select> Enter commit/close to finish first so changed selections
      // still emit `change`, then immediately blur if focus remains trapped on unchanged commits.
      _scheduleAllSpkSelectBlur(sel);
    }
  });
  decisionGridEl.addEventListener("keyup", (ev) => {
    const sel = ev.target.closest("#rev-allspk-select");
    if (!sel) return;
    if (
      ev.key === "Escape" ||
      (ev.key === "Enter" && !ev.isComposing && !ev.ctrlKey && !ev.metaKey && !ev.altKey && !ev.shiftKey)
    ) {
      _releaseAllSpkSelectFocus(sel);
    }
  });
  decisionGridEl.addEventListener("focusin", (ev) => {
    if (ev.target.closest("#rev-allspk-select")) {
      _clearAllSpkSelectBlur();
    }
  });
  decisionGridEl.addEventListener("focusout", (ev) => {
    if (ev.target.closest("#rev-allspk-select")) {
      _clearAllSpkSelectBlur();
    }
  });

  // Seed mode footer actions
  container.querySelector("#seed-reset-auto-btn").addEventListener("click", resetScopedSeedsToAuto);
  container.querySelector("#seed-cancel-btn").addEventListener("click", exitSeedMode);
  container.querySelector("#seed-run-export-btn").addEventListener("click", exportSelectedSeeds);

  // Export fade/pad settings sync
  container.querySelector("#exp-fade-ms").addEventListener("change", (ev) => {
    updateSettings({ export_fade_ms: Number(ev.target.value) }).catch(() => {});
  });
  container.querySelector("#exp-pad-ms").addEventListener("change", (ev) => {
    updateSettings({ export_pad_ms: Number(ev.target.value) }).catch(() => {});
  });

  // Export footer actions
  container.querySelector("#exp-save-review-btn").addEventListener("click", () => saveReviewsNow(false));
  container.querySelector("#exp-open-dir-btn").addEventListener("click", async () => {
    const reviewPath = state.detail?.review_path;
    const targetDir = reviewPath ? dirname(reviewPath) : state.detail?.path || store.bootstrap?.directories?.output;
    if (!targetDir) {
      toast.warn("暂无可打开的标注目录");
      return;
    }
    try {
      await api.post("/api/open-path", { path: targetDir });
    } catch (err) {
      toast.error(err.message);
    }
  });
  container.querySelector("#exp-run-btn").addEventListener("click", runExportDataset);

  // Strict Keyboard Workflow Handler
  window.addEventListener("keydown", (ev) => {
    if (store.activeView !== "review" || modal.isOpen()) return;
    if (ev.key === "Escape" && _isWaveCtxMenuOpen()) {
      ev.preventDefault();
      _closeWaveCtxMenu();
      return;
    }
    const activeEl = document.activeElement;
    const tag = activeEl?.tagName;
    const isTextEditing = Boolean(
      tag === "TEXTAREA" ||
        activeEl?.isContentEditable ||
        (tag === "INPUT" &&
          !["checkbox", "radio", "button", "submit", "reset", "range", "file"].includes(
            String(activeEl.type || "").toLowerCase()
          ))
    );

    const key = ev.key.toLowerCase();

    if (_isInteractionLocked()) {
      const isReviewShortcut =
        ((ev.ctrlKey || ev.metaKey) && !ev.altKey && !ev.shiftKey && key === "z") ||
        (!ev.ctrlKey &&
          !ev.metaKey &&
          !ev.altKey &&
          (["1", "2", "3", "4", "5", "6", "0", "w", "s", "r", " ", "arrowup", "arrowdown", "backspace"].includes(
            key
          ) ||
            ev.code === "Space"));
      if (isReviewShortcut && !isTextEditing && tag !== "SELECT") {
        ev.preventDefault();
      }
      return;
    }

    // Ctrl+Z / Cmd+Z Undo
    if ((ev.ctrlKey || ev.metaKey) && !ev.altKey && !ev.shiftKey && key === "z") {
      if (!isTextEditing) {
        ev.preventDefault();
        undoLast();
        return;
      }
      if (
        activeEl?.id === "rev-transcript" &&
        state.transcriptDirtyOrd === null &&
        state.undoStack.length > 0
      ) {
        ev.preventDefault();
        activeEl.blur();
        undoLast();
        return;
      }
      return;
    }

    if (isTextEditing || tag === "SELECT") {
      return;
    }

    if (ev.key === "Escape") {
      if (Array.isArray(deck.spanSelect)) {
        ev.preventDefault();
        deck.clearSpanSelect(true);
        return;
      }
      if (state.spanMode || state.markMode) {
        ev.preventDefault();
        _setToolMode(null);
        return;
      }
      if (state.selectedSegIndices.size > 0) {
        ev.preventDefault();
        _clearMultiSelection();
        return;
      }
    }

    // Ignore other modified combos
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;

    if (ev.key === "Backspace" && !state.seedMode && _isSpeakerAttributionView()) {
      const curLabel = _rev(_seg())?.label || "";
      if (curLabel && curLabel !== "partial") {
        ev.preventDefault();
        clearCurrentDecisionLabel();
      }
      return;
    }

    const numMap = { "1": "correct", "2": "wrong", "3": "partial", "4": "singing", "5": "overlap", "6": "skip" };
    if (numMap[key]) {
      ev.preventDefault();
      if (state.seedMode) {
        if (key === "1") setCurrentSeed(true);
        else if (key === "2") setCurrentSeed(false);
        return;
      }
      if (_isSpeakerAttributionView()) {
        if (key === "1") {
          _handleAllSpkConfirmAction();
          return;
        }
        if (key === "2") {
          _openAllSpkSelectPicker();
          return;
        }
      }
      applyDecision(numMap[key]);
      return;
    }

    if (ev.code === "Space" || key === " ") {
      ev.preventDefault();
      deck.togglePlay();
    } else if (key === "0") {
      ev.preventDefault();
      _resetBoundaryAdjust();
    } else if (key === "w" || ev.key === "ArrowUp") {
      ev.preventDefault();
      stepSegment(-1);
    } else if (key === "s" || ev.key === "ArrowDown") {
      ev.preventDefault();
      stepSegment(1);
    } else if (key === "r") {
      ev.preventDefault();
      deck.replay();
    } else if (key === "b") {
      ev.preventDefault();
      const nextBlind = !store.settings.blind_mode;
      container.querySelector("#rev-blind-chk").checked = nextBlind;
      updateSettings({ blind_mode: nextBlind }, { silent: true }).catch(() => {});
      _renderVirtualRows();
      _renderDeck();
      toast.info(nextBlind ? "已开启盲听模式" : "已关闭盲听模式", 1800);
    }
  });

  // ============================================================================
  // SSE & Theme Subscriptions
  // ============================================================================

  bus.on("theme:change", () => deck.render());

  bus.on("settings:change", (prefs) => {
    container.querySelector("#rev-blind-chk").checked = Boolean(prefs.blind_mode);
    container.querySelector("#rev-autonext-chk").checked = Boolean(prefs.auto_next_on_rate);
    _syncExportEdgeControls();
    _renderMultiSelectBar();
    _renderVirtualRows();
    _renderDeck();
    _renderSpanBar();
  });

  bus.on("sse:open", async (ev) => {
    if (ev?.reconnect !== true) return;
    const hasPendingStt =
      state.autoSttPending.size > 0 || (state.detail?.segments || []).some((s) => s.stt_pending);
    if (!state.exportBusy && !llmCorrectBusy && !hasPendingStt) return;
    const batchAtReconnect = state.currentBatch;
    const prevDetail = state.detail;
    const pendingTokensBefore = new Map(
      [...state.autoSttPending.entries()].map(([k, v]) => [k, v?.token])
    );
    let reloadedDetail = false;
    if (state.exportBusy || llmCorrectBusy) {
      try {
        const data = await api.get("/api/jobs/state");
        const activity = data?.activity ?? null;
        const exportActivity =
          data && Object.prototype.hasOwnProperty.call(data, "export_activity")
            ? data.export_activity ?? null
            : activity;

        if (state.exportBusy && exportActivity !== "export" && exportActivity !== "merge") {
          state.exportBusy = false;
          _setExportProgress(false, 0, "");
          toast.info("连接已恢复，导出/合并任务已结束，请检查导出结果", 5200);
        }

        if (llmCorrectBusy && activity !== "llm_correction") {
          const job = activeLlmCorrectJob;
          const refs = job?.modalRefs && !job.modalRefs.closed ? job.modalRefs : null;
          activeLlmCorrectJob = null;
          llmCorrectBusy = false;
          _syncLlmCorrectButton();
          if (refs) {
            refs.closeModal();
          }
          if (state.currentBatch) {
            await loadBatchDetail(state.currentBatch, {
              keepSpeaker: true,
              keepOrdinal: _seg()?.ordinal ?? null,
              preserveContextPad: state.activeContextPad,
              preserveUndo: true,
              preserveSelection: true,
            });
            reloadedDetail = true;
          }
          toast.info("连接已恢复，LLM 字幕纠偏已结束并已刷新当前批次", 4800);
        }
      } catch {
        // ignore transient reconnect probe error
      }
    }

    if (hasPendingStt && state.currentBatch) {
      const targetBatch = state.currentBatch;
      if (!reloadedDetail) {
        try {
          await loadBatchDetail(targetBatch, {
            keepSpeaker: true,
            keepOrdinal: _seg()?.ordinal ?? null,
            preserveContextPad: state.activeContextPad,
            preserveUndo: true,
            preserveSelection: true,
          });
        } catch {
          // ignore transient reconnect refresh error
        }
      }
      if (state.currentBatch === batchAtReconnect && state.detail && state.detail !== prevDetail) {
        const serverPendingKeys = new Set(
          (state.detail.segments || []).filter((s) => s.stt_pending).map((s) => _segSttKey(s))
        );
        for (const [key, prevToken] of pendingTokensBefore.entries()) {
          if (!serverPendingKeys.has(key) && state.autoSttPending.get(key)?.token === prevToken) {
            state.autoSttPending.delete(key);
            state.autoSttRequestDraftSeq.delete(key);
          }
        }
        _syncSttButton();
      }
    }
  });

  bus.on("segment_stt", _handleSegmentSttEvent);
  bus.on("llm_correction_progress", _handleLlmCorrectionProgress);

  bus.on("export_progress", (ev) => {
    if (ev.status === "running") {
      state.exportBusy = true;
      _setExportProgress(true, ev.progress ?? 0.2, ev.message || "正在导出…");
    } else if (ev.status === "complete") {
      state.exportBusy = false;
      _setExportProgress(false, 1, "");
      const cnt = ev.result?.count ?? ev.result?.total_sentences ?? ev.result?.valid_count;
      const label = ev.operation === "merge" ? "多批次数据集已合并完成" : "复核数据集导出完成";
      toast.success(cnt != null ? `${label}（共 ${cnt} 句）` : label, 5000);
    } else if (ev.status === "error") {
      state.exportBusy = false;
      _setExportProgress(false, 0, "");
      toast.error(`导出失败：${ev.error || ev.message || "未知错误"}`, 6000);
    }
  });

  _syncExportEdgeControls();
  _syncTrustMainButton();
  _syncLlmCorrectButton();

  return {
    saveReview: () => {
      if (_isInteractionLocked()) return;
      if (_isRegroupPending()) {
        toast.warn(REGROUP_PENDING_HINT);
        return;
      }
      saveReviewsNow(false);
    },
    handleNativeDrop,
    onActivate: (options = {}) => {
      loadBatches(options.batchName || "", null, {
        forceReload: Boolean(options.batchName),
        preserveCurrentState: true,
      });
      _clearActivateSync();
      activateSyncRaf = window.requestAnimationFrame(() => {
        activateSyncRaf = 0;
        deck.syncSize({ forceRender: true });
      });
      activateSyncTimer = window.setTimeout(() => {
        activateSyncTimer = null;
        deck.syncSize({ forceRender: true });
      }, 30);
    },
    onDeactivate: () => {
      _clearActivateSync();
      _clearAllSpkSelectBlur();
      _clearAllAutoEditSttTimers({ clearTracking: false });
      _closeWaveCtxMenu();
      deck.cancelDrag?.();
      deck.pause();
      const v = _getVideoEl();
      if (v) v.pause();
      if (state.saveTimer || _isReviewDirty()) saveReviewsNow(true);
    },
  };
}
