/**
 * Voice Extractor Studio — Review & Export Mastering Deck (🎧 试听与导出)
 * - 60fps Virtualized Segment List (handles 3000+ clips smoothly)
 * - Speaker Capsule Bar (rename, merge, export seeds, load as extraction reference)
 * - HiDPI WaveformDeck with click-to-seek, master-stem surrounding context expansion (up to ±30s),
 *   draggable boundary handles, one-click reset (0), partial contamination excision & keep-only preview
 * - Full keyboard workflow (Space, W/S/↑/↓, R, 0, 1-6, B, Ctrl+Z) with strict input focus guard
 * - Single-batch Dataset Export & Multi-Batch Corpus Merge Modal
 */

import { WaveformDeck, hasValidKeepSegment, mergeIntervals } from "./waveform.js";

const ROW_HEIGHT = 56;
const OVERSCAN = 6;
const MAX_UNDO = 60;

const DECISIONS = [
  { key: "1", label: "correct", icon: "✔", text: "目标", short: "✔ 目标" },
  { key: "2", label: "wrong", icon: "✖", text: "非目标", short: "✖ 非目标" },
  { key: "3", label: "partial", icon: "✂", text: "部分混入", short: "✂ 部分" },
  { key: "4", label: "singing", icon: "♫", text: "歌声", short: "♫ 歌声" },
  { key: "5", label: "overlap", icon: "👥", text: "重叠", short: "👥 重叠" },
  { key: "6", label: "skip", icon: "⊘", text: "跳过", short: "⊘ 跳过" },
];

const DECISION_MAP = Object.fromEntries(DECISIONS.map((d) => [d.label, d]));
const REJECT_LABELS = new Set(["wrong", "singing", "overlap", "skip"]);
const BATCH_MODE_LABELS = Object.assign(Object.create(null), {
  zero_ref: "无参考",
  multi_target: "多角色",
  target_plus_all: "目标+全发现",
  single: "单角色",
  multi: "多角色",
  discover: "无参考",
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
    waveformUrl,
    updateSettings,
    loadSeedsIntoExtract,
  } = ctx;

  const state = {
    batches: [],
    currentBatch: "",
    detail: null, // { name, path, manifest, reviews, review_path, segments, speakers, cluster_summary, languages }
    reviews: {}, // map of str(ordinal) -> review entry
    activeSpeaker: "", // "" = all speakers
    filter: "all", // all | unreviewed | correct | rejected | partial | borderline
    search: "",
    filteredIndices: [], // array of indices into detail.segments
    currentSegIndex: -1, // index into detail.segments
    undoStack: [], // [{ snapshot: { [ordStr]: prevEntry|undefined }, segIndex }]
    saving: false,
    saveTimer: null,
    exportBusy: false,
    speed: 1.0,
    markMode: false,
    contextPad: 0.8,
    contextPadCustomized: false,
    activeContextPad: 0.8,
    vScrollRaf: 0,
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
          <button class="btn btn-sm btn-ghost" id="rev-merge-corpus-btn" type="button" title="将多个已复核批次响度母带化并合并导出">合并多批次数据集</button>
        </div>
        <div class="review-toolbar-right">
          <span class="pill mono" id="rev-progress-pill">已复核 0 / 0</span>
          <button class="btn btn-sm btn-ghost" id="rev-trust-main-btn" type="button" title="将未标注的主输出片段一键标为目标">一键信任主输出</button>
          <button class="btn btn-sm btn-ghost" id="rev-undo-btn" type="button" disabled title="撤销上一次标注操作 (Ctrl+Z)">撤销 <span class="kbd">Ctrl+Z</span></button>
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
          <button class="btn btn-xs btn-accent-soft" id="spk-to-extract-btn" type="button">设为提取参考</button>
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
            <div class="search-box">
              <svg class="search-ico" viewBox="0 0 16 16" fill="none" aria-hidden="true"><circle cx="7" cy="7" r="4.8" stroke="currentColor" stroke-width="1.4"/><path d="M10.8 10.8L14 14" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/></svg>
              <input class="input" id="rev-search-input" type="search" placeholder="搜索台词、说话人、文件名或 #序号…" />
            </div>
          </div>
          <div class="vlist-viewport" id="rev-vlist-viewport">
            <div class="vlist-spacer" id="rev-vlist-spacer"></div>
          </div>
        </aside>

        <!-- Right Mastering Waveform Deck -->
        <div class="deck-pane">
          <div class="deck-empty" id="rev-deck-empty">
            <div style="font-size:14px;font-weight:600;color:var(--text-secondary);">暂无可试听片段</div>
            <div style="font-size:12px;">请先在左上角选择已提取的批次，或在「提取工作台」运行提取任务。</div>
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
              <div class="deck-telemetry mono is-hidden" id="deck-telemetry"></div>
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
                  <span class="context-unavail-tag is-hidden" id="wave-context-unavail">仅当前片段（无整集母带）</span>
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
                  <span class="muted" id="wave-usage-hint">单击跳转/试听上下文 · 拖拽标记混入 · 拖琥珀手柄扩缩边界</span>
                  <span class="mono muted" id="wave-sr-info"></span>
                </div>
              </div>
            </div>

            <!-- Precision Transport Controls -->
            <div class="transport-bar">
              <div class="transport-group">
                <button class="btn btn-sm" id="tp-prev" type="button" title="上一句 (W / ↑)">◀ 上一句 <span class="kbd">W</span></button>
                <button class="btn btn-primary" id="tp-play" type="button" title="播放 / 暂停 (Space)">▶ 播放 <span class="kbd" style="color:var(--accent-ink);background:rgba(0,0,0,0.12);border-color:rgba(0,0,0,0.2);">Space</span></button>
                <button class="btn btn-sm" id="tp-replay" type="button" title="重播当前片段或保留段 (R)">↺ 重播 <span class="kbd">R</span></button>
                <button class="btn btn-sm" id="tp-next" type="button" title="下一句 (S / ↓)">下一句 <span class="kbd">S</span> ▶</button>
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
                <button class="btn btn-sm btn-ghost reset-bounds-btn" id="tp-reset-bounds" type="button" disabled title="一键重置左右边界回到原始切割位置 (快捷键 0)">↺ 重置边界 <span class="kbd">0</span></button>
                <button class="btn btn-sm btn-ghost" id="tp-clear-partial" type="button" disabled>清除混入</button>
              </div>
            </div>

            <!-- Transcript Editor -->
            <div class="transcript-box">
              <div class="transcript-head">
                <span id="rev-text-label">识别台词（修改后 400ms 自动保存）</span>
                <span class="save-indicator" id="rev-save-status">就绪</span>
              </div>
              <textarea class="textarea transcript-input" id="rev-transcript" rows="2" placeholder="输入或校对该句台词文本…"></textarea>
            </div>

            <!-- 6 Tactile Decision Hotkey Cards -->
            <div class="decision-grid" id="rev-decision-grid">
              ${DECISIONS.map(
                (d) => `
                <button class="decision-pad" data-label="${d.label}" type="button">
                  <div class="decision-pad-top">
                    <span class="kbd">${d.key}</span>
                    <span class="decision-pad-icon">${d.icon}</span>
                  </div>
                  <div class="decision-pad-label">${d.text}</div>
                </button>`
              ).join("")}
            </div>
          </div>

          <!-- Compact Dataset Export Footer -->
          <div class="export-footer" id="rev-export-footer">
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
                  <option value="rvc">RVC (免文本)</option>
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
            </div>
            <div class="export-row" style="justify-content:space-between;">
              <div class="export-row">
                <label class="check-label"><input type="checkbox" id="exp-cond-dur" /><span>3–10s 智能切拼</span></label>
                <label class="check-label"><input type="checkbox" id="exp-gpt-list" checked /><span>附带 train.list</span></label>
                <label class="check-label is-hidden" id="exp-only-spk-wrap"><input type="checkbox" id="exp-only-spk" checked /><span>仅导出当前人物</span></label>
              </div>
              <div class="export-row">
                <button class="btn btn-sm btn-ghost" id="exp-save-review-btn" type="button" title="立即保存当前审听标注 (Ctrl+S)">保存标注</button>
                <button class="btn btn-sm btn-ghost" id="exp-open-dir-btn" type="button">打开标注目录</button>
                <button class="btn btn-sm btn-primary" id="exp-run-btn" type="button">导出数据集</button>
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
      getMediaUrl: (p) => mediaUrl(p),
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
        if (!btn) return;
        btn.innerHTML = playing
          ? `⏸ 暂停 <span class="kbd" style="color:var(--accent-ink);background:rgba(0,0,0,0.12);border-color:rgba(0,0,0,0.2);">Space</span>`
          : `▶ 播放 <span class="kbd" style="color:var(--accent-ink);background:rgba(0,0,0,0.12);border-color:rgba(0,0,0,0.2);">Space</span>`;
      },
      onBoundaryPreview: (leftDelta, rightDelta) => _updateBoundaryReadout(leftDelta, rightDelta),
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

  function _pushUndo(ordinals) {
    const snapshot = {};
    for (const ord of ordinals) {
      const k = String(ord);
      snapshot[k] = state.reviews[k] ? JSON.parse(JSON.stringify(state.reviews[k])) : undefined;
    }
    state.undoStack.push({ snapshot, segIndex: state.currentSegIndex });
    if (state.undoStack.length > MAX_UNDO) state.undoStack.shift();
    container.querySelector("#rev-undo-btn").disabled = state.undoStack.length === 0;
  }

  async function undoLast() {
    if (!state.undoStack.length) return;
    const item = state.undoStack.pop();
    for (const [k, prev] of Object.entries(item.snapshot)) {
      if (prev === undefined) delete state.reviews[k];
      else state.reviews[k] = prev;
    }
    container.querySelector("#rev-undo-btn").disabled = state.undoStack.length === 0;
    _rebuildFiltered(false);
    if (item.segIndex >= 0 && item.segIndex < (state.detail?.segments.length || 0)) {
      selectSegment(item.segIndex, false);
    } else {
      _renderDeck();
    }
    await saveReviewsNow(true);
    toast.info("已撤销上一次标注操作");
  }

  function _setSaveIndicator(mode, text) {
    const el = container.querySelector("#rev-save-status");
    if (!el) return;
    el.className = `save-indicator ${mode ? `is-${mode}` : ""}`;
    el.textContent = text;
  }

  function scheduleSaveReviews(delayMs = 350) {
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
    if (!state.currentBatch) return false;
    _setSaveIndicator("saving", "保存中…");
    try {
      await api.post(`/api/batches/${encodeURIComponent(state.currentBatch)}/review`, {
        reviews: state.reviews,
      });
      _setSaveIndicator("saved", "已自动保存");
      if (!silent) toast.success("标注已保存");
      return true;
    } catch (err) {
      _setSaveIndicator("", "保存失败");
      toast.error(`保存标注失败：${err.message}`);
      return false;
    }
  }

  // ============================================================================
  // Batch Loading & Speaker Capsule Bar
  // ============================================================================

  async function loadBatches(preferredName = "") {
    try {
      state.batches = await api.get("/api/batches");
    } catch (err) {
      toast.error(`加载批次列表失败：${err.message}`);
      return;
    }
    const sel = container.querySelector("#rev-batch-sel");
    if (!state.batches.length) {
      sel.innerHTML = `<option value="">（尚无已提取批次）</option>`;
      state.currentBatch = "";
      state.detail = null;
      state.reviews = {};
      state.filteredIndices = [];
      state.currentSegIndex = -1;
      _renderAll();
      return;
    }

    const targetName =
      (preferredName && state.batches.some((b) => b.name === preferredName) && preferredName) ||
      (state.currentBatch && state.batches.some((b) => b.name === state.currentBatch) && state.currentBatch) ||
      state.batches[0].name;

    sel.innerHTML = state.batches
      .map((b) => {
        const modeTag = BATCH_MODE_LABELS[b.mode] || "单角色";
        const spkStr = b.speaker_count ? ` · ${b.speaker_count}人` : "";
        const flags = `${b.has_review ? " ✔已审" : ""}${b.incomplete ? " ⏸未完" : ""}`;
        return `<option value="${escapeHtml(b.name)}" ${b.name === targetName ? "selected" : ""}>${escapeHtml(b.name)} [${modeTag} · ${b.accepted_count || 0}句${spkStr}]${flags}</option>`;
      })
      .join("");

    await loadBatchDetail(targetName);
  }

  async function loadBatchDetail(batchName, { keepSpeaker = false, keepOrdinal = null } = {}) {
    if (!batchName) return;
    deck.stop();
    try {
      const detail = await api.get(`/api/batches/${encodeURIComponent(batchName)}`);
      _applyBatchDetail(detail, { keepSpeaker, keepOrdinal });
    } catch (err) {
      toast.error(`加载批次「${batchName}」失败：${err.message}`);
    }
  }

  function _applyBatchDetail(detail, { keepSpeaker = false, keepOrdinal = null } = {}) {
    state.currentBatch = detail.name;
    state.detail = detail;
    state.reviews = detail.reviews ? JSON.parse(JSON.stringify(detail.reviews)) : {};
    state.undoStack = [];
    container.querySelector("#rev-undo-btn").disabled = true;

    const spkNames = new Set((detail.speakers || []).map((s) => s.speaker_label).filter(Boolean));
    if (!keepSpeaker || !spkNames.has(state.activeSpeaker)) {
      state.activeSpeaker = "";
    }

    // Auto-select language hint from batch
    if (Array.isArray(detail.languages) && detail.languages.length === 1) {
      const langMap = { ja: "JA", zh: "ZH", en: "EN", ko: "KO", yue: "YUE" };
      const mapped = langMap[String(detail.languages[0]).toLowerCase()];
      if (mapped) container.querySelector("#exp-lang").value = mapped;
    }

    _syncExportSpeakerState();
    _renderSpeakerStrip();
    _rebuildFiltered(false);

    let nextIdx = -1;
    if (keepOrdinal !== null) {
      nextIdx = detail.segments.findIndex((s) => s.ordinal === keepOrdinal);
    }
    if (nextIdx < 0 && state.filteredIndices.length > 0) {
      nextIdx = state.filteredIndices[0];
    }
    state.currentSegIndex = nextIdx;
    _renderAll();
    if (nextIdx >= 0) {
      selectSegment(nextIdx, false);
    } else {
      deck.load({ path: "" });
    }
  }

  function _syncExportSpeakerState() {
    const onlyWrap = container.querySelector("#exp-only-spk-wrap");
    const spkInput = container.querySelector("#exp-speaker");
    if (state.activeSpeaker) {
      onlyWrap.classList.remove("is-hidden");
      if (state.activeSpeaker !== "_minor_speakers") {
        spkInput.value = state.activeSpeaker;
      }
    } else {
      onlyWrap.classList.add("is-hidden");
    }
  }

  function _renderSpeakerStrip() {
    const strip = container.querySelector("#rev-speaker-strip");
    const caps = container.querySelector("#rev-speaker-capsules");
    const acts = container.querySelector("#rev-speaker-actions");
    const speakers = (state.detail?.speakers || []).filter((s) => s.speaker_label);
    if (!speakers.length) {
      strip.classList.add("is-hidden");
      return;
    }
    strip.classList.remove("is-hidden");
    const totalClips = state.detail.segments.length;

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

    caps.innerHTML = allPill + spkPills;
    acts.classList.toggle("is-hidden", !state.activeSpeaker);
    const isMinorActive = state.activeSpeaker === "_minor_speakers";
    container.querySelector("#spk-rename-btn").disabled = isMinorActive;
    container.querySelector("#spk-seeds-btn").disabled = isMinorActive;
    container.querySelector("#spk-to-extract-btn").disabled = isMinorActive;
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
    const rev = _rev(seg);
    const lbl = rev?.label || "";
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

  function _rebuildFiltered(keepScroll = true) {
    const segs = state.detail?.segments || [];
    const q = state.search.trim().toLowerCase();
    const counts = { all: 0, unreviewed: 0, correct: 0, rejected: 0, partial: 0, borderline: 0 };
    const indices = [];

    let reviewedTotal = 0;
    for (let i = 0; i < segs.length; i++) {
      const seg = segs[i];
      if (state.reviews[String(seg.ordinal)]?.label) reviewedTotal++;
      if (state.activeSpeaker && seg.speaker_label !== state.activeSpeaker) continue;

      counts.all++;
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

    state.filteredIndices = indices;

    // Update progress pill & filter chip counts
    container.querySelector("#rev-progress-pill").textContent = `已复核 ${reviewedTotal} / ${segs.length}`;
    for (const [key, val] of Object.entries(counts)) {
      const el = container.querySelector(`[data-fc="${key}"]`);
      if (el) el.textContent = String(val);
    }

    const viewport = container.querySelector("#rev-vlist-viewport");
    const spacer = container.querySelector("#rev-vlist-spacer");
    spacer.style.height = `${Math.max(indices.length * ROW_HEIGHT, 1)}px`;
    if (!keepScroll) viewport.scrollTop = 0;
    _renderVirtualRows();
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
    const segs = state.detail.segments;

    let html = "";
    for (let pos = startPos; pos <= endPos; pos++) {
      const segIdx = indices[pos];
      const seg = segs[segIdx];
      const rev = _rev(seg);
      const dec = rev?.label ? DECISION_MAP[rev.label] : null;
      const isActive = segIdx === state.currentSegIndex;
      const text = _displayText(seg) || "(无文本)";
      const qc = seg.row?.diagnostics?.acoustic_qc || {};
      const grade = qc.quality_grade || "";
      const gradeCls = grade === "Gold" ? "grade-gold" : grade === "Silver" ? "grade-silver" : grade === "Review" ? "grade-review" : "";
      const scoreHtml = !blind && seg.score != null ? `<span class="seg-score mono">${Number(seg.score).toFixed(2)}</span>` : "";
      const gradeHtml = !blind && grade ? `<span class="seg-grade ${gradeCls}">${escapeHtml(grade)}</span>` : "";
      const spkHtml = seg.speaker_label ? `<span class="seg-spk-tag truncate">${escapeHtml(seg.speaker_label)}</span>` : "";

      html += `
        <div class="vlist-row ${isActive ? "is-active" : ""}" data-seg-idx="${segIdx}" style="top:${pos * ROW_HEIGHT}px;">
          <div class="vlist-row-top">
            <span class="seg-ord mono">#${String(seg.ordinal).padStart(3, "0")}</span>
            ${spkHtml}
            ${gradeHtml}
            ${scoreHtml}
            <span class="seg-dur mono">${Number(seg.duration || 0).toFixed(2)}s</span>
          </div>
          <div class="vlist-row-bottom">
            <span class="seg-text-preview truncate">${escapeHtml(text)}</span>
            ${dec ? `<span class="dec-badge dec-${dec.label}">${dec.short}</span>` : ""}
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
      resetBtn.disabled = !hasBounds;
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
    const hintEl = container.querySelector("#wave-usage-hint");
    const hasCtx = Boolean(seg?.context?.available && seg.context.stem_path);

    barEl.classList.toggle("is-hidden", !hasCtx);
    unavailEl.classList.toggle("is-hidden", hasCtx);
    if (hintEl) {
      hintEl.textContent = hasCtx
        ? "单击跳转/试听上下文 · 拖拽标记混入 · 拖琥珀手柄扩缩边界"
        : "单击跳转 · 拖拽标记混入 · 拖琥珀手柄修剪边界";
    }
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
  }

  function _setContextPad(rawPad, { forceReload = false } = {}) {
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
    if (inputEl) inputEl.value = _formatPadValue(targetPad);
    const unchanged = !forceReload && Math.abs(targetPad - state.activeContextPad) < 1e-4;

    state.contextPad = targetPad;
    state.contextPadCustomized = true;
    state.activeContextPad = targetPad;

    if (unchanged) {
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

    if (wasClamped && rev) {
      _pushUndo([ordStr]);
      lDel = Math.abs(clampedL) <= 1e-4 ? 0 : Number(clampedL.toFixed(4));
      rDel = Math.abs(clampedR) <= 1e-4 ? 0 : Number(clampedR.toFixed(4));
      if (lDel === 0 && rDel === 0) {
        delete rev.boundary_adjust;
      } else {
        rev.boundary_adjust = { left_delta: lDel, right_delta: rDel };
      }
      scheduleSaveReviews(150);
      toast.info(
        `窗口已调至 ${targetPad > 0 ? `±${_formatPadValue(targetPad)}s` : "仅片段"}，超出范围的边界已收敛（Ctrl+Z 可撤销）`
      );
    }

    _renderDeck();
    _loadSegmentIntoDeck(seg, { autoPlay: false });
  }

  function selectSegment(segIdx, autoPlay = true) {
    const segs = state.detail?.segments || [];
    if (segIdx < 0 || segIdx >= segs.length) return;
    // Flush any pending transcript save before switching
    if (state.saveTimer) saveReviewsNow(true);

    state.currentSegIndex = segIdx;
    const seg = segs[segIdx];
    const rev = _rev(seg) || {};
    const adj = rev.boundary_adjust && typeof rev.boundary_adjust === "object" ? rev.boundary_adjust : {};
    const lDel = Number(adj.left_delta || 0);
    const rDel = Number(adj.right_delta || 0);

    state.activeContextPad = _resolvePadForSegment(seg, lDel, rDel);

    _scrollSegIntoView(segIdx);
    _renderVirtualRows();
    _renderDeck();
    _loadSegmentIntoDeck(seg, { autoPlay });
  }

  function _renderDeck() {
    const seg = _seg();
    const emptyEl = container.querySelector("#rev-deck-empty");
    const mainEl = container.querySelector("#rev-deck-main");
    if (!seg) {
      emptyEl.classList.remove("is-hidden");
      mainEl.classList.add("is-hidden");
      return;
    }
    emptyEl.classList.add("is-hidden");
    mainEl.classList.remove("is-hidden");

    const rev = _rev(seg) || {};
    const blind = Boolean(store.settings.blind_mode);

    container.querySelector("#deck-ord").textContent = `#${String(seg.ordinal).padStart(3, "0")}`;
    container.querySelector("#deck-filename").textContent = seg.filename || basename(seg.path);

    const spkPill = container.querySelector("#deck-spk-pill");
    if (seg.speaker_label) {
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

    // Transcript box
    const ta = container.querySelector("#rev-transcript");
    const labelEl = container.querySelector("#rev-text-label");
    if (rev.label === "partial") {
      labelEl.textContent = "保留段台词（多段保留请用 ;; 分隔，留空则按词时间戳自动切分）";
      ta.value = rev.partial_text || "";
      ta.placeholder = seg.text || "留空将自动按词时间戳截取保留段文本…";
    } else {
      labelEl.textContent = "识别台词（修改将自动保存至 revised_text）";
      ta.value = rev.revised_text !== undefined && rev.revised_text !== null ? rev.revised_text : seg.text || "";
      ta.placeholder = "输入或校对该句台词文本…";
    }
    _autoGrowTextarea(ta);

    // Decision pad highlights
    container.querySelectorAll(".decision-pad").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.label === rev.label);
    });
  }

  function _autoGrowTextarea(ta) {
    if (!ta) return;
    ta.style.height = "auto";
    ta.style.height = `${Math.min(130, Math.max(54, ta.scrollHeight))}px`;
  }

  function _renderAll() {
    container.querySelector("#rev-blind-chk").checked = Boolean(store.settings.blind_mode);
    container.querySelector("#rev-autonext-chk").checked = Boolean(store.settings.auto_next_on_rate);
    _renderSpeakerStrip();
    _renderVirtualRows();
    _renderDeck();
  }

  // ============================================================================
  // Review Mutations (Decisions, Boundaries, Partial Intervals, Transcript)
  // ============================================================================

  function _handleBoundaryChange(leftDelta, rightDelta) {
    const seg = _seg();
    if (!seg) return;
    const ordStr = String(seg.ordinal);
    _pushUndo([ordStr]);
    const prev = state.reviews[ordStr];
    const entry = prev
      ? { ...prev }
      : {
          ordinal: seg.ordinal,
          filename: seg.filename,
          label: "correct",
        };
    const cleanL = Math.abs(Number(leftDelta) || 0) <= 1e-4 ? 0 : Number(Number(leftDelta).toFixed(4));
    const cleanR = Math.abs(Number(rightDelta) || 0) <= 1e-4 ? 0 : Number(Number(rightDelta).toFixed(4));
    if (cleanL === 0 && cleanR === 0) {
      delete entry.boundary_adjust;
    } else {
      entry.boundary_adjust = {
        left_delta: cleanL,
        right_delta: cleanR,
      };
    }
    state.reviews[ordStr] = entry;
    _rebuildFiltered(true);
    _renderDeck();
    scheduleSaveReviews(200);
  }

  async function _resetBoundaryAdjust() {
    const seg = _seg();
    if (!seg) return;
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

    _pushUndo([ordStr]);
    if (prev && prev.boundary_adjust) {
      delete prev.boundary_adjust;
    }
    deck.setBoundaryDeltas(0, 0);
    _renderDeck();
    await saveReviewsNow(true);
    toast.success("已重置回原始边界", 2000);
    deck.play(0, false, { previewToEdge: false });
  }

  function _handleIntervalsChange(intervals) {
    const seg = _seg();
    if (!seg) return;
    const ordStr = String(seg.ordinal);
    if (!intervals || !intervals.length) {
      _clearPartialIntervals();
      return;
    }
    const dur = deck.duration || seg.duration || 0;
    const merged = mergeIntervals(intervals, dur);
    if (!merged.length || !hasValidKeepSegment(dur, merged)) {
      toast.warn("保留段不足 0.35 秒或污染区间覆盖了整句，请改选 [2] 非目标");
      deck.setIntervals(_getIntervals(state.reviews[ordStr]));
      return;
    }
    _pushUndo([ordStr]);
    const prev = state.reviews[ordStr] || {};
    state.reviews[ordStr] = {
      ...(prev.revised_text !== undefined ? { revised_text: prev.revised_text } : {}),
      ...(prev.boundary_adjust ? { boundary_adjust: prev.boundary_adjust } : {}),
      partial_text: prev.partial_text || "",
      ordinal: seg.ordinal,
      filename: seg.filename,
      label: "partial",
      partial_intervals: merged,
      partial_start: merged[0][0],
      partial_end: merged[0][1],
    };
    deck.setIntervals(merged);
    _rebuildFiltered(true);
    _renderDeck();
    scheduleSaveReviews(150);
    toast.success(`已标记污染区间：${merged.map(([a, b]) => `${a.toFixed(2)}–${b.toFixed(2)}s`).join("; ")}`);
  }

  function _clearPartialIntervals() {
    const seg = _seg();
    if (!seg) return;
    const ordStr = String(seg.ordinal);
    const prev = state.reviews[ordStr];
    if (prev && prev.label === "partial") {
      _pushUndo([ordStr]);
      delete state.reviews[ordStr];
      scheduleSaveReviews(150);
    }
    deck.setIntervals([]);
    _rebuildFiltered(true);
    _renderDeck();
    toast.info("已清除当前片段的污染区间");
  }

  async function applyDecision(label) {
    const seg = _seg();
    if (!seg) return;
    const ordStr = String(seg.ordinal);
    const prev = state.reviews[ordStr] || {};

    if (label === "partial") {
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
    if (prev.boundary_adjust) entry.boundary_adjust = prev.boundary_adjust;
    state.reviews[ordStr] = entry;

    deck.setIntervals([]);
    _rebuildFiltered(true);
    _renderDeck();
    scheduleSaveReviews(200);

    if (store.settings.auto_next_on_rate) {
      if (state.filteredIndices.includes(state.currentSegIndex)) {
        stepSegment(1);
      } else if (nextCandidate >= 0 && state.filteredIndices.includes(nextCandidate)) {
        selectSegment(nextCandidate, true);
      } else if (state.filteredIndices.length > 0) {
        selectSegment(state.filteredIndices[0], true);
      } else {
        state.currentSegIndex = -1;
        deck.load({ path: "" });
        _renderDeck();
      }
    }
  }

  async function _openPartialModal(seg, prev) {
    const existing = _getIntervals(prev);
    const defaultVal = existing.map(([a, b]) => `${Number(a).toFixed(2)}-${Number(b).toFixed(2)}`).join("; ");
    const dur = deck.duration || seg.duration || 0;

    modal.open({
      title: `标记部分混入 (#${String(seg.ordinal).padStart(3, "0")} · 总长 ${dur.toFixed(2)}s)`,
      bodyHtml: `
        <div class="muted" style="font-size:12px;">输入一个或多个他人混入区间（秒），用分号隔开；也可直接关闭并在波形图上拖拽画红区。</div>
        <label style="font-size:12px;font-weight:550;">污染区间（例如 0.50-1.20; 2.80-3.40）</label>
        <input class="input mono" id="pm-intervals" type="text" value="${escapeHtml(defaultVal)}" placeholder="0.50-1.20" />
        <label style="font-size:12px;font-weight:550;">保留段文本（可选，多段保留用 ;; 分隔，留空自动词对齐）</label>
        <input class="input" id="pm-text" type="text" value="${escapeHtml(prev.partial_text || "")}" placeholder="${escapeHtml(seg.text || "")}" />
      `,
      footerButtons: [
        {
          label: "改用波形拖拽标记",
          className: "btn-ghost",
          onClick: ({ close }) => {
            close();
            state.markMode = true;
            deck.setMarkMode(true);
            container.querySelector("#tp-mark-mode").classList.add("is-active");
            toast.info("已开启「标记混入」模式，直接在波形上按住拖拽即可画出红区");
          },
        },
        { label: "取消", className: "btn-ghost" },
        {
          label: "应用标记",
          className: "btn-primary",
          onClick: ({ body, close }) => {
            const raw = body.querySelector("#pm-intervals").value.trim();
            const pText = body.querySelector("#pm-text").value;
            if (!raw) {
              toast.warn("请输入至少一个污染区间，或改用波形拖拽标记");
              return;
            }
            const parsed = [];
            for (const part of raw.split(/[;；]/)) {
              const m = part.trim().match(/^(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)$/);
              if (!m) {
                toast.error(`区间格式无效：${part}`);
                return;
              }
              const a = Number(m[1]);
              const b = Number(m[2]);
              if (!(0 <= a && a < b && b <= dur + 0.02)) {
                toast.error(`区间 ${a}-${b} 超出片段范围 (0–${dur.toFixed(2)}s)`);
                return;
              }
              parsed.push([a, Math.min(b, dur)]);
            }
            const merged = mergeIntervals(parsed, dur);
            if (!hasValidKeepSegment(dur, merged)) {
              toast.error("保留段不足 0.35 秒或覆盖了整句，请改选 [2] 非目标");
              return;
            }
            const ordStr = String(seg.ordinal);
            _pushUndo([ordStr]);
            state.reviews[ordStr] = {
              ...(prev.revised_text !== undefined ? { revised_text: prev.revised_text } : {}),
              ...(prev.boundary_adjust ? { boundary_adjust: prev.boundary_adjust } : {}),
              partial_text: pText,
              ordinal: seg.ordinal,
              filename: seg.filename,
              label: "partial",
              partial_intervals: merged,
              partial_start: merged[0][0],
              partial_end: merged[0][1],
            };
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
    if (!state.filteredIndices.length) return;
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

  async function trustMainOutput() {
    if (!state.detail) return;
    const pending = state.detail.segments.filter(
      (seg) =>
        seg.view === "A" &&
        (!state.activeSpeaker || seg.speaker_label === state.activeSpeaker) &&
        !state.reviews[String(seg.ordinal)]?.label
    );
    if (!pending.length) {
      toast.info("当前范围没有待标注的主输出片段");
      return;
    }
    const scopeLabel = state.activeSpeaker ? `「${state.activeSpeaker}」的 ` : "";
    const ok = await modal.confirm({
      title: "一键信任主输出",
      message: `将把 ${scopeLabel}${pending.length} 段未标注的主输出全部标为「✔ 目标」，随时可 Ctrl+Z 撤销。继续？`,
      confirmText: `标为目标 (${pending.length})`,
    });
    if (!ok) return;

    _pushUndo(pending.map((s) => s.ordinal));
    for (const seg of pending) {
      state.reviews[String(seg.ordinal)] = {
        ordinal: seg.ordinal,
        filename: seg.filename,
        label: "correct",
      };
    }
    _rebuildFiltered(true);
    _renderDeck();
    await saveReviewsNow(true);
    toast.success(`已将 ${pending.length} 段主输出标为「✔ 目标」`);
  }

  async function renameActiveSpeaker() {
    if (!state.currentBatch || !state.activeSpeaker) return;
    const next = await modal.prompt({
      title: "重命名人物",
      label: `将「${state.activeSpeaker}」重命名为：`,
      hint: "不可使用系统保留名或已存在的人物名（如需合并请使用「合并到…」）",
      value: state.activeSpeaker,
      confirmText: "重命名",
    });
    if (!next || !next.trim() || next.trim() === state.activeSpeaker) return;
    try {
      const updated = await api.post(`/api/batches/${encodeURIComponent(state.currentBatch)}/speakers/rename`, {
        old_label: state.activeSpeaker,
        new_label: next.trim(),
      });
      state.activeSpeaker = next.trim();
      _applyBatchDetail(updated, { keepSpeaker: true });
      toast.success(`人物已重命名为「${state.activeSpeaker}」`);
    } catch (err) {
      toast.error(`重命名失败：${err.message}`);
    }
  }

  async function mergeActiveSpeaker() {
    if (!state.currentBatch || !state.activeSpeaker || !state.detail) return;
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
            const target = body.querySelector("#spk-merge-target").value;
            close();
            try {
              await saveReviewsNow(true);
              const updated = await api.post(`/api/batches/${encodeURIComponent(state.currentBatch)}/speakers/merge`, {
                source_label: state.activeSpeaker,
                target_label: target,
              });
              state.activeSpeaker = target;
              _applyBatchDetail(updated, { keepSpeaker: true });
              toast.success(`已合并至「${target}」`);
            } catch (err) {
              toast.error(`合并失败：${err.message}`);
            }
          },
        },
      ],
    });
  }

  async function exportActiveSpeakerSeeds(sendToExtract = false) {
    if (!state.currentBatch || !state.activeSpeaker) return;
    try {
      const res = await api.post(`/api/batches/${encodeURIComponent(state.currentBatch)}/speakers/export-seeds`, {
        speaker_label: state.activeSpeaker,
      });
      const paths = res?.paths || [];
      if (!paths.length) {
        toast.warn((res?.warnings && res.warnings[0]) || "没有可导出的纯净种子切片");
        return;
      }
      if (sendToExtract) {
        loadSeedsIntoExtract(paths, state.activeSpeaker);
        toast.success(`已导出 ${paths.length} 段种子并载入提取工作台`);
      } else {
        toast.success(`已导出 ${paths.length} 段参考种子至 ${res.output_dir}`);
        if (res.output_dir) {
          api.post("/api/open-path", { path: res.output_dir }).catch(() => {});
        }
      }
    } catch (err) {
      toast.error(`导出种子失败：${err.message}`);
    }
  }

  async function runExportDataset() {
    if (!state.currentBatch || state.exportBusy) return;
    const saved = await saveReviewsNow(true);
    if (!saved) return;

    const outputMode = container.querySelector("#exp-mode").value;
    const speakerName = container.querySelector("#exp-speaker").value.trim() || "target";
    const language = container.querySelector("#exp-lang").value;
    const exportFormat = container.querySelector("#exp-format").value;
    const quality = container.querySelector("#exp-quality").value;
    const conditionDuration = container.querySelector("#exp-cond-dur").checked;
    const gptList = container.querySelector("#exp-gpt-list").checked;
    const onlyActiveSpk = Boolean(state.activeSpeaker && container.querySelector("#exp-only-spk").checked);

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
    container.querySelector("#exp-run-btn").disabled = visible;
    if (visible) {
      container.querySelector("#exp-progress-fill").style.width = `${Math.max(4, Math.min(100, Math.round((progress || 0) * 100)))}%`;
      container.querySelector("#exp-progress-msg").textContent = msg || "处理中…";
    }
  }

  async function openCorpusMergeModal() {
    let batches = state.batches;
    try {
      batches = await api.get("/api/batches");
      state.batches = batches;
    } catch {
      // use cached
    }
    if (!batches.length) {
      toast.info("当前没有可合并的批次");
      return;
    }

    modal.open({
      title: "合并多批次数据集（响度母带化 + 跨集去重）",
      size: "lg",
      bodyHtml: `
        <div class="muted" style="font-size:12px;">勾选要合并的已复核批次，系统将按 EBU R128 统一响度、去重音频指纹并生成训练索引：</div>
        <div class="merge-batch-list" id="cm-batch-list">
          ${batches
            .map(
              (b) => `
            <label class="merge-batch-item check-label">
              <span style="display:inline-flex;align-items:center;gap:8px;min-width:0;">
                <input type="checkbox" value="${escapeHtml(b.name)}" ${b.has_review ? "checked" : ""} />
                <span class="mono truncate">${escapeHtml(b.name)}</span>
              </span>
              <span class="mono muted" style="font-size:11px;">${b.accepted_count || 0}句 ${b.has_review ? "· ✔已审" : "· 未审"}</span>
            </label>
          `
            )
            .join("")}
        </div>
        <div class="param-grid">
          <div class="param-control">
            <div class="param-control-head"><span>说话人名称</span></div>
            <input class="input input-sm" id="cm-speaker" value="${escapeHtml(container.querySelector("#exp-speaker").value || "target")}" />
          </div>
          <div class="param-control">
            <div class="param-control-head"><span>默认语种</span></div>
            <select class="select select-sm mono" id="cm-lang">
              <option value="JA">JA</option>
              <option value="ZH">ZH</option>
              <option value="EN">EN</option>
              <option value="KO">KO</option>
              <option value="YUE">YUE</option>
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
              <option value="rvc">RVC (免文本)</option>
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
        </div>
        <label class="check-label"><input type="checkbox" id="cm-restore-hf" /><span>启用高频声学修复（restore_high_frequencies）</span></label>
      `,
      footerButtons: [
        { label: "取消", className: "btn-ghost" },
        {
          label: "选择导出路径并合并",
          className: "btn-primary",
          onClick: async ({ body, close }) => {
            const selected = [...body.querySelectorAll('#cm-batch-list input[type="checkbox"]:checked')].map((el) => el.value);
            if (!selected.length) {
              toast.warn("请至少勾选一个批次");
              return;
            }
            const outputMode = body.querySelector("#cm-mode").value;
            const speaker = body.querySelector("#cm-speaker").value.trim() || "target";
            const language = body.querySelector("#cm-lang").value;
            const exportFormat = body.querySelector("#cm-format").value;
            const targetLufs = Number(body.querySelector("#cm-lufs").value || -23.0);
            const minQuality = body.querySelector("#cm-quality").value || null;
            const restoreHf = body.querySelector("#cm-restore-hf").checked;

            let dest = null;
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
            close();

            state.exportBusy = true;
            _setExportProgress(true, 0.05, `正在合并 ${selected.length} 个批次…`);
            try {
              await api.post("/api/corpus/merge", {
                batches: selected,
                destination: dest,
                options: {
                  speaker,
                  language,
                  target_lufs: targetLufs,
                  true_peak: -1.0,
                  min_quality_grade: minQuality,
                  restore_high_frequencies: restoreHf,
                  export_format: exportFormat,
                  output_mode: outputMode,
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

  // ============================================================================
  // DOM Event Bindings & Keyboard Shortcuts
  // ============================================================================

  container.querySelector("#rev-batch-sel").addEventListener("change", (ev) => {
    if (ev.target.value) loadBatchDetail(ev.target.value);
  });

  container.querySelector("#rev-refresh-btn").addEventListener("click", () => loadBatches(state.currentBatch));
  container.querySelector("#rev-merge-corpus-btn").addEventListener("click", openCorpusMergeModal);
  container.querySelector("#rev-trust-main-btn").addEventListener("click", trustMainOutput);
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
    const cap = ev.target.closest("[data-spk]");
    if (!cap) return;
    state.activeSpeaker = cap.dataset.spk || "";
    _syncExportSpeakerState();
    _renderSpeakerStrip();
    _rebuildFiltered(false);
    if (state.filteredIndices.length && !state.filteredIndices.includes(state.currentSegIndex)) {
      selectSegment(state.filteredIndices[0], false);
    }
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
  container.querySelector("#spk-seeds-btn").addEventListener("click", () => exportActiveSpeakerSeeds(false));
  container.querySelector("#spk-to-extract-btn").addEventListener("click", () => exportActiveSpeakerSeeds(true));

  // Filter chips
  container.querySelector("#rev-filter-chips").addEventListener("click", (ev) => {
    const chip = ev.target.closest("[data-filter]");
    if (!chip) return;
    state.filter = chip.dataset.filter;
    container.querySelectorAll(".filter-chip").forEach((c) => c.classList.toggle("is-active", c === chip));
    _rebuildFiltered(false);
  });

  // Instant search
  container.querySelector("#rev-search-input").addEventListener("input", (ev) => {
    state.search = ev.target.value;
    _rebuildFiltered(false);
  });

  // Virtual scroller
  const vViewport = container.querySelector("#rev-vlist-viewport");
  vViewport.addEventListener(
    "scroll",
    () => {
      if (state.vScrollRaf) return;
      state.vScrollRaf = window.requestAnimationFrame(() => {
        state.vScrollRaf = 0;
        _renderVirtualRows();
      });
    },
    { passive: true }
  );

  vViewport.addEventListener("click", (ev) => {
    const row = ev.target.closest("[data-seg-idx]");
    if (!row) return;
    selectSegment(Number(row.dataset.segIdx), true);
  });

  // Interval pill delete buttons
  container.querySelector("#wave-interval-tags").addEventListener("click", (ev) => {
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

  // Transport controls
  container.querySelector("#tp-prev").addEventListener("click", () => stepSegment(-1));
  container.querySelector("#tp-next").addEventListener("click", () => stepSegment(1));
  container.querySelector("#tp-play").addEventListener("click", () => deck.togglePlay());
  container.querySelector("#tp-replay").addEventListener("click", () => deck.replay());
  container.querySelector("#tp-keep-play").addEventListener("click", () => deck.playKeepOnly());
  container.querySelector("#tp-reset-bounds").addEventListener("click", () => _resetBoundaryAdjust());
  container.querySelector("#tp-clear-partial").addEventListener("click", _clearPartialIntervals);

  container.querySelector("#tp-mark-mode").addEventListener("click", (ev) => {
    state.markMode = !state.markMode;
    deck.setMarkMode(state.markMode);
    ev.currentTarget.classList.toggle("is-active", state.markMode);
  });

  container.querySelector("#tp-speed-pills").addEventListener("click", (ev) => {
    const pill = ev.target.closest("[data-speed]");
    if (!pill) return;
    state.speed = Number(pill.dataset.speed);
    deck.setSpeed(state.speed);
    container.querySelectorAll(".speed-pill").forEach((p) => p.classList.toggle("is-active", p === pill));
  });

  // Transcript editor (400ms debounced auto-save to revised_text / partial_text)
  container.querySelector("#rev-transcript").addEventListener("input", (ev) => {
    _autoGrowTextarea(ev.target);
    const seg = _seg();
    if (!seg) return;
    const ordStr = String(seg.ordinal);
    let rev = state.reviews[ordStr];
    if (!rev) {
      rev = { ordinal: seg.ordinal, filename: seg.filename, label: "correct" };
      state.reviews[ordStr] = rev;
    }
    if (rev.label === "partial") {
      rev.partial_text = ev.target.value;
    } else {
      rev.revised_text = ev.target.value;
    }
    _renderVirtualRows();
    container.querySelectorAll(".decision-pad").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.label === rev.label);
    });
    scheduleSaveReviews(400);
  });

  // 6 Decision Hotkey Cards
  container.querySelector("#rev-decision-grid").addEventListener("click", (ev) => {
    const pad = ev.target.closest("[data-label]");
    if (!pad) return;
    applyDecision(pad.dataset.label);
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
    const activeEl = document.activeElement;
    const tag = activeEl?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || activeEl?.isContentEditable) {
      return;
    }

    const key = ev.key.toLowerCase();

    // Ctrl+Z / Cmd+Z Undo
    if ((ev.ctrlKey || ev.metaKey) && !ev.altKey && !ev.shiftKey && key === "z") {
      ev.preventDefault();
      undoLast();
      return;
    }

    // Ignore other modified combos
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;

    const numMap = { "1": "correct", "2": "wrong", "3": "partial", "4": "singing", "5": "overlap", "6": "skip" };
    if (numMap[key]) {
      ev.preventDefault();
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
    _renderVirtualRows();
    _renderDeck();
  });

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

  return {
    saveReview: () => saveReviewsNow(false),
    onActivate: (options = {}) => {
      loadBatches(options.batchName || "");
      window.setTimeout(() => deck.render(), 30);
    },
    onDeactivate: () => {
      deck.pause();
      if (state.saveTimer) saveReviewsNow(true);
    },
  };
}
