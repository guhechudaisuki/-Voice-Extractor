/**
 * Voice Extractor Studio — Review View Static Layout Template
 */

const DEFAULT_INCOMPLETE_BATCH_EDIT_HINT = "该批次尚未完成提取或归档，仅支持只读审听与标注";

const DEFAULT_DECISIONS = [
  { key: "1", label: "correct", text: "目标", short: "目标" },
  { key: "2", label: "wrong", text: "非目标", short: "非目标" },
  { key: "3", label: "partial", text: "部分混入", short: "部分" },
  { key: "4", label: "singing", text: "歌声", short: "歌声" },
  { key: "5", label: "overlap", text: "重叠", short: "重叠" },
  { key: "6", label: "skip", text: "跳过", short: "跳过" },
];

export function buildReviewLayoutHtml({
  incompleteHint = DEFAULT_INCOMPLETE_BATCH_EDIT_HINT,
  regroupHint = "",
  decisions = DEFAULT_DECISIONS,
} = {}) {
  void regroupHint;
  const resolvedIncompleteHint =
    incompleteHint === undefined || incompleteHint === null
      ? DEFAULT_INCOMPLETE_BATCH_EDIT_HINT
      : String(incompleteHint);
  const decisionList = Array.isArray(decisions) ? decisions : DEFAULT_DECISIONS;

  return `
    <div class="review-layout">
      <!-- Top Review Toolbar -->
      <div class="review-toolbar">
        <div class="review-toolbar-left">
          <select class="select select-sm batch-select" id="rev-batch-sel" aria-label="选择批次"></select>
          <button class="btn btn-sm btn-ghost" id="rev-refresh-btn" type="button" title="刷新批次列表与当前批次">刷新</button>
          <button class="btn btn-sm btn-ghost" id="rev-merge-corpus-btn" type="button" title="将多个批次或无参考/多角色说话人响度母带化并合并导出">合并多批次数据集</button>
        </div>
        <div class="review-toolbar-right">
          <span class="pill pill-amber is-hidden" id="rev-incomplete-pill" title="${resolvedIncompleteHint}">未完成批次 · 结构编辑已锁定</span>
          <span class="pill mono" id="rev-progress-pill">已复核 0 / 0</span>
          <button class="btn btn-sm btn-ghost" id="rev-trust-main-btn" type="button" title="将未标注的主输出片段一键标为目标">一键信任主输出</button>
          <button class="btn btn-sm btn-ghost" id="rev-llm-correct-btn" type="button" disabled title="使用 LLM 结合对齐字幕批量纠偏台词文本">LLM 字幕纠偏</button>
          <button class="btn btn-sm btn-ghost is-hidden" id="rev-run-stt-btn" type="button">识别字幕</button>
          <button class="btn btn-sm btn-ghost" id="rev-undo-btn" type="button" disabled title="撤销上一次修改 (Ctrl+Z)">撤销</button>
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
              <button class="btn btn-xs btn-accent-soft is-hidden" id="rev-reassign-segs-btn" type="button" title="将已选片段批量改归到目标人物">改归到…</button>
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
                <button class="pill deck-spk-pill is-hidden" id="deck-spk-pill" type="button" aria-haspopup="listbox" aria-expanded="false"></button>
                <span class="pill mono seg-lang-pill is-hidden" id="rev-lang-pill"></span>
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
                  <span class="muted wave-gesture-hint">左拖混入 · 右拖圈选 · 定位后中键切分</span>
                  <span class="mono muted" id="wave-sr-info"></span>
                  <span class="save-indicator" id="rev-save-status">就绪</span>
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
                <button class="btn btn-sm btn-ghost reset-bounds-btn" id="tp-reset-bounds" type="button" disabled title="一键重置左右边界回到原始切割位置 (快捷键 0)">重置边界 <span class="kbd">0</span></button>
                <button class="btn btn-sm btn-ghost" id="tp-clear-partial" type="button" disabled>清除混入</button>
              </div>
            </div>

            <!-- Optional Compact Single-Line Bottom Transcript Bar -->
            <div class="bottom-transcript-bar is-hidden" id="rev-bottom-transcript-bar">
              <span class="bottom-transcript-label" id="rev-bottom-transcript-label">台词</span>
              <input class="input input-sm bottom-transcript-input" id="rev-bottom-transcript-input" type="text" autocomplete="off" spellcheck="false" placeholder="输入或校对台词" aria-label="编辑当前片段台词" />
              <span class="bottom-transcript-hint is-hidden" id="rev-bottom-transcript-hint"></span>
            </div>

            <!-- 6 Tactile Decision Hotkey Cards -->
            <div class="decision-grid" id="rev-decision-grid">
              ${decisionList.map(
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
}
