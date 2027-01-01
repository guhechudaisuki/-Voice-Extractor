/**
 * Voice Extractor Studio — Extraction Workbench View (提取工作台)
 */

const ICON_PLAY_SVG =
  '<svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><path d="M2.5 1.8L8.5 5L2.5 8.2V1.8Z" fill="currentColor"/></svg>';
const ICON_STOP_SVG =
  '<svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><rect x="2" y="2" width="6" height="6" rx="1" fill="currentColor"/></svg>';

export function initExtractView(container, ctx) {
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
    formatClock,
    parsePastedPaths,
    mediaUrl,
    updateSettings,
    switchView,
    getAsrModels,
    CUSTOM_ASR_ENGINES,
    resolveAsrEngine,
    isAsrApiConfigured,
    resolveEffectiveAsrModel,
    renderInstalledAsrModelOptionsHtml,
    renderCustomAsrEngineOptionsHtml,
    getVocalSeparatorModels,
    resolveEffectiveVocalSeparatorModel,
    normalizeExtractVocalSeparatorModel,
    vocalSeparatorSupportsOverlap,
    renderInstalledVocalSeparatorOptionsHtml,
    renderExtractVocalSeparatorOptionsHtml,
    renderSttLanguageOptionsHtml,
    openInstallModal,
  } = ctx;

  let roleSeq = 1;
  let negSeq = 1;
  let startingJob = false;
  let jobStateGen = 0;
  let jobStateReqSeq = 0;
  let pendingPrefsWhileRunning = null;

  const initDiarize = store.settings.use_diarization ?? true;
  const initTarget = initDiarize ? (store.settings.use_target_extract ?? true) : false;
  const initStt = store.settings.use_stt ?? true;

  const state = {
    roles: [{ id: `role_${roleSeq++}`, name: "角色 1", references: [] }],
    activeRoleId: "role_1",
    exportAllSpeakers: false,
    targets: [], // [{ path, probing, audio: [], defaultTrack, selectedTrack, subtitles: [], defaultSubtitleTrack, subtitleCandidates: [], customSubtitles: [], selectedSub }]
    selectedTargetPath: "",
    negativeGroups: [], // [{ id, name, files: [] }]
    selectedNegGroupId: "",
    negDrawerOpen: false,
    options: {
      use_diarization: initDiarize,
      use_target_extract: initTarget,
      use_stt: initStt,
      stt_language: store.settings.stt_language || "auto",
      asr_engine: store.settings.asr_engine || "auto",
      asr_model: store.settings.asr_model ?? "whisper_turbo",
      asr_model_path: store.settings.asr_model_path || "",
      vocal_separator_model: store.settings.vocal_separator_model || "uvr_hp2",
      vocal_separator_path: store.settings.vocal_separator_path || "",
      vocal_separator_config_path: store.settings.vocal_separator_config_path || "",
      vocal_separator_overlap: Number(store.settings.vocal_separator_overlap) === 4 ? 4 : 2,
      use_llm_correction: Boolean(store.settings.use_llm_correction),
      speaker_threshold: store.settings.speaker_threshold ?? 0.68,
      export_sample_rate: store.settings.export_sample_rate ?? 16000,
      use_overlap_detector: store.settings.use_overlap_detector ?? true,
      use_singing_detector: store.settings.use_singing_detector ?? true,
      export_all_sentences: store.settings.export_all_sentences ?? false,
      export_video_clips: false,
      cleanup_work: store.settings.cleanup_work ?? false,
    },
    job: {
      jobId: "",
      running: false,
      progress: 0,
      message: "就绪",
      rows: [],
      logs: [],
      startedAt: null,
      acceptedCount: 0,
      rejectedCount: 0,
      lastBatchId: "",
      lastOutputDir: "",
      incomplete: [],
    },
    logOpen: false,
    playingPath: "",
  };

  const seenEpisodeKeys = new Set();

  const _normBool = (v, fallback) => (v === undefined || v === null ? fallback : Boolean(v));
  const _normNum = (v, fallback) => {
    const n = Number(v);
    return Number.isFinite(n) ? n : fallback;
  };
  const _normLang = (v) => String(v || "auto").trim().toLowerCase() || "auto";
  const _normAsrModel = (v) => String(v ?? "").trim();
  const _normAsrEngine = (v) => String(v || "auto").trim() || "auto";
  const _normAsrPath = (v) => String(v || "");
  const _normVocalSepModel = (v) => String(v || "uvr_hp2").trim() || "uvr_hp2";
  const _normVocalSepPath = (v) => String(v || "");
  const _normVocalSepOverlap = (v) => (Number(v) === 4 ? 4 : 2);
  const _normPathKey = (p) =>
    String(p || "")
      .trim()
      .replace(/\\/g, "/")
      .replace(/\/{2,}/g, (m, offset) => (offset === 0 ? "//" : "/"))
      .toLowerCase();

  const lastSyncedPrefs = {
    use_diarization: _normBool(store.settings.use_diarization, true),
    use_target_extract: _normBool(store.settings.use_target_extract, true),
    use_stt: _normBool(store.settings.use_stt, true),
    stt_language: _normLang(store.settings.stt_language),
    asr_model: _normAsrModel(store.settings.asr_model),
    asr_engine: _normAsrEngine(store.settings.asr_engine),
    asr_model_path: _normAsrPath(store.settings.asr_model_path),
    vocal_separator_model: _normVocalSepModel(store.settings.vocal_separator_model),
    vocal_separator_path: _normVocalSepPath(store.settings.vocal_separator_path),
    vocal_separator_config_path: _normVocalSepPath(store.settings.vocal_separator_config_path),
    vocal_separator_overlap: _normVocalSepOverlap(store.settings.vocal_separator_overlap),
    use_llm_correction: Boolean(store.settings.use_llm_correction),
    speaker_threshold: _normNum(store.settings.speaker_threshold, 0.68),
    export_sample_rate: _normNum(store.settings.export_sample_rate, 16000),
    use_overlap_detector: _normBool(store.settings.use_overlap_detector, true),
    use_singing_detector: _normBool(store.settings.use_singing_detector, true),
    export_all_sentences: _normBool(store.settings.export_all_sentences, false),
    cleanup_work: _normBool(store.settings.cleanup_work, false),
  };

  // Tracks fields explicitly overridden on Extract view so global settings updates won't clobber them
  const localDirtyFields = new Set();

  function _setLocalOption(key, rawValue, normalize) {
    const nextVal = normalize(rawValue);
    state.options[key] = nextVal;
    if (nextVal === lastSyncedPrefs[key]) {
      localDirtyFields.delete(key);
    } else {
      localDirtyFields.add(key);
    }
  }

  function _syncPrefField(prefs, key, normalize, apply = null, { preserveDirty = false } = {}) {
    if (!Object.prototype.hasOwnProperty.call(prefs, key) || prefs[key] === undefined) return false;
    const nextVal = normalize(prefs[key]);
    if (nextVal === lastSyncedPrefs[key]) return false;
    lastSyncedPrefs[key] = nextVal;
    if (preserveDirty && localDirtyFields.has(key)) {
      if (normalize(state.options[key]) === nextVal) {
        localDirtyFields.delete(key);
      }
      return false;
    }
    if (typeof apply === "function") {
      apply(nextVal);
    } else {
      state.options[key] = nextVal;
    }
    return true;
  }

  // Inline audio player for reference clips & live extracted rows
  const previewAudio = new Audio();
  previewAudio.preload = "none";
  previewAudio.addEventListener("ended", () => {
    state.playingPath = "";
    _syncPlayingButtons();
  });
  previewAudio.addEventListener("pause", () => {
    state.playingPath = "";
    _syncPlayingButtons();
  });

  function toggleInlinePlay(filePath) {
    if (!filePath) return;
    if (state.playingPath === filePath && !previewAudio.paused) {
      previewAudio.pause();
      state.playingPath = "";
      _syncPlayingButtons();
      return;
    }
    state.playingPath = filePath;
    previewAudio.src = mediaUrl(filePath);
    previewAudio.play().catch((err) => {
      state.playingPath = "";
      _syncPlayingButtons();
      toast.error(`无法试听：${err.message || "文件不可用"}`);
    });
    _syncPlayingButtons();
  }

  function stopInlinePlay() {
    previewAudio.pause();
    state.playingPath = "";
    _syncPlayingButtons();
  }

  function _syncPlayingButtons() {
    container.querySelectorAll("[data-play-path]").forEach((btn) => {
      const playing = Boolean(state.playingPath && btn.dataset.playPath === state.playingPath);
      btn.classList.toggle("is-playing", playing);
      btn.innerHTML = playing ? ICON_STOP_SVG : ICON_PLAY_SVG;
    });
  }

  // Elapsed timer loop
  let elapsedTimer = null;
  function _syncElapsedTimer() {
    const el = container.querySelector("#ext-elapsed");
    if (state.job.running && state.job.startedAt) {
      if (!elapsedTimer) {
        elapsedTimer = window.setInterval(() => {
          const tEl = container.querySelector("#ext-elapsed");
          if (tEl && state.job.running && state.job.startedAt) {
            tEl.textContent = formatClock(Date.now() / 1000 - state.job.startedAt);
          }
        }, 500);
      }
      if (el) el.textContent = formatClock(Date.now() / 1000 - state.job.startedAt);
    } else {
      if (elapsedTimer) {
        clearInterval(elapsedTimer);
        elapsedTimer = null;
      }
      if (el && !state.job.startedAt) el.textContent = "00:00";
    }
  }

  // Build static shell once
  container.innerHTML = `
    <div class="extract-layout">
      <!-- Left Configuration Console -->
      <div class="extract-config-pane">
        <div class="extract-config-scroll">
          <!-- Section 1: Target Roles & Reference Audio -->
          <section class="console-section" id="sec-roles" data-drop-zone="references">
            <div class="section-head">
              <div class="section-title">
                <span>目标角色与参考音频</span>
                <span class="pill pill-amber" id="ext-mode-pill">无参考全人物自动发现</span>
              </div>
            </div>
            <div class="role-tabs" id="ext-role-tabs"></div>
            <div class="role-toolbar">
              <div class="section-actions">
                <button class="btn btn-sm" id="btn-add-ref" type="button">+ 添加参考音频</button>
                <button class="btn btn-sm btn-ghost" id="btn-add-ref-folder" type="button">导入文件夹</button>
                <button class="btn btn-sm btn-ghost" id="btn-paste-ref" type="button" title="支持直接粘贴本地路径">粘贴路径</button>
                <button class="btn btn-sm btn-ghost" id="btn-clear-ref" type="button">清空</button>
              </div>
              <label class="check-label" title="保留目标角色的同时，自动聚类并导出其余未指定说话人">
                <input type="checkbox" id="chk-export-all-spk" />
                <span>同时发现并导出其余未指定人物</span>
              </label>
            </div>
            <div class="file-list" id="ext-ref-list"></div>
          </section>

          <!-- Section 2: Target Media Files -->
          <section class="console-section" id="sec-targets" data-drop-zone="targets">
            <div class="section-head">
              <div class="section-title">
                <span>待提取音视频</span>
                <span class="pill mono" id="ext-target-count">0 个文件</span>
              </div>
              <div class="section-actions">
                <button class="btn btn-sm" id="btn-add-media" type="button">+ 添加音视频</button>
                <button class="btn btn-sm btn-ghost" id="btn-scan-folder" type="button">导入文件夹</button>
                <button class="btn btn-sm btn-ghost" id="btn-paste-media" type="button">粘贴路径</button>
                <button class="btn btn-sm btn-ghost" id="btn-clear-media" type="button">清空</button>
              </div>
            </div>
            <div class="file-list" id="ext-target-list"></div>
          </section>

          <!-- Section 3: Collapsible Exclusion Speakers -->
          <section class="console-section" id="sec-neg" data-drop-zone="exclusions">
            <button class="drawer-toggle" id="btn-toggle-neg" type="button" aria-expanded="false">
              <span class="section-title">
                <span class="drawer-chevron">▸</span>
                <span>排除人物参考</span>
                <span class="pill mono" id="ext-neg-count">0 组</span>
              </span>
            </button>
            <div id="ext-neg-body" class="is-hidden" style="margin-top:10px;">
              <div style="display:flex;justify-content:flex-end;gap:6px;margin-bottom:6px;">
                <button class="btn btn-xs" id="btn-add-neg-group" type="button">+ 添加排除人物</button>
                <button class="btn btn-xs btn-ghost" id="btn-add-neg-folder" type="button">导入文件夹</button>
              </div>
              <div id="ext-neg-list"></div>
            </div>
          </section>

          <!-- Section 4: Compact 2-Column Extraction Parameters -->
          <section class="console-section" id="sec-params">
            <div class="section-head">
              <div class="section-title">
                <span>提取参数</span>
                <span class="pill is-hidden" id="ext-pipeline-hint"></span>
              </div>
            </div>
            <div class="pipeline-switches" id="ext-pipeline-switches">
              <label class="check-label pipeline-switch" title="按说话人自动聚类切分对白（含人声分离与切句）">
                <input type="checkbox" id="opt-diarize" />
                <span>声纹切人</span>
              </label>
              <label class="check-label pipeline-switch" title="按参考音频定向提取目标角色（需开启声纹切人）">
                <input type="checkbox" id="opt-target-extract" />
                <span>提取人物</span>
              </label>
              <label class="check-label pipeline-switch" title="自动识别多语种台词文本">
                <input type="checkbox" id="opt-stt" />
                <span>STT 台词识别</span>
              </label>
            </div>
            <div class="stt-subpanel" id="ext-vocal-sep-subpanel">
              <div class="param-grid stt-subpanel-grid">
                <div class="param-control" id="opt-vocal-sep-model-wrap">
                  <div class="param-control-head" style="flex-wrap:wrap;gap:2px 6px;">
                    <span>人声分离模型</span>
                    <span class="muted" style="font-size:10.5px;">仅当前提取页生效（不改全局设置）</span>
                  </div>
                  <div class="asr-model-control-row">
                    <select class="select select-sm" id="opt-vocal-sep-model"></select>
                    <button class="btn btn-xs btn-ghost asr-manage-btn" id="opt-vocal-sep-manage-btn" type="button" title="安装或删除本地 AI / 人声分离模型">管理模型</button>
                  </div>
                </div>
                <div class="param-control is-hidden" id="opt-vocal-sep-overlap-row">
                  <div class="param-control-head">
                    <span>重叠倍率 (Overlap)</span>
                  </div>
                  <select class="select select-sm" id="opt-vocal-sep-overlap">
                    <option value="2">2（推荐，均衡）</option>
                    <option value="4">4（更平滑，耗时翻倍）</option>
                  </select>
                </div>
              </div>
              <div class="stt-custom-panel is-hidden" id="ext-custom-vocal-sep-row">
                <div class="stt-custom-local-row">
                  <span class="stt-custom-label">权重文件</span>
                  <input class="input input-sm mono" id="opt-vocal-sep-path" type="text" placeholder="本地 .pth / .ckpt / .safetensors 权重文件路径…" style="flex:1;min-width:0;" />
                  <button class="btn btn-xs" id="btn-pick-vocal-sep-path" type="button">选择文件</button>
                </div>
                <div class="stt-custom-local-row">
                  <span class="stt-custom-label">配置文件</span>
                  <input class="input input-sm mono" id="opt-vocal-sep-config-path" type="text" placeholder="可选 .yaml（Roformer 留空自动匹配同目录；UVR5 无需填写）" style="flex:1;min-width:0;" />
                  <button class="btn btn-xs" id="btn-pick-vocal-sep-config" type="button">选择配置</button>
                </div>
              </div>
              <div class="stt-paraformer-hint is-hidden" id="ext-vocal-sep-hint"></div>
            </div>
            <div class="stt-subpanel" id="ext-stt-subpanel">
              <div class="param-grid stt-subpanel-grid">
                <div class="param-control">
                  <div class="param-control-head">
                    <span>ASR 识别模型</span>
                  </div>
                  <div class="asr-model-control-row">
                    <select class="select select-sm" id="opt-asr-model"></select>
                    <button class="btn btn-xs btn-ghost asr-manage-btn" id="opt-asr-manage-btn" type="button" title="安装或删除本地 AI / ASR 模型">管理模型</button>
                  </div>
                </div>
                <div class="param-control">
                  <div class="param-control-head">
                    <span>识别语种</span>
                  </div>
                  <select class="select select-sm" id="opt-stt-lang"></select>
                </div>
              </div>
              <div class="stt-custom-panel is-hidden" id="ext-custom-asr-row">
                <div class="stt-custom-engine-row">
                  <span class="stt-custom-label">接入方式</span>
                  <select class="select select-sm" id="opt-asr-engine" aria-label="自定义 ASR 接入方式"></select>
                </div>
                <div class="stt-custom-local-row" id="ext-custom-asr-local-row">
                  <input class="input input-sm mono" id="opt-asr-path" type="text" placeholder="本地模型目录路径…" style="flex:1;min-width:0;" />
                  <button class="btn btn-xs" id="btn-pick-asr-path" type="button">选择目录</button>
                </div>
                <div class="stt-asr-api-bar is-hidden" id="ext-asr-api-bar">
                  <div class="stt-asr-api-main">
                    <span class="pill" id="ext-asr-api-pill">未配置</span>
                    <span class="stt-asr-api-info truncate" id="ext-asr-api-info">尚未配置 ASR API</span>
                  </div>
                  <button class="btn btn-xs btn-accent-soft" id="btn-goto-asr-api-settings" type="button">前往配置 ASR API</button>
                </div>
              </div>
              <div class="stt-paraformer-hint is-hidden" id="ext-paraformer-hint">Paraformer 为普通话专用模型，外语或粤语请改选 Whisper 系列</div>
              <div class="stt-llm-row">
                <label class="check-label" title="提取后仅发送台词与对齐字幕纯文本给 LLM 做纠偏，不上传音频">
                  <input type="checkbox" id="opt-llm-correct" />
                  <span>提取后启用 LLM 字幕纠偏</span>
                </label>
                <div class="stt-llm-warn is-hidden" id="ext-llm-unconfigured">
                  <span>尚未配置 LLM 接口</span>
                  <button class="btn btn-xs btn-accent-soft" id="btn-goto-llm-settings" type="button">前往配置</button>
                </div>
              </div>
            </div>
            <div class="param-grid" style="margin-bottom:12px;">
              <label class="check-label"><input type="checkbox" id="opt-overlap" /><span>过滤多人重叠</span></label>
              <label class="check-label"><input type="checkbox" id="opt-singing" /><span>过滤有人唱歌</span></label>
              <label class="check-label"><input type="checkbox" id="opt-all-sent" /><span>输出全部单句</span></label>
              <label class="check-label"><input type="checkbox" id="opt-cleanup" /><span>完成后清理中间缓存</span></label>
            </div>
            <div class="param-grid">
              <div class="param-control" id="opt-thresh-wrap">
                <div class="param-control-head">
                  <span>声纹相似度阈值</span>
                  <span class="mono" id="opt-thresh-val" style="color:var(--accent);font-weight:600;">0.68</span>
                </div>
                <input class="slider" id="opt-thresh" type="range" min="0.50" max="0.90" step="0.01" value="0.68" />
              </div>
              <div class="param-control">
                <div class="param-control-head">
                  <span>导出采样率</span>
                </div>
                <select class="select select-sm mono" id="opt-sr">
                  <option value="16000">16000 Hz</option>
                  <option value="24000">24000 Hz</option>
                  <option value="32000">32000 Hz</option>
                  <option value="44100">44100 Hz</option>
                  <option value="48000">48000 Hz</option>
                </select>
                <div class="stt-paraformer-hint is-hidden" id="ext-sr-48k-hint">默认 UVR 人声分离最高输出 44.1kHz，选 48000 Hz 仅作重采样</div>
              </div>
            </div>
          </section>
        </div>

        <!-- Bottom Pinned Action Bar -->
        <div class="extract-action-bar">
          <div class="action-bar-left" id="ext-resume-wrap"></div>
          <div class="action-bar-right">
            <button class="btn btn-danger is-hidden" id="btn-cancel-job" type="button">停止任务</button>
            <button class="btn btn-primary btn-lg" id="btn-start-job" type="button">开始提取</button>
          </div>
        </div>
      </div>

      <!-- Right Live Extraction Monitor -->
      <div class="extract-monitor-pane">
        <div class="monitor-header">
          <div class="monitor-status-row">
            <div class="monitor-stage truncate" id="ext-stage-text">就绪</div>
            <div class="monitor-metrics mono">
              <span class="metric-chip">用时 <strong id="ext-elapsed">00:00</strong></span>
              <span class="metric-chip">保留 <strong id="ext-acc-count" style="color:var(--sem-correct);">0</strong></span>
              <span class="metric-chip">过滤 <strong id="ext-rej-count">0</strong></span>
              <span class="metric-chip"><strong id="ext-pct" style="color:var(--accent);">0%</strong></span>
            </div>
          </div>
          <div class="progress-track">
            <div class="progress-fill" id="ext-progress-fill"></div>
          </div>
          <div class="monitor-cta-banner is-hidden" id="ext-complete-cta">
            <div style="min-width:0;">
              <div style="font-weight:650;font-size:12.5px;" id="ext-complete-title">批次提取已完成</div>
              <div class="mono muted truncate" style="font-size:11px;" id="ext-complete-sub"></div>
            </div>
            <div class="section-actions">
              <button class="btn btn-sm btn-ghost" id="btn-open-batch-dir" type="button">打开目录</button>
              <button class="btn btn-sm btn-primary" id="btn-go-review" type="button">前往审听此批次</button>
            </div>
          </div>
        </div>

        <div class="monitor-rows-wrap">
          <div class="monitor-rows-head">
            <span>实时提取预览</span>
            <span class="mono" id="ext-rows-count">0 句</span>
          </div>
          <div class="monitor-rows-list" id="ext-rows-list">
            <div class="file-empty" style="margin-top:16px;">暂无提取结果</div>
          </div>
        </div>

        <div class="log-drawer">
          <div class="log-drawer-bar" id="ext-log-toggle">
            <span><span id="ext-log-chev">▸</span> 实时提取日志</span>
            <span class="mono muted" id="ext-log-count">0 行</span>
          </div>
          <pre class="log-output is-hidden" id="ext-log-output"></pre>
        </div>
      </div>
    </div>
  `;

  // ============================================================================
  // Helpers & Renderers
  // ============================================================================

  function _activeRole() {
    let role = state.roles.find((r) => r.id === state.activeRoleId);
    if (!role && state.roles.length > 0) {
      role = state.roles[0];
      state.activeRoleId = role.id;
    }
    return role || null;
  }

  function _updateModePill() {
    const activeRoles = state.roles.filter((r) => r.references.length > 0);
    const pill = container.querySelector("#ext-mode-pill");
    if (!pill) return;
    if (activeRoles.length === 0) {
      pill.textContent = "无参考全人物自动发现";
      pill.className = "pill pill-amber";
    } else if (activeRoles.length === 1 && !state.exportAllSpeakers) {
      pill.textContent = "单角色精准提取";
      pill.className = "pill pill-success";
    } else if (activeRoles.length === 1 && state.exportAllSpeakers) {
      pill.textContent = "目标角色 + 其余人物";
      pill.className = "pill pill-info";
    } else if (!state.exportAllSpeakers) {
      pill.textContent = `多角色并行提取 (${activeRoles.length} 角色)`;
      pill.className = "pill pill-info";
    } else {
      pill.textContent = `多角色并行 (${activeRoles.length}) + 其余人物`;
      pill.className = "pill pill-info";
    }
  }

  function renderRoles() {
    _updateModePill();
    const tabsEl = container.querySelector("#ext-role-tabs");
    const listEl = container.querySelector("#ext-ref-list");
    const chkAll = container.querySelector("#chk-export-all-spk");
    if (chkAll) chkAll.checked = state.exportAllSpeakers;

    tabsEl.innerHTML =
      state.roles
        .map((r) => {
          const active = r.id === state.activeRoleId;
          return `
            <div class="role-pill ${active ? "is-active" : ""}" data-role-id="${escapeHtml(r.id)}" title="单击切换 · 双击重命名">
              <span class="truncate" style="max-width:120px;">${escapeHtml(r.name)}</span>
              <span class="mono" style="font-size:10.5px;opacity:0.75;">(${r.references.length})</span>
              ${state.roles.length > 1 ? `<button class="role-pill-close" data-del-role="${escapeHtml(r.id)}" type="button" title="删除角色">×</button>` : ""}
            </div>
          `;
        })
        .join("") +
      `<button class="btn btn-xs btn-ghost" id="btn-add-role" type="button">+ 添加角色</button>` +
      (state.roles.length > 0 ? `<button class="btn btn-xs btn-ghost" id="btn-rename-role" type="button" title="重命名当前角色">重命名</button>` : "");

    const role = _activeRole();
    if (!role || role.references.length === 0) {
      listEl.innerHTML = `<div class="file-empty">未添加参考音频</div>`;
    } else {
      listEl.innerHTML = role.references
        .map(
          (p, i) => `
          <div class="file-row">
            <button class="mini-play-btn" type="button" data-play-path="${escapeHtml(p)}" title="试听参考音频">${ICON_PLAY_SVG}</button>
            <div class="file-row-main">
              <div class="file-name truncate" title="${escapeHtml(p)}">${escapeHtml(basename(p))}</div>
              <div class="file-path mono truncate">${escapeHtml(dirname(p))}</div>
            </div>
            <button class="row-remove" type="button" data-del-ref="${i}" title="移除">×</button>
          </div>
        `
        )
        .join("");
      _syncPlayingButtons();
    }
  }

  function renderTargets() {
    const countEl = container.querySelector("#ext-target-count");
    const listEl = container.querySelector("#ext-target-list");
    if (countEl) countEl.textContent = `${state.targets.length} 个文件`;

    if (state.targets.length === 0) {
      state.selectedTargetPath = "";
      listEl.innerHTML = `<div class="file-empty">未添加音视频文件</div>`;
      return;
    }

    if (
      state.selectedTargetPath &&
      !state.targets.some((t) => _normPathKey(t.path) === _normPathKey(state.selectedTargetPath))
    ) {
      state.selectedTargetPath = "";
    }

    listEl.innerHTML = state.targets
      .map((item, idx) => {
        const isSelected = Boolean(
          state.selectedTargetPath && _normPathKey(item.path) === _normPathKey(state.selectedTargetPath)
        );
        const tracks = Array.isArray(item.audio) ? item.audio : [];
        const multiTrack = tracks.length > 1;
        const trackSelectHtml = multiTrack
          ? `<select class="select track-select mono" data-track-idx="${idx}" title="选择要提取的音轨">
              ${tracks
                .map(
                  (t) =>
                    `<option value="${t.stream_index}" ${Number(item.selectedTrack) === Number(t.stream_index) ? "selected" : ""}>${escapeHtml(t.label || `音轨 #${t.stream_index}`)}</option>`
                )
                .join("")}
            </select>`
          : tracks.length === 1
          ? `<span class="pill mono" style="font-size:10.5px;">${escapeHtml(tracks[0].label || "单音轨")}</span>`
          : "";

        const extSubs = _allExtSubtitles(item);
        const embSubs = Array.isArray(item.subtitles) ? item.subtitles : [];
        const selectedSub = item.selectedSub || "none";
        const hasSub = selectedSub.startsWith("ext:") || selectedSub.startsWith("emb:");

        let subTitle = "当前不使用字幕";
        if (selectedSub.startsWith("ext:")) {
          subTitle = `外挂字幕: ${selectedSub.slice(4)}`;
        } else if (selectedSub.startsWith("emb:")) {
          const embIdx = Number(selectedSub.slice(4));
          const embTrack = embSubs.find((s) => Number(s.stream_index) === embIdx);
          subTitle = `内封字幕: ${embTrack ? embTrack.label || `#${embTrack.stream_index}` : selectedSub.slice(4)}`;
        }

        const subOptionsHtml = [
          ...extSubs.map(
            (sp) =>
              `<option value="ext:${escapeHtml(sp)}" ${selectedSub === `ext:${sp}` ? "selected" : ""}>字幕: ${escapeHtml(
                _formatExtSubLabel(item.path, sp)
              )}</option>`
          ),
          ...embSubs.map((s) => {
            const val = `emb:${Number(s.stream_index)}`;
            return `<option value="${val}" ${selectedSub === val ? "selected" : ""}>字幕: ${escapeHtml(
              s.label || `内封 #${s.stream_index}`
            )}</option>`;
          }),
          `<option value="none" ${selectedSub === "none" ? "selected" : ""}>字幕: 不使用</option>`,
          `<option value="__pick__">选择本地字幕文件…</option>`,
        ].join("");

        const subHtml = `<select class="select track-select sub-select mono ${hasSub ? "has-sub" : "is-none"}" data-sub-idx="${idx}" title="${escapeHtml(
          subTitle
        )}">${subOptionsHtml}</select>`;

        return `
          <div class="file-row ${isSelected ? "is-selected" : ""}" data-target-idx="${idx}">
            <div class="file-row-main">
              <div class="file-name truncate" title="${escapeHtml(item.path)}">${escapeHtml(basename(item.path))}</div>
              <div class="file-meta-row">
                ${item.probing ? `<span class="pill">探测音轨/字幕中…</span>` : `${trackSelectHtml}${subHtml}`}
              </div>
            </div>
            <button class="row-remove" type="button" data-del-target="${idx}" title="移除文件">×</button>
          </div>
        `;
      })
      .join("");
  }

  function renderNegGroups() {
    const countEl = container.querySelector("#ext-neg-count");
    const listEl = container.querySelector("#ext-neg-list");
    if (countEl) countEl.textContent = `${state.negativeGroups.length} 组`;

    if (state.negativeGroups.length === 0) {
      state.selectedNegGroupId = "";
      listEl.innerHTML = `<div class="file-empty">未添加排除人物</div>`;
      return;
    }

    if (!state.negativeGroups.some((g) => g.id === state.selectedNegGroupId)) {
      state.selectedNegGroupId = state.negativeGroups[state.negativeGroups.length - 1].id;
    }

    listEl.innerHTML = state.negativeGroups
      .map(
        (grp, gIdx) => `
        <div class="neg-group ${state.negativeGroups.length > 1 && grp.id === state.selectedNegGroupId ? "is-selected" : ""}" data-neg-group-idx="${gIdx}" data-neg-group-id="${escapeHtml(grp.id)}">
          <div class="neg-group-head">
            <span>${escapeHtml(grp.name)} (${grp.files.length} 段)</span>
            <div class="section-actions">
              <button class="btn btn-xs" type="button" data-neg-add="${gIdx}">+ 添加音频</button>
              <button class="btn btn-xs btn-ghost" type="button" data-neg-del="${gIdx}">删除组</button>
            </div>
          </div>
          ${
            grp.files.length
              ? grp.files
                  .map(
                    (fp, fIdx) => `
                <div class="file-row" style="padding:4px 7px;">
                  <button class="mini-play-btn" type="button" data-play-path="${escapeHtml(fp)}" title="试听">${ICON_PLAY_SVG}</button>
                  <div class="file-name truncate" style="flex:1;font-size:12px;" title="${escapeHtml(fp)}">${escapeHtml(basename(fp))}</div>
                  <button class="row-remove" type="button" data-neg-file-del="${gIdx}:${fIdx}">×</button>
                </div>`
                  )
                  .join("")
              : `<div class="muted" style="font-size:11.5px;">未添加参考音频</div>`
          }
        </div>
      `
      )
      .join("");
    _syncPlayingButtons();
  }

  function renderParams() {
    const useDiarize = Boolean(state.options.use_diarization);
    const useTarget = Boolean(useDiarize && state.options.use_target_extract);
    const useStt = Boolean(state.options.use_stt);
    state.options.use_diarization = useDiarize;
    state.options.use_target_extract = useTarget;
    state.options.use_stt = useStt;

    const diarizeEl = container.querySelector("#opt-diarize");
    const targetEl = container.querySelector("#opt-target-extract");
    const sttEl = container.querySelector("#opt-stt");
    if (diarizeEl) {
      diarizeEl.checked = useDiarize;
      diarizeEl.closest(".pipeline-switch")?.classList.toggle("is-on", useDiarize);
    }
    if (targetEl) {
      targetEl.checked = useTarget;
      targetEl.closest(".pipeline-switch")?.classList.toggle("is-on", useTarget);
    }
    if (sttEl) {
      sttEl.checked = useStt;
      sttEl.closest(".pipeline-switch")?.classList.toggle("is-on", useStt);
    }

    const boot = store.bootstrap || {};

    // Compact Vocal Separator subpanel (kept visible & selectable in pure transcription mode too,
    // because backend preprocesses with local separation weights when installed and skips otherwise)
    const isPureStt = !useDiarize && useStt;
    const vocalSepSubpanel = container.querySelector("#ext-vocal-sep-subpanel");
    const vocalSepModelWrap = container.querySelector("#opt-vocal-sep-model-wrap");
    const vocalSepModelSel = container.querySelector("#opt-vocal-sep-model");
    const vocalSepManageBtn = container.querySelector("#opt-vocal-sep-manage-btn");
    const vocalSepOverlapRow = container.querySelector("#opt-vocal-sep-overlap-row");
    const vocalSepOverlapSel = container.querySelector("#opt-vocal-sep-overlap");
    const customVocalSepRow = container.querySelector("#ext-custom-vocal-sep-row");
    const vocalSepPathInput = container.querySelector("#opt-vocal-sep-path");
    const pickVocalSepPathBtn = container.querySelector("#btn-pick-vocal-sep-path");
    const vocalSepConfigInput = container.querySelector("#opt-vocal-sep-config-path");
    const pickVocalSepConfigBtn = container.querySelector("#btn-pick-vocal-sep-config");
    const vocalSepHintEl = container.querySelector("#ext-vocal-sep-hint");

    const rawVocalSepModel = _normVocalSepModel(state.options.vocal_separator_model);
    const effectiveVocalSepModel =
      typeof normalizeExtractVocalSeparatorModel === "function"
        ? normalizeExtractVocalSeparatorModel(rawVocalSepModel, boot)
        : typeof resolveEffectiveVocalSeparatorModel === "function"
          ? resolveEffectiveVocalSeparatorModel(rawVocalSepModel, boot)
          : rawVocalSepModel;
    if (effectiveVocalSepModel !== rawVocalSepModel) {
      state.options.vocal_separator_model = effectiveVocalSepModel;
      localDirtyFields.delete("vocal_separator_model");
    } else {
      state.options.vocal_separator_model = effectiveVocalSepModel;
    }

    const vocalSepModels = typeof getVocalSeparatorModels === "function" ? getVocalSeparatorModels(boot) : [];
    const selectedVocalSepObj = vocalSepModels.find((m) => m.id === effectiveVocalSepModel) || null;
    const isUninstalledVocalSep = Boolean(selectedVocalSepObj && selectedVocalSepObj.ready !== true);
    const missingVocalSepMb = isUninstalledVocalSep
      ? Math.round(Number(selectedVocalSepObj.missing_mb || selectedVocalSepObj.estimate_mb || 0))
      : 0;

    const supportsOverlap =
      typeof vocalSeparatorSupportsOverlap === "function"
        ? vocalSeparatorSupportsOverlap(effectiveVocalSepModel, boot)
        : effectiveVocalSepModel !== "uvr_hp2";
    const isCustomVocalSep = effectiveVocalSepModel === "custom";
    const curOverlap = _normVocalSepOverlap(state.options.vocal_separator_overlap);
    state.options.vocal_separator_overlap = curOverlap;

    if (vocalSepSubpanel) {
      vocalSepSubpanel.classList.remove("is-hidden");
    }
    if (vocalSepModelWrap) {
      vocalSepModelWrap.style.gridColumn = supportsOverlap ? "" : "1 / -1";
    }
    if (vocalSepModelSel) {
      if (typeof renderExtractVocalSeparatorOptionsHtml === "function") {
        vocalSepModelSel.innerHTML = renderExtractVocalSeparatorOptionsHtml(effectiveVocalSepModel, boot);
      } else if (typeof renderInstalledVocalSeparatorOptionsHtml === "function") {
        vocalSepModelSel.innerHTML = renderInstalledVocalSeparatorOptionsHtml(effectiveVocalSepModel, boot);
      }
      vocalSepModelSel.value = effectiveVocalSepModel;
      vocalSepModelSel.disabled = false;
    }
    if (vocalSepManageBtn) {
      vocalSepManageBtn.disabled = false;
    }
    if (vocalSepOverlapRow) {
      vocalSepOverlapRow.classList.toggle("is-hidden", !supportsOverlap);
    }
    if (vocalSepOverlapSel) {
      vocalSepOverlapSel.value = String(curOverlap);
      vocalSepOverlapSel.disabled = !supportsOverlap;
    }
    if (customVocalSepRow) {
      customVocalSepRow.classList.toggle("is-hidden", !isCustomVocalSep);
    }
    if (vocalSepPathInput) {
      if (document.activeElement !== vocalSepPathInput) {
        vocalSepPathInput.value = String(state.options.vocal_separator_path || "");
      }
      vocalSepPathInput.disabled = !isCustomVocalSep;
    }
    if (pickVocalSepPathBtn) {
      pickVocalSepPathBtn.disabled = !isCustomVocalSep;
    }
    if (vocalSepConfigInput) {
      if (document.activeElement !== vocalSepConfigInput) {
        vocalSepConfigInput.value = String(state.options.vocal_separator_config_path || "");
      }
      vocalSepConfigInput.disabled = !isCustomVocalSep;
    }
    if (pickVocalSepConfigBtn) {
      pickVocalSepConfigBtn.disabled = !isCustomVocalSep;
    }
    if (vocalSepHintEl) {
      const sepHints = [];
      if (isPureStt) {
        sepHints.push("可选（已装时先去伴奏再识别，未装自动跳过）");
      } else if (isUninstalledVocalSep) {
        sepHints.push(
          missingVocalSepMb > 0
            ? `该模型尚未下载，点击开始提取将自动提示按需下载（约 ${missingVocalSepMb} MB）`
            : "该模型尚未下载，点击开始提取将自动提示按需下载"
        );
      }
      if (effectiveVocalSepModel === "bs_roformer_resurrection") {
        sepHints.push("BS-Roformer-Resurrection 对重 BGM 分离更干净，推理约需 1.5 GB 显存");
      } else if (effectiveVocalSepModel === "mel_band_roformer_kim") {
        sepHints.push("MelBandRoformer Kim Vocal 2 高频人声还原更自然，推理约需 1.7 GB 显存");
      } else if (isCustomVocalSep) {
        sepHints.push("支持 UVR5 4band_v2 (.pth) 及 BS/MelBand Roformer (.ckpt/.pth/.safetensors + 可选 .yaml)");
      }
      const sepHint = sepHints.join("；");
      vocalSepHintEl.textContent = sepHint;
      vocalSepHintEl.classList.toggle("is-hidden", !sepHint);
    }

    // Compact STT subpanel (hidden & disabled when STT is turned off)
    const sttSubpanel = container.querySelector("#ext-stt-subpanel");
    const asrModelSel = container.querySelector("#opt-asr-model");
    const asrManageBtn = container.querySelector("#opt-asr-manage-btn");
    const sttLangSel = container.querySelector("#opt-stt-lang");
    const customAsrRow = container.querySelector("#ext-custom-asr-row");
    const customAsrLocalRow = container.querySelector("#ext-custom-asr-local-row");
    const asrApiBar = container.querySelector("#ext-asr-api-bar");
    const asrApiPill = container.querySelector("#ext-asr-api-pill");
    const asrApiInfo = container.querySelector("#ext-asr-api-info");
    const asrApiGotoBtn = container.querySelector("#btn-goto-asr-api-settings");
    const asrEngineSel = container.querySelector("#opt-asr-engine");
    const asrPathInput = container.querySelector("#opt-asr-path");
    const pickAsrPathBtn = container.querySelector("#btn-pick-asr-path");
    const paraHintEl = container.querySelector("#ext-paraformer-hint");
    const llmCorrectChk = container.querySelector("#opt-llm-correct");
    const llmWarnEl = container.querySelector("#ext-llm-unconfigured");

    const rawAsrModel = String(state.options.asr_model ?? "").trim();
    const effectiveModel =
      typeof resolveEffectiveAsrModel === "function"
        ? resolveEffectiveAsrModel(rawAsrModel, boot)
        : rawAsrModel;
    state.options.asr_model = effectiveModel;

    const curAsrEngine =
      typeof resolveAsrEngine === "function"
        ? resolveAsrEngine(effectiveModel, state.options.asr_engine || "auto", boot)
        : state.options.asr_engine || "auto";
    state.options.asr_engine = curAsrEngine;

    if (sttSubpanel) {
      sttSubpanel.classList.toggle("is-hidden", !useStt);
    }
    if (asrModelSel && typeof renderInstalledAsrModelOptionsHtml === "function") {
      asrModelSel.innerHTML = renderInstalledAsrModelOptionsHtml(effectiveModel, boot);
      asrModelSel.value = effectiveModel;
      asrModelSel.disabled = !useStt;
    }
    if (asrManageBtn) {
      asrManageBtn.disabled = !useStt;
    }
    if (sttLangSel && typeof renderSttLanguageOptionsHtml === "function") {
      const curLang = String(state.options.stt_language || "auto").trim().toLowerCase() || "auto";
      sttLangSel.innerHTML = renderSttLanguageOptionsHtml(curLang, boot);
      sttLangSel.value = curLang;
      sttLangSel.disabled = !useStt;
    }

    const isCustomAsr = effectiveModel === "custom";
    const isApiEngine = isCustomAsr && curAsrEngine === "openai_api";
    if (customAsrRow) {
      customAsrRow.classList.toggle("is-hidden", !isCustomAsr);
    }
    if (asrEngineSel) {
      if (typeof renderCustomAsrEngineOptionsHtml === "function") {
        asrEngineSel.innerHTML = renderCustomAsrEngineOptionsHtml(curAsrEngine);
      } else if (Array.isArray(CUSTOM_ASR_ENGINES)) {
        asrEngineSel.innerHTML = CUSTOM_ASR_ENGINES.map(
          (item) => `<option value="${escapeHtml(item.value)}">${escapeHtml(item.label)}</option>`
        ).join("");
      }
      asrEngineSel.value = curAsrEngine;
      asrEngineSel.disabled = !useStt || !isCustomAsr;
    }
    if (customAsrLocalRow) {
      customAsrLocalRow.classList.toggle("is-hidden", !isCustomAsr || isApiEngine);
    }
    if (asrPathInput) {
      if (document.activeElement !== asrPathInput) {
        asrPathInput.value = String(state.options.asr_model_path || "");
      }
      asrPathInput.disabled = !useStt || !isCustomAsr || isApiEngine;
    }
    if (pickAsrPathBtn) {
      pickAsrPathBtn.disabled = !useStt || !isCustomAsr || isApiEngine;
    }
    if (asrApiBar) {
      asrApiBar.classList.toggle("is-hidden", !isApiEngine);
      if (isApiEngine) {
        const apiBaseUrl = String(store.settings.asr_api_base_url || "").trim();
        const apiModel = String(store.settings.asr_api_model || "").trim();
        const apiKeySet = Boolean(store.settings.asr_api_key_set);
        const apiReady = typeof isAsrApiConfigured === "function" ? isAsrApiConfigured(store.settings) : false;
        asrApiBar.classList.toggle("is-configured", apiReady);
        asrApiBar.classList.toggle("is-unconfigured", !apiReady);
        if (apiReady) {
          const summary = `${apiModel} · ${apiBaseUrl}`;
          if (asrApiPill) {
            asrApiPill.textContent = "已配置";
            asrApiPill.className = "pill pill-success";
          }
          if (asrApiInfo) {
            asrApiInfo.textContent = summary;
            asrApiInfo.title = summary;
            asrApiInfo.classList.add("mono");
          }
          if (asrApiGotoBtn) {
            asrApiGotoBtn.textContent = "修改配置";
            asrApiGotoBtn.className = "btn btn-xs btn-ghost";
          }
        } else {
          const missingKeyOnly = Boolean(apiBaseUrl && apiModel && !apiKeySet);
          const hint = missingKeyOnly
            ? "ASR API 尚未设置 API Key"
            : "尚未配置 ASR API（Base URL / Model / Key）";
          if (asrApiPill) {
            asrApiPill.textContent = missingKeyOnly ? "缺 Key" : "未配置";
            asrApiPill.className = "pill pill-amber";
          }
          if (asrApiInfo) {
            asrApiInfo.textContent = hint;
            asrApiInfo.title = hint;
            asrApiInfo.classList.remove("mono");
          }
          if (asrApiGotoBtn) {
            asrApiGotoBtn.textContent = "前往配置 ASR API";
            asrApiGotoBtn.className = "btn btn-xs btn-accent-soft";
          }
        }
      }
    }
    if (paraHintEl) {
      let hintText = "";
      if (effectiveModel === "funasr_paraformer" || (isCustomAsr && curAsrEngine === "funasr")) {
        hintText = "Paraformer 为普通话专用模型，外语或粤语请改选 Whisper 或 SenseVoice 系列";
      } else if (effectiveModel === "anime_whisper" || effectiveModel === "kotoba_whisper_v2") {
        hintText = "当前为日语专精模型，中文或多语种素材请改选 Whisper 通用版或 SenseVoice";
      } else if (effectiveModel === "sensevoice_small" || (isCustomAsr && curAsrEngine === "sensevoice_onnx")) {
        hintText = "SenseVoiceSmall 专精中/粤/英/日/韩 5 语种极速识别";
      } else if (effectiveModel === "whisper_turbo_vulkan" || (isCustomAsr && curAsrEngine === "whisper_vulkan")) {
        hintText = "Vulkan 加速版支持 AMD/Intel 独显与核显（无 Vulkan 驱动时自动回退 CPU）；提取页运行完整切句/提取流水线仍需 Python 运行环境";
      }
      paraHintEl.textContent = hintText;
      paraHintEl.classList.toggle("is-hidden", !hintText);
    }
    if (llmCorrectChk) {
      llmCorrectChk.checked = Boolean(state.options.use_llm_correction);
      llmCorrectChk.disabled = !useStt;
    }
    if (llmWarnEl) {
      const llmConfigured = Boolean(
        String(store.settings.llm_base_url || "").trim() &&
          String(store.settings.llm_model || "").trim() &&
          store.settings.llm_api_key_set
      );
      llmWarnEl.classList.toggle("is-hidden", !(useStt && state.options.use_llm_correction && !llmConfigured));
    }

    // Adaptive decluttering: hide role/exclusion sections without clearing in-memory lists
    container.querySelector("#sec-roles")?.classList.toggle("is-hidden", !useTarget);
    container.querySelector("#sec-neg")?.classList.toggle("is-hidden", !useTarget);

    container.querySelector("#opt-overlap").checked = Boolean(state.options.use_overlap_detector);
    container.querySelector("#opt-singing").checked = Boolean(state.options.use_singing_detector);

    const allSentEl = container.querySelector("#opt-all-sent");
    allSentEl.checked = Boolean(state.options.export_all_sentences);
    allSentEl.disabled = !useTarget;
    allSentEl.closest(".check-label")?.classList.toggle("is-disabled", !useTarget);

    container.querySelector("#opt-cleanup").checked = Boolean(state.options.cleanup_work);
    const thr = Number(state.options.speaker_threshold || 0.68);
    const threshEl = container.querySelector("#opt-thresh");
    threshEl.value = thr.toFixed(2);
    threshEl.disabled = !useDiarize;
    container.querySelector("#opt-thresh-wrap")?.classList.toggle("is-disabled", !useDiarize);
    container.querySelector("#opt-thresh-val").textContent = thr.toFixed(2);
    container.querySelector("#opt-sr").value = String(state.options.export_sample_rate || 16000);
    _syncSampleRateHint();

    const hintEl = container.querySelector("#ext-pipeline-hint");
    if (hintEl) {
      if (!useDiarize && !useStt) {
        hintEl.textContent = "仅人声分离与切句";
        hintEl.className = "pill";
      } else if (!useDiarize && useStt) {
        hintEl.textContent = "纯转写（可选去伴奏）";
        hintEl.className = "pill pill-info";
      } else if (useDiarize && !useTarget) {
        hintEl.textContent = useStt ? "全人物声纹切分" : "全人物声纹切分（无台词）";
        hintEl.className = "pill pill-amber";
      } else if (!useStt) {
        hintEl.textContent = "定向提取（无台词）";
        hintEl.className = "pill";
      } else {
        hintEl.textContent = "";
        hintEl.className = "pill is-hidden";
      }
    }
  }

  function _syncSampleRateHint() {
    const hintEl = container.querySelector("#ext-sr-48k-hint");
    if (!hintEl) return;
    hintEl.classList.toggle("is-hidden", Number(state.options.export_sample_rate) !== 48000);
  }

  function renderJobMonitor() {
    const running = state.job.running;
    const pct = Math.max(0, Math.min(100, Math.round((Number(state.job.progress) || 0) * 100)));
    container.querySelector("#ext-stage-text").textContent = state.job.message || "就绪";
    container.querySelector("#ext-pct").textContent = `${pct}%`;
    container.querySelector("#ext-progress-fill").style.width = `${pct}%`;
    container.querySelector("#ext-acc-count").textContent = String(state.job.acceptedCount || state.job.rows.length || 0);
    container.querySelector("#ext-rej-count").textContent = String(state.job.rejectedCount || 0);

    const btnStart = container.querySelector("#btn-start-job");
    const btnCancel = container.querySelector("#btn-cancel-job");
    btnStart.disabled = running;
    btnStart.textContent = running ? "提取运行中…" : "开始提取";
    btnCancel.classList.toggle("is-hidden", !running);

    // Complete / batch review CTA
    const cta = container.querySelector("#ext-complete-cta");
    if (!running && state.job.lastBatchId) {
      cta.classList.remove("is-hidden");
      container.querySelector("#ext-complete-title").textContent = `批次 ${state.job.lastBatchId} 已完成（保留 ${state.job.acceptedCount || state.job.rows.length} 句）`;
      container.querySelector("#ext-complete-sub").textContent = state.job.lastOutputDir || state.job.lastBatchId;
    } else {
      cta.classList.add("is-hidden");
    }

    // Resume incomplete batches button
    const resumeWrap = container.querySelector("#ext-resume-wrap");
    if (!running && state.job.incomplete.length > 0) {
      const top = state.job.incomplete[0];
      resumeWrap.innerHTML = `
        <button class="btn btn-sm btn-accent-soft" id="btn-resume-batch" type="button" title="从断点继续未完成批次">
          继续未完成批次 (${state.job.incomplete.length})
        </button>
        <span class="mono muted truncate" style="font-size:11px;max-width:170px;">${escapeHtml(top.name)} · ${top.completed}/${top.total}</span>
      `;
    } else {
      resumeWrap.innerHTML = "";
    }

    _syncElapsedTimer();
  }

  function renderJobRows() {
    const rows = state.job.rows || [];
    container.querySelector("#ext-rows-count").textContent = `${rows.length} 句`;
    const listEl = container.querySelector("#ext-rows-list");
    if (rows.length === 0) {
      listEl.innerHTML = `<div class="file-empty" style="margin-top:16px;">${
        state.job.running ? "正在提取…" : "暂无提取结果"
      }</div>`;
      return;
    }
    // Render latest 250 rows in reverse or chronological (cap DOM for smoothness if huge)
    const display = rows.length > 300 ? rows.slice(-300) : rows;
    const prefixNote =
      rows.length > 300
        ? `<div class="muted" style="font-size:11px;padding:4px 8px;">已提取 ${rows.length} 句，此处展示最近 300 句；完整列表请在「试听与导出」查看。</div>`
        : "";

    listEl.innerHTML =
      prefixNote +
      display
        .map((row) => {
          const spk = row.speaker_label || row.target || "target";
          const dur = row.duration != null ? `${Number(row.duration).toFixed(2)}s` : "—";
          const score = row.speaker_score != null ? Number(row.speaker_score).toFixed(2) : "—";
          const audioFile = row.audio_file || "";
          return `
            <div class="extract-row-item">
              <button class="mini-play-btn" type="button" ${audioFile ? `data-play-path="${escapeHtml(audioFile)}"` : "disabled"} title="试听此句">${ICON_PLAY_SVG}</button>
              <span class="extract-row-spk truncate" title="${escapeHtml(spk)}">${escapeHtml(spk)}</span>
              <span class="extract-row-text truncate" title="${escapeHtml(row.text || "")}">${escapeHtml(row.text || "(无识别文本)")}</span>
              <span class="mono muted" style="text-align:right;">${dur}</span>
              <span class="mono muted" style="text-align:right;" title="声纹相似度">${score}</span>
            </div>
          `;
        })
        .join("");
    _syncPlayingButtons();
    listEl.scrollTop = listEl.scrollHeight;
  }

  function renderLogs() {
    const countEl = container.querySelector("#ext-log-count");
    const pre = container.querySelector("#ext-log-output");
    countEl.textContent = `${state.job.logs.length} 行`;
    pre.classList.toggle("is-hidden", !state.logOpen);
    container.querySelector("#ext-log-chev").textContent = state.logOpen ? "▾" : "▸";
    if (state.logOpen) {
      pre.textContent = state.job.logs.slice(-600).join("\n");
      pre.scrollTop = pre.scrollHeight;
    }
  }

  // ============================================================================
  // Media Probing & Reference Adding
  // ============================================================================

  function addReferences(paths, { notifyEmpty = false, roleId = null } = {}) {
    const clean = (paths || []).map((p) => String(p || "").trim()).filter(Boolean);
    if (!clean.length) return 0;
    let role = roleId ? state.roles.find((r) => r.id === roleId) || null : _activeRole();
    if (roleId && !role) return 0;
    if (!role) {
      role = { id: `role_${roleSeq++}`, name: "角色 1", references: [] };
      state.roles.push(role);
      state.activeRoleId = role.id;
    }
    const existing = new Set(role.references.map((p) => _normPathKey(p)));
    let added = 0;
    for (const p of clean) {
      const key = _normPathKey(p);
      if (!existing.has(key)) {
        role.references.push(p);
        existing.add(key);
        added++;
      }
    }
    renderRoles();
    if (added > 0) {
      toast.success(`已向「${role.name}」添加 ${added} 段参考音频`);
    } else if (notifyEmpty) {
      toast.info(`所选参考音频已在「${role.name}」列表中`);
    }
    return added;
  }

  function _openNegDrawer() {
    if (state.negDrawerOpen) return;
    state.negDrawerOpen = true;
    const toggleBtn = container.querySelector("#btn-toggle-neg");
    const negBody = container.querySelector("#ext-neg-body");
    if (toggleBtn) toggleBtn.setAttribute("aria-expanded", "true");
    if (negBody) negBody.classList.remove("is-hidden");
  }

  function _importRoleFolder(folderName, audioFiles, { allowReuseActiveDefault = true, silent = false } = {}) {
    const cleanFiles = (audioFiles || []).map((p) => String(p || "").trim()).filter(Boolean);
    if (!cleanFiles.length) return { role: null, added: 0 };

    const cleanName = String(folderName || "").trim();
    let role = cleanName
      ? state.roles.find((r) => r.name.trim().toLowerCase() === cleanName.toLowerCase())
      : null;

    if (!role && allowReuseActiveDefault) {
      const active = _activeRole();
      if (active && active.references.length === 0 && /^角色\s*\d+$/.test(active.name)) {
        if (cleanName) active.name = cleanName;
        role = active;
      }
    }

    if (!role) {
      role = {
        id: `role_${roleSeq++}`,
        name: cleanName || `角色 ${state.roles.length + 1}`,
        references: [],
      };
      state.roles.push(role);
    }

    state.activeRoleId = role.id;
    const existing = new Set(role.references.map((p) => _normPathKey(p)));
    let added = 0;
    for (const p of cleanFiles) {
      const key = _normPathKey(p);
      if (!existing.has(key)) {
        role.references.push(p);
        existing.add(key);
        added++;
      }
    }
    renderRoles();
    if (!silent) {
      if (added > 0) {
        toast.success(`已向「${role.name}」添加 ${added} 段参考音频`);
      } else {
        toast.info(`所选参考音频已在「${role.name}」列表中`);
      }
    }
    return { role, added };
  }

  function _importExclusionFolder(groupName, audioFiles, { silent = false } = {}) {
    const cleanFiles = (audioFiles || []).map((p) => String(p || "").trim()).filter(Boolean);
    if (!cleanFiles.length) return { group: null, added: 0 };

    _openNegDrawer();

    const cleanName = String(groupName || "").trim() || `排除人物 ${state.negativeGroups.length + 1}`;
    let grp = state.negativeGroups.find((g) => g.name.trim().toLowerCase() === cleanName.toLowerCase());
    if (!grp) {
      grp = { id: `neg_${negSeq++}`, name: cleanName, files: [] };
      state.negativeGroups.push(grp);
    }
    state.selectedNegGroupId = grp.id;

    const seen = new Set(grp.files.map((p) => _normPathKey(p)));
    let added = 0;
    for (const p of cleanFiles) {
      const key = _normPathKey(p);
      if (!seen.has(key)) {
        grp.files.push(p);
        seen.add(key);
        added++;
      }
    }
    renderNegGroups();
    if (!silent) {
      if (added > 0) {
        toast.success(`已向「${grp.name}」添加 ${added} 段排除参考音频`);
      } else {
        toast.info(`所选音频已在「${grp.name}」列表中`);
      }
    }
    return { group: grp, added };
  }

  function _selectedNegGroup() {
    if (!state.negativeGroups.length) return null;
    return (
      state.negativeGroups.find((g) => g.id === state.selectedNegGroupId) ||
      state.negativeGroups[state.negativeGroups.length - 1]
    );
  }

  function addExclusionFiles(paths, groupIdx = null) {
    const clean = (paths || []).map((p) => String(p || "").trim()).filter(Boolean);
    if (!clean.length) return 0;

    _openNegDrawer();

    let grp = Number.isInteger(groupIdx) ? state.negativeGroups[groupIdx] : null;
    if (!grp) grp = _selectedNegGroup();
    if (!grp) {
      grp = { id: `neg_${negSeq++}`, name: `排除人物 ${state.negativeGroups.length + 1}`, files: [] };
      state.negativeGroups.push(grp);
    }
    state.selectedNegGroupId = grp.id;

    const seen = new Set(grp.files.map((p) => _normPathKey(p)));
    let added = 0;
    for (const p of clean) {
      const key = _normPathKey(p);
      if (!seen.has(key)) {
        grp.files.push(p);
        seen.add(key);
        added++;
      }
    }
    renderNegGroups();
    if (added > 0) {
      toast.success(`已向「${grp.name}」添加 ${added} 段排除参考音频`);
    } else {
      toast.info(`所选音频已在「${grp.name}」列表中`);
    }
    return added;
  }

  async function addTargets(paths, { notify = false } = {}) {
    const clean = (paths || []).map((p) => String(p || "").trim()).filter(Boolean);
    if (!clean.length) return 0;
    const existing = new Set(state.targets.map((t) => _normPathKey(t.path)));
    const fresh = [];
    for (const p of clean) {
      const key = _normPathKey(p);
      if (!existing.has(key)) {
        const entry = {
          path: p,
          probing: true,
          audio: [],
          defaultTrack: null,
          selectedTrack: null,
          subtitles: [],
          defaultSubtitleTrack: null,
          subtitleCandidates: [],
          customSubtitles: [],
          selectedSub: null,
        };
        state.targets.push(entry);
        fresh.push(entry);
        existing.add(key);
      }
    }
    if (!fresh.length) {
      if (notify) toast.info("拖入的音视频文件已在待提取列表中");
      return 0;
    }
    renderTargets();
    if (notify) {
      toast.success(`已添加 ${fresh.length} 个待提取音视频，正在探测音轨…`);
    }

    // Non-blocking async probe in chunks of 8
    for (let i = 0; i < fresh.length; i += 8) {
      const chunk = fresh.slice(i, i + 8);
      try {
        const probed = await api.post("/api/media/probe", { paths: chunk.map((c) => c.path) });
        const probedList = Array.isArray(probed) ? probed : [];
        const byPath = new Map(
          probedList.filter((item) => item && item.path).map((item) => [_normPathKey(item.path), item])
        );
        for (let j = 0; j < chunk.length; j++) {
          const entry = chunk[j];
          const normEntry = _normPathKey(entry.path);
          const indexedInfo = probedList.length === chunk.length ? probedList[j] : null;
          const info = byPath.get(normEntry) || indexedInfo || null;
          entry.probing = false;
          if (info) {
            entry.path = info.path || entry.path;
            entry.audio = Array.isArray(info.audio) ? info.audio : [];
            entry.defaultTrack = info.default_audio_track;
            entry.selectedTrack = info.default_audio_track;
            entry.subtitles = (Array.isArray(info.subtitles) ? info.subtitles : []).filter((s) => s && s.is_text !== false);
            entry.defaultSubtitleTrack = info.default_subtitle_track ?? null;
            const cands = (
              Array.isArray(info.subtitle_candidates) && info.subtitle_candidates.length
                ? info.subtitle_candidates
                : info.subtitle
                ? [info.subtitle]
                : []
            )
              .map((x) => String(x || "").trim())
              .filter(Boolean);
            entry.subtitleCandidates = cands;
            if (entry.selectedSub === null) {
              if (entry.subtitleCandidates.length > 0) {
                entry.selectedSub = `ext:${entry.subtitleCandidates[0]}`;
              } else if (
                entry.defaultSubtitleTrack !== null &&
                entry.defaultSubtitleTrack !== undefined &&
                entry.subtitles.some((s) => Number(s.stream_index) === Number(entry.defaultSubtitleTrack))
              ) {
                entry.selectedSub = `emb:${Number(entry.defaultSubtitleTrack)}`;
              } else if (entry.subtitles.length > 0) {
                entry.selectedSub = `emb:${Number(entry.subtitles[0].stream_index)}`;
              } else {
                entry.selectedSub = "none";
              }
            } else if (entry.selectedSub.startsWith("ext:")) {
              const curExtKey = _normPathKey(entry.selectedSub.slice(4));
              const canonical = cands.find((p) => _normPathKey(p) === curExtKey);
              if (canonical) entry.selectedSub = `ext:${canonical}`;
            }
          } else if (entry.selectedSub === null) {
            entry.selectedSub = "none";
          }
        }
      } catch (err) {
        for (const entry of chunk) {
          entry.probing = false;
          if (entry.selectedSub === null) entry.selectedSub = "none";
        }
        toast.warn(`部分媒体探测失败：${err.message}`);
      }
      renderTargets();
    }
    return fresh.length;
  }

  // ============================================================================
  // Native OS File Drag-and-Drop Handling
  // ============================================================================

  const DROP_AUDIO_RE = /\.(wav|mp3|flac|m4a|aac|ogg|wma|opus)$/i;
  const DROP_VIDEO_RE = /\.(mp4|mkv|avi|mov|webm|m4v)$/i;
  const DROP_SUBTITLE_RE = /\.(ass|ssa|srt|vtt)$/i;

  function _rawFileStem(pathStr) {
    const name = basename(pathStr);
    const dot = name.lastIndexOf(".");
    return dot > 0 ? name.slice(0, dot) : name;
  }

  function _fileStem(pathStr) {
    return _rawFileStem(pathStr).toLowerCase();
  }

  function _formatExtSubLabel(mediaPath, subPath) {
    const mediaStem = _rawFileStem(mediaPath);
    const subName = basename(subPath);
    const dot = subName.lastIndexOf(".");
    const subExt = dot >= 0 ? subName.slice(dot) : "";
    const subStem = dot > 0 ? subName.slice(0, dot) : subName;

    if (mediaStem && subStem.toLowerCase() === mediaStem.toLowerCase()) {
      return `外挂 · 同名 ${subExt || ".sub"}`;
    }
    if (mediaStem && subStem.toLowerCase().startsWith(`${mediaStem.toLowerCase()}.`)) {
      const suffix = subName.slice(mediaStem.length + 1);
      return `外挂 · ${suffix}`;
    }
    return `外挂 · ${subName}`;
  }

  function _allExtSubtitles(item) {
    const merged = [];
    const seen = new Set();
    for (const list of [item?.subtitleCandidates, item?.customSubtitles]) {
      if (!Array.isArray(list)) continue;
      for (const raw of list) {
        const p = String(raw || "").trim();
        if (!p) continue;
        const key = _normPathKey(p);
        if (!seen.has(key)) {
          seen.add(key);
          merged.push(p);
        }
      }
    }
    return merged;
  }

  function _bindExternalSubtitle(target, subPath) {
    const cleanPath = String(subPath || "").trim();
    if (!target || !cleanPath) return;
    const key = _normPathKey(cleanPath);
    const existing = _allExtSubtitles(target).find((p) => _normPathKey(p) === key);
    if (existing) {
      target.selectedSub = `ext:${existing}`;
    } else {
      if (!Array.isArray(target.customSubtitles)) target.customSubtitles = [];
      target.customSubtitles.push(cleanPath);
      target.selectedSub = `ext:${cleanPath}`;
    }
  }

  function _stemMatchesTarget(subStem, target) {
    const tStem = _fileStem(target?.path || "");
    return Boolean(tStem && (tStem === subStem || subStem.startsWith(`${tStem}.`)));
  }

  function _findStemTarget(candidates, subStem) {
    const exact = candidates.find((t) => _fileStem(t.path) === subStem);
    if (exact) return exact;
    let bestPrefixTarget = null;
    let bestPrefixLen = -1;
    for (const t of candidates) {
      const tStem = _fileStem(t.path);
      if (tStem && subStem.startsWith(`${tStem}.`) && tStem.length > bestPrefixLen) {
        bestPrefixTarget = t;
        bestPrefixLen = tStem.length;
      }
    }
    return bestPrefixTarget;
  }

  function _findTargetForSubtitle(subPath, allowFallback, dropContext, { preferExplicitRow = false, isMultiSub = false } = {}) {
    const subStem = _fileStem(subPath);
    const hasExplicitTargetObj = Boolean(
      dropContext?.explicitTarget && state.targets.includes(dropContext.explicitTarget)
    );
    const explicitRow = preferExplicitRow
      ? hasExplicitTargetObj
        ? dropContext.explicitTarget
        : !dropContext?.explicitTargetDeleted &&
          Number.isInteger(dropContext?.targetIdx) &&
          state.targets[dropContext.targetIdx]
        ? state.targets[dropContext.targetIdx]
        : null
      : null;

    // 0. Explicitly dropped onto a specific media row: bind directly to that row first
    if (explicitRow) {
      if (!isMultiSub || _stemMatchesTarget(subStem, explicitRow)) {
        return explicitRow;
      }
    }

    // 1. Prefer same-directory stem match before global stem scan
    const subDirKey = _normPathKey(dirname(subPath));
    if (subDirKey) {
      const sameDirTargets = state.targets.filter((t) => _normPathKey(dirname(t.path)) === subDirKey);
      const sameDirHit = _findStemTarget(sameDirTargets, subStem);
      if (sameDirHit) return sameDirHit;
    }

    // 2. Global exact / language-suffix stem match
    const globalHit = _findStemTarget(state.targets, subStem);
    if (globalHit) return globalHit;

    if (!allowFallback || dropContext?.explicitTargetDeleted) return null;

    // 3. Fallback: dropped row, selected row, or single target
    if (explicitRow) return explicitRow;
    if (
      !dropContext?.explicitTargetDeleted &&
      Number.isInteger(dropContext?.targetIdx) &&
      state.targets[dropContext.targetIdx]
    ) {
      return state.targets[dropContext.targetIdx];
    }
    if (state.selectedTargetPath) {
      const selKey = _normPathKey(state.selectedTargetPath);
      const sel = state.targets.find((t) => _normPathKey(t.path) === selKey);
      if (sel) return sel;
    }
    if (state.targets.length === 1) {
      return state.targets[0];
    }
    return null;
  }

  function _bindDroppedSubtitles(subtitleFiles, dropContext, { hasDroppedMedia = false } = {}) {
    if (!subtitleFiles.length) return;
    if (dropContext?.explicitTargetDeleted) {
      toast.info("原拖拽目标素材已删除，已放弃绑定该字幕");
      return;
    }
    const bound = [];
    const unbound = [];
    const preferExplicitRow =
      !hasDroppedMedia &&
      (Boolean(dropContext?.explicitTarget && state.targets.includes(dropContext.explicitTarget)) ||
        Number.isInteger(dropContext?.targetIdx));
    const allowFallback = subtitleFiles.length === 1 || preferExplicitRow;
    const isMultiSub = subtitleFiles.length > 1;

    for (const subPath of subtitleFiles) {
      const target = _findTargetForSubtitle(subPath, allowFallback, dropContext, {
        preferExplicitRow,
        isMultiSub,
      });
      if (target) {
        _bindExternalSubtitle(target, subPath);
        bound.push({ target, subPath });
      } else {
        unbound.push(subPath);
      }
    }

    if (bound.length > 0) {
      renderTargets();
      if (bound.length === 1) {
        toast.success(`已将字幕「${basename(bound[0].subPath)}」绑定到「${basename(bound[0].target.path)}」`);
      } else {
        toast.success(`已自动绑定 ${bound.length} 个外挂字幕文件`);
      }
    }

    if (unbound.length > 0) {
      if (state.targets.length === 0) {
        toast.warn("请先添加待提取音视频，再拖入字幕文件进行绑定");
      } else {
        toast.warn(`${unbound.length} 个字幕未匹配到同名音视频（可点选目标行或直接拖到对应文件行上绑定）`);
      }
    }
  }

  function getDropHint(dropContext = {}) {
    if (dropContext.zone === "references") {
      const role = _activeRole();
      return `松开鼠标添加到「${role ? role.name : "当前角色"}」参考音频`;
    }
    if (dropContext.zone === "exclusions") {
      const grp =
        (Number.isInteger(dropContext.negGroupIdx) ? state.negativeGroups[dropContext.negGroupIdx] : null) ||
        _selectedNegGroup();
      return grp ? `松开鼠标添加到「${grp.name}」排除参考` : "松开鼠标新建排除人物并添加参考音频";
    }
    if (Number.isInteger(dropContext.targetIdx) && state.targets[dropContext.targetIdx]) {
      return `松开鼠标添加音视频，或将字幕绑定到「${basename(state.targets[dropContext.targetIdx].path)}」`;
    }
    return "松开鼠标添加到「待提取音视频」（字幕自动按同名绑定）";
  }

  async function handleNativeDrop(paths, dropContext = {}) {
    try {
      const seenInBatch = new Set();
      const clean = [];
      for (const raw of paths || []) {
        const p = String(raw || "").trim();
        if (!p) continue;
        const key = _normPathKey(p);
        if (!seenInBatch.has(key)) {
          seenInBatch.add(key);
          clean.push(p);
        }
      }
      if (!clean.length) return;

      const zone = dropContext?.zone || null;
      const capturedRoleId = zone === "references" ? _activeRole()?.id || null : null;
      const capturedNegGroup =
        zone === "exclusions" && Number.isInteger(dropContext?.negGroupIdx)
          ? state.negativeGroups[dropContext.negGroupIdx] || null
          : null;
      const hadExplicitTargetIdx = Number.isInteger(dropContext?.targetIdx);
      const capturedTargetObj =
        hadExplicitTargetIdx && state.targets[dropContext.targetIdx]
          ? state.targets[dropContext.targetIdx]
          : null;
      const capturedTargetPathKey = capturedTargetObj ? _normPathKey(capturedTargetObj.path) : "";

      const resolveDropContextAfterAwait = () => {
        if (!hadExplicitTargetIdx) return dropContext;
        if (!capturedTargetObj) {
          return { ...dropContext, targetIdx: null, explicitTarget: null, explicitTargetDeleted: true };
        }
        const liveTarget =
          (state.targets.includes(capturedTargetObj) ? capturedTargetObj : null) ||
          (capturedTargetPathKey
            ? state.targets.find((t) => _normPathKey(t.path) === capturedTargetPathKey) || null
            : null);
        if (!liveTarget) {
          return { ...dropContext, targetIdx: null, explicitTarget: null, explicitTargetDeleted: true };
        }
        return {
          ...dropContext,
          targetIdx: state.targets.indexOf(liveTarget),
          explicitTarget: liveTarget,
          explicitTargetDeleted: false,
        };
      };

      const hasNonStandardPath = clean.some(
        (p) => !DROP_AUDIO_RE.test(p) && !DROP_VIDEO_RE.test(p) && !DROP_SUBTITLE_RE.test(p)
      );

      if (hasNonStandardPath) {
        const res = await api.post("/api/media/expand-paths", { paths: clean });
        const liveDropContext = resolveDropContextAfterAwait();
        const items = Array.isArray(res?.items) ? res.items : [];
        const dirAudioItems = [];
        const looseAudio = [];
        const allAudio = [];
        const allVideos = [];
        const allSubtitles = [];
        let emptyDirCount = 0;
        let unsupportedFileCount = 0;

        for (const item of items) {
          const aFiles = Array.isArray(item.audio_files) ? item.audio_files : [];
          const vFiles = Array.isArray(item.video_files) ? item.video_files : [];
          const sFiles = Array.isArray(item.subtitle_files) ? item.subtitle_files : [];
          allAudio.push(...aFiles);
          allVideos.push(...vFiles);
          allSubtitles.push(...sFiles);
          if (item.is_dir) {
            if (aFiles.length > 0) {
              dirAudioItems.push(item);
            } else if (vFiles.length === 0 && sFiles.length === 0) {
              emptyDirCount++;
            }
          } else if (aFiles.length > 0) {
            looseAudio.push(...aFiles);
          } else if (vFiles.length === 0 && sFiles.length === 0) {
            unsupportedFileCount++;
          }
        }

        if (zone === "references") {
          let handledAny = false;
          if (dirAudioItems.length > 0) {
            handledAny = true;
            let totalAdded = 0;
            const multiDir = dirAudioItems.length > 1;
            for (let i = 0; i < dirAudioItems.length; i++) {
              const item = dirAudioItems[i];
              const { added } = _importRoleFolder(item.name, item.audio_files, {
                allowReuseActiveDefault: i === 0,
                silent: multiDir,
              });
              totalAdded += added;
            }
            if (multiDir) {
              if (totalAdded > 0) {
                toast.success(`已导入 ${dirAudioItems.length} 个角色文件夹，共 ${totalAdded} 段参考音频`);
              } else {
                toast.info("所拖入的角色参考音频已在列表中");
              }
            }
          }
          if (looseAudio.length > 0) {
            handledAny = true;
            if (capturedRoleId && !state.roles.some((r) => r.id === capturedRoleId)) {
              toast.info("原目标角色已被删除，已取消导入参考音频");
            } else {
              addReferences(looseAudio, { notifyEmpty: dirAudioItems.length === 0, roleId: capturedRoleId });
            }
          }
          if (allVideos.length > 0) {
            handledAny = true;
            addTargets(allVideos, { notify: true });
          }
          if (allSubtitles.length > 0) {
            handledAny = true;
            _bindDroppedSubtitles(allSubtitles, liveDropContext, { hasDroppedMedia: allVideos.length > 0 });
          }
          if (!handledAny) {
            if (emptyDirCount > 0) {
              toast.warn("所选文件夹内没有可用的参考音频");
            } else if (unsupportedFileCount > 0) {
              toast.warn("不支持拖入的文件格式（支持音视频及 .ass/.ssa/.srt/.vtt 字幕）");
            }
          } else if (unsupportedFileCount > 0) {
            toast.warn(`已忽略 ${unsupportedFileCount} 个不支持格式的文件`);
          }
          return;
        }

        if (zone === "exclusions") {
          let handledAny = false;
          if (dirAudioItems.length > 0) {
            handledAny = true;
            let totalAdded = 0;
            const multiDir = dirAudioItems.length > 1;
            for (const item of dirAudioItems) {
              const { added } = _importExclusionFolder(item.name, item.audio_files, { silent: multiDir });
              totalAdded += added;
            }
            if (multiDir) {
              if (totalAdded > 0) {
                toast.success(`已导入 ${dirAudioItems.length} 个排除人物文件夹，共 ${totalAdded} 段音频`);
              } else {
                toast.info("所拖入的排除参考音频已在列表中");
              }
            }
          }
          if (looseAudio.length > 0) {
            handledAny = true;
            const liveNegIdx = capturedNegGroup
              ? state.negativeGroups.indexOf(capturedNegGroup)
              : null;
            if (capturedNegGroup && liveNegIdx < 0) {
              toast.info("原排除人物已被删除，已取消导入参考音频");
            } else {
              addExclusionFiles(looseAudio, liveNegIdx);
            }
          }
          if (allVideos.length > 0) {
            handledAny = true;
            addTargets(allVideos, { notify: true });
          }
          if (allSubtitles.length > 0) {
            handledAny = true;
            _bindDroppedSubtitles(allSubtitles, liveDropContext, { hasDroppedMedia: allVideos.length > 0 });
          }
          if (!handledAny) {
            if (emptyDirCount > 0) {
              toast.warn("所选文件夹内没有可用的参考音频");
            } else if (unsupportedFileCount > 0) {
              toast.warn("不支持拖入的文件格式（支持音视频及 .ass/.ssa/.srt/.vtt 字幕）");
            }
          } else if (unsupportedFileCount > 0) {
            toast.warn(`已忽略 ${unsupportedFileCount} 个不支持格式的文件`);
          }
          return;
        }

        // Default / targets drop zone
        const mediaFiles = [...allAudio, ...allVideos];
        if (mediaFiles.length > 0) {
          addTargets(mediaFiles, { notify: true });
        }
        if (allSubtitles.length > 0) {
          _bindDroppedSubtitles(allSubtitles, liveDropContext, { hasDroppedMedia: mediaFiles.length > 0 });
        }
        if (mediaFiles.length === 0 && allSubtitles.length === 0) {
          if (emptyDirCount > 0) {
            toast.warn("所拖入的文件夹中没有支持的音视频或字幕文件");
          } else if (unsupportedFileCount > 0) {
            toast.warn("不支持拖入的文件格式（支持音视频及 .ass/.ssa/.srt/.vtt 字幕）");
          }
        } else if (unsupportedFileCount > 0) {
          toast.warn(`已忽略 ${unsupportedFileCount} 个不支持格式的文件`);
        }
        return;
      }

      const subtitleFiles = [];
      const audioFiles = [];
      const videoFiles = [];

      for (const p of clean) {
        if (DROP_SUBTITLE_RE.test(p)) {
          subtitleFiles.push(p);
        } else if (DROP_AUDIO_RE.test(p)) {
          audioFiles.push(p);
        } else if (DROP_VIDEO_RE.test(p)) {
          videoFiles.push(p);
        }
      }

      if (zone === "references" && audioFiles.length > 0) {
        addReferences(audioFiles, { notifyEmpty: true });
        if (videoFiles.length > 0) addTargets(videoFiles, { notify: true });
      } else if (zone === "exclusions" && audioFiles.length > 0) {
        addExclusionFiles(audioFiles, dropContext?.negGroupIdx ?? null);
        if (videoFiles.length > 0) addTargets(videoFiles, { notify: true });
      } else {
        const mediaFiles = [...audioFiles, ...videoFiles];
        if (mediaFiles.length > 0) {
          addTargets(mediaFiles, { notify: true });
        }
      }

      if (subtitleFiles.length > 0) {
        const droppedTargets =
          zone === "references" || zone === "exclusions"
            ? videoFiles.length > 0
            : audioFiles.length > 0 || videoFiles.length > 0;
        _bindDroppedSubtitles(subtitleFiles, dropContext, { hasDroppedMedia: droppedTargets });
      }
    } catch (err) {
      toast.error(`导入拖入内容失败：${err.message}`);
    }
  }

  // ============================================================================
  // Start / Resume / Cancel Job
  // ============================================================================

  async function startJob(resumeBatchName = null) {
    if (state.job.running || startingJob) return;
    let payload = {};
    if (resumeBatchName) {
      payload = { resume_batch_dir: resumeBatchName };
    } else {
      if (!state.targets.length) {
        toast.warn("请至少添加一个待提取的音频或视频文件");
        return;
      }
      const useDiarize = Boolean(state.options.use_diarization);
      const useTarget = Boolean(useDiarize && state.options.use_target_extract);
      const useStt = Boolean(state.options.use_stt);
      const isPureStt = !useDiarize && useStt;
      const selectedVocalSepModel =
        typeof normalizeExtractVocalSeparatorModel === "function"
          ? normalizeExtractVocalSeparatorModel(state.options.vocal_separator_model, store.bootstrap)
          : _normVocalSepModel(state.options.vocal_separator_model);
      const isCustomVocalSep = selectedVocalSepModel === "custom";
      const selectedVocalSepPath = isCustomVocalSep ? String(state.options.vocal_separator_path || "").trim() : "";
      const selectedVocalSepConfigPath = isCustomVocalSep
        ? String(state.options.vocal_separator_config_path || "").trim()
        : "";
      const selectedVocalSepOverlap = _normVocalSepOverlap(state.options.vocal_separator_overlap);

      if (isCustomVocalSep && !selectedVocalSepPath) {
        toast.warn(
          isPureStt
            ? "已选择自定义人声分离模型，请先填写或选择本地权重文件，或切换回内置预设"
            : "已选择自定义人声分离模型，请先填写或选择本地权重文件"
        );
        container.querySelector("#opt-vocal-sep-path")?.focus();
        return;
      }

      const selectedAsrModel = String(state.options.asr_model ?? "").trim();
      const resolvedAsrEngine =
        typeof resolveAsrEngine === "function"
          ? resolveAsrEngine(selectedAsrModel, state.options.asr_engine || "auto", store.bootstrap)
          : state.options.asr_engine || "auto";
      const isCustomAsr = selectedAsrModel === "custom";
      const isOpenAiApiAsr = isCustomAsr && resolvedAsrEngine === "openai_api";
      const selectedAsrPath =
        isCustomAsr && !isOpenAiApiAsr ? String(state.options.asr_model_path || "").trim() : "";

      if (useStt && isCustomAsr) {
        if (isOpenAiApiAsr) {
          const apiReady = typeof isAsrApiConfigured === "function" ? isAsrApiConfigured(store.settings) : false;
          if (!apiReady) {
            const goSettings = await modal.confirm({
              title: "尚未配置 ASR API 接口",
              message:
                "当前已选择「OpenAI 兼容 ASR API」，但尚未在设置页完成 Base URL、Model 或 API Key 配置。\n是否立即前往设置页进行配置？",
              confirmText: "前往配置 ASR API",
              cancelText: "取消",
            });
            if (goSettings) {
              switchView?.("settings", { focusSection: "asr-api" });
            }
            return;
          }
        } else if (!selectedAsrPath) {
          toast.warn("已选择自定义本地 ASR 模型，请先填写或选择本地模型目录");
          container.querySelector("#opt-asr-path")?.focus();
          return;
        }
      }
      const targetRoles = useTarget
        ? state.roles
            .filter((r) => r.references.length > 0)
            .map((r) => ({ name: r.name, references: r.references }))
        : [];
      const subtitles = {};
      const subtitleTracks = {};
      const disabledSubtitles = [];
      const audioTracks = {};
      for (const item of state.targets) {
        if (typeof item.selectedSub === "string" && item.selectedSub.startsWith("ext:")) {
          subtitles[item.path] = item.selectedSub.slice(4);
        } else if (typeof item.selectedSub === "string" && item.selectedSub.startsWith("emb:")) {
          const trk = Number(item.selectedSub.slice(4));
          if (Number.isInteger(trk) && trk >= 0) subtitleTracks[item.path] = trk;
        } else if (item.selectedSub === "none") {
          disabledSubtitles.push(item.path);
        }
        if (item.selectedTrack !== null && item.selectedTrack !== undefined) {
          audioTracks[item.path] = Number(item.selectedTrack);
        }
      }
      const negGroups = useTarget
        ? state.negativeGroups.map((g) => g.files).filter((arr) => arr.length > 0)
        : [];
      payload = {
        targets: state.targets.map((t) => t.path),
        target_roles: targetRoles,
        subtitles,
        subtitle_tracks: subtitleTracks,
        disabled_subtitles: disabledSubtitles,
        audio_tracks: audioTracks,
        negative_groups: negGroups,
        export_all_speakers: Boolean(state.exportAllSpeakers || targetRoles.length === 0),
        options: {
          ...state.options,
          use_diarization: useDiarize,
          use_target_extract: useTarget,
          use_stt: useStt,
          stt_language: String(state.options.stt_language || "auto").trim().toLowerCase() || "auto",
          asr_engine: resolvedAsrEngine,
          asr_model: selectedAsrModel,
          asr_model_path: selectedAsrPath,
          vocal_separator_model: selectedVocalSepModel,
          vocal_separator_path: selectedVocalSepPath,
          vocal_separator_config_path: selectedVocalSepConfigPath,
          vocal_separator_overlap: selectedVocalSepOverlap,
          use_llm_correction: Boolean(useStt && state.options.use_llm_correction),
          export_video_clips: false,
          speaker_threshold: Number(state.options.speaker_threshold),
          export_sample_rate: Number(state.options.export_sample_rate),
        },
      };
    }

    startingJob = true;
    try {
      const res = await api.post("/api/jobs/start", payload);
      if (res && res.needs_install) {
        openInstallModal?.(res, {
          onInstalled: () => startJob(resumeBatchName),
        });
        return;
      }
      jobStateGen += 1;
      seenEpisodeKeys.clear();
      state.job.jobId = String(res?.id || "");
      state.job.running = true;
      state.job.progress = 0;
      state.job.message = resumeBatchName ? `正在续跑批次 ${resumeBatchName}…` : "提取任务已启动…";
      state.job.rows = [];
      state.job.logs = [state.job.message];
      state.job.startedAt = Date.now() / 1000;
      state.job.acceptedCount = 0;
      state.job.rejectedCount = 0;
      state.job.lastBatchId = "";
      state.job.lastOutputDir = "";
      renderJobMonitor();
      renderJobRows();
      renderLogs();
      toast.info(resumeBatchName ? `已续跑批次 ${resumeBatchName}` : "提取任务已开始");
    } catch (err) {
      toast.error(`启动提取失败：${err.message}`);
    } finally {
      startingJob = false;
    }
  }

  async function openResumeModal() {
    if (!state.job.incomplete.length) return;
    modal.open({
      title: "继续未完成的提取批次",
      bodyHtml: `
        <div class="muted" style="font-size:12px;">选择中断的批次，将跳过已完成的剧集并从断点继续提取：</div>
        <div class="file-list">
          ${state.job.incomplete
            .map(
              (item) => `
              <div class="file-row">
                <div class="file-row-main">
                  <div class="file-name mono">${escapeHtml(item.name)}</div>
                  <div class="file-path mono">已完成 ${item.completed} / ${item.total} 集</div>
                </div>
                <button class="btn btn-sm btn-primary" type="button" data-resume-name="${escapeHtml(item.name)}">继续提取</button>
              </div>
            `
            )
            .join("")}
        </div>
      `,
      footerButtons: [{ label: "取消", className: "btn-ghost" }],
      onMount: ({ body, close }) => {
        body.querySelectorAll("[data-resume-name]").forEach((btn) => {
          btn.addEventListener("click", () => {
            const name = btn.dataset.resumeName;
            close();
            startJob(name);
          });
        });
      },
    });
  }

  async function syncJobState() {
    const reqGen = jobStateGen;
    const reqSeq = ++jobStateReqSeq;
    try {
      const data = await api.get("/api/jobs/state");
      if (reqGen !== jobStateGen || reqSeq !== jobStateReqSeq) return;
      const nextJobId = String(data.id || "");
      const jobChanged = Boolean(nextJobId && state.job.jobId && nextJobId !== state.job.jobId);
      if (jobChanged) {
        seenEpisodeKeys.clear();
        state.job.acceptedCount = 0;
        state.job.rejectedCount = 0;
      }
      if (nextJobId) {
        state.job.jobId = nextJobId;
      }
      state.job.running = Boolean(data.running);
      state.job.progress = Number(data.progress || 0);
      state.job.message = data.message || (data.running ? "提取运行中…" : "就绪");
      state.job.rows = Array.isArray(data.rows) ? data.rows : [];
      state.job.logs = Array.isArray(data.logs) ? data.logs : [];
      state.job.startedAt = data.started_at || null;
      state.job.incomplete = Array.isArray(data.incomplete) ? data.incomplete : [];
      if (Array.isArray(data.completed_episodes)) {
        for (const epIdx of data.completed_episodes) {
          if (epIdx !== null && epIdx !== undefined) {
            seenEpisodeKeys.add(`ep:${epIdx}`);
          }
        }
      }
      const hasSrvAccepted =
        typeof data.accepted_count === "number" && Number.isFinite(data.accepted_count);
      const hasSrvRejected =
        typeof data.rejected_count === "number" && Number.isFinite(data.rejected_count);
      if (!state.job.running && data.result && data.result.type === "complete") {
        state.job.lastBatchId = data.result.batch_id || "";
        state.job.lastOutputDir = data.result.output_dir || "";
        state.job.acceptedCount = data.result.accepted_count ?? state.job.rows.length;
        state.job.rejectedCount =
          data.result.rejected_count ?? (hasSrvRejected ? data.rejected_count : 0);
      } else if (state.job.running) {
        state.job.lastBatchId = "";
        state.job.lastOutputDir = "";
        const syncedAccepted = hasSrvAccepted
          ? Math.max(data.accepted_count, state.job.rows.length)
          : state.job.rows.length;
        if (state.job.acceptedCount === 0 || syncedAccepted > state.job.acceptedCount) {
          state.job.acceptedCount = syncedAccepted;
        }
        if (
          hasSrvRejected &&
          (state.job.rejectedCount === 0 || data.rejected_count > state.job.rejectedCount)
        ) {
          state.job.rejectedCount = data.rejected_count;
        }
      } else {
        state.job.lastBatchId = "";
        state.job.lastOutputDir = "";
        if (hasSrvRejected) {
          state.job.rejectedCount = data.rejected_count;
        }
      }
      document.getElementById("nav-extract-badge")?.classList.toggle("is-hidden", !state.job.running);
      _flushPendingPrefsIfIdle();
      renderJobMonitor();
      renderJobRows();
      renderLogs();
    } catch {
      // ignore transient startup read
    }
  }

  // ============================================================================
  // DOM Event Delegation
  // ============================================================================

  container.addEventListener("click", async (ev) => {
    const playBtn = ev.target.closest("[data-play-path]");
    if (playBtn) {
      toggleInlinePlay(playBtn.dataset.playPath);
      return;
    }

    // Role delete
    const delRoleBtn = ev.target.closest("[data-del-role]");
    if (delRoleBtn) {
      ev.stopPropagation();
      const id = delRoleBtn.dataset.delRole;
      state.roles = state.roles.filter((r) => r.id !== id);
      if (state.activeRoleId === id) state.activeRoleId = state.roles[0]?.id || "";
      renderRoles();
      return;
    }

    // Role switch
    const rolePill = ev.target.closest("[data-role-id]");
    if (rolePill) {
      state.activeRoleId = rolePill.dataset.roleId;
      renderRoles();
      return;
    }

    // Add / Rename Role
    if (ev.target.closest("#btn-add-role")) {
      const id = `role_${roleSeq++}`;
      state.roles.push({ id, name: `角色 ${state.roles.length + 1}`, references: [] });
      state.activeRoleId = id;
      renderRoles();
      return;
    }
    if (ev.target.closest("#btn-rename-role")) {
      const role = _activeRole();
      if (!role) return;
      const next = await modal.prompt({ title: "重命名目标角色", label: "角色名称", value: role.name });
      if (next && next.trim()) {
        role.name = next.trim();
        renderRoles();
      }
      return;
    }

    // Delete single reference
    const delRef = ev.target.closest("[data-del-ref]");
    if (delRef) {
      const role = _activeRole();
      if (role) {
        role.references.splice(Number(delRef.dataset.delRef), 1);
        renderRoles();
      }
      return;
    }

    // Target row actions
    const delTarget = ev.target.closest("[data-del-target]");
    if (delTarget) {
      state.targets.splice(Number(delTarget.dataset.delTarget), 1);
      renderTargets();
      return;
    }

    // Exclusion group actions
    const negAdd = ev.target.closest("[data-neg-add]");
    if (negAdd) {
      const grp = state.negativeGroups[Number(negAdd.dataset.negAdd)];
      if (!grp) return;
      try {
        const picked = await api.post("/api/dialog/pick-files", { kind: "audio", title: `为 ${grp.name} 选择参考音频`, multiple: true });
        if (picked && picked.length && state.negativeGroups.includes(grp)) {
          const seen = new Set(grp.files.map((p) => _normPathKey(p)));
          for (const p of picked) {
            const key = _normPathKey(p);
            if (!seen.has(key)) {
              grp.files.push(p);
              seen.add(key);
            }
          }
          renderNegGroups();
        }
      } catch (err) {
        toast.error(err.message);
      }
      return;
    }
    const negDel = ev.target.closest("[data-neg-del]");
    if (negDel) {
      state.negativeGroups.splice(Number(negDel.dataset.negDel), 1);
      renderNegGroups();
      return;
    }
    const negFileDel = ev.target.closest("[data-neg-file-del]");
    if (negFileDel) {
      const [gIdx, fIdx] = negFileDel.dataset.negFileDel.split(":").map(Number);
      if (state.negativeGroups[gIdx]) {
        state.negativeGroups[gIdx].files.splice(fIdx, 1);
        renderNegGroups();
      }
      return;
    }

    if (ev.target.closest("#btn-resume-batch")) {
      openResumeModal();
      return;
    }

    // Select target row (for fallback subtitle drop binding)
    const targetRow = ev.target.closest("[data-target-idx]");
    if (targetRow && !ev.target.closest("button, select, input")) {
      const item = state.targets[Number(targetRow.dataset.targetIdx)];
      if (item) {
        state.selectedTargetPath =
          _normPathKey(state.selectedTargetPath) === _normPathKey(item.path) ? "" : item.path;
        renderTargets();
      }
      return;
    }

    // Select exclusion group (for drop targeting)
    const negGroup = ev.target.closest("[data-neg-group-id]");
    if (negGroup && !ev.target.closest("button")) {
      const gid = negGroup.dataset.negGroupId;
      if (gid && state.selectedNegGroupId !== gid) {
        state.selectedNegGroupId = gid;
        renderNegGroups();
      }
      return;
    }
  });

  // Double-click role pill to rename
  container.addEventListener("dblclick", async (ev) => {
    const pill = ev.target.closest("[data-role-id]");
    if (!pill) return;
    const role = state.roles.find((r) => r.id === pill.dataset.roleId);
    if (!role) return;
    const next = await modal.prompt({ title: "重命名目标角色", label: "角色名称", value: role.name });
    if (next && next.trim()) {
      role.name = next.trim();
      renderRoles();
    }
  });

  // Track & subtitle selection changes
  container.addEventListener("change", async (ev) => {
    const sel = ev.target.closest("[data-track-idx]");
    if (sel) {
      const item = state.targets[Number(sel.dataset.trackIdx)];
      if (item) item.selectedTrack = Number(sel.value);
      return;
    }

    const subSel = ev.target.closest("[data-sub-idx]");
    if (subSel) {
      const idx = Number(subSel.dataset.subIdx);
      const item = state.targets[idx];
      if (!item) return;
      const val = subSel.value;
      if (val === "__pick__") {
        subSel.value = item.selectedSub || "none";
        try {
          const picked = await api.post("/api/dialog/pick-files", {
            kind: "subtitle",
            title: "选择外挂字幕文件",
            multiple: false,
          });
          if (picked && picked[0] && state.targets.includes(item)) {
            _bindExternalSubtitle(item, picked[0]);
            renderTargets();
            toast.success(`已将字幕「${basename(picked[0])}」绑定到「${basename(item.path)}」`);
          }
        } catch (err) {
          toast.error(err.message);
        }
        return;
      }
      item.selectedSub = val;
      renderTargets();
    }
  });

  // Static buttons
  container.querySelector("#chk-export-all-spk").addEventListener("change", (ev) => {
    state.exportAllSpeakers = ev.target.checked;
    _updateModePill();
  });

  container.querySelector("#btn-add-ref").addEventListener("click", async () => {
    const targetRoleId = _activeRole()?.id || null;
    try {
      const picked = await api.post("/api/dialog/pick-files", { kind: "audio", title: "选择目标角色参考音频", multiple: true });
      if (!picked || !picked.length) return;
      if (targetRoleId && !state.roles.some((r) => r.id === targetRoleId)) {
        toast.info("原目标角色已被删除，已取消导入参考音频");
        return;
      }
      addReferences(picked, { roleId: targetRoleId });
    } catch (err) {
      toast.error(err.message);
    }
  });

  container.querySelector("#btn-add-ref-folder").addEventListener("click", async () => {
    const targetRoleId = _activeRole()?.id || null;
    try {
      const folder = await api.post("/api/dialog/pick-folder", {
        title: "选择参考音频文件夹",
        initial_dir: store.bootstrap?.directories?.seeds || "",
      });
      if (!folder) return;
      const res = await api.post("/api/media/expand-paths", { paths: [folder] });
      const item = res?.items?.[0];
      const audioFiles = item?.audio_files || [];
      if (!audioFiles.length) {
        toast.warn("所选文件夹内没有可用的参考音频");
        return;
      }
      const role = targetRoleId ? state.roles.find((r) => r.id === targetRoleId) : _activeRole();
      if (targetRoleId && !role) {
        toast.info("原目标角色已被删除，已取消导入该目录");
        return;
      }
      if (role && role.references.length === 0 && /^角色\s*\d+$/.test(role.name) && item?.name) {
        role.name = item.name;
      }
      addReferences(audioFiles, { notifyEmpty: true, roleId: role ? role.id : null });
    } catch (err) {
      toast.error(`导入文件夹失败：${err.message}`);
    }
  });

  container.querySelector("#btn-paste-ref").addEventListener("click", async () => {
    const targetRoleId = _activeRole()?.id || null;
    const raw = await modal.prompt({
      title: "粘贴参考音频路径",
      label: "每行一个本地文件路径",
      placeholder: 'D:\\samples\\hero_01.wav\nD:\\samples\\hero_02.wav',
      multiline: true,
      confirmText: "添加",
    });
    if (!raw) return;
    if (targetRoleId && !state.roles.some((r) => r.id === targetRoleId)) {
      toast.info("原目标角色已被删除，已取消导入参考音频");
      return;
    }
    addReferences(parsePastedPaths(raw), { roleId: targetRoleId });
  });

  container.querySelector("#btn-clear-ref").addEventListener("click", () => {
    const role = _activeRole();
    if (role && role.references.length) {
      role.references = [];
      renderRoles();
    }
  });

  container.querySelector("#btn-add-media").addEventListener("click", async () => {
    try {
      const picked = await api.post("/api/dialog/pick-files", { kind: "media", title: "选择待提取音视频文件", multiple: true });
      addTargets(picked);
    } catch (err) {
      toast.error(err.message);
    }
  });

  container.querySelector("#btn-scan-folder").addEventListener("click", async () => {
    try {
      const folder = await api.post("/api/dialog/pick-folder", { title: "选择包含音视频的文件夹" });
      if (!folder) return;
      const files = await api.post("/api/media/scan-folder", { folder });
      if (!files || !files.length) {
        toast.info("所选文件夹中没有支持的音视频文件");
        return;
      }
      toast.info(`扫描到 ${files.length} 个媒体文件，正在探测音轨…`);
      addTargets(files);
    } catch (err) {
      toast.error(`导入文件夹失败：${err.message}`);
    }
  });

  container.querySelector("#btn-paste-media").addEventListener("click", async () => {
    const raw = await modal.prompt({
      title: "粘贴待提取音视频路径",
      label: "每行一个本地文件路径",
      placeholder: 'E:\\Anime\\EP01.mkv\nE:\\Anime\\EP02.mkv',
      multiline: true,
      confirmText: "添加并探测",
    });
    if (raw) addTargets(parsePastedPaths(raw));
  });

  container.querySelector("#btn-clear-media").addEventListener("click", () => {
    state.targets = [];
    renderTargets();
  });

  // Exclusion drawer
  container.querySelector("#btn-toggle-neg").addEventListener("click", (ev) => {
    state.negDrawerOpen = !state.negDrawerOpen;
    ev.currentTarget.setAttribute("aria-expanded", state.negDrawerOpen ? "true" : "false");
    container.querySelector("#ext-neg-body").classList.toggle("is-hidden", !state.negDrawerOpen);
  });

  container.querySelector("#btn-add-neg-group").addEventListener("click", () => {
    const grp = { id: `neg_${negSeq++}`, name: `排除人物 ${state.negativeGroups.length + 1}`, files: [] };
    state.negativeGroups.push(grp);
    state.selectedNegGroupId = grp.id;
    renderNegGroups();
  });

  container.querySelector("#btn-add-neg-folder").addEventListener("click", async () => {
    try {
      const folder = await api.post("/api/dialog/pick-folder", {
        title: "选择排除人物参考文件夹",
        initial_dir: store.bootstrap?.directories?.seeds || "",
      });
      if (!folder) return;
      const res = await api.post("/api/media/expand-paths", { paths: [folder] });
      const item = res?.items?.[0];
      const audioFiles = item?.audio_files || [];
      if (!audioFiles.length) {
        toast.warn("所选文件夹内没有可用的参考音频");
        return;
      }
      _importExclusionFolder(item.name, audioFiles);
    } catch (err) {
      toast.error(`导入文件夹失败：${err.message}`);
    }
  });

  // Core 3 pipeline switches (with cascade & silent preference persistence)
  container.querySelector("#opt-diarize").addEventListener("change", (ev) => {
    const on = Boolean(ev.target.checked);
    state.options.use_diarization = on;
    if (!on) state.options.use_target_extract = false;
    renderParams();
    updateSettings?.(
      {
        use_diarization: state.options.use_diarization,
        use_target_extract: state.options.use_target_extract,
      },
      { silent: true }
    ).catch(() => {});
  });

  container.querySelector("#opt-target-extract").addEventListener("change", (ev) => {
    const on = Boolean(ev.target.checked);
    state.options.use_target_extract = on;
    if (on) state.options.use_diarization = true;
    renderParams();
    updateSettings?.(
      {
        use_diarization: state.options.use_diarization,
        use_target_extract: state.options.use_target_extract,
      },
      { silent: true }
    ).catch(() => {});
  });

  container.querySelector("#opt-stt").addEventListener("change", (ev) => {
    state.options.use_stt = Boolean(ev.target.checked);
    renderParams();
    updateSettings?.({ use_stt: state.options.use_stt }, { silent: true }).catch(() => {});
  });

  // Compact Vocal Separator subpanel bindings (session-local override only; never writes global settings)
  container.querySelector("#opt-vocal-sep-manage-btn")?.addEventListener("click", () => {
    openInstallModal?.();
  });

  container.querySelector("#opt-vocal-sep-model").addEventListener("change", (ev) => {
    const nextModel = String(ev.target.value || "").trim();
    if (!nextModel) return;
    _setLocalOption("vocal_separator_model", nextModel, _normVocalSepModel);
    renderParams();
  });

  container.querySelector("#opt-vocal-sep-overlap").addEventListener("change", (ev) => {
    _setLocalOption("vocal_separator_overlap", ev.target.value, _normVocalSepOverlap);
    renderParams();
  });

  const optVocalSepPathEl = container.querySelector("#opt-vocal-sep-path");
  optVocalSepPathEl.addEventListener("input", () => {
    _setLocalOption("vocal_separator_path", optVocalSepPathEl.value, _normVocalSepPath);
  });
  optVocalSepPathEl.addEventListener("change", () => {
    _setLocalOption("vocal_separator_path", String(optVocalSepPathEl.value || "").trim(), _normVocalSepPath);
  });

  container.querySelector("#btn-pick-vocal-sep-path").addEventListener("click", async () => {
    try {
      const picked = await api.post("/api/dialog/pick-files", {
        kind: "vocal_model",
        title: "选择人声分离模型权重",
        multiple: false,
      });
      const chosenPath = Array.isArray(picked) ? picked[0] : typeof picked === "string" ? picked : "";
      if (!chosenPath) return;
      _setLocalOption("vocal_separator_path", chosenPath, _normVocalSepPath);
      optVocalSepPathEl.value = chosenPath;
    } catch (err) {
      toast.error(`选择权重文件失败：${err.message}`);
    }
  });

  const optVocalSepConfigEl = container.querySelector("#opt-vocal-sep-config-path");
  optVocalSepConfigEl.addEventListener("input", () => {
    _setLocalOption("vocal_separator_config_path", optVocalSepConfigEl.value, _normVocalSepPath);
  });
  optVocalSepConfigEl.addEventListener("change", () => {
    _setLocalOption("vocal_separator_config_path", String(optVocalSepConfigEl.value || "").trim(), _normVocalSepPath);
  });

  container.querySelector("#btn-pick-vocal-sep-config").addEventListener("click", async () => {
    try {
      const picked = await api.post("/api/dialog/pick-files", {
        kind: "yaml",
        title: "选择 Roformer 模型配置文件 (.yaml)",
        multiple: false,
      });
      const chosenPath = Array.isArray(picked) ? picked[0] : typeof picked === "string" ? picked : "";
      if (!chosenPath) return;
      _setLocalOption("vocal_separator_config_path", chosenPath, _normVocalSepPath);
      optVocalSepConfigEl.value = chosenPath;
    } catch (err) {
      toast.error(`选择配置文件失败：${err.message}`);
    }
  });

  // Compact STT subpanel bindings
  container.querySelector("#opt-asr-manage-btn")?.addEventListener("click", () => {
    openInstallModal?.();
  });

  container.querySelector("#opt-asr-model").addEventListener("change", (ev) => {
    const prevModel = String(state.options.asr_model ?? "").trim();
    const nextModel = String(ev.target.value || "").trim();
    if (!nextModel) return;
    state.options.asr_model = nextModel;
    if (nextModel === "custom") {
      if (prevModel !== "custom") {
        const hasLocalPath = Boolean(String(state.options.asr_model_path || "").trim());
        const apiReady = typeof isAsrApiConfigured === "function" ? isAsrApiConfigured(store.settings) : false;
        state.options.asr_engine = !hasLocalPath && apiReady ? "openai_api" : "auto";
      } else {
        state.options.asr_engine =
          typeof resolveAsrEngine === "function"
            ? resolveAsrEngine("custom", state.options.asr_engine || "auto", store.bootstrap)
            : state.options.asr_engine || "auto";
      }
    } else {
      state.options.asr_engine =
        typeof resolveAsrEngine === "function"
          ? resolveAsrEngine(nextModel, state.options.asr_engine || "auto", store.bootstrap)
          : "whisper";
    }
    renderParams();
  });

  container.querySelector("#opt-asr-engine").addEventListener("change", (ev) => {
    const rawEngine = String(ev.target.value || "auto").trim();
    state.options.asr_engine =
      typeof resolveAsrEngine === "function"
        ? resolveAsrEngine("custom", rawEngine, store.bootstrap)
        : rawEngine || "auto";
    renderParams();
  });

  const optAsrPathEl = container.querySelector("#opt-asr-path");
  optAsrPathEl.addEventListener("input", () => {
    state.options.asr_model_path = optAsrPathEl.value;
  });
  optAsrPathEl.addEventListener("change", () => {
    state.options.asr_model_path = String(optAsrPathEl.value || "").trim();
  });

  container.querySelector("#btn-pick-asr-path").addEventListener("click", async () => {
    try {
      const folder = await api.post("/api/dialog/pick-folder", {
        title: "选择自定义本地 ASR 模型目录",
        initial_dir: optAsrPathEl.value || store.bootstrap?.install_root || "",
      });
      if (!folder) return;
      state.options.asr_model_path = folder;
      optAsrPathEl.value = folder;
    } catch (err) {
      toast.error(`选择目录失败：${err.message}`);
    }
  });

  container.querySelector("#btn-goto-asr-api-settings")?.addEventListener("click", () => {
    switchView?.("settings", { focusSection: "asr-api" });
  });

  container.querySelector("#opt-stt-lang").addEventListener("change", (ev) => {
    state.options.stt_language = String(ev.target.value || "auto").trim().toLowerCase() || "auto";
  });

  container.querySelector("#opt-llm-correct").addEventListener("change", (ev) => {
    state.options.use_llm_correction = Boolean(ev.target.checked);
    renderParams();
  });

  container.querySelector("#btn-goto-llm-settings").addEventListener("click", () => {
    switchView?.("settings", { focusSection: "llm" });
  });

  // Parameter bindings
  const bindOptCheck = (sel, key) => {
    container.querySelector(sel).addEventListener("change", (ev) => {
      state.options[key] = ev.target.checked;
    });
  };
  bindOptCheck("#opt-overlap", "use_overlap_detector");
  bindOptCheck("#opt-singing", "use_singing_detector");
  bindOptCheck("#opt-all-sent", "export_all_sentences");
  bindOptCheck("#opt-cleanup", "cleanup_work");

  const threshEl = container.querySelector("#opt-thresh");
  threshEl.addEventListener("input", () => {
    const v = Number(threshEl.value);
    state.options.speaker_threshold = v;
    container.querySelector("#opt-thresh-val").textContent = v.toFixed(2);
  });
  container.querySelector("#opt-sr").addEventListener("change", (ev) => {
    state.options.export_sample_rate = Number(ev.target.value);
    _syncSampleRateHint();
  });

  // Start / Cancel / CTA / Log Drawer
  container.querySelector("#btn-start-job").addEventListener("click", () => startJob(null));
  container.querySelector("#btn-cancel-job").addEventListener("click", async () => {
    try {
      await api.post("/api/jobs/cancel", {});
      toast.warn("已请求停止当前提取任务");
    } catch (err) {
      toast.error(err.message);
    }
  });

  container.querySelector("#btn-go-review").addEventListener("click", () => {
    if (state.job.lastBatchId) {
      ctx.switchView("review", { batchName: state.job.lastBatchId });
    }
  });

  container.querySelector("#btn-open-batch-dir").addEventListener("click", async () => {
    if (!state.job.lastOutputDir) return;
    try {
      await api.post("/api/open-path", { path: state.job.lastOutputDir });
    } catch (err) {
      toast.error(err.message);
    }
  });

  container.querySelector("#ext-log-toggle").addEventListener("click", () => {
    state.logOpen = !state.logOpen;
    renderLogs();
  });

  // Ctrl+V clipboard path paste shortcut while in Extract view
  window.addEventListener("paste", (ev) => {
    if (store.activeView !== "extract" || modal.isOpen()) return;
    const tag = document.activeElement?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    const text = ev.clipboardData?.getData("text/plain") || "";
    const paths = parsePastedPaths(text).filter((p) => /^[a-zA-Z]:[\\/]|^\\\\/.test(p));
    if (!paths.length) return;
    ev.preventDefault();
    const audioOnly = paths.every((p) => DROP_AUDIO_RE.test(p));
    if (audioOnly && document.activeElement?.closest("#sec-roles")) {
      addReferences(paths);
    } else {
      addTargets(paths);
    }
  });

  // ============================================================================
  // SSE Event Subscriptions
  // ============================================================================

  bus.on("job_progress", (ev) => {
    if (!state.job.running) {
      state.job.lastBatchId = "";
      state.job.lastOutputDir = "";
    }
    state.job.running = true;
    if (!state.job.startedAt) state.job.startedAt = Date.now() / 1000;
    state.job.progress = Number(ev.value ?? state.job.progress);
    if (ev.message) {
      state.job.message = ev.message;
      state.job.logs.push(ev.message);
      if (state.job.logs.length > 1500) state.job.logs.shift();
    }
    renderJobMonitor();
    renderLogs();
  });

  bus.on("job_log", (ev) => {
    if (ev.message) {
      state.job.logs.push(ev.message);
      if (state.job.logs.length > 1500) state.job.logs.shift();
      renderLogs();
    }
  });

  bus.on("job_episode", (ev) => {
    const epKey = ev && ev.episode_index !== undefined && ev.episode_index !== null ? `ep:${ev.episode_index}` : null;
    if (epKey && seenEpisodeKeys.has(epKey)) {
      return;
    }
    const incomingRows = Array.isArray(ev?.rows) ? ev.rows : [];
    const existingFiles = new Set(state.job.rows.map((r) => r?.audio_file).filter(Boolean));
    const rowsWithFile = incomingRows.filter((r) => r && r.audio_file);
    const alreadySyncedByRows =
      rowsWithFile.length > 0 && rowsWithFile.every((r) => existingFiles.has(r.audio_file));

    if (epKey) {
      seenEpisodeKeys.add(epKey);
    }

    if (!alreadySyncedByRows) {
      if (incomingRows.length) {
        const freshRows = incomingRows.filter((r) => !r?.audio_file || !existingFiles.has(r.audio_file));
        if (freshRows.length) {
          state.job.rows.push(...freshRows);
        }
      }
      if (typeof ev?.accepted_count === "number" && Number.isFinite(ev.accepted_count)) {
        state.job.acceptedCount = Math.max(state.job.acceptedCount + ev.accepted_count, state.job.rows.length);
      } else {
        state.job.acceptedCount = Math.max(state.job.acceptedCount, state.job.rows.length);
      }
      if (typeof ev?.rejected_count === "number" && Number.isFinite(ev.rejected_count)) {
        state.job.rejectedCount += ev.rejected_count;
      }
    }
    renderJobMonitor();
    renderJobRows();
  });

  bus.on("job_complete", (ev) => {
    jobStateGen += 1;
    seenEpisodeKeys.clear();
    state.job.running = false;
    state.job.progress = 1;
    state.job.message = ev.message || "提取任务已完成";
    if (Array.isArray(ev.rows) && ev.rows.length) {
      state.job.rows = ev.rows;
    }
    state.job.acceptedCount = ev.accepted_count ?? state.job.rows.length;
    state.job.rejectedCount = ev.rejected_count ?? state.job.rejectedCount;
    state.job.lastBatchId = ev.batch_id || "";
    state.job.lastOutputDir = ev.output_dir || "";
    state.job.logs.push(
      state.job.lastBatchId ? `${state.job.message} (${state.job.lastBatchId})` : state.job.message
    );
    _flushPendingPrefsIfIdle();
    renderJobMonitor();
    renderJobRows();
    renderLogs();
    toast.success(`提取完成：共保留 ${state.job.acceptedCount} 句`);
    syncJobState(); // refresh incomplete list
  });

  bus.on("job_error", (ev) => {
    jobStateGen += 1;
    seenEpisodeKeys.clear();
    state.job.running = false;
    state.job.lastBatchId = "";
    state.job.lastOutputDir = "";
    state.job.message = ev.message || "提取任务异常中断";
    state.job.logs.push(state.job.message);
    _flushPendingPrefsIfIdle();
    renderJobMonitor();
    renderLogs();
    if (ev.cancelled) {
      toast.warn("提取任务已取消");
    } else {
      toast.error(`提取失败：${state.job.message}`, 6500);
    }
    syncJobState();
  });

  bus.on("sse:open", (ev) => {
    if (ev?.reconnect === true) {
      syncJobState();
    }
  });

  function _applyIncomingPrefs(prefs) {
    if (!prefs || typeof prefs !== "object") return;
    _syncPrefField(prefs, "use_diarization", (v) => _normBool(v, true), (nextVal) => {
      state.options.use_diarization = nextVal;
      if (!nextVal) {
        state.options.use_target_extract = false;
      }
    });
    _syncPrefField(prefs, "use_target_extract", (v) => _normBool(v, true), (nextVal) => {
      state.options.use_target_extract = state.options.use_diarization ? nextVal : false;
    });
    _syncPrefField(prefs, "use_stt", (v) => _normBool(v, true));
    _syncPrefField(prefs, "stt_language", _normLang);
    _syncPrefField(prefs, "asr_model", _normAsrModel);
    _syncPrefField(prefs, "asr_engine", _normAsrEngine);
    _syncPrefField(prefs, "asr_model_path", _normAsrPath);
    _syncPrefField(prefs, "vocal_separator_model", _normVocalSepModel, null, { preserveDirty: true });
    _syncPrefField(prefs, "vocal_separator_path", _normVocalSepPath, null, { preserveDirty: true });
    _syncPrefField(prefs, "vocal_separator_config_path", _normVocalSepPath, null, { preserveDirty: true });
    _syncPrefField(prefs, "vocal_separator_overlap", _normVocalSepOverlap, null, { preserveDirty: true });
    _syncPrefField(prefs, "use_llm_correction", (v) => Boolean(v));
    _syncPrefField(prefs, "speaker_threshold", (v) => _normNum(v, lastSyncedPrefs.speaker_threshold));
    _syncPrefField(prefs, "export_sample_rate", (v) => _normNum(v, lastSyncedPrefs.export_sample_rate));
    _syncPrefField(prefs, "use_overlap_detector", (v) => _normBool(v, true));
    _syncPrefField(prefs, "use_singing_detector", (v) => _normBool(v, true));
    _syncPrefField(prefs, "export_all_sentences", (v) => _normBool(v, false));
    _syncPrefField(prefs, "cleanup_work", (v) => _normBool(v, false));
  }

  function _flushPendingPrefsIfIdle() {
    if (state.job.running || !pendingPrefsWhileRunning) return;
    const queued = pendingPrefsWhileRunning;
    pendingPrefsWhileRunning = null;
    _applyIncomingPrefs(queued);
    renderParams();
  }

  bus.on("settings:change", (prefs) => {
    if (prefs && typeof prefs === "object") {
      if (state.job.running) {
        pendingPrefsWhileRunning = { ...prefs };
      } else {
        pendingPrefsWhileRunning = null;
        _applyIncomingPrefs(prefs);
      }
    }
    renderParams();
  });

  bus.on("bootstrap:updated", () => {
    renderParams();
  });

  // Initial render
  renderRoles();
  renderTargets();
  renderNegGroups();
  renderParams();
  renderJobMonitor();
  renderJobRows();
  renderLogs();
  syncJobState();

  return {
    handleNativeDrop,
    getDropHint,
    onActivate: () => syncJobState(),
    onDeactivate: () => stopInlinePlay(),
  };
}
