/**
 * Voice Extractor Studio — Settings View (偏好设置), Setup Gate & Online Updater Modal
 */

// ============================================================================
// 0. Setup Gate (shown when /api/bootstrap/state returns status !== "ready")
// ============================================================================

let _setupBound = false;
let _setupSelectedGroups = new Set(["diarize", "target_extract", "stt"]);

const SETUP_GROUP_SUBTITLES = {
  diarize: "按说话人自动聚类切分对白（含人声分离与切句底座）",
  target_extract: "按参考音频定向提取目标角色（需开启声纹切人）",
  stt: "自动识别多语种台词文本（独立可选）",
};

export function renderSetupGate(container, ctx) {
  const {
    api,
    bus,
    store,
    toast,
    escapeHtml,
    refreshBootstrap,
    openUpdater,
    getFeatureGroups,
    calcGroupsDownloadStats,
  } = ctx;
  const boot = store.bootstrap || {};
  const scan = boot.inspection || {};
  const gpu = boot.gpu || {};
  const runtime = boot.runtime || {};
  const compRows = Array.isArray(scan.component_rows) ? scan.component_rows : [];
  const toolRows = scan.tools?.rows ? Object.entries(scan.tools.rows) : [];
  const missingModules = Array.isArray(scan.missing_modules) ? scan.missing_modules : [];
  const groups = getFeatureGroups(boot);
  const readyCompCount = compRows.filter((r) => r.ready).length;

  const gpuText = gpu.gpu_name
    ? `${gpu.gpu_name}${gpu.driver_version ? ` · 驱动 ${gpu.driver_version}` : ""}`
    : gpu.available === false
    ? "未检测到 NVIDIA 显卡"
    : "点击「重新扫描」检测硬件";
  const pyText = boot.python
    ? `${boot.python}${runtime.cuda_available ? " (CUDA 可用)" : runtime.torch ? " (仅 CPU)" : ""}`
    : "尚未检测到可用 Python 环境";
  const cudaText = boot.cuda ? `CUDA ${boot.cuda}` : runtime.cuda_available ? "CUDA 已就绪" : "待检测 / 待安装";

  container.innerHTML = `
    <div class="setup-scroll">
      <div class="setup-container">
        <div class="setup-hero">
          <div>
            <h1>运行环境初始化</h1>
            <p>按需勾选要部署的功能模块，或全部取消跳过下载直接进入音频工作台。</p>
          </div>
          <span class="pill pill-amber mono" id="setup-est-pill">预计下载计算中…</span>
        </div>

        <div class="setup-section">
          <div class="setup-section-title">安装与资源根目录</div>
          <div style="display:flex;gap:8px;align-items:center;">
            <input class="input mono" id="setup-root-input" type="text" value="${escapeHtml(boot.install_root || "")}" style="flex:1;" readonly />
            <button class="btn btn-sm" id="setup-pick-root" type="button">选择目录</button>
          </div>
        </div>

        <div class="setup-section">
          <div class="setup-section-title">硬件与运行时诊断</div>
          <div class="diag-grid">
            <div class="diag-cell">
              <span class="diag-label">GPU / 显卡驱动</span>
              <span class="diag-val">${escapeHtml(gpuText)}</span>
            </div>
            <div class="diag-cell">
              <span class="diag-label">Python / PyTorch</span>
              <span class="diag-val mono" style="font-size:11.5px;">${escapeHtml(pyText)}</span>
            </div>
            <div class="diag-cell">
              <span class="diag-label">CUDA 加速状态</span>
              <span class="diag-val mono">${escapeHtml(cudaText)}</span>
            </div>
          </div>
          ${
            missingModules.length
              ? `<div style="font-size:12px;color:var(--sem-partial);">缺失 Python 依赖： <span class="mono">${escapeHtml(missingModules.join(", "))}</span></div>`
              : ""
          }
          ${
            toolRows.length
              ? `<div style="display:flex;gap:8px;flex-wrap:wrap;">
                  ${toolRows
                    .map(
                      ([k, v]) =>
                        `<span class="pill ${v ? "pill-success" : "pill-danger"}">${escapeHtml(k)}: ${v ? "就绪" : "缺失"}</span>`
                    )
                    .join("")}
                </div>`
              : ""
          }
        </div>

        <div class="setup-section">
          <div class="setup-section-head">
            <span class="setup-section-title">按需选择功能模型</span>
            <span class="muted mono" id="setup-runtime-hint" style="font-size:11.5px;"></span>
          </div>
          <div class="feature-group-list" id="setup-feature-list">
            ${groups
              .map((g) => {
                const checked = _setupSelectedGroups.has(g.key);
                const sub = SETUP_GROUP_SUBTITLES[g.key] || g.description || "";
                const ownMb = Math.round(Number(g.own_missing_mb || 0));
                const badge = g.ready
                  ? `<span class="pill pill-success">已就绪</span>`
                  : `<span class="pill pill-amber mono">${ownMb > 0 ? `待下载 ${ownMb} MB` : "待安装"}</span>`;
                return `
                  <label class="feature-group-item ${checked ? "is-selected" : ""}" data-setup-group-row="${escapeHtml(g.key)}">
                    <div class="feature-group-main">
                      <input type="checkbox" class="setup-group-chk" data-group-key="${escapeHtml(g.key)}" ${checked ? "checked" : ""} />
                      <div class="feature-group-info">
                        <span class="feature-group-title">${escapeHtml(g.label)}</span>
                        <span class="feature-group-desc">${escapeHtml(sub)}</span>
                      </div>
                    </div>
                    ${badge}
                  </label>
                `;
              })
              .join("")}
          </div>
          ${
            compRows.length
              ? `<details class="setup-details">
                  <summary>查看底层模型明细 (已就绪 ${readyCompCount} / ${compRows.length})</summary>
                  <table class="component-table">
                    <thead>
                      <tr><th>组件名称</th><th>状态</th><th style="text-align:right;">需下载</th></tr>
                    </thead>
                    <tbody>
                      ${compRows
                        .map(
                          (r) => `
                        <tr>
                          <td>${escapeHtml(r.label || r.key)}</td>
                          <td><span class="pill ${r.ready ? "pill-success" : "pill-amber"}">${r.ready ? "已就绪" : "缺失"}</span></td>
                          <td class="mono" style="text-align:right;">${r.ready ? "—" : `${r.download_mb || 0} MB`}</td>
                        </tr>`
                        )
                        .join("")}
                    </tbody>
                  </table>
                </details>`
              : ""
          }
        </div>

        <div class="setup-section" style="border-bottom:none;">
          <div class="setup-actions">
            <button class="btn btn-primary btn-lg" id="setup-install-btn" type="button">一键部署所选环境</button>
            <button class="btn" id="setup-scan-btn" type="button">重新扫描</button>
            <button class="btn btn-ghost" id="setup-update-btn" type="button">检查更新</button>
            <div class="setup-links">
              ${boot.cuda_url ? `<a href="${escapeHtml(boot.cuda_url)}" target="_blank" rel="noreferrer">CUDA 官方下载</a>` : ""}
              ${boot.pytorch_url ? `<a href="${escapeHtml(boot.pytorch_url)}" target="_blank" rel="noreferrer">PyTorch 指南</a>` : ""}
            </div>
          </div>

          <div id="setup-progress-box" class="is-hidden" style="display:flex;flex-direction:column;gap:8px;margin-top:8px;">
            <div style="display:flex;justify-content:space-between;font-size:12px;">
              <span id="setup-prog-msg">正在执行…</span>
              <span class="mono" id="setup-prog-pct" style="color:var(--accent);">0%</span>
            </div>
            <div class="progress-track"><div class="progress-fill" id="setup-prog-fill"></div></div>
            <pre class="log-output" id="setup-prog-log" style="height:130px;border:1px solid var(--border);border-radius:var(--radius-sm);"></pre>
          </div>
        </div>
      </div>
    </div>
  `;

  const rootInput = container.querySelector("#setup-root-input");
  const btnScan = container.querySelector("#setup-scan-btn");
  const btnInstall = container.querySelector("#setup-install-btn");
  const progBox = container.querySelector("#setup-progress-box");
  const estPill = container.querySelector("#setup-est-pill");
  const runtimeHint = container.querySelector("#setup-runtime-hint");

  const getSelectedGroupKeys = () => groups.map((g) => g.key).filter((k) => _setupSelectedGroups.has(k));

  const syncSelectionUI = () => {
    const selectedKeys = getSelectedGroupKeys();
    container.querySelectorAll(".setup-group-chk").forEach((chk) => {
      const isOn = _setupSelectedGroups.has(chk.dataset.groupKey);
      chk.checked = isOn;
      chk.closest("[data-setup-group-row]")?.classList.toggle("is-selected", isOn);
    });

    const stats = calcGroupsDownloadStats(boot, selectedKeys);
    if (selectedKeys.length === 0) {
      if (estPill) {
        estPill.textContent = "跳过模型 · 0 MB";
        estPill.className = "pill mono";
      }
      if (runtimeHint) runtimeHint.textContent = "0 下载，后续可按需一键补装";
      btnInstall.textContent = "跳过模型，直接进入工作台";
    } else if (stats.allReady) {
      if (estPill) {
        estPill.textContent = "所选环境已就绪 · 0 MB";
        estPill.className = "pill pill-success mono";
      }
      if (runtimeHint) runtimeHint.textContent = "";
      btnInstall.textContent = "直接进入工作台";
    } else {
      if (estPill) {
        estPill.textContent = stats.totalMb > 0 ? `预计下载约 ${stats.totalMb} MB` : "点击「重新扫描」评估缺失组件";
        estPill.className = "pill pill-amber mono";
      }
      if (runtimeHint) {
        runtimeHint.textContent = stats.runtimeMb > 0 ? `含 Python / PyTorch 运行环境约 ${stats.runtimeMb} MB` : "";
      }
      btnInstall.textContent = "一键部署所选环境";
    }
  };

  container.querySelector("#setup-feature-list").addEventListener("change", (ev) => {
    const chk = ev.target.closest(".setup-group-chk");
    if (!chk) return;
    const key = chk.dataset.groupKey;
    if (chk.checked) {
      _setupSelectedGroups.add(key);
      if (key === "target_extract") {
        _setupSelectedGroups.add("diarize");
      }
    } else {
      _setupSelectedGroups.delete(key);
      if (key === "diarize") {
        _setupSelectedGroups.delete("target_extract");
      }
    }
    syncSelectionUI();
  });

  syncSelectionUI();

  const setBusy = (busy) => {
    btnScan.disabled = busy;
    btnInstall.disabled = busy;
    container.querySelectorAll(".setup-group-chk").forEach((chk) => {
      chk.disabled = busy;
    });
    progBox.classList.toggle("is-hidden", !busy && !container.querySelector("#setup-prog-log").textContent);
  };

  container.querySelector("#setup-pick-root").addEventListener("click", async () => {
    try {
      const folder = await api.post("/api/dialog/pick-folder", {
        title: "选择 Voice Extractor 安装/资源根目录",
        initial_dir: rootInput.value,
      });
      if (folder) rootInput.value = folder;
    } catch (err) {
      toast.error(err.message);
    }
  });

  btnScan.addEventListener("click", async () => {
    setBusy(true);
    container.querySelector("#setup-prog-log").textContent = "开始扫描安装目录…\n";
    try {
      await api.post("/api/bootstrap/scan", { install_root: rootInput.value });
    } catch (err) {
      setBusy(false);
      toast.error(`扫描启动失败：${err.message}`);
    }
  });

  btnInstall.addEventListener("click", async () => {
    const selectedGroups = getSelectedGroupKeys();
    setBusy(true);
    container.querySelector("#setup-prog-log").textContent =
      selectedGroups.length === 0 ? "正在以零模型模式进入音频工作台…\n" : "正在启动所选运行环境部署…\n";
    try {
      await api.post("/api/bootstrap/install", {
        install_root: rootInput.value,
        mode: "portable",
        selected_groups: selectedGroups,
      });
    } catch (err) {
      setBusy(false);
      toast.error(`部署启动失败：${err.message}`);
    }
  });

  container.querySelector("#setup-update-btn").addEventListener("click", () => openUpdater());

  const activeBootTask = boot.tasks?.bootstrap_progress;
  if (activeBootTask && activeBootTask.status === "running") {
    setBusy(true);
    const pct = Math.max(0, Math.min(100, Math.round((Number(activeBootTask.progress) || 0) * 100)));
    container.querySelector("#setup-prog-msg").textContent = activeBootTask.message || "正在执行…";
    container.querySelector("#setup-prog-pct").textContent = `${pct}%`;
    container.querySelector("#setup-prog-fill").style.width = `${pct}%`;
  }

  if (!_setupBound) {
    _setupBound = true;
    bus.on("bootstrap_progress", async (ev) => {
      if (store.activeView !== "setup") return;
      const box = container.querySelector("#setup-progress-box");
      const msgEl = container.querySelector("#setup-prog-msg");
      const pctEl = container.querySelector("#setup-prog-pct");
      const fillEl = container.querySelector("#setup-prog-fill");
      const logEl = container.querySelector("#setup-prog-log");
      if (!box) return;

      box.classList.remove("is-hidden");
      const pct = Math.max(0, Math.min(100, Math.round((Number(ev.progress) || 0) * 100)));
      if (msgEl) msgEl.textContent = ev.message || "";
      if (pctEl) pctEl.textContent = `${pct}%`;
      if (fillEl) fillEl.style.width = `${pct}%`;
      if (logEl && ev.message) {
        logEl.textContent += `${ev.message}\n`;
        logEl.scrollTop = logEl.scrollHeight;
      }

      if (ev.status === "complete") {
        const zeroEntry = Boolean(ev.result?.zero_model_entry);
        toast.success(
          zeroEntry
            ? "已跳过模型下载，正在进入音频工作台…"
            : ev.result?.status === "ready"
            ? "运行环境已就绪，正在进入工作台…"
            : "环境扫描完成"
        );
        await refreshBootstrap({ fromSetup: true, zeroModelEntry: zeroEntry });
      } else if (ev.status === "error") {
        const sBtn = container.querySelector("#setup-scan-btn");
        const iBtn = container.querySelector("#setup-install-btn");
        if (sBtn) sBtn.disabled = false;
        if (iBtn) iBtn.disabled = false;
        container.querySelectorAll(".setup-group-chk").forEach((chk) => {
          chk.disabled = false;
        });
        toast.error(`环境初始化失败：${ev.error || ev.message}`, 7000);
      }
    });
  }
}

// ============================================================================
// 1. Settings View (偏好设置)
// ============================================================================

export function initSettingsView(container, ctx) {
  const {
    api,
    bus,
    store,
    toast,
    modal,
    escapeHtml,
    backgroundUrl,
    APPEARANCE_DEFAULTS = {
      accent_color: "#E5A54B",
      wave_color: "#8BA3C7",
      backdrop_color: "#111317",
      panel_color: "#181B21",
      text_color: "#EEF1F6",
      bg_opacity: 0.85,
      panel_opacity: 0.76,
      bg_blur: 2,
      bg_brightness: 0.78,
    },
    CONTRAST_TEXT_LIGHT = "#EEF1F6",
    CONTRAST_TEXT_DARK = "#181A1F",
    derivePanelHex,
    contrastRatio,
    resolveAppearanceColors,
    applyAppearance,
    syncSettings,
    updateSettings,
    openUpdater,
    getFeatureGroups,
    openInstallModal,
  } = ctx;

  let themePresets = [];
  let selectedPresetFile = "";

  container.innerHTML = `
    <div class="settings-scroll">
      <div class="settings-container">
        <!-- Appearance, Custom Background & Color Palette -->
        <section class="settings-group">
          <div class="settings-group-title">外观、自定义背景与配色</div>

          <div class="settings-subsection">
            <div class="settings-subhead">
              <span class="settings-row-label">自由配色</span>
              <button class="btn btn-xs btn-ghost" id="set-reset-colors" type="button">恢复默认配色</button>
            </div>
            <div class="custom-color-bar">
              <label class="color-picker-chip" for="set-accent-color" title="主强调色">
                <span class="color-swatch-wrap">
                  <input class="color-swatch-input" id="set-accent-color" type="color" value="#E5A54B" aria-label="主强调色" />
                </span>
                <span class="color-picker-meta">
                  <span class="color-picker-label">主强调色</span>
                  <span class="color-picker-hex mono" id="set-accent-hex">#E5A54B</span>
                </span>
              </label>
              <label class="color-picker-chip" for="set-wave-color" title="波形主色">
                <span class="color-swatch-wrap">
                  <input class="color-swatch-input" id="set-wave-color" type="color" value="#8BA3C7" aria-label="波形主色" />
                </span>
                <span class="color-picker-meta">
                  <span class="color-picker-label">波形主色</span>
                  <span class="color-picker-hex mono" id="set-wave-hex">#8BA3C7</span>
                </span>
              </label>
              <label class="color-picker-chip" for="set-backdrop-color" title="背板底色">
                <span class="color-swatch-wrap">
                  <input class="color-swatch-input" id="set-backdrop-color" type="color" value="#111317" aria-label="背板底色" />
                </span>
                <span class="color-picker-meta">
                  <span class="color-picker-label">背板底色</span>
                  <span class="color-picker-hex mono" id="set-backdrop-hex">#111317</span>
                </span>
              </label>
              <label class="color-picker-chip" for="set-panel-color" title="面板底色">
                <span class="color-swatch-wrap">
                  <input class="color-swatch-input" id="set-panel-color" type="color" value="#181B21" aria-label="面板底色" />
                </span>
                <span class="color-picker-meta">
                  <span class="color-picker-label">面板底色</span>
                  <span class="color-picker-hex mono" id="set-panel-hex">#181B21</span>
                </span>
              </label>
              <label class="color-picker-chip" for="set-text-color" title="文字主色">
                <span class="color-swatch-wrap">
                  <input class="color-swatch-input" id="set-text-color" type="color" value="#EEF1F6" aria-label="文字主色" />
                </span>
                <span class="color-picker-meta">
                  <span class="color-picker-label">文字主色</span>
                  <span class="color-picker-hex mono" id="set-text-hex">#EEF1F6</span>
                </span>
              </label>
            </div>
          </div>

          <div class="settings-subsection">
            <div class="settings-subhead">
              <span class="settings-row-label">自定义背景图片</span>
            </div>
            <div class="bg-manager-card">
              <div class="bg-thumb-box" id="set-bg-thumb-box">
                <img class="bg-thumb-img is-hidden" id="set-bg-thumb" alt="当前自定义背景预览" />
                <div class="bg-thumb-empty" id="set-bg-empty">
                  <svg width="22" height="22" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                    <rect x="3" y="4.5" width="18" height="15" rx="2.5" stroke="currentColor" stroke-width="1.5"/>
                    <circle cx="8.5" cy="9.5" r="1.5" fill="currentColor"/>
                    <path d="M4.5 17l5-5 3.2 3.2 2.6-2.4L19.5 17" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
                  </svg>
                  <span>未设置背景图</span>
                </div>
                <span class="bg-paused-badge is-hidden" id="set-bg-paused-badge">已暂停</span>
              </div>
              <div class="bg-controls-col">
                <div class="bg-status-line">
                  <span class="settings-row-label truncate" id="set-bg-filename" style="font-size:12.5px;">未选择图片</span>
                </div>
                <div class="bg-actions-row">
                  <button class="btn btn-sm btn-accent-soft" id="set-bg-pick" type="button">选择背景图片</button>
                  <label class="check-label" id="set-bg-enabled-wrap"><input type="checkbox" id="set-bg-enabled" disabled /><span>启用背景</span></label>
                  <button class="btn btn-sm btn-ghost" id="set-bg-clear" type="button" disabled>清除背景</button>
                </div>
              </div>
            </div>

            <div class="bg-sliders-list" id="set-bg-sliders">
              <div class="bg-slider-row">
                <div class="bg-slider-head">
                  <span class="settings-row-label" style="font-size:12px;">背景不透明度</span>
                  <span class="mono bg-slider-val" id="set-bg-opacity-val">85%</span>
                </div>
                <input class="slider" id="set-bg-opacity" type="range" min="0.05" max="1.00" step="0.01" value="0.85" />
              </div>
              <div class="bg-slider-row">
                <div class="bg-slider-head">
                  <span class="settings-row-label" style="font-size:12px;">背景柔和模糊</span>
                  <span class="mono bg-slider-val" id="set-bg-blur-val">2px</span>
                </div>
                <input class="slider" id="set-bg-blur" type="range" min="0" max="24" step="0.5" value="2" />
              </div>
              <div class="bg-slider-row">
                <div class="bg-slider-head">
                  <span class="settings-row-label" style="font-size:12px;">背景亮度</span>
                  <span class="mono bg-slider-val" id="set-bg-brightness-val">78%</span>
                </div>
                <input class="slider" id="set-bg-brightness" type="range" min="0.20" max="1.00" step="0.01" value="0.78" />
              </div>
              <div class="bg-slider-row">
                <div class="bg-slider-head">
                  <span class="settings-row-label" style="font-size:12px;">面板不透明度</span>
                  <span class="mono bg-slider-val" id="set-panel-opacity-val">76%</span>
                </div>
                <input class="slider" id="set-panel-opacity" type="range" min="0.45" max="0.96" step="0.01" value="0.76" />
              </div>
            </div>
          </div>

          <div class="settings-subsection">
            <div class="settings-subhead">
              <span class="settings-row-label">主题预设</span>
            </div>
            <div class="theme-preset-bar" id="set-theme-preset-bar">
              <div class="theme-preset-select-wrap">
                <select class="select select-sm theme-preset-select is-empty" id="set-theme-preset-select" aria-label="本地主题预设文件" disabled>
                  <option value="">暂无本地预设文件</option>
                </select>
              </div>
              <div class="theme-preset-actions">
                <button class="btn btn-sm btn-accent-soft" id="set-theme-save" type="button">存为预设</button>
                <button class="btn btn-sm btn-ghost" id="set-theme-import" type="button">导入 .json</button>
                <button class="btn btn-sm btn-ghost" id="set-theme-export" type="button">导出 .json</button>
                <button class="btn btn-sm btn-danger" id="set-theme-delete" type="button" disabled>删除预设</button>
              </div>
            </div>
          </div>
        </section>

        <!-- Review Defaults -->
        <section class="settings-group">
          <div class="settings-group-title">试听与标注默认行为</div>
          <div class="settings-row">
            <div class="settings-row-info">
              <span class="settings-row-label">默认开启盲听模式</span>
            </div>
            <label class="check-label"><input type="checkbox" id="set-blind" /><span>启用</span></label>
          </div>
          <div class="settings-row">
            <div class="settings-row-info">
              <span class="settings-row-label">打标后自动跳至下一句</span>
            </div>
            <label class="check-label"><input type="checkbox" id="set-autonext" /><span>启用</span></label>
          </div>
          <div class="settings-row">
            <div class="settings-row-info">
              <span class="settings-row-label">收录新句后自动跳至新句</span>
            </div>
            <label class="check-label"><input type="checkbox" id="set-autojump-create" /><span>启用</span></label>
          </div>
          <div class="settings-row">
            <div class="settings-row-info">
              <span class="settings-row-label">多段音频合并方式</span>
            </div>
            <div class="theme-switch-group" id="set-merge-mode-group">
              <button class="theme-opt" data-merge-mode="timeline" type="button">按时间轴跨度</button>
              <button class="theme-opt" data-merge-mode="concat" type="button">直接拼接</button>
            </div>
          </div>
        </section>

        <!-- Extraction Default Parameters -->
        <section class="settings-group">
          <div class="settings-group-title">提取默认参数</div>
          <div class="settings-row">
            <div class="settings-row-info">
              <span class="settings-row-label">默认声纹相似度阈值</span>
            </div>
            <div style="display:flex;align-items:center;gap:10px;width:220px;">
              <input class="slider" id="set-thresh" type="range" min="0.50" max="0.90" step="0.01" style="flex:1;" />
              <span class="mono" id="set-thresh-val" style="width:38px;text-align:right;color:var(--accent);font-weight:600;">0.68</span>
            </div>
          </div>
          <div class="settings-row">
            <div class="settings-row-info">
              <span class="settings-row-label">默认导出采样率</span>
            </div>
            <select class="select select-sm mono" id="set-sr" style="width:140px;">
              <option value="16000">16000 Hz</option>
              <option value="24000">24000 Hz</option>
              <option value="32000">32000 Hz</option>
              <option value="44100">44100 Hz</option>
              <option value="48000">48000 Hz</option>
            </select>
          </div>
          <div class="settings-row">
            <div class="settings-row-info">
              <span class="settings-row-label">默认过滤多人重叠</span>
            </div>
            <label class="check-label"><input type="checkbox" id="set-overlap" /><span>启用</span></label>
          </div>
          <div class="settings-row">
            <div class="settings-row-info">
              <span class="settings-row-label">默认过滤有人唱歌</span>
            </div>
            <label class="check-label"><input type="checkbox" id="set-singing" /><span>启用</span></label>
          </div>
          <div class="settings-row">
            <div class="settings-row-info">
              <span class="settings-row-label">默认启用双路合流追加校验</span>
            </div>
            <label class="check-label"><input type="checkbox" id="set-branch" /><span>启用</span></label>
          </div>
          <div class="settings-row">
            <div class="settings-row-info">
              <span class="settings-row-label">完成后自动清理中间缓存</span>
            </div>
            <label class="check-label"><input type="checkbox" id="set-cleanup" /><span>启用</span></label>
          </div>
        </section>

        <!-- Directories & Work Cache Maintenance -->
        <section class="settings-group">
          <div class="settings-group-head">
            <div class="settings-group-title">工作目录与缓存维护</div>
            <span class="pill mono" id="set-models-badge">已就绪 0/3 组</span>
          </div>
          <div class="path-row">
            <div class="settings-row-info">
              <span class="settings-row-label" style="font-size:12px;">输出目录</span>
              <span class="mono muted truncate" id="set-dir-output" style="font-size:11.5px;">—</span>
            </div>
            <button class="btn btn-xs btn-ghost" id="set-open-output" type="button">打开目录</button>
          </div>
          <div class="path-row">
            <div class="settings-row-info">
              <span class="settings-row-label" style="font-size:12px;">日志目录</span>
              <span class="mono muted truncate" id="set-dir-logs" style="font-size:11.5px;">—</span>
            </div>
            <button class="btn btn-xs btn-ghost" id="set-open-logs" type="button">打开目录</button>
          </div>
          <div class="path-row">
            <div class="settings-row-info">
              <span class="settings-row-label" style="font-size:12px;">临时缓存目录</span>
              <span class="mono muted truncate" id="set-dir-work" style="font-size:11.5px;">—</span>
            </div>
            <button class="btn btn-xs btn-danger" id="set-clear-work" type="button">清理临时缓存</button>
          </div>
          <div class="path-row">
            <div class="settings-row-info">
              <span class="settings-row-label" style="font-size:12px;">AI 模型组件</span>
              <span class="muted truncate" id="set-models-summary" style="font-size:11.5px;">按需查看或补装本地模型</span>
            </div>
            <button class="btn btn-xs btn-ghost" id="set-manage-models" type="button">管理 AI 模型组件</button>
          </div>
        </section>

        <!-- Software Version & Online Updater -->
        <section class="settings-group">
          <div class="settings-group-title">软件版本与在线更新</div>
          <div class="settings-row">
            <div class="settings-row-info">
              <span class="settings-row-label">当前安装版本</span>
              <span class="mono muted" id="set-ver-info" style="font-size:12px;">v—</span>
            </div>
            <button class="btn btn-sm btn-accent-soft" id="set-check-update-btn" type="button">立即检查更新</button>
          </div>
          <div class="settings-row">
            <div class="settings-row-info">
              <span class="settings-row-label">启动时自动检查更新</span>
            </div>
            <label class="check-label"><input type="checkbox" id="set-auto-update" /><span>启用</span></label>
          </div>
        </section>
      </div>
    </div>
  `;

  function _formatBlurPx(v) {
    const num = Math.max(0, Math.min(24, Number(v) || 0));
    return Math.abs(num - Math.round(num)) < 1e-4 ? `${Math.round(num)}px` : `${num.toFixed(1)}px`;
  }

  function _resolveColors(settings = store.settings) {
    if (typeof resolveAppearanceColors === "function") {
      return resolveAppearanceColors(settings);
    }
    return {
      accentHex: String(settings.accent_color || APPEARANCE_DEFAULTS.accent_color).toUpperCase(),
      waveHex: String(settings.wave_color || APPEARANCE_DEFAULTS.wave_color).toUpperCase(),
      backdropHex: String(settings.backdrop_color || APPEARANCE_DEFAULTS.backdrop_color).toUpperCase(),
      panelHex: String(settings.panel_color || APPEARANCE_DEFAULTS.panel_color).toUpperCase(),
      textHex: String(settings.text_color || APPEARANCE_DEFAULTS.text_color).toUpperCase(),
      defaultTextHex: CONTRAST_TEXT_LIGHT,
      hasExplicitPanel: Boolean(settings.panel_color),
      isLight: false,
      theme: "dark",
    };
  }

  function syncUI() {
    const s = store.settings;

    // 5 free color pickers synced with resolved palette
    const resolved = _resolveColors(s);
    const colorBindings = [
      ["#set-accent-color", "#set-accent-hex", resolved.accentHex],
      ["#set-wave-color", "#set-wave-hex", resolved.waveHex],
      ["#set-backdrop-color", "#set-backdrop-hex", resolved.backdropHex],
      ["#set-panel-color", "#set-panel-hex", resolved.panelHex],
      ["#set-text-color", "#set-text-hex", resolved.textHex],
    ];
    for (const [inputSel, hexSel, hexVal] of colorBindings) {
      const inputEl = container.querySelector(inputSel);
      const hexEl = container.querySelector(hexSel);
      if (inputEl && /^#[0-9A-F]{6}$/.test(hexVal)) inputEl.value = hexVal;
      if (hexEl) hexEl.textContent = hexVal;
    }

    syncPresetControls();

    // Custom background preview & controls
    const hasBg = Boolean(s.has_bg_image);
    const bgEnabled = Boolean(s.bg_enabled);
    const thumbEl = container.querySelector("#set-bg-thumb");
    const emptyEl = container.querySelector("#set-bg-empty");
    const pausedEl = container.querySelector("#set-bg-paused-badge");
    const bgNameEl = container.querySelector("#set-bg-filename");
    const bgEnabledChk = container.querySelector("#set-bg-enabled");
    const bgClearBtn = container.querySelector("#set-bg-clear");

    if (thumbEl && emptyEl) {
      if (hasBg) {
        const nextThumbSrc = backgroundUrl(s.bg_version ?? 0);
        if (thumbEl.dataset.bgSrc !== nextThumbSrc) {
          thumbEl.dataset.bgSrc = nextThumbSrc;
          thumbEl.src = nextThumbSrc;
        }
        thumbEl.classList.remove("is-hidden");
        emptyEl.classList.add("is-hidden");
      } else {
        thumbEl.classList.add("is-hidden");
        delete thumbEl.dataset.bgSrc;
        thumbEl.removeAttribute("src");
        emptyEl.classList.remove("is-hidden");
      }
    }
    if (pausedEl) {
      pausedEl.classList.toggle("is-hidden", !(hasBg && !bgEnabled));
    }
    if (bgNameEl) {
      bgNameEl.textContent = hasBg
        ? `当前背景：${s.bg_image || "自定义背景图片"}`
        : "未选择图片";
    }
    if (bgEnabledChk) {
      bgEnabledChk.disabled = !hasBg;
      bgEnabledChk.checked = hasBg && bgEnabled;
    }
    if (bgClearBtn) {
      bgClearBtn.disabled = !hasBg;
    }

    // Background sliders (4 independent real-time controls)
    const bgOp = Math.max(0.05, Math.min(1.0, Number(s.bg_opacity ?? 0.85)));
    const panelOp = Math.max(0.45, Math.min(0.96, Number(s.panel_opacity ?? 0.76)));
    const bgBlur = Math.max(0, Math.min(24, Number(s.bg_blur ?? 2)));
    const bgBright = Math.max(0.2, Math.min(1.0, Number(s.bg_brightness ?? 0.78)));

    const bgOpSlider = container.querySelector("#set-bg-opacity");
    const opSlider = container.querySelector("#set-panel-opacity");
    const blurSlider = container.querySelector("#set-bg-blur");
    const brightSlider = container.querySelector("#set-bg-brightness");
    if (bgOpSlider) bgOpSlider.value = bgOp.toFixed(2);
    if (opSlider) opSlider.value = panelOp.toFixed(2);
    if (blurSlider) blurSlider.value = String(bgBlur);
    if (brightSlider) brightSlider.value = bgBright.toFixed(2);
    container.querySelector("#set-bg-opacity-val").textContent = `${Math.round(bgOp * 100)}%`;
    container.querySelector("#set-panel-opacity-val").textContent = `${Math.round(panelOp * 100)}%`;
    container.querySelector("#set-bg-blur-val").textContent = _formatBlurPx(bgBlur);
    container.querySelector("#set-bg-brightness-val").textContent = `${Math.round(bgBright * 100)}%`;

    const slidersWrap = container.querySelector("#set-bg-sliders");
    if (slidersWrap) {
      slidersWrap.classList.toggle("is-dimmed", !(hasBg && bgEnabled));
    }

    container.querySelector("#set-blind").checked = Boolean(s.blind_mode);
    container.querySelector("#set-autonext").checked = Boolean(s.auto_next_on_rate);
    container.querySelector("#set-autojump-create").checked = Boolean(s.auto_jump_on_create ?? true);
    const mergeMode = s.merge_audio_mode === "concat" ? "concat" : "timeline";
    container.querySelectorAll("[data-merge-mode]").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.mergeMode === mergeMode);
    });
    const thr = Number(s.speaker_threshold ?? 0.68);
    container.querySelector("#set-thresh").value = thr.toFixed(2);
    container.querySelector("#set-thresh-val").textContent = thr.toFixed(2);
    container.querySelector("#set-sr").value = String(s.export_sample_rate ?? 16000);
    container.querySelector("#set-overlap").checked = Boolean(s.use_overlap_detector);
    container.querySelector("#set-singing").checked = Boolean(s.use_singing_detector);
    container.querySelector("#set-branch").checked = Boolean(s.branch_validation);
    container.querySelector("#set-cleanup").checked = Boolean(s.cleanup_work);
    container.querySelector("#set-auto-update").checked = Boolean(s.check_updates_on_startup);

    const boot = store.bootstrap || {};
    const dirs = boot.directories || {};
    container.querySelector("#set-dir-output").textContent = dirs.output || "—";
    container.querySelector("#set-dir-logs").textContent = dirs.logs || "—";
    container.querySelector("#set-dir-work").textContent = dirs.work || "—";
    container.querySelector("#set-ver-info").textContent = `Voice Extractor v${boot.version || "—"} (Build ${boot.build || "—"})`;

    const groups = typeof getFeatureGroups === "function" ? getFeatureGroups(boot) : [];
    const totalGroups = groups.length || 3;
    const readyGroups = groups.filter((g) => g.ready);
    const badgeEl = container.querySelector("#set-models-badge");
    const summaryEl = container.querySelector("#set-models-summary");
    if (badgeEl) {
      badgeEl.textContent = `已就绪 ${readyGroups.length}/${totalGroups} 组`;
      badgeEl.className = `pill mono ${
        readyGroups.length >= totalGroups ? "pill-success" : readyGroups.length > 0 ? "pill-amber" : ""
      }`.trim();
    }
    if (summaryEl) {
      summaryEl.textContent =
        readyGroups.length >= totalGroups
          ? "全部 AI 模型组件已就绪"
          : readyGroups.length === 0
          ? "尚未安装本地 AI 模型（可按需补装）"
          : `${readyGroups.map((g) => g.label).join(" · ")} 已就绪`;
    }
  }

  async function savePatch(patch, label = "设置已保存") {
    try {
      await updateSettings(patch);
      toast.success(label, 1800);
    } catch {
      syncUI();
    }
  }

  const themePresetSelect = container.querySelector("#set-theme-preset-select");
  const themeSaveBtn = container.querySelector("#set-theme-save");
  const themeImportBtn = container.querySelector("#set-theme-import");
  const themeExportBtn = container.querySelector("#set-theme-export");
  const themeDeleteBtn = container.querySelector("#set-theme-delete");

  function _currentAppearanceSnapshot() {
    const s = store.settings;
    const resolved = _resolveColors(s);
    return {
      theme: resolved.theme,
      accent_color: resolved.accentHex,
      wave_color: resolved.waveHex,
      backdrop_color: resolved.backdropHex,
      panel_color: resolved.panelHex,
      text_color: resolved.textHex,
      bg_opacity: Math.max(0.05, Math.min(1.0, Number(s.bg_opacity ?? APPEARANCE_DEFAULTS.bg_opacity))),
      panel_opacity: Math.max(0.45, Math.min(0.96, Number(s.panel_opacity ?? APPEARANCE_DEFAULTS.panel_opacity))),
      bg_blur: Math.max(0, Math.min(24, Number(s.bg_blur ?? APPEARANCE_DEFAULTS.bg_blur))),
      bg_brightness: Math.max(0.2, Math.min(1.0, Number(s.bg_brightness ?? APPEARANCE_DEFAULTS.bg_brightness))),
    };
  }

  function syncPresetControls() {
    if (!themePresetSelect) return;
    if (!themePresets.length) {
      selectedPresetFile = "";
      themePresetSelect.innerHTML = `<option value="">暂无本地预设文件</option>`;
      themePresetSelect.value = "";
      themePresetSelect.disabled = true;
      themePresetSelect.classList.add("is-empty");
      if (themeDeleteBtn) themeDeleteBtn.disabled = true;
      return;
    }

    if (selectedPresetFile && !themePresets.some((p) => p.file === selectedPresetFile)) {
      selectedPresetFile = "";
    }
    if (!selectedPresetFile && store.settings.accent_preset) {
      const matched = themePresets.find(
        (p) => p.name === store.settings.accent_preset || p.file === store.settings.accent_preset
      );
      if (matched) selectedPresetFile = matched.file;
    }

    const optionsHtml = [
      `<option value="">选择本地预设 (${themePresets.length})…</option>`,
      ...themePresets.map(
        (p) =>
          `<option value="${escapeHtml(p.file)}">${escapeHtml(p.name)}${p.has_bg_image ? " · 含背景图" : ""}</option>`
      ),
    ].join("");
    themePresetSelect.innerHTML = optionsHtml;
    themePresetSelect.value = selectedPresetFile;
    themePresetSelect.disabled = false;
    themePresetSelect.classList.remove("is-empty");
    if (themeDeleteBtn) themeDeleteBtn.disabled = !selectedPresetFile;
  }

  async function refreshThemePresets(preferredFile = null) {
    try {
      const list = await api.get("/api/themes");
      themePresets = Array.isArray(list) ? list : [];
    } catch {
      themePresets = [];
    }
    if (preferredFile !== null) {
      selectedPresetFile = themePresets.some((p) => p.file === preferredFile) ? preferredFile : "";
    }
    syncPresetControls();
  }

  // 5 Free Color Pickers (60fps live preview on input, persist on change + auto text contrast guard)
  const accentColorInput = container.querySelector("#set-accent-color");
  const waveColorInput = container.querySelector("#set-wave-color");
  const backdropColorInput = container.querySelector("#set-backdrop-color");
  const panelColorInput = container.querySelector("#set-panel-color");
  const textColorInput = container.querySelector("#set-text-color");

  const accentHexEl = container.querySelector("#set-accent-hex");
  const waveHexEl = container.querySelector("#set-wave-hex");
  const backdropHexEl = container.querySelector("#set-backdrop-hex");
  const panelHexEl = container.querySelector("#set-panel-hex");
  const textHexEl = container.querySelector("#set-text-hex");

  function _computeContrastGuardedText(nextSettings, baseTextHex) {
    const nextResolved = _resolveColors(nextSettings);
    const ratio = typeof contrastRatio === "function" ? contrastRatio(baseTextHex, nextResolved.panelHex) : 21;
    if (ratio < 3.5) {
      const darkRatio = contrastRatio(CONTRAST_TEXT_DARK, nextResolved.panelHex);
      const lightRatio = contrastRatio(CONTRAST_TEXT_LIGHT, nextResolved.panelHex);
      const textHex = darkRatio >= lightRatio ? CONTRAST_TEXT_DARK : CONTRAST_TEXT_LIGHT;
      return { adjusted: true, textHex, nextResolved };
    }
    return { adjusted: false, textHex: baseTextHex, nextResolved };
  }

  accentColorInput.addEventListener("input", () => {
    const accent = String(accentColorInput.value || APPEARANCE_DEFAULTS.accent_color).toUpperCase();
    accentHexEl.textContent = accent;
    applyAppearance?.({ ...store.settings, accent_color: accent });
  });

  waveColorInput.addEventListener("input", () => {
    const wave = String(waveColorInput.value || APPEARANCE_DEFAULTS.wave_color).toUpperCase();
    waveHexEl.textContent = wave;
    applyAppearance?.({ ...store.settings, wave_color: wave });
  });

  backdropColorInput.addEventListener("input", () => {
    const savedResolved = _resolveColors(store.settings);
    const backdrop = String(backdropColorInput.value || APPEARANCE_DEFAULTS.backdrop_color).toUpperCase();
    backdropHexEl.textContent = backdrop;
    const candidate = { ...store.settings, backdrop_color: backdrop, surface_tint: "" };
    const { textHex, nextResolved } = _computeContrastGuardedText(candidate, savedResolved.textHex);
    if (!savedResolved.hasExplicitPanel) {
      const derivedPanel = typeof derivePanelHex === "function" ? derivePanelHex(backdrop) : nextResolved.panelHex;
      if (/^#[0-9A-F]{6}$/.test(derivedPanel)) panelColorInput.value = derivedPanel;
      panelHexEl.textContent = derivedPanel;
    }
    if (/^#[0-9A-F]{6}$/.test(textHex)) textColorInput.value = textHex;
    textHexEl.textContent = textHex;
    applyAppearance?.({ ...candidate, text_color: textHex, theme: nextResolved.theme });
  });

  panelColorInput.addEventListener("input", () => {
    const savedResolved = _resolveColors(store.settings);
    const panel = String(panelColorInput.value || APPEARANCE_DEFAULTS.panel_color).toUpperCase();
    panelHexEl.textContent = panel;
    const candidate = { ...store.settings, panel_color: panel };
    const { textHex, nextResolved } = _computeContrastGuardedText(candidate, savedResolved.textHex);
    if (/^#[0-9A-F]{6}$/.test(textHex)) textColorInput.value = textHex;
    textHexEl.textContent = textHex;
    applyAppearance?.({ ...candidate, text_color: textHex, theme: nextResolved.theme });
  });

  textColorInput.addEventListener("input", () => {
    const text = String(textColorInput.value || APPEARANCE_DEFAULTS.text_color).toUpperCase();
    textHexEl.textContent = text;
    applyAppearance?.({ ...store.settings, text_color: text });
  });

  accentColorInput.addEventListener("change", () => {
    const accent = String(accentColorInput.value || APPEARANCE_DEFAULTS.accent_color).toUpperCase();
    selectedPresetFile = "";
    savePatch({ accent_preset: "", accent_color: accent }, "主强调色已保存");
  });

  waveColorInput.addEventListener("change", () => {
    const wave = String(waveColorInput.value || APPEARANCE_DEFAULTS.wave_color).toUpperCase();
    selectedPresetFile = "";
    savePatch({ accent_preset: "", wave_color: wave }, "波形主色已保存");
  });

  backdropColorInput.addEventListener("change", () => {
    const savedResolved = _resolveColors(store.settings);
    const backdrop = String(backdropColorInput.value || APPEARANCE_DEFAULTS.backdrop_color).toUpperCase();
    const candidate = { ...store.settings, backdrop_color: backdrop, surface_tint: "" };
    const { adjusted, textHex, nextResolved } = _computeContrastGuardedText(candidate, savedResolved.textHex);
    selectedPresetFile = "";
    const patch = {
      accent_preset: "",
      backdrop_color: backdrop,
      surface_tint: "",
      theme: nextResolved.theme,
    };
    if (adjusted) patch.text_color = textHex;
    savePatch(patch, adjusted ? "背板底色已保存（已自动适配文字对比度）" : "背板底色已保存");
  });

  panelColorInput.addEventListener("change", () => {
    const savedResolved = _resolveColors(store.settings);
    const panel = String(panelColorInput.value || APPEARANCE_DEFAULTS.panel_color).toUpperCase();
    const candidate = { ...store.settings, panel_color: panel };
    const { adjusted, textHex, nextResolved } = _computeContrastGuardedText(candidate, savedResolved.textHex);
    selectedPresetFile = "";
    const patch = {
      accent_preset: "",
      panel_color: panel,
      theme: nextResolved.theme,
    };
    if (adjusted) patch.text_color = textHex;
    savePatch(patch, adjusted ? "面板底色已保存（已自动适配文字对比度）" : "面板底色已保存");
  });

  textColorInput.addEventListener("change", () => {
    const text = String(textColorInput.value || APPEARANCE_DEFAULTS.text_color).toUpperCase();
    selectedPresetFile = "";
    savePatch({ accent_preset: "", text_color: text }, "文字主色已保存");
  });

  container.querySelector("#set-reset-colors").addEventListener("click", () => {
    selectedPresetFile = "";
    savePatch(
      {
        theme: "dark",
        accent_preset: "",
        accent_color: APPEARANCE_DEFAULTS.accent_color,
        wave_color: APPEARANCE_DEFAULTS.wave_color,
        backdrop_color: APPEARANCE_DEFAULTS.backdrop_color,
        panel_color: APPEARANCE_DEFAULTS.panel_color,
        text_color: APPEARANCE_DEFAULTS.text_color,
        surface_tint: "",
        bg_opacity: APPEARANCE_DEFAULTS.bg_opacity,
        panel_opacity: APPEARANCE_DEFAULTS.panel_opacity,
        bg_blur: APPEARANCE_DEFAULTS.bg_blur,
        bg_brightness: APPEARANCE_DEFAULTS.bg_brightness,
      },
      "已恢复默认配色"
    );
  });

  // File-based JSON theme preset bar
  themePresetSelect.addEventListener("change", async () => {
    const file = themePresetSelect.value;
    const preset = themePresets.find((p) => p.file === file);
    if (!file || !preset) {
      selectedPresetFile = "";
      if (themeDeleteBtn) themeDeleteBtn.disabled = true;
      return;
    }
    const prevFile = selectedPresetFile;
    themePresetSelect.disabled = true;
    if (themeDeleteBtn) themeDeleteBtn.disabled = true;
    try {
      const res = await api.post("/api/themes/apply", { file: preset.file });
      if (res?.settings) {
        syncSettings?.(res.settings);
      }
      selectedPresetFile = preset.file;
      syncPresetControls();
      toast.success(`已应用预设「${preset.name}」${res?.preset?.has_bg_image ? "（含背景图）" : ""}`, 2200);
    } catch (err) {
      selectedPresetFile = prevFile;
      toast.error(`应用预设失败：${err.message}`);
      syncPresetControls();
    }
  });

  themeSaveBtn.addEventListener("click", async () => {
    const activePreset = themePresets.find((p) => p.file === selectedPresetFile);
    const rawName = await modal.prompt({
      title: "存为本地主题预设",
      label: "预设名称",
      placeholder: "例如：暖夜琥珀 / 晴昼晴蓝",
      value: activePreset?.name || store.settings.accent_preset || "",
      confirmText: "保存预设",
    });
    if (rawName === null) return;
    const name = rawName.trim();
    if (!name) {
      toast.warn("请输入预设名称");
      return;
    }
    if (name.length > 64) {
      toast.warn("预设名称不能超过 64 个字符");
      return;
    }
    themeSaveBtn.disabled = true;
    try {
      const includeBg = Boolean(store.settings.has_bg_image && store.settings.bg_enabled);
      const saved = await api.post("/api/themes/save", {
        name,
        ..._currentAppearanceSnapshot(),
        include_background: includeBg,
        bg_enabled: includeBg,
      });
      await updateSettings({ accent_preset: saved.file }, { silent: true }).catch(() => {});
      await refreshThemePresets(saved.file);
      toast.success(`预设「${saved.name}」已保存${saved.has_bg_image ? "（含背景图）" : ""}`, 2200);
    } catch (err) {
      toast.error(`保存预设失败：${err.message}`);
    } finally {
      themeSaveBtn.disabled = false;
    }
  });

  themeImportBtn.addEventListener("click", async () => {
    themeImportBtn.disabled = true;
    try {
      const picked = await api.post("/api/dialog/pick-files", {
        kind: "json",
        title: "导入主题预设文件 (.json)",
        multiple: false,
      });
      const chosenPath = Array.isArray(picked) ? picked[0] : typeof picked === "string" ? picked : "";
      if (!chosenPath) return;
      const res = await api.post("/api/themes/import", { path: chosenPath });
      if (res?.settings) {
        syncSettings?.(res.settings);
      }
      const imported = res?.preset || null;
      await refreshThemePresets(imported?.file || null);
      toast.success(
        imported?.name
          ? `已导入并应用预设「${imported.name}」${imported.has_bg_image ? "（含背景图）" : ""}`
          : "主题预设已导入并应用",
        2400
      );
    } catch (err) {
      toast.error(`导入预设失败：${err.message}`);
    } finally {
      themeImportBtn.disabled = false;
    }
  });

  themeExportBtn.addEventListener("click", async () => {
    themeExportBtn.disabled = true;
    try {
      const activePreset = themePresets.find((p) => p.file === selectedPresetFile);
      const destPath = await api.post("/api/dialog/save-file", {
        kind: "json",
        title: "导出主题预设文件 (.json)",
        default_ext: ".json",
        initial_file: activePreset?.file || "voice_extractor_theme.json",
      });
      if (!destPath) return;
      const fileStem = String(destPath).replace(/\\/g, "/").split("/").pop().replace(/\.json$/i, "").trim();
      const exportName = (activePreset?.name || store.settings.accent_preset || fileStem || "voice_extractor_theme").slice(0, 64);
      const includeBg = Boolean(store.settings.has_bg_image && store.settings.bg_enabled);
      const res = await api.post("/api/themes/export", {
        path: destPath,
        name: exportName,
        ..._currentAppearanceSnapshot(),
        include_background: includeBg,
        bg_enabled: includeBg,
      });
      toast.success(
        res?.has_bg_image ? "主题预设（含背景图）已导出为单个 JSON 文件" : "主题预设已导出为 JSON",
        2400
      );
    } catch (err) {
      toast.error(`导出预设失败：${err.message}`);
    } finally {
      themeExportBtn.disabled = false;
    }
  });

  themeDeleteBtn.addEventListener("click", async () => {
    const target = themePresets.find((p) => p.file === selectedPresetFile);
    if (!target) return;
    const extraBgNote = target.has_bg_image
      ? "\n同时将一并清理该预设的本地图片副本（不影响当前已启用的背景）。"
      : "";
    const ok = await modal.confirm({
      title: "删除本地主题预设",
      message: `确定永久删除本地预设「${target.name}」(${target.file})？\n当前生效的外观配色不会被重置。${extraBgNote}`,
      confirmText: "删除预设",
      danger: true,
    });
    if (!ok) return;
    themeDeleteBtn.disabled = true;
    try {
      await api.post("/api/themes/delete", { file: target.file });
      if (store.settings.accent_preset === target.name || store.settings.accent_preset === target.file) {
        await updateSettings({ accent_preset: "" }, { silent: true }).catch(() => {});
      }
      selectedPresetFile = "";
      await refreshThemePresets("");
      toast.success(`已删除预设「${target.name}」`, 2000);
    } catch (err) {
      toast.error(`删除预设失败：${err.message}`);
      syncPresetControls();
    }
  });

  // Custom Background Picker / Toggle / Clear
  const bgPickBtn = container.querySelector("#set-bg-pick");
  const bgClearBtn = container.querySelector("#set-bg-clear");
  const bgEnabledChk = container.querySelector("#set-bg-enabled");

  bgPickBtn.addEventListener("click", async () => {
    bgPickBtn.disabled = true;
    try {
      const picked = await api.post("/api/dialog/pick-files", {
        kind: "image",
        title: "选择自定义背景图片",
        multiple: false,
      });
      const chosenPath = Array.isArray(picked) ? picked[0] : typeof picked === "string" ? picked : "";
      if (!chosenPath) return;
      const saved = await api.post("/api/background/set", { path: chosenPath });
      syncSettings?.(saved);
      toast.success("自定义背景已导入并生效", 2400);
    } catch (err) {
      toast.error(`设置背景失败：${err.message}`);
    } finally {
      bgPickBtn.disabled = false;
    }
  });

  bgEnabledChk.addEventListener("change", (ev) => {
    const enabled = ev.target.checked;
    savePatch({ bg_enabled: enabled }, enabled ? "已启用自定义背景" : "已暂停自定义背景");
  });

  bgClearBtn.addEventListener("click", async () => {
    bgClearBtn.disabled = true;
    try {
      const saved = await api.post("/api/background/clear", {});
      syncSettings?.(saved);
      toast.success("已清除自定义背景", 2000);
    } catch (err) {
      toast.error(`清除背景失败：${err.message}`);
      syncUI();
    }
  });

  // Real-time Background Appearance Sliders (60fps preview on input, persist on change)
  const bgOpInput = container.querySelector("#set-bg-opacity");
  const panelOpInput = container.querySelector("#set-panel-opacity");
  const bgBlurInput = container.querySelector("#set-bg-blur");
  const bgBrightInput = container.querySelector("#set-bg-brightness");

  const previewBgSliders = () => {
    const bg_opacity = Number(bgOpInput.value);
    const panel_opacity = Number(panelOpInput.value);
    const bg_blur = Number(bgBlurInput.value);
    const bg_brightness = Number(bgBrightInput.value);
    container.querySelector("#set-bg-opacity-val").textContent = `${Math.round(bg_opacity * 100)}%`;
    container.querySelector("#set-panel-opacity-val").textContent = `${Math.round(panel_opacity * 100)}%`;
    container.querySelector("#set-bg-blur-val").textContent = _formatBlurPx(bg_blur);
    container.querySelector("#set-bg-brightness-val").textContent = `${Math.round(bg_brightness * 100)}%`;
    applyAppearance?.({
      ...store.settings,
      bg_opacity,
      panel_opacity,
      bg_blur,
      bg_brightness,
    });
  };

  bgOpInput.addEventListener("input", previewBgSliders);
  panelOpInput.addEventListener("input", previewBgSliders);
  bgBlurInput.addEventListener("input", previewBgSliders);
  bgBrightInput.addEventListener("input", previewBgSliders);

  bgOpInput.addEventListener("change", () => {
    savePatch({ bg_opacity: Number(bgOpInput.value) }, "背景不透明度已保存");
  });
  panelOpInput.addEventListener("change", () => {
    savePatch({ panel_opacity: Number(panelOpInput.value) }, "面板不透明度已保存");
  });
  bgBlurInput.addEventListener("change", () => {
    savePatch({ bg_blur: Number(bgBlurInput.value) }, "背景柔和模糊已保存");
  });
  bgBrightInput.addEventListener("change", () => {
    savePatch({ bg_brightness: Number(bgBrightInput.value) }, "背景亮度已保存");
  });

  const bindCheck = (sel, key) => {
    container.querySelector(sel).addEventListener("change", (ev) => {
      savePatch({ [key]: ev.target.checked });
    });
  };
  bindCheck("#set-blind", "blind_mode");
  bindCheck("#set-autonext", "auto_next_on_rate");
  bindCheck("#set-autojump-create", "auto_jump_on_create");

  container.querySelector("#set-merge-mode-group").addEventListener("click", (ev) => {
    const btn = ev.target.closest("[data-merge-mode]");
    if (!btn) return;
    const mode = btn.dataset.mergeMode === "concat" ? "concat" : "timeline";
    savePatch(
      { merge_audio_mode: mode },
      mode === "timeline" ? "多段合并方式已设为「按时间轴跨度」" : "多段合并方式已设为「直接拼接」"
    );
  });
  bindCheck("#set-overlap", "use_overlap_detector");
  bindCheck("#set-singing", "use_singing_detector");
  bindCheck("#set-branch", "branch_validation");
  bindCheck("#set-cleanup", "cleanup_work");
  bindCheck("#set-auto-update", "check_updates_on_startup");

  const thrInput = container.querySelector("#set-thresh");
  thrInput.addEventListener("input", () => {
    container.querySelector("#set-thresh-val").textContent = Number(thrInput.value).toFixed(2);
  });
  thrInput.addEventListener("change", () => {
    savePatch({ speaker_threshold: Number(thrInput.value) });
  });

  container.querySelector("#set-sr").addEventListener("change", (ev) => {
    savePatch({ export_sample_rate: Number(ev.target.value) });
  });

  container.querySelector("#set-open-output").addEventListener("click", async () => {
    const p = store.bootstrap?.directories?.output;
    if (p) api.post("/api/open-path", { path: p }).catch((e) => toast.error(e.message));
  });

  container.querySelector("#set-open-logs").addEventListener("click", async () => {
    const p = store.bootstrap?.directories?.logs;
    if (p) api.post("/api/open-path", { path: p }).catch((e) => toast.error(e.message));
  });

  container.querySelector("#set-clear-work").addEventListener("click", async () => {
    const workDir = store.bootstrap?.directories?.work || "work";
    const ok = await modal.confirm({
      title: "清理临时缓存",
      message: `确认清空目录 ${workDir} 中的临时文件？`,
      confirmText: "确认清理",
      danger: true,
    });
    if (!ok) return;
    try {
      const res = await api.post("/api/maintenance/clear-work", {});
      toast.success(`缓存清理完成，共移除 ${res.removed || 0} 项`);
    } catch (err) {
      toast.error(`清理失败：${err.message}`);
    }
  });

  container.querySelector("#set-manage-models").addEventListener("click", () => openInstallModal?.());
  container.querySelector("#set-check-update-btn").addEventListener("click", () => openUpdater());

  bus.on("settings:change", syncUI);
  bus.on("bootstrap:updated", syncUI);
  syncUI();
  refreshThemePresets();

  return {
    onActivate: () => {
      syncUI();
      refreshThemePresets();
    },
  };
}

// ============================================================================
// 2. Online Updater Modal (callable from Header, Settings & Setup Gate)
// ============================================================================

export async function openUpdaterModal(ctx) {
  const { api, bus, toast, modal, escapeHtml, setUpdateIndicator } = ctx;

  let unsub = null;
  let closed = false;
  let checkSeq = 0;

  const cleanupSub = () => {
    if (unsub) {
      unsub();
      unsub = null;
    }
  };

  const handle = modal.open({
    title: "软件在线更新",
    size: "lg",
    bodyHtml: `
      <div class="updater-loading">
        <span class="studio-spinner" aria-hidden="true"></span>
        <div class="updater-loading-text">正在连接更新服务器检查最新版本…</div>
      </div>
    `,
    footerButtons: [{ label: "关闭", className: "btn-ghost" }],
    onClose: () => {
      closed = true;
      checkSeq += 1;
      cleanupSub();
    },
  });
  if (!handle) return;

  const setSimpleFooter = (extraButtons = []) => {
    if (!handle.footer) return;
    handle.footer.innerHTML = "";
    const closeBtn = document.createElement("button");
    closeBtn.type = "button";
    closeBtn.className = "btn btn-ghost";
    closeBtn.textContent = "关闭";
    closeBtn.addEventListener("click", handle.close);
    handle.footer.append(closeBtn, ...extraButtons);
  };

  const runCheck = async () => {
    const seq = ++checkSeq;
    cleanupSub();
    handle.body.innerHTML = `
      <div class="updater-loading">
        <span class="studio-spinner" aria-hidden="true"></span>
        <div class="updater-loading-text">正在连接更新服务器检查最新版本…</div>
      </div>
    `;
    setSimpleFooter();

    let info = null;
    try {
      info = await api.get("/api/updates/check");
      if (closed || seq !== checkSeq) return;
      setUpdateIndicator(Boolean(info.has_update), info);
    } catch (err) {
      if (closed || seq !== checkSeq) return;
      const errText = err?.message || "无法连接更新服务器";
      handle.body.innerHTML = `
        <div class="updater-error-box">
          <div class="updater-error-info">
            <div class="updater-error-title">检查更新失败</div>
            <div class="updater-error-msg">${escapeHtml(errText)}</div>
            <div class="muted" style="font-size:11.5px;">请检查网络连接或稍后重试。</div>
          </div>
          <button class="btn btn-primary" id="upd-retry-btn" type="button">重新检查</button>
        </div>
      `;
      handle.body.querySelector("#upd-retry-btn")?.addEventListener("click", () => {
        runCheck();
      });
      setSimpleFooter();
      return;
    }

    const changed = Array.isArray(info.changed_files) ? info.changed_files : [];
    const removed = Array.isArray(info.removed_files) ? info.removed_files : [];
    const changelog = Array.isArray(info.changelog) ? info.changelog : [];

    if (!info.has_update) {
      handle.body.innerHTML = `
        <div style="display:flex;align-items:center;justify-content:space-between;padding:12px 14px;border-radius:var(--radius-md);background:var(--sem-correct-soft);border:1px solid rgba(52,179,126,0.35);">
          <div>
            <div style="font-weight:650;color:var(--sem-correct);">当前已是最新版本</div>
            <div class="mono muted" style="font-size:11.5px;margin-top:2px;">v${escapeHtml(info.current_version)} (Build ${escapeHtml(info.current_build)})</div>
          </div>
          <span class="pill pill-success">最新</span>
        </div>
      `;
      const recheckBtn = document.createElement("button");
      recheckBtn.type = "button";
      recheckBtn.className = "btn btn-sm";
      recheckBtn.textContent = "重新检查";
      recheckBtn.addEventListener("click", () => runCheck());
      setSimpleFooter([recheckBtn]);
      return;
    }

    handle.body.innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;">
        <div>
          <div style="font-size:14px;font-weight:650;">发现可用更新：v${escapeHtml(info.remote_version)}</div>
          <div class="mono muted" style="font-size:11.5px;margin-top:2px;">
            当前 v${escapeHtml(info.current_version)} (${escapeHtml(info.current_build)}) / 最新 v${escapeHtml(info.remote_version)} (${escapeHtml(info.remote_build)})
            ${info.published_at ? ` · ${escapeHtml(info.published_at)}` : ""}
          </div>
        </div>
        <span class="pill pill-amber mono">下载大小 ${escapeHtml(info.download_size || "0 B")}</span>
      </div>

      ${
        changelog.length
          ? `<div>
              <div style="font-size:12px;font-weight:600;margin-bottom:5px;">更新日志</div>
              <ul style="margin:0;padding-left:18px;color:var(--text-secondary);font-size:12.5px;display:flex;flex-direction:column;gap:3px;">
                ${changelog.map((line) => `<li>${escapeHtml(line)}</li>`).join("")}
              </ul>
            </div>`
          : ""
      }

      ${
        info.exe_update
          ? `<div class="pill pill-info" style="align-self:flex-start;">包含启动器 EXE 更新 (v${escapeHtml(info.exe_update.version)})</div>`
          : ""
      }

      ${
        changed.length || removed.length
          ? `<div>
              <div style="font-size:12px;font-weight:600;margin-bottom:5px;">文件变更清单（+${changed.length} 更新 / -${removed.length} 清理）</div>
              <div class="update-file-list">
                ${changed.map((f) => `<div><span style="color:var(--accent);">[${escapeHtml(f.action || "modify")}]</span> ${escapeHtml(f.path)}</div>`).join("")}
                ${removed.map((p) => `<div><span style="color:var(--sem-wrong);">[remove]</span> ${escapeHtml(p)}</div>`).join("")}
              </div>
            </div>`
          : ""
      }

      <div id="upd-prog-wrap" class="is-hidden" style="display:flex;flex-direction:column;gap:6px;">
        <div style="display:flex;justify-content:space-between;font-size:12px;">
          <span id="upd-prog-msg">正在准备下载…</span>
          <span class="mono" id="upd-prog-pct" style="color:var(--accent);">0%</span>
        </div>
        <div class="progress-track"><div class="progress-fill" id="upd-prog-fill"></div></div>
      </div>
    `;

    // Rebuild modal footer with Apply button
    if (handle.footer) {
      handle.footer.innerHTML = "";
      const closeBtn = document.createElement("button");
      closeBtn.type = "button";
      closeBtn.className = "btn btn-ghost";
      closeBtn.textContent = "稍后再说";
      closeBtn.addEventListener("click", handle.close);

      const applyNoRestart = document.createElement("button");
      applyNoRestart.type = "button";
      applyNoRestart.className = "btn";
      applyNoRestart.textContent = "仅下载并应用";

      const applyRestart = document.createElement("button");
      applyRestart.type = "button";
      applyRestart.className = "btn btn-primary";
      applyRestart.textContent = "下载更新并重启";

      const triggerApply = async (relaunch) => {
        applyRestart.disabled = true;
        applyNoRestart.disabled = true;
        closeBtn.disabled = true;
        const wrap = handle.body.querySelector("#upd-prog-wrap");
        wrap?.classList.remove("is-hidden");

        cleanupSub();
        unsub = bus.on("update_progress", (ev) => {
          if (closed) return;
          const pct = Math.max(0, Math.min(100, Math.round((Number(ev.progress) || 0) * 100)));
          const msgEl = handle.body.querySelector("#upd-prog-msg");
          const pctEl = handle.body.querySelector("#upd-prog-pct");
          const fillEl = handle.body.querySelector("#upd-prog-fill");
          if (msgEl) msgEl.textContent = ev.message || "";
          if (pctEl) pctEl.textContent = `${pct}%`;
          if (fillEl) fillEl.style.width = `${pct}%`;

          if (ev.status === "complete") {
            closeBtn.disabled = false;
            closeBtn.textContent = "完成";
            setUpdateIndicator(false);
            if (relaunch) {
              if (msgEl) msgEl.textContent = "更新已应用，程序正在重启…";
              toast.success("更新已完成，正在重新启动 Voice Extractor Studio", 6000);
            } else {
              if (msgEl) msgEl.textContent = "更新已成功写入，下次重启软件即可生效。";
              toast.success("更新已应用，请重启应用以加载最新版本", 6000);
            }
          } else if (ev.status === "error") {
            applyRestart.disabled = false;
            applyNoRestart.disabled = false;
            closeBtn.disabled = false;
            toast.error(`更新失败：${ev.error || ev.message}`, 7000);
          }
        });

        try {
          await api.post("/api/updates/apply", { relaunch });
        } catch (err) {
          if (closed) return;
          applyRestart.disabled = false;
          applyNoRestart.disabled = false;
          closeBtn.disabled = false;
          toast.error(`启动更新失败：${err.message}`);
        }
      };

      applyNoRestart.addEventListener("click", () => triggerApply(false));
      applyRestart.addEventListener("click", () => triggerApply(true));

      handle.footer.append(closeBtn, applyNoRestart, applyRestart);
    }
  };

  await runCheck();
}
