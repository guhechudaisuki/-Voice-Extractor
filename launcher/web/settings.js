/**
 * Voice Extractor Studio — Settings View (偏好设置), Setup Gate & Online Updater Modal
 */

// ============================================================================
// Runtime Profile Helpers (CUDA 11.8 Standard / CUDA 12.8 RTX 50 Blackwell)
// ============================================================================

const DEFAULT_RUNTIME_PROFILES = [
  {
    id: "cu118",
    label: "标准版（CUDA 11.8 · Python 3.9）",
    short_label: "标准版 CUDA 11.8",
    description: "适用于 GTX / RTX 20 / 30 / 40 系显卡及通用环境",
    estimated_download_mb: 2650,
  },
  {
    id: "cu128",
    label: "RTX 50 系专版（CUDA 12.8 · Python 3.11）",
    short_label: "50系专版 CUDA 12.8",
    description: "针对 RTX 50 系（Blackwell）提供的 CUDA 12.8 专用加速环境",
    estimated_download_mb: 3100,
  },
];

function _getRuntimeCompat(source) {
  if (!source || typeof source !== "object") return null;
  const direct = source.runtime_compat;
  if (direct && typeof direct === "object") return direct;
  const nested = source.inspection?.runtime_compat;
  if (nested && typeof nested === "object") return nested;
  return null;
}

function _getRuntimeProfiles(compat) {
  const raw = Array.isArray(compat?.available_profiles) && compat.available_profiles.length
    ? compat.available_profiles
    : null;
  const fallbackById = new Map(DEFAULT_RUNTIME_PROFILES.map((p) => [p.id, p]));
  if (!raw) return DEFAULT_RUNTIME_PROFILES.map((p) => ({ ...p }));
  return raw
    .filter((p) => p && typeof p === "object" && p.id)
    .map((p) => {
      const fb = fallbackById.get(p.id) || {};
      return {
        id: String(p.id),
        label: String(p.label || fb.label || p.id),
        short_label: String(p.short_label || fb.short_label || p.label || p.id),
        description: String(p.description || fb.description || ""),
        estimated_download_mb: Number(p.estimated_download_mb || fb.estimated_download_mb || 0),
      };
    });
}

function _findRuntimeProfile(compat, profileId) {
  if (!profileId) return null;
  return _getRuntimeProfiles(compat).find((p) => p.id === profileId) || null;
}

function _formatComputeCap(cap) {
  const raw = String(cap || "").trim();
  if (!raw) return "";
  if (/^sm_/i.test(raw)) return raw.toLowerCase();
  const match = raw.match(/^(\d+)\.(\d+)$/);
  if (match) return `sm_${match[1]}${match[2]}`;
  return raw;
}

function _formatBytesReadable(bytes) {
  const num = Number(bytes || 0);
  if (!Number.isFinite(num) || num <= 0) return "";
  if (num >= 1024 ** 3) return `${(num / 1024 ** 3).toFixed(2)} GB`;
  if (num >= 1024 ** 2) return `${(num / 1024 ** 2).toFixed(1)} MB`;
  if (num >= 1024) return `${(num / 1024).toFixed(0)} KB`;
  return `${Math.round(num)} B`;
}

function _formatMbReadable(mb) {
  const num = Number(mb || 0);
  if (!Number.isFinite(num) || num <= 0) return "";
  if (num >= 1024) return `${(num / 1024).toFixed(2)} GB`;
  return `${Math.round(num)} MB`;
}

function _getInstalledShortLabel(compat, boot = null) {
  if (compat) {
    const id = String(compat.installed_profile || "").trim();
    const matched = _findRuntimeProfile(compat, id);
    if (matched) return matched.short_label;
    if (id === "cpu") return "仅 CPU 运行环境";
    if (id === "none") return "未安装运行库";
    if (compat.installed_label) return String(compat.installed_label);
    if (compat.cuda_build) return `CUDA ${compat.cuda_build}`;
    if (id === "unknown") return "自定义运行环境";
  }
  if (boot) {
    if (boot.cuda) return `CUDA ${boot.cuda}`;
    if (boot.runtime?.cuda_available) return "CUDA 已就绪";
    if (boot.runtime?.torch) return "仅 CPU 运行环境";
  }
  return "";
}

function _getInstalledDisplayLine(compat, boot = null) {
  if (compat) {
    const id = String(compat.installed_profile || "").trim();
    const pyVer = String(compat.python_version || "").trim();
    if (id === "none") {
      return pyVer ? `未安装独立运行库 · 系统 Python ${pyVer}` : "尚未安装独立运行库";
    }
    const shortLabel = _getInstalledShortLabel(compat, boot) || compat.installed_label || "自定义运行环境";
    if (pyVer && !shortLabel.includes(pyVer)) {
      return `${shortLabel} · Python ${pyVer}`;
    }
    return shortLabel;
  }
  if (boot) {
    const parts = [];
    if (boot.cuda) parts.push(`CUDA ${boot.cuda}`);
    else if (boot.runtime?.cuda_available) parts.push("CUDA 已就绪");
    else if (boot.runtime?.torch) parts.push("仅 CPU 运行环境");
    if (boot.python) parts.push(String(boot.python));
    if (parts.length) return parts.join(" · ");
  }
  return "尚未检测到 AI 运行环境";
}

function _getRecommendedShortLabel(compat) {
  const recId = compat?.recommended_profile || "cu118";
  const matched = _findRuntimeProfile(compat, recId);
  if (matched) return matched.short_label;
  if (compat?.recommended_label) return String(compat.recommended_label);
  return recId === "cu128" ? "50系专版 CUDA 12.8" : "标准版 CUDA 11.8";
}

function _getGpuSummary(compat, rtMig = null, gpuFallback = null) {
  const nvidia = compat?.nvidia && typeof compat.nvidia === "object" ? compat.nvidia : {};
  const name = String(rtMig?.gpu_name || nvidia.primary_gpu || gpuFallback?.gpu_name || "").trim();
  const capText = _formatComputeCap(rtMig?.compute_cap || nvidia.max_compute_cap || "");
  const driver = String(nvidia.driver_version || gpuFallback?.driver_version || "").trim();
  const hasBlackwell = Boolean(nvidia.has_blackwell);
  return { name, capText, driver, hasBlackwell };
}

function _getMigrationSizeText(info, rtMig, compat) {
  const direct = String(info?.runtime_download_size || "").trim();
  if (direct && direct !== "0 B") return direct;
  const fromBytes = _formatBytesReadable(
    info?.runtime_download_bytes || rtMig?.archive_size || rtMig?.estimated_bytes || 0
  );
  if (fromBytes) return fromBytes;
  const targetMeta = _findRuntimeProfile(compat, rtMig?.to_profile || compat?.recommended_profile);
  const fromMb = _formatMbReadable(targetMeta?.estimated_download_mb || compat?.estimated_download_mb || 0);
  return fromMb || "约 3 GB";
}

function _renderRuntimeMigrationCardHtml({
  rtMig,
  compat,
  sizeText,
  hasCodeUpdate,
  escapeHtml,
}) {
  const driverWarning = String(rtMig?.driver_warning || "").trim();
  const hasDriverWarning = Boolean(driverWarning);
  const gpu = _getGpuSummary(compat, rtMig, null);
  const fromMeta = _findRuntimeProfile(compat, rtMig?.from_profile);
  const toMeta = _findRuntimeProfile(compat, rtMig?.to_profile);
  const fromLabel = String(
    rtMig?.from_label || fromMeta?.label || _getInstalledShortLabel(compat) || "当前运行库"
  );
  const toLabel = String(
    rtMig?.to_label || toMeta?.label || _getRecommendedShortLabel(compat) || "目标运行库"
  );
  const toShort = String(toMeta?.short_label || "");
  const reason = String(rtMig?.reason || compat?.recommendation_reason || "").trim();
  const gpuPillText = gpu.name ? `${gpu.name}${gpu.capText ? ` · ${gpu.capText}` : ""}` : "";

  return `
    <div class="updater-runtime-card ${hasDriverWarning ? "is-warning" : ""}">
      <div class="updater-runtime-head">
        <div class="updater-runtime-title-wrap">
          <svg class="ico updater-runtime-ico" viewBox="0 0 16 16" fill="none" aria-hidden="true">
            <rect x="3.5" y="3.5" width="9" height="9" rx="1.6" stroke="currentColor" stroke-width="1.35"/>
            <rect x="6" y="6" width="4" height="4" rx="0.6" fill="currentColor" opacity="0.85"/>
            <path d="M6 1.5v2M10 1.5v2M6 12.5v2M10 12.5v2M1.5 6h2M1.5 10h2M12.5 6h2M12.5 10h2" stroke="currentColor" stroke-width="1.25" stroke-linecap="round"/>
          </svg>
          <span class="updater-runtime-title">显卡运行库适配升级</span>
        </div>
        <div class="updater-runtime-badges">
          ${gpuPillText ? `<span class="pill mono runtime-gpu-pill" title="${escapeHtml(gpuPillText)}">${escapeHtml(gpuPillText)}</span>` : ""}
          ${sizeText ? `<span class="pill ${hasDriverWarning ? "" : "pill-amber"} mono">运行库约 ${escapeHtml(sizeText)}</span>` : ""}
        </div>
      </div>

      <div class="runtime-flow-badges" aria-label="运行库版本变更">
        <span class="runtime-flow-badge is-from">${escapeHtml(fromLabel)}</span>
        <span class="runtime-flow-arrow" aria-hidden="true">→</span>
        <span class="runtime-flow-badge is-to">${escapeHtml(toLabel)}</span>
      </div>

      ${reason ? `<div class="updater-runtime-reason">${escapeHtml(reason)}</div>` : ""}

      ${
        hasDriverWarning
          ? `<div class="runtime-driver-alert" role="alert">
              <svg class="ico runtime-alert-ico" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                <path d="M8 2.2L14.2 13H1.8L8 2.2z" stroke="currentColor" stroke-width="1.35" stroke-linejoin="round"/>
                <path d="M8 6.2v3.2M8 11.2h.01" stroke="currentColor" stroke-width="1.45" stroke-linecap="round"/>
              </svg>
              <div class="runtime-driver-alert-body">
                <div class="runtime-driver-alert-title">需先升级 NVIDIA 显卡驱动</div>
                <div class="runtime-driver-alert-msg">${escapeHtml(driverWarning)}</div>
              </div>
            </div>`
          : ""
      }

      ${
        hasCodeUpdate
          ? `<div class="updater-runtime-opt">
              <label class="check-label ${hasDriverWarning ? "is-disabled" : ""}">
                <input type="checkbox" id="upd-apply-runtime-chk" ${hasDriverWarning ? "disabled" : "checked"} />
                <span>同步升级至目标运行库${toShort ? `（${escapeHtml(toShort)}）` : ""}</span>
              </label>
              <span class="mono muted updater-runtime-opt-hint">
                ${hasDriverWarning ? "升级驱动后可启用" : `预计下载 ${escapeHtml(sizeText)}`}
              </span>
            </div>`
          : ""
      }
    </div>
  `;
}

function _syncBootstrapTaskSnapshot(targetStore, taskKey, ev) {
  if (!taskKey || !ev || typeof ev !== "object") return;
  if (ev.status !== "complete" && ev.status !== "error") return;
  const boot = targetStore?.bootstrap;
  if (!boot || typeof boot !== "object") return;
  if (!boot.tasks || typeof boot.tasks !== "object") {
    boot.tasks = {};
  }
  const prev =
    boot.tasks[taskKey] && typeof boot.tasks[taskKey] === "object" ? boot.tasks[taskKey] : {};
  const next = { ...prev, ...ev, status: ev.status };
  if (ev.status === "complete") {
    delete next.error;
  } else if (ev.status === "error") {
    delete next.result;
  }
  boot.tasks[taskKey] = next;
}

const _TASK_RECONCILE_DELAYS = [1500, 3000, 5000];

export function createTaskReconciler({
  bus,
  refreshBootstrap,
  getProbeSeq = null,
  isActive,
  onData,
  onExhausted,
}) {
  let retryIdx = 0;
  let retryTimer = null;
  let probing = false;
  let taskStarted = false;
  let minValidProbeSeq = 0;
  let pendingPostStartProbe = false;
  let sawLiveProgress = false;
  let disposed = false;

  const clearRetry = () => {
    if (retryTimer !== null) {
      window.clearTimeout(retryTimer);
      retryTimer = null;
    }
    retryIdx = 0;
  };

  const scheduleRetry = () => {
    if (disposed || !isActive() || !taskStarted) return;
    if (retryTimer !== null) return;
    if (typeof refreshBootstrap !== "function" || retryIdx >= _TASK_RECONCILE_DELAYS.length) {
      onExhausted?.();
      return;
    }
    const delay = _TASK_RECONCILE_DELAYS[retryIdx++];
    retryTimer = window.setTimeout(async () => {
      retryTimer = null;
      if (disposed || !isActive() || !taskStarted || probing) return;
      probing = true;
      try {
        const data = await refreshBootstrap({ fromReconnect: true });
        if (disposed || !isActive() || !taskStarted) return;
        clearRetry();
        onData(data);
      } catch {
        if (!disposed && isActive() && taskStarted) {
          scheduleRetry();
        }
      } finally {
        probing = false;
      }
    }, delay);
  };

  const probeNow = async () => {
    if (disposed || !isActive() || !taskStarted || probing) return;
    if (typeof refreshBootstrap !== "function") {
      onExhausted?.();
      return;
    }
    clearRetry();
    probing = true;
    try {
      const data = await refreshBootstrap({ fromReconnect: true });
      if (disposed || !isActive() || !taskStarted) return;
      onData(data);
    } catch {
      if (!disposed && isActive() && taskStarted) {
        scheduleRetry();
      }
    } finally {
      probing = false;
    }
  };

  const unsubReconcile = bus.on("bootstrap:reconcile", (data) => {
    if (disposed || !isActive()) return;
    if (!taskStarted) {
      pendingPostStartProbe = true;
      return;
    }
    const seqInfo = typeof getProbeSeq === "function" ? getProbeSeq() : null;
    if (
      seqInfo &&
      seqInfo.lastReconciled > 0 &&
      minValidProbeSeq > 0 &&
      seqInfo.lastReconciled <= minValidProbeSeq
    ) {
      probeNow();
      return;
    }
    clearRetry();
    onData(data);
  });

  const unsubReconcileErr = bus.on("bootstrap:reconcile_error", () => {
    if (disposed || !isActive()) return;
    if (!taskStarted) {
      pendingPostStartProbe = true;
      return;
    }
    scheduleRetry();
  });

  return {
    markStarted() {
      if (disposed || !isActive()) return;
      const seqInfo = typeof getProbeSeq === "function" ? getProbeSeq() : null;
      minValidProbeSeq = seqInfo ? seqInfo.current : 0;
      taskStarted = true;
      if (pendingPostStartProbe) {
        pendingPostStartProbe = false;
        probeNow();
      }
    },
    noteLiveProgress() {
      sawLiveProgress = true;
      clearRetry();
    },
    verifyNow() {
      if (disposed || !isActive() || !taskStarted || sawLiveProgress || probing) return;
      probeNow();
    },
    dispose() {
      disposed = true;
      taskStarted = false;
      pendingPostStartProbe = false;
      sawLiveProgress = false;
      clearRetry();
      unsubReconcile?.();
      unsubReconcileErr?.();
    },
  };
}

// ============================================================================
// 0. Setup Gate (shown when /api/bootstrap/state returns status !== "ready")
// ============================================================================

const _setupBoundBuses = new WeakMap();
let _setupSelectedGroups = new Set(["diarize", "target_extract", "stt"]);
let _setupSelectedAsrModels = new Set(["whisper_turbo"]);
let _setupAsrSelectionTouched = false;
let _setupRuntimeProfile = "auto";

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
    getAsrModels,
    calcGroupsDownloadStats,
  } = ctx;
  const boot = store.bootstrap || {};
  const scan = boot.inspection || {};
  const gpu = boot.gpu || {};
  const runtime = boot.runtime || {};
  const compat = _getRuntimeCompat(boot);
  const runtimeProfiles = _getRuntimeProfiles(compat);
  const validProfileIds = new Set(["auto", ...runtimeProfiles.map((p) => p.id)]);
  if (!validProfileIds.has(_setupRuntimeProfile)) {
    _setupRuntimeProfile = "auto";
  }

  const compRows = Array.isArray(scan.component_rows) ? scan.component_rows : [];
  const toolRows = scan.tools?.rows ? Object.entries(scan.tools.rows) : [];
  const missingModules = Array.isArray(scan.missing_modules) ? scan.missing_modules : [];
  const groups = getFeatureGroups(boot);
  const asrModels = typeof getAsrModels === "function" ? getAsrModels(boot) : [];
  const validAsrIds = new Set(asrModels.map((m) => m.id));
  const defaultAsrId = asrModels.find((m) => m.default)?.id || asrModels[0]?.id || "whisper_turbo";
  if (!_setupAsrSelectionTouched) {
    const readyAsr = asrModels.filter((m) => m.ready);
    if (readyAsr.length > 0) {
      _setupSelectedAsrModels = new Set(readyAsr.map((m) => m.id));
    } else {
      _setupSelectedAsrModels = new Set([defaultAsrId]);
    }
  } else {
    for (const id of [..._setupSelectedAsrModels]) {
      if (!validAsrIds.has(id)) _setupSelectedAsrModels.delete(id);
    }
    if (_setupSelectedGroups.has("stt") && _setupSelectedAsrModels.size === 0) {
      const readyAsr = asrModels.filter((m) => m.ready);
      _setupSelectedAsrModels = new Set(readyAsr.length ? readyAsr.map((m) => m.id) : [defaultAsrId]);
    }
  }
  const readyCompCount = compRows.filter((r) => r.ready).length;

  const gpuInfo = _getGpuSummary(compat, null, gpu);
  const recProfileId = compat?.recommended_profile || "cu118";
  const recShortLabel = _getRecommendedShortLabel(compat);
  const driverWarning = String(compat?.driver_warning || "").trim();

  const gpuText = gpuInfo.name
    ? `${gpuInfo.name}${gpuInfo.capText ? ` (${gpuInfo.capText})` : ""}${gpuInfo.driver ? ` · 驱动 ${gpuInfo.driver}` : ""}`
    : gpu.available === false
    ? "未检测到 NVIDIA 显卡"
    : "点击「重新扫描」检测硬件";
  const pyText = boot.python
    ? `${boot.python}${runtime.cuda_available ? " (CUDA 可用)" : runtime.torch ? " (仅 CPU)" : ""}`
    : "尚未检测到可用 Python 环境";
  const cudaText = boot.cuda ? `CUDA ${boot.cuda}` : runtime.cuda_available ? "CUDA 已就绪" : "待检测 / 待安装";

  const matchGpuLabel = gpuInfo.name || (gpu.available === false ? "未检测到 NVIDIA 显卡" : "硬件待检测");
  const matchPillClass = recProfileId === "cu128" ? "pill-amber" : gpuInfo.name ? "pill-info" : "";
  const matchActionText = gpuInfo.name ? `自动匹配 ${recShortLabel}` : `默认匹配 ${recShortLabel}`;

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

          <div class="setup-runtime-card ${driverWarning ? "is-warning" : recProfileId === "cu128" ? "is-highlight" : ""}">
            <div class="setup-runtime-top">
              <div class="setup-runtime-match">
                <div class="setup-runtime-match-line">
                  <span class="setup-runtime-gpu">${escapeHtml(matchGpuLabel)}</span>
                  ${gpuInfo.capText ? `<span class="runtime-cap-tag mono">${escapeHtml(gpuInfo.capText)}</span>` : ""}
                  <span class="runtime-arrow" aria-hidden="true">→</span>
                  <span class="pill ${matchPillClass}">${escapeHtml(matchActionText)}</span>
                </div>
                ${
                  compat?.recommendation_reason
                    ? `<div class="setup-runtime-reason">${escapeHtml(compat.recommendation_reason)}</div>`
                    : `<div class="setup-runtime-reason">将根据检测到的显卡架构自动匹配对应的 PyTorch / CUDA 运行环境。</div>`
                }
              </div>
              <div class="setup-runtime-control">
                <label class="setup-runtime-label" for="setup-runtime-profile">运行库版本</label>
                <select class="select select-sm setup-runtime-select" id="setup-runtime-profile" aria-label="选择运行库版本">
                  <option value="auto" ${_setupRuntimeProfile === "auto" ? "selected" : ""}>自动检测（推荐：${escapeHtml(recShortLabel)}）</option>
                  ${runtimeProfiles
                    .map(
                      (p) =>
                        `<option value="${escapeHtml(p.id)}" ${_setupRuntimeProfile === p.id ? "selected" : ""}>${escapeHtml(p.label)}${p.id === recProfileId ? " · 推荐" : ""}</option>`
                    )
                    .join("")}
                </select>
              </div>
            </div>
            ${
              driverWarning
                ? `<div class="runtime-driver-alert" role="alert">
                    <svg class="ico runtime-alert-ico" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                      <path d="M8 2.2L14.2 13H1.8L8 2.2z" stroke="currentColor" stroke-width="1.35" stroke-linejoin="round"/>
                      <path d="M8 6.2v3.2M8 11.2h.01" stroke="currentColor" stroke-width="1.45" stroke-linecap="round"/>
                    </svg>
                    <div class="runtime-driver-alert-body">
                      <div class="runtime-driver-alert-title">检测到显卡驱动版本偏低</div>
                      <div class="runtime-driver-alert-msg">${escapeHtml(driverWarning)}</div>
                    </div>
                  </div>`
                : ""
            }
            <div class="setup-runtime-foot">
              <span id="setup-runtime-profile-meta"></span>
              <span class="mono" id="setup-runtime-profile-size"></span>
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
                  ? `<span class="pill pill-success" ${g.key === "stt" ? 'id="setup-stt-badge"' : ""}>已就绪</span>`
                  : `<span class="pill pill-amber mono" ${g.key === "stt" ? 'id="setup-stt-badge"' : ""}>${ownMb > 0 ? `待下载 ${ownMb} MB` : "待安装"}</span>`;
                const asrSubPanel =
                  g.key === "stt" && asrModels.length
                    ? `
                      <div class="setup-asr-panel ${checked ? "" : "is-hidden"}" id="setup-asr-panel">
                        <div class="setup-asr-head">
                          <span>选择语音识别模型（共 ${asrModels.length} 款）</span>
                          <span class="muted">默认仅勾选推荐项，按需勾选避免冗余</span>
                        </div>
                        <div class="setup-asr-list" id="setup-asr-list">
                          ${asrModels
                            .map((m) => {
                              const asrChecked = _setupSelectedAsrModels.has(m.id);
                              const estMb = Math.round(Number(m.estimate_mb || 0));
                              const dlMb = Math.round(Number(m.missing_mb || m.estimate_mb || 0));
                              const asrBadge = m.ready
                                ? `<span class="pill pill-success">已就绪</span>`
                                : `<span class="pill pill-amber mono">${dlMb > 0 ? `~${dlMb} MB` : "待安装"}</span>`;
                              return `
                                <label class="setup-asr-item ${asrChecked ? "is-selected" : ""}" data-setup-asr-row="${escapeHtml(m.id)}">
                                  <div class="feature-group-main">
                                    <input type="checkbox" class="setup-asr-chk" data-asr-id="${escapeHtml(m.id)}" ${asrChecked ? "checked" : ""} />
                                    <div class="feature-group-info">
                                      <div class="asr-model-title-row">
                                        <span class="setup-asr-title">${escapeHtml(m.label)}</span>
                                        ${m.languages ? `<span class="asr-lang-tag">${escapeHtml(m.languages)}</span>` : ""}
                                      </div>
                                      <span class="feature-group-desc">${escapeHtml(m.description)}${m.ready && estMb > 0 ? ` · 约 ${estMb} MB` : ""}</span>
                                    </div>
                                  </div>
                                  ${asrBadge}
                                </label>
                              `;
                            })
                            .join("")}
                        </div>
                      </div>
                    `
                    : "";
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
                  ${asrSubPanel}
                `;
              })
              .join("")}
          </div>
          <div class="settings-inline-hint is-hidden" id="setup-python-free-note"></div>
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
            <button class="btn btn-accent-soft is-hidden" id="setup-resync-btn" type="button" title="重新查询本地服务初始化状态">重新同步状态</button>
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
  const btnResync = container.querySelector("#setup-resync-btn");
  const progBox = container.querySelector("#setup-progress-box");
  const estPill = container.querySelector("#setup-est-pill");
  const runtimeHint = container.querySelector("#setup-runtime-hint");
  const pyFreeNoteEl = container.querySelector("#setup-python-free-note");
  const profileSelect = container.querySelector("#setup-runtime-profile");
  const profileMetaEl = container.querySelector("#setup-runtime-profile-meta");
  const profileSizeEl = container.querySelector("#setup-runtime-profile-size");

  const getSelectedGroupKeys = () => groups.map((g) => g.key).filter((k) => _setupSelectedGroups.has(k));
  const getSelectedAsrIds = () =>
    _setupSelectedGroups.has("stt")
      ? asrModels.map((m) => m.id).filter((id) => _setupSelectedAsrModels.has(id))
      : [];

  const syncSelectionUI = () => {
    const selectedKeys = getSelectedGroupKeys();
    const selectedAsrIds = getSelectedAsrIds();
    const sttOn = _setupSelectedGroups.has("stt");
    container.querySelectorAll(".setup-group-chk").forEach((chk) => {
      const isOn = _setupSelectedGroups.has(chk.dataset.groupKey);
      chk.checked = isOn;
      chk.closest("[data-setup-group-row]")?.classList.toggle("is-selected", isOn);
    });
    const asrPanel = container.querySelector("#setup-asr-panel");
    if (asrPanel) {
      asrPanel.classList.toggle("is-hidden", !sttOn);
    }
    container.querySelectorAll(".setup-asr-chk").forEach((chk) => {
      const isOn = _setupSelectedAsrModels.has(chk.dataset.asrId);
      chk.checked = isOn;
      chk.closest("[data-setup-asr-row]")?.classList.toggle("is-selected", isOn);
    });
    const sttBadge = container.querySelector("#setup-stt-badge");
    if (sttBadge) {
      const readyAsrCount = asrModels.filter((m) => m.ready).length;
      if (!sttOn) {
        sttBadge.textContent = readyAsrCount > 0 ? `已装 ${readyAsrCount} 个` : "按需可选";
        sttBadge.className = readyAsrCount > 0 ? "pill pill-success" : "pill";
      } else {
        const chosenAsrObjs = asrModels.filter((m) => _setupSelectedAsrModels.has(m.id));
        const sttOnlyStats = calcGroupsDownloadStats(boot, ["stt"], { asrModels: selectedAsrIds });
        if (chosenAsrObjs.length > 0 && chosenAsrObjs.every((m) => m.ready) && sttOnlyStats.compMb === 0) {
          sttBadge.textContent = "已就绪";
          sttBadge.className = "pill pill-success";
        } else {
          sttBadge.textContent = sttOnlyStats.compMb > 0 ? `待下载 ${sttOnlyStats.compMb} MB` : "待安装";
          sttBadge.className = "pill pill-amber mono";
        }
      }
    }

    const effectiveProfileId = _setupRuntimeProfile === "auto" ? recProfileId : _setupRuntimeProfile;
    const effectiveProfile = _findRuntimeProfile(compat, effectiveProfileId) || runtimeProfiles[0];
    const effectiveShort = effectiveProfile?.short_label || recShortLabel;
    const effectiveEstMb = Number(
      effectiveProfile?.estimated_download_mb ||
        (effectiveProfileId === recProfileId ? compat?.estimated_download_mb : 0) ||
        0
    );

    if (profileMetaEl) {
      const isBlackwellMismatch = gpuInfo.hasBlackwell && effectiveProfileId === "cu118";
      profileMetaEl.classList.toggle("is-caution", isBlackwellMismatch);
      if (isBlackwellMismatch) {
        profileMetaEl.textContent = "提示：RTX 50 系显卡选用 CUDA 11.8 可能无法启用 GPU 加速，建议选择自动检测或 50 系专版。";
      } else {
        const modePrefix = _setupRuntimeProfile === "auto" ? "当前按自动检测部署：" : "已手动指定运行库：";
        profileMetaEl.textContent = `${modePrefix}${effectiveProfile?.label || effectiveShort}`;
      }
    }
    if (profileSizeEl) {
      const hasMissingRt = Number(scan.runtime_missing_mb || 0) > 0;
      if (hasMissingRt && effectiveEstMb > 0) {
        profileSizeEl.textContent = `运行库约 ${_formatMbReadable(effectiveEstMb)} (${Math.round(effectiveEstMb)} MB)`;
      } else if (!hasMissingRt && compat?.installed_profile && compat.installed_profile !== "none") {
        profileSizeEl.textContent = `当前已装：${_getInstalledShortLabel(compat, boot)}`;
      } else {
        profileSizeEl.textContent = effectiveEstMb > 0 ? `参考体积约 ${_formatMbReadable(effectiveEstMb)}` : "";
      }
    }

    const stats = calcGroupsDownloadStats(boot, selectedKeys, {
      runtimeProfile: _setupRuntimeProfile,
      asrModels: selectedAsrIds,
    });
    const pyFreeHint = stats.skipPythonRuntime
      ? stats.pythonFreeHint ||
        "仅用于审听台词识别与普通复核导出时免装 Python / PyTorch 运行库；3–10s 智能切拼、多批次响度合并及完整音视频提取仍需按需安装运行环境。"
      : "";
    if (selectedKeys.length === 0) {
      if (estPill) {
        estPill.textContent = "跳过模型 · 0 MB";
        estPill.className = "pill mono";
      }
      if (runtimeHint) runtimeHint.textContent = "0 下载，后续可按需一键补装";
      if (pyFreeNoteEl) {
        pyFreeNoteEl.textContent = "";
        pyFreeNoteEl.classList.add("is-hidden");
      }
      btnInstall.textContent = "跳过模型，直接进入工作台";
    } else if (stats.allReady) {
      if (estPill) {
        estPill.textContent = "所选环境已就绪 · 0 MB";
        estPill.className = "pill pill-success mono";
      }
      if (runtimeHint) {
        runtimeHint.textContent = stats.skipPythonRuntime ? "审听识别免装运行环境（完整提取按需安装）" : "";
      }
      if (pyFreeNoteEl) {
        pyFreeNoteEl.textContent = pyFreeHint;
        pyFreeNoteEl.classList.toggle("is-hidden", !pyFreeHint);
      }
      btnInstall.textContent = "直接进入工作台";
    } else {
      if (estPill) {
        estPill.textContent = stats.totalMb > 0 ? `预计下载约 ${stats.totalMb} MB` : "点击「重新扫描」评估缺失组件";
        estPill.className = "pill pill-amber mono";
      }
      if (runtimeHint) {
        runtimeHint.textContent =
          stats.runtimeMb > 0
            ? `含 ${effectiveShort} 运行环境约 ${stats.runtimeMb} MB`
            : stats.skipPythonRuntime
            ? "审听识别免装运行环境（完整提取按需安装）"
            : "";
      }
      if (pyFreeNoteEl) {
        pyFreeNoteEl.textContent = pyFreeHint;
        pyFreeNoteEl.classList.toggle("is-hidden", !pyFreeHint);
      }
      btnInstall.textContent = "一键部署所选环境";
    }
  };

  if (profileSelect) {
    profileSelect.addEventListener("change", () => {
      _setupRuntimeProfile = profileSelect.value || "auto";
      syncSelectionUI();
    });
  }

  container.querySelector("#setup-feature-list").addEventListener("change", (ev) => {
    const asrChk = ev.target.closest(".setup-asr-chk");
    if (asrChk) {
      const id = asrChk.dataset.asrId;
      _setupAsrSelectionTouched = true;
      if (asrChk.checked) {
        _setupSelectedAsrModels.add(id);
        _setupSelectedGroups.add("stt");
      } else {
        _setupSelectedAsrModels.delete(id);
        if (_setupSelectedAsrModels.size === 0) {
          _setupSelectedGroups.delete("stt");
        }
      }
      syncSelectionUI();
      return;
    }

    const chk = ev.target.closest(".setup-group-chk");
    if (!chk) return;
    const key = chk.dataset.groupKey;
    if (chk.checked) {
      _setupSelectedGroups.add(key);
      if (key === "target_extract") {
        _setupSelectedGroups.add("diarize");
      } else if (key === "stt" && _setupSelectedAsrModels.size === 0) {
        const readyAsr = asrModels.filter((m) => m.ready);
        _setupSelectedAsrModels = new Set(readyAsr.length ? readyAsr.map((m) => m.id) : [defaultAsrId]);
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
    if (profileSelect) profileSelect.disabled = busy;
    container.querySelectorAll(".setup-group-chk, .setup-asr-chk").forEach((chk) => {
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
    btnResync?.classList.add("is-hidden");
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
    const selectedAsr = getSelectedAsrIds();
    setBusy(true);
    btnResync?.classList.add("is-hidden");
    container.querySelector("#setup-prog-log").textContent =
      selectedGroups.length === 0 ? "正在以零模型模式进入音频工作台…\n" : "正在启动所选运行环境部署…\n";
    try {
      await api.post("/api/bootstrap/install", {
        install_root: rootInput.value,
        mode: "portable",
        selected_groups: selectedGroups,
        asr_models: selectedAsr,
        runtime_profile: _setupRuntimeProfile,
      });
    } catch (err) {
      setBusy(false);
      toast.error(`部署启动失败：${err.message}`);
    }
  });

  btnResync?.addEventListener("click", async () => {
    if (btnResync.disabled) return;
    btnResync.disabled = true;
    btnResync.textContent = "同步中…";
    try {
      await refreshBootstrap({ fromReconnect: true });
      btnResync.classList.add("is-hidden");
    } catch (err) {
      const msg = err?.message || "无法连接本地服务";
      const box = container.querySelector("#setup-progress-box");
      const msgEl = container.querySelector("#setup-prog-msg");
      const logEl = container.querySelector("#setup-prog-log");
      box?.classList.remove("is-hidden");
      if (msgEl) msgEl.textContent = `状态同步失败：${msg}`;
      if (logEl) {
        logEl.textContent += `重新同步状态失败：${msg}\n`;
        logEl.scrollTop = logEl.scrollHeight;
      }
      toast.error(`重新同步初始化状态失败：${msg}`, 6000);
    } finally {
      btnResync.disabled = false;
      btnResync.textContent = "重新同步状态";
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

  let setupRef = _setupBoundBuses.get(bus);
  if (!setupRef) {
    setupRef = { container, store, toast, refreshBootstrap };
    _setupBoundBuses.set(bus, setupRef);

    const unlockSetupControls = (targetContainer) => {
      const sBtn = targetContainer.querySelector("#setup-scan-btn");
      const iBtn = targetContainer.querySelector("#setup-install-btn");
      const pSel = targetContainer.querySelector("#setup-runtime-profile");
      if (sBtn) sBtn.disabled = false;
      if (iBtn) iBtn.disabled = false;
      if (pSel) pSel.disabled = false;
      targetContainer.querySelectorAll(".setup-group-chk, .setup-asr-chk").forEach((chk) => {
        chk.disabled = false;
      });
    };

    const handleSetupSyncFailure = (rootEl, cur, err, prefix) => {
      unlockSetupControls(rootEl);
      const box = rootEl.querySelector("#setup-progress-box");
      const msgEl = rootEl.querySelector("#setup-prog-msg");
      const logEl = rootEl.querySelector("#setup-prog-log");
      const resyncEl = rootEl.querySelector("#setup-resync-btn");
      const errDetail = err?.message ? `（${err.message}）` : "";
      box?.classList.remove("is-hidden");
      if (msgEl) msgEl.textContent = `${prefix}${errDetail}，已解除锁定，请点击「重新同步状态」或重试`;
      if (logEl) {
        logEl.textContent += `${prefix}${errDetail}，已解除按钮锁定，请点击「重新同步状态」。\n`;
        logEl.scrollTop = logEl.scrollHeight;
      }
      if (resyncEl) {
        resyncEl.classList.remove("is-hidden");
        resyncEl.disabled = false;
        resyncEl.textContent = "重新同步状态";
      }
      cur.toast.error(`${prefix}${errDetail}，已解除锁定，请点击「重新同步状态」或重试`, 7000);
    };

    bus.on("bootstrap_progress", async (ev) => {
      const cur = _setupBoundBuses.get(bus);
      if (cur) {
        _syncBootstrapTaskSnapshot(cur.store, "bootstrap_progress", ev);
      }
      if (!cur || cur.store.activeView !== "setup") return;
      const rootEl = cur.container;
      const box = rootEl.querySelector("#setup-progress-box");
      const msgEl = rootEl.querySelector("#setup-prog-msg");
      const pctEl = rootEl.querySelector("#setup-prog-pct");
      const fillEl = rootEl.querySelector("#setup-prog-fill");
      const logEl = rootEl.querySelector("#setup-prog-log");
      const resyncEl = rootEl.querySelector("#setup-resync-btn");
      if (!box) return;

      resyncEl?.classList.add("is-hidden");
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
        try {
          await cur.refreshBootstrap({ fromSetup: true, zeroModelEntry: zeroEntry });
          cur.toast.success(
            zeroEntry
              ? "已跳过模型下载，正在进入音频工作台…"
              : ev.result?.status === "ready"
              ? "运行环境已就绪，正在进入工作台…"
              : "环境扫描完成"
          );
        } catch (err) {
          if (cur.store.activeView === "setup") {
            handleSetupSyncFailure(rootEl, cur, err, "环境初始化已完成，但同步状态失败");
          }
        }
      } else if (ev.status === "error") {
        unlockSetupControls(rootEl);
        if (resyncEl) {
          resyncEl.classList.remove("is-hidden");
          resyncEl.disabled = false;
          resyncEl.textContent = "重新同步状态";
        }
        cur.toast.error(`环境初始化失败：${ev.error || ev.message}`, 7000);
      }
    });

    bus.on("bootstrap:setup_reconcile_exhausted", (ev) => {
      const cur = _setupBoundBuses.get(bus);
      if (!cur || cur.store.activeView !== "setup") return;
      handleSetupSyncFailure(cur.container, cur, ev?.error, "连接已恢复，但状态同步多次失败");
    });
  } else {
    setupRef.container = container;
    setupRef.store = store;
    setupRef.toast = toast;
    setupRef.refreshBootstrap = refreshBootstrap;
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
    getAsrModels,
    CUSTOM_ASR_ENGINES,
    resolveAsrEngine,
    isAsrApiConfigured,
    resolveEffectiveAsrModel,
    renderInstalledAsrModelOptionsHtml,
    renderCustomAsrEngineOptionsHtml,
    getVocalSeparatorModels,
    resolveEffectiveVocalSeparatorModel,
    vocalSeparatorSupportsOverlap,
    renderInstalledVocalSeparatorOptionsHtml,
    renderSttLanguageOptionsHtml,
    openInstallModal,
  } = ctx;

  let themePresets = [];
  let selectedPresetFile = "";
  let revealAsrApi = false;
  const formState = {
    asrPath: { editSeq: 0, savedSeq: 0, queuedSeq: 0, inFlight: 0, chain: Promise.resolve(true) },
    asrApi: { editSeq: 0, savedSeq: 0, queuedSeq: 0, inFlight: 0, chain: Promise.resolve(true) },
    vocalSepPath: { editSeq: 0, savedSeq: 0, queuedSeq: 0, inFlight: 0, chain: Promise.resolve(true) },
    vocalSepConfigPath: { editSeq: 0, savedSeq: 0, queuedSeq: 0, inFlight: 0, chain: Promise.resolve(true) },
    llm: { editSeq: 0, savedSeq: 0, queuedSeq: 0, inFlight: 0, chain: Promise.resolve(true) },
  };
  const markSectionDirty = (section) => {
    const st = formState[section];
    if (!st) return 0;
    st.editSeq += 1;
    return st.editSeq;
  };
  const isSectionDirty = (section) => {
    const st = formState[section];
    return Boolean(st && (st.editSeq > st.savedSeq || st.inFlight > 0));
  };
  const markSectionSaved = (section, submitSeq) => {
    const st = formState[section];
    if (!st) return;
    st.savedSeq = Math.max(st.savedSeq, submitSeq);
  };
  const enqueueSectionTask = (section, taskFn) => {
    const st = formState[section];
    if (!st) return taskFn();
    st.inFlight += 1;
    const next = st.chain
      .catch(() => false)
      .then(async () => {
        try {
          return await taskFn();
        } finally {
          st.inFlight = Math.max(0, st.inFlight - 1);
        }
      });
    st.chain = next;
    return next;
  };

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
              <span class="settings-row-label">审听页显示底部台词编辑栏</span>
            </div>
            <label class="check-label"><input type="checkbox" id="set-bottom-transcript" /><span>启用</span></label>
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
              <span class="settings-row-label">默认人声分离模型</span>
              <span class="settings-inline-hint is-hidden" id="set-vocal-sep-hint"></span>
            </div>
            <div class="asr-model-control-row">
              <select class="select select-sm" id="set-vocal-sep-model"></select>
              <button class="btn btn-sm btn-ghost asr-manage-btn" id="set-vocal-sep-manage-btn" type="button" title="安装或删除本地 AI / 人声分离模型">管理模型</button>
            </div>
          </div>
          <div class="settings-row is-hidden" id="set-vocal-sep-overlap-row">
            <div class="settings-row-info">
              <span class="settings-row-label">人声分离重叠倍率 (Overlap)</span>
            </div>
            <select class="select select-sm" id="set-vocal-sep-overlap" style="width:220px;">
              <option value="2">2（推荐，均衡）</option>
              <option value="4">4（更平滑，耗时翻倍）</option>
            </select>
          </div>
          <div class="settings-subcard is-hidden" id="set-vocal-sep-custom-wrap">
            <div class="settings-subcard-row">
              <span class="settings-row-label" style="font-size:12.5px;flex:none;">本地模型权重</span>
              <div class="settings-path-field">
                <input class="input input-sm mono" id="set-vocal-sep-path" type="text" placeholder="选择或输入本地 .pth / .ckpt / .safetensors 权重路径…" />
                <button class="btn btn-xs" id="set-vocal-sep-pick-path" type="button">选择文件</button>
              </div>
            </div>
            <div class="settings-subcard-row">
              <span class="settings-row-label" style="font-size:12.5px;flex:none;">配置文件（可选）</span>
              <div class="settings-path-field">
                <input class="input input-sm mono" id="set-vocal-sep-config-path" type="text" placeholder="Roformer 留空将自动匹配同目录 .yaml；UVR5 VR .pth 无需填写" />
                <button class="btn btn-xs" id="set-vocal-sep-pick-config" type="button">选择配置</button>
              </div>
            </div>
          </div>
          <div class="settings-row">
            <div class="settings-row-info">
              <span class="settings-row-label">默认 ASR 语音识别模型</span>
            </div>
            <div class="asr-model-control-row">
              <select class="select select-sm" id="set-asr-model"></select>
              <button class="btn btn-sm btn-ghost asr-manage-btn" id="set-asr-manage-btn" type="button" title="安装或删除本地 AI / ASR 模型">管理模型</button>
            </div>
          </div>
          <div class="settings-subcard asr-custom-subcard is-hidden" id="set-asr-custom-wrap">
            <div class="settings-row">
              <div class="settings-row-info">
                <span class="settings-row-label" style="font-size:12.5px;">接入方式</span>
                <span class="settings-row-desc" id="set-asr-engine-hint">自动探测本地模型目录，或通过 OpenAI 兼容接口调用在线 / 本地 ASR 服务</span>
              </div>
              <select class="select select-sm" id="set-asr-engine" style="width:270px;"></select>
            </div>
            <div class="settings-subcard-row" id="set-asr-local-wrap">
              <span class="settings-row-label" style="font-size:12.5px;flex:none;">本地模型目录</span>
              <div class="settings-path-field">
                <input class="input input-sm mono" id="set-asr-model-path" type="text" placeholder="选择或输入本地模型文件夹路径…" />
                <button class="btn btn-xs" id="set-pick-asr-path" type="button">选择目录</button>
              </div>
            </div>
            <div class="asr-api-config is-hidden" id="set-asr-api-wrap">
              <div class="asr-api-head">
                <span class="settings-row-label" style="font-size:12.5px;">OpenAI 兼容 ASR API 配置</span>
                <span class="pill" id="set-asr-api-status-pill">未配置</span>
              </div>
              <div class="llm-config-grid">
                <label class="llm-field">
                  <span class="llm-field-label">Base URL</span>
                  <input class="input input-sm mono" id="set-asr-api-base-url" type="text" placeholder="https://api.openai.com/v1 或 http://127.0.0.1:8000/v1" autocomplete="off" spellcheck="false" />
                </label>
                <label class="llm-field">
                  <span class="llm-field-label">Model</span>
                  <input class="input input-sm mono" id="set-asr-api-model" type="text" placeholder="whisper-1 / FunAudioLLM/SenseVoiceSmall" autocomplete="off" spellcheck="false" />
                </label>
              </div>
              <div class="llm-field">
                <span class="llm-field-label">API Key</span>
                <div class="llm-key-row">
                  <input class="input input-sm mono" id="set-asr-api-key" type="password" placeholder="输入 OpenAI 兼容 API Key（本地服务可填任意占位符）" autocomplete="new-password" />
                  <button class="btn btn-xs btn-ghost" id="set-asr-api-clear-key" type="button" disabled>清除 Key</button>
                </div>
              </div>
              <div class="llm-actions-row">
                <button class="btn btn-sm btn-primary" id="set-asr-api-save" type="button">保存 ASR API</button>
                <button class="btn btn-sm" id="set-asr-api-test" type="button">测试连接</button>
                <span class="llm-test-status" id="set-asr-api-test-status"></span>
              </div>
            </div>
          </div>
          <div class="settings-row">
            <div class="settings-row-info">
              <span class="settings-row-label">默认识别语种</span>
              <span class="settings-inline-hint is-hidden" id="set-paraformer-lang-hint">提示：Paraformer 为普通话专用模型，外语或粤语请切换 Whisper 系列模型。</span>
            </div>
            <select class="select select-sm" id="set-stt-lang" style="width:220px;"></select>
          </div>
          <div class="settings-row">
            <div class="settings-row-info">
              <span class="settings-row-label">默认导出采样率</span>
              <span class="settings-inline-hint is-hidden" id="set-sr-48k-hint">提示：默认 UVR 人声分离最高输出 44.1kHz，选 48000 Hz 仅作重采样。</span>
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
              <span class="settings-row-label">完成后自动清理中间缓存</span>
            </div>
            <label class="check-label"><input type="checkbox" id="set-cleanup" /><span>启用</span></label>
          </div>
        </section>

        <!-- LLM Subtitle Correction (OpenAI-compatible) -->
        <section class="settings-group" id="set-llm-section">
          <div class="settings-group-head">
            <div class="settings-group-title">LLM 字幕纠偏（OpenAI 兼容接口）</div>
            <span class="pill" id="set-llm-status-pill">未配置</span>
          </div>
          <div class="settings-row">
            <div class="settings-row-info">
              <span class="settings-row-label">提取后自动执行 LLM 字幕纠偏</span>
            </div>
            <label class="check-label"><input type="checkbox" id="set-llm-auto" /><span>启用</span></label>
          </div>
          <div class="settings-subcard llm-config-card">
            <div class="llm-config-grid">
              <label class="llm-field">
                <span class="llm-field-label">Base URL</span>
                <input class="input input-sm mono" id="set-llm-base-url" type="text" placeholder="https://api.deepseek.com/v1" autocomplete="off" spellcheck="false" />
              </label>
              <label class="llm-field">
                <span class="llm-field-label">Model</span>
                <input class="input input-sm mono" id="set-llm-model" type="text" placeholder="deepseek-chat / qwen-plus / gpt-4o-mini" autocomplete="off" spellcheck="false" />
              </label>
            </div>
            <div class="llm-field">
              <span class="llm-field-label">API Key</span>
              <div class="llm-key-row">
                <input class="input input-sm mono" id="set-llm-api-key" type="password" placeholder="sk-..." autocomplete="new-password" />
                <button class="btn btn-xs btn-ghost" id="set-llm-clear-key" type="button" disabled>清除 Key</button>
              </div>
            </div>
            <div class="llm-actions-row">
              <button class="btn btn-sm btn-primary" id="set-llm-save" type="button">保存 LLM 配置</button>
              <button class="btn btn-sm" id="set-llm-test" type="button">测试连接</button>
              <span class="llm-test-status" id="set-llm-test-status"></span>
            </div>
          </div>
          <div class="settings-row-desc llm-privacy-note">仅发送 STT 台词与对齐字幕纯文本，不上传音频，极省 Token；自动复用外挂字幕与容器内封软字幕。</div>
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
          <div class="settings-row settings-runtime-row">
            <div class="settings-row-info">
              <div class="settings-runtime-head">
                <span class="settings-row-label">AI 运行环境（CUDA / Python）</span>
                <span class="pill" id="set-runtime-status-pill">检测中…</span>
              </div>
              <span class="mono muted settings-runtime-meta" id="set-runtime-info">—</span>
              <span class="settings-runtime-gpu-note is-hidden" id="set-runtime-gpu-note"></span>
            </div>
            <button class="btn btn-sm" id="set-switch-runtime-btn" type="button">切换运行库</button>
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

  function _normalizeApiEndpointUrl(rawUrl, kind) {
    const raw = String(rawUrl || "").trim();
    if (!raw) return "";
    if (raw.includes("\\") || /[\x00-\x20]/.test(raw) || /^https?:\/\/[^/?#]*@/.test(raw)) {
      return null;
    }
    let parsed;
    try {
      parsed = new URL(raw);
    } catch {
      return null;
    }
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
    if (!parsed.hostname || parsed.username || parsed.password || parsed.search || parsed.hash) return null;
    if (parsed.port === "0") return null;
    let path = parsed.pathname.replace(/\/+$/, "") || "/v1";
    if (kind === "asr") {
      if (!path.endsWith("/audio/transcriptions")) {
        path += path.endsWith("/audio") ? "/transcriptions" : "/audio/transcriptions";
      }
    } else if (!path.endsWith("/chat/completions")) {
      path += "/chat/completions";
    }
    return `${parsed.protocol}//${parsed.host}${path}`;
  }

  function _sameApiEndpointUrl(leftUrl, rightUrl, kind) {
    const left = String(leftUrl || "").trim();
    const right = String(rightUrl || "").trim();
    if (left === right) return true;
    if (!left || !right) return false;
    const normLeft = _normalizeApiEndpointUrl(left, kind);
    const normRight = _normalizeApiEndpointUrl(right, kind);
    return Boolean(normLeft && normRight && normLeft === normRight);
  }

  function _needsNewKeyForChangedUrl(kind, rawBaseUrl, rawApiKey) {
    const isAsr = kind === "asr";
    const s = store.settings || {};
    const hasSavedKey = Boolean(isAsr ? s.asr_api_key_set : s.llm_api_key_set);
    if (!hasSavedKey) return false;
    if (String(rawApiKey || "").trim()) return false;
    const nextUrl = String(rawBaseUrl || "").trim();
    if (!nextUrl) return false;
    if (!_normalizeApiEndpointUrl(nextUrl, kind)) return false;
    const savedUrl = String((isAsr ? s.asr_api_base_url : s.llm_base_url) || "").trim();
    return !_sameApiEndpointUrl(nextUrl, savedUrl, kind);
  }

  function _syncApiKeyPlaceholder(kind) {
    const isAsr = kind === "asr";
    const s = store.settings || {};
    const urlEl = container.querySelector(isAsr ? "#set-asr-api-base-url" : "#set-llm-base-url");
    const keyEl = container.querySelector(isAsr ? "#set-asr-api-key" : "#set-llm-api-key");
    if (!keyEl) return;
    const hasKey = Boolean(isAsr ? s.asr_api_key_set : s.llm_api_key_set);
    const masked = (isAsr ? s.asr_api_key_masked : s.llm_api_key_masked) || "sk-••••";
    if (!hasKey) {
      keyEl.placeholder = isAsr
        ? "输入 OpenAI 兼容 API Key（本地服务可填任意占位符）"
        : "输入 OpenAI 兼容 API Key (sk-...)";
      return;
    }
    const curUrl = urlEl ? urlEl.value : isAsr ? s.asr_api_base_url : s.llm_base_url;
    if (_needsNewKeyForChangedUrl(kind, curUrl, keyEl.value)) {
      keyEl.placeholder = "接口地址已更改，请重新填写新接口 API Key，或先点击「清除 Key」";
    } else {
      keyEl.placeholder = `已保存 (${masked})，留空则保持不变`;
    }
  }

  function syncUI({ forceFormSync = false } = {}) {
    const s = store.settings;
    const shouldSyncInput = (el, isDirty) =>
      Boolean(el && (forceFormSync || (!isDirty && document.activeElement !== el)));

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
    container.querySelector("#set-bottom-transcript").checked = Boolean(s.review_show_bottom_transcript);
    const mergeMode = s.merge_audio_mode === "concat" ? "concat" : "timeline";
    container.querySelectorAll("[data-merge-mode]").forEach((btn) => {
      btn.classList.toggle("is-active", btn.dataset.mergeMode === mergeMode);
    });
    const thr = Number(s.speaker_threshold ?? 0.68);
    container.querySelector("#set-thresh").value = thr.toFixed(2);
    container.querySelector("#set-thresh-val").textContent = thr.toFixed(2);
    const srVal = Number(s.export_sample_rate ?? 16000);
    container.querySelector("#set-sr").value = String(srVal);
    container.querySelector("#set-sr-48k-hint")?.classList.toggle("is-hidden", srVal !== 48000);
    container.querySelector("#set-overlap").checked = Boolean(s.use_overlap_detector);
    container.querySelector("#set-singing").checked = Boolean(s.use_singing_detector);
    container.querySelector("#set-cleanup").checked = Boolean(s.cleanup_work);
    container.querySelector("#set-auto-update").checked = Boolean(s.check_updates_on_startup);

    const boot = store.bootstrap || {};

    // Vocal separator model (installed-only + custom), overlap & custom weight/config paths
    const vocalSepSel = container.querySelector("#set-vocal-sep-model");
    const savedVocalSepModel = String(s.vocal_separator_model ?? "uvr_hp2").trim() || "uvr_hp2";
    const effectiveVocalSepModel =
      typeof resolveEffectiveVocalSeparatorModel === "function"
        ? resolveEffectiveVocalSeparatorModel(savedVocalSepModel, boot)
        : savedVocalSepModel;
    if (vocalSepSel && typeof renderInstalledVocalSeparatorOptionsHtml === "function") {
      vocalSepSel.innerHTML = renderInstalledVocalSeparatorOptionsHtml(effectiveVocalSepModel, boot);
      vocalSepSel.value = effectiveVocalSepModel;
    }
    const vocalSepHintEl = container.querySelector("#set-vocal-sep-hint");
    if (vocalSepHintEl) {
      const vocalSepHints = {
        uvr_hp2: "提示：UVR5 HP2 为默认极速模型，显存占用低、适合大多数常规对白素材。",
        bs_roformer_resurrection: "提示：BS-Roformer-Resurrection 对重 BGM 分离更干净，约需 1.5 GB 显存。",
        mel_band_roformer_kim: "提示：MelBandRoformer Kim Vocal 2 高频人声还原更自然，约需 1.7 GB 显存。",
        custom: "提示：支持 UVR5 4band_v2（.pth）及 BS-Roformer / MelBandRoformer（.ckpt / .pth / .safetensors + .yaml）。",
      };
      const hintText = vocalSepHints[effectiveVocalSepModel] || "";
      vocalSepHintEl.textContent = hintText;
      vocalSepHintEl.classList.toggle("is-hidden", !hintText);
    }
    const vocalSepSupportsOv =
      typeof vocalSeparatorSupportsOverlap === "function"
        ? vocalSeparatorSupportsOverlap(effectiveVocalSepModel, boot)
        : effectiveVocalSepModel !== "uvr_hp2";
    const vocalSepOverlapRow = container.querySelector("#set-vocal-sep-overlap-row");
    if (vocalSepOverlapRow) {
      vocalSepOverlapRow.classList.toggle("is-hidden", !vocalSepSupportsOv);
    }
    const vocalSepOverlapSel = container.querySelector("#set-vocal-sep-overlap");
    if (vocalSepOverlapSel) {
      vocalSepOverlapSel.value = String(Number(s.vocal_separator_overlap) === 4 ? 4 : 2);
    }
    const vocalSepCustomWrap = container.querySelector("#set-vocal-sep-custom-wrap");
    if (vocalSepCustomWrap) {
      vocalSepCustomWrap.classList.toggle("is-hidden", effectiveVocalSepModel !== "custom");
    }
    const vocalSepPathInput = container.querySelector("#set-vocal-sep-path");
    if (shouldSyncInput(vocalSepPathInput, isSectionDirty("vocalSepPath"))) {
      vocalSepPathInput.value = String(s.vocal_separator_path || "");
    }
    const vocalSepConfigInput = container.querySelector("#set-vocal-sep-config-path");
    if (shouldSyncInput(vocalSepConfigInput, isSectionDirty("vocalSepConfigPath"))) {
      vocalSepConfigInput.value = String(s.vocal_separator_config_path || "");
    }

    // ASR model (installed-only + custom), custom engine / ASR API & 100-language selector
    const asrModels = typeof getAsrModels === "function" ? getAsrModels(boot) : [];
    const asrModelSel = container.querySelector("#set-asr-model");
    const savedModel = String(s.asr_model ?? "").trim();
    const effectiveModel = revealAsrApi
      ? "custom"
      : typeof resolveEffectiveAsrModel === "function"
      ? resolveEffectiveAsrModel(savedModel, boot)
      : savedModel;
    const curAsrEngine = revealAsrApi
      ? "openai_api"
      : typeof resolveAsrEngine === "function"
      ? resolveAsrEngine(effectiveModel, s.asr_engine || "auto", boot)
      : s.asr_engine || "auto";

    if (asrModelSel && typeof renderInstalledAsrModelOptionsHtml === "function") {
      asrModelSel.innerHTML = renderInstalledAsrModelOptionsHtml(effectiveModel, boot);
      asrModelSel.value = effectiveModel;
    }

    const isCustomAsr = effectiveModel === "custom";
    const isApiEngine = isCustomAsr && curAsrEngine === "openai_api";
    const customAsrWrap = container.querySelector("#set-asr-custom-wrap");
    if (customAsrWrap) {
      customAsrWrap.classList.toggle("is-hidden", !isCustomAsr);
    }
    const asrEngineSel = container.querySelector("#set-asr-engine");
    if (asrEngineSel) {
      if (typeof renderCustomAsrEngineOptionsHtml === "function") {
        asrEngineSel.innerHTML = renderCustomAsrEngineOptionsHtml(curAsrEngine);
      } else if (Array.isArray(CUSTOM_ASR_ENGINES)) {
        asrEngineSel.innerHTML = CUSTOM_ASR_ENGINES.map(
          (item) => `<option value="${escapeHtml(item.value)}">${escapeHtml(item.label)}</option>`
        ).join("");
      }
      asrEngineSel.value = curAsrEngine;
    }
    const asrEngineHint = container.querySelector("#set-asr-engine-hint");
    if (asrEngineHint) {
      const hints = {
        auto: "自动探测本地目录结构（兼容 Whisper/CT2、SenseVoice ONNX、FunASR 与 Transformers）",
        whisper: "加载本地 faster-whisper / CTranslate2 转换目录（含 model.bin）",
        whisper_vulkan: "加载本地 whisper.cpp GGML 模型文件或目录（.bin / .gguf），通过 Vulkan 加速（支持 AMD 独显/核显与 Intel 核显）",
        sensevoice_onnx: "加载本地 SenseVoice / Sherpa ONNX 推理目录",
        funasr: "加载本地 ModelScope FunASR 模型目录",
        transformers: "加载本地 HuggingFace Transformers 通用 ASR 目录（含 config.json）",
        openai_api: "调用 OpenAI /audio/transcriptions 兼容接口（支持云端或本地服务）",
      };
      asrEngineHint.textContent = hints[curAsrEngine] || hints.auto;
    }
    const asrLocalWrap = container.querySelector("#set-asr-local-wrap");
    if (asrLocalWrap) {
      asrLocalWrap.classList.toggle("is-hidden", isApiEngine);
    }
    const asrApiWrap = container.querySelector("#set-asr-api-wrap");
    if (asrApiWrap) {
      asrApiWrap.classList.toggle("is-hidden", !isApiEngine);
    }
    const asrPathInput = container.querySelector("#set-asr-model-path");
    if (shouldSyncInput(asrPathInput, isSectionDirty("asrPath"))) {
      asrPathInput.value = String(s.asr_model_path || "");
    }

    // Custom ASR API inputs & status pill
    const asrApiUrlInput = container.querySelector("#set-asr-api-base-url");
    if (shouldSyncInput(asrApiUrlInput, isSectionDirty("asrApi"))) {
      asrApiUrlInput.value = String(s.asr_api_base_url || "");
    }
    const asrApiModelInput = container.querySelector("#set-asr-api-model");
    if (shouldSyncInput(asrApiModelInput, isSectionDirty("asrApi"))) {
      asrApiModelInput.value = String(s.asr_api_model || "");
    }
    const asrApiClearBtn = container.querySelector("#set-asr-api-clear-key");
    const asrKeySet = Boolean(s.asr_api_key_set);
    _syncApiKeyPlaceholder("asr");
    if (asrApiClearBtn) {
      asrApiClearBtn.disabled = !asrKeySet;
    }
    const asrApiStatusPill = container.querySelector("#set-asr-api-status-pill");
    if (asrApiStatusPill) {
      const apiReady = typeof isAsrApiConfigured === "function" ? isAsrApiConfigured(s) : false;
      const hasUrlAndModel = Boolean(String(s.asr_api_base_url || "").trim() && String(s.asr_api_model || "").trim());
      if (apiReady) {
        asrApiStatusPill.textContent = "已配置";
        asrApiStatusPill.className = "pill pill-success";
      } else if (hasUrlAndModel && !asrKeySet) {
        asrApiStatusPill.textContent = "待填 API Key";
        asrApiStatusPill.className = "pill pill-amber";
      } else {
        asrApiStatusPill.textContent = "未配置";
        asrApiStatusPill.className = "pill";
      }
    }

    const sttLangSel = container.querySelector("#set-stt-lang");
    const curSttLang = String(s.stt_language || "auto").trim().toLowerCase() || "auto";
    if (sttLangSel && typeof renderSttLanguageOptionsHtml === "function") {
      sttLangSel.innerHTML = renderSttLanguageOptionsHtml(curSttLang, boot);
      sttLangSel.value = curSttLang;
    }
    const paraHint = container.querySelector("#set-paraformer-lang-hint");
    if (paraHint) {
      let langHintText = "";
      if (effectiveModel === "funasr_paraformer" || (isCustomAsr && curAsrEngine === "funasr")) {
        langHintText = "提示：Paraformer 为普通话专用模型，外语或粤语请切换 Whisper 或 SenseVoice 系列。";
      } else if (effectiveModel === "anime_whisper" || effectiveModel === "kotoba_whisper_v2") {
        langHintText = "提示：当前模型为日语专精模型，中文或多语种素材建议切换 Whisper 通用版或 SenseVoice。";
      } else if (effectiveModel === "sensevoice_small" || (isCustomAsr && curAsrEngine === "sensevoice_onnx")) {
        langHintText = "提示：SenseVoiceSmall 专精中/粤/英/日/韩 5 语种极速识别。";
      } else if (effectiveModel === "whisper_turbo_vulkan" || (isCustomAsr && curAsrEngine === "whisper_vulkan")) {
        langHintText = "提示：当前使用 Vulkan 硬件加速引擎，支持 AMD/Intel 显卡与核显（无 Vulkan 驱动时自动回退 CPU）；审听台词识别零 PyTorch 依赖，完整音视频提取仍需 Python 运行环境。";
      }
      paraHint.textContent = langHintText;
      paraHint.classList.toggle("is-hidden", !langHintText);
    }

    // LLM subtitle correction controls
    const llmAutoChk = container.querySelector("#set-llm-auto");
    if (llmAutoChk) llmAutoChk.checked = Boolean(s.use_llm_correction);
    const llmUrlInput = container.querySelector("#set-llm-base-url");
    if (shouldSyncInput(llmUrlInput, isSectionDirty("llm"))) {
      llmUrlInput.value = String(s.llm_base_url || "");
    }
    const llmModelInput = container.querySelector("#set-llm-model");
    if (shouldSyncInput(llmModelInput, isSectionDirty("llm"))) {
      llmModelInput.value = String(s.llm_model || "");
    }
    const llmClearBtn = container.querySelector("#set-llm-clear-key");
    const keySet = Boolean(s.llm_api_key_set);
    _syncApiKeyPlaceholder("llm");
    if (llmClearBtn) {
      llmClearBtn.disabled = !keySet;
    }
    const llmStatusPill = container.querySelector("#set-llm-status-pill");
    if (llmStatusPill) {
      const configured = Boolean(String(s.llm_base_url || "").trim() && String(s.llm_model || "").trim() && keySet);
      llmStatusPill.textContent = configured ? "已配置" : "未配置";
      llmStatusPill.className = configured ? "pill pill-success" : "pill";
    }

    const dirs = boot.directories || {};
    container.querySelector("#set-dir-output").textContent = dirs.output || "—";
    container.querySelector("#set-dir-logs").textContent = dirs.logs || "—";
    container.querySelector("#set-dir-work").textContent = dirs.work || "—";
    container.querySelector("#set-ver-info").textContent = `Voice Extractor v${boot.version || "—"} (Build ${boot.build || "—"})`;

    // AI Runtime Environment row (CUDA / Python + auto-recommendation status)
    const rtCompat = _getRuntimeCompat(boot) || _getRuntimeCompat(store.updateInfo);
    const rtInfoEl = container.querySelector("#set-runtime-info");
    const rtStatusPill = container.querySelector("#set-runtime-status-pill");
    const rtGpuNote = container.querySelector("#set-runtime-gpu-note");
    const rtSwitchBtn = container.querySelector("#set-switch-runtime-btn");

    if (rtInfoEl) {
      rtInfoEl.textContent = _getInstalledDisplayLine(rtCompat, boot);
      rtInfoEl.title = rtCompat?.torch_version
        ? `PyTorch ${rtCompat.torch_version}${rtCompat.cuda_build ? ` · CUDA ${rtCompat.cuda_build}` : ""}`
        : "";
    }
    if (rtStatusPill) {
      if (!rtCompat) {
        rtStatusPill.textContent = boot.cuda ? `CUDA ${boot.cuda}` : "未检测";
        rtStatusPill.className = "pill";
      } else if (rtCompat.driver_warning) {
        rtStatusPill.textContent = "需升级显卡驱动";
        rtStatusPill.className = "pill pill-amber";
      } else if (rtCompat.mismatch || rtCompat.upgrade_available) {
        const recId = rtCompat.recommended_profile;
        const recShort = _getRecommendedShortLabel(rtCompat);
        rtStatusPill.textContent =
          recId === "cu128"
            ? "建议升级至 50 系专版"
            : recId === "cu118"
            ? "建议切换至标准版"
            : `建议升级至 ${recShort}`;
        rtStatusPill.className = "pill pill-amber";
      } else if (rtCompat.installed_profile === "none") {
        rtStatusPill.textContent = "尚未安装";
        rtStatusPill.className = "pill pill-amber";
      } else {
        rtStatusPill.textContent = "已匹配当前显卡";
        rtStatusPill.className = "pill pill-success";
      }
    }
    if (rtGpuNote) {
      const gpuInfo = _getGpuSummary(rtCompat, null, boot.gpu);
      const drvWarn = String(rtCompat?.driver_warning || "").trim();
      if (drvWarn) {
        rtGpuNote.textContent = drvWarn;
        rtGpuNote.classList.remove("is-hidden");
        rtGpuNote.classList.add("is-warning");
      } else if (gpuInfo.name) {
        const parts = [`当前显卡：${gpuInfo.name}${gpuInfo.capText ? ` (${gpuInfo.capText})` : ""}`];
        if (gpuInfo.driver) parts.push(`驱动 ${gpuInfo.driver}`);
        rtGpuNote.textContent = parts.join(" · ");
        rtGpuNote.classList.remove("is-hidden", "is-warning");
      } else {
        rtGpuNote.textContent = "";
        rtGpuNote.classList.add("is-hidden");
        rtGpuNote.classList.remove("is-warning");
      }
    }
    if (rtSwitchBtn) {
      const highlightUpgrade = Boolean(
        rtCompat && (rtCompat.mismatch || rtCompat.upgrade_available) && !rtCompat.driver_warning
      );
      rtSwitchBtn.className = highlightUpgrade ? "btn btn-sm btn-accent-soft" : "btn btn-sm";
    }

    const groups = typeof getFeatureGroups === "function" ? getFeatureGroups(boot) : [];
    const totalGroups = groups.length || 3;
    const readyAsrModels = asrModels.filter((m) => m.ready);
    const readyOptionalVocalSep = (
      typeof getVocalSeparatorModels === "function" ? getVocalSeparatorModels(boot) : []
    ).filter((m) => m.removable && m.ready);
    const readyNonStt = groups.filter((g) => g.key !== "stt" && g.ready);
    const readyGroupCount = groups.filter((g) => (g.key === "stt" ? g.ready || readyAsrModels.length > 0 : g.ready)).length;
    const badgeEl = container.querySelector("#set-models-badge");
    const summaryEl = container.querySelector("#set-models-summary");
    if (badgeEl) {
      badgeEl.textContent = `已就绪 ${readyGroupCount}/${totalGroups} 组`;
      badgeEl.className = `pill mono ${
        readyGroupCount >= totalGroups ? "pill-success" : readyGroupCount > 0 ? "pill-amber" : ""
      }`.trim();
    }
    if (summaryEl) {
      const extraModelLabels = [...readyOptionalVocalSep, ...readyAsrModels].map((m) => m.label);
      const asrNamesText = extraModelLabels.length ? `已安装：${extraModelLabels.join("、")}` : "";
      let text = "当前为零模型纯审听工作台（可随时按需补装提取模型）";
      if (readyGroupCount >= totalGroups && asrNamesText) {
        text = `全部功能组已就绪 · ${asrNamesText}`;
      } else if (readyNonStt.length > 0 && asrNamesText) {
        text = `${readyNonStt.map((g) => g.label).join(" · ")} 已就绪 · ${asrNamesText}`;
      } else if (asrNamesText) {
        text = asrNamesText;
      } else if (readyNonStt.length > 0) {
        text = `${readyNonStt.map((g) => g.label).join(" · ")} 已就绪（尚未安装 STT 识别模型）`;
      }
      summaryEl.textContent = text;
      summaryEl.title = text;
    }
  }

  let generalSettingsChain = Promise.resolve(true);
  const enqueueGeneralSettingsTask = (taskFn) => {
    const next = generalSettingsChain.catch(() => false).then(taskFn);
    generalSettingsChain = next;
    return next;
  };

  async function savePatch(patch, label = "设置已保存", { section = null, toastMs = 1800, submitSeq = null } = {}) {
    const st = section ? formState[section] : null;
    const targetSeq = st ? (submitSeq !== null ? submitSeq : st.editSeq) : null;
    if (st && targetSeq !== null) {
      st.queuedSeq = Math.max(st.queuedSeq, targetSeq);
    }
    const exec = async () => {
      try {
        await updateSettings(patch);
        if (st && targetSeq !== null) {
          markSectionSaved(section, targetSeq);
        }
        toast.success(label, toastMs);
        return true;
      } catch {
        if (st && targetSeq !== null && st.queuedSeq === targetSeq) {
          st.queuedSeq = st.savedSeq;
        }
        return false;
      }
    };
    const ok = st ? await enqueueSectionTask(section, exec) : await enqueueGeneralSettingsTask(exec);
    if (st || !ok) {
      syncUI();
    }
    return ok;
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
  bindCheck("#set-bottom-transcript", "review_show_bottom_transcript");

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

  // Vocal separator model, overlap & custom weight/config bindings
  container.querySelector("#set-vocal-sep-manage-btn")?.addEventListener("click", () => {
    openInstallModal?.();
  });

  container.querySelector("#set-vocal-sep-model").addEventListener("change", (ev) => {
    const nextModel = String(ev.target.value || "").trim();
    if (!nextModel) return;
    savePatch({ vocal_separator_model: nextModel }, "默认人声分离模型已保存");
  });

  container.querySelector("#set-vocal-sep-overlap").addEventListener("change", (ev) => {
    const nextOverlap = Number(ev.target.value) === 4 ? 4 : 2;
    savePatch({ vocal_separator_overlap: nextOverlap }, "人声分离重叠倍率已保存");
  });

  const vocalSepPathEl = container.querySelector("#set-vocal-sep-path");
  vocalSepPathEl.addEventListener("input", () => {
    markSectionDirty("vocalSepPath");
  });
  const commitVocalSepPath = async () => {
    const st = formState.vocalSepPath;
    const submitSeq = st.editSeq;
    const nextPath = String(vocalSepPathEl.value || "").trim();
    const hasInFlight = st.inFlight > 0;
    if (hasInFlight && st.queuedSeq >= submitSeq) {
      return;
    }
    if (!hasInFlight && nextPath === String(store.settings.vocal_separator_path || "").trim()) {
      markSectionSaved("vocalSepPath", submitSeq);
      return;
    }
    await savePatch({ vocal_separator_path: nextPath }, "自定义人声分离权重路径已保存", {
      section: "vocalSepPath",
      submitSeq,
    });
  };
  vocalSepPathEl.addEventListener("change", commitVocalSepPath);
  vocalSepPathEl.addEventListener("blur", commitVocalSepPath);
  vocalSepPathEl.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      commitVocalSepPath();
    }
  });

  container.querySelector("#set-vocal-sep-pick-path").addEventListener("click", async () => {
    try {
      const picked = await api.post("/api/dialog/pick-files", {
        kind: "vocal_model",
        title: "选择人声分离模型权重",
        multiple: false,
      });
      const chosenPath = Array.isArray(picked) ? picked[0] : typeof picked === "string" ? picked : "";
      if (!chosenPath) return;
      vocalSepPathEl.value = chosenPath;
      const submitSeq = markSectionDirty("vocalSepPath");
      await savePatch({ vocal_separator_path: chosenPath }, "自定义人声分离权重路径已保存", {
        section: "vocalSepPath",
        submitSeq,
      });
    } catch (err) {
      toast.error(`选择权重文件失败：${err.message}`);
    }
  });

  const vocalSepConfigEl = container.querySelector("#set-vocal-sep-config-path");
  vocalSepConfigEl.addEventListener("input", () => {
    markSectionDirty("vocalSepConfigPath");
  });
  const commitVocalSepConfigPath = async () => {
    const st = formState.vocalSepConfigPath;
    const submitSeq = st.editSeq;
    const nextPath = String(vocalSepConfigEl.value || "").trim();
    const hasInFlight = st.inFlight > 0;
    if (hasInFlight && st.queuedSeq >= submitSeq) {
      return;
    }
    if (!hasInFlight && nextPath === String(store.settings.vocal_separator_config_path || "").trim()) {
      markSectionSaved("vocalSepConfigPath", submitSeq);
      return;
    }
    await savePatch({ vocal_separator_config_path: nextPath }, "自定义人声分离配置路径已保存", {
      section: "vocalSepConfigPath",
      submitSeq,
    });
  };
  vocalSepConfigEl.addEventListener("change", commitVocalSepConfigPath);
  vocalSepConfigEl.addEventListener("blur", commitVocalSepConfigPath);
  vocalSepConfigEl.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      commitVocalSepConfigPath();
    }
  });

  container.querySelector("#set-vocal-sep-pick-config").addEventListener("click", async () => {
    try {
      const picked = await api.post("/api/dialog/pick-files", {
        kind: "yaml",
        title: "选择 Roformer 模型配置文件 (.yaml)",
        multiple: false,
      });
      const chosenPath = Array.isArray(picked) ? picked[0] : typeof picked === "string" ? picked : "";
      if (!chosenPath) return;
      vocalSepConfigEl.value = chosenPath;
      const submitSeq = markSectionDirty("vocalSepConfigPath");
      await savePatch({ vocal_separator_config_path: chosenPath }, "自定义人声分离配置路径已保存", {
        section: "vocalSepConfigPath",
        submitSeq,
      });
    } catch (err) {
      toast.error(`选择配置文件失败：${err.message}`);
    }
  });

  // ASR model, custom engine / ASR API & 100-language bindings
  container.querySelector("#set-asr-manage-btn")?.addEventListener("click", () => {
    openInstallModal?.();
  });

  container.querySelector("#set-asr-model").addEventListener("change", (ev) => {
    const nextModel = String(ev.target.value || "").trim();
    if (!nextModel) return;
    const prevModel = String(store.settings.asr_model || "").trim();
    revealAsrApi = false;
    let nextEngine;
    if (nextModel === "custom") {
      if (prevModel !== "custom") {
        const hasLocalPath = Boolean(String(store.settings.asr_model_path || "").trim());
        const apiReady = typeof isAsrApiConfigured === "function" ? isAsrApiConfigured(store.settings) : false;
        nextEngine = !hasLocalPath && apiReady ? "openai_api" : "auto";
      } else {
        nextEngine =
          typeof resolveAsrEngine === "function"
            ? resolveAsrEngine("custom", store.settings.asr_engine || "auto", store.bootstrap)
            : store.settings.asr_engine || "auto";
      }
    } else {
      nextEngine =
        typeof resolveAsrEngine === "function"
          ? resolveAsrEngine(nextModel, store.settings.asr_engine || "auto", store.bootstrap)
          : "whisper";
    }
    savePatch({ asr_model: nextModel, asr_engine: nextEngine }, "默认 ASR 模型已保存");
  });

  container.querySelector("#set-asr-engine").addEventListener("change", (ev) => {
    const rawEngine = String(ev.target.value || "auto").trim();
    const nextEngine =
      typeof resolveAsrEngine === "function"
        ? resolveAsrEngine("custom", rawEngine, store.bootstrap)
        : rawEngine || "auto";
    revealAsrApi = false;
    savePatch({ asr_model: "custom", asr_engine: nextEngine }, "自定义 ASR 接入方式已保存");
  });

  const asrPathInputEl = container.querySelector("#set-asr-model-path");
  asrPathInputEl.addEventListener("input", () => {
    markSectionDirty("asrPath");
  });
  const commitCustomAsrPath = async () => {
    const st = formState.asrPath;
    const submitSeq = st.editSeq;
    const nextPath = String(asrPathInputEl.value || "").trim();
    const hasInFlight = st.inFlight > 0;
    if (hasInFlight && st.queuedSeq >= submitSeq) {
      return;
    }
    if (!hasInFlight && nextPath === String(store.settings.asr_model_path || "").trim()) {
      markSectionSaved("asrPath", submitSeq);
      return;
    }
    await savePatch({ asr_model_path: nextPath }, "自定义模型目录已保存", {
      section: "asrPath",
      submitSeq,
    });
  };
  asrPathInputEl.addEventListener("change", commitCustomAsrPath);
  asrPathInputEl.addEventListener("blur", commitCustomAsrPath);

  container.querySelector("#set-pick-asr-path").addEventListener("click", async () => {
    try {
      const folder = await api.post("/api/dialog/pick-folder", {
        title: "选择自定义本地 ASR 模型目录",
        initial_dir: asrPathInputEl.value || store.bootstrap?.install_root || "",
      });
      if (!folder) return;
      asrPathInputEl.value = folder;
      const submitSeq = markSectionDirty("asrPath");
      await savePatch({ asr_model_path: folder }, "自定义模型目录已保存", {
        section: "asrPath",
        submitSeq,
      });
    } catch (err) {
      toast.error(`选择目录失败：${err.message}`);
    }
  });

  // Custom ASR API (OpenAI-compatible) bindings
  const asrApiUrlInputEl = container.querySelector("#set-asr-api-base-url");
  const asrApiModelInputEl = container.querySelector("#set-asr-api-model");
  const asrApiKeyInputEl = container.querySelector("#set-asr-api-key");
  const asrApiSaveBtn = container.querySelector("#set-asr-api-save");
  const asrApiTestBtn = container.querySelector("#set-asr-api-test");
  const asrApiClearKeyBtn = container.querySelector("#set-asr-api-clear-key");
  const asrApiTestStatusEl = container.querySelector("#set-asr-api-test-status");
  let asrApiTestSeq = 0;
  let asrApiInFlightToken = 0;

  const setAsrApiTestStatus = (mode, text, title = "") => {
    if (!asrApiTestStatusEl) return;
    asrApiTestStatusEl.textContent = text || "";
    asrApiTestStatusEl.title = title || text || "";
    asrApiTestStatusEl.className = `llm-test-status ${mode ? `is-${mode}` : ""}`.trim();
  };

  const invalidateAsrApiTest = () => {
    asrApiTestSeq += 1;
    asrApiInFlightToken = 0;
    setAsrApiTestStatus("", "");
    if (asrApiTestBtn) asrApiTestBtn.disabled = false;
  };

  const markAsrApiDirty = () => {
    markSectionDirty("asrApi");
    invalidateAsrApiTest();
    _syncApiKeyPlaceholder("asr");
    if (_needsNewKeyForChangedUrl("asr", asrApiUrlInputEl?.value, asrApiKeyInputEl?.value)) {
      setAsrApiTestStatus("err", "接口地址已更改，请重新填写 API Key 或先点击「清除 Key」");
    }
  };
  asrApiUrlInputEl?.addEventListener("input", markAsrApiDirty);
  asrApiModelInputEl?.addEventListener("input", markAsrApiDirty);
  asrApiKeyInputEl?.addEventListener("input", markAsrApiDirty);

  asrApiSaveBtn?.addEventListener("click", async () => {
    const baseUrl = String(container.querySelector("#set-asr-api-base-url").value || "").trim();
    const model = String(container.querySelector("#set-asr-api-model").value || "").trim();
    const apiKeyInput = container.querySelector("#set-asr-api-key");
    const apiKey = String(apiKeyInput.value || "").trim();
    if (_needsNewKeyForChangedUrl("asr", baseUrl, apiKey)) {
      const warnMsg = "ASR 接口地址已更改，出于安全原因不会沿用旧密钥；请为新地址重新填写 API Key，或先点击「清除 Key」清空旧密钥";
      setAsrApiTestStatus("err", "接口地址已更改，请重新填写 API Key 或先点击「清除 Key」", warnMsg);
      toast.warn(warnMsg, 4800);
      apiKeyInput?.focus();
      return;
    }
    const patch = {
      asr_api_base_url: baseUrl,
      asr_api_model: model,
    };
    if (apiKey) {
      patch.asr_api_key = apiKey;
    }
    const effectiveSaved =
      typeof resolveEffectiveAsrModel === "function"
        ? resolveEffectiveAsrModel(store.settings.asr_model, store.bootstrap)
        : store.settings.asr_model;
    if (store.settings.asr_model === "custom" || !effectiveSaved) {
      patch.asr_model = "custom";
      patch.asr_engine = "openai_api";
    }
    const submitSeq = formState.asrApi.editSeq;
    asrApiSaveBtn.disabled = true;
    try {
      const ok = await savePatch(patch, "ASR API 配置已保存", {
        section: "asrApi",
        toastMs: 2000,
        submitSeq,
      });
      if (ok) {
        if (formState.asrApi.editSeq === submitSeq && formState.asrApi.inFlight === 0) {
          apiKeyInput.value = "";
        }
        invalidateAsrApiTest();
      }
    } finally {
      asrApiSaveBtn.disabled = false;
    }
  });

  asrApiClearKeyBtn?.addEventListener("click", async () => {
    if (!store.settings.asr_api_key_set) return;
    const ok = await modal.confirm({
      title: "清除已保存的 ASR API Key",
      message: "确认清除当前已保存的 ASR API Key？清除后需重新填写才可调用 OpenAI 兼容 ASR 服务。",
      confirmText: "确认清除",
      danger: true,
    });
    if (!ok) return;
    const submitSeq = formState.asrApi.editSeq;
    asrApiClearKeyBtn.disabled = true;
    const cleared = await enqueueSectionTask("asrApi", async () => {
      try {
        await updateSettings({ asr_clear_api_key: true });
        const apiKeyInput = container.querySelector("#set-asr-api-key");
        if (apiKeyInput && formState.asrApi.editSeq === submitSeq && formState.asrApi.inFlight <= 1) {
          apiKeyInput.value = "";
          if (
            String(asrApiUrlInputEl?.value || "") === String(store.settings.asr_api_base_url || "") &&
            String(asrApiModelInputEl?.value || "") === String(store.settings.asr_api_model || "")
          ) {
            markSectionSaved("asrApi", submitSeq);
          }
        }
        invalidateAsrApiTest();
        toast.success("已清除保存的 ASR API Key", 2000);
        return true;
      } catch {
        return false;
      }
    });
    if (!cleared) syncUI();
  });

  asrApiTestBtn?.addEventListener("click", async () => {
    const baseUrl = String(asrApiUrlInputEl?.value || "").trim();
    const model = String(asrApiModelInputEl?.value || "").trim();
    const apiKey = String(asrApiKeyInputEl?.value || "").trim();
    if (!baseUrl || !model) {
      const warnMsg =
        !baseUrl && !model
          ? "请先填写 ASR 接口地址与模型名称"
          : !baseUrl
          ? "请先填写 ASR 接口地址"
          : "请先填写 ASR 模型名称";
      setAsrApiTestStatus("err", warnMsg);
      toast.warn(warnMsg, 3200);
      (!baseUrl ? asrApiUrlInputEl : asrApiModelInputEl)?.focus();
      return;
    }
    if (_needsNewKeyForChangedUrl("asr", baseUrl, apiKey)) {
      const warnMsg = "ASR 接口地址已更改，出于安全原因不会把旧密钥发送到新地址；请重新填写新接口的 API Key，或先点击「清除 Key」";
      setAsrApiTestStatus("err", "接口地址已更改，请重新填写 API Key 或先点击「清除 Key」", warnMsg);
      toast.warn(warnMsg, 4800);
      asrApiKeyInputEl?.focus();
      return;
    }
    const payload = {
      base_url: baseUrl,
      model,
    };
    if (apiKey) payload.api_key = apiKey;

    const testSeq = ++asrApiTestSeq;
    asrApiInFlightToken = testSeq;
    const editSeqAtStart = formState.asrApi.editSeq;
    asrApiTestBtn.disabled = true;
    setAsrApiTestStatus("loading", "正在测试连接…");
    try {
      const res = await api.post("/api/asr/test", payload);
      if (testSeq !== asrApiTestSeq || formState.asrApi.editSeq !== editSeqAtStart) return;
      if (res && res.ok !== false) {
        const ms = Math.round(Number(res.latency_ms || 0));
        const modelLabel = res.model ? ` · ${res.model}` : "";
        setAsrApiTestStatus("ok", `连接成功 · ${ms} ms${modelLabel}`);
        toast.success(`ASR API 接口测试通过（${ms} ms）`, 2600);
      } else {
        const reason = res?.error || "接口返回异常";
        setAsrApiTestStatus("err", `连接失败：${reason}`);
        toast.error(`ASR API 测试失败：${reason}`);
      }
    } catch (err) {
      if (testSeq !== asrApiTestSeq || formState.asrApi.editSeq !== editSeqAtStart) return;
      setAsrApiTestStatus("err", `连接失败：${err.message}`);
      toast.error(`ASR API 测试失败：${err.message}`);
    } finally {
      if (asrApiInFlightToken === testSeq) {
        asrApiInFlightToken = 0;
        asrApiTestBtn.disabled = false;
      }
    }
  });

  container.querySelector("#set-stt-lang").addEventListener("change", (ev) => {
    const nextLang = String(ev.target.value || "auto").trim().toLowerCase() || "auto";
    savePatch({ stt_language: nextLang }, "默认识别语种已保存");
  });

  // LLM Subtitle Correction bindings
  bindCheck("#set-llm-auto", "use_llm_correction");

  const llmUrlInputEl = container.querySelector("#set-llm-base-url");
  const llmModelInputEl = container.querySelector("#set-llm-model");
  const llmKeyInputEl = container.querySelector("#set-llm-api-key");
  const llmSaveBtn = container.querySelector("#set-llm-save");
  const llmTestBtn = container.querySelector("#set-llm-test");
  const llmClearKeyBtn = container.querySelector("#set-llm-clear-key");
  const llmTestStatusEl = container.querySelector("#set-llm-test-status");
  let llmTestSeq = 0;
  let llmInFlightToken = 0;

  const setLlmTestStatus = (mode, text, title = "") => {
    if (!llmTestStatusEl) return;
    llmTestStatusEl.textContent = text || "";
    llmTestStatusEl.title = title || text || "";
    llmTestStatusEl.className = `llm-test-status ${mode ? `is-${mode}` : ""}`.trim();
  };

  const invalidateLlmTest = () => {
    llmTestSeq += 1;
    llmInFlightToken = 0;
    setLlmTestStatus("", "");
    if (llmTestBtn) llmTestBtn.disabled = false;
  };

  const markLlmDirty = () => {
    markSectionDirty("llm");
    invalidateLlmTest();
    _syncApiKeyPlaceholder("llm");
    if (_needsNewKeyForChangedUrl("llm", llmUrlInputEl?.value, llmKeyInputEl?.value)) {
      setLlmTestStatus("err", "接口地址已更改，请重新填写 API Key 或先点击「清除 Key」");
    }
  };
  llmUrlInputEl?.addEventListener("input", markLlmDirty);
  llmModelInputEl?.addEventListener("input", markLlmDirty);
  llmKeyInputEl?.addEventListener("input", markLlmDirty);

  llmSaveBtn.addEventListener("click", async () => {
    const baseUrl = String(container.querySelector("#set-llm-base-url").value || "").trim();
    const model = String(container.querySelector("#set-llm-model").value || "").trim();
    const apiKeyInput = container.querySelector("#set-llm-api-key");
    const apiKey = String(apiKeyInput.value || "").trim();
    if (_needsNewKeyForChangedUrl("llm", baseUrl, apiKey)) {
      const warnMsg = "LLM 接口地址已更改，出于安全原因不会沿用旧密钥；请为新地址重新填写 API Key，或先点击「清除 Key」清空旧密钥";
      setLlmTestStatus("err", "接口地址已更改，请重新填写 API Key 或先点击「清除 Key」", warnMsg);
      toast.warn(warnMsg, 4800);
      apiKeyInput?.focus();
      return;
    }
    const patch = {
      llm_base_url: baseUrl,
      llm_model: model,
    };
    if (apiKey) {
      patch.llm_api_key = apiKey;
    }
    const submitSeq = formState.llm.editSeq;
    llmSaveBtn.disabled = true;
    try {
      const ok = await savePatch(patch, "LLM 接口配置已保存", {
        section: "llm",
        toastMs: 2000,
        submitSeq,
      });
      if (ok) {
        if (formState.llm.editSeq === submitSeq && formState.llm.inFlight === 0) {
          apiKeyInput.value = "";
        }
        invalidateLlmTest();
      }
    } finally {
      llmSaveBtn.disabled = false;
    }
  });

  llmClearKeyBtn.addEventListener("click", async () => {
    if (!store.settings.llm_api_key_set) return;
    const ok = await modal.confirm({
      title: "清除已保存的 API Key",
      message: "确认清除当前已保存的 LLM API Key？清除后需重新填写才可执行字幕纠偏。",
      confirmText: "确认清除",
      danger: true,
    });
    if (!ok) return;
    const submitSeq = formState.llm.editSeq;
    llmClearKeyBtn.disabled = true;
    const cleared = await enqueueSectionTask("llm", async () => {
      try {
        await updateSettings({ llm_clear_api_key: true });
        const apiKeyInput = container.querySelector("#set-llm-api-key");
        if (apiKeyInput && formState.llm.editSeq === submitSeq && formState.llm.inFlight <= 1) {
          apiKeyInput.value = "";
          if (
            String(llmUrlInputEl?.value || "") === String(store.settings.llm_base_url || "") &&
            String(llmModelInputEl?.value || "") === String(store.settings.llm_model || "")
          ) {
            markSectionSaved("llm", submitSeq);
          }
        }
        invalidateLlmTest();
        toast.success("已清除保存的 API Key", 2000);
        return true;
      } catch {
        return false;
      }
    });
    if (!cleared) syncUI();
  });

  llmTestBtn.addEventListener("click", async () => {
    const baseUrl = String(llmUrlInputEl?.value || "").trim();
    const model = String(llmModelInputEl?.value || "").trim();
    const apiKey = String(llmKeyInputEl?.value || "").trim();
    if (!baseUrl || !model) {
      const warnMsg =
        !baseUrl && !model
          ? "请先填写 LLM 接口地址与模型名称"
          : !baseUrl
          ? "请先填写 LLM 接口地址"
          : "请先填写 LLM 模型名称";
      setLlmTestStatus("err", warnMsg);
      toast.warn(warnMsg, 3200);
      (!baseUrl ? llmUrlInputEl : llmModelInputEl)?.focus();
      return;
    }
    if (_needsNewKeyForChangedUrl("llm", baseUrl, apiKey)) {
      const warnMsg = "LLM 接口地址已更改，出于安全原因不会把旧密钥发送到新地址；请重新填写新接口的 API Key，或先点击「清除 Key」";
      setLlmTestStatus("err", "接口地址已更改，请重新填写 API Key 或先点击「清除 Key」", warnMsg);
      toast.warn(warnMsg, 4800);
      llmKeyInputEl?.focus();
      return;
    }
    const payload = {
      base_url: baseUrl,
      model,
    };
    if (apiKey) payload.api_key = apiKey;

    const testSeq = ++llmTestSeq;
    llmInFlightToken = testSeq;
    const editSeqAtStart = formState.llm.editSeq;
    llmTestBtn.disabled = true;
    setLlmTestStatus("loading", "正在测试连接…");
    try {
      const res = await api.post("/api/llm/test", payload);
      if (testSeq !== llmTestSeq || formState.llm.editSeq !== editSeqAtStart) return;
      if (res && res.ok !== false) {
        const ms = Math.round(Number(res.latency_ms || 0));
        const modelLabel = res.model ? ` · ${res.model}` : "";
        const replyHint = res.reply ? `返回：${res.reply}` : "";
        setLlmTestStatus("ok", `连接成功 · ${ms} ms${modelLabel}`, replyHint);
        toast.success(`LLM 接口测试通过（${ms} ms）`, 2600);
      } else {
        const reason = res?.error || "接口返回异常";
        setLlmTestStatus("err", `连接失败：${reason}`);
        toast.error(`LLM 测试失败：${reason}`);
      }
    } catch (err) {
      if (testSeq !== llmTestSeq || formState.llm.editSeq !== editSeqAtStart) return;
      setLlmTestStatus("err", `连接失败：${err.message}`);
      toast.error(`LLM 测试失败：${err.message}`);
    } finally {
      if (llmInFlightToken === testSeq) {
        llmInFlightToken = 0;
        llmTestBtn.disabled = false;
      }
    }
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
  container.querySelector("#set-switch-runtime-btn").addEventListener("click", () => openRuntimeSwitchModal(ctx));

  bus.on("settings:change", () => syncUI());
  bus.on("bootstrap:updated", () => syncUI());
  syncUI({ forceFormSync: true });
  refreshThemePresets();

  return {
    onActivate: (options = {}) => {
      revealAsrApi = options?.focusSection === "asr-api";
      syncUI();
      refreshThemePresets();
      if (options?.focusSection === "llm") {
        const llmSec = container.querySelector("#set-llm-section");
        if (llmSec) {
          window.requestAnimationFrame(() => {
            llmSec.scrollIntoView({ behavior: "smooth", block: "center" });
            llmSec.classList.remove("is-flash-highlight");
            void llmSec.offsetWidth;
            llmSec.classList.add("is-flash-highlight");
            const urlEl = llmSec.querySelector("#set-llm-base-url");
            if (urlEl && !urlEl.value) urlEl.focus({ preventScroll: true });
          });
        }
      } else if (options?.focusSection === "asr-api") {
        const asrCustomWrap = container.querySelector("#set-asr-custom-wrap");
        if (asrCustomWrap) {
          window.requestAnimationFrame(() => {
            asrCustomWrap.scrollIntoView({ behavior: "smooth", block: "center" });
            asrCustomWrap.classList.remove("is-flash-highlight");
            void asrCustomWrap.offsetWidth;
            asrCustomWrap.classList.add("is-flash-highlight");
            const urlEl = asrCustomWrap.querySelector("#set-asr-api-base-url");
            const modelEl = asrCustomWrap.querySelector("#set-asr-api-model");
            const keyEl = asrCustomWrap.querySelector("#set-asr-api-key");
            if (urlEl && !urlEl.value) {
              urlEl.focus({ preventScroll: true });
            } else if (modelEl && !modelEl.value) {
              modelEl.focus({ preventScroll: true });
            } else if (keyEl && !store.settings.asr_api_key_set) {
              keyEl.focus({ preventScroll: true });
            }
          });
        }
      }
    },
  };
}

// ============================================================================
// 2. Runtime Profile Switch Modal (callable from Settings View)
// ============================================================================

async function _flushReviewBeforeRelaunch(ctx, actionLabel) {
  const { store, toast } = ctx || {};
  const flushFn =
    typeof store?.controllers?.review?.flushBeforeClose === "function"
      ? () => store.controllers.review.flushBeforeClose()
      : typeof ctx?.flushBeforeClose === "function"
      ? () => ctx.flushBeforeClose()
      : null;
  if (!flushFn) return true;
  let ok = false;
  try {
    ok = Boolean(await flushFn());
  } catch {
    ok = false;
  }
  if (!ok) {
    toast?.error?.(`审听台存在未保存的编辑或保存失败，已中止${actionLabel}，请先处理未保存的审听编辑`, 6500);
    return false;
  }
  return true;
}

export function openRuntimeSwitchModal(ctx) {
  const { api, bus, store, toast, modal, escapeHtml, refreshBootstrap, getBootstrapProbeSeq } = ctx;
  const boot = store.bootstrap || {};
  const compat = _getRuntimeCompat(boot) || _getRuntimeCompat(store.updateInfo);
  const profiles = _getRuntimeProfiles(compat);
  const installedId = String(compat?.installed_profile || "none");
  const installedLine = _getInstalledDisplayLine(compat, boot);
  const installedShort = _getInstalledShortLabel(compat, boot) || "当前环境";
  const recId = String(compat?.recommended_profile || "cu118");
  const recShort = _getRecommendedShortLabel(compat);
  const gpuInfo = _getGpuSummary(compat, null, boot.gpu);
  const driverWarning = String(compat?.driver_warning || "").trim();

  let selectedProfile = "auto";
  let switching = false;
  let closed = false;
  let unsub = null;
  let reconciler = null;

  const cleanupSub = () => {
    if (unsub) {
      unsub();
      unsub = null;
    }
    if (reconciler) {
      reconciler.dispose();
      reconciler = null;
    }
  };

  const getEffectiveProfile = (choice) => (choice === "auto" ? recId : choice);
  const getProfileEstText = (profileId) => {
    const p = _findRuntimeProfile(compat, profileId);
    const mb = Number(p?.estimated_download_mb || (profileId === recId ? compat?.estimated_download_mb : 0) || 0);
    return mb > 0 ? `约 ${_formatMbReadable(mb)}` : "待测体积";
  };

  const autoDesc = gpuInfo.name
    ? `按检测到的 ${gpuInfo.name}${gpuInfo.capText ? ` (${gpuInfo.capText})` : ""} 自动匹配 ${recShort}`
    : `自动选择适合当前设备的 ${recShort}`;

  const optionItemsHtml = [
    `
      <label class="runtime-profile-option is-selected" data-rt-opt="auto">
        <div class="runtime-profile-main">
          <input type="radio" name="rt-switch-profile" value="auto" checked />
          <div class="runtime-profile-info">
            <div class="runtime-profile-title-row">
              <span class="runtime-profile-title">自动推荐</span>
              <span class="pill pill-amber">${escapeHtml(recShort)}</span>
            </div>
            <span class="runtime-profile-desc">${escapeHtml(autoDesc)}</span>
          </div>
        </div>
        <span class="mono muted runtime-profile-size">${escapeHtml(getProfileEstText(recId))}</span>
      </label>
    `,
    ...profiles.map((p) => {
      const isCurrent = installedId === p.id;
      const isRec = recId === p.id;
      return `
        <label class="runtime-profile-option" data-rt-opt="${escapeHtml(p.id)}">
          <div class="runtime-profile-main">
            <input type="radio" name="rt-switch-profile" value="${escapeHtml(p.id)}" />
            <div class="runtime-profile-info">
              <div class="runtime-profile-title-row">
                <span class="runtime-profile-title">${escapeHtml(p.short_label)}</span>
                ${isCurrent ? `<span class="pill pill-success">当前已装</span>` : ""}
                ${isRec ? `<span class="pill pill-info">显卡推荐</span>` : ""}
              </div>
              <span class="runtime-profile-desc">${escapeHtml(p.label)}${p.description ? ` · ${escapeHtml(p.description)}` : ""}</span>
            </div>
          </div>
          <span class="mono muted runtime-profile-size">${escapeHtml(getProfileEstText(p.id))}</span>
        </label>
      `;
    }),
  ].join("");

  let triggerSwitch = null;

  const handle = modal.open({
    title: "切换 AI 运行库",
    size: "md",
    busyGuard: () => (switching ? "运行库正在切换中，请等待完成" : false),
    bodyHtml: `
      <div class="runtime-switch-summary">
        <div class="runtime-switch-summary-row">
          <span class="muted">当前运行环境</span>
          <span class="mono runtime-switch-summary-val">${escapeHtml(installedLine)}</span>
        </div>
        ${
          gpuInfo.name
            ? `<div class="runtime-switch-summary-row">
                <span class="muted">检测到显卡</span>
                <span class="mono runtime-switch-summary-val">${escapeHtml(gpuInfo.name)}${gpuInfo.capText ? ` (${escapeHtml(gpuInfo.capText)})` : ""}${gpuInfo.driver ? ` · 驱动 ${escapeHtml(gpuInfo.driver)}` : ""}</span>
              </div>`
            : ""
        }
      </div>

      ${
        driverWarning
          ? `<div class="runtime-driver-alert" role="alert">
              <svg class="ico runtime-alert-ico" viewBox="0 0 16 16" fill="none" aria-hidden="true">
                <path d="M8 2.2L14.2 13H1.8L8 2.2z" stroke="currentColor" stroke-width="1.35" stroke-linejoin="round"/>
                <path d="M8 6.2v3.2M8 11.2h.01" stroke="currentColor" stroke-width="1.45" stroke-linecap="round"/>
              </svg>
              <div class="runtime-driver-alert-body">
                <div class="runtime-driver-alert-title">驱动版本提醒</div>
                <div class="runtime-driver-alert-msg">${escapeHtml(driverWarning)}</div>
              </div>
            </div>`
          : ""
      }

      <div class="runtime-profile-list" id="rt-profile-list" role="radiogroup" aria-label="目标运行库版本">
        ${optionItemsHtml}
      </div>

      <div class="runtime-switch-note" id="rt-switch-note"></div>

      <label class="check-label runtime-switch-relaunch">
        <input type="checkbox" id="rt-switch-relaunch" checked />
        <span>切换完成后自动重启 Voice Extractor Studio（推荐）</span>
      </label>

      <div class="install-modal-progress runtime-switch-progress is-hidden" id="rt-prog-wrap">
        <div class="install-modal-prog-head">
          <span class="truncate" id="rt-prog-msg">正在准备切换运行库…</span>
          <span class="mono" id="rt-prog-pct" style="color:var(--accent);">0%</span>
        </div>
        <div class="progress-track"><div class="progress-fill" id="rt-prog-fill"></div></div>
      </div>
    `,
    footerButtons: [
      { id: "rt-cancel-btn", label: "取消", className: "btn-ghost" },
      {
        id: "rt-confirm-btn",
        label: "开始切换运行库",
        className: "btn-primary",
        onClick: () => {
          triggerSwitch?.();
        },
      },
    ],
    onMount: ({ body, footer, setLocked }) => {
      const listEl = body.querySelector("#rt-profile-list");
      const noteEl = body.querySelector("#rt-switch-note");
      const relaunchChk = body.querySelector("#rt-switch-relaunch");
      const progWrap = body.querySelector("#rt-prog-wrap");
      const msgEl = body.querySelector("#rt-prog-msg");
      const pctEl = body.querySelector("#rt-prog-pct");
      const fillEl = body.querySelector("#rt-prog-fill");
      const cancelBtn = footer?.querySelector("#rt-cancel-btn");
      const confirmBtn = footer?.querySelector("#rt-confirm-btn");

      const setControlsDisabled = (disabled) => {
        if (confirmBtn) confirmBtn.disabled = disabled;
        if (cancelBtn) cancelBtn.disabled = disabled;
        if (relaunchChk) relaunchChk.disabled = disabled;
        body.querySelectorAll('input[name="rt-switch-profile"]').forEach((r) => {
          r.disabled = disabled;
          r.closest(".runtime-profile-option")?.classList.toggle("is-disabled", disabled);
        });
      };

      const syncOptionUI = () => {
        body.querySelectorAll(".runtime-profile-option").forEach((el) => {
          const isSel = el.dataset.rtOpt === selectedProfile;
          el.classList.toggle("is-selected", isSel);
          const radio = el.querySelector('input[type="radio"]');
          if (radio) radio.checked = isSel;
        });

        const effId = getEffectiveProfile(selectedProfile);
        const effMeta = _findRuntimeProfile(compat, effId);
        const effShort = effMeta?.short_label || effId;
        const estText = getProfileEstText(effId);

        if (noteEl) {
          noteEl.classList.remove("is-warning");
          if (effId === "cu128" && driverWarning) {
            noteEl.classList.add("is-warning");
            noteEl.textContent = `注意：当前驱动不满足 CUDA 12.8 要求，建议先升级 NVIDIA 驱动后再切换至 ${effShort}。`;
          } else if (effId === "cu118" && gpuInfo.hasBlackwell) {
            noteEl.classList.add("is-warning");
            noteEl.textContent = "注意：RTX 50 系显卡在 CUDA 11.8 下可能无法正常启用 GPU 加速，建议优先选择自动推荐或 50 系专版。";
          } else if (installedId === effId) {
            noteEl.textContent = `所选目标与当前已装环境（${installedShort}）一致，继续执行将重新下载校验并覆盖修复运行库（${estText}）。`;
          } else {
            noteEl.textContent = `将切换至 ${effShort}（预计下载 ${estText}），已下载的本地 AI 模型与用户配置会保留。`;
          }
        }
        if (confirmBtn && !switching) {
          confirmBtn.textContent = installedId === effId ? "重新部署此运行库" : "开始切换运行库";
        }
      };

      const attachProgressListener = (relaunchOnFinish) => {
        const handleRuntimeProgress = (ev, { skipRefresh = false } = {}) => {
          _syncBootstrapTaskSnapshot(store, "runtime_progress", ev);
          if (closed || !switching) return;
          progWrap?.classList.remove("is-hidden", "is-error");
          const pct = Math.max(0, Math.min(100, Math.round((Number(ev.progress) || 0) * 100)));
          if (msgEl && ev.message) msgEl.textContent = ev.message;
          if (pctEl) pctEl.textContent = `${pct}%`;
          if (fillEl) fillEl.style.width = `${pct}%`;

          if (ev.status === "complete") {
            switching = false;
            setLocked(false);
            cleanupSub();
            progWrap?.classList.add("is-complete");
            if (pctEl) pctEl.textContent = "100%";
            if (fillEl) fillEl.style.width = "100%";
            if (cancelBtn) {
              cancelBtn.disabled = false;
              cancelBtn.textContent = "完成";
            }
            if (confirmBtn) {
              confirmBtn.disabled = true;
              confirmBtn.textContent = "已完成";
            }
            if (relaunchOnFinish) {
              if (msgEl) msgEl.textContent = "运行库切换完成，程序正在自动重启…";
              toast.success("运行库切换完成，正在重新启动 Voice Extractor Studio", 6500);
            } else {
              if (msgEl) msgEl.textContent = "运行库切换完成，请重启软件以启用新环境。";
              toast.success("运行库已切换完成，请重启软件以生效", 6500);
              if (!skipRefresh) refreshBootstrap?.().catch(() => {});
            }
          } else if (ev.status === "error") {
            switching = false;
            setLocked(false);
            cleanupSub();
            setControlsDisabled(false);
            syncOptionUI();
            const errMsg = ev.error || ev.message || "未知错误";
            progWrap?.classList.add("is-error");
            if (msgEl) msgEl.textContent = `切换失败：${errMsg}`;
            toast.error(`运行库切换失败：${errMsg}`, 7000);
          }
        };

        cleanupSub();
        unsub = bus.on("runtime_progress", (ev) => {
          reconciler?.noteLiveProgress();
          handleRuntimeProgress(ev);
        });
        reconciler = createTaskReconciler({
          bus,
          refreshBootstrap,
          getProbeSeq: getBootstrapProbeSeq,
          isActive: () => !closed && switching,
          onData: (data) => {
            const task = data?.tasks?.runtime_progress;
            if (!task || task.status === "idle") {
              switching = false;
              setLocked(false);
              cleanupSub();
              setControlsDisabled(false);
              syncOptionUI();
              if (msgEl) msgEl.textContent = "连接已恢复，运行库切换任务已结束，当前环境状态已同步。";
              toast.info("连接已恢复，运行库切换任务已结束并已解除锁定", 5000);
              return;
            }
            handleRuntimeProgress(task, { skipRefresh: true });
          },
          onExhausted: () => {
            switching = false;
            setLocked(false);
            cleanupSub();
            setControlsDisabled(false);
            syncOptionUI();
            progWrap?.classList.add("is-error");
            if (msgEl) msgEl.textContent = "连接已恢复，但状态同步多次失败，已解除锁定，请刷新检查环境。";
            toast.warn("连接恢复后无法获取运行库切换状态，已解除锁定，请检查环境或重试", 6000);
          },
        });
      };

      listEl?.addEventListener("change", (ev) => {
        const radio = ev.target.closest('input[name="rt-switch-profile"]');
        if (!radio || radio.disabled) return;
        selectedProfile = radio.value || "auto";
        syncOptionUI();
      });

      triggerSwitch = async () => {
        if (switching) return;
        const relaunch = Boolean(relaunchChk?.checked);
        switching = true;
        setLocked(true, "运行库正在切换中，请等待完成");
        setControlsDisabled(true);
        progWrap?.classList.remove("is-hidden", "is-error", "is-complete");
        if (relaunch) {
          if (msgEl) msgEl.textContent = "正在保存当前审听编辑…";
          const flushed = await _flushReviewBeforeRelaunch(ctx, "切换运行库并重启");
          if (closed) return;
          if (!flushed) {
            switching = false;
            setLocked(false);
            setControlsDisabled(false);
            syncOptionUI();
            progWrap?.classList.add("is-error");
            if (msgEl) msgEl.textContent = "审听台存在未保存的编辑或保存失败，已中止切换运行库并重启";
            return;
          }
        }
        if (msgEl) msgEl.textContent = "正在启动运行库切换…";
        if (pctEl) pctEl.textContent = "0%";
        if (fillEl) fillEl.style.width = "0%";

        attachProgressListener(relaunch);

        try {
          await api.post("/api/runtime/switch", {
            target_profile: selectedProfile,
            relaunch,
          });
          if (closed || !switching) return;
          reconciler?.markStarted();
        } catch (err) {
          if (closed) return;
          switching = false;
          setLocked(false);
          cleanupSub();
          setControlsDisabled(false);
          syncOptionUI();
          progWrap?.classList.add("is-error");
          if (msgEl) msgEl.textContent = `启动切换失败：${err.message}`;
          toast.error(`启动运行库切换失败：${err.message}`, 6500);
        }
      };

      syncOptionUI();

      // Re-attach seamlessly if a runtime switch task is already running
      const activeTask = store.bootstrap?.tasks?.runtime_progress;
      if (activeTask && activeTask.status === "running") {
        switching = true;
        setLocked(true, "运行库正在切换中，请等待完成");
        setControlsDisabled(true);
        progWrap?.classList.remove("is-hidden", "is-error", "is-complete");
        const pct = Math.max(0, Math.min(100, Math.round((Number(activeTask.progress) || 0) * 100)));
        if (msgEl) msgEl.textContent = activeTask.message || "正在切换运行库…";
        if (pctEl) pctEl.textContent = `${pct}%`;
        if (fillEl) fillEl.style.width = `${pct}%`;
        attachProgressListener(Boolean(relaunchChk?.checked));
        reconciler?.markStarted();
        const mountProbeSeq =
          typeof getBootstrapProbeSeq === "function" ? getBootstrapProbeSeq()?.current ?? 0 : 0;
        queueMicrotask(() => {
          if (closed || !switching || !reconciler) return;
          const seqInfo = typeof getBootstrapProbeSeq === "function" ? getBootstrapProbeSeq() : null;
          if (seqInfo && (seqInfo.reconciling || seqInfo.current > mountProbeSeq)) return;
          reconciler.verifyNow?.();
        });
      }
    },
    onClose: () => {
      closed = true;
      cleanupSub();
    },
  });

  return handle;
}

// ============================================================================
// 3. Online Updater Modal (callable from Header, Settings & Setup Gate)
// ============================================================================

export async function openUpdaterModal(ctx) {
  const { api, bus, store, toast, modal, escapeHtml, setUpdateIndicator, refreshBootstrap, getBootstrapProbeSeq } = ctx;

  let unsub = null;
  let reconciler = null;
  let closed = false;
  let applying = false;
  let checkSeq = 0;

  const cleanupSub = () => {
    if (unsub) {
      unsub();
      unsub = null;
    }
    if (reconciler) {
      reconciler.dispose();
      reconciler = null;
    }
  };

  const handle = modal.open({
    title: "软件在线更新",
    size: "lg",
    busyGuard: () => (applying ? "软件更新正在进行中，请等待完成" : false),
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

  const createRecheckButtons = () => {
    const repairBtn = document.createElement("button");
    repairBtn.type = "button";
    repairBtn.id = "upd-repair-btn";
    repairBtn.className = "btn btn-sm";
    repairBtn.textContent = "校验并修复程序文件";
    repairBtn.addEventListener("click", () => runCheck({ repair: true }));

    const recheckBtn = document.createElement("button");
    recheckBtn.type = "button";
    recheckBtn.id = "upd-recheck-btn";
    recheckBtn.className = "btn btn-sm";
    recheckBtn.textContent = "重新检查";
    recheckBtn.addEventListener("click", () => runCheck());

    return [repairBtn, recheckBtn];
  };

  const runCheck = async ({ repair = false } = {}) => {
    const isRepair = Boolean(repair);
    const seq = ++checkSeq;
    cleanupSub();
    const loadingText = isRepair
      ? "正在校验本地程序文件完整性…"
      : "正在连接更新服务器检查最新版本…";
    handle.body.innerHTML = `
      <div class="updater-loading">
        <span class="studio-spinner" aria-hidden="true"></span>
        <div class="updater-loading-text">${escapeHtml(loadingText)}</div>
      </div>
    `;
    setSimpleFooter();

    let info = null;
    try {
      info = await api.get(isRepair ? "/api/updates/check?repair=1" : "/api/updates/check");
      if (closed || seq !== checkSeq) return;
    } catch (err) {
      if (closed || seq !== checkSeq) return;
      const errText = err?.message || "无法连接更新服务器";
      handle.body.innerHTML = `
        <div class="updater-error-box">
          <div class="updater-error-info">
            <div class="updater-error-title">${isRepair ? "校验程序文件失败" : "检查更新失败"}</div>
            <div class="updater-error-msg">${escapeHtml(errText)}</div>
            <div class="muted" style="font-size:11.5px;">请检查网络连接或稍后重试。</div>
          </div>
          <button class="btn btn-primary" id="upd-retry-btn" type="button">${isRepair ? "重新校验" : "重新检查"}</button>
        </div>
      `;
      handle.body.querySelector("#upd-retry-btn")?.addEventListener("click", () => {
        runCheck({ repair: isRepair });
      });
      setSimpleFooter();
      return;
    }

    const isRepairMode = Boolean(info?.repair_mode ?? isRepair);
    const repairUnverified = isRepairMode && info?.repair_verified === false;
    const rtCompat = _getRuntimeCompat(info) || _getRuntimeCompat(store?.bootstrap);
    const rtMig =
      info && typeof info.runtime_migration === "object" && info.runtime_migration !== null
        ? info.runtime_migration
        : null;
    const hasCodeUpdate =
      typeof info?.has_code_update === "boolean"
        ? info.has_code_update
        : Boolean(info?.has_update && !rtMig);
    const driverWarning = String(rtMig?.driver_warning || "").trim();
    const hasDriverWarning = Boolean(driverWarning);
    const canMigrateRuntime = Boolean(rtMig && !hasDriverWarning);

    setUpdateIndicator(Boolean(hasCodeUpdate || canMigrateRuntime), info);

    const installedShort = _getInstalledShortLabel(rtCompat, store?.bootstrap);
    const runtimePillHtml = installedShort
      ? `<span class="pill runtime-env-pill" title="当前已安装运行库">${escapeHtml(installedShort)}</span>`
      : "";
    const rtSizeText = rtMig ? _getMigrationSizeText(info, rtMig, rtCompat) : "";

    const changed = Array.isArray(info.changed_files) ? info.changed_files : [];
    const removed = Array.isArray(info.removed_files) ? info.removed_files : [];
    const changelog = Array.isArray(info.changelog) ? info.changelog : [];

    // Case 1: Completely up to date (no code update & no runtime migration)
    if (!hasCodeUpdate && !rtMig) {
      const titleText = repairUnverified
        ? "未执行文件完整性校验（远端清单版本低于当前本地版本）"
        : isRepairMode
        ? "程序文件完整无损（所有受管文件校验通过）"
        : "当前已是最新版本";
      const statusBadge = repairUnverified ? "未校验" : isRepairMode ? "校验通过" : "最新";
      const statusBadgeClass = repairUnverified ? "pill-amber" : "pill-success";
      handle.body.innerHTML = `
        <div class="updater-uptodate-card">
          <div class="updater-uptodate-main">
            <div class="updater-uptodate-title">${escapeHtml(titleText)}</div>
            <div class="updater-sub-meta">
              <span class="mono muted">v${escapeHtml(info.current_version)} (Build ${escapeHtml(info.current_build)})</span>
              ${runtimePillHtml}
            </div>
          </div>
          <span class="pill ${statusBadgeClass}">${escapeHtml(statusBadge)}</span>
        </div>
      `;
      setSimpleFooter(createRecheckButtons());
      return;
    }

    // Case 2: Code is up to date, runtime migration detected but blocked by driver warning
    if (!hasCodeUpdate && rtMig && hasDriverWarning) {
      const titleText = repairUnverified
        ? "未执行文件完整性校验（远端清单版本低于当前本地版本）"
        : isRepairMode
        ? "程序文件完整无损（所有受管文件校验通过）"
        : "程序代码已是最新版本";
      const statusBadge = repairUnverified ? "未校验" : isRepairMode ? "校验通过" : "代码最新";
      const statusBadgeClass = repairUnverified ? "pill-amber" : "pill-success";
      handle.body.innerHTML = `
        <div class="updater-uptodate-card">
          <div class="updater-uptodate-main">
            <div class="updater-uptodate-title">${escapeHtml(titleText)}</div>
            <div class="updater-sub-meta">
              <span class="mono muted">v${escapeHtml(info.current_version)} (Build ${escapeHtml(info.current_build)})</span>
              ${runtimePillHtml}
            </div>
          </div>
          <span class="pill ${statusBadgeClass}">${escapeHtml(statusBadge)}</span>
        </div>
        ${_renderRuntimeMigrationCardHtml({
          rtMig,
          compat: rtCompat,
          sizeText: rtSizeText,
          hasCodeUpdate: false,
          escapeHtml,
        })}
      `;
      setSimpleFooter(createRecheckButtons());
      return;
    }

    // Case 3: Runtime-only upgrade (code is latest, runtime migration available without driver warning)
    const isRuntimeOnly = !hasCodeUpdate && canMigrateRuntime;

    if (isRuntimeOnly) {
      const runtimeOnlyTitle = repairUnverified
        ? "未执行文件完整性校验（远端清单版本低于当前本地版本），检测到可为当前显卡升级专用运行库"
        : isRepairMode
        ? "程序文件完整无损（所有受管文件校验通过），检测到可为当前显卡升级专用运行库"
        : "程序代码已是最新，检测到可为当前显卡升级专用运行库";
      handle.body.innerHTML = `
        <div class="updater-header-row">
          <div class="updater-header-main">
            <div class="updater-header-title">${escapeHtml(runtimeOnlyTitle)}</div>
            <div class="updater-sub-meta">
              <span class="mono muted">v${escapeHtml(info.current_version)} (Build ${escapeHtml(info.current_build)})</span>
              ${runtimePillHtml}
            </div>
          </div>
          <span class="pill pill-amber mono">预计下载 ${escapeHtml(rtSizeText)}</span>
        </div>

        ${_renderRuntimeMigrationCardHtml({
          rtMig,
          compat: rtCompat,
          sizeText: rtSizeText,
          hasCodeUpdate: false,
          escapeHtml,
        })}

        <div id="upd-prog-wrap" class="updater-progress-wrap is-hidden">
          <div style="display:flex;justify-content:space-between;font-size:12px;">
            <span id="upd-prog-msg">正在准备下载运行库…</span>
            <span class="mono" id="upd-prog-pct" style="color:var(--accent);">0%</span>
          </div>
          <div class="progress-track"><div class="progress-fill" id="upd-prog-fill"></div></div>
        </div>
      `;
    } else {
      // Case 4: Has code update or repair delta (optionally accompanied by runtime migration card)
      const codeSizeText = info.download_size || "0 B";
      const initialSizeBadge =
        rtMig && !hasDriverWarning
          ? `程序 ${codeSizeText} + 运行库 ${rtSizeText}`
          : `下载大小 ${codeSizeText}`;
      const headerTitle = isRepairMode
        ? info.is_newer_version
          ? `检测到缺失或损坏的程序文件，可一键修复（含新版本 v${info.remote_version}）`
          : "检测到缺失或损坏的程序文件，可一键修复"
        : `发现可用更新：v${info.remote_version}`;

      handle.body.innerHTML = `
        <div class="updater-header-row">
          <div class="updater-header-main">
            <div class="updater-header-title">${escapeHtml(headerTitle)}</div>
            <div class="updater-sub-meta">
              <span class="mono muted">
                当前 v${escapeHtml(info.current_version)} (${escapeHtml(info.current_build)}) / 最新 v${escapeHtml(info.remote_version)} (${escapeHtml(info.remote_build)})
                ${info.published_at ? ` · ${escapeHtml(info.published_at)}` : ""}
              </span>
              ${runtimePillHtml}
            </div>
          </div>
          <span class="pill pill-amber mono" id="upd-size-pill">${escapeHtml(initialSizeBadge)}</span>
        </div>

        ${
          rtMig
            ? _renderRuntimeMigrationCardHtml({
                rtMig,
                compat: rtCompat,
                sizeText: rtSizeText,
                hasCodeUpdate: true,
                escapeHtml,
              })
            : ""
        }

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

        <div id="upd-prog-wrap" class="updater-progress-wrap is-hidden">
          <div style="display:flex;justify-content:space-between;font-size:12px;">
            <span id="upd-prog-msg">正在准备下载…</span>
            <span class="mono" id="upd-prog-pct" style="color:var(--accent);">0%</span>
          </div>
          <div class="progress-track"><div class="progress-fill" id="upd-prog-fill"></div></div>
        </div>
      `;

      const rtChk = handle.body.querySelector("#upd-apply-runtime-chk");
      const sizePill = handle.body.querySelector("#upd-size-pill");
      if (rtChk && sizePill && rtMig) {
        rtChk.addEventListener("change", () => {
          sizePill.textContent = rtChk.checked
            ? `程序 ${codeSizeText} + 运行库 ${rtSizeText}`
            : `下载大小 ${codeSizeText}`;
        });
      }
    }

    // Rebuild modal footer with Apply buttons
    if (handle.footer) {
      handle.footer.innerHTML = "";
      const closeBtn = document.createElement("button");
      closeBtn.type = "button";
      closeBtn.className = "btn btn-ghost";
      closeBtn.textContent = "稍后再说";
      closeBtn.addEventListener("click", handle.close);

      let repairBtn = null;
      if (isRuntimeOnly) {
        repairBtn = document.createElement("button");
        repairBtn.type = "button";
        repairBtn.id = "upd-repair-btn";
        repairBtn.className = "btn";
        repairBtn.textContent = "校验并修复程序文件";
        repairBtn.addEventListener("click", () => {
          if (applying) return;
          return runCheck({ repair: true });
        });
      }

      const applyNoRestart = document.createElement("button");
      applyNoRestart.type = "button";
      applyNoRestart.className = "btn";
      applyNoRestart.textContent = isRuntimeOnly
        ? "仅升级运行库"
        : isRepairMode && !info.is_newer_version
        ? "仅下载并修复"
        : "仅下载并应用";

      const applyRestart = document.createElement("button");
      applyRestart.type = "button";
      applyRestart.className = "btn btn-primary";
      applyRestart.textContent = isRuntimeOnly
        ? "升级运行库并重启"
        : isRepairMode && !info.is_newer_version
        ? "一键修复并重启"
        : "下载更新并重启";

      const triggerApply = async (relaunch) => {
        if (applying) return;
        const rtChk = handle.body.querySelector("#upd-apply-runtime-chk");
        const applyRuntimeMigration = isRuntimeOnly
          ? true
          : Boolean(rtChk && rtChk.checked && !rtChk.disabled);

        applying = true;
        handle.setLocked(
          true,
          isRuntimeOnly ? "运行库升级正在进行中，请等待完成" : "软件更新正在下载应用中，请等待完成"
        );
        applyRestart.disabled = true;
        applyNoRestart.disabled = true;
        closeBtn.disabled = true;
        if (repairBtn) repairBtn.disabled = true;
        if (rtChk) rtChk.disabled = true;

        const wrap = handle.body.querySelector("#upd-prog-wrap");
        const msgEl = handle.body.querySelector("#upd-prog-msg");
        const pctEl = handle.body.querySelector("#upd-prog-pct");
        const fillEl = handle.body.querySelector("#upd-prog-fill");
        wrap?.classList.remove("is-hidden", "is-error", "is-complete");
        if (msgEl) msgEl.textContent = isRuntimeOnly ? "正在准备升级运行库…" : "正在准备下载…";
        if (pctEl) pctEl.textContent = "0%";
        if (fillEl) fillEl.style.width = "0%";

        const restoreOnError = () => {
          applying = false;
          handle.setLocked(false);
          applyRestart.disabled = false;
          applyNoRestart.disabled = false;
          closeBtn.disabled = false;
          if (repairBtn) repairBtn.disabled = false;
          if (rtChk && !hasDriverWarning) rtChk.disabled = false;
        };

        if (relaunch) {
          if (msgEl) msgEl.textContent = "正在保存当前审听编辑…";
          const actionLabel = isRuntimeOnly ? "升级运行库并重启" : "更新并重启";
          const flushed = await _flushReviewBeforeRelaunch(ctx, actionLabel);
          if (closed) return;
          if (!flushed) {
            restoreOnError();
            wrap?.classList.add("is-error");
            if (msgEl) msgEl.textContent = `审听台存在未保存的编辑或保存失败，已中止${actionLabel}`;
            return;
          }
        }

        const handleUpdateProgress = (ev, { skipRefresh = false } = {}) => {
          _syncBootstrapTaskSnapshot(store, "update_progress", ev);
          if (closed || !applying) return;
          const pct = Math.max(0, Math.min(100, Math.round((Number(ev.progress) || 0) * 100)));
          if (msgEl && ev.message) msgEl.textContent = ev.message;
          if (pctEl) pctEl.textContent = `${pct}%`;
          if (fillEl) fillEl.style.width = `${pct}%`;

          if (ev.status === "complete") {
            applying = false;
            handle.setLocked(false);
            cleanupSub();
            wrap?.classList.add("is-complete");
            if (pctEl) pctEl.textContent = "100%";
            if (fillEl) fillEl.style.width = "100%";
            closeBtn.disabled = false;
            closeBtn.textContent = "完成";
            setUpdateIndicator(Boolean(canMigrateRuntime && !applyRuntimeMigration));
            if (relaunch) {
              if (msgEl) {
                msgEl.textContent = isRuntimeOnly
                  ? "运行库升级已应用，程序正在重启…"
                  : applyRuntimeMigration
                  ? "程序与运行库更新已应用，程序正在重启…"
                  : "更新已应用，程序正在重启…";
              }
              toast.success(
                isRuntimeOnly
                  ? "运行库升级已完成，正在重新启动 Voice Extractor Studio"
                  : "更新已完成，正在重新启动 Voice Extractor Studio",
                6000
              );
            } else {
              if (msgEl) {
                msgEl.textContent = isRuntimeOnly
                  ? "运行库升级已成功写入，下次重启软件即可生效。"
                  : applyRuntimeMigration
                  ? "程序与运行库更新已写入，下次重启软件即可生效。"
                  : "更新已成功写入，下次重启软件即可生效。";
              }
              toast.success(
                isRuntimeOnly
                  ? "运行库升级已应用，请重启应用以启用新运行库"
                  : "更新已应用，请重启应用以加载最新版本",
                6000
              );
              if (!skipRefresh) refreshBootstrap?.().catch(() => {});
            }
          } else if (ev.status === "error") {
            cleanupSub();
            restoreOnError();
            wrap?.classList.add("is-error");
            const errMsg = ev.error || ev.message || "未知错误";
            if (msgEl) msgEl.textContent = `更新失败：${errMsg}`;
            toast.error(`更新失败：${errMsg}`, 7000);
          }
        };

        cleanupSub();
        unsub = bus.on("update_progress", (ev) => {
          reconciler?.noteLiveProgress();
          handleUpdateProgress(ev);
        });
        reconciler = createTaskReconciler({
          bus,
          refreshBootstrap,
          getProbeSeq: getBootstrapProbeSeq,
          isActive: () => !closed && applying,
          onData: (data) => {
            const task = data?.tasks?.update_progress;
            if (!task || task.status === "idle") {
              cleanupSub();
              const versionChanged = Boolean(
                (data?.version && info?.current_version && data.version !== info.current_version) ||
                  (data?.build && info?.current_build && String(data.build) !== String(info.current_build))
              );
              if (versionChanged) {
                applying = false;
                handle.setLocked(false);
                wrap?.classList.add("is-complete");
                if (pctEl) pctEl.textContent = "100%";
                if (fillEl) fillEl.style.width = "100%";
                closeBtn.disabled = false;
                closeBtn.textContent = "完成";
                setUpdateIndicator(false);
                if (msgEl) msgEl.textContent = `连接已恢复，已切换至新版本 v${data.version}`;
                toast.success(`连接已恢复，更新已生效（v${data.version}）`, 5200);
              } else {
                restoreOnError();
                if (msgEl) msgEl.textContent = "连接已恢复，服务端更新任务已结束，当前状态已同步。";
                toast.info("连接已恢复，更新任务已结束并已解除锁定", 5000);
              }
              return;
            }
            handleUpdateProgress(task, { skipRefresh: true });
          },
          onExhausted: () => {
            cleanupSub();
            restoreOnError();
            wrap?.classList.add("is-error");
            if (msgEl) msgEl.textContent = "连接已恢复，但状态同步多次失败，已解除锁定，请重新检查更新。";
            toast.warn("连接恢复后无法获取更新状态，已解除锁定，请重新检查更新", 6000);
          },
        });

        try {
          await api.post("/api/updates/apply", {
            relaunch,
            apply_runtime_migration: applyRuntimeMigration,
            allow_repair: isRepairMode,
          });
          if (closed || !applying) return;
          reconciler?.markStarted();
        } catch (err) {
          if (closed) return;
          cleanupSub();
          restoreOnError();
          wrap?.classList.add("is-error");
          if (msgEl) msgEl.textContent = `启动更新失败：${err.message}`;
          toast.error(`启动更新失败：${err.message}`);
        }
      };

      applyNoRestart.addEventListener("click", () => triggerApply(false));
      applyRestart.addEventListener("click", () => triggerApply(true));

      if (repairBtn) {
        handle.footer.append(closeBtn, repairBtn, applyNoRestart, applyRestart);
      } else {
        handle.footer.append(closeBtn, applyNoRestart, applyRestart);
      }
    }
  };

  await runCheck();
}
