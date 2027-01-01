/**
 * Voice Extractor Studio — Core Application Runtime
 * Auth token handling, JSON API client, SSE EventBus, Heartbeat, Theme, Modals, Toasts & Router
 */

import { initExtractView } from "./extract.js";
import { initReviewView } from "./review.js";
import { initSettingsView, renderSetupGate, openUpdaterModal, createTaskReconciler } from "./settings.js";

// ============================================================================
// Auth Token Capture & URL Sanitization
// ============================================================================

const _initialParams = new URLSearchParams(window.location.search);
let _authToken = _initialParams.get("token") || "";

if (_authToken) {
  try {
    _initialParams.delete("token");
    const cleanSearch = _initialParams.toString();
    const cleanUrl = window.location.pathname + (cleanSearch ? `?${cleanSearch}` : "") + window.location.hash;
    window.history.replaceState(null, "", cleanUrl);
  } catch {
    // Ignore history API restrictions
  }
}

export function getAuthToken() {
  return _authToken;
}

export function mediaUrl(filePath) {
  const params = new URLSearchParams({ path: String(filePath || "") });
  return `/api/media?${params.toString()}`;
}

export function mediaSliceUrl(filePath, start, end) {
  const params = new URLSearchParams({
    path: String(filePath || ""),
    start: Number(start || 0).toFixed(4),
    end: Number(end || 0).toFixed(4),
  });
  return `/api/media-slice?${params.toString()}`;
}

export function videoSliceUrl(filePath, start, end) {
  const params = new URLSearchParams({
    path: String(filePath || ""),
    start: Number(start || 0).toFixed(4),
    end: Number(end || 0).toFixed(4),
  });
  return `/api/video-slice?${params.toString()}`;
}

export function waveformUrl(filePath, bins = 520, start = null, end = null) {
  const params = new URLSearchParams({ path: String(filePath || ""), bins: String(bins) });
  if (start !== null && start !== undefined && Number.isFinite(Number(start))) {
    params.set("start", Number(start).toFixed(4));
  }
  if (end !== null && end !== undefined && Number.isFinite(Number(end))) {
    params.set("end", Number(end).toFixed(4));
  }
  return `/api/waveform?${params.toString()}`;
}

export function backgroundUrl(version = 0) {
  const params = new URLSearchParams({ v: String(version ?? 0) });
  return `/api/background?${params.toString()}`;
}

const _PREFETCH_CACHE_MAX_ENTRIES = 6;
const _PREFETCH_CACHE_MAX_BYTES = 24 * 1024 * 1024;
const _PREFETCH_CACHE_MAX_ITEM_BYTES = 12 * 1024 * 1024;

const _prefetchedMediaCache = new Map();
let _prefetchedMediaBytes = 0;
let _prefetchCacheEpoch = 0;
const _pinnedMediaObjectUrls = new Map();
const _deferredRevokeObjectUrls = new Set();

function _safeRevokeObjectUrl(objectUrl) {
  if (!objectUrl || typeof URL === "undefined" || typeof URL.revokeObjectURL !== "function") return;
  try {
    URL.revokeObjectURL(objectUrl);
  } catch {
    // Ignore revoke failures in restricted environments
  }
}

function _releaseOrDeferObjectUrl(objectUrl) {
  if (!objectUrl) return;
  if ((_pinnedMediaObjectUrls.get(objectUrl) || 0) > 0) {
    _deferredRevokeObjectUrls.add(objectUrl);
    return;
  }
  _deferredRevokeObjectUrls.delete(objectUrl);
  _safeRevokeObjectUrl(objectUrl);
}

function _evictPrefetchedMediaEntry(url) {
  const entry = _prefetchedMediaCache.get(url);
  if (!entry) return;
  _prefetchedMediaCache.delete(url);
  _prefetchedMediaBytes = Math.max(0, _prefetchedMediaBytes - (entry.bytes || 0));
  _releaseOrDeferObjectUrl(entry.objectUrl);
}

export function retainPrefetchedMediaUrl(objectUrl) {
  if (!objectUrl) return;
  _pinnedMediaObjectUrls.set(objectUrl, (_pinnedMediaObjectUrls.get(objectUrl) || 0) + 1);
}

export function releasePrefetchedMediaUrl(objectUrl) {
  if (!objectUrl) return;
  const count = _pinnedMediaObjectUrls.get(objectUrl) || 0;
  if (count <= 1) {
    _pinnedMediaObjectUrls.delete(objectUrl);
    if (_deferredRevokeObjectUrls.has(objectUrl)) {
      _deferredRevokeObjectUrls.delete(objectUrl);
      _safeRevokeObjectUrl(objectUrl);
    }
    return;
  }
  _pinnedMediaObjectUrls.set(objectUrl, count - 1);
}

export function resolvePrefetchedMediaUrl(url) {
  if (!url) return url;
  const entry = _prefetchedMediaCache.get(url);
  if (!entry) return url;
  _prefetchedMediaCache.delete(url);
  _prefetchedMediaCache.set(url, entry);
  return entry.objectUrl;
}

export function clearPrefetchedMediaCache() {
  _prefetchCacheEpoch += 1;
  for (const entry of _prefetchedMediaCache.values()) {
    _releaseOrDeferObjectUrl(entry.objectUrl);
  }
  _prefetchedMediaCache.clear();
  _prefetchedMediaBytes = 0;
}

export async function prefetchMedia(url, { signal } = {}) {
  if (!url || signal?.aborted) return false;
  const existing = _prefetchedMediaCache.get(url);
  if (existing) {
    _prefetchedMediaCache.delete(url);
    _prefetchedMediaCache.set(url, existing);
    return true;
  }
  if (typeof URL === "undefined" || typeof URL.createObjectURL !== "function") {
    return false;
  }
  const epoch = _prefetchCacheEpoch;
  try {
    const res = await fetch(url, {
      method: "GET",
      credentials: "same-origin",
      priority: "low",
      signal,
    });
    if (!res || !res.ok || signal?.aborted || epoch !== _prefetchCacheEpoch) {
      res?.body?.cancel?.()?.catch?.(() => {});
      return false;
    }
    const rawLen = typeof res.headers?.get === "function" ? res.headers.get("content-length") : null;
    const declaredBytes = rawLen !== null && rawLen !== "" ? Number(rawLen) : NaN;
    if (Number.isFinite(declaredBytes) && declaredBytes > _PREFETCH_CACHE_MAX_ITEM_BYTES) {
      res.body?.cancel?.()?.catch?.(() => {});
      return false;
    }
    let blob = null;
    if (typeof res.blob === "function") {
      blob = await res.blob();
    } else if (typeof res.arrayBuffer === "function") {
      const buf = await res.arrayBuffer();
      const mime = typeof res.headers?.get === "function" ? res.headers.get("content-type") || "" : "";
      if (typeof Blob !== "undefined") {
        blob = new Blob([buf], mime ? { type: mime } : undefined);
      }
    }
    if (!blob || signal?.aborted || epoch !== _prefetchCacheEpoch) return false;
    const bytes = Number(blob.size || 0);
    if (!Number.isFinite(bytes) || bytes <= 0 || bytes > _PREFETCH_CACHE_MAX_ITEM_BYTES) {
      return false;
    }
    const objectUrl = URL.createObjectURL(blob);
    if (signal?.aborted || epoch !== _prefetchCacheEpoch) {
      _safeRevokeObjectUrl(objectUrl);
      return false;
    }
    if (_prefetchedMediaCache.has(url)) {
      _evictPrefetchedMediaEntry(url);
    }
    _prefetchedMediaCache.set(url, { blob, objectUrl, bytes });
    _prefetchedMediaBytes += bytes;
    while (
      _prefetchedMediaCache.size > _PREFETCH_CACHE_MAX_ENTRIES ||
      _prefetchedMediaBytes > _PREFETCH_CACHE_MAX_BYTES
    ) {
      const oldestKey = _prefetchedMediaCache.keys().next().value;
      if (oldestKey === undefined) break;
      _evictPrefetchedMediaEntry(oldestKey);
    }
    return true;
  } catch {
    return false;
  }
}

// ============================================================================
// Pure Formatting & DOM Helpers
// ============================================================================

const _HTML_ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };

export function escapeHtml(str) {
  return String(str ?? "").replace(/[&<>"']/g, (ch) => _HTML_ESC[ch]);
}

export function basename(pathStr) {
  const s = String(pathStr || "").replace(/\\/g, "/");
  const idx = s.lastIndexOf("/");
  return idx >= 0 ? s.slice(idx + 1) : s;
}

export function dirname(pathStr) {
  const raw = String(pathStr || "");
  const norm = raw.replace(/\\/g, "/");
  const idx = norm.lastIndexOf("/");
  if (idx <= 0) return raw;
  return raw.slice(0, idx);
}

export function formatDuration(seconds) {
  const val = Number(seconds);
  if (!Number.isFinite(val) || val < 0) return "0.00s";
  if (val < 60) return `${val.toFixed(2)}s`;
  const mins = Math.floor(val / 60);
  const secs = Math.floor(val % 60);
  return `${mins}:${String(secs).padStart(2, "0")}`;
}

export function formatClock(seconds) {
  const val = Math.max(0, Math.floor(Number(seconds) || 0));
  const h = Math.floor(val / 3600);
  const m = Math.floor((val % 3600) / 60);
  const s = val % 60;
  if (h > 0) {
    return `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

export function parsePastedPaths(rawText) {
  return String(rawText || "")
    .split(/\r?\n/)
    .map((line) => line.trim().replace(/^["']+|["']+$/g, "").trim())
    .filter(Boolean);
}

// ============================================================================
// Authenticated JSON API Client
// ============================================================================

async function _request(method, path, body) {
  const headers = {};
  if (_authToken) headers["X-VE-Token"] = _authToken;
  const init = {
    method,
    headers,
    credentials: "same-origin",
    cache: "no-store",
  };
  if (method === "POST") {
    headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body && typeof body === "object" && !Array.isArray(body) ? body : {});
  }
  const res = await fetch(path, init);
  let payload = null;
  try {
    payload = await res.json();
  } catch {
    payload = null;
  }
  if (!res.ok || !payload || payload.ok === false) {
    const msg = (payload && payload.error) || `请求失败 (${res.status})`;
    const err = new Error(msg);
    err.status = res.status;
    if (payload && typeof payload === "object") {
      const code =
        typeof payload.code === "string" && payload.code
          ? payload.code
          : payload.data && typeof payload.data === "object" && typeof payload.data.code === "string" && payload.data.code
          ? payload.data.code
          : "";
      if (code) err.code = code;
      if (payload.data !== undefined) err.data = payload.data;
      err.payload = payload;
    }
    throw err;
  }
  return payload.data;
}

export const api = {
  get: (path) => _request("GET", path),
  post: (path, body = {}) => _request("POST", path, body),
};

// ============================================================================
// Toast Notifications
// ============================================================================

const _toastRoot = document.getElementById("toast-root");

function _showToast(type, message, duration = 3400) {
  if (!_toastRoot) return;
  const el = document.createElement("div");
  el.className = `toast toast-${type}`;
  el.textContent = String(message || "");
  el.title = "点击关闭";
  let timer = null;
  const dismiss = () => {
    if (timer) clearTimeout(timer);
    el.remove();
  };
  el.addEventListener("click", dismiss);
  _toastRoot.appendChild(el);
  if (duration > 0) {
    timer = setTimeout(dismiss, duration);
  }
}

export const toast = {
  info: (msg, ms = 3000) => _showToast("info", msg, ms),
  success: (msg, ms = 3200) => _showToast("success", msg, ms),
  warn: (msg, ms = 4200) => _showToast("warn", msg, ms),
  error: (msg, ms = 5200) => _showToast("error", msg, ms),
};

// ============================================================================
// Accessible Modal Portal
// ============================================================================

const _modalRoot = document.getElementById("modal-root");
let _activeModal = null;

function _resolveModalLockReason(entry) {
  if (!entry) return "";
  const defaultMsg = entry.lockMessage || "当前操作正在进行中，请等待完成后再关闭";
  if (typeof entry.busyGuard === "function") {
    try {
      const res = entry.busyGuard();
      if (typeof res === "string" && res.trim()) return res.trim();
      if (res) return defaultMsg;
    } catch {
      // ignore guard error
    }
  } else if (typeof entry.busyGuard === "string" && entry.busyGuard.trim()) {
    return entry.busyGuard.trim();
  } else if (entry.busyGuard === true) {
    return defaultMsg;
  }

  if (typeof entry.locked === "function") {
    try {
      const res = entry.locked();
      if (typeof res === "string" && res.trim()) return res.trim();
      if (res) return defaultMsg;
    } catch {
      // ignore lock error
    }
  } else if (typeof entry.locked === "string" && entry.locked.trim()) {
    return entry.locked.trim();
  } else if (entry.locked === true) {
    return defaultMsg;
  }
  return "";
}

function _closeModal(reason = "programmatic", opts = {}) {
  if (!_activeModal) return false;
  const force = opts === true || Boolean(opts && typeof opts === "object" && opts.force === true);
  const current = _activeModal;
  if (!force) {
    const lockReason = _resolveModalLockReason(current);
    if (lockReason) {
      toast.warn(lockReason, 3200);
      return false;
    }
  }
  _activeModal = null;
  if (_modalRoot) {
    _modalRoot.innerHTML = "";
    _modalRoot.classList.add("is-hidden");
    _modalRoot.setAttribute("aria-hidden", "true");
  }
  if (typeof current.onClose === "function") {
    try {
      current.onClose({ reason });
    } catch {
      // ignore cleanup error
    }
  }
  return true;
}

export const modal = {
  isOpen: () => Boolean(_activeModal),
  isLocked: () => Boolean(_resolveModalLockReason(_activeModal)),
  close: (opts = {}) => _closeModal("programmatic", opts),
  open({
    title = "",
    bodyHtml = "",
    bodyNode = null,
    footerButtons = [],
    size = "md",
    closeOnBackdrop = true,
    locked = false,
    busyGuard = false,
    lockMessage = "",
    force = false,
    onMount = null,
    onClose = null,
  } = {}) {
    if (_activeModal) {
      if (!force) {
        const lockReason = _resolveModalLockReason(_activeModal);
        if (lockReason) {
          toast.warn(lockReason, 3500);
          return null;
        }
      }
      _closeModal("replaced", { force: true });
    }
    if (!_modalRoot) return null;

    const dialog = document.createElement("div");
    dialog.className = `modal-dialog ${size === "lg" ? "modal-lg" : ""}`;
    dialog.setAttribute("role", "dialog");
    dialog.setAttribute("aria-modal", "true");

    const header = document.createElement("div");
    header.className = "modal-header";
    header.innerHTML = `<h2 class="modal-title">${escapeHtml(title)}</h2><button class="modal-close" type="button" aria-label="关闭">×</button>`;
    const closeBtn = header.querySelector(".modal-close");

    const body = document.createElement("div");
    body.className = "modal-body";
    if (bodyNode && typeof Node !== "undefined" && bodyNode instanceof Node) {
      body.appendChild(bodyNode);
    } else {
      body.innerHTML = bodyHtml;
    }

    dialog.appendChild(header);
    dialog.appendChild(body);

    const entry = {
      dialog,
      body,
      footer: null,
      onClose,
      locked,
      busyGuard,
      lockMessage: String(lockMessage || "").trim(),
    };

    const syncLockUI = () => {
      const reason = _resolveModalLockReason(entry);
      const isLocked = Boolean(reason);
      if (closeBtn) {
        closeBtn.disabled = isLocked;
        closeBtn.setAttribute("aria-disabled", isLocked ? "true" : "false");
        closeBtn.title = isLocked ? reason : "关闭";
      }
      dialog.classList.toggle("is-locked", isLocked);
    };

    const closeSelf = (opts = {}) => {
      if (_activeModal !== entry) return false;
      return _closeModal("programmatic", opts);
    };

    const setLocked = (nextLocked, nextMessage = "") => {
      entry.locked = nextLocked;
      if (nextMessage) {
        entry.lockMessage = String(nextMessage).trim();
      } else if (!nextLocked) {
        entry.lockMessage = "";
      }
      syncLockUI();
    };

    closeBtn.addEventListener("click", () => {
      if (_activeModal === entry) _closeModal("close-btn");
    });

    let footer = null;
    if (footerButtons.length > 0) {
      footer = document.createElement("div");
      footer.className = "modal-footer";
      for (const spec of footerButtons) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `btn ${spec.className || ""}`.trim();
        btn.textContent = spec.label || "确定";
        if (spec.id) btn.id = spec.id;
        if (spec.disabled) btn.disabled = true;
        btn.addEventListener("click", () => {
          if (typeof spec.onClick === "function") {
            spec.onClick({ dialog, body, footer, close: closeSelf, setLocked, button: btn });
          } else {
            if (_activeModal === entry) _closeModal("close-btn");
          }
        });
        footer.appendChild(btn);
      }
      dialog.appendChild(footer);
    }
    entry.footer = footer;

    _modalRoot.innerHTML = "";
    _modalRoot.appendChild(dialog);
    _modalRoot.classList.remove("is-hidden");
    _modalRoot.setAttribute("aria-hidden", "false");

    const backdropHandler = (ev) => {
      if (closeOnBackdrop && ev.target === _modalRoot && _activeModal === entry) {
        _closeModal("backdrop");
      }
    };
    _modalRoot.onclick = backdropHandler;

    _activeModal = entry;
    syncLockUI();

    const handle = {
      dialog,
      body,
      footer,
      close: closeSelf,
      setLocked,
      isLocked: () => Boolean(_resolveModalLockReason(entry)),
    };
    if (typeof onMount === "function") {
      onMount(handle);
    }
    return handle;
  },

  confirm({ title = "确认操作", message = "", confirmText = "继续", cancelText = "取消", danger = false } = {}) {
    return new Promise((resolve) => {
      let settled = false;
      const finish = (val) => {
        if (settled) return;
        settled = true;
        _closeModal("programmatic", { force: true });
        resolve(val);
      };
      const handle = modal.open({
        title,
        bodyHtml: `<p style="margin:0;color:var(--text-secondary);white-space:pre-line;">${escapeHtml(message)}</p>`,
        footerButtons: [
          { label: cancelText, className: "btn-ghost", onClick: () => finish(false) },
          { label: confirmText, className: danger ? "btn-danger" : "btn-primary", onClick: () => finish(true) },
        ],
        onClose: () => {
          if (!settled) {
            settled = true;
            resolve(false);
          }
        },
      });
      if (!handle && !settled) {
        settled = true;
        resolve(false);
      }
    });
  },

  prompt({
    title = "输入内容",
    label = "",
    hint = "",
    placeholder = "",
    value = "",
    multiline = false,
    confirmText = "确定",
    cancelText = "取消",
  } = {}) {
    return new Promise((resolve) => {
      let settled = false;
      let fieldEl = null;
      const finish = (val) => {
        if (settled) return;
        settled = true;
        _closeModal("programmatic", { force: true });
        resolve(val);
      };
      const handle = modal.open({
        title,
        bodyHtml: `
          ${label ? `<label style="font-size:12.5px;color:var(--text-primary);font-weight:550;">${escapeHtml(label)}</label>` : ""}
          ${hint ? `<div style="font-size:11.5px;color:var(--text-muted);">${escapeHtml(hint)}</div>` : ""}
          ${
            multiline
              ? `<textarea class="textarea mono" id="modal-prompt-input" rows="5" placeholder="${escapeHtml(placeholder)}">${escapeHtml(value)}</textarea>`
              : `<input class="input" id="modal-prompt-input" type="text" placeholder="${escapeHtml(placeholder)}" value="${escapeHtml(value)}" />`
          }
        `,
        footerButtons: [
          { label: cancelText, className: "btn-ghost", onClick: () => finish(null) },
          { label: confirmText, className: "btn-primary", onClick: () => finish(fieldEl ? fieldEl.value : "") },
        ],
        onMount: ({ body }) => {
          fieldEl = body.querySelector("#modal-prompt-input");
          if (fieldEl) {
            fieldEl.focus();
            if (!multiline) {
              fieldEl.select();
              fieldEl.addEventListener("keydown", (ev) => {
                if (ev.key === "Enter") {
                  ev.preventDefault();
                  finish(fieldEl.value);
                }
              });
            }
          }
        },
        onClose: () => {
          if (!settled) {
            settled = true;
            resolve(null);
          }
        },
      });
      if (!handle && !settled) {
        settled = true;
        resolve(null);
      }
    });
  },
};

function _isEditableTarget(target) {
  const node = target instanceof Element ? target : target?.parentElement;
  if (!node) return false;
  const el = node.closest("input, textarea, [contenteditable]");
  if (!el) return false;
  if (el.tagName === "INPUT") {
    const type = (el.getAttribute("type") || "text").toLowerCase();
    return !["checkbox", "radio", "range", "button", "submit", "reset", "color", "file"].includes(type);
  }
  if (el.hasAttribute("contenteditable")) {
    return (el.getAttribute("contenteditable") || "").toLowerCase() !== "false";
  }
  return true;
}

// Native desktop feel: suppress browser context menu outside editable text fields
window.addEventListener("contextmenu", (ev) => {
  if (!_isEditableTarget(ev.target)) {
    ev.preventDefault();
  }
});

window.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape" && _activeModal) {
    ev.preventDefault();
    _closeModal("escape");
    return;
  }

  const key = (ev.key || "").toLowerCase();
  const mod = ev.ctrlKey || ev.metaKey;

  // Suppress accidental browser reload / print / save-page shortcuts
  if (ev.key === "F5") {
    ev.preventDefault();
    return;
  }
  if (mod && !ev.altKey && (key === "r" || key === "p")) {
    ev.preventDefault();
    return;
  }
  if (mod && !ev.altKey && key === "s") {
    ev.preventDefault();
    if (!ev.shiftKey && !ev.repeat && store.activeView === "review" && !modal.isOpen()) {
      store.controllers.review?.saveReview?.();
    }
    return;
  }
});

// ============================================================================
// SSE EventBus with Exponential Backoff Reconnect
// ============================================================================

const SSE_EVENTS = [
  "heartbeat",
  "bootstrap_progress",
  "job_progress",
  "job_episode",
  "job_log",
  "job_complete",
  "job_error",
  "export_progress",
  "update_progress",
  "runtime_progress",
  "segment_stt",
  "llm_correction_progress",
];

class EventBus {
  constructor() {
    this._listeners = new Map();
    this._es = null;
    this._retryDelay = 1000;
    this._retryTimer = null;
    this._closing = false;
    this._hasConnectedOnce = false;
    this._hadConnectError = false;
  }

  on(eventName, fn) {
    if (!this._listeners.has(eventName)) this._listeners.set(eventName, new Set());
    this._listeners.get(eventName).add(fn);
    return () => this.off(eventName, fn);
  }

  off(eventName, fn) {
    const set = this._listeners.get(eventName);
    if (set) set.delete(fn);
  }

  emit(eventName, payload) {
    const set = this._listeners.get(eventName);
    if (!set) return;
    for (const fn of [...set]) {
      try {
        fn(payload);
      } catch (err) {
        console.error(`[EventBus:${eventName}]`, err);
      }
    }
  }

  connect() {
    if (this._closing) return;
    if (this._es) {
      try {
        this._es.close();
      } catch {
        // ignore
      }
      this._es = null;
    }
    const es = new EventSource("/api/events");
    this._es = es;

    es.onopen = () => {
      if (this._es !== es) return;
      const reconnect = this._hasConnectedOnce || this._hadConnectError;
      this._hasConnectedOnce = true;
      this._hadConnectError = false;
      this._retryDelay = 1000;
      _setConnectionStatus("online", "本地服务就绪");
      this.emit("sse:open", { reconnect });
    };

    for (const evt of SSE_EVENTS) {
      es.addEventListener(evt, (ev) => {
        if (this._es !== es) return;
        let data = {};
        try {
          data = JSON.parse(ev.data || "{}");
        } catch {
          data = { raw: ev.data };
        }
        if (evt === "heartbeat" && data && data.closing) {
          this._closing = true;
          _setConnectionStatus("offline", "服务关闭中");
          es.close();
        }
        this.emit(evt, data);
      });
    }

    es.onerror = () => {
      if (this._closing || this._es !== es) return;
      this._hadConnectError = true;
      _setConnectionStatus("offline", "重连中…");
      try {
        es.close();
      } catch {
        // ignore
      }
      this._es = null;
      if (this._retryTimer) clearTimeout(this._retryTimer);
      const delay = this._retryDelay;
      this._retryDelay = Math.min(10000, this._retryDelay * 2);
      this._retryTimer = setTimeout(() => this.connect(), delay);
    };
  }
}

export const bus = new EventBus();

function _setConnectionStatus(state, label) {
  const el = document.getElementById("conn-indicator");
  if (!el) return;
  el.classList.toggle("is-online", state === "online");
  el.classList.toggle("is-offline", state === "offline");
  const txt = el.querySelector(".conn-text");
  if (txt) txt.textContent = label;
}

// ============================================================================
// Shared Studio Store & Cross-View Orchestration
// ============================================================================

export const APPEARANCE_DEFAULTS = {
  accent_color: "#E5A54B",
  wave_color: "#8BA3C7",
  backdrop_color: "#111317",
  panel_color: "#181B21",
  text_color: "#EEF1F6",
  bg_opacity: 0.85,
  panel_opacity: 0.76,
  bg_blur: 2,
  bg_brightness: 0.78,
};

export const CONTRAST_TEXT_LIGHT = "#EEF1F6";
export const CONTRAST_TEXT_DARK = "#181A1F";

function _clamp(val, min, max) {
  return Math.max(min, Math.min(max, val));
}

function _normalizeHex(raw, fallback = "") {
  const s = String(raw || "").trim();
  if (/^#[0-9a-fA-F]{6}$/.test(s)) return s.toUpperCase();
  if (/^#[0-9a-fA-F]{3}$/.test(s)) {
    return `#${s[1]}${s[1]}${s[2]}${s[2]}${s[3]}${s[3]}`.toUpperCase();
  }
  return fallback;
}

function _hexToRgb(hex) {
  const norm = _normalizeHex(hex, "");
  if (!norm) return null;
  return [
    parseInt(norm.slice(1, 3), 16),
    parseInt(norm.slice(3, 5), 16),
    parseInt(norm.slice(5, 7), 16),
  ];
}

function _rgbToHex(r, g, b) {
  const toHex = (n) => _clamp(Math.round(n), 0, 255).toString(16).padStart(2, "0").toUpperCase();
  return `#${toHex(r)}${toHex(g)}${toHex(b)}`;
}

function _mixRgb(a, b, t) {
  const k = _clamp(t, 0, 1);
  return [
    Math.round(a[0] + (b[0] - a[0]) * k),
    Math.round(a[1] + (b[1] - a[1]) * k),
    Math.round(a[2] + (b[2] - a[2]) * k),
  ];
}

function _relativeLuminance(r, g, b) {
  const toLin = (c) => {
    const s = c / 255;
    return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  };
  return 0.2126 * toLin(r) + 0.7152 * toLin(g) + 0.0722 * toLin(b);
}

export function derivePanelHex(backdropHex) {
  const rgb = _hexToRgb(backdropHex) || [17, 19, 23];
  const lum = _relativeLuminance(rgb[0], rgb[1], rgb[2]);
  const derivedRgb = lum >= 0.42
    ? _mixRgb(rgb, [255, 255, 255], 0.7)
    : _mixRgb(rgb, [255, 255, 255], 0.06);
  return _rgbToHex(derivedRgb[0], derivedRgb[1], derivedRgb[2]);
}

export function contrastRatio(hexA, hexB) {
  const rgbA = _hexToRgb(hexA);
  const rgbB = _hexToRgb(hexB);
  if (!rgbA || !rgbB) return 21;
  const lumA = _relativeLuminance(rgbA[0], rgbA[1], rgbA[2]);
  const lumB = _relativeLuminance(rgbB[0], rgbB[1], rgbB[2]);
  const lighter = Math.max(lumA, lumB);
  const darker = Math.min(lumA, lumB);
  return (lighter + 0.05) / (darker + 0.05);
}

export function resolveAppearanceColors(settings = store.settings) {
  const s = settings && typeof settings === "object" ? settings : store.settings;
  const accentHex = _normalizeHex(s.accent_color, APPEARANCE_DEFAULTS.accent_color);
  const waveHex = _normalizeHex(s.wave_color, APPEARANCE_DEFAULTS.wave_color);
  const backdropHex = _normalizeHex(s.backdrop_color || s.surface_tint, APPEARANCE_DEFAULTS.backdrop_color);
  const backdropRgb = _hexToRgb(backdropHex) || [17, 19, 23];

  const rawPanelHex = _normalizeHex(s.panel_color, "");
  const panelHex = rawPanelHex || derivePanelHex(backdropHex);
  const panelRgb = _hexToRgb(panelHex) || [24, 27, 33];
  const panelLum = _relativeLuminance(panelRgb[0], panelRgb[1], panelRgb[2]);
  const isLight = panelLum >= 0.42;
  const theme = isLight ? "light" : "dark";

  const defaultTextHex = isLight ? CONTRAST_TEXT_DARK : CONTRAST_TEXT_LIGHT;
  const textHex = _normalizeHex(s.text_color, defaultTextHex);
  const textRgb = _hexToRgb(textHex) || (isLight ? [24, 26, 31] : [238, 241, 246]);

  return {
    accentHex,
    accentRgb: _hexToRgb(accentHex) || [229, 165, 75],
    waveHex,
    waveRgb: _hexToRgb(waveHex) || [139, 163, 199],
    backdropHex,
    backdropRgb,
    panelHex,
    panelRgb,
    panelLum,
    hasExplicitPanel: Boolean(rawPanelHex),
    textHex,
    textRgb,
    defaultTextHex,
    isLight,
    theme,
  };
}

let _bgImgWired = false;

function _ensureBgImgListeners(imgEl) {
  if (_bgImgWired || !imgEl) return;
  _bgImgWired = true;
  imgEl.addEventListener("load", () => {
    imgEl.classList.add("is-loaded");
  });
  imgEl.addEventListener("error", () => {
    imgEl.classList.remove("is-loaded");
  });
}

export const DEFAULT_SETTINGS = {
  theme: "dark",
  accent_preset: "",
  accent_color: APPEARANCE_DEFAULTS.accent_color,
  wave_color: APPEARANCE_DEFAULTS.wave_color,
  surface_tint: "",
  backdrop_color: APPEARANCE_DEFAULTS.backdrop_color,
  panel_color: "",
  text_color: "",
  bg_image: "",
  has_bg_image: false,
  bg_version: 0,
  bg_enabled: false,
  bg_opacity: APPEARANCE_DEFAULTS.bg_opacity,
  panel_opacity: APPEARANCE_DEFAULTS.panel_opacity,
  bg_blur: APPEARANCE_DEFAULTS.bg_blur,
  bg_brightness: APPEARANCE_DEFAULTS.bg_brightness,
  blind_mode: true,
  auto_next_on_rate: true,
  auto_jump_on_create: true,
  review_show_bottom_transcript: false,
  merge_audio_mode: "timeline",
  check_updates_on_startup: true,
  speaker_threshold: 0.68,
  silence_min_seconds: 0.2,
  silence_max_seconds: 0.85,
  use_diarization: true,
  use_target_extract: true,
  use_stt: true,
  stt_language: "auto",
  asr_engine: "whisper",
  asr_model: "whisper_turbo",
  asr_model_path: "",
  asr_api_base_url: "",
  asr_api_model: "",
  asr_api_key_set: false,
  asr_api_key_masked: "",
  vocal_separator_model: "uvr_hp2",
  vocal_separator_path: "",
  vocal_separator_config_path: "",
  vocal_separator_overlap: 2,
  use_llm_correction: false,
  llm_base_url: "",
  llm_model: "",
  llm_api_key_set: false,
  llm_api_key_masked: "",
  use_overlap_detector: true,
  use_singing_detector: true,
  export_all_sentences: false,
  export_video_clips: false,
  export_sample_rate: 16000,
  export_fade_ms: 30,
  export_pad_ms: 50,
  cleanup_work: false,
};

export const store = {
  bootstrap: null,
  settings: { ...DEFAULT_SETTINGS },
  activeView: "extract",
  updateInfo: null,
  viewsReady: false,
  controllers: {
    extract: null,
    review: null,
    settings: null,
  },
};

export function applyAppearance(settings = store.settings) {
  const s = settings && typeof settings === "object" ? settings : store.settings;
  const root = document.documentElement;
  const style = root.style;

  const palette = resolveAppearanceColors(s);
  const {
    accentHex,
    accentRgb,
    waveHex,
    waveRgb,
    backdropHex,
    backdropRgb,
    panelHex,
    panelRgb,
    textHex,
    textRgb,
    isLight,
    theme: resolvedTheme,
  } = palette;

  root.setAttribute("data-theme", resolvedTheme);

  const accentLum = _relativeLuminance(accentRgb[0], accentRgb[1], accentRgb[2]);
  const accentHoverRgb = isLight
    ? accentLum < 0.16
      ? _mixRgb(accentRgb, [255, 255, 255], 0.14)
      : _mixRgb(accentRgb, [0, 0, 0], 0.12)
    : _mixRgb(accentRgb, [255, 255, 255], 0.16);
  const accentHoverHex = _rgbToHex(accentHoverRgb[0], accentHoverRgb[1], accentHoverRgb[2]);
  const accentInk = accentLum > 0.36 ? "#14110B" : "#FFFFFF";
  const accentRgbStr = `${accentRgb[0]}, ${accentRgb[1]}, ${accentRgb[2]}`;
  const waveRgbStr = `${waveRgb[0]}, ${waveRgb[1]}, ${waveRgb[2]}`;
  const textRgbStr = `${textRgb[0]}, ${textRgb[1]}, ${textRgb[2]}`;

  // Dynamic text ladder tokens
  style.setProperty("--text-primary", textHex);
  style.setProperty("--text-secondary", `rgba(${textRgbStr}, ${isLight ? 0.72 : 0.74})`);
  style.setProperty("--text-muted", `rgba(${textRgbStr}, ${isLight ? 0.5 : 0.48})`);

  // Dynamic accent tokens
  style.setProperty("--accent", accentHex);
  style.setProperty("--accent-rgb", accentRgbStr);
  style.setProperty("--accent-hover", accentHoverHex);
  style.setProperty("--accent-soft", `rgba(${accentRgbStr}, ${isLight ? 0.13 : 0.14})`);
  style.setProperty("--accent-strong", `rgba(${accentRgbStr}, ${isLight ? 0.22 : 0.24})`);
  style.setProperty("--accent-ring", `rgba(${accentRgbStr}, 0.35)`);
  style.setProperty("--border-focus", `rgba(${accentRgbStr}, 0.65)`);
  style.setProperty("--accent-ink", accentInk);

  // Dynamic waveform tokens
  const waveDimRgba = `rgba(${waveRgbStr}, ${isLight ? 0.38 : 0.42})`;
  const origLabelRgb = isLight
    ? _mixRgb(waveRgb, [15, 23, 42], 0.44)
    : _mixRgb(waveRgb, [255, 255, 255], 0.36);
  style.setProperty("--wave-color", waveHex);
  style.setProperty("--wave-color-rgb", waveRgbStr);
  style.setProperty("--wave-color-dim", waveDimRgba);
  style.setProperty("--wave-bar-idle", waveHex);
  style.setProperty("--wave-bar-dim", waveDimRgba);
  style.setProperty("--wave-bar-played", accentHex);
  style.setProperty("--wave-orig-line", `rgba(${waveRgbStr}, ${isLight ? 0.62 : 0.68})`);
  style.setProperty("--wave-orig-label-text", _rgbToHex(origLabelRgb[0], origLabelRgb[1], origLabelRgb[2]));

  // Backdrop & panel derived surface RGB triples
  const elevRgb = isLight
    ? _mixRgb(panelRgb, [0, 0, 0], 0.04)
    : _mixRgb(panelRgb, [255, 255, 255], 0.09);
  const elevHoverRgb = isLight
    ? _mixRgb(panelRgb, [0, 0, 0], 0.08)
    : _mixRgb(panelRgb, [255, 255, 255], 0.14);
  const insetRgb = isLight
    ? _mixRgb(panelRgb, [0, 0, 0], 0.06)
    : _mixRgb(panelRgb, [0, 0, 0], 0.22);

  const canvasRgbStr = `${backdropRgb[0]}, ${backdropRgb[1]}, ${backdropRgb[2]}`;
  const panelRgbStr = `${panelRgb[0]}, ${panelRgb[1]}, ${panelRgb[2]}`;
  const elevRgbStr = `${elevRgb[0]}, ${elevRgb[1]}, ${elevRgb[2]}`;
  const elevHoverRgbStr = `${elevHoverRgb[0]}, ${elevHoverRgb[1]}, ${elevHoverRgb[2]}`;
  const insetRgbStr = `${insetRgb[0]}, ${insetRgb[1]}, ${insetRgb[2]}`;

  style.setProperty("--backdrop-color", backdropHex);
  style.setProperty("--panel-color", panelHex);
  style.setProperty("--bg-canvas-rgb", canvasRgbStr);
  style.setProperty("--bg-panel-rgb", panelRgbStr);
  style.setProperty("--bg-elevated-rgb", elevRgbStr);
  style.setProperty("--bg-elevated-hover-rgb", elevHoverRgbStr);
  style.setProperty("--bg-inset-rgb", insetRgbStr);

  // Custom background glassmorphism & filter parameters
  const bgOpacity = _clamp(Number(s.bg_opacity ?? APPEARANCE_DEFAULTS.bg_opacity), 0.05, 1.0);
  const panelOpacity = _clamp(Number(s.panel_opacity ?? APPEARANCE_DEFAULTS.panel_opacity), 0.45, 0.96);
  const bgBlur = _clamp(Number(s.bg_blur ?? APPEARANCE_DEFAULTS.bg_blur), 0, 24);
  const bgBrightness = _clamp(Number(s.bg_brightness ?? APPEARANCE_DEFAULTS.bg_brightness), 0.2, 1.0);

  const canvasOpacity = _clamp(panelOpacity - 0.3, 0.16, 0.76);
  const elevatedOpacity = Math.min(0.95, panelOpacity + 0.06);
  const elevatedHoverOpacity = Math.min(0.98, panelOpacity + 0.12);
  const insetOpacity = Math.min(0.92, panelOpacity + 0.1);
  const modalOpacity = Math.min(0.96, panelOpacity + 0.14);

  style.setProperty("--bg-opacity", bgOpacity.toFixed(3));
  style.setProperty("--panel-opacity", panelOpacity.toFixed(3));
  style.setProperty("--canvas-opacity", canvasOpacity.toFixed(3));
  style.setProperty("--elevated-opacity", elevatedOpacity.toFixed(3));
  style.setProperty("--elevated-hover-opacity", elevatedHoverOpacity.toFixed(3));
  style.setProperty("--inset-opacity", insetOpacity.toFixed(3));
  style.setProperty("--modal-opacity", modalOpacity.toFixed(3));
  style.setProperty("--bg-blur", `${bgBlur.toFixed(1)}px`);
  style.setProperty("--bg-brightness", bgBrightness.toFixed(3));

  const hasCustomBg = Boolean(s.bg_enabled && s.has_bg_image);
  root.classList.toggle("has-custom-bg", hasCustomBg);

  // Sync resolved surface tokens directly so solid & frosted modes both honor user-selected colors
  if (hasCustomBg) {
    style.setProperty("--bg-canvas", `rgba(${canvasRgbStr}, ${canvasOpacity.toFixed(3)})`);
    style.setProperty("--bg-panel", `rgba(${panelRgbStr}, ${panelOpacity.toFixed(3)})`);
    style.setProperty("--bg-elevated", `rgba(${elevRgbStr}, ${elevatedOpacity.toFixed(3)})`);
    style.setProperty("--bg-elevated-hover", `rgba(${elevHoverRgbStr}, ${elevatedHoverOpacity.toFixed(3)})`);
    style.setProperty("--bg-inset", `rgba(${insetRgbStr}, ${insetOpacity.toFixed(3)})`);
  } else {
    style.setProperty("--bg-canvas", `rgb(${canvasRgbStr})`);
    style.setProperty("--bg-panel", `rgb(${panelRgbStr})`);
    style.setProperty("--bg-elevated", `rgb(${elevRgbStr})`);
    style.setProperty("--bg-elevated-hover", `rgb(${elevHoverRgbStr})`);
    style.setProperty("--bg-inset", `rgb(${insetRgbStr})`);
  }

  const bgImg = document.getElementById("app-bg-img");
  if (bgImg) {
    _ensureBgImgListeners(bgImg);
    if (hasCustomBg) {
      const nextSrc = backgroundUrl(s.bg_version ?? 0);
      if (bgImg.dataset.bgSrc !== nextSrc) {
        bgImg.classList.remove("is-loaded");
        bgImg.dataset.bgSrc = nextSrc;
        bgImg.src = nextSrc;
      } else if (bgImg.complete && bgImg.naturalWidth > 0) {
        bgImg.classList.add("is-loaded");
      }
    } else if (!s.has_bg_image) {
      bgImg.classList.remove("is-loaded");
      delete bgImg.dataset.bgSrc;
      bgImg.removeAttribute("src");
    }
  }

  window.dispatchEvent(
    new CustomEvent("ve:appearance-changed", {
      detail: {
        theme: resolvedTheme,
        accent_color: accentHex,
        wave_color: waveHex,
        backdrop_color: backdropHex,
        panel_color: panelHex,
        text_color: textHex,
        bg_opacity: bgOpacity,
        panel_opacity: panelOpacity,
        has_custom_bg: hasCustomBg,
      },
    })
  );
}

let _settingsWriteChain = Promise.resolve();
let _settingsWriteSeq = 0;
const _settingsFieldWriteSeq = new Map();
const _settingsConfirmedValues = new Map();

export function syncSettings(saved) {
  if (!saved || typeof saved !== "object") return store.settings;
  const prevTheme = document.documentElement.getAttribute("data-theme") || store.settings.theme;
  store.settings = { ...store.settings, ...saved };
  for (const [k, v] of Object.entries(saved)) {
    _settingsConfirmedValues.set(k, v);
  }
  applyAppearance(store.settings);
  const nextTheme = document.documentElement.getAttribute("data-theme") || store.settings.theme;
  if (nextTheme !== prevTheme) {
    bus.emit("theme:change", nextTheme);
  }
  bus.emit("settings:change", store.settings);
  return store.settings;
}

export function updateSettings(patch, { silent = false } = {}) {
  const safePatch = patch && typeof patch === "object" && !Array.isArray(patch) ? { ...patch } : {};
  const keys = Object.keys(safePatch);
  const seq = ++_settingsWriteSeq;
  const fallbackByKey = {};
  for (const k of keys) {
    if (!_settingsConfirmedValues.has(k) && Object.prototype.hasOwnProperty.call(store.settings, k)) {
      _settingsConfirmedValues.set(k, store.settings[k]);
    }
    fallbackByKey[k] = _settingsConfirmedValues.has(k) ? _settingsConfirmedValues.get(k) : store.settings[k];
    _settingsFieldWriteSeq.set(k, seq);
  }
  applyAppearance({ ...store.settings, ...safePatch });

  const run = async () => {
    try {
      const saved = await api.post("/api/settings", safePatch);
      return syncSettings(saved && typeof saved === "object" ? saved : safePatch);
    } catch (err) {
      const rolledBack = { ...store.settings };
      let changed = false;
      for (const k of keys) {
        if (_settingsFieldWriteSeq.get(k) === seq) {
          rolledBack[k] = _settingsConfirmedValues.has(k)
            ? _settingsConfirmedValues.get(k)
            : fallbackByKey[k];
          changed = true;
        }
      }
      if (changed) {
        store.settings = rolledBack;
      }
      applyAppearance(store.settings);
      if (!silent) toast.error(`保存设置失败：${err.message}`);
      throw err;
    }
  };

  const task = _settingsWriteChain.catch(() => {}).then(run);
  _settingsWriteChain = task;
  return task;
}

export function switchView(viewName, options = {}) {
  const setupMode = store.bootstrap && store.bootstrap.status !== "ready";
  if (setupMode && viewName !== "setup") {
    viewName = "setup";
  }
  store.activeView = viewName;

  const panes = {
    setup: document.getElementById("view-setup"),
    extract: document.getElementById("view-extract"),
    review: document.getElementById("view-review"),
    settings: document.getElementById("view-settings"),
  };

  for (const [key, pane] of Object.entries(panes)) {
    if (!pane) continue;
    const active = key === viewName;
    pane.classList.toggle("is-active", active);
    pane.classList.toggle("is-hidden", !active);
  }

  const nav = document.getElementById("main-nav");
  if (nav) {
    nav.classList.toggle("is-hidden", Boolean(setupMode));
    nav.querySelectorAll(".nav-tab").forEach((btn) => {
      const isAct = btn.dataset.view === viewName;
      btn.classList.toggle("is-active", isAct);
      btn.setAttribute("aria-selected", isAct ? "true" : "false");
    });
  }

  // Pause audio when leaving review or extract
  if (viewName !== "review" && store.controllers.review) {
    store.controllers.review.onDeactivate?.();
  }
  if (viewName !== "extract" && store.controllers.extract) {
    store.controllers.extract.onDeactivate?.();
  }

  if (viewName === "review" && store.controllers.review) {
    store.controllers.review.onActivate?.(options);
  } else if (viewName === "extract" && store.controllers.extract) {
    store.controllers.extract.onActivate?.(options);
  } else if (viewName === "settings" && store.controllers.settings) {
    store.controllers.settings.onActivate?.(options);
  }
}

export const DEFAULT_FEATURE_GROUPS = [
  {
    key: "diarize",
    label: "声纹切人",
    description: "按说话人自动聚类切分对白（含人声分离与切句底座）",
    depends_on: [],
    component_keys: [],
    ready: false,
    missing_keys: [],
    own_missing_mb: 0,
  },
  {
    key: "target_extract",
    label: "提取人物",
    description: "按参考音频定向提取目标角色（需开启声纹切人）",
    depends_on: ["diarize"],
    component_keys: [],
    ready: false,
    missing_keys: [],
    own_missing_mb: 0,
  },
  {
    key: "stt",
    label: "STT 台词识别",
    description: "自动识别多语种台词文本（独立可选）",
    depends_on: [],
    component_keys: [],
    ready: false,
    missing_keys: [],
    own_missing_mb: 0,
  },
];

export function getFeatureGroups(boot = store.bootstrap) {
  const scan = boot?.inspection || {};
  const raw = Array.isArray(scan.feature_groups) && scan.feature_groups.length ? scan.feature_groups : null;
  if (!raw) return DEFAULT_FEATURE_GROUPS.map((g) => ({ ...g }));
  const fallbackByKey = new Map(DEFAULT_FEATURE_GROUPS.map((g) => [g.key, g]));
  return raw.map((g) => {
    const fb = fallbackByKey.get(g.key) || {};
    return {
      key: g.key,
      label: g.label || fb.label || g.key,
      description: g.description || fb.description || "",
      depends_on: Array.isArray(g.depends_on) ? g.depends_on : fb.depends_on || [],
      component_keys: Array.isArray(g.component_keys) ? g.component_keys : [],
      ready: Boolean(g.ready),
      missing_keys: Array.isArray(g.missing_keys) ? g.missing_keys : [],
      own_missing_mb: Number(g.own_missing_mb || 0),
    };
  });
}

export const DEFAULT_ASR_MODELS = [
  {
    id: "whisper_turbo",
    engine: "whisper",
    label: "Whisper large-v3-turbo",
    description: "全 100 语种通用，速度快、显存低（默认推荐）",
    languages: "全 100 语种",
    component_keys: ["whisper_cache", "vad_model"],
    own_component_keys: ["whisper_cache"],
    estimate_mb: 1550,
    ready: false,
    missing_keys: ["whisper_cache", "vad_model"],
    missing_mb: 1550,
    default: true,
    requires_python: true,
  },
  {
    id: "whisper_turbo_vulkan",
    engine: "whisper_vulkan",
    label: "Whisper large-v3-turbo（A卡/核显 Vulkan）",
    description: "AMD 独显/核显与 Intel 核显 Vulkan 加速；审听台词识别免装 2.6 GB 运行库（完整音视频提取仍需按需安装）",
    languages: "全 100 语种",
    component_keys: ["whisper_vulkan_runtime", "whisper_turbo_ggml"],
    own_component_keys: ["whisper_vulkan_runtime", "whisper_turbo_ggml"],
    estimate_mb: 595,
    ready: false,
    missing_keys: ["whisper_vulkan_runtime", "whisper_turbo_ggml"],
    missing_mb: 595,
    default: false,
    requires_python: false,
  },
  {
    id: "whisper_large_v3",
    engine: "whisper",
    label: "Whisper large-v3",
    description: "全 100 语种高精度大模型，适合复杂口音与长难句",
    languages: "全 100 语种",
    component_keys: ["whisper_large_v3", "vad_model"],
    own_component_keys: ["whisper_large_v3"],
    estimate_mb: 2950,
    ready: false,
    missing_keys: ["whisper_large_v3", "vad_model"],
    missing_mb: 2950,
    default: false,
    requires_python: true,
  },
  {
    id: "whisper_small",
    engine: "whisper",
    label: "Whisper small",
    description: "轻量 100 语种模型，低显存与纯 CPU 环境友好",
    languages: "全 100 语种",
    component_keys: ["whisper_small", "vad_model"],
    own_component_keys: ["whisper_small"],
    estimate_mb: 480,
    ready: false,
    missing_keys: ["whisper_small", "vad_model"],
    missing_mb: 480,
    default: false,
    requires_python: true,
  },
  {
    id: "anime_whisper",
    engine: "whisper",
    label: "Anime-Whisper",
    description: "日语动漫与声优对白专精微调模型，二次元台词准确度高",
    languages: "日语（动漫）",
    component_keys: ["anime_whisper", "vad_model"],
    own_component_keys: ["anime_whisper"],
    estimate_mb: 1550,
    ready: false,
    missing_keys: ["anime_whisper", "vad_model"],
    missing_mb: 1550,
    default: false,
    requires_python: true,
  },
  {
    id: "kotoba_whisper_v2",
    engine: "whisper",
    label: "Kotoba-Whisper v2.0",
    description: "日语极速高精度蒸馏模型，吞吐快、延迟低",
    languages: "日语",
    component_keys: ["kotoba_whisper_v2", "vad_model"],
    own_component_keys: ["kotoba_whisper_v2"],
    estimate_mb: 1500,
    ready: false,
    missing_keys: ["kotoba_whisper_v2", "vad_model"],
    missing_mb: 1500,
    default: false,
    requires_python: true,
  },
  {
    id: "sensevoice_small",
    engine: "sensevoice_onnx",
    label: "SenseVoiceSmall ONNX",
    description: "中/粤/英/日/韩 极速识别，体积小巧、CPU 亦可流畅运行",
    languages: "中/粤/英/日/韩",
    component_keys: ["sensevoice_small", "vad_model"],
    own_component_keys: ["sensevoice_small"],
    estimate_mb: 230,
    ready: false,
    missing_keys: ["sensevoice_small", "vad_model"],
    missing_mb: 230,
    default: false,
    requires_python: true,
  },
  {
    id: "funasr_paraformer",
    engine: "funasr",
    label: "FunASR Paraformer",
    description: "中文普通话极速模型，字准高、自动标点自然",
    languages: "中文普通话",
    component_keys: ["paraformer_model", "punc_model", "vad_model"],
    own_component_keys: ["paraformer_model", "punc_model"],
    estimate_mb: 1230,
    ready: false,
    missing_keys: ["paraformer_model", "punc_model", "vad_model"],
    missing_mb: 1230,
    default: false,
    requires_python: true,
  },
];

export const CUSTOM_ASR_ENGINES = [
  { value: "auto", label: "自动识别本地目录（推荐）" },
  { value: "whisper", label: "Whisper / CTranslate2（本地目录）" },
  { value: "whisper_vulkan", label: "Whisper Vulkan（A卡/核显 GGML）" },
  { value: "sensevoice_onnx", label: "ONNX ASR（SenseVoice / Sherpa 本地目录）" },
  { value: "funasr", label: "FunASR（ModelScope 本地目录）" },
  { value: "transformers", label: "Transformers 通用本地 ASR（HF 目录）" },
  { value: "openai_api", label: "OpenAI 兼容 ASR API（在线 / 本地服务）" },
];

const _CUSTOM_ASR_ENGINE_SET = new Set(CUSTOM_ASR_ENGINES.map((item) => item.value));

const _COMMON_STT_LANG_CODES = new Set(["auto", "ja", "zh", "yue", "en", "ko"]);

export const DEFAULT_STT_LANGUAGES = [
  { code: "auto", label: "自动检测", common: true },
  { code: "ja", label: "日语 (ja)", common: true },
  { code: "zh", label: "中文 / 普通话 (zh)", common: true },
  { code: "yue", label: "粤语 (yue)", common: true },
  { code: "en", label: "英语 (en)", common: true },
  { code: "ko", label: "韩语 (ko)", common: true },
  { code: "fr", label: "法语 (fr)", common: false },
  { code: "de", label: "德语 (de)", common: false },
  { code: "es", label: "西班牙语 (es)", common: false },
  { code: "ru", label: "俄语 (ru)", common: false },
  { code: "pt", label: "葡萄牙语 (pt)", common: false },
  { code: "it", label: "意大利语 (it)", common: false },
  { code: "th", label: "泰语 (th)", common: false },
  { code: "vi", label: "越南语 (vi)", common: false },
  { code: "id", label: "印度尼西亚语 (id)", common: false },
  { code: "ar", label: "阿拉伯语 (ar)", common: false },
  { code: "hi", label: "印地语 (hi)", common: false },
  { code: "tr", label: "土耳其语 (tr)", common: false },
  { code: "pl", label: "波兰语 (pl)", common: false },
  { code: "nl", label: "荷兰语 (nl)", common: false },
  { code: "sv", label: "瑞典语 (sv)", common: false },
  { code: "uk", label: "乌克兰语 (uk)", common: false },
  { code: "ms", label: "马来语 (ms)", common: false },
  { code: "cs", label: "捷克语 (cs)", common: false },
  { code: "ro", label: "罗马尼亚语 (ro)", common: false },
  { code: "da", label: "丹麦语 (da)", common: false },
  { code: "fi", label: "芬兰语 (fi)", common: false },
  { code: "no", label: "挪威语 (no)", common: false },
  { code: "hu", label: "匈牙利语 (hu)", common: false },
  { code: "el", label: "希腊语 (el)", common: false },
  { code: "he", label: "希伯来语 (he)", common: false },
  { code: "ta", label: "泰米尔语 (ta)", common: false },
  { code: "ur", label: "乌尔都语 (ur)", common: false },
  { code: "bg", label: "保加利亚语 (bg)", common: false },
  { code: "hr", label: "克罗地亚语 (hr)", common: false },
  { code: "sk", label: "斯洛伐克语 (sk)", common: false },
  { code: "sl", label: "斯洛文尼亚语 (sl)", common: false },
  { code: "sr", label: "塞尔维亚语 (sr)", common: false },
  { code: "ca", label: "加泰罗尼亚语 (ca)", common: false },
  { code: "lt", label: "立陶宛语 (lt)", common: false },
  { code: "lv", label: "拉脱维亚语 (lv)", common: false },
  { code: "et", label: "爱沙尼亚语 (et)", common: false },
  { code: "fa", label: "波斯语 (fa)", common: false },
  { code: "bn", label: "孟加拉语 (bn)", common: false },
  { code: "te", label: "泰卢固语 (te)", common: false },
  { code: "ml", label: "马拉雅拉姆语 (ml)", common: false },
  { code: "kn", label: "卡纳达语 (kn)", common: false },
  { code: "mr", label: "马拉地语 (mr)", common: false },
  { code: "pa", label: "旁遮普语 (pa)", common: false },
  { code: "gu", label: "古吉拉特语 (gu)", common: false },
  { code: "si", label: "僧伽罗语 (si)", common: false },
  { code: "ne", label: "尼泊尔语 (ne)", common: false },
  { code: "km", label: "高棉语 (km)", common: false },
  { code: "lo", label: "老挝语 (lo)", common: false },
  { code: "my", label: "缅甸语 (my)", common: false },
  { code: "bo", label: "藏语 (bo)", common: false },
  { code: "tl", label: "他加禄语 (tl)", common: false },
  { code: "jw", label: "爪哇语 (jw)", common: false },
  { code: "su", label: "巽他语 (su)", common: false },
  { code: "af", label: "南非荷兰语 (af)", common: false },
  { code: "sw", label: "斯瓦希里语 (sw)", common: false },
  { code: "sq", label: "阿尔巴尼亚语 (sq)", common: false },
  { code: "mk", label: "马其顿语 (mk)", common: false },
  { code: "bs", label: "波斯尼亚语 (bs)", common: false },
  { code: "is", label: "冰岛语 (is)", common: false },
  { code: "cy", label: "威尔士语 (cy)", common: false },
  { code: "eu", label: "巴斯克语 (eu)", common: false },
  { code: "gl", label: "加利西亚语 (gl)", common: false },
  { code: "oc", label: "奥克语 (oc)", common: false },
  { code: "br", label: "布列塔尼语 (br)", common: false },
  { code: "la", label: "拉丁语 (la)", common: false },
  { code: "mi", label: "毛利语 (mi)", common: false },
  { code: "az", label: "阿塞拜疆语 (az)", common: false },
  { code: "hy", label: "亚美尼亚语 (hy)", common: false },
  { code: "ka", label: "格鲁吉亚语 (ka)", common: false },
  { code: "kk", label: "哈萨克语 (kk)", common: false },
  { code: "uz", label: "乌兹别克语 (uz)", common: false },
  { code: "mn", label: "蒙古语 (mn)", common: false },
  { code: "be", label: "白俄罗斯语 (be)", common: false },
  { code: "tg", label: "塔吉克语 (tg)", common: false },
  { code: "tk", label: "土库曼语 (tk)", common: false },
  { code: "tt", label: "鞑靼语 (tt)", common: false },
  { code: "ba", label: "巴什基尔语 (ba)", common: false },
  { code: "sd", label: "信德语 (sd)", common: false },
  { code: "ps", label: "普什图语 (ps)", common: false },
  { code: "am", label: "阿姆哈拉语 (am)", common: false },
  { code: "so", label: "索马里语 (so)", common: false },
  { code: "ha", label: "豪萨语 (ha)", common: false },
  { code: "yo", label: "约鲁巴语 (yo)", common: false },
  { code: "sn", label: "绍纳语 (sn)", common: false },
  { code: "ln", label: "林加拉语 (ln)", common: false },
  { code: "mg", label: "马尔加什语 (mg)", common: false },
  { code: "ht", label: "海地克里奥尔语 (ht)", common: false },
  { code: "yi", label: "意第绪语 (yi)", common: false },
  { code: "fo", label: "法罗语 (fo)", common: false },
  { code: "nn", label: "新挪威语 (nn)", common: false },
  { code: "mt", label: "马耳他语 (mt)", common: false },
  { code: "sa", label: "梵语 (sa)", common: false },
  { code: "lb", label: "卢森堡语 (lb)", common: false },
  { code: "as", label: "阿萨姆语 (as)", common: false },
  { code: "haw", label: "夏威夷语 (haw)", common: false },
];

export function getAsrModels(boot = store.bootstrap) {
  const scan = boot?.inspection || {};
  const raw = Array.isArray(scan.asr_models) && scan.asr_models.length ? scan.asr_models : null;
  const fallbackById = new Map(DEFAULT_ASR_MODELS.map((m) => [m.id, m]));
  if (raw) {
    return raw
      .filter((m) => m && typeof m === "object" && m.id)
      .map((m) => {
        const fb = fallbackById.get(m.id) || {};
        const compKeys = Array.isArray(m.component_keys) ? m.component_keys : fb.component_keys || [];
        const ownKeys = Array.isArray(m.own_component_keys) ? m.own_component_keys : fb.own_component_keys || [];
        const missingKeys = Array.isArray(m.missing_keys) ? m.missing_keys : [];
        const estMb = Number(m.estimate_mb ?? fb.estimate_mb ?? 0);
        const ready = Boolean(m.ready);
        return {
          id: String(m.id),
          engine: String(m.engine || fb.engine || "whisper"),
          label: String(m.label || fb.label || m.id),
          description: String(m.description || fb.description || ""),
          languages: String(m.languages || fb.languages || ""),
          component_keys: compKeys,
          own_component_keys: ownKeys,
          estimate_mb: estMb,
          ready,
          missing_keys: missingKeys,
          missing_mb: Number(m.missing_mb ?? (ready ? 0 : estMb)),
          default: Boolean(m.default ?? fb.default ?? false),
          requires_python: (m.requires_python ?? fb.requires_python) !== false,
        };
      });
  }

  // Fallback when backend has not yet returned inspection.asr_models
  const compRows = Array.isArray(scan.component_rows) ? scan.component_rows : [];
  const compMap = new Map(compRows.map((r) => [r.key, r]));
  return DEFAULT_ASR_MODELS.map((fb) => {
    if (!compRows.length) return { ...fb };
    const matchedRows = fb.component_keys.map((k) => compMap.get(k)).filter(Boolean);
    if (matchedRows.length === 0) return { ...fb };
    const missingKeys = fb.component_keys.filter((k) => {
      const row = compMap.get(k);
      return !row || !row.ready;
    });
    const missingMb = missingKeys.reduce((acc, k) => acc + Number(compMap.get(k)?.download_mb || 0), 0);
    const ready = missingKeys.length === 0;
    return {
      ...fb,
      ready,
      missing_keys: missingKeys,
      missing_mb: ready ? 0 : missingMb || fb.estimate_mb,
    };
  });
}

export function resolveAsrEngine(modelId, currentEngine = "auto", boot = store.bootstrap) {
  const id = String(modelId || "").trim();
  const normalizedEngine = String(currentEngine || "").trim();
  if (id === "custom") {
    return _CUSTOM_ASR_ENGINE_SET.has(normalizedEngine) ? normalizedEngine : "auto";
  }
  if (!id) {
    return _CUSTOM_ASR_ENGINE_SET.has(normalizedEngine) ? normalizedEngine : "auto";
  }
  const matched = getAsrModels(boot).find((m) => m.id === id);
  if (matched?.engine) return matched.engine;
  if (id === "whisper_turbo_vulkan") return "whisper_vulkan";
  if (id === "funasr_paraformer") return "funasr";
  if (id === "sensevoice_small") return "sensevoice_onnx";
  return "whisper";
}

export function isAsrApiConfigured(settings = store.settings) {
  const baseUrl = String(settings?.asr_api_base_url || "").trim();
  const model = String(settings?.asr_api_model || "").trim();
  return Boolean(baseUrl && model && settings?.asr_api_key_set);
}

export function resolveEffectiveAsrModel(selectedModel, boot = store.bootstrap) {
  const sel = String(selectedModel ?? "").trim();
  if (sel === "custom") return "custom";
  const installed = getAsrModels(boot).filter((m) => m.ready === true);
  if (installed.length === 0) return "";
  if (sel && installed.some((m) => m.id === sel)) return sel;
  return (installed.find((m) => m.default) || installed[0]).id;
}

export function renderInstalledAsrModelOptionsHtml(selectedModel, boot = store.bootstrap) {
  const sel = String(selectedModel ?? "").trim();
  const installed = getAsrModels(boot).filter((m) => m.ready === true);
  const effective = resolveEffectiveAsrModel(sel, boot);
  const parts = [];

  if (installed.length === 0) {
    parts.push(
      `<option value="" disabled ${effective !== "custom" ? "selected" : ""}>暂无已下载模型（可点击管理模型或选自定义）</option>`
    );
  } else {
    for (const m of installed) {
      const displayLabel =
        m.id === "funasr_paraformer" && !String(m.label || "").includes("普通话")
          ? `${m.label}（普通话）`
          : m.label;
      parts.push(
        `<option value="${escapeHtml(m.id)}" ${m.id === effective ? "selected" : ""}>${escapeHtml(displayLabel)}</option>`
      );
    }
  }

  parts.push(`<option value="custom" ${effective === "custom" ? "selected" : ""}>自定义模型…</option>`);
  return parts.join("");
}

export function renderCustomAsrEngineOptionsHtml(selectedEngine = "auto") {
  const norm = String(selectedEngine || "").trim();
  const effective = _CUSTOM_ASR_ENGINE_SET.has(norm) ? norm : "auto";
  return CUSTOM_ASR_ENGINES.map(
    (item) =>
      `<option value="${escapeHtml(item.value)}" ${item.value === effective ? "selected" : ""}>${escapeHtml(item.label)}</option>`
  ).join("");
}

export const DEFAULT_VOCAL_SEPARATOR_MODELS = [
  {
    id: "uvr_hp2",
    engine: "uvr_vr",
    label: "UVR5 HP2（默认 / 极速）",
    description: "默认内置人声分离模型，速度极快、显存占用低，归属「声纹切人」基础组件",
    component_keys: ["uvr_model"],
    own_component_keys: ["uvr_model"],
    estimate_mb: 65,
    default: true,
    removable: false,
    supports_overlap: false,
    ready: false,
    missing_keys: ["uvr_model"],
    missing_mb: 65,
  },
  {
    id: "bs_roformer_resurrection",
    engine: "bs_roformer",
    label: "BS-Roformer-Resurrection（强 BGM 推荐）",
    description: "重 BGM 与嘈杂背景人声分离更干净，约需 1.5 GB 显存（按需下载）",
    component_keys: ["bs_roformer_resurrection"],
    own_component_keys: ["bs_roformer_resurrection"],
    estimate_mb: 196,
    default: false,
    removable: true,
    supports_overlap: true,
    ready: false,
    missing_keys: ["bs_roformer_resurrection"],
    missing_mb: 196,
  },
  {
    id: "mel_band_roformer_kim",
    engine: "mel_band_roformer",
    label: "MelBandRoformer Kim Vocal 2（高保真）",
    description: "高频人声细节还原更自然、高保真，约需 1.7 GB 显存（按需下载）",
    component_keys: ["mel_band_roformer_kim"],
    own_component_keys: ["mel_band_roformer_kim"],
    estimate_mb: 871,
    default: false,
    removable: true,
    supports_overlap: true,
    ready: false,
    missing_keys: ["mel_band_roformer_kim"],
    missing_mb: 871,
  },
];

export function getVocalSeparatorModels(boot = store.bootstrap) {
  const scan = boot?.inspection || {};
  const raw =
    Array.isArray(scan.vocal_separator_models) && scan.vocal_separator_models.length
      ? scan.vocal_separator_models
      : null;
  const fallbackById = new Map(DEFAULT_VOCAL_SEPARATOR_MODELS.map((m) => [m.id, m]));
  if (raw) {
    return raw
      .filter((m) => m && typeof m === "object" && m.id)
      .map((m) => {
        const fb = fallbackById.get(m.id) || {};
        const compKeys = Array.isArray(m.component_keys) ? m.component_keys : fb.component_keys || [];
        const ownKeys = Array.isArray(m.own_component_keys) ? m.own_component_keys : fb.own_component_keys || compKeys;
        const estMb = Number(m.estimate_mb ?? fb.estimate_mb ?? 0);
        const ready = Boolean(m.ready);
        const missingKeys = Array.isArray(m.missing_keys) ? m.missing_keys : ready ? [] : [...compKeys];
        return {
          id: String(m.id),
          engine: String(m.engine || fb.engine || "uvr_vr"),
          label: String(m.label || fb.label || m.id),
          description: String(m.description || fb.description || ""),
          component_keys: compKeys,
          own_component_keys: ownKeys,
          estimate_mb: estMb,
          default: Boolean(m.default ?? fb.default ?? false),
          removable: Boolean(m.removable ?? fb.removable ?? false),
          supports_overlap: Boolean(m.supports_overlap ?? fb.supports_overlap ?? false),
          ready,
          missing_keys: missingKeys,
          missing_mb: Number(m.missing_mb ?? (ready ? 0 : estMb)),
        };
      });
  }

  const compRows = Array.isArray(scan.component_rows) ? scan.component_rows : [];
  const compMap = new Map(compRows.map((r) => [r.key, r]));
  return DEFAULT_VOCAL_SEPARATOR_MODELS.map((fb) => {
    if (!compRows.length) return { ...fb };
    const matchedRows = fb.component_keys.map((k) => compMap.get(k)).filter(Boolean);
    if (matchedRows.length === 0) return { ...fb };
    const missingKeys = fb.component_keys.filter((k) => {
      const row = compMap.get(k);
      return !row || !row.ready;
    });
    const missingMb = missingKeys.reduce((acc, k) => acc + Number(compMap.get(k)?.download_mb || 0), 0);
    const ready = missingKeys.length === 0;
    return {
      ...fb,
      ready,
      missing_keys: missingKeys,
      missing_mb: ready ? 0 : missingMb || fb.estimate_mb,
    };
  });
}

function _hasVocalSeparatorScanInfo(boot = store.bootstrap) {
  const scan = boot?.inspection;
  return Boolean(
    scan &&
      ((Array.isArray(scan.vocal_separator_models) && scan.vocal_separator_models.length > 0) ||
        (Array.isArray(scan.component_rows) && scan.component_rows.length > 0))
  );
}

export function resolveEffectiveVocalSeparatorModel(selectedModel, boot = store.bootstrap) {
  const sel = String(selectedModel ?? "").trim();
  if (sel === "custom") return "custom";
  const models = getVocalSeparatorModels(boot);
  const installed = models.filter((m) => m.ready === true);
  if (sel && installed.some((m) => m.id === sel)) return sel;
  if (!_hasVocalSeparatorScanInfo(boot) || installed.some((m) => m.id === "uvr_hp2")) return "uvr_hp2";
  return installed[0]?.id || "uvr_hp2";
}

export function normalizeExtractVocalSeparatorModel(selectedModel, boot = store.bootstrap) {
  const sel = String(selectedModel ?? "").trim();
  if (sel === "custom") return "custom";
  const models = getVocalSeparatorModels(boot);
  if (sel && models.some((m) => m.id === sel)) return sel;
  return resolveEffectiveVocalSeparatorModel(sel, boot);
}

export function vocalSeparatorSupportsOverlap(modelId, boot = store.bootstrap) {
  const id = String(modelId ?? "").trim();
  if (!id || id === "uvr_hp2") return false;
  if (id === "custom") return true;
  const matched = getVocalSeparatorModels(boot).find((m) => m.id === id);
  if (matched && typeof matched.supports_overlap === "boolean") {
    return matched.supports_overlap;
  }
  return id === "bs_roformer_resurrection" || id === "mel_band_roformer_kim";
}

export function renderInstalledVocalSeparatorOptionsHtml(selectedModel, boot = store.bootstrap) {
  const sel = String(selectedModel ?? "").trim();
  const models = getVocalSeparatorModels(boot);
  const installed = models.filter((m) => m.ready === true);
  const effective = resolveEffectiveVocalSeparatorModel(sel, boot);
  const parts = [];

  if (installed.length === 0) {
    const hp2 = models.find((m) => m.id === "uvr_hp2") || DEFAULT_VOCAL_SEPARATOR_MODELS[0];
    const placeholderLabel = _hasVocalSeparatorScanInfo(boot)
      ? `${hp2.label}（未安装，提取时按需下载）`
      : hp2.label;
    parts.push(
      `<option value="uvr_hp2" ${effective === "uvr_hp2" ? "selected" : ""}>${escapeHtml(placeholderLabel)}</option>`
    );
  } else {
    for (const m of installed) {
      parts.push(
        `<option value="${escapeHtml(m.id)}" ${m.id === effective ? "selected" : ""}>${escapeHtml(m.label)}</option>`
      );
    }
  }

  parts.push(`<option value="custom" ${effective === "custom" ? "selected" : ""}>自定义本地模型…</option>`);
  return parts.join("");
}

export function renderExtractVocalSeparatorOptionsHtml(selectedModel, boot = store.bootstrap) {
  const models = getVocalSeparatorModels(boot);
  const effective = normalizeExtractVocalSeparatorModel(selectedModel, boot);
  const parts = [];

  for (const m of models) {
    const dlMb = Math.round(Number(m.missing_mb || m.estimate_mb || 0));
    const displayLabel =
      m.ready === true
        ? m.label
        : dlMb > 0
          ? `${m.label}（未下载 · 约 ${dlMb} MB）`
          : `${m.label}（未下载）`;
    parts.push(
      `<option value="${escapeHtml(m.id)}"${m.id === effective ? " selected" : ""}>${escapeHtml(displayLabel)}</option>`
    );
  }

  parts.push(`<option value="custom"${effective === "custom" ? " selected" : ""}>自定义本地模型…</option>`);
  return parts.join("");
}

export function getSttLanguages(boot = store.bootstrap) {
  const raw = Array.isArray(boot?.stt_languages) && boot.stt_languages.length ? boot.stt_languages : null;
  if (!raw) return DEFAULT_STT_LANGUAGES.map((item) => ({ ...item }));
  const seen = new Set();
  const out = [];
  for (const item of raw) {
    if (!item || typeof item !== "object") continue;
    const code = String(item.code || "").trim().toLowerCase();
    if (!code || seen.has(code)) continue;
    seen.add(code);
    const rawLabel = String(item.label || code).trim();
    const displayLabel =
      code === "auto" || rawLabel.toLowerCase().includes(`(${code})`)
        ? rawLabel
        : `${rawLabel} (${code})`;
    out.push({
      code,
      label: displayLabel,
      common: typeof item.common === "boolean" ? item.common : _COMMON_STT_LANG_CODES.has(code),
    });
  }
  if (!seen.has("auto")) {
    out.unshift({ code: "auto", label: "自动检测", common: true });
  }
  return out;
}

export function renderSttLanguageOptionsHtml(selectedCode = "auto", boot = store.bootstrap) {
  const sel = String(selectedCode || "auto").trim().toLowerCase() || "auto";
  const langs = getSttLanguages(boot);
  const commonItems = [];
  const otherItems = [];
  let foundSelected = false;

  for (const item of langs) {
    if (item.code === sel) foundSelected = true;
    if (item.code === "auto" || item.common) {
      commonItems.push(item);
    } else {
      otherItems.push(item);
    }
  }
  // Ensure "auto" is always first in common group
  commonItems.sort((a, b) => (a.code === "auto" ? -1 : b.code === "auto" ? 1 : 0));

  const renderOpt = (item) =>
    `<option value="${escapeHtml(item.code)}" ${item.code === sel ? "selected" : ""}>${escapeHtml(item.label)}</option>`;

  const parts = [];
  if (!foundSelected) {
    parts.push(`<option value="${escapeHtml(sel)}" selected>${escapeHtml(sel.toUpperCase())} (${escapeHtml(sel)})</option>`);
  }
  if (commonItems.length) {
    parts.push(`<optgroup label="常用语种">${commonItems.map(renderOpt).join("")}</optgroup>`);
  }
  if (otherItems.length) {
    parts.push(`<optgroup label="全部语种 (Whisper 100)">${otherItems.map(renderOpt).join("")}</optgroup>`);
  }
  return parts.join("");
}

export const PYTHON_FREE_ASR_SCOPE_HINT =
  "仅用于审听台词识别与普通复核导出时免装 Python / PyTorch 运行库；3–10s 智能切拼、多批次响度合并及完整音视频提取仍需按需安装运行环境。";

export function calcGroupsDownloadStats(boot, selectedKeys, options = {}) {
  const scan = boot?.inspection || {};
  const compat = boot?.runtime_compat || scan.runtime_compat || null;
  const groups = getFeatureGroups(boot);
  const asrModelsList = getAsrModels(boot);
  const vocalSepList = getVocalSeparatorModels(boot);
  const compRows = Array.isArray(scan.component_rows) ? scan.component_rows : [];
  const compMap = new Map(compRows.map((r) => [r.key, r]));
  const selectedSet = new Set(selectedKeys || []);
  const chosenGroups = groups.filter((g) => selectedSet.has(g.key));

  const hasExplicitAsr = Array.isArray(options?.asrModels) || options?.asrModels instanceof Set;
  const explicitAsrIds = hasExplicitAsr ? new Set(Array.from(options.asrModels).filter(Boolean)) : null;
  const chosenAsrObjs = selectedSet.has("stt")
    ? hasExplicitAsr
      ? asrModelsList.filter((m) => explicitAsrIds.has(m.id))
      : []
    : [];
  const hasExplicitVocalSep =
    Array.isArray(options?.vocalSeparatorModels) || options?.vocalSeparatorModels instanceof Set;
  const explicitVocalSepIds = hasExplicitVocalSep
    ? new Set(Array.from(options.vocalSeparatorModels).filter(Boolean))
    : null;
  const chosenVocalSepObjs = hasExplicitVocalSep
    ? vocalSepList.filter((m) => explicitVocalSepIds.has(m.id))
    : [];
  const nonSttChosenGroups = chosenGroups.filter((g) => g.key !== "stt");
  const sttEffectiveSelected = selectedSet.has("stt") && (!hasExplicitAsr || chosenAsrObjs.length > 0);

  if (nonSttChosenGroups.length === 0 && !sttEffectiveSelected && chosenVocalSepObjs.length === 0) {
    return {
      totalMb: 0,
      compMb: 0,
      runtimeMb: 0,
      missingCompKeys: [],
      allReady: false,
      hasSelection: false,
      skipPythonRuntime: false,
      pythonFreeHint: "",
    };
  }

  const uniqueCompKeys = new Set();
  for (const g of nonSttChosenGroups) {
    for (const ck of g.component_keys) uniqueCompKeys.add(ck);
    for (const mk of g.missing_keys) uniqueCompKeys.add(mk);
  }
  for (const m of chosenVocalSepObjs) {
    for (const ck of m.component_keys) uniqueCompKeys.add(ck);
    for (const mk of m.missing_keys) uniqueCompKeys.add(mk);
  }
  if (sttEffectiveSelected) {
    if (hasExplicitAsr) {
      for (const m of chosenAsrObjs) {
        for (const ck of m.component_keys) uniqueCompKeys.add(ck);
        for (const mk of m.missing_keys) uniqueCompKeys.add(mk);
      }
    } else {
      const sttGroup = chosenGroups.find((g) => g.key === "stt");
      if (sttGroup) {
        for (const ck of sttGroup.component_keys) uniqueCompKeys.add(ck);
        for (const mk of sttGroup.missing_keys) uniqueCompKeys.add(mk);
      }
    }
  }

  let compMb = 0;
  const missingCompKeys = [];
  if (compRows.length > 0 && uniqueCompKeys.size > 0) {
    for (const ck of uniqueCompKeys) {
      const row = compMap.get(ck);
      if (row && !row.ready) {
        compMb += Number(row.download_mb || 0);
        missingCompKeys.push(ck);
      }
    }
    // Fallback if a selected unready ASR model's keys are not yet present in component_rows
    if (sttEffectiveSelected && hasExplicitAsr) {
      for (const m of chosenAsrObjs) {
        if (m.ready) continue;
        const ownOrAll = m.own_component_keys.length ? m.own_component_keys : m.component_keys;
        const knownInCompMap = ownOrAll.some((ck) => compMap.has(ck));
        if (!knownInCompMap) {
          compMb += Number(m.missing_mb || m.estimate_mb || 0);
          for (const mk of m.missing_keys.length ? m.missing_keys : m.component_keys) {
            if (!missingCompKeys.includes(mk)) missingCompKeys.push(mk);
          }
        }
      }
    }
    // Fallback if a selected unready vocal separator model's keys are not yet present in component_rows
    if (chosenVocalSepObjs.length > 0) {
      for (const m of chosenVocalSepObjs) {
        if (m.ready) continue;
        const ownOrAll = m.own_component_keys.length ? m.own_component_keys : m.component_keys;
        const knownInCompMap = ownOrAll.some((ck) => compMap.has(ck));
        if (!knownInCompMap) {
          compMb += Number(m.missing_mb || m.estimate_mb || 0);
          for (const mk of m.missing_keys.length ? m.missing_keys : m.component_keys) {
            if (!missingCompKeys.includes(mk)) missingCompKeys.push(mk);
          }
        }
      }
    }
  } else {
    for (const g of nonSttChosenGroups) {
      if (!g.ready) compMb += Number(g.own_missing_mb || 0);
    }
    for (const m of chosenVocalSepObjs) {
      if (!m.ready) {
        compMb += Number(m.missing_mb || m.estimate_mb || 0);
        for (const mk of m.missing_keys.length ? m.missing_keys : m.component_keys) {
          if (!missingCompKeys.includes(mk)) missingCompKeys.push(mk);
        }
      }
    }
    if (sttEffectiveSelected) {
      if (hasExplicitAsr) {
        for (const m of chosenAsrObjs) {
          if (!m.ready) {
            compMb += Number(m.missing_mb || m.estimate_mb || 0);
            for (const mk of m.missing_keys.length ? m.missing_keys : m.component_keys) {
              if (!missingCompKeys.includes(mk)) missingCompKeys.push(mk);
            }
          }
        }
      } else {
        const sttGroup = chosenGroups.find((g) => g.key === "stt");
        if (sttGroup && !sttGroup.ready) compMb += Number(sttGroup.own_missing_mb || 0);
      }
    }
  }

  const skipPythonRuntime =
    nonSttChosenGroups.length === 0 &&
    chosenVocalSepObjs.length === 0 &&
    sttEffectiveSelected &&
    hasExplicitAsr &&
    chosenAsrObjs.length > 0 &&
    chosenAsrObjs.every((m) => m.requires_python === false);
  const runtimeMissingMb = Number(scan.runtime_missing_mb || 0);
  let runtimeMb = skipPythonRuntime ? 0 : runtimeMissingMb > 0 ? runtimeMissingMb : 0;
  const requestedProfile = typeof options?.runtimeProfile === "string" ? options.runtimeProfile : "";
  if (runtimeMb > 0 && requestedProfile) {
    const recommendedProfile = compat?.recommended_profile || "cu118";
    const effectiveProfile = requestedProfile === "auto" ? recommendedProfile : requestedProfile;
    const installedProfile = compat?.installed_profile || "none";
    const availableProfiles = Array.isArray(compat?.available_profiles) ? compat.available_profiles : [];
    const matchedProfile = availableProfiles.find((p) => p && p.id === effectiveProfile);
    const fallbackProfileMb = effectiveProfile === "cu128" ? 3100 : effectiveProfile === "cu118" ? 2650 : 0;
    const profileEstMb = Number(
      matchedProfile?.estimated_download_mb ||
        (effectiveProfile === recommendedProfile ? compat?.estimated_download_mb : 0) ||
        fallbackProfileMb ||
        0
    );
    const needsFullRuntime =
      installedProfile === "none" ||
      runtimeMissingMb >= 500 ||
      Boolean(effectiveProfile && installedProfile !== "unknown" && installedProfile !== effectiveProfile);
    if (needsFullRuntime && profileEstMb > 0) {
      runtimeMb = profileEstMb;
    }
  }
  const totalMb = Math.round(compMb + runtimeMb);
  const nonSttReady = nonSttChosenGroups.every((g) => g.ready);
  const sttReady = !sttEffectiveSelected
    ? true
    : hasExplicitAsr
    ? chosenAsrObjs.every((m) => m.ready)
    : Boolean(chosenGroups.find((g) => g.key === "stt")?.ready);
  const vocalSepReady = chosenVocalSepObjs.every((m) => m.ready);
  const allReady = nonSttReady && sttReady && vocalSepReady && missingCompKeys.length === 0 && runtimeMb === 0;

  return {
    totalMb,
    compMb: Math.round(compMb),
    runtimeMb: Math.round(runtimeMb),
    missingCompKeys,
    allReady,
    hasSelection: true,
    skipPythonRuntime,
    pythonFreeHint: skipPythonRuntime ? PYTHON_FREE_ASR_SCOPE_HINT : "",
  };
}

export function openInstallModal(installSpec = null, { onInstalled, _restoreSelection = null } = {}) {
  const isDemandMode = Boolean(installSpec && installSpec.needs_install);
  let unsub = null;
  let reconciler = null;
  let closed = false;
  let installing = false;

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

  if (isDemandMode) {
    const reasonText = installSpec.reason || "当前功能需要以下本地组件";
    const missingRuntime = Boolean(installSpec.missing_runtime);
    const rawRuntimeMb = Math.round(Number(installSpec.runtime_download_mb || 0));
    const missingComps = Array.isArray(installSpec.missing_components) ? installSpec.missing_components : [];
    const missingCompsMb = missingComps.reduce((sum, c) => sum + Math.round(Number(c?.download_mb || 0)), 0);
    const rawTotalMb = Math.round(Number(installSpec.total_download_mb || 0));
    const runtimeMb =
      rawRuntimeMb > 0 ? rawRuntimeMb : missingRuntime && missingComps.length === 0 && rawTotalMb > 0 ? rawTotalMb : 0;
    const totalMb = rawTotalMb > 0 ? rawTotalMb : runtimeMb + missingCompsMb;
    const runtimeMbText = runtimeMb > 0 ? `${runtimeMb} MB` : "按需下载";
    const totalMbText = totalMb > 0 ? `预计下载约 ${totalMb} MB` : "按需下载";
    const compKeys = Array.isArray(installSpec.component_keys) ? installSpec.component_keys : [];
    const demandAsrModels = Array.isArray(installSpec.asr_models) ? installSpec.asr_models : null;
    const demandVocalSepModels = Array.isArray(installSpec.vocal_separator_models)
      ? installSpec.vocal_separator_models
      : null;

    const rowsHtml = [
      missingRuntime
        ? `<div class="install-comp-row"><span>Python / PyTorch 运行环境</span><span class="mono muted">${runtimeMbText}</span></div>`
        : "",
      ...missingComps.map(
        (c) =>
          `<div class="install-comp-row"><span>${escapeHtml(c.label || c.key)}</span><span class="mono muted">${Math.round(Number(c.download_mb || 0))} MB</span></div>`
      ),
    ]
      .filter(Boolean)
      .join("");

    const handle = modal.open({
      title: "安装所需 AI 组件",
      busyGuard: () => (installing ? "组件安装正在进行中，请等待安装完成" : false),
      bodyHtml: `
        <p class="install-modal-reason">${escapeHtml(reasonText)}</p>
        ${
          rowsHtml
            ? `<div class="install-comp-list">${rowsHtml}</div>`
            : ""
        }
        <div class="install-comp-summary">
          <span>预计下载体积</span>
          <span class="pill pill-amber mono">${totalMbText}</span>
        </div>
        <div class="install-modal-progress is-hidden" id="im-prog-wrap">
          <div class="install-modal-prog-head">
            <span class="truncate" id="im-prog-msg">正在准备安装…</span>
            <span class="mono" id="im-prog-pct" style="color:var(--accent);">0%</span>
          </div>
          <div class="progress-track"><div class="progress-fill" id="im-prog-fill"></div></div>
        </div>
      `,
      footerButtons: [
        { id: "im-cancel-btn", label: "取消", className: "btn-ghost" },
        {
          id: "im-install-btn",
          label: "立即安装并继续",
          className: "btn-primary",
          onClick: async ({ body, footer, close, setLocked, button }) => {
            if (installing) return;
            installing = true;
            setLocked(true, "组件安装正在进行中，请等待安装完成");
            const cancelBtn = footer?.querySelector("#im-cancel-btn");
            button.disabled = true;
            if (cancelBtn) cancelBtn.disabled = true;

            const progWrap = body.querySelector("#im-prog-wrap");
            const msgEl = body.querySelector("#im-prog-msg");
            const pctEl = body.querySelector("#im-prog-pct");
            const fillEl = body.querySelector("#im-prog-fill");
            progWrap?.classList.remove("is-hidden");
            if (msgEl) msgEl.textContent = "正在启动组件安装…";
            if (pctEl) pctEl.textContent = "0%";
            if (fillEl) fillEl.style.width = "0%";

            const restore = () => {
              installing = false;
              setLocked(false);
              button.disabled = false;
              if (cancelBtn) cancelBtn.disabled = false;
            };

            const handleBootstrapProgress = async (ev, { skipRefresh = false } = {}) => {
              _syncBootstrapTaskSnapshot("bootstrap_progress", ev, store);
              if (closed || !installing) return;
              const pct = Math.max(0, Math.min(100, Math.round((Number(ev.progress) || 0) * 100)));
              if (msgEl && ev.message) msgEl.textContent = ev.message;
              if (pctEl) pctEl.textContent = `${pct}%`;
              if (fillEl) fillEl.style.width = `${pct}%`;

              if (ev.status === "complete") {
                installing = false;
                setLocked(false);
                cleanupSub();
                if (!skipRefresh) {
                  try {
                    await refreshBootstrap();
                  } catch {
                    // ignore refresh error before continuing
                  }
                }
                if (closed) return;
                close({ force: true });
                toast.success("所需组件已安装就绪，正在继续…");
                if (typeof onInstalled === "function") {
                  onInstalled(ev.result);
                }
              } else if (ev.status === "error") {
                cleanupSub();
                restore();
                const errMsg = ev.error || ev.message || "未知错误";
                if (msgEl) msgEl.textContent = `安装失败：${errMsg}`;
                toast.error(`组件安装失败：${errMsg}`, 6500);
              }
            };

            cleanupSub();
            unsub = bus.on("bootstrap_progress", (ev) => {
              reconciler?.noteLiveProgress();
              handleBootstrapProgress(ev);
            });
            reconciler = createTaskReconciler({
              bus,
              refreshBootstrap,
              getProbeSeq: _getBootstrapProbeSeq,
              isActive: () => !closed && installing,
              onData: (data) => {
                const task = data?.tasks?.bootstrap_progress;
                if (!task || task.status === "idle") {
                  cleanupSub();
                  restore();
                  if (msgEl) msgEl.textContent = "连接已恢复，服务端安装任务已结束";
                  toast.info("连接已恢复，组件安装任务已结束并已刷新状态", 4500);
                  return;
                }
                handleBootstrapProgress(task, { skipRefresh: true });
              },
              onExhausted: () => {
                cleanupSub();
                restore();
                if (msgEl) msgEl.textContent = "连接已恢复，但状态同步多次失败，已解除锁定，请重试或刷新";
                toast.warn("连接恢复后无法获取安装状态，已解除锁定，请检查环境或重试", 6000);
              },
            });

            try {
              const installPayload = {
                install_root: store.bootstrap?.install_root || "",
                mode: "portable",
                component_keys: compKeys,
              };
              if (demandAsrModels && demandAsrModels.length > 0) {
                installPayload.asr_models = demandAsrModels;
              }
              if (demandVocalSepModels && demandVocalSepModels.length > 0) {
                installPayload.vocal_separator_models = demandVocalSepModels;
              }
              if (
                compKeys.length === 0 &&
                missingRuntime &&
                Array.isArray(installSpec.missing_groups) &&
                installSpec.missing_groups.length > 0
              ) {
                installPayload.selected_groups = installSpec.missing_groups;
              }
              await api.post("/api/bootstrap/install", installPayload);
              if (closed || !installing) return;
              reconciler?.markStarted();
            } catch (err) {
              if (closed) return;
              cleanupSub();
              restore();
              if (msgEl) msgEl.textContent = `启动安装失败：${err.message}`;
              toast.error(`启动安装失败：${err.message}`);
            }
          },
        },
      ],
      onClose: () => {
        closed = true;
        cleanupSub();
      },
    });
    return handle;
  }

  // Manual component management mode (opened from Settings or Extract)
  const boot = store.bootstrap || {};
  const groups = getFeatureGroups(boot);
  const nonSttGroups = groups.filter((g) => g.key !== "stt");
  const asrModels = getAsrModels(boot);
  const vocalSepModels = getVocalSeparatorModels(boot);
  const optionalVocalSepModels = vocalSepModels.filter((m) => m.removable === true);
  const readyAsrCount = asrModels.filter((m) => m.ready).length;
  const readyOptionalVocalSepCount = optionalVocalSepModels.filter((m) => m.ready).length;
  const allNonSttReady = nonSttGroups.every((g) => g.ready);
  const allAsrReady = asrModels.length > 0 && asrModels.every((m) => m.ready);
  const allOptionalVocalSepReady = optionalVocalSepModels.every((m) => m.ready);
  const hasAnyReadyModel =
    nonSttGroups.some((g) => g.ready) || readyAsrCount > 0 || readyOptionalVocalSepCount > 0;
  const allEverythingReady =
    allNonSttReady &&
    allAsrReady &&
    allOptionalVocalSepReady &&
    Number(boot.inspection?.runtime_missing_mb || 0) <= 0;

  const compRows = Array.isArray(boot.inspection?.component_rows) ? boot.inspection.component_rows : [];
  const compMap = new Map(compRows.map((r) => [r.key, r]));
  const estimateGroupMb = (g) => {
    const keys = Array.isArray(g.component_keys) ? g.component_keys : [];
    const sum = keys.reduce((acc, k) => acc + Number(compMap.get(k)?.download_mb || 0), 0);
    return Math.round(sum);
  };

  const selectedNewGroups = new Set(
    (_restoreSelection?.groups || []).filter((k) => nonSttGroups.some((g) => g.key === k && !g.ready))
  );
  const selectedNewAsr = new Set(
    (_restoreSelection?.asr || []).filter((id) => asrModels.some((m) => m.id === id && !m.ready))
  );
  const selectedNewVocalSep = new Set(
    (_restoreSelection?.vocalSep || []).filter((id) => optionalVocalSepModels.some((m) => m.id === id && !m.ready))
  );

  const captureSnapshot = () => ({
    groups: Array.from(selectedNewGroups),
    asr: Array.from(selectedNewAsr),
    vocalSep: Array.from(selectedNewVocalSep),
  });

  const openRemoveVocalSepConfirm = (model) => {
    const restoreSnapshot = captureSnapshot();
    const estMb = Math.round(Number(model.estimate_mb || 0));
    let removing = false;
    let confirmClosed = false;
    let handledReturn = false;
    modal.open({
      title: "删除已安装的人声分离模型",
      busyGuard: () => (removing ? "正在删除本地模型，请等待完成" : false),
      bodyHtml: `
        <p style="margin:0;color:var(--text-secondary);line-height:1.55;">
          确认删除本地人声分离模型「<strong style="color:var(--text-primary);">${escapeHtml(model.label)}</strong>」？<br />
          删除后预计可释放约 <span class="mono" style="color:var(--accent);">${estMb > 0 ? `${estMb} MB` : "若干"}</span> 磁盘空间；若当前默认使用此模型，将自动回退为 UVR5 HP2，后续随时可重新下载。
        </p>
      `,
      footerButtons: [
        {
          id: "im-rm-cancel",
          label: "取消",
          className: "btn-ghost",
          onClick: () => {
            if (removing) return;
            handledReturn = true;
            openInstallModal(null, { onInstalled, _restoreSelection: restoreSnapshot });
          },
        },
        {
          id: "im-rm-confirm",
          label: "确认删除",
          className: "btn-danger",
          onClick: async ({ footer, setLocked, button }) => {
            if (removing) return;
            removing = true;
            setLocked(true, "正在删除本地模型，请等待完成");
            const cancelBtn = footer?.querySelector("#im-rm-cancel");
            button.disabled = true;
            if (cancelBtn) cancelBtn.disabled = true;
            button.textContent = "删除中…";
            try {
              const res = await api.post("/api/bootstrap/remove-vocal-separator", { model_id: model.id });
              if (res?.inspection && store.bootstrap) {
                store.bootstrap = { ...store.bootstrap, inspection: res.inspection };
              }
              if (res?.settings && typeof res.settings === "object") {
                syncSettings(res.settings);
              } else if (store.settings.vocal_separator_model === model.id) {
                syncSettings({ vocal_separator_model: "uvr_hp2" });
              }
              const refreshed = await refreshBootstrap().catch(() => null);
              if (refreshed?.settings && typeof refreshed.settings === "object") {
                syncSettings(refreshed.settings);
              }
              const freed = Math.round(Number(res?.freed_mb ?? estMb ?? 0));
              toast.success(
                freed > 0
                  ? `已删除「${model.label}」，释放约 ${freed} MB 磁盘空间`
                  : `已删除「${model.label}」`
              );
              removing = false;
              setLocked(false);
              if (!confirmClosed) {
                handledReturn = true;
                openInstallModal(null, { onInstalled, _restoreSelection: restoreSnapshot });
              }
            } catch (err) {
              removing = false;
              setLocked(false);
              button.disabled = false;
              if (cancelBtn) cancelBtn.disabled = false;
              button.textContent = "确认删除";
              toast.error(`删除人声分离模型失败：${err.message}`);
            }
          },
        },
      ],
      onClose: ({ reason } = {}) => {
        confirmClosed = true;
        if (!handledReturn && !removing && reason !== "replaced") {
          handledReturn = true;
          openInstallModal(null, { onInstalled, _restoreSelection: restoreSnapshot });
        }
      },
    });
  };

  const openRemoveAsrConfirm = (model) => {
    const restoreSnapshot = captureSnapshot();
    const estMb = Math.round(Number(model.estimate_mb || 0));
    let removing = false;
    let confirmClosed = false;
    let handledReturn = false;
    modal.open({
      title: "删除已安装的 ASR 模型",
      busyGuard: () => (removing ? "正在删除本地模型，请等待完成" : false),
      bodyHtml: `
        <p style="margin:0;color:var(--text-secondary);line-height:1.55;">
          确认删除本地模型「<strong style="color:var(--text-primary);">${escapeHtml(model.label)}</strong>」？<br />
          删除后预计可释放约 <span class="mono" style="color:var(--accent);">${estMb > 0 ? `${estMb} MB` : "若干"}</span> 磁盘空间，后续随时可按需重新下载。
        </p>
      `,
      footerButtons: [
        {
          id: "im-rm-cancel",
          label: "取消",
          className: "btn-ghost",
          onClick: () => {
            if (removing) return;
            handledReturn = true;
            openInstallModal(null, { onInstalled, _restoreSelection: restoreSnapshot });
          },
        },
        {
          id: "im-rm-confirm",
          label: "确认删除",
          className: "btn-danger",
          onClick: async ({ footer, setLocked, button }) => {
            if (removing) return;
            removing = true;
            setLocked(true, "正在删除本地模型，请等待完成");
            const cancelBtn = footer?.querySelector("#im-rm-cancel");
            button.disabled = true;
            if (cancelBtn) cancelBtn.disabled = true;
            button.textContent = "删除中…";
            try {
              const res = await api.post("/api/bootstrap/remove-model", { model_id: model.id });
              if (res?.inspection && store.bootstrap) {
                store.bootstrap = { ...store.bootstrap, inspection: res.inspection };
              }
              await refreshBootstrap().catch(() => {});
              const freed = Math.round(Number(res?.freed_mb ?? estMb ?? 0));
              toast.success(
                freed > 0
                  ? `已删除「${model.label}」，释放约 ${freed} MB 磁盘空间`
                  : `已删除「${model.label}」`
              );
              removing = false;
              setLocked(false);
              if (!confirmClosed) {
                handledReturn = true;
                openInstallModal(null, { onInstalled, _restoreSelection: restoreSnapshot });
              }
            } catch (err) {
              removing = false;
              setLocked(false);
              button.disabled = false;
              if (cancelBtn) cancelBtn.disabled = false;
              button.textContent = "确认删除";
              toast.error(`删除模型失败：${err.message}`);
            }
          },
        },
      ],
      onClose: ({ reason } = {}) => {
        confirmClosed = true;
        if (!handledReturn && !removing && reason !== "replaced") {
          handledReturn = true;
          openInstallModal(null, { onInstalled, _restoreSelection: restoreSnapshot });
        }
      },
    });
  };

  const openRemoveGroupConfirm = (group) => {
    const restoreSnapshot = captureSnapshot();
    const isDiarize = group.key === "diarize";
    const targetGroup = nonSttGroups.find((g) => g.key === "target_extract");
    const targetReady = Boolean(targetGroup?.ready);
    const estMb = estimateGroupMb(group) + (isDiarize && targetReady && targetGroup ? estimateGroupMb(targetGroup) : 0);
    const cascadeHtml = isDiarize
      ? targetReady
        ? `<br />注意：「<strong style="color:var(--text-primary);">提取人物</strong>」依赖「声纹切人」，本次删除将<strong style="color:var(--sem-partial);">一并级联清理「提取人物」</strong>相关模型。`
        : `<br />注意：若已安装「提取人物」，删除「声纹切人」时会一并级联清理。`
      : `<br />仅清理「提取人物」专用声纹校验模型，保留「声纹切人」底座与已安装的语音识别模型。`;
    const spaceHtml =
      estMb > 0
        ? `<br />预计可释放约 <span class="mono" style="color:var(--accent);">${estMb} MB</span> 磁盘空间。`
        : "";
    let removing = false;
    let confirmClosed = false;
    let handledReturn = false;

    modal.open({
      title: `删除「${group.label}」模型组件`,
      busyGuard: () => (removing ? "正在删除本地模型，请等待完成" : false),
      bodyHtml: `
        <p style="margin:0;color:var(--text-secondary);line-height:1.6;">
          确认删除核心模型组「<strong style="color:var(--text-primary);">${escapeHtml(group.label)}</strong>」？${cascadeHtml}${spaceHtml}<br />
          删空本地模型后仍可正常使用纯音频审听工作台，后续随时可重新按需安装。
        </p>
      `,
      footerButtons: [
        {
          id: "im-rm-cancel",
          label: "取消",
          className: "btn-ghost",
          onClick: () => {
            if (removing) return;
            handledReturn = true;
            openInstallModal(null, { onInstalled, _restoreSelection: restoreSnapshot });
          },
        },
        {
          id: "im-rm-confirm",
          label: "确认删除",
          className: "btn-danger",
          onClick: async ({ footer, setLocked, button }) => {
            if (removing) return;
            removing = true;
            setLocked(true, "正在删除本地模型，请等待完成");
            const cancelBtn = footer?.querySelector("#im-rm-cancel");
            button.disabled = true;
            if (cancelBtn) cancelBtn.disabled = true;
            button.textContent = "删除中…";
            try {
              const res = await api.post("/api/bootstrap/remove-group", { group_key: group.key });
              if (res?.inspection && store.bootstrap) {
                store.bootstrap = { ...store.bootstrap, inspection: res.inspection };
              }
              await refreshBootstrap().catch(() => {});
              const freed = Math.round(Number(res?.freed_mb || 0));
              toast.success(
                freed > 0
                  ? `已删除「${group.label}」，释放约 ${freed} MB 磁盘空间`
                  : `已删除「${group.label}」模型组件`
              );
              removing = false;
              setLocked(false);
              if (!confirmClosed) {
                handledReturn = true;
                openInstallModal(null, { onInstalled, _restoreSelection: restoreSnapshot });
              }
            } catch (err) {
              removing = false;
              setLocked(false);
              button.disabled = false;
              if (cancelBtn) cancelBtn.disabled = false;
              button.textContent = "确认删除";
              toast.error(`删除模型组失败：${err.message}`);
            }
          },
        },
      ],
      onClose: ({ reason } = {}) => {
        confirmClosed = true;
        if (!handledReturn && !removing && reason !== "replaced") {
          handledReturn = true;
          openInstallModal(null, { onInstalled, _restoreSelection: restoreSnapshot });
        }
      },
    });
  };

  const openRemoveAllModelsConfirm = () => {
    const restoreSnapshot = captureSnapshot();
    let removing = false;
    let confirmClosed = false;
    let handledReturn = false;

    modal.open({
      title: "清空全部 AI 模型",
      busyGuard: () => (removing ? "正在清空本地模型，请等待完成" : false),
      bodyHtml: `
        <p style="margin:0;color:var(--text-secondary);line-height:1.6;">
          确认清空本地已下载的全部 AI 模型组件（包括核心声纹模型与全部语音识别模型）？<br />
          <strong style="color:var(--text-primary);">将删除全部本地 AI 模型，仅保留零模型音频审听工作台，后续随时可重新按需安装。</strong>
        </p>
      `,
      footerButtons: [
        {
          id: "im-rm-cancel",
          label: "取消",
          className: "btn-ghost",
          onClick: () => {
            if (removing) return;
            handledReturn = true;
            openInstallModal(null, { onInstalled, _restoreSelection: restoreSnapshot });
          },
        },
        {
          id: "im-rm-confirm",
          label: "确认清空全部模型",
          className: "btn-danger",
          onClick: async ({ footer, setLocked, button }) => {
            if (removing) return;
            removing = true;
            setLocked(true, "正在清空本地模型，请等待完成");
            const cancelBtn = footer?.querySelector("#im-rm-cancel");
            button.disabled = true;
            if (cancelBtn) cancelBtn.disabled = true;
            button.textContent = "清空中…";
            try {
              const res = await api.post("/api/bootstrap/remove-group", { group_key: "all_models" });
              if (res?.inspection && store.bootstrap) {
                store.bootstrap = { ...store.bootstrap, inspection: res.inspection };
              }
              if (res?.settings && typeof res.settings === "object") {
                syncSettings(res.settings);
              } else if (optionalVocalSepModels.some((m) => m.id === store.settings.vocal_separator_model)) {
                syncSettings({ vocal_separator_model: "uvr_hp2" });
              }
              const refreshed = await refreshBootstrap().catch(() => null);
              if (refreshed?.settings && typeof refreshed.settings === "object") {
                syncSettings(refreshed.settings);
              }
              const freed = Math.round(Number(res?.freed_mb || 0));
              toast.success(
                freed > 0
                  ? `已清空全部本地 AI 模型，释放约 ${freed} MB 磁盘空间`
                  : "已清空全部本地 AI 模型，当前为零模型纯审听工作台"
              );
              removing = false;
              setLocked(false);
              if (!confirmClosed) {
                handledReturn = true;
                openInstallModal(null, { onInstalled, _restoreSelection: { groups: [], asr: [], vocalSep: [] } });
              }
            } catch (err) {
              removing = false;
              setLocked(false);
              button.disabled = false;
              if (cancelBtn) cancelBtn.disabled = false;
              button.textContent = "确认清空全部模型";
              toast.error(`清空模型失败：${err.message}`);
            }
          },
        },
      ],
      onClose: ({ reason } = {}) => {
        confirmClosed = true;
        if (!handledReturn && !removing && reason !== "replaced") {
          handledReturn = true;
          openInstallModal(null, { onInstalled, _restoreSelection: restoreSnapshot });
        }
      },
    });
  };

  const manualReasonText = allEverythingReady
    ? "所有本地 AI 模型组件、可选人声分离模型与语音识别模型均已就绪；可按需删除闲置模型释放磁盘空间。"
    : !hasAnyReadyModel
    ? "当前为零模型纯审听工作台；按需勾选要安装的功能模块、人声分离模型或语音识别模型即可补装。"
    : "按需勾选要补充安装的功能模块、人声分离模型或语音识别模型，已就绪项无需重复下载；已装模型可随时清理。";

  const footerButtons = [];
  if (hasAnyReadyModel) {
    footerButtons.push({
      id: "im-clear-all-btn",
      label: "清空全部 AI 模型",
      className: "btn-ghost im-clear-all-btn",
      onClick: () => {
        if (installing) return;
        openRemoveAllModelsConfirm();
      },
    });
  }
  footerButtons.push(
    { id: "im-cancel-btn", label: "关闭", className: "btn-ghost" },
    {
      id: "im-install-btn",
      label: "安装所选组件",
      className: "btn-primary",
      disabled: true,
      onClick: async ({ body, footer, close, setLocked, button }) => {
        if (installing || (selectedNewGroups.size === 0 && selectedNewAsr.size === 0 && selectedNewVocalSep.size === 0)) {
          return;
        }
        const chosenNonStt = nonSttGroups.map((g) => g.key).filter((k) => selectedNewGroups.has(k));
        const chosenAsr = asrModels.map((m) => m.id).filter((id) => selectedNewAsr.has(id));
        const chosenVocalSep = optionalVocalSepModels.map((m) => m.id).filter((id) => selectedNewVocalSep.has(id));
        if (!chosenNonStt.length && !chosenAsr.length && !chosenVocalSep.length) return;
        const chosenGroups = [...chosenNonStt, ...(chosenAsr.length ? ["stt"] : [])];
        const stats = calcGroupsDownloadStats(boot, chosenGroups, {
          asrModels: chosenAsr,
          vocalSeparatorModels: chosenVocalSep,
        });

        installing = true;
        setLocked(true, "AI 模型组件正在安装中，请等待完成");
        const cancelBtn = footer?.querySelector("#im-cancel-btn");
        const clearAllBtn = footer?.querySelector("#im-clear-all-btn");
        button.disabled = true;
        if (cancelBtn) cancelBtn.disabled = true;
        if (clearAllBtn) clearAllBtn.disabled = true;
        body
          .querySelectorAll(
            ".im-group-chk, .im-asr-chk, .im-vocal-sep-chk, .im-group-remove-btn, .im-asr-remove-btn, .im-vocal-sep-remove-btn"
          )
          .forEach((el) => {
            el.disabled = true;
          });

        const progWrap = body.querySelector("#im-prog-wrap");
        const msgEl = body.querySelector("#im-prog-msg");
        const pctEl = body.querySelector("#im-prog-pct");
        const fillEl = body.querySelector("#im-prog-fill");
        progWrap?.classList.remove("is-hidden");
        if (msgEl) msgEl.textContent = "正在启动所选组件安装…";
        if (pctEl) pctEl.textContent = "0%";
        if (fillEl) fillEl.style.width = "0%";

        const restore = () => {
          installing = false;
          setLocked(false);
          if (cancelBtn) cancelBtn.disabled = false;
          if (clearAllBtn) clearAllBtn.disabled = false;
          body.querySelectorAll(".im-group-chk").forEach((el) => {
            const g = nonSttGroups.find((item) => item.key === el.dataset.groupKey);
            if (g && !g.ready) el.disabled = false;
          });
          body.querySelectorAll(".im-asr-chk").forEach((el) => {
            const m = asrModels.find((item) => item.id === el.dataset.asrId);
            if (m && !m.ready) el.disabled = false;
          });
          body.querySelectorAll(".im-vocal-sep-chk").forEach((el) => {
            const m = optionalVocalSepModels.find((item) => item.id === el.dataset.vocalSepId);
            if (m && !m.ready) el.disabled = false;
          });
          body.querySelectorAll(".im-group-remove-btn, .im-asr-remove-btn, .im-vocal-sep-remove-btn").forEach((el) => {
            el.disabled = false;
          });
          syncManualSummary();
        };

        const handleBootstrapProgress = async (ev, { skipRefresh = false } = {}) => {
          _syncBootstrapTaskSnapshot("bootstrap_progress", ev, store);
          if (closed || !installing) return;
          const pct = Math.max(0, Math.min(100, Math.round((Number(ev.progress) || 0) * 100)));
          if (msgEl && ev.message) msgEl.textContent = ev.message;
          if (pctEl) pctEl.textContent = `${pct}%`;
          if (fillEl) fillEl.style.width = `${pct}%`;

          if (ev.status === "complete") {
            installing = false;
            setLocked(false);
            cleanupSub();
            if (!skipRefresh) {
              try {
                await refreshBootstrap();
              } catch {
                // ignore
              }
            }
            if (closed) return;
            close({ force: true });
            toast.success("所选 AI 模型组件已安装完成");
            if (typeof onInstalled === "function") {
              onInstalled(ev.result);
            }
          } else if (ev.status === "error") {
            cleanupSub();
            restore();
            const errMsg = ev.error || ev.message || "未知错误";
            if (msgEl) msgEl.textContent = `安装失败：${errMsg}`;
            toast.error(`组件安装失败：${errMsg}`, 6500);
          }
        };

        cleanupSub();
        unsub = bus.on("bootstrap_progress", (ev) => {
          reconciler?.noteLiveProgress();
          handleBootstrapProgress(ev);
        });
        reconciler = createTaskReconciler({
          bus,
          refreshBootstrap,
          getProbeSeq: _getBootstrapProbeSeq,
          isActive: () => !closed && installing,
          onData: (data) => {
            const task = data?.tasks?.bootstrap_progress;
            if (!task || task.status === "idle") {
              cleanupSub();
              restore();
              if (msgEl) msgEl.textContent = "连接已恢复，服务端安装任务已结束";
              toast.info("连接已恢复，模型安装任务已结束并已刷新状态", 4500);
              return;
            }
            handleBootstrapProgress(task, { skipRefresh: true });
          },
          onExhausted: () => {
            cleanupSub();
            restore();
            if (msgEl) msgEl.textContent = "连接已恢复，但状态同步多次失败，已解除锁定，请重试或刷新";
            toast.warn("连接恢复后无法获取安装状态，已解除锁定，请检查环境或重试", 6000);
          },
        });

        try {
          const installPayload = {
            install_root: store.bootstrap?.install_root || "",
            mode: "portable",
            selected_groups: chosenGroups,
            asr_models: chosenAsr,
            vocal_separator_models: chosenVocalSep,
          };
          if (stats.missingCompKeys.length > 0) {
            installPayload.component_keys = stats.missingCompKeys;
          }
          await api.post("/api/bootstrap/install", installPayload);
          if (closed || !installing) return;
          reconciler?.markStarted();
        } catch (err) {
          if (closed) return;
          cleanupSub();
          restore();
          if (msgEl) msgEl.textContent = `启动安装失败：${err.message}`;
          toast.error(`启动安装失败：${err.message}`);
        }
      },
    }
  );

  const handle = modal.open({
    title: "管理 AI 模型组件",
    size: "lg",
    busyGuard: () => (installing ? "AI 模型组件正在安装中，请等待完成" : false),
    bodyHtml: `
      <p class="install-modal-reason">${escapeHtml(manualReasonText)}</p>
      <div class="feature-group-list" id="im-group-list">
        ${nonSttGroups
          .map((g) => {
            const ownMb = Math.round(Number(g.own_missing_mb || 0));
            const estMb = estimateGroupMb(g);
            const actionsHtml = g.ready
              ? `<span class="pill pill-success">已就绪</span>
                 <button type="button" class="btn btn-xs btn-ghost im-group-remove-btn" data-remove-group="${escapeHtml(g.key)}" title="${
                   estMb > 0 ? `删除「${escapeHtml(g.label)}」释放约 ${estMb} MB 空间` : `删除「${escapeHtml(g.label)}」模型组件`
                 }">删除</button>`
              : `<span class="pill pill-amber mono">${ownMb > 0 ? `待下载 ${ownMb} MB` : "待安装"}</span>`;
            return `
              <div class="feature-group-item im-group-row ${g.ready ? "is-ready" : ""}" data-group-row="${escapeHtml(g.key)}">
                <label class="feature-group-main">
                  <input type="checkbox" class="im-group-chk" data-group-key="${escapeHtml(g.key)}" ${g.ready ? "checked disabled" : ""} />
                  <div class="feature-group-info">
                    <span class="feature-group-title">${escapeHtml(g.label)}</span>
                    <span class="feature-group-desc">${escapeHtml(g.description)}</span>
                  </div>
                </label>
                <div class="asr-model-actions">${actionsHtml}</div>
              </div>
            `;
          })
          .join("")}
      </div>

      ${
        optionalVocalSepModels.length > 0
          ? `<div class="im-asr-section" id="im-vocal-sep-section">
        <div class="im-asr-head">
          <span class="im-asr-title">可选人声分离模型（Roformer，按需下载）</span>
          <span class="pill mono ${readyOptionalVocalSepCount > 0 ? "pill-success" : ""}">已装 ${readyOptionalVocalSepCount} / ${optionalVocalSepModels.length}</span>
        </div>
        <div class="feature-group-list im-asr-list" id="im-vocal-sep-list">
          ${optionalVocalSepModels
            .map((m) => {
              const dlMb = Math.round(Number(m.missing_mb || m.estimate_mb || 0));
              const estMb = Math.round(Number(m.estimate_mb || 0));
              return `
                <div class="feature-group-item im-asr-row ${m.ready ? "is-ready" : ""}" data-vocal-sep-row="${escapeHtml(m.id)}">
                  <label class="feature-group-main">
                    <input type="checkbox" class="im-vocal-sep-chk" data-vocal-sep-id="${escapeHtml(m.id)}" ${m.ready ? "checked disabled" : ""} />
                    <div class="feature-group-info">
                      <div class="asr-model-title-row">
                        <span class="feature-group-title">${escapeHtml(m.label)}</span>
                      </div>
                      <span class="feature-group-desc">${escapeHtml(m.description)}${estMb > 0 ? ` · 约 ${estMb} MB` : ""}</span>
                    </div>
                  </label>
                  <div class="asr-model-actions">
                    ${
                      m.ready
                        ? `<span class="pill pill-success">已就绪</span>
                           <button type="button" class="btn btn-xs btn-ghost im-asr-remove-btn im-vocal-sep-remove-btn" data-remove-vocal-sep="${escapeHtml(m.id)}" title="删除此模型释放约 ${estMb} MB 空间">删除</button>`
                        : `<span class="pill pill-amber mono">${dlMb > 0 ? `待下载 ${dlMb} MB` : "待安装"}</span>`
                    }
                  </div>
                </div>
              `;
            })
            .join("")}
        </div>
      </div>`
          : ""
      }

      <div class="im-asr-section">
        <div class="im-asr-head">
          <span class="im-asr-title">STT 语音识别模型（按需勾选，避免冗余）</span>
          <span class="pill mono ${readyAsrCount > 0 ? "pill-success" : ""}">已装 ${readyAsrCount} / ${asrModels.length}</span>
        </div>
        <div class="feature-group-list im-asr-list" id="im-asr-list">
          ${asrModels
            .map((m) => {
              const dlMb = Math.round(Number(m.missing_mb || m.estimate_mb || 0));
              const estMb = Math.round(Number(m.estimate_mb || 0));
              return `
                <div class="feature-group-item im-asr-row ${m.ready ? "is-ready" : ""}" data-asr-row="${escapeHtml(m.id)}">
                  <label class="feature-group-main">
                    <input type="checkbox" class="im-asr-chk" data-asr-id="${escapeHtml(m.id)}" ${m.ready ? "checked disabled" : ""} />
                    <div class="feature-group-info">
                      <div class="asr-model-title-row">
                        <span class="feature-group-title">${escapeHtml(m.label)}</span>
                        ${m.languages ? `<span class="asr-lang-tag">${escapeHtml(m.languages)}</span>` : ""}
                      </div>
                      <span class="feature-group-desc">${escapeHtml(m.description)}${estMb > 0 ? ` · 约 ${estMb} MB` : ""}</span>
                    </div>
                  </label>
                  <div class="asr-model-actions">
                    ${
                      m.ready
                        ? `<span class="pill pill-success">已就绪</span>
                           <button type="button" class="btn btn-xs btn-ghost im-asr-remove-btn" data-remove-asr="${escapeHtml(m.id)}" title="删除此模型释放约 ${estMb} MB 空间">删除</button>`
                        : `<span class="pill pill-amber mono">${dlMb > 0 ? `待下载 ${dlMb} MB` : "待安装"}</span>`
                    }
                  </div>
                </div>
              `;
            })
            .join("")}
        </div>
      </div>

      <div class="install-comp-summary">
        <span id="im-manual-note"></span>
        <span class="pill mono" id="im-manual-mb">0 MB</span>
      </div>
      <div class="settings-inline-hint is-hidden" id="im-python-free-note"></div>
      <div class="install-modal-progress is-hidden" id="im-prog-wrap">
        <div class="install-modal-prog-head">
          <span class="truncate" id="im-prog-msg">正在准备安装…</span>
          <span class="mono" id="im-prog-pct" style="color:var(--accent);">0%</span>
        </div>
        <div class="progress-track"><div class="progress-fill" id="im-prog-fill"></div></div>
      </div>
    `,
    footerButtons,
    onMount: ({ body, footer }) => {
      const noteEl = body.querySelector("#im-manual-note");
      const mbEl = body.querySelector("#im-manual-mb");
      const pyFreeNoteEl = body.querySelector("#im-python-free-note");
      const installBtn = footer?.querySelector("#im-install-btn");
      const readyGroupMap = new Map(nonSttGroups.map((g) => [g.key, g.ready]));
      const readyAsrMap = new Map(asrModels.map((m) => [m.id, m.ready]));
      const readyVocalSepMap = new Map(optionalVocalSepModels.map((m) => [m.id, m.ready]));

      const syncManualSummary = () => {
        const chosenNonStt = nonSttGroups.map((g) => g.key).filter((k) => selectedNewGroups.has(k));
        const chosenAsr = asrModels.map((m) => m.id).filter((id) => selectedNewAsr.has(id));
        const chosenVocalSep = optionalVocalSepModels.map((m) => m.id).filter((id) => selectedNewVocalSep.has(id));
        const chosenGroups = [...chosenNonStt, ...(chosenAsr.length ? ["stt"] : [])];

        body.querySelectorAll(".im-group-chk").forEach((el) => {
          const k = el.dataset.groupKey;
          if (!readyGroupMap.get(k)) {
            el.checked = selectedNewGroups.has(k);
          }
          const row = el.closest("[data-group-row]");
          if (row) row.classList.toggle("is-selected", !readyGroupMap.get(k) && selectedNewGroups.has(k));
        });
        body.querySelectorAll(".im-asr-chk").forEach((el) => {
          const id = el.dataset.asrId;
          if (!readyAsrMap.get(id)) {
            el.checked = selectedNewAsr.has(id);
          }
          const row = el.closest("[data-asr-row]");
          if (row) row.classList.toggle("is-selected", !readyAsrMap.get(id) && selectedNewAsr.has(id));
        });
        body.querySelectorAll(".im-vocal-sep-chk").forEach((el) => {
          const id = el.dataset.vocalSepId;
          if (!readyVocalSepMap.get(id)) {
            el.checked = selectedNewVocalSep.has(id);
          }
          const row = el.closest("[data-vocal-sep-row]");
          if (row) row.classList.toggle("is-selected", !readyVocalSepMap.get(id) && selectedNewVocalSep.has(id));
        });

        const stats = calcGroupsDownloadStats(boot, chosenGroups, {
          asrModels: chosenAsr,
          vocalSeparatorModels: chosenVocalSep,
        });
        if (allEverythingReady) {
          if (noteEl) noteEl.textContent = `全部功能组、可选人声分离模型与 ${asrModels.length} 个识别模型均已就绪`;
          if (mbEl) {
            mbEl.textContent = "无需下载";
            mbEl.className = "pill pill-success mono";
          }
          if (pyFreeNoteEl) {
            pyFreeNoteEl.textContent = "";
            pyFreeNoteEl.classList.add("is-hidden");
          }
          if (installBtn) installBtn.disabled = true;
          return;
        }
        if (chosenNonStt.length === 0 && chosenAsr.length === 0 && chosenVocalSep.length === 0) {
          if (noteEl) noteEl.textContent = "勾选未安装的功能组、人声分离模型或识别模型即可补装";
          if (mbEl) {
            mbEl.textContent = "0 MB";
            mbEl.className = "pill mono";
          }
          if (pyFreeNoteEl) {
            pyFreeNoteEl.textContent = "";
            pyFreeNoteEl.classList.add("is-hidden");
          }
          if (installBtn) installBtn.disabled = true;
          return;
        }
        const parts = [];
        if (chosenNonStt.length > 0) parts.push(`${chosenNonStt.length} 个功能组`);
        if (chosenVocalSep.length > 0) parts.push(`${chosenVocalSep.length} 个人声分离模型`);
        if (chosenAsr.length > 0) parts.push(`${chosenAsr.length} 个识别模型`);
        const rtNote = stats.runtimeMb > 0 ? `（含运行环境约 ${stats.runtimeMb} MB）` : "";
        if (noteEl) noteEl.textContent = `已选 ${parts.join(" + ")}待安装${rtNote}`;
        if (mbEl) {
          mbEl.textContent = `预计下载约 ${stats.totalMb} MB`;
          mbEl.className = "pill pill-amber mono";
        }
        if (pyFreeNoteEl) {
          const hintText = stats.skipPythonRuntime ? stats.pythonFreeHint || PYTHON_FREE_ASR_SCOPE_HINT : "";
          pyFreeNoteEl.textContent = hintText;
          pyFreeNoteEl.classList.toggle("is-hidden", !hintText);
        }
        if (installBtn && !installing) installBtn.disabled = false;
      };

      // Expose to click handler closure via DOM reference
      body._syncManualSummary = syncManualSummary;

      body.querySelector("#im-group-list")?.addEventListener("change", (ev) => {
        const chk = ev.target.closest(".im-group-chk");
        if (!chk || chk.disabled) return;
        const key = chk.dataset.groupKey;
        if (chk.checked) {
          selectedNewGroups.add(key);
          if (key === "target_extract" && !readyGroupMap.get("diarize")) {
            selectedNewGroups.add("diarize");
          }
        } else {
          selectedNewGroups.delete(key);
          if (key === "diarize" && !readyGroupMap.get("target_extract")) {
            selectedNewGroups.delete("target_extract");
          }
        }
        syncManualSummary();
      });

      body.querySelector("#im-group-list")?.addEventListener("click", (ev) => {
        const rmBtn = ev.target.closest(".im-group-remove-btn");
        if (!rmBtn || rmBtn.disabled || installing) return;
        ev.preventDefault();
        ev.stopPropagation();
        const group = nonSttGroups.find((g) => g.key === rmBtn.dataset.removeGroup);
        if (group) openRemoveGroupConfirm(group);
      });

      body.querySelector("#im-vocal-sep-list")?.addEventListener("change", (ev) => {
        const chk = ev.target.closest(".im-vocal-sep-chk");
        if (!chk || chk.disabled) return;
        const id = chk.dataset.vocalSepId;
        if (chk.checked) {
          selectedNewVocalSep.add(id);
        } else {
          selectedNewVocalSep.delete(id);
        }
        syncManualSummary();
      });

      body.querySelector("#im-vocal-sep-list")?.addEventListener("click", (ev) => {
        const rmBtn = ev.target.closest("[data-remove-vocal-sep]");
        if (!rmBtn || rmBtn.disabled || installing) return;
        ev.preventDefault();
        ev.stopPropagation();
        const model = optionalVocalSepModels.find((m) => m.id === rmBtn.dataset.removeVocalSep);
        if (model) openRemoveVocalSepConfirm(model);
      });

      body.querySelector("#im-asr-list")?.addEventListener("change", (ev) => {
        const chk = ev.target.closest(".im-asr-chk");
        if (!chk || chk.disabled) return;
        const id = chk.dataset.asrId;
        if (chk.checked) {
          selectedNewAsr.add(id);
        } else {
          selectedNewAsr.delete(id);
        }
        syncManualSummary();
      });

      body.querySelector("#im-asr-list")?.addEventListener("click", (ev) => {
        const rmBtn = ev.target.closest(".im-asr-remove-btn");
        if (!rmBtn || rmBtn.disabled || installing) return;
        ev.preventDefault();
        ev.stopPropagation();
        const model = asrModels.find((m) => m.id === rmBtn.dataset.removeAsr);
        if (model) openRemoveAsrConfirm(model);
      });

      syncManualSummary();
    },
    onClose: () => {
      closed = true;
      cleanupSub();
    },
  });

  function syncManualSummary() {
    handle?.body?._syncManualSummary?.();
  }

  return handle;
}

export async function refreshBootstrap(opts = {}) {
  const data = await api.get("/api/bootstrap/state");
  store.bootstrap = data;
  if (data.settings) {
    store.settings = { ...store.settings, ...data.settings };
    if (store.settings.use_diarization === false) {
      store.settings.use_target_extract = false;
    }
    for (const [k, v] of Object.entries(store.settings)) {
      _settingsConfirmedValues.set(k, v);
    }
    applyAppearance(store.settings);
  }

  const verEl = document.getElementById("header-version");
  if (verEl) {
    verEl.textContent = `v${data.version || "1.0"}`;
    verEl.title = `Build ${data.build || "—"} · ${data.install_root || ""}`;
  }

  bus.emit("bootstrap:updated", data);

  const prevView = store.activeView;
  if (data.status !== "ready") {
    const setupPane = document.getElementById("view-setup");
    const bootTask = data.tasks?.bootstrap_progress;
    if (opts?.fromReconnect && prevView === "setup" && bootTask?.status === "running") {
      const pct = Math.max(0, Math.min(100, Math.round((Number(bootTask.progress) || 0) * 100)));
      const msgEl = setupPane?.querySelector("#setup-prog-msg");
      const pctEl = setupPane?.querySelector("#setup-prog-pct");
      const fillEl = setupPane?.querySelector("#setup-prog-fill");
      if (msgEl && bootTask.message) msgEl.textContent = bootTask.message;
      if (pctEl) pctEl.textContent = `${pct}%`;
      if (fillEl) fillEl.style.width = `${pct}%`;
      return data;
    }
    renderSetupGate(setupPane, _ctx);
    switchView("setup");
    if (opts?.fromReconnect && prevView === "setup") {
      if (bootTask?.status === "error") {
        const errMsg = bootTask.error || bootTask.message || "未知错误";
        const box = setupPane?.querySelector("#setup-progress-box");
        const msgEl = setupPane?.querySelector("#setup-prog-msg");
        const logEl = setupPane?.querySelector("#setup-prog-log");
        box?.classList.remove("is-hidden");
        if (msgEl) msgEl.textContent = `初始化失败：${errMsg}`;
        if (logEl) logEl.textContent = `初始化失败：${errMsg}\n`;
        toast.error(`连接已恢复，环境初始化失败：${errMsg}`, 7000);
      } else if (bootTask?.status === "complete") {
        toast.success("连接已恢复，环境扫描已完成");
      }
    }
    return data;
  }

  const zeroModel = Boolean(
    opts?.zeroModelEntry ||
      data.zero_model_entry ||
      (Array.isArray(data.installed_assets) && data.installed_assets.length === 0)
  );
  _clearSetupReconnectTimer();
  const initialView = zeroModel ? "review" : "extract";

  if (!store.viewsReady) {
    store.viewsReady = true;
    store.controllers.extract = initExtractView(document.getElementById("view-extract"), _ctx);
    store.controllers.review = initReviewView(document.getElementById("view-review"), _ctx);
    store.controllers.settings = initSettingsView(document.getElementById("view-settings"), _ctx);
    switchView(initialView);
    if (opts?.fromReconnect && prevView === "setup") {
      toast.success("连接已恢复，运行环境已就绪，正在进入工作台…");
    }
  } else if (store.activeView === "setup" || opts?.fromSetup) {
    switchView(initialView);
    if (opts?.fromReconnect && prevView === "setup") {
      toast.success("连接已恢复，运行环境已就绪，正在进入工作台…");
    }
  }
  return data;
}

export function setUpdateIndicator(hasUpdate, info = null) {
  if (info) store.updateInfo = info;
  const dot = document.getElementById("header-update-dot");
  if (dot) dot.classList.toggle("is-hidden", !hasUpdate);
}

export async function flushReviewBeforeClose(targetStore = store) {
  const flush = targetStore?.controllers?.review?.flushBeforeClose;
  if (typeof flush !== "function") return true;
  try {
    return Boolean(await flush());
  } catch {
    return false;
  }
}

const _ctx = {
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
  mediaSliceUrl,
  videoSliceUrl,
  waveformUrl,
  backgroundUrl,
  prefetchMedia,
  resolvePrefetchedMediaUrl,
  clearPrefetchedMediaCache,
  retainPrefetchedMediaUrl,
  releasePrefetchedMediaUrl,
  APPEARANCE_DEFAULTS,
  CONTRAST_TEXT_LIGHT,
  CONTRAST_TEXT_DARK,
  derivePanelHex,
  contrastRatio,
  resolveAppearanceColors,
  applyAppearance,
  syncSettings,
  updateSettings,
  switchView,
  refreshBootstrap,
  getBootstrapProbeSeq: () => _getBootstrapProbeSeq(),
  DEFAULT_SETTINGS,
  getFeatureGroups,
  getAsrModels,
  CUSTOM_ASR_ENGINES,
  resolveAsrEngine,
  isAsrApiConfigured,
  resolveEffectiveAsrModel,
  renderInstalledAsrModelOptionsHtml,
  renderCustomAsrEngineOptionsHtml,
  DEFAULT_VOCAL_SEPARATOR_MODELS,
  getVocalSeparatorModels,
  resolveEffectiveVocalSeparatorModel,
  normalizeExtractVocalSeparatorModel,
  vocalSeparatorSupportsOverlap,
  renderInstalledVocalSeparatorOptionsHtml,
  renderExtractVocalSeparatorOptionsHtml,
  getSttLanguages,
  renderSttLanguageOptionsHtml,
  calcGroupsDownloadStats,
  openInstallModal,
  setUpdateIndicator,
  flushBeforeClose: () => flushReviewBeforeClose(store),
  openUpdater: () => openUpdaterModal(_ctx),
};

// ============================================================================
// Header Wiring, Heartbeat & Boot Sequence
// ============================================================================

function _wireHeader() {
  const nav = document.getElementById("main-nav");
  if (nav) {
    nav.addEventListener("click", (ev) => {
      const btn = ev.target.closest(".nav-tab");
      if (!btn || !btn.dataset.view) return;
      switchView(btn.dataset.view);
    });
  }

  const btnOutput = document.getElementById("btn-open-output");
  if (btnOutput) {
    btnOutput.addEventListener("click", async () => {
      const outputDir = store.bootstrap?.directories?.output;
      if (!outputDir) {
        toast.warn("尚未获取到输出目录路径");
        return;
      }
      try {
        await api.post("/api/open-path", { path: outputDir });
      } catch (err) {
        toast.error(`无法打开输出目录：${err.message}`);
      }
    });
  }

  const btnUpdate = document.getElementById("btn-check-update");
  if (btnUpdate) {
    btnUpdate.addEventListener("click", () => openUpdaterModal(_ctx));
  }

  bus.on("job_progress", () => {
    document.getElementById("nav-extract-badge")?.classList.remove("is-hidden");
  });
  bus.on("job_complete", () => {
    document.getElementById("nav-extract-badge")?.classList.add("is-hidden");
  });
  bus.on("job_error", () => {
    document.getElementById("nav-extract-badge")?.classList.add("is-hidden");
  });
}

function _startHeartbeat() {
  const beat = () => {
    if (bus._closing) return;
    api.post("/api/heartbeat", {}).catch(() => {});
  };
  beat();
  window.setInterval(beat, 10000);
}

async function _silentUpdateCheck() {
  if (!store.settings.check_updates_on_startup) return;
  try {
    const info = await api.get("/api/updates/check");
    const rtMig =
      info && typeof info.runtime_migration === "object" && info.runtime_migration !== null
        ? info.runtime_migration
        : null;
    const hasCodeUpdate =
      typeof info?.has_code_update === "boolean"
        ? info.has_code_update
        : Boolean(info?.has_update && !rtMig);
    const hasActionableRuntime = Boolean(rtMig && !rtMig.driver_warning);
    setUpdateIndicator(Boolean(hasCodeUpdate || hasActionableRuntime), info);
    if (hasCodeUpdate) {
      toast.info(`发现新版本 v${info.remote_version}，可点击右上角「检查更新」查看`, 5000);
    } else if (hasActionableRuntime) {
      const gpuName = rtMig.gpu_name || "当前显卡";
      const targetLabel = rtMig.to_label || "新版运行库";
      toast.info(`检测到 ${gpuName} 适用 ${targetLabel}，可点击右上角「检查更新」一键升级运行库`, 6500);
    }
  } catch {
    // Offline or GitHub unreachable — stay quiet on startup check
  }
}

// ============================================================================
// Native OS File Drag-and-Drop Overlay & `ve:native-drop` Dispatcher
// ============================================================================

function _wireNativeFileDrop() {
  const overlay = document.createElement("div");
  overlay.id = "native-drop-overlay";
  overlay.className = "native-drop-overlay is-hidden";
  overlay.setAttribute("aria-hidden", "true");
  overlay.innerHTML = `
    <div class="native-drop-card">
      <div class="native-drop-icon" aria-hidden="true">
        <svg viewBox="0 0 24 24" width="26" height="26" fill="none">
          <path d="M12 4v11m0 0l-4-4m4 4l4-4M4 18.5h16" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
      </div>
      <div class="native-drop-title" id="native-drop-title">松开以切换到「提取工作台」并导入</div>
      <div class="native-drop-sub" id="native-drop-sub">支持音视频文件与 .ass / .ssa / .srt / .vtt 字幕</div>
    </div>
    <div class="native-drop-pill" id="native-drop-pill"></div>
  `;
  document.body.appendChild(overlay);

  const pillEl = overlay.querySelector("#native-drop-pill");
  const titleEl = overlay.querySelector("#native-drop-title");
  const subEl = overlay.querySelector("#native-drop-sub");

  let dragDepth = 0;
  let draggingFiles = false;
  let activeHighlightEls = [];
  let lastDropContext = { zone: null, negGroupIdx: null, targetIdx: null, timestamp: 0 };

  const isFileDrag = (ev) => {
    const types = ev.dataTransfer?.types;
    if (!types) return false;
    return Array.from(types).includes("Files");
  };

  const isSetupBlocked = () => Boolean(!store.viewsReady || (store.bootstrap && store.bootstrap.status !== "ready"));

  const resolveDropContext = (ev) => {
    if (store.activeView !== "extract") {
      return { zone: null, negGroupIdx: null, targetIdx: null };
    }
    const rawTarget = ev.target instanceof Element ? ev.target : document.elementFromPoint(ev.clientX, ev.clientY);
    const zoneEl = rawTarget?.closest?.("[data-drop-zone]") || null;
    const zone = zoneEl?.dataset.dropZone || null;
    const negGroupEl = rawTarget?.closest?.("[data-neg-group-idx]") || null;
    const negGroupIdx = negGroupEl ? Number(negGroupEl.dataset.negGroupIdx) : null;
    const targetRowEl = rawTarget?.closest?.("[data-target-idx]") || null;
    const targetIdx = targetRowEl ? Number(targetRowEl.dataset.targetIdx) : null;
    return {
      zone,
      negGroupIdx: Number.isInteger(negGroupIdx) ? negGroupIdx : null,
      targetIdx: Number.isInteger(targetIdx) ? targetIdx : null,
    };
  };

  const clearHighlights = () => {
    for (const el of activeHighlightEls) {
      el.classList.remove("is-drop-active");
    }
    activeHighlightEls = [];
  };

  const clearDragVisuals = () => {
    dragDepth = 0;
    draggingFiles = false;
    document.body.classList.remove("is-file-dragging");
    clearHighlights();
    overlay.classList.add("is-hidden");
    overlay.classList.remove("is-extract-mode", "is-full-mode");
  };

  const updateDragVisuals = (dropCtx) => {
    clearHighlights();
    if (isSetupBlocked() || modal.isOpen()) {
      document.body.classList.remove("is-file-dragging");
      overlay.classList.add("is-hidden");
      overlay.classList.remove("is-extract-mode", "is-full-mode");
      return;
    }

    document.body.classList.add("is-file-dragging");
    overlay.classList.remove("is-hidden");

    if (store.activeView === "extract") {
      overlay.classList.add("is-extract-mode");
      overlay.classList.remove("is-full-mode");

      const extractPane = document.getElementById("view-extract");
      if (extractPane) {
        const highlightZone = dropCtx.zone || "targets";
        const zoneSection = extractPane.querySelector(`[data-drop-zone="${highlightZone}"]`);
        if (zoneSection) {
          zoneSection.classList.add("is-drop-active");
          activeHighlightEls.push(zoneSection);
        }
        if (highlightZone === "exclusions" && dropCtx.negGroupIdx != null) {
          const grpEl = extractPane.querySelector(`[data-neg-group-idx="${dropCtx.negGroupIdx}"]`);
          if (grpEl) {
            grpEl.classList.add("is-drop-active");
            activeHighlightEls.push(grpEl);
          }
        } else if (highlightZone === "targets" && dropCtx.targetIdx != null) {
          const rowEl = extractPane.querySelector(`[data-target-idx="${dropCtx.targetIdx}"]`);
          if (rowEl) {
            rowEl.classList.add("is-drop-active");
            activeHighlightEls.push(rowEl);
          }
        }
      }

      const hint = store.controllers.extract?.getDropHint?.(dropCtx) || "松开鼠标以添加到待提取音视频";
      if (pillEl) pillEl.textContent = hint;
    } else if (store.activeView === "review") {
      overlay.classList.add("is-full-mode");
      overlay.classList.remove("is-extract-mode");
      if (titleEl) titleEl.textContent = "松开以导入本地音频目录";
      if (subEl) subEl.textContent = "支持拖入包含音频文件的文件夹，直接进入试听与标注";
    } else {
      overlay.classList.add("is-full-mode");
      overlay.classList.remove("is-extract-mode");
      if (titleEl) titleEl.textContent = "松开以切换到「提取工作台」并导入";
      if (subEl) subEl.textContent = "支持音视频文件与 .ass / .ssa / .srt / .vtt 字幕";
    }
  };

  // Use capture phase so WebView2/pywebview's document-level stopPropagation handlers never hide dragover/drop.
  window.addEventListener(
    "dragenter",
    (ev) => {
      if (!isFileDrag(ev)) return;
      ev.preventDefault();
      dragDepth += 1;
      draggingFiles = true;
      if (!isSetupBlocked() && !modal.isOpen()) {
        const dropCtx = resolveDropContext(ev);
        lastDropContext = { ...dropCtx, timestamp: Date.now() };
        updateDragVisuals(dropCtx);
      }
    },
    true
  );

  window.addEventListener(
    "dragover",
    (ev) => {
      if (!isFileDrag(ev)) return;
      ev.preventDefault();
      if (ev.dataTransfer) {
        ev.dataTransfer.dropEffect = isSetupBlocked() || modal.isOpen() ? "none" : "copy";
      }
      draggingFiles = true;
      if (!isSetupBlocked() && !modal.isOpen()) {
        const dropCtx = resolveDropContext(ev);
        lastDropContext = { ...dropCtx, timestamp: Date.now() };
        updateDragVisuals(dropCtx);
      }
    },
    true
  );

  window.addEventListener(
    "dragleave",
    (ev) => {
      if (!draggingFiles) return;
      dragDepth = Math.max(0, dragDepth - 1);
      const leftWindow =
        ev.relatedTarget === null &&
        (ev.clientX <= 0 || ev.clientY <= 0 || ev.clientX >= window.innerWidth || ev.clientY >= window.innerHeight);
      if (dragDepth === 0 || leftWindow) {
        clearDragVisuals();
      }
    },
    true
  );

  window.addEventListener(
    "drop",
    (ev) => {
      if (isFileDrag(ev)) {
        ev.preventDefault();
        if (!isSetupBlocked() && !modal.isOpen()) {
          const dropCtx = resolveDropContext(ev);
          lastDropContext = { ...dropCtx, timestamp: Date.now() };
        }
      }
      clearDragVisuals();
    },
    true
  );

  window.addEventListener("dragend", clearDragVisuals, true);
  window.addEventListener("blur", clearDragVisuals);

  window.addEventListener("ve:native-drop", (ev) => {
    clearDragVisuals();
    const rawPaths = Array.isArray(ev?.detail?.paths) ? ev.detail.paths : [];
    const paths = rawPaths.map((p) => String(p || "").trim()).filter(Boolean);
    if (!paths.length || isSetupBlocked()) return;

    const freshCtx =
      Date.now() - lastDropContext.timestamp < 4000
        ? {
            zone: lastDropContext.zone,
            negGroupIdx: lastDropContext.negGroupIdx,
            targetIdx: lastDropContext.targetIdx,
          }
        : { zone: null, negGroupIdx: null, targetIdx: null };
    lastDropContext = { zone: null, negGroupIdx: null, targetIdx: null, timestamp: 0 };

    if (store.activeView === "review") {
      store.controllers.review?.handleNativeDrop?.(paths);
      return;
    }

    const wasOnExtract = store.activeView === "extract";
    if (!wasOnExtract) {
      switchView("extract");
    }
    const effectiveCtx = wasOnExtract ? freshCtx : { zone: null, negGroupIdx: null, targetIdx: null };
    store.controllers.extract?.handleNativeDrop?.(paths, effectiveCtx);
  });
}

const _SETUP_RECONCILE_DELAYS = [1500, 3000, 5000];
let _bootstrapReconciling = false;
let _bootstrapProbeSeq = 0;
let _lastReconcileProbeSeq = 0;
let _setupReconnectTimer = null;
let _setupReconnectRetryIdx = 0;

function _getBootstrapProbeSeq() {
  return { current: _bootstrapProbeSeq, lastReconciled: _lastReconcileProbeSeq, reconciling: _bootstrapReconciling };
}

function _syncBootstrapTaskSnapshot(taskKey, ev, targetStore = store) {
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

function _clearSetupReconnectTimer() {
  if (_setupReconnectTimer !== null) {
    window.clearTimeout(_setupReconnectTimer);
    _setupReconnectTimer = null;
  }
  _setupReconnectRetryIdx = 0;
}

async function _probeBootstrapOnReconnect() {
  if (_bootstrapReconciling) return;
  _bootstrapReconciling = true;
  const seq = ++_bootstrapProbeSeq;
  try {
    const data = await refreshBootstrap({ fromReconnect: true });
    _clearSetupReconnectTimer();
    _lastReconcileProbeSeq = seq;
    bus.emit("bootstrap:reconcile", data);
  } catch (err) {
    bus.emit("bootstrap:reconcile_error", { error: err, seq });
    if (store.activeView === "setup") {
      if (_setupReconnectTimer === null && _setupReconnectRetryIdx < _SETUP_RECONCILE_DELAYS.length) {
        const delay = _SETUP_RECONCILE_DELAYS[_setupReconnectRetryIdx++];
        _setupReconnectTimer = window.setTimeout(() => {
          _setupReconnectTimer = null;
          if (store.activeView === "setup") {
            _probeBootstrapOnReconnect();
          } else {
            _clearSetupReconnectTimer();
          }
        }, delay);
      } else if (_setupReconnectTimer === null) {
        _setupReconnectRetryIdx = 0;
        bus.emit("bootstrap:setup_reconcile_exhausted", { error: err, seq });
      }
    }
  } finally {
    _bootstrapReconciling = false;
  }
}

function _wireBootstrapReconnect() {
  bus.on("sse:open", (ev) => {
    if (ev?.reconnect !== true) return;
    _probeBootstrapOnReconnect();
  });
  for (const taskKey of ["runtime_progress", "bootstrap_progress", "update_progress"]) {
    bus.on(taskKey, (ev) => {
      _syncBootstrapTaskSnapshot(taskKey, ev, store);
    });
  }
  bus.on("bootstrap_progress", (ev) => {
    if (store.activeView !== "setup") return;
    if (ev?.status === "running" || ev?.status === "complete" || ev?.status === "error") {
      _clearSetupReconnectTimer();
    }
  });
}

window.__veStartCloseFlush = (token) => {
  const pyApi = window.pywebview?.api;
  const flush = store.controllers.review?.flushBeforeClose;
  if (typeof pyApi?.finish_close_flush !== "function" || typeof flush !== "function") {
    return false;
  }
  Promise.resolve()
    .then(() => flushReviewBeforeClose(store))
    .then(
      (ok) => Promise.resolve(pyApi.finish_close_flush(token, Boolean(ok))).catch(() => {}),
      () => Promise.resolve(pyApi.finish_close_flush(token, false)).catch(() => {})
    );
  return true;
};

async function boot() {
  applyAppearance(store.settings);
  _wireHeader();
  _wireNativeFileDrop();
  _wireBootstrapReconnect();
  bus.connect();
  _startHeartbeat();

  try {
    await refreshBootstrap();
    // Silent background update check after UI settles
    window.setTimeout(_silentUpdateCheck, 2200);
  } catch (err) {
    toast.error(`初始化本地服务失败：${err.message}`, 8000);
  }
}

boot();
