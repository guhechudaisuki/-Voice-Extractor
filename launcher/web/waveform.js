/**
 * Voice Extractor Studio — 60fps HiDPI Interactive Mastering Waveform Deck
 * - Mirrored amplitude bars from GET /api/waveform?path=...&bins=520(&start=&end=) with LRU cache
 * - Native HTML5 <audio> streaming from /api/media or /api/media-slice with playbackRate control
 * - Surrounding master-stem context expansion (up to ±30s), dashed original cut guides (原起/原止),
 *   draggable left/right boundary handles, click-to-audition context, crimson contamination bands & Keep-Only preview
 */

const _PEAKS_CACHE = new Map();
const _MAX_CACHE = 160;
const _RULER_H = 22;
const _HANDLE_HIT_PX = 11;
const _MIN_KEEP_SEC = 0.35;
const _MIN_DRAG_INTERVAL_SEC = 0.05;
const _MIN_INTERVAL_SEC = 0.01;
const _DEFAULT_MAX_PAD = 30.0;
const _MAX_SLICE_SEC = 120.0;

export function mergeIntervals(intervals, duration = Infinity, { minWidth = _MIN_INTERVAL_SEC } = {}) {
  const minW = Math.max(0, Number(minWidth) || 0);
  const clean = [];
  for (const pair of intervals || []) {
    if (!Array.isArray(pair) || pair.length < 2) continue;
    let a = Number(pair[0]);
    let b = Number(pair[1]);
    if (!Number.isFinite(a) || !Number.isFinite(b)) continue;
    if (a > b) [a, b] = [b, a];
    a = Math.max(0, Math.min(duration, a));
    b = Math.max(0, Math.min(duration, b));
    if (b - a < minW - 1e-6) continue;
    const ra = Number(a.toFixed(3));
    const rb = Number(b.toFixed(3));
    if (rb - ra < minW - 1e-6) continue;
    clean.push([ra, rb]);
  }
  clean.sort((x, y) => x[0] - y[0]);
  const merged = [];
  for (const [a, b] of clean) {
    if (merged.length && a <= merged[merged.length - 1][1] + 0.01) {
      merged[merged.length - 1][1] = Math.max(merged[merged.length - 1][1], b);
    } else {
      merged.push([a, b]);
    }
  }
  return merged;
}

export function computeKeepSegments(duration, intervals, effStart = 0, effEnd = duration) {
  const dur = Math.max(0, Number(duration) || 0);
  if (dur <= 0) return [];
  const lo = effStart !== null && effStart !== undefined && Number.isFinite(Number(effStart)) ? Number(effStart) : 0;
  const hi = effEnd !== null && effEnd !== undefined && Number.isFinite(Number(effEnd)) ? Number(effEnd) : dur;
  if (hi <= lo) return [];
  const merged = mergeIntervals(intervals, dur);
  let cursor = lo;
  const keeps = [];
  for (const [a, b] of merged) {
    if (a >= hi) break;
    if (b <= cursor) continue;
    if (a > cursor) keeps.push([cursor, a]);
    cursor = Math.max(cursor, b);
  }
  if (cursor < hi) keeps.push([cursor, hi]);
  return keeps;
}

export function hasValidKeepSegment(duration, intervals, effStart = 0, effEnd = duration) {
  return computeKeepSegments(duration, intervals, effStart, effEnd).some(
    ([a, b]) => b - a >= _MIN_KEEP_SEC - 1e-6
  );
}

function _cacheSet(key, value) {
  if (_PEAKS_CACHE.has(key)) _PEAKS_CACHE.delete(key);
  _PEAKS_CACHE.set(key, value);
  if (_PEAKS_CACHE.size > _MAX_CACHE) {
    const firstKey = _PEAKS_CACHE.keys().next().value;
    _PEAKS_CACHE.delete(firstKey);
  }
}


export class WaveformDeck {
  constructor(canvas, loadingEl, callbacks = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.loadingEl = loadingEl;
    this.callbacks = callbacks;
    this.onNeighborHover = typeof callbacks.onNeighborHover === "function" ? callbacks.onNeighborHover : null;

    this.audio = new Audio();
    this.audio.preload = "auto";

    this.path = "";
    this.peaks = [];
    this.duration = 0; // Original clip core duration [0, duration]
    this.sampleRate = 0;
    this.channels = 0;
    this.leftDelta = 0;
    this.rightDelta = 0;
    this.intervals = [];
    this.neighbors = [];
    this._hoveredNeighborOrd = null;
    this.markMode = false;
    this.spanMode = false;
    this.spanSelect = null;
    this.speed = 1.0;

    // Surrounding master-stem context state
    this.context = null;
    this.contextActive = false;
    this.coreStart = 0;
    this.coreEnd = 0;
    this.stemDuration = 0;
    this.effPadLeft = 0;
    this.effPadRight = 0;
    this.maxPad = _DEFAULT_MAX_PAD;

    this._playing = false;
    this._keepOnly = false;
    this._previewContext = false;
    this._rangeStopSec = null;
    this._playheadSec = 0; // Relative seconds on [-effPadLeft, duration + effPadRight]
    this._rafId = 0;
    this._loadSeq = 0;
    this._loading = false;
    this._pendingMetaPlay = null;
    this._logicalAudioUrl = "";
    this._activePrefetchedObjectUrl = "";

    // Pointer interaction state
    this._dragKind = null; // 'left' | 'right' | 'select' | 'pending' | 'rpending' | 'lpending_span' | 'span_select'
    this._dragButton = -1;
    this._dragPointerId = null;
    this._dragSeq = 0;
    this._activeDragSeq = -1;
    this._activeDragLoadSeq = -1;
    this._interactionLocked = false;
    this._dragStartX = 0;
    this._dragStartY = 0;
    this._dragStartSec = 0;
    this._dragCurrentSec = 0;
    this._dragOrigLeft = 0;
    this._dragOrigRight = 0;
    this._hoverX = -1;
    this._hoverHandle = null; // 'left' | 'right' | null
    this._intervalCloseBoxes = []; // [{ index, x, y, w, h }]
    this._onWindowBlur = null;

    this._stageEl = this.canvas.parentElement || this.canvas;
    this._width = 640;
    this._height = 168;
    this._dpr = Math.max(1, window.devicePixelRatio || 1);
    this._resizeObserver = null;
    this._resizeRafId = 0;
    this._pendingForceRender = false;
    this._onWindowResize = null;
    this._onVisibilityChange = null;
    this._dprMediaQuery = null;
    this._onDprChange = null;
    this._colors = null;
    this._onAppearanceChanged = () => {
      this._refreshColors();
      this.render();
    };
    window.addEventListener("ve:appearance-changed", this._onAppearanceChanged);

    this._refreshColors();
    this._bindAudio();
    this._bindPointer();
    this._bindResize();
    if (!this.syncSize({ forceRender: true })) {
      this.render();
    }
  }

  _refreshColors() {
    const cs = getComputedStyle(document.documentElement);
    const read = (name, fallback) => cs.getPropertyValue(name).trim() || fallback;
    const accent = read("--accent", "#E5A54B");
    const waveIdle = read("--wave-color", "") || read("--wave-bar-idle", "#7E8FA8");
    const waveDim = read("--wave-color-dim", "") || read("--wave-bar-dim", "rgba(88,112,148,0.42)");
    this._colors = {
      hasCustomBg: document.documentElement.classList.contains("has-custom-bg"),
      inset: read("--bg-inset", "#0D0F13"),
      grid: read("--wave-grid", "rgba(255,255,255,0.055)"),
      axis: read("--wave-axis", "rgba(255,255,255,0.11)"),
      barIdle: waveIdle,
      barDim: waveDim,
      barPlayed: read("--wave-bar-played", accent),
      accent,
      accentRgb: read("--accent-rgb", "229, 165, 75"),
      contextZone: read("--wave-context-zone", "rgba(8,12,20,0.54)"),
      origLine: read("--wave-orig-line", "rgba(148,174,214,0.62)"),
      origLabelBg: read("--wave-orig-label-bg", "rgba(16,20,28,0.88)"),
      origLabelText: read("--wave-orig-label-text", "#A8BBD8"),
      tooltipBg: read("--wave-handle-tooltip-bg", "rgba(14,17,23,0.94)"),
      tooltipText: read("--wave-handle-tooltip-text", "#ECEFF4"),
      partFill: read("--wave-partial-fill", "rgba(224,93,93,0.28)"),
      partStroke: read("--wave-partial-stroke", "rgba(224,93,93,0.85)"),
      rulerBg: read("--wave-ruler-bg", "rgba(17,19,23,0.75)"),
      rulerText: read("--wave-ruler-text", "#7A8699"),
      nbSameFill: read("--wave-neighbor-same-fill", "rgba(74, 163, 223, 0.13)"),
      nbSameHoverFill: read("--wave-neighbor-same-hover-fill", "rgba(74, 163, 223, 0.25)"),
      nbSameStroke: read("--wave-neighbor-same-stroke", "rgba(104, 194, 248, 0.68)"),
      nbSameHoverStroke: read("--wave-neighbor-same-hover-stroke", "rgba(128, 212, 255, 0.96)"),
      nbSameBadgeBg: read("--wave-neighbor-same-badge-bg", "rgba(14, 22, 34, 0.88)"),
      nbSameBadgeText: read("--wave-neighbor-same-badge-text", "#9BD6FA"),
      nbOtherFill: read("--wave-neighbor-other-fill", "rgba(155, 138, 224, 0.12)"),
      nbOtherHoverFill: read("--wave-neighbor-other-hover-fill", "rgba(155, 138, 224, 0.24)"),
      nbOtherStroke: read("--wave-neighbor-other-stroke", "rgba(173, 158, 236, 0.62)"),
      nbOtherHoverStroke: read("--wave-neighbor-other-hover-stroke", "rgba(196, 182, 255, 0.95)"),
      nbOtherBadgeBg: read("--wave-neighbor-other-badge-bg", "rgba(22, 18, 34, 0.88)"),
      nbOtherBadgeText: read("--wave-neighbor-other-badge-text", "#C4B9F5"),
      spanFill: read("--wave-span-fill", "rgba(46, 196, 154, 0.18)"),
      spanStroke: read("--wave-span-stroke", "rgba(62, 218, 174, 0.92)"),
      spanBadgeBg: read("--wave-span-badge-bg", "rgba(12, 28, 24, 0.90)"),
      spanBadgeText: read("--wave-span-badge-text", "#7CEFD0"),
    };
    return this._colors;
  }

  _bindAudio() {
    this.audio.addEventListener("loadedmetadata", () => {
      if (!this.contextActive && Number.isFinite(this.audio.duration) && this.audio.duration > 0) {
        if (this.duration <= 0 || Math.abs(this.audio.duration - this.duration) > 0.05) {
          this.duration = this.audio.duration;
          this._emitTimeUpdate();
          this.render();
        }
      }
    });

    this.audio.addEventListener("play", () => {
      this._playing = true;
      this.audio.playbackRate = this.speed;
      this.callbacks.onPlayStateChange?.(true, this._keepOnly);
      this._startRaf();
    });

    this.audio.addEventListener("pause", () => {
      this._playing = false;
      this._stopRaf();
      this.callbacks.onPlayStateChange?.(false, this._keepOnly);
      this.render();
    });

    this.audio.addEventListener("ended", () => {
      const wasRangeStop = Number.isFinite(this._rangeStopSec);
      const endPos = wasRangeStop
        ? Math.max(this.viewStart(), Math.min(this.viewEnd(), this._rangeStopSec))
        : this.effectiveStart();
      this._playing = false;
      this._keepOnly = false;
      this._previewContext = false;
      this._rangeStopSec = null;
      this._stopRaf();
      this._playheadSec = endPos;
      this.callbacks.onPlayStateChange?.(false, false);
      this._emitTimeUpdate();
      this.render();
    });

    this.audio.addEventListener("error", () => {
      if (!this.path && !this.contextActive) return;
      this._logicalAudioUrl = "";
      this._playing = false;
      this._previewContext = false;
      this._rangeStopSec = null;
      this._cancelPendingPlay();
      this._stopRaf();
      this.callbacks.onPlayStateChange?.(false, false);
    });
  }

  syncSize({ forceRender = false } = {}) {
    const stageEl = this.canvas.parentElement || this._stageEl || this.canvas;
    if (!stageEl) return false;
    this._stageEl = stageEl;
    const rect = stageEl.getBoundingClientRect();
    if (
      !rect ||
      !Number.isFinite(rect.width) ||
      !Number.isFinite(rect.height) ||
      rect.width <= 0 ||
      rect.height <= 0
    ) {
      return false;
    }

    const nextW = Math.max(1, Math.round(rect.width));
    const nextH = Math.max(1, Math.round(rect.height));
    const nextDpr = Math.max(1, window.devicePixelRatio || 1);
    const pixelW = Math.max(1, Math.round(nextW * nextDpr));
    const pixelH = Math.max(1, Math.round(nextH * nextDpr));

    const geomChanged =
      this._width !== nextW ||
      this._height !== nextH ||
      this._dpr !== nextDpr;
    const bufferChanged =
      this.canvas.width !== pixelW ||
      this.canvas.height !== pixelH;

    if (!geomChanged && !bufferChanged && !forceRender) {
      return false;
    }

    this._width = nextW;
    this._height = nextH;
    this._dpr = nextDpr;
    if (bufferChanged) {
      this.canvas.width = pixelW;
      this.canvas.height = pixelH;
    }
    this.render();
    return true;
  }

  _scheduleSizeSync({ forceRender = false } = {}) {
    if (forceRender) {
      this._pendingForceRender = true;
    }
    if (this._resizeRafId) return;
    this._resizeRafId = window.requestAnimationFrame(() => {
      this._resizeRafId = 0;
      const shouldForce = Boolean(this._pendingForceRender);
      this._pendingForceRender = false;
      this.syncSize({ forceRender: shouldForce });
    });
  }

  _unbindDprWatcher() {
    if (this._dprMediaQuery && this._onDprChange) {
      this._dprMediaQuery.removeEventListener("change", this._onDprChange);
    }
    this._dprMediaQuery = null;
    this._onDprChange = null;
  }

  _bindDprWatcher() {
    this._unbindDprWatcher();
    if (typeof window.matchMedia !== "function") return;
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const mq = window.matchMedia(`(resolution: ${dpr}dppx)`);
    if (typeof mq.addEventListener !== "function") return;
    const onDprChange = () => {
      this._bindDprWatcher();
      this._scheduleSizeSync();
    };
    mq.addEventListener("change", onDprChange, { once: true });
    this._dprMediaQuery = mq;
    this._onDprChange = onDprChange;
  }

  _bindResize() {
    this._stageEl = this.canvas.parentElement || this.canvas;
    if (typeof ResizeObserver === "function" && this._stageEl) {
      this._resizeObserver = new ResizeObserver(() => {
        this.syncSize();
      });
      this._resizeObserver.observe(this._stageEl);
    }
    this._onWindowResize = () => {
      this._scheduleSizeSync();
    };
    this._onVisibilityChange = () => {
      if (document.visibilityState === "visible") {
        this._scheduleSizeSync({ forceRender: true });
      }
    };
    window.addEventListener("resize", this._onWindowResize);
    document.addEventListener("visibilitychange", this._onVisibilityChange);
    this._bindDprWatcher();
  }

  _emitTimeUpdate() {
    this.callbacks.onTimeUpdate?.(this._playheadSec, this.activeDuration(), {
      coreDuration: this.duration,
      activeStart: this.effectiveStart(),
      activeEnd: this.effectiveEnd(),
      activeDuration: this.activeDuration(),
      effPadLeft: this.effPadLeft,
      effPadRight: this.effPadRight,
      contextActive: this.contextActive,
      previewContext: this._previewContext,
    });
  }

  get currentTime() {
    return this._playheadSec;
  }

  viewStart() {
    return -this.effPadLeft;
  }

  viewEnd() {
    return this.duration + this.effPadRight;
  }

  viewSpan() {
    return this.effPadLeft + this.duration + this.effPadRight;
  }

  activeDuration() {
    if (this.duration <= 0) return 0;
    return Math.max(0, this.effectiveEnd() - this.effectiveStart());
  }

  effectiveStart() {
    if (this.duration <= 0) return 0;
    const minStart = -this.effPadLeft;
    const maxStart = Math.max(minStart, this.duration + this.effPadRight - 0.05);
    const raw = this.contextActive ? this.leftDelta : Math.max(0, this.leftDelta);
    return Math.max(minStart, Math.min(maxStart, raw));
  }

  effectiveEnd() {
    if (this.duration <= 0) return 0;
    const maxEnd = this.duration + this.effPadRight;
    const raw = this.duration + (this.contextActive ? this.rightDelta : Math.min(0, this.rightDelta));
    return Math.max(this.effectiveStart() + 0.05, Math.min(maxEnd, raw));
  }

  _relToAudio(relSec) {
    return Math.max(0, Number(relSec || 0) + this.effPadLeft);
  }

  _audioToRel(audioSec) {
    return Number(audioSec || 0) - this.effPadLeft;
  }

  _secToX(relSec) {
    const span = this.viewSpan();
    if (span <= 0) return 0;
    const frac = (relSec - this.viewStart()) / span;
    return Math.max(0, Math.min(this._width, frac * this._width));
  }

  _xToSec(x) {
    const span = this.viewSpan();
    if (span <= 0 || this._width <= 0) return 0;
    const frac = Math.max(0, Math.min(1, x / this._width));
    return this.viewStart() + frac * span;
  }

  _clientToLocal(ev) {
    const rect = this.canvas.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(rect.width, ev.clientX - rect.left)),
      y: Math.max(0, Math.min(rect.height, ev.clientY - rect.top)),
    };
  }

  _hitCloseBox(x, y) {
    for (const box of this._intervalCloseBoxes) {
      if (x >= box.x && x <= box.x + box.w && y >= box.y && y <= box.y + box.h) {
        return box.index;
      }
    }
    return -1;
  }

  _hitHandle(x) {
    if (this.duration <= 0) return null;
    const lx = this._secToX(this.effectiveStart());
    const rx = this._secToX(this.effectiveEnd());
    const distL = Math.abs(x - lx);
    const distR = Math.abs(x - rx);
    if (distL <= _HANDLE_HIT_PX && distL <= distR) return "left";
    if (distR <= _HANDLE_HIT_PX) return "right";
    return null;
  }

  _hitNeighbor(x, y) {
    if (this.duration <= 0 || !this.neighbors.length) return null;
    const waveH = Math.max(40, this._height - _RULER_H);
    if (y < 0 || y > waveH) return null;
    const sec = this._xToSec(x);
    // Avoid hijacking hover inside the current clip's core region
    if (sec >= 0 && sec <= this.duration) return null;
    const vStart = this.viewStart();
    const vEnd = this.viewEnd();
    let best = null;
    let bestSpan = Infinity;
    let bestDist = Infinity;
    for (const n of this.neighbors) {
      const ns = Math.max(vStart, n.start);
      const ne = Math.min(vEnd, n.end);
      if (ne <= ns) continue;
      if (sec >= ns && sec <= ne) {
        const nSpan = ne - ns;
        const nDist = Math.abs(sec - (ns + ne) * 0.5);
        if (nSpan < bestSpan - 1e-4 || (Math.abs(nSpan - bestSpan) <= 1e-4 && nDist < bestDist)) {
          best = n;
          bestSpan = nSpan;
          bestDist = nDist;
        }
      }
    }
    return best;
  }

  _clearNeighborHover(emit = true) {
    if (this._hoveredNeighborOrd === null) return false;
    this._hoveredNeighborOrd = null;
    if (emit) {
      this.onNeighborHover?.(null);
    }
    return true;
  }

  _bindPointer() {
    this.canvas.addEventListener("contextmenu", (ev) => ev.preventDefault());
    this.canvas.addEventListener("mousedown", (ev) => {
      if (ev.button === 1) {
        ev.preventDefault();
      }
    });
    this.canvas.addEventListener("auxclick", (ev) => {
      if (ev.button === 1) {
        ev.preventDefault();
      }
    });

    this.canvas.addEventListener("pointermove", (ev) => {
      if (this.duration <= 0) return;
      const { x, y } = this._clientToLocal(ev);
      this._hoverX = x;

      if (!this._dragKind) {
        if (this._interactionLocked) {
          this.canvas.style.cursor = "default";
          return;
        }
        const hitBox = this._hitCloseBox(x, y) >= 0;
        const hitH = !hitBox && !this.markMode && !this.spanMode ? this._hitHandle(x) : null;
        const hitNb = !hitBox && !hitH ? this._hitNeighbor(x, y) : null;
        let needRender = false;
        if (hitH !== this._hoverHandle) {
          this._hoverHandle = hitH;
          needRender = true;
        }
        const nextNbOrd = hitNb ? hitNb.ordinal : null;
        if (nextNbOrd !== this._hoveredNeighborOrd) {
          this._hoveredNeighborOrd = nextNbOrd;
          needRender = true;
          this.onNeighborHover?.(hitNb || null);
        }
        if (hitNb) {
          this.canvas.title = `#${String(hitNb.ordinal).padStart(3, "0")}${hitNb.speaker_label ? " · " + hitNb.speaker_label : ""}${hitNb.duration ? " · " + Number(hitNb.duration).toFixed(2) + "s" : ""}${hitNb.text ? " · " + hitNb.text : ""}（右键操作）`;
        } else if (this.canvas.title) {
          this.canvas.title = "";
        }
        if (needRender) {
          this.render();
        }
        if (hitBox) {
          this.canvas.style.cursor = "pointer";
        } else if (hitH) {
          this.canvas.style.cursor = "ew-resize";
        } else {
          this.canvas.style.cursor = this.markMode || this.spanMode ? "crosshair" : "pointer";
        }
        return;
      }

      if (this._dragPointerId !== null && ev.pointerId !== this._dragPointerId) {
        return;
      }

      if (
        this._interactionLocked ||
        this._activeDragSeq !== this._dragSeq ||
        this._activeDragLoadSeq !== this._loadSeq
      ) {
        this.cancelDrag({ restoreBoundary: true });
        return;
      }

      const sec = this._xToSec(x);
      if (this._dragKind === "left") {
        const rightEnd = this.effectiveEnd();
        const minLeft = this.contextActive ? -this.effPadLeft : 0;
        const maxLeft = Math.max(minLeft, Math.min(this.maxPad, rightEnd - _MIN_KEEP_SEC));
        let nextLeft = Math.max(minLeft, Math.min(maxLeft, sec));
        if (Math.abs(nextLeft) < 0.005) nextLeft = 0;
        this.leftDelta = Number(nextLeft.toFixed(4));
        this.callbacks.onBoundaryPreview?.(this.leftDelta, this.rightDelta);
        this._emitTimeUpdate();
        this.render();
      } else if (this._dragKind === "right") {
        const leftStart = this.effectiveStart();
        const maxEnd = this.contextActive ? this.duration + this.effPadRight : this.duration;
        const minEnd = Math.min(maxEnd, Math.max(this.duration - this.maxPad, leftStart + _MIN_KEEP_SEC));
        const clampedEnd = Math.max(minEnd, Math.min(maxEnd, sec));
        let nextRight = clampedEnd - this.duration;
        if (Math.abs(nextRight) < 0.005) nextRight = 0;
        this.rightDelta = Number(nextRight.toFixed(4));
        this.callbacks.onBoundaryPreview?.(this.leftDelta, this.rightDelta);
        this._emitTimeUpdate();
        this.render();
      } else if (this._dragKind === "pending") {
        if (Math.abs(x - this._dragStartX) >= 7) {
          this._dragKind = "select";
          this._clearNeighborHover(true);
          if (this.canvas.title) this.canvas.title = "";
          this._dragCurrentSec = sec;
          this.render();
        }
      } else if (this._dragKind === "select") {
        this._dragCurrentSec = sec;
        this.render();
      } else if (this._dragKind === "rpending") {
        if (Math.abs(x - this._dragStartX) >= 6) {
          this._dragKind = "span_select";
          this._clearNeighborHover(true);
          if (this.canvas.title) this.canvas.title = "";
          this._dragCurrentSec = sec;
          this.render();
        }
      } else if (this._dragKind === "lpending_span") {
        if (Math.abs(x - this._dragStartX) >= 7) {
          this._dragKind = "span_select";
          this._clearNeighborHover(true);
          if (this.canvas.title) this.canvas.title = "";
          this._dragCurrentSec = sec;
          this.render();
        }
      } else if (this._dragKind === "span_select") {
        this._dragCurrentSec = sec;
        this.render();
      }
    });

    this.canvas.addEventListener("pointerdown", (ev) => {
      if (ev.button === 1) {
        ev.preventDefault();
        if (this.duration <= 0 || this._interactionLocked) return;
        if (this._dragKind) {
          this.cancelDrag({ restoreBoundary: true });
        }
        this.callbacks.onMiddleSplit?.();
        return;
      }
      if (this.duration <= 0 || this._interactionLocked) return;
      if (this._dragKind && this._dragPointerId !== null && ev.pointerId !== this._dragPointerId) {
        return;
      }
      if (this._dragKind) {
        this.cancelDrag({ restoreBoundary: true });
      }
      const { x, y } = this._clientToLocal(ev);

      if (ev.button === 2) {
        if (this.canvas.title) this.canvas.title = "";
        this._dragButton = 2;
        this._dragPointerId = ev.pointerId;
        this._activeDragSeq = ++this._dragSeq;
        this._activeDragLoadSeq = this._loadSeq;
        this._dragStartX = x;
        this._dragStartY = y;
        this._dragStartSec = this._xToSec(x);
        this._dragCurrentSec = this._dragStartSec;
        this._dragKind = "rpending";
        this.canvas.setPointerCapture(ev.pointerId);
        return;
      }

      if (ev.button !== 0) return;

      // 1. Click on crimson band's × close badge
      const closeIdx = this._hitCloseBox(x, y);
      if (closeIdx >= 0) {
        const next = this.intervals.filter((_, i) => i !== closeIdx);
        this.intervals = next;
        this.render();
        this.callbacks.onIntervalsChange?.(next);
        return;
      }

      this.canvas.setPointerCapture(ev.pointerId);
      this._dragButton = 0;
      this._dragPointerId = ev.pointerId;
      this._activeDragSeq = ++this._dragSeq;
      this._activeDragLoadSeq = this._loadSeq;
      this._dragStartX = x;
      this._dragStartY = y;
      this._dragStartSec = this._xToSec(x);
      this._dragCurrentSec = this._dragStartSec;

      if (this.spanMode) {
        this._dragKind = "lpending_span";
        return;
      }

      // 2. Hit left / right boundary handles (unless explicitly forcing markMode)
      const handle = !this.markMode ? this._hitHandle(x) : null;
      if (handle) {
        this._dragKind = handle;
        this._hoverHandle = handle;
        this._clearNeighborHover(true);
        if (this.canvas.title) this.canvas.title = "";
        this._dragOrigLeft = this.leftDelta;
        this._dragOrigRight = this.rightDelta;
        this.render();
        return;
      }

      // 3. Pending: short click = seek & play; drag >= 7px = mark contamination band
      this._dragKind = "pending";
    });

    const suppressNextContextMenu = () => {
      const handler = (ce) => ce.preventDefault();
      window.addEventListener("contextmenu", handler, { capture: true, once: true });
      window.setTimeout(() => window.removeEventListener("contextmenu", handler, { capture: true }), 80);
    };

    const finishDrag = (ev) => {
      if (!this._dragKind) return;
      if (this._dragPointerId !== null && ev.pointerId !== this._dragPointerId) return;
      const kind = this._dragKind;
      const dragButton = this._dragButton;
      const dragSeq = this._activeDragSeq;
      const dragLoadSeq = this._activeDragLoadSeq;
      this._dragKind = null;
      this._dragButton = -1;
      this._dragPointerId = null;
      this._activeDragSeq = -1;
      this._activeDragLoadSeq = -1;
      try {
        if (this.canvas.hasPointerCapture(ev.pointerId)) {
          this.canvas.releasePointerCapture(ev.pointerId);
        }
      } catch {
        // ignore
      }

      if (this._interactionLocked || dragSeq !== this._dragSeq || dragLoadSeq !== this._loadSeq) {
        if (kind === "rpending" || (kind === "span_select" && (ev.button === 2 || dragButton === 2))) {
          suppressNextContextMenu();
        }
        if (dragLoadSeq === this._loadSeq && (kind === "left" || kind === "right")) {
          this.leftDelta = this._dragOrigLeft ?? this.leftDelta;
          this.rightDelta = this._dragOrigRight ?? this.rightDelta;
          this._hoverHandle = null;
          this.callbacks.onBoundaryPreview?.(this.leftDelta, this.rightDelta);
          this._emitTimeUpdate();
        }
        this.render();
        return;
      }

      if (ev.type === "pointercancel") {
        if (kind === "rpending" || (kind === "span_select" && (ev.button === 2 || dragButton === 2))) {
          suppressNextContextMenu();
        }
        if (kind === "left" || kind === "right") {
          this.leftDelta = this._dragOrigLeft ?? this.leftDelta;
          this.rightDelta = this._dragOrigRight ?? this.rightDelta;
          this._hoverHandle = null;
          this.callbacks.onBoundaryPreview?.(this.leftDelta, this.rightDelta);
          this._emitTimeUpdate();
        } else if (kind === "span_select" || kind === "select") {
          this._dragStartX = 0;
          this._dragStartY = 0;
          this._dragStartSec = 0;
          this._dragCurrentSec = 0;
        }
        this.render();
        return;
      }

      if (kind === "rpending") {
        suppressNextContextMenu();
        const { x, y } = this._clientToLocal(ev);
        const hitNb = this._hitNeighbor(x, y);
        if (hitNb) {
          this.callbacks.onNeighborContextMenu?.(hitNb, { clientX: ev.clientX, clientY: ev.clientY });
        } else if (this.spanSelect) {
          this.clearSpanSelect(true);
        }
        return;
      }

      if (kind === "span_select") {
        if (ev.button === 2 || dragButton === 2) {
          suppressNextContextMenu();
        }
        const vStart = this.viewStart();
        const vEnd = this.viewEnd();
        const rawA = Math.min(this._dragStartSec, this._dragCurrentSec);
        const rawB = Math.max(this._dragStartSec, this._dragCurrentSec);
        const sA = Math.max(vStart, Math.min(vEnd, rawA));
        const sB = Math.max(vStart, Math.min(vEnd, rawB));
        if (sB - sA >= 0.05) {
          this.spanSelect = [Number(sA.toFixed(4)), Number(sB.toFixed(4))];
          this.callbacks.onSpanSelectChange?.(this.spanSelect);
          this.playRange(sA, sB);
        }
        this.render();
        return;
      }

      if (kind === "left" || kind === "right") {
        const changed =
          Math.abs(this.leftDelta - (this._dragOrigLeft ?? this.leftDelta)) > 1e-4 ||
          Math.abs(this.rightDelta - (this._dragOrigRight ?? this.rightDelta)) > 1e-4;
        if (
          changed &&
          this.intervals.length > 0 &&
          !hasValidKeepSegment(this.duration, this.intervals, this.effectiveStart(), this.effectiveEnd())
        ) {
          this.leftDelta = this._dragOrigLeft ?? this.leftDelta;
          this.rightDelta = this._dragOrigRight ?? this.rightDelta;
          this.callbacks.onBoundaryPreview?.(this.leftDelta, this.rightDelta);
          this._emitTimeUpdate();
          this.render();
          this.callbacks.onError?.("边界调整后与混入区间重叠，剩余有效保留段不足 0.35 秒");
          return;
        }
        this.render();
        if (changed) {
          this.callbacks.onBoundaryChange?.(this.leftDelta, this.rightDelta);
          this.play(this.effectiveStart(), false, { previewToEdge: false });
        }
        return;
      }

      if (kind === "pending" || kind === "lpending_span") {
        const clickedRel = this._dragStartSec;
        const effStart = this.effectiveStart();
        const effEnd = this.effectiveEnd();
        const inActive = clickedRel >= effStart && clickedRel <= effEnd;

        if (inActive) {
          const targetSec = Math.max(effStart, Math.min(Math.max(effStart, effEnd - 0.05), clickedRel));
          this._playheadSec = targetSec;
          this.render();
          this.callbacks.onSeek?.(targetSec);
          this.play(targetSec, false, { previewToEdge: false });
        } else {
          // Clicked inside dimmed surrounding context — audition up to the right edge of the window
          const vStart = this.viewStart();
          const vEnd = this.viewEnd();
          const targetSec = Math.max(vStart, Math.min(Math.max(vStart, vEnd - 0.05), clickedRel));
          this._playheadSec = targetSec;
          this.render();
          this.callbacks.onSeek?.(targetSec);
          this.play(targetSec, false, { previewToEdge: true });
        }
        return;
      }

      if (kind === "select") {
        const rawA = Math.min(this._dragStartSec, this._dragCurrentSec);
        const rawB = Math.max(this._dragStartSec, this._dragCurrentSec);
        const a = Math.max(0, Math.min(this.duration, rawA));
        const b = Math.max(0, Math.min(this.duration, rawB));
        if (b - a >= _MIN_DRAG_INTERVAL_SEC) {
          const next = mergeIntervals([...this.intervals, [a, b]], this.duration);
          if (!hasValidKeepSegment(this.duration, next, this.effectiveStart(), this.effectiveEnd())) {
            this.callbacks.onError?.("保留段不足 0.35 秒或污染区间覆盖了整句，请改选 [2] 整句非目标");
          } else {
            this.intervals = next;
            this.callbacks.onIntervalsChange?.(next);
          }
        }
        this.render();
      }
    };

    this.canvas.addEventListener("pointerup", finishDrag);
    this.canvas.addEventListener("pointercancel", finishDrag);
    this.canvas.addEventListener("lostpointercapture", (ev) => {
      if (this._dragKind && this._dragPointerId !== null && ev.pointerId === this._dragPointerId) {
        this.cancelDrag({ restoreBoundary: true });
      }
    });
    this.canvas.addEventListener("pointerleave", () => {
      this._hoverX = -1;
      if (this.canvas.title) this.canvas.title = "";
      let needRender = false;
      if (this._hoverHandle) {
        this._hoverHandle = null;
        needRender = true;
      }
      if (this._clearNeighborHover(true)) {
        needRender = true;
      }
      if (needRender) {
        this.render();
      }
    });

    this._onWindowBlur = () => {
      if (this._dragKind) {
        this.cancelDrag({ restoreBoundary: true });
      }
    };
    window.addEventListener("blur", this._onWindowBlur);
  }

  cancelDrag({ restoreBoundary = true } = {}) {
    this._dragSeq += 1;
    const kind = this._dragKind;
    const pointerId = this._dragPointerId;
    this._dragKind = null;
    this._dragButton = -1;
    this._dragPointerId = null;
    this._activeDragSeq = -1;
    this._activeDragLoadSeq = -1;
    this._dragStartX = 0;
    this._dragStartY = 0;
    this._dragStartSec = 0;
    this._dragCurrentSec = 0;
    if (pointerId !== null) {
      try {
        if (this.canvas.hasPointerCapture(pointerId)) {
          this.canvas.releasePointerCapture(pointerId);
        }
      } catch {
        // ignore
      }
    }
    if (restoreBoundary && (kind === "left" || kind === "right")) {
      this.leftDelta = this._dragOrigLeft ?? this.leftDelta;
      this.rightDelta = this._dragOrigRight ?? this.rightDelta;
      this._hoverHandle = null;
      this.callbacks.onBoundaryPreview?.(this.leftDelta, this.rightDelta);
      this._emitTimeUpdate();
    } else if (kind) {
      this._hoverHandle = null;
    }
    if (kind) {
      this.render();
    }
  }

  setInteractionLocked(locked) {
    this._interactionLocked = Boolean(locked);
    if (this._interactionLocked && this._dragKind) {
      this.cancelDrag({ restoreBoundary: true });
    }
  }

  setNeighbors(neighbors) {
    const clean = [];
    for (const item of Array.isArray(neighbors) ? neighbors : []) {
      if (!item || typeof item !== "object") continue;
      const s = Number(item.start);
      const e = Number(item.end);
      if (!Number.isFinite(s) || !Number.isFinite(e) || e <= s) continue;
      clean.push({
        ordinal: item.ordinal,
        segIdx: item.segIdx,
        start: s,
        end: e,
        isAdjusted: Boolean(item.isAdjusted),
        speaker_label: item.speaker_label || "",
        isSameSpeaker: Boolean(item.isSameSpeaker),
        text: String(item.text || ""),
        duration: Number(item.duration || 0),
      });
    }
    this.neighbors = clean;
    if (
      this._hoveredNeighborOrd !== null &&
      !clean.some((n) => n.ordinal === this._hoveredNeighborOrd)
    ) {
      this._hoveredNeighborOrd = null;
    }
    this.render();
  }

  setMarkMode(enabled) {
    this.markMode = Boolean(enabled);
    if (this.markMode && this.spanMode) {
      this.spanMode = false;
      this.canvas.classList.remove("mode-span");
    }
    this.canvas.classList.toggle("mode-mark", this.markMode);
    if (this.markMode && this._hoverHandle) {
      this._hoverHandle = null;
      this.render();
    }
    this.canvas.style.cursor = this.markMode || this.spanMode ? "crosshair" : "pointer";
  }

  setSpanMode(enabled) {
    this.spanMode = Boolean(enabled);
    if (this.spanMode && this.markMode) {
      this.markMode = false;
      this.canvas.classList.remove("mode-mark");
    }
    this.canvas.classList.toggle("mode-span", this.spanMode);
    if (this.spanMode && this._hoverHandle) {
      this._hoverHandle = null;
      this.render();
    }
    this.canvas.style.cursor = this.markMode || this.spanMode ? "crosshair" : "pointer";
  }

  clearSpanSelect(notify = true) {
    this.spanSelect = null;
    this.render();
    if (notify) {
      this.callbacks.onSpanSelectChange?.(null);
    }
  }

  _releaseActivePrefetchedObjectUrl() {
    const prev = this._activePrefetchedObjectUrl;
    if (!prev) return;
    this._activePrefetchedObjectUrl = "";
    this.callbacks.releasePrefetchedMediaUrl?.(prev);
  }

  invalidateCache(filePath = "") {
    if (!filePath) {
      _PEAKS_CACHE.clear();
      this._logicalAudioUrl = "";
      return;
    }
    for (const key of [..._PEAKS_CACHE.keys()]) {
      if (key.includes(filePath)) {
        _PEAKS_CACHE.delete(key);
      }
    }
    if (filePath === this.path || (this.context?.stem_path && filePath === this.context.stem_path)) {
      this._logicalAudioUrl = "";
    }
  }

  setSpeed(rate) {
    this.speed = Math.max(0.5, Math.min(2.0, Number(rate) || 1.0));
    this.audio.playbackRate = this.speed;
  }

  setBoundaryDeltas(leftDelta, rightDelta) {
    if (this._dragKind === "left" || this._dragKind === "right") {
      this.cancelDrag({ restoreBoundary: false });
    }
    this.leftDelta = Number(leftDelta) || 0;
    this.rightDelta = Number(rightDelta) || 0;
    if (!this._playing) {
      const s = this.effectiveStart();
      const e = this.effectiveEnd();
      if (this._playheadSec < s || this._playheadSec > e) {
        this._playheadSec = s;
      }
    }
    this._emitTimeUpdate();
    this.render();
  }

  setIntervals(intervals) {
    if (this._dragKind === "select") {
      this.cancelDrag({ restoreBoundary: false });
    }
    this.intervals = mergeIntervals(intervals, this.duration || Infinity);
    this.render();
  }

  async load({
    path,
    durationHint = 0,
    context = null,
    contextPad = 0,
    leftDelta = 0,
    rightDelta = 0,
    intervals = [],
    autoPlay = false,
  }) {
    const seq = ++this._loadSeq;
    this.cancelDrag({ restoreBoundary: false });
    this.stop();
    this._hoveredNeighborOrd = null;
    if (this.canvas.title) this.canvas.title = "";
    this.spanSelect = null;
    this.callbacks.onSpanSelectChange?.(null);

    this.path = path || "";
    this.context = context && typeof context === "object" ? context : null;
    this.maxPad =
      this.context && Number.isFinite(Number(this.context.max_pad))
        ? Math.max(0, Number(this.context.max_pad))
        : _DEFAULT_MAX_PAD;

    const requestedPad = Math.max(0, Math.min(this.maxPad, Number(contextPad) || 0));
    const useContext = Boolean(
      this.context &&
        this.context.available &&
        this.context.stem_path &&
        requestedPad > 1e-4 &&
        typeof this.callbacks.getMediaSliceUrl === "function"
    );

    let winStart = 0;
    let winEnd = 0;

    if (useContext) {
      const cStart = Math.max(0, Number(this.context.core_start) || 0);
      const hintDur = Math.max(0, Number(durationHint) || 0);
      const rawEnd = Number(this.context.core_end);
      const cEnd = Number.isFinite(rawEnd) && rawEnd > cStart ? rawEnd : cStart + hintDur;
      const stemDur = Math.max(cEnd, Number(this.context.stem_duration) || cEnd);
      const coreDur = Math.max(0, Number((cEnd - cStart).toFixed(4)));
      const maxPadBudget = _MAX_SLICE_SEC - coreDur;

      let padLeft = Math.min(requestedPad, cStart);
      let padRight = Math.min(requestedPad, Math.max(0, stemDur - cEnd));
      if (maxPadBudget <= 1e-4) {
        padLeft = 0;
        padRight = 0;
      } else if (padLeft + padRight > maxPadBudget) {
        const half = maxPadBudget / 2;
        if (padLeft <= half) {
          padRight = Math.max(0, maxPadBudget - padLeft);
        } else if (padRight <= half) {
          padLeft = Math.max(0, maxPadBudget - padRight);
        } else {
          padLeft = half;
          padRight = maxPadBudget - half;
        }
      }
      padLeft = Math.floor(Math.max(0, padLeft) * 10000) / 10000;
      padRight = Math.floor(Math.max(0, padRight) * 10000) / 10000;

      winStart = Number(Math.max(0, cStart - padLeft).toFixed(4));
      winEnd = Number(Math.min(stemDur, cEnd + padRight).toFixed(4));
      if (winEnd - winStart > _MAX_SLICE_SEC) {
        winEnd = Number((winStart + _MAX_SLICE_SEC).toFixed(4));
        padLeft = Math.max(0, Number((cStart - winStart).toFixed(4)));
        padRight = Math.max(0, Number((winEnd - cEnd).toFixed(4)));
      }

      if (
        winEnd > winStart &&
        winEnd - winStart <= _MAX_SLICE_SEC &&
        (padLeft > 1e-4 || padRight > 1e-4)
      ) {
        this.contextActive = true;
        this.coreStart = cStart;
        this.coreEnd = cEnd;
        this.stemDuration = stemDur;
        this.duration = coreDur;
        this.effPadLeft = padLeft;
        this.effPadRight = padRight;
      } else {
        this.contextActive = false;
        this.coreStart = 0;
        this.coreEnd = 0;
        this.stemDuration = 0;
        this.effPadLeft = 0;
        this.effPadRight = 0;
        this.duration = Math.max(0, Number(durationHint) || coreDur);
      }
    } else {
      this.contextActive = false;
      this.coreStart = 0;
      this.coreEnd = 0;
      this.stemDuration = 0;
      this.effPadLeft = 0;
      this.effPadRight = 0;
      this.duration = Math.max(0, Number(durationHint) || 0);
    }

    this.leftDelta = Number(leftDelta) || 0;
    this.rightDelta = Number(rightDelta) || 0;
    this.intervals = mergeIntervals(intervals, this.duration || Infinity);
    this._playheadSec = this.effectiveStart();
    this.peaks = [];

    if (!this.path && !this.contextActive) {
      this._logicalAudioUrl = "";
      this.audio.removeAttribute("src");
      this.audio.load();
      this._releaseActivePrefetchedObjectUrl();
      this._setLoading(false);
      this._emitTimeUpdate();
      this.callbacks.onMetaLoaded?.({ duration: 0, sampleRate: 0, channels: 0 });
      this.render();
      return;
    }

    // Bind audio source immediately so playback can start cleanly without waiting for peaks
    const logicalUrl = this.contextActive
      ? this.callbacks.getMediaSliceUrl(this.context.stem_path, winStart, winEnd)
      : this.callbacks.getMediaUrl(this.path);
    const sameLogicalAudio = Boolean(
      logicalUrl && this._logicalAudioUrl === logicalUrl && this.audio.src && !this.audio.error
    );
    if (!sameLogicalAudio) {
      const resolvedUrl =
        typeof this.callbacks.resolvePrefetchedMediaUrl === "function"
          ? this.callbacks.resolvePrefetchedMediaUrl(logicalUrl) || logicalUrl
          : logicalUrl;
      const nextPrefetchedObjectUrl = resolvedUrl !== logicalUrl ? resolvedUrl : "";
      if (nextPrefetchedObjectUrl) {
        this.callbacks.retainPrefetchedMediaUrl?.(nextPrefetchedObjectUrl);
      }
      const prevPrefetchedObjectUrl = this._activePrefetchedObjectUrl;
      this._logicalAudioUrl = logicalUrl || "";
      this._activePrefetchedObjectUrl = nextPrefetchedObjectUrl;
      this.audio.src = resolvedUrl;
      this.audio.playbackRate = this.speed;
      this.audio.load();
      if (prevPrefetchedObjectUrl) {
        this.callbacks.releasePrefetchedMediaUrl?.(prevPrefetchedObjectUrl);
      }
    } else {
      this.audio.playbackRate = this.speed;
    }
    this._emitTimeUpdate();

    const cacheKey = this.contextActive
      ? `slice::${this.context.stem_path}::${winStart.toFixed(4)}::${winEnd.toFixed(4)}::520`
      : `clip::${this.path}::520`;

    const applyPeaksData = (data) => {
      this.peaks = Array.isArray(data.peaks) ? data.peaks : [];
      if (this.contextActive) {
        if (
          data.start != null &&
          data.end != null &&
          Number.isFinite(Number(data.start)) &&
          Number.isFinite(Number(data.end))
        ) {
          const actStart = Number(data.start);
          const actEnd = Number(data.end);
          if (actEnd > actStart) {
            this.effPadLeft = Number(Math.max(0, this.coreStart - actStart).toFixed(4));
            this.effPadRight = Number(Math.max(0, actEnd - this.coreEnd).toFixed(4));
          }
        }
      } else if (data.duration > 0) {
        this.duration = data.duration;
      }
      this.sampleRate = data.sample_rate || 0;
      this.channels = data.channels || 0;
      this.intervals = mergeIntervals(this.intervals, this.duration || Infinity);
      if (!this._playing) {
        this._playheadSec = this.effectiveStart();
      }
    };

    if (_PEAKS_CACHE.has(cacheKey)) {
      applyPeaksData(_PEAKS_CACHE.get(cacheKey));
      this._setLoading(false);
      this.render();
      this._emitTimeUpdate();
      this.callbacks.onMetaLoaded?.({ duration: this.duration, sampleRate: this.sampleRate, channels: this.channels });
      if (autoPlay) this.play(this.effectiveStart(), false, { previewToEdge: false });
      return;
    }

    this._setLoading(true);
    this.render();
    if (autoPlay) {
      this.play(this.effectiveStart(), false, { previewToEdge: false });
    }

    try {
      const data = this.contextActive
        ? await this.callbacks.fetchPeaks(this.context.stem_path, 520, winStart, winEnd)
        : await this.callbacks.fetchPeaks(this.path, 520);
      if (seq !== this._loadSeq) return;
      _cacheSet(cacheKey, data);
      applyPeaksData(data);
      this._setLoading(false);
      this.render();
      this._emitTimeUpdate();
      this.callbacks.onMetaLoaded?.({ duration: this.duration, sampleRate: this.sampleRate, channels: this.channels });
    } catch (err) {
      if (seq !== this._loadSeq) return;
      this._setLoading(false);
      this.render();
      this.callbacks.onError?.(`波形加载失败：${err.message}`);
    }
  }

  _setLoading(flag) {
    this._loading = flag;
    if (this.loadingEl) {
      this.loadingEl.classList.toggle("is-hidden", !flag);
    }
  }

  _cancelPendingPlay() {
    if (this._pendingMetaPlay) {
      this.audio.removeEventListener("loadedmetadata", this._pendingMetaPlay);
      this._pendingMetaPlay = null;
    }
  }

  _nextAllowedTime(t) {
    if (!this._keepOnly || !this.intervals.length) return t;
    const endLimit = this.effectiveEnd();
    let cur = t;
    for (const [a, b] of this.intervals) {
      if (cur >= a - 0.015 && cur < b) {
        cur = b + 0.005;
      }
    }
    const jumped = cur > t;
    return jumped ? (cur >= endLimit - 0.02 ? null : cur) : (cur >= endLimit - 1e-6 ? null : cur);
  }

  play(startSec = null, keepOnly = false, { previewToEdge = false, rangeStopSec = null } = {}) {
    if (!this.path && !this.contextActive) return;
    this._cancelPendingPlay();
    this._previewContext = Boolean(previewToEdge);
    this._rangeStopSec = rangeStopSec !== null && Number.isFinite(Number(rangeStopSec)) ? Number(rangeStopSec) : null;
    this._keepOnly = Boolean(!this._previewContext && keepOnly && this.intervals.length > 0);

    let target = startSec !== null ? Number(startSec) : this.effectiveStart();
    if (this._keepOnly) {
      target = this._nextAllowedTime(target);
      if (target === null) {
        this._keepOnly = false;
        this.callbacks.onError?.("当前没有可播放的保留段");
        return;
      }
    }

    const minRel = this._previewContext ? this.viewStart() : this.effectiveStart();
    const maxRel = this._previewContext ? this.viewEnd() : this.effectiveEnd();
    this._playheadSec = Math.max(minRel, Math.min(maxRel, target));
    this._emitTimeUpdate();
    this.render();

    const audioTarget = this._relToAudio(this._playheadSec);
    const seq = this._loadSeq;
    const startPlayback = () => {
      if (seq !== this._loadSeq) return;
      try {
        this.audio.currentTime = audioTarget;
      } catch {
        // Ignore transient seek errors
      }
      this.audio.playbackRate = this.speed;
      this.audio.play().catch(() => {});
    };

    if (this.audio.readyState >= 1) {
      startPlayback();
    } else {
      const onReady = () => {
        this._pendingMetaPlay = null;
        startPlayback();
      };
      this._pendingMetaPlay = onReady;
      this.audio.addEventListener("loadedmetadata", onReady, { once: true });
    }
  }

  playKeepOnly() {
    if (!this.intervals.length) {
      this.play(this.effectiveStart(), false, { previewToEdge: false });
      return;
    }
    this.play(this.effectiveStart(), true, { previewToEdge: false });
  }

  playRange(relStart, relEnd) {
    if (this.duration <= 0 || (!this.path && !this.contextActive)) return;
    const vStart = this.viewStart();
    const vEnd = this.viewEnd();
    if (vEnd <= vStart) return;
    let rawS = Number(relStart);
    let rawE = Number(relEnd);
    if (!Number.isFinite(rawS) || !Number.isFinite(rawE)) return;
    if (rawS > rawE) [rawS, rawE] = [rawE, rawS];
    const s = Math.max(vStart, Math.min(vEnd - 0.03, rawS));
    const e = Math.max(s + 0.03, Math.min(vEnd, rawE));
    this.play(s, false, { previewToEdge: true, rangeStopSec: e });
  }

  pause() {
    this._cancelPendingPlay();
    this._rangeStopSec = null;
    if (this._playing && !this.audio.seeking && this.audio.readyState >= 1) {
      const curRel = this._audioToRel(this.audio.currentTime || 0);
      this._playheadSec = Math.max(this.viewStart(), Math.min(this.viewEnd(), curRel));
      this._emitTimeUpdate();
    }
    this.audio.pause();
  }

  stop() {
    this._cancelPendingPlay();
    this._keepOnly = false;
    this._previewContext = false;
    this._rangeStopSec = null;
    this.audio.pause();
    this._stopRaf();
    this._playing = false;
    this._playheadSec = this.effectiveStart();
    this.callbacks.onPlayStateChange?.(false, false);
    this.render();
  }

  togglePlay() {
    if (this._playing) {
      this.pause();
    } else {
      const startLimit = this.effectiveStart();
      const endLimit = this.effectiveEnd();
      const resumeAt =
        this._playheadSec >= startLimit && this._playheadSec < endLimit - 0.08
          ? this._playheadSec
          : startLimit;
      this.play(resumeAt, false, { previewToEdge: false });
    }
  }

  replay() {
    if (this.intervals.length > 0) {
      this.playKeepOnly();
    } else {
      this.play(this.effectiveStart(), false, { previewToEdge: false });
    }
  }

  isPlaying() {
    return this._playing;
  }

  _startRaf() {
    this._stopRaf();
    const tick = () => {
      this._rafId = 0;
      if (!this._playing || this.audio.ended) return;
      if (this.audio.seeking) {
        this._rafId = window.requestAnimationFrame(tick);
        return;
      }
      const curRel = this._audioToRel(this.audio.currentTime || 0);
      const vStart = this.viewStart();
      const vEnd = this.viewEnd();
      const hasRangeStop = Number.isFinite(this._rangeStopSec);
      const stopLimit = hasRangeStop
        ? this._rangeStopSec
        : this._previewContext
        ? vEnd
        : this.effectiveEnd();
      const playingToMediaEnd = !hasRangeStop && Math.abs(stopLimit - vEnd) <= 1e-4;

      if (this.duration > 0 && !playingToMediaEnd && curRel >= stopLimit - 1e-6) {
        this.audio.pause();
        this._keepOnly = false;
        this._previewContext = false;
        this._rangeStopSec = null;
        this._playheadSec = hasRangeStop
          ? Math.max(vStart, Math.min(vEnd, stopLimit))
          : this.effectiveStart();
        this._emitTimeUpdate();
        this.render();
        return;
      }

      if (this._keepOnly && this.intervals.length && !(playingToMediaEnd && curRel >= stopLimit - 1e-6)) {
        const jumped = this._nextAllowedTime(curRel);
        if (jumped === null) {
          this.audio.pause();
          this._keepOnly = false;
          this._previewContext = false;
          this._rangeStopSec = null;
          this._playheadSec = this.effectiveStart();
          this._emitTimeUpdate();
          this.render();
          return;
        }
        if (Math.abs(jumped - curRel) > 0.02) {
          this.audio.currentTime = this._relToAudio(jumped);
          this._playheadSec = Math.max(vStart, Math.min(vEnd, jumped));
        } else {
          this._playheadSec = Math.max(vStart, Math.min(vEnd, curRel));
        }
      } else {
        this._playheadSec = Math.max(vStart, Math.min(vEnd, curRel));
      }

      this._emitTimeUpdate();
      this.render();
      this._rafId = window.requestAnimationFrame(tick);
    };
    this._rafId = window.requestAnimationFrame(tick);
  }

  _stopRaf() {
    if (this._rafId) {
      window.cancelAnimationFrame(this._rafId);
      this._rafId = 0;
    }
  }

  _fillStrokeRoundRect(ctx, x, y, w, h, r, fill, stroke) {
    ctx.beginPath();
    if (typeof ctx.roundRect === "function") {
      ctx.roundRect(x, y, w, h, r);
    } else {
      ctx.rect(x, y, w, h);
    }
    if (fill) {
      ctx.fillStyle = fill;
      ctx.fill();
    }
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.stroke();
    }
  }

  render() {
    const ctx = this.ctx;
    if (!ctx) return;
    const W = this._width;
    const H = this._height;
    const waveH = Math.max(40, H - _RULER_H);
    const midY = waveH / 2;

    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    ctx.setTransform(this._dpr, 0, 0, this._dpr, 0, 0);

    // Cached theme & dynamic appearance palette (refreshed immediately on ve:appearance-changed)
    const pal = this._colors || this._refreshColors();
    const cInset = pal.inset;
    const cGrid = pal.grid;
    const cAxis = pal.axis;
    const cBarIdle = pal.barIdle;
    const cBarDim = pal.barDim;
    const cBarPlayed = pal.barPlayed;
    const cAccent = pal.accent;
    const cAccentRgb = pal.accentRgb;
    const cContextZone = pal.contextZone;
    const cOrigLine = pal.origLine;
    const cOrigLabelBg = pal.origLabelBg;
    const cOrigLabelText = pal.origLabelText;
    const cTooltipBg = pal.tooltipBg;
    const cTooltipText = pal.tooltipText;
    const cPartFill = pal.partFill;
    const cPartStroke = pal.partStroke;
    const cRulerBg = pal.rulerBg;
    const cRulerText = pal.rulerText;

    const effStart = this.effectiveStart();
    const effEnd = this.effectiveEnd();
    const lx = this._secToX(effStart);
    const rx = this._secToX(effEnd);
    const px = this._secToX(this._playheadSec);
    const span = this.viewSpan();
    const vStart = this.viewStart();
    const vEnd = this.viewEnd();

    // 1. Background fill (when custom bg is active, parent .waveform-shell supplies the exact single-pass frosted inset opacity)
    if (!pal.hasCustomBg) {
      ctx.fillStyle = cInset;
      ctx.fillRect(0, 0, W, H);
    }

    // 2. Shaded dark context zones outside active [lx, rx] (drawn behind dimmed bars so speech envelopes stay readable)
    if (this.duration > 0) {
      if (lx > 1) {
        ctx.fillStyle = cContextZone;
        ctx.fillRect(0, 0, lx, waveH);
      }
      if (rx < W - 1) {
        ctx.fillStyle = cContextZone;
        ctx.fillRect(rx, 0, W - rx, waveH);
      }
      // Subtle top active-region accent rail
      if (rx - lx > 2) {
        ctx.fillStyle = `rgba(${cAccentRgb}, 0.26)`;
        ctx.fillRect(lx, 0, rx - lx, 2);
      }
    }

    // 2.5 Already-extracted neighbor segments on the same master stem (soft translucent fill below bars)
    const visibleNeighbors = [];
    if (this.duration > 0 && this.neighbors.length > 0 && span > 0) {
      for (const n of this.neighbors) {
        if (n.end <= vStart + 1e-4 || n.start >= vEnd - 1e-4) continue;
        const x1 = this._secToX(Math.max(vStart, n.start));
        const x2 = this._secToX(Math.min(vEnd, n.end));
        const bw = x2 - x1;
        if (bw < 1) continue;
        const isHovered = this._hoveredNeighborOrd !== null && n.ordinal === this._hoveredNeighborOrd;
        const fill = n.isSameSpeaker
          ? isHovered
            ? pal.nbSameHoverFill
            : pal.nbSameFill
          : isHovered
          ? pal.nbOtherHoverFill
          : pal.nbOtherFill;
        ctx.fillStyle = fill;
        ctx.fillRect(x1, 0, bw, waveH);
        visibleNeighbors.push({ n, x1, x2, bw, isHovered });
      }
    }

    // 3. Time grid + Ruler
    ctx.fillStyle = cRulerBg;
    ctx.fillRect(0, waveH, W, _RULER_H);
    ctx.strokeStyle = cAxis;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, waveH + 0.5);
    ctx.lineTo(W, waveH + 0.5);
    ctx.stroke();

    // Horizontal quarter-amplitude guides & center line
    ctx.strokeStyle = cGrid;
    for (const frac of [0.25, 0.75]) {
      const y = Math.round(waveH * frac) + 0.5;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(W, y);
      ctx.stroke();
    }
    ctx.strokeStyle = cAxis;
    ctx.beginPath();
    ctx.moveTo(0, Math.round(midY) + 0.5);
    ctx.lineTo(W, Math.round(midY) + 0.5);
    ctx.stroke();

    if (span > 0) {
      const candidates = [0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30];
      const step = candidates.find((s) => (s / span) * W >= 58) || 30;
      const firstTick = Math.ceil((vStart - 1e-6) / step) * step;
      ctx.font = '500 10px "Cascadia Code", "JetBrains Mono", Consolas, monospace';
      ctx.textBaseline = "middle";
      for (let t = firstTick; t <= vEnd + 1e-4; t += step) {
        const cleanT = Math.abs(t) < 1e-4 ? 0 : t;
        const x = Math.round(this._secToX(cleanT)) + 0.5;
        ctx.strokeStyle = cGrid;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, waveH);
        ctx.stroke();

        ctx.strokeStyle = cAxis;
        ctx.beginPath();
        ctx.moveTo(x, waveH);
        ctx.lineTo(x, waveH + 5);
        ctx.stroke();

        ctx.fillStyle = cRulerText;
        let label;
        if (step < 1) {
          label = `${cleanT.toFixed(2)}s`;
        } else if (step >= 5 && Math.abs(cleanT - Math.round(cleanT)) < 1e-4) {
          label = `${Math.round(cleanT)}s`;
        } else {
          label = `${cleanT.toFixed(1)}s`;
        }
        const labelX = Math.min(W - 40, Math.max(4, x + 3));
        ctx.fillText(label, labelX, waveH + _RULER_H / 2 + 1);
      }
    }

    // 4. Mirrored amplitude bars (dimmed slate-blue in context zones, bright crisp studio bars inside [lx, rx])
    if (this.peaks.length > 0) {
      const count = this.peaks.length;
      const barPitch = W / count;
      const barW = Math.max(1, barPitch - (barPitch >= 3 ? 1 : 0.35));
      const maxAmp = waveH * 0.44;
      const showPlayed = this._playing || this._playheadSec > effStart + 0.01;

      for (let i = 0; i < count; i++) {
        const amp = Math.max(0, Math.min(1, Number(this.peaks[i]) || 0));
        const x = i * barPitch;
        const cx = x + barW * 0.5;
        const barH = Math.max(2, amp * maxAmp * 2);
        const y = midY - barH / 2;

        const outOfBounds = cx < lx || cx > rx;
        if (outOfBounds) {
          ctx.fillStyle = cBarDim;
        } else if (cx <= px && showPlayed) {
          ctx.fillStyle = cBarPlayed;
        } else {
          ctx.fillStyle = cBarIdle;
        }
        ctx.fillRect(x, y, barW, barH);
      }
    }

    // 4.5 Neighbor top indicator strips, hover border emphasis & compact #ordinal badge (never floating text)
    const hasBoundaryAdjust = Math.abs(this.leftDelta) > 1e-4 || Math.abs(this.rightDelta) > 1e-4;
    const showOrigRefs = this.duration > 0 && (this.effPadLeft > 1e-4 || this.effPadRight > 1e-4 || hasBoundaryAdjust);
    if (visibleNeighbors.length > 0) {
      const origLxRef = Math.round(this._secToX(0)) + 0.5;
      const origRxRef = Math.round(this._secToX(this.duration)) + 0.5;
      const origTagW = 28;
      const tightGap = origRxRef - origLxRef < origTagW * 2 + 12;
      const origStartTagX = Math.max(3, Math.min(W - origTagW - 3, tightGap ? origLxRef - origTagW - 3 : origLxRef + 3));
      const origEndTagX = Math.max(3, Math.min(W - origTagW - 3, tightGap ? origRxRef + 3 : origRxRef - origTagW - 3));
      const startBox = [origStartTagX - 2, origStartTagX + origTagW + 2];
      const endBox = [origEndTagX - 2, origEndTagX + origTagW + 2];
      const overlapsOrig = (a, b) =>
        showOrigRefs && ((a < startBox[1] && b > startBox[0]) || (a < endBox[1] && b > endBox[0]));

      ctx.save();
      for (const { n, x1, x2, bw, isHovered } of visibleNeighbors) {
        const stroke = n.isSameSpeaker
          ? isHovered
            ? pal.nbSameHoverStroke
            : pal.nbSameStroke
          : isHovered
          ? pal.nbOtherHoverStroke
          : pal.nbOtherStroke;
        const badgeBg = n.isSameSpeaker ? pal.nbSameBadgeBg : pal.nbOtherBadgeBg;
        const badgeText = n.isSameSpeaker ? pal.nbSameBadgeText : pal.nbOtherBadgeText;

        // Top 2px indicator strip (3px on hover)
        ctx.fillStyle = stroke;
        ctx.fillRect(x1, 0, bw, isHovered ? 3 : 2);

        // Edge lines (crisp bright outline on hover, subtle boundary guides when idle)
        ctx.strokeStyle = stroke;
        ctx.lineWidth = isHovered ? 1.5 : 1;
        if (!isHovered) {
          ctx.globalAlpha = 0.45;
        }
        ctx.beginPath();
        ctx.moveTo(Math.round(x1) + 0.5, 0);
        ctx.lineTo(Math.round(x1) + 0.5, waveH);
        ctx.moveTo(Math.round(x2) - 0.5, 0);
        ctx.lineTo(Math.round(x2) - 0.5, waveH);
        if (isHovered) {
          ctx.moveTo(x1, waveH - 0.75);
          ctx.lineTo(x2, waveH - 0.75);
        }
        ctx.stroke();
        ctx.globalAlpha = 1;

        // Small #002 ordinal badge in top corner when band width >= 32px
        if (bw >= 32) {
          const tag = `#${String(n.ordinal).padStart(3, "0")}`;
          ctx.font = '600 9.5px "Cascadia Code", "JetBrains Mono", Consolas, monospace';
          const pillW = Math.ceil(ctx.measureText(tag).width) + 8;
          const pillH = 14;
          if (bw >= pillW + 4) {
            const pillY = 4;
            const minPillX = Math.max(2, x1 + 2);
            const maxPillX = Math.min(W - pillW - 2, x2 - pillW - 2);
            let pillX = Math.max(minPillX, Math.min(maxPillX, Math.max(2, x1) + 3));
            if (overlapsOrig(pillX, pillX + pillW)) {
              const altX = Math.min(W - 2, x2) - pillW - 3;
              if (altX >= Math.max(2, x1) + 2 && !overlapsOrig(altX, altX + pillW)) {
                pillX = altX;
              }
            }
            pillX = Math.max(minPillX, Math.min(maxPillX, pillX));
            ctx.lineWidth = isHovered ? 1.2 : 1;
            this._fillStrokeRoundRect(ctx, pillX, pillY, pillW, pillH, 3, badgeBg, stroke);
            ctx.fillStyle = badgeText;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(tag, pillX + pillW / 2, pillY + pillH / 2 + 0.5);
            ctx.textAlign = "start";
          }
        }
      }
      ctx.restore();
    }

    // 5. Crimson contamination intervals + close badges (relative to original clip [0, duration])
    this._intervalCloseBoxes = [];
    for (let idx = 0; idx < this.intervals.length; idx++) {
      const [a, b] = this.intervals[idx];
      const x1 = this._secToX(a);
      const x2 = this._secToX(b);
      const bw = Math.max(2, x2 - x1);

      ctx.fillStyle = cPartFill;
      ctx.fillRect(x1, 0, bw, waveH);

      // Top solid crimson bar + edge lines
      ctx.fillStyle = cPartStroke;
      ctx.fillRect(x1, 0, bw, 3);
      ctx.strokeStyle = cPartStroke;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x1 + 0.5, 0);
      ctx.lineTo(x1 + 0.5, waveH);
      ctx.moveTo(x2 - 0.5, 0);
      ctx.lineTo(x2 - 0.5, waveH);
      ctx.stroke();

      // Interactive × badge when wide enough
      if (bw >= 18) {
        const boxSize = 15;
        const bx = Math.min(x2 - boxSize - 3, Math.max(x1 + 3, x2 - boxSize - 3));
        const by = 6;
        ctx.fillStyle = "rgba(18, 20, 26, 0.85)";
        ctx.fillRect(bx, by, boxSize, boxSize);
        ctx.strokeStyle = cPartStroke;
        ctx.strokeRect(bx + 0.5, by + 0.5, boxSize - 1, boxSize - 1);
        ctx.fillStyle = "#FFECEC";
        ctx.font = "bold 11px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("×", bx + boxSize / 2, by + boxSize / 2 + 0.5);
        ctx.textAlign = "start";
        this._intervalCloseBoxes.push({ index: idx, x: bx, y: by, w: boxSize, h: boxSize });
      }
    }

    // 6. Active drag-selection band preview (clamped to original clip [0, duration])
    if (this._dragKind === "select") {
      const selA = Math.max(0, Math.min(this.duration, Math.min(this._dragStartSec, this._dragCurrentSec)));
      const selB = Math.max(0, Math.min(this.duration, Math.max(this._dragStartSec, this._dragCurrentSec)));
      const x1 = this._secToX(selA);
      const x2 = this._secToX(selB);
      ctx.fillStyle = cPartFill;
      ctx.fillRect(x1, 0, Math.max(2, x2 - x1), waveH);
      ctx.strokeStyle = cPartStroke;
      ctx.setLineDash([4, 3]);
      ctx.strokeRect(x1 + 0.5, 0.5, Math.max(1, x2 - x1 - 1), waveH - 1);
      ctx.setLineDash([]);
    }

    // 7. Crisp dashed original boundary reference lines (relSec = 0 & relSec = coreDuration) with 原起 / 原止 micro-labels
    if (showOrigRefs) {
      const origLx = Math.round(this._secToX(0)) + 0.5;
      const origRx = Math.round(this._secToX(this.duration)) + 0.5;

      ctx.save();
      ctx.strokeStyle = cOrigLine;
      ctx.lineWidth = 1.25;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(origLx, 0);
      ctx.lineTo(origLx, waveH);
      ctx.moveTo(origRx, 0);
      ctx.lineTo(origRx, waveH);
      ctx.stroke();
      ctx.setLineDash([]);

      // Micro-labels 原起 / 原止 at top
      const tagW = 28;
      const tagH = 15;
      const tagY = 4;
      const tightGap = origRx - origLx < tagW * 2 + 12;

      const drawOrigTag = (label, xPos) => {
        const clampedX = Math.max(3, Math.min(W - tagW - 3, xPos));
        this._fillStrokeRoundRect(ctx, clampedX, tagY, tagW, tagH, 3, cOrigLabelBg, cOrigLine);
        ctx.fillStyle = cOrigLabelText;
        ctx.font = '600 9.5px "Segoe UI", "Microsoft YaHei UI", sans-serif';
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(label, clampedX + tagW / 2, tagY + tagH / 2 + 0.5);
        ctx.textAlign = "start";
      };

      const startTagX = tightGap ? origLx - tagW - 3 : origLx + 3;
      const endTagX = tightGap ? origRx + 3 : origRx - tagW - 3;
      drawOrigTag("原起", startTagX);
      drawOrigTag("原止", endTagX);
      ctx.restore();
    }

    // 7.5 Teal span-selection overlay (live drag preview or committed spanSelect)
    const isSpanDragging = this._dragKind === "span_select";
    const spanRange = isSpanDragging
      ? [
          Math.max(vStart, Math.min(vEnd, Math.min(this._dragStartSec, this._dragCurrentSec))),
          Math.max(vStart, Math.min(vEnd, Math.max(this._dragStartSec, this._dragCurrentSec))),
        ]
      : Array.isArray(this.spanSelect) && this.spanSelect.length >= 2
      ? [
          Math.max(vStart, Math.min(vEnd, Number(this.spanSelect[0]))),
          Math.max(vStart, Math.min(vEnd, Number(this.spanSelect[1]))),
        ]
      : null;

    if (this.duration > 0 && spanRange && spanRange[1] > spanRange[0] + 1e-4) {
      const [sa, sb] = spanRange;
      const sx1 = this._secToX(sa);
      const sx2 = this._secToX(sb);
      const sw = Math.max(2, sx2 - sx1);
      ctx.save();
      ctx.fillStyle = pal.spanFill;
      ctx.fillRect(sx1, 0, sw, waveH);

      ctx.strokeStyle = pal.spanStroke;
      ctx.lineWidth = 1.5;
      if (isSpanDragging) {
        ctx.setLineDash([5, 3]);
      }
      ctx.strokeRect(sx1 + 0.75, 0.75, Math.max(1, sw - 1.5), waveH - 1.5);
      ctx.setLineDash([]);

      const durLabel = `${(sb - sa).toFixed(2)}s`;
      ctx.font = '600 10px "Cascadia Code", "JetBrains Mono", Consolas, monospace';
      const tagW = Math.ceil(ctx.measureText(durLabel).width) + 10;
      const tagH = 16;
      const tagY = 4;
      const tagX = Math.max(3, Math.min(W - tagW - 3, sx1 + sw * 0.5 - tagW * 0.5));
      ctx.lineWidth = 1;
      this._fillStrokeRoundRect(ctx, tagX, tagY, tagW, tagH, 3, pal.spanBadgeBg, pal.spanStroke);
      ctx.fillStyle = pal.spanBadgeText;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(durLabel, tagX + tagW * 0.5, tagY + tagH * 0.5 + 0.5);
      ctx.textAlign = "start";
      ctx.restore();
    }

    // 8. Draggable Left & Right Amber Boundary Handles
    if (this.duration > 0) {
      this._drawHandle(ctx, lx, waveH, cAccent, "left", this._dragKind === "left" || this._hoverHandle === "left");
      this._drawHandle(ctx, rx, waveH, cAccent, "right", this._dragKind === "right" || this._hoverHandle === "right");
    }

    // 9. 60fps Glowing Amber Playhead Needle (supports negative relative timestamps in left context)
    const showNeedle =
      this.duration > 0 &&
      (this._playing ||
        (Math.abs(this._playheadSec - effStart) > 0.01 &&
          Math.abs(this._playheadSec - effEnd) > 0.01));
    if (showNeedle) {
      const needleX = Math.round(px) + 0.5;
      ctx.save();
      ctx.shadowColor = cAccent;
      ctx.shadowBlur = this._playing ? 8 : 3;
      ctx.strokeStyle = cAccent;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(needleX, 0);
      ctx.lineTo(needleX, waveH);
      ctx.stroke();
      ctx.restore();

      // Playhead top diamond
      ctx.fillStyle = cAccent;
      ctx.beginPath();
      ctx.moveTo(needleX, 7);
      ctx.lineTo(needleX - 4.5, 0);
      ctx.lineTo(needleX + 4.5, 0);
      ctx.closePath();
      ctx.fill();
    }

    // 10. Floating live drag readout tooltip (delta + resulting active vs original duration)
    if (this._dragKind === "left" || this._dragKind === "right") {
      let line1;
      if (this._dragKind === "left") {
        if (this.leftDelta < -1e-4) {
          line1 = `左扩 ${Math.abs(this.leftDelta).toFixed(2)}s (${this.leftDelta.toFixed(2)}s)`;
        } else if (this.leftDelta > 1e-4) {
          line1 = `左剪 ${this.leftDelta.toFixed(2)}s (+${this.leftDelta.toFixed(2)}s)`;
        } else {
          line1 = "左边界 原始 0.00s";
        }
      } else {
        if (this.rightDelta > 1e-4) {
          line1 = `右扩 ${this.rightDelta.toFixed(2)}s (+${this.rightDelta.toFixed(2)}s)`;
        } else if (this.rightDelta < -1e-4) {
          line1 = `右剪 ${Math.abs(this.rightDelta).toFixed(2)}s (${this.rightDelta.toFixed(2)}s)`;
        } else {
          line1 = "右边界 原始 0.00s";
        }
      }
      const line2 = `当前 ${this.activeDuration().toFixed(2)}s · 原始 ${this.duration.toFixed(2)}s`;

      ctx.save();
      ctx.font = '600 10.5px "Cascadia Code", "Segoe UI", Consolas, monospace';
      const w1 = ctx.measureText(line1).width;
      ctx.font = '500 10px "Cascadia Code", "Segoe UI", Consolas, monospace';
      const w2 = ctx.measureText(line2).width;

      const padX = 9;
      const pillW = Math.ceil(Math.max(w1, w2)) + padX * 2;
      const pillH = 34;
      const pillY = 23;
      const anchorX = this._dragKind === "left" ? lx + 10 : rx - pillW - 10;
      const pillX = Math.max(6, Math.min(W - pillW - 6, anchorX));

      ctx.lineWidth = 1;
      this._fillStrokeRoundRect(ctx, pillX + 0.5, pillY + 0.5, pillW, pillH, 5, cTooltipBg, cAccent);

      ctx.textBaseline = "middle";
      ctx.fillStyle = cAccent;
      ctx.font = '600 10.5px "Cascadia Code", "Segoe UI", Consolas, monospace';
      ctx.fillText(line1, pillX + padX, pillY + 11.5);

      ctx.fillStyle = cTooltipText;
      ctx.font = '500 10px "Cascadia Code", "Segoe UI", Consolas, monospace';
      ctx.fillText(line2, pillX + padX, pillY + 24.5);
      ctx.restore();
    }

    ctx.restore();
  }

  _drawHandle(ctx, x, waveH, color, side, active) {
    const hx = Math.max(1, Math.min(this._width - 1, x));
    ctx.save();
    if (active) {
      ctx.shadowColor = color;
      ctx.shadowBlur = 7;
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = active ? 2.6 : 1.8;
    ctx.beginPath();
    ctx.moveTo(hx, 0);
    ctx.lineTo(hx, waveH);
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Subtle mid-height grip capsule for unmistakable drag affordance
    const gripW = active ? 6 : 5;
    const gripH = 22;
    const gripY = Math.round((waveH - gripH) / 2);
    this._fillStrokeRoundRect(ctx, hx - gripW / 2, gripY, gripW, gripH, 3, color, null);

    // Flag cap at bottom of wave area (above ruler) so it never collides with playhead/orig labels
    const flagW = active ? 10 : 9;
    const flagH = 14;
    const dir = side === "left" ? 1 : -1;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.moveTo(hx, waveH - flagH);
    ctx.lineTo(hx + dir * flagW, waveH - flagH);
    ctx.lineTo(hx + dir * flagW, waveH - 4);
    ctx.lineTo(hx, waveH);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  destroy() {
    this._loadSeq += 1;
    this.cancelDrag({ restoreBoundary: false });
    this.stop();
    this._logicalAudioUrl = "";
    this.audio.removeAttribute("src");
    try {
      this.audio.load();
    } catch {
      // Ignore audio reset errors during teardown
    }
    this._releaseActivePrefetchedObjectUrl();
    if (this._resizeRafId) {
      window.cancelAnimationFrame(this._resizeRafId);
      this._resizeRafId = 0;
    }
    this._pendingForceRender = false;
    if (this._onAppearanceChanged) {
      window.removeEventListener("ve:appearance-changed", this._onAppearanceChanged);
      this._onAppearanceChanged = null;
    }
    if (this._onWindowResize) {
      window.removeEventListener("resize", this._onWindowResize);
      this._onWindowResize = null;
    }
    if (this._onWindowBlur) {
      window.removeEventListener("blur", this._onWindowBlur);
      this._onWindowBlur = null;
    }
    if (this._onVisibilityChange) {
      document.removeEventListener("visibilitychange", this._onVisibilityChange);
      this._onVisibilityChange = null;
    }
    this._unbindDprWatcher();
    if (this._resizeObserver) {
      this._resizeObserver.disconnect();
      this._resizeObserver = null;
    }
  }
}
