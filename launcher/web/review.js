/**
 * Voice Extractor Studio — Review & Export Mastering Deck Coordinator
 */

import { WaveformDeck } from "./waveform.js";
import { buildReviewLayoutHtml } from "./review/template.js";
import { createCommandQueue } from "./review/command_queue.js";
import { createVideoSyncController } from "./review/video_sync.js";
import { createSyncStore } from "./review/sync_store.js";
import { createSttController } from "./review/stt_controller.js";
import { createExportPanelController } from "./review/export_panel.js";
import { createSegmentListController } from "./review/segment_list.js";
import { createDeckViewController } from "./review/deck_view.js";
import { createUndoController } from "./review/undo_controller.js";
import { createSpeakerSeedController } from "./review/speaker_seed.js";
import { createSegmentOpsController } from "./review/segment_ops.js";
import { createPartialModalController } from "./review/partial_modal.js";
import { createLlmCorrectionController } from "./review/llm_modal.js";
import { createCorpusMergeController } from "./review/merge_modal.js";
import { createBatchLoader } from "./review/batch_loader.js";
import { createReviewActions } from "./review/review_actions.js";

const ROW_HEIGHT = 56;
const MAX_UNDO = 60;
const MAX_PREFETCHED_URLS = 6;
const MAX_PREFETCH_SLICE_SEC = 120.0;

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
const ALL_SPEAKERS_DEFECT_LABELS = new Set(["wrong", "singing", "overlap", "skip"]);
const REMAINING_SPEAKER_KEY = "__remaining__";
const UNASSIGNED_SPEAKER_SENTINEL = Symbol("ve:unassigned_remaining");
const MIN_KEEP_SEGMENT_SEC = 0.35;
const INCOMPLETE_BATCH_EDIT_HINT = "该批次尚未完成提取或归档，仅支持只读审听与标注";
const REGROUP_PENDING_HINT = "多集发现尚未完成全集人物重整，当前仅支持试听预览";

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
    dirname,
    mediaUrl,
    mediaSliceUrl,
    waveformUrl,
    updateSettings,
    getSttLanguages,
  } = ctx;

  let activateSyncRaf = 0;
  let activateSyncTimer = null;
  let prefetchController = null;
  let prefetchInFlightUrl = "";
  let prefetchBatchName = "";
  const prefetchedUrls = new Set();

  function cancelAudioPrefetch({ clearCache = false } = {}) {
    if (prefetchController) {
      try {
        prefetchController.abort();
      } catch {
        // ignore abort error
      }
      prefetchController = null;
    }
    prefetchInFlightUrl = "";
    if (clearCache) {
      prefetchedUrls.clear();
      prefetchBatchName = "";
      ctx.clearPrefetchedMediaCache?.();
    }
  }

  function resolveSegmentAudioUrl(targetSeg) {
    if (!targetSeg) return "";
    const targetRev = rev(targetSeg) || {};
    const adj =
      targetRev.boundary_adjust && typeof targetRev.boundary_adjust === "object"
        ? targetRev.boundary_adjust
        : {};
    const lDel = Number(adj.left_delta || 0);
    const rDel = Number(adj.right_delta || 0);
    const ctxInfo = targetSeg.context && typeof targetSeg.context === "object" ? targetSeg.context : null;
    const requestedPad = deckView.resolvePadForSegment(targetSeg, lDel, rDel);
    if (
      ctxInfo &&
      ctxInfo.available &&
      ctxInfo.stem_path &&
      requestedPad > 1e-4 &&
      typeof mediaSliceUrl === "function"
    ) {
      const cStart = Math.max(0, Number(ctxInfo.core_start) || 0);
      const hintDur = Math.max(0, Number(targetSeg.duration) || 0);
      const rawEnd = Number(ctxInfo.core_end);
      const cEnd = Number.isFinite(rawEnd) && rawEnd > cStart ? rawEnd : cStart + hintDur;
      const stemDur = Math.max(cEnd, Number(ctxInfo.stem_duration) || cEnd);
      const coreDur = Math.max(0, Number((cEnd - cStart).toFixed(4)));
      const maxPadBudget = MAX_PREFETCH_SLICE_SEC - coreDur;

      let padLeft = Math.min(requestedPad, cStart);
      let padRight = Math.min(requestedPad, Math.max(0, stemDur - cEnd));
      if (maxPadBudget <= 1e-4) {
        padLeft = 0;
        padRight = 0;
      } else if (padLeft + padRight > maxPadBudget) {
        const half = maxPadBudget / 2;
        if (padLeft <= half) padRight = Math.max(0, maxPadBudget - padLeft);
        else if (padRight <= half) padLeft = Math.max(0, maxPadBudget - padRight);
        else {
          padLeft = half;
          padRight = maxPadBudget - half;
        }
      }
      padLeft = Math.floor(Math.max(0, padLeft) * 10000) / 10000;
      padRight = Math.floor(Math.max(0, padRight) * 10000) / 10000;

      const winStart = Number(Math.max(0, cStart - padLeft).toFixed(4));
      let winEnd = Number(Math.min(stemDur, cEnd + padRight).toFixed(4));
      if (winEnd - winStart > MAX_PREFETCH_SLICE_SEC) {
        winEnd = Number((winStart + MAX_PREFETCH_SLICE_SEC).toFixed(4));
        padLeft = Math.max(0, Number((cStart - winStart).toFixed(4)));
        padRight = Math.max(0, Number((winEnd - cEnd).toFixed(4)));
      }
      if (
        winEnd > winStart &&
        winEnd - winStart <= MAX_PREFETCH_SLICE_SEC &&
        (padLeft > 1e-4 || padRight > 1e-4)
      ) {
        return mediaSliceUrl(ctxInfo.stem_path, winStart, winEnd);
      }
    }
    const segPath = targetSeg.path || targetSeg.file || targetSeg.audio_file || "";
    if (!segPath) return "";
    const base = mediaUrl(segPath);
    const ver = state.mediaVersions.get(segPath);
    return ver ? `${base}&v=${ver}` : base;
  }

  function prefetchNextSegmentAudio(segIdx = state.currentSegIndex) {
    const batchName = state.currentBatch || "";
    if (!batchName || store.activeView !== "review") {
      cancelAudioPrefetch({ clearCache: !batchName });
      return;
    }
    if (prefetchBatchName && prefetchBatchName !== batchName) {
      cancelAudioPrefetch({ clearCache: true });
    }
    prefetchBatchName = batchName;

    const pos = state.filteredIndices.indexOf(segIdx);
    if (pos < 0 || pos + 1 >= state.filteredIndices.length) {
      cancelAudioPrefetch();
      return;
    }
    const nextSegIdx = state.filteredIndices[pos + 1];
    const nextSeg = seg(nextSegIdx);
    if (!nextSeg) {
      cancelAudioPrefetch();
      return;
    }

    const nextUrl = resolveSegmentAudioUrl(nextSeg);
    const curSeg = seg(segIdx);
    const currentUrl = curSeg ? resolveSegmentAudioUrl(curSeg) : "";
    if (!nextUrl || nextUrl === currentUrl) {
      cancelAudioPrefetch();
      return;
    }
    if (prefetchedUrls.has(nextUrl)) {
      if (prefetchInFlightUrl && prefetchInFlightUrl !== nextUrl) {
        cancelAudioPrefetch();
      }
      return;
    }
    if (prefetchController && prefetchInFlightUrl === nextUrl) {
      return;
    }

    cancelAudioPrefetch();
    if (typeof ctx.prefetchMedia !== "function") return;

    const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
    prefetchController = controller;
    prefetchInFlightUrl = nextUrl;

    let req;
    try {
      req = Promise.resolve(ctx.prefetchMedia(nextUrl, { signal: controller?.signal }));
    } catch {
      req = Promise.resolve(false);
    }

    req
      .then((ok) => {
        if (prefetchController === controller) {
          prefetchController = null;
          prefetchInFlightUrl = "";
        }
        if (ok && !controller?.signal?.aborted && state.currentBatch === batchName) {
          prefetchedUrls.delete(nextUrl);
          prefetchedUrls.add(nextUrl);
          while (prefetchedUrls.size > MAX_PREFETCHED_URLS) {
            const oldest = prefetchedUrls.keys().next().value;
            if (oldest === undefined) break;
            prefetchedUrls.delete(oldest);
          }
        }
      })
      .catch(() => {
        if (prefetchController === controller) {
          prefetchController = null;
          prefetchInFlightUrl = "";
        }
      });
  }

  function clearActivateSync() {
    if (activateSyncRaf) {
      window.cancelAnimationFrame(activateSyncRaf);
      activateSyncRaf = 0;
    }
    if (activateSyncTimer !== null) {
      window.clearTimeout(activateSyncTimer);
      activateSyncTimer = null;
    }
  }

  const state = {
    batches: [],
    currentBatch: "",
    loadingBatch: null,
    loadedBatchSummarySig: "",
    detail: null,
    reviews: {},
    seedOverrides: {},
    speakerFilterMode: "all",
    selectedSpeakerName: "",
    get activeSpeaker() {
      if (this.speakerFilterMode === "unassigned") return UNASSIGNED_SPEAKER_SENTINEL;
      if (this.speakerFilterMode === "speaker") return this.selectedSpeakerName;
      return "";
    },
    set activeSpeaker(value) {
      if (value === UNASSIGNED_SPEAKER_SENTINEL) {
        this.speakerFilterMode = "unassigned";
        this.selectedSpeakerName = "";
        return;
      }
      const str = String(value || "");
      if (!str) {
        this.speakerFilterMode = "all";
        this.selectedSpeakerName = "";
        return;
      }
      if (str === REMAINING_SPEAKER_KEY) {
        const hasRealNamedRemaining = (this.detail?.speakers || []).some(
          (s) => s && s.speaker_label === REMAINING_SPEAKER_KEY
        );
        if (hasRealNamedRemaining) {
          this.speakerFilterMode = "speaker";
          this.selectedSpeakerName = REMAINING_SPEAKER_KEY;
        } else {
          this.speakerFilterMode = "unassigned";
          this.selectedSpeakerName = "";
        }
        return;
      }
      this.speakerFilterMode = "speaker";
      this.selectedSpeakerName = str;
    },
    filter: "all",
    sort: "ordinal",
    seedMode: false,
    seedExportBusy: false,
    filterCounts: { all: 0, unreviewed: 0, correct: 0, rejected: 0, partial: 0, borderline: 0, seeds: 0 },
    search: "",
    filteredIndices: [],
    currentSegIndex: -1,
    undoStack: [],
    exportBusy: false,
    exportSpeakerManual: false,
    exportLangManual: false,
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
    inlineEditOrd: null,
    inlineEditRawVal: "",
    inlineEditInitialVal: "",
    inlineEditDraftVal: "",
    inlineEditIsPartial: false,
    inlineEditHadOverride: false,
    bottomTranscriptOrd: null,
    bottomTranscriptInitialVal: "",
    bottomTranscriptDraftVal: "",
    bottomTranscriptDirty: false,
    recentReassignSpeakers: [],
    dragReassign: null,
    sttRuntimeUnavailable: false,
    detailReqSeq: 0,
    seedSaveChain: Promise.resolve(true),
    mediaVersions: new Map(),
  };

  container.innerHTML = buildReviewLayoutHtml({
    incompleteHint: INCOMPLETE_BATCH_EDIT_HINT,
    regroupHint: REGROUP_PENDING_HINT,
    decisions: DECISIONS,
  });

  // ==========================================================================
  // Domain Accessors & Shared Coordination Helpers
  // ==========================================================================

  function seg(idx = state.currentSegIndex) {
    if (!state.detail || idx < 0 || idx >= state.detail.segments.length) return null;
    return state.detail.segments[idx];
  }

  function rev(s) {
    return s ? state.reviews[String(s.ordinal)] || null : null;
  }

  function padOrd(ord) {
    return String(ord).padStart(3, "0");
  }

  function batchSpeakers() {
    return (state.detail?.speakers || []).filter((s) => s && s.speaker_label);
  }

  function setSpeakerFilter(mode, name = "") {
    if (mode === "unassigned") {
      state.speakerFilterMode = "unassigned";
      state.selectedSpeakerName = "";
    } else if (mode === "speaker" && name) {
      state.speakerFilterMode = "speaker";
      state.selectedSpeakerName = String(name);
    } else {
      state.speakerFilterMode = "all";
      state.selectedSpeakerName = "";
    }
  }

  function activeSpeakerName(speaker = state.activeSpeaker) {
    return typeof speaker === "string" ? speaker : "";
  }

  function isMinorSpeakerLabel(label, kind = "") {
    return (
      !label ||
      label === UNASSIGNED_SPEAKER_SENTINEL ||
      label === "_minor_speakers" ||
      kind === "minor" ||
      kind === "remaining"
    );
  }

  function isRemainingSegment(s) {
    return Boolean(
      s && !String(s.speaker_label || "").trim() && (s.view === "remaining" || s.speaker_kind === "remaining")
    );
  }

  function remainingSegments(segs = state.detail?.segments) {
    return (Array.isArray(segs) ? segs : []).filter(isRemainingSegment);
  }

  function isRemainingSpeakerActive(speaker = state.activeSpeaker) {
    return speaker === UNASSIGNED_SPEAKER_SENTINEL;
  }

  function isNonSeedableSpeaker(speaker = state.activeSpeaker) {
    return !speaker || speaker === "_minor_speakers" || speaker === UNASSIGNED_SPEAKER_SENTINEL;
  }

  function segMatchesActiveSpeaker(s, activeSpeaker = state.activeSpeaker) {
    if (!activeSpeaker) return true;
    if (activeSpeaker === UNASSIGNED_SPEAKER_SENTINEL) return isRemainingSegment(s);
    return s.speaker_label === activeSpeaker;
  }

  function isValidActiveSpeaker(speaker, detail = state.detail) {
    if (!speaker) return false;
    const speakers = (detail?.speakers || []).filter((s) => s && s.speaker_label);
    if (speaker === UNASSIGNED_SPEAKER_SENTINEL) {
      return speakers.length > 0 && remainingSegments(detail?.segments).length > 0;
    }
    return speakers.some((s) => s.speaker_label === speaker);
  }

  function restoreSpeakerFilterValue(prevSpeaker, detail = state.detail) {
    if (prevSpeaker === UNASSIGNED_SPEAKER_SENTINEL) {
      setSpeakerFilter(!detail || isValidActiveSpeaker(UNASSIGNED_SPEAKER_SENTINEL, detail) ? "unassigned" : "all", "");
      return;
    }
    if (typeof prevSpeaker === "string" && prevSpeaker) {
      if (!detail || isValidActiveSpeaker(prevSpeaker, detail)) setSpeakerFilter("speaker", prevSpeaker);
      else setSpeakerFilter("all", "");
      return;
    }
    setSpeakerFilter("all", "");
  }

  function concreteSpeakers() {
    return batchSpeakers().filter((s) => !isMinorSpeakerLabel(s.speaker_label, s.kind));
  }

  function isAllSpeakersView() {
    return batchSpeakers().length > 0 && state.speakerFilterMode === "all";
  }

  function isSpeakerAttributionView() {
    return batchSpeakers().length > 0 && (state.speakerFilterMode === "all" || state.speakerFilterMode === "unassigned");
  }

  function hasConcreteSpeakerAttribution(s, r = rev(s)) {
    return Boolean(
      s && !isMinorSpeakerLabel(s.speaker_label, s.speaker_kind) && r?.label !== "wrong" && String(s.speaker_label || "").trim()
    );
  }

  function confirmedSpeakerInAllView(s, r = rev(s)) {
    if (s && r?.label === "correct" && !isMinorSpeakerLabel(s.speaker_label, s.speaker_kind)) {
      return String(s.speaker_label).trim();
    }
    return "";
  }

  function attributedActiveSpeakerInAllView(s, r = rev(s)) {
    if ((r?.label === "correct" || r?.label === "partial") && hasConcreteSpeakerAttribution(s, r)) {
      return String(s.speaker_label).trim();
    }
    return "";
  }

  function hasDraftPayload(entry) {
    if (!entry || typeof entry !== "object") return false;
    if (entry.label) return true;
    if (entry.boundary_adjust && typeof entry.boundary_adjust === "object") {
      const l = Math.abs(Number(entry.boundary_adjust.left_delta) || 0);
      const r = Math.abs(Number(entry.boundary_adjust.right_delta) || 0);
      if (l > 1e-4 || r > 1e-4) return true;
    }
    if (entry.revised_text !== undefined && entry.revised_text !== null) return true;
    if (entry.notes !== undefined && entry.notes !== null && String(entry.notes).trim() !== "") return true;
    return false;
  }

  function isRegroupPending() {
    return Boolean(state.detail && state.detail.regroup_pending === true);
  }

  function isBatchStructureEditable() {
    return Boolean(state.detail && state.detail.batch_completed !== false && !isRegroupPending());
  }

  function structEditLockHint() {
    return isRegroupPending() ? REGROUP_PENDING_HINT : INCOMPLETE_BATCH_EDIT_HINT;
  }

  function displayText(s) {
    const r = rev(s);
    if (r?.label === "partial" && r.partial_text !== undefined && r.partial_text !== null && r.partial_text !== "") {
      return String(r.partial_text);
    }
    if (r && r.revised_text !== undefined && r.revised_text !== null) {
      return String(r.revised_text);
    }
    return String(s.text || s.raw_text || "");
  }

  function getIntervals(r) {
    if (!r || r.label !== "partial") return [];
    if (Array.isArray(r.partial_intervals) && r.partial_intervals.length) return r.partial_intervals;
    if (r.partial_end > (r.partial_start || 0)) return [[Number(r.partial_start || 0), Number(r.partial_end)]];
    return [];
  }

  function formatLanguageDisplay(rawCode) {
    const code = String(rawCode || "").trim().toLowerCase();
    if (!code || code === "auto") return null;
    const langs = typeof getSttLanguages === "function" ? getSttLanguages(store.bootstrap) : [];
    const matched = langs.find((item) => item && item.code === code);
    const short = code.toUpperCase();
    return { code, short, label: matched?.label || short };
  }

  function resolveSegmentLanguage(s, r = rev(s)) {
    if (!s || typeof s !== "object") return "";
    const curSig = svc.stt.editSignature(r);
    if (r && typeof r === "object" && curSig && r.language && r.language_sig && svc.stt.editSigMatches(curSig, r.language_sig)) {
      return String(r.language).trim();
    }
    return String(s.row?.language || s.row?.language_code || s.language || "").trim();
  }

  function renderSegmentLangPill(s, r = rev(s)) {
    const langPill = container.querySelector("#rev-lang-pill");
    if (!langPill) return;
    const langInfo = formatLanguageDisplay(resolveSegmentLanguage(s, r));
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

  function setSaveIndicator(mode, text) {
    const el = container.querySelector("#rev-save-status");
    if (!el) return;
    el.className = `save-indicator ${mode ? `is-${mode}` : ""}`;
    el.textContent = text;
  }

  function selectedSegmentsSpeakerConflict(indices = state.selectedSegIndices) {
    const segs = state.detail?.segments || [];
    const namedSpeakers = new Set();
    let hasUnassigned = false;
    for (const idx of indices) {
      const s = segs[idx];
      if (!s) continue;
      const label = String(s.speaker_label || "").trim();
      if (!label || label === "_excluded" || label === "其他人物" || isMinorSpeakerLabel(label, s.speaker_kind)) {
        hasUnassigned = true;
        continue;
      }
      namedSpeakers.add(label);
    }
    if (namedSpeakers.size > 1) return "不能跨不同人物合并片段";
    if (namedSpeakers.size > 0 && hasUnassigned) return "不能将具名人物片段与未归属散句直接合并，请先改归人物";
    return "";
  }

  function _selectedSegmentsCrossSpeakers(indices = state.selectedSegIndices) {
    return Boolean(selectedSegmentsSpeakerConflict(indices));
  }

  function syncSpeakerActionButtons() {
    const locked = svc.cmd.isInteractionLocked();
    const regroupPending = isRegroupPending();
    const structEditable = isBatchStructureEditable();
    const lockHint = structEditLockHint();
    const renameBtn = container.querySelector("#spk-rename-btn");
    const mergeBtn = container.querySelector("#spk-merge-btn");
    const seedsBtn = container.querySelector("#spk-seeds-btn");
    const isMinorActive = activeSpeakerName() === "_minor_speakers";
    const isRemainingActive = isRemainingSpeakerActive();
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

  function setBtnState(selector, disabled, title = null) {
    const el = container.querySelector(selector);
    if (!el) return;
    el.disabled = disabled;
    if (title !== null) el.title = title;
  }

  function refreshSpeakerAndFilterChrome({ rebuild = false, keepScroll = false } = {}) {
    svc.deckView.renderSpeakerStrip();
    svc.deckView.renderFilterChips();
    svc.deckView.renderDecisionGrid();
    svc.exportPanel.renderExportFooter();
    if (rebuild) svc.list.rebuildFiltered(keepScroll);
  }

  function withExpectedStructureRevision(payload, expectedRev = state.detail?.structure_revision) {
    const base = payload && typeof payload === "object" ? payload : {};
    if (expectedRev !== undefined && expectedRev !== null && String(expectedRev).trim() !== "") {
      return { ...base, expected_structure_revision: expectedRev };
    }
    return base;
  }

  function isStructureConflictError(err) {
    if (!err || Number(err.status) !== 409) return false;
    const code = String(err.code || err.data?.code || err.payload?.code || "").trim();
    return code === "review_conflict" || code === "structure_conflict";
  }

  async function handleStructureConflict(err, batchId, actionLabel = "结构编辑") {
    if (!isStructureConflictError(err)) return false;
    toast.warn(`${actionLabel}已中止：当前批次结构已在后台变化，正在刷新最新批次详情，请确认后重试`, 5200);
    if (!batchId || state.currentBatch !== batchId) return true;
    const { termSeq: reqStartTermSeq, tokenSeq: reqStartTokenSeq } = stt.snapshotRequestCursor();
    try {
      const latestDetail = await api.get(`/api/batches/${encodeURIComponent(batchId)}`);
      if (state.currentBatch === batchId && latestDetail && typeof latestDetail === "object") {
        sync.mergeServerDetail(latestDetail, {
          reqStartTermSeq,
          reqStartTokenSeq,
          keepSpeaker: true,
          keepOrdinal: seg()?.ordinal ?? null,
          preserveUndo: true,
          preserveSelection: true,
        });
      }
    } catch {
      // ignore transient refresh failure after warning
    }
    return true;
  }

  function recordRecentReassignSpeaker(name) {
    const clean = String(name || "").trim();
    if (!clean || isMinorSpeakerLabel(clean)) return;
    const next = [clean, ...state.recentReassignSpeakers.filter((item) => item !== clean)].slice(0, 3);
    state.recentReassignSpeakers = next;
  }

  function syncSegmentOpButtons() {
    if (state.batchSwitching || state.segmentOpBusy) {
      cancelAudioPrefetch({ clearCache: true });
    }
    const locked = svc.cmd.isInteractionLocked();
    const regroupPending = isRegroupPending();
    const structEditable = isBatchStructureEditable();
    const structHint = structEditLockHint();
    deck.setInteractionLocked(locked);

    const incompletePill = container.querySelector("#rev-incomplete-pill");
    if (incompletePill) {
      const showIncomplete = Boolean(state.detail && (regroupPending || state.detail.batch_completed === false));
      incompletePill.classList.toggle("is-hidden", !showIncomplete);
      incompletePill.textContent = regroupPending ? "重整待完成 · 仅试听预览" : "未完成批次 · 结构编辑已锁定";
      incompletePill.title = structHint;
    }

    const curSeg = seg();
    const curRev = rev(curSeg);
    const adj = curRev?.boundary_adjust && typeof curRev.boundary_adjust === "object" ? curRev.boundary_adjust : null;
    const hasBounds = Boolean(
      curSeg &&
        ((adj && (Math.abs(Number(adj.left_delta || 0)) > 1e-4 || Math.abs(Number(adj.right_delta || 0)) > 1e-4)) ||
          Math.abs(deck.leftDelta || 0) > 1e-4 ||
          Math.abs(deck.rightDelta || 0) > 1e-4)
    );
    const hasPartial = Boolean(curSeg && curRev?.label === "partial" && getIntervals(curRev).length > 0);

    for (const id of ["#rev-batch-sel", "#rev-refresh-btn", "#rev-merge-corpus-btn", "#tp-prev", "#tp-next"]) {
      setBtnState(id, locked);
    }
    setBtnState("#tp-reset-bounds", locked || regroupPending || !hasBounds, regroupPending ? REGROUP_PENDING_HINT : "");
    setBtnState("#tp-clear-partial", locked || regroupPending || !hasPartial, regroupPending ? REGROUP_PENDING_HINT : "");

    const mergeConflict = selectedSegmentsSpeakerConflict();
    const hasMultiSpeakers = concreteSpeakers().length > 0;
    const reassignBtn = container.querySelector("#rev-reassign-segs-btn");
    if (reassignBtn) {
      reassignBtn.classList.toggle("is-hidden", !hasMultiSpeakers);
      reassignBtn.disabled = locked || !structEditable || state.selectedSegIndices.size < 2 || !hasMultiSpeakers;
      reassignBtn.title = !structEditable && state.detail ? structHint : "将已选片段批量改归到目标人物";
    }
    setBtnState(
      "#rev-merge-segs-btn",
      locked || !structEditable || state.selectedSegIndices.size < 2 || Boolean(mergeConflict),
      !structEditable && state.detail ? structHint : mergeConflict
    );
    container
      .querySelectorAll("#rev-decision-grid button[data-label], #rev-decision-grid button[data-seed-action]")
      .forEach((btn) => {
        btn.disabled = locked || regroupPending;
        if (regroupPending) btn.title = REGROUP_PENDING_HINT;
      });
    svc.deckView?.syncDeckSpeakerPill?.(curSeg);

    const inlineEditEl = svc.list.getActiveInlineEditEl();
    if (inlineEditEl) {
      if (regroupPending) svc.list.cancelInlineEdit();
      else {
        inlineEditEl.readOnly = locked;
        inlineEditEl.setAttribute("aria-busy", locked ? "true" : "false");
      }
    }
    const bottomInputEl = container.querySelector("#rev-bottom-transcript-input");
    if (bottomInputEl) {
      bottomInputEl.readOnly = locked || regroupPending;
      bottomInputEl.setAttribute("aria-busy", locked ? "true" : "false");
      bottomInputEl.title = regroupPending ? REGROUP_PENDING_HINT : "";
    }

    setBtnState(
      "#exp-save-review-btn",
      locked || regroupPending || !state.currentBatch,
      regroupPending ? REGROUP_PENDING_HINT : "立即保存当前审听标注 (Ctrl+S)"
    );
    setBtnState("#exp-run-btn", locked || state.exportBusy || regroupPending, regroupPending ? REGROUP_PENDING_HINT : "");
    setBtnState("#seed-reset-auto-btn", locked || regroupPending, regroupPending ? REGROUP_PENDING_HINT : "");
    setBtnState("#seed-run-export-btn", state.seedExportBusy || locked || regroupPending, regroupPending ? REGROUP_PENDING_HINT : "");

    syncSpeakerActionButtons();
    svc.undo.syncUndoButton();
    svc.llm.syncLlmCorrectButton();
    svc.seed.syncTrustMainButton();
    svc.stt.syncButton();
    svc.ops.renderSpanBar();
  }

  function clearMultiSelection({ render = true } = {}) {
    if (state.selectedSegIndices.size === 0) return;
    state.selectedSegIndices.clear();
    renderMultiSelectBar();
    if (render) svc.list.renderVirtualRows();
  }

  function renderMultiSelectBar() {
    const bar = container.querySelector("#rev-multiselect-bar");
    if (!bar) return;
    const count = state.selectedSegIndices.size;
    bar.classList.toggle("is-hidden", count < 2);
    const countEl = container.querySelector("#rev-multiselect-count");
    if (countEl) countEl.textContent = `已选 ${count} 段`;
    const modeEl = container.querySelector("#rev-multiselect-mode");
    if (modeEl) {
      modeEl.textContent = store.settings.merge_audio_mode === "concat" ? "直接拼接" : "时间轴跨度";
    }
    syncSegmentOpButtons();
  }

  function computeDeckNeighbors(s) {
    if (!s || !s.context?.available || !s.context.stem_path || !state.detail?.segments) return [];
    const stemPath = s.context.stem_path;
    const coreStart = Number(s.context.core_start);
    const coreEnd = Number(s.context.core_end);
    if (!Number.isFinite(coreStart) || !Number.isFinite(coreEnd) || coreEnd <= coreStart) return [];
    const stemDur = Math.max(coreEnd, Number(s.context.stem_duration) || coreEnd);
    const pad = Math.max(0, Number(state.activeContextPad) || 0);
    const winStart = coreStart - Math.min(pad, Math.max(0, coreStart));
    const winEnd = coreEnd + Math.min(pad, Math.max(0, stemDur - coreEnd));

    const neighbors = [];
    const segs = state.detail.segments;
    for (let i = 0; i < segs.length; i++) {
      const other = segs[i];
      if (!other || other.ordinal === s.ordinal) continue;
      if (!other.context?.available || other.context.stem_path !== stemPath) continue;
      const rawStart = Number(other.context.core_start);
      const rawEnd = Number(other.context.core_end);
      if (!Number.isFinite(rawStart) || !Number.isFinite(rawEnd) || rawEnd <= rawStart) continue;
      const otherStemDur = Math.max(rawEnd, Number(other.context.stem_duration) || stemDur);
      const otherRev = rev(other);
      const otherAdj = otherRev?.boundary_adjust && typeof otherRev.boundary_adjust === "object" ? otherRev.boundary_adjust : null;
      const oLeftDelta = Number(otherAdj?.left_delta || 0);
      const oRightDelta = Number(otherAdj?.right_delta || 0);
      const oStart = Math.max(0, Math.min(otherStemDur - 0.05, rawStart + oLeftDelta));
      const oEnd = Math.max(oStart + 0.05, Math.min(otherStemDur, rawEnd + oRightDelta));
      if (oEnd <= winStart + 1e-4 || oStart >= winEnd - 1e-4) continue;
      neighbors.push({
        ordinal: other.ordinal,
        segIdx: i,
        start: Number((oStart - coreStart).toFixed(4)),
        end: Number((oEnd - coreStart).toFixed(4)),
        isAdjusted: Math.abs(oLeftDelta) > 1e-4 || Math.abs(oRightDelta) > 1e-4,
        speaker_label: other.speaker_label || "",
        isSameSpeaker: s.speaker_label ? other.speaker_label === s.speaker_label : !other.speaker_label,
        text: displayText(other),
        duration: svc.deckView.getEffectiveSegmentDuration(other),
      });
    }
    return neighbors;
  }

  function handleNeighborHover(neighbor) {
    if (neighbor && Number.isInteger(neighbor.segIdx)) {
      state.hoveredNeighborSegIdx = neighbor.segIdx;
      const pos = state.filteredIndices.indexOf(neighbor.segIdx);
      if (pos >= 0) {
        const viewport = container.querySelector("#rev-vlist-viewport");
        if (viewport) {
          const top = pos * ROW_HEIGHT;
          const bottom = top + ROW_HEIGHT;
          if (!(top >= viewport.scrollTop && bottom <= viewport.scrollTop + viewport.clientHeight)) {
            svc.list.scrollSegIntoView(neighbor.segIdx);
          }
        }
      }
      svc.list.renderVirtualRows();
    } else if (state.hoveredNeighborSegIdx !== -1) {
      state.hoveredNeighborSegIdx = -1;
      container.querySelectorAll("#rev-vlist-spacer .vlist-row.is-neighbor-hover").forEach((el) => {
        el.classList.remove("is-neighbor-hover");
      });
    }
  }

  // ==========================================================================
  // WaveformDeck & Controller Hub Assembly
  // ==========================================================================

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
      resolvePrefetchedMediaUrl: (url) =>
        typeof ctx.resolvePrefetchedMediaUrl === "function" ? ctx.resolvePrefetchedMediaUrl(url) : url,
      retainPrefetchedMediaUrl: (objectUrl) => ctx.retainPrefetchedMediaUrl?.(objectUrl),
      releasePrefetchedMediaUrl: (objectUrl) => ctx.releasePrefetchedMediaUrl?.(objectUrl),
      fetchPeaks: (p, bins, start, end) => api.get(waveformUrl(p, bins, start, end)),
      onTimeUpdate: (cur, activeDur, meta) => {
        const curEl = container.querySelector("#wave-tc-cur");
        const durEl = container.querySelector("#wave-tc-dur");
        if (curEl) curEl.textContent = `${Number(cur || 0).toFixed(2)}s`;
        if (durEl) {
          const coreDur = Number(meta?.coreDuration ?? deck.duration ?? 0);
          const effDur = Number(activeDur || 0);
          durEl.textContent =
            coreDur > 0 && Math.abs(effDur - coreDur) > 0.01
              ? `${effDur.toFixed(2)}s (原 ${coreDur.toFixed(2)}s)`
              : `${(coreDur > 0 ? coreDur : effDur).toFixed(2)}s`;
        }
        svc.video.syncVideoTime(cur);
      },
      onMetaLoaded: ({ sampleRate, channels }) => {
        const srEl = container.querySelector("#wave-sr-info");
        if (srEl) srEl.textContent = sampleRate > 0 ? `${sampleRate} Hz${channels ? ` · ${channels}ch` : ""}` : "";
        svc.deckView.updateBoundaryReadout(deck.leftDelta, deck.rightDelta);
      },
      onPlayStateChange: (playing) => {
        const btn = container.querySelector("#tp-play");
        if (btn) {
          const kbd = `<span class="kbd" style="color:var(--accent-ink);background:rgba(0,0,0,0.12);border-color:rgba(0,0,0,0.2);">Space</span>`;
          btn.innerHTML = playing ? `暂停 ${kbd}` : `播放 ${kbd}`;
        }
        svc.video.syncVideoPlayState(playing);
      },
      onSeek: (targetSec) => svc.video.syncVideoSeek(targetSec),
      onNeighborHover: (neighbor) => handleNeighborHover(neighbor),
      onNeighborContextMenu: (neighbor, pos) => svc.ops.openWaveCtxMenu(neighbor, pos),
      onSpanSelectChange: () => svc.ops.renderSpanBar(),
      onBoundaryPreview: (leftDelta, rightDelta) => {
        svc.deckView.updateBoundaryReadout(leftDelta, rightDelta);
        if (Array.isArray(deck.spanSelect)) svc.ops.renderSpanBar();
      },
      onBoundaryChange: (leftDelta, rightDelta) => svc.actions.handleBoundaryChange(leftDelta, rightDelta),
      onIntervalsChange: (intervals) => svc.actions.handleIntervalsChange(intervals),
      onMiddleSplit: () => svc.ops.splitCurrentSegment(),
      onError: (msg) => toast.warn(msg),
    }
  );

  const svc = {
    container,
    state,
    deck,
    ctx,
    ROW_HEIGHT,
    MAX_UNDO,
    DECISIONS,
    DECISION_MAP,
    REJECT_LABELS,
    ALL_SPEAKERS_DEFECT_LABELS,
    REMAINING_SPEAKER_KEY,
    UNASSIGNED_SPEAKER_SENTINEL,
    MIN_KEEP_SEGMENT_SEC,
    BATCH_MODE_LABELS,
    INCOMPLETE_BATCH_EDIT_HINT,
    REGROUP_PENDING_HINT,
    seg,
    rev,
    padOrd,
    batchSpeakers,
    concreteSpeakers,
    setSpeakerFilter,
    activeSpeakerName,
    isMinorSpeakerLabel,
    isRemainingSegment,
    remainingSegments,
    isRemainingSpeakerActive,
    isNonSeedableSpeaker,
    segMatchesActiveSpeaker,
    isValidActiveSpeaker,
    restoreSpeakerFilterValue,
    isAllSpeakersView,
    isSpeakerAttributionView,
    hasConcreteSpeakerAttribution,
    confirmedSpeakerInAllView,
    attributedActiveSpeakerInAllView,
    hasDraftPayload,
    isRegroupPending,
    isBatchStructureEditable,
    structEditLockHint,
    displayText,
    getIntervals,
    formatLanguageDisplay,
    renderSegmentLangPill,
    setSaveIndicator,
    selectedSegmentsSpeakerConflict,
    syncSpeakerActionButtons,
    syncSegmentOpButtons,
    refreshSpeakerAndFilterChrome,
    clearMultiSelection,
    renderMultiSelectBar,
    computeDeckNeighbors,
    cancelAudioPrefetch,
    prefetchNextSegmentAudio,
    withExpectedStructureRevision,
    handleStructureConflict,
    recordRecentReassignSpeaker,
    reloadAndMergeCurrentBatch,
  };

  const cmd = (svc.cmd = createCommandQueue(svc));
  const video = (svc.video = createVideoSyncController(svc));
  const sync = (svc.sync = createSyncStore(svc));
  const sttApi = Object.create(api);
  sttApi.post = async (path, body) => {
    const res = await ctx.api.post(path, body);
    if (typeof path === "string" && /\/stt(?:\?|$)/.test(path)) {
      if (res?.reason === "stt_unavailable") {
        svc.actions?.handleSttUnavailable?.(body, res);
      } else {
        svc.actions?.clearSttDraftStashForResponse?.(body, res);
      }
    }
    return res;
  };
  const sttCtx = Object.create(ctx);
  sttCtx.api = sttApi;
  const sttSvc = Object.create(svc);
  sttSvc.ctx = sttCtx;
  const stt = (svc.stt = createSttController(sttSvc));
  const exportPanel = (svc.exportPanel = createExportPanelController(svc));
  const list = (svc.list = createSegmentListController(svc));
  const deckView = (svc.deckView = createDeckViewController(svc));
  const undo = (svc.undo = createUndoController(svc));
  const seed = (svc.seed = createSpeakerSeedController(svc));
  const ops = (svc.ops = createSegmentOpsController(svc));
  svc.partial = createPartialModalController(svc);
  const llm = (svc.llm = createLlmCorrectionController(svc));
  const merge = (svc.merge = createCorpusMergeController(svc));
  const rawLoader = createBatchLoader(svc);
  const rawApplyBatchDetail = rawLoader.applyBatchDetail;
  rawLoader.applyBatchDetail = function applyBatchDetailWithPrefetchReset(detail, options) {
    const prevBatch = state.currentBatch;
    const prevStructureRev = state.detail?.structure_revision ?? null;
    const nextStructureRev =
      detail && Object.prototype.hasOwnProperty.call(detail, "structure_revision")
        ? detail.structure_revision ?? null
        : prevStructureRev;
    const batchChanged = Boolean(detail?.name && prevBatch && prevBatch !== detail.name);
    const structureChanged = Boolean(!batchChanged && prevBatch && detail && prevStructureRev !== nextStructureRev);
    if (!deckView.closeSpeakerPickerIfStale({ batchChanged, structureChanged })) {
      deckView.closeSpeakerPicker();
    }
    deckView.clearDragReassignState();
    cancelAudioPrefetch({ clearCache: true });
    if (detail?.name && prevBatch !== detail.name) {
      svc.actions?.clearBoundaryManualDrafts?.();
      list.clearBottomTranscriptState();
    }
    return rawApplyBatchDetail.call(this, detail, options);
  };
  const loader = (svc.loader = rawLoader);
  const actions = (svc.actions = createReviewActions(svc));

  const { loadBatches, pickAndImportFolder, handleNativeDrop, loadBatchDetail, applyBatchDetail: _applyBatchDetail } = loader;
  const { renderVirtualRows: _renderVirtualRows } = list;
  const { selectSegment } = deckView;
  const { stepSegment, applyDecision, clearCurrentDecisionLabel } = actions;
  const { undoLast } = undo;
  const { splitCurrentSegment, mergeSelectedSegments, createSegmentFromSpan, exciseSelectedSpan } = ops;
  const { triggerBatchStt } = stt;
  const {
    trustMainOutput,
    renameActiveSpeaker,
    mergeActiveSpeaker,
    exitSeedMode,
    toggleSeedMode,
    setCurrentSeed,
    resetScopedSeedsToAuto,
    exportSelectedSeeds,
    flushSeedSaves,
  } = seed;
  const { openLlmCorrectionModal } = llm;
  const { openCorpusMergeModal } = merge;

  // ==========================================================================
  // DOM Event Bindings & Keyboard Shortcuts
  // ==========================================================================

  container.querySelector("#rev-batch-sel").addEventListener("change", (ev) => {
    const val = ev.target.value;
    if (cmd.isInteractionLocked()) {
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
  container.querySelector("#rev-run-stt-btn").addEventListener("click", stt.handleToolbarClick);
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
    deckView.renderDeck();
  });
  container.querySelector("#rev-autonext-chk").addEventListener("change", (ev) => {
    updateSettings({ auto_next_on_rate: ev.target.checked }, { silent: true }).catch(() => {});
  });

  const spkCapsEl = container.querySelector("#rev-speaker-capsules");
  spkCapsEl.addEventListener("click", (ev) => {
    if (cmd.isInteractionLocked()) return;
    const cap = ev.target.closest("[data-spk]");
    if (!cap) return;
    const spkMode = cap.dataset.spkMode || "";
    const rawSpk = cap.dataset.spk || "";
    const nextMode =
      spkMode === "unassigned"
        ? "unassigned"
        : spkMode === "all"
        ? "all"
        : spkMode === "speaker" || rawSpk
        ? "speaker"
        : "all";
    const nextName = nextMode === "speaker" ? rawSpk : "";
    if (nextMode === state.speakerFilterMode && nextName === state.selectedSpeakerName) return;
    if (state.inlineEditOrd !== null) list.commitInlineEdit();
    if (state.bottomTranscriptDirty) list.commitBottomTranscriptEdit();
    setSpeakerFilter(nextMode, nextName);
    if (state.seedMode && isNonSeedableSpeaker(state.activeSpeaker)) {
      state.seedMode = false;
      if (state.filter === "seeds") state.filter = "all";
    }
    deckView.closeSpeakerPicker();
    ops.closeWaveCtxMenu();
    clearMultiSelection({ render: false });
    exportPanel.syncExportSpeakerState();
    if (state.seedMode) seed.syncSeedExportName();
    refreshSpeakerAndFilterChrome({ rebuild: true, keepScroll: false });
    deckView.syncSelectionToFiltered({ autoPlay: false });
  });

  function resolveDragPayloadFromEvent(ev) {
    if (state.dragReassign && state.dragReassign.batchId === state.currentBatch) {
      return state.dragReassign;
    }
    const raw = ev.dataTransfer?.getData?.("application/x-ve-segments");
    if (!raw) return null;
    try {
      const parsed = JSON.parse(raw);
      if (parsed && parsed.batchId === state.currentBatch && Array.isArray(parsed.ordinals) && parsed.ordinals.length) {
        return parsed;
      }
    } catch {
      // ignore invalid drag payload
    }
    return null;
  }

  function clearSpeakerCapsuleDropOver(exceptCap = null) {
    spkCapsEl.querySelectorAll(".speaker-capsule.is-drop-over").forEach((el) => {
      if (el === exceptCap) return;
      el.classList.remove("is-drop-over");
      if (el.dataset) delete el.dataset.dropHint;
    });
  }

  spkCapsEl.addEventListener("dragover", (ev) => {
    const dragPayload = resolveDragPayloadFromEvent(ev);
    if (!dragPayload) return;
    const cap = ev.target?.closest?.("[data-spk]");
    const targetRole = deckView.resolveValidDropTargetSpeaker(cap, dragPayload);
    if (!targetRole) {
      clearSpeakerCapsuleDropOver();
      if (ev.dataTransfer) ev.dataTransfer.dropEffect = "none";
      return;
    }
    ev.preventDefault();
    if (ev.dataTransfer) ev.dataTransfer.dropEffect = "move";
    clearSpeakerCapsuleDropOver(cap);
    cap.classList.add("is-drop-over");
    cap.dataset.dropHint = `松手归入 ${targetRole}`;
  });

  spkCapsEl.addEventListener("dragleave", (ev) => {
    const cap = ev.target?.closest?.("[data-spk]");
    if (!cap) return;
    if (ev.relatedTarget && cap.contains?.(ev.relatedTarget)) return;
    cap.classList.remove("is-drop-over");
    if (cap.dataset) delete cap.dataset.dropHint;
  });

  spkCapsEl.addEventListener("drop", (ev) => {
    const dragPayload = resolveDragPayloadFromEvent(ev);
    const cap = ev.target?.closest?.("[data-spk]");
    const targetRole = deckView.resolveValidDropTargetSpeaker(cap, dragPayload);
    deckView.clearDragReassignState();
    if (!targetRole || !dragPayload) return;
    ev.preventDefault();
    ev.stopPropagation();
    actions.reassignSegmentsToSpeaker(dragPayload.ordinals, targetRole, {
      fromDrag: true,
      pickerSnapshot: dragPayload,
    });
  });
  spkCapsEl.addEventListener(
    "wheel",
    (ev) => {
      if (spkCapsEl.scrollWidth <= spkCapsEl.clientWidth) return;
      if (!ev.deltaY || Math.abs(ev.deltaX) > Math.abs(ev.deltaY)) return;
      ev.preventDefault();
      const unit = ev.deltaMode === 1 ? 24 : ev.deltaMode === 2 ? spkCapsEl.clientWidth : 1;
      spkCapsEl.scrollLeft += ev.deltaY * unit;
      deckView.syncSpeakerStripFade();
    },
    { passive: false }
  );
  spkCapsEl.addEventListener("scroll", deckView.syncSpeakerStripFade, { passive: true });
  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(deckView.syncSpeakerStripFade).observe(spkCapsEl);
  }

  container.querySelector("#spk-rename-btn").addEventListener("click", renameActiveSpeaker);
  container.querySelector("#spk-merge-btn").addEventListener("click", mergeActiveSpeaker);
  container.querySelector("#spk-seeds-btn").addEventListener("click", toggleSeedMode);

  container.querySelector("#rev-filter-chips").addEventListener("click", (ev) => {
    if (cmd.isInteractionLocked()) return;
    const chip = ev.target.closest("[data-filter]");
    if (!chip) return;
    if (state.inlineEditOrd !== null) list.commitInlineEdit();
    if (state.bottomTranscriptDirty) list.commitBottomTranscriptEdit();
    deckView.closeSpeakerPicker();
    state.filter = chip.dataset.filter;
    container.querySelectorAll(".filter-chip").forEach((c) => c.classList.toggle("is-active", c === chip));
    list.rebuildFiltered(false);
    deckView.syncSelectionToFiltered({ autoPlay: false });
  });

  container.querySelector("#rev-search-input").addEventListener("input", (ev) => {
    if (cmd.isInteractionLocked()) return;
    if (state.inlineEditOrd !== null) list.commitInlineEdit();
    if (state.bottomTranscriptDirty) list.commitBottomTranscriptEdit();
    deckView.closeSpeakerPicker();
    state.search = ev.target.value;
    list.rebuildFiltered(false);
    deckView.syncSelectionToFiltered({ autoPlay: false });
  });

  container.querySelector("#rev-sort-sel").addEventListener("change", (ev) => {
    if (cmd.isInteractionLocked()) return;
    if (state.inlineEditOrd !== null) list.commitInlineEdit();
    if (state.bottomTranscriptDirty) list.commitBottomTranscriptEdit();
    deckView.closeSpeakerPicker();
    state.sort = ev.target.value || "ordinal";
    list.rebuildFiltered(false);
  });

  const vViewport = container.querySelector("#rev-vlist-viewport");
  vViewport.addEventListener(
    "scroll",
    () => {
      if (ops.isWaveCtxMenuOpen()) ops.closeWaveCtxMenu();
      if (deckView.isSpeakerPickerOpen()) deckView.closeSpeakerPicker();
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
      if (ops.isWaveCtxMenuOpen()) ops.closeWaveCtxMenu();
      if (deckView.isSpeakerPickerOpen()) deckView.closeSpeakerPicker();
    },
    { passive: true }
  );

  document.addEventListener("pointerdown", (ev) => {
    ops.handleWaveCtxPointerDown(ev);
    deckView.handleSpeakerPickerPointerDown(ev);
  });
  window.addEventListener("resize", () => {
    ops.closeWaveCtxMenu();
    deckView.closeSpeakerPicker();
  });
  window.addEventListener("blur", () => {
    ops.closeWaveCtxMenu();
    deckView.closeSpeakerPicker();
    deckView.clearDragReassignState();
  });

  vViewport.addEventListener("mousedown", (ev) => {
    if (ev.target.closest(".seg-inline-edit")) ev.stopPropagation();
  });

  vViewport.addEventListener("click", (ev) => {
    if (ev.target.closest(".seg-inline-edit")) {
      ev.stopPropagation();
      return;
    }
    if (cmd.isInteractionLocked()) return;
    const row = ev.target.closest("[data-seg-idx]");
    if (!row) return;
    const segIdx = Number(row.dataset.segIdx);
    if (!Number.isInteger(segIdx) || segIdx < 0) return;

    if (ev.ctrlKey || ev.metaKey) {
      ev.preventDefault();
      if (state.inlineEditOrd !== null) list.commitInlineEdit();
      if (state.bottomTranscriptDirty) list.commitBottomTranscriptEdit();
      if (state.selectedSegIndices.size === 0 && state.currentSegIndex >= 0 && state.currentSegIndex !== segIdx) {
        state.selectedSegIndices.add(state.currentSegIndex);
      }
      if (state.selectedSegIndices.has(segIdx)) state.selectedSegIndices.delete(segIdx);
      else state.selectedSegIndices.add(segIdx);
      state.lastAnchorSegIdx = segIdx;
      renderMultiSelectBar();
      _renderVirtualRows();
      return;
    }

    if (ev.shiftKey) {
      ev.preventDefault();
      if (state.inlineEditOrd !== null) list.commitInlineEdit();
      if (state.bottomTranscriptDirty) list.commitBottomTranscriptEdit();
      const anchor = state.lastAnchorSegIdx >= 0 ? state.lastAnchorSegIdx : state.currentSegIndex;
      const posA = state.filteredIndices.indexOf(anchor);
      const posB = state.filteredIndices.indexOf(segIdx);
      if (posA >= 0 && posB >= 0) {
        for (let p = Math.min(posA, posB); p <= Math.max(posA, posB); p++) {
          state.selectedSegIndices.add(state.filteredIndices[p]);
        }
      } else {
        state.selectedSegIndices.add(segIdx);
      }
      if (state.lastAnchorSegIdx < 0) state.lastAnchorSegIdx = anchor >= 0 ? anchor : segIdx;
      renderMultiSelectBar();
      _renderVirtualRows();
      return;
    }

    if (ev.detail >= 2 && segIdx === state.currentSegIndex) return;
    clearMultiSelection({ render: false });
    state.lastAnchorSegIdx = segIdx;
    selectSegment(segIdx, true);
  });

  list.bindInlineEditEvents(vViewport);
  list.bindDragReassignEvents(vViewport);
  list.bindBottomTranscriptEvents();

  container.querySelector("#deck-spk-pill").addEventListener("click", (ev) => {
    if (cmd.isInteractionLocked()) return;
    if (deckView.isSpeakerPickerOpen()) {
      deckView.closeSpeakerPicker();
      return;
    }
    deckView.openSpeakerPicker({ mode: "single", anchorEl: ev.currentTarget });
  });

  container.querySelector("#rev-reassign-segs-btn").addEventListener("click", (ev) => {
    if (cmd.isInteractionLocked()) return;
    if (state.selectedSegIndices.size < 2) return;
    deckView.openSpeakerPicker({ mode: "batch", anchorEl: ev.currentTarget });
  });
  container.querySelector("#rev-merge-segs-btn").addEventListener("click", mergeSelectedSegments);
  container.querySelector("#rev-clear-sel-btn").addEventListener("click", () => clearMultiSelection());

  const videoEl = video.getVideoEl();
  if (videoEl) {
    videoEl.muted = true;
    videoEl.addEventListener("loadedmetadata", () => {
      if (!state.loadedVideoSrc || !state.videoPreviewEnabled) return;
      videoEl.muted = true;
      videoEl.playbackRate = state.speed;
      const rawCur = video.videoTargetTime(deck.currentTime);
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
    const s = seg();
    if (!s || s.has_video_source !== true) {
      ev.target.checked = false;
      return;
    }
    state.videoPreviewEnabled = Boolean(ev.target.checked);
    ev.target.blur();
    video.syncVideoSource(s);
  });

  container.querySelector("#exp-video-clips").addEventListener("change", (ev) => ev.target.blur());
  container.querySelector("#deck-video-stage").addEventListener("click", () => deck.togglePlay());

  container.querySelector("#wave-interval-tags").addEventListener("click", (ev) => {
    if (cmd.isInteractionLocked()) return;
    if (isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }
    const btn = ev.target.closest("[data-del-interval]");
    if (!btn) return;
    const idx = Number(btn.dataset.delInterval);
    const s = seg();
    if (!s) return;
    actions.handleIntervalsChange(getIntervals(rev(s)).filter((_, i) => i !== idx));
  });

  container.querySelector("#wave-pad-dec").addEventListener("click", (ev) => {
    deckView.setContextPad(Math.max(0, state.activeContextPad - (ev.shiftKey ? 2.0 : 0.5)));
    ev.currentTarget.blur();
  });
  container.querySelector("#wave-pad-inc").addEventListener("click", (ev) => {
    deckView.setContextPad(state.activeContextPad + (ev.shiftKey ? 2.0 : 0.5));
    ev.currentTarget.blur();
  });

  const padInputEl = container.querySelector("#wave-pad-input");
  padInputEl.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      deckView.setContextPad(ev.target.value);
      ev.target.blur();
    } else if (ev.key === "Escape") {
      ev.preventDefault();
      ev.target.value = deckView.formatPadValue(state.activeContextPad);
      ev.target.blur();
    }
  });
  padInputEl.addEventListener("change", (ev) => deckView.setContextPad(ev.target.value));
  padInputEl.addEventListener("blur", (ev) => deckView.setContextPad(ev.target.value));

  container.querySelector("#wave-context-presets").addEventListener("click", (ev) => {
    const pill = ev.target.closest("[data-pad]");
    if (!pill || pill.disabled) return;
    deckView.setContextPad(Number(pill.dataset.pad));
    pill.blur();
  });

  container.querySelector("#btn-span-play").addEventListener("click", () => {
    if (Array.isArray(deck.spanSelect) && deck.spanSelect.length >= 2) {
      deck.playRange(deck.spanSelect[0], deck.spanSelect[1]);
    }
  });
  container.querySelector("#btn-span-create").addEventListener("click", createSegmentFromSpan);
  container.querySelector("#btn-span-excise").addEventListener("click", exciseSelectedSpan);
  container.querySelector("#btn-span-cancel").addEventListener("click", () => deck.clearSpanSelect(true));

  container.querySelector("#tp-prev").addEventListener("click", () => stepSegment(-1));
  container.querySelector("#tp-next").addEventListener("click", () => stepSegment(1));
  container.querySelector("#tp-play").addEventListener("click", () => deck.togglePlay());
  container.querySelector("#tp-replay").addEventListener("click", () => deck.replay());
  container.querySelector("#tp-keep-play").addEventListener("click", () => deck.playKeepOnly());
  container.querySelector("#tp-reset-bounds").addEventListener("click", () => actions.resetBoundaryAdjust());
  container.querySelector("#tp-clear-partial").addEventListener("click", actions.clearPartialIntervals);

  container.querySelector("#tp-speed-pills").addEventListener("click", (ev) => {
    const pill = ev.target.closest("[data-speed]");
    if (!pill) return;
    state.speed = Number(pill.dataset.speed);
    deck.setSpeed(state.speed);
    const v = video.getVideoEl();
    if (v) v.playbackRate = state.speed;
    container.querySelectorAll(".speed-pill").forEach((p) => p.classList.toggle("is-active", p === pill));
  });

  const decisionGridEl = container.querySelector("#rev-decision-grid");
  decisionGridEl.addEventListener("click", (ev) => {
    if (cmd.isInteractionLocked()) return;
    if (state.seedMode) {
      const seedPad = ev.target.closest("[data-seed-action]");
      if (seedPad) setCurrentSeed(seedPad.dataset.seedAction === "keep");
      return;
    }
    const pad = ev.target.closest("[data-label]");
    if (!pad) return;
    const lbl = pad.dataset.label;
    if (isSpeakerAttributionView()) {
      if (lbl === "correct") {
        deckView.handleAllSpkConfirmAction();
        return;
      }
      if (lbl !== "partial" && rev(seg())?.label === lbl) {
        clearCurrentDecisionLabel();
        return;
      }
    }
    applyDecision(lbl);
  });

  container.querySelector("#seed-reset-auto-btn").addEventListener("click", resetScopedSeedsToAuto);
  container.querySelector("#seed-cancel-btn").addEventListener("click", exitSeedMode);
  container.querySelector("#seed-run-export-btn").addEventListener("click", exportSelectedSeeds);

  container.querySelector("#exp-speaker")?.addEventListener("input", () => {
    state.exportSpeakerManual = true;
  });
  container.querySelector("#exp-lang")?.addEventListener("change", () => {
    state.exportLangManual = true;
  });
  container.querySelector("#exp-fade-ms").addEventListener("change", (ev) => {
    updateSettings({ export_fade_ms: Number(ev.target.value) }).catch(() => {});
  });
  container.querySelector("#exp-pad-ms").addEventListener("change", (ev) => {
    updateSettings({ export_pad_ms: Number(ev.target.value) }).catch(() => {});
  });

  container.querySelector("#exp-save-review-btn").addEventListener("click", () =>
    sync.saveNow(false, { commitInline: true })
  );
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
  container.querySelector("#exp-run-btn").addEventListener("click", exportPanel.runExportDataset);

  window.addEventListener("keydown", (ev) => {
    if (store.activeView !== "review" || modal.isOpen()) return;
    if (ev.key === "Escape" && deckView.isSpeakerPickerOpen()) {
      ev.preventDefault();
      deckView.closeSpeakerPicker({ restoreFocus: true });
      return;
    }
    if (ev.key === "Escape" && ops.isWaveCtxMenuOpen()) {
      ev.preventDefault();
      ops.closeWaveCtxMenu();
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

    if (cmd.isInteractionLocked()) {
      const isReviewShortcut =
        ((ev.ctrlKey || ev.metaKey) && !ev.altKey && !ev.shiftKey && key === "z") ||
        (!ev.ctrlKey &&
          !ev.metaKey &&
          !ev.altKey &&
          (["1", "2", "3", "4", "5", "6", "0", "w", "s", "r", "m", " ", "arrowup", "arrowdown", "backspace"].includes(
            key
          ) ||
            (!ev.shiftKey && key === "f2") ||
            ev.code === "Space"));
      if (isReviewShortcut && !isTextEditing && tag !== "SELECT") ev.preventDefault();
      return;
    }

    if ((ev.ctrlKey || ev.metaKey) && !ev.altKey && !ev.shiftKey && key === "z") {
      if (!isTextEditing) {
        ev.preventDefault();
        undoLast();
      }
      return;
    }

    if (isTextEditing || tag === "SELECT") return;

    if (ev.key === "Escape") {
      if (Array.isArray(deck.spanSelect)) {
        ev.preventDefault();
        deck.clearSpanSelect(true);
        return;
      }
      if (state.spanMode || state.markMode) {
        ev.preventDefault();
        ops.setToolMode(null);
        return;
      }
      if (state.selectedSegIndices.size > 0) {
        ev.preventDefault();
        clearMultiSelection();
        return;
      }
    }

    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;

    if (ev.key === "Backspace" && !state.seedMode && isSpeakerAttributionView()) {
      const curLabel = rev(seg())?.label || "";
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
      if (isSpeakerAttributionView()) {
        if (key === "1") return deckView.handleAllSpkConfirmAction();
        if (key === "2") {
          if (rev(seg())?.label === "wrong") return clearCurrentDecisionLabel();
          return applyDecision("wrong");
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
      actions.resetBoundaryAdjust();
    } else if (key === "w" || ev.key === "ArrowUp") {
      ev.preventDefault();
      stepSegment(-1);
    } else if (key === "s" || ev.key === "ArrowDown") {
      ev.preventDefault();
      stepSegment(1);
    } else if (key === "r") {
      ev.preventDefault();
      deck.replay();
    } else if (key === "m" && !ev.shiftKey && !state.seedMode) {
      ev.preventDefault();
      if (!ev.repeat && seg()) {
        deckView.openSpeakerPicker({ mode: "single", anchorEl: container.querySelector("#deck-spk-pill") });
      }
    } else if (key === "f2" && !ev.shiftKey) {
      ev.preventDefault();
      if (!ev.repeat && state.currentSegIndex >= 0 && seg()) {
        ops.closeWaveCtxMenu();
        list.startInlineEdit(state.currentSegIndex);
      }
    } else if (key === "b") {
      ev.preventDefault();
      const nextBlind = !store.settings.blind_mode;
      container.querySelector("#rev-blind-chk").checked = nextBlind;
      updateSettings({ blind_mode: nextBlind }, { silent: true }).catch(() => {});
      _renderVirtualRows();
      deckView.renderDeck();
      toast.info(nextBlind ? "已开启盲听模式" : "已关闭盲听模式", 1800);
    }
  });

  // ==========================================================================
  // SSE & Theme Subscriptions
  // ==========================================================================

  async function reloadAndMergeCurrentBatch() {
    if (!state.currentBatch || state.batchSwitching || state.segmentOpBusy) return false;
    const targetBatch = state.currentBatch;
    sync.cancelSaveTimer();
    const { termSeq: reqStartTermSeq, tokenSeq: reqStartTokenSeq } = stt.snapshotRequestCursor();
    try {
      const latestDetail = await api.get(`/api/batches/${encodeURIComponent(targetBatch)}`);
      if (state.currentBatch !== targetBatch) return false;
      const mergeInfo = sync.mergeServerDetail(latestDetail, {
        reqStartTermSeq,
        reqStartTokenSeq,
        keepSpeaker: true,
        keepOrdinal: seg()?.ordinal ?? null,
        preserveUndo: true,
        preserveSelection: true,
      });
      if (mergeInfo.ambiguousCount > 0) {
        toast.warn(
          `有 ${mergeInfo.ambiguousCount} 句旧标注缺少路径标识且存在同名音频，无法确认身份，已保留服务端最新片段并中止迁移`,
          5200
        );
      }
      const otherDropped = Math.max(0, (mergeInfo.droppedCount || 0) - (mergeInfo.ambiguousCount || 0));
      if (otherDropped > 0) {
        toast.warn(`有 ${otherDropped} 句的序号已在后台变更，已保留服务端最新片段`, 4200);
      }
      if (mergeInfo.hasLocalDirty && !isRegroupPending()) {
        await sync.saveNow(true);
      }
      return true;
    } catch (err) {
      if (state.currentBatch === targetBatch && sync.isDirty() && !sync.hasSaveTimer()) {
        sync.scheduleSave(350);
      }
      throw err;
    }
  }

  bus.on("theme:change", () => deck.render());
  bus.on("bootstrap:updated", () => {
    state.sttRuntimeUnavailable = false;
  });

  bus.on("settings:change", (prefs) => {
    state.sttRuntimeUnavailable = false;
    if (!prefs?.review_show_bottom_transcript && state.bottomTranscriptDirty) {
      list.commitBottomTranscriptEdit({ scheduleSave: true, rerender: false });
    }
    container.querySelector("#rev-blind-chk").checked = Boolean(prefs.blind_mode);
    container.querySelector("#rev-autonext-chk").checked = Boolean(prefs.auto_next_on_rate);
    exportPanel.syncExportEdgeControls();
    renderMultiSelectBar();
    _renderVirtualRows();
    deckView.renderDeck();
    ops.renderSpanBar();
  });

  bus.on("sse:open", async (ev) => {
    if (ev?.reconnect !== true) return;
    const hasPendingStt = stt.hasAnyActiveOrPending();
    if (!state.exportBusy && !llm.isBusy() && !hasPendingStt) return;

    const batchAtReconnect = state.currentBatch;
    const prevDetail = state.detail;
    const pendingTokensBefore = stt.snapshotActiveTokens();
    let reloadedDetail = false;

    if (state.exportBusy || llm.isBusy()) {
      try {
        const data = await api.get("/api/jobs/state");
        const activity = data?.activity ?? null;
        const exportActivity =
          data && Object.prototype.hasOwnProperty.call(data, "export_activity")
            ? data.export_activity ?? null
            : activity;

        if (state.exportBusy && exportActivity !== "export" && exportActivity !== "merge") {
          state.exportBusy = false;
          exportPanel.setExportProgress(false, 0, "");
          syncSegmentOpButtons();
          toast.info("连接已恢复，导出/合并任务已结束，请检查导出结果", 5200);
        }

        if (llm.handleLlmCorrectionReconnect(activity)) {
          reloadedDetail = await llm.refreshAfterLlmReconnect();
        }
      } catch {
        // ignore transient reconnect probe error
      }
    }

    if (hasPendingStt && state.currentBatch) {
      if (!reloadedDetail) {
        try {
          await reloadAndMergeCurrentBatch();
        } catch {
          // ignore transient reconnect refresh error
        }
      }
      if (state.currentBatch === batchAtReconnect && state.detail && state.detail !== prevDetail) {
        stt.reconcileReconnectPending(pendingTokensBefore);
      }
    }
  });

  bus.on("segment_stt", stt.handleEvent);
  bus.on("llm_correction_progress", llm.handleLlmCorrectionProgress);

  bus.on("export_progress", (ev) => {
    if (ev.status === "running") {
      state.exportBusy = true;
      exportPanel.setExportProgress(true, ev.progress ?? 0.2, ev.message || "正在导出…");
      syncSegmentOpButtons();
    } else if (ev.status === "complete") {
      state.exportBusy = false;
      exportPanel.setExportProgress(false, 1, "");
      syncSegmentOpButtons();
      const cnt = ev.result?.count ?? ev.result?.total_sentences ?? ev.result?.valid_count;
      const label = ev.operation === "merge" ? "多批次数据集已合并完成" : "复核数据集导出完成";
      toast.success(cnt != null ? `${label}（共 ${cnt} 句）` : label, 5000);
    } else if (ev.status === "error") {
      state.exportBusy = false;
      exportPanel.setExportProgress(false, 0, "");
      syncSegmentOpButtons();
      toast.error(`导出失败：${ev.error || ev.message || "未知错误"}`, 6000);
    }
  });

  exportPanel.syncExportEdgeControls();
  seed.syncTrustMainButton();
  llm.syncLlmCorrectButton();

  return {
    saveReview: () => {
      if (cmd.isInteractionLocked()) return;
      if (isRegroupPending()) {
        toast.warn(REGROUP_PENDING_HINT);
        return;
      }
      sync.saveNow(false, { commitInline: true });
    },
    flushBeforeClose: async () => {
      const release = cmd.beginClosing();
      let released = false;
      const releaseOnce = () => {
        if (released) return;
        released = true;
        release();
      };
      const guardTimer = window.setTimeout(releaseOnce, 14500);
      try {
        for (let round = 0; round < 3; round++) {
          const rOk = await sync.flushPendingSave({ drain: true });
          const sOk = await flushSeedSaves();
          if (!rOk || !sOk) return false;
          if (state.currentBatch && state.detail && !isRegroupPending() && stt.hasPendingAuto()) {
            await stt.flushPendingAuto({ switchingBatch: true });
            continue;
          }
          if (!sync.hasSaveTimer() && !sync.isDirty() && !sync.pendingSaves && !seed.hasPendingSeedSaves()) {
            return true;
          }
        }
        return false;
      } finally {
        window.clearTimeout(guardTimer);
        releaseOnce();
      }
    },
    handleNativeDrop,
    onActivate: (options = {}) => {
      loadBatches(options.batchName || "", null, {
        forceReload: Boolean(options.batchName),
        preserveCurrentState: true,
      }).finally(() => {
        stt.flushPendingAuto();
      });
      clearActivateSync();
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
      if (state.inlineEditOrd !== null) {
        list.commitInlineEdit({ scheduleSave: false });
      }
      if (state.bottomTranscriptDirty) {
        list.commitBottomTranscriptEdit({ scheduleSave: false });
      }
      clearActivateSync();
      cancelAudioPrefetch({ clearCache: true });
      deckView.closeSpeakerPicker();
      deckView.clearDragReassignState();
      ops.closeWaveCtxMenu();
      deck.cancelDrag?.();
      deck.pause();
      const v = video.getVideoEl();
      if (v) v.pause();
      if (sync.hasSaveTimer() || sync.isDirty()) sync.saveNow(true, { commitInline: true });
      stt.flushPendingAuto();
    },
  };
}
