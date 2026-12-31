/**
 * Voice Extractor Studio — Unified Segment STT State Machine & Event Reconciler
 * Single per-segment lifecycle record: idle -> debouncing -> starting -> running -> terminal.
 */

import { segAudioIdentity } from "./undo_controller.js";

const RECENT_CACHE_TTL_MS = 15000;

function round4(v, zeroEps = 0) {
  const n = Number(v);
  if (!Number.isFinite(n)) return 0;
  if (zeroEps > 0 && Math.abs(n) <= zeroEps) return 0;
  const rounded = Number(n.toFixed(4));
  return Object.is(rounded, -0) ? 0 : rounded;
}

function normSttPath(v) {
  return String(v || "").replace(/\\/g, "/").replace(/^\.\//, "").trim();
}

function segSttPath(seg) {
  if (!seg || typeof seg !== "object") return "";
  const { audio_rel, file_name } = segAudioIdentity(seg);
  const p = normSttPath(audio_rel || seg.audio_file || seg.path || seg.file);
  return p || (file_name ? `file:${file_name}` : "");
}

function indexBatchAudio(segments) {
  const byOrdinal = new Map();
  const uniqueOrdinal = new Map();
  for (const seg of segments || []) {
    const path = segSttPath(seg);
    const ord = Number(seg.ordinal);
    if (!path || !Number.isInteger(ord) || ord < 1) continue;
    byOrdinal.set(ord, path);
    uniqueOrdinal.set(path, uniqueOrdinal.has(path) ? null : ord);
  }
  return { byOrdinal, uniqueOrdinal };
}

function parseSttKey(key) {
  if (!key || typeof key !== "string") return { batch: "", path: "", ordinal: null };
  if (key.includes("\0")) {
    const parts = key.split("\0");
    if (parts.length >= 3) {
      const ordNum = Number(parts[2]);
      return {
        batch: parts[0],
        path: parts[1],
        ordinal: parts[2] !== "" && Number.isFinite(ordNum) ? ordNum : null,
      };
    }
    if (parts.length === 2) {
      if (parts[1].startsWith("ord:")) {
        const ordNum = Number(parts[1].slice(4));
        return { batch: parts[0], path: "", ordinal: Number.isFinite(ordNum) ? ordNum : null };
      }
      return { batch: parts[0], path: parts[1], ordinal: null };
    }
  }
  if (key.startsWith("ord:")) {
    const ordNum = Number(key.slice(4));
    return { batch: "", path: "", ordinal: Number.isFinite(ordNum) ? ordNum : null };
  }
  return { batch: "", path: normSttPath(key), ordinal: null };
}

export function hasSavedManualEditText(rev) {
  if (!rev || typeof rev !== "object") return false;
  if (rev.label === "partial") {
    return Boolean(String(rev.partial_text ?? "").trim()) && !rev.partial_stt_auto;
  }
  return Boolean(String(rev.revised_text ?? "").trim()) && !rev.boundary_stt_auto;
}

export function createSttController(svc) {
  const { container, state, deck, ctx } = svc;
  const { api, toast, basename, openInstallModal } = ctx;

  // Unified per-key STT lifecycle table (key -> SegmentSttRecord)
  const entries = new Map();
  // Terminal SSE replay cache for events arriving during batch/detail loads (S5-v9-4)
  const terminalCache = new Map();
  // In-flight auto-STT enqueue promises (so batch switches & close flushes wait for /stt responses)
  const activeAutoRequests = new Set();

  let reqSeq = 0;
  let terminalEventSeq = 0;
  let triggerBusy = false;
  let revisionSyncTimer = null;
  let revisionSyncInFlight = null;
  let revisionSyncReschedule = false;

  function ensureRecord(key) {
    if (!key) return null;
    let rec = entries.get(key);
    if (!rec) {
      rec = {
        phase: "idle",
        timerId: null,
        job: null,
        startToken: 0,
        startSig: "",
        activeToken: 0,
        editSig: "",
        manual: false,
        reqDraftSeq: null,
        manualEditSeq: 0,
        terminalSeq: 0,
      };
      entries.set(key, rec);
    }
    return rec;
  }

  function syncRecord(key, rec = entries.get(key)) {
    if (!key || !rec) return null;
    if (rec.timerId !== null) rec.phase = "debouncing";
    else if (rec.job !== null || rec.startToken > 0) rec.phase = "starting";
    else if (rec.editSig || rec.activeToken) rec.phase = "running";
    else if (rec.terminalSeq > 0) rec.phase = "terminal";
    else rec.phase = "idle";

    if (rec.phase === "idle" && rec.reqDraftSeq === null && rec.manualEditSeq === 0) {
      entries.delete(key);
      return null;
    }
    return rec;
  }

  function countRecords(predicate) {
    let n = 0;
    for (const rec of entries.values()) {
      if (predicate(rec)) n += 1;
    }
    return n;
  }

  // ==========================================================================
  // Signatures & Segment Keys
  // ==========================================================================

  function formatNormalizedSig(isPartial, rawLeft, rawRight, rawIntervals) {
    const flag = Boolean(isPartial);
    const left = round4(rawLeft, 1e-4);
    const right = round4(rawRight, 1e-4);
    const intervals =
      flag && Array.isArray(rawIntervals)
        ? rawIntervals
            .filter((pair) => Array.isArray(pair) && pair.length >= 2)
            .map(([a, b]) => [round4(a), round4(b)])
            .filter(([a, b]) => b > a)
            .sort((x, y) => x[0] - y[0] || x[1] - y[1])
        : [];
    if (!flag && left === 0 && right === 0) return "";
    return JSON.stringify([flag, left, right, intervals]);
  }

  function editSignature(rev) {
    if (!rev || typeof rev !== "object") return "";
    const adj = rev.boundary_adjust && typeof rev.boundary_adjust === "object" ? rev.boundary_adjust : null;
    return formatNormalizedSig(rev.label === "partial", adj?.left_delta, adj?.right_delta, svc.getIntervals(rev));
  }

  function normalizeEditSig(sig) {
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
      return formatNormalizedSig(parsed[0], parsed[1], parsed[2], parsed[3]);
    }
    return typeof sig === "string" ? sig : JSON.stringify(sig);
  }

  function editSigMatches(localSig, eventSig) {
    if (!localSig || eventSig == null || eventSig === "") return false;
    if (localSig === eventSig) return true;
    const normLocal = normalizeEditSig(localSig);
    const normEvent = normalizeEditSig(eventSig);
    return Boolean(normLocal && normEvent && normLocal === normEvent);
  }

  function formatSttKey(batchId, pathStr, rawOrd) {
    const b = String(batchId ?? state.currentBatch ?? "").trim();
    const hasOrd = rawOrd != null && String(rawOrd).trim() !== "" && Number.isFinite(Number(rawOrd));
    const ord = hasOrd ? Number(rawOrd) : null;
    if (pathStr) return ord !== null ? `${b}\0${pathStr}\0${ord}` : `${b}\0${pathStr}`;
    return ord !== null ? `${b}\0ord:${ord}` : "";
  }

  function ordKey(ord, batchId = state.currentBatch) {
    return formatSttKey(batchId, "", ord);
  }

  function segKey(seg, batchId = state.currentBatch) {
    if (!seg || typeof seg !== "object") return "";
    return formatSttKey(batchId, segSttPath(seg), seg.ordinal);
  }

  function eventKeyOf(ev, batchId = null) {
    if (!ev || typeof ev !== "object") return "";
    return formatSttKey(batchId ?? ev.batch ?? state.currentBatch, normSttPath(ev.audio_file || ""), ev.ordinal);
  }

  function resolveKey(segOrKey, batchId = state.currentBatch) {
    if (!segOrKey) return "";
    if (typeof segOrKey === "string") return segOrKey;
    if (typeof segOrKey === "object") return segKey(segOrKey, batchId);
    const ord = Number(segOrKey);
    if (!Number.isFinite(ord)) return "";
    const live = (state.detail?.segments || []).find((s) => Number(s.ordinal) === ord);
    return live ? segKey(live, batchId) : ordKey(ord, batchId);
  }

  function isUniqueSegPath(seg, segs = state.detail?.segments) {
    const p = segSttPath(seg);
    if (!p || !Array.isArray(segs)) return false;
    let count = 0;
    for (const s of segs) {
      if (segSttPath(s) === p) {
        count += 1;
        if (count > 1) return false;
      }
    }
    return count === 1;
  }

  function locateLiveSegByKey(key, fallbackOrd = null, fallbackFilename = "", { allowPathMigration = true } = {}) {
    const segs = state.detail?.segments;
    if (!Array.isArray(segs)) return null;
    if (key) {
      const byKey = segs.find((s) => segKey(s) === key);
      if (byKey) return byKey;

      const parsed = parseSttKey(key);
      const curBatch = String(state.currentBatch || "").trim();
      if (parsed.batch && curBatch && parsed.batch !== curBatch) return null;

      if (parsed.path && parsed.ordinal !== null) {
        const byPathAndOrd = segs.find((s) => segSttPath(s) === parsed.path && Number(s.ordinal) === parsed.ordinal);
        if (byPathAndOrd) return byPathAndOrd;
      }

      if (parsed.path) {
        const byPath = segs.filter((s) => segSttPath(s) === parsed.path);
        if (allowPathMigration && byPath.length === 1) return byPath[0];
        if (byPath.length >= 1 || parsed.path.includes("/")) return null;
      }
    }
    if (fallbackOrd != null && Number.isFinite(Number(fallbackOrd)) && fallbackFilename) {
      const ordNum = Number(fallbackOrd);
      return segs.find((s) => Number(s.ordinal) === ordNum && s.filename === fallbackFilename) || null;
    }
    return null;
  }

  function maxTerminalSeq(primaryKey, secondaryOrdKey) {
    return Math.max(
      primaryKey ? entries.get(primaryKey)?.terminalSeq || 0 : 0,
      secondaryOrdKey ? entries.get(secondaryOrdKey)?.terminalSeq || 0 : 0
    );
  }

  function setStartToken(key, oKey, token, sig) {
    for (const k of new Set([key, oKey])) {
      if (!k) continue;
      const rec = ensureRecord(k);
      rec.startToken = token;
      rec.startSig = sig;
      syncRecord(k, rec);
    }
  }

  function clearStartToken(key, rec = entries.get(key)) {
    if (!rec?.startToken) return;
    if (rec.startSig && !rec.editSig) rec.reqDraftSeq = null;
    rec.startToken = 0;
    rec.startSig = "";
    syncRecord(key, rec);
  }

  function clearRequestStartTokens(token, key, oKey) {
    if (!token) return;
    if (entries.get(key)?.startToken === token && entries.get(oKey)?.startToken === token) {
      clearStartToken(key);
      clearStartToken(oKey);
      return;
    }
    // A detail refresh can migrate a key during POST. Batch requests also share one token.
    for (const [liveKey, rec] of entries) {
      if (rec.startToken === token) clearStartToken(liveKey, rec);
    }
  }

  // ==========================================================================
  // Terminal Cache & Mutations
  // ==========================================================================

  function deleteCachedForSeg(seg, fallbackOrd = null, evKey = "") {
    if (evKey) terminalCache.delete(evKey);
    const sKey = seg ? segKey(seg) : "";
    if (sKey) terminalCache.delete(sKey);
    const ordVal = seg?.ordinal ?? fallbackOrd;
    if (ordVal != null && String(ordVal).trim() !== "" && Number.isFinite(Number(ordVal))) {
      const oKey = ordKey(ordVal);
      if (oKey) terminalCache.delete(oKey);
      terminalCache.delete(`ord:${Number(ordVal)}`);
    }
    if (seg) {
      const p = segSttPath(seg);
      const b = String(state.currentBatch || "").trim();
      if (p) {
        const samePathCount = (state.detail?.segments || []).filter((s) => segSttPath(s) === p).length;
        if (samePathCount <= 1) terminalCache.delete(`${b}\0${p}`);
      }
    }
  }

  function cacheTerminalEvent(ev, { blockedManual = false, manualTrigger = false } = {}) {
    const cacheKey = eventKeyOf(ev);
    if (!cacheKey) return;
    const now = Date.now();
    for (const [k, rec] of terminalCache.entries()) {
      const recBatch = rec.batch || rec.ev?.batch;
      if (
        now - rec.ts > RECENT_CACHE_TTL_MS ||
        (recBatch !== state.currentBatch && (!state.loadingBatch || recBatch !== state.loadingBatch))
      ) {
        terminalCache.delete(k);
      }
    }
    terminalCache.set(cacheKey, {
      ev,
      batch: ev.batch || state.currentBatch,
      terminalSeq: ev.batch === state.currentBatch ? terminalEventSeq : null,
      ts: now,
      draftSeq: svc.sync.draftSeq,
      blockedManual: Boolean(blockedManual),
      manualTrigger: Boolean(manualTrigger),
    });
  }

  function invalidateEditTextForSigChange(rev, seg = null, { keepRevisedText = false } = {}) {
    if (!rev || typeof rev !== "object") return;
    const isPartial = rev.label === "partial";
    if (!keepRevisedText) {
      delete rev.revised_text;
      delete rev.boundary_stt_auto;
    }
    if (isPartial) {
      rev.partial_text = "";
    } else {
      delete rev.partial_text;
    }
    delete rev.partial_texts;
    delete rev.partial_stt_auto;
    delete rev.stt_edit_sig;
    const curSig = editSignature(rev);
    if (rev.language_sig && !editSigMatches(curSig, rev.language_sig)) {
      delete rev.language;
      delete rev.language_sig;
    }
    const ordNum = Number(seg?.ordinal ?? rev.ordinal);
    svc.sync.clearManualTranscriptTracking(ordNum, {
      fields: keepRevisedText ? ["partial_text"] : ["revised_text", "partial_text"],
    });
  }

  function clearUneditedRevisedOverride(ordStr, segOrd, filename, { clearAny = false } = {}) {
    let cleared = false;
    const clearEntry = (map) => {
      if (!map || typeof map !== "object") return;
      const entry = map[ordStr];
      if (!entry || (!clearAny && !entry.boundary_stt_auto) || editSignature(entry)) return;
      if (entry.revised_text !== undefined || entry.boundary_stt_auto !== undefined || entry.stt_edit_sig !== undefined) {
        delete entry.revised_text;
        delete entry.boundary_stt_auto;
        delete entry.stt_edit_sig;
        if (!svc.hasDraftPayload(entry)) delete map[ordStr];
        cleared = true;
      }
    };
    clearEntry(state.reviews);
    clearEntry(state.detail?.reviews);
    const hasSig = Boolean(editSignature(state.reviews[ordStr]) || editSignature(state.detail?.reviews?.[ordStr]));
    if (!hasSig && (clearAny || cleared)) {
      svc.sync.deleteRecentSavedIfMatch(segOrd, filename, { field: "revised_text" });
    }
    return cleared;
  }

  function clearEmptyUneditedRevisedOverride(ordStr, segOrd, filename, forceClear, { clearRecentEmpty = false } = {}) {
    const rev = state.reviews[ordStr];
    const isEmptyVal = (v) => v !== undefined && v !== null && String(v).trim() === "";
    const hasEmptyRevisedOverride = Boolean(rev && isEmptyVal(rev.revised_text));
    if (!forceClear && !(!editSignature(rev) && hasEmptyRevisedOverride)) return;
    for (const map of [state.reviews, state.detail?.reviews]) {
      const entry = map && typeof map === "object" ? map[ordStr] : null;
      if (entry && isEmptyVal(entry.revised_text)) {
        delete entry.revised_text;
        delete entry.boundary_stt_auto;
        if (!svc.hasDraftPayload(entry)) delete map[ordStr];
      }
    }
    if (clearRecentEmpty) {
      svc.sync.deleteRecentSavedIfMatch(segOrd, filename, { field: "revised_text", onlyEmpty: true });
    }
  }

  // ==========================================================================
  // Reconciliation & Cancellation
  // ==========================================================================

  function reconcileOnDetail(prevSegs, nextSegs, batchName) {
    const liveKeys = new Set();
    const nextByPath = new Map();
    for (const s of nextSegs || []) {
      const k = segKey(s, batchName);
      if (k) liveKeys.add(k);
      const p = segSttPath(s);
      if (p) {
        if (!nextByPath.has(p)) nextByPath.set(p, []);
        nextByPath.get(p).push(s);
      }
    }
    const prevPathCounts = new Map();
    for (const s of prevSegs || []) {
      const p = segSttPath(s);
      if (p) prevPathCounts.set(p, (prevPathCounts.get(p) || 0) + 1);
    }
    const resolveMigratedSeg = (oldKey) => {
      if (liveKeys.has(oldKey)) return null;
      const parsed = parseSttKey(oldKey);
      if (!parsed.path || (parsed.batch && parsed.batch !== batchName)) return null;
      if ((prevPathCounts.get(parsed.path) || 0) > 1) return null;
      const candidates = nextByPath.get(parsed.path);
      if (!candidates || candidates.length !== 1) return null;
      const nextSeg = candidates[0];
      const nextKey = segKey(nextSeg, batchName);
      return nextKey && nextKey !== oldKey ? { nextSeg, nextKey } : null;
    };

    for (const [key, rec] of [...entries.entries()]) {
      if (liveKeys.has(key)) continue;
      const parsed = parseSttKey(key);
      const isSameBatchOrdKey =
        !parsed.path && parsed.ordinal !== null && (!parsed.batch || parsed.batch === batchName);
      if (isSameBatchOrdKey) {
        if (rec.timerId !== null) {
          window.clearTimeout(rec.timerId);
          rec.timerId = null;
        }
        rec.job = null;
        rec.editSig = "";
        rec.activeToken = 0;
        rec.manual = false;
        rec.reqDraftSeq = null;
        rec.manualEditSeq = 0;
        syncRecord(key, rec);
        continue;
      }
      const migrated = resolveMigratedSeg(key);
      entries.delete(key);
      if (migrated && !entries.has(migrated.nextKey)) {
        if (rec.job) {
          rec.job.segKey = migrated.nextKey;
          rec.job.fallbackOrd = Number(migrated.nextSeg.ordinal);
          rec.job.expectedFilename = migrated.nextSeg.filename || rec.job.expectedFilename;
        }
        entries.set(migrated.nextKey, rec);
      } else if (rec.timerId !== null) {
        window.clearTimeout(rec.timerId);
      }
    }
  }

  function cancelAuto(segOrKey) {
    const key = resolveKey(segOrKey);
    if (!key) return;
    const rec = entries.get(key);
    if (!rec) return;
    if (rec.timerId !== null) {
      window.clearTimeout(rec.timerId);
      rec.timerId = null;
    }
    rec.job = null;
    syncRecord(key, rec);
  }

  function clearPendingEdit(segOrKey) {
    const segObj = segOrKey && typeof segOrKey === "object" ? segOrKey : null;
    const key = segObj ? segKey(segObj) : resolveKey(segOrKey);
    if (!key) return;
    const rec = entries.get(key);
    if (!rec) return;
    if (rec.editSig) {
      rec.editSig = "";
      rec.activeToken = 0;
      rec.manual = false;
      if (segObj) segObj.stt_pending = false;
    }
    rec.reqDraftSeq = null;
    syncRecord(key, rec);
  }

  function cancelForSegment(seg, fallbackOrd = null) {
    const sKey = seg ? segKey(seg) : resolveKey(fallbackOrd);
    if (sKey) {
      cancelAuto(sKey);
      const rec = entries.get(sKey);
      if (rec) rec.activeToken = 0;
      clearPendingEdit(seg || sKey);
      clearStartToken(sKey);
    }
    if (seg) seg.stt_pending = false;
    const ordVal = seg?.ordinal ?? fallbackOrd;
    const oKey = ordKey(ordVal);
    if (oKey) clearStartToken(oKey);
    deleteCachedForSeg(seg, ordVal);
  }

  function clearForUndo(segOrOrd, { ord = null, draftSeq = 0, recordManual = false } = {}) {
    const segObj = segOrOrd && typeof segOrOrd === "object" ? segOrOrd : null;
    const key = segObj ? segKey(segObj) : resolveKey(ord ?? segOrOrd);
    if (key) {
      cancelAuto(key);
      clearPendingEdit(segObj || key);
      if (recordManual) recordManualEdit(key, draftSeq);
    }
    deleteCachedForSeg(segObj, ord);
  }

  function clearAll({ clearTracking = false, clearPendingJobs = clearTracking } = {}) {
    if (clearTracking) cancelRevisionGapSync();
    for (const [key, rec] of [...entries.entries()]) {
      if (rec.timerId !== null) {
        window.clearTimeout(rec.timerId);
        rec.timerId = null;
      }
      if (clearPendingJobs) rec.job = null;
      if (clearTracking) {
        entries.delete(key);
      } else {
        syncRecord(key, rec);
      }
    }
  }

  function recordManualEdit(segOrKey, draftSeq) {
    const key = resolveKey(segOrKey);
    if (!key) return;
    const rec = ensureRecord(key);
    rec.manualEditSeq = draftSeq;
    syncRecord(key, rec);
  }

  function getManualEditSeq(segOrKey) {
    const key = resolveKey(segOrKey);
    return key ? entries.get(key)?.manualEditSeq || 0 : 0;
  }

  function hasPendingForSegment(seg, batchName = state.currentBatch) {
    if (!seg) return false;
    if (seg.stt_pending) return true;
    const key = segKey(seg, batchName);
    const rec = key ? entries.get(key) : null;
    return Boolean(rec && (rec.timerId !== null || rec.job !== null || rec.startToken > 0 || Boolean(rec.editSig)));
  }

  function hasPendingForExport(speakerFilter = "", batchName = state.currentBatch, { includeAccepted = false } = {}) {
    const segs = Array.isArray(state.detail?.segments) ? state.detail.segments : [];
    const targetSpeaker = String(speakerFilter || "").trim();
    for (const seg of segs) {
      if (!seg) continue;
      if (targetSpeaker && String(seg.speaker_label || "").trim() !== targetSpeaker) continue;
      const rev = svc.rev(seg);
      const accepted = includeAccepted && !rev?.label && (seg.row?.accepted ?? (seg.view === "A"));
      if (!accepted && rev?.label !== "correct" && rev?.label !== "partial") continue;
      if (hasPendingForSegment(seg, batchName)) return true;
    }
    return false;
  }

  function hasAnyActiveOrPending() {
    if ((state.detail?.segments || []).some((s) => s.stt_pending)) return true;
    for (const rec of entries.values()) {
      if (rec.editSig) return true;
    }
    return false;
  }

  function snapshotActiveTokens() {
    const snap = new Map();
    for (const [key, rec] of entries.entries()) {
      if (rec.editSig || rec.activeToken) snap.set(key, rec.activeToken);
    }
    return snap;
  }

  function reconcileReconnectPending(pendingTokensBefore) {
    const serverPendingKeys = new Set(
      (state.detail?.segments || []).filter((s) => s.stt_pending).map((s) => segKey(s))
    );
    for (const [key, prevToken] of pendingTokensBefore.entries()) {
      if (serverPendingKeys.has(key)) continue;
      const rec = entries.get(key);
      if (rec && !rec.startToken && rec.activeToken === prevToken) {
        rec.editSig = "";
        rec.activeToken = 0;
        rec.manual = false;
        rec.reqDraftSeq = null;
        syncRecord(key, rec);
      }
    }
    syncButton();
  }

  // ==========================================================================
  // Debounced Auto-STT Execution & Manual Batch STT Trigger
  // ==========================================================================

  function isSegTranscriptEmpty(seg) {
    if (!seg) return false;
    const rev = svc.rev(seg);
    if (rev?.label === "partial") return !String(rev.partial_text ?? "").trim();
    if (editSignature(rev)) return !String(rev?.revised_text ?? "").trim();
    if (rev && rev.revised_text !== undefined && rev.revised_text !== null) {
      return !String(rev.revised_text).trim();
    }
    const text = seg.text != null ? String(seg.text).trim() : "";
    const whisperVal = seg.whisper_text ?? seg.row?.whisper_text;
    const whisper = whisperVal != null ? String(whisperVal).trim() : "";
    return !text && !whisper;
  }

  function markRunning(seg, token = 0) {
    seg.stt_pending = true;
    const key = segKey(seg);
    const rec = ensureRecord(key);
    if (rec) {
      rec.activeToken = token || rec.startToken || rec.activeToken || ++reqSeq;
      syncRecord(key, rec);
    }
  }

  function markSegmentSttPendingUi(seg, batchName, token) {
    markRunning(seg, token);
    svc.list.renderVirtualRows();
    if (segKey(svc.seg(), batchName) === segKey(seg, batchName)) {
      svc.setSaveIndicator("stt", "STT 识别中…");
    }
    syncButton();
  }

  function beginSingleSegRequest(key, oKey, { sig = "", manual = false, draftSeq = svc.sync.draftSeq } = {}) {
    const token = ++reqSeq;
    const startTermSeq = maxTerminalSeq(key, oKey);
    setStartToken(key, oKey, token, sig);
    if (key && sig) {
      const rec = ensureRecord(key);
      rec.reqDraftSeq = draftSeq;
      rec.editSig = sig;
      rec.activeToken = token;
      rec.manual = manual;
      syncRecord(key, rec);
    }
    return { token, startTermSeq };
  }

  function clearActiveEditByToken(key, token) {
    if (!key || !token) return;
    const rec = entries.get(key);
    if (rec && rec.activeToken === token) {
      rec.editSig = "";
      rec.activeToken = 0;
      rec.manual = false;
      rec.reqDraftSeq = null;
      syncRecord(key, rec);
    }
  }

  function eligibleAutoSegment(job) {
    if (state.currentBatch !== job.batchName || !state.detail || svc.isRegroupPending()) return null;
    const seg = locateLiveSegByKey(job.segKey, job.fallbackOrd, job.expectedFilename, job);
    if (!seg) return null;
    const ord = Number(seg.ordinal);
    const rev = svc.rev(seg);
    if (
      !Number.isFinite(ord) ||
      svc.REJECT_LABELS.has(rev?.label) ||
      svc.sync.getManualVersion(ord) > job.manualVersion ||
      getManualEditSeq(seg) > job.manualEditSeq
    ) return null;
    const sig = editSignature(rev);
    if (job.mode === "raw") {
      return !seg.stt_pending && !sig && !svc.sync.isInlineEditDirtyForOrd(ord) && isSegTranscriptEmpty(seg) ? seg : null;
    }
    return sig && !hasSavedManualEditText(rev) ? seg : null;
  }

  async function runAutoJob(job, options) {
    if (!job || entries.get(job.segKey)?.job !== job) return false;
    // A batch switch can flush the same job while its timer is waiting for a save.
    if (job.inFlight) return job.inFlight;
    const tracker = { batchName: job.batchName, promise: null };
    const promise = dispatchAutoJob(job, options).finally(() => {
      job.inFlight = null;
      activeAutoRequests.delete(tracker);
    });
    tracker.promise = promise;
    job.inFlight = promise;
    activeAutoRequests.add(tracker);
    return promise;
  }

  async function dispatchAutoJob(job, { switchingBatch = false } = {}) {
    if (!eligibleAutoSegment(job)) {
      cancelAuto(job.segKey);
      return false;
    }

    const saved = await svc.sync.flushPendingSave({ commitInline: Boolean(switchingBatch) });
    // Reconciliation may have migrated the key or replaced the job during the save.
    const { batchName, segKey: jobKey, expectedFilename, mode } = job;
    if (entries.get(jobKey)?.job !== job || !saved) return false;
    const liveSeg = eligibleAutoSegment(job);
    cancelAuto(jobKey);
    if (!liveSeg) return false;
    const isRaw = mode === "raw";
    const liveOrd = Number(liveSeg.ordinal);
    const activeKey = segKey(liveSeg, batchName) || jobKey;
    const liveOrdKey = ordKey(liveOrd, batchName);
    const sig = editSignature(svc.rev(liveSeg));
    const { token: reqToken, startTermSeq } = beginSingleSegRequest(activeKey, liveOrdKey, {
      sig: isRaw ? "" : sig,
      manual: false,
    });

    try {
      const postBody = isRaw ? { scope: "current", ordinal: liveOrd } : { scope: "current", ordinal: liveOrd, auto: true };
      const res = await api.post(`/api/batches/${encodeURIComponent(batchName)}/stt`, postBody);
      const recAfter = entries.get(activeKey);
      const settledEarly =
        maxTerminalSeq(activeKey, liveOrdKey) > startTermSeq ||
        recAfter?.startToken !== reqToken ||
        (liveOrdKey && entries.get(liveOrdKey)?.startToken !== reqToken);

      if (res?.needs_install || res?.reason === "stt_unavailable") {
        if (!isRaw) clearActiveEditByToken(activeKey, reqToken);
        return false;
      }
      if (settledEarly || switchingBatch) return true;

      if (Number(res?.queued || 0) > 0) {
        if (state.currentBatch !== batchName || !state.detail) return false;
        const postSeg = locateLiveSegByKey(activeKey, liveOrd, liveSeg.filename || expectedFilename, job);
        if (!postSeg) return false;
        if (isRaw) {
          if (!editSignature(svc.rev(postSeg)) && isSegTranscriptEmpty(postSeg)) {
            markSegmentSttPendingUi(postSeg, batchName, reqToken);
          }
        } else if (recAfter?.activeToken === reqToken && editSigMatches(editSignature(svc.rev(postSeg)), sig)) {
          markSegmentSttPendingUi(postSeg, batchName, reqToken);
        }
      } else if (!isRaw) {
        clearActiveEditByToken(activeKey, reqToken);
      }
      return true;
    } catch (err) {
      if (!isRaw) clearActiveEditByToken(activeKey, reqToken);
      console.debug("[review] auto edit STT skipped:", err);
      return false;
    } finally {
      clearRequestStartTokens(reqToken, activeKey, liveOrdKey);
    }
  }

  function armAutoJob(rec, job, delayMs) {
    const timerId = window.setTimeout(() => {
      const cur = entries.get(job.segKey);
      if (cur?.job !== job || cur.timerId !== timerId) return;
      cur.timerId = null;
      syncRecord(job.segKey, cur);
      return runAutoJob(job);
    }, Math.max(0, Number(delayMs) || 0));
    rec.timerId = timerId;
    syncRecord(job.segKey, rec);
  }

  function rescheduleStalledAutoJobs() {
    for (const [key, rec] of entries) {
      if (!rec.job || rec.timerId !== null || rec.job.inFlight) continue;
      if (!eligibleAutoSegment(rec.job)) cancelAuto(key);
      else armAutoJob(rec, rec.job, 0);
    }
  }

  function scheduleDebouncedJob(seg, mode, delayMs = 450) {
    const batchName = state.currentBatch;
    const key = segKey(seg, batchName);
    if (!key) return;
    const fallbackOrd = Number(seg.ordinal);
    cancelAuto(key);

    const job = {
      mode,
      inFlight: null,
      batchName,
      segKey: key,
      fallbackOrd,
      expectedFilename: seg.filename || "",
      allowPathMigration: isUniqueSegPath(seg),
      manualVersion: svc.sync.getManualVersion(fallbackOrd),
      manualEditSeq: getManualEditSeq(key),
    };
    const rec = ensureRecord(key);
    rec.job = job;
    armAutoJob(rec, job, delayMs);
  }

  function scheduleAutoEdit(seg, { delayMs = 450 } = {}) {
    if (!seg || !state.currentBatch || svc.isRegroupPending()) return;
    if (hasSavedManualEditText(svc.rev(seg))) {
      cancelAuto(seg);
      return;
    }
    scheduleDebouncedJob(seg, "edit", delayMs);
  }

  function scheduleAutoRawIfEmpty(seg, { delayMs = 450 } = {}) {
    if (!seg || !state.currentBatch || svc.isRegroupPending()) return;
    if (seg.stt_pending || editSignature(svc.rev(seg)) || !isSegTranscriptEmpty(seg)) return;
    if (svc.sync.isInlineEditDirtyForOrd(Number(seg.ordinal))) return;
    scheduleDebouncedJob(seg, "raw", delayMs);
  }

  function hasPendingAuto(batchName = state.currentBatch) {
    if (!batchName) return false;
    for (const rec of entries.values()) {
      if (rec.job && rec.job.batchName === batchName) return true;
    }
    for (const req of activeAutoRequests) {
      if (req.batchName === batchName) return true;
    }
    return false;
  }

  async function flushPendingAuto({ switchingBatch = false } = {}) {
    if (!state.currentBatch || !state.detail || svc.isRegroupPending()) return [];
    const batchName = state.currentBatch;
    const pendingPromises = new Set();
    const jobs = [];
    for (const req of activeAutoRequests) {
      if (req.batchName === batchName && req.promise) {
        pendingPromises.add(req.promise);
      }
    }
    for (const [key, rec] of [...entries.entries()]) {
      if (rec.timerId !== null) {
        window.clearTimeout(rec.timerId);
        rec.timerId = null;
      }
      if (rec.job) {
        if (rec.job.batchName === batchName) {
          jobs.push(rec.job);
        } else {
          rec.job = null;
        }
      }
      syncRecord(key, rec);
    }
    for (const job of jobs) {
      pendingPromises.add(runAutoJob(job, { switchingBatch }));
    }
    if (!pendingPromises.size) return [];
    return await Promise.allSettled([...pendingPromises]);
  }

  function computeSttNeed() {
    const segs = state.detail?.segments || [];
    const missingOrdinals = [];
    const allEligibleOrdinals = [];
    let viewSegCount = 0;
    for (const s of segs) {
      if (!svc.segMatchesActiveSpeaker(s)) continue;
      viewSegCount += 1;
      const lbl = svc.rev(s)?.label || "";
      if (svc.REJECT_LABELS.has(lbl) || s.stt_pending) continue;
      const ord = Number(s.ordinal);
      if (!Number.isFinite(ord)) continue;
      allEligibleOrdinals.push(ord);
      if (isSegTranscriptEmpty(s)) missingOrdinals.push(ord);
    }
    const curSeg = svc.seg();
    return {
      missingCount: missingOrdinals.length,
      missingOrdinals,
      allEligibleOrdinals,
      viewSegCount,
      curEmpty: Boolean(curSeg && !curSeg.stt_pending && isSegTranscriptEmpty(curSeg)),
      curHasEditSig: Boolean(curSeg && editSignature(svc.rev(curSeg))),
      curSeg,
    };
  }

  function syncButton() {
    const btn = container.querySelector("#rev-run-stt-btn");
    if (!btn) return;
    if (!state.currentBatch || !state.detail) {
      btn.classList.add("is-hidden");
      btn.disabled = true;
      return;
    }
    const { viewSegCount, curSeg } = computeSttNeed();
    if (viewSegCount === 0 && !curSeg) {
      btn.classList.add("is-hidden");
      btn.disabled = true;
      return;
    }
    btn.classList.remove("is-hidden");
    const regroupPending = svc.isRegroupPending();
    btn.disabled = triggerBusy || svc.cmd.isInteractionLocked() || regroupPending;
    btn.textContent = "识别字幕";
    btn.title = regroupPending
      ? svc.REGROUP_PENDING_HINT
      : "单击：识别当前句（无论有无字幕）｜Alt+单击：遍历当前视图全部句，仅识别无字幕句｜Alt+Shift+单击：强制重新识别当前视图全部非拒收句";
  }

  async function triggerBatchStt(scope = "missing_target", ordinal = null, explicitOrdinals = null, options = {}) {
    if (!state.currentBatch || triggerBusy || svc.cmd.isInteractionLocked()) return;
    if (svc.isRegroupPending()) {
      toast.warn(svc.REGROUP_PENDING_HINT);
      return;
    }
    const isForce = Boolean(options && typeof options === "object" && options.force === true);
    const batchName = state.currentBatch;
    const isRemainingView = svc.isRemainingSpeakerActive();
    const activeSpeaker = svc.activeSpeakerName().trim();
    const effectiveScope =
      (scope === "missing_target" || scope === "missing_unassigned") && isRemainingView
        ? "missing_unassigned"
        : scope;
    const targetOrd = effectiveScope === "current" && ordinal != null ? Number(ordinal) : null;
    const body = { scope: effectiveScope };
    if (isForce) body.force = true;

    const normalizeOrdinals = (list) => list.map(Number).filter((n) => Number.isInteger(n) && n >= 1);
    if (effectiveScope === "missing_unassigned") {
      body.speaker_label_filter = svc.REMAINING_SPEAKER_KEY;
      body.ordinals = Array.isArray(explicitOrdinals)
        ? normalizeOrdinals(explicitOrdinals)
        : isForce
        ? computeSttNeed().allEligibleOrdinals
        : computeSttNeed().missingOrdinals;
    } else if (effectiveScope === "missing_target") {
      if (activeSpeaker) body.speaker = activeSpeaker;
      if (Array.isArray(explicitOrdinals)) body.ordinals = normalizeOrdinals(explicitOrdinals);
    } else if (effectiveScope === "all_missing" && Array.isArray(explicitOrdinals)) {
      body.ordinals = normalizeOrdinals(explicitOrdinals);
    }

    const initialAudio = body.ordinals && indexBatchAudio(state.detail?.segments);
    const initialTargetSeg =
      targetOrd != null ? (state.detail?.segments || []).find((s) => Number(s.ordinal) === targetOrd) : null;
    let targetKey = initialTargetSeg ? segKey(initialTargetSeg, batchName) : "";
    const targetFilename = initialTargetSeg?.filename || "";
    const targetAllowPathMigration = initialTargetSeg ? isUniqueSegPath(initialTargetSeg) : true;
    let activeOrd = targetOrd;
    if (targetOrd != null) {
      body.ordinal = targetOrd;
      cancelAuto(targetKey || targetOrd);
    }

    triggerBusy = true;
    const btn = container.querySelector("#rev-run-stt-btn");
    if (btn) btn.disabled = true;
    let manualEditToken = 0;
    let manualEditSig = "";
    let currentReqToken = 0;
    let batchReqToken = 0;
    let startTerminalSeq = 0;

    const clearManualPending = () => clearActiveEditByToken(targetKey, manualEditToken);

    try {
      const saved = await svc.sync.flushPendingSave();
      if (!saved || state.currentBatch !== batchName || !state.detail) return;
      const requestDraftSeq = svc.sync.draftSeq;
      const batchStartTerminalSeq = terminalEventSeq;

      if (targetOrd != null) {
        const targetSeg = targetKey
          ? locateLiveSegByKey(targetKey, targetOrd, targetFilename, { allowPathMigration: targetAllowPathMigration })
          : (state.detail.segments || []).find((s) => Number(s.ordinal) === targetOrd) || null;
        if (!targetSeg) {
          clearManualPending();
          return;
        }
        targetKey = segKey(targetSeg, batchName);
        activeOrd = Number(targetSeg.ordinal);
        body.ordinal = activeOrd;
        const sig = editSignature(svc.rev(targetSeg));
        const activeOrdKey = ordKey(activeOrd, batchName);
        const started = beginSingleSegRequest(targetKey, activeOrdKey, {
          sig,
          manual: true,
          draftSeq: requestDraftSeq,
        });
        currentReqToken = started.token;
        startTerminalSeq = started.startTermSeq;
        if (targetKey && sig) {
          manualEditToken = currentReqToken;
          manualEditSig = sig;
        }
      } else if (effectiveScope !== "current") {
        batchReqToken = ++reqSeq;
        const candidateSet = initialAudio && new Set();
        if (initialAudio) {
          const liveAudio = indexBatchAudio(state.detail.segments);
          for (const ord of body.ordinals) {
            const path = initialAudio.byOrdinal.get(ord);
            if (!path) continue;
            const mappedOrd = liveAudio.uniqueOrdinal.get(path);
            // Duplicate paths are safe only when the original ordinal still matches.
            if (liveAudio.byOrdinal.get(ord) === path) candidateSet.add(ord);
            else if (mappedOrd && initialAudio.uniqueOrdinal.get(path) === ord) candidateSet.add(mappedOrd);
          }
          body.ordinals = [];
        }
        for (const s of state.detail.segments || []) {
          if (candidateSet && !candidateSet.has(Number(s.ordinal))) continue;
          if (body.speaker && s.speaker_label !== body.speaker) continue;
          if (effectiveScope === "missing_unassigned" && !svc.isRemainingSegment(s)) continue;
          if (candidateSet && svc.REJECT_LABELS.has(svc.rev(s)?.label)) continue;
          if (s.stt_pending || (!isForce && !isSegTranscriptEmpty(s))) continue;
          const sig = editSignature(svc.rev(s));
          const sKey = segKey(s, batchName);
          const rec = entries.get(sKey);
          if (!sKey || rec?.startToken || rec?.editSig) continue;
          if (isForce) cancelAuto(sKey);
          setStartToken(sKey, ordKey(s.ordinal, batchName), batchReqToken, sig);
          if (candidateSet) body.ordinals.push(Number(s.ordinal));
          if (sig) entries.get(sKey).reqDraftSeq = requestDraftSeq;
        }
        if (candidateSet && !body.ordinals.length) {
          toast.info("所选片段已变更或无需识别，请确认后重试", 2400);
          return;
        }
      }

      const res = await api.post(`/api/batches/${encodeURIComponent(batchName)}/stt`, body);
      if (res && res.needs_install) {
        clearManualPending();
        openInstallModal?.(res, {
          onInstalled: () => triggerBatchStt(effectiveScope, body.ordinal, body.ordinals, { force: isForce }),
        });
        return;
      }
      if (res && res.started) {
        const ordSet = new Set(Array.isArray(res.ordinals) ? res.ordinals.map(Number) : []);
        const queued = Number(res.queued ?? ordSet.size);
        if (body.ordinal != null && queued > 0 && ordSet.size === 0) ordSet.add(Number(body.ordinal));

        if (state.currentBatch === batchName && Array.isArray(state.detail?.segments)) {
          for (const s of state.detail.segments) {
            const sOrd = Number(s.ordinal);
            if (queued <= 0 || !ordSet.has(sOrd)) continue;
            const sKey = segKey(s, batchName);
            const sOrdKey = ordKey(sOrd, batchName);
            const curTermSeq = maxTerminalSeq(sKey, sOrdKey);

            if (effectiveScope === "current") {
              const tokenSettled =
                currentReqToken > 0 &&
                ((targetKey && entries.get(targetKey)?.startToken !== currentReqToken) ||
                  (sOrdKey && entries.get(sOrdKey)?.startToken !== currentReqToken));
              if (curTermSeq > startTerminalSeq || tokenSettled) continue;
              if (manualEditToken) {
                const rec = sKey ? entries.get(sKey) : null;
                if (
                  sKey === targetKey &&
                  rec &&
                  rec.activeToken === manualEditToken &&
                  editSigMatches(editSignature(svc.rev(s)), manualEditSig)
                ) {
                  markRunning(s, currentReqToken);
                }
              } else {
                markRunning(s, currentReqToken);
              }
            } else {
              const rec = entries.get(sKey);
              if (
                curTermSeq > batchStartTerminalSeq ||
                rec?.startToken !== batchReqToken ||
                entries.get(sOrdKey)?.startToken !== batchReqToken
              ) continue;
              const sig = editSignature(svc.rev(s));
              if (sig !== rec.startSig) continue;
              if (!isForce) cancelAuto(sKey);
              if (isForce || isSegTranscriptEmpty(s)) {
                if (sig) {
                  if (rec.timerId === null && (!rec.editSig || editSigMatches(rec.editSig, sig))) {
                    const hadExisting = Boolean(rec.editSig);
                    rec.reqDraftSeq = requestDraftSeq;
                    rec.editSig = sig;
                    rec.manual = isForce ? true : hadExisting ? Boolean(rec.manual) : true;
                    markRunning(s, batchReqToken);
                  } else {
                    syncRecord(sKey, rec);
                  }
                } else {
                  markRunning(s, batchReqToken);
                }
              }
            }
          }
          svc.list.renderVirtualRows();
          const curSeg = svc.seg();
          if (curSeg && ordSet.has(Number(curSeg.ordinal)) && curSeg.stt_pending) {
            svc.setSaveIndicator("stt", "STT 识别中…");
          }
        }
        if (queued > 0) {
          const msg = isForce
            ? `已提交 ${queued} 句后台强制重识`
            : effectiveScope === "current"
            ? "已提交当前句后台台词识别"
            : `已提交 ${queued} 句后台台词识别`;
          toast.info(msg, 2400);
        } else {
          clearManualPending();
          const emptyMsg = isForce
            ? "当前视图没有可强制识别的片段"
            : effectiveScope === "current"
            ? "当前句无需或暂无法识别"
            : "没有需要补跑识别的片段";
          toast.info(emptyMsg, 2200);
        }
      } else {
        clearManualPending();
      }
    } catch (err) {
      clearManualPending();
      toast.error(`启动台词识别失败：${err.message}`);
    } finally {
      clearRequestStartTokens(currentReqToken || batchReqToken, targetKey, ordKey(activeOrd, batchName));
      triggerBusy = false;
      syncButton();
    }
  }

  function handleToolbarClick(ev) {
    if (triggerBusy || svc.cmd.isInteractionLocked()) return;
    if (svc.isRegroupPending()) {
      toast.warn(svc.REGROUP_PENDING_HINT);
      return;
    }
    const { missingOrdinals, allEligibleOrdinals, curSeg } = computeSttNeed();
    const batchScope = !state.activeSpeaker
      ? "all_missing"
      : svc.isRemainingSpeakerActive()
      ? "missing_unassigned"
      : "missing_target";
    if (ev.altKey && ev.shiftKey) {
      if (allEligibleOrdinals.length === 0) {
        toast.info("当前视图没有可识别的片段", 2200);
        return;
      }
      triggerBatchStt(batchScope, null, allEligibleOrdinals, { force: true });
      return;
    }
    if (ev.altKey) {
      if (missingOrdinals.length === 0) {
        toast.info("当前视图全部片段已有台词", 2200);
        return;
      }
      triggerBatchStt(batchScope, null, missingOrdinals);
      return;
    }
    if (curSeg && !curSeg.stt_pending) {
      triggerBatchStt("current", curSeg.ordinal);
    }
  }

  // ==========================================================================
  // Unified SSE Event Handling & Cached Terminal Event Replay
  // ==========================================================================

  function findSegmentIndexForEvent(ev) {
    const segs = state.detail?.segments;
    if (!Array.isArray(segs) || !ev) return -1;
    const evFile = normSttPath(ev.audio_file);
    const evOrd = ev.ordinal != null && String(ev.ordinal).trim() !== "" ? Number(ev.ordinal) : NaN;
    const hasOrd = Number.isFinite(evOrd);
    const matchOrd = (s) => s?.ordinal != null && String(s.ordinal).trim() !== "" && Number(s.ordinal) === evOrd;

    if (evFile) {
      const matchAll = (pred) => {
        const indices = [];
        for (let i = 0; i < segs.length; i += 1) {
          if (segs[i] && pred(segs[i])) indices.push(i);
        }
        return indices;
      };
      const byExact = matchAll(
        (s) =>
          normSttPath(s.relative) === evFile ||
          normSttPath(s.audio_file) === evFile ||
          normSttPath(s.file) === evFile ||
          normSttPath(s.path) === evFile
      );
      if (hasOrd && byExact.length) {
        const hit = byExact.find((i) => matchOrd(segs[i]));
        if (hit !== undefined) return hit;
      }

      const suffix = evFile.startsWith("/") ? evFile : `/${evFile}`;
      const bySuffix = matchAll(
        (s) => normSttPath(s.path).endsWith(suffix) || normSttPath(s.relative).endsWith(suffix)
      );
      if (hasOrd && bySuffix.length) {
        const hit = bySuffix.find((i) => matchOrd(segs[i]));
        if (hit !== undefined) return hit;
      }

      const evBase = !evFile.includes("/") ? basename(evFile) : "";
      const byBase = evBase
        ? matchAll((s) => (s.filename || basename(s.relative || s.path || s.audio_file || "")) === evBase)
        : [];
      if (hasOrd && byBase.length) {
        const hit = byBase.find((i) => matchOrd(segs[i]));
        if (hit !== undefined) return hit;
      }

      if (byExact.length === 1) return byExact[0];
      if (byExact.length > 1) return -1;
      if (bySuffix.length === 1) return bySuffix[0];
      if (bySuffix.length > 1) return -1;
      if (evFile.includes("/")) return -1;
      if (byBase.length === 1) return byBase[0];
      return -1;
    }
    return hasOrd ? segs.findIndex(matchOrd) : -1;
  }

  function recordTerminalEvent(seg, evKey, eventSig, isEditField) {
    const keys = new Set([evKey]);
    if (seg) {
      keys.add(segKey(seg));
      keys.add(ordKey(seg.ordinal));
    }
    // Check every alias before mutating any of them. An unmatched file must
    // never settle a request merely because its old ordinal has been reused.
    for (const key of keys) {
      if (hasNewerPendingEdit(entries.get(key), eventSig, isEditField)) return false;
    }
    const termSeq = ++terminalEventSeq;
    for (const key of keys) {
      if (!key) continue;
      const rec = ensureRecord(key);
      rec.terminalSeq = termSeq;
      rec.startToken = 0;
      rec.startSig = "";
      rec.activeToken = 0;
      rec.editSig = "";
      rec.manual = false;
      rec.reqDraftSeq = null;
      syncRecord(key, rec);
    }
    return true;
  }

  function cancelRevisionGapSync() {
    if (revisionSyncTimer !== null) {
      window.clearTimeout(revisionSyncTimer);
      revisionSyncTimer = null;
    }
    revisionSyncReschedule = false;
  }

  function scheduleRevisionGapSync(targetBatch = state.currentBatch) {
    const batchName = String(targetBatch || "").trim();
    if (!batchName || state.currentBatch !== batchName || !state.detail) return;
    if (typeof svc.reloadAndMergeCurrentBatch !== "function") return;
    if (revisionSyncInFlight) {
      revisionSyncReschedule = true;
      return;
    }
    if (revisionSyncTimer !== null) return;
    revisionSyncTimer = window.setTimeout(() => {
      revisionSyncTimer = null;
      if (state.currentBatch !== batchName || !state.detail) return;
      if (state.batchSwitching || state.segmentOpBusy) return;
      const run = Promise.resolve(svc.reloadAndMergeCurrentBatch())
        .catch(() => false)
        .finally(() => {
          if (revisionSyncInFlight === run) revisionSyncInFlight = null;
          if (revisionSyncReschedule) {
            revisionSyncReschedule = false;
            if (state.currentBatch === batchName && !state.batchSwitching && !state.segmentOpBusy) {
              scheduleRevisionGapSync(batchName);
            }
          }
        });
      revisionSyncInFlight = run;
    }, 120);
  }

  // 单句 STT 事件仅在应用了该句更新且版本号严格 +1 时推进本地基线；
  // 遇到跳跃或 cancelled 时保留旧基线并触发防抖整批同步，防止跳过其他窗口的保存。
  function reconcileEventRevision(ev, { applied = false, cancelled = false } = {}) {
    if (!ev || !Object.prototype.hasOwnProperty.call(ev, "review_revision")) return;
    const evRev = svc.sync.normalizeRevision(ev.review_revision);
    if (evRev === null) return;
    const curRev = svc.sync.revision;
    if (applied && !cancelled && curRev !== null && evRev === curRev + 1) {
      svc.sync.setRevision(evRev, { monotonic: true });
      return;
    }
    const shouldSync = cancelled
      ? curRev === null || evRev > curRev
      : curRev === null || evRev > curRev + 1 || (!applied && evRev > curRev);
    if (shouldSync) {
      scheduleRevisionGapSync(ev.batch || state.currentBatch);
    }
  }

  function applyEditSttPayload(seg, ev, targetField, localSig, eventSig, { monotonicRevision = false } = {}) {
    const ordStr = String(seg.ordinal);
    const nextText = String(ev.text || "");
    const nextLang = ev.language ? String(ev.language).trim() : "";
    const nextLangSig = ev.language_sig || eventSig || localSig;
    const nextSttEditSig = ev.stt_edit_sig || eventSig || localSig;
    const srvRev = state.reviews[ordStr];

    if (monotonicRevision) {
      const samePartialTexts =
        targetField !== "partial_text" ||
        (!Array.isArray(ev.partial_texts)
          ? !Array.isArray(srvRev?.partial_texts)
          : JSON.stringify(srvRev?.partial_texts || null) === JSON.stringify(ev.partial_texts));
      const sameLang =
        !nextLang || (srvRev?.language === nextLang && editSigMatches(srvRev?.language_sig, nextLangSig));
      const sameSttSig = !nextSttEditSig || editSigMatches(srvRev?.stt_edit_sig, nextSttEditSig);
      const alreadyApplied = Boolean(
        srvRev &&
          (targetField === "revised_text"
            ? srvRev.revised_text === nextText && Boolean(srvRev.boundary_stt_auto)
            : srvRev.partial_text === nextText && Boolean(srvRev.partial_stt_auto) && samePartialTexts) &&
          sameLang &&
          sameSttSig
      );
      if (alreadyApplied) {
        reconcileEventRevision(ev, { applied: true });
        return state.reviews[ordStr];
      }
    }

    const rev =
      srvRev && typeof srvRev === "object" ? srvRev : { ordinal: seg.ordinal, filename: seg.filename };
    if (!rev.filename && seg.filename) rev.filename = seg.filename;
    if (targetField === "revised_text") {
      rev.revised_text = nextText;
      rev.boundary_stt_auto = true;
    } else if (targetField === "partial_text") {
      rev.partial_text = nextText;
      rev.partial_stt_auto = true;
      if (Array.isArray(ev.partial_texts)) rev.partial_texts = ev.partial_texts;
      else delete rev.partial_texts;
    }
    if (nextSttEditSig) rev.stt_edit_sig = nextSttEditSig;
    if (nextLang) {
      rev.language = nextLang;
      if (nextLangSig) rev.language_sig = nextLangSig;
    }
    state.reviews[ordStr] = rev;
    if (state.detail?.reviews && typeof state.detail.reviews === "object") {
      state.detail.reviews[ordStr] = JSON.parse(JSON.stringify(rev));
    }
    reconcileEventRevision(ev, { applied: true });
    return rev;
  }

  function applyRawSttPayload(seg, ev, { allowClearOverrides = true, monotonicRevision = false } = {}) {
    const segOrd = Number(seg.ordinal);
    const ordStr = String(seg.ordinal);
    const nextText = String(ev.text || "");
    seg.text = nextText;
    seg.raw_text = nextText;
    seg.whisper_text = nextText;
    if (seg.row && typeof seg.row === "object") {
      seg.row.text = nextText;
      seg.row.whisper_text = nextText;
    }
    if (ev.language) {
      seg.language = ev.language;
      if (seg.row && typeof seg.row === "object") seg.row.language = ev.language;
    }
    if (allowClearOverrides && (ev.cleared_revised_override === true || ev.cleared_auto_override === true)) {
      clearUneditedRevisedOverride(ordStr, segOrd, seg.filename, {
        clearAny: ev.cleared_revised_override === true,
      });
    }
    if (allowClearOverrides) {
      clearEmptyUneditedRevisedOverride(ordStr, segOrd, seg.filename, ev.cleared_empty_override === true, {
        clearRecentEmpty: !monotonicRevision,
      });
    }
    reconcileEventRevision(ev, { applied: true });
  }

  function hasNewerPendingEdit(rec, eventSig, isEditField) {
    if (!rec) return false;
    if (rec.editSig && (!isEditField || !editSigMatches(rec.editSig, eventSig))) return true;
    if (rec.startToken) {
      return rec.startSig ? !isEditField || !editSigMatches(rec.startSig, eventSig) : isEditField;
    }
    return Boolean(rec.activeToken && !rec.editSig && isEditField);
  }

  function finishLiveEventUi(isCurrent, indicatorMode = null, indicatorText = "") {
    svc.list.renderVirtualRows();
    if (isCurrent && indicatorMode !== null) {
      svc.setSaveIndicator(indicatorMode, indicatorText);
    }
    syncButton();
  }

  function refreshNeighborsIfNeeded(isCurrent) {
    const curSeg = svc.seg();
    if (curSeg && !isCurrent) {
      const curPath = curSeg.path || curSeg.file || curSeg.audio_file || "";
      if (curPath && deck.path === curPath) {
        deck.setNeighbors(svc.computeDeckNeighbors(curSeg));
      }
    }
  }

  function replayCachedEvents(
    detail,
    { mergedPendingDraftKey = "", recentSavedAppliedKeys = new Set(), reqStartTermSeq = null, reqStartTokenSeq = null } = {}
  ) {
    if (!entries.size && !terminalCache.size) return;
    // Error and cancellation events have no payload cache. Their sequence still
    // takes precedence over an older GET, unless another request has since begun.
    for (const seg of detail.segments || []) {
      const key = segKey(seg, detail.name);
      const rec = entries.get(key);
      if (!rec) continue;
      if (reqStartTokenSeq !== null && rec.activeToken > reqStartTokenSeq) {
        seg.stt_pending = true;
      } else if (reqStartTermSeq !== null && rec.terminalSeq > reqStartTermSeq) {
        if (rec.activeToken && !rec.startToken) seg.stt_pending = true;
        else if (!rec.editSig && !rec.startToken) seg.stt_pending = false;
      } else if (!seg.stt_pending && !rec.editSig && !rec.startToken && rec.activeToken > 0) {
        rec.activeToken = 0;
        syncRecord(key, rec);
      }
    }
    if (terminalCache.size === 0) return;
    const now = Date.now();
    const detailRev = svc.sync.normalizeRevision(detail.review_revision);
    for (const [k, cached] of [...terminalCache.entries()]) {
      const evRev = svc.sync.normalizeRevision(cached.ev?.review_revision);
      if (
        now - cached.ts > RECENT_CACHE_TTL_MS ||
        (cached.batch || cached.ev?.batch) !== detail.name ||
        (cached.ev.status !== "running" && detailRev !== null && evRev !== null && evRev <= detailRev) ||
        (cached.ev.status !== "running" && reqStartTermSeq !== null &&
          cached.terminalSeq != null && cached.terminalSeq <= reqStartTermSeq)
      ) {
        terminalCache.delete(k);
        continue;
      }
      const matchedIdx = findSegmentIndexForEvent(cached.ev);
      if (matchedIdx < 0) continue;

      const s = detail.segments[matchedIdx];
      const sOrd = Number(s.ordinal);
      const sKey = segKey(s);
      const rec = sKey ? entries.get(sKey) : null;
      const targetField = cached.ev.target_field || "text";
      if (
        rec?.startToken || rec?.activeToken || rec?.editSig ||
        (cached.terminalSeq != null && rec?.terminalSeq > cached.terminalSeq)
      ) {
        terminalCache.delete(k);
        continue;
      }
      const manualSeq = rec?.manualEditSeq || 0;
      const editedAfterEvent = cached.draftSeq != null && manualSeq > cached.draftSeq;
      const blockedByLocalManual =
        Boolean(cached.blockedManual) ||
        svc.sync.hasUnsavedTranscriptForOrd(sOrd) ||
        (mergedPendingDraftKey && sKey === mergedPendingDraftKey) ||
        (sKey && recentSavedAppliedKeys.has(sKey)) ||
        editedAfterEvent;

      if (targetField === "revised_text" || targetField === "partial_text") {
        const localSig = editSignature(svc.rev(s));
        const eventSig = cached.ev.edit_sig ?? cached.ev.audio_sig;
        const sigMatches = editSigMatches(localSig, eventSig);
        if (cached.ev.status === "running" && sigMatches) {
          s.stt_pending = true;
        } else if (cached.ev.status === "done") {
          if (sigMatches) {
            const srvRev = state.reviews[String(s.ordinal)];
            const isManualCached = Boolean(cached.manualTrigger) || cached.ev.auto === false;
            if (!blockedByLocalManual && !(!isManualCached && hasSavedManualEditText(srvRev))) {
              applyEditSttPayload(s, cached.ev, targetField, localSig, eventSig, { monotonicRevision: true });
            } else {
              reconcileEventRevision(cached.ev, { applied: false });
            }
            s.stt_pending = false;
          } else {
            reconcileEventRevision(cached.ev, { applied: false });
            if (!localSig) s.stt_pending = false;
          }
        } else if (cached.ev.status === "cancelled" || cached.ev.status === "error") {
          s.stt_pending = false;
          if (cached.ev.status === "cancelled") {
            reconcileEventRevision(cached.ev, { applied: false, cancelled: true });
          }
        }
      } else if (cached.ev.status === "running" && !s.text) {
        s.stt_pending = true;
      } else if (cached.ev.status === "done") {
        s.stt_pending = false;
        if (!blockedByLocalManual) {
          applyRawSttPayload(s, cached.ev, { allowClearOverrides: true, monotonicRevision: true });
        } else {
          reconcileEventRevision(cached.ev, { applied: false });
        }
      } else if (cached.ev.status === "error" || cached.ev.status === "cancelled") {
        s.stt_pending = false;
        if (cached.ev.status === "cancelled") {
          reconcileEventRevision(cached.ev, { applied: false, cancelled: true });
        }
      }
      terminalCache.delete(k);
    }
  }

  function handleEvent(ev) {
    if (!ev) return;
    const isTerminal = ev.status === "done" || ev.status === "error" || ev.status === "cancelled";
    const batchMatches = Boolean(
      state.detail &&
        (ev.batch === state.currentBatch ||
          (ev.batch_path && state.detail.path && String(ev.batch_path) === String(state.detail.path)))
    );
    if (!batchMatches) {
      if (isTerminal && ev.batch && ev.batch === state.loadingBatch) cacheTerminalEvent(ev);
      return;
    }

    const targetField = ev.target_field || "text";
    const isEditField = targetField === "revised_text" || targetField === "partial_text";
    const eventSig = ev.edit_sig ?? ev.audio_sig;
    const evKey = eventKeyOf(ev, state.currentBatch);
    const segIdx = findSegmentIndexForEvent(ev);
    const seg = segIdx < 0 ? null : state.detail.segments[segIdx];
    const sKey = segKey(seg);
    const rec = sKey ? entries.get(sKey) : null;
    const wasManualTrigger = Boolean(rec?.manual) || ev.auto === false;
    const reqDraftSeq = rec?.reqDraftSeq ?? undefined;
    if (isTerminal && !recordTerminalEvent(seg, evKey, eventSig, isEditField)) return;
    if (!seg) {
      cacheTerminalEvent(ev);
      return;
    }

    if (!isTerminal && hasNewerPendingEdit(rec, eventSig, isEditField)) return;
    const isCurrent = segIdx === state.currentSegIndex;

    if (isEditField) {
      const segOrd = Number(seg.ordinal);
      const curRev = state.reviews[String(seg.ordinal)];
      const localSig = editSignature(curRev);
      const sigMatches = editSigMatches(localSig, eventSig);

      if (ev.status === "running") {
        if (!sigMatches) return;
        deleteCachedForSeg(seg, seg.ordinal, evKey);
        if (sKey) {
          const liveRec = ensureRecord(sKey);
          if (!liveRec.editSig || !editSigMatches(liveRec.editSig, eventSig)) {
            liveRec.editSig = localSig;
            liveRec.manual = ev.auto === false;
          } else if (ev.auto === false && !liveRec.manual) {
            liveRec.manual = true;
          }
        }
        markRunning(seg);
        return finishLiveEventUi(isCurrent, "stt", "STT 识别中…");
      }

      if (ev.status === "cancelled") {
        deleteCachedForSeg(seg, seg.ordinal, evKey);
        seg.stt_pending = false;
        reconcileEventRevision(ev, { applied: false, cancelled: true });
        return finishLiveEventUi(isCurrent, !svc.sync.hasSaveTimer() ? "" : null, "就绪");
      }

      if (ev.status === "done") {
        seg.stt_pending = false;

        if (!sigMatches) {
          reconcileEventRevision(ev, { applied: false });
          return finishLiveEventUi(isCurrent, !svc.sync.hasSaveTimer() ? "" : null, "就绪");
        }

        const segManualSeq = rec?.manualEditSeq || 0;
        const hasUnsavedDraftOnSeg = svc.sync.hasUnsavedTranscriptForOrd(segOrd);
        const editedByDraftSeq =
          reqDraftSeq !== undefined
            ? (svc.sync.draftSeq !== reqDraftSeq &&
                state.transcriptDraftOrd != null &&
                Number(state.transcriptDraftOrd) === segOrd) ||
              segManualSeq > reqDraftSeq
            : segManualSeq > 0;
        const userEditedSinceRequest = hasUnsavedDraftOnSeg || editedByDraftSeq;
        const hasSavedManual = !wasManualTrigger && hasSavedManualEditText(curRev);

        if (userEditedSinceRequest || hasSavedManual) {
          cacheTerminalEvent(ev, { blockedManual: true });
          reconcileEventRevision(ev, { applied: false });
          svc.list.renderVirtualRows();
          if (userEditedSinceRequest && !svc.sync.hasSaveTimer()) {
            svc.sync.scheduleSave(150);
          } else if (isCurrent && !svc.sync.hasSaveTimer() && !svc.sync.isDirty()) {
            svc.setSaveIndicator("", "就绪");
          }
          syncButton();
          return;
        }

        cacheTerminalEvent(ev, { manualTrigger: wasManualTrigger });
        const rev = applyEditSttPayload(seg, ev, targetField, localSig, eventSig);
        svc.sync.deleteRecentSavedIfMatch(segOrd, seg.filename, { field: targetField });
        svc.list.syncCleanInlineEditFromSeg(seg, rev);
        refreshNeighborsIfNeeded(isCurrent);
        if (isCurrent) svc.renderSegmentLangPill(seg, rev);
        return finishLiveEventUi(isCurrent, "saved", "后台 STT 已更新");
      }

      if (ev.status === "error") {
        deleteCachedForSeg(seg, seg.ordinal, evKey);
        seg.stt_pending = false;
        return finishLiveEventUi(isCurrent && sigMatches, "error", "STT 失败");
      }
      return;
    }

    if (ev.status === "running") {
      deleteCachedForSeg(seg, seg.ordinal, evKey);
      markRunning(seg);
      return finishLiveEventUi(isCurrent, "stt", "STT 识别中…");
    }

    if (ev.status === "cancelled") {
      deleteCachedForSeg(seg, seg.ordinal, evKey);
      seg.stt_pending = false;
      reconcileEventRevision(ev, { applied: false, cancelled: true });
      return finishLiveEventUi(isCurrent, !svc.sync.hasSaveTimer() ? "" : null, "就绪");
    }

    if (ev.status === "done") {
      const segOrd = Number(seg.ordinal);
      const hasPendingManual = svc.sync.hasManualText(segOrd);
      cacheTerminalEvent(ev, { blockedManual: hasPendingManual });
      seg.stt_pending = false;
      applyRawSttPayload(seg, ev, { allowClearOverrides: !hasPendingManual });

      const latestRev = svc.rev(seg);
      svc.list.syncCleanInlineEditFromSeg(seg, latestRev);
      refreshNeighborsIfNeeded(isCurrent);

      let showSaved = false;
      if (isCurrent) {
        const isPartial = latestRev?.label === "partial";
        const hasManualRevision = Boolean(
          hasPendingManual ||
            (latestRev &&
              (isPartial ? Boolean(latestRev.partial_text) : Boolean(String(latestRev.revised_text ?? "").trim())))
        );
        const isInlineEditingCur = state.inlineEditOrd !== null && Number(state.inlineEditOrd) === segOrd;
        const isDirty = hasPendingManual || isInlineEditingCur || svc.sync.hasUnsavedTranscriptForOrd(segOrd);
        showSaved = !hasManualRevision && !isDirty;
        svc.renderSegmentLangPill(seg, latestRev);
      }
      return finishLiveEventUi(isCurrent, showSaved ? "saved" : null, "后台 STT 已更新");
    }

    if (ev.status === "error") {
      deleteCachedForSeg(seg, seg.ordinal, evKey);
      seg.stt_pending = false;
      finishLiveEventUi(isCurrent, "error", "STT 失败");
    }
  }

  return {
    editSignature,
    normalizeEditSig,
    editSigMatches,
    hasSavedManualEditText,
    segKey,
    ordKey,
    resolveKey,
    locateLiveSegByKey,
    isSegTranscriptEmpty,
    reconcileOnDetail,
    cancelAuto,
    clearPendingEdit,
    cancelForSegment,
    clearForUndo,
    clearAll,
    deleteCachedForSeg,
    invalidateEditTextForSigChange,
    recordManualEdit,
    getManualEditSeq,
    hasPendingForSegment,
    hasPendingForExport,
    hasAnyActiveOrPending,
    snapshotActiveTokens,
    reconcileReconnectPending,
    scheduleAutoEdit,
    scheduleAutoRawIfEmpty,
    rescheduleStalledAutoJobs,
    hasPendingAuto,
    flushPendingAuto,
    triggerBatchStt,
    handleToolbarClick,
    snapshotRequestCursor: () => ({ termSeq: terminalEventSeq, tokenSeq: reqSeq }),
    replayCachedEvents,
    handleEvent,
    syncButton,
    getEntry: (segOrKey) => entries.get(resolveKey(segOrKey)) || null,
    getTimerId: (segOrKey) => entries.get(resolveKey(segOrKey))?.timerId ?? undefined,
    getCachedEvent: (key) => terminalCache.get(key),
    setCachedEvent: (key, val) => terminalCache.set(key, val),
    hasCachedEvent: (key) => terminalCache.has(key),
    get timerCount() {
      return countRecords((r) => r.timerId !== null);
    },
    get pendingJobCount() {
      return countRecords((r) => r.job !== null);
    },
    get activePendingCount() {
      return countRecords((r) => Boolean(r.editSig));
    },
    get startingCount() {
      return countRecords((r) => r.startToken > 0);
    },
  };
}
