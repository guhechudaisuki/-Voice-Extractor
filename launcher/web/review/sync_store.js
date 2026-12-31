/**
 * Voice Extractor Studio — Unified Review Sync Store, Draft Protection & 409 3-Way Merge
 */

import { createSerialQueue } from "./command_queue.js";

export const MAX_REVIEW_CONFLICT_ATTEMPTS = 5;
export const DEFAULT_CONFLICT_RETRY_DELAYS = Object.freeze([60, 120, 220, 350]);

function cloneJson(val) {
  return JSON.parse(JSON.stringify(val));
}

function isReviewConflictError(err) {
  if (!err || Number(err.status) !== 409) return false;
  const code = err.code || err.data?.code || err.payload?.code || "";
  return code === "review_conflict";
}

export function normalizeAudioRel(raw) {
  return String(raw || "").replace(/\\/g, "/").replace(/^\.\//, "").trim();
}

export function resolveSegmentAudioRel(seg) {
  if (!seg || typeof seg !== "object") return "";
  const rel = normalizeAudioRel(seg.relative || seg.row?.audio_file || "");
  if (rel) return rel;
  return normalizeAudioRel(seg.audio_file || seg.path || seg.file || "");
}

export function attachSegmentIdentity(entry, seg) {
  if (!entry || typeof entry !== "object" || !seg || typeof seg !== "object") return entry;
  if (seg.ordinal != null) entry.ordinal = seg.ordinal;
  if (!entry.filename && seg.filename) entry.filename = seg.filename;
  const audioRel = resolveSegmentAudioRel(seg);
  if (audioRel) entry.audio_rel = audioRel;
  return entry;
}

function buildAmbiguousFilenames(segmentLists) {
  const relsByName = new Map();
  for (const segs of segmentLists || []) {
    for (const s of segs || []) {
      if (!s || typeof s !== "object") continue;
      const fname = String(s.filename || "").trim().toLowerCase();
      const rel = resolveSegmentAudioRel(s);
      if (!fname || !rel) continue;
      let set = relsByName.get(fname);
      if (!set) {
        set = new Set();
        relsByName.set(fname, set);
      }
      set.add(rel);
    }
  }
  const ambiguous = new Set();
  for (const [fname, set] of relsByName.entries()) {
    if (set.size > 1) ambiguous.add(fname);
  }
  return ambiguous;
}

function checkSegmentIdentity(localEntry, prevSeg, liveSeg, ambiguousFilenames) {
  if (!liveSeg || typeof liveSeg !== "object") return { matched: false, ambiguous: false };
  const localRel = normalizeAudioRel(localEntry?.audio_rel);
  const liveRel = resolveSegmentAudioRel(liveSeg);
  const prevRel = resolveSegmentAudioRel(prevSeg);
  const localFname = String(localEntry?.filename || "").trim();
  const liveFname = String(liveSeg.filename || "").trim();
  const localFnameKey = localFname.toLowerCase();
  const liveFnameKey = liveFname.toLowerCase();

  if (localRel && liveRel) {
    if (localRel !== liveRel) return { matched: false, ambiguous: false };
    if (localFname && liveFname && localFname !== liveFname) return { matched: false, ambiguous: false };
    return { matched: true, ambiguous: false };
  }
  if (!localRel) {
    if (
      (liveFnameKey && ambiguousFilenames.has(liveFnameKey)) ||
      (localFnameKey && ambiguousFilenames.has(localFnameKey))
    ) {
      return { matched: false, ambiguous: true };
    }
    if (prevRel && liveRel && prevRel !== liveRel) {
      return { matched: false, ambiguous: false };
    }
  }
  if (localFname && liveFname && localFname !== liveFname) {
    return { matched: false, ambiguous: false };
  }
  return { matched: true, ambiguous: false };
}

function checkSegmentTransitionIdentity(prevSeg, liveSeg, ambiguousFilenames) {
  if (!prevSeg || !liveSeg || typeof prevSeg !== "object" || typeof liveSeg !== "object") {
    return { matched: false, ambiguous: false };
  }
  const prevIdentity = {
    audio_rel: resolveSegmentAudioRel(prevSeg),
    filename: String(prevSeg.filename || "").trim(),
  };
  return checkSegmentIdentity(prevIdentity, prevSeg, liveSeg, ambiguousFilenames);
}

export function applyManualTextToReview(rev, isPartial, textVal) {
  if (isPartial) {
    rev.partial_text = textVal;
    delete rev.partial_texts;
    delete rev.partial_stt_auto;
  } else {
    rev.revised_text = textVal;
    delete rev.boundary_stt_auto;
  }
  return rev;
}

export function normalizeReviewRevision(raw) {
  return typeof raw === "number" && Number.isInteger(raw) && raw >= 0 ? raw : null;
}

export function snapshotMultiSelection(segs, selectedIndices, anchorIdx) {
  const list = Array.isArray(segs) ? segs : [];
  const items = [];
  const seen = new Set();
  for (const idx of selectedIndices) {
    const s = list[idx];
    if (!s || s.ordinal == null) continue;
    const ordinal = Number(s.ordinal);
    const audioRel = resolveSegmentAudioRel(s);
    const filename = String(s.filename || "").trim();
    const dedupKey = `${ordinal}\0${audioRel}\0${filename}`;
    if (seen.has(dedupKey)) continue;
    seen.add(dedupKey);
    items.push({ ordinal, audioRel, filename });
  }
  const anchorSeg = anchorIdx >= 0 && list[anchorIdx]?.ordinal != null ? list[anchorIdx] : null;
  const anchor = anchorSeg
    ? {
        ordinal: Number(anchorSeg.ordinal),
        audioRel: resolveSegmentAudioRel(anchorSeg),
        filename: String(anchorSeg.filename || "").trim(),
      }
    : null;
  return { items, anchor, prevSegs: list };
}

export function restoreMultiSelection(
  state,
  nextSegs,
  snap,
  canSelectSeg,
  { preserveSoloAnchor = false } = {}
) {
  state.selectedSegIndices.clear();
  state.lastAnchorSegIdx = -1;
  if (!snap) return;
  const items = Array.isArray(snap.items) ? snap.items : [];
  const anchor = snap.anchor || null;
  if (items.length === 0 && (!preserveSoloAnchor || !anchor)) return;

  const list = Array.isArray(nextSegs) ? nextSegs : [];
  const byAudioRel = new Map();
  const ordToIdx = new Map();
  for (let i = 0; i < list.length; i++) {
    const s = list[i];
    if (!s) continue;
    if (s.ordinal != null) ordToIdx.set(Number(s.ordinal), i);
    const rel = resolveSegmentAudioRel(s);
    if (rel) {
      let bucket = byAudioRel.get(rel);
      if (!bucket) {
        bucket = [];
        byAudioRel.set(rel, bucket);
      }
      bucket.push(i);
    }
  }
  const ambiguousFilenames = buildAmbiguousFilenames([snap.prevSegs || [], list]);

  const matchSnapItemIndex = (item) => {
    if (!item || typeof item !== "object") return -1;
    const wantRel = normalizeAudioRel(item.audioRel);
    const wantOrd = Number(item.ordinal);
    const wantFname = String(item.filename || "").trim();
    const wantFnameKey = wantFname.toLowerCase();

    if (wantRel) {
      const candidates = byAudioRel.get(wantRel);
      if (!candidates || !candidates.length) return -1;
      if (candidates.length === 1) return candidates[0];
      if (Number.isFinite(wantOrd)) {
        const sameOrd = candidates.find((idx) => Number(list[idx]?.ordinal) === wantOrd);
        if (sameOrd !== undefined) return sameOrd;
      }
      return -1;
    }

    if (wantFnameKey && ambiguousFilenames.has(wantFnameKey)) return -1;
    if (!Number.isFinite(wantOrd)) return -1;
    const mapped = ordToIdx.get(wantOrd);
    if (mapped === undefined) return -1;
    const cand = list[mapped];
    const candFname = String(cand?.filename || "").trim();
    const candFnameKey = candFname.toLowerCase();
    if (candFnameKey && ambiguousFilenames.has(candFnameKey)) return -1;
    if (wantFname && candFname && wantFname !== candFname) return -1;
    return mapped;
  };

  for (const item of items) {
    const mapped = matchSnapItemIndex(item);
    if (mapped >= 0 && canSelectSeg(list[mapped])) {
      state.selectedSegIndices.add(mapped);
    }
  }
  const mappedAnchor = matchSnapItemIndex(anchor);
  const canRestoreAnchor =
    mappedAnchor >= 0 &&
    (state.selectedSegIndices.size > 0 || (preserveSoloAnchor && items.length === 0));
  if (canRestoreAnchor && canSelectSeg(list[mappedAnchor])) {
    state.lastAnchorSegIdx = mappedAnchor;
  }
}

function hasNewServerContent(baseEntry, srvEntry, stt) {
  if (!srvEntry) return false;
  const sig = stt.editSignature(srvEntry);
  if (sig && sig !== stt.editSignature(baseEntry)) return true;
  const fields = [
    "revised_text", "partial_text", "partial_texts", "notes", "language", "language_sig", "stt_edit_sig", "trim",
  ];
  return fields.some((field) => {
    const value = srvEntry[field];
    if (value == null || !Object.hasOwn(srvEntry, field)) return false;
    if (field !== "revised_text" && field !== "partial_text") {
      if (typeof value === "string" && !value.trim()) return false;
      if (typeof value === "object" && !Object.keys(value).length) return false;
    }
    return JSON.stringify(value) !== JSON.stringify(baseEntry?.[field]);
  });
}

function preserveServerAutoText(localEntry, baseEntry, srvEntry, stt) {
  const localEditSig = stt.editSignature(localEntry);
  const sameEditSig = stt.editSigMatches(localEditSig, stt.editSignature(srvEntry));
  if (sameEditSig && localEditSig) {
    if (srvEntry.language && srvEntry.language_sig && stt.editSigMatches(localEditSig, srvEntry.language_sig)) {
      localEntry.language = srvEntry.language;
      localEntry.language_sig = srvEntry.language_sig;
    }
    if (srvEntry.stt_edit_sig && stt.editSigMatches(localEditSig, srvEntry.stt_edit_sig)) {
      localEntry.stt_edit_sig = srvEntry.stt_edit_sig;
    }
  }
  if (localEntry.label === "partial") {
    if (
      srvEntry.label === "partial" &&
      localEntry.partial_text === baseEntry?.partial_text &&
      srvEntry.partial_text !== baseEntry?.partial_text &&
      sameEditSig
    ) {
      if (srvEntry.partial_text !== undefined) {
        localEntry.partial_text = srvEntry.partial_text;
      }
      if (srvEntry.partial_stt_auto) {
        localEntry.partial_stt_auto = true;
      } else {
        delete localEntry.partial_stt_auto;
      }
      if (Array.isArray(srvEntry.partial_texts)) {
        localEntry.partial_texts = cloneJson(srvEntry.partial_texts);
      } else {
        delete localEntry.partial_texts;
      }
    }
    return;
  }
  if (
    localEntry.revised_text === baseEntry?.revised_text &&
    srvEntry.revised_text !== baseEntry?.revised_text &&
    (!srvEntry.boundary_stt_auto || sameEditSig)
  ) {
    if (srvEntry.revised_text !== undefined) {
      localEntry.revised_text = srvEntry.revised_text;
      if (srvEntry.boundary_stt_auto) {
        localEntry.boundary_stt_auto = true;
      } else {
        delete localEntry.boundary_stt_auto;
      }
    } else {
      delete localEntry.revised_text;
      delete localEntry.boundary_stt_auto;
      if (!localEditSig) delete localEntry.stt_edit_sig;
    }
  }
}

function overlayLocalTextFields(target, localEntry, isPartial) {
  if (isPartial) {
    if (localEntry && Object.prototype.hasOwnProperty.call(localEntry, "partial_text")) {
      target.partial_text = localEntry.partial_text;
    } else {
      delete target.partial_text;
    }
    if (localEntry && Array.isArray(localEntry.partial_texts)) {
      target.partial_texts = cloneJson(localEntry.partial_texts);
    } else {
      delete target.partial_texts;
    }
    if (localEntry?.partial_stt_auto) {
      target.partial_stt_auto = true;
    } else {
      delete target.partial_stt_auto;
    }
    return;
  }
  if (localEntry && Object.prototype.hasOwnProperty.call(localEntry, "revised_text")) {
    target.revised_text = localEntry.revised_text;
  } else {
    delete target.revised_text;
  }
  if (localEntry?.boundary_stt_auto) {
    target.boundary_stt_auto = true;
  } else {
    delete target.boundary_stt_auto;
  }
}

export function createSyncStore(svc) {
  const { state, deck, ctx } = svc;
  const { api, toast } = ctx;

  const saveQueue = createSerialQueue();
  const dirtyVersions = new Map();
  const deletedIdentities = new Map();
  const manualVersions = new Map();
  const manualEditSeqs = new Map();
  const recentSaved = new Map();

  let dirtySeq = 0;
  let savedSeq = 0;
  let saveSeq = 0;
  let manualEditCounter = 0;
  let revision = null;
  let saveTimer = null;
  let dirtyOrd = null;
  let draftOrd = null;
  let draftSeq = 0;
  let draftSavedSeq = 0;

  Object.defineProperties(state, {
    saving: { get: () => saveQueue.pending > 0, enumerable: true, configurable: true },
    saveTimer: { get: () => saveTimer, enumerable: true, configurable: true },
    reviewRevision: { get: () => revision, enumerable: true, configurable: true },
    reviewDirtySeq: { get: () => dirtySeq, enumerable: true, configurable: true },
    transcriptDraftOrd: { get: () => draftOrd, enumerable: true, configurable: true },
  });

  function setRevision(raw, { monotonic = false } = {}) {
    const next = normalizeReviewRevision(raw);
    if (next !== null && (!monotonic || revision === null || next > revision)) {
      revision = next;
    }
    return revision;
  }

  function clearRevision() {
    revision = null;
  }

  function cancelSaveTimer() {
    if (saveTimer !== null) {
      window.clearTimeout(saveTimer);
      saveTimer = null;
    }
  }

  function isOrdDirty(ord) {
    return dirtyVersions.has(Number(ord));
  }

  function hasManualText(ord) {
    return manualVersions.has(Number(ord));
  }

  function getManualVersion(ord) {
    const ordNum = Number(ord);
    return Number.isFinite(ordNum) ? manualVersions.get(ordNum) || 0 : 0;
  }

  function getManualEditSeq(ord) {
    const ordNum = Number(ord);
    return Number.isFinite(ordNum) ? manualEditSeqs.get(ordNum) || 0 : 0;
  }

  function isInlineEditDirtyForOrd(ordNum) {
    if (!Number.isFinite(ordNum) || state.inlineEditOrd === null) return false;
    if (Number(state.inlineEditOrd) !== ordNum) return false;
    const inlineEl = svc.list.getActiveInlineEditEl();
    const liveVal = inlineEl ? inlineEl.value : state.inlineEditDraftVal;
    return liveVal !== state.inlineEditInitialVal;
  }

  function isBottomTranscriptDirtyForOrd(ordNum) {
    if (!Number.isFinite(ordNum) || state.bottomTranscriptOrd === null) return false;
    if (Number(state.bottomTranscriptOrd) !== ordNum) return false;
    return Boolean(state.bottomTranscriptDirty);
  }

  function hasUnsavedTranscriptForOrd(ord) {
    const ordNum = Number(ord);
    if (!Number.isFinite(ordNum)) return false;
    return Boolean(
      isInlineEditDirtyForOrd(ordNum) ||
        isBottomTranscriptDirtyForOrd(ordNum) ||
        manualVersions.has(ordNum) ||
        (dirtyOrd !== null && Number(dirtyOrd) === ordNum) ||
        (draftSeq > draftSavedSeq && draftOrd !== null && Number(draftOrd) === ordNum)
    );
  }

  function markDirty(ords = null) {
    dirtySeq += 1;
    const seq = dirtySeq;
    if (ords !== null && ords !== undefined) {
      const list = Array.isArray(ords) || ords instanceof Set ? ords : [ords];
      let segmentsByOrdinal;
      for (const rawOrd of list) {
        const ordNum = Number(rawOrd);
        if (!Number.isFinite(ordNum)) continue;
        if (seq >= (dirtyVersions.get(ordNum) || 0)) {
          dirtyVersions.set(ordNum, seq);
          if (state.reviews[ordNum]) {
            deletedIdentities.delete(ordNum);
          } else {
            segmentsByOrdinal ??= new Map((state.detail?.segments || []).map((s) => [Number(s.ordinal), s]));
            deletedIdentities.set(ordNum, svc.stt.segKey(segmentsByOrdinal.get(ordNum)));
          }
        }
      }
    }
    return seq;
  }

  function clearDirtyUpTo(snapshotDirtySeq) {
    for (const [ord, ver] of [...dirtyVersions.entries()]) {
      if (ver <= snapshotDirtySeq) {
        dirtyVersions.delete(ord);
        deletedIdentities.delete(ord);
      }
    }
  }

  function markManualTextDirty(ord, seq = dirtySeq) {
    const ordNum = Number(ord);
    if (!Number.isFinite(ordNum)) return;
    if (seq >= (manualVersions.get(ordNum) || 0)) {
      manualVersions.set(ordNum, seq);
    }
    manualEditCounter += 1;
    manualEditSeqs.set(ordNum, manualEditCounter);
  }

  function recordTranscriptDraft(ord) {
    draftSeq += 1;
    draftOrd = ord;
    return draftSeq;
  }

  function clearTranscriptDirty() {
    dirtyOrd = null;
  }

  function isDirty() {
    return dirtySeq > savedSeq || manualVersions.size > 0 || dirtyVersions.size > 0;
  }

  function clearManualTranscriptTracking(ordNum, { fields = null } = {}) {
    if (!Number.isFinite(ordNum)) return;
    manualVersions.delete(ordNum);
    if (dirtyOrd !== null && Number(dirtyOrd) === ordNum) dirtyOrd = null;
    if (draftOrd !== null && Number(draftOrd) === ordNum) draftOrd = null;
    for (const [recentKey, entry] of [...recentSaved.entries()]) {
      if (entry && Number(entry.ordinal) === ordNum && (!fields || fields.includes(entry.field))) {
        recentSaved.delete(recentKey);
      }
    }
  }

  function deleteRecentSavedIfMatch(ordNum, filename, { field = null, onlyEmpty = false } = {}) {
    const key = `${ordNum}\0${String(filename || "")}`;
    const existing = recentSaved.get(key);
    if (!existing) return;
    if (field && existing.field !== field) return;
    if (onlyEmpty && String(existing.value ?? "").trim() !== "") return;
    recentSaved.delete(key);
  }

  function resetAllTracking({ clearRev = false } = {}) {
    dirtyOrd = null;
    draftOrd = null;
    draftSavedSeq = draftSeq;
    savedSeq = dirtySeq;
    if (clearRev) {
      revision = null;
      manualEditSeqs.clear();
    }
    dirtyVersions.clear();
    deletedIdentities.clear();
    recentSaved.clear();
    manualVersions.clear();
  }

  function resetDraftForUndo() {
    cancelSaveTimer();
    dirtyOrd = null;
    draftOrd = null;
    draftSeq += 1;
    draftSavedSeq = draftSeq;
    return draftSeq;
  }

  function clearOrdForUndo(ordNum, { clearManual = false } = {}) {
    if (!Number.isFinite(ordNum)) return;
    if (clearManual) manualVersions.delete(ordNum);
    for (const [recentKey, entry] of [...recentSaved.entries()]) {
      if (entry && Number(entry.ordinal) === ordNum) {
        recentSaved.delete(recentKey);
      }
    }
  }

  function capturePendingDraftBeforeApply(prevSegs, { batchChanged, discardLocalDraft }) {
    const hasUnsavedTranscript = draftSeq > draftSavedSeq;
    if (batchChanged || discardLocalDraft || !hasUnsavedTranscript) return null;
    const targetOrd = draftOrd ?? dirtyOrd;
    if (targetOrd === null || targetOrd === undefined) return null;
    const dirtyKey = String(targetOrd);
    const localRev = state.reviews[dirtyKey];
    if (!localRev || typeof localRev !== "object") return null;
    const prevSeg = (prevSegs || []).find((s) => Number(s.ordinal) === Number(targetOrd));
    const draftEntry = cloneJson(localRev);
    if (prevSeg) attachSegmentIdentity(draftEntry, prevSeg);
    return {
      ordinal: Number(targetOrd),
      key: dirtyKey,
      entry: draftEntry,
      hadTimer: saveTimer !== null,
      hasUnsavedTranscript,
      draftSeq,
    };
  }

  function reapplyRecentAndPendingDraft(
    detail,
    pendingDraft,
    { batchChanged, discardLocalDraft, requestSaveSeq }
  ) {
    dirtyOrd = null;
    if (batchChanged || discardLocalDraft) {
      svc.list.clearInlineEditState();
      svc.list.clearBottomTranscriptState?.();
      resetAllTracking();
      return { recentSavedAppliedKeys: new Set(), mergedPendingDraftKey: "" };
    }

    const recentSavedAppliedKeys = new Set();
    let mergedPendingDraftKey = "";

    if (
      requestSaveSeq !== null &&
      requestSaveSeq !== undefined &&
      saveSeq > requestSaveSeq &&
      recentSaved.size > 0
    ) {
      const segByKey = new Map();
      for (const s of detail.segments || []) {
        if (s && s.ordinal != null) {
          segByKey.set(`${Number(s.ordinal)}\0${String(s.filename || "")}`, s);
        }
      }
      for (const entry of recentSaved.values()) {
        if (!entry || entry.saveSeq <= requestSaveSeq) continue;
        const targetSeg = segByKey.get(`${Number(entry.ordinal)}\0${String(entry.filename || "")}`);
        if (!targetSeg) continue;
        const targetRel = resolveSegmentAudioRel(targetSeg);
        if (entry.audioRel && targetRel && entry.audioRel !== targetRel) continue;
        const sKey = svc.stt.segKey(targetSeg);
        if (sKey) recentSavedAppliedKeys.add(sKey);
        const key = String(targetSeg.ordinal);
        const srvRev =
          state.reviews[key] && typeof state.reviews[key] === "object"
            ? state.reviews[key]
            : attachSegmentIdentity({ ordinal: targetSeg.ordinal, filename: targetSeg.filename }, targetSeg);
        if (entry.value !== undefined && srvRev[entry.field] !== entry.value) {
          state.reviews[key] = applyManualTextToReview(
            attachSegmentIdentity({ ...srvRev }, targetSeg),
            entry.field === "partial_text",
            entry.value
          );
        }
      }
    }

    if (pendingDraft) {
      const draftRel = normalizeAudioRel(pendingDraft.entry.audio_rel);
      const ambiguousNames = buildAmbiguousFilenames([detail.segments || []]);
      const targetSeg = (detail.segments || []).find((s) => {
        if (Number(s.ordinal) !== pendingDraft.ordinal) return false;
        const segRel = resolveSegmentAudioRel(s);
        if (draftRel && segRel) return draftRel === segRel;
        if (!draftRel && s.filename && ambiguousNames.has(String(s.filename).trim().toLowerCase())) return false;
        return !pendingDraft.entry.filename || s.filename === pendingDraft.entry.filename;
      });
      if (targetSeg) {
        const srvRev = state.reviews[pendingDraft.key] ||
          attachSegmentIdentity({ ordinal: targetSeg.ordinal, filename: targetSeg.filename }, targetSeg);
        const isPartial = srvRev.label === "partial" || pendingDraft.entry.label === "partial";
        const field = isPartial ? "partial_text" : "revised_text";
        const localVal = pendingDraft.entry[field];
        const srvVal = srvRev[field];
        if (localVal !== undefined) {
          mergedPendingDraftKey = svc.stt.segKey(targetSeg);
        }
        if (localVal !== undefined && localVal !== srvVal) {
          state.reviews[pendingDraft.key] = applyManualTextToReview(
            attachSegmentIdentity({ ...srvRev }, targetSeg),
            isPartial,
            localVal
          );
          dirtyOrd = pendingDraft.ordinal;
          draftOrd = pendingDraft.ordinal;
          const seq = markDirty(pendingDraft.ordinal);
          markManualTextDirty(pendingDraft.ordinal, seq);
          scheduleSave(350);
        } else if (pendingDraft.hasUnsavedTranscript) {
          draftSavedSeq = Math.max(draftSavedSeq, pendingDraft.draftSeq);
          if (draftSeq === draftSavedSeq) draftOrd = null;
        }
      } else {
        if (pendingDraft.hasUnsavedTranscript || pendingDraft.hadTimer) {
          const sameOrdSeg = (detail.segments || []).find((s) => Number(s.ordinal) === pendingDraft.ordinal);
          toast.warn(
            sameOrdSeg
              ? `#${svc.padOrd(pendingDraft.ordinal)} 已变更为其他音频文件，未保存的台词草稿未覆盖到新片段`
              : `#${svc.padOrd(pendingDraft.ordinal)} 已被更新或移除，未保存的台词草稿未覆盖到新片段`,
            4200
          );
        }
        draftSavedSeq = Math.max(draftSavedSeq, pendingDraft.draftSeq);
        if (draftSeq === draftSavedSeq) draftOrd = null;
      }
    }

    return { recentSavedAppliedKeys, mergedPendingDraftKey };
  }

  function scheduleSave(delayMs = 350) {
    if (svc.isRegroupPending()) return;
    cancelSaveTimer();
    svc.setSaveIndicator("saving", "保存中…");
    saveTimer = window.setTimeout(() => {
      saveTimer = null;
      saveNow(true);
    }, delayMs);
  }

  function mergeReviewsThreeWay(latestDetail, nextSegments) {
    const baseReviews =
      state.detail?.reviews && typeof state.detail.reviews === "object" ? state.detail.reviews : {};
    const localReviews = state.reviews && typeof state.reviews === "object" ? state.reviews : {};
    const serverReviews =
      latestDetail.reviews && typeof latestDetail.reviews === "object"
        ? cloneJson(latestDetail.reviews)
        : {};
    const mergedReviews = cloneJson(serverReviews);

    const prevSegments = Array.isArray(state.detail?.segments) ? state.detail.segments : [];
    const prevSegByOrd = new Map();
    for (const s of prevSegments) {
      if (s && s.ordinal != null) prevSegByOrd.set(Number(s.ordinal), s);
    }

    const liveSegByOrd = new Map();
    for (const s of nextSegments) {
      if (s && s.ordinal != null) liveSegByOrd.set(Number(s.ordinal), s);
    }
    const ambiguousFilenames = buildAmbiguousFilenames([prevSegments, nextSegments]);

    const activeInlineOrd =
      state.inlineEditOrd !== null && Number.isFinite(Number(state.inlineEditOrd))
        ? Number(state.inlineEditOrd)
        : null;
    const hasOpenInlineEdit = activeInlineOrd !== null;
    const hasDirtyInlineEdit = Boolean(hasOpenInlineEdit && isInlineEditDirtyForOrd(activeInlineOrd));

    const localDirtyOrds = new Set([...dirtyVersions.keys(), ...manualVersions.keys()]);
    if (dirtyOrd !== null && dirtyOrd !== undefined && Number.isFinite(Number(dirtyOrd))) {
      localDirtyOrds.add(Number(dirtyOrd));
    }
    if (draftSeq > draftSavedSeq && draftOrd !== null && draftOrd !== undefined && Number.isFinite(Number(draftOrd))) {
      localDirtyOrds.add(Number(draftOrd));
    }

    let droppedCount = 0;
    let ambiguousCount = 0;
    let appliedLocalCount = 0;

    for (const ordNum of localDirtyOrds) {
      const key = String(ordNum);
      const liveSeg = liveSegByOrd.get(ordNum);
      const prevSeg = prevSegByOrd.get(ordNum);
      const hasLocal = Object.prototype.hasOwnProperty.call(localReviews, key);
      const localEntry =
        hasLocal && localReviews[key] && typeof localReviews[key] === "object"
          ? cloneJson(localReviews[key])
          : undefined;

      let changedFile = false;
      let ambiguousIdentity = false;
      if (localEntry === undefined) {
        changedFile = deletedIdentities.has(ordNum) && deletedIdentities.get(ordNum) !== svc.stt.segKey(liveSeg);
      } else {
        const idCheck = checkSegmentIdentity(localEntry, prevSeg, liveSeg, ambiguousFilenames);
        changedFile = !idCheck.matched;
        ambiguousIdentity = idCheck.ambiguous;
      }
      if (!liveSeg || changedFile) {
        dirtyVersions.delete(ordNum);
        deletedIdentities.delete(ordNum);
        clearManualTranscriptTracking(ordNum);
        droppedCount += 1;
        if (ambiguousIdentity) ambiguousCount += 1;
        continue;
      }

      const baseEntry = baseReviews[key] && typeof baseReviews[key] === "object" ? baseReviews[key] : null;
      const srvEntry = serverReviews[key] && typeof serverReviews[key] === "object" ? serverReviews[key] : null;
      if (localEntry === undefined) {
        if (hasNewServerContent(baseEntry, srvEntry, svc.stt)) {
          // Removing a partial label changes its audio signature. Only standalone drafts
          // survive both server validation and automatic transcript reconciliation.
          const draft = mergedReviews[key];
          const standalone = draft.revised_text != null || draft.boundary_adjust != null || draft.notes != null;
          if (draft.label !== "partial" && standalone) {
            delete draft.label;
          }
          clearManualTranscriptTracking(ordNum);
          deletedIdentities.delete(ordNum);
        } else {
          delete mergedReviews[key];
        }
        appliedLocalCount += 1;
        continue;
      }

      attachSegmentIdentity(localEntry, liveSeg);

      if (!hasUnsavedTranscriptForOrd(ordNum) && srvEntry) {
        preserveServerAutoText(localEntry, baseEntry, srvEntry, svc.stt);
      }

      if (svc.seed.isSeedBlockedLabel(localEntry.label) && state.seedOverrides[key] !== true) {
        if (liveSeg.seed_auto === true) liveSeg._seedAutoBeforeWrong = true;
        if (Object.prototype.hasOwnProperty.call(liveSeg, "seed_auto")) liveSeg.seed_auto = false;
        liveSeg.is_seed = false;
      }

      mergedReviews[key] = localEntry;
      appliedLocalCount += 1;
    }

    // 仅当打开行内编辑时原本就存在本地已保存台词覆盖（inlineEditHadOverride）且音频身份一致，才保护原覆盖稿不被背景刷新覆写；
    // 无本地覆盖（未标注或仅标签）的输入中草稿绝不覆盖或删除服务端最新台词，避免连续 409 把旧服务端稿写回覆盖新稿。
    if (
      hasDirtyInlineEdit &&
      state.inlineEditHadOverride &&
      !localDirtyOrds.has(activeInlineOrd) &&
      liveSegByOrd.has(activeInlineOrd)
    ) {
      const key = String(activeInlineOrd);
      const localEntry =
        Object.prototype.hasOwnProperty.call(localReviews, key) &&
        localReviews[key] &&
        typeof localReviews[key] === "object"
          ? localReviews[key]
          : null;
      const srvEntry = mergedReviews[key] && typeof mergedReviews[key] === "object" ? mergedReviews[key] : null;
      const prevSeg = prevSegByOrd.get(activeInlineOrd) || null;
      const liveSeg = liveSegByOrd.get(activeInlineOrd);
      const prevIdCheck = checkSegmentTransitionIdentity(prevSeg, liveSeg, ambiguousFilenames);
      const entryIdCheck = localEntry
        ? checkSegmentIdentity(localEntry, prevSeg, liveSeg, ambiguousFilenames)
        : prevIdCheck;
      const isPartial = Boolean(localEntry && (localEntry.label ?? srvEntry?.label) === "partial");
      const textField = isPartial ? "partial_text" : "revised_text";
      if (
        prevIdCheck.matched &&
        entryIdCheck.matched &&
        localEntry &&
        srvEntry &&
        Object.prototype.hasOwnProperty.call(localEntry, textField)
      ) {
        const nextEntry = cloneJson(srvEntry);
        overlayLocalTextFields(nextEntry, localEntry, isPartial);
        const resolvedEntry = svc.hasDraftPayload(nextEntry) ? attachSegmentIdentity(nextEntry, liveSeg) : undefined;
        if (JSON.stringify(resolvedEntry ?? null) !== JSON.stringify(srvEntry ?? null)) {
          if (resolvedEntry === undefined) delete mergedReviews[key];
          else mergedReviews[key] = resolvedEntry;
          markDirty(activeInlineOrd);
          appliedLocalCount += 1;
        }
      }
    }

    return {
      serverReviews,
      mergedReviews,
      liveSegByOrd,
      ambiguousFilenames,
      activeInlineOrd,
      hasOpenInlineEdit,
      hasDirtyInlineEdit,
      droppedCount,
      ambiguousCount,
      appliedLocalCount,
    };
  }

  function mergeServerDetail(
    latestDetail,
    {
      keepSpeaker = true, keepOrdinal = null, preserveUndo = true, preserveSelection = true,
      reqStartTermSeq = null, reqStartTokenSeq = null,
    } = {}
  ) {
    if (!latestDetail || typeof latestDetail !== "object") {
      return {
        mergedReviews: cloneJson(state.reviews || {}),
        hasLocalDirty: isDirty(),
        droppedCount: 0,
        ambiguousCount: 0,
      };
    }

    const nextSegments = Array.isArray(latestDetail.segments)
      ? latestDetail.segments
      : Array.isArray(state.detail?.segments)
      ? state.detail.segments
      : [];
    const nextSpeakers = Array.isArray(latestDetail.speakers)
      ? latestDetail.speakers
      : Array.isArray(state.detail?.speakers)
      ? state.detail.speakers
      : [];

    const {
      serverReviews,
      mergedReviews,
      liveSegByOrd,
      ambiguousFilenames,
      activeInlineOrd,
      hasOpenInlineEdit,
      hasDirtyInlineEdit,
      droppedCount,
      ambiguousCount,
      appliedLocalCount,
    } = mergeReviewsThreeWay(latestDetail, nextSegments);

    const prevStructureRev = state.detail?.structure_revision ?? null;
    const nextStructureRev = Object.prototype.hasOwnProperty.call(latestDetail, "structure_revision")
      ? latestDetail.structure_revision ?? null
      : prevStructureRev;
    const prevBatchName = state.currentBatch;
    const nextBatchName = latestDetail.name || prevBatchName;
    const batchChanged = Boolean(nextBatchName && prevBatchName && nextBatchName !== prevBatchName);
    const structureChanged = prevStructureRev !== nextStructureRev;

    const prevSegsBeforeMerge = Array.isArray(state.detail?.segments) ? state.detail.segments : [];
    const selectionSnap = preserveSelection
      ? snapshotMultiSelection(prevSegsBeforeMerge, state.selectedSegIndices, state.lastAnchorSegIdx)
      : null;

    const prevSegIdx = state.currentSegIndex;
    const curSegBefore = svc.seg();
    const prevOrdBefore = curSegBefore?.ordinal != null ? Number(curSegBefore.ordinal) : null;
    const prevAudioPath = curSegBefore ? String(curSegBefore.path || curSegBefore.file || curSegBefore.audio_file || "") : "";
    const prevRelPath = curSegBefore ? String(curSegBefore.relative || "") : "";
    const targetKeepOrd = keepOrdinal ?? (curSegBefore ? curSegBefore.ordinal : null);

    const syncedDetail = {
      ...(state.detail && typeof state.detail === "object" ? state.detail : {}),
      ...latestDetail,
      segments: nextSegments,
      speakers: nextSpeakers,
      reviews: serverReviews,
    };

    state.detailReqSeq += 1;
    state.detail = syncedDetail;
    state.reviews = mergedReviews;
    svc.stt.reconcileOnDetail(prevSegsBeforeMerge, nextSegments, state.currentBatch);
    if (Object.prototype.hasOwnProperty.call(latestDetail, "review_revision")) {
      revision = normalizeReviewRevision(latestDetail.review_revision);
    }
    if (reqStartTermSeq !== null) {
      svc.stt.replayCachedEvents(syncedDetail, { reqStartTermSeq, reqStartTokenSeq });
    }
    svc.deckView.closeSpeakerPickerIfStale?.({ batchChanged, structureChanged });
    if (batchChanged || structureChanged) {
      svc.deckView.clearDragReassignState?.();
    }

    const prevInlineSeg = hasOpenInlineEdit
      ? prevSegsBeforeMerge.find((s) => Number(s.ordinal) === activeInlineOrd) || null
      : null;
    const nextInlineSeg = hasOpenInlineEdit ? liveSegByOrd.get(activeInlineOrd) || null : null;
    const inlineSameSeg = Boolean(
      hasOpenInlineEdit && checkSegmentTransitionIdentity(prevInlineSeg, nextInlineSeg, ambiguousFilenames).matched
    );
    if (hasOpenInlineEdit && !hasDirtyInlineEdit && inlineSameSeg) {
      svc.list.syncCleanInlineEditFromSeg(nextInlineSeg);
    } else if (hasOpenInlineEdit && !inlineSameSeg) {
      svc.list.clearInlineEditState();
    }
    if (state.bottomTranscriptOrd !== null) {
      const prevBotSeg = prevSegsBeforeMerge.find((s) => Number(s.ordinal) === Number(state.bottomTranscriptOrd)) || null;
      const nextBotSeg = liveSegByOrd.get(Number(state.bottomTranscriptOrd)) || null;
      const botSameSeg = Boolean(
        checkSegmentTransitionIdentity(prevBotSeg, nextBotSeg, ambiguousFilenames).matched
      );
      if (!botSameSeg) {
        svc.list.clearBottomTranscriptState?.();
      }
    }

    if (latestDetail.seed_overrides && typeof latestDetail.seed_overrides === "object" && !svc.seed.hasPendingSeedSaves()) {
      state.seedOverrides = cloneJson(latestDetail.seed_overrides);
    } else if (svc.seed.hasPendingSeedSaves() && Array.isArray(syncedDetail.segments)) {
      for (const s of syncedDetail.segments) {
        const k = String(s.ordinal);
        if (Object.prototype.hasOwnProperty.call(state.seedOverrides, k)) {
          s.is_seed = Boolean(state.seedOverrides[k]);
        }
      }
    }
    if (latestDetail.regroup_pending === true) {
      state.seedMode = false;
      if (state.filter === "seeds") state.filter = "all";
      if (state.markMode) svc.ops.setToolMode(null);
    }

    const prevSpeakerBeforeSync = state.activeSpeaker;
    if (!keepSpeaker || !svc.isValidActiveSpeaker(state.activeSpeaker, syncedDetail)) {
      svc.setSpeakerFilter("all", "");
    }
    const speakerUnchanged = prevSpeakerBeforeSync === state.activeSpeaker;
    const nextSegs = syncedDetail.segments || [];
    restoreMultiSelection(
      state,
      nextSegs,
      preserveSelection && speakerUnchanged ? selectionSnap : null,
      (s) => !state.activeSpeaker || svc.segMatchesActiveSpeaker(s),
      { preserveSoloAnchor: true }
    );

    if (!preserveUndo) {
      state.undoStack = [];
    } else {
      svc.undo.syncStructureUndoStack(latestDetail);
    }

    svc.exportPanel.syncExportSpeakerState({ preserveManual: speakerUnchanged });
    svc.deckView.renderSpeakerStrip();
    svc.deckView.renderFilterChips();
    svc.exportPanel.renderExportFooter();
    svc.renderMultiSelectBar();
    svc.list.rebuildFiltered(true);

    let nextIdx = -1;
    if (targetKeepOrd != null) {
      nextIdx = nextSegs.findIndex((s) => Number(s.ordinal) === Number(targetKeepOrd));
    }
    if (nextIdx >= 0 && state.filteredIndices.includes(nextIdx)) {
      state.currentSegIndex = nextIdx;
    } else if (state.filteredIndices.length > 0 && !state.filteredIndices.includes(state.currentSegIndex)) {
      state.currentSegIndex = state.filteredIndices[0];
    } else if (!state.filteredIndices.length) {
      state.currentSegIndex = -1;
    }

    const curSegAfter = svc.seg();
    const nextOrdAfter = curSegAfter?.ordinal != null ? Number(curSegAfter.ordinal) : null;
    const nextAudioPath = curSegAfter ? String(curSegAfter.path || curSegAfter.file || curSegAfter.audio_file || "") : "";
    const nextRelPath = curSegAfter ? String(curSegAfter.relative || "") : "";
    const selectionChanged =
      state.currentSegIndex !== prevSegIdx ||
      nextOrdAfter !== prevOrdBefore ||
      nextAudioPath !== prevAudioPath ||
      nextRelPath !== prevRelPath;
    const deckOutOfSync = Boolean(curSegAfter && nextAudioPath && deck.path && String(deck.path) !== nextAudioPath);
    const keepFocusedTranscript = Boolean(state.inlineEditOrd !== null && inlineSameSeg && !selectionChanged);

    if (state.inlineEditOrd !== null && !keepFocusedTranscript) {
      svc.list.clearInlineEditState();
    }
    if (!curSegAfter) {
      svc.deckView.syncActiveSegmentView(-1, { autoPlay: false, resetTranscriptDirty: true });
    } else if (selectionChanged || deckOutOfSync) {
      svc.deckView.syncActiveSegmentView(state.currentSegIndex, {
        autoPlay: false,
        keepFocusedTranscript,
        resetTranscriptDirty: selectionChanged,
      });
    } else {
      if (!keepFocusedTranscript) {
        svc.deckView.renderDeck();
      } else {
        svc.list.renderVirtualRows();
        svc.syncSegmentOpButtons();
      }
      const revAfter = svc.rev(curSegAfter) || {};
      const adjAfter =
        revAfter.boundary_adjust && typeof revAfter.boundary_adjust === "object" ? revAfter.boundary_adjust : {};
      deck.setBoundaryDeltas?.(Number(adjAfter.left_delta || 0), Number(adjAfter.right_delta || 0));
      deck.setIntervals?.(svc.getIntervals(revAfter));
      svc.ops.renderSpanBar();
    }

    return {
      mergedReviews,
      hasLocalDirty: appliedLocalCount > 0 || dirtyVersions.size > 0 || manualVersions.size > 0,
      droppedCount,
      ambiguousCount,
    };
  }

  function captureSavedTranscriptSnapshot(payloadReviews) {
    const savedOrdRaw = draftOrd ?? dirtyOrd;
    if (savedOrdRaw === null || savedOrdRaw === undefined) return null;
    const savedOrd = Number(savedOrdRaw);
    const savedRev = payloadReviews[String(savedOrdRaw)];
    if (!Number.isFinite(savedOrd) || !savedRev || typeof savedRev !== "object") return null;
    const seg = (state.detail?.segments || []).find((s) => Number(s.ordinal) === savedOrd);
    const savedFilename = String(savedRev.filename || seg?.filename || "");
    const savedAudioRel = normalizeAudioRel(savedRev.audio_rel) || resolveSegmentAudioRel(seg);
    const field = savedRev.label === "partial" ? "partial_text" : "revised_text";
    if (!Object.prototype.hasOwnProperty.call(savedRev, field) || savedRev[field] == null) return null;
    return {
      ordinal: savedOrd,
      filename: savedFilename,
      audioRel: savedAudioRel,
      field,
      value: savedRev[field],
    };
  }

  function recordRecentSavedSnapshot(snap) {
    if (!snap) return;
    const recentKey = `${snap.ordinal}\0${snap.filename}`;
    if (recentSaved.has(recentKey)) recentSaved.delete(recentKey);
    recentSaved.set(recentKey, { ...snap, saveSeq });
    while (recentSaved.size > 64) {
      const oldestKey = recentSaved.keys().next().value;
      if (oldestKey === undefined) break;
      recentSaved.delete(oldestKey);
    }
  }

  function resolveConflictRetryDelay(attempt) {
    const configured = Array.isArray(ctx?.conflictRetryDelays)
      ? ctx.conflictRetryDelays
      : DEFAULT_CONFLICT_RETRY_DELAYS;
    if (!configured.length) return 0;
    const idx = Math.min(attempt, configured.length - 1);
    const val = Number(configured[idx]);
    return Number.isFinite(val) && val > 0 ? val : 0;
  }

  function waitConflictRetryDelay(delayMs) {
    if (typeof ctx?.sleep === "function") {
      return Promise.resolve(ctx.sleep(delayMs));
    }
    if (!(delayMs > 0)) return Promise.resolve();
    return new Promise((resolve) => {
      globalThis.setTimeout(resolve, delayMs);
    });
  }

  function commitOpenTranscriptEditors({ scheduleSave = false } = {}) {
    if (state.inlineEditOrd !== null) {
      svc.list.commitInlineEdit({ scheduleSave });
    }
    if (state.bottomTranscriptDirty) {
      svc.list.commitBottomTranscriptEdit?.({ scheduleSave });
    }
  }

  async function saveNow(silent = false, { commitInline = false } = {}) {
    if (commitInline) {
      commitOpenTranscriptEditors({ scheduleSave: false });
    }
    cancelSaveTimer();
    const batchName = state.currentBatch;
    if (!batchName) return false;
    if (svc.isRegroupPending()) {
      if (!silent) toast.warn(svc.REGROUP_PENDING_HINT);
      return false;
    }
    const enqueuedDirtySeq = dirtySeq;
    svc.setSaveIndicator("saving", "保存中…");

    return saveQueue.enqueue(async () => {
      try {
        if (state.currentBatch !== batchName) return false;
        if (
          silent &&
          enqueuedDirtySeq > 0 &&
          savedSeq >= dirtySeq &&
          manualVersions.size === 0 &&
          dirtyVersions.size === 0 &&
          draftSavedSeq >= draftSeq
        ) {
          if (saveTimer === null && saveQueue.pending <= 1 && !isDirty()) {
            svc.setSaveIndicator("saved", "已自动保存");
          }
          return true;
        }

        for (let attempt = 0; attempt < MAX_REVIEW_CONFLICT_ATTEMPTS; attempt++) {
          if (state.currentBatch !== batchName) return false;
          const payloadReviews = cloneJson(state.reviews || {});
          const snapshotDirtySeq = dirtySeq;
          const snapshotDraftSeq = draftSeq;
          const manualTextOrdinals = [];
          for (const [ord, ver] of manualVersions.entries()) {
            if (ver <= snapshotDirtySeq) manualTextOrdinals.push(ord);
          }
          const savedSnap = captureSavedTranscriptSnapshot(payloadReviews);

          const postBody = {
            reviews: payloadReviews,
            manual_text_ordinals: manualTextOrdinals,
          };
          if (revision !== null) {
            postBody.base_revision = revision;
          }

          try {
            const res = await api.post(`/api/batches/${encodeURIComponent(batchName)}/review`, postBody);
            if (state.currentBatch === batchName) {
              if (res && typeof res === "object" && Object.prototype.hasOwnProperty.call(res, "review_revision")) {
                revision = normalizeReviewRevision(res.review_revision);
              }
              savedSeq = Math.max(savedSeq, snapshotDirtySeq);
              draftSavedSeq = Math.max(draftSavedSeq, snapshotDraftSeq);
              for (const [ord, ver] of [...manualVersions.entries()]) {
                if (ver <= snapshotDirtySeq) manualVersions.delete(ord);
              }
              clearDirtyUpTo(snapshotDirtySeq);
              if (draftSeq === draftSavedSeq) {
                dirtyOrd = null;
                draftOrd = null;
              }
              if (state.detail) {
                state.detail.reviews = cloneJson(payloadReviews);
              }
              if (Array.isArray(res?.auto_seed_ordinals)) {
                svc.seed.applyAutoSeedOrdinals(res.auto_seed_ordinals);
              }
              saveSeq += 1;
              recordRecentSavedSnapshot(savedSnap);
              svc.stt.rescheduleStalledAutoJobs();
              if (saveTimer === null && saveQueue.pending <= 1 && !isDirty()) {
                svc.setSaveIndicator("saved", "已自动保存");
              }
            }
            if (!silent) toast.success("标注已保存");
            return true;
          } catch (err) {
            if (isReviewConflictError(err)) {
              if (state.currentBatch !== batchName) return false;
              if (attempt < MAX_REVIEW_CONFLICT_ATTEMPTS - 1) {
                const delayMs = resolveConflictRetryDelay(attempt);
                await waitConflictRetryDelay(delayMs);
                if (state.currentBatch !== batchName) return false;
                const { termSeq: reqStartTermSeq, tokenSeq: reqStartTokenSeq } = svc.stt.snapshotRequestCursor();
                const latestDetail = await api.get(`/api/batches/${encodeURIComponent(batchName)}`);
                if (state.currentBatch !== batchName) return false;
                const mergeInfo = mergeServerDetail(latestDetail, {
                  reqStartTermSeq,
                  reqStartTokenSeq,
                  keepSpeaker: true,
                  keepOrdinal: svc.seg()?.ordinal ?? null,
                  preserveUndo: true,
                  preserveSelection: true,
                });
                if (!Object.prototype.hasOwnProperty.call(latestDetail || {}, "review_revision")) {
                  setRevision(err.review_revision ?? err.payload?.review_revision ?? err.data?.review_revision);
                }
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
                if (svc.isRegroupPending()) {
                  svc.setSaveIndicator("error", "重整待完成");
                  toast.warn(svc.REGROUP_PENDING_HINT);
                  return false;
                }
                if (mergeInfo.droppedCount > 0 && !mergeInfo.hasLocalDirty) {
                  savedSeq = Math.max(savedSeq, dirtySeq);
                  draftSavedSeq = Math.max(draftSavedSeq, draftSeq);
                  if (draftSeq === draftSavedSeq) {
                    dirtyOrd = null;
                    draftOrd = null;
                  }
                  svc.setSaveIndicator(
                    mergeInfo.ambiguousCount > 0 ? "error" : "",
                    mergeInfo.ambiguousCount > 0 ? "存在未确认冲突" : "已同步最新片段"
                  );
                  return false;
                }
                continue;
              }
              svc.setSaveIndicator("error", "保存冲突");
              toast.error("标注保存冲突：后台仍在修改该批次，已保留本地未保存修改，请稍后重试保存", 6000);
              return false;
            }
            throw err;
          }
        }
        return false;
      } catch (err) {
        if (state.currentBatch === batchName) {
          svc.setSaveIndicator("error", "保存失败");
        }
        toast.error(`保存标注失败：${err.message}`);
        return false;
      }
    });
  }

  async function flushPendingSave({ commitInline = true, drain = false } = {}) {
    if (commitInline) {
      commitOpenTranscriptEditors({ scheduleSave: false });
    }
    const batchName = state.currentBatch;
    if (!batchName) return true;
    // A background flush must leave edits made during its own POST on their debounce timer.
    if (!drain) {
      if (saveTimer !== null) return await saveNow(true, { commitInline });
      if (saveQueue.pending > 0) {
        const ok = await saveQueue.chain.catch(() => false);
        if (!ok || state.currentBatch !== batchName) return false;
      }
      if (saveTimer !== null || isDirty()) return await saveNow(true, { commitInline });
      return true;
    }
    while (saveQueue.pending > 0 || saveTimer !== null || isDirty()) {
      const ok = saveQueue.pending > 0
        ? await saveQueue.chain.catch(() => false)
        : await saveNow(true, { commitInline });
      if (!ok || state.currentBatch !== batchName) return false;
    }
    return true;
  }

  return {
    normalizeRevision: normalizeReviewRevision,
    setRevision,
    clearRevision,
    cancelSaveTimer,
    hasSaveTimer: () => saveTimer !== null,
    isOrdDirty,
    hasManualText,
    getManualVersion,
    getManualEditSeq,
    isInlineEditDirtyForOrd,
    isBottomTranscriptDirtyForOrd,
    hasUnsavedTranscriptForOrd,
    markDirty,
    markManualTextDirty,
    recordTranscriptDraft,
    clearTranscriptDirty,
    isDirty,
    clearManualTranscriptTracking,
    deleteRecentSavedIfMatch,
    resetAllTracking,
    resetDraftForUndo,
    clearOrdForUndo,
    capturePendingDraftBeforeApply,
    reapplyRecentAndPendingDraft,
    scheduleSave,
    saveNow,
    flushPendingSave,
    mergeServerDetail,
    get revision() {
      return revision;
    },
    get dirtySeq() {
      return dirtySeq;
    },
    get saveSeq() {
      return saveSeq;
    },
    get draftSeq() {
      return draftSeq;
    },
    get pendingSaves() {
      return saveQueue.pending;
    },
    get dirtyOrdCount() {
      return dirtyVersions.size;
    },
    get manualTextCount() {
      return manualVersions.size;
    },
  };
}
