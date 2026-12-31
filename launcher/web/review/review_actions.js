/**
 * Voice Extractor Studio — Review Mutation Actions (Boundaries, Partial Intervals, Decisions & Step)
 */

import { hasValidKeepSegment, mergeIntervals } from "../waveform.js";
import { segAudioIdentity, segMatchesAudioIdentity } from "./undo_controller.js";
import { attachSegmentIdentity, normalizeAudioRel, resolveSegmentAudioRel } from "./sync_store.js";

const REASSIGN_MAX_SEGMENTS = 200;
const STALE_REASSIGN_HINT = "当前批次片段顺序已在后台变化，已取消改归，请确认片段后重试";

export function createReviewActions(svc) {
  const { state, deck, ctx } = svc;
  const { api, store, toast } = ctx;

  // Preserve manual transcript drafts if boundary adjustment triggers auto-STT and backend responds stt_unavailable.
  const pendingBoundaryManualDrafts = new Map();

  function sttDraftKey(batchId, ordinal) {
    return `${String(batchId || "")}\0${Number(ordinal)}`;
  }

  function clearBoundaryManualDrafts(batchId = null) {
    if (!batchId) {
      pendingBoundaryManualDrafts.clear();
      return;
    }
    const prefix = `${String(batchId)}\0`;
    for (const k of [...pendingBoundaryManualDrafts.keys()]) {
      if (k.startsWith(prefix)) pendingBoundaryManualDrafts.delete(k);
    }
  }

  function isSttKnownUnavailable() {
    if (state.sttRuntimeUnavailable) return true;
    const scan = store.bootstrap?.inspection;
    if (!scan || (!Array.isArray(scan.asr_models) && !Array.isArray(scan.component_rows))) {
      return false;
    }
    if (String(store.settings?.asr_model || "").trim() === "custom") {
      const hasApi = Boolean(ctx.isAsrApiConfigured?.(store.settings));
      const hasPath = Boolean(String(store.settings?.asr_model_path || "").trim());
      return !hasApi && !hasPath;
    }
    if (typeof ctx.getAsrModels === "function") {
      return !ctx.getAsrModels(store.bootstrap).some((m) => m.ready === true);
    }
    return false;
  }

  function clearSttDraftStashForResponse(postBody, res) {
    if (!res || (!res.started && !(Number(res.queued || 0) > 0))) return;
    state.sttRuntimeUnavailable = false;
    if (postBody?.ordinal != null && state.currentBatch) {
      pendingBoundaryManualDrafts.delete(sttDraftKey(state.currentBatch, postBody.ordinal));
    }
  }

  function handleSttUnavailable(postBody) {
    state.sttRuntimeUnavailable = true;
    const batchId = state.currentBatch;
    const ordNum = postBody?.ordinal != null ? Number(postBody.ordinal) : null;
    if (batchId && Number.isFinite(ordNum)) {
      const key = sttDraftKey(batchId, ordNum);
      const stash = pendingBoundaryManualDrafts.get(key);
      pendingBoundaryManualDrafts.delete(key);
      if (stash && stash.batchId === batchId) {
        const liveSeg = (state.detail?.segments || []).find((s) => Number(s.ordinal) === ordNum);
        const ordStr = String(ordNum);
        const curRev = state.reviews[ordStr];
        const liveRel = resolveSegmentAudioRel(liveSeg);
        const sameAudio = Boolean(liveSeg && (!stash.audioRel || !liveRel || stash.audioRel === liveRel));
        const sameSig = Boolean(curRev && svc.stt.editSigMatches(svc.stt.editSignature(curRev), stash.sig));
        const untouchedSince =
          !svc.sync.hasUnsavedTranscriptForOrd(ordNum) &&
          svc.sync.getManualEditSeq(ordNum) === stash.manualEditSeq &&
          !svc.stt.hasSavedManualEditText(curRev);
        if (sameAudio && sameSig && untouchedSince) {
          if (stash.isPartial) {
            curRev.partial_text = stash.text;
            delete curRev.partial_stt_auto;
          } else {
            curRev.revised_text = stash.text;
            delete curRev.boundary_stt_auto;
          }
          attachSegmentIdentity(curRev, liveSeg);
          const seq = svc.sync.markDirty(ordNum);
          svc.sync.markManualTextDirty(ordNum, seq);
          svc.list.rebuildFiltered(true);
          svc.deckView.renderDeck();
          svc.sync.scheduleSave(150);
          toast.warn("当前无可用语音识别引擎，已保留原人工校对稿，请手动核对或补录台词", 5500);
          return;
        }
      }
    }
    toast.warn("当前无可用语音识别引擎，音频边界已变更，请手动校对或补录台词", 5500);
  }

  function reconcileBoundaryTextOnSigChange(seg, prev, entry, { prevSig, nextSig, isZero }) {
    const sttKnownUnavailable = isSttKnownUnavailable();
    let keptManualOnUnavailable = false;
    if (prevSig === nextSig) {
      return { sttKnownUnavailable, keptManualOnUnavailable };
    }
    const draftKey = sttDraftKey(state.currentBatch, seg.ordinal);
    const hadManualRevised = Boolean(
      prev &&
        prev.revised_text !== undefined &&
        prev.revised_text !== null &&
        String(prev.revised_text).trim() !== "" &&
        !prev.boundary_stt_auto
    );
    const hadManualPartial = Boolean(
      prev &&
        prev.label === "partial" &&
        prev.partial_text !== undefined &&
        prev.partial_text !== null &&
        String(prev.partial_text).trim() !== "" &&
        !prev.partial_stt_auto
    );
    const curAudioRel = resolveSegmentAudioRel(seg);
    const curManualEditSeq = svc.sync.getManualEditSeq(seg.ordinal);
    const existingStash = pendingBoundaryManualDrafts.get(draftKey) || null;
    const canInheritStash = Boolean(
      existingStash &&
        existingStash.batchId === state.currentBatch &&
        (!existingStash.audioRel || !curAudioRel || existingStash.audioRel === curAudioRel) &&
        existingStash.isPartial === (entry.label === "partial") &&
        existingStash.manualEditSeq === curManualEditSeq &&
        !svc.sync.hasUnsavedTranscriptForOrd(seg.ordinal)
    );

    if (sttKnownUnavailable || (isZero && canInheritStash)) {
      pendingBoundaryManualDrafts.delete(draftKey);
      if (entry.label !== "partial" && hadManualRevised) {
        svc.stt.invalidateEditTextForSigChange(entry, seg, { keepRevisedText: true });
        keptManualOnUnavailable = true;
      } else if (entry.label === "partial" && hadManualPartial) {
        svc.stt.invalidateEditTextForSigChange(entry, seg, { keepRevisedText: true });
        entry.partial_text = prev.partial_text;
        keptManualOnUnavailable = true;
      } else if (canInheritStash) {
        if (existingStash.isPartial) {
          svc.stt.invalidateEditTextForSigChange(entry, seg, { keepRevisedText: true });
          entry.partial_text = existingStash.text;
        } else {
          svc.stt.invalidateEditTextForSigChange(entry, seg);
          entry.revised_text = existingStash.text;
        }
        keptManualOnUnavailable = true;
      } else {
        svc.stt.invalidateEditTextForSigChange(entry, seg);
      }
      return { sttKnownUnavailable, keptManualOnUnavailable };
    }

    if (!isZero && entry.label !== "partial" && hadManualRevised) {
      pendingBoundaryManualDrafts.set(draftKey, {
        batchId: state.currentBatch,
        ordinal: Number(seg.ordinal),
        audioRel: curAudioRel,
        sig: nextSig,
        text: prev.revised_text,
        isPartial: false,
        manualEditSeq: curManualEditSeq,
      });
    } else if (!isZero && entry.label === "partial" && hadManualPartial) {
      pendingBoundaryManualDrafts.set(draftKey, {
        batchId: state.currentBatch,
        ordinal: Number(seg.ordinal),
        audioRel: curAudioRel,
        sig: nextSig,
        text: prev.partial_text,
        isPartial: true,
        manualEditSeq: curManualEditSeq,
      });
    } else if (!isZero && canInheritStash) {
      pendingBoundaryManualDrafts.set(draftKey, {
        ...existingStash,
        audioRel: curAudioRel || existingStash.audioRel,
        sig: nextSig,
      });
    } else {
      pendingBoundaryManualDrafts.delete(draftKey);
    }
    svc.stt.invalidateEditTextForSigChange(entry, seg);
    return { sttKnownUnavailable, keptManualOnUnavailable };
  }

  function handleBoundaryChange(leftDelta, rightDelta) {
    const seg = svc.seg();
    if (!seg || svc.cmd.isInteractionLocked()) return;
    if (svc.isRegroupPending()) {
      const adj = svc.rev(seg)?.boundary_adjust;
      deck.setBoundaryDeltas(Number(adj?.left_delta || 0), Number(adj?.right_delta || 0));
      toast.warn(svc.REGROUP_PENDING_HINT);
      return;
    }
    const ordStr = String(seg.ordinal);
    svc.undo.pushUndo([ordStr]);
    const prev = state.reviews[ordStr];
    const prevSig = svc.stt.editSignature(prev);
    const entry = attachSegmentIdentity(
      prev ? { ...prev } : { ordinal: seg.ordinal, filename: seg.filename },
      seg
    );
    const cleanL = Math.abs(Number(leftDelta) || 0) <= 1e-4 ? 0 : Number(Number(leftDelta).toFixed(4));
    const cleanR = Math.abs(Number(rightDelta) || 0) <= 1e-4 ? 0 : Number(Number(rightDelta).toFixed(4));
    const isZero = cleanL === 0 && cleanR === 0;

    if (isZero) {
      svc.stt.cancelAuto(seg);
      delete entry.boundary_adjust;
    } else {
      entry.boundary_adjust = { left_delta: cleanL, right_delta: cleanR };
    }
    const nextSig = svc.stt.editSignature(entry);
    const { sttKnownUnavailable, keptManualOnUnavailable } = reconcileBoundaryTextOnSigChange(seg, prev, entry, {
      prevSig,
      nextSig,
      isZero,
    });
    if (isZero && !svc.hasDraftPayload(entry)) {
      delete state.reviews[ordStr];
    } else {
      state.reviews[ordStr] = entry;
    }
    if (isZero && state.reviews[ordStr]?.label !== "partial") {
      svc.stt.clearPendingEdit(seg);
    }
    const dirtySeq = svc.sync.markDirty(seg.ordinal);
    if (keptManualOnUnavailable) {
      svc.sync.markManualTextDirty(seg.ordinal, dirtySeq);
    }
    svc.list.rebuildFiltered(true);
    svc.deckView.renderDeck();
    if (!(state.detail?.speakers || []).some((s) => s.speaker_label)) {
      svc.deckView.renderSpeakerStrip();
    }
    if (!seg.video_is_clip && state.videoPreviewEnabled) {
      svc.video.syncVideoSource(seg);
    }
    svc.sync.scheduleSave(200);
    if (sttKnownUnavailable && prevSig !== nextSig) {
      toast.warn(
        keptManualOnUnavailable
          ? "当前无可用语音识别引擎，已保留原人工校对稿，请手动核对或补录台词"
          : "当前无可用语音识别引擎，音频边界已变更，请手动校对或补录台词",
        5500
      );
    } else if (!isZero || state.reviews[ordStr]?.label === "partial") {
      svc.stt.scheduleAutoEdit(seg);
    } else if (prevSig && !nextSig && !keptManualOnUnavailable) {
      svc.stt.scheduleAutoRawIfEmpty(seg);
    }
    if (prevSig !== nextSig && state.reviews[ordStr]?.label === "partial") {
      const segPath = seg.path || seg.file || seg.audio_file || "";
      const dur = segPath && deck.path === segPath && deck.duration > 0 ? deck.duration : Math.max(0, Number(seg.duration || 0));
      svc.partial.warnIfPartialTextCountMismatch(
        state.reviews[ordStr],
        dur,
        svc.getIntervals(state.reviews[ordStr]),
        cleanL,
        dur + cleanR
      );
    }
  }

  async function resetBoundaryAdjust() {
    const seg = svc.seg();
    if (!seg || svc.cmd.isInteractionLocked()) return;
    if (svc.isRegroupPending()) {
      toast.warn(svc.REGROUP_PENDING_HINT);
      return;
    }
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
    const dur = deck.duration || seg.duration || 0;
    if (prev?.label === "partial" && !hasValidKeepSegment(dur, svc.getIntervals(prev), 0, dur)) {
      toast.warn("重置回原始边界后与混入区间重叠，剩余有效保留段不足 0.35 秒");
      return;
    }

    const batchAtStart = state.currentBatch;
    svc.stt.cancelAuto(seg);
    svc.undo.pushUndo([ordStr]);
    let prevSig = "";
    let boundarySigChanged = false;
    let keptManualOnUnavailable = false;
    let sttKnownUnavailable = false;
    if (prev) {
      const prevSnap = { ...prev };
      prevSig = svc.stt.editSignature(prev);
      if (prev.boundary_adjust) delete prev.boundary_adjust;
      const nextSig = svc.stt.editSignature(prev);
      if (prevSig !== nextSig) {
        boundarySigChanged = true;
        const transition = reconcileBoundaryTextOnSigChange(seg, prevSnap, prev, {
          prevSig,
          nextSig,
          isZero: true,
        });
        keptManualOnUnavailable = transition.keptManualOnUnavailable;
        sttKnownUnavailable = transition.sttKnownUnavailable;
      }
      if (!svc.hasDraftPayload(prev)) delete state.reviews[ordStr];
      else attachSegmentIdentity(prev, seg);
    }
    const dirtySeq = svc.sync.markDirty(seg.ordinal);
    if (keptManualOnUnavailable) {
      svc.sync.markManualTextDirty(seg.ordinal, dirtySeq);
    }
    const stillPartial = Boolean(state.reviews[ordStr]?.label === "partial");
    if (!stillPartial) svc.stt.clearPendingEdit(seg);

    deck.setBoundaryDeltas(0, 0);
    svc.list.rebuildFiltered(true);
    svc.deckView.renderDeck();
    if (!(state.detail?.speakers || []).some((s) => s.speaker_label)) {
      svc.deckView.renderSpeakerStrip();
    }
    if (!seg.video_is_clip && state.videoPreviewEnabled) {
      svc.video.syncVideoSource(seg);
    }
    const saved = await svc.sync.saveNow(true);
    toast.success("已重置回原始边界", 2000);
    if (stillPartial && boundarySigChanged && state.reviews[ordStr]?.label === "partial") {
      svc.partial.warnIfPartialTextCountMismatch(
        state.reviews[ordStr],
        dur,
        svc.getIntervals(state.reviews[ordStr]),
        0,
        dur
      );
    }
    deck.play(0, false, { previewToEdge: false });
    if (stillPartial && !sttKnownUnavailable) {
      svc.stt.scheduleAutoEdit(seg);
    } else if (
      saved &&
      !keptManualOnUnavailable &&
      !sttKnownUnavailable &&
      state.currentBatch === batchAtStart &&
      prevSig &&
      !svc.stt.editSignature(state.reviews[ordStr])
    ) {
      const liveSeg = svc.stt.locateLiveSegByKey(svc.stt.segKey(seg, batchAtStart), seg.ordinal, seg.filename) || seg;
      svc.stt.scheduleAutoRawIfEmpty(liveSeg, { delayMs: 150 });
    }
  }

  function handleIntervalsChange(intervals) {
    const seg = svc.seg();
    if (!seg || svc.cmd.isInteractionLocked()) return;
    const ordStr = String(seg.ordinal);
    if (svc.isRegroupPending()) {
      deck.setIntervals(svc.getIntervals(state.reviews[ordStr]));
      toast.warn(svc.REGROUP_PENDING_HINT);
      return;
    }
    if (!intervals || !intervals.length) {
      clearPartialIntervals();
      return;
    }
    if (svc.isSpeakerAttributionView() && !svc.hasConcreteSpeakerAttribution(seg, svc.rev(seg))) {
      deck.setIntervals(svc.getIntervals(state.reviews[ordStr]));
      toast.warn("请先选择归属人物，再标记部分混入");
      return;
    }
    const prev = state.reviews[ordStr] || {};
    const { dur, effStart, effEnd } = svc.partial.segEffectiveBounds(seg, prev);
    const merged = mergeIntervals(intervals, dur);
    if (!merged.length) {
      toast.warn("污染区间过短（单段需至少 0.01 秒），未应用标记");
      deck.setIntervals(svc.getIntervals(state.reviews[ordStr]));
      return;
    }
    if (!hasValidKeepSegment(dur, merged, effStart, effEnd)) {
      toast.warn(
        svc.isSpeakerAttributionView()
          ? "保留段不足 0.35 秒或污染区间覆盖了整句，请改标重叠或跳过"
          : "保留段不足 0.35 秒或污染区间覆盖了整句，请改选 [2] 非目标"
      );
      deck.setIntervals(svc.getIntervals(state.reviews[ordStr]));
      return;
    }
    const wasSeedBlocked = svc.seed.isSeedBlockedLabel(prev.label);
    svc.undo.pushUndo([ordStr], { includeSeedState: wasSeedBlocked });
    const prevSig = svc.stt.editSignature(prev);
    const keepManualRevisedText = prev.revised_text !== undefined && !prev.boundary_stt_auto;
    const nextEntry = attachSegmentIdentity(
      {
        ...(keepManualRevisedText ? { revised_text: prev.revised_text } : {}),
        ...(prev.boundary_adjust ? { boundary_adjust: prev.boundary_adjust } : {}),
        ...(prev.notes !== undefined && prev.notes !== null ? { notes: prev.notes } : {}),
        partial_text: "",
        ordinal: seg.ordinal,
        filename: seg.filename,
        label: "partial",
        partial_intervals: merged,
        partial_start: merged[0][0],
        partial_end: merged[0][1],
      },
      seg
    );
    const nextSig = svc.stt.editSignature(nextEntry);
    if (prevSig !== nextSig) {
      svc.stt.invalidateEditTextForSigChange(nextEntry, seg, { keepRevisedText: true });
    } else {
      nextEntry.partial_text = prev.partial_text || "";
      if (Array.isArray(prev.partial_texts)) nextEntry.partial_texts = JSON.parse(JSON.stringify(prev.partial_texts));
      if (prev.partial_stt_auto) nextEntry.partial_stt_auto = true;
      if (prev.stt_edit_sig !== undefined) nextEntry.stt_edit_sig = prev.stt_edit_sig;
      if (prev.language) nextEntry.language = prev.language;
      if (prev.language_sig !== undefined) nextEntry.language_sig = prev.language_sig;
    }
    state.reviews[ordStr] = nextEntry;
    if (wasSeedBlocked) svc.seed.restoreAutoSeedIfNeeded(seg, ordStr);
    svc.sync.markDirty(seg.ordinal);
    deck.setIntervals(merged);
    svc.list.rebuildFiltered(true);
    svc.deckView.renderDeck();
    if (wasSeedBlocked) svc.seed.updateSeedStats();
    svc.sync.scheduleSave(150);
    if (prevSig !== nextSig || !String(nextEntry.partial_text ?? "").trim()) {
      svc.stt.scheduleAutoEdit(seg);
    }
    toast.success(`已标记污染区间：${merged.map(([a, b]) => `${a.toFixed(2)}–${b.toFixed(2)}s`).join("; ")}`);
    svc.partial.warnIfPartialTextCountMismatch(state.reviews[ordStr], dur, merged, effStart, effEnd);
  }

  function clearPartialIntervals() {
    const seg = svc.seg();
    if (!seg || svc.cmd.isInteractionLocked()) return;
    if (svc.isRegroupPending()) {
      toast.warn(svc.REGROUP_PENDING_HINT);
      return;
    }
    const ordStr = String(seg.ordinal);
    const prev = state.reviews[ordStr];
    const prevSig = svc.stt.editSignature(prev);
    svc.stt.cancelAuto(seg);
    let hasNonZeroBoundary = false;
    if (prev && prev.label === "partial") {
      svc.undo.pushUndo([ordStr]);
      const next = { ...prev };
      delete next.label;
      delete next.partial_intervals;
      delete next.partial_start;
      delete next.partial_end;
      delete next.partial_text;
      delete next.partial_texts;
      delete next.partial_stt_auto;
      delete next.stt_edit_sig;
      const nextSig = svc.stt.editSignature(next);
      if (next.language_sig && !svc.stt.editSigMatches(nextSig, next.language_sig)) {
        delete next.language;
        delete next.language_sig;
      }
      hasNonZeroBoundary = Boolean(nextSig);
      if (!svc.hasDraftPayload(next)) delete state.reviews[ordStr];
      else state.reviews[ordStr] = attachSegmentIdentity(next, seg);
      svc.sync.markDirty(seg.ordinal);
      svc.stt.clearPendingEdit(seg);
      svc.sync.scheduleSave(150);
    } else if (!svc.stt.editSignature(prev)) {
      svc.stt.clearPendingEdit(seg);
    }
    deck.setIntervals([]);
    svc.list.rebuildFiltered(true);
    svc.deckView.renderDeck();
    if (hasNonZeroBoundary) svc.stt.scheduleAutoEdit(seg);
    else if (prevSig && !svc.stt.editSignature(state.reviews[ordStr])) svc.stt.scheduleAutoRawIfEmpty(seg);
    toast.info("已清除当前片段的污染区间");
  }

  async function applyDecision(label) {
    const seg = svc.seg();
    if (!seg || svc.cmd.isInteractionLocked()) return;
    if (svc.isRegroupPending()) {
      toast.warn(svc.REGROUP_PENDING_HINT);
      return;
    }
    const ordStr = String(seg.ordinal);
    const prev = state.reviews[ordStr] || {};

    if (label === "partial") {
      if (svc.isSpeakerAttributionView() && !svc.hasConcreteSpeakerAttribution(seg, prev)) {
        toast.warn("请先选择归属人物，再标记部分混入");
        return;
      }
      await svc.partial.openPartialModal(seg, prev);
      return;
    }

    const posBefore = state.filteredIndices.indexOf(state.currentSegIndex);
    const nextCandidate =
      posBefore >= 0 && posBefore + 1 < state.filteredIndices.length
        ? state.filteredIndices[posBefore + 1]
        : posBefore > 0
        ? state.filteredIndices[posBefore - 1]
        : -1;

    const nextSeedBlocked = svc.seed.isSeedBlockedLabel(label);
    const prevSeedBlocked = svc.seed.isSeedBlockedLabel(prev.label);
    svc.undo.pushUndo([ordStr], { includeSeedState: nextSeedBlocked || prevSeedBlocked });

    const entry = attachSegmentIdentity({ ordinal: seg.ordinal, filename: seg.filename, label }, seg);
    if (prev.revised_text !== undefined && prev.revised_text !== null) entry.revised_text = prev.revised_text;
    if (prev.boundary_stt_auto) entry.boundary_stt_auto = true;
    if (prev.boundary_adjust) entry.boundary_adjust = prev.boundary_adjust;
    if (prev.notes !== undefined && prev.notes !== null) entry.notes = prev.notes;

    const entrySig = svc.stt.editSignature(entry);
    if (entrySig) {
      if (prev.stt_edit_sig && svc.stt.editSigMatches(entrySig, prev.stt_edit_sig)) {
        entry.stt_edit_sig = prev.stt_edit_sig;
      }
      if (prev.language && prev.language_sig && svc.stt.editSigMatches(entrySig, prev.language_sig)) {
        entry.language = prev.language;
        entry.language_sig = prev.language_sig;
      }
    }
    state.reviews[ordStr] = entry;
    if (nextSeedBlocked) {
      if (seg.seed_auto === true) seg._seedAutoBeforeWrong = true;
      if (Object.prototype.hasOwnProperty.call(seg, "seed_auto")) seg.seed_auto = false;
      if (state.seedOverrides[ordStr] !== true) seg.is_seed = false;
    } else if (prevSeedBlocked) {
      svc.seed.restoreAutoSeedIfNeeded(seg, ordStr);
    }

    svc.sync.markDirty(seg.ordinal);
    const prevSig = svc.stt.editSignature(prev);
    const shouldRetranscribeBoundary = Boolean(
      prev.label === "partial" && !svc.REJECT_LABELS.has(label) && entrySig
    );
    if (prev.label === "partial" || svc.REJECT_LABELS.has(label)) {
      svc.stt.cancelAuto(seg);
      if (svc.REJECT_LABELS.has(label) || !entrySig || shouldRetranscribeBoundary) {
        svc.stt.clearPendingEdit(seg);
      }
    }

    deck.setIntervals([]);
    svc.list.rebuildFiltered(true);
    svc.deckView.renderDeck();
    svc.seed.updateSeedStats();
    svc.sync.scheduleSave(200);
    if (shouldRetranscribeBoundary) {
      svc.stt.scheduleAutoEdit(seg);
    } else if (prevSig && !entrySig && !svc.REJECT_LABELS.has(label)) {
      svc.stt.scheduleAutoRawIfEmpty(seg);
    }

    if (store.settings.auto_next_on_rate) {
      if (state.filteredIndices.includes(state.currentSegIndex)) {
        stepSegment(1);
      } else if (nextCandidate >= 0 && state.filteredIndices.includes(nextCandidate)) {
        svc.deckView.selectSegment(nextCandidate, true);
      } else if (state.filteredIndices.length > 0) {
        svc.deckView.selectSegment(state.filteredIndices[0], true);
      } else {
        svc.deckView.clearCurrentSelection();
      }
    }
  }

  function clearCurrentDecisionLabel() {
    const seg = svc.seg();
    if (!seg || svc.cmd.isInteractionLocked()) return;
    if (svc.isRegroupPending()) {
      toast.warn(svc.REGROUP_PENDING_HINT);
      return;
    }
    const ordStr = String(seg.ordinal);
    const prev = state.reviews[ordStr];
    if (!prev?.label) return;

    const wasPartial = prev.label === "partial";
    const wasSeedBlocked = svc.seed.isSeedBlockedLabel(prev.label);
    const prevSig = svc.stt.editSignature(prev);
    svc.undo.pushUndo([ordStr], { includeSeedState: wasSeedBlocked });
    const next = { ...prev };
    delete next.label;
    delete next.partial_intervals;
    delete next.partial_start;
    delete next.partial_end;
    delete next.partial_text;
    delete next.partial_texts;
    delete next.partial_stt_auto;

    const nextSig = svc.stt.editSignature(next);
    if (prevSig !== nextSig) svc.stt.cancelAuto(seg);
    if (next.stt_edit_sig && !svc.stt.editSigMatches(nextSig, next.stt_edit_sig)) {
      delete next.stt_edit_sig;
    }
    if (next.language_sig && !svc.stt.editSigMatches(nextSig, next.language_sig)) {
      delete next.language;
      delete next.language_sig;
    }
    const hasNonZeroBoundary = Boolean(nextSig);
    if (!svc.hasDraftPayload(next)) delete state.reviews[ordStr];
    else state.reviews[ordStr] = attachSegmentIdentity(next, seg);

    if (wasSeedBlocked) svc.seed.restoreAutoSeedIfNeeded(seg, ordStr);
    svc.sync.markDirty(seg.ordinal);
    if (prevSig !== nextSig) svc.stt.clearPendingEdit(seg);

    deck.setIntervals([]);
    svc.list.rebuildFiltered(true);
    svc.deckView.renderDeck();
    svc.seed.updateSeedStats();
    svc.sync.scheduleSave(200);
    if (wasPartial && hasNonZeroBoundary) svc.stt.scheduleAutoEdit(seg);
    else if (prevSig && !hasNonZeroBoundary) svc.stt.scheduleAutoRawIfEmpty(seg);
  }

  async function reassignSegmentsToSpeaker(
    rawOrdinals,
    targetSpeaker,
    { fromDrag = false, clearSelection = true, pickerSnapshot = null } = {}
  ) {
    const target = String(targetSpeaker || "").trim();
    const ordList = Array.from(
      new Set(
        (Array.isArray(rawOrdinals) ? rawOrdinals : [rawOrdinals])
          .map(Number)
          .filter((n) => Number.isInteger(n) && n >= 1)
      )
    ).sort((a, b) => a - b);

    if (!state.currentBatch || !state.detail || svc.cmd.isInteractionLocked() || !target || !ordList.length) {
      svc.deckView.syncDecisionGridState();
      return false;
    }
    if (!svc.isBatchStructureEditable()) {
      toast.warn(svc.structEditLockHint());
      svc.deckView.syncDecisionGridState();
      return false;
    }
    if (ordList.length > REASSIGN_MAX_SEGMENTS) {
      toast.warn(`单次最多改归 ${REASSIGN_MAX_SEGMENTS} 段音频，请分批操作`);
      return false;
    }

    const segs = state.detail.segments || [];
    const segByOrd = new Map();
    for (const s of segs) {
      if (s && s.ordinal != null) segByOrd.set(Number(s.ordinal), s);
    }

    if (pickerSnapshot && typeof pickerSnapshot === "object") {
      const snapBatch = String(pickerSnapshot.batchId || "");
      const normStructRev = (v) => (v === undefined || v === null || v === "" ? null : v);
      const snapStructRev = normStructRev(pickerSnapshot.structureRevision);
      const curStructRev = normStructRev(state.detail?.structure_revision);
      const snapTargets = Array.isArray(pickerSnapshot.targets) ? pickerSnapshot.targets : [];
      let staleSnapshot =
        (snapBatch && snapBatch !== state.currentBatch) ||
        snapStructRev !== curStructRev ||
        snapTargets.length !== ordList.length;
      if (!staleSnapshot) {
        for (const snapItem of snapTargets) {
          const ordNum = Number(snapItem?.ordinal);
          const liveSeg = segByOrd.get(ordNum);
          if (!liveSeg) {
            staleSnapshot = true;
            break;
          }
          const wantRel = normalizeAudioRel(snapItem.audioRel);
          const liveRel = resolveSegmentAudioRel(liveSeg);
          if (wantRel && liveRel !== wantRel) {
            staleSnapshot = true;
            break;
          }
          if (snapItem.identity && !segMatchesAudioIdentity(liveSeg, snapItem.identity)) {
            staleSnapshot = true;
            break;
          }
        }
      }
      if (staleSnapshot) {
        toast.warn(STALE_REASSIGN_HINT);
        svc.deckView.syncDecisionGridState();
        return false;
      }
    }

    const targets = [];
    for (const ord of ordList) {
      const s = segByOrd.get(ord);
      if (!s) {
        toast.warn(STALE_REASSIGN_HINT);
        return false;
      }
      targets.push({ ordinal: ord, identity: segAudioIdentity(s), seg: s });
    }

    const allAlreadyTarget = targets.every(
      ({ seg: s }) => !svc.isMinorSpeakerLabel(s.speaker_label, s.speaker_kind) && String(s.speaker_label || "").trim() === target
    );
    if (allAlreadyTarget) {
      toast.info(`所选片段均已在「${target}」中`, 1800);
      return false;
    }

    const curSeg = svc.seg();
    const curOrd = curSeg?.ordinal != null ? Number(curSeg.ordinal) : null;
    const movedOrdSet = new Set(ordList);
    const isSingle = ordList.length === 1;
    const singleSeg = isSingle ? targets[0].seg : null;
    const isPartialSingle = Boolean(isSingle && svc.rev(singleSeg)?.label === "partial");
    const movingCurrentSeg = curOrd !== null && movedOrdSet.has(curOrd);
    const isLeavingCurrentView =
      (state.speakerFilterMode === "speaker" && state.selectedSpeakerName !== target) ||
      state.speakerFilterMode === "unassigned";

    let nextKeepOrd = curOrd ?? ordList[0];
    let shouldAutoPlay = false;

    if (movingCurrentSeg && (isLeavingCurrentView || (isSingle && !isPartialSingle && store.settings.auto_next_on_rate))) {
      const posBefore = state.filteredIndices.indexOf(state.currentSegIndex);
      let candidateIdx = -1;
      if (posBefore >= 0) {
        for (let p = posBefore + 1; p < state.filteredIndices.length; p++) {
          const idx = state.filteredIndices[p];
          if (!movedOrdSet.has(Number(segs[idx]?.ordinal))) {
            candidateIdx = idx;
            break;
          }
        }
        if (candidateIdx < 0 && isLeavingCurrentView) {
          for (let p = posBefore - 1; p >= 0; p--) {
            const idx = state.filteredIndices[p];
            if (!movedOrdSet.has(Number(segs[idx]?.ordinal))) {
              candidateIdx = idx;
              break;
            }
          }
        }
      }
      if (candidateIdx >= 0 && segs[candidateIdx]) {
        nextKeepOrd = segs[candidateIdx].ordinal;
        shouldAutoPlay = Boolean(store.settings.auto_next_on_rate && !(isSingle && isPartialSingle));
      } else if (isLeavingCurrentView) {
        nextKeepOrd = null;
      }
    }

    const opSnap = {
      batchId: state.currentBatch,
      ordinals: ordList,
      targets: targets.map(({ ordinal, identity }) => ({ ordinal, identity })),
      target,
      affectedPaths: targets.map(({ seg: s }) => s.path || s.file || s.audio_file || "").filter(Boolean),
      prevOrd: curOrd ?? ordList[0],
      prevSpeaker: state.activeSpeaker,
      prevFilter: state.filter,
      prevSearch: state.search,
      prevSeedMode: state.seedMode,
      savedPad: state.activeContextPad,
      savedCust: state.contextPadCustomized,
      expectedStructureRevision: state.detail?.structure_revision,
      isSingle,
      isPartialSingle,
      nextKeepOrd,
      shouldAutoPlay,
      shouldClearSel: Boolean(clearSelection && (ordList.length > 1 || fromDrag)),
    };

    let succeeded = false;
    await svc.cmd.runSegmentOp(async () => {
      try {
        const saved = await svc.sync.flushPendingSave();
        if (!saved) {
          svc.deckView.syncDecisionGridState();
          return;
        }
        if (!(await svc.seed.flushSeedSaves())) {
          toast.error("选种状态保存存在失败，已取消改归人物，请确认后重试");
          svc.deckView.syncDecisionGridState();
          return;
        }
        if ((opSnap.expectedStructureRevision ?? null) !== (state.detail?.structure_revision ?? null)) {
          toast.warn(STALE_REASSIGN_HINT);
          svc.deckView.syncDecisionGridState();
          return;
        }
        if (!svc.ops.resolveTargetIndices(opSnap.batchId, opSnap.targets)) {
          svc.deckView.syncDecisionGridState();
          return;
        }
        const requestSaveSeq = svc.sync.saveSeq;
        const payload = svc.withExpectedStructureRevision(
          {
            ordinals: opSnap.ordinals,
            target_speaker: opSnap.target,
          },
          opSnap.expectedStructureRevision
        );
        const res = await api.post(`/api/batches/${encodeURIComponent(opSnap.batchId)}/segments/reassign`, payload);
        svc.recordRecentReassignSpeaker?.(opSnap.target);
        if (opSnap.shouldClearSel && state.selectedSegIndices.size > 0) {
          state.selectedSegIndices.clear();
          svc.renderMultiSelectBar();
        }
        const updated = res?.detail || res;
        if (updated) {
          svc.loader.applyBatchDetail(updated, {
            keepSpeaker: true,
            keepOrdinal: opSnap.nextKeepOrd,
            preserveUndo: true,
            autoPlay: Boolean(opSnap.shouldAutoPlay && opSnap.nextKeepOrd != null && opSnap.nextKeepOrd !== opSnap.prevOrd),
            requestSaveSeq,
          });
        }
        const undoLabel = !opSnap.isSingle
          ? `批量改归 ${opSnap.ordinals.length} 段至 ${opSnap.target}`
          : opSnap.isPartialSingle
          ? `改归 ${opSnap.target}（保留混入）`
          : `归入 ${opSnap.target}`;
        svc.undo.pushBatchEditUndo({
          label: undoLabel,
          opId: res?.op_id ?? res?.undo_op_id ?? null,
          syncDetail: updated || null,
          prevOrdinal: opSnap.prevOrd,
          prevSpeaker: opSnap.prevSpeaker,
          prevFilter: opSnap.prevFilter,
          prevSearch: opSnap.prevSearch,
          prevSeedMode: opSnap.prevSeedMode,
          prevContextPad: opSnap.savedPad,
          prevContextPadCustomized: opSnap.savedCust,
          affectedPaths: opSnap.affectedPaths,
        });
        toast.success(
          !opSnap.isSingle
            ? `已将 ${opSnap.ordinals.length} 段改归到「${opSnap.target}」`
            : opSnap.isPartialSingle
            ? `已改归「${opSnap.target}」（保留部分混入）`
            : `已确认为「${opSnap.target}」`,
          1800
        );
        succeeded = true;
      } catch (err) {
        if (await svc.handleStructureConflict(err, opSnap.batchId, "改归人物")) return;
        toast.error(`改归人物失败：${err.message}`);
        svc.deckView.syncDecisionGridState();
      }
    });
    return succeeded;
  }

  async function assignOrConfirmSpeakerInAllView(targetSpeaker) {
    const seg = svc.seg();
    const target = String(targetSpeaker || "").trim();
    if (!state.currentBatch || svc.cmd.isInteractionLocked() || !seg || !target) {
      svc.deckView.syncDecisionGridState();
      return;
    }
    const rev = svc.rev(seg);
    const isPartial = rev?.label === "partial";
    const isSameConcreteSpeaker =
      !svc.isMinorSpeakerLabel(seg.speaker_label, seg.speaker_kind) &&
      String(seg.speaker_label || "").trim() === target;

    if (isPartial && isSameConcreteSpeaker) {
      toast.info(`当前已归属「${target}」并含混入区，如需去掉混入请点「清除混入」`, 2400);
      svc.deckView.syncDecisionGridState(seg);
      return;
    }
    if (!isPartial && svc.confirmedSpeakerInAllView(seg, rev) === target) {
      clearCurrentDecisionLabel();
      return;
    }
    if (!isPartial && isSameConcreteSpeaker) {
      await applyDecision("correct");
      return;
    }
    await reassignSegmentsToSpeaker([seg.ordinal], target, { clearSelection: false });
  }

  function stepSegment(delta) {
    if (svc.cmd.isInteractionLocked() || !state.filteredIndices.length) return;
    const pos = state.filteredIndices.indexOf(state.currentSegIndex);
    if (pos < 0) {
      svc.deckView.selectSegment(state.filteredIndices[0], true);
      return;
    }
    const nextPos = pos + delta;
    if (nextPos >= 0 && nextPos < state.filteredIndices.length) {
      svc.deckView.selectSegment(state.filteredIndices[nextPos], true);
    }
  }

  return {
    handleBoundaryChange,
    resetBoundaryAdjust,
    handleIntervalsChange,
    clearPartialIntervals,
    applyDecision,
    clearCurrentDecisionLabel,
    reassignSegmentsToSpeaker,
    assignOrConfirmSpeakerInAllView,
    handleSttUnavailable,
    reconcileBoundaryTextOnSigChange,
    clearSttDraftStashForResponse,
    clearBoundaryManualDrafts,
    stepSegment,
  };
}
