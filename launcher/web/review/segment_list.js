/**
 * Voice Extractor Studio — Virtualized Segment List & Inline Transcript Edit Controller
 */

import { applyManualTextToReview, attachSegmentIdentity, resolveSegmentAudioRel } from "./sync_store.js";
import { segAudioIdentity } from "./undo_controller.js";

const OVERSCAN = 6;
const PARTIAL_TRANSCRIPT_PLACEHOLDER = "多段以 ;; 分隔，留空自动截取";
const DEFAULT_TRANSCRIPT_PLACEHOLDER = "输入或校对台词";

function hasNumericScore(seg) {
  return seg && seg.score !== null && seg.score !== undefined && seg.score !== "" && Number.isFinite(Number(seg.score));
}

export function createSegmentListController(svc) {
  const { container, state, deck, ctx, ROW_HEIGHT, DECISION_MAP, REJECT_LABELS, ALL_SPEAKERS_DEFECT_LABELS } = svc;
  const { store, toast, escapeHtml } = ctx;

  let inlineEditClosing = false;
  let bottomTranscriptClosing = false;

  function matchesFilter(seg, filterKey) {
    if (filterKey === "seeds") return svc.seed.isEffectiveSeed(seg);
    const rev = svc.rev(seg);
    const lbl = rev?.label || "";
    if (svc.isSpeakerAttributionView()) {
      const confirmed = Boolean(svc.confirmedSpeakerInAllView(seg, rev));
      switch (filterKey) {
        case "unreviewed":
          return !confirmed && lbl !== "partial" && !ALL_SPEAKERS_DEFECT_LABELS.has(lbl);
        case "correct":
          return confirmed;
        case "rejected":
          return ALL_SPEAKERS_DEFECT_LABELS.has(lbl);
        case "partial":
          return lbl === "partial";
        case "borderline":
          return Boolean(seg.high_confidence_borderline || seg.view === "B");
        default:
          return true;
      }
    }
    switch (filterKey) {
      case "unreviewed":
        return !lbl;
      case "correct":
        return lbl === "correct";
      case "rejected":
        return REJECT_LABELS.has(lbl);
      case "partial":
        return lbl === "partial";
      case "borderline":
        return Boolean(seg.high_confidence_borderline || seg.view === "B");
      default:
        return true;
    }
  }

  function rebuildFiltered(keepScroll = true) {
    const segs = state.detail?.segments || [];
    const q = state.search.trim().toLowerCase();
    const counts = { all: 0, unreviewed: 0, correct: 0, rejected: 0, partial: 0, borderline: 0, seeds: 0 };
    const indices = [];

    let reviewedTotal = 0;
    for (let i = 0; i < segs.length; i++) {
      const seg = segs[i];
      if (state.reviews[String(seg.ordinal)]?.label) reviewedTotal++;
      if (!svc.segMatchesActiveSpeaker(seg)) continue;

      counts.all++;
      if (svc.seed.isEffectiveSeed(seg)) counts.seeds++;
      if (matchesFilter(seg, "unreviewed")) counts.unreviewed++;
      if (matchesFilter(seg, "correct")) counts.correct++;
      if (matchesFilter(seg, "rejected")) counts.rejected++;
      if (matchesFilter(seg, "partial")) counts.partial++;
      if (matchesFilter(seg, "borderline")) counts.borderline++;

      if (!matchesFilter(seg, state.filter)) continue;
      if (q) {
        const hay = `${seg.ordinal} #${seg.ordinal} ${seg.speaker_label || ""} ${seg.filename || ""} ${svc.displayText(seg)}`.toLowerCase();
        if (!hay.includes(q)) continue;
      }
      indices.push(i);
    }

    if (state.sort && state.sort !== "ordinal" && indices.length > 1) {
      indices.sort((ai, bi) => {
        const aSeg = segs[ai];
        const bSeg = segs[bi];
        let diff = 0;
        if (state.sort === "suspicion") {
          diff = (Number(bSeg.suspicion_score ?? 0) || 0) - (Number(aSeg.suspicion_score ?? 0) || 0);
        } else if (state.sort === "score_asc" || state.sort === "score_desc") {
          const aHas = hasNumericScore(aSeg);
          const bHas = hasNumericScore(bSeg);
          if (aHas !== bHas) return aHas ? -1 : 1;
          if (aHas && bHas) {
            diff = state.sort === "score_asc" ? Number(aSeg.score) - Number(bSeg.score) : Number(bSeg.score) - Number(aSeg.score);
          }
        } else if (state.sort === "dur_asc") {
          diff = (Number(aSeg.duration) || 0) - (Number(bSeg.duration) || 0);
        }
        return diff !== 0 ? diff : (aSeg.ordinal || 0) - (bSeg.ordinal || 0);
      });
    }

    state.filteredIndices = indices;
    state.filterCounts = counts;

    container.querySelector("#rev-progress-pill").textContent = `已复核 ${reviewedTotal} / ${segs.length}`;
    for (const [key, val] of Object.entries(counts)) {
      const el = container.querySelector(`[data-fc="${key}"]`);
      if (el) el.textContent = String(val);
    }
    if (state.seedMode) svc.seed.updateSeedStats();

    const viewport = container.querySelector("#rev-vlist-viewport");
    const spacer = container.querySelector("#rev-vlist-spacer");
    spacer.style.height = `${Math.max(indices.length * ROW_HEIGHT, 1)}px`;
    if (!keepScroll) viewport.scrollTop = 0;
    renderVirtualRows();
    svc.stt.syncButton();
    svc.seed.syncTrustMainButton();
  }

  function getActiveInlineEditEl() {
    return container.querySelector("#rev-vlist-spacer input.seg-inline-edit");
  }

  function clearInlineEditState() {
    state.inlineEditOrd = null;
    state.inlineEditRawVal = "";
    state.inlineEditInitialVal = "";
    state.inlineEditDraftVal = "";
    state.inlineEditIsPartial = false;
    state.inlineEditHadOverride = false;
  }

  function computeInlineEditSnapshot(seg, rev = svc.rev(seg)) {
    const isPartial = rev?.label === "partial";
    const hasOverride = isPartial
      ? rev?.partial_text !== undefined && rev?.partial_text !== null
      : rev?.revised_text !== undefined && rev?.revised_text !== null;
    const rawVal = isPartial
      ? String(rev?.partial_text || "")
      : hasOverride
      ? String(rev.revised_text)
      : String(seg?.text || "");
    const initialVal =
      isPartial && /[\r\n]/.test(rawVal)
        ? rawVal
            .split(/\r\n|\r|\n/)
            .map((s) => s.trim())
            .filter(Boolean)
            .join(" ;; ")
        : /[\r\n]/.test(rawVal)
        ? rawVal.replace(/\r\n|\r|\n/g, " ")
        : rawVal;
    return { isPartial, hasOverride, rawVal, initialVal };
  }

  function clearBottomTranscriptState() {
    state.bottomTranscriptOrd = null;
    state.bottomTranscriptInitialVal = "";
    state.bottomTranscriptDraftVal = "";
    state.bottomTranscriptDirty = false;
  }

  function syncBottomTranscriptBar(seg = svc.seg()) {
    const bar = container.querySelector("#rev-bottom-transcript-bar");
    const input = container.querySelector("#rev-bottom-transcript-input");
    const labelEl = container.querySelector("#rev-bottom-transcript-label");
    const hintEl = container.querySelector("#rev-bottom-transcript-hint");
    if (!bar || !input) return;

    const enabled = Boolean(store.settings.review_show_bottom_transcript);
    if (!enabled || !seg) {
      bar.classList.add("is-hidden");
      bar.classList.remove("is-partial");
      clearBottomTranscriptState();
      return;
    }

    bar.classList.remove("is-hidden");
    const rev = svc.rev(seg);
    const snap = computeInlineEditSnapshot(seg, rev);
    const ordNum = Number(seg.ordinal);
    const locked = svc.cmd.isInteractionLocked() || svc.isRegroupPending();

    bar.classList.toggle("is-partial", snap.isPartial);
    if (labelEl) labelEl.textContent = snap.isPartial ? "保留段台词" : "台词";
    if (hintEl) {
      hintEl.textContent = snap.isPartial ? "多段以 ;; 分隔" : "";
      hintEl.classList.toggle("is-hidden", !snap.isPartial);
    }
    input.placeholder = snap.isPartial ? PARTIAL_TRANSCRIPT_PLACEHOLDER : DEFAULT_TRANSCRIPT_PLACEHOLDER;
    input.readOnly = locked;
    input.setAttribute("aria-busy", locked ? "true" : "false");
    input.title = svc.isRegroupPending() ? svc.REGROUP_PENDING_HINT : "";

    if (state.inlineEditOrd !== null && Number(state.inlineEditOrd) === ordNum) {
      state.bottomTranscriptOrd = ordNum;
      state.bottomTranscriptInitialVal = state.inlineEditInitialVal;
      state.bottomTranscriptDraftVal = state.inlineEditDraftVal;
      state.bottomTranscriptDirty = state.inlineEditDraftVal !== state.inlineEditInitialVal;
      if (input.value !== state.inlineEditDraftVal) input.value = state.inlineEditDraftVal;
      return;
    }

    if (state.bottomTranscriptOrd === ordNum && state.bottomTranscriptDirty) {
      if (input.value !== state.bottomTranscriptDraftVal) input.value = state.bottomTranscriptDraftVal;
      return;
    }

    state.bottomTranscriptOrd = ordNum;
    state.bottomTranscriptInitialVal = snap.initialVal;
    state.bottomTranscriptDraftVal = snap.initialVal;
    state.bottomTranscriptDirty = false;
    const wasFocused = document.activeElement === input;
    if (input.value !== snap.initialVal) {
      input.value = snap.initialVal;
      if (wasFocused) {
        try {
          const end = snap.initialVal.length;
          input.setSelectionRange?.(end, end);
        } catch {
          // ignore selection errors
        }
      }
    }
  }

  function syncCleanInlineEditFromSeg(seg, rev = svc.rev(seg)) {
    let syncedInline = false;
    if (seg && state.inlineEditOrd !== null && Number(seg.ordinal) === Number(state.inlineEditOrd)) {
      const inlineEl = getActiveInlineEditEl();
      const liveDraftVal = inlineEl ? inlineEl.value : state.inlineEditDraftVal;
      if (liveDraftVal === state.inlineEditInitialVal) {
        const snap = computeInlineEditSnapshot(seg, rev);
        state.inlineEditRawVal = snap.rawVal;
        state.inlineEditInitialVal = snap.initialVal;
        state.inlineEditDraftVal = snap.initialVal;
        state.inlineEditIsPartial = snap.isPartial;
        state.inlineEditHadOverride = snap.hasOverride;
        if (inlineEl) {
          const wasFocused = document.activeElement === inlineEl;
          if (inlineEl.value !== snap.initialVal) {
            inlineEl.value = snap.initialVal;
            if (wasFocused) {
              try {
                const end = snap.initialVal.length;
                inlineEl.setSelectionRange(end, end);
              } catch {
                // ignore selection errors on detached inputs
              }
            }
          }
          const nextPlaceholder = snap.isPartial ? PARTIAL_TRANSCRIPT_PLACEHOLDER : DEFAULT_TRANSCRIPT_PLACEHOLDER;
          if (inlineEl.placeholder !== nextPlaceholder) inlineEl.placeholder = nextPlaceholder;
        }
        syncedInline = true;
      }
    }
    if (seg && state.bottomTranscriptOrd !== null && Number(seg.ordinal) === Number(state.bottomTranscriptOrd) && !state.bottomTranscriptDirty) {
      syncBottomTranscriptBar(seg);
    }
    return syncedInline;
  }

  function buildVirtualRowParts(seg, segIdx, { blind, allSpkView }) {
    const rev = svc.rev(seg);
    const dec = rev?.label ? DECISION_MAP[rev.label] : null;
    const isActive = segIdx === state.currentSegIndex;
    const isMultiSel = state.selectedSegIndices.has(segIdx);
    const isNeighborHover = segIdx === state.hoveredNeighborSegIdx;
    const isInlineEditing = state.inlineEditOrd !== null && Number(seg.ordinal) === state.inlineEditOrd;
    const rawText = svc.displayText(seg);
    const text = rawText || "(无文本)";
    const qc = seg.row?.diagnostics?.acoustic_qc || {};
    const grade = qc.quality_grade || "";
    const gradeCls = grade === "Gold" ? "grade-gold" : grade === "Silver" ? "grade-silver" : grade === "Review" ? "grade-review" : "";
    const scoreHtml = !blind && seg.score != null ? `<span class="seg-score mono">${Number(seg.score).toFixed(2)}</span>` : "";
    const gradeHtml = !blind && grade ? `<span class="seg-grade ${gradeCls}">${escapeHtml(grade)}</span>` : "";

    let spkHtml = "";
    if (seg.speaker_label && !(allSpkView && rev?.label === "wrong")) {
      if (allSpkView) {
        const activeSpk = svc.attributedActiveSpeakerInAllView(seg, rev);
        if (activeSpk) {
          spkHtml = `<span class="seg-spk-tag is-confirmed truncate" title="已归属：${escapeHtml(activeSpk)}">✓ ${escapeHtml(seg.speaker_label)}</span>`;
        } else if (svc.isMinorSpeakerLabel(seg.speaker_label, seg.speaker_kind)) {
          spkHtml = `<span class="seg-spk-tag is-minor truncate" title="${escapeHtml(seg.speaker_label)}">${escapeHtml(seg.speaker_label)}</span>`;
        } else {
          spkHtml = `<span class="seg-spk-tag truncate" title="${escapeHtml(seg.speaker_label)}">${escapeHtml(seg.speaker_label)}</span>`;
        }
      } else {
        spkHtml = `<span class="seg-spk-tag truncate">${escapeHtml(seg.speaker_label)}</span>`;
      }
    }

    const multiCheckHtml = isMultiSel ? `<span class="seg-multi-check" aria-hidden="true"></span>` : "";
    let textPreviewHtml = "";
    if (isInlineEditing) {
      const placeholder = state.inlineEditIsPartial ? PARTIAL_TRANSCRIPT_PLACEHOLDER : DEFAULT_TRANSCRIPT_PLACEHOLDER;
      textPreviewHtml = `<input class="seg-inline-edit" type="text" data-inline-edit-ord="${seg.ordinal}" value="${escapeHtml(state.inlineEditDraftVal)}" placeholder="${escapeHtml(placeholder)}" aria-label="编辑台词 #${svc.padOrd(seg.ordinal)}" />`;
    } else if (seg.stt_pending) {
      textPreviewHtml = `<span class="seg-stt-pending"><span class="stt-pulse-dot" aria-hidden="true"></span>STT 识别中…</span>`;
    } else {
      const isPartialSeg = rev?.label === "partial";
      const previewTitle = rawText
        ? `${rawText}（双击修改${isPartialSeg ? "保留段" : ""}台词）`
        : `双击输入${isPartialSeg ? "保留段" : ""}台词`;
      textPreviewHtml = `<span class="seg-text-preview truncate" title="${escapeHtml(previewTitle)}">${escapeHtml(text)}</span>`;
    }

    const isDraggable = Boolean(
      !isInlineEditing &&
        svc.concreteSpeakers().length > 0 &&
        svc.isBatchStructureEditable()
    );
    const isDragging = Boolean(
      state.dragReassign &&
        state.dragReassign.batchId === state.currentBatch &&
        Array.isArray(state.dragReassign.ordinals) &&
        state.dragReassign.ordinals.includes(Number(seg.ordinal))
    );

    const rowClasses = [
      "vlist-row",
      isActive ? "is-active" : "",
      isMultiSel ? "is-multi-selected" : "",
      isNeighborHover ? "is-neighbor-hover" : "",
      isInlineEditing ? "is-inline-editing" : "",
      isDraggable ? "is-draggable" : "",
      isDragging ? "is-dragging" : "",
    ]
      .filter(Boolean)
      .join(" ");

    let badgeHtml = "";
    if (state.seedMode) {
      badgeHtml = svc.seed.isEffectiveSeed(seg) ? `<span class="dec-badge dec-seed">种子</span>` : "";
    } else if (allSpkView) {
      if (rev?.label === "partial") {
        badgeHtml = `<span class="dec-badge dec-partial">${DECISION_MAP.partial.short}</span>`;
      } else if (rev?.label && ALL_SPEAKERS_DEFECT_LABELS.has(rev.label) && dec) {
        badgeHtml = `<span class="dec-badge dec-${dec.label}">${dec.short}</span>`;
      }
    } else if (dec) {
      badgeHtml = `<span class="dec-badge dec-${dec.label}">${dec.short}</span>`;
    }

    const coreDur = svc.deckView.getSegmentCoreDuration(seg);
    const effDur = svc.deckView.getEffectiveSegmentDuration(seg);
    const hasBounds = Math.abs(effDur - coreDur) > 0.005;
    const durHtml = `<span class="seg-dur mono${hasBounds ? " is-adjusted" : ""}"${hasBounds ? ` title="已调边界: ${effDur.toFixed(2)}s（原始 ${coreDur.toFixed(2)}s）"` : ""}>${effDur.toFixed(2)}s</span>`;

    const topInnerHtml = `
      <span class="seg-ord mono">#${svc.padOrd(seg.ordinal)}</span>
      ${spkHtml}
      ${gradeHtml}
      ${scoreHtml}
      ${durHtml}
      ${multiCheckHtml}
    `;

    return { rowClasses, topInnerHtml, textPreviewHtml, badgeHtml, isInlineEditing, isDraggable };
  }

  function buildVirtualRowHtml(seg, segIdx, pos, ctxFlags) {
    const parts = buildVirtualRowParts(seg, segIdx, ctxFlags);
    const dragAttr = parts.isDraggable ? ' draggable="true"' : "";
    return `
      <div class="${parts.rowClasses}" data-seg-idx="${segIdx}"${dragAttr} style="top:${pos * ROW_HEIGHT}px;">
        <div class="vlist-row-top">${parts.topInnerHtml}</div>
        <div class="vlist-row-bottom">
          ${parts.textPreviewHtml}
          ${parts.badgeHtml}
        </div>
      </div>
    `;
  }

  function renderSingleVirtualRow(rowEl, segIdx) {
    const seg = svc.seg(segIdx);
    if (!rowEl || !seg) return false;
    const parts = buildVirtualRowParts(seg, segIdx, {
      blind: Boolean(store.settings.blind_mode),
      allSpkView: svc.isSpeakerAttributionView(),
    });
    rowEl.className = parts.rowClasses;
    rowEl.dataset.segIdx = String(segIdx);
    if (parts.isDraggable) rowEl.setAttribute("draggable", "true");
    else rowEl.removeAttribute("draggable");
    rowEl.innerHTML = `
      <div class="vlist-row-top">${parts.topInnerHtml}</div>
      <div class="vlist-row-bottom">
        ${parts.textPreviewHtml}
        ${parts.badgeHtml}
      </div>
    `;
    return true;
  }

  function restoreInlineEditRowDom(segIdx) {
    const spacer = container.querySelector("#rev-vlist-spacer");
    if (!spacer) return;
    const existingInput = getActiveInlineEditEl();
    const row =
      existingInput?.closest(".vlist-row") ||
      (segIdx >= 0 ? spacer.querySelector(`.vlist-row[data-seg-idx="${segIdx}"]`) : null);
    if (!row) return;
    if (segIdx >= 0 && renderSingleVirtualRow(row, segIdx)) return;
    renderVirtualRows();
  }

  function startInlineEdit(segIdx) {
    if (svc.cmd.isInteractionLocked()) return;
    if (svc.isRegroupPending()) {
      toast.warn(svc.REGROUP_PENDING_HINT);
      return;
    }
    const seg = svc.seg(segIdx);
    if (!seg) return;
    const targetOrd = Number(seg.ordinal);
    if (!Number.isFinite(targetOrd)) return;

    if (state.inlineEditOrd === targetOrd) {
      const existing = getActiveInlineEditEl();
      if (existing) {
        existing.focus({ preventScroll: true });
        existing.select();
        return;
      }
    } else if (state.inlineEditOrd !== null) {
      commitInlineEdit();
    }

    if (state.currentSegIndex !== segIdx) {
      svc.deckView.selectSegment(segIdx, false);
    }

    const liveSeg = svc.seg(segIdx);
    if (!liveSeg) return;
    const { isPartial, hasOverride, rawVal, initialVal } = computeInlineEditSnapshot(liveSeg, svc.rev(liveSeg));

    state.inlineEditOrd = Number(liveSeg.ordinal);
    state.inlineEditRawVal = rawVal;
    state.inlineEditInitialVal = initialVal;
    state.inlineEditDraftVal = initialVal;
    state.inlineEditIsPartial = isPartial;
    state.inlineEditHadOverride = hasOverride;

    const spacer = container.querySelector("#rev-vlist-spacer");
    const row = spacer?.querySelector(`.vlist-row[data-seg-idx="${segIdx}"]`) || null;
    if (row) renderSingleVirtualRow(row, segIdx);
    else {
      scrollSegIntoView(segIdx);
      renderVirtualRows();
    }

    const input = getActiveInlineEditEl();
    if (input) {
      input.value = initialVal;
      input.focus({ preventScroll: true });
      input.select();
    }
    syncBottomTranscriptBar(liveSeg);
  }

  function commitManualTranscriptForOrd(ordNum, nextVal, initialVal, { scheduleSave = true, rerender = true } = {}) {
    const committedVal = nextVal.trim() === "" ? "" : nextVal;
    const segs = state.detail?.segments || [];
    const segIdx = segs.findIndex((s) => Number(s.ordinal) === ordNum);
    const seg = segIdx >= 0 ? segs[segIdx] : null;
    const changed = Boolean(seg) && !svc.isRegroupPending() && committedVal !== initialVal;
    if (!changed) {
      if (rerender) restoreInlineEditRowDom(segIdx);
      if (seg && Number(svc.seg()?.ordinal) === ordNum) syncBottomTranscriptBar(seg);
      return false;
    }

    const ordStr = String(seg.ordinal);
    const segKey = svc.stt.segKey(seg);
    svc.undo.pushUndo([ordStr]);
    svc.stt.cancelAuto(segKey || seg);
    svc.stt.clearPendingEdit(seg);
    const draftSeq = svc.sync.recordTranscriptDraft(seg.ordinal);
    if (segKey) svc.stt.recordManualEdit(segKey, draftSeq);

    let rev = state.reviews[ordStr];
    if (!rev) {
      rev = attachSegmentIdentity({ ordinal: seg.ordinal, filename: seg.filename }, seg);
      state.reviews[ordStr] = rev;
    } else {
      attachSegmentIdentity(rev, seg);
    }
    const isPartial = rev.label === "partial";
    applyManualTextToReview(rev, isPartial, committedVal);

    const textDirtySeq = svc.sync.markDirty(ordNum);
    svc.sync.markManualTextDirty(ordNum, textDirtySeq);

    if (state.bottomTranscriptOrd === ordNum) {
      const snapAfter = computeInlineEditSnapshot(seg, rev);
      state.bottomTranscriptInitialVal = snapAfter.initialVal;
      state.bottomTranscriptDraftVal = snapAfter.initialVal;
      state.bottomTranscriptDirty = false;
    }

    if (rerender) {
      const spacer = container.querySelector("#rev-vlist-spacer");
      const existingRow = spacer?.querySelector(`.vlist-row[data-seg-idx="${segIdx}"]`) || null;
      if (existingRow) renderSingleVirtualRow(existingRow, segIdx);
      else restoreInlineEditRowDom(segIdx);
    }
    if (Number(svc.seg()?.ordinal) === ordNum) syncBottomTranscriptBar(seg);
    svc.stt.syncButton();
    if (!state.seedMode) svc.deckView.syncDecisionGridState(svc.seg());

    if (isPartial) {
      const { dur, effStart, effEnd } = svc.partial.segEffectiveBounds(seg, rev);
      svc.partial.warnIfPartialTextCountMismatch(rev, dur, svc.getIntervals(rev), effStart, effEnd);
    }

    const curSegNow = svc.seg();
    if (curSegNow && Number(curSegNow.ordinal) !== ordNum) {
      const curPath = curSegNow.path || curSegNow.file || curSegNow.audio_file || "";
      if (curPath && deck.path === curPath) {
        deck.setNeighbors(svc.computeDeckNeighbors(curSegNow));
      }
    }
    if (scheduleSave) svc.sync.scheduleSave(150);
    return true;
  }

  function commitInlineEdit({ scheduleSave = true, rerender = true } = {}) {
    if (inlineEditClosing || state.inlineEditOrd === null) return false;
    inlineEditClosing = true;
    try {
      const ordNum = state.inlineEditOrd;
      const input = getActiveInlineEditEl();
      const nextVal = String(input ? input.value : state.inlineEditDraftVal ?? "");
      const initialVal = state.inlineEditInitialVal;
      clearInlineEditState();
      if (state.bottomTranscriptOrd === ordNum) {
        state.bottomTranscriptDirty = false;
      }
      return commitManualTranscriptForOrd(ordNum, nextVal, initialVal, { scheduleSave, rerender });
    } finally {
      inlineEditClosing = false;
    }
  }

  function cancelInlineEdit({ rerender = true } = {}) {
    if (inlineEditClosing || state.inlineEditOrd === null) return;
    inlineEditClosing = true;
    try {
      const ordNum = state.inlineEditOrd;
      const segs = state.detail?.segments || [];
      const segIdx = segs.findIndex((s) => Number(s.ordinal) === ordNum);
      clearInlineEditState();
      if (state.bottomTranscriptOrd === ordNum) {
        state.bottomTranscriptDirty = false;
      }
      if (rerender) restoreInlineEditRowDom(segIdx);
      if (Number(svc.seg()?.ordinal) === ordNum) syncBottomTranscriptBar(svc.seg());
    } finally {
      inlineEditClosing = false;
    }
  }

  function commitBottomTranscriptEdit({ scheduleSave = true, rerender = true } = {}) {
    if (bottomTranscriptClosing || state.bottomTranscriptOrd === null) return false;
    if (state.inlineEditOrd !== null && Number(state.inlineEditOrd) === Number(state.bottomTranscriptOrd)) {
      return commitInlineEdit({ scheduleSave, rerender });
    }
    const input = container.querySelector("#rev-bottom-transcript-input");
    const nextVal = String(input ? input.value : state.bottomTranscriptDraftVal ?? "");
    const initialVal = state.bottomTranscriptInitialVal;
    const ordNum = Number(state.bottomTranscriptOrd);
    if (!state.bottomTranscriptDirty && nextVal === initialVal) return false;
    bottomTranscriptClosing = true;
    try {
      state.bottomTranscriptDirty = false;
      state.bottomTranscriptDraftVal = nextVal;
      return commitManualTranscriptForOrd(ordNum, nextVal, initialVal, { scheduleSave, rerender });
    } finally {
      bottomTranscriptClosing = false;
    }
  }

  function cancelBottomTranscriptEdit() {
    if (state.bottomTranscriptOrd === null) return;
    const ordNum = Number(state.bottomTranscriptOrd);
    const revertVal = state.bottomTranscriptInitialVal;
    state.bottomTranscriptDraftVal = revertVal;
    state.bottomTranscriptDirty = false;
    const input = container.querySelector("#rev-bottom-transcript-input");
    if (input) input.value = revertVal;
    if (state.inlineEditOrd !== null && Number(state.inlineEditOrd) === ordNum) {
      cancelInlineEdit({ rerender: true });
    }
  }

  function renderVirtualRows() {
    const viewport = container.querySelector("#rev-vlist-viewport");
    const spacer = container.querySelector("#rev-vlist-spacer");
    const indices = state.filteredIndices;
    if (!indices.length) {
      if (state.inlineEditOrd !== null) commitInlineEdit({ rerender: false });
      spacer.innerHTML = `<div class="muted" style="padding:28px 14px;text-align:center;font-size:12px;">当前筛选条件下没有片段</div>`;
      return;
    }

    const scrollTop = viewport.scrollTop;
    const viewH = viewport.clientHeight || 500;
    const startPos = Math.max(0, Math.floor(scrollTop / ROW_HEIGHT) - OVERSCAN);
    const endPos = Math.min(indices.length - 1, Math.ceil((scrollTop + viewH) / ROW_HEIGHT) + OVERSCAN);
    const ctxFlags = {
      blind: Boolean(store.settings.blind_mode),
      allSpkView: svc.isSpeakerAttributionView(),
    };
    const segs = state.detail.segments;

    if (state.inlineEditOrd !== null) {
      let activePos = -1;
      for (let pos = startPos; pos <= endPos; pos++) {
        if (Number(segs[indices[pos]]?.ordinal) === state.inlineEditOrd) {
          activePos = pos;
          break;
        }
      }
      const existingInput = getActiveInlineEditEl();
      const existingRow = existingInput?.closest(".vlist-row") || null;
      if (activePos >= 0 && existingRow && Number(existingInput.dataset.inlineEditOrd) === state.inlineEditOrd) {
        const activeSegIdx = indices[activePos];
        const activeSeg = segs[activeSegIdx];
        const parts = buildVirtualRowParts(activeSeg, activeSegIdx, ctxFlags);
        existingRow.className = parts.rowClasses;
        existingRow.dataset.segIdx = String(activeSegIdx);
        existingRow.removeAttribute("draggable");
        existingRow.style.top = `${activePos * ROW_HEIGHT}px`;
        const topEl = existingRow.querySelector(".vlist-row-top");
        if (topEl) topEl.innerHTML = parts.topInnerHtml;
        const bottomEl = existingRow.querySelector(".vlist-row-bottom");
        if (bottomEl) {
          bottomEl.querySelectorAll(".dec-badge").forEach((el) => el.remove());
          if (parts.badgeHtml) bottomEl.insertAdjacentHTML("beforeend", parts.badgeHtml);
        }
        for (const child of [...spacer.children]) {
          if (child !== existingRow) child.remove();
        }
        let beforeHtml = "";
        for (let pos = startPos; pos < activePos; pos++) {
          const segIdx = indices[pos];
          beforeHtml += buildVirtualRowHtml(segs[segIdx], segIdx, pos, ctxFlags);
        }
        let afterHtml = "";
        for (let pos = activePos + 1; pos <= endPos; pos++) {
          const segIdx = indices[pos];
          afterHtml += buildVirtualRowHtml(segs[segIdx], segIdx, pos, ctxFlags);
        }
        if (beforeHtml) {
          const tpl = document.createElement("template");
          tpl.innerHTML = beforeHtml;
          spacer.insertBefore(tpl.content, existingRow);
        }
        if (afterHtml) {
          const tpl = document.createElement("template");
          tpl.innerHTML = afterHtml;
          spacer.appendChild(tpl.content);
        }
        return;
      }
      if (activePos < 0) commitInlineEdit({ rerender: false });
    }

    let html = "";
    for (let pos = startPos; pos <= endPos; pos++) {
      const segIdx = indices[pos];
      html += buildVirtualRowHtml(segs[segIdx], segIdx, pos, ctxFlags);
    }
    spacer.innerHTML = html;
  }

  function scrollSegIntoView(segIdx) {
    const pos = state.filteredIndices.indexOf(segIdx);
    if (pos < 0) return;
    const viewport = container.querySelector("#rev-vlist-viewport");
    const top = pos * ROW_HEIGHT;
    const bottom = top + ROW_HEIGHT;
    if (top < viewport.scrollTop) {
      viewport.scrollTop = Math.max(0, top - 16);
    } else if (bottom > viewport.scrollTop + viewport.clientHeight) {
      viewport.scrollTop = bottom - viewport.clientHeight + 16;
    }
  }

  function bindInlineEditEvents(viewportEl = container.querySelector("#rev-vlist-viewport")) {
    if (!viewportEl) return () => {};

    const onDblClick = (ev) => {
      if (ev.target.closest(".seg-inline-edit")) {
        ev.stopPropagation();
        return;
      }
      if (ev.ctrlKey || ev.metaKey || ev.shiftKey || svc.cmd.isInteractionLocked()) return;
      if (svc.isRegroupPending()) {
        toast.warn(svc.REGROUP_PENDING_HINT);
        return;
      }
      const row = ev.target.closest(".vlist-row[data-seg-idx]");
      if (!row) return;
      const segIdx = Number(row.dataset.segIdx);
      if (!Number.isInteger(segIdx) || segIdx < 0) return;
      startInlineEdit(segIdx);
    };

    const onInput = (ev) => {
      if (!ev.target.matches("input.seg-inline-edit")) return;
      state.inlineEditDraftVal = ev.target.value;
      if (
        store.settings.review_show_bottom_transcript &&
        state.bottomTranscriptOrd !== null &&
        Number(state.bottomTranscriptOrd) === Number(state.inlineEditOrd)
      ) {
        state.bottomTranscriptDraftVal = ev.target.value;
        state.bottomTranscriptDirty = ev.target.value !== state.bottomTranscriptInitialVal;
        const bottomInput = container.querySelector("#rev-bottom-transcript-input");
        if (bottomInput && bottomInput.value !== ev.target.value) bottomInput.value = ev.target.value;
      }
    };

    const onKeyDown = (ev) => {
      if (!ev.target.matches("input.seg-inline-edit")) return;
      if (ev.key === "Enter") {
        if (ev.isComposing || ev.keyCode === 229) return;
        ev.preventDefault();
        ev.stopPropagation();
        commitInlineEdit();
      } else if (ev.key === "Escape") {
        ev.preventDefault();
        ev.stopPropagation();
        cancelInlineEdit();
      }
    };

    const onFocusOut = (ev) => {
      if (!ev.target.matches("input.seg-inline-edit")) return;
      if (inlineEditClosing || state.inlineEditOrd === null) return;
      commitInlineEdit();
    };

    viewportEl.addEventListener("dblclick", onDblClick);
    viewportEl.addEventListener("input", onInput);
    viewportEl.addEventListener("keydown", onKeyDown);
    viewportEl.addEventListener("focusout", onFocusOut);

    return () => {
      viewportEl.removeEventListener?.("dblclick", onDblClick);
      viewportEl.removeEventListener?.("input", onInput);
      viewportEl.removeEventListener?.("keydown", onKeyDown);
      viewportEl.removeEventListener?.("focusout", onFocusOut);
    };
  }

  function bindBottomTranscriptEvents() {
    const input = container.querySelector("#rev-bottom-transcript-input");
    if (!input) return () => {};

    const onInput = (ev) => {
      if (svc.cmd.isInteractionLocked() || svc.isRegroupPending()) {
        ev.target.value = state.bottomTranscriptDraftVal;
        return;
      }
      if (state.bottomTranscriptOrd === null) {
        const curSeg = svc.seg();
        if (!curSeg) return;
        syncBottomTranscriptBar(curSeg);
      }
      state.bottomTranscriptDraftVal = ev.target.value;
      state.bottomTranscriptDirty = state.bottomTranscriptDraftVal !== state.bottomTranscriptInitialVal;
      if (state.inlineEditOrd !== null && Number(state.inlineEditOrd) === Number(state.bottomTranscriptOrd)) {
        state.inlineEditDraftVal = state.bottomTranscriptDraftVal;
        const inlineEl = getActiveInlineEditEl();
        if (inlineEl && inlineEl.value !== state.bottomTranscriptDraftVal) {
          inlineEl.value = state.bottomTranscriptDraftVal;
        }
      }
    };

    const onKeyDown = (ev) => {
      if (ev.key === "Enter") {
        if (ev.isComposing || ev.keyCode === 229) return;
        ev.preventDefault();
        ev.stopPropagation();
        commitBottomTranscriptEdit();
        input.blur?.();
      } else if (ev.key === "Escape") {
        ev.preventDefault();
        ev.stopPropagation();
        cancelBottomTranscriptEdit();
        input.blur?.();
      }
    };

    const onBlur = () => {
      if (bottomTranscriptClosing || !state.bottomTranscriptDirty) return;
      commitBottomTranscriptEdit();
    };

    input.addEventListener("input", onInput);
    input.addEventListener("keydown", onKeyDown);
    input.addEventListener("blur", onBlur);

    return () => {
      input.removeEventListener?.("input", onInput);
      input.removeEventListener?.("keydown", onKeyDown);
      input.removeEventListener?.("blur", onBlur);
    };
  }

  function bindDragReassignEvents(viewportEl = container.querySelector("#rev-vlist-viewport")) {
    if (!viewportEl) return () => {};

    const onDragStart = (ev) => {
      if (
        ev.target?.closest?.(".seg-inline-edit") ||
        svc.cmd.isInteractionLocked() ||
        !svc.isBatchStructureEditable() ||
        !svc.concreteSpeakers().length
      ) {
        ev.preventDefault?.();
        return;
      }
      const row = ev.target?.closest?.(".vlist-row[data-seg-idx]");
      if (!row) return;
      const segIdx = Number(row.dataset?.segIdx);
      if (!Number.isInteger(segIdx) || segIdx < 0) return;

      const dragIndices =
        state.selectedSegIndices.has(segIdx) && state.selectedSegIndices.size >= 2
          ? [...state.selectedSegIndices]
          : [segIdx];
      const segs = state.detail?.segments || [];
      const targetMap = new Map();
      const spkSet = new Set();
      let hasUnattributed = false;
      for (const idx of dragIndices) {
        const s = segs[idx];
        if (!s || s.ordinal == null || !Number.isFinite(Number(s.ordinal))) continue;
        const ordNum = Number(s.ordinal);
        if (!targetMap.has(ordNum)) {
          targetMap.set(ordNum, {
            ordinal: ordNum,
            audioRel: resolveSegmentAudioRel(s),
            identity: segAudioIdentity(s),
          });
        }
        if (svc.isMinorSpeakerLabel(s.speaker_label, s.speaker_kind) || !String(s.speaker_label || "").trim()) {
          hasUnattributed = true;
        } else {
          spkSet.add(String(s.speaker_label).trim());
        }
      }
      const uniqueOrds = [...targetMap.keys()].sort((a, b) => a - b);
      if (!uniqueOrds.length) {
        ev.preventDefault?.();
        return;
      }
      const targets = uniqueOrds.map((ord) => targetMap.get(ord));
      const structureRevision = state.detail?.structure_revision ?? null;

      const allSameSpeaker = !hasUnattributed && spkSet.size === 1 ? [...spkSet][0] : "";
      svc.ops.closeWaveCtxMenu();
      svc.deckView.closeSpeakerPicker();
      state.dragReassign = {
        batchId: state.currentBatch,
        ordinals: uniqueOrds,
        allSameSpeaker,
        structureRevision,
        targets,
      };

      const labelText =
        uniqueOrds.length > 1
          ? `移动 ${uniqueOrds.length} 段片段至目标人物`
          : `移动 #${svc.padOrd(uniqueOrds[0])} 至目标人物`;
      if (ev.dataTransfer) {
        ev.dataTransfer.effectAllowed = "move";
        try {
          ev.dataTransfer.setData?.(
            "application/x-ve-segments",
            JSON.stringify({
              batchId: state.currentBatch,
              ordinals: uniqueOrds,
              allSameSpeaker,
              structureRevision,
              targets,
            })
          );
          ev.dataTransfer.setData?.("text/plain", labelText);
        } catch {
          // ignore restricted dataTransfer
        }
        if (typeof ev.dataTransfer.setDragImage === "function" && typeof document?.body?.appendChild === "function") {
          const ghost = document.createElement("div");
          ghost.className = "drag-reassign-ghost";
          ghost.textContent = uniqueOrds.length > 1 ? `移动 ${uniqueOrds.length} 段片段` : `移动 #${svc.padOrd(uniqueOrds[0])}`;
          document.body.appendChild(ghost);
          try {
            ev.dataTransfer.setDragImage(ghost, 14, 14);
          } catch {
            // ignore setDragImage errors
          }
          window.requestAnimationFrame(() => ghost.remove());
        }
      }

      const draggedSet = new Set(dragIndices);
      container.querySelectorAll("#rev-vlist-spacer .vlist-row[data-seg-idx]").forEach((el) => {
        if (draggedSet.has(Number(el.dataset?.segIdx))) el.classList.add("is-dragging");
      });
      svc.deckView.markDragDropCandidates(true);
    };

    const onDragEnd = () => {
      svc.deckView.clearDragReassignState();
    };

    viewportEl.addEventListener("dragstart", onDragStart);
    viewportEl.addEventListener("dragend", onDragEnd);
    return () => {
      viewportEl.removeEventListener?.("dragstart", onDragStart);
      viewportEl.removeEventListener?.("dragend", onDragEnd);
    };
  }

  return {
    isInlineEditClosing: () => inlineEditClosing,
    matchesFilter,
    rebuildFiltered,
    getActiveInlineEditEl,
    clearInlineEditState,
    clearBottomTranscriptState,
    syncBottomTranscriptBar,
    syncCleanInlineEditFromSeg,
    startInlineEdit,
    commitInlineEdit,
    cancelInlineEdit,
    commitBottomTranscriptEdit,
    cancelBottomTranscriptEdit,
    renderVirtualRows,
    scrollSegIntoView,
    bindInlineEditEvents,
    bindBottomTranscriptEvents,
    bindDragReassignEvents,
  };
}
