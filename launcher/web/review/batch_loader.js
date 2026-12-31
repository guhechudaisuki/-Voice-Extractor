/**
 * Voice Extractor Studio — Batch List, Folder Import & Batch Detail Loader
 */

import { snapshotMultiSelection, restoreMultiSelection } from "./sync_store.js";

const SOVITS_LANG_MAP = { ja: "JA", zh: "ZH", en: "EN", ko: "KO", yue: "YUE" };

function batchSummarySignature(batch) {
  if (!batch || typeof batch !== "object") return "";
  return JSON.stringify({
    name: batch.name || "",
    mtime: batch.mtime ?? null,
    mode: batch.mode || "",
    accepted_count: batch.accepted_count ?? null,
    speaker_count: batch.speaker_count ?? null,
    incomplete: Boolean(batch.incomplete),
    regroup_pending: Boolean(batch.regroup_pending),
    reviewed_count: batch.reviewed_count ?? null,
    exportable_reviewed_count: batch.exportable_reviewed_count ?? null,
    accepted_reviewable_count: batch.accepted_reviewable_count ?? null,
    has_review: Boolean(batch.has_review),
    exportable_count: batch.exportable_count ?? null,
    speakers: Array.isArray(batch.speakers) ? batch.speakers : null,
  });
}

export function createBatchLoader(svc) {
  const { container, state, deck, ctx } = svc;
  const { api, store, toast, escapeHtml, basename } = ctx;

  let importingFolder = false;

  function syncBatchSelectValue() {
    const sel = container.querySelector("#rev-batch-sel");
    if (!sel) return;
    const cur = state.currentBatch || "";
    if (sel.value !== cur) sel.value = cur;
  }

  function initUndoStackFromDetail(detail) {
    state.undoStack = [];
    if (Array.isArray(detail.structure_undo_ids)) {
      const ids = detail.structure_undo_ids
        .filter((id) => id !== null && id !== undefined && String(id).trim() !== "")
        .slice(-svc.MAX_UNDO);
      for (const opId of ids) {
        state.undoStack.push({
          kind: "batch_edit",
          label: "片段修改",
          opId: String(opId),
          prevOrdinal: null,
          prevSpeaker: undefined,
          affectedPaths: [],
        });
      }
      return;
    }
    const rawUndoDepth = Number(detail.undo_depth || 0);
    const serverUndoDepth = Number.isFinite(rawUndoDepth)
      ? Math.min(svc.MAX_UNDO, Math.max(0, Math.floor(rawUndoDepth)))
      : 0;
    for (let i = 0; i < serverUndoDepth; i++) {
      state.undoStack.push({
        kind: "batch_edit",
        label: "片段修改",
        opId: null,
        prevOrdinal: null,
        prevSpeaker: undefined,
        affectedPaths: [],
      });
    }
  }

  function syncExportLanguageHint(detail, batchChanged) {
    const expLangSel = container.querySelector("#exp-lang");
    if (!expLangSel || !(batchChanged || (!state.exportLangManual && !String(expLangSel.value || "").trim()))) {
      return;
    }
    const uniqueLangs = [
      ...new Set(
        (Array.isArray(detail.languages) ? detail.languages : [])
          .map((x) => String(x || "").trim().toLowerCase())
          .filter((x) => x && x !== "auto")
      ),
    ];
    if (uniqueLangs.length === 1) {
      const mapped = SOVITS_LANG_MAP[uniqueLangs[0]];
      if (mapped) {
        expLangSel.value = mapped;
        expLangSel.title = `已按批次语种自动选择 ${mapped}`;
      } else {
        expLangSel.value = "auto";
        const info = svc.formatLanguageDisplay(uniqueLangs[0]);
        expLangSel.title = `检测到语种 ${info ? info.label : uniqueLangs[0].toUpperCase()}（非 GPT-SoVITS 5 语种，导出自动设为 auto 保留原语种）`;
      }
    } else if (uniqueLangs.length > 1) {
      expLangSel.value = "auto";
      expLangSel.title = `检测到多语种（${uniqueLangs.map((c) => c.toUpperCase()).join(" / ")}），导出自动设为 auto`;
    } else {
      expLangSel.value = "auto";
      expLangSel.title = "导出语种标记（选 auto 时保留各句检测语种）";
    }
  }

  async function loadBatches(
    preferredName = "",
    preloadedBatches = null,
    { forceReload = false, preserveCurrentState = false } = {}
  ) {
    if (Array.isArray(preloadedBatches)) {
      state.batches = preloadedBatches;
    } else {
      try {
        state.batches = await api.get("/api/batches");
      } catch (err) {
        toast.error(`加载批次列表失败：${err.message}`);
        return;
      }
    }

    const sel = container.querySelector("#rev-batch-sel");
    if (!state.batches.length) {
      svc.cmd.closeActiveModal();
      sel.innerHTML = `<option value="">暂无批次</option><option value="__import__">+ 导入本地音频目录…</option>`;
      sel.value = "";
      state.currentBatch = "";
      state.loadedBatchSummarySig = "";
      state.detail = null;
      state.reviews = {};
      state.seedOverrides = {};
      svc.setSpeakerFilter("all", "");
      state.undoStack = [];
      state.seedMode = false;
      if (state.filter === "seeds") state.filter = "all";
      state.filterCounts = { all: 0, unreviewed: 0, correct: 0, rejected: 0, partial: 0, borderline: 0, seeds: 0 };
      state.filteredIndices = [];
      state.currentSegIndex = -1;
      state.selectedSegIndices.clear();
      state.lastAnchorSegIdx = -1;
      state.hoveredNeighborSegIdx = -1;
      svc.list.clearInlineEditState();
      svc.sync.resetAllTracking({ clearRev: true });
      state.detailReqSeq += 1;
      svc.seed.resetSeedSaveTracking();
      svc.stt.clearAll({ clearTracking: true });
      state.exportSpeakerManual = false;
      state.exportLangManual = false;
      const spkInputEmpty = container.querySelector("#exp-speaker");
      if (spkInputEmpty) spkInputEmpty.value = "";
      const onlyChkEmpty = container.querySelector("#exp-only-spk");
      if (onlyChkEmpty) onlyChkEmpty.checked = false;
      const expLangEmpty = container.querySelector("#exp-lang");
      if (expLangEmpty) expLangEmpty.value = "auto";
      svc.video.syncVideoSource(null);
      deck.setNeighbors([]);
      svc.deckView.renderAll();
      return;
    }

    const targetName =
      (preferredName && state.batches.some((b) => b.name === preferredName) && preferredName) ||
      (state.currentBatch && state.batches.some((b) => b.name === state.currentBatch) && state.currentBatch) ||
      state.batches[0].name;

    sel.innerHTML =
      state.batches
        .map((b) => {
          const modeTag = svc.BATCH_MODE_LABELS[b.mode] || "单角色";
          const spkStr = b.speaker_count ? ` · ${b.speaker_count}人` : "";
          const flags = `${b.has_review ? " · 已审" : ""}${b.incomplete ? " · 未完" : ""}${b.regroup_pending ? " · 待重整" : ""}`;
          return `<option value="${escapeHtml(b.name)}" ${b.name === targetName ? "selected" : ""}>${escapeHtml(b.name)} [${modeTag} · ${b.accepted_count || 0}句${spkStr}]${flags}</option>`;
        })
        .join("") + `<option value="__import__">+ 导入本地音频目录…</option>`;

    const targetBatch = state.batches.find((b) => b.name === targetName) || null;
    const nextSummarySig = batchSummarySignature(targetBatch);
    const sameBatch = Boolean(
      state.currentBatch && state.detail && state.detail.name === targetName && targetName === state.currentBatch
    );

    if (sameBatch) {
      if (preserveCurrentState && !forceReload && state.loadedBatchSummarySig && nextSummarySig === state.loadedBatchSummarySig) {
        return;
      }
      await loadBatchDetail(targetName, {
        keepSpeaker: true,
        keepOrdinal: svc.seg()?.ordinal ?? null,
        preserveContextPad: state.activeContextPad,
        preserveUndo: true,
        preserveSelection: true,
      });
      if (state.currentBatch === targetName) state.loadedBatchSummarySig = nextSummarySig;
      return;
    }

    await loadBatchDetail(targetName);
    if (state.currentBatch === targetName) state.loadedBatchSummarySig = nextSummarySig;
  }

  async function importAudioFolder(folder) {
    const cleanFolder = String(folder || "").trim();
    if (!cleanFolder || importingFolder) return;
    importingFolder = true;
    try {
      const res = await api.post("/api/batches/import-folder", { folder: cleanFolder });
      const batchName = res?.name || "";
      const count = Number(res?.imported_count ?? 0);
      toast.success(
        count > 0
          ? `已导入「${batchName || basename(cleanFolder)}」（共 ${count} 段音频）`
          : `已导入目录「${batchName || basename(cleanFolder)}」`
      );
      await loadBatches(batchName, Array.isArray(res?.batches) ? res.batches : null);
    } catch (err) {
      toast.error(`导入音频目录失败：${err.message}`);
    } finally {
      importingFolder = false;
    }
  }

  async function pickAndImportFolder() {
    try {
      const folder = await api.post("/api/dialog/pick-folder", {
        title: "选择本地音频目录",
        initial_dir: store.bootstrap?.directories?.output || "",
      });
      if (!folder) return;
      await importAudioFolder(folder);
    } catch (err) {
      toast.error(`选择目录失败：${err.message}`);
    }
  }

  async function handleNativeDrop(paths) {
    const clean = (paths || []).map((p) => String(p || "").trim()).filter(Boolean);
    if (!clean.length || importingFolder) return;
    importingFolder = true;
    try {
      const expanded = await api.post("/api/media/expand-paths", { paths: clean });
      const items = Array.isArray(expanded?.items) ? expanded.items : [];
      const dirs = items.filter((it) => it && it.is_dir && it.input);
      if (!dirs.length) {
        toast.warn("请拖入本地音频文件夹进行导入");
        return;
      }
      let lastBatchName = "";
      let lastBatches = null;
      let totalImported = 0;
      for (const dirItem of dirs) {
        const imp = await api.post("/api/batches/import-folder", { folder: dirItem.input });
        if (imp?.name) lastBatchName = imp.name;
        if (Array.isArray(imp?.batches)) lastBatches = imp.batches;
        totalImported += Number(imp?.imported_count ?? 0);
      }
      if (dirs.length === 1) {
        toast.success(
          totalImported > 0
            ? `已导入「${lastBatchName || dirs[0].name}」（共 ${totalImported} 段音频）`
            : `已导入目录「${lastBatchName || dirs[0].name}」`
        );
      } else {
        toast.success(`已导入 ${dirs.length} 个音频目录（共 ${totalImported} 段音频）`);
      }
      await loadBatches(lastBatchName, lastBatches);
    } catch (err) {
      toast.error(`导入音频目录失败：${err.message}`);
    } finally {
      importingFolder = false;
    }
  }

  async function loadBatchDetail(batchName, options = {}) {
    if (!batchName) return false;
    const opts = options && typeof options === "object" ? options : {};
    const {
      keepSpeaker = false,
      keepOrdinal = null,
      preserveContextPad = null,
      autoPlay = false,
      preserveUndo = false,
      preserveSelection = false,
      ensureVisible = false,
    } = opts;
    const staleRetry = Number.isFinite(Number(opts._staleRetry)) ? Number(opts._staleRetry) : 0;
    const ownedLock = staleRetry === 0;
    if (ownedLock && svc.cmd.isInteractionLocked()) {
      syncBatchSelectValue();
      return false;
    }

    const isBatchSwitch = Boolean(state.currentBatch && batchName !== state.currentBatch);
    if (ownedLock) {
      state.batchSwitching = true;
      state.loadingBatch = batchName;
      svc.ops.closeWaveCtxMenu();
      deck.cancelDrag?.();
      deck.pause();
      svc.syncSegmentOpButtons();
    }

    let reqId = 0;
    try {
      const saved = await svc.sync.flushPendingSave();
      if (!saved) {
        syncBatchSelectValue();
        toast.error(
          isBatchSwitch
            ? "当前批次标注尚未保存成功，已阻止切换批次，请先重试保存"
            : "当前批次标注保存失败，已取消刷新以免丢失修改",
          5200
        );
        return false;
      }
      if (!(await svc.seed.flushSeedSaves())) {
        syncBatchSelectValue();
        toast.error(
          isBatchSwitch
            ? "选种状态保存存在失败，已阻止切换批次，请确认后重试"
            : "选种状态保存存在失败，已取消刷新，请确认后重试",
          5200
        );
        return false;
      }
      if (batchName !== state.currentBatch) {
        svc.cmd.closeActiveModal();
        if (state.currentBatch) {
          await svc.stt.flushPendingAuto({ switchingBatch: true });
          // 若自动 STT 探活返回 stt_unavailable 并恢复了人工校对稿，必须在切批前落盘保存。
          if (svc.sync.hasSaveTimer() || svc.sync.isDirty() || svc.sync.pendingSaves > 0) {
            const savedAfterStt = await svc.sync.flushPendingSave({ drain: true });
            if (!savedAfterStt) {
              syncBatchSelectValue();
              toast.error("当前批次标注尚未保存成功，已阻止切换批次，请先重试保存", 5200);
              return false;
            }
          }
        }
        svc.stt.clearAll({ clearTracking: true });
      }
      deck.stop();
      reqId = ++state.detailReqSeq;
      const saveSeqAtStart = svc.sync.saveSeq;
      const { termSeq: reqStartTermSeq, tokenSeq: reqStartTokenSeq } = svc.stt.snapshotRequestCursor();
      const detail = await api.get(`/api/batches/${encodeURIComponent(batchName)}`);
      if (reqId !== state.detailReqSeq) return false;
      if (batchName === state.currentBatch && svc.sync.saveSeq !== saveSeqAtStart) {
        if (staleRetry < 2) {
          return await loadBatchDetail(batchName, { ...opts, _staleRetry: staleRetry + 1 });
        }
        return false;
      }
      applyBatchDetail(detail, {
        keepSpeaker,
        keepOrdinal,
        preserveContextPad,
        autoPlay,
        preserveUndo,
        preserveSelection,
        ensureVisible,
        reqStartTermSeq,
        reqStartTokenSeq,
        _fromLoadDetail: true,
      });
      syncBatchSelectValue();
      return true;
    } catch (err) {
      if (reqId && reqId !== state.detailReqSeq) return false;
      syncBatchSelectValue();
      toast.error(`加载批次「${batchName}」失败：${err.message}`);
      return false;
    } finally {
      if (ownedLock) {
        if (state.loadingBatch === batchName) state.loadingBatch = null;
        state.batchSwitching = false;
        syncBatchSelectValue();
        svc.syncSegmentOpButtons();
      }
    }
  }

  function applyBatchDetail(
    detail,
    {
      keepSpeaker = false,
      keepOrdinal = null,
      preserveContextPad = null,
      autoPlay = false,
      preserveUndo = false,
      preserveSelection = false,
      ensureVisible = false,
      discardLocalDraft = false,
      _fromLoadDetail = false,
      requestSaveSeq = null,
      reqStartTermSeq = null,
      reqStartTokenSeq = null,
      prevSpeaker = state.activeSpeaker,
    } = {}
  ) {
    svc.ops.closeWaveCtxMenu();
    if (!_fromLoadDetail) state.detailReqSeq += 1;

    const batchChanged = state.currentBatch !== detail.name;
    if (batchChanged) {
      svc.cmd.closeActiveModal();
      svc.seed.resetSeedSaveTracking();
      svc.stt.clearAll({ clearTracking: true });
      state.exportSpeakerManual = false;
      state.exportLangManual = false;
    }

    const prevSegs = state.detail?.segments || [];
    const selectionSnap =
      !batchChanged && preserveSelection
        ? snapshotMultiSelection(prevSegs, state.selectedSegIndices, state.lastAnchorSegIdx)
        : null;
    const pendingDraft = svc.sync.capturePendingDraftBeforeApply(prevSegs, { batchChanged, discardLocalDraft });

    state.currentBatch = detail.name;
    const summaryRow = state.batches.find((b) => b.name === detail.name);
    if (summaryRow) state.loadedBatchSummarySig = batchSummarySignature(summaryRow);
    else if (batchChanged) state.loadedBatchSummarySig = "";

    state.detail = detail;
    state.reviews = detail.reviews ? JSON.parse(JSON.stringify(detail.reviews)) : {};
    if (Object.prototype.hasOwnProperty.call(detail, "review_revision")) {
      const nextRev = svc.sync.normalizeRevision(detail.review_revision);
      if (nextRev === null) svc.sync.clearRevision();
      else svc.sync.setRevision(nextRev);
    } else if (batchChanged) {
      svc.sync.clearRevision();
    }
    state.seedOverrides =
      detail.seed_overrides && typeof detail.seed_overrides === "object"
        ? JSON.parse(JSON.stringify(detail.seed_overrides))
        : {};

    if (batchChanged || !preserveUndo) {
      initUndoStackFromDetail(detail);
    } else {
      svc.undo.syncStructureUndoStack(detail);
    }

    state.selectedSegIndices.clear();
    state.lastAnchorSegIdx = -1;
    state.hoveredNeighborSegIdx = -1;

    if (!batchChanged) {
      svc.stt.reconcileOnDetail(prevSegs, detail.segments || [], detail.name);
    }
    const { recentSavedAppliedKeys, mergedPendingDraftKey } = svc.sync.reapplyRecentAndPendingDraft(
      detail,
      pendingDraft,
      { batchChanged, discardLocalDraft, requestSaveSeq }
    );

    if (batchChanged || !(detail.segments || []).length || detail.regroup_pending === true) {
      state.seedMode = false;
      if (state.filter === "seeds") state.filter = "all";
    }
    if (detail.regroup_pending === true && state.markMode) {
      svc.ops.setToolMode(null);
    }

    svc.stt.replayCachedEvents(detail, { mergedPendingDraftKey, recentSavedAppliedKeys, reqStartTermSeq, reqStartTokenSeq });
    svc.undo.syncUndoButton();

    const prevSpeakerBeforeApply = prevSpeaker;
    const spkNames = new Set((detail.speakers || []).map((s) => s.speaker_label).filter(Boolean));
    const hasRemainingPool = spkNames.size > 0 && svc.remainingSegments(detail.segments).length > 0;
    if (
      !keepSpeaker ||
      (state.activeSpeaker &&
        !(state.speakerFilterMode === "unassigned" ? hasRemainingPool : spkNames.has(state.selectedSpeakerName)))
    ) {
      svc.setSpeakerFilter("all", "");
    }
    if (state.seedMode && spkNames.size > 0 && svc.isNonSeedableSpeaker(state.activeSpeaker)) {
      state.seedMode = false;
      if (state.filter === "seeds") state.filter = "all";
    }
    if (ensureVisible && keepOrdinal !== null && keepOrdinal !== undefined) {
      const targetSeg = (detail.segments || []).find((s) => Number(s.ordinal) === Number(keepOrdinal));
      if (targetSeg) {
        if (state.activeSpeaker && !svc.segMatchesActiveSpeaker(targetSeg)) {
          if (spkNames.has(targetSeg.speaker_label)) svc.setSpeakerFilter("speaker", targetSeg.speaker_label);
          else if (hasRemainingPool && svc.isRemainingSegment(targetSeg)) svc.setSpeakerFilter("unassigned", "");
          else svc.setSpeakerFilter("all", "");
        }
        if (state.seedMode && (svc.isNonSeedableSpeaker(state.activeSpeaker) || !targetSeg.is_seed)) {
          state.seedMode = false;
          if (state.filter === "seeds") state.filter = "all";
        }
        if (state.filter !== "all" && !svc.list.matchesFilter(targetSeg, state.filter)) {
          state.filter = "all";
        }
        const q = state.search.trim().toLowerCase();
        if (q) {
          const hay = `${targetSeg.ordinal} #${targetSeg.ordinal} ${targetSeg.speaker_label || ""} ${targetSeg.filename || ""} ${svc.displayText(targetSeg)}`.toLowerCase();
          if (!hay.includes(q)) {
            state.search = "";
            const searchInput = container.querySelector("#rev-search-input");
            if (searchInput) searchInput.value = "";
          }
        }
      }
    }

    syncExportLanguageHint(detail, batchChanged);

    const speakerUnchanged = prevSpeakerBeforeApply === state.activeSpeaker;
    svc.exportPanel.syncExportSpeakerState({
      preserveManual: !batchChanged && (speakerUnchanged || state.exportSpeakerManual),
      resetForNewBatch: batchChanged,
    });
    svc.exportPanel.syncExportVideoState({ resetChecked: batchChanged });
    if (batchChanged || !speakerUnchanged) {
      if (state.seedMode) svc.seed.syncSeedExportName();
      else {
        const seedNameEl = container.querySelector("#seed-exp-name");
        if (seedNameEl) seedNameEl.value = "";
      }
    }

    restoreMultiSelection(
      state,
      detail.segments || [],
      !batchChanged && preserveSelection && speakerUnchanged ? selectionSnap : null,
      (s) => !state.activeSpeaker || svc.segMatchesActiveSpeaker(s),
      { preserveSoloAnchor: false }
    );

    svc.refreshSpeakerAndFilterChrome();
    svc.renderMultiSelectBar();
    svc.list.rebuildFiltered(false);

    let nextIdx = -1;
    if (keepOrdinal !== null && keepOrdinal !== undefined) {
      nextIdx = (detail.segments || []).findIndex((s) => Number(s.ordinal) === Number(keepOrdinal));
    }
    if (
      nextIdx >= 0 &&
      ((svc.isRemainingSpeakerActive() && !state.filteredIndices.includes(nextIdx)) ||
        (state.activeSpeaker && !svc.segMatchesActiveSpeaker(detail.segments[nextIdx])))
    ) {
      nextIdx = -1;
    }
    if (nextIdx < 0 && state.filteredIndices.length > 0) {
      nextIdx = state.filteredIndices[0];
    }
    state.currentSegIndex = nextIdx;
    svc.deckView.renderAll();
    if (nextIdx >= 0) {
      svc.deckView.selectSegment(nextIdx, autoPlay, { overridePad: preserveContextPad, force: true });
    } else {
      deck.setNeighbors([]);
      deck.load({ path: "" });
      svc.video.syncVideoSource(null);
    }
  }

  return {
    loadBatches,
    importAudioFolder,
    pickAndImportFolder,
    handleNativeDrop,
    loadBatchDetail,
    applyBatchDetail,
  };
}
