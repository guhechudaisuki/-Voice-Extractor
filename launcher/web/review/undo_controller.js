/**
 * Voice Extractor Studio — Multi-Kind Undo Controller (Reviews, Seeds, Structure Edits & Jump-Back)
 */

function basename(pathStr) {
  const s = String(pathStr || "").replace(/\\/g, "/");
  const idx = s.lastIndexOf("/");
  return idx >= 0 ? s.slice(idx + 1) : s;
}

export function segAudioIdentity(seg) {
  if (!seg || typeof seg !== "object") return { audio_rel: "", file_name: "" };
  const audio_rel = String(seg.relative || seg.row?.audio_file || "").replace(/\\/g, "/").trim();
  const file_name = String(
    seg.filename || (audio_rel ? basename(audio_rel) : "") || basename(seg.path || seg.file || seg.audio_file || "")
  ).trim();
  return { audio_rel, file_name };
}

export function segMatchesAudioIdentity(seg, identity) {
  if (!identity || typeof identity !== "object") return true;
  const wantRel = String(identity.audio_rel || "").replace(/\\/g, "/").trim();
  const wantName = String(identity.file_name || "").trim();
  if (!wantRel && !wantName) return true;
  if (!seg) return false;
  const cur = segAudioIdentity(seg);
  if (wantRel && cur.audio_rel) return cur.audio_rel === wantRel;
  if (wantName && cur.file_name) return cur.file_name === wantName;
  return false;
}

export function createUndoController(svc) {
  const { container, state, deck, ctx, MAX_UNDO, REGROUP_PENDING_HINT } = svc;
  const { api, toast } = ctx;

  function syncUndoButton() {
    const undoBtn = container.querySelector("#rev-undo-btn");
    if (!undoBtn) return;
    const top = state.undoStack[state.undoStack.length - 1];
    const blockedByRegroup = Boolean(svc.isRegroupPending() && top && top.kind !== "jump_back");
    const blockedByIncomplete = Boolean(top?.kind === "batch_edit" && !svc.isBatchStructureEditable());
    undoBtn.disabled =
      state.undoStack.length === 0 || svc.cmd.isInteractionLocked() || blockedByRegroup || blockedByIncomplete;
    undoBtn.title = blockedByRegroup
      ? REGROUP_PENDING_HINT
      : blockedByIncomplete
      ? svc.structEditLockHint()
      : top?.kind === "jump_back"
      ? "退回原句位置 (Ctrl+Z)"
      : top?.label
      ? `撤销${top.label} (Ctrl+Z)`
      : "撤销上一次修改 (Ctrl+Z)";
  }

  function pruneBatchEditStackToCount(keepCount) {
    const batchEditIndices = [];
    for (let i = 0; i < state.undoStack.length; i++) {
      if (state.undoStack[i]?.kind === "batch_edit") batchEditIndices.push(i);
    }
    if (batchEditIndices.length > keepCount) {
      const cutoffIdx = batchEditIndices[batchEditIndices.length - keepCount - 1];
      state.undoStack = state.undoStack.slice(cutoffIdx + 1);
      return true;
    }
    return false;
  }

  function syncStructureUndoStack(detail) {
    if (!detail || typeof detail !== "object") return;
    if (Array.isArray(detail.structure_undo_ids)) {
      const serverIds = detail.structure_undo_ids
        .filter((id) => id !== null && id !== undefined && String(id).trim() !== "")
        .map((id) => String(id));
      const serverIdSet = new Set(serverIds);
      let invalidCutoff = -1;
      for (let i = 0; i < state.undoStack.length; i++) {
        const entry = state.undoStack[i];
        if (entry?.kind === "batch_edit" && entry.opId && !serverIdSet.has(String(entry.opId))) {
          invalidCutoff = i;
        }
      }
      if (invalidCutoff >= 0) {
        state.undoStack = state.undoStack.slice(invalidCutoff + 1);
      }
      pruneBatchEditStackToCount(serverIds.length);
      syncUndoButton();
      return;
    }
    if (Object.prototype.hasOwnProperty.call(detail, "undo_depth")) {
      const rawDepth = Number(detail.undo_depth);
      if (!Number.isFinite(rawDepth)) return;
      if (pruneBatchEditStackToCount(Math.max(0, Math.floor(rawDepth)))) {
        syncUndoButton();
      }
    }
  }

  function pushStackEntry(entry) {
    state.undoStack.push(entry);
    if (state.undoStack.length > MAX_UNDO) state.undoStack.shift();
    syncUndoButton();
    return entry;
  }

  function pushUndo(ordinals, { includeSeedState = false } = {}) {
    const snapshot = {};
    const audioIdentities = {};
    const seedSnapshot = includeSeedState ? {} : null;
    const segByOrd = new Map(
      (state.detail?.segments || [])
        .filter((s) => s && s.ordinal != null)
        .map((s) => [String(s.ordinal), s])
    );
    for (const ord of ordinals) {
      const k = String(ord);
      snapshot[k] = state.reviews[k] ? JSON.parse(JSON.stringify(state.reviews[k])) : undefined;
      const seg = segByOrd.get(k);
      if (seg) {
        audioIdentities[k] = segAudioIdentity(seg);
        if (seedSnapshot) {
          seedSnapshot[k] = {
            is_seed: Boolean(seg.is_seed),
            ...(Object.prototype.hasOwnProperty.call(seg, "seed_auto") ? { seed_auto: Boolean(seg.seed_auto) } : {}),
            ...(Object.prototype.hasOwnProperty.call(seg, "_seedAutoBeforeWrong")
              ? { _seedAutoBeforeWrong: Boolean(seg._seedAutoBeforeWrong) }
              : {}),
          };
        }
      } else if (snapshot[k]?.audio_rel || snapshot[k]?.filename) {
        audioIdentities[k] = {
          audio_rel: String(snapshot[k].audio_rel || "").replace(/\\/g, "/").trim(),
          file_name: String(snapshot[k].filename || ""),
        };
      }
    }
    return pushStackEntry({
      kind: "review",
      snapshot,
      audioIdentities,
      ...(seedSnapshot ? { seedSnapshot } : {}),
      segIndex: state.currentSegIndex,
    });
  }

  function pushBatchEditUndo({
    label,
    opId = null,
    syncDetail = null,
    prevOrdinal = null,
    prevSpeaker = undefined,
    prevFilter = undefined,
    prevSearch = undefined,
    prevSeedMode = undefined,
    prevContextPad = undefined,
    prevContextPadCustomized = undefined,
    affectedPaths = [],
  } = {}) {
    const resolvedOpId =
      opId !== null && opId !== undefined && String(opId).trim() !== ""
        ? String(opId)
        : Array.isArray(syncDetail?.structure_undo_ids) && syncDetail.structure_undo_ids.length > 0
        ? String(syncDetail.structure_undo_ids[syncDetail.structure_undo_ids.length - 1])
        : null;
    pushStackEntry({
      kind: "batch_edit",
      label: label || "片段修改",
      opId: resolvedOpId,
      prevOrdinal,
      prevSpeaker,
      prevFilter,
      prevSearch,
      prevSeedMode,
      prevContextPad,
      prevContextPadCustomized,
      affectedPaths: Array.isArray(affectedPaths) ? affectedPaths.filter(Boolean) : [],
    });
    if (syncDetail) syncStructureUndoStack(syncDetail);
  }

  function pushJumpBackUndo({
    targetOrdinal,
    prevSpeaker,
    prevFilter,
    prevSearch,
    prevSeedMode,
    prevContextPad,
    prevContextPadCustomized,
  } = {}) {
    pushStackEntry({
      kind: "jump_back",
      label: "退回原句位置",
      targetOrdinal,
      prevSpeaker,
      prevFilter,
      prevSearch,
      prevSeedMode,
      prevContextPad,
      prevContextPadCustomized,
    });
  }

  function restoreViewFilterSnapshot(top, detail) {
    if (top.prevSpeaker !== undefined) {
      svc.restoreSpeakerFilterValue(top.prevSpeaker, detail);
    } else if (detail && state.activeSpeaker && !svc.isValidActiveSpeaker(state.activeSpeaker, detail)) {
      svc.setSpeakerFilter("all", "");
    }
    if (top.prevSeedMode !== undefined) {
      state.seedMode = Boolean(top.prevSeedMode && !svc.isNonSeedableSpeaker(state.activeSpeaker));
    } else if (state.seedMode && svc.isNonSeedableSpeaker(state.activeSpeaker)) {
      state.seedMode = false;
    }
    if (top.prevFilter !== undefined) {
      state.filter = top.prevFilter === "seeds" && !state.seedMode ? "all" : top.prevFilter;
    } else if (state.filter === "seeds" && !state.seedMode) {
      state.filter = "all";
    }
    if (top.prevSearch !== undefined) {
      state.search = top.prevSearch;
      const searchInput = container.querySelector("#rev-search-input");
      if (searchInput) searchInput.value = top.prevSearch;
    }
  }

  async function undoJumpBack(top) {
    await svc.cmd.runSegmentOp(
      async () => {
        if (!(await svc.sync.flushPendingSave())) return;
        if (state.undoStack[state.undoStack.length - 1] !== top) return;
        state.undoStack.pop();
        syncUndoButton();

        restoreViewFilterSnapshot(top, state.detail);
        svc.clearMultiSelection({ render: false });
        svc.exportPanel.syncExportSpeakerState();
        if (state.seedMode) svc.seed.syncSeedExportName();
        svc.refreshSpeakerAndFilterChrome({ rebuild: true, keepScroll: false });

        const targetIdx = (state.detail?.segments || []).findIndex(
          (s) => Number(s.ordinal) === Number(top.targetOrdinal)
        );
        if (top.prevContextPadCustomized !== undefined) state.contextPadCustomized = top.prevContextPadCustomized;
        if (targetIdx >= 0) {
          svc.deckView.selectSegment(targetIdx, false, {
            overridePad: top.prevContextPad !== undefined ? top.prevContextPad : null,
            force: true,
          });
          if (top.prevContextPadCustomized !== undefined) state.contextPadCustomized = top.prevContextPadCustomized;
        }

        const nextTop = state.undoStack[state.undoStack.length - 1];
        if (nextTop?.kind === "batch_edit") {
          toast.info(`已退回原句位置（再按 Ctrl+Z 撤销${nextTop.label || "上一次修改"}）`);
        } else if (nextTop?.kind === "review") {
          toast.info("已退回原句位置（再按 Ctrl+Z 撤销标注修改）");
        } else if (nextTop?.kind === "seeds") {
          toast.info("已退回原句位置（再按 Ctrl+Z 撤销选种修改）");
        } else {
          toast.info("已退回原句位置");
        }
      },
      { pause: true }
    );
  }

  async function undoBatchEdit(top) {
    if (!svc.isBatchStructureEditable()) {
      toast.warn(svc.structEditLockHint());
      return;
    }
    const batchId = state.currentBatch;
    const expectedStructureRevision = state.detail?.structure_revision;
    const curSeg = svc.seg();
    const curOrd = curSeg?.ordinal ?? null;
    const curPath = curSeg ? curSeg.path || curSeg.file || curSeg.audio_file || "" : "";
    const activeDeckPath = deck.path || "";

    await svc.cmd.runSegmentOp(
      async () => {
        try {
          if (!(await svc.sync.flushPendingSave())) return;
          if (!(await svc.seed.flushSeedSaves())) {
            toast.error("选种状态保存存在失败，已取消撤销结构修改，请确认后重试");
            return;
          }
          if (state.currentBatch !== batchId || state.undoStack[state.undoStack.length - 1] !== top) {
            toast.warn("撤销记录已变化，请确认后重试");
            return;
          }
          svc.stt.clearAll({ clearTracking: true });
          const baseUndoPayload =
            top.opId !== null && top.opId !== undefined && String(top.opId).trim() !== ""
              ? { op_id: String(top.opId).trim() }
              : {};
          const undoPayload = svc.withExpectedStructureRevision(baseUndoPayload, expectedStructureRevision);
          const res = await api.post(`/api/batches/${encodeURIComponent(batchId)}/undo-edit`, undoPayload);
          if (state.undoStack[state.undoStack.length - 1] === top) state.undoStack.pop();

          const ver = Date.now();
          const bustPaths = new Set((Array.isArray(top.affectedPaths) ? top.affectedPaths : []).filter(Boolean));
          if (curPath) bustPaths.add(curPath);
          if (activeDeckPath) bustPaths.add(activeDeckPath);
          const keepOrd = top.prevOrdinal ?? curOrd;
          if (res?.detail && Array.isArray(res.detail.segments)) {
            const targetOrd = top.prevOrdinal != null ? top.prevOrdinal : keepOrd;
            if (targetOrd != null) {
              const restoredSeg = res.detail.segments.find((s) => Number(s.ordinal) === Number(targetOrd));
              const restoredPath = restoredSeg ? restoredSeg.path || restoredSeg.file || restoredSeg.audio_file || "" : "";
              if (restoredPath) bustPaths.add(restoredPath);
            }
          }
          for (const p of bustPaths) {
            state.mediaVersions.set(p, ver);
            deck.invalidateCache(p);
          }

          const prevActiveSpeaker = state.activeSpeaker;
          restoreViewFilterSnapshot(top, res?.detail || null);
          if (res?.detail) {
            svc.loader.applyBatchDetail(res.detail, {
              keepSpeaker: true,
              keepOrdinal: keepOrd,
              preserveContextPad: top.prevContextPad !== undefined ? top.prevContextPad : null,
              preserveUndo: true,
              discardLocalDraft: true,
              autoPlay: false,
              prevSpeaker: prevActiveSpeaker,
            });
            if (top.prevContextPadCustomized !== undefined) {
              state.contextPadCustomized = top.prevContextPadCustomized;
            }
          }
          toast.info(`已撤销${top.label || "上一次片段修改"}`);
        } catch (err) {
          const errCode = String(err?.code || err?.data?.code || err?.payload?.code || "").trim();
          if (Number(err?.status) === 409 && (errCode === "review_conflict" || errCode === "structure_conflict")) {
            await svc.handleStructureConflict(err, batchId, "撤销结构修改");
            return;
          }
          const msg = String(err?.message || err || "");
          const errUndoIds =
            (Array.isArray(err?.structure_undo_ids) && err.structure_undo_ids) ||
            (Array.isArray(err?.payload?.structure_undo_ids) && err.payload.structure_undo_ids) ||
            (Array.isArray(err?.data?.structure_undo_ids) && err.data.structure_undo_ids) ||
            null;
          const isUndoConflict = Boolean(
            errUndoIds ||
              msg.includes("没有可撤销") ||
              msg.includes("撤销记录已变化") ||
              Number(err?.status) === 404 ||
              Number(err?.status) === 409 ||
              err?.code === "undo_conflict"
          );
          if (isUndoConflict && state.currentBatch === batchId) {
            let serverUndoIds = errUndoIds;
            let syncedFromServer = false;
            if (serverUndoIds) {
              syncStructureUndoStack({ structure_undo_ids: serverUndoIds });
              syncedFromServer = true;
            } else {
              try {
                const latestDetail = await api.get(`/api/batches/${encodeURIComponent(batchId)}`);
                if (state.currentBatch === batchId && latestDetail && typeof latestDetail === "object") {
                  if (Array.isArray(latestDetail.structure_undo_ids)) {
                    serverUndoIds = latestDetail.structure_undo_ids;
                    syncStructureUndoStack(latestDetail);
                    syncedFromServer = true;
                  } else if (Object.prototype.hasOwnProperty.call(latestDetail, "undo_depth")) {
                    syncStructureUndoStack(latestDetail);
                    syncedFromServer = true;
                  }
                }
              } catch {
                // fallback to local cutoff below
              }
            }
            const topIdx = state.undoStack.lastIndexOf(top);
            if (topIdx >= 0) {
              const normalizedServerIds = Array.isArray(serverUndoIds)
                ? serverUndoIds
                    .filter((id) => id !== null && id !== undefined && String(id).trim() !== "")
                    .map((id) => String(id))
                : null;
              const lastServerId =
                normalizedServerIds && normalizedServerIds.length > 0
                  ? normalizedServerIds[normalizedServerIds.length - 1]
                  : null;
              if (!syncedFromServer || (normalizedServerIds && (!top.opId || lastServerId !== String(top.opId)))) {
                state.undoStack = state.undoStack.slice(topIdx + 1);
              }
            }
            syncUndoButton();
          }
          toast.error(`撤销修改失败：${msg}`);
        }
      },
      { pause: true }
    );
  }

  function undoSeeds() {
    if (svc.isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }
    const item = state.undoStack.pop();
    const segs = state.detail?.segments || [];
    const segByOrd = new Map();
    for (const s of segs) {
      const ord = Number(s.ordinal);
      if (!segByOrd.has(ord)) segByOrd.set(ord, s);
    }
    const prevOverrides = item.prevOverrides || {};
    const audioIdentities = item.audioIdentities && typeof item.audioIdentities === "object" ? item.audioIdentities : {};
    for (const ordKey of Object.keys(prevOverrides)) {
      const seg = segByOrd.get(Number(ordKey));
      if (!seg || !segMatchesAudioIdentity(seg, audioIdentities[ordKey])) {
        syncUndoButton();
        toast.warn("目标片段音频已变化，已安全取消该条选种撤销以免错写其他音频", 4200);
        return;
      }
    }
    const baselineSnapshots = {};
    const nextStates = {};
    for (const ordKey of Object.keys(prevOverrides)) {
      const seg = segByOrd.get(Number(ordKey));
      const hadOverride = Object.prototype.hasOwnProperty.call(state.seedOverrides, ordKey);
      baselineSnapshots[ordKey] = {
        isSeed: Boolean(seg?.is_seed),
        hadOverride,
        override: hadOverride ? Boolean(state.seedOverrides[ordKey]) : undefined,
      };
    }
    for (const [ordKey, val] of Object.entries(item.prevIsSeed || {})) {
      const seg = segByOrd.get(Number(ordKey));
      if (seg) seg.is_seed = Boolean(val);
    }
    for (const [ordKey, val] of Object.entries(prevOverrides)) {
      const seg = segByOrd.get(Number(ordKey));
      if (val === null || val === undefined) {
        delete state.seedOverrides[ordKey];
        nextStates[ordKey] = { isSeed: Boolean(seg?.is_seed), hadOverride: false, override: undefined };
      } else {
        state.seedOverrides[ordKey] = Boolean(val);
        nextStates[ordKey] = { isSeed: Boolean(seg?.is_seed), hadOverride: true, override: Boolean(val) };
      }
    }
    syncUndoButton();
    svc.list.rebuildFiltered(false);
    if (item.segIndex >= 0 && item.segIndex < segs.length && state.filteredIndices.includes(item.segIndex)) {
      svc.deckView.selectSegment(item.segIndex, false);
    } else {
      svc.deckView.syncSelectionToFiltered({ autoPlay: false });
    }
    svc.seed.updateSeedStats();

    const batchName = state.currentBatch;
    const undoStackLenAfterPop = state.undoStack.length;
    svc.seed.enqueueSeedSave({
      batchName,
      overrides: prevOverrides,
      nextStates,
      baselineSnapshots,
      segByOrd,
      errorPrefix: "撤销选种状态保存失败",
      onRollbackUndo: () => {
        if (state.undoStack.length === undoStackLenAfterPop) pushStackEntry(item);
      },
    });
    toast.info("已撤销上一次选种修改");
  }

  async function undoReview() {
    if (svc.isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }
    const item = state.undoStack.pop();
    const audioIdentities = item.audioIdentities && typeof item.audioIdentities === "object" ? item.audioIdentities : {};
    const liveSegs = state.detail?.segments || [];
    for (const [k, prev] of Object.entries(item.snapshot || {})) {
      const ordNum = Number(k);
      const restoredSeg = liveSegs.find((s) => Number(s.ordinal) === ordNum);
      const expectedIdentity =
        audioIdentities[k] ||
        (prev?.audio_rel || prev?.filename
          ? { audio_rel: String(prev.audio_rel || "").replace(/\\/g, "/").trim(), file_name: String(prev.filename || "") }
          : null);
      if (expectedIdentity && (!restoredSeg || !segMatchesAudioIdentity(restoredSeg, expectedIdentity))) {
        syncUndoButton();
        toast.warn("目标片段音频已变化，已安全取消该条标注撤销以免错写其他音频", 4200);
        return;
      }
    }

    if (state.inlineEditOrd !== null) svc.list.cancelInlineEdit({ rerender: false });
    if (state.bottomTranscriptDirty) svc.list.cancelBottomTranscriptEdit?.();
    const draftSeq = svc.sync.resetDraftForUndo();
    const restoredOrds = [];
    const restoredManualOrds = [];
    const restoredAutoSttSegs = [];

    for (const [k, prev] of Object.entries(item.snapshot || {})) {
      const ordNum = Number(k);
      const curRev = state.reviews[k];
      const prevIsPartial = prev?.label === "partial";
      const prevField = prevIsPartial ? "partial_text" : "revised_text";
      const prevAutoFlag = prevIsPartial ? "partial_stt_auto" : "boundary_stt_auto";
      const prevIsAuto = Boolean(prev && prev[prevAutoFlag]);
      const prevHasRevised = Boolean(prev && prev.revised_text !== undefined && prev.revised_text !== null);
      const curHasRevised = Boolean(curRev && curRev.revised_text !== undefined && curRev.revised_text !== null);
      const prevHasPartial = Boolean(prev && prev.partial_text !== undefined && prev.partial_text !== null);
      const curHasPartial = Boolean(curRev && curRev.partial_text !== undefined && curRev.partial_text !== null);
      const textChanged =
        prevHasRevised !== curHasRevised ||
        (prevHasRevised && String(prev.revised_text) !== String(curRev.revised_text)) ||
        prevHasPartial !== curHasPartial ||
        (prevHasPartial && String(prev.partial_text) !== String(curRev.partial_text));
      const restoredManualText = Boolean(textChanged && !prevIsAuto);

      if (Number.isFinite(ordNum)) {
        restoredOrds.push(ordNum);
        if (restoredManualText) restoredManualOrds.push(ordNum);
        svc.sync.clearOrdForUndo(ordNum, { clearManual: !restoredManualText && (prev === undefined || prevIsAuto) });
      }

      const restoredSeg = (state.detail?.segments || []).find((s) => Number(s.ordinal) === ordNum);
      svc.stt.clearForUndo(restoredSeg || ordNum, {
        ord: ordNum,
        draftSeq,
        recordManual: restoredManualText,
      });

      if (prev === undefined) {
        delete state.reviews[k];
      } else {
        const restoredRev = { ...prev };
        const restoredSig = svc.stt.editSignature(restoredRev);
        if (restoredRev[prevAutoFlag]) {
          if (
            restoredRev.stt_edit_sig === undefined ||
            restoredRev.stt_edit_sig === null ||
            (restoredSig && restoredRev.stt_edit_sig === "")
          ) {
            restoredRev.stt_edit_sig = restoredSig;
          } else if (restoredSig && svc.stt.editSigMatches(restoredSig, restoredRev.stt_edit_sig)) {
            restoredRev.stt_edit_sig = restoredSig;
          }
        }
        state.reviews[k] = restoredRev;
        if (restoredSeg && restoredSig && !svc.stt.hasSavedManualEditText(restoredRev)) {
          const hasMatchingAuto =
            Boolean(restoredRev[prevAutoFlag]) &&
            Boolean(String(restoredRev[prevField] ?? "").trim()) &&
            svc.stt.editSigMatches(restoredSig, restoredRev.stt_edit_sig);
          if (!hasMatchingAuto) restoredAutoSttSegs.push(restoredSeg);
        }
      }

      if (restoredSeg && item.seedSnapshot && Object.prototype.hasOwnProperty.call(item.seedSnapshot, k)) {
        const prevSeed = item.seedSnapshot[k];
        if (prevSeed && typeof prevSeed === "object") {
          if (Object.prototype.hasOwnProperty.call(prevSeed, "is_seed")) restoredSeg.is_seed = Boolean(prevSeed.is_seed);
          if (Object.prototype.hasOwnProperty.call(prevSeed, "seed_auto")) restoredSeg.seed_auto = Boolean(prevSeed.seed_auto);
          if (Object.prototype.hasOwnProperty.call(prevSeed, "_seedAutoBeforeWrong")) {
            restoredSeg._seedAutoBeforeWrong = Boolean(prevSeed._seedAutoBeforeWrong);
          } else {
            delete restoredSeg._seedAutoBeforeWrong;
          }
        }
      }
    }

    const undoDirtySeq = svc.sync.markDirty(restoredOrds);
    for (const ordNum of restoredManualOrds) svc.sync.markManualTextDirty(ordNum, undoDirtySeq);

    syncUndoButton();
    svc.list.rebuildFiltered(false);
    if (
      item.segIndex >= 0 &&
      item.segIndex < (state.detail?.segments.length || 0) &&
      state.filteredIndices.includes(item.segIndex)
    ) {
      svc.deckView.selectSegment(item.segIndex, false);
    } else {
      svc.deckView.syncSelectionToFiltered({ autoPlay: false });
    }
    svc.seed.updateSeedStats();
    if (!(state.detail?.speakers || []).some((s) => s.speaker_label)) {
      svc.deckView.renderSpeakerStrip();
    }
    const undoBatch = state.currentBatch;
    const saved = await svc.sync.saveNow(true, { commitInline: true });
    if (saved && state.currentBatch === undoBatch && restoredAutoSttSegs.length > 0) {
      for (const segItem of restoredAutoSttSegs) {
        const liveSeg =
          (state.detail?.segments || []).find((s) => Number(s.ordinal) === Number(segItem.ordinal)) || segItem;
        svc.stt.scheduleAutoEdit(liveSeg);
      }
    }
    toast.info(item.label ? `已撤销${item.label}` : "已撤销上一次标注修改");
  }

  async function undoLast() {
    if (!state.undoStack.length || svc.cmd.isInteractionLocked() || !state.currentBatch) return;

    while (state.undoStack.length > 0 && state.undoStack[state.undoStack.length - 1]?.kind === "jump_back") {
      const jumpTop = state.undoStack[state.undoStack.length - 1];
      const segs = state.detail?.segments || [];
      const targetExists =
        jumpTop.targetOrdinal != null && segs.some((s) => Number(s.ordinal) === Number(jumpTop.targetOrdinal));
      const curOrd = svc.seg()?.ordinal ?? null;
      const sameOrd = curOrd !== null && jumpTop.targetOrdinal != null && Number(curOrd) === Number(jumpTop.targetOrdinal);
      const sameSpeaker = jumpTop.prevSpeaker === undefined || state.activeSpeaker === jumpTop.prevSpeaker;
      const sameFilter = jumpTop.prevFilter === undefined || state.filter === jumpTop.prevFilter;
      const sameSearch = jumpTop.prevSearch === undefined || state.search === jumpTop.prevSearch;
      const sameSeedMode =
        jumpTop.prevSeedMode === undefined || Boolean(state.seedMode) === Boolean(jumpTop.prevSeedMode);
      if (!targetExists || (sameOrd && sameSpeaker && sameFilter && sameSearch && sameSeedMode)) {
        state.undoStack.pop();
        syncUndoButton();
        continue;
      }
      break;
    }
    if (!state.undoStack.length) return;

    const top = state.undoStack[state.undoStack.length - 1];
    if (top.kind === "jump_back") return await undoJumpBack(top);
    if (top.kind === "batch_edit") return await undoBatchEdit(top);
    if (top.kind === "seeds") return undoSeeds();
    await undoReview();
  }

  return {
    syncUndoButton,
    syncStructureUndoStack,
    pushUndo,
    pushBatchEditUndo,
    pushJumpBackUndo,
    undoLast,
  };
}
