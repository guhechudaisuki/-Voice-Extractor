/**
 * Voice Extractor Studio — Speaker Capsule Actions, Trust-Main & Seed Selection/Export Controller
 */

import { segAudioIdentity } from "./undo_controller.js";
import { attachSegmentIdentity } from "./sync_store.js";

function segSeedAudioFile(seg) {
  if (!seg || typeof seg !== "object") return "";
  return String(seg.relative || seg.row?.audio_file || seg.filename || seg.audio_file || "").replace(/\\/g, "/");
}

function buildSeedPayload(overrides, segByOrd) {
  const payload = { seed_overrides: overrides };
  const keys = Object.keys(overrides || {});
  if (keys.length === 1) {
    const audioFile = segSeedAudioFile(segByOrd?.get(Number(keys[0])));
    if (audioFile) payload.audio_file = audioFile;
  }
  return payload;
}

export function isSeedBlockedLabel(label) {
  const lbl = String(label || "").trim();
  return Boolean(lbl) && lbl !== "correct" && lbl !== "partial";
}

export function createSpeakerSeedController(svc) {
  const { container, state, ctx, REGROUP_PENDING_HINT, MAX_UNDO } = svc;
  const { api, toast, modal, escapeHtml } = ctx;

  let pendingSeedSaves = 0;
  let seedQueueHadFailure = false;
  let activeSeedFlush = null;
  let seedOpSeq = 0;
  const seedOpTokens = new Map();
  const seedPendingBaseline = new Map();

  function hasPendingSeedSaves() {
    return pendingSeedSaves > 0;
  }

  function resetSeedSaveTracking() {
    seedQueueHadFailure = false;
    activeSeedFlush = null;
    seedOpTokens.clear();
    seedPendingBaseline.clear();
  }

  function flushSeedSaves() {
    if (activeSeedFlush) return activeSeedFlush;
    if (pendingSeedSaves === 0 && !seedQueueHadFailure) return Promise.resolve(true);
    const run = (async () => {
      try {
        if (pendingSeedSaves > 0) {
          while (pendingSeedSaves > 0) {
            await state.seedSaveChain.catch(() => false);
          }
        } else {
          await Promise.resolve();
        }
        const ok = !seedQueueHadFailure;
        seedQueueHadFailure = false;
        return ok;
      } finally {
        if (activeSeedFlush === run) activeSeedFlush = null;
      }
    })();
    activeSeedFlush = run;
    return run;
  }

  function applyAutoSeedOrdinals(autoOrdinals) {
    if (!Array.isArray(autoOrdinals) || !Array.isArray(state.detail?.segments)) return false;
    const autoSet = new Set(autoOrdinals.map(Number).filter(Number.isFinite));
    let isSeedChanged = false;
    for (const seg of state.detail.segments) {
      if (!seg || seg.ordinal == null) continue;
      const ordNum = Number(seg.ordinal);
      const ordKey = String(seg.ordinal);
      const locallyBlocked = isSeedBlockedLabel(svc.rev(seg)?.label);
      const nextAuto = autoSet.has(ordNum) && !locallyBlocked;
      seg.seed_auto = nextAuto;
      if (locallyBlocked && autoSet.has(ordNum)) {
        seg._seedAutoBeforeWrong = true;
      } else if (!svc.sync.isOrdDirty(ordNum)) {
        delete seg._seedAutoBeforeWrong;
      }
      const hasPendingSeedOp = seedOpTokens.has(ordKey);
      const hasExplicitOverride =
        Object.prototype.hasOwnProperty.call(state.seedOverrides, ordKey) &&
        typeof state.seedOverrides[ordKey] === "boolean";
      if (!hasPendingSeedOp && !hasExplicitOverride) {
        const nextIsSeed = Boolean(nextAuto);
        if (Boolean(seg.is_seed) !== nextIsSeed) {
          seg.is_seed = nextIsSeed;
          isSeedChanged = true;
        }
      }
    }
    if (isSeedChanged) {
      if (state.seedMode) {
        svc.list.rebuildFiltered(true);
        if (!state.filteredIndices.includes(state.currentSegIndex)) {
          svc.deckView.syncSelectionToFiltered({ autoPlay: false });
        } else {
          svc.deckView.syncDecisionGridState();
        }
      } else {
        updateSeedStats();
      }
    } else if (state.seedMode) {
      updateSeedStats();
    }
    return isSeedChanged;
  }

  function enqueueSeedSave({
    batchName,
    overrides,
    nextStates,
    baselineSnapshots,
    segByOrd,
    errorPrefix = "保存选种状态失败",
    onRollbackUndo = null,
  }) {
    const opToken = ++seedOpSeq;
    for (const [ordKey, snap] of Object.entries(baselineSnapshots || {})) {
      if (!seedPendingBaseline.has(ordKey)) seedPendingBaseline.set(ordKey, snap);
      seedOpTokens.set(ordKey, opToken);
    }
    const payload = buildSeedPayload(overrides, segByOrd);
    pendingSeedSaves += 1;
    const next = state.seedSaveChain
      .catch(() => false)
      .then(async () => {
        try {
          const res = await api.post(`/api/batches/${encodeURIComponent(batchName)}/seeds`, payload);
          if (state.currentBatch === batchName) {
            const hasAutoOrdinals = Array.isArray(res?.auto_seed_ordinals);
            const autoSet = hasAutoOrdinals
              ? new Set(res.auto_seed_ordinals.map(Number).filter(Number.isFinite))
              : null;
            for (const [ordKey, nextSt] of Object.entries(nextStates || {})) {
              if (seedOpTokens.get(ordKey) === opToken) {
                seedOpTokens.delete(ordKey);
                seedPendingBaseline.delete(ordKey);
              } else if (seedPendingBaseline.has(ordKey)) {
                seedPendingBaseline.set(
                  ordKey,
                  autoSet && nextSt && !nextSt.hadOverride
                    ? { ...nextSt, isSeed: autoSet.has(Number(ordKey)) }
                    : nextSt
                );
              }
            }
            if (hasAutoOrdinals) applyAutoSeedOrdinals(res.auto_seed_ordinals);
          }
          return true;
        } catch (err) {
          if (state.currentBatch === batchName && state.detail) {
            const liveByOrd = new Map();
            for (const s of state.detail.segments || []) {
              if (s && s.ordinal != null && !liveByOrd.has(Number(s.ordinal))) {
                liveByOrd.set(Number(s.ordinal), s);
              }
            }
            let rolledBack = false;
            for (const ordKey of Object.keys(baselineSnapshots || {})) {
              if (seedOpTokens.get(ordKey) === opToken) {
                const base = seedPendingBaseline.get(ordKey) || baselineSnapshots[ordKey];
                seedOpTokens.delete(ordKey);
                seedPendingBaseline.delete(ordKey);
                const liveSeg = liveByOrd.get(Number(ordKey));
                if (liveSeg && base) liveSeg.is_seed = Boolean(base.isSeed);
                if (base && base.hadOverride) state.seedOverrides[ordKey] = Boolean(base.override);
                else delete state.seedOverrides[ordKey];
                rolledBack = true;
              }
            }
            if (rolledBack) {
              onRollbackUndo?.();
              svc.undo.syncUndoButton();
              svc.list.rebuildFiltered(true);
              svc.deckView.syncSelectionToFiltered({ autoPlay: false });
              updateSeedStats();
            }
          }
          seedQueueHadFailure = true;
          toast.error(`${errorPrefix}：${err.message}`);
          return false;
        } finally {
          pendingSeedSaves = Math.max(0, pendingSeedSaves - 1);
        }
      });
    state.seedSaveChain = next;
    return next;
  }

  function scopedSegments() {
    const segs = state.detail?.segments || [];
    return state.activeSpeaker ? segs.filter((s) => svc.segMatchesActiveSpeaker(s)) : segs;
  }

  function syncSeedExportName() {
    const input = container.querySelector("#seed-exp-name");
    if (!input) return;
    const spk = !svc.isNonSeedableSpeaker(state.activeSpeaker) ? state.activeSpeaker : "";
    input.value =
      spk ||
      (state.detail?.default_speaker_name || "").trim() ||
      container.querySelector("#exp-speaker")?.value?.trim() ||
      "target";
  }

  function restoreAutoSeedIfNeeded(seg, ordStr) {
    if (!seg || !seg._seedAutoBeforeWrong) return;
    delete seg._seedAutoBeforeWrong;
    if (Object.prototype.hasOwnProperty.call(seg, "seed_auto")) seg.seed_auto = true;
    if (!Object.prototype.hasOwnProperty.call(state.seedOverrides, ordStr)) seg.is_seed = true;
  }

  function isEffectiveSeed(seg) {
    if (!seg || seg.is_seed !== true) return false;
    const ordKey = String(seg.ordinal);
    if (isSeedBlockedLabel(svc.rev(seg)?.label) && state.seedOverrides[ordKey] !== true) return false;
    return true;
  }

  function updateSeedStats() {
    const statEl = container.querySelector("#seed-exp-stat");
    if (!statEl) return;
    const picked = scopedSegments().filter(isEffectiveSeed);
    const totalSec = picked.reduce((sum, s) => sum + svc.deckView.getEffectiveSegmentDuration(s), 0);
    statEl.textContent = `已选 ${picked.length} 句 · ${totalSec.toFixed(1)}s`;
  }

  function syncTrustMainButton() {
    const btn = container.querySelector("#rev-trust-main-btn");
    if (!btn) return;
    const regroupPending = svc.isRegroupPending();
    const hasSpeakers = svc.batchSpeakers().length > 0;
    const isAllView = svc.isAllSpeakersView();
    const isRemainingSelected = hasSpeakers && svc.isRemainingSpeakerActive();
    const activeSpkName = svc.activeSpeakerName();
    const isMinorSelected =
      hasSpeakers && Boolean(activeSpkName) && !isRemainingSelected && svc.isMinorSpeakerLabel(activeSpkName);
    btn.disabled = svc.cmd.isInteractionLocked() || !state.detail || regroupPending;
    btn.classList.toggle("is-needs-speaker", !regroupPending && (isMinorSelected || isRemainingSelected));
    btn.textContent = "一键信任主输出";
    if (regroupPending) btn.title = REGROUP_PENDING_HINT;
    else if (isAllView) btn.title = "按程序当前人物分类，将所有具体人物未标注的主输出标为已确认（自动跳过 _minor_speakers）";
    else if (isRemainingSelected) btn.title = "「剩余未归属」为未归属单句，无法直接信任，请先归入具体人物或切回全部人物";
    else if (isMinorSelected) btn.title = "「_minor_speakers」为未归属散句，无法直接信任，请先归入具体人物或切回全部人物";
    else if (hasSpeakers && activeSpkName) btn.title = `仅将「${activeSpkName}」未标注的主输出片段一键标为目标（不影响其他人物）`;
    else btn.title = "将未标注的主输出片段一键标为目标";
  }

  async function confirmAndApplyTrust(pending, { title, message, confirmText, successText }) {
    const modalBatch = state.currentBatch;
    const modalDetailGen = state.detailReqSeq;
    const untrackModal = svc.cmd.trackModal(() => {
      if (!modal.isLocked?.()) modal.close?.();
    });
    let ok = false;
    try {
      ok = await modal.confirm({ title, message, confirmText });
    } finally {
      untrackModal();
    }
    if (!ok || svc.cmd.isInteractionLocked() || !state.detail) return;
    if (svc.cmd.isModalStale(modalBatch, modalDetailGen)) return;

    const ordinals = pending.map((s) => s.ordinal);
    svc.undo.pushUndo(ordinals);
    for (const seg of pending) {
      const prev = state.reviews[String(seg.ordinal)];
      state.reviews[String(seg.ordinal)] = attachSegmentIdentity(
        {
          ...(prev && typeof prev === "object" ? prev : {}),
          ordinal: seg.ordinal,
          filename: seg.filename,
          label: "correct",
        },
        seg
      );
    }
    svc.sync.markDirty(ordinals);
    svc.list.rebuildFiltered(true);
    svc.deckView.renderDeck();
    const saved = await svc.sync.saveNow(true, { commitInline: true });
    if (!saved) {
      toast.warn("一键信任主输出尚未保存成功，已保留本地待保存修改，请重试保存", 5200);
      return;
    }
    toast.success(successText);
  }

  async function trustMainOutput() {
    if (!state.detail || svc.cmd.isInteractionLocked()) return;
    if (svc.isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }
    if (svc.isAllSpeakersView()) {
      const pending = state.detail.segments.filter(
        (seg) =>
          seg.view === "A" &&
          !svc.isMinorSpeakerLabel(seg.speaker_label, seg.speaker_kind) &&
          Boolean(String(seg.speaker_label || "").trim()) &&
          !state.reviews[String(seg.ordinal)]?.label
      );
      const minorSkipped = state.detail.segments.filter(
        (seg) =>
          seg.view === "A" &&
          svc.isMinorSpeakerLabel(seg.speaker_label, seg.speaker_kind) &&
          !state.reviews[String(seg.ordinal)]?.label
      ).length;
      if (!pending.length) {
        toast.info(
          minorSkipped > 0
            ? `没有待标注的具体人物主输出片段（已自动跳过 ${minorSkipped} 段 _minor_speakers）`
            : "没有待标注的具体人物主输出片段"
        );
        return;
      }
      const spkCount = new Set(pending.map((seg) => String(seg.speaker_label).trim())).size;
      const skipHint = minorSkipped > 0 ? `自动跳过 ${minorSkipped} 段 _minor_speakers 未归属散句，` : "自动跳过 _minor_speakers，";
      await confirmAndApplyTrust(pending, {
        title: "按各自人物一键信任主输出",
        message: `将按程序当前人物分类，把 ${spkCount} 位具体人物共 ${pending.length} 段未标注主输出标为「已确认人物」（${skipHint}随时可 Ctrl+Z 撤销）。继续？`,
        confirmText: `确认归属 (${pending.length})`,
        successText:
          minorSkipped > 0
            ? `已按各自人物确认 ${spkCount} 位人物共 ${pending.length} 段主输出（跳过 ${minorSkipped} 段 _minor_speakers）`
            : `已按各自人物确认 ${spkCount} 位人物共 ${pending.length} 段主输出`,
      });
      return;
    }

    if (svc.isRemainingSpeakerActive()) {
      toast.warn("「剩余未归属」为未归属单句，无法直接信任，请先归入具体人物或切回全部人物");
      return;
    }
    const targetSpeaker = svc.activeSpeakerName();
    if (targetSpeaker && svc.isMinorSpeakerLabel(targetSpeaker)) {
      toast.warn("「_minor_speakers」为未归属散句，无法直接信任，请先归入具体人物或切回全部人物");
      return;
    }
    const pending = state.detail.segments.filter(
      (seg) =>
        seg.view === "A" &&
        (!targetSpeaker || seg.speaker_label === targetSpeaker) &&
        !state.reviews[String(seg.ordinal)]?.label
    );
    if (!pending.length) {
      toast.info(`${targetSpeaker ? `「${targetSpeaker}」` : "当前范围"}没有待标注的主输出片段`);
      return;
    }
    await confirmAndApplyTrust(pending, {
      title: "一键信任主输出",
      message: targetSpeaker
        ? `将仅把「${targetSpeaker}」的 ${pending.length} 段未标注主输出全部标为「目标」（不影响其他人物），随时可 Ctrl+Z 撤销。继续？`
        : `将把 ${pending.length} 段未标注的主输出全部标为「目标」，随时可 Ctrl+Z 撤销。继续？`,
      confirmText: `标为目标 (${pending.length})`,
      successText: targetSpeaker
        ? `已将「${targetSpeaker}」的 ${pending.length} 段主输出标为「目标」`
        : `已将 ${pending.length} 段主输出标为「目标」`,
    });
  }

  async function renameActiveSpeaker() {
    const curSpeakerName = svc.activeSpeakerName();
    if (
      !state.currentBatch ||
      !curSpeakerName ||
      svc.isRemainingSpeakerActive() ||
      curSpeakerName === "_minor_speakers" ||
      svc.cmd.isInteractionLocked()
    ) {
      return;
    }
    if (!svc.isBatchStructureEditable()) {
      toast.warn(svc.structEditLockHint());
      return;
    }
    const modalBatch = state.currentBatch;
    const modalDetailGen = state.detailReqSeq;
    const untrackModal = svc.cmd.trackModal(() => {
      if (!modal.isLocked?.()) modal.close?.();
    });
    let next = null;
    try {
      next = await modal.prompt({
        title: "重命名人物",
        label: `将「${curSpeakerName}」重命名为：`,
        hint: "不可使用系统保留名或已存在的人物名（如需合并请使用「合并到…」）",
        value: curSpeakerName,
        confirmText: "重命名",
      });
    } finally {
      untrackModal();
    }
    if (!next || !next.trim() || next.trim() === curSpeakerName || svc.cmd.isInteractionLocked()) return;
    if (svc.cmd.isModalStale(modalBatch, modalDetailGen)) return;
    if (!svc.isBatchStructureEditable()) {
      toast.warn(svc.structEditLockHint());
      return;
    }

    const batchId = modalBatch;
    const prevSpeaker = curSpeakerName;
    const prevOrd = svc.seg()?.ordinal ?? null;
    const expectedStructureRevision = state.detail?.structure_revision;
    const prevSpeakers = new Set(
      (state.detail?.speakers || []).map((s) => String(s?.speaker_label || "").trim()).filter(Boolean)
    );

    await svc.cmd.runSegmentOp(async () => {
      try {
        if (!(await svc.sync.flushPendingSave())) return;
        if (!(await flushSeedSaves())) {
          toast.error("选种状态保存存在失败，已取消重命名人物，请确认后重试");
          return;
        }
        const requestSaveSeq = svc.sync.saveSeq;
        const updated = await api.post(
          `/api/batches/${encodeURIComponent(batchId)}/speakers/rename`,
          svc.withExpectedStructureRevision(
            {
              old_label: prevSpeaker,
              new_label: next.trim(),
            },
            expectedStructureRevision
          )
        );
        const detailPayload = updated?.detail || updated;
        const nextSpeakers = (detailPayload?.speakers || [])
          .map((s) => String(s?.speaker_label || "").trim())
          .filter(Boolean);
        let resolvedName = String(updated?.renamed_to || "").trim();
        if (!resolvedName) {
          const addedSpeakers = nextSpeakers.filter((lbl) => !prevSpeakers.has(lbl));
          if (addedSpeakers.length === 1) resolvedName = addedSpeakers[0];
          else if (addedSpeakers.length > 1) resolvedName = addedSpeakers.find((lbl) => lbl === next.trim()) || addedSpeakers[0];
          else if (nextSpeakers.includes(prevSpeaker)) resolvedName = prevSpeaker;
        }
        if (!resolvedName) resolvedName = next.trim();

        const prevActiveSpeaker = state.activeSpeaker;
        svc.setSpeakerFilter("speaker", resolvedName);
        svc.loader.applyBatchDetail(detailPayload, {
          keepSpeaker: true,
          keepOrdinal: prevOrd,
          preserveUndo: true,
          requestSaveSeq,
          prevSpeaker: prevActiveSpeaker,
        });
        const finalName = svc.activeSpeakerName() || resolvedName;
        if (finalName !== prevSpeaker) {
          svc.undo.pushBatchEditUndo({
            label: "重命名人物",
            opId: updated?.op_id ?? updated?.undo_op_id ?? null,
            syncDetail: detailPayload,
            prevOrdinal: prevOrd,
            prevSpeaker,
          });
          toast.success(`人物已重命名为「${finalName}」`);
        } else {
          toast.info(`人物名仍为「${finalName}」，未发生变更`);
        }
      } catch (err) {
        if (await svc.handleStructureConflict(err, batchId, "重命名人物")) return;
        toast.error(`重命名失败：${err.message}`);
      }
    });
  }

  async function mergeActiveSpeaker() {
    const curSpeakerName = svc.activeSpeakerName();
    if (!state.currentBatch || !curSpeakerName || svc.isRemainingSpeakerActive() || !state.detail || svc.cmd.isInteractionLocked()) {
      return;
    }
    if (!svc.isBatchStructureEditable()) {
      toast.warn(svc.structEditLockHint());
      return;
    }
    const others = (state.detail.speakers || [])
      .map((s) => s.speaker_label)
      .filter((lbl) => lbl && lbl !== curSpeakerName);
    if (!others.length) {
      toast.info("当前批次没有其他可合并的目标人物");
      return;
    }
    const modalBatch = state.currentBatch;
    const modalDetailGen = state.detailReqSeq;
    let modalHandle = null;
    const untrackModal = svc.cmd.trackModal(() => {
      if (modalHandle?.close) modalHandle.close();
      else if (!modal.isLocked?.()) modal.close?.();
    });
    modalHandle = modal.open({
      title: `合并人物「${curSpeakerName}」`,
      bodyHtml: `
        <div class="muted" style="font-size:12px;">将「${escapeHtml(curSpeakerName)}」的全部切片与标注并入目标人物：</div>
        <select class="select" id="spk-merge-target">
          ${others.map((lbl) => `<option value="${escapeHtml(lbl)}">${escapeHtml(lbl)}</option>`).join("")}
        </select>
      `,
      footerButtons: [
        { label: "取消", className: "btn-ghost" },
        {
          label: "确认合并",
          className: "btn-primary",
          onClick: async ({ body, close }) => {
            if (svc.cmd.isInteractionLocked()) return;
            if (svc.cmd.isModalStale(modalBatch, modalDetailGen, close)) return;
            if (!svc.isBatchStructureEditable()) {
              toast.warn(svc.structEditLockHint());
              return;
            }
            const batchId = modalBatch;
            const target = body.querySelector("#spk-merge-target").value;
            const prevSpeaker = curSpeakerName;
            const prevOrd = svc.seg()?.ordinal ?? null;
            const expectedStructureRevision = state.detail?.structure_revision;
            close();
            await svc.cmd.runSegmentOp(async () => {
              try {
                if (!(await svc.sync.flushPendingSave())) return;
                if (!(await flushSeedSaves())) {
                  toast.error("选种状态保存存在失败，已取消合并人物，请确认后重试");
                  return;
                }
                const requestSaveSeq = svc.sync.saveSeq;
                const updated = await api.post(
                  `/api/batches/${encodeURIComponent(batchId)}/speakers/merge`,
                  svc.withExpectedStructureRevision(
                    {
                      source_label: prevSpeaker,
                      target_label: target,
                    },
                    expectedStructureRevision
                  )
                );
                const detailPayload = updated?.detail || updated;
                const prevActiveSpeaker = state.activeSpeaker;
                svc.setSpeakerFilter("speaker", target);
                svc.loader.applyBatchDetail(detailPayload, {
                  keepSpeaker: true,
                  keepOrdinal: prevOrd,
                  preserveUndo: true,
                  requestSaveSeq,
                  prevSpeaker: prevActiveSpeaker,
                });
                svc.undo.pushBatchEditUndo({
                  label: "合并人物",
                  opId: updated?.op_id ?? updated?.undo_op_id ?? null,
                  syncDetail: detailPayload,
                  prevOrdinal: prevOrd,
                  prevSpeaker,
                });
                toast.success(`已合并至「${target}」`);
              } catch (err) {
                if (await svc.handleStructureConflict(err, batchId, "合并人物")) return;
                toast.error(`合并失败：${err.message}`);
              }
            });
          },
        },
      ],
      onClose: () => untrackModal(),
    });
    if (modalHandle === null) untrackModal();
  }

  function refreshSeedModePanels() {
    svc.refreshSpeakerAndFilterChrome({ rebuild: true, keepScroll: false });
    svc.deckView.syncSelectionToFiltered({ autoPlay: false });
  }

  function exitSeedMode() {
    if (!state.seedMode || svc.cmd.isInteractionLocked()) return;
    state.seedMode = false;
    if (state.filter === "seeds") state.filter = "all";
    refreshSeedModePanels();
  }

  function toggleSeedMode() {
    if (!state.currentBatch || !state.detail || svc.cmd.isInteractionLocked()) return;
    if (state.seedMode) {
      exitSeedMode();
      return;
    }
    if (svc.isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }
    if (svc.isRemainingSpeakerActive()) return;

    const speakers = (state.detail.speakers || []).filter((s) => s.speaker_label);
    if (speakers.length > 0) {
      if (svc.isNonSeedableSpeaker(state.activeSpeaker)) {
        const firstValid = speakers.find((s) => s.speaker_label !== "_minor_speakers" && s.kind !== "minor");
        if (!firstValid) {
          toast.warn("当前批次没有可导出种子的有效人物");
          return;
        }
        svc.setSpeakerFilter("speaker", firstValid.speaker_label);
        svc.clearMultiSelection({ render: false });
        svc.exportPanel.syncExportSpeakerState();
      }
    } else if (!(state.detail.segments || []).length) {
      return;
    }

    state.seedMode = true;
    state.filter = "all";
    syncSeedExportName();
    refreshSeedModePanels();
    updateSeedStats();
  }

  function pushSeedsUndoEntry(entry) {
    state.undoStack.push(entry);
    if (state.undoStack.length > MAX_UNDO) state.undoStack.shift();
    svc.undo.syncUndoButton();
    return entry;
  }

  function setCurrentSeed(isSeed) {
    const seg = svc.seg();
    if (!seg || !state.currentBatch || svc.cmd.isInteractionLocked()) return;
    if (svc.isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }

    const posBefore = state.filteredIndices.indexOf(state.currentSegIndex);
    const nextCandidate =
      posBefore >= 0 && posBefore + 1 < state.filteredIndices.length
        ? state.filteredIndices[posBefore + 1]
        : posBefore > 0
        ? state.filteredIndices[posBefore - 1]
        : -1;

    const nextVal = Boolean(isSeed);
    const ordKey = String(seg.ordinal);
    const hadOverride = Object.prototype.hasOwnProperty.call(state.seedOverrides, ordKey);
    const prevOverride = hadOverride
      ? state.seedOverrides[ordKey]
      : Boolean(seg.is_seed) !== Boolean(seg.seed_auto)
      ? Boolean(seg.is_seed)
      : null;
    const prevIsSeed = Boolean(seg.is_seed);
    const baselineSnapshots = {
      [ordKey]: {
        isSeed: prevIsSeed,
        hadOverride,
        override: hadOverride ? Boolean(state.seedOverrides[ordKey]) : undefined,
      },
    };
    const nextStates = {
      [ordKey]: { isSeed: nextVal, hadOverride: true, override: nextVal },
    };
    let pushedUndo = null;
    if (prevIsSeed !== nextVal || prevOverride !== nextVal) {
      pushedUndo = pushSeedsUndoEntry({
        kind: "seeds",
        prevIsSeed: { [ordKey]: prevIsSeed },
        prevOverrides: { [ordKey]: prevOverride },
        audioIdentities: { [ordKey]: segAudioIdentity(seg) },
        segIndex: state.currentSegIndex,
      });
    }
    state.seedOverrides[ordKey] = nextVal;

    enqueueSeedSave({
      batchName: state.currentBatch,
      overrides: { [ordKey]: nextVal },
      nextStates,
      baselineSnapshots,
      segByOrd: new Map([[Number(seg.ordinal), seg]]),
      errorPrefix: "保存选种状态失败",
      onRollbackUndo: () => {
        if (pushedUndo && state.undoStack[state.undoStack.length - 1] === pushedUndo) {
          state.undoStack.pop();
        }
      },
    });

    seg.is_seed = nextVal;
    svc.list.rebuildFiltered(true);
    const stillVisible = state.filteredIndices.includes(state.currentSegIndex);
    const autoNext = Boolean(container.querySelector("#rev-autonext-chk")?.checked);

    if (!state.filteredIndices.length) {
      svc.deckView.clearCurrentSelection();
    } else if (!stillVisible) {
      const targetIdx =
        nextCandidate >= 0 && state.filteredIndices.includes(nextCandidate) ? nextCandidate : state.filteredIndices[0];
      svc.deckView.selectSegment(targetIdx, autoNext);
    } else if (autoNext) {
      svc.deckView.renderDeck();
      svc.actions.stepSegment(1);
    } else {
      svc.deckView.renderDeck();
    }
    updateSeedStats();
  }

  async function resetScopedSeedsToAuto() {
    if (!state.currentBatch || !state.detail || svc.cmd.isInteractionLocked()) return;
    if (svc.isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }
    const batchName = state.currentBatch;
    const releaseActionLock = svc.cmd.acquireActionLock();
    try {
      if (!(await svc.sync.flushPendingSave())) {
        toast.error("当前标注尚未保存成功，已取消恢复推荐种子，请先重试保存");
        return;
      }
      if (!(await flushSeedSaves())) {
        toast.error("选种状态保存存在失败，已取消恢复推荐种子，请重试");
        return;
      }
      if (state.currentBatch !== batchName || !state.detail) return;
      if (svc.isRegroupPending()) {
        toast.warn(REGROUP_PENDING_HINT);
        return;
      }
      const scoped = scopedSegments();
      if (!scoped.length) return;

      const prevIsSeed = {};
      const prevOverrides = {};
      const audioIdentities = {};
      const baselineSnapshots = {};
      const nextStates = {};
      const segByOrd = new Map();
      let hasDiff = false;
      for (const seg of scoped) {
        const ordKey = String(seg.ordinal);
        segByOrd.set(Number(seg.ordinal), seg);
        audioIdentities[ordKey] = segAudioIdentity(seg);
        const hadOverride = Object.prototype.hasOwnProperty.call(state.seedOverrides, ordKey);
        const curIsSeed = Boolean(seg.is_seed);
        const autoIsSeed = Boolean(seg.seed_auto);
        prevIsSeed[ordKey] = curIsSeed;
        prevOverrides[ordKey] = hadOverride ? state.seedOverrides[ordKey] : curIsSeed !== autoIsSeed ? curIsSeed : null;
        baselineSnapshots[ordKey] = {
          isSeed: curIsSeed,
          hadOverride,
          override: hadOverride ? Boolean(state.seedOverrides[ordKey]) : undefined,
        };
        nextStates[ordKey] = { isSeed: autoIsSeed, hadOverride: false, override: undefined };
        if (hadOverride || curIsSeed !== autoIsSeed) hasDiff = true;
      }
      let pushedUndo = null;
      if (hasDiff) {
        pushedUndo = pushSeedsUndoEntry({
          kind: "seeds",
          prevIsSeed,
          prevOverrides,
          audioIdentities,
          segIndex: state.currentSegIndex,
        });
      }
      const overrides = {};
      for (const seg of scoped) {
        const ordKey = String(seg.ordinal);
        seg.is_seed = Boolean(seg.seed_auto);
        delete state.seedOverrides[ordKey];
        overrides[ordKey] = null;
      }
      svc.list.rebuildFiltered(true);
      svc.deckView.syncSelectionToFiltered({ autoPlay: false });
      updateSeedStats();

      const ok = await enqueueSeedSave({
        batchName,
        overrides,
        nextStates,
        baselineSnapshots,
        segByOrd,
        errorPrefix: "恢复推荐种子失败",
        onRollbackUndo: () => {
          if (pushedUndo && state.undoStack[state.undoStack.length - 1] === pushedUndo) {
            state.undoStack.pop();
          }
        },
      });
      if (!ok) {
        if (pendingSeedSaves === 0) seedQueueHadFailure = false;
        return;
      }
      if (state.currentBatch !== batchName || !state.detail) return;
      svc.list.rebuildFiltered(true);
      svc.deckView.syncSelectionToFiltered({ autoPlay: false });
      updateSeedStats();
      toast.info("已恢复推荐种子");
    } finally {
      releaseActionLock();
    }
  }

  async function exportSelectedSeeds() {
    if (!state.currentBatch || !state.detail || state.seedExportBusy || svc.cmd.isInteractionLocked()) return;
    if (svc.isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }
    if (svc.isRemainingSpeakerActive()) return;

    const activeSpeaker = svc.activeSpeakerName();
    const nameInput = container.querySelector("#seed-exp-name");
    const speakerName =
      nameInput?.value.trim() || (!svc.isNonSeedableSpeaker(state.activeSpeaker) ? activeSpeaker : "") || "target";
    const seedSnap = Object.freeze({
      batchId: state.currentBatch,
      speakerLabel: activeSpeaker,
      speakerName,
      expectedStructureRevision: state.detail?.structure_revision,
    });

    const btn = container.querySelector("#seed-run-export-btn");
    state.seedExportBusy = true;
    svc.syncSegmentOpButtons();
    if (btn) {
      btn.disabled = true;
      btn.textContent = "导出中…";
    }
    try {
      if (!(await svc.sync.flushPendingSave())) {
        toast.error("当前标注尚未保存成功，已取消导出种子，请先重试保存");
        return;
      }
      if (!(await flushSeedSaves())) {
        toast.error("选种状态保存存在失败，已取消导出种子，请确认选中项后重试");
        return;
      }
      if (state.currentBatch !== seedSnap.batchId || !state.detail) return;

      const ordinals = scopedSegments()
        .filter(isEffectiveSeed)
        .map((s) => Number(s.ordinal))
        .filter(Number.isFinite)
        .sort((a, b) => a - b);
      if (ordinals.length === 0) {
        toast.warn("请至少保留或选择 1 句种子音频");
        return;
      }
      const res = await api.post(
        `/api/batches/${encodeURIComponent(seedSnap.batchId)}/speakers/export-seeds`,
        svc.withExpectedStructureRevision(
          {
            speaker_label: seedSnap.speakerLabel,
            speaker_name: seedSnap.speakerName,
            ordinals,
          },
          seedSnap.expectedStructureRevision
        )
      );
      if (state.currentBatch === seedSnap.batchId && res && typeof res === "object") {
        if (res.seed_overrides && typeof res.seed_overrides === "object" && !Array.isArray(res.seed_overrides)) {
          const serverOverrides = JSON.parse(JSON.stringify(res.seed_overrides));
          if (state.detail) state.detail.seed_overrides = JSON.parse(JSON.stringify(serverOverrides));
          if (pendingSeedSaves === 0 && seedOpTokens.size === 0) {
            state.seedOverrides = serverOverrides;
          } else {
            const mergedOverrides = { ...serverOverrides };
            for (const ordKey of seedOpTokens.keys()) {
              if (Object.prototype.hasOwnProperty.call(state.seedOverrides, ordKey)) {
                mergedOverrides[ordKey] = state.seedOverrides[ordKey];
              } else {
                delete mergedOverrides[ordKey];
              }
            }
            state.seedOverrides = mergedOverrides;
          }
        }
      }
      const count = res?.count || res?.paths?.length || ordinals.length;
      toast.success(`已导出 ${count} 句参考种子至 ${res?.output_dir || ""}`);
      if (res?.output_dir) {
        api.post("/api/open-path", { path: res.output_dir }).catch(() => {});
      }
    } catch (err) {
      if (await svc.handleStructureConflict(err, seedSnap.batchId, "导出种子")) return;
      toast.error(`导出种子失败：${err.message}`);
    } finally {
      state.seedExportBusy = false;
      if (btn) btn.textContent = "导出种子";
      svc.syncSegmentOpButtons();
    }
  }

  return {
    hasPendingSeedSaves,
    resetSeedSaveTracking,
    flushSeedSaves,
    applyAutoSeedOrdinals,
    enqueueSeedSave,
    syncSeedExportName,
    isSeedBlockedLabel,
    restoreAutoSeedIfNeeded,
    isEffectiveSeed,
    updateSeedStats,
    syncTrustMainButton,
    trustMainOutput,
    renameActiveSpeaker,
    mergeActiveSpeaker,
    exitSeedMode,
    toggleSeedMode,
    setCurrentSeed,
    resetScopedSeedsToAuto,
    exportSelectedSeeds,
  };
}
