/**
 * Voice Extractor Studio — Structural Segment Operations & Waveform Span/Context Tools
 */

import { computeKeepSegments, hasValidKeepSegment, mergeIntervals } from "../waveform.js";
import { segAudioIdentity, segMatchesAudioIdentity } from "./undo_controller.js";

const CREATE_SPAN_MIN_SEC = 0.20;
const CREATE_SPAN_MAX_SEC = 60.0;
const STALE_TARGET_HINT = "当前批次片段顺序已在后台变化，已取消操作，请确认片段后重试";

export function createSegmentOpsController(svc) {
  const { container, state, deck, ctx, MIN_KEEP_SEGMENT_SEC } = svc;
  const { store, api, toast, escapeHtml } = ctx;

  async function ensureFlushedForOp(cancelHint) {
    if (!(await svc.sync.flushPendingSave())) return false;
    if (!(await svc.seed.flushSeedSaves())) {
      toast.error(`选种状态保存存在失败，已取消${cancelHint}，请确认后重试`);
      return false;
    }
    return true;
  }

  // 保存冲突可能刷新整个批次，原序号仍存在也不代表仍指向同一份音频。
  function resolveTargetIndices(batchId, targets) {
    const segs = state.detail?.segments || [];
    const pending = new Map(targets.map(({ ordinal, identity }) => [Number(ordinal), identity]));
    const indices = [];
    for (const [idx, seg] of segs.entries()) {
      const ordinal = Number(seg?.ordinal);
      const identity = pending.get(ordinal);
      if (!identity) continue;
      if (!segMatchesAudioIdentity(seg, identity)) break;
      indices.push(idx);
      pending.delete(ordinal);
      if (!pending.size) break;
    }
    if (state.currentBatch !== batchId || indices.length !== targets.length) {
      toast.warn(STALE_TARGET_HINT);
      return null;
    }
    return indices;
  }

  async function splitCurrentSegment() {
    const seg = svc.seg();
    if (!seg || !state.currentBatch || svc.cmd.isInteractionLocked()) return;
    if (!svc.isBatchStructureEditable()) {
      toast.warn(svc.structEditLockHint());
      return;
    }

    const coreDur = deck.duration > 0 ? deck.duration : svc.deckView.getSegmentCoreDuration(seg);
    const splitTime = Number(deck.currentTime || 0);
    const effStart = deck.duration > 0 ? deck.effectiveStart() : Number(deck.leftDelta || 0);
    const effEnd = deck.duration > 0 ? deck.effectiveEnd() : coreDur + Number(deck.rightDelta || 0);

    if (!Number.isFinite(splitTime) || splitTime <= effStart + 0.15 || splitTime >= effEnd - 0.15) {
      toast.warn("请先在波形上左键定位时间指示器，再按鼠标中键切分（距左右边界至少 0.15 秒）");
      return;
    }

    const opSnap = {
      batchId: state.currentBatch,
      ordinal: seg.ordinal,
      identity: segAudioIdentity(seg),
      splitTime: Number(splitTime.toFixed(4)),
      startAdjust: Number((deck.leftDelta || 0).toFixed(4)),
      endAdjust: Number((deck.rightDelta || 0).toFixed(4)),
      prevOrd: seg.ordinal,
      prevSpeaker: state.activeSpeaker,
      expectedStructureRevision: state.detail?.structure_revision,
    };

    await svc.cmd.runSegmentOp(
      async () => {
        try {
          if (!(await ensureFlushedForOp("切分片段"))) return;
          if (!resolveTargetIndices(opSnap.batchId, [opSnap])) return;
          const requestSaveSeq = svc.sync.saveSeq;
          const res = await api.post(
            `/api/batches/${encodeURIComponent(opSnap.batchId)}/segments/split`,
            svc.withExpectedStructureRevision(
              {
                ordinal: opSnap.ordinal,
                split_time: opSnap.splitTime,
                start_adjust: opSnap.startAdjust,
                end_adjust: opSnap.endAdjust,
              },
              opSnap.expectedStructureRevision
            )
          );
          const created = Array.isArray(res?.created_ordinals) ? res.created_ordinals : [];
          const keepOrd = created.length ? created[0] : opSnap.ordinal;
          if (res?.detail) {
            svc.loader.applyBatchDetail(res.detail, {
              keepSpeaker: true,
              keepOrdinal: keepOrd,
              preserveUndo: true,
              requestSaveSeq,
            });
          }
          svc.undo.pushBatchEditUndo({
            label: "切分片段",
            opId: res?.op_id ?? res?.undo_op_id ?? null,
            syncDetail: res?.detail || null,
            prevOrdinal: opSnap.prevOrd,
            prevSpeaker: opSnap.prevSpeaker,
          });
          const sttHint = Number(res?.stt_queued || 0) > 0 ? "，后台正在静默识别台词…" : "";
          if (created.length >= 2) {
            toast.success(`已切分为 #${svc.padOrd(created[0])} 与 #${svc.padOrd(created[1])}${sttHint}`, 4200);
          } else {
            toast.success(`片段已切分${sttHint}`, 4000);
          }
        } catch (err) {
          if (await svc.handleStructureConflict(err, opSnap.batchId, "切分片段")) return;
          toast.error(`切分片段失败：${err.message}`);
        }
      },
      { pause: true }
    );
  }

  async function mergeSelectedSegments() {
    if (!state.currentBatch || !state.detail || svc.cmd.isInteractionLocked()) return;
    if (!svc.isBatchStructureEditable()) {
      toast.warn(svc.structEditLockHint());
      return;
    }
    const segs = state.detail.segments || [];
    const targets = [];
    for (const idx of state.selectedSegIndices) {
      const s = segs[idx];
      if (s?.ordinal == null || !Number.isFinite(Number(s.ordinal))) {
        toast.warn(STALE_TARGET_HINT);
        return;
      }
      targets.push({ ordinal: Number(s.ordinal), identity: segAudioIdentity(s) });
    }
    const ordinals = targets.map((s) => s.ordinal).sort((a, b) => a - b);
    if (ordinals.length < 2) return;
    const mergeConflict = svc.selectedSegmentsSpeakerConflict();
    if (mergeConflict) {
      toast.warn(mergeConflict);
      return;
    }

    const opSnap = {
      batchId: state.currentBatch,
      ordinals,
      targets,
      prevOrd: svc.seg()?.ordinal ?? ordinals[0],
      prevSpeaker: state.activeSpeaker,
      expectedStructureRevision: state.detail?.structure_revision,
    };

    await svc.cmd.runSegmentOp(
      async () => {
        try {
          if (!(await ensureFlushedForOp("合并片段"))) return;
          const liveIndices = resolveTargetIndices(opSnap.batchId, opSnap.targets);
          if (!liveIndices) return;
          const liveConflict = svc.selectedSegmentsSpeakerConflict(liveIndices);
          if (liveConflict) {
            toast.warn(liveConflict);
            return;
          }
          const requestSaveSeq = svc.sync.saveSeq;
          const res = await api.post(
            `/api/batches/${encodeURIComponent(opSnap.batchId)}/segments/merge`,
            svc.withExpectedStructureRevision(
              {
                ordinals: opSnap.ordinals,
              },
              opSnap.expectedStructureRevision
            )
          );
          const mergedOrd = res?.merged_ordinal ?? opSnap.ordinals[0];
          state.selectedSegIndices.clear();
          svc.renderMultiSelectBar();
          if (res?.detail) {
            svc.loader.applyBatchDetail(res.detail, {
              keepSpeaker: true,
              keepOrdinal: mergedOrd,
              preserveUndo: true,
              requestSaveSeq,
            });
          }
          svc.undo.pushBatchEditUndo({
            label: "合并片段",
            opId: res?.op_id ?? res?.undo_op_id ?? null,
            syncDetail: res?.detail || null,
            prevOrdinal: opSnap.prevOrd,
            prevSpeaker: opSnap.prevSpeaker,
          });
          const n = opSnap.ordinals.length;
          const sttHint = Number(res?.stt_queued || 0) > 0 ? "，后台正在静默识别台词…" : "";
          if (res?.fallback_reason) {
            toast.success(`已合并为 #${svc.padOrd(mergedOrd)}（${res.fallback_reason}）${sttHint}`, 4800);
          } else if (res?.actual_mode === "timeline") {
            toast.success(`已按时间轴合并 ${n} 段为 #${svc.padOrd(mergedOrd)}${sttHint}`, 4200);
          } else {
            toast.success(`已直接拼接 ${n} 段为 #${svc.padOrd(mergedOrd)}${sttHint}`, 4200);
          }
        } catch (err) {
          if (await svc.handleStructureConflict(err, opSnap.batchId, "合并片段")) return;
          toast.error(`合并片段失败：${err.message}`);
        }
      },
      { pause: true }
    );
  }

  let waveCtxMenuEl = null;

  function ensureWaveCtxMenu() {
    if (waveCtxMenuEl && document.body.contains(waveCtxMenuEl)) return waveCtxMenuEl;
    const el = document.createElement("div");
    el.className = "wave-ctx-menu is-hidden";
    el.id = "wave-ctx-menu";
    el.setAttribute("role", "menu");
    el.addEventListener("contextmenu", (ev) => ev.preventDefault());
    document.body.appendChild(el);
    waveCtxMenuEl = el;
    return el;
  }

  function isWaveCtxMenuOpen() {
    return Boolean(waveCtxMenuEl && !waveCtxMenuEl.classList.contains("is-hidden"));
  }

  function closeWaveCtxMenu() {
    if (!waveCtxMenuEl) return;
    waveCtxMenuEl.classList.add("is-hidden");
    waveCtxMenuEl.innerHTML = "";
  }

  function handleWaveCtxPointerDown(ev) {
    if (!isWaveCtxMenuOpen()) return;
    if (waveCtxMenuEl && waveCtxMenuEl.contains(ev.target)) return;
    closeWaveCtxMenu();
  }

  function hasMultiSpeakers() {
    return svc.batchSpeakers().length > 0;
  }

  function resolveSpanTargetSpeaker(seg) {
    if (!hasMultiSpeakers()) return "";
    if (!svc.isNonSeedableSpeaker(state.activeSpeaker)) return state.activeSpeaker;
    const segSpk = String(seg?.speaker_label || "").trim();
    return segSpk && segSpk !== "_minor_speakers" ? segSpk : "";
  }

  function openWaveCtxMenu(nb, pos) {
    if (!nb || !state.detail || svc.cmd.isInteractionLocked()) return;
    const menu = ensureWaveCtxMenu();
    const multiSpeakers = hasMultiSpeakers();
    const structEditable = svc.isBatchStructureEditable();
    const targetRole = resolveSpanTargetSpeaker(svc.seg());
    const hasConcreteActiveRole = multiSpeakers && Boolean(targetRole);
    const alreadyInActiveRole = hasConcreteActiveRole && nb.speaker_label === targetRole;
    const canReassign = !svc.cmd.isInteractionLocked() && structEditable && hasConcreteActiveRole && !alreadyInActiveRole;

    const reassignLabel = hasConcreteActiveRole
      ? alreadyInActiveRole
        ? `已在当前角色（${targetRole}）`
        : `归入当前角色（${targetRole}）`
      : "归入当前角色";

    let reassignTitle = "";
    if (!structEditable) reassignTitle = svc.structEditLockHint();
    else if (state.segmentOpBusy) reassignTitle = "正在处理其他片段操作，请稍候";
    else if (!multiSpeakers) reassignTitle = "当前为单角色批次，无需切换归属";
    else if (!hasConcreteActiveRole) reassignTitle = "请先在上方切换到一个具体角色";
    else if (alreadyInActiveRole) reassignTitle = "该片段已在当前角色中";
    else reassignTitle = `将 #${svc.padOrd(nb.ordinal)} 归入「${targetRole}」`;

    const metaLine = `#${svc.padOrd(nb.ordinal)} · ${nb.speaker_label || "当前批次"} · ${Number(nb.duration || 0).toFixed(2)}s`;
    const previewText = String(nb.text || "").trim();

    menu.innerHTML = `
      <div class="wave-ctx-header">
        <div class="wave-ctx-meta mono">${escapeHtml(metaLine)}</div>
        ${previewText ? `<div class="wave-ctx-preview" title="${escapeHtml(previewText)}">${escapeHtml(previewText)}</div>` : ""}
      </div>
      <button class="wave-ctx-item is-primary-action ${!canReassign ? "is-disabled" : ""}" type="button" role="menuitem" data-ctx-action="reassign" ${!canReassign ? "disabled" : ""} title="${escapeHtml(reassignTitle)}">${escapeHtml(reassignLabel)}</button>
      <button class="wave-ctx-item" type="button" role="menuitem" data-ctx-action="play">试听此句</button>
      <button class="wave-ctx-item" type="button" role="menuitem" data-ctx-action="jump">跳转到此句</button>
    `;

    menu.querySelector('[data-ctx-action="reassign"]')?.addEventListener("click", () => {
      if (!canReassign) return;
      closeWaveCtxMenu();
      reassignNeighborToActiveSpeaker(nb);
    });
    menu.querySelector('[data-ctx-action="play"]')?.addEventListener("click", () => {
      closeWaveCtxMenu();
      deck.playRange(nb.start, nb.end);
    });
    menu.querySelector('[data-ctx-action="jump"]')?.addEventListener("click", () => {
      closeWaveCtxMenu();
      jumpToNeighbor(nb);
    });

    menu.style.visibility = "hidden";
    menu.style.left = "0px";
    menu.style.top = "0px";
    menu.classList.remove("is-hidden");

    const rect = menu.getBoundingClientRect();
    const margin = 8;
    let left = Number(pos?.clientX) || 0;
    let top = Number(pos?.clientY) || 0;
    if (left + rect.width > window.innerWidth - margin) {
      left = Math.max(margin, window.innerWidth - rect.width - margin);
    }
    if (top + rect.height > window.innerHeight - margin) {
      top = Math.max(margin, window.innerHeight - rect.height - margin);
    }
    menu.style.left = `${Math.round(left)}px`;
    menu.style.top = `${Math.round(top)}px`;
    menu.style.visibility = "";
  }

  function jumpToNeighbor(nb) {
    if (!nb || !state.detail) return;
    const segs = state.detail.segments || [];
    let targetIdx = Number.isInteger(nb.segIdx) ? nb.segIdx : -1;
    if (targetIdx < 0 || !segs[targetIdx] || Number(segs[targetIdx].ordinal) !== Number(nb.ordinal)) {
      targetIdx = segs.findIndex((s) => Number(s.ordinal) === Number(nb.ordinal));
    }
    const targetSeg = targetIdx >= 0 ? segs[targetIdx] : null;
    if (state.activeSpeaker && (targetSeg ? !svc.segMatchesActiveSpeaker(targetSeg) : nb.speaker_label !== state.activeSpeaker)) {
      const nextConcreteSpk = String(targetSeg?.speaker_label || nb.speaker_label || "").trim();
      if (nextConcreteSpk) svc.setSpeakerFilter("speaker", nextConcreteSpk);
      else if (hasMultiSpeakers() && targetSeg && svc.isRemainingSegment(targetSeg)) svc.setSpeakerFilter("unassigned", "");
      else svc.setSpeakerFilter("all", "");

      if (state.seedMode && svc.isNonSeedableSpeaker(state.activeSpeaker)) {
        state.seedMode = false;
        if (state.filter === "seeds") state.filter = "all";
      }
      svc.clearMultiSelection({ render: false });
      svc.exportPanel.syncExportSpeakerState();
      if (state.seedMode) svc.seed.syncSeedExportName();
      svc.refreshSpeakerAndFilterChrome({ rebuild: true, keepScroll: false });
    }
    if (targetIdx >= 0) {
      svc.clearMultiSelection({ render: false });
      state.lastAnchorSegIdx = targetIdx;
      svc.deckView.selectSegment(targetIdx, true);
    }
  }

  async function reassignNeighborToActiveSpeaker(nb) {
    if (!nb || !state.currentBatch || svc.cmd.isInteractionLocked()) return;
    if (!svc.isBatchStructureEditable()) {
      toast.warn(svc.structEditLockHint());
      return;
    }
    const targetRole = resolveSpanTargetSpeaker(svc.seg());
    if (!hasMultiSpeakers() || !targetRole || nb.speaker_label === targetRole) return;

    const target = state.detail?.segments?.find((s) => Number(s?.ordinal) === Number(nb.ordinal));
    if (!target) {
      toast.warn(STALE_TARGET_HINT);
      return;
    }
    const curOrd = svc.seg()?.ordinal ?? null;
    const opSnap = {
      batchId: state.currentBatch,
      ordinal: nb.ordinal,
      identity: segAudioIdentity(target),
      targetRole,
      curOrd,
      prevOrd: curOrd,
      prevSpeaker: state.activeSpeaker,
      savedPad: state.activeContextPad,
      savedCust: state.contextPadCustomized,
      expectedStructureRevision: state.detail?.structure_revision,
    };

    await svc.cmd.runSegmentOp(async () => {
      try {
        if (!(await ensureFlushedForOp("归入角色"))) return;
        if (!resolveTargetIndices(opSnap.batchId, [opSnap])) return;
        const requestSaveSeq = svc.sync.saveSeq;
        const res = await api.post(
          `/api/batches/${encodeURIComponent(opSnap.batchId)}/segments/reassign`,
          svc.withExpectedStructureRevision(
            {
              ordinals: [opSnap.ordinal],
              target_speaker: opSnap.targetRole,
            },
            opSnap.expectedStructureRevision
          )
        );
        svc.recordRecentReassignSpeaker?.(opSnap.targetRole);
        if (res?.detail) {
          svc.loader.applyBatchDetail(res.detail, {
            keepSpeaker: true,
            keepOrdinal: opSnap.curOrd,
            preserveContextPad: opSnap.savedPad,
            autoPlay: false,
            preserveUndo: true,
            requestSaveSeq,
          });
          state.contextPadCustomized = opSnap.savedCust;
        }
        svc.undo.pushBatchEditUndo({
          label: "归入角色",
          opId: res?.op_id ?? res?.undo_op_id ?? null,
          syncDetail: res?.detail || null,
          prevOrdinal: opSnap.prevOrd,
          prevSpeaker: opSnap.prevSpeaker,
        });
        toast.success(`已将 #${svc.padOrd(opSnap.ordinal)} 归入「${opSnap.targetRole}」`);
      } catch (err) {
        if (await svc.handleStructureConflict(err, opSnap.batchId, "归入角色")) return;
        toast.error(`归入角色失败：${err.message}`);
      }
    });
  }

  function setToolMode(mode) {
    state.markMode = mode === "mark";
    state.spanMode = mode === "span";
    if (state.markMode) deck.setMarkMode?.(true);
    else if (state.spanMode) deck.setSpanMode?.(true);
    else {
      deck.setMarkMode?.(false);
      deck.setSpanMode?.(false);
    }
  }

  function validateExciseIntervals(seg, rawIntervals, effStart, effEnd) {
    const lo = Number(effStart);
    const hi = Number(effEnd);
    const activeDur = Math.max(0, hi - lo);
    if (!seg || !Number.isFinite(lo) || !Number.isFinite(hi) || activeDur <= 0) {
      return { ok: false, reason: "当前片段无有效音频区间，无法剪除" };
    }
    const cuts = [];
    for (const pair of Array.isArray(rawIntervals) ? rawIntervals : []) {
      if (!Array.isArray(pair) || pair.length < 2) continue;
      let a = Number(pair[0]);
      let b = Number(pair[1]);
      if (!Number.isFinite(a) || !Number.isFinite(b)) continue;
      if (a > b) [a, b] = [b, a];
      const ca = Math.max(lo, a);
      const cb = Math.min(hi, b);
      if (cb - ca >= 0.02 - 1e-9) cuts.push([ca, cb]);
    }
    cuts.sort((x, y) => x[0] - y[0] || x[1] - y[1]);
    const mergedCuts = [];
    for (const [a, b] of cuts) {
      if (mergedCuts.length && a <= mergedCuts[mergedCuts.length - 1][1] + 1e-9) {
        mergedCuts[mergedCuts.length - 1][1] = Math.max(mergedCuts[mergedCuts.length - 1][1], b);
      } else {
        mergedCuts.push([a, b]);
      }
    }
    const overlapTotal = mergedCuts.reduce((sum, [a, b]) => sum + (b - a), 0);
    if (overlapTotal < 0.03 - 1e-6) {
      return { ok: false, reason: "选区未覆盖当前片段有效区间（至少需重叠 0.03 秒）" };
    }
    const kept = [];
    let cursor = lo;
    for (const [a, b] of mergedCuts) {
      if (a - cursor >= 0.02 - 1e-9) kept.push([cursor, a]);
      cursor = Math.max(cursor, b);
    }
    if (hi - cursor >= 0.02 - 1e-9) kept.push([cursor, hi]);

    const newDuration = kept.reduce((sum, [a, b]) => sum + (b - a), 0);
    if (newDuration < 0.20 - 1e-6) {
      return { ok: false, reason: "剪除后剩余音频不足 0.20 秒，无法剪除" };
    }
    const rev = svc.rev(seg);
    const rawExclusions = rev?.label === "partial" ? svc.getIntervals(rev) : [];
    if (rawExclusions.length > 0) {
      const coreDur = deck.duration > 0 ? deck.duration : svc.deckView.getSegmentCoreDuration(seg);
      const exclusions = mergeIntervals(rawExclusions, coreDur > 0 ? coreDur : Infinity);
      const projected = [];
      let offset = 0;
      for (const [kStart, kEnd] of kept) {
        for (const [a, b] of exclusions) {
          const left = Math.max(kStart, a);
          const right = Math.min(kEnd, b);
          if (right <= left) continue;
          const pLo = Math.max(0, offset + left - kStart);
          const pHi = Math.min(newDuration, offset + right - kStart);
          if (projected.length && pLo <= projected[projected.length - 1][1] + 1e-9) {
            projected[projected.length - 1][1] = Math.max(projected[projected.length - 1][1], pHi);
          } else {
            projected.push([pLo, pHi]);
          }
        }
        offset += kEnd - kStart;
      }
      const residual = projected
        .map(([a, b]) => [Number(a.toFixed(6)), Number(b.toFixed(6))])
        .filter(([a, b]) => b - a >= 0.01 - 1e-9);
      if (residual.length > 0 && !hasValidKeepSegment(newDuration, residual, 0, newDuration)) {
        const cleanTotal = computeKeepSegments(newDuration, residual, 0, newDuration).reduce(
          (sum, [a, b]) => sum + (b - a),
          0
        );
        return {
          ok: false,
          reason:
            cleanTotal < 0.01
              ? "剪除后剩余音频将全部落入混入污染区间，无法剪除"
              : `剪除后与现有混入区间冲突，剩余有效保留段不足 ${MIN_KEEP_SEGMENT_SEC.toFixed(2)} 秒，无法剪除`,
        };
      }
    }
    return { ok: true, reason: "" };
  }

  function computeEffectiveSpanDur(seg, sA, sB) {
    const hasCtx = Boolean(seg?.context?.available);
    const clipDur = deck.duration > 0 ? deck.duration : Number(seg?.duration || 0);
    const coreStart = Math.max(0, Number(seg?.context?.core_start) || 0);
    const stemDur = Number(seg?.context?.stem_duration);
    const ctxStart = Math.max(0, coreStart + sA);
    const ctxEnd = Number.isFinite(stemDur) && stemDur > 0 ? Math.min(stemDur, coreStart + sB) : coreStart + sB;
    const effSpanDur = hasCtx ? Math.max(0, ctxEnd - ctxStart) : Math.max(0, Math.min(sB, clipDur) - Math.max(sA, 0));
    const hasAudioSource = Boolean(hasCtx || (seg && (seg.path || seg.file || seg.audio_file) && clipDur > 0));
    return { hasCtx, clipDur, effSpanDur, hasAudioSource };
  }

  function renderSpanBar() {
    const bar = container.querySelector("#wave-span-bar");
    if (!bar) return;
    const span = Array.isArray(deck.spanSelect) && deck.spanSelect.length >= 2 ? deck.spanSelect : null;
    const seg = svc.seg();
    if (!span || !seg) {
      bar.classList.add("is-hidden");
      return;
    }

    const sA = Number(span[0]);
    const sB = Number(span[1]);
    bar.classList.remove("is-hidden");

    const infoEl = container.querySelector("#wave-span-info");
    if (infoEl) {
      infoEl.textContent = `选区 ${sA >= 0 ? "+" : ""}${sA.toFixed(2)}s ~ ${sB >= 0 ? "+" : ""}${sB.toFixed(2)}s（${Math.max(0, sB - sA).toFixed(2)}s）`;
    }

    const locked = svc.cmd.isInteractionLocked();
    const structEditable = svc.isBatchStructureEditable();
    const structHint = svc.structEditLockHint();
    const playBtn = container.querySelector("#btn-span-play");
    if (playBtn) playBtn.disabled = locked;

    const createBtn = container.querySelector("#btn-span-create");
    if (createBtn) {
      const multiSpeakers = hasMultiSpeakers();
      const targetSpeaker = resolveSpanTargetSpeaker(seg);
      const { effSpanDur, hasAudioSource } = computeEffectiveSpanDur(seg, sA, sB);
      const tooShort = effSpanDur < CREATE_SPAN_MIN_SEC - 1e-6;
      const tooLong = effSpanDur > CREATE_SPAN_MAX_SEC + 1e-6;
      const autoJump = Boolean(store.settings.auto_jump_on_create ?? true);

      if (multiSpeakers && !targetSpeaker) {
        createBtn.textContent = "+ 收录到当前角色";
        createBtn.disabled = true;
        createBtn.title = !structEditable ? structHint : "请先在上方切换到一个具体角色";
      } else {
        createBtn.textContent = multiSpeakers ? `+ 收录到 ${targetSpeaker}` : "+ 收录为新句";
        createBtn.disabled = locked || !structEditable || !hasAudioSource || tooShort || tooLong;
        if (!structEditable) createBtn.title = structHint;
        else if (locked) createBtn.title = "正在处理片段操作，请稍候";
        else if (!hasAudioSource) createBtn.title = "当前片段无可用音频源，无法收录为新句";
        else if (tooShort) createBtn.title = "选区时长需至少 0.20 秒才能收录为新句";
        else if (tooLong) createBtn.title = "圈选补录区间不能超过 60.0 秒，请缩小选区范围";
        else if (multiSpeakers) {
          createBtn.title = autoJump
            ? `将圈选区间收录到「${targetSpeaker}」、自动跳至新句并后台识别台词`
            : `将圈选区间收录到「${targetSpeaker}」并后台识别台词`;
        } else {
          createBtn.title = autoJump
            ? "将圈选区间收录为新句、自动跳至新句并后台识别台词"
            : "将圈选区间收录为新句并后台识别台词";
        }
      }
    }

    const exciseBtn = container.querySelector("#btn-span-excise");
    if (exciseBtn) {
      const exciseCheck = validateExciseIntervals(seg, [[sA, sB]], deck.effectiveStart(), deck.effectiveEnd());
      exciseBtn.disabled = locked || !structEditable || !exciseCheck.ok;
      if (!structEditable) exciseBtn.title = structHint;
      else if (locked) exciseBtn.title = "正在处理片段操作，请稍候";
      else if (!exciseCheck.ok) exciseBtn.title = exciseCheck.reason;
      else exciseBtn.title = "直接从当前片段中剪除该选区并无缝拼接为单句";
    }
  }

  async function createSegmentFromSpan() {
    const seg = svc.seg();
    const span = Array.isArray(deck.spanSelect) && deck.spanSelect.length >= 2 ? deck.spanSelect : null;
    if (!seg || !span || !state.currentBatch || svc.cmd.isInteractionLocked()) return;
    if (!svc.isBatchStructureEditable()) {
      toast.warn(svc.structEditLockHint());
      return;
    }

    const sA = Number(span[0]);
    const sB = Number(span[1]);
    if (!Number.isFinite(sA) || !Number.isFinite(sB)) return;

    const { hasCtx, clipDur, hasAudioSource } = computeEffectiveSpanDur(seg, sA, sB);
    if (!hasAudioSource) return;

    const relStart = hasCtx ? sA : Math.max(0, Math.min(clipDur, sA));
    const relEnd = hasCtx ? sB : Math.max(0, Math.min(clipDur, sB));
    const { effSpanDur } = computeEffectiveSpanDur(seg, relStart, relEnd);
    if (effSpanDur < CREATE_SPAN_MIN_SEC - 1e-6) {
      toast.warn("圈选补录区间时长需至少 0.20 秒");
      return;
    }
    if (effSpanDur > CREATE_SPAN_MAX_SEC + 1e-6) {
      toast.warn("圈选补录区间时长不能超过 60.0 秒，请缩小选区范围后再收录");
      return;
    }

    const multiSpeakers = hasMultiSpeakers();
    const targetSpeaker = resolveSpanTargetSpeaker(seg);
    if (multiSpeakers && !targetSpeaker) return;

    const opSnap = {
      batchId: state.currentBatch,
      ordinal: seg.ordinal,
      identity: segAudioIdentity(seg),
      relStart: Number(relStart.toFixed(4)),
      relEnd: Number(relEnd.toFixed(4)),
      targetSpeaker,
      multiSpeakers,
      prevOrd: seg.ordinal,
      prevSpeaker: state.activeSpeaker,
      prevFilter: state.filter,
      prevSearch: state.search,
      prevSeedMode: state.seedMode,
      savedPad: state.activeContextPad,
      savedCust: state.contextPadCustomized,
      expectedStructureRevision: state.detail?.structure_revision,
    };

    await svc.cmd.runSegmentOp(
      async () => {
        try {
          if (!(await ensureFlushedForOp("收录新句"))) return;
          if (!resolveTargetIndices(opSnap.batchId, [opSnap])) return;
          const requestSaveSeq = svc.sync.saveSeq;
          const res = await api.post(
            `/api/batches/${encodeURIComponent(opSnap.batchId)}/segments/create`,
            svc.withExpectedStructureRevision(
              {
                anchor_ordinal: opSnap.ordinal,
                rel_start: opSnap.relStart,
                rel_end: opSnap.relEnd,
                target_speaker: opSnap.targetSpeaker,
              },
              opSnap.expectedStructureRevision
            )
          );
          deck.clearSpanSelect(false);
          renderSpanBar();
          const autoJump = Boolean(store.settings.auto_jump_on_create ?? true);
          const shouldJump = autoJump && res?.created_ordinal != null;
          const keepOrd = shouldJump
            ? res.created_ordinal
            : res?.anchor_ordinal != null
            ? res.anchor_ordinal
            : opSnap.ordinal;
          const createdSeg =
            res?.created_ordinal != null
              ? (res?.detail?.segments || []).find((s) => Number(s.ordinal) === Number(res.created_ordinal))
              : null;
          const createdPath = createdSeg ? createdSeg.path || createdSeg.file || createdSeg.audio_file || "" : "";
          if (res?.detail) {
            state.contextPadCustomized = opSnap.savedCust;
            svc.loader.applyBatchDetail(res.detail, {
              keepSpeaker: true,
              keepOrdinal: keepOrd,
              preserveContextPad: shouldJump ? null : opSnap.savedPad,
              autoPlay: shouldJump,
              preserveUndo: true,
              ensureVisible: shouldJump,
              requestSaveSeq,
            });
            state.contextPadCustomized = opSnap.savedCust;
          }
          svc.undo.pushBatchEditUndo({
            label: "收录新句",
            opId: res?.op_id ?? res?.undo_op_id ?? null,
            syncDetail: res?.detail || null,
            prevOrdinal: opSnap.prevOrd,
            prevSpeaker: opSnap.prevSpeaker,
            prevFilter: opSnap.prevFilter,
            prevSearch: opSnap.prevSearch,
            prevSeedMode: opSnap.prevSeedMode,
            prevContextPad: opSnap.savedPad,
            prevContextPadCustomized: opSnap.savedCust,
            affectedPaths: createdPath ? [createdPath] : [],
          });
          if (shouldJump && res?.detail) {
            svc.undo.pushJumpBackUndo({
              targetOrdinal: res?.anchor_ordinal != null ? res.anchor_ordinal : opSnap.prevOrd,
              prevSpeaker: opSnap.prevSpeaker,
              prevFilter: opSnap.prevFilter,
              prevSearch: opSnap.prevSearch,
              prevSeedMode: opSnap.prevSeedMode,
              prevContextPad: opSnap.savedPad,
              prevContextPadCustomized: opSnap.savedCust,
            });
          }
          if (res?.created_ordinal != null) {
            const roleHint = opSnap.multiSpeakers && opSnap.targetSpeaker ? `到「${opSnap.targetSpeaker}」` : "";
            const sttHint = Number(res?.stt_queued || 0) > 0 ? "，后台正在静默识别台词…" : "";
            toast.success(`已收录新句 #${svc.padOrd(res.created_ordinal)}${roleHint}${sttHint}`, 4200);
          } else {
            toast.success("已收录为新句", 3600);
          }
        } catch (err) {
          if (await svc.handleStructureConflict(err, opSnap.batchId, "收录新句")) return;
          toast.error(`收录新句失败：${err.message}`);
        }
      },
      { pause: true }
    );
  }

  async function exciseSelectedSpan() {
    if (!Array.isArray(deck.spanSelect) || deck.spanSelect.length < 2) return;
    await exciseIntervals([[deck.spanSelect[0], deck.spanSelect[1]]]);
  }

  async function exciseIntervals(intervals) {
    const seg = svc.seg();
    if (!seg || !state.currentBatch || svc.cmd.isInteractionLocked()) return;
    if (!svc.isBatchStructureEditable()) {
      toast.warn(svc.structEditLockHint());
      return;
    }
    const clean = (Array.isArray(intervals) ? intervals : [])
      .filter((pair) => Array.isArray(pair) && pair.length >= 2)
      .map(([a, b]) => [Number(a), Number(b)])
      .filter(([a, b]) => Number.isFinite(a) && Number.isFinite(b) && Math.abs(b - a) >= 0.03 - 1e-6)
      .map(([a, b]) => (a <= b ? [Number(a.toFixed(4)), Number(b.toFixed(4))] : [Number(b.toFixed(4)), Number(a.toFixed(4))]));
    if (!clean.length) return;

    const effStart = deck.duration > 0 ? deck.effectiveStart() : Number(deck.leftDelta || 0);
    const effEnd =
      deck.duration > 0 ? deck.effectiveEnd() : svc.deckView.getSegmentCoreDuration(seg) + Number(deck.rightDelta || 0);
    const exciseCheck = validateExciseIntervals(seg, clean, effStart, effEnd);
    if (!exciseCheck.ok) {
      toast.warn(exciseCheck.reason);
      return;
    }

    const opSnap = {
      batchId: state.currentBatch,
      ordinal: seg.ordinal,
      identity: segAudioIdentity(seg),
      intervals: clean,
      startAdjust: Number((deck.leftDelta || 0).toFixed(4)),
      endAdjust: Number((deck.rightDelta || 0).toFixed(4)),
      oldPath: seg.path || seg.file || seg.audio_file || "",
      prevOrd: seg.ordinal,
      prevSpeaker: state.activeSpeaker,
      expectedStructureRevision: state.detail?.structure_revision,
    };

    await svc.cmd.runSegmentOp(
      async () => {
        try {
          if (svc.stt.getEntry(seg)?.job?.mode === "edit") svc.stt.cancelAuto(seg);
          if (!(await ensureFlushedForOp("剪除区间"))) return;
          if (!resolveTargetIndices(opSnap.batchId, [opSnap])) return;
          const requestSaveSeq = svc.sync.saveSeq;
          const res = await api.post(
            `/api/batches/${encodeURIComponent(opSnap.batchId)}/segments/excise`,
            svc.withExpectedStructureRevision(
              {
                ordinal: opSnap.ordinal,
                intervals: opSnap.intervals,
                start_adjust: opSnap.startAdjust,
                end_adjust: opSnap.endAdjust,
              },
              opSnap.expectedStructureRevision
            )
          );
          svc.stt.cancelForSegment(seg, opSnap.ordinal);
          deck.clearSpanSelect(false);
          renderSpanBar();
          const ver = Date.now();
          if (opSnap.oldPath) {
            state.mediaVersions.set(opSnap.oldPath, ver);
            deck.invalidateCache(opSnap.oldPath);
          }
          const keepOrd = res?.ordinal != null ? res.ordinal : opSnap.ordinal;
          let nextPath = "";
          if (res?.detail) {
            const nextSeg = (res.detail.segments || []).find((s) => Number(s.ordinal) === Number(keepOrd));
            nextPath = nextSeg ? nextSeg.path || nextSeg.file || nextSeg.audio_file || "" : "";
            if (nextPath && nextPath !== opSnap.oldPath) {
              state.mediaVersions.set(nextPath, ver);
              deck.invalidateCache(nextPath);
            }
            svc.loader.applyBatchDetail(res.detail, {
              keepSpeaker: true,
              keepOrdinal: keepOrd,
              autoPlay: true,
              preserveUndo: true,
              discardLocalDraft: true,
              requestSaveSeq,
            });
          }
          svc.undo.pushBatchEditUndo({
            label: "剪除选区",
            opId: res?.op_id ?? res?.undo_op_id ?? null,
            syncDetail: res?.detail || null,
            prevOrdinal: opSnap.prevOrd,
            prevSpeaker: opSnap.prevSpeaker,
            affectedPaths: [opSnap.oldPath, nextPath].filter(Boolean),
          });
          const newDur = Number(res?.duration ?? svc.seg()?.duration ?? 0);
          const sttHint = Number(res?.stt_queued || 0) > 0 ? "，正在后台重新识别台词…" : "";
          toast.success(`已剪除所选区间并拼接（现长 ${newDur.toFixed(2)}s）${sttHint}`);
        } catch (err) {
          if (await svc.handleStructureConflict(err, opSnap.batchId, "剪除区间")) return;
          toast.error(`剪除区间失败：${err.message}`);
        }
      },
      { pause: true }
    );
  }

  return {
    resolveTargetIndices,
    splitCurrentSegment,
    mergeSelectedSegments,
    isWaveCtxMenuOpen,
    closeWaveCtxMenu,
    handleWaveCtxPointerDown,
    openWaveCtxMenu,
    setToolMode,
    renderSpanBar,
    createSegmentFromSpan,
    exciseSelectedSpan,
    exciseIntervals,
  };
}
