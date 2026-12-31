/**
 * Voice Extractor Studio — Mastering Deck, Context Pad, Decision Grid & Speaker Strip Controller
 */

import { hasValidKeepSegment } from "../waveform.js";

export function formatPadValue(val) {
  const n = Math.max(0, Number(val) || 0);
  return String(Number(n.toFixed(2)));
}

export function formatBoundaryStatus(leftDelta, rightDelta) {
  const l = Number(leftDelta) || 0;
  const r = Number(rightDelta) || 0;
  const hasL = Math.abs(l) > 1e-4;
  const hasR = Math.abs(r) > 1e-4;
  if (!hasL && !hasR) return "边界: 原始 ±0.00s";
  const lStr = !hasL ? "原始" : l < 0 ? `左扩 ${Math.abs(l).toFixed(2)}s` : `左剪 ${l.toFixed(2)}s`;
  const rStr = !hasR ? "原始" : r > 0 ? `右扩 ${r.toFixed(2)}s` : `右剪 ${Math.abs(r).toFixed(2)}s`;
  return `边界: ${lStr} / ${rStr}`;
}

export function createDeckViewController(svc) {
  const { container, state, deck, ctx, DECISIONS, REGROUP_PENDING_HINT } = svc;
  const { store, toast, escapeHtml, basename, formatDuration } = ctx;

  const defectDecisions = DECISIONS.filter((d) => d.label !== "correct" && d.label !== "wrong");

  let allSpkBlurRaf = 0;
  let allSpkBlurTimer = null;

  function clearAllSpkSelectBlur() {
    if (allSpkBlurRaf) {
      window.cancelAnimationFrame(allSpkBlurRaf);
      allSpkBlurRaf = 0;
    }
    if (allSpkBlurTimer !== null) {
      window.clearTimeout(allSpkBlurTimer);
      allSpkBlurTimer = null;
    }
  }

  function releaseAllSpkSelectFocus(sel) {
    clearAllSpkSelectBlur();
    if (sel && document.activeElement === sel) sel.blur();
  }

  function scheduleAllSpkSelectBlur(sel) {
    clearAllSpkSelectBlur();
    allSpkBlurTimer = window.setTimeout(() => {
      allSpkBlurTimer = null;
      if (document.activeElement === sel) sel.blur();
    }, 0);
    allSpkBlurRaf = window.requestAnimationFrame(() => {
      allSpkBlurRaf = 0;
      if (document.activeElement === sel) sel.blur();
    });
  }

  function renderFilterChips() {
    const chipsEl = container.querySelector("#rev-filter-chips");
    if (!chipsEl) return;
    const fc = state.filterCounts || {};
    const chip = (key, label) =>
      `<button class="filter-chip ${state.filter === key ? "is-active" : ""}" data-filter="${key}" type="button">${label} <span class="filter-chip-count mono" data-fc="${key}">${fc[key] ?? 0}</span></button>`;

    if (state.seedMode) {
      chipsEl.innerHTML = chip("all", "全部候选") + chip("seeds", "已选种子");
    } else if (svc.isSpeakerAttributionView()) {
      chipsEl.innerHTML =
        chip("all", "全部") +
        chip("unreviewed", "未标记") +
        chip("correct", "已确认人物") +
        chip("rejected", "重叠/剔除") +
        chip("partial", "部分") +
        chip("borderline", "边界抽检");
    } else {
      chipsEl.innerHTML =
        chip("all", "全部") +
        chip("unreviewed", "未审") +
        chip("correct", "目标") +
        chip("rejected", "非目标/剔除") +
        chip("partial", "部分") +
        chip("borderline", "边界抽检");
    }
  }

  function openAllSpkSelectPicker({ warnIfEmpty = true } = {}) {
    if (!svc.seg()) return false;
    if (!svc.isBatchStructureEditable()) {
      if (warnIfEmpty) toast.warn(svc.structEditLockHint());
      return false;
    }
    const sel = container.querySelector("#rev-allspk-select");
    if (!sel) return false;
    if (sel.disabled || !svc.concreteSpeakers().length) {
      if (warnIfEmpty) toast.info("当前批次暂无可选具体人物", 1800);
      return false;
    }
    clearAllSpkSelectBlur();
    sel.focus();
    try {
      sel.showPicker?.();
    } catch {
      // ignore showPicker restriction
    }
    return true;
  }

  function handleAllSpkConfirmAction() {
    const seg = svc.seg();
    if (!seg) return;
    if (svc.isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }
    const rev = svc.rev(seg);
    if (svc.hasConcreteSpeakerAttribution(seg, rev)) {
      svc.actions.assignOrConfirmSpeakerInAllView(seg.speaker_label);
      return;
    }
    if (!svc.isBatchStructureEditable()) {
      toast.warn(svc.structEditLockHint());
      return;
    }
    openAllSpkSelectPicker({ warnIfEmpty: false });
    toast.info(svc.concreteSpeakers().length ? "请先在下拉框中选择归属人物" : "当前批次暂无可选具体人物", 1800);
  }

  function syncDecisionGridState(seg = svc.seg(), { allowRender = true } = {}) {
    const rev = svc.rev(seg) || {};
    if (state.seedMode) {
      container.querySelectorAll("#rev-decision-grid [data-seed-action]").forEach((btn) => {
        const want = btn.dataset.seedAction === "keep";
        btn.classList.toggle("is-selected", Boolean(seg && svc.seed.isEffectiveSeed(seg)) === want);
      });
      return;
    }
    if (svc.isSpeakerAttributionView()) {
      let pad = container.querySelector("#rev-allspk-pad");
      if (!pad && allowRender) {
        renderDecisionGrid();
        pad = container.querySelector("#rev-allspk-pad");
      }
      if (pad) {
        const hasAttr = svc.hasConcreteSpeakerAttribution(seg, rev);
        const activeSpk = svc.attributedActiveSpeakerInAllView(seg, rev);
        const curSpk = hasAttr ? String(seg.speaker_label).trim() : "";
        const isPartial = rev.label === "partial";
        pad.classList.toggle("is-active", Boolean(activeSpk));
        pad.classList.toggle("is-unattributed", !hasAttr);

        const confirmBtn = pad.querySelector("[data-allspk-confirm]");
        const statusEl = pad.querySelector(".allspk-status-text");
        if (statusEl) statusEl.textContent = activeSpk ? "✓ 已归属" : hasAttr ? "确认归属" : "未归属";
        if (confirmBtn) {
          confirmBtn.title = activeSpk
            ? isPartial
              ? `当前已归属「${activeSpk}」并含部分混入（如需去掉混入请点「清除混入」）`
              : `已确认为「${activeSpk}」（再次按 1 或点击可取消确认）`
            : hasAttr
            ? `确认归属为「${curSpk}」（快捷键 1）`
            : "当前未归属具体人物，请按 1/2 或在下方下拉框选择人物";
        }

        const sel = pad.querySelector("#rev-allspk-select");
        const pickBtn = pad.querySelector("[data-allspk-pick]");
        const structEditable = svc.isBatchStructureEditable();
        const structHint = svc.structEditLockHint();
        const locked = svc.cmd.isInteractionLocked();
        if (pickBtn) {
          pickBtn.disabled = locked || !structEditable;
          pickBtn.title = !structEditable && state.detail ? structHint : "按 2 或点击展开人物下拉框";
        }
        if (sel) {
          const speakers = svc.concreteSpeakers();
          const hasConcreteList = speakers.length > 0;
          Array.from(sel.options).forEach((opt) => {
            if (opt.dataset.fallbackSpk === "1" && (!hasAttr || opt.value !== curSpk)) opt.remove();
          });
          const placeholder = Array.from(sel.options).find((o) => o.value === "");
          if (!hasAttr) {
            const placeholderText = hasConcreteList ? "未归属 · 请选择人物" : "未归属 · 暂无可选人物";
            if (!placeholder) {
              const opt = document.createElement("option");
              opt.value = "";
              opt.disabled = true;
              opt.textContent = placeholderText;
              sel.insertBefore(opt, sel.firstChild);
            } else if (placeholder.textContent !== placeholderText) {
              placeholder.textContent = placeholderText;
            }
            sel.disabled = !hasConcreteList || locked || !structEditable;
            sel.value = "";
          } else {
            if (placeholder) placeholder.remove();
            if (!Array.from(sel.options).some((o) => o.value === curSpk)) {
              const opt = document.createElement("option");
              opt.value = curSpk;
              opt.dataset.fallbackSpk = "1";
              opt.textContent = curSpk;
              sel.appendChild(opt);
            }
            sel.disabled = locked || !structEditable;
            if (sel.value !== curSpk) sel.value = curSpk;
          }
          sel.title = !structEditable && state.detail ? structHint : "";
        }
      }
    }
    container.querySelectorAll("#rev-decision-grid [data-label]").forEach((btn) => {
      btn.classList.toggle("is-active", Boolean(rev.label) && btn.dataset.label === rev.label);
    });
  }

  function renderDecisionPadsHtml(list, activeLabel) {
    return list
      .map(
        (d) => `
          <button class="decision-pad ${Boolean(activeLabel) && activeLabel === d.label ? "is-active" : ""}" data-label="${d.label}" type="button">
            <div class="decision-pad-top">
              <span class="kbd">${d.key}</span>
              <span class="decision-pad-dot" aria-hidden="true"></span>
            </div>
            <div class="decision-pad-label">${d.text}</div>
          </button>`
      )
      .join("");
  }

  function renderDecisionGrid() {
    const grid = container.querySelector("#rev-decision-grid");
    if (!grid) return;
    const allSpkMode = !state.seedMode && svc.isSpeakerAttributionView();
    grid.classList.toggle("is-seed-grid", state.seedMode);
    grid.classList.toggle("is-all-speakers-grid", allSpkMode);

    const seg = svc.seg();
    const rev = svc.rev(seg) || {};
    if (state.seedMode) {
      const segIsSeed = Boolean(seg && svc.seed.isEffectiveSeed(seg));
      grid.innerHTML = `
        <button class="decision-pad ${segIsSeed ? "is-selected" : ""}" data-seed-action="keep" type="button">
          <div class="decision-pad-top"><span class="kbd">1</span><span class="decision-pad-dot" aria-hidden="true"></span></div>
          <div class="decision-pad-label">设为种子</div>
        </button>
        <button class="decision-pad ${seg && !segIsSeed ? "is-selected" : ""}" data-seed-action="remove" type="button">
          <div class="decision-pad-top"><span class="kbd">2</span><span class="decision-pad-dot" aria-hidden="true"></span></div>
          <div class="decision-pad-label">移出种子</div>
        </button>
      `;
      return;
    }
    if (allSpkMode) {
      const hasAttr = svc.hasConcreteSpeakerAttribution(seg, rev);
      const activeSpk = svc.attributedActiveSpeakerInAllView(seg, rev);
      const curSpk = hasAttr ? String(seg.speaker_label).trim() : "";
      const speakers = svc.concreteSpeakers();
      const placeholderOption = !hasAttr
        ? `<option value="" disabled selected>${speakers.length ? "未归属 · 请选择人物" : "未归属 · 暂无可选人物"}</option>`
        : "";
      const speakerOptions = speakers
        .map((s) => {
          const cnt = s.reviewable_count ?? s.accepted_count ?? 0;
          const isSel = hasAttr && s.speaker_label === curSpk;
          return `<option value="${escapeHtml(s.speaker_label)}"${isSel ? " selected" : ""}>${escapeHtml(s.speaker_label)} (${cnt}句)</option>`;
        })
        .join("");
      const fallbackOption =
        hasAttr && !speakers.some((s) => s.speaker_label === curSpk)
          ? `<option value="${escapeHtml(curSpk)}" data-fallback-spk="1" selected>${escapeHtml(curSpk)}</option>`
          : "";
      const statusText = activeSpk ? "✓ 已归属" : hasAttr ? "确认归属" : "未归属";
      const speakerPadHtml = `
        <div class="decision-pad allspk-speaker-pad${activeSpk ? " is-active" : ""}${!hasAttr ? " is-unattributed" : ""}" id="rev-allspk-pad">
          <div class="allspk-pad-top">
            <button class="allspk-confirm-trigger" data-allspk-confirm="1" type="button">
              <span class="kbd">1</span>
              <span class="allspk-status-text">${statusText}</span>
            </button>
            <button class="allspk-pick-trigger" data-allspk-pick="1" type="button" title="按 2 或点击展开人物下拉框">
              <span class="kbd">2</span>
              <span>选人物</span>
            </button>
          </div>
          <select class="select allspk-speaker-select" id="rev-allspk-select" aria-label="选择归属人物"${!speakers.length && !hasAttr ? " disabled" : ""}>
            ${placeholderOption}${speakerOptions}${fallbackOption}
          </select>
        </div>
      `;
      grid.innerHTML = speakerPadHtml + renderDecisionPadsHtml(defectDecisions, rev.label);
      syncDecisionGridState(seg, { allowRender: false });
      return;
    }
    grid.innerHTML = renderDecisionPadsHtml(DECISIONS, rev.label);
  }

  function renderSpeakerStrip() {
    svc.seed.syncTrustMainButton();
    const strip = container.querySelector("#rev-speaker-strip");
    const caps = container.querySelector("#rev-speaker-capsules");
    const acts = container.querySelector("#rev-speaker-actions");
    const renameBtn = container.querySelector("#spk-rename-btn");
    const mergeBtn = container.querySelector("#spk-merge-btn");
    const seedsBtn = container.querySelector("#spk-seeds-btn");
    const speakers = (state.detail?.speakers || []).filter((s) => s.speaker_label);
    const segs = state.detail?.segments || [];

    if (!speakers.length && !segs.length) {
      strip.classList.add("is-hidden");
      return;
    }

    strip.classList.remove("is-hidden");
    const totalClips = segs.length;

    if (!speakers.length) {
      const singleName = (state.detail?.default_speaker_name || "").trim() || "target";
      const totalDur = segs.reduce((sum, s) => sum + getEffectiveSegmentDuration(s), 0);
      caps.innerHTML = `
        <button class="speaker-capsule is-active" data-spk="" type="button" title="${escapeHtml(singleName)} · ${totalClips} 句 · ${formatDuration(totalDur)}">
          <span>${escapeHtml(singleName)}</span>
          <span class="speaker-capsule-meta mono">${totalClips}句 · ${formatDuration(totalDur)}</span>
        </button>
      `;
      acts.classList.remove("is-hidden");
      renameBtn.classList.add("is-hidden");
      mergeBtn.classList.add("is-hidden");
      seedsBtn.classList.remove("is-hidden");
      svc.syncSpeakerActionButtons();
    } else {
      const allPill = `
        <button class="speaker-capsule ${state.speakerFilterMode === "all" ? "is-active" : ""}" data-spk="" data-spk-mode="all" type="button">
          <span>全部人物</span>
          <span class="speaker-capsule-meta mono">(${totalClips})</span>
        </button>
      `;
      const spkPills = speakers
        .map((s) => {
          const label = s.speaker_label;
          const active = state.speakerFilterMode === "speaker" && state.selectedSpeakerName === label;
          const isMinor = label === "_minor_speakers" || s.kind === "minor";
          const cnt = s.reviewable_count ?? s.accepted_count ?? 0;
          const dur = s.reviewable_duration ?? s.total_duration ?? 0;
          return `
            <button class="speaker-capsule ${active ? "is-active" : ""} ${isMinor ? "is-minor" : ""}" data-spk="${escapeHtml(label)}" data-spk-mode="speaker" type="button" title="${escapeHtml(label)} · ${cnt} 句 · ${formatDuration(dur)}">
              <span>${escapeHtml(label)}</span>
              <span class="speaker-capsule-meta mono">${cnt}句 · ${formatDuration(dur)}</span>
            </button>
          `;
        })
        .join("");

      const remSegs = svc.remainingSegments(segs);
      const remainingPill = remSegs.length
        ? (() => {
            const remCnt = remSegs.length;
            const remDur = remSegs.reduce((sum, s) => sum + getEffectiveSegmentDuration(s), 0);
            const active = state.speakerFilterMode === "unassigned";
            return `
              <button class="speaker-capsule ${active ? "is-active" : ""} is-minor" data-spk="" data-spk-mode="unassigned" type="button" title="剩余未归属 · ${remCnt} 句 · ${formatDuration(remDur)}">
                <span>剩余未归属</span>
                <span class="speaker-capsule-meta mono">${remCnt}句 · ${formatDuration(remDur)}</span>
              </button>
            `;
          })()
        : "";

      caps.innerHTML = allPill + spkPills + remainingPill;
      const hasValidSpeaker = speakers.some((s) => s.speaker_label !== "_minor_speakers" && s.kind !== "minor");
      const hasActive = state.speakerFilterMode !== "all";
      acts.classList.toggle("is-hidden", !hasActive && !hasValidSpeaker);
      renameBtn.classList.toggle("is-hidden", !hasActive);
      mergeBtn.classList.toggle("is-hidden", !hasActive);
      seedsBtn.classList.remove("is-hidden");
      svc.syncSpeakerActionButtons();
    }

    seedsBtn.textContent = state.seedMode ? "退出选种" : "导出参考种子";
    seedsBtn.classList.toggle("btn-accent-soft", state.seedMode);
    seedsBtn.classList.toggle("btn-ghost", !state.seedMode);

    syncSpeakerStripFade();
    window.requestAnimationFrame(syncSpeakerStripFade);
  }

  function syncSpeakerStripFade() {
    const caps = container.querySelector("#rev-speaker-capsules");
    if (!caps) return;
    caps.classList.toggle("has-fade-left", caps.scrollLeft > 2);
    caps.classList.toggle("has-fade-right", caps.scrollLeft + caps.clientWidth < caps.scrollWidth - 2);
  }

  function getSegmentCoreDuration(seg) {
    if (!seg) return 0;
    if (
      seg.context?.available &&
      Number.isFinite(Number(seg.context.core_start)) &&
      Number.isFinite(Number(seg.context.core_end))
    ) {
      const d = Number(seg.context.core_end) - Number(seg.context.core_start);
      if (d > 0) return d;
    }
    return Number(seg.duration || 0);
  }

  function getEffectiveSegmentDuration(seg) {
    const coreDur = getSegmentCoreDuration(seg);
    if (coreDur <= 0) return 0;
    const adj = svc.rev(seg)?.boundary_adjust;
    if (!adj || typeof adj !== "object") return coreDur;
    const lDel = Number(adj.left_delta || 0);
    const rDel = Number(adj.right_delta || 0);
    if (Math.abs(lDel) <= 1e-4 && Math.abs(rDel) <= 1e-4) return coreDur;
    return Math.max(0.05, coreDur - lDel + rDel);
  }

  function resolvePadForSegment(seg, leftDelta, rightDelta) {
    const ctxInfo = seg?.context;
    if (!ctxInfo || !ctxInfo.available || !ctxInfo.stem_path) return 0;
    const maxPad = Number.isFinite(Number(ctxInfo.max_pad)) ? Math.max(0, Number(ctxInfo.max_pad)) : 30.0;
    const defaultPad = Number.isFinite(Number(ctxInfo.default_pad)) ? Math.max(0, Number(ctxInfo.default_pad)) : 0.8;
    const preferred = Math.min(maxPad, state.contextPadCustomized ? state.contextPad : defaultPad);

    const outwardNeed = Math.max(leftDelta < 0 ? Math.abs(leftDelta) : 0, rightDelta > 0 ? Math.abs(rightDelta) : 0);
    if (outwardNeed <= preferred + 1e-4) return Number(preferred.toFixed(2));

    const expanded = outwardNeed <= 0.8 ? 0.8 : outwardNeed <= 1.5 ? 1.5 : outwardNeed <= 3.0 ? 3.0 : Math.ceil(outwardNeed);
    return Number(Math.min(maxPad, Math.max(outwardNeed, expanded)).toFixed(2));
  }

  function updateBoundaryReadout(leftDelta, rightDelta, seg = svc.seg()) {
    const lDel = Number(leftDelta) || 0;
    const rDel = Number(rightDelta) || 0;
    const hasBounds = Math.abs(lDel) > 1e-4 || Math.abs(rDel) > 1e-4;

    const labelEl = container.querySelector("#wave-boundary-label");
    if (labelEl) {
      labelEl.textContent = formatBoundaryStatus(lDel, rDel);
      labelEl.classList.toggle("is-modified", hasBounds);
    }

    const resetBtn = container.querySelector("#tp-reset-bounds");
    if (resetBtn) {
      resetBtn.disabled = !hasBounds || svc.cmd.isInteractionLocked();
      resetBtn.classList.toggle("is-modified", hasBounds);
    }

    const segPath = seg ? seg.path || seg.file || seg.audio_file || "" : "";
    const deckMatchesSeg = Boolean(segPath && deck.path === segPath && deck.duration > 0);
    const coreDur = deckMatchesSeg ? deck.duration : getSegmentCoreDuration(seg);
    const activeDur = Math.max(0, coreDur - lDel + rDel);
    const durPill = container.querySelector("#deck-dur");
    if (durPill) {
      durPill.textContent =
        hasBounds && coreDur > 0 ? `${activeDur.toFixed(2)}s (原 ${coreDur.toFixed(2)}s)` : `${coreDur.toFixed(2)}s`;
      durPill.classList.toggle("pill-amber", hasBounds);
    }
  }

  function renderContextControls(seg) {
    const barEl = container.querySelector("#wave-context-bar");
    const unavailEl = container.querySelector("#wave-context-unavail");
    const hasCtx = Boolean(seg?.context?.available && seg.context.stem_path);

    barEl.classList.toggle("is-hidden", !hasCtx);
    if (unavailEl) unavailEl.classList.add("is-hidden");
    if (!hasCtx) return;

    const maxPad = Number.isFinite(Number(seg.context.max_pad)) ? Math.max(0, Number(seg.context.max_pad)) : 30.0;
    const curPad = Math.max(0, Math.min(maxPad, Number(state.activeContextPad) || 0));

    const inputEl = container.querySelector("#wave-pad-input");
    if (inputEl) {
      inputEl.max = String(maxPad);
      if (document.activeElement !== inputEl) inputEl.value = formatPadValue(curPad);
    }

    const decBtn = container.querySelector("#wave-pad-dec");
    const incBtn = container.querySelector("#wave-pad-inc");
    if (decBtn) decBtn.disabled = curPad <= 1e-4;
    if (incBtn) incBtn.disabled = curPad >= maxPad - 1e-4;

    container.querySelectorAll("#wave-context-presets [data-pad]").forEach((btn) => {
      const pVal = Number(btn.dataset.pad);
      const disabled = pVal > maxPad + 1e-4;
      btn.disabled = disabled;
      btn.classList.toggle("is-active", !disabled && Math.abs(curPad - pVal) < 1e-4);
    });
  }

  function loadSegmentIntoDeck(seg, { autoPlay = false } = {}) {
    if (!seg) {
      deck.setNeighbors([]);
      deck.load({ path: "" });
      return;
    }
    const rev = svc.rev(seg) || {};
    const adj = rev.boundary_adjust && typeof rev.boundary_adjust === "object" ? rev.boundary_adjust : {};
    deck.load({
      path: seg.path || seg.file || seg.audio_file,
      durationHint: seg.duration || 0,
      context: seg.context || null,
      contextPad: state.activeContextPad,
      leftDelta: Number(adj.left_delta || 0),
      rightDelta: Number(adj.right_delta || 0),
      intervals: svc.getIntervals(rev),
      autoPlay: Boolean(autoPlay && store.activeView === "review"),
    });
    deck.setNeighbors(svc.computeDeckNeighbors(seg));
  }

  function setContextPad(rawPad, { forceReload = false } = {}) {
    if (svc.cmd.isInteractionLocked()) return;
    const seg = svc.seg();
    if (!seg || !seg.context?.available || !seg.context.stem_path) return;
    const ctxInfo = seg.context;
    const maxPad = Number.isFinite(Number(ctxInfo.max_pad)) ? Math.max(0, Number(ctxInfo.max_pad)) : 30.0;
    const parsed = Number(rawPad);
    const inputEl = container.querySelector("#wave-pad-input");
    if (!Number.isFinite(parsed) || String(rawPad).trim() === "") {
      if (inputEl) inputEl.value = formatPadValue(state.activeContextPad);
      renderContextControls(seg);
      return;
    }

    const targetPad = Number(Math.max(0, Math.min(maxPad, parsed)).toFixed(2));
    if (!forceReload && Math.abs(targetPad - state.activeContextPad) < 1e-4) {
      if (inputEl) inputEl.value = formatPadValue(targetPad);
      state.contextPad = targetPad;
      state.contextPadCustomized = true;
      state.activeContextPad = targetPad;
      renderContextControls(seg);
      return;
    }

    const ordStr = String(seg.ordinal);
    const rev = state.reviews[ordStr];
    const adj = rev?.boundary_adjust && typeof rev.boundary_adjust === "object" ? rev.boundary_adjust : null;
    let lDel = Number(adj?.left_delta || 0);
    let rDel = Number(adj?.right_delta || 0);

    const coreStart = Math.max(0, Number(ctxInfo.core_start) || 0);
    const coreEnd = Math.max(coreStart, Number(ctxInfo.core_end) || coreStart + Number(seg.duration || 0));
    const stemDur = Math.max(coreEnd, Number(ctxInfo.stem_duration) || coreEnd);
    const baseDur = coreEnd > coreStart ? coreEnd - coreStart : Number(deck.duration) || Number(seg.duration) || 0;
    const newEffPadLeft = Math.min(targetPad, coreStart);
    const newEffPadRight = Math.min(targetPad, Math.max(0, stemDur - coreEnd));

    const clampedL = lDel < -newEffPadLeft - 1e-4 ? -newEffPadLeft : lDel;
    const clampedR = rDel > newEffPadRight + 1e-4 ? newEffPadRight : rDel;
    const wasClamped = Math.abs(clampedL - lDel) > 1e-4 || Math.abs(clampedR - rDel) > 1e-4;
    const nextL = Math.abs(clampedL) <= 1e-4 ? 0 : Number(clampedL.toFixed(4));
    const nextR = Math.abs(clampedR) <= 1e-4 ? 0 : Number(clampedR.toFixed(4));

    const abortShrink = (msg) => {
      if (inputEl) inputEl.value = formatPadValue(state.activeContextPad);
      renderContextControls(seg);
      toast.warn(msg);
    };

    if (wasClamped && rev && svc.isRegroupPending()) {
      abortShrink(`${REGROUP_PENDING_HINT}，无法缩小窗口收敛已有扩展边界`);
      return;
    }

    const clampedEffEnd = baseDur + nextR;
    const clampedEffDur = clampedEffEnd - nextL;
    if (wasClamped && rev && !(nextL < clampedEffEnd && clampedEffDur >= 0.20 - 1e-6)) {
      abortShrink("缩小窗口后边界收敛将使有效时长不足 0.20 秒或发生倒置，请先调整边界或放宽窗口");
      return;
    }

    if (wasClamped && rev && rev.label === "partial" && !hasValidKeepSegment(baseDur, svc.getIntervals(rev), nextL, clampedEffEnd)) {
      abortShrink("缩小窗口后边界收敛将使部分混入有效保留段不足 0.35 秒，请先清除混入或放宽窗口");
      return;
    }

    if (inputEl) inputEl.value = formatPadValue(targetPad);
    state.contextPad = targetPad;
    state.contextPadCustomized = true;
    state.activeContextPad = targetPad;

    if (wasClamped && rev) {
      svc.undo.pushUndo([ordStr]);
      const prevSig = svc.stt.editSignature(rev);
      lDel = nextL;
      rDel = nextR;
      if (lDel === 0 && rDel === 0) {
        svc.stt.cancelAuto(seg);
        delete rev.boundary_adjust;
      } else {
        rev.boundary_adjust = { left_delta: lDel, right_delta: rDel };
      }
      const nextSig = svc.stt.editSignature(rev);
      if (prevSig !== nextSig) svc.stt.invalidateEditTextForSigChange(rev, seg);
      if (!svc.hasDraftPayload(rev)) delete state.reviews[ordStr];
      if (lDel === 0 && rDel === 0 && state.reviews[ordStr]?.label !== "partial") {
        svc.stt.clearPendingEdit(seg);
      }
      svc.sync.markDirty(seg.ordinal);
      svc.list.rebuildFiltered(true);
      svc.sync.scheduleSave(150);
      if (lDel !== 0 || rDel !== 0 || state.reviews[ordStr]?.label === "partial") {
        svc.stt.scheduleAutoEdit(seg);
      } else if (prevSig && !nextSig) {
        svc.stt.scheduleAutoRawIfEmpty(seg);
      }
      toast.info(
        `窗口已调至 ${targetPad > 0 ? `±${formatPadValue(targetPad)}s` : "仅片段"}，超出范围的边界已收敛（Ctrl+Z 可撤销）`
      );
      if (prevSig !== nextSig && state.reviews[ordStr]?.label === "partial") {
        svc.partial.warnIfPartialTextCountMismatch(
          state.reviews[ordStr],
          baseDur,
          svc.getIntervals(state.reviews[ordStr]),
          lDel,
          baseDur + rDel
        );
      }
    }

    renderDeck();
    loadSegmentIntoDeck(seg, { autoPlay: false });
    svc.prefetchNextSegmentAudio?.(state.currentSegIndex);
    if (wasClamped && !seg.video_is_clip && state.videoPreviewEnabled) {
      svc.video.syncVideoSource(seg);
    }
  }

  function syncIdleSaveIndicator() {
    if (!svc.sync.hasSaveTimer() && svc.sync.pendingSaves === 0) {
      if (svc.sync.isDirty()) svc.setSaveIndicator("error", "存在未保存标注");
      else svc.setSaveIndicator("", "就绪");
    }
  }

  function clearCurrentSelection() {
    if (state.inlineEditOrd !== null) svc.list.commitInlineEdit({ rerender: false });
    svc.ops.closeWaveCtxMenu();
    if (svc.sync.hasSaveTimer() || svc.sync.isDirty()) svc.sync.saveNow(true, { commitInline: true });
    state.currentSegIndex = -1;
    state.hoveredNeighborSegIdx = -1;
    svc.cancelAudioPrefetch?.();
    svc.sync.clearTranscriptDirty();
    deck.setNeighbors([]);
    deck.load({ path: "" });
    svc.video.syncVideoSource(null);
    renderDeck();
    svc.ops.renderSpanBar();
    syncIdleSaveIndicator();
  }

  function syncSelectionToFiltered({ autoPlay = false } = {}) {
    if (!state.filteredIndices.length) {
      if (state.currentSegIndex !== -1 || deck.path || deck.contextActive) {
        clearCurrentSelection();
      } else {
        renderDeck();
        svc.ops.renderSpanBar();
      }
      return;
    }
    if (!state.filteredIndices.includes(state.currentSegIndex)) {
      selectSegment(state.filteredIndices[0], autoPlay);
    } else {
      renderDeck();
      svc.ops.renderSpanBar();
    }
  }

  function syncActiveSegmentView(
    segIdx,
    { autoPlay = false, overridePad = null, keepFocusedTranscript = false, resetTranscriptDirty = true } = {}
  ) {
    const segs = state.detail?.segments || [];
    if (segIdx < 0 || segIdx >= segs.length) {
      state.currentSegIndex = -1;
      state.hoveredNeighborSegIdx = -1;
      svc.cancelAudioPrefetch?.();
      if (resetTranscriptDirty) svc.sync.clearTranscriptDirty();
      deck.setNeighbors([]);
      deck.load({ path: "" });
      svc.video.syncVideoSource(null);
      svc.list.renderVirtualRows();
      renderDeck();
      svc.ops.renderSpanBar();
      return;
    }

    state.currentSegIndex = segIdx;
    state.hoveredNeighborSegIdx = -1;
    if (resetTranscriptDirty) svc.sync.clearTranscriptDirty();
    if (state.selectedSegIndices.size === 0) state.lastAnchorSegIdx = segIdx;

    const seg = segs[segIdx];
    const rev = svc.rev(seg) || {};
    const adj = rev.boundary_adjust && typeof rev.boundary_adjust === "object" ? rev.boundary_adjust : {};
    const lDel = Number(adj.left_delta || 0);
    const rDel = Number(adj.right_delta || 0);

    if (overridePad !== null && Number.isFinite(Number(overridePad))) {
      const ctxInfo = seg?.context;
      if (ctxInfo && ctxInfo.available && ctxInfo.stem_path) {
        const maxPad = Number.isFinite(Number(ctxInfo.max_pad)) ? Math.max(0, Number(ctxInfo.max_pad)) : 30.0;
        state.activeContextPad = Number(Math.max(0, Math.min(maxPad, Number(overridePad))).toFixed(2));
      } else {
        state.activeContextPad = 0;
      }
    } else {
      state.activeContextPad = resolvePadForSegment(seg, lDel, rDel);
    }

    svc.list.scrollSegIntoView(segIdx);
    svc.list.renderVirtualRows();
    if (!keepFocusedTranscript) renderDeck();
    else svc.syncSegmentOpButtons();
    loadSegmentIntoDeck(seg, { autoPlay });
    svc.video.syncVideoSource(seg);
    svc.ops.renderSpanBar();
    svc.prefetchNextSegmentAudio?.(segIdx);

    if (seg.stt_pending) svc.setSaveIndicator("stt", "STT 识别中…");
    else syncIdleSaveIndicator();
  }

  function selectSegment(segIdx, autoPlay = true, { overridePad = null, force = false } = {}) {
    if (!force && svc.cmd.isInteractionLocked()) return;
    const segs = state.detail?.segments || [];
    if (segIdx < 0 || segIdx >= segs.length) return;
    if (state.inlineEditOrd !== null && Number(segs[segIdx]?.ordinal) !== state.inlineEditOrd) {
      svc.list.commitInlineEdit({ rerender: false });
    }
    svc.ops.closeWaveCtxMenu();
    if (svc.sync.hasSaveTimer() || svc.sync.isDirty()) svc.sync.saveNow(true);
    syncActiveSegmentView(segIdx, { autoPlay, overridePad });
  }

  function renderDeck() {
    const seg = svc.seg();
    const emptyEl = container.querySelector("#rev-deck-empty");
    const mainEl = container.querySelector("#rev-deck-main");
    if (!seg) {
      emptyEl.classList.remove("is-hidden");
      mainEl.classList.add("is-hidden");
      const emptyTitle = container.querySelector("#rev-deck-empty-title");
      const emptySub = container.querySelector("#rev-deck-empty-sub");
      const emptyBtn = container.querySelector("#rev-empty-import-btn");
      if (state.currentBatch) {
        if (emptyTitle) emptyTitle.textContent = "当前筛选条件下无可试听片段";
        if (emptySub) emptySub.textContent = "可切换上方人物胶囊或筛选标签查看其他片段。";
        if (emptyBtn) emptyBtn.classList.add("is-hidden");
      } else {
        if (emptyTitle) emptyTitle.textContent = "暂无可试听片段";
        if (emptySub) emptySub.textContent = "请先在左上角选择批次，或直接拖入本地音频文件夹导入。";
        if (emptyBtn) emptyBtn.classList.remove("is-hidden");
      }
      svc.renderSegmentLangPill(null, null);
      svc.video.syncVideoSource(null);
      svc.syncSegmentOpButtons();
      svc.stt.syncButton();
      return;
    }
    emptyEl.classList.add("is-hidden");
    mainEl.classList.remove("is-hidden");

    const rev = svc.rev(seg) || {};
    const blind = Boolean(store.settings.blind_mode);

    container.querySelector("#deck-ord").textContent = `#${svc.padOrd(seg.ordinal)}`;
    container.querySelector("#deck-filename").textContent = seg.filename || basename(seg.path);

    const spkPill = container.querySelector("#deck-spk-pill");
    if (seg.speaker_label && !(svc.isSpeakerAttributionView() && rev.label === "wrong")) {
      spkPill.textContent = seg.speaker_label;
      spkPill.classList.remove("is-hidden");
    } else {
      spkPill.classList.add("is-hidden");
    }

    const tele = container.querySelector("#deck-telemetry");
    if (blind) {
      tele.classList.add("is-hidden");
    } else {
      const diag = seg.row?.diagnostics || {};
      const qc = diag.acoustic_qc || {};
      const grade = qc.quality_grade || "—";
      const snr = qc.snr_db != null ? `${Number(qc.snr_db).toFixed(1)} dB` : "—";
      const score = seg.score != null ? Number(seg.score).toFixed(3) : "—";
      const viewTag =
        seg.view === "A" ? "主输出" : seg.view === "B" ? "边界抽检" : seg.view === "remaining" ? "其余单句" : "过滤项";
      tele.innerHTML = `
        <span class="pill ${grade === "Gold" ? "pill-amber" : grade === "Silver" ? "pill-info" : ""}">${escapeHtml(grade)}</span>
        <span>SNR ${escapeHtml(snr)}</span>
        <span class="telemetry-sep">·</span>
        <span>声纹分 ${escapeHtml(score)}</span>
        <span class="telemetry-sep">·</span>
        <span>${escapeHtml(viewTag)}</span>
      `;
      tele.classList.remove("is-hidden");
    }

    renderContextControls(seg);
    const adj = rev.boundary_adjust && typeof rev.boundary_adjust === "object" ? rev.boundary_adjust : {};
    updateBoundaryReadout(Number(adj.left_delta || 0), Number(adj.right_delta || 0), seg);

    const intervals = svc.getIntervals(rev);
    const hasPartial = rev.label === "partial" && intervals.length > 0;
    container.querySelector("#tp-keep-play").disabled = !hasPartial;
    container.querySelector("#tp-clear-partial").disabled = !hasPartial;

    const tagsEl = container.querySelector("#wave-interval-tags");
    if (hasPartial) {
      tagsEl.innerHTML =
        `<span class="muted">混入区间:</span>` +
        intervals
          .map(
            ([a, b], idx) =>
              `<span class="interval-tag mono">${Number(a).toFixed(2)}–${Number(b).toFixed(2)}s <button type="button" data-del-interval="${idx}" title="删除此区间">×</button></span>`
          )
          .join("");
    } else {
      tagsEl.innerHTML = `<span class="muted">未标记污染区间</span>`;
    }

    svc.renderSegmentLangPill(seg, rev);
    syncDecisionGridState(seg);
    const segPath = seg.path || seg.file || seg.audio_file || "";
    if (segPath && deck.path === segPath) {
      deck.setNeighbors(svc.computeDeckNeighbors(seg));
    }
    svc.syncSegmentOpButtons();
    svc.stt.syncButton();
  }

  function renderAll() {
    if (!state.currentBatch) {
      svc.cancelAudioPrefetch?.({ clearCache: true });
    }
    container.querySelector("#rev-blind-chk").checked = Boolean(store.settings.blind_mode);
    container.querySelector("#rev-autonext-chk").checked = Boolean(store.settings.auto_next_on_rate);
    svc.exportPanel.syncExportEdgeControls();
    svc.exportPanel.syncExportVideoState();
    renderSpeakerStrip();
    svc.seed.syncTrustMainButton();
    svc.llm.syncLlmCorrectButton();
    renderFilterChips();
    renderDecisionGrid();
    svc.exportPanel.renderExportFooter();
    svc.renderMultiSelectBar();
    svc.list.renderVirtualRows();
    renderDeck();
  }

  return {
    formatPadValue,
    formatBoundaryStatus,
    clearAllSpkSelectBlur,
    releaseAllSpkSelectFocus,
    scheduleAllSpkSelectBlur,
    renderFilterChips,
    openAllSpkSelectPicker,
    handleAllSpkConfirmAction,
    syncDecisionGridState,
    renderDecisionGrid,
    renderSpeakerStrip,
    syncSpeakerStripFade,
    getSegmentCoreDuration,
    getEffectiveSegmentDuration,
    resolvePadForSegment,
    updateBoundaryReadout,
    renderContextControls,
    loadSegmentIntoDeck,
    setContextPad,
    clearCurrentSelection,
    syncSelectionToFiltered,
    syncActiveSegmentView,
    selectSegment,
    renderDeck,
    renderAll,
  };
}
