/**
 * Voice Extractor Studio — Mastering Deck, Context Pad, Decision Grid & Speaker Strip Controller
 */

import { hasValidKeepSegment } from "../waveform.js";
import { segAudioIdentity } from "./undo_controller.js";
import { resolveSegmentAudioRel } from "./sync_store.js";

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

  let spkPickerEl = null;
  let spkPickerHeadEl = null;
  let spkPickerSearchEl = null;
  let spkPickerListEl = null;
  let spkPickerState = null;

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
        chip("rejected", "非目标/剔除") +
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

  function ensureSpeakerPicker() {
    if (spkPickerEl && document.body.contains(spkPickerEl)) return spkPickerEl;
    const el = document.createElement("div");
    el.className = "spk-picker-popover is-hidden";
    el.classList.add("spk-picker-popover", "is-hidden");
    el.id = "rev-spk-picker";
    el.setAttribute("role", "dialog");
    el.setAttribute("aria-label", "选择目标人物");

    const head = document.createElement("div");
    head.className = "spk-picker-head";
    el.appendChild(head);

    const searchWrap = document.createElement("div");
    searchWrap.className = "spk-picker-search-wrap";
    const searchInput = document.createElement("input");
    searchInput.className = "input input-sm spk-picker-search";
    searchInput.id = "rev-spk-picker-search";
    searchInput.type = "search";
    searchInput.autocomplete = "off";
    searchInput.spellcheck = false;
    searchInput.placeholder = "搜索人物名称…";
    searchInput.setAttribute("aria-label", "搜索目标人物");
    searchWrap.appendChild(searchInput);
    el.appendChild(searchWrap);

    const list = document.createElement("div");
    list.className = "spk-picker-list";
    list.id = "rev-spk-picker-list";
    list.setAttribute("role", "listbox");
    el.appendChild(list);

    const findPickerItemButton = (node) => {
      if (!node) return null;
      if (node.classList?.contains?.("spk-picker-item")) return node;
      const viaClosest = node.closest?.(".spk-picker-item");
      if (viaClosest) return viaClosest;
      for (let cur = node.parentElement; cur && cur !== el; cur = cur.parentElement) {
        if (cur.classList?.contains?.("spk-picker-item")) return cur;
      }
      return null;
    };

    const handlePickerKeyDown = (ev) => {
      if (!isSpeakerPickerOpen()) return;
      if (ev.key === "Escape") {
        ev.preventDefault();
        ev.stopPropagation();
        closeSpeakerPicker({ restoreFocus: true });
        return;
      }
      if (ev.key === "ArrowDown") {
        ev.preventDefault();
        ev.stopPropagation();
        moveSpeakerPickerHighlight(1);
        return;
      }
      if (ev.key === "ArrowUp") {
        ev.preventDefault();
        ev.stopPropagation();
        moveSpeakerPickerHighlight(-1);
        return;
      }
      if (ev.key === "Enter") {
        if (ev.isComposing || ev.keyCode === 229) return;
        ev.preventDefault();
        ev.stopPropagation();
        const focusedItemBtn = findPickerItemButton(ev.target);
        if (focusedItemBtn) {
          if (focusedItemBtn.disabled) return;
          const targetSpeaker = String(focusedItemBtn.dataset?.targetSpeaker || "").trim();
          if (targetSpeaker) confirmSpeakerPickerTarget(targetSpeaker);
          return;
        }
        confirmHighlightedSpeakerPickerItem();
      }
    };

    searchInput.addEventListener("input", () => {
      if (!spkPickerState) return;
      spkPickerState.query = String(searchInput.value || "");
      spkPickerState.highlightedIdx = -1;
      renderSpeakerPickerItems();
    });
    searchInput.addEventListener("keydown", handlePickerKeyDown);
    el.addEventListener("keydown", (ev) => {
      if (ev.target === searchInput) return;
      handlePickerKeyDown(ev);
    });

    document.body.appendChild(el);
    spkPickerEl = el;
    spkPickerHeadEl = head;
    spkPickerSearchEl = searchInput;
    spkPickerListEl = list;
    return el;
  }

  function isSpeakerPickerOpen() {
    return Boolean(spkPickerEl && spkPickerState && !spkPickerEl.classList.contains("is-hidden"));
  }

  function clearElementChildren(el) {
    if (!el) return;
    if (typeof el.replaceChildren === "function") {
      el.replaceChildren();
      return;
    }
    el.innerHTML = "";
    if (Array.isArray(el.children)) el.children.length = 0;
  }

  function closeSpeakerPicker({ restoreFocus = false } = {}) {
    const prevAnchor = spkPickerState?.anchorEl || null;
    spkPickerState = null;
    const activeEl = document.activeElement;
    if (activeEl) {
      let inPicker = activeEl === spkPickerSearchEl || activeEl === spkPickerEl;
      for (let node = activeEl; !inPicker && node; node = node.parentElement) {
        if (node === spkPickerEl) inPicker = true;
      }
      if (inPicker) activeEl.blur?.();
    }
    if (spkPickerEl) {
      spkPickerEl.classList.add("is-hidden");
    }
    clearElementChildren(spkPickerListEl);
    const pill = container.querySelector("#deck-spk-pill");
    if (pill) {
      pill.classList.remove("is-open");
      pill.setAttribute("aria-expanded", "false");
    }
    if (restoreFocus && prevAnchor && typeof prevAnchor.focus === "function" && !prevAnchor.disabled) {
      prevAnchor.focus();
    }
  }

  function isPickerTargetsStale() {
    const snap = spkPickerState?.snapshot;
    if (!snap || !Array.isArray(snap.targets) || !snap.targets.length) return false;
    const segByOrd = new Map(
      (state.detail?.segments || []).filter((s) => s && s.ordinal != null).map((s) => [Number(s.ordinal), s])
    );
    for (const t of snap.targets) {
      const live = segByOrd.get(Number(t.ordinal));
      if (!live) return true;
      const liveRel = resolveSegmentAudioRel(live);
      if (t.audioRel && liveRel !== t.audioRel) return true;
    }
    return false;
  }

  function closeSpeakerPickerIfStale({ batchChanged = false, structureChanged = false } = {}) {
    if (!isSpeakerPickerOpen()) return false;
    if (!batchChanged && !structureChanged && !isPickerTargetsStale()) return false;
    closeSpeakerPicker();
    toast.warn(
      batchChanged
        ? "当前批次已切换，已关闭人物改归菜单"
        : "当前批次结构已在后台刷新，已关闭人物改归菜单，请确认片段后重新选择",
      4200
    );
    return true;
  }

  function handleSpeakerPickerPointerDown(ev) {
    if (!isSpeakerPickerOpen()) return;
    for (let node = ev.target; node; node = node.parentElement) {
      if (node === spkPickerEl) return;
      if (spkPickerState?.anchorEl && node === spkPickerState.anchorEl) return;
    }
    if (spkPickerEl && (spkPickerEl.contains(ev.target) || ev.target?.closest?.("#rev-spk-picker") === spkPickerEl)) {
      return;
    }
    closeSpeakerPicker();
  }

  function computeOrderedPickerItems(query, currentSpeaker) {
    const concrete = svc.concreteSpeakers();
    const q = String(query || "").trim().toLowerCase();
    const filtered = q
      ? concrete.filter((s) => String(s.speaker_label || "").toLowerCase().includes(q))
      : concrete;
    const byLabel = new Map(filtered.map((s) => [s.speaker_label, s]));
    const recentOrder = Array.isArray(state.recentReassignSpeakers) ? state.recentReassignSpeakers : [];
    const ordered = [];
    const seen = new Set();
    for (const name of recentOrder) {
      const s = byLabel.get(name);
      if (!s || seen.has(name)) continue;
      seen.add(name);
      ordered.push({
        speaker: s,
        label: s.speaker_label,
        count: s.reviewable_count ?? s.accepted_count ?? 0,
        isRecent: true,
        isCurrent: Boolean(currentSpeaker && s.speaker_label === currentSpeaker),
      });
    }
    for (const s of filtered) {
      if (seen.has(s.speaker_label)) continue;
      seen.add(s.speaker_label);
      ordered.push({
        speaker: s,
        label: s.speaker_label,
        count: s.reviewable_count ?? s.accepted_count ?? 0,
        isRecent: false,
        isCurrent: Boolean(currentSpeaker && s.speaker_label === currentSpeaker),
      });
    }
    return ordered;
  }

  function syncSpeakerPickerHighlightDom() {
    if (!spkPickerListEl || !spkPickerState) return;
    const idx = spkPickerState.highlightedIdx;
    for (const [i, btn] of (spkPickerState.itemButtons || []).entries()) {
      const active = i === idx;
      btn.classList.toggle("is-highlighted", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
      if (active) btn.scrollIntoView?.({ block: "nearest" });
    }
  }

  function moveSpeakerPickerHighlight(delta) {
    if (!spkPickerState || !spkPickerState.items.length) return;
    const enabledIndices = [];
    for (let i = 0; i < spkPickerState.items.length; i++) {
      if (!spkPickerState.items[i].isCurrent) enabledIndices.push(i);
    }
    if (!enabledIndices.length) {
      spkPickerState.highlightedIdx = -1;
      syncSpeakerPickerHighlightDom();
      return;
    }
    const curPos = enabledIndices.indexOf(spkPickerState.highlightedIdx);
    const nextPos =
      curPos < 0
        ? delta >= 0
          ? 0
          : enabledIndices.length - 1
        : (curPos + delta + enabledIndices.length) % enabledIndices.length;
    spkPickerState.highlightedIdx = enabledIndices[nextPos];
    syncSpeakerPickerHighlightDom();
  }

  function confirmSpeakerPickerTarget(targetLabel) {
    if (!spkPickerState || !targetLabel) return;
    const { ordinals, mode, snapshot } = spkPickerState;
    closeSpeakerPicker();
    svc.actions.reassignSegmentsToSpeaker(ordinals, targetLabel, {
      clearSelection: mode === "batch",
      pickerSnapshot: snapshot,
    });
  }

  function confirmHighlightedSpeakerPickerItem() {
    if (!spkPickerState) return;
    const item = spkPickerState.items[spkPickerState.highlightedIdx];
    if (!item || item.isCurrent) return;
    confirmSpeakerPickerTarget(item.label);
  }

  function renderSpeakerPickerItems() {
    if (!spkPickerListEl || !spkPickerState) return;
    clearElementChildren(spkPickerListEl);

    const items = computeOrderedPickerItems(spkPickerState.query, spkPickerState.currentSpeaker);
    spkPickerState.items = items;
    spkPickerState.itemButtons = [];

    if (!items.length) {
      const empty = document.createElement("div");
      empty.className = "spk-picker-empty";
      empty.textContent = spkPickerState.query.trim() ? "未找到匹配的人物" : "当前批次暂无可选具体人物";
      spkPickerListEl.appendChild(empty);
      spkPickerState.highlightedIdx = -1;
      return;
    }

    if (
      spkPickerState.highlightedIdx < 0 ||
      spkPickerState.highlightedIdx >= items.length ||
      items[spkPickerState.highlightedIdx]?.isCurrent
    ) {
      spkPickerState.highlightedIdx = items.findIndex((it) => !it.isCurrent);
    }

    items.forEach((item, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      const btnClasses = [
        "spk-picker-item",
        item.isCurrent ? "is-current" : "",
        item.isRecent ? "is-recent" : "",
        idx === spkPickerState.highlightedIdx ? "is-highlighted" : "",
      ].filter(Boolean);
      btn.className = btnClasses.join(" ");
      btn.classList.add(...btnClasses);
      btn.setAttribute("role", "option");
      btn.setAttribute("aria-selected", idx === spkPickerState.highlightedIdx ? "true" : "false");
      btn.dataset.targetSpeaker = item.label;
      btn.disabled = item.isCurrent;
      if (item.isCurrent) btn.title = "当前片段已属于此人物";

      const left = document.createElement("span");
      left.className = "spk-picker-item-main";
      const nameSpan = document.createElement("span");
      nameSpan.className = "spk-picker-item-name truncate";
      nameSpan.textContent = item.label;
      left.appendChild(nameSpan);
      if (item.isRecent && !item.isCurrent) {
        const recentTag = document.createElement("span");
        recentTag.className = "spk-picker-recent-tag";
        recentTag.textContent = "最近";
        left.appendChild(recentTag);
      }
      btn.appendChild(left);

      const meta = document.createElement("span");
      meta.className = `spk-picker-item-meta mono${item.isCurrent ? " is-current-badge" : ""}`;
      meta.textContent = item.isCurrent ? "当前" : `${item.count}句`;
      btn.appendChild(meta);

      btn.addEventListener("click", (ev) => {
        ev.preventDefault();
        ev.stopPropagation();
        if (item.isCurrent) return;
        confirmSpeakerPickerTarget(item.label);
      });
      btn.addEventListener("pointerenter", () => {
        if (!spkPickerState || item.isCurrent) return;
        spkPickerState.highlightedIdx = idx;
        syncSpeakerPickerHighlightDom();
      });
      btn.addEventListener("focus", () => {
        if (!spkPickerState || item.isCurrent || btn.disabled) return;
        spkPickerState.highlightedIdx = idx;
        syncSpeakerPickerHighlightDom();
      });

      spkPickerListEl.appendChild(btn);
      spkPickerState.itemButtons.push(btn);
    });
  }

  function openSpeakerPicker({ mode = "single", ordinals = null, anchorEl = null } = {}) {
    if (!state.currentBatch || !state.detail || svc.cmd.isInteractionLocked()) return false;
    if (!svc.isBatchStructureEditable()) {
      toast.warn(svc.structEditLockHint());
      return false;
    }
    const concrete = svc.concreteSpeakers();
    if (!concrete.length) {
      toast.info("当前批次暂无可选具体人物", 1800);
      return false;
    }

    const segs = state.detail.segments || [];
    let targetOrdinals = [];
    if (Array.isArray(ordinals) && ordinals.length) {
      targetOrdinals = Array.from(new Set(ordinals.map(Number).filter((n) => Number.isInteger(n) && n >= 1))).sort(
        (a, b) => a - b
      );
    } else if (mode === "batch") {
      for (const idx of state.selectedSegIndices) {
        const s = segs[idx];
        if (s && s.ordinal != null && Number.isFinite(Number(s.ordinal))) targetOrdinals.push(Number(s.ordinal));
      }
      targetOrdinals = Array.from(new Set(targetOrdinals)).sort((a, b) => a - b);
    } else {
      const curSeg = svc.seg();
      if (curSeg && curSeg.ordinal != null) targetOrdinals = [Number(curSeg.ordinal)];
    }
    if (!targetOrdinals.length) return false;

    const segByOrd = new Map(segs.filter((s) => s && s.ordinal != null).map((s) => [Number(s.ordinal), s]));
    const targetSnapshots = [];
    const spkSet = new Set();
    let hasUnattributed = false;
    for (const ord of targetOrdinals) {
      const s = segByOrd.get(ord);
      if (!s) continue;
      targetSnapshots.push({
        ordinal: ord,
        audioRel: resolveSegmentAudioRel(s),
        identity: segAudioIdentity(s),
      });
      if (svc.isMinorSpeakerLabel(s.speaker_label, s.speaker_kind) || !String(s.speaker_label || "").trim()) {
        hasUnattributed = true;
      } else {
        spkSet.add(String(s.speaker_label).trim());
      }
    }
    if (!targetSnapshots.length) return false;
    const resolvedOrdinals = targetSnapshots.map((t) => t.ordinal);
    const currentSpeaker = !hasUnattributed && spkSet.size === 1 ? [...spkSet][0] : "";
    const hasAnyEnabled = concrete.some((s) => s.speaker_label !== currentSpeaker);
    if (!hasAnyEnabled) {
      toast.info("当前批次暂无其他可选人物", 1800);
      return false;
    }

    svc.ops.closeWaveCtxMenu();
    const resolvedAnchor =
      anchorEl ||
      (mode === "batch"
        ? container.querySelector("#rev-reassign-segs-btn")
        : container.querySelector("#deck-spk-pill"));

    const rawStructRev = state.detail?.structure_revision;
    const el = ensureSpeakerPicker();
    spkPickerState = {
      mode,
      ordinals: resolvedOrdinals,
      snapshot: {
        batchId: state.currentBatch,
        structureRevision:
          rawStructRev === undefined || rawStructRev === null || rawStructRev === "" ? null : rawStructRev,
        targets: targetSnapshots,
      },
      currentSpeaker,
      anchorEl: resolvedAnchor || null,
      query: "",
      highlightedIdx: -1,
      items: [],
      itemButtons: [],
    };

    if (spkPickerHeadEl) {
      spkPickerHeadEl.textContent =
        mode === "batch"
          ? `批量改归已选 ${resolvedOrdinals.length} 段到…`
          : `改归 #${svc.padOrd(resolvedOrdinals[0])} 到…`;
    }
    if (spkPickerSearchEl) {
      spkPickerSearchEl.value = "";
    }
    renderSpeakerPickerItems();

    el.style.visibility = "hidden";
    el.style.left = "0px";
    el.style.top = "0px";
    el.classList.remove("is-hidden");

    const rect = el.getBoundingClientRect?.() || { width: 256, height: 260 };
    const anchorRect = resolvedAnchor?.getBoundingClientRect?.() || { left: 16, top: 80, bottom: 108, width: 120, height: 28 };
    const margin = 8;
    const vw = Number(window.innerWidth) || 1280;
    const vh = Number(window.innerHeight) || 800;
    let left = Number(anchorRect.left) || margin;
    let top = (Number(anchorRect.bottom) || (Number(anchorRect.top) || 80) + (Number(anchorRect.height) || 28)) + 6;
    if (left + rect.width > vw - margin) {
      left = Math.max(margin, vw - rect.width - margin);
    }
    if (top + rect.height > vh - margin) {
      const above = (Number(anchorRect.top) || top) - rect.height - 6;
      top = above >= margin ? above : Math.max(margin, vh - rect.height - margin);
    }
    el.style.left = `${Math.round(left)}px`;
    el.style.top = `${Math.round(top)}px`;
    el.style.visibility = "";

    const pill = container.querySelector("#deck-spk-pill");
    if (pill && resolvedAnchor === pill) {
      pill.classList.add("is-open");
      pill.setAttribute("aria-expanded", "true");
    }
    spkPickerSearchEl?.focus?.();
    return true;
  }

  function handleAllSpkConfirmAction() {
    const seg = svc.seg();
    if (!seg) return;
    if (svc.isRegroupPending()) {
      toast.warn(REGROUP_PENDING_HINT);
      return;
    }
    const hasConcreteSegSpeaker = Boolean(
      !svc.isMinorSpeakerLabel(seg.speaker_label, seg.speaker_kind) && String(seg.speaker_label || "").trim()
    );
    if (hasConcreteSegSpeaker) {
      svc.actions.assignOrConfirmSpeakerInAllView(seg.speaker_label);
      return;
    }
    if (!svc.isBatchStructureEditable()) {
      toast.warn(svc.structEditLockHint());
      return;
    }
    if (!svc.concreteSpeakers().length) {
      toast.info("当前批次暂无可选具体人物", 1800);
      return;
    }
    openSpeakerPicker({
      mode: "single",
      ordinals: [seg.ordinal],
      anchorEl: container.querySelector("#deck-spk-pill"),
    });
    toast.info("未归属片段，请选择目标人物", 2200);
  }

  function syncDeckSpeakerPill(seg = svc.seg()) {
    const spkPill = container.querySelector("#deck-spk-pill");
    if (!spkPill) return;
    if (!seg) {
      spkPill.classList.add("is-hidden");
      spkPill.classList.remove("is-unattributed", "is-interactive", "is-open");
      spkPill.disabled = true;
      spkPill.setAttribute("aria-expanded", "false");
      return;
    }

    const rev = svc.rev(seg) || {};
    const hasMulti = svc.batchSpeakers().length > 0;
    const concrete = svc.concreteSpeakers();
    const hasConcreteSegSpk = Boolean(
      !svc.isMinorSpeakerLabel(seg.speaker_label, seg.speaker_kind) && String(seg.speaker_label || "").trim()
    );
    const curConcreteSpk = hasConcreteSegSpk ? String(seg.speaker_label).trim() : "";

    if (!hasMulti) {
      if (seg.speaker_label) {
        spkPill.textContent = seg.speaker_label;
        spkPill.classList.remove("is-hidden", "is-unattributed", "is-interactive", "is-open");
        spkPill.disabled = true;
        spkPill.title = String(seg.speaker_label);
      } else {
        spkPill.classList.add("is-hidden");
        spkPill.classList.remove("is-unattributed", "is-interactive", "is-open");
        spkPill.disabled = true;
        spkPill.title = "";
      }
      spkPill.setAttribute("aria-expanded", "false");
      return;
    }

    const displayName = hasConcreteSegSpk ? curConcreteSpk : "未归属";
    const locked = svc.cmd.isInteractionLocked();
    const structEditable = svc.isBatchStructureEditable();
    const hasTargetChoices = concrete.some((s) => s.speaker_label !== curConcreteSpk);
    const canPick = !locked && structEditable && hasTargetChoices;

    spkPill.classList.remove("is-hidden");
    spkPill.classList.add("is-interactive");
    spkPill.classList.toggle("is-unattributed", !hasConcreteSegSpk);
    spkPill.classList.toggle("is-rejected", Boolean(svc.isSpeakerAttributionView() && rev.label === "wrong"));
    spkPill.disabled = !canPick;
    if (!structEditable && state.detail) {
      spkPill.title = svc.structEditLockHint();
    } else if (locked) {
      spkPill.title = "正在处理片段操作，请稍候";
    } else if (!concrete.length) {
      spkPill.title = "当前批次暂无可选具体人物";
    } else if (!hasTargetChoices) {
      spkPill.title = "当前批次暂无其他可选人物";
    } else {
      spkPill.title = hasConcreteSegSpk
        ? `当前人物：${curConcreteSpk} · 点击或按 M 改归其他人物`
        : "未归属片段 · 点击或按 M 选择归属人物";
    }
    spkPill.innerHTML = `<span class="deck-spk-pill-name truncate">${escapeHtml(displayName)}</span><span class="deck-spk-pill-caret" aria-hidden="true">▾</span><span class="kbd deck-spk-pill-kbd" aria-hidden="true">M</span>`;
    spkPill.setAttribute("aria-expanded", isSpeakerPickerOpen() && spkPickerState?.anchorEl === spkPill ? "true" : "false");
  }

  function syncDecisionGridState(seg = svc.seg()) {
    const rev = svc.rev(seg) || {};
    if (state.seedMode) {
      container.querySelectorAll("#rev-decision-grid [data-seed-action]").forEach((btn) => {
        const want = btn.dataset.seedAction === "keep";
        btn.classList.toggle("is-selected", Boolean(seg && svc.seed.isEffectiveSeed(seg)) === want);
      });
      return;
    }
    const inAttrView = svc.isSpeakerAttributionView();
    const hasConcreteSegSpk = Boolean(
      seg && !svc.isMinorSpeakerLabel(seg.speaker_label, seg.speaker_kind) && String(seg.speaker_label || "").trim()
    );
    const curSpk = hasConcreteSegSpk ? String(seg.speaker_label).trim() : "";

    container.querySelectorAll("#rev-decision-grid [data-label]").forEach((btn) => {
      const lbl = btn.dataset.label;
      btn.classList.toggle("is-active", Boolean(rev.label) && lbl === rev.label);
      if (inAttrView && !svc.isRegroupPending()) {
        if (lbl === "correct") {
          btn.title = hasConcreteSegSpk
            ? rev.label === "correct"
              ? `已确认为「${curSpk}」（再次按 1 或点击可取消确认）`
              : `确认归属为「${curSpk}」（快捷键 1）`
            : "未归属片段，按 1 或点击将弹出人物选择菜单";
        } else if (lbl === "wrong") {
          btn.title =
            rev.label === "wrong"
              ? "已标为非目标/剔除（再次按 2 或点击可取消）"
              : "标为非目标/剔除（快捷键 2）";
        }
      }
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
    grid.classList.toggle("is-seed-grid", state.seedMode);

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
    grid.innerHTML = renderDecisionPadsHtml(DECISIONS, rev.label);
    syncDecisionGridState(seg);
  }

  function resolveValidDropTargetSpeaker(capEl, dragState = state.dragReassign) {
    if (!capEl || !dragState || dragState.batchId !== state.currentBatch) return "";
    if (svc.cmd.isInteractionLocked() || !svc.isBatchStructureEditable()) return "";
    const spkMode = capEl.dataset?.spkMode || "";
    const targetRole = String(capEl.dataset?.spk || "").trim();
    if (spkMode !== "speaker" || !targetRole) return "";
    if (svc.isMinorSpeakerLabel(targetRole) || capEl.classList?.contains("is-minor")) return "";
    if (dragState.allSameSpeaker && dragState.allSameSpeaker === targetRole) return "";
    return targetRole;
  }

  function markDragDropCandidates(active) {
    const caps = container.querySelector("#rev-speaker-capsules");
    if (!caps) return;
    caps.classList.toggle("is-drag-active", Boolean(active));
    caps.querySelectorAll(".speaker-capsule").forEach((cap) => {
      const valid = Boolean(active && resolveValidDropTargetSpeaker(cap));
      cap.classList.toggle("is-drop-candidate", valid);
      if (!active) {
        cap.classList.remove("is-drop-over");
        if (cap.dataset) delete cap.dataset.dropHint;
      }
    });
  }

  function clearDragReassignState() {
    state.dragReassign = null;
    markDragDropCandidates(false);
    container.querySelectorAll("#rev-vlist-spacer .vlist-row.is-dragging").forEach((row) => {
      row.classList.remove("is-dragging");
    });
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
      const prevSnap = { ...rev };
      const prevSig = svc.stt.editSignature(rev);
      lDel = nextL;
      rDel = nextR;
      const isZero = lDel === 0 && rDel === 0;
      if (isZero) {
        svc.stt.cancelAuto(seg);
        delete rev.boundary_adjust;
      } else {
        rev.boundary_adjust = { left_delta: lDel, right_delta: rDel };
      }
      const nextSig = svc.stt.editSignature(rev);
      const { sttKnownUnavailable, keptManualOnUnavailable } = svc.actions.reconcileBoundaryTextOnSigChange(
        seg,
        prevSnap,
        rev,
        { prevSig, nextSig, isZero }
      );
      if (!svc.hasDraftPayload(rev)) delete state.reviews[ordStr];
      if (isZero && state.reviews[ordStr]?.label !== "partial") {
        svc.stt.clearPendingEdit(seg);
      }
      const dirtySeq = svc.sync.markDirty(seg.ordinal);
      if (keptManualOnUnavailable) {
        svc.sync.markManualTextDirty(seg.ordinal, dirtySeq);
      }
      svc.list.rebuildFiltered(true);
      svc.sync.scheduleSave(150);
      if (sttKnownUnavailable && prevSig !== nextSig) {
        toast.warn(
          keptManualOnUnavailable
            ? "当前无可用语音识别引擎，已保留原人工校对稿，请手动核对或补录台词"
            : "当前无可用语音识别引擎，音频边界已变更，请手动核对或补录台词",
          5500
        );
      } else if (!isZero || state.reviews[ordStr]?.label === "partial") {
        svc.stt.scheduleAutoEdit(seg);
      } else if (prevSig && !nextSig && !keptManualOnUnavailable) {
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
    if (state.bottomTranscriptDirty) svc.list.commitBottomTranscriptEdit?.({ rerender: false });
    closeSpeakerPicker();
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
    if (state.bottomTranscriptDirty && Number(segs[segIdx]?.ordinal) !== state.bottomTranscriptOrd) {
      svc.list.commitBottomTranscriptEdit?.({ rerender: false });
    }
    closeSpeakerPicker();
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
      syncDeckSpeakerPill(null);
      svc.list.syncBottomTranscriptBar?.(null);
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

    syncDeckSpeakerPill(seg);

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
    svc.list.syncBottomTranscriptBar?.(seg);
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
    renderFilterChips,
    openSpeakerPicker,
    closeSpeakerPicker,
    closeSpeakerPickerIfStale,
    isSpeakerPickerOpen,
    handleSpeakerPickerPointerDown,
    handleAllSpkConfirmAction,
    syncDeckSpeakerPill,
    syncDecisionGridState,
    renderDecisionGrid,
    resolveValidDropTargetSpeaker,
    markDragDropCandidates,
    clearDragReassignState,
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
