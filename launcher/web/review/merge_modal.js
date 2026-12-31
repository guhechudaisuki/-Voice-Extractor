/**
 * Voice Extractor Studio — Multi-Batch Corpus Mastering & Merge Modal Controller
 */

import { buildMsOptions } from "./export_panel.js";

function buildExportableStatusMeta(item, { denom, withChecked = false, emptyTitle, fallbackTitle }) {
  const accepted = Math.max(0, Number(item.accepted_count ?? 0) || 0);
  const totalDenom = denom !== undefined ? denom : accepted;
  const hasReview = Boolean(item.has_review);
  const expReviewed =
    item.exportable_reviewed_count !== undefined && item.exportable_reviewed_count !== null
      ? Math.max(0, Number(item.exportable_reviewed_count) || 0)
      : hasReview
      ? accepted
      : 0;
  const expCount =
    item.exportable_count !== undefined && item.exportable_count !== null
      ? Math.max(0, Number(item.exportable_count) || 0)
      : hasReview
      ? expReviewed
      : accepted;

  const base = (checked, disabled, estCount, trustFallback, statusCls, statusText, statusTitle = "") => ({
    ...(withChecked ? { checked } : {}),
    disabled,
    estCount,
    trustFallback,
    statusCls,
    statusText,
    statusTitle,
  });

  if (hasReview && expReviewed > 0) {
    return base(true, false, expReviewed, false, "is-reviewed", `已审 ${expReviewed}/${totalDenom}句`);
  }
  if (!hasReview && expCount > 0) {
    return base(false, false, expCount, true, "is-fallback", `未审 · 信任主输出 ${expCount}句`, fallbackTitle);
  }
  if (hasReview && expReviewed === 0) {
    return base(false, true, 0, false, "is-empty", "已全排除 0句", emptyTitle);
  }
  return base(false, true, 0, false, "is-empty", "无可用片段");
}

export function resolveMergeBatchMeta(b, regroupPendingHint) {
  if (b?.regroup_pending === true) {
    return {
      checked: false,
      disabled: true,
      estCount: 0,
      trustFallback: false,
      statusCls: "is-empty",
      statusText: "待人物重整",
      statusTitle: regroupPendingHint,
    };
  }
  return buildExportableStatusMeta(b, {
    withChecked: true,
    emptyTitle: "该批次已标注片段均被排除，无可导出内容",
    fallbackTitle: "该批次尚未标注，勾选后合并时将自动按主输出导出",
  });
}

export function resolveMergeSpeakerMeta(s) {
  const accepted = Math.max(0, Number(s.accepted_count ?? 0) || 0);
  const reviewable = Math.max(0, Number(s.reviewable_count ?? 0) || 0);
  return buildExportableStatusMeta(s, {
    denom: accepted || reviewable || 0,
    emptyTitle: "该说话人已标注片段均被排除，无可导出内容",
    fallbackTitle: "该说话人尚未标注，勾选后合并时将自动按主输出导出",
  });
}

export function buildBatchSearchHaystack(b, batchModeLabels) {
  const batchName = String(b?.name || "");
  const modeTag = batchModeLabels[b?.mode] || (b?.has_speaker_tree ? "多角色" : "单角色");
  const parts = [batchName, modeTag];
  const dateMatch = batchName.match(/^(\d{4})(\d{2})(\d{2})/);
  if (dateMatch) {
    const [, yyyy, mm, dd] = dateMatch;
    parts.push(`${yyyy}-${mm}-${dd}`, `${yyyy}/${mm}/${dd}`, `${yyyy}.${mm}.${dd}`, `${mm}-${dd}`, `${mm}/${dd}`, `${mm}${dd}`);
  }
  return parts.join(" ").toLowerCase();
}

export function buildSpeakerSearchHaystack(s, isMinorSpeakerLabel) {
  const spkLabel = String(s?.speaker_label || "");
  const parts = [spkLabel];
  if (isMinorSpeakerLabel(spkLabel, s?.kind || "")) {
    parts.push("零散");
    if (spkLabel !== "_minor_speakers") parts.push("_minor_speakers");
  }
  return parts.join(" ").toLowerCase();
}

export function parseMergeSearchTokens(rawQuery) {
  const rawParts = String(rawQuery || "")
    .trim()
    .toLowerCase()
    .split(/\s+/)
    .filter(Boolean);
  return rawParts.map((raw) => {
    let alias = "";
    const zhFull = raw.match(/^(\d{4})年(\d{1,2})月(\d{1,2})[日号]?$/);
    const zhYm = !zhFull && raw.match(/^(\d{4})年(\d{1,2})月$/);
    const zhMd = !zhFull && !zhYm && raw.match(/^(\d{1,2})月(\d{1,2})[日号]?$/);
    const ymd = !zhFull && !zhYm && !zhMd && raw.match(/^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})$/);
    const md = !zhFull && !zhYm && !zhMd && !ymd && raw.match(/^(\d{1,2})[-/.](\d{1,2})$/);
    if (zhFull) {
      alias = `${zhFull[1]}-${zhFull[2].padStart(2, "0")}-${zhFull[3].padStart(2, "0")}`;
    } else if (zhYm) {
      alias = `${zhYm[1]}-${zhYm[2].padStart(2, "0")}`;
    } else if (zhMd) {
      alias = `${zhMd[1].padStart(2, "0")}-${zhMd[2].padStart(2, "0")}`;
    } else if (ymd) {
      const mo = Number(ymd[2]);
      const d = Number(ymd[3]);
      if (mo >= 1 && mo <= 12 && d >= 1 && d <= 31) {
        const norm = `${ymd[1]}-${ymd[2].padStart(2, "0")}-${ymd[3].padStart(2, "0")}`;
        if (norm !== raw) alias = norm;
      }
    } else if (md) {
      const mo = Number(md[1]);
      const d = Number(md[2]);
      if (mo >= 1 && mo <= 12 && d >= 1 && d <= 31) {
        const norm = `${md[1].padStart(2, "0")}-${md[2].padStart(2, "0")}`;
        if (norm !== raw) alias = norm;
      }
    }
    return { raw, alias };
  });
}

export function mergeTokenMatches(haystack, tok) {
  if (!haystack) return false;
  return haystack.includes(tok.raw) || (tok.alias !== "" && haystack.includes(tok.alias));
}

export function getMergeCheckMatchTargets(listEl, tokens, onlySelected) {
  if (!listEl || !tokens.length || onlySelected) return { kind: "", checkboxes: [] };
  const hitSpeakers = [];
  for (const group of listEl.querySelectorAll(".merge-folder-group:not(.is-empty):not(.is-filter-hidden)")) {
    if (!group.classList.contains("is-open")) continue;
    for (const item of group.querySelectorAll(".merge-speaker-item.is-search-hit:not(.is-filter-hidden)")) {
      const chk = item.querySelector('input[type="checkbox"][data-merge-kind="speaker"]');
      if (chk && !chk.disabled && !chk.checked) hitSpeakers.push(chk);
    }
  }
  if (hitSpeakers.length > 0) return { kind: "speaker", checkboxes: hitSpeakers };

  const hitSingles = [];
  for (const item of listEl.querySelectorAll(".merge-batch-item:not(.is-filter-hidden)")) {
    const chk = item.querySelector('input[type="checkbox"][data-merge-kind="batch"]');
    if (chk && !chk.disabled && !chk.checked) hitSingles.push(chk);
  }
  if (hitSingles.length > 0) return { kind: "batch", checkboxes: hitSingles };
  return { kind: "", checkboxes: [] };
}

export function collectMergeSelections(listEl) {
  const entries = [];
  const folderMap = new Map();
  let singleCount = 0;
  let speakerCount = 0;
  let estClips = 0;
  let fallbackCount = 0;
  const speakerModes = new Set();

  if (!listEl) {
    return { entries, singleCount, speakerCount, totalSources: 0, estClips, fallbackCount, speakerModes };
  }

  for (const chk of listEl.querySelectorAll('input[type="checkbox"]:checked')) {
    if (chk.disabled) continue;
    const kind = chk.dataset.mergeKind;
    const batchName = chk.dataset.batch || "";
    if (!batchName) continue;

    if (kind === "batch") {
      entries.push({ batch: batchName });
      singleCount++;
      estClips += Number(chk.dataset.estCount || 0) || 0;
      if (chk.dataset.trustFallback === "1") fallbackCount++;
    } else if (kind === "speaker") {
      const spk = chk.dataset.speaker || "";
      if (!spk) continue;
      let folderEntry = folderMap.get(batchName);
      if (!folderEntry) {
        folderEntry = { batch: batchName, speakers: [] };
        folderMap.set(batchName, folderEntry);
        entries.push(folderEntry);
      }
      folderEntry.speakers.push(spk);
      speakerCount++;
      estClips += Number(chk.dataset.estCount || 0) || 0;
      if (chk.dataset.trustFallback === "1") fallbackCount++;
      if (chk.dataset.batchMode) speakerModes.add(chk.dataset.batchMode);
    }
  }

  return {
    entries,
    singleCount,
    speakerCount,
    totalSources: singleCount + speakerCount,
    estClips,
    fallbackCount,
    speakerModes,
  };
}

export function createCorpusMergeController(svc) {
  const { container, state, ctx, BATCH_MODE_LABELS, REGROUP_PENDING_HINT } = svc;
  const { store, api, toast, modal, escapeHtml } = ctx;

  function renderMergeBatchNode(b) {
    const batchName = String(b.name || "");
    const batchHay = buildBatchSearchHaystack(b, BATCH_MODE_LABELS);
    const rawSpeakers = Array.isArray(b.speakers) ? b.speakers.filter((s) => s && s.speaker_label) : [];
    const chevronSvg = `<svg class="merge-folder-chevron" viewBox="0 0 12 12" fill="none" aria-hidden="true"><path d="M4.2 2.4L7.8 6L4.2 9.6" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
    const folderSvg = `<svg class="merge-folder-icon" viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M1.8 4.2C1.8 3.4 2.45 2.75 3.25 2.75H6.1L7.45 4.25H12.75C13.55 4.25 14.2 4.9 14.2 5.7V11.8C14.2 12.6 13.55 13.25 12.75 13.25H3.25C2.45 13.25 1.8 12.6 1.8 11.8V4.2Z" stroke="currentColor" stroke-width="1.3" stroke-linejoin="round"/></svg>`;

    const regroupPending = b?.regroup_pending === true;
    if (b.has_speaker_tree) {
      const modeTag = BATCH_MODE_LABELS[b.mode] || "多角色";
      if (regroupPending || !rawSpeakers.length) {
        const badgeText = regroupPending ? "待人物重整" : "无可用人物";
        const titleAttr = regroupPending ? ` title="${escapeHtml(REGROUP_PENDING_HINT)}"` : "";
        const disabledChildrenHtml =
          regroupPending && rawSpeakers.length
            ? `<div class="merge-folder-children" role="group" aria-label="${escapeHtml(batchName)} 说话人列表">${rawSpeakers
                .map((s) => {
                  const spkLabel = String(s.speaker_label || "");
                  const spkHay = buildSpeakerSearchHaystack(s, svc.isMinorSpeakerLabel);
                  const isMinor = svc.isMinorSpeakerLabel(spkLabel, s.kind || "");
                  return `
                    <label class="merge-speaker-item check-label is-disabled" data-search-speaker="${escapeHtml(spkHay)}"${titleAttr}>
                      <span class="merge-item-main">
                        <input type="checkbox" data-merge-kind="speaker" data-batch="${escapeHtml(batchName)}" data-speaker="${escapeHtml(spkLabel)}" data-batch-mode="${escapeHtml(b.mode || "")}" data-est-count="0" data-trust-fallback="0" disabled />
                        <span class="merge-speaker-name truncate" title="${escapeHtml(spkLabel)}">${escapeHtml(spkLabel)}</span>
                        ${isMinor ? `<span class="merge-minor-tag">零散</span>` : ""}
                      </span>
                      <span class="merge-meta-badge mono is-empty"${titleAttr}>待人物重整</span>
                    </label>
                  `;
                })
                .join("")}</div>`
            : "";
        return `
          <div class="merge-folder-group is-empty${regroupPending ? " is-disabled" : ""}" data-folder-batch="${escapeHtml(batchName)}" data-search-batch="${escapeHtml(batchHay)}"${regroupPending ? ' data-regroup-pending="1"' : ""}${titleAttr}>
            <button class="merge-folder-toggle" type="button" aria-expanded="false" disabled${titleAttr}>
              <span class="merge-folder-head-main">
                ${chevronSvg}${folderSvg}
                <span class="merge-folder-name mono truncate" title="${escapeHtml(batchName)}">${escapeHtml(batchName)}</span>
                <span class="merge-mode-badge is-folder">${escapeHtml(modeTag)} · ${rawSpeakers.length}人</span>
              </span>
              <span class="merge-meta-badge mono is-empty"${titleAttr}>${escapeHtml(badgeText)}</span>
            </button>
            ${disabledChildrenHtml}
          </div>
        `;
      }

      const isOpen = batchName === state.currentBatch;
      const childrenHtml = rawSpeakers
        .map((s) => {
          const spkLabel = String(s.speaker_label || "");
          const spkHay = buildSpeakerSearchHaystack(s, svc.isMinorSpeakerLabel);
          const meta = resolveMergeSpeakerMeta(s);
          const isMinor = svc.isMinorSpeakerLabel(spkLabel, s.kind || "");
          const titleAttr = meta.statusTitle ? ` title="${escapeHtml(meta.statusTitle)}"` : "";
          return `
            <label class="merge-speaker-item check-label ${meta.disabled ? "is-disabled" : ""}" data-search-speaker="${escapeHtml(spkHay)}"${titleAttr}>
              <span class="merge-item-main">
                <input type="checkbox" data-merge-kind="speaker" data-batch="${escapeHtml(batchName)}" data-speaker="${escapeHtml(spkLabel)}" data-batch-mode="${escapeHtml(b.mode || "")}" data-est-count="${meta.estCount}" data-trust-fallback="${meta.trustFallback ? "1" : "0"}" ${meta.disabled ? "disabled" : ""} />
                <span class="merge-speaker-name truncate" title="${escapeHtml(spkLabel)}">${escapeHtml(spkLabel)}</span>
                ${isMinor ? `<span class="merge-minor-tag">零散</span>` : ""}
              </span>
              <span class="merge-meta-badge mono ${meta.statusCls}"${titleAttr}>${escapeHtml(meta.statusText)}</span>
            </label>
          `;
        })
        .join("");

      return `
        <div class="merge-folder-group ${isOpen ? "is-open" : ""}" data-folder-batch="${escapeHtml(batchName)}" data-search-batch="${escapeHtml(batchHay)}" data-user-open="${isOpen ? "1" : "0"}">
          <button class="merge-folder-toggle" type="button" aria-expanded="${isOpen ? "true" : "false"}">
            <span class="merge-folder-head-main">
              ${chevronSvg}${folderSvg}
              <span class="merge-folder-name mono truncate" title="${escapeHtml(batchName)}">${escapeHtml(batchName)}</span>
              <span class="merge-mode-badge is-folder">${escapeHtml(modeTag)} · ${rawSpeakers.length}人</span>
            </span>
            <span class="merge-folder-count" data-folder-count>${isOpen ? "请选择人物" : "点击展开选人物"}</span>
          </button>
          <div class="merge-folder-children" role="group" aria-label="${escapeHtml(batchName)} 说话人列表">
            ${childrenHtml}
          </div>
        </div>
      `;
    }

    const modeTag = BATCH_MODE_LABELS[b.mode] || "单角色";
    const meta = resolveMergeBatchMeta(b, REGROUP_PENDING_HINT);
    const titleAttr = meta.statusTitle ? ` title="${escapeHtml(meta.statusTitle)}"` : "";
    return `
      <label class="merge-batch-item check-label ${meta.disabled ? "is-disabled" : ""}" data-search-batch="${escapeHtml(batchHay)}"${titleAttr}>
        <span class="merge-item-main">
          <input type="checkbox" data-merge-kind="batch" data-batch="${escapeHtml(batchName)}" data-est-count="${meta.estCount}" data-trust-fallback="${meta.trustFallback ? "1" : "0"}" ${meta.checked ? "checked" : ""} ${meta.disabled ? "disabled" : ""} />
          <span class="mono truncate" title="${escapeHtml(batchName)}">${escapeHtml(batchName)}</span>
          <span class="merge-mode-badge">${escapeHtml(modeTag)}</span>
        </span>
        <span class="merge-meta-badge mono ${meta.statusCls}"${titleAttr}>${escapeHtml(meta.statusText)}</span>
      </label>
    `;
  }

  function detailHasPendingSttForExport(detail, speakerFilter) {
    const segs = Array.isArray(detail?.segments) ? detail.segments : [];
    const reviews = detail?.reviews && typeof detail.reviews === "object" ? detail.reviews : {};
    const speakers = Array.isArray(detail?.speakers) ? detail.speakers : [];
    const targetSpeaker = String(speakerFilter || "").trim();
    const minor =
      targetSpeaker === "_minor_speakers" ||
      speakers.some((s) => s && s.speaker_label === targetSpeaker && s.kind === "minor");
    const matchesSpeaker = (seg) => !targetSpeaker || String(seg?.speaker_label || "").trim() === targetSpeaker;
    const includeAccepted =
      !minor &&
      !segs.some((seg) => matchesSpeaker(seg) && Object.hasOwn(svc.DECISION_MAP, reviews[String(seg?.ordinal)]?.label));
    for (const seg of segs) {
      if (!seg || !matchesSpeaker(seg)) continue;
      const rev = reviews[String(seg.ordinal)];
      const accepted = includeAccepted && !rev?.label && (seg.row?.accepted ?? seg.view === "A");
      if (!accepted && rev?.label !== "correct" && rev?.label !== "partial") continue;
      if (seg.stt_pending) return true;
    }
    return false;
  }

  function summaryHasPendingStt(batchMeta, speakers) {
    if (!batchMeta || typeof batchMeta !== "object") return false;
    const spkList = Array.isArray(batchMeta.speakers) ? batchMeta.speakers : [];
    if (Array.isArray(speakers) && speakers.length && spkList.length) {
      let hasSpeakerLevelSignal = false;
      for (const spkName of speakers) {
        const spkObj = spkList.find((s) => s && s.speaker_label === spkName);
        if (!spkObj) continue;
        if (
          Object.prototype.hasOwnProperty.call(spkObj, "stt_pending") ||
          Object.prototype.hasOwnProperty.call(spkObj, "has_pending_stt") ||
          Object.prototype.hasOwnProperty.call(spkObj, "stt_pending_count") ||
          Object.prototype.hasOwnProperty.call(spkObj, "pending_stt_count")
        ) {
          hasSpeakerLevelSignal = true;
          if (
            spkObj.stt_pending === true ||
            spkObj.has_pending_stt === true ||
            Number(spkObj.stt_pending_count || spkObj.pending_stt_count || 0) > 0
          ) {
            return true;
          }
        }
      }
      if (hasSpeakerLevelSignal) return false;
    }
    return Boolean(
      batchMeta.stt_pending === true ||
        batchMeta.has_pending_stt === true ||
        Number(batchMeta.stt_pending_count || batchMeta.pending_stt_count || 0) > 0
    );
  }

  function summaryExplicitlyIdle(batchMeta) {
    if (!batchMeta || typeof batchMeta !== "object") return false;
    if (batchMeta.stt_pending === false || batchMeta.has_pending_stt === false) return true;
    if (
      Object.prototype.hasOwnProperty.call(batchMeta, "stt_pending_count") &&
      Number(batchMeta.stt_pending_count) === 0
    ) {
      return true;
    }
    if (
      Object.prototype.hasOwnProperty.call(batchMeta, "pending_stt_count") &&
      Number(batchMeta.pending_stt_count) === 0
    ) {
      return true;
    }
    return false;
  }

  async function checkMergeStt({ exportFormat, entries }, batchesByName = new Map()) {
    if (exportFormat === "rvc") return true;
    const remoteDetailCache = new Map();
    for (const entry of entries) {
      const batchName = String(entry.batch || "").trim();
      if (!batchName) continue;
      const speakers = Array.isArray(entry.speakers) && entry.speakers.length ? entry.speakers : [""];
      if (batchName === state.currentBatch) {
        for (const speaker of speakers) {
          const minor =
            speaker === "_minor_speakers" ||
            svc.batchSpeakers().some((s) => s.speaker_label === speaker && s.kind === "minor");
          // Any review decision, including a rejection, disables the main-output fallback.
          const includeAccepted =
            !minor &&
            !(state.detail?.segments || []).some(
              (seg) => svc.segMatchesActiveSpeaker(seg, speaker) && Object.hasOwn(svc.DECISION_MAP, svc.rev(seg)?.label)
            );
          if (!svc.stt.hasPendingForExport(speaker, state.currentBatch, { includeAccepted })) continue;
          toast.warn("所选当前批次仍有片段正在自动识别台词，请稍候识别完成后再合并导出");
          return false;
        }
        continue;
      }

      const batchMeta = batchesByName.get(batchName) || null;
      if (summaryHasPendingStt(batchMeta, entry.speakers)) {
        toast.warn(`所选批次「${batchName}」仍有片段正在自动识别台词，请稍候识别完成后再合并导出`);
        return false;
      }
      if (summaryExplicitlyIdle(batchMeta)) continue;

      let remoteDetail = remoteDetailCache.get(batchName);
      if (remoteDetail === undefined) {
        try {
          remoteDetail = await api.get(`/api/batches/${encodeURIComponent(batchName)}`);
        } catch {
          remoteDetail = null;
        }
        remoteDetailCache.set(batchName, remoteDetail);
      }
      if (remoteDetail && typeof remoteDetail === "object") {
        for (const speaker of speakers) {
          if (detailHasPendingSttForExport(remoteDetail, speaker)) {
            toast.warn(`所选批次「${batchName}」仍有片段正在自动识别台词，请稍候识别完成后再合并导出`);
            return false;
          }
        }
      }
    }
    return true;
  }

  async function openCorpusMergeModal() {
    if (svc.cmd.isInteractionLocked()) return;
    const releaseActionLock = svc.cmd.acquireActionLock();
    let batches = state.batches;
    try {
      if (!(await svc.sync.flushPendingSave())) {
        toast.error("当前批次标注尚未保存成功，已取消打开合并多批次，请先重试保存", 5200);
        return;
      }
      try {
        batches = await api.get("/api/batches");
        state.batches = batches;
      } catch {
        // use cached
      }
    } finally {
      releaseActionLock();
    }
    if (!batches.length) {
      toast.info("当前没有可合并的批次");
      return;
    }
    const regroupPendingBatches = new Set(
      batches.filter((b) => b && b.regroup_pending === true).map((b) => String(b.name || ""))
    );
    const batchesByName = new Map(batches.filter((b) => b && b.name).map((b) => [String(b.name), b]));

    let onlySelected = false;
    let currentRawQuery = "";
    let currentTokens = [];
    let mergeSubmitting = false;

    const applyMergeFilter = (body, { preserveManualToggle = false } = {}) => {
      const listEl = body.querySelector("#cm-batch-list");
      const searchInput = body.querySelector("#cm-search-input");
      const clearBtn = body.querySelector("#cm-search-clear");
      const emptyEl = body.querySelector("#cm-search-empty");
      if (!listEl) return;

      currentRawQuery = searchInput ? String(searchInput.value || "") : "";
      currentTokens = parseMergeSearchTokens(currentRawQuery);
      if (clearBtn) clearBtn.classList.toggle("is-hidden", currentRawQuery.length === 0);

      let visibleBatches = 0;

      for (const item of listEl.querySelectorAll(".merge-batch-item")) {
        const batchHay = item.dataset.searchBatch || "";
        const chk = item.querySelector('input[type="checkbox"][data-merge-kind="batch"]');
        const isChecked = Boolean(chk && chk.checked && !chk.disabled);
        const matchesTokens = currentTokens.length === 0 || currentTokens.every((t) => mergeTokenMatches(batchHay, t));
        const visible = matchesTokens && (!onlySelected || isChecked);
        item.classList.toggle("is-filter-hidden", !visible);
        if (visible) visibleBatches++;
      }

      for (const group of listEl.querySelectorAll(".merge-folder-group")) {
        const batchHay = group.dataset.searchBatch || "";
        const toggleBtn = group.querySelector(".merge-folder-toggle");

        if (group.classList.contains("is-empty")) {
          const matchesTokens = currentTokens.length === 0 || currentTokens.every((t) => mergeTokenMatches(batchHay, t));
          const visible = !onlySelected && matchesTokens;
          group.classList.toggle("is-filter-hidden", !visible);
          if (visible) visibleBatches++;
          continue;
        }

        const speakerStates = Array.from(group.querySelectorAll(".merge-speaker-item")).map((item) => {
          const chk = item.querySelector('input[type="checkbox"][data-merge-kind="speaker"]');
          return {
            item,
            isChecked: Boolean(chk && chk.checked && !chk.disabled),
            spkHay: item.dataset.searchSpeaker || "",
          };
        });

        const setGroupOpen = (open) => {
          if (!preserveManualToggle) {
            group.classList.toggle("is-open", open);
            toggleBtn?.setAttribute("aria-expanded", open ? "true" : "false");
          }
        };

        if (currentTokens.length === 0) {
          let checkedSpeakers = 0;
          for (const st of speakerStates) {
            st.item.classList.remove("is-search-hit");
            if (st.isChecked) checkedSpeakers++;
            st.item.classList.toggle("is-filter-hidden", onlySelected && !st.isChecked);
          }
          if (onlySelected) {
            const visible = checkedSpeakers > 0;
            group.classList.toggle("is-filter-hidden", !visible);
            if (visible) {
              visibleBatches++;
              setGroupOpen(true);
            }
          } else {
            group.classList.remove("is-filter-hidden");
            visibleBatches++;
            setGroupOpen(group.dataset.userOpen === "1" || checkedSpeakers > 0);
          }
          continue;
        }

        const batchMatchesAll = currentTokens.every((t) => mergeTokenMatches(batchHay, t));
        let directHitCount = 0;
        for (const st of speakerStates) {
          const matchesCombined = currentTokens.every(
            (t) => mergeTokenMatches(batchHay, t) || mergeTokenMatches(st.spkHay, t)
          );
          st.matchedDirectly = matchesCombined && currentTokens.some((t) => mergeTokenMatches(st.spkHay, t));
          if (st.matchedDirectly) directHitCount++;
        }

        if (directHitCount > 0) {
          let visibleSpeakers = 0;
          for (const st of speakerStates) {
            const showSpk = st.matchedDirectly && (!onlySelected || st.isChecked);
            st.item.classList.toggle("is-filter-hidden", !showSpk);
            st.item.classList.toggle("is-search-hit", showSpk);
            if (showSpk) visibleSpeakers++;
          }
          const visible = visibleSpeakers > 0;
          group.classList.toggle("is-filter-hidden", !visible);
          if (visible) {
            visibleBatches++;
            setGroupOpen(true);
          }
        } else if (batchMatchesAll) {
          let visibleSpeakers = 0;
          for (const st of speakerStates) {
            st.item.classList.remove("is-search-hit");
            const showSpk = !onlySelected || st.isChecked;
            st.item.classList.toggle("is-filter-hidden", !showSpk);
            if (showSpk) visibleSpeakers++;
          }
          const visible = visibleSpeakers > 0;
          group.classList.toggle("is-filter-hidden", !visible);
          if (visible) {
            visibleBatches++;
            setGroupOpen(onlySelected ? true : group.dataset.userOpen === "1");
          }
        } else {
          group.classList.add("is-filter-hidden");
          for (const st of speakerStates) {
            st.item.classList.remove("is-search-hit");
            st.item.classList.add("is-filter-hidden");
          }
        }
      }

      if (emptyEl) {
        if (visibleBatches === 0) {
          const trimmed = currentRawQuery.trim();
          emptyEl.textContent =
            currentTokens.length > 0 && onlySelected
              ? `已选项目中未找到匹配「${trimmed}」的批次或说话人`
              : currentTokens.length > 0
              ? `未找到匹配「${trimmed}」的批次或说话人`
              : "当前尚未勾选任何批次或说话人";
          emptyEl.classList.remove("is-hidden");
        } else {
          emptyEl.classList.add("is-hidden");
          emptyEl.textContent = "";
        }
      }
    };

    const syncSelectionUI = (body) => {
      const listEl = body.querySelector("#cm-batch-list");
      const summaryEl = body.querySelector("#cm-selection-summary");
      const checkMatchesBtn = body.querySelector("#cm-check-matches-btn");
      if (!listEl || !summaryEl) return;

      for (const group of listEl.querySelectorAll(".merge-folder-group")) {
        if (group.classList.contains("is-empty")) continue;
        const checkedSpeakers = group.querySelectorAll('input[type="checkbox"][data-merge-kind="speaker"]:checked:not(:disabled)').length;
        const selectableSpeakers = group.querySelectorAll('input[type="checkbox"][data-merge-kind="speaker"]:not(:disabled)').length;
        const hitVisibleSpeakers = group.querySelectorAll(".merge-speaker-item.is-search-hit:not(.is-filter-hidden)").length;
        const hasSel = checkedSpeakers > 0;
        const isOpen = group.classList.contains("is-open");
        group.classList.toggle("has-selection", hasSel);
        const countEl = group.querySelector("[data-folder-count]");
        if (countEl) {
          countEl.classList.toggle("has-selection", hasSel);
          countEl.classList.toggle("has-search-hit", !hasSel && selectableSpeakers > 0 && hitVisibleSpeakers > 0);
          countEl.textContent = hasSel
            ? `已选 ${checkedSpeakers} 人`
            : selectableSpeakers === 0
            ? "无可用片段"
            : hitVisibleSpeakers > 0
            ? `命中 ${hitVisibleSpeakers} 人`
            : isOpen
            ? "请选择人物"
            : "点击展开选人物";
        }
      }

      if (checkMatchesBtn) {
        const targets = getMergeCheckMatchTargets(listEl, currentTokens, onlySelected);
        if (targets.kind === "speaker") {
          checkMatchesBtn.textContent = `勾选匹配说话人 (${targets.checkboxes.length})`;
          checkMatchesBtn.title = "仅勾选当前搜索直接命中的说话人（不影响其他说话人）";
          checkMatchesBtn.classList.remove("is-hidden");
        } else if (targets.kind === "batch") {
          checkMatchesBtn.textContent = `勾选匹配批次 (${targets.checkboxes.length})`;
          checkMatchesBtn.title = "仅勾选当前搜索命中的单角色批次（不触碰多角色文件夹中的说话人）";
          checkMatchesBtn.classList.remove("is-hidden");
        } else {
          checkMatchesBtn.classList.add("is-hidden");
          checkMatchesBtn.textContent = "";
          checkMatchesBtn.title = "";
        }
      }

      const sel = collectMergeSelections(listEl);
      let filterHintHtml = "";
      if (currentTokens.length > 0 || onlySelected) {
        const allBatchNodes = listEl.querySelectorAll(".merge-batch-item, .merge-folder-group");
        let visibleBatches = 0;
        for (const node of allBatchNodes) {
          if (!node.classList.contains("is-filter-hidden")) visibleBatches++;
        }
        let hiddenSelectedCount = 0;
        for (const chk of listEl.querySelectorAll('input[type="checkbox"]:checked:not(:disabled)')) {
          const singleItem = chk.closest(".merge-batch-item");
          if (singleItem) {
            if (singleItem.classList.contains("is-filter-hidden")) hiddenSelectedCount++;
            continue;
          }
          const spkItem = chk.closest(".merge-speaker-item");
          const folderGroup = chk.closest(".merge-folder-group");
          if (spkItem?.classList.contains("is-filter-hidden") || folderGroup?.classList.contains("is-filter-hidden")) {
            hiddenSelectedCount++;
          }
        }
        const hintText =
          hiddenSelectedCount > 0
            ? `筛选显示 ${visibleBatches}/${allBatchNodes.length} 个批次 · 含 ${hiddenSelectedCount} 项已选在筛选外`
            : `当前筛选显示 ${visibleBatches}/${allBatchNodes.length} 个批次`;
        filterHintHtml = `<span class="merge-summary-filter mono">${escapeHtml(hintText)}</span>`;
      }

      summaryEl.classList.toggle("has-selection", sel.totalSources > 0);
      if (sel.totalSources === 0) {
        summaryEl.innerHTML = `<span class="merge-summary-main">请勾选单角色批次，或展开无参考/多角色文件夹选择具体说话人</span>${filterHintHtml}`;
        return;
      }

      const parts = [];
      if (sel.singleCount > 0) parts.push(`${sel.singleCount} 个单角色批次`);
      if (sel.speakerCount > 0) {
        const modes = [...sel.speakerModes];
        const allZeroRef = modes.length > 0 && modes.every((m) => m === "zero_ref" || m === "discover");
        const allMulti = modes.length > 0 && modes.every((m) => m === "multi_target" || m === "multi" || m === "target_plus_all");
        const spkUnit = allZeroRef ? "无参考人物" : allMulti ? "多角色人物" : "分角色人物";
        parts.push(`${sel.speakerCount} 个${spkUnit}`);
      }
      const warnHtml =
        sel.fallbackCount > 0
          ? `<span class="merge-summary-warn">· 其中 ${sel.fallbackCount} 项未标注将自动按主输出导出</span>`
          : "";
      summaryEl.innerHTML = `<span class="merge-summary-main">已选 <strong class="mono">${sel.totalSources}</strong> 项来源（${escapeHtml(parts.join(" · "))}），预计约 <strong class="mono">${sel.estClips}</strong> 句</span>${warnHtml}${filterHintHtml}`;
    };

    modal.open({
      title: "合并多批次数据集",
      size: "lg",
      bodyHtml: `
        <div class="merge-picker-block">
          <div class="merge-search-bar">
            <div class="search-box merge-search-box">
              <svg class="search-ico" viewBox="0 0 16 16" fill="none" aria-hidden="true"><circle cx="7" cy="7" r="4.8" stroke="currentColor" stroke-width="1.4"/><path d="M10.8 10.8L14 14" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/></svg>
              <input class="input input-sm merge-search-input" id="cm-search-input" type="search" autocomplete="off" spellcheck="false" placeholder="搜索批次、日期（如 20261216 / 12-16）或说话人名…" />
              <button class="merge-search-clear is-hidden" id="cm-search-clear" type="button" title="清空搜索" aria-label="清空搜索">×</button>
            </div>
            <div class="merge-search-actions">
              <button class="btn btn-xs btn-ghost is-hidden" id="cm-check-matches-btn" type="button"></button>
              <button class="btn btn-xs btn-ghost merge-filter-chip" id="cm-only-selected-btn" type="button" aria-pressed="false" title="仅显示当前已勾选的批次与说话人">仅看已选</button>
            </div>
          </div>
          <div class="merge-batch-list" id="cm-batch-list">
            ${batches.map((b) => renderMergeBatchNode(b)).join("")}
            <div class="merge-search-empty is-hidden" id="cm-search-empty" role="status" aria-live="polite"></div>
          </div>
          <div class="merge-selection-summary" id="cm-selection-summary"></div>
        </div>
        <div class="param-grid">
          <div class="param-control">
            <div class="param-control-head"><span>说话人名称</span></div>
            <input class="input input-sm" id="cm-speaker" value="${escapeHtml(container.querySelector("#exp-speaker").value.trim() || String(state.detail?.default_speaker_name || "").trim() || "target")}" />
          </div>
          <div class="param-control">
            <div class="param-control-head"><span>默认语种</span></div>
            <select class="select select-sm mono" id="cm-lang" title="GPT-SoVITS 5 语种或 auto（其他语种请保持 auto 保留原语种）">
              <option value="JA">JA</option><option value="ZH">ZH</option><option value="EN">EN</option><option value="KO">KO</option><option value="YUE">YUE</option><option value="auto">auto</option>
            </select>
          </div>
          <div class="param-control">
            <div class="param-control-head"><span>导出格式</span></div>
            <select class="select select-sm" id="cm-format">
              <option value="standard">标准结构</option><option value="gpt_sovits">GPT-SoVITS</option><option value="cosyvoice2">CosyVoice2</option><option value="fish_speech">Fish-Speech</option><option value="f5_tts">F5-TTS</option><option value="rvc">RVC</option><option value="cleaned_srt">含清洗 SRT</option>
            </select>
          </div>
          <div class="param-control">
            <div class="param-control-head"><span>输出形式</span></div>
            <select class="select select-sm" id="cm-mode">
              <option value="zip">ZIP 压缩包</option><option value="folder">文件夹直出</option>
            </select>
          </div>
          <div class="param-control">
            <div class="param-control-head"><span>目标响度 (LUFS)</span></div>
            <input class="input input-sm mono" id="cm-lufs" type="number" step="0.5" value="-23.0" />
          </div>
          <div class="param-control">
            <div class="param-control-head"><span>最低质量等级</span></div>
            <select class="select select-sm" id="cm-quality">
              <option value="">全部质量</option><option value="Gold">仅 Gold</option><option value="Silver">Silver 及以上</option>
            </select>
          </div>
          <div class="param-control">
            <div class="param-control-head"><span>淡入淡出</span></div>
            <select class="select select-sm mono" id="cm-fade-ms">${buildMsOptions([0, 30, 50, 80], store.settings.export_fade_ms, 30)}</select>
          </div>
          <div class="param-control">
            <div class="param-control-head"><span>首尾留白</span></div>
            <select class="select select-sm mono" id="cm-pad-ms">${buildMsOptions([0, 50, 100, 150], store.settings.export_pad_ms, 50)}</select>
          </div>
        </div>
      `,
      onMount: ({ body }) => {
        const cmLangSel = body.querySelector("#cm-lang");
        const expLangVal = container.querySelector("#exp-lang")?.value;
        if (cmLangSel && expLangVal) cmLangSel.value = expLangVal;

        const listEl = body.querySelector("#cm-batch-list");
        const searchInput = body.querySelector("#cm-search-input");
        const clearBtn = body.querySelector("#cm-search-clear");
        const onlySelectedBtn = body.querySelector("#cm-only-selected-btn");
        const checkMatchesBtn = body.querySelector("#cm-check-matches-btn");

        const applyFilterAndSync = (opts) => {
          applyMergeFilter(body, opts);
          syncSelectionUI(body);
        };

        if (searchInput) {
          searchInput.addEventListener("input", () => applyFilterAndSync());
          searchInput.addEventListener("search", () => applyFilterAndSync());
          searchInput.addEventListener("keydown", (ev) => {
            if (ev.key !== "Escape") return;
            if (ev.isComposing || ev.keyCode === 229) {
              ev.stopPropagation();
              return;
            }
            if (searchInput.value !== "") {
              ev.preventDefault();
              ev.stopPropagation();
              searchInput.value = "";
              applyFilterAndSync();
            }
          });
        }
        if (clearBtn && searchInput) {
          clearBtn.addEventListener("click", () => {
            searchInput.value = "";
            applyFilterAndSync();
            searchInput.focus();
          });
        }
        if (onlySelectedBtn) {
          onlySelectedBtn.addEventListener("click", () => {
            onlySelected = !onlySelected;
            onlySelectedBtn.classList.toggle("is-active", onlySelected);
            onlySelectedBtn.setAttribute("aria-pressed", onlySelected ? "true" : "false");
            applyFilterAndSync();
          });
        }
        if (checkMatchesBtn && listEl) {
          checkMatchesBtn.addEventListener("click", () => {
            const targets = getMergeCheckMatchTargets(listEl, currentTokens, onlySelected);
            if (!targets.checkboxes.length) return;
            for (const chk of targets.checkboxes) chk.checked = true;
            syncSelectionUI(body);
            if (checkMatchesBtn.classList.contains("is-hidden") && searchInput) searchInput.focus();
          });
        }
        if (listEl) {
          listEl.addEventListener("click", (ev) => {
            const toggleBtn = ev.target.closest(".merge-folder-toggle");
            if (!toggleBtn || toggleBtn.disabled) return;
            const group = toggleBtn.closest(".merge-folder-group");
            if (!group || group.classList.contains("is-empty")) return;
            const nextOpen = !group.classList.contains("is-open");
            group.classList.toggle("is-open", nextOpen);
            group.dataset.userOpen = nextOpen ? "1" : "0";
            toggleBtn.setAttribute("aria-expanded", nextOpen ? "true" : "false");
            syncSelectionUI(body);
          });
          listEl.addEventListener("change", (ev) => {
            if (ev.target && ev.target.matches('input[type="checkbox"]')) {
              if (onlySelected) applyMergeFilter(body, { preserveManualToggle: true });
              syncSelectionUI(body);
            }
          });
        }
        syncSelectionUI(body);
      },
      footerButtons: [
        { label: "取消", className: "btn-ghost" },
        {
          label: "选择导出路径并合并",
          className: "btn-primary",
          onClick: async ({ body, close }) => {
            if (mergeSubmitting || state.exportBusy || svc.cmd.isInteractionLocked()) {
              toast.warn("当前已有导出、合并或编辑任务正在进行中");
              return;
            }
            const sel = collectMergeSelections(body.querySelector("#cm-batch-list"));
            if (!sel.entries.length) {
              toast.warn("请至少勾选一个单角色批次，或展开无参考/多角色批次选择具体说话人");
              return;
            }
            if (sel.entries.some((entry) => regroupPendingBatches.has(String(entry.batch || "")))) {
              toast.warn("所选批次中包含待人物重整的批次，请先完成全集人物重整后再合并");
              return;
            }
            const mergeSnap = Object.freeze({
              entries: JSON.parse(JSON.stringify(sel.entries)),
              singleCount: sel.singleCount,
              speakerCount: sel.speakerCount,
              totalSources: sel.totalSources,
              outputMode: body.querySelector("#cm-mode").value,
              speaker: body.querySelector("#cm-speaker").value.trim() || "target",
              language: body.querySelector("#cm-lang").value,
              exportFormat: body.querySelector("#cm-format").value,
              targetLufs: Number(body.querySelector("#cm-lufs").value || -23.0),
              minQuality: body.querySelector("#cm-quality").value || null,
              fadeMs: Number(body.querySelector("#cm-fade-ms").value),
              padMs: Number(body.querySelector("#cm-pad-ms").value),
            });

            mergeSubmitting = true;
            let dest = null;
            try {
              if (!(await svc.sync.flushPendingSave())) {
                toast.error("当前批次标注尚未保存成功，已取消合并导出，请先重试保存", 5200);
                return;
              }
              if (!(await checkMergeStt(mergeSnap, batchesByName))) return;
              try {
                dest =
                  mergeSnap.outputMode === "folder"
                    ? await api.post("/api/dialog/pick-folder", { title: "选择合并数据集导出文件夹" })
                    : await api.post("/api/dialog/save-file", {
                        kind: "zip",
                        title: "保存合并数据集 ZIP",
                        default_ext: ".zip",
                        initial_file: `${mergeSnap.speaker}_merged_corpus.zip`,
                      });
              } catch (err) {
                toast.error(err.message);
                return;
              }
              if (!dest) return;
              if (!(await svc.sync.flushPendingSave())) {
                toast.error("当前批次标注尚未保存成功，已取消合并导出，请先重试保存", 5200);
                return;
              }
              if (state.exportBusy || svc.cmd.isInteractionLocked()) {
                toast.warn("当前已有导出、合并或编辑任务正在进行中");
                return;
              }
              if (!(await checkMergeStt(mergeSnap, batchesByName))) return;
            } finally {
              mergeSubmitting = false;
            }
            close();

            state.exportBusy = true;
            svc.syncSegmentOpButtons();
            const progressMsg =
              mergeSnap.speakerCount === 0
                ? `正在合并 ${mergeSnap.singleCount} 个批次…`
                : `正在合并 ${mergeSnap.totalSources} 项来源…`;
            svc.exportPanel.setExportProgress(true, 0.05, progressMsg);
            try {
              await api.post("/api/corpus/merge", {
                batches: mergeSnap.entries,
                destination: dest,
                options: {
                  speaker: mergeSnap.speaker,
                  language: mergeSnap.language,
                  target_lufs: mergeSnap.targetLufs,
                  true_peak: -1.0,
                  min_quality_grade: mergeSnap.minQuality,
                  export_format: mergeSnap.exportFormat,
                  output_mode: mergeSnap.outputMode,
                  fade_ms: mergeSnap.fadeMs,
                  pad_ms: mergeSnap.padMs,
                },
              });
            } catch (err) {
              state.exportBusy = false;
              svc.exportPanel.setExportProgress(false, 0, "");
              svc.syncSegmentOpButtons();
              if (Number(err?.status) === 409 || err?.code === "busy") {
                toast.warn(err.message || "所选批次仍有识别或导出任务正在进行，请稍候完成后再合并导出", 5500);
              } else {
                toast.error(`启动合并失败：${err.message}`);
              }
            }
          },
        },
      ],
    });
  }

  return { openCorpusMergeModal };
}
