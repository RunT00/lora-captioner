const state = {
  mode: "caption", // prep | curation | caption | metadata
  config: null,
  presets: [],
  folder: "",
  recursive: false,
  items: [],
  filtered: [],
  selectedPath: null,
  filter: "all",
  runFilter: "", // "" | pending | done | error
  captionJobFolder: "",
  captionRunStatuses: {},
  search: "",
  dirty: false,
  zhCollapsed: false,
  feedbackByPath: {},
  recaptionTasks: {},
  recaptionTasksFolder: "",
  recaptionHandledIds: new Set(),
  recaptionPollTimer: null,
  curationRecheckTasks: {},
  curationRecheckTasksFolder: "",
  curationRecheckHandledIds: new Set(),
  curationRecheckPollTimer: null,
  folderLoadSeq: 0,
  folderFetchAbort: null,
  jobTimer: null,
  curJobTimer: null,
  prepJobTimer: null,
  prepFaceJobTimer: null,
  prepFaceInstallTimer: null,
  prepExportJobTimer: null,
  prepMoveJobTimer: null,
  activeJobKind: "caption",
  selectedPresetEditorId: "",
  batchSavedExtraId: "",
  seenUpdatesCount: 0,
  prep: {
    loaded: false,
    scanned: false,
    items: [],
    groups: [],
    clusters: [],
    counts: {},
    filter: "all", // all | clusters | keep | dup | face
    search: "",
    selectedClusterId: "",
    selectedPath: "",
    excludedDirs: [],
    dirQuotas: {},
    defaultExportDir: "",
    defaultDupesDir: "",
    defaultsFolder: "",
    lastExportDir: "",
    faceRefPaths: [],
    faceBackend: null,
    scanOptions: { dhash_threshold: 6, exact_only: false },
    sampleOptions: { target_total: 0, default_dir_cap: 0, landscape_ratio_pct: 0, drop_blur_pct: 0, strategy: "fps", drop_no_face: true, drop_multi_face: true, min_face_sim: 0, min_face_area_pct: 0, max_abs_yaw: 0 },
  },
  curation: {
    loaded: false,
    items: [],
    filtered: [],
    selectedPath: null,
    bucket: "all",
    decision: "all",
    framing: "",
    angle: "",
    noBlur: false,
    noWm: false,
    dupRes: false,
    onlyMatch: false,
    minScore: 0,
    search: "",
    sharpThreshold: 25,
    csvPath: "",
    nextCsvPath: "",
    selectionPath: "",
    savedPromptId: "",
    meta: {},
    defaultExportDir: "",
    defaultReviewDir: "",
    lastExportedTrainDir: "",
    buckets: [],
    presets: [],
    framingValues: ["extreme_close_up", "close_up", "medium", "full_body"],
    angleValues: ["front", "three_quarter", "side", "back", "top_down", "low_angle"],
    bucketCounts: {},
    decisionCounts: {},
    matrix: {},
    checkedCount: 0,
    total: 0,
  },
  metadata: {
    items: [],
    filter: "all",
    search: "",
    scanRoots: [],
    selectedPath: "",
    existingMeta: {},
    pendingExtraKv: {},
    embeddedConfigKeys: [],
    currentSummary: null,
    drafts: {},
    inspectSeq: 0,
    defaultRules: "",
    lastPathChecks: null,
    pathCheckSeq: 0,
    pathCheckTimer: null,
  },
};

const $ = (id) => document.getElementById(id);
const i18n = window.LC_I18N;
const t = (key, vars) => i18n.t(key, vars);

function getIssueLabels(item) {
  if (item && Array.isArray(item.issues) && item.issues.length) {
    const raw = Array.isArray(item.issue_labels) ? item.issue_labels : [];
    return item.issues.map((code, idx) => i18n.issueLabel(code, raw[idx] || code));
  }
  return (item && item.issue_labels) || [];
}

function parseSharpThreshold(val, fallback = 25) {
  const n = parseFloat(val);
  return Number.isFinite(n) && n >= 0 ? n : fallback;
}

function toast(message, type = "ok") {
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = message;
  $("toastContainer").appendChild(el);
  const ttl = type === "err" ? 5000 : 2600;
  setTimeout(() => {
    el.classList.add("is-leaving");
    setTimeout(() => el.remove(), 200);
  }, ttl);
}

const _autosaveTimers = {};
function pulseBadge(el) {
  if (!el) return;
  el.classList.remove("is-pulsing");
  void el.offsetWidth;
  el.classList.add("is-pulsing");
}

function flashAutosaveBadge(badgeId) {
  const badge = $(badgeId);
  if (!badge) return;
  clearTimeout(_autosaveTimers[badgeId]);
  badge.classList.remove("hidden", "dirty", "autosave");
  badge.classList.add("saved");
  badge.textContent = t("status.saved");
  pulseBadge(badge);
  _autosaveTimers[badgeId] = setTimeout(() => {
    badge.classList.remove("saved", "dirty");
    badge.classList.add("autosave");
    badge.textContent = t("status.autosave");
  }, 1400);
}

async function api(url, options = {}) {
  const opts = { ...options };
  opts.headers = {
    "Content-Type": "application/json",
    "X-Lang": i18n.getLang(),
    ...(options.headers || {}),
  };
  const resp = await fetch(url, opts);
  let data = null;
  try {
    data = await resp.json();
  } catch {
    data = null;
  }
  if (!resp.ok) {
    const detail = data && data.detail;
    const msg = typeof detail === "string"
      ? detail
      : (detail && typeof detail === "object" && detail.message) || t("err.requestFailed", { status: resp.status });
    const err = new Error(msg);
    err.status = resp.status;
    err.detail = detail;
    throw err;
  }
  return data;
}

function getPresetById(id) {
  return state.presets.find((p) => p.id === id) || state.presets[0] || null;
}

function populatePresetSelects() {
  const selects = [$("batchPresetSelect")].filter(Boolean);
  selects.forEach((sel) => {
    const prev = sel.value;
    sel.innerHTML = "";
    state.presets.forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = i18n.presetName(p);
      sel.appendChild(opt);
    });
    if (prev && state.presets.some((p) => p.id === prev)) {
      sel.value = prev;
    }
  });
  const defId = (state.config && state.config.default_preset) || (state.presets[0] && state.presets[0].id);
  selects.forEach((sel) => {
    if (!sel.value && defId) sel.value = defId;
  });
  syncBatchPresetFields();
}

function syncBatchPresetFields(options = {}) {
  const { keepCustomPrompt = false } = options;
  const preset = getPresetById($("batchPresetSelect").value);
  if (!preset) return;
  $("batchPresetDesc").textContent = i18n.presetDesc(preset);
  if (keepCustomPrompt) {
    const prefs = loadBatchPrefs();
    if (
      prefs.system_prompt_custom &&
      prefs.preset_id === preset.id &&
      typeof prefs.system_prompt === "string"
    ) {
      $("batchSystemPrompt").value = prefs.system_prompt;
      return;
    }
  }
  $("batchSystemPrompt").value = preset.system_prompt || "";
}

const BATCH_PREFS_STORAGE_KEY = "lora_captioner.batch_prefs";

function loadBatchPrefs() {
  try {
    const raw = localStorage.getItem(BATCH_PREFS_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return (parsed && typeof parsed === "object") ? parsed : {};
  } catch (_) {
    return {};
  }
}

function saveBatchPrefs(patch = {}) {
  try {
    const cur = loadBatchPrefs();
    const next = Object.assign({}, cur, patch);
    localStorage.setItem(BATCH_PREFS_STORAGE_KEY, JSON.stringify(next));
  } catch (_) {
    // Ignore storage errors.
  }
}

function parseOptionalNonNegInt(raw) {
  const s = String(raw ?? "").trim();
  if (!s) return null;
  const n = parseInt(s, 10);
  return Number.isFinite(n) && n >= 0 ? n : null;
}

function syncReasoningBudgetInputState(checkId, inputId) {
  const chk = $(checkId);
  const inp = $(inputId);
  if (chk && inp) inp.disabled = Boolean(chk.checked);
}

function readCaptionParamsFromForm() {
  const presetId = $("batchPresetSelect").value;
  const preset = getPresetById(presetId);
  const sysText = $("batchSystemPrompt").value.trim();
  const maxSideRaw = parseInt($("batchMaxSide").value, 10);
  const tempRaw = parseFloat($("batchTemperature").value);
  const maxTokensRaw = parseInt($("batchMaxTokens").value, 10);
  const disableReasoning = $("batchDisableReasoningCheck").checked;
  const reasoningBudget = disableReasoning ? 0 : parseOptionalNonNegInt($("batchReasoningBudget").value);
  const includeZh = Boolean($("batchIncludeZhCheck") && $("batchIncludeZhCheck").checked);
  return {
    preset_id: presetId,
    trigger_word: $("batchTriggerInput").value.trim(),
    trigger_mode: $("batchTriggerMode").value,
    trigger_separator: (state.config && state.config.trigger_separator) || ", ",
    system_prompt: preset && sysText !== (preset.system_prompt || "").trim() ? sysText : null,
    extra_instructions: $("batchExtraInput").value.trim(),
    max_image_side: Number.isFinite(maxSideRaw) && maxSideRaw >= 0 ? maxSideRaw : null,
    temperature: Number.isFinite(tempRaw) ? tempRaw : null,
    max_tokens: Number.isFinite(maxTokensRaw) && maxTokensRaw >= 64 ? maxTokensRaw : null,
    disable_reasoning: disableReasoning,
    reasoning_budget_tokens: reasoningBudget,
    include_zh_translation: includeZh,
  };
}

function openCaptionModal(mode = "batch") {
  const isSingle = mode === "single";
  state.batchModalMode = mode;
  restoreBatchFormPrefs();
  $("batchModalTitle").textContent = t(isSingle ? "editor.recaptionModalTitle" : "batch.title");
  document.querySelectorAll("#batchModal [data-batch-only]").forEach((el) => {
    el.classList.toggle("hidden", isSingle);
  });
  $("startBatchBtn").classList.toggle("hidden", isSingle);
  $("saveSingleParamsBtn").classList.toggle("hidden", !isSingle);
  $("singleRunFromModalBtn").classList.toggle("hidden", !isSingle);
  openModal("batchModal");
}

function saveCurrentBatchFormPrefs() {
  const presetId = $("batchPresetSelect").value;
  const preset = getPresetById(presetId);
  const sysRaw = $("batchSystemPrompt").value;
  const isCustomSys = Boolean(preset && sysRaw.trim() !== (preset.system_prompt || "").trim());
  const conc = parseInt($("batchConcurrency").value, 10);
  const maxSide = parseInt($("batchMaxSide").value, 10);
  const temp = parseFloat($("batchTemperature").value);
  const maxTokens = parseInt($("batchMaxTokens").value, 10);
  const reasoningBudget = parseOptionalNonNegInt($("batchReasoningBudget").value);
  saveBatchPrefs({
    preset_id: presetId,
    trigger_word: $("batchTriggerInput").value,
    trigger_mode: $("batchTriggerMode").value,
    concurrency: Number.isFinite(conc) && conc >= 1 ? conc : 1,
    max_image_side: Number.isFinite(maxSide) && maxSide >= 0 ? maxSide : 1024,
    temperature: Number.isFinite(temp) ? temp : 0.2,
    max_tokens: Number.isFinite(maxTokens) && maxTokens >= 64 ? maxTokens : 2048,
    disable_reasoning: $("batchDisableReasoningCheck").checked,
    reasoning_budget_tokens: reasoningBudget,
    include_zh_translation: Boolean($("batchIncludeZhCheck") && $("batchIncludeZhCheck").checked),
    extra_instructions: $("batchExtraInput").value,
    system_prompt: isCustomSys ? sysRaw : "",
    system_prompt_custom: isCustomSys,
    overwrite: $("batchOverwriteCheck").checked,
    only_missing: $("batchOnlyMissingCheck").checked,
  });
}

function restoreBatchFormPrefs() {
  const prefs = loadBatchPrefs();
  const cfg = state.config || {};
  if (prefs.preset_id && state.presets.some((p) => p.id === prefs.preset_id)) {
    $("batchPresetSelect").value = prefs.preset_id;
  }
  const activeTrigger = $("activeTriggerInput").value.trim();
  if (activeTrigger) {
    $("batchTriggerInput").value = activeTrigger;
  } else if (typeof prefs.trigger_word === "string") {
    $("batchTriggerInput").value = prefs.trigger_word;
  }
  if (["prefix", "placeholder", "none"].includes(prefs.trigger_mode)) {
    $("batchTriggerMode").value = prefs.trigger_mode;
  }
  if (Number.isFinite(prefs.concurrency) && prefs.concurrency >= 1) {
    $("batchConcurrency").value = prefs.concurrency;
  } else {
    $("batchConcurrency").value = cfg.concurrency ?? 1;
  }
  if (Number.isFinite(prefs.max_image_side) && prefs.max_image_side >= 0) {
    $("batchMaxSide").value = prefs.max_image_side;
  } else {
    $("batchMaxSide").value = cfg.max_image_side ?? 1024;
  }
  if (Number.isFinite(prefs.temperature)) {
    $("batchTemperature").value = prefs.temperature;
  } else {
    $("batchTemperature").value = cfg.temperature ?? 0.2;
  }
  if (Number.isFinite(prefs.max_tokens) && prefs.max_tokens >= 64) {
    $("batchMaxTokens").value = prefs.max_tokens;
  } else {
    $("batchMaxTokens").value = cfg.max_tokens ?? 2048;
  }
  $("batchDisableReasoningCheck").checked = Boolean(prefs.disable_reasoning);
  if ($("batchIncludeZhCheck")) {
    $("batchIncludeZhCheck").checked = Boolean(prefs.include_zh_translation);
  }
  $("batchReasoningBudget").value = Number.isFinite(prefs.reasoning_budget_tokens) && prefs.reasoning_budget_tokens >= 0
    ? String(prefs.reasoning_budget_tokens)
    : "";
  syncReasoningBudgetInputState("batchDisableReasoningCheck", "batchReasoningBudget");
  if (typeof prefs.extra_instructions === "string") {
    $("batchExtraInput").value = prefs.extra_instructions;
  }
  if (typeof prefs.overwrite === "boolean") {
    $("batchOverwriteCheck").checked = prefs.overwrite;
  }
  if (typeof prefs.only_missing === "boolean") {
    $("batchOnlyMissingCheck").checked = prefs.only_missing;
  }
  syncBatchPresetFields({ keepCustomPrompt: true });
  renderSavedBatchExtrasSelect();
}

function getSavedBatchExtras() {
  return (state.config && Array.isArray(state.config.batch_saved_extra_instructions))
    ? state.config.batch_saved_extra_instructions
    : [];
}

function updateBatchExtraButtons() {
  const sel = $("batchSavedExtraSelect");
  const overwriteBtn = $("batchOverwriteExtraBtn");
  const delBtn = $("batchDeleteExtraBtn");
  if (!sel || !overwriteBtn || !delBtn) return;
  const hasSelected = Boolean(sel.value);
  const curText = ($("batchExtraInput") ? $("batchExtraInput").value : "").trim();
  delBtn.disabled = !hasSelected;
  overwriteBtn.disabled = !hasSelected || !curText;
}

function renderSavedBatchExtrasSelect(preferId = null) {
  const sel = $("batchSavedExtraSelect");
  if (!sel) return;
  const items = getSavedBatchExtras();
  sel.innerHTML = "";
  const placeholder = document.createElement("option");
  placeholder.value = "";
  placeholder.textContent = items.length ? t("batch.savedExtraCount", { n: items.length }) : t("batch.savedExtraEmpty");
  sel.appendChild(placeholder);
  items.forEach((it) => {
    const opt = document.createElement("option");
    opt.value = it.id;
    opt.textContent = it.name;
    sel.appendChild(opt);
  });
  if (preferId !== null) {
    sel.value = (preferId && items.some((x) => x.id === preferId)) ? preferId : "";
    state.batchSavedExtraId = sel.value;
  } else if (state.batchSavedExtraId && items.some((x) => x.id === state.batchSavedExtraId)) {
    sel.value = state.batchSavedExtraId;
  } else {
    const curText = ($("batchExtraInput") ? $("batchExtraInput").value : "").trim();
    const matched = curText ? items.find((x) => x.extra_instructions.trim() === curText) : null;
    sel.value = matched ? matched.id : "";
    state.batchSavedExtraId = sel.value;
  }
  updateBatchExtraButtons();
}

async function saveSavedBatchExtrasList(nextList, selectId = "") {
  const updated = await api("/api/config", {
    method: "POST",
    body: JSON.stringify({ batch_saved_extra_instructions: nextList }),
  });
  state.config = updated;
  renderSavedBatchExtrasSelect(selectId);
}

async function saveCurrentBatchExtra() {
  const extraText = $("batchExtraInput").value.trim();
  if (!extraText) {
    toast(t("toast.batchEnterExtra"), "err");
    return;
  }
  const defaultName = extraText.replace(/\s+/g, " ").slice(0, 16);
  const nameRaw = prompt(t("prompt.saveBatchExtra"), defaultName);
  if (nameRaw === null) return;
  const name = nameRaw.trim() || defaultName;
  const items = getSavedBatchExtras().slice();
  const existingIdx = items.findIndex((x) => x.name === name);
  const newId = existingIdx >= 0 ? items[existingIdx].id : `extra_${Date.now().toString(36)}`;
  const entry = { id: newId, name, extra_instructions: extraText };
  if (existingIdx >= 0) items[existingIdx] = entry;
  else items.unshift(entry);
  try {
    await saveSavedBatchExtrasList(items, newId);
    toast(t(existingIdx >= 0 ? "toast.batchExtraUpdated" : "toast.batchExtraSaved", { name }));
  } catch (err) {
    toast(err.message, "err");
  }
}

async function overwriteSelectedBatchExtra() {
  const sel = $("batchSavedExtraSelect");
  const targetId = sel.value;
  if (!targetId) return;
  const extraText = $("batchExtraInput").value.trim();
  if (!extraText) {
    toast(t("toast.batchEnterExtra"), "err");
    return;
  }
  const items = getSavedBatchExtras().slice();
  const idx = items.findIndex((x) => x.id === targetId);
  if (idx < 0) return;
  const found = items[idx];
  if (extraText !== found.extra_instructions.trim()) {
    if (!confirm(t("confirm.overwriteBatchExtra", { name: found.name }))) return;
  }
  items[idx] = { id: found.id, name: found.name, extra_instructions: extraText };
  try {
    await saveSavedBatchExtrasList(items, found.id);
    toast(t("toast.batchExtraUpdated", { name: found.name }));
  } catch (err) {
    toast(err.message, "err");
  }
}

async function deleteSelectedBatchExtra() {
  const sel = $("batchSavedExtraSelect");
  const targetId = sel.value;
  if (!targetId) return;
  const items = getSavedBatchExtras();
  const found = items.find((x) => x.id === targetId);
  if (!found) return;
  if (!confirm(t("confirm.deleteBatchExtra", { name: found.name }))) return;
  try {
    await saveSavedBatchExtrasList(items.filter((x) => x.id !== targetId), "");
    toast(t("toast.batchExtraDeleted", { name: found.name }));
  } catch (err) {
    toast(err.message, "err");
  }
}

function updateRecentFolders(list) {
  const dl = $("recentFoldersList");
  dl.innerHTML = "";
  (list || []).forEach((dir) => {
    const opt = document.createElement("option");
    opt.value = dir;
    dl.appendChild(opt);
  });
}

function normalizeFolderCmp(p) {
  return String(p || "").replace(/\\/g, "/").replace(/\/+$/, "").toLowerCase();
}

function getActiveCaptionRunStatuses() {
  if (!state.folder || !state.captionJobFolder) return null;
  if (normalizeFolderCmp(state.folder) !== normalizeFolderCmp(state.captionJobFolder)) return null;
  const map = state.captionRunStatuses;
  return (map && Object.keys(map).length) ? map : null;
}

function syncRunFilterUI(runStatuses) {
  const box = $("captionRunFilterTabs");
  if (!box) return;
  if (!runStatuses) {
    box.classList.add("hidden");
    state.runFilter = "";
    return;
  }
  let cPending = 0;
  let cDone = 0;
  let cFailed = 0;
  state.items.forEach((item) => {
    const st = runStatuses[item.rel_path];
    if (st === "pending" || st === "cancelled") cPending += 1;
    else if (st === "done") cDone += 1;
    else if (st === "error") cFailed += 1;
  });
  if (cPending + cDone + cFailed === 0) {
    box.classList.add("hidden");
    state.runFilter = "";
    return;
  }
  box.classList.remove("hidden");
  $("countRunPending").textContent = cPending;
  $("countRunDone").textContent = cDone;
  $("countRunFailed").textContent = cFailed;
  box.querySelectorAll("[data-run-filter]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.runFilter === state.runFilter);
  });
}

function getActiveRecaptionTask(relPath) {
  if (!relPath || !state.folder) return null;
  if (state.recaptionTasksFolder && normalizeFolderCmp(state.recaptionTasksFolder) !== normalizeFolderCmp(state.folder)) {
    return null;
  }
  const task = state.recaptionTasks[relPath];
  if (!task || (task.status !== "queued" && task.status !== "running")) return null;
  return task;
}

function formatRecaptionStatusText(task) {
  if (!task) return "";
  if (task.status === "running") {
    return t("recaption.runningStatus", { sec: (task.elapsed_sec ?? 0).toFixed(1) });
  }
  if (task.status === "queued") {
    const pos = task.queue_position || 1;
    const sec = (task.wait_sec ?? 0).toFixed(1);
    if (task.waiting_for_batch && task.blocking_item) {
      const name = task.blocking_item.split("/").pop();
      return t("recaption.queuedForBatch", { pos, name, sec });
    }
    if ((task.ahead_count || 0) > 0) {
      return t("recaption.queuedBehind", { pos, ahead: task.ahead_count, sec });
    }
    return t("recaption.queuedNext", { pos, sec });
  }
  return "";
}

function applyRecaptionThumbBadge(media, task) {
  let badge = media.querySelector(".recap-thumb-badge");
  if (task && (task.status === "queued" || task.status === "running")) {
    if (!badge) {
      badge = document.createElement("span");
      media.appendChild(badge);
    }
    badge.className = `recap-thumb-badge ${task.status}`;
    badge.textContent = task.status === "queued"
      ? t("recaption.badgeQueued", { pos: task.queue_position || 1 })
      : t("recaption.badgeRunning");
    badge.title = formatRecaptionStatusText(task);
  } else if (badge) {
    badge.remove();
  }
}

function applyRunThumbBadge(media, runStatus) {
  let badge = media.querySelector(".run-thumb-badge");
  if (runStatus === "done" || runStatus === "error") {
    if (!badge) {
      badge = document.createElement("span");
      media.appendChild(badge);
    }
    badge.className = `run-thumb-badge ${runStatus}`;
    badge.textContent = runStatus === "done" ? t("runBadge.done") : t("runBadge.error");
    badge.title = runStatus === "done" ? t("runBadge.doneTitle") : t("runBadge.errorTitle");
  } else if (badge) {
    badge.remove();
  }
}

function computeFiltered() {
  const q = state.search.trim().toLowerCase();
  const cAll = state.items.length;
  const cMissing = state.items.filter((x) => x.status === "missing").length;
  const cOk = state.items.filter((x) => x.status === "ok").length;
  const cIssue = state.items.filter((x) => x.status === "issue").length;
  $("countAll").textContent = cAll;
  $("countMissing").textContent = cMissing;
  $("countOk").textContent = cOk;
  $("countIssue").textContent = cIssue;

  const runStatuses = getActiveCaptionRunStatuses();
  syncRunFilterUI(runStatuses);

  state.filtered = state.items.filter((item) => {
    if (state.filter !== "all" && item.status !== state.filter) return false;
    if (state.runFilter && runStatuses) {
      const rs = runStatuses[item.rel_path] || "";
      if (state.runFilter === "pending") {
        if (rs !== "pending" && rs !== "cancelled") return false;
      } else if (rs !== state.runFilter) {
        return false;
      }
    }
    if (!q) return true;
    return (
      item.rel_path.toLowerCase().includes(q) ||
      (item.caption || "").toLowerCase().includes(q)
    );
  });
}

function renderThumbGrid(options = {}) {
  const { preserveScroll = false } = options;
  computeFiltered();
  const runStatuses = getActiveCaptionRunStatuses();
  const grid = $("thumbGrid");
  const prevScrollTop = preserveScroll ? grid.scrollTop : 0;

  if (!state.filtered.length) {
    grid.innerHTML = `<div class="empty-hint">${state.items.length ? t("caption.noMatch") : t("caption.emptyFolder")}</div>`;
    updateNavIndicator();
    return;
  }

  // Fast path: if folder and card order match, update status dots/active state in place
  // so polling never tears down <img> nodes or interrupts wheel scrolling.
  const curFolderKey = state.folder || "";
  const existingCards = grid.querySelectorAll(":scope > .thumb-card");
  if (
    grid.dataset.folder === curFolderKey &&
    existingCards.length === state.filtered.length &&
    state.filtered.every((item, i) => existingCards[i].dataset.path === item.rel_path)
  ) {
    state.filtered.forEach((item, i) => {
      const card = existingCards[i];
      card.classList.toggle("active", item.rel_path === state.selectedPath);
      const media = card.querySelector(".thumb-media");
      if (media) {
        applyRunThumbBadge(media, runStatuses ? runStatuses[item.rel_path] : "");
        applyRecaptionThumbBadge(media, getActiveRecaptionTask(item.rel_path));
      }
      const dot = card.querySelector(".status-dot");
      if (dot) {
        dot.className = `status-dot ${item.status}`;
        const labels = getIssueLabels(item);
        dot.title = labels.length ? labels.join(t("listSep")) : (item.status === "ok" ? t("status.ok") : t("status.missing"));
      }
    });
    updateNavIndicator();
    if (preserveScroll) grid.scrollTop = prevScrollTop;
    return;
  }

  grid.innerHTML = "";
  grid.dataset.folder = curFolderKey;
  const frag = document.createDocumentFragment();
  state.filtered.forEach((item) => {
    const card = document.createElement("div");
    card.className = `thumb-card${item.rel_path === state.selectedPath ? " active" : ""}`;
    card.dataset.path = item.rel_path;

    const media = document.createElement("div");
    media.className = "thumb-media";
    const img = document.createElement("img");
    img.loading = "lazy";
    img.decoding = "async";
    img.src = `/api/thumb?path=${encodeURIComponent(item.rel_path)}`;
    img.alt = item.name;
    media.appendChild(img);
    applyRunThumbBadge(media, runStatuses ? runStatuses[item.rel_path] : "");
    applyRecaptionThumbBadge(media, getActiveRecaptionTask(item.rel_path));

    const footer = document.createElement("div");
    footer.className = "thumb-footer";
    const name = document.createElement("span");
    name.className = "thumb-name";
    name.textContent = item.name;
    name.title = item.rel_path;
    const dot = document.createElement("span");
    dot.className = `status-dot ${item.status}`;
    const labels = getIssueLabels(item);
    dot.title = labels.length ? labels.join(t("listSep")) : (item.status === "ok" ? t("status.ok") : t("status.missing"));

    footer.append(name, dot);
    card.append(media, footer);
    card.addEventListener("click", () => selectImage(item.rel_path));
    frag.appendChild(card);
  });
  grid.appendChild(frag);
  if (preserveScroll) grid.scrollTop = prevScrollTop;
  updateNavIndicator();
}

function updateNavIndicator() {
  const idx = state.filtered.findIndex((x) => x.rel_path === state.selectedPath);
  $("indexIndicator").textContent = idx >= 0 ? `${idx + 1} / ${state.filtered.length}` : `0 / ${state.filtered.length}`;
  $("prevBtn").disabled = idx <= 0;
  $("nextBtn").disabled = idx < 0 || idx >= state.filtered.length - 1;
}

function getSelectedItem() {
  return state.items.find((x) => x.rel_path === state.selectedPath) || null;
}

function formatResolutionMeta(w, h, relPath) {
  return `${w > 0 ? w : "?"}×${h > 0 ? h : "?"}  ·  ${relPath}`;
}

function syncCaptionPreviewResolution() {
  const img = $("previewImg");
  if (!img || !img.naturalWidth || !img.naturalHeight) return;
  if (img.dataset.loadedFolder !== (state.folder || "") || img.dataset.loadedPath !== state.selectedPath) return;
  const item = getSelectedItem();
  if (!item || (item.width > 0 && item.height > 0)) return;
  item.width = img.naturalWidth;
  item.height = img.naturalHeight;
  $("currentFileMeta").textContent = formatResolutionMeta(item.width, item.height, item.rel_path);
}

function syncCurationPreviewResolution() {
  const img = $("curPreviewImg");
  if (!img || !img.naturalWidth || !img.naturalHeight) return;
  const c = state.curation;
  if (img.dataset.loadedFolder !== (state.folder || "") || img.dataset.loadedPath !== c.selectedPath) return;
  const it = c.items.find((x) => x.rel_path === c.selectedPath);
  if (!it || (it.w > 0 && it.h > 0)) return;
  it.w = img.naturalWidth;
  it.h = img.naturalHeight;
  $("curCurrentFileMeta").textContent = formatResolutionMeta(it.w, it.h, it.rel_path);
  const resCell = $("curMetaGrid").querySelector("[data-meta-res]");
  if (resCell) {
    resCell.textContent = it.skip ? `${it.w}×${it.h}` : `${it.w}×${it.h} (×${it.res_group_count})`;
  }
}

function selectImage(relPath, skipDirtyCheck = false) {
  if (!skipDirtyCheck && state.dirty && relPath !== state.selectedPath) {
    if (!confirm(t("confirm.unsavedSwitch"))) return;
  }
  const item = state.items.find((x) => x.rel_path === relPath);
  if (!item) return;
  state.selectedPath = relPath;
  state.dirty = false;

  document.querySelectorAll("#thumbGrid .thumb-card").forEach((el) => {
    el.classList.toggle("active", el.dataset.path === relPath);
  });

  $("currentFileName").textContent = item.name;
  $("currentFileMeta").textContent = formatResolutionMeta(item.width, item.height, item.rel_path);
  const img = $("previewImg");
  const isSameImage =
    img.dataset.loadedFolder === (state.folder || "") &&
    img.dataset.loadedPath === relPath &&
    !img.classList.contains("hidden");
  if (!isSameImage) {
    img.classList.remove("hidden", "zoomed");
    const stage = $("imageStage");
    if (stage) { stage.scrollLeft = 0; stage.scrollTop = 0; }
    img.dataset.loadedFolder = state.folder || "";
    img.dataset.loadedPath = relPath;
    img.src = `/api/image?path=${encodeURIComponent(item.rel_path)}`;
  } else if (img.complete && img.naturalWidth > 0) {
    syncCaptionPreviewResolution();
  }
  const stageHint = $("imageStage").querySelector(".empty-hint");
  if (stageHint) stageHint.classList.add("hidden");

  $("captionTextarea").value = item.caption || "";
  syncCaptionEditorReadonly(item);
  updateCharCount();
  renderIssueBadges(item);
  renderZhTranslation(item);
  restoreRecaptionFeedback(item.rel_path);
  updateNavIndicator();

  const activeCard = document.querySelector(`#thumbGrid .thumb-card[data-path="${CSS.escape(relPath)}"]`);
  if (activeCard) activeCard.scrollIntoView({ block: "nearest" });
}

async function toggleIgnoreCaptionIssues(item, ignore) {
  if (!item) return;
  try {
    const res = await api("/api/caption/ignore-issues", {
      method: "POST",
      body: JSON.stringify({
        rel_path: item.rel_path,
        ignore: Boolean(ignore),
        trigger_word: $("activeTriggerInput").value.trim(),
      }),
    });
    replaceItemInState(res.item);
    toast(t(ignore ? "toast.issueMarkedOk" : "toast.issueRestored"));
  } catch (err) {
    toast(err.message, "err");
  }
}

function renderIssueBadges(item) {
  const box = $("issueBadges");
  box.innerHTML = "";
  if (!item || typeof item !== "object" || Array.isArray(item)) return;
  const labels = getIssueLabels(item);
  if (labels.length) {
    labels.forEach((lbl) => {
      const span = document.createElement("span");
      span.className = "issue-pill";
      span.textContent = lbl;
      box.appendChild(span);
    });
    if (item.has_txt) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-ghost btn-sm issue-action-btn";
      btn.textContent = t("issue.markOk");
      btn.title = t("issue.markOkTitle");
      btn.addEventListener("click", () => toggleIgnoreCaptionIssues(item, true));
      box.appendChild(btn);
    }
    return;
  }
  if (item.issue_ignored && Array.isArray(item.ignored_issues) && item.ignored_issues.length) {
    const raw = Array.isArray(item.ignored_issue_labels) ? item.ignored_issue_labels : [];
    const ignoredLabels = item.ignored_issues.map((code, idx) => i18n.issueLabel(code, raw[idx] || code));
    const span = document.createElement("span");
    span.className = "issue-pill ignored";
    span.textContent = t("issue.ignoredPrefix", { labels: ignoredLabels.join(t("listSep")) });
    box.appendChild(span);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn btn-ghost btn-sm issue-action-btn";
    btn.textContent = t("issue.restoreCheck");
    btn.addEventListener("click", () => toggleIgnoreCaptionIssues(item, false));
    box.appendChild(btn);
  }
}

function renderZhTranslation(item) {
  const panel = $("zhTranslationPanel");
  const resizer = $("zhPanelResizer");
  const textEl = $("zhTranslationText");
  const badge = $("zhOutdatedBadge");
  const toggleBtn = $("zhToggleBtn");
  if (!panel || !textEl) return;
  const zh = item && typeof item.zh_translation === "string" ? item.zh_translation.trim() : "";
  if (!zh) {
    panel.classList.add("hidden");
    if (resizer) resizer.classList.add("hidden");
    textEl.textContent = "";
    if (badge) badge.classList.add("hidden");
    return;
  }
  panel.classList.remove("hidden");
  panel.classList.toggle("collapsed", Boolean(state.zhCollapsed));
  if (resizer) resizer.classList.toggle("hidden", Boolean(state.zhCollapsed));
  textEl.textContent = zh;
  if (badge) badge.classList.toggle("hidden", !item.zh_outdated);
  if (toggleBtn) {
    const label = t(state.zhCollapsed ? "editor.zhShow" : "editor.zhHide");
    toggleBtn.title = label;
    toggleBtn.setAttribute("aria-label", label);
    toggleBtn.setAttribute("aria-expanded", String(!state.zhCollapsed));
  }
}

async function clearCurrentZhTranslation() {
  const item = getSelectedItem();
  if (!item || !item.zh_translation) return;
  try {
    const res = await api("/api/caption/clear-translation", {
      method: "POST",
      body: JSON.stringify({
        rel_path: item.rel_path,
        trigger_word: $("activeTriggerInput").value.trim(),
      }),
    });
    replaceItemInState(res.item);
    toast(t("toast.zhCleared"));
  } catch (err) {
    toast(err.message, "err");
  }
}

function updateCharCount() {
  const len = $("captionTextarea").value.length;
  $("charCount").textContent = t("charCount", { n: len, dirty: "" });
  const badge = $("captionSaveStatusBadge");
  const hasItem = Boolean(state.selectedPath && getSelectedItem());
  if (badge) {
    if (!hasItem) {
      badge.classList.add("hidden");
      badge.classList.remove("saved", "dirty");
      badge.textContent = "";
    } else {
      const nextState = state.dirty ? "dirty" : "saved";
      const changed = !badge.classList.contains(nextState);
      badge.classList.remove("hidden", "saved", "dirty", "autosave");
      badge.classList.add(nextState);
      badge.textContent = t(state.dirty ? "status.unsaved" : "status.saved");
      if (changed) pulseBadge(badge);
    }
  }
  const revertBtn = $("revertBtn");
  const saveBtn = $("saveBtn");
  if (revertBtn) revertBtn.disabled = !hasItem || !state.dirty;
  if (saveBtn) saveBtn.disabled = !hasItem || !state.dirty;
}

function replaceItemInState(updated) {
  const idx = state.items.findIndex((x) => x.rel_path === updated.rel_path);
  if (idx >= 0) {
    state.items[idx] = updated;
  }
  renderThumbGrid();
  if (state.selectedPath === updated.rel_path) {
    $("captionTextarea").value = updated.caption || "";
    syncCaptionEditorReadonly(updated);
    state.dirty = false;
    updateCharCount();
    renderIssueBadges(updated);
    renderZhTranslation(updated);
  }
  saveFolderCache(state.folder, state.recursive, state.items);
}

const WORKSPACE_PREFS_STORAGE_KEY = "lora_captioner.workspace_prefs";

function createLocalPrefsBinder(storageKey, fieldIds) {
  function load() {
    try {
      const raw = localStorage.getItem(storageKey);
      if (!raw) return {};
      const parsed = JSON.parse(raw);
      return (parsed && typeof parsed === "object") ? parsed : {};
    } catch (_) {
      return {};
    }
  }
  function save() {
    try {
      const data = {};
      fieldIds.forEach((id) => {
        const el = $(id);
        if (!el) return;
        data[id] = el.type === "checkbox" ? Boolean(el.checked) : el.value;
      });
      localStorage.setItem(storageKey, JSON.stringify(data));
    } catch (_) {
      // Ignore storage errors.
    }
  }
  function restore(fallbacks = {}) {
    const saved = load();
    fieldIds.forEach((id) => {
      const el = $(id);
      if (!el) return;
      const hasSaved = Object.prototype.hasOwnProperty.call(saved, id);
      const val = hasSaved
        ? saved[id]
        : (Object.prototype.hasOwnProperty.call(fallbacks, id) ? fallbacks[id] : undefined);
      if (val === undefined) return;
      if (el.type === "checkbox") {
        el.checked = Boolean(val);
      } else {
        el.value = String(val);
      }
    });
  }
  function bind() {
    fieldIds.forEach((id) => {
      const el = $(id);
      if (!el) return;
      el.addEventListener("input", save);
      el.addEventListener("change", save);
    });
  }
  return { load, save, restore, bind };
}

const curationRunPrefs = createLocalPrefsBinder("lora_captioner.curation_run_prefs", [
  "curBaseCsvPathInput",
  "curPresetSelect",
  "curMinSide",
  "curMaxSide",
  "curRunSharpThreshold",
  "curConcurrency",
  "curMaxTokens",
  "curRunRecursiveCheck",
  "curDisableReasoningCheck",
  "curOverwriteCheck",
  "curOnlyNonCandidateCheck",
  "curExtraPrompt",
  "curAutoNextCheck",
]);

const curationExportPrefs = createLocalPrefsBinder("lora_captioner.curation_export_prefs", [
  "curExportCopyMode",
  "curExportOnConflictSelect",
  "curExportCaptionsCheck",
  "curBucketsCopyMode",
  "curBucketsOnConflictSelect",
]);

const bulkEditPrefs = createLocalPrefsBinder("lora_captioner.bulk_edit_prefs", [
  "bulkFindInput",
  "bulkReplaceInput",
  "bulkRemoveInput",
  "bulkRegexCheck",
]);

const prepPrefs = createLocalPrefsBinder("lora_captioner.prep_prefs", [
  "prepDhashThreshold",
  "prepExactOnlyCheck",
  "prepDropNoFaceCheck",
  "prepDropMultiFaceCheck",
  "prepFaceOnlyUnscannedCheck",
  "prepMinFaceSim",
  "prepMinFaceAreaPct",
  "prepMaxAbsYaw",
  "prepMinDetScore",
  "prepTargetTotal",
  "prepDefaultCap",
  "prepLandscapeRatio",
  "prepDropBlurPct",
  "prepStrategySelect",
  "prepExportModeSelect",
  "prepMaxSideInput",
  "prepQualityInput",
  "prepNamingSelect",
  "prepOnConflictSelect",
  "prepWriteManifestCheck",
  "prepMoveExactOnlyCheck",
  "prepMoveSidecarCheck",
]);

function loadWorkspacePrefs() {
  try {
    const raw = localStorage.getItem(WORKSPACE_PREFS_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return (parsed && typeof parsed === "object") ? parsed : {};
  } catch (_) {
    return {};
  }
}

function saveWorkspacePrefs(patch = {}) {
  try {
    const cur = loadWorkspacePrefs();
    const next = Object.assign({}, cur, patch);
    if (!next.curationCsvByFolder || typeof next.curationCsvByFolder !== "object") {
      next.curationCsvByFolder = {};
    }
    localStorage.setItem(WORKSPACE_PREFS_STORAGE_KEY, JSON.stringify(next));
  } catch (_) {
    // Ignore storage errors.
  }
}

function rememberCurationCsv(folderPath, csvPath) {
  if (!folderPath || !csvPath) return;
  const cur = loadWorkspacePrefs();
  const map = (cur.curationCsvByFolder && typeof cur.curationCsvByFolder === "object")
    ? Object.assign({}, cur.curationCsvByFolder)
    : {};
  map[normalizeLoraKey(folderPath)] = csvPath;
  saveWorkspacePrefs({ curationCsvByFolder: map });
}

async function loadCurationForCurrentFolder() {
  if (!state.folder) return;
  const wsPrefs = loadWorkspacePrefs();
  const savedCsv = wsPrefs.curationCsvByFolder && wsPrefs.curationCsvByFolder[normalizeLoraKey(state.folder)];
  if (savedCsv) {
    try {
      const snap = await api("/api/curation/load-csv", {
        method: "POST",
        body: JSON.stringify({ csv_path: savedCsv }),
      });
      applyCurationSnapshot(snap);
      return;
    } catch (_) {
      // Fall back to default curation state if CSV no longer exists.
    }
  }
  await loadCurationState();
}

const FOLDER_CACHE_STORAGE_KEY = "lora_captioner.folder_cache";
const FOLDER_CACHE_MAX_ITEMS = 5000;

function setFolderLoading(active, textKey = "topbar.loading") {
  const statusEl = $("folderLoadStatus");
  const textEl = $("folderLoadText");
  if (statusEl) statusEl.classList.toggle("hidden", !active);
  if (textEl && active) textEl.textContent = t(textKey);
  const refreshBtn = $("refreshFolderBtn");
  if (refreshBtn) refreshBtn.disabled = Boolean(active);
}

function syncCaptionEditorReadonly(item) {
  const ta = $("captionTextarea");
  if (!ta) return;
  const isCached = Boolean(item && item._cached);
  ta.readOnly = isCached;
  ta.placeholder = t(isCached ? "editor.syncingPlaceholder" : "editor.textareaPlaceholder");
}

function saveFolderCache(folder, recursive, items) {
  if (!folder || !Array.isArray(items) || items.length > FOLDER_CACHE_MAX_ITEMS) return;
  try {
    const slim = items.map((it) => ({
      rel_path: it.rel_path,
      name: it.name,
      width: Number(it.width) || 0,
      height: Number(it.height) || 0,
      has_txt: Boolean(it.has_txt),
      status: it.status || "missing",
    }));
    localStorage.setItem(FOLDER_CACHE_STORAGE_KEY, JSON.stringify({
      folder,
      recursive: Boolean(recursive),
      savedAt: Date.now(),
      items: slim,
    }));
  } catch (_) {
    // Ignore quota or storage errors.
  }
}

function loadFolderCache(folder, recursive) {
  if (!folder) return null;
  try {
    const raw = localStorage.getItem(FOLDER_CACHE_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw);
    if (!parsed || !Array.isArray(parsed.items)) return null;
    if (normalizeFolderCmp(parsed.folder) !== normalizeFolderCmp(folder)) return null;
    if (Boolean(parsed.recursive) !== Boolean(recursive)) return null;
    return parsed.items.map((it) => ({
      rel_path: String(it.rel_path || ""),
      name: String(it.name || ""),
      width: Number(it.width) || 0,
      height: Number(it.height) || 0,
      has_txt: Boolean(it.has_txt),
      caption: "",
      zh_translation: "",
      zh_outdated: false,
      char_count: 0,
      issues: [],
      issue_labels: [],
      ignored_issues: [],
      ignored_issue_labels: [],
      issue_ignored: false,
      status: it.status || "missing",
      _cached: true,
    })).filter((it) => it.rel_path);
  } catch (_) {
    return null;
  }
}

async function openFolder(folderPath, options = {}) {
  const { silent = false, useCachePreview = false, useDatasetIfReady = false } = options;
  const target = (folderPath ?? $("folderInput").value).trim();
  if (!target) {
    if (!silent) toast(t("toast.enterFolder"), "err");
    return;
  }
  const recursive = Boolean($("recursiveCheck").checked);
  const triggerWord = $("activeTriggerInput").value.trim();
  const seq = ++state.folderLoadSeq;
  if (state.folderFetchAbort) {
    try { state.folderFetchAbort.abort(); } catch (_) {}
  }
  const abortCtrl = typeof AbortController !== "undefined" ? new AbortController() : null;
  state.folderFetchAbort = abortCtrl;
  const fetchSignal = abortCtrl ? abortCtrl.signal : undefined;

  let hydratedFromCache = false;
  if (useCachePreview) {
    const cachedItems = loadFolderCache(target, recursive);
    if (cachedItems && cachedItems.length) {
      hydratedFromCache = true;
      state.folder = target;
      state.recursive = recursive;
      state.items = cachedItems;
      state.selectedPath = null;
      state.dirty = false;
      $("folderInput").value = target;
      renderThumbGrid();
      if (state.filtered.length) {
        selectImage(state.filtered[0].rel_path, true);
      }
      if (state.mode === "prep" && !state.prep.scanned) {
        renderPrepAll();
      }
    }
  }

  setFolderLoading(true, hydratedFromCache ? "topbar.syncing" : "topbar.loading");
  try {
    let data;
    if (useDatasetIfReady) {
      const tw = encodeURIComponent(triggerWord);
      data = await api(`/api/dataset?trigger_word=${tw}`, { signal: fetchSignal });
      data.recursive = recursive;
    } else {
      data = await api("/api/folder/open", {
        method: "POST",
        signal: fetchSignal,
        body: JSON.stringify({
          folder: target,
          recursive,
          trigger_word: triggerWord,
        }),
      });
    }
    if (seq !== state.folderLoadSeq) return;
    const prevFolder = state.folder;
    const prevSelected = hydratedFromCache ? state.selectedPath : null;
    const switchedFolder = !prevFolder || normalizeFolderCmp(prevFolder) !== normalizeFolderCmp(data.folder);
    state.folder = data.folder;
    state.recursive = Boolean(data.recursive);
    if (switchedFolder) {
      state.prep.loaded = false;
      state.prep.scanned = false;
      state.prep.items = [];
      state.prep.groups = [];
      state.prep.clusters = [];
      state.prep.counts = {};
      state.prep.selectedClusterId = "";
      state.prep.selectedPath = "";
    }
    state.items = data.items || [];
    if (!prevSelected || !state.items.some((x) => x.rel_path === prevSelected)) {
      state.selectedPath = null;
      state.dirty = false;
    }
    $("folderInput").value = data.folder;
    saveWorkspacePrefs({
      folder: data.folder,
      recursive: Boolean(data.recursive),
      triggerWord,
    });
    saveFolderCache(data.folder, data.recursive, state.items);
    if (Array.isArray(data.recent_folders)) {
      updateRecentFolders(data.recent_folders);
    }
    renderThumbGrid({ preserveScroll: hydratedFromCache });
    if (prevSelected && state.selectedPath === prevSelected) {
      const sel = getSelectedItem();
      if (sel) {
        $("currentFileMeta").textContent = formatResolutionMeta(sel.width, sel.height, sel.rel_path);
        if (!state.dirty) {
          $("captionTextarea").value = sel.caption || "";
        }
        syncCaptionEditorReadonly(sel);
        renderIssueBadges(sel);
        renderZhTranslation(sel);
        updateCharCount();
      }
    } else if (state.filtered.length) {
      selectImage(state.filtered[0].rel_path, true);
    } else {
      $("previewImg").classList.add("hidden");
      $("currentFileName").textContent = t("viewer.noneSelected");
      $("currentFileMeta").textContent = "";
      $("captionTextarea").value = "";
      syncCaptionEditorReadonly(null);
      renderZhTranslation(null);
      updateCharCount();
    }
    if (!silent) toast(t("toast.openedFolder", { n: data.total }));
    if (state.mode === "curation") {
      await loadCurationForCurrentFolder();
    } else {
      state.curation.loaded = false;
    }
    if (state.mode === "prep") {
      renderPrepAll();
      void loadPrepState();
    } else {
      state.prep.loaded = false;
    }
    if (switchedFolder) {
      state.recaptionTasks = {};
      state.recaptionTasksFolder = data.folder;
      void syncRecaptionQueueOnce({ silentFinished: true });
    }
  } catch (err) {
    if (seq === state.folderLoadSeq && !silent) toast(err.message, "err");
  } finally {
    if (seq === state.folderLoadSeq) {
      state.folderFetchAbort = null;
      setFolderLoading(false);
    }
  }
}

async function refreshCurrentFolder() {
  if (!state.folder) {
    await openFolder();
    return;
  }
  if (Boolean($("recursiveCheck").checked) !== Boolean(state.recursive)) {
    await openFolder(state.folder);
    return;
  }
  const seq = ++state.folderLoadSeq;
  setFolderLoading(true, "topbar.syncing");
  try {
    await refreshDataset({ seq });
    if (seq !== state.folderLoadSeq) return;
    if (state.mode === "curation") {
      await loadCurationForCurrentFolder();
      if (seq !== state.folderLoadSeq) return;
    } else {
      state.curation.loaded = false;
    }
    if (state.mode === "prep") {
      renderPrepAll();
      void loadPrepState();
    } else {
      state.prep.loaded = false;
    }
    toast(t("toast.refreshedFolder", { n: state.items.length }));
  } finally {
    if (seq === state.folderLoadSeq) setFolderLoading(false);
  }
}

async function refreshDataset(options = {}) {
  const { preserveScroll = false, seq = state.folderLoadSeq } = options;
  if (!state.folder) return;
  try {
    const tw = encodeURIComponent($("activeTriggerInput").value.trim());
    const data = await api(`/api/dataset?trigger_word=${tw}`);
    if (seq !== state.folderLoadSeq) return;
    state.items = data.items || [];
    saveFolderCache(state.folder, state.recursive, state.items);
    renderThumbGrid({ preserveScroll });
    const sel = getSelectedItem();
    if (sel && !state.dirty) {
      const nextCaption = sel.caption || "";
      if ($("captionTextarea").value !== nextCaption) {
        $("captionTextarea").value = nextCaption;
      }
      syncCaptionEditorReadonly(sel);
      renderIssueBadges(sel);
      renderZhTranslation(sel);
      updateCharCount();
    }
  } catch (err) {
    if (seq === state.folderLoadSeq) toast(err.message, "err");
  }
}

async function saveCurrent(advance = false) {
  const item = getSelectedItem();
  if (!item || item._cached) return;
  try {
    const updated = await api("/api/caption/save", {
      method: "POST",
      body: JSON.stringify({
        rel_path: item.rel_path,
        caption: $("captionTextarea").value,
        trigger_word: $("activeTriggerInput").value.trim(),
      }),
    });
    replaceItemInState(updated);
    toast(t("toast.saved", { name: item.name }));
    if (advance) {
      stepImage(1);
    }
  } catch (err) {
    toast(err.message, "err");
  }
}

function stepImage(delta) {
  const idx = state.filtered.findIndex((x) => x.rel_path === state.selectedPath);
  if (idx < 0) return;
  const next = state.filtered[idx + delta];
  if (next) selectImage(next.rel_path);
}

function syncRecaptionFeedbackUI() {
  const inp = $("recaptionFeedbackInput");
  const btn = $("recaptionOneBtn");
  const bar = $("recaptionStatusBar");
  const barText = $("recaptionStatusText");
  const cancelBtn = $("recaptionCancelBtn");
  if (!btn) return;
  const activeTask = getActiveRecaptionTask(state.selectedPath);
  if (activeTask) {
    btn.disabled = true;
    btn.classList.remove("btn-accent");
    btn.classList.add("btn-ghost");
    btn.textContent = activeTask.status === "queued"
      ? t("editor.recaptionQueued", { pos: activeTask.queue_position || 1 })
      : t("editor.recaptionRunning");
    if (bar && barText) {
      bar.classList.remove("hidden", "is-queued", "is-running");
      bar.classList.add(activeTask.status === "queued" ? "is-queued" : "is-running");
      barText.textContent = formatRecaptionStatusText(activeTask);
    }
    if (cancelBtn) cancelBtn.disabled = false;
    return;
  }
  btn.disabled = !getSelectedItem();
  const hasFeedback = Boolean(inp && inp.value.trim());
  btn.textContent = t(hasFeedback ? "editor.recaptionWithFeedback" : "editor.recaptionOne");
  btn.classList.toggle("btn-accent", hasFeedback);
  btn.classList.toggle("btn-ghost", !hasFeedback);
  if (bar) {
    bar.classList.add("hidden");
    bar.classList.remove("is-queued", "is-running");
  }
}

function restoreRecaptionFeedback(relPath) {
  const inp = $("recaptionFeedbackInput");
  if (!inp) return;
  inp.value = relPath ? (state.feedbackByPath[relPath] || "") : "";
  syncRecaptionFeedbackUI();
}

async function applyRecaptionQueueSnapshot(tasks, options = {}) {
  const { silentFinished = false } = options;
  const folderKey = normalizeFolderCmp(state.folder || "");
  if (!folderKey) return;
  const nextActive = {};
  let hasActive = false;
  let dirtyGrid = false;
  const prevKeys = Object.keys(state.recaptionTasks);
  const runStatuses = getActiveCaptionRunStatuses();

  (Array.isArray(tasks) ? tasks : []).forEach((task) => {
    if (normalizeFolderCmp(task.folder) !== folderKey) return;
    if (task.status === "queued" || task.status === "running") {
      hasActive = true;
      nextActive[task.rel_path] = task;
      dirtyGrid = true;
      return;
    }
    if (state.recaptionHandledIds.has(task.task_id)) return;
    state.recaptionHandledIds.add(task.task_id);
    dirtyGrid = true;
    if (silentFinished) return;
    const baseName = (task.rel_path || "").split("/").pop();
    if (task.status === "done" && task.result && task.result.item) {
      replaceItemInState(task.result.item);
      if (task.feedback && (state.feedbackByPath[task.rel_path] || "").trim() === task.feedback.trim()) {
        delete state.feedbackByPath[task.rel_path];
        if (state.selectedPath === task.rel_path && $("recaptionFeedbackInput")) {
          $("recaptionFeedbackInput").value = "";
        }
      }
      if (runStatuses) runStatuses[task.rel_path] = "done";
      const elapsed = task.result.result && task.result.result.elapsed_sec != null
        ? task.result.result.elapsed_sec
        : task.elapsed_sec;
      toast(t(task.feedback ? "toast.revised" : "toast.recaptioned", { name: baseName, sec: elapsed }));
    } else if (task.status === "error") {
      if (runStatuses) runStatuses[task.rel_path] = "error";
      toast(task.error || t("err.requestFailed", { status: 500 }), "err");
    } else if (task.status === "cancelled") {
      toast(t("recaption.toastCancelled", { name: baseName }));
    }
  });

  if (prevKeys.length !== Object.keys(nextActive).length) dirtyGrid = true;
  state.recaptionTasksFolder = state.folder;
  state.recaptionTasks = nextActive;
  if (dirtyGrid) renderThumbGrid({ preserveScroll: true });
  syncRecaptionFeedbackUI();

  if (hasActive) {
    startRecaptionQueuePolling();
  } else if (state.recaptionPollTimer) {
    clearInterval(state.recaptionPollTimer);
    state.recaptionPollTimer = null;
  }
}

async function syncRecaptionQueueOnce(options = {}) {
  if (!state.folder) return;
  try {
    const data = await api("/api/caption/recaption/queue");
    await applyRecaptionQueueSnapshot(data.tasks || [], options);
  } catch {
    // ignore transient errors
  }
}

function startRecaptionQueuePolling() {
  if (state.recaptionPollTimer) return;
  state.recaptionPollTimer = setInterval(() => {
    void syncRecaptionQueueOnce({ silentFinished: false });
  }, 600);
}

async function cancelCurrentRecaption() {
  const activeTask = getActiveRecaptionTask(state.selectedPath);
  if (!activeTask) return;
  const cancelBtn = $("recaptionCancelBtn");
  if (cancelBtn) cancelBtn.disabled = true;
  try {
    const res = await api("/api/caption/recaption/cancel", {
      method: "POST",
      body: JSON.stringify({ task_id: activeTask.task_id }),
    });
    if (!res || !res.ok) {
      toast(t("recaption.toastCancelFailed", { msg: (res && res.message) || "" }), "err");
    }
    await syncRecaptionQueueOnce({ silentFinished: false });
  } catch (err) {
    if (cancelBtn) cancelBtn.disabled = false;
    toast(err.message, "err");
  }
}

async function recaptionCurrent() {
  const item = getSelectedItem();
  if (!item) return;
  const existing = getActiveRecaptionTask(item.rel_path);
  if (existing) {
    toast(t("recaption.toastAlreadyQueued", { pos: existing.queue_position || 1 }));
    return;
  }
  const inp = $("recaptionFeedbackInput");
  const feedback = inp ? inp.value.trim() : "";
  const targetPath = item.rel_path;
  const btn = $("recaptionOneBtn");
  btn.disabled = true;
  try {
    const params = readCaptionParamsFromForm();
    params.trigger_word = $("activeTriggerInput").value.trim() || params.trigger_word;
    const payload = Object.assign({ rel_path: targetPath }, params);
    if (feedback) {
      payload.revision_feedback = feedback;
      payload.current_caption = $("captionTextarea").value.trim();
    }
    const res = await api("/api/caption/one/enqueue", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    const task = res && res.task;
    if (task) {
      state.recaptionTasksFolder = state.folder;
      state.recaptionTasks[targetPath] = task;
      renderThumbGrid({ preserveScroll: true });
      syncRecaptionFeedbackUI();
      startRecaptionQueuePolling();
      if (res.already_queued) {
        toast(t("recaption.toastAlreadyQueued", { pos: task.queue_position || 1 }));
      } else if (task.status === "queued") {
        toast(t("recaption.toastQueued", { pos: task.queue_position || 1, name: item.name }));
      }
    }
  } catch (err) {
    toast(err.message, "err");
    syncRecaptionFeedbackUI();
  }
}

function showJobBanner(job, kind = "") {
  if (kind && state.activeJobKind && kind !== state.activeJobKind && state.lastJob && state.lastJob.status === "running") {
    return;
  }
  const banner = $("jobBanner");
  if (!job) {
    state.lastJob = null;
    banner.classList.add("hidden");
    return;
  }
  const prev = state.lastJob;
  if (
    prev &&
    prev.job_id &&
    job.job_id === prev.job_id &&
    job.status === "running" &&
    prev.status === "running" &&
    Number(job.completed || 0) < Number(prev.completed || 0)
  ) {
    return;
  }
  const switchedJob = !prev || prev.job_id !== job.job_id;
  state.lastJob = job;
  if (kind) state.activeJobKind = kind;
  if ((kind || state.activeJobKind) === "caption" && job.item_statuses && typeof job.item_statuses === "object") {
    state.captionJobFolder = job.folder || state.folder || "";
    state.captionRunStatuses = job.item_statuses;
  }
  banner.classList.remove("hidden");
  const activeKind = kind || state.activeJobKind || "";
  const kindEl = $("jobKindLabel");
  if (kindEl) {
    const kindKey = activeKind ? `job.kind.${activeKind}` : "";
    const kindText = kindKey ? t(kindKey) : "";
    if (kindText && kindText !== kindKey) {
      kindEl.textContent = kindText;
      kindEl.classList.remove("hidden");
    } else {
      kindEl.textContent = "";
      kindEl.classList.add("hidden");
    }
  }
  const badge = $("jobStatusBadge");
  badge.className = `badge ${job.status === "running" ? "" : job.status}`;
  badge.textContent = t(`job.status.${job.status}`) !== `job.status.${job.status}`
    ? t(`job.status.${job.status}`)
    : job.status;

  const rawPct = job.total > 0 ? Math.min(100, Math.max(0, (job.completed / job.total) * 100)) : 0;
  const pct = Math.round(rawPct);
  const barPct = job.completed > 0 ? Math.max(1, rawPct) : 0;
  const bar = $("jobProgressBar");
  if (switchedJob) {
    bar.style.transition = "none";
    bar.style.width = `${barPct}%`;
    void bar.offsetWidth;
    bar.style.transition = "";
  } else {
    bar.style.width = `${barPct}%`;
  }
  const pctLabel = rawPct > 0 && rawPct < 1 ? rawPct.toFixed(1) : String(pct);
  $("jobProgressText").textContent = `${job.completed} / ${job.total} (${pctLabel}%)`;
  $("jobStatsText").textContent = t("job.stats", {
    done: job.done,
    skipped: job.skipped,
    failed: job.failed,
    elapsed: job.elapsed_sec,
  });
  const curText = job.last_error || job.current || "";
  const curEl = $("jobCurrentFile");
  curEl.textContent = curText;
  curEl.title = curText;
  $("cancelJobBtn").classList.toggle(
    "hidden",
    job.status !== "running" || activeKind === "prep_face_install"
  );
}

function startJobPolling() {
  if (state.jobTimer) clearInterval(state.jobTimer);
  let lastCompleted = -1;
  state.jobTimer = setInterval(async () => {
    try {
      const { job } = await api("/api/jobs/current");
      showJobBanner(job, "caption");
      if (!job) {
        clearInterval(state.jobTimer);
        state.jobTimer = null;
        return;
      }
      if (job.status === "running") {
        if (job.completed !== lastCompleted) {
          lastCompleted = job.completed;
          await refreshDataset({ preserveScroll: true });
        }
      } else {
        clearInterval(state.jobTimer);
        state.jobTimer = null;
        await refreshDataset({ preserveScroll: true });
        toast(
          job.status === "done"
            ? t("toast.batchDone", { done: job.done, skipped: job.skipped, failed: job.failed })
            : t("toast.batchStatus", { status: t(`job.status.${job.status}`) }),
          job.failed > 0 || job.status === "error" ? "err" : "ok"
        );
      }
    } catch {
      // ignore transient polling errors
    }
  }, 1500);
}

async function startBatchJob() {
  if (!state.folder) {
    toast(t("toast.openFolderFirst"), "err");
    return;
  }
  const onlyMissing = $("batchOnlyMissingCheck").checked;
  const onlyPaths = onlyMissing
    ? state.items.filter((x) => x.status !== "ok").map((x) => x.rel_path)
    : null;
  if (onlyPaths && onlyPaths.length === 0) {
    toast(t("toast.noMissingOrIssue"));
    return;
  }
  const payload = Object.assign(readCaptionParamsFromForm(), {
    overwrite: $("batchOverwriteCheck").checked,
    concurrency: parseInt($("batchConcurrency").value, 10) || 1,
    only_rel_paths: onlyPaths,
  });
  $("activeTriggerInput").value = payload.trigger_word;
  saveWorkspacePrefs({ triggerWord: payload.trigger_word });
  saveCurrentBatchFormPrefs();
  try {
    const job = await api("/api/jobs/start", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    closeModal("batchModal");
    state.activeJobKind = "caption";
    showJobBanner(job, "caption");
    renderThumbGrid({ preserveScroll: true });
    startJobPolling();
  } catch (err) {
    toast(err.message, "err");
  }
}

function loadSettingsIntoForm() {
  const c = state.config || {};
  $("cfgApiUrl").value = c.api_url || "";
  $("cfgApiKey").value = "";
  $("cfgApiKey").placeholder = c.has_api_key ? t("settings.apiKeySaved") : "EMPTY";
  $("cfgModel").value = c.model || "";
  $("cfgTimeout").value = c.timeout_sec ?? 120;
}

async function saveSettings() {
  try {
    const payload = {
      api_url: $("cfgApiUrl").value.trim(),
      model: $("cfgModel").value.trim(),
      timeout_sec: parseInt($("cfgTimeout").value, 10) || 120,
    };
    const typedKey = $("cfgApiKey").value.trim();
    if (typedKey) {
      payload.api_key = typedKey;
    }
    const updated = await api("/api/config", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    state.config = updated;
    $("cfgApiKey").value = "";
    $("cfgApiKey").placeholder = updated.has_api_key ? t("settings.apiKeySaved") : "EMPTY";
    toast(t("toast.settingsSaved"));
  } catch (err) {
    toast(err.message, "err");
  }
}

async function fetchModels() {
  const btn = $("fetchModelsBtn");
  btn.disabled = true;
  btn.textContent = t("settings.detecting");
  try {
    const url = encodeURIComponent($("cfgApiUrl").value.trim());
    const typedKey = $("cfgApiKey").value.trim();
    const keyParam = typedKey ? `&api_key=${encodeURIComponent(typedKey)}` : "";
    const { models } = await api(`/api/models?api_url=${url}${keyParam}`);
    const dl = $("modelsDatalist");
    dl.innerHTML = "";
    models.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m;
      dl.appendChild(opt);
    });
    if (models.length && !$("cfgModel").value.trim()) {
      $("cfgModel").value = models[0];
    }
    toast(t("toast.modelsFound", { n: models.length }));
  } catch (err) {
    toast(err.message, "err");
  } finally {
    btn.disabled = false;
    btn.textContent = t("settings.detect");
  }
}

async function runBulkEdit(dryRun) {
  if (!state.folder) {
    toast(t("toast.openFolderFirst"), "err");
    return;
  }
  const removePhrases = $("bulkRemoveInput").value
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  try {
    const res = await api("/api/bulk-edit", {
      method: "POST",
      body: JSON.stringify({
        find: $("bulkFindInput").value,
        replace: $("bulkReplaceInput").value,
        use_regex: $("bulkRegexCheck").checked,
        prepend_trigger: $("bulkPrependInput").value.trim(),
        remove_phrases: removePhrases,
        dry_run: dryRun,
      }),
    });
    const box = $("bulkPreviewBox");
    box.innerHTML = "";
    const summary = document.createElement("div");
    summary.className = "muted";
    summary.textContent = t(dryRun ? "tools.bulkSummaryPreview" : "tools.bulkSummaryApplied", {
      scanned: res.scanned,
      changed: res.changed_count,
    });
    box.appendChild(summary);
    res.changes.slice(0, 30).forEach((ch) => {
      const d = document.createElement("div");
      d.className = "diff-item";
      const pEl = document.createElement("div");
      pEl.className = "mono";
      pEl.textContent = ch.rel_path;
      const bEl = document.createElement("div");
      bEl.className = "diff-before";
      bEl.textContent = `- ${ch.before}`;
      const aEl = document.createElement("div");
      aEl.className = "diff-after";
      aEl.textContent = `+ ${ch.after}`;
      d.append(pEl, bEl, aEl);
      box.appendChild(d);
    });
    if (!dryRun) {
      await refreshDataset();
      toast(t("toast.bulkApplied", { n: res.changed_count }));
    }
  } catch (err) {
    toast(err.message, "err");
  }
}

function openModal(id) { $(id).classList.remove("hidden"); }
function closeModal(id) { $(id).classList.add("hidden"); }

function initImagePanZoom(stageEl, imgEl) {
  if (!stageEl || !imgEl) return;
  imgEl.draggable = false;
  let dragging = false;
  let moved = false;
  let startX = 0;
  let startY = 0;
  let startScrollLeft = 0;
  let startScrollTop = 0;
  let suppressClick = false;

  imgEl.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    if (!imgEl.classList.contains("zoomed")) return;
    e.preventDefault();
    dragging = true;
    moved = false;
    startX = e.clientX;
    startY = e.clientY;
    startScrollLeft = stageEl.scrollLeft;
    startScrollTop = stageEl.scrollTop;
    stageEl.classList.add("is-panning");
    imgEl.setPointerCapture(e.pointerId);
  });

  imgEl.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    const dx = e.clientX - startX;
    const dy = e.clientY - startY;
    if (Math.abs(dx) > 4 || Math.abs(dy) > 4) moved = true;
    stageEl.scrollLeft = startScrollLeft - dx;
    stageEl.scrollTop = startScrollTop - dy;
  });

  const endDrag = () => {
    if (!dragging) return;
    dragging = false;
    stageEl.classList.remove("is-panning");
    if (moved) {
      suppressClick = true;
      setTimeout(() => { suppressClick = false; }, 0);
    }
  };
  imgEl.addEventListener("pointerup", endDrag);
  imgEl.addEventListener("pointercancel", endDrag);

  imgEl.addEventListener("click", (e) => {
    if (suppressClick) {
      e.preventDefault();
      e.stopPropagation();
      return;
    }
    const willZoom = !imgEl.classList.contains("zoomed");
    if (willZoom) {
      const rect = imgEl.getBoundingClientRect();
      const relX = rect.width > 0 ? Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width)) : 0.5;
      const relY = rect.height > 0 ? Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height)) : 0.5;
      imgEl.classList.add("zoomed");
      requestAnimationFrame(() => {
        stageEl.scrollLeft = Math.max(0, imgEl.offsetWidth * relX - stageEl.clientWidth / 2);
        stageEl.scrollTop = Math.max(0, imgEl.offsetHeight * relY - stageEl.clientHeight / 2);
      });
    } else {
      imgEl.classList.remove("zoomed");
      stageEl.scrollLeft = 0;
      stageEl.scrollTop = 0;
    }
  });
}

function wireEvents() {
  $("openFolderBtn").addEventListener("click", () => openFolder());
  $("refreshFolderBtn").addEventListener("click", () => refreshCurrentFolder());
  $("folderInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") openFolder();
  });
  $("pickFolderBtn").addEventListener("click", async () => {
    try {
      const { folder } = await api("/api/pick-folder", { method: "POST" });
      if (folder) openFolder(folder);
    } catch (err) {
      toast(err.message, "err");
    }
  });

  document.querySelectorAll(".filter-tabs .tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".filter-tabs .tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.filter = btn.dataset.filter;
      renderThumbGrid();
    });
  });

  document.querySelectorAll("[data-run-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const next = btn.dataset.runFilter || "";
      state.runFilter = state.runFilter === next ? "" : next;
      renderThumbGrid();
    });
  });

  $("searchInput").addEventListener("input", (e) => {
    state.search = e.target.value;
    renderThumbGrid();
  });

  $("prevBtn").addEventListener("click", () => stepImage(-1));
  $("nextBtn").addEventListener("click", () => stepImage(1));
  initImagePanZoom($("imageStage"), $("previewImg"));
  $("previewImg").addEventListener("load", syncCaptionPreviewResolution);

  $("captionTextarea").addEventListener("input", () => {
    state.dirty = true;
    updateCharCount();
  });

  $("insertTriggerBtn").addEventListener("click", () => {
    const tw = $("activeTriggerInput").value.trim();
    if (!tw) { toast(t("toast.enterTriggerFirst"), "err"); return; }
    const sep = (state.config && state.config.trigger_separator) || ", ";
    const cur = $("captionTextarea").value.trim();
    if (!cur.toLowerCase().includes(tw.toLowerCase())) {
      $("captionTextarea").value = cur ? `${tw}${sep}${cur}` : tw;
      state.dirty = true;
      updateCharCount();
    }
  });

  $("activeTriggerInput").addEventListener("input", () => {
    saveWorkspacePrefs({ triggerWord: $("activeTriggerInput").value.trim() });
  });
  $("activeTriggerInput").addEventListener("change", () => {
    saveWorkspacePrefs({ triggerWord: $("activeTriggerInput").value.trim() });
    refreshDataset();
  });

  $("revertBtn").addEventListener("click", () => {
    const item = getSelectedItem();
    if (!item) return;
    $("captionTextarea").value = item.caption || "";
    state.dirty = false;
    updateCharCount();
  });
  $("saveBtn").addEventListener("click", () => saveCurrent(false));
  $("saveNextBtn").addEventListener("click", () => saveCurrent(true));
  $("deleteImgBtn").addEventListener("click", deleteCurrentImage);
  $("zhToggleBtn").addEventListener("click", () => {
    state.zhCollapsed = !state.zhCollapsed;
    const cur = loadCollapsedZones();
    cur.zhTranslationPanel = state.zhCollapsed;
    saveCollapsedZones(cur);
    renderZhTranslation(getSelectedItem());
  });
  $("zhClearBtn").addEventListener("click", clearCurrentZhTranslation);
  $("recaptionOneBtn").addEventListener("click", recaptionCurrent);
  $("recaptionCancelBtn").addEventListener("click", cancelCurrentRecaption);
  $("recaptionFeedbackInput").addEventListener("input", () => {
    if (state.selectedPath) {
      const val = $("recaptionFeedbackInput").value;
      if (val) state.feedbackByPath[state.selectedPath] = val;
      else delete state.feedbackByPath[state.selectedPath];
    }
    syncRecaptionFeedbackUI();
  });
  $("recaptionFeedbackInput").addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      e.stopPropagation();
      recaptionCurrent();
    }
  });
  $("recaptionOptsToggleBtn").addEventListener("click", () => openCaptionModal("single"));
  $("saveSingleParamsBtn").addEventListener("click", () => {
    const tw = $("batchTriggerInput").value.trim();
    $("activeTriggerInput").value = tw;
    saveWorkspacePrefs({ triggerWord: tw });
    saveCurrentBatchFormPrefs();
    closeModal("batchModal");
  });
  $("singleRunFromModalBtn").addEventListener("click", () => {
    const tw = $("batchTriggerInput").value.trim();
    $("activeTriggerInput").value = tw;
    saveWorkspacePrefs({ triggerWord: tw });
    saveCurrentBatchFormPrefs();
    closeModal("batchModal");
    recaptionCurrent();
  });

  // Batch modal
  $("openBatchModalBtn").addEventListener("click", () => openCaptionModal("batch"));
  $("batchPresetSelect").addEventListener("change", () => {
    syncBatchPresetFields();
    saveCurrentBatchFormPrefs();
  });
  ["batchTriggerInput", "batchExtraInput", "batchSystemPrompt", "batchConcurrency", "batchMaxSide", "batchTemperature", "batchMaxTokens", "batchReasoningBudget"].forEach((id) => {
    $(id).addEventListener("input", saveCurrentBatchFormPrefs);
  });
  ["batchTriggerMode", "batchOverwriteCheck", "batchOnlyMissingCheck", "batchIncludeZhCheck"].forEach((id) => {
    $(id).addEventListener("change", saveCurrentBatchFormPrefs);
  });
  $("batchDisableReasoningCheck").addEventListener("change", () => {
    syncReasoningBudgetInputState("batchDisableReasoningCheck", "batchReasoningBudget");
    saveCurrentBatchFormPrefs();
  });
  $("batchExtraInput").addEventListener("input", updateBatchExtraButtons);
  $("batchSavedExtraSelect").addEventListener("change", () => {
    const id = $("batchSavedExtraSelect").value;
    state.batchSavedExtraId = id;
    if (id) {
      const found = getSavedBatchExtras().find((x) => x.id === id);
      if (found) {
        $("batchExtraInput").value = found.extra_instructions;
        saveCurrentBatchFormPrefs();
      }
    }
    updateBatchExtraButtons();
  });
  $("batchSaveExtraBtn").addEventListener("click", saveCurrentBatchExtra);
  $("batchOverwriteExtraBtn").addEventListener("click", overwriteSelectedBatchExtra);
  $("batchDeleteExtraBtn").addEventListener("click", deleteSelectedBatchExtra);
  $("batchSavePresetBtn").addEventListener("click", openPresetEditorFromBatch);
  $("batchManagePresetsBtn").addEventListener("click", openPresetManagerFromBatch);
  $("startBatchBtn").addEventListener("click", startBatchJob);
  $("cancelJobBtn").addEventListener("click", async () => {
    const cancelMap = {
      curation: "/api/curation/cancel",
      prep: "/api/prep/cancel",
      prep_face: "/api/prep/face/cancel",
      prep_export: "/api/prep/export/cancel",
      prep_move: "/api/prep/move-dupes/cancel",
    };
    const endpoint = cancelMap[state.activeJobKind] || "/api/jobs/cancel";
    await api(endpoint, { method: "POST" });
    toast(t("toast.cancelSent"));
  });

  // Bulk Edit modal
  $("openToolsModalBtn").addEventListener("click", () => {
    $("bulkPrependInput").value = $("activeTriggerInput").value.trim();
    openModal("toolsModal");
  });
  $("langToggleBtn").addEventListener("click", () => {
    i18n.toggleLang();
    rerenderForLanguage();
  });
  $("bulkPreviewBtn").addEventListener("click", () => runBulkEdit(true));
  $("bulkApplyBtn").addEventListener("click", () => runBulkEdit(false));

  // Settings modal (shared VLM connection fields)
  $("openSettingsModalBtn").addEventListener("click", () => {
    loadSettingsIntoForm();
    openModal("settingsModal");
  });
  $("presetNewBtn").addEventListener("click", startNewPresetDraft);
  $("pmDuplicateBtn").addEventListener("click", duplicateCurrentPresetDraft);
  $("pmSaveBtn").addEventListener("click", savePresetFromEditor);
  $("pmDeleteBtn").addEventListener("click", deletePresetFromEditor);
  $("fetchModelsBtn").addEventListener("click", fetchModels);
  $("saveSettingsBtn").addEventListener("click", saveSettings);

  document.querySelectorAll("[data-close]").forEach((el) => {
    el.addEventListener("click", () => closeModal(el.dataset.close));
  });

  document.addEventListener("keydown", (e) => {
    const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : "";
    const typing = tag === "input" || tag === "textarea" || tag === "select";

    if (e.key === "Escape") {
      document.querySelectorAll(".modal").forEach((m) => m.classList.add("hidden"));
      return;
    }

    if (state.mode === "curation") {
      if (typing) return;
      const anyModalOpen = Array.from(document.querySelectorAll(".modal")).some((m) => !m.classList.contains("hidden"));
      if (anyModalOpen) return;
      const k = e.key.toLowerCase();
      if (k === "t") {
        e.preventDefault();
        setCurationDecision("train");
      } else if (k === "v") {
        e.preventDefault();
        setCurationDecision("val");
      } else if (k === "s") {
        e.preventDefault();
        setCurationDecision("skip");
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        stepCurationImage(-1);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        stepCurationImage(1);
      }
      return;
    }

    if (state.mode === "prep") {
      if (typing) return;
      const anyModalOpen = Array.from(document.querySelectorAll(".modal")).some((m) => !m.classList.contains("hidden"));
      if (anyModalOpen) return;
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        stepPrepImage(-1);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        stepPrepImage(1);
      }
      return;
    }

    if (state.mode === "metadata") return;

    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
      e.preventDefault();
      saveCurrent(false);
    } else if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      saveCurrent(true);
    } else if (e.altKey && e.key === "ArrowLeft") {
      e.preventDefault();
      stepImage(-1);
    } else if (e.altKey && e.key === "ArrowRight") {
      e.preventDefault();
      stepImage(1);
    }
  });

  wirePrepEvents();
  wireCurationEvents();
  wireMetadataEvents();
}

// ---------------- Curation Workbench ----------------

const MODE_STORAGE_KEY = "lora_captioner.mode";

function getSavedMode() {
  try {
    const v = localStorage.getItem(MODE_STORAGE_KEY);
    return (v === "prep" || v === "curation" || v === "metadata") ? v : "caption";
  } catch (_) {
    return "caption";
  }
}

function saveMode(mode) {
  try {
    const v = (mode === "prep" || mode === "curation" || mode === "metadata") ? mode : "caption";
    localStorage.setItem(MODE_STORAGE_KEY, v);
  } catch (_) {
    // Ignore storage errors (e.g. private browsing restrictions).
  }
}

function setMode(mode, options = {}) {
  const { persist = true, load = true } = options;
  state.mode = (mode === "prep" || mode === "curation" || mode === "metadata") ? mode : "caption";
  if (persist) saveMode(state.mode);
  $("modePrepBtn").classList.toggle("active", state.mode === "prep");
  $("modeCaptionBtn").classList.toggle("active", state.mode === "caption");
  $("modeCurationBtn").classList.toggle("active", state.mode === "curation");
  $("modeMetadataBtn").classList.toggle("active", state.mode === "metadata");
  $("prepWorkspace").classList.toggle("hidden", state.mode !== "prep");
  $("captionWorkspace").classList.toggle("hidden", state.mode !== "caption");
  $("curationWorkspace").classList.toggle("hidden", state.mode !== "curation");
  $("metadataWorkspace").classList.toggle("hidden", state.mode !== "metadata");
  $("captionTopActions").classList.toggle("hidden", state.mode !== "caption");
  $("curationTopActions").classList.toggle("hidden", state.mode !== "curation");
  $("metadataTopActions").classList.toggle("hidden", state.mode !== "metadata");
  const folderBar = document.querySelector(".folder-bar");
  if (folderBar) folderBar.classList.toggle("hidden", state.mode === "metadata");
  const topbarDivider = document.querySelector(".topbar-divider");
  if (topbarDivider) topbarDivider.classList.toggle("hidden", state.mode === "metadata");
  if (load && state.mode === "curation" && state.folder) {
    loadCurationForCurrentFolder();
  } else if (load && state.mode === "prep" && state.folder) {
    renderPrepAll();
    loadPrepState();
  }
}

function applyCurationSnapshot(snap, options = {}) {
  const { preserveScroll = false } = options;
  const c = state.curation;
  const grid = $("curThumbGrid");
  const prevScrollTop = (preserveScroll && grid) ? grid.scrollTop : 0;
  c.loaded = true;
  c.items = snap.items || [];
  c.total = snap.total || 0;
  c.checkedCount = snap.checked_count || 0;
  c.sharpThreshold = snap.sharp_threshold ?? 25;
  c.csvPath = snap.csv_path || "";
  c.nextCsvPath = snap.next_csv_path || "";
  c.selectionPath = snap.selection_path || "";
  c.meta = snap.meta || {};
  c.defaultExportDir = snap.default_export_dir || "";
  c.defaultReviewDir = snap.default_review_dir || "";
  c.buckets = snap.buckets || [];
  if (snap.presets && snap.presets.length) c.presets = snap.presets;
  c.framingValues = snap.framing_values || c.framingValues;
  c.angleValues = snap.angle_values || c.angleValues;
  c.bucketCounts = snap.bucket_counts || {};
  c.decisionCounts = snap.decision_counts || {};
  c.matrix = snap.matrix || {};

  $("curSharpInput").value = c.sharpThreshold;
  $("curProgressSummary").textContent = t("cur.progressSummary", { checked: c.checkedCount, total: c.total });
  populateCurationSelects();
  renderCurationBucketTabs();
  renderCurationMatrix();
  renderCurationGrid({ preserveScroll });

  if (c.selectedPath && c.items.some((x) => x.rel_path === c.selectedPath)) {
    selectCurationImage(c.selectedPath, { scroll: !preserveScroll });
  } else if (c.filtered.length) {
    selectCurationImage(c.filtered[0].rel_path, { scroll: !preserveScroll });
  } else {
    c.selectedPath = null;
    $("curPreviewImg").classList.add("hidden");
    $("curCurrentFileName").textContent = t("viewer.noneSelected");
    $("curCurrentFileMeta").textContent = "";
    $("curMetaGrid").innerHTML = "";
    $("curNoteBox").textContent = "—";
    $("curCaptionBox").textContent = "—";
  }

  if (preserveScroll && grid) {
    grid.scrollTop = prevScrollTop;
  }

  if (snap.job && snap.job.status === "running") {
    showJobBanner(snap.job, "curation");
    if (!state.curJobTimer) startCurationJobPolling();
  }
  void syncCurationRecheckQueueOnce({ silentFinished: true });
}

async function loadCurationState(sharpOverride = null, options = {}) {
  if (!state.folder) return;
  try {
    const qs = sharpOverride !== null ? `?sharp_threshold=${encodeURIComponent(sharpOverride)}` : "";
    const snap = await api(`/api/curation/state${qs}`);
    applyCurationSnapshot(snap, options);
  } catch (err) {
    toast(err.message, "err");
  }
}

function populateCurationSelects() {
  const c = state.curation;
  const fSel = $("curFramingSelect");
  const prevF = c.framing;
  fSel.innerHTML = `<option value="">${t("cur.framingAll")}</option>`;
  c.framingValues.forEach((v) => {
    const opt = document.createElement("option");
    opt.value = v;
    opt.textContent = v;
    fSel.appendChild(opt);
  });
  fSel.value = prevF;

  const aSel = $("curAngleSelect");
  const prevA = c.angle;
  aSel.innerHTML = `<option value="">${t("cur.angleAll")}</option>`;
  c.angleValues.forEach((v) => {
    const opt = document.createElement("option");
    opt.value = v;
    opt.textContent = v;
    aSel.appendChild(opt);
  });
  aSel.value = prevA;
}

function renderCurationBucketTabs() {
  const c = state.curation;
  const box = $("curBucketTabs");
  box.innerHTML = "";
  const order = [
    "all",
    "train_candidates",
    "watermark_review",
    "needs_review",
    "target_mismatch",
    "rejected",
    "unchecked",
    "skipped",
  ];
  order.forEach((key) => {
    const cnt = key === "all" ? c.total : (c.bucketCounts[key] || 0);
    if (key !== "all" && key !== "train_candidates" && key !== "unchecked" && cnt === 0) return;
    const btn = document.createElement("button");
    btn.className = `chip${c.bucket === key ? " active" : ""}`;
    btn.textContent = `${i18n.bucketLabel(key)} ${cnt}`;
    btn.addEventListener("click", () => {
      c.bucket = key;
      renderCurationBucketTabs();
      renderCurationGrid();
    });
    box.appendChild(btn);
  });
}

function renderCurationMatrix() {
  const c = state.curation;
  const box = $("curMatrixBox");
  const table = document.createElement("table");
  table.className = "matrix-table";

  const thead = document.createElement("thead");
  const hrow = document.createElement("tr");
  const corner = document.createElement("th");
  corner.textContent = t("cur.matrixCorner");
  hrow.appendChild(corner);
  c.angleValues.forEach((a) => {
    const th = document.createElement("th");
    th.textContent = a.replace("three_quarter", "3/4").replace("low_angle", "low").replace("top_down", "top");
    th.title = a;
    hrow.appendChild(th);
  });
  thead.appendChild(hrow);
  table.appendChild(thead);

  const tbody = document.createElement("tbody");
  c.framingValues.forEach((f) => {
    const tr = document.createElement("tr");
    const rh = document.createElement("th");
    rh.textContent = f.replace("extreme_close_up", "ECU").replace("close_up", "CU").replace("full_body", "FB").replace("medium", "MD");
    rh.title = f;
    tr.appendChild(rh);
    c.angleValues.forEach((a) => {
      const cnt = (c.matrix[f] && c.matrix[f][a]) || 0;
      const td = document.createElement("td");
      td.className = `matrix-cell${cnt > 0 ? " nonzero" : ""}${c.framing === f && c.angle === a ? " active" : ""}`;
      td.textContent = cnt || "·";
      td.title = `${f} × ${a}: ${cnt}`;
      td.addEventListener("click", () => {
        if (c.framing === f && c.angle === a) {
          c.framing = "";
          c.angle = "";
        } else {
          c.framing = f;
          c.angle = a;
        }
        $("curFramingSelect").value = c.framing;
        $("curAngleSelect").value = c.angle;
        renderCurationMatrix();
        renderCurationGrid();
      });
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
  table.appendChild(tbody);
  box.innerHTML = "";
  box.appendChild(table);
}

function updateDecisionCountsUI() {
  const c = state.curation;
  const globalCounts = { train: 0, val: 0, skip: 0, unset: 0 };
  const scopedCounts = { total: 0, train: 0, val: 0, skip: 0, unset: 0 };
  c.items.forEach((it) => {
    const key = (it.decision === "train" || it.decision === "val" || it.decision === "skip")
      ? it.decision
      : "unset";
    globalCounts[key]++;
    if (c.bucket === "all" || it.bucket === c.bucket) {
      scopedCounts.total++;
      scopedCounts[key]++;
    }
  });
  // Keep global totals for export summary while showing active-bucket counts on the filter pills.
  c.decisionCounts = globalCounts;
  $("curDecAll").textContent = scopedCounts.total;
  $("curDecTrain").textContent = scopedCounts.train;
  $("curDecVal").textContent = scopedCounts.val;
  $("curDecSkip").textContent = scopedCounts.skip;
  $("curDecUnset").textContent = scopedCounts.unset;
}

function computeCurationFiltered() {
  const c = state.curation;
  updateDecisionCountsUI();
  const q = c.search.trim().toLowerCase();
  c.filtered = c.items.filter((it) => {
    if (c.bucket !== "all" && it.bucket !== c.bucket) return false;
    if (c.decision !== "all") {
      if (c.decision === "unset") {
        if (it.decision) return false;
      } else if (it.decision !== c.decision) {
        return false;
      }
    }
    if (c.framing && it.framing !== c.framing) return false;
    if (c.angle && it.angle !== c.angle) return false;
    if (c.noBlur && it.blur_or_artifact) return false;
    if (c.noWm && it.has_watermark_or_text) return false;
    if (c.dupRes && (it.res_group_count || 0) < 2) return false;
    if (c.onlyMatch && (!it.checked || it.skip || !it.target_match)) return false;
    if (c.minScore > 0 && (!it.target_score || it.target_score < c.minScore)) return false;
    if (!q) return true;
    return (
      it.rel_path.toLowerCase().includes(q) ||
      (it.note || "").toLowerCase().includes(q) ||
      (it.match_reason || "").toLowerCase().includes(q) ||
      (it.caption || "").toLowerCase().includes(q)
    );
  });
}

function updateCurationCardInPlace(card, it, selectedPath) {
  card.classList.toggle("active", it.rel_path === selectedPath);
  const media = card.querySelector(".thumb-media");
  if (!media) return;
  const topBadges = media.querySelector(".cur-thumb-badges");
  if (topBadges) {
    topBadges.innerHTML = "";
    const leftB = document.createElement("span");
    if (it.decision) {
      leftB.className = `cur-badge ${it.decision}`;
      leftB.textContent = it.decision.toUpperCase();
    } else if (!it.checked) {
      leftB.className = "cur-badge";
      leftB.textContent = t("cur.pendingBadge");
    }
    const rightB = document.createElement("span");
    if (it.checked && !it.skip) {
      const flags = [];
      if (it.has_watermark_or_text) flags.push("WM");
      if (it.blur_or_artifact) flags.push("BLUR");
      if (it.occluded_or_cropped) flags.push("CROP");
      if (flags.length) {
        rightB.className = "cur-badge warn";
        rightB.textContent = flags.join("·");
      }
    }
    topBadges.append(leftB, rightB);
  }
  let recapBadge = media.querySelector(".recap-thumb-badge");
  const rcTask = getActiveCurationRecheckTask(it.rel_path);
  if (rcTask) {
    if (!recapBadge) {
      recapBadge = document.createElement("span");
      media.appendChild(recapBadge);
    }
    recapBadge.className = `recap-thumb-badge ${rcTask.status === "queued" ? "queued" : "running"}`;
    recapBadge.style.top = "24px";
    recapBadge.textContent = rcTask.status === "queued"
      ? t("curRecheck.badgeQueued", { pos: rcTask.queue_position || 1 })
      : t("curRecheck.badgeRunning");
  } else if (recapBadge) {
    recapBadge.remove();
  }
  let bottomMeta = media.querySelector(".cur-thumb-meta");
  if (it.checked) {
    if (!bottomMeta) {
      bottomMeta = document.createElement("div");
      bottomMeta.className = "cur-thumb-meta";
      media.appendChild(bottomMeta);
    }
    bottomMeta.innerHTML = "";
    const sEl = document.createElement("span");
    const scoreTag = it.target_score > 0 ? ` ★${it.target_score}` : "";
    sEl.textContent = it.skip ? it.skip.slice(0, 8) : `S:${it.sharpness}${scoreTag}`;
    const rEl = document.createElement("span");
    rEl.textContent = it.res_group_count > 1 ? `×${it.res_group_count}` : `${it.w}×${it.h}`;
    bottomMeta.append(sEl, rEl);
  } else if (bottomMeta) {
    bottomMeta.remove();
  }
}

function renderCurationGrid(options = {}) {
  const { preserveScroll = false } = options;
  computeCurationFiltered();
  const c = state.curation;
  const grid = $("curThumbGrid");
  const prevScrollTop = preserveScroll ? grid.scrollTop : 0;

  if (!c.filtered.length) {
    grid.innerHTML = `<div class="empty-hint">${c.items.length ? t("cur.noMatch") : t("cur.emptyFolder")}</div>`;
    updateCurationNavIndicator();
    return;
  }

  // Fast path: update badges/meta in place when folder and card sequence match so polling
  // never tears down <img> nodes or interrupts wheel scrolling.
  const curFolderKey = state.folder || "";
  const existingCards = grid.querySelectorAll(":scope > .thumb-card");
  if (
    grid.dataset.folder === curFolderKey &&
    existingCards.length === c.filtered.length &&
    c.filtered.every((it, i) => existingCards[i].dataset.curPath === it.rel_path)
  ) {
    c.filtered.forEach((it, i) => updateCurationCardInPlace(existingCards[i], it, c.selectedPath));
    if (preserveScroll) grid.scrollTop = prevScrollTop;
    updateCurationNavIndicator();
    return;
  }

  grid.innerHTML = "";
  grid.dataset.folder = curFolderKey;
  const frag = document.createDocumentFragment();
  c.filtered.forEach((it) => {
    const card = document.createElement("div");
    card.className = `thumb-card${it.rel_path === c.selectedPath ? " active" : ""}`;
    card.dataset.curPath = it.rel_path;

    const media = document.createElement("div");
    media.className = "thumb-media";
    const img = document.createElement("img");
    img.loading = "lazy";
    img.decoding = "async";
    img.src = `/api/thumb?path=${encodeURIComponent(it.rel_path)}`;
    img.alt = it.name;
    media.appendChild(img);

    const topBadges = document.createElement("div");
    topBadges.className = "cur-thumb-badges";
    media.appendChild(topBadges);

    const footer = document.createElement("div");
    footer.className = "thumb-footer";
    const name = document.createElement("span");
    name.className = "thumb-name";
    name.textContent = it.name;
    name.title = it.rel_path;
    footer.appendChild(name);

    card.append(media, footer);
    updateCurationCardInPlace(card, it, c.selectedPath);
    card.addEventListener("click", () => selectCurationImage(it.rel_path));
    frag.appendChild(card);
  });
  grid.appendChild(frag);
  if (preserveScroll) grid.scrollTop = prevScrollTop;
  updateCurationNavIndicator();
}

function updateCurationNavIndicator() {
  const c = state.curation;
  const idx = c.filtered.findIndex((x) => x.rel_path === c.selectedPath);
  $("curIndexIndicator").textContent = idx >= 0 ? `${idx + 1} / ${c.filtered.length}` : `0 / ${c.filtered.length}`;
  $("curPrevBtn").disabled = idx <= 0;
  $("curNextBtn").disabled = idx < 0 || idx >= c.filtered.length - 1;
}

function selectCurationImage(relPath, options = {}) {
  const { scroll = true } = options;
  const c = state.curation;
  const it = c.items.find((x) => x.rel_path === relPath);
  if (!it) return;
  c.selectedPath = relPath;

  document.querySelectorAll("[data-cur-path]").forEach((el) => {
    el.classList.toggle("active", el.dataset.curPath === relPath);
  });

  $("curCurrentFileName").textContent = it.name;
  $("curCurrentFileMeta").textContent = formatResolutionMeta(it.w, it.h, it.rel_path);
  const img = $("curPreviewImg");
  const isSameImage =
    img.dataset.loadedFolder === (state.folder || "") &&
    img.dataset.loadedPath === relPath &&
    !img.classList.contains("hidden");
  if (!isSameImage) {
    img.classList.remove("hidden", "zoomed");
    const stage = $("curImageStage");
    if (stage) { stage.scrollLeft = 0; stage.scrollTop = 0; }
    img.dataset.loadedFolder = state.folder || "";
    img.dataset.loadedPath = relPath;
    img.src = `/api/image?path=${encodeURIComponent(it.rel_path)}`;
  } else if (img.complete && img.naturalWidth > 0) {
    syncCurationPreviewResolution();
  }
  const hint = $("curImageStage").querySelector(".empty-hint");
  if (hint) hint.classList.add("hidden");

  $("curBtnTrain").classList.toggle("selected", it.decision === "train");
  $("curBtnVal").classList.toggle("selected", it.decision === "val");
  $("curBtnSkip").classList.toggle("selected", it.decision === "skip");

  const btn = $("curRecheckOneBtn");
  if (btn) syncCurationRecheckUI();
  const meta = $("curMetaGrid");
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
  const kv = (k, v, cls = "", title = "", valAttr = "") => `<div class="meta-kv"${title ? ` title="${esc(title)}"` : ""}><span class="k">${esc(k)}</span><span class="v ${cls}"${valAttr ? ` ${valAttr}` : ""}>${esc(v)}</span></div>`;
  const bucketEditBtn = $("curBucketEditBtn");
  const bucketEditor = $("curBucketEditor");
  const bucketSelect = $("curBucketSelect");
  if (bucketEditBtn) {
    bucketEditBtn.disabled = !it.checked;
    bucketEditBtn.title = it.checked ? "" : t("cur.bucketEditDisabled");
  }
  if (bucketEditor && bucketEditor.dataset.forPath !== relPath) {
    bucketEditor.classList.add("hidden");
    bucketEditor.dataset.forPath = relPath;
  }
  if (bucketSelect) bucketSelect.value = it.bucket_override || "";

  const bucketValueText = () => {
    const base = i18n.bucketLabel(it.bucket, it.bucket_label);
    return it.bucket_override ? `${base} ${t("cur.bucketManualTag")}` : base;
  };
  const bucketValueTitle = () =>
    it.bucket_override && it.auto_bucket
      ? t("cur.bucketAutoTitle", { bucket: i18n.bucketLabel(it.auto_bucket) })
      : "";
  const bucketValueCls = () => (it.bucket_override ? "manual" : "");

  if (!it.checked) {
    meta.innerHTML = kv(t("cur.meta.status"), t("cur.meta.unchecked"));
    $("curNoteBox").textContent = "—";
    $("curCaptionBox").textContent = "—";
  } else if (it.skip) {
    meta.innerHTML =
      kv(t("cur.meta.status"), it.skip, "bad") +
      (it.bucket_override ? kv(t("cur.meta.bucket"), bucketValueText(), bucketValueCls(), bucketValueTitle()) : "") +
      kv(t("cur.meta.res"), `${it.w}×${it.h}`, "", "", "data-meta-res") +
      kv(t("cur.meta.sharp"), `${it.sharpness}`);
    $("curNoteBox").textContent = it.skip;
    $("curCaptionBox").textContent = "—";
  } else {
    meta.innerHTML =
      kv(t("cur.meta.bucket"), bucketValueText(), bucketValueCls(), bucketValueTitle()) +
      kv(t("cur.meta.sharpCenter"), `${it.sharpness}`, it.sharpness >= c.sharpThreshold ? "good" : "warn") +
      kv(t("cur.meta.targetMatch"), it.target_match ? t("cur.meta.matched") : t("cur.meta.mismatch"), it.target_match ? "good" : "bad") +
      kv(t("cur.meta.score"), it.target_score > 0 ? `${it.target_score} / 5` : "—", it.target_score >= 4 ? "good" : (it.target_score > 0 && it.target_score <= 2 ? "warn" : "")) +
      kv(t("cur.meta.framing"), it.framing || "—") +
      kv(t("cur.meta.angle"), it.angle || "—") +
      kv(t("cur.meta.resCluster"), `${it.w}×${it.h} (×${it.res_group_count})`, it.res_group_count >= 3 ? "warn" : "", "", "data-meta-res") +
      kv(t("cur.meta.cropped"), it.occluded_or_cropped ? t("cur.yes") : t("cur.no"), it.occluded_or_cropped ? "warn" : "good") +
      kv(t("cur.meta.blur"), it.blur_or_artifact ? t("cur.yes") : t("cur.no"), it.blur_or_artifact ? "bad" : "good") +
      kv(t("cur.meta.watermark"), it.has_watermark_or_text ? t("cur.yes") : t("cur.no"), it.has_watermark_or_text ? "bad" : "good");
    const noteParts = [];
    if (it.match_reason) noteParts.push(t("cur.matchReasonPrefix", { text: it.match_reason }));
    if (it.note) noteParts.push(t("cur.notePrefix", { text: it.note }));
    $("curNoteBox").textContent = noteParts.length ? noteParts.join("\n") : t("cur.noNote");
    $("curCaptionBox").textContent = it.caption || t("cur.noCaption");
  }

  updateCurationNavIndicator();
  if (scroll) {
    const activeCard = document.querySelector(`[data-cur-path="${CSS.escape(relPath)}"]`);
    if (activeCard) activeCard.scrollIntoView({ block: "nearest" });
  }
}

function stepCurationImage(delta) {
  const c = state.curation;
  const idx = c.filtered.findIndex((x) => x.rel_path === c.selectedPath);
  const next = idx + delta;
  if (next >= 0 && next < c.filtered.length) {
    selectCurationImage(c.filtered[next].rel_path);
  }
}

async function setCurationDecision(decision) {
  const c = state.curation;
  if (!c.selectedPath) return;
  const prevIdx = c.filtered.findIndex((x) => x.rel_path === c.selectedPath);
  const targetPath = c.selectedPath;
  try {
    await api("/api/curation/decision", {
      method: "POST",
      body: JSON.stringify({ rel_paths: [targetPath], decision }),
    });
    flashAutosaveBadge("curSaveStatusBadge");
    const it = c.items.find((x) => x.rel_path === targetPath);
    if (it) it.decision = decision;
    const autoNext = $("curAutoNextCheck").checked && decision !== "";
    renderCurationGrid();
    if (autoNext) {
      if (prevIdx >= 0 && prevIdx < c.filtered.length) {
        const nextItem = c.filtered[prevIdx].rel_path === targetPath
          ? c.filtered[prevIdx + 1]
          : c.filtered[prevIdx];
        if (nextItem) selectCurationImage(nextItem.rel_path);
        else selectCurationImage(targetPath);
      }
    } else if (c.filtered.some((x) => x.rel_path === targetPath)) {
      selectCurationImage(targetPath);
    }
  } catch (err) {
    toast(err.message, "err");
  }
}

async function bulkSetCurationDecision(decision) {
  const c = state.curation;
  const targets = c.filtered.map((x) => x.rel_path);
  if (!targets.length) {
    toast(t("toast.curListEmpty"), "err");
    return;
  }
  const label = decision ? decision.toUpperCase() : t("confirm.clearLabel");
  if (!confirm(t("confirm.bulkDecision", { n: targets.length, label }))) return;
  try {
    await api("/api/curation/decision", {
      method: "POST",
      body: JSON.stringify({ rel_paths: targets, decision }),
    });
    flashAutosaveBadge("curSaveStatusBadge");
    const set = new Set(targets);
    c.items.forEach((it) => {
      if (set.has(it.rel_path)) it.decision = decision;
    });
    renderCurationGrid();
    if (c.selectedPath && c.filtered.some((x) => x.rel_path === c.selectedPath)) {
      selectCurationImage(c.selectedPath);
    }
    toast(t("toast.curBulkUpdated", { n: targets.length, label }));
  } catch (err) {
    toast(err.message, "err");
  }
}

async function autoPickStratifiedVal() {
  const c = state.curation;
  const eligible = c.items.filter(
    (it) =>
      it.decision === "train" &&
      it.checked &&
      !it.skip &&
      !it.has_watermark_or_text &&
      !it.occluded_or_cropped &&
      !it.blur_or_artifact
  );
  if (!eligible.length) {
    toast(t("toast.curNoValEligible"), "err");
    return;
  }
  const suggested = Math.max(1, Math.min(10, Math.round(eligible.length * 0.1)));
  const raw = prompt(t("prompt.autoVal", { eligible: eligible.length }), String(suggested));
  if (raw === null) return;
  const targetN = Math.max(1, Math.min(eligible.length, parseInt(raw, 10) || 0));
  if (!targetN) return;

  // Group by (framing, angle), sort each group by sharpness desc, then round-robin pick
  const groups = new Map();
  eligible.forEach((it) => {
    const key = `${it.framing || "?"}|${it.angle || "?"}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(it);
  });
  groups.forEach((arr) => arr.sort((a, b) => (b.sharpness || 0) - (a.sharpness || 0)));
  const groupKeys = Array.from(groups.keys()).sort((a, b) => groups.get(b).length - groups.get(a).length);

  const picked = [];
  let added = true;
  while (picked.length < targetN && added) {
    added = false;
    for (const k of groupKeys) {
      if (picked.length >= targetN) break;
      const arr = groups.get(k);
      if (arr.length > 0) {
        picked.push(arr.shift());
        added = true;
      }
    }
  }

  const paths = picked.map((x) => x.rel_path);
  try {
    await api("/api/curation/decision", {
      method: "POST",
      body: JSON.stringify({ rel_paths: paths, decision: "val" }),
    });
    const set = new Set(paths);
    c.items.forEach((it) => {
      if (set.has(it.rel_path)) it.decision = "val";
    });
    renderCurationGrid();
    if (c.selectedPath && c.filtered.some((x) => x.rel_path === c.selectedPath)) {
      selectCurationImage(c.selectedPath);
    }
    toast(t("toast.curAutoValDone", { n: paths.length }));
  } catch (err) {
    toast(err.message, "err");
  }
}

function startCurationJobPolling() {
  if (state.curJobTimer) clearInterval(state.curJobTimer);
  state.activeJobKind = "curation";
  let lastCompleted = -1;
  state.curJobTimer = setInterval(async () => {
    try {
      const { job } = await api("/api/curation/job");
      showJobBanner(job, "curation");
      if (!job) {
        clearInterval(state.curJobTimer);
        state.curJobTimer = null;
        return;
      }
      if (job.status === "running") {
        if (job.completed !== lastCompleted) {
          lastCompleted = job.completed;
          await loadCurationState(null, { preserveScroll: true });
        }
      } else {
        clearInterval(state.curJobTimer);
        state.curJobTimer = null;
        await loadCurationState(null, { preserveScroll: true });
        toast(
          job.status === "done"
            ? t("toast.curDone", { done: job.done, skipped: job.skipped, failed: job.failed })
            : t("toast.curStatus", { status: t(`job.status.${job.status}`) }),
          job.failed > 0 || job.status === "error" ? "err" : "ok"
        );
      }
    } catch {
      // ignore transient errors
    }
  }, 1800);
}

async function persistCurationPrefs() {
  try {
    const updated = await api("/api/config", {
      method: "POST",
      body: JSON.stringify({
        curation_preset: $("curPresetSelect").value || "action_pose",
        curation_extra_prompt: $("curExtraPrompt").value,
        curation_min_side: parseInt($("curMinSide").value, 10) || 0,
        curation_sharp_threshold: parseSharpThreshold($("curRunSharpThreshold").value, 25),
        curation_disable_reasoning: $("curDisableReasoningCheck").checked,
      }),
    });
    state.config = updated;
  } catch {
    // non-fatal
  }
}

const CURATION_PROMPT_SUFFIX =
  " Keep 'note' and 'match_reason' concise (under 20 words each). " +
  "In 'caption', concisely and objectively describe shot framing, camera angle, " +
  "subject appearance, clothing, lighting, and background in 1-2 short sentences (under 60 words).";

function updateCurPromptPreview() {
  const el = $("curPromptPreviewText");
  if (!el) return;
  const presets = state.curation.presets || [];
  const presetId = $("curPresetSelect") ? $("curPresetSelect").value : "action_pose";
  const preset = presets.find((x) => x.id === presetId) || presets[0];
  const base = preset && preset.prompt ? `${preset.prompt}${CURATION_PROMPT_SUFFIX}` : "";
  const extra = ($("curExtraPrompt") ? $("curExtraPrompt").value : "").trim();
  el.textContent = extra ? `${base}\n\nAdditional target criteria:\n${extra}` : base;
}

function populateCurationPresetSelect() {
  const sel = $("curPresetSelect");
  const prev = sel.value;
  const presets = state.curation.presets || [];
  sel.innerHTML = "";
  presets.forEach((p) => {
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = i18n.curationPresetName(p);
    sel.appendChild(opt);
  });
  const savedId = prev || (state.config && state.config.curation_preset) || "action_pose";
  if (presets.some((p) => p.id === savedId)) sel.value = savedId;
  const cur = presets.find((p) => p.id === sel.value);
  $("curPresetDesc").textContent = cur ? i18n.curationPresetDesc(cur) : "";
  updateCurPromptPreview();
}

function getSavedPrompts() {
  return (state.config && Array.isArray(state.config.curation_saved_prompts))
    ? state.config.curation_saved_prompts
    : [];
}

function updateCurPromptButtons() {
  const sel = $("curSavedPromptSelect");
  const overwriteBtn = $("curOverwritePromptBtn");
  const delBtn = $("curDeletePromptBtn");
  if (!sel || !overwriteBtn || !delBtn) return;
  const hasSelected = Boolean(sel.value);
  const curText = ($("curExtraPrompt") ? $("curExtraPrompt").value : "").trim();
  delBtn.disabled = !hasSelected;
  overwriteBtn.disabled = !hasSelected || !curText;
}

function renderSavedPromptsSelect(preferId = null) {
  const sel = $("curSavedPromptSelect");
  if (!sel) return;
  const items = getSavedPrompts();
  sel.innerHTML = "";
  const placeholder = document.createElement("option");
  placeholder.value = "";
  placeholder.textContent = items.length ? t("curRun.savedCount", { n: items.length }) : t("curRun.savedEmpty");
  sel.appendChild(placeholder);
  items.forEach((it) => {
    const opt = document.createElement("option");
    opt.value = it.id;
    opt.textContent = it.name;
    sel.appendChild(opt);
  });
  if (preferId !== null) {
    sel.value = (preferId && items.some((x) => x.id === preferId)) ? preferId : "";
    state.curation.savedPromptId = sel.value;
  } else if (state.curation.savedPromptId && items.some((x) => x.id === state.curation.savedPromptId)) {
    sel.value = state.curation.savedPromptId;
  } else {
    const curPreset = $("curPresetSelect").value || "action_pose";
    const curText = $("curExtraPrompt").value.trim();
    const matched = items.find((x) => x.preset_id === curPreset && x.extra_prompt.trim() === curText);
    sel.value = matched ? matched.id : "";
    state.curation.savedPromptId = sel.value;
  }
  updateCurPromptButtons();
}

function updateCurMetaHint() {
  const row = $("curMetaHintRow");
  const textEl = $("curMetaHintText");
  if (!row || !textEl) return;
  const meta = state.curation.meta || {};
  const hasMeta = Boolean((meta.preset_id || "").trim() || (meta.extra_prompt || "").trim());
  if (!hasMeta) {
    row.classList.add("hidden");
    return;
  }
  const samePreset = ($("curPresetSelect").value || "action_pose") === (meta.preset_id || "action_pose");
  const samePrompt = $("curExtraPrompt").value.trim() === String(meta.extra_prompt || "").trim();
  const btn = $("curRestoreMetaBtn");
  const timeStr = meta.updated_at ? ` (${meta.updated_at})` : "";
  if (samePreset && samePrompt) {
    textEl.textContent = t("curRun.metaMatch", { time: timeStr });
    btn.classList.add("hidden");
  } else {
    textEl.textContent = t("curRun.metaDiff", { time: timeStr });
    btn.classList.remove("hidden");
  }
  row.classList.remove("hidden");
}

function applyMetaToForm(meta) {
  if (!meta || (!(meta.preset_id || "").trim() && !(meta.extra_prompt || "").trim())) return false;
  const presets = state.curation.presets || [];
  if (meta.preset_id && presets.some((p) => p.id === meta.preset_id)) {
    $("curPresetSelect").value = meta.preset_id;
    const p = presets.find((x) => x.id === meta.preset_id);
    $("curPresetDesc").textContent = p ? i18n.curationPresetDesc(p) : "";
  }
  $("curExtraPrompt").value = meta.extra_prompt || "";
  curationRunPrefs.save();
  state.curation.savedPromptId = "";
  renderSavedPromptsSelect();
  updateCurMetaHint();
  return true;
}

async function saveSavedPromptsList(nextList, selectId = "") {
  const updated = await api("/api/config", {
    method: "POST",
    body: JSON.stringify({ curation_saved_prompts: nextList }),
  });
  state.config = updated;
  renderSavedPromptsSelect(selectId);
}

async function saveCurrentPromptTemplate() {
  const extraPrompt = $("curExtraPrompt").value.trim();
  if (!extraPrompt) {
    toast(t("toast.curEnterExtraPrompt"), "err");
    return;
  }
  const presetId = $("curPresetSelect").value || "action_pose";
  const defaultName = extraPrompt.replace(/\s+/g, " ").slice(0, 16);
  const nameRaw = prompt(t("prompt.saveTpl"), defaultName);
  if (nameRaw === null) return;
  const name = nameRaw.trim() || defaultName;
  const items = getSavedPrompts().slice();
  const existingIdx = items.findIndex((x) => x.name === name);
  const newId = existingIdx >= 0 ? items[existingIdx].id : `tpl_${Date.now().toString(36)}`;
  const entry = { id: newId, name, preset_id: presetId, extra_prompt: extraPrompt };
  if (existingIdx >= 0) items[existingIdx] = entry;
  else items.unshift(entry);
  try {
    await saveSavedPromptsList(items, newId);
    toast(t(existingIdx >= 0 ? "toast.curTplUpdated" : "toast.curTplSaved", { name }));
  } catch (err) {
    toast(err.message, "err");
  }
}

async function overwriteSelectedPromptTemplate() {
  const sel = $("curSavedPromptSelect");
  const targetId = sel.value;
  if (!targetId) return;
  const extraPrompt = $("curExtraPrompt").value.trim();
  if (!extraPrompt) {
    toast(t("toast.curEnterExtraPrompt"), "err");
    return;
  }
  const presetId = $("curPresetSelect").value || "action_pose";
  const items = getSavedPrompts().slice();
  const idx = items.findIndex((x) => x.id === targetId);
  if (idx < 0) return;
  const found = items[idx];
  if (presetId !== found.preset_id || extraPrompt !== found.extra_prompt.trim()) {
    if (!confirm(t("confirm.overwriteTpl", { name: found.name }))) return;
  }
  items[idx] = { id: found.id, name: found.name, preset_id: presetId, extra_prompt: extraPrompt };
  try {
    await saveSavedPromptsList(items, found.id);
    toast(t("toast.curTplUpdated", { name: found.name }));
  } catch (err) {
    toast(err.message, "err");
  }
}

async function deleteSelectedPromptTemplate() {
  const sel = $("curSavedPromptSelect");
  const targetId = sel.value;
  if (!targetId) return;
  const items = getSavedPrompts();
  const found = items.find((x) => x.id === targetId);
  if (!found) return;
  if (!confirm(t("confirm.deleteTpl", { name: found.name }))) return;
  try {
    await saveSavedPromptsList(items.filter((x) => x.id !== targetId), "");
    toast(t("toast.curTplDeleted", { name: found.name }));
  } catch (err) {
    toast(err.message, "err");
  }
}

function getActiveCurationRecheckTask(relPath) {
  if (!relPath || !state.folder) return null;
  if (normalizeFolderCmp(state.curationRecheckTasksFolder) !== normalizeFolderCmp(state.folder)) return null;
  const task = state.curationRecheckTasks[relPath];
  if (!task || (task.status !== "queued" && task.status !== "running")) return null;
  return task;
}

function formatCurationRecheckStatusText(task) {
  if (!task) return "";
  if (task.status === "queued") {
    const pos = task.queue_position || 1;
    const waitSec = task.wait_sec ?? 0;
    if (task.waiting_for_batch) {
      return t("curRecheck.queuedForBatch", { pos, sec: waitSec });
    }
    if ((task.ahead_count || 0) > 0) {
      return t("curRecheck.queuedBehind", { pos, ahead: task.ahead_count, sec: waitSec });
    }
    return t("curRecheck.queuedNext", { pos, sec: waitSec });
  }
  return t("curRecheck.runningStatus", { sec: task.elapsed_sec ?? 0 });
}

function syncCurationRecheckUI() {
  const btn = $("curRecheckOneBtn");
  const bar = $("curRecheckStatusBar");
  const barText = $("curRecheckStatusText");
  const cancelBtn = $("curRecheckCancelBtn");
  if (!btn) return;
  const activeTask = getActiveCurationRecheckTask(state.curation.selectedPath);
  if (activeTask) {
    btn.disabled = true;
    btn.textContent = activeTask.status === "queued"
      ? t("curRecheck.queuedBtn", { pos: activeTask.queue_position || 1 })
      : t("curRecheck.runningBtn");
    if (bar && barText) {
      bar.classList.remove("hidden", "is-queued", "is-running");
      bar.classList.add(activeTask.status === "queued" ? "is-queued" : "is-running");
      barText.textContent = formatCurationRecheckStatusText(activeTask);
    }
    if (cancelBtn) cancelBtn.disabled = false;
    return;
  }
  btn.disabled = !state.curation.selectedPath;
  btn.textContent = t("cur.recheckOne");
  if (bar) {
    bar.classList.add("hidden");
    bar.classList.remove("is-queued", "is-running");
  }
}

async function applyCurationRecheckQueueSnapshot(tasks, options = {}) {
  const { silentFinished = false } = options;
  const folderKey = normalizeFolderCmp(state.folder || "");
  if (!folderKey) return;
  const nextActive = {};
  let hasActive = false;
  let dirtyGrid = false;
  let shouldReload = false;
  const prevKeys = Object.keys(state.curationRecheckTasks);

  (Array.isArray(tasks) ? tasks : []).forEach((task) => {
    if (normalizeFolderCmp(task.folder) !== folderKey) return;
    if (task.status === "queued" || task.status === "running") {
      hasActive = true;
      nextActive[task.rel_path] = task;
      dirtyGrid = true;
      return;
    }
    if (state.curationRecheckHandledIds.has(task.task_id)) return;
    state.curationRecheckHandledIds.add(task.task_id);
    dirtyGrid = true;
    if (silentFinished) return;
    const baseName = (task.rel_path || "").split("/").pop();
    if (task.status === "done") {
      shouldReload = true;
      const elapsed = task.result && task.result.elapsed_sec != null
        ? task.result.elapsed_sec
        : task.elapsed_sec;
      toast(t("curRecheck.toastDone", { name: baseName, sec: elapsed }));
    } else if (task.status === "error") {
      toast(task.error || t("err.requestFailed", { status: 500 }), "err");
    } else if (task.status === "cancelled") {
      toast(t("curRecheck.toastCancelled", { name: baseName }));
    }
  });

  if (prevKeys.length !== Object.keys(nextActive).length) dirtyGrid = true;
  state.curationRecheckTasksFolder = state.folder;
  state.curationRecheckTasks = nextActive;
  if (shouldReload) {
    await loadCurationState(null, { preserveScroll: true });
  } else if (dirtyGrid) {
    renderCurationGrid({ preserveScroll: true });
  }
  syncCurationRecheckUI();

  if (hasActive) {
    startCurationRecheckQueuePolling();
  } else if (state.curationRecheckPollTimer) {
    clearInterval(state.curationRecheckPollTimer);
    state.curationRecheckPollTimer = null;
  }
}

async function syncCurationRecheckQueueOnce(options = {}) {
  if (!state.folder) return;
  try {
    const data = await api("/api/curation/recheck/queue");
    await applyCurationRecheckQueueSnapshot(data.tasks || [], options);
  } catch {
    // ignore transient errors
  }
}

function startCurationRecheckQueuePolling() {
  if (state.curationRecheckPollTimer) return;
  state.curationRecheckPollTimer = setInterval(() => {
    void syncCurationRecheckQueueOnce({ silentFinished: false });
  }, 600);
}

async function cancelCurrentCurationRecheck() {
  const activeTask = getActiveCurationRecheckTask(state.curation.selectedPath);
  if (!activeTask) return;
  const cancelBtn = $("curRecheckCancelBtn");
  if (cancelBtn) cancelBtn.disabled = true;
  try {
    const res = await api("/api/curation/recheck/cancel", {
      method: "POST",
      body: JSON.stringify({ task_id: activeTask.task_id }),
    });
    if (!res || !res.ok) {
      toast(t("recaption.toastCancelFailed", { msg: (res && res.message) || "" }), "err");
    }
    await syncCurationRecheckQueueOnce({ silentFinished: false });
  } catch (err) {
    if (cancelBtn) cancelBtn.disabled = false;
    toast(err.message, "err");
  }
}

async function recheckCurrentCuration() {
  if (!state.folder || !state.curation.selectedPath) return;
  const targetPath = state.curation.selectedPath;
  const existing = getActiveCurationRecheckTask(targetPath);
  if (existing) {
    toast(t("curRecheck.toastAlreadyQueued", { pos: existing.queue_position || 1 }));
    return;
  }
  const btn = $("curRecheckOneBtn");
  if (btn) btn.disabled = true;
  const payload = {
    rel_path: targetPath,
    recursive: $("curRunRecursiveCheck").checked,
    csv_path: state.curation.csvPath || $("curCsvPathInput").value.trim(),
    base_csv_path: $("curBaseCsvPathInput").value.trim(),
    preset_id: $("curPresetSelect").value || "action_pose",
    min_side: parseInt($("curMinSide").value, 10) || 0,
    max_side: Number.isNaN(parseInt($("curMaxSide").value, 10)) ? 1024 : Math.max(0, parseInt($("curMaxSide").value, 10)),
    sharp_threshold: parseSharpThreshold($("curRunSharpThreshold").value, 25),
    concurrency: 1,
    max_tokens: parseInt($("curMaxTokens").value, 10) || 1024,
    disable_reasoning: $("curDisableReasoningCheck").checked,
    extra_prompt: $("curExtraPrompt").value.trim(),
  };
  try {
    const res = await api("/api/curation/one/enqueue", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    const task = res && res.task;
    if (task) {
      state.curationRecheckTasksFolder = state.folder;
      state.curationRecheckTasks[targetPath] = task;
      renderCurationGrid({ preserveScroll: true });
      syncCurationRecheckUI();
      startCurationRecheckQueuePolling();
      const baseName = targetPath.split("/").pop();
      if (res.already_queued) {
        toast(t("curRecheck.toastAlreadyQueued", { pos: task.queue_position || 1 }));
      } else if (task.status === "queued") {
        toast(t("curRecheck.toastQueued", { pos: task.queue_position || 1, name: baseName }));
      }
    }
  } catch (err) {
    toast(err.message, "err");
    syncCurationRecheckUI();
  }
}

async function startCurationJob(onlyRelPaths = null) {
  if (!state.folder) {
    toast(t("toast.openFolderFirst"), "err");
    return;
  }
  const payload = {
    recursive: $("curRunRecursiveCheck").checked,
    csv_path: $("curCsvPathInput").value.trim(),
    base_csv_path: $("curBaseCsvPathInput").value.trim(),
    preset_id: $("curPresetSelect").value || "action_pose",
    min_side: parseInt($("curMinSide").value, 10) || 0,
    max_side: Number.isNaN(parseInt($("curMaxSide").value, 10)) ? 1024 : Math.max(0, parseInt($("curMaxSide").value, 10)),
    sharp_threshold: parseSharpThreshold($("curRunSharpThreshold").value, 25),
    concurrency: parseInt($("curConcurrency").value, 10) || 1,
    max_tokens: parseInt($("curMaxTokens").value, 10) || 1024,
    disable_reasoning: $("curDisableReasoningCheck").checked,
    overwrite: $("curOverwriteCheck").checked || Boolean(onlyRelPaths),
    only_non_candidates: !onlyRelPaths && Boolean($("curOnlyNonCandidateCheck") && $("curOnlyNonCandidateCheck").checked),
    extra_prompt: $("curExtraPrompt").value.trim(),
    only_rel_paths: onlyRelPaths,
  };
  curationRunPrefs.save();
  try {
    const job = await api("/api/curation/start", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    if (state.config) {
      state.config.curation_preset = payload.preset_id;
      state.config.curation_extra_prompt = payload.extra_prompt;
      state.config.curation_min_side = payload.min_side;
      state.config.curation_sharp_threshold = payload.sharp_threshold;
      state.config.curation_disable_reasoning = payload.disable_reasoning;
    }
    if (state.folder && payload.csv_path) rememberCurationCsv(state.folder, payload.csv_path);
    closeModal("curationRunModal");
    state.activeJobKind = "curation";
    showJobBanner(job);
    await loadCurationState();
    startCurationJobPolling();
  } catch (err) {
    toast(err.message, "err");
  }
}

async function deleteCurrentImage() {
  const targetPath = state.selectedPath;
  if (!targetPath) return;
  if (!confirm(t("confirm.deleteCaption", { path: targetPath }))) return;

  const idx = state.filtered.findIndex((x) => x.rel_path === targetPath);
  let nextPath = null;
  if (idx >= 0) {
    if (idx + 1 < state.filtered.length) nextPath = state.filtered[idx + 1].rel_path;
    else if (idx - 1 >= 0) nextPath = state.filtered[idx - 1].rel_path;
  }

  try {
    const res = await api("/api/image/delete", {
      method: "POST",
      body: JSON.stringify({ rel_path: targetPath, delete_sidecar: true }),
    });
    state.items = state.items.filter((x) => x.rel_path !== targetPath);
    saveFolderCache(state.folder, state.recursive, state.items);
    state.curation.loaded = false;
    state.dirty = false;
    state.selectedPath = null;
    renderThumbGrid();
    if (nextPath && state.filtered.some((x) => x.rel_path === nextPath)) {
      selectImage(nextPath, true);
    } else if (state.filtered.length) {
      selectImage(state.filtered[0].rel_path, true);
    } else {
      $("previewImg").classList.add("hidden");
      $("currentFileName").textContent = t("viewer.noneSelected");
      $("currentFileMeta").textContent = "";
      $("captionTextarea").value = "";
      renderIssueBadges(null);
      renderZhTranslation(null);
      restoreRecaptionFeedback(null);
      updateCharCount();
    }
    const extra = res.deleted_sidecar ? t("toast.deletedSidecar") : "";
    toast(t("toast.deleted", { path: targetPath, extra }));
  } catch (err) {
    toast(err.message, "err");
  }
}

async function deleteCurationImage() {
  const c = state.curation;
  const targetPath = c.selectedPath;
  if (!targetPath) return;
  if (!confirm(t("confirm.deleteCuration", { path: targetPath }))) return;

  const idx = c.filtered.findIndex((x) => x.rel_path === targetPath);
  let nextPath = null;
  if (idx >= 0) {
    if (idx + 1 < c.filtered.length) nextPath = c.filtered[idx + 1].rel_path;
    else if (idx - 1 >= 0) nextPath = c.filtered[idx - 1].rel_path;
  }

  try {
    const res = await api("/api/image/delete", {
      method: "POST",
      body: JSON.stringify({ rel_path: targetPath, delete_sidecar: true }),
    });
    state.items = state.items.filter((x) => x.rel_path !== targetPath);
    saveFolderCache(state.folder, state.recursive, state.items);
    if (state.selectedPath === targetPath) {
      state.selectedPath = null;
      state.dirty = false;
    }
    c.selectedPath = nextPath;
    await loadCurationState();
    const extra = res.deleted_sidecar ? t("toast.deletedSidecar") : "";
    toast(t("toast.deleted", { path: targetPath, extra }));
  } catch (err) {
    toast(err.message, "err");
  }
}

function wireCurationEvents() {
  $("modeCaptionBtn").addEventListener("click", () => setMode("caption"));
  $("modeCurationBtn").addEventListener("click", () => setMode("curation"));
  $("modeMetadataBtn").addEventListener("click", () => setMode("metadata"));

  document.querySelectorAll("[data-cur-decision]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-cur-decision]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.curation.decision = btn.dataset.curDecision;
      renderCurationGrid();
    });
  });

  $("curFramingSelect").addEventListener("change", (e) => {
    state.curation.framing = e.target.value;
    renderCurationMatrix();
    renderCurationGrid();
  });
  $("curAngleSelect").addEventListener("change", (e) => {
    state.curation.angle = e.target.value;
    renderCurationMatrix();
    renderCurationGrid();
  });
  $("curNoBlurCheck").addEventListener("change", (e) => { state.curation.noBlur = e.target.checked; renderCurationGrid(); });
  $("curNoWmCheck").addEventListener("change", (e) => { state.curation.noWm = e.target.checked; renderCurationGrid(); });
  $("curDupResCheck").addEventListener("change", (e) => { state.curation.dupRes = e.target.checked; renderCurationGrid(); });
  $("curOnlyMatchCheck").addEventListener("change", (e) => { state.curation.onlyMatch = e.target.checked; renderCurationGrid(); });
  $("curMinScoreSelect").addEventListener("change", (e) => { state.curation.minScore = parseInt(e.target.value, 10) || 0; renderCurationGrid(); });
  $("curSearchInput").addEventListener("input", (e) => { state.curation.search = e.target.value; renderCurationGrid(); });
  $("curPresetSelect").addEventListener("change", () => {
    const p = (state.curation.presets || []).find((x) => x.id === $("curPresetSelect").value);
    $("curPresetDesc").textContent = p ? i18n.curationPresetDesc(p) : "";
    renderSavedPromptsSelect();
    updateCurMetaHint();
    updateCurPromptPreview();
    persistCurationPrefs();
  });
  $("curExtraPrompt").addEventListener("input", () => {
    updateCurPromptButtons();
    updateCurMetaHint();
    updateCurPromptPreview();
  });
  $("curExtraPrompt").addEventListener("change", persistCurationPrefs);
  $("curSavedPromptSelect").addEventListener("change", () => {
    const id = $("curSavedPromptSelect").value;
    state.curation.savedPromptId = id;
    if (id) {
      const found = getSavedPrompts().find((x) => x.id === id);
      if (found) {
        const presets = state.curation.presets || [];
        if (presets.some((p) => p.id === found.preset_id)) {
          $("curPresetSelect").value = found.preset_id;
          const p = presets.find((x) => x.id === found.preset_id);
          $("curPresetDesc").textContent = p ? i18n.curationPresetDesc(p) : "";
        }
        $("curExtraPrompt").value = found.extra_prompt;
        updateCurMetaHint();
        updateCurPromptPreview();
        persistCurationPrefs();
      }
    }
    updateCurPromptButtons();
  });
  $("curSavePromptBtn").addEventListener("click", saveCurrentPromptTemplate);
  $("curOverwritePromptBtn").addEventListener("click", overwriteSelectedPromptTemplate);
  $("curDeletePromptBtn").addEventListener("click", deleteSelectedPromptTemplate);
  $("curRestoreMetaBtn").addEventListener("click", () => {
    if (applyMetaToForm(state.curation.meta)) {
      updateCurPromptPreview();
      persistCurationPrefs();
      toast(t("toast.curMetaRestored"));
    }
  });
  $("curDisableReasoningCheck").addEventListener("change", persistCurationPrefs);
  $("curBulkTrainBtn").addEventListener("click", () => bulkSetCurationDecision("train"));
  $("curBulkSkipBtn").addEventListener("click", () => bulkSetCurationDecision("skip"));
  $("curBulkClearBtn").addEventListener("click", () => bulkSetCurationDecision(""));
  $("curAutoValBtn").addEventListener("click", autoPickStratifiedVal);

  $("curPrevBtn").addEventListener("click", () => stepCurationImage(-1));
  $("curNextBtn").addEventListener("click", () => stepCurationImage(1));
  initImagePanZoom($("curImageStage"), $("curPreviewImg"));
  $("curPreviewImg").addEventListener("load", syncCurationPreviewResolution);

  $("curBtnTrain").addEventListener("click", () => setCurationDecision("train"));
  $("curBtnVal").addEventListener("click", () => setCurationDecision("val"));
  $("curBtnSkip").addEventListener("click", () => setCurationDecision("skip"));
  $("curBtnClear").addEventListener("click", () => setCurationDecision(""));
  const applySharpThreshold = async () => {
    if (!state.folder) { toast(t("toast.openFolderFirst"), "err"); return; }
    const input = $("curSharpInput");
    const parsed = parseFloat(input.value);
    const thr = Number.isFinite(parsed) && parsed >= 0 ? parsed : 25;
    input.disabled = true;
    try {
      await loadCurationState(thr);
      $("curRunSharpThreshold").value = thr;
      curationRunPrefs.save();
      const bc = state.curation.bucketCounts || {};
      toast(t("toast.curRebucketed", {
        thr: state.curation.sharpThreshold,
        cand: bc.train_candidates || 0,
        needs: bc.needs_review || 0,
      }));
    } finally {
      input.disabled = false;
    }
  };
  $("curSharpInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      applySharpThreshold();
    }
  });

  const closeBucketEditor = () => {
    $("curBucketEditor").classList.add("hidden");
  };
  const saveBucketOverride = async () => {
    const c = state.curation;
    const targetPath = c.selectedPath;
    if (!state.folder || !targetPath) return;
    const prevIdx = c.filtered.findIndex((x) => x.rel_path === targetPath);
    const nextBucket = $("curBucketSelect").value || "";
    const saveBtn = $("curBucketSaveBtn");
    saveBtn.disabled = true;
    try {
      const snap = await api("/api/curation/bucket", {
        method: "POST",
        body: JSON.stringify({ rel_paths: [targetPath], bucket: nextBucket }),
      });
      flashAutosaveBadge("curSaveStatusBadge");
      closeBucketEditor();
      applyCurationSnapshot(snap, { preserveScroll: true });
      const updated = state.curation.items.find((x) => x.rel_path === targetPath);
      if (state.curation.filtered.length && !state.curation.filtered.some((x) => x.rel_path === targetPath)) {
        const pick = state.curation.filtered[Math.min(Math.max(prevIdx, 0), state.curation.filtered.length - 1)];
        if (pick) selectCurationImage(pick.rel_path, { scroll: false });
      }
      if (updated) {
        toast(t(nextBucket ? "toast.curBucketUpdated" : "toast.curBucketReset", {
          bucket: i18n.bucketLabel(updated.bucket, updated.bucket_label),
        }));
      }
    } catch (err) {
      toast(err.message, "err");
    } finally {
      saveBtn.disabled = false;
    }
  };
  $("curBucketEditBtn").addEventListener("click", () => {
    const c = state.curation;
    const it = c.items.find((x) => x.rel_path === c.selectedPath);
    if (!it || !it.checked) return;
    const editor = $("curBucketEditor");
    const opening = editor.classList.contains("hidden");
    editor.classList.toggle("hidden", !opening);
    if (opening) {
      editor.dataset.forPath = it.rel_path;
      $("curBucketSelect").value = it.bucket_override || "";
      $("curBucketSelect").focus();
    }
  });
  $("curBucketSaveBtn").addEventListener("click", saveBucketOverride);
  $("curBucketCancelBtn").addEventListener("click", closeBucketEditor);
  $("curBucketSelect").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      saveBucketOverride();
    } else if (e.key === "Escape") {
      e.preventDefault();
      closeBucketEditor();
    }
  });
  $("curDeleteBtn").addEventListener("click", () => deleteCurationImage());
  $("curRecheckOneBtn").addEventListener("click", () => {
    void recheckCurrentCuration();
  });
  const curRecheckCancelBtn = $("curRecheckCancelBtn");
  if (curRecheckCancelBtn) {
    curRecheckCancelBtn.addEventListener("click", () => {
      void cancelCurrentCurationRecheck();
    });
  }

  $("openCurationRunBtn").addEventListener("click", () => {
    if (!state.folder) { toast(t("toast.openFolderFirst"), "err"); return; }
    const cfg = state.config || {};
    populateCurationPresetSelect();
    $("curCsvPathInput").value = state.curation.csvPath || cfg.curation_last_csv || "";
    curationRunPrefs.restore({
      curPresetSelect: cfg.curation_preset || "action_pose",
      curMinSide: cfg.curation_min_side ?? 512,
      curRunSharpThreshold: state.curation.sharpThreshold ?? cfg.curation_sharp_threshold ?? 25,
      curRunRecursiveCheck: $("recursiveCheck").checked,
      curDisableReasoningCheck: Boolean(cfg.curation_disable_reasoning),
      curExtraPrompt: cfg.curation_extra_prompt || "",
      curMaxSide: (typeof cfg.max_image_side === "number" && cfg.max_image_side >= 0) ? cfg.max_image_side : 1024,
      curConcurrency: cfg.concurrency || 1,
      curMaxTokens: Math.max(256, cfg.max_tokens || 1024),
    });
    // Ensure preset dropdown stays valid if a saved ID no longer exists.
    if (!$("curPresetSelect").value && state.curation.presets && state.curation.presets.length) {
      $("curPresetSelect").value = state.curation.presets[0].id;
    }
    renderSavedPromptsSelect();
    updateCurMetaHint();
    updateCurPromptPreview();
    openModal("curationRunModal");
  });
  $("curNewCsvBtn").addEventListener("click", () => {
    if (state.curation.nextCsvPath) {
      $("curCsvPathInput").value = state.curation.nextCsvPath;
      updateCurMetaHint();
    }
  });
  $("curLoadCsvBtn").addEventListener("click", async () => {
    try {
      const snap = await api("/api/curation/load-csv", {
        method: "POST",
        body: JSON.stringify({
          csv_path: $("curCsvPathInput").value.trim(),
          sharp_threshold: parseSharpThreshold($("curRunSharpThreshold").value, 25),
        }),
      });
      applyCurationSnapshot(snap);
      if (state.folder && snap.csv_path) rememberCurationCsv(state.folder, snap.csv_path);
      const restored = applyMetaToForm(snap.meta);
      if (restored) {
        curationRunPrefs.save();
        await persistCurationPrefs();
      }
      closeModal("curationRunModal");
      const tail = restored ? t("toast.curCsvMetaRestoredTail") : "";
      toast(t("toast.curCsvLoaded", { checked: snap.checked_count, total: snap.total, tail }));
    } catch (err) {
      toast(err.message, "err");
    }
  });
  $("startCurationBtn").addEventListener("click", () => startCurationJob(null));

  $("openCurationExportBtn").addEventListener("click", () => {
    if (!state.folder) { toast(t("toast.openFolderFirst"), "err"); return; }
    updateDecisionCountsUI();
    const dc = state.curation.decisionCounts;
    $("curExportCountsText").textContent = t("curExp.counts", {
      train: dc.train || 0,
      val: dc.val || 0,
      skip: dc.skip || 0,
    });
    $("curExportDirInput").value = state.curation.defaultExportDir || "";
    $("curBucketsOutDirInput").value = state.curation.defaultReviewDir || "";
    curationExportPrefs.restore();
    $("curBucketsCleanAllCheck").checked = false;
    const cbClean = $("curBucketsCleanAllCheck");
    const selConflict = $("curBucketsOnConflictSelect");
    if (cbClean && selConflict) {
      const isAppend = selConflict.value === "append";
      cbClean.disabled = isAppend;
      if (isAppend) cbClean.checked = false;
    }
    $("curExportResultBox").classList.add("hidden");
    $("curBucketsResultBox").classList.add("hidden");
    $("curOpenExportedTrainBtn").classList.add("hidden");
    renderExportBucketsChecklist();
    openModal("curationExportModal");
  });
  const bucketsConflictSel = $("curBucketsOnConflictSelect");
  if (bucketsConflictSel) {
    bucketsConflictSel.addEventListener("change", () => {
      const cb = $("curBucketsCleanAllCheck");
      if (!cb) return;
      const isAppend = bucketsConflictSel.value === "append";
      cb.disabled = isAppend;
      if (isAppend) cb.checked = false;
    });
  }
  document.querySelectorAll("[data-export-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-export-tab]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      $("expTrainValPane").classList.add("hidden");
      $("expBucketsPane").classList.add("hidden");
      $(btn.dataset.exportTab).classList.remove("hidden");
    });
  });
  const formatConflicts = (conflicts) =>
    (conflicts || [])
      .map((c) => t("confirm.conflictItem", { path: c.path, n: c.file_count ?? 0 }))
      .join("\n");

  const runExportWithConfirm = async (url, payload, confirmKey) => {
    try {
      return await api(url, { method: "POST", body: JSON.stringify({ ...payload, overwrite: false }) });
    } catch (err) {
      if (err && err.status === 409 && err.detail && err.detail.code === "export_exists") {
        const list = formatConflicts(err.detail.conflicts);
        if (!confirm(t(confirmKey, { list }))) return null;
        return await api(url, { method: "POST", body: JSON.stringify({ ...payload, overwrite: true }) });
      }
      throw err;
    }
  };

  $("confirmExportBucketsBtn").addEventListener("click", async () => {
    const selected = Array.from($("curBucketsChecklist").querySelectorAll("input[type='checkbox']:checked")).map((el) => el.value);
    if (!selected.length) { toast(t("toast.selectBucketFirst"), "err"); return; }
    const append = $("curBucketsOnConflictSelect").value === "append";
    const cleanAll = !append && $("curBucketsCleanAllCheck").checked;
    try {
      const res = await runExportWithConfirm(
        "/api/curation/export-buckets",
        {
          out_dir: $("curBucketsOutDirInput").value.trim(),
          copy_mode: $("curBucketsCopyMode").value,
          only_buckets: selected,
          clean_all: cleanAll,
          append,
        },
        cleanAll ? "confirm.overwriteBucketsAll" : "confirm.overwriteBuckets"
      );
      if (!res) return;
      const parts = Object.entries(res.bucket_counts || {}).map(([k, v]) => `${i18n.bucketLabel(k)}: ${v}`);
      const box = $("curBucketsResultBox");
      box.textContent = t(res.append ? "curExp.bucketsDoneAppend" : "curExp.bucketsDone", {
        total: res.total_exported,
        mode: res.copy_mode,
        dir: res.output_dir,
        parts: parts.join(" · "),
      });
      box.classList.remove("hidden");
      toast(t(res.append ? "toast.exportedBucketsAppend" : "toast.exportedBuckets", { n: res.total_exported }));
    } catch (err) {
      toast(err.message, "err");
    }
  });
  $("confirmCurationExportBtn").addEventListener("click", async () => {
    const append = $("curExportOnConflictSelect").value === "append";
    try {
      const res = await runExportWithConfirm(
        "/api/curation/export",
        {
          dataset_out: $("curExportDirInput").value.trim(),
          copy_mode: $("curExportCopyMode").value,
          write_captions: $("curExportCaptionsCheck").checked,
          append,
        },
        "confirm.overwriteSplit"
      );
      if (!res) return;
      state.curation.lastExportedTrainDir = res.train_dir;
      const box = $("curExportResultBox");
      box.textContent = t(res.append ? "curExp.splitDoneAppend" : "curExp.splitDone", {
        train: res.train_count,
        val: res.val_count,
        dir: res.output_dir,
      });
      box.classList.remove("hidden");
      if (res.train_count > 0) $("curOpenExportedTrainBtn").classList.remove("hidden");
      toast(t(res.append ? "toast.exportedSplitAppend" : "toast.exportedSplit", { train: res.train_count, val: res.val_count }));
    } catch (err) {
      toast(err.message, "err");
    }
  });
  $("curOpenExportedTrainBtn").addEventListener("click", async () => {
    const dir = state.curation.lastExportedTrainDir;
    if (!dir) return;
    closeModal("curationExportModal");
    $("recursiveCheck").checked = false;
    setMode("caption");
    await openFolder(dir);
  });
}

function renderExportBucketsChecklist() {
  const list = $("curBucketsChecklist");
  if (!list) return;
  const prevChecked = new Map();
  list.querySelectorAll("input[type='checkbox']").forEach((cb) => prevChecked.set(cb.value, cb.checked));
  list.innerHTML = "";
  const bc = state.curation.bucketCounts || {};
  const bucketEntries = (state.curation.buckets || []).concat([
    ["unchecked", i18n.bucketLabel("unchecked")],
    ["skipped", i18n.bucketLabel("skipped")],
  ]);
  bucketEntries.forEach(([key, label]) => {
    const cnt = bc[key] || 0;
    if (cnt === 0) return;
    const lbl = document.createElement("label");
    lbl.className = "inline-check";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.value = key;
    cb.checked = prevChecked.has(key) ? prevChecked.get(key) : (key !== "unchecked" && key !== "skipped");
    const sp = document.createElement("span");
    sp.textContent = `${i18n.bucketLabel(key, label)} (${cnt})`;
    sp.title = `${key}: ${label}`;
    lbl.append(cb, sp);
    list.appendChild(lbl);
  });
}

function makeUniquePresetId(baseId) {
  const cleanBase = String(baseId || "custom_preset").replace(/[^A-Za-z0-9_-]/g, "_").replace(/^[^A-Za-z0-9]+/, "") || "custom_preset";
  const taken = new Set(state.presets.map((p) => p.id.toLowerCase()));
  let cand = `${cleanBase}_custom`.slice(0, 64);
  if (!taken.has(cand.toLowerCase())) return cand;
  let i = 2;
  while (taken.has(`${cleanBase}_custom_${i}`.toLowerCase())) i++;
  return `${cleanBase}_custom_${i}`.slice(0, 64);
}

function renderPresetList() {
  const box = $("presetListBox");
  if (!box) return;
  box.innerHTML = "";
  state.presets.forEach((p) => {
    const src = p.source || "builtin";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `preset-item${p.id === state.selectedPresetEditorId ? " active" : ""}`;

    const top = document.createElement("div");
    top.className = "preset-item-top";
    const nameEl = document.createElement("span");
    nameEl.className = "preset-item-name";
    nameEl.textContent = i18n.presetName(p);
    const tag = document.createElement("span");
    tag.className = `preset-tag ${src}`;
    tag.textContent = t(`presets.source.${src}`);
    top.append(nameEl, tag);

    const idEl = document.createElement("span");
    idEl.className = "preset-item-id mono";
    idEl.textContent = p.id;

    btn.append(top, idEl);
    btn.addEventListener("click", () => selectPresetInEditor(p.id));
    box.appendChild(btn);
  });
}

function selectPresetInEditor(presetId) {
  const p = state.presets.find((x) => x.id === presetId);
  if (!p) return;
  state.selectedPresetEditorId = p.id;
  const src = p.source || "builtin";
  $("pmId").value = p.id;
  $("pmName").value = i18n.presetName(p);
  $("pmFamily").value = p.model_family || "general";
  $("pmCategory").value = p.category || "general";
  $("pmDescription").value = i18n.presetDesc(p);
  $("pmSystemPrompt").value = p.system_prompt || "";
  $("pmUserPrompt").value = p.user_prompt || "";

  $("pmReadonlyHint").classList.toggle("hidden", src !== "builtin");
  const delBtn = $("pmDeleteBtn");
  if (src === "custom") {
    delBtn.classList.remove("hidden");
    delBtn.textContent = t("presets.delete");
  } else if (src === "override") {
    delBtn.classList.remove("hidden");
    delBtn.textContent = t("presets.restore");
  } else {
    delBtn.classList.add("hidden");
  }
  renderPresetList();
}

function startNewPresetDraft() {
  state.selectedPresetEditorId = "";
  $("pmId").value = makeUniquePresetId("my_preset");
  $("pmName").value = "";
  $("pmFamily").value = "general";
  $("pmCategory").value = "general";
  $("pmDescription").value = "";
  $("pmSystemPrompt").value = "";
  $("pmUserPrompt").value = "";
  $("pmReadonlyHint").classList.add("hidden");
  $("pmDeleteBtn").classList.add("hidden");
  renderPresetList();
  $("pmName").focus();
}

function duplicateCurrentPresetDraft() {
  const curId = $("pmId").value.trim() || "custom";
  const curName = $("pmName").value.trim() || curId;
  state.selectedPresetEditorId = "";
  $("pmId").value = makeUniquePresetId(curId);
  $("pmName").value = `${curName} (Custom)`;
  $("pmReadonlyHint").classList.add("hidden");
  $("pmDeleteBtn").classList.add("hidden");
  renderPresetList();
  $("pmName").focus();
}

function openPresetManagerFromBatch() {
  renderPresetList();
  if (state.presets.length) {
    const defId = $("batchPresetSelect").value || state.selectedPresetEditorId || state.presets[0].id;
    selectPresetInEditor(defId);
  }
  closeModal("batchModal");
  openModal("presetManagerModal");
}

function openPresetEditorFromBatch() {
  const base = getPresetById($("batchPresetSelect").value);
  const editedSys = $("batchSystemPrompt").value.trim();
  closeModal("batchModal");
  state.selectedPresetEditorId = "";
  $("pmId").value = makeUniquePresetId(base ? base.id : "custom");
  $("pmName").value = base ? `${i18n.presetName(base)} (Custom)` : "";
  $("pmFamily").value = (base && base.model_family) || "general";
  $("pmCategory").value = (base && base.category) || "general";
  $("pmDescription").value = base ? i18n.presetDesc(base) : "";
  $("pmSystemPrompt").value = editedSys || (base ? base.system_prompt : "");
  $("pmUserPrompt").value = (base && base.user_prompt) || "";
  $("pmReadonlyHint").classList.add("hidden");
  $("pmDeleteBtn").classList.add("hidden");
  renderPresetList();
  openModal("presetManagerModal");
  $("pmName").focus();
}

async function savePresetFromEditor() {
  const payload = {
    id: $("pmId").value.trim(),
    name: $("pmName").value.trim(),
    model_family: $("pmFamily").value,
    category: $("pmCategory").value,
    style: "natural",
    description: $("pmDescription").value.trim(),
    system_prompt: $("pmSystemPrompt").value.trim(),
    user_prompt: $("pmUserPrompt").value.trim(),
  };
  try {
    const res = await api("/api/presets", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    state.presets = res.presets || [];
    state.selectedPresetEditorId = res.preset.id;
    populatePresetSelects();
    $("batchPresetSelect").value = res.preset.id;
    syncBatchPresetFields();
    saveBatchPrefs({ preset_id: res.preset.id, system_prompt: "", system_prompt_custom: false });
    selectPresetInEditor(res.preset.id);
    toast(t("toast.presetSaved", { name: res.preset.name }));
  } catch (err) {
    toast(err.message, "err");
  }
}

async function deletePresetFromEditor() {
  const targetId = state.selectedPresetEditorId || $("pmId").value.trim();
  const p = state.presets.find((x) => x.id === targetId);
  if (!p) return;
  const isOverride = p.source === "override";
  const msg = isOverride
    ? t("confirm.restorePreset", { id: p.id })
    : t("confirm.deletePreset", { name: p.name, id: p.id });
  if (!confirm(msg)) return;
  try {
    const res = await api(`/api/presets/${encodeURIComponent(p.id)}`, { method: "DELETE" });
    state.presets = res.presets || [];
    populatePresetSelects();
    toast(
      res.outcome === "restored_builtin"
        ? t("toast.presetRestored", { id: p.id })
        : t("toast.presetDeleted", { id: p.id })
    );
    const next = state.presets.find((x) => x.id === p.id) || state.presets[0];
    if (next) selectPresetInEditor(next.id);
    else startNewPresetDraft();
  } catch (err) {
    toast(err.message, "err");
  }
}

function rerenderForLanguage() {
  populatePresetSelects();
  populateCurationPresetSelect();
  renderPresetList();
  if (state.selectedPresetEditorId && state.presets.some((x) => x.id === state.selectedPresetEditorId)) {
    const delBtn = $("pmDeleteBtn");
    const cur = state.presets.find((x) => x.id === state.selectedPresetEditorId);
    if (cur && cur.source === "custom") delBtn.textContent = t("presets.delete");
    else if (cur && cur.source === "override") delBtn.textContent = t("presets.restore");
  }
  renderSavedBatchExtrasSelect();
  renderSavedPromptsSelect();
  updateCurMetaHint();
  if (state.config) {
    $("cfgApiKey").placeholder = state.config.has_api_key ? t("settings.apiKeySaved") : "EMPTY";
  }
  if ($("batchModalTitle")) {
    $("batchModalTitle").textContent = t(
      state.batchModalMode === "single" ? "editor.recaptionModalTitle" : "batch.title"
    );
  }
  renderThumbGrid();
  const sel = getSelectedItem();
  if (sel) {
    renderIssueBadges(sel);
  } else {
    $("currentFileName").textContent = t("viewer.noneSelected");
  }
  updateCharCount();
  updateCollapsibleZoneLabels();

  if (state.prep.loaded) {
    renderPrepAll();
  }
  if (state.curation.loaded) {
    $("curProgressSummary").textContent = t("cur.progressSummary", {
      checked: state.curation.checkedCount,
      total: state.curation.total,
    });
    populateCurationSelects();
    renderCurationBucketTabs();
    renderCurationMatrix();
    renderCurationGrid();
    if (state.curation.selectedPath && state.curation.items.some((x) => x.rel_path === state.curation.selectedPath)) {
      selectCurationImage(state.curation.selectedPath);
    } else {
      $("curCurrentFileName").textContent = t("viewer.noneSelected");
    }
    const dc = state.curation.decisionCounts || {};
    $("curExportCountsText").textContent = t("curExp.counts", {
      train: dc.train || 0,
      val: dc.val || 0,
      skip: dc.skip || 0,
    });
    renderExportBucketsChecklist();
  } else {
    $("curCurrentFileName").textContent = t("viewer.noneSelected");
  }

  if (state.lastJob) {
    showJobBanner(state.lastJob);
  }
  renderMetaFileList();
  renderMetaCurrentSub();
  renderMetaExtraKv();
  updateMetaSaveStatus();
  if (state.metadata.lastPathChecks) renderMetaPathChecks(state.metadata.lastPathChecks);
}

// ---------------- LoRA Metadata Workbench ----------------

const META_PRIMARY_KEYS = new Set([
  "modelspec.title",
  "modelspec.description",
  "modelspec.usage_hint",
  "modelspec.resolution",
  "trigger_word",
  "recommended_weight",
  "ot_config",
]);

function renderMetaFileList() {
  const m = state.metadata;
  const box = $("metaFileList");
  if (!box) return;
  const q = (m.search || "").trim().toLowerCase();
  const filtered = m.items.filter((it) => {
    if (m.filter === "missing_desc" && it.has_description) return false;
    if (m.filter === "has_config" && !it.has_embedded_config) return false;
    if (q && !(it.name || "").toLowerCase().includes(q)) return false;
    return true;
  });
  $("metaListCount").textContent = `${filtered.length} / ${m.items.length}`;
  box.innerHTML = "";
  if (!filtered.length) {
    const empty = document.createElement("div");
    empty.className = "empty-hint";
    empty.textContent = m.items.length ? t("meta.noMatch") : t("meta.emptyList");
    box.appendChild(empty);
    return;
  }
  filtered.forEach((it) => {
    const card = document.createElement("div");
    card.className = `meta-file-card${m.selectedPath === it.path ? " selected" : ""}`;
    const topRow = document.createElement("div");
    topRow.className = "meta-card-top";
    const nameEl = document.createElement("div");
    nameEl.className = "meta-file-name";
    nameEl.textContent = it.name;
    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "meta-card-remove";
    removeBtn.textContent = "×";
    removeBtn.title = t("meta.removeFromListTitle");
    removeBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      removeLoraFromList(it.path);
    });
    topRow.appendChild(nameEl);
    topRow.appendChild(removeBtn);
    const pills = document.createElement("div");
    pills.className = "meta-file-pills";
    const mk = (txt, cls = "") => {
      const s = document.createElement("span");
      s.className = `meta-pill ${cls}`;
      s.textContent = txt;
      return s;
    };
    pills.appendChild(mk(`${it.size_mb} MB`));
    if (it.rank !== null && it.rank !== undefined) pills.appendChild(mk(`r${it.rank}`));
    pills.appendChild(mk(it.has_trigger ? "TW ✓" : "TW ✗", it.has_trigger ? "ok" : "warn"));
    pills.appendChild(mk(it.has_description ? "Desc ✓" : "Desc ✗", it.has_description ? "ok" : "warn"));
    if (it.has_embedded_config) {
      const cfgPill = mk("config", "warn");
      cfgPill.title = (it.embedded_config_keys || []).join(", ");
      pills.appendChild(cfgPill);
    }
    if (m.drafts && m.drafts[normalizeLoraKey(it.path)]) {
      pills.appendChild(mk(t("meta.statusUnsaved"), "warn"));
    }
    card.appendChild(topRow);
    card.appendChild(pills);
    card.addEventListener("click", () => inspectLoraFile(it.path));
    box.appendChild(card);
  });
}

function renderMetaCurrentSub() {
  const el = $("metaCurrentSub");
  if (!el) return;
  const info = state.metadata.currentSummary;
  if (!info) {
    el.textContent = "";
    return;
  }
  const rank = info.ranks ? t("meta.currentSubRank", { ranks: info.ranks }) : "";
  el.textContent = t("meta.currentSub", {
    size: info.size_mb,
    tensors: info.tensor_count,
    rank,
    te: info.has_te ? " · TE" : "",
  });
}

function clearSelectedLora() {
  const m = state.metadata;
  m.selectedPath = "";
  m.existingMeta = {};
  m.pendingExtraKv = {};
  m.embeddedConfigKeys = [];
  m.currentSummary = null;
  $("metaCurrentName").textContent = t("meta.noneSelected");
  renderMetaCurrentSub();
  $("metaTitleInput").value = "";
  $("metaTriggerInput").value = "";
  $("metaWeightInput").value = "";
  $("metaResInput").value = "";
  $("metaArchReadonly").value = "";
  $("metaDescInput").value = "";
  $("metaUsageInput").value = "";
  $("metaStripConfigCheck").checked = false;
  $("metaStripConfigCheck").disabled = true;
  $("metaConfigBadge").classList.add("hidden");
  $("metaGenStatusBox").textContent = "—";
  renderMetaExtraKv();
  updateMetaSaveStatus();
}

const META_EDITABLE_FIELD_MAP = [
  ["metaTitleInput", "modelspec.title"],
  ["metaTriggerInput", "trigger_word"],
  ["metaWeightInput", "recommended_weight"],
  ["metaResInput", "modelspec.resolution"],
  ["metaDescInput", "modelspec.description"],
  ["metaUsageInput", "modelspec.usage_hint"],
];

function isMetaDirty() {
  const m = state.metadata;
  if (!m.selectedPath) return false;
  if ($("metaStripConfigCheck").checked && m.embeddedConfigKeys.length > 0) return true;
  const ex = m.existingMeta || {};
  for (const [elId, key] of META_EDITABLE_FIELD_MAP) {
    const el = $(elId);
    const curVal = el ? String(el.value || "").trim() : "";
    const oldVal = String(ex[key] || "").trim();
    if (curVal !== oldVal) return true;
  }
  const pending = m.pendingExtraKv || {};
  for (const [k, v] of Object.entries(pending)) {
    if (String(v ?? "") !== String(ex[k] ?? "")) return true;
  }
  return false;
}

function syncCurrentMetaDraft() {
  const m = state.metadata;
  if (!m.selectedPath) return;
  if (!m.drafts) m.drafts = {};
  const key = normalizeLoraKey(m.selectedPath);
  if (isMetaDirty()) {
    m.drafts[key] = {
      fields: {
        "modelspec.title": $("metaTitleInput").value,
        trigger_word: $("metaTriggerInput").value,
        recommended_weight: $("metaWeightInput").value,
        "modelspec.resolution": $("metaResInput").value,
        "modelspec.description": $("metaDescInput").value,
        "modelspec.usage_hint": $("metaUsageInput").value,
      },
      pendingExtraKv: Object.assign({}, m.pendingExtraKv || {}),
      stripConfig: Boolean($("metaStripConfigCheck").checked && m.embeddedConfigKeys.length > 0),
      genStatus: $("metaGenStatusBox").textContent || "—",
    };
  } else {
    delete m.drafts[key];
  }
}

function updateMetaSaveStatus() {
  const badge = $("metaSaveStatusBadge");
  if (!badge) return;
  if (!state.metadata.selectedPath) {
    badge.classList.add("hidden");
    badge.classList.remove("saved", "dirty");
    badge.textContent = "";
    return;
  }
  const key = normalizeLoraKey(state.metadata.selectedPath);
  const hadDraft = Boolean(state.metadata.drafts && state.metadata.drafts[key]);
  const dirty = isMetaDirty();
  const nextState = dirty ? "dirty" : "saved";
  const changed = !badge.classList.contains(nextState);
  syncCurrentMetaDraft();
  badge.classList.remove("hidden", "saved", "dirty", "autosave");
  badge.classList.add(nextState);
  badge.textContent = t(dirty ? "status.unsaved" : "status.saved");
  if (changed) pulseBadge(badge);
  if (hadDraft !== dirty) {
    renderMetaFileList();
  }
}

const META_PATH_CHECK_UI = [
  { key: "workspace", inputId: "metaWorkspaceInput", statusId: "metaWorkspaceStatus", kind: "workspace" },
  { key: "dataset", inputId: "metaDatasetInput", statusId: "metaDatasetStatus", kind: "dataset" },
  { key: "val_dataset", inputId: "metaValDatasetInput", statusId: "metaValDatasetStatus", kind: "dataset" },
  { key: "samples_dir", inputId: "metaSamplesInput", statusId: "metaSamplesStatus", kind: "samples" },
  { key: "workspace_root", inputId: "metaWorkspaceRootInput", statusId: "metaWorkspaceRootStatus", kind: "root" },
  { key: "datasets_root", inputId: "metaDatasetsRootInput", statusId: "metaDatasetsRootStatus", kind: "root" },
];

function renderMetaPathChecks(checks) {
  if (!checks || typeof checks !== "object") return;
  state.metadata.lastPathChecks = checks;
  META_PATH_CHECK_UI.forEach(({ key, inputId, statusId, kind }) => {
    const info = checks[key] || { state: "empty" };
    const input = $(inputId);
    const el = $(statusId);
    if (!el) return;
    el.classList.remove("ok", "warn", "missing");
    if (input) input.classList.toggle("meta-path-missing", info.state === "missing");
    if (!info.state || info.state === "empty") {
      el.classList.add("hidden");
      el.textContent = "";
      return;
    }
    el.classList.remove("hidden", "ok", "warn", "missing");
    el.classList.add(info.state);
    if (info.state === "missing") {
      el.textContent = t("meta.pathMissing");
      return;
    }
    if (kind === "workspace") {
      if (info.state === "ok") {
        const samplesTail = info.has_samples ? " · samples/" : "";
        el.textContent = t("meta.pathWsOk", { config: `config/${info.config_name || "config.json"}`, samples: samplesTail });
      } else {
        el.textContent = t("meta.pathWsWarn");
      }
    } else if (kind === "dataset") {
      el.textContent = info.state === "ok"
        ? t("meta.pathDsOk", { imgs: info.image_count || 0, caps: info.caption_count || 0 })
        : t("meta.pathDsWarn");
    } else if (kind === "samples") {
      el.textContent = info.state === "ok"
        ? t("meta.pathSamplesOk", { n: info.sample_count || 0 })
        : t("meta.pathSamplesWarn");
    } else {
      el.textContent = info.state === "ok"
        ? t("meta.pathRootOk", { n: info.subdir_count || 0 })
        : t("meta.pathRootWarn");
    }
  });
}

async function runMetaPathCheck() {
  const m = state.metadata;
  const seq = (m.pathCheckSeq || 0) + 1;
  m.pathCheckSeq = seq;
  const payload = {
    workspace: $("metaWorkspaceInput").value.trim(),
    dataset: $("metaDatasetInput").value.trim(),
    val_dataset: $("metaValDatasetInput").value.trim(),
    samples_dir: $("metaSamplesInput").value.trim(),
    workspace_root: $("metaWorkspaceRootInput").value.trim(),
    datasets_root: $("metaDatasetsRootInput").value.trim(),
  };
  if (Object.values(payload).every((v) => !v)) {
    const empty = {};
    META_PATH_CHECK_UI.forEach(({ key }) => { empty[key] = { state: "empty" }; });
    renderMetaPathChecks(empty);
    return;
  }
  try {
    const res = await api("/api/lora/check-paths", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    if (seq !== m.pathCheckSeq) return;
    renderMetaPathChecks(res);
  } catch {
    // Keep last known UI state on transient errors.
  }
}

function scheduleMetaPathCheck(immediate = false) {
  const m = state.metadata;
  if (m.pathCheckTimer) {
    clearTimeout(m.pathCheckTimer);
    m.pathCheckTimer = null;
  }
  if (immediate) {
    runMetaPathCheck();
    return;
  }
  m.pathCheckTimer = setTimeout(() => {
    m.pathCheckTimer = null;
    runMetaPathCheck();
  }, 250);
}

function recordMetaScanRoot(rawPath) {
  const v = String(rawPath || "").trim();
  if (!v) return;
  const list = Array.isArray(state.metadata.scanRoots) ? state.metadata.scanRoots : [];
  const norm = normalizeLoraKey(v);
  state.metadata.scanRoots = [v, ...list.filter((x) => normalizeLoraKey(x) !== norm)].slice(0, 20);
}

function removeLoraFromList(filePath) {
  const m = state.metadata;
  m.items = m.items.filter((x) => x.path !== filePath);
  const removedKey = normalizeLoraKey(filePath);
  if (m.drafts) delete m.drafts[removedKey];
  if (Array.isArray(m.scanRoots)) {
    m.scanRoots = m.scanRoots.filter((r) => normalizeLoraKey(r) !== removedKey);
  }
  if (m.selectedPath === filePath) {
    clearSelectedLora();
  }
  saveMetadataList();
  saveMetadataPrefs();
  renderMetaFileList();
}

async function refreshLoraList() {
  const m = state.metadata;
  const inputPath = $("metaScanPathInput").value.trim();
  const scanPaths = [];
  const seen = new Set();
  [...(Array.isArray(m.scanRoots) ? m.scanRoots : []), inputPath].forEach((p) => {
    const v = String(p || "").trim();
    if (!v) return;
    const k = normalizeLoraKey(v);
    if (seen.has(k)) return;
    seen.add(k);
    scanPaths.push(v);
  });
  if (!m.items.length && !scanPaths.length) {
    toast(t("meta.toastNoScanPath"), "err");
    return;
  }
  const btn = $("metaRefreshBtn");
  if (btn) btn.disabled = true;
  try {
    const res = await api("/api/lora/refresh", {
      method: "POST",
      body: JSON.stringify({
        paths: m.items.map((x) => x.path),
        scan_paths: scanPaths,
        recursive: $("metaRecursiveCheck").checked,
      }),
    });
    m.items = res.items || [];
    if (inputPath) recordMetaScanRoot(inputPath);
    const normSel = normalizeLoraKey(m.selectedPath);
    if (m.selectedPath && !m.items.some((x) => normalizeLoraKey(x.path) === normSel)) {
      clearSelectedLora();
    }
    saveMetadataList();
    saveMetadataPrefs();
    renderMetaFileList();
    toast(t("meta.toastRefreshed", {
      total: res.total || 0,
      added: res.added_count || 0,
      removed: res.removed_count || 0,
    }));
  } catch (err) {
    toast(err.message, "err");
  } finally {
    if (btn) btn.disabled = false;
  }
}

function renderMetaExtraKv() {
  const box = $("metaExtraKvBox");
  if (!box) return;
  const merged = Object.assign({}, state.metadata.existingMeta || {}, state.metadata.pendingExtraKv || {});
  box.innerHTML = "";
  const hiddenKeys = new Set(state.metadata.embeddedConfigKeys || []);
  const entries = Object.entries(merged).filter(([k]) => !META_PRIMARY_KEYS.has(k) && !hiddenKeys.has(k));
  if (!entries.length) {
    const empty = document.createElement("div");
    empty.className = "muted";
    empty.style.fontSize = "11px";
    empty.textContent = "—";
    box.appendChild(empty);
    return;
  }
  entries.sort(([a], [b]) => a.localeCompare(b));
  entries.forEach(([k, v]) => {
    const div = document.createElement("div");
    div.className = "meta-kv";
    const ke = document.createElement("span");
    ke.className = "k mono";
    ke.textContent = k;
    const ve = document.createElement("span");
    ve.className = "v mono";
    ve.style.wordBreak = "break-all";
    ve.textContent = String(v);
    div.appendChild(ke);
    div.appendChild(ve);
    box.appendChild(div);
  });
}

async function scanLoraPath() {
  const raw = $("metaScanPathInput").value.trim();
  if (!raw) return;
  const btn = $("metaScanBtn");
  if (btn) btn.disabled = true;
  const appendMode = Boolean($("metaAppendCheck") && $("metaAppendCheck").checked);
  try {
    const res = await api("/api/lora/scan", {
      method: "POST",
      body: JSON.stringify({ path: raw, recursive: $("metaRecursiveCheck").checked }),
    });
    const incoming = res.items || [];
    const norm = (p) => String(p || "").replace(/\\/g, "/").toLowerCase();
    if (appendMode) {
      // Prepend newly scanned items so they are immediately visible at the top
      const byKey = new Map();
      const order = [];
      incoming.forEach((it) => {
        const k = norm(it.path);
        if (!byKey.has(k)) order.push(k);
        byKey.set(k, it);
      });
      state.metadata.items.forEach((it) => {
        const k = norm(it.path);
        if (!byKey.has(k)) {
          order.push(k);
          byKey.set(k, it);
        }
      });
      state.metadata.items = order.map((k) => byKey.get(k));
      recordMetaScanRoot(raw);
    } else {
      state.metadata.items = incoming;
      state.metadata.scanRoots = [raw];
      const normSel = normalizeLoraKey(state.metadata.selectedPath);
      if (state.metadata.selectedPath && !incoming.some((it) => normalizeLoraKey(it.path) === normSel)) {
        clearSelectedLora();
      }
    }
    recordMetaHistory("scanPath", raw);
    saveMetadataList();
    saveMetadataPrefs();
    renderMetaFileList();
    const listBox = $("metaFileList");
    if (listBox) listBox.scrollTop = 0;
    const errCount = Array.isArray(res.errors) ? res.errors.length : 0;
    toast(
      errCount > 0
        ? t("meta.toastScannedWithErr", { n: res.total, err: errCount })
        : t("meta.toastScanned", { n: res.total }),
      errCount > 0 ? "err" : "ok"
    );
    if (incoming.length === 1) {
      await inspectLoraFile(incoming[0].path);
    }
  } catch (err) {
    toast(err.message, "err");
  } finally {
    if (btn) btn.disabled = false;
  }
}

function clearMetaList() {
  state.metadata.items = [];
  state.metadata.scanRoots = [];
  clearSelectedLora();
  saveMetadataList();
  saveMetadataPrefs();
  renderMetaFileList();
  toast(t("meta.toastCleared"));
}

async function inspectLoraFile(filePath, options = {}) {
  const { silent = false, discardDraft = false } = options;
  const m = state.metadata;
  if (!m.drafts) m.drafts = {};
  if (discardDraft) {
    delete m.drafts[normalizeLoraKey(filePath)];
  } else if (m.selectedPath) {
    syncCurrentMetaDraft();
  }
  const reqSeq = (m.inspectSeq || 0) + 1;
  m.inspectSeq = reqSeq;
  try {
    const res = await api("/api/lora/inspect", {
      method: "POST",
      body: JSON.stringify({ path: filePath }),
    });
    if (reqSeq !== m.inspectSeq) return;
    const prevSelected = m.selectedPath;
    const normKey = normalizeLoraKey(res.path);
    const draft = discardDraft ? null : (m.drafts[normKey] || null);
    m.selectedPath = res.path;
    m.existingMeta = res.existing_meta || {};
    m.pendingExtraKv = draft ? Object.assign({}, draft.pendingExtraKv || {}) : {};
    m.embeddedConfigKeys = res.embedded_config_keys || [];
    $("metaCurrentName").textContent = res.name;
    const ranks = (res.detected_ranks || []).join("/");
    m.currentSummary = {
      size_mb: res.size_mb,
      tensor_count: res.tensor_count,
      ranks,
      has_te: Boolean(res.has_text_encoder_weights),
    };
    renderMetaCurrentSub();
    if (draft && draft.fields) {
      $("metaTitleInput").value = draft.fields["modelspec.title"] ?? "";
      $("metaTriggerInput").value = draft.fields.trigger_word ?? "";
      $("metaWeightInput").value = draft.fields.recommended_weight ?? "";
      $("metaResInput").value = draft.fields["modelspec.resolution"] ?? "";
      $("metaDescInput").value = draft.fields["modelspec.description"] ?? "";
      $("metaUsageInput").value = draft.fields["modelspec.usage_hint"] ?? "";
    } else {
      $("metaTitleInput").value = m.existingMeta["modelspec.title"] || "";
      $("metaTriggerInput").value = m.existingMeta.trigger_word || "";
      $("metaWeightInput").value = m.existingMeta.recommended_weight || "";
      $("metaResInput").value = m.existingMeta["modelspec.resolution"] || "";
      $("metaDescInput").value = m.existingMeta["modelspec.description"] || "";
      $("metaUsageInput").value = m.existingMeta["modelspec.usage_hint"] || "";
    }
    $("metaArchReadonly").value = m.existingMeta["modelspec.architecture"] || "";
    const defStrip = Boolean($("metaDefStripConfigCheck") && $("metaDefStripConfigCheck").checked);
    const shouldStrip = draft
      ? Boolean(draft.stripConfig && m.embeddedConfigKeys.length > 0)
      : Boolean(defStrip && m.embeddedConfigKeys.length > 0);
    $("metaStripConfigCheck").checked = shouldStrip;
    $("metaStripConfigCheck").disabled = m.embeddedConfigKeys.length === 0;
    const badge = $("metaConfigBadge");
    badge.textContent = m.embeddedConfigKeys.join(", ");
    badge.classList.toggle("hidden", m.embeddedConfigKeys.length === 0);
    $("metaGenStatusBox").textContent = draft ? (draft.genStatus || "—") : "—";
    const savedForLora = state.metadata.perLora && state.metadata.perLora[normKey];
    if (savedForLora) {
      $("metaWorkspaceInput").value = savedForLora.workspace || "";
      $("metaDatasetInput").value = savedForLora.dataset || "";
      $("metaValDatasetInput").value = savedForLora.valDataset || "";
      $("metaSamplesInput").value = savedForLora.samples || "";
      if (typeof savedForLora.extraPrompt === "string") $("metaExtraPromptInput").value = savedForLora.extraPrompt;
    } else if (prevSelected !== res.path) {
      $("metaWorkspaceInput").value = "";
      $("metaDatasetInput").value = "";
      $("metaValDatasetInput").value = "";
      $("metaSamplesInput").value = "";
      if ($("metaWorkspaceRootInput").value.trim() || $("metaDatasetsRootInput").value.trim()) {
        await runLoraAutoMatch(true);
      }
    }
    saveMetadataPrefs();
    renderMetaFileList();
    renderMetaExtraKv();
    updateMetaSaveStatus();
    scheduleMetaPathCheck(true);
  } catch (err) {
    if (!silent) toast(err.message, "err");
  }
}

async function generateLoraMeta(useVlm) {
  const m = state.metadata;
  if (!m.selectedPath) {
    toast(t("meta.toastSelectFirst"), "err");
    return;
  }
  const targetPath = m.selectedPath;
  const targetKey = normalizeLoraKey(targetPath);
  const valInputVal = $("metaValDatasetInput").value.trim();
  const btn = useVlm ? $("metaGenerateVlmBtn") : $("metaExtractFactsBtn");
  const origText = btn.textContent;
  btn.disabled = true;
  if (useVlm) btn.textContent = t("meta.generating");
  const ms = readMetaSettingsFromForm();
  try {
    const res = await api("/api/lora/generate-meta", {
      method: "POST",
      body: JSON.stringify({
        lora_path: targetPath,
        workspace: $("metaWorkspaceInput").value.trim(),
        dataset: $("metaDatasetInput").value.trim(),
        val_dataset: valInputVal,
        samples_dir: $("metaSamplesInput").value.trim(),
        trainer: ms.trainer,
        trigger_word: $("metaTriggerInput").value.trim(),
        use_vlm: useVlm,
        max_samples: ms.maxSamples,
        max_captions: ms.maxCaps,
        disable_reasoning: ms.disableReasoning,
        extra_instructions: $("metaExtraPromptInput").value.trim(),
        temperature: ms.temperature,
        max_tokens: ms.maxTokens,
        sample_max_side: ms.sampleMaxSide,
        caption_max_chars: ms.captionMaxChars,
        trigger_threshold: ms.triggerThreshold,
        output_language: ms.outputLang,
        title_max_chars: ms.titleMaxChars,
        description_sentences: ms.descSentences,
        usage_hint_sentences: ms.usageSentences,
        custom_prompt_rules: ms.customRules,
        include_val_captions: ms.includeValCaps,
        include_val_images: ms.includeValImgs,
        default_author: ms.defAuthor,
        default_license: ms.defLicense,
        default_recommended_weight: ms.defWeight,
      }),
    });
    const valCount = res.val_images || 0;
    const valCapCount = res.val_caption_count || 0;
    const hasValInput = Boolean(valInputVal);
    const statusParts = [
      `config=${res.config_found ? "✓" : "—"}`,
      `train_captions=${res.caption_count}`,
    ];
    if (valCapCount > 0) statusParts.push(`val_captions=${valCapCount}`);
    if (valCount > 0 || hasValInput) statusParts.push(`val_images=${valCount}`);
    statusParts.push(`samples=${res.sample_count}`);
    statusParts.push(`VLM=${res.used_vlm ? "✓" : "—"}`);
    const statusText = statusParts.join(" · ");
    if (normalizeLoraKey(m.selectedPath) === targetKey) {
      if (res.title) $("metaTitleInput").value = res.title;
      if (res.description) $("metaDescInput").value = res.description;
      if (res.usage_hint) $("metaUsageInput").value = res.usage_hint;
      if (res.trigger_word) $("metaTriggerInput").value = res.trigger_word;
      if (res.resolution) $("metaResInput").value = res.resolution;
      if (res.recommended_weight && !$("metaWeightInput").value.trim()) {
        $("metaWeightInput").value = res.recommended_weight;
      }
      m.pendingExtraKv = res.extra_kv || {};
      $("metaGenStatusBox").textContent = statusText;
      renderMetaExtraKv();
      updateMetaSaveStatus();
    } else {
      if (!m.drafts) m.drafts = {};
      const prevDraft = m.drafts[targetKey] || { fields: {}, pendingExtraKv: {}, stripConfig: false };
      const fields = Object.assign({}, prevDraft.fields || {});
      if (res.title) fields["modelspec.title"] = res.title;
      if (res.description) fields["modelspec.description"] = res.description;
      if (res.usage_hint) fields["modelspec.usage_hint"] = res.usage_hint;
      if (res.trigger_word) fields.trigger_word = res.trigger_word;
      if (res.resolution) fields["modelspec.resolution"] = res.resolution;
      if (res.recommended_weight && !(fields.recommended_weight || "").trim()) {
        fields.recommended_weight = res.recommended_weight;
      }
      m.drafts[targetKey] = {
        fields,
        pendingExtraKv: Object.assign({}, res.extra_kv || {}),
        stripConfig: Boolean(prevDraft.stripConfig),
        genStatus: statusText,
      };
      renderMetaFileList();
    }
    toast(
      valCount > 0
        ? t("meta.toastGeneratedWithVal", { caps: res.caption_count, samps: res.sample_count, val: valCount })
        : t("meta.toastGenerated", { caps: res.caption_count, samps: res.sample_count })
    );
  } catch (err) {
    toast(err.message, "err");
  } finally {
    btn.disabled = false;
    btn.textContent = origText;
  }
}

async function saveLoraMeta() {
  const m = state.metadata;
  if (!m.selectedPath) {
    toast(t("meta.toastSelectFirst"), "err");
    return;
  }
  const stripKeys = ($("metaStripConfigCheck").checked && m.embeddedConfigKeys.length) ? m.embeddedConfigKeys.slice() : [];
  if (stripKeys.length && !confirm(t("meta.confirmStripConfig", { keys: stripKeys.join(", ") }))) return;

  const updates = Object.assign({}, m.pendingExtraKv || {});
  const setIfVal = (key, val) => {
    const v = String(val || "").trim();
    if (v) updates[key] = v;
  };
  setIfVal("modelspec.title", $("metaTitleInput").value);
  setIfVal("trigger_word", $("metaTriggerInput").value);
  setIfVal("recommended_weight", $("metaWeightInput").value);
  setIfVal("modelspec.resolution", $("metaResInput").value);
  setIfVal("modelspec.description", $("metaDescInput").value);
  setIfVal("modelspec.usage_hint", $("metaUsageInput").value);

  const btn = $("metaSaveBtn");
  const origText = btn.textContent;
  btn.disabled = true;
  btn.textContent = t("meta.saving");
  try {
    const res = await api("/api/lora/save-meta", {
      method: "POST",
      body: JSON.stringify({
        lora_path: m.selectedPath,
        updates,
        delete_keys: stripKeys,
      }),
    });
    m.existingMeta = res.metadata || {};
    m.pendingExtraKv = {};
    if (m.drafts) delete m.drafts[normalizeLoraKey(m.selectedPath)];
    m.embeddedConfigKeys = (res.summary && res.summary.embedded_config_keys) || [];
    $("metaStripConfigCheck").checked = false;
    $("metaStripConfigCheck").disabled = m.embeddedConfigKeys.length === 0;
    const badge = $("metaConfigBadge");
    badge.textContent = m.embeddedConfigKeys.join(", ");
    badge.classList.toggle("hidden", m.embeddedConfigKeys.length === 0);
    if (res.summary) {
      const idx = m.items.findIndex((x) => x.path === m.selectedPath);
      if (idx >= 0) m.items[idx] = res.summary;
    }
    saveMetadataList();
    renderMetaFileList();
    renderMetaExtraKv();
    updateMetaSaveStatus();
    toast(t("meta.toastSaved", { name: $("metaCurrentName").textContent }));
  } catch (err) {
    toast(err.message, "err");
  } finally {
    btn.disabled = false;
    btn.textContent = origText;
  }
}

const META_PREFS_STORAGE_KEY = "lora_captioner.meta_prefs";
const META_LIST_STORAGE_KEY = "lora_captioner.meta_items";
const META_DATALIST_MAP = {
  scanPath: "metaScanHistory",
  workspace: "metaWorkspaceHistory",
  dataset: "metaDatasetHistory",
  valDataset: "metaValDatasetHistory",
  samples: "metaSamplesHistory",
};

function normalizeLoraKey(p) {
  return String(p || "").replace(/\\/g, "/").trim().toLowerCase();
}

function saveMetadataList() {
  try {
    localStorage.setItem(META_LIST_STORAGE_KEY, JSON.stringify(state.metadata.items || []));
  } catch (_) {
    // ignore storage errors
  }
}

function loadMetadataList() {
  try {
    const raw = localStorage.getItem(META_LIST_STORAGE_KEY);
    if (!raw) return;
    const arr = JSON.parse(raw);
    if (Array.isArray(arr)) {
      state.metadata.items = arr.filter((x) => x && typeof x.path === "string" && typeof x.name === "string");
    }
  } catch (_) {
    // ignore malformed storage
  }
}

function renderMetaDatalists() {
  const hist = (state.metadata.history || {});
  Object.entries(META_DATALIST_MAP).forEach(([key, dlId]) => {
    const dl = $(dlId);
    if (!dl) return;
    dl.innerHTML = "";
    (hist[key] || []).forEach((val) => {
      const opt = document.createElement("option");
      opt.value = val;
      dl.appendChild(opt);
    });
  });
}

function recordMetaHistory(key, value) {
  const v = String(value || "").trim();
  if (!v) return;
  if (!state.metadata.history) state.metadata.history = {};
  const list = Array.isArray(state.metadata.history[key]) ? state.metadata.history[key] : [];
  const norm = normalizeLoraKey(v);
  state.metadata.history[key] = [v, ...list.filter((x) => normalizeLoraKey(x) !== norm)].slice(0, 10);
  renderMetaDatalists();
  saveMetadataPrefs();
}

const META_DEFAULT_SETTINGS = {
  workspaceRoot: "",
  datasetsRoot: "",
  trainer: "",
  defWeight: "",
  defAuthor: "",
  defLicense: "",
  defStripConfig: false,
  maxCaps: 30,
  maxSamples: 3,
  sampleMaxSide: 768,
  captionMaxChars: 400,
  triggerThreshold: 0.7,
  includeValCaps: false,
  includeValImgs: false,
  outputLang: "en",
  titleMaxChars: 60,
  descSentences: "2-3",
  usageSentences: "1-2",
  temperature: 0.2,
  maxTokens: 1024,
  disableReasoning: false,
  customRules: "",
};

function parseNumOr(val, fallback, minVal = -Infinity, maxVal = Infinity, isInt = false) {
  const n = isInt ? parseInt(val, 10) : parseFloat(val);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(minVal, Math.min(maxVal, n));
}

function readMetaSettingsFromForm() {
  const d = META_DEFAULT_SETTINGS;
  return {
    workspaceRoot: $("metaWorkspaceRootInput").value.trim(),
    datasetsRoot: $("metaDatasetsRootInput").value.trim(),
    trainer: $("metaTrainerInput").value.trim(),
    defWeight: $("metaDefWeightInput").value.trim(),
    defAuthor: $("metaDefAuthorInput").value.trim(),
    defLicense: $("metaDefLicenseInput").value.trim(),
    defStripConfig: $("metaDefStripConfigCheck").checked,
    maxCaps: parseNumOr($("metaMaxCapsInput").value, d.maxCaps, 0, 100000, true),
    maxSamples: parseNumOr($("metaMaxSamplesInput").value, d.maxSamples, 0, 10000, true),
    sampleMaxSide: parseNumOr($("metaSampleMaxSideInput").value, d.sampleMaxSide, 0, 8192, true),
    captionMaxChars: parseNumOr($("metaCaptionMaxCharsInput").value, d.captionMaxChars, 0, 50000, true),
    triggerThreshold: parseNumOr($("metaTriggerThresholdInput").value, d.triggerThreshold, 0, 1, false),
    includeValCaps: $("metaIncludeValCapsCheck").checked,
    includeValImgs: $("metaIncludeValImgsCheck").checked,
    outputLang: $("metaOutputLangSelect").value || d.outputLang,
    titleMaxChars: parseNumOr($("metaTitleMaxCharsInput").value, d.titleMaxChars, 0, 500, true),
    descSentences: $("metaDescSentencesInput").value.trim() || d.descSentences,
    usageSentences: $("metaUsageSentencesInput").value.trim() || d.usageSentences,
    temperature: parseNumOr($("metaTemperatureInput").value, d.temperature, 0, 2, false),
    maxTokens: parseNumOr($("metaMaxTokensInput").value, d.maxTokens, 64, 16384, true),
    disableReasoning: $("metaDisableReasoningCheck").checked,
    customRules: $("metaCustomRulesInput").value,
  };
}

function applyMetaSettingsToForm(s) {
  const cfg = Object.assign({}, META_DEFAULT_SETTINGS, s || {});
  $("metaWorkspaceRootInput").value = cfg.workspaceRoot;
  $("metaDatasetsRootInput").value = cfg.datasetsRoot;
  $("metaTrainerInput").value = cfg.trainer;
  $("metaDefWeightInput").value = cfg.defWeight;
  $("metaDefAuthorInput").value = cfg.defAuthor;
  $("metaDefLicenseInput").value = cfg.defLicense;
  $("metaDefStripConfigCheck").checked = Boolean(cfg.defStripConfig);
  $("metaMaxCapsInput").value = cfg.maxCaps;
  $("metaMaxSamplesInput").value = cfg.maxSamples;
  $("metaSampleMaxSideInput").value = cfg.sampleMaxSide;
  $("metaCaptionMaxCharsInput").value = cfg.captionMaxChars;
  $("metaTriggerThresholdInput").value = cfg.triggerThreshold;
  $("metaIncludeValCapsCheck").checked = Boolean(cfg.includeValCaps);
  $("metaIncludeValImgsCheck").checked = Boolean(cfg.includeValImgs);
  $("metaOutputLangSelect").value = ["en", "zh-CN", "auto"].includes(cfg.outputLang) ? cfg.outputLang : "en";
  $("metaTitleMaxCharsInput").value = cfg.titleMaxChars;
  $("metaDescSentencesInput").value = cfg.descSentences;
  $("metaUsageSentencesInput").value = cfg.usageSentences;
  $("metaTemperatureInput").value = cfg.temperature;
  $("metaMaxTokensInput").value = cfg.maxTokens;
  $("metaDisableReasoningCheck").checked = Boolean(cfg.disableReasoning);
  $("metaCustomRulesInput").value = cfg.customRules;
  updateMetaActiveCfgHint();
}

function updateMetaActiveCfgHint() {
  const el = $("metaActiveCfgHint");
  if (!el) return;
  const ms = readMetaSettingsFromForm();
  const capsLbl = ms.maxCaps === 0 ? "all" : ms.maxCaps;
  const sampsLbl = ms.maxSamples === 0 ? "all" : ms.maxSamples;
  const sideLbl = ms.sampleMaxSide === 0 ? "orig" : `${ms.sampleMaxSide}px`;
  const parts = [
    `caps=${capsLbl}`,
    `samples=${sampsLbl}`,
    sideLbl,
    `T=${ms.temperature}`,
    `tok=${ms.maxTokens}`,
    ms.outputLang,
  ];
  if (ms.includeValCaps) parts.push("val_caps");
  if (ms.includeValImgs) parts.push("val_imgs");
  if (ms.customRules.trim()) parts.push("custom_rules");
  el.textContent = parts.join(" · ");
}

function saveMetadataPrefs() {
  try {
    const curPath = state.metadata.selectedPath;
    if (!state.metadata.perLora) state.metadata.perLora = {};
    if (curPath) {
      state.metadata.perLora[normalizeLoraKey(curPath)] = {
        workspace: $("metaWorkspaceInput").value,
        dataset: $("metaDatasetInput").value,
        valDataset: $("metaValDatasetInput").value,
        samples: $("metaSamplesInput").value,
        extraPrompt: $("metaExtraPromptInput").value,
      };
    }
    const ms = readMetaSettingsFromForm();
    const prefs = {
      scanPath: $("metaScanPathInput").value,
      recursive: $("metaRecursiveCheck").checked,
      workspaceRoot: ms.workspaceRoot,
      datasetsRoot: ms.datasetsRoot,
      workspace: $("metaWorkspaceInput").value,
      dataset: $("metaDatasetInput").value,
      valDataset: $("metaValDatasetInput").value,
      samples: $("metaSamplesInput").value,
      trainer: ms.trainer,
      extraPrompt: $("metaExtraPromptInput").value,
      maxCaps: ms.maxCaps,
      maxSamples: ms.maxSamples,
      disableReasoning: ms.disableReasoning,
      settings: ms,
      selectedPath: curPath || "",
      perLora: state.metadata.perLora || {},
      history: state.metadata.history || {},
      scanRoots: Array.isArray(state.metadata.scanRoots) ? state.metadata.scanRoots : [],
    };
    localStorage.setItem(META_PREFS_STORAGE_KEY, JSON.stringify(prefs));
  } catch (_) {
    // Ignore storage errors (e.g. private browsing restrictions).
  }
}

function loadMetadataPrefs() {
  try {
    const raw = localStorage.getItem(META_PREFS_STORAGE_KEY);
    if (!raw) {
      applyMetaSettingsToForm(META_DEFAULT_SETTINGS);
      return "";
    }
    const prefs = JSON.parse(raw);
    if (!prefs || typeof prefs !== "object") {
      applyMetaSettingsToForm(META_DEFAULT_SETTINGS);
      return "";
    }
    if (typeof prefs.scanPath === "string") $("metaScanPathInput").value = prefs.scanPath;
    if (typeof prefs.recursive === "boolean") $("metaRecursiveCheck").checked = prefs.recursive;
    if (typeof prefs.workspace === "string") $("metaWorkspaceInput").value = prefs.workspace;
    if (typeof prefs.dataset === "string") $("metaDatasetInput").value = prefs.dataset;
    if (typeof prefs.valDataset === "string") $("metaValDatasetInput").value = prefs.valDataset;
    if (typeof prefs.samples === "string") $("metaSamplesInput").value = prefs.samples;
    if (typeof prefs.extraPrompt === "string") $("metaExtraPromptInput").value = prefs.extraPrompt;
    const mergedSettings = Object.assign(
      {},
      META_DEFAULT_SETTINGS,
      {
        workspaceRoot: typeof prefs.workspaceRoot === "string" ? prefs.workspaceRoot : "",
        datasetsRoot: typeof prefs.datasetsRoot === "string" ? prefs.datasetsRoot : "",
        trainer: typeof prefs.trainer === "string" ? prefs.trainer : "",
        maxCaps: prefs.maxCaps !== undefined && prefs.maxCaps !== "" ? parseNumOr(prefs.maxCaps, 30, 0, 100000, true) : 30,
        maxSamples: prefs.maxSamples !== undefined && prefs.maxSamples !== "" ? parseNumOr(prefs.maxSamples, 3, 0, 10000, true) : 3,
        disableReasoning: Boolean(prefs.disableReasoning),
      },
      (prefs.settings && typeof prefs.settings === "object") ? prefs.settings : {}
    );
    applyMetaSettingsToForm(mergedSettings);
    state.metadata.perLora = (prefs.perLora && typeof prefs.perLora === "object") ? prefs.perLora : {};
    state.metadata.history = (prefs.history && typeof prefs.history === "object") ? prefs.history : {};
    state.metadata.scanRoots = Array.isArray(prefs.scanRoots)
      ? prefs.scanRoots.filter((x) => typeof x === "string" && x.trim())
      : [];
    renderMetaDatalists();
    return typeof prefs.selectedPath === "string" ? prefs.selectedPath : "";
  } catch (_) {
    applyMetaSettingsToForm(META_DEFAULT_SETTINGS);
    return "";
  }
}

async function pickFolderInto(inputId, historyKey = "", onSelected = null) {
  try {
    const res = await api("/api/pick-folder", { method: "POST" });
    if (res.folder) {
      $(inputId).value = res.folder;
      if (historyKey) recordMetaHistory(historyKey, res.folder);
      else saveMetadataPrefs();
      if (META_PATH_CHECK_UI.some((x) => x.inputId === inputId)) {
        scheduleMetaPathCheck(true);
      }
      if (typeof onSelected === "function") {
        await onSelected(res.folder);
      }
    }
  } catch (err) {
    toast(err.message, "err");
  }
}

async function runLoraAutoMatch(silentWhenEmpty = false) {
  const m = state.metadata;
  if (!m.selectedPath) {
    if (!silentWhenEmpty) toast(t("meta.toastSelectFirst"), "err");
    return;
  }
  const wsRoot = $("metaWorkspaceRootInput").value.trim();
  const dsRoot = $("metaDatasetsRootInput").value.trim();
  if (!wsRoot && !dsRoot) {
    if (!silentWhenEmpty) toast(t("meta.toastRootsFirst"), "err");
    return;
  }
  try {
    const res = await api("/api/lora/auto-match", {
      method: "POST",
      body: JSON.stringify({
        lora_path: m.selectedPath,
        workspace_root: wsRoot,
        datasets_root: dsRoot,
      }),
    });
    const matched = [];
    if (res.workspace) { $("metaWorkspaceInput").value = res.workspace; matched.push("workspace"); }
    if (res.dataset) { $("metaDatasetInput").value = res.dataset; matched.push("train"); }
    if (res.val_dataset) { $("metaValDatasetInput").value = res.val_dataset; matched.push("val"); }
    if (res.samples_dir) { $("metaSamplesInput").value = res.samples_dir; matched.push("samples"); }
    saveMetadataPrefs();
    scheduleMetaPathCheck(true);
    if (matched.length) toast(t("meta.toastMatched", { fields: matched.join(" / ") }));
    else if (!silentWhenEmpty) toast(t("meta.toastNoMatch"), "err");
  } catch (err) {
    if (!silentWhenEmpty) toast(err.message, "err");
  }
}

function wireMetadataEvents() {
  loadMetadataList();
  const lastSelected = loadMetadataPrefs();
  renderMetaFileList();
  if (lastSelected && state.metadata.items.some((x) => x.path === lastSelected)) {
    inspectLoraFile(lastSelected, { silent: true });
  } else {
    scheduleMetaPathCheck(true);
  }
  META_EDITABLE_FIELD_MAP.forEach(([id]) => {
    const el = $(id);
    if (el) el.addEventListener("input", updateMetaSaveStatus);
  });
  $("metaStripConfigCheck").addEventListener("change", updateMetaSaveStatus);
  META_PATH_CHECK_UI.forEach(({ inputId }) => {
    const el = $(inputId);
    if (!el) return;
    el.addEventListener("input", () => scheduleMetaPathCheck(false));
    el.addEventListener("change", () => scheduleMetaPathCheck(true));
  });
  [
    "metaScanPathInput",
    "metaWorkspaceInput",
    "metaDatasetInput",
    "metaValDatasetInput",
    "metaSamplesInput",
    "metaExtraPromptInput",
  ].forEach((id) => {
    const el = $(id);
    if (el) el.addEventListener("input", saveMetadataPrefs);
  });
  document.querySelectorAll("[data-meta-set-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-meta-set-tab]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const targetId = btn.dataset.metaSetTab;
      ["metaSetPathsPane", "metaSetSamplePane", "metaSetVlmPane"].forEach((pid) => {
        const pane = $(pid);
        if (pane) pane.classList.toggle("hidden", pid !== targetId);
      });
    });
  });
  $("openMetaSettingsBtn").addEventListener("click", () => {
    openModal("metaSettingsModal");
    scheduleMetaPathCheck(true);
  });
  $("saveMetaSettingsBtn").addEventListener("click", () => {
    saveMetadataPrefs();
    updateMetaActiveCfgHint();
    scheduleMetaPathCheck(true);
    toast(t("meta.toastSettingsSaved"));
  });
  $("metaResetSettingsBtn").addEventListener("click", () => {
    if (!confirm(t("meta.confirmResetSettings"))) return;
    applyMetaSettingsToForm(META_DEFAULT_SETTINGS);
    saveMetadataPrefs();
    scheduleMetaPathCheck(true);
    toast(t("meta.toastSettingsReset"));
  });
  $("metaFillDefaultRulesBtn").addEventListener("click", () => {
    if (state.metadata.defaultRules) {
      $("metaCustomRulesInput").value = state.metadata.defaultRules;
    }
  });
  $("metaSearchInput").addEventListener("input", (e) => {
    state.metadata.search = e.target.value;
    renderMetaFileList();
  });
  Object.entries({
    metaScanPathInput: "scanPath",
    metaWorkspaceInput: "workspace",
    metaDatasetInput: "dataset",
    metaValDatasetInput: "valDataset",
    metaSamplesInput: "samples",
  }).forEach(([id, key]) => {
    const el = $(id);
    if (el) el.addEventListener("change", () => recordMetaHistory(key, el.value));
  });
  ["metaRecursiveCheck", "metaDisableReasoningCheck"].forEach((id) => {
    const el = $(id);
    if (el) el.addEventListener("change", saveMetadataPrefs);
  });
  $("metaScanBrowseBtn").addEventListener("click", () => pickFolderInto("metaScanPathInput", "scanPath", () => scanLoraPath()));
  $("metaClearListBtn").addEventListener("click", clearMetaList);
  $("metaWsRootBrowseBtn").addEventListener("click", () => pickFolderInto("metaWorkspaceRootInput"));
  $("metaDsRootBrowseBtn").addEventListener("click", () => pickFolderInto("metaDatasetsRootInput"));
  $("metaWsBrowseBtn").addEventListener("click", () => pickFolderInto("metaWorkspaceInput", "workspace"));
  $("metaDsBrowseBtn").addEventListener("click", () => pickFolderInto("metaDatasetInput", "dataset"));
  $("metaValDsBrowseBtn").addEventListener("click", () => pickFolderInto("metaValDatasetInput", "valDataset"));
  $("metaSamplesBrowseBtn").addEventListener("click", () => pickFolderInto("metaSamplesInput", "samples"));
  $("metaAutoMatchBtn").addEventListener("click", () => runLoraAutoMatch(false));
  $("metaScanBtn").addEventListener("click", () => {
    saveMetadataPrefs();
    scanLoraPath();
  });
  $("metaScanPathInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      saveMetadataPrefs();
      scanLoraPath();
    }
  });
  document.querySelectorAll(".meta-filter-tabs .tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".meta-filter-tabs .tab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.metadata.filter = btn.dataset.metaFilter || "all";
      renderMetaFileList();
    });
  });
  $("metaReloadOneBtn").addEventListener("click", () => {
    if (state.metadata.selectedPath) inspectLoraFile(state.metadata.selectedPath, { discardDraft: true });
  });
  $("metaExtractFactsBtn").addEventListener("click", () => {
    recordMetaHistory("workspace", $("metaWorkspaceInput").value);
    recordMetaHistory("dataset", $("metaDatasetInput").value);
    recordMetaHistory("valDataset", $("metaValDatasetInput").value);
    recordMetaHistory("samples", $("metaSamplesInput").value);
    generateLoraMeta(false);
  });
  $("metaGenerateVlmBtn").addEventListener("click", () => {
    recordMetaHistory("workspace", $("metaWorkspaceInput").value);
    recordMetaHistory("dataset", $("metaDatasetInput").value);
    recordMetaHistory("valDataset", $("metaValDatasetInput").value);
    recordMetaHistory("samples", $("metaSamplesInput").value);
    generateLoraMeta(true);
  });
  $("metaSaveBtn").addEventListener("click", saveLoraMeta);
  $("metaRefreshBtn").addEventListener("click", refreshLoraList);
}

const LAYOUT_WIDTHS_STORAGE_KEY = "lora_captioner.layout_widths";

function loadLayoutWidths() {
  try {
    const raw = localStorage.getItem(LAYOUT_WIDTHS_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return (parsed && typeof parsed === "object") ? parsed : {};
  } catch {
    return {};
  }
}

function saveLayoutWidths(widths) {
  try {
    localStorage.setItem(LAYOUT_WIDTHS_STORAGE_KEY, JSON.stringify(widths || {}));
  } catch {
    // Ignore storage errors.
  }
}

function initPaneResizers() {
  const saved = loadLayoutWidths();
  const minLeft = 180;
  const minRight = 220;
  const minCenter = 260;

  document.querySelectorAll(".workspace").forEach((ws) => {
    const id = ws.id;
    const entry = (saved[id] && typeof saved[id] === "object") ? saved[id] : {};
    if (Number.isFinite(entry.left)) ws.style.setProperty("--left-w", `${Math.max(minLeft, entry.left)}px`);
    if (Number.isFinite(entry.right)) ws.style.setProperty("--right-w", `${Math.max(minRight, entry.right)}px`);

    ws.querySelectorAll(":scope > .pane-resizer").forEach((handle) => {
      const side = handle.dataset.resize; // "left" | "right"
      handle.addEventListener("dblclick", () => {
        ws.style.removeProperty(side === "left" ? "--left-w" : "--right-w");
        const cur = loadLayoutWidths();
        if (cur[id]) {
          delete cur[id][side];
          saveLayoutWidths(cur);
        }
      });

      handle.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        e.preventDefault();
        const rect = ws.getBoundingClientRect();
        const leftEl = ws.querySelector(":scope > .sidebar");
        const rightEl = ws.querySelector(":scope > .editor");
        const startX = e.clientX;
        const startLeft = leftEl ? leftEl.getBoundingClientRect().width : 300;
        const startRight = rightEl ? rightEl.getBoundingClientRect().width : 360;
        let lastW = side === "left" ? startLeft : startRight;

        handle.classList.add("dragging");
        document.body.classList.add("col-resizing");
        handle.setPointerCapture(e.pointerId);

        const onMove = (ev) => {
          const dx = ev.clientX - startX;
          if (side === "left") {
            const maxLeft = Math.max(minLeft, rect.width - startRight - minCenter - 10);
            lastW = Math.round(Math.min(maxLeft, Math.max(minLeft, startLeft + dx)));
            ws.style.setProperty("--left-w", `${lastW}px`);
          } else {
            const maxRight = Math.max(minRight, rect.width - startLeft - minCenter - 10);
            lastW = Math.round(Math.min(maxRight, Math.max(minRight, startRight - dx)));
            ws.style.setProperty("--right-w", `${lastW}px`);
          }
        };

        const onUp = () => {
          handle.classList.remove("dragging");
          document.body.classList.remove("col-resizing");
          handle.removeEventListener("pointermove", onMove);
          handle.removeEventListener("pointerup", onUp);
          handle.removeEventListener("pointercancel", onUp);
          const cur = loadLayoutWidths();
          cur[id] = Object.assign({}, cur[id], { [side]: lastW });
          saveLayoutWidths(cur);
        };

        handle.addEventListener("pointermove", onMove);
        handle.addEventListener("pointerup", onUp);
        handle.addEventListener("pointercancel", onUp);
      });
    });
  });
}

const LAYOUT_HEIGHTS_STORAGE_KEY = "lora_captioner.layout_heights";
const COLLAPSED_ZONES_STORAGE_KEY = "lora_captioner.collapsed_zones";

function loadLayoutHeights() {
  try {
    const raw = localStorage.getItem(LAYOUT_HEIGHTS_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return (parsed && typeof parsed === "object") ? parsed : {};
  } catch {
    return {};
  }
}

function saveLayoutHeights(heights) {
  try {
    localStorage.setItem(LAYOUT_HEIGHTS_STORAGE_KEY, JSON.stringify(heights || {}));
  } catch {
    // Ignore storage errors.
  }
}

function loadCollapsedZones() {
  try {
    const raw = localStorage.getItem(COLLAPSED_ZONES_STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return (parsed && typeof parsed === "object") ? parsed : {};
  } catch {
    return {};
  }
}

function saveCollapsedZones(map) {
  try {
    localStorage.setItem(COLLAPSED_ZONES_STORAGE_KEY, JSON.stringify(map || {}));
  } catch {
    // Ignore storage errors.
  }
}

function syncZoneResizers() {
  const feedbackZone = $("recaptionFeedbackZone");
  const feedbackResizer = $("feedbackZoneResizer");
  if (feedbackZone && feedbackResizer) {
    feedbackResizer.classList.toggle("hidden", feedbackZone.classList.contains("is-collapsed"));
  }
  const curMetaZone = $("curMetaZone");
  const curMetaResizer = $("curMetaResizer");
  const curNoteZone = $("curNoteZone");
  const curCaptionZone = $("curCaptionZone");
  const curNoteResizer = $("curNoteResizer");
  if (curMetaZone && curMetaResizer && curNoteZone && curCaptionZone) {
    const hideMeta = curMetaZone.classList.contains("is-collapsed")
      || (curNoteZone.classList.contains("is-collapsed") && curCaptionZone.classList.contains("is-collapsed"));
    curMetaResizer.classList.toggle("hidden", hideMeta);
  }
  if (curNoteZone && curCaptionZone && curNoteResizer) {
    const hide = curNoteZone.classList.contains("is-collapsed")
      || curCaptionZone.classList.contains("is-collapsed");
    curNoteResizer.classList.toggle("hidden", hide);
  }
}

function updateCollapsibleZoneLabels() {
  document.querySelectorAll(".zone-collapse-btn[data-collapse-target]").forEach((btn) => {
    const target = $(btn.dataset.collapseTarget);
    const collapsed = Boolean(target && target.classList.contains("is-collapsed"));
    const label = t(collapsed ? "layout.expand" : "layout.collapse");
    btn.title = label;
    btn.setAttribute("aria-label", label);
    btn.setAttribute("aria-expanded", String(!collapsed));
  });
  const zhBtn = $("zhToggleBtn");
  if (zhBtn) {
    const label = t(state.zhCollapsed ? "editor.zhShow" : "editor.zhHide");
    zhBtn.title = label;
    zhBtn.setAttribute("aria-label", label);
    zhBtn.setAttribute("aria-expanded", String(!state.zhCollapsed));
  }
}

const ICONS = {
  "chevron-up": '<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m18 15-6-6-6 6"/></svg>',
  "chevron-left": '<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m15 18-6-6 6-6"/></svg>',
  "chevron-right": '<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m9 18 6-6-6-6"/></svg>',
  folder: '<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 20a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 1-1.69-.9L9.6 3.9A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2Z"/></svg>',
  refresh: '<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12a9 9 0 1 1-9-9c2.52 0 4.93 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/></svg>',
  settings: '<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>',
  sliders: '<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="21" x2="14" y1="4" y2="4"/><line x1="10" x2="3" y1="4" y2="4"/><line x1="21" x2="12" y1="12" y2="12"/><line x1="8" x2="3" y1="12" y2="12"/><line x1="21" x2="16" y1="20" y2="20"/><line x1="12" x2="3" y1="20" y2="20"/><line x1="14" x2="14" y1="2" y2="6"/><line x1="8" x2="8" y1="10" y2="14"/><line x1="16" x2="16" y1="18" y2="22"/></svg>',
  undo: '<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 14 4 9l5-5"/><path d="M4 9h10.5a5.5 5.5 0 0 1 0 11H11"/></svg>',
  save: '<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M15.2 3a2 2 0 0 1 1.4.6l3.8 3.8a2 2 0 0 1 .6 1.4V19a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z"/><path d="M17 21v-7a1 1 0 0 0-1-1H8a1 1 0 0 0-1 1v7"/><path d="M7 3v4a1 1 0 0 0 1 1h7"/></svg>',
  trash: '<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/><path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/><line x1="10" x2="10" y1="11" y2="17"/><line x1="14" x2="14" y1="11" y2="17"/></svg>',
  x: '<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 6 6 18"/><path d="m6 6 12 12"/></svg>',
};

function initIcons() {
  document.querySelectorAll("[data-icon]").forEach((el) => {
    const svg = ICONS[el.dataset.icon];
    if (svg) el.innerHTML = svg;
  });
}

function initCollapsibleZones() {
  const saved = loadCollapsedZones();
  if (typeof saved.zhTranslationPanel === "boolean") {
    state.zhCollapsed = saved.zhTranslationPanel;
  }

  document.querySelectorAll(".zone-collapse-btn[data-collapse-target]").forEach((btn) => {
    const targetId = btn.dataset.collapseTarget;
    const target = targetId ? $(targetId) : null;
    if (!target) return;

    if (saved[targetId] === true) {
      target.classList.add("is-collapsed");
    }

    btn.addEventListener("click", () => {
      const collapsed = target.classList.toggle("is-collapsed");
      const cur = loadCollapsedZones();
      cur[targetId] = collapsed;
      saveCollapsedZones(cur);
      updateCollapsibleZoneLabels();
      syncZoneResizers();
    });
  });

  const advDetails = $("curAdvancedFiltersDetails");
  if (advDetails) {
    if (saved.curAdvancedFiltersDetails === true) {
      advDetails.open = false;
    }
    advDetails.addEventListener("toggle", () => {
      const cur = loadCollapsedZones();
      cur.curAdvancedFiltersDetails = !advDetails.open;
      saveCollapsedZones(cur);
    });
  }

  updateCollapsibleZoneLabels();
  syncZoneResizers();
}

function measureZoneMinHeight(el) {
  const style = getComputedStyle(el);
  const pad = (parseFloat(style.paddingTop) || 0) + (parseFloat(style.paddingBottom) || 0);
  const border = (parseFloat(style.borderTopWidth) || 0) + (parseFloat(style.borderBottomWidth) || 0);
  const gap = parseFloat(style.rowGap) || 0;
  const kids = Array.from(el.children).filter((c) => {
    if (c.classList.contains("hidden")) return false;
    return getComputedStyle(c).display !== "none";
  });
  let total = pad + border;
  kids.forEach((c) => {
    if (c.tagName === "TEXTAREA") {
      total += parseFloat(getComputedStyle(c).minHeight) || 56;
    } else if (c.classList.contains("cur-readonly-box")) {
      total += 44;
    } else {
      total += c.getBoundingClientRect().height;
    }
  });
  if (kids.length > 1) total += gap * (kids.length - 1);
  return Math.ceil(total);
}

function computeRowResizerMaxHeight(handle, target, minH) {
  if (handle.classList.contains("zone-bottom-resizer")) {
    return Math.max(minH, Math.round(window.innerHeight * 0.65));
  }
  const pane = handle.closest(".sidebar, .editor");
  if (!pane) return Math.max(minH, Math.round(window.innerHeight * 0.65));

  const paneStyle = getComputedStyle(pane);
  const panePad = (parseFloat(paneStyle.paddingTop) || 0) + (parseFloat(paneStyle.paddingBottom) || 0);
  const paneGap = parseFloat(paneStyle.rowGap) || 0;
  const paneInnerH = pane.clientHeight - panePad;

  // Locate the direct child of `pane` containing `target` (e.g. prepGroupsDetails wraps prepGroupsBox).
  let directOwner = target;
  while (directOwner && directOwner.parentElement && directOwner.parentElement !== pane) {
    directOwner = directOwner.parentElement;
  }

  const siblings = Array.from(pane.children).filter((c) => {
    if (c.classList.contains("hidden")) return false;
    return getComputedStyle(c).display !== "none";
  });

  let reserved = 0;
  siblings.forEach((el) => {
    if (el === directOwner) {
      if (target !== directOwner) {
        // Reserve non-target chrome (summary, padding, border) inside the wrapper.
        const chrome = Math.max(0, el.getBoundingClientRect().height - target.getBoundingClientRect().height);
        reserved += chrome;
      }
      return;
    }
    if (el.classList.contains("is-collapsed") || el.classList.contains("collapsed")) {
      reserved += el.getBoundingClientRect().height;
      return;
    }
    if (el.id === "captionZone" || el.classList.contains("ui-zone-fill")) {
      reserved += Math.max(92, measureZoneMinHeight(el));
      return;
    }
    if (el.classList.contains("thumb-grid") || el.classList.contains("meta-file-list") || el.classList.contains("prep-side-list")) {
      reserved += 120;
      return;
    }
    reserved += el.getBoundingClientRect().height;
  });

  const totalGap = siblings.length > 1 ? paneGap * (siblings.length - 1) : 0;
  return Math.max(minH, Math.floor(paneInnerH - reserved - totalGap));
}

function initRowResizers() {
  const saved = loadLayoutHeights();

  const prepDetails = $("prepGroupsDetails");
  const prepResizer = $("prepGroupsResizer");
  if (prepDetails && prepResizer) {
    const syncPrepResizer = () => prepResizer.classList.toggle("hidden", !prepDetails.open);
    syncPrepResizer();
    prepDetails.addEventListener("toggle", syncPrepResizer);
  }

  document.querySelectorAll(".row-resizer").forEach((handle) => {
    const key = handle.dataset.rowResize;
    const targetId = handle.dataset.rowTarget;
    const dir = handle.dataset.rowDir || "top"; // "top" | "bottom"
    const minH = Math.max(36, parseInt(handle.dataset.rowMin || "48", 10) || 48);
    const target = targetId ? $(targetId) : null;
    if (!key || !target) return;

    const savedH = Number(saved[key]);
    if (Number.isFinite(savedH) && savedH >= minH) {
      target.style.height = `${Math.round(savedH)}px`;
      target.classList.add("is-resized");
    }

    handle.addEventListener("dblclick", () => {
      target.style.removeProperty("height");
      target.classList.remove("is-resized");
      const cur = loadLayoutHeights();
      delete cur[key];
      saveLayoutHeights(cur);
    });

    handle.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      e.preventDefault();
      const startY = e.clientY;
      const startH = target.getBoundingClientRect().height;
      let lastH = Math.round(startH);

      handle.classList.add("dragging");
      document.body.classList.add("row-resizing");
      handle.setPointerCapture(e.pointerId);

      const onMove = (ev) => {
        const dy = ev.clientY - startY;
        const maxH = computeRowResizerMaxHeight(handle, target, minH);
        const raw = dir === "bottom" ? startH - dy : startH + dy;
        lastH = Math.round(Math.min(maxH, Math.max(minH, raw)));
        target.style.height = `${lastH}px`;
        target.classList.add("is-resized");
      };

      const onUp = () => {
        handle.classList.remove("dragging");
        document.body.classList.remove("row-resizing");
        handle.removeEventListener("pointermove", onMove);
        handle.removeEventListener("pointerup", onUp);
        handle.removeEventListener("pointercancel", onUp);
        const cur = loadLayoutHeights();
        cur[key] = lastH;
        saveLayoutHeights(cur);
      };

      handle.addEventListener("pointermove", onMove);
      handle.addEventListener("pointerup", onUp);
      handle.addEventListener("pointercancel", onUp);
    });
  });
}

async function init() {
  i18n.setLang(i18n.getLang());
  initIcons();
  wireEvents();
  curationRunPrefs.bind();
  curationExportPrefs.bind();
  bulkEditPrefs.bind();
  prepPrefs.bind();
  curationRunPrefs.restore();
  curationExportPrefs.restore();
  bulkEditPrefs.restore();
  prepPrefs.restore();
  initPaneResizers();
  initCollapsibleZones();
  initRowResizers();
  setMode(getSavedMode(), { persist: false, load: false });
  try {
    const data = await api("/api/bootstrap");
    state.config = data.config;
    state.presets = data.presets || [];
    state.curation.presets = data.curation_presets || [];
    state.metadata.defaultRules = data.meta_default_rules || "";
    populatePresetSelects();
    populateCurationPresetSelect();
    renderSavedBatchExtrasSelect();
    restoreBatchFormPrefs();
    updateRecentFolders(data.config.recent_folders);
    const wsPrefs = loadWorkspacePrefs();
    if (typeof wsPrefs.triggerWord === "string" && wsPrefs.triggerWord) {
      $("activeTriggerInput").value = wsPrefs.triggerWord;
    }
    if (data.folder) {
      $("folderInput").value = data.folder;
      $("recursiveCheck").checked = Boolean(data.recursive);
      await openFolder(data.folder, {
        silent: true,
        useCachePreview: true,
        useDatasetIfReady: true,
      });
    } else if (typeof wsPrefs.folder === "string" && wsPrefs.folder.trim()) {
      $("folderInput").value = wsPrefs.folder;
      $("recursiveCheck").checked = Boolean(wsPrefs.recursive);
      await openFolder(wsPrefs.folder, { silent: true });
    }
    if (data.job) {
      showJobBanner(data.job, "caption");
      if (data.job.status === "running") startJobPolling();
    }
    if (data.curation_job && data.curation_job.status === "running") {
      showJobBanner(data.curation_job, "curation");
      startCurationJobPolling();
    }
    if (data.prep_job && data.prep_job.status === "running") {
      showJobBanner(data.prep_job, "prep");
      startPrepJobPolling();
    }
    if (data.prep_face_job && data.prep_face_job.status === "running") {
      showJobBanner(data.prep_face_job, "prep_face");
      startPrepFaceJobPolling();
    }
    if (data.prep_export_job && data.prep_export_job.status === "running") {
      showJobBanner(data.prep_export_job, "prep_export");
      startPrepExportJobPolling();
    }
    if (data.prep_move_job && data.prep_move_job.status === "running") {
      showJobBanner(data.prep_move_job, "prep_move");
      startPrepMoveJobPolling();
    }
    if (state.folder) {
      void syncRecaptionQueueOnce({ silentFinished: true });
    }
  } catch (err) {
    toast(t("err.initFailed", { msg: err.message }), "err");
  }
}

// ---------------- Preprocessing / Dedupe Workbench ----------------

function prepBadgeInfo(item) {
  if (!item) return { cls: "", label: "" };
  if (item.error || item.status === "error") return { cls: "skip", label: t("prep.badgeError") };
  if (item.status === "face_filtered") {
    if (item.face_flag === "no_face") return { cls: "face-bad", label: t("prep.badgeNoFace") };
    if (item.face_flag === "multi_face") return { cls: "face-bad", label: t("prep.badgeMultiFace", { n: item.significant_face_count || item.face_count || 2 }) };
    if (item.face_flag === "low_sim") return { cls: "face-bad", label: t("prep.badgeLowSim", { sim: (item.face_sim ?? 0).toFixed(2) }) };
    if (item.face_flag === "small_face") return { cls: "face-bad", label: t("prep.badgeSmallFace") };
    if (item.face_flag === "high_yaw") return { cls: "face-bad", label: t("prep.badgeHighYaw") };
  }
  if (item.status === "keep") return { cls: "keep", label: t("prep.badgeKeep") };
  if (item.status === "dup") {
    if (item.dup_kind === "exact") return { cls: "dup_exact", label: t("prep.badgeDupExact") };
    return { cls: "dup_near", label: t("prep.badgeDupNear", { d: item.hamming_to_keep || 0 }) };
  }
  if (item.status === "sampled_out") return { cls: "skip", label: t("prep.badgeSampledOut") };
  if (item.status === "excluded_dir") return { cls: "skip", label: t("prep.badgeExcluded") };
  if (item.status === "manual_skip") return { cls: "skip", label: t("prep.badgeSkip") };
  return { cls: "", label: item.status || "" };
}

function prepClusterKindLabel(kind) {
  if (kind === "exact") return t("prep.clusterKindExact");
  if (kind === "near") return t("prep.clusterKindNear");
  return t("prep.clusterKindMixed");
}

function applyPrepSnapshot(snap) {
  const p = state.prep;
  p.loaded = true;
  p.scanned = Boolean(snap.scanned);
  p.items = snap.items || [];
  p.groups = snap.groups || [];
  p.clusters = snap.clusters || [];
  p.counts = snap.counts || {};
  p.defaultExportDir = snap.default_export_dir || "";
  p.defaultDupesDir = snap.default_dupes_dir || "";
  p.faceRefPaths = Array.isArray(snap.face_ref_paths) ? snap.face_ref_paths : [];
  if (snap.face_backend) p.faceBackend = snap.face_backend;
  if (snap.scan_options) {
    p.scanOptions = snap.scan_options;
    $("prepDhashThreshold").value = snap.scan_options.dhash_threshold ?? 6;
    $("prepExactOnlyCheck").checked = Boolean(snap.scan_options.exact_only);
  }
  if (snap.sample_options) {
    p.sampleOptions = snap.sample_options;
    p.excludedDirs = Array.isArray(snap.sample_options.excluded_dirs) ? [...snap.sample_options.excluded_dirs] : [];
    p.dirQuotas = (snap.sample_options.dir_quotas && typeof snap.sample_options.dir_quotas === "object")
      ? { ...snap.sample_options.dir_quotas }
      : {};
    $("prepTargetTotal").value = snap.sample_options.target_total ?? 0;
    $("prepDefaultCap").value = snap.sample_options.default_dir_cap ?? 0;
    $("prepLandscapeRatio").value = snap.sample_options.landscape_ratio_pct ?? 0;
    $("prepDropBlurPct").value = snap.sample_options.drop_blur_pct ?? 0;
    $("prepStrategySelect").value = snap.sample_options.strategy || "fps";
    $("prepDropNoFaceCheck").checked = Boolean(snap.sample_options.drop_no_face);
    $("prepDropMultiFaceCheck").checked = Boolean(snap.sample_options.drop_multi_face);
    $("prepMinFaceSim").value = snap.sample_options.min_face_sim ?? 0;
    $("prepMinFaceAreaPct").value = snap.sample_options.min_face_area_pct ?? 0;
    $("prepMaxAbsYaw").value = snap.sample_options.max_abs_yaw ?? 0;
  }
  const snapFolder = normalizeFolderCmp(snap.folder || state.folder || "");
  const folderChanged = Boolean(snapFolder) && snapFolder !== p.defaultsFolder;
  if (folderChanged) {
    p.defaultsFolder = snapFolder;
    p.lastExportDir = "";
    $("prepExportDirInput").value = p.defaultExportDir;
    $("prepMoveDupesDirInput").value = p.defaultDupesDir;
    const expBox = $("prepExportResult");
    if (expBox) { expBox.textContent = ""; expBox.classList.add("hidden"); }
    const jumpRow = $("prepExportJumpRow");
    if (jumpRow) jumpRow.classList.add("hidden");
    const mvBox = $("prepMoveDupesResult");
    if (mvBox) { mvBox.textContent = ""; mvBox.classList.add("hidden"); }
  } else {
    if (!$("prepExportDirInput").value.trim() && p.defaultExportDir) {
      $("prepExportDirInput").value = p.defaultExportDir;
    }
    if (!$("prepMoveDupesDirInput").value.trim() && p.defaultDupesDir) {
      $("prepMoveDupesDirInput").value = p.defaultDupesDir;
    }
  }
  if (p.filter === "clusters") {
    if (!p.selectedClusterId || !p.clusters.some((c) => c.cluster_id === p.selectedClusterId)) {
      p.selectedClusterId = p.clusters[0] ? p.clusters[0].cluster_id : "";
      p.selectedPath = "";
    } else if (p.selectedPath) {
      const activeCluster = p.clusters.find((c) => c.cluster_id === p.selectedClusterId);
      if (!activeCluster || !activeCluster.members.some((m) => m.rel_path === p.selectedPath)) {
        p.selectedPath = "";
      }
    }
  } else if (p.selectedPath) {
    const sourceItems = p.scanned ? p.items : (state.items || []);
    if (!sourceItems.some((it) => it.rel_path === p.selectedPath)) {
      p.selectedPath = "";
    }
  }
  renderPrepAll();
  if (snap.job && snap.job.status === "running" && !state.prepJobTimer) {
    showJobBanner(snap.job, "prep");
    startPrepJobPolling();
  }
  if (snap.face_job && snap.face_job.status === "running" && !state.prepFaceJobTimer) {
    showJobBanner(snap.face_job, "prep_face");
    startPrepFaceJobPolling();
  }
  if (snap.face_install_job && snap.face_install_job.status === "running" && !state.prepFaceInstallTimer) {
    showJobBanner(snap.face_install_job, "prep_face_install");
    startPrepFaceInstallPolling();
  }
  if (snap.export_job && snap.export_job.status === "running" && !state.prepExportJobTimer) {
    showJobBanner(snap.export_job, "prep_export");
    startPrepExportJobPolling();
  }
  if (snap.move_job && snap.move_job.status === "running" && !state.prepMoveJobTimer) {
    showJobBanner(snap.move_job, "prep_move");
    startPrepMoveJobPolling();
  }
}

async function loadPrepState() {
  if (!state.folder) return;
  const reqSeq = state.folderLoadSeq;
  const reqFolder = normalizeFolderCmp(state.folder);
  try {
    const snap = await api("/api/prep/state");
    if (reqSeq !== state.folderLoadSeq || reqFolder !== normalizeFolderCmp(state.folder)) return;
    applyPrepSnapshot(snap);
  } catch (err) {
    if (reqSeq === state.folderLoadSeq && reqFolder === normalizeFolderCmp(state.folder)) {
      toast(err.message, "err");
    }
  }
}

function renderPrepAll() {
  const p = state.prep;
  const c = p.counts || {};
  const loadedItems = Array.isArray(state.items) ? state.items : [];
  $("prepCountClusters").textContent = c.clusters || 0;
  $("prepCountKeep").textContent = c.keep || 0;
  $("prepCountDup").textContent = c.dup_total || 0;
  $("prepCountFace").textContent = c.face_filtered || 0;
  $("prepCountAll").textContent = p.scanned ? (c.total || 0) : loadedItems.length;
  renderPrepFacePluginStatus();
  if (!p.scanned) {
    $("prepSummaryStrip").textContent = loadedItems.length
      ? t("prep.loadedNotScannedSummary", { n: loadedItems.length })
      : t("prep.emptySummary");
  } else {
    $("prepSummaryStrip").textContent = t("prep.summaryLine", {
      total: c.total || 0,
      keep: c.keep || 0,
      p: c.portrait || 0,
      l: c.landscape || 0,
      dup: c.dup_total || 0,
      ex: c.dup_exact || 0,
      nr: c.dup_near || 0,
      clusters: c.clusters || 0,
    });
  }
  renderPrepGroups();
  renderPrepSideList();
  renderPrepStage();
}

function renderPrepGroups() {
  const box = $("prepGroupsBox");
  box.innerHTML = "";
  if (!state.prep.groups.length) {
    const hint = document.createElement("div");
    hint.className = "empty-hint";
    hint.style.padding = "10px 6px";
    hint.textContent = t("prep.groupsEmpty");
    box.appendChild(hint);
    return;
  }
  state.prep.groups.forEach((g) => {
    const row = document.createElement("div");
    const isExcl = state.prep.excludedDirs.includes(g.group_dir);
    row.className = `prep-group-row${isExcl ? " excluded" : ""}`;

    const chk = document.createElement("input");
    chk.type = "checkbox";
    chk.checked = isExcl;
    chk.title = t("prep.groupExcludeTitle");
    chk.addEventListener("change", () => {
      if (chk.checked) {
        if (!state.prep.excludedDirs.includes(g.group_dir)) state.prep.excludedDirs.push(g.group_dir);
      } else {
        state.prep.excludedDirs = state.prep.excludedDirs.filter((d) => d !== g.group_dir);
      }
      row.classList.toggle("excluded", chk.checked);
    });

    const name = document.createElement("span");
    name.className = "prep-group-name";
    name.textContent = g.group_dir;
    name.title = g.group_dir;

    const meta = document.createElement("span");
    meta.className = "prep-group-meta";
    meta.textContent = `${g.keep}/${g.unique}`;

    const qInput = document.createElement("input");
    qInput.type = "number";
    qInput.min = "0";
    qInput.step = "1";
    qInput.className = "prep-group-quota";
    qInput.title = t("prep.groupQuotaTitle");
    qInput.value = String(state.prep.dirQuotas[g.group_dir] ?? 0);
    qInput.addEventListener("change", () => {
      const val = Math.max(0, parseInt(qInput.value, 10) || 0);
      if (val > 0) state.prep.dirQuotas[g.group_dir] = val;
      else delete state.prep.dirQuotas[g.group_dir];
    });

    row.append(chk, name, meta, qInput);
    box.appendChild(row);
  });
}

function getPrepFilteredItems() {
  const p = state.prep;
  const q = (p.search || "").trim().toLowerCase();
  if (!p.scanned) {
    if (p.filter !== "all") return [];
    const loadedItems = Array.isArray(state.items) ? state.items : [];
    return q
      ? loadedItems.filter((it) => (it.rel_path || "").toLowerCase().includes(q))
      : loadedItems;
  }
  return p.items.filter((it) => {
    if (p.filter === "keep" && it.status !== "keep") return false;
    if (p.filter === "dup" && it.status !== "dup") return false;
    if (p.filter === "face" && it.status !== "face_filtered") return false;
    if (q && !it.rel_path.toLowerCase().includes(q)) return false;
    return true;
  });
}

function getPrepNavList() {
  const p = state.prep;
  if (p.filter === "clusters") {
    const cl = p.clusters.find((c) => c.cluster_id === p.selectedClusterId);
    return cl && Array.isArray(cl.members) ? cl.members : [];
  }
  return getPrepFilteredItems();
}

function stepPrepImage(delta) {
  const p = state.prep;
  if (!p.selectedPath) return;
  if (!p.scanned && p.filter !== "all") return;
  const navList = getPrepNavList();
  if (!navList.length) return;
  const idx = navList.findIndex((x) => x.rel_path === p.selectedPath);
  if (idx < 0) return;
  const next = navList[idx + delta];
  if (!next) return;
  p.selectedPath = next.rel_path;
  if (p.filter !== "clusters") renderPrepSideList();
  renderPrepStage();
}

function renderPrepSideList() {
  const list = $("prepSideList");
  list.innerHTML = "";
  const p = state.prep;
  const q = (p.search || "").trim().toLowerCase();

  if (!p.scanned && p.filter !== "all") {
    const hint = document.createElement("div");
    hint.className = "empty-hint";
    hint.textContent = t("prep.emptyHint");
    list.appendChild(hint);
    return;
  }

  if (p.filter === "clusters") {
    const clusters = p.clusters.filter((cl) => {
      if (!q) return true;
      return cl.cluster_id.toLowerCase().includes(q)
        || cl.members.some((m) => m.rel_path.toLowerCase().includes(q));
    });
    if (!clusters.length) {
      const hint = document.createElement("div");
      hint.className = "empty-hint";
      hint.textContent = q ? t("prep.noMatch") : t("prep.noClusters");
      list.appendChild(hint);
      return;
    }
    clusters.forEach((cl) => {
      const el = document.createElement("div");
      el.className = `prep-cluster-item${cl.cluster_id === p.selectedClusterId ? " active" : ""}`;
      const left = document.createElement("div");
      left.className = "prep-cluster-left";
      const thumb = document.createElement("img");
      thumb.className = "prep-cluster-thumb";
      const primary = cl.members[0];
      thumb.loading = "lazy";
      thumb.decoding = "async";
      if (primary) thumb.src = `/api/thumb?path=${encodeURIComponent(primary.rel_path)}`;
      const info = document.createElement("div");
      info.className = "prep-cluster-info";
      const title = document.createElement("div");
      title.className = "prep-cluster-title";
      title.textContent = `${cl.cluster_id} · ${prepClusterKindLabel(cl.kind)}`;
      const sub = document.createElement("div");
      sub.className = "prep-cluster-sub";
      sub.textContent = t("prep.clusterMeta", { count: cl.count, keep: cl.keep_count });
      info.append(title, sub);
      left.append(thumb, info);
      el.appendChild(left);
      el.addEventListener("click", () => {
        p.selectedClusterId = cl.cluster_id;
        p.selectedPath = "";
        renderPrepSideList();
        renderPrepStage();
      });
      list.appendChild(el);
    });
    return;
  }

  const filtered = getPrepFilteredItems();

  if (!filtered.length) {
    const hint = document.createElement("div");
    hint.className = "empty-hint";
    hint.textContent = (!p.scanned && !(state.items && state.items.length))
      ? t("prep.emptyHint")
      : t("prep.noMatch");
    list.appendChild(hint);
    return;
  }

  const limit = Math.min(filtered.length, 400);
  for (let i = 0; i < limit; i++) {
    const it = filtered[i];
    const card = document.createElement("div");
    card.className = `thumb-card${it.rel_path === p.selectedPath ? " active" : ""}`;
    const media = document.createElement("div");
    media.className = "thumb-media";
    const img = document.createElement("img");
    img.loading = "lazy";
    img.decoding = "async";
    img.src = `/api/thumb?path=${encodeURIComponent(it.rel_path)}`;
    img.alt = it.name;
    media.appendChild(img);
    if (p.scanned) {
      const tag = document.createElement("span");
      const bi = prepBadgeInfo(it);
      const tagCls = bi.cls === "dup_exact" ? "dup-exact" : (bi.cls === "dup_near" ? "dup" : bi.cls);
      tag.className = `prep-thumb-tag ${tagCls}`;
      tag.textContent = bi.label;
      media.appendChild(tag);
    }
    const footer = document.createElement("div");
    footer.className = "thumb-footer";
    const cap = document.createElement("span");
    cap.className = "thumb-name";
    cap.textContent = it.name;
    cap.title = it.rel_path;
    footer.appendChild(cap);
    card.append(media, footer);
    card.addEventListener("click", () => {
      p.selectedPath = it.rel_path;
      renderPrepSideList();
      renderPrepStage();
    });
    list.appendChild(card);
  }
}

function renderPrepStage() {
  const p = state.prep;
  const emptyEl = $("prepEmptyStage");
  const clusterEl = $("prepClusterView");
  const singleEl = $("prepSingleView");
  const keepBtn = $("prepKeepBtn");
  const skipBtn = $("prepSkipBtn");
  const faceRefBtn = $("prepFaceRefBtn");
  const promoteBtn = $("prepPromoteBtn");
  const clearBtn = $("prepClearBtn");
  const backClusterBtn = $("prepBackClusterBtn");
  const prevBtn = $("prepPrevBtn");
  const navIndexEl = $("prepNavIndex");
  const nextBtn = $("prepNextBtn");

  emptyEl.classList.add("hidden");
  clusterEl.classList.add("hidden");
  singleEl.classList.add("hidden");
  keepBtn.classList.add("hidden");
  skipBtn.classList.add("hidden");
  faceRefBtn.classList.add("hidden");
  promoteBtn.classList.add("hidden");
  clearBtn.classList.add("hidden");
  backClusterBtn.classList.add("hidden");
  prevBtn.classList.add("hidden");
  navIndexEl.classList.add("hidden");
  nextBtn.classList.add("hidden");

  if (!p.scanned) {
    const loadedItems = Array.isArray(state.items) ? state.items : [];
    const rawItem = p.filter === "all" && p.selectedPath
      ? loadedItems.find((x) => x.rel_path === p.selectedPath)
      : null;
    if (!rawItem) {
      $("prepStageTitle").textContent = t("prep.stageIdle");
      $("prepStageMeta").textContent = "";
      emptyEl.classList.remove("hidden");
      return;
    }
    $("prepStageTitle").textContent = rawItem.rel_path;
    $("prepStageMeta").textContent = rawItem.width && rawItem.height ? `${rawItem.width}×${rawItem.height}` : "";
    const prepImg = $("prepPreviewImg");
    const nextSrc = `/api/image?path=${encodeURIComponent(rawItem.rel_path)}`;
    if (prepImg.dataset.loadedPath !== rawItem.rel_path || prepImg.dataset.loadedFolder !== (state.folder || "")) {
      prepImg.classList.remove("zoomed");
      singleEl.scrollLeft = 0;
      singleEl.scrollTop = 0;
      prepImg.dataset.loadedFolder = state.folder || "";
      prepImg.dataset.loadedPath = rawItem.rel_path;
      prepImg.onload = () => {
        if (!state.prep.scanned && prepImg.dataset.loadedPath === rawItem.rel_path && (!rawItem.width || !rawItem.height) && prepImg.naturalWidth > 0) {
          rawItem.width = prepImg.naturalWidth;
          rawItem.height = prepImg.naturalHeight;
          $("prepStageMeta").textContent = `${rawItem.width}×${rawItem.height}`;
        }
      };
      prepImg.src = nextSrc;
    }
    singleEl.classList.remove("hidden");
    const navList = getPrepFilteredItems();
    if (navList.length > 0) {
      const idx = navList.findIndex((x) => x.rel_path === rawItem.rel_path);
      prevBtn.disabled = idx <= 0;
      nextBtn.disabled = idx < 0 || idx >= navList.length - 1;
      prevBtn.classList.remove("hidden");
      nextBtn.classList.remove("hidden");
      if (idx >= 0) {
        navIndexEl.textContent = `${idx + 1} / ${navList.length}`;
        navIndexEl.classList.remove("hidden");
      }
    }
    return;
  }

  const showSinglePreview = (it, navList, clusterLabel = "") => {
    const mb = (it.size_bytes / (1024 * 1024)).toFixed(2);
    let faceMeta = "";
    if (it.face_scanned) {
      const simStr = it.face_sim !== null && it.face_sim !== undefined
        ? t("prep.faceSim", { sim: Number(it.face_sim).toFixed(2) })
        : "";
      const poseStr = it.face_est_angle ? ` · ${it.face_est_angle}` : "";
      const frameStr = it.face_est_framing ? `/${it.face_est_framing}` : "";
      faceMeta = `${t("prep.faceMeta", { count: it.face_count, sim: simStr })}${poseStr}${frameStr}`;
    }
    const prefix = clusterLabel ? `${clusterLabel} · ` : "";
    $("prepStageTitle").textContent = it.rel_path;
    $("prepStageMeta").textContent = `${prefix}${it.width}×${it.height} · ${mb}MB · ${t("prep.sharpMeta", { sharp: it.sharpness })}${faceMeta} · ${prepBadgeInfo(it).label}`;
    const prepImg = $("prepPreviewImg");
    const nextSrc = `/api/image?path=${encodeURIComponent(it.rel_path)}`;
    if (prepImg.dataset.loadedPath !== it.rel_path || prepImg.dataset.loadedFolder !== (state.folder || "")) {
      prepImg.classList.remove("zoomed");
      singleEl.scrollLeft = 0;
      singleEl.scrollTop = 0;
      prepImg.dataset.loadedFolder = state.folder || "";
      prepImg.dataset.loadedPath = it.rel_path;
      prepImg.src = nextSrc;
    }
    singleEl.classList.remove("hidden");
    keepBtn.classList.remove("hidden");
    skipBtn.classList.remove("hidden");
    if (it.face_scanned && it.face_count > 0) {
      faceRefBtn.textContent = it.is_face_ref ? t("prep.faceRemoveRef") : t("prep.faceSetRef");
      faceRefBtn.classList.remove("hidden");
    }
    if (it.cluster_id && !it.is_cluster_primary) promoteBtn.classList.remove("hidden");
    if (it.manual_override) clearBtn.classList.remove("hidden");

    if (Array.isArray(navList) && navList.length > 0) {
      const idx = navList.findIndex((x) => x.rel_path === it.rel_path);
      prevBtn.disabled = idx <= 0;
      nextBtn.disabled = idx < 0 || idx >= navList.length - 1;
      prevBtn.classList.remove("hidden");
      nextBtn.classList.remove("hidden");
      if (idx >= 0) {
        navIndexEl.textContent = `${idx + 1} / ${navList.length}`;
        navIndexEl.classList.remove("hidden");
      }
    }
  };

  if (p.filter === "clusters") {
    const cl = p.clusters.find((c) => c.cluster_id === p.selectedClusterId);
    if (!cl) {
      $("prepStageTitle").textContent = t("prep.noClusters");
      $("prepStageMeta").textContent = "";
      emptyEl.classList.remove("hidden");
      return;
    }
    if (p.selectedPath) {
      const member = cl.members.find((m) => m.rel_path === p.selectedPath);
      if (member) {
        backClusterBtn.classList.remove("hidden");
        showSinglePreview(member, cl.members, cl.cluster_id);
        return;
      }
      p.selectedPath = "";
    }
    $("prepStageTitle").textContent = t("prep.clusterTitle", {
      id: cl.cluster_id,
      kind: prepClusterKindLabel(cl.kind),
    });
    $("prepStageMeta").textContent = t("prep.clusterMeta", { count: cl.count, keep: cl.keep_count });
    clusterEl.innerHTML = "";
    cl.members.forEach((m) => {
      const card = document.createElement("div");
      const stateCls = m.status === "keep" ? "is-keep" : (m.status === "dup" ? "is-dup" : "");
      card.className = `prep-member-card ${stateCls}`;

      const wrap = document.createElement("div");
      wrap.className = "prep-member-img-wrap";
      const img = document.createElement("img");
      img.loading = "lazy";
      img.decoding = "async";
      img.src = `/api/thumb?path=${encodeURIComponent(m.rel_path)}`;
      img.alt = m.name;
      wrap.appendChild(img);
      const badge = document.createElement("span");
      const bi = prepBadgeInfo(m);
      badge.className = `prep-member-badge ${bi.cls}`;
      badge.textContent = bi.label;
      wrap.appendChild(badge);
      wrap.addEventListener("click", () => {
        p.selectedClusterId = cl.cluster_id;
        p.selectedPath = m.rel_path;
        renderPrepStage();
      });

      const meta = document.createElement("div");
      meta.className = "prep-member-meta";
      const name = document.createElement("div");
      name.className = "prep-member-name";
      name.textContent = m.rel_path;
      name.title = m.rel_path;
      const dims = document.createElement("div");
      dims.className = "muted mono";
      const mb = (m.size_bytes / (1024 * 1024)).toFixed(2);
      dims.textContent = `${m.width}×${m.height} · ${mb}MB · ${t("prep.sharpMeta", { sharp: m.sharpness })}`;
      const actions = document.createElement("div");
      actions.className = "prep-member-actions";
      if (!m.is_cluster_primary) {
        const prom = document.createElement("button");
        prom.className = "btn btn-primary btn-sm";
        prom.textContent = t("prep.promote");
        prom.addEventListener("click", () => sendPrepDecision([m.rel_path], "promote"));
        actions.appendChild(prom);
      }
      const toggle = document.createElement("button");
      toggle.className = "btn btn-ghost btn-sm";
      if (m.status === "keep") {
        toggle.textContent = t("prep.markSkip");
        toggle.addEventListener("click", () => sendPrepDecision([m.rel_path], "skip"));
      } else {
        toggle.textContent = t("prep.markKeep");
        toggle.addEventListener("click", () => sendPrepDecision([m.rel_path], "keep"));
      }
      actions.appendChild(toggle);
      meta.append(name, dims, actions);
      card.append(wrap, meta);
      clusterEl.appendChild(card);
    });
    clusterEl.classList.remove("hidden");
    return;
  }

  const it = p.items.find((x) => x.rel_path === p.selectedPath);
  if (!it) {
    $("prepStageTitle").textContent = t("viewer.noneSelected");
    $("prepStageMeta").textContent = "";
    emptyEl.classList.remove("hidden");
    return;
  }
  showSinglePreview(it, getPrepFilteredItems());
}

async function startPrepScan() {
  if (!state.folder) {
    toast(t("prep.openFolderFirst"), "err");
    return;
  }
  try {
    const job = await api("/api/prep/scan", {
      method: "POST",
      body: JSON.stringify({
        folder: state.folder,
        recursive: $("recursiveCheck").checked,
        dhash_threshold: Math.max(0, Math.min(20, parseInt($("prepDhashThreshold").value, 10) || 6)),
        exact_only: $("prepExactOnlyCheck").checked,
      }),
    });
    showJobBanner(job, "prep");
    startPrepJobPolling();
  } catch (err) {
    toast(err.message, "err");
  }
}

function startPrepJobPolling() {
  if (state.prepJobTimer) clearInterval(state.prepJobTimer);
  state.activeJobKind = "prep";
  state.prepJobTimer = setInterval(async () => {
    try {
      const { job } = await api("/api/prep/job");
      showJobBanner(job, "prep");
      if (!job) {
        clearInterval(state.prepJobTimer);
        state.prepJobTimer = null;
        return;
      }
      if (job.status !== "running") {
        clearInterval(state.prepJobTimer);
        state.prepJobTimer = null;
        await loadPrepState();
        if (job.status === "done") {
          const c = state.prep.counts || {};
          toast(t("prep.toastScanDone", {
            keep: c.keep || 0,
            total: c.total || 0,
            clusters: c.clusters || 0,
            dup: c.dup_total || 0,
          }));
        } else {
          toast(t("prep.toastScanStatus", { status: t(`job.status.${job.status}`) }), job.status === "error" ? "err" : "ok");
        }
      }
    } catch {
      // ignore transient errors
    }
  }, 1000);
}

async function applyPrepSampling() {
  if (!state.folder) {
    toast(t("prep.openFolderFirst"), "err");
    return;
  }
  try {
    const snap = await api("/api/prep/sample", {
      method: "POST",
      body: JSON.stringify({
        target_total: Math.max(0, parseInt($("prepTargetTotal").value, 10) || 0),
        default_dir_cap: Math.max(0, parseInt($("prepDefaultCap").value, 10) || 0),
        landscape_ratio_pct: Math.max(0, Math.min(100, parseFloat($("prepLandscapeRatio").value) || 0)),
        drop_blur_pct: Math.max(0, Math.min(80, parseFloat($("prepDropBlurPct").value) || 0)),
        strategy: $("prepStrategySelect").value || "fps",
        excluded_dirs: state.prep.excludedDirs,
        dir_quotas: state.prep.dirQuotas,
        drop_no_face: $("prepDropNoFaceCheck").checked,
        drop_multi_face: $("prepDropMultiFaceCheck").checked,
        min_face_sim: Math.max(0, Math.min(1, parseFloat($("prepMinFaceSim").value) || 0)),
        min_face_area_pct: Math.max(0, Math.min(100, parseFloat($("prepMinFaceAreaPct").value) || 0)),
        max_abs_yaw: Math.max(0, Math.min(180, parseFloat($("prepMaxAbsYaw").value) || 0)),
      }),
    });
    applyPrepSnapshot(snap);
    toast(t("prep.toastSampled", { keep: (snap.counts && snap.counts.keep) || 0 }));
  } catch (err) {
    toast(err.message, "err");
  }
}

async function sendPrepDecision(relPaths, action) {
  if (!relPaths || !relPaths.length) return;
  try {
    const snap = await api("/api/prep/decision", {
      method: "POST",
      body: JSON.stringify({ rel_paths: relPaths, action }),
    });
    applyPrepSnapshot(snap);
    flashAutosaveBadge("prepSaveStatusBadge");
  } catch (err) {
    toast(err.message, "err");
  }
}

async function runPrepExport(overwrite = false) {
  if (!state.folder) {
    toast(t("prep.openFolderFirst"), "err");
    return;
  }
  const outDir = $("prepExportDirInput").value.trim() || state.prep.defaultExportDir;
  const append = ($("prepOnConflictSelect") && $("prepOnConflictSelect").value === "append");
  const exportBtn = $("prepExportBtn");
  try {
    const res = await api("/api/prep/export/start", {
      method: "POST",
      body: JSON.stringify({
        output_dir: outDir,
        mode: $("prepExportModeSelect").value || "resize",
        max_side: Math.max(0, parseInt($("prepMaxSideInput").value, 10) || 0),
        jpeg_quality: Math.max(60, Math.min(100, parseInt($("prepQualityInput").value, 10) || 95)),
        naming: $("prepNamingSelect").value || "group_seq",
        write_manifest: $("prepWriteManifestCheck").checked,
        overwrite,
        append,
      }),
    });
    if (res.status === "conflict") {
      if (window.confirm(t("prep.confirmOverwrite", { count: res.existing_count || 0 }))) {
        await runPrepExport(true);
      }
      return;
    }
    if (exportBtn) exportBtn.disabled = true;
    state.activeJobKind = "prep_export";
    showJobBanner(res, "prep_export");
    startPrepExportJobPolling();
  } catch (err) {
    if (exportBtn) exportBtn.disabled = false;
    toast(err.message, "err");
  }
}

function startPrepExportJobPolling() {
  if (state.prepExportJobTimer) clearInterval(state.prepExportJobTimer);
  const exportBtn = $("prepExportBtn");
  if (exportBtn) exportBtn.disabled = true;
  state.activeJobKind = "prep_export";
  state.prepExportJobTimer = setInterval(async () => {
    try {
      const { job, result } = await api("/api/prep/export/job");
      showJobBanner(job, "prep_export");
      if (!job) {
        clearInterval(state.prepExportJobTimer);
        state.prepExportJobTimer = null;
        if (exportBtn) exportBtn.disabled = false;
        return;
      }
      if (job.status !== "running") {
        clearInterval(state.prepExportJobTimer);
        state.prepExportJobTimer = null;
        if (exportBtn) exportBtn.disabled = false;
        if (result && (job.status === "done" || job.status === "cancelled")) {
          const mb = ((result.total_bytes || 0) / (1024 * 1024)).toFixed(1);
          state.prep.lastExportDir = result.output_dir || "";
          const box = $("prepExportResult");
          box.textContent = t(
            result.append ? "prep.exportResultTextAppend" : "prep.exportResultText",
            { n: result.exported_count || 0, mb, dir: state.prep.lastExportDir }
          );
          box.classList.remove("hidden");
          if ((result.exported_count || 0) > 0) $("prepExportJumpRow").classList.remove("hidden");
          if (job.status === "done") {
            toast(t(
              result.append ? "prep.toastExportedAppend" : "prep.toastExported",
              { n: result.exported_count || 0, mb }
            ));
          } else {
            toast(t("prep.toastExportStatus", { status: t(`job.status.${job.status}`) }));
          }
        } else {
          toast(t("prep.toastExportStatus", { status: t(`job.status.${job.status}`) }), job.status === "error" ? "err" : "ok");
        }
      }
    } catch {
      // ignore transient errors
    }
  }, 500);
}

function renderPrepFacePluginStatus() {
  const badge = $("prepFacePluginBadge");
  const hint = $("prepFaceHintText");
  const btn = $("prepRunFaceScanBtn");
  const installRow = $("prepFaceInstallRow");
  const installBtn = $("prepInstallFaceBtn");
  const refInfo = $("prepFaceRefInfo");
  const fb = state.prep.faceBackend;
  if (!badge) return;
  if (!fb) {
    badge.className = "prep-plugin-badge muted";
    badge.textContent = t("prep.faceNotChecked");
    hint.textContent = t("prep.faceNote");
    btn.disabled = false;
    if (installRow) installRow.classList.add("hidden");
    const refs = state.prep.faceRefPaths || [];
    refInfo.textContent = refs.length
      ? t("prep.faceRefManualInfo", { n: refs.length })
      : t("prep.faceRefAutoInfo");
    return;
  }
  if (fb.available) {
    const prov = (fb.providers || []).some((x) => x.includes("CUDA")) ? "CUDA"
      : ((fb.providers || []).some((x) => x.includes("Dml")) ? "DML" : "CPU");
    badge.className = "prep-plugin-badge ok";
    badge.textContent = t("prep.faceReady", { prov });
    hint.textContent = t("prep.faceNote");
    btn.disabled = false;
    if (installRow) installRow.classList.add("hidden");
  } else {
    badge.className = "prep-plugin-badge missing";
    badge.textContent = t("prep.faceMissing");
    hint.textContent = fb.message || t("prep.faceNote");
    btn.disabled = true;
    if (installRow) installRow.classList.remove("hidden");
    if (installBtn && !state.prepFaceInstallTimer) {
      installBtn.disabled = false;
      installBtn.textContent = t("prep.faceInstallBtn");
    }
  }
  const refs = state.prep.faceRefPaths || [];
  refInfo.textContent = refs.length
    ? t("prep.faceRefManualInfo", { n: refs.length })
    : t("prep.faceRefAutoInfo");
}

async function startPrepFaceInstall() {
  const fb = state.prep.faceBackend;
  const pkgs = (fb && Array.isArray(fb.install_packages) && fb.install_packages.length)
    ? fb.install_packages.join(", ")
    : "insightface";
  const py = (fb && fb.python_executable) || "python";
  if (!window.confirm(t("prep.confirmInstallFace", { pkgs, py }))) return;

  const installBtn = $("prepInstallFaceBtn");
  const statusEl = $("prepFaceInstallStatus");
  if (installBtn) {
    installBtn.disabled = true;
    installBtn.textContent = t("prep.faceInstalling");
  }
  if (statusEl) {
    statusEl.textContent = t("prep.faceInstalling");
    statusEl.classList.remove("hidden");
  }
  try {
    const res = await api("/api/prep/face/install", { method: "POST" });
    if (res && res.already_installed && res.face_backend) {
      state.prep.faceBackend = res.face_backend;
      if (statusEl) statusEl.classList.add("hidden");
      renderPrepFacePluginStatus();
      toast(t("prep.toastFaceInstalled"));
      return;
    }
    if (res && res.job_id) {
      state.activeJobKind = "prep_face_install";
      showJobBanner(res, "prep_face_install");
    }
    startPrepFaceInstallPolling();
  } catch (err) {
    if (installBtn) {
      installBtn.disabled = false;
      installBtn.textContent = t("prep.faceInstallBtn");
    }
    if (statusEl) {
      statusEl.textContent = err.message;
      statusEl.classList.remove("hidden");
    }
    toast(t("prep.toastFaceInstallFailed", { err: err.message }), "err");
  }
}

function startPrepFaceInstallPolling() {
  if (state.prepFaceInstallTimer) clearInterval(state.prepFaceInstallTimer);
  const installBtn = $("prepInstallFaceBtn");
  const statusEl = $("prepFaceInstallStatus");
  if (installBtn) {
    installBtn.disabled = true;
    installBtn.textContent = t("prep.faceInstalling");
  }
  if (statusEl) statusEl.classList.remove("hidden");
  state.activeJobKind = "prep_face_install";

  state.prepFaceInstallTimer = setInterval(async () => {
    try {
      const { job, face_backend } = await api("/api/prep/face/install-job");
      if (face_backend) state.prep.faceBackend = face_backend;
      showJobBanner(job, "prep_face_install");
      if (!job) {
        clearInterval(state.prepFaceInstallTimer);
        state.prepFaceInstallTimer = null;
        renderPrepFacePluginStatus();
        return;
      }
      if (job.status === "running") {
        if (statusEl && job.current) statusEl.textContent = job.current;
        return;
      }
      clearInterval(state.prepFaceInstallTimer);
      state.prepFaceInstallTimer = null;
      if (job.status === "done") {
        if (statusEl) statusEl.classList.add("hidden");
        renderPrepFacePluginStatus();
        toast(t("prep.toastFaceInstalled"));
      } else {
        const err = job.last_error || job.current || "error";
        if (statusEl) {
          statusEl.textContent = err;
          statusEl.classList.remove("hidden");
        }
        renderPrepFacePluginStatus();
        toast(t("prep.toastFaceInstallFailed", { err: err.slice(0, 120) }), "err");
      }
    } catch {
      // ignore transient errors
    }
  }, 1000);
}

async function checkPrepFaceStatus() {
  const badge = $("prepFacePluginBadge");
  if (badge) {
    badge.className = "prep-plugin-badge muted";
    badge.textContent = t("prep.faceChecking");
  }
  try {
    const fb = await api("/api/prep/face/status");
    state.prep.faceBackend = fb;
    renderPrepFacePluginStatus();
    return fb;
  } catch (err) {
    toast(err.message, "err");
    renderPrepFacePluginStatus();
    return null;
  }
}

async function startPrepFaceScan() {
  if (!state.folder) {
    toast(t("prep.openFolderFirst"), "err");
    return;
  }
  if (!state.prep.faceBackend) {
    const fb = await checkPrepFaceStatus();
    if (!fb || !fb.available) return;
  } else if (!state.prep.faceBackend.available) {
    renderPrepFacePluginStatus();
    return;
  }
  try {
    const job = await api("/api/prep/face/scan", {
      method: "POST",
      body: JSON.stringify({
        min_det_score: Math.max(0.1, Math.min(0.99, parseFloat($("prepMinDetScore").value) || 0.5)),
        only_unscanned: $("prepFaceOnlyUnscannedCheck").checked,
        drop_no_face: $("prepDropNoFaceCheck").checked,
        drop_multi_face: $("prepDropMultiFaceCheck").checked,
        min_face_sim: Math.max(0, Math.min(1, parseFloat($("prepMinFaceSim").value) || 0)),
        min_face_area_pct: Math.max(0, Math.min(100, parseFloat($("prepMinFaceAreaPct").value) || 0)),
        max_abs_yaw: Math.max(0, Math.min(180, parseFloat($("prepMaxAbsYaw").value) || 0)),
      }),
    });
    showJobBanner(job, "prep_face");
    startPrepFaceJobPolling();
  } catch (err) {
    toast(err.message, "err");
  }
}

function startPrepFaceJobPolling() {
  if (state.prepFaceJobTimer) clearInterval(state.prepFaceJobTimer);
  state.activeJobKind = "prep_face";
  state.prepFaceJobTimer = setInterval(async () => {
    try {
      const { job } = await api("/api/prep/face/job");
      showJobBanner(job, "prep_face");
      if (!job) {
        clearInterval(state.prepFaceJobTimer);
        state.prepFaceJobTimer = null;
        return;
      }
      if (job.status !== "running") {
        clearInterval(state.prepFaceJobTimer);
        state.prepFaceJobTimer = null;
        await loadPrepState();
        if (job.status === "done") {
          const c = state.prep.counts || {};
          toast(t("prep.toastFaceDone", { scanned: c.face_scanned || 0, keep: c.keep || 0 }));
        } else {
          toast(t("prep.toastScanStatus", { status: t(`job.status.${job.status}`) }), job.status === "error" ? "err" : "ok");
        }
      }
    } catch {
      // ignore transient errors
    }
  }, 1000);
}

async function updatePrepFaceReference(relPaths, mode) {
  try {
    const snap = await api("/api/prep/face/reference", {
      method: "POST",
      body: JSON.stringify({ rel_paths: relPaths, mode }),
    });
    applyPrepSnapshot(snap);
    toast(t("prep.toastFaceRefUpdated"));
  } catch (err) {
    toast(err.message, "err");
  }
}

async function runPrepMoveDupes() {
  if (!state.prep.scanned) {
    toast(t("prep.emptySummary"), "err");
    return;
  }
  const exactOnly = $("prepMoveExactOnlyCheck").checked;
  const count = state.prep.items.filter(
    (it) => !it.error && it.status === "dup" && it.manual_override !== "keep" && (!exactOnly || it.dup_kind === "exact")
  ).length;
  if (count <= 0) {
    toast(t("prep.moveDupesNone"), "err");
    return;
  }
  const moveTo = $("prepMoveDupesDirInput").value.trim() || state.prep.defaultDupesDir;
  if (!moveTo) return;
  if (!window.confirm(t("prep.confirmMoveDupes", { n: count, dir: moveTo }))) return;
  const moveBtn = $("prepMoveDupesBtn");
  try {
    const job = await api("/api/prep/move-dupes/start", {
      method: "POST",
      body: JSON.stringify({
        move_to: moveTo,
        exact_only: exactOnly,
        include_sidecar: $("prepMoveSidecarCheck").checked,
        write_report: true,
      }),
    });
    if (moveBtn) moveBtn.disabled = true;
    state.activeJobKind = "prep_move";
    showJobBanner(job, "prep_move");
    startPrepMoveJobPolling();
  } catch (err) {
    if (moveBtn) moveBtn.disabled = false;
    toast(err.message, "err");
  }
}

function startPrepMoveJobPolling() {
  if (state.prepMoveJobTimer) clearInterval(state.prepMoveJobTimer);
  const moveBtn = $("prepMoveDupesBtn");
  if (moveBtn) moveBtn.disabled = true;
  state.activeJobKind = "prep_move";
  state.prepMoveJobTimer = setInterval(async () => {
    try {
      const { job, result } = await api("/api/prep/move-dupes/job");
      showJobBanner(job, "prep_move");
      if (!job) {
        clearInterval(state.prepMoveJobTimer);
        state.prepMoveJobTimer = null;
        if (moveBtn) moveBtn.disabled = false;
        return;
      }
      if (job.status !== "running") {
        clearInterval(state.prepMoveJobTimer);
        state.prepMoveJobTimer = null;
        if (moveBtn) moveBtn.disabled = false;
        await loadPrepState();
        if (result && (job.status === "done" || job.status === "cancelled")) {
          const box = $("prepMoveDupesResult");
          box.textContent = t("prep.moveDupesResultText", {
            n: result.moved_count || 0,
            ex: result.exact_count || 0,
            nr: result.near_count || 0,
            sc: result.sidecar_count || 0,
            dir: result.move_to || "",
          });
          box.classList.remove("hidden");
          if (job.status === "done") {
            toast(t("prep.toastMoveDupesDone", { n: result.moved_count || 0 }));
          } else {
            toast(t("prep.toastMoveDupesStatus", { status: t(`job.status.${job.status}`) }));
          }
        } else {
          toast(t("prep.toastMoveDupesStatus", { status: t(`job.status.${job.status}`) }), job.status === "error" ? "err" : "ok");
        }
      }
    } catch {
      // ignore transient errors
    }
  }, 500);
}

function wirePrepEvents() {
  $("modePrepBtn").addEventListener("click", () => setMode("prep"));
  initImagePanZoom($("prepSingleView"), $("prepPreviewImg"));
  $("prepRunScanBtn").addEventListener("click", startPrepScan);
  $("prepFacePluginBadge").addEventListener("click", () => checkPrepFaceStatus());
  $("prepFacePluginBadge").addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      checkPrepFaceStatus();
    }
  });
  $("prepRunFaceScanBtn").addEventListener("click", startPrepFaceScan);
  $("prepInstallFaceBtn").addEventListener("click", startPrepFaceInstall);
  $("prepClearFaceRefBtn").addEventListener("click", () => updatePrepFaceReference([], "clear"));
  $("prepApplySampleBtn").addEventListener("click", applyPrepSampling);
  $("prepExportBtn").addEventListener("click", () => runPrepExport(false));
  $("prepMoveDupesBtn").addEventListener("click", runPrepMoveDupes);
  $("prepPickMoveDupesDirBtn").addEventListener("click", async () => {
    try {
      const res = await api("/api/pick-folder", { method: "POST" });
      if (res && res.folder) $("prepMoveDupesDirInput").value = res.folder;
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("prepPickExportDirBtn").addEventListener("click", async () => {
    try {
      const res = await api("/api/pick-folder", { method: "POST" });
      if (res && res.folder) $("prepExportDirInput").value = res.folder;
    } catch (err) {
      toast(err.message, "err");
    }
  });

  $("prepOpenForCurationBtn").addEventListener("click", async () => {
    const dir = state.prep.lastExportDir;
    if (!dir) return;
    $("recursiveCheck").checked = $("prepNamingSelect").value === "preserve";
    await openFolder(dir);
    setMode("curation");
  });
  $("prepOpenForCaptionBtn").addEventListener("click", async () => {
    const dir = state.prep.lastExportDir;
    if (!dir) return;
    $("recursiveCheck").checked = $("prepNamingSelect").value === "preserve";
    await openFolder(dir);
    setMode("caption");
  });

  document.querySelectorAll("[data-prep-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-prep-filter]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.prep.filter = btn.dataset.prepFilter;
      if (state.prep.filter === "clusters") state.prep.selectedPath = "";
      renderPrepSideList();
      renderPrepStage();
    });
  });

  $("prepBackClusterBtn").addEventListener("click", () => {
    state.prep.selectedPath = "";
    renderPrepStage();
  });
  $("prepPrevBtn").addEventListener("click", () => stepPrepImage(-1));
  $("prepNextBtn").addEventListener("click", () => stepPrepImage(1));

  $("prepSearchInput").addEventListener("input", (e) => {
    state.prep.search = e.target.value;
    renderPrepSideList();
  });

  $("prepKeepBtn").addEventListener("click", () => {
    if (state.prep.selectedPath) sendPrepDecision([state.prep.selectedPath], "keep");
  });
  $("prepSkipBtn").addEventListener("click", () => {
    if (state.prep.selectedPath) sendPrepDecision([state.prep.selectedPath], "skip");
  });
  $("prepPromoteBtn").addEventListener("click", () => {
    if (state.prep.selectedPath) sendPrepDecision([state.prep.selectedPath], "promote");
  });
  $("prepClearBtn").addEventListener("click", () => {
    if (state.prep.selectedPath) sendPrepDecision([state.prep.selectedPath], "clear");
  });
  $("prepFaceRefBtn").addEventListener("click", () => {
    const rel = state.prep.selectedPath;
    if (!rel) return;
    const isRef = state.prep.faceRefPaths.includes(rel);
    updatePrepFaceReference([rel], isRef ? "remove" : "add");
  });
}

init();
