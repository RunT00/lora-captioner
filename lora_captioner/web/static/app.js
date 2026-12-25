const state = {
  config: null,
  presets: [],
  folder: "",
  recursive: false,
  items: [],
  filtered: [],
  selectedPath: null,
  filter: "all",
  search: "",
  dirty: false,
  jobTimer: null,
  seenUpdatesCount: 0,
};

const $ = (id) => document.getElementById(id);

function toast(message, type = "ok") {
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = message;
  $("toastContainer").appendChild(el);
  setTimeout(() => el.remove(), type === "err" ? 5000 : 2600);
}

async function api(url, options = {}) {
  const opts = { ...options };
  opts.headers = { "Content-Type": "application/json", ...(options.headers || {}) };
  const resp = await fetch(url, opts);
  let data = null;
  try {
    data = await resp.json();
  } catch {
    data = null;
  }
  if (!resp.ok) {
    throw new Error((data && data.detail) || `请求失败 (HTTP ${resp.status})`);
  }
  return data;
}

function getPresetById(id) {
  return state.presets.find((p) => p.id === id) || state.presets[0] || null;
}

function populatePresetSelects() {
  const selects = [$("quickPresetSelect"), $("batchPresetSelect"), $("cfgDefaultPreset")];
  selects.forEach((sel) => {
    sel.innerHTML = "";
    state.presets.forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.name;
      sel.appendChild(opt);
    });
  });
  const defId = (state.config && state.config.default_preset) || (state.presets[0] && state.presets[0].id);
  if (defId) {
    selects.forEach((sel) => { sel.value = defId; });
    syncBatchPresetFields();
  }
}

function syncBatchPresetFields() {
  const preset = getPresetById($("batchPresetSelect").value);
  if (!preset) return;
  $("batchPresetDesc").textContent = preset.description || "";
  $("batchSystemPrompt").value = preset.system_prompt || "";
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

  state.filtered = state.items.filter((item) => {
    if (state.filter !== "all" && item.status !== state.filter) return false;
    if (!q) return true;
    return (
      item.rel_path.toLowerCase().includes(q) ||
      (item.caption || "").toLowerCase().includes(q)
    );
  });
}

function renderThumbGrid() {
  computeFiltered();
  const grid = $("thumbGrid");
  grid.innerHTML = "";
  if (!state.filtered.length) {
    grid.innerHTML = `<div class="empty-hint">${state.items.length ? "当前筛选无匹配图片" : "打开一个文件夹开始浏览与打标"}</div>`;
    updateNavIndicator();
    return;
  }

  const frag = document.createDocumentFragment();
  state.filtered.forEach((item) => {
    const card = document.createElement("div");
    card.className = `thumb-card${item.rel_path === state.selectedPath ? " active" : ""}`;
    card.dataset.path = item.rel_path;

    const media = document.createElement("div");
    media.className = "thumb-media";
    const img = document.createElement("img");
    img.loading = "lazy";
    img.src = `/api/thumb?path=${encodeURIComponent(item.rel_path)}`;
    img.alt = item.name;
    media.appendChild(img);

    const footer = document.createElement("div");
    footer.className = "thumb-footer";
    const name = document.createElement("span");
    name.className = "thumb-name";
    name.textContent = item.name;
    name.title = item.rel_path;
    const dot = document.createElement("span");
    dot.className = `status-dot ${item.status}`;
    dot.title = item.issue_labels.length ? item.issue_labels.join("、") : (item.status === "ok" ? "正常" : "未标注");

    footer.append(name, dot);
    card.append(media, footer);
    card.addEventListener("click", () => selectImage(item.rel_path));
    frag.appendChild(card);
  });
  grid.appendChild(frag);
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

function selectImage(relPath, skipDirtyCheck = false) {
  if (!skipDirtyCheck && state.dirty && relPath !== state.selectedPath) {
    if (!confirm("当前标注有未保存修改，确定切换吗？")) return;
  }
  const item = state.items.find((x) => x.rel_path === relPath);
  if (!item) return;
  state.selectedPath = relPath;
  state.dirty = false;

  document.querySelectorAll(".thumb-card").forEach((el) => {
    el.classList.toggle("active", el.dataset.path === relPath);
  });

  $("currentFileName").textContent = item.name;
  $("currentFileMeta").textContent = `${item.width || "?"}×${item.height || "?"}  ·  ${item.rel_path}`;
  const img = $("previewImg");
  img.classList.remove("hidden", "zoomed");
  img.src = `/api/image?path=${encodeURIComponent(item.rel_path)}`;
  const stageHint = $("imageStage").querySelector(".empty-hint");
  if (stageHint) stageHint.classList.add("hidden");

  $("captionTextarea").value = item.caption || "";
  updateCharCount();
  renderIssueBadges(item.issue_labels || []);
  updateNavIndicator();

  const activeCard = document.querySelector(`.thumb-card[data-path="${CSS.escape(relPath)}"]`);
  if (activeCard) activeCard.scrollIntoView({ block: "nearest" });
}

function renderIssueBadges(labels) {
  const box = $("issueBadges");
  box.innerHTML = "";
  labels.forEach((lbl) => {
    const span = document.createElement("span");
    span.className = "issue-pill";
    span.textContent = lbl;
    box.appendChild(span);
  });
}

function updateCharCount() {
  const len = $("captionTextarea").value.length;
  $("charCount").textContent = `${len} chars${state.dirty ? " *" : ""}`;
}

function replaceItemInState(updated) {
  const idx = state.items.findIndex((x) => x.rel_path === updated.rel_path);
  if (idx >= 0) {
    state.items[idx] = updated;
  }
  renderThumbGrid();
  if (state.selectedPath === updated.rel_path) {
    $("captionTextarea").value = updated.caption || "";
    state.dirty = false;
    updateCharCount();
    renderIssueBadges(updated.issue_labels || []);
  }
}

async function openFolder(folderPath) {
  const target = (folderPath ?? $("folderInput").value).trim();
  if (!target) {
    toast("请输入文件夹路径", "err");
    return;
  }
  try {
    const data = await api("/api/folder/open", {
      method: "POST",
      body: JSON.stringify({
        folder: target,
        recursive: $("recursiveCheck").checked,
        trigger_word: $("activeTriggerInput").value.trim(),
      }),
    });
    state.folder = data.folder;
    state.recursive = data.recursive;
    state.items = data.items || [];
    state.selectedPath = null;
    state.dirty = false;
    $("folderInput").value = data.folder;
    updateRecentFolders(data.recent_folders);
    renderThumbGrid();
    if (state.filtered.length) {
      selectImage(state.filtered[0].rel_path, true);
    } else {
      $("previewImg").classList.add("hidden");
      $("currentFileName").textContent = "未选择图片";
      $("currentFileMeta").textContent = "";
      $("captionTextarea").value = "";
      updateCharCount();
    }
    toast(`已打开 ${data.total} 张图片`);
  } catch (err) {
    toast(err.message, "err");
  }
}

async function refreshDataset() {
  if (!state.folder) return;
  try {
    const tw = encodeURIComponent($("activeTriggerInput").value.trim());
    const data = await api(`/api/dataset?trigger_word=${tw}`);
    state.items = data.items || [];
    renderThumbGrid();
    const sel = getSelectedItem();
    if (sel && !state.dirty) {
      $("captionTextarea").value = sel.caption || "";
      renderIssueBadges(sel.issue_labels || []);
      updateCharCount();
    }
  } catch (err) {
    toast(err.message, "err");
  }
}

async function saveCurrent(advance = false) {
  const item = getSelectedItem();
  if (!item) return;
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
    toast(`已保存 ${item.name}`);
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

async function recaptionCurrent() {
  const item = getSelectedItem();
  if (!item) return;
  const btn = $("recaptionOneBtn");
  btn.disabled = true;
  btn.textContent = "正在调用 VLM...";
  try {
    const data = await api("/api/caption/one", {
      method: "POST",
      body: JSON.stringify({
        rel_path: item.rel_path,
        preset_id: $("quickPresetSelect").value,
        trigger_word: $("activeTriggerInput").value.trim(),
        trigger_mode: (state.config && state.config.trigger_mode) || "prefix",
        trigger_separator: (state.config && state.config.trigger_separator) || ", ",
      }),
    });
    replaceItemInState(data.item);
    toast(`已重打 ${item.name} (${data.result.elapsed_sec}s)`);
  } catch (err) {
    toast(err.message, "err");
  } finally {
    btn.disabled = false;
    btn.textContent = "VLM 重打当前图";
  }
}

function showJobBanner(job) {
  const banner = $("jobBanner");
  if (!job) {
    banner.classList.add("hidden");
    return;
  }
  banner.classList.remove("hidden");
  const badge = $("jobStatusBadge");
  badge.className = `badge ${job.status === "running" ? "" : job.status}`;
  badge.textContent = {
    running: "运行中",
    done: "已完成",
    cancelled: "已停止",
    error: "出错",
  }[job.status] || job.status;

  const pct = job.total > 0 ? Math.round((job.completed / job.total) * 100) : 0;
  $("jobProgressBar").style.width = `${pct}%`;
  $("jobProgressText").textContent = `${job.completed} / ${job.total} (${pct}%)`;
  $("jobStatsText").textContent = `成功 ${job.done} · 跳过 ${job.skipped} · 失败 ${job.failed} · ${job.elapsed_sec}s`;
  $("jobCurrentFile").textContent = job.last_error || job.current || "";
  $("cancelJobBtn").classList.toggle("hidden", job.status !== "running");
}

function startJobPolling() {
  if (state.jobTimer) clearInterval(state.jobTimer);
  state.seenUpdatesCount = 0;
  state.jobTimer = setInterval(async () => {
    try {
      const { job } = await api("/api/jobs/current");
      showJobBanner(job);
      if (!job) {
        clearInterval(state.jobTimer);
        state.jobTimer = null;
        return;
      }
      if (job.recent_updates && job.recent_updates.length > 0 && job.status === "running") {
        await refreshDataset();
      }
      if (job.status !== "running") {
        clearInterval(state.jobTimer);
        state.jobTimer = null;
        await refreshDataset();
        toast(
          job.status === "done"
            ? `批量完成：成功 ${job.done}，跳过 ${job.skipped}，失败 ${job.failed}`
            : `批量任务状态：${job.status}`,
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
    toast("请先打开图片文件夹", "err");
    return;
  }
  const onlyMissing = $("batchOnlyMissingCheck").checked;
  const onlyPaths = onlyMissing
    ? state.items.filter((x) => x.status !== "ok").map((x) => x.rel_path)
    : null;
  if (onlyPaths && onlyPaths.length === 0) {
    toast("当前没有未标或异常的图片");
    return;
  }
  const preset = getPresetById($("batchPresetSelect").value);
  const sysText = $("batchSystemPrompt").value.trim();
  const payload = {
    preset_id: $("batchPresetSelect").value,
    trigger_word: $("batchTriggerInput").value.trim(),
    trigger_mode: $("batchTriggerMode").value,
    trigger_separator: (state.config && state.config.trigger_separator) || ", ",
    system_prompt: preset && sysText !== preset.system_prompt ? sysText : null,
    extra_instructions: $("batchExtraInput").value.trim(),
    overwrite: $("batchOverwriteCheck").checked,
    concurrency: parseInt($("batchConcurrency").value, 10) || 1,
    only_rel_paths: onlyPaths,
  };
  $("activeTriggerInput").value = payload.trigger_word;
  try {
    const job = await api("/api/jobs/start", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    closeModal("batchModal");
    showJobBanner(job);
    startJobPolling();
  } catch (err) {
    toast(err.message, "err");
  }
}

function loadSettingsIntoForm() {
  const c = state.config || {};
  $("cfgApiUrl").value = c.api_url || "";
  $("cfgApiKey").value = "";
  $("cfgApiKey").placeholder = c.has_api_key ? "已保存（留空保留原 Key，填 EMPTY 清除）" : "EMPTY";
  $("cfgModel").value = c.model || "";
  $("cfgMaxSide").value = c.max_image_side ?? 1024;
  $("cfgConcurrency").value = c.concurrency ?? 1;
  $("cfgTemperature").value = c.temperature ?? 0.2;
  $("cfgMaxTokens").value = c.max_tokens ?? 2048;
  $("cfgTimeout").value = c.timeout_sec ?? 120;
  if (c.default_preset) $("cfgDefaultPreset").value = c.default_preset;
}

async function saveSettings() {
  try {
    const payload = {
      api_url: $("cfgApiUrl").value.trim(),
      model: $("cfgModel").value.trim(),
      default_preset: $("cfgDefaultPreset").value,
      max_image_side: parseInt($("cfgMaxSide").value, 10) || 0,
      concurrency: parseInt($("cfgConcurrency").value, 10) || 1,
      temperature: parseFloat($("cfgTemperature").value),
      max_tokens: parseInt($("cfgMaxTokens").value, 10) || 2048,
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
    $("quickPresetSelect").value = updated.default_preset;
    $("batchPresetSelect").value = updated.default_preset;
    $("batchConcurrency").value = updated.concurrency;
    syncBatchPresetFields();
    closeModal("settingsModal");
    toast("设置已保存");
  } catch (err) {
    toast(err.message, "err");
  }
}

async function fetchModels() {
  const btn = $("fetchModelsBtn");
  btn.disabled = true;
  btn.textContent = "探测中";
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
    toast(`探测到 ${models.length} 个模型`);
  } catch (err) {
    toast(err.message, "err");
  } finally {
    btn.disabled = false;
    btn.textContent = "探测";
  }
}

async function runQcCheck() {
  if (!state.folder) {
    toast("请先打开文件夹", "err");
    return;
  }
  try {
    const tw = encodeURIComponent($("activeTriggerInput").value.trim());
    const report = await api(`/api/qc?trigger_word=${tw}`);
    $("qcSummaryText").textContent = `共 ${report.total_images} 张 · 已标 ${report.captioned} · 问题 ${report.issue_count}`;
    const list = $("qcList");
    list.innerHTML = "";
    if (!report.items.length) {
      list.innerHTML = `<div class="empty-hint">未发现问题，全部标注干净！</div>`;
      return;
    }
    report.items.forEach((it) => {
      const div = document.createElement("div");
      div.className = "qc-item";
      const pathSpan = document.createElement("span");
      pathSpan.className = "mono";
      pathSpan.textContent = it.rel_path;
      const issueSpan = document.createElement("span");
      issueSpan.className = "issue-pill";
      issueSpan.textContent = it.issue_labels.join("、");
      div.append(pathSpan, issueSpan);
      div.addEventListener("click", () => {
        closeModal("toolsModal");
        selectImage(it.rel_path);
      });
      list.appendChild(div);
    });
  } catch (err) {
    toast(err.message, "err");
  }
}

async function runBulkEdit(dryRun) {
  if (!state.folder) {
    toast("请先打开文件夹", "err");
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
    summary.textContent = `${dryRun ? "预览" : "已写入"}：扫描 ${res.scanned}，将修改/已修改 ${res.changed_count} 条`;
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
      toast(`批量修改完成，共更新 ${res.changed_count} 个文件`);
    }
  } catch (err) {
    toast(err.message, "err");
  }
}

function openModal(id) { $(id).classList.remove("hidden"); }
function closeModal(id) { $(id).classList.add("hidden"); }

function wireEvents() {
  $("openFolderBtn").addEventListener("click", () => openFolder());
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

  $("searchInput").addEventListener("input", (e) => {
    state.search = e.target.value;
    renderThumbGrid();
  });

  $("prevBtn").addEventListener("click", () => stepImage(-1));
  $("nextBtn").addEventListener("click", () => stepImage(1));
  $("previewImg").addEventListener("click", () => $("previewImg").classList.toggle("zoomed"));

  $("captionTextarea").addEventListener("input", () => {
    state.dirty = true;
    updateCharCount();
  });

  $("insertTriggerBtn").addEventListener("click", () => {
    const tw = $("activeTriggerInput").value.trim();
    if (!tw) { toast("请先填入 Trigger Word", "err"); return; }
    const sep = (state.config && state.config.trigger_separator) || ", ";
    const cur = $("captionTextarea").value.trim();
    if (!cur.toLowerCase().includes(tw.toLowerCase())) {
      $("captionTextarea").value = cur ? `${tw}${sep}${cur}` : tw;
      state.dirty = true;
      updateCharCount();
    }
  });

  $("activeTriggerInput").addEventListener("change", () => refreshDataset());

  $("revertBtn").addEventListener("click", () => {
    const item = getSelectedItem();
    if (!item) return;
    $("captionTextarea").value = item.caption || "";
    state.dirty = false;
    updateCharCount();
  });
  $("saveBtn").addEventListener("click", () => saveCurrent(false));
  $("saveNextBtn").addEventListener("click", () => saveCurrent(true));
  $("recaptionOneBtn").addEventListener("click", recaptionCurrent);

  // Batch modal
  $("openBatchModalBtn").addEventListener("click", () => {
    $("batchTriggerInput").value = $("activeTriggerInput").value.trim();
    $("batchConcurrency").value = (state.config && state.config.concurrency) || 1;
    syncBatchPresetFields();
    openModal("batchModal");
  });
  $("batchPresetSelect").addEventListener("change", syncBatchPresetFields);
  $("startBatchBtn").addEventListener("click", startBatchJob);
  $("cancelJobBtn").addEventListener("click", async () => {
    await api("/api/jobs/cancel", { method: "POST" });
    toast("已发送停止信号...");
  });

  // Tools modal
  $("openToolsModalBtn").addEventListener("click", () => {
    $("bulkPrependInput").value = $("activeTriggerInput").value.trim();
    openModal("toolsModal");
    runQcCheck();
  });
  document.querySelectorAll(".subtab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".subtab").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      document.querySelectorAll(".subpane").forEach((p) => p.classList.add("hidden"));
      $(btn.dataset.subtab).classList.remove("hidden");
    });
  });
  $("runQcBtn").addEventListener("click", runQcCheck);
  $("bulkPreviewBtn").addEventListener("click", () => runBulkEdit(true));
  $("bulkApplyBtn").addEventListener("click", () => runBulkEdit(false));

  // Settings modal
  $("openSettingsModalBtn").addEventListener("click", () => {
    loadSettingsIntoForm();
    openModal("settingsModal");
  });
  $("fetchModelsBtn").addEventListener("click", fetchModels);
  $("saveSettingsBtn").addEventListener("click", saveSettings);

  document.querySelectorAll("[data-close]").forEach((el) => {
    el.addEventListener("click", () => closeModal(el.dataset.close));
  });

  document.addEventListener("keydown", (e) => {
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
    } else if (e.key === "Escape") {
      document.querySelectorAll(".modal").forEach((m) => m.classList.add("hidden"));
    }
  });
}

async function init() {
  wireEvents();
  try {
    const data = await api("/api/bootstrap");
    state.config = data.config;
    state.presets = data.presets || [];
    populatePresetSelects();
    updateRecentFolders(data.config.recent_folders);
    if (data.folder) {
      $("folderInput").value = data.folder;
      $("recursiveCheck").checked = Boolean(data.recursive);
      await openFolder(data.folder);
    }
    if (data.job) {
      showJobBanner(data.job);
      if (data.job.status === "running") startJobPolling();
    }
  } catch (err) {
    toast(`初始化失败: ${err.message}`, "err");
  }
}

init();
