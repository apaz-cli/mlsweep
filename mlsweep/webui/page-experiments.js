// ── State ─────────────────────────────────────────────────────────────────────
const expandedExps = new Set();
const expandedJobs = new Set();  // "expId/runId"
const jobsCache = {};  // experiment_id → [jobs]
let experiments = [];     // experiments in the selected campaign
let allExperiments = [];  // every experiment, for the campaign list
let expSearch = "";       // words to match in name, ID and note
let expFilter = "all";    // all | running | completed | failed
let experimentsSeq = 0;   // guards the periodic / visibility refreshes from landing out of order
const jobLoadSeq = new Map();  // experiment id -> newest run-list request for it
const selectedExps = new Set();   // experiment ids Ctrl/Cmd-clicked, all of them shown
let lastSelected = null;          // the last one clicked, where a Shift-click range starts

// ── Experiment descriptions ─────────────────────────────────────────────────
// A note is the experiment's description. It used to sit beside the name,
// taking width and height in every row. It now appears in a large tooltip on
// hover instead. The tooltip lives on <body>: the table's scroll container
// would otherwise clip it.
const expNoteTip = document.createElement("div");
expNoteTip.className = "exp-note-tip";
expNoteTip.setAttribute("role", "tooltip");
expNoteTip.hidden = true;
document.body.appendChild(expNoteTip);
let expNoteTrigger = null;

function expNoteTriggerOf(target) {
  return target?.closest?.(".exp-name[data-note]") || null;
}

function hideExpNoteTip() {
  expNoteTrigger = null;
  expNoteTip.hidden = true;
}

function showExpNoteTip(trigger) {
  const note = trigger.dataset.note;
  if (!note || trigger === expNoteTrigger) return;
  expNoteTrigger = trigger;
  expNoteTip.textContent = note;
  expNoteTip.hidden = false;
  mlPlaceTip(expNoteTip, trigger);
}

document.addEventListener("pointerover", e => {
  const trigger = expNoteTriggerOf(e.target);
  if (trigger) showExpNoteTip(trigger);
});
document.addEventListener("pointerout", e => {
  const trigger = expNoteTriggerOf(e.target);
  if (!trigger || trigger !== expNoteTrigger) return;
  const next = e.relatedTarget;
  if (next && trigger.contains(next)) return;
  hideExpNoteTip();
});
window.addEventListener("scroll", hideExpNoteTip, true);
window.addEventListener("resize", hideExpNoteTip);


// The icon buttons on each row list what viewmenu.js lists, shared with every
// page, less Notes and Traces: the Refs badges beside them link there already.
const REFS_PAGES = ["notes", "traces"];

function toggleExpMenu(expId) {
  if (actsOnSelection(expId)) return toggleMenu(this, "selection", selectionItems());
  toggleMenu(this, `exp:${expId}`, expManageItems(expId));
}

function expManageItems(expId) {
  return [
    { label: "Rename…", act: act("renameExperiment", expId) },
    { label: "Edit description…", act: act("editExpDescription", expId) },
    { label: "Move to campaign…", act: act("moveExperiment", expId) },
    { label: "Delete…", act: act("deleteExperiment", expId), danger: true, divider: true },
  ];
}

function toggleRunMenu(expId, runId) {
  toggleMenu(this, `run:${expId}/${runId}`, runManageItems(expId, runId));
}


function runManageItems(expId, runId) {
  const j = (jobsCache[expId] || []).find(x => x.run_id === runId) || {};
  const items = [{ label: "Rename…", act: act("renameJob", expId, runId) }];
  if (ACTIVE_RUN.includes(j.status)) {
    items.push({ label: "Cancel", act: act("runAction", expId, runId, "cancel"), danger: true });
  }
  if (UNSUCCESSFUL_RUN.includes(j.status)) {
    items.push({ label: "Retry", act: act("runAction", expId, runId, "retry") });
  }
  if (FINISHED_RUN.includes(j.status)) {
    items.push({ label: "Move to experiment…", act: act("moveRun", expId, runId), divider: true });
    items.push({ label: "Delete…", act: act("purgeRun", expId, runId), danger: true });
  }
  return items;
}

// Right-click an experiment or one of its runs: its View and Manage menus in one.
// The expanded details row under a run counts as that run.
bindRowContextMenu(document.getElementById("exp-tbody"), ".exp-row, .run-row, .job-detail-row", row => {
  if (row.classList.contains("exp-row")) {
    const expId = row.dataset.expId;
    if (actsOnSelection(expId)) return ["selection", selectionItems()];
    return [`ctx:${expId}`, joinMenus(MLViews.expItems(expId),
      [{ label: "Copy experiment ID", act: act("copyText", expId, "Copied the experiment ID") }, ...expManageItems(expId)])];
  }
  const { expId, runId } = row.dataset;
  if (!expId || !runId) return null;
  const j = (jobsCache[expId] || []).find(x => x.run_id === runId);
  return [`ctx:${expId}/${runId}`, joinMenus(MLViews.runItems(expId, runId, { codeFiles: j?.code_files }),
    [{ label: "Copy run ID", act: act("copyText", runId, "Copied the run ID") }, ...runManageItems(expId, runId)])];
});

async function deleteExperiment(expId) {
  if (!await MLActions.deleteExperiment(expId)) return;
  // A list request started before the delete may still answer with the row.
  experimentsSeq += 1;
  document.getElementById(`exp-row-${expId}`)?.remove();
  runRowsOf(expId).forEach(r => r.remove());
  experiments = experiments.filter(e => e.experiment_id !== expId);
  allExperiments = allExperiments.filter(e => e.experiment_id !== expId);
}

const { active: ACTIVE_RUN, retryable: RETRYABLE_RUN, unsuccessful: UNSUCCESSFUL_RUN, finished: FINISHED_RUN } = MLActions.RUN;

const postRuns = MLActions.postRuns;

async function refreshRuns(expId) {
  delete jobsCache[expId];
  await fetchExperiments();
  if (expandedExps.has(expId)) { expandedExps.delete(expId); await toggleExpand(expId); }
}

async function setExpStatus(expId, status) {
  await MLActions.setStatus(expId, status);
  await refreshRuns(expId);
}

async function runAction(expId, runId, action) {
  await postRunAction(expId, runId, action);
  await refreshRuns(expId);
}

async function bulkRuns(expId, action) {
  const jobs = jobsCache[expId] || [];
  const pick = { retry: RETRYABLE_RUN, cancel: ACTIVE_RUN, purge: UNSUCCESSFUL_RUN }[action];
  const ids = jobs.filter(j => pick.includes(j.status)).map(j => j.run_id);
  if (!ids.length) return;
  const verb = { retry: "Re-queue", cancel: "Cancel", purge: "Delete for good" }[action];
  if (!(await mlConfirm(`${verb} ${ids.length} run${ids.length === 1 ? "" : "s"} of ${expId}?`, { confirmLabel: verb, danger: action !== "retry" }))) return;
  if (action === "purge") {
    await postRuns(expId, "purge", { run_ids: ids }, "Delete");
  } else {
    const fails = [];
    for (const id of ids) {
      const r = await apiFetch(`/api/jobs/${encodeURIComponent(id)}/${action}?experiment_id=${encodeURIComponent(expId)}`, { method: "POST" });
      if (!r.ok) fails.push(id);
    }
    if (fails.length) await mlAlert(`${fails.length} run(s) could not be changed:\n${fails.slice(0, 10).join("\n")}`);
  }
  await refreshRuns(expId);
}

async function moveRun(expId, runId) {
  const target = await MLActions.moveRun(expId, runId, allExperiments);
  if (!target) return;
  delete jobsCache[target];
  await refreshRuns(expId);
}

async function purgeRun(expId, runId) {
  if (await MLActions.purgeRun(expId, runId)) await refreshRuns(expId);
}

async function moveExperiment(expId) {
  const exp = allExperiments.find(e => e.experiment_id === expId);
  if (exp && await MLActions.moveToCampaign(exp, allExperiments)) await fetchExperiments();
}

async function editExpDescription(expId) {
  const exp = experiments.find(e => e.experiment_id === expId);
  const description = await mlEditDescription(expId, exp?.note);
  if (description === undefined) return;
  if (exp) exp.note = description;
  hideExpNoteTip();
  renderCurrent();
}

async function renameExperiment(expId) {
  const exp = experiments.find(e => e.experiment_id === expId);
  if (!exp) return;
  const name = await MLActions.renameExperiment(exp);
  if (name === null) return;
  exp.name = name;
  renderCurrent();
}

async function renameJob(expId, runId) {
  const job = (jobsCache[expId] || []).find(j => j.run_id === runId);
  const label = await mlRenameRun(expId, runId, job?.label);
  if (label === undefined) return;
  if (job) job.label = label;
  renderRuns(expId);
  // Then redraw from the manager, which also brings in anything else that changed.
  await refreshAll();
}

// ── Job detail panel ──────────────────────────────────────────────────────────
function fmtTime(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" })
       + " " + d.toLocaleDateString([], { month: "short", day: "numeric" });
}

function renderJobDetail(j) {
  const cmd = commandText(j);
  const gpuIds = (() => { try { return JSON.parse(j.dispatched_gpu_ids || "null"); } catch { return null; } })();
  const retryStr = j.retry_count > 0 ? `${j.retry_count} / ${j.max_retries}` : `0 / ${j.max_retries}`;
  const exitStr  = j.exit_code != null ? String(j.exit_code) : "—";
  const resources = [
    j.gpus_per_run > 1  ? `${j.gpus_per_run} GPUs/run` : "1 GPU/run",
    j.nodes_per_run > 1 ? `${j.nodes_per_run} nodes` : null,
    gpuIds              ? `GPU IDs: ${gpuIds.join(",")}` : null,
  ].filter(Boolean).join(" · ");

  return `<div class="job-detail-panel">
    <div class="job-detail-section">
      <div class="job-detail-item"><span class="job-detail-label">Submitted</span><span class="job-detail-value">${fmtTime(j.submit_time)}</span></div>
      <div class="job-detail-item"><span class="job-detail-label">Dispatched</span><span class="job-detail-value">${fmtTime(j.dispatch_time)}</span></div>
      <div class="job-detail-item"><span class="job-detail-label">Started</span><span class="job-detail-value">${fmtTime(j.start_time)}</span></div>
      <div class="job-detail-item"><span class="job-detail-label">Finished</span><span class="job-detail-value">${fmtTime(j.finish_time)}</span></div>
      <div class="job-detail-item"><span class="job-detail-label">Exit code</span><span class="job-detail-value ${j.exit_code ? 'muted' : ''}">${escHtml(exitStr)}</span></div>
      <div class="job-detail-item"><span class="job-detail-label">Retries</span><span class="job-detail-value ${j.retry_count === 0 ? 'muted' : ''}">${escHtml(retryStr)}</span></div>
      <div class="job-detail-item"><span class="job-detail-label">Priority</span><span class="job-detail-value">${escHtml(j.priority ?? "")}</span></div>
      ${resources ? `<div class="job-detail-item"><span class="job-detail-label">Resources</span><span class="job-detail-value">${escHtml(resources)}</span></div>` : ""}
      ${j.artifact_id ? `<div class="job-detail-item"><span class="job-detail-label">Code</span><span class="job-detail-value"><a class="code-btn" href="${pageHref("code.html", { experiment: j.experiment_id, run: j.run_id })}" title="The code this run used"><svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="m5.5 4.5-3.5 3.5 3.5 3.5M10.5 4.5 14 8l-3.5 3.5"/></svg>Code <span class="snap">${escHtml(j.artifact_id.slice(0, 17))}</span></a></span></div>` : ""}
    </div>
    ${cmd ? `<div><div class="job-detail-label" style="margin-bottom:3px">Command</div><div class="job-cmd-block">${cmd.replace(/&/g,"&amp;").replace(/</g,"&lt;")}</div></div>` : ""}
  </div>`;
}

function toggleJobDetail(expId, runId) {
  const key = `${expId}/${runId}`;
  // Matched on both data attributes, so "a-b" + "c" and "a" + "b-c" stay apart.
  const which = `[data-exp-id="${CSS.escape(expId)}"][data-run-id="${CSS.escape(runId)}"]`;
  const tbody = document.getElementById("exp-tbody");
  const detailRow = tbody.querySelector(`tr.job-detail-row${which}`);
  const toggleEl  = tbody.querySelector(`tr.run-row${which} .job-toggle`);
  if (!detailRow) return;
  const isOpen = expandedJobs.has(key);
  if (isOpen) {
    expandedJobs.delete(key);
    detailRow.style.display = "none";
    if (toggleEl) toggleEl.textContent = "▶";
  } else {
    expandedJobs.add(key);
    detailRow.style.display = "";
    if (toggleEl) toggleEl.textContent = "▼";
    // Populate if empty (in case job was added after initial render)
    const jobs = jobsCache[expId] || [];
    const j = jobs.find(x => x.run_id === runId);
    if (j) detailRow.querySelector("td").innerHTML = renderJobDetail(j);
  }
}

// The notes badge: a pencil and how many notes mention it, linking to them.
// It shows once the mentions are loaded; zero is red, with nowhere to go.
// Hovering it says "<count> Notes", like the row's icon buttons.
function noteRefHtml(expId, runId) {
  if (!MLViews.state.notesEnabled) return "";
  const n = MLViews.noteCount(expId, runId);
  const tip = `data-tip="${n} Notes" aria-label="${n} Notes"`;
  if (!n) return `<span class="note-ref zero" ${tip}>${VIEW_ICONS.notes}0</span>`;
  return `<a class="note-ref" href="${escHtml(pageHref("notes.html", { mentions: runId || expId }))}" ${tip} data-act="">`
    + `${VIEW_ICONS.notes}${n}</a>`;
}

// The traces badge: how many agent sessions submitted the experiment, linking
// to them.  Traces link to experiments, not runs.
function traceRefHtml(expId) {
  const { captureEnabled, traceCounts } = MLViews.state;
  if (!captureEnabled || !traceCounts) return "";
  const n = traceCounts[expId] || 0;
  const tip = `data-tip="${n} Traces" aria-label="${n} Traces"`;
  if (!n) return `<span class="note-ref trace-ref zero" ${tip}>${VIEW_ICONS.traces}0</span>`;
  return `<a class="note-ref trace-ref" href="${escHtml(pageHref("traces.html", { experiment: expId }))}" ${tip} data-act="">`
    + `${VIEW_ICONS.traces}${n}</a>`;
}

// The Refs cell: notes that mention it and, for an experiment, the traces
// that submitted it.  Runs have no traces of their own.
function refsHtml(expId, runId) {
  const refs = noteRefHtml(expId, runId) + (runId ? "" : traceRefHtml(expId));
  return refs ? `<div class="refs">${refs}</div>` : "";
}

// ── Render runs ───────────────────────────────────────────────────────────────
// A run's Elapsed cell: how long it took, or for a running run with an
// estimate, the time left (its step progress in the tooltip).
function runTimeHtml(j) {
  if (j.status !== "running" || j.eta_seconds == null) return fmtElapsed(j.elapsed);
  const tip = j.last_step != null && j.total_steps != null
    ? `Step ${fmtCount(j.last_step)} of ${fmtCount(j.total_steps)}, at its average pace so far` : "At its average pace so far";
  return `<span class="run-eta" title="${escHtml(tip)}">~${fmtEta(j.eta_seconds)} left</span>`;
}

// An experiment's runs are rows of the experiments table, tagged with
// data-runs-of so they can be replaced together.
function runsHtml(expId) {
  const jobs = jobsCache[expId] || [];
  const rows = jobs.map(j => {
    const comboObj = j.combo ? (typeof j.combo === "string" ? (() => { try { return JSON.parse(j.combo); } catch { return {}; } })() : j.combo) : {};
    const comboStr = escHtml(Object.entries(comboObj).map(([k,v]) => `${k}=${v}`).join(" "));
    const key = `${expId}/${j.run_id}`;
    const isOpen = expandedJobs.has(key);
    return `<tr class="run-row" style="cursor:pointer" data-exp-id="${escHtml(expId)}" data-run-id="${escHtml(j.run_id)}" ${act("toggleJobDetail", expId, j.run_id)}>
      <td class="mono"><span class="job-toggle">${isOpen ? "▼" : "▶"}</span>${runNameHtml(j)}</td>
      <td${j.reason ? ` title="${escHtml(j.reason)}"` : ""}>${badge(j.status)}</td>
      <td colspan="2">${j.worker_id ? escHtml(j.worker_id.split(":")[0]) : "—"}</td>
      <td>${runTimeHtml(j)}</td>
      <td colspan="3" class="combo-cell mono" title="${comboStr}"><div class="combo-clip">${comboStr}</div></td>
      <td class="refs-cell" data-act="">${refsHtml(expId, j.run_id)}</td>
      <td class="actions-cell" data-act=""><div class="actions">
        ${viewIconsHtml(MLViews.runItems(expId, j.run_id, { codeFiles: j.code_files ?? null }), { skip: REFS_PAGES,
          manage: act("toggleRunMenu", expId, j.run_id) })}
      </div></td>
    </tr>
    <tr class="job-detail-row" data-exp-id="${escHtml(expId)}" data-run-id="${escHtml(j.run_id)}" style="display:${isOpen ? "" : "none"}">
      <td colspan="10">${isOpen ? renderJobDetail(j) : ""}</td>
    </tr>`;
  }).join("");
  const head = `<tr class="runs-head"><td>Run ID</td><td>Status</td><td colspan="2">Worker</td>
      <td>Elapsed</td><td colspan="3">Combo</td><td>Refs</td><td></td></tr>`;
  return runTools(expId, jobs) + (rows ? head + rows : `<tr class="runs-empty"><td colspan="10">No jobs</td></tr>`);
}

// Experiment controls (the same as mlsweep pause/unpause/stop/retry/cancel/purge).
function runTools(expId, jobs) {
  const exp = allExperiments.find(e => e.experiment_id === expId) || {};
  const n = st => jobs.filter(j => st.includes(j.status)).length;
  const retryable = n(RETRYABLE_RUN), active = n(ACTIVE_RUN);
  const purgeable = n(UNSUCCESSFUL_RUN);
  const b = (label, action, title, cls = "") => `<button class="btn-link ${cls}" title="${title}" ${act(...action)}>${label}</button>`;
  const btns = [];
  if (exp.status === "running") btns.push(b("Pause", ["setExpStatus", expId, "paused"], "Stop dispatching new runs (mlsweep pause)"));
  if (exp.status === "paused") btns.push(b("Unpause", ["setExpStatus", expId, "running"], "Resume dispatching (mlsweep unpause)"));
  if (exp.status === "running" || exp.status === "paused") btns.push(b("Stop", ["setExpStatus", expId, "aborted"], "Abort: cancel in-flight runs and stop dispatching (mlsweep stop)", "btn-delete"));
  if (retryable) btns.push(b(`Retry failed (${retryable})`, ["bulkRuns", expId, "retry"], "Re-queue failed and cancelled runs (mlsweep resume)"));
  if (active) btns.push(b(`Cancel active (${active})`, ["bulkRuns", expId, "cancel"], "Cancel pending and running runs (mlsweep cancel --all)", "btn-delete"));
  if (purgeable) btns.push(b(`Delete failed (${purgeable})`, ["bulkRuns", expId, "purge"], "Delete failed, cancelled and xfailed runs with their files (mlsweep purge)", "btn-delete"));
  if (!btns.length) return "";
  return `<tr class="runs-tools"><td colspan="10"><div class="actions">${btns.join("")}</div></td></tr>`;
}

function runRowsOf(expId) {
  return [...document.querySelectorAll(`#exp-tbody tr[data-runs-of="${CSS.escape(expId)}"]`)];
}

// Replace an experiment's run rows: drawn under its row when it is expanded,
// removed when it is not.
function renderRuns(expId) {
  runRowsOf(expId).forEach(r => r.remove());
  const expRow = document.getElementById(`exp-row-${expId}`);
  if (!expRow || !expandedExps.has(expId) || !jobsCache[expId]) return;
  const tmp = document.createElement("tbody");
  tmp.innerHTML = runsHtml(expId);
  const rows = [...tmp.rows];
  rows.forEach(r => { r.dataset.runsOf = expId; });
  expRow.after(...rows);
}

// ── Toggle expand ──────────────────────────────────────────────────────────────
async function toggleExpand(expId) {
  const expRow  = document.getElementById(`exp-row-${expId}`);
  const toggle  = expRow ? expRow.querySelector(".exp-toggle") : null;

  if (expandedExps.has(expId)) {
    expandedExps.delete(expId);
    renderRuns(expId);
    if (toggle) toggle.textContent = "▶";
    expRow && expRow.classList.remove("expanded");
    return;
  }

  expandedExps.add(expId);
  if (toggle) toggle.textContent = "▼";
  expRow && expRow.classList.add("expanded");

  if (!jobsCache[expId]) {
    const seq = (jobLoadSeq.get(expId) || 0) + 1;
    jobLoadSeq.set(expId, seq);
    try {
      const r = await apiFetch(`/api/experiments/${encodeURIComponent(expId)}/jobs`);
      const loaded = await r.json();
      if (seq !== jobLoadSeq.get(expId)) return;  // a newer expand/fetch owns the cache
      jobsCache[expId] = loaded;
    } catch {
      if (seq !== jobLoadSeq.get(expId)) return;
      jobsCache[expId] = [];
    }
  }

  renderRuns(expId);
}

// ── Refresh jobs for expanded experiments ─────────────────────────────────────
async function refreshExpandedJobs() {
  await Promise.all([...expandedExps].map(async expId => {
    const seq = (jobLoadSeq.get(expId) || 0) + 1;
    jobLoadSeq.set(expId, seq);
    try {
      const r = await apiFetch(`/api/experiments/${encodeURIComponent(expId)}/jobs`);
      const jobs = await r.json();
      if (seq !== jobLoadSeq.get(expId)) return;  // an expand or newer poll already answered
      jobsCache[expId] = jobs;
      renderRuns(expId);
    } catch {}
  }));
}

// ── Empty state: run instructions ────────────────────────────────────────────
let publicUrl = null;  // set when the manager is reachable from its public IP

function cmdBlock(url) {
  const lines = [
    `mlsweep_run`,
    `     --manager ${url}`,
  ];
  if (TOKEN) lines.push(`     --token ${TOKEN}`);
  const c = MLCampaign.get();
  lines.push(`     --campaign ${c !== MLCampaign.ALL ? c : "NAME"}`);
  lines.push(`    sweep.py`);
  const maxLen = Math.max(...lines.map(l => l.length));
  return `<code class="run-cmd">${lines.map((l, i) =>
    escHtml(i < lines.length - 1 ? l + " ".repeat(maxLen - l.length + 1) + "\\" : l)
  ).join("\n")}</code>`;
}

function emptyHtml() {
  const c = MLCampaign.get();
  const lead = allExperiments.length && c !== MLCampaign.ALL
    ? `No experiments in campaign <b>${escHtml(c)}</b>. Submit one with:`
    : `No experiments yet. Submit one with:`;
  let html = `${lead}<br>${cmdBlock(window.location.origin)}`;
  if (publicUrl) html += `<div class="run-label">From a remote machine:</div>${cmdBlock(publicUrl)}`;
  return html;
}

(async function findPublicUrl() {
  try {
    const r = await apiFetch("/api/health");
    if (r.ok) publicUrl = (await r.json()).public_url || null;
  } catch (_) {}
  if (!filtering()) document.getElementById("empty-msg").innerHTML = emptyHtml();
})();

// ── Search and status filter ─────────────────────────────────────────────────
// Running covers anything still scheduling work; failed is an aborted
// experiment or a finished one with failed runs.
function expCategory(exp) {
  if (["running", "pending", "paused"].includes(exp.status)) return "running";
  if (exp.status === "aborted" || (exp.job_counts?.failed || 0) > 0) return "failed";
  if (exp.status === "completed") return "completed";
  return "other";
}

function expMatches(exp) {
  if (expFilter !== "all" && expCategory(exp) !== expFilter) return false;
  const words = expSearch.toLowerCase().split(/\s+/).filter(Boolean);
  const hay = `${exp.name || ""} ${exp.experiment_id} ${exp.note || ""}`.toLowerCase();
  return words.every(w => hay.includes(w));
}

function clearExpFilters() {
  expSearch = "";
  expFilter = "all";
  document.getElementById("exp-search").value = "";
  renderCurrent();
}

const filtering = () => !!expSearch.trim() || expFilter !== "all";

function renderCurrent() {
  const counts = { all: experiments.length, running: 0, completed: 0, failed: 0 };
  for (const exp of experiments) {
    const cat = expCategory(exp);
    if (cat in counts) counts[cat]++;
  }
  document.querySelectorAll("#exp-filters .filter-chip").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.filter === expFilter);
    btn.querySelector(".n").textContent = counts[btn.dataset.filter];
  });
  const shown = experiments.filter(expMatches);
  document.getElementById("exp-shown").textContent =
    filtering() && experiments.length ? `${shown.length} of ${experiments.length} shown` : "";
  // Only what is shown stays selected, so a bulk Delete never reaches a row
  // that a search or the campaign hid.
  const shownIds = new Set(shown.map(e => e.experiment_id));
  for (const id of selectedExps) if (!shownIds.has(id)) selectedExps.delete(id);
  shownExpIds = shown.map(e => e.experiment_id);
  renderExperiments(shown);
  renderSelectionNote();
}

// ── Selecting several experiments ────────────────────────────────────────────
// Ctrl/Cmd-click a row to add or drop it, Shift-click for the range from the
// last one; Esc clears.  A selected row's ⋯ and right-click menus then act on
// the whole selection.
let shownExpIds = [];   // the shown experiments, in table order

function selectedList() {
  return experiments.filter(e => selectedExps.has(e.experiment_id));
}

function renderSelectionNote() {
  const n = selectedExps.size;
  const note = document.getElementById("exp-selected");
  note.textContent = n ? `${n} selected` : "";
  note.title = n ? "A selected row's ⋯ or right-click acts on them all. Ctrl-click to add or drop one, Esc to clear." : "";
}

function setSelected(ids, on) {
  for (const id of ids) {
    if (on) selectedExps.add(id); else selectedExps.delete(id);
    document.getElementById(`exp-row-${id}`)?.classList.toggle("selected", on);
  }
  renderSelectionNote();
}

function clearSelection() {
  setSelected([...selectedExps], false);
  lastSelected = null;
}

// Links keep their own Ctrl-click (a new tab), and buttons their own clicks.
const selectClickTarget = e =>
  (e.ctrlKey || e.metaKey || e.shiftKey) && !e.altKey
  && !e.target.closest("a[href], button, input, .view-icons, .refs")
  && e.target.closest("#exp-tbody .exp-row");

// Without this a Shift-click selects the text between the two clicks, and a
// Ctrl-click selects the table cell (Firefox outlines it in blue).
document.getElementById("exp-tbody").addEventListener("mousedown", e => {
  if (selectClickTarget(e)) e.preventDefault();
});
// Capture, so the row's own click (expanding it) does not also happen.
document.getElementById("exp-tbody").addEventListener("click", e => {
  const row = selectClickTarget(e);
  if (!row) return;
  e.preventDefault();
  e.stopPropagation();
  const id = row.dataset.expId;
  if (e.shiftKey && lastSelected && lastSelected !== id && shownExpIds.includes(lastSelected)) {
    const a = shownExpIds.indexOf(lastSelected), b = shownExpIds.indexOf(id);
    setSelected(shownExpIds.slice(Math.min(a, b), Math.max(a, b) + 1), true);
  } else {
    setSelected([id], !selectedExps.has(id));
  }
  lastSelected = id;
}, true);

document.addEventListener("keydown", e => {
  if (e.key !== "Escape" || !selectedExps.size || e.defaultPrevented) return;
  if (document.querySelector(".row-menu, .ml-dialog-backdrop")) return;
  if (e.target.closest?.("input, textarea, select")) return;
  clearSelection();
}, true);  // before a dialog or menu's own Esc closes it, so that Esc stays theirs

// The menu for the whole selection, from a selected row's ⋯ or right-click.
function selectionItems() {
  const sel = selectedList();
  const count = st => sel.filter(e => st.includes(e.status)).length;
  const running = count(["running"]), paused = count(["paused"]), live = running + paused;
  const n = `${sel.length} experiment${sel.length === 1 ? "" : "s"}`;
  const items = [{ label: `${n} selected`, disabled: true }];
  if (running) items.push({ label: `Pause ${running}`, act: act("bulkSetStatus", "paused", ["running"], "Pause") });
  if (paused) items.push({ label: `Unpause ${paused}`, act: act("bulkSetStatus", "running", ["paused"], "Unpause") });
  if (live) items.push({ label: `Stop ${live}…`, act: act("bulkSetStatus", "aborted", ["running", "paused"], "Stop"), danger: true });
  items.push({ label: "Move to campaign…", act: act("bulkMove"), divider: true });
  items.push({ label: `Delete ${n}…`, act: act("bulkDelete"), danger: true });
  items.push({ label: "Clear selection", act: act("clearSelection"), divider: true });
  return items;
}
const actsOnSelection = expId => selectedExps.has(expId) && selectedExps.size > 1;

// Run *one* for each selected experiment in turn, then say which failed, all
// in one message.  one returns an error string, or nothing when it worked.
async function forEachSelected(sel, label, one) {
  const failed = [];
  for (const exp of sel) {
    const err = await one(exp).catch(e => String(e));
    if (err) failed.push(`${exp.name || exp.experiment_id}: ${err}`);
  }
  await fetchExperiments();
  for (const exp of sel) if (expandedExps.has(exp.experiment_id)) await refreshRuns(exp.experiment_id);
  if (failed.length) await mlAlert(`${label} failed for ${failed.length} of ${sel.length}:\n\n${failed.join("\n")}`);
}

function namesOf(sel) {
  const names = sel.slice(0, 8).map(e => `  ${e.name || e.experiment_id}`);
  if (sel.length > 8) names.push(`  and ${sel.length - 8} more`);
  return names.join("\n");
}

async function bulkSetStatus(status, from, verb) {
  const sel = selectedList().filter(e => from.includes(e.status));
  if (!sel.length) return;
  if (status === "aborted" && !await mlConfirm(
    `Stop ${sel.length} experiment${sel.length === 1 ? "" : "s"}?\n\n${namesOf(sel)}\n\nAll their unfinished runs are cancelled.`,
    { confirmLabel: "Stop" })) return;
  await forEachSelected(sel, verb, exp => MLActions.request.setStatus(exp.experiment_id, status));
}

async function bulkMove() {
  const sel = selectedList();
  if (!sel.length) return;
  const target = await MLActions.pickCampaign(`Move ${sel.length} experiment${sel.length === 1 ? "" : "s"} to campaign:`,
    allExperiments, new Set(sel.map(e => MLCampaign.campaignOf(e))));
  if (!target) return;
  await forEachSelected(sel.filter(e => MLCampaign.campaignOf(e) !== target), "Move",
    exp => MLActions.request.setCampaign(exp.experiment_id, target));
}

async function bulkDelete() {
  const sel = selectedList();
  if (!sel.length) return;
  if (!await mlConfirm(`Delete ${sel.length} experiment${sel.length === 1 ? "" : "s"} and all their runs?\n\n${namesOf(sel)}`,
                       { confirmLabel: "Delete" })) return;
  // A list request started before the deletes may still answer with the rows.
  experimentsSeq += 1;
  await forEachSelected(sel, "Delete", async exp => {
    const err = await MLActions.request.remove(exp.experiment_id);
    if (!err) selectedExps.delete(exp.experiment_id);
    return err;
  });
  renderSelectionNote();
}

document.getElementById("exp-search").addEventListener("input", e => {
  expSearch = e.target.value;
  renderCurrent();
});
document.getElementById("exp-filters").addEventListener("click", e => {
  const btn = e.target.closest(".filter-chip");
  if (!btn) return;
  expFilter = btn.dataset.filter;
  renderCurrent();
});

// ── Render experiments table ──────────────────────────────────────────────────
function renderExperiments(exps) {
  const tbody = document.getElementById("exp-tbody");
  const emptyMsg = document.getElementById("empty-msg");
  const table = document.getElementById("exp-table");

  if (exps.length === 0) {
    tbody.innerHTML = "";
    table.style.display = "none";
    emptyMsg.innerHTML = filtering() && experiments.length
      ? `No experiments match. <button class="btn-link" ${act("clearExpFilters")}>Clear search and filter</button>`
      : emptyHtml();
    emptyMsg.style.display = "";
    return;
  }
  table.style.display = "";
  emptyMsg.style.display = "none";

  // Keep track of which rows already exist to avoid full re-render.
  const existingIds = new Set(
    [...tbody.querySelectorAll(".exp-row")].map(r => r.dataset.expId)
  );
  const newIds = new Set(exps.map(e => e.experiment_id));

  // Remove stale rows.
  for (const id of existingIds) {
    if (!newIds.has(id)) {
      document.getElementById(`exp-row-${id}`)?.remove();
      runRowsOf(id).forEach(r => r.remove());
    }
  }

  // Insert/update rows.
  exps.forEach((exp, idx) => {
    const expId = exp.experiment_id;
    const existingRow = document.getElementById(`exp-row-${expId}`);
    const isExpanded = expandedExps.has(expId);

    const c = exp.job_counts || {};
    const running = (c.running || 0) + (c.dispatched || 0);
    const total = c.total || exp.expected_jobs || 0;
    const done = exp.status && exp.status !== "running" && exp.status !== "pending";
    const html = `<td>
        <div class="exp-name-cell">
          <span class="exp-toggle" ${act("toggleExpand", expId)}>${isExpanded ? "▼" : "▶"}</span>
          <span class="exp-name${exp.note ? " has-note" : ""}" ${exp.note ? `data-note="${escHtml(exp.note)}"` : ""} ${act("toggleExpand", expId)} style="cursor:pointer">${escHtml(exp.name || expId)}</span>
          ${exp.note ? "" : `<button type="button" class="exp-no-desc" title="This experiment has no description. Click to add one." ${act("editExpDescription", expId)}>no description</button>`}
          ${exp.manager_note ? `<span class="exp-manager-note${exp.status === "paused" ? " paused" : ""}" title="${escHtml(exp.manager_note)}">${escHtml(exp.manager_note)}</span>` : ""}
          ${MLCampaign.get() === MLCampaign.ALL ? `<span class="campaign-tag">${escHtml(MLCampaign.campaignOf(exp))}</span>` : ""}
        </div>
      </td>
      <td>${badge(exp.status || "unknown")}</td>
      <td class="count-cell">${c.done || 0}${c.pruned ? ` <span style="color:var(--text-muted)" title="stopped early by PRUNE">+${c.pruned} pruned</span>` : ""}</td>
      <td class="count-cell">${c.failed ? `<span style="color:var(--bad)">${c.failed}</span>` : (done ? "0" : "—")}</td>
      <td class="count-cell">${c.xfailed || (done ? "0" : "—")}</td>
      <td class="count-cell">${running ? `<span style="color:var(--ok)">${running}</span>` : (done ? "0" : "—")}</td>
      <td class="count-cell">${total ? `${(c.done||0)+(c.pruned||0)+(c.failed||0)+(c.xfailed||0)}/${total}` : "—"}</td>
      <td>${relTime(exp.submit_time)}</td>
      <td class="refs-cell">${refsHtml(expId)}</td>
      <td class="actions-cell"><div class="actions">
        ${viewIconsHtml(MLViews.expItems(expId), { skip: REFS_PAGES,
          manage: act("toggleExpMenu", expId) })}
      </div></td>`;

    if (existingRow) {
      existingRow.innerHTML = html;
      existingRow.classList.toggle("expanded", isExpanded);
      existingRow.classList.toggle("selected", selectedExps.has(expId));
    } else {
      // Insert new row at correct position.
      const tr = document.createElement("tr");
      tr.className = "exp-row";
      tr.id = `exp-row-${expId}`;
      tr.dataset.expId = expId;
      tr.classList.toggle("selected", selectedExps.has(expId));
      tr.innerHTML = html;

      // Before the idx-th experiment row; the previous experiment's runs stay above it.
      const allRows = tbody.querySelectorAll(".exp-row");
      tbody.insertBefore(tr, idx < allRows.length ? allRows[idx] : null);
    }

    if (isExpanded) renderRuns(expId);
  });

  // A refresh replaces the hovered name element. Keep the open tooltip on the
  // new one, or close it if the pointer is no longer over an experiment name.
  const hovered = document.querySelector(".exp-name[data-note]:hover");
  if (hovered) showExpNoteTip(hovered);
  else if (expNoteTrigger && !expNoteTrigger.isConnected) hideExpNoteTip();
}

// ── Fetch and refresh ─────────────────────────────────────────────────────────
async function fetchExperiments() {
  const seq = ++experimentsSeq;
  try {
    const r = await apiFetch("/api/experiments");
    if (seq !== experimentsSeq) return;
    if (!r.ok) {
      setConnStatus("disconnected");
      document.getElementById("error-msg").textContent = `API error: ${r.status}`;
      document.getElementById("error-msg").style.display = r.status === 401 ? "none" : "";
      document.getElementById("empty-msg").style.display = "none";
      document.getElementById("exp-table").style.display = "none";
      return;
    }
    const loaded = await r.json();
    if (seq !== experimentsSeq) return;
    MLCampaign.storeExperiments(loaded);
    allExperiments = loaded;
    MLViews.setExperiments(loaded);
    showCampaign();
    setConnStatus("connected");
    document.getElementById("error-msg").style.display = "none";
  } catch (e) {
    if (seq !== experimentsSeq) return;
    setConnStatus("disconnected");
    document.getElementById("error-msg").textContent = `Failed to fetch: ${e}`;
    document.getElementById("error-msg").style.display = "";
  }
}

// ── Campaign ──────────────────────────────────────────────────────────────────
const campaignSelect = document.getElementById("campaign-select");

function showCampaign() {
  MLCampaign.fill(campaignSelect, allExperiments);
  experiments = MLCampaign.filter(allExperiments);
  renderCurrent();
}

MLCampaign.bind(campaignSelect, showCampaign);

MLViews.onChange(() => { if (allExperiments.length) showCampaign(); });

async function refreshAll() {
  await fetchExperiments();
  await refreshExpandedJobs();
}

// Show the page once the list and its Refs badges are both in, so the rows do
// not grow under the reader when the badges land.
Promise.all([fetchExperiments(), MLViews.loaded]).finally(() => MLChrome.ready());
// Background tabs skip the polls; visibilitychange below catches them up.
setInterval(() => { if (!document.hidden) fetchExperiments(); }, 5000);
setInterval(() => { if (!document.hidden) refreshExpandedJobs(); }, 10000);
// A rename made in another tab or from the CLI shows as soon as you come back.
document.addEventListener("visibilitychange", () => { if (!document.hidden) refreshAll(); });

bindActions({
  toggleJobDetail, renameJob, runAction, moveRun, purgeRun, setExpStatus, bulkRuns,
  toggleExpand, renameExperiment, editExpDescription, moveExperiment, deleteExperiment,
  toggleExpMenu, toggleRunMenu, clearExpFilters, copyText,
  bulkSetStatus, bulkMove, bulkDelete, clearSelection,
});
