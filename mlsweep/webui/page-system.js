// ── Helpers ───────────────────────────────────────────────────────────────────
// ── Connect worker modal ──────────────────────────────────────────────────────
(function() {
  const modal     = document.getElementById("connect-modal");
  const errEl     = document.getElementById("connect-error");
  const submit    = document.getElementById("connect-submit");
  const knownList = document.getElementById("known-workers-list");
  const divider   = document.getElementById("connect-divider");

  // Workers fetched on open; keyed by worker_id for reconnect lookups.
  let _knownWorkers = [];

  function clearForm() {
    ["fw-host","fw-remote-dir","fw-venv","fw-ssh-key","fw-devices"].forEach(id => {
      document.getElementById(id).value = "";
    });
    document.getElementById("fw-tunnel").checked = false;
    errEl.textContent = "";
    errEl.classList.add("hidden");
  }

  async function openModal() {
    clearForm();
    knownList.innerHTML = "";
    knownList.classList.add("hidden");
    divider.classList.add("hidden");

    modal.classList.remove("hidden");
    document.getElementById("fw-host").focus();

    // Fetch all known workers; show inactive ones as quick-reconnect options.
    try {
      const res = await apiFetch("/api/workers");
      if (res.ok) {
        const workers = await res.json();
        _knownWorkers = workers;
        renderKnown();
      }
    } catch (_) {}
  }

  // Previously connected workers that are not connected now, each with
  // Reconnect and Forget.
  function renderKnown() {
    const inactive = _knownWorkers.filter(w => w.status !== "connected");
    knownList.innerHTML = inactive.map(w => `
      <div class="known-worker-row">
        <div class="known-worker-info">
          <span class="known-worker-host">${escHtml(w.host)}</span>
          <span class="known-worker-dir">${escHtml(w.remote_dir)}</span>
        </div>
        <button class="btn-forget" data-worker-id="${escHtml(w.worker_id)}"
          title="Remove from this list; its runs, if any, are re-queued">Forget</button>
        <button class="btn-reconnect" data-worker-id="${escHtml(w.worker_id)}" title="Connect to this worker again, with the settings it had">Reconnect</button>
      </div>`).join("");
    knownList.classList.toggle("hidden", !inactive.length);
    divider.classList.toggle("hidden", !inactive.length);
  }

  function closeModal() { modal.classList.add("hidden"); }

  knownList.addEventListener("click", async e => {
    const forget = e.target.closest(".btn-forget");
    if (!forget) return;
    const workerId = forget.dataset.workerId;
    forget.disabled = true;
    errEl.classList.add("hidden");
    try {
      const res = await apiFetch(`/api/workers/${encodeURIComponent(workerId)}?forget=1`, { method: "DELETE" });
      if (!res.ok && res.status !== 404) {
        const data = await res.json().catch(() => ({}));
        errEl.textContent = "Failed to forget: " + (data.error || res.status);
        errEl.classList.remove("hidden");
        forget.disabled = false;
        return;
      }
      _knownWorkers = _knownWorkers.filter(w => w.worker_id !== workerId);
      renderKnown();
      refresh();
    } catch (err) {
      errEl.textContent = "Network error: " + err.message;
      errEl.classList.remove("hidden");
      forget.disabled = false;
    }
  });

  // Reconnect a previously registered worker with one click.
  knownList.addEventListener("click", async e => {
    const btn = e.target.closest(".btn-reconnect");
    if (!btn) return;
    const workerId = btn.dataset.workerId;
    const w = _knownWorkers.find(x => x.worker_id === workerId);
    if (!w) return;

    btn.disabled = true;
    btn.textContent = "Connecting…";
    errEl.classList.add("hidden");

    // Its configured narrowing, not its pool: GPUs taken out by hand stay
    // known to the worker, so they can be returned without a relaunch.
    let devices = null;
    try { devices = w.devices ? JSON.parse(w.devices) : null; } catch { devices = null; }

    try {
      const res = await apiFetch("/api/workers", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          worker_id: w.worker_id,
          host: w.host, remote_dir: w.remote_dir,
          venv: w.venv || null, ssh_key: w.ssh_key || null,
          devices, port: w.port || 0, tunnel: !!w.tunnel,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        errEl.textContent = data.error || `Error ${res.status}`;
        errEl.classList.remove("hidden");
        btn.disabled = false;
        btn.textContent = "Reconnect";
        return;
      }
      closeModal();
      refresh();
    } catch (e) {
      errEl.textContent = "Network error: " + e.message;
      errEl.classList.remove("hidden");
      btn.disabled = false;
      btn.textContent = "Reconnect";
    }
  });

  document.getElementById("btn-connect-worker").addEventListener("click", openModal);
  document.getElementById("connect-cancel").addEventListener("click", closeModal);
  modal.addEventListener("click", e => { if (e.target === modal) closeModal(); });

  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && !modal.classList.contains("hidden")) closeModal();
  });

  submit.addEventListener("click", async () => {
    const host       = document.getElementById("fw-host").value.trim();
    const remote_dir = document.getElementById("fw-remote-dir").value.trim();
    const venv       = document.getElementById("fw-venv").value.trim() || null;
    const ssh_key    = document.getElementById("fw-ssh-key").value.trim() || null;
    const devStr     = document.getElementById("fw-devices").value.trim();
    const devices    = devStr ? devStr.split(",").map(s => parseInt(s.trim(), 10)).filter(n => !isNaN(n)) : null;
    const tunnel     = document.getElementById("fw-tunnel").checked;

    if (!host) {
      errEl.textContent = "Host is required.";
      errEl.classList.remove("hidden");
      return;
    }

    submit.disabled = true;
    submit.textContent = "Connecting…";
    errEl.classList.add("hidden");

    try {
      const res = await apiFetch("/api/workers", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ host, remote_dir, venv, ssh_key, devices, tunnel }),
      });
      const data = await res.json();
      if (!res.ok) {
        errEl.textContent = data.error || `Error ${res.status}`;
        errEl.classList.remove("hidden");
        return;
      }
      closeModal();
      refresh();
    } catch (e) {
      errEl.textContent = "Network error: " + e.message;
      errEl.classList.remove("hidden");
    } finally {
      submit.disabled = false;
      submit.textContent = "Connect";
    }
  });
})();

// ── Disconnect worker ─────────────────────────────────────────────────────────
// Works on a worker in any state, one that never started included, and takes
// it out of the pool.  It leaves the page and a manager restart does not
// relaunch it; the Connect dialog offers it again, or forgets it.
async function disconnectWorker(workerId) {
  const w = lastWorkers.find(x => x.worker_id === workerId);
  const runs = Object.values(w?.gpu_runs || {}).reduce((n, rs) => n + rs.length, 0);
  const msg = `Disconnect worker "${workerId}" and remove it from the pool?`
    + (runs ? `\nIts ${runs} in-flight run${runs === 1 ? "" : "s"} will be re-queued.` : "")
    + "\nThe Connect dialog can reconnect or forget it later.";
  if (!await mlConfirm(msg, { confirmLabel: "Disconnect" })) return;
  try {
    const res = await apiFetch(`/api/workers/${encodeURIComponent(workerId)}`, { method: "DELETE" });
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      await mlAlert("Failed to disconnect: " + (data.error || res.status));
      return;
    }
    refresh();
  } catch (e) {
    await mlAlert("Network error: " + e.message);
  }
}

// ── Updating workers to the manager's code ──────────────────────────────────
// A worker that can switch does so in place and its runs carry on.  An older
// one restarts: once its runs are done, or at once ("now") with its runs requeued.
async function updateWorker(workerId, now) {
  const w = lastWorkers.find(x => x.worker_id === workerId);
  const runs = w ? runCount(w) : 0;
  if (now && runs && !await mlConfirm(`Restart worker "${workerId}" now?\nIts ${runs} run${runs === 1 ? "" : "s"} will be requeued and start over elsewhere.`, { confirmLabel: "Restart now" })) return;
  try {
    await apiJSON(`/api/workers/${encodeURIComponent(workerId)}/update`, "POST", now ? { now: true } : {});
  } catch (e) {
    await mlAlert("Failed to update: " + e.message);
  }
  refresh();
}

async function updateAllWorkers() {
  try { await apiJSON("/api/workers/update", "POST", {}); }
  catch (e) { await mlAlert("Failed to update: " + e.message); }
  refresh();
}

function renderAutoUpdate(on) {
  for (const btn of document.querySelectorAll("#autoupdate-toggle button")) {
    btn.classList.toggle("active", (btn.dataset.auto === "on") === !!on);
  }
}

async function setAutoUpdate(on) {
  try { renderAutoUpdate((await apiJSON("/api/scheduler", "PATCH", { auto_update: on })).auto_update); }
  catch (e) { await mlAlert("Failed: " + e.message); }
}

for (const btn of document.querySelectorAll("#autoupdate-toggle button")) {
  btn.addEventListener("click", () => setAutoUpdate(btn.dataset.auto === "on"));
}
document.getElementById("btn-update-all").addEventListener("click", updateAllWorkers);

// An update under way (as _manager_fleet has them); draining is waiting for one.
const UPDATING = ["staging", "switching", "restarting"];

// Whether "Update worker" applies: older code, live or dead, no update under way or waiting.
function canUpdateWorker(w) {
  const status = w.status || "offline";
  return !!w.outdated && (status === "dead" || status === "connected")
    && !UPDATING.includes(w.update) && w.update !== "draining";
}

function runCount(w) {
  return new Set(Object.values(w.gpu_runs || {}).flat().map(r => r.experiment_id + "/" + r.run_id)).size;
}

// The card's line about the worker's code: an update under way, one that
// failed, or code older than the manager's.
function updateNote(w, isLive) {
  const runs = runCount(w);
  const kept = runs === 1 ? "; its run carries on" : runs ? `; its ${runs} runs carry on` : "";
  switch (w.update) {
    case "staging":
    case "switching":
      return `<div class="worker-warning">Switching to the manager's code${kept}.</div>`;
    case "draining":
      return `<div class="worker-warning">Too old to switch in place: it restarts with the manager's code once its ${runs} run${runs === 1 ? " is" : "s are"} done. No new runs start here meanwhile.</div>`;
    case "restarting":
      return `<div class="worker-warning">Restarting with the manager's code.</div>`;
  }
  const failed = w.update_error ? `<div class="worker-error">Last update failed: ${escHtml(w.update_error)}</div>` : "";
  if (!w.outdated || !isLive) return failed;
  return failed + (w.can_switch
    ? `<div class="worker-warning">Runs older mlsweep code than the manager. Updating switches it in place; its runs carry on.</div>`
    : `<div class="worker-warning">Runs mlsweep too old to switch in place. Updating restarts it once its runs are done.</div>`);
}

// ── Worker live controls ───────────────────────────────────────────────────────
async function setWorkerConcurrency(workerId, value) {
  try {
    const res = await apiFetch(`/api/workers/${encodeURIComponent(workerId)}/concurrency`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ max_jobs_per_gpu: value }),
    });
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      await mlAlert("Failed: " + (data.error || res.status));
    }
  } catch (e) {
    await mlAlert("Network error: " + e.message);
  }
}

// ── Scheduler placement ────────────────────────────────────────────────────────
function renderPlacement(placement) {
  for (const btn of document.querySelectorAll("#placement-toggle button")) {
    btn.classList.toggle("active", btn.dataset.placement === placement);
  }
}

async function setPlacement(placement) {
  try {
    const res = await apiFetch("/api/scheduler", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ placement }),
    });
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      await mlAlert("Failed: " + (data.error || res.status));
      return;
    }
    renderPlacement((await res.json()).placement);
  } catch (e) {
    await mlAlert("Network error: " + e.message);
  }
}

for (const btn of document.querySelectorAll("#placement-toggle button")) {
  btn.addEventListener("click", () => setPlacement(btn.dataset.placement));
}

// ── Scheduling pause ───────────────────────────────────────────────────────────
// Paused, the scheduler starts nothing new (on one worker, or anywhere), so
// runs can be placed by hand; running jobs carry on.  Unpausing everywhere
// also lifts each worker's own pause.
let clusterPaused = false;

function renderPause(scheduler) {
  clusterPaused = !!scheduler.paused;
  const btn = document.getElementById("btn-pause");
  btn.textContent = clusterPaused ? "Unpause scheduling" : "Pause scheduling";
  btn.classList.toggle("active", clusterPaused);
  btn.title = clusterPaused
    ? "Start scheduling again everywhere, including on workers paused one by one"
    : "Start no new jobs on any worker, so you can place runs by hand. Running jobs carry on.";
  document.getElementById("pause-banner").classList.toggle("hidden", !clusterPaused);
}

async function setPaused(workerId, paused) {
  try {
    renderPause(await apiJSON(`/api/scheduler/${paused ? "pause" : "unpause"}`, "POST",
                              workerId ? { worker_id: workerId } : {}));
  } catch (e) {
    await mlAlert("Failed: " + e.message);
  }
  await refresh();
}

document.getElementById("btn-pause").addEventListener("click", () => setPaused(null, !clusterPaused));

// ── Workers: GPU pools ────────────────────────────────────────────────────────
// Each card shows every GPU the worker reports.  A GPU is in the pool (the
// scheduler may place runs there) or out of it; an out-of-pool GPU whose runs
// are still going is "draining".  Runs are chips on their GPU: drag one onto
// another GPU, on any worker, to restart it there, or open its menu.  Click
// GPUs to select them, then use the bar under them to drain, remove or return
// several at once.

let lastWorkers = [];
const selectedGpus = new Map();   // worker_id → Set of GPU indices
let dragging = null;              // {expId, runId} while a run chip is dragged
let pendingRender = false;

function gpuState(w, g) {
  const inPool = (w.gpus || []).includes(g);
  const runs = (w.gpu_runs || {})[g] || [];
  if ((w.unhealthy_gpus || []).includes(g)) return "unhealthy";
  if ((w.pending_gpus || []).includes(g)) return "probing";
  if (inPool) return "pool";
  return runs.length ? "draining" : "out";
}

const STATE_LABEL = { pool: "in pool", draining: "draining", out: "out of pool", unhealthy: "unhealthy", probing: "probing" };
// Tile states the user cannot select or toggle: the worker's health probe holds them.
const HELD = new Set(["unhealthy", "probing"]);

function allGpusOf(w) {
  const ids = new Set([...(w.gpus || []), ...(w.unhealthy_gpus || []), ...(w.pending_gpus || []),
                       ...(w.removed_gpus || [])]);
  for (const k of Object.keys(w.gpu_stats || {})) ids.add(+k);
  for (const k of Object.keys(w.gpu_runs || {})) ids.add(+k);
  // GPU indices go into the tiles' HTML, so only plain integers count.
  const nums = new Set([...ids].map(finiteNum).filter(Number.isInteger));
  return [...nums].sort((a, b) => a - b);
}

// The worker's scratch filesystem: " · 120.00 GB free of 1800.00 GB", or "" if unknown.
function scratchSpace(disk) {
  if (!disk || disk.total == null) return "";
  return ` · ${escHtml(fmtSize(disk.free))} free of ${escHtml(fmtSize(disk.total))}`;
}

// Under 5% or 5 GB free.
function scratchLow(disk) {
  if (!disk || disk.total == null) return false;
  return disk.free < 0.05 * disk.total || disk.free < 5 * 1073741824;
}

function jobOf(expId, runId) {
  return inFlight.find(j => j.experiment_id === expId && j.run_id === runId);
}

function elapsedSince(iso) {
  if (!iso) return "";
  const s = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
  return fmtElapsed(s);
}

// "18m left", or "" without an estimate (the script never set total_steps).
function etaText(r) {
  return r.eta_seconds != null ? `~${fmtEta(r.eta_seconds)} left` : "";
}

// When a draining GPU frees up: the latest (max) of its runs' estimates, once
// every run has one.  Empty when none has an estimate, so scripts that never
// set total_steps add no noise.  In-pool GPUs take new runs as old ones end,
// so they never "free up" and get no line.
function gpuFreeHtml(runs) {
  const etas = runs.map(r => r.eta_seconds).filter(e => e != null);
  if (!etas.length) return "";
  const missing = runs.length - etas.length;
  if (missing) {
    return `<div class="gt-free unknown" title="${missing} of its runs ha${missing === 1 ? "s" : "ve"} no estimate: the script did not pass total_steps= to MLSweepLogger">free time unknown</div>`;
  }
  return `<div class="gt-free" title="When its last run ends, at each run's average pace so far">free in ~${fmtEta(Math.max(...etas))}</div>`;
}

// Experiments' readable names (the name it was submitted under, or its new
// one if renamed), for the run chips.  Loaded once, again every 30 s, and
// sooner when a chip names an experiment not seen yet; until then a chip shows
// the ID.
const expNames = new Map();
let expNamesAt = 0, expNamesLoading = false;

async function loadExpNames() {
  if (expNamesLoading) return;
  expNamesLoading = true;
  try {
    const r = await apiFetch("/api/experiments");
    if (!r.ok) return;
    for (const e of await r.json()) expNames.set(e.experiment_id, e.name || e.experiment_id);
    expNamesAt = Date.now();
    renderWorkers(lastWorkers);
  } catch { /* the chips keep the IDs */ } finally {
    expNamesLoading = false;
  }
}

function expNameOf(expId) {
  const age = Date.now() - expNamesAt;
  // An ID the list lacks (a deleted experiment) asks again at most every 5 s.
  if (age > 30000 || (!expNames.has(expId) && age > 5000)) loadExpNames();
  return expNames.get(expId) || expId;
}

function runChip(w, r) {
  const j = jobOf(r.experiment_id, r.run_id);
  const name = j ? runNameHtml(j) : escHtml(r.run_id);
  const live = w.status === "connected";
  const eta = etaText(r);
  const pct = r.total_steps && r.last_step != null ? Math.min(100, Math.max(0, 100 * r.last_step / r.total_steps)) : null;
  const progress = r.last_step != null && r.total_steps != null
    ? `\nStep ${fmtCount(r.last_step)} of ${fmtCount(r.total_steps)}` : "";
  return `<div class="run-chip${j?.status === "dispatched" ? " starting" : ""}" data-act="" ${live ? 'draggable="true"' : ""}
      data-exp="${escHtml(r.experiment_id)}" data-run="${escHtml(r.run_id)}"
      title="${escHtml(r.run_id)} · ${escHtml(r.experiment_id)}${progress}${live ? "\nDrag onto another GPU to restart it there" : ""}">
    <span class="rc-name">${j?.label ? name : breakableHtml(r.run_id)}</span>
    <button class="rc-menu btn-menu" aria-haspopup="true" title="Its pages, requeue or cancel (drag the chip to move it)" ${act("toggleChipMenu", w.worker_id, r.experiment_id, r.run_id)}>⋯</button>
    <span class="rc-meta">
      <span class="rc-exp">${breakableHtml(expNameOf(r.experiment_id))}</span>
      <span class="rc-time">${j?.start_time ? elapsedSince(j.start_time) : j?.status === "dispatched" ? "starting" : ""}${eta ? ` · <span class="rc-eta">${eta}</span>` : ""}</span>
    </span>
    ${pct != null ? `<span class="rc-prog"><i style="width:${pct.toFixed(1)}%"></i></span>` : ""}
  </div>`;
}

// "NVIDIA GeForce RTX 5090" → "RTX 5090"; the full name is in the tooltip.
function shortGpuName(name) {
  return name.replace(/^(NVIDIA|AMD)\s+/i, "").replace(/^(GeForce|Radeon)\s+/i, "").trim();
}

// Worker-reported numbers are coerced here: the tile is HTML, and a string
// in any of them would be markup.
function gpuTile(w, g) {
  g = finiteNum(g);
  if (!Number.isInteger(g)) return "";
  const st = gpuState(w, g);
  const runsRaw = (w.gpu_runs || {})[g];
  const runs = Array.isArray(runsRaw) ? runsRaw : [];
  const stat = (w.gpu_stats || {})[g] || (w.gpu_stats || {})[String(g)];
  const utilRaw = finiteNum(stat?.util_pct);
  const util = utilRaw === null ? null : Math.round(Math.min(100, Math.max(0, utilRaw)));
  const memUsed = finiteNum(stat?.mem_used_mb) ?? -1, memTotal = finiteNum(stat?.mem_total_mb) ?? -1;
  const memPct = memTotal > 0 ? Math.min(100, Math.max(0, Math.round(100 * memUsed / memTotal))) : 0;
  const cap = Math.max(0, Math.floor(finiteNum(w.max_jobs_per_gpu) || 0));
  const pins = (w.pins || []).filter(p => p.gpus.includes(g));
  const live = w.status === "connected";
  const sel = selectedGpus.get(w.worker_id)?.has(g);
  const slots = st === "pool"
    ? (cap ? `<span class="gt-slots${runs.length > cap ? " over" : runs.length === cap ? " full" : ""}" title="${runs.length} of ${cap} jobs on this GPU${runs.length > cap ? " (over the limit: a run was moved here by hand)" : ""}">${runs.length}/${cap}</span>`
           : `<span class="gt-slots${runs.length ? " full" : ""}" title="No per-GPU limit">${runs.length}/∞</span>`)
    : "";
  const toggle = live && !HELD.has(st)
    ? `<label class="gt-switch" title="${st === "pool" ? "Take out of the pool; its runs keep going" : "Put back in the pool"}" data-act="">
         <input type="checkbox" ${st === "pool" ? "checked" : ""} ${act("toggleGpuPool", w.worker_id, g, st === "pool")}><span></span></label>`
    : "";
  const held = st === "unhealthy"
    ? (w.unhealthy_reasons || {})[g] || "Failed the worker's CUDA probe"
    : st === "probing" ? "The worker is still checking this GPU can create a CUDA context" : "";
  return `<div class="gpu-tile st-${st}${sel ? " selected" : ""}" data-worker="${escHtml(w.worker_id)}" data-gpu="${g}"
      ${held ? `title="${escHtml(held)}"` : ""}
      ${live && !HELD.has(st) ? act("toggleGpuSelect", w.worker_id, g) : ""}>
    <div class="gt-head">
      <span class="gt-id">GPU ${g}</span>
      ${stat?.name ? `<span class="gt-name" title="${escHtml(stat.name)}">${escHtml(shortGpuName(stat.name))}</span>` : ""}
      <span class="gt-state">${STATE_LABEL[st]}</span>
      ${slots}
      ${toggle}
    </div>
    <div class="gt-bars">
      <span class="gt-label">%util</span>
      <span class="gt-pct">${util !== null ? util + "%" : "—"}</span>
      <span class="gt-amt"></span>
      <div class="gt-bar"><i style="width:${util ?? 0}%"></i></div>
      <span class="gt-label">%mem</span>
      <span class="gt-pct">${memTotal > 0 ? memPct + "%" : "—"}</span>
      <span class="gt-amt">${memTotal > 0 ? `${(memUsed / 1024).toFixed(1)}/${Math.round(memTotal / 1024)}G` : ""}</span>
      <div class="gt-bar mem"><i style="width:${memPct}%"></i></div>
    </div>
    <div class="gt-runs">
      ${runs.map(r => runChip(w, r)).join("")}
      ${pins.map(p => `<div class="run-chip pinned" title="Starts here next">
          <span class="rc-name">${escHtml(p.run_id)}</span><span class="rc-meta">next here</span></div>`).join("")}
      ${!runs.length && !pins.length ? `<div class="gt-empty">${st === "pool" ? "idle" : st === "out" ? "not used" : ""}</div>` : ""}
      ${st === "draining" && runs.length ? gpuFreeHtml(runs) : ""}
    </div>
  </div>`;
}

function selectionBar(w) {
  const sel = [...(selectedGpus.get(w.worker_id) || [])].filter(g => allGpusOf(w).includes(g)).sort((a, b) => a - b);
  if (!sel.length) return "";
  const states = sel.map(g => gpuState(w, g));
  const runsOn = sel.reduce((n, g) => n + ((w.gpu_runs || {})[g] || []).length, 0);
  const anyIn = states.includes("pool"), anyOut = states.some(s => s === "out" || s === "draining");
  return `<div class="sel-bar">
    <span>GPU${sel.length > 1 ? "s" : ""} ${sel.join(", ")}</span>
    ${anyIn ? `<button class="btn-link" title="Out of the pool; runs on them finish first" ${act("applyGpus", w.worker_id, "drain", sel)}>Drain</button>` : ""}
    ${anyIn || runsOn ? `<button class="btn-link danger" title="Out of the pool now; their runs restart elsewhere" ${act("applyGpus", w.worker_id, "remove", sel)}>Remove now${runsOn ? ` (requeue ${runsOn})` : ""}</button>` : ""}
    ${anyOut ? `<button class="btn-link" ${act("applyGpus", w.worker_id, "add", sel)}>Return to pool</button>` : ""}
    <button class="btn-link" ${act("clearGpuSelect", w.worker_id)}>Clear</button>
  </div>`;
}

function poolSummary(w) {
  const all = allGpusOf(w);
  const n = { pool: 0, draining: 0, out: 0, unhealthy: 0, probing: 0 };
  for (const g of all) n[gpuState(w, g)]++;
  const runs = new Set(Object.values(w.gpu_runs || {}).flat().map(r => r.experiment_id + "/" + r.run_id)).size;
  const parts = [`${n.pool} of ${all.length} GPU${all.length === 1 ? "" : "s"} in pool`];
  if (n.draining) parts.push(`${n.draining} draining`);
  if (n.unhealthy) parts.push(`${n.unhealthy} unhealthy`);
  if (n.probing) parts.push(`${n.probing} probing`);
  parts.push(`${runs} run${runs === 1 ? "" : "s"}`);
  return parts.join(" · ");
}

function renderWorkers(workers) {
  // A disconnected worker is out of the pool; the Connect dialog lists it.
  lastWorkers = workers = workers.filter(w => w.status !== "disconnected");
  const stale = workers.filter(w => w.outdated && w.status === "connected" && !w.update).length;
  const updateAll = document.getElementById("btn-update-all");
  updateAll.classList.toggle("hidden", !stale);
  updateAll.textContent = `Update ${stale} worker${stale === 1 ? "" : "s"}`;
  updateAll.title = "Bring every worker that runs older mlsweep code onto the manager's. Workers that can switch do so in place and their runs carry on; older ones restart once their runs are done.";
  document.getElementById("workers-count").textContent = `(${workers.length})`;
  const grid = document.getElementById("workers-grid");
  // Don't redraw under a drag, an open menu or an input being edited.
  const active = document.activeElement;
  if (dragging || (rowMenu && grid.contains(document.querySelector(".run-chip.menu-open")))
      || (active && active.tagName === "INPUT" && active.type !== "checkbox" && grid.contains(active))) {
    pendingRender = true;
    return;
  }
  pendingRender = false;
  if (!workers.length) {
    grid.innerHTML = `<div class="no-data">No workers connected.</div>`;
    return;
  }

  grid.innerHTML = workers.map(w => {
    const status   = w.status || "offline";
    const isLive   = status === "connected";
    const canUpdate     = canUpdateWorker(w);
    const maxJobs  = w.max_jobs_per_gpu || 0;
    const gpus = allGpusOf(w);

    return `<div class="worker-card${isLive ? "" : " offline"}" data-worker="${escHtml(w.worker_id)}">
      <div class="worker-header">
        <span class="worker-host">${escHtml(w.host)}${w.port ? `:${escHtml(w.port)}` : ""}</span>
        ${badge(status)}
        <span class="worker-summary">${poolSummary(w)}</span>
        ${isLive ? `<label class="jobs-per-gpu" title="Most runs the scheduler puts on one GPU (0 = no limit)">jobs/GPU
          <input class="worker-control-input worker-control-narrow" type="number" min="0" value="${escHtml(maxJobs)}"
            ${act("workerConcurrencyChanged", w.worker_id)}></label>` : ""}
        <button class="btn-link btn-manage" aria-haspopup="true" title="Pause, pool, update, disconnect" ${act("toggleWorkerMenu", w.worker_id)}>⋯</button>
      </div>
      ${w.last_error ? `<div class="worker-error">${escHtml(w.last_error)}</div>` : ""}
      ${w.paused ? `<div class="worker-warning">Scheduling is paused on this worker. No new jobs start here until you unpause; running jobs carry on.</div>` : ""}
      ${updateNote(w, isLive)}
      ${isLive && scratchLow(w.scratch_disk) ? `<div class="worker-warning">The scratch disk is nearly full: ${escHtml(fmtSize(w.scratch_disk.free))} free. Runs that write there may fail.</div>` : ""}
      ${gpus.length ? `<div class="gpu-grid">${gpus.map(g => gpuTile(w, g)).join("")}</div>` : `<div class="no-data">No GPUs reported.</div>`}
      ${isLive ? selectionBar(w) : ""}
      <div class="worker-actions">
        <div class="worker-detail">
          ${w.remote_dir  ? `<div><span>dir</span> ${escHtml(w.remote_dir)}</div>` : ""}
          ${w.venv        ? `<div><span>venv</span> ${escHtml(w.venv)}</div>` : ""}
          ${w.ssh_key     ? `<div><span>key</span> ${escHtml(w.ssh_key)}</div>` : ""}
          ${w.tunnel      ? `<div><span>via</span> SSH tunnel</div>` : ""}
          ${w.scratch_dir ? `<div><span>scratch</span> ${escHtml(w.scratch_dir)}${scratchSpace(w.scratch_disk)}</div>` : ""}
        </div>
        <span class="worker-actions-buttons">
          <span class="worker-last-seen">${w.last_seen ? relTime(w.last_seen) : ""}</span>
          ${canUpdate ? `<button class="btn-update" title="${w.can_switch || !isLive ? `Bring ${escHtml(w.host)} onto this manager's mlsweep code` : "Restart it with this manager's code once its runs are done"}" ${act("updateWorker", w.worker_id, false)}>Update worker</button>` : ""}
          <button class="btn-disconnect" title="Remove this worker from the pool" ${act("disconnectWorker", w.worker_id)}>Disconnect</button>
        </span>
      </div>
    </div>`;
  }).join("");
}

// ── GPU pool actions ──────────────────────────────────────────────────────────

async function patchDevices(workerId, body) {
  try { await apiJSON(`/api/workers/${encodeURIComponent(workerId)}/devices`, "PATCH", body); }
  catch (e) { await mlAlert("Failed: " + e.message); }
  await refresh();
}

function toggleGpuSelect(workerId, g) {
  let set = selectedGpus.get(workerId);
  if (!set) selectedGpus.set(workerId, set = new Set());
  if (set.has(g)) set.delete(g); else set.add(g);
  renderWorkers(lastWorkers);
}

function clearGpuSelect(workerId) {
  selectedGpus.delete(workerId);
  renderWorkers(lastWorkers);
}

// The switch on a tile: out of the pool lets runs finish (nothing is killed).
function toggleGpuPool(workerId, g, inPool) {
  patchDevices(workerId, inPool ? { drain: [g] } : { add: [g] });
}

async function applyGpus(workerId, how, gpus) {
  const w = lastWorkers.find(x => x.worker_id === workerId);
  if (how === "remove") {
    const n = gpus.reduce((k, g) => k + ((w?.gpu_runs || {})[g] || []).length, 0);
    if (n && !await mlConfirm(`Requeue the ${n} run${n === 1 ? "" : "s"} on GPU ${gpus.join(", ")}?\n`
        + "They stop now and restart on other GPUs, from scratch unless the script resumes from a checkpoint.",
        { confirmLabel: "Remove and requeue" })) return;
  }
  selectedGpus.delete(workerId);
  await patchDevices(workerId, { [how]: gpus });
}

function toggleWorkerMenu(workerId) {
  toggleMenu(this, `worker:${workerId}`, workerItems(workerId));
}

// The worker's pool changes; withLifecycle adds Update and Disconnect, which
// the card shows as buttons of their own.
function workerItems(workerId, withLifecycle = false) {
  const w = lastWorkers.find(x => x.worker_id === workerId);
  const all = w ? allGpusOf(w) : [];
  const live = w?.status === "connected";
  const items = [];
  if (w) items.push(w.paused
    ? { label: "Unpause scheduling here", act: act("setPaused", workerId, false) }
    : { label: "Pause scheduling here", title: "Start no new jobs here; running jobs carry on", act: act("setPaused", workerId, true) });
  if (live) {
    const inPool = all.filter(g => gpuState(w, g) === "pool");
    const outPool = all.filter(g => ["out", "draining"].includes(gpuState(w, g)));
    if (inPool.length) items.push({ label: "Drain all GPUs", title: "Nothing new starts here; runs finish", act: act("applyGpus", workerId, "drain", inPool) });
    if (outPool.length) items.push({ label: "Return all GPUs to the pool", act: act("applyGpus", workerId, "add", outPool) });
  }
  if (items.length > 1) items[1].divider = true;
  if (withLifecycle && w) {
    const more = [];
    if (canUpdateWorker(w)) more.push({ label: "Update worker", act: act("updateWorker", workerId, false) });
    if (live && w.outdated && !w.can_switch && !UPDATING.includes(w.update)) more.push({ label: `Restart now with the new code${runCount(w) ? ` (requeue ${runCount(w)})` : ""}`, danger: true, act: act("updateWorker", workerId, true) });
    more.push({ label: "Disconnect", act: act("disconnectWorker", workerId), danger: true });
    more.push({ label: "Copy worker ID", act: act("copyText", workerId, "Copied the worker ID") });
    return joinMenus(items, more);
  }
  return items;
}


// One GPU's own pool changes, for a right-click on its tile.
function gpuItems(w, g) {
  const st = gpuState(w, g);
  if (w.status !== "connected") return [];
  if (HELD.has(st)) return [{ label: `GPU ${g} is ${STATE_LABEL[st].toLowerCase()}`, disabled: true,
                              title: st === "unhealthy" ? (w.unhealthy_reasons || {})[g] || "" : "" }];
  const runs = ((w.gpu_runs || {})[g] || []).length;
  const sel = selectedGpus.get(w.worker_id)?.has(g);
  const items = [];
  if (st === "pool") {
    items.push({ label: `Drain GPU ${g}`, title: "Nothing new starts here; its runs finish", act: act("applyGpus", w.worker_id, "drain", [g]) });
    items.push({ label: `Remove GPU ${g} now${runs ? ` (requeue ${runs})` : ""}`, danger: true,
                 title: "Out of the pool now; its runs restart elsewhere", act: act("applyGpus", w.worker_id, "remove", [g]) });
  } else {
    items.push({ label: `Return GPU ${g} to the pool`, act: act("applyGpus", w.worker_id, "add", [g]) });
  }
  items.push({ label: sel ? "Deselect" : "Select", title: "Select several GPUs to change them together",
               act: act("toggleGpuSelect", w.worker_id, g), divider: true });
  return items;
}

// ── Moving runs ───────────────────────────────────────────────────────────────

async function reschedule(expId, runId, workerId, gpus) {
  const body = workerId ? { worker_id: workerId, ...(gpus ? { gpus } : {}) } : {};
  try {
    await apiJSON(`/api/jobs/${encodeURIComponent(runId)}/reschedule?experiment_id=${encodeURIComponent(expId)}`, "POST", body);
  } catch (e) { await mlAlert("Could not move the run: " + e.message); }
  await refresh();
}

async function moveRunTo(expId, runId, workerId, g) {
  const j = jobOf(expId, runId);
  const w = lastWorkers.find(x => x.worker_id === workerId);
  const there = ((w?.gpu_runs || {})[g] || []).length;
  const cap = w?.max_jobs_per_gpu || 0;
  const share = cap && there >= cap ? `\nGPU ${g} already has ${there} run${there === 1 ? "" : "s"}; this one will share it.` : "";
  if (!await mlConfirm(`Restart ${j?.label || runId} on ${workerId} GPU ${g}?\n`
      + `It stops now and starts again there, from scratch unless the script resumes from a checkpoint.${share}`,
      { confirmLabel: "Move run" })) return;
  await reschedule(expId, runId, workerId, [g]);
}

async function requeueRun(expId, runId) {
  const j = jobOf(expId, runId);
  if (!await mlConfirm(`Requeue ${j?.label || runId}?\nIt stops now and the scheduler starts it again wherever there is room.`,
      { confirmLabel: "Requeue" })) return;
  await reschedule(expId, runId, null, null);
}

function toggleChipMenu(workerId, expId, runId) {
  const chip = this.closest(".run-chip");
  chip?.classList.add("menu-open");
  toggleMenu(this, `chip:${expId}/${runId}`, chipItems(workerId, expId, runId));
}

// A run chip: Requeue and Copy ID, the run's View items, then Cancel.
// Moving it to another GPU is a drag onto that GPU's tile.
function chipItems(workerId, expId, runId) {
  const view = MLViews.runItems(expId, runId, { codeFiles: jobOf(expId, runId)?.code_files });
  return [
    { label: "Requeue anywhere", act: act("requeueRun", expId, runId) },
    { label: "Copy run ID", act: act("copyText", runId, "Copied the run ID") },
    ...view.map((it, i) => i ? it : { ...it, divider: true }),
    { label: "Cancel run", act: act("cancelInFlight", expId, runId), danger: true, divider: true },
  ];
}

// Right-click a run chip, a GPU tile or the rest of a worker card.
bindRowContextMenu(document.getElementById("workers-grid"), ".run-chip[data-run], .gpu-tile, .worker-card", el => {
  const card = el.closest(".worker-card");
  const w = lastWorkers.find(x => x.worker_id === card?.dataset.worker);
  if (!w) return null;
  if (el.classList.contains("run-chip")) {
    el.classList.add("menu-open");
    const { exp, run } = el.dataset;
    return [`ctxchip:${exp}/${run}`, chipItems(w.worker_id, exp, run)];
  }
  if (el.classList.contains("gpu-tile")) {
    const items = gpuItems(w, +el.dataset.gpu);
    if (items.length) return [`ctxgpu:${w.worker_id}/${el.dataset.gpu}`, items];
  }
  return [`ctxworker:${w.worker_id}`, workerItems(w.worker_id, true)];
});

// Drag a run chip onto a GPU tile in the pool.
const grid = document.getElementById("workers-grid");
grid.addEventListener("dragstart", e => {
  const chip = e.target.closest?.(".run-chip[draggable]");
  if (!chip) return;
  dragging = { expId: chip.dataset.exp, runId: chip.dataset.run, from: chip.closest(".gpu-tile") };
  e.dataTransfer.effectAllowed = "move";
  e.dataTransfer.setData("text/plain", chip.dataset.run);
  chip.classList.add("dragging");
  document.body.classList.add("dragging-run");
});
grid.addEventListener("dragend", () => {
  dragging = null;
  document.body.classList.remove("dragging-run");
  grid.querySelectorAll(".drop-ok, .dragging").forEach(el => el.classList.remove("drop-ok", "dragging"));
  if (pendingRender) renderWorkers(lastWorkers);
});
function dropTarget(e) {
  const tile = e.target.closest?.(".gpu-tile.st-pool");
  return tile && dragging && tile !== dragging.from ? tile : null;
}
grid.addEventListener("dragover", e => {
  const tile = dropTarget(e);
  grid.querySelectorAll(".drop-ok").forEach(el => { if (el !== tile) el.classList.remove("drop-ok"); });
  if (!tile) return;
  e.preventDefault();
  tile.classList.add("drop-ok");
});
grid.addEventListener("drop", e => {
  const tile = dropTarget(e);
  if (!tile) return;
  e.preventDefault();
  const { expId, runId } = dragging;
  moveRunTo(expId, runId, tile.dataset.worker, +tile.dataset.gpu);
});
// The chip menu closed (rowmenu.js closes on any click, Esc or right-click
// elsewhere): let refreshes redraw.
function releaseChips() {
  setTimeout(() => {
    if (!rowMenu || !rowMenu.dataset.for.includes("chip:")) {
      grid.querySelectorAll(".run-chip.menu-open").forEach(c => c.classList.remove("menu-open"));
      if (pendingRender) renderWorkers(lastWorkers);
    }
  }, 0);
}
document.addEventListener("click", releaseChips);
document.addEventListener("keydown", e => { if (e.key === "Escape") releaseChips(); });
document.addEventListener("contextmenu", releaseChips);

// ── Sortable job tables ────────────────────────────────────────────────────────
// A click on a column header sorts by it, ascending; a second click, descending;
// a third, back to the table's own order (the queue's is the scheduler's).  Each
// table remembers its choice.  Blank values (no ETA, a held run's place) go last
// either way, and ties keep the table's own order (see sortByKey).

function sortState(table) {
  const st = MLPrefs.get(`system_sort_${table}`);
  return st && typeof st.key === "string" && (st.dir === 1 || st.dir === -1) ? st : { key: null, dir: 1 };
}

function sortRows(rows, keyFns, st) {
  const key = keyFns[st.key];
  return key ? sortByKey(rows, key, st.dir) : rows;
}

function markSortHeaders(table, st) {
  for (const th of document.querySelectorAll(`#${table}-head th[data-sort]`)) {
    if (th.dataset.sort === st.key) th.setAttribute("aria-sort", st.dir === 1 ? "ascending" : "descending");
    else th.removeAttribute("aria-sort");
  }
}

function bindSortHeaders(table, rerender) {
  document.getElementById(`${table}-head`).addEventListener("click", e => {
    const th = e.target.closest("th[data-sort]");
    if (!th) return;
    const st = sortState(table), key = th.dataset.sort;
    const next = st.key !== key ? { key, dir: 1 } : st.dir === 1 ? { key, dir: -1 } : { key: null, dir: 1 };
    if (next.key) MLPrefs.set(`system_sort_${table}`, next); else MLPrefs.remove(`system_sort_${table}`);
    rerender();
  });
}

function secondsSince(iso) {
  return iso ? Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000) : null;
}

// ── Render in-flight jobs ──────────────────────────────────────────────────────
let inFlight = [];

const INFLIGHT_SORT = {
  run: j => j.label || j.run_id,
  exp: j => j.experiment_id,
  status: j => j.status,
  worker: j => j.worker_id,
  gpus: j => { const ids = JSON.parse(j.dispatched_gpu_ids || "[]"); return ids.length ? Math.min(...ids) : null; },
  eta: j => j.eta_seconds,
  elapsed: j => j.elapsed ?? secondsSince(j.start_time),
};

// A running run's time left, with its step progress in the tooltip; a dash
// without an estimate.
function inFlightEtaHtml(j) {
  if (j.eta_seconds == null) return "—";
  const tip = j.last_step != null && j.total_steps != null
    ? `Step ${fmtCount(j.last_step)} of ${fmtCount(j.total_steps)}, at its average pace so far` : "At its average pace so far";
  return `<span title="${escHtml(tip)}">~${fmtEta(j.eta_seconds)}</span>`;
}

// An ID as HTML that wraps between its parts (after _ - . / : by default)
// rather than mid-word.  The cell's overflow-wrap still breaks a part too long
// for its column.
function breakableHtml(s, seps = /([_\-./:])/) {
  return String(s).split(seps).map((p, i) => i % 2 ? escHtml(p) + "<wbr>" : escHtml(p)).join("");
}

// runNameHtml, with the run ID breakable.
function runNameBreakableHtml(j) {
  if (!j.label) return breakableHtml(j.run_id);
  return `${escHtml(j.label)} <span style="color:var(--text-muted);font-size:9px">${breakableHtml(j.run_id)}</span>`;
}

// A worker's host, breakable only after the user@.
function workerHostHtml(workerId) {
  return workerId ? breakableHtml(workerId.split(":")[0], /(@)/) : "—";
}

function renderInFlight(jobs) {
  inFlight = jobs;
  const tbody = document.getElementById("inflight-tbody");
  document.getElementById("inflight-count").textContent = `(${jobs.length})`;
  const st = sortState("inflight");
  markSortHeaders("inflight", st);
  if (!jobs.length) {
    tbody.innerHTML = `<tr><td colspan="9" class="no-data">No jobs currently running.</td></tr>`;
    return;
  }
  tbody.innerHTML = sortRows(jobs, INFLIGHT_SORT, st).map(j => `<tr data-exp-id="${escHtml(j.experiment_id)}" data-run-id="${escHtml(j.run_id)}">
    <td></td>
    <td class="mono id-cell">${runNameBreakableHtml(j)}</td>
    <td class="mono id-cell">${breakableHtml(j.experiment_id || "—")}</td>
    <td>${badge(j.status)}</td>
    <td class="mono id-cell">${workerHostHtml(j.worker_id)}</td>
    <td class="mono">${j.dispatched_gpu_ids ? escHtml(JSON.parse(j.dispatched_gpu_ids || "[]").join(",")) : "—"}</td>
    <td>${inFlightEtaHtml(j)}</td>
    <td>${j.elapsed != null ? fmtElapsed(j.elapsed) : elapsedSince(j.start_time) || "—"}</td>
    <td class="actions-cell"><div class="actions">
      <button class="btn-link btn-menu" aria-haspopup="true" title="Results, Artifacts, Logs, Notes" ${act("toggleRunView", j.experiment_id, j.run_id, j.code_files ?? null)}>View ▾</button>
      <button class="btn-link btn-manage" aria-haspopup="true" title="Rename or cancel" ${act("toggleInFlightMenu", j.experiment_id, j.run_id)}>Manage</button>
    </div></td>
  </tr>`).join("");
}

// Every in-flight run is dispatched or running, so Manage offers what applies
// to an active run.  Moving and deleting wait until it finishes.
function toggleInFlightMenu(expId, runId) {
  toggleMenu(this, `run:${expId}/${runId}`, inFlightItems(expId, runId));
}

function inFlightItems(expId, runId) {
  return [
    { label: "Rename…", act: act("renameInFlight", expId, runId) },
    { label: "Cancel", act: act("cancelInFlight", expId, runId), danger: true },
  ];
}

bindRowContextMenu(document.getElementById("inflight-tbody"), "tr[data-run-id]", row => {
  const { expId, runId } = row.dataset;
  return [`ctx:${expId}/${runId}`, joinMenus(MLViews.runItems(expId, runId, { codeFiles: jobOf(expId, runId)?.code_files }),
    [{ label: "Copy run ID", act: act("copyText", runId, "Copied the run ID") }, ...inFlightItems(expId, runId)])];
});

async function renameInFlight(expId, runId) {
  const job = inFlight.find(j => j.experiment_id === expId && j.run_id === runId);
  if (await mlRenameRun(expId, runId, job?.label) !== undefined) await refresh();
}

async function cancelInFlight(expId, runId) {
  if (!await mlConfirm(`Cancel run ${runId}?`, { confirmLabel: "Cancel run", cancelLabel: "Keep running" })) return;
  await postRunAction(expId, runId, "cancel");
  await refresh();
}

// ── Render the job queue ───────────────────────────────────────────────────────
// Pending runs in the order the scheduler takes them (priority, then submit
// time).  Its columns line up with the in-flight table's: priority under the
// worker, and when it starts under the ETA.  A paused experiment's runs keep their place but are held.
const QUEUE_LIMIT = 200;
let queued = [];
let schedulerPaused = false;

// A rough guess at when each queued run starts, in seconds from now (0 = as
// soon as the scheduler next looks), or null when there is no guess.  It walks
// the queue in order and gives each run the soonest time its gpus_per_run GPUs
// on one worker have a free slot.  A slot frees when its run's ETA runs out, so
// a slot whose run has no ETA, or that a queued run took (its length is not
// known yet), never frees.  It ignores pins, placement and multi-node runs, and
// counts only in-pool GPUs on connected, unpaused workers.
function startEstimates(workers, jobs, pausedExps, paused) {
  const out = new Map();
  if (paused) return out;
  // worker → GPU → free times of its slots; unlimited GPUs always have a free slot.
  const pools = workers.filter(w => w.status === "connected" && !w.paused).map(w => {
    const cap = w.max_jobs_per_gpu || 0;
    return (w.gpus || []).map(g => {
      const runs = (w.gpu_runs || {})[g] || [];
      const slots = runs.map(r => r.eta_seconds ?? Infinity);
      if (!cap) return { unlimited: true, slots: [0] };
      while (slots.length < cap) slots.push(0);
      slots.sort((a, b) => a - b);
      return { unlimited: false, slots };
    });
  });
  for (const j of jobs) {
    if (pausedExps.has(j.experiment_id)) continue;
    const need = j.gpus_per_run;
    if (!need || j.nodes_per_run > 1) continue;
    let best = null;
    for (const gpus of pools) {
      if (gpus.length < need) continue;
      const pick = [...gpus].sort((a, b) => a.slots[0] - b.slots[0]).slice(0, need);
      const at = pick[need - 1].slots[0];
      if (best === null || at < best.at) best = { at, pick };
    }
    if (!best || best.at === Infinity) continue;
    out.set(j, best.at);
    for (const g of best.pick) {
      if (g.unlimited) continue;
      g.slots[0] = Infinity;
      g.slots.sort((a, b) => a - b);
    }
  }
  return out;
}

function startsInHtml(s, held) {
  if (held) return "—";
  if (s == null) return `<span title="No estimate: a run it waits on has no ETA (its script did not pass total_steps=), or no worker has enough GPUs in the pool">—</span>`;
  const tip = "Rough: when enough GPUs on one worker free up, from the running runs' ETAs. Pins and placement can change it.";
  return `<span title="${escHtml(tip)}">${s <= 0 ? "next" : "~" + fmtEta(s)}</span>`;
}

// The queue's rows carry what render works out from their order: the place in
// line and the start estimate.
const QUEUE_SORT = {
  pos: r => r.pos,
  run: r => r.j.label || r.j.run_id,
  exp: r => r.j.experiment_id,
  status: r => r.held ? "held" : r.j.retry_count ? "retry" : "pending",
  priority: r => r.j.priority,
  gpus: r => r.j.gpus_per_run * Math.max(1, r.j.nodes_per_run || 1),
  starts: r => r.held ? null : r.start,
  queued: r => secondsSince(r.j.submit_time),
};
let lastQueue = null;   // renderQueue's arguments, to sort again on a header click

function renderQueue(jobs, total, pausedExps) {
  queued = jobs;
  lastQueue = [jobs, total, pausedExps];
  const tbody = document.getElementById("queue-tbody");
  document.getElementById("queue-count").textContent = `(${total})`;
  const st = sortState("queue");
  markSortHeaders("queue", st);
  const more = document.getElementById("queue-more");
  more.classList.toggle("hidden", total <= jobs.length);
  more.textContent = total > jobs.length ? `Showing the first ${jobs.length} of ${total}.` : "";
  if (!jobs.length) {
    tbody.innerHTML = `<tr><td colspan="9" class="no-data">The queue is empty.</td></tr>`;
    return;
  }
  const starts = startEstimates(lastWorkers, jobs, pausedExps, schedulerPaused);
  // Places in line come from the scheduler's order, before any sort.
  let n = 0;
  const rows = jobs.map(j => {
    const held = pausedExps.has(j.experiment_id);
    return { j, held, pos: held ? null : ++n, start: starts.get(j) };
  });
  tbody.innerHTML = sortRows(rows, QUEUE_SORT, st).map(({ j, held, pos, start }) => {
    const gpus = j.gpus_per_run === 0 ? "CPU" : j.nodes_per_run > 1 ? `${j.gpus_per_run} × ${j.nodes_per_run} nodes` : String(j.gpus_per_run);
    const status = held ? badge("paused", "held")
      : j.retry_count ? badge("pending", `retry ${j.retry_count}`) : badge("pending");
    return `<tr class="${held ? "held" : ""}" data-exp-id="${escHtml(j.experiment_id)}" data-run-id="${escHtml(j.run_id)}"${held ? ' title="Its experiment is paused; resume it to schedule this run"' : ""}>
    <td class="mono">${pos ?? "—"}</td>
    <td class="mono id-cell">${runNameBreakableHtml(j)}</td>
    <td class="mono id-cell">${breakableHtml(j.experiment_id || "—")}</td>
    <td>${status}</td>
    <td class="mono">${j.priority}</td>
    <td class="mono">${escHtml(gpus)}</td>
    <td>${startsInHtml(start, held)}</td>
    <td>${elapsedSince(j.submit_time) || "—"}</td>
    <td class="actions-cell"><div class="actions">
      <button class="btn-link btn-menu" aria-haspopup="true" title="Results, Artifacts, Logs, Notes" ${act("toggleRunView", j.experiment_id, j.run_id, j.code_files ?? null)}>View ▾</button>
      <button class="btn-link btn-manage" aria-haspopup="true" title="Rename or cancel" ${act("toggleQueuedMenu", j.experiment_id, j.run_id)}>Manage</button>
    </div></td>
  </tr>`;
  }).join("");
}

bindSortHeaders("inflight", () => renderInFlight(inFlight));
bindSortHeaders("queue", () => { if (lastQueue) renderQueue(...lastQueue); });

function queuedItems(expId, runId) {
  return [
    { label: "Rename…", act: act("renameQueued", expId, runId) },
    { label: "Cancel", act: act("cancelQueued", expId, runId), danger: true },
  ];
}

function toggleQueuedMenu(expId, runId) {
  toggleMenu(this, `queued:${expId}/${runId}`, queuedItems(expId, runId));
}

bindRowContextMenu(document.getElementById("queue-tbody"), "tr[data-run-id]", row => {
  const { expId, runId } = row.dataset;
  const job = queued.find(j => j.experiment_id === expId && j.run_id === runId);
  return [`qctx:${expId}/${runId}`, joinMenus(MLViews.runItems(expId, runId, { codeFiles: job?.code_files }),
    [{ label: "Copy run ID", act: act("copyText", runId, "Copied the run ID") }, ...queuedItems(expId, runId)])];
});

async function renameQueued(expId, runId) {
  const job = queued.find(j => j.experiment_id === expId && j.run_id === runId);
  if (await mlRenameRun(expId, runId, job?.label) !== undefined) await refresh();
}

async function cancelQueued(expId, runId) {
  if (!await mlConfirm(`Cancel queued run ${runId}?`, { confirmLabel: "Cancel run", cancelLabel: "Keep it" })) return;
  await postRunAction(expId, runId, "cancel");
  await refresh();
}


// ── Poll ──────────────────────────────────────────────────────────────────────
let refreshSeq = 0;
async function refresh() {
  const seq = ++refreshSeq;
  try {
    const responses = await Promise.all([
      apiFetch("/api/workers"),
      apiFetch("/api/jobs?status=running"),
      apiFetch("/api/jobs?status=dispatched"),
      apiFetch("/api/scheduler"),
      apiFetch(`/api/jobs?status=pending&limit=${QUEUE_LIMIT}`),
      apiFetch("/api/experiments?status=paused"),
      apiFetch("/api/health"),
    ]);
    if (seq !== refreshSeq) return;   // a newer refresh owns the page now
    if (!responses.every(r => r.ok)) {
      setConnStatus("disconnected");
      return;
    }
    const [workers, running, dispatched, scheduler, pending, paused, health] =
      await Promise.all(responses.map(r => r.json()));
    if (seq !== refreshSeq) return;

    // The two job queries are separate snapshots.  A run that changed status
    // between them can appear in both (or neither); keep one row per run and
    // prefer the later state.
    const byRun = new Map();
    for (const j of [...running, ...dispatched]) {
      const key = `${j.experiment_id}\u0000${j.run_id}`;
      const old = byRun.get(key);
      if (!old || (old.status === "dispatched" && j.status === "running")) byRun.set(key, j);
    }

    setConnStatus("connected");
    renderPlacement(scheduler.placement);
    renderAutoUpdate(scheduler.auto_update);
    renderPause(scheduler);
    schedulerPaused = !!scheduler.paused;
    renderInFlight([...byRun.values()]);   // first: the worker cards name runs from it
    renderWorkers(workers);
    renderQueue(pending, Math.max(health.jobs_pending, pending.length), new Set(paused.map(e => e.experiment_id)));
  } catch (e) {
    if (seq === refreshSeq) setConnStatus("disconnected");
  }
}

refresh().finally(() => MLChrome.ready());   // the worker cards and tables appear together
// A hidden tab skips the poll (seven requests); it catches up when shown.
setInterval(() => { if (!document.hidden) refresh(); }, 5000);
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });

// ── Storage cleanup ───────────────────────────────────────────────────────────
function renderGc(plan, done) {
  const box = document.getElementById("gc-box");
  const db = plan.database;
  const objects = plan.objects || { count: 0, bytes: 0 };
  const items = [...plan.directories, ...plan.artifact_files];
  if (objects.count) items.push({ path: `store/objects (${objects.count} stored file${objects.count === 1 ? "" : "s"})`,
                                  reason: "no code snapshot lists them", bytes: objects.bytes });
  const rows = db.metric_rows + db.log_rows + db.job_node_rows + plan.artifact_rows;
  let html = `<div class="gc-sum"><b>${done ? "Deleted" : "Can free"} ${fmtSize(plan.bytes)}</b> in ${items.length} path${items.length === 1 ? "" : "s"}` +
    `, plus ${rows} database record${rows === 1 ? "" : "s"} (${db.metric_rows} metric, ${db.log_rows} log, ${db.job_node_rows} run-node, ` +
    `${plan.artifact_rows} code).${done ? " Database compacted." : ""}</div>`;
  if (items.length) {
    html += "<table>" + items.slice(0, 300).map(it =>
      `<tr><td>${escHtml(it.path)}</td><td class="why">${escHtml(it.reason)}</td><td class="num">${fmtSize(it.bytes)}</td></tr>`).join("") + "</table>";
    if (items.length > 300) html += `<div class="gc-sum">… and ${items.length - 300} more</div>`;
  } else if (!rows) html += `<div class="no-data">Nothing to clean up.</div>`;
  box.innerHTML = html;
  document.getElementById("gc-run").disabled = done || (!items.length && !rows);
}
let gcBusy = false;
async function runGc(dryRun) {
  // A scan that finishes after a delete would redraw the deleted plan and
  // re-enable the delete button; only one cleanup request at a time.
  if (gcBusy) return;
  if (!dryRun && !(await mlConfirm("Delete everything listed? This cannot be undone.", { confirmLabel: "Delete" }))) return;
  gcBusy = true;
  const btn = document.getElementById(dryRun ? "gc-scan" : "gc-run");
  btn.disabled = true; const label = btn.textContent; btn.textContent = dryRun ? "Scanning…" : "Deleting…";
  try {
    const r = await apiFetch("/api/gc", { method: "POST", headers: { "Content-Type": "application/json" },
                                          body: JSON.stringify({ dry_run: dryRun }) });
    const plan = await r.json();
    if (!r.ok) throw new Error(plan.error || r.status);
    renderGc(plan, !dryRun);
  } catch (e) { await mlAlert("Cleanup failed: " + e.message); }
  finally { gcBusy = false; btn.textContent = label; if (dryRun) btn.disabled = false; }
}
document.getElementById("gc-scan").onclick = () => runGc(true);
document.getElementById("gc-run").onclick = () => runGc(false);

bindActions({
  disconnectWorker, updateWorker, toggleRunView, toggleInFlightMenu, renameInFlight, cancelInFlight,
  toggleQueuedMenu, renameQueued, cancelQueued,
  toggleGpuSelect, clearGpuSelect, applyGpus, toggleWorkerMenu, toggleChipMenu, moveRunTo, requeueRun, copyText,
  setPaused,
});
bindActions({
  toggleGpuPool(workerId, g, inPool) { toggleGpuPool(workerId, g, inPool); },
  workerConcurrencyChanged(workerId) { setWorkerConcurrency(workerId, +this.value).then(refresh); },
}, "change");
