// Step timer for running runs: the newest step (of total_steps, when the
// script told its logger), the logger's seconds per step, a live count of
// seconds since the step last advanced, and the time left.  The jobs API seeds
// it (last_step, step_age_seconds, step_seconds, total_steps, eta_seconds); the
// experiment WebSocket's metric events keep it current.  The manager computes
// the estimate; between updates it counts down here.
// MLStepTimer.mount(el, () => runId) fills *el* once a second.
const MLStepTimer = (() => {
  // run_id → { step, secs, at, total, eta, etaAt }
  // (at: Date.now() when step advanced; eta: seconds left as of etaAt)
  const runs = new Map();
  const mounts = [];

  // The step numbers come from the run's logger and end up in HTML, so
  // anything that isn't a finite number reads as unknown.
  const num = v => {
    if (v == null || v === "" || typeof v === "boolean") return null;
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  };

  function seed(job) {
    const step = num(job.last_step);
    if (step == null) return;
    const prev = runs.get(job.run_id);
    if (prev && prev.step >= step) {   // the WebSocket is already ahead
      if (prev.total == null) prev.total = num(job.total_steps);
      return;
    }
    runs.set(job.run_id, {
      step,
      secs: num(job.step_seconds),
      at: Date.now() - (num(job.step_age_seconds) || 0) * 1000,
      total: num(job.total_steps),
      eta: num(job.eta_seconds),
      etaAt: Date.now(),
    });
  }

  function onMetric(evt) {
    const step = num(evt.step);
    const prev = runs.get(evt.run_id);
    if (step == null && !prev) return;
    const secs = num(evt.step_seconds) ?? prev?.secs ?? null;
    const r = !prev || (step != null && step > prev.step) ? { step, at: Date.now() } : prev;
    r.secs = secs;
    r.total = num(evt.total_steps) ?? prev?.total ?? null;
    // An older manager sends no estimate: keep counting down the last one.
    if ("eta_seconds" in evt) { r.eta = num(evt.eta_seconds); r.etaAt = Date.now(); }
    else if (r !== prev) { r.eta = prev?.eta ?? null; r.etaAt = prev?.etaAt ?? Date.now(); }
    runs.set(evt.run_id, r);
    tick(evt.run_id);
  }

  // Seconds left now, counted down from the manager's last estimate.
  function etaNow(r) {
    return r.eta == null ? null : Math.max(0, r.eta - (Date.now() - r.etaAt) / 1000);
  }

  function clear() { runs.clear(); tick(); }

  function fmtSecs(s) {
    if (s < 1) return `${s.toFixed(3)} s`;
    if (s < 10) return `${s.toFixed(2)} s`;
    if (s < 120) return `${s.toFixed(1)} s`;
    return fmtAge(s);
  }
  function fmtAge(s) {
    s = Math.floor(s);
    if (s < 60) return `${s}s`;
    if (s < 3600) return `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s`;
    return `${Math.floor(s / 3600)}h ${String(Math.floor(s / 60) % 60).padStart(2, "0")}m`;
  }

  function html(runId) {
    const r = runs.get(runId);
    if (!r) return `<span class="st-wait">waiting for the first step…</span>`;
    const age = (Date.now() - r.at) / 1000;
    // Late when the gap is well past the usual step time (or a minute when that is unknown).
    const late = age > Math.max(30, 3 * (r.secs || 20));
    const pct = r.total ? Math.min(100, Math.max(0, 100 * r.step / r.total)) : null;
    const step = `<b>${r.step.toLocaleString()}</b>`
      + (r.total != null ? `<span class="st-of">/ ${r.total.toLocaleString()}</span>` : "")
      + (pct != null ? `<span class="st-bar" title="${pct.toFixed(1)}% of the steps"><i style="width:${pct.toFixed(1)}%"></i></span>` : "");
    const eta = etaNow(r);
    const left = r.total == null
      ? `<span class="st-item st-none" title="No estimate: the script did not tell its logger where the run ends. Pass total_steps= to MLSweepLogger.">no ETA</span>`
      : `<span class="st-item"${eta == null ? ` title="Estimating: waiting for the step to advance"` : ` title="At the run's average pace so far"`}><span class="st-k">left</span><b>${eta == null ? "—" : "~" + fmtEta(eta)}</b></span>`;
    return `<span class="st-item"><span class="st-k">step</span>${step}</span>`
      + `<span class="st-item"><span class="st-k">per step</span><b>${r.secs != null ? fmtSecs(r.secs) : "—"}</b></span>`
      + `<span class="st-item${late ? " st-late" : ""}"><span class="st-k">since last step</span><b>${fmtAge(age)}</b></span>`
      + left;
  }

  // Redraw the mounts, or only those showing *onlyRun* (a metric arrived for it).
  function tick(onlyRun) {
    for (const m of mounts) {
      const id = m.runId();
      if (onlyRun !== undefined && id !== onlyRun) continue;
      m.el.style.display = id ? "" : "none";
      if (id) m.el.innerHTML = html(id);
    }
  }
  setInterval(() => tick(), 1000);

  function mount(el, runId) { mounts.push({ el, runId }); tick(); }

  return { seed, onMetric, clear, mount, tick };
})();
