const _urlParams = new URLSearchParams(location.search);
document.addEventListener("mlthemechange", () => { if (DATA) buildActiveChart(); });
const INIT_EXP = _urlParams.get("experiment") || "";
const INIT_RUN = _urlParams.get("run") || "";
// The rest of the view, as syncUrl writes it.  It applies to INIT_EXP's first load.
const TABS = ["curves", "sensitivity", "optimization"];
const INIT_VIEW = {
  tab: TABS.includes(_urlParams.get("tab")) ? _urlParams.get("tab") : "curves",
  metric: _urlParams.get("metric"),
  color: _urlParams.get("color"),
  smooth: Math.min(0.99, Math.max(0, parseFloat(_urlParams.get("smooth")) || 0)),
  maximize: _urlParams.get("maximize") === "1",
  hiddenRuns: _urlParams.getAll("hide_run"),
  // dim -> the values unchecked in its filter
  unchecked: Object.fromEntries([..._urlParams.keys()].filter(k => k.startsWith("hide."))
    .map(k => [k.slice(5), _urlParams.getAll(k)])),
};
let _viewFromUrl = false;  // set while INIT_EXP's first load applies INIT_VIEW

MLChrome.collapsibleSidebar(document.getElementById("sidebar"));
MLChrome.resizable(document.getElementById("sidebar"), { name: "sidebar_width", min: 180, max: 520 });

// ── Constants & state (from visualize.py verbatim) ────────────────────────────

const PALETTE_LIGHT = [
  "#2563eb", "#ea580c", "#16a34a", "#dc2626", "#7c3aed",
  "#a16207", "#db2777", "#475569", "#65a30d", "#0891b2",
  "#60a5fa", "#fb923c", "#4ade80", "#f87171", "#a78bfa",
];
const PALETTE_DARK = [
  "#60a5fa", "#fb923c", "#4ade80", "#f87171", "#c084fc",
  "#facc15", "#f472b6", "#94a3b8", "#a3e635", "#22d3ee",
  "#93c5fd", "#fdba74", "#86efac", "#fca5a5", "#d8b4fe",
];
const currentPalette = () =>
  document.documentElement.getAttribute("data-theme") === "dark" ? PALETTE_DARK : PALETTE_LIGHT;

let DATA         = null;  // experiment metadata (dims, runs, metricNames, subDims)
let METRIC_CACHE = {};    // metric_name → {run_hash: {steps, values}}, loaded on demand
let colorBy      = null;  // dim name to color by (curves tab)
let metric       = INIT_VIEW.metric || "loss";
let smoothAlpha  = INIT_VIEW.smooth;  // EMA alpha; 0 = disabled
let filters      = {};    // dim → Set of visible values
let METRIC_NAMES = [];    // populated by buildMetricSelect

let activeTab    = INIT_VIEW.tab;
const dirtyTabs  = new Set(["curves", "sensitivity", "optimization"]);
let optMinimize  = !INIT_VIEW.maximize;  // true = lower metric is better
let selectedRun  = INIT_RUN || null;  // run highlighted in the curves chart
let hiddenRuns   = new Set();         // runs hidden with the highlight bar's Hide
let _chartRunHashes = [];             // line-trace order in chart-curves
let JOBS         = new Map();         // run_id → job record, for status and the step timer

// ── Live state (SSE replaced with WS) ────────────────────────────────────────
let LIVE_RUNS      = new Set();  // run hashes currently status=running
let _ws            = null;       // WebSocket for live updates
let _wsReconnTimer = null;       // pending reconnect, cleared when the socket is replaced
// run_hash → line-trace index in chart-curves (populated by buildCurvesChart)
let _traceIndexMap = {};
// last EMA accumulator: {metric: {run_hash: s_prev}} for incremental smoothing
let LAST_EMA_S     = {};
let _pendingMetrics = {};   // runId → metricName → {steps, values} accumulated between RAF flushes
let _rafPending     = false;
let _flushGen       = 0;     // bumped when the experiment/socket changes; stale RAFs stand down
// Bumped when the shown experiment changes.  Async loads and refreshes carry
// the value they started with and drop their result if it moved on.
let _loadSeq        = 0;

// ── Tab management (from visualize.py verbatim) ───────────────────────────────

function renderTab(name) {
  const noMetrics = !!DATA && !DATA.metricNames.length;
  document.getElementById("main").classList.toggle("no-metrics", noMetrics);
  if (!DATA || noMetrics) return;
  if (name !== "optimization" && !METRIC_CACHE[metric]) return;
  dirtyTabs.delete(name);
  if (name === "curves") buildCurvesChart();
  else if (name === "sensitivity") buildSensitivityChart();
  else if (name === "optimization") buildOptimizationChart();
}

function setTab(name) {
  activeTab = name;
  syncUrl();
  document.querySelectorAll(".tab").forEach(b =>
    b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".curves-only").forEach(el =>
    el.style.display = (name === "curves") ? "" : "none");
  document.getElementById("opt-minimize-label").style.display =
    name === "optimization" ? "flex" : "none";
  renderRunBar();
  document.querySelectorAll(".chart-pane").forEach(el => el.style.display = "none");
  const pane = document.getElementById(`chart-${name}`);
  pane.style.display = "";
  if (dirtyTabs.has(name)) renderTab(name);
  else if (name === "optimization") {
    try { Plotly.relayout("opt-bestsofar", {}); } catch {}
    document.querySelectorAll(".opt-scatter-panel").forEach(el => { try { Plotly.relayout(el, {}); } catch {} });
  } else {
    Plotly.relayout(pane, {});
  }
}

// Mark all tabs dirty and re-render the active one. Called when data changes.
function buildActiveChart() {
  syncUrl();
  if (typeof Plotly === "undefined") return;  // Plotly not yet loaded
  dirtyTabs.add("curves");
  dirtyTabs.add("sensitivity");
  dirtyTabs.add("optimization");
  renderTab(activeTab);
}



// ── The view in the address ──────────────────────────────────────────────────
// Reloading the page or sending its link shows the same view.  Defaults are
// left out.  Written a moment after the last change, as a dragged slider
// would otherwise replace the history entry on every step.
const VIEW_KEYS = ["experiment", "run", "tab", "metric", "color", "smooth", "maximize", "hide_run"];
let _syncTimer = null;
function syncUrl() {
  clearTimeout(_syncTimer);
  _syncTimer = setTimeout(writeUrl, 150);
}
function writeUrl() {
  if (_viewFromUrl) return;  // the address still holds the view being applied
  const u = new URL(location.href);
  for (const k of [...u.searchParams.keys()])
    if (VIEW_KEYS.includes(k) || k.startsWith("hide.")) u.searchParams.delete(k);
  const p = u.searchParams;
  if (LOADED_EXP) p.set("experiment", LOADED_EXP);
  if (DATA) {
    if (selectedRun) p.set("run", selectedRun);
    if (activeTab !== "curves") p.set("tab", activeTab);
    if (metric) p.set("metric", metric);
    if (colorBy && colorBy !== Object.keys(DATA.dims)[0]) p.set("color", colorBy);
    if (smoothAlpha) p.set("smooth", smoothAlpha.toFixed(2));
    if (!optMinimize) p.set("maximize", "1");
    for (const h of hiddenRuns) p.append("hide_run", h);
    for (const [dim, vals] of Object.entries(DATA.dims))
      for (const v of vals) if (filters[dim] && !filters[dim].has(v)) p.append("hide." + dim, v);
  }
  const next = u.pathname + u.search + u.hash;
  if (next !== location.pathname + location.search + location.hash) history.replaceState(null, "", next);
}

// ── Shared helpers (from visualize.py verbatim) ───────────────────────────────

// Steps and trials are whole numbers.  Over a short span Plotly would tick at
// halves, so tick every 1 there; over a longer one its ticks are whole already.
// *xs*: at least the smallest and largest.
function integerTicks(xs) {
  let lo = Infinity, hi = -Infinity;
  for (const x of xs) { if (x < lo) lo = x; if (x > hi) hi = x; }
  return hi - lo <= 10 ? { dtick: 1 } : {};
}

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

// Exponential moving average; treats null/non-finite values as gaps.
function ema(vals, alpha) {
  if (alpha === 0) return vals;
  const out = [];
  let s = null;
  for (const v of vals) {
    if (v === null || !isFinite(v)) { out.push(v); continue; }
    s = s === null ? v : alpha * s + (1 - alpha) * v;
    out.push(s);
  }
  return out;
}

// Map an array of dim values to palette colors.
function colorMap(dimValues) {
  const m = {};
  const palette = currentPalette();
  dimValues.forEach((v, i) => { m[v] = palette[i % palette.length]; });
  return m;
}

// Interpolate blue (#1565C0) → red (#C62828).
function lerpColor(t) {
  const r = Math.round(0x15 + (0xC6 - 0x15) * t);
  const g = Math.round(0x65 + (0x28 - 0x65) * t);
  const b = Math.round(0xC0 + (0x28 - 0xC0) * t);
  return `rgb(${r},${g},${b})`;
}

// Return a run-ID → color map based on each run's final value of metricName.
function metricColorsForRuns(runs, metricName) {
  const cache = METRIC_CACHE[metricName] || {};
  const finals = runs.map(r => {
    const vals = (cache[r.hash] || {}).values || [];
    for (let i = vals.length - 1; i >= 0; i--)
      if (vals[i] !== null && isFinite(vals[i])) return vals[i];
    return null;
  });
  const finite = finals.filter(v => v !== null);
  if (!finite.length) return new Map(runs.map(r => [r.hash, "#888"]));
  const lo = Math.min(...finite), hi = Math.max(...finite);
  return new Map(runs.map((r, i) => {
    const v = finals[i];
    const t = v === null ? 0.5 : (hi === lo ? 0.5 : (v - lo) / (hi - lo));
    return [r.hash, lerpColor(t)];
  }));
}

function orderedComboEntries(combo, skipDim) {
  return Object.keys(DATA.dims)
    .filter(k => k !== skipDim && k in combo)
    .map(k => [k, combo[k]]);
}

function comboLabel(combo, skipDim) {
  return orderedComboEntries(combo, skipDim)
    .map(([k, v]) => `${k}=${v}`)
    .join("  ");
}

function hoverText(combo) {
  return orderedComboEntries(combo, null)
    .map(([k, v]) => `<b>${escHtml(k)}</b>: ${escHtml(v)}`)
    .join("<br>");
}

function visibleRuns() {
  return DATA.runs.filter(r => !hiddenRuns.has(r.hash) &&
    Object.entries(filters).every(([dim, vals]) => !(dim in r.combo) || vals.has(r.combo[dim]))
  );
}

// Free every Plotly chart and empty the scatter grid.
function purgeCharts() {
  if (typeof Plotly !== "undefined") {
    Plotly.purge("chart-curves");
    Plotly.purge("chart-sensitivity");
    Plotly.purge("opt-bestsofar");
    document.querySelectorAll(".opt-scatter-panel").forEach(el => Plotly.purge(el));
  }
  document.getElementById("opt-scatter-grid").innerHTML = "";
}

// ── Shared helpers for analysis tabs (from visualize.py verbatim) ─────────────

// Return the final logged value for a run from the currently-loaded metric.
function runScalar(runHash) {
  const cache = METRIC_CACHE[metric] || {};
  const vals = (cache[runHash]?.values || []).filter(v => v !== null && isFinite(v));
  return vals.length ? vals[vals.length - 1] : null;
}

// For each dim, compute per-value means and the overall effect size
// (max_mean - min_mean). Returns array sorted descending by effect size.
function computeDimEffects(runs) {
  return Object.entries(DATA.dims).map(([dim, values]) => {
    const valueMeans = values.map(val => {
      const matching = runs.filter(r => r.combo[dim] === val);
      const scalars = matching.map(r => runScalar(r.hash)).filter(v => v !== null);
      const mean = scalars.length ? scalars.reduce((a, b) => a + b, 0) / scalars.length : null;
      return { val, mean, scalars, count: scalars.length };
    }).filter(vm => vm.mean !== null);
    const means = valueMeans.map(vm => vm.mean);
    const effectSize = means.length >= 2 ? Math.max(...means) - Math.min(...means) : 0;
    return { dim, effectSize, valueMeans };
  }).sort((a, b) => b.effectSize - a.effectSize);
}

// ── Tab: Curves (from visualize.py verbatim) ──────────────────────────────────

function buildCurvesChart() {
  let runs = visibleRuns();

  // When coloring by a subdim, hide runs that don't have that dim.
  const subDimInfo = DATA.subDims || {};
  if (!colorBy.startsWith("_m:") && subDimInfo[colorBy])
    runs = runs.filter(r => colorBy in r.combo);

  const isMetricColor = colorBy.startsWith("_m:");
  let getColor, getGroup, showLegendFor, legendGroupTitle;

  if (isMetricColor) {
    const colorMap_ = metricColorsForRuns(DATA.runs, colorBy.slice(3));
    getColor        = r     => colorMap_.get(r.hash) || "#888";
    getGroup        = r     => r.hash;
    showLegendFor   = ()    => false;
    legendGroupTitle = ()   => undefined;
  } else {
    const cmap      = colorMap(DATA.dims[colorBy] || []);
    const firstSeen = new Set();
    getColor  = r => cmap[r.combo[colorBy]] || "#888";
    getGroup  = r => String(r.combo[colorBy]);
    showLegendFor   = group => { const f = !firstSeen.has(group); if (f) firstSeen.add(group); return f; };
    legendGroupTitle = (group, isFirst) => isFirst ? { text: colorBy, font: { size: 11 } } : undefined;
  }

  const plotBg   = cssVar("--plot-bg");
  const plotGrid = cssVar("--plot-grid");
  const plotText = cssVar("--plot-text");

  const mcache = METRIC_CACHE[metric] || {};
  const lineTraces = runs.map(r => {
    const color   = getColor(r);
    const group   = getGroup(r);
    const isFirst = showLegendFor(group);
    const mdata   = mcache[r.hash] || {};
    return {
      x: mdata.steps  || [],
      y: ema(mdata.values || [], smoothAlpha),
      mode: "lines",
      line: { color, width: 1.5 },
      name: group,
      legendgroup: group,
      legendgrouptitle: legendGroupTitle(group, isFirst),
      showlegend: isFirst,
      hovertemplate: `<b>${escHtml(r.name)}</b><br>` + hoverText(r.combo) + "<br><b>step</b>: %{x}<br><b>" + metric + "</b>: %{y:.4f}<extra></extra>",
      customdata: [comboLabel(r.combo, colorBy)],
    };
  });

  // One dot per run at the final data point.
  const dotTraces = runs.map(r => {
    const color = getColor(r);
    const group = getGroup(r);
    const mdata = mcache[r.hash] || {};
    const steps  = mdata.steps  || [];
    const vals   = ema(mdata.values || [], smoothAlpha);
    const lastX  = steps.length  ? [steps[steps.length - 1]]  : [];
    const lastY  = vals.length   ? [vals[vals.length - 1]]    : [];
    return {
      x: lastX, y: lastY,
      mode: "markers",
      marker: { color, size: 6, line: { color: plotBg, width: 1.5 } },
      legendgroup: group,
      showlegend: false,
      hoverinfo: "skip",
    };
  });

  const traces = [...lineTraces, ...dotTraces];

  Plotly.react("chart-curves", traces, {
    margin: { t: 20, r: 20, b: 50, l: 60 },
    xaxis: { title: "step", gridcolor: plotGrid, color: plotText, ...integerTicks(lineTraces.flatMap(t => t.x.length ? [t.x[0], t.x[t.x.length - 1]] : [])) },
    yaxis: { title: metric, gridcolor: plotGrid, color: plotText, autorange: true },
    paper_bgcolor: plotBg, plot_bgcolor: plotBg,
    legend: { groupclick: "toggleitem", font: { size: 11, color: plotText } },
    hovermode: "closest",
  }, { responsive: true, scrollZoom: true, displaylogo: false });

  // Capture trace-index map for incremental WS updates.
  _traceIndexMap = {};
  runs.forEach((r, i) => { _traceIndexMap[r.hash] = i; });
  _chartRunHashes = runs.map(r => r.hash);
  if (selectedRun && !_chartRunHashes.includes(selectedRun)) selectedRun = null;
  bindCurveEvents();
  applyRunSelection();

  // Resync EMA state from full cache (after a full rebuild, accumulator is reset).
  if (!LAST_EMA_S[metric]) LAST_EMA_S[metric] = {};
  for (const r of runs) {
    if (smoothAlpha === 0) { LAST_EMA_S[metric][r.hash] = null; continue; }
    const vals = (mcache[r.hash] || {}).values || [];
    let s = null;
    for (const v of vals) {
      if (v === null || !isFinite(v)) continue;
      s = s === null ? v : smoothAlpha * s + (1 - smoothAlpha) * v;
    }
    LAST_EMA_S[metric][r.hash] = s;
  }

  const liveCount = runs.filter(r => LIVE_RUNS.has(r.hash)).length;
  document.getElementById("status").innerHTML =
    `${runs.length} / ${DATA.runs.length} runs visible` +
    (liveCount ? `  •  ${liveCount} live` : "") + hiddenNote();
}

// ── Highlight and click-to-filter (curves tab) ───────────────────────────────
// Click a curve to highlight its run; click it again, click empty chart space,
// or press Escape to clear.  The bar above the chart names the highlighted run;
// its settings filter to that value and Hide drops the run.  A legend entry
// toggles its value in the sidebar filter, and a double-click shows only it.

function setSelectedRun(hash) {
  selectedRun = hash;
  syncUrl();
  applyRunSelection();
}

function applyRunSelection() {
  const n = _chartRunHashes.length;
  const gd = document.getElementById("chart-curves");
  if (n && gd.data && gd.data.length === 2 * n) {
    const on = i => !selectedRun || _chartRunHashes[i] === selectedRun;
    const idx = [...Array(2 * n).keys()];
    Plotly.restyle(gd, {
      opacity: idx.map(i => on(i % n) ? 1 : 0.12),
      "line.width": idx.map(i => selectedRun && on(i % n) ? 2.6 : 1.5),
    }, idx);
  }
  renderRunBar();
}

function bindCurveEvents() {
  const gd = document.getElementById("chart-curves");
  if (gd._mlBound || !gd.on) return;
  gd._mlBound = true;
  let lastCurveClick = 0, downAt = null;
  gd.on("plotly_click", e => {
    const pt = e.points && e.points[0];
    if (!pt) return;
    lastCurveClick = Date.now();
    const hash = _chartRunHashes[pt.curveNumber % _chartRunHashes.length];
    setSelectedRun(hash === selectedRun ? null : hash);
  });
  // Right-click a curve: the run under the pointer, as plotly last hovered it.
  let hoveredRun = null;
  gd.on("plotly_hover", e => {
    const pt = e.points && e.points[0];
    hoveredRun = pt && _chartRunHashes.length ? _chartRunHashes[pt.curveNumber % _chartRunHashes.length] : null;
  });
  gd.on("plotly_unhover", () => { hoveredRun = null; });
  gd.addEventListener("contextmenu", e => {
    const r = hoveredRun && DATA && DATA.runs.find(x => x.hash === hoveredRun);
    if (!r) return;
    const items = mlEntityMenuItems(DATA.experiment, r.hash, { title: r.name, skip: "results", codeFiles: JOBS.get(r.hash)?.code_files });
    items.splice(1, 0,
      { label: r.hash === selectedRun ? "Clear the highlight" : "Highlight this run",
        run: () => setSelectedRun(r.hash === selectedRun ? null : r.hash) },
      { label: "Hide this run", run: () => hideRun(r.hash) },
      "-");
    mlContextMenu(e, items);
  });
  // A click that hit no curve (and was not the end of a zoom drag) clears.
  gd.addEventListener("mousedown", e => { downAt = [e.clientX, e.clientY]; });
  gd.addEventListener("click", e => {
    const moved = downAt && Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 4;
    if (moved || e.target.closest(".modebar, .legend")) return;
    setTimeout(() => { if (Date.now() - lastCurveClick > 300 && selectedRun) setSelectedRun(null); }, 0);
  });
  gd.on("plotly_legendclick", e => {
    const val = e.data[e.curveNumber]?.legendgroup;
    if (val === undefined || colorBy.startsWith("_m:")) return false;
    const set = filters[colorBy];
    if (set.has(val)) set.delete(val); else set.add(val);
    filtersChanged();
    return false;
  });
  gd.on("plotly_legenddoubleclick", e => {
    const val = e.data[e.curveNumber]?.legendgroup;
    if (val === undefined || colorBy.startsWith("_m:")) return false;
    showOnly(colorBy, val);
    return false;
  });
}

// Show only runs whose *dim* is *val*; again on an already-isolated value shows all.
function showOnly(dim, val) {
  const set = filters[dim];
  const isolated = set.size === 1 && set.has(val);
  filters[dim] = isolated ? new Set(DATA.dims[dim]) : new Set([val]);
  filtersChanged();
}

function filtersChanged() {
  buildFilters();
  buildActiveChart();
}

function hideRun(hash) {
  hiddenRuns.add(hash);
  if (selectedRun === hash) selectedRun = null;
  buildActiveChart();
}

function showHiddenRuns() {
  hiddenRuns = new Set();
  buildActiveChart();
}

function renderRunBar() {
  const r = selectedRun && activeTab === "curves" && DATA ? DATA.runs.find(x => x.hash === selectedRun) : null;
  document.getElementById("exp-bar").hidden = !!r;
  document.getElementById("run-bar-main").hidden = !r;
  if (r) renderRunSummary(r); else renderExpSummary();
  MLStepTimer.tick();
}

// The bar's page buttons: the same entries, order and counts as the View menu.
function viewButtons(items) {
  return items.filter(it => it && it.label).map(it => {
    const count = it.count != null ? `<span class="rb-c">${escHtml(it.count)}</span>` : "";
    const title = it.title ? ` title="${escHtml(it.title)}"` : "";
    return it.href && !it.disabled
      ? `<a class="btn-link" href="${escHtml(MLCampaign.href(it.href))}"${title}>${escHtml(it.label)}${count}</a>`
      : `<span class="btn-link disabled"${title}>${escHtml(it.label)}${count}</span>`;
  }).join("");
}

function renderRunSummary(r) {
  const color = document.getElementById("chart-curves").data?.[_chartRunHashes.indexOf(r.hash)]?.line?.color || "#888";
  const job = JOBS.get(r.hash);
  const pills = orderedComboEntries(r.combo, null).map(([k, v]) =>
    `<button class="rb-pill" title="Show only runs with ${escHtml(k)}=${escHtml(v)} (again to show all)" ${act("showOnly", k, v)}>`
    + `<span class="rb-k">${escHtml(k)}</span>=${escHtml(v)}</button>`).join("");
  document.getElementById("run-bar-main").innerHTML =
    `<span class="color-swatch" style="background:${escHtml(color)}"></span>`
    + `<span class="rb-name" title="${escHtml(r.hash)}" ${mlEntityAttrs(DATA.experiment, r.hash, { title: r.name, skip: "results", codeFiles: job?.code_files })}>${escHtml(r.name)}</span>`
    + (job ? `<span class="rb-status"${job.reason ? ` title="${escHtml(job.reason)}"` : ""}>${badge(job.status)}</span>` : "")
    + `<span class="rb-pills">${pills}</span>`;
  fitPills();
  document.getElementById("run-bar-links").innerHTML =
    viewButtons(MLViews.runItems(DATA.experiment, r.hash, { skip: "results", codeFiles: job?.code_files }))
    + `<button class="btn-link" title="Hide this run from the charts" ${act("hideRun", r.hash)}>Hide</button>`
    + `<button class="btn-link" title="Clear the highlight (Esc)" ${act("setSelectedRun", null)}>✕</button>`;
}

// The bar has one line, so settings that do not fit fold into a "+N" pill
// whose menu filters the same way the pills do.
function fitPills() {
  const box = document.querySelector("#run-bar-main:not([hidden]) .rb-pills");
  if (!box) return;
  box.querySelector(".rb-more")?.remove();
  const pills = [...box.querySelectorAll(".rb-pill")];
  pills.forEach(p => { p.hidden = false; });
  if (box.scrollWidth <= box.clientWidth) return;
  const more = document.createElement("button");
  more.className = "rb-pill rb-more";
  more.dataset.act = "morePills";
  box.append(more);
  let n = 0;
  do {
    pills[pills.length - 1 - n].hidden = true;
    n++;
    more.textContent = `+${n}`;
  } while (n < pills.length && box.scrollWidth > box.clientWidth);
  more.title = pills.filter(p => p.hidden).map(p => p.textContent).join("\n");
}

function morePills() {
  const items = [...this.parentNode.querySelectorAll(".rb-pill[hidden]")].map(p => {
    const [k, v] = JSON.parse(p.dataset.args);
    return { label: `${k}=${v}`, title: p.title, run: () => showOnly(k, v) };
  });
  const r = this.getBoundingClientRect();
  mlMenuAt(r.left, r.bottom + 2, items);
}
window.addEventListener("resize", fitPills);

// No run highlighted: the experiment's status and run counts by status (the
// name and the chart's status line are fixed elements beside them), and its
// other pages.
const COUNT_ORDER = ["running", "dispatched", "pending", "done", "failed", "xfailed", "cancelled", "pruned"];
function renderExpSummary() {
  const countsEl = document.getElementById("exp-bar-counts");
  const links = document.getElementById("run-bar-links");
  const expId = LOADED_EXP;
  if (!expId || !DATA) {
    countsEl.innerHTML = links.innerHTML = "";
    return;
  }
  const exp = ALL_EXPS.find(e => e.experiment_id === expId);
  const counts = {};
  for (const j of JOBS.values()) counts[j.status] = (counts[j.status] || 0) + 1;
  const statuses = Object.keys(counts).sort((a, b) =>
    (COUNT_ORDER.indexOf(a) + 1 || 99) - (COUNT_ORDER.indexOf(b) + 1 || 99));
  countsEl.innerHTML = (exp?.status ? badge(exp.status) : "")
    + statuses.map(st => badge(st, `${counts[st]} ${st}`)).join("");
  links.innerHTML = viewButtons(MLViews.expItems(expId, { skip: "results" }))
    + `<a class="btn-link" href="${escHtml(authURL(`/api/experiments/${encodeURIComponent(expId)}/metrics.zip`))}" title="Download all of this experiment's metrics as a zip">Metrics ↓</a>`;
}
MLViews.onChange(renderRunBar);

function hiddenNote() {
  return hiddenRuns.size
    ? `  ·  <button class="link-btn" title="Show the hidden runs again" ${act("showHiddenRuns")}>${hiddenRuns.size} hidden, show</button>`
    : "";
}

document.addEventListener("keydown", e => {
  if (e.key === "Escape" && selectedRun && !e.target.closest("input, textarea, select")) setSelectedRun(null);
});

// ── Tab: Sensitivity (from visualize.py verbatim) ────────────────────────────

function buildSensitivityChart() {
  const runs    = visibleRuns();
  const plotBg  = cssVar("--plot-bg");
  const plotText = cssVar("--plot-text");
  const plotGrid = cssVar("--plot-grid");

  const effects = computeDimEffects(runs);
  if (!effects.length) {
    Plotly.react("chart-sensitivity", [], { paper_bgcolor: plotBg, plot_bgcolor: plotBg }, { responsive: true, displaylogo: false });
    document.getElementById("status").textContent = "No data";
    return;
  }

  const traces = [];

  // Dumbbell connector lines: from min_mean to max_mean for each dim.
  effects.forEach(e => {
    if (e.valueMeans.length < 2) return;
    const xVals = e.valueMeans.map(vm => vm.mean);
    const xMin = Math.min(...xVals), xMax = Math.max(...xVals);
    traces.push({
      type: "scatter",
      mode: "lines",
      x: [xMin, xMax],
      y: [e.dim, e.dim],
      line: { color: cssVar("--text-dim"), width: 2 },
      showlegend: false,
      hoverinfo: "skip",
    });
  });

  // One scatter trace per unique value label for consistent cross-dim coloring.
  const allLabels = [...new Set(
    effects.flatMap(e => e.valueMeans.map(vm => String(vm.val)))
  )];
  const palette = currentPalette();
  const labelColorMap = Object.fromEntries(allLabels.map((l, i) => [l, palette[i % palette.length]]));

  allLabels.forEach(label => {
    const xs = [], ys = [], customdata = [];
    effects.forEach(e => {
      const vm = e.valueMeans.find(v => String(v.val) === label);
      if (!vm) return;
      xs.push(vm.mean);
      ys.push(e.dim);
      customdata.push({
        dim: e.dim, val: label, count: vm.count,
        effectSize: e.effectSize.toFixed(4),
      });
    });
    if (!xs.length) return;
    traces.push({
      type: "scatter",
      mode: "markers",
      x: xs,
      y: ys,
      name: label,
      marker: {
        size: 12,
        color: labelColorMap[label],
        line: { color: plotBg, width: 2 },
      },
      customdata,
      hovertemplate:
        "<b>%{customdata.dim} = %{customdata.val}</b><br>" +
        `Mean ${metric}: %{x:.4f}<br>` +
        "n=%{customdata.count}<br>" +
        "Effect size: %{customdata.effectSize}<extra></extra>",
    });
  });

  // Effect size text annotations on the right.
  const allMeans = effects.flatMap(e => e.valueMeans.map(vm => vm.mean));
  const xMax = allMeans.length ? Math.max(...allMeans) : 1;
  const xMin = allMeans.length ? Math.min(...allMeans) : 0;
  const xPad = Math.max((xMax - xMin) * 0.22, 1e-6);

  const annotations = effects.map(e => ({
    x: xMax + xPad * 0.05,
    y: e.dim,
    xanchor: "left",
    yanchor: "middle",
    text: `Δ${e.effectSize.toFixed(4)}`,
    showarrow: false,
    font: { size: 10, color: plotText },
  }));

  Plotly.react("chart-sensitivity", traces, {
    margin: { t: 50, r: 20, b: 60, l: 110 },
    xaxis: {
      title: `Mean ${metric} (final value)`,
      gridcolor: plotGrid, color: plotText,
      range: [xMin - xPad * 0.1, xMax + xPad],
    },
    yaxis: {
      autorange: "reversed",   // top = highest effect size
      color: plotText,
      tickfont: { size: 11 },
    },
    paper_bgcolor: plotBg, plot_bgcolor: plotBg,
    legend: { font: { size: 10, color: plotText } },
    annotations,
    title: {
      text: "Dimension sensitivity — ranked by effect size (top = most impact)",
      font: { color: plotText, size: 13 }, x: 0.5,
    },
    hovermode: "closest",
  }, { responsive: true, displaylogo: false });

  document.getElementById("status").textContent =
    `${runs.length} runs · ${effects.length} dimensions`;
}

// ── Tab: Optimization ────────────────────────────────────────────────────────

function buildOptimizationChart() {
  if (!DATA) return;
  dirtyTabs.delete("optimization");

  const plotBg   = cssVar("--plot-bg");
  const plotGrid = cssVar("--plot-grid");
  const plotText = cssVar("--plot-text");

  const allRuns = visibleRuns();

  // Pair each visible run with its trial index (position in submission order)
  // and its final scalar value for the current metric.
  const trialData = allRuns.map((r, i) => ({ r, trialIdx: i, v: runScalar(r.hash) }));
  const withData  = trialData.filter(d => d.v !== null);

  if (!withData.length) {
    Plotly.react("opt-bestsofar", [], {
      margin: { t: 20, r: 20, b: 40, l: 50 },
      paper_bgcolor: plotBg, plot_bgcolor: plotBg,
      annotations: [{ text: "No metric data yet", showarrow: false,
        font: { color: plotText, size: 13 }, xref: "paper", yref: "paper", x: 0.5, y: 0.5 }],
    }, { responsive: true, displaylogo: false });
    document.getElementById("opt-scatter-grid").innerHTML = "";
    document.getElementById("status").textContent = "No data";
    return;
  }

  const n         = allRuns.length;
  const trialColor = d => lerpColor(n > 1 ? d.trialIdx / (n - 1) : 0.5);
  const comboText  = d => Object.entries(d.r.combo).map(([k, v]) => `${k}=${v}`).join("  ");

  // ── Best-so-far curve ───────────────────────────────────────────────────────
  let best = null;
  const bestLine = withData.map(d => {
    if (best === null || (optMinimize ? d.v < best : d.v > best)) best = d.v;
    return best;
  });
  const trialNums = withData.map(d => d.trialIdx + 1);

  Plotly.react("opt-bestsofar", [
    {
      x: trialNums, y: withData.map(d => d.v),
      mode: "markers", name: "trial",
      marker: { color: withData.map(trialColor), size: 7, line: { color: plotBg, width: 1 } },
      text: withData.map(comboText),
      showlegend: false,
      hovertemplate: "trial %{x}<br>" + metric + ": %{y:.4f}<br>%{text}<extra></extra>",
    },
    {
      x: trialNums, y: bestLine,
      mode: "lines", name: optMinimize ? "best (min)" : "best (max)",
      line: { color: cssVar("--accent"), width: 2, shape: "hv" },
      hovertemplate: "after trial %{x}<br>best: %{y:.4f}<extra></extra>",
    },
  ], {
    height: 240,
    margin: { t: 16, r: 20, b: 48, l: 60 },
    xaxis: { title: "trial", gridcolor: plotGrid, color: plotText, ...integerTicks(trialNums) },
    yaxis: { title: metric, gridcolor: plotGrid, color: plotText },
    paper_bgcolor: plotBg, plot_bgcolor: plotBg,
    legend: { font: { size: 11, color: plotText }, x: 1, xanchor: "right", y: 1 },
    hovermode: "closest",
  }, { responsive: true, displaylogo: false });

  // ── Scatter grid ────────────────────────────────────────────────────────────
  const grid = document.getElementById("opt-scatter-grid");
  for (const el of grid.querySelectorAll(".opt-scatter-panel")) Plotly.purge(el);
  grid.innerHTML = "";

  // Color dots blue→red by trial order so you can see where the optimizer searched over time.

  // Sort dimensions by effect size so the most informative panels come first.
  const effects = computeDimEffects(allRuns);

  for (const e of effects) {
    const pts = withData.filter(d => e.dim in d.r.combo);
    if (!pts.length) continue;

    const xRaw   = pts.map(d => d.r.combo[e.dim]);
    const xNum   = xRaw.map(Number);
    const numeric = xNum.every(v => isFinite(v));

    const panel = document.createElement("div");
    panel.className = "opt-scatter-panel";
    panel.dataset.dim = e.dim;
    grid.appendChild(panel);

    Plotly.react(panel, [{
      x: numeric ? xNum : xRaw,
      y: pts.map(d => d.v),
      mode: "markers",
      marker: { color: pts.map(trialColor), size: 8, line: { color: plotBg, width: 1 } },
      text: pts.map(d => `trial ${d.trialIdx + 1}`),
      hovertemplate: e.dim + ": %{x}<br>" + metric + ": %{y:.4f}<br>%{text}<extra></extra>",
      showlegend: false,
    }], {
      height: 220,
      margin: { t: 38, r: 10, b: 52, l: 60 },
      title: { text: `${e.dim} vs ${metric}   Δ${e.effectSize.toFixed(3)}`, font: { size: 11, color: plotText }, x: 0.5 },
      xaxis: { title: { text: e.dim, font: { size: 10, color: plotText } }, gridcolor: plotGrid, color: plotText, type: numeric ? "linear" : "category" },
      yaxis: { title: { text: metric, font: { size: 10, color: plotText } }, gridcolor: plotGrid, color: plotText },
      paper_bgcolor: plotBg, plot_bgcolor: plotBg,
      hovermode: "closest",
    }, { responsive: true, displaylogo: false });
  }

  document.getElementById("status").textContent =
    `${withData.length} / ${allRuns.length} runs with ${metric}  ·  ${effects.length} dimensions`;
}

// ── Sidebar builders (from visualize.py verbatim) ─────────────────────────────

function buildFilters() {
  const subDimInfo = DATA.subDims || {};
  const subDimSet  = new Set(Object.keys(subDimInfo));

  // childrenOf["parentDim:parentValue"] = [childDim, ...]
  const childrenOf = {};
  for (const [dim, info] of Object.entries(subDimInfo)) {
    const key = `${info.parentDim}:${info.parentValue}`;
    (childrenOf[key] = childrenOf[key] || []).push(dim);
  }

  const container = document.getElementById("filters");
  container.innerHTML = "";

  function makeFilterGroup(dim, values, extraClass) {
    const isColorDim = !colorBy.startsWith("_m:") && dim === colorBy;
    const cmap_      = isColorDim ? colorMap(values) : {};

    const group = document.createElement("div");
    group.className = "filter-group" + (extraClass ? " " + extraClass : "");

    const header = document.createElement("div");
    header.className = "filter-header";
    header.innerHTML = `<span class="axis-label">${escHtml(dim)}</span>`;
    const btns = document.createElement("div");
    btns.className = "filter-btns";
    ["all", "none"].forEach(action => {
      const b = document.createElement("button");
      b.textContent = action;
      b.title = action === "all" ? `Show runs with every value of ${dim}` : `Hide runs with any value of ${dim}`;
      b.onclick = () => {
        filters[dim] = action === "all" ? new Set(values) : new Set();
        group.querySelectorAll(`input[data-dim="${CSS.escape(dim)}"]`)
             .forEach(cb => { cb.checked = action === "all"; });
        buildActiveChart();
      };
      btns.appendChild(b);
    });
    header.appendChild(btns);
    group.appendChild(header);

    const list = document.createElement("div");
    list.className = "checkbox-list";
    for (const val of values) {
      const row = document.createElement("label");
      row.className = "check-row";

      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.dataset.dim = dim;
      cb.checked = filters[dim]?.has(val) ?? true;
      cb.addEventListener("change", () => {
        if (cb.checked) filters[dim].add(val); else filters[dim].delete(val);
        buildActiveChart();
      });
      row.appendChild(cb);

      if (isColorDim) {
        const swatch = document.createElement("div");
        swatch.className = "color-swatch";
        swatch.style.background = cmap_[val] || "#ccc";
        row.appendChild(swatch);
      }

      const lbl = document.createElement("span");
      lbl.className = "check-label";
      lbl.textContent = val;
      row.appendChild(lbl);
      const only = document.createElement("button");
      only.className = "only-btn";
      only.textContent = "only";
      only.title = `Show only ${dim}=${val} (again to show all)`;
      only.addEventListener("click", e => { e.preventDefault(); showOnly(dim, val); });
      row.appendChild(only);
      list.appendChild(row);

      // Nest any child dims under this value, hidden when unchecked.
      for (const childDim of (childrenOf[`${dim}:${val}`] || [])) {
        const childGroup = makeFilterGroup(childDim, DATA.dims[childDim] || [], "sub-filter-group");
        if (!cb.checked) childGroup.classList.add("hidden");
        cb.addEventListener("change", () => childGroup.classList.toggle("hidden", !cb.checked));
        list.appendChild(childGroup);
      }
    }

    group.appendChild(list);
    return group;
  }

  for (const [dim, values] of Object.entries(DATA.dims)) {
    if (subDimSet.has(dim)) continue;  // rendered inline under parent
    container.appendChild(makeFilterGroup(dim, values, null));
  }
}

function buildColorBySelect() {
  const container  = document.getElementById("color-by");
  const subDimInfo = DATA.subDims || {};
  container.innerHTML = "";

  for (const dim of Object.keys(DATA.dims)) {
    const id    = "cbr-" + dim;
    const input = document.createElement("input");
    input.type = "radio"; input.name = "color-by"; input.id = id; input.value = dim;

    const lbl = document.createElement("label");
    lbl.htmlFor = id;
    const info = subDimInfo[dim];
    lbl.textContent = info ? `${dim} (${info.parentValue})` : dim;
    lbl.title = `Color the curves by ${dim}`;
    if (dim === colorBy) lbl.classList.add("checked");

    input.addEventListener("change", () => {
      container.querySelectorAll("label").forEach(l => l.classList.remove("checked"));
      lbl.classList.add("checked");
      colorBy = dim;
      buildFilters();
      buildActiveChart();
    });

    container.appendChild(input);
    container.appendChild(lbl);
  }
}

function buildMetricSelect() {
  METRIC_NAMES = DATA.metricNames;

  const sel = document.getElementById("metric-sel");
  sel.innerHTML = "";
  for (const m of METRIC_NAMES) {
    const opt = document.createElement("option");
    opt.value = m; opt.textContent = m;
    if (m === metric) opt.selected = true;
    sel.appendChild(opt);
  }
  sel.onchange = () => { metric = sel.value; buildActiveChart(); };
}

// ── Init (from visualize.py verbatim, with manager-format data) ───────────────

// The experiment's description: it lives in a tooltip on the name (the sidebar
// has no room for a paragraph) and a click on the name edits it.
const expNameEl = document.getElementById("exp-name");
const noteTip = mlHoverTip(expNameEl);
const NO_DESCRIPTION = "No description — click the name to add one.";

function showDescription() {
  const note = DATA?.note || "";
  expNameEl.classList.toggle("has-note", !!note);
  noteTip.setText(note || NO_DESCRIPTION, { placeholder: !note });
}

function hideDescription() {
  expNameEl.classList.remove("has-note");
  noteTip.setText("");
}

async function editDescription() {
  if (!DATA?.experiment) return;
  const description = await mlEditDescription(DATA.experiment, DATA.note);
  if (description === undefined) return;
  DATA.note = description;
  const exp = ALL_EXPS.find(e => e.experiment_id === DATA.experiment);
  if (exp) exp.note = description;
  showDescription();
}

expNameEl.addEventListener("click", editDescription);
expNameEl.addEventListener("keydown", e => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); editDescription(); }
});

function init(data) {
  DATA    = data;
  colorBy = _viewFromUrl && INIT_VIEW.color in DATA.dims ? INIT_VIEW.color
    : Object.keys(DATA.dims)[0] || "_none_";

  showDescription();

  filters = Object.fromEntries(
    Object.entries(DATA.dims).map(([dim, vals]) => [dim, new Set(vals)])
  );
  if (_viewFromUrl) {
    for (const [dim, vals] of Object.entries(INIT_VIEW.unchecked))
      if (filters[dim]) vals.forEach(v => filters[dim].delete(v));
    hiddenRuns = new Set(INIT_VIEW.hiddenRuns);
  }

  // Wire up one-time event listeners.
  if (!init._wired) {
    init._wired = true;

    // Smoothing slider (curves-only), and the minimize box, as the address set them.
    document.getElementById("smoothing").value = smoothAlpha;
    document.getElementById("smooth-val").textContent = smoothAlpha.toFixed(2);
    document.getElementById("opt-minimize").checked = optMinimize;
    document.getElementById("smoothing").addEventListener("input", e => {
      smoothAlpha = parseFloat(e.target.value);
      document.getElementById("smooth-val").textContent = smoothAlpha.toFixed(2);
      syncUrl();
      if (activeTab === "curves") buildCurvesChart();
    });

    // Tab buttons.
    document.querySelectorAll(".tab").forEach(btn => {
      btn.addEventListener("click", () => setTab(btn.dataset.tab));
    });

    // Optimization: minimize/maximize toggle.
    document.getElementById("opt-minimize").addEventListener("change", e => {
      optMinimize = e.target.checked;
      syncUrl();
      if (activeTab === "optimization") buildOptimizationChart();
    });
  }

  metric = DATA.metricNames.includes(metric) ? metric
    : (DATA.metricNames.find(m => m.includes("loss")) || DATA.metricNames[0]);

  buildMetricSelect();
  buildColorBySelect();
  buildFilters();

  // Re-apply tab visibility in case experiment was switched.
  setTab(activeTab);
}

// ── Incremental EMA (from visualize.py verbatim) ──────────────────────────────

function _applyEmaIncremental(newValues, lastS) {
  if (smoothAlpha === 0) return [newValues, null];
  const out = [];
  let s = lastS;
  for (const v of newValues) {
    if (v === null || !isFinite(v)) { out.push(v); continue; }
    s = s === null ? v : smoothAlpha * s + (1 - smoothAlpha) * v;
    out.push(s);
  }
  return [out, s];
}

// ── Experiment selector list update (from visualize.py verbatim) ──────────────

let ALL_EXPS   = [];    // every experiment, for the campaign list
let LOADED_EXP = null;  // experiment whose data is shown

// Refill the campaign and experiment selects; keeps the selected experiment
// when it is still listed, else selects *prefer* or the first one.
function _updateExperimentList(experiments, prefer) {
  ALL_EXPS = experiments;
  MLViews.setExperiments(experiments);
  MLCampaign.fill(document.getElementById("campaign-sel"), ALL_EXPS);
  const exps = MLCampaign.filter(ALL_EXPS);
  const sel = document.getElementById("experiment-sel");
  MLCampaign.fillExperiments(sel, exps, prefer || sel.value);
}

// The selected campaign has no experiments, so show nothing.
function clearExperiment() {
  _loadSeq++;  // a load still in flight is for the experiment just cleared
  _flushGen++;
  LOADED_EXP = null;
  if (_wsReconnTimer) { clearTimeout(_wsReconnTimer); _wsReconnTimer = null; }
  if (_ws) { _ws.onclose = null; _ws.close(); _ws = null; }
  clearTimeout(_jobRefreshTimer);
  DATA = null; METRIC_CACHE = {}; LIVE_RUNS = new Set();
  _pendingMetrics = {}; _rafPending = false;
  purgeCharts();
  document.getElementById("main").classList.remove("no-metrics");
  ["metric-sel", "color-by", "filters"].forEach(id => { document.getElementById(id).innerHTML = ""; });
  JOBS = new Map(); selectedRun = null;
  renderRunBar();
  syncUrl();
  const el = document.getElementById("exp-name");
  el.classList.remove("loading");
  el.textContent = "No experiments in this campaign";
  document.getElementById("status").textContent = "";
}

// Load the selected experiment if it is not the one shown.
function showSelected() {
  const target = document.getElementById("experiment-sel").value;
  if (!target) clearExperiment();
  else if (target !== LOADED_EXP) loadExperiment(target);
}

// ── JSONL parsing (new — not in visualize.py) ─────────────────────────────────

function parseJsonl(text) {
  const rows = [];
  for (const line of text.split("\n")) {
    const t = line.trim();
    if (!t) continue;
    try { rows.push(JSON.parse(t)); } catch {}
  }
  return rows;
}

// Append one metric's points to its series, dropping points already held (a
// history snapshot overlapping the live stream, or a reconnect replay).  The
// fast path is the ordinary in-order stream; anything out of order merges by
// step and asks the caller for a full redraw.
function _mergeSeries(entry, steps, values) {
  const n = entry.steps.length;
  const last = n ? entry.steps[n - 1] : -Infinity;
  // The point already held last, sent again (a replay's first point): drop it
  // rather than take the slow path and redraw everything.
  if (n && steps.length && steps[0] === last && values[0] === entry.values[n - 1]) {
    steps = steps.slice(1);
    values = values.slice(1);
  }
  let ordered = true;
  for (let i = 0; i < steps.length; i++) {
    if (steps[i] <= (i ? steps[i - 1] : last)) { ordered = false; break; }
  }
  if (ordered) {
    entry.steps.push(...steps);
    entry.values.push(...values);
    return { steps, values, rebuilt: false };
  }
  const byStep = new Map();
  for (let i = 0; i < n; i++) byStep.set(entry.steps[i], entry.values[i]);
  for (let i = 0; i < steps.length; i++) byStep.set(steps[i], values[i]);
  const sorted = [...byStep.keys()].sort((a, b) => a - b);
  entry.steps = sorted;
  entry.values = sorted.map(s => byStep.get(s));
  return { steps: [], values: [], rebuilt: true };
}

// Parse JSONL rows for one run into METRIC_CACHE entries.
// Each row: {step: N, metric1: v1, metric2: v2, ...}
function mergeJsonlIntoCache(rows, runId) {
  const perMetric = new Map();
  for (const row of rows) {
    const step = row.step;
    if (step == null) continue;
    for (const [k, v] of Object.entries(row)) {
      if (k === "step") continue;
      let series = perMetric.get(k);
      if (!series) perMetric.set(k, series = { steps: [], values: [] });
      series.steps.push(step);
      series.values.push((typeof v === "number" && isFinite(v)) ? v : null);
    }
  }
  for (const [k, series] of perMetric) {
    if (!METRIC_CACHE[k]) METRIC_CACHE[k] = {};
    if (!METRIC_CACHE[k][runId]) METRIC_CACHE[k][runId] = { steps: [], values: [] };
    _mergeSeries(METRIC_CACHE[k][runId], series.steps, series.values);
  }
}

// ── Metric batch buffer (replaces per-step Plotly calls with one RAF flush) ────

function _scheduleFlush() {
  if (_rafPending) return;
  _rafPending = true;
  const gen = _flushGen;
  requestAnimationFrame(() => _flushPendingMetrics(gen));
}

function _flushPendingMetrics(gen = _flushGen) {
  // A frame queued for the previous experiment or socket must not consume the
  // new one's pending metrics, nor clear its scheduled flush.
  if (gen !== _flushGen) return;
  _rafPending = false;
  const pending = _pendingMetrics;
  _pendingMetrics = {};
  if (!DATA) return;

  let gotCurrentMetric   = false;
  let metricNamesChanged = false;
  let rebuilt            = false;
  const incrementalUpdates = [];

  for (const [runId, perMetric] of Object.entries(pending)) {
    for (const [mname, {steps, values}] of Object.entries(perMetric)) {
      if (!METRIC_CACHE[mname]) METRIC_CACHE[mname] = {};
      if (!METRIC_CACHE[mname][runId]) METRIC_CACHE[mname][runId] = { steps: [], values: [] };
      // A reconnect replays metrics the cache already has, and a history load
      // can overlap the live stream.  Merge by step instead of appending
      // duplicates to the chart.
      const merged = _mergeSeries(METRIC_CACHE[mname][runId], steps, values);
      if (merged.rebuilt) rebuilt = true;

      if (!DATA.metricNames.includes(mname)) {
        DATA.metricNames.push(mname);
        metricNamesChanged = true;
      }

      if (mname === metric && !merged.rebuilt) {
        gotCurrentMetric = true;
        if (!LAST_EMA_S[metric]) LAST_EMA_S[metric] = {};
        const [newSmoothed, newS] = _applyEmaIncremental(merged.values, LAST_EMA_S[metric][runId] ?? null);
        LAST_EMA_S[metric][runId] = newS;
        const lineIdx = _traceIndexMap[runId];
        if (lineIdx !== undefined) {
          const n      = Object.keys(_traceIndexMap).length;
          const dotIdx = n + lineIdx;
          const lastStep = merged.steps[merged.steps.length - 1];
          const lastY    = newSmoothed[newSmoothed.length - 1];
          incrementalUpdates.push({ lineIdx, dotIdx, newSteps: merged.steps, newSmoothed, lastStep, lastY });
        }
      } else if (mname === metric) {
        gotCurrentMetric = true;
      }
    }
  }

  if (metricNamesChanged) {
    DATA.metricNames.sort();
    if (!metric || !DATA.metricNames.includes(metric)) {
      metric = DATA.metricNames.find(m => m.includes("loss")) || DATA.metricNames[0];
      buildMetricSelect();
      buildActiveChart();
      return;
    }
    buildMetricSelect();
  }
  // Out-of-order or duplicate steps were merged into the middle of a series;
  // Plotly cannot extend that incrementally, so redraw from the cache.
  if (rebuilt) { dirtyTabs.add("sensitivity"); buildActiveChart(); return; }
  if (!gotCurrentMetric) return;

  if (activeTab === "curves" && !dirtyTabs.has("curves") && smoothAlpha === 0) {
    const lineIdxs = [], lineXs = [], lineYs = [];
    const dotIdxs  = [], dotXs  = [], dotYs  = [];
    for (const u of incrementalUpdates) {
      lineIdxs.push(u.lineIdx); lineXs.push(u.newSteps);  lineYs.push(u.newSmoothed);
      dotIdxs.push(u.dotIdx);   dotXs.push([u.lastStep]); dotYs.push([u.lastY]);
    }
    if (lineIdxs.length) {
      Plotly.extendTraces("chart-curves", { x: lineXs, y: lineYs }, lineIdxs);
      Plotly.restyle("chart-curves",      { x: dotXs,  y: dotYs  }, dotIdxs);
    }
    const vis = Object.keys(_traceIndexMap).length;
    document.getElementById("status").innerHTML =
      `${vis} / ${DATA.runs.length} runs visible` +
      (LIVE_RUNS.size ? `  •  ${LIVE_RUNS.size} live` : "") + hiddenNote();
  } else {
    buildActiveChart();
  }
  dirtyTabs.add("sensitivity");
}

// ── WebSocket live updates (replaces connectSSE from visualize.py) ────────────

function connectWS(expId, { reconnecting = false } = {}) {
  // Runs that were live when the old socket dropped may have logged (and even
  // finished) while we were disconnected; their history is fetched on reopen.
  const wasLive = new Set(LIVE_RUNS);
  if (_wsReconnTimer) { clearTimeout(_wsReconnTimer); _wsReconnTimer = null; }
  if (_ws) { _ws.close(); _ws = null; }
  const liveJobs = () => new Set([...JOBS.values()]
    .filter(j => j.status === "running" || j.status === "dispatched")
    .map(j => j.run_id));
  LIVE_RUNS       = reconnecting ? liveJobs() : new Set();
  LAST_EMA_S      = {};
  _flushGen      += 1;
  _pendingMetrics = {};
  _rafPending     = false;

  const url = wsURL(`/ws/experiments/${encodeURIComponent(expId)}`);
  const sock = _ws = new WebSocket(url);

  let pingInterval = null;
  sock.onopen = () => {
    if (sock !== _ws) return;
    setConnStatus("connected");
    pingInterval = setInterval(() => {
      if (sock === _ws && sock.readyState === WebSocket.OPEN)
        sock.send(JSON.stringify({ type: "ping" }));
    }, 30000);
    if (DATA) {
      // Fill the gap: metrics broadcast before this socket subscribed (after
      // the history snapshot, or while a dropped socket was down) are not
      // replayed.  Refetch job statuses and every live series; merging by
      // step drops what the cache already holds.
      const seq = _loadSeq;
      const ids = new Set([...wasLive, ...liveJobs()]);
      const metrics = ids.size
        ? _loadMetrics(expId, [...ids].map(id => ({ run_id: id })), seq)
        : Promise.resolve();
      Promise.all([_refreshJobs(expId), metrics]).then(() => {
        if (sock !== _ws || seq !== _loadSeq || !DATA) return;
        buildActiveChart();
      }).catch(() => {});
    }
  };

  sock.onclose = () => {
    clearInterval(pingInterval);
    if (sock !== _ws) return;  // replaced on purpose, not dropped
    const sel = document.getElementById("experiment-sel");
    if (sel && sel.value === expId && expId === LOADED_EXP) {
      setConnStatus("reconnecting");
      // Auto-reconnect if this experiment is still selected.
      _wsReconnTimer = setTimeout(() => {
        _wsReconnTimer = null;
        if (document.getElementById("experiment-sel")?.value === expId && expId === LOADED_EXP)
          connectWS(expId, { reconnecting: true });
      }, 3000);
    } else {
      setConnStatus("disconnected");
    }
  };

  sock.onerror = () => {};

  sock.onmessage = e => {
    // An event queued by the previous socket must not reach the new experiment.
    if (sock !== _ws || expId !== LOADED_EXP) return;
    let evt;
    try { evt = JSON.parse(e.data); } catch { return; }
    if (!DATA) return;

    if (evt.type === "metric") {
      MLStepTimer.onMetric(evt);
      const runId = evt.run_id;
      const step  = evt.step;
      if (!_pendingMetrics[runId]) _pendingMetrics[runId] = {};
      for (const [mname, val] of Object.entries(evt.data || {})) {
        const fval = (typeof val === "number" && isFinite(val)) ? val : null;
        if (!_pendingMetrics[runId][mname]) _pendingMetrics[runId][mname] = { steps: [], values: [] };
        _pendingMetrics[runId][mname].steps.push(step);
        _pendingMetrics[runId][mname].values.push(fval);
      }
      _scheduleFlush();
    }

    else if (evt.type === "job_started" || evt.type === "job_dispatched") {
      LIVE_RUNS.add(evt.run_id);
      setJobStatus(evt.run_id, evt.type === "job_started" ? "running" : "dispatched");
      // If this run isn't in DATA.runs yet (started after page load), schedule a
      // refresh to add it to the chart and give _traceIndexMap an entry for it.
      if (DATA && !DATA.runs.some(r => r.hash === evt.run_id))
        _scheduleJobRefresh(expId);
    }

    else if (evt.type === "job_done") {
      LIVE_RUNS.delete(evt.run_id);
      setJobStatus(evt.run_id, evt.status || (evt.success ? "done" : "failed"));
      // Retroactively reclassified singular-probe failures arrive in xfailed[].
      if (evt.xfailed && evt.xfailed.length) {
        for (const id of evt.xfailed) LIVE_RUNS.delete(id);
      }
      // New run may have appeared; refresh job list after a short delay.
      _scheduleJobRefresh(expId);
    }

    else if (evt.type === "job_updated" && "label" in evt) {
      // A rename: the run's legend and hover name follow its display name.
      const run = DATA.runs.find(r => r.hash === evt.run_id);
      if (run) {
        run.name = runDisplayName(evt);
        dirtyTabs.add("curves");  // only the curves legend and hover show names
        if (activeTab === "curves" && typeof Plotly !== "undefined") renderTab("curves");
      }
    }

    else if (evt.type === "experiment_done" || evt.type === "status_updated") {
      const exp = ALL_EXPS.find(e => e.experiment_id === expId);
      if (exp && evt.status) { exp.status = evt.status; renderRunBar(); }
    }
  };
}

function rememberJobs(jobs) {
  for (const j of jobs) { JOBS.set(j.run_id, j); MLStepTimer.seed(j); }
  renderRunBar();
}

function setJobStatus(runId, status) {
  const j = JOBS.get(runId);
  if (j) j.status = status;
  if (!selectedRun || runId === selectedRun) renderRunBar();
}

// combo is stored as a JSON string in the DB; parse it.
function parseCombo(raw) {
  if (!raw) return {};
  if (typeof raw === "string") { try { return JSON.parse(raw); } catch { return {}; } }
  return raw;
}

// Debounced job list refresh to pick up new runs.
let _jobRefreshTimer = null;
let _jobsRefreshSeq = 0;
function _scheduleJobRefresh(expId) {
  clearTimeout(_jobRefreshTimer);
  _jobRefreshTimer = setTimeout(() => _refreshJobs(expId), 3000);
}

async function _refreshJobs(expId) {
  const seq = _loadSeq, refresh = ++_jobsRefreshSeq;
  try {
    const r = await apiFetch(`/api/experiments/${encodeURIComponent(expId)}/jobs`);
    if (!r.ok) return;
    const jobs = await r.json();
    if (seq !== _loadSeq || refresh !== _jobsRefreshSeq || expId !== LOADED_EXP || !DATA) return;
    rememberJobs(jobs);
    const existing = new Set(DATA.runs.map(r => r.hash));
    let added = false;
    for (const j of jobs) {
      if (!existing.has(j.run_id)) {
        const combo = {};
        for (const [k, v] of Object.entries(parseCombo(j.combo))) combo[k] = String(v);
        DATA.runs.push({ name: runDisplayName(j), hash: j.run_id, combo });
        for (const [k, v] of Object.entries(combo)) {
          if (!DATA.dims[k]) { DATA.dims[k] = []; filters[k] = new Set(); }
          if (!DATA.dims[k].includes(v)) { DATA.dims[k].push(v); DATA.dims[k].sort(); filters[k].add(v); }
        }
        added = true;
      }
    }
    if (added) { buildColorBySelect(); buildFilters(); }
    // Fetch metrics for any new runs.
    await _loadMetrics(expId, jobs.filter(j => !existing.has(j.run_id)), seq);
    if (seq !== _loadSeq || refresh !== _jobsRefreshSeq || expId !== LOADED_EXP || !DATA) return;
    // Sync any newly discovered metric names and auto-select if unset.
    let metricNamesChanged = false;
    for (const mname of Object.keys(METRIC_CACHE)) {
      if (!DATA.metricNames.includes(mname)) {
        DATA.metricNames.push(mname);
        metricNamesChanged = true;
      }
    }
    if (metricNamesChanged) {
      DATA.metricNames.sort();
      if (!metric || !DATA.metricNames.includes(metric)) {
        metric = DATA.metricNames.find(m => m.includes("loss")) || DATA.metricNames[0];
      }
      buildMetricSelect();
    }
    if (added || metricNamesChanged) buildActiveChart();
  } catch {}
}

// ── Metric loading (new — replaces file-based approach from visualize.py) ─────

async function _loadMetrics(expId, jobs, seq = _loadSeq) {
  await Promise.all(jobs.map(async j => {
    try {
      const r = await apiFetch(
        `/api/experiments/${encodeURIComponent(expId)}/jobs/${encodeURIComponent(j.run_id)}/metrics`
      );
      if (!r.ok) return;
      const text = await r.text();
      // Another experiment may have been selected while this page was in flight;
      // its cache is not this run's cache any more.
      if (seq !== _loadSeq || expId !== LOADED_EXP) return;
      mergeJsonlIntoCache(parseJsonl(text), j.run_id);
    } catch {}
  }));
}

// ── Load experiment (replaces loadExperiment from visualize.py) ───────────────

async function loadExperiment(expId) {
  const seq = ++_loadSeq;
  LOADED_EXP = expId;
  // Keep Artifacts nav link in sync with the viewed experiment
  document.getElementById("nav-files").href = pageHref("files.html", { experiment: expId });
  MLCampaign.linkNav();

  expNameEl.classList.add("loading");
  expNameEl.textContent = "Fetching data…";
  hideDescription();
  document.getElementById("status").textContent = "";

  if (_ws) { _ws.close(); _ws = null; }
  clearTimeout(_jobRefreshTimer);
  DATA = null; METRIC_CACHE = {}; _traceIndexMap = {}; LAST_EMA_S = {}; LIVE_RUNS = new Set();
  // The ?run= highlight applies to the experiment named in the address only.
  _viewFromUrl = expId === INIT_EXP && !loadExperiment._done;
  selectedRun = _viewFromUrl ? (INIT_RUN || null) : null;
  loadExperiment._done = true;
  syncUrl();
  hiddenRuns = new Set(); JOBS = new Map(); MLStepTimer.clear();
  renderRunBar();
  _flushGen += 1;
  _pendingMetrics = {}; _rafPending = false;
  dirtyTabs.add("curves"); dirtyTabs.add("sensitivity"); dirtyTabs.add("optimization");
  purgeCharts();
  document.getElementById("main").classList.remove("no-metrics");

  try {
    const r = await apiFetch(`/api/experiments/${encodeURIComponent(expId)}/jobs`);
    if (seq !== _loadSeq) return;
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const jobs = await r.json();
    if (seq !== _loadSeq) return;
    rememberJobs(jobs);

    // Build manifest-like DATA structure.
    const dimValues = {};
    for (const j of jobs) {
      for (const [k, v] of Object.entries(parseCombo(j.combo))) {
        (dimValues[k] = dimValues[k] || new Set()).add(String(v));
      }
    }
    const dims = {};
    for (const [k, vs] of Object.entries(dimValues)) dims[k] = [...vs].sort();

    LIVE_RUNS = new Set(
      jobs.filter(j => j.status === "running" || j.status === "dispatched").map(j => j.run_id)
    );

    const manifest = {
      experiment: expId,
      dims,
      runs: jobs.map(j => ({
        name: runDisplayName(j),
        hash: j.run_id,
        combo: Object.fromEntries(Object.entries(parseCombo(j.combo)).map(([k, v]) => [k, String(v)])),
      })),
      metricNames: [],
      subDims: {},
      note: ALL_EXPS.find(e => e.experiment_id === expId)?.note || null,
    };

    // Load all metrics from JSONL files, then discover metric names.
    await _loadMetrics(expId, jobs, seq);
    if (seq !== _loadSeq) return;

    manifest.metricNames = Object.keys(METRIC_CACHE).sort();

    init(manifest);
    _viewFromUrl = false;

    expNameEl.classList.remove("loading");
    expNameEl.textContent = expId;
    mlTagEntity(expNameEl, expId, "", { skip: "results" });

    // Connect WS for live updates.
    connectWS(expId);

    // Initial chart.
    buildActiveChart();

  } catch (err) {
    if (seq !== _loadSeq) return;
    _viewFromUrl = false;
    expNameEl.classList.remove("loading");
    expNameEl.textContent = "Error";
    document.getElementById("status").textContent = "Failed to load: " + err;
    setConnStatus("disconnected");
  }
}

// ── Refresh experiment list (from visualize.py, adapted to manager API) ───────

let _expListSeq = 0;
async function refreshExperiments() {
  const seq = ++_expListSeq;
  try {
    const r = await apiFetch("/api/experiments");
    const experiments = await r.json();
    if (seq !== _expListSeq) return;
    _updateExperimentList(experiments);
    showSelected();
  } catch (err) {
    if (seq !== _expListSeq) return;
    document.getElementById("status").textContent = "Error refreshing: " + err;
  }
}

bindActions({ showOnly, hideRun, setSelectedRun, showHiddenRuns, morePills });

// The step timer in the highlight bar shows while the highlighted run is running.
MLStepTimer.mount(document.getElementById("run-bar-timer"), () =>
  selectedRun && activeTab === "curves" && JOBS.get(selectedRun)?.status === "running" ? selectedRun : null);

// ── Bootstrap (replaces the bottom fetch block from visualize.py) ─────────────

const _bootSeq = ++_expListSeq;
apiFetch("/api/experiments")
  .then(r => r.json())
  .then(experiments => {
    if (_bootSeq !== _expListSeq) return;
    MLCampaign.follow(experiments, INIT_EXP);
    _updateExperimentList(experiments, INIT_EXP);

    const sel = document.getElementById("experiment-sel");
    sel.onchange = () => loadExperiment(sel.value);
    document.getElementById("refresh-experiments").onclick = refreshExperiments;
    MLCampaign.bind(document.getElementById("campaign-sel"), () => {
      _updateExperimentList(ALL_EXPS);
      showSelected();
    });

    if (sel.value) return loadExperiment(sel.value);
    else {
      const el = document.getElementById("exp-name");
      el.classList.remove("loading");
      el.textContent = experiments.length ? "No experiments in this campaign" : "No experiments";
    }
  })
  .catch(err => {
    if (_bootSeq !== _expListSeq) return;
    const el = document.getElementById("exp-name");
    el.classList.remove("loading");
    el.textContent = "Error";
    document.getElementById("status").textContent = "Error fetching experiments: " + err;
    setConnStatus("disconnected");
  })
  // The sidebar's controls are built from the experiment's data; show the page
  // once they are, rather than letting them push each other down as they fill.
  .finally(() => MLChrome.ready());
