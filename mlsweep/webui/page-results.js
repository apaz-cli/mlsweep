const _urlParams = new URLSearchParams(location.search);
document.addEventListener("mlthemechange", () => { if (DATA) { buildFilters(); buildActiveChart(); } });
const INIT_EXP = _urlParams.get("experiment") || "";
const INIT_RUN = _urlParams.get("run") || "";
// The rest of the view, as syncUrl writes it.  It applies to INIT_EXP's first load.
const TABS = ["curves", "sensitivity", "optimization"];
const LEGEND_PLACES = ["out", "in", "off"];  // the curves legend: beside the plot, over it, or hidden
const INIT_VIEW = {
  tab: TABS.includes(_urlParams.get("tab")) ? _urlParams.get("tab") : "curves",
  metric: _urlParams.get("metric"),
  color: _urlParams.get("color"),
  legend: LEGEND_PLACES.includes(_urlParams.get("legend")) ? _urlParams.get("legend") : "out",
  smooth: Math.min(0.99, Math.max(0, parseFloat(_urlParams.get("smooth")) || 0)),
  maximize: _urlParams.get("maximize") === "1",
  hiddenRuns: _urlParams.getAll("hide_run"),
  // dim -> the values unchecked in its filter
  unchecked: Object.fromEntries([..._urlParams.keys()].filter(k => k.startsWith("hide."))
    .map(k => [k.slice(5), _urlParams.getAll(k)])),
};
let _viewFromUrl = false;  // set while INIT_EXP's first load applies INIT_VIEW

MLChrome.sidebar(document.getElementById("sidebar"));

// ── Constants & state (from visualize.py verbatim) ────────────────────────────

// The chart colors are the theme's (--series-1 onward).
const currentPalette = () => MLTheme.series();

let DATA         = null;  // experiment metadata (dims, runs, metricNames, subDims)
let METRIC_CACHE = {};    // metric_name → {run_hash: {steps, values}}, loaded on demand
let colorBy      = null;  // dim name to color by (curves tab), or EACH_RUN
// The color-by choice that gives every run a color of its own.  A dim name
// never starts with "_", so it cannot clash with one.
const EACH_RUN = "_run";
const defaultColorBy = () => Object.keys(DATA.dims)[0] || EACH_RUN;
let metric       = INIT_VIEW.metric || "loss";
let legendPlace  = INIT_VIEW.legend;  // one of LEGEND_PLACES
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
const VIEW_KEYS = ["experiment", "run", "tab", "metric", "color", "legend", "smooth", "maximize", "hide_run"];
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
    if (colorBy && colorBy !== defaultColorBy()) p.set("color", colorBy);
    if (legendPlace !== "out") p.set("legend", legendPlace);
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

// The theme's color *name* in a form Plotly reads.
const cssVar = name => MLTheme.color(name);
// A run with no color of its own.
const noColor = () => MLTheme.color("--text-muted");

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

// The theme's heat-map color at *t*, from --seq-lo (0) to --seq-hi (1).
const lerpColor = t => MLTheme.ramp(t);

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
  if (!finite.length) return new Map(runs.map(r => [r.hash, noColor()]));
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
  // Colored run by run: no legend, and no legend value to pick out.
  const perRun = isMetricColor || colorBy === EACH_RUN;
  let getColor, getGroup, showLegendFor;

  if (colorBy === EACH_RUN) {
    // By the run's place in the experiment, so a run keeps its color when
    // the filters hide others.
    const palette = currentPalette();
    const index   = new Map(DATA.runs.map((r, i) => [r.hash, i]));
    getColor        = r     => palette[index.get(r.hash) % palette.length] || noColor();
    getGroup        = r     => r.hash;
    showLegendFor   = ()    => false;
  } else if (isMetricColor) {
    const colorMap_ = metricColorsForRuns(DATA.runs, colorBy.slice(3));
    getColor        = r     => colorMap_.get(r.hash) || noColor();
    getGroup        = r     => r.hash;
    showLegendFor   = ()    => false;
  } else {
    const cmap      = colorMap(DATA.dims[colorBy] || []);
    const firstSeen = new Set();
    getColor  = r => cmap[r.combo[colorBy]] || noColor();
    getGroup  = r => String(r.combo[colorBy]);
    showLegendFor   = group => { const f = !firstSeen.has(group); if (f) firstSeen.add(group); return f; };
  }

  const plotBg   = cssVar("--plot-fill");
  const plotGrid = cssVar("--plot-grid");
  const plotText = cssVar("--plot-text");

  const mcache = METRIC_CACHE[metric] || {};
  // The legend has entries of its own (after the run traces), so dimming the
  // runs around a highlighted one never greys out the legend.
  const legendTraces = [];
  const lineTraces = runs.map(r => {
    const color   = getColor(r);
    const group   = getGroup(r);
    if (showLegendFor(group)) {
      legendTraces.push({ x: [null], y: [null], mode: "lines", line: { color, width: 2 },
                          name: group, legendgroup: group, showlegend: true, hoverinfo: "skip" });
    }
    const mdata   = mcache[r.hash] || {};
    return {
      x: mdata.steps  || [],
      y: ema(mdata.values || [], smoothAlpha),
      mode: "lines",
      line: { color, width: 1.5 },
      name: group,
      legendgroup: group,
      showlegend: false,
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

  const traces = [...lineTraces, ...dotTraces, ...legendTraces];
  _chartRunColors = runs.map(getColor);
  _chartRunGroups = perRun ? [] : runs.map(getGroup);
  if (selectedGroup !== null && !_chartRunGroups.includes(selectedGroup)) selectedGroup = null;

  Plotly.react("chart-curves", traces, {
    margin: { t: 20, r: 20, b: 50, l: 60 },
    xaxis: { title: "step", gridcolor: plotGrid, color: plotText, ...integerTicks(lineTraces.flatMap(t => t.x.length ? [t.x[0], t.x[t.x.length - 1]] : [])) },
    yaxis: { title: metric, gridcolor: plotGrid, color: plotText, autorange: true },
    font: { family: MLTheme.value("--font-sans") }, paper_bgcolor: plotBg, plot_bgcolor: "transparent",
    showlegend: legendPlace !== "off",
    legend: { groupclick: "toggleitem", itemdoubleclick: false, ...legendLayout(perRun ? null : colorBy) },
    hovermode: "closest",
  }, { responsive: true, scrollZoom: true, displaylogo: false,
       modeBarButtonsToAdd: perRun ? [] : [LEGEND_BUTTON] });

  // Capture trace-index map for incremental WS updates.
  _traceIndexMap = {};
  runs.forEach((r, i) => { _traceIndexMap[r.hash] = i; });
  _chartRunHashes = runs.map(r => r.hash);
  if (selectedRun && !_chartRunHashes.includes(selectedRun)) selectedRun = null;
  hoveredCurve = null;
  document.getElementById("chart-curves")._mlStyleKey = null;   // react drew the traces afresh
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
}

// The curves legend for legendPlace.  Over the plot it is a panel like the
// sidebar's filters: their fill, border and type, the dim name as a heading.
function legendLayout(title) {
  const text = cssVar("--plot-text");
  const base = { font: { size: 11, color: text },
                 title: title === null ? undefined : { text: title, font: { size: 11, color: text } } };
  if (legendPlace !== "in") return { ...base, bgcolor: "transparent", borderwidth: 0,
                                     x: 1.02, y: 1, xanchor: "left", yanchor: "top" };
  return { ...base, x: 0.99, y: 0.99, xanchor: "right", yanchor: "top",
           bgcolor: cssVar("--panel-fill"), bordercolor: cssVar("--border"), borderwidth: 1,
           font: { size: 12, color: cssVar("--text") },
           title: title === null ? undefined
             : { text: `<b>${escHtml(title)}</b>`, font: { size: 11, color: cssVar("--text-label") } } };
}

// A toolbar button that moves the legend: beside the plot, over it, hidden.
// A relayout, not a redraw, so the zoom stays.
const LEGEND_BUTTON = {
  name: "legend-place",
  title: "Move the legend: beside the plot, over it, hidden",
  icon: { width: 16, height: 16,
          path: "M1 2h14v12H1z M2.5 3.5v9h11v-9z M4 5.5h2v1H4z M7 5.5h5v1H7z M4 9.5h2v1H4z M7 9.5h5v1H7z" },
  click: gd => {
    legendPlace = LEGEND_PLACES[(LEGEND_PLACES.indexOf(legendPlace) + 1) % LEGEND_PLACES.length];
    syncUrl();
    const title = colorBy === EACH_RUN || colorBy.startsWith("_m:") ? null : colorBy;
    const upd = { showlegend: legendPlace !== "off" };
    for (const [k, v] of Object.entries(legendLayout(title))) upd["legend." + k] = v;
    Plotly.relayout(gd, upd);
  },
};

// How many runs the chart draws, out of the experiment's; with a legend value
// picked, how many of those it picks out.
function renderCurvesStatus() {
  if (activeTab !== "curves" || !DATA) return;
  const shown = _chartRunHashes.length;
  const live = _chartRunHashes.filter(h => LIVE_RUNS.has(h)).length;
  const count = selectedGroup !== null
    ? `${_chartRunGroups.filter(g => g === selectedGroup).length} / ${shown} runs highlighted`
    : `${shown} / ${DATA.runs.length} runs visible`;
  document.getElementById("status").innerHTML =
    count + (live ? `  •  ${live} live` : "") + hiddenNote();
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

let _chartRunColors = [];   // each run trace's color, in _chartRunHashes order
let _chartRunGroups = [];   // each run's color-by value, in the same order (none when coloring by a metric)
let selectedGroup = null;   // a legend value whose runs are picked out, or null
let hoveredCurve = null;    // the run under the pointer on the curves chart

// "#rrggbb", "#rgb" or "rgb(r,g,b)" with alpha *a*.  The runs dim through
// their colors rather than trace opacity: Chrome draws a faint band across the
// plot where many semi-transparent trace groups overlap.
function withAlpha(color, a) {
  if (a >= 1) return color;
  let m = /^#([0-9a-f]{3})$/i.exec(color);
  if (m) color = "#" + [...m[1]].map(c => c + c).join("");
  m = /^#([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(color);
  if (m) return `rgba(${parseInt(m[1], 16)},${parseInt(m[2], 16)},${parseInt(m[3], 16)},${a})`;
  m = /^rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)/i.exec(color);
  return m ? `rgba(${m[1]},${m[2]},${m[3]},${a})` : color;
}

// The highlighted run stands out; the run under the pointer thickens, so it
// is clear which one a click picks.
// A picked legend value keeps its runs bright and dims the rest the same way.
function curveStyle(hash, i) {
  const sel = hash === selectedRun, hov = hash === hoveredCurve;
  if (selectedRun) return { alpha: sel ? 1 : hov ? 0.65 : 0.12, width: sel ? 2.6 : hov ? 2.2 : 1.5 };
  if (selectedGroup !== null) {
    const inGroup = _chartRunGroups[i] === selectedGroup;
    return { alpha: inGroup || hov ? 1 : 0.12, width: hov ? 2.6 : inGroup ? 2 : 1.5 };
  }
  if (hoveredCurve) return { alpha: hov ? 1 : 0.45, width: hov ? 2.6 : 1.5 };
  return { alpha: 1, width: 1.5 };
}

// Click a legend entry to pick out its runs, again (or Esc) to stop.  The
// filters stay as they are: the legend only highlights.
function setSelectedGroup(val) {
  selectedGroup = val;
  if (val !== null && selectedRun && _chartRunGroups[_chartRunHashes.indexOf(selectedRun)] !== val) selectedRun = null;
  syncUrl();
  applyRunSelection();
}

// A copy of the highlighted run's line as the last trace, so it is drawn over
// the others.  (Plotly's zorder would do it, but it stops hover working.)
// The copy ignores the pointer, which reaches the run's own trace below.
const OVERLAY = "selected-overlay";
function syncSelectedOverlay() {
  const gd = document.getElementById("chart-curves");
  if (!gd.data) return;
  const at = gd.data.findIndex(t => t.meta === OVERLAY);
  const i = selectedRun ? _chartRunHashes.indexOf(selectedRun) : -1;
  if (i < 0 || !gd.data[i]) {
    if (at >= 0) Plotly.deleteTraces(gd, at);
    return;
  }
  const color = _chartRunColors[i] || noColor();
  if (at >= 0) {
    Plotly.restyle(gd, { x: [gd.data[i].x], y: [gd.data[i].y], "line.color": color }, [at]);
  } else {
    Plotly.addTraces(gd, { x: gd.data[i].x, y: gd.data[i].y, mode: "lines", line: { color, width: 2.6 },
                           hoverinfo: "skip", showlegend: false, meta: OVERLAY });
  }
}

function applyCurveStyles() {
  const n = _chartRunHashes.length;
  const gd = document.getElementById("chart-curves");
  if (!n || !gd.data || gd.data.length < 2 * n) return;
  const st = _chartRunHashes.map(curveStyle);
  const colors = st.map((x, i) => withAlpha(_chartRunColors[i] || noColor(), x.alpha));
  const widths = st.map(x => x.width);
  // One pass over the lines and their end dots, and none when nothing changed.
  const key = colors.join() + "|" + widths.join();
  if (gd._mlStyleKey === key) return;
  gd._mlStyleKey = key;
  Plotly.restyle(gd, { "line.color": [...colors, ...colors], "line.width": [...widths, ...widths],
                       "marker.color": [...colors, ...colors] }, [...Array(2 * n).keys()]);
}

function applyRunSelection() {
  applyCurveStyles();
  syncSelectedOverlay();
  renderRunBar();
  renderCurvesStatus();
}

// ↑/↓ (or k/j) step the highlight through the runs on the chart, best final
// value first (lowest unless the Optimization tab says to maximize).
function finalValue(hash) {
  const vals = ((METRIC_CACHE[metric] || {})[hash] || {}).values || [];
  for (let i = vals.length - 1; i >= 0; i--) if (vals[i] !== null && isFinite(vals[i])) return vals[i];
  return null;
}

// Within the picked legend value, if there is one.
function rankedRuns() {
  const finals = new Map(_chartRunHashes.map(h => [h, finalValue(h)]));
  const pool = selectedGroup === null ? _chartRunHashes
    : _chartRunHashes.filter((h, i) => _chartRunGroups[i] === selectedGroup);
  return [...pool].sort((a, b) => {
    const x = finals.get(a), y = finals.get(b);
    if (x === null || y === null) return (x === null) - (y === null);
    return optMinimize ? x - y : y - x;
  });
}

function stepSelectedRun(delta) {
  const order = rankedRuns();
  if (!order.length) return;
  const at = order.indexOf(selectedRun);
  const next = at < 0 ? (delta > 0 ? 0 : order.length - 1) : Math.max(0, Math.min(order.length - 1, at + delta));
  setSelectedRun(order[next]);
}

document.addEventListener("keydown", e => {
  if (activeTab !== "curves" || e.ctrlKey || e.metaKey || e.altKey || e.defaultPrevented) return;
  if (e.target.closest?.("input, textarea, select, [contenteditable]") || document.querySelector(".ml-dialog-backdrop, .ml-ctx")) return;
  const delta = { ArrowDown: 1, j: 1, ArrowUp: -1, k: -1 }[e.key];
  if (!delta) return;
  e.preventDefault();
  stepSelectedRun(delta);
});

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
  // The run under the pointer: thickened while there, and what a right-click names.
  gd.on("plotly_hover", e => {
    const pt = e.points && e.points[0];
    const n = _chartRunHashes.length;
    const hash = pt && n && pt.curveNumber < 2 * n ? _chartRunHashes[pt.curveNumber % n] : null;
    clearTimeout(unhoverTimer);
    if (hash !== hoveredCurve) { hoveredCurve = hash; applyCurveStyles(); }
  });
  // Moving along a curve unhovers and hovers again; wait a moment so that is
  // not a redraw each way.
  let unhoverTimer = null;
  gd.on("plotly_unhover", () => {
    clearTimeout(unhoverTimer);
    unhoverTimer = setTimeout(() => {
      if (hoveredCurve === null) return;
      hoveredCurve = null;
      applyCurveStyles();
    }, 80);
  });
  gd.addEventListener("contextmenu", e => {
    const r = hoveredCurve && DATA && DATA.runs.find(x => x.hash === hoveredCurve);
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
  // Only a click in the plot area itself (not the legend or the toolbar).
  gd.addEventListener("click", e => {
    const moved = downAt && Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 4;
    if (moved || !e.target.closest?.(".nsewdrag")) return;
    setTimeout(() => { if (Date.now() - lastCurveClick > 300) clearHighlight(); }, 0);
  });
  // The layout turns off the legend's double-click, so Plotly reports each
  // click at once instead of waiting to see whether a second follows.
  gd.on("plotly_legendclick", e => {
    const val = e.data[e.curveNumber]?.legendgroup;
    if (val === undefined || colorBy.startsWith("_")) return false;
    setSelectedGroup(val === selectedGroup ? null : val);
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

// The bar reads as a path: the experiment, then the legend value picked out,
// then the highlighted run, each step with its × to drop it.  The buttons on
// the right are for the last step.
function renderRunBar() {
  const r = selectedRun && activeTab === "curves" && DATA ? DATA.runs.find(x => x.hash === selectedRun) : null;
  renderExpSummary(!!r);
  renderCrumbs(r);
  if (r) renderRunLinks(r);
  MLStepTimer.tick();
}

function renderCrumbs(r) {
  const el = document.getElementById("crumbs");
  const sep = `<span class="crumb-sep">›</span>`;
  let html = "";
  if (selectedGroup !== null && activeTab === "curves") {
    const n = _chartRunGroups.filter(g => g === selectedGroup).length;
    const label = `<span class="rb-k">${escHtml(colorBy)} =</span> ${escHtml(selectedGroup)} · ${n} run${n === 1 ? "" : "s"}`;
    html += sep + `<span class="crumb crumb-group">`
      + (r ? `<button class="crumb-label" title="Back to these runs" ${act("setSelectedRun", null)}>${label}</button>`
           : `<span class="crumb-label">${label}</span>`)
      + `<button class="crumb-x" title="Stop picking out these runs" aria-label="Stop picking out these runs" ${act("setSelectedGroup", null)}>×</button></span>`;
  }
  if (r) {
    const color = _chartRunColors[_chartRunHashes.indexOf(r.hash)] || noColor();
    const job = JOBS.get(r.hash);
    const settings = orderedComboEntries(r.combo, null).map(([k, v]) => `${k}=${v}`).join("  ");
    const tip = [r.name !== r.hash ? r.hash : "", settings].filter(Boolean).join("\n");
    html += sep + `<span class="crumb crumb-run">`
      + `<span class="color-swatch" style="background:${escHtml(color)}"></span>`
      + `<span class="rb-name" title="${escHtml(tip)}" ${mlEntityAttrs(DATA.experiment, r.hash, { title: r.name, skip: "results", codeFiles: job?.code_files })}>${escHtml(r.name)}</span>`
      + (job ? `<span class="rb-status"${job.reason ? ` title="${escHtml(job.reason)}"` : ""}>${badge(job.status)}</span>` : "")
      + rankHtml(r.hash)
      + `<button class="crumb-x" title="Clear the highlight (Esc)" aria-label="Clear the highlight" ${act("setSelectedRun", null)}>×</button></span>`;
  }
  el.innerHTML = html;
  // The steps give the counts, so the bar's status line steps aside for them.
  document.getElementById("exp-bar").classList.toggle("picking", !!html);
}

// ── The bar's buttons ─────────────────────────────────────────────────────────
// The pages an experiment or run leads to as icon buttons, as on the
// Experiments page, then downloads, and the ⋯ menu of what can be changed.
const BAR_ICONS = {
  download: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><rect x="1.5" y="2.5" width="13" height="3" rx="0.8"/><path d="M2.5 5.5v8h11v-8"/><path d="M8 7.5v4m-1.8-1.8L8 11.5l1.8-1.8"/></svg>',
  hide: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><path d="M1.5 8s2.4-4.5 6.5-4.5S14.5 8 14.5 8s-2.4 4.5-6.5 4.5S1.5 8 1.5 8z"/><circle cx="8" cy="8" r="2"/><path d="M2.5 13.5l11-11"/></svg>',
  clear: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M4 4l8 8M12 4l-8 8"/></svg>',
};
const SEP = '<span class="vi-sep"></span>';


function toggleExpDownloads() {
  const e = MLActions.expUrl(LOADED_EXP);
  toggleMenu(this, `dl:${LOADED_EXP}`, [
    { label: "Metrics (zip)", href: authURL(`${e}/metrics.zip`) },
    { label: "Logs (zip)", href: authURL(`${e}/logs.zip`) },
    { label: "Artifacts (zip)", href: authURL(`${e}/artifacts.zip`) },
    { label: "Everything (zip)", href: authURL(`${e}/download`), divider: true },
  ]);
}

function toggleRunDownloads(runId) {
  const j = `${MLActions.expUrl(LOADED_EXP)}/jobs/${encodeURIComponent(runId)}`;
  toggleMenu(this, `dl:${LOADED_EXP}/${runId}`, [
    { label: "Training log", href: authURL(`${j}/logs`) },
    { label: "Artifacts (zip)", href: authURL(`${j}/artifacts.zip`) },
  ]);
}

function toggleExpManage() {
  const exp = ALL_EXPS.find(e => e.experiment_id === LOADED_EXP) || {};
  const st = exp.status;
  const items = [
    { label: "Rename…", act: act("barRenameExperiment") },
    { label: "Edit description…", act: act("editDescription") },
    { label: "Copy experiment ID", act: act("copyText", LOADED_EXP, "Copied the experiment ID") },
  ];
  const verbs = [];
  if (st === "running") verbs.push({ label: "Pause", act: act("barSetStatus", "paused") });
  if (st === "paused") verbs.push({ label: "Unpause", act: act("barSetStatus", "running") });
  if (st === "running" || st === "paused") verbs.push({ label: "Stop…", act: act("barSetStatus", "aborted"), danger: true });
  if (verbs.length) items.push({ ...verbs[0], divider: true }, ...verbs.slice(1));
  items.push({ label: "Move to campaign…", act: act("barMoveExperiment"), divider: true });
  items.push({ label: "Delete…", act: act("barDeleteExperiment"), danger: true });
  toggleMenu(this, `manage:${LOADED_EXP}`, items);
}

function toggleRunManage(runId) {
  const j = JOBS.get(runId) || {};
  const items = [
    { label: "Rename…", act: act("barRenameRun", runId) },
    { label: "Copy run ID", act: act("copyText", runId, "Copied the run ID") },
  ];
  const verbs = [];
  if (MLActions.RUN.active.includes(j.status)) verbs.push({ label: "Cancel", act: act("barRunAction", runId, "cancel"), danger: true });
  if (MLActions.RUN.unsuccessful.includes(j.status)) verbs.push({ label: "Retry", act: act("barRunAction", runId, "retry") });
  if (verbs.length) items.push({ ...verbs[0], divider: true }, ...verbs.slice(1));
  if (MLActions.RUN.finished.includes(j.status)) {
    items.push({ label: "Move to experiment…", act: act("barMoveRun", runId), divider: true });
    items.push({ label: "Delete…", act: act("barPurgeRun", runId), danger: true });
  }
  toggleMenu(this, `manage:${LOADED_EXP}/${runId}`, items);
}

async function barRenameExperiment() {
  const exp = ALL_EXPS.find(e => e.experiment_id === LOADED_EXP);
  if (!exp) return;
  const name = await MLActions.renameExperiment(exp);
  if (name === null) return;
  exp.name = name;
  await refreshExperiments();
  document.getElementById("exp-name").textContent = name;
}

async function barSetStatus(status) {
  const exp = ALL_EXPS.find(e => e.experiment_id === LOADED_EXP);
  if (!await MLActions.setStatus(LOADED_EXP, status)) return;
  if (exp) exp.status = status;
  renderRunBar();
  refreshExperiments();
}

async function barMoveExperiment() {
  const exp = ALL_EXPS.find(e => e.experiment_id === LOADED_EXP);
  if (!exp) return;
  const target = await MLActions.moveToCampaign(exp, ALL_EXPS);
  if (!target) return;
  // Follow it, so it stays on screen in its new campaign.
  exp.campaign = target;
  if (MLCampaign.get() !== MLCampaign.ALL) MLCampaign.set(target);
  await refreshExperiments();
}

async function barDeleteExperiment() {
  if (await MLActions.deleteExperiment(LOADED_EXP)) await refreshExperiments();
}

async function barRenameRun(runId) {
  const j = JOBS.get(runId);
  const label = await mlRenameRun(LOADED_EXP, runId, j?.label);
  if (label !== undefined && j) j.label = label;   // the legend follows over the experiment's stream
}

async function barRunAction(runId, action) {
  if (await postRunAction(LOADED_EXP, runId, action)) _scheduleJobRefresh(LOADED_EXP);
}

async function barMoveRun(runId) {
  if (await MLActions.moveRun(LOADED_EXP, runId, ALL_EXPS)) await loadExperiment(LOADED_EXP);
}

async function barPurgeRun(runId) {
  if (await MLActions.purgeRun(LOADED_EXP, runId)) await loadExperiment(LOADED_EXP);
}

// Where the highlighted run places by final value, and the keys that move on.
function rankHtml(hash) {
  const order = rankedRuns(), at = order.indexOf(hash);
  if (at < 0 || order.length < 2) return "";
  const tip = `By final ${metric}, ${optMinimize ? "lowest" : "highest"} first. ↑/↓ or k/j for the next.`;
  return `<span class="rb-rank" title="${escHtml(tip)}">${ordinal(at + 1)} of ${order.length}</span>`;
}

function ordinal(n) {
  const s = ["th", "st", "nd", "rd"], v = n % 100;
  return n + (s[(v - 20) % 10] || s[v] || s[0]);
}

function renderRunLinks(r) {
  const job = JOBS.get(r.hash);
  document.getElementById("run-bar-links").innerHTML =
    viewIconsHtml(MLViews.runItems(DATA.experiment, r.hash, { codeFiles: job?.code_files }), {
      skip: ["results"], inline: true, whose: "this run", manage: act("toggleRunManage", r.hash),
      extra: SEP + iconButtonHtml(BAR_ICONS.download, "Download this run's log or files", `aria-haspopup="true" ${act("toggleRunDownloads", r.hash)}`, { cls: "btn-menu" })
        + iconButtonHtml(BAR_ICONS.hide, "Hide this run", act("hideRun", r.hash)),
    });
}


// No run highlighted: the experiment's status and run counts by status (the
// name and the chart's status line are fixed elements beside them), and its
// other pages.
const COUNT_ORDER = ["running", "dispatched", "pending", "done", "failed", "xfailed", "cancelled", "pruned"];
// The experiment's status, then its runs by status unless a run is
// highlighted (which needs the room), and its buttons when they are the bar's.
function renderExpSummary(compact) {
  const countsEl = document.getElementById("exp-bar-counts");
  const links = document.getElementById("run-bar-links");
  const expId = LOADED_EXP;
  if (!expId || !DATA) {
    countsEl.innerHTML = links.innerHTML = "";
    return;
  }
  const exp = ALL_EXPS.find(e => e.experiment_id === expId);
  // With a run highlighted the run's own status is the one that matters.
  if (compact) { countsEl.innerHTML = ""; return; }
  const counts = {};
  for (const j of JOBS.values()) counts[j.status] = (counts[j.status] || 0) + 1;
  const statuses = Object.keys(counts).sort((a, b) =>
    (COUNT_ORDER.indexOf(a) + 1 || 99) - (COUNT_ORDER.indexOf(b) + 1 || 99));
  countsEl.innerHTML = (exp?.status ? badge(exp.status) : "") + statuses.map(st => badge(st, `${counts[st]} ${st}`)).join("");
  const whose = exp?.name || expId;
  links.innerHTML = viewIconsHtml(MLViews.expItems(expId), {
    skip: ["results"], inline: true, whose, manage: act("toggleExpManage"),
    extra: SEP + iconButtonHtml(BAR_ICONS.download, `Download ${whose}'s metrics, logs or files`, `aria-haspopup="true" ${act("toggleExpDownloads")}`, { cls: "btn-menu" }),
  });
}
MLViews.onChange(renderRunBar);

function hiddenNote() {
  return hiddenRuns.size
    ? `  ·  <button class="link-btn" title="Show the hidden runs again" ${act("showHiddenRuns")}>${hiddenRuns.size} hidden, show</button>`
    : "";
}

// The highlighted run goes first, then the picked legend value.
function clearHighlight() {
  if (selectedRun) setSelectedRun(null);
  else if (selectedGroup !== null) setSelectedGroup(null);
}

document.addEventListener("keydown", e => {
  if (e.key === "Escape" && !e.target.closest("input, textarea, select")) clearHighlight();
});

// ── Tab: Sensitivity (from visualize.py verbatim) ────────────────────────────

function buildSensitivityChart() {
  const runs    = visibleRuns();
  const plotBg  = cssVar("--plot-fill");
  const plotText = cssVar("--plot-text");
  const plotGrid = cssVar("--plot-grid");

  const effects = computeDimEffects(runs);
  if (!effects.length) {
    Plotly.react("chart-sensitivity", [], { font: { family: MLTheme.value("--font-sans") }, paper_bgcolor: plotBg, plot_bgcolor: "transparent" }, { responsive: true, displaylogo: false });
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
    font: { family: MLTheme.value("--font-sans") }, paper_bgcolor: plotBg, plot_bgcolor: "transparent",
    legend: { bgcolor: "transparent", font: { size: 10, color: plotText } },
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

  const plotBg   = cssVar("--plot-fill");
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
      font: { family: MLTheme.value("--font-sans") }, paper_bgcolor: plotBg, plot_bgcolor: "transparent",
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
    font: { family: MLTheme.value("--font-sans") }, paper_bgcolor: plotBg, plot_bgcolor: "transparent",
    legend: { bgcolor: "transparent", font: { size: 11, color: plotText }, x: 1, xanchor: "right", y: 1 },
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
      font: { family: MLTheme.value("--font-sans") }, paper_bgcolor: plotBg, plot_bgcolor: "transparent",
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
        swatch.style.background = cmap_[val] || noColor();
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

  for (const dim of [EACH_RUN, ...Object.keys(DATA.dims)]) {
    const id    = "cbr-" + dim;
    const input = document.createElement("input");
    input.type = "radio"; input.name = "color-by"; input.id = id; input.value = dim;

    const lbl = document.createElement("label");
    lbl.htmlFor = id;
    const info = subDimInfo[dim];
    lbl.textContent = dim === EACH_RUN ? "each run" : info ? `${dim} (${info.parentValue})` : dim;
    lbl.title = dim === EACH_RUN ? "Give every run its own color" : `Color the curves by ${dim}`;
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
  colorBy = _viewFromUrl && (INIT_VIEW.color in DATA.dims || INIT_VIEW.color === EACH_RUN) ? INIT_VIEW.color
    : defaultColorBy();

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
  MLCampaign.setExperiment(null);
  if (_wsReconnTimer) { clearTimeout(_wsReconnTimer); _wsReconnTimer = null; }
  if (_ws) { _ws.onclose = null; _ws.close(); _ws = null; }
  clearTimeout(_jobRefreshTimer);
  DATA = null; METRIC_CACHE = {}; LIVE_RUNS = new Set();
  _pendingMetrics = {}; _rafPending = false;
  purgeCharts();
  document.getElementById("main").classList.remove("no-metrics");
  ["metric-sel", "color-by", "filters"].forEach(id => { document.getElementById(id).innerHTML = ""; });
  JOBS = new Map(); selectedRun = null; selectedGroup = null;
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
      if (selectedRun && lineIdxs.includes(_traceIndexMap[selectedRun])) syncSelectedOverlay();
    }
    renderCurvesStatus();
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
  MLCampaign.setExperiment(expId);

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
  selectedGroup = null;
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
    MLCampaign.storeExperiments(experiments);
    _updateExperimentList(experiments);
    showSelected();
  } catch (err) {
    if (seq !== _expListSeq) return;
    document.getElementById("status").textContent = "Error refreshing: " + err;
  }
}

bindActions({
  showOnly, hideRun, setSelectedRun, setSelectedGroup, showHiddenRuns, editDescription, copyText,
  toggleExpDownloads, toggleRunDownloads, toggleExpManage, toggleRunManage,
  barRenameExperiment, barSetStatus, barMoveExperiment, barDeleteExperiment,
  barRenameRun, barRunAction, barMoveRun, barPurgeRun,
});

// The step timer in the highlight bar shows while the highlighted run is running.
MLStepTimer.mount(document.getElementById("run-bar-timer"), () =>
  selectedRun && activeTab === "curves" && JOBS.get(selectedRun)?.status === "running" ? selectedRun : null);

// ── Bootstrap (replaces the bottom fetch block from visualize.py) ─────────────

function bootWith(experiments) {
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
}

// The list the last page fetched loads the experiment the URL names at once,
// and the page's own list replaces it as it arrives.
const _cachedExps = MLCampaign.cachedExperiments(INIT_EXP);
const _bootSeq = ++_expListSeq;
(_cachedExps
  ? Promise.resolve().then(() => { const p = bootWith(_cachedExps); refreshExperiments(); return p; })
  : apiFetch("/api/experiments")
    .then(r => r.json())
    .then(experiments => {
      if (_bootSeq !== _expListSeq) return;
      MLCampaign.storeExperiments(experiments);
      return bootWith(experiments);
    }))
  .catch(err => {
    if (!_cachedExps && _bootSeq !== _expListSeq) return;
    const el = document.getElementById("exp-name");
    el.classList.remove("loading");
    el.textContent = "Error";
    document.getElementById("status").textContent = "Error fetching experiments: " + err;
    setConnStatus("disconnected");
  });
