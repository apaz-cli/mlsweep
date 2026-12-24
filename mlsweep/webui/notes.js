// mlsweep Notes: an Obsidian-style editor over the manager's notes clone.
//
// Everything the server sends that came from a file is untrusted: rendered
// markdown goes through DOMPurify, names are set with textContent, and raw
// files are fetched from /api/notes/raw, which never serves active content.
"use strict";

// ── API ─────────────────────────────────────────────────────────────
const _qp = new URLSearchParams(location.search);

const q = encodeURIComponent;
const TREE_ORDER = new Intl.Collator(undefined, { sensitivity: "base", numeric: true });
function rawURL(path, extra = "") { return authURL(`/api/notes/raw?path=${q(path)}${extra}`); }


document.addEventListener("mlthemechange", () => { if (typeof Graph !== "undefined" && Graph.legend) { Graph.drawLegend(); Graph.redraw(); } });

// ── Small utilities ────────────────────────────────────────────────────────────
const $ = id => document.getElementById(id);
const esc = escHtml;  // from dialog.js
const basename = p => p.split("/").pop();
const dirname = p => { const i = p.lastIndexOf("/"); return i < 0 ? "" : p.slice(0, i); };
const joinPath = (d, n) => d ? d + "/" + n : n;
const extOf = p => { const n = basename(p); const i = n.lastIndexOf("."); return i <= 0 ? "" : n.slice(i + 1).toLowerCase(); };
const stemOf = p => { const n = basename(p); const i = n.lastIndexOf("."); return i <= 0 ? n : n.slice(0, i); };
const isMd = p => /\.(md|markdown)$/i.test(p);
// The display name for an experiment; the full ID stays in titles and links.
const shortExp = id => (S.experiments.get(id) || {}).name || id;
const HEADING_RE = /^(#{1,6})\s+(.*?)\s*#*\s*$/;
const TASK_RE = /^(\s*(?:[-*+]|\d+[.)])\s+\[)( |x|X)(\])/;
const LV_FENCE = /^\s{0,3}(`{3,}|~{3,})/;

// Fence state after `line`: an open ``` / ~~~ marker, "$$" inside display math, or null.
function lvNextFence(fence, line) {
  if (fence === "$$") return line.includes("$$") ? null : fence;
  if (fence) return line.trim().startsWith(fence) && line.trim().replace(/[`~]/g, "") === "" ? null : fence;
  const m = LV_FENCE.exec(line);
  if (m) return m[1];
  if (/^\s*\$\$/.test(line) && (line.match(/\$\$/g) || []).length === 1) return "$$";
  return null;
}
// Calls fn(line, i) for each of `lines` outside code and display math.
function forEachProseLine(lines, fn) {
  let fence = null;
  for (let i = 0; i < lines.length; i++) {
    const was = fence;
    fence = lvNextFence(fence, lines[i]);
    if (!was && !fence && fn(lines[i], i) === false) return;
  }
}
// Where the box of the n-th task in `lines` is: { line, ch }, or null.
function findTask(lines, want) {
  let n = 0, found = null;
  forEachProseLine(lines, (text, i) => {
    const m = TASK_RE.exec(text);
    if (m && n++ === want) { found = { line: i, ch: m[1].length }; return false; }
  });
  return found;
}
// What to write inside [[ ]] to link to p from the note src: the bare name if that finds it.
const wikiName = (p, src) => isMd(p) ? (Resolver.wiki(src, stemOf(p)) === p ? stemOf(p) : p.replace(/\.md$/i, "")) : basename(p);
// A link to a note, or an embed of any other file.
const embedText = p => isMd(p) ? `[[${stemOf(p)}]]` : `![[${basename(p)}]]`;
const attachDir = t => t && t.path ? dirname(t.path) : "";
const treeRow = path => [...document.querySelectorAll("#tree .tnode.file")].find(n => n.dataset.path === path);
function downloadFile(path) { const a = el("a"); a.href = rawURL(path, "&download=1"); a.download = basename(path); a.click(); }
// Front matter lines as a key/value block.
function propsEl(lines) {
  const props = el("div", "props");
  for (const line of lines) {
    const m = /^([^:#]+):\s*(.*)$/.exec(line);
    if (m) props.append(el("span", "k", m[1].trim()), el("span", "v", m[2].trim()));
  }
  return props;
}
// This page's remembered settings: MLPrefs (chrome.js) names "notes_<k>".
const store = {
  get: (k, d) => MLPrefs.get("notes_" + k, d),
  set: (k, v) => MLPrefs.set("notes_" + k, v),
};
function debounce(fn, ms) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }
function ago(ts) {
  const d = Date.now() / 1000 - ts;
  if (d < 45) return "just now";
  if (d < 90) return "1m ago";
  if (d < 3600) return Math.round(d / 60) + "m ago";
  if (d < 86400) return Math.round(d / 3600) + "h ago";
  if (d < 7 * 86400) return Math.round(d / 86400) + "d ago";
  return new Date(ts * 1000).toLocaleDateString();
}
function dayLabel(ts) {
  const d = new Date(ts * 1000), now = new Date();
  const k = x => x.toDateString();
  if (k(d) === k(now)) return "Today";
  const y = new Date(now); y.setDate(now.getDate() - 1);
  if (k(d) === k(y)) return "Yesterday";
  return d.toLocaleDateString(undefined, { weekday: "long", month: "short", day: "numeric" });
}
// A person keeps their avatar color in every theme.
const AVATAR_COLORS = ["#4c9be8", "#e07b00", "#2ca02c", "#d62728", "#9467bd", "#17becf", "#e377c2", "#8c564b", "#bcbd22", "#1a56c4"]; // fixed color
function hashStr(s) { let h = 2166136261; for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); } return h >>> 0; }
function avatar(name) {
  const a = el("span", "avatar", (name || "?").replace(/[^A-Za-z0-9]/g, "").slice(0, 1) || "?");
  a.style.background = AVATAR_COLORS[hashStr(name || "") % AVATAR_COLORS.length];
  a.title = name;
  return a;
}
function toast(msg, kind = "") {
  const t = el("div", "toast " + kind, msg);
  $("toasts").appendChild(t);
  setTimeout(() => { t.style.transition = "opacity .3s"; t.style.opacity = "0"; setTimeout(() => t.remove(), 320); }, kind === "err" ? 6000 : 3200);
}

const ICONS = {
  ...FILE_ICONS,   // chrome.js: md, image, pdf, video, audio, model, text, binary, dir
  graph: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="4" cy="4" r="2"/><circle cx="12" cy="5" r="2"/><circle cx="7" cy="12.5" r="2"/><path d="M5.8 4.3 10 4.8M5 5.8l1.4 4.9M10.8 6.6 8.3 11"/></svg>',
  diff: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"><path d="M4 2v8M1 6h6M9 12h6"/><circle cx="12" cy="4" r="2"/></svg>',
  term: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><rect x="1.5" y="2.5" width="13" height="11" rx="1.5"/><path d="m4.5 6 2 2-2 2M8.5 10.5h3"/></svg>',
};
// The tree's own `kind` (from the server's _notes.kind_of) when the file is
// known; chrome.js's extension rules cover paths not in the tree yet.
function kindOf(path) {
  const known = S.fileMap.get(path);
  return known ? known.kind : fileKindOf(path);
}
const iconFor = path => ICONS[kindOf(path)] || ICONS.binary;

// ── State ──────────────────────────────────────────────────────────────────────
const S = {
  enabled: null,          // null = unknown, false = notes not configured
  status: null,
  version: "",
  files: [],              // [{path,size,mtime,kind}]
  fileMap: new Map(),
  dirs: [],
  index: null,            // {links, mentions, experiments}
  indexVersion: "",
  experiments: new Map(), // id -> {status, campaign, name}
  tabs: [],               // see newTab(); each is in one group (notes-layout.js)
  openDirs: new Set(store.get("openDirs", [])),
  recent: store.get("recent", []),
  navBack: [], navFwd: [],
  seenMtime: store.get("seenMtime", Date.now() / 1000),
  lint: null,
  ownSaves: new Map(),    // path -> mtime of our own last save (not "fresh")
  protectedDirs: new Set(),
};


// ── Link resolution (mirrors _notes.Resolver; tests/test_notes_parity.py holds them together) ──
const Resolver = {
  byName: new Map(), lower: new Map(),
  rebuild() {
    this.byName = new Map(); this.lower = new Map();
    for (const path of S.files.map(f => f.path).sort()) {
      this.lower.set(path.toLowerCase(), path);
      const add = k => { const a = this.byName.get(k) || []; a.push(path); this.byName.set(k, a); };
      add(basename(path).toLowerCase());
      if (isMd(path)) add(stemOf(path).toLowerCase());
    }
  },
  closest(src, cands) {
    const sd = dirname(src || "");
    const same = cands.filter(c => dirname(c) === sd);
    if (same.length) return same[0];
    const byCode = (a, b) => (a < b ? -1 : a > b ? 1 : 0);
    return [...cands].sort((a, b) => (a.split("/").length - b.split("/").length) || a.length - b.length || byCode(a, b))[0];
  },
  wiki(src, target) {
    target = target.trim().replace(/^\/+/, "");
    if (!target) return null;
    const cands = /\.(md|markdown)$/i.test(target) ? [target] : [target, target + ".md"];
    let name = target;
    if (target.includes("/")) {
      for (const c of cands) { const hit = this.lower.get(c.toLowerCase()); if (hit) return hit; }
      name = basename(target);
    }
    const hits = this.byName.get(name.toLowerCase());
    return hits ? this.closest(src, hits) : null;
  },
  relative(src, href) {
    if (href.startsWith("#") || href.startsWith("//") || /^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(href)) return null;
    let p = href.split("#")[0].split("?")[0];
    try { p = decodeURIComponent(p); } catch {}
    if (!p) return null;
    const parts = p.startsWith("/") ? [] : dirname(src || "").split("/").filter(Boolean);
    for (const seg of p.split("/")) {
      if (seg === "" || seg === ".") continue;
      if (seg === "..") { if (!parts.length) return null; parts.pop(); } else parts.push(seg);
    }
    const j = parts.join("/");
    return this.lower.get(j.toLowerCase()) || (extOf(j) ? null : this.lower.get((j + ".md").toLowerCase())) ||
      this.lower.get(p.replace(/^\/+/, "").toLowerCase()) || null;
  },
};

// ── Status & sync ──────────────────────────────────────────────────────────────
let lastCommitReq = 0;
function renderSyncState() {
  const st = S.status;
  const dots = [$("nav-sync-dot"), $("foot-dot")];
  let cls = "off", nav = "Notes off", foot = "Notes are not enabled";
  if (st && st.enabled) {
    if (st.last_error) { cls = "err"; nav = "Git error"; foot = st.last_error; }
    else { cls = ""; nav = "Notes"; foot = `${st.branch} · ${st.head}`; }
  }
  for (const d of dots) d.className = "sync-dot " + cls;
  $("nav-sync-text").textContent = nav;
  $("foot-text").textContent = foot;
  $("foot-text").title = st && st.last_error ? st.last_error : (st && st.enabled ? `${st.root}
clone: mlsweep notes clone DIR
remote: ${st.remote}
head: ${st.head}` : "");
  if (st && st.enabled) {
    $("vault-name").innerHTML = "";
    $("vault-name").append(document.createTextNode(st.name), el("span", "branch", st.branch));
    $("vault-name").title = st.root;
  }
}
async function commitNow() {
  if (Date.now() - lastCommitReq < 1500) return;
  lastCommitReq = Date.now();
  await flushSaves();
  $("btn-sync").disabled = true;
  try {
    const r = await api("/api/notes/commit", { method: "POST" });
    S.status = r.status; renderSyncState();
    if (r.error) toast("Commit failed: " + r.error, "err");
    else toast(r.committed ? `Committed ${r.committed} file(s)` : "Nothing to commit", "ok");
    await poll(true);
  } catch (e) { toast("Commit failed: " + e.message, "err"); }
  finally { $("btn-sync").disabled = false; }
}
$("btn-sync").onclick = commitNow;
$("nav-sync").onclick = commitNow;

let polling = false;
let pollAgain = false;
async function poll(force = false) {
  // A force refresh requested while a poll is running must not be dropped;
  // queue it so the status/tree catch up with the commit that asked for it.
  if (polling) { pollAgain = pollAgain || force; return; }
  polling = true;
  try {
    const st = await api("/api/notes/status");
    const wasEnabled = S.enabled;
    S.enabled = !!st.enabled;
    S.status = st;
    renderSyncState();
    if (!S.enabled) { if (wasEnabled !== false) showSetup(); return; }
    if (force || st.version !== S.version) {
      const first = !S.version;
      S.version = st.version;
      await loadTree();
      if (!first) await checkOpenTabs();
      S.index = null;
      // Views drawn from the folder (graph, start page) catch up.
      for (const g of Groups.values()) { const t = tabById(g.active); if (!t || !tabType(t).ownRefresh) renderGroup(g); }
      refreshRight();
    }
  } catch (e) {
    if (e.status === 401) { $("foot-text").textContent = "Unauthorized: open the dashboard with ?token=…"; }
    else { $("nav-sync-dot").className = "sync-dot err"; $("nav-sync-text").textContent = "Manager unreachable"; }
  } finally {
    polling = false;
    if (pollAgain) { pollAgain = false; poll(true); }
  }
}

let experimentsSeq = 0;
async function loadExperiments() {
  const seq = ++experimentsSeq;
  try {
    const exps = await api("/api/experiments");
    if (seq !== experimentsSeq) return;   // a newer list owns the page
    S.experiments = new Map(exps.map(e => [e.experiment_id, { status: e.status, campaign: e.campaign, name: e.name, jobs: e.job_counts }]));
  } catch { /* keep the old list */ }
}

let indexSeq = 0;
async function ensureIndex() {
  const version = S.version;
  if (S.index && S.indexVersion === version) return S.index;
  const seq = ++indexSeq;
  try {
    const idx = await api("/api/notes/index");
    // The folder moved on while this index was being built.  Do not cache it
    // under the newer version; the next refresh will fetch the right one.
    if (seq === indexSeq && S.version === version) {
      S.index = idx;
      S.indexVersion = version;
      for (const [id, m] of Object.entries(idx.experiments || {})) if (!S.experiments.has(id)) S.experiments.set(id, m);
    }
    return idx;
  } catch {
    if (seq === indexSeq) S.index = S.index || { links: {}, mentions: {} };
    return S.index;
  }
}

// ── File tree ──────────────────────────────────────────────────────────────────
// A click selects a file; a double-click (or Ctrl/Cmd-click, middle-click)
// opens it in a new tab, so the tab you were reading stays open.
let treeSel = null;
function selectTreeRow(path) {
  treeSel = path;
  document.querySelectorAll("#tree .tnode.selected").forEach(n => n.classList.remove("selected"));
  treeRow(path)?.classList.add("selected");
}
let treeSeq = 0, treeLatest = null;
function loadTree() {
  const seq = ++treeSeq;
  return treeLatest = loadTreeAs(seq);
}
async function loadTreeAs(seq) {
  const t = await api("/api/notes/tree");
  // A save/move/upload started another tree fetch; its answer is newer, and
  // the caller waits for it so it still sees a fresh tree.
  if (seq !== treeSeq) return treeLatest;
  S.files = t.files; S.dirs = t.dirs; S.protectedDirs = new Set(t.protected_dirs); S.version = t.version || S.version;
  S.fileMap = new Map(S.files.map(f => [f.path, f]));
  Resolver.rebuild();
  renderTree();
}

function buildTree() {
  const root = { name: "", path: "", dirs: new Map(), files: [] };
  const ensure = path => {
    let node = root;
    if (!path) return node;
    let acc = "";
    for (const part of path.split("/")) {
      acc = acc ? acc + "/" + part : part;
      if (!node.dirs.has(part)) node.dirs.set(part, { name: part, path: acc, dirs: new Map(), files: [] });
      node = node.dirs.get(part);
    }
    return node;
  };
  for (const d of S.dirs) ensure(d);
  for (const f of S.files) ensure(dirname(f.path)).files.push(f);
  return root;
}

// The tree's order: "name" (A to Z) or "modified" (newest first).  Folders
// stay above files either way; by modified, a folder goes by the newest file
// anywhere under it, so recent work rises to the top.
const TREE_SORTS = {
  name: { next: "modified", title: "Sorted by name. Click to sort by last modified",
          icon: `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><path d="M2.5 6.5 4.5 2l2 4.5M3.2 5h2.6M2.5 9.5h4L2.5 14h4"/><path d="M11.5 2.5v11M9 11l2.5 2.5L14 11"/></svg>` },
  modified: { next: "name", title: "Sorted by last modified, newest first. Click to sort by name",
              icon: `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><circle cx="5.5" cy="8" r="4"/><path d="M5.5 5.8V8l1.5 1"/><path d="M12.5 2.5v11M10 11l2.5 2.5L15 11"/></svg>` },
};
let treeSort = TREE_SORTS[store.get("tree_sort", "name")] ? store.get("tree_sort", "name") : "name";
function showTreeSort() {
  const b = $("btn-sort"), s = TREE_SORTS[treeSort];
  b.innerHTML = s.icon;
  b.title = s.title;
  b.dataset.sort = treeSort;
}
showTreeSort();
$("btn-sort").onclick = () => {
  treeSort = TREE_SORTS[treeSort].next;
  store.set("tree_sort", treeSort);
  showTreeSort();
  renderTree();
};

function renderTree() {
  const tree = $("tree");
  const scroll = tree.parentElement.scrollTop;
  tree.innerHTML = "";
  if (!S.files.length && !S.dirs.length) {
    tree.innerHTML = `<div class="tree-empty">This folder is empty.<br>Create a note with the icon above, or drop files here.</div>`;
    return;
  }
  const activePath = activeTab() && activeTab().path;
  const fresh = Date.now() / 1000 - 15 * 60;
  // The newest mtime under each folder, for sorting by last modified.
  const newest = new Map();
  const newestIn = node => {
    if (!newest.has(node)) newest.set(node, Math.max(0, ...node.files.map(f => f.mtime || 0), ...[...node.dirs.values()].map(newestIn)));
    return newest.get(node);
  };
  const byName = (a, b) => TREE_ORDER.compare(a, b);
  const recent = treeSort === "modified";
  const walk = (node, depth, container) => {
    const dirs = [...node.dirs.values()].sort((a, b) => (recent && newestIn(b) - newestIn(a)) || byName(a.name, b.name));
    const files = node.files.sort((a, b) => (recent && (b.mtime || 0) - (a.mtime || 0)) || byName(basename(a.path), basename(b.path)));
    for (const d of dirs) {
      const open = S.openDirs.has(d.path);
      const row = el("div", "tnode dir" + (open ? " open" : ""));
      row.style.paddingLeft = (8 + depth * 14) + "px";
      row.dataset.path = d.path; row.dataset.dir = "1";
      row.append(el("span", "chev", "▶"));
      const ic = el("span", "ficon"); ic.innerHTML = ICONS.dir; row.append(ic);
      row.append(el("span", "tname", d.name));
      if (S.protectedDirs.has(d.path)) { const l = el("span", "lock", "🔒"); l.title = "Originals: add files here, but do not change them"; row.append(l); }
      const kids = el("div", "tchildren" + (open ? "" : " closed"));
      container.append(row, kids);
      if (open) walk(d, depth + 1, kids);
      else row._lazy = () => walk(d, depth + 1, kids);
    }
    for (const f of files) {
      const row = el("div", "tnode file" + (f.path === activePath ? " active" : "") + (f.path === treeSel ? " selected" : ""));
      row.style.paddingLeft = (8 + depth * 14 + 13) + "px";
      row.dataset.path = f.path;
      const ic = el("span", "ficon"); ic.innerHTML = iconFor(f.path); row.append(ic);
      const nm = el("span", "tname");
      nm.textContent = stemOf(f.path) || basename(f.path);
      const e = extOf(f.path); if (e && stemOf(f.path)) nm.append(el("span", "ext", "." + e));
      row.append(nm);
      if (f.mtime > fresh && f.mtime > S.seenMtime && S.ownSaves.get(f.path) !== f.mtime) { const d = el("span", "fresh"); d.title = "Changed " + ago(f.mtime); row.append(d); }
      row.title = `${f.path}\n${fmtSize(f.size)} · modified ${ago(f.mtime)}`;
      row.draggable = true;
      container.append(row);
    }
  };
  walk(buildTree(), 0, tree);
  tree.parentElement.scrollTop = scroll;
}

$("tree").addEventListener("click", e => {
  const row = e.target.closest(".tnode");
  if (!row || e.target.tagName === "INPUT") return;
  const path = row.dataset.path;
  if (row.dataset.dir) toggleDir(row);
  else if (e.altKey) openToSide(path);
  else if (e.ctrlKey || e.metaKey) openFile(path, { newTab: true });
  else selectTreeRow(path);
});
$("tree").addEventListener("dblclick", e => {
  const row = e.target.closest(".tnode.file");
  if (!row || e.target.tagName === "INPUT") return;
  openFile(row.dataset.path, { newTab: true });
});
$("tree").addEventListener("auxclick", e => {
  const row = e.target.closest(".tnode.file");
  if (row && e.button === 1) { e.preventDefault(); openFile(row.dataset.path, { newTab: true }); }
});
function toggleDir(row) {
  const p = row.dataset.path, open = !S.openDirs.has(p);
  open ? S.openDirs.add(p) : S.openDirs.delete(p);
  store.set("openDirs", [...S.openDirs]);
  row.classList.toggle("open", open);
  const kids = row.nextElementSibling;
  kids.classList.toggle("closed", !open);
  if (open && row._lazy) { row._lazy(); row._lazy = null; }
}
function revealInTree(path) {
  const parts = dirname(path).split("/").filter(Boolean);
  let acc = "", changed = false;
  for (const p of parts) { acc = acc ? acc + "/" + p : p; if (!S.openDirs.has(acc)) { S.openDirs.add(acc); changed = true; } }
  if (changed) { store.set("openDirs", [...S.openDirs]); renderTree(); }
  document.querySelectorAll("#tree .tnode.active").forEach(n => n.classList.remove("active"));
  const row = treeRow(path);
  if (row) { row.classList.add("active"); row.scrollIntoView({ block: "nearest" }); }
}
$("btn-collapse").onclick = () => { S.openDirs.clear(); store.set("openDirs", []); renderTree(); };


$("tree").addEventListener("contextmenu", e => {
  e.preventDefault();
  const row = e.target.closest(".tnode");
  const path = row ? row.dataset.path : "";
  const isDir = !row || !!row.dataset.dir;
  const folder = isDir ? path : dirname(path);
  const items = [];
  if (row && !isDir) {
    items.push({ label: "Open", hint: "Double-click", run: () => openFile(path, { newTab: true }) },
      { label: "Open to the side", hint: "Alt+Click", run: () => openToSide(path) });
    if (kindOf(path) === "md" || kindOf(path) === "text") items.push({ label: "Edit", run: () => openFile(path, { mode: "source" }) });
    items.push("-");
  }
  items.push({ label: "New note", run: () => newNote(folder) }, { label: "New folder", run: () => newFolder(folder) }, { label: "Upload files here…", run: () => pickUpload(folder) });
  if (S.term.enabled && !S.term.error) items.push({ label: "Open terminal here", run: () => newTerminal(null, folder) });
  if (row) {
    items.push("-", { label: "Rename…", hint: "F2", run: () => startRename(row) }, { label: "Move to…", run: () => moveDialog(path) });
    if (!isDir) {
      items.push({ label: "History", run: () => { openFile(path); setTimeout(() => openRightSection("history"), 200); } });
      items.push({ label: "Download", run: () => downloadFile(path) });
    }
    items.push({ label: "Copy path", run: () => copyText(path) });
    if (!isDir && isMd(path)) items.push({ label: "Copy wikilink", run: () => copyText(`[[${stemOf(path)}]]`) });
    items.push("-", { label: isDir ? "Delete folder…" : "Delete…", danger: true, run: () => deletePath(path, isDir) });
  }
  mlMenuAt(e.clientX, e.clientY, items);
});

// A right-click on a file named outside the tree (a search hit, a link, a
// change): ways to open it, then what the caller adds for that place.
function fileMenu(e, path, extra = []) {
  e.preventDefault();
  e.stopPropagation();
  const items = [];
  if (S.fileMap.has(path)) {
    items.push({ label: "Open in new tab", run: () => openFile(path, { newTab: true }) },
      { label: "Open to the side", run: () => openToSide(path) },
      { label: "Reveal in file tree", run: () => { switchPane("files"); revealInTree(path); } }, "-");
  }
  items.push({ label: "Copy path", run: () => copyText(path) });
  if (isMd(path)) items.push({ label: "Copy wikilink", run: () => copyText(`[[${stemOf(path)}]]`) });
  if (extra.length) items.push("-", ...extra);
  mlMenuAt(e.clientX, e.clientY, items);
}

async function copyText(t) {
  try { await navigator.clipboard.writeText(t); toast("Copied"); }
  catch { await mlPrompt("Copy this:", t, { okLabel: "Done" }); }
}

function uniqueName(folder, stem, ext) {
  let name = `${stem}${ext}`, n = 1;
  while (S.fileMap.has(joinPath(folder, name)) || S.dirs.includes(joinPath(folder, name))) name = `${stem} ${n++}${ext}`;
  return joinPath(folder, name);
}
const BAD_NAME = /[\\\x00-\x1f]|^\.\.?$|^\.git$/i;
async function newNote(folder = null, name = null, opts = {}) {
  if (folder == null) folder = attachDir(activeTab());
  if (name == null) {
    name = await mlPrompt(`New note in ${folder || "the top folder"}:`, "", { okLabel: "Create", placeholder: "Note name" });
    if (name == null) return;
  }
  name = name.trim().replace(/\.md$/i, "") || "Untitled";
  if (name.split("/").some(p => !p || BAD_NAME.test(p))) { toast("That name is not allowed", "err"); return; }
  const path = S.fileMap.has(joinPath(folder, name + ".md")) && !opts.openExisting ? uniqueName(folder, name, ".md") : joinPath(folder, name + ".md");
  if (S.fileMap.has(path)) { openFile(path); return; }
  const title = basename(name);
  try {
    await apiJSON("/api/notes/file", "PUT", { path, content: opts.content ?? `# ${title}\n\n`, base_hash: null });
    await loadTree();
    await openFile(path, { mode: "source", focusEnd: true });
  } catch (e) { toast("Could not create note: " + e.message, "err"); }
}
async function newFolder(parent = "") {
  const name = await mlPrompt(`New folder in ${parent || "the top folder"}:`, "", { okLabel: "Create", placeholder: "Folder name" });
  if (!name) return;
  if (name.split("/").some(p => !p || BAD_NAME.test(p))) { toast("That name is not allowed", "err"); return; }
  const path = joinPath(parent, name.trim());
  try {
    await apiJSON("/api/notes/mkdir", "POST", { path });
    S.openDirs.add(path); if (parent) S.openDirs.add(parent); store.set("openDirs", [...S.openDirs]);
    await loadTree();
    toast("Folder created. Empty folders sync once they hold a file.");
  } catch (e) { toast(e.message, "err"); }
}
function startRename(row) {
  const path = row.dataset.path, isDir = !!row.dataset.dir;
  const nameEl = row.querySelector(".tname");
  const input = el("input", "rename");
  const current = basename(path);
  input.value = !isDir && isMd(path) ? stemOf(path) : current;
  nameEl.replaceWith(input);
  input.focus(); input.select();
  let done = false;
  const finish = async ok => {
    if (done) return; done = true;
    let v = input.value.trim();
    if (!ok || !v || v === input.defaultValue) { renderTree(); return; }
    if (!isDir && isMd(path) && !/\.(md|markdown)$/i.test(v)) v += ".md";
    if (v === current) { renderTree(); return; }
    if (v.includes("/") || BAD_NAME.test(v)) { toast("Use Move to change folders", "err"); renderTree(); return; }
    await movePath(path, joinPath(dirname(path), v));
  };
  input.defaultValue = input.value;
  input.addEventListener("keydown", e => { if (e.key === "Enter") finish(true); if (e.key === "Escape") finish(false); e.stopPropagation(); });
  input.addEventListener("blur", () => finish(true));
}
async function moveDialog(path) {
  const to = await mlPrompt(`Move ${path} to (folder/name):`, path, { okLabel: "Move" });
  if (!to || to === path) return;
  await movePath(path, to.replace(/^\/+/, ""));
}
async function movePath(from, to) {
  try {
    await flushSaves();
    const r = await apiJSON("/api/notes/move", "POST", { from, to, update_links: true });
    for (const t of S.tabs) {
      if (t.path === from) { t.path = to; t.title = titleFor(to); }
      else if (t.path && t.path.startsWith(from + "/")) { t.path = to + t.path.slice(from.length); t.title = titleFor(t.path); }
    }
    if (S.openDirs.has(from)) { S.openDirs.delete(from); S.openDirs.add(to); }
    await loadTree();
    for (const p of r.links_updated_in || []) { const t = S.tabs.find(t => t.path === p); if (t) await reloadTab(t, { quiet: true }); }
    renderAll(); saveTabs();
    toast(r.links_updated_in && r.links_updated_in.length ? `Moved; updated links in ${r.links_updated_in.length} note(s)` : "Moved", "ok");
  } catch (e) { toast("Move failed: " + e.message, "err"); renderTree(); }
}
async function deletePath(path, isDir) {
  const ok = await mlConfirm(isDir ? `Delete the folder ${path} and everything in it?\n\nIt stays in the git history.` : `Delete ${path}?\n\nIt stays in the git history, so it can be restored.`, { confirmLabel: "Delete" });
  if (!ok) return;
  try {
    // Let an autosave in flight finish before removing the file (or folder).
    await flushSaves();
    await api(`/api/notes/file?path=${q(path)}${isDir ? "&recursive=1" : ""}`, { method: "DELETE" });
    for (const t of [...S.tabs]) if (t.path === path || (isDir && t.path && t.path.startsWith(path + "/"))) closeTab(t.id, true);
    await loadTree();
    toast("Deleted", "ok");
  } catch (e) { toast("Delete failed: " + e.message, "err"); }
}

// Drag files within the tree to move them; drop OS files to upload.
let dragPath = null;
$("tree").addEventListener("dragstart", e => {
  const row = e.target.closest(".tnode"); if (!row) return;
  dragPath = row.dataset.path;
  e.dataTransfer.effectAllowed = "move";
  e.dataTransfer.setData("text/plain", embedText(dragPath));
});
$("tree").addEventListener("dragend", () => { dragPath = null; document.querySelectorAll(".drop-target").forEach(n => n.classList.remove("drop-target")); });
$("tree").addEventListener("dragover", e => {
  const row = e.target.closest(".tnode");
  const folderRow = row ? (row.dataset.dir ? row : null) : null;
  if (dragPath || (e.dataTransfer.types || []).includes("Files")) {
    e.preventDefault(); e.stopPropagation();
    document.querySelectorAll(".drop-target").forEach(n => n.classList.remove("drop-target"));
    if (folderRow) folderRow.classList.add("drop-target");
    $("drop-overlay").classList.remove("show");
  }
});
$("tree").addEventListener("drop", async e => {
  e.preventDefault(); e.stopPropagation();
  $("drop-overlay").classList.remove("show");
  const row = e.target.closest(".tnode");
  const folder = row ? (row.dataset.dir ? row.dataset.path : dirname(row.dataset.path)) : "";
  document.querySelectorAll(".drop-target").forEach(n => n.classList.remove("drop-target"));
  if (dragPath) {
    const from = dragPath; dragPath = null;
    const to = joinPath(folder, basename(from));
    if (to !== from && !to.startsWith(from + "/")) await movePath(from, to);
  } else if (e.dataTransfer.files.length) {
    await uploadFiles(e.dataTransfer.files, folder);
  }
});

// Uploads
function pickUpload(folder) {
  const inp = $("upload-input");
  inp.onchange = async () => { if (inp.files.length) await uploadFiles(inp.files, folder); inp.value = ""; };
  inp.click();
}
$("btn-upload").onclick = () => pickUpload(attachDir(activeTab()));
async function uploadFiles(fileList, folder) {
  const fd = new FormData();
  for (const f of fileList) fd.append("file", f, f.name);
  try {
    const r = await api(`/api/notes/upload?dir=${q(folder)}`, { method: "POST", body: fd });
    if (folder) { S.openDirs.add(folder); store.set("openDirs", [...S.openDirs]); }
    await loadTree();
    toast(`Uploaded ${r.saved.length} file(s)`, "ok");
    return r.saved;
  } catch (e) { toast("Upload failed: " + e.message, "err"); return []; }
}
let dragDepth = 0;
window.addEventListener("dragenter", e => { if ((e.dataTransfer.types || []).includes("Files") && !dragPath) { dragDepth++; $("drop-overlay").classList.add("show"); } });
window.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; $("drop-overlay").classList.remove("show"); } });
window.addEventListener("dragover", e => { if ((e.dataTransfer.types || []).includes("Files")) e.preventDefault(); });
window.addEventListener("drop", async e => {
  dragDepth = 0; $("drop-overlay").classList.remove("show");
  if (!e.dataTransfer.files.length || e.defaultPrevented) return;
  e.preventDefault();
  const t = activeTab();
  const folder = attachDir(t);
  const saved = await uploadFiles(e.dataTransfer.files, folder);
  if (saved.length && t && t.type === "file" && t.kind === "md" && (t.mode !== "live" || (t.live && t.live.ta))) insertEmbeds(saved);
});
