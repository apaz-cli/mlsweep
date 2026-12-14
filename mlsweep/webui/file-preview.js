// Viewers shared by the notes tab and the artifacts page: CSV and TSV as a
// sortable table, and video and audio players.  Styles in file-preview.css.

const MLFilePreview = (() => {
  const TABLE_EXT = /\.(csv|tsv)$/i;
  const PAGE = 1000;   // table rows added per "Show more"

  // Rows of *text*.  TSV has no quoting: a row per line, a field per tab.
  // CSV follows RFC 4180: a quoted field may hold commas, newlines and "" for
  // a quote.
  function parse(text, delim) {
    if (text.charCodeAt(0) === 0xfeff) text = text.slice(1);
    if (delim === "\t") {
      const lines = text.split(/\r?\n/);
      if (lines.length && lines[lines.length - 1] === "") lines.pop();
      return lines.map(l => l.split("\t"));
    }
    const rows = [];
    let row = [], field = "", i = 0, quoted = false;
    const n = text.length;
    while (i < n) {
      const c = text[i];
      if (quoted) {
        if (c === '"') {
          if (text[i + 1] === '"') { field += '"'; i += 2; continue; }
          quoted = false; i++; continue;
        }
        field += c; i++; continue;
      }
      if (c === '"' && field === "") { quoted = true; i++; continue; }
      if (c === delim) { row.push(field); field = ""; i++; continue; }
      if (c === "\n" || c === "\r") {
        row.push(field); rows.push(row); row = []; field = "";
        i += c === "\r" && text[i + 1] === "\n" ? 2 : 1;
        continue;
      }
      field += c; i++;
    }
    if (field !== "" || row.length) { row.push(field); rows.push(row); }
    return rows;
  }

  const asNumber = v => { const s = v.trim(); return s === "" ? null : Number(s); };

  // *text* as a table whose first row is the header.  Clicking a header sorts
  // by that column (ascending, descending, then file order).  *maxRows* rows
  // show at first; *note* is appended to the summary line (e.g. "first 4 MB").
  function table(text, path, { maxRows = PAGE, note = "" } = {}) {
    const rows = parse(text, /\.tsv$/i.test(path) ? "\t" : ",");
    const root = el("div", "fp-table-root");
    if (!rows.length) { root.append(el("div", "fp-note", "Empty file")); return root; }
    const ncol = Math.max(...rows.map(r => r.length));
    const head = rows[0], body = rows.slice(1);
    for (const r of body) while (r.length < ncol) r.push("");
    const numeric = [];
    for (let c = 0; c < ncol; c++) {
      let seen = false, ok = true;
      for (const r of body) {
        const v = asNumber(r[c]);
        if (v === null) continue;
        seen = true;
        if (!Number.isFinite(v)) { ok = false; break; }
      }
      numeric.push(seen && ok);
    }

    const summary = el("div", "fp-note",
      `${body.length.toLocaleString()} row${body.length === 1 ? "" : "s"} × ${ncol} column${ncol === 1 ? "" : "s"}${note ? " · " + note : ""}`);
    const scroll = el("div", "fp-table-scroll");
    const tbl = el("table", "fp-table");
    const thead = el("thead"), htr = el("tr"), tbody = el("tbody");
    htr.append(el("th", "fp-rownum", "#"));
    const ths = [];
    for (let c = 0; c < ncol; c++) {
      const th = el("th", numeric[c] ? "fp-num" : "", head[c] ?? "");
      th.title = "Sort by this column";
      th.onclick = () => sortBy(c);
      ths.push(th); htr.append(th);
    }
    thead.append(htr); tbl.append(thead, tbody); scroll.append(tbl);
    const more = el("button", "fp-more");
    root.append(summary, scroll, more);

    let order = body.map((_, i) => i), sortCol = -1, sortDir = 0, shown = 0;
    function rowEl(i) {
      const tr = el("tr");
      tr.append(el("td", "fp-rownum", String(i + 1)));
      const r = body[i];
      for (let c = 0; c < ncol; c++) tr.append(el("td", numeric[c] ? "fp-num" : "", r[c]));
      return tr;
    }
    function showMore(count) {
      const frag = document.createDocumentFragment();
      const end = Math.min(order.length, shown + count);
      for (; shown < end; shown++) frag.append(rowEl(order[shown]));
      tbody.append(frag);
      const left = order.length - shown;
      more.style.display = left > 0 ? "" : "none";
      more.textContent = `Show ${Math.min(left, PAGE).toLocaleString()} more (${left.toLocaleString()} not shown)`;
    }
    more.onclick = () => showMore(PAGE);
    function sortBy(c) {
      sortDir = sortCol === c ? (sortDir === 1 ? -1 : sortDir === -1 ? 0 : 1) : 1;
      sortCol = sortDir ? c : -1;
      order = body.map((_, i) => i);
      if (sortDir) order = sortByKey(order, numeric[c] ? (i => asNumber(body[i][c])) : (i => body[i][c]), sortDir);
      ths.forEach((th, j) => th.dataset.sort = j === sortCol ? (sortDir === 1 ? "asc" : "desc") : "");
      const keep = Math.max(shown, maxRows);
      tbody.textContent = ""; shown = 0;
      showMore(keep);
    }
    showMore(maxRows);
    return root;
  }

  // Players a redraw is about to throw away, by src, for media() to hand back.
  // A video that leaves the page pauses, and a new one starts from the top;
  // one moved to its new place in the same task plays on undisturbed.
  //
  // What the redraw does not take back is let go once the task is done, unless
  // it is playing and belongs to a tab (its owner) that is only hidden, not
  // closed: that one is parked out of sight, still in the page, so it plays on
  // like a video in a background browser tab, and comes back when its tab is
  // shown again.  dropOwner() stops a closed tab's.
  const kept = new Map();
  let keptSweep = false;
  let owner = null;
  let park = null;

  // The tab being drawn now; media() made during this task belong to it.
  function setOwner(id) {
    owner = id == null ? null : String(id);
    queueMicrotask(() => { owner = null; });
  }

  // Keep the players under *root*, which the caller is about to clear and redraw.
  function keepMedia(root) {
    for (const m of root.querySelectorAll("video[data-src], audio[data-src]")) {
      if (!kept.has(m.dataset.src)) kept.set(m.dataset.src, []);
      kept.get(m.dataset.src).push(m);
    }
    if (kept.size && !keptSweep) {
      keptSweep = true;
      // Queued before the clear, so it runs before the browser checks whether
      // a removed player is still in the page (and pauses it if not).
      queueMicrotask(() => {
        for (const list of kept.values()) {
          for (const m of list) {
            if (m.isConnected || m.paused || !m.dataset.owner) continue;
            if (!park) { park = el("div"); park.id = "media-park"; park.hidden = true; document.body.append(park); }
            park.append(m);
          }
        }
        kept.clear(); keptSweep = false;
      });
    }
  }

  // A tab closed, or showing another file now: stop the players it left
  // playing out of sight, and do not park the ones it shows.
  function dropOwner(id) {
    for (const m of document.querySelectorAll(`[data-owner="${CSS.escape(String(id))}"]`)) {
      if (park && park.contains(m)) { m.pause(); m.remove(); } else delete m.dataset.owner;
    }
  }

  // A player for *src*; *kind* is "video" or "audio".  One kept from the view
  // being redrawn, or parked while its tab was hidden, comes back as it was:
  // playing, paused, where it was.
  function media(src, kind) {
    const old = kept.get(src);
    while (old && old.length) {
      const m = old.shift();
      if (!m.isConnected) return m;
    }
    if (park && owner != null) {
      const m = [...park.children].find(p => p.dataset.src === src && p.dataset.owner === owner);
      if (m) return m;   // the caller moves it out of the park
    }
    const m = el(kind === "audio" ? "audio" : "video", "fp-" + (kind === "audio" ? "audio" : "video"));
    m.controls = true;
    m.preload = "metadata";
    m.src = src;
    m.dataset.src = src;
    if (owner != null) m.dataset.owner = owner;
    return m;
  }

  return { isTable: p => TABLE_EXT.test(p), parse, table, media, keepMedia, setOwner, dropOwner };
})();
