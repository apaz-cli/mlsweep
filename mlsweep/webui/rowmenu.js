// Row menus, shared by the Experiments and System pages.
// Each row has one menu of places to go ("View") and one of things to change
// ("Manage"), so a row costs two controls however many pages and verbs exist.
// Needs chrome.js (act, escHtml, pageHref, apiFetch, VIEW_ICONS), dialog.js (postRunAction) and viewmenu.js
// (what the View menus list) loaded first.
let rowMenu = null;

function closeRowMenu() { if (rowMenu) { rowMenu.remove(); rowMenu = null; } }

function rowMenuItem(it) {
  const cls = `row-menu-item${it.danger ? " danger" : ""}${it.disabled ? " disabled" : ""}`;
  const title = it.title ? ` title="${escHtml(it.title)}"` : "";
  const icon = it.icon ? `<span class="mi-icon">${VIEW_ICONS[it.icon] || ""}</span>` : "";
  const count = it.count != null ? `<span class="mi-count">${it.count}</span>` : "";
  const body = `${icon}<span class="mi-label">${escHtml(it.label)}</span>${count}`;
  if (it.disabled) return `<span class="${cls}"${title}>${body}</span>`;
  if (it.href) return `<a class="${cls}" href="${it.href}"${title}>${body}</a>`;
  return `<button class="${cls}"${title} ${it.act}>${body}</button>`;
}

// The View items as separate icon buttons, one per page, for a row with room
// for them.  Hovering one names it, with its count ("2 Results").  An
// entry with nowhere to go yet stays in its slot, dimmed, and every row puts the
// pages in one order, so a run's icons sit under its experiment's.
// skip: pages to leave out (ones the row already links to some other way).
// manage: the data-act attributes of the row's Manage menu, which becomes a ⋯
// button in the last slot.
const VIEW_ICON_ORDER = ["results", "logs", "files", "code", "notes", "traces", "export"];
// A plain icon button among view icons: *attrs* is its data-act.
function iconButtonHtml(svg, tip, attrs, { cls = "" } = {}) {
  const t = escHtml(tip);
  return `<button type="button" class="vi ${cls}" ${attrs} data-tip="${t}" aria-label="${t}">${svg}</button>`;
}

const MORE_ICON = '<svg viewBox="0 0 16 16" fill="currentColor"><circle cx="3.5" cy="8" r="1.3"/><circle cx="8" cy="8" r="1.3"/><circle cx="12.5" cy="8" r="1.3"/></svg>';
// inline: one row, for a bar, rather than the table's stack.  extra: more
// buttons (iconButtonHtml) after the pages and before ⋯.  whose: added to each
// page's hover text ("4 Logs for this run") where the bar could mean either.
function viewIconsHtml(items, { skip = [], manage = "", inline = false, extra = "", whose = "" } = {}) {
  const slot = it => (VIEW_ICON_ORDER.indexOf(it.page) + 1) || 99;
  return `<span class="view-icons${inline ? " inline" : ""}">${items.filter(it => it && it.icon && !skip.includes(it.page))
    .sort((a, b) => slot(a) - slot(b)).map(it => {
    const tip = escHtml((it.count != null ? `${it.count} ${it.label}` : it.label) + (whose ? ` for ${whose}` : ""));
    const attrs = `data-page="${escHtml(it.page)}"${it.count != null ? ` data-count="${escHtml(it.count)}"` : ""}`
      + ` data-tip="${tip}" aria-label="${tip}"`;
    const icon = VIEW_ICONS[it.icon] || "";
    return it.href && !it.disabled
      ? `<a class="vi" href="${escHtml(it.href)}" ${attrs}>${icon}</a>`
      : `<span class="vi disabled" role="link" aria-disabled="true" ${attrs}>${icon}</span>`;
  }).join("")}${extra}${manage ? iconButtonHtml(MORE_ICON, whose ? `Manage ${whose}` : "Manage",
    `aria-haspopup="true" ${manage}`, { cls: "vi-manage btn-manage" }) : ""}</span>`;
}

// One hover tip for every view icon and Refs badge on the page (its data-tip),
// shown at once on hover or keyboard focus.  Rows re-render on every poll, so
// it listens on the document.
let viewIconTip = null, viewIconTipFor = null;
function showViewIconTip(icon) {
  if (icon === viewIconTipFor) return;
  if (!viewIconTip) {
    viewIconTip = document.createElement("div");
    viewIconTip.className = "ml-hover-tip";
    viewIconTip.setAttribute("role", "tooltip");
    document.body.appendChild(viewIconTip);
  }
  viewIconTipFor = icon;
  viewIconTip.textContent = icon.dataset.tip;
  viewIconTip.hidden = false;
  mlPlaceTip(viewIconTip, icon);
}
function hideViewIconTip() {
  viewIconTipFor = null;
  if (viewIconTip) viewIconTip.hidden = true;
}
const viewIconOf = t => t?.closest?.(".view-icons [data-tip], .refs [data-tip]") || null;
document.addEventListener("pointerover", e => {
  const icon = viewIconOf(e.target);
  if (icon) showViewIconTip(icon);
  else if (viewIconTipFor) hideViewIconTip();
});
document.addEventListener("focusin", e => { const icon = viewIconOf(e.target); if (icon) showViewIconTip(icon); });
document.addEventListener("focusout", e => { if (viewIconOf(e.target)) hideViewIconTip(); });
document.addEventListener("pointerdown", hideViewIconTip, true);
window.addEventListener("scroll", hideViewIconTip, true);

// anchor is the button the menu drops from, or a {x, y} point (a right-click).
function openRowMenu(anchor, key, items) {
  closeRowMenu();
  const menu = document.createElement("div");
  menu.className = "row-menu";
  menu.dataset.for = key;
  menu.setAttribute("role", "menu");
  menu.innerHTML = items.map(it =>
    (it.divider ? "<hr>" : "") + rowMenuItem(it)).join("");
  document.body.appendChild(menu);
  const w = menu.offsetWidth, h = menu.offsetHeight;
  if (anchor.getBoundingClientRect) {
    const r = anchor.getBoundingClientRect();
    menu.style.left = `${Math.max(8, Math.min(r.right - w, window.innerWidth - w - 8))}px`;
    menu.style.top = `${r.bottom + 4 + h > window.innerHeight - 8 ? Math.max(8, r.top - h - 4) : r.bottom + 4}px`;
  } else {
    menu.style.left = `${Math.max(8, Math.min(anchor.x, window.innerWidth - w - 8))}px`;
    menu.style.top = `${Math.max(8, Math.min(anchor.y, window.innerHeight - h - 8))}px`;
  }
  rowMenu = menu;
}

// A row's View and Manage menus as one list, Manage below a divider.
function joinMenus(view, manage) {
  if (!view.length || !manage.length) return [...view, ...manage];
  return [...view, { ...manage[0], divider: true }, ...manage.slice(1)];
}

// Right-clicking a row opens menu(row) at the pointer.  menu returns
// [key, items], or null to leave the browser's menu alone.
function bindRowContextMenu(container, selector, menu) {
  container.addEventListener("contextmenu", e => {
    const row = e.target.closest(selector);
    if (!row || !container.contains(row) || mlNativeMenuWanted(e, row)) return;
    const got = menu(row);
    if (!got) return;
    e.preventDefault();
    openRowMenu({ x: e.clientX, y: e.clientY }, got[0], got[1]);
  });
}

// A second click on the same button closes the menu it opened.
function toggleMenu(anchor, key, items) {
  if (rowMenu && rowMenu.dataset.for === key) return closeRowMenu();
  openRowMenu(anchor, key, items);
}

// codeFiles: how many files the run's code snapshot has (null: no snapshot).
function toggleRunView(expId, runId, codeFiles = null) {
  toggleMenu(this, `runview:${expId}/${runId}`, MLViews.runItems(expId, runId, { codeFiles }));
}

// A click elsewhere, Esc, or scrolling the list closes the menu.
document.addEventListener("click", e => {
  if (!rowMenu) return;
  if (e.target.closest(".row-menu-item")) return closeRowMenu();
  if (e.target.closest(".row-menu") || e.target.closest(".btn-manage") || e.target.closest(".btn-menu")) return;
  closeRowMenu();
});
// A right-click anywhere else closes it too (a row's own handler then opens its menu).
document.addEventListener("contextmenu", e => { if (!e.target.closest(".row-menu")) closeRowMenu(); }, true);
document.addEventListener("keydown", e => { if (e.key === "Escape") closeRowMenu(); });
window.addEventListener("scroll", closeRowMenu, true);
window.addEventListener("resize", closeRowMenu);
