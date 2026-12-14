// Campaign selection shared by the dashboard pages.
//
// The selected campaign comes from ?campaign= in the URL, else the last one
// picked (MLPrefs), else "*", which selects every campaign.  The
// choice is written back to the URL and to MLPrefs, and links to other
// dashboard pages carry it along.
const MLCampaign = (function () {
  const ALL = "*";
  const PAGES = new RegExp(`(^|/)(${[...MLChrome.PAGES, "index"].join("|")})\\.html$`);
  // Pages that show one experiment.  Moving between them keeps it shown.
  const EXP_PAGES = /(^|\/)(results|logs|files|code)\.html$/;
  let experiment = null;   // the experiment this page shows, when it is one of them

  function load() {
    const c = MLPrefs.get("campaign");
    return c == null ? null : String(c);
  }
  function save(c) {
    MLPrefs.set("campaign", c);
  }

  let current = new URLSearchParams(location.search).get("campaign") || load() || ALL;
  save(current);
  const listeners = [];

  function campaignOf(exp) { return exp ? exp.campaign : null; }

  // A same-site dashboard URL with this campaign selected, and this page's
  // experiment when both pages show one and the link names none of its own.
  function href(url) {
    const u = new URL(url, location.href);
    if (u.origin !== location.origin || !PAGES.test(u.pathname)) return url;
    u.searchParams.set("campaign", current);
    if (experiment && EXP_PAGES.test(location.pathname) && EXP_PAGES.test(u.pathname)
        && !["experiment", "snapshot", "ref"].some(k => u.searchParams.has(k))) {
      u.searchParams.set("experiment", experiment);
    }
    return u.pathname.split("/").pop() + u.search + u.hash;
  }

  // From each nav link's own address, so a change of experiment replaces the old one.
  function linkNav() {
    document.querySelectorAll("a.nav-link").forEach(a => {
      const raw = a.dataset.baseHref ?? a.getAttribute("href");
      if (!raw || raw === "#") return;
      a.dataset.baseHref = raw;
      a.setAttribute("href", href(raw));
    });
  }

  // The experiment list as the last page in this tab fetched it, so a page can
  // fill its selectors at once and replace them when its own fetch answers.
  // Only when *wanted* (the experiment the URL names) is in it: without one, a
  // page shows the newest experiment, which a stale list could get wrong.
  const CACHE_KEY = "mlsweep.experiments";
  function cachedExperiments(wanted) {
    if (!wanted) return null;
    try {
      const list = JSON.parse(sessionStorage.getItem(CACHE_KEY));
      return Array.isArray(list) && list.some(e => e.experiment_id === wanted) ? list : null;
    } catch { return null; }
  }
  function storeExperiments(list) {
    try { sessionStorage.setItem(CACHE_KEY, JSON.stringify(list)); } catch { /* full, or storage off */ }
  }

  // The page now shows *id* (null: none).
  function setExperiment(id) {
    experiment = id || null;
    linkNav();
  }

  // Show the selection in the address bar and in links to the other pages.
  function publish() {
    const u = new URL(location.href);
    u.searchParams.set("campaign", current);
    history.replaceState(null, "", u.pathname + u.search + u.hash);
    linkNav();
  }

  function set(c) {
    current = c || ALL;
    save(current);
    publish();
    listeners.forEach(fn => fn(current));
  }

  // Campaign names to offer. These are the campaigns of *exps*, plus the current one.
  // Most recently modified first, meaning the newest experiment submit time;
  // a current campaign with no experiments goes last.
  function names(exps) {
    const latest = new Map();
    for (const e of exps) {
      const c = campaignOf(e), t = Date.parse(e.submit_time) || 0;
      if (!latest.has(c) || t > latest.get(c)) latest.set(c, t);
    }
    const s = new Set(latest.keys());
    if (current !== ALL) s.add(current);
    const at = c => latest.has(c) ? latest.get(c) : -1;
    return [...s].sort((a, b) => at(b) - at(a) || a.localeCompare(b));
  }

  function filter(exps) {
    return current === ALL ? exps : exps.filter(e => campaignOf(e) === current);
  }

  // When a deep-linked experiment is in another campaign, select that campaign.
  // Only the first call per page acts, so callers can run it on every fetch.
  let followed = false;
  function follow(exps, expId) {
    if (followed) return;
    followed = true;
    const e = expId && exps.find(x => x.experiment_id === expId);
    if (e && current !== ALL && campaignOf(e) !== current) set(campaignOf(e));
  }

  // Rebuilt only when the names or the selection change, so polling does not
  // close an open dropdown.  *includeAll* false leaves out "All campaigns".
  function fill(select, exps, includeAll = true) {
    const opts = [...(includeAll ? [[ALL, "All campaigns"]] : []), ...names(exps).map(n => [n, n])];
    const key = current + "\n" + opts.map(o => o[0]).join("\n");
    if (select.dataset.campaignKey === key) return;
    select.dataset.campaignKey = key;
    select.innerHTML = "";
    for (const [value, label] of opts) {
      const o = document.createElement("option");
      o.value = value;
      o.textContent = label;
      o.selected = value === current;
      select.appendChild(o);
    }
  }

  // Fill an experiment *select* with *exps*, selecting the first of
  // *preferred* that is listed, else the first (newest) one.  Returns the
  // selected experiment id, or null when *exps* is empty.
  function fillExperiments(select, exps, ...preferred) {
    const ids = new Set(exps.map(e => e.experiment_id));
    const chosen = preferred.find(id => id && ids.has(id)) || (exps[0]?.experiment_id ?? null);
    select.innerHTML = "";
    for (const e of exps) {
      const o = document.createElement("option");
      o.value = e.experiment_id;
      o.textContent = e.name || e.experiment_id;
      o.selected = e.experiment_id === chosen;
      select.appendChild(o);
    }
    if (!exps.length) select.innerHTML = `<option value="" disabled selected>No experiments</option>`;
    return chosen;
  }

  // Wire *select* to the selection; *onChange* runs after each user change.
  function bind(select, onChange) {
    select.addEventListener("change", () => set(select.value));
    if (onChange) listeners.push(onChange);
  }

  // Links built after load (and clicked before linkNav ran) still get the campaign.
  function rewrite(e) {
    const a = e.target.closest && e.target.closest("a[href]");
    if (a && a.getAttribute("href") !== "#") a.setAttribute("href", href(a.getAttribute("href")));
  }
  document.addEventListener("click", rewrite, true);
  document.addEventListener("auxclick", rewrite, true);
  // After the page script has run (it may strip ?token= from the URL).
  document.addEventListener("DOMContentLoaded", publish);

  return {
    ALL,
    get: () => current,
    set, campaignOf, names, filter, follow, fill, fillExperiments, bind, href, linkNav, setExperiment,
    cachedExperiments, storeExperiments,
  };
})();
