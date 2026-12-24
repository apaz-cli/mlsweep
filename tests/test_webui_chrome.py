"""Every dashboard page gets its token, nav, theme and API helpers from chrome.js."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from browser import Browser, find_chromium
from campaign_helpers import shared_manager, static_url


WEBUI = Path(__file__).parent.parent / "mlsweep" / "webui"
PAGES = ["experiments", "results", "logs", "files", "code", "notes", "traces", "export", "system"]
NAV_LABELS = ["Experiments", "Results", "Logs", "Artifacts", "Code", "Notes", "Traces", "Export", "System"]
CHROME = find_chromium()


@pytest.mark.parametrize("page_name", PAGES)
def test_pages_do_not_redefine_the_shared_parts(page_name: str) -> None:
    text = (WEBUI / f"{page_name}.html").read_text()
    if page_name == "notes":
        text += (WEBUI / "notes.js").read_text()
    for pattern in (r"function apiFetch\b", r"function pageHref\b", r"function setConnStatus\b",
                    r"function authURL\b", r"const TOKEN\b", r"\.nav-link\s*\{", r'id="nav-\w+" href'):
        assert not re.search(pattern, text), pattern
    assert '<script src="chrome.js"></script>' in text or page_name == "notes"
    assert text.index("chrome.js") < text.index("campaign.js")


@pytest.fixture(scope="module")
def mgr(tmp_path_factory):  # type: ignore[no-untyped-def]
    yield from shared_manager(tmp_path_factory, "webui_chrome")


@pytest.fixture(scope="module")
def browser():  # type: ignore[no-untyped-def]
    if CHROME is None:
        pytest.skip("no Chromium")
    b = Browser(CHROME)
    yield b
    b.close()


@pytest.mark.parametrize("page_name", PAGES)
def test_nav_is_the_same_on_every_page(browser, mgr, page_name: str) -> None:  # type: ignore[no-untyped-def]
    browser.goto(static_url(mgr, f"{page_name}.html"))
    labels = browser.eval("[...document.querySelectorAll('nav a.nav-link')].map(a => a.textContent)")
    assert labels == NAV_LABELS
    active = browser.eval("[...document.querySelectorAll('a.nav-link.active')].map(a => a.textContent)")
    assert active == [dict(zip(PAGES, labels))[page_name]]
    # Campaign links are added to these, but the token never is.
    hrefs = browser.eval("[...document.querySelectorAll('a.nav-link[id]')].map(a => a.getAttribute('href'))")
    assert len(hrefs) == len(PAGES) - 1 and not any("token" in h for h in hrefs)
    assert browser.eval("!!document.getElementById('theme-toggle')")
    assert browser.eval("!!document.getElementById('nav-sync')") == (page_name == "notes")
    assert browser.eval("!!document.getElementById('conn-dot')") == (page_name != "notes")


def test_token_leaves_the_address_bar_but_keeps_the_query(browser, mgr) -> None:  # type: ignore[no-untyped-def]
    browser.goto(static_url(mgr, "files.html", experiment="abc"))
    assert "token" not in browser.eval("location.search")
    assert "experiment=abc" in browser.eval("location.search")
    assert browser.eval("localStorage.getItem('mlsweep_token')") == browser.eval("TOKEN") != ""
    # The next page finds it in localStorage.
    browser.goto(f"{mgr.url}/static/system.html")
    assert browser.eval("apiFetch('/api/workers').then(r => r.status)") == 200


def test_page_scripts_share_settings_helpers_and_styles() -> None:
    # Settings go through MLPrefs, elements through el(), and badges and drag
    # handles look the same everywhere: all in chrome.js and common.css.
    for path in sorted(WEBUI.glob("*.js")) + sorted(WEBUI.glob("*.html")):
        if path.name.startswith(("vendor", "cm-", "ansi_up", "plotly")) or path.name in ("chrome.js", "index-redirect.js"):
            continue
        text = path.read_text()
        if path.name != "palette.js":   # it forgets two keys from older versions
            assert "localStorage" not in text, path.name
        assert not re.search(r"^(?:function el\b|const el =)", text, re.M), path.name
        assert not re.search(r"^\.(?:badge|resizer)\s*\{", text, re.M), path.name


def test_settings_from_before_the_scheme_carry_over(browser, mgr) -> None:  # type: ignore[no-untyped-def]
    browser.goto(static_url(mgr, "system.html"))
    browser.eval("localStorage.clear(); localStorage.setItem('theme', 'light');"
                 " localStorage.setItem('notes.openDirs', JSON.stringify(['a', 'b']));"
                 " localStorage.setItem('sidebarCollapsed:logs', '1');"
                 " localStorage.setItem('mlsweep_log_collapse_json', '0')")
    browser.goto(static_url(mgr, "logs.html"))
    assert browser.eval("[MLPrefs.get('theme'), MLPrefs.get('notes_openDirs'), MLPrefs.get('sidebar_collapsed_logs'),"
                        " document.getElementById('collapse-json').checked]") == ["light", ["a", "b"], True, False]
    assert browser.eval("['theme', 'notes.openDirs', 'sidebarCollapsed:logs'].map(k => localStorage.getItem(k))") == [None] * 3
    assert browser.eval("document.getElementById('sidebar').classList.contains('collapsed')")
    browser.eval("localStorage.clear()")


def test_theme_toggle_persists_and_announces(browser, mgr) -> None:  # type: ignore[no-untyped-def]
    browser.goto(static_url(mgr, "system.html"))
    browser.eval("MLPrefs.remove('theme')")
    browser.goto(f"{mgr.url}/static/system.html")
    assert browser.eval("document.documentElement.getAttribute('data-theme')") == "dark"
    browser.eval("window._told = 0; document.addEventListener('mlthemechange', () => window._told++);"
                 "document.getElementById('theme-toggle').click()")
    assert browser.eval("[document.documentElement.getAttribute('data-theme'), MLPrefs.get('theme'),"
                        " document.getElementById('theme-toggle').textContent, window._told]") == ["light", "light", "☾", 1]
    browser.goto(f"{mgr.url}/static/logs.html")
    assert browser.eval("document.documentElement.getAttribute('data-theme')") == "light"
    browser.eval("MLPrefs.remove('theme')")


def test_conn_status(browser, mgr) -> None:  # type: ignore[no-untyped-def]
    browser.goto(static_url(mgr, "export.html"))
    browser.eval("setConnStatus('reconnecting')")
    assert browser.eval("[document.getElementById('conn-dot').className, document.getElementById('conn-label').textContent]") \
        == ["reconnecting", "Reconnecting…"]


def test_an_outdated_worker_offers_the_update(browser, mgr) -> None:  # type: ignore[no-untyped-def]
    browser.goto(static_url(mgr, "system.html"))
    browser.eval("""window._posted = [];
      window.apiFetch = (path, opts) => { if (opts && opts.method === 'POST') window._posted.push(path);
        return Promise.resolve(new Response(JSON.stringify([]), { status: 200 })); };
      window.refresh = () => {};
      renderWorkers([
        { worker_id: 'gpu1:7890', host: 'gpu1', port: 7890, status: 'dead', outdated: true,
          last_error: 'worker speaks protocol 1, this manager 2' },
        { worker_id: 'gpu2:7890', host: 'gpu2', port: 7890, status: 'dead', outdated: false },
        { worker_id: 'gpu3:7890', host: 'gpu3', port: 7890, status: 'updating', outdated: false },
        { worker_id: 'gpu4:7890', host: 'gpu4', port: 7890, status: 'connected', outdated: true },
        { worker_id: 'gpu5:7890', host: 'gpu5', port: 7890, status: 'connected', outdated: false }]);""")
    cards = browser.eval("[...document.querySelectorAll('.worker-card')].map(c => "
                         "[!!c.querySelector('.btn-update'), !!c.querySelector('.btn-disconnect'), "
                         "!!c.querySelector('.worker-warning')])")
    # Disconnect is offered in every state, so that a worker that never started
    # can be taken out of the pool too.
    assert cards == [[True, True, False], [False, True, False], [False, True, False],
                     [True, True, True], [False, True, False]]
    browser.eval("document.querySelector('.btn-update').click()")
    browser.wait_for("window._posted.length === 1")
    assert browser.eval("window._posted") == ["/api/workers/gpu1%3A7890/update"]


@pytest.mark.parametrize("page_name,select_id", [("files", "exp-sel"), ("logs", "exp-select"), ("code", "exp-select")])
def test_a_long_experiment_name_keeps_the_sidebar_buttons_inside(browser, mgr, page_name, select_id) -> None:  # type: ignore[no-untyped-def]
    """The select must shrink below its longest option, or the refresh button is clipped."""
    browser.goto(static_url(mgr, f"{page_name}.html"))
    rights = browser.eval(f"""(() => {{
      const s = document.getElementById({select_id!r});
      const o = document.createElement('option'); o.textContent = 'x'.repeat(120); s.append(o); s.value = o.value;
      (document.getElementById('exp-dl-all') || document.getElementById('zip-link')).style.visibility = '';
      const edge = document.getElementById('sidebar').getBoundingClientRect().right;
      return [...s.parentElement.children].map(e => e.getBoundingClientRect().right <= edge);
    }})()""")
    assert rights == [True, True, True]


@pytest.mark.parametrize("page_name", ["experiments", "system"])
def test_a_booting_page_shows_itself_once_its_first_data_is_in(browser, mgr, page_name) -> None:  # type: ignore[no-untyped-def]
    """The page calls MLChrome.ready() itself; the 1.5 s fallback is only for slow loads."""
    browser.goto(static_url(mgr, f"{page_name}.html"))
    browser.wait_for("!document.documentElement.classList.contains('booting')", timeout=1.2)
    seen = """(() => { const box = document.querySelector('.boot-hide');
      return [box, box.firstElementChild].map(e => getComputedStyle(e).visibility); })()"""
    assert browser.eval(seen) == ["visible", "visible"]
    # While booting, only the content hides.  Its box still covers a theme's background image.
    browser.eval("document.documentElement.classList.add('booting')")
    assert browser.eval(seen) == ["visible", "hidden"]


def test_the_left_sidebar_keeps_its_dragged_width_from_page_to_page(browser, mgr) -> None:  # type: ignore[no-untyped-def]
    browser.call("Emulation.setDeviceMetricsOverride", width=1400, height=800, deviceScaleFactor=1, mobile=False)
    try:
        browser.goto(static_url(mgr, "logs.html"))
        browser.eval("localStorage.removeItem('mlsweep_sidebar_width')")
        x, y = browser.eval("(() => { const r = document.querySelector('#sidebar + .resizer').getBoundingClientRect();"
                            " return [r.left + r.width / 2, r.top + 200]; })()")
        for kind, at in (("mousePressed", x), ("mouseMoved", x + 60), ("mouseReleased", x + 60)):
            browser.call("Input.dispatchMouseEvent", type=kind, x=at, y=y, button="left", buttons=1 if kind != "mouseReleased" else 0,
                         clickCount=1)
        width = browser.eval("Math.round(document.getElementById('sidebar').getBoundingClientRect().width)")
        assert browser.eval("JSON.parse(localStorage.getItem('mlsweep_sidebar_width'))") == width
        for page_name in ("results", "files", "code", "traces"):
            browser.goto(static_url(mgr, f"{page_name}.html"))
            assert browser.eval("Math.round(document.getElementById('sidebar').getBoundingClientRect().width)") == width, page_name
    finally:
        browser.eval("localStorage.removeItem('mlsweep_sidebar_width')")
        browser.call("Emulation.clearDeviceMetricsOverride")


def test_a_status_badge_shares_its_middle_with_the_text_beside_it(browser, mgr) -> None:  # type: ignore[no-untyped-def]
    """In a flex row, wrapped for a title, or inline in a line of text, a badge is centered, not hung on the baseline."""
    browser.goto(static_url(mgr, "system.html"))
    offsets = browser.eval("""(() => {
      const mid = el => { const r = el.getBoundingClientRect(); return (r.top + r.bottom) / 2; };
      const textMid = el => { const rg = document.createRange(); rg.selectNodeContents(el.firstChild); const r = rg.getClientRects()[0]; return (r.top + r.bottom) / 2; };
      const host = document.createElement('div'); document.body.append(host);
      host.innerHTML = `
        <div style="display:flex;align-items:center;gap:6px;font-size:12px"><span id="t1">run_name</span>${badge('done')}</div>
        <div style="display:flex;align-items:center;gap:6px;font-size:16px"><span id="t2">run_name</span><span class="badge-wrap" title="x">${badge('paused')}</span></div>
        <div style="font-size:13px;line-height:1.5"><span id="t3">some text</span> ${badge('running')} more</div>`;
      const rows = [...host.children];
      return rows.map((row, i) => Math.abs(mid(row.querySelector('.badge')) - textMid(document.getElementById('t' + (i + 1)))));
    })()""")
    # Flex rows center exactly; in running text, vertical-align: middle centers on
    # the font's x-height, which is close to but not exactly the glyphs' middle.
    assert offsets[0] <= 0.5 and offsets[1] <= 0.5 and offsets[2] <= 2, offsets


@pytest.mark.parametrize("page_name", ["results", "logs", "files", "code", "traces"])
def test_the_sidebar_starts_at_its_saved_size(mgr, page_name) -> None:  # type: ignore[no-untyped-def]
    """The saved width and collapsed state apply before the page script runs, so it never jumps."""
    b = Browser(CHROME)
    try:
        b.call("Emulation.setDeviceMetricsOverride", width=1400, height=800, deviceScaleFactor=1, mobile=False)
        b.call("Page.enable")
        # The sidebar's width the moment it is parsed.
        b.call("Page.addScriptToEvaluateOnNewDocument", source="""new MutationObserver((m, o) => {
          const s = document.getElementById('sidebar');
          if (s) { window.firstWidth = Math.round(s.getBoundingClientRect().width); o.disconnect(); }
        }).observe(document, { childList: true, subtree: true });""")
        url = static_url(mgr, f"{page_name}.html")
        for saved, want in ((f"localStorage.removeItem('mlsweep_sidebar_collapsed_{page_name}')", 400),
                            (f"localStorage.setItem('mlsweep_sidebar_collapsed_{page_name}', 'true')", 34)):
            b.goto(url)
            b.eval(f"localStorage.setItem('mlsweep_sidebar_width', '400'); {saved}")
            b.goto(url)
            b.wait_for("typeof window.firstWidth === 'number'")
            assert b.eval("window.firstWidth") == want
            b.wait_for("!!document.querySelector('#sidebar .side-toggle')")
            assert b.eval("Math.round(document.getElementById('sidebar').getBoundingClientRect().width)") == want
        b.eval(f"localStorage.removeItem('mlsweep_sidebar_width'); localStorage.removeItem('mlsweep_sidebar_collapsed_{page_name}')")
    finally:
        b.close()
