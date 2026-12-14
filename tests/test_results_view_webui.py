"""The Results page keeps its view in the address.

Changing the tab, metric, color, smoothing, minimize box, filters, hidden runs
or highlighted run rewrites the URL, and loading that URL shows the same view.

Skipped when no Chromium-family browser is installed (set MLSWEEP_TEST_CHROME
to point at one).
"""

import json
import time
from urllib.parse import parse_qs, urlparse

import pytest

from browser import Browser, find_chromium
from campaign_helpers import ok, shared_manager, static_url, uid
from test_context_menus_webui import _insert_metrics

CHROME = find_chromium()
pytestmark = pytest.mark.skipif(CHROME is None, reason="no Chromium-family browser installed")


@pytest.fixture(scope="module")
def mgr(tmp_path_factory):
    yield from shared_manager(tmp_path_factory, "results_view")


def _query(page):
    return parse_qs(urlparse(page.eval("location.href")).query, keep_blank_values=True)


def _sweep(mgr):
    eid = uid("view")
    ok(mgr, "POST", "/api/experiments", {"campaign": "test", "experiment_id": eid, "name": eid})
    for i, (lr, bs) in enumerate([("0.1", "8"), ("0.01", "8"), ("0.1", "16"), ("0.01", "16")]):
        ok(mgr, "POST", "/api/jobs", {"experiment_id": eid, "run_id": f"r{i}", "command": ["true"],
                                      "combo": {"lr": lr, "bs": bs}})
        _insert_metrics(mgr, eid, f"r{i}", [(s, {"loss": 1 / s + i, "acc": i}) for s in (1, 2, 3)])
    return eid


def _loaded(page, eid):
    page.wait_for(f"DATA && DATA.experiment === {json.dumps(eid)} && DATA.metricNames.length")


def test_view_survives_a_reload(mgr):
    eid = _sweep(mgr)
    page = Browser(CHROME)
    try:
        page.goto(static_url(mgr, "results.html", experiment=eid))
        _loaded(page, eid)

        # The default view leaves its defaults out of the address.
        page.wait_for("new URLSearchParams(location.search).get('metric') === 'loss'")
        assert set(_query(page)) <= {"experiment", "metric", "campaign", "token"}, _query(page)

        page.eval("""
          const m = document.getElementById('metric-sel'); m.value = 'acc'; m.dispatchEvent(new Event('change'));
          document.getElementById('cbr-bs').dispatchEvent(new Event('change'));
          const sm = document.getElementById('smoothing'); sm.value = '0.5'; sm.dispatchEvent(new Event('input'));
          filters.lr.delete('0.01'); filtersChanged();
          hideRun('r2');
          setSelectedRun('r0');
          document.querySelector('.tab[data-tab=optimization]').click();
          const mn = document.getElementById('opt-minimize'); mn.checked = false; mn.dispatchEvent(new Event('change'));
        """)
        page.wait_for("new URLSearchParams(location.search).get('maximize') === '1'")
        want = _query(page)
        assert want["metric"] == ["acc"] and want["color"] == ["bs"] and want["smooth"] == ["0.50"]
        assert want["hide.lr"] == ["0.01"] and want["hide_run"] == ["r2"] and want["run"] == ["r0"]
        assert want["tab"] == ["optimization"]

        page.goto(page.eval("location.href"))
        _loaded(page, eid)
        page.wait_for("activeTab === 'optimization'")
        got = json.loads(page.eval("""JSON.stringify({
            metric, colorBy, smoothAlpha, optMinimize, selectedRun,
            hidden: [...hiddenRuns], lr: [...filters.lr].sort(), bs: [...filters.bs].sort(),
            slider: document.getElementById('smoothing').value,
            minimizeBox: document.getElementById('opt-minimize').checked,
            colorChecked: document.querySelector('#color-by label.checked')?.textContent,
            lrBoxes: [...document.querySelectorAll('input[data-dim=lr]')].map(c => c.checked),
            tabButton: document.querySelector('.tab.active').dataset.tab })"""))
        assert got == {
            "metric": "acc", "colorBy": "bs", "smoothAlpha": 0.5, "optMinimize": False, "selectedRun": "r0",
            "hidden": ["r2"], "lr": ["0.1"], "bs": ["16", "8"], "slider": "0.5", "minimizeBox": False,
            "colorChecked": "bs", "lrBoxes": [False, True], "tabButton": "optimization",
        }, got

        # Applying the view does not rewrite the address it came from.
        time.sleep(0.4)
        assert _query(page) == want
    finally:
        page.close()


def test_a_short_run_ticks_whole_steps(mgr):
    eid = _sweep(mgr)
    page = Browser(CHROME)
    try:
        page.goto(static_url(mgr, "results.html", experiment=eid))
        _loaded(page, eid)
        page.wait_for("document.getElementById('chart-curves').layout?.xaxis")
        assert page.eval("document.getElementById('chart-curves').layout.xaxis.dtick") == 1
        assert page.eval("integerTicks([0, 5000]).dtick") is None
    finally:
        page.close()


def test_picking_a_run_on_the_curves(mgr):
    """Hover thickens the run a click would pick; ↑/↓ step through runs by final value."""
    eid = _sweep(mgr)  # final loss: r0 < r1 < r2 < r3
    page = Browser(CHROME)
    gd = "document.getElementById('chart-curves')"
    try:
        page.goto(static_url(mgr, "results.html", experiment=eid))
        _loaded(page, eid)
        page.wait_for(f"{gd}.data?.length >= 8")

        # One legend title for the color dim, on entries of their own.
        legend = page.eval(f"""JSON.stringify([{gd}.layout.legend.title?.text,
            {gd}.data.filter(t => t.showlegend !== false).map(t => t.name),
            {gd}.data.some(t => t.legendgrouptitle?.text)])""")
        title, entries, group_titles = json.loads(legend)
        assert title == page.eval("colorBy") and sorted(entries) == ["0.01", "0.1"] and not group_titles

        # Hovering a run thickens it and fades the rest.  (A redraw just after
        # load starts the chart afresh, so let that pass first.)
        time.sleep(0.5)
        page.eval(f"{gd}.emit('plotly_hover', {{ points: [{{ curveNumber: _chartRunHashes.indexOf('r2') }}] }})")
        assert page.eval("hoveredCurve") == "r2"
        widths = json.loads(page.eval(f"JSON.stringify(_chartRunHashes.map((h, i) => [h, {gd}.data[i].line.width]))"))
        assert {h: w for h, w in widths}["r2"] > max(w for h, w in widths if h != "r2"), widths
        page.eval(f"{gd}.emit('plotly_unhover', {{}})")
        page.wait_for("hoveredCurve === null")

        def key(k):
            page.eval(f"document.dispatchEvent(new KeyboardEvent('keydown', {{ key: {json.dumps(k)}, bubbles: true }}))")
            return page.eval("selectedRun"), page.eval("document.querySelector('.rb-rank')?.textContent")

        # Lowest final loss first; j/k work like the arrows and stop at the ends.
        assert key("ArrowDown") == ("r0", "1st of 4")
        assert key("j") == ("r1", "2nd of 4")
        assert key("ArrowDown") == ("r2", "3rd of 4")
        assert key("k") == ("r1", "2nd of 4")
        assert key("ArrowUp") == ("r0", "1st of 4")
        assert key("ArrowUp") == ("r0", "1st of 4")

        # The highlighted run is copied over the others; the rest dim through
        # their color, not trace opacity.
        overlay = json.loads(page.eval(f"""JSON.stringify({gd}.data.filter(t => t.meta === 'selected-overlay')
            .map(t => [t.hoverinfo, t.y.length]))"""))
        assert overlay == [["skip", 3]], overlay
        dimmed = page.eval(f"{gd}.data[_chartRunHashes.indexOf('r3')].line.color")
        assert dimmed.startswith("rgba(") and dimmed.endswith(",0.12)"), dimmed
        assert page.eval(f"{gd}.data.every(t => t.opacity === undefined || t.opacity === 1)")

        # Maximizing flips the order.
        page.eval("optMinimize = false; setSelectedRun(null)")
        assert key("ArrowDown")[0] == "r3"
        page.eval("document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }))")
        page.wait_for("selectedRun === null")
        assert page.eval(f"{gd}.data.some(t => t.meta === 'selected-overlay')") is False

        # A legend click picks out that value's runs; the filters stay as they were.
        page.eval("setSelectedRun(null)")
        page.eval(f"""(() => {{ const gd = {gd}; const i = gd.data.findIndex(t => t.showlegend !== false && t.name === '0.01');
            gd.emit('plotly_legendclick', {{ data: gd.data, curveNumber: i }}); }})()""")
        assert page.eval("selectedGroup") == "0.01"
        assert sorted(page.eval("[...filters.lr]")) == ["0.01", "0.1"]
        assert page.eval("document.querySelector('#crumbs .crumb-group').textContent").startswith("lr = 0.01 · 2 runs")
        assert page.eval("document.getElementById('status').textContent").startswith("2 / 4 runs highlighted")
        # ↑/↓ stay within it (r1 and r3 have lr=0.01; still maximizing, so r3 first).
        assert key("ArrowDown")[0] == "r3"
        assert key("ArrowDown")[0] == "r1"
        # Esc drops the run first, then the legend value.
        page.eval("document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }))")
        assert page.eval("[selectedRun, selectedGroup]") == [None, "0.01"]
        page.eval("document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }))")
        assert page.eval("selectedGroup") is None
        assert page.eval("document.getElementById('status').textContent").startswith("4 / 4 runs visible")
    finally:
        page.close()


def test_experiment_carries_between_pages(mgr):
    """Results, Logs, Artifacts and Code keep the shown experiment when you move between them."""
    older, newer = _sweep(mgr), _sweep(mgr)
    page = Browser(CHROME)

    def nav_exp(page_id):
        return parse_qs(urlparse(page.eval(f"document.getElementById('{page_id}').href")).query).get("experiment")

    try:
        page.goto(static_url(mgr, "results.html", experiment=older))
        _loaded(page, older)
        for nav in ("nav-logs", "nav-files", "nav-code"):
            assert nav_exp(nav) == [older], nav
        # Pages that show no one experiment are left alone.
        assert nav_exp("nav-experiments") is None and nav_exp("nav-export") is None

        page.eval("document.getElementById('nav-logs').click()")
        page.wait_for("location.pathname.endsWith('logs.html')")
        page.wait_for(f"document.getElementById('exp-select').value === {json.dumps(older)}")
        assert nav_exp("nav-results") == [older]

        # Picking another experiment there moves the links with it.
        page.eval(f"""(() => {{ const s = document.getElementById('exp-select'); s.value = {json.dumps(newer)};
            s.dispatchEvent(new Event('change')); }})()""")
        page.wait_for(f"new URL(document.getElementById('nav-code').href).searchParams.get('experiment') === {json.dumps(newer)}")
        page.eval("document.getElementById('nav-code').click()")
        page.wait_for("location.pathname.endsWith('code.html')")
        page.wait_for(f"document.getElementById('exp-select').value === {json.dumps(newer)}")
        assert nav_exp("nav-files") == [newer]
    finally:
        page.close()


@pytest.mark.parametrize("page_name, select_id", [
    ("results", "experiment-sel"), ("logs", "exp-select"), ("files", "exp-sel"), ("code", "exp-select"),
])
def test_a_stale_experiment_list_is_replaced(mgr, page_name, select_id):
    """The list the last page fetched fills the sidebar at once, and the page's own fetch replaces it."""
    real = _sweep(mgr)
    ghost = uid("ghost")  # in the tab's cached list, but not on the manager
    page = Browser(CHROME)
    try:
        page.goto(static_url(mgr, "experiments.html"))
        page.wait_for("!!sessionStorage.getItem('mlsweep.experiments')")
        page.eval(f"""(() => {{ const list = JSON.parse(sessionStorage.getItem('mlsweep.experiments'));
            list.unshift({{ ...list[0], experiment_id: {json.dumps(ghost)}, name: {json.dumps(ghost)} }});
            sessionStorage.setItem('mlsweep.experiments', JSON.stringify(list)); }})()""")
        page.goto(static_url(mgr, f"{page_name}.html", experiment=ghost, campaign="*"))
        sel = f"document.getElementById('{select_id}')"
        # Once the page's own list is in, the ghost is gone and a real experiment is shown.
        page.wait_for(f"![...{sel}.options].some(o => o.value === {json.dumps(ghost)}) && {sel}.value !== ''")
        assert page.eval(f"{sel}.value") != ghost
        assert ghost not in page.eval("sessionStorage.getItem('mlsweep.experiments')")

        # And an experiment the cache knows opens on it.
        page.goto(static_url(mgr, f"{page_name}.html", experiment=real, campaign="*"))
        page.wait_for(f"{sel}.value === {json.dumps(real)}")
    finally:
        page.close()


def test_the_bar_has_icon_buttons_for_the_experiment_and_the_run(mgr):
    """The bar above the chart: the pages as icons, downloads, and the ⋯ menu, for the experiment and for a highlighted run."""
    eid = _sweep(mgr)
    page = Browser(CHROME)

    def tips():
        return page.eval("[...document.querySelectorAll('#run-bar-links [data-tip]')].map(e => e.dataset.tip.replace(/^[0-9]+ /, ''))")

    def menu(selector):
        page.eval(f"document.querySelector('#run-bar-links {selector}').click()")
        page.wait_for("!!document.querySelector('.row-menu')")
        labels = page.eval("[...document.querySelectorAll('.row-menu .mi-label')].map(e => e.textContent)")
        hrefs = page.eval("[...document.querySelectorAll('.row-menu a')].map(a => a.getAttribute('href'))")
        page.eval(f"document.querySelector('#run-bar-links {selector}').click()")  # closes it
        return labels, hrefs

    try:
        page.goto(static_url(mgr, "results.html", experiment=eid))
        _loaded(page, eid)
        page.wait_for("!!document.querySelector('#run-bar-links .vi-manage')")
        got = tips()
        assert got[:3] == [f"Logs for {eid}", f"Artifacts for {eid}", f"Code for {eid}"], got
        assert got[-1] == f"Manage {eid}" and got[-2].startswith("Download"), got
        assert not any(t.startswith("Results") for t in got)
        labels, hrefs = menu(".btn-menu")
        assert labels == ["Metrics (zip)", "Logs (zip)", "Artifacts (zip)", "Everything (zip)"], labels
        assert any(f"/api/experiments/{eid}/metrics.zip" in h for h in hrefs), hrefs
        labels, _ = menu(".vi-manage")
        assert labels[:3] == ["Rename…", "Edit description…", "Copy experiment ID"] and labels[-1] == "Delete…", labels

        page.eval("setSelectedRun('r0')")
        page.wait_for("!!document.querySelector('#crumbs .rb-name')")
        got = tips()
        assert got[:3] == ["Logs for this run", "Artifacts for this run", "Code for this run"], got
        assert got[-3:] == ["Download this run's log or files", "Hide this run", "Manage this run"], got
        # The bar reads experiment › run, and the run's × clears it.
        assert page.eval("document.querySelector('#crumbs .crumb-run .rb-name').textContent") == "r0"
        assert page.eval("document.getElementById('exp-name').textContent") == eid
        labels, hrefs = menu(".btn-menu")
        assert labels == ["Training log", "Artifacts (zip)"] and all("/jobs/r0/" in h for h in hrefs), (labels, hrefs)
        labels, _ = menu(".vi-manage")
        assert labels[:2] == ["Rename…", "Copy run ID"], labels
        assert page.eval("document.querySelector('#run-bar-links a.vi[data-page=logs]').getAttribute('href')").endswith("run=r0")
        page.eval("[...document.querySelectorAll('#run-bar-links [data-tip]')].find(e => e.dataset.tip === 'Hide this run').click()")
        page.wait_for("hiddenRuns.has('r0') && selectedRun === null")
    finally:
        page.close()
