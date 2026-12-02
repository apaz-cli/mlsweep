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
