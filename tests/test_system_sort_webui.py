"""The System page's worker and job sections: their counts, and sorting the job tables by a column header.

Skipped when no Chromium-family browser is installed (set MLSWEEP_TEST_CHROME
to point at one).
"""

import json

import pytest
from browser import Browser, find_chromium
from campaign_helpers import shared_manager, static_url

CHROME = find_chromium()
pytestmark = pytest.mark.skipif(CHROME is None, reason="no Chromium-family browser installed")


@pytest.fixture(scope="module")
def mgr(tmp_path_factory):
    yield from shared_manager(tmp_path_factory, "system_sort_webui")


@pytest.fixture
def page():
    b = Browser(CHROME)
    yield b
    b.close()


def _open(mgr, page):
    page.goto(static_url(mgr, "system.html"))
    page.wait_for("typeof renderQueue === 'function'")
    # Stop the poll from replacing the rows the test renders.
    page.eval("refresh = async () => {}; MLPrefs.remove('system_sort_inflight'); MLPrefs.remove('system_sort_queue')")


def _column(page, tbody, n):
    return page.eval(f"[...document.querySelectorAll('#{tbody} tr')].map(r => r.children[{n}].textContent.trim())")


def _click(page, table, key):
    page.eval(f"document.querySelector('#{table}-head th[data-sort={key}]').click()")


def _aria(page, table):
    return page.eval(f"[...document.querySelectorAll('#{table}-head th[aria-sort]')]"
                     ".map(th => th.dataset.sort + ':' + th.getAttribute('aria-sort'))")


INFLIGHT = [
    {"run_id": "b", "experiment_id": "e", "status": "running", "worker_id": "w:1",
     "dispatched_gpu_ids": "[2]", "eta_seconds": 600, "elapsed": 30},
    {"run_id": "c", "experiment_id": "e", "status": "running", "worker_id": "w:1",
     "dispatched_gpu_ids": "[0]", "eta_seconds": None, "elapsed": 90},
    {"run_id": "a", "experiment_id": "e", "status": "dispatched", "worker_id": "w:1",
     "dispatched_gpu_ids": "[1]", "eta_seconds": 60, "elapsed": 10},
]


def test_in_flight_count_and_header_sort_cycles_up_down_and_off(mgr, page):
    _open(mgr, page)
    page.eval(f"renderInFlight({json.dumps(INFLIGHT)})")
    assert page.eval("document.getElementById('inflight-count').textContent") == "(3)"
    assert _column(page, "inflight-tbody", 1) == ["b", "c", "a"]

    _click(page, "inflight", "run")
    assert _column(page, "inflight-tbody", 1) == ["a", "b", "c"]
    assert _aria(page, "inflight") == ["run:ascending"]
    _click(page, "inflight", "run")
    assert _column(page, "inflight-tbody", 1) == ["c", "b", "a"]
    assert _aria(page, "inflight") == ["run:descending"]
    _click(page, "inflight", "run")
    assert _column(page, "inflight-tbody", 1) == ["b", "c", "a"]
    assert _aria(page, "inflight") == []

    # A run without an ETA goes last, ascending or descending.
    _click(page, "inflight", "eta")
    assert _column(page, "inflight-tbody", 1) == ["a", "b", "c"]
    _click(page, "inflight", "eta")
    assert _column(page, "inflight-tbody", 1) == ["b", "a", "c"]

    # The choice outlives a re-render (the 5 s poll), and is remembered.
    page.eval(f"renderInFlight({json.dumps(INFLIGHT)})")
    assert _column(page, "inflight-tbody", 1) == ["b", "a", "c"]
    assert page.eval("MLPrefs.get('system_sort_inflight')") == {"key": "eta", "dir": -1}


def test_queue_sort_keeps_each_runs_place_in_line(mgr, page):
    _open(mgr, page)
    jobs = [
        {"run_id": "p1", "experiment_id": "e1", "priority": 5, "gpus_per_run": 1, "nodes_per_run": 1},
        {"run_id": "p2", "experiment_id": "held", "priority": 9, "gpus_per_run": 2, "nodes_per_run": 1},
        {"run_id": "p3", "experiment_id": "e1", "priority": 1, "gpus_per_run": 1, "nodes_per_run": 1},
    ]
    page.eval(f"renderQueue({json.dumps(jobs)}, 250, new Set(['held']))")
    assert page.eval("document.getElementById('queue-count').textContent") == "(250)"
    assert _column(page, "queue-tbody", 0) == ["1", "—", "2"]

    _click(page, "queue", "priority")
    assert _column(page, "queue-tbody", 1) == ["p3", "p1", "p2"]
    assert _column(page, "queue-tbody", 0) == ["2", "1", "—"]

    # A held run has no place in line, so it sorts last by # either way.
    _click(page, "queue", "pos")
    assert _column(page, "queue-tbody", 1) == ["p1", "p3", "p2"]
    _click(page, "queue", "pos")
    assert _column(page, "queue-tbody", 1) == ["p3", "p1", "p2"]


def test_empty_tables_still_show_a_count(mgr, page):
    _open(mgr, page)
    page.eval("renderInFlight([]); renderQueue([], 0, new Set())")
    assert page.eval("document.getElementById('inflight-count').textContent") == "(0)"
    assert page.eval("document.getElementById('queue-count').textContent") == "(0)"


def test_workers_heading_counts_the_workers_shown(mgr, page):
    _open(mgr, page)
    workers = [{"worker_id": f"gpu{i}:7000", "host": f"gpu{i}", "status": s, "gpus": [0], "gpu_runs": {}}
               for i, s in enumerate(["connected", "connected", "disconnected"])]
    page.eval(f"renderWorkers({json.dumps(workers)})")
    # A disconnected worker is not on the page, so it is not counted.
    assert page.eval("document.getElementById('workers-count').textContent") == "(2)"
