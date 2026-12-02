"""Run ETAs in the web UI: the step timer, the System page's GPU tiles, and run rows.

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
    yield from shared_manager(tmp_path_factory, "eta_webui")


@pytest.fixture
def page():
    b = Browser(CHROME)
    yield b
    b.close()


def test_fmt_eta_rounds_minutes_up(mgr, page):
    page.goto(static_url(mgr, "system.html"))
    page.wait_for("typeof fmtEta === 'function'")
    assert page.eval("[null, 5, 60, 61, 3599, 3600, 7500].map(fmtEta)") == \
        ["—", "<1m", "1m", "2m", "1h00m", "1h00m", "2h05m"]


def _timer_text(page, run_id):
    return page.eval(f"""(() => {{
        const el = document.createElement('span');
        document.body.append(el);
        MLStepTimer.mount(el, () => {json.dumps(run_id)});
        return el.textContent;
    }})()""")


def test_the_step_timer_shows_progress_and_time_left(mgr, page):
    page.goto(static_url(mgr, "logs.html"))
    page.wait_for("typeof MLStepTimer === 'object'")
    page.eval("MLStepTimer.seed({run_id: 'a', last_step: 250, step_age_seconds: 0, step_seconds: 1.5,"
              " total_steps: 1000, eta_seconds: 1125})")
    text = _timer_text(page, "a")
    assert "250/ 1,000" in text and "left~19m" in text
    assert page.eval("document.querySelector('.st-bar i').style.width") == "25%"

    # A metric event moves the step and replaces the estimate.
    page.eval("MLStepTimer.onMetric({type: 'metric', run_id: 'a', step: 500, step_seconds: 1.5,"
              " total_steps: 1000, eta_seconds: 30})")
    assert "left~<1m" in _timer_text(page, "a")


def test_the_step_timer_says_why_there_is_no_eta(mgr, page):
    page.goto(static_url(mgr, "logs.html"))
    page.wait_for("typeof MLStepTimer === 'object'")
    page.eval("MLStepTimer.seed({run_id: 'b', last_step: 7, step_age_seconds: 0, step_seconds: 2})")
    assert "no ETA" in _timer_text(page, "b")
    assert "total_steps=" in page.eval("document.querySelector('.st-none').title")


def _worker(gpu_runs, pool=(0, 1)):
    """A worker with GPUs 0 and 1; those not in *pool* are draining if they have runs."""
    return {"worker_id": "gpu1:7000", "host": "gpu1", "status": "connected", "gpus": list(pool),
            "gpu_runs": gpu_runs, "max_jobs_per_gpu": 2}


def test_draining_gpu_tiles_show_each_runs_time_left_and_when_the_gpu_frees(mgr, page):
    page.goto(static_url(mgr, "system.html"))
    page.wait_for("typeof renderWorkers === 'function'")
    runs = {
        "0": [{"run_id": "a", "experiment_id": "e", "eta_seconds": 600, "last_step": 50, "total_steps": 100},
              {"run_id": "b", "experiment_id": "e", "eta_seconds": 7200, "last_step": 10, "total_steps": 100}],
        "1": [{"run_id": "c", "experiment_id": "e", "eta_seconds": 60, "last_step": 9, "total_steps": 10},
              {"run_id": "d", "experiment_id": "e", "eta_seconds": None, "last_step": 3, "total_steps": None}],
    }
    page.eval(f"refresh = async () => {{}}; renderWorkers([{json.dumps(_worker(runs, pool=()))}])")
    tile = "document.querySelector('.gpu-tile[data-gpu=\"{}\"]')"
    assert page.eval(f"[...{tile.format(0)}.querySelectorAll('.rc-eta')].map(e => e.textContent)") \
        == ["~10m left", "~2h00m left"]
    assert page.eval(f"{tile.format(0)}.querySelector('.gt-free').textContent") == "free in ~2h00m"
    assert page.eval(f"{tile.format(0)}.querySelector('.rc-prog i').style.width") == "50%"
    # One run without an estimate makes the free time unknown, and that run gets no ETA or bar.
    assert page.eval(f"{tile.format(1)}.querySelector('.gt-free').textContent") == "free time unknown"
    assert page.eval(f"{tile.format(1)}.querySelectorAll('.rc-eta').length") == 1
    assert page.eval(f"{tile.format(1)}.querySelectorAll('.rc-prog').length") == 1


def test_only_a_draining_gpu_with_estimates_gets_a_free_line(mgr, page):
    page.goto(static_url(mgr, "system.html"))
    page.wait_for("typeof renderWorkers === 'function'")
    one = [{"run_id": "a", "experiment_id": "e", "eta_seconds": 600, "last_step": 5, "total_steps": 10}]
    two = [{"run_id": "c", "experiment_id": "e", "eta_seconds": 60, "last_step": 9, "total_steps": 10},
           {"run_id": "d", "experiment_id": "e", "eta_seconds": 120, "last_step": 8, "total_steps": 10}]
    render = "refresh = async () => {{}}; renderWorkers([{}])"
    free = "[...document.querySelectorAll('.gpu-tile')].map(t => t.querySelector('.gt-free')?.textContent ?? null)"
    # In the pool, a GPU takes new runs as old ones end, so it never "frees up".
    page.eval(render.format(json.dumps(_worker({"0": one, "1": two}))))
    assert page.eval(free) == [None, None]
    assert page.eval("document.querySelectorAll('.rc-eta').length") == 3
    # Draining, even one run gets the line.
    page.eval(render.format(json.dumps(_worker({"0": one, "1": two}, pool=[1]))))
    assert page.eval(free) == ["free in ~10m", None]
    # A draining GPU whose runs have no estimate gets none.
    none = [{"run_id": "x", "experiment_id": "e", "eta_seconds": None, "last_step": None, "total_steps": None}]
    page.eval(render.format(json.dumps(_worker({"0": none}, pool=[]))))
    assert page.eval(free)[0] is None


def test_a_running_run_row_shows_its_time_left(mgr, page):
    page.goto(static_url(mgr, "experiments.html"))
    page.wait_for("typeof runTimeHtml === 'function'")
    running = {"status": "running", "elapsed": None, "eta_seconds": 1500, "last_step": 40, "total_steps": 100}
    html = page.eval(f"runTimeHtml({json.dumps(running)})")
    assert "~25m left" in html and "Step 40 of 100" in html
    assert page.eval(f"runTimeHtml({json.dumps({**running, 'eta_seconds': None})})") == "—"
    assert page.eval("runTimeHtml({status: 'done', elapsed: 125, eta_seconds: null})") == "2m5s"


def test_the_in_flight_table_shows_each_runs_time_left(mgr, page):
    page.goto(static_url(mgr, "system.html"))
    page.wait_for("typeof renderInFlight === 'function'")
    jobs = [{"run_id": "a", "experiment_id": "e", "status": "running", "elapsed": None,
             "eta_seconds": 1500, "last_step": 40, "total_steps": 100},
            {"run_id": "b", "experiment_id": "e", "status": "running", "elapsed": None}]
    page.eval(f"renderInFlight({json.dumps(jobs)})")
    cells = page.eval("[...document.querySelectorAll('#inflight-tbody tr')]"
                      ".map(tr => tr.children[6].textContent)")
    assert cells == ["~25m", "—"]
    assert "Step 40 of 100" in page.eval("document.querySelector('#inflight-tbody tr td:nth-child(7) span').title")


def _start_estimates(page, workers, jobs, paused_exps=(), paused=False):
    """startEstimates over *jobs*, as {run_id: seconds}; runs with no guess are left out."""
    return page.eval(f"""(() => {{
        const jobs = {json.dumps(jobs)};
        const m = startEstimates({json.dumps(workers)}, jobs, new Set({json.dumps(list(paused_exps))}), {json.dumps(paused)});
        return Object.fromEntries(jobs.filter(j => m.has(j)).map(j => [j.run_id, m.get(j)]));
    }})()""")


def _queued(run_id, gpus=1, exp="e", nodes=1):
    return {"run_id": run_id, "experiment_id": exp, "gpus_per_run": gpus, "nodes_per_run": nodes}


def test_start_estimates_fill_free_slots_then_wait_on_etas(mgr, page):
    page.goto(static_url(mgr, "system.html"))
    page.wait_for("typeof startEstimates === 'function'")
    runs = {"0": [{"run_id": "a", "experiment_id": "e", "eta_seconds": 600}],
            "1": [{"run_id": "b", "experiment_id": "e", "eta_seconds": 60}],
            "2": [], "3": [{"run_id": "c", "experiment_id": "e", "eta_seconds": None}]}
    w = {**_worker(runs), "gpus": [0, 1, 2, 3], "max_jobs_per_gpu": 1}
    jobs = [_queued("free"), _queued("soon"), _queued("pair", gpus=2), _queued("later")]
    # GPU 2 is free now, GPU 1 frees in a minute; the pair needs 0 and a GPU no
    # one has a length for, so it gets no guess and takes nothing, and "later" gets GPU 0.
    assert _start_estimates(page, [w], jobs) == {"free": 0, "soon": 60, "later": 600}


def test_start_estimates_skip_what_cannot_be_guessed(mgr, page):
    page.goto(static_url(mgr, "system.html"))
    page.wait_for("typeof startEstimates === 'function'")
    w = {**_worker({}), "gpus": [0, 1], "max_jobs_per_gpu": 1}
    jobs = [_queued("held", exp="p"), _queued("cpu", gpus=0), _queued("multi", nodes=2),
            _queued("big", gpus=3), _queued("ok")]
    assert _start_estimates(page, [w], jobs, paused_exps=["p"]) == {"ok": 0}
    assert _start_estimates(page, [w], jobs, paused=True) == {}
    assert _start_estimates(page, [{**w, "paused": True}], jobs) == {}
    # With no per-GPU limit every queued run fits now.
    unlimited = {**w, "max_jobs_per_gpu": 0}
    assert _start_estimates(page, [unlimited], [_queued("x"), _queued("y")]) == {"x": 0, "y": 0}
