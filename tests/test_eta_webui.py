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


def _worker(gpu_runs):
    return {"worker_id": "gpu1:7000", "host": "gpu1", "status": "connected", "gpus": [0, 1],
            "gpu_runs": gpu_runs, "max_jobs_per_gpu": 2}


def test_gpu_tiles_show_each_runs_time_left_and_when_the_gpu_frees(mgr, page):
    page.goto(static_url(mgr, "system.html"))
    page.wait_for("typeof renderWorkers === 'function'")
    runs = {
        "0": [{"run_id": "a", "experiment_id": "e", "eta_seconds": 600, "last_step": 50, "total_steps": 100},
              {"run_id": "b", "experiment_id": "e", "eta_seconds": 7200, "last_step": 10, "total_steps": 100}],
        "1": [{"run_id": "c", "experiment_id": "e", "eta_seconds": 60, "last_step": 9, "total_steps": 10},
              {"run_id": "d", "experiment_id": "e", "eta_seconds": None, "last_step": 3, "total_steps": None}],
    }
    page.eval(f"refresh = async () => {{}}; renderWorkers([{json.dumps(_worker(runs))}])")
    tile = "document.querySelector('.gpu-tile[data-gpu=\"{}\"]')"
    assert page.eval(f"[...{tile.format(0)}.querySelectorAll('.rc-eta')].map(e => e.textContent)") \
        == ["~10m left", "~2h00m left"]
    assert page.eval(f"{tile.format(0)}.querySelector('.gt-free').textContent") == "free in ~2h00m"
    assert page.eval(f"{tile.format(0)}.querySelector('.rc-prog i').style.width") == "50%"
    # One run without an estimate makes the free time unknown, and that run gets no ETA or bar.
    assert page.eval(f"{tile.format(1)}.querySelector('.gt-free').textContent") == "free time unknown"
    assert page.eval(f"{tile.format(1)}.querySelectorAll('.rc-eta').length") == 1
    assert page.eval(f"{tile.format(1)}.querySelectorAll('.rc-prog').length") == 1


def test_a_gpu_with_no_estimates_or_one_run_has_no_free_line(mgr, page):
    page.goto(static_url(mgr, "system.html"))
    page.wait_for("typeof renderWorkers === 'function'")
    runs = {
        "0": [{"run_id": "a", "experiment_id": "e", "eta_seconds": 600, "last_step": 5, "total_steps": 10}],
        "1": [{"run_id": "c", "experiment_id": "e", "eta_seconds": None, "last_step": None, "total_steps": None},
              {"run_id": "d", "experiment_id": "e", "eta_seconds": None, "last_step": None, "total_steps": None}],
    }
    page.eval(f"refresh = async () => {{}}; renderWorkers([{json.dumps(_worker(runs))}])")
    assert page.eval("document.querySelectorAll('.gt-free').length") == 0
    assert page.eval("document.querySelectorAll('.rc-eta').length") == 1


def test_a_running_run_row_shows_its_time_left(mgr, page):
    page.goto(static_url(mgr, "experiments.html"))
    page.wait_for("typeof runTimeHtml === 'function'")
    running = {"status": "running", "elapsed": None, "eta_seconds": 1500, "last_step": 40, "total_steps": 100}
    html = page.eval(f"runTimeHtml({json.dumps(running)})")
    assert "~25m left" in html and "Step 40 of 100" in html
    assert page.eval(f"runTimeHtml({json.dumps({**running, 'eta_seconds': None})})") == "—"
    assert page.eval("runTimeHtml({status: 'done', elapsed: 125, eta_seconds: null})") == "2m5s"
