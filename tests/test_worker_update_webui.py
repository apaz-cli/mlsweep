"""The System page's worker updates: the Auto-update toggle, Update all, and each card's note.

Skipped when no Chromium-family browser is installed (set MLSWEEP_TEST_CHROME
to point at one).
"""

import json

import pytest

from browser import Browser, find_chromium
from campaign_helpers import ok, shared_manager, static_url

CHROME = find_chromium()
pytestmark = pytest.mark.skipif(CHROME is None, reason="no Chromium-family browser installed")


@pytest.fixture(scope="module")
def mgr(tmp_path_factory):
    yield from shared_manager(tmp_path_factory, "worker_update_webui")


@pytest.fixture
def page():
    b = Browser(CHROME)
    yield b
    b.close()


def _active(page) -> list[str]:
    return page.eval("[...document.querySelectorAll('#autoupdate-toggle button.active')].map(b => b.textContent)")


def test_the_auto_update_toggle_turns_updates_off_and_on(mgr, page):
    page.goto(static_url(mgr, "system.html"))
    page.wait_for("document.querySelector('#autoupdate-toggle button.active') !== null")
    assert _active(page) == ["On"]
    page.eval("document.querySelector('#autoupdate-toggle [data-auto=off]').click()")
    page.wait_for("document.querySelector('#autoupdate-toggle button.active').textContent === 'Off'")
    assert ok(mgr, "GET", "/api/scheduler")["auto_update"] is False
    page.goto(static_url(mgr, "system.html"))
    page.wait_for("document.querySelector('#autoupdate-toggle button.active') !== null")
    assert _active(page) == ["Off"]
    page.eval("document.querySelector('#autoupdate-toggle [data-auto=on]').click()")
    page.wait_for("document.querySelector('#autoupdate-toggle button.active').textContent === 'On'")
    assert ok(mgr, "GET", "/api/scheduler")["auto_update"] is True


def _worker(**fields) -> dict:
    return {"worker_id": "gpu1:7000", "host": "gpu1", "status": "connected", "gpus": [0],
            "gpu_runs": {"0": [{"experiment_id": "e", "run_id": "r"}]}, "max_jobs_per_gpu": 1,
            "update": "", "update_error": "", **fields}


def test_cards_say_how_an_outdated_worker_updates(mgr, page):
    page.goto(static_url(mgr, "system.html"))
    page.wait_for("typeof renderWorkers === 'function'")
    page.eval("refresh = async () => {}")
    notes = "[...document.querySelectorAll('.worker-card .worker-warning, .worker-card .worker-error')].map(b => b.textContent)"
    button = "document.getElementById('btn-update-all')"

    page.eval(f"renderWorkers([{json.dumps(_worker(outdated=True, can_switch=True))}])")
    assert any("switches it in place; its runs carry on" in t for t in page.eval(notes))
    assert page.eval(f"getComputedStyle({button}).display") != "none"
    assert page.eval(f"{button}.textContent") == "Update 1 worker"
    # One that can switch has no "restart now" in its menu; one too old to switch does.
    assert not any("Restart now" in i["label"] for i in page.eval("workerItems('gpu1:7000', true)"))

    page.eval(f"renderWorkers([{json.dumps(_worker(outdated=True, can_switch=False))}])")
    assert any("restarts it once its runs are done" in t for t in page.eval(notes))
    assert any(i["label"] == "Restart now with the new code (requeue 1)"
               for i in page.eval("workerItems('gpu1:7000', true)"))

    page.eval(f"renderWorkers([{json.dumps(_worker(outdated=True, update='draining'))}])")
    assert any("once its 1 run is done" in t for t in page.eval(notes))
    assert page.eval(f"getComputedStyle({button}).display") == "none"

    page.eval(f"renderWorkers([{json.dumps(_worker(update='switching'))}])")
    assert any("Switching to the manager's code; its run carries on" in t for t in page.eval(notes))

    page.eval(f"renderWorkers([{json.dumps(_worker(update_error='it came back running x'))}])")
    assert any("Last update failed: it came back running x" in t for t in page.eval(notes))
