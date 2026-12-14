"""Updating a worker started by mlsweep code too old to switch in place.

The workers of a fleet run such code the first time their manager runs code
that can switch.  The old worker here is this package with its hello saying
it cannot switch, which is all the manager goes by (and which makes its code
differ from the manager's).  It runs on a fixed port, so the manager connects
to it instead of starting its own.  Restarting it would requeue its runs, so
the manager restarts it only while it is idle, unless told otherwise.
"""

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from cluster_harness import _pids_with
from conftest import _api_get, _api_post, _api_request, _find_free_port
from test_reconnect import _wait
from test_worker_switch import _train

TOKEN = "legacy-update-token"
REPO = Path(__file__).resolve().parent.parent


def _old_package(dest: Path) -> None:
    """A copy of mlsweep whose worker says it cannot switch, like workers from before switching."""
    shutil.copytree(REPO / "mlsweep", dest / "mlsweep",
                    ignore=shutil.ignore_patterns("__pycache__", "webui", "docs"))
    worker = dest / "mlsweep" / "worker.py"
    text = worker.read_text()
    assert text.count("can_switch=True,") == 1
    worker.write_text(text.replace("can_switch=True,", "can_switch=False,"))


class Fleet:
    def __init__(self, tmp: Path, auto_update: bool):
        self.tmp = tmp
        old = tmp / "old"
        _old_package(old)
        self.proj = tmp / "proj"
        self.proj.mkdir()
        self.worker_port = _find_free_port()
        scratch = tmp / "scratch"
        # The old worker, as a fleet has it before its manager is updated.
        self.old_worker = subprocess.Popen(
            [sys.executable, "-m", "mlsweep.worker", "--token", TOKEN, "--remote-dir", str(self.proj),
             "--scratch-dir", str(scratch), "--port", str(self.worker_port), "--devices", "0", "--jobs", "0"],
            env={**os.environ, "PYTHONPATH": str(old), "CUDA_VISIBLE_DEVICES": "0"},
            stdout=subprocess.PIPE, stderr=open(tmp / "old_worker.log", "w"), cwd=tmp)
        assert self.old_worker.stdout is not None
        assert self.old_worker.stdout.readline().startswith(b"PORT=")
        (tmp / "workers.toml").write_text(
            f'[[workers]]\nhost = "localhost"\nremote_dir = "{self.proj}"\nport = {self.worker_port}\n'
            f'devices = [0]\njobs = 0\n')
        self.port = _find_free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": "0", "MLSWEEP_UPDATE_SETTLE": "1"}
        self.db = tmp / "m.db"
        self.manager = subprocess.Popen(
            [sys.executable, "-m", "mlsweep.manager", "--port", str(self.port), "--db", str(self.db),
             "--mlsweep-dir", str(tmp / "out"), "--token", TOKEN, "--workers", str(tmp / "workers.toml"),
             "--scratch-dir", str(scratch), "--no-terminals"],
            stdout=open(tmp / "manager.log", "w"), stderr=subprocess.STDOUT, env=env, cwd=tmp)
        _wait(lambda: self.worker().get("status") == "connected", 60, "the old worker to connect")
        if not auto_update:
            _api_request(self.url, TOKEN, "PATCH", "/api/scheduler", {"auto_update": False})

    def worker(self) -> dict:
        try:
            ws = _api_get(self.url, TOKEN, "/api/workers")
        except OSError:
            return {}
        return ws[0] if ws else {}

    def job(self, eid, rid) -> dict:
        return _api_get(self.url, TOKEN, f"/api/jobs/{rid}?experiment_id={eid}")

    def submit(self, eid, rid, command):
        _api_post(self.url, TOKEN, "/api/jobs", {"run_id": rid, "experiment_id": eid, "gpus_per_run": 0,
                                                 "command": command})

    def close(self):
        if self.manager.poll() is None:
            self.manager.terminate()
            try:
                self.manager.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.manager.kill()
        for pid in _pids_with(str(self.proj)):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        if self.old_worker.poll() is None:
            self.old_worker.kill()


@pytest.fixture
def fleet(tmp_path, request):
    f = Fleet(tmp_path, auto_update=getattr(request, "param", True))
    yield f
    f.close()


def test_an_idle_old_worker_is_restarted_with_the_new_code(fleet):
    f = fleet
    assert f.worker()["outdated"] and not f.worker()["can_switch"]
    _wait(lambda: f.worker().get("can_switch") and f.worker()["status"] == "connected", 60,
          "the worker to come back with the new code")
    assert not f.worker()["outdated"]
    assert f.old_worker.wait(10) == 0  # told to shut down, it exited


@pytest.mark.parametrize("fleet", [False], indirect=True)
def test_a_busy_old_worker_drains_before_it_restarts(fleet):
    f = fleet
    _api_post(f.url, TOKEN, "/api/experiments", {"campaign": "t", "experiment_id": "e"})
    f.submit("e", "first", _train(60, 0.05))
    _wait(lambda: f.job("e", "first")["status"] == "running", 30, "the run to start")
    resp = _api_post(f.url, TOKEN, f"/api/workers/{f.worker()['worker_id']}/update", {})
    assert resp["status"] == "draining"
    assert f.worker()["update"] == "draining"
    f.submit("e", "second", _train(5, 0.02))
    # Nothing new starts on a draining worker.
    time.sleep(1.5)
    assert f.job("e", "second")["status"] == "pending"
    _wait(lambda: f.job("e", "first")["status"] == "done", 60, "the first run to finish")
    assert f.job("e", "first")["attempt"] == 1  # it was never requeued
    _wait(lambda: f.worker().get("can_switch") and f.worker()["status"] == "connected", 60,
          "the worker to come back with the new code")
    _wait(lambda: f.job("e", "second")["status"] == "done", 60, "the second run, on the new worker")


@pytest.mark.parametrize("fleet", [False], indirect=True)
def test_now_restarts_a_busy_old_worker_and_requeues_its_run(fleet):
    f = fleet
    _api_post(f.url, TOKEN, "/api/experiments", {"campaign": "t", "experiment_id": "e"})
    f.submit("e", "r", _train(400, 0.05))
    _wait(lambda: f.job("e", "r")["status"] == "running", 30, "the run to start")
    resp = _api_post(f.url, TOKEN, f"/api/workers/{f.worker()['worker_id']}/update", {"now": True})
    assert resp["status"] == "restarting"
    _wait(lambda: f.worker().get("can_switch") and f.worker()["status"] == "connected", 60,
          "the worker to come back with the new code")
    _wait(lambda: f.job("e", "r")["attempt"] == 2 and f.job("e", "r")["status"] == "running", 60,
          "the run to start over on the new worker")
