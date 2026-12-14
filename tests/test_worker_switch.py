"""A worker switches to other code in place and keeps its runs.

These run a real manager with real local workers (tests/cluster_harness.py)
and real training processes that print a line and log a metric every step.
A switch must leave each run as it was: the same process, one attempt, every
log line and every metric exactly once, and the right exit code at the end.
"""

import json
import os
import sys
import time

import pytest

from cluster_harness import Cluster, wait_until

# Prints "line N" and logs {"x": N} at step N, every *interval* seconds, for
# *steps* steps; then exits with *code*.  A held stdout pipe or logger socket
# would block it, so a switch that stalls the run shows up as missed time.
_TRAIN = r"""
import sys, time
from mlsweep.logger import MLSweepLogger
steps, interval, code = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
log = MLSweepLogger()
for i in range(steps):
    print(f"line {i}", flush=True)
    log.log({"x": i}, step=i)
    time.sleep(interval)
print("done", flush=True)
log.close()
sys.exit(code)
"""


def _train(steps: int, interval: float = 0.05, code: int = 0) -> list[str]:
    return [sys.executable, "-c", _TRAIN, str(steps), str(interval), str(code)]


@pytest.fixture
def cluster(tmp_path):
    c = Cluster(tmp_path, [{"devices": [0], "jobs": 0}])
    yield c
    c.close()


def _submit(c: Cluster, eid: str, rid: str, command: list[str], **fields) -> None:
    c.post("/api/jobs", {"run_id": rid, "experiment_id": eid, "gpus_per_run": 0, "command": command, **fields})


def _log(c: Cluster, eid: str, rid: str) -> str:
    return c.get_text(f"/api/experiments/{eid}/jobs/{rid}/logs")


def _metrics(c: Cluster, eid: str, rid: str) -> list[dict]:
    text = c.get_text(f"/api/experiments/{eid}/jobs/{rid}/metrics")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _worker(c: Cluster) -> dict:
    return c.get(f"/api/workers/{c.worker_ids[0]}")


def _switch(c: Cluster, timeout: float = 30) -> float:
    """Ask the worker to switch and wait until it is back; returns the seconds it took."""
    t0 = time.monotonic()
    before = c.worker_pids(c.ports[0])
    assert c.post(f"/api/workers/{c.worker_ids[0]}/update")["status"] == "switching"
    wait_until(lambda: _worker(c)["update"] == "" and _worker(c)["status"] == "connected"
               and _worker(c)["update_error"] == "", timeout, "the switch to finish")
    took = time.monotonic() - t0
    assert c.worker_pids(c.ports[0]) == before, "a switch keeps the worker's process"
    return took


def _assert_whole(c: Cluster, eid: str, rid: str, steps: int) -> None:
    log = _log(c, eid, rid).splitlines()
    lines = [ln for ln in log if ln.startswith("line ")]
    assert lines == [f"line {i}" for i in range(steps)], "every line once, in order"
    assert log[-1] == "done"
    xs = [m["x"] for m in _metrics(c, eid, rid)]
    assert xs == list(range(steps)), "every metric once, in order"


def test_a_switch_keeps_a_running_run(cluster):
    c = cluster
    eid = c.experiment("switch")
    _submit(c, eid, "r", _train(120))
    wait_until(lambda: c.job(eid, "r")["status"] == "running", 30, "the run to start")
    wait_until(lambda: len(_metrics(c, eid, "r")) >= 10, 30, "some metrics")
    took = _switch(c)
    assert took < 10
    job = c.job(eid, "r")
    assert job["status"] == "running" and job["attempt"] == 1
    wait_until(lambda: c.job(eid, "r")["status"] == "done", 60, "the run to complete")
    assert c.job(eid, "r")["attempt"] == 1
    _assert_whole(c, eid, "r", 120)


def test_a_run_that_ends_during_the_switch_keeps_its_exit_code(cluster):
    """Runs whose processes exit around the switch: the new code reaps them."""
    c = cluster
    eid = c.experiment("ends")
    for i, code in enumerate((0, 3, 0, 5)):
        _submit(c, eid, f"r{i}", _train(20 + 2 * i, 0.05, code))
    wait_until(lambda: all(j["status"] == "running" for j in c.jobs(eid).values()), 30, "the runs to start")
    _switch(c)
    wait_until(lambda: all(j["status"] in ("done", "failed") for j in c.jobs(eid).values()), 60,
               "the runs to end")
    jobs = c.jobs(eid)
    assert [jobs[f"r{i}"]["status"] for i in range(4)] == ["done", "failed", "done", "failed"]
    assert all(j["attempt"] == 1 for j in jobs.values())
    for i in range(4):
        _assert_whole(c, eid, f"r{i}", 20 + 2 * i)


def test_switching_again_and_again(cluster):
    c = cluster
    eid = c.experiment("again")
    _submit(c, eid, "long", _train(300, 0.05))
    wait_until(lambda: c.job(eid, "long")["status"] == "running", 30, "the run to start")
    for _ in range(4):
        _switch(c)
        time.sleep(0.5)
    wait_until(lambda: c.job(eid, "long")["status"] == "done", 90, "the run to complete")
    assert c.job(eid, "long")["attempt"] == 1
    _assert_whole(c, eid, "long", 300)


def test_runs_submitted_during_a_switch_start_after_it(cluster):
    c = cluster
    eid = c.experiment("during")
    _submit(c, eid, "first", _train(100, 0.05))
    wait_until(lambda: c.job(eid, "first")["status"] == "running", 30, "the run to start")
    assert c.post(f"/api/workers/{c.worker_ids[0]}/update")["status"] == "switching"
    for i in range(10):
        _submit(c, eid, f"late{i}", _train(5, 0.02))
    wait_until(lambda: all(j["status"] == "done" for j in c.jobs(eid).values()), 90, "all runs to complete")
    assert all(j["attempt"] == 1 for j in c.jobs(eid).values())
    _assert_whole(c, eid, "first", 100)


def test_a_cancel_after_a_switch_stops_the_run(cluster):
    c = cluster
    eid = c.experiment("cancel")
    _submit(c, eid, "r", _train(1000, 0.05))
    wait_until(lambda: c.job(eid, "r")["status"] == "running", 30, "the run to start")
    _switch(c)
    c.cancel(eid, "r")
    wait_until(lambda: c.job(eid, "r")["status"] == "cancelled", 30, "the cancel")
    wait_until(lambda: not [p for p in _pids_of(c, eid)], 30, "the run's process to exit")


def _pids_of(c: Cluster, eid: str) -> list[int]:
    out = []
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            env = open(f"/proc/{d}/environ", "rb").read().split(b"\0")
        except OSError:
            continue
        if f"EXP_EXPERIMENT={eid}".encode() in env and b"MLSWEEP_RUN_NAME=r" in env:
            out.append(int(d))
    return out


def test_a_run_setting_up_is_waited_for(cluster):
    """A run whose setup command is still going when the switch begins: the switch
    waits for its processes to start, and both carry on."""
    c = cluster
    eid = c.experiment("setup")
    _submit(c, eid, "r", _train(40, 0.05), setup_command="sleep 2")
    wait_until(lambda: c.job(eid, "r")["status"] in ("dispatched", "running"), 30, "the run to be placed")
    _switch(c, timeout=60)
    wait_until(lambda: c.job(eid, "r")["status"] == "done", 60, "the run to complete")
    assert c.job(eid, "r")["attempt"] == 1
    _assert_whole(c, eid, "r", 40)


def test_a_worker_whose_manager_died_still_switches(cluster):
    """The worker's stdout and stderr are pipes to the manager that started it.
    Once that manager is gone, a print used to raise BrokenPipeError, which
    stopped a switch half way and left the worker frozen.  Its output now goes
    to a log file in its scratch dir instead."""
    c = cluster
    eid = c.experiment("orphan")
    _submit(c, eid, "r", _train(150, 0.05))
    wait_until(lambda: c.job(eid, "r")["status"] == "running", 30, "the run to start")
    c.kill_manager()
    c.start_manager()
    _switch(c)
    wait_until(lambda: c.job(eid, "r")["status"] == "done", 60, "the run to complete")
    assert c.job(eid, "r")["attempt"] == 1
    _assert_whole(c, eid, "r", 150)
    logs = list((c.tmp / "scratch").rglob(".worker-*.log"))
    assert logs and "switched to" in logs[0].read_text()


def test_a_multinode_runs_outputs_arrive_from_every_node(tmp_path):
    """Each node pushes its outputs after its result.  The run's job_nodes used to
    be deleted when the last result came, so every final push found no node,
    got 410, and the outputs stayed "pending" for good."""
    c = Cluster(tmp_path, [{"devices": [0], "jobs": 0}, {"devices": [0], "jobs": 0}])
    try:
        eid = c.experiment("multinode")
        script = ("import os; open(os.path.join(os.environ['MLSWEEP_RUN_DIR'], 'out.txt'), 'w')"
                  ".write(os.environ.get('MLSWEEP_NODE_RANK', '?'))")
        c.post("/api/jobs", {"run_id": "r", "experiment_id": eid, "gpus_per_run": 0, "nodes_per_run": 2,
                             "command": [sys.executable, "-c", script]})
        wait_until(lambda: c.job(eid, "r")["status"] in ("done", "failed"), 60, "the run to end")
        assert c.job(eid, "r")["status"] == "done"
        wait_until(lambda: c.job(eid, "r")["outputs_status"] == "synced", 30, "both nodes' outputs")
        out = c.tmp / "out" / "experiments" / eid / "r"
        assert {(out / f"node{n}" / "artifacts" / "out.txt").read_text() for n in (0, 1)} == {"0", "1"}
    finally:
        c.close()
