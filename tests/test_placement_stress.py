"""WORKERS and EXCLUSIVE under load, under fiddling, and across manager crashes.

Each test drives a real manager and workers (see cluster_harness.py) and
checks from the job journal what actually ran:

  * a run of an EXCLUSIVE sweep never shares a GPU with another run, from its
    start to its end, on every node it has;
  * a sweep with WORKERS runs only where they allow;
  * every job runs, and (without evictions) runs once;
  * no scheduling pass failed (the scheduler logs such errors and carries on,
    so they would not show up otherwise).

tests/test_scheduler_sim.py checks the same rules on random worlds in-process;
these find what only real timing shows.
"""

import random
import re
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from cluster_harness import Cluster, wait_until


@pytest.fixture
def cluster_factory(tmp_path):
    made = []

    def make(workers, sub="c"):
        d = tmp_path / sub
        d.mkdir()
        c = Cluster(d, workers)
        made.append(c)
        return c

    yield make
    for c in made:
        c.close()


def _gpus(c, span) -> list[tuple[str, str]]:
    """(worker id, GPU) of each GPU *span* ran on.  Its worker is the worker's IPC socket, named by port."""
    port = re.search(r"worker-(\d+)\.sock", span.worker).group(1)
    wid = next(w for w in c.worker_ids if w.endswith(f":{port}"))
    return [(wid, g) for g in span.gpu.split(",") if g != "-"]


def _runs_per_gpu(c, spans) -> dict:
    """Most runs at once on each GPU.  A run with several GPUs has a process per GPU; it counts once.

    For sweeps without evictions: a run's attempts on one GPU would count as one long run.
    """
    runs: dict = {}
    for s in spans:
        for slot in _gpus(c, s):
            key = (slot, s.experiment, s.run)
            start, stop = runs.get(key, (s.start, s.stop))
            runs[key] = (min(start, s.start), None if stop is None or s.stop is None else max(stop, s.stop))
    events: dict = {}
    for (slot, *_), (start, stop) in runs.items():
        events.setdefault(slot, []).extend([(start, 1), (stop if stop is not None else float("inf"), -1)])
    out = {}
    for slot, evs in events.items():
        cur = best = 0
        for _, d in sorted(evs):
            cur += d
            best = max(best, cur)
        out[slot] = best
    return out


def _assert_alone(c, spans, exclusive: set[str]) -> None:
    """No run of an exclusive sweep overlapped another run on any of its GPUs."""
    end = float("inf")
    for t in [s for s in spans if s.experiment in exclusive]:
        mine = set(_gpus(c, t))
        for s in spans:
            if (s.experiment, s.run) == (t.experiment, t.run):
                continue  # its own other nodes, or its own earlier attempt
            if s.start < (t.stop or end) and t.start < (s.stop or end) and mine & set(_gpus(c, s)):
                raise AssertionError(f"{t.experiment}/{t.run} on {sorted(mine)} shared a GPU with "
                                     f"{s.experiment}/{s.run} on {_gpus(c, s)}")


def _assert_clean_logs(c) -> None:
    for log in c.tmp.glob("manager_*.log"):
        text = log.read_text(errors="replace")
        assert "scheduling pass failed" not in text and "Traceback" not in text, f"{log.name}:\n{text[-3000:]}"


def _burst(c, batches, seed: int) -> None:
    """Submit *batches* of (eid, rids, seconds, fields) from several threads at once, in small jittered bursts."""
    def send(i_batch):
        i, (eid, rids, seconds, fields) = i_batch
        r = random.Random(seed + i)
        rids = list(rids)
        while rids:
            n = r.randint(1, 4)
            chunk, rids = rids[:n], rids[n:]
            c.submit_many(eid, chunk, *seconds, **fields)
            time.sleep(r.random() * 0.1)

    with ThreadPoolExecutor(len(batches)) as pool:
        list(pool.map(send, enumerate(batches)))


def test_mixed_sweeps_under_load_keep_every_rule(cluster_factory):
    c = cluster_factory([{"devices": [0, 1], "jobs": 2}, {"devices": [0, 1], "jobs": 2}])
    w0, _ = c.worker_ids
    x5 = c.experiment("x5", controls={"exclusive": True})
    x0 = c.experiment("x0", controls={"exclusive": True})
    x2 = c.experiment("x2", controls={"exclusive": True})
    only = c.experiment("only", controls={"run_on": {w0: [1]}})
    rest = c.experiment("rest")
    r = random.Random(11)
    batches = [
        (x5, [f"a{i}" for i in range(6)], (0.4,), {"gpus": 1, "priority": 5}),
        (x0, [f"b{i}" for i in range(6)], (0.3,), {"gpus": 1}),
        (x2, [f"c{i}" for i in range(3)], (0.3,), {"gpus": 2, "priority": 3}),
        (only, [f"d{i}" for i in range(8)], (0.3,), {"gpus": 1}),
    ]
    for i in range(4):
        batches.append((rest, [f"e{i}_{k}" for k in range(6)], (r.uniform(0.1, 0.5),),
                        {"gpus": r.choice([0, 1, 1]), "priority": r.randint(-2, 2)}))
    _burst(c, batches, seed=5)
    for eid, n in ((x5, 6), (x0, 6), (x2, 3), (only, 8), (rest, 24)):
        c.wait_statuses(eid, {"done": n}, timeout=150)

    spans = c.spans()
    for eid in (x5, x0, only, rest):
        assert set(c.starts(eid).values()) == {1}, eid
    assert set(c.starts(x2).values()) == {2}  # one process per GPU, run once
    _assert_alone(c, spans, {x5, x0, x2})
    assert {g for s in c.spans(only) for g in _gpus(c, s)} == {(w0, "1")}
    per_gpu = _runs_per_gpu(c, spans)
    assert max(per_gpu.values()) <= 2, per_gpu
    _assert_clean_logs(c)


def test_fiddling_with_every_control_keeps_exclusive_runs_alone(cluster_factory):
    """Six threads change controls, priorities, pauses, caps and pools at random
    while sweeps run.  Exclusive runs stay alone, and afterwards every job runs."""
    c = cluster_factory([{"devices": [0, 1], "jobs": 0}, {"devices": [0, 1], "jobs": 0}])
    x = c.experiment("x", controls={"exclusive": True})
    y = c.experiment("y", controls={"exclusive": True})
    flip = c.experiment("flip", controls={"exclusive": True})
    moved = c.experiment("moved")
    rest = c.experiment("rest")
    sizes = {x: 10, y: 4, flip: 8, moved: 10, rest: 30}
    rids = {eid: [f"{eid[:2]}{i}" for i in range(n)] for eid, n in sizes.items()}
    c.submit_many(x, rids[x], 0.3, gpus=1, priority=2)
    c.submit_many(y, rids[y], 0.3, gpus=2)
    c.submit_many(flip, rids[flip], 0.3, gpus=1)
    c.submit_many(moved, rids[moved], 0.3, gpus=1)
    c.submit_many(rest, rids[rest], 0.2, gpus=1)
    stop = time.time() + 6

    def fiddle(seed):
        r = random.Random(seed)
        while time.time() < stop:
            wid = r.choice(c.worker_ids)
            eid = r.choice(list(sizes))
            action = r.randrange(10)
            if action == 0:
                c.patch(f"/api/experiments/{moved}/controls", r.choice([
                    {"run_on": {wid: [r.randrange(2)]}}, {"run_on": {wid: None}}, {"run_on": None},
                    {"gpu_type": "no-such-gpu"}, {"gpu_type": None}]))
            elif action == 1:
                c.patch(f"/api/experiments/{flip}/controls", {"exclusive": r.random() < 0.5})
            elif action == 2:
                c.patch(f"/api/experiments/{eid}/jobs/{r.choice(rids[eid])}", {"priority": r.randint(-3, 6)})
            elif action == 3:
                body = {"worker_id": wid} if r.random() < 0.7 else {}
                c.post(f"/api/scheduler/{r.choice(['pause', 'unpause'])}", body)
            elif action == 4:
                c.patch(f"/api/workers/{wid}/concurrency", {"max_jobs_per_gpu": r.randrange(4)})
            elif action == 5:
                c.set_exp_status(eid, r.choice(["paused", "running", "running"]))
            elif action == 6:
                c.put(f"/api/experiments/{rest}/max_concurrent", {"max_concurrent": r.randrange(4)})
            elif action == 7:
                c.patch(f"/api/workers/{wid}/devices", {r.choice(["add", "remove"]): [r.randrange(2)]})
            else:
                c.get("/api/workers")
            time.sleep(r.random() * 0.05)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fiddle, range(6)))
    c.post("/api/scheduler/unpause")
    c.patch(f"/api/experiments/{moved}/controls", {"run_on": None, "gpu_type": None})
    c.put(f"/api/experiments/{rest}/max_concurrent", {"max_concurrent": 0})
    for wid in c.worker_ids:
        c.patch(f"/api/workers/{wid}/devices", {"add": [0, 1]})
        c.patch(f"/api/workers/{wid}/concurrency", {"max_jobs_per_gpu": 0})
    for eid in sizes:
        c.set_exp_status(eid, "running")
    for eid, n in sizes.items():
        c.wait_statuses(eid, {"done": n}, timeout=150)

    spans = c.spans()
    _assert_alone(c, spans, {x, y})
    for eid in sizes:  # an eviction runs a job again, but every job ran
        assert set(c.starts(eid)) == set(rids[eid])
    _assert_clean_logs(c)


def test_manager_crashes_keep_exclusive_runs_alone(cluster_factory):
    c = cluster_factory([{"devices": [0], "jobs": 0}, {"devices": [0], "jobs": 0}])
    x = c.experiment("x", controls={"exclusive": True})
    rest = c.experiment("rest")
    c.submit_many(x, [f"x{i}" for i in range(8)], 1.2, gpus=1, priority=1)
    c.submit_many(rest, [f"r{i}" for i in range(12)], 1.2, gpus=1)
    for n in (3, 9):
        wait_until(lambda: len(c.spans()) >= n, 60, f"{n} starts")
        c.kill_manager()
        c.start_manager()
    c.wait_statuses(x, {"done": 8}, timeout=150)
    c.wait_statuses(rest, {"done": 12}, timeout=150)
    spans = c.spans()
    for eid in (x, rest):
        assert set(c.starts(eid).values()) == {1}, eid
    _assert_alone(c, spans, {x})
    _assert_clean_logs(c)


def test_multinode_exclusive_runs_hold_every_node(cluster_factory):
    c = cluster_factory([{"devices": [0, 1], "jobs": 0}, {"devices": [0, 1], "jobs": 0}])
    m = c.experiment("m", controls={"exclusive": True})
    rest = c.experiment("rest")
    _burst(c, [(m, [f"m{i}" for i in range(4)], (0.5,), {"gpus": 1, "nodes_per_run": 2, "priority": 1}),
               (rest, [f"r{i}" for i in range(20)], (0.3,), {"gpus": 1})], seed=9)
    c.wait_statuses(m, {"done": 4}, timeout=150)
    c.wait_statuses(rest, {"done": 20}, timeout=150)
    spans = c.spans()
    assert all(n == 2 for n in c.starts(m).values())  # both nodes of each run
    _assert_alone(c, spans, {m})
    _assert_clean_logs(c)
