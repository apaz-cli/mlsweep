"""WORKERS, GPU_TYPE and EXCLUSIVE: where a sweep's runs may start.

The parsing and the scheduler's helpers are tested directly.  The cluster
tests drive a real manager and workers through cluster_harness.
"""

import pytest

from cluster_harness import TOKEN, Cluster, stays, wait_until
from mlsweep._manager_db import SchedulableJob
from mlsweep._manager_state import WorkerConn
from mlsweep._manager_workers import _allowed_gpus, _job_pools, _reserve
from mlsweep._sweep import (
    build_controls,
    format_run_on,
    parse_run_on,
    run_on_from_flags,
    run_on_gpus,
    validate_controls,
    worker_matches,
)
from mlsweep.run_sweep import describe_controls, unmatched_placement

# ── parsing ────────────────────────────────────────────────────────────────────


def test_workers_takes_a_name_a_list_or_a_dict():
    assert parse_run_on("localhost") == {"localhost": None}
    assert parse_run_on(["localhost", "aaron@*"]) == {"localhost": None, "aaron@*": None}
    assert parse_run_on({"localhost": 0, "big": [5, 4, 4], "any": None}) == {
        "localhost": [0], "big": [4, 5], "any": None}


@pytest.mark.parametrize("value,match", [
    ([], "empty"), ({}, "empty"), (3, "must be a worker name"), ([""], "non-empty"),
    ({"w": []}, "non-empty list"), ({"w": [-1]}, "GPU id"), ({"w": [True]}, "GPU id"), ({"w": "0"}, "GPU id"),
])
def test_bad_workers_are_refused(value, match):
    with pytest.raises(ValueError, match=match):
        parse_run_on(value)


def test_on_flags_merge_the_gpus_of_a_worker_named_twice():
    assert run_on_from_flags(["localhost=0", "localhost=2,1", "big"]) == {"localhost": [0, 1, 2], "big": None}
    assert run_on_from_flags(["localhost=0", "localhost"]) == {"localhost": None}
    assert format_run_on(run_on_from_flags(["localhost=0,1", "aaron@*"])) == "localhost=0,1, aaron@*"
    for bad in ("=0", "w=", "w=a", "w=-1"):
        with pytest.raises(ValueError):
            run_on_from_flags([bad])


def test_a_pattern_names_the_worker_by_id_host_or_bare_host():
    wid, host = "aaron@95.133.252.99:dynamic", "aaron@95.133.252.99"
    for pattern in (wid, host, "95.133.252.99", "aaron@*", "*:dynamic"):
        assert worker_matches(pattern, wid, host), pattern
    assert worker_matches("localhost", "localhost:ephemeral:0", "localhost")
    assert not worker_matches("local", "localhost:ephemeral:0", "localhost")
    assert not worker_matches("Localhost", "localhost:ephemeral:0", "localhost")


def test_run_on_gpus_unions_the_patterns_a_worker_matches():
    run_on = {"localhost": [0], "local*": [2]}
    assert run_on_gpus(run_on, "localhost:1", "localhost", [0, 1, 2]) == [0, 2]
    assert run_on_gpus({**run_on, "*": None}, "localhost:1", "localhost", [0, 1, 2]) == [0, 1, 2]
    assert run_on_gpus(run_on, "other:1", "other", [0, 1]) is None
    assert run_on_gpus({"localhost": [7]}, "localhost:1", "localhost", [0, 1]) == []


def test_controls_carry_the_placement_settings():
    c = build_controls(workers={"localhost": 0}, gpu_type=" 5090 ", exclusive=True)
    assert c == {"run_on": {"localhost": [0]}, "gpu_type": "5090", "exclusive": True}
    assert validate_controls(c) == c
    assert validate_controls({"exclusive": False}) is None
    assert build_controls(exclusive=False) is None
    with pytest.raises(ValueError, match="EXCLUSIVE"):
        build_controls(exclusive="yes")
    with pytest.raises(ValueError, match="GPU_TYPE"):
        build_controls(gpu_type="")
    assert describe_controls(c) == [
        "runs start only on localhost=0 (WORKERS)",
        "runs start only on GPUs named like '5090' (GPU_TYPE)",
        "each run has its GPUs to itself (EXCLUSIVE)",
    ]


def test_the_sweep_file_settings_reach_the_controls(tmp_path):
    from mlsweep._sweep import load_sweep_file

    f = tmp_path / "timing.py"
    f.write_text('COMMAND = "echo"\nOPTIONS = {}\nWORKERS = {"localhost": [0]}\n'
                 'GPU_TYPE = "5090"\nEXCLUSIVE = True\n')
    assert load_sweep_file(f)["controls"] == {
        "run_on": {"localhost": [0]}, "gpu_type": "5090", "exclusive": True}


# ── the scheduler's helpers ────────────────────────────────────────────────────


def _worker(wid: str, gpus: list[int], names: dict[int, str] | None = None) -> WorkerConn:
    wc = WorkerConn(worker_id=wid, host=wid.split(":")[0], port=0, status="connected", gpus=gpus,
                    max_jobs_per_gpu=0)
    wc.gpu_stats = {g: {"gpu": g, "name": n} for g, n in (names or {}).items()}
    return wc


def _job(priority: int = 0, gpus: int = 1, nodes: int = 1) -> SchedulableJob:
    return SchedulableJob("e", "r", gpus, nodes, priority)


def test_allowed_gpus_applies_workers_and_gpu_type():
    wc = _worker("localhost:1", [0, 1], {0: "NVIDIA GeForce RTX 5090", 1: "NVIDIA GeForce RTX 4070"})
    assert _allowed_gpus(wc, {}) == [0, 1]
    assert _allowed_gpus(wc, {"run_on": {"localhost": [1]}}) == [1]
    assert _allowed_gpus(wc, {"run_on": {"other": None}}) is None
    assert _allowed_gpus(wc, {"gpu_type": "rtx 5090"}) == [0]
    assert _allowed_gpus(wc, {"gpu_type": "5090", "run_on": {"localhost": [1]}}) == []
    wc.gpu_stats = {}  # no stats yet: no name to match
    assert _allowed_gpus(wc, {"gpu_type": "5090"}) == []


def test_pools_keep_jobs_off_held_gpus_and_reservations_of_higher_priority():
    a, b = _worker("a:1", [0, 1]), _worker("b:1", [0])
    occ = {"a:1": {0: 1, 1: 0}, "b:1": {0: 0}}
    held = {("a:1", 1)}
    reserved = {("b:1", 0): 5}
    assert _job_pools(_job(0), {}, [a, b], occ, set(), {}, exclusive=False) is None
    assert _job_pools(_job(0), {}, [a, b], occ, held, reserved, exclusive=False) == {"a:1": [0], "b:1": []}
    assert _job_pools(_job(5), {}, [a, b], occ, held, reserved, exclusive=False) == {"a:1": [0], "b:1": [0]}
    # An exclusive job needs GPUs with no run on them.
    assert _job_pools(_job(5), {}, [a, b], occ, held, reserved, exclusive=True) == {"a:1": [], "b:1": [0]}
    assert _job_pools(_job(9), {"run_on": {"b": None}}, [a, b], occ, set(), {}, exclusive=True) == {"b:1": [0]}


def test_an_exclusive_job_reserves_the_gpus_that_empty_soonest():
    a, b = _worker("a:1", [0, 1, 2]), _worker("b:1", [0, 1])
    occ = {"a:1": {0: 3, 1: 1, 2: 2}, "b:1": {0: 2, 1: 2}}
    topos: dict = {"a:1": {}, "b:1": {}}
    reserved: dict = {}
    _reserve(_job(4), {}, [a, b], occ, topos, reserved)
    assert reserved == {("a:1", 1): 4}
    _reserve(_job(4), {}, [a, b], occ, topos, reserved)  # the next one takes the next best
    assert reserved == {("a:1", 1): 4, ("a:1", 2): 4}
    _reserve(_job(2, gpus=2), {"run_on": {"b": None}}, [a, b], occ, topos, reserved)
    assert reserved[("b:1", 0)] == reserved[("b:1", 1)] == 2
    before = dict(reserved)
    _reserve(_job(1, gpus=3), {}, [a, b], occ, topos, reserved)  # no three unreserved GPUs anywhere
    assert reserved == before


def test_unmatched_placement_names_what_no_worker_has():
    workers = [{"worker_id": "localhost:1", "host": "localhost", "status": "connected", "gpus": [0, 1],
                "gpu_stats": {"0": {"name": "RTX 5090"}, "1": {"name": "RTX 4070"}}},
               {"worker_id": "big:1", "host": "big", "status": "dead", "gpus": [0]}]
    assert unmatched_placement(None, workers) is None
    assert unmatched_placement({"run_on": {"localhost": [1]}}, workers) is None
    assert unmatched_placement({"gpu_type": "5090"}, workers) is None
    why = unmatched_placement({"run_on": {"localhost": [1]}, "gpu_type": "5090"}, workers)
    assert why and "WORKERS localhost=1 and GPU_TYPE '5090'" in why
    assert unmatched_placement({"run_on": {"big": None}}, workers)  # big is not connected


# ── a real manager ─────────────────────────────────────────────────────────────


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


def test_workers_keeps_runs_on_the_named_worker_and_gpu(cluster_factory):
    c = cluster_factory([{"devices": [0, 1], "jobs": 0}, {"devices": [0, 1], "jobs": 0}])
    chosen, _ = c.worker_ids
    eid = c.experiment("only_one", controls={"run_on": {chosen: [1]}})
    c.submit_many(eid, [f"r{i}" for i in range(4)], 0.2, gpus=1)
    c.wait_statuses(eid, {"done": 4})
    assert {j["worker_id"] for j in c.jobs(eid).values()} == {chosen}
    assert {s.gpu for s in c.spans(eid)} == {"1"}


def test_a_worker_left_out_of_workers_gets_nothing_and_a_change_frees_the_runs(cluster_factory):
    c = cluster_factory([{"devices": [0], "jobs": 0}])
    eid = c.experiment("nowhere", controls={"run_on": {"nobody": None}})
    c.submit(eid, "r", 0.1, gpus=1)
    stays(lambda: c.job(eid, "r")["status"] == "pending", 1.0, "the run to wait for a matching worker")
    assert c.patch(f"/api/experiments/{eid}/controls", {"run_on": None}) == {}
    c.wait_statuses(eid, {"done": 1})


def test_an_exclusive_run_shares_its_gpu_with_no_one(cluster_factory):
    c = cluster_factory([{"devices": [0], "jobs": 0}])
    other = c.experiment("other")
    timing = c.experiment("timing", controls={"exclusive": True})
    c.submit(other, "before", 1.0, gpus=1)
    wait_until(lambda: c.spans(other), 10, "the first run to start")
    c.submit_many(timing, ["t0", "t1"], 0.5, gpus=1)
    c.submit_many(other, ["a", "b"], 0.5, gpus=1)
    c.wait_statuses(timing, {"done": 2})
    c.wait_statuses(other, {"done": 3})
    spans = c.spans()
    for t in [s for s in spans if s.experiment == timing]:
        overlapping = [s.run for s in spans if s is not t and s.start < t.stop and t.start < s.stop]
        assert overlapping == [], f"{t.run} shared its GPU with {overlapping}"


def test_a_higher_priority_exclusive_run_holds_its_gpu_back_from_lower_priority_ones(cluster_factory):
    c = cluster_factory([{"devices": [0], "jobs": 0}])
    other = c.experiment("busy")
    timing = c.experiment("urgent", controls={"exclusive": True})
    c.submit(other, "first", 1.0, gpus=1)
    wait_until(lambda: c.spans(other), 10, "the first run to start")
    c.submit(timing, "t", 0.3, gpus=1, priority=5)
    c.submit_many(other, ["late0", "late1"], 0.3, gpus=1)
    c.wait_statuses(other, {"done": 3})
    by_run = {s.run: s for s in c.spans()}
    assert by_run["late0"].start >= by_run["t"].stop and by_run["late1"].start >= by_run["t"].stop


def test_an_exclusive_run_of_equal_priority_lets_other_runs_keep_the_gpu_busy(cluster_factory):
    c = cluster_factory([{"devices": [0], "jobs": 0}])
    other = c.experiment("steady")
    timing = c.experiment("patient", controls={"exclusive": True})
    c.submit(other, "first", 30, gpus=1)  # long, so it is still running under any load; cancelled below
    wait_until(lambda: c.spans(other), 20, "the first run to start")
    c.submit(timing, "t", 0.2, gpus=1)
    c.submit(other, "joins", 0.2, gpus=1)
    wait_until(lambda: "joins" in {s.run for s in c.spans(other)}, 20, "a later run to share the GPU")
    assert c.job(timing, "t")["status"] == "pending"
    c.cancel(other, "first")
    c.wait_statuses(timing, {"done": 1}, timeout=60)
    first, joins, t = (next(s for s in c.spans() if s.run == r) for r in ("first", "joins", "t"))
    assert t.start >= max(first.stop, joins.stop)


def test_the_controls_api_and_cli_change_where_runs_start(cluster_factory, capsys):
    from mlsweep.cli import main

    c = cluster_factory([{"devices": [0], "jobs": 0}])
    (wid,) = c.worker_ids
    eid = c.experiment("edit")
    conn = ["--manager", c.url, "--token", TOKEN, "--campaign", "test"]

    def controls(*flags):
        main(["controls", eid, *flags, *conn])
        return capsys.readouterr().out

    out = controls("--on", f"{wid}=0", "--gpu-type", "5090", "--exclusive")
    assert "runs start only on" in out and "EXCLUSIVE" in out
    assert c.get(f"/api/experiments/{eid}/controls") == {
        "run_on": {wid: [0]}, "gpu_type": "5090", "exclusive": True}
    controls("--on", "off", "--gpu-type", "off", "--no-exclusive")
    assert c.get(f"/api/experiments/{eid}/controls") == {}
    assert c.status_code("PATCH", f"/api/experiments/{eid}/controls", {"run_on": []}) == 400
    assert c.status_code("PATCH", f"/api/experiments/{eid}/controls", {"exclusive": "yes"}) == 400
    assert c.status_code("POST", "/api/experiments", {"campaign": "test", "experiment_id": "bad_" + eid,
                                                      "controls": {"run_on": {"w": [-1]}}}) == 400
