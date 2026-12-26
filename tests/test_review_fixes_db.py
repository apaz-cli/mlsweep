"""Regression tests for the 2026-12-25 review fixes in the manager's database and state code."""

from __future__ import annotations

import asyncio
import json
import sys

import aiosqlite
import pytest

from mlsweep import _manager_workers as mw
from mlsweep._manager_controls import PruneTracker
from mlsweep._manager_db import (
    DbWriter,
    apply_result_rules,
    cancel_jobs,
    create_experiment,
    dispatch_job,
    end_jobs,
    finish_job,
    get_capture_events_at,
    get_experiment,
    get_job,
    init_db,
    insert_job,
    insert_job_nodes,
    insert_metric,
    list_job_nodes,
    move_jobs,
    pack_metrics,
    requeue_jobs,
    update_experiment_status,
    update_job_status,
    upsert_worker,
)
from mlsweep._manager_optimizer import _bayes_module, advance_optimizer_locked
from mlsweep._manager_state import ManagerState

_PRUNE = {"metric": "loss", "goal": "minimize", "strategy": "median", "min_steps": 1, "every": 1,
          "n_warmup": 1}


def _with_db(tmp_path, body):
    async def run():
        db = await aiosqlite.connect(tmp_path / "manager.db")
        await init_db(db)
        for wid in ("w0", "w1"):
            await upsert_worker(db, worker_id=wid, host="localhost", remote_dir=str(tmp_path))
        try:
            return await body(db)
        finally:
            await db.close()
    return asyncio.run(run())


async def _two_node_job(db, run_id="r1", eid="e1"):
    if await get_experiment(db, eid) is None:
        await create_experiment(db, experiment_id=eid, name=eid, campaign="test")
    await insert_job(db, run_id=run_id, experiment_id=eid, command=["true"], nodes_per_run=2)
    await dispatch_job(db, run_id, eid, "w0", [0])
    await insert_job_nodes(db, run_id, eid, [(0, "w0", [0]), (1, "w1", [0])])


# ── 1. Node rows of finished runs survive a cancel, requeue or end ──────────


def test_finished_multinode_run_keeps_its_node_rows(tmp_path):
    async def body(db):
        await _two_node_job(db)
        await finish_job(db, "r1", "e1", success=True, exit_code=0, elapsed=1.0)
        keys = [("e1", "r1")]
        assert await cancel_jobs(db, keys) == []
        assert await requeue_jobs(db, keys, spend_retry=True) == ([], [])
        assert await requeue_jobs(db, keys, spend_retry=False) == ([], [])
        assert await end_jobs(db, keys, "pruned", "x") == []
        return await list_job_nodes(db, "r1", "e1")
    assert len(_with_db(tmp_path, body)) == 2


def test_cancelling_an_active_multinode_run_drops_only_its_node_rows(tmp_path):
    async def body(db):
        await _two_node_job(db, "active")
        await _two_node_job(db, "done")
        await finish_job(db, "done", "e1", success=True, exit_code=0, elapsed=1.0)
        cancelled = await cancel_jobs(db, [("e1", "active"), ("e1", "done")])
        return ([j.run_id for j in cancelled], await list_job_nodes(db, "active", "e1"),
                await list_job_nodes(db, "done", "e1"))
    cancelled, active, done = _with_db(tmp_path, body)
    assert cancelled == ["active"] and active == [] and len(done) == 2


# ── 2. Purge, move and delete reset the prune tracker and metric caches ─────


def test_purge_move_and_delete_forget_in_memory_run_state(tmp_path):
    async def body(db):
        writer = DbWriter(db)
        task = asyncio.create_task(writer.run())
        state = ManagerState()
        writer.on_runs_removed = state.forget_runs
        try:
            for eid in ("e1", "e2"):
                await create_experiment(db, experiment_id=eid, name=eid, campaign="test")
            await insert_job(db, run_id="r1", experiment_id="e1", command=["true"], status="done")
            await insert_job(db, run_id="r2", experiment_id="e1", command=["true"], status="done")
            results = {}
            for what, call in (
                ("purge", lambda: writer.purge_jobs("e1", ["r1"])),
                ("move", lambda: writer.move_jobs("e1", "e2", ["r2"])),
                ("delete", lambda: writer.delete_experiment("e2")),
            ):
                old = {eid: PruneTracker(dict(_PRUNE), loaded=True) for eid in ("e1", "e2")}
                for t in old.values():
                    t.observe("r1", 1, 5, 1.0)
                state.prune = dict(old)
                state.run_values = {("e1", 1, 1, "loss", "minimize"): 1.0,
                                    ("e2", 2, 1, "loss", "minimize"): 2.0}
                generation = state.runs_generation
                await call()
                results[what] = (
                    {eid: (state.prune[eid] is not old[eid], state.prune[eid].loaded, state.prune[eid].runs)
                     for eid in ("e1", "e2")},
                    sorted(k[0] for k in state.run_values),
                    state.runs_generation > generation,
                )
            return results
        finally:
            task.cancel()

    r = _with_db(tmp_path, body)
    fresh = (True, False, {})  # a new tracker, not loaded, that knows no runs
    assert r["purge"][0]["e1"] == fresh and r["purge"][0]["e2"][0] is False
    assert r["purge"][1:] == (["e2"], True)
    assert r["move"][0] == {"e1": fresh, "e2": fresh} and r["move"][1:] == ([], True)
    assert r["delete"][0]["e2"] == fresh and r["delete"][0]["e1"][0] is False
    assert r["delete"][1:] == (["e1"], True)


def test_a_finished_run_read_back_and_its_buffered_values_are_one_attempt():
    t = PruneTracker(dict(_PRUNE, min_steps=10, every=10), loaded=True)
    t.observe("r", -1, 5, 1.0, judge=False)  # stored, before the read
    t.observe("r", 1, 10, 3.0)  # buffered while it still ran
    assert t.values[10]["r"] == 1.0  # its best so far, not only the buffered value


# ── 3. Moving pending runs into a completed experiment reopens it ───────────


def test_moving_pending_runs_reopens_a_completed_target(tmp_path):
    async def body(db):
        for eid in ("src", "dst", "dst2"):
            await create_experiment(db, experiment_id=eid, name=eid, campaign="test")
        await update_experiment_status(db, "dst", "completed")
        await update_experiment_status(db, "dst2", "completed")
        await insert_job(db, run_id="p", experiment_id="src", command=["true"])
        await insert_job(db, run_id="d", experiment_id="src", command=["true"], status="done")
        assert await move_jobs(db, "src", "dst", ["p"]) == ["p"]
        assert await move_jobs(db, "src", "dst2", ["d"]) == ["d"]
        return (await get_experiment(db, "dst")).status, (await get_experiment(db, "dst2")).status
    assert _with_db(tmp_path, body) == ("running", "completed")


# ── 4. Every end of a run gets a finish time ────────────────────────────────


def test_xfailed_runs_and_status_updates_get_a_finish_time(tmp_path):
    async def body(db):
        await create_experiment(db, experiment_id="e", name="e", campaign="test",
                                singular_dims=["s"])
        await insert_job(db, run_id="a", experiment_id="e", command=["x"], combo={"lr": 1, "s": 1})
        await insert_job(db, run_id="b", experiment_id="e", command=["x"], combo={"lr": 1, "s": 2},
                         status="failed")
        await dispatch_job(db, "a", "e", "w0", [0])
        await finish_job(db, "a", "e", success=True, exit_code=0, elapsed=1.0)
        xfailed = await apply_result_rules(db, "e", "a", True)
        b = await get_job(db, "b", "e")
        await insert_job(db, run_id="c", experiment_id="e", command=["x"])
        c = await update_job_status(db, "c", "e", "failed")
        await insert_job(db, run_id="d", experiment_id="e", command=["x"])
        d = await update_job_status(db, "d", "e", "pending")
        return xfailed, b, c, d
    xfailed, b, c, d = _with_db(tmp_path, body)
    assert xfailed == ["b"] and b.status == "xfailed" and b.finish_time is not None
    assert c.finish_time is not None and d.finish_time is None


# ── 5. Slow reads of the optimizer and pruning run without the lock ─────────


def test_prune_tracker_reads_stored_metrics_in_the_background(tmp_path):
    async def body(db):
        await create_experiment(db, experiment_id="e", name="e", campaign="test")
        job = await insert_job(db, run_id="r", experiment_id="e", command=["x"], status="done")
        await insert_metric(db, job.job_key, 0, 1, {"loss": 2.0})
        await pack_metrics(db, job.job_key, 0)
        state = ManagerState()
        tracker = PruneTracker(dict(_PRUNE))
        state.prune["e"] = tracker
        first = await mw._load_prune_tracker_locked(db, state, "e", tracker)
        assert first == [] and not tracker.loaded and tracker._reading is not None
        await tracker._reading
        assert state.schedule_event.is_set() and tracker.stored is not None
        await mw._load_prune_tracker_locked(db, state, "e", tracker)
        return tracker
    tracker = _with_db(tmp_path, body)
    assert tracker.loaded and tracker.stored is None and tracker.values[1]["r"] == 2.0


def test_optimizer_reads_uncached_values_in_the_background(tmp_path):
    spec = {"metric": "loss", "goal": "minimize"}

    async def body(db):
        exp = await create_experiment(db, experiment_id="e", name="e", campaign="test", optimize=spec)
        out = {}
        for rid in ("a", "b"):
            job = await insert_job(db, run_id=rid, experiment_id="e", command=["x"], status="done",
                                   combo={"x": rid})
            await insert_metric(db, job.job_key, 0, 1, {"loss": 1.5 if rid == "a" else 0.5})
        state = ManagerState()
        # The bayes module is never touched while values are uncached.
        await advance_optimizer_locked(db, state, exp, bayes=object())
        task = state.optimizer_reads["e"]
        state.forget_runs({"e"})  # a purge while the read runs: its values are dropped
        await task
        out["after_forget"] = dict(state.run_values)
        await advance_optimizer_locked(db, state, exp, bayes=object())
        await state.optimizer_reads["e"]
        out["values"] = sorted(state.run_values.values())
        out["scheduled"] = state.schedule_event.is_set()
        return out
    out = _with_db(tmp_path, body)
    assert out["after_forget"] == {} and out["values"] == [0.5, 1.5] and out["scheduled"]


def test_bayes_import_runs_in_a_thread_and_asks_for_a_pass():
    pytest.importorskip("optuna")

    async def body():
        state = ManagerState()
        first = _bayes_module(state)
        if "mlsweep._bayes" not in sys.modules or first is None:
            assert state.bayes_import is not None
            await state.bayes_import
            assert state.schedule_event.is_set()
        return _bayes_module(state)
    assert asyncio.run(body()) is sys.modules["mlsweep._bayes"]


# ── 6. Capture events by many (session, seq) pairs ──────────────────────────


def test_capture_events_at_takes_more_than_a_thousand_pairs(tmp_path):
    async def body(db):
        await db.execute("INSERT INTO capture_sessions (session_id, agent) VALUES ('s', 'a')")
        await db.executemany("INSERT INTO capture_events (session_id, seq, data) VALUES ('s', ?, ?)",
                             [(i, json.dumps({"i": i})) for i in range(1200)])
        await db.commit()
        return await get_capture_events_at(db, [("s", i) for i in range(1200)] + [("t", 1)])
    got = _with_db(tmp_path, body)
    assert len(got) == 1200 and got[("s", 1199)] == {"i": 1199}
