"""Reclaiming worker disk space.  Covers the scratch sweep, env cache pruning, and
the manager telling workers to delete the outputs of runs it gave up."""

import asyncio
import fcntl
import os
import time

import aiosqlite
from test_worker_cleanup import _worker

from mlsweep import _env, _scratch
from mlsweep._manager_db import (
    cancel_jobs,
    create_experiment,
    delete_experiment,
    dispatch_job,
    finish_job,
    init_db,
    insert_job,
    upsert_worker,
)
from mlsweep._manager_state import ManagerState, WorkerConn
from mlsweep._shared import MsgCleanup, MsgResult, decode

DAY = 86400.0
NOW = 1_800_000_000.0


def _run_dir(scratch, experiment, run_id, age=0.0, now=NOW):
    """A run's scratch dir as a worker leaves it, last written *age* seconds before *now*."""
    d = scratch / experiment / run_id
    (d / "artifacts").mkdir(parents=True)
    for name in ("training.log", "metrics.jsonl", "artifacts/model.pt"):
        (d / name).write_text("x")
    _age(d, age, now)
    return d


def _age(path, age, now=NOW):
    """Set the mtime of *path* and everything under it to *age* seconds before *now*."""
    t = now - age
    for root, dirs, files in os.walk(path):
        for name in dirs + files:
            os.utime(os.path.join(root, name), (t, t))
    os.utime(path, (t, t))


def _sweep(scratch, busy=()):
    def claim(key, discard_it):
        if key in busy:
            return False
        discard_it()
        return True
    removed = _scratch.sweep_runs(str(scratch), 7 * DAY, now=NOW, claim=claim)
    _scratch.empty_trash(str(scratch))
    return removed


def test_the_sweep_removes_only_old_run_dirs_no_run_holds(tmp_path):
    old = _run_dir(tmp_path, "e", "old", age=8 * DAY)
    fresh = _run_dir(tmp_path, "e", "fresh", age=DAY)
    held = _run_dir(tmp_path, "e", "held", age=8 * DAY)
    assert _sweep(tmp_path, busy={("e", "held")}) == [("e", "old")]
    assert not old.exists() and fresh.exists() and held.exists()
    assert os.listdir(tmp_path / _scratch.TRASH) == []


def test_a_recent_log_line_keeps_an_old_run_dir(tmp_path):
    d = _run_dir(tmp_path, "e", "r", age=8 * DAY)
    os.utime(d / "training.log", (NOW, NOW))
    assert _sweep(tmp_path) == []


def test_the_sweep_finds_nested_run_ids_and_skips_the_workers_own_dirs(tmp_path):
    nested = _run_dir(tmp_path, "e", "lr=1/bs=2", age=8 * DAY)
    own = tmp_path / ".objects" / "ab"
    own.mkdir(parents=True)
    (own / "training.log").write_text("not a run")
    _age(tmp_path / ".objects", 8 * DAY)
    assert _sweep(tmp_path) == [("e", "lr=1/bs=2")]
    assert not nested.exists() and own.exists()


def test_empty_dirs_go_except_in_experiments_with_runs_held(tmp_path):
    (tmp_path / "gone" / "lr=1").mkdir(parents=True)
    (tmp_path / "held" / "lr=1").mkdir(parents=True)
    _scratch.remove_empty_dirs(str(tmp_path), keep=lambda experiment: experiment == "held")
    assert not (tmp_path / "gone").exists()
    assert (tmp_path / "held" / "lr=1").exists()


def test_a_dead_workers_dir_goes_and_a_live_ones_stays(tmp_path):
    for port in (1, 2, 3):
        _run_dir(tmp_path / f".worker-{port}", "e", "r", age=8 * DAY)
        (tmp_path / f".worker-{port}" / ".worker.lock").write_text("")
    _run_dir(tmp_path / ".worker-3", "e", "new", age=0)
    _age(tmp_path / ".worker-1", 8 * DAY)
    _age(tmp_path / ".worker-2", 8 * DAY)
    with open(tmp_path / ".worker-2" / ".worker.lock", "a") as live:
        fcntl.flock(live, fcntl.LOCK_EX | fcntl.LOCK_NB)
        removed = _scratch.unclaimed_worker_dirs(str(tmp_path), 7 * DAY, now=NOW)
    assert removed == [str(tmp_path / ".worker-1")]
    assert (tmp_path / ".worker-2").exists() and (tmp_path / ".worker-3").exists()


def test_stale_partial_downloads_are_removed(tmp_path):
    (tmp_path / ".incoming-old.tmp").write_text("x")
    (tmp_path / ".incoming-new.tmp").write_text("x")
    (tmp_path / "ab").mkdir()
    os.utime(tmp_path / ".incoming-old.tmp", (NOW - 7200, NOW - 7200))
    os.utime(tmp_path / ".incoming-new.tmp", (NOW, NOW))
    _scratch.remove_stale_files(str(tmp_path), ".incoming-", 3600, now=NOW)
    assert sorted(os.listdir(tmp_path)) == [".incoming-new.tmp", "ab"]


def _env_dir(root, name, age, marker=True):
    d = root / name
    (d / "bin").mkdir(parents=True)
    if marker:
        (d / _env.MARKER).write_text("{}")
        os.utime(d / _env.MARKER, (NOW - age, NOW - age))
    return d


def test_prune_removes_unused_envs_and_dead_builds(tmp_path):
    old = _env_dir(tmp_path, "old", 31 * DAY)
    used = _env_dir(tmp_path, "used", DAY)
    dead = _env_dir(tmp_path, "dead", 0, marker=False)
    building = _env_dir(tmp_path, "building", 0, marker=False)
    with open(str(building) + ".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        removed = _env.prune(str(tmp_path), 30 * DAY, now=NOW)
    assert sorted(removed) == [str(dead), str(old)]
    assert used.exists() and building.exists()
    assert not any(n.startswith(".pruned-") for n in os.listdir(tmp_path))


def test_touch_keeps_an_env_in_use(tmp_path):
    d = _env_dir(tmp_path, "e", 31 * DAY)
    _env.touch(str(d))
    assert _env.prune(str(tmp_path), 30 * DAY, now=time.time()) == []


def test_a_worker_sweeps_its_scratch_dir_when_it_starts(tmp_path):
    scratch = tmp_path / "scratch"
    old = _run_dir(scratch, "e", "old", age=8 * DAY, now=time.time())
    fresh = _run_dir(scratch, "e", "fresh", age=0, now=time.time())
    (scratch / _scratch.TRASH / "left").mkdir(parents=True)
    envs = tmp_path / "envs"
    unused = _env_dir(envs, "unused", 0)
    os.utime(unused / _env.MARKER, (1, 1))
    env = {"MLSWEEP_SCRATCH_TTL": str(7 * DAY), "MLSWEEP_ENV_CACHE_TTL": str(30 * DAY),
           "MLSWEEP_ENV_CACHE": str(envs)}
    gen = _worker(tmp_path, scratch, env=env)
    next(gen)
    try:
        deadline = time.time() + 10
        while (old.exists() or unused.exists()) and time.time() < deadline:
            time.sleep(0.1)
        assert not old.exists() and not unused.exists()
        assert fresh.exists()
        assert os.listdir(scratch / _scratch.TRASH) == []
    finally:
        gen.close()


# ── The manager's side, final=True for outputs it gave up ────────────────────


def _cleanups(wc):
    sent = []
    while not wc.send_queue.empty():
        msg = decode(wc.send_queue.get_nowait()[4:])
        if isinstance(msg, MsgCleanup):
            sent.append(msg.final)
    return sent


def _late_result(tmp_path, settle):
    """The final flag of the cleanup a worker gets for a result that arrives after
    *settle(db, job)* took the run off it."""
    from mlsweep import _manager_workers as mw

    async def run():
        db = await aiosqlite.connect(tmp_path / "m.db")
        await init_db(db)
        state = ManagerState(output_dir=str(tmp_path / "out"))
        await create_experiment(db, experiment_id="e", name="e", campaign="c")
        await upsert_worker(db, worker_id="w0", host="localhost", remote_dir="/")
        await insert_job(db, run_id="r", experiment_id="e", command=["x"])
        job = await dispatch_job(db, "r", "e", "w0", [0])
        await settle(db, job)
        wc = WorkerConn(worker_id="w0", host="localhost", port=0, scratch_dir=str(tmp_path))
        await mw._handle_result(db, state, wc, MsgResult(
            run_id="r", experiment="e", attempt=job.attempt, success=True, elapsed=1.0, exit_code=0))
        await db.close()
        return _cleanups(wc)
    return asyncio.run(run())


def test_a_cancelled_runs_late_result_lets_the_worker_delete_its_outputs(tmp_path):
    async def cancel(db, job):
        await cancel_jobs(db, [("e", "r")])
    assert _late_result(tmp_path, cancel) == [True]


def test_a_deleted_runs_late_result_lets_the_worker_delete_its_outputs(tmp_path):
    async def delete(db, job):
        await delete_experiment(db, "e")
    assert _late_result(tmp_path, delete) == [True]


def test_a_redispatched_runs_old_result_lets_the_worker_delete_its_outputs(tmp_path):
    async def redispatch(db, job):
        await cancel_jobs(db, [("e", "r")])
        await db.execute("UPDATE jobs SET status = 'pending', attempt = attempt + 1")
        await db.commit()
    assert _late_result(tmp_path, redispatch) == [True]


def test_a_finished_runs_repeated_result_keeps_its_outputs(tmp_path):
    # Its outputs may be the ones that could not be copied; the sweep decides later.
    async def finish(db, job):
        await finish_job(db, "r", "e", success=False, exit_code=0, elapsed=1.0,
                         reason="its outputs could not be copied")
    assert _late_result(tmp_path, finish) == [False]
