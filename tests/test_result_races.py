"""A run's result and other syncs of that run must not overlap.

A result is handled off the worker's read loop, so it can overlap a copy of
itself (re-sent in a hello after a reconnect) or a mid-run sync of the same
run.  Each sync first deletes the run's metrics.jsonl and training.log in
the output dir, so overlapping syncs lose data, and a copy handled twice
stores the log tail twice.
"""

import asyncio

import aiosqlite

from mlsweep import _manager_workers as mw
from mlsweep._manager_db import (
    DbWriter,
    create_experiment,
    dispatch_job,
    get_job,
    get_logs_for_run,
    init_db,
    insert_job,
    upsert_worker,
)
from mlsweep._manager_state import InFlightRun, ManagerState, WorkerConn
from mlsweep._shared import MsgCleanup, MsgResult, MsgSyncReq, decode

_RESULT = MsgResult(run_id="run1", experiment="exp1", success=True, elapsed=1.0, exit_code=0)


def _sent(wc):
    out = []
    while not wc.send_queue.empty():
        out.append(decode(wc.send_queue.get_nowait()[4:]))
    return out


def _race(tmp_path, deliver):
    """Run exp1/run1 on localhost worker w0, whose scratch holds its log, then
    call ``deliver(db, state, wc)``.  Returns ``(stored log, messages sent to w0)``."""
    scratch = tmp_path / "scratch"
    run_dir = scratch / "exp1" / "run1"
    (run_dir / "artifacts").mkdir(parents=True)
    (run_dir / "training.log").write_text("line one\nline two\n")

    async def body():
        db = await aiosqlite.connect(tmp_path / "manager.db")
        await init_db(db)
        writer = DbWriter(db)
        writer_task = asyncio.create_task(writer.run())
        try:
            await upsert_worker(db, worker_id="w0", host="localhost", remote_dir=str(tmp_path))
            await create_experiment(db, experiment_id="exp1", name="exp1", campaign="test")
            await insert_job(db, run_id="run1", experiment_id="exp1", command=["true"])
            await dispatch_job(db, "run1", "exp1", "w0", [0])
            job = await get_job(db, "run1", "exp1")
            state = ManagerState(output_dir=str(tmp_path / "out"))
            state.db_writer = writer
            wc = WorkerConn(worker_id="w0", host="localhost", port=0, scratch_dir=str(scratch))
            state.workers = {"w0": wc}
            state.runs[("exp1", "run1")] = InFlightRun.from_job(job, "w0", nodes={"w0": [0]})
            await deliver(db, state, wc)
            return await get_logs_for_run(db, "run1", "exp1"), _sent(wc)
        finally:
            writer_task.cancel()
            await db.close()

    return asyncio.run(body())


def test_a_result_handled_twice_at_once_is_recorded_once(tmp_path):
    async def twice(db, state, wc):
        await asyncio.gather(mw._handle_result(db, state, wc, _RESULT),
                             mw._handle_result(db, state, wc, _RESULT))

    log, sent = _race(tmp_path, twice)
    assert log == "line one\nline two\n"
    assert [m.final for m in sent if isinstance(m, MsgCleanup)] == [True]


def test_a_mid_run_sync_overtaken_by_the_result_does_not_ack_it(tmp_path):
    """The worker takes any MsgCleanup for a run as its result's ack, so the
    sync's must not go out before the result is recorded."""
    async def sync_then_result(db, state, wc):
        await mw._handle_sync_req(db, state, wc, MsgSyncReq(run_id="run1", experiment="exp1"))
        await mw._handle_result(db, state, wc, _RESULT)
        await asyncio.sleep(0.1)  # let the sync task finish

    log, sent = _race(tmp_path, sync_then_result)
    assert log == "line one\nline two\n"
    assert [m.final for m in sent if isinstance(m, MsgCleanup)] == [True]


def test_overlapping_syncs_of_a_run_take_turns(tmp_path):
    held: list[str] = []

    async def overlap(db, state, wc):
        async def hold(name):
            async with state.sync_lock(("exp1", "run1")):
                held.append(f"{name} in")
                await asyncio.sleep(0.05)
                held.append(f"{name} out")

        await asyncio.gather(hold("a"), hold("b"))

    _race(tmp_path, overlap)
    assert held == ["a in", "a out", "b in", "b out"]
