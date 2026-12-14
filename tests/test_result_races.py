"""How a run's result is recorded.

A result is handled off the worker's read loop, so it can overlap a copy of
itself (re-sent in a hello after a reconnect).  Recording it never waits on
files: the result says how much log and metrics the run sent, and the manager
asks for a replay if its copy is short, then records the job.
"""

import asyncio

import aiosqlite

from mlsweep import _manager_workers as mw
from mlsweep._manager_db import (
    DbWriter,
    create_experiment,
    dispatch_job,
    get_job,
    init_db,
    insert_job,
    upsert_worker,
)
from mlsweep._manager_state import InFlightRun, ManagerState, WorkerConn
from mlsweep._shared import MsgCleanup, MsgLog, MsgMetric, MsgReplay, MsgResult, decode


def _result(**kw):
    return MsgResult(run_id="run1", experiment="exp1", success=True, elapsed=1.0, exit_code=0, attempt=1, **kw)


def _sent(wc):
    out = []
    while not wc.send_queue.empty():
        out.append(decode(wc.send_queue.get_nowait()[4:]))
    return out


def _race(tmp_path, deliver, *, wait=5.0):
    """Run exp1/run1 on worker w0, then call ``deliver(db, state, wc)``.

    Returns ``(job, messages sent to w0)``."""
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
            state.result_stream_wait = wait
            wc = WorkerConn(worker_id="w0", host="localhost", port=0, scratch_dir=str(tmp_path))
            wc.status = "connected"
            state.workers = {"w0": wc}
            state.runs[("exp1", "run1")] = InFlightRun.from_job(job, "w0", nodes={"w0": [0]})
            await deliver(db, state, wc)
            return await get_job(db, "run1", "exp1"), _sent(wc)
        finally:
            writer_task.cancel()
            await db.close()

    return asyncio.run(body())


def test_a_result_handled_twice_at_once_is_recorded_once(tmp_path):
    finished: list[int] = []

    async def twice(db, state, wc):
        await asyncio.gather(mw._handle_result(db, state, wc, _result()),
                             mw._handle_result(db, state, wc, _result()))
        async with db.execute("SELECT COUNT(*) FROM run_events WHERE action = 'finished'") as cur:
            finished.append((await cur.fetchone())[0])

    job, sent = _race(tmp_path, twice)
    assert job.status == "done" and finished == [1]
    assert job.outputs_status == "pending"  # the worker pushes them after its result
    # Acknowledged (the copy too, harmlessly), never "delete your outputs": they
    # have not been pushed yet.
    acks = [m.final for m in sent if isinstance(m, MsgCleanup)]
    assert acks and set(acks) == {False}


def test_a_result_ahead_of_the_stream_asks_for_a_replay_and_waits(tmp_path):
    """A result that says the run sent more than the manager has: replay, then record."""
    async def result_then_replay(db, state, wc):
        task = asyncio.create_task(mw._handle_result(db, state, wc, _result(log_seq=9, metric_seq=1)))
        await asyncio.sleep(0.3)
        assert any(isinstance(m, MsgReplay) for m in _sent(wc))
        assert not task.done()
        # The replay comes in on the read loop while the result waits.
        await mw._handle_log(db, state, wc, MsgLog(run_id="run1", seq=9, data="all done\n", start=0,
                                                   experiment="exp1", attempt=1))
        await mw._handle_metric(db, state, wc, MsgMetric(run_id="run1", step=1, data={"loss": 1.0},
                                                         experiment="exp1", attempt=1, seq=1))
        await task

    job, _ = _race(tmp_path, result_then_replay)
    assert (job.status, job.reason) == ("done", None)


def test_a_result_whose_stream_never_catches_up_is_recorded_with_why(tmp_path):
    async def result_only(db, state, wc):
        await mw._handle_result(db, state, wc, _result(log_seq=100, metric_seq=3))

    job, sent = _race(tmp_path, result_only, wait=0.3)
    assert job.status == "done"
    assert "0 of 100 bytes of its log" in job.reason and "0 of 3 metric" in job.reason
    assert [m.final for m in sent if isinstance(m, MsgCleanup)] == [False]


def test_numbered_metrics_drop_duplicates_and_ask_once_for_a_gap(tmp_path):
    async def metrics(db, state, wc):
        def m(seq):
            return MsgMetric(run_id="run1", step=seq, data={"x": seq}, experiment="exp1", attempt=1, seq=seq)
        for seq in (1, 2, 2, 4, 5):
            await mw._handle_metric(db, state, wc, m(seq))
        run = state.runs[("exp1", "run1")]
        assert run.metric_seq == 2  # the duplicate and everything past the gap dropped
        assert [type(x) for x in _sent(wc)] == [MsgReplay]  # one replay for the gap
        for seq in (1, 2, 3, 4, 5):  # the replay
            await mw._handle_metric(db, state, wc, m(seq))
        assert run.metric_seq == 5

    _race(tmp_path, metrics)


def test_overlapping_writes_of_a_run_take_turns(tmp_path):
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
