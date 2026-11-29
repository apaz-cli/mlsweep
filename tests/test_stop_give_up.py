"""A stopped run whose result never comes is ended without it.

``stop_runs_locked`` asks the worker to stop a run (pruned, or past
MAX_RUNTIME) and leaves it in flight until the result arrives.  If no result
comes (a worker that ignores the SIGKILL deadline, a process that will not
die), ``enforce_controls_locked`` gives up on it.  If the worker is lost
first, the run is not requeued: it ends as what it was stopped for.
"""

import asyncio
import time

import aiosqlite

from mlsweep import _manager_workers as mw
from mlsweep._manager_db import (
    DbWriter,
    create_experiment,
    dispatch_job,
    get_experiment,
    get_job,
    get_metrics_for_run,
    init_db,
    insert_job,
    insert_metric,
    list_run_events,
    mark_job_running,
    upsert_worker,
)
from mlsweep._manager_state import InFlightRun, ManagerState, Pin, WorkerConn
from mlsweep._shared import MsgCancel, MsgResult, decode

KEY = ("exp1", "run1")


class Manager:
    """A manager's state with run1 of exp1 running on GPU 0 of w0, and a subscriber to exp1."""

    async def __aenter__(self):
        self.db = await aiosqlite.connect(self.path)
        await init_db(self.db)
        self.writer = DbWriter(self.db)
        self._writer_task = asyncio.create_task(self.writer.run())
        await upsert_worker(self.db, worker_id="w0", host="localhost", remote_dir=str(self.tmp))
        await create_experiment(self.db, experiment_id="exp1", name="exp1", campaign="test")
        await insert_job(self.db, run_id="run1", experiment_id="exp1", command=["true"])
        await dispatch_job(self.db, "run1", "exp1", "w0", [0])
        await mark_job_running(self.db, "run1", "exp1")
        job = await get_job(self.db, "run1", "exp1")
        await insert_metric(self.db, job.job_key, job.attempt, 1, {"loss": 2.0})

        self.state = ManagerState(output_dir=str(self.tmp / "out"))
        self.state.db_writer = self.writer
        self.wc = WorkerConn(worker_id="w0", host="localhost", port=0, scratch_dir=str(self.tmp / "scratch"),
                             gpus=[0], status="connected")
        self.state.workers = {"w0": self.wc}
        self.state.runs[KEY] = InFlightRun.from_job(job, "w0", nodes={"w0": [0]})
        self.state.pins[KEY] = Pin(worker_id="w0", gpus=[0])
        self.events: asyncio.Queue = asyncio.Queue()
        self.state.add_subscriber("exp1", self.events)
        return self

    def __init__(self, tmp):
        self.tmp = tmp
        self.path = tmp / "manager.db"

    async def __aexit__(self, *exc):
        self._writer_task.cancel()
        await self.db.close()

    def sent(self):
        out = []
        while not self.wc.send_queue.empty():
            frame = self.wc.send_queue.get_nowait()
            out.append(decode(frame[4:]))
        return out

    def broadcasts(self):
        out = []
        while not self.events.empty():
            out.append(self.events.get_nowait())
        return out

    async def job(self):
        return await get_job(self.db, "run1", "exp1")


def _run(coro_fn, tmp_path):
    async def body():
        async with Manager(tmp_path) as m:
            return await coro_fn(m)
    return asyncio.run(body())


def test_a_stop_asks_the_worker_and_keeps_the_run_in_flight(tmp_path):
    async def body(m):
        stopping = mw.stop_runs_locked(m.state, [KEY], "pruned", "pruned at step 10")
        assert [r.key for r in stopping] == [KEY]
        [cancel] = m.sent()
        assert isinstance(cancel, MsgCancel)
        assert (cancel.run_id, cancel.kill_after) == ("run1", mw.STOP_GRACE_SECONDS)
        # A second stop of the same run is left alone.
        assert mw.stop_runs_locked(m.state, [KEY], "failed", "timed out") == []
        assert m.sent() == []
        assert m.state.runs[KEY].ending == ("pruned", "pruned at step 10")
        # Within the grace period nothing is ended.
        await mw.enforce_controls_locked(m.db, m.state)
        assert KEY in m.state.runs
        assert (await m.job()).status == "running"
    _run(body, tmp_path)


def test_a_stopped_run_whose_result_never_comes_is_ended_without_it(tmp_path):
    async def body(m):
        mw.stop_runs_locked(m.state, [KEY], "pruned", "pruned at step 10")
        m.broadcasts()
        m.state.runs[KEY].ending_since = time.time() - mw._STOP_GIVE_UP_SECONDS - 1
        await mw.enforce_controls_locked(m.db, m.state)

        job = await m.job()
        assert (job.status, job.reason) == ("pruned", "pruned at step 10")
        assert KEY not in m.state.runs
        assert KEY not in m.state.pins
        assert m.state.occupancy(m.wc) == {0: 0}  # its GPU is free
        assert [r["loss"] for r in await get_metrics_for_run(m.db, "run1", "exp1")] == [2.0]
        [done] = [e for e in m.broadcasts() if e["type"] == "job_done"]
        assert (done["run_id"], done["status"], done["success"]) == ("run1", "pruned", False)
        finished = [e for e in await list_run_events(m.db, "exp1", "run1") if e["action"] == "finished"]
        assert len(finished) == 1 and "pruned without its result" in finished[0]["detail"]
        # The only job of exp1 has ended, so the experiment has too.
        assert (await get_experiment(m.db, "exp1")).status == "completed"
    _run(body, tmp_path)


def test_a_late_result_after_giving_up_is_only_acknowledged(tmp_path):
    async def body(m):
        mw.stop_runs_locked(m.state, [KEY], "failed", "timed out: ran longer than MAX_RUNTIME (1m)")
        m.state.runs[KEY].ending_since = time.time() - mw._STOP_GIVE_UP_SECONDS - 1
        await mw.enforce_controls_locked(m.db, m.state)
        attempt = (await m.job()).attempt
        m.sent()
        await mw._handle_result(m.db, m.state, m.wc, MsgResult(
            run_id="run1", experiment="exp1", success=True, elapsed=99.0, exit_code=0, attempt=attempt))
        job = await m.job()
        assert (job.status, job.reason) == ("failed", "timed out: ran longer than MAX_RUNTIME (1m)")
        assert job.elapsed != 99.0
    _run(body, tmp_path)


def test_a_run_whose_worker_is_lost_while_stopping_ends_as_stopped(tmp_path):
    async def body(m):
        mw.stop_runs_locked(m.state, [KEY], "pruned", "pruned at step 10")
        before = await m.job()
        await mw.requeue_runs_locked(m.db, m.state, [KEY], lost=True, why="worker w0 lost")
        job = await m.job()
        assert job.status == "pruned"  # not pending: a stopped run is not run again
        assert job.retry_count == before.retry_count  # and no retry is spent on it
        assert KEY not in m.state.runs
    _run(body, tmp_path)
