"""A remote worker declared dead is relaunched until it comes back.

A host that rebooted for longer than the reconnect attempts last used to stay
out of the pool until someone relaunched its worker by hand.
"""

import asyncio

import aiosqlite

import mlsweep._manager_workers as mw
from mlsweep._manager_db import DbWriter, init_db, upsert_worker
from mlsweep._manager_state import ManagerState, WorkerConn


def _with_manager(tmp_path, body, hosts=("gpu1",)):
    """Run ``body(db, state)`` with a dead ``HOST:7890`` worker for each of *hosts*."""
    async def run():
        db = await aiosqlite.connect(tmp_path / "manager.db")
        await init_db(db)
        writer = DbWriter(db)
        writer_task = asyncio.create_task(writer.run())
        try:
            state = ManagerState()
            state.db_writer = writer
            for h in hosts:
                await upsert_worker(db, worker_id=f"{h}:7890", host=h, remote_dir="/p", port=7890, status="dead")
            return await body(db, state)
        finally:
            writer_task.cancel()
            await db.close()
    return asyncio.run(run())


class _Refuse:
    """A launch that fails at once, noting the hosts it was asked for."""

    def __init__(self):
        self.hosts = []

    async def __call__(self, *, host, **kw):
        self.hosts.append(host)
        raise ConnectionError("no route to host")


async def _settle(state):
    """Let the launches just started finish failing."""
    while state.launching - {"launching:7890"}:
        await asyncio.sleep(0.001)


def test_a_dead_worker_is_retried_with_backoff_for_as_long_as_it_is_dead(tmp_path):
    launch = _Refuse()

    async def body(db, state):
        waits, tried = {}, []
        for now in range(0, 4001, 5):
            if await mw.revive_dead_workers(db, state, waits, float(now), launch):
                tried.append(now)
            await _settle(state)
        return tried

    tried = _with_manager(tmp_path, body)
    assert tried == [60, 180, 420, 900, 1500, 2100, 2700, 3300, 3900]
    assert len(launch.hosts) == len(tried)


def test_a_worker_that_came_back_starts_over(tmp_path):
    launch = _Refuse()

    async def body(db, state):
        waits = {}
        await mw.revive_dead_workers(db, state, waits, 0.0)
        assert await mw.revive_dead_workers(db, state, waits, 60.0, launch) == ["gpu1:7890"]
        await _settle(state)
        await state.db_writer.update_worker_status("gpu1:7890", "connected")
        assert await mw.revive_dead_workers(db, state, waits, 1000.0) == []
        return waits

    assert _with_manager(tmp_path, body) == {}


def test_workers_that_should_stay_down_are_left_alone(tmp_path):
    launch = _Refuse()

    async def body(db, state):
        state.retired.add("removed:7890")
        state.outdated.add("old:7890")
        state.launching.add("launching:7890")
        state.workers["twin:1234"] = WorkerConn(worker_id="twin:1234", host="twin", port=1234, status="connected")
        waits = {}
        await mw.revive_dead_workers(db, state, waits, 0.0)
        started = await mw.revive_dead_workers(db, state, waits, 60.0, launch)
        await _settle(state)
        return started

    hosts = ("removed", "old", "launching", "twin", "localhost", "gpu1")
    assert _with_manager(tmp_path, body, hosts) == ["gpu1:7890"]
    assert launch.hosts == ["gpu1"]


def test_a_worker_down_at_manager_start_comes_back_with_its_settings(tmp_path):
    """Its first launch failed, so there is no connection to take jobs per GPU from."""
    async def body(db, state):
        state.launching.add("gpu1:7890")
        assert await mw.connect_single_worker(
            db, state, host="gpu1", remote_dir="/p", worker_id="gpu1:7890", port=7890,
            password="pw", max_jobs_per_gpu=3, launch=_Refuse()) is None
        record = await mw.get_worker(db, "gpu1:7890", include_removed=True)
        return record.status, mw._relaunch_args(state, record)

    status, args = _with_manager(tmp_path, body)
    assert status == "dead"
    assert (args["password"], args["max_jobs_per_gpu"]) == ("pw", 3)
