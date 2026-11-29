"""/ws/experiments/{id}?since=T replays what happened since T, then streams live.

``mlsweep run watch`` connects with since=<now>, so a run that starts or ends
between its snapshot of the time and the subscription is still reported.
"""

import asyncio

import aiosqlite
from aiohttp import WSMsgType
from aiohttp.test_utils import TestClient, TestServer

import mlsweep._manager_http as http
from mlsweep._manager_db import create_experiment, init_db, insert_job, upsert_worker
from mlsweep._manager_state import ManagerState

TOKEN = "t"
AUTH = {"Authorization": f"Bearer {TOKEN}"}

# run_id: (status, start_time, finish_time, worker)
_JOBS = {
    "old": ("done", 100.0, 150.0, "w0"),         # all before T=200
    "crossing": ("failed", 150.0, 250.0, "w1"),  # started before T, ended after
    "new": ("done", 300.0, 400.0, "w0"),
    "early_new": ("done", 210.0, 260.0, "w1"),
    "live": ("running", 350.0, None, "w0"),
    "queued": ("pending", None, None, None),
}


async def _seed(db):
    for wid in ("w0", "w1"):
        await upsert_worker(db, worker_id=wid, host="localhost", remote_dir="/tmp")
    await create_experiment(db, experiment_id="e1", name="e1", campaign="test")
    await create_experiment(db, experiment_id="e2", name="e2", campaign="test")
    for rid, (status, start, finish, worker) in _JOBS.items():
        await insert_job(db, run_id=rid, experiment_id="e1", command=["x"])
        await db.execute(
            "UPDATE jobs SET status = ?, start_time = ?, finish_time = ?, worker_id = ?, elapsed = ?, "
            "exit_code = ? WHERE run_id = ? AND experiment_id = ?",
            (status, start, finish, worker, (finish - start) if finish else None,
             {"done": 0, "failed": 1}.get(status), rid, "e1"))
    # Another experiment's job in the window is not replayed.
    await insert_job(db, run_id="other", experiment_id="e2", command=["x"])
    await db.execute("UPDATE jobs SET status = 'done', start_time = 300, finish_time = 310 "
                     "WHERE run_id = 'other'")
    await db.commit()


def _with_client(fn):
    async def run():
        db = await aiosqlite.connect(":memory:")
        try:
            await init_db(db)
            await _seed(db)
            state = ManagerState(token=TOKEN)
            app = http.create_app(db, state, TOKEN, mlsweep_dir="/nonexistent")
            async with TestClient(TestServer(app)) as client:
                await fn(client, state)
        finally:
            await db.close()
    asyncio.run(run())


async def _receive(ws, n):
    return [await ws.receive_json(timeout=5) for _ in range(n)]


def test_since_replays_starts_then_ends_in_the_window_then_goes_live():
    async def body(client, state):
        ws = await client.ws_connect("/ws/experiments/e1?since=200", headers=AUTH)
        events = await _receive(ws, 5)
        assert [(e["type"], e["run_id"]) for e in events] == [
            ("job_started", "early_new"),
            ("job_started", "new"),
            ("job_started", "live"),
            ("job_done", "crossing"),
            ("job_done", "early_new"),
        ]  # "new" ends at 400, after "early_new" at 260
        more = await _receive(ws, 1)
        assert (more[0]["type"], more[0]["run_id"]) == ("job_done", "new")
        crossing = events[3]
        assert (crossing["success"], crossing["status"], crossing["exit_code"], crossing["elapsed"],
                crossing["worker_id"]) == (False, "failed", 1, 100.0, "w1")
        assert all(e["experiment_id"] == "e1" for e in events)

        # Then the live stream, after the replay.
        state.broadcast("e1", {"type": "metric", "run_id": "live", "step": 1, "data": {"loss": 1.0}})
        state.broadcast("e2", {"type": "metric", "run_id": "other", "step": 1, "data": {}})
        [live] = await _receive(ws, 1)
        assert (live["type"], live["run_id"]) == ("metric", "live")
        await ws.close()
    _with_client(body)


def test_without_since_nothing_is_replayed():
    async def body(client, state):
        ws = await client.ws_connect("/ws/experiments/e1", headers=AUTH)
        state.broadcast("e1", {"type": "experiment_done", "experiment_id": "e1"})
        [first] = await _receive(ws, 1)
        assert first["type"] == "experiment_done"
        await ws.close()
    _with_client(body)


def test_a_since_after_everything_replays_nothing():
    async def body(client, state):
        ws = await client.ws_connect("/ws/experiments/e1?since=1000", headers=AUTH)
        state.broadcast("e1", {"type": "experiment_done", "experiment_id": "e1"})
        [first] = await _receive(ws, 1)
        assert first["type"] == "experiment_done"
        await ws.close()
    _with_client(body)


def test_an_invalid_since_is_an_error_and_closes_the_stream():
    async def body(client, state):
        ws = await client.ws_connect("/ws/experiments/e1?since=yesterday", headers=AUTH)
        msg = await ws.receive_json(timeout=5)
        assert "invalid 'since'" in msg["error"]
        closed = await ws.receive(timeout=5)
        assert closed.type in (WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.CLOSING)
        for _ in range(100):  # the server finishes its close handshake, then unsubscribes
            if not state.subscribers.get("e1"):
                break
            await asyncio.sleep(0.02)
        assert not state.subscribers.get("e1")
    _with_client(body)
