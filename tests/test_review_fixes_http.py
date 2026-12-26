"""Regressions for the 2026-12 review findings in the manager's HTTP layer.

Covers zip exports (temp location and size cap), NaN, Infinity and bool in
number fields, non-object WebSocket commands, and 500s that leaked exception text.
"""

import asyncio
import json
import os
import stat
import time
import zipfile

import aiosqlite
from aiohttp.test_utils import TestClient, TestServer

import mlsweep._manager_http as http
from mlsweep._manager_db import DbWriter, create_experiment, init_db, insert_job
from mlsweep._manager_state import ManagerState

TOKEN = "t"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _with_client(tmp_path, fn, **app_kwargs):
    async def run():
        db = await aiosqlite.connect(":memory:")
        writer = DbWriter(db)
        writer_task = asyncio.create_task(writer.run())
        try:
            await init_db(db)
            await create_experiment(db, experiment_id="e1", name="e1", campaign="test")
            await insert_job(db, run_id="r1", experiment_id="e1", command=["x"])
            state = ManagerState(token=TOKEN)
            state.db_writer = writer
            app = http.create_app(db, state, TOKEN, mlsweep_dir=tmp_path / "m", **app_kwargs)
            async with TestClient(TestServer(app)) as client:
                await fn(client)
        finally:
            writer_task.cancel()
            await db.close()
    asyncio.run(run())


def _artifacts(tmp_path, size):
    d = tmp_path / "m" / "experiments" / "e1" / "r1" / "artifacts"
    d.mkdir(parents=True)
    (d / "weights.bin").write_bytes(os.urandom(size))


# ── Zip exports ─────────────────────────────────────────────────────────────


def test_a_zip_export_is_built_under_the_mlsweep_dir(tmp_path):
    _artifacts(tmp_path, 1000)

    async def check(client):
        r = await client.get("/api/experiments/e1/jobs/r1/artifacts.zip", headers=AUTH)
        assert r.status == 200
        body = await r.read()
        tmp = tmp_path / "m" / "tmp"
        assert stat.S_IMODE(tmp.stat().st_mode) == 0o700
        [built] = list(tmp.glob("export-*.zip"))
        assert built.read_bytes() == body
        assert zipfile.ZipFile(built).namelist() == ["weights.bin"]

    _with_client(tmp_path, check)


def test_a_zip_export_over_the_cap_is_refused_and_removed(tmp_path):
    _artifacts(tmp_path, 200_000)

    async def check(client):
        r = await client.get("/api/experiments/e1/jobs/r1/artifacts.zip", headers=AUTH)
        assert r.status == 413
        assert "MLSWEEP_EXPORT_MAX_GB" in (await r.json())["error"]
        assert list((tmp_path / "m" / "tmp").iterdir()) == []

    _with_client(tmp_path, check, export_max_bytes=50_000)


def test_the_startup_sweep_removes_only_old_export_zips(tmp_path):
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    for name in ("export-old.zip", "export-new.zip", "keep.zip"):
        (tmp / name).write_bytes(b"x")
    os.utime(tmp / "export-old.zip", (1, 1))
    os.utime(tmp / "keep.zip", (1, 1))
    assert http._sweep_export_tmp(tmp_path, now=time.time()) == 1
    assert sorted(p.name for p in tmp.iterdir()) == ["export-new.zip", "keep.zip"]
    assert http._sweep_export_tmp(tmp_path / "missing") == 0


# ── Number fields ───────────────────────────────────────────────────────────


def test_non_finite_numbers_and_bools_are_refused(tmp_path):
    async def put(client, path, text):
        r = await client.put(path, data=text, headers={**AUTH, "Content-Type": "application/json"})
        return r.status

    async def check(client):
        for value in ("NaN", "Infinity", "-Infinity", "1e999"):
            assert await put(client, "/api/jobs/r1/priority",
                             f'{{"priority": {value}, "experiment_id": "e1"}}') == 400, value
            assert await put(client, "/api/jobs/r1/status",
                             f'{{"status": "done", "experiment_id": "e1", "exit_code": {value}}}') == 400
            r = await client.patch("/api/experiments/e1/jobs/r1", data=f'{{"priority": {value}}}',
                                   headers={**AUTH, "Content-Type": "application/json"})
            assert r.status == 400
        assert await put(client, "/api/experiments/e1/max_concurrent", json.dumps({"max_concurrent": True})) == 400
        r = await client.patch("/api/workers/w0/concurrency", json={"max_jobs_per_gpu": True}, headers=AUTH)
        assert r.status == 400
        # Finite numbers still work.
        assert await put(client, "/api/jobs/r1/priority", '{"priority": 2.5, "experiment_id": "e1"}') == 200
        assert await put(client, "/api/experiments/e1/max_concurrent", '{"max_concurrent": 3}') == 200

    _with_client(tmp_path, check)


# ── Event WebSocket ─────────────────────────────────────────────────────────


def test_a_websocket_command_that_is_not_an_object_gets_an_error(tmp_path):
    async def check(client):
        async with client.ws_connect("/ws/experiments/e1", headers=AUTH) as ws:
            for text in ("[]", "1", '"ping"', "null"):
                await ws.send_str(text)
                reply = await asyncio.wait_for(ws.receive_json(), 5)
                assert "error" in reply
            await ws.send_str('{"type": "ping"}')
            assert await asyncio.wait_for(ws.receive_json(), 5) == {"type": "pong"}

    _with_client(tmp_path, check)


# ── 500s ────────────────────────────────────────────────────────────────────


def test_an_unreadable_file_is_a_500_without_its_error_text(tmp_path):
    secret = tmp_path / "private-dir-name" / "gone.pt"
    st = os.stat(tmp_path)

    async def check():
        r = await http.inspect_file_response(secret, st)
        assert r.status == 500
        assert json.loads(r.text) == {"error": "internal error; see the manager's log"}

    asyncio.run(check())
