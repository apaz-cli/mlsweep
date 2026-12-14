"""Workers push run outputs to the manager (mlsweep._outputs, POST /api/runs/outputs)."""

import asyncio
import json
import os
from pathlib import Path

import aiosqlite
import pytest
from aiohttp.test_utils import TestClient, TestServer

import mlsweep._manager_http as http
from mlsweep import _outputs, worker
from mlsweep._manager_code import object_gc_plan
from mlsweep._manager_db import (
    DbWriter,
    create_experiment,
    dispatch_job,
    finish_job,
    get_job,
    init_db,
    insert_job,
    insert_job_nodes,
    upsert_worker,
)
from mlsweep._manager_state import ManagerState

TOKEN = "t"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
CH = 8  # a tiny chunk size, so small files span several chunks


def _make_run(root: Path, files: dict[str, bytes]) -> Path:
    for rel, data in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return root


# ── mlsweep._outputs ─────────────────────────────────────────────────────────


def test_scan_chunks_files_and_reuses_hashes(tmp_path):
    run = _make_run(tmp_path / "run", {"training.log": b"hello world\n", "artifacts/a/b.bin": b"x" * 20,
                                        "workspace/code.py": b"not an output"})
    cache: _outputs.HashCache = {}
    files = {f.path: f for f in _outputs.scan(str(run), cache, chunk_bytes=CH)}
    assert sorted(files) == ["artifacts/a/b.bin", "training.log"]
    assert len(files["artifacts/a/b.bin"].chunks) == 3 and files["artifacts/a/b.bin"].size == 20
    # An unchanged file's hashes come from the cache: give its entry sentinel hashes.
    [key] = [k for k in cache if k[0] == "artifacts/a/b.bin"]
    cache[key] = ("f" * 64,) * 3
    (run / "training.log").write_bytes(b"hello world\nmore\n")
    again = {f.path: f for f in _outputs.scan(str(run), cache, chunk_bytes=CH)}
    assert again["artifacts/a/b.bin"].chunks == ("f" * 64,) * 3
    assert again["training.log"].chunks != files["training.log"].chunks  # the changed file was rehashed


def test_scan_keeps_inner_symlinks_and_skips_outer_ones(tmp_path):
    run = _make_run(tmp_path / "run", {"artifacts/ckpt/step10.pt": b"w"})
    os.symlink("ckpt/step10.pt", run / "artifacts" / "latest.pt")
    os.symlink("/etc/passwd", run / "artifacts" / "leak")
    notes = []
    files = {f.path: f for f in _outputs.scan(str(run), {}, note=notes.append)}
    assert files["artifacts/latest.pt"].link == "ckpt/step10.pt"
    assert "artifacts/leak" not in files and any("leak" in n for n in notes)


def test_scan_marks_files_over_the_limit_remote(tmp_path):
    run = _make_run(tmp_path / "run", {"artifacts/big": b"y" * 100, "artifacts/small": b"z"})
    files = {f.path: f for f in _outputs.scan(str(run), {}, max_file_bytes=10)}
    assert files["artifacts/big"].remote and not files["artifacts/big"].chunks
    assert not files["artifacts/small"].remote


@pytest.mark.parametrize("path", ["../x", "/abs", "artifacts/../../x", "workspace/a", "artifacts//a", "./artifacts/a"])
def test_manifest_paths_must_stay_in_the_run(path):
    with pytest.raises(ValueError):
        _outputs.parse_manifest({"v": 1, "files": [{"path": path, "size": 0}]})


def test_manifest_symlinks_must_stay_in_the_run():
    with pytest.raises(ValueError):
        _outputs.parse_manifest({"v": 1, "files": [{"path": "artifacts/x", "link": "../../../etc"}]})


# ── POST /api/runs/outputs ───────────────────────────────────────────────────


def _with_manager(tmp_path, fn, *, nodes=1, finished=True):
    """A manager app on a real DB with job exp1/run1 (attempt 1) on w0 (and w1)."""
    async def run():
        db = await aiosqlite.connect(tmp_path / "manager.db")
        await init_db(db)
        writer = DbWriter(db)
        writer_task = asyncio.create_task(writer.run())
        try:
            for wid in ("w0", "w1"):
                await upsert_worker(db, worker_id=wid, host="localhost", remote_dir=str(tmp_path))
            await create_experiment(db, experiment_id="exp1", name="exp1", campaign="test")
            await insert_job(db, run_id="run1", experiment_id="exp1", command=["true"], nodes_per_run=nodes)
            await dispatch_job(db, "run1", "exp1", "w0", [0])
            if nodes > 1:
                await insert_job_nodes(db, "run1", "exp1", [(0, "w0", [0]), (1, "w1", [0])])
            if finished:
                await finish_job(db, "run1", "exp1", success=True, exit_code=0, elapsed=1.0)
            state = ManagerState(output_dir=str(tmp_path / "out"), token=TOKEN)
            state.db_writer = writer
            app = http.create_app(db, state, TOKEN, mlsweep_dir=tmp_path / "mlsweep")
            async with TestClient(TestServer(app)) as client:
                await fn(client, db, state)
        finally:
            writer_task.cancel()
            await db.close()
    asyncio.run(run())


async def _push(client, run_dir: Path, *, attempt=1, final=True, worker_id="w0", upload=True, chunk=CH):
    files = _outputs.scan(str(run_dir), {}, chunk_bytes=chunk)
    if upload:
        for f in files:
            for i, h in enumerate(f.chunks):
                r = await client.put(f"/api/objects/{h}", data=_outputs.read_chunk(str(run_dir), f, i, chunk),
                                     headers=AUTH)
                assert r.status in (200, 201), await r.text()
    return await client.post("/api/runs/outputs", headers=AUTH, json={
        "experiment": "exp1", "run_id": "run1", "attempt": attempt, "final": final,
        "worker_id": worker_id, "manifest": _outputs.manifest_obj(files, chunk)})


def test_commit_writes_the_outputs_and_marks_them_synced(tmp_path):
    run = _make_run(tmp_path / "scratch", {"training.log": b"line\n", "metrics.jsonl": b'{"step":1}\n',
                                            "artifacts/model.pt": b"0123456789abcdef!"})

    async def body(client, db, state):
        assert (await get_job(db, "run1", "exp1")).outputs_status == "pending"
        r = await _push(client, run)
        assert r.status == 200, await r.text()
        out = tmp_path / "out" / "exp1" / "run1"
        assert (out / "artifacts" / "model.pt").read_bytes() == b"0123456789abcdef!"
        assert (out / "training.log").read_bytes() == b"line\n"
        job = await get_job(db, "run1", "exp1")
        assert (job.outputs_status, job.outputs_reason) == ("synced", None)
        # A later push mirrors the run: a file it dropped goes, an unchanged one stays.
        (run / "artifacts" / "model.pt").unlink()
        r = await _push(client, run)
        reply = await r.json()
        assert (reply["removed"], reply["unchanged"]) == (1, 2)
        assert not (out / "artifacts" / "model.pt").exists()

    _with_manager(tmp_path, body)


def test_an_edit_to_a_pushed_output_leaves_the_store_alone(tmp_path):
    """Outputs used to be hard-linked to their objects, which a code snapshot can
    share (a returned config.py).  Appending to the output then changed the stored
    object, and every later fetch of it failed its hash check."""
    from mlsweep._snapshot import ObjectStore, store_root
    run = _make_run(tmp_path / "scratch", {"artifacts/config.py": b"lr = 3e-4\n"})

    async def body(client, db, state):
        assert (await _push(client, run, chunk=1 << 20)).status == 200
        out = tmp_path / "out" / "exp1" / "run1" / "artifacts" / "config.py"
        assert out.stat().st_nlink == 1
        with open(out, "a") as f:
            f.write("note = 'edited by hand'\n")
        [h] = [c for f in _outputs.scan(str(run), {}, chunk_bytes=1 << 20) for c in f.chunks]
        store = ObjectStore(store_root((tmp_path / "mlsweep").resolve()))
        assert store.read_bytes(h) == b"lr = 3e-4\n"

    _with_manager(tmp_path, body)


def test_a_mid_run_push_leaves_the_status_alone(tmp_path):
    run = _make_run(tmp_path / "scratch", {"training.log": b"so far\n"})

    async def body(client, db, state):
        r = await _push(client, run, final=False)
        assert r.status == 200
        assert (tmp_path / "out" / "exp1" / "run1" / "training.log").exists()
        assert (await get_job(db, "run1", "exp1")).outputs_status is None  # still running

    _with_manager(tmp_path, body, finished=False)


def test_commit_before_upload_lists_what_is_missing(tmp_path):
    run = _make_run(tmp_path / "scratch", {"artifacts/x": b"data"})

    async def body(client, db, state):
        r = await _push(client, run, upload=False)
        assert r.status == 409
        assert (await r.json())["missing"] == list(_outputs.scan(str(run), {}, chunk_bytes=CH)[0].chunks)

    _with_manager(tmp_path, body)


def test_commit_for_a_superseded_attempt_is_gone(tmp_path):
    run = _make_run(tmp_path / "scratch", {"artifacts/x": b"data"})

    async def body(client, db, state):
        r = await _push(client, run, attempt=2)
        assert r.status == 410

    _with_manager(tmp_path, body)


def test_files_over_the_limit_make_the_outputs_partial(tmp_path):
    run = _make_run(tmp_path / "scratch", {"artifacts/huge": b"h" * 50, "artifacts/ok": b"k"})

    async def body(client, db, state):
        files = _outputs.scan(str(run), {}, max_file_bytes=10, chunk_bytes=CH)
        for f in files:
            for i, h in enumerate(f.chunks):
                await client.put(f"/api/objects/{h}", data=_outputs.read_chunk(str(run), f, i, CH), headers=AUTH)
        r = await client.post("/api/runs/outputs", headers=AUTH, json={
            "experiment": "exp1", "run_id": "run1", "attempt": 1, "final": True, "worker_id": "w0",
            "manifest": _outputs.manifest_obj(files, CH)})
        assert r.status == 200
        job = await get_job(db, "run1", "exp1")
        assert job.outputs_status == "partial" and "artifacts/huge" in job.outputs_reason
        assert not (tmp_path / "out" / "exp1" / "run1" / "artifacts" / "huge").exists()

    _with_manager(tmp_path, body)


def test_multi_node_outputs_go_to_node_dirs_and_sync_once_all_are_in(tmp_path):
    r0 = _make_run(tmp_path / "s0", {"artifacts/m": b"node zero"})
    r1 = _make_run(tmp_path / "s1", {"artifacts/m": b"node one"})

    async def body(client, db, state):
        assert (await _push(client, r1, worker_id="w1")).status == 200
        assert (await get_job(db, "run1", "exp1")).outputs_status == "pending"
        assert (await _push(client, r0, worker_id="w0")).status == 200
        assert (await get_job(db, "run1", "exp1")).outputs_status == "synced"
        out = tmp_path / "out" / "exp1" / "run1"
        assert (out / "node0" / "artifacts" / "m").read_bytes() == b"node zero"
        assert (out / "node1" / "artifacts" / "m").read_bytes() == b"node one"
        assert (await _push(client, r1, worker_id="stranger")).status == 410

    _with_manager(tmp_path, body, nodes=2)


def test_gc_may_drop_pushed_chunks_once_written_out(tmp_path):
    """Pushed chunks are transfer units: the output dir is the copy of record."""
    run = _make_run(tmp_path / "scratch", {"artifacts/x": b"keep me"})

    async def body(client, db, state):
        await _push(client, run)
        doomed = await object_gc_plan(db, tmp_path / "mlsweep", set(), min_age=-1, now=1e12)
        assert set(_outputs.scan(str(run), {}, chunk_bytes=CH)[0].chunks) <= {h for h, _ in doomed}
        assert (tmp_path / "out" / "exp1" / "run1" / "artifacts" / "x").read_bytes() == b"keep me"

    _with_manager(tmp_path, body)


def test_the_workers_push_end_to_end(tmp_path):
    """worker._push_once against a real manager app: the protocol as the worker speaks it."""
    run_dir = _make_run(tmp_path / "scratch" / "exp1" / "run1",
                        {"training.log": b"done\n", "artifacts/ckpt.pt": b"weights" * 5})

    async def body(client, db, state):
        link = worker._ManagerLink(base=str(client.make_url("")).rstrip("/"), token=TOKEN,
                                   worker_id="w0", max_file_bytes=0)

        def push(attempt):
            worker._push_once("exp1", "run1", attempt, True, link, run_dir=str(run_dir), chunk_bytes=CH)

        await asyncio.to_thread(push, 1)
        out = tmp_path / "out" / "exp1" / "run1"
        assert (out / "artifacts" / "ckpt.pt").read_bytes() == b"weights" * 5
        assert (await get_job(db, "run1", "exp1")).outputs_status == "synced"
        with pytest.raises(worker._Gone):  # a later attempt took over
            await asyncio.to_thread(push, 7)

    _with_manager(tmp_path, body)


def test_outputs_manifest_is_kept_per_attempt(tmp_path):
    run = _make_run(tmp_path / "scratch", {"artifacts/x": b"v1"})

    async def body(client, db, state):
        await _push(client, run)
        job = await get_job(db, "run1", "exp1")
        async with db.execute("SELECT attempt, node, final, manifest FROM run_outputs WHERE job_key = ?",
                              (job.job_key,)) as cur:
            [(attempt, node, final, manifest)] = await cur.fetchall()
        assert (attempt, node, final) == (1, 0, 1)
        assert [f["path"] for f in json.loads(manifest)["files"]] == ["artifacts/x"]

    _with_manager(tmp_path, body)
