"""A retried run's result must not pick up an earlier attempt's metrics.

The manager keeps one output dir per run, not per attempt, so attempt 1's
metrics.jsonl is still there when attempt 2's result arrives.  Metrics come
only from the stream; the file goes with attempt 2's first push.
"""

import asyncio
import json

import aiosqlite

from mlsweep import _manager_workers as mw
from mlsweep._manager_db import (
    DbWriter,
    create_experiment,
    dispatch_job,
    get_job,
    get_metrics_for_run,
    init_db,
    insert_job,
    requeue_jobs,
    upsert_worker,
)
from mlsweep._manager_state import InFlightRun, ManagerState, WorkerConn
from mlsweep._shared import MsgResult


def _second_attempt_result(tmp_path):
    """Finish attempt 2 of exp1/run1 while the output dir holds attempt 1's metrics.

    Attempt 2 wrote no metrics.jsonl.  Returns the run's stored metric rows.
    """
    out_dir = tmp_path / "out"
    run_out = out_dir / "exp1" / "run1"
    run_out.mkdir(parents=True)
    (run_out / "metrics.jsonl").write_text(
        "".join(json.dumps({"step": s, "loss": 1.0}) + "\n" for s in range(5)))
    scratch = tmp_path / "scratch"
    run_dir = scratch / "exp1" / "run1"
    (run_dir / "artifacts").mkdir(parents=True)
    (run_dir / "training.log").write_text("attempt 2\n")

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
            await requeue_jobs(db, [("exp1", "run1")], spend_retry=False)
            await dispatch_job(db, "run1", "exp1", "w0", [0])
            job = await get_job(db, "run1", "exp1")
            assert job.attempt == 2

            state = ManagerState(output_dir=str(out_dir))
            state.db_writer = writer
            wc = WorkerConn(worker_id="w0", host="localhost", port=0, scratch_dir=str(scratch))
            state.workers = {"w0": wc}
            state.runs[("exp1", "run1")] = InFlightRun.from_job(job, "w0", nodes={"w0": [0]})
            await mw._handle_result(db, state, wc, MsgResult(
                run_id="run1", experiment="exp1", success=False, elapsed=1.0,
                exit_code=1, attempt=2))
            return await get_metrics_for_run(db, "run1", "exp1")
        finally:
            writer_task.cancel()
            await db.close()

    return asyncio.run(body())


def test_a_retry_does_not_store_the_earlier_attempts_metrics(tmp_path):
    assert _second_attempt_result(tmp_path) == []


def test_a_retrys_first_push_drops_the_earlier_attempts_run_files(tmp_path):
    """Attempt 2 pushes no metrics.jsonl: attempt 1's must not stay in the output dir."""
    import mlsweep._manager_http as http
    from aiohttp.test_utils import TestClient, TestServer
    from mlsweep import _outputs

    _second_attempt_result(tmp_path)
    run_out = tmp_path / "out" / "exp1" / "run1"
    assert (run_out / "metrics.jsonl").exists()
    run_dir = tmp_path / "scratch" / "exp1" / "run1"

    async def body():
        db = await aiosqlite.connect(tmp_path / "manager.db")
        await init_db(db)
        writer = DbWriter(db)
        writer_task = asyncio.create_task(writer.run())
        state = ManagerState(output_dir=str(tmp_path / "out"), token="t")
        state.db_writer = writer
        app = http.create_app(db, state, "t", mlsweep_dir=tmp_path / "m")
        try:
            async with TestClient(TestServer(app)) as client:
                auth = {"Authorization": "Bearer t"}
                files = _outputs.scan(str(run_dir), {})
                for f in files:
                    for i, h in enumerate(f.chunks):
                        await client.put(f"/api/objects/{h}", data=_outputs.read_chunk(str(run_dir), f, i),
                                         headers=auth)
                r = await client.post("/api/runs/outputs", headers=auth, json={
                    "experiment": "exp1", "run_id": "run1", "attempt": 2, "final": True,
                    "worker_id": "w0", "manifest": _outputs.manifest_obj(files)})
                assert r.status == 200, await r.text()
        finally:
            writer_task.cancel()
            await db.close()

    asyncio.run(body())
    assert not (run_out / "metrics.jsonl").exists()
    assert (run_out / "training.log").read_text() == "attempt 2\n"
