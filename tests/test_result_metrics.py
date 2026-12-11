"""A retried run's result must not pick up an earlier attempt's synced metrics.

The manager keeps one output dir per run, not per attempt, so attempt 1's
metrics.jsonl is still there when attempt 2's result arrives.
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


def _second_attempt_result(tmp_path, *, block_sync):
    """Finish attempt 2 of exp1/run1 while the output dir holds attempt 1's metrics.

    Attempt 2 wrote no metrics.jsonl.  With *block_sync* its sync fails.
    Returns the run's stored metric rows.
    """
    out_dir = tmp_path / "out"
    run_out = out_dir / "exp1" / "run1"
    run_out.mkdir(parents=True)
    (run_out / "metrics.jsonl").write_text(
        "".join(json.dumps({"step": s, "loss": 1.0}) + "\n" for s in range(5)))
    if block_sync:
        (run_out / "artifacts").write_text("in the way")  # the artifacts copy fails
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
            state.sync_retry_delays = (0.0,)  # one quick retry, not minutes of them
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


def test_failed_sync_does_not_store_the_earlier_attempts_metrics(tmp_path):
    assert _second_attempt_result(tmp_path, block_sync=True) == []


def test_sync_drops_a_metrics_file_the_new_attempt_never_wrote(tmp_path):
    assert _second_attempt_result(tmp_path, block_sync=False) == []
    assert not (tmp_path / "out" / "exp1" / "run1" / "metrics.jsonl").exists()
