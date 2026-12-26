"""Manager HTTP route for run outputs that workers push (see ``mlsweep._outputs``).

* ``POST /api/runs/outputs`` — commit a run's outputs manifest.  Its chunks must
  already be in the object store (``POST /api/objects/missing``, then
  ``PUT /api/objects/{hash}``); 409 with ``missing`` otherwise.  The files are
  written into the run's output dir (``nodeN/`` for a node of a multi-node run),
  and the manifest is kept per job, attempt and node.  410 when the manager no
  longer wants that attempt's outputs (deleted, cancelled, dispatched again).

All file work runs in the manager's I/O pool, never in the event loop's default
executor.
"""

from __future__ import annotations

import json
from pathlib import Path

import aiosqlite
from aiohttp import web

from mlsweep._manager_code import _store
from mlsweep._manager_db import get_job, get_run_outputs, latest_earlier_run_outputs, list_job_nodes
from mlsweep._manager_http import DB_KEY, STATE_KEY, _error_response, _json_body, _json_response
from mlsweep._manager_state import ManagerState
from mlsweep._outputs import (
    RUN_FILES, OutputFile, all_hashes, dumps, manifest_chunk_bytes, materialize, parse_manifest,
)
from mlsweep._shared import validate_experiment_dir, validate_run_id

outputs_routes = web.RouteTableDef()


async def _node_rank(db: aiosqlite.Connection, run_id: str, experiment: str, nodes: int, worker_id: str) -> int | None:
    """The node a worker runs of a multi-node job (0 for a single-node job), or None if none."""
    if nodes <= 1:
        return 0
    for n in await list_job_nodes(db, run_id, experiment):
        if n.worker_id == worker_id:
            return n.node_rank
    return None


@outputs_routes.post("/api/runs/outputs")
async def handle_commit_outputs(request: web.Request) -> web.Response:
    state: ManagerState = request.config_dict[STATE_KEY]
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    body = await _json_body(request)
    try:
        experiment = validate_experiment_dir(body.get("experiment"))
        run_id = validate_run_id(body.get("run_id"))
    except ValueError as exc:
        return _error_response(str(exc))
    attempt, final, worker_id = body.get("attempt"), bool(body.get("final")), str(body.get("worker_id") or "")
    if not isinstance(attempt, int) or attempt < 1:
        return _error_response("'attempt' must be a positive integer")
    try:
        files: list[OutputFile] = await state.run_io(parse_manifest, body.get("manifest"))
        chunk_bytes = manifest_chunk_bytes(body.get("manifest"))
    except (ValueError, TypeError) as exc:
        return _error_response(f"bad manifest: {exc}")

    job = await get_job(db, run_id, experiment)
    if job is None or job.attempt != attempt or job.status == "cancelled":
        return _error_response(f"{experiment}/{run_id} attempt {attempt} is no longer wanted", status=410)
    node = await _node_rank(db, run_id, experiment, job.nodes_per_run, worker_id)
    if node is None:
        return _error_response(f"{worker_id or 'this worker'} runs no node of {experiment}/{run_id}", status=410)

    store = _store(request)
    hashes = sorted(all_hashes(files))
    missing = await state.run_io(lambda: [h for h in hashes if not store.touch(h)])
    if missing:
        return _json_response({"error": f"{len(missing)} chunk(s) not uploaded", "missing": missing}, status=409)

    manifest = await state.run_io(dumps, files, chunk_bytes)
    dest = Path(state.output_dir, experiment, run_id, f"node{node}" if job.nodes_per_run > 1 else "")
    async with state.sync_lock((experiment, run_id)):
        prev = await get_run_outputs(db, job.job_key, attempt, node)
        if prev is not None:
            previous = await state.run_io(lambda: parse_manifest(json.loads(prev[0]), check_links=False))
        else:
            # An attempt's first push replaces what an earlier attempt left in the
            # dir (its artifacts/ were set aside at dispatch; its log and metrics
            # are still there unless this attempt has its own).
            earlier = await latest_earlier_run_outputs(db, job.job_key, attempt, node)
            previous = (await state.run_io(lambda: parse_manifest(json.loads(earlier), check_links=False))
                        if earlier else [])
            keep = {f.path for f in files}
            previous += [OutputFile(path=p) for p in RUN_FILES
                         if p not in keep and p not in {f.path for f in previous}]
        try:
            res = await state.run_io(materialize, files, dest,
                                  iter_chunks=store.iter_chunks, previous=previous)
        except OSError as exc:
            return _error_response(f"could not write the outputs: {exc}", status=500)
        reason = None
        if res.remote:
            shown = ", ".join(res.remote[:5]) + (" ..." if len(res.remote) > 5 else "")
            reason = (f"{len(res.remote)} file(s) over the push size limit stay on worker "
                      f"{worker_id or job.worker_id}: {shown}")
        status = await state.db_writer.put_run_outputs(
            job.job_key, attempt, node, manifest, final=final, size=sum(f.size for f in files),
            run_id=run_id, experiment_id=experiment, nodes=job.nodes_per_run,
            status_if_final="partial" if res.remote else "synced", reason=reason)
    if status is not None:
        state.broadcast(experiment, {"type": "outputs", "run_id": run_id, "status": status, "reason": reason})
    return _json_response({"ok": True, "final": final, "written": res.written,
                           "unchanged": res.unchanged, "removed": res.removed, "remote": res.remote})
