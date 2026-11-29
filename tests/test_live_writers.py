"""Live metric writers: ``mlsweep run --stream --tensorboard-dir/--wandb-project``.

The stream's own logic is driven by a scripted manager: a WebSocket that sends a
fixed list of events, then closes.  The writers themselves are checked by
reading back what they wrote: TensorBoard event files, and the record file of
an offline W&B run.
"""

import asyncio
import json
import math
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from aiohttp import web

from mlsweep.run_sweep import _stream_status_live
from test_integration import EXP, _run

REPO_ROOT = Path(__file__).parent.parent


# ── A manager that replays a script ──────────────────────────────────────────


class ScriptedManager:
    """Serves ``/ws/experiments/<id>`` (sends *events*, then closes) and
    ``/api/jobs/<run_id>`` (answers from *jobs*), and records the job lookups."""

    def __init__(self, events, jobs=None):
        self.events = events
        self.jobs = jobs or {}
        self.job_lookups = []
        self._loop = asyncio.new_event_loop()
        self._started = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    async def _ws(self, request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        for event in self.events:
            await ws.send_json(event)
        await ws.close()
        return ws

    async def _job(self, request):
        run_id = request.match_info["run_id"]
        self.job_lookups.append(run_id)
        if run_id not in self.jobs:
            return web.json_response({"error": "not found"}, status=404)
        return web.json_response(self.jobs[run_id])

    def _serve(self):
        asyncio.set_event_loop(self._loop)
        app = web.Application()
        app.router.add_get("/ws/experiments/{eid}", self._ws)
        app.router.add_get("/api/jobs/{run_id}", self._job)
        self._runner = web.AppRunner(app)
        self._loop.run_until_complete(self._runner.setup())
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        self._loop.run_until_complete(site.start())
        self.url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        self._started.set()
        self._loop.run_forever()

    def __enter__(self):
        self._thread.start()
        assert self._started.wait(10)
        return self

    def __exit__(self, *exc):
        asyncio.run_coroutine_threadsafe(self._runner.cleanup(), self._loop).result(10)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(10)


class RecordingFactory:
    """A WriterFactory that records every call made to it and its writers."""

    def __init__(self):
        self.calls = []

    def on_sweep_start(self, experiment, dims, runs):
        self.calls.append(("start", experiment, dims, runs))

    def make(self, run_id, combo, output_run_dir):
        self.calls.append(("make", run_id, combo))
        calls = self.calls

        class Writer:
            def on_metric(self, step, data):
                calls.append(("metric", run_id, step, data))

            def on_finish(self, status, elapsed):
                calls.append(("finish", run_id, status, elapsed))

        return Writer()

    def on_sweep_end(self):
        self.calls.append(("end",))


def _stream(events, *, variations=(), jobs=None):
    factory = RecordingFactory()
    with ScriptedManager(events, jobs) as mgr:
        _stream_status_live(mgr.url, "tok", "exp", writer_factory=factory,
                            variations=list(variations), max_idle=10)
    return factory.calls, mgr.job_lookups


def _metric(run_id, step, **data):
    return {"type": "metric", "run_id": run_id, "step": step, "data": data}


_VARIATIONS = [{"name": "r1", "combo": {"lr": 0.1}}, {"name": "r2", "combo": {"lr": 0.01}}]


# ── The stream's handling of events ──────────────────────────────────────────


def test_writers_get_each_runs_metrics_and_one_finish():
    calls, lookups = _stream([
        {"type": "job_started", "run_id": "r1"},
        _metric("r1", 1, loss=2.0),
        _metric("r2", 1, loss=3.0),
        _metric("r1", 2, loss=1.0),
        {"type": "job_done", "run_id": "r1", "success": True, "elapsed": 4.5},
        {"type": "job_done", "run_id": "r2", "success": False, "elapsed": 1.0, "exit_code": 1},
        {"type": "experiment_done"},
    ], variations=_VARIATIONS)
    assert calls == [
        ("start", "exp", ["lr"], ["r1", "r2"]),
        ("make", "r1", {"lr": 0.1}),
        ("metric", "r1", 1, {"loss": 2.0}),
        ("make", "r2", {"lr": 0.01}),
        ("metric", "r2", 1, {"loss": 3.0}),
        ("metric", "r1", 2, {"loss": 1.0}),
        ("finish", "r1", "done", 4.5),
        ("finish", "r2", "failed", 1.0),
        ("end",),
    ]
    assert lookups == []  # every run was in the variations


def test_a_reason_only_update_does_not_finish_a_running_writer():
    # The manager sends these when it starts stopping a run (pruned, timed out)
    # or finds its metric missing.  The run is still going.
    calls, _ = _stream([
        _metric("r1", 1, loss=2.0),
        {"type": "job_updated", "run_id": "r1", "reason": "pruned: loss above median"},
        _metric("r1", 2, loss=1.5),
        {"type": "job_done", "run_id": "r1", "success": False, "status": "pruned", "elapsed": 3.0},
    ], variations=_VARIATIONS)
    assert [c for c in calls if c[0] in ("metric", "finish")] == [
        ("metric", "r1", 1, {"loss": 2.0}),
        ("metric", "r1", 2, {"loss": 1.5}),
        ("finish", "r1", "pruned", 3.0),
    ]


def test_a_requeue_keeps_the_writer_open():
    calls, _ = _stream([
        _metric("r1", 1, loss=2.0),
        {"type": "job_updated", "run_id": "r1", "status": "pending"},  # its worker was lost
        _metric("r1", 1, loss=1.9),
        {"type": "job_done", "run_id": "r1", "success": True, "elapsed": 2.0},
    ], variations=_VARIATIONS)
    assert [c[0] for c in calls] == ["start", "make", "metric", "metric", "finish", "end"]
    assert calls[-2] == ("finish", "r1", "done", 2.0)


def test_a_retry_after_a_failure_gets_a_fresh_writer():
    calls, _ = _stream([
        _metric("r1", 1, loss=9.0),
        {"type": "job_done", "run_id": "r1", "success": False, "elapsed": 1.0},
        _metric("r1", 1, loss=2.0),
        {"type": "job_done", "run_id": "r1", "success": True, "elapsed": 2.0},
    ], variations=_VARIATIONS)
    assert [c for c in calls if c[0] != "start"] == [
        ("make", "r1", {"lr": 0.1}),
        ("metric", "r1", 1, {"loss": 9.0}),
        ("finish", "r1", "failed", 1.0),
        ("make", "r1", {"lr": 0.1}),
        ("metric", "r1", 1, {"loss": 2.0}),
        ("finish", "r1", "done", 2.0),
        ("end",),
    ]


def test_a_cancelled_run_finishes_as_cancelled_and_a_missing_elapsed_is_zero():
    calls, _ = _stream([
        _metric("r1", 1, loss=2.0),
        {"type": "job_done", "run_id": "r1", "success": False, "status": "cancelled", "elapsed": None},
    ], variations=_VARIATIONS)
    assert ("finish", "r1", "cancelled", 0.0) in calls


def test_writers_of_unfinished_runs_are_finished_when_the_stream_ends():
    calls, _ = _stream([
        _metric("r1", 1, loss=2.0),
        _metric("r2", 1, loss=3.0),
        {"type": "job_done", "run_id": "r2", "success": True, "elapsed": 1.0},
    ], variations=_VARIATIONS)
    finishes = [c for c in calls if c[0] == "finish"]
    assert finishes == [("finish", "r2", "done", 1.0), ("finish", "r1", "unknown", 0.0)]
    assert calls[-1] == ("end",)


def test_a_run_not_in_the_variations_has_its_combo_looked_up():
    # A Bayesian sweep has no variations up front.
    calls, lookups = _stream([
        _metric("bayes_0001", 1, loss=2.0),
        _metric("bayes_0002", 1, loss=3.0),
    ], jobs={"bayes_0001": {"combo": json.dumps({"lr": 0.5})}})
    assert ("make", "bayes_0001", {"lr": 0.5}) in calls
    assert ("make", "bayes_0002", {}) in calls  # the manager did not know it
    assert lookups == ["bayes_0001", "bayes_0002"]


def test_a_failing_writer_does_not_stop_the_stream(capsys):
    class Broken(RecordingFactory):
        def make(self, run_id, combo, output_run_dir):
            if run_id == "r1":
                raise RuntimeError("disk full")
            return super().make(run_id, combo, output_run_dir)

    factory = Broken()
    with ScriptedManager([_metric("r1", 1, loss=1.0), _metric("r2", 1, loss=2.0),
                          {"type": "job_done", "run_id": "r2", "success": True, "elapsed": 1.0}]) as mgr:
        _stream_status_live(mgr.url, "tok", "exp", writer_factory=factory, variations=_VARIATIONS, max_idle=10)
    assert ("finish", "r2", "done", 1.0) in factory.calls
    assert "Writer on_metric failed for r1: disk full" in capsys.readouterr().out


# ── TensorBoard ──────────────────────────────────────────────────────────────


def _scalars(run_dir):
    """{tag: [(step, value)]} from the event files in *run_dir*."""
    loader = pytest.importorskip("tensorboard.backend.event_processing.event_file_loader")
    out = {}
    for path in sorted(run_dir.glob("events.out.tfevents.*")):
        for ev in loader.EventFileLoader(str(path)).Load():
            for v in ev.summary.value:
                value = v.tensor.float_val[0] if v.tensor.float_val else v.simple_value
                out.setdefault(v.tag, []).append((ev.step, pytest.approx(value)))
    return out


def test_standalone_tensorboard_writer_writes_numbers_only(tmp_path):
    pytest.importorskip("tensorboard")
    from mlsweep._writer_tensorboard import TensorBoardRunWriter, _StandaloneSummaryWriter

    w = TensorBoardRunWriter(_StandaloneSummaryWriter(str(tmp_path / "r1")))
    w.on_metric(1, {"loss": 2.5, "phase": "warmup", "tokens": 100})
    w.on_metric(2, {"loss": 1.25})
    w.on_finish("done", 1.0)
    assert _scalars(tmp_path / "r1") == {
        "loss": [(1, pytest.approx(2.5)), (2, pytest.approx(1.25))],
        "tokens": [(1, pytest.approx(100))],
    }


def test_run_stream_writes_tensorboard_events_per_run(manager_with_worker, tmp_path):
    pytest.importorskip("tensorboard")
    _, url = manager_with_worker
    tb = tmp_path / "tb"
    result = _run("tests/sweeps/integration_grid.py", tmp_path / "out",
                  "--stream", "--tensorboard-dir", str(tb), manager_url=url)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Writer" not in result.stdout  # no writer warnings

    runs = {p.name: p for p in (tb / EXP).iterdir()}
    expected = {}
    for lr in (1e-3, 1e-4):
        for bs in (32, 64):
            # The loss tests/scripts/fast_train.py logs at step 1.
            expected[f"integration_grid_lr{lr}_bs{bs}"] = round(math.log(1 / lr) / 10 + 32 / bs, 4)
    assert set(runs) == set(expected)
    for name, loss in expected.items():
        assert _scalars(runs[name]) == {"loss": [(1, pytest.approx(loss))]}, name


# ── Weights & Biases (offline) ───────────────────────────────────────────────

_WANDB_CHILD = """
import sys
from mlsweep._writer_wandb import WandbWriterFactory
f = WandbWriterFactory(project="proj", mode="offline", resume=sys.argv[1] or None)
f.on_sweep_start("my exp", ["lr"], ["ok_run", "bad_run"])
ok = f.make("ok_run", {"lr": 0.1}, "")
bad = f.make("bad_run", {"lr": 1.0}, "")
ok.on_metric(1, {"loss": 2.0})
bad.on_metric(1, {"loss": 50.0})
ok.on_metric(2, {"loss": 1.0})
ok.on_finish("done", 3.5)
bad.on_finish("failed", 0.5)
f.on_sweep_end()
"""


def _wandb_runs(root):
    """{run name: {"id", "group", "project", "config", "history", "summary", "exit_code"}}
    from the offline runs' record files under *root*."""
    from wandb.proto import wandb_internal_pb2 as pb
    from wandb.sdk.internal import datastore

    runs = {}
    for path in root.glob("wandb/offline-run-*/run-*.wandb"):
        run = {"history": [], "summary": {}}
        ds = datastore.DataStore()
        ds.open_for_scan(str(path))
        while (data := ds.scan_data()) is not None:
            r = pb.Record()
            r.ParseFromString(data)
            kind = r.WhichOneof("record_type")
            if kind == "run":
                run.update(id=r.run.run_id, name=r.run.display_name, group=r.run.run_group,
                           project=r.run.project,
                           config={i.key: json.loads(i.value_json) for i in r.run.config.update
                                   if not i.key.startswith("_")})
            elif kind == "history":
                items = {i.key or "/".join(i.nested_key): json.loads(i.value_json) for i in r.history.item}
                step = items["_step"] if "_step" in items else r.history.step.num
                run["history"].append({k: v for k, v in items.items() if not k.startswith("_")}
                                      | {"step": step})
            elif kind == "summary":
                run["summary"].update({i.key or "/".join(i.nested_key): json.loads(i.value_json)
                                   for i in r.summary.update})
            elif kind == "exit":
                run["exit_code"] = r.exit.exit_code
        runs[run["name"]] = run
    return runs


def _run_wandb_child(tmp_path, resume=""):
    pytest.importorskip("wandb")
    env = {k: v for k, v in os.environ.items() if not k.startswith("WANDB_")}
    env.update(WANDB_DIR=str(tmp_path), WANDB_CONFIG_DIR=str(tmp_path / "config"),
               WANDB_CACHE_DIR=str(tmp_path / "cache"), WANDB_DATA_DIR=str(tmp_path / "data"),
               WANDB_MODE="offline", WANDB_SILENT="true")
    proc = subprocess.run([sys.executable, "-c", _WANDB_CHILD, resume], cwd=REPO_ROOT, env=env,
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return _wandb_runs(tmp_path)


def test_wandb_writer_records_config_history_and_exit_code(tmp_path):
    runs = _run_wandb_child(tmp_path)
    assert set(runs) == {"ok_run", "bad_run"}
    ok, bad = runs["ok_run"], runs["bad_run"]
    assert (ok["project"], ok["group"], ok["config"]) == ("proj", "my exp", {"lr": 0.1})
    assert ok["history"] == [{"loss": 2.0, "step": 1}, {"loss": 1.0, "step": 2}]
    assert ok["summary"]["elapsed"] == 3.5
    assert ok["exit_code"] == 0  # a finished run is not marked as crashed
    assert bad["config"] == {"lr": 1.0}
    assert bad["exit_code"] == 1
    assert ok["id"] != bad["id"]


def test_wandb_writer_with_resume_uses_a_stable_id_per_run(tmp_path):
    runs = _run_wandb_child(tmp_path, resume="allow")
    # The ID is the experiment and run, so a rerun of the sweep resumes the same W&B run.
    assert runs["ok_run"]["id"] == "my-exp--ok-run"
    assert runs["bad_run"]["id"] == "my-exp--bad-run"
