"""Regressions for the 2026-12 review findings (see ~/mlsweep_findings/report.md).

Each test pins one bug that was fixed: it failed before the fix.
"""

import asyncio
import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
import time
import types
import zipfile
from pathlib import Path

import aiosqlite
import pytest

from mlsweep import _notes
from mlsweep._jsonout import dumps
from mlsweep._manager_db import (
    DbWriter,
    apply_result_rules,
    cancel_jobs,
    create_experiment,
    dispatch_job,
    get_metrics_for_run,
    init_db,
    insert_job,
    insert_job_nodes,
    insert_metric,
    list_active_jobs,
    mark_job_node_result,
    pack_metrics,
    parse_metric_rows,
    retry_job,
    finish_job,
    update_job_status,
    upsert_worker,
)
from mlsweep._manager_http import (
    _bad_experiment_field,
    _download_name,
    _orphan_dirs,
    _zip_directory,
    _zip_experiment_artifacts,
    untrusted_file_headers,
)
from mlsweep._manager_state import STREAM_OVERFLOW, ManagerState
from mlsweep._manager_workers import _check_worker_entry, _worker_shell_cmd
from mlsweep._provenance import redact_argv
from mlsweep._shared import (
    MsgCleanup,
    MsgLog,
    MsgResult,
    MsgRun,
    decode,
    encode,
    read_msg,
    safe_extract_tar,
)
from mlsweep._snapshot import parse_manifest
from mlsweep._sweep import generate_variations, sweep_info, validate_options
from mlsweep.manager import _is_manager_pid

from test_worker_cleanup import _recv, worker  # noqa: F401  (pytest fixture)


# ── GC and artifact zips with nested run IDs ────────────────────────────────


def _old(path: Path) -> None:
    os.utime(path, (1, 1))


def test_gc_keeps_the_parent_dirs_of_nested_run_ids(tmp_path):
    for run in ("lr/0.001", "lr/0.01", "gone/x", "dead"):
        (tmp_path / "exp" / run).mkdir(parents=True)
    for d in ("exp/lr", "exp/lr/0.001", "exp/lr/0.01", "exp/gone", "exp/gone/x", "exp/dead"):
        _old(tmp_path / d)
    orphans = {"experiments": {"exp"}, "runs": {("exp", "lr/0.001")}}
    active = {("exp", "lr/0.01")}
    found = {f["path"] for f in _orphan_dirs(tmp_path, orphans, active, now=time.time())}
    # gone/x and dead have no run; lr holds two live runs and is left alone.
    assert found == {"experiments/exp/gone", "experiments/exp/dead"}


def test_experiment_zip_finds_nested_runs_and_skips_symlinks(tmp_path):
    art = tmp_path / "exp" / "lr" / "0.1" / "artifacts"
    art.mkdir(parents=True)
    (art / "model.bin").write_text("weights")
    secret = tmp_path / "secret"
    secret.write_text("token")
    (art / "leak").symlink_to(secret)
    out = tmp_path / "out.zip"
    _zip_experiment_artifacts(str(out), tmp_path / "exp", ["lr/0.1"])
    assert zipfile.ZipFile(out).namelist() == ["lr/0.1/model.bin"]
    _zip_directory(str(out), art)
    assert zipfile.ZipFile(out).namelist() == ["model.bin"]


def test_download_names_hold_no_header_syntax():
    assert _download_name('a"b\r\nc/d-artifacts.zip') == "a_b__c_d-artifacts.zip"
    disposition = untrusted_file_headers('x"y\r\nz.bin', as_text=False)["Content-Disposition"]
    assert "\r" not in disposition and "\n" not in disposition and disposition.count('"') == 2


# ── API input checks ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("body", [
    {"status": "bogus"}, {"expected_jobs": "3"}, {"max_concurrent": "many"}, {"max_concurrent": True},
    {"singular_dims": 5}, {"singular_dims": [1]}, {"skip_rules": []}, {"skip_rules": {"a": 1}},
    {"metric": 3}, {"name": ["x"]},
])
def test_experiment_fields_of_the_wrong_type_are_refused(body):
    assert _bad_experiment_field(body) is not None


def test_well_formed_experiment_fields_pass():
    assert _bad_experiment_field({"status": "paused", "expected_jobs": 4, "max_concurrent": 0,
                                  "singular_dims": ["seed"], "skip_rules": {"lr": {"monotonic": None}},
                                  "metric": "loss", "name": "n"}) is None


@pytest.mark.parametrize("entry", [
    {"devices": "0,1"}, {"devices": [0, True]}, {"port": "7890"}, {"port": 70000},
    {"jobs": -1}, {"tunnel": "yes"}, {"venv": 3},
])
def test_bad_workers_toml_entries_name_the_field(entry):
    with pytest.raises(ValueError, match=next(iter(entry))):
        _check_worker_entry("workers.toml", 1, {"host": "h", "remote_dir": "/r", **entry})


# ── Sweep files ──────────────────────────────────────────────────────────────


def test_sibling_dims_may_not_share_a_subdim_key():
    options = {
        ".a": {".x": {"flags": ["--a", "x"], ".c": {"values": [1, 2], "flags": "--c"}}},
        ".b": {".y": {"flags": ["--b", "y"], ".c": {"values": [3, 4], "flags": "--c"}}},
    }
    with pytest.raises(ValueError, match="'.c'"):
        validate_options(options)


def test_branches_of_one_dim_may_share_a_subdim_key():
    options = {".opt": {".adam": {".lr": {"values": [1], "flags": "--lr"}},
                        ".sgd": {".lr": {"values": [2], "flags": "--lr"}}}}
    validate_options(options)
    assert len(generate_variations("s", options)) == 2


@pytest.mark.parametrize("options,match", [
    ({".s": {"values": "abc", "flags": "--s"}}, "must be a list"),
    ({".x": {"distribution": "log_uniform", "min": 0, "max": 1, "samples": 2}}, "min > 0"),
    ({".x": {"distribution": "uniform", "min": 0, "max": 1, "samples": True}}, "samples"),
    ({".x": {"values": [1], "flags": {1: ["--x", 1]}}}, "list of str"),
])
def test_malformed_options_are_refused(options, match):
    with pytest.raises(ValueError, match=match):
        validate_options(options)


def _sweep(**settings):
    mod = types.ModuleType("s")
    mod.OPTIONS = {}
    mod.COMMAND = ["python", "train.py"]
    for k, v in settings.items():
        setattr(mod, k, v)
    return mod


@pytest.mark.parametrize("settings,match", [
    ({"EXTRA_FLAGS": "--seed 42"}, "EXTRA_FLAGS"),
    ({"COMMAND": ["python", Path("train.py")]}, "COMMAND"),
    ({"COMMAND": []}, "COMMAND"),
    ({"GPUS_PER_RUN": True}, "GPUS_PER_RUN"),
    ({"EXCLUDE": "lr == 1"}, "EXCLUDE"),
])
def test_bad_sweep_settings_are_refused(settings, match):
    with pytest.raises(ValueError, match=match):
        sweep_info(_sweep(**settings), "s.py")


# ── Notes ────────────────────────────────────────────────────────────────────


def test_moving_a_folder_rewrites_its_links_from_the_new_place(tmp_path):
    (tmp_path / "A").mkdir()
    (tmp_path / "A/x.md").write_text("[y](y.md) [c](../c.md) [r](/c.md)\n")
    (tmp_path / "A/y.md").write_text("y\n")
    (tmp_path / "c.md").write_text("c\n")
    _notes.move_path(tmp_path, "A", "B/deep")
    # Inside the moved folder nothing changes; the link out gains a level; a
    # link from the root still works and stays.
    assert (tmp_path / "B/deep/x.md").read_text() == "[y](y.md) [c](../../c.md) [r](/c.md)\n"


def test_moving_a_note_rewrites_its_links_to_files_that_stay(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a/n.md").write_text("[c](../c.md)\n")
    (tmp_path / "c.md").write_text("c\n")
    result = _notes.move_path(tmp_path, "a/n.md", "z/deep/n.md")
    assert (tmp_path / "z/deep/n.md").read_text() == "[c](../../c.md)\n"
    assert result["links_updated_in"] == ["z/deep/n.md"]


# ── Archives and manifests ───────────────────────────────────────────────────


def _tar(members):
    """A gzipped tar from [(TarInfo, bytes or None)]."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for info, data in members:
            if data is not None:
                info.size = len(data)
            tar.addfile(info, io.BytesIO(data) if data is not None else None)
    buf.seek(0)
    return buf


def test_safe_extract_reads_a_stream_and_skips_links(tmp_path):
    link = tarfile.TarInfo("link")
    link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
    buf = _tar([(tarfile.TarInfo("d/f.txt"), b"hi"), (link, None)])
    with tarfile.open(fileobj=buf, mode="r|gz") as tar:
        assert safe_extract_tar(tar, tmp_path) == 1
    assert (tmp_path / "d/f.txt").read_text() == "hi"
    assert not (tmp_path / "link").exists()


def test_safe_extract_refuses_a_member_that_leaves(tmp_path):
    buf = _tar([(tarfile.TarInfo("../escape.txt"), b"x")])
    with tarfile.open(fileobj=buf, mode="r|gz") as tar, pytest.raises(ValueError, match="escapes"):
        safe_extract_tar(tar, tmp_path / "dest")
    assert not (tmp_path / "escape.txt").exists()


def test_a_manifest_dir_may_not_collide_with_a_file():
    h = "0" * 64
    with pytest.raises(ValueError, match="under a file"):
        parse_manifest({"v": 1, "files": [["a", h, 1, 0o644]], "dirs": ["a/b"]})
    with pytest.raises(ValueError, match="both a file and a directory"):
        parse_manifest({"v": 1, "files": [["a", h, 1, 0o644]], "dirs": ["a"]})


# ── Secrets, JSON, shell ─────────────────────────────────────────────────────


def test_provenance_hides_tokens_and_url_credentials():
    assert redact_argv(["run", "--token", "abc", "--token=xyz", "--manager", "http://u:p@h:1"]) == [
        "run", "--token", "<redacted>", "--token=<redacted>", "--manager", "http://<redacted>@h:1"]


def test_json_output_has_no_bare_nan():
    text = dumps({"loss": float("nan"), "xs": [float("inf"), 1.0]})
    assert json.loads(text, parse_constant=lambda c: pytest.fail(f"bare {c}")) == {"loss": None, "xs": [None, 1.0]}


def test_the_worker_launch_script_survives_a_quote_in_a_path(tmp_path):
    marker = tmp_path / "pwned"
    script = _worker_shell_cmd([f"/nope/x'; touch {marker}; echo '"], ["--port", "0"])
    proc = subprocess.run(["sh", "-c", script], capture_output=True, text=True)
    assert proc.returncode == 1 and "not found" in proc.stderr
    assert not marker.exists()


def test_a_reused_pid_of_another_program_is_not_a_manager(tmp_path):
    sleeper = subprocess.Popen(["sleep", "30"])
    try:
        assert not _is_manager_pid(str(sleeper.pid))
    finally:
        sleeper.kill()
        sleeper.wait()
    assert not _is_manager_pid(str(sleeper.pid))  # and a dead one is not either


# ── Manager state ────────────────────────────────────────────────────────────


def test_a_subscriber_that_falls_behind_is_told_so():
    async def run():
        state = ManagerState()
        q: asyncio.Queue = asyncio.Queue(maxsize=2)
        state.add_subscriber("e", q)
        for i in range(3):
            state.broadcast("e", {"type": "x", "i": i})
        # The oldest event gives way to the marker.
        assert [q.get_nowait(), q.get_nowait()] == [{"type": "x", "i": 1}, STREAM_OVERFLOW]
        state.broadcast("e", {"type": "x", "i": 3})
        assert q.empty()  # unsubscribed
    asyncio.run(run())


# ── Database ─────────────────────────────────────────────────────────────────


async def _db():
    db = await aiosqlite.connect(":memory:")
    await init_db(db)
    await create_experiment(db, experiment_id="e", name="e", campaign="c")
    for w in ("w0", "w1"):
        await upsert_worker(db, worker_id=w, host="h", remote_dir="/")
    return db


def test_a_late_metric_does_not_replace_the_packed_attempt():
    async def run():
        db = await _db()
        await insert_job(db, run_id="r", experiment_id="e", command=["x"])
        job = await dispatch_job(db, "r", "e", "w0", [0])
        for step in (1, 2, 3):
            await insert_metric(db, job.job_key, job.attempt, step, {"loss": float(step)})
        await pack_metrics(db, job.job_key, job.attempt)
        await insert_metric(db, job.job_key, job.attempt, 1, {"loss": 9.0})  # a late replay
        rows = await get_metrics_for_run(db, "r", "e")
        assert [r["step"] for r in rows] == [1, 2, 3]
        await db.close()
    asyncio.run(run())


def test_a_retry_with_no_metrics_shows_none_of_the_last_attempts():
    async def run():
        db = await _db()
        await insert_job(db, run_id="r", experiment_id="e", command=["x"])
        job = await dispatch_job(db, "r", "e", "w0", [0])
        await insert_metric(db, job.job_key, job.attempt, 1, {"loss": 1.0})
        await finish_job(db, "r", "e", success=False, exit_code=1, elapsed=1.0)
        await retry_job(db, "r", "e")
        await dispatch_job(db, "r", "e", "w0", [0])
        assert await get_metrics_for_run(db, "r", "e") == []
        await db.close()
    asyncio.run(run())


def test_damaged_metric_rows_are_skipped():
    assert parse_metric_rows([(1, '{"a": 1}'), (2, "not json"), (3, b"not zlib")]) == [{"a": 1, "step": 1}]


def test_a_node_that_reported_is_no_longer_active_on_its_worker():
    async def run():
        db = await _db()
        await insert_job(db, run_id="r", experiment_id="e", command=["x"], nodes_per_run=2)
        await dispatch_job(db, "r", "e", "w0", [0])
        await insert_job_nodes(db, "r", "e", [(0, "w0", [0]), (1, "w1", [0])])
        await mark_job_node_result(db, "r", "e", "w1", True, 5.0)
        assert [j.run_id for j in await list_active_jobs(db, "w1")] == []
        assert [j.run_id for j in await list_active_jobs(db, "w0")] == ["r"]
        await db.close()
    asyncio.run(run())


def test_a_cancelled_run_has_a_finish_time():
    async def run():
        db = await _db()
        await insert_job(db, run_id="r", experiment_id="e", command=["x"])
        await dispatch_job(db, "r", "e", "w0", [0])
        [job] = await cancel_jobs(db, [("e", "r")], why="by hand")
        assert job.finish_time is not None and job.elapsed is not None and job.reason == "by hand"
        await db.close()
    asyncio.run(run())


def test_marking_a_job_pending_clears_its_last_dispatch():
    async def run():
        db = await _db()
        await insert_job(db, run_id="r", experiment_id="e", command=["x"])
        await dispatch_job(db, "r", "e", "w0", [0])
        await finish_job(db, "r", "e", success=False, exit_code=1, elapsed=1.0, reason="boom")
        job = await update_job_status(db, "r", "e", "pending")
        assert (job.worker_id, job.finish_time, job.exit_code, job.reason) == (None, None, None, None)
        await db.close()
    asyncio.run(run())


def test_malformed_skip_rules_do_not_break_result_handling():
    async def run():
        db = await _db()
        await db.execute("UPDATE experiments SET skip_rules = '[]', singular_dims = 'oops' WHERE experiment_id = 'e'")
        await db.commit()
        await insert_job(db, run_id="r", experiment_id="e", command=["x"])
        assert await apply_result_rules(db, "e", "r", True) == []
        await db.close()
    asyncio.run(run())


def test_the_writer_drains_queued_writes():
    async def run():
        db = await _db()
        writer = DbWriter(db)
        task = asyncio.create_task(writer.run())
        pending = asyncio.ensure_future(writer.insert_job(run_id="r", experiment_id="e", command=["x"]))
        await asyncio.sleep(0)  # let it reach the queue, as a write at shutdown already has
        assert await writer.drain(timeout=5.0)
        assert pending.done()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await db.close()
    asyncio.run(run())


# ── Worker ───────────────────────────────────────────────────────────────────


def _result(sock, run_id, attempt, timeout=30):
    deadline = time.time() + timeout
    while True:
        assert time.time() < deadline, f"no result for {run_id} attempt {attempt}"
        msg = decode(read_msg(sock))
        if isinstance(msg, MsgResult) and msg.run_id == run_id and msg.attempt == attempt:
            return msg


def test_an_old_final_cleanup_keeps_a_newer_finished_attempt(worker):  # noqa: F811
    scratch, sock = worker
    sock.sendall(encode(MsgRun(command=["true"], run_id="r", experiment="e", attempt=1)))
    _result(sock, "r", 1)
    sock.sendall(encode(MsgRun(command=["sh", "-c", "echo two"], run_id="r", experiment="e", attempt=2)))
    _result(sock, "r", 2)
    # Attempt 2 is finished but unsynced when attempt 1's final cleanup arrives.
    sock.sendall(encode(MsgCleanup(run_id="r", experiment="e", attempt=1, final=True)))
    time.sleep(0.5)
    assert os.path.isfile(os.path.join(scratch, "e", "r", "training.log"))


def test_a_child_holding_stdout_does_not_hold_the_result(worker):  # noqa: F811
    _, sock = worker
    start = time.time()
    sock.sendall(encode(MsgRun(command=["sh", "-c", "sleep 60 & echo spawned"],
                               run_id="r", experiment="e", attempt=1)))
    result = _result(sock, "r", 1, timeout=40)
    assert result.success and time.time() - start < 30


def test_artifacts_do_not_carry_over_between_attempts(worker):  # noqa: F811
    scratch, sock = worker
    art = os.path.join(scratch, "e", "r", "artifacts")
    sock.sendall(encode(MsgRun(command=["sh", "-c", f"touch {shlex.quote(art)}/old.txt"],
                               run_id="r", experiment="e", attempt=1)))
    _result(sock, "r", 1)
    assert os.path.exists(os.path.join(art, "old.txt"))
    sock.sendall(encode(MsgRun(command=["true"], run_id="r", experiment="e", attempt=2)))
    _result(sock, "r", 2)
    assert os.listdir(art) == []


# ── Follow-up decisions (2026-12-07) ─────────────────────────────────────────


def test_setup_command_runs_in_a_shell(worker):  # noqa: F811
    _, sock = worker
    sock.sendall(encode(MsgRun(command=["test", "-f", "made.txt"], setup_command="echo hi > made.txt && test -s made.txt",
                               run_id="r", experiment="e", attempt=1)))
    assert _result(sock, "r", 1).success


def test_a_removed_worker_stops_a_run_that_ignores_sigterm(tmp_path):
    from test_worker_cleanup import _worker, _started
    from mlsweep._shared import MsgShutdown, MsgStarted

    procs: list = []
    gen = _worker(tmp_path, tmp_path / "scratch", env={"MLSWEEP_WORKER_SHUTDOWN_GRACE": "1"}, procs=procs)
    _, sock = next(gen)
    code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(120)"
    sock.sendall(encode(MsgRun(command=[sys.executable, "-c", code], run_id="r", experiment="e", attempt=1)))
    pid = _recv(sock, MsgStarted).pid
    _started(sock, "r")
    sock.sendall(encode(MsgShutdown()))
    procs[0].wait(timeout=30)  # the worker exits after the grace...
    deadline = time.time() + 10
    while time.time() < deadline:  # ...and the run did not outlive it
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("the run survived its worker")
    gen.close()


async def _db_writer_state(tmp_path):
    db = await aiosqlite.connect(tmp_path / "m.db")
    await init_db(db)
    writer = DbWriter(db)
    task = asyncio.create_task(writer.run())
    state = ManagerState(output_dir=str(tmp_path / "out"))
    state.db_writer = writer
    return db, state, task


def test_failed_runs_settle_an_experiment_with_expected_jobs(tmp_path):
    from mlsweep._manager_db import get_experiment
    from mlsweep._manager_workers import _check_experiments_complete_locked

    async def run():
        db, state, task = await _db_writer_state(tmp_path)
        await create_experiment(db, experiment_id="e", name="e", campaign="c", expected_jobs=2)
        await upsert_worker(db, worker_id="w0", host="h", remote_dir="/")
        for rid, ok in (("a", True), ("b", False)):
            await insert_job(db, run_id=rid, experiment_id="e", command=["x"])
            await dispatch_job(db, rid, "e", "w0", [0])
            await finish_job(db, rid, "e", success=ok, exit_code=0 if ok else 1, elapsed=1.0)
        await _check_experiments_complete_locked(db, state, {"e"})
        assert (await get_experiment(db, "e")).status == "completed"
        task.cancel()
        await db.close()
    asyncio.run(run())


def test_the_scheduler_finds_an_experiment_whose_completion_was_missed(tmp_path):
    from mlsweep._manager_db import idle_running_experiments

    async def run():
        db = await _db()
        await insert_job(db, run_id="r", experiment_id="e", command=["x"])
        assert await idle_running_experiments(db) == set()  # a pending job: not idle
        await dispatch_job(db, "r", "e", "w0", [0])
        await finish_job(db, "r", "e", success=True, exit_code=0, elapsed=1.0)
        assert await idle_running_experiments(db) == {"e"}
        await db.close()
    asyncio.run(run())


def test_an_append_keeps_status_and_rules_and_adds_expected_runs():
    from mlsweep._manager_db import get_experiment, update_experiment_status

    async def run():
        db = await aiosqlite.connect(":memory:")
        await init_db(db)
        rules = {"lr": {"monotonic": "increasing", "singular": False, "_values": [1, 2]}}
        await create_experiment(db, experiment_id="e", name="e", campaign="c", expected_jobs=2,
                                max_concurrent=3, skip_rules=rules, singular_dims=["seed"])
        await update_experiment_status(db, "e", "paused")
        new_rules = {"lr": {"monotonic": None, "singular": False, "_values": [2, 3]},
                     "bs": {"monotonic": None, "singular": False, "_values": [8]}}
        exp = await create_experiment(db, experiment_id="e", name="e", campaign="c", expected_jobs=1,
                                      skip_rules=new_rules, singular_dims=["init"])
        assert (exp.status, exp.expected_jobs, exp.max_concurrent) == ("paused", 3, 3)
        assert json.loads(exp.singular_dims) == ["seed", "init"]
        merged = json.loads(exp.skip_rules)
        assert merged["lr"] == {"monotonic": "increasing", "singular": False, "_values": [1, 2, 3]}
        assert "bs" in merged
        await db.close()
    asyncio.run(run())


def test_a_run_whose_outputs_cannot_be_copied_fails_after_retries(tmp_path):
    from mlsweep import _manager_workers as mw
    from mlsweep._manager_db import get_job
    from mlsweep._manager_state import InFlightRun, WorkerConn

    async def run():
        db, state, task = await _db_writer_state(tmp_path)
        state.sync_retry_delays = (0.0, 0.0)
        await create_experiment(db, experiment_id="e", name="e", campaign="c")
        await upsert_worker(db, worker_id="w0", host="localhost", remote_dir="/")
        await insert_job(db, run_id="r", experiment_id="e", command=["x"])
        job = await dispatch_job(db, "r", "e", "w0", [0])
        scratch = tmp_path / "scratch"
        (scratch / "e" / "r" / "artifacts").mkdir(parents=True)
        (tmp_path / "out" / "e" / "r").mkdir(parents=True)
        (tmp_path / "out" / "e" / "r" / "artifacts").write_text("in the way")  # every copy fails
        wc = WorkerConn(worker_id="w0", host="localhost", port=0, scratch_dir=str(scratch))
        state.workers["w0"] = wc
        state.runs[("e", "r")] = InFlightRun.from_job(job, "w0", nodes={"w0": [0]})
        await mw._handle_result(db, state, wc, MsgResult(run_id="r", experiment="e", attempt=job.attempt,
                                                         success=True, elapsed=1.0, exit_code=0))
        done = await get_job(db, "r", "e")
        assert done.status == "failed" and "could not be copied" in done.reason
        acks = []
        while not wc.send_queue.empty():
            acks.append(decode(wc.send_queue.get_nowait()[4:]))
        assert [(type(m), m.final) for m in acks] == [(MsgCleanup, False)]  # scratch kept
        task.cancel()
        await db.close()
    asyncio.run(run())

