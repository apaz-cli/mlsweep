"""Tests for the worker's MsgCleanup handler, and for runs whose scratch
directory disappears under them, against a real worker process."""

import os
import socket
import subprocess
import sys
import time

import pytest

from mlsweep._shared import (
    MsgCancel,
    MsgCleaned,
    MsgCleanup,
    MsgHello,
    MsgLog,
    MsgMetric,
    MsgResult,
    MsgRun,
    MsgWorkerHello,
    decode,
    encode,
    read_msg,
)

_TOKEN = "cleanup-token"


@pytest.fixture
def worker(tmp_path):
    """Start a worker on an ephemeral port; yield ``(scratch_dir, socket)`` after the hello."""
    yield from _worker(tmp_path, tmp_path / "scratch")


def _worker(tmp_path, scratch, env=None, procs=None):
    """Start a worker given *scratch*; yield the scratch dir its hello reports, and
    a connected socket.  The process is appended to *procs*, if given."""
    proc = subprocess.Popen(
        [sys.executable, "-m", "mlsweep.worker", "--port", "0",
         "--scratch-dir", str(scratch), "--token", _TOKEN, "--remote-dir", str(tmp_path)],
        stdout=subprocess.PIPE, text=True, env={**os.environ, **(env or {})},
    )
    if procs is not None:
        procs.append(proc)
    try:
        line = proc.stdout.readline()
        assert line.startswith("PORT="), line
        proc.port = int(line[5:])
        sock = _connect(proc.port)
        hello = _recv(sock, MsgWorkerHello)
        yield hello.scratch_dir, sock
        sock.close()
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def _connect(port):
    sock = socket.create_connection(("127.0.0.1", port), timeout=10)
    sock.sendall(encode(MsgHello(token=_TOKEN, controller_id="test")))
    return sock


def _recv(sock, cls):
    """Read messages until a *cls* arrives (skipping GPU stats, pings, ...)."""
    while True:
        payload = read_msg(sock)
        assert payload is not None, f"connection closed before {cls}"
        msg = decode(payload)
        if isinstance(msg, cls):
            return msg


def _cleanup(sock, experiment, run_id, final):
    sock.sendall(encode(MsgCleanup(run_id=run_id, experiment=experiment, final=final)))
    ack = _recv(sock, MsgCleaned)
    assert (ack.experiment, ack.run_id) == (experiment, run_id)


def _make_run_dir(scratch, experiment, run_id):
    d = os.path.join(scratch, experiment, run_id)
    os.makedirs(os.path.join(d, "artifacts"))
    open(os.path.join(d, "training.log"), "w").close()
    return d


def test_cleanup_final_deletes_scratch(worker):
    scratch, sock = worker
    run_dir = _make_run_dir(scratch, "exp_1", "run_1")
    _cleanup(sock, "exp_1", "run_1", final=True)
    assert not os.path.exists(run_dir)
    assert os.listdir(os.path.join(scratch, ".trash")) == []  # moved there, then deleted


def test_a_failed_setup_frees_the_runs_workspace(worker):
    scratch, sock = worker
    sock.sendall(encode(MsgRun(
        command=["true"], run_id="bad_setup", experiment="e",
        files={"big.txt": "x" * 1000}, setup_command=["sh", "-c", "exit 3"])))
    result, _ = _result_and_log(sock, "bad_setup")
    assert not result.success
    run_dir = os.path.join(scratch, "e", "bad_setup")
    assert not os.path.exists(os.path.join(run_dir, "workspace"))
    assert os.path.exists(os.path.join(run_dir, "training.log"))  # kept for the manager


def test_cleanup_midrun_keeps_scratch(worker):
    scratch, sock = worker
    run_dir = _make_run_dir(scratch, "exp_1", "run_1")
    _cleanup(sock, "exp_1", "run_1", final=False)
    assert os.path.isdir(run_dir)


def test_cleanup_final_deletes_a_nested_run_dir(worker):
    """Run ids from option values may hold '/', which nests the run's dir."""
    scratch, sock = worker
    run_dir = _make_run_dir(scratch, "exp_1", "lr/0.001")
    sibling = _make_run_dir(scratch, "exp_1", "lr/0.01")
    _cleanup(sock, "exp_1", "lr/0.001", final=True)
    assert not os.path.exists(run_dir)
    assert os.path.isdir(sibling)
    _cleanup(sock, "exp_1", "lr/0.01", final=True)
    # The empty parent the nesting made goes too; the experiment dir stays.
    assert os.listdir(os.path.join(scratch, "exp_1")) == []


def test_cleanup_never_deletes_the_experiment_dir(worker):
    scratch, sock = worker
    run_dir = _make_run_dir(scratch, "exp_1", "run_1")
    for run_id in ("", ".", "run_1/.."):
        _cleanup(sock, "exp_1", run_id, final=True)
    assert os.path.isdir(run_dir)


def test_cleanup_rejects_traversal(worker, tmp_path):
    scratch, sock = worker
    outside = tmp_path / "outside"
    run_dir = _make_run_dir(tmp_path, "outside", "run_1")
    _cleanup(sock, "../outside", "run_1", final=True)
    assert os.path.isdir(outside)
    assert os.path.isdir(run_dir)


# ── Failures after a run is accepted ───────────────────────────────────────────
#
# A run may fail in setup or after its processes exit, but the worker must still
# report a result; otherwise the job stays dispatched or running forever.  This
# happens, for one, when another worker sharing the scratch root (or someone
# cleaning /tmp) deletes the run's directory while it runs.


def _result_and_log(sock, run_id, timeout=30):
    """The run's MsgResult and log text.  GPU stats keep arriving whether or not
    a result ever does, so the wait is bounded by a deadline."""
    log = []
    deadline = time.time() + timeout
    while True:
        assert time.time() < deadline, f"no result for {run_id} within {timeout}s"
        payload = read_msg(sock)
        assert payload is not None, "connection closed before the result"
        msg = decode(payload)
        if isinstance(msg, MsgResult) and msg.run_id == run_id:
            return msg, "".join(log)
        if isinstance(msg, MsgLog) and msg.run_id == run_id:
            log.append(msg.data)


def test_setup_failure_is_reported_when_the_run_dir_is_gone(worker):
    scratch, sock = worker
    run_dir = os.path.join(scratch, "e", "setup_gone")
    sock.sendall(encode(MsgRun(
        command=["true"], run_id="setup_gone", experiment="e",
        setup_command=["sh", "-c", f"rm -rf {run_dir}; exit 3"])))
    result, log = _result_and_log(sock, "setup_gone")
    assert not result.success
    assert "run setup failed" in log


def test_result_is_reported_when_returning_files_fails(worker):
    """A return_files entry that cannot be copied is noted in the log; the run
    keeps its own exit status and its result is still sent."""
    _, sock = worker
    sock.sendall(encode(MsgRun(
        command=["true"], run_id="bad_return", experiment="e",
        files={"main.py": ""}, return_files=["../../escape.txt"])))
    result, log = _result_and_log(sock, "bad_return")
    assert result.success
    assert "could not return '../../escape.txt'" in log


def test_metrics_arrive_when_the_scratch_path_is_too_long_for_a_socket(tmp_path):
    """The loggers' unix socket normally lives in the scratch dir; a path past the
    socket address limit (about 108 bytes) must not cost the runs their metrics."""
    scratch = tmp_path / ("x" * 120)
    gen = _worker(tmp_path, scratch)
    _, sock = next(gen)
    try:
        sock.sendall(encode(MsgRun(
            command=[sys.executable, "-c",
                     "from mlsweep.logger import MLSweepLogger\n"
                     "with MLSweepLogger() as lg: lg.log({'loss': 1.5}, step=3)"],
            run_id="m", experiment="e")))
        deadline = time.time() + 30
        metrics = []
        while True:
            assert time.time() < deadline, "no result within 30s"
            msg = decode(read_msg(sock))
            if isinstance(msg, MsgMetric) and msg.run_id == "m":
                metrics.append((msg.step, msg.data))
            if isinstance(msg, MsgResult) and msg.run_id == "m":
                break
        assert msg.success and metrics == [(3, {"loss": 1.5})]
    finally:
        gen.close()


def test_two_workers_given_one_scratch_dir_keep_their_runs_apart(tmp_path):
    """The second worker on a scratch dir claims a subdirectory and reports it in
    its hello, so the manager looks for that worker's runs there."""
    scratch = tmp_path / "shared"
    first, second = _worker(tmp_path, scratch), _worker(tmp_path, scratch)
    try:
        dirs = [next(first)[0], next(second)[0]]
        assert dirs[0] == str(scratch)
        assert os.path.dirname(dirs[1]) == str(scratch) and os.path.basename(dirs[1]).startswith(".worker-")
    finally:
        first.close()
        second.close()



# ── Stopping a run ─────────────────────────────────────────────────────────────


def _started(sock, run_id, timeout=30):
    deadline = time.time() + timeout
    while True:
        assert time.time() < deadline, f"{run_id} did not start within {timeout}s"
        msg = decode(read_msg(sock))
        if isinstance(msg, MsgLog) and msg.run_id == run_id and "ready" in msg.data:
            return


def test_a_cancel_with_kill_after_kills_a_run_that_ignores_sigterm(worker):
    _, sock = worker
    script = ("import signal, sys, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
              "print('ready', flush=True)\ntime.sleep(120)\n")
    sock.sendall(encode(MsgRun(command=[sys.executable, "-c", script], run_id="stubborn", experiment="e")))
    _started(sock, "stubborn")
    t0 = time.time()
    sock.sendall(encode(MsgCancel(run_id="stubborn", experiment="e", kill_after=0.5)))
    result, _ = _result_and_log(sock, "stubborn")
    assert not result.success and result.exit_code == -9
    assert time.time() - t0 < 20


def test_a_cancelled_run_that_exits_on_sigterm_is_not_killed(worker):
    _, sock = worker
    script = ("import signal, sys, time\n"
              "signal.signal(signal.SIGTERM, lambda *a: (print('saved', flush=True), sys.exit(7)))\n"
              "print('ready', flush=True)\ntime.sleep(120)\n")
    sock.sendall(encode(MsgRun(command=[sys.executable, "-c", script], run_id="polite", experiment="e")))
    _started(sock, "polite")
    sock.sendall(encode(MsgCancel(run_id="polite", experiment="e", kill_after=30)))
    result, log = _result_and_log(sock, "polite")
    assert result.exit_code == 7 and "saved" in log


def test_a_stop_reaches_the_processes_a_run_started(worker, tmp_path):
    """A wrapper (torchrun, a shell script) is not the process doing the work.
    Its children hold the log pipe open, so killing only the wrapper would
    leave the run in flight forever."""
    _, sock = worker
    pidfile = tmp_path / "child.pid"
    child = ("import signal, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
             "time.sleep(120)\n")
    script = (f"{sys.executable} -c '{child}' & echo $! > {pidfile}; echo ready; wait")
    sock.sendall(encode(MsgRun(command=["sh", "-c", script], run_id="wrapped", experiment="e")))
    _started(sock, "wrapped")
    child_pid = int(pidfile.read_text())
    sock.sendall(encode(MsgCancel(run_id="wrapped", experiment="e", kill_after=0.5)))
    result, _ = _result_and_log(sock, "wrapped", timeout=20)
    assert not result.success
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)


# ── A manager that goes away ───────────────────────────────────────────────────


def _finish_and_disconnect(tmp_path, grace, *, ack):
    """Run one job to its result, optionally ack it, then drop the connection.
    Returns the worker process and its generator, whose close() stops it."""
    procs = []
    gen = _worker(tmp_path, tmp_path / "scratch", env={"MLSWEEP_WORKER_UNACKED_GRACE": str(grace)},
                  procs=procs)
    _, sock = next(gen)
    sock.sendall(encode(MsgRun(command=["true"], run_id="done", experiment="e")))
    result, _ = _result_and_log(sock, "done")
    assert result.success
    if ack:
        _cleanup(sock, "e", "done", final=True)
    sock.close()
    return procs[0], gen


def test_a_worker_holding_an_unacked_result_waits_for_the_manager(tmp_path):
    """A manager that restarts before acking a result must still find it in the
    hello.  Otherwise it would count the run as lost and run it again."""
    proc, gen = _finish_and_disconnect(tmp_path, 60, ack=False)
    try:
        time.sleep(2)
        assert proc.poll() is None, "the worker exited holding a result"
        sock = _connect(proc.port)
        hello = _recv(sock, MsgWorkerHello)
        assert [(r["experiment"], r["run_id"]) for r in hello.completed] == [("e", "done")]
        sock.close()
    finally:
        gen.close()


def test_a_worker_gives_up_on_its_unacked_results_after_the_grace(tmp_path):
    proc, gen = _finish_and_disconnect(tmp_path, 1, ack=False)
    try:
        proc.wait(timeout=20)
    finally:
        gen.close()


def test_a_worker_with_nothing_held_exits_when_the_manager_leaves(tmp_path):
    proc, gen = _finish_and_disconnect(tmp_path, 60, ack=True)
    try:
        proc.wait(timeout=20)
    finally:
        gen.close()


def test_cancelling_an_old_attempt_keeps_the_newer_one_waiting_for_it(worker):
    """After a reconnect the manager cancels a stale report of attempt 1.  The
    attempt 2 deferred behind it must still run once attempt 1 is gone."""
    _, sock = worker
    sock.sendall(encode(MsgRun(command=["sh", "-c", "echo ready; sleep 120"],
                               run_id="r", experiment="e", attempt=1)))
    _started(sock, "r")
    sock.sendall(encode(MsgRun(command=["true"], run_id="r", experiment="e", attempt=2)))
    sock.sendall(encode(MsgCancel(run_id="r", experiment="e", attempt=1)))
    results = {}
    deadline = time.time() + 30
    while 2 not in results:
        assert time.time() < deadline, f"attempt 2 never ran; results so far: {results}"
        msg = decode(read_msg(sock))
        if isinstance(msg, MsgResult) and msg.run_id == "r":
            results[msg.attempt] = msg.success
    assert results == {1: False, 2: True}


def test_a_bad_unacked_grace_falls_back_to_the_default(capsys):
    from mlsweep.worker import _DEFAULT_UNACKED_GRACE, _unacked_grace

    assert _unacked_grace({}) == _DEFAULT_UNACKED_GRACE
    assert _unacked_grace({"MLSWEEP_WORKER_UNACKED_GRACE": "30"}) == 30.0
    for bad in ("30m", "-5", "inf", "nan"):
        assert _unacked_grace({"MLSWEEP_WORKER_UNACKED_GRACE": bad}) == _DEFAULT_UNACKED_GRACE
        assert "not a number of seconds" in capsys.readouterr().err
