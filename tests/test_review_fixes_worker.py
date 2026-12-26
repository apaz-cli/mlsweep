"""Regression tests for the worker-area review fixes (worker, manager link, outputs, scratch)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from mlsweep import _outputs
from mlsweep._outputs import OutputFile


def _obj(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _store(*blobs: bytes):
    by_hash = {_obj(b): b for b in blobs}
    return lambda h: iter([by_hash[h]])


# ── 1. outputs: chained symlinks cannot escape the run's output dir ─────────


def test_chained_link_targets_are_refused():
    doc = {"v": 1, "files": [
        {"path": "artifacts/a", "link": "."},
        {"path": "artifacts/b", "link": "a/a/a/../../../.."},
    ]}
    with pytest.raises(ValueError):
        _outputs.parse_manifest(doc)


def test_entries_under_a_link_are_refused():
    data = b"x"
    doc = {"v": 1, "files": [
        {"path": "artifacts/a", "link": "."},
        {"path": "artifacts/a/escaped.txt", "size": 1, "chunks": [_obj(data)]},
    ]}
    with pytest.raises(ValueError):
        _outputs.parse_manifest(doc)


def test_leading_dotdot_links_still_work():
    files = _outputs.parse_manifest({"v": 1, "files": [
        {"path": "artifacts/sub/latest", "link": "../ckpt/step10.pt"},
        {"path": "artifacts/l2", "link": "./ckpt"},
    ]})
    assert [f.link for f in files] == ["../ckpt/step10.pt", "./ckpt"]


def test_materialize_never_writes_or_deletes_through_a_symlink(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "victim.txt").write_text("keep me")
    (outside / "victimdir").mkdir()
    (outside / "victimdir" / "f").write_text("keep me too")
    dest = tmp_path / "dest"
    (dest / "artifacts").mkdir(parents=True)
    # An earlier, unchecked state left a symlink below dest pointing outside.
    os.symlink(str(outside), dest / "artifacts" / "d")
    data = b"hello"
    # The old manifest (read with check_links off) listed files under d/.
    previous = [OutputFile(path="artifacts/d/victim.txt", size=1, chunks=(_obj(b"z"),))]
    files = [OutputFile(path="artifacts/d/victimdir", size=len(data), chunks=(_obj(data),))]
    res = _outputs.materialize(files, dest, iter_chunks=_store(data), previous=previous)
    assert res.written == 1
    # The symlink was replaced by a real dir; nothing outside changed.
    assert (dest / "artifacts" / "d").is_dir() and not (dest / "artifacts" / "d").is_symlink()
    assert (dest / "artifacts" / "d" / "victimdir").read_bytes() == data
    assert (outside / "victim.txt").read_text() == "keep me"
    assert (outside / "victimdir" / "f").read_text() == "keep me too"


def test_removal_skips_paths_through_a_symlink(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "victim.txt").write_text("keep me")
    dest = tmp_path / "dest"
    (dest / "artifacts").mkdir(parents=True)
    # The run swapped its artifacts/d dir for a symlink between two syncs.
    os.symlink(str(outside), dest / "artifacts" / "d")
    previous = [OutputFile(path="artifacts/d/victim.txt", size=1, chunks=(_obj(b"z"),))]
    _outputs.materialize([], dest, iter_chunks=_store(), previous=previous)
    assert (outside / "victim.txt").read_text() == "keep me"


def test_dir_swapped_for_a_link_between_pushes(tmp_path):
    data = b"w"
    dest = tmp_path / "dest"
    first = [OutputFile(path="artifacts/d/f", size=1, chunks=(_obj(data),)),
             OutputFile(path="artifacts/x/f", size=1, chunks=(_obj(data),))]
    _outputs.materialize(first, dest, iter_chunks=_store(data))
    second = _outputs.parse_manifest({"v": 1, "files": [
        {"path": "artifacts/d", "link": "x"},
        {"path": "artifacts/x/f", "size": 1, "chunks": [_obj(data)]},
    ]})
    _outputs.materialize(second, dest, iter_chunks=_store(data), previous=first)
    assert os.readlink(dest / "artifacts" / "d") == "x"
    # Removing the old artifacts/d/f must not unlink artifacts/x/f through the link.
    assert (dest / "artifacts" / "x" / "f").read_bytes() == data


# ── 2. a handoff that cannot be read leaves its descriptors for the fallback ──


def _handoff_doc(server_fd: int, run_fd: int, **over):
    from mlsweep import worker
    doc = {
        "format": worker.HANDOFF_FORMAT, "fallback": [], "port": 1, "server_fd": server_fd,
        "port_lock_fd": None, "scratch_claim_fd": None, "scratch_dir": "/nonexistent",
        "ipc_sock_path": "/nonexistent/sock", "ipc_listen_fd": None, "health": {},
        "link": None, "ipc": [], "deferred": [], "held": [], "unacked": [], "push": [],
        "acked": [], "pushed_final": [],
        "runs": [{"key": ["e", "r"], "fd": run_fd, "partial": "", "exited": False, "rcs": [None],
                  "artifacts_path": "/x", "run_dir": "/x", "return_files": [],
                  "run_id": "r", "experiment": "e", "attempt": 1, "scratch_path": "/x",
                  "gpu_ids": [], "pids": [1 << 22], "log_seq": 0, "sent_seq": 0}],
    }
    doc.update(over)
    return doc


@pytest.mark.parametrize("bad", ["link", "server_not_a_socket"])
def test_a_failed_restore_keeps_the_descriptors_open_and_inheritable(tmp_path, bad):
    import json
    import socket
    from mlsweep import worker

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()
    r, w = os.pipe()
    fds = [server.fileno(), r]
    for fd in fds:
        os.set_inheritable(fd, True)
    try:
        if bad == "link":
            # A field this code's _ManagerLink lacks: the old code had it.
            doc = _handoff_doc(server.fileno(), r, link={"base": "http://x", "token": "t", "worker_id": "w",
                                                         "max_file_bytes": 0, "new_field": 1})
        else:
            # Passes parsing, fails when the descriptor is adopted.
            doc = _handoff_doc(w, r)
            fds.append(w)
            os.set_inheritable(w, True)
        path = tmp_path / "handoff.json"
        path.write_text(json.dumps(doc))
        before = dict(worker._in_flight)
        with pytest.raises((TypeError, OSError)):
            worker._restore(str(path))
        assert worker._in_flight == before  # nothing of the run was taken on
        for fd in fds:
            os.fstat(fd)  # still open
            assert os.get_inheritable(fd), fd
    finally:
        server.close()
        for fd in (r, w):
            try:
                os.close(fd)
            except OSError:
                pass


# ── 3, 6, 14, 15: manager side ───────────────────────────────────────────────


def _decode_queue(wc):
    from mlsweep._shared import decode
    out = []
    while not wc.send_queue.empty():
        item = wc.send_queue.get_nowait()
        out.append(decode(item[4:]))
    return out


def test_a_detach_cancel_escalates_to_sigkill():
    import asyncio

    from mlsweep import _manager_workers as mw
    from mlsweep._manager_state import InFlightRun, ManagerState, WorkerConn

    async def go():
        state = ManagerState()
        wc = state.workers["w"] = WorkerConn(worker_id="w", host="h", port=0, status="connected")
        state.runs[("e", "r")] = InFlightRun(experiment_id="e", run_id="r", job_key=1, attempt=3,
                                             primary="w", nodes={"w": [0]})
        mw._detach_locked(state, [("e", "r")])
        [msg] = _decode_queue(wc)
        assert msg.kill_after == mw.STOP_GRACE_SECONDS > 0 and msg.attempt == 3

    asyncio.run(go())


def test_an_untracked_start_is_cancelled_once_per_interval():
    import asyncio

    from mlsweep import _manager_workers as mw
    from mlsweep._manager_state import WorkerConn
    from mlsweep._shared import MsgCancel, MsgStarted

    async def go():
        wc = WorkerConn(worker_id="wu", host="h", port=0, status="connected")
        started = MsgStarted(run_id="ghost", pid=5, experiment="e", attempt=2)
        assert mw._cancel_untracked(wc, started, now=1000.0)
        assert not mw._cancel_untracked(wc, started, now=1001.0)
        assert mw._cancel_untracked(wc, started, now=1000.0 + mw._UNTRACKED_CANCEL_EVERY)
        msgs = _decode_queue(wc)
        assert len(msgs) == 2 and all(isinstance(m, MsgCancel) for m in msgs)
        assert msgs[0].attempt == 2 and msgs[0].kill_after > 0

    asyncio.run(go())


def test_worker_numbers_are_checked():
    import asyncio

    from mlsweep import _manager_workers as mw
    from mlsweep._manager_state import WorkerConn
    from mlsweep._shared import MsgGpuStats, MsgWorkerHello

    hello = MsgWorkerHello(gpus=[0, 1, "<img>", True, 2.5, -1, 1], topo={"0,1": 3, "x": "<b>"},
                           resuming=[{"run_id": "r", "experiment": "e", "gpu_ids": ["<i>", 0], "pid": "x"},
                                     "junk", {"run_id": 1}],
                           scratch_dir=5, unhealthy_gpus=[[1]], unhealthy_reasons={"0": 7},
                           max_jobs_per_gpu="many", completed=None)
    mw._clean_hello(hello)
    assert hello.gpus == [0, 1] and hello.unhealthy_gpus == [] and hello.topo == {"0,1": 3}
    assert hello.resuming == [{"run_id": "r", "experiment": "e", "gpu_ids": [0], "pid": 0, "attempt": 0}]
    assert hello.completed == [] and hello.scratch_dir == "" and hello.max_jobs_per_gpu == 1
    assert hello.unhealthy_reasons == {"0": "7"}

    async def go():
        wc = WorkerConn(worker_id="w", host="h", port=0)
        stats = MsgGpuStats(stats=[{"gpu": 0, "util_pct": "<script>", "mem_used_mb": float("nan"),
                                    "mem_total_mb": 80, "name": "A" * 500},
                                   {"gpu": "1"}, {"util_pct": 3}, "x"],
                            scratch_disk={"free": "<b>", "total": 10})
        await mw._handle_gpu_stats(None, None, wc, stats)
        assert wc.gpu_stats == {0: {"gpu": 0, "util_pct": "<script>"[:200], "mem_total_mb": 80,
                                    "name": "A" * mw._MAX_STAT_TEXT}}
        assert wc.scratch_disk == {"total": 10}

    asyncio.run(go())
    assert mw._metric_int(5) == 5 and mw._metric_int(5.0) == 5
    assert mw._metric_int("5") is None and mw._metric_int(float("inf")) is None and mw._metric_int(1.5) is None
    assert mw._step_seconds(float("nan")) is None and mw._step_seconds(-1) is None and mw._step_seconds(0.5) == 0.5
    assert mw._total_steps(True) is None and mw._total_steps(100) == 100


def test_an_oversized_message_drops_the_connection():
    import asyncio
    import struct

    from mlsweep._shared import aread_msg

    async def go():
        reader = asyncio.StreamReader()
        reader.feed_data(struct.pack(">I", 1 << 31))
        with pytest.raises(ConnectionError):
            await aread_msg(reader)
        reader = asyncio.StreamReader()
        reader.feed_data(struct.pack(">I", 2) + b"{}")
        assert await aread_msg(reader) == b"{}"

    asyncio.run(go())


# ── 8. bundles and per-user temp dirs ────────────────────────────────────────


def test_a_bundle_is_used_only_if_its_files_match_its_id(tmp_path):
    from mlsweep import _worker_bundle

    b = _worker_bundle.build()
    root = tmp_path / "root"
    target = Path(_worker_bundle.unpack(b.data, str(root), b.id))
    assert _worker_bundle.verified(str(target), b.id)
    assert root.stat().st_mode & 0o777 == 0o700
    # Planted code: the id no longer matches, and the next unpack replaces it.
    (target / "mlsweep" / "worker.py").write_text("raise SystemExit('planted')\n")
    assert not _worker_bundle.verified(str(target), b.id)
    _worker_bundle.unpack(b.data, str(root), b.id)
    assert _worker_bundle.verified(str(target), b.id)
    assert "planted" not in (target / "mlsweep" / "worker.py").read_text()
    # A __pycache__ Python writes is not part of the content.
    (target / "mlsweep" / "__pycache__").mkdir(exist_ok=True)
    (target / "mlsweep" / "__pycache__" / "x.pyc").write_bytes(b"x")
    assert _worker_bundle.verified(str(target), b.id)


def test_private_dir_refuses_a_symlink_and_narrows_its_mode(tmp_path):
    from mlsweep import _worker_bundle

    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    with pytest.raises(OSError):
        _worker_bundle.private_dir(str(link))
    wide = tmp_path / "wide"
    wide.mkdir(mode=0o755)
    wide.chmod(0o755)
    _worker_bundle.private_dir(str(wide))
    assert wide.stat().st_mode & 0o777 == 0o700


def test_the_boot_script_refuses_a_planted_bundle(tmp_path):
    import subprocess
    import sys

    from mlsweep import _worker_bundle

    b = _worker_bundle.build()
    root = tmp_path / "root"
    cmd = _worker_bundle.remote_command(b.id, ["--version"], venv=sys.executable, root=str(root))
    target = root / b.id
    (target / "mlsweep").mkdir(parents=True)
    (target / _worker_bundle.COMPLETE).touch()
    (target / _worker_bundle.LAUNCHER).write_text("print('planted')\n")
    r = subprocess.run(["sh", "-c", cmd], input=b.data, capture_output=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert b"planted" not in r.stdout
    assert _worker_bundle.verified(str(target), b.id)


# ── 12, 13: scratch ──────────────────────────────────────────────────────────


def test_discarding_a_run_keeps_a_nested_runs_dir(tmp_path):
    from mlsweep import _scratch

    outer = tmp_path / "exp" / "a"
    inner = outer / "b"
    for d in (outer, inner):
        (d / "artifacts").mkdir(parents=True)
        (d / "training.log").write_text("x")
    trashed = _scratch.discard_run(str(tmp_path), str(outer))
    assert trashed is not None and os.path.isfile(os.path.join(trashed, "training.log"))
    assert (inner / "training.log").is_file() and (inner / "artifacts").is_dir()
    assert not (outer / "training.log").exists() and not (outer / "artifacts").exists()
    # With nothing nested, the whole dir goes.
    trashed = _scratch.discard_run(str(tmp_path), str(inner))
    assert trashed is not None and not inner.exists()


def test_remove_empty_dirs_asks_keep_under_the_guard(tmp_path):
    import contextlib

    from mlsweep import _scratch

    (tmp_path / "exp" / "empty" / "deeper").mkdir(parents=True)
    (tmp_path / "busy" / "e").mkdir(parents=True)
    held = []

    @contextlib.contextmanager
    def guard():
        held.append(True)
        try:
            yield
        finally:
            held.pop()

    asked = []

    def keep(experiment):
        asked.append((experiment, bool(held)))
        return experiment == "busy"

    _scratch.remove_empty_dirs(str(tmp_path), keep=keep, guard=guard)
    assert not (tmp_path / "exp").exists() and (tmp_path / "busy" / "e").is_dir()
    assert asked and all(under for _, under in asked)


# ── 9: a shutdown stops runs still setting up ────────────────────────────────


def test_stop_runs_marks_every_run_cancelled():
    from mlsweep import worker
    from mlsweep._shared import MsgRun

    rs = worker.RunState(run_id="setup", scratch_path="/nonexistent", gpu_ids=[], experiment="e9", attempt=1)
    key = ("e9", "setup")
    with worker._lock:
        worker._in_flight[key] = rs
        worker._deferred[key] = MsgRun(command=["true"], run_id="setup", experiment="e9", attempt=2)
    try:
        # It never leaves _in_flight here, so the wait runs out at once.
        worker._stop_runs(0.0)
        assert rs.cancelled and key not in worker._deferred
        with pytest.raises(worker._Cancelled):
            worker._check_cancelled(rs)
    finally:
        with worker._lock:
            worker._in_flight.pop(key, None)
            worker._deferred.pop(key, None)


# ── 16: master ports and push state ──────────────────────────────────────────


def test_master_port_skips_ports_other_runs_have_and_ports_in_use():
    from mlsweep import worker

    other = worker.RunState(run_id="o", scratch_path="/x", gpu_ids=[], experiment="e16", master_port=20005)
    me = worker.RunState(run_id="m", scratch_path="/x", gpu_ids=[], experiment="e16")
    with worker._lock:
        worker._in_flight[("e16", "o")] = other
    try:
        assert worker._pick_master_port(me, 20005, free=lambda p: p != 20006) == 20007
        assert me.master_port == 20007
        assert worker._pick_master_port(me, 29999, free=lambda p: True) == 29999
        assert worker._pick_master_port(me, 29999, free=lambda p: p != 29999) == 20000
    finally:
        with worker._lock:
            worker._in_flight.pop(("e16", "o"), None)


def test_forgetting_a_run_drops_its_push_records():
    from mlsweep import worker

    key = ("e16", "gone")
    with worker._lock:
        worker._acked.add((*key, 1))
        worker._pushed_final.add((*key, 2))
        worker._push_caches[key] = {}
        worker._forget_push_locked(key)
        assert not any(i[:2] == key for i in (*worker._acked, *worker._pushed_final))
        assert key not in worker._push_caches
        worker._acked.add((*key, 3))
        worker._push_caches[key] = {}
        worker._push_given_up_locked(key, 3)
        assert (*key, 3) not in worker._acked and key not in worker._push_caches


def test_scan_skips_nested_run_dirs(tmp_path):
    run = tmp_path / "a"
    (run / "artifacts" / "b").mkdir(parents=True)
    (run / "artifacts" / "b" / "training.log").write_text("not a's")
    (run / "artifacts" / "mine.txt").write_text("a's")
    paths = {f.path for f in _outputs.scan(str(run), {}, skip_dirs=["artifacts/b"])}
    assert paths == {"artifacts/mine.txt"}


# ── 4, 5, 6, 7, 10: a real worker ────────────────────────────────────────────


class _Worker:
    """A worker subprocess, and connections to it that act as its manager."""

    def __init__(self, tmp_path: Path) -> None:
        import subprocess
        import sys

        from conftest import _find_free_port

        self.tmp = tmp_path
        self.port = _find_free_port()
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "mlsweep.worker", "--token", "tok", "--port", str(self.port),
             "--no-device-probe", "--scratch-dir", str(tmp_path / "scratch"), "--remote-dir", str(tmp_path)],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "MLSWEEP_AUTO_ENV": "0",
                 "MLSWEEP_WORKER_SHUTDOWN_GRACE": "5"},
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        assert self.proc.stdout is not None
        assert self.proc.stdout.readline().strip() == f"PORT={self.port}"

    def connect(self):
        import socket

        from mlsweep._shared import MsgHello, MsgWorkerHello, decode, encode, read_msg

        s = socket.create_connection(("127.0.0.1", self.port), timeout=30)
        s.sendall(encode(MsgHello(token="tok", controller_id="manager")))
        hello = decode(read_msg(s))
        assert isinstance(hello, MsgWorkerHello)
        return s, hello

    @staticmethod
    def wait_for(sock, kind, timeout=30.0, pred=lambda m: True):
        import socket
        import time

        from mlsweep._shared import decode, read_msg

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            sock.settimeout(max(0.1, deadline - time.monotonic()))
            try:
                raw = read_msg(sock)
            except socket.timeout:
                break
            if raw is None:
                break
            msg = decode(raw)
            if isinstance(msg, kind) and pred(msg):
                return msg
        return None

    def close(self) -> None:
        import subprocess
        if self.proc.poll() is None:
            self.proc.kill()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie counts as gone: it is not running.
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def _wait_pidfile(path: Path, timeout: float = 30.0) -> int:
    import time
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            text = path.read_text().strip()
            if text:
                return int(text)
        except (OSError, ValueError):
            pass
        time.sleep(0.05)
    raise AssertionError(f"{path} never got a pid")


def _kill(pid: int) -> None:
    """SIGKILL *pid*, and its process group if it leads one (a rank does)."""
    import signal
    for kill in (os.killpg, os.kill):
        try:
            kill(pid, signal.SIGKILL)
        except OSError:
            pass


@pytest.fixture
def real_worker(tmp_path):
    w = _Worker(tmp_path)
    yield w
    w.close()


def test_what_a_finished_run_left_running_is_stopped(real_worker, tmp_path):
    from mlsweep._shared import MsgResult, MsgRun, encode

    pidfile = tmp_path / "left.pid"
    s, _ = real_worker.connect()
    s.sendall(encode(MsgRun(command=["sh", "-c", f"sleep 300 & echo $! > {pidfile}; exit 0"],
                            run_id="left", experiment="e4", attempt=1, remote_dir=str(tmp_path))))
    pid = _wait_pidfile(pidfile)
    try:
        assert real_worker.wait_for(s, MsgResult, 60) is not None
        assert not _alive(pid)
    finally:
        _kill(pid)


def test_a_setup_command_that_leaves_a_daemon_still_finishes(real_worker, tmp_path):
    from mlsweep._shared import MsgResult, MsgRun, encode

    pidfile = tmp_path / "daemon.pid"
    s, _ = real_worker.connect()
    s.sendall(encode(MsgRun(command=["true"], run_id="setup", experiment="e10", attempt=1,
                            remote_dir=str(tmp_path), setup_command=f"sleep 300 & echo $! > {pidfile}")))
    try:
        result = real_worker.wait_for(s, MsgResult, 60)
        assert result is not None and result.success, result
    finally:
        try:
            _kill(_wait_pidfile(pidfile, 5))
        except AssertionError:
            pass


def test_sigterm_stops_the_runs_before_the_worker_exits(real_worker, tmp_path):
    import signal

    from mlsweep._shared import MsgRun, MsgStarted, encode

    pidfile = tmp_path / "run.pid"
    s, _ = real_worker.connect()
    s.sendall(encode(MsgRun(command=["sh", "-c", f"echo $$ > {pidfile}; exec sleep 300"],
                            run_id="long", experiment="e5", attempt=1, remote_dir=str(tmp_path))))
    assert real_worker.wait_for(s, MsgStarted, 30) is not None
    pid = _wait_pidfile(pidfile)
    try:
        real_worker.proc.send_signal(signal.SIGTERM)
        real_worker.proc.wait(timeout=30)
        assert not _alive(pid)
    finally:
        _kill(pid)


def test_a_run_sent_on_a_connection_the_manager_left_is_not_started(real_worker, tmp_path):
    import time

    from mlsweep._shared import MsgRun, MsgStarted, encode

    marker = tmp_path / "ran"
    old, _ = real_worker.connect()
    new, _ = real_worker.connect()
    old.sendall(encode(MsgRun(command=["touch", str(marker)], run_id="stale", experiment="e6", attempt=1,
                              remote_dir=str(tmp_path))))
    time.sleep(2)
    assert not marker.exists()
    _, hello = real_worker.connect()
    assert not [r for r in hello.resuming if r["run_id"] == "stale"]
    newest, _ = real_worker.connect()
    newest.sendall(encode(MsgRun(command=["touch", str(marker)], run_id="fresh", experiment="e6", attempt=1,
                                 remote_dir=str(tmp_path))))
    assert real_worker.wait_for(newest, MsgStarted, 30) is not None


def test_a_waiting_attempt_is_in_the_hello(real_worker, tmp_path):
    from mlsweep._shared import MsgRun, MsgStarted, encode

    pidfile = tmp_path / "a1.pid"
    s, _ = real_worker.connect()
    # Attempt 1 ignores SIGTERM for a while, so attempt 2 waits for it.
    s.sendall(encode(MsgRun(command=["sh", "-c", f"echo $$ > {pidfile}; trap '' TERM; sleep 300"],
                            run_id="r", experiment="e7", attempt=1, remote_dir=str(tmp_path))))
    assert real_worker.wait_for(s, MsgStarted, 30) is not None
    pid = _wait_pidfile(pidfile)
    try:
        s.sendall(encode(MsgRun(command=["true"], run_id="r", experiment="e7", attempt=2, gpu_ids=[],
                                remote_dir=str(tmp_path))))
        import time
        time.sleep(1)
        _, hello = real_worker.connect()
        attempts = sorted(r["attempt"] for r in hello.resuming if r["run_id"] == "r")
        assert attempts == [1, 2], hello.resuming
        [waiting] = [r for r in hello.resuming if r["attempt"] == 2]
        assert waiting["pid"] == 0
    finally:
        _kill(pid)
