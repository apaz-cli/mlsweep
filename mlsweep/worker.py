#!/usr/bin/env python3
"""mlsweep worker process.

Executes training subprocesses, streams logs/metrics over a persistent TCP
connection to the controller, and manages a scratch directory.

Lifetime
--------
The manager sends MsgShutdown when it removes or updates the worker, after
taking its runs back.  The worker then stops its runs (SIGTERM, and SIGKILL
after MLSWEEP_WORKER_SHUTDOWN_GRACE seconds, default 120) and exits.  When
the manager goes away without one, the worker detects the TCP connection close:

  - If no runs are in flight, it exits immediately.
  - If runs are in flight, it keeps them running to completion and exits
    after the last run finishes.  This preserves work already in progress
    even when the controller dies unexpectedly.
  - Results the controller has not acknowledged keep the worker up for
    MLSWEEP_WORKER_UNACKED_GRACE seconds (default 1800) first, so a restarted
    controller can still collect them instead of running those jobs again.

SIGHUP is ignored so brief SSH disconnects do not kill the worker.

Invoked by the controller via SSH (or directly for local mode):
    python -m mlsweep.worker --token TOKEN --remote-dir /path/to/project

Startup behaviour:
  - Binds an ephemeral TCP port, prints PORT=N to stdout, and enters the
    accept loop.  The controller reads PORT=N and connects.
"""

import argparse
import dataclasses
import fcntl
import importlib.metadata
import json
import os
import queue
import select
import shutil
import signal
import socket
import hmac
import subprocess
import tarfile
import sys
import tempfile
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit
from urllib.request import urlopen

from mlsweep._shared import (
    DEFAULT_SCRATCH_DIR,
    MsgCancel,
    MsgCleaned,
    MsgCleanup,
    MsgGpuHealth,
    MsgGpuStats,
    MsgHello,
    MsgLog,
    MsgMetric,
    MsgPing,
    MsgPong,
    MsgReplay,
    MsgResult,
    MsgRun,
    MsgShutdown,
    MsgStarted,
    MsgHeartbeat,
    MsgSyncReq,
    MsgWorkerHello,
    LOG_CHUNK_BYTES,
    code_fingerprint,
    PROTOCOL_VERSION,
    _resolve_safe_subpath,
    safe_extract_tar,
    validate_experiment_dir,
    validate_run_id,
    decode,
    dist_master_port,
    encode,
    line_chunks,
    read_msg,
    same_attempt,
    set_color,
)
from mlsweep._snapshot import ObjectStore, fetch_object, is_snapshot_id, materialize, parse_manifest
from mlsweep._topology import _gpu_topology, probe_devices, visible_devices
from mlsweep import _env, _scratch

# Taken at import, so a worker reports the code it runs, not what is on disk later.
CODE_FINGERPRINT = code_fingerprint()

# ── Run state ──────────────────────────────────────────────────────────────────


@dataclasses.dataclass
class RunState:
    """A run this worker has accepted, from MsgRun until its result is recorded.

    Registered before setup (artifact download, setup_command) so that a cancel
    or a reconnect during setup sees the run.  ``pids`` stays empty until the
    training processes are spawned.
    """
    run_id: str
    scratch_path: str       # {scratch_dir}/{experiment}/{run_id}/
    gpu_ids: list[int]
    experiment: str
    attempt: int = 0        # the manager's dispatch count for the run (0 = not sent)
    pids: list[int] = dataclasses.field(default_factory=list)  # per-GPU; pids[0] is rank-0
    setup_proc: "subprocess.Popen[bytes] | None" = None
    cancelled: bool = False
    # Bytes of training.log written and sent to the manager, and the lines in between.
    log_seq: int = 0
    sent_seq: int = 0
    pending_log: list[bytes] = dataclasses.field(default_factory=list)
    log_fh: Any = None
    log_lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    # Open logger (IPC) connections of this run; its result waits for them to drain.
    ipc_conns: int = 0
    # The cached env the run uses, kept from being pruned while it runs.
    env_dir: str | None = None


# ── Connection state ────────────────────────────────────────────────────────────


@dataclasses.dataclass
class ConnState:
    sock: socket.socket
    send_queue: "queue.Queue[bytes | None]"
    closed: bool = False  # set by the write thread once it has stopped
    # Set by the read thread once the manager's side has ended.  The connection
    # no longer counts as open from then on, though the write thread may still
    # be draining (see _exit_if_orphaned).
    ending: bool = False
    # Set once MsgWorkerHello is queued.  The manager drops a connection whose first
    # message is anything else, so stats and run traffic wait for this.
    ready: bool = False


# ── Global worker state (protected by _lock) ───────────────────────────────────

_lock = threading.Lock()
# Runs are keyed by (experiment, run_id) because run names repeat across experiments.
RunKey = tuple[str, str]
_in_flight: dict[RunKey, RunState] = {}
# A newer attempt of a run whose previous attempt is still in flight (being
# stopped, or draining its loggers).  It starts once that attempt has finished,
# so two attempts never share the run's scratch directory.
_deferred: dict[RunKey, MsgRun] = {}
_connections: list[ConnState] = []
# Results the manager has not acknowledged yet (it acks with MsgCleanup).  A result
# sent while the manager is disconnected, or on a connection it has abandoned, would
# otherwise be lost; these are re-reported in every MsgWorkerHello as ``completed``.
_unacked_results: dict[RunKey, MsgResult] = {}
# How long a worker with no manager connected and nothing in flight stays up
# for a manager to collect its unacknowledged results (see _exit_if_orphaned).
_DEFAULT_UNACKED_GRACE = 1800.0


def _env_seconds(name: str, default: float, env: Mapping[str, str] = os.environ) -> float:
    """The env var *name* in seconds, or *default* if it is unset or not a number."""
    raw = env.get(name)
    if raw is None:
        return default
    try:
        seconds = float(raw)
    except ValueError:
        seconds = -1.0
    if not 0 <= seconds < float("inf"):
        print(f"{name}={raw!r} is not a number of seconds; using {default:g}", file=sys.stderr, flush=True)
        return default
    return seconds


def _unacked_grace(env: Mapping[str, str] = os.environ) -> float:
    """MLSWEEP_WORKER_UNACKED_GRACE in seconds, or the default if it is unset or not a number."""
    return _env_seconds("MLSWEEP_WORKER_UNACKED_GRACE", _DEFAULT_UNACKED_GRACE, env)


_UNACKED_GRACE = _unacked_grace()
_orphaned_at: float | None = None  # when the current wait began (time.monotonic())
_shutdown_event = threading.Event()
# Signalled when an IPC connection is attributed to its run or closes.
_ipc_cond = threading.Condition(_lock)
# IPC connections accepted but not yet attributed to a run (no message read yet).
_ipc_unclaimed = 0
# How long a finished run's result waits for its loggers' last messages.
_IPC_DRAIN_TIMEOUT = 10.0
_IPC_BARRIER = "barrier"  # not a logger message: see _drain_ipc

# Set by main() from CLI args
_scratch_dir: str = DEFAULT_SCRATCH_DIR
_remote_dir: str = ""
_token: str = ""
_MAX_HELLO_BYTES = 1 << 20
_HELLO_TIMEOUT_SECS = 30.0
_device_override: list[int] | None = None  # None = use all visible
_max_jobs_per_gpu: int = 1  # per-GPU packing cap reported to the manager (0 = unlimited)
_ipc_sock_path: str = ""  # set to the port-specific path at startup


# ── Artifact download serialisation ──────────────────────────────────────────

_artifact_locks: dict[str, threading.Lock] = {}
_artifact_lock_refs: dict[str, int] = {}

def _artifact_lock_for(artifact_id: str) -> threading.Lock:
    """Return a per-artifact lock so concurrent runs do not clobber downloads."""
    with _lock:
        lock = _artifact_locks.get(artifact_id)
        if lock is None:
            lock = threading.Lock()
            _artifact_locks[artifact_id] = lock
            _artifact_lock_refs[artifact_id] = 0
        _artifact_lock_refs[artifact_id] += 1
        return lock

def _artifact_lock_done(artifact_id: str) -> None:
    with _lock:
        refs = _artifact_lock_refs.get(artifact_id, 0)
        if refs <= 1:
            _artifact_locks.pop(artifact_id, None)
            _artifact_lock_refs.pop(artifact_id, None)
        else:
            _artifact_lock_refs[artifact_id] = refs - 1


# ── Wire I/O helpers ───────────────────────────────────────────────────────────




# ── Sending run traffic ───────────────────────────────────────────────────────


def _current_connection() -> "ConnState | None":
    """The most recently accepted connection that is still open.

    Run messages (started / log / result) go here rather than to the connection that
    dispatched the run: after a reconnect, the dispatching connection is one the
    manager no longer reads, and anything sent on it is silently lost."""
    live = _live_connections()
    return live[-1] if live else None


def _live_connections() -> "list[ConnState]":
    """Open connections whose MsgWorkerHello has been queued, oldest first.

    Anything sent to the manager goes through here: the manager drops a connection
    whose first message is not the hello."""
    with _lock:
        return [c for c in _connections if c.ready and not c.closed]


def _send_run_msg(data: bytes) -> None:
    conn = _current_connection()
    if conn is not None:
        conn.send_queue.put(data)


# ── Run logs ─────────────────────────────────────────────────────────────────
#
# A run's output is appended to its training.log and sent as chunks of whole
# lines, each carrying its exact byte range, so the manager can tell a gap (a
# chunk lost with a dropped connection) from a duplicate.  It asks for a
# replay from where its copy ends when it sees a gap.

_LOG_FLUSH_INTERVAL = 0.25


def _append_log(rs: RunState, raw: bytes) -> None:
    """Append whole lines to training.log; they are sent within _LOG_FLUSH_INTERVAL.

    The lines are sent even when training.log cannot be written, for example
    when the run's scratch directory was removed or the disk is full.  The file
    only backs replays, and failing here would kill the thread that reports the
    result.
    """
    with rs.log_lock:
        try:
            if rs.log_fh is None:
                rs.log_fh = open(os.path.join(rs.scratch_path, "training.log"), "ab", buffering=0)
            rs.log_fh.write(raw)
        except OSError:
            pass
        rs.log_seq += len(raw)
        rs.pending_log.append(raw)
        if rs.log_seq - rs.sent_seq >= LOG_CHUNK_BYTES:
            _flush_log_locked(rs)


def _log_msg(rs: RunState, start: int, raw: bytes) -> bytes:
    return encode(MsgLog(run_id=rs.run_id, experiment=rs.experiment, attempt=rs.attempt, start=start,
                         seq=start + len(raw), data=raw.decode("utf-8", errors="replace")))


def _flush_log_locked(rs: RunState) -> None:
    """Send the lines written since the last send.  Caller holds ``rs.log_lock``."""
    if rs.pending_log:
        _send_run_msg(_log_msg(rs, rs.sent_seq, b"".join(rs.pending_log)))
        rs.pending_log.clear()
        rs.sent_seq = rs.log_seq


def _close_log(rs: RunState) -> None:
    """Send what is left of the run's log and close training.log."""
    with rs.log_lock:
        _flush_log_locked(rs)
        if rs.log_fh is not None:
            try:
                rs.log_fh.close()
            except OSError:
                pass
            rs.log_fh = None


def _log_flush_thread() -> None:
    """Send every run's buffered log lines at least every _LOG_FLUSH_INTERVAL."""
    while not _shutdown_event.wait(_LOG_FLUSH_INTERVAL):
        with _lock:
            runs = list(_in_flight.values())
        for rs in runs:
            with rs.log_lock:
                _flush_log_locked(rs)


# ── Write thread (one per connection) ─────────────────────────────────────────


def _write_thread(conn: ConnState) -> None:
    """Drain send_queue and write bytes to socket.  None sentinel = stop."""
    while True:
        item = conn.send_queue.get()
        if item is None:
            break
        try:
            conn.sock.sendall(item)
        except OSError:
            break
    conn.closed = True
    with _lock:
        try:
            _connections.remove(conn)
        except ValueError:
            pass
    try:
        conn.sock.close()
    except OSError:
        pass


# ── Read thread (one per connection) ──────────────────────────────────────────


def _refuse_connection(conn: ConnState, reason: str) -> None:
    """Close a connection that failed the hello, and say why on stderr, which the manager relays."""
    try:
        peer = conn.sock.getpeername()[0]
    except OSError:
        peer = "unknown address"
    print(f"Refused a connection from {peer}: {reason}", file=sys.stderr, flush=True)
    conn.send_queue.put(None)


def _read_thread(conn: ConnState) -> None:
    """Read protocol messages from a controller connection and dispatch them."""
    # First message must be MsgHello.  Nothing has authenticated yet, so it gets
    # a size cap and a deadline; a stalled or oversized sender is dropped.
    try:
        conn.sock.settimeout(_HELLO_TIMEOUT_SECS)
    except OSError:
        conn.send_queue.put(None)
        return
    payload = read_msg(conn.sock, limit=_MAX_HELLO_BYTES)
    if not payload:
        conn.send_queue.put(None)
        return
    try:
        msg = decode(payload)
    except (ValueError, json.JSONDecodeError, TypeError):
        _refuse_connection(conn, "its first message could not be read")
        return
    if not isinstance(msg, MsgHello):
        _refuse_connection(conn, "its first message was not a hello")
        return
    if _token and not hmac.compare_digest(str(msg.token).encode(), _token.encode()):
        _refuse_connection(conn, "its token does not match this worker's --token")
        return
    try:
        conn.sock.settimeout(None)
    except OSError:
        conn.send_queue.put(None)
        return

    # Build and send MsgWorkerHello
    # GPU health comes from _probe_thread.  Wait a bounded time for GPUs it has not
    # finished with; those still unprobed go out as pending and a MsgGpuHealth
    # follows.
    gpus = _health.candidates()
    if _health.enabled:
        with _health.cond:
            if any(g not in _health.health for g in gpus):
                _health.wake.set()
                _health.cond.wait_for(lambda: all(g in _health.health for g in gpus),
                                      timeout=_HELLO_PROBE_WAIT)
    topo_internal = _gpu_topology()
    topo_wire: dict[str, int] = {
        f"{a},{b}": score for (a, b), score in topo_internal.items()
    }
    with _lock:
        resuming = [
            {
                "run_id": rs.run_id,
                "pid": rs.pids[0] if rs.pids else 0,
                "gpu_ids": list(rs.gpu_ids),
                "experiment": rs.experiment,
                "attempt": rs.attempt,
            }
            for rs in _in_flight.values()
        ]
        completed = [dataclasses.asdict(res) for res in _unacked_results.values()]
    # Health is read and the connection made ready under _health.cond, so a probe
    # result lands either in this hello or in a MsgGpuHealth sent on this connection.
    with _health.cond:
        usable, unhealthy, reasons, pending = _health.split_locked(gpus)
        hello_resp = MsgWorkerHello(
            gpus=usable,
            topo=topo_wire,
            resuming=resuming,
            scratch_dir=_scratch_dir,
            max_jobs_per_gpu=_max_jobs_per_gpu,
            completed=completed,
            unhealthy_gpus=unhealthy,
            unhealthy_reasons=reasons,
            pending_gpus=pending,
            protocol=PROTOCOL_VERSION,
            code=CODE_FINGERPRINT,
        )
        with _lock:
            conn.send_queue.put(encode(hello_resp))
            conn.ready = True

    # Main message loop
    while not _shutdown_event.is_set():
        payload = read_msg(conn.sock)
        if not payload:
            break
        try:
            msg = decode(payload)
        except (ValueError, json.JSONDecodeError, TypeError):
            continue
        _handle_msg(msg, conn)

    # Connection closed.  Signal the write thread to drain and exit.
    with _lock:
        conn.ending = True
    conn.send_queue.put(None)
    _exit_if_orphaned()


def _exit_if_orphaned(*, keep_results: bool = True) -> None:
    """Shut down once no manager is connected and no run is in flight.

    Called when a connection ends and when a run ends.  A connection counts as
    open until its read thread sets ``ending``, not until its write thread has
    drained, so a run that ends in between still sees it gone.  (A manager that
    reconnected closes its stale connection afterwards, and that must not stop
    the worker.)

    While results the manager never acknowledged are held (*keep_results*),
    the worker waits ``_UNACKED_GRACE`` seconds for a manager to connect and
    collect them from the hello.  Exiting at once would drop them, and a
    restarted manager would count those runs as lost and run them again.
    """
    global _orphaned_at
    with _lock:
        if _in_flight or any(not c.ending and not c.closed for c in _connections):
            return
        if keep_results and _unacked_results:
            _orphaned_at = time.monotonic()
            orphaned_at = _orphaned_at
        else:
            orphaned_at = None
    if orphaned_at is None:
        _shutdown_event.set()
        return

    def give_up() -> None:
        with _lock:
            stale = _orphaned_at != orphaned_at  # a later disconnect restarted the wait
        if not stale:
            _exit_if_orphaned(keep_results=False)

    timer = threading.Timer(_UNACKED_GRACE, give_up)
    timer.daemon = True
    timer.start()


# ── Message handlers ───────────────────────────────────────────────────────────


def _handle_msg(msg: Any, conn: ConnState) -> None:
    if isinstance(msg, MsgRun):
        key = (msg.experiment, msg.run_id)
        with _lock:
            current = _in_flight.get(key)
            if current is not None:
                if msg.attempt and msg.attempt != current.attempt:
                    _deferred[key] = msg  # started by _end_run once *current* is done
                # Otherwise a duplicate dispatch of the attempt already running.
                return
        _start_run(msg)
    elif isinstance(msg, MsgCancel):
        _handle_cancel(msg)
    elif isinstance(msg, MsgCleanup):
        _handle_cleanup(msg, conn)
    elif isinstance(msg, MsgReplay):
        _handle_replay(msg, conn)
    elif isinstance(msg, MsgShutdown):
        global _stop_runs_on_exit
        _stop_runs_on_exit = True  # removed on purpose: nothing of ours may outlive us
        _shutdown_event.set()
    elif isinstance(msg, MsgPing):
        if not conn.closed:
            conn.send_queue.put(encode(MsgPong()))


def _start_run(msg: MsgRun) -> None:
    """Register *msg*'s run as in flight and set it up on its own thread."""
    key = (msg.experiment, msg.run_id)
    with _lock:
        _unacked_results.pop(key, None)  # the manager has moved on to this attempt
        rs = _in_flight[key] = RunState(
            run_id=msg.run_id,
            scratch_path=os.path.join(_scratch_dir, msg.experiment, msg.run_id),
            gpu_ids=list(msg.gpu_ids),
            experiment=msg.experiment,
            attempt=msg.attempt,
        )
    t = threading.Thread(
        target=_handle_run, args=(msg, rs),
        daemon=True,
        name=f"setup-{msg.run_id}",
    )
    t.start()


def _end_run(rs: RunState, result: MsgResult) -> None:
    """Move a run from in flight to unacknowledged and send its result, then start
    the newer attempt that was waiting for it, if any.

    The move is one step, so a hello snapshot taken at any moment reports the
    run as either resuming or completed.
    """
    key = (rs.experiment, rs.run_id)
    with _lock:
        _in_flight.pop(key, None)
        _unacked_results[key] = result
        waiting = _deferred.pop(key, None)
    _send_run_msg(encode(result))
    if waiting is not None:
        _start_run(waiting)
    else:
        # The last run of a worker whose manager went away has ended.
        _exit_if_orphaned()


def _download_file(url: str, dest: str, timeout: int = 300) -> None:
    """Download a file from *url* to *dest* via HTTP GET."""
    with urlopen(url, timeout=timeout) as resp:
        with open(dest, "wb") as f:
            while True:
                chunk = resp.read(1 << 20)  # 1 MiB
                if not chunk:
                    break
                f.write(chunk)


# ── Code snapshots ────────────────────────────────────────────────────────────
#
# Each worker keeps the file contents its runs have used in <scratch>/.objects,
# keyed by hash, and fetches only what a new snapshot adds.  The cache is
# trimmed to MLSWEEP_OBJECT_CACHE_GB (default 20) after each run's code is
# written out, least recently used first, never touching that run's files.

_DEFAULT_OBJECT_CACHE_GB = 20.0


def _object_cache() -> ObjectStore:
    # Dot-prefixed so no experiment's scratch directory can have its name.
    return ObjectStore(os.path.join(_scratch_dir, ".objects"))


def _object_cache_limit() -> int:
    try:
        gb = float(os.environ.get("MLSWEEP_OBJECT_CACHE_GB", _DEFAULT_OBJECT_CACHE_GB))
    except ValueError:
        gb = _DEFAULT_OBJECT_CACHE_GB
    return int(max(gb, 0.0) * 1e9)


def _snapshot_urls(manifest_url: str) -> tuple[str, str]:
    """(manager base URL, query string with the token) from a snapshot's manifest URL."""
    parts = urlsplit(manifest_url)
    return f"{parts.scheme}://{parts.netloc}", parts.query


def _materialize_snapshot(msg: MsgRun, rs: RunState, workspace: str) -> None:
    """Write the run's code snapshot into *workspace*, fetching only missing objects."""
    base, query = _snapshot_urls(msg.artifact_url)
    with urlopen(msg.artifact_url, timeout=120) as resp:
        manifest = parse_manifest(json.loads(resp.read())["manifest"])
    cache = _object_cache()
    missing = {f.hash: f.size for f in manifest.files if not cache.has(f.hash)}
    if missing:
        _append_log(rs, f"[mlsweep] fetching {len(missing)} of {len(manifest.hashes())} code objects "
                        f"({sum(missing.values()) / 1e6:.1f} MB); the rest are cached on this worker\n".encode())

    def fetch(h: str) -> None:
        _check_cancelled(rs)
        fetch_object(cache, f"{base}/api/objects/{h}" + (f"?{query}" if query else ""), h)

    materialize(manifest, workspace, cache, fetch=fetch)
    total = sum(f.size for f in manifest.files)
    if total > _object_cache_limit():
        _append_log(rs, f"[mlsweep] this snapshot's code ({total / 1e9:.1f} GB) is larger than the "
                        f"worker's object cache (MLSWEEP_OBJECT_CACHE_GB); it is kept in full while "
                        f"in use, so the cache exceeds its limit\n".encode())
    # The cache only grows by fetching, so a run that fetched nothing has nothing to trim.
    if missing:
        try:
            cache.trim(_object_cache_limit(), keep=manifest.hashes())
        except OSError as exc:
            print(f"[worker] object cache trim failed: {exc}", file=sys.stderr, flush=True)



def _handle_run(msg: MsgRun, rs: RunState) -> None:
    """Set up the run, then spawn one training subprocess per GPU in its group."""
    try:
        _setup_and_spawn(msg, rs)
    except _Cancelled:
        _finish_unstarted(msg, rs, exit_code=-int(signal.SIGTERM))
    except Exception as exc:
        print(f"[worker] ERROR in run {msg.run_id}: {exc}", file=sys.stderr, flush=True)
        _append_log(rs, f"[mlsweep] run setup failed: {exc}\n".encode())
        _finish_unstarted(msg, rs, exit_code=-1)


class _Cancelled(Exception):
    """The run was cancelled before its training processes started."""


def _run_setup_proc(rs: RunState, cmd: "list[str] | str", cwd: str) -> None:
    """Run a setup step, streaming its output to training.log. Cancellable: a cancel
    signals its process group. Raises CalledProcessError on a nonzero exit."""
    with _lock:
        _check_cancelled_locked(rs)
        proc = rs.setup_proc = subprocess.Popen(
            cmd,
            shell=isinstance(cmd, str),
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # so a cancel can signal the whole group
        )
    assert proc.stdout is not None
    for line in proc.stdout:
        _append_log(rs, line)
    proc.wait()
    with _lock:
        rs.setup_proc = None
    _check_cancelled(rs)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


def _find_venv(cwd: str) -> str | None:
    """A ``.venv`` in the run's cwd, else in remote_dir."""
    for base in (cwd, _remote_dir):
        if base and os.path.isdir(os.path.join(base, ".venv", "bin")):
            return os.path.join(base, ".venv")
    return None


def _add_mlsweep_shim(env: dict[str, str], venv_dir: str, scratch_dir: str) -> None:
    """Let a run in the project's own *venv_dir* import this worker's mlsweep, if the venv has none.

    The shim (see ``_env.make_shim``) goes last on PYTHONPATH and only when the
    venv lacks mlsweep, so a version the project installs itself is never
    shadowed. The venv is left untouched. The default env gets the same link
    through a ``.pth`` file instead, since mlsweep owns that venv.

    The shim is shared by all runs, in the worker's *scratch_dir*.  Inside a
    run's own scratch it would be synced to the manager with the run's
    outputs.  Dot-prefixed, so no experiment's directory can have its name.
    """
    if _env.has_mlsweep(venv_dir):
        return
    shim = _env.make_shim(os.path.join(scratch_dir, ".mlsweep-shim"))
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (existing + os.pathsep if existing else "") + shim


def _auto_env_enabled() -> bool:
    """Whether the worker should build a default env.

    Off with MLSWEEP_AUTO_ENV=0. Also off when the worker was started inside a
    venv or conda env other than mlsweep's own: runs inherit that environment."""
    if os.environ.get("MLSWEEP_AUTO_ENV", "1").lower() in ("0", "false", "no", "off"):
        return False
    return not any(
        prefix and os.path.realpath(prefix) != os.path.realpath(sys.prefix)
        for prefix in (os.environ.get("VIRTUAL_ENV"), os.environ.get("CONDA_PREFIX"))
    )


def _default_env(rs: RunState, project_dir: str) -> str | None:
    """Build or reuse a venv from the project's dependency files (see mlsweep._env)."""
    if not _auto_env_enabled():
        return None
    spec = _env.detect(project_dir)
    if spec is None:
        _append_log(rs, b"[mlsweep] no .venv, pyproject.toml, requirements.txt or setup.py "
                        b"found; running with the worker's PATH\n")
        return None
    venv_dir = _env.ensure(
        spec, project_dir, rs.scratch_path,
        run=lambda cmd, cwd: _run_setup_proc(rs, cmd, cwd),
        log=lambda text: _append_log(rs, text.encode()),
    )
    if spec.cache_key is not None:
        rs.env_dir = venv_dir
    return venv_dir


def _finish_unstarted(msg: MsgRun, rs: RunState, exit_code: int) -> None:
    """Report a failed result for a run that never spawned its training processes."""
    _close_log(rs)
    _remove_workspace(rs.scratch_path)
    _end_run(rs, MsgResult(run_id=msg.run_id, experiment=msg.experiment, attempt=rs.attempt,
                           success=False, elapsed=0.0, exit_code=exit_code))


def _check_cancelled_locked(rs: RunState) -> None:
    if rs.cancelled:
        raise _Cancelled


def _check_cancelled(rs: RunState) -> None:
    with _lock:
        _check_cancelled_locked(rs)


def _setup_and_spawn(msg: MsgRun, rs: RunState) -> None:
    scratch_path = rs.scratch_path
    log_path = os.path.join(scratch_path, "training.log")
    metrics_path = os.path.join(scratch_path, "metrics.jsonl")
    artifacts_path = os.path.join(scratch_path, "artifacts")
    # Each attempt starts with no artifacts, as with its log and metrics: an
    # earlier attempt's files would otherwise be synced back as this one's.
    shutil.rmtree(artifacts_path, ignore_errors=True)
    os.makedirs(artifacts_path, exist_ok=True)

    # Create buffer files
    open(log_path, "w").close()
    open(metrics_path, "w").close()

    # Workspace creation from file payload
    if msg.files:
        workspace = os.path.join(scratch_path, "workspace")
        os.makedirs(workspace, exist_ok=True)
        for rel_path, content in msg.files.items():
            abs_path = _resolve_safe_subpath(workspace, rel_path)
            os.makedirs(os.path.dirname(abs_path), exist_ok=True)
            Path(abs_path).write_text(content, encoding="utf-8")
        cwd = workspace
    else:
        workspace = None
        remote_dir = msg.remote_dir or _remote_dir
        cwd = remote_dir

    # ── Code: a snapshot from the object cache, or a legacy tarball ──────────
    if msg.artifact_id and msg.artifact_url and is_snapshot_id(msg.artifact_id):
        if workspace is None:
            workspace = os.path.join(scratch_path, "workspace")
            os.makedirs(workspace, exist_ok=True)
        # Runs of one snapshot starting together fetch its objects once.
        try:
            with _artifact_lock_for(msg.artifact_id):
                _materialize_snapshot(msg, rs, workspace)
        finally:
            _artifact_lock_done(msg.artifact_id)
        cwd = workspace
    elif msg.artifact_id and msg.artifact_url:
        try:
            with _artifact_lock_for(msg.artifact_id):
                if workspace is None:
                    workspace = os.path.join(scratch_path, "workspace")
                    os.makedirs(workspace, exist_ok=True)
                tarball_url = msg.artifact_url
                tarball_path = os.path.join(scratch_path, "artifact.tar.gz")
                _download_file(tarball_url, tarball_path)
                try:
                    with tarfile.open(tarball_path, "r:gz") as tar:
                        safe_extract_tar(tar, workspace)
                finally:
                    try:
                        os.unlink(tarball_path)
                    except OSError:
                        pass
                cwd = workspace
        finally:
            _artifact_lock_done(msg.artifact_id)
    _check_cancelled(rs)

    # ── Optional setup command ───────────────────────────────────────────────
    if msg.setup_command:
        if workspace is None:
            workspace = os.path.join(scratch_path, "workspace")
            os.makedirs(workspace, exist_ok=True)
            cwd = workspace
        _run_setup_proc(rs, msg.setup_command, workspace)

    # ── RUN_FROM: working directory for the run ────────────────────────────
    # Resolve against the run's base cwd (the extracted workspace when a file
    # payload or artifact was shipped, otherwise remote_dir).  Relative paths
    # must stay within the base; absolute paths are used as-is.
    if msg.run_from:
        if os.path.isabs(msg.run_from):
            cwd = msg.run_from
        else:
            cwd = _resolve_safe_subpath(cwd, msg.run_from)

    # Build base env shared by all ranks
    device_str = ",".join(str(g) for g in msg.gpu_ids)
    base_env = {**os.environ, **msg.env}
    base_env["CUDA_VISIBLE_DEVICES"] = device_str
    base_env["HIP_VISIBLE_DEVICES"] = device_str
    base_env["MLSWEEP_RUN_DIR"] = artifacts_path
    base_env["MLSWEEP_RUN_NAME"] = msg.run_id
    base_env["EXP_EXPERIMENT"] = msg.experiment
    base_env["MLSWEEP_WORKER_SOCKET"] = _ipc_sock_path
    if workspace is not None:
        base_env["MLSWEEP_WORKSPACE"] = workspace
        existing = base_env.get("PYTHONPATH", "")
        base_env["PYTHONPATH"] = workspace + (os.pathsep + existing if existing else "")
    base_env.pop("EXP_SERVER", None)

    # Activate a venv: .venv in the cwd, then in remote_dir, else a default env
    # built from the project's dependency files.
    project_venv = _find_venv(cwd)
    venv_dir = project_venv or _default_env(rs, workspace or cwd)
    if venv_dir is not None:
        _old_path = base_env.get("PATH", os.environ.get("PATH", ""))
        base_env["PATH"] = os.path.join(venv_dir, "bin") + os.pathsep + _old_path
        base_env["VIRTUAL_ENV"] = venv_dir
        base_env.pop("PYTHONHOME", None)
    if project_venv is not None:
        _add_mlsweep_shim(base_env, project_venv, _scratch_dir)

    # Pre-compute dist env values if SET_DIST_ENV is requested
    _dist_base: dict[str, str] = {}
    _dist_node_rank = 0
    _dist_gpus_per_node = len(msg.gpu_ids)
    if msg.set_dist_env:
        nnodes = int(base_env.get("MLSWEEP_NNODES", "1"))
        _dist_node_rank = int(base_env.get("MLSWEEP_NODE_RANK", "0"))
        world_size = nnodes * _dist_gpus_per_node
        if nnodes > 1:
            master_addr = base_env["MLSWEEP_MASTER_ADDR"]
            master_port = base_env["MLSWEEP_MASTER_PORT"]
        else:
            master_addr = "localhost"
            master_port = str(dist_master_port(msg.experiment, msg.run_id))
        _dist_base = {
            "WORLD_SIZE": str(world_size),
            "MASTER_ADDR": master_addr,
            "MASTER_PORT": master_port,
        }

    _check_cancelled(rs)

    # Spawn one process per GPU rank (or one process for CPU-only runs)
    n_ranks = max(1, len(msg.gpu_ids))
    procs: list[subprocess.Popen[bytes]] = []
    pids: list[int] = []
    try:
        for rank in range(n_ranks):
            rank_env = {**base_env, "MLSWEEP_GPU_RANK": str(rank)}
            if msg.set_dist_env:
                rank_env["RANK"] = str(_dist_node_rank * _dist_gpus_per_node + rank)
                rank_env["LOCAL_RANK"] = str(rank)
                rank_env.update(_dist_base)
            proc = subprocess.Popen(
                msg.command,
                stdout=subprocess.PIPE if rank == 0 else subprocess.DEVNULL,
                stderr=subprocess.STDOUT if rank == 0 else subprocess.DEVNULL,
                env=rank_env,
                cwd=cwd,
                # Its own process group, so a stop reaches what it starts too
                # (torchrun's ranks, a shell script's python).
                start_new_session=True,
            )
            procs.append(proc)
            pids.append(proc.pid)
    except OSError as exc:
        _signal_ranks([p.pid for p in procs], signal.SIGKILL)
        raise RuntimeError(f"could not start {msg.command[0]!r}: {exc}") from exc

    # A cancel that raced with the spawn found no pids to signal; honour it now.
    with _lock:
        rs.pids = pids
        cancelled = rs.cancelled
    if cancelled:
        _signal_ranks(pids, signal.SIGTERM)

    _send_run_msg(encode(MsgStarted(run_id=msg.run_id, experiment=msg.experiment,
                                    attempt=rs.attempt, pid=pids[0])))

    t = threading.Thread(
        target=_run_thread,
        args=(procs, rs, artifacts_path, workspace or cwd, msg.return_files),
        daemon=True,
        name=f"run-{msg.run_id}",
    )
    t.start()


# After every rank has exited, how long rank 0's output is still read.  A child
# it left behind (a dataloader worker, a daemon) can hold the pipe open forever.
_OUTPUT_GRACE_SECONDS = 5.0


def _wait_for_ranks(
    procs: "list[subprocess.Popen[bytes]]", state: RunState, grace: float = _OUTPUT_GRACE_SECONDS,
) -> int:
    """Stream rank-0 stdout to the log until every rank exits; return the run's exit code.

    The run ends when its ranks do, not when the pipe closes: output is read
    for *grace* seconds more, then the pipe is left to whoever still holds it.
    """
    out = procs[0].stdout
    assert out is not None
    fd = out.fileno()
    partial = b""
    exited_at: float | None = None
    while True:
        ready, _, _ = select.select([fd], [], [], 0.2)
        if ready:
            chunk = os.read(fd, 65536)
            if not chunk:
                break  # EOF: nothing holds the pipe any more
            partial += chunk
            cut = partial.rfind(b"\n") + 1
            if cut or len(partial) >= LOG_CHUNK_BYTES:  # whole lines, or a very long one
                cut = cut or len(partial)
                _append_log(state, partial[:cut])
                partial = partial[cut:]
        if exited_at is None:
            if all(p.poll() is not None for p in procs):
                exited_at = time.monotonic()
        elif time.monotonic() - exited_at > grace:
            break
    if partial:
        _append_log(state, partial)
    _close_log(state)
    out.close()
    rcs = [p.wait() for p in procs]
    return next((rc for rc in rcs if rc != 0), 0)


def _run_thread(
    procs: "list[subprocess.Popen[bytes]]",
    state: RunState,
    artifacts_path: str,
    run_dir: str,
    return_files: list[str],
) -> None:
    """Monitor all per-GPU subprocesses: stream rank-0 logs, send MsgResult when all exit.

    A result is sent however monitoring ends.  If it fails, the run's processes
    are killed and the run is reported failed.  A thread that died here would
    leave the job running on the manager forever.
    """
    t0 = time.time()
    try:
        exit_code = _wait_for_ranks(procs, state)
    except Exception as exc:
        print(f"[worker] ERROR in run {state.run_id}: {exc}", file=sys.stderr, flush=True)
        _append_log(state, f"[mlsweep] lost track of the run: {exc}\n".encode())
        _close_log(state)
        _signal_ranks([p.pid for p in procs], signal.SIGKILL)
        for p in procs:
            try:
                p.wait()
            except OSError:
                pass
        exit_code = -1
    elapsed = time.time() - t0

    # Copy return_files into artifacts/ before rsync.
    # run_dir is the workspace (when files={...}) or the cwd (when files={}).
    for rel_path in return_files:
        try:
            src = _resolve_safe_subpath(run_dir, rel_path)
            if os.path.isfile(src):
                dst = _resolve_safe_subpath(artifacts_path, rel_path)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)
        except (OSError, ValueError, TypeError) as exc:
            _append_log(state, f"[mlsweep] could not return {rel_path!r}: {exc}\n".encode())
            _close_log(state)

    result = MsgResult(
        run_id=state.run_id,
        experiment=state.experiment,
        attempt=state.attempt,
        success=(exit_code == 0),
        elapsed=elapsed,
        exit_code=exit_code,
    )
    # The processes are gone, but their loggers' last metrics may still be unread
    # in the IPC sockets.  Record them before the result, which ends the run.
    try:
        _drain_ipc(state)
    except Exception as exc:  # the result must still be sent
        print(f"[worker] ERROR draining metrics of {state.run_id}: {exc!r}", file=sys.stderr, flush=True)

    _remove_workspace(state.scratch_path)
    _end_run(state, result)


def _remove_workspace(scratch_path: str) -> None:
    """Free a finished run's workspace (its copy of the code, a per-run venv);
    keep its log, metrics and artifacts for the manager to copy.

    Done while the run is still in flight, so a newer attempt never starts in a
    workspace that is about to be deleted.
    """
    for name in ("workspace", "venv"):
        path = os.path.join(scratch_path, name)
        if os.path.isdir(path) and not os.path.islink(path):
            _scratch.remove_tree(path)


def _handle_cleanup(msg: MsgCleanup, conn: ConnState) -> None:
    """Handle a cleanup request.

    The controller sends ``final=True`` once it has rsynced the run's
    artifacts, logs, and metrics into the persistent output directory, or once
    it has given the run up (cancelled, requeued, deleted), so the scratch
    directory is safe to delete at that point.  Mid-run syncs, and results
    whose outputs could not be copied, arrive with ``final=False`` and leave
    the scratch intact; ``_sweep_scratch`` removes it later.

    A cleanup naming an attempt applies to that attempt only.  It neither
    acknowledges another attempt's result nor deletes the directory of a newer
    attempt that is in flight.
    """
    key = (msg.experiment, msg.run_id)
    trashed = None
    with _lock:
        # Any MsgCleanup for a run means the manager has processed its result.
        unacked = _unacked_results.get(key)
        if unacked is not None and same_attempt(msg.attempt, unacked.attempt):
            del _unacked_results[key]
        current = _in_flight.get(key)
        newer_in_flight = current is not None and not same_attempt(msg.attempt, current.attempt)
        # A newer attempt that already finished waits in _unacked_results for its
        # sync; its files are in the same directory.
        unacked = _unacked_results.get(key)
        newer_in_flight |= unacked is not None and not same_attempt(msg.attempt, unacked.attempt)
        # Moved aside under the lock, so a newer attempt arriving now starts in
        # a fresh directory instead of one being deleted.
        if msg.final and msg.experiment and not newer_in_flight:
            trashed = _discard_run_dir_locked(msg.experiment, msg.run_id)
    if trashed is not None:
        _scratch.remove_tree(trashed)
        _remove_empty_parents(msg.experiment, msg.run_id)
    if not conn.closed:
        conn.send_queue.put(encode(MsgCleaned(run_id=msg.run_id, experiment=msg.experiment)))


def _run_dir_paths(experiment: str, run_id: str) -> tuple[str, str] | None:
    """(experiment dir, run dir) in the scratch dir, or None for names that would leave it.

    Both names come from the message, so they are checked to stay inside the
    scratch dir.  A run_id with ``/`` (from sweep option values) is nested.
    """
    try:
        exp_dir = _resolve_safe_subpath(_scratch_dir, validate_experiment_dir(experiment))
        run_dir = _resolve_safe_subpath(exp_dir, validate_run_id(run_id))
    except ValueError:
        return None
    if run_dir == exp_dir:
        return None
    return exp_dir, run_dir


def _discard_run_dir_locked(experiment: str, run_id: str) -> str | None:
    """Move a run's scratch dir to the trash; returns where it went, to delete it from there."""
    paths = _run_dir_paths(experiment, run_id)
    if paths is None or not os.path.isdir(paths[1]):
        return None
    return _scratch.discard(_scratch_dir, paths[1])


def _remove_empty_parents(experiment: str, run_id: str) -> None:
    """Remove the parents a nested run_id made, now that they may be empty."""
    paths = _run_dir_paths(experiment, run_id)
    if paths is None:
        return
    exp_dir, run_dir = paths
    parent = os.path.dirname(run_dir)
    while parent != exp_dir and os.path.commonpath([parent, exp_dir]) == exp_dir:
        try:
            os.rmdir(parent)  # only succeeds while empty
        except OSError:
            break
        parent = os.path.dirname(parent)


def _signal_ranks(pids: list[int], sig: int) -> None:
    """Send *sig* to each rank's process group.

    Each rank leads its own group, so this reaches the processes it started,
    even after the rank itself has exited.
    """
    for pid in pids:
        try:
            os.killpg(pid, sig)
        except OSError:
            pass


def _cancel_covers(cancel_attempt: int, attempt: int) -> bool:
    """Whether a cancel for *cancel_attempt* stops *attempt* (0 is unknown and matches)."""
    return not cancel_attempt or not attempt or attempt <= cancel_attempt


# ── Reclaiming scratch space ─────────────────────────────────────────────────
#
# A run's scratch dir normally goes when the manager acknowledges its result
# with final=True.  The sweep removes the rest, the dirs of runs this worker no
# longer holds whose files are older than MLSWEEP_SCRATCH_TTL (outputs the
# manager could not copy, runs of a worker that was killed or restarted).  It
# also empties the trash, trims the object cache, removes dead workers'
# .worker-<port> dirs and prunes cached envs unused for MLSWEEP_ENV_CACHE_TTL.
# It runs at startup and then every _SWEEP_INTERVAL seconds.  A TTL of 0
# turns its part off.

_DEFAULT_SCRATCH_TTL = 7 * 86400.0
_DEFAULT_ENV_CACHE_TTL = 30 * 86400.0
_SWEEP_INTERVAL = 3600.0
_INCOMING_TTL = 3600.0  # partial object downloads; a live one is written to continually


def _sweep_scratch(scratch_ttl: float, env_ttl: float, env_root: str | None, now: float) -> None:
    """Reclaim what no run of this worker uses any more (see above)."""
    if scratch_ttl > 0:
        def claim(key: RunKey, discard_it: Callable[[], object]) -> bool:
            with _lock:
                if key in _in_flight or key in _unacked_results or key in _deferred:
                    return False
                discard_it()
                return True

        for experiment, run_id in _scratch.sweep_runs(_scratch_dir, scratch_ttl, now=now, claim=claim):
            print(f"[worker] removed the scratch dir of {experiment}/{run_id}, unused for "
                  f"{scratch_ttl / 86400:g} days", file=sys.stderr, flush=True)

        def busy(experiment: str) -> bool:
            with _lock:
                return any(k[0] == experiment for k in (*_in_flight, *_unacked_results, *_deferred))

        _scratch.remove_empty_dirs(_scratch_dir, keep=busy)
        for path in _scratch.unclaimed_worker_dirs(_scratch_dir, scratch_ttl, now=now):
            print(f"[worker] removed {path}, left by a worker that is no longer running",
                  file=sys.stderr, flush=True)
    _scratch.empty_trash(_scratch_dir)

    cache = _object_cache()
    _scratch.remove_stale_files(str(cache.root), ".incoming-", _INCOMING_TTL, now=now)
    try:
        cache.trim(_object_cache_limit())
    except OSError as exc:
        print(f"[worker] object cache trim failed: {exc}", file=sys.stderr, flush=True)

    if env_ttl > 0 and env_root is not None:
        with _lock:
            in_use = [rs.env_dir for rs in _in_flight.values() if rs.env_dir]
        for env_dir in in_use:
            _env.touch(env_dir)
        for env_dir in _env.prune(env_root, env_ttl, now=now):
            print(f"[worker] removed the cached env {env_dir}, unused for {env_ttl / 86400:g} days",
                  file=sys.stderr, flush=True)


def _sweep_thread() -> None:
    scratch_ttl = _env_seconds("MLSWEEP_SCRATCH_TTL", _DEFAULT_SCRATCH_TTL)
    env_ttl = _env_seconds("MLSWEEP_ENV_CACHE_TTL", _DEFAULT_ENV_CACHE_TTL)
    while not _shutdown_event.is_set():
        try:
            _sweep_scratch(scratch_ttl, env_ttl, _env.cache_root(), time.time())
        except Exception as exc:  # a failed sweep must not take the worker down
            print(f"[worker] scratch sweep failed: {exc!r}", file=sys.stderr, flush=True)
        _shutdown_event.wait(_SWEEP_INTERVAL)


def _handle_cancel(msg: MsgCancel) -> None:
    """Cancel a run: SIGTERM its processes, or stop it before they start.

    The cancel stops ``msg.attempt`` and any earlier attempt, since the
    manager has already taken those back.  A later attempt waiting for the
    run is kept.  That happens when the manager cancels a stale report of
    the old attempt after a reconnect.
    """
    key = (msg.experiment, msg.run_id)
    with _lock:
        waiting = _deferred.get(key)
        if waiting is not None and _cancel_covers(msg.attempt, waiting.attempt):
            del _deferred[key]
        state = _in_flight.get(key)
        if state is None or not _cancel_covers(msg.attempt, state.attempt):
            return
        state.cancelled = True
        pids = list(state.pids)
        setup_proc = state.setup_proc
    if setup_proc is not None:
        try:
            os.killpg(setup_proc.pid, signal.SIGTERM)
        except OSError:
            pass
    _signal_ranks(pids, signal.SIGTERM)
    if msg.kill_after > 0:
        timer = threading.Timer(msg.kill_after, _kill_if_still_running, args=((msg.experiment, msg.run_id), state))
        timer.daemon = True
        timer.start()


# A worker told to shut down (MsgShutdown) stops its runs before it exits:
# SIGTERM, then SIGKILL for whatever is still running after the grace.  Its
# runs are in their own sessions, so they would otherwise outlive it, keep
# their GPUs, and run alongside the copies the manager requeued.
_SHUTDOWN_GRACE_SECONDS = _env_seconds("MLSWEEP_WORKER_SHUTDOWN_GRACE", 120.0)
_stop_runs_on_exit = False


def _stop_runs(grace: float) -> None:
    """SIGTERM every in-flight run, wait up to *grace* seconds, then SIGKILL the rest."""
    def groups() -> list[int]:
        with _lock:
            states = list(_in_flight.values())
        return [pid for rs in states for pid in
                [*rs.pids, *([rs.setup_proc.pid] if rs.setup_proc is not None else [])]]

    _signal_ranks(groups(), signal.SIGTERM)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        with _lock:
            if not _in_flight:
                return
        time.sleep(0.2)
    _signal_ranks(groups(), signal.SIGKILL)


def _kill_if_still_running(key: RunKey, state: RunState) -> None:
    """SIGKILL a cancelled run that outlived its grace period after the SIGTERM."""
    with _lock:
        if _in_flight.get(key) is not state:
            return  # it ended (or a later attempt took its place)
        pids = list(state.pids)
        setup_proc = state.setup_proc
    if setup_proc is not None:
        try:
            os.killpg(setup_proc.pid, signal.SIGKILL)
        except OSError:
            pass
    _signal_ranks(pids, signal.SIGKILL)


def _handle_replay(msg: MsgReplay, conn: ConnState) -> None:
    """Re-send a running run's log from the requested offset, and its metrics."""
    with _lock:
        state = _in_flight.get((msg.experiment, msg.run_id))
    if state is None:
        return
    t = threading.Thread(
        target=_replay_thread,
        args=(msg.run_id, state, msg.log_seq, conn),
        daemon=True,
        name=f"replay-{msg.run_id}",
    )
    t.start()


def _replay_thread(
    run_id: str,
    state: RunState,
    log_seq: int,
    conn: ConnState,
) -> None:
    """Re-send the log from *log_seq* on, and every metric line.

    The log is re-sent up to what was written so far, which supersedes the
    lines still waiting to be sent; later lines continue from there.
    """
    log_path = os.path.join(state.scratch_path, "training.log")
    metrics_path = os.path.join(state.scratch_path, "metrics.jsonl")

    with state.log_lock:
        try:
            with open(log_path, "rb") as f:
                f.seek(log_seq)
                missed = f.read(max(0, state.log_seq - log_seq))
        except OSError:
            missed = b""
        start = log_seq
        for chunk in line_chunks(missed):
            if not conn.closed:
                conn.send_queue.put(_log_msg(state, start, chunk))
            start += len(chunk)
        state.pending_log.clear()
        state.sent_seq = state.log_seq

        # Replay every metric line; the manager ignores steps it already has.
        try:
            with open(metrics_path, "rb") as f:
                while True:
                    raw = f.readline()
                    if not raw:
                        break
                    try:
                        rec: dict[str, Any] = json.loads(raw)
                        step = rec.get("step", 0)
                        data = {k: v for k, v in rec.items() if k != "step"}
                        if not conn.closed:
                            conn.send_queue.put(encode(MsgMetric(
                                run_id=run_id, experiment=state.experiment,
                                attempt=state.attempt, step=step, data=data,
                            )))
                    except json.JSONDecodeError:
                        pass
        except OSError:
            pass


# ── IPC thread (unix socket for logger.py) ─────────────────────────────────────


# Held open for the worker's lifetime: the flock on the scratch dir it claimed.
_scratch_claim: Any = None


def _claim_scratch_dir(base: str, port: int) -> str:
    """The scratch dir this worker keeps its runs in: *base*, or a subdirectory of
    it when another live worker already uses *base*.

    Run directories are named after the experiment and run only, so two workers
    sharing one (two workers on a machine, both nodes of a multi-node run, or
    two managers' workers) would extract into and delete each other's files.
    The manager learns the directory from the hello.  The subdirectory's name
    starts with a dot, so it can never be an experiment's directory in *base*.
    """
    global _scratch_claim
    own = os.path.join(base, f".worker-{port}")
    for root in (base, own):
        os.makedirs(root, exist_ok=True)
        claim = open(os.path.join(root, ".worker.lock"), "w")
        try:
            fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            claim.close()
            continue
        _scratch_claim = claim
        return root
    raise RuntimeError(f"another worker holds {base} and {own}")


def _ipc_socket_path(port: int) -> str:
    """Where the loggers' unix socket goes: in the scratch dir, unless that path
    is too long for a socket address (about 104 bytes on macOS, 108 on Linux).
    Then it goes in a short per-user directory under the system temp dir."""
    path = os.path.join(_scratch_dir, f".worker-{port}.sock")
    if len(os.fsencode(path)) < 100:
        return path
    short = os.path.join(tempfile.gettempdir(), f"mlsweep-{os.getuid()}")
    os.makedirs(short, mode=0o700, exist_ok=True)
    return os.path.join(short, f"worker-{port}.sock")


def _ipc_thread(sock_path: str) -> None:
    """Accept connections from training scripts and route metric/sync messages."""
    global _ipc_unclaimed
    try:
        os.unlink(sock_path)
    except OSError:
        pass

    ipc_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        try:
            ipc_sock.bind(sock_path)
        except OSError as exc:
            print(f"  WARNING  cannot listen for loggers at {sock_path}: {exc}; "
                  f"runs' metrics will not be recorded", file=sys.stderr, flush=True)
            return
        ipc_sock.listen(50)
        ipc_sock.settimeout(1.0)
        while not _shutdown_event.is_set():
            try:
                client, _ = ipc_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            # Counted here, not in its thread, so that _drain_ipc's barrier covers it.
            with _lock:
                _ipc_unclaimed += 1
            t = threading.Thread(
                target=_ipc_conn_thread, args=(client,), daemon=True
            )
            t.start()
    finally:
        ipc_sock.close()
        try:
            os.unlink(sock_path)
        except OSError:
            pass


def _ipc_conn_thread(sock: socket.socket) -> None:
    """Handle one IPC connection from a training script.

    The connection counts toward its run's ``ipc_conns`` from its first message
    until it closes, so the run's result is only sent once it has drained.
    """
    global _ipc_unclaimed
    claimed = False
    rs: RunState | None = None
    buf = b""
    try:
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line_bytes, buf = buf.split(b"\n", 1)
                line_bytes = line_bytes.strip()
                if not line_bytes:
                    continue
                try:
                    msg: dict[str, Any] = json.loads(line_bytes)
                except json.JSONDecodeError:
                    continue
                if msg.get("type") == _IPC_BARRIER:
                    sock.sendall(b"\n")
                    continue
                if not claimed:
                    with _ipc_cond:
                        claimed = True
                        _ipc_unclaimed -= 1
                        rs = _ipc_run_state_locked(msg)
                        if rs is not None:
                            rs.ipc_conns += 1
                        _ipc_cond.notify_all()
                _handle_ipc_msg(msg, rs)
    except OSError:
        pass
    finally:
        try:
            sock.close()
        except OSError:
            pass
        with _ipc_cond:
            if not claimed:
                _ipc_unclaimed -= 1
            elif rs is not None:
                rs.ipc_conns -= 1
            _ipc_cond.notify_all()


def _drain_ipc(state: RunState) -> None:
    """Wait until every logger message of this exited run has been handled.

    A logger's connection can still be in the listen backlog after its process
    exits, with its last metrics in it.  Connections are accepted in order, so
    once one made now has been answered, all the earlier ones are counted.
    """
    deadline = time.monotonic() + _IPC_DRAIN_TIMEOUT
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as barrier:
            barrier.settimeout(_IPC_DRAIN_TIMEOUT)
            barrier.connect(_ipc_sock_path)
            barrier.sendall(json.dumps({"type": _IPC_BARRIER}).encode() + b"\n")
            barrier.recv(1)
    except OSError:
        pass  # not listening, so there's nothing to wait for
    with _ipc_cond:
        _ipc_cond.wait_for(
            lambda: state.ipc_conns == 0 and _ipc_unclaimed == 0,
            timeout=max(0.0, deadline - time.monotonic()),
        )


def _ipc_run_state_locked(msg: dict[str, Any]) -> RunState | None:
    """The in-flight run an IPC message belongs to.  The caller holds ``_lock``."""
    run_id = msg.get("run_id", "")
    experiment = msg.get("experiment", "")
    if experiment:
        return _in_flight.get((experiment, run_id))
    # Loggers from older mlsweep versions send only the run name.
    return next((rs for rs in _in_flight.values() if rs.run_id == run_id), None)


def _handle_ipc_msg(msg: dict[str, Any], state: RunState | None) -> None:
    """Route an IPC message (metric or sync) from a training script.

    *state* is the run its connection was bound to by its first message.  A
    logger left over from an attempt that has been drained and replaced must
    not write into the next attempt's metrics, so it is dropped once *state*
    is no longer the in-flight run under its key.
    """
    run_id = msg.get("run_id", "")
    msg_type = msg.get("type")

    if state is None:
        return
    with _lock:
        if _in_flight.get((state.experiment, state.run_id)) is not state:
            return

    metrics_path = os.path.join(state.scratch_path, "metrics.jsonl")

    if msg_type == "metric":
        step = int(msg.get("step", 0))
        data: dict[str, Any] = msg.get("data", {})
        record: dict[str, Any] = {"step": step, **data}
        line = json.dumps(record) + "\n"
        try:
            with open(metrics_path, "a") as f:
                f.write(line)
        except OSError:
            pass
        secs = msg.get("step_seconds")
        total = msg.get("total_steps")
        _send_run_msg(encode(MsgMetric(
            run_id=run_id, experiment=state.experiment, attempt=state.attempt, step=step, data=data,
            step_seconds=float(secs) if isinstance(secs, (int, float)) and not isinstance(secs, bool) else None,
            total_steps=int(total) if isinstance(total, int) and not isinstance(total, bool) else None)))

    elif msg_type == "sync":
        _send_run_msg(encode(MsgSyncReq(run_id=run_id, experiment=state.experiment,
                                        attempt=state.attempt)))

    elif msg_type == "heartbeat":
        _send_run_msg(encode(MsgHeartbeat(run_id=run_id, experiment=state.experiment,
                                          attempt=state.attempt)))


# ── GPU stats polling ─────────────────────────────────────────────────────────


def _query_gpu_stats() -> list[dict[str, Any]]:
    """Return per-GPU utilization stats from nvidia-smi or rocm-smi."""
    if shutil.which("nvidia-smi"):
        try:
            r = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=index,utilization.gpu,memory.used,memory.total,name",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            if r.returncode == 0:
                stats: list[dict[str, Any]] = []
                for line in r.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) < 4:
                        continue
                    try:
                        stats.append({
                            "gpu": int(parts[0]),
                            "util_pct": int(parts[1]),
                            "mem_used_mb": int(parts[2]),
                            "mem_total_mb": int(parts[3]),
                            # Last, so a comma in a name cannot shift the numbers.
                            "name": ", ".join(parts[4:]),
                        })
                    except ValueError:
                        continue
                return stats
        except Exception:
            pass

    if shutil.which("rocm-smi"):
        try:
            r = subprocess.run(
                ["rocm-smi", "--showuse", "--showmeminfo", "vram", "--showproductname", "--json"],
                capture_output=True, text=True, timeout=5,
            )
            if r.returncode == 0:
                data = json.loads(r.stdout)
                stats = []
                for key, val in sorted(data.items()):
                    if not isinstance(val, dict):
                        continue
                    try:
                        gpu_id = int(key.lstrip("card"))
                        used_str = val.get("VRAM Total Used Memory (B)", "0")
                        total_str = val.get("VRAM Total Memory (B)", "0")
                        util_str = val.get("GPU use (%)", "0")
                        stats.append({
                            "gpu": gpu_id,
                            "util_pct": int(float(util_str)),
                            "mem_used_mb": int(int(used_str) / 1024 / 1024),
                            "mem_total_mb": int(int(total_str) / 1024 / 1024),
                            "name": str(val.get("Card Series") or val.get("Card series") or ""),
                        })
                    except (ValueError, KeyError):
                        continue
                return stats
        except Exception:
            pass

    return []


def _gpu_stats_thread() -> None:
    """Periodically poll GPU stats and broadcast to all manager connections."""
    while not _shutdown_event.wait(5.0):
        stats = _query_gpu_stats()
        # Not filtered to --devices: the manager can add GPUs to a live worker
        # (PATCH /api/workers/{id}/devices) and the UI needs stats for them at
        # once.  The UI only renders the GPUs the manager assigned.
        try:
            usage = shutil.disk_usage(_scratch_dir)
            disk = {"free": usage.free, "total": usage.total}
        except OSError:
            disk = {}
        if not stats and not disk:
            continue
        wire = encode(MsgGpuStats(stats=stats, scratch_disk=disk))
        for conn in _live_connections():
            if not conn.closed:
                try:
                    conn.send_queue.put_nowait(wire)
                except Exception:
                    pass


# ── GPU health probe ───────────────────────────────────────────────────────────
#
# A GPU can enumerate but fail every CUDA context creation (a fault pending reset),
# and jobs placed there die in their first .cuda() call.  _probe_thread checks each
# candidate GPU from worker start-up, off the hello path: the manager allows the
# hello only _HELLO_TIMEOUT (30s) and on a loaded host a round of probes can take
# longer.  The hello waits up to _HELLO_PROBE_WAIT for results, reports GPUs still
# being probed as pending, and a MsgGpuHealth follows whenever health changes.

_HELLO_PROBE_WAIT = 15.0
_REPROBE_INTERVAL = 300.0


class GpuHealth:
    """What the CUDA probe found for each GPU, and the thread that keeps it current.

    ``health``: absent = not probed yet, None = usable, str = why the GPU is
    excluded.  A GPU that passed is never probed again (it may be running our
    jobs); one that failed or timed out is probed every _REPROBE_INTERVAL, so a
    reset brings it back without a reconnect.  Guarded by ``cond``, which is
    taken before _lock, never after.

    *enabled* False trusts every GPU without probing (--no-device-probe).
    *candidates* lists the GPUs to offer and *probe* checks some of them
    (``probe_devices``).
    """

    def __init__(
        self,
        enabled: bool = True,
        candidates: Callable[[], list[int]] | None = None,
        probe: Callable[[list[int]], dict[int, str | None]] = probe_devices,
    ) -> None:
        self.enabled = enabled
        self.health: dict[int, str | None] = {}
        self.cond = threading.Condition()
        self.wake = threading.Event()  # set when a hello finds a GPU nobody has probed
        self.candidates = candidates or _candidate_gpus
        self.probe = probe

    def split_locked(self, gpus: list[int]) -> tuple[list[int], list[int], dict[str, str], list[int]]:
        """Split *gpus* into ``(usable, unhealthy, reasons, pending)``.  Holds ``cond``."""
        if not self.enabled:
            return list(gpus), [], {}, []
        usable: list[int] = []
        unhealthy: list[int] = []
        pending: list[int] = []
        reasons: dict[str, str] = {}
        for g in gpus:
            if g not in self.health:
                pending.append(g)
            elif (why := self.health[g]) is None:
                usable.append(g)
            else:
                unhealthy.append(g)
                reasons[str(g)] = why
        return usable, unhealthy, reasons, pending

    def run(self, shutdown: threading.Event, connections: Callable[[], list[ConnState]]) -> None:
        """Probe candidate GPUs that have not passed yet, and report changes to *connections*."""
        while not shutdown.is_set():
            self.wake.clear()
            candidates = self.candidates()
            with self.cond:
                todo = [g for g in candidates if self.health.get(g, "") is not None]
            if todo:
                results = self.probe(todo)
                with self.cond:
                    before = {g: self.health.get(g, "") for g in todo}
                    self.health.update(results)
                    self.cond.notify_all()
                    changed = any(before[g] != results[g] for g in todo)
                    if changed:
                        # Sent under cond so a hello cannot snapshot the old health
                        # and become ready after this broadcast has already gone out.
                        usable, unhealthy, reasons, pending = self.split_locked(candidates)
                        wire = encode(MsgGpuHealth(gpus=usable, unhealthy_gpus=unhealthy,
                                                   unhealthy_reasons=reasons, pending_gpus=pending))
                        for conn in connections():
                            try:
                                conn.send_queue.put_nowait(wire)
                            except Exception:
                                pass
                _print_probe_changes(before, results)
            with self.cond:
                failing = any(self.health.get(g) is not None for g in candidates)
            self.wake.wait(_REPROBE_INTERVAL if failing else None)


def _candidate_gpus() -> list[int]:
    """The GPUs this worker offers: those visible, narrowed by --devices."""
    gpus = visible_devices()
    if _device_override is not None:
        gpus = [g for g in _device_override if g in gpus]
    return gpus


_health = GpuHealth()


def _probe_thread() -> None:
    _health.run(_shutdown_event, _live_connections)


def _print_probe_changes(before: dict[int, str | None], after: dict[int, str | None]) -> None:
    """Log GPUs that started failing (grouped by reason) or recovered."""
    newly_bad: dict[str, list[int]] = {}
    for g, why in after.items():
        if why is not None and before[g] != why:
            newly_bad.setdefault(why, []).append(g)
    for why, gs in newly_bad.items():
        print(f"  WARNING  GPU{'s' if len(gs) > 1 else ''} {', '.join(map(str, gs))}: {why}; "
              f"excluding from scheduling, probing again every {_REPROBE_INTERVAL:g}s",
              file=sys.stderr, flush=True)
    recovered = [g for g, why in after.items() if why is None and before[g] not in ("", None)]
    if recovered:
        print(f"  GPU{'s' if len(recovered) > 1 else ''} {', '.join(map(str, recovered))} "
              f"now pass{'' if len(recovered) > 1 else 'es'} the CUDA probe; back in scheduling",
              file=sys.stderr, flush=True)


# ── Accept loop ────────────────────────────────────────────────────────────────


def _accept_loop(server_sock: socket.socket) -> None:
    """Accept incoming controller connections."""
    server_sock.settimeout(1.0)
    while not _shutdown_event.is_set():
        try:
            client_sock, _ = server_sock.accept()
        except socket.timeout:
            continue
        except OSError:
            break

        conn = ConnState(sock=client_sock, send_queue=queue.Queue())
        with _lock:
            _connections.append(conn)

        read_t = threading.Thread(target=_read_thread, args=(conn,), daemon=True)
        write_t = threading.Thread(target=_write_thread, args=(conn,), daemon=True)
        read_t.start()
        write_t.start()

    server_sock.close()


# ── Entry point ────────────────────────────────────────────────────────────────


def main() -> None:
    try:
        global _scratch_dir, _remote_dir, _token, _device_override, _max_jobs_per_gpu

        parser = argparse.ArgumentParser(description="mlsweep worker daemon")
        parser.add_argument("--token", default="", help="Authentication token")
        parser.add_argument("--scratch-dir", default=DEFAULT_SCRATCH_DIR,
                            help=f"Base scratch directory for run buffers (default: {DEFAULT_SCRATCH_DIR})")
        parser.add_argument("--remote-dir", default="",
                            help="Project directory on this machine (cwd for training scripts)")
        parser.add_argument("-g", "--devices", default=None,
                            help="Comma-separated GPU device IDs to expose, e.g. 4,5,6,7 "
                                 "(default: all visible)")
        parser.add_argument("--no-device-probe", action="store_true",
                            help="Skip the per-GPU CUDA-context health probe "
                                 "(by default faulted GPUs are excluded)")
        parser.add_argument("-j", "--jobs", type=int, default=1, metavar="N",
                            help="Max concurrent jobs per GPU on this worker "
                                 "(0 = unlimited, default: 1)")
        parser.add_argument("--port", type=int, default=7890,
                            help="TCP port to bind (0 = ephemeral, default: 7890)")
        parser.add_argument("--color", action="store_true",
                            help="Enable ANSI color in human-readable output (default: off)")
        parser.add_argument("--version", action="version",
                            version=f"%(prog)s {importlib.metadata.version('mlsweep')} {CODE_FINGERPRINT}")
        args = parser.parse_args()

        if args.color:
            set_color(True)

        _scratch_dir = args.scratch_dir
        _remote_dir = args.remote_dir or os.getcwd()
        _token = args.token
        _max_jobs_per_gpu = args.jobs
        _health.enabled = not args.no_device_probe
        if args.devices:
            _device_override = [int(x) for x in args.devices.split(",")]

        os.makedirs(_scratch_dir, exist_ok=True)

        # For a fixed port, use an flock to prevent two workers from racing to
        # bind the same port.  The lock file is a pure synchronization token —
        # no data is stored in it.
        #
        #   Winner:  LOCK_EX | LOCK_NB → bind → listen → downgrade to LOCK_SH.
        #   Loser:   fail LOCK_EX | LOCK_NB → block on LOCK_SH (unblocks only
        #            after winner downgrades, i.e. is already listening) →
        #            print PORT={args.port} and exit.
        #
        # The controller always sees a normal "PORT=N" line and needs no
        # special handling.  The winner holds LOCK_SH for its lifetime so
        # late arrivals also wait correctly.
        _lock_file = None
        if args.port != 0:
            lock_path = f"/tmp/.mlsweep_worker_port_{args.port}.lock"
            _lock_file = open(lock_path, "w")
            try:
                fcntl.flock(_lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                fcntl.flock(_lock_file, fcntl.LOCK_SH)  # blocks until winner is listening
                print(f"PORT={args.port}", flush=True)
                sys.exit(0)

        # Bind TCP port (fixed or ephemeral)
        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_sock.bind(("", args.port))
        port = server_sock.getsockname()[1]
        server_sock.listen(10)

        # Downgrade to LOCK_SH — unblocks any losers waiting to relay the port.
        if _lock_file is not None:
            fcntl.flock(_lock_file, fcntl.LOCK_SH)

        # Before the hello reports it, so the manager looks for runs in the right place.
        _scratch_dir = _claim_scratch_dir(_scratch_dir, port)

        # Ignore SIGHUP so brief SSH disconnects don't kill the worker
        signal.signal(signal.SIGHUP, signal.SIG_IGN)

        # Print port so the controller can read it and connect
        print(f"PORT={port}", flush=True)

        # Start IPC thread for logger.py connections.
        # Use a port-specific socket name so multiple workers on the same host
        # (e.g., concurrent test workers) don't clobber each other's sockets.
        global _ipc_sock_path
        _ipc_sock_path = _ipc_socket_path(port)
        ipc_t = threading.Thread(target=_ipc_thread, args=(_ipc_sock_path,), daemon=True)
        ipc_t.start()

        gpu_t = threading.Thread(target=_gpu_stats_thread, daemon=True)
        gpu_t.start()
        if _health.enabled:
            # Started before the accept loop, so the probes run while the manager connects.
            threading.Thread(target=_probe_thread, daemon=True).start()
        threading.Thread(target=_log_flush_thread, daemon=True).start()
        threading.Thread(target=_sweep_thread, daemon=True, name="scratch-sweep").start()

        # Enter accept loop (blocks until _shutdown_event is set)
        _accept_loop(server_sock)
        if _stop_runs_on_exit:
            _stop_runs(_SHUTDOWN_GRACE_SECONDS)


    except KeyboardInterrupt:
        # The ranks have their own process groups, so the terminal's SIGINT
        # missed them.  Stop them as it would have.
        with _lock:
            pids = [pid for rs in _in_flight.values() for pid in rs.pids]
        _signal_ranks(pids, signal.SIGTERM)
        sys.exit(130)

if __name__ == "__main__":
    main()
