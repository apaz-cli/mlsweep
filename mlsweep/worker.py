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

SIGHUP is ignored so brief SSH disconnects do not kill the worker.  SIGTERM
(kill, a service manager's stop) stops the runs as MsgShutdown does, then exits.

Invoked by the controller via SSH (or directly for local mode):
    python -m mlsweep.worker --token TOKEN --remote-dir /path/to/project

Startup behaviour:
  - Binds an ephemeral TCP port, prints PORT=N to stdout, and enters the
    accept loop.  The controller reads PORT=N and connects.
"""

import argparse
import base64
import dataclasses
import errno
import fcntl
import functools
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
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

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
    MsgMetrics,
    MsgPing,
    MsgPong,
    MsgReplay,
    MsgResult,
    MsgRun,
    MsgShutdown,
    MsgStarted,
    MsgSwitchAck,
    MsgHeartbeat,
    MsgUpgrade,
    MsgUpgradeStatus,
    MsgOutputs,
    MsgWorkerHello,
    LOG_CHUNK_BYTES,
    atomic_write,
    code_fingerprint,
    PROTOCOL_VERSION,
    _resolve_safe_subpath,
    safe_extract_tar,
    validate_experiment_dir,
    validate_run_id,
    decode,
    dist_master_port,
    encode,
    from_obj,
    line_chunks,
    opt_float,
    opt_int,
    read_msg,
    same_attempt,
    set_color,
)
from mlsweep._snapshot import (
    FrameReader, ObjectStore, batches, fetch_object, frame_blocks, is_snapshot_id, materialize,
    parse_manifest, raw_frames,
)
from mlsweep._topology import _gpu_topology, probe_devices, run_tool, visible_devices
import mlsweep
from mlsweep import _env, _outputs, _scratch, _worker_bundle

# Taken at import, so a worker reports the code it runs, not what is on disk later.
CODE_FINGERPRINT = code_fingerprint()
# The bundle directory this worker runs from, if a manager shipped it (see _worker_bundle).
_BUNDLE_DIR = _worker_bundle.running_bundle_dir(mlsweep.__file__)
BUNDLE_ID = os.path.basename(_BUNDLE_DIR) if _BUNDLE_DIR else ""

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
    metrics_fh: Any = None  # metrics.jsonl, kept open: opening it for each line was the bottleneck
    ended: bool = False     # its result is out; a late metric is dropped (under log_lock)
    log_lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    # Open logger (IPC) connections of this run; its result waits for them to drain.
    ipc_conns: int = 0
    # Metric messages (lines of metrics.jsonl) so far: each MsgMetric carries its number.
    metric_seq: int = 0
    # The cached env the run uses, kept from being pruned while it runs.
    env_dir: str | None = None
    started_at: float = 0.0  # time.time() when its processes were spawned
    # The bundle its mlsweep comes from (see _env.make_shim), kept while it runs.
    code_dir: str | None = None
    kill_at: float = 0.0     # time.time() a cancelled run gets SIGKILL (0 = not scheduled)
    master_port: int = 0     # the MASTER_PORT a single-node distributed run was given
    monitored: bool = False  # its processes run and its monitor thread watches them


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
_port: int = 0
_server_sock: socket.socket | None = None
_port_lock: Any = None  # the open lock file of a fixed port, held for the worker's lifetime


# ── Stopping threads for a switch ─────────────────────────────────────────────
#
# A switch (see _switch_thread) replaces this process's code with exec, which
# keeps the pid, so the training processes stay its children, and keeps the
# file descriptors it marks inheritable.  Before the exec every thread that
# reads from one of those descriptors stops at a point where nothing is half
# read, and leaves a record of where it was.  The new code carries on from
# the records.


class _Freezer:
    """Brings the worker's threads to a stop for a switch.

    While ``holding``, runs that arrive are kept in ``held`` for the new code
    instead of being started.  ``busy`` counts runs setting up or finishing,
    work that cannot be carried across; a switch waits until there is none.
    ``members`` are the threads that stop (park) at their next safe point
    while ``frozen``: run monitors, logger connections and the two accept
    loops.  Each parks with a record of its state, and resumes if the switch
    is called off.
    """

    def __init__(self) -> None:
        self.cond = threading.Condition()
        self.holding = False
        self.frozen = False
        self.busy = 0
        self.members: set[str] = set()
        self.parked: dict[str, dict[str, Any]] = {}
        self.held: list[MsgRun] = []

    def join(self, name: str) -> None:
        with self.cond:
            self.members.add(name)

    def leave(self, name: str) -> None:
        with self.cond:
            self.members.discard(name)
            self.parked.pop(name, None)
            self.cond.notify_all()

    def _park_locked(self, name: str, record: Callable[[], dict[str, Any]]) -> None:
        self.parked[name] = record()
        self.cond.notify_all()
        self.cond.wait_for(lambda: not self.frozen)
        self.parked.pop(name, None)

    def checkpoint(self, name: str, record: Callable[[], dict[str, Any]]) -> None:
        """Park here while a freeze is on.  Called by a member at a safe point."""
        if not self.frozen:  # read without the lock: the next checkpoint catches a freeze just begun
            return
        with self.cond:
            if self.frozen and name in self.members:
                self._park_locked(name, record)

    def start_or_hold(self, msg: MsgRun) -> bool:
        """Count a run that starts setting up, or hold it for the new code (False)."""
        with self.cond:
            if self.holding:
                self.held.append(msg)
                return False
            self.busy += 1
            return True

    def drop_held(self, covers: Callable[[MsgRun], bool]) -> None:
        with self.cond:
            self.held = [m for m in self.held if not covers(m)]

    def setup_done(self, name: str) -> None:
        """A run's processes are spawned: it leaves the busy ones, and its monitor joins the members."""
        with self.cond:
            self.busy -= 1
            self.members.add(name)
            self.cond.notify_all()

    def to_finishing(self, name: str, record: Callable[[], dict[str, Any]]) -> bool:
        """A monitored run's processes have ended: it leaves the members to finish.

        False if a freeze parked it instead; the monitor then looks again.
        """
        with self.cond:
            if self.frozen and name in self.members:
                self._park_locked(name, record)
                return False
            self.members.discard(name)
            self.busy += 1
            return True

    def abandon(self, name: str) -> None:
        """A monitor that can no longer park (it failed): count its run as finishing."""
        with self.cond:
            if name in self.members:
                self.members.discard(name)
                self.busy += 1
                self.cond.notify_all()

    def done(self) -> None:
        """A run that was setting up or finishing is through with it."""
        with self.cond:
            self.busy -= 1
            self.cond.notify_all()

    def freeze(self, busy_timeout: float, park_timeout: float) -> tuple[dict[str, dict[str, Any]] | None, str]:
        """Wait for no busy runs, then stop every member.  ``(records, "")``, or ``(None, why)``."""
        with self.cond:
            if not self.cond.wait_for(lambda: self.busy == 0, timeout=busy_timeout):
                return None, f"runs were still setting up after {busy_timeout:g}s"
            self.frozen = True
            self.cond.notify_all()
            if not self.cond.wait_for(lambda: self.busy == 0 and self.members <= self.parked.keys(),
                                      timeout=park_timeout):
                stuck = sorted(self.members - self.parked.keys())
                self.frozen = False
                self.cond.notify_all()
                return None, f"threads did not stop within {park_timeout:g}s: {', '.join(stuck)}"
            return dict(self.parked), ""

    def thaw(self) -> list[MsgRun]:
        """Call the switch off: members resume, and the held runs are returned to be started."""
        with self.cond:
            self.frozen = False
            self.holding = False
            held, self.held = self.held, []
            self.cond.notify_all()
            return held


_freezer = _Freezer()


def _run_member(experiment: str, run_id: str) -> str:
    return f"run:{experiment}/{run_id}"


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
    _set_manager_link(msg)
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
        # An attempt waiting for an earlier one to end is the worker's too.  Left
        # out, a restarted manager would count it lost and requeue its job, and
        # it would then start beside the requeued copy.  Its pid is 0: not started.
        resuming += [
            {"run_id": m.run_id, "pid": 0, "gpu_ids": list(m.gpu_ids), "experiment": m.experiment,
             "attempt": m.attempt}
            for m in _deferred.values()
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
            can_switch=True,
            bundle=BUNDLE_ID,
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
    if _freezer.holding:
        return  # switching: the connection closes on purpose, and the new code takes over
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
        _start_run(msg, conn)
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
    elif isinstance(msg, MsgUpgrade):
        _handle_upgrade(msg)
    elif isinstance(msg, MsgSwitchAck):
        _switch_ack.set()


def _start_run(msg: MsgRun, conn: "ConnState | None" = None) -> None:
    """Register *msg*'s run as in flight and set it up on its own thread.

    During a switch the run is held instead, and the new code starts it.

    A run already in flight is not started again: a newer attempt waits in
    ``_deferred`` for it to finish, and the same attempt is a duplicate.  The
    check and the registration are one hold of ``_lock``, so two dispatches
    of a run can never both start it.

    *conn* is the connection a MsgRun arrived on.  One that is no longer the
    current connection belongs to a manager that has since reconnected.  That
    manager reconciled from the new connection's hello, which did not list
    this run, so it has requeued the job.  Starting it would run a copy the
    manager does not track.
    """
    if not _freezer.start_or_hold(msg):
        return
    key = (msg.experiment, msg.run_id)
    rs: RunState | None = None
    with _lock:
        live = [c for c in _connections if c.ready and not c.closed]
        current = _in_flight.get(key)
        if conn is not None and (not live or live[-1] is not conn):
            pass  # from a connection the manager has left (see the docstring)
        elif current is not None:
            if msg.attempt and msg.attempt != current.attempt:
                _deferred[key] = msg  # started by _end_run once *current* is done
            # Otherwise a duplicate dispatch of the attempt already running.
        else:
            _unacked_results.pop(key, None)  # the manager has moved on to this attempt
            rs = _in_flight[key] = RunState(
                run_id=msg.run_id,
                scratch_path=os.path.join(_scratch_dir, msg.experiment, msg.run_id),
                gpu_ids=list(msg.gpu_ids),
                experiment=msg.experiment,
                attempt=msg.attempt,
                code_dir=_code_dir,
            )
    if rs is None:
        _freezer.done()  # not set up after all
        return
    t = threading.Thread(
        target=_handle_run, args=(msg, rs),
        daemon=True,
        name=f"setup-{msg.run_id}",
    )
    t.start()


def _end_run(rs: RunState, result: MsgResult) -> None:
    """Move a run from in flight to unacknowledged and send its result, then push
    its outputs and start the newer attempt that was waiting for it, if any.

    The move is one step, so a hello snapshot taken at any moment reports the
    run as either resuming or completed.  The result says how much the run
    logged, so the manager can tell it has all of it.
    """
    key = (rs.experiment, rs.run_id)
    _close_log(rs)
    with rs.log_lock:
        result.log_seq, result.metric_seq = rs.log_seq, rs.metric_seq
        rs.ended = True
        if rs.metrics_fh is not None:
            try:
                rs.metrics_fh.close()
            except OSError:
                pass
            rs.metrics_fh = None
    with _lock:
        _in_flight.pop(key, None)
        _unacked_results[key] = result
        waiting = _deferred.pop(key, None)
    _send_run_msg(encode(result))
    # Before a waiting attempt starts: it reuses the scratch dir, and the push
    # gives up on an attempt that is no longer the latest.
    _request_push(rs.experiment, rs.run_id, rs.attempt, final=True)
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


# How long a run waits for a manager it cannot reach.  A remote worker reaches
# the manager through an SSH tunnel, which takes a few seconds to come up after
# the worker does, and longer when it is restarted.
_MANAGER_WAIT = _env_seconds("MLSWEEP_MANAGER_WAIT", 120.0)


def _when_reachable(rs: RunState, base: str, fn: Callable[[], Any], wait: float | None = None) -> Any:
    """``fn()``, retried while the manager at *base* cannot be connected to, for up to *wait* seconds.

    Only failures to reach it are retried, not answers it gives (HTTP errors).
    """
    deadline = time.monotonic() + (_MANAGER_WAIT if wait is None else wait)
    delay, told = 0.25, False
    while True:
        try:
            return fn()
        except HTTPError:
            raise
        except (URLError, ConnectionError) as exc:
            why = exc.reason if isinstance(exc, URLError) else exc
            if not isinstance(why, OSError) or time.monotonic() >= deadline:
                raise RuntimeError(f"could not reach the manager at {base}: {why}") from None
            if not told:
                _append_log(rs, f"[mlsweep] waiting for the manager at {base} ({why})\n".encode())
                told = True
        _check_cancelled(rs)
        time.sleep(delay)
        delay = min(delay * 2, 5.0)


# Objects travel many to a request (see mlsweep._snapshot.object_frames), in
# batches of about this size, this many batches at a time.
_BATCH_BYTES = 32 << 20
_BATCH_OBJECTS = 2000
_BATCH_PARALLEL = 4


def _fetch_objects(rs: RunState, base: str, query: str, cache: ObjectStore, sizes: dict[str, int],
                   batched: bool | None = None) -> None:
    """Put the objects of *sizes* into *cache*, many to a request.

    Only from a manager whose hello offers ``object_batches`` (*batched*, by
    default the current manager's): from an older one nothing is fetched here,
    and ``materialize`` fetches each object on its own.
    """
    if not (_object_batches if batched is None else batched):
        return
    url = f"{base}/api/objects/fetch" + (f"?{query}" if query else "")

    def fetch(batch: list[str]) -> None:
        _check_cancelled(rs)

        def go() -> None:
            req = Request(url, data=json.dumps({"hashes": batch}).encode(), method="POST",
                          headers={"Content-Type": "application/json"})
            reader = FrameReader(cache)
            try:
                with urlopen(req, timeout=300) as resp:
                    while piece := resp.read(1 << 20):
                        reader.feed(piece)
                reader.close()
            finally:
                reader.abort()

        _when_reachable(rs, base, go)

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(_BATCH_PARALLEL) as pool:
        list(pool.map(fetch, batches(sizes, _BATCH_BYTES, _BATCH_OBJECTS)))


# Manifests of recent snapshots.  A snapshot's id is the hash of its manifest,
# so a cached one is always right, and a run starting saves a round trip.
_manifests: dict[str, Any] = {}
_manifests_lock = threading.Lock()  # runs of different snapshots set up at once
_MANIFESTS_KEPT = 32


def _materialize_snapshot(msg: MsgRun, rs: RunState, workspace: str) -> None:
    """Write the run's code snapshot into *workspace*, fetching only missing objects.

    Runs of one snapshot starting together fetch its objects once: the fetch
    holds the snapshot's lock.  Copying the files into each run's workspace
    does not, so the runs on a worker set up side by side.
    """
    base, query = _snapshot_urls(msg.artifact_url)

    def read_manifest() -> Any:
        with urlopen(msg.artifact_url, timeout=120) as resp:
            return parse_manifest(json.loads(resp.read())["manifest"])

    cache = _object_cache()
    try:
        with _artifact_lock_for(msg.artifact_id):
            with _manifests_lock:
                manifest = _manifests.get(msg.artifact_id)
            if manifest is None:
                manifest = _when_reachable(rs, base, read_manifest)
                with _manifests_lock:
                    while len(_manifests) >= _MANIFESTS_KEPT:
                        _manifests.pop(next(iter(_manifests)), None)
                    _manifests[msg.artifact_id] = manifest
            missing = {f.hash: f.size for f in manifest.files if not cache.has(f.hash)}
            if missing:
                _append_log(rs, f"[mlsweep] fetching {len(missing)} of {len(manifest.hashes())} code objects "
                                f"({sum(missing.values()) / 1e6:.1f} MB); the rest are cached on this worker\n".encode())
                _fetch_objects(rs, base, query, cache, missing)
    finally:
        _artifact_lock_done(msg.artifact_id)

    def fetch(h: str) -> None:
        _check_cancelled(rs)
        _when_reachable(rs, base, lambda: fetch_object(
            cache, f"{base}/api/objects/{h}" + (f"?{query}" if query else ""), h))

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


# ── Pushing run outputs ───────────────────────────────────────────────────────
#
# A run's outputs (training.log, metrics.jsonl, artifacts/) go to the manager
# over HTTP, content-addressed (see mlsweep._outputs): on logger.sync() while it
# runs, and once more when it ends.  A few threads push (_PUSH_THREADS), each a
# run at a time, so a worker never floods the manager, and no run is pushed by
# two at once; requests for a run already queued merge.  A
# final push that fails is retried with backoff and, if it never succeeds,
# reported (MsgOutputs) and the scratch kept for the sweep TTL.  The scratch of
# an attempt goes once the manager has acknowledged its result and its final
# push is committed.


@dataclasses.dataclass
class _ManagerLink:
    base: str              # e.g. "http://localhost:7891"
    token: str
    worker_id: str
    max_file_bytes: int


_link: _ManagerLink | None = None
_push_cond = threading.Condition(_lock)
# (experiment, run_id) -> (attempt, final, due at time.monotonic(), failures so far)
_push_queue: dict[RunKey, tuple[int, bool, float, int]] = {}
_push_caches: dict[RunKey, _outputs.HashCache] = {}
_pushed_final: set[tuple[str, str, int]] = set()  # attempts whose final push is committed
_push_current: dict[RunKey, tuple[int, bool, int]] = {}  # the push under way: queued again by a switch
_acked: set[tuple[str, str, int]] = set()         # attempts whose result the manager recorded
_PUSH_RETRY_DELAYS = (5.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 600.0, 900.0, 900.0)
_PUSH_PARALLEL = 4
# Runs pushed at once.  Each push is a few requests, and over a slow link their
# round trips, not the bytes, bound how fast short runs' outputs arrive.
_PUSH_THREADS = 4
_PUSH_TIMEOUT = 300


class _Gone(Exception):
    """The manager no longer wants this attempt's outputs."""


# What the manager connected last takes (see its hello): MsgMetrics, and objects
# many to a request (/api/objects/fetch and /api/objects/upload).
_metric_batches = False
_object_batches = False


def _set_manager_link(msg: MsgHello) -> None:
    global _link, _metric_batches, _object_batches
    _metric_batches = bool(msg.metric_batches)
    _object_batches = bool(msg.object_batches)
    base = (msg.http_base or "").rstrip("/")
    if not base:
        return
    with _lock:
        _link = _ManagerLink(base=base, token=str(msg.token), worker_id=msg.worker_id,
                             max_file_bytes=max(0, int(msg.push_max_file_bytes or 0)))
        _push_cond.notify_all()


def _request_push(experiment: str, run_id: str, attempt: int, *, final: bool) -> None:
    key = (experiment, run_id)
    with _lock:
        queued = _push_queue.get(key)
        if queued is not None and queued[0] == attempt:
            final = final or queued[1]
            failures = queued[3]
        else:
            failures = 0
        _push_queue[key] = (attempt, final, time.monotonic(), failures)
        _push_cond.notify_all()


def _forget_push_locked(key: RunKey) -> None:
    """Drop what the worker keeps about pushing *key*'s outputs: its scratch dir is gone."""
    _push_queue.pop(key, None)
    _push_caches.pop(key, None)
    for ident in [i for i in (*_acked, *_pushed_final) if (i[0], i[1]) == key]:
        _acked.discard(ident)
        _pushed_final.discard(ident)


def _push_given_up_locked(key: RunKey, attempt: int) -> None:
    """A final push of *attempt* will not be tried again: its scratch stays for the
    sweep, and nothing waits for the push to discard it."""
    _acked.discard((key[0], key[1], attempt))
    if key not in _push_queue and key not in _push_current:
        _push_caches.pop(key, None)


def _discard_if_done_locked(experiment: str, run_id: str, attempt: int) -> str | None:
    """Move the attempt's scratch to the trash if its result is recorded and its outputs
    pushed, and no newer attempt uses the dir.  Returns where it went."""
    key = (experiment, run_id)
    ident = (experiment, run_id, attempt)
    if ident not in _acked or ident not in _pushed_final:
        return None
    _acked.discard(ident)
    _pushed_final.discard(ident)
    current = _in_flight.get(key)
    unacked = _unacked_results.get(key)
    if (current is not None and current.attempt != attempt) or (unacked is not None and unacked.attempt != attempt):
        return None
    _forget_push_locked(key)
    return _discard_run_dir_locked(experiment, run_id)


def _http(link: _ManagerLink, method: str, path: str, body: "bytes | Iterable[bytes] | None" = None,
          content_type: str = "application/json") -> dict[str, Any]:
    req = Request(link.base + path, data=body, method=method, headers={
        "Authorization": f"Bearer {link.token}", "Content-Type": content_type,
        "X-Mlsweep-Client": "worker"})
    try:
        with urlopen(req, timeout=_PUSH_TIMEOUT) as resp:
            raw = resp.read()
    except HTTPError as exc:
        raw = exc.read()
        try:
            doc = json.loads(raw)
        except (ValueError, TypeError):
            doc = {}
        if exc.code == 410:
            raise _Gone(doc.get("error") or "the manager no longer wants these outputs") from None
        if exc.code == 409 and isinstance(doc.get("missing"), list):
            return {"missing": doc["missing"], "conflict": True}
        raise OSError(f"{method} {path}: HTTP {exc.code} {doc.get('error') or raw[:200]!r}") from None
    return json.loads(raw) if raw else {}


def _push_once(experiment: str, run_id: str, attempt: int, final: bool, link: _ManagerLink, *,
               run_dir: str | None = None, chunk_bytes: int = _outputs.CHUNK_BYTES) -> None:
    """Scan the run's outputs (in its scratch dir, unless *run_dir* is given), upload
    the chunks the manager lacks, commit the manifest."""
    key = (experiment, run_id)
    if run_dir is None:
        paths = _run_dir_paths(experiment, run_id)
        run_dir = paths[1] if paths is not None else ""
    if not run_dir or not os.path.isdir(run_dir):
        raise _Gone("its scratch dir is gone")
    with _lock:
        cache = _push_caches.setdefault(key, {})
        # A run nested in this one's directory (run ids a and a/artifacts/b) is
        # not this one's output.
        prefix = run_id + "/"
        nested = {k[1][len(prefix):] for k in (*_in_flight, *_unacked_results, *_deferred, *_push_queue)
                  if k[0] == experiment and k[1].startswith(prefix)}

    def note(text: str) -> None:
        print(f"[worker] {experiment}/{run_id}: {text.strip()}", file=sys.stderr, flush=True)

    files = _outputs.scan(run_dir, cache, max_file_bytes=link.max_file_bytes, chunk_bytes=chunk_bytes, note=note,
                          skip_dirs=nested)
    where = {h: (f, i) for f in files for i, h in enumerate(f.chunks)}
    hashes = sorted(where)
    for _ in range(3):  # a 409 at commit (the manager lost a chunk meanwhile) uploads again
        missing: list[str] = []
        for i in range(0, len(hashes), 10000):
            batch = hashes[i:i + 10000]
            missing += _http(link, "POST", "/api/objects/missing",
                             json.dumps({"hashes": batch}).encode())["missing"]

        def put(h: str) -> None:
            f, idx = where[h]
            _http(link, "PUT", f"/api/objects/{h}", _outputs.read_chunk(run_dir, f, idx, chunk_bytes),
                  "application/octet-stream")

        def upload(batch: list[str]) -> None:
            """Send *batch* in one request (to a manager whose hello offers ``object_batches``)."""
            def frames() -> Iterator[bytes | memoryview]:
                for h in batch:
                    f, idx = where[h]
                    yield from raw_frames(h, [_outputs.read_chunk(run_dir, f, idx, chunk_bytes)])
            _http(link, "POST", "/api/objects/upload", frame_blocks(frames()), "application/octet-stream")

        if missing:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(_PUSH_PARALLEL) as pool:
                if _object_batches:
                    sizes = {h: min(chunk_bytes, where[h][0].size - where[h][1] * chunk_bytes) for h in missing}
                    list(pool.map(upload, batches(sizes, chunk_bytes, _BATCH_OBJECTS)))
                else:
                    list(pool.map(put, missing))
        reply = _http(link, "POST", "/api/runs/outputs", json.dumps({
            "experiment": experiment, "run_id": run_id, "attempt": attempt, "final": final,
            "worker_id": link.worker_id, "manifest": _outputs.manifest_obj(files, chunk_bytes),
        }).encode())
        if not reply.get("conflict"):
            return
        hashes = sorted(set(reply["missing"]) & set(where))
    raise OSError("the manager kept reporting chunks missing")


def _push_thread() -> None:
    while not _shutdown_event.is_set():
        with _lock:
            now = time.monotonic()
            # A run being pushed by another thread waits for that push to end.
            ready = [(due, k) for k, (_, _, due, _) in _push_queue.items()
                     if due <= now and k not in _push_current]
            if not ready or _link is None:
                wait = min((due for k, (_, _, due, _) in _push_queue.items() if k not in _push_current),
                           default=now + 60) - now
                _push_cond.wait(timeout=max(0.05, min(wait, 60.0)))
                continue
            key = min(ready)[1]
            attempt, final, _, failures = _push_queue.pop(key)
            current = _in_flight.get(key)
            if current is not None and current.attempt != attempt:
                continue  # superseded by a newer attempt
            _push_current[key] = (attempt, final, failures)
            link = _link
        experiment, run_id = key
        try:
            try:
                _push_once(experiment, run_id, attempt, final, link)
            finally:
                with _lock:
                    _push_current.pop(key, None)
                    _push_cond.notify_all()  # a request for this run may be waiting
        except _Gone as exc:
            print(f"[worker] not pushing {experiment}/{run_id}: {exc}", file=sys.stderr, flush=True)
            if final:
                with _lock:
                    _push_given_up_locked(key, attempt)
            continue
        except Exception as exc:  # network, manager down, file changed under us
            if not final:
                continue  # a later sync, or the final push, covers it
            if failures < len(_PUSH_RETRY_DELAYS):
                delay = _PUSH_RETRY_DELAYS[failures]
                print(f"[worker] pushing {experiment}/{run_id} failed ({exc}); retrying in {delay:g}s",
                      file=sys.stderr, flush=True)
                with _lock:
                    if key not in _push_queue:
                        _push_queue[key] = (attempt, True, time.monotonic() + delay, failures + 1)
                continue
            _send_run_msg(encode(MsgOutputs(
                run_id=run_id, experiment=experiment, attempt=attempt,
                reason=f"its outputs could not be pushed from this worker ({exc}); they stay in its "
                       f"scratch dir {_scratch_dir} until the scratch sweep")))
            with _lock:
                _push_given_up_locked(key, attempt)
            continue
        if final:
            with _lock:
                _pushed_final.add((experiment, run_id, attempt))
                trashed = _discard_if_done_locked(experiment, run_id, attempt)
            if trashed is not None:
                _scratch.remove_tree(trashed)
                _remove_empty_parents(experiment, run_id)


def _handle_run(msg: MsgRun, rs: RunState) -> None:
    """Set up the run, then spawn one training subprocess per GPU in its group.

    Whatever happens, a run that did not start ends with a result.  One that
    stayed in flight with no thread working on it would hold its GPUs, and its
    job would stay dispatched, until the worker restarted.
    """
    try:
        try:
            _setup_and_spawn(msg, rs)
        except _Cancelled:
            _finish_unstarted(msg, rs, exit_code=-int(signal.SIGTERM))
        except BaseException as exc:
            print(f"[worker] ERROR in run {msg.run_id}: {exc!r}", file=sys.stderr, flush=True)
            _append_log(rs, f"[mlsweep] run setup failed: {exc!r}\n".encode())
            _finish_unstarted(msg, rs, exit_code=-1)
    except BaseException as exc:  # ending it failed: drop it and report it failed
        print(f"[worker] ERROR ending run {msg.run_id}: {exc!r}", file=sys.stderr, flush=True)
        if not rs.monitored:
            with _lock:
                if _in_flight.get((rs.experiment, rs.run_id)) is rs:
                    del _in_flight[(rs.experiment, rs.run_id)]
            _send_run_msg(encode(MsgResult(run_id=msg.run_id, experiment=msg.experiment, attempt=rs.attempt,
                                           success=False, elapsed=0.0, exit_code=-1)))
    finally:
        if not rs.monitored:
            _freezer.done()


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
    _stream_until_exit(proc, lambda data: _append_log(rs, data))
    proc.wait()
    with _lock:
        rs.setup_proc = None
    _check_cancelled(rs)
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


def _stream_until_exit(proc: "subprocess.Popen[bytes]", sink: Callable[[bytes], None],
                       grace: float | None = None) -> None:
    """Pass *proc*'s output to *sink* in whole lines until it exits, then close its pipe.

    Output is read for *grace* seconds (``_OUTPUT_GRACE_SECONDS``) after the
    process exits, then no more.  A daemon it started in the background may
    hold the pipe open for good, and reading to EOF would never return.
    """
    grace = _OUTPUT_GRACE_SECONDS if grace is None else grace
    assert proc.stdout is not None
    fd = proc.stdout.fileno()
    partial = b""
    exited_at: float | None = None
    try:
        while True:
            ready, _, _ = select.select([fd], [], [], 0.2)
            if ready:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                partial += chunk
                cut = partial.rfind(b"\n") + 1
                if cut or len(partial) >= LOG_CHUNK_BYTES:
                    cut = cut or len(partial)
                    sink(partial[:cut])
                    partial = partial[cut:]
            if exited_at is None:
                if proc.poll() is not None:
                    exited_at = time.monotonic()
            elif time.monotonic() - exited_at > grace:
                break
        if partial:
            sink(partial)
    finally:
        proc.stdout.close()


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


def _run_python(command: list[str], env: Mapping[str, str]) -> str | None:
    """The python a run's *command* starts: its program if that is a python, else python3 on its PATH."""
    prog = command[0] if command else ""
    if os.path.basename(prog).startswith("python"):
        return shutil.which(prog, path=env.get("PATH")) or prog
    return shutil.which("python3", path=env.get("PATH"))


_has_mlsweep: dict[str, bool] = {}


def _python_has_mlsweep(python: str | None) -> bool:
    """Whether *python* imports mlsweep by itself (asked once per python).  An unknown
    or failing python counts as no, so its runs get the worker's."""
    if not python:
        return False
    if python not in _has_mlsweep:
        try:
            r = subprocess.run([python, "-c", "import importlib.util as u, sys; "
                                "sys.exit(u.find_spec('mlsweep') is None)"],
                               capture_output=True, timeout=30, cwd="/",  # not a dir holding mlsweep
                               env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
            _has_mlsweep[python] = r.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            _has_mlsweep[python] = False
    return _has_mlsweep[python]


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


def _pip_wheel(rs: RunState) -> str:
    """A pip wheel for a venv made without pip (this Python has no ensurepip; see
    ``mlsweep._env``): one fetched before, else the manager's."""
    cache = os.path.join(_env.cache_root(), ".pip")  # prune skips dot names
    try:
        have = sorted(n for n in os.listdir(cache) if n.startswith("pip-") and n.endswith(".whl"))
    except OSError:
        have = []
    if have:
        path = os.path.join(cache, have[-1])
    else:
        with _lock:
            link = _link
        if link is None:
            raise RuntimeError(f"{sys.executable} has no ensurepip (python3-venv), and the manager "
                               "has not said where to fetch pip from")
        req = Request(link.base + "/api/worker/pip.whl", headers={
            "Authorization": f"Bearer {link.token}", "X-Mlsweep-Client": "worker"})

        def fetch() -> tuple[str, bytes]:
            with urlopen(req, timeout=300) as resp:
                return str(resp.headers.get("X-Wheel-Name") or ""), resp.read()

        try:
            name, data = _when_reachable(rs, link.base, fetch)
        except HTTPError as exc:
            if exc.code not in (404, 405):
                raise
            raise RuntimeError(f"{sys.executable} has no ensurepip (python3-venv), and the manager "
                               "has no pip to give it (or is older than this worker)") from None
        if not (name.startswith("pip-") and name.endswith(".whl") and os.path.basename(name) == name):
            raise RuntimeError(f"the manager sent pip under an odd name: {name!r}")
        os.makedirs(cache, exist_ok=True)
        path = os.path.join(cache, name)
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    _append_log(rs, f"[mlsweep] {sys.executable} has no ensurepip; the env gets pip from "
                    f"{os.path.basename(path)}\n".encode())
    return path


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
        get_pip=lambda: _pip_wheel(rs),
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
        _materialize_snapshot(msg, rs, workspace)
        cwd = workspace
    elif msg.artifact_id and msg.artifact_url:
        try:
            with _artifact_lock_for(msg.artifact_id):
                if workspace is None:
                    workspace = os.path.join(scratch_path, "workspace")
                    os.makedirs(workspace, exist_ok=True)
                tarball_url = msg.artifact_url
                tarball_path = os.path.join(scratch_path, "artifact.tar.gz")
                _when_reachable(rs, _snapshot_urls(tarball_url)[0],
                                lambda: _download_file(tarball_url, tarball_path))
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
    elif venv_dir is None and not _python_has_mlsweep(_run_python(msg.command, base_env)):
        # No env at all: the run uses the python on PATH, which on a host the
        # manager set up has no mlsweep (for MLSweepLogger).  Lend it the worker's.
        shim = _env.make_shim(os.path.join(_scratch_dir, ".mlsweep-shim"))
        existing = base_env.get("PYTHONPATH", "")
        base_env["PYTHONPATH"] = (existing + os.pathsep if existing else "") + shim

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
            master_port = str(_pick_master_port(rs, dist_master_port(msg.experiment, msg.run_id)))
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
    rs.started_at = time.time()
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

    assert procs[0].stdout is not None
    rs.monitored = True
    _freezer.setup_done(_run_member(rs.experiment, rs.run_id))
    t = threading.Thread(
        target=_run_thread,
        args=(procs, rs, artifacts_path, workspace or cwd, msg.return_files),
        kwargs={"fd": procs[0].stdout.fileno()},
        daemon=True,
        name=f"run-{msg.run_id}",
    )
    t.start()


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def _pick_master_port(rs: RunState, preferred: int, low: int = 20000, high: int = 30000,
                      free: Callable[[int], bool] = _port_free) -> int:
    """A MASTER_PORT for a single-node distributed run: *preferred* (the run's
    hashed port) unless another run of this worker has it or it is in use, else
    the next port after it that is neither, in [low, high)."""
    with _lock:
        taken = {r.master_port for r in _in_flight.values() if r is not rs and r.master_port}
    span = high - low
    for i in range(span):
        port = low + (preferred - low + i) % span
        if port not in taken and free(port):
            break
    else:
        port = preferred
    with _lock:
        rs.master_port = port
    return port


# After every rank has exited, how long rank 0's output is still read.  A child
# it left behind (a dataloader worker, a daemon) can hold the pipe open forever.
_OUTPUT_GRACE_SECONDS = 5.0


class _AdoptedProc:
    """A rank spawned by this process before a switch.  Its Popen object is gone
    with the old code, but it is still this process's child, so it is waited
    for in the same way."""

    def __init__(self, pid: int, returncode: int | None = None) -> None:
        self.pid = pid
        self.returncode = returncode

    def _reap(self, flags: int) -> int | None:
        if self.returncode is None:
            try:
                pid, status = os.waitpid(self.pid, flags)
            except ChildProcessError:
                self.returncode = -1  # reaped by someone else; its status is lost
            else:
                if pid:
                    self.returncode = os.waitstatus_to_exitcode(status)
        return self.returncode

    def poll(self) -> int | None:
        return self._reap(os.WNOHANG)

    def wait(self) -> int:
        while self._reap(0) is None:
            pass
        assert self.returncode is not None
        return self.returncode


def _wait_for_ranks(
    procs: "list[Any]", state: RunState, grace: float = _OUTPUT_GRACE_SECONDS, *,
    fd: int, partial: bytes = b"", exited: bool = False, record: "Callable[..., dict[str, Any]] | None" = None,
) -> int:
    """Stream rank-0 output (read from *fd*) to the log until every rank exits; return the run's exit code.

    The run ends when its ranks do, not when the pipe closes: output is read
    for *grace* seconds more, then the pipe is left to whoever still holds it.

    During a switch it parks at the top of its loop, with nothing half read
    but *partial* (output after the last whole line).  *record(partial,
    exited)* describes it for the new code, which carries on from there.
    """
    name = _run_member(state.experiment, state.run_id)

    def describe() -> dict[str, Any]:
        out = {"fd": fd, "partial": base64.b64encode(partial).decode(), "exited": exited_at is not None,
               "rcs": [p.returncode for p in procs]}
        return {**out, **(record() if record is not None else {})}

    exited_at: float | None = time.monotonic() if exited else None
    while True:
        _freezer.checkpoint(name, describe)
        done = False
        ready, _, _ = select.select([fd], [], [], 0.2)
        if ready:
            chunk = os.read(fd, 65536)
            if not chunk:
                done = True  # EOF: nothing holds the pipe any more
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
            done = True
        if done and _freezer.to_finishing(name, describe):
            break
    if partial:
        _append_log(state, partial)
    _close_log(state)
    out = getattr(procs[0], "stdout", None)
    if out is not None and not out.closed and out.fileno() == fd:
        out.close()  # a Popen's own file object, which would otherwise close the fd again later
    else:
        os.close(fd)
    rcs = [p.wait() for p in procs]
    return next((rc for rc in rcs if rc != 0), 0)


def _run_thread(
    procs: "list[Any]",
    state: RunState,
    artifacts_path: str,
    run_dir: str,
    return_files: list[str],
    *,
    fd: int,
    partial: bytes = b"",
    exited: bool = False,
) -> None:
    """Monitor all per-GPU subprocesses: stream rank-0 logs, send MsgResult when all exit.

    A result is sent however monitoring ends.  If it fails, the run's processes
    are killed and the run is reported failed.  A thread that died here would
    leave the job running on the manager forever.
    """
    finishing = False
    try:
        def record() -> dict[str, Any]:
            return {"key": [state.experiment, state.run_id], "artifacts_path": artifacts_path,
                    "run_dir": run_dir, "return_files": list(return_files)}

        try:
            exit_code = _wait_for_ranks(procs, state, fd=fd, partial=partial, exited=exited, record=record)
            finishing = True
            # What the ranks left running in their groups (a dataloader worker,
            # a daemon) would keep the run's GPUs and memory after its result.
            _stop_groups([p.pid for p in procs])
        except Exception as exc:
            _freezer.abandon(_run_member(state.experiment, state.run_id))
            finishing = True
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
        elapsed = time.time() - (state.started_at or time.time())

        # Copy return_files into artifacts/ before the final push.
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
    finally:
        if finishing:
            _freezer.done()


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

    The manager sends ``final=True`` once it has given the attempt up
    (cancelled, requeued, deleted), so the scratch directory is deleted at once.
    With ``final=False`` the result is recorded and the scratch stays until the
    worker's final push of the outputs is committed; ``_sweep_scratch`` removes
    whatever is left later.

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
            if not msg.final:
                # Recorded; the outputs go once their final push is committed.
                _acked.add((msg.experiment, msg.run_id, unacked.attempt))
                trashed = _discard_if_done_locked(msg.experiment, msg.run_id, unacked.attempt)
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
            _forget_push_locked(key)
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
    return _scratch.discard_run(_scratch_dir, paths[1])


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


# How long what a finished run's ranks left behind gets after SIGTERM, before SIGKILL.
_LEFTOVER_GRACE_SECONDS = 5.0


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True  # it exists, but is not ours to signal (EPERM)
    return True


def _stop_groups(pgids: list[int], grace: float | None = None) -> None:
    """SIGTERM the process groups in *pgids* that still have members, and
    SIGKILL those still alive after *grace* seconds."""
    grace = _LEFTOVER_GRACE_SECONDS if grace is None else grace
    alive = [g for g in pgids if _group_alive(g)]
    if not alive:
        return
    _signal_ranks(alive, signal.SIGTERM)
    deadline = time.monotonic() + grace
    while alive and time.monotonic() < deadline:
        time.sleep(0.05)
        alive = [g for g in alive if _group_alive(g)]
    _signal_ranks(alive, signal.SIGKILL)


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
                _forget_push_locked(key)
                return True

        for experiment, run_id in _scratch.sweep_runs(_scratch_dir, scratch_ttl, now=now, claim=claim):
            print(f"[worker] removed the scratch dir of {experiment}/{run_id}, unused for "
                  f"{scratch_ttl / 86400:g} days", file=sys.stderr, flush=True)

        def busy_locked(experiment: str) -> bool:
            return any(k[0] == experiment for k in (*_in_flight, *_unacked_results, *_deferred))

        _scratch.remove_empty_dirs(_scratch_dir, keep=busy_locked, guard=lambda: _lock)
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
        own = _code_dir
        if own:
            # Code of earlier switches and launches that no worker or run on this host uses any more.
            with _lock:
                keep = {own, *(rs.code_dir for rs in _in_flight.values() if rs.code_dir)}
            for path in _worker_bundle.remove_unused(os.path.dirname(own), keep=keep):
                print(f"[worker] removed {path}, worker code no longer in use", file=sys.stderr, flush=True)
        _shutdown_event.wait(_SWEEP_INTERVAL)


def _handle_cancel(msg: MsgCancel) -> None:
    """Cancel a run: SIGTERM its processes, or stop it before they start.

    The cancel stops ``msg.attempt`` and any earlier attempt, since the
    manager has already taken those back.  A later attempt waiting for the
    run is kept.  That happens when the manager cancels a stale report of
    the old attempt after a reconnect.
    """
    key = (msg.experiment, msg.run_id)
    _freezer.drop_held(lambda m: (m.experiment, m.run_id) == key and _cancel_covers(msg.attempt, m.attempt))
    with _lock:
        waiting = _deferred.get(key)
        if waiting is not None and _cancel_covers(msg.attempt, waiting.attempt):
            del _deferred[key]
        state = _in_flight.get(key)
        if state is None or not _cancel_covers(msg.attempt, state.attempt):
            return
        state.cancelled = True
        if msg.kill_after > 0:
            state.kill_at = time.time() + msg.kill_after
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
# Set by the SIGTERM handler.  The accept loop, on the main thread, sees it
# within a quarter second and shuts down as for MsgShutdown.  The handler only
# sets flags: it runs between two bytecodes of whatever the main thread does,
# which may hold a lock it would need.
_term_requested = False


def _on_sigterm(signum: int, frame: Any) -> None:
    global _term_requested, _stop_runs_on_exit
    _stop_runs_on_exit = True
    _term_requested = True


def _stop_runs(grace: float) -> None:
    """SIGTERM every in-flight run, wait up to *grace* seconds, then SIGKILL the rest.

    Every run is marked cancelled first, so one still setting up stops before
    it spawns instead of starting after the SIGTERM went out.  Attempts waiting
    for a run to end are dropped.
    """
    with _lock:
        for rs in _in_flight.values():
            rs.cancelled = True
        _deferred.clear()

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
    """Re-send a run's log from the requested offset, and its metrics.

    A run that has ended but whose result the manager has not recorded yet
    (it waits for exactly this) is replayed from its finished files.
    """
    key = (msg.experiment, msg.run_id)
    with _lock:
        state = _in_flight.get(key)
        finished = _unacked_results.get(key) if state is None else None
    if state is None:
        if finished is not None:
            threading.Thread(target=_replay_finished_thread, args=(msg, finished, conn),
                             daemon=True, name=f"replay-{msg.run_id}").start()
        return
    t = threading.Thread(
        target=_replay_thread,
        args=(msg.run_id, state, msg.log_seq, conn),
        daemon=True,
        name=f"replay-{msg.run_id}",
    )
    t.start()


def _replay_from_files(
    run_dir: str, run_id: str, experiment: str, attempt: int,
    from_seq: int, to_seq: int, metric_limit: int | None, conn: ConnState,
) -> None:
    """Re-send the log bytes [*from_seq*, *to_seq*) of *run_dir*, then each metric
    line (up to *metric_limit* of them) numbered as when first sent (its line in
    metrics.jsonl); the manager ignores the ones it already has."""
    try:
        with open(os.path.join(run_dir, "training.log"), "rb") as f:
            f.seek(from_seq)
            missed = f.read(max(0, to_seq - from_seq))
    except OSError:
        missed = b""
    start = from_seq
    for chunk in line_chunks(missed):
        if conn.closed:
            return
        conn.send_queue.put(encode(MsgLog(run_id=run_id, experiment=experiment, attempt=attempt, start=start,
                                          seq=start + len(chunk), data=chunk.decode("utf-8", errors="replace"))))
        start += len(chunk)
    try:
        with open(os.path.join(run_dir, "metrics.jsonl"), "rb") as f:
            for seq, raw in enumerate(f, 1):
                if (metric_limit is not None and seq > metric_limit) or conn.closed:
                    break
                try:
                    rec: dict[str, Any] = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                conn.send_queue.put(encode(MsgMetric(
                    run_id=run_id, experiment=experiment, attempt=attempt,
                    step=rec.get("step", 0), data={k: v for k, v in rec.items() if k != "step"}, seq=seq)))
    except OSError:
        pass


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
    with state.log_lock:
        _replay_from_files(state.scratch_path, run_id, state.experiment, state.attempt,
                           log_seq, state.log_seq, None, conn)
        state.pending_log.clear()
        state.sent_seq = state.log_seq


def _replay_finished_thread(msg: MsgReplay, result: MsgResult, conn: ConnState) -> None:
    """Re-send a finished run's log from *msg.log_seq* up to what its result says
    it sent, and every metric line it says it sent."""
    paths = _run_dir_paths(msg.experiment, msg.run_id)
    if paths is not None:
        _replay_from_files(paths[1], msg.run_id, msg.experiment, result.attempt,
                           msg.log_seq, result.log_seq, result.metric_seq, conn)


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
    return os.path.join(_user_tmp_dir(), f"worker-{port}.sock")


def _user_tmp_dir() -> str:
    """This user's own directory in the system temp dir, created 0700 and checked
    to be owned by this user (see ``_worker_bundle.private_dir``)."""
    return _worker_bundle.private_dir(os.path.join(tempfile.gettempdir(), f"mlsweep-{os.getuid()}"))


def _legacy_port_holder(port: int) -> bool:
    """Whether a worker of this user from before the port lock moved holds *port*.

    Such a worker locks ``/tmp/.mlsweep_worker_port_<port>.lock``.  Only a file
    this user owns counts, and only once binding the port has failed.
    """
    try:
        fd = os.open(f"/tmp/.mlsweep_worker_port_{port}.lock", os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return False
    try:
        if os.fstat(fd).st_uid != os.getuid():
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False
    finally:
        os.close(fd)


def _ipc_thread(sock_path: str, listener: socket.socket | None = None) -> None:
    """Accept connections from training scripts and route metric/sync messages.

    *listener* is a socket already listening at *sock_path*, kept across a switch.
    """
    if listener is None:
        try:
            os.unlink(sock_path)
        except OSError:
            pass
        ipc_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            ipc_sock.bind(sock_path)
        except OSError as exc:
            ipc_sock.close()
            print(f"  WARNING  cannot listen for loggers at {sock_path}: {exc}; "
                  f"runs' metrics will not be recorded", file=sys.stderr, flush=True)
            return
        ipc_sock.listen(50)
    else:
        ipc_sock = listener
    _freezer.join("ipc-accept")
    try:
        ipc_sock.settimeout(0.25)
        while not _shutdown_event.is_set():
            _freezer.checkpoint("ipc-accept", lambda: {"fd": ipc_sock.fileno()})
            try:
                client, _ = ipc_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            _start_ipc_conn(client)
    finally:
        _freezer.leave("ipc-accept")
        ipc_sock.close()
        try:
            os.unlink(sock_path)
        except OSError:
            pass


def _start_ipc_conn(sock: socket.socket, buf: bytes = b"", rs: "RunState | None" = None,
                    claimed: bool = False) -> None:
    """Serve one logger connection on its own thread.  *buf*, *rs* and *claimed* carry on
    where a connection kept across a switch was."""
    global _ipc_unclaimed
    name = f"ipc:{sock.fileno()}"
    # Counted here, not in its thread, so that _drain_ipc's barrier covers it, and
    # joined here, so that a freeze waits for it to park.
    with _lock:
        if not claimed:
            _ipc_unclaimed += 1
        elif rs is not None:
            rs.ipc_conns += 1
    _freezer.join(name)
    threading.Thread(target=_ipc_conn_thread, args=(sock, name, buf, rs, claimed), daemon=True).start()


def _ipc_conn_thread(sock: socket.socket, name: str, buf: bytes = b"", rs: "RunState | None" = None,
                     claimed: bool = False) -> None:
    """Handle one IPC connection from a training script.

    The connection counts toward its run's ``ipc_conns`` from its first message
    until it closes, so the run's result is only sent once it has drained.
    """
    global _ipc_unclaimed

    def describe() -> dict[str, Any]:
        return {"fd": sock.fileno(), "buf": base64.b64encode(buf).decode(), "claimed": claimed,
                "key": [rs.experiment, rs.run_id] if rs is not None else None}

    try:
        sock.settimeout(0.25)
        while True:
            # Whole lines are handled below before coming back here, so buf holds
            # at most part of one: a switch can carry it over.
            _freezer.checkpoint(name, describe)
            try:
                chunk = sock.recv(65536)
            except socket.timeout:
                continue
            if not chunk:
                break
            *lines, buf = (buf + chunk).split(b"\n")
            batch: list[list[Any]] = []
            for line_bytes in lines:
                line_bytes = line_bytes.strip()
                if not line_bytes:
                    continue
                try:
                    msg: dict[str, Any] = json.loads(line_bytes)
                except json.JSONDecodeError:
                    continue
                if msg.get("type") == _IPC_BARRIER:
                    sock.settimeout(_IPC_DRAIN_TIMEOUT)
                    sock.sendall(b"\n")
                    sock.settimeout(0.25)
                    continue
                if not claimed:
                    with _ipc_cond:
                        claimed = True
                        _ipc_unclaimed -= 1
                        rs = _ipc_run_state_locked(msg)
                        if rs is not None:
                            rs.ipc_conns += 1
                        _ipc_cond.notify_all()
                _handle_ipc_msg(msg, rs, batch)
            _send_metrics(rs, batch)
    except OSError:
        pass
    finally:
        _freezer.leave(name)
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


def _send_metrics(state: "RunState | None", batch: list[list[Any]]) -> None:
    """Send the metrics gathered from one read of a logger's socket, in one message."""
    if batch and state is not None:
        _send_run_msg(encode(MsgMetrics(run_id=state.run_id, experiment=state.experiment,
                                        attempt=state.attempt, items=batch)))


def _handle_ipc_msg(msg: dict[str, Any], state: RunState | None, batch: "list[list[Any]] | None" = None) -> None:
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
        # The line and its number go together, so a replay (which numbers the
        # file's lines) agrees with what was sent.
        with state.log_lock:
            if state.ended:
                return
            try:
                if state.metrics_fh is None:
                    state.metrics_fh = open(metrics_path, "ab", buffering=0)
                state.metrics_fh.write(line.encode())
            except OSError:
                pass
            state.metric_seq += 1
            seq = state.metric_seq
        secs, total = opt_float(msg.get("step_seconds")), opt_int(msg.get("total_steps"))
        if batch is not None and _metric_batches:
            batch.append([step, data, seq, secs, total])
            return
        _send_run_msg(encode(MsgMetric(
            run_id=run_id, experiment=state.experiment, attempt=state.attempt, step=step, data=data,
            step_seconds=secs, total_steps=total, seq=seq)))

    elif msg_type == "sync":
        _request_push(state.experiment, state.run_id, state.attempt, final=False)

    elif msg_type == "heartbeat":
        _send_run_msg(encode(MsgHeartbeat(run_id=run_id, experiment=state.experiment,
                                          attempt=state.attempt)))


# ── GPU stats polling ─────────────────────────────────────────────────────────


def _query_gpu_stats() -> list[dict[str, Any]]:
    """Return per-GPU utilization stats from nvidia-smi or rocm-smi."""
    if shutil.which("nvidia-smi"):
        try:
            stdout = run_tool(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total,name",
                               "--format=csv,noheader,nounits"], timeout=5)
            if stdout is not None:
                stats: list[dict[str, Any]] = []
                for line in stdout.strip().splitlines():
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
            stdout = run_tool(["rocm-smi", "--showuse", "--showmeminfo", "vram", "--showproductname", "--json"],
                              timeout=5)
            if stdout is not None:
                data = json.loads(stdout)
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


# ── Switching to other code ───────────────────────────────────────────────────
#
# MsgUpgrade asks the worker to run other code without stopping its runs:
#
#   1. Unpack the bundle (if one came) and check that the new code starts and
#      reads this code's handoff format (--handoff-check).
#   2. Hold runs that arrive from now on, and tell the manager "switching".  It
#      stops placing runs here and answers MsgSwitchAck, after which nothing
#      new is sent here.
#   3. Wait for runs setting up or finishing to be through with it, then stop
#      every thread that reads from a pipe or socket (see _Freezer).
#   4. Write the handoff file, close the manager connections, and exec the new
#      code with --handoff.  The pid, the training processes (still our
#      children), their output pipes, the logger sockets and the listening port
#      all carry over.  The manager reconnects and the new code says hello,
#      reporting the runs as resuming.
#
# Anything that fails before the exec calls the switch off, and the worker
# carries on as before.  If the new code cannot restore the handoff, it execs
# the old code back with it (``fallback``).

HANDOFF_FORMAT = 1
_SWITCH_ACK_WAIT = 30.0
_SWITCH_SETUP_WAIT = _env_seconds("MLSWEEP_SWITCH_SETUP_WAIT", 600.0)
_SWITCH_PARK_WAIT = 15.0
# The longest a switch takes once it tells the manager "switching" (with time to exec).
_SWITCH_DEADLINE = _SWITCH_ACK_WAIT + _SWITCH_SETUP_WAIT + _SWITCH_PARK_WAIT + 60
_switch_ack = threading.Event()
_switch_busy = threading.Lock()  # one switch at a time
# Where the switch under way is: "staging", "awaiting_ack" (it told the manager
# "switching"), or "" for none.  The bundle it switches to goes with it.
_switch_phase = ""
_switch_bundle = ""


def _default_bundle_root() -> str:
    """Where bundles go on this host: beside the one this worker runs from, else the default."""
    return os.path.dirname(_BUNDLE_DIR) if _BUNDLE_DIR else _worker_bundle.local_root()


def _worker_args() -> list[str]:
    """This worker's command-line arguments, without --handoff."""
    args = sys.argv[1:]
    out: list[str] = []
    i = 0
    while i < len(args):
        if args[i] == "--handoff":
            i += 2
            continue
        if args[i].startswith("--handoff="):
            i += 1
            continue
        out.append(args[i])
        i += 1
    return out


def _own_command() -> list[str]:
    """The interpreter and module or script that started this process, without the worker's arguments."""
    orig = list(getattr(sys, "orig_argv", []) or [sys.executable, *sys.argv])
    prefix = orig[:len(orig) - (len(sys.argv) - 1)]
    return [sys.executable, *prefix[1:]]


def _upgrade_status(state: str, error: str = "", bundle: str = "", deadline: float = 0.0) -> None:
    _send_run_msg(encode(MsgUpgradeStatus(state=state, error=error, bundle=bundle, deadline=deadline)))


def _handle_upgrade(msg: MsgUpgrade) -> None:
    if not _switch_busy.acquire(blocking=False):
        # A manager that reconnected asks again.  If this switch already told the
        # old connection "switching", that ack will never come: tell this one.
        # While it is still staging, its status goes to this connection anyway.
        if _switch_phase == "awaiting_ack":
            _upgrade_status("switching", bundle=_switch_bundle,
                            deadline=_SWITCH_DEADLINE)
        return
    threading.Thread(target=_switch_thread, args=(msg,), daemon=True, name="switch").start()


def _stage(msg: MsgUpgrade, run: Callable[..., "subprocess.CompletedProcess[str]"] = subprocess.run) -> list[str]:
    """Unpack *msg*'s bundle and check that its code can take over; return the command to exec it."""
    if msg.data:
        target = _worker_bundle.unpack(base64.b64decode(msg.data), _default_bundle_root(), msg.bundle)
        command = [sys.executable, os.path.join(target, _worker_bundle.LAUNCHER)]
    elif msg.bundle:
        if "/" in msg.bundle or msg.bundle.startswith("."):
            raise RuntimeError(f"not a bundle id: {msg.bundle!r}")
        root = _worker_bundle.private_dir(_default_bundle_root())
        target = os.path.join(root, msg.bundle)
        if not _worker_bundle.verified(target, msg.bundle):
            raise RuntimeError(f"bundle {msg.bundle} is not on this host (or its files do not match "
                               f"its id) and none was sent")
        command = [sys.executable, os.path.join(target, _worker_bundle.LAUNCHER)]
    else:
        command = _own_command()
    r = run([*command, "--handoff-check"], capture_output=True, text=True, timeout=120)
    formats = r.stdout.split()[1:] if r.stdout.startswith("HANDOFF ") else []
    if r.returncode != 0 or str(HANDOFF_FORMAT) not in formats:
        why = (r.stderr.strip().splitlines() or [r.stdout.strip() or f"exit code {r.returncode}"])[-1]
        raise RuntimeError(f"the new code cannot take over from this one: {why}")
    return command


def _switch_thread(msg: MsgUpgrade) -> None:
    global _switch_phase, _switch_bundle
    _switch_phase, _switch_bundle = "staging", msg.bundle
    try:
        try:
            command = _stage(msg)
        except Exception as exc:
            print(f"[worker] not switching to {msg.bundle or 'the code on disk'}: {exc}", file=sys.stderr, flush=True)
            _upgrade_status("failed", str(exc), msg.bundle)
            return
        _switch_ack.clear()
        with _freezer.cond:
            _freezer.holding = True
        _switch_phase = "awaiting_ack"
        _upgrade_status("switching", bundle=msg.bundle,
                        deadline=_SWITCH_DEADLINE)
        if not _switch_ack.wait(_SWITCH_ACK_WAIT):
            _call_off(msg, "the manager did not acknowledge the switch")
            return
        _switch_phase = "freezing"
        records, why = _freezer.freeze(_SWITCH_SETUP_WAIT, _SWITCH_PARK_WAIT)
        if records is None:
            _call_off(msg, why)
            return
        try:
            if _term_requested:
                raise RuntimeError("the worker was told to stop (SIGTERM)")
            path = _write_handoff(records, fallback=_fallback_command())
            _close_manager_connections()
            print(f"[worker] switching to {msg.bundle or 'the code on disk'}", file=sys.stderr, flush=True)
            os.execv(command[0], [*command, *_worker_args(), "--handoff", path])
        except BaseException as exc:  # the exec did not happen: carry on with this code
            _call_off(msg, f"could not switch: {exc!r}")
    finally:
        _switch_phase = ""
        if _switch_busy.locked():
            _switch_busy.release()


def _call_off(msg: MsgUpgrade, why: str) -> None:
    # Thaw first: nothing after it may keep the worker frozen.
    for held in _freezer.thaw():
        _start_run(held)
    print(f"[worker] switch called off: {why}", file=sys.stderr, flush=True)
    _upgrade_status("failed", why, msg.bundle)


def _close_manager_connections() -> None:
    """Send what is queued for the manager, then close its connections.  Lines a
    run logged meanwhile go out first; the rest the new code sends."""
    with _lock:
        runs = list(_in_flight.values())
        conns = list(_connections)
    for rs in runs:
        with rs.log_lock:
            _flush_log_locked(rs)
    for c in conns:
        c.send_queue.put(None)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not all(c.closed for c in conns):
        time.sleep(0.01)
    for c in conns:
        try:
            c.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


def _inheritable(fd: int) -> int:
    os.set_inheritable(fd, True)
    return fd


# The RunState fields a run's handoff record carries (beside what its monitor
# records), restored as they were.  A field missing from an older record keeps
# its default.
_HANDOFF_RUN_FIELDS = ("run_id", "experiment", "attempt", "scratch_path", "gpu_ids", "pids", "code_dir",
                       "cancelled", "kill_at", "started_at", "log_seq", "sent_seq", "metric_seq", "env_dir")


def _write_handoff(records: dict[str, dict[str, Any]], fallback: list[str]) -> str:
    """Write what the new code needs into a file only this user can read, and mark
    the descriptors it names inheritable.  Returns its path."""
    assert _server_sock is not None
    with _lock:
        runs = []
        for name, rec in records.items():
            if not name.startswith("run:"):
                continue
            rs = _in_flight[(rec["key"][0], rec["key"][1])]
            runs.append({**rec, "fd": _inheritable(rec["fd"]),
                         **{f: getattr(rs, f) for f in _HANDOFF_RUN_FIELDS}})
        ipc = [{**rec, "fd": _inheritable(rec["fd"])} for name, rec in records.items() if name.startswith("ipc:")]
        push = [[k[0], k[1], a, f, n] for k, (a, f, _, n) in _push_queue.items()]
        push += [[k[0], k[1], a, f, n] for k, (a, f, n) in _push_current.items() if k not in _push_queue]
        doc = {
            "format": HANDOFF_FORMAT,
            "fallback": fallback,
            "port": _port,
            "server_fd": _inheritable(_server_sock.fileno()),
            "port_lock_fd": _inheritable(_port_lock.fileno()) if _port_lock is not None else None,
            "scratch_claim_fd": _inheritable(_scratch_claim.fileno()) if _scratch_claim is not None else None,
            "scratch_dir": _scratch_dir,
            "ipc_sock_path": _ipc_sock_path,
            "ipc_listen_fd": _inheritable(records["ipc-accept"]["fd"]) if "ipc-accept" in records else None,
            "health": {str(g): why for g, why in _health.health.items()},
            "link": dataclasses.asdict(_link) if _link is not None else None,
            "runs": runs,
            "ipc": ipc,
            "deferred": [dataclasses.asdict(m) for m in _deferred.values()],
            "held": [dataclasses.asdict(m) for m in _freezer.held],
            "unacked": [dataclasses.asdict(r) for r in _unacked_results.values()],
            "push": push,
            "acked": [list(x) for x in _acked],
            "pushed_final": [list(x) for x in _pushed_final],
        }
    path = os.path.join(_scratch_dir, f".handoff-{_port}.json")
    atomic_write(Path(path), json.dumps(doc).encode(), mode=0o600)  # it holds the token
    return path


def _restore(path: str) -> tuple[socket.socket, socket.socket | None, list[Callable[[], None]]]:
    """Take over from the code that wrote the handoff file at *path*.

    Returns the listening socket, the logger socket, and the steps that start
    the carried-over work, run once the worker's threads are up.  Raises if the
    file cannot be used, before anything has started.

    The whole file is read and checked before any descriptor it names is
    touched.  Then the descriptors are adopted.  If anything fails, they are
    left open and inheritable, as the old code passed them, so ``_fall_back``
    can hand them back to it.
    """
    with open(path) as handoff:
        doc = json.load(handoff)
    if doc.get("format") != HANDOFF_FORMAT:
        raise ValueError(f"handoff format {doc.get('format')!r}, this code reads {HANDOFF_FORMAT}")
    plan = _read_handoff(doc)
    try:
        return _adopt_handoff(plan)
    except BaseException:
        for fd in plan["fds"]:
            try:
                os.set_inheritable(fd, True)
            except OSError:
                pass
        raise


def _fd(value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"not a file descriptor: {value!r}")
    os.fstat(value)  # raises if it is not open
    return value


def _read_handoff(doc: dict[str, Any]) -> dict[str, Any]:
    """Everything a handoff document says, parsed and checked, with no descriptor touched."""
    def opt_fd(key: str) -> int | None:
        return _fd(doc[key]) if doc.get(key) is not None else None

    plan: dict[str, Any] = {
        "server_fd": _fd(doc["server_fd"]),
        "port_lock_fd": opt_fd("port_lock_fd"),
        "scratch_claim_fd": opt_fd("scratch_claim_fd"),
        "ipc_listen_fd": opt_fd("ipc_listen_fd"),
        "port": int(doc["port"]),
        "scratch_dir": str(doc["scratch_dir"]),
        "ipc_sock_path": str(doc["ipc_sock_path"]),
        "health": {int(g): why for g, why in doc["health"].items()},
        "link": _ManagerLink(**doc["link"]) if doc.get("link") else None,
        "unacked": [from_obj(r) for r in doc["unacked"]],
        "deferred": [from_obj(m) for m in doc["deferred"]],
        "push": [(str(e), str(r), int(a), bool(final), int(failures))
                 for e, r, a, final, failures in doc["push"]],
        "acked": [(str(e), str(r), int(a)) for e, r, a in doc["acked"]],
        "pushed_final": [(str(e), str(r), int(a)) for e, r, a in doc["pushed_final"]],
        "held": [from_obj(m) for m in doc["held"]],
    }
    for kind, msgs in (("unacked", plan["unacked"]), ("deferred", plan["deferred"]), ("held", plan["held"])):
        want = MsgResult if kind == "unacked" else MsgRun
        if not all(isinstance(m, want) for m in msgs):
            raise ValueError(f"the handoff's {kind} entries are not {want.__name__}s")
    runs = []
    for run in doc["runs"]:
        rs = RunState(**{f: run[f] for f in _HANDOFF_RUN_FIELDS if f in run}, monitored=True)
        if rs.sent_seq < rs.log_seq:  # logged but not sent before the switch
            try:
                with open(os.path.join(rs.scratch_path, "training.log"), "rb") as log:
                    log.seek(rs.sent_seq)
                    rs.pending_log.append(log.read(rs.log_seq - rs.sent_seq))
            except OSError:
                rs.sent_seq = rs.log_seq
        rcs = list(run["rcs"])
        runs.append({"rs": rs, "fd": _fd(run["fd"]), "partial": base64.b64decode(run["partial"]),
                     "exited": bool(run["exited"]), "artifacts_path": str(run["artifacts_path"]),
                     "run_dir": str(run["run_dir"]), "return_files": list(run["return_files"]),
                     "procs": [_AdoptedProc(int(pid), rc) for pid, rc in zip(rs.pids, rcs)]})
    plan["runs"] = runs
    ipc = []
    for conn in doc["ipc"]:
        key = conn.get("key")
        ipc.append({"fd": _fd(conn["fd"]), "buf": base64.b64decode(conn["buf"]),
                    "key": (str(key[0]), str(key[1])) if key else None, "claimed": bool(conn["claimed"])})
    plan["ipc"] = ipc
    fds = [plan["server_fd"], plan["port_lock_fd"], plan["scratch_claim_fd"], plan["ipc_listen_fd"],
           *(r["fd"] for r in runs), *(c["fd"] for c in ipc)]
    plan["fds"] = [fd for fd in fds if fd is not None]
    if len(set(plan["fds"])) != len(plan["fds"]):
        raise ValueError("the handoff names a file descriptor twice")
    return plan


def _adopt_handoff(plan: dict[str, Any]) -> tuple[socket.socket, socket.socket | None, list[Callable[[], None]]]:
    """Take ownership of what ``_read_handoff`` checked: the descriptors, and the worker's state."""
    global _scratch_dir, _ipc_sock_path, _port, _port_lock, _scratch_claim, _link
    socks: list[socket.socket] = []
    try:
        server = socket.socket(fileno=plan["server_fd"])
        socks.append(server)
        ipc_listener = None
        if plan["ipc_listen_fd"] is not None:
            ipc_listener = socket.socket(fileno=plan["ipc_listen_fd"])
            socks.append(ipc_listener)
        ipc_socks = []
        for conn in plan["ipc"]:
            sock = socket.socket(fileno=conn["fd"])
            socks.append(sock)
            ipc_socks.append(sock)
        # closefd=False: the worker holds these for its lifetime, and a failure
        # here must not close them under the code it falls back to.
        port_lock = os.fdopen(plan["port_lock_fd"], "w", closefd=False) if plan["port_lock_fd"] is not None else None
        scratch_claim = (os.fdopen(plan["scratch_claim_fd"], "w", closefd=False)
                         if plan["scratch_claim_fd"] is not None else None)
    except BaseException:
        for sock in socks:
            sock.detach()  # leave the descriptor open
        raise
    for fd in plan["fds"]:
        os.set_inheritable(fd, False)

    _port = plan["port"]
    _port_lock, _scratch_claim = port_lock, scratch_claim
    _scratch_dir = plan["scratch_dir"]
    _ipc_sock_path = plan["ipc_sock_path"]
    _health.health.update(plan["health"])
    if plan["link"] is not None:
        _link = plan["link"]

    starts: list[Callable[[], None]] = []
    now = time.time()
    with _lock:
        for res in plan["unacked"]:
            _unacked_results[(res.experiment, res.run_id)] = res
        for msg in plan["deferred"]:
            _deferred[(msg.experiment, msg.run_id)] = msg
        for e, r, a, final, failures in plan["push"]:
            _push_queue[(e, r)] = (a, final, time.monotonic(), failures)
        _acked.update(plan["acked"])
        _pushed_final.update(plan["pushed_final"])
        for run in plan["runs"]:
            rs = run["rs"]
            _in_flight[(rs.experiment, rs.run_id)] = rs
            _freezer.join(_run_member(rs.experiment, rs.run_id))

            def start_monitor(rs: RunState = rs, run: dict[str, Any] = run) -> None:
                threading.Thread(
                    target=_run_thread,
                    args=(run["procs"], rs, run["artifacts_path"], run["run_dir"], run["return_files"]),
                    kwargs={"fd": run["fd"], "partial": run["partial"], "exited": run["exited"]},
                    daemon=True, name=f"run-{rs.run_id}").start()
                if rs.kill_at:
                    timer = threading.Timer(max(0.0, rs.kill_at - now), _kill_if_still_running,
                                            args=((rs.experiment, rs.run_id), rs))
                    timer.daemon = True
                    timer.start()
            starts.append(start_monitor)
    for conn, sock in zip(plan["ipc"], ipc_socks):
        owner = _in_flight.get(conn["key"]) if conn["key"] else None
        starts.append(functools.partial(_start_ipc_conn, sock, conn["buf"], owner, conn["claimed"]))
    for m in plan["held"]:
        starts.append(functools.partial(_start_run, m))
    return server, ipc_listener, starts


# ── Output ─────────────────────────────────────────────────────────────────────
#
# A worker's stdout and stderr are the pipes of whatever started it, for a
# remote worker its ssh session.  When that manager goes away the pipes break,
# and a print raising BrokenPipeError could stop any thread mid-way: a switch
# stopped that way once left a worker frozen.  So writes never raise; after
# the pipe breaks, the output goes to a log file in the scratch dir instead.


class _Output:
    def __init__(self, stream: Any, fallback: Callable[[], str]) -> None:
        self._stream: Any = stream  # None once nothing can be written anywhere
        self._fallback = fallback
        self._lock = threading.Lock()
        self._broken = False

    def write(self, text: str) -> int:
        with self._lock:
            if not self._broken:
                try:
                    return int(self._stream.write(text))
                except (OSError, ValueError):
                    self._broken = True
                    try:
                        path = self._fallback()
                        self._stream = open(path, "a", buffering=1)
                        # The descriptors too, for what writes to them directly
                        # (faulthandler, the interpreter's own fatal errors).
                        for fd in (1, 2):
                            os.dup2(self._stream.fileno(), fd)
                    except OSError:
                        self._stream = None
            if self._stream is None:
                return len(text)
            try:
                return int(self._stream.write(text))
            except (OSError, ValueError):
                return len(text)

    def flush(self) -> None:
        with self._lock:
            try:
                if self._stream is not None:
                    self._stream.flush()
            except (OSError, ValueError):
                self._broken = True

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


def _guard_output() -> None:
    def log_path() -> str:
        return os.path.join(_scratch_dir, f".worker-{_port}.log")
    if not isinstance(sys.stdout, _Output):
        sys.stdout = _Output(sys.stdout, log_path)
    if not isinstance(sys.stderr, _Output):
        sys.stderr = _Output(sys.stderr, log_path)


# ── Accept loop ────────────────────────────────────────────────────────────────


def _accept_loop(server_sock: socket.socket) -> None:
    """Accept incoming controller connections."""
    server_sock.settimeout(0.25)
    _freezer.join("accept")
    while not _shutdown_event.is_set():
        if _term_requested:
            _shutdown_event.set()
            break
        _freezer.checkpoint("accept", dict)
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

    _freezer.leave("accept")
    server_sock.close()


# ── Entry point ────────────────────────────────────────────────────────────────


def main() -> None:
    try:
        global _scratch_dir, _remote_dir, _token, _device_override, _max_jobs_per_gpu
        global _port, _server_sock, _port_lock, _ipc_sock_path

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
        # A switch (see _switch_thread): take over from the code that wrote this file.
        parser.add_argument("--handoff", default=None, help=argparse.SUPPRESS)
        # Print the handoff formats this code reads, and exit.
        parser.add_argument("--handoff-check", action="store_true", help=argparse.SUPPRESS)
        args = parser.parse_args()

        if args.handoff_check:
            print(f"HANDOFF {HANDOFF_FORMAT}", flush=True)
            return
        # Before anything else prints: after a switch, the pipes may be long broken.
        _guard_output()
        _claim_own_code()

        if args.color:
            set_color(True)

        _scratch_dir = args.scratch_dir
        _remote_dir = args.remote_dir or os.getcwd()
        _token = args.token
        _max_jobs_per_gpu = args.jobs
        _health.enabled = not args.no_device_probe
        if args.devices:
            _device_override = [int(x) for x in args.devices.split(",")]

        starts: list[Callable[[], None]] = []
        ipc_listener: socket.socket | None = None
        if args.handoff:
            try:
                server_sock, ipc_listener, starts = _restore(args.handoff)
            except BaseException as exc:
                _fall_back(args.handoff, exc)
                raise
            try:
                os.unlink(args.handoff)
            except OSError:
                pass
            print(f"[worker] switched to {BUNDLE_ID or 'the code on disk'} ({CODE_FINGERPRINT}); "
                  f"kept {len(_in_flight)} run(s)", file=sys.stderr, flush=True)
        else:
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
            if args.port != 0:
                # In this user's own directory: a lock file in /tmp itself could
                # be made or held by another user, and a worker that saw it held
                # would report a port some other process listens on.
                lock_path = os.path.join(_user_tmp_dir(), f"worker-port-{args.port}.lock")
                _port_lock = open(lock_path, "w")
                try:
                    fcntl.flock(_port_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    fcntl.flock(_port_lock, fcntl.LOCK_SH)  # blocks until winner is listening
                    print(f"PORT={args.port}", flush=True)
                    sys.exit(0)

            # Bind TCP port (fixed or ephemeral)
            server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                server_sock.bind(("", args.port))
            except OSError as exc:
                if exc.errno == errno.EADDRINUSE and args.port and _legacy_port_holder(args.port):
                    print(f"PORT={args.port}", flush=True)
                    sys.exit(0)
                raise
            _port = server_sock.getsockname()[1]
            server_sock.listen(10)

            # Downgrade to LOCK_SH — unblocks any losers waiting to relay the port.
            if _port_lock is not None:
                fcntl.flock(_port_lock, fcntl.LOCK_SH)

            # Before the hello reports it, so the manager looks for runs in the right place.
            _scratch_dir = _claim_scratch_dir(_scratch_dir, _port)

            # Print port so the controller can read it and connect
            print(f"PORT={_port}", flush=True)

            # A port-specific socket name, so several workers on one host
            # (e.g. concurrent test workers) don't clobber each other's sockets.
            _ipc_sock_path = _ipc_socket_path(_port)
        _server_sock = server_sock
        # Ignore SIGHUP so brief SSH disconnects don't kill the worker
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        # kill, systemd's stop: stop the runs as MsgShutdown does (see _on_sigterm).
        signal.signal(signal.SIGTERM, _on_sigterm)

        # The IPC thread takes logger.py connections.
        ipc_t = threading.Thread(target=_ipc_thread, args=(_ipc_sock_path, ipc_listener), daemon=True)
        ipc_t.start()

        gpu_t = threading.Thread(target=_gpu_stats_thread, daemon=True)
        gpu_t.start()
        if _health.enabled:
            # Started before the accept loop, so the probes run while the manager connects.
            threading.Thread(target=_probe_thread, daemon=True).start()
        threading.Thread(target=_log_flush_thread, daemon=True).start()
        threading.Thread(target=_sweep_thread, daemon=True, name="scratch-sweep").start()
        for i in range(_PUSH_THREADS):
            threading.Thread(target=_push_thread, daemon=True, name=f"push-{i}").start()
        for start in starts:
            start()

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


# The bundle directory of the code this worker runs: the one it was started
# from, or for a worker not started from one (on the manager's machine) a copy
# of the code it loaded.  That worker switches to the code on disk, so after a
# switch the code it ran is gone, and a new version that cannot restore the
# handoff would have nothing to go back to.  The worker holds the directory's
# lock (see _worker_bundle.hold) for as long as it runs.
_code_dir: str | None = None
_code_hold: Any = None


def _claim_own_code() -> None:
    global _code_dir, _code_hold
    if _BUNDLE_DIR:
        _code_dir, _code_hold = _BUNDLE_DIR, _worker_bundle.hold(_BUNDLE_DIR)
        return
    try:
        bundle = _worker_bundle.build()
        target = _worker_bundle.unpack(bundle.data, _default_bundle_root(), bundle.id)
    except Exception as exc:  # without it a switch can still go ahead, with no way back
        print(f"[worker] could not keep a copy of this worker's code: {exc!r}", file=sys.stderr, flush=True)
        return
    if code_fingerprint(Path(target) / "mlsweep") != CODE_FINGERPRINT:
        return  # the files changed since they were imported: not the code this process runs
    _code_dir, _code_hold = target, _worker_bundle.hold(target)


def _fallback_command() -> list[str]:
    """How to start this worker's own code again, for a new version that cannot take over."""
    if _code_dir:
        return [sys.executable, os.path.join(_code_dir, _worker_bundle.LAUNCHER), *_worker_args()]
    return [*_own_command(), *_worker_args()]


def _fall_back(handoff: str, exc: BaseException) -> None:
    """The handoff could not be restored: exec the code that wrote it, which can."""
    try:
        with open(handoff) as f:
            fallback = json.load(f).get("fallback") or []
    except (OSError, ValueError):
        fallback = []
    print(f"[worker] ERROR taking over after a switch: {exc!r}", file=sys.stderr, flush=True)
    if fallback and fallback != [*_own_command(), *_worker_args()]:
        print("[worker] going back to the code that was running", file=sys.stderr, flush=True)
        os.execv(fallback[0], [*fallback, "--handoff", handoff])


if __name__ == "__main__":
    main()
