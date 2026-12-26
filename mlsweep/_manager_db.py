"""SQLite database layer for mlsweep manager.

Provides:
  - Schema initialisation (tables, indexes)
  - Data-class row types: JobRecord, ExperimentRecord, WorkerRecord, ArtifactRecord
  - Full CRUD async functions for every entity
  - Bulk / query helpers used by the manager scheduler and HTTP API

Write convention
----------------
All mutating statements that use ``RETURNING *`` must go through ``_exec_one``
or ``_exec_all`` rather than the bare ``cursor = await db.execute(...)`` form.
See the comment block above those helpers for the full explanation.  The caller
is always responsible for ``await db.commit()`` so that multiple writes can share
one transaction (batching).
"""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import dataclasses
import itertools
import shlex
import sys
import time
import zlib
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Coroutine, Iterable, Literal, NamedTuple, Sequence, TypeVar, get_args

import aiosqlite

from mlsweep._shared import (
    NON_SCHEDULABLE_EXPERIMENT_STATUSES,
    spec_note,
    validate_artifact_id,
    validate_experiment_dir,
    validate_run_id,
)
from mlsweep._sweep import SkipIndex

_T = TypeVar("_T")

# "pruned": stopped early by the sweep's PRUNE rule (a result, not a failure).
JobStatus = Literal["pending", "dispatched", "running", "done", "failed", "xfailed", "cancelled", "pruned"]
ExperimentStatus = Literal["running", "paused", "completed", "aborted"]

JOB_STATUSES: tuple[JobStatus, ...] = get_args(JobStatus)
ACTIVE_JOB_STATUSES: tuple[JobStatus, ...] = ("dispatched", "running")
FINISHED_JOB_STATUSES: tuple[JobStatus, ...] = ("done", "failed", "xfailed", "cancelled", "pruned")


def _sqlite_has_fts5() -> bool:
    """Whether this SQLite library has the fts5 module (every connection shares it)."""
    con = sqlite3.connect(":memory:")
    try:
        con.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        return True
    except sqlite3.OperationalError:
        return False
    finally:
        con.close()


# Capture search uses the full-text index only when SQLite has fts5.
HAS_FTS5 = _sqlite_has_fts5()


def _marks(values: Sequence[Any]) -> str:
    """``?,?,...``: one bound-parameter placeholder per value.

    Only for short, bounded lists.  For lists that grow with a sweep use
    ``_in_list``: SQLite caps the number of bound parameters.
    """
    return ",".join("?" * len(values))


def _json_or(text: str | None, kind: type) -> Any:
    """*text* decoded if it is JSON of *kind*, else an empty *kind*.

    For stored JSON a result or a pass reads: a bad row must not stop them.
    """
    try:
        value = json.loads(text) if text else kind()
    except ValueError:
        return kind()
    return value if isinstance(value, kind) else kind()


def _in_list(column: str, values: Sequence[Any]) -> tuple[str, str]:
    """``column IN (...)`` over *values* as one JSON parameter, whatever their number."""
    return f"{column} IN (SELECT value FROM json_each(?))", json.dumps(list(values))


def _sql_in(statuses: Sequence[str]) -> str:
    """``status IN (...)`` for a fixed tuple of status constants (never user input)."""
    return "status IN (" + ", ".join(f"'{s}'" for s in statuses) + ")"


# Restricts a jobs query to the experiments of one campaign (one bound parameter).
_IN_CAMPAIGN = "experiment_id IN (SELECT experiment_id FROM experiments WHERE campaign = ?)"

_ACTIVE_IN = _sql_in(ACTIVE_JOB_STATUSES)
_UNFINISHED_IN = _sql_in(("pending", *ACTIVE_JOB_STATUSES))
_FINISHED_IN = _sql_in(FINISHED_JOB_STATUSES)
# A ``disconnected`` worker was taken out of the pool on purpose (the System
# page's Disconnect, ``mlsweep workers rm``).  It is still listed, so the
# Connect dialog can bring it back, but a manager restart does not relaunch it.
# A ``removed`` worker was forgotten: its row stays (jobs reference it) but it
# is not listed at all.  Only adding the worker again (``upsert_worker``)
# brings back either one.
WorkerStatus = Literal["offline", "connected", "reconnecting", "updating", "dead",
                       "disconnected", "removed"]
RETIRED_WORKER_STATUSES: tuple[WorkerStatus, ...] = ("disconnected", "removed")


# ===============================================================================
# Row types
# ===============================================================================


@dataclass(order=False)
class ExperimentRecord:
    """A registered sweep experiment."""

    experiment_id: str
    name: str
    submit_time: datetime
    campaign: str
    controller_id: str | None = None
    note: str | None = None
    status: ExperimentStatus = "running"
    expected_jobs: int = 0
    singular_dims: str = "[]"  # JSON list of dim names that are singular probes
    max_concurrent: int = 0  # max simultaneously-running jobs for this exp; 0 = unlimited
    skip_rules: str = "{}"  # JSON {dim: {monotonic, singular, _values}} for should_skip; {} = none
    metric: str | None = None  # ranking metric for this sweep (e.g. "val_loss")
    goal: str | None = None  # ranking direction: "minimize" | "maximize"
    optimize: str | None = None  # JSON spec of a Bayesian sweep the manager runs (see _sweep.py)
    controls: str | None = None  # JSON MAX_RUNTIME / PRUNE / METRIC_CHECK settings (see _sweep.py)


@dataclass(order=False)
class WorkerRecord:
    """A worker that has connected at least once."""

    worker_id: str
    host: str
    remote_dir: str
    status: WorkerStatus = "offline"
    last_seen: datetime | None = None
    scratch_dir: str | None = None
    port: int = 7890
    ssh_key: str | None = None
    venv: str | None = None
    devices: str | None = None  # JSON list of ints: the configured --devices narrowing, if any
    unhealthy_devices: str | None = None  # JSON list of ints excluded by the CUDA probe
    reported_devices: str | None = None  # JSON list of ints: the GPUs its last hello offered
    removed_devices: str | None = None  # JSON list of ints taken out of its pool by hand
    legacy_pool: str | None = None  # JSON list: its pool before the pool kept removals apart (see init_db)
    last_error: str | None = None  # human-readable reason for the last failure
    tunnel: bool = False  # reached through an SSH local forward, not by dialing its port


@dataclass(order=False)
class JobRecord:
    """A single run / job tracked in the database.

    This is the canonical row for both pending and completed jobs.  The
    in-memory pending list holds a subset of these rows (status='pending').
    """

    run_id: str
    experiment_id: str
    priority: int
    submit_time: datetime
    command: str  # JSON list of strings
    status: JobStatus = "pending"
    dispatch_time: datetime | None = None
    start_time: datetime | None = None
    finish_time: datetime | None = None
    elapsed: float | None = None
    exit_code: int | None = None
    worker_id: str | None = None
    env: str = "{}"  # JSON object
    artifact_id: str | None = None
    setup_command: str | None = None
    gpus_per_run: int = 1
    nodes_per_run: int = 1
    set_dist_env: bool = False
    run_from: str | None = None
    return_files: str = "[]"  # JSON list of strings
    files: str = "{}"  # JSON object: {rel_path: text_content}
    retry_count: int = 0
    max_retries: int = 2
    combo: str = "{}"  # JSON object
    dispatched_gpu_ids: str | None = None  # JSON list of ints, set on dispatch
    label: str | None = None
    job_key: int = 0  # integer id used by the logs and metrics tables
    attempt: int = 0  # number of times the job has been dispatched
    reason: str | None = None  # why the manager ended or flagged the run (timeout, pruned, missing metric)
    move_to: str | None = None  # experiment to move the run to once it finishes (``mlsweep move``)
    # The latest attempt's pushed outputs: None (nothing pushed yet, or the run
    # never finished), "pending" (finished; its worker is still pushing),
    # "synced", "partial" (some files stayed on the worker) or "failed".
    outputs_status: str | None = None
    outputs_reason: str | None = None

    @property
    def key(self) -> tuple[str, str]:
        """(experiment_id, run_id), how the manager identifies a run."""
        return (self.experiment_id, self.run_id)


@dataclass(order=False)
class ArtifactRecord:
    """A content-addressed artifact stored on the manager node."""

    artifact_id: str
    size_bytes: int | None = None
    stored_at: datetime | None = None


@dataclass(order=False)
class JobNodeRecord:
    """One node of a multi-node job (durable placement + per-node result)."""

    run_id: str
    experiment_id: str
    node_rank: int
    worker_id: str | None = None
    gpu_ids: str = "[]"  # JSON list of ints
    status: JobStatus = "dispatched"
    success: bool | None = None
    elapsed: float | None = None


# ===============================================================================
# Helpers – row → dict / dict → row
# ===============================================================================


def _row_to_job(row: sqlite3.Row) -> JobRecord:
    """Map a database row to a JobRecord."""
    return JobRecord(
        run_id=row["run_id"],
        experiment_id=row["experiment_id"],
        priority=row["priority"],
        submit_time=_utc(row["submit_time"]),
        command=row["command"],
        status=row["status"],
        dispatch_time=_maybe_utc(row["dispatch_time"]),
        start_time=_maybe_utc(row["start_time"]),
        finish_time=_maybe_utc(row["finish_time"]),
        elapsed=row["elapsed"],
        exit_code=row["exit_code"],
        worker_id=row["worker_id"],
        env=row["env"],
        artifact_id=row["artifact_id"],
        setup_command=row["setup_command"],
        gpus_per_run=row["gpus_per_run"],
        nodes_per_run=row["nodes_per_run"],
        set_dist_env=bool(row["set_dist_env"]),
        run_from=row["run_from"],
        return_files=row["return_files"],
        files=row["files"],
        retry_count=row["retry_count"],
        max_retries=row["max_retries"],
        combo=row["combo"],
        dispatched_gpu_ids=row["dispatched_gpu_ids"],
        label=row["label"],
        job_key=row["job_key"],
        attempt=row["attempt"],
        reason=row["reason"],
        move_to=row["move_to"],
        outputs_status=row["outputs_status"],
        outputs_reason=row["outputs_reason"],
    )


def _row_to_experiment(row: sqlite3.Row) -> ExperimentRecord:
    """Map a database row to an ExperimentRecord."""
    return ExperimentRecord(
        experiment_id=row["experiment_id"],
        name=row["name"],
        submit_time=_utc(row["submit_time"]),
        campaign=row["campaign"],
        controller_id=row["controller_id"],
        note=row["note"],
        status=row["status"],
        expected_jobs=row["expected_jobs"],
        singular_dims=row["singular_dims"],
        max_concurrent=row["max_concurrent"],
        skip_rules=row["skip_rules"],
        metric=row["metric"],
        goal=row["goal"],
        optimize=row["optimize"],
        controls=row["controls"],
    )


def _row_to_worker(row: sqlite3.Row) -> WorkerRecord:
    """Map a database row to a WorkerRecord."""
    return WorkerRecord(
        worker_id=row["worker_id"],
        host=row["host"],
        remote_dir=row["remote_dir"],
        status=row["status"],
        last_seen=_maybe_utc(row["last_seen"]),
        scratch_dir=row["scratch_dir"],
        port=row["port"],
        ssh_key=row["ssh_key"],
        venv=row["venv"],
        devices=row["devices"],
        unhealthy_devices=row["unhealthy_devices"],
        reported_devices=row["reported_devices"],
        removed_devices=row["removed_devices"],
        legacy_pool=row["legacy_pool"] if "legacy_pool" in row.keys() else None,
        last_error=row["last_error"],
        tunnel=bool(row["tunnel"]),
    )


def _row_to_artifact(row: sqlite3.Row) -> ArtifactRecord:
    """Map a database row to an ArtifactRecord."""
    return ArtifactRecord(
        artifact_id=row["artifact_id"],
        size_bytes=row["size_bytes"],
        stored_at=_maybe_utc(row["stored_at"]),
    )


def _utc(ts: float) -> datetime:
    """A REAL epoch-seconds column as a UTC datetime."""
    return datetime.fromtimestamp(ts, tz=timezone.utc)


def _maybe_utc(ts: float | None) -> datetime | None:
    return None if ts is None else _utc(ts)


def _now_epoch() -> float:
    """Return current time as a Unix timestamp (float)."""
    return datetime.now(timezone.utc).timestamp()


# ===============================================================================
# Write helpers
# ===============================================================================
#
# aiosqlite's Connection.execute() returns a Result object (aiosqlite/context.py)
# that is both awaitable and an async context manager.  Its __aexit__ closes the
# cursor, which resets the underlying SQLite statement to "not busy".  Without
# that close, Python 3.12+ commit() raises "cannot commit transaction - SQL
# statements in progress" when a RETURNING * statement was stepped but not yet
# finished (e.g. the last fetchone() left rows on the wire, or the cursor was
# never explicitly closed before commit).
#
# Rule for write functions: use _exec_one / _exec_all for any statement that
# produces rows (RETURNING *).  Plain `await db.execute(sql)` is safe for DML
# with no RETURNING clause because those statements step to completion during
# execute() itself.  Never write `cursor = await db.execute(sql)` on a
# RETURNING statement followed by a commit.
#
# The caller is responsible for `await db.commit()` (and rollback on error).
# Keeping commit at the call site preserves the ability to batch multiple
# _exec_* calls into a single transaction.


async def _exec_one(
    db: aiosqlite.Connection,
    sql: str,
    params: tuple[Any, ...] = (),
) -> sqlite3.Row | None:
    """Execute *sql* and return the first row, closing the cursor immediately.

    The caller must ``await db.commit()`` (or rollback) after this returns.
    """
    async with db.execute(sql, params) as cursor:
        return await cursor.fetchone()


async def _exec_all(
    db: aiosqlite.Connection,
    sql: str,
    params: tuple[Any, ...] = (),
) -> list[sqlite3.Row]:
    """Execute *sql* and return all rows, closing the cursor immediately.

    The caller must ``await db.commit()`` (or rollback) after this returns.
    """
    async with db.execute(sql, params) as cursor:
        return list(await cursor.fetchall())


# ===============================================================================
# Schema initialisation
# ===============================================================================


# Jobs are addressed by (experiment_id, run_id) everywhere except in the logs
# and metrics tables, which hold almost all of the data and so refer to a job
# by its integer job_key instead of repeating both ids on every row.  Each
# dispatch of a job is a new attempt; logs and metrics are kept per attempt so
# a retried run never collides with (or reads back) an earlier attempt's rows.
_JOBS_TABLE = """
    CREATE TABLE IF NOT EXISTS jobs (
        job_key            INTEGER PRIMARY KEY,
        run_id             TEXT NOT NULL,
        experiment_id      TEXT NOT NULL REFERENCES experiments(experiment_id),
        priority           INTEGER NOT NULL DEFAULT 0,
        status             TEXT NOT NULL DEFAULT 'pending',
        submit_time        REAL NOT NULL,
        dispatch_time      REAL,
        start_time         REAL,
        finish_time        REAL,
        elapsed            REAL,
        exit_code          INTEGER,
        worker_id          TEXT REFERENCES workers(worker_id),
        command            TEXT NOT NULL,
        env                TEXT NOT NULL DEFAULT '{}',
        artifact_id        TEXT REFERENCES artifacts(artifact_id),
        setup_command      TEXT,
        gpus_per_run       INTEGER NOT NULL DEFAULT 1,
        nodes_per_run      INTEGER NOT NULL DEFAULT 1,
        set_dist_env       INTEGER NOT NULL DEFAULT 0,
        run_from           TEXT,
        return_files       TEXT NOT NULL DEFAULT '[]',
        files              TEXT NOT NULL DEFAULT '{}',
        retry_count        INTEGER NOT NULL DEFAULT 0,
        max_retries        INTEGER NOT NULL DEFAULT 2,
        combo              TEXT NOT NULL DEFAULT '{}',
        dispatched_gpu_ids TEXT,
        label              TEXT,
        attempt            INTEGER NOT NULL DEFAULT 0,
        reason             TEXT,
        move_to            TEXT,
        outputs_status     TEXT,
        outputs_reason     TEXT,
        UNIQUE (experiment_id, run_id)
    )
"""

# While a run is live each metric step is its own row (data: JSON TEXT).
# When the run finishes, its rows are packed into one row (data: a zlib BLOB of
# "step<TAB>json" lines, keyed by the first step), which is several times smaller.
_METRICS_TABLE = """
    CREATE TABLE IF NOT EXISTS metrics (
        job_key  INTEGER NOT NULL,
        attempt  INTEGER NOT NULL,
        step     INTEGER NOT NULL,
        data     NOT NULL,
        PRIMARY KEY (job_key, attempt, step)
    ) WITHOUT ROWID
"""

# The outputs a worker pushed for each attempt (and node) of a job: the manifest
# last committed (mlsweep._outputs), whether it was the run's final push, and its
# size.  Kept per attempt, so an attempt's outputs can be found (and restored)
# after a later attempt replaced them in the output dir.  Its chunk hashes keep
# their objects in the store (see object GC).
_RUN_OUTPUTS_TABLE = """
    CREATE TABLE IF NOT EXISTS run_outputs (
        job_key  INTEGER NOT NULL,
        attempt  INTEGER NOT NULL,
        node     INTEGER NOT NULL DEFAULT 0,
        manifest TEXT NOT NULL,
        final    INTEGER NOT NULL DEFAULT 0,
        bytes    INTEGER NOT NULL DEFAULT 0,
        updated  REAL NOT NULL,
        PRIMARY KEY (job_key, attempt, node)
    )
"""

# A log row is a span of the run's training.log; seq is the byte offset just
# past it.  data is TEXT, or zlib-compressed UTF-8 as a BLOB when that is
# smaller.  Live rows are chunks of whole lines.  Once an attempt is finished,
# compact_log_attempt replaces its rows with one row of the same form.
# A rowid table, because WITHOUT ROWID wastes about a third of each page on
# rows this large.
_LOGS_TABLE = """
    CREATE TABLE IF NOT EXISTS logs (
        job_key  INTEGER NOT NULL,
        attempt  INTEGER NOT NULL,
        seq      INTEGER NOT NULL,
        data     NOT NULL,
        UNIQUE (job_key, attempt, seq)
    )
"""

def _pack_log(text: str, level: int = 6) -> str | bytes:
    """Compress a log chunk if that saves at least 10%."""
    raw = text.encode("utf-8")
    if len(raw) >= 256:
        packed = zlib.compress(raw, level)
        if len(packed) < len(raw) * 0.9:
            return packed
    return text


def _unpack_log(data: str | bytes) -> str:
    if isinstance(data, bytes):
        return zlib.decompress(data).decode("utf-8", errors="replace")
    return data


def _merge_metric_rows(rows: Sequence[tuple[int, str | bytes]]) -> dict[int, str]:
    """``{step: json}`` from per-step and packed metric rows.

    Per-step rows are already merged by ``insert_metric``, so the first row for
    a step is the whole dict.  A packed row (zlib BLOB) overwrites per-step rows
    for the same step.
    """
    by_step: dict[int, str] = {}
    for step, data in rows:
        if isinstance(data, str):
            by_step.setdefault(step, data)
    for _, data in rows:
        if isinstance(data, bytes):
            try:
                lines = zlib.decompress(data).decode("utf-8").split("\n")
            except (zlib.error, UnicodeDecodeError):
                continue  # a damaged row: lose it, not every read of the run
            for line in lines:
                s, _, d = line.partition("\t")
                if s.lstrip("-").isdigit():
                    by_step[int(s)] = d
    return by_step


def _merge_metric_json(datas: Sequence[str]) -> str | None:
    """One step's JSON dicts merged into one (later dicts win per key).

    ``None`` if none of them parses as a dict.
    """
    merged: dict[str, Any] | None = None
    for data in datas:
        try:
            d = json.loads(data)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(d, dict):
            merged = merged or {}
            merged.update(d)
    return None if merged is None else json.dumps(merged, separators=(",", ":"))


def _pack_metric_rows(
    rows: Sequence[tuple[int, str | bytes]],
    extra: Sequence[tuple[int, str]],
) -> tuple[int, bytes] | None:
    """``(first_step, zlib blob)`` for ``pack_metrics``; CPU-bound, run off the loop.

    Folds same-step dicts from the synced metrics.jsonl (which may have several
    ``log()`` calls at one step), then overlays the stored rows (which include
    any already-packed BLOB).  Live rows win on conflicting keys, and extra-only
    keys and steps are preserved.  Only steps with more than one source are
    parsed; the rest pass through as stored.
    """
    sources: dict[int, list[str]] = {}
    for step, data in [*extra, *_merge_metric_rows(rows).items()]:
        sources.setdefault(step, []).append(data)
    by_step: dict[int, str] = {}
    for step, datas in sources.items():
        merged = datas[0] if len(datas) == 1 else _merge_metric_json(datas)
        if merged is not None:
            by_step[step] = merged
    if not by_step:
        return None  # nothing readable to pack; the rows stay as they are
    text = "\n".join(f"{s}\t{by_step[s]}" for s in sorted(by_step)).encode("utf-8")
    return min(by_step), zlib.compress(text, 6)


async def pack_metrics(
    db: aiosqlite.Connection,
    job_key: int,
    attempt: int,
    extra: Sequence[tuple[int, str]] = (),
) -> None:
    """Pack a finished attempt's metrics into one compressed row.

    *extra* holds ``(step, json)`` rows from the run's synced metrics.jsonl;
    they fill in steps the live stream missed.
    """
    rows = [(r[0], r[1]) for r in await _exec_all(
        db, "SELECT step, data FROM metrics WHERE job_key = ? AND attempt = ?", (job_key, attempt),
    )]
    if len(rows) < 2 and not extra:
        return  # nothing to merge
    result = await asyncio.to_thread(_pack_metric_rows, rows, extra)
    if result is None:
        return
    first_step, packed = result
    await db.execute("DELETE FROM metrics WHERE job_key = ? AND attempt = ?", (job_key, attempt))
    await db.execute(
        "INSERT INTO metrics (job_key, attempt, step, data) VALUES (?, ?, ?, ?)",
        (job_key, attempt, first_step, packed),
    )
    await db.commit()


async def _add_missing_columns(
    db: aiosqlite.Connection, table: str, columns: dict[str, str],
) -> set[str]:
    """Add any of *columns* that *table* is missing (idempotent migration);
    returns the names it added.

    SQLite has no ``ADD COLUMN IF NOT EXISTS``, so the current column names are
    read from ``PRAGMA table_info`` first.  The table/column names come from
    module constants, never user input.
    """
    async with db.execute(f"PRAGMA table_info({table})") as cursor:
        existing = {row["name"] for row in await cursor.fetchall()}
    added = {name for name in columns if name not in existing}
    for name in added:
        await db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {columns[name]}")
    return added


async def _drop_columns(db: aiosqlite.Connection, table: str, columns: Sequence[str]) -> None:
    """Drop any of *columns* that *table* still has (idempotent migration).

    The names come from module constants, never user input.
    """
    async with db.execute(f"PRAGMA table_info({table})") as cursor:
        existing = {row["name"] for row in await cursor.fetchall()}
    for name in columns:
        if name in existing:
            await db.execute(f"ALTER TABLE {table} DROP COLUMN {name}")


async def _migrate_logs_to_rowid(db: aiosqlite.Connection) -> bool:
    """Rebuild a WITHOUT ROWID ``logs`` table as a rowid table, in one transaction.

    Returns True if the table was rebuilt.  An interrupted rebuild rolls back
    and leaves the old table as it was.
    """
    row = await _exec_one(db, "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'logs'")
    if row is None or "WITHOUT ROWID" not in row[0].upper():
        return False
    await db.execute("BEGIN")
    try:
        await db.execute("ALTER TABLE logs RENAME TO logs_old")
        await db.execute(_LOGS_TABLE)
        await db.execute(
            "INSERT INTO logs (job_key, attempt, seq, data) "
            "SELECT job_key, attempt, seq, data FROM logs_old ORDER BY job_key, attempt, seq"
        )
        await db.execute("DROP TABLE logs_old")
        await db.commit()
    except BaseException:
        await db.rollback()
        raise
    return True


# No foreign key on session_id: a sweep names the session it was typed into
# before the watcher has uploaded that session, and the link must wait for it.
_CAPTURE_LINKS_TABLE = """
    CREATE TABLE IF NOT EXISTS capture_links (
        session_id    TEXT NOT NULL,
        experiment_id TEXT NOT NULL REFERENCES experiments(experiment_id) ON DELETE CASCADE,
        source        TEXT NOT NULL DEFAULT 'auto',
        created_at    REAL NOT NULL,
        PRIMARY KEY (session_id, experiment_id)
    )
"""


async def _migrate_capture_links(db: aiosqlite.Connection) -> None:
    """Drop the session foreign key an earlier ``capture_links`` had, in one transaction."""
    row = await _exec_one(
        db, "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'capture_links'")
    if row is None or "capture_sessions" not in row[0]:
        return
    await db.execute("BEGIN")
    try:
        await db.execute("ALTER TABLE capture_links RENAME TO capture_links_old")
        await db.execute(_CAPTURE_LINKS_TABLE)
        await db.execute("INSERT INTO capture_links SELECT session_id, experiment_id, source, "
                         "created_at FROM capture_links_old "
                         "WHERE experiment_id IN (SELECT experiment_id FROM experiments)")
        await db.execute("DROP TABLE capture_links_old")
        await db.commit()
    except BaseException:
        await db.rollback()
        raise


# Bytes the WAL file is cut back to after a checkpoint.
_WAL_SIZE_LIMIT = 16 * 1024 * 1024


async def init_db(db: aiosqlite.Connection) -> None:
    """Create tables and indexes if they do not exist (idempotent).

    Enables WAL mode and foreign key enforcement on the connection.
    synchronous=NORMAL is safe under WAL and avoids an fsync on every
    commit, which matters because every log line and metric is a commit.

    Incremental auto-vacuum lets the log compactor give freed pages back to
    the filesystem.  It applies to a new database, and to an existing one at
    its next VACUUM.
    """
    db.row_factory = sqlite3.Row
    await db.execute("PRAGMA auto_vacuum=INCREMENTAL")
    await db.execute("PRAGMA journal_mode=WAL")
    await db.execute("PRAGMA synchronous=NORMAL")
    # SQLite reuses the WAL file without shrinking it, so a burst such as a
    # VACUUM would otherwise leave it at that size for good.
    await db.execute(f"PRAGMA journal_size_limit={_WAL_SIZE_LIMIT}")
    await db.execute("PRAGMA foreign_keys=ON")

    # ── experiments ─────────────────────────────────────────────────
    await db.execute("""
        CREATE TABLE IF NOT EXISTS experiments (
            experiment_id  TEXT PRIMARY KEY,
            name           TEXT NOT NULL,
            campaign       TEXT NOT NULL,
            submit_time    REAL NOT NULL,
            controller_id  TEXT,
            note           TEXT,
            status         TEXT NOT NULL DEFAULT 'running',
            expected_jobs  INTEGER NOT NULL DEFAULT 0,
            singular_dims  TEXT NOT NULL DEFAULT '[]',
            max_concurrent INTEGER NOT NULL DEFAULT 0,
            skip_rules     TEXT NOT NULL DEFAULT '{}',
            metric         TEXT,
            goal           TEXT,
            optimize       TEXT,
            controls       TEXT
        );
    """)
    # Idempotent migration for databases created before metric/goal existed.
    await _add_missing_columns(db, "experiments", {
        "metric": "TEXT", "goal": "TEXT",
        "optimize": "TEXT", "controls": "TEXT",
    })

    # ── workers ─────────────────────────────────────────────────────
    await db.execute("""
        CREATE TABLE IF NOT EXISTS workers (
            worker_id     TEXT PRIMARY KEY,
            host          TEXT NOT NULL,
            remote_dir    TEXT NOT NULL,
            status        TEXT NOT NULL DEFAULT 'offline',
            last_seen     REAL,
            scratch_dir   TEXT,
            port          INTEGER NOT NULL DEFAULT 7890,
            ssh_key       TEXT,
            venv          TEXT,
            devices       TEXT,
            unhealthy_devices TEXT,
            last_error    TEXT,
            tunnel        INTEGER NOT NULL DEFAULT 0
        );
    """)
    # Idempotent migration for databases created before the device-health probe
    # and SSH-tunnelled workers.
    added = await _add_missing_columns(db, "workers", {
        "reported_devices": "TEXT",
        "removed_devices": "TEXT",
        "unhealthy_devices": "TEXT",
        "tunnel": "INTEGER NOT NULL DEFAULT 0",
        "legacy_pool": "TEXT",
    })
    if "reported_devices" in added:
        # Before reported_devices, devices held each worker's pool, which a
        # relaunch passed as --devices: a configured narrowing and GPUs taken
        # out by hand alike.  It is no longer a limit, so a GPU taken out can
        # always come back.  But the worker would then offer every GPU, also
        # ones its narrowing kept it off (other people's, on a shared box).  So
        # the old pool is kept as legacy_pool, and at the worker's next hello
        # every GPU outside it is taken out of the pool (see
        # _manager_workers._handle_worker_hello), from where it can be added back.
        await db.execute("UPDATE workers SET reported_devices = devices, legacy_pool = devices, devices = NULL")

    # ── artifacts ───────────────────────────────────────────────────
    await db.execute("""
        CREATE TABLE IF NOT EXISTS artifacts (
            artifact_id   TEXT PRIMARY KEY,
            size_bytes    INTEGER,
            stored_at     REAL NOT NULL,
            manifest      TEXT
        );
    """)
    # Never read: GC goes by what jobs, submissions and sweeps reference, and
    # a job carries its own setup command.  Dropped from older databases.
    await _drop_columns(db, "artifacts", ("ref_count", "setup_command"))
    # A code snapshot (``snap:`` ID) keeps its manifest here; a legacy
    # tarball (``sha256:`` ID) has none.  file_count is the manifest's length,
    # kept so listings can show it without parsing every manifest.
    await _add_missing_columns(db, "artifacts", {"manifest": "TEXT", "file_count": "INTEGER"})
    await db.execute(
        "UPDATE artifacts SET file_count = json_array_length(manifest, '$.files') "
        "WHERE file_count IS NULL AND manifest IS NOT NULL")

    # ── code_submissions ────────────────────────────────────────────
    # One row per submission of code to an experiment: which snapshot, and the
    # client's provenance (sweep file, command line, host, VCS state).  An
    # experiment appended to with other code has several.
    await db.execute("""
        CREATE TABLE IF NOT EXISTS code_submissions (
            submission_id  INTEGER PRIMARY KEY,
            experiment_id  TEXT NOT NULL,
            artifact_id    TEXT,
            submit_time    REAL NOT NULL,
            meta           TEXT NOT NULL DEFAULT '{}'
        );
    """)
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_code_submissions_experiment ON code_submissions(experiment_id)")

    await db.execute(_JOBS_TABLE)
    await _add_missing_columns(db, "jobs", {"reason": "TEXT", "move_to": "TEXT",
                                            "outputs_status": "TEXT", "outputs_reason": "TEXT"})
    await db.execute(_RUN_OUTPUTS_TABLE)
    await db.execute(_METRICS_TABLE)
    await db.commit()
    # The rebuild leaves the old table's pages free; VACUUM returns them.
    if await _migrate_logs_to_rowid(db):
        await db.execute("VACUUM")
    await db.execute(_LOGS_TABLE)

    # ── job_nodes ────────────────────────────────────────────────────
    # One row per node of a multi-node job (nodes_per_run > 1).  This is the
    # durable, restart-safe placement + aggregation state: each node records
    # which worker/GPUs it runs on and its individual result.  A multi-node job
    # is complete once none of its node rows are still non-terminal — a query,
    # not an in-memory counter that a manager restart would lose.
    await db.execute("""
        CREATE TABLE IF NOT EXISTS job_nodes (
            run_id        TEXT NOT NULL,
            experiment_id TEXT NOT NULL,
            node_rank     INTEGER NOT NULL,
            worker_id     TEXT,
            gpu_ids       TEXT,
            status        TEXT NOT NULL DEFAULT 'dispatched',
            success       INTEGER,
            elapsed       REAL,
            PRIMARY KEY (run_id, experiment_id, node_rank)
        );
    """)

    # ── run events ──────────────────────────────────────────────────
    # What happened to each run and who did it: dispatches, results and
    # requeues from the manager, and cancels, retries, moves and the like from
    # the dashboard or the CLI.  ``mlsweep history`` reads it.  Rows outlive
    # the experiment, so a deleted one still says when and how it went.
    await db.execute("""
        CREATE TABLE IF NOT EXISTS run_events (
            event_id      INTEGER PRIMARY KEY AUTOINCREMENT,
            time          REAL NOT NULL,
            experiment_id TEXT NOT NULL,
            run_id        TEXT,
            attempt       INTEGER,
            action        TEXT NOT NULL,
            source        TEXT NOT NULL,
            detail        TEXT
        );
    """)
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_run_events_exp ON run_events(experiment_id, run_id, time)")

    # ── settings ────────────────────────────────────────────────────
    # Manager-wide knobs changed from the web UI, such as the GPU placement
    # policy.  One row per key; a missing row means the default.
    await db.execute("""
        CREATE TABLE IF NOT EXISTS settings (
            key   TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
    """)

    # ── complaints ──────────────────────────────────────────────────
    # Problems with mlsweep and ideas for it, reported by agents (and people)
    # with `mlsweep complain`.  Kept on the manager only; nothing is sent
    # anywhere else.  ``session_id`` is the agent trace the report came from.
    await db.execute("""
        CREATE TABLE IF NOT EXISTS complaints (
            complaint_id  INTEGER PRIMARY KEY AUTOINCREMENT,
            time          REAL NOT NULL,
            kind          TEXT NOT NULL,
            text          TEXT NOT NULL,
            experiment_id TEXT,
            session_id    TEXT,
            command       TEXT,
            version       TEXT,
            host          TEXT,
            user          TEXT,
            source        TEXT NOT NULL
        );
    """)

    # ── capture (session traces) ────────────────────────────────────
    # Coding-agent sessions, uploaded by the watcher on the machine the
    # agents run on.  Events are append-only; FTS keeps their text
    # searchable.  See the capture section at the end of this module.
    await db.execute("""
        CREATE TABLE IF NOT EXISTS capture_sessions (
            session_id   TEXT PRIMARY KEY,
            agent        TEXT NOT NULL,
            host         TEXT NOT NULL DEFAULT '',
            user         TEXT NOT NULL DEFAULT '',
            cwd          TEXT NOT NULL DEFAULT '',
            title        TEXT NOT NULL DEFAULT '',
            model        TEXT NOT NULL DEFAULT '',
            started_at   REAL NOT NULL DEFAULT 0,
            last_seen_at REAL NOT NULL DEFAULT 0,
            event_count  INTEGER NOT NULL DEFAULT 0,
            state        TEXT NOT NULL DEFAULT 'active'
        );
    """)
    await db.execute("""
        CREATE TABLE IF NOT EXISTS capture_events (
            session_id TEXT NOT NULL REFERENCES capture_sessions(session_id) ON DELETE CASCADE,
            seq        INTEGER NOT NULL,
            data       TEXT NOT NULL,
            PRIMARY KEY (session_id, seq)
        ) WITHOUT ROWID
    """)
    # Where each event of a transcript is stored, by the agent's own id for it
    # (``src``), so a continued session's copy of its history isn't stored twice.
    await db.execute("""
        CREATE TABLE IF NOT EXISTS capture_src (
            src        TEXT PRIMARY KEY,
            session_id TEXT NOT NULL
        ) WITHOUT ROWID
    """)
    await db.execute("CREATE INDEX IF NOT EXISTS idx_capture_src_session ON capture_src(session_id)")
    await _add_missing_columns(db, "capture_sessions", {"continues": "TEXT NOT NULL DEFAULT ''"})
    await db.commit()
    await _migrate_capture_links(db)
    await db.execute(_CAPTURE_LINKS_TABLE)
    # A SQLite built without fts5 keeps everything but full-text search.
    if HAS_FTS5:
        await db.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS capture_fts USING fts5(session_id UNINDEXED, text)")
    else:
        print("Capture search disabled: this SQLite has no FTS5", file=sys.stderr)
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_capture_sessions_last_seen "
        "ON capture_sessions(last_seen_at)")
    # A trace's page asks which traces continue it, on every poll.
    await db.execute(
        "CREATE INDEX IF NOT EXISTS idx_capture_sessions_continues "
        "ON capture_sessions(continues)")

    # ── indexes ─────────────────────────────────────────────────────
    await db.executescript("""
        CREATE INDEX IF NOT EXISTS idx_experiments_campaign
            ON experiments(campaign);
        CREATE INDEX IF NOT EXISTS idx_jobs_dispatch
            ON jobs(status, priority DESC, submit_time ASC);
        CREATE INDEX IF NOT EXISTS idx_jobs_worker
            ON jobs(worker_id);
        -- an experiment's latest job, for the experiment list's code column
        CREATE INDEX IF NOT EXISTS idx_jobs_experiment_submit
            ON jobs(experiment_id, submit_time);
    """)
    await db.commit()


# ===============================================================================
# Settings
# ===============================================================================


async def get_setting(db: aiosqlite.Connection, key: str) -> str | None:
    """Return the stored value of manager setting *key*, or ``None`` if unset."""
    row = await _exec_one(db, "SELECT value FROM settings WHERE key = ?", (key,))
    return row["value"] if row else None


async def set_setting(db: aiosqlite.Connection, key: str, value: str) -> None:
    """Store manager setting *key*."""
    await db.execute(
        "INSERT INTO settings (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )
    await db.commit()


# ===============================================================================
# Experiments
# ===============================================================================


def _merge_sweep_rules(
    old_dims: list[Any], old_rules: dict[str, Any], new_dims: list[str], new_rules: dict[str, Any],
) -> tuple[list[str], dict[str, Any]]:
    """An appended sweep's singular dims and skip rules, merged into the experiment's.

    A dim both have keeps its existing rule, with the new sweep's values added
    after the existing ones (monotonic order follows them).  New dims are added.
    """
    dims = [*(d for d in old_dims if isinstance(d, str)), *(d for d in new_dims if d not in old_dims)]
    rules = {k: v for k, v in old_rules.items() if isinstance(v, dict)}
    for dim, rule in new_rules.items():
        if dim not in rules or not isinstance(rule, dict):
            rules[dim] = rule
            continue
        values = list(rules[dim].get("_values") or [])
        values += [v for v in rule.get("_values") or [] if v not in values]
        rules[dim] = {**rules[dim], "_values": values}
    return dims, rules


async def create_experiment(
    db: aiosqlite.Connection,
    *,
    experiment_id: str,
    name: str,
    campaign: str,
    controller_id: str | None = None,
    note: str | None = None,
    status: ExperimentStatus = "running",
    expected_jobs: int = 0,
    singular_dims: list[str] | None = None,
    max_concurrent: int = 0,
    skip_rules: dict[str, Any] | None = None,
    metric: str | None = None,
    goal: str | None = None,
    optimize: dict[str, Any] | None = None,
    code: dict[str, Any] | None = None,
    controls: dict[str, Any] | None = None,
    capture_session: str | None = None,
    commit: bool = True,
) -> ExperimentRecord:
    """Insert a new experiment and return the row.

    Re-creating an existing experiment updates it in place but keeps its
    campaign; ``update_experiment_campaign`` is the only way to move it.
    *code* is the submitting client's provenance for the code it ships
    (``{"snapshot": ID, ...}``), recorded as one more ``code_submissions`` row.
    *capture_session* is the agent trace that submitted it, linked in the same
    write.  With ``commit=False`` the caller owns the transaction.
    """
    now = _now_epoch()
    existing = await _exec_one(
        db, "SELECT singular_dims, skip_rules FROM experiments WHERE experiment_id = ?", (experiment_id,))
    if existing is not None:
        # An append adds runs to what is there: the runs already submitted are
        # still judged by the rules they came with.
        singular_dims, skip_rules = _merge_sweep_rules(
            _json_or(existing[0], list), _json_or(existing[1], dict), singular_dims or [], skip_rules or {})
    singular_dims_json = json.dumps(singular_dims or [])
    row = await _exec_one(
        db,
        """
        INSERT INTO experiments (experiment_id, name, campaign, submit_time, controller_id, note,
                                 status, expected_jobs, singular_dims, max_concurrent,
                                 skip_rules, metric, goal, optimize, controls)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (experiment_id) DO UPDATE SET
            -- appending to an experiment keeps its name and note (rename changes the name; a note is only filled in
            -- if the experiment had none)
            name = experiments.name,
            controller_id = EXCLUDED.controller_id,
            note = COALESCE(experiments.note, EXCLUDED.note),
            -- An append keeps the status (a paused experiment stays paused; a
            -- completed one is reopened by its new pending jobs), adds its own
            -- expected runs, and changes the cap only if it sets one.
            status = experiments.status,
            expected_jobs = experiments.expected_jobs + EXCLUDED.expected_jobs,
            singular_dims = EXCLUDED.singular_dims,
            max_concurrent = CASE WHEN EXCLUDED.max_concurrent > 0
                                  THEN EXCLUDED.max_concurrent ELSE experiments.max_concurrent END,
            skip_rules = EXCLUDED.skip_rules,
            metric = COALESCE(EXCLUDED.metric, experiments.metric),
            goal = COALESCE(EXCLUDED.goal, experiments.goal),
            optimize = COALESCE(EXCLUDED.optimize, experiments.optimize),
            -- an append that declares controls replaces them; one that declares none keeps them
            controls = COALESCE(EXCLUDED.controls, experiments.controls)
        RETURNING *;
        """,
        (experiment_id, name, campaign, now, controller_id, note, status, expected_jobs,
         singular_dims_json, max_concurrent, json.dumps(skip_rules or {}), metric, goal,
         json.dumps(optimize) if optimize is not None else None,
         json.dumps(controls) if controls is not None else None),
    )
    if code is not None:
        await insert_code_submission(db, experiment_id, code, commit=False)
    if capture_session is not None:
        await db.execute(
            "INSERT OR IGNORE INTO capture_links (session_id, experiment_id, source, created_at) "
            "VALUES (?, ?, 'auto', ?)", (capture_session, experiment_id, time.time()))
    if commit:
        await db.commit()
    assert row is not None
    return _row_to_experiment(row)


# ===============================================================================
# Code snapshots and submissions
# ===============================================================================


async def insert_code_submission(
    db: aiosqlite.Connection,
    experiment_id: str,
    meta: dict[str, Any],
    *,
    commit: bool = True,
) -> None:
    """Record that *meta*'s snapshot was submitted to *experiment_id*."""
    snapshot = meta.get("snapshot")
    await db.execute(
        "INSERT INTO code_submissions (experiment_id, artifact_id, submit_time, meta) VALUES (?, ?, ?, ?)",
        (experiment_id, snapshot if isinstance(snapshot, str) else None, _now_epoch(),
         json.dumps(meta, separators=(",", ":"))),
    )
    if commit:
        await db.commit()


async def list_code_submissions(db: aiosqlite.Connection, experiment_id: str) -> list[dict[str, Any]]:
    """The experiment's code submissions, oldest first."""
    rows = await _exec_all(
        db,
        "SELECT submission_id, artifact_id, submit_time, meta FROM code_submissions "
        "WHERE experiment_id = ? ORDER BY submit_time, submission_id",
        (experiment_id,),
    )
    out = []
    for sid, aid, t, meta in rows:
        try:
            parsed = json.loads(meta)
        except (TypeError, ValueError):
            parsed = {}
        out.append({"submission_id": sid, "snapshot": aid,
                    "submit_time": _utc(t).isoformat(), "meta": parsed})
    return out


async def experiment_code_versions(db: aiosqlite.Connection, experiment_id: str) -> list[dict[str, Any]]:
    """Each code ID the experiment used, oldest first, with how many of its runs use it.

    A version is code a run used or code submitted to the experiment, so code
    stays listed after its runs are purged (``runs`` is then 0).  A snapshot's
    entry also has its file count and size; a legacy tarball's is marked
    ``kind: "archive"``.
    """
    rows = await _exec_all(
        db,
        """
        SELECT u.aid, SUM(u.runs), MIN(u.t), a.size_bytes, json_array_length(a.manifest, '$.files')
        FROM (
            SELECT artifact_id AS aid, COUNT(*) AS runs, MIN(submit_time) AS t FROM jobs
            WHERE experiment_id = ? AND artifact_id IS NOT NULL GROUP BY artifact_id
            UNION ALL
            SELECT artifact_id, 0, MIN(submit_time) FROM code_submissions
            WHERE experiment_id = ? AND artifact_id IS NOT NULL GROUP BY artifact_id
        ) u LEFT JOIN artifacts a ON a.artifact_id = u.aid
        GROUP BY u.aid ORDER BY MIN(u.t)
        """,
        (experiment_id, experiment_id),
    )
    out: list[dict[str, Any]] = []
    for aid, runs, _t, size, n_files in rows:
        v: dict[str, Any] = {"artifact_id": aid, "runs": int(runs or 0)}
        if n_files is not None:
            v.update(kind="snapshot", files=int(n_files), size_bytes=int(size or 0))
        else:
            v.update(kind="archive")
        out.append(v)
    return out


async def get_code_submission(db: aiosqlite.Connection, submission_id: int) -> dict[str, Any] | None:
    """One code submission with its full provenance (diff and sweep source included)."""
    row = await _exec_one(
        db, "SELECT submission_id, experiment_id, artifact_id, submit_time, meta FROM code_submissions "
            "WHERE submission_id = ?", (submission_id,))
    if row is None:
        return None
    try:
        meta = json.loads(row[4])
    except (TypeError, ValueError):
        meta = {}
    return {"submission_id": row[0], "experiment_id": row[1], "snapshot": row[2],
            "submit_time": _utc(row[3]).isoformat(), "meta": meta}


async def snapshot_usage(db: aiosqlite.Connection, artifact_id: str) -> dict[str, Any]:
    """The experiments whose runs used a snapshot or that it was submitted to, and those submissions."""
    used = await _exec_all(
        db, "SELECT j.experiment_id, COUNT(*), e.name, e.campaign FROM jobs j "
            "JOIN experiments e USING (experiment_id) WHERE j.artifact_id = ? "
            "GROUP BY j.experiment_id ORDER BY MIN(j.submit_time)", (artifact_id,))
    subs = await _exec_all(
        db, "SELECT c.submission_id, c.experiment_id, c.submit_time, c.meta, e.name, e.campaign "
            "FROM code_submissions c LEFT JOIN experiments e USING (experiment_id) "
            "WHERE c.artifact_id = ? ORDER BY c.submit_time", (artifact_id,))
    experiments: dict[str, dict[str, Any]] = {}
    for exp, runs, name, campaign in used:
        experiments[exp] = {"experiment_id": exp, "name": name, "campaign": campaign, "runs": int(runs)}
    submissions = []
    for sid, exp, t, meta, name, campaign in subs:
        experiments.setdefault(exp, {"experiment_id": exp, "name": name, "campaign": campaign, "runs": 0})
        try:
            parsed = json.loads(meta)
        except (TypeError, ValueError):
            parsed = {}
        submissions.append({"submission_id": sid, "experiment_id": exp, "snapshot": artifact_id,
                            "submit_time": _utc(t).isoformat(), "meta": parsed})
    return {"snapshot": artifact_id, "experiments": list(experiments.values()), "submissions": submissions}


async def register_snapshot(
    db: aiosqlite.Connection,
    *,
    artifact_id: str,
    manifest: str,
    size_bytes: int,
) -> None:
    """Insert a code snapshot, or refresh an existing one's age for GC.

    The ID is the manifest's hash, so an existing row already holds this
    manifest and only its age changes.
    """
    await db.execute(
        """
        INSERT INTO artifacts (artifact_id, size_bytes, stored_at, manifest, file_count)
        VALUES (?, ?, ?, ?, json_array_length(?, '$.files'))
        ON CONFLICT (artifact_id) DO UPDATE SET
            stored_at = EXCLUDED.stored_at,
            manifest = COALESCE(artifacts.manifest, EXCLUDED.manifest),
            file_count = COALESCE(artifacts.file_count, EXCLUDED.file_count)
        """,
        (artifact_id, size_bytes, _now_epoch(), manifest, manifest),
    )
    await db.commit()


async def get_snapshot_manifest(db: aiosqlite.Connection, artifact_id: str) -> str | None:
    """The snapshot's manifest JSON, or None for a legacy tarball or an unknown ID."""
    row = await _exec_one(db, "SELECT manifest FROM artifacts WHERE artifact_id = ?", (artifact_id,))
    return row[0] if row is not None else None


async def snapshot_file_counts(db: aiosqlite.Connection, artifact_ids: Iterable[str | None]) -> dict[str, int]:
    """``{artifact_id: file count}`` for those of *artifact_ids* that are stored snapshots."""
    ids = sorted({a for a in artifact_ids if a})
    if not ids:
        return {}
    in_ids, ids_param = _in_list("artifact_id", ids)
    rows = await _exec_all(
        db, f"SELECT artifact_id, file_count FROM artifacts WHERE {in_ids} "
            "AND file_count IS NOT NULL", (ids_param,))
    return {aid: int(n) for aid, n in rows}


async def snapshot_stats(db: aiosqlite.Connection, artifact_id: str) -> tuple[int, int]:
    """(file count, total bytes) of a stored snapshot; (0, 0) if it is unknown."""
    row = await _exec_one(
        db, "SELECT json_array_length(manifest, '$.files'), COALESCE(size_bytes, 0) FROM artifacts "
            "WHERE artifact_id = ?", (artifact_id,))
    return (int(row[0] or 0), int(row[1])) if row is not None else (0, 0)


async def resolve_snapshot_prefix(db: aiosqlite.Connection, prefix: str) -> list[tuple[str, str]]:
    """(ID, manifest JSON) of snapshots whose ID starts with *prefix*.

    At most two, enough to tell the prefix is ambiguous.
    """
    rows = await _exec_all(
        db, "SELECT artifact_id, manifest FROM artifacts WHERE manifest IS NOT NULL "
            "AND substr(artifact_id, 1, ?) = ? LIMIT 2", (len(prefix), prefix))
    return [(r[0], r[1]) for r in rows]


async def all_snapshot_manifests(db: aiosqlite.Connection) -> list[tuple[str, str]]:
    """(artifact_id, manifest JSON) for every stored snapshot."""
    return [(r[0], r[1]) for r in await _exec_all(
        db, "SELECT artifact_id, manifest FROM artifacts WHERE manifest IS NOT NULL")]


async def get_experiment(
    db: aiosqlite.Connection,
    experiment_id: str,
) -> ExperimentRecord | None:
    """Return a single experiment or None."""
    cursor = await db.execute("SELECT * FROM experiments WHERE experiment_id = ?", (experiment_id,))
    row = await cursor.fetchone()
    if row is None:
        return None
    return _row_to_experiment(row)


async def update_experiment_optimize(
    db: aiosqlite.Connection,
    experiment_id: str,
    optimize: dict[str, Any],
) -> None:
    """Store a Bayesian experiment's ``optimize`` spec."""
    await db.execute(
        "UPDATE experiments SET optimize = ? WHERE experiment_id = ?",
        (json.dumps(optimize), experiment_id),
    )
    await db.commit()


async def update_experiment_controls(
    db: aiosqlite.Connection,
    experiment_id: str,
    controls: dict[str, Any],
) -> None:
    """Store an experiment's ``controls`` (see ``_sweep.py``)."""
    await db.execute(
        "UPDATE experiments SET controls = ? WHERE experiment_id = ?",
        (json.dumps(controls), experiment_id),
    )
    await db.commit()


async def list_controlled_experiments(db: aiosqlite.Connection) -> list[ExperimentRecord]:
    """Running and paused experiments with ``controls``: their runs in flight are still held to them."""
    rows = await _exec_all(
        db, "SELECT * FROM experiments WHERE status IN ('running', 'paused') AND controls IS NOT NULL",
    )
    return [_row_to_experiment(r) for r in rows]


async def running_jobs_started_before(
    db: aiosqlite.Connection, experiment_id: str, cutoff: float,
) -> list[JobRecord]:
    """Jobs of *experiment_id* whose process has been running since before *cutoff*."""
    rows = await _exec_all(
        db,
        "SELECT * FROM jobs WHERE experiment_id = ? AND status = 'running' AND start_time < ?",
        (experiment_id, cutoff),
    )
    return [_row_to_job(r) for r in rows]


async def missing_metric_counts(db: aiosqlite.Connection, experiment_id: str) -> tuple[int, int]:
    """``(missing, done)``: finished-successfully runs that logged no declared metric, of all of them."""
    row = await _exec_one(
        db,
        f"""
        SELECT SUM(CASE WHEN reason LIKE '{MISSING_METRIC_REASON}%' THEN 1 ELSE 0 END), COUNT(*)
        FROM jobs WHERE experiment_id = ? AND status = 'done'
        """,
        (experiment_id,),
    )
    return (int(row[0] or 0), int(row[1] or 0)) if row else (0, 0)


# A ``reason`` starting with this marks a run that logged no declared metric.
MISSING_METRIC_REASON = "missing metric"


async def list_optimizer_experiments(db: aiosqlite.Connection) -> list[ExperimentRecord]:
    """Running experiments whose runs the manager chooses."""
    rows = await _exec_all(
        db,
        "SELECT * FROM experiments WHERE status = 'running' AND optimize IS NOT NULL ORDER BY submit_time",
    )
    return [_row_to_experiment(r) for r in rows]


async def optimizer_job_rows(db: aiosqlite.Connection, experiment_id: str) -> list[sqlite3.Row]:
    """What the optimizer needs of an experiment's jobs, oldest first."""
    return await _exec_all(
        db,
        "SELECT job_key, attempt, run_id, status, combo, finish_time FROM jobs "
        "WHERE experiment_id = ? ORDER BY job_key",
        (experiment_id,),
    )


_ExperimentColumn = Literal["status", "name", "note", "campaign", "max_concurrent"]


async def _set_experiment_column(
    db: aiosqlite.Connection,
    experiment_id: str,
    column: _ExperimentColumn,
    value: Any,
) -> ExperimentRecord | None:
    """Set one column of an experiment. Returns the updated row, or None if there's no such experiment."""
    row = await _exec_one(
        db,
        f"UPDATE experiments SET {column} = ? WHERE experiment_id = ? RETURNING *",
        (value, experiment_id),
    )
    await db.commit()
    return _row_to_experiment(row) if row else None


async def update_experiment_status(
    db: aiosqlite.Connection,
    experiment_id: str,
    status: ExperimentStatus,
) -> ExperimentRecord | None:
    """Update an experiment's status. Returns updated row or None."""
    return await _set_experiment_column(db, experiment_id, "status", status)


async def update_experiment_name(
    db: aiosqlite.Connection,
    experiment_id: str,
    name: str,
) -> ExperimentRecord | None:
    """Update an experiment's display name. Returns updated row or None."""
    return await _set_experiment_column(db, experiment_id, "name", name)


async def update_experiment_note(
    db: aiosqlite.Connection,
    experiment_id: str,
    note: str | None,
) -> ExperimentRecord | None:
    """Set or clear (None) an experiment's description. Returns updated row or None."""
    return await _set_experiment_column(db, experiment_id, "note", note)


async def update_experiment_campaign(
    db: aiosqlite.Connection,
    experiment_id: str,
    campaign: str,
) -> ExperimentRecord | None:
    """Move an experiment, with all its runs, to *campaign*. Returns updated row or None."""
    return await _set_experiment_column(db, experiment_id, "campaign", campaign)


# Statuses broken out in ``job_counts``, plus "total".
_JOB_COUNT_STATUSES = ("done", "failed", "xfailed", "cancelled", "pruned", "running", "pending", "dispatched")
_JOB_COUNT_COLUMNS = ",\n               ".join(
    ["COUNT(j.run_id) AS total_jobs"]
    + [f"SUM(CASE WHEN j.status = '{st}' THEN 1 ELSE 0 END) AS {st}_jobs" for st in _JOB_COUNT_STATUSES]
)


# Runs with an artifact archive, added only to the experiments listing (the
# campaign listing has no use for it, and its shape is asserted in tests).
_ARTIFACT_COUNT_COLUMN = "SUM(CASE WHEN j.artifact_id IS NOT NULL THEN 1 ELSE 0 END) AS artifacts_jobs"


# Files in the experiment's latest code, the snapshot the code page opens on:
# the last one submitted to it, else the one its newest run used.  NULL when
# it has no snapshot.
_CODE_FILES_COLUMN = """COALESCE(
               (SELECT a.file_count FROM code_submissions c JOIN artifacts a ON a.artifact_id = c.artifact_id
                WHERE c.experiment_id = e.experiment_id
                ORDER BY c.submit_time DESC, c.submission_id DESC LIMIT 1),
               (SELECT a.file_count FROM jobs j2 JOIN artifacts a ON a.artifact_id = j2.artifact_id
                WHERE j2.experiment_id = e.experiment_id
                ORDER BY j2.submit_time DESC LIMIT 1)) AS code_files"""


def _job_counts(row: Any, artifacts: bool = False) -> dict[str, int]:
    """``job_counts`` from a row selected with ``_JOB_COUNT_COLUMNS`` (None = all zero)."""
    keys = ("total", *_JOB_COUNT_STATUSES)
    counts = {k: (row[f"{k}_jobs"] or 0) if row is not None else 0 for k in keys}
    if artifacts:
        counts["with_artifacts"] = (row["artifacts_jobs"] or 0) if row is not None else 0
    return counts


@dataclass(frozen=True)
class RunEvent:
    """One entry of ``run_events``: *run_id* None means the experiment as a whole."""

    experiment_id: str
    run_id: str | None
    action: str
    source: str  # "manager", "dashboard", "cli" or "api"
    detail: str | None = None
    attempt: int | None = None


async def add_run_events(
    db: aiosqlite.Connection, events: Sequence[RunEvent], when: float | None = None, *, commit: bool = True,
) -> None:
    """Record *events*, all at *when* (default now).  *commit* False: the
    caller commits them with the change they describe."""
    if not events:
        return
    t = _now_epoch() if when is None else when
    await db.executemany(
        "INSERT INTO run_events (time, experiment_id, run_id, attempt, action, source, detail) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        [(t, e.experiment_id, e.run_id, e.attempt, e.action, e.source, e.detail) for e in events],
    )
    if commit:
        await db.commit()


async def list_run_events(
    db: aiosqlite.Connection, experiment_id: str, run_id: str | None = None, limit: int = 1000,
) -> list[dict[str, Any]]:
    """An experiment's events, oldest first (the newest *limit*).  With *run_id*,
    that run's and the experiment-wide ones."""
    where, params = "experiment_id = ?", [experiment_id]
    if run_id is not None:
        where += " AND (run_id = ? OR run_id IS NULL)"
        params.append(run_id)
    cursor = await db.execute(
        f"SELECT * FROM (SELECT * FROM run_events WHERE {where} ORDER BY time DESC, event_id DESC LIMIT ?) "
        "ORDER BY time, event_id", (*params, limit))
    rows = await cursor.fetchall()
    return [{
        "time": _utc(r["time"]).isoformat(), "experiment_id": r["experiment_id"], "run_id": r["run_id"],
        "attempt": r["attempt"], "action": r["action"], "source": r["source"], "detail": r["detail"],
    } for r in rows]


# ===============================================================================
# Complaints
# ===============================================================================


COMPLAINT_KINDS = ("problem", "improvement")
_COMPLAINT_FIELDS = ("experiment_id", "session_id", "command", "version", "host", "user")


async def add_complaint(
    db: aiosqlite.Connection, *, kind: str, text: str, source: str, **context: str | None,
) -> int:
    """Store one complaint and return its id.  *context* holds the optional
    ``_COMPLAINT_FIELDS``."""
    cursor = await db.execute(
        f"INSERT INTO complaints (time, kind, text, source, {', '.join(_COMPLAINT_FIELDS)}) "
        f"VALUES (?, ?, ?, ?{', ?' * len(_COMPLAINT_FIELDS)})",
        (_now_epoch(), kind, text, source, *(context.get(f) for f in _COMPLAINT_FIELDS)),
    )
    await db.commit()
    assert cursor.lastrowid is not None
    return cursor.lastrowid


async def list_complaints(db: aiosqlite.Connection, limit: int = 100) -> list[dict[str, Any]]:
    """The newest *limit* complaints, newest first."""
    cursor = await db.execute("SELECT * FROM complaints ORDER BY complaint_id DESC LIMIT ?", (limit,))
    return [{**dict(r), "time": _utc(r["time"]).isoformat()} for r in await cursor.fetchall()]


async def list_campaigns(db: aiosqlite.Connection) -> list[dict[str, Any]]:
    """Every campaign with its experiment and per-status job counts.

    Most recently modified first, meaning the newest experiment submit time,
    with ties by name.  A campaign exists while some experiment is in it.
    """
    rows = await _exec_all(
        db,
        f"""
        SELECT e.campaign AS campaign,
               COUNT(DISTINCT e.experiment_id) AS experiments,
               {_JOB_COUNT_COLUMNS},
               MAX(e.submit_time) AS last_submit
        FROM experiments e
        LEFT JOIN jobs j ON j.experiment_id = e.experiment_id
        GROUP BY e.campaign
        ORDER BY last_submit DESC, e.campaign
        """,
    )
    return [{
        "campaign": r["campaign"],
        "experiments": r["experiments"],
        "job_counts": _job_counts(r),
        "last_submit": _utc(r["last_submit"]).isoformat(),
    } for r in rows]


# ===============================================================================
# Workers
# ===============================================================================


async def upsert_worker(
    db: aiosqlite.Connection,
    *,
    worker_id: str,
    host: str,
    remote_dir: str,
    scratch_dir: str | None = None,
    port: int = 7890,
    ssh_key: str | None = None,
    venv: str | None = None,
    devices: str | None = None,
    unhealthy_devices: str | None = None,
    status: WorkerStatus = "connected",
    last_error: str | None = None,
    tunnel: bool = False,
    reported_devices: str | None = None,
) -> WorkerRecord:
    """Insert or update a worker row; set last_seen = now.

    *reported_devices* None keeps the GPUs last reported; only a hello sets them.
    """
    now = _now_epoch()
    row = await _exec_one(
        db,
        """
        INSERT INTO workers (worker_id, host, remote_dir, status, last_seen,
                             scratch_dir, port, ssh_key, venv, devices,
                             unhealthy_devices, last_error, tunnel, reported_devices)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (worker_id) DO UPDATE SET
            host = EXCLUDED.host,
            remote_dir = EXCLUDED.remote_dir,
            status = EXCLUDED.status,
            last_seen = EXCLUDED.last_seen,
            scratch_dir = EXCLUDED.scratch_dir,
            port = EXCLUDED.port,
            ssh_key = EXCLUDED.ssh_key,
            venv = EXCLUDED.venv,
            devices = EXCLUDED.devices,
            unhealthy_devices = EXCLUDED.unhealthy_devices,
            last_error = EXCLUDED.last_error,
            tunnel = EXCLUDED.tunnel,
            reported_devices = COALESCE(EXCLUDED.reported_devices, workers.reported_devices)
        RETURNING *;
        """,
        (worker_id, host, remote_dir, status, now,
         scratch_dir, port, ssh_key, venv, devices, unhealthy_devices, last_error, int(tunnel),
         reported_devices),
    )
    await db.commit()
    assert row is not None
    return _row_to_worker(row)


async def settle_legacy_pool(db: aiosqlite.Connection, worker_id: str, removed: str) -> None:
    """The worker's old pool has become its removed GPUs (a JSON list); forget the old pool."""
    await db.execute("UPDATE workers SET removed_devices = ?, legacy_pool = NULL WHERE worker_id = ?",
                     (removed, worker_id))
    await db.commit()


async def update_worker_removed_devices(
    db: aiosqlite.Connection,
    worker_id: str,
    removed: str,
) -> None:
    """Persist the GPUs taken out of a worker's pool by hand (a JSON list)."""
    await db.execute(
        "UPDATE workers SET removed_devices = ? WHERE worker_id = ?",
        (removed, worker_id),
    )
    await db.commit()


async def update_worker_status(
    db: aiosqlite.Connection,
    worker_id: str,
    status: WorkerStatus,
    last_error: str | None = None,
) -> WorkerRecord | None:
    """Update a worker's status and last_seen. Returns updated row or None.

    ``last_error`` records a human-readable failure reason when moving to a
    failed state.  Passing ``None`` (the default) clears any previous error.
    A disconnected or removed worker keeps its status, so a launch or
    reconnect that was in flight when it was retired cannot bring it back
    (``retire_worker`` sets those statuses).
    """
    now = _now_epoch()
    row = await _exec_one(
        db,
        "UPDATE workers SET status = ?, last_seen = ?, last_error = ? "
        "WHERE worker_id = ? AND status NOT IN ('disconnected', 'removed') RETURNING *",
        (status, now, last_error, worker_id),
    )
    await db.commit()
    return _row_to_worker(row) if row else None


async def retire_worker(
    db: aiosqlite.Connection,
    worker_id: str,
    status: WorkerStatus,
) -> None:
    """Mark a worker ``disconnected`` or ``removed`` (see ``WorkerStatus``)."""
    assert status in RETIRED_WORKER_STATUSES
    await db.execute(
        "UPDATE workers SET status = ?, last_seen = ?, last_error = NULL WHERE worker_id = ?",
        (status, _now_epoch(), worker_id),
    )
    await db.commit()


async def update_worker_health(
    db: aiosqlite.Connection,
    worker_id: str,
    unhealthy_devices: str,
) -> None:
    """Persist the GPUs a worker's health probe currently excludes."""
    await db.execute(
        "UPDATE workers SET unhealthy_devices = ? WHERE worker_id = ?",
        (unhealthy_devices, worker_id),
    )
    await db.commit()


async def touch_worker(
    db: aiosqlite.Connection,
    worker_id: str,
) -> None:
    """Update last_seen to now without changing any other fields."""
    await db.execute(
        "UPDATE workers SET last_seen = ? WHERE worker_id = ?",
        (_now_epoch(), worker_id),
    )
    await db.commit()


async def get_worker(
    db: aiosqlite.Connection,
    worker_id: str,
    *,
    include_removed: bool = False,
) -> WorkerRecord | None:
    """Return a single worker or None.  A removed (forgotten) worker counts as
    none, like in :func:`list_workers`, unless *include_removed*."""
    cursor = await db.execute("SELECT * FROM workers WHERE worker_id = ?", (worker_id,))
    row = await cursor.fetchone()
    if row is None:
        return None
    worker = _row_to_worker(row)
    return None if worker.status == "removed" and not include_removed else worker


async def list_workers(
    db: aiosqlite.Connection,
    status: WorkerStatus | None = None,
) -> list[WorkerRecord]:
    """List workers, optionally filtered by status.  Removed workers are left
    out unless *status* asks for them."""
    if status is not None:
        cursor = await db.execute(
            "SELECT * FROM workers WHERE status = ? ORDER BY worker_id", (status,)
        )
    else:
        cursor = await db.execute(
            "SELECT * FROM workers WHERE status != 'removed' ORDER BY worker_id")
    rows = await cursor.fetchall()
    return [_row_to_worker(r) for r in rows]


# ===============================================================================
# Jobs
# ===============================================================================


def _serialize_job_fields(
    command: "Sequence[str] | str",
    combo: "dict[str, Any] | None",
    env: "dict[str, str] | None",
    return_files: "Sequence[str] | None",
    files: "dict[str, str] | None",
) -> tuple[str, str, str, str, str]:
    command_json = json.dumps(command if isinstance(command, list) else [command])
    combo_json = json.dumps(combo or {})
    env_json = json.dumps(env or {})
    return_files_json = json.dumps(list(return_files or []))
    files_json = json.dumps(files or {})
    return command_json, combo_json, env_json, return_files_json, files_json


def _setup_command_text(value: Any) -> str | None:
    """A job's setup command as stored: one shell command.  An argument list
    is quoted into one, so the shell runs exactly those arguments."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(a, str) for a in value):
        return shlex.join(value) if value else None
    raise ValueError("'setup_command' must be a string or a list of strings")


async def insert_job(
    db: aiosqlite.Connection,
    *,
    run_id: str,
    experiment_id: str,
    priority: int = 0,
    command: Sequence[str] | str,
    combo: dict[str, Any] | None = None,
    env: dict[str, str] | None = None,
    status: JobStatus = "pending",
    gpus_per_run: int = 1,
    nodes_per_run: int = 1,
    set_dist_env: bool = False,
    run_from: str | None = None,
    return_files: Sequence[str] | None = None,
    files: dict[str, str] | None = None,
    max_retries: int = 2,
    artifact_id: str | None = None,
    setup_command: str | list[str] | None = None,
) -> JobRecord:
    """Insert a new job row. Returns the created JobRecord."""
    [job] = await insert_jobs_bulk(db, [dict(
        run_id=run_id, experiment_id=experiment_id, priority=priority,
        command=command, combo=combo, env=env, status=status,
        gpus_per_run=gpus_per_run, nodes_per_run=nodes_per_run,
        set_dist_env=set_dist_env, run_from=run_from, return_files=return_files,
        files=files, max_retries=max_retries, artifact_id=artifact_id,
        setup_command=setup_command,
    )])
    return job


def _validate_job(job: Any) -> None:
    """Raise ValueError, naming the field, for a job SQLite would store as given.

    SQLite accepts any value in any column, so a wrong type would otherwise be
    saved and only surface later, or never, as a job that does not run.
    """
    if not isinstance(job, dict):
        raise ValueError("each job must be a JSON object")
    validate_run_id(job.get("run_id"))
    validate_experiment_dir(job.get("experiment_id"))
    if job.get("artifact_id"):
        validate_artifact_id(job["artifact_id"])
    command = job.get("command")
    if not isinstance(command, str) and not (isinstance(command, list) and all(isinstance(a, str) for a in command)):
        raise ValueError("'command' must be a string or a list of strings")
    if job.get("status", "pending") not in JOB_STATUSES:
        raise ValueError(f"'status' must be one of {list(JOB_STATUSES)}")
    priority = job.get("priority", 0)
    if not isinstance(priority, (int, float)) or isinstance(priority, bool):
        raise ValueError("'priority' must be a number")
    for field, default, least in (("gpus_per_run", 1, 0), ("nodes_per_run", 1, 1), ("max_retries", 2, 0)):
        value = job.get(field, default)
        if not isinstance(value, int) or isinstance(value, bool) or value < least:
            raise ValueError(f"'{field}' must be an integer >= {least}")
    for field, kind in (("combo", dict), ("env", dict), ("files", dict), ("return_files", list)):
        if job.get(field) is not None and not isinstance(job[field], kind):
            raise ValueError(f"'{field}' must be a {'list' if kind is list else 'JSON object'}")
    # The worker hands these to the OS as they are.
    for field in ("env", "files"):
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in (job.get(field) or {}).items()):
            raise ValueError(f"'{field}' must map strings to strings")
    if not all(isinstance(f, str) for f in job.get("return_files") or []):
        raise ValueError("'return_files' must be a list of strings")
    if job.get("run_from") is not None and not isinstance(job["run_from"], str):
        raise ValueError("'run_from' must be a string")


async def _insert_jobs_and_reopen(
    db: aiosqlite.Connection,
    jobs: list[dict[str, Any]],
) -> list[JobRecord]:
    """Insert job rows and reopen experiments that gained pending jobs.

    Does not commit (the caller owns the transaction).
    """
    now = _now_epoch()
    records: list[JobRecord] = []
    for j in jobs:
        _validate_job(j)
        command_json, combo_json, env_json, return_files_json, files_json = _serialize_job_fields(
            j["command"], j.get("combo"), j.get("env"), j.get("return_files"), j.get("files")
        )

        row = await _exec_one(
            db,
            """
            INSERT INTO jobs (
                run_id, experiment_id, priority, status, submit_time,
                command, combo, env, gpus_per_run, nodes_per_run,
                set_dist_env, run_from, return_files, files, max_retries,
                artifact_id, setup_command
            ) VALUES (
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?
            )
            RETURNING *;
            """,
            (j["run_id"], j["experiment_id"], j.get("priority", 0),
             j.get("status", "pending"), now,
             command_json, combo_json, env_json,
             j.get("gpus_per_run", 1), j.get("nodes_per_run", 1),
             int(j.get("set_dist_env", False)), j.get("run_from"),
             return_files_json, files_json, j.get("max_retries", 2),
             j.get("artifact_id"), _setup_command_text(j.get("setup_command"))),
        )
        assert row is not None
        records.append(_row_to_job(row))
    await _reopen_experiments(db, {r.experiment_id for r in records if r.status == "pending"})
    return records


async def insert_jobs_bulk(
    db: aiosqlite.Connection,
    jobs: list[dict[str, Any]],
) -> list[JobRecord]:
    """Insert many jobs in a single transaction.  Each dict must contain the
    same keyword arguments as `insert_job` (camelCase keys matching the
    parameter names except run_id / experiment_id / priority / command /
    combo / env etc.).

    Returns the inserted JobRecord list.
    """
    try:
        records = await _insert_jobs_and_reopen(db, jobs)
        await db.commit()
        return records
    except Exception:
        await db.rollback()
        raise


async def create_experiment_with_jobs(
    db: aiosqlite.Connection,
    *,
    jobs: list[dict[str, Any]],
    **fields: Any,
) -> tuple[ExperimentRecord, list[JobRecord]]:
    """Create (or update) an experiment and insert its jobs atomically.

    *fields* are ``create_experiment``'s keyword arguments.  Either both the
    experiment row and every job land, or nothing does, so a job-insert
    failure never leaves a half-created experiment behind.
    """
    try:
        exp = await create_experiment(db, commit=False, **fields)
        records = await _insert_jobs_and_reopen(db, jobs)
        await db.commit()
        return exp, records
    except Exception:
        await db.rollback()
        raise


async def get_job(
    db: aiosqlite.Connection,
    run_id: str,
    experiment_id: str,
) -> JobRecord | None:
    """Return a single job or None."""
    cursor = await db.execute(
        "SELECT * FROM jobs WHERE run_id = ? AND experiment_id = ?",
        (run_id, experiment_id),
    )
    row = await cursor.fetchone()
    if row is None:
        return None
    return _row_to_job(row)


async def list_pending_jobs(
    db: aiosqlite.Connection,
    experiment_id: str | None = None,
    limit: int | None = None,
    campaign: str | None = None,
) -> list[JobRecord]:
    """Return pending jobs ordered by priority DESC, submit_time ASC.

    This matches the composite index ``idx_jobs_dispatch`` for efficient
    index-only scans.  *campaign* keeps only jobs of experiments in it.
    """
    where = ["status = 'pending'"]
    params: list[Any] = []
    if experiment_id is not None:
        where.append("experiment_id = ?")
        params.append(experiment_id)
    if campaign is not None:
        where.append(_IN_CAMPAIGN)
        params.append(campaign)
    sql = f"SELECT * FROM jobs WHERE {' AND '.join(where)} ORDER BY priority DESC, submit_time ASC"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    return [_row_to_job(r) for r in await _exec_all(db, sql, tuple(params))]


class SchedulableJob(NamedTuple):
    experiment_id: str
    run_id: str
    gpus_per_run: int
    nodes_per_run: int
    priority: int = 0
    controls: str | None = None  # its experiment's controls JSON, for WORKERS, GPU_TYPE and EXCLUSIVE
    submit_time: float = 0.0     # with priority and job_key, where it is in scheduling order
    job_key: int = 0


async def list_schedulable_jobs(
    db: aiosqlite.Connection,
    *,
    cpu_only: bool = False,
) -> list[SchedulableJob]:
    """Every schedulable job, in scheduling order (see ``schedulable_page``, which
    the scheduler reads a page at a time)."""
    return await schedulable_page(db, cpu_only=cpu_only, limit=-1)


async def schedulable_page(
    db: aiosqlite.Connection,
    *,
    after: tuple[int, float, int] | None = None,
    exclude: Sequence[str] = (),
    cpu_only: bool = False,
    limit: int = 256,
) -> list[SchedulableJob]:
    """The next *limit* (-1: all) schedulable jobs in scheduling order, after the job
    whose ``(priority, submit_time, job_key)`` is *after*.

    A job is schedulable iff its status is ``pending`` and its experiment is
    not paused or aborted (see ``NON_SCHEDULABLE_EXPERIMENT_STATUSES``), so a
    paused or aborted experiment simply stops producing schedulable work.
    *exclude* leaves out the jobs of those experiments (ones at their
    concurrency cap) and *cpu_only* the jobs that need a GPU.  The order
    matches ``idx_jobs_dispatch``.  The scheduler reads a page at a time, so a
    long queue costs it only as much of the queue as it gets through.
    """
    marks = _marks(NON_SCHEDULABLE_EXPERIMENT_STATUSES)
    where = ["j.status = 'pending'", f"e.status NOT IN ({marks})"]
    params: list[Any] = list(NON_SCHEDULABLE_EXPERIMENT_STATUSES)
    if exclude:
        where.append(f"j.experiment_id NOT IN ({_marks(exclude)})")
        params += list(exclude)
    if cpu_only:
        where.append("j.gpus_per_run = 0")
    if after is not None:
        prio, submitted, key = after
        where.append("(j.priority < ? OR (j.priority = ? AND (j.submit_time > ? "
                     "OR (j.submit_time = ? AND j.job_key > ?))))")
        params += [prio, prio, submitted, submitted, key]
    cursor = await db.execute(
        f"""
        SELECT j.experiment_id, j.run_id, j.gpus_per_run, j.nodes_per_run, j.priority, e.controls,
               j.submit_time, j.job_key
        FROM jobs j
        JOIN experiments e ON j.experiment_id = e.experiment_id
        WHERE {" AND ".join(where)}
        ORDER BY j.priority DESC, j.submit_time ASC, j.job_key ASC
        LIMIT ?
        """,
        [*params, limit],
    )
    return [SchedulableJob(*r) for r in await cursor.fetchall()]


async def experiment_controls(db: aiosqlite.Connection, experiment_ids: Sequence[str]) -> dict[str, str | None]:
    """``{experiment_id: controls JSON}`` for *experiment_ids* (a short list)."""
    if not experiment_ids:
        return {}
    cursor = await db.execute(
        f"SELECT experiment_id, controls FROM experiments WHERE experiment_id IN ({_marks(experiment_ids)})",
        list(experiment_ids))
    return {r[0]: r[1] for r in await cursor.fetchall()}


async def experiment_concurrency_caps(
    db: aiosqlite.Connection,
) -> dict[str, int]:
    """Return ``{experiment_id: max_concurrent}`` for every experiment.

    ``max_concurrent`` of 0 means unlimited.  Used by the scheduler to bound
    how many of an experiment's jobs run at once.
    """
    cursor = await db.execute("SELECT experiment_id, max_concurrent FROM experiments")
    rows = await cursor.fetchall()
    return {r["experiment_id"]: r["max_concurrent"] for r in rows}


async def count_pending_jobs(db: aiosqlite.Connection) -> int:
    """Return the number of jobs in 'pending' status (for health/status)."""
    cursor = await db.execute("SELECT COUNT(*) FROM jobs WHERE status = 'pending'")
    row = await cursor.fetchone()
    return int(row[0]) if row else 0


async def update_experiment_max_concurrent(
    db: aiosqlite.Connection,
    experiment_id: str,
    max_concurrent: int,
) -> ExperimentRecord | None:
    """Set an experiment's max_concurrent cap. Returns updated row or None."""
    return await _set_experiment_column(db, experiment_id, "max_concurrent", max_concurrent)


# ===============================================================================
# Job nodes (multi-node placement + per-node aggregation)
# ===============================================================================


def _row_to_job_node(row: sqlite3.Row) -> JobNodeRecord:
    success = row["success"]
    return JobNodeRecord(
        run_id=row["run_id"],
        experiment_id=row["experiment_id"],
        node_rank=row["node_rank"],
        worker_id=row["worker_id"],
        gpu_ids=row["gpu_ids"],
        status=row["status"],
        success=None if success is None else bool(success),
        elapsed=row["elapsed"],
    )


async def insert_job_nodes(
    db: aiosqlite.Connection,
    run_id: str,
    experiment_id: str,
    placements: list[tuple[int, str, list[int]]],
    *,
    commit: bool = True,
) -> None:
    """Record the placement of every node of a multi-node job.

    *placements* is a list of ``(node_rank, worker_id, gpu_ids)``.  Replaces any
    existing rows for this run (e.g. on re-dispatch).  Each node starts
    'dispatched'.
    """
    await db.execute(
        "DELETE FROM job_nodes WHERE run_id = ? AND experiment_id = ?",
        (run_id, experiment_id),
    )
    for node_rank, worker_id, gpu_ids in placements:
        await db.execute(
            """
            INSERT INTO job_nodes (run_id, experiment_id, node_rank, worker_id, gpu_ids, status)
            VALUES (?, ?, ?, ?, ?, 'dispatched')
            """,
            (run_id, experiment_id, node_rank, worker_id, json.dumps(gpu_ids)),
        )
    if commit:
        await db.commit()


async def mark_job_node_result(
    db: aiosqlite.Connection,
    run_id: str,
    experiment_id: str,
    worker_id: str,
    success: bool,
    elapsed: float,
) -> None:
    """Record one node's terminal result, keyed by the worker that ran it.

    A multi-node run places at most one node per worker, so (run_id, worker_id)
    identifies the node without needing a node_rank on the wire.
    """
    await db.execute(
        """
        UPDATE job_nodes
        SET status = ?, success = ?, elapsed = ?
        WHERE run_id = ? AND experiment_id = ? AND worker_id = ?
        """,
        ("done" if success else "failed", int(success), elapsed,
         run_id, experiment_id, worker_id),
    )
    await db.commit()


async def list_job_nodes(
    db: aiosqlite.Connection,
    run_id: str,
    experiment_id: str,
) -> list[JobNodeRecord]:
    """Return all node rows for a run, ordered by node_rank."""
    cursor = await db.execute(
        "SELECT * FROM job_nodes WHERE run_id = ? AND experiment_id = ? ORDER BY node_rank",
        (run_id, experiment_id),
    )
    return [_row_to_job_node(r) for r in await cursor.fetchall()]


async def multinode_progress(
    db: aiosqlite.Connection,
    run_id: str,
    experiment_id: str,
) -> tuple[int, bool, float]:
    """Aggregate a multi-node run's node results from the DB.

    Returns ``(remaining, all_success, max_elapsed)`` where *remaining* is the
    number of nodes not yet in a terminal state.  When *remaining* is 0 the run
    is finished: *all_success* is the AND of every node's success and
    *max_elapsed* is the slowest node's wall time.  Because this is derived from
    durable rows, it is correct even after a manager restart.
    """
    cursor = await db.execute(
        "SELECT status, success, elapsed FROM job_nodes "
        "WHERE run_id = ? AND experiment_id = ?",
        (run_id, experiment_id),
    )
    rows = await cursor.fetchall()
    remaining = 0
    all_success = True
    max_elapsed = 0.0
    for r in rows:
        if r["status"] not in ("done", "failed"):
            remaining += 1
            continue
        if not r["success"]:
            all_success = False
        if r["elapsed"] is not None and r["elapsed"] > max_elapsed:
            max_elapsed = r["elapsed"]
    return remaining, all_success, max_elapsed


async def delete_job_nodes(
    db: aiosqlite.Connection,
    run_id: str,
    experiment_id: str,
) -> None:
    """Remove a run's node rows (on finalization or cancellation)."""
    await db.execute(
        "DELETE FROM job_nodes WHERE run_id = ? AND experiment_id = ?",
        (run_id, experiment_id),
    )
    await db.commit()


async def list_jobs_by_experiment(
    db: aiosqlite.Connection,
    experiment_id: str,
    status: JobStatus | None = None,
) -> list[JobRecord]:
    """Return all jobs for an experiment, optionally filtered by status."""
    if status is not None:
        cursor = await db.execute(
            "SELECT * FROM jobs WHERE experiment_id = ? AND status = ? ORDER BY submit_time ASC",
            (experiment_id, status),
        )
    else:
        cursor = await db.execute(
            "SELECT * FROM jobs WHERE experiment_id = ? ORDER BY submit_time ASC",
            (experiment_id,),
        )
    rows = await cursor.fetchall()
    return [_row_to_job(r) for r in rows]


async def job_statuses(db: aiosqlite.Connection, experiment_id: str, run_ids: Sequence[str]) -> dict[str, str]:
    """``{run_id: status}`` for those of *run_ids* that exist in *experiment_id*."""
    in_ids, ids_param = _in_list("run_id", run_ids)
    rows = await _exec_all(
        db,
        f"SELECT run_id, status FROM jobs WHERE experiment_id = ? AND {in_ids}",
        (experiment_id, ids_param),
    )
    return {r[0]: r[1] for r in rows}


async def list_experiment_meta(db: aiosqlite.Connection) -> dict[str, dict[str, Any]]:
    """``{experiment_id: {name, campaign, status}}`` for every experiment."""
    rows = await _exec_all(db, "SELECT experiment_id, name, campaign, status FROM experiments")
    return {r[0]: {"name": r[1], "campaign": r[2], "status": r[3]} for r in rows}


async def list_run_ids(db: aiosqlite.Connection) -> dict[str, list[str]]:
    """``{run_id: [experiment_id, ...]}`` for every run there has ever been.

    A run ID is unique to its experiment, not to the manager: two experiments
    can each have a run called ``seed0``.  Notes citing run IDs use this to
    attribute the citation (see ``_notes_http.notes_mentions``).
    """
    rows = await _exec_all(db, "SELECT run_id, experiment_id FROM jobs")
    out: dict[str, list[str]] = {}
    for run_id, experiment_id in rows:
        ids = out.setdefault(run_id, [])
        if experiment_id not in ids:
            ids.append(experiment_id)
    return out


async def unfinished_jobs_with_unsafe_ids(db: aiosqlite.Connection) -> list[tuple[str, str]]:
    """``(run_id, experiment_id)`` of unfinished jobs whose IDs inserts now refuse.

    Dispatching one would build paths outside its directory on the worker and
    on the manager.  Only a database from before those checks can hold any.
    """
    rows = await _exec_all(db, f"SELECT run_id, experiment_id, artifact_id FROM jobs WHERE {_UNFINISHED_IN}")
    unsafe: list[tuple[str, str]] = []
    for run_id, experiment_id, artifact_id in rows:
        try:
            validate_run_id(run_id)
            validate_experiment_dir(experiment_id)
            if artifact_id:
                validate_artifact_id(artifact_id)
        except ValueError:
            unsafe.append((run_id, experiment_id))
    return unsafe


async def update_job_status(
    db: aiosqlite.Connection,
    run_id: str,
    experiment_id: str,
    status: JobStatus,
    *,
    only_from: Sequence[str] | None = None,
    **kwargs: Any,
) -> JobRecord | None:
    """Generic job status update.  Extra keyword arguments are set as columns
    (e.g. ``exit_code=0``, ``elapsed=12.3``).  With *only_from*, the row is
    updated only if its current status is one of those.

    Returns the updated row or None.
    """
    set_clauses = ["status = ?"]
    values: list[Any] = [status]
    if status == "pending":
        # As a retry or requeue does: nothing of the last dispatch may linger.
        set_clauses.append(_CLEAR_DISPATCH)
    elif status in FINISHED_JOB_STATUSES and "finish_time" not in kwargs:
        # Like any other end of a run, so ?since= replays it.
        kwargs = {**kwargs, "finish_time": _now_epoch()}
    for col, val in kwargs.items():
        set_clauses.append(f"{col} = ?")
        values.append(val)
    values.append(run_id)
    values.append(experiment_id)
    guard = ""
    if only_from is not None:
        guard = f" AND status IN ({','.join('?' * len(only_from))})"
        values.extend(only_from)
    row = await _exec_one(
        db,
        f"UPDATE jobs SET {', '.join(set_clauses)} WHERE run_id = ? AND experiment_id = ?{guard} RETURNING *",
        tuple(values),
    )
    if row is not None and status == "pending":
        await _reopen_experiments(db, {experiment_id})
    await db.commit()
    return _row_to_job(row) if row else None


async def dispatch_job(
    db: aiosqlite.Connection,
    run_id: str,
    experiment_id: str,
    worker_id: str,
    dispatched_gpu_ids: list[int] | None = None,
    *,
    commit: bool = True,
) -> JobRecord | None:
    """Atomically move a job from pending → dispatched.

    Uses ``UPDATE ... WHERE status = 'pending'`` as a lightweight lock so
    two schedulers cannot grab the same job.
    """
    now = _now_epoch()
    gpu_json = json.dumps(dispatched_gpu_ids) if dispatched_gpu_ids is not None else None
    row = await _exec_one(
        db,
        """
        UPDATE jobs
        SET status = 'dispatched',
            dispatch_time = ?,
            worker_id = ?,
            dispatched_gpu_ids = ?,
            attempt = attempt + 1,
            outputs_status = NULL,
            outputs_reason = NULL
        WHERE run_id = ? AND experiment_id = ? AND status = 'pending'
        RETURNING *;
        """,
        (now, worker_id, gpu_json, run_id, experiment_id),
    )
    if commit:
        await db.commit()
    return _row_to_job(row) if row else None


async def mark_job_running(
    db: aiosqlite.Connection,
    run_id: str,
    experiment_id: str,
) -> JobRecord | None:
    """Atomically move a job from dispatched → running. Sets start_time."""
    now = _now_epoch()
    row = await _exec_one(
        db,
        """
        UPDATE jobs
        SET status = 'running', start_time = ?
        WHERE run_id = ? AND experiment_id = ? AND status = 'dispatched'
        RETURNING *;
        """,
        (now, run_id, experiment_id),
    )
    await db.commit()
    return _row_to_job(row) if row else None


async def finish_job(
    db: aiosqlite.Connection,
    run_id: str,
    experiment_id: str,
    *,
    success: bool,
    exit_code: int,
    elapsed: float,
    status: JobStatus | None = None,
    reason: str | None = None,
    commit: bool = True,
) -> JobRecord | None:
    """Mark a job as done or failed, or as *status* with *reason* (a run the manager stopped)."""
    status = status or ("done" if success else "failed")
    now = _now_epoch()
    row = await _exec_one(
        db,
        f"""
        UPDATE jobs
        SET status = ?, finish_time = ?, exit_code = ?, elapsed = ?, reason = COALESCE(?, reason),
            -- The worker pushes after its result, but the push can land first.
            outputs_status = COALESCE(outputs_status, 'pending')
        WHERE run_id = ? AND experiment_id = ? AND {_ACTIVE_IN}
        RETURNING *;
        """,
        (status, now, exit_code, elapsed, reason, run_id, experiment_id),
    )
    if commit:
        await db.commit()
    return _row_to_job(row) if row else None


async def end_jobs(
    db: aiosqlite.Connection,
    keys: Sequence[tuple[str, str]],
    status: JobStatus,
    reason: str,
) -> list[JobRecord]:
    """Finish in-flight jobs the manager stopped (pruned, timed out) as *status*.

    Only dispatched/running jobs change.  ``elapsed`` runs from the process
    start, like a result's.  Returns the rows that changed.
    """
    if not keys:
        return []
    where, params = _keys_clause(keys)
    now = _now_epoch()
    rows = await _exec_all(
        db,
        f"""
        UPDATE jobs SET status = ?, reason = ?, finish_time = ?,
                        elapsed = ? - COALESCE(start_time, dispatch_time, ?)
        WHERE {where} AND {_ACTIVE_IN}
        RETURNING *
        """,
        (status, reason, now, now, now, *params),
    )
    await _delete_nodes_of(db, rows)
    await db.commit()
    return [_row_to_job(r) for r in rows]


async def set_job_reason(
    db: aiosqlite.Connection, run_id: str, experiment_id: str, reason: str | None,
) -> None:
    """Record why the manager flagged a job, e.g. that it logged no declared metric."""
    await db.execute(
        "UPDATE jobs SET reason = ? WHERE run_id = ? AND experiment_id = ?",
        (reason, run_id, experiment_id),
    )
    await db.commit()


# Columns cleared whenever a job goes back to 'pending'.
_CLEAR_DISPATCH = """
    dispatch_time = NULL,
    start_time = NULL,
    finish_time = NULL,
    elapsed = NULL,
    exit_code = NULL,
    worker_id = NULL,
    dispatched_gpu_ids = NULL,
    reason = NULL
"""


def _keys_clause(keys: Sequence[tuple[str, str]]) -> tuple[str, tuple[str, ...]]:
    """WHERE clause matching (experiment_id, run_id) *keys*.

    The keys go in as one JSON parameter.  A chain of one OR term per key hits
    SQLite's expression depth limit (1000) on a large sweep, and one ``?`` per
    key would hit the bound-variable limit.
    """
    where = (
        "((experiment_id, run_id) IN ("
        "SELECT json_extract(value, '$[0]'), json_extract(value, '$[1]') FROM json_each(?)))"
    )
    return where, (json.dumps([list(k) for k in keys]),)


async def _delete_nodes_of(db: aiosqlite.Connection, rows: Sequence[aiosqlite.Row]) -> None:
    """Drop the multi-node rows of the jobs in *rows*, the ones an UPDATE changed.

    A finished run keeps its node rows so late node output pushes still find
    them, so a cancel or requeue that left a job alone must leave them too.
    """
    if not rows:
        return
    where, params = _keys_clause([(str(r["experiment_id"]), str(r["run_id"])) for r in rows])
    await db.execute(f"DELETE FROM job_nodes WHERE {where}", params)


async def _reopen_experiments(db: aiosqlite.Connection, experiment_ids: set[str]) -> None:
    """A completed experiment that gets pending work again is running again."""
    for eid in experiment_ids:
        await db.execute(
            "UPDATE experiments SET status = 'running' WHERE experiment_id = ? AND status = 'completed'",
            (eid,),
        )


async def cancel_jobs(
    db: aiosqlite.Connection,
    keys: Sequence[tuple[str, str]],
    *,
    source: str = "manager",
    why: str | None = None,
) -> list[JobRecord]:
    """Cancel jobs that have not finished yet; finished jobs are left alone.

    *keys* are (experiment_id, run_id).  Returns the rows that were cancelled.
    Also drops their multi-node rows.  Each cancelled run's history gets a
    "cancelled" entry from *source*: *why*, or the status it was cancelled in,
    in the same transaction.
    """
    if not keys:
        return []
    where, params = _keys_clause(keys)
    # The writer runs one write at a time, so these are the statuses the
    # UPDATE below changes (RETURNING gives only the new ones).
    before = {(str(r[0]), str(r[1])): str(r[2]) for r in await _exec_all(
        db, f"SELECT experiment_id, run_id, status FROM jobs WHERE {where} AND {_UNFINISHED_IN}", params)}
    # Ended like any other run: a finish time (so ?since= replays it), and an
    # elapsed time if it had started.
    now = _now_epoch()
    rows = await _exec_all(
        db,
        f"""
        UPDATE jobs SET status = 'cancelled', finish_time = ?,
                        elapsed = ? - COALESCE(start_time, dispatch_time),
                        reason = COALESCE(?, reason)
        WHERE {where} AND {_UNFINISHED_IN}
        RETURNING *
        """,
        (now, now, why, *params),
    )
    await _delete_nodes_of(db, rows)
    cancelled = [_row_to_job(r) for r in rows]
    await add_run_events(db, [
        RunEvent(j.experiment_id, j.run_id, "cancelled", source,
                 why or f"while {before.get((j.experiment_id, j.run_id), 'pending')}")
        for j in cancelled], commit=False)
    await db.commit()
    return cancelled


async def requeue_jobs(
    db: aiosqlite.Connection,
    keys: Sequence[tuple[str, str]],
    *,
    spend_retry: bool,
) -> tuple[list[JobRecord], list[JobRecord]]:
    """Move dispatched/running jobs back to 'pending'; other rows are left alone.

    With *spend_retry* (the run was lost), each requeue uses one retry and a
    job with none left is marked failed instead.  Without it (the manager took
    the run away, e.g. an eviction), no retry is spent.

    *keys* are (experiment_id, run_id).  Returns ``(requeued, failed)``.
    Also drops their multi-node rows.
    """
    if not keys:
        return [], []
    where, params = _keys_clause(keys)
    spend = ", retry_count = retry_count + 1" if spend_retry else ""
    has_retry = " AND retry_count < max_retries" if spend_retry else ""
    requeued = await _exec_all(
        db,
        f"""
        UPDATE jobs SET status = 'pending'{spend}, {_CLEAR_DISPATCH}
        WHERE {where} AND {_ACTIVE_IN}{has_retry}
        RETURNING *
        """,
        params,
    )
    failed = []
    if spend_retry:
        failed = await _exec_all(
            db,
            f"""
            UPDATE jobs SET status = 'failed', exit_code = -1, elapsed = 0.0, finish_time = ?
            WHERE {where} AND {_ACTIVE_IN}
            RETURNING *
            """,
            (_now_epoch(), *params),
        )
    await _delete_nodes_of(db, [*requeued, *failed])
    await db.commit()
    return [_row_to_job(r) for r in requeued], [_row_to_job(r) for r in failed]


async def retry_job(
    db: aiosqlite.Connection,
    run_id: str,
    experiment_id: str,
) -> JobRecord | None:
    """Re-queue a finished job on request, with a fresh automatic-retry budget.

    ``max_retries`` caps the retries the manager makes on its own when a run is
    lost.  A retry someone asks for is not one of those.  It resets
    ``retry_count``, so the new attempt gets the full budget.  Earlier attempts
    keep their logs and metrics, which are keyed by ``attempt``.

    Returns None if the job is not finished.
    """
    row = await _exec_one(
        db,
        f"""
        UPDATE jobs SET status = 'pending', retry_count = 0, {_CLEAR_DISPATCH}
        WHERE run_id = ? AND experiment_id = ?
          AND {_FINISHED_IN}
        RETURNING *
        """,
        (run_id, experiment_id),
    )
    if row is not None:
        await _reopen_experiments(db, {experiment_id})
    await db.commit()
    return _row_to_job(row) if row else None


async def idle_running_experiments(db: aiosqlite.Connection) -> set[str]:
    """Grid experiments still ``running`` that have jobs but none that can still run.

    Completion is checked when a run ends.  These are the ones such a check
    missed (an error in between, a restart), for the scheduler to recheck.
    """
    rows = await _exec_all(db, f"""
        SELECT e.experiment_id FROM experiments e
        WHERE e.status = 'running' AND e.optimize IS NULL
          AND EXISTS (SELECT 1 FROM jobs j WHERE j.experiment_id = e.experiment_id)
          AND NOT EXISTS (SELECT 1 FROM jobs j WHERE j.experiment_id = e.experiment_id
                          AND j.{_UNFINISHED_IN})
    """)
    return {r[0] for r in rows}


async def list_active_jobs(
    db: aiosqlite.Connection,
    worker_id: str | None = None,
) -> list[JobRecord]:
    """Return dispatched/running jobs, optionally only those with a node on *worker_id*."""
    rows = await _exec_all(
        db,
        f"""
        SELECT * FROM jobs j
        WHERE j.{_ACTIVE_IN}
          AND (? IS NULL OR j.worker_id = ? OR EXISTS (
                SELECT 1 FROM job_nodes n
                WHERE n.run_id = j.run_id AND n.experiment_id = j.experiment_id
                  AND n.worker_id = ?
                  -- a node that reported its result is no longer on its worker
                  AND n.status NOT IN ('done', 'failed')))
        """,
        (worker_id, worker_id, worker_id),
    )
    return [_row_to_job(r) for r in rows]


async def apply_result_rules(
    db: aiosqlite.Connection,
    experiment_id: str,
    run_id: str,
    success: bool,
) -> list[str]:
    """After *run_id* finishes, mark the jobs its result makes moot as xfailed.

    * A success settles its singular dims, so failed probes of the same
      non-singular combo at other singular values become xfailed, whichever
      finished first.
    * The experiment's skip rules (``monotonic`` / ``singular``) then mark
      pending jobs that no longer need to run as xfailed.

    Returns the run_ids changed.
    """
    exp = await get_experiment(db, experiment_id)
    if exp is None:
        return []
    singular_dims = _json_or(exp.singular_dims, list)
    rules = _json_or(exp.skip_rules, dict)
    # A failure can only trigger monotonic skips; a success only singular ones.
    relevant = any(isinstance(r, dict) and (r.get("singular") if success else r.get("monotonic")) for r in rules.values())
    if not relevant and not singular_dims:
        return []

    rows = [(r["run_id"], r["status"], r["exit_code"], json.loads(r["combo"]))
            for r in await _exec_all(
                db,
                "SELECT run_id, status, exit_code, combo FROM jobs WHERE experiment_id = ? "
                "AND status IN ('pending', 'done', 'pruned', 'failed', 'xfailed')",
                (experiment_id,),
            )]

    xfail: list[str] = []
    if singular_dims:
        this = next((c for rid, _, _, c in rows if rid == run_id), None)
        if this is not None:
            singular = set(singular_dims)
            lex = {k: v for k, v in this.items() if k not in singular}
            siblings = [
                (rid, status) for rid, status, _, combo in rows
                if {k: v for k, v in combo.items() if k not in singular} == lex
                and any(combo.get(d) != this.get(d) for d in singular_dims)
            ]
            if success:
                xfail += [rid for rid, status in siblings if status == "failed"]
            elif any(status in ("done", "pruned") for _, status in siblings):
                # Probes can run at once, so this one may fail after another already won.
                xfail.append(run_id)
    if relevant:
        # A job skipped earlier (xfailed with no exit code) never ran, so it is not a failure.
        failed = [c for _, status, code, c in rows
                  if status == "failed" or (status == "xfailed" and code is not None)]
        # A pruned run ran fine; it was only worse than the others.
        succeeded = [c for _, status, _, c in rows if status in ("done", "pruned")]
        index = SkipIndex(failed, succeeded, rules)
        xfail += [rid for rid, status, _, combo in rows if status == "pending" and index.skips(combo)]
    if not xfail:
        return []
    in_ids, ids_param = _in_list("run_id", xfail)
    # A finish time, so ?since= replays the change.  Only the rows that changed
    # are returned; the caller announces each as xfailed.
    changed = {r[0] for r in await _exec_all(
        db,
        f"UPDATE jobs SET status = 'xfailed', finish_time = ? WHERE experiment_id = ? "
        f"AND status IN ('pending', 'failed') AND {in_ids} RETURNING run_id",
        (_now_epoch(), experiment_id, ids_param),
    )}
    await db.commit()
    return [rid for rid in dict.fromkeys(xfail) if rid in changed]


async def update_job_priority(
    db: aiosqlite.Connection,
    run_id: str,
    experiment_id: str,
    priority: float,
) -> JobRecord | None:
    """Update a job's priority."""
    # Try pending first (lightweight lock)
    row = await _exec_one(
        db,
        "UPDATE jobs SET priority = ? WHERE run_id = ? AND experiment_id = ? AND status = 'pending' RETURNING *",
        (priority, run_id, experiment_id),
    )
    if row is None:
        # Fallback: update regardless of status
        row = await _exec_one(
            db,
            "UPDATE jobs SET priority = ? WHERE run_id = ? AND experiment_id = ? RETURNING *",
            (priority, run_id, experiment_id),
        )
    await db.commit()
    return _row_to_job(row) if row else None


async def update_job_label(
    db: aiosqlite.Connection,
    run_id: str,
    experiment_id: str,
    label: str | None,
) -> JobRecord | None:
    """Set or clear a job's human-readable label."""
    row = await _exec_one(
        db,
        "UPDATE jobs SET label = ? WHERE run_id = ? AND experiment_id = ? RETURNING *",
        (label, run_id, experiment_id),
    )
    await db.commit()
    return _row_to_job(row) if row else None


async def list_jobs_by_status(
    db: aiosqlite.Connection,
    status: JobStatus,
    limit: int | None = None,
    campaign: str | None = None,
) -> list[JobRecord]:
    """Return jobs with the given *status* across all experiments (or only
    those in *campaign*), newest first.  If *limit* is provided, only the
    first N rows are returned.
    """
    sql = "SELECT * FROM jobs WHERE status = ?"
    params: list[Any] = [status]
    if campaign is not None:
        sql += f" AND {_IN_CAMPAIGN}"
        params.append(campaign)
    sql += " ORDER BY submit_time DESC"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    return [_row_to_job(r) for r in await _exec_all(db, sql, tuple(params))]


async def list_jobs_by_run_id(
    db: aiosqlite.Connection,
    run_id: str,
    experiment_id: str | None = None,
    campaign: str | None = None,
) -> list[JobRecord]:
    """Return jobs named *run_id*, newest first.

    Run IDs are unique only within an experiment, so this finds the same name
    across experiments.  *experiment_id* and *campaign* each narrow the search
    when given.
    """
    sql = "SELECT * FROM jobs WHERE run_id = ?"
    params: list[Any] = [run_id]
    if experiment_id is not None:
        sql += " AND experiment_id = ?"
        params.append(experiment_id)
    if campaign is not None:
        sql += f" AND {_IN_CAMPAIGN}"
        params.append(campaign)
    sql += " ORDER BY submit_time DESC"
    return [_row_to_job(r) for r in await _exec_all(db, sql, tuple(params))]


# Whitelist of column names that can be used with list_jobs_since.
_ALLOWED_SINCE_COLS = frozenset({"start_time", "finish_time"})


async def list_jobs_since(
    db: aiosqlite.Connection,
    experiment_id: str,
    statuses: list[JobStatus],
    since_col: str,
    since_ts: float | datetime,
) -> list[JobRecord]:
    """Return jobs for *experiment_id* with a status in *statuses* whose
    *since_col* is >= *since_ts*, ordered by that column ascending.

    *since_col* must be one of ``'start_time'`` or ``'finish_time'``
    (validated server-side to prevent SQL injection).
    """
    if since_col not in _ALLOWED_SINCE_COLS:
        raise ValueError(
            f"since_col must be one of {sorted(_ALLOWED_SINCE_COLS)}, got {since_col!r}"
        )

    placeholders = ", ".join("?" for _ in statuses)
    cursor = await db.execute(
        f"SELECT * FROM jobs WHERE experiment_id = ? AND status IN ({placeholders}) "
        f"AND {since_col} >= ? ORDER BY {since_col} ASC",
        (experiment_id, *statuses, since_ts),
    )
    rows = await cursor.fetchall()
    return [_row_to_job(r) for r in rows]


# ===============================================================================
# Artifacts
# ===============================================================================


async def register_artifact(
    db: aiosqlite.Connection,
    *,
    artifact_id: str,
    size_bytes: int | None = None,
) -> ArtifactRecord:
    """Insert or update a (legacy tarball) artifact row."""
    now = _now_epoch()
    row = await _exec_one(
        db,
        """
        INSERT INTO artifacts (artifact_id, size_bytes, stored_at)
        VALUES (?, ?, ?)
        ON CONFLICT (artifact_id) DO UPDATE SET
            size_bytes = EXCLUDED.size_bytes
        RETURNING *;
        """,
        (artifact_id, size_bytes, now),
    )
    await db.commit()
    assert row is not None
    return _row_to_artifact(row)


async def get_artifact(
    db: aiosqlite.Connection,
    artifact_id: str,
) -> ArtifactRecord | None:
    """Return a single artifact or None."""
    cursor = await db.execute("SELECT * FROM artifacts WHERE artifact_id = ?", (artifact_id,))
    row = await cursor.fetchone()
    if row is None:
        return None
    return _row_to_artifact(row)


# ===============================================================================
# Bulk / aggregation helpers
# ===============================================================================


async def count_jobs_by_status(
    db: aiosqlite.Connection,
    experiment_id: str,
) -> dict[JobStatus, int]:
    """Return ``{status: count}`` for a given experiment."""
    cursor = await db.execute(
        """
        SELECT status, COUNT(*) AS cnt
        FROM jobs
        WHERE experiment_id = ?
        GROUP BY status
        """,
        (experiment_id,),
    )
    rows = await cursor.fetchall()
    return {r["status"]: r["cnt"] for r in rows}


async def count_active_jobs(db: aiosqlite.Connection, experiment_id: str) -> int:
    """Return the number of jobs in active (non-terminal) states for an experiment."""
    row = await _exec_one(
        db, f"SELECT COUNT(*) FROM jobs WHERE experiment_id = ? AND {_UNFINISHED_IN}", (experiment_id,),
    )
    return row[0] if row else 0


async def experiment_summary(
    db: aiosqlite.Connection,
    experiment_id: str,
) -> dict[str, Any]:
    """Return a summary dict of an experiment: metadata + job counts."""
    exp = await get_experiment(db, experiment_id)
    counts = await count_jobs_by_status(db, experiment_id)
    return {
        "experiment_id": experiment_id,
        "name": exp.name if exp else None,
        "campaign": exp.campaign if exp else None,
        "status": exp.status if exp else None,
        "note": exp.note if exp else None,
        "submit_time": exp.submit_time.isoformat() if exp else None,
        "metric": exp.metric if exp else None,
        "goal": exp.goal if exp else None,
        "controls": json.loads(exp.controls) if exp and exp.controls else None,
        "manager_note": manager_note(exp) if exp else None,
        "job_counts": counts,
    }


async def list_experiments_with_counts(
    db: aiosqlite.Connection,
    status: "ExperimentStatus | None" = None,
    campaign: str | None = None,
) -> list[dict[str, Any]]:
    """List experiments with per-status job counts in a single query.

    *status* and *campaign* each narrow the list when given.
    """
    conds: list[str] = []
    params: tuple[str, ...] = ()
    if status is not None:
        conds.append("e.status = ?")
        params += (status,)
    if campaign is not None:
        conds.append("e.campaign = ?")
        params += (campaign,)
    where = f"WHERE {' AND '.join(conds)}" if conds else ""
    cursor = await db.execute(
        f"""
        SELECT e.*,
               {_JOB_COUNT_COLUMNS},
               {_ARTIFACT_COUNT_COLUMN},
               MAX(j.finish_time) AS last_finish,
               {_CODE_FILES_COLUMN}
        FROM experiments e
        LEFT JOIN jobs j ON j.experiment_id = e.experiment_id
        {where}
        GROUP BY e.experiment_id
        ORDER BY e.submit_time DESC
        """,
        params,
    )
    rows = await cursor.fetchall()
    result = []
    for r in rows:
        exp = _row_to_experiment(r)
        d = dataclasses.asdict(exp)
        d["submit_time"] = exp.submit_time.isoformat()
        d["job_counts"] = _job_counts(r, artifacts=True)
        d["code_files"] = r["code_files"]
        # When its newest run finished, so `mlsweep wait` over a campaign can skip the rest.
        last = _maybe_utc(r["last_finish"])
        d["last_finish_time"] = last.isoformat() if last else None
        d["manager_note"] = manager_note(exp)
        result.append(d)
    return result


def manager_note(exp: ExperimentRecord) -> str | None:
    """Why the manager paused or completed *exp*: a run control's note, or its optimizer's."""
    return spec_note(exp.controls, exp.optimize)


async def delete_experiment(
    db: aiosqlite.Connection,
    experiment_id: str,
) -> bool:
    """Delete an experiment and all its jobs. Returns True if it existed."""
    keys = "SELECT job_key FROM jobs WHERE experiment_id = ?"
    await db.execute(f"DELETE FROM metrics WHERE job_key IN ({keys})", (experiment_id,))
    await db.execute(f"DELETE FROM logs WHERE job_key IN ({keys})", (experiment_id,))
    await db.execute(f"DELETE FROM run_outputs WHERE job_key IN ({keys})", (experiment_id,))
    await db.execute("DELETE FROM jobs WHERE experiment_id = ?", (experiment_id,))
    await db.execute("DELETE FROM job_nodes WHERE experiment_id = ?", (experiment_id,))
    await db.execute("DELETE FROM code_submissions WHERE experiment_id = ?", (experiment_id,))
    row = await _exec_one(
        db,
        "DELETE FROM experiments WHERE experiment_id = ? RETURNING experiment_id",
        (experiment_id,),
    )
    await db.commit()
    return row is not None


async def _shrink_expected_jobs(db: aiosqlite.Connection, experiment_id: str, n: int) -> None:
    """A Bayesian sweep's budget counts its own trials; runs that left it no longer count."""
    await db.execute(
        "UPDATE experiments SET expected_jobs = MAX(0, expected_jobs - ?) "
        "WHERE experiment_id = ? AND expected_jobs > 0",
        (n, experiment_id),
    )


async def move_jobs(
    db: aiosqlite.Connection,
    source: str,
    target: str,
    run_ids: Sequence[str],
) -> list[str]:
    """Move finished (or pending) runs from experiment *source* to *target*.

    Metrics and logs follow (they are keyed by job_key).  The caller checks
    that both experiments exist, that the runs are finished or pending, and
    that no run ID is already taken in *target*.  Returns the run IDs moved.
    """
    if not run_ids:
        return []
    in_ids, ids_param = _in_list("run_id", run_ids)
    rows = await _exec_all(
        db,
        f"UPDATE jobs SET experiment_id = ?, move_to = NULL WHERE experiment_id = ? "
        f"AND {in_ids} AND ({_FINISHED_IN} OR status = 'pending') RETURNING run_id, status",
        (target, source, ids_param),
    )
    moved = [r[0] for r in rows]
    if any(r[1] == "pending" for r in rows):
        await _reopen_experiments(db, {target})
    if moved:
        in_moved, moved_param = _in_list("run_id", moved)
        await db.execute(
            f"UPDATE job_nodes SET experiment_id = ? WHERE experiment_id = ? AND {in_moved}",
            (target, source, moved_param),
        )
        await _shrink_expected_jobs(db, source, len(moved))
    await db.commit()
    return moved


async def set_move_to(
    db: aiosqlite.Connection, source: str, run_ids: Sequence[str], target: str | None,
) -> list[str]:
    """Mark in-flight runs of *source* to move to *target* once they finish
    (None: no longer).  Returns the run IDs marked."""
    if not run_ids:
        return []
    only_live = "AND status IN ('dispatched', 'running') " if target is not None else ""
    in_ids, ids_param = _in_list("run_id", run_ids)
    rows = await _exec_all(
        db,
        f"UPDATE jobs SET move_to = ? WHERE experiment_id = ? AND {in_ids} "
        f"{only_live}RETURNING run_id",
        (target, source, ids_param),
    )
    await db.commit()
    return [r[0] for r in rows]


async def list_due_moves(db: aiosqlite.Connection, experiment_ids: Iterable[str]) -> list[tuple[str, str, str]]:
    """``(experiment_id, run_id, move_to)`` of finished runs in *experiment_ids* marked to move."""
    ids = list(experiment_ids)
    if not ids:
        return []
    rows = await _exec_all(
        db,
        f"SELECT experiment_id, run_id, move_to FROM jobs WHERE move_to IS NOT NULL "
        f"AND experiment_id IN ({_marks(ids)}) AND {_FINISHED_IN}",
        tuple(ids),
    )
    return [(r[0], r[1], r[2]) for r in rows]


async def purge_jobs(
    db: aiosqlite.Connection,
    experiment_id: str,
    run_ids: Sequence[str],
) -> list[str]:
    """Delete runs with their metrics and logs.  The caller checks they are
    finished.  Returns the run IDs deleted."""
    if not run_ids:
        return []
    in_ids, ids_param = _in_list("run_id", run_ids)
    params = (experiment_id, ids_param)
    keys = (f"SELECT job_key FROM jobs WHERE experiment_id = ? AND {in_ids} "
            f"AND {_FINISHED_IN}")
    await db.execute(f"DELETE FROM metrics WHERE job_key IN ({keys})", params)
    await db.execute(f"DELETE FROM logs WHERE job_key IN ({keys})", params)
    await db.execute(f"DELETE FROM run_outputs WHERE job_key IN ({keys})", params)
    await db.execute(
        f"DELETE FROM job_nodes WHERE experiment_id = ? AND {in_ids} "
        f"AND run_id IN (SELECT run_id FROM jobs WHERE experiment_id = ? AND {in_ids} "
        f"AND {_FINISHED_IN})",
        (experiment_id, ids_param, experiment_id, ids_param),
    )
    rows = await _exec_all(
        db,
        f"DELETE FROM jobs WHERE experiment_id = ? AND {in_ids} AND {_FINISHED_IN} "
        "RETURNING run_id",
        params,
    )
    await _shrink_expected_jobs(db, experiment_id, len(rows))
    await db.commit()
    return [r[0] for r in rows]


# What garbage collection removes: result key -> (table, WHERE clause).  A job
# cannot outlive its experiment (jobs.experiment_id is a foreign key).
_ORPHAN_ROWS = {
    "metric_rows": ("metrics", "job_key NOT IN (SELECT job_key FROM jobs)"),
    "log_rows": ("logs", "job_key NOT IN (SELECT job_key FROM jobs)"),
    "job_node_rows": ("job_nodes", "NOT EXISTS (SELECT 1 FROM jobs j "
                                   "WHERE j.run_id = job_nodes.run_id AND j.experiment_id = job_nodes.experiment_id)"),
}
# Code is in use while a run, a code submission, or a Bayesian sweep's spec
# (which hands its artifact to every new trial) names it.
_UNUSED_ARTIFACT = (
    "artifact_id NOT IN (SELECT artifact_id FROM jobs WHERE artifact_id IS NOT NULL)"
    " AND artifact_id NOT IN (SELECT artifact_id FROM code_submissions WHERE artifact_id IS NOT NULL)"
    " AND NOT EXISTS (SELECT 1 FROM experiments e WHERE e.optimize IS NOT NULL"
    " AND instr(e.optimize, '\"' || artifacts.artifact_id || '\"') > 0)"
)


async def find_orphans(db: aiosqlite.Connection, *, artifact_min_age: float = 3600.0) -> dict[str, Any]:
    """What garbage collection would remove from the database (read-only).

    Rows whose job is gone, and code artifacts that no job
    references and that were stored more than *artifact_min_age* seconds ago
    (a fresh one may be about to get its jobs).  Also the IDs that exist, for
    finding files that nothing refers to.
    """
    counts: dict[str, int] = {}
    for key, (table, where) in _ORPHAN_ROWS.items():
        row = await _exec_one(db, f"SELECT COUNT(*) FROM {table} WHERE {where}")
        counts[key] = int(row[0]) if row else 0
    arts = await _exec_all(
        db,
        f"SELECT artifact_id, COALESCE(size_bytes, 0) FROM artifacts WHERE stored_at < ? AND {_UNUSED_ARTIFACT}",
        (_now_epoch() - artifact_min_age,),
    )
    return {
        "rows": counts,
        "artifacts": [{"artifact_id": r[0], "size_bytes": int(r[1])} for r in arts],
        "referenced_artifacts": {r[0] for r in await _exec_all(
            db, "SELECT DISTINCT artifact_id FROM jobs WHERE artifact_id IS NOT NULL "
                "UNION SELECT artifact_id FROM code_submissions WHERE artifact_id IS NOT NULL")},
        "known_artifacts": {r[0] for r in await _exec_all(db, "SELECT artifact_id FROM artifacts")},
        "experiments": {r[0] for r in await _exec_all(db, "SELECT experiment_id FROM experiments")},
        "runs": {(r[0], r[1]) for r in await _exec_all(db, "SELECT experiment_id, run_id FROM jobs")},
    }


async def delete_orphans(db: aiosqlite.Connection, artifact_ids: Sequence[str]) -> dict[str, int]:
    """Delete orphaned rows (see ``find_orphans``) and the given artifact rows."""
    out: dict[str, int] = {}
    for key, (table, where) in _ORPHAN_ROWS.items():
        cur = await db.execute(f"DELETE FROM {table} WHERE {where}")
        out[key] = cur.rowcount
    out["artifacts"] = 0
    if artifact_ids:
        cur = await db.execute(
            f"DELETE FROM artifacts WHERE artifact_id IN ({_marks(artifact_ids)}) AND {_UNUSED_ARTIFACT}",
            tuple(artifact_ids))
        out["artifacts"] = cur.rowcount
    await db.commit()
    return out


# ===============================================================================
# Metrics
# ===============================================================================


async def insert_metric(
    db: aiosqlite.Connection,
    job_key: int,
    attempt: int,
    step: int,
    data: dict[str, Any],
) -> None:
    """Persist one metric row, merging into any row already at this step.

    A second ``log()`` at the same step is merged (not dropped): keys already
    stored are preserved, and keys in *data* are added or overwrite them.
    """
    await db.execute(_METRIC_UPSERT, _metric_row(job_key, attempt, step, data))
    await db.commit()


_METRIC_UPSERT = """
    INSERT INTO metrics (job_key, attempt, step, data)
    VALUES (?, ?, ?, ?)
    ON CONFLICT (job_key, attempt, step) DO UPDATE SET
        -- A BLOB is the attempt's packed metrics (see pack_metrics): a late
        -- row for an attempt already packed is dropped, never written over it.
        data = CASE WHEN typeof(data) = 'text'
                    THEN json_patch(data, excluded.data)
                    ELSE data
               END
"""
_LOG_INSERT = "INSERT OR IGNORE INTO logs (job_key, attempt, seq, data) VALUES (?, ?, ?, ?)"


def _metric_row(job_key: int, attempt: int, step: int, data: dict[str, Any]) -> tuple[Any, ...]:
    return (job_key, attempt, step, json.dumps(data, separators=(",", ":")))


async def write_stream_rows(db: aiosqlite.Connection, rows: list[tuple[str, tuple[Any, ...]]]) -> None:
    """Write queued metric and log rows (``("metric" | "log", params)``) in order, in one commit.

    The manager counts these rows as stored once queued, so losing them would
    leave gaps nothing asks to replay.  If the batch fails, each row is written
    on its own, and only a row that fails by itself is lost (and printed).
    """
    sql = {"metric": _METRIC_UPSERT, "log": _LOG_INSERT}
    try:
        # One statement per table: the order between the two tables does not
        # matter, and within each it is kept.
        for kind, statement in sql.items():
            params = [p for k, p in rows if k == kind]
            if params:
                await db.executemany(statement, params)
        await db.commit()
        return
    except sqlite3.Error as exc:
        await db.rollback()
        print(f"WARN: writing {len(rows)} log/metric rows at once failed ({exc!r}); writing them one by one",
              file=sys.stderr)
    lost = 0
    for kind, row in rows:
        try:
            await db.execute(sql[kind], row)
            await db.commit()
        except sqlite3.Error as exc:
            await db.rollback()
            lost += 1
            if lost == 1:
                print(f"ERROR: a {kind} row could not be written: {exc!r}", file=sys.stderr)
    if lost:
        print(f"ERROR: {lost} of {len(rows)} log/metric rows were lost", file=sys.stderr)


async def metric_rows_by_experiment(
    db: aiosqlite.Connection,
    experiment_id: str,
) -> dict[str, list[tuple[int, str | bytes]]]:
    """Every run's latest-attempt metric rows for one experiment, still packed.

    One query rather than one per run: notes charts load a whole experiment at
    a time.  Runs with no metrics are absent.
    """
    rows = await _exec_all(
        db,
        """
        SELECT j.run_id, m.step, m.data FROM metrics m JOIN jobs j ON m.job_key = j.job_key
        WHERE j.experiment_id = ?
          AND m.attempt = j.attempt  -- the current attempt, never an earlier one's values
        ORDER BY j.run_id, m.step
        """,
        (experiment_id,),
    )
    out: dict[str, list[tuple[int, str | bytes]]] = {}
    for run_id, step, data in rows:
        out.setdefault(run_id, []).append((step, data))
    return out


async def latest_metric_rows(
    db: aiosqlite.Connection, experiment_id: str,
) -> dict[str, tuple[int, list[tuple[int, str | bytes]]]]:
    """``{run_id: (attempt, rows)}``: each run's latest attempt's metric rows, still packed."""
    rows = await _exec_all(
        db,
        """
        SELECT j.run_id, m.attempt, m.step, m.data FROM metrics m JOIN jobs j ON m.job_key = j.job_key
        WHERE j.experiment_id = ?
          AND m.attempt = j.attempt  -- the current attempt, never an earlier one's values
        ORDER BY j.run_id, m.step
        """,
        (experiment_id,),
    )
    out: dict[str, tuple[int, list[tuple[int, str | bytes]]]] = {}
    for run_id, attempt, step, data in rows:
        out.setdefault(run_id, (attempt, []))[1].append((step, data))
    return out


async def experiments_for_run(db: aiosqlite.Connection, run_id: str) -> list[str]:
    """The experiments that have a run called *run_id* (a run ID is per experiment)."""
    rows = await _exec_all(
        db, "SELECT DISTINCT experiment_id FROM jobs WHERE run_id = ? ORDER BY experiment_id",
        (run_id,))
    return [r[0] for r in rows]


async def metric_rows_for_run(
    db: aiosqlite.Connection,
    run_id: str,
    experiment_id: str,
) -> list[tuple[int, str | bytes]]:
    """The latest attempt's stored metric rows for a run, still packed."""
    return [(r[0], r[1]) for r in await _exec_all(
        db,
        """
        SELECT m.step, m.data FROM metrics m JOIN jobs j ON m.job_key = j.job_key
        WHERE j.experiment_id = ? AND j.run_id = ?
          AND m.attempt = j.attempt  -- the current attempt, never an earlier one's values
        """,
        (experiment_id, run_id),
    )]


def parse_metric_rows(rows: Sequence[tuple[int, str | bytes]]) -> list[dict[str, Any]]:
    """Rows from ``metric_rows_for_run`` as dicts, ordered by step."""
    by_step = _merge_metric_rows(rows)
    out = []
    for step in sorted(by_step):
        try:
            data = json.loads(by_step[step])
        except ValueError:
            continue  # a damaged row
        if isinstance(data, dict):
            out.append({**data, "step": step})
    return out


async def get_metrics_for_run(
    db: aiosqlite.Connection,
    run_id: str,
    experiment_id: str,
) -> list[dict[str, Any]]:
    """Return the latest attempt's metric rows for a run as dicts, ordered by step."""
    return parse_metric_rows(await metric_rows_for_run(db, run_id, experiment_id))


# ===============================================================================
# Logs
# ===============================================================================


async def insert_log(
    db: aiosqlite.Connection,
    job_key: int,
    attempt: int,
    seq: int,
    data: str,
) -> None:
    """Persist one log chunk.  A duplicate (job_key, attempt, seq) is ignored."""
    await db.execute(_LOG_INSERT, (job_key, attempt, seq, _pack_log(data)))
    await db.commit()


async def last_log_seq(db: aiosqlite.Connection, job_key: int, attempt: int) -> int:
    """Byte offset in the run's training.log up to which the log is stored."""
    row = await _exec_one(
        db, "SELECT MAX(seq) FROM logs WHERE job_key = ? AND attempt = ?", (job_key, attempt),
    )
    return int(row[0]) if row and row[0] is not None else 0


async def get_logs_for_run(
    db: aiosqlite.Connection,
    run_id: str,
    experiment_id: str,
) -> str:
    """Return a run's log text, every attempt in order, each after a header line
    when there was more than one."""
    text, _ = await get_logs_with_seq_for_run(db, run_id, experiment_id)
    return text


async def get_logs_with_seq_for_run(
    db: aiosqlite.Connection,
    run_id: str,
    experiment_id: str,
) -> tuple[str, int]:
    """Return a run's log text and the current attempt's last stored byte offset.

    Both come from one statement, so they are the same snapshot.  A client
    that also follows the live stream drops live chunks at or below the
    offset, as the text already holds them.
    """
    rows = await _exec_all(
        db,
        """
        SELECT l.attempt, l.seq, l.data, j.attempt AS current_attempt
        FROM logs l JOIN jobs j ON l.job_key = j.job_key
        WHERE j.experiment_id = ? AND j.run_id = ?
        ORDER BY l.attempt, l.seq
        """,
        (experiment_id, run_id),
    )
    # Inflating a compacted log can take a while, so it happens off the event loop.
    return await asyncio.to_thread(_log_text_and_seq, rows)


def _log_text_and_seq(rows: Sequence[aiosqlite.Row]) -> tuple[str, int]:
    """The log text of *rows* (ordered by attempt, seq) and the current attempt's last seq."""
    multiple = len({row["attempt"] for row in rows}) > 1
    parts: list[str] = []
    attempt = None
    seq = 0
    for row in rows:
        if row["attempt"] == row["current_attempt"]:
            seq = max(seq, int(row["seq"]))
        if multiple and row["attempt"] != attempt:
            attempt = row["attempt"]
            if parts and not parts[-1].endswith("\n"):
                parts.append("\n")
            parts.append(f"[mlsweep] ── attempt {attempt} ──\n")
        parts.append(_unpack_log(row["data"]))
    return "".join(parts), seq


# A compacted log is one row, so this compression is a level above the live one.
_COMPACT_LOG_LEVEL = 9


async def uncompacted_log_attempts(
    db: aiosqlite.Connection, limit: int = 64, after: tuple[int, int] = (-1, -1),
) -> list[tuple[int, int]]:
    """``(job_key, attempt)`` of finished attempts whose log is still in several rows.

    An attempt is finished once a later one has been dispatched, or once its
    job is in a finished status.  Only attempts past *after* are returned, in
    order, so a caller can page through them.
    """
    rows = await _exec_all(
        db,
        f"""
        SELECT l.job_key, l.attempt FROM logs l JOIN jobs j ON j.job_key = l.job_key
        WHERE (l.job_key, l.attempt) > (?, ?)
          AND (l.attempt < j.attempt OR (l.attempt = j.attempt AND j.{_FINISHED_IN}))
        GROUP BY l.job_key, l.attempt HAVING COUNT(*) > 1
        ORDER BY l.job_key, l.attempt
        LIMIT ?
        """,
        (*after, limit),
    )
    return [(r[0], r[1]) for r in rows]


def _join_log_rows(datas: Sequence[str | bytes]) -> str | bytes:
    """One row's data holding the text of *datas*, in the form ``insert_log`` stores."""
    return _pack_log("".join(_unpack_log(d) for d in datas), _COMPACT_LOG_LEVEL)


async def replace_log_rows(
    db: aiosqlite.Connection,
    job_key: int,
    attempt: int,
    count: int,
    last_seq: int,
    data: str | bytes,
) -> bool:
    """Replace an attempt's rows up to *last_seq* with one row, in one transaction.

    *count* is how many rows the caller read up to *last_seq*.  If that no
    longer matches (the job was deleted, or the rows changed), nothing is
    written and this returns False.  Rows after *last_seq* are kept.
    """
    row = await _exec_one(
        db,
        "SELECT COUNT(*), MAX(seq) FROM logs WHERE job_key = ? AND attempt = ? AND seq <= ?",
        (job_key, attempt, last_seq),
    )
    if row is None or (row[0], row[1]) != (count, last_seq):
        return False
    await db.execute(
        "DELETE FROM logs WHERE job_key = ? AND attempt = ? AND seq <= ?",
        (job_key, attempt, last_seq),
    )
    await db.execute(
        "INSERT INTO logs (job_key, attempt, seq, data) VALUES (?, ?, ?, ?)",
        (job_key, attempt, last_seq, data),
    )
    await db.commit()
    return True


async def compact_log_attempt(
    db: aiosqlite.Connection, writer: DbWriter, job_key: int, attempt: int,
) -> bool:
    """Compress one attempt's log rows into a single row.

    The rows are read on *db* and compressed off the event loop.  Only the
    swap goes through *writer*, as one transaction checked against what was
    read.  Interrupting this at any point leaves the log as it was.  Returns
    True if the rows were replaced.
    """
    rows = await _exec_all(
        db,
        "SELECT seq, data FROM logs WHERE job_key = ? AND attempt = ? ORDER BY seq",
        (job_key, attempt),
    )
    if len(rows) < 2:
        return False
    data = await asyncio.to_thread(_join_log_rows, [r[1] for r in rows])
    return await writer.replace_log_rows(job_key, attempt, len(rows), rows[-1][0], data)


# Free pages released per write, so other writes are not held up for long.
_VACUUM_PAGES = 2000


async def release_free_pages(db: aiosqlite.Connection) -> bool:
    """Shrink the file by up to ``_VACUUM_PAGES`` free pages (a no-op without
    incremental auto-vacuum).  Returns whether free pages remain."""
    mode = await _exec_all(db, "PRAGMA auto_vacuum")
    if not mode or mode[0][0] != 2:  # 2 is INCREMENTAL
        return False
    await _exec_all(db, f"PRAGMA incremental_vacuum({_VACUUM_PAGES})")
    await db.commit()
    rows = await _exec_all(db, "PRAGMA freelist_count")
    return bool(rows and rows[0][0])


# Seconds between sweeps for finished logs.
_COMPACT_INTERVAL = 30.0


async def log_compactor(db: aiosqlite.Connection, writer: DbWriter) -> None:
    """Compact finished attempts' logs, one at a time, behind other writes.

    Runs for the life of the manager.  Whatever it has not reached yet is
    still readable as it is, and it picks up again after a restart.  Each
    sweep pages through the backlog once, then waits before the next.
    """
    while True:
        after = (-1, -1)
        try:
            compacted = False
            while batch := await uncompacted_log_attempts(db, after=after):
                for job_key, attempt in batch:
                    # One attempt that cannot be compacted must not hold up the rest.
                    try:
                        compacted |= await compact_log_attempt(db, writer, job_key, attempt)
                    except Exception as e:
                        print(f"log compaction of job {job_key} attempt {attempt} failed: {e!r}")
                after = batch[-1]
            if compacted:
                await writer.release_free_pages()
        except Exception as e:
            print(f"log compaction failed: {e!r}")
        await asyncio.sleep(_COMPACT_INTERVAL)


# ===============================================================================
# DB Writer Actor
# ===============================================================================


# ── Run outputs ───────────────────────────────────────────────────────────────


async def get_run_outputs(
    db: aiosqlite.Connection, job_key: int, attempt: int, node: int = 0,
) -> tuple[str, bool] | None:
    """(manifest JSON, final) last committed for this attempt and node, or None."""
    row = await _exec_one(db, "SELECT manifest, final FROM run_outputs WHERE job_key = ? AND attempt = ? AND node = ?",
                          (job_key, attempt, node))
    return (row[0], bool(row[1])) if row else None


async def latest_earlier_run_outputs(
    db: aiosqlite.Connection, job_key: int, attempt: int, node: int = 0,
) -> str | None:
    """The manifest of the latest attempt before *attempt* (same node), or None."""
    row = await _exec_one(db, "SELECT manifest FROM run_outputs WHERE job_key = ? AND node = ? AND attempt < ? "
                              "ORDER BY attempt DESC LIMIT 1", (job_key, node, attempt))
    return row[0] if row else None


async def put_run_outputs(
    db: aiosqlite.Connection, job_key: int, attempt: int, node: int, manifest: str, *,
    final: bool, size: int, run_id: str, experiment_id: str, nodes: int,
    status_if_final: str, reason: str | None,
) -> str | None:
    """Store a committed manifest; once every node's final push is in, set the job's
    outputs status (if *attempt* is still its latest).  Returns the status set, if any."""
    await db.execute(
        """
        INSERT INTO run_outputs (job_key, attempt, node, manifest, final, bytes, updated)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (job_key, attempt, node) DO UPDATE SET
            manifest = excluded.manifest, final = MAX(final, excluded.final),
            bytes = excluded.bytes, updated = excluded.updated
        """,
        (job_key, attempt, node, manifest, int(final), size, _now_epoch()),
    )
    status = None
    if final:
        row = await _exec_one(db, "SELECT COUNT(*) FROM run_outputs WHERE job_key = ? AND attempt = ? AND final = 1",
                              (job_key, attempt))
        if row and row[0] >= max(1, nodes):
            await db.execute(
                "UPDATE jobs SET outputs_status = ?, outputs_reason = ? "
                "WHERE run_id = ? AND experiment_id = ? AND attempt = ?",
                (status_if_final, reason, run_id, experiment_id, attempt))
            status = status_if_final
    await db.commit()
    return status


async def set_outputs_status(
    db: aiosqlite.Connection, run_id: str, experiment_id: str, attempt: int, status: str, reason: str | None,
) -> bool:
    """Set the outputs status of *attempt* (if it is still the job's latest) unless already synced."""
    cur = await db.execute(
        "UPDATE jobs SET outputs_status = ?, outputs_reason = ? WHERE run_id = ? AND experiment_id = ? "
        "AND attempt = ? AND COALESCE(outputs_status, '') != 'synced'",
        (status, reason, run_id, experiment_id, attempt))
    await db.commit()
    return cur.rowcount > 0


async def fail_pending_outputs_of_worker(db: aiosqlite.Connection, worker_id: str, reason: str) -> int:
    """Finished jobs of *worker_id* whose outputs never arrived: mark them failed."""
    cur = await db.execute(
        f"UPDATE jobs SET outputs_status = 'failed', outputs_reason = ? "
        f"WHERE worker_id = ? AND outputs_status = 'pending' AND {_FINISHED_IN}",
        (reason, worker_id))
    await db.commit()
    return cur.rowcount


async def _nothing() -> None:
    return None


class DbWriter:
    """Serial write actor for the SQLite database.

    Owns an exclusive write connection.  All mutations are submitted through
    an asyncio.Queue and processed one at a time, eliminating the
    "cannot commit transaction - SQL statements in progress" race that occurs
    when multiple coroutines share a single aiosqlite connection.

    Usage::

        writer = DbWriter(write_db)
        asyncio.create_task(writer.run())   # start the actor loop
        await writer.finish_job(...)        # submit a write from any coroutine
    """

    def __init__(self, db: aiosqlite.Connection) -> None:
        self._db = db
        # (priority, seq, fn, fut): background writes (priority 1) run only
        # when no normal write (priority 0) is waiting.  seq keeps each
        # priority FIFO and ensures fn/fut are never compared.
        self._q: asyncio.PriorityQueue[
            tuple[int, int, Callable[[], Coroutine[Any, Any, Any]], asyncio.Future[Any]]
        ] = asyncio.PriorityQueue()
        self._seq = itertools.count()
        self._stream: list[tuple[str, tuple[Any, ...]]] | None = None  # see _stream_row
        # Called with the experiment ids whose runs were deleted or moved, so
        # in-memory state built from their runs (pruning rungs, cached metric
        # values) is rebuilt.  The manager sets it to ManagerState.forget_runs.
        self.on_runs_removed: Callable[[set[str]], None] | None = None

    def _runs_removed(self, experiment_ids: set[str]) -> None:
        if self.on_runs_removed is not None and experiment_ids:
            self.on_runs_removed(experiment_ids)

    async def run(self) -> None:
        """Actor loop — run as a long-lived asyncio task."""
        while True:
            _, _, fn, fut = await self._q.get()
            try:
                result = await fn()
            except asyncio.CancelledError:
                # The actor itself is being stopped.  Release whoever waits on
                # this write instead of leaving its future pending forever.
                if not fut.done():
                    fut.cancel()
                raise
            except Exception as exc:
                try:
                    await self._db.rollback()
                except Exception:
                    pass
                # The caller may have been cancelled while its write was queued
                # (an HTTP request can be cancelled, and shutdown cancels the
                # scheduler and compactor).  Setting a result on that future
                # raises InvalidStateError; letting it escape here used to kill
                # the actor and hang every later write.
                if not fut.done():
                    fut.set_exception(exc)
            else:
                if not fut.done():
                    fut.set_result(result)

    async def drain(self, timeout: float) -> bool:
        """Wait until every write queued so far is done.  False on *timeout*.

        For shutdown: cancelling the actor drops whatever is still queued.
        """
        fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        await self._q.put((2, next(self._seq), _nothing, fut))  # after every other priority
        try:
            await asyncio.wait_for(asyncio.shield(fut), timeout)
        except asyncio.TimeoutError:
            return False
        return True

    def _submit(
        self, fn: Callable[[], Coroutine[Any, Any, _T]], *, background: bool = False,
    ) -> "asyncio.Future[_T]":
        fut: asyncio.Future[_T] = asyncio.get_running_loop().create_future()
        self._q.put_nowait((int(background), next(self._seq), fn, fut))
        return fut

    async def _enqueue(
        self, fn: Callable[[], Coroutine[Any, Any, _T]], *, background: bool = False,
    ) -> _T:
        return await self._submit(fn, background=background)

    def _later(self, what: str, fn: Callable[[], Coroutine[Any, Any, Any]]) -> None:
        """Queue a write without waiting for it; a failure is printed.

        For the stream of a run's log, metrics and start, which arrive far faster
        than one commit each could keep up with if every message waited for its
        own.  Writes run in the order queued, so a later write that is waited for
        (a result's) still sees these done.
        """
        def report(fut: "asyncio.Future[Any]") -> None:
            if not fut.cancelled() and fut.exception() is not None:
                print(f"ERROR: writing {what} failed: {fut.exception()!r}", file=sys.stderr)
        self._submit(fn).add_done_callback(report)

    # Writes queued but not done, and log and metric rows waiting for theirs,
    # past which a worker's messages wait (see pace).
    PACE_LIMIT = 5000
    PACE_ROWS = 100_000

    async def pace(self) -> None:
        """Wait for the queued writes when too many are waiting.

        The connection that called this reads no more until then, so a worker
        sending faster than the database writes slows down instead of the
        queue growing without bound.
        """
        if self._q.qsize() > self.PACE_LIMIT or len(self._stream or ()) > self.PACE_ROWS:
            await self._enqueue(_nothing)

    # ── Experiments ───────────────────────────────────────────────────────────

    async def create_experiment(
        self,
        *,
        experiment_id: str,
        name: str,
        campaign: str,
        controller_id: str | None = None,
        note: str | None = None,
        status: ExperimentStatus = "running",
        expected_jobs: int = 0,
        singular_dims: list[str] | None = None,
        max_concurrent: int = 0,
        skip_rules: dict[str, Any] | None = None,
        metric: str | None = None,
        goal: str | None = None,
        optimize: dict[str, Any] | None = None,
        code: dict[str, Any] | None = None,
        controls: dict[str, Any] | None = None,
        capture_session: str | None = None,
    ) -> ExperimentRecord:
        db = self._db
        return await self._enqueue(lambda: create_experiment(
            db, experiment_id=experiment_id, name=name, campaign=campaign,
            controller_id=controller_id, note=note,
            status=status, expected_jobs=expected_jobs,
            singular_dims=singular_dims, max_concurrent=max_concurrent,
            skip_rules=skip_rules, metric=metric, goal=goal, optimize=optimize,
            code=code, controls=controls, capture_session=capture_session,
        ))

    async def create_experiment_with_jobs(
        self, *, jobs: list[dict[str, Any]], **fields: Any,
    ) -> tuple[ExperimentRecord, list[JobRecord]]:
        db = self._db
        return await self._enqueue(lambda: create_experiment_with_jobs(db, jobs=jobs, **fields))

    async def update_experiment_optimize(self, experiment_id: str, optimize: dict[str, Any]) -> None:
        db = self._db
        await self._enqueue(lambda: update_experiment_optimize(db, experiment_id, optimize))

    async def update_experiment_status(
        self, experiment_id: str, status: ExperimentStatus
    ) -> ExperimentRecord | None:
        db = self._db
        return await self._enqueue(lambda: update_experiment_status(db, experiment_id, status))

    async def update_experiment_max_concurrent(
        self, experiment_id: str, max_concurrent: int
    ) -> ExperimentRecord | None:
        db = self._db
        return await self._enqueue(lambda: update_experiment_max_concurrent(db, experiment_id, max_concurrent))

    async def update_experiment_name(
        self, experiment_id: str, name: str
    ) -> ExperimentRecord | None:
        db = self._db
        return await self._enqueue(lambda: update_experiment_name(db, experiment_id, name))

    async def update_experiment_note(
        self, experiment_id: str, note: str | None
    ) -> ExperimentRecord | None:
        db = self._db
        return await self._enqueue(lambda: update_experiment_note(db, experiment_id, note))

    async def update_experiment_campaign(
        self, experiment_id: str, campaign: str
    ) -> ExperimentRecord | None:
        db = self._db
        return await self._enqueue(lambda: update_experiment_campaign(db, experiment_id, campaign))

    async def delete_experiment(self, experiment_id: str) -> bool:
        db = self._db
        existed: bool = await self._enqueue(lambda: delete_experiment(db, experiment_id))
        self._runs_removed({experiment_id})
        return existed

    async def move_jobs(self, source: str, target: str, run_ids: Sequence[str]) -> list[str]:
        db = self._db
        moved: list[str] = await self._enqueue(lambda: move_jobs(db, source, target, run_ids))
        if moved:
            self._runs_removed({source, target})
        return moved

    async def set_move_to(self, source: str, run_ids: Sequence[str], target: str | None) -> list[str]:
        db = self._db
        return await self._enqueue(lambda: set_move_to(db, source, run_ids, target))

    async def purge_jobs(self, experiment_id: str, run_ids: Sequence[str]) -> list[str]:
        db = self._db
        purged: list[str] = await self._enqueue(lambda: purge_jobs(db, experiment_id, run_ids))
        if purged:
            self._runs_removed({experiment_id})
        return purged

    async def delete_orphans(self, artifact_ids: Sequence[str]) -> dict[str, int]:
        db = self._db
        return await self._enqueue(lambda: delete_orphans(db, artifact_ids))

    async def vacuum(self) -> None:
        """Rebuild the database file to return free pages to the filesystem."""
        db = self._db

        async def _vacuum() -> None:
            await db.commit()
            await db.execute("VACUUM")
        await self._enqueue(_vacuum)

    # ── Workers ───────────────────────────────────────────────────────────────

    async def upsert_worker(
        self,
        *,
        worker_id: str,
        host: str,
        remote_dir: str,
        scratch_dir: str | None = None,
        port: int = 7890,
        ssh_key: str | None = None,
        venv: str | None = None,
        devices: str | None = None,
        unhealthy_devices: str | None = None,
        status: WorkerStatus = "connected",
        last_error: str | None = None,
        tunnel: bool = False,
        reported_devices: str | None = None,
    ) -> WorkerRecord:
        db = self._db
        return await self._enqueue(lambda: upsert_worker(
            db, worker_id=worker_id, host=host, remote_dir=remote_dir,
            scratch_dir=scratch_dir, port=port, ssh_key=ssh_key,
            venv=venv, devices=devices, unhealthy_devices=unhealthy_devices,
            status=status, last_error=last_error, tunnel=tunnel, reported_devices=reported_devices,
        ))

    async def add_run_events(self, events: Sequence[RunEvent]) -> None:
        db = self._db
        await self._enqueue(lambda: add_run_events(db, events))

    async def update_worker_status(
        self, worker_id: str, status: WorkerStatus, last_error: str | None = None
    ) -> WorkerRecord | None:
        db = self._db
        return await self._enqueue(
            lambda: update_worker_status(db, worker_id, status, last_error)
        )

    async def retire_worker(self, worker_id: str, status: WorkerStatus) -> None:
        db = self._db
        await self._enqueue(lambda: retire_worker(db, worker_id, status))

    async def touch_worker(self, worker_id: str) -> None:
        db = self._db
        await self._enqueue(lambda: touch_worker(db, worker_id))

    async def update_worker_removed_devices(self, worker_id: str, removed: str) -> None:
        db = self._db
        await self._enqueue(lambda: update_worker_removed_devices(db, worker_id, removed))

    async def settle_legacy_pool(self, worker_id: str, removed: str) -> None:
        db = self._db
        await self._enqueue(lambda: settle_legacy_pool(db, worker_id, removed))

    async def update_worker_health(self, worker_id: str, unhealthy_devices: str) -> None:
        db = self._db
        await self._enqueue(lambda: update_worker_health(db, worker_id, unhealthy_devices))

    async def add_complaint(self, *, kind: str, text: str, source: str, **context: str | None) -> int:
        db = self._db
        return await self._enqueue(lambda: add_complaint(db, kind=kind, text=text, source=source, **context))

    # ── Settings ──────────────────────────────────────────────────────────────

    async def set_setting(self, key: str, value: str) -> None:
        db = self._db
        await self._enqueue(lambda: set_setting(db, key, value))

    # ── Jobs ──────────────────────────────────────────────────────────────────

    async def insert_job(
        self,
        *,
        run_id: str,
        experiment_id: str,
        priority: int = 0,
        command: Sequence[str] | str,
        combo: dict[str, Any] | None = None,
        env: dict[str, str] | None = None,
        status: JobStatus = "pending",
        gpus_per_run: int = 1,
        nodes_per_run: int = 1,
        set_dist_env: bool = False,
        run_from: str | None = None,
        return_files: Sequence[str] | None = None,
        files: dict[str, str] | None = None,
        max_retries: int = 2,
        artifact_id: str | None = None,
        setup_command: str | list[str] | None = None,
    ) -> JobRecord:
        db = self._db
        return await self._enqueue(lambda: insert_job(
            db, run_id=run_id, experiment_id=experiment_id, priority=priority,
            command=command, combo=combo, env=env, status=status,
            gpus_per_run=gpus_per_run, nodes_per_run=nodes_per_run,
            set_dist_env=set_dist_env, run_from=run_from, return_files=return_files,
            files=files, max_retries=max_retries, artifact_id=artifact_id,
            setup_command=setup_command,
        ))

    async def insert_jobs_bulk(self, jobs: list[dict[str, Any]]) -> list[JobRecord]:
        db = self._db
        return await self._enqueue(lambda: insert_jobs_bulk(db, jobs))

    async def update_job_status(
        self,
        run_id: str,
        experiment_id: str,
        status: JobStatus,
        *,
        only_from: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> JobRecord | None:
        db = self._db
        return await self._enqueue(lambda: update_job_status(
            db, run_id, experiment_id, status, only_from=only_from, **kwargs))

    async def dispatch_job(
        self,
        run_id: str,
        experiment_id: str,
        worker_id: str,
        dispatched_gpu_ids: list[int] | None = None,
        *,
        nodes: list[tuple[int, str, list[int]]] | None = None,
        history: Callable[[JobRecord], RunEvent] | None = None,
    ) -> JobRecord | None:
        """Claim a pending job; with *nodes*, record a multi-node job's placement
        and with *history*, the run's "dispatched" entry, in the same commit."""
        db = self._db

        async def write() -> JobRecord | None:
            claimed = await dispatch_job(db, run_id, experiment_id, worker_id, dispatched_gpu_ids, commit=False)
            if claimed is not None:
                if nodes:
                    await insert_job_nodes(db, run_id, experiment_id, nodes, commit=False)
                if history is not None:
                    await add_run_events(db, [history(claimed)], commit=False)
            await db.commit()
            return claimed
        return await self._enqueue(write)

    async def mark_job_running(
        self, run_id: str, experiment_id: str
    ) -> JobRecord | None:
        db = self._db
        return await self._enqueue(lambda: mark_job_running(db, run_id, experiment_id))

    def mark_job_running_later(self, run_id: str, experiment_id: str) -> None:
        db = self._db
        self._later(f"the start of {experiment_id}/{run_id}", lambda: mark_job_running(db, run_id, experiment_id))

    async def finish_job(
        self,
        run_id: str,
        experiment_id: str,
        *,
        success: bool,
        exit_code: int,
        elapsed: float,
        status: JobStatus | None = None,
        reason: str | None = None,
        history: Callable[[JobRecord | None], RunEvent] | None = None,
    ) -> JobRecord | None:
        """Finish a job; with *history*, add its "finished" entry in the same commit."""
        db = self._db

        async def write() -> JobRecord | None:
            job = await finish_job(
                db, run_id, experiment_id, success=success, exit_code=exit_code, elapsed=elapsed,
                status=status, reason=reason, commit=False)
            if history is not None:
                await add_run_events(db, [history(job)], commit=False)
            await db.commit()
            return job
        return await self._enqueue(write)

    async def put_run_outputs(
        self, job_key: int, attempt: int, node: int, manifest: str, *, final: bool, size: int,
        run_id: str, experiment_id: str, nodes: int, status_if_final: str, reason: str | None,
    ) -> str | None:
        db = self._db
        return await self._enqueue(lambda: put_run_outputs(
            db, job_key, attempt, node, manifest, final=final, size=size, run_id=run_id,
            experiment_id=experiment_id, nodes=nodes, status_if_final=status_if_final, reason=reason))

    async def set_outputs_status(
        self, run_id: str, experiment_id: str, attempt: int, status: str, reason: str | None,
    ) -> bool:
        db = self._db
        return await self._enqueue(lambda: set_outputs_status(db, run_id, experiment_id, attempt, status, reason))

    async def fail_pending_outputs_of_worker(self, worker_id: str, reason: str) -> int:
        db = self._db
        return await self._enqueue(lambda: fail_pending_outputs_of_worker(db, worker_id, reason))

    async def apply_result_rules(
        self, experiment_id: str, run_id: str, success: bool,
    ) -> list[str]:
        db = self._db
        return await self._enqueue(lambda: apply_result_rules(db, experiment_id, run_id, success))

    async def update_job_priority(
        self, run_id: str, experiment_id: str, priority: float
    ) -> JobRecord | None:
        db = self._db
        return await self._enqueue(lambda: update_job_priority(db, run_id, experiment_id, priority))

    async def update_job_label(
        self, run_id: str, experiment_id: str, label: str | None
    ) -> JobRecord | None:
        db = self._db
        return await self._enqueue(lambda: update_job_label(db, run_id, experiment_id, label))

    async def cancel_jobs(
        self, keys: Sequence[tuple[str, str]], *, source: str = "manager", why: str | None = None,
    ) -> list[JobRecord]:
        db = self._db
        return await self._enqueue(lambda: cancel_jobs(db, keys, source=source, why=why))

    async def end_jobs(
        self, keys: Sequence[tuple[str, str]], status: JobStatus, reason: str,
    ) -> list[JobRecord]:
        db = self._db
        return await self._enqueue(lambda: end_jobs(db, keys, status, reason))

    async def set_job_reason(self, run_id: str, experiment_id: str, reason: str | None) -> None:
        db = self._db
        await self._enqueue(lambda: set_job_reason(db, run_id, experiment_id, reason))

    async def update_experiment_controls(self, experiment_id: str, controls: dict[str, Any]) -> None:
        db = self._db
        await self._enqueue(lambda: update_experiment_controls(db, experiment_id, controls))

    async def requeue_jobs(
        self, keys: Sequence[tuple[str, str]], *, spend_retry: bool
    ) -> tuple[list[JobRecord], list[JobRecord]]:
        db = self._db
        return await self._enqueue(lambda: requeue_jobs(db, keys, spend_retry=spend_retry))

    async def retry_job(self, run_id: str, experiment_id: str) -> JobRecord | None:
        db = self._db
        return await self._enqueue(lambda: retry_job(db, run_id, experiment_id))

    async def insert_job_nodes(
        self, run_id: str, experiment_id: str,
        placements: list[tuple[int, str, list[int]]],
    ) -> None:
        db = self._db
        await self._enqueue(lambda: insert_job_nodes(db, run_id, experiment_id, placements))

    async def mark_job_node_result(
        self, run_id: str, experiment_id: str, worker_id: str,
        success: bool, elapsed: float,
    ) -> None:
        db = self._db
        await self._enqueue(lambda: mark_job_node_result(
            db, run_id, experiment_id, worker_id, success, elapsed))

    async def register_artifact(
        self,
        *,
        artifact_id: str,
        size_bytes: int | None = None,
    ) -> ArtifactRecord:
        db = self._db
        return await self._enqueue(lambda: register_artifact(db, artifact_id=artifact_id, size_bytes=size_bytes))

    async def register_snapshot(self, *, artifact_id: str, manifest: str, size_bytes: int) -> None:
        db = self._db
        await self._enqueue(lambda: register_snapshot(
            db, artifact_id=artifact_id, manifest=manifest, size_bytes=size_bytes))


    # ── Metrics and logs ──────────────────────────────────────────────────────

    def insert_metric_later(self, job_key: int, attempt: int, step: int, data: dict[str, Any]) -> None:
        self._stream_row("metric", _metric_row(job_key, attempt, step, data))

    def _stream_row(self, kind: str, params: tuple[Any, ...]) -> None:
        """Queue a metric or log row.  Rows queued while the writer is busy go out
        together, in one transaction, at the place in the queue of the first of
        them: a commit per row could not keep up with runs that log many steps."""
        if self._stream is None:
            self._stream = []
            self._later("a run's log and metrics", self._write_stream)
        self._stream.append((kind, params))

    async def _write_stream(self) -> None:
        rows, self._stream = self._stream or [], None
        await write_stream_rows(self._db, rows)

    async def pack_metrics(
        self, job_key: int, attempt: int, extra: Sequence[tuple[int, str]] = (),
    ) -> None:
        db = self._db
        await self._enqueue(lambda: pack_metrics(db, job_key, attempt, extra))

    def insert_log_later(self, job_key: int, attempt: int, seq: int, data: str) -> None:
        self._stream_row("log", (job_key, attempt, seq, _pack_log(data)))

    async def release_free_pages(self) -> None:
        """Background writes, one batch at a time: each runs only when no other
        write is waiting."""
        db = self._db
        while await self._enqueue(lambda: release_free_pages(db), background=True):
            pass

    async def replace_log_rows(
        self, job_key: int, attempt: int, count: int, last_seq: int, data: str | bytes,
    ) -> bool:
        """Background write: it runs only when no other write is waiting."""
        db = self._db
        return await self._enqueue(
            lambda: replace_log_rows(db, job_key, attempt, count, last_seq, data),
            background=True)

    # ── Capture (session traces) ─────────────────────────────────────────

    async def store_capture_batch(
        self, meta: dict[str, Any], events: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], int]:
        """Upsert a session's header and append *events*, in one transaction."""
        db = self._db
        return await self._enqueue(lambda: store_capture_batch(db, meta, events), background=True)

    async def delete_capture_session(self, session_id: str) -> bool:
        db = self._db
        return await self._enqueue(lambda: delete_capture_session(db, session_id))

    async def unlink_capture(self, session_id: str, experiment_id: str) -> bool:
        db = self._db
        return await self._enqueue(lambda: unlink_capture(db, session_id, experiment_id))


# ===============================================================================
# Session capture (traces)
# ===============================================================================
#
# A coding-agent session, normalized, uploaded in batches by the capture
# watcher on the machine the agents run on (see ``_capture.py``).  Events are
# append-only and addressed by (session_id, seq), so a retried upload is a
# no-op rather than a duplicate.  FTS keeps the text searchable.

# A trace's id is the agent's own native session id (a UUID for both pi and
# Claude Code), which is why it needs no agent prefix: the agent column says
# what wrote it.
CAPTURE_ID_RE = re.compile(r"[A-Za-z0-9_.:\-]{1,200}")
CAPTURE_STATES = ("active", "closed", "imported")

# Events a session keeps.  A far larger bound would not be a transcript any
# more; events past it are dropped (the header still updates), so the
# watcher does not retry them forever.
_MAX_EVENTS_PER_SESSION = 100_000
_MAX_EVENT_JSON_BYTES = 64 * 1024


def validate_capture_id(session_id: Any) -> str:
    """Return *session_id* unchanged if it is path- and URL-safe."""
    if not isinstance(session_id, str) or not CAPTURE_ID_RE.fullmatch(session_id):
        raise ValueError("session_id must be 1-200 chars of [A-Za-z0-9_.:-]")
    return session_id


def _capture_fts_text(events: Sequence[dict[str, Any]]) -> str:
    """The searchable text of a batch of events: their text and tool names."""
    parts = []
    for event in events:
        if isinstance(event.get("text"), str) and event["text"]:
            parts.append(event["text"])
        if isinstance(event.get("name"), str) and event["name"]:
            parts.append(event["name"])
    return "\n".join(parts)


async def _upsert_capture_session(db: aiosqlite.Connection, meta: dict[str, Any]) -> None:
    """Create or update one session's header.  The caller commits.

    Blank fields keep what is stored.  The live watcher's state wins: an
    import never replaces it, and a live upload replaces 'imported'.  A closed
    session goes back to active when the watcher sees it resume.  The start is
    the earliest one either side reported.
    """
    session_id = validate_capture_id(meta.get("session_id"))
    state = meta.get("state")
    if state not in CAPTURE_STATES:
        state = "active"
    await db.execute(
        """INSERT INTO capture_sessions (session_id, agent, host, user, cwd, title, model,
                                            started_at, last_seen_at, state)
           VALUES (:session_id, :agent, :host, :user, :cwd, :title, :model,
                   :started_at, :last_seen_at, :state)
           ON CONFLICT(session_id) DO UPDATE SET
               agent=CASE WHEN excluded.agent != 'unknown' THEN excluded.agent ELSE capture_sessions.agent END,
               host=CASE WHEN excluded.host != '' THEN excluded.host ELSE capture_sessions.host END,
               user=CASE WHEN excluded.user != '' THEN excluded.user ELSE capture_sessions.user END,
               cwd=CASE WHEN excluded.cwd != '' THEN excluded.cwd ELSE capture_sessions.cwd END,
               title=CASE WHEN excluded.title != '' THEN excluded.title ELSE capture_sessions.title END,
               model=CASE WHEN excluded.model != '' THEN excluded.model ELSE capture_sessions.model END,
               started_at=CASE WHEN excluded.started_at = 0 THEN capture_sessions.started_at
                               WHEN capture_sessions.started_at = 0 THEN excluded.started_at
                               ELSE MIN(excluded.started_at, capture_sessions.started_at) END,
               last_seen_at=MAX(excluded.last_seen_at, capture_sessions.last_seen_at),
               state=CASE WHEN excluded.state = 'imported'
                          THEN capture_sessions.state ELSE excluded.state END""",
        {
            "session_id": session_id,
            "agent": str(meta.get("agent") or "unknown"),
            **{k: str(meta.get(k) or "") for k in ("host", "user", "cwd", "title", "model")},
            "started_at": float(meta.get("started_at") or 0.0),
            "last_seen_at": float(meta.get("last_seen_at") or 0.0),
            "state": state,
        },
    )


def _capped_event_json(event: dict[str, Any]) -> str:
    """One event as JSON of at most _MAX_EVENT_JSON_BYTES, still valid JSON.

    A long event (a big thinking block, say) keeps the start of its text and
    says it was cut.  Cutting the JSON itself would leave a row nothing can
    parse.
    """
    def dump(obj: dict[str, Any]) -> str:
        return json.dumps(obj, separators=(",", ":"))
    data = dump(event)
    if len(data.encode()) <= _MAX_EVENT_JSON_BYTES:
        return data
    text = event.get("text")
    if isinstance(text, str):
        # The longest start of the text that fits, measured on the JSON itself:
        # escaping makes one character cost from 1 to 12 bytes.
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if len(dump({**event, "text": text[:mid], "truncated": True})) <= _MAX_EVENT_JSON_BYTES:
                lo = mid
            else:
                hi = mid - 1
        data = dump({**event, "text": text[:lo], "truncated": True})
        if lo and len(data.encode()) <= _MAX_EVENT_JSON_BYTES:
            return data
    # Nothing to shorten (or still too big): keep the bare shape of the event.
    bare = {k: event[k] for k in ("seq", "ts", "kind", "name", "tool_id", "ok") if k in event}
    return json.dumps({**bare, "truncated": True}, separators=(",", ":"))


async def _drop_events_held_elsewhere(
    db: aiosqlite.Connection, session_id: str, events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """*events* without those a trace already stores, by their ``src``.

    When Claude Code continues a session, the new transcript starts with a
    copy of the old one's history.  Those events stay in the old trace, and
    this one records that it ``continues`` it.  An event this trace already
    has (its transcript was truncated or replaced and read again, under new
    seqs) is dropped too.  The caller commits, and claims the srcs of what it
    stores with ``_claim_srcs``.
    """
    srcs = [e["src"] for e in events if isinstance(e.get("src"), str)]
    owners: dict[str, str] = {}
    for i in range(0, len(srcs), 500):
        chunk = srcs[i:i + 500]
        owners.update({r[0]: r[1] for r in await _exec_all(
            db, f"SELECT src, session_id FROM capture_src WHERE src IN ({_marks(chunk)})", tuple(chunk))})
    elsewhere = [o for e in events if (o := owners.get(e.get("src") or "")) and o != session_id]
    if elsewhere:
        await db.execute("UPDATE capture_sessions SET continues = ? WHERE session_id = ? AND continues = ''",
                         (max(set(elsewhere), key=elsewhere.count), session_id))
    return [e for e in events if (e.get("src") or "") not in owners]


async def _claim_srcs(db: aiosqlite.Connection, session_id: str, events: list[dict[str, Any]]) -> None:
    claim = [(e["src"], session_id) for e in events if isinstance(e.get("src"), str)]
    if claim:
        await db.executemany("INSERT OR IGNORE INTO capture_src (src, session_id) VALUES (?, ?)", claim)


async def _insert_capture_events(
    db: aiosqlite.Connection, session_id: str, events: list[dict[str, Any]],
) -> int:
    """Append *events* to *session_id*.  Returns how many were stored.  The caller commits.

    Idempotent: a seq the session already has is ignored.  Each batch adds
    one FTS row holding only the events it stored.
    """
    by_seq: dict[int, dict[str, Any]] = {}
    for event in events:
        if isinstance(event, dict) and isinstance(event.get("seq"), int) \
                and not isinstance(event["seq"], bool):
            by_seq.setdefault(event["seq"], event)
    if not by_seq:
        return 0
    seqs = sorted(by_seq)
    have = {int(r[0]) for r in await _exec_all(
        db, "SELECT seq FROM capture_events WHERE session_id = ? AND seq BETWEEN ? AND ?",
        (session_id, seqs[0], seqs[-1]))}
    new = [by_seq[q] for q in seqs if q not in have]
    new = await _drop_events_held_elsewhere(db, session_id, new)
    if not new:
        return 0
    count = await _exec_one(db, "SELECT event_count FROM capture_sessions WHERE session_id = ?",
                            (session_id,))
    room = _MAX_EVENTS_PER_SESSION - (int(count[0]) if count is not None else 0)
    new = new[:max(0, room)]
    if not new:
        return 0
    await db.executemany(
        "INSERT OR IGNORE INTO capture_events (session_id, seq, data) VALUES (?, ?, ?)",
        [(session_id, e["seq"], _capped_event_json(e)) for e in new])
    await _claim_srcs(db, session_id, new)
    text = _capture_fts_text(new)
    if text and HAS_FTS5:
        await db.execute("INSERT INTO capture_fts (session_id, text) VALUES (?, ?)", (session_id, text))
    await db.execute("UPDATE capture_sessions SET event_count = event_count + ? WHERE session_id = ?",
                     (len(new), session_id))
    return len(new)


async def store_capture_batch(
    db: aiosqlite.Connection, meta: dict[str, Any], events: list[dict[str, Any]],
) -> tuple[dict[str, Any], int]:
    """One upload: the session's header and its new events, committed together.

    Returns (stored session row, events stored).
    """
    session_id = validate_capture_id(meta.get("session_id"))
    try:
        await _upsert_capture_session(db, meta)
        stored = await _insert_capture_events(db, session_id, events)
        await db.commit()
    except BaseException:
        await db.rollback()
        raise
    return await get_capture_session(db, session_id) or {}, stored


async def delete_capture_session(db: aiosqlite.Connection, session_id: str) -> bool:
    validate_capture_id(session_id)
    if HAS_FTS5:  # events go with the session (ON DELETE CASCADE); FTS is virtual
        await db.execute("DELETE FROM capture_fts WHERE session_id = ?", (session_id,))
    await db.execute("DELETE FROM capture_links WHERE session_id = ?", (session_id,))
    await db.execute("DELETE FROM capture_src WHERE session_id = ?", (session_id,))
    await db.execute("UPDATE capture_sessions SET continues = '' WHERE continues = ?", (session_id,))
    cursor = await db.execute("DELETE FROM capture_sessions WHERE session_id = ?", (session_id,))
    await db.commit()
    return cursor.rowcount > 0


async def unlink_capture(db: aiosqlite.Connection, session_id: str, experiment_id: str) -> bool:
    validate_capture_id(session_id)
    cursor = await db.execute(
        "DELETE FROM capture_links WHERE session_id = ? AND experiment_id = ?",
        (session_id, experiment_id))
    await db.commit()
    return cursor.rowcount > 0


async def get_capture_session(db: aiosqlite.Connection, session_id: str) -> dict[str, Any] | None:
    row = await _exec_one(db, "SELECT * FROM capture_sessions WHERE session_id = ?", (session_id,))
    return dict(row) if row else None


# A note may name a trace by the start of its id, like a short git hash.
CAPTURE_PREFIX_MIN = 6


async def find_capture_session(
    db: aiosqlite.Connection, ref: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """The trace *ref* names: its exact id, or else a unique prefix of one.

    Returns (session, error); error is "no such trace" or says the prefix is
    ambiguous or too short.
    """
    exact = await get_capture_session(db, ref)
    if exact is not None:
        return exact, None
    if len(ref) < CAPTURE_PREFIX_MIN:
        return None, "no such trace"
    rows = await _exec_all(
        # A range on the primary key: the ids that start with *ref*.
        db, "SELECT * FROM capture_sessions WHERE session_id >= ? AND session_id < ? LIMIT 2",
        (ref, ref + "\U0010ffff"))
    if not rows:
        return None, "no such trace"
    if len(rows) > 1:
        return None, f"{ref} is the start of more than one trace id; write more of it"
    return dict(rows[0]), None


# How many sessions one page may ask for.  The sidebar pages through them, so
# this only bounds a single request.
_MAX_SESSION_LIST = 1000

# Search snippets mark their matches with characters no transcript contains, so
# the page can highlight them without trusting the text as HTML.
SEARCH_MARK_START = "\x01"
SEARCH_MARK_END = "\x02"


async def _attach_experiment_links(
    db: aiosqlite.Connection, sessions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Add each session's linked experiment ids, in one query."""
    ids = list(dict.fromkeys(s["session_id"] for s in sessions))
    links: dict[str, list[str]] = {i: [] for i in ids}
    if ids:
        link_rows = await _exec_all(
            db, f"SELECT session_id, experiment_id FROM capture_links WHERE session_id IN ({_marks(ids)})",
            tuple(ids))
        for lid, eid in link_rows:
            links[str(lid)].append(str(eid))
    for s in sessions:
        s["experiments"] = links[s["session_id"]]
    return sessions


async def list_capture_sessions(
    db: aiosqlite.Connection, *, agent: str | None = None, state: str | None = None,
    q: str | None = None, experiment_id: str | None = None, limit: int = 50,
) -> list[dict[str, Any]]:
    """Sessions, newest activity first, each with its linked experiment ids."""
    where: list[str] = ["1=1"]
    params: list[Any] = []
    if agent:
        where.append("agent = ?")
        params.append(agent)
    if state and state != "all":
        where.append("state = ?")
        params.append(state)
    if q and HAS_FTS5:
        where.append("session_id IN (SELECT session_id FROM capture_fts WHERE capture_fts MATCH ?)")
        params.append(_fts_query(q))
    elif q:  # no FTS5: titles and working directories only
        where.append("(title LIKE ? ESCAPE '\\' OR cwd LIKE ? ESCAPE '\\')")
        params += [_like_pattern(q)] * 2
    if experiment_id:
        where.append("session_id IN (SELECT session_id FROM capture_links WHERE experiment_id = ?)")
        params.append(experiment_id)
    params.append(min(max(limit, 1), _MAX_SESSION_LIST))
    rows = await _exec_all(
        db, f"SELECT * FROM capture_sessions WHERE {' AND '.join(where)} "
            "ORDER BY last_seen_at DESC LIMIT ?", tuple(params))
    return await _attach_experiment_links(db, [dict(r) for r in rows])


def _fts_query(q: str) -> str:
    """*q* as an FTS5 MATCH query: terms ANDed, quotes kept as one term."""
    terms = [f'"{t.replace(chr(34), chr(34) * 2)}"' for t in q.split() if t]
    return " AND ".join(terms) if terms else '""'


def _like_pattern(q: str) -> str:
    """*q* as a LIKE pattern: its own `%` and `_` are literal."""
    escaped = q.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


async def search_capture(
    db: aiosqlite.Connection, q: str, *, limit: int = 20,
) -> list[dict[str, Any]]:
    """Sessions matching *q* in their events, title or working directory.

    A snippet of the best-matching event text comes with each result, its matches
    wrapped in ``SEARCH_MARK_START``/``SEARCH_MARK_END``.
    """
    limit = min(max(limit, 1), 100)
    # A session has one FTS row per uploaded batch: keep its best-ranked one.
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    rows = await _exec_all(
        db, "SELECT s.*, snippet(capture_fts, 1, ?, ?, ' … ', 12) AS snippet "
            "FROM capture_fts JOIN capture_sessions s ON s.session_id = capture_fts.session_id "
            "WHERE capture_fts MATCH ? ORDER BY rank LIMIT ?",
        (SEARCH_MARK_START, SEARCH_MARK_END, _fts_query(q), limit * 10)) if HAS_FTS5 else []
    for row in rows:
        if row["session_id"] not in seen:
            seen.add(row["session_id"])
            found.append(dict(row))
    # Titles and working directories are not in the FTS index; match them too,
    # so "which session was in that repo" finds the trace.
    like = _like_pattern(q)
    extra = await _exec_all(
        db, "SELECT * FROM capture_sessions WHERE (title LIKE ? ESCAPE '\\' "
            "OR cwd LIKE ? ESCAPE '\\') ORDER BY last_seen_at DESC LIMIT ?",
        (like, like, limit))
    for row in extra:
        session = dict(row)
        if session["session_id"] in seen:
            continue
        session["snippet"] = session.get("title") or session.get("cwd") or ""
        found.append(session)
    found = found[:limit]
    return await _attach_experiment_links(db, found)


async def capture_counts(db: aiosqlite.Connection) -> dict[str, Any]:
    """Trace totals for the dashboard: all sessions, and per experiment."""
    total = await _exec_one(db, "SELECT COUNT(*) FROM capture_sessions")
    rows = await _exec_all(
        db, "SELECT experiment_id, COUNT(*) FROM capture_links "
            "JOIN capture_sessions USING (session_id) GROUP BY experiment_id")
    return {
        "sessions": int(total[0]) if total else 0,
        "experiments": {str(eid): int(n) for eid, n in rows},
    }


async def get_capture_events(
    db: aiosqlite.Connection, session_id: str, *, from_seq: int = 0, limit: int = 500,
    kinds: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Events from *from_seq* on: the first seq asked for is included.  With
    *kinds*, only events of those kinds."""
    validate_capture_id(session_id)
    where = f" AND json_extract(data, '$.kind') IN ({_marks(kinds)})" if kinds else ""
    rows = await _exec_all(
        db, f"SELECT data FROM capture_events WHERE session_id = ? AND seq >= ?{where} "
            "ORDER BY seq LIMIT ?", (session_id, from_seq, *kinds, min(max(limit, 1), 2000)))
    return [json.loads(r[0]) for r in rows]


async def get_capture_events_at(
    db: aiosqlite.Connection, wanted: Sequence[tuple[str, int]],
) -> dict[tuple[str, int], dict[str, Any]]:
    """The events at each (session_id, seq) in *wanted*, in one query."""
    if not wanted:
        return {}
    # One JSON parameter, as in _keys_clause: an OR term per pair overflows
    # SQLite's expression depth limit past about a thousand pairs.
    rows = await _exec_all(
        db,
        "SELECT session_id, seq, data FROM capture_events WHERE (session_id, seq) IN ("
        "SELECT json_extract(value, '$[0]'), json_extract(value, '$[1]') FROM json_each(?))",
        (json.dumps([[str(sid), int(seq)] for sid, seq in wanted]),))
    return {(str(r[0]), int(r[1])): json.loads(r[2]) for r in rows}


async def get_capture_tool_results(
    db: aiosqlite.Connection, session_id: str, tool_ids: Sequence[str], *, after_seq: int = 0,
) -> list[dict[str, Any]]:
    """The results of the tool calls *tool_ids* in a session that come after *after_seq*."""
    validate_capture_id(session_id)
    ids = list(dict.fromkeys(tool_ids))[:500]
    if not ids:
        return []
    rows = await _exec_all(
        db, "SELECT data FROM capture_events WHERE session_id = ? AND seq > ? "
            "AND json_extract(data, '$.kind') = 'tool_result' "
            f"AND json_extract(data, '$.tool_id') IN ({_marks(ids)}) ORDER BY seq LIMIT ?",
        (session_id, after_seq, *ids, len(ids)))
    return [json.loads(r[0]) for r in rows]


async def capture_transcript_lines(db: aiosqlite.Connection, session_id: str) -> list[str]:
    """Every stored event of a session, as the compact JSON it is stored in."""
    validate_capture_id(session_id)
    rows = await _exec_all(
        db, "SELECT data FROM capture_events WHERE session_id = ? ORDER BY seq", (session_id,))
    return [str(r[0]) for r in rows]
