"""HTTP REST API and WebSocket event stream for mlsweep manager.

Provides:
  - REST endpoints for campaigns, experiments, jobs, workers, artifacts
  - WebSocket event stream at ``/ws/experiments/{id}``
  - Static file serving for a web dashboard

All endpoints accept authentication via ``?token=...`` query parameter or
``Authorization: Bearer <token>`` header.  The token is the manager token
stored in ``manager.token``.  Requests that change anything, and refused
logins, are recorded in ``audit.log`` (see ``audit_middleware``).

Any endpoint also accepts ``?campaign=NAME``.  Listings return only that
campaign's experiments and jobs, a new experiment is created in it, and a
request naming an experiment from another campaign is refused with 404 (see
``campaign_middleware``).  Without the parameter nothing is restricted.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import dataclasses
import hashlib
import hmac
import importlib.metadata
import io
import ipaddress
import itertools
import json
import weakref
import logging
import logging.handlers
import math
import mimetypes
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import zipfile
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, AsyncContextManager, Awaitable, Callable, Iterable, Sequence, TypeGuard

import aiosqlite
from aiohttp import WSCloseCode, WSMsgType, web

from mlsweep._export import (
    ExportRun,
    ExportScope,
    WandbExport,
    experiment_labels,
    tfevents_for_run,
    tfevents_name,
    upload_wandb_run,
    WandbSource,
    wandb_mode,
)
from mlsweep._file_kinds import sniff_kind
from mlsweep._inspect_model import InspectError, inspect_file
from mlsweep._manager_db import (
    ACTIVE_JOB_STATUSES,
    FINISHED_JOB_STATUSES,
    JOB_STATUSES,
    COMPLAINT_KINDS,
    JobRecord,
    RunEvent,
    list_complaints,
    list_run_events,
    WorkerRecord,
    WorkerStatus,
    count_pending_jobs,
    experiment_summary,
    find_orphans,
    get_artifact,
    get_experiment,
    get_job,
    job_statuses,
    get_logs_for_run,
    get_logs_with_seq_for_run,
    get_metrics_for_run,
    get_worker,
    list_campaigns,
    list_experiments_with_counts,
    list_jobs_by_experiment,
    list_jobs_by_run_id,
    snapshot_file_counts,
    list_jobs_by_status,
    list_jobs_since,
    list_pending_jobs,
    list_workers,
)
from mlsweep._manager_optimizer import (
    advance_optimizer_locked,
    check_submitted_spec,
    cleared_for_running,
    read_progress,
    status_view,
)
from mlsweep._manager_state import PLACEMENTS, STREAM_OVERFLOW, InFlightRun, ManagerState, Pin, RunKey
from mlsweep._manager_fleet import UpdateRefused, request_update, update_all
from mlsweep._manager_workers import (
    move_runs_locked,
    _check_experiments_complete_locked,
    _detach_locked,
    cancel_runs_locked,
    connect_single_worker,
    declare_worker_dead,
    requeue_runs_locked,
    worker_outdated,
    validate_worker_host,
    worker_id_for,
)
from mlsweep._sweep import CONTROL_KEYS, build_controls, spec_singular_dims, validate_controls
from mlsweep._shared import (
    _dir_size,
    _resolve_safe_subpath,
    mlsweep_dir_id,
    validate_artifact_id,
    validate_campaign,
    validate_experiment_dir,
    validate_run_id,
)

logger = logging.getLogger(__name__)

_VERSION = importlib.metadata.version("mlsweep")

# aiohttp warns when application config uses plain strings; AppKey also gives
# each lookup a type instead of Any.
DB_KEY: web.AppKey[aiosqlite.Connection] = web.AppKey("mlsweep_db", aiosqlite.Connection)
WANDB_KEY: web.AppKey[WandbSource] = web.AppKey("mlsweep_wandb", WandbSource)
STATE_KEY: web.AppKey[ManagerState] = web.AppKey("mlsweep_state", ManagerState)
TOKEN_KEY: web.AppKey[str] = web.AppKey("mlsweep_token", str)
DIR_KEY: web.AppKey[Path] = web.AppKey("mlsweep_dir", Path)
# Open event-stream WebSockets, closed when the manager stops (see _close_sockets).
SOCKETS_KEY: web.AppKey["weakref.WeakSet[Any]"] = web.AppKey("mlsweep_sockets")
EXPORTS_KEY: web.AppKey[dict[str, WandbExport]] = web.AppKey("mlsweep_exports")
EXPORT_TASKS_KEY: web.AppKey[set[asyncio.Task[Any]]] = web.AppKey("mlsweep_export_tasks")
EXPORT_MAX_KEY: web.AppKey[int] = web.AppKey("mlsweep_export_max_bytes", int)
THROTTLE_KEY: web.AppKey["_AuthThrottle"] = web.AppKey("mlsweep_auth_throttle", object)  # type: ignore[arg-type]

_MAX_JSON_BODY_BYTES = 128 * 1024 * 1024
_MAX_ARTIFACT_BYTES = 512 * 1024 * 1024
# Provenance recorded with a code submission (diff, sweep source and so on).
_MAX_CODE_META_BYTES = 4 * 1024 * 1024
_MAX_WS_MESSAGE_BYTES = 1024 * 1024
# Zip exports build a temp file first; more than this at once wait their turn.
_ZIP_SLOTS = asyncio.Semaphore(4)
# Largest zip export, in GB, unless MLSWEEP_EXPORT_MAX_GB says otherwise.
_DEFAULT_EXPORT_MAX_GB = 20.0

_audit = logging.getLogger("mlsweep.audit")

# ===============================================================================
# JSON helpers
# ===============================================================================


def _json_dumps(obj: Any) -> str:
    """JSON-serialise an object, handling dataclasses and datetimes."""

    def _default(o: Any) -> Any:
        if dataclasses.is_dataclass(o) and not isinstance(o, type):
            return dataclasses.asdict(o)
        if isinstance(o, datetime):
            return o.isoformat()
        raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")

    try:
        return json.dumps(obj, default=_default, allow_nan=False)
    except ValueError:
        # A metric logged as NaN or inf.  Bare NaN is not JSON, and the
        # browser's JSON.parse would drop the whole event or row over it.
        return json.dumps(_finite(obj), default=_default, allow_nan=False)


def _finite(obj: Any) -> Any:
    """*obj* with NaN and infinite floats replaced by None."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _finite(dataclasses.asdict(obj))
    return obj


def _json_response(data: Any, *, status: int = 200) -> web.Response:
    """Return a JSON ``Response`` with the given *data* and *status*."""
    return web.Response(
        text=_json_dumps(data),
        content_type="application/json",
        status=status,
    )


def _error_response(message: str, *, status: int = 400) -> web.Response:
    """Return a JSON error ``Response``."""
    return _json_response({"error": message}, status=status)


def _internal_error(exc: Exception) -> web.Response:
    """A 500 that keeps the details (paths, SQL) in the manager's log."""
    logger.error("request failed: %s", exc, exc_info=exc)
    return _error_response("internal error; see the manager's log", status=500)


def _not_found(entity: str) -> web.Response:
    """Return a 404 JSON error."""
    return _error_response(f"{entity} not found", status=404)


def _schedule_cleanup(path: str, *, delay: float = 300) -> None:
    """Unlink *path* after *delay* seconds (best-effort, non-blocking).

    Intended for temporary zip files served via ``FileResponse``.
    """

    def _do() -> None:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        except OSError:
            logger.warning("Failed to unlink temp zip: %s", path)

    asyncio.get_event_loop().call_later(delay, _do)


# Default seconds without log/metric progress before a running job is "stalled".
# Clients may pass their own threshold (``mlsweep wait --stalled-after``); this
# is what the REST API reports in the job/summary ``stalled`` fields.
MANAGER_STALL_THRESHOLD_SECONDS = 900.0


def _stall_seconds(run: InFlightRun, now: float) -> float:
    """Seconds since *run* last made progress (0.0 when unknown)."""
    if run.last_progress <= 0.0:
        return 0.0
    return max(0.0, now - run.last_progress)


def _run_dir(mlsweep_dir: Path, experiment_id: str, run_id: str) -> Path:
    """A run's directory under *mlsweep_dir*; ValueError for an ID that could leave it."""
    validate_run_id(run_id)
    return Path(_resolve_safe_subpath(mlsweep_dir / "experiments", f"{experiment_id}/{run_id}"))


def _run_dir_exists(mlsweep_dir: Path, experiment_id: str, run_id: str) -> bool:
    """Whether *run_id* has files in *experiment_id*, treating an unsafe ID as having none."""
    try:
        return _run_dir(mlsweep_dir, experiment_id, run_id).exists()
    except ValueError:
        return False


def _quarantine_run_dirs(mlsweep_dir: Path, experiment_id: str, run_ids: list[str]) -> list[Path]:
    """Rename purged run directories aside so a same-ID resubmission can reuse the path.

    The rename happens while the purge holds ``state.lock``.  A new run can be
    inserted concurrently (job insertion does not take that lock), but it
    cannot be dispatched until the lock is released, so it cannot have files at
    the old path yet.  Deleting the quarantined copies afterwards is safe.
    """
    moved: list[Path] = []
    stamp = f"{os.getpid()}-{time.time_ns()}"
    for rid in run_ids:
        try:
            d = _run_dir(mlsweep_dir, experiment_id, rid)
        except ValueError:  # an old row with a bad ID: its row is gone, leave the disk alone
            continue
        if not d.is_dir():
            continue
        try:
            q = d.with_name(f"{d.name}.purging-{stamp}")
            d.rename(q)
        except OSError:
            continue
        moved.append(q)
    return moved


def _experiment_runs(state: ManagerState, experiment_id: str) -> list[Any]:
    """In-memory runs belonging to *experiment_id*."""
    return [r for r in state.runs.values() if r.experiment_id == experiment_id]


class _ExportTooLarge(Exception):
    """A zip export grew past the manager's export size cap."""


class _CappedFile(io.FileIO):
    """A file that refuses writes that would make it larger than *cap* bytes."""

    def __init__(self, path: str, cap: int) -> None:
        super().__init__(path, "w+b")
        self._cap = cap
        # Set once a write is refused.  zipfile can turn the exception into
        # another one while it closes, so the caller checks this flag too.
        self.over = False

    def write(self, b: Any) -> int:
        if self.over or self.tell() + len(memoryview(b)) > self._cap:
            self.over = True
            raise _ExportTooLarge
        return super().write(b)


def _export_tmp_dir(mlsweep_dir: Path) -> Path:
    """``<mlsweep_dir>/tmp``, where zip exports are built (0700, created on demand)."""
    d = mlsweep_dir / "tmp"
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    return d


def _sweep_export_tmp(mlsweep_dir: Path, *, min_age: float = 3600.0, now: float | None = None) -> int:
    """Remove export zips left in ``<mlsweep_dir>/tmp`` by an earlier manager.

    Only files older than *min_age* seconds go, so a download another manager
    on the same directory is serving right now is left alone.
    """
    d = mlsweep_dir / "tmp"
    now = time.time() if now is None else now
    removed = 0
    try:
        entries = list(d.glob("export-*.zip"))
    except OSError:
        return 0
    for p in entries:
        try:
            if now - p.lstat().st_mtime >= min_age:
                p.unlink()
                removed += 1
        except OSError:
            pass
    return removed


def _export_max_bytes_default() -> int:
    """The export size cap from ``MLSWEEP_EXPORT_MAX_GB``, 20 GB when unset or invalid."""
    try:
        gb = float(os.environ.get("MLSWEEP_EXPORT_MAX_GB", "") or _DEFAULT_EXPORT_MAX_GB)
    except ValueError:
        gb = _DEFAULT_EXPORT_MAX_GB
    if not math.isfinite(gb) or gb <= 0:
        gb = _DEFAULT_EXPORT_MAX_GB
    return int(gb * 1e9)


async def _serve_temp_zip(
    request: web.Request, fill: Callable[[Any], Awaitable[Any]], dl_name: str,
) -> web.StreamResponse:
    """Build a zip in ``<mlsweep_dir>/tmp``, let *fill* write it, then serve it.

    *fill* gets a writable file object to open with ``zipfile.ZipFile``.  A
    zip that would grow past the export cap is dropped and answered with 413.
    """
    mlsweep_dir: Path = request.config_dict[DIR_KEY]
    cap: int = request.config_dict[EXPORT_MAX_KEY]
    fd, tmp_path = tempfile.mkstemp(suffix=".zip", prefix="export-", dir=_export_tmp_dir(mlsweep_dir))
    os.close(fd)
    out: _CappedFile | None = None
    try:
        async with _ZIP_SLOTS:
            with _CappedFile(tmp_path, cap) as out:
                await fill(out)
    except Exception:
        os.unlink(tmp_path)
        if out is None or not out.over:
            raise
        return _error_response(
            f"export is larger than the manager's {cap / 1e9:g} GB limit (MLSWEEP_EXPORT_MAX_GB); "
            "export fewer runs, or raise the limit and restart the manager", status=413)
    except BaseException:
        os.unlink(tmp_path)
        raise
    _schedule_cleanup(tmp_path)
    return web.FileResponse(
        tmp_path,
        headers={"Content-Disposition": f'attachment; filename="{_download_name(dl_name)}"'},
    )


def _regular_files(root: Path) -> list[Path]:
    """Regular files under *root*, without following symlinks.

    A run can create a symlink in its artifacts, and reading through it
    would put a file from elsewhere on the manager into a download.
    """
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        base = Path(dirpath)
        found.extend(base / f for f in sorted(filenames)
                     if (base / f).is_file() and not (base / f).is_symlink())
    return found


def _zip_directory(tmp_path: Any, source_dir: Path) -> None:
    """Write all files under *source_dir* into a new zip at *tmp_path* (sync, for executor)."""
    with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in _regular_files(source_dir):
            zf.write(p, p.relative_to(source_dir))


def _zip_experiment_artifacts(tmp_path: Any, exp_dir: Path, run_ids: Sequence[str]) -> None:
    """Write the artifacts of every run in *run_ids* into a zip (sync, for executor).

    A run ID with a ``/`` lives in a nested directory, so runs are found by
    ID rather than by listing *exp_dir*.
    """
    with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for run_id in sorted(set(run_ids)):
            artifacts_dir = exp_dir / run_id / "artifacts"
            if artifacts_dir.is_symlink() or not artifacts_dir.is_dir():
                continue
            for p in _regular_files(artifacts_dir):
                zf.write(p, Path(run_id) / p.relative_to(artifacts_dir))


def _download_name(name: str) -> str:
    """*name* reduced to characters that are safe in a Content-Disposition filename."""
    return re.sub(r"[^A-Za-z0-9._=+-]", "_", name).strip(".") or "download"


# ===============================================================================
# Input validation
# ===============================================================================

_EXPERIMENT_ID_RE = re.compile(r'^[a-zA-Z0-9_\-]{1,128}$')


def _sanitize_experiment_id(experiment_id: str) -> str:
    """Validate *experiment_id* against the allowed character set.

    Returns *experiment_id* unchanged if valid; raises ``ValueError`` otherwise.
    """
    if not isinstance(experiment_id, str) or not _EXPERIMENT_ID_RE.match(experiment_id):
        raise ValueError(
            "experiment_id must be 1-128 chars of [a-zA-Z0-9_\\-]"
        )
    return experiment_id


# ===============================================================================
# Authentication
# ===============================================================================


def _check_auth(request: web.Request, token: str) -> bool:
    """Return True if *request* carries the correct *token*."""
    # If no token is configured, reject all requests.
    if not token:
        return False
    # Query parameter
    if _same_token(request.query.get("token", ""), token):
        return True
    # Authorization header
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer ") and _same_token(auth[7:], token):
        return True
    # git sends the token as a Basic password; the username does not matter.
    if auth.startswith("Basic "):
        try:
            password = base64.b64decode(auth[6:], validate=True).partition(b":")[2].decode()
        except ValueError:
            return False
        return _same_token(password, token)
    return False


def _same_token(given: str, token: str) -> bool:
    """Compare in constant time, so the response time reveals nothing about *token*."""
    return hmac.compare_digest(given.encode(), token.encode())


_MAX_AUTH_FAILURES = 30
_AUTH_FAILURE_WINDOW = 300.0
_AUTH_BLOCK_SECS = 60.0
_MAX_TRACKED_ADDRESSES = 4096


class _AuthThrottle:
    """Refuses, per address, clients that keep presenting bad tokens.

    Loopback is exempt.  That keeps a mistyped token on the manager's own
    machine from locking out its CLI, and a reverse proxy, whose clients would
    all share its address, from locking out everyone.
    """

    def __init__(self) -> None:
        # address -> (failures, window start, blocked until)
        self._seen: dict[str, tuple[int, float, float]] = {}

    @staticmethod
    def _exempt(address: str | None) -> bool:
        try:
            return address is None or ipaddress.ip_address(address).is_loopback
        except ValueError:
            return False

    def retry_after(self, address: str | None) -> float:
        """Seconds *address* must wait, or 0 if it may try now."""
        if self._exempt(address):
            return 0.0
        entry = self._seen.get(str(address))
        return max(0.0, entry[2] - time.monotonic()) if entry else 0.0

    def failed(self, address: str | None) -> None:
        if self._exempt(address):
            return
        now = time.monotonic()
        count, start, _ = self._seen.get(str(address), (0, now, 0.0))
        if now - start > _AUTH_FAILURE_WINDOW:
            count, start = 0, now
        count += 1
        if str(address) not in self._seen and len(self._seen) >= _MAX_TRACKED_ADDRESSES:
            self._seen = {a: e for a, e in self._seen.items() if now - e[1] <= _AUTH_FAILURE_WINDOW}
            if len(self._seen) >= _MAX_TRACKED_ADDRESSES:
                return
        self._seen[str(address)] = (count, start, now + _AUTH_BLOCK_SECS if count >= _MAX_AUTH_FAILURES else 0.0)


def _job_insert_refused(exc: sqlite3.IntegrityError) -> web.Response:
    """What a constraint failure on inserting jobs means to the client."""
    if "FOREIGN KEY" in str(exc):
        return _not_found("experiment")
    return _error_response(
        "duplicate run_id in this experiment (run names must be unique per experiment); nothing was created",
        status=409,
    )


def _is_number(value: Any) -> TypeGuard[float]:
    """A finite JSON number.  json.loads accepts NaN and Infinity, which SQLite stores as NULL."""
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _is_int(value: Any) -> TypeGuard[int]:
    """An integer that is not a bool (``true`` is an ``int`` in Python)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _limit_param(request: web.Request) -> int | None:
    """The ``?limit=`` query parameter, or None without one; a 400 if it is not a count."""
    raw = request.query.get("limit")
    if not raw:
        return None
    try:
        limit = int(raw)
    except ValueError:
        raise _bad_request("limit must be a non-negative integer") from None
    if limit < 0:
        raise _bad_request("limit must be a non-negative integer")
    return limit


def _status_param(request: web.Request, default: str | None = None) -> str | None:
    """The ``?status=`` query parameter; a 400 if no job can have it."""
    status = request.query.get("status", default)
    if status is not None and status not in JOB_STATUSES:
        raise _bad_request(f"status must be one of {list(JOB_STATUSES)}")
    return status


def _is_static(request: web.Request) -> bool:
    return request.path.startswith("/static/")


@web.middleware
async def error_middleware(
    request: web.Request,
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> web.StreamResponse:
    """Turn an unexpected exception into a JSON 500 that hides its details.

    Once a response has started there is nothing left to replace, and a client
    going away is not an error, so those go on to aiohttp.
    """
    try:
        return await handler(request)
    except (web.HTTPException, ConnectionError):
        raise
    except Exception as exc:
        if request.writer.output_size > 0:
            raise
        return _internal_error(exc)


@web.middleware
async def auth_middleware(
    request: web.Request,
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> web.StreamResponse:
    """Middleware that enforces token authentication on all routes.

    Skips static file routes (see ``_is_static``) so the web UI can load
    without a token in every asset request.  Static files are marked
    ``no-cache`` so a browser revalidates them (a cheap 304) on every load
    instead of pairing fresh HTML with a stale cached ``dialog.js``.
    """
    # Allow static files without auth
    if _is_static(request):
        response = await handler(request)
        response.headers["Cache-Control"] = "no-cache"
        return response

    throttle = request.config_dict[THROTTLE_KEY]
    wait = throttle.retry_after(request.remote)
    if wait:
        response = _error_response("too many failed logins; try again later", status=429)
        response.headers["Retry-After"] = str(math.ceil(wait))
        return response

    token: str = request.config_dict[TOKEN_KEY]
    if not _check_auth(request, token):
        git_remote = request.path.startswith("/notes.git/")
        # git's first request never carries credentials, so that is not a failed login.
        if not git_remote or "Authorization" in request.headers:
            throttle.failed(request.remote)
        response = _error_response(
            "wrong or missing token: open the link the manager printed at startup, "
            "or send Authorization: Bearer <token>",
            status=401,
        )
        if git_remote:
            response.headers["WWW-Authenticate"] = 'Basic realm="mlsweep notes"'
        return response

    return await handler(request)


@web.middleware
async def id_middleware(
    request: web.Request,
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> web.StreamResponse:
    """Refuse IDs that could leave their directory, on every route that takes one.

    Route patterns do not protect these.  aiohttp decodes ``%2F`` after matching,
    so ``{run_id}`` can hold ``../..``, and handlers join them into paths.
    """
    info = request.match_info
    try:
        if "experiment_id" in info:
            validate_experiment_dir(info["experiment_id"])
        if "run_id" in info:
            validate_run_id(info["run_id"])
        if "artifact_id" in info:
            validate_artifact_id(info["artifact_id"])
    except ValueError as exc:
        return _error_response(str(exc))
    return await handler(request)


@web.middleware
async def audit_middleware(
    request: web.Request,
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> web.StreamResponse:
    """Record every request that can change something, and every refused login.

    Logs the path but never the query string, which can hold the token.
    """
    status: int | None = None
    try:
        response = await handler(request)
        status = response.status
        return response
    except web.HTTPException as exc:
        status = exc.status
        raise
    finally:
        if request.method not in ("GET", "HEAD", "OPTIONS") or status in (401, 429):
            _audit.info(json.dumps({
                "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "remote": request.remote,
                "method": request.method,
                "path": request.path,
                "status": status,
            }))


def _source(request: web.Request) -> str:
    """Who asked, for a run's history: ``cli`` and ``dashboard`` say so in a header."""
    value = request.headers.get("X-Mlsweep-Client", "").strip().lower()
    return value if value in ("cli", "dashboard") else "api"


async def _record(request: web.Request, experiment_id: str, run_ids: Iterable[str | None], action: str,
                  detail: str | None = None) -> None:
    """Add *action* to the history of each of *run_ids* (None: the experiment itself)."""
    state: ManagerState = request.config_dict[STATE_KEY]
    source = _source(request)
    await state.db_writer.add_run_events([RunEvent(experiment_id, r, action, source, detail) for r in run_ids])


def setup_audit_log(mlsweep_dir: Path) -> None:
    """Send the audit log to ``<mlsweep_dir>/audit.log``, keeping a few old files."""
    for old in list(_audit.handlers):
        _audit.removeHandler(old)
        old.close()
    handler = logging.handlers.RotatingFileHandler(
        mlsweep_dir / "audit.log", maxBytes=10 * 1024 * 1024, backupCount=3, encoding="utf-8",
    )
    _audit.addHandler(handler)
    _audit.setLevel(logging.INFO)
    _audit.propagate = False


# Pages load scripts only from this server, and inline script does not run.
# Inline styles stay allowed: the pages set them throughout.
_PAGE_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; "
    "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)
# A note can show an image from anywhere, so the notes page allows those too.
_NOTES_PAGE_CSP = _PAGE_CSP.replace("img-src 'self' data: blob:", "img-src 'self' data: blob: https: http:")
_API_CSP = "default-src 'none'; frame-ancestors 'self'"


_FONT_TYPES = {"ttf": "font/ttf", "otf": "font/otf", "woff": "font/woff", "woff2": "font/woff2"}


async def _add_security_headers(request: web.Request, response: web.StreamResponse) -> None:
    """Headers for every response.  A handler's own Content-Security-Policy wins."""
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    if "Content-Security-Policy" in response.headers:
        return
    if _is_static(request):
        # aiohttp's own type table does not know fonts, and with nosniff some browsers refuse them.
        font = _FONT_TYPES.get(request.path.rsplit(".", 1)[-1].lower())
        if font:
            response.headers["Content-Type"] = font
        if request.path.endswith(".html"):
            notes = request.path.endswith("/notes.html")
            response.headers["Content-Security-Policy"] = _NOTES_PAGE_CSP if notes else _PAGE_CSP
    elif response.content_type != "application/pdf":
        # PDFs are left out: Chrome's viewer will not run under this policy.
        response.headers["Content-Security-Policy"] = _API_CSP


_INLINE_MIME = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
    ".webp": "image/webp", ".avif": "image/avif", ".bmp": "image/bmp", ".ico": "image/x-icon",
    ".svg": "image/svg+xml", ".pdf": "application/pdf",
    ".mp4": "video/mp4", ".m4v": "video/mp4", ".webm": "video/webm", ".ogv": "video/ogg",
    ".mov": "video/quicktime", ".mp3": "audio/mpeg", ".wav": "audio/wav", ".flac": "audio/flac",
    ".ogg": "audio/ogg", ".oga": "audio/ogg", ".opus": "audio/ogg", ".m4a": "audio/mp4", ".aac": "audio/aac",
}


def untrusted_file_headers(name: str, *, as_text: bool, download: bool = False) -> dict[str, str]:
    """Response headers for a file whose contents the server does not trust.

    Only images, PDFs, video and audio display inline, *as_text* files are
    served as text/plain and everything else as a download, so no such file
    can run script on the dashboard's origin.
    """
    ext = PurePosixPath(name).suffix.lower()
    headers = {"Cache-Control": "no-cache"}   # _add_security_headers adds the rest
    # Artifact names come from training code: no quotes, slashes or control characters.
    safe_name = re.sub(r'[\x00-\x1f\x7f"\\]', "", PurePosixPath(name).name) or "file"
    if ext in _INLINE_MIME and not download:
        ctype = _INLINE_MIME[ext]
        headers["Content-Disposition"] = f'inline; filename="{safe_name}"'
        if ctype.startswith(("video/", "audio/")):
            # Opened on its own, the browser plays it in a page of its own
            # that fetches the file again with CORS.  A sandboxed page has no
            # origin of its own, so that fetch would fail: no sandbox here.
            # default-src 'none' still lets that page run no script at all.
            headers["Content-Security-Policy"] = "default-src 'none'; media-src 'self'; style-src 'unsafe-inline'"
        elif ext != ".pdf":
            # Chrome's PDF viewer will not run under a sandbox CSP; PDFs are
            # rendered by the browser's own viewer, not on this origin.
            headers["Content-Security-Policy"] = "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:"
    else:
        headers["Content-Security-Policy"] = "sandbox; default-src 'none'"
        if as_text and not download:
            ctype = "text/plain; charset=utf-8"
        else:
            ctype = mimetypes.guess_type(safe_name)[0] or "application/octet-stream"
            headers["Content-Disposition"] = f'attachment; filename="{safe_name}"'
            if ctype.startswith(("text/html", "application/xhtml", "image/svg")):
                ctype = "application/octet-stream"
    headers["Content-Type"] = ctype
    return headers


async def _request_json(request: web.Request) -> Any:
    """The request's JSON body, reusing the copy ``campaign_middleware`` parsed."""
    if "json_body" in request:
        return request["json_body"]
    return await request.json()


def _bad_request(message: str) -> web.HTTPBadRequest:
    """A JSON 400 to raise from a helper."""
    return web.HTTPBadRequest(text=_json_dumps({"error": message}), content_type="application/json")


def _not_found_exc(message: str) -> web.HTTPNotFound:
    """A JSON 404 to raise from a helper."""
    return web.HTTPNotFound(text=_json_dumps({"error": message}), content_type="application/json")


async def _json_body(request: web.Request) -> dict[str, Any]:
    """The request's JSON object; a 400 for anything else."""
    try:
        body = await _request_json(request)
    except ValueError:
        raise _bad_request("invalid JSON body") from None
    if not isinstance(body, dict):
        raise _bad_request("body must be a JSON object")
    return body


async def _named_experiments(request: web.Request) -> set[str]:
    """Experiment ids a request names in its path, query, or job JSON body."""
    ids = {request.match_info.get("experiment_id"), request.query.get("experiment_id")}
    if request.method in ("POST", "PUT", "PATCH") and request.path.startswith("/api/jobs"):
        try:
            body = request["json_body"] = await request.json()
        except Exception:
            body = None
        items: list[Any] = []
        if isinstance(body, list):
            items = body
        elif isinstance(body, dict):
            jobs = body.get("jobs")
            items = jobs if isinstance(jobs, list) else [body]
        ids |= {i.get("experiment_id") for i in items if isinstance(i, dict)}
    return {i for i in ids if isinstance(i, str) and i}


def _wrong_campaign(experiment_id: str, actual: str, wanted: str, *, status: int = 404) -> web.Response:
    """Refuse a request for an experiment that is not in the requested campaign."""
    return _json_response({
        "error": f"experiment {experiment_id!r} is in campaign {actual!r}, not {wanted!r}",
        "campaign": actual,
    }, status=status)


@web.middleware
async def campaign_middleware(
    request: web.Request,
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> web.StreamResponse:
    """Enforce ``?campaign=``. Every experiment the request names must be in it.

    The check runs before the handler, so it covers every route that takes an
    experiment id, the WebSocket stream included.  An unknown experiment is
    left to the handler (usually a 404 of its own).
    """
    campaign = request.query.get("campaign")
    if campaign is None or _is_static(request):
        return await handler(request)
    try:
        validate_campaign(campaign)
    except ValueError as exc:
        return _error_response(str(exc))
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    for experiment_id in sorted(await _named_experiments(request)):
        exp = await get_experiment(db, experiment_id)
        if exp is not None and exp.campaign != campaign:
            return _wrong_campaign(experiment_id, exp.campaign, campaign)
    return await handler(request)


# ===============================================================================
# Route table
# ===============================================================================

routes = web.RouteTableDef()


# ── Campaigns ──────────────────────────────────────────────────────────────────


@routes.get("/api/campaigns")
async def handle_list_campaigns(request: web.Request) -> web.Response:
    """List campaigns with experiment and job counts."""
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    return _json_response(await list_campaigns(db))


@routes.put("/api/experiments/{experiment_id}/campaign")
async def handle_update_experiment_campaign(request: web.Request) -> web.Response:
    """Move an experiment, with all its runs, to another campaign.

    Body: ``{"campaign": NAME}``.  With ``?campaign=`` the experiment must
    currently be in that campaign (enforced by ``campaign_middleware``).
    """
    state: ManagerState = request.config_dict[STATE_KEY]
    experiment_id = request.match_info["experiment_id"]
    body = await _json_body(request)
    target = body.get("campaign")
    if not target:
        return _error_response("'campaign' is required")
    try:
        validate_campaign(target)
    except ValueError as exc:
        return _error_response(str(exc))
    exp = await state.db_writer.update_experiment_campaign(experiment_id, target)
    if exp is None:
        return _not_found("experiment")
    _broadcast_experiment_event(request, experiment_id, "campaign_updated", campaign=target)
    await _record(request, experiment_id, [None], "moved", f"to campaign {target}")
    return _json_response(exp)


# ── Experiments ────────────────────────────────────────────────────────────────


@routes.get("/api/experiments")
async def handle_list_experiments(request: web.Request) -> web.Response:
    """List experiments with job counts, optionally filtered by status and campaign."""
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    status_filter = request.query.get("status")
    experiments = await list_experiments_with_counts(
        db, status=status_filter, campaign=request.query.get("campaign"),  # type: ignore[arg-type]
    )
    return _json_response(experiments)


def _bad_experiment_field(body: dict[str, Any]) -> str | None:
    """Why a create body's plain fields would be stored wrong, or None.

    SQLite keeps any value in any column, and the scheduler and result
    handling read these on every pass, so a wrong type there stops them.
    """
    status = body.get("status", "running")
    if status not in _VALID_EXPERIMENT_STATUSES:
        return f"'status' must be one of {', '.join(_VALID_EXPERIMENT_STATUSES)}"
    for field in ("expected_jobs", "max_concurrent"):
        value = body.get(field, 0)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            return f"'{field}' must be a non-negative integer"
    for field in ("name", "note", "metric", "controller_id"):
        if body.get(field) is not None and not isinstance(body[field], str):
            return f"'{field}' must be a string"
    dims = body.get("singular_dims")
    if dims is not None and not (isinstance(dims, list) and all(isinstance(d, str) for d in dims)):
        return "'singular_dims' must be a list of strings"
    rules = body.get("skip_rules")
    if rules is not None and not (
            isinstance(rules, dict)
            and all(isinstance(k, str) and isinstance(r, dict) for k, r in rules.items())):
        return "'skip_rules' must be an object of per-dim rule objects"
    return None


async def _experiment_fields(
    request: web.Request,
    db: aiosqlite.Connection,
    body: dict[str, Any],
    experiment_id: str,
) -> dict[str, Any] | web.Response:
    """Experiment-create kwargs from a request body, or an error response.

    The campaign comes from the body's ``campaign``, else ``?campaign=``.
    One of them is required.  An experiment that already exists in another
    campaign is refused with 409.
    """
    goal = body.get("goal")
    if goal is not None and goal not in ("minimize", "maximize"):
        return _error_response("'goal' must be 'minimize' or 'maximize'")
    query_campaign = request.query.get("campaign")
    campaign = body.get("campaign") or query_campaign
    if not campaign:
        return _error_response("'campaign' is required (in the body or as ?campaign=)")
    if query_campaign is not None and campaign != query_campaign:
        return _error_response(
            f"body campaign {campaign!r} does not match ?campaign={query_campaign}")
    try:
        validate_campaign(campaign)
    except ValueError as exc:
        return _error_response(str(exc))
    existing = await get_experiment(db, experiment_id)
    if existing is not None and existing.campaign != campaign:
        return _wrong_campaign(experiment_id, existing.campaign, campaign, status=409)
    code = body.get("code")
    if code is not None:
        if not isinstance(code, dict) or not isinstance(code.get("snapshot"), str):
            return _error_response("'code' must be an object naming its 'snapshot'")
        if len(_json_dumps(code)) > _MAX_CODE_META_BYTES:
            return _error_response(f"'code' is larger than {_MAX_CODE_META_BYTES // (1024 * 1024)} MB")
    try:
        controls = validate_controls(body.get("controls"))
    except ValueError as exc:
        return _error_response(f"bad run controls: {exc}")
    optimizer: dict[str, Any] = {}
    if body.get("optimize") is not None:
        if existing is not None:
            return _error_response(f"experiment {experiment_id} already exists; "
                                   "a Bayesian sweep needs a new one", status=409)
        try:
            spec = await asyncio.to_thread(check_submitted_spec, body["optimize"])
        except Exception as exc:
            return _error_response(f"bad Bayesian sweep: {exc}")
        # The spec decides these, so they can't disagree with it.
        optimizer = {
            "optimize": spec, "metric": spec["metric"], "goal": spec["goal"], "expected_jobs": 0,
            "singular_dims": spec_singular_dims(spec), "skip_rules": {},
        }
    bad = _bad_experiment_field(body)
    if bad is not None:
        return _error_response(bad)
    return {
        "experiment_id": experiment_id,
        "name": body.get("name") or experiment_id,
        "campaign": campaign,
        "controller_id": body.get("controller_id"),
        "note": body.get("note"),
        "status": body.get("status", "running"),
        "expected_jobs": body.get("expected_jobs", 0),
        "singular_dims": body.get("singular_dims") or [],
        "max_concurrent": body.get("max_concurrent", 0),
        "skip_rules": body.get("skip_rules") or {},
        "metric": body.get("metric"),
        "goal": goal,
        "code": code,
        "controls": controls,
        "capture_session": _capture_session(request, body),
        **optimizer,
    }


@routes.post("/api/experiments")
async def handle_create_experiment(request: web.Request) -> web.Response:
    """Create a new experiment.

    Its campaign comes from the body's ``campaign``, else ``?campaign=``, and
    one of them is required.  Re-creating an experiment that already exists in
    another campaign is refused with 409.
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    body = await _json_body(request)

    experiment_id = body.get("experiment_id") or body.get("id")
    if not experiment_id:
        return _error_response("'experiment_id' is required")

    # Sanitize experiment_id
    try:
        experiment_id = _sanitize_experiment_id(experiment_id)
    except ValueError as exc:
        return _error_response(str(exc), status=400)

    fields = await _experiment_fields(request, db, body, experiment_id)
    if isinstance(fields, web.Response):
        return fields
    if fields.get("optimize") is None:
        exp = await state.db_writer.create_experiment(**fields)
        return _json_response(exp, status=201)

    # The first trials exist by the time this returns, so a client never sees a sweep with no runs.
    async with state.lock:
        exp = await state.db_writer.create_experiment(**fields)
        try:
            await advance_optimizer_locked(db, state, exp)
        except Exception as exc:
            # Leave nothing behind, so the same ID can be submitted again.
            await state.db_writer.delete_experiment(experiment_id)
            logger.error("could not start Bayesian sweep %s", experiment_id, exc_info=exc)
            return _error_response("could not start the Bayesian sweep; see the manager's log", status=500)
    state.request_schedule()
    return _json_response(exp, status=201)


def _capture_session(request: web.Request, body: dict[str, Any]) -> str | None:
    """The agent trace a submission names (``capture_session``), to link the experiment to.

    The client resolves it from its own agent's environment.  An id that is
    not a trace id, or capture being off, links nothing; a trace the watcher
    has not uploaded yet is linked all the same.
    """
    from mlsweep._manager_capture import capture_enabled
    from mlsweep._manager_db import validate_capture_id

    session_id = body.get("capture_session")
    if not session_id or not capture_enabled(request.config_dict):
        return None
    try:
        return validate_capture_id(session_id)
    except ValueError:
        return None


@routes.get("/api/experiments/{experiment_id}")
async def handle_get_experiment(request: web.Request) -> web.Response:
    """Get a single experiment by ID."""
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    experiment_id = request.match_info["experiment_id"]
    exp = await get_experiment(db, experiment_id)
    if exp is None:
        return _not_found("experiment")
    return _json_response(exp)


_VALID_EXPERIMENT_STATUSES = ("running", "paused", "completed", "aborted")


@routes.put("/api/experiments/{experiment_id}/status")
async def handle_update_experiment_status(request: web.Request) -> web.Response:
    """Update an experiment's status.

    ``paused`` and ``aborted`` cause the scheduler to stop dispatching this
    experiment's pending jobs (the scheduler reads experiment status from the
    DB).  ``aborted`` also cancels all its unfinished jobs, so a stopped sweep
    has one label for them.  Moving back to ``running`` resumes scheduling.
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    experiment_id = request.match_info["experiment_id"]
    body = await _json_body(request)
    status = body.get("status")
    if not status:
        return _error_response("'status' is required")
    if status not in _VALID_EXPERIMENT_STATUSES:
        return _error_response(
            f"status must be one of {', '.join(_VALID_EXPERIMENT_STATUSES)}"
        )
    async with state.lock:
        exp = await state.db_writer.update_experiment_status(experiment_id, status)
        if exp is None:
            return _not_found("experiment")
        if status == "running" and exp.optimize is not None:
            await state.db_writer.update_experiment_optimize(
                experiment_id, cleared_for_running(json.loads(exp.optimize)))
        if status == "running" and exp.controls is not None:
            controls = json.loads(exp.controls)
            if controls.pop("note", None) is not None:  # why the manager paused it
                await state.db_writer.update_experiment_controls(experiment_id, controls)
        # Aborting stops the sweep for good, so cancel everything unfinished.
        stopped: list[RunKey] = []
        if status == "aborted":
            pending = await list_jobs_by_experiment(db, experiment_id, status="pending")
            stopped = [*state.runs_of(experiment_id), *(j.key for j in pending)]
            stopped = [(j.experiment_id, j.run_id) for j in await cancel_runs_locked(
                db, state, stopped, source=_source(request), why="the experiment was stopped")]
        # Its last job may have finished while it was paused.
        await _check_experiments_complete_locked(db, state, {experiment_id})
    state.request_schedule()

    # Broadcast event
    _broadcast_experiment_event(request, experiment_id, "status_updated", status=status)
    action = {"paused": "paused", "aborted": "stopped", "running": "unpaused"}.get(status, f"status {status}")
    await _record(request, experiment_id, [None], action,
                  f"cancelled {len(stopped)} unfinished run(s)" if stopped else None)
    return _json_response(exp)


async def _optimizer_status(
    db: aiosqlite.Connection, state: ManagerState, experiment_id: str,
) -> dict[str, Any] | web.Response:
    exp = await get_experiment(db, experiment_id)
    if exp is None:
        return _not_found("experiment")
    if exp.optimize is None:
        return _error_response(f"{experiment_id} is not a Bayesian sweep", status=404)
    spec = json.loads(exp.optimize)
    return status_view(exp, spec, await read_progress(db, state, experiment_id, spec))


@routes.get("/api/experiments/{experiment_id}/optimize")
async def handle_get_optimizer(request: web.Request) -> web.Response:
    """A Bayesian sweep's progress: budget, trials with results, running, failed, best so far."""
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    async with state.lock:
        view = await _optimizer_status(db, state, request.match_info["experiment_id"])
    return view if isinstance(view, web.Response) else _json_response(view)


@routes.patch("/api/experiments/{experiment_id}/optimize")
async def handle_patch_optimizer(request: web.Request) -> web.Response:
    """Change a Bayesian sweep while it runs.

    Body fields, all optional:

    * ``budget`` (int >= 1): how many trials need results.  Setting it also undoes
      ``finish``, and a completed sweep with budget left runs again.
    * ``max_failures`` (int >= 1): failed trials in a row before the sweep pauses.
    * ``finish`` (bool): start no new trials, and complete once the running ones end.

    Runs that already exist are never touched.  To stop them, use ``cancel`` or ``stop``.
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    experiment_id = request.match_info["experiment_id"]
    body = await _json_body(request)
    for field in ("budget", "max_failures"):
        value = body.get(field)
        if field in body and (not isinstance(value, int) or isinstance(value, bool) or value < 1):
            return _error_response(f"'{field}' must be a positive int")
    if "finish" in body and not isinstance(body["finish"], bool):
        return _error_response("'finish' must be a bool")

    async with state.lock:
        exp = await get_experiment(db, experiment_id)
        if exp is None:
            return _not_found("experiment")
        if exp.optimize is None:
            return _error_response(f"{experiment_id} is not a Bayesian sweep", status=404)
        spec = json.loads(exp.optimize)
        if "max_failures" in body:
            spec["max_failures"] = body["max_failures"]
        if "budget" in body:
            spec["budget"] = body["budget"]
            spec["finishing"] = False
        if "finish" in body:
            spec["finishing"] = body["finish"]
        await state.db_writer.update_experiment_optimize(experiment_id, spec)
        if exp.status == "completed" and "budget" in body:
            # Completes again on the next pass if there is still nothing to do.
            await state.db_writer.update_experiment_status(experiment_id, "running")
            await state.db_writer.update_experiment_optimize(experiment_id, cleared_for_running(spec))
        view = await _optimizer_status(db, state, experiment_id)
    state.request_schedule()
    return view if isinstance(view, web.Response) else _json_response(view)


@routes.get("/api/experiments/{experiment_id}/controls")
async def handle_get_controls(request: web.Request) -> web.Response:
    """An experiment's run controls (MAX_RUNTIME, PRUNE, METRIC_CHECK), ``{}`` if it has none."""
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    exp = await get_experiment(db, request.match_info["experiment_id"])
    if exp is None:
        return _not_found("experiment")
    return _json_response(json.loads(exp.controls) if exp.controls else {})


@routes.patch("/api/experiments/{experiment_id}/controls")
async def handle_patch_controls(request: web.Request) -> web.Response:
    """Change an experiment's run controls while it runs.

    Body fields, all optional; ``null`` (or ``false`` for ``metric_check``) turns one off:

    * ``max_runtime``: seconds, or a duration like ``"4h"``.  Applies to runs already running.
    * ``prune``: a PRUNE dict.  Its metric and goal default to the experiment's.
      A new spec compares runs afresh from their stored metrics.
    * ``metric_check``: true, or how many finished runs to judge by.  Turning it on
      again after it fired checks again.
    * ``run_on``: the workers runs may start on, as WORKERS takes them.
    * ``gpu_type``: part of the GPU name runs need.
    * ``exclusive``: true to give each run its GPUs to itself.

    The last three apply to runs that start from now on.  Returns the
    controls as they now are.
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    experiment_id = request.match_info["experiment_id"]
    body = await _json_body(request)
    unknown = sorted(set(body) - CONTROL_KEYS)
    if unknown:
        return _error_response(f"unknown field(s) {unknown}")
    async with state.lock:
        exp = await get_experiment(db, experiment_id)
        if exp is None:
            return _not_found("experiment")
        current: dict[str, Any] = json.loads(exp.controls) if exp.controls else {}
        merged = {k: current.get(k) for k in ("max_runtime", "prune", "run_on", "gpu_type", "exclusive")}
        merged.update({k: v for k, v in body.items() if k in merged})
        check = current.get("metric_check")
        metric_check: Any = check["runs"] if check else False
        if "metric_check" in body:
            metric_check = body["metric_check"] if body["metric_check"] is not None else False
        try:
            controls = build_controls(
                max_runtime=merged["max_runtime"], prune=merged["prune"], metric_check=metric_check,
                metric=exp.metric, goal=exp.goal, where="controls",
                workers=merged["run_on"], gpu_type=merged["gpu_type"], exclusive=merged["exclusive"] or False,
            ) or {}
        except ValueError as exc:
            return _error_response(str(exc))
        if current.get("note"):
            controls["note"] = current["note"]
        await state.db_writer.update_experiment_controls(experiment_id, controls)
        if exp.status in ("running", "paused"):
            state.controls[experiment_id] = controls
    state.request_schedule()
    _broadcast_experiment_event(request, experiment_id, "controls_updated", controls=controls)
    return _json_response(controls)


@routes.put("/api/experiments/{experiment_id}/name")
async def handle_update_experiment_name(request: web.Request) -> web.Response:
    """Update an experiment's display name."""
    state: ManagerState = request.config_dict[STATE_KEY]
    experiment_id = request.match_info["experiment_id"]
    body = await _json_body(request)
    name = body.get("name")
    if not name or not isinstance(name, str):
        return _error_response("'name' is required")
    name = name.strip()
    exp = await state.db_writer.update_experiment_name(experiment_id, name)
    if exp is None:
        return _not_found("experiment")
    _broadcast_experiment_event(request, experiment_id, "name_updated", name=name)
    return _json_response(exp)


@routes.put("/api/experiments/{experiment_id}/description")
async def handle_update_experiment_description(request: web.Request) -> web.Response:
    """Set an experiment's description, or clear it with null or "".

    The database calls it the experiment's ``note``; experiment JSON keeps that key.
    """
    state: ManagerState = request.config_dict[STATE_KEY]
    experiment_id = request.match_info["experiment_id"]
    body = await _json_body(request)
    if "description" not in body:
        return _error_response("'description' is required (null or \"\" clears it)")
    description = body["description"]
    if description is not None and not isinstance(description, str):
        return _error_response("'description' must be a string or null")
    description = (description or "").strip() or None
    exp = await state.db_writer.update_experiment_note(experiment_id, description)
    if exp is None:
        return _not_found("experiment")
    _broadcast_experiment_event(request, experiment_id, "description_updated", description=description)
    return _json_response(exp)


@routes.put("/api/experiments/{experiment_id}/max_concurrent")
async def handle_update_experiment_max_concurrent(request: web.Request) -> web.Response:
    """Set an experiment's max concurrent running jobs (0 = unlimited).

    The cap is enforced by the scheduler each pass, so lowering it does not kill
    already-running jobs; it just stops new ones from starting until the running
    count drops below the cap.
    """
    state: ManagerState = request.config_dict[STATE_KEY]
    experiment_id = request.match_info["experiment_id"]
    body = await _json_body(request)
    value = body.get("max_concurrent")
    if not _is_int(value) or value < 0:
        return _error_response("'max_concurrent' (int >= 0) is required")
    exp = await state.db_writer.update_experiment_max_concurrent(experiment_id, value)
    if exp is None:
        return _not_found("experiment")
    state.request_schedule()
    return _json_response(exp)


@routes.delete("/api/experiments/{experiment_id}")
async def handle_delete_experiment(request: web.Request) -> web.Response:
    """Delete an experiment and all its jobs.

    Any jobs still in-flight are first stopped on their workers (so we don't
    leave orphaned processes running for a deleted experiment), then the rows
    are removed.  Pending jobs simply vanish from the scheduler's DB query.
    """
    request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    experiment_id = request.match_info["experiment_id"]

    async with state.lock:
        # Stop in-flight runs for this experiment before deleting their rows.
        in_flight = state.runs_of(experiment_id)
        _detach_locked(state, in_flight)
        existed = await state.db_writer.delete_experiment(experiment_id)
    state.request_schedule()
    if not existed:
        return _not_found("experiment")
    names = ", ".join(sorted(k[1] for k in in_flight))
    await _record(request, experiment_id, [None], "deleted",
                  f"stopped {len(in_flight)} in-flight run(s): {names}" if in_flight else None)
    return _json_response({"deleted": experiment_id})


@routes.get("/api/history")
async def handle_history(request: web.Request) -> web.Response:
    """What happened to an experiment's runs, oldest first: ``?experiment_id=`` (required),
    ``run_id=`` for one run (with the experiment-wide entries), ``limit=`` (default 1000).

    Answers for a deleted experiment too, since its history outlives it.
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    experiment_id = request.query.get("experiment_id", "")
    if not experiment_id:
        return _error_response("'experiment_id' is required")
    limit = max(1, min(_limit_param(request) or 1000, 20000))
    events = await list_run_events(db, experiment_id, request.query.get("run_id") or None, limit)
    return _json_response({"experiment_id": experiment_id, "exists": await get_experiment(db, experiment_id)
                           is not None, "events": events})


@routes.get("/api/experiments/{experiment_id}/summary")
async def handle_experiment_summary(request: web.Request) -> web.Response:
    """Get a summary of an experiment (metadata + job counts)."""
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    experiment_id = request.match_info["experiment_id"]
    summary = await experiment_summary(db, experiment_id)
    if summary["name"] is None:
        return _not_found("experiment")
    # Fold the in-memory stall signal in so clients (e.g. `mlsweep wait
    # --until stalled`) get it without a second round trip.  Only jobs the
    # database considers running can be stalled.
    now = time.time()
    running_ids = {
        j.run_id for j in await list_jobs_by_experiment(db, experiment_id, status="running")
    }
    stalled_runs = [
        run.run_id for run in _experiment_runs(state, experiment_id)
        if run.run_id in running_ids
        and _stall_seconds(run, now) >= MANAGER_STALL_THRESHOLD_SECONDS
    ]
    summary["stalled_runs"] = sorted(stalled_runs)
    summary["stalled_jobs"] = len(stalled_runs)
    return _json_response(summary)


@routes.get("/api/experiments/{experiment_id}/jobs")
async def handle_list_experiment_jobs(request: web.Request) -> web.Response:
    """List jobs for an experiment, optionally filtered by status.

    Running jobs additionally carry ``stall_seconds`` (seconds since the last
    log/metric progress) and ``stalled`` (whether that exceeds the manager's
    default threshold), merged from in-memory run state.  Once a metric has
    arrived this session they also carry ``last_step``, ``step_age_seconds``
    (seconds since that step first arrived), ``step_seconds`` (wall seconds
    per step as the run's logger measured it, or null until it has one),
    ``avg_step_seconds`` (wall seconds per step since the first step this
    session, or null until the step has advanced), ``total_steps`` (the step
    the run ends at, if the script told its logger) and ``eta_seconds`` (the
    time left at the average pace, or null without ``total_steps``).
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    experiment_id = request.match_info["experiment_id"]
    status_filter = _status_param(request)
    jobs = await list_jobs_by_experiment(db, experiment_id, status=status_filter)  # type: ignore[arg-type]
    code_files = await snapshot_file_counts(db, (j.artifact_id for j in jobs))
    now = time.time()
    out: list[dict[str, Any]] = []
    for job in jobs:
        d = dict(vars(job))  # JobRecord is flat, so a shallow copy is enough
        d["code_files"] = code_files.get(job.artifact_id or "")  # files in the run's code snapshot
        _add_live_progress(d, job, state, now)
        out.append(d)
    return _json_response(out)


def _add_live_progress(d: dict[str, Any], job: JobRecord, state: ManagerState, now: float) -> None:
    """Merge a running job's in-memory progress into its JSON: stall time, and
    once a metric has arrived this session, its step, pace and time left."""
    if job.status != "running":
        return
    run = state.runs.get((job.experiment_id, job.run_id))
    if run is None:
        return
    stall = _stall_seconds(run, now)
    d["stall_seconds"] = stall
    d["stalled"] = stall >= MANAGER_STALL_THRESHOLD_SECONDS
    if run.last_step is not None:
        d["last_step"] = run.last_step
        d["step_age_seconds"] = max(0.0, now - run.last_step_time)
        d["step_seconds"] = run.step_seconds
        d["avg_step_seconds"] = run.avg_step_seconds
        d["total_steps"] = run.total_steps
        d["eta_seconds"] = run.eta_seconds(now)


@routes.get("/api/experiments/{experiment_id}/download")
async def handle_download_experiment(request: web.Request) -> web.StreamResponse:
    """Stream experiment directory as a ``.tar.gz`` download.

    Returns 404 if the experiment is not found or its directory does not
    exist on disk.
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    experiment_id = request.match_info["experiment_id"]

    # Verify experiment exists in DB
    exp = await get_experiment(db, experiment_id)
    if exp is None:
        return _not_found("experiment")

    # Locate experiment directory on disk
    mlsweep_dir: Path = request.config_dict[DIR_KEY]
    exp_dir = mlsweep_dir / "experiments" / experiment_id

    if not exp_dir.is_dir():
        return _not_found("experiment")

    # Stream tar.gz via subprocess to avoid blocking the event loop
    response = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "application/gzip",
            "Content-Disposition": (
                f'attachment; filename="{experiment_id}.tar.gz"'
            ),
        },
    )
    await response.prepare(request)

    proc = await asyncio.create_subprocess_exec(
        "tar", "czf", "-", "-C", str(exp_dir), ".",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,  # never read, so a pipe could fill and stall tar
    )

    assert proc.stdout is not None
    finished = False
    try:
        while True:
            chunk = await proc.stdout.read(65536)
            if not chunk:
                break
            await response.write(chunk)
        finished = True
    finally:
        if not finished:
            proc.kill()
        rc = await proc.wait()
    if rc != 0:
        # The 200 is already sent.  Drop the connection instead of ending the
        # stream, so the client sees a broken download, not a short archive.
        print(f"WARN: tar of experiment {experiment_id} exited {rc}; download aborted", file=sys.stderr)
        if request.transport is not None:
            request.transport.close()
        return response
    await response.write_eof()
    return response


# ── Jobs ───────────────────────────────────────────────────────────────────────


@routes.get("/api/jobs")
async def handle_list_jobs(request: web.Request) -> web.Response:
    """List jobs.

    Query params:
      - experiment_id: filter by experiment
      - campaign: only jobs of experiments in this campaign
      - status: filter by status (default: 'pending')
      - limit: max number of results
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    experiment_id = request.query.get("experiment_id")
    campaign = request.query.get("campaign")
    status = _status_param(request, "pending")
    limit = _limit_param(request)

    if experiment_id:
        jobs = await list_jobs_by_experiment(db, experiment_id, status=status)  # type: ignore[arg-type]
        if limit is not None:
            jobs = jobs[:limit]
    elif status == "pending":
        jobs = await list_pending_jobs(db, limit=limit, campaign=campaign)
    else:
        jobs = await list_jobs_by_status(db, status, limit=limit, campaign=campaign)  # type: ignore[arg-type]

    code_files = await snapshot_file_counts(db, (j.artifact_id for j in jobs))
    state: ManagerState = request.config_dict[STATE_KEY]
    now = time.time()
    out: list[dict[str, Any]] = []
    for j in jobs:
        d = {**vars(j), "code_files": code_files.get(j.artifact_id or "")}
        _add_live_progress(d, j, state, now)  # running jobs: the same progress fields as the experiment's job list
        out.append(d)
    return _json_response(out)


@routes.get("/api/runs")
async def handle_find_runs(request: web.Request) -> web.Response:
    """Find runs by ID, across experiments and statuses.

    Query params:
      - run_id: required, the run ID to find
      - experiment_id: only runs in this experiment
      - campaign: only runs of experiments in this campaign
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    run_id = request.query.get("run_id")
    if not run_id:
        return _error_response("'run_id' is required")
    jobs = await list_jobs_by_run_id(
        db, run_id, experiment_id=request.query.get("experiment_id"), campaign=request.query.get("campaign")
    )
    return _json_response([dict(vars(j)) for j in jobs])


@routes.post("/api/jobs")
async def handle_insert_job(request: web.Request) -> web.Response:
    """Insert a single job."""
    state: ManagerState = request.config_dict[STATE_KEY]

    body = await _json_body(request)

    run_id = body.get("run_id")
    experiment_id = body.get("experiment_id")
    if not run_id or not experiment_id:
        return _error_response("'run_id' and 'experiment_id' are required")
    if (problem := _api_job_problem(body)) is not None:
        return _error_response(problem)

    try:
        job = await state.db_writer.insert_job(
            run_id=run_id,
            experiment_id=experiment_id,
            priority=body.get("priority", 0),
            command=body.get("command", []),
            combo=body.get("combo"),
            env=body.get("env"),
            status=body.get("status", "pending"),
            gpus_per_run=body.get("gpus_per_run", 1),
            nodes_per_run=body.get("nodes_per_run", 1),
            set_dist_env=body.get("set_dist_env", False),
            run_from=body.get("run_from"),
            return_files=body.get("return_files"),
            files=body.get("files"),
            max_retries=body.get("max_retries", 2),
            artifact_id=body.get("artifact_id"),
            setup_command=body.get("setup_command"),
        )
    except ValueError as exc:
        return _error_response(str(exc))
    except sqlite3.IntegrityError as exc:
        return _job_insert_refused(exc)

    state.request_schedule()
    await _record(request, job.experiment_id, [job.run_id], "submitted")

    return _json_response(job, status=201)


def _api_job_problem(job: Any) -> str | None:
    """Why a job from a client cannot be inserted, beyond the DB's own checks.

    Only the scheduler puts a job in dispatched or running: inserted that way
    it would be on no worker and could never finish.  An empty command would
    only fail on the worker.
    """
    if not isinstance(job, dict):
        return "each job must be a JSON object"
    if job.get("status") in ("dispatched", "running"):
        return "a job is inserted 'pending' (or already finished); the scheduler starts it"
    command = job.get("command")
    if command is None or (isinstance(command, (str, list)) and not (command.strip() if isinstance(command, str) else command)):
        return "'command' must not be empty"
    return None


@routes.post("/api/jobs/bulk")
async def handle_insert_jobs_bulk(request: web.Request) -> web.Response:
    """Insert multiple jobs in a single transaction."""
    state: ManagerState = request.config_dict[STATE_KEY]

    try:
        body = await _request_json(request)
    except ValueError:
        return _error_response("invalid JSON body")

    jobs_data = body if isinstance(body, list) else body.get("jobs") if isinstance(body, dict) else None

    if not jobs_data or not isinstance(jobs_data, list):
        return _error_response("provide a JSON array of job objects")
    if (problem := next(filter(None, map(_api_job_problem, jobs_data)), None)) is not None:
        return _error_response(problem)

    try:
        records = await state.db_writer.insert_jobs_bulk(jobs_data)
    except ValueError as exc:
        return _error_response(str(exc))
    except sqlite3.IntegrityError as exc:
        return _job_insert_refused(exc)

    state.request_schedule()
    await state.db_writer.add_run_events(
        [RunEvent(r.experiment_id, r.run_id, "submitted", _source(request)) for r in records])

    return _json_response(records, status=201)


@routes.post("/api/experiments/{experiment_id}/jobs/bulk")
async def handle_create_experiment_with_jobs(request: web.Request) -> web.Response:
    """Create (or update) an experiment and insert its jobs atomically.

    Either the experiment row and every job land, or nothing does.  A duplicate
    run_id inside the experiment aborts the whole submission with 409.
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    experiment_id = request.match_info["experiment_id"]
    try:
        experiment_id = _sanitize_experiment_id(experiment_id)
    except ValueError as exc:
        return _error_response(str(exc), status=400)

    body = await _json_body(request)

    jobs = body.get("jobs")
    if not isinstance(jobs, list) or not jobs or not all(isinstance(job, dict) for job in jobs):
        return _error_response("'jobs' must be a non-empty array of job objects")
    for job in jobs:
        job["experiment_id"] = experiment_id
    if (problem := next(filter(None, map(_api_job_problem, jobs)), None)) is not None:
        return _error_response(problem)

    if body.get("optimize") is not None:
        return _error_response("a Bayesian sweep is created without jobs; the manager chooses them")
    fields = await _experiment_fields(request, db, body, experiment_id)
    if isinstance(fields, web.Response):
        return fields
    try:
        exp, records = await state.db_writer.create_experiment_with_jobs(jobs=jobs, **fields)
    except ValueError as exc:
        return _error_response(str(exc))
    except sqlite3.IntegrityError:
        return _error_response(
            "duplicate run_id in this experiment (run names must be unique per "
            "experiment); nothing was created — fix the sweep's names and resubmit",
            status=409,
        )

    state.request_schedule()
    await _record(request, experiment_id, [r.run_id for r in records], "submitted",
                  f"with {len(records)} run(s) in this submission")
    return _json_response({"experiment": exp, "jobs": records}, status=201)


@routes.get("/api/jobs/pending")
async def handle_list_pending_jobs(request: web.Request) -> web.Response:
    """List pending jobs, optionally filtered by experiment and campaign."""
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    experiment_id = request.query.get("experiment_id")
    limit = _limit_param(request)
    jobs = await list_pending_jobs(
        db, experiment_id=experiment_id, limit=limit, campaign=request.query.get("campaign"),
    )
    return _json_response(jobs)


@routes.get("/api/jobs/{run_id}")
async def handle_get_job(request: web.Request) -> web.Response:
    """Get a single job by run_id and experiment_id."""
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    run_id = request.match_info["run_id"]
    experiment_id = request.query.get("experiment_id", "")
    job = await get_job(db, run_id, experiment_id)
    if job is None:
        return _not_found("job")
    return _json_response(job)


@routes.put("/api/jobs/{run_id}/status")
async def handle_update_job_status(request: web.Request) -> web.Response:
    """Update a job's status (and optionally other fields)."""
    state: ManagerState = request.config_dict[STATE_KEY]
    run_id = request.match_info["run_id"]
    body = await _json_body(request)

    status = body.get("status")
    if not status:
        return _error_response("'status' is required")
    experiment_id = body.get("experiment_id", "")
    if not experiment_id:
        return _error_response("'experiment_id' is required")

    if status not in JOB_STATUSES:
        return _error_response(f"'status' must be one of {list(JOB_STATUSES)}")
    if status in ACTIVE_JOB_STATUSES:
        return _error_response("only the scheduler dispatches jobs", status=400)

    # Only result columns may be set alongside the status.
    kwargs = {k: v for k, v in body.items() if k in ("exit_code", "elapsed")}
    if any(v is not None and not _is_number(v) for v in kwargs.values()):
        return _error_response("'exit_code' and 'elapsed' must be finite numbers")

    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    async with state.lock:
        # A job in flight must be cancelled instead, so its worker stops it.
        job = await state.db_writer.update_job_status(
            run_id, experiment_id, status,
            only_from=("pending", *FINISHED_JOB_STATUSES), **kwargs,
        )
        if job is None:
            if await get_job(db, run_id, experiment_id) is None:
                return _not_found("job")
            return _error_response("job is in flight; cancel it instead", status=409)
        await _check_experiments_complete_locked(db, state, {experiment_id})
    state.request_schedule()
    await _record(request, experiment_id, [run_id], "marked", status)

    # Broadcast event
    _broadcast_experiment_event(
        request, job.experiment_id, "job_updated",
        run_id=run_id, status=status,
    )

    return _json_response(job)


@routes.put("/api/jobs/{run_id}/priority")
async def handle_update_job_priority(request: web.Request) -> web.Response:
    """Update a pending job's priority."""
    state: ManagerState = request.config_dict[STATE_KEY]
    run_id = request.match_info["run_id"]
    body = await _json_body(request)

    priority = body.get("priority")
    if not _is_number(priority):
        return _error_response("'priority' (a finite number) is required")
    experiment_id = body.get("experiment_id", "")
    if not experiment_id:
        return _error_response("'experiment_id' is required")

    # Update in DB — the scheduler reads pending jobs (ordered by priority)
    # straight from the DB, so this takes effect on the next pass.
    job = await state.db_writer.update_job_priority(run_id, experiment_id, priority)
    if job is None:
        return _not_found("job")

    state.request_schedule()
    await _record(request, experiment_id, [run_id], "priority", str(priority))

    # Broadcast event
    _broadcast_experiment_event(
        request, job.experiment_id, "priority_changed",
        run_id=run_id, priority=priority,
    )

    return _json_response(job)


@routes.put("/api/jobs/{run_id}/label")
async def handle_update_job_label(request: web.Request) -> web.Response:
    """Set or clear a job's human-readable label."""
    state: ManagerState = request.config_dict[STATE_KEY]
    run_id = request.match_info["run_id"]
    body = await _json_body(request)
    experiment_id = body.get("experiment_id", "")
    if not experiment_id:
        return _error_response("'experiment_id' is required")
    label = body.get("label")
    if label is not None:
        if not isinstance(label, str):
            return _error_response("'label' must be a string or null")
        label = label.strip() or None
    job = await state.db_writer.update_job_label(run_id, experiment_id, label)
    if job is None:
        return _not_found("job")
    await _record(request, experiment_id, [run_id], "renamed", label or "name cleared")
    _broadcast_experiment_event(
        request, job.experiment_id, "job_updated",
        run_id=run_id, label=label,
    )
    return _json_response(job)


@routes.post("/api/jobs/{run_id}/cancel")
async def handle_cancel_job(request: web.Request) -> web.Response:
    """Cancel a job (pending or running) via the unified cancel path."""
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    run_id = request.match_info["run_id"]
    experiment_id = request.query.get("experiment_id", "")

    job = await get_job(db, run_id, experiment_id)
    if job is None:
        return _not_found("job")

    # One path stops any in-flight run on its worker, marks the row cancelled,
    # and broadcasts job_done. Works whether the job is pending or running.
    async with state.lock:
        await cancel_runs_locked(db, state, [(experiment_id, run_id)], source=_source(request))

    updated = await get_job(db, run_id, experiment_id)
    return _json_response(updated if updated is not None else job)


@routes.post("/api/jobs/{run_id}/reschedule")
async def handle_reschedule_job(request: web.Request) -> web.Response:
    """Restart an in-flight job elsewhere, or choose where a pending one starts.

    Accepts JSON: {"worker_id": str, "gpus": [int, ...]}, both optional.  An
    in-flight run is stopped and put back to pending without spending a retry
    (it restarts from scratch, or from its checkpoint if the script resumes).
    With *worker_id* the job is pinned there: its next dispatch takes those
    GPUs from the worker's pool, filling up to ``gpus_per_run`` with the least
    busy others, and ignores the worker's jobs-per-GPU cap.  Without it, the
    scheduler places it as usual.  Multi-node jobs cannot be pinned.
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    run_id = request.match_info["run_id"]
    experiment_id = request.query.get("experiment_id", "")
    body = await _json_body(request)

    worker_id = body.get("worker_id")
    gpus = body.get("gpus") or []
    if worker_id is not None and not isinstance(worker_id, str):
        return _error_response("'worker_id' must be a string")
    if not (isinstance(gpus, list) and all(isinstance(g, int) and not isinstance(g, bool) for g in gpus)):
        return _error_response("'gpus' must be a list of GPU indices")
    if gpus and worker_id is None:
        return _error_response("'gpus' needs a 'worker_id'")

    async with state.lock:
        # Re-read it under the lock: it may have finished between the request
        # arriving and the scheduler letting us in.  A pin for a finished job
        # would otherwise be used by its next retry much later.
        job = await get_job(db, run_id, experiment_id)
        if job is None:
            return _not_found("job")
        if job.status not in ("pending", "dispatched", "running"):
            return _error_response(
                f"job is {job.status}; only pending and in-flight jobs can be rescheduled", status=409)
        key = (job.experiment_id, run_id)
        pin: Pin | None = None
        if worker_id is not None:
            if job.nodes_per_run > 1:
                return _error_response("a multi-node job cannot be pinned to one worker")
            wc = state.workers.get(worker_id)
            if wc is None or wc.status != "connected":
                return _error_response(f"worker {worker_id} is not connected", status=409)
            if not set(gpus) <= set(wc.gpus):
                return _error_response(f"GPUs {sorted(set(gpus) - set(wc.gpus))} are not in {worker_id}'s pool")
            if not_usable := sorted(set(gpus) - set(wc.usable_gpus)):
                return _error_response(f"GPUs {not_usable} on {worker_id} have not passed the health probe",
                                       status=409)
            if len(set(gpus)) > job.gpus_per_run:
                return _error_response(f"the job uses {job.gpus_per_run} GPU(s)")
            occ = state.occupancy(wc)
            # The run's own GPUs free up when it is requeued below.
            for g in (state.runs[key].nodes.get(worker_id, ()) if key in state.runs else ()):
                if g in occ:
                    occ[g] -= 1
            chosen = sorted(set(gpus))
            others = sorted((g for g in wc.usable_gpus if g not in chosen), key=lambda g: occ[g])
            chosen += others[:job.gpus_per_run - len(chosen)]
            if len(chosen) < job.gpus_per_run:
                return _error_response(f"{worker_id} has only {len(wc.usable_gpus)} usable GPU(s) in its pool")
            pin = Pin(worker_id=worker_id, gpus=sorted(chosen))
        requeued = key in state.runs
        if requeued:
            await requeue_runs_locked(
                db, state, [key], lost=False, source=_source(request),
                why=f"rescheduled to {pin.worker_id} GPUs {','.join(map(str, pin.gpus))}" if pin else "rescheduled")
        elif pin is not None:
            await _record(request, job.experiment_id, [run_id], "pinned",
                          f"starts next on {pin.worker_id} GPUs {','.join(map(str, pin.gpus))}")
        if pin is not None:
            state.pins[key] = pin
        else:
            state.pins.pop(key, None)
        state.request_schedule()
    return _json_response({
        "run_id": run_id, "experiment_id": job.experiment_id, "requeued": requeued,
        "pinned": {"worker_id": pin.worker_id, "gpus": pin.gpus} if pin else None,
    })


@routes.post("/api/jobs/{run_id}/retry")
async def handle_retry_job(request: web.Request) -> web.Response:
    """Retry a finished job: reset it to pending with a fresh retry budget.

    Only jobs in a terminal state (``failed``, ``cancelled``, ``done``)
    can be retried.  Running or pending jobs return 409 Conflict.
    ``max_retries`` does not apply here.  It only caps automatic retries.
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    run_id = request.match_info["run_id"]
    experiment_id = request.query.get("experiment_id", "")

    # The lock serializes this with purge/move, which check that a run is
    # finished and then act on it; otherwise a retry could land between the
    # check and the purge and be deleted (or moved) as the old run.
    async with state.lock:
        job = await state.db_writer.retry_job(run_id, experiment_id)
        if job is None:
            current = await get_job(db, run_id, experiment_id)
            if current is None:
                return _not_found("job")
            return _error_response(
                f"job is {current.status}; only finished jobs can be retried", status=409,
            )

    await _record(request, job.experiment_id, [run_id], "retried")
    # Broadcast event
    _broadcast_experiment_event(
        request, job.experiment_id, "job_retried", run_id=run_id,
    )

    state.request_schedule()
    return _json_response(job)


@routes.delete("/api/experiments/{experiment_id}/jobs/{run_id}")
async def handle_delete_job(request: web.Request) -> web.Response:
    """Cancel a job by experiment_id and run_id via the unified cancel path.

    Handles pending and running jobs identically: any in-flight run is stopped
    on its worker (freeing its GPUs), the row is marked 'cancelled', and
    job_done is broadcast.
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    experiment_id = request.match_info["experiment_id"]
    run_id = request.match_info["run_id"]

    job = await get_job(db, run_id, experiment_id)
    if job is None or job.experiment_id != experiment_id:
        return _not_found("job")

    async with state.lock:
        await cancel_runs_locked(db, state, [(experiment_id, run_id)], source=_source(request))

    updated = await get_job(db, run_id, experiment_id)
    return _json_response(updated if updated is not None else job)


def _run_ids_from(body: dict[str, Any]) -> list[str] | None:
    ids = body.get("run_ids")
    if not isinstance(ids, list) or not ids or not all(isinstance(i, str) and i for i in ids):
        return None
    return list(dict.fromkeys(ids))


async def _not_finished(
    db: aiosqlite.Connection, state: ManagerState, experiment_id: str, run_ids: list[str],
) -> dict[str, str]:
    """``{run_id: why}`` for runs that do not exist or could still change.  Hold ``state.lock``."""
    statuses = await job_statuses(db, experiment_id, run_ids)
    problems: dict[str, str] = {}
    for rid in run_ids:
        status = statuses.get(rid)
        if status is None:
            problems[rid] = f"{rid}: no such run in {experiment_id}"
        elif status not in FINISHED_JOB_STATUSES or (experiment_id, rid) in state.runs:
            problems[rid] = f"{rid}: still {status}; cancel it first"
    return problems


def _run_conflict(problems: dict[str, str]) -> web.Response:
    return _json_response({"error": "; ".join(problems.values()), "problems": list(problems.values())}, status=409)


@routes.post("/api/experiments/{experiment_id}/jobs/move")
async def handle_move_jobs(request: web.Request) -> web.Response:
    """Move runs to another experiment, with their metrics, logs and files.

    Body: ``{"run_ids": [...], "to": TARGET, "after_finish": bool, "create": bool}``.
    Finished and pending runs move now.  A run still dispatched or running is
    refused (409) unless ``after_finish``, which marks it to move when it
    finishes.  ``create`` makes TARGET if it doesn't exist, in the source's
    campaign with its metric, goal and run controls.  Refused (409) if TARGET
    already has a run with one of these IDs.  With ``?campaign=``, both
    experiments must be in that campaign.
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    source = request.match_info["experiment_id"]
    body = await _json_body(request)
    run_ids = _run_ids_from(body)
    target = body.get("to")
    after_finish = body.get("after_finish", False)
    create = body.get("create", False)
    if run_ids is None or not isinstance(target, str) or not target:
        return _error_response("expected {run_ids: [...], to: EXPERIMENT_ID}")
    if not isinstance(after_finish, bool) or not isinstance(create, bool):
        return _error_response("'after_finish' and 'create' must be true or false")
    if target == source:
        return _error_response("source and target are the same experiment")
    try:
        _sanitize_experiment_id(target)
    except ValueError as exc:
        return _error_response(str(exc))
    src_exp, dst_exp = await get_experiment(db, source), await get_experiment(db, target)
    if src_exp is None:
        return _not_found("experiment")
    campaign = request.query.get("campaign")
    if dst_exp is None and not create:
        return _not_found(f"target experiment {target!r}")
    if dst_exp is not None and campaign is not None and dst_exp.campaign != campaign:
        return _wrong_campaign(target, dst_exp.campaign, campaign)

    mlsweep_dir: Path = request.config_dict[DIR_KEY]
    async with state.lock:
        statuses = await job_statuses(db, source, run_ids)
        taken = await job_statuses(db, target, run_ids) if dst_exp is not None else {}

        def _dirs_taken() -> set[str]:
            return {rid for rid in run_ids if _run_dir_exists(mlsweep_dir, target, rid)}
        dirs_taken = await asyncio.to_thread(_dirs_taken)
        problems: dict[str, str] = {}
        now: list[str] = []
        later: list[str] = []
        for rid in run_ids:
            status = statuses.get(rid)
            if status is None:
                problems[rid] = f"{rid}: no such run in {source}"
            elif rid in taken:
                problems[rid] = f"{rid}: {target} already has a run with this ID"
            elif rid in dirs_taken:
                problems[rid] = f"{rid}: {target} already has files for a run with this ID"
            elif status in ("dispatched", "running") or (source, rid) in state.runs:
                if after_finish:
                    later.append(rid)
                else:
                    problems[rid] = f"{rid}: still {status}; move it when it finishes (after_finish), or cancel it"
            else:
                now.append(rid)
        if problems:
            return _run_conflict(problems)
        created = False
        if dst_exp is None:
            controls = json.loads(src_exp.controls) if src_exp.controls else None
            if isinstance(controls, dict):
                controls.pop("note", None)
            await state.db_writer.create_experiment(
                experiment_id=target, name=target, campaign=src_exp.campaign, metric=src_exp.metric,
                goal=src_exp.goal, controls=controls or None, note=f"runs moved from {source}")
            created = True
            await _record(request, target, [None], "created", f"by moving runs from {source}")
        moved, failed = await move_runs_locked(state, source, target, now, source_of_move=_source(request))
        marked = await state.db_writer.set_move_to(source, later, target)
        await _record(request, source, marked, "will move", f"to {target} when it finishes")
        await _check_experiments_complete_locked(db, state, {source, target})
    state.request_schedule()
    result: dict[str, Any] = {"moved": moved, "will_move": marked, "from": source, "to": target,
                              "created": created}
    if failed:
        result["files_not_moved"] = failed
    return _json_response(result)


@routes.post("/api/experiments/{experiment_id}/jobs/purge")
async def handle_purge_jobs(request: web.Request) -> web.Response:
    """Delete finished runs for good: rows, metrics, logs and their files.

    Body: ``{"run_ids": [...]}``.  Refused (409) for runs still pending or
    running; cancel them first.
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    experiment_id = request.match_info["experiment_id"]
    run_ids = _run_ids_from(await _json_body(request))
    if run_ids is None:
        return _error_response("expected {run_ids: [...]}")
    if await get_experiment(db, experiment_id) is None:
        return _not_found("experiment")
    mlsweep_dir: Path = request.config_dict[DIR_KEY]
    async with state.lock:
        problems = await _not_finished(db, state, experiment_id, run_ids)
        if problems:
            return _run_conflict(problems)
        purged = await state.db_writer.purge_jobs(experiment_id, run_ids)
        quarantined = await asyncio.to_thread(
            _quarantine_run_dirs, mlsweep_dir, experiment_id, purged)

    def _rm() -> int:
        freed = 0
        for d in quarantined:
            try:
                freed += _dir_size(d)
                shutil.rmtree(d, ignore_errors=True)
            except OSError:
                pass
        return freed
    freed = await asyncio.to_thread(_rm)
    _broadcast_experiment_event(request, experiment_id, "jobs_purged", run_ids=purged)
    await _record(request, experiment_id, purged, "purged")
    return _json_response({"purged": purged, "bytes_freed": freed})


_GC_MIN_AGE = 3600.0     # younger files may be about to be used


def _orphan_dirs(root: Path, orphans: dict[str, Any], active: set[Any], now: float) -> list[dict[str, Any]]:
    """Run directories under *root* whose experiment or run no longer exists."""
    if not root.is_dir():
        return []
    found: list[dict[str, Any]] = []
    runs_of: dict[str, set[str]] = {}
    for e, rid in (*orphans["runs"], *active):
        runs_of.setdefault(e, set()).add(rid)
    for exp_dir in sorted(root.iterdir()):
        if not exp_dir.is_dir() or exp_dir.is_symlink():
            continue
        if exp_dir.name not in orphans["experiments"]:
            if now - exp_dir.stat().st_mtime > _GC_MIN_AGE:
                found.append({"path": f"experiments/{exp_dir.name}", "reason": "experiment deleted",
                              "bytes": _dir_size(exp_dir)})
            continue
        # A run ID with a "/" is a nested directory: its parents are not runs,
        # and must not be taken for deleted ones.
        runs = runs_of.get(exp_dir.name, set())
        parents = {"/".join(parts[:i]) for parts in (r.split("/") for r in runs)
                   for i in range(1, len(parts))}
        stack = [(d, d.name) for d in sorted(exp_dir.iterdir())]
        while stack:
            run_dir, rel = stack.pop(0)
            if rel in runs or not run_dir.is_dir() or run_dir.is_symlink():
                continue
            if rel in parents:
                stack.extend((d, f"{rel}/{d.name}") for d in sorted(run_dir.iterdir()))
            elif now - run_dir.stat().st_mtime > _GC_MIN_AGE:
                found.append({"path": f"experiments/{exp_dir.name}/{rel}",
                              "reason": "run deleted", "bytes": _dir_size(run_dir)})
    return found


def _orphan_archives(art_dir: Path, orphans: dict[str, Any], now: float) -> list[dict[str, Any]]:
    """Code archives under *art_dir* that no run uses."""
    if not art_dir.is_dir():
        return []
    unreferenced = {a["artifact_id"] for a in orphans["artifacts"]}
    found: list[dict[str, Any]] = []
    for f in sorted(art_dir.iterdir()):
        if not f.name.endswith(".tar.gz") or not f.is_file():
            continue
        aid = f.name[: -len(".tar.gz")]
        untracked = aid not in orphans["known_artifacts"] and aid not in orphans["referenced_artifacts"]
        if aid in unreferenced or (untracked and now - f.stat().st_mtime > _GC_MIN_AGE):
            found.append({"path": f"artifacts/{f.name}", "reason": "code archive no run uses",
                          "bytes": f.stat().st_size})
    return found


def _gc_scan(mlsweep_dir: Path, orphans: dict[str, Any], active: set[Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    now = time.time()
    return (_orphan_dirs(mlsweep_dir / "experiments", orphans, active, now),
            _orphan_archives(mlsweep_dir / "artifacts", orphans, now))


@routes.post("/api/gc")
async def handle_gc(request: web.Request) -> web.Response:
    """Find (and with ``{"dry_run": false}``, remove) what nothing refers to.

    * run directories of experiments or runs that no longer exist;
    * database rows (metrics, logs, run nodes) whose run is gone;
    * uploaded code archives and snapshots no run uses, older than an hour, and
      stored file contents no remaining snapshot lists.

    A real run then compacts the database file (VACUUM).  The default is a dry
    run that changes nothing.
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    try:
        body = await request.json() if request.can_read_body else {}
    except Exception:
        return _error_response("invalid JSON body")
    if not isinstance(body, dict):
        body = {}
    dry_run = bool(body.get("dry_run", True))
    mlsweep_dir: Path = request.config_dict[DIR_KEY]

    # A dry run changes nothing, so it does not hold up the scheduler.  A real
    # one keeps the lock until it has deleted: a run moved in meanwhile would
    # look like an orphan, since moving keeps a directory's old mtime.
    from mlsweep._manager_code import object_gc_plan, remove_objects

    guard: AsyncContextManager[Any] = contextlib.nullcontext() if dry_run else state.lock
    async with guard:
        orphans = await find_orphans(db, artifact_min_age=_GC_MIN_AGE)
        active = set(state.runs)
        dirs, files = await asyncio.to_thread(_gc_scan, mlsweep_dir, orphans, active)
        objects = await object_gc_plan(db, mlsweep_dir, {a["artifact_id"] for a in orphans["artifacts"]},
                                       min_age=_GC_MIN_AGE, now=time.time())
        object_bytes = sum(size for _, size in objects)
        plan = {
            "dry_run": dry_run,
            "directories": dirs,
            "artifact_files": files,
            "objects": {"count": len(objects), "bytes": object_bytes},
            "database": orphans["rows"],
            "artifact_rows": len(orphans["artifacts"]),
            "bytes": sum(item["bytes"] for item in dirs + files) + object_bytes,
        }
        if dry_run:
            return _json_response(plan)
        deleted_rows = await state.db_writer.delete_orphans([a["artifact_id"] for a in orphans["artifacts"]])
        await asyncio.to_thread(remove_objects, mlsweep_dir, [h for h, _ in objects], min_age=_GC_MIN_AGE)

        def _delete() -> int:
            n = 0
            for item in dirs + files:
                try:
                    p = Path(_resolve_safe_subpath(mlsweep_dir, item["path"]))
                except ValueError:
                    continue
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                    n += 1
                elif p.is_file():
                    p.unlink(missing_ok=True)
                    n += 1
            return n
        removed = await asyncio.to_thread(_delete)
    await state.db_writer.vacuum()
    plan["removed_paths"] = removed
    plan["deleted_rows"] = deleted_rows
    return _json_response(plan)


@routes.patch("/api/experiments/{experiment_id}/jobs/{run_id}")
async def handle_patch_job(request: web.Request) -> web.Response:
    """Update a job's priority (reorder).

    Accepts JSON: {priority: int}.  Updates the DB and re-sorts the in-memory
    pending list if the job is pending.
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    experiment_id = request.match_info["experiment_id"]
    run_id = request.match_info["run_id"]

    body = await _json_body(request)

    priority = body.get("priority")
    if not _is_number(priority):
        return _error_response("'priority' (a finite number) is required")

    # Verify job exists and belongs to experiment
    job = await get_job(db, run_id, experiment_id)
    if job is None:
        return _not_found("job")
    if job.experiment_id != experiment_id:
        return _not_found("job")

    # Update priority in DB (works for any status). The scheduler reads pending
    # jobs ordered by priority from the DB, so this re-orders the next pass.
    job = await state.db_writer.update_job_priority(run_id, experiment_id, priority)
    if job is None:
        return _error_response("failed to update priority", status=500)

    state.request_schedule()

    # Broadcast event
    _broadcast_experiment_event(
        request, experiment_id, "priority_changed",
        run_id=run_id, priority=priority,
    )

    return _json_response(job)


# ── Job sub-resources ──────────────────────────────────────────────────────────


@routes.get("/api/experiments/{experiment_id}/jobs/{run_id}/metrics")
async def handle_get_job_metrics(request: web.Request) -> web.Response:
    """Return all logged metrics for a job as JSONL (one row per step)."""
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    experiment_id = request.match_info["experiment_id"]
    run_id = request.match_info["run_id"]
    rows = await get_metrics_for_run(db, run_id, experiment_id)
    if not rows:
        return await _nothing_logged(db, run_id, experiment_id, "metrics")
    jsonl = "\n".join(_json_dumps(row) for row in rows)
    return web.Response(text=jsonl, content_type="text/plain")


async def _nothing_logged(db: aiosqlite.Connection, run_id: str, experiment_id: str, what: str) -> web.Response:
    """404 for a run that does not exist; for one that logged nothing yet, an
    empty 200 whose ``X-Mlsweep-Note`` says so (the body stays valid JSONL/text)."""
    if await get_job(db, run_id, experiment_id) is None:
        return _not_found("job")
    return web.Response(text="", content_type="text/plain",
                        headers={"X-Mlsweep-Note": f"no {what} logged yet", "X-Log-Seq": "0"})


@routes.get("/api/experiments/{experiment_id}/jobs/{run_id}/logs")
async def handle_get_job_log(request: web.Request) -> web.Response:
    """Return training log for a job from the database."""
    db = request.config_dict[DB_KEY]
    experiment_id = request.match_info["experiment_id"]
    run_id = request.match_info["run_id"]

    # The text and its offset come from one statement, so they are a consistent
    # snapshot even while a worker appends more log chunks.
    text, seq = await get_logs_with_seq_for_run(db, run_id, experiment_id)
    if not text:
        return await _nothing_logged(db, run_id, experiment_id, "output")

    # The client follows the live WebSocket at the same time.  Telling it the
    # offset this snapshot ends at lets it discard live chunks already included
    # (and append only the newer ones) instead of duplicating or reordering them.
    return web.Response(text=text, content_type="text/plain", headers={"X-Log-Seq": str(seq)})


@routes.get("/api/experiments/{experiment_id}/jobs/{run_id}/artifacts")
async def handle_list_job_artifacts(request: web.Request) -> web.Response:
    """List files in a job's artifacts/ directory, recursively.

    Returns a JSON array of ``{path, size, modified, kind}`` objects sorted by path.
    Returns an empty array if the artifacts directory does not exist.
    """
    experiment_id = request.match_info["experiment_id"]
    run_id = request.match_info["run_id"]

    mlsweep_dir: Path = request.config_dict[DIR_KEY]
    artifacts_dir = mlsweep_dir / "experiments" / experiment_id / run_id / "artifacts"

    return _json_response(await asyncio.to_thread(_list_artifacts, artifacts_dir))


def _list_artifacts(artifacts_dir: Path) -> list[dict[str, Any]]:
    """``{path, size, modified, kind}`` for each file under *artifacts_dir*,
    sorted by path.  *kind* is ``_file_kinds.sniff_kind``'s."""
    if not artifacts_dir.is_dir():
        return []
    files = []
    for p in sorted(artifacts_dir.rglob("*")):
        if p.is_file():
            stat = p.stat()
            rel = p.relative_to(artifacts_dir).as_posix()
            files.append({
                "path": rel,
                "size": stat.st_size,
                "modified": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
                "kind": sniff_kind(rel, p, stat),
            })
    return files


@routes.get("/api/experiments/{experiment_id}/jobs/{run_id}/artifacts.zip")
async def handle_zip_job_artifacts(request: web.Request) -> web.StreamResponse:
    """Serve a zip of all artifact files for a single run."""
    experiment_id = request.match_info["experiment_id"]
    run_id = request.match_info["run_id"]
    mlsweep_dir: Path = request.config_dict[DIR_KEY]
    artifacts_dir = mlsweep_dir / "experiments" / experiment_id / run_id / "artifacts"
    if not artifacts_dir.is_dir():
        return _error_response("no artifacts", status=404)
    loop = asyncio.get_running_loop()
    return await _serve_temp_zip(
        request, lambda tmp_path: loop.run_in_executor(None, _zip_directory, tmp_path, artifacts_dir),
        f"{run_id[:12]}-artifacts.zip",
    )


@routes.get("/api/experiments/{experiment_id}/artifacts.zip")
async def handle_zip_experiment_artifacts(request: web.Request) -> web.StreamResponse:
    """Serve a zip of all artifact files for every run in an experiment."""
    experiment_id = request.match_info["experiment_id"]
    mlsweep_dir: Path = request.config_dict[DIR_KEY]
    exp_dir = mlsweep_dir / "experiments" / experiment_id
    if not exp_dir.is_dir():
        return _error_response("no experiment artifacts", status=404)
    run_ids = [j.run_id for j in await list_jobs_by_experiment(request.config_dict[DB_KEY], experiment_id)]
    loop = asyncio.get_running_loop()
    return await _serve_temp_zip(
        request, lambda tmp_path: loop.run_in_executor(None, _zip_experiment_artifacts, tmp_path, exp_dir, run_ids),
        f"{experiment_id[:16]}-artifacts.zip",
    )


async def _zip_per_run(
    request: web.Request,
    fetch: Callable[[Any, str, str], Awaitable[str | None]],
    ext: str,
    label: str,
) -> web.StreamResponse:
    """Serve a zip with one ``<run_id>.<ext>`` entry per run that has content.

    Entries are fetched one at a time and deflated off the event loop.
    """
    experiment_id = request.match_info["experiment_id"]
    db = request.config_dict[DB_KEY]

    jobs = await list_jobs_by_experiment(db, experiment_id)
    if not jobs:
        return _error_response(f"no jobs in experiment {experiment_id!r}", status=404)

    async def fill(tmp_path: Any) -> None:
        with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for job in jobs:
                text = await fetch(db, job.run_id, experiment_id)
                if text:
                    await asyncio.to_thread(zf.writestr, f"{job.run_id}.{ext}", text)

    return await _serve_temp_zip(request, fill, f"{experiment_id[:16]}-{label}.zip")


async def _metrics_jsonl(db: Any, run_id: str, experiment_id: str) -> str | None:
    # Like the metrics endpoint: NaN and inf as null, so each line is JSON.
    rows = await get_metrics_for_run(db, run_id, experiment_id)
    return "\n".join(_json_dumps(row) for row in rows) if rows else None


@routes.get("/api/experiments/{experiment_id}/metrics.zip")
async def handle_zip_experiment_metrics(request: web.Request) -> web.StreamResponse:
    """Serve a zip of all metrics files (JSONL) for every run in an experiment."""
    return await _zip_per_run(request, _metrics_jsonl, "jsonl", "metrics")


@routes.get("/api/experiments/{experiment_id}/logs.zip")
async def handle_zip_experiment_logs(request: web.Request) -> web.StreamResponse:
    """Serve a zip of all log files for every run in an experiment."""
    return await _zip_per_run(request, get_logs_for_run, "log", "logs")


@routes.get("/api/experiments/{experiment_id}/jobs/{run_id}/artifacts/{path:.*}")
async def handle_get_job_artifact(request: web.Request) -> web.StreamResponse:
    """Serve a file from a job's artifacts/ directory."""
    experiment_id = request.match_info["experiment_id"]
    run_id = request.match_info["run_id"]
    artifact_path = request.match_info["path"]

    mlsweep_dir: Path = request.config_dict[DIR_KEY]

    try:
        artifacts_root = mlsweep_dir / "experiments" / experiment_id / run_id / "artifacts"
        file_path = Path(_resolve_safe_subpath(artifacts_root, artifact_path))
    except ValueError:
        return _error_response("path traversal denied", status=403)
    except (OSError, TypeError):
        return _error_response("invalid path", status=400)

    if not file_path.is_file():
        return _not_found("artifact file")

    kind = await asyncio.to_thread(lambda: sniff_kind(file_path.name, file_path, file_path.stat()))
    # A job's HTML stays a download: opened, it would read as a page from this site.
    as_text = kind in ("md", "text") and file_path.suffix.lower() not in (".html", ".htm", ".xhtml")
    return web.FileResponse(file_path, headers=untrusted_file_headers(file_path.name, as_text=as_text))


# Summaries keyed by (path, size, mtime): the Compare grid asks for the same
# checkpoint once per run card, and a big pickle takes a moment to walk.
_INSPECT_CACHE: OrderedDict[tuple[str, int, int], dict[str, Any]] = OrderedDict()
_INSPECT_CACHE_SIZE = 64


@routes.get("/api/experiments/{experiment_id}/jobs/{run_id}/artifact-info/{path:.*}")
async def handle_inspect_job_artifact(request: web.Request) -> web.Response:
    """Describe a model or array artifact: tensor names, dtypes, shapes and metadata.

    The file is parsed without torch or numpy and never unpickled for real
    (see ``_inspect_model``).  A 422 means the format is not one it reads.
    """
    mlsweep_dir: Path = request.config_dict[DIR_KEY]
    try:
        root = mlsweep_dir / "experiments" / request.match_info["experiment_id"] / request.match_info["run_id"] / "artifacts"
        file_path = Path(_resolve_safe_subpath(root, request.match_info["path"]))
    except ValueError:
        return _error_response("path traversal denied", status=403)
    except (OSError, TypeError):
        return _error_response("invalid path", status=400)
    try:
        st = file_path.stat()
    except OSError:
        return _not_found("artifact file")
    if not file_path.is_file():
        return _not_found("artifact file")
    return await inspect_file_response(file_path, st)


async def inspect_file_response(file_path: Path, st: os.stat_result) -> web.Response:
    """The ``artifact-info`` answer for *file_path* (whose stat is *st*): its
    summary, cached while the file is unchanged, or a 422 for a format the
    inspector does not read.  The notes tab's ``file-info`` uses it too."""
    key = (str(file_path), st.st_size, st.st_mtime_ns)
    info = _INSPECT_CACHE.get(key)
    if info is None:
        try:
            info = await asyncio.to_thread(inspect_file, file_path)
        except InspectError as exc:
            return _error_response(str(exc), status=422)
        except OSError as exc:
            return _internal_error(exc)
        _INSPECT_CACHE[key] = info
        while len(_INSPECT_CACHE) > _INSPECT_CACHE_SIZE:
            _INSPECT_CACHE.popitem(last=False)
    else:
        _INSPECT_CACHE.move_to_end(key)
    return _json_response(info)


# ── Export (TensorBoard / W&B) ─────────────────────────────────────────────────
#
# Each export covers a scope: one experiment (``/api/experiments/{id}/...`` or
# ``?experiment_id=``), one campaign (``?campaign=``), or every experiment
# (neither).  ``campaign_middleware`` already refuses an experiment id from
# another campaign, so the scope needs no checks of its own.

_MAX_FINISHED_EXPORTS = 20
# How often an in-flight upload checks whether the export was cancelled.
_EXPORT_CANCEL_POLL_SECS = 0.25


class _NoMetrics(Exception):
    """No run in the export scope stored any metrics."""


def _path_part(s: str) -> str:
    """*s* made safe to use as one path component inside a zip."""
    return re.sub(r"[/\\\x00]", "_", s).lstrip(".") or "_"


def _unique_path_parts(items: list[tuple[str, str]]) -> dict[str, str]:
    """Sanitized, unique path components for ``(key, label)`` pairs.

    Distinct labels can sanitize to the same component (``a/b`` and ``a_b``),
    which would merge their folders and silently drop runs.  Colliding later
    ones get a short hash of their key.  Sorted by key, so names are stable.
    """
    used: set[str] = set()
    out: dict[str, str] = {}
    for key, label in sorted(items):
        base = _path_part(label)
        candidate = base
        if candidate in used:
            suffix = hashlib.blake2b(key.encode(), digest_size=4).hexdigest()
            candidate = f"{base}_{suffix}"
            n = 2
            while candidate in used:
                candidate = f"{base}_{suffix}_{n}"
                n += 1
        used.add(candidate)
        out[key] = candidate
    return out


def _job_combo(job: Any) -> dict[str, Any]:
    try:
        combo = json.loads(job.combo or "{}")
    except json.JSONDecodeError:
        return {}
    return combo if isinstance(combo, dict) else {}


async def _export_scope(request: web.Request) -> ExportScope | web.Response:
    """The request's scope, or a 404."""
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    experiment_id = request.match_info.get("experiment_id") or request.query.get("experiment_id")
    campaign = request.query.get("campaign")
    if experiment_id:
        exp = await get_experiment(db, experiment_id)
        if exp is None or (campaign is not None and exp.campaign != campaign):
            return _not_found("experiment")
        exps = [(exp.experiment_id, exp.name, exp.campaign)]
        kind = "experiment"
    else:
        exps = [(e["experiment_id"], e["name"], e["campaign"])
                for e in await list_experiments_with_counts(db, campaign=campaign)]
        kind = "campaign" if campaign else "all"
    labels = experiment_labels([(i, name or i) for i, name, _ in exps])
    return ExportScope(kind=kind, campaign=campaign, experiment_id=experiment_id,
                       experiments=labels, campaign_of={i: c for i, _, c in exps})


async def _scope_jobs(request: web.Request, scope: ExportScope, only_done: bool) -> list[Any]:
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    jobs: list[Any] = []
    for experiment_id in scope.experiments:
        jobs += await list_jobs_by_experiment(db, experiment_id, "done" if only_done else None)
    return jobs


def _only_done(request: web.Request, body: Any = None) -> bool:
    """``?only_done=1`` or ``"only_done": true`` in the JSON body keeps succeeded runs."""
    return (request.query.get("only_done") in ("1", "true")
            or bool(isinstance(body, dict) and body.get("only_done")))


@routes.get("/api/experiments/{experiment_id}/tensorboard.zip")
@routes.get("/api/export/tensorboard.zip")
async def handle_export_tensorboard(request: web.Request) -> web.StreamResponse:
    """Serve metrics as TensorBoard event files, one directory per run.

    Runs sit under ``EXPERIMENT/RUN/``, with a ``CAMPAIGN/`` level on top when
    the export spans campaigns.  Each run's combo goes to the HParams dashboard.
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    scope = await _export_scope(request)
    if isinstance(scope, web.Response):
        return scope
    jobs = await _scope_jobs(request, scope, _only_done(request))
    if not jobs:
        return _error_response("no jobs", status=404)
    loop = asyncio.get_running_loop()
    campaign_parts = (_unique_path_parts([(c, c) for c in scope.campaigns])
                      if scope.kind == "all" else {})
    experiment_parts = _unique_path_parts(list(scope.experiments.items()))
    runs_by_experiment: dict[str, list[str]] = {}
    for job in jobs:
        runs_by_experiment.setdefault(job.experiment_id, []).append(job.run_id)
    run_parts = {eid: _unique_path_parts([(r, r) for r in rids])
                 for eid, rids in runs_by_experiment.items()}

    def folder(job: Any) -> str:
        parts = [experiment_parts[job.experiment_id], run_parts[job.experiment_id][job.run_id]]
        if scope.kind == "all":
            parts.insert(0, campaign_parts[scope.campaign_of[job.experiment_id]])
        return "/".join(parts)

    async def fill(tmp_path: Any) -> None:
        wrote = False
        with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for job in jobs:
                rows = await get_metrics_for_run(db, job.run_id, job.experiment_id)
                if not rows:
                    continue
                wrote = True
                start = (job.start_time or job.submit_time).timestamp()
                end = job.finish_time.timestamp() if job.finish_time else None
                path = f"{folder(job)}/{tfevents_name(start)}"
                # Encoding and deflating are CPU-bound, so both stay off the loop.
                await loop.run_in_executor(None, lambda: zf.writestr(path, tfevents_for_run(
                    rows, hparams=_job_combo(job), status=job.status,
                    start_time=start, end_time=end,
                )))
        if not wrote:
            raise _NoMetrics

    name = {"experiment": (scope.experiment_id or "")[:16], "campaign": scope.campaign or ""}
    try:
        return await _serve_temp_zip(request, fill, f"{name.get(scope.kind, 'mlsweep')}-tensorboard.zip")
    except _NoMetrics:
        return _error_response("no metrics", status=404)


@routes.get("/api/export/wandb")
async def handle_wandb_info(request: web.Request) -> web.Response:
    """Whether the manager can upload to W&B (wandb installed, key in env)."""
    return _json_response(request.config_dict[WANDB_KEY].info())


def _exports(request: web.Request) -> dict[str, WandbExport]:
    return request.config_dict[EXPORTS_KEY]


def _forget_old_exports(exports: dict[str, WandbExport]) -> None:
    finished = [e for e in exports.values() if e.status != "running"]
    finished.sort(key=lambda e: e.finished or 0.0)
    for e in finished[:-_MAX_FINISHED_EXPORTS]:
        del exports[e.export_id]


async def _cleanup_abandoned(futures: list[asyncio.Future[Any]], path: str) -> None:
    """Remove *path* after uploads that outlived a cancelled export finish."""
    await asyncio.gather(*futures, return_exceptions=True)
    shutil.rmtree(path, ignore_errors=True)


def _consume_future(fut: asyncio.Future[Any]) -> None:
    """Mark an abandoned future's result as retrieved, so asyncio does not warn."""
    if not fut.cancelled():
        fut.exception()


def _finish_pending(export: WandbExport) -> None:
    """Give every run a terminal status, even if the export stopped early."""
    for run in export.runs:
        if run.status == "pending":
            run.status = "skipped"
            run.error = "cancelled" if export.cancel.is_set() else "not attempted"


async def _run_wandb_export(
    db: aiosqlite.Connection,
    export: WandbExport,
    jobs: list[Any],
    api_key: str | None,
    background: set[asyncio.Task[Any]],
    source: WandbSource,
) -> None:
    """Upload *jobs* one at a time, recording progress on *export*."""
    loop = asyncio.get_running_loop()
    work_dir = tempfile.mkdtemp(prefix="mlsweep_wandb_")
    abandoned: list[asyncio.Future[Any]] = []
    try:
        wandb = await loop.run_in_executor(None, source.load)
        mode = wandb_mode(os.environ)
        for job, run in zip(jobs, export.runs):
            if export.cancel.is_set():
                break
            rows = await get_metrics_for_run(db, job.run_id, job.experiment_id)
            if not rows:
                run.status = "skipped"
                run.error = "no metrics"
                continue
            run.status = "uploading"
            summary = {"mlsweep/status": job.status, "mlsweep/elapsed": job.elapsed,
                       "mlsweep/exit_code": job.exit_code, "mlsweep/label": job.label,
                       "mlsweep/experiment_id": job.experiment_id}
            fut = loop.run_in_executor(None, lambda: upload_wandb_run(
                wandb, export=export, run_id=job.run_id, rows=rows,
                config=_job_combo(job), summary=summary, group=run.experiment,
                tags=[export.scope.campaign_of[job.experiment_id]], api_key=api_key,
                work_dir=work_dir, mode=mode,
            ))
            try:
                while True:
                    done, _ = await asyncio.wait({fut}, timeout=_EXPORT_CANCEL_POLL_SECS)
                    if done:
                        run.url = fut.result()
                        break
                    if export.cancel.is_set():
                        # wandb.init may be blocked on the network.  Stop
                        # waiting; the thread sees the cancel flag when init
                        # returns and finishes its run as failed.  Keep its
                        # work dir until then.
                        fut.add_done_callback(_consume_future)
                        abandoned.append(fut)
                        break
                if export.cancel.is_set():
                    run.status, run.error = "failed", "cancelled"
                else:
                    run.status = "done"
            except Exception as exc:
                logger.warning("W&B export of %s/%s failed: %s", job.experiment_id, job.run_id, exc)
                run.status = "failed"
                run.error = str(exc) or type(exc).__name__
        if export.cancel.is_set():
            export.status = "cancelled"
        elif any(r.status == "failed" for r in export.runs):
            export.status = "failed"
            export.error = "some runs failed to upload"
        else:
            export.status = "done"
    except Exception as exc:
        logger.exception("W&B export %s failed", export.export_id)
        export.status = "failed"
        export.error = str(exc) or type(exc).__name__
    finally:
        _finish_pending(export)
        export.finished = time.time()
        if abandoned:
            cleanup = asyncio.create_task(_cleanup_abandoned(abandoned, work_dir))
            background.add(cleanup)
            cleanup.add_done_callback(background.discard)
        else:
            shutil.rmtree(work_dir, ignore_errors=True)


@routes.post("/api/experiments/{experiment_id}/export/wandb")
@routes.post("/api/export/wandb")
async def handle_export_wandb(request: web.Request) -> web.Response:
    """Start uploading the scope's runs to W&B from the manager.

    Body: ``{project, entity?, api_key?, only_done?}``.  Without ``api_key``,
    wandb uses ``WANDB_API_KEY`` or the login stored for the manager's user.
    Each run's group is its experiment and its tag is its campaign.  Returns
    202 with the export; poll ``/api/exports/{export_id}`` for progress.
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    body = await _json_body(request)
    project = str(body.get("project") or "").strip()
    if not project:
        return _error_response("project is required")
    entity = str(body.get("entity") or "").strip() or None
    api_key = str(body.get("api_key") or "").strip() or None
    scope = await _export_scope(request)
    if isinstance(scope, web.Response):
        return scope
    source = request.config_dict[WANDB_KEY]
    if not source.info()["available"]:
        return _error_response(
            "wandb is not installed in the manager's environment "
            "(pip install 'mlsweep[wandb]' there and restart the manager)",
            status=501,
        )
    jobs = await _scope_jobs(request, scope, _only_done(request, body))
    if not jobs:
        return _error_response("no jobs to export", status=404)

    exports = _exports(request)
    for other in exports.values():
        if other.status == "running" and other.scope.experiments.keys() & scope.experiments.keys():
            return _error_response(
                f"an export of {other.scope.label} is already running and overlaps this one",
                status=409)
    export = WandbExport(scope=scope, project=project, entity=entity, runs=[
        ExportRun(j.experiment_id, j.run_id, scope.experiments[j.experiment_id]) for j in jobs])
    _forget_old_exports(exports)
    exports[export.export_id] = export
    tasks = request.config_dict[EXPORT_TASKS_KEY]
    task = asyncio.create_task(_run_wandb_export(db, export, jobs, api_key, tasks, source))
    tasks.add(task)
    task.add_done_callback(tasks.discard)
    return _json_response(export.to_dict(), status=202)


@routes.get("/api/exports")
async def handle_list_exports(request: web.Request) -> web.Response:
    """Recent W&B exports, newest first.

    ``?experiment_id=`` keeps the ones covering that experiment, and
    ``?campaign=`` the ones whose experiments are all in that campaign.
    """
    experiment_id = request.query.get("experiment_id")
    campaign = request.query.get("campaign")
    out = [e.to_dict() for e in _exports(request).values()
           if (experiment_id is None or experiment_id in e.scope.experiments)
           and (campaign is None or e.scope.campaigns <= {campaign})]
    out.sort(key=lambda d: d["started"], reverse=True)
    return _json_response(out)


def _scoped_export(request: web.Request) -> Any:
    """The export the path names, or None.  With ``?campaign=``, only one
    whose experiments are all in that campaign, as in the list."""
    export = _exports(request).get(request.match_info["export_id"])
    campaign = request.query.get("campaign")
    if export is None or (campaign is not None and not export.scope.campaigns <= {campaign}):
        return None
    return export


@routes.get("/api/exports/{export_id}")
async def handle_get_export(request: web.Request) -> web.Response:
    export = _scoped_export(request)
    if export is None:
        return _not_found("export")
    return _json_response(export.to_dict())


@routes.post("/api/exports/{export_id}/cancel")
async def handle_cancel_export(request: web.Request) -> web.Response:
    """Stop an export.  The run being uploaded is finished early and marked failed in W&B."""
    export = _scoped_export(request)
    if export is None:
        return _not_found("export")
    export.cancel.set()
    return _json_response(export.to_dict())


# ── Workers ────────────────────────────────────────────────────────────────────


def _json_list(s: str | None) -> list[Any]:
    """Decode a JSON-list DB column, treating NULL or garbage as empty."""
    try:
        return json.loads(s) if s else []
    except (json.JSONDecodeError, TypeError):
        return []


def _enrich_worker(wr: WorkerRecord, state: ManagerState) -> dict[str, Any]:
    """Merge a DB WorkerRecord with live WorkerConn data.

    Returns a dict suitable for JSON serialisation, containing all DB
    fields plus ``gpus`` (list[int]) and ``gpu_occupancy`` (dict[int,int])
    from the live connection when available.
    """
    d: dict[str, Any] = dataclasses.asdict(wr)

    wc = state.workers.get(wr.worker_id)
    if wc is not None:
        # "gpus" is what the scheduler can use now; pool GPUs held back by the
        # health probe are listed under unhealthy_gpus / pending_gpus instead.
        d["gpus"] = wc.usable_gpus
        d["removed_gpus"] = sorted(wc.removed_gpus)
        d["unhealthy_gpus"] = wc.unhealthy_gpus
        d["unhealthy_reasons"] = wc.unhealthy_reasons
        d["pending_gpus"] = wc.pending_gpus
        d["gpu_occupancy"] = state.occupancy(wc)
        d["gpu_stats"] = wc.gpu_stats
        d["scratch_disk"] = wc.scratch_disk
        d["max_jobs_per_gpu"] = wc.max_jobs_per_gpu
    else:
        # Its pool as of its last hello: the GPUs it offered minus those removed
        # by hand.  The probe-excluded ones are listed apart, as for a live worker.
        unhealthy = _json_list(d["unhealthy_devices"])
        removed = set(_json_list(d["removed_devices"]))
        offered = _json_list(d["reported_devices"])
        d["gpus"] = [g for g in offered if g not in unhealthy and g not in removed]
        d["removed_gpus"] = sorted(removed)
        d["unhealthy_gpus"] = unhealthy
        d["unhealthy_reasons"] = {}
        d["pending_gpus"] = []
        d["gpu_occupancy"] = {}
        d["gpu_stats"] = {}
        d["scratch_disk"] = {}
        d["max_jobs_per_gpu"] = 1
    # Every GPU's runs, including GPUs out of the pool whose runs are finishing,
    # and the jobs pinned to start here next.
    now = time.time()
    d["gpu_runs"] = {
        str(g): [{"run_id": r.run_id, "experiment_id": r.experiment_id, "eta_seconds": r.eta_seconds(now),
                  "last_step": r.last_step, "total_steps": r.total_steps}
                 for r in runs]
        for g, runs in state.runs_by_gpu(wr.worker_id).items()
    }
    d["pins"] = [
        {"experiment_id": key[0], "run_id": key[1], "gpus": pin.gpus}
        for key, pin in state.pins.items() if pin.worker_id == wr.worker_id
    ]
    d["outdated"] = worker_outdated(state, wr.worker_id)
    wc = state.workers.get(wr.worker_id)
    # An update under way ("staging", "switching", "draining", "restarting") or "",
    # why the last one failed, and whether the worker can switch code in place.
    d["update"] = wc.update if wc is not None else ""
    d["update_error"] = wc.update_error if wc is not None else ""
    d["can_switch"] = bool(wc is not None and wc.can_switch)
    d["code"] = wc.code if wc is not None else ""
    d["paused"] = wr.worker_id in state.paused_workers
    return d


@routes.get("/api/workers")
async def handle_list_workers(request: web.Request) -> web.Response:
    """List all workers, optionally filtered by status.

    Returns DB records enriched with live GPU occupancy from connected
    workers.
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    status_filter = request.query.get("status")
    workers = await list_workers(db, status=status_filter)  # type: ignore[arg-type]
    enriched = [_enrich_worker(wr, state) for wr in workers]
    return _json_response(enriched)


@routes.get("/api/workers/{worker_id}")
async def handle_get_worker(request: web.Request) -> web.Response:
    """Get a single worker by ID, enriched with live GPU occupancy."""
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    worker_id = request.match_info["worker_id"]
    worker = await get_worker(db, worker_id)
    if worker is None:
        return _not_found("worker")
    return _json_response(_enrich_worker(worker, state))


@routes.post("/api/workers")
async def handle_add_worker(request: web.Request) -> web.Response:
    """Add a new worker dynamically.

    Accepts JSON body: {host (required), remote_dir?, ssh_key?, venv?,
    port?, devices?, scratch_dir?, tunnel?}.  Generates a worker_id from the host, upserts into the DB,
    and spawns a background task to connect to the worker.  With ``tunnel``, the
    manager reaches the worker through an SSH forward instead of dialing its port.

    ``remote_dir`` is optional: the training code is shipped as an artifact and
    the worker falls back to its own working directory when it is empty.
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]

    body = await _json_body(request)

    host = body.get("host")
    remote_dir = body.get("remote_dir") or ""
    if not host:
        return _error_response("'host' is required")
    try:
        validate_worker_host(host)
    except ValueError as exc:
        return _error_response(str(exc))

    ssh_key = body.get("ssh_key")
    venv = body.get("venv")
    port = body.get("port", 0)
    devices = body.get("devices")
    scratch_dir = body.get("scratch_dir") or state.scratch_dir
    for field, value in (("remote_dir", remote_dir), ("ssh_key", ssh_key), ("venv", venv),
                         ("scratch_dir", scratch_dir), ("worker_id", body.get("worker_id"))):
        if value is not None and not isinstance(value, str):
            return _error_response(f"'{field}' must be a string")
    if not isinstance(port, int) or isinstance(port, bool) or not 0 <= port <= 65535:
        return _error_response("'port' must be an integer from 0 to 65535")
    if devices is not None and not (isinstance(devices, list) and all(
            isinstance(d, int) and not isinstance(d, bool) for d in devices)):
        return _error_response("'devices' must be a list of GPU indices")
    tunnel = body.get("tunnel", False)
    if not isinstance(tunnel, bool):
        return _error_response("'tunnel' must be true or false")
    if tunnel and host == "localhost":
        return _error_response("'tunnel' is for a remote worker; a local one is reached directly")

    # Use explicit worker_id (reconnect) or derive from host/port (new worker),
    # and claim it so a concurrent add of the same worker is refused.
    async with state.lock:
        worker_id = body.get("worker_id")
        if not worker_id and port:
            worker_id = worker_id_for(host, port, 0)
        elif not worker_id:  # a new ephemeral worker takes the first free index
            taken = set(state.workers) | state.launching
            worker_id = next(w for i in itertools.count() if (w := worker_id_for(host, 0, i)) not in taken)
        if not state.reserve_worker_id(worker_id):
            return _error_response(f"worker {worker_id} is already connected", status=409)
        state.retired.discard(worker_id)

    # Upsert into DB
    try:
        worker = await state.db_writer.upsert_worker(
            worker_id=worker_id,
            host=host,
            remote_dir=remote_dir,
            ssh_key=ssh_key,
            venv=venv,
            port=port,
            devices=json.dumps(devices) if devices else None,
            status="offline",
            tunnel=tunnel,
        )
    except Exception:
        state.launching.discard(worker_id)
        raise

    # Connect in the background; a launch failure marks the worker dead with the reason.
    asyncio.create_task(connect_single_worker(
        db, state,
        host=host,
        remote_dir=remote_dir,
        worker_id=worker_id,
        scratch_dir=scratch_dir,
        ssh_key=ssh_key,
        venv=venv,
        port=port,
        devices=devices,
        manager_port=state.manager_port,
        tunnel=tunnel,
    ))

    return _json_response(worker, status=201)


@routes.delete("/api/workers/{worker_id}")
async def handle_delete_worker(request: web.Request) -> web.Response:
    """Disconnect a worker, taking it out of the pool, or with ``?forget=1``
    forget it.

    Works on a worker in any state, one that never started included.  Its
    runs are requeued without spending retries, a connected worker is told to
    exit, and a launch still in flight gives up.  A disconnected worker stays
    listed with status ``disconnected``, so the Connect dialog offers it
    again, but a manager restart does not relaunch it.  A forgotten one is
    marked ``removed`` and no longer listed.  Adding either again brings it
    back.
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    worker_id = request.match_info["worker_id"]
    forget = request.query.get("forget", "") not in ("", "0", "false")

    worker = await get_worker(db, worker_id)
    if worker is None:
        return _not_found("worker")

    async with state.lock:
        state.retired.add(worker_id)
    if worker.status != "disconnected":
        # Cancels its runs (requeued without spending retries), tells the
        # worker to exit, and marks it dead.
        await declare_worker_dead(db, state, worker_id, "", shutdown=True)
    status: WorkerStatus = "removed" if forget else "disconnected"
    await state.db_writer.retire_worker(worker_id, status)
    async with state.lock:
        state.outdated.discard(worker_id)
        # A worker added again later starts unpaused.
        if worker_id in state.paused_workers:
            state.paused_workers.discard(worker_id)
            await _save_pauses(state)

    return _json_response({"worker_id": worker_id, "status": status})


@routes.post("/api/workers/update")
async def handle_update_all_workers(request: web.Request) -> web.Response:
    """Update every live worker that runs other mlsweep code than the manager.

    Accepts JSON ``{"now": bool}`` (default false), as for one worker below.
    Returns ``{worker_id: what it does}``.
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    body = await _json_body(request) if request.can_read_body else {}
    return _json_response(await update_all(db, state, now=bool(body.get("now"))), status=202)


@routes.post("/api/workers/{worker_id}/update")
async def handle_update_worker(request: web.Request) -> web.Response:
    """Bring a worker onto this manager's mlsweep code.

    A worker that can switch in place does, keeping its runs (``switching``).
    An older one is restarted with the new code; it first finishes its runs
    (``draining``), unless the JSON body says ``{"now": true}``, which
    requeues them without spending retries (``restarting``).  A dead worker is
    launched again (``restarting``).  The update goes on in the background;
    the worker's ``update`` field and the manager's output follow it.
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    worker_id = request.match_info["worker_id"]
    body = await _json_body(request) if request.can_read_body else {}
    if await get_worker(db, worker_id) is None:
        return _not_found("worker")
    try:
        what = await request_update(db, state, worker_id, now=bool(body.get("now")))
    except UpdateRefused as e:
        return _error_response(str(e), status=409)
    return _json_response({"worker_id": worker_id, "status": what}, status=202)


@routes.patch("/api/workers/{worker_id}/concurrency")
async def handle_patch_worker_concurrency(request: web.Request) -> web.Response:
    """Set max_jobs_per_gpu for a live worker.

    Accepts JSON: {"max_jobs_per_gpu": int}.  0 means unlimited.
    Takes effect immediately for the next scheduling pass.
    """
    state: ManagerState = request.config_dict[STATE_KEY]
    worker_id = request.match_info["worker_id"]

    body = await _json_body(request)

    value = body.get("max_jobs_per_gpu")
    if not _is_int(value) or value < 0:
        return _error_response("'max_jobs_per_gpu' (int >= 0) is required")

    async with state.lock:
        # Look it up under the lock: a reconnect may have replaced the live
        # connection while the body was being read.
        wc = state.workers.get(worker_id)
        if wc is None:
            return _not_found("worker")
        wc.max_jobs_per_gpu = value

    state.request_schedule()
    return _json_response({"worker_id": worker_id, "max_jobs_per_gpu": value})


@routes.patch("/api/workers/{worker_id}/devices")
async def handle_patch_worker_devices(request: web.Request) -> web.Response:
    """Add or remove GPU device indices from a live worker.

    Accepts JSON: {"add": [int, ...], "remove": [int, ...], "drain": [int, ...]}.
    Removing a GPU evicts any jobs currently using it (they are re-queued).
    Draining one takes it out of the pool too, but its runs keep going until
    they finish; nothing new is placed on it.
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    worker_id = request.match_info["worker_id"]

    body = await _json_body(request)

    add_gpus: list[int] = body.get("add") or []
    remove_gpus: list[int] = body.get("remove") or []
    drain_gpus: list[int] = body.get("drain") or []

    def int_list(v: Any) -> bool:
        return isinstance(v, list) and all(isinstance(g, int) and not isinstance(g, bool) and g >= 0 for g in v)

    if not (int_list(add_gpus) and int_list(remove_gpus) and int_list(drain_gpus)):
        return _error_response("'add', 'remove' and 'drain' must be lists of GPU indices")

    async with state.lock:
        # Look it up under the lock: a reconnect may have replaced the live
        # connection while the body was being read.
        wc = state.workers.get(worker_id)
        if wc is None:
            return _not_found("worker")
        # Runs on a GPU being removed are requeued (no retry spent).
        remove_set = set(remove_gpus)
        evict = [r for r in state.runs_on(worker_id) if remove_set & set(r.nodes[worker_id])]
        # Removals are kept, so they outlast a reconnect or a manager restart,
        # until the GPU is added back.  An added GPU the worker has not offered
        # (yet) joins the pool as it is, as before.
        wc.removed_gpus = (wc.removed_gpus | remove_set | set(drain_gpus)) - set(add_gpus)
        wc.reported_gpus = sorted(set(wc.reported_gpus) | set(add_gpus))
        wc.update_pool()
        # A pin to a GPU that just left the pool is dropped by the next pass.
        await requeue_runs_locked(db, state, [r.key for r in evict], lost=False, source=_source(request),
                                  why=f"GPUs {','.join(map(str, sorted(remove_set)))} were removed from {worker_id}")
        await state.db_writer.update_worker_removed_devices(worker_id, json.dumps(sorted(wc.removed_gpus)))
        gpus = list(wc.gpus)
        to_evict = [r.run_id for r in evict]
        draining = sorted({r.run_id for r in state.runs_on(worker_id)
                           if set(drain_gpus) & set(r.nodes[worker_id])})
    state.request_schedule()
    return _json_response({"worker_id": worker_id, "gpus": gpus, "evicted": to_evict,
                           "draining": draining})


# ── Scheduler ──────────────────────────────────────────────────────────────────


def _scheduler_settings(state: ManagerState) -> dict[str, Any]:
    return {"placement": state.placement, "paused": state.paused,
            "paused_workers": sorted(state.paused_workers), "auto_update": state.auto_update}


@routes.get("/api/scheduler")
async def handle_get_scheduler(request: web.Request) -> web.Response:
    """Return the scheduler settings.

    ``{"placement": "pack" | "spread", "paused": bool, "paused_workers": [str],
    "auto_update": bool}``.  ``paused`` means nothing starts anywhere;
    ``paused_workers`` start nothing new.  ``auto_update`` switches workers to
    the manager's worker code when it changes (see ``mlsweep._manager_fleet``).
    """
    state: ManagerState = request.config_dict[STATE_KEY]
    return _json_response(_scheduler_settings(state))


@routes.patch("/api/scheduler")
async def handle_patch_scheduler(request: web.Request) -> web.Response:
    """Change the GPU placement policy, or automatic worker updates.

    Accepts JSON with either or both of {"placement": "pack" | "spread"} and
    {"auto_update": bool}.  Persisted across manager restarts.  A placement
    applies to jobs dispatched from the next scheduling pass on; running jobs
    stay where they are.
    """
    state: ManagerState = request.config_dict[STATE_KEY]
    body = await _json_body(request)
    if "placement" not in body and "auto_update" not in body:
        return _error_response("give 'placement' or 'auto_update'")
    placement = body.get("placement")
    if "placement" in body and placement not in PLACEMENTS:
        return _error_response(f"'placement' must be one of {list(PLACEMENTS)}")
    auto = body.get("auto_update")
    if "auto_update" in body and not isinstance(auto, bool):
        return _error_response("'auto_update' must be true or false")
    out: dict[str, Any] = {}
    if placement is not None:
        await state.db_writer.set_setting("placement", placement)
        async with state.lock:
            state.placement = placement
        out["placement"] = placement
        state.request_schedule()
    if isinstance(auto, bool):
        await state.db_writer.set_setting("auto_update", "1" if auto else "0")
        state.auto_update = auto
        out["auto_update"] = auto
    return _json_response(out)


async def _save_pauses(state: ManagerState) -> None:
    await state.db_writer.set_setting("paused", "1" if state.paused else "0")
    await state.db_writer.set_setting("paused_workers", json.dumps(sorted(state.paused_workers)))


async def _pause_target(request: web.Request) -> str | web.Response:
    """The worker id the body names, ``""`` for the whole cluster, or an error response."""
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    body = await _json_body(request) if request.can_read_body else {}
    worker_id = body.get("worker_id") or ""
    if not isinstance(worker_id, str):
        return _error_response("'worker_id' must be a string")
    if worker_id and worker_id not in state.workers and await get_worker(db, worker_id) is None:
        return _not_found("worker")
    return worker_id


@routes.post("/api/scheduler/pause")
async def handle_pause_scheduler(request: web.Request) -> web.Response:
    """Stop starting jobs, on one worker or everywhere.

    Accepts JSON: {"worker_id": str} to pause one worker (online or not), or
    no body to pause the whole cluster.  Running jobs carry on.  A job pinned
    by hand while paused (``reschedule --to``, a drag on the System page)
    waits on its pin until the pause is lifted.  Saved across restarts.
    """
    state: ManagerState = request.config_dict[STATE_KEY]
    target = await _pause_target(request)
    if isinstance(target, web.Response):
        return target
    async with state.lock:
        if target:
            state.paused_workers.add(target)
        else:
            state.paused = True
        await _save_pauses(state)
        settings = _scheduler_settings(state)
    return _json_response(settings)


@routes.post("/api/scheduler/unpause")
async def handle_unpause_scheduler(request: web.Request) -> web.Response:
    """Start scheduling again, on one worker or everywhere.

    Accepts JSON: {"worker_id": str} to unpause one worker, or no body to
    lift every pause (the cluster's and each worker's).  Unpausing one
    worker while the whole cluster is paused turns the cluster pause into a
    pause of each other known worker, so only that one starts jobs.  A
    worker added after that is not paused.  Pins made during the pause start
    counting toward their expiry again from now.
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    target = await _pause_target(request)
    if isinstance(target, web.Response):
        return target
    known = {w.worker_id for w in await list_workers(db)} if target else set()
    async with state.lock:
        resumed = {target} if target else set(state.paused_workers)
        if target:
            if state.paused:
                state.paused = False
                state.paused_workers |= known | set(state.workers)
            state.paused_workers.discard(target)
        else:
            state.paused = False
            state.paused_workers.clear()
        now = time.time()
        for pin in state.pins.values():
            if not target or pin.worker_id in resumed:
                pin.made = now
        await _save_pauses(state)
        settings = _scheduler_settings(state)
    state.request_schedule()
    return _json_response(settings)


# ── Complaints ─────────────────────────────────────────────────────────────────

_COMPLAINT_MAX_TEXT = 64 * 1024
_COMPLAINT_MAX_FIELD = 4096


@routes.post("/api/complaints")
async def handle_add_complaint(request: web.Request) -> web.Response:
    """Store a problem with mlsweep or an idea for it (``mlsweep complain``).

    Accepts JSON: {"text": str, "kind": "problem" | "improvement" (default
    problem), and optional strings "experiment_id", "session_id", "command",
    "version", "host", "user"}.  Returns {"complaint_id": int}.
    """
    state: ManagerState = request.config_dict[STATE_KEY]
    body = await _json_body(request)
    text = body.get("text")
    if not isinstance(text, str) or not text.strip():
        return _error_response("'text' is required")
    if len(text) > _COMPLAINT_MAX_TEXT:
        return _error_response(f"'text' is longer than {_COMPLAINT_MAX_TEXT} characters")
    kind = body.get("kind") or "problem"
    if kind not in COMPLAINT_KINDS:
        return _error_response(f"'kind' must be one of {list(COMPLAINT_KINDS)}")
    context: dict[str, str | None] = {}
    for key in ("experiment_id", "session_id", "command", "version", "host", "user"):
        value = body.get(key)
        if value is not None and not isinstance(value, str):
            return _error_response(f"'{key}' must be a string")
        context[key] = value[:_COMPLAINT_MAX_FIELD] if value else None
    complaint_id = await state.db_writer.add_complaint(
        kind=kind, text=text.strip(), source=_source(request), **context)
    return _json_response({"complaint_id": complaint_id})


@routes.get("/api/complaints")
async def handle_list_complaints(request: web.Request) -> web.Response:
    """The newest complaints, newest first (``?limit=``, default 100, at most 5000)."""
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    limit = max(1, min(_limit_param(request) or 100, 5000))
    return _json_response({"complaints": await list_complaints(db, limit)})


# ── pip for workers ────────────────────────────────────────────────────────────


@routes.get("/api/worker/pip.whl")
async def handle_pip_wheel(request: web.Request) -> web.Response:
    """The manager's pip as a wheel, named in ``X-Wheel-Name``.

    A worker whose Python has no ensurepip makes run venvs without pip and
    installs this into them (see ``mlsweep._env``).  404 when the manager's
    Python has no pip.
    """
    from mlsweep import _worker_bundle
    try:
        wheel = await asyncio.to_thread(_worker_bundle.pip_wheel)
    except ModuleNotFoundError:
        return _not_found("pip")
    return web.Response(body=wheel.data, content_type="application/zip",
                        headers={"X-Wheel-Name": wheel.name})


# ── Artifacts ──────────────────────────────────────────────────────────────────


@routes.get("/api/artifacts/{artifact_id}/meta")
async def handle_get_artifact_meta(request: web.Request) -> web.Response:
    """Get artifact metadata by ID."""
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    artifact_id = request.match_info["artifact_id"]
    artifact = await get_artifact(db, artifact_id)
    if artifact is None:
        return _not_found("artifact")
    return _json_response(artifact)


@routes.get("/api/artifacts/{artifact_id}", allow_head=False)
async def handle_download_artifact(request: web.Request) -> web.StreamResponse:
    """Download artifact tarball bytes.

    Returns the raw ``.tar.gz`` file stored on disk.  Returns 404 if the
    artifact file does not exist (the artifact may be registered in the DB
    but its data not yet uploaded).
    """
    artifact_id = request.match_info["artifact_id"]

    mlsweep_dir: Path = request.config_dict[DIR_KEY]
    artifacts_dir = mlsweep_dir / "artifacts"
    tarball = artifacts_dir / f"{artifact_id}.tar.gz"

    if not tarball.is_file():
        return _not_found("artifact")

    return web.FileResponse(tarball)


@routes.head("/api/artifacts/{artifact_id}")
async def handle_head_artifact(request: web.Request) -> web.StreamResponse:
    """Check artifact existence (HEAD).

    Returns 200 if the artifact is registered in the DB *and* its tarball
    file exists on disk; 404 otherwise.
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    artifact_id = request.match_info["artifact_id"]
    artifact = await get_artifact(db, artifact_id)
    if artifact is None:
        return _not_found("artifact")

    mlsweep_dir: Path = request.config_dict[DIR_KEY]
    artifacts_dir = mlsweep_dir / "artifacts"
    tarball = artifacts_dir / f"{artifact_id}.tar.gz"

    if not tarball.is_file():
        return _not_found("artifact")

    return web.Response(status=200)


@routes.post("/api/artifacts")
async def handle_register_artifact(request: web.Request) -> web.Response:
    """Register or update an artifact."""
    state: ManagerState = request.config_dict[STATE_KEY]
    body = await _json_body(request)

    artifact_id = body.get("artifact_id") or body.get("id")
    if not artifact_id:
        return _error_response("'artifact_id' is required")
    try:
        validate_artifact_id(artifact_id)
    except ValueError as exc:
        return _error_response(str(exc))
    size_bytes = body.get("size_bytes")
    if size_bytes is not None and (not isinstance(size_bytes, int) or isinstance(size_bytes, bool) or size_bytes < 0):
        return _error_response("'size_bytes' must be a non-negative integer")

    artifact = await state.db_writer.register_artifact(artifact_id=artifact_id, size_bytes=size_bytes)

    return _json_response(artifact, status=201)


@routes.put("/api/artifacts/{artifact_id}/data")
async def handle_upload_artifact_data(request: web.Request) -> web.Response:
    """Upload artifact binary data (tar.gz).

    Accepts raw binary body.  Saves to
    ``<mlsweep_dir>/artifacts/<artifact_id>.tar.gz``.
    """
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    artifact_id = request.match_info["artifact_id"]

    # Verify artifact exists in DB
    from mlsweep._manager_db import get_artifact
    artifact = await get_artifact(db, artifact_id)
    if artifact is None:
        return _not_found("artifact")

    # Determine storage path
    mlsweep_dir: Path = request.config_dict[DIR_KEY]
    artifacts_dir = mlsweep_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Stream to a temporary file, then rename for an atomic write.
    dest = artifacts_dir / f"{artifact_id}.tar.gz"
    fd, tmp_name = tempfile.mkstemp(dir=artifacts_dir, suffix=".tmp")
    tmp = Path(tmp_name)
    size = 0
    try:
        with os.fdopen(fd, "wb") as f:
            async for chunk in request.content.iter_chunked(1 << 20):
                size += len(chunk)
                if size > _MAX_ARTIFACT_BYTES:
                    return _error_response(
                        f"artifact is larger than {_MAX_ARTIFACT_BYTES // (1024 * 1024)} MB", status=413)
                f.write(chunk)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)

    logger.info("Artifact %s stored (%d bytes)", artifact_id, size)

    return _json_response(
        {"artifact_id": artifact_id, "size_bytes": size},
        status=200,
    )


# ===============================================================================
# WebSocket event stream
# ===============================================================================


@routes.get("/ws/experiments/{experiment_id}")
async def handle_ws_experiment(request: web.Request) -> web.StreamResponse:
    """WebSocket event stream for an experiment.

    Clients receive real-time events: job status changes, log messages,
    metrics, and experiment status updates.

    Query params:
      - ``?since=<unix_timestamp>``: replay completed/failed jobs whose
        ``finish_time >= since`` as synthetic ``job_done`` events, and
        started jobs whose ``start_time >= since`` as ``job_started`` events,
        before the live stream begins.
    """
    experiment_id = request.match_info["experiment_id"]
    state: ManagerState = request.config_dict[STATE_KEY]
    db: aiosqlite.Connection = request.config_dict[DB_KEY]

    ws = web.WebSocketResponse(max_msg_size=_MAX_WS_MESSAGE_BYTES)
    await ws.prepare(request)
    request.config_dict[SOCKETS_KEY].add(ws)

    # Subscribe before the replay queries: anything broadcast from now on is
    # queued, so a run that finishes between the client's snapshot and this
    # connection is not lost.  The queue is drained after the replay, keeping
    # replayed events ahead of live ones.
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=1024)
    state.add_subscriber(experiment_id, queue)
    logger.debug("WebSocket subscriber joined experiment %s", experiment_id)

    forward_task: asyncio.Task[None] | None = None
    try:
        # ── ?since= replay ────────────────────────────────────────────────
        since_str = request.query.get("since")
        if since_str is not None:
            try:
                since_epoch = float(since_str)
                if not math.isfinite(since_epoch):
                    raise ValueError(since_str)
            except (ValueError, TypeError):
                await ws.send_json({"error": "invalid 'since' parameter. It must be a Unix timestamp."})
                await ws.close()
                return ws

            # job_started first: a job that both started and finished since
            # `since` must end in its finished state on the client.
            # Replay job_started events for jobs started since `since`
            started_jobs = await list_jobs_since(
                db, experiment_id,
                statuses=['dispatched', 'running', *FINISHED_JOB_STATUSES],
                since_col='start_time',
                since_ts=since_epoch,
            )
            for job in started_jobs:
                await ws.send_json({
                    "type": "job_started",
                    "experiment_id": experiment_id,
                    "run_id": job.run_id,
                    "worker_id": job.worker_id,
                }, dumps=_json_dumps)

            # Replay job_done events for every run that ended since `since`
            done_jobs = await list_jobs_since(
                db, experiment_id,
                statuses=list(FINISHED_JOB_STATUSES),
                since_col='finish_time',
                since_ts=since_epoch,
            )
            for job in done_jobs:
                await ws.send_json({
                    "type": "job_done",
                    "experiment_id": experiment_id,
                    "run_id": job.run_id,
                    "status": job.status,
                    "success": job.status == "done",
                    "elapsed": job.elapsed,
                    "exit_code": job.exit_code,
                    "worker_id": job.worker_id,
                }, dumps=_json_dumps)

        # Background task: forward the events queued during the replay, then
        # every later broadcast, to the WebSocket client.
        async def _forward_events() -> None:
            try:
                while True:
                    event = await queue.get()
                    if event is STREAM_OVERFLOW:
                        await ws.send_json({"type": "error", "error": "this client fell too far "
                                            "behind the event stream; reconnect with ?since="})
                        await ws.close(code=WSCloseCode.TRY_AGAIN_LATER, message=b"too far behind")
                        break
                    try:
                        await ws.send_json(event, dumps=_json_dumps)
                    except Exception:
                        # Connection closed or broken
                        break
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.debug("WebSocket forward task exited", exc_info=True)

        forward_task = asyncio.create_task(_forward_events())

        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                # Clients can send JSON commands (e.g., ping, filter)
                try:
                    data = json.loads(msg.data)
                except json.JSONDecodeError:
                    await ws.send_json({"error": "invalid JSON"})
                    continue
                if not isinstance(data, dict):
                    await ws.send_json({"error": "a command must be a JSON object"})
                    continue

                cmd = data.get("type", "")
                if cmd == "ping":
                    await ws.send_json({"type": "pong"})
                # Future: subscribe/unsubscribe, log-level filters, etc.

            elif msg.type == WSMsgType.ERROR:
                logger.warning("WebSocket error for experiment %s: %s",
                               experiment_id, ws.exception())
    finally:
        if forward_task is not None:
            forward_task.cancel()
            try:
                await forward_task
            except asyncio.CancelledError:
                pass
        state.remove_subscriber(experiment_id, queue)
        logger.debug("WebSocket subscriber left experiment %s", experiment_id)

    return ws


async def _close_sockets(app: web.Application) -> None:
    """Close the open event streams.  A dashboard tab keeps one open for as long
    as it is open, and the server would otherwise wait for it before stopping."""
    open_sockets = app[SOCKETS_KEY]
    sockets = list(open_sockets)
    await asyncio.gather(*(ws.close(code=WSCloseCode.GOING_AWAY, message=b"manager stopping")
                           for ws in sockets), return_exceptions=True)


# ===============================================================================
# Health check
# ===============================================================================


@routes.get("/api/health")
async def handle_health(request: web.Request) -> web.Response:
    """Health check endpoint."""
    db: aiosqlite.Connection = request.config_dict[DB_KEY]
    state: ManagerState = request.config_dict[STATE_KEY]
    mlsweep_dir: Path = request.config_dict[DIR_KEY]
    return _json_response({
        "status": "ok",
        "version": _VERSION,
        "workers_connected": sum(wc.status == "connected" for wc in state.workers.values()),
        "jobs_pending": await count_pending_jobs(db),
        "jobs_in_flight": len(state.runs),
        "public_url": state.public_url or None,
        # Lets a client on this machine find the manager's folder (see mlsweep fetch).
        "mlsweep_dir": str(mlsweep_dir),
        "mlsweep_dir_id": mlsweep_dir_id(mlsweep_dir, create=True),
    })


# ===============================================================================
# Static files
# ===============================================================================


@routes.get("/")
async def handle_index(request: web.Request) -> web.Response:
    """Redirect to the web UI index page."""
    raise web.HTTPFound("/static/experiments.html" + ("?" + request.query_string if request.query_string else ""))


def _setup_static_routes(app: web.Application, webui_dir: Path) -> None:
    """Add static file serving routes for the web UI.

    Searches for the web UI in order:
    1. ``<mlsweep_dir>/webui/`` (runtime data directory)
     2. ``<mlsweep_package>/webui/`` (development / installed package)
    """
    if webui_dir.exists():
        app.router.add_static("/static/", path=str(webui_dir))
        return

    # Fallback: look for webui/ directory relative to the mlsweep package
    import mlsweep
    pkg_dir = Path(mlsweep.__file__).resolve().parent
    pkg_web_dir = pkg_dir / "webui"
    if pkg_web_dir.exists():
        logger.info("Serving web UI from package directory: %s", pkg_web_dir)
        app.router.add_static("/static/", path=str(pkg_web_dir))
        return

    logger.info("Web UI directory not found — static routes skipped")


def _broadcast_experiment_event(
    request: web.Request,
    experiment_id: str,
    event_type: str,
    **kwargs: Any,
) -> None:
    """Broadcast an event to all WebSocket subscribers of *experiment_id*."""
    state: ManagerState = request.config_dict[STATE_KEY]
    event = {"type": event_type, "experiment_id": experiment_id, **kwargs}
    state.broadcast(experiment_id, event)


# ===============================================================================
# Application factory
# ===============================================================================


def create_app(
    db: aiosqlite.Connection,
    state: ManagerState,
    token: str,
    *,
    mlsweep_dir: str | Path = "~/.mlsweep",
    wandb: WandbSource | None = None,
    export_max_bytes: int | None = None,
) -> web.Application:
    """Create and return an aiohttp ``Application``.

    Parameters
    ----------
    db:
        SQLite database connection.
    state:
        In-memory manager state (pending list, in-flight tracking, subscribers).
    token:
        Authentication token; clients must provide it as ``?token=`` or
        ``Authorization: Bearer``.
    mlsweep_dir:
        Root directory of mlsweep data.  Static web UI is served from
        ``<mlsweep_dir>/webui/`` if it exists.
    wandb:
        Where W&B exports get wandb; by default the installed package.
    export_max_bytes:
        Largest zip export.  By default ``MLSWEEP_EXPORT_MAX_GB`` (20 GB).
    """
    app = web.Application(
        middlewares=[audit_middleware, error_middleware, auth_middleware, id_middleware, campaign_middleware],
        client_max_size=_MAX_JSON_BODY_BYTES,
    )

    # Store shared objects in app config so handlers can access them
    app[DB_KEY] = db
    app[STATE_KEY] = state
    app[TOKEN_KEY] = token
    app[DIR_KEY] = Path(mlsweep_dir).expanduser().resolve()
    app[EXPORT_MAX_KEY] = export_max_bytes if export_max_bytes is not None else _export_max_bytes_default()
    _sweep_export_tmp(app[DIR_KEY])
    app[EXPORTS_KEY] = {}
    app[EXPORT_TASKS_KEY] = set()
    app[WANDB_KEY] = wandb or WandbSource()
    app[THROTTLE_KEY] = _AuthThrottle()
    app[SOCKETS_KEY] = weakref.WeakSet()
    app.on_shutdown.append(_close_sockets)

    # Register REST routes
    from mlsweep._manager_code import code_routes
    from mlsweep._manager_code_read import code_read_routes
    from mlsweep._manager_outputs import outputs_routes
    from mlsweep._manager_themes import add_theme_routes
    # Before the static routes, which would otherwise serve /static/theme.css.
    add_theme_routes(app)
    app.add_routes(routes)
    app.add_routes(code_routes)
    app.add_routes(code_read_routes)
    app.add_routes(outputs_routes)

    # Static file serving for web UI
    webui_dir = Path(mlsweep_dir).expanduser().resolve() / "webui"
    _setup_static_routes(app, webui_dir)

    app.on_response_prepare.append(_add_security_headers)

    return app


# ===============================================================================
# Convenience: run the app
# ===============================================================================


def run_app(
    app: web.Application,
    *,
    host: str = "0.0.0.0",
    port: int = 7891,
    **kwargs: Any,
) -> None:
    """Run the aiohttp application (blocking convenience wrapper)."""
    web.run_app(app, host=host, port=port, **kwargs)


# ===============================================================================
# Test helpers (for verification only)
# ===============================================================================

__all__ = [
    "create_app",
    "setup_audit_log",
    "run_app",
    "routes",
]
