"""Shared fixtures for mlsweep tests.

Provides a ``manager_server`` fixture that starts a real mlsweep manager
process backed by a temporary SQLite database, plus HTTP helper functions
for integration tests.
"""

import subprocess
import time
import socket
import json
import os
import signal
import sys
import urllib.request
import urllib.error

import pytest

# Keep the developer's own client settings (``mlsweep context``, a campaign in
# their shell) out of every test, and out of every process a test starts.
os.environ["MLSWEEP_CONFIG"] = os.path.join(os.devnull, "no-client-config.toml")
os.environ.pop("MLSWEEP_CONTEXT", None)
os.environ.pop("MLSWEEP_CAMPAIGN", None)
# Test workers must not prune the developer's env cache or sweep a scratch dir
# they share with a real worker.  The sweep's own tests turn it back on.
os.environ["MLSWEEP_SCRATCH_TTL"] = "0"
os.environ["MLSWEEP_ENV_CACHE_TTL"] = "0"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Ports for test servers come from a block per test process, below the kernel's
# ephemeral range and the [20000, 30000) range of hashed dist master ports.
# Asking the kernel instead (bind to port 0, close, hand out the number) lets
# two test processes get the same port before either binds it, and a manager
# then adopts the other test's worker on its "fixed" port.
#
# A process claims its block with a lock file, held until it exits.  Naming the
# block after the xdist worker alone is not enough: two pytest sessions at once
# both have a gw0, and their clusters then cross (a manager resumes the other
# session's runs).  The kernel drops the lock when the process dies, however.
_PORT_BASE = 10000
_PORT_BLOCK = 400
_PORT_BLOCKS = 25  # below 20000
_ports_handed_out = 0
_port_block: tuple[object, int] | None = None  # (the held lock file, the block)


def _claim_port_block() -> int:
    """This process's port block: its xdist worker's, or the next one no other
    test process holds.  With every block held, it waits for its own."""
    global _port_block
    if _port_block is None:
        import fcntl
        import tempfile

        locks = os.path.join(tempfile.gettempdir(), f"mlsweep-test-ports-{os.getuid()}")
        os.makedirs(locks, exist_ok=True)
        worker = os.environ.get("PYTEST_XDIST_WORKER", "gw0")
        n = int(worker[2:]) % _PORT_BLOCKS if worker[2:].isdigit() else 0
        for block in [(n + k) % _PORT_BLOCKS for k in range(_PORT_BLOCKS)]:
            f = open(os.path.join(locks, f"block-{block}"), "w")  # noqa: SIM115 (held open: closing it drops the lock)
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                f.close()
                continue
            _port_block = (f, block)
            break
        else:
            f = open(os.path.join(locks, f"block-{n}"), "w")  # noqa: SIM115 (held open: closing it drops the lock)
            fcntl.flock(f, fcntl.LOCK_EX)
            _port_block = (f, n)
    return _port_block[1]


def _find_free_port():
    """Return a TCP port on localhost that is free and that no other test
    process will be handed."""
    global _ports_handed_out
    start = _PORT_BASE + _claim_port_block() * _PORT_BLOCK
    for _ in range(_PORT_BLOCK):
        port = start + _ports_handed_out % _PORT_BLOCK
        _ports_handed_out += 1
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("", port))
            except OSError:
                continue  # in use by something outside the tests
        return port
    raise RuntimeError(f"no free port in [{start}, {start + _PORT_BLOCK})")


def _api_get(url, token, path):
    """GET *path* from the manager at *url* with *token*, return parsed JSON."""
    req = urllib.request.Request(
        f"{url}{path}",
        headers={"Authorization": f"Bearer {token}"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read())


def _api_req(url, token, method, path, data=None):
    body = json.dumps(data).encode() if data is not None else None
    headers = {"Authorization": f"Bearer {token}"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    return urllib.request.Request(f"{url}{path}", data=body, headers=headers, method=method)


def _api_request(url, token, method, path, data=None):
    """Send *data* as JSON with *method* to *path*, return the parsed JSON response."""
    with urllib.request.urlopen(_api_req(url, token, method, path, data), timeout=10) as resp:
        return json.loads(resp.read())


def _api_status(url, token, method, path, data=None):
    """Like ``_api_request``, but an error answer is returned, not raised: (status, JSON)."""
    try:
        with urllib.request.urlopen(_api_req(url, token, method, path, data), timeout=15) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def _api_post(url, token, path, data=None):
    """POST *data* (JSON-serialisable) to *path*, return parsed JSON response."""
    return _api_request(url, token, "POST", path, data)


def _experiment_jobs(url, token, experiment_id):
    """Return the list of jobs for *experiment_id* from the manager API."""
    return _api_get(url, token, f"/api/experiments/{experiment_id}/jobs")


def _wait_for_job(url, token, run_id, experiment_id, timeout=60):
    """Poll until *run_id* reaches a terminal status.  Returns the job dict."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            job = _api_get(url, token, f"/api/jobs/{run_id}?experiment_id={experiment_id}")
        except Exception:
            time.sleep(0.5)
            continue
        if job and job["status"] in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.5)
    return None


def _wait_for_experiment_complete(url, token, experiment_id,
                                  expected_jobs=0, expected_success=0, timeout=120):
    """Poll until stopping condition is met.  Returns True on success.

    - expected_jobs: wait until at least this many jobs are in any terminal state
    - expected_success: wait until at least this many jobs have status done/finished
    - If neither is given, wait until no jobs are active (pending/dispatched/running)
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            jobs = _api_get(url, token,
                            f"/api/experiments/{experiment_id}/jobs")
        except Exception:
            time.sleep(1.0)
            continue
        terminal = [j for j in jobs
                    if j["status"] in ("done", "failed",
                                       "cancelled")]
        success = [j for j in jobs if j["status"] == "done"]
        if expected_success and len(success) >= expected_success:
            return True
        if expected_jobs and len(terminal) >= expected_jobs:
            return True
        # If no expected count given, wait until no pending/dispatched/running
        if not expected_jobs and not expected_success:
            active = [j for j in jobs
                      if j["status"] in ("pending", "dispatched", "running")]
            if not active and jobs:
                return True
        time.sleep(1.0)
    return False


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------

def _log_tail(tmp_path, lines=40):
    """The end of a manager's log, for a failure message."""
    try:
        text = (tmp_path / "manager.log").read_text(errors="replace")
    except OSError:
        return ""
    return "manager.log:\n" + "\n".join(text.splitlines()[-lines:])


def _start_manager(tmp_path, *, with_worker: bool = False, n_local_workers: int = 0,
                   extra_args: tuple[str, ...] = ()):
    """Start a real mlsweep manager process and return (proc, server, url).

    with_worker=False (default): passes an empty workers file so no local
    worker is spawned.  Use for tests that inspect job state directly via the
    API without needing jobs to execute.

    with_worker=True: omits --workers so the manager spawns a local worker
    automatically.  Use for tests that submit jobs and wait for them to run.

    n_local_workers>0: writes a workers.toml with that many distinct localhost
    worker entries (each pinned to device 0) and waits for all to connect.  Used
    to exercise multi-node scheduling on a single machine — each worker process
    is treated as a separate node.

    Workers keep their scratch under ``tmp_path/scratch`` (the second of two
    workers in a subdirectory it claims), so tests running at the same time
    never share run directories.  The manager's output goes to
    ``tmp_path/manager.log``.
    """
    db_path = str(tmp_path / "manager.db")
    port = _find_free_port()
    mlsweep_dir = tmp_path / "mlsweep"
    mlsweep_dir.mkdir()
    token = "test-token"

    cmd = [
        sys.executable, "-m", "mlsweep.manager",
        "--port", str(port),
        "--db", db_path,
        "--mlsweep-dir", str(mlsweep_dir),
        "--token", token,
        "--scratch-dir", str(tmp_path / "scratch"),
    ]

    if n_local_workers > 0:
        proj = tmp_path / "proj"
        proj.mkdir(exist_ok=True)
        entries = "\n".join(
            "[[workers]]\n"
            'host = "localhost"\n'
            f'remote_dir = "{proj}"\n'
            "devices = [0]\n"
            "port = 0\n"
            for _ in range(n_local_workers)
        )
        workers_file = tmp_path / "workers.toml"
        workers_file.write_text(entries)
        cmd += ["--workers", str(workers_file)]
    elif not with_worker:
        # Empty workers file prevents manager from spawning a local worker,
        # avoiding races with tests that check or manipulate job status directly.
        workers_file = tmp_path / "workers.toml"
        workers_file.write_text("")
        cmd += ["--workers", str(workers_file)]

    cmd += list(extra_args)

    # A file rather than a pipe.  Nothing reads the output, and a full pipe
    # would block the manager.
    log = open(tmp_path / "manager.log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    log.close()

    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 30
    started = False
    while time.time() < deadline:
        try:
            req = urllib.request.Request(
                f"{url}/api/health",
                headers={"Authorization": f"Bearer {token}"},
            )
            if urllib.request.urlopen(req, timeout=2).status == 200:
                started = True
                break
        except Exception:
            time.sleep(0.1)

    if not started:
        proc.terminate()
        proc.wait()
        pytest.fail(f"Manager did not start within 30 seconds.\n{_log_tail(tmp_path)}")

    need_workers = n_local_workers if n_local_workers > 0 else (1 if with_worker else 0)
    if need_workers:
        # Wait for the expected number of workers to connect before yielding.
        deadline = time.time() + 30
        ready = False
        while time.time() < deadline:
            try:
                workers = _api_get(url, token, "/api/workers")
                connected = sum(1 for w in workers if w.get("status") == "connected")
                if connected >= need_workers:
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.1)
        if not ready:
            proc.terminate()
            proc.wait()
            pytest.fail(f"Expected {need_workers} worker(s) to connect within 30 seconds.\n"
                        f"{_log_tail(tmp_path)}")

    class Server:
        pass

    server = Server()
    server.url = url
    server.token = token
    server.proc = proc
    server.mlsweep_dir = mlsweep_dir

    return proc, server, url


def _teardown_manager(proc):
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _local_worker_pids(tmp_path) -> list[int]:
    """Live worker processes a manager started for *tmp_path* (their scratch is under it)."""
    needle = f"--scratch-dir {tmp_path / 'scratch'}"
    pids = []
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace")
            with open(f"/proc/{d}/stat") as f:
                zombie = f.read().rsplit(")", 1)[1].split()[0] == "Z"
        except OSError:
            continue
        if "mlsweep.worker" in cmd and needle in cmd and not zombie:
            pids.append(int(d))
    return pids


def _stop_local_workers(tmp_path, timeout: float = 10.0) -> None:
    """Stop the workers a test's manager left running.

    A local worker outlives its manager on purpose (its runs survive a manager
    restart), so without this each test leaves one behind.  SIGTERM lets it
    exit normally, which also lets ``pytest --cov`` save its coverage.
    """
    pids = _local_worker_pids(tmp_path)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.time() + timeout
    while pids and time.time() < deadline:
        time.sleep(0.05)
        pids = [p for p in pids if p in _local_worker_pids(tmp_path)]
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def manager_server(tmp_path):
    """Manager with no worker — for API/status tests that don't execute jobs."""
    proc, server, url = _start_manager(tmp_path, with_worker=False)
    yield server, url
    _teardown_manager(proc)
    _stop_local_workers(tmp_path)


@pytest.fixture
def manager_with_worker(tmp_path):
    """Manager with a local worker — for tests that submit and run jobs."""
    proc, server, url = _start_manager(tmp_path, with_worker=True)
    yield server, url
    _teardown_manager(proc)
    _stop_local_workers(tmp_path)


@pytest.fixture
def manager_with_two_workers(tmp_path):
    """Manager with two distinct local workers — for multi-node scheduling tests.

    Each worker process is a separate 'node' on the same machine.
    """
    proc, server, url = _start_manager(tmp_path, n_local_workers=2)
    yield server, url
    _teardown_manager(proc)
    _stop_local_workers(tmp_path)
