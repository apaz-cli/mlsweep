"""Remote workers: started from the manager's bundle, and switched to new code in place.

The manager runs from a copy of the mlsweep package that the tests edit, so
its worker code changes the way a developer's does.  ``ssh`` on its PATH is a
stand-in that runs the remote command on this machine, with a private TMPDIR
and HOME, so the whole remote path runs for real: the bundle on ssh's stdin,
its unpacking, the worker started from it, and the switch to a new bundle.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

from cluster_harness import _cmdline, _pids_with
from conftest import _api_get, _api_post, _find_free_port
from test_reconnect import _wait
from test_worker_switch import _train

TOKEN = "remote-update-token"
REPO = Path(__file__).resolve().parent.parent

# Runs ssh's remote command here.  Options are skipped; -R and -L forwards are
# not needed, since the manager and the worker share this machine.
_FAKE_SSH = """#!{python}
import os, sys
args = sys.argv[1:]
i = 0
while i < len(args):
    a = args[i]
    if a == "--":
        i += 1
        break
    if a in ("-o", "-i", "-R", "-L", "-p", "-l", "-F", "-J"):
        i += 2
        continue
    if a.startswith("-"):
        i += 1
        continue
    break
command = " ".join(args[i + 1:])
env = dict(os.environ, TMPDIR=os.environ["FAKE_REMOTE_TMP"], HOME=os.environ["FAKE_REMOTE_HOME"])
os.execvpe("sh", ["sh", "-c", command], env)
"""


class Remote:
    """*host* "localhost" runs the worker on this machine as a manager does its own
    (``python -m mlsweep.worker``), from the package copy, without ssh."""

    def __init__(self, tmp: Path, host: str = "127.0.0.1"):
        self.tmp = tmp
        self.pkg = tmp / "pkg"
        shutil.copytree(REPO / "mlsweep", self.pkg / "mlsweep",
                        ignore=shutil.ignore_patterns("__pycache__", "webui", "docs"))
        shutil.copytree(REPO / "mlsweep" / "webui", self.pkg / "mlsweep" / "webui")
        shutil.copytree(REPO / "mlsweep" / "docs", self.pkg / "mlsweep" / "docs")
        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        (bin_dir / "ssh").write_text(_FAKE_SSH.format(python=sys.executable))
        (bin_dir / "ssh").chmod(0o755)
        # Short: the worker's logger socket goes there, and AF_UNIX paths are short.
        self.remote_tmp = Path(tempfile.mkdtemp(prefix="mlsr-"))
        (tmp / "remote_home").mkdir()
        self.proj = tmp / "proj"
        self.proj.mkdir()
        self.worker_port = _find_free_port()
        (tmp / "workers.toml").write_text(
            f'[[workers]]\nhost = "{host}"\nremote_dir = "{self.proj}"\nport = {self.worker_port}\n'
            f'devices = [0]\njobs = 0\nscratch_dir = "{tmp / "remote_scratch"}"\n'
            # This interpreter, not whatever python3 the machine has (maybe older than 3.10).
            f'venv = "{sys.executable}"\n')
        self.port = _find_free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": "0",
               "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
               "PYTHONPATH": str(self.pkg),  # ahead of the editable install
               "FAKE_REMOTE_TMP": str(self.remote_tmp), "FAKE_REMOTE_HOME": str(tmp / "remote_home"),
               "MLSWEEP_UPDATE_SETTLE": "1"}
        if host == "localhost":
            env["TMPDIR"] = str(self.remote_tmp)  # where a local worker keeps the copy of its code
        self.log = tmp / "manager.log"
        self.manager = subprocess.Popen(
            [sys.executable, "-m", "mlsweep.manager", "--port", str(self.port),
             "--db", str(tmp / "m.db"), "--mlsweep-dir", str(tmp / "out"), "--token", TOKEN,
             "--workers", str(tmp / "workers.toml"), "--scratch-dir", str(tmp / "scratch"),
             "--no-terminals"],
            stdout=open(self.log, "w"), stderr=subprocess.STDOUT, env=env, cwd=tmp)
        _wait(lambda: self.worker().get("status") == "connected", 60, "the remote worker to connect")

    def get(self, path):
        return _api_get(self.url, TOKEN, path)

    def post(self, path, body=None):
        return _api_post(self.url, TOKEN, path, body or {})

    def text(self, path) -> str:
        import urllib.request
        req = urllib.request.Request(f"{self.url}{path}", headers={"Authorization": f"Bearer {TOKEN}"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read().decode()

    def worker(self) -> dict:
        try:
            ws = self.get("/api/workers")
        except OSError:
            return {}
        return ws[0] if ws else {}

    def worker_pid(self) -> int:
        [pid] = _pids_with(f"--port {self.worker_port}", str(self.proj))
        return pid

    def bundles(self) -> list[str]:
        root = self.remote_tmp / f"mlsweep-worker-{os.getuid()}"
        return sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []

    def edit_worker_code(self, text: str) -> None:
        path = self.pkg / "mlsweep" / "worker.py"
        path.write_text(path.read_text() + text)

    def close(self):
        if self.manager.poll() is None:
            self.manager.terminate()
            try:
                self.manager.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.manager.kill()
        for pid in _pids_with(str(self.tmp)) + _pids_with(str(self.remote_tmp)):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        shutil.rmtree(self.remote_tmp, ignore_errors=True)


@pytest.fixture
def remote(tmp_path):
    r = Remote(tmp_path)
    yield r
    r.close()


def _run_to_end(r: Remote, eid: str, rid: str, steps: int, timeout: float = 90) -> None:
    _wait(lambda: r.get(f"/api/jobs/{rid}?experiment_id={eid}")["status"] in ("done", "failed"), timeout,
          f"{rid} to end")
    job = r.get(f"/api/jobs/{rid}?experiment_id={eid}")
    assert job["status"] == "done" and job["attempt"] == 1
    log = r.text(f"/api/experiments/{eid}/jobs/{rid}/logs").splitlines()
    assert [ln for ln in log if ln.startswith("line ")] == [f"line {i}" for i in range(steps)]
    metrics = [json.loads(ln) for ln in r.text(f"/api/experiments/{eid}/jobs/{rid}/metrics").splitlines() if ln]
    assert [m["x"] for m in metrics] == list(range(steps))


def _start(r: Remote, eid: str, rid: str, steps: int) -> None:
    r.post("/api/experiments", {"campaign": "test", "experiment_id": eid})
    r.post("/api/jobs", {"run_id": rid, "experiment_id": eid, "gpus_per_run": 0, "command": _train(steps)})
    _wait(lambda: r.get(f"/api/jobs/{rid}?experiment_id={eid}")["status"] == "running", 30, f"{rid} to start")


def test_a_remote_worker_runs_from_the_bundle_it_was_sent(remote):
    r = remote
    [bundle] = r.bundles()
    assert r.worker()["code"]
    cmd = _cmdline(r.worker_pid())
    assert f"mlsweep-worker-{os.getuid()}/{bundle}/mlsweep_worker" in cmd
    # Nothing was pip-installed and no venv was made.
    assert not (r.remote_tmp / "mlsweep_venv").exists()


def test_a_remote_worker_switches_to_edited_code_and_keeps_its_run(remote):
    r = remote
    _start(r, "e1", "r", 150)
    pid = r.worker_pid()
    old_code = r.worker()["code"]
    # Automatic updates are on: editing the worker code is all it takes.
    r.edit_worker_code("\n# an edit\n")
    _wait(lambda: r.worker()["code"] not in ("", old_code) and r.worker()["update"] == "", 60,
          "the worker to switch to the edited code")
    assert r.worker_pid() == pid
    assert len(r.bundles()) == 2
    assert r.worker()["code"] == r.get("/api/workers")[0]["code"]
    _run_to_end(r, "e1", "r", 150)


def test_new_code_that_cannot_take_over_goes_back_to_the_old(remote):
    """The new code starts, but restoring the handoff fails: it execs the old code
    back, which restores it.  The run never notices."""
    r = remote
    _start(r, "e2", "r", 150)
    pid = r.worker_pid()
    old_code = r.worker()["code"]
    r.edit_worker_code("\ndef _restore(path):\n    raise RuntimeError('broken on purpose')\n")
    _wait(lambda: r.worker()["update_error"] != "", 60, "the update to fail")
    assert "came back running" in r.worker()["update_error"]
    assert r.worker()["code"] == old_code and r.worker()["status"] == "connected"
    assert r.worker_pid() == pid
    _run_to_end(r, "e2", "r", 150)
    # It is not retried for the same code by itself.
    time.sleep(4)
    assert r.worker()["code"] == old_code


def test_code_that_does_not_start_is_not_switched_to(remote):
    r = remote
    _start(r, "e3", "r", 100)
    old_code = r.worker()["code"]
    r.edit_worker_code("\nthis is not python\n")
    _wait(lambda: r.worker()["update_error"] != "", 60, "the update to fail")
    assert "cannot take over" in r.worker()["update_error"]
    assert r.worker()["code"] == old_code
    _run_to_end(r, "e3", "r", 100)


@pytest.fixture
def local(tmp_path):
    r = Remote(tmp_path, host="localhost")
    yield r
    r.close()


def test_a_local_worker_goes_back_to_a_copy_of_its_code(local):
    """A local worker switches to the code on disk, so the code it ran is gone
    from disk by then.  It keeps a copy of it, which it goes back to when the
    new code cannot restore the handoff."""
    r = local
    _start(r, "e4", "r", 150)
    pid = r.worker_pid()
    old_code = r.worker()["code"]
    [frozen] = r.bundles()  # the copy, made when the worker started
    # In the function itself: run with -m, the module calls main() before code
    # appended after it would be defined.
    path = r.pkg / "mlsweep" / "worker.py"
    text = path.read_text()
    head = "def _restore(path: str)"
    i = text.index(":\n", text.index(head)) + 2
    path.write_text(text[:i] + "    raise RuntimeError('broken on purpose')\n" + text[i:])
    _wait(lambda: r.worker()["update_error"] != "", 60, "the update to fail")
    assert "came back running" in r.worker()["update_error"]
    assert r.worker()["code"] == old_code and r.worker_pid() == pid
    assert frozen in r.bundles()
    _run_to_end(r, "e4", "r", 150)
