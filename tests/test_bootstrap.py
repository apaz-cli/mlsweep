"""Starting a worker on a remote host from the manager's bundle (mlsweep._worker_bundle).

The worker and its imports use the standard library only, so the bundle is a
zip of the package's Python files that any Python 3.10 or newer can run.
These tests build bundles from package copies in tmp_path, unpack them, and
run the remote command with this machine's shell standing in for the host's.
"""

import asyncio
import fcntl
import importlib.metadata
import io
import os
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from mlsweep import _manager_workers, _worker_bundle
from mlsweep._shared import WORKER_MODULES, code_fingerprint

PACKAGE = Path(_worker_bundle.__file__).resolve().parent


def _package_copy(tmp_path: Path) -> Path:
    pkg = tmp_path / "pkg" / "mlsweep"
    pkg.mkdir(parents=True)
    for p in PACKAGE.glob("*.py"):
        (pkg / p.name).write_bytes(p.read_bytes())
    return pkg


def test_the_bundle_holds_every_module_and_a_launcher():
    b = _worker_bundle.build()
    names = zipfile.ZipFile(io.BytesIO(b.data)).namelist()
    assert {f"mlsweep/{m}" for m in WORKER_MODULES} <= set(names)
    assert "mlsweep_worker" in names
    assert any(n.endswith(".dist-info/METADATA") for n in names)
    assert not any("__pycache__" in n for n in names)


def test_the_same_files_give_the_same_bundle(tmp_path):
    pkg = _package_copy(tmp_path)
    a = _worker_bundle.build(pkg, version="1.0")
    os.utime(pkg / "worker.py")  # touched, not changed
    b = _worker_bundle.build(pkg, version="1.0")
    assert (a.id, a.data) == (b.id, b.data)
    assert a.id.startswith("1.0-")


def test_an_edit_gives_a_new_bundle(tmp_path):
    pkg = _package_copy(tmp_path)
    a = _worker_bundle.build(pkg, version="1.0")
    (pkg / "_sweep_eval.py").write_text((pkg / "_sweep_eval.py").read_text() + "\n# edit\n")
    assert _worker_bundle.build(pkg, version="1.0").id != a.id


def test_unpack_is_done_once_and_survives_racing_unpacks(tmp_path):
    b = _worker_bundle.build()
    root = str(tmp_path / "root")
    errors: list[BaseException] = []

    def go():
        try:
            _worker_bundle.unpack(b.data, root, b.id)
        except BaseException as e:  # noqa: BLE001 - reported below
            errors.append(e)

    threads = [threading.Thread(target=go) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert os.listdir(root) == [b.id]
    assert (Path(root) / b.id / _worker_bundle.COMPLETE).is_file()


def test_unpack_refuses_paths_outside_its_directory(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../evil.py", "x")
    with pytest.raises(ValueError):
        _worker_bundle.unpack(buf.getvalue(), str(tmp_path / "root"), "1.0-x")
    assert not (tmp_path / "evil.py").exists()
    with pytest.raises(ValueError):
        _worker_bundle.unpack(b"", str(tmp_path / "root"), "../up")


def _remote(cmd: str, stdin: bytes, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["sh", "-c", cmd], input=stdin, capture_output=True, timeout=60,
                          env={**os.environ, **(env or {})})


def test_the_remote_command_unpacks_and_starts_the_worker(tmp_path):
    b = _worker_bundle.build()
    root = tmp_path / "root"
    cmd = _worker_bundle.remote_command(b.id, ["--version"], venv=sys.executable, root=str(root))
    r = _remote(cmd, b.data)
    assert r.returncode == 0, r.stderr
    assert r.stdout.decode().split()[1:] == [importlib.metadata.version("mlsweep"), code_fingerprint()]
    assert (root / b.id / _worker_bundle.COMPLETE).is_file()
    # Unpacked once: later starts need nothing on stdin.
    assert _remote(cmd, b"").returncode == 0


def test_the_remote_command_runs_the_bundle_not_another_install(tmp_path):
    """sys.path[0] is the launcher's directory, so its mlsweep wins over one installed on the host."""
    pkg = _package_copy(tmp_path)
    (pkg / "worker.py").write_text((pkg / "worker.py").read_text().replace(
        'print(f"HANDOFF {HANDOFF_FORMAT}", flush=True)', 'print("HANDOFF from-the-bundle", flush=True)'))
    b = _worker_bundle.build(pkg, version="9.9")
    r = _remote(_worker_bundle.remote_command(b.id, ["--handoff-check"], venv=sys.executable,
                                             root=str(tmp_path / "root")), b.data)
    assert r.stdout.decode().strip() == "HANDOFF from-the-bundle", r.stderr


def test_the_remote_command_needs_python_3_10(tmp_path):
    """A host whose pythons are all too old says so, instead of failing later."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    old = bin_dir / "python3"
    old.write_text("#!/bin/sh\nexit 1\n")  # what `sys.exit(sys.version_info < (3, 10))` does on 3.8
    old.chmod(0o755)
    cmd = _worker_bundle.remote_command("1.0-x", ["--version"], root=str(tmp_path / "root"))
    r = subprocess.run(["/bin/sh", "-c", cmd], capture_output=True, timeout=60, env={"PATH": str(bin_dir)})
    assert r.returncode == 1
    assert "no Python 3.10 or newer on this host" in r.stderr.decode()


def test_a_configured_venv_is_tried_first():
    assert _worker_bundle.interpreter_candidates("/opt/env")[:3] == [
        "/opt/env/bin/python", "/opt/env/.venv/bin/python", "/opt/env/venv/bin/python"]
    assert _worker_bundle.interpreter_candidates("/opt/env/bin/python")[0] == "/opt/env/bin/python"
    assert _worker_bundle.interpreter_candidates("/opt/env/bin")[0] == "/opt/env/bin/python"
    assert _worker_bundle.interpreter_candidates("/usr/bin/python3.12")[0] == "/usr/bin/python3.12"
    assert _worker_bundle.interpreter_candidates("/opt/env/bin/mlsweep_worker")[0] == "/opt/env/bin/python"
    assert _worker_bundle.interpreter_candidates(None)[0] == "python3"


def test_the_remote_command_is_valid_sh():
    cmd = _worker_bundle.remote_command("1.0-x", ["--token", "a b'c", "--remote-dir", "/p q"], venv="/v")
    assert subprocess.run(["sh", "-n", "-c", cmd]).returncode == 0
    assert "${TMPDIR:-/tmp}/mlsweep-worker-$(id -u)" in cmd  # left for the remote shell to expand


def test_unused_bundles_are_removed(tmp_path):
    root = tmp_path / "root"
    for name in ("mine", "in-use", "old", "new"):
        (root / name).mkdir(parents=True)
        (root / name / _worker_bundle.COMPLETE).touch()
    old = time.time() - 3 * 86400
    for name in ("mine", "in-use", "old"):
        os.utime(root / name, (old, old))
    held = _worker_bundle.hold(str(root / "in-use"))
    assert held is not None
    os.utime(root / "in-use", (old, old))  # the lock file touched it
    removed = _worker_bundle.remove_unused(str(root), keep=str(root / "mine"))
    assert removed == [str(root / "old")]
    assert sorted(os.listdir(root)) == ["in-use", "mine", "new"]


def test_a_bundle_runs_still_use_is_kept(tmp_path):
    """A run imports mlsweep from the bundle its worker ran when it started; a
    switch since then must not delete it from under the run."""
    root = tmp_path / "root"
    old = time.time() - 3 * 86400
    for name in ("mine", "runs-use"):
        (root / name).mkdir(parents=True)
        os.utime(root / name, (old, old))
    assert _worker_bundle.remove_unused(str(root), keep=[str(root / "mine"), str(root / "runs-use")]) == []


def test_a_held_bundle_is_held_by_a_shared_lock(tmp_path):
    (tmp_path / "b").mkdir()
    a = _worker_bundle.hold(str(tmp_path / "b"))
    b = _worker_bundle.hold(str(tmp_path / "b"))  # another worker on the same code
    assert a is not None and b is not None
    with open(tmp_path / "b" / _worker_bundle.IN_USE) as f, pytest.raises(BlockingIOError):
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_launch_sends_the_bundle_on_stdin_and_reports_the_hosts_error():
    """One ssh command does it all.  When the host cannot run the worker, the
    error the remote command printed is what the launch reports."""
    sent: list[bytes] = []

    class Stdin:
        def write(self, data):
            sent.append(data)

        async def drain(self):
            pass

        def close(self):
            pass

    async def spawn(*cmd, **kwargs):
        assert cmd[0] == "ssh" and kwargs["stdin"] == asyncio.subprocess.PIPE
        out, err = asyncio.StreamReader(), asyncio.StreamReader()
        out.feed_eof()
        err.feed_data(b"mlsweep: no Python 3.10 or newer on this host (tried: python3)\n")
        err.feed_eof()

        async def wait():
            return 1
        return SimpleNamespace(stdin=Stdin(), stdout=out, stderr=err, wait=wait, returncode=1)

    with pytest.raises(RuntimeError) as e:
        asyncio.run(_manager_workers.launch_worker("gpu.invalid", "/proj", "tok", spawn=spawn))
    assert sent == [_worker_bundle.build().data]
    assert "no Python 3.10 or newer" in str(e.value)
    assert "hint: install Python 3.10" in str(e.value)


def test_the_worker_imports_only_the_standard_library():
    """What makes the bundle enough: run it with -I (no site-packages) and import the worker."""
    r = subprocess.run([sys.executable, "-I", "-S", "-c",
                        "import sys; sys.path.insert(0, sys.argv[1]); import mlsweep.worker, mlsweep.logger",
                        str(PACKAGE.parent)], cwd="/", capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
