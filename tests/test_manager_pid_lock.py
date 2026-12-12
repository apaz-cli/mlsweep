"""Only one manager runs per ~/.mlsweep: the PID file is locked before it is read.

Each case runs ``_check_pid_file`` in its own process, since the lock belongs
to the process that holds the file open.
"""

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent

_CHECK = """
import sys
from pathlib import Path
from mlsweep.manager import _check_pid_file
_check_pid_file(Path(sys.argv[1]))
print("locked", flush=True)
sys.stdin.read()  # hold the lock until the test closes stdin
"""


def _start(pid_file):
    return subprocess.Popen([sys.executable, "-c", _CHECK, str(pid_file)], cwd=REPO_ROOT,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def _holder(pid_file):
    proc = _start(pid_file)
    assert proc.stdout.readline().strip() == "locked", proc.stderr.read()
    return proc


def _release(proc):
    proc.stdin.close()
    assert proc.wait(10) == 0


def _refused(pid_file):
    proc = _start(pid_file)
    _, err = proc.communicate(input="", timeout=10)
    assert proc.returncode == 1
    return err


def test_a_fresh_pid_file_is_created_with_the_managers_pid(tmp_path):
    pid_file = tmp_path / "nested" / "manager.pid"
    proc = _holder(pid_file)
    try:
        assert pid_file.read_text() == f"{proc.pid}\n"
    finally:
        _release(proc)


def test_a_second_manager_is_refused_while_the_first_holds_the_lock(tmp_path):
    pid_file = tmp_path / "manager.pid"
    first = _holder(pid_file)
    try:
        assert f"manager already running with PID {first.pid}" in _refused(pid_file)
        assert pid_file.read_text() == f"{first.pid}\n"  # the refused one did not touch it
    finally:
        _release(first)
    # Once the first exits its lock is gone, and the next manager starts.
    second = _holder(pid_file)
    try:
        assert pid_file.read_text() == f"{second.pid}\n"
    finally:
        _release(second)


def test_a_live_pid_without_the_lock_is_taken_over(tmp_path):
    # A folder copied from another machine keeps that machine's PID, which here
    # may be any live process, even an mlsweep one.  Only the lock counts.
    # This test's own process (pytest, mlsweep in its command line) stands in.
    pid_file = tmp_path / "manager.pid"
    pid_file.write_text(f"{os.getpid()}\n")
    proc = _holder(pid_file)
    try:
        assert pid_file.read_text() == f"{proc.pid}\n"
    finally:
        _release(proc)


def test_a_stale_or_garbled_pid_file_is_taken_over(tmp_path):
    dead = subprocess.Popen(["true"])
    dead.wait()
    for content in (f"{dead.pid}\n", "not a pid\n", "", "99999999999\n"):
        pid_file = tmp_path / "manager.pid"
        pid_file.write_text(content)
        proc = _holder(pid_file)
        try:
            assert pid_file.read_text() == f"{proc.pid}\n", content
        finally:
            _release(proc)


def test_an_unopenable_pid_file_is_an_error(tmp_path):
    pid_file = tmp_path / "manager.pid"
    pid_file.mkdir()  # a directory cannot be opened for writing
    err = _refused(pid_file)
    assert f"cannot open PID file {pid_file}" in err
