"""A venv built for a run can import mlsweep (for MLSweepLogger) even if its dependencies do not list it."""
import subprocess
import sys
from pathlib import Path

from mlsweep import _env


def test_built_venv_imports_mlsweep(tmp_path: Path) -> None:
    venv = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
    _env._link_mlsweep(str(venv))
    _env._link_mlsweep(str(venv))  # idempotent
    out = subprocess.run([str(venv / "bin" / "python"), "-c", "import mlsweep.logger, mlsweep; print(mlsweep.__file__)"],
                         capture_output=True, text=True, check=True).stdout.strip()
    assert out.endswith("mlsweep/__init__.py")


def test_a_run_with_no_env_imports_the_workers_mlsweep(tmp_path: Path) -> None:
    """A project with no .venv and no dependency files runs with the python on
    PATH.  On a host the manager set up that python has no mlsweep, so the run
    gets the worker's on PYTHONPATH.  A bare venv stands in for such a python."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from cluster_harness import Cluster, wait_until

    bare = tmp_path / "bare"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(bare)], check=True)
    c = Cluster(tmp_path, [{"devices": [0], "jobs": 0}])
    try:
        eid = c.experiment("noenv")
        c.post("/api/jobs", {"run_id": "r", "experiment_id": eid, "gpus_per_run": 0, "command": [
            str(bare / "bin" / "python"), "-c", "import mlsweep, mlsweep.logger; print('FROM', mlsweep.__file__)"]})
        wait_until(lambda: c.job(eid, "r")["status"] in ("done", "failed"), 60, "the run to end")
        log = c.get_text(f"/api/experiments/{eid}/jobs/r/logs")
        assert c.job(eid, "r")["status"] == "done", log
        assert ".mlsweep-shim" in log
    finally:
        c.close()


def test_a_python_with_its_own_mlsweep_keeps_it(tmp_path: Path) -> None:
    """The shim is only lent to a python without mlsweep: PYTHONPATH comes before
    site-packages, so it would shadow a version installed there."""
    from mlsweep import worker
    assert worker._python_has_mlsweep(sys.executable)
    bare = tmp_path / "bare"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(bare)], check=True)
    assert not worker._python_has_mlsweep(str(bare / "bin" / "python"))
    assert worker._run_python(["python3", "x.py"], {"PATH": str(bare / "bin")}) == str(bare / "bin" / "python3")
