"""Sweep files load in the project's Python (mlsweep._sweep_eval), plus the other pieces that make
``uv tool install mlsweep`` work: the worker's mlsweep shim for a project venv, and pip in the tool venv.

The project venvs here are made with ``python -m venv --without-pip`` and hold a module of their
own, ``fakenum``, that this test process can't import. A sweep file that imports it only loads if
mlsweep really ran it in the project's interpreter. ``fakenum.Num`` stands in for a numpy scalar:
it has ``tolist``, so it comes back as a plain float.
"""

import glob
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from mlsweep import _env
from mlsweep._sweep import generate_variations, sweep_info, validate_options
from mlsweep._sweep_eval import load_sweeps, project_python
from mlsweep.worker import _add_mlsweep_shim

REPO = Path(__file__).resolve().parent.parent

FAKENUM = """\
class Num:
    def __init__(self, v):
        self.v = v
    def tolist(self):
        return self.v
    def __gt__(self, other):
        return self.v > other
    def __eq__(self, other):
        return self.v == (other.v if isinstance(other, Num) else other)
    def __hash__(self):
        return hash(self.v)
    def __str__(self):
        return str(self.v)

class Opaque:
    pass
"""

SWEEP = """\
#!/usr/bin/env mlsweep_run
import fakenum
print("printed by the sweep file")
DESCRIPTION = "loads in the project's Python"
COMMAND = ["python", "train.py"]
OPTIONS = {
    ".lr": {"values": [fakenum.Num(0.1), fakenum.Num(0.01)], "flags": "--lr"},
    ".bs": {"values": [16, 32], "flags": "--bs"},
    ".wd": {"distribution": "uniform", "min": 0.0, "max": 1.0, "samples": 3, "flags": "--wd"},
}
def EXCLUDE(combo):
    return combo["bs"] == 32 and combo["lr"] > 0.05
"""


def _project(tmp_path: Path, sweep: str = SWEEP) -> Path:
    """A project dir with a pip-less .venv that holds fakenum, and sweep.py."""
    venv = tmp_path / ".venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True)
    [site] = glob.glob(str(venv / "lib" / "python*" / "site-packages"))
    Path(site, "fakenum.py").write_text(FAKENUM)
    (tmp_path / "sweep.py").write_text(sweep)
    return tmp_path


def _env_without_venv() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}


# ── Which interpreter ─────────────────────────────────────────────────────────


def _venv_with_python(path: Path) -> str:
    """A directory that passes for a venv: it has an executable bin/python."""
    (path / "bin").mkdir(parents=True)
    (path / "bin" / "python").write_text("#!/bin/sh\n")
    (path / "bin" / "python").chmod(0o755)
    return str(path)


def test_project_python_prefers_the_active_venv(tmp_path):
    other = _venv_with_python(tmp_path / "other")
    assert project_python(str(tmp_path / "s.py"), {"VIRTUAL_ENV": other}, sys.prefix) == f"{other}/bin/python"


def test_project_python_passes_over_an_active_venv_that_is_gone(tmp_path):
    gone = {"VIRTUAL_ENV": str(tmp_path / "deleted")}
    assert project_python(str(tmp_path / "s.py"), gone, sys.prefix) is None
    _venv_with_python(tmp_path / ".venv")
    (tmp_path / ".venv" / "pyvenv.cfg").write_text("")
    assert project_python(str(tmp_path / "s.py"), gone, sys.prefix) == str(tmp_path / ".venv" / "bin" / "python")


def test_project_python_is_none_when_the_active_venv_is_mlsweeps_own(tmp_path):
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "pyvenv.cfg").write_text("")
    assert project_python(str(tmp_path / "s.py"), {"VIRTUAL_ENV": sys.prefix}, sys.prefix) is None


def test_project_python_finds_the_nearest_venv_above_the_sweep(tmp_path):
    _venv_with_python(tmp_path / ".venv")
    (tmp_path / ".venv" / "pyvenv.cfg").write_text("")
    (tmp_path / "sweeps").mkdir()
    sweep = str(tmp_path / "sweeps" / "s.py")
    assert project_python(sweep, {}, sys.prefix) == str(tmp_path / ".venv" / "bin" / "python")
    # mlsweep installed in that venv: load in-process, as before.
    assert project_python(sweep, {}, str(tmp_path / ".venv")) is None


def test_project_python_passes_over_a_venv_with_no_python(tmp_path):
    """A half-deleted venv keeps its pyvenv.cfg; the one above it is used."""
    _venv_with_python(tmp_path / ".venv")
    (tmp_path / ".venv" / "pyvenv.cfg").write_text("")
    (tmp_path / "proj" / ".venv").mkdir(parents=True)
    (tmp_path / "proj" / ".venv" / "pyvenv.cfg").write_text("")
    sweep = str(tmp_path / "proj" / "s.py")
    assert project_python(sweep, {}, sys.prefix) == str(tmp_path / ".venv" / "bin" / "python")


def test_project_python_is_none_without_a_venv(tmp_path):
    assert project_python(str(tmp_path / "s.py"), {}, sys.prefix) is None


# ── Loading in the project's Python ───────────────────────────────────────────


def test_a_sweep_importing_a_project_package_loads_and_excludes(tmp_path, capsys):
    proj = _project(tmp_path)
    [loaded] = load_sweeps([str(proj / "sweep.py")], env={}, prefix=sys.prefix)
    assert loaded.error is None, loaded.error
    assert loaded.findings == []
    assert "printed by the sweep file" in capsys.readouterr().out

    info = sweep_info(loaded.module, loaded.path)
    validate_options(info["options"], method=info["method"])
    assert info["options"][".lr"]["values"] == [0.1, 0.01]  # fakenum.Num came back as floats
    variations = generate_variations(info["name"], info["options"], info["exclude"], info["extra_flags"])
    combos = [v["combo"] for v in variations]
    assert len(combos) == 9  # 2 lr x 2 bs x 3 wd, less the 3 EXCLUDE rejects
    assert not any(c["bs"] == 32 and c["lr"] == 0.1 for c in combos)


def test_validating_options_again_keeps_the_sampled_values():
    options = {".wd": {"distribution": "uniform", "min": 0.0, "max": 1.0, "samples": 4, "flags": "--wd"}}
    validate_options(options)
    first = list(options[".wd"]["_values"])
    validate_options(options)
    assert options[".wd"]["_values"] == first


def test_an_import_error_names_the_interpreter(tmp_path):
    proj = _project(tmp_path, "import not_installed_anywhere\n")
    [loaded] = load_sweeps([str(proj / "sweep.py")], env={}, prefix=sys.prefix)
    assert loaded.module is None
    assert "not_installed_anywhere" in loaded.error and str(proj / ".venv" / "bin" / "python") in loaded.error


def test_a_value_only_the_project_can_read_is_a_clear_error(tmp_path):
    proj = _project(tmp_path, SWEEP + 'UPLOAD_EXCLUDE = [fakenum.Opaque()]\n')
    [loaded] = load_sweeps([str(proj / "sweep.py")], env={}, prefix=sys.prefix)
    assert loaded.module is None
    assert "only" in loaded.error and "fakenum" in loaded.error


def test_a_value_the_child_cannot_pickle_fails_only_that_file(tmp_path):
    proj = _project(tmp_path, SWEEP + "class Local:\n    pass\nUPLOAD_EXCLUDE = [Local()]\n")
    (proj / "good.py").write_text(SWEEP)
    bad, good = load_sweeps([str(proj / "sweep.py"), str(proj / "good.py")], env={}, prefix=sys.prefix)
    assert bad.module is None and "can't be sent back" in bad.error
    assert good.error is None


def test_too_old_a_python_is_reported(tmp_path):
    def old_python(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 3, b"", b"/x/python is Python 3.8, and loading a sweep "
                                                         b"file needs Python 3.10 or newer\n")
    env = {"VIRTUAL_ENV": _venv_with_python(tmp_path / "x")}
    [loaded] = load_sweeps([str(tmp_path / "s.py")], env=env, prefix=sys.prefix, run=old_python)
    assert loaded.error == "/x/python is Python 3.8, and loading a sweep file needs Python 3.10 or newer"


def test_a_sweep_file_that_exits_is_not_taken_for_an_old_python(tmp_path):
    proj = _project(tmp_path, "import sys\nsys.exit(3)\n")
    (proj / "good.py").write_text(SWEEP)
    bad, good = load_sweeps([str(proj / "sweep.py"), str(proj / "good.py")], env={}, prefix=sys.prefix)
    assert bad.module is None and "SystemExit(3)" in bad.error
    assert good.error is None


def test_sweep_loading_imports_only_the_standard_library(tmp_path):
    # -I -S: no site-packages and no PYTHONPATH, so only the stdlib and the shim are importable.
    shim = _env.make_shim(str(tmp_path / "shim"))
    r = subprocess.run([sys.executable, "-I", "-S", "-c",
                        f"import sys; sys.path.insert(0, {shim!r}); import mlsweep._sweep_eval, mlsweep.logger"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# ── Through the CLI ───────────────────────────────────────────────────────────


def _cli(proj: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "mlsweep", *args], cwd=proj, env=_env_without_venv(),
                          capture_output=True, text=True)


def test_validate_json_keeps_sweep_prints_off_stdout(tmp_path):
    proj = _project(tmp_path)
    r = _cli(proj, "run", "sweep.py", "--validate", "--json")
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert (out["combinations"], out["excluded"]) == (9, 3)
    assert "printed by the sweep file" in r.stderr


def test_validate_shows_sweep_prints(tmp_path):
    r = _cli(_project(tmp_path), "run", "sweep.py", "--validate")
    assert r.returncode == 0, r.stderr
    assert "printed by the sweep file" in r.stdout and "Total combinations:" in r.stdout


def test_lint_loads_in_the_project_python(tmp_path):
    r = _cli(_project(tmp_path), "lint", "sweep.py")
    assert r.returncode == 0, r.stdout + r.stderr


# ── Worker: the project's own venv without mlsweep ────────────────────────────


def test_has_mlsweep(tmp_path):
    site = tmp_path / "lib" / "python3.12" / "site-packages"
    site.mkdir(parents=True)
    assert not _env.has_mlsweep(str(tmp_path))
    (site / "mlsweep-4.0.0.dist-info").mkdir()
    assert _env.has_mlsweep(str(tmp_path))


def test_worker_shim_lets_a_project_venv_import_the_logger(tmp_path):
    proj = _project(tmp_path, "")
    python = str(proj / ".venv" / "bin" / "python")
    probe = [python, "-c", "import mlsweep.logger"]
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": "/somewhere"}
    assert subprocess.run(probe, env=env, cwd=tmp_path, capture_output=True).returncode != 0

    _add_mlsweep_shim(env, str(proj / ".venv"), str(tmp_path / "scratch"))
    assert env["PYTHONPATH"] == f"/somewhere{os.pathsep}{tmp_path / 'scratch' / '.mlsweep-shim'}"
    r = subprocess.run(probe, env=env, cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_worker_shim_leaves_a_venv_with_mlsweep_alone(tmp_path):
    [site] = glob.glob(str(_project(tmp_path, "") / ".venv" / "lib" / "python*" / "site-packages"))
    Path(site, "mlsweep-1.0.0.dist-info").mkdir()
    env: dict[str, str] = {}
    _add_mlsweep_shim(env, str(tmp_path / ".venv"), str(tmp_path / "scratch"))
    assert env == {}


# ── uv tool install ───────────────────────────────────────────────────────────


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
def test_uv_tool_install_has_pip_and_loads_project_sweeps(tmp_path):
    tools, bins = tmp_path / "tools", tmp_path / "bin"
    env = {**_env_without_venv(), "UV_TOOL_DIR": str(tools), "UV_TOOL_BIN_DIR": str(bins)}
    r = subprocess.run(["uv", "tool", "install", str(REPO)], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    # The manager builds the remote workers' wheel with `python -m pip`.
    pip = subprocess.run([str(tools / "mlsweep" / "bin" / "python"), "-m", "pip", "--version"],
                         capture_output=True, text=True)
    assert pip.returncode == 0, pip.stderr

    proj = _project(tmp_path / "proj")
    r = subprocess.run([str(bins / "mlsweep"), "run", "sweep.py", "--validate", "--json"], cwd=proj, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["combinations"] == 9
