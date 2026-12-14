"""Default Python environment for runs that bring none.

A run whose workspace and remote_dir have no ``.venv`` gets one built from the
project's standard dependency declaration, the same thing ``pip install .`` reads:

  1. ``pyproject.toml`` with a ``[project]`` table
  2. ``requirements.txt``
  3. ``setup.py`` / ``setup.cfg``

Environments are not portable between machines, so each worker builds its own.
When the dependencies are a self-contained list (static ``[project].dependencies``,
or a ``requirements.txt`` with no local paths or includes), the venv holds only
those dependencies and is cached per machine under a hash of the list, the
interpreter and the platform. The project's own code is not installed into it:
it changes with every submission, and the worker already puts the workspace on
``PYTHONPATH``. Anything else (``setup.py``, dynamic dependencies, ``-e .``) is
installed per run into the run's scratch directory, with pip's own cache making
repeat downloads cheap.
"""

from __future__ import annotations

import dataclasses
import fcntl
import hashlib
import json
import os
import platform
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Callable

try:
    import tomllib  # type: ignore[import-not-found]  # Python 3.11+
except ImportError:
    import tomli as tomllib  # Python < 3.11

MARKER = ".mlsweep-env"

# Runs a command with output streamed to the run's log; raises on failure.
RunCmd = Callable[[list[str], str], None]
Log = Callable[[str], None]
# Returns the path of a pip wheel (see ``_worker_bundle.pip_wheel``), for a
# Python without ensurepip.
GetPip = Callable[[], str]


def has_ensurepip() -> bool:
    """Whether this Python can put pip into the venvs it makes (Debian and Ubuntu
    leave ensurepip out unless python3-venv is installed)."""
    import importlib.util
    return importlib.util.find_spec("ensurepip") is not None


@dataclasses.dataclass
class EnvSpec:
    source: str               # the file the dependencies came from, for the log
    install: list[str]        # arguments to `pip install`
    cache_key: str | None     # None: not cacheable, build per run


def cache_root() -> str:
    """``$MLSWEEP_ENV_CACHE``, else ``$XDG_CACHE_HOME/mlsweep/envs`` (``~/.cache``)."""
    explicit = os.environ.get("MLSWEEP_ENV_CACHE")
    if explicit:
        return explicit
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "mlsweep", "envs")


def touch(venv_dir: str) -> None:
    """Mark a cached env as used now, so ``prune`` keeps it."""
    try:
        os.utime(os.path.join(venv_dir, MARKER))
    except OSError:
        pass


def prune(root: str, max_age: float, *, now: float) -> list[str]:
    """Delete the cached envs in *root* unused for *max_age* seconds, and builds
    that died part-way.  Returns the envs deleted.

    An env's last use is its marker's mtime, which ``ensure`` and ``touch``
    update.  Each env is checked under its build lock, so one being built or
    picked up by a run meanwhile is left alone.  Envs that runs still use are
    the caller's to ``touch`` first.
    """
    removed: list[str] = []
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return removed
    for name in names:
        venv_dir = os.path.join(root, name)
        if name.endswith(".lock") or name.startswith(".") or not os.path.isdir(venv_dir):
            continue
        try:
            lock = open(venv_dir + ".lock", "a")
        except OSError:
            continue
        with lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            try:
                used = os.stat(os.path.join(venv_dir, MARKER)).st_mtime
            except OSError:
                used = None  # no marker, so a build that died, which ensure() would redo
            if used is not None and now - used < max_age:
                continue
            # Moved aside under the lock, deleted after it, so a run waiting
            # for the lock builds a fresh env instead of using a half-deleted one.
            doomed = os.path.join(root, f".pruned-{name}-{os.getpid()}")
            try:
                os.rename(venv_dir, doomed)
            except OSError:
                continue
        shutil.rmtree(doomed, ignore_errors=True)
        removed.append(venv_dir)
    # Left by a prune that was killed while deleting.
    for name in names:
        if name.startswith(".pruned-"):
            shutil.rmtree(os.path.join(root, name), ignore_errors=True)
    return removed


def _key(source: str, deps: object) -> str:
    """Hash of everything that makes a cached env valid on this machine."""
    blob = json.dumps({
        "source": source,
        "deps": deps,
        "python": sys.version,
        "implementation": sys.implementation.name,
        "platform": sys.platform,
        "machine": platform.machine(),
    }, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


_LOCAL_REQ_PREFIXES = ("-r", "-c", "-e", "--requirement", "--constraint", "--editable",
                       ".", "/", "~", "file:")


def _requirements_self_contained(text: str) -> bool:
    """False when a line refers to other files or local paths, whose contents the hash
    of this file alone would not capture."""
    return not any(line.split(" #", 1)[0].strip().startswith(_LOCAL_REQ_PREFIXES)
                   for line in text.splitlines())


def detect(project_dir: str) -> EnvSpec | None:
    """Find the project's dependency declaration; None when it has none."""
    pyproject = os.path.join(project_dir, "pyproject.toml")
    if os.path.isfile(pyproject):
        with open(pyproject, "rb") as f:
            project = tomllib.load(f).get("project")
        if project is not None:
            if "dependencies" in project.get("dynamic", []):
                return EnvSpec("pyproject.toml", [project_dir], None)
            deps = sorted(project.get("dependencies", []))
            return EnvSpec("pyproject.toml", deps, _key("pyproject", deps))

    requirements = os.path.join(project_dir, "requirements.txt")
    if os.path.isfile(requirements):
        with open(requirements) as f:
            text = f.read()
        key = _key("requirements", text) if _requirements_self_contained(text) else None
        return EnvSpec("requirements.txt", ["-r", requirements], key)

    for name in ("setup.py", "setup.cfg"):
        if os.path.isfile(os.path.join(project_dir, name)):
            return EnvSpec(name, [project_dir], None)
    return None


def _build(venv_dir: str, spec: EnvSpec, project_dir: str, run: RunCmd,
           get_pip: GetPip | None, ensurepip: bool) -> None:
    if ensurepip:
        run([sys.executable, "-m", "venv", venv_dir], project_dir)
    else:
        if get_pip is None:
            raise RuntimeError(f"{sys.executable} has no ensurepip, so its venvs get no pip, and "
                               "no manager is at hand to supply one. Install python3-venv on this "
                               "host, or give the project a .venv")
        # The wheel runs as ``python pip.whl/pip``: the venv's Python installs it into itself.
        wheel = get_pip()
        run([sys.executable, "-m", "venv", "--without-pip", venv_dir], project_dir)
        run([os.path.join(venv_dir, "bin", "python"), os.path.join(wheel, "pip"), "install",
             "--no-index", "--disable-pip-version-check", "--quiet", wheel], project_dir)
    if spec.install:
        run([os.path.join(venv_dir, "bin", "python"), "-m", "pip", "install",
             "--disable-pip-version-check", *spec.install], project_dir)


def make_shim(shim: str) -> str:
    """Make *shim* a directory whose only entry links to this mlsweep package, and return it.

    Putting it on another interpreter's ``sys.path`` makes ``import mlsweep`` work there
    without exposing the rest of this environment (aiohttp, optuna and so on). Only
    modules that use the standard library alone can be imported that way, which
    covers ``mlsweep.logger`` and the sweep loading in ``mlsweep._sweep_eval``.
    Safe to repeat and to run concurrently: the link is put in place with a rename.
    """
    import mlsweep
    pkg = os.path.dirname(os.path.abspath(mlsweep.__file__))
    os.makedirs(shim, exist_ok=True)
    link = os.path.join(shim, "mlsweep")
    if os.path.realpath(link) != os.path.realpath(pkg):
        tmp = f"{link}.{os.getpid()}.{threading.get_ident()}.tmp"
        os.symlink(pkg, tmp)
        os.replace(tmp, link)
    return shim


def has_mlsweep(venv_dir: str) -> bool:
    """Whether the venv at *venv_dir* has mlsweep installed (a regular or editable install)."""
    import glob
    for site in glob.glob(os.path.join(venv_dir, "lib", "python*", "site-packages")):
        if (glob.glob(os.path.join(site, "mlsweep-*.dist-info"))
                or glob.glob(os.path.join(site, "mlsweep-*.egg-info"))
                or os.path.exists(os.path.join(site, "mlsweep.egg-link"))):
            return True
    return False


def _link_mlsweep(venv_dir: str) -> None:
    """Make the worker's own mlsweep importable in *venv_dir*, so ``MLSweepLogger`` works there.

    The venv holds only the project's dependencies, which rarely list mlsweep. A ``.pth`` file adds a small
    directory holding a link to this package (only mlsweep, not the worker's other packages), after the venv's
    own site-packages, so a version the project installs itself still wins. Safe to repeat, and to
    run concurrently on one venv: each file is put in place with a rename, so no run sees it half made.
    """
    import glob
    shim = make_shim(os.path.join(venv_dir, "mlsweep-shim"))
    tmp_suffix = f".{os.getpid()}.{threading.get_ident()}.tmp"
    for site in glob.glob(os.path.join(venv_dir, "lib", "python*", "site-packages")):
        pth = os.path.join(site, "zz-mlsweep-shim.pth")
        if not os.path.isfile(pth) or Path(pth).read_text().strip() != shim:
            with open(pth + tmp_suffix, "w") as f:
                f.write(shim + "\n")
            os.replace(pth + tmp_suffix, pth)


def ensure(spec: EnvSpec, project_dir: str, run_dir: str, run: RunCmd, log: Log,
           cache_dir: str | None = None, *, get_pip: GetPip | None = None,
           ensurepip: bool | None = None) -> str:
    """Return a venv satisfying *spec*, building it if needed, with the worker's mlsweep importable.

    Cached venvs live in *cache_dir*, by default ``cache_root()``.  When this
    Python has no ensurepip (*ensurepip*, by default ``has_ensurepip()``), the
    venv is made without pip and gets it from the wheel *get_pip* returns.
    """
    if ensurepip is None:
        ensurepip = has_ensurepip()
    venv_dir = _ensure_venv(spec, project_dir, run_dir, run, log, cache_dir or cache_root(),
                            get_pip, ensurepip)
    _link_mlsweep(venv_dir)
    return venv_dir


def _ensure_venv(spec: EnvSpec, project_dir: str, run_dir: str, run: RunCmd, log: Log, root: str,
                 get_pip: GetPip | None, ensurepip: bool) -> str:
    """Return a venv satisfying *spec*, building it if needed.

    Cacheable specs share one venv per machine, built once under a file lock so
    concurrent runs (and workers on the same host) wait for a single build. A venv
    is complete only once its marker is written; a build that died part-way is
    discarded and redone. Uncacheable specs get a fresh venv in *run_dir*.
    """
    if spec.cache_key is None:
        venv_dir = os.path.join(run_dir, "venv")
        log(f"[mlsweep] no .venv found; building a per-run env from {spec.source}\n")
        _build(venv_dir, spec, project_dir, run, get_pip, ensurepip)
        return venv_dir

    os.makedirs(root, exist_ok=True)
    venv_dir = os.path.join(root, spec.cache_key)
    marker = os.path.join(venv_dir, MARKER)
    with open(venv_dir + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if os.path.isfile(marker):
            os.utime(marker)  # last-used time, for pruning
            log(f"[mlsweep] no .venv found; using cached env {venv_dir} ({spec.source})\n")
            return venv_dir
        if os.path.exists(venv_dir):
            shutil.rmtree(venv_dir)
        log(f"[mlsweep] no .venv found; building cached env {venv_dir} from {spec.source}\n")
        _build(venv_dir, spec, project_dir, run, get_pip, ensurepip)
        with open(marker, "w") as f:
            json.dump({"source": spec.source, "install": spec.install,
                       "python": sys.version, "built": time.time()}, f)
    return venv_dir
