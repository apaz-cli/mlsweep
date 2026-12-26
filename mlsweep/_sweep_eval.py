"""Load sweep files in the project's Python, which may not be the one mlsweep runs in.

A sweep file is Python, and it can import whatever the project uses: numpy for
a log-spaced grid, or a config module of the project's own. When mlsweep is
installed apart from the project (``uv tool install``, pipx, another venv),
those imports fail in mlsweep's interpreter. So a sweep file loads in the
active virtualenv (``$VIRTUAL_ENV``), or else in the nearest ``.venv`` at or
above the sweep file, unless that environment is mlsweep's own.

That interpreter runs this module from a shim directory (see
``_env.make_shim``), so it imports this mlsweep and none of mlsweep's
dependencies. This module, ``_lint``, ``_sweep`` and what they import must
therefore use the standard library alone. ``tests/test_sweep_eval.py`` checks
that rule.

The child loads and lints each file and sends back the findings and the sweep
settings, as a pickle of plain Python values. numpy scalars and arrays become
their Python equivalents, because the parent may not have numpy. EXCLUDE is a
function and can't be sent. Instead the child runs it over the grid and sends
the combos it rejected, and the parent's EXCLUDE checks against that list. The
parent's combos match the child's because continuous grid dims keep the values
they first sampled when OPTIONS is validated again.

The child writes its result to a file, which a ``print`` in a sweep file
can't corrupt. The child's own stdout and stderr are written to the
parent's ``sys.stdout`` and ``sys.stderr``. With ``--json`` those point at
stderr, the same as for a sweep file loaded in-process.
"""

from __future__ import annotations

import os
import pickle
import sys
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mlsweep._lint import Finding, lint_module
from mlsweep._sweep import SWEEP_SETTINGS, _load_module, generate_variations, sweep_info, validate_options

_PLAIN_HINT = "keep sweep settings to str, number, bool, None, list, tuple and dict"

# The boot script's exit code on a Python too old for mlsweep, and what it
# writes to stderr then.  A sweep file can exit with any code, so both are checked.
_TOO_OLD = 3
_TOO_OLD_MARK = "loading a sweep file needs Python 3.10 or newer"

# Run by the project's interpreter from the shim directory, which is then
# sys.path[0]. It must parse on old Pythons, to report them properly.
_BOOT = """\
import sys
if sys.version_info < (3, 10):
    sys.stderr.write("%s is Python %d.%d, and """ + _TOO_OLD_MARK + """\\n"
                     % (sys.executable, sys.version_info[0], sys.version_info[1]))
    sys.exit(""" + str(_TOO_OLD) + """)
from mlsweep._sweep_eval import child_main
child_main(sys.argv[1:])
"""


@dataclass
class Loaded:
    """A sweep file loaded and linted, or the reason it could not be loaded."""
    path: str
    module: types.ModuleType | None  # None when the file could not be loaded
    error: str | None                # why not, e.g. "ModuleNotFoundError(...)"
    findings: list[Finding]


def project_python(sweep_file: str, env: Mapping[str, str] = os.environ, prefix: str = sys.prefix) -> str | None:
    """The interpreter that should load *sweep_file*, or None for this one.

    *prefix* is this interpreter's environment (``sys.prefix``). A venv that
    resolves to it means mlsweep is installed in the project, so the file
    loads in-process as it always has. A ``$VIRTUAL_ENV`` with no python in
    it (deleted since it was activated) is passed over.
    """
    own = os.path.realpath(prefix)
    active = env.get("VIRTUAL_ENV")
    if active:
        if os.path.realpath(active) == own:
            return None
        python = os.path.join(active, "bin", "python")
        if os.path.isfile(python) and os.access(python, os.X_OK):
            return python
    here = Path(sweep_file).resolve().parent
    for base in (here, *here.parents):
        venv = base / ".venv"
        venv_python = venv / "bin" / "python"
        # A half-deleted venv keeps its pyvenv.cfg: look further up instead.
        if (venv / "pyvenv.cfg").is_file() and os.access(venv_python, os.X_OK):
            return None if os.path.realpath(venv) == own else str(venv_python)
    return None


def load_sweeps(
    paths: Sequence[str],
    *,
    check_description: bool = True,
    env: Mapping[str, str] = os.environ,
    prefix: str = sys.prefix,
    run: Callable[..., Any] | None = None,
) -> list[Loaded]:
    """Load and lint each sweep file in *paths*, each in its project's Python. Keeps the order.

    *check_description* is passed to ``lint_module``. *env* and *prefix* pick the
    interpreter (see ``project_python``). *run* starts the child (default
    ``subprocess.run``).
    """
    groups: dict[str | None, list[str]] = {}
    for p in paths:
        groups.setdefault(project_python(p, env, prefix), []).append(p)
    done: dict[str, Loaded] = {}
    for python, group in groups.items():
        loaded = (_load_here(group, check_description) if python is None
                  else _load_there(group, python, check_description, run))
        done.update((x.path, x) for x in loaded)
    return [done[p] for p in paths]


def _load_here(paths: Sequence[str], check_description: bool) -> list[Loaded]:
    out = []
    before = set(sys.modules)
    path_before = set(sys.path)
    prev: Path | None = None
    for path in paths:
        folder = Path(path).resolve().parent
        if prev is not None and folder != prev:
            _forget_folder(prev, before, path_before)
        prev = folder
        try:
            mod = _load_module(path)
        except (Exception, SystemExit) as exc:  # a sys.exit() at import fails that file only
            out.append(Loaded(path, None, repr(exc), []))
            continue
        out.append(Loaded(path, mod, None, lint_module(mod, path, check_description=check_description)))
    return out


def _forget_folder(folder: Path, keep: set[str], keep_path: set[str]) -> None:
    """Drop the modules that sweeps in *folder* imported from it, and the folder from sys.path.

    Sweeps in another folder may have a helper of the same name (``_common.py``),
    which would otherwise come from the cache.  Modules loaded before linting
    began (*keep*), and mlsweep's own, stay, as do sys.path entries that were
    there already (*keep_path*).
    """
    for name, mod in list(sys.modules.items()):
        if name in keep or name == "mlsweep" or name.startswith("mlsweep."):
            continue
        file = getattr(mod, "__file__", None)
        if not file:
            continue
        try:
            inside = Path(file).resolve().is_relative_to(folder)
        except (OSError, ValueError):
            continue
        if inside:
            del sys.modules[name]
    sys.path[:] = [p for p in sys.path if p in keep_path or Path(p or ".").resolve() != folder]


# ── Parent side ────────────────────────────────────────────────────────────────


def _load_there(paths: Sequence[str], python: str, check_description: bool,
                run: Callable[..., Any] | None) -> list[Loaded]:
    import subprocess
    import tempfile

    from mlsweep._env import make_shim

    def failed(why: str) -> list[Loaded]:
        return [Loaded(p, None, why, []) for p in paths]

    with tempfile.TemporaryDirectory(prefix="mlsweep-load-") as tmp:
        shim = make_shim(os.path.join(tmp, "shim"))
        boot = os.path.join(shim, "mlsweep_load.py")
        Path(boot).write_text(_BOOT)
        result = os.path.join(tmp, "result.pickle")
        argv = [python, boot, result, "1" if check_description else "0", *paths]
        try:
            proc = (run or subprocess.run)(argv, capture_output=True)
        except OSError as exc:
            return failed(f"can't run {python}: {exc}")
        out, err = proc.stdout.decode(errors="replace"), proc.stderr.decode(errors="replace")
        if out:
            sys.stdout.write(out)
            sys.stdout.flush()
        last = err.strip().splitlines()[-1] if err.strip() else ""
        if proc.returncode == _TOO_OLD and last.endswith(_TOO_OLD_MARK):
            return failed(last)
        if err:
            sys.stderr.write(err)
            sys.stderr.flush()
        if proc.returncode != 0 or not os.path.exists(result):
            return failed(f"loading the sweep in {python} failed (exit code {proc.returncode})")
        raw = Path(result).read_bytes()
    return [_rebuild(p, blob, python) for p, blob in zip(paths, pickle.loads(raw))]


def _rebuild(path: str, blob: bytes, python: str) -> Loaded:
    """The parent's stand-in for the module the child loaded."""
    try:
        r = pickle.loads(blob)
    except Exception as exc:
        return Loaded(path, None, f"a sweep setting holds a value that only {python} can read "
                                  f"({exc!r}); {_PLAIN_HINT}", [])
    if r["error"] is not None:
        return Loaded(path, None, f"{r['error']} (loaded with {python})", [])
    mod = types.ModuleType(Path(path).stem)
    mod.__file__ = path
    for name, value in r["settings"].items():
        setattr(mod, name, value)
    if r["has_exclude"]:
        setattr(mod, "EXCLUDE", _Rejected(r["excluded"], r["exclude_error"], python))
    return Loaded(path, mod, None, [Finding(sev, msg) for sev, msg in r["findings"]])


class _Rejected:
    """EXCLUDE as the child ran it: true for each combo it rejected."""

    def __init__(self, keys: list[str] | None, error: str | None, python: str) -> None:
        self.keys = None if keys is None else set(keys)
        self.error = error
        self.python = python

    def __call__(self, combo: dict[str, Any]) -> bool:
        if self.error is not None:
            raise RuntimeError(f"EXCLUDE raised {self.error} (run with {self.python})")
        if self.keys is None:
            raise RuntimeError("EXCLUDE was not run on this sweep's grid")
        return _key(combo) in self.keys


# ── Child side ─────────────────────────────────────────────────────────────────


def child_main(argv: list[str]) -> None:
    """Entry point in the project's Python: ``RESULT CHECK_DESCRIPTION PATH...``."""
    result, check, *paths = argv
    data = pickle.dumps([_pickled(_child_load(p, check == "1")) for p in paths], protocol=4)
    with open(result + ".tmp", "wb") as f:
        f.write(data)
    os.replace(result + ".tmp", result)


def _pickled(out: dict[str, Any]) -> bytes:
    """*out* pickled on its own, so one file's odd setting doesn't fail the others."""
    try:
        return pickle.dumps(out, protocol=4)
    except Exception as exc:
        return pickle.dumps({**_empty(), "error": f"a sweep setting holds a value that can't be sent "
                                                  f"back to mlsweep ({exc!r}); {_PLAIN_HINT}"}, protocol=4)


def _empty() -> dict[str, Any]:
    return {"error": None, "findings": [], "settings": {},
            "has_exclude": False, "excluded": None, "exclude_error": None}


def _child_load(path: str, check_description: bool) -> dict[str, Any]:
    [loaded] = _load_here([path], check_description)
    out = {**_empty(), "error": loaded.error}
    mod = loaded.module
    if mod is None:
        return out
    out["findings"] = [(f.severity, f.message) for f in loaded.findings]
    if callable(getattr(mod, "EXCLUDE", None)):
        out["has_exclude"] = True
        try:
            out["excluded"] = _excluded(mod, path)
        except Exception as exc:  # EXCLUDE is user code
            out["exclude_error"] = repr(exc)
    # After _excluded, so OPTIONS goes with the values its grid was expanded from.
    out["settings"] = {name: _plain(getattr(mod, name)) for name in SWEEP_SETTINGS
                       if hasattr(mod, name) and not (name == "EXCLUDE" and out["has_exclude"])}
    return out


def _excluded(mod: types.ModuleType, path: str) -> list[str] | None:
    """Keys of the grid combos EXCLUDE rejects, or None when there is no grid to expand."""
    try:
        info = sweep_info(mod, path)
        validate_options(info["options"], method=info["method"])
    except Exception:
        return None  # the parent hits the same error reading the settings
    if info["method"] != "grid":
        return None
    exclude = info["exclude"]
    rejected: list[str] = []

    def record(combo: dict[str, Any]) -> bool:
        if exclude(combo):
            rejected.append(_key(combo))
            return True
        return False

    generate_variations(info["name"], info["options"], record, info["extra_flags"])
    return rejected


def _key(combo: dict[str, Any]) -> str:
    return repr(_plain(combo))


_SCALARS = (type(None), bool, int, float, complex, str, bytes)


def _plain(v: Any) -> Any:
    """*v* with numpy scalars and arrays (anything with ``tolist``) turned into plain Python values."""
    t = type(v)
    if t in _SCALARS:
        return v
    if t is dict:
        return {_plain(k): _plain(x) for k, x in v.items()}
    if t is list:
        return [_plain(x) for x in v]
    if t is tuple:
        return tuple(_plain(x) for x in v)
    if t in (set, frozenset):
        return t(_plain(x) for x in v)
    if callable(getattr(v, "tolist", None)):
        return _plain(v.tolist())
    for base in (bool, int, float, str):
        if isinstance(v, base):
            return base(v)
    return v
