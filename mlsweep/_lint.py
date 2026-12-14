"""``mlsweep lint``: find sweep-file mistakes that would otherwise pass silently.

``load_sweep_file`` rejects what it can't use, but it ignores names it doesn't
know, so ``OPTIMZE = {...}`` submits a grid sweep with no optimizer.  The lint
checks here catch that kind of mistake, plus flags two dims both pass, flag
values no run can use, and settings that contradict each other.

An error stops ``mlsweep run``; a warning is printed and the sweep goes ahead.

With no files, ``mlsweep lint`` checks everything: each sweep file in the
project (found by its ``mlsweep_run`` shebang) and each experiment on the
manager, for which the only check so far is a missing description.
"""

from __future__ import annotations

import collections
import difflib
import os
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from mlsweep._sweep import (
    ExcludeCombos,
    OPTIMIZE_KEYS,
    PRUNE_KEYS,
    SWEEP_SETTINGS,
    count_expected,
    generate_variations,
    sweep_info,
    validate_options,
)

Severity = Literal["error", "warning"]

# More runs than this in a grid gets a warning: it is usually a dim too many.
LARGE_GRID = 2000


@dataclass
class Finding:
    severity: Severity
    message: str

    def __str__(self) -> str:
        return f"{self.severity}: {self.message}"


def _did_you_mean(name: str, known: frozenset[str] | set[str]) -> str | None:
    match = difflib.get_close_matches(name, sorted(known), n=1, cutoff=0.75)
    return match[0] if match else None


def _misspelled_settings(mod: types.ModuleType) -> list[Finding]:
    """Upper-case names that look like a misspelled sweep setting.

    Other upper-case names are left alone, since sweep files often keep their
    own constants (``BASE_LR = 3e-4``).  A leading underscore marks a name as
    the file's own, so it is never flagged.
    """
    out = []
    for name in vars(mod):
        if name.startswith("_") or not name.isupper() or name in SWEEP_SETTINGS:
            continue
        guess = _did_you_mean(name, SWEEP_SETTINGS)
        if guess is not None:
            out.append(Finding("error", f"{name} is not a sweep setting, so it is ignored. Did you mean "
                                        f"{guess}? (Name your own constants _{name} to silence this.)"))
    return out


def _unknown_keys(setting: str, value: Any, known: frozenset[str]) -> list[Finding]:
    if not isinstance(value, dict):
        return []
    out = []
    for key in sorted(set(value) - known):
        guess = _did_you_mean(str(key), known)
        hint = f" Did you mean {guess!r}?" if guess else f" It takes {sorted(known)}."
        out.append(Finding("error", f"{setting} has unknown key {key!r}.{hint}"))
    return out


def _walk_dims(options: dict[str, Any], path: str = "") -> list[tuple[str, dict[str, Any]]]:
    """(display path, spec) of every dim in an OPTIONS tree, subdim children included."""
    out = []
    for key, spec in options.items():
        if not isinstance(spec, dict):
            continue
        here = f"{path}{key}"
        out.append((here, spec))
        for sub_key, sub in spec.items():
            if sub_key.startswith(".") and isinstance(sub, dict):
                out += _walk_dims({k: v for k, v in sub.items() if k.startswith(".")}, f"{here}{sub_key}")
    return out


def _dim_findings(options: dict[str, Any]) -> list[Finding]:
    """Per-dim checks on the raw OPTIONS, before validation fills in defaults."""
    out = []
    for path, spec in _walk_dims(options):
        flags, values = spec.get("flags"), spec.get("values")
        if isinstance(flags, dict) and values is not None:
            unused = [k for k in flags if k not in list(values)]
            if unused:
                out.append(Finding("warning", f"dim {path}: flags given for {unused}, which are not in its "
                                              "values, so no run uses them"))
        if values is not None and len(list(values)) != len(set(map(repr, values))):
            out.append(Finding("error", f"dim {path}: values repeat, so runs would repeat"))
        if spec.get("monotonic") and values is not None and len(list(values)) < 2:
            out.append(Finding("warning", f"dim {path}: monotonic needs at least two values to skip anything"))
    return out


def _flag_tokens(overrides: list[str]) -> list[str]:
    """The option names in a run's flags (``--lr`` of ``--lr 0.1`` or ``--lr=0.1``)."""
    return [tok.split("=", 1)[0] for tok in overrides
            if tok.startswith("-") and len(tok) > 1 and not _is_number(tok)]


def _is_number(tok: str) -> bool:
    try:
        float(tok)
    except ValueError:
        return False
    return True


def _variation_findings(variations: list[dict[str, Any]]) -> list[Finding]:
    out = []
    names = collections.Counter(v["name"] for v in variations)
    dups = sorted(n for n, c in names.items() if c > 1)
    if dups:
        out.append(Finding("error", f"{len(dups)} run name(s) collide, e.g. {dups[0]}. Give each dim a "
                                    "'name' (or distinct values) so every run name is unique."))
    repeated: dict[str, tuple[str, list[str]]] = {}  # flag -> (example run, the values it gets)
    runs_with: collections.Counter[str] = collections.Counter()
    for var in variations:
        counts = collections.Counter(_flag_tokens(var["overrides"]))
        for flag, n in counts.items():
            if n > 1:
                runs_with[flag] += 1
                if flag not in repeated:
                    repeated[flag] = (var["name"], _flag_values(var["overrides"], flag))
    for flag, (run, values) in sorted(repeated.items()):
        given = ", then ".join(values)
        out.append(Finding("warning", f"{flag} is passed more than once in {runs_with[flag]} run(s), e.g. {run} "
                                      f"gets {given}. Two dims, or a dim and EXTRA_FLAGS, set it, and the "
                                      f"script usually keeps the last ({values[-1]}). Fine for an arm that "
                                      "overrides the base on purpose."))
    return out


def _flag_values(overrides: list[str], flag: str) -> list[str]:
    """What *flag* is given each time it appears in *overrides*, in order."""
    out = []
    for i, tok in enumerate(overrides):
        name, eq, value = tok.partition("=")
        if name != flag or not tok.startswith("-"):
            continue
        if eq:
            out.append(value)
        elif i + 1 < len(overrides) and not (overrides[i + 1].startswith("-") and not _is_number(overrides[i + 1])):
            out.append(overrides[i + 1])
        else:
            out.append("(no value)")
    return out


def lint_module(mod: types.ModuleType, path: str | Path, *, check_description: bool = True) -> list[Finding]:
    """Every finding for a loaded sweep module, errors first.

    ``mlsweep run`` passes *check_description* False: --description can supply
    one, so it checks the experiment after submitting instead.
    """
    findings = _misspelled_settings(mod)
    description = getattr(mod, "DESCRIPTION", None)
    if check_description and not (isinstance(description, str) and description.strip()):
        findings.append(Finding("warning", "no DESCRIPTION, so the experiment has none unless "
                                           "`mlsweep run` gets --description"))
    key_errors = (_unknown_keys("OPTIMIZE", getattr(mod, "OPTIMIZE", None), OPTIMIZE_KEYS)
                  + _unknown_keys("PRUNE", getattr(mod, "PRUNE", None), PRUNE_KEYS))
    if key_errors:
        return _sorted(findings + key_errors)  # sweep_info would only repeat them
    try:
        info = sweep_info(mod, path)
    except ValueError as exc:
        return _sorted(findings + [Finding("error", str(exc).removeprefix(f"{path}: "))])

    optimize = info["optimize"] or {}
    if info["method"] == "grid" and "budget" in optimize:
        findings.append(Finding("error", "OPTIMIZE has a budget but no method='bayes', so it runs as a "
                                         "grid and the budget is ignored"))
    if info["metric"] is None and info["goal"] is not None:
        findings.append(Finding("warning", "GOAL is set without METRIC, so nothing is ranked by it"))
    if info["metric"] is not None and info["goal"] is None:
        findings.append(Finding("warning", f"METRIC {info['metric']!r} has no GOAL; `mlsweep best` assumes "
                                           "minimize"))

    options = info["options"]
    if not isinstance(options, dict):
        return _sorted(findings + [Finding("error", "OPTIONS must be a dict")])
    findings += _dim_findings(options)
    try:
        validate_options(options, method=info["method"])
    except (ValueError, TypeError, AttributeError) as exc:
        return _sorted(findings + [Finding("error", f"OPTIONS: {exc}")])

    if info["method"] == "grid":
        expected = count_expected(options)
        if expected > LARGE_GRID:
            findings.append(Finding("warning", f"the grid has {expected} runs"))
        else:
            try:
                variations = generate_variations(info["name"], options, info["exclude"], info["extra_flags"])
            except Exception as exc:  # EXCLUDE is user code
                return _sorted(findings + [Finding("error", f"generating runs failed: {exc!r}")])
            if not variations:
                findings.append(Finding("error", "the sweep has no runs (EXCLUDE removes every combo)"))
            findings += _variation_findings(variations)
            if not info["command"]:
                empty = [v["name"] for v in variations if not v["overrides"]]
                if empty:
                    findings.append(Finding("error", f"COMMAND is empty and {len(empty)} run(s) get no flags "
                                                     f"from their dims, so they have no command (e.g. {empty[0]})"))
                flagged = [v for v in variations if v["overrides"] and v["overrides"][0].startswith("-")]
                if flagged:
                    findings.append(Finding("error", f"COMMAND is empty, so run {flagged[0]['name']} would start "
                                                     f"with {flagged[0]['overrides'][0]!r}. EXTRA_FLAGS go out "
                                                     "first, then each dim's flags in OPTIONS order, so put "
                                                     "the dim that supplies the command first in OPTIONS "
                                                     "and leave EXTRA_FLAGS empty."))
            exclude = info["exclude"]
            if isinstance(exclude, ExcludeCombos):
                for entry, hits in zip(exclude.entries, exclude.hits):
                    if not hits:
                        findings.append(Finding("warning", f"EXCLUDE entry {entry!r} matches no run; check "
                                                           "its dim names and values against the combos"))
    return _sorted(findings)


def _sorted(findings: list[Finding]) -> list[Finding]:
    return sorted(findings, key=lambda f: f.severity != "error")


# Directories never searched for sweep files.
_SKIP_DIRS = frozenset({"node_modules", "__pycache__", "site-packages", "venv", "env"})


def is_sweep_file(path: str | Path) -> bool:
    """True for a file whose first line is an ``mlsweep_run`` shebang."""
    try:
        with open(path, "rb") as f:
            first = f.readline(200)
    except OSError:
        return False
    return first.startswith(b"#!") and b"mlsweep_run" in first


def find_sweep_files(root: str | Path) -> list[str]:
    """Every sweep file under *root*, skipping hidden and virtualenv directories."""
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d not in _SKIP_DIRS
                             and not os.path.exists(os.path.join(dirpath, d, "pyvenv.cfg")))
        for name in sorted(filenames):
            if name.endswith(".py") and is_sweep_file(os.path.join(dirpath, name)):
                found.append(os.path.relpath(os.path.join(dirpath, name)))
    return found


def lint_experiments(experiments: list[dict[str, Any]]) -> dict[str, list[Finding]]:
    """Findings for the manager's experiments, keyed ``campaign/experiment_id``."""
    out: dict[str, list[Finding]] = {}
    for e in experiments:
        findings = []
        if not str(e.get("note") or "").strip():
            findings.append(Finding("warning", "no description. Add one with: mlsweep rename "
                                               f"{e['experiment_id']} --description \"...\""))
        out[f"{e.get('campaign') or '?'}/{e['experiment_id']}"] = findings
    return out


def lint_file(path: str | Path) -> list[Finding]:
    """Every finding for the sweep file at *path*."""
    return lint_files([str(path)])[str(path)]


def lint_files(paths: list[str]) -> dict[str, list[Finding]]:
    """Every finding for each sweep file in *paths*, each loaded in its project's Python."""
    from mlsweep._sweep_eval import load_sweeps
    return {x.path: x.findings if x.module is not None else [Finding("error", f"cannot load: {x.error}")]
            for x in load_sweeps(paths)}
