"""Reclaiming disk space in a worker's scratch directory.

A run's scratch directory is normally deleted when the manager acknowledges its
result with ``MsgCleanup(final=True)``.  What that misses (a worker that was
killed, a manager that restarted, outputs that could not be copied) is removed
here once nothing has written to it for a while.

Deletion is two steps.  The directory is first renamed into ``<root>/.trash``,
which is quick and atomic, so the caller can do it while holding its own lock
and no run can start in the directory halfway through its deletion.  The trash
is emptied afterwards, outside that lock, and again on the next sweep if
something in it could not be deleted.
"""

from __future__ import annotations

import fcntl
import functools
import os
import shutil
import sys
import uuid
from collections.abc import Callable, Iterator

TRASH = ".trash"
# A directory holding one of these is a run's.  The worker creates both when a run starts.
_RUN_MARKERS = ("training.log", "metrics.jsonl")

RunKey = tuple[str, str]


def _warn(text: str) -> None:
    print(f"[worker] {text}", file=sys.stderr, flush=True)


def discard(root: str, path: str) -> str | None:
    """Move *path* into *root*'s trash; returns where it went, or None if it is gone.

    Falls back to deleting it in place if it cannot be moved.
    """
    trash = os.path.join(root, TRASH)
    dest = os.path.join(trash, uuid.uuid4().hex)
    try:
        os.makedirs(trash, exist_ok=True)
        os.rename(path, dest)
        return dest
    except FileNotFoundError:
        return None
    except OSError:
        remove_tree(path)
        return None


def remove_tree(path: str) -> bool:
    """Delete *path* and everything under it.  Returns False, and logs why, if that fails."""
    try:
        shutil.rmtree(path)
        return True
    except FileNotFoundError:
        return True
    except OSError as exc:
        _warn(f"could not delete {path}: {exc}")
        return False


def empty_trash(root: str) -> None:
    trash = os.path.join(root, TRASH)
    try:
        entries = os.listdir(trash)
    except OSError:
        return
    for name in entries:
        remove_tree(os.path.join(trash, name))


def newest_mtime(path: str, depth: int) -> float:
    """The latest mtime of *path* and of everything up to *depth* levels below it."""
    try:
        newest = os.lstat(path).st_mtime
    except OSError:
        return 0.0
    if depth > 0:
        try:
            entries = list(os.scandir(path))
        except OSError:
            return newest
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                newest = max(newest, newest_mtime(entry.path, depth - 1))
            else:
                try:
                    newest = max(newest, entry.stat(follow_symlinks=False).st_mtime)
                except OSError:
                    pass
    return newest


def run_dirs(scratch: str) -> Iterator[tuple[RunKey, str]]:
    """Every run directory in *scratch*, as ((experiment, run_id), path).

    Names starting with a dot at the top level are the worker's own (the object
    cache, the trash, other workers' directories), never an experiment's.  A
    run_id with ``/`` is a nested directory, so experiments are searched down to
    the directories that hold a run's files.
    """
    try:
        experiments = sorted(e.name for e in os.scandir(scratch)
                             if e.is_dir(follow_symlinks=False) and not e.name.startswith("."))
    except OSError:
        return
    for experiment in experiments:
        exp_dir = os.path.join(scratch, experiment)
        for dirpath, dirnames, filenames in os.walk(exp_dir):
            if dirpath != exp_dir and any(m in filenames for m in _RUN_MARKERS):
                dirnames.clear()  # a run's own subdirectories are not runs
                yield (experiment, os.path.relpath(dirpath, exp_dir)), dirpath
            else:
                dirnames.sort()


def sweep_runs(
    scratch: str, max_age: float, *, now: float,
    claim: Callable[[RunKey, Callable[[], object]], bool],
) -> list[RunKey]:
    """Move the run directories left untouched for *max_age* seconds to the trash.

    *claim(key, discard_it)* decides for each candidate.  It returns False for a
    run the worker still holds, and otherwise calls *discard_it* while holding
    whatever lock keeps that run from starting meanwhile.  Returns the keys of
    the runs it removed.  Call ``empty_trash`` afterwards.
    """
    removed: list[RunKey] = []
    for key, path in list(run_dirs(scratch)):
        if now - newest_mtime(path, 1) < max_age:
            continue
        if claim(key, functools.partial(discard, scratch, path)):
            removed.append(key)
    return removed


def remove_empty_dirs(scratch: str, keep: Callable[[str], bool]) -> None:
    """Remove empty directories under each experiment directory, and the experiment
    directories left empty, except for the experiments *keep* names.

    Call it with *keep* answering under the lock that runs start under, since a
    starting run creates its directories without that lock.
    """
    try:
        experiments = [e.name for e in os.scandir(scratch)
                       if e.is_dir(follow_symlinks=False) and not e.name.startswith(".")]
    except OSError:
        return
    for experiment in experiments:
        if keep(experiment):
            continue
        for dirpath, _, _ in os.walk(os.path.join(scratch, experiment), topdown=False):
            try:
                os.rmdir(dirpath)  # only succeeds while empty
            except OSError:
                pass


def unclaimed_worker_dirs(base: str, max_age: float, *, now: float) -> list[str]:
    """Other workers' directories in *base* (``.worker-<port>``) that no worker
    holds, whose files are all older than *max_age* seconds.

    A worker holds the flock on its directory's ``.worker.lock`` while it runs.
    Each directory returned is moved to *base*'s trash while that lock is held
    here, so a worker starting on that port meanwhile finds it gone and makes a
    new one.
    """
    removed: list[str] = []
    try:
        names = sorted(n for n in os.listdir(base) if n.startswith(".worker-"))
    except OSError:
        return removed
    for name in names:
        path = os.path.join(base, name)
        if not os.path.isdir(path) or os.path.islink(path):
            continue
        try:
            with open(os.path.join(path, ".worker.lock"), "a") as lock:
                # Fails with BlockingIOError while its worker is running.
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                # Deep enough for <exp>/<run>/training.log, which a run appends to.
                if now - newest_mtime(path, 3) < max_age:
                    continue
                if discard(base, path) is not None:
                    removed.append(path)
        except OSError:
            continue
    return removed


def remove_stale_files(directory: str, prefix: str, max_age: float, *, now: float) -> None:
    """Delete files in *directory* named *prefix*... older than *max_age* seconds,
    e.g. the partial downloads a killed worker left in its object cache."""
    try:
        entries = list(os.scandir(directory))
    except OSError:
        return
    for entry in entries:
        if not entry.name.startswith(prefix):
            continue
        try:
            if now - entry.stat(follow_symlinks=False).st_mtime >= max_age:
                os.unlink(entry.path)
        except OSError:
            pass
