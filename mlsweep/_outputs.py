"""Run outputs: what a worker pushes to the manager, and how the manager writes them out.

A run's outputs are its ``training.log``, ``metrics.jsonl`` and everything under
``artifacts/`` (``MLSWEEP_RUN_DIR``) in the worker's scratch dir.  The worker
pushes them to the manager over HTTP, the same way ``mlsweep run`` uploads code:

1. it scans the run dir into a manifest: each file's path, size, mode, mtime and
   the sha256 of each ``CHUNK_BYTES`` piece (the hashes are cached, so a later
   push of a run that only grew rehashes only what changed);
2. ``POST /api/objects/missing`` says which chunks the manager's object store
   lacks, ``PUT /api/objects/{hash}`` uploads those;
3. ``POST /api/runs/outputs`` commits the manifest.  The manager writes the files
   into the run's output dir (hard links into the store where it can) and keeps
   the manifest per job, attempt and node.  The output dir is the copy of
   record; ``mlsweep gc`` may drop the store's copies of the chunks.

So a push needs only the connection a worker already uses to fetch code,
whatever its topology (SSH-launched behind a jump host, or a Slurm pilot that
dialled the manager), and costs nothing for chunks the manager already has: a
mid-run ``logger.sync()`` sends only what changed, and a final push after a
cut-off one resumes.

Standard library and ``mlsweep._snapshot`` only: workers import it.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import posixpath
import shutil
import stat
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from mlsweep._snapshot import validate_object_hash

MANIFEST_VERSION = 1
CHUNK_BYTES = 64 << 20  # 64 MiB: one object each; well under the store's per-upload limit
RUN_FILES = ("training.log", "metrics.jsonl")
ARTIFACTS_DIR = "artifacts"
_READ = 1 << 20


@dataclass(frozen=True)
class OutputFile:
    """One file (or kept symlink) of a run's outputs."""

    path: str                      # POSIX, relative to the run dir
    size: int = 0
    mode: int = 0o644
    mtime: float = 0.0
    chunks: tuple[str, ...] = ()   # sha256 of each CHUNK_BYTES piece, in order
    link: str | None = None        # a symlink kept as a link: its relative target
    remote: bool = False           # not pushed (over the size limit); stays on the worker

    def to_obj(self) -> dict[str, Any]:
        d: dict[str, Any] = {"path": self.path, "size": self.size, "mode": self.mode, "mtime": self.mtime}
        if self.chunks:
            d["chunks"] = list(self.chunks)
        if self.link is not None:
            d["link"] = self.link
        if self.remote:
            d["remote"] = True
        return d

    def same_content(self, other: "OutputFile | None") -> bool:
        return (other is not None and other.chunks == self.chunks and other.size == self.size
                and other.link == self.link and other.remote == self.remote and other.mode == self.mode)


def validate_rel_path(p: Any) -> str:
    """*p* if it is a relative POSIX path that stays inside its root; ValueError otherwise."""
    if not isinstance(p, str) or not p or len(p) > 4096 or "\0" in p or "\\" in p:
        raise ValueError(f"bad output path {p!r}")
    if p.startswith("/") or posixpath.normpath(p) != p or p in (".", "..") or p.startswith("../"):
        raise ValueError(f"output path {p!r} must be relative and normalized")
    first = p.split("/", 1)[0]
    if first not in RUN_FILES and first != ARTIFACTS_DIR:
        raise ValueError(f"output path {p!r} is not a run file or under {ARTIFACTS_DIR}/")
    return p


def manifest_obj(files: Iterable[OutputFile], chunk_bytes: int = CHUNK_BYTES) -> dict[str, Any]:
    return {"v": MANIFEST_VERSION, "chunk": chunk_bytes, "files": [f.to_obj() for f in files]}


def manifest_chunk_bytes(doc: Any) -> int:
    """The chunk size a manifest's hashes were taken with."""
    chunk = doc.get("chunk", CHUNK_BYTES) if isinstance(doc, dict) else CHUNK_BYTES
    if not isinstance(chunk, int) or not 1 <= chunk <= 1 << 30:
        raise ValueError(f"bad chunk size {chunk!r}")
    return chunk


def parse_manifest(doc: Any, *, check_links: bool = True) -> list[OutputFile]:
    """The files of a manifest object (checked: paths, hashes, sizes).

    With *check_links* (the default), each kept symlink's target must stay in
    the run, and no entry may sit under a kept symlink's path.  A manifest the
    manager stored before these checks existed is read with it off; it is only
    used as the list of paths written last time, and ``materialize`` never
    follows a symlink when it touches them.
    """
    if not isinstance(doc, dict) or doc.get("v") != MANIFEST_VERSION or not isinstance(doc.get("files"), list):
        raise ValueError("not an outputs manifest of a known version")
    chunk_bytes = manifest_chunk_bytes(doc)
    out: list[OutputFile] = []
    seen: set[str] = set()
    for item in doc["files"]:
        if not isinstance(item, dict):
            raise ValueError("manifest entries must be objects")
        path = validate_rel_path(item.get("path"))
        if path in seen:
            raise ValueError(f"{path!r} appears twice")
        seen.add(path)
        size, mode, mtime = item.get("size", 0), item.get("mode", 0o644), item.get("mtime", 0.0)
        if not isinstance(size, int) or size < 0 or not isinstance(mode, int) or not isinstance(mtime, (int, float)):
            raise ValueError(f"bad size, mode or mtime for {path!r}")
        chunks = item.get("chunks", [])
        if not isinstance(chunks, list):
            raise ValueError(f"bad chunk hashes for {path!r}")
        try:
            for h in chunks:
                validate_object_hash(h)
        except ValueError:
            raise ValueError(f"bad chunk hashes for {path!r}") from None
        if len(chunks) != -(-size // chunk_bytes) and not item.get("remote") and item.get("link") is None:
            raise ValueError(f"{path!r}: {len(chunks)} chunk(s) for {size} bytes")
        link = item.get("link")
        if link is not None:
            if not isinstance(link, str):
                raise ValueError(f"symlink {path!r} must have a relative target")
            if check_links:
                _check_link(path, link)
        out.append(OutputFile(path=path, size=size, mode=mode & 0o777, mtime=float(mtime),
                              chunks=tuple(chunks), link=link, remote=bool(item.get("remote"))))
    if check_links:
        links = {f.path for f in out if f.link is not None}
        for f in out:
            parts = f.path.split("/")
            for i in range(1, len(parts)):
                if "/".join(parts[:i]) in links:
                    raise ValueError(f"{f.path!r} is under the symlink {'/'.join(parts[:i])!r}")
    return out


def _check_link(path: str, target: Any) -> None:
    """A kept symlink must be relative and point inside the run dir.

    Any ``..`` in the target must come first.  A ``..`` after a name would step
    back out of whatever that name resolves to, and when the name is itself a
    symlink a string check cannot tell where that ends up (``a -> .`` and
    ``b -> a/a/a/../../../..`` normalise to the run dir but leave it).  Leading
    ``..`` steps up from the link's own directory, which ``parse_manifest``
    keeps a real one, so the lexical check below holds on disk too.
    """
    if not isinstance(target, str) or not target or target.startswith("/") or "\0" in target or "\\" in target:
        raise ValueError(f"symlink {path!r} must have a relative target")
    parts = [p for p in target.split("/") if p not in ("", ".")]
    named = False
    for part in parts:
        if part == "..":
            if named:
                raise ValueError(f"symlink {path!r} has '..' after a name in its target")
        else:
            named = True
    resolved = posixpath.normpath(posixpath.join(posixpath.dirname(path), target))
    if resolved == ".." or resolved.startswith("../") or resolved.startswith("/"):
        raise ValueError(f"symlink {path!r} points outside the run")


def all_hashes(files: Iterable[OutputFile]) -> set[str]:
    return {h for f in files for h in f.chunks}


# ── Worker side ──────────────────────────────────────────────────────────────

# (path, size, mtime_ns, inode, chunk size) -> chunk hashes, so an unchanged file is hashed once.
HashCache = dict[tuple[str, int, int, int, int], tuple[str, ...]]


def _hash_file(path: str, size: int, chunk_bytes: int) -> tuple[tuple[str, ...], int]:
    """sha256 of each *chunk_bytes* piece of the first *size* bytes, and the bytes read."""
    hashes: list[str] = []
    done = 0
    with open(path, "rb") as f:
        while done < size:
            h = hashlib.sha256()
            n = 0
            while n < chunk_bytes and done + n < size:
                buf = f.read(min(_READ, chunk_bytes - n, size - done - n))
                if not buf:
                    break
                h.update(buf)
                n += len(buf)
            if n == 0:
                break
            hashes.append(h.hexdigest())
            done += n
    return tuple(hashes), done


def scan(
    run_dir: str,
    cache: HashCache,
    *,
    max_file_bytes: int = 0,
    chunk_bytes: int = CHUNK_BYTES,
    note: Callable[[str], None] | None = None,
    skip_dirs: Iterable[str] = (),
) -> list[OutputFile]:
    """The outputs in *run_dir*: its run files and everything under artifacts/.

    Files over *max_file_bytes* (0 = no limit) are listed as ``remote``, not
    pushed.  Symlinks are kept only if relative and inside the run dir; any
    other symlink is skipped (it could expose the manager's files), and *note*
    is told.  A file that changes while it is hashed is recorded as far as it
    was read; the upload then fails on its hash and the next push rescans.
    *skip_dirs* are directories (relative to *run_dir*) left out with all
    they hold: those of other runs nested in this one's.
    """
    out: list[OutputFile] = []
    root = Path(run_dir)
    skip = {os.path.normpath(os.path.join(run_dir, d)) for d in skip_dirs}

    def add(rel: str) -> None:
        full = os.path.join(run_dir, rel)
        try:
            st = os.lstat(full)
        except OSError:
            return
        if stat.S_ISLNK(st.st_mode):
            try:
                target = os.readlink(full)
                _check_link(rel, target)
            except (OSError, ValueError):
                if note is not None:
                    note(f"[mlsweep] not pushing {rel}: a symlink that leaves the run's directory\n")
                return
            out.append(OutputFile(path=rel, mode=0o777, mtime=st.st_mtime, link=target))
            return
        if not stat.S_ISREG(st.st_mode):
            return
        mode = stat.S_IMODE(st.st_mode)
        if max_file_bytes and st.st_size > max_file_bytes:
            out.append(OutputFile(path=rel, size=st.st_size, mode=mode, mtime=st.st_mtime, remote=True))
            return
        key = (rel, st.st_size, st.st_mtime_ns, st.st_ino, chunk_bytes)
        chunks = cache.get(key)
        size = st.st_size
        if chunks is None:
            try:
                chunks, size = _hash_file(full, st.st_size, chunk_bytes)
            except OSError:
                return
            if size == st.st_size:
                cache[key] = chunks
        out.append(OutputFile(path=rel, size=size, mode=mode, mtime=st.st_mtime, chunks=chunks))

    for name in RUN_FILES:
        add(name)
    art = root / ARTIFACTS_DIR
    if art.is_dir() and not art.is_symlink():
        for dirpath, dirnames, filenames in os.walk(art):
            dirnames.sort()
            for d in list(dirnames):
                if skip and os.path.normpath(os.path.join(dirpath, d)) in skip:
                    dirnames.remove(d)
                elif os.path.islink(os.path.join(dirpath, d)):
                    filenames.append(d)  # a symlinked dir: judged as a link
                    dirnames.remove(d)
            for name in sorted(filenames):
                rel = os.path.relpath(os.path.join(dirpath, name), run_dir).replace(os.sep, "/")
                try:
                    add(validate_rel_path(rel))
                except ValueError:
                    if note is not None:
                        note(f"[mlsweep] not pushing {rel!r}: not a usable path\n")
    return out


def read_chunk(run_dir: str, f: OutputFile, index: int, chunk_bytes: int = CHUNK_BYTES) -> bytes:
    """Chunk *index* of *f*'s bytes, as hashed."""
    start = index * chunk_bytes
    n = min(chunk_bytes, f.size - start)
    with open(os.path.join(run_dir, f.path), "rb") as fh:
        fh.seek(start)
        data = fh.read(n)
    if len(data) != n:
        raise OSError(f"{f.path} is shorter than when it was scanned")
    return data


# ── Manager side ─────────────────────────────────────────────────────────────


@dataclass
class WriteResult:
    written: int = 0
    unchanged: int = 0
    removed: int = 0
    remote: list[str] = field(default_factory=list)


def materialize(
    files: list[OutputFile],
    dest: str | Path,
    *,
    iter_chunks: Callable[[str], Iterator[bytes]],
    previous: list[OutputFile] | None = None,
) -> WriteResult:
    """Write *files* into *dest*, as their objects in the store.

    A file unchanged since *previous* (the manifest last written here) and
    still present is left alone; one *previous* listed that *files* does not
    is removed, so the dir mirrors the run's.  Files are copied out of the store,
    never linked to it.  The store's copies are transfer units: object GC may
    remove them, and the dir is the copy of record.

    Nothing here follows a symlink below *dest*.  A write replaces a symlink
    that sits where a directory should be, and a removal whose path runs
    through one is skipped, so a manifest cannot reach outside *dest*.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    root = Path(os.path.realpath(dest))
    before = {f.path: f for f in previous or ()}
    res = WriteResult()
    for f in files:
        if f.remote:
            res.remote.append(f.path)
            continue
        target = root / f.path
        old = before.get(f.path)
        if f.same_content(old) and _real_parent(root, f.path, create=False) is not None:
            st = _lstat(target)
            if st is not None and (stat.S_ISLNK(st.st_mode) if f.link is not None else stat.S_ISREG(st.st_mode)):
                res.unchanged += 1
                continue
        parent = _real_parent(root, f.path, create=True)
        assert parent is not None
        target = parent / target.name
        st = _lstat(target)
        if st is not None and stat.S_ISDIR(st.st_mode):
            shutil.rmtree(target)
        if f.link is not None:
            _replace_via_tmp(target, functools.partial(os.symlink, f.link))
        else:
            # Copied, never hard-linked to the store: an object can be shared (a
            # returned file is often a snapshot's), and an edit in place to a
            # linked output would change it for everyone.
            _write_concat(target, f, iter_chunks)
        res.written += 1
    keep = {f.path for f in files}
    for path in before:
        if path in keep:
            continue
        parent = _real_parent(root, path, create=False)
        if parent is not None:
            with _suppress_missing():
                (parent / posixpath.basename(path)).unlink()
        res.removed += 1
    return res


def _lstat(p: Path) -> os.stat_result | None:
    try:
        return os.lstat(p)
    except FileNotFoundError:
        return None


def _real_parent(root: Path, rel: str, *, create: bool) -> Path | None:
    """The directory *rel* goes in under *root*, checked to be a real one.

    Each directory on the way is checked with ``lstat``.  A symlink there (left
    by an earlier push) is replaced by a directory when *create* is set;
    without it the answer is None, as it is for a missing directory, since
    nothing under such a path was written by us.  The result is also checked
    by ``realpath`` to be under *root*.
    """
    parts = rel.split("/")[:-1]
    cur = root
    for name in parts:
        if name in ("", ".", ".."):
            return None
        cur = cur / name
        st = _lstat(cur)
        if st is not None and stat.S_ISDIR(st.st_mode):
            continue
        if not create:
            return None
        if st is not None and stat.S_ISLNK(st.st_mode):
            cur.unlink()
        cur.mkdir()
    real = os.path.realpath(cur)
    if real != str(root) and not real.startswith(str(root).rstrip("/") + "/"):
        raise OSError(f"{rel}: its directory resolves outside {root}")
    return cur


def _suppress_missing() -> contextlib.suppress:
    return contextlib.suppress(FileNotFoundError, IsADirectoryError)


def _replace_via_tmp(target: Path, make: Callable[[Path], None]) -> None:
    """Create *target* as ``make`` makes a path, through a temp name and ``os.replace``."""
    tmp = target.with_name(f".{target.name}.mlsweep-link")
    with _suppress_missing():
        tmp.unlink()
    make(tmp)
    os.replace(tmp, target)


def _write_concat(target: Path, f: OutputFile, iter_chunks: Callable[[str], Iterator[bytes]]) -> None:
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".mlsweep-tmp")
    try:
        with os.fdopen(fd, "wb") as out:
            for h in f.chunks:
                for piece in iter_chunks(h):
                    out.write(piece)
        os.chmod(tmp, f.mode)
        os.utime(tmp, (f.mtime, f.mtime))
        os.replace(tmp, target)
    except BaseException:
        with _suppress_missing():
            os.unlink(tmp)
        raise


def dumps(files: Iterable[OutputFile], chunk_bytes: int = CHUNK_BYTES) -> str:
    return json.dumps(manifest_obj(files, chunk_bytes), separators=(",", ":"))
