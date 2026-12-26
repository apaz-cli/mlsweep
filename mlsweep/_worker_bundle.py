"""The worker code a manager ships to remote hosts, and how a host runs it.

The worker and everything it imports use the standard library only (see
``WORKER_MODULES`` in ``_shared``), so a host needs no venv and no pip to run
it, just Python 3.10 or newer.  The manager packs its mlsweep package's
``.py`` files into a zip, the *bundle*.  A host unpacks it once into
``<root>/<bundle id>/`` and runs ``python <that dir>/mlsweep_worker``, a
launcher that imports ``mlsweep.worker`` from the directory it sits in.

The bundle id is the version plus a hash of the files, so a changed file
gives a new directory and an unchanged one reuses what the host already has.
The root is a directory only its user may write (``private_dir``), and a
bundle directory is used only after its files hash to its id (``verified``):
on a shared host the path is easy to guess, and another user must not be able
to plant code there.
Directories of other ids stay until no worker runs from them (see
``remove_unused``): a worker holds a shared lock on its own directory's
``.in-use`` for as long as it runs from it.
"""

import contextlib
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import io
import os
import shlex
import shutil
import stat
import threading
import time
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

# Where hosts keep unpacked bundles, one directory per id.  Expanded by the
# remote shell, so each user of a host has their own.
REMOTE_ROOT = "${TMPDIR:-/tmp}/mlsweep-worker-$(id -u)"


def local_root() -> str:
    """REMOTE_ROOT as this host's shell would expand it."""
    return os.path.join(os.environ.get("TMPDIR") or "/tmp", f"mlsweep-worker-{os.getuid()}")

LAUNCHER = "mlsweep_worker"
# sys.path[0] is the launcher's directory, so this imports the bundle's mlsweep
# ahead of any other installed on the host.
_LAUNCHER_SOURCE = "from mlsweep.worker import main\n\nmain()\n"
COMPLETE = ".complete"  # written last into a fully unpacked directory
IN_USE = ".in-use"      # locked shared by each worker running from the directory

_ZIP_TIME = (1980, 1, 1, 0, 0, 0)  # fixed, so the same files always give the same zip
_HASH_CHARS = 16  # of the sha256 in a bundle id
# Not part of a bundle's content: the markers, and what Python caches beside the code.
_NOT_CONTENT = (COMPLETE, IN_USE)


def private_dir(path: str) -> str:
    """Make *path* a directory only this user can use, or raise OSError.

    Created with mode 0700.  One that exists must be a real directory (not a
    symlink) owned by this user; its mode is narrowed to 0700 if it was wider.
    A path in a shared temp dir is easy to guess, so another user could have
    made it first to plant files there.
    """
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    st = os.lstat(path)
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
        raise OSError(f"{path} is not a directory owned by this user; remove it or set TMPDIR elsewhere")
    if stat.S_IMODE(st.st_mode) & 0o077:
        os.chmod(path, 0o700)
    return path


def _digest(entries: Iterable[tuple[str, bytes]]) -> str:
    """The content hash of a bundle from (name, sha256 of the file) pairs, in any order."""
    h = hashlib.sha256()
    for name, file_hash in sorted(entries):
        h.update(name.encode() + b"\0" + file_hash)
    return h.hexdigest()[:_HASH_CHARS]


def dir_digest(path: str) -> str:
    """The content hash of the bundle unpacked at *path* (see ``_digest``)."""
    entries: list[tuple[str, bytes]] = []
    for dirpath, dirnames, filenames in os.walk(path):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for name in filenames:
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, path).replace(os.sep, "/")
            if rel in _NOT_CONTENT:
                continue
            with open(full, "rb") as f:
                entries.append((rel, hashlib.sha256(f.read()).digest()))
    return _digest(entries)


def verified(path: str, bundle_id: str) -> bool:
    """Whether *path* holds the complete bundle *bundle_id*: unpacked, and its files hash to the id."""
    want = bundle_id.rsplit("-", 1)[-1]
    if len(want) != _HASH_CHARS or not os.path.isfile(os.path.join(path, COMPLETE)):
        return False
    try:
        return dir_digest(path) == want
    except OSError:
        return False


@dataclass(frozen=True)
class Bundle:
    id: str     # "<version>-<hash>", the directory name on hosts
    data: bytes  # the zip


_cache: dict[tuple[str, tuple[tuple[str, int, int], ...]], Bundle] = {}
_cache_lock = threading.Lock()


def _package_files(package_dir: Path) -> list[Path]:
    return sorted(p for p in package_dir.glob("*.py") if p.is_file())


def build(package_dir: Path | None = None, version: str | None = None) -> Bundle:
    """The bundle of *package_dir*'s Python files (default: this mlsweep package) as on disk now.

    Cheap to call again: the zip is rebuilt only after a file changed.
    """
    root = (package_dir or Path(__file__).resolve().parent).resolve()
    ver = version or importlib.metadata.version("mlsweep")
    files = _package_files(root)
    stats = tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in files)
    key = (f"{root}\0{ver}", stats)
    with _cache_lock:
        cached = _cache.get(key)
    if cached is not None:
        return cached
    contents = [(f"mlsweep/{p.name}", p.read_bytes()) for p in files]
    contents.append((f"mlsweep-{ver}.dist-info/METADATA",
                     f"Metadata-Version: 2.1\nName: mlsweep\nVersion: {ver}\n".encode()))
    contents.append((LAUNCHER, _LAUNCHER_SOURCE.encode()))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in contents:
            info = zipfile.ZipInfo(name, date_time=_ZIP_TIME)
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, data)
    digest = _digest((name, hashlib.sha256(data).digest()) for name, data in contents)
    bundle = Bundle(id=f"{ver}-{digest}", data=buf.getvalue())
    with _cache_lock:
        _cache.clear()  # only the latest is ever wanted
        _cache[key] = bundle
    return bundle


def unpack(data: bytes, root: str, bundle_id: str) -> str:
    """Unpack the bundle *data* into ``root/bundle_id`` unless it is there already; return that dir.

    Safe against concurrent unpacks of the same bundle: each writes its own
    temporary directory and renames it into place, and a loser drops its copy.
    *root* must be this user's own (see ``private_dir``), and the files must
    hash to the id; a directory there whose files do not is replaced.
    """
    if not bundle_id or "/" in bundle_id or bundle_id.startswith("."):
        raise ValueError(f"not a bundle id: {bundle_id!r}")
    target = os.path.join(root, bundle_id)
    os.makedirs(os.path.dirname(root) or ".", exist_ok=True)
    private_dir(root)
    if verified(target, bundle_id):
        return target
    tmp = f"{target}.tmp-{os.getpid()}-{threading.get_ident()}"
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for name in zf.namelist():
            # Only flat names the bundle has; nothing may land outside tmp.
            if name.startswith("/") or ".." in name.split("/"):
                raise ValueError(f"unsafe path in the bundle: {name!r}")
        zf.extractall(tmp)
    Path(tmp, COMPLETE).touch()
    if not verified(tmp, bundle_id):
        shutil.rmtree(tmp, ignore_errors=True)
        raise ValueError(f"the bundle's files do not match its id {bundle_id!r}")
    if os.path.isdir(target) and not verified(target, bundle_id):
        shutil.rmtree(target, ignore_errors=True)  # half unpacked, or not the files the id names
    try:
        os.rename(tmp, target)
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)  # another unpack got there first
    if not verified(target, bundle_id):
        raise OSError(f"could not unpack the worker code into {target}")
    return target


def running_bundle_dir(package_file: str) -> str | None:
    """The bundle directory this process runs from, given ``mlsweep.__file__``, or None if not a bundle."""
    d = os.path.dirname(os.path.dirname(os.path.abspath(package_file)))
    return d if os.path.isfile(os.path.join(d, COMPLETE)) and os.path.isfile(os.path.join(d, LAUNCHER)) else None


def hold(bundle_dir: str) -> object | None:
    """Take a shared lock on *bundle_dir* while running from it; keep the returned object open."""
    try:
        f = open(os.path.join(bundle_dir, IN_USE), "a")
        fcntl.flock(f, fcntl.LOCK_SH)
        return f
    except OSError:
        return None


def remove_unused(root: str, keep: "str | Iterable[str]", min_age: float = 86400.0,
                  now: float | None = None) -> list[str]:
    """Remove bundle directories in *root* other than those in *keep* that no worker runs from.

    *keep* holds the caller's own directory and those its runs started under:
    a run imports mlsweep from the bundle of the worker that started it, also
    after that worker switched to other code.  A directory is also kept while
    any process holds its ``.in-use`` lock, and for *min_age* seconds after it
    was unpacked, since a worker may be about to switch to it.  Returns the
    directories removed.
    """
    kept = {keep} if isinstance(keep, str) else set(keep)
    now = time.time() if now is None else now
    removed: list[str] = []
    try:
        names = os.listdir(root)
    except OSError:
        return removed
    for name in names:
        path = os.path.join(root, name)
        if path in kept or name.startswith(".") or not os.path.isdir(path):
            continue
        try:
            if now - os.stat(path).st_mtime < min_age:
                continue
        except OSError:
            continue
        lock_path = os.path.join(path, IN_USE)
        with contextlib.ExitStack() as stack:
            try:
                f = stack.enter_context(open(lock_path, "a"))
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue  # a worker runs from it
            except OSError:
                pass  # half unpacked, or not ours to lock: old enough to go
            shutil.rmtree(path, ignore_errors=True)
            removed.append(path)
    return removed


# ── Starting a worker on a host ────────────────────────────────────────────────
#
# One ssh command does it all.  The bundle goes on its stdin; the shell picks
# the first Python that is new enough, which unpacks the bundle if the host
# lacks it and then execs the worker.  The exec keeps ssh's pipes, so the
# worker's PORT= line and its output reach the manager as before.

_BOOT = """\
import sys
bid, root, args = sys.argv[1], sys.argv[2], sys.argv[3:]
data = sys.stdin.buffer.read()
import hashlib, io, os, shutil, stat, zipfile
def digest(d):
    names = []
    for dp, dns, fns in os.walk(d):
        dns[:] = [n for n in dns if n != "__pycache__"]
        for f in fns:
            rel = os.path.relpath(os.path.join(dp, f), d).replace(os.sep, "/")
            if rel not in (".complete", ".in-use"):
                names.append(rel)
    h = hashlib.sha256()
    for n in sorted(names):
        with open(os.path.join(d, n), "rb") as f:
            h.update(n.encode() + b"\\0" + hashlib.sha256(f.read()).digest())
    return h.hexdigest()[:%d]
def good(d):
    try:
        return os.path.isfile(os.path.join(d, ".complete")) and digest(d) == bid.rsplit("-", 1)[-1]
    except OSError:
        return False
os.makedirs(os.path.dirname(root) or ".", exist_ok=True)
try:
    os.mkdir(root, 0o700)
except FileExistsError:
    pass
st = os.lstat(root)
if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
    sys.exit("mlsweep: %%s is not a directory owned by this user; remove it or set TMPDIR elsewhere" %% root)
if stat.S_IMODE(st.st_mode) & 0o077:
    os.chmod(root, 0o700)
target = os.path.join(root, bid)
if not good(target):
    if not data:
        sys.exit("mlsweep: the worker code did not arrive on stdin")
    tmp = "%%s.tmp-%%d" %% (target, os.getpid())
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        zipfile.ZipFile(io.BytesIO(data)).extractall(tmp)
        open(os.path.join(tmp, ".complete"), "w").close()
    except Exception as e:
        shutil.rmtree(tmp, ignore_errors=True)
        sys.exit("mlsweep: could not unpack the worker code into %%s: %%s" %% (tmp, e))
    if not good(tmp):
        shutil.rmtree(tmp, ignore_errors=True)
        sys.exit("mlsweep: the worker code that arrived does not match its id %%s" %% bid)
    if os.path.isdir(target) and not good(target):
        shutil.rmtree(target, ignore_errors=True)
    try:
        os.rename(tmp, target)
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)
    if not good(target):
        sys.exit("mlsweep: could not unpack the worker code into %%s" %% target)
del data
launcher = os.path.join(target, "mlsweep_worker")
os.execv(sys.executable, [sys.executable, launcher] + args)
""" % _HASH_CHARS


def interpreter_candidates(venv: str | None) -> list[str]:
    """Pythons to try on a host, in order: the one *venv* names (if any), then ``python3`` and its versions.

    *venv* is the ``venv`` setting of a worker: a venv directory, a project
    directory holding ``.venv`` or ``venv``, its ``bin``, or a file in it
    (``python``, ``activate``, ``mlsweep_worker``).
    """
    out: list[str] = []
    if venv:
        p = venv.rstrip("/")
        bn = os.path.basename(p)
        if bn.startswith("python"):
            out.append(p)  # an interpreter: python, python3, python3.12
        elif bn in ("activate", "mlsweep_worker"):
            out.append(os.path.join(os.path.dirname(p), "python"))
        elif bn == "bin":
            out.append(os.path.join(p, "python"))
        else:
            out += [os.path.join(p, "bin", "python"),
                    os.path.join(p, ".venv", "bin", "python"),
                    os.path.join(p, "venv", "bin", "python")]
    out += ["python3", "python3.14", "python3.13", "python3.12", "python3.11", "python3.10"]
    return out


def remote_command(bundle_id: str, worker_args: list[str], *, venv: str | None = None,
                   root: str = REMOTE_ROOT) -> str:
    """The shell command that starts a worker from the bundle on its stdin (see above).

    *root* is put into the command unquoted, so the remote shell expands it.
    """
    pythons = interpreter_candidates(venv)
    message = shlex.quote(f"mlsweep: no Python 3.10 or newer on this host (tried: {' '.join(pythons)})")
    return (
        f"root={root}\n"
        f"for _py in {' '.join(shlex.quote(p) for p in pythons)}; do\n"
        f'    command -v "$_py" >/dev/null 2>&1 || continue\n'
        f"    \"$_py\" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null || continue\n"
        f'    exec "$_py" -c {shlex.quote(_BOOT)} {shlex.quote(bundle_id)} "$root" {shlex.join(worker_args)}\n'
        f"done\n"
        f"echo {message} >&2; exit 1"
    )


# ── pip, for hosts whose Python cannot put it in a venv ────────────────────────
#
# Debian and Ubuntu ship ensurepip in python3-venv, and hosts without that
# package can make a venv only with --without-pip.  The worker then installs
# pip into it from the manager's own pip, as a wheel: a wheel runs as
# ``python pip.whl/pip``, so the venv's Python installs the wheel into itself,
# with no index needed.


@dataclass(frozen=True)
class Wheel:
    name: str    # pip-<version>-py3-none-any.whl
    data: bytes


_pip_wheel: Wheel | None = None


def pip_wheel() -> Wheel:
    """The pip this manager runs, packed as a wheel.  ModuleNotFoundError when it has no pip."""
    global _pip_wheel
    with _cache_lock:
        if _pip_wheel is not None:
            return _pip_wheel
    import base64
    spec = importlib.util.find_spec("pip")
    if spec is None or not spec.submodule_search_locations:
        raise ModuleNotFoundError("this Python has no pip")
    pkg = Path(next(iter(spec.submodule_search_locations))).resolve()
    dist = importlib.metadata.distribution("pip")
    ver = dist.version
    info = f"pip-{ver}.dist-info"
    contents = [(p.relative_to(pkg.parent).as_posix(), p.read_bytes())
                for p in sorted(pkg.rglob("*"))
                if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"]
    contents.append((f"{info}/METADATA", (dist.read_text("METADATA") or
                                          f"Metadata-Version: 2.1\nName: pip\nVersion: {ver}\n").encode()))
    contents.append((f"{info}/WHEEL", b"Wheel-Version: 1.0\nGenerator: mlsweep\n"
                                      b"Root-Is-Purelib: true\nTag: py3-none-any\n"))
    entry_points = dist.read_text("entry_points.txt")
    if entry_points:
        contents.append((f"{info}/entry_points.txt", entry_points.encode()))
    record = []
    for name, data in contents:
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        record.append(f"{name},sha256={digest},{len(data)}\n")
    record.append(f"{info}/RECORD,,\n")
    contents.append((f"{info}/RECORD", "".join(record).encode()))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in contents:
            zi = zipfile.ZipInfo(name, date_time=_ZIP_TIME)
            zi.external_attr = 0o644 << 16
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, data)
    wheel = Wheel(name=f"pip-{ver}-py3-none-any.whl", data=buf.getvalue())
    with _cache_lock:
        _pip_wheel = wheel
    return wheel
