"""Objects travelling many to a request (mlsweep._snapshot frames).

One request per object costs a round trip apiece; over a worker's SSH tunnel
through a jump host that made a repo of 2000 small files take ten minutes to
reach each worker.  Code goes to workers (``POST /api/objects/fetch``), and
code and run outputs come to the manager (``POST /api/objects/upload``), as
frame streams.  A manager says it has those routes (its hello, and its
``/api/objects/missing`` reply); an older one gets one request per object.
"""

import io
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from campaign_helpers import TOKEN, shared_manager
from mlsweep import worker
from mlsweep._snapshot import (
    FrameReader, HashMismatch, ObjectStore, object_frames, raw_frames, scan_tree,
)
from mlsweep._snapshot import batches as _batches
from mlsweep.run_sweep import upload_snapshot

BLOBS = [b"text line\n" * 50_000, os.urandom(3_000_000), b"tiny", b""]


def _feed_in_pieces(reader: FrameReader, stream: bytes, piece: int) -> None:
    for i in range(0, len(stream), piece):
        reader.feed(stream[i:i + piece])
    reader.close()


@pytest.mark.parametrize("piece", [997, 65_536, 1 << 22])
def test_objects_cross_as_stored_and_arrive_whole(tmp_path, piece):
    """Fed in pieces that split frames anywhere."""
    src, dst = ObjectStore(tmp_path / "src"), ObjectStore(tmp_path / "dst")
    hashes = [src.put_bytes(b) for b in BLOBS]
    absent = "0" * 64
    stream = b"".join(object_frames(src, [*hashes, absent]))
    # The compressible object crosses compressed, as the store keeps it.
    assert len(stream) < sum(map(len, BLOBS)) - len(BLOBS[0]) // 2
    reader = FrameReader(dst)
    _feed_in_pieces(reader, stream, piece)
    assert sorted(reader.stored) == sorted(hashes) and reader.missing == [absent]
    assert [dst.read_bytes(h) for h in hashes] == BLOBS


def test_a_stream_cut_short_keeps_nothing_of_the_cut_object(tmp_path):
    src, dst = ObjectStore(tmp_path / "src"), ObjectStore(tmp_path / "dst")
    h = src.put_bytes(BLOBS[1])
    stream = b"".join(object_frames(src, [h]))
    reader = FrameReader(dst)
    reader.feed(stream[:-1000])
    with pytest.raises(ValueError):
        reader.close()
    assert not dst.has(h)
    assert not list((tmp_path / "dst").glob(".incoming-*"))


def test_an_object_that_does_not_match_its_hash_is_refused(tmp_path):
    dst = ObjectStore(tmp_path / "dst")
    lie = "a" * 64
    with pytest.raises(HashMismatch):
        FrameReader(dst).feed(b"".join(raw_frames(lie, [b"not that"])))
    assert not dst.has(lie)


def test_an_object_over_the_limit_is_refused(tmp_path):
    dst = ObjectStore(tmp_path / "dst")
    h = ObjectStore(tmp_path / "src").put_bytes(BLOBS[1])
    with pytest.raises(ValueError, match="larger than"):
        FrameReader(dst, max_object_bytes=1000).feed(b"".join(raw_frames(h, [BLOBS[1]])))


# ── Against a manager ────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def mgr(tmp_path_factory):
    yield from shared_manager(tmp_path_factory, "object_batches")


def _tree(root: Path, n: int = 300) -> Path:
    for i in range(n):
        d = root / f"pkg{i // 50}"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"m{i}.py").write_text(f"x = {i}\n" * (i + 1))
    (root / "big.bin").write_bytes(os.urandom(2_000_000))
    return root


def test_a_snapshot_goes_up_and_comes_back_down_in_batches(mgr, tmp_path):
    tree = scan_tree(_tree(tmp_path / "proj"))
    uploaded = upload_snapshot(mgr.url, TOKEN, tree)
    assert uploaded is not None and uploaded[1]["new_files"] == 301

    cache = ObjectStore(tmp_path / "worker-cache")
    sizes = {f.hash: f.size for f in tree.manifest.files}
    rs = worker.RunState(run_id="r", scratch_path=str(tmp_path), gpu_ids=[], experiment="e")
    worker._fetch_objects(rs, mgr.url, f"token={TOKEN}", cache, sizes, batched=True)
    for f in tree.manifest.files:
        assert cache.read_bytes(f.hash) == (tree.root / f.path).read_bytes()


def test_uploading_again_sends_nothing(mgr, tmp_path):
    tree = scan_tree(_tree(tmp_path / "proj", 20))
    assert upload_snapshot(mgr.url, TOKEN, tree) is not None
    again = upload_snapshot(mgr.url, TOKEN, tree)
    assert again is not None and again[1]["new_files"] == 0


# ── Against a manager without the batch routes ──────────────────────────────


class _OldManager(BaseHTTPRequestHandler):
    """Serves objects one at a time, as a manager before batches did."""
    store: ObjectStore

    def log_message(self, *args):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""
        if self.path.startswith("/api/objects/missing"):
            hashes = json.loads(body)["hashes"]
            data = json.dumps({"missing": [h for h in hashes if not self.store.has(h)]}).encode()
            self.send_response(200)
        elif self.path.startswith("/api/snapshots"):
            data = json.dumps({"artifact_id": "snap:x"}).encode()
            self.send_response(201)
        else:
            data = b'{"error": "not found"}'
            self.send_response(404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_PUT(self):
        h = self.path.split("/")[-1].split("?")[0]
        n = int(self.headers["Content-Length"])
        self.store.put_stream(io.BytesIO(self.rfile.read(n)), expected=h)
        self.send_response(201)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")


@pytest.fixture
def old_manager(tmp_path):
    handler = type("H", (_OldManager,), {"store": ObjectStore(tmp_path / "old-store")})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", handler.store
    server.shutdown()


def test_an_old_manager_gets_one_upload_per_file(old_manager, tmp_path):
    url, store = old_manager
    tree = scan_tree(_tree(tmp_path / "proj", 30))
    assert upload_snapshot(url, TOKEN, tree) is not None
    assert all(store.has(f.hash) for f in tree.manifest.files)


def test_batches_are_bounded_in_bytes_and_count():
    sizes = {f"{i:064x}": n for i, n in enumerate([50, 30, 30, 30, 5, 5, 5, 5, 5])}
    batches = _batches(sizes, max_bytes=60, max_objects=3)
    assert sorted(h for b in batches for h in b) == sorted(sizes)
    assert all(len(b) <= 3 for b in batches)
    assert all(sum(sizes[h] for h in b) <= 60 or len(b) == 1 for b in batches)
