"""File kinds for the notes tab and the artifacts page, and how such files are served."""

from __future__ import annotations

import json
import os
import struct
import urllib.parse
from pathlib import Path

from test_notes_api import _req, notes_manager  # noqa: F401  (the fixture)

from mlsweep import _file_kinds
from mlsweep._manager_http import _list_artifacts, untrusted_file_headers


def test_kind_of_by_name() -> None:
    assert _file_kinds.kind_of("a/run.MP4") == "video"
    assert _file_kinds.kind_of("sample.flac") == "audio"
    assert _file_kinds.kind_of("ckpt/model.safetensors") == "model"
    assert _file_kinds.kind_of("results.csv") == "text"
    assert _file_kinds.kind_of("slurm-123.out") == "binary"   # the name alone says nothing


def test_looks_like_text() -> None:
    assert _file_kinds.looks_like_text(b"")
    assert _file_kinds.looks_like_text("step 1 loss 2.0 – ok\n".encode())
    assert _file_kinds.looks_like_text("é".encode()[:1])          # a character cut off at the end
    assert not _file_kinds.looks_like_text(b"\xff\xfe x")          # not UTF-8
    assert not _file_kinds.looks_like_text(b"abc\0def")


def test_sniff_kind_reads_unknown_names_and_follows_changes(tmp_path: Path) -> None:
    log = tmp_path / "train.out"
    log.write_text("epoch 1\n")
    assert _file_kinds.sniff_kind("train.out", log, log.stat()) == "text"
    log.write_bytes(b"\0\1\2 binary now, and longer")
    assert _file_kinds.sniff_kind("train.out", log, log.stat()) == "binary"
    weird = tmp_path / "x.png"
    weird.write_text("not really a png")
    assert _file_kinds.sniff_kind("x.png", weird, weird.stat()) == "image"   # a known name is not read


def test_media_is_served_inline_and_sandboxed() -> None:
    h = untrusted_file_headers("rollout.mp4", as_text=False)
    assert h["Content-Type"] == "video/mp4" and h["Content-Disposition"].startswith("inline")
    # No sandbox (the browser's own player page refetches the file with CORS),
    # but no script either.
    assert h["Content-Security-Policy"] == "default-src 'none'; media-src 'self'; style-src 'unsafe-inline'"
    h = untrusted_file_headers("sample.wav", as_text=False, download=True)
    assert h["Content-Disposition"].startswith("attachment")


def test_artifact_listing_has_kinds(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "slurm.err").write_text("Traceback\n")
    (tmp_path / "blob.dat").write_bytes(b"\0\0\0")
    (tmp_path / "metrics.csv").write_text("step,loss\n1,2\n")
    (tmp_path / "ep1.webm").write_bytes(b"\x1aE\xdf\xa3")
    kinds = {f["path"]: f["kind"] for f in _list_artifacts(tmp_path)}
    assert kinds == {"sub/slurm.err": "text", "blob.dat": "binary", "metrics.csv": "text", "ep1.webm": "video"}


def _safetensors() -> bytes:
    header = json.dumps({"w": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}}).encode()
    return struct.pack("<Q", len(header)) + header + b"\0" * 16


def test_notes_sniffing_media_and_model_info(notes_manager) -> None:  # type: ignore[no-untyped-def]  # noqa: F811
    url, notes = notes_manager.url, notes_manager.notes
    (notes / "job.out").write_text("<script>alert(1)</script>\n")
    (notes / "clip.mp4").write_bytes(os.urandom(4096))
    (notes / "w.safetensors").write_bytes(_safetensors())
    (notes / "junk.bin").write_bytes(b"\0" * 16)

    _, tree, _ = _req(url, "GET", "/api/notes/tree")
    kinds = {f["path"]: f["kind"] for f in tree["files"]}
    assert kinds["job.out"] == "text" and kinds["clip.mp4"] == "video" and kinds["w.safetensors"] == "model"

    # Text by its contents is still only ever text/plain.
    _, _, h = _req(url, "GET", "/api/notes/raw?path=job.out", raw=True)
    assert h["Content-Type"].startswith("text/plain") and "sandbox" in h["Content-Security-Policy"]

    # A player seeks with Range requests.
    status, body, h = _req(url, "GET", "/api/notes/raw?path=clip.mp4", raw=True, headers={"Range": "bytes=100-199"})
    assert status == 206 and len(body) == 100 and h["Content-Type"] == "video/mp4"
    assert h["X-Content-Type-Options"] == "nosniff" and "default-src 'none'" in h["Content-Security-Policy"]
    assert body == (notes / "clip.mp4").read_bytes()[100:200]

    status, info, _ = _req(url, "GET", "/api/notes/file-info?path=w.safetensors")
    assert status == 200 and info["tensor_count"] == 1
    assert _req(url, "GET", "/api/notes/file-info?path=junk.bin")[0] == 422
    assert _req(url, "GET", "/api/notes/file-info?path=missing.pt")[0] == 404
    assert _req(url, "GET", f"/api/notes/file-info?path={urllib.parse.quote('../x.pt')}")[0] == 400
    assert _req(url, "GET", "/api/notes/file-info?path=w.safetensors", token=None)[0] == 401
