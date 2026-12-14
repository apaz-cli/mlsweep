"""What kind of file a path is, for the dashboard's file viewers.

The notes tab and the artifacts page both show files by kind: ``md``,
``image``, ``pdf``, ``video``, ``audio``, ``model`` (a checkpoint or array
the manager can summarize), ``text`` or ``binary``.  ``kind_of`` decides from
the name alone; ``sniff_kind`` also reads the start of a file the name says
nothing about, so a ``.out`` log or a ``.proto`` opens as text without being
on any list.

``chrome.js``'s ``fileKindOf`` follows the same name rules
(tests/test_notes_parity.py checks that they agree).
"""

from __future__ import annotations

import codecs
import os
import threading
from collections import OrderedDict
from pathlib import Path, PurePosixPath

MD_EXT = {".md", ".markdown"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".avif", ".bmp", ".ico", ".svg"}
PDF_EXT = {".pdf"}
VIDEO_EXT = {".mp4", ".m4v", ".webm", ".ogv", ".mov"}
AUDIO_EXT = {".mp3", ".wav", ".flac", ".ogg", ".oga", ".opus", ".m4a", ".aac"}
# What _inspect_model reads (model-preview.js's EXT).
MODEL_EXT = {".safetensors", ".pt", ".pth", ".ckpt", ".bin", ".pkl", ".pickle", ".npy", ".npz", ".gguf", ".onnx"}
TEXT_EXT = {
    ".txt", ".log", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf",
    ".csv", ".tsv", ".py", ".sh", ".bash", ".zsh", ".js", ".ts", ".css", ".html", ".htm",
    ".xml", ".tex", ".bib", ".rst", ".c", ".h", ".cc", ".cpp", ".hpp", ".cu", ".rs", ".go",
    ".java", ".lua", ".sql", ".r", ".jl", ".ipynb", ".diff", ".patch", ".env", ".mk", ".cmake",
}
TEXT_NAMES = {"Makefile", "Dockerfile", "LICENSE", "README", "TODO", ".gitignore", ".gitattributes"}
# Delimited text the viewers can show as a table.
TABLE_EXT = {".csv", ".tsv"}

SNIFF_BYTES = 8192


def kind_of(path: str) -> str:
    """The kind of *path* by its name; ``binary`` when the name says nothing."""
    p = PurePosixPath(path)
    ext = p.suffix.lower()
    if ext in MD_EXT:
        return "md"
    if ext in IMAGE_EXT:
        return "image"
    if ext in PDF_EXT:
        return "pdf"
    if ext in VIDEO_EXT:
        return "video"
    if ext in AUDIO_EXT:
        return "audio"
    if ext in MODEL_EXT:
        return "model"
    if ext in TEXT_EXT or p.name in TEXT_NAMES:
        return "text"
    return "binary"


def looks_like_text(head: bytes) -> bool:
    """*head*, the start of a file, has no NUL byte and is UTF-8 (a character
    cut off at the end of it is fine)."""
    if b"\0" in head:
        return False
    try:
        codecs.getincrementaldecoder("utf-8")().decode(head, final=False)
    except UnicodeDecodeError:
        return False
    return True


# Sniffed kinds by (path, size, mtime_ns): the notes tree is listed on every
# poll, and a file that has not changed need not be read again.
_SNIFF_CACHE: OrderedDict[tuple[str, int, int], str] = OrderedDict()
_SNIFF_CACHE_SIZE = 8192
_SNIFF_LOCK = threading.Lock()   # listings run in worker threads


def sniff_kind(path: str, abs_path: str | Path, st: os.stat_result) -> str:
    """``kind_of(path)``, except that a file whose name says nothing is
    ``text`` when its first bytes look like text.  *st* is the file's stat."""
    kind = kind_of(path)
    if kind != "binary":
        return kind
    key = (str(abs_path), st.st_size, st.st_mtime_ns)
    with _SNIFF_LOCK:
        hit = _SNIFF_CACHE.get(key)
        if hit is not None:
            _SNIFF_CACHE.move_to_end(key)
            return hit
    try:
        with open(abs_path, "rb") as f:
            head = f.read(SNIFF_BYTES)
    except OSError:
        return kind
    kind = "text" if looks_like_text(head) else "binary"
    with _SNIFF_LOCK:
        _SNIFF_CACHE[key] = kind
        while len(_SNIFF_CACHE) > _SNIFF_CACHE_SIZE:
            _SNIFF_CACHE.popitem(last=False)
    return kind
