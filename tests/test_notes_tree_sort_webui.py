"""The Notes file tree's sort toggle: by name, or by last modified.

Skipped when no Chromium-family browser is installed.
"""

import os

import pytest

from browser import Browser, find_chromium
from campaign_helpers import shared_manager, static_url

CHROME = find_chromium()
pytestmark = pytest.mark.skipif(CHROME is None, reason="no Chromium-family browser installed")

# name -> (text, mtime): names and ages ordered differently on purpose.
T0 = 1_700_000_000
FILES = {
    "b-middle.md": ("b", T0 + 200),
    "a-oldest.md": ("a", T0 + 100),
    "c-newest.md": ("c", T0 + 300),
    "old-dir/x.md": ("x", T0 + 50),
    "new-dir/y.md": ("y", T0 + 400),   # makes new-dir the newest folder
}


@pytest.fixture(scope="module")
def mgr(tmp_path_factory):
    yield from shared_manager(tmp_path_factory, "notes_tree_sort")


@pytest.fixture(scope="module")
def browser(mgr):
    notes = mgr.mlsweep_dir / "notes"
    for name, (text, mtime) in FILES.items():
        path = notes / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        os.utime(path, (mtime, mtime))
    b = Browser(CHROME)
    yield b
    b.close()


@pytest.fixture
def page(mgr, browser):
    browser.goto(static_url(mgr, "notes.html"))
    browser.eval("localStorage.clear()")
    browser.goto(static_url(mgr, "notes.html"))
    browser.wait_for("S.ready && S.fileMap.has('new-dir/y.md')", timeout=20)
    return browser


def _top_level(page):
    """The tree's top-level rows, folders and our files, in order."""
    return [p for p in page.eval("[...document.querySelectorAll('#tree > .tnode')].map(r => r.dataset.path)")
            if p in ("old-dir", "new-dir") or p in FILES]


def test_the_tree_sorts_by_name_then_by_last_modified(page) -> None:
    assert page.eval("document.getElementById('btn-sort').dataset.sort") == "name"
    assert _top_level(page) == ["new-dir", "old-dir", "a-oldest.md", "b-middle.md", "c-newest.md"]

    page.eval("document.getElementById('btn-sort').click()")
    assert page.eval("document.getElementById('btn-sort').dataset.sort") == "modified"
    # Newest first; folders still above files, ordered by the newest file inside.
    assert _top_level(page) == ["new-dir", "old-dir", "c-newest.md", "b-middle.md", "a-oldest.md"]
    assert "last modified" in page.eval("document.getElementById('btn-sort').title")

    page.eval("document.getElementById('btn-sort').click()")
    assert _top_level(page) == ["new-dir", "old-dir", "a-oldest.md", "b-middle.md", "c-newest.md"]


def test_folders_go_by_their_newest_file(mgr, page) -> None:
    # Touch the file in old-dir so it becomes the newest folder.
    path = mgr.mlsweep_dir / "notes" / "old-dir" / "x.md"
    os.utime(path, (T0 + 500, T0 + 500))
    try:
        page.eval("document.getElementById('btn-sort').click()")
        page.eval("poll(true)")
        page.wait_for("S.fileMap.get('old-dir/x.md').mtime >= %d" % (T0 + 500))
        page.wait_for("[...document.querySelectorAll('#tree > .tnode')].map(r => r.dataset.path)"
                      ".filter(p => p.endsWith('-dir')).join() === 'old-dir,new-dir'")
    finally:
        os.utime(path, (T0 + 50, T0 + 50))


def test_the_choice_is_remembered(mgr, page) -> None:
    page.eval("document.getElementById('btn-sort').click()")
    page.goto(static_url(mgr, "notes.html"))
    page.wait_for("S.ready && S.fileMap.has('new-dir/y.md')", timeout=20)
    assert page.eval("document.getElementById('btn-sort').dataset.sort") == "modified"
    assert _top_level(page)[2:] == ["c-newest.md", "b-middle.md", "a-oldest.md"]
