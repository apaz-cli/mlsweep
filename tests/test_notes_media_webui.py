"""A video in the Notes tab plays on through the page redrawing around it.

The page redraws a view when the notes folder changes (a poll, every 4 s while
the page shows), when its tab is split off or moved to another group, and when
a split-mode reader catches up with typing.  Each of these used to replace the
player, which stopped the video.

Skipped when no Chromium-family browser is installed, or no ffmpeg to make
the clip.
"""

import json
import shutil
import subprocess
import time

import pytest

from browser import Browser, find_chromium
from campaign_helpers import shared_manager, static_url

CHROME = find_chromium()
pytestmark = [
    pytest.mark.skipif(CHROME is None, reason="no Chromium-family browser installed"),
    pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg to make a test clip"),
]


@pytest.fixture(scope="module")
def mgr(tmp_path_factory):
    yield from shared_manager(tmp_path_factory, "notes_media")


@pytest.fixture(scope="module")
def browser(mgr):
    notes = mgr.mlsweep_dir / "notes"
    # A 20 s VP8 clip: Chromium plays WebM without proprietary codecs.
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=duration=20:size=64x48:rate=10",
                    "-c:v", "libvpx", "-b:v", "50k", str(notes / "clip.webm")], check=True)
    (notes / "with-clip.md").write_text("# Clip\n\n![[clip.webm]]\n")
    (notes / "other.md").write_text("# Other\n\ntext\n")
    b = Browser(CHROME)
    yield b
    b.close()


@pytest.fixture
def page(mgr, browser):
    browser.goto(static_url(mgr, "notes.html"))
    browser.eval("localStorage.clear()")
    browser.goto(static_url(mgr, "notes.html"))
    browser.wait_for("S.ready && S.fileMap.has('clip.webm') && Groups.size === 1", timeout=20)
    return browser


def _open(page, path, new_tab=True):
    page.eval(f"openFile({json.dumps(path)}, {{ newTab: {json.dumps(new_tab)} }})")
    page.wait_for(f"activeTab() && activeTab().path === {json.dumps(path)} && !!activeTab().meta")


def _play(page, selector):
    """Start the player under *selector* (muted, so no gesture is needed) and mark it."""
    page.eval(f"(() => {{ const m = document.querySelector({json.dumps(selector)}); m.muted = true; m.__mark = 1; m.play(); }})()")
    page.wait_for(f"document.querySelector({json.dumps(selector)}).currentTime > 0.3", timeout=10)


def _still_playing(page, selector):
    """The player under *selector* is the one marked, playing, and moving on."""
    m = f"document.querySelector({json.dumps(selector)})"
    assert page.eval(f"{m}.__mark") == 1, "the redraw replaced the player"
    assert page.eval(f"{m}.paused") is False
    t0 = page.eval(f"{m}.currentTime")
    page.wait_for(f"{m}.currentTime > {t0} + 0.2", timeout=5)


def test_a_video_tab_plays_through_redraws_and_a_split(page) -> None:
    _open(page, "other.md")
    _open(page, "clip.webm")
    _play(page, ".media-view video")
    page.eval("renderAll()")   # what a poll does when the folder changed
    _still_playing(page, ".media-view video")
    page.eval("splitTab(activeTab(), 'right')")
    assert page.eval("Groups.size") == 2
    _still_playing(page, ".media-view video")
    # Focus the other group's tab: the video keeps playing beside it.
    page.eval("activate(S.tabs.find(t => t.path === 'other.md').id)")
    _still_playing(page, ".media-view video")


def test_an_embedded_video_plays_through_redraws(page) -> None:
    _open(page, "with-clip.md")
    page.wait_for("!!document.querySelector('.embed-media')")
    _play(page, ".embed-media")
    page.eval("renderAll()")
    _still_playing(page, ".embed-media")
    page.eval("renderActive()")
    _still_playing(page, ".embed-media")


def test_a_video_dropped_from_the_view_is_not_handed_back_later(page) -> None:
    # A player the redraw did not take back is let go, not kept for a later one.
    _open(page, "clip.webm")
    page.eval("document.querySelector('.media-view video').__mark = 1")
    _open(page, "other.md")
    page.eval("activate(S.tabs.find(t => t.path === 'clip.webm').id)")
    page.wait_for("!!document.querySelector('.media-view video')")
    assert page.eval("document.querySelector('.media-view video').__mark") is None


def test_a_video_plays_on_while_its_tab_is_hidden(page) -> None:
    _open(page, "clip.webm")
    _play(page, ".media-view video")
    _open(page, "other.md", new_tab=True)   # same pane: the video's tab is hidden
    parked = "document.querySelector('#media-park video')"
    page.wait_for(f"!!{parked}")
    assert page.eval(f"{parked}.__mark") == 1
    t0 = page.eval(f"{parked}.currentTime")
    page.wait_for(f"!{parked}.paused && {parked}.currentTime > {t0} + 0.2", timeout=5)
    # Back to its tab: the same player, still going.
    page.eval("activate(S.tabs.find(t => t.path === 'clip.webm').id)")
    page.wait_for("!!document.querySelector('.media-view video')")
    _still_playing(page, ".media-view video")
    assert page.eval("document.querySelectorAll('#media-park video').length") == 0


def test_closing_a_hidden_videos_tab_stops_it(page) -> None:
    _open(page, "clip.webm")
    _play(page, ".media-view video")
    _open(page, "other.md", new_tab=True)
    page.wait_for("!!document.querySelector('#media-park video')")
    page.eval("closeTab(S.tabs.find(t => t.path === 'clip.webm').id)")
    page.wait_for("document.querySelectorAll('#media-park video').length === 0")


def test_a_paused_video_is_not_kept_when_hidden(page) -> None:
    _open(page, "clip.webm")
    _open(page, "other.md", new_tab=True)
    time.sleep(0.1)
    assert page.eval("document.querySelectorAll('#media-park video').length") == 0


def test_opening_another_file_in_the_videos_tab_stops_it(page) -> None:
    _open(page, "clip.webm")
    _play(page, ".media-view video")
    _open(page, "other.md", new_tab=False)   # replaces the video in the same tab
    time.sleep(0.1)
    assert page.eval("document.querySelectorAll('#media-park video').length") == 0
