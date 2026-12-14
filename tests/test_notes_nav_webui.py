"""Moving between notes in the Notes tab: each pane's arrows step through its
tabs, the mouse wheel scrolls a tab strip that overflows, and [ and ] go back
and forward through the notes viewed.

Skipped when no Chromium-family browser is installed.
"""

import json

import pytest

from browser import Browser, find_chromium
from campaign_helpers import shared_manager, static_url

CHROME = find_chromium()
pytestmark = pytest.mark.skipif(CHROME is None, reason="no Chromium-family browser installed")

NAMES = [f"nav-{i:02d}-with-a-long-enough-name" for i in range(12)]


@pytest.fixture(scope="module")
def mgr(tmp_path_factory):
    yield from shared_manager(tmp_path_factory, "notes_nav")


@pytest.fixture(scope="module")
def browser(mgr):
    notes = mgr.mlsweep_dir / "notes"
    for n in NAMES:
        (notes / f"{n}.md").write_text(f"# {n}\n")
    b = Browser(CHROME)
    yield b
    b.close()


@pytest.fixture
def page(mgr, browser):
    browser.goto(static_url(mgr, "notes.html"))
    browser.eval("localStorage.clear()")
    browser.goto(static_url(mgr, "notes.html"))
    browser.wait_for(f"S.ready && S.fileMap.has('{NAMES[-1]}.md')", timeout=20)
    return browser


def _open(page, name, new_tab=False):
    page.eval(f"openFile({json.dumps(name + '.md')}, {{ newTab: {json.dumps(new_tab)} }})")
    page.wait_for(f"activeTab() && activeTab().path === {json.dumps(name + '.md')} && !!activeTab().meta")


def _now(page):
    return page.eval("activeTab().path")[:-3]


def _click(page, which, expect):
    page.eval(f"document.querySelector('.btn-{which}').click()")
    page.wait_for(f"activeTab() && activeTab().path === {json.dumps(expect + '.md')}")


def test_the_arrows_step_through_the_panes_tabs_and_wrap(page) -> None:
    a, b, c = NAMES[:3]
    _open(page, a)
    # One tab: nothing to step to.
    page.wait_for("document.querySelector('.btn-back').disabled && document.querySelector('.btn-fwd').disabled")
    _open(page, b, new_tab=True)
    _open(page, c, new_tab=True)
    page.wait_for("!document.querySelector('.btn-back').disabled && !document.querySelector('.btn-fwd').disabled")
    _click(page, "back", b)
    _click(page, "back", a)
    _click(page, "back", c)   # round from the first to the last
    _click(page, "fwd", a)
    assert "Previous tab" in page.eval("document.querySelector('.btn-back').title")
    assert "Next tab" in page.eval("document.querySelector('.btn-fwd').title")


def test_the_wheel_scrolls_an_overflowing_tab_strip(page) -> None:
    for n in NAMES:
        _open(page, n, new_tab=True)
    strip = "Groups.get(S.focus).strip"
    assert page.eval(f"{strip}.scrollWidth > {strip}.clientWidth"), "the tabs should overflow"
    page.eval(f"{strip}.scrollLeft = 0")
    page.eval(f"{strip}.dispatchEvent(new WheelEvent('wheel', {{ deltaY: 120, bubbles: true, cancelable: true }}))")
    assert page.eval(f"{strip}.scrollLeft") > 0


def test_back_and_forward_keys_walk_the_notes_viewed(page) -> None:
    a, b, c = NAMES[:3]
    for n in (a, b, c):
        _open(page, n)   # each replaces the one before, in the same tab
    page.eval("navigate(-1)")
    page.wait_for(f"activeTab().path === {json.dumps(b + '.md')}")
    page.eval("navigate(-1)")
    page.wait_for(f"activeTab().path === {json.dumps(a + '.md')}")
    page.eval("navigate(1)")
    page.wait_for(f"activeTab().path === {json.dumps(b + '.md')}")


def test_back_skips_the_note_already_shown(page) -> None:
    a, b = NAMES[:2]
    _open(page, a)
    _open(page, b)
    # An entry for the note on screen would be a step that goes nowhere.
    page.eval(f"S.navBack.push({{ type: 'file', path: {json.dumps(b + '.md')} }})")
    page.eval("navigate(-1)")
    page.wait_for(f"activeTab().path === {json.dumps(a + '.md')}")
