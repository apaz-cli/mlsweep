"""Wide tables and code blocks in a live note: dragging the scrollbar scrolls,
and a press on the content still opens the block for editing.

Uses real mouse input, so the browser's own scrollbar handles the drag.
Skipped when no Chromium-family browser is installed.
"""

import json

import pytest

from browser import Browser, find_chromium
from campaign_helpers import shared_manager, static_url

CHROME = find_chromium()
pytestmark = pytest.mark.skipif(CHROME is None, reason="no Chromium-family browser installed")

COLS = 40
TABLE = "\n".join([
    "|" + "|".join(f" column {i} " for i in range(COLS)) + "|",
    "|" + "---|" * COLS,
    "|" + "|".join(f" value {i} " for i in range(COLS)) + "|",
])
NOTE = f"# Wide\n\n{TABLE}\n\n```\n{'long line ' * 80}\n```\n"


@pytest.fixture(scope="module")
def mgr(tmp_path_factory):
    yield from shared_manager(tmp_path_factory, "notes_wide")


@pytest.fixture(scope="module")
def browser(mgr):
    (mgr.mlsweep_dir / "notes" / "wide.md").write_text(NOTE)
    b = Browser(CHROME)
    yield b
    b.close()


@pytest.fixture
def page(mgr, browser):
    browser.goto(static_url(mgr, "notes.html"))
    browser.eval("localStorage.clear()")
    browser.goto(static_url(mgr, "notes.html"))
    browser.wait_for("S.ready && S.fileMap.has('wide.md')", timeout=20)
    browser.eval("openFile('wide.md', { newTab: true })")
    browser.wait_for("!!document.querySelector('.lv-doc .table-wrap') && !!document.querySelector('.lv-doc pre')")
    # Chromium drags a scrollbar only once it has been painted.
    browser.eval("new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(done, 100))))")
    return browser


def mouse(page, kind, x, y) -> None:  # type: ignore[no-untyped-def]
    page.call("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left",
              buttons=0 if kind == "mouseReleased" else 1, clickCount=1)


def box(page, selector):  # type: ignore[no-untyped-def]
    return page.eval(f"""(() => {{
      const e = document.querySelector({json.dumps(selector)}), r = e.getBoundingClientRect();
      return {{ left: r.left, top: r.top, bottom: r.bottom, over: e.scrollWidth - e.clientWidth,
               bar: e.offsetHeight - e.clientHeight - 2 * e.clientTop }};
    }})()""")


@pytest.mark.parametrize("selector", [".lv-doc .table-wrap", ".lv-doc pre"])
def test_dragging_the_scrollbar_scrolls_without_editing(page, selector) -> None:
    b = box(page, selector)
    assert b["over"] > 0 and b["bar"] > 0
    x, y = b["left"] + 30, b["bottom"] - b["bar"] / 2 - 1
    mouse(page, "mousePressed", x, y)
    mouse(page, "mouseMoved", x + 60, y)
    mouse(page, "mouseMoved", x + 120, y)
    mouse(page, "mouseReleased", x + 120, y)
    page.wait_for(f"document.querySelector({json.dumps(selector)}).scrollLeft > 50", timeout=5)
    assert page.eval("activeTab().live.editing") == -1


@pytest.mark.parametrize("selector", [".lv-doc .table-wrap", ".lv-doc pre"])
def test_clicking_the_content_still_edits(page, selector) -> None:
    b = box(page, selector)
    mouse(page, "mousePressed", b["left"] + 30, b["top"] + 15)
    mouse(page, "mouseReleased", b["left"] + 30, b["top"] + 15)
    page.wait_for("!!document.querySelector('.lv-doc textarea')", timeout=5)
