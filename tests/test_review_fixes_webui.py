"""Regression tests for the 2026-12 review fixes in the dashboard's own JS.

Each test drives a real page in headless Chromium against a real manager.
Where a test needs a slow or failing network it swaps the page's own fetch
helpers from inside the page, as tests/test_webui_async_races.py does.

Skipped when no Chromium-family browser is installed.
"""

import json
import re
import time
from pathlib import Path

import pytest

from browser import Browser, find_chromium
from campaign_helpers import ok, shared_manager, static_url, uid

CHROME = find_chromium()
pytestmark = pytest.mark.skipif(CHROME is None, reason="no Chromium-family browser installed")

WEBUI = Path(__file__).resolve().parent.parent / "mlsweep" / "webui"


@pytest.fixture(scope="module")
def mgr(tmp_path_factory):
    yield from shared_manager(tmp_path_factory, "review_fixes_webui")


@pytest.fixture
def page():
    b = Browser(CHROME)
    yield b
    b.close()


def _experiment(mgr, runs):
    eid = uid("rf")
    ok(mgr, "POST", "/api/experiments", {"campaign": "test", "experiment_id": eid, "name": eid})
    for rid in runs:
        ok(mgr, "POST", "/api/jobs", {"experiment_id": eid, "run_id": rid, "command": ["echo"]})
    return eid


# ── 1. worker-reported numbers never become markup ──────────────────────────

HOSTILE_WORKER = {
    "worker_id": "w1", "status": "connected", "host": "h",
    "gpus": ['0"><img id=pwn0 data-act=x>', 1],
    "gpu_stats": {"1": {"util_pct": '50"><img id=pwn1>', "mem_used_mb": "<img id=pwn2>",
                        "mem_total_mb": "4"}},
    "max_jobs_per_gpu": "2<img id=pwn3>",
    "gpu_runs": {"1": [{"experiment_id": "e", "run_id": "r", "last_step": "<img id=pwn4>",
                        "total_steps": "<img id=pwn5>"}]},
}


def test_gpu_tile_coerces_worker_numbers(mgr, page):
    page.goto(static_url(mgr, "system.html"))
    page.wait_for("typeof gpuTile === 'function'")
    got = page.eval(f"""(() => {{
        const w = {json.dumps(HOSTILE_WORKER)};
        const d = document.createElement('div');
        d.innerHTML = allGpusOf(w).map(g => gpuTile(w, g)).join('') + gpuTile(w, w.gpus[0]);
        return {{ gpus: allGpusOf(w), imgs: d.querySelectorAll('img').length,
                  tiles: [...d.querySelectorAll('.gpu-tile')].map(t => t.dataset.gpu),
                  bar: d.querySelector('.gt-bar i').getAttribute('style') }};
    }})()""")
    assert got["gpus"] == [1]
    assert got["imgs"] == 0
    assert got["tiles"] == ["1"]
    assert got["bar"] == "width:0%"


def test_step_timer_ignores_non_numeric_steps(mgr, page):
    eid = _experiment(mgr, ["r1"])
    page.goto(static_url(mgr, "logs.html", experiment=eid))
    page.wait_for("typeof MLStepTimer === 'object'")
    html = page.eval("""(() => {
        const d = document.createElement('div'); document.body.append(d);
        MLStepTimer.seed({ run_id: 'bad', last_step: '<img id=pwn>' });
        MLStepTimer.seed({ run_id: 'ok', last_step: 5, total_steps: '<img id=pwn>' });
        MLStepTimer.onMetric({ run_id: 'ok', step: '<img id=pwn>' });
        MLStepTimer.mount(d, () => 'ok');
        const k = document.createElement('div'); document.body.append(k);
        MLStepTimer.mount(k, () => 'bad');
        return d.innerHTML + '|' + k.innerHTML;
    })()""")
    assert "<img" not in html
    assert "<b>5</b>" in html and "waiting for the first step" in html


# ── 2-4. notes: odd percent signs, page ids, captions ───────────────────────

def _notes(mgr, page):
    page.goto(static_url(mgr, "notes.html"))
    page.wait_for("typeof renderMarkdown === 'function' && typeof Resolver !== 'undefined'")


def _render(page, text):
    return page.eval(
        "(() => { S.files = [{path: 'fig.png'}, {path: 'other.md'}]; S.fileMap = new Map(); Resolver.rebuild(); "
        "const d = document.createElement('div'); d.className = 'rf-out'; document.body.append(d); "
        "renderMarkdown(%s, 'n.md', d); return d.id = 'rf-' + Math.random().toString(36).slice(2); })()"
        % json.dumps(text))


def _in(page, ident, expr):
    return page.eval(f"(() => {{ const r = document.getElementById({json.dumps(ident)}); return {expr}; }})()")


def test_bad_percent_encoding_in_links_does_not_stop_rendering(mgr, page):
    _notes(mgr, page)
    ident = _render(page, "[see](other.md#50%)\n\n[x](#a%zz)\n\n## After {#after}\n\nThe rest.\n")
    assert _in(page, ident, "r.querySelector('h2').id") == "user-content-after"
    assert _in(page, ident, "r.textContent.includes('The rest.')")
    assert _in(page, ident, "r.querySelector('a[data-path]').dataset.heading") == "50%"
    # The click handler decodes the anchor too; it must not throw.
    assert page.eval("safeDecode('a%zz')") == "a%zz"
    assert page.eval("safeDecode('a%20b')") == "a b"


def test_note_ids_cannot_take_page_element_ids(mgr, page):
    _notes(mgr, page)
    ident = _render(page, '## Hijack {#toasts}\n\n<div id="lightbox">x</div>\n\n<img name="S">\n\n'
                          "![[fig.png]]\nFigure: Plot {#fig-a}\n\n[back](#toasts)\n")
    assert page.eval("document.querySelectorAll('#toasts, #lightbox').length") == 2
    assert page.eval("document.getElementById('toasts').closest('.rf-out') === null")
    assert _in(page, ident, "r.querySelector('h2').id") == "user-content-toasts"
    assert _in(page, ident, "r.querySelector('div[id]').id") == "user-content-lightbox"
    assert _in(page, ident, "r.querySelector('img[name]').getAttribute('name')") == "user-content-S"
    # Note-only prefixes stay, so existing #fig-a links keep working.
    assert _in(page, ident, "r.querySelector('figure.note-fig').id") == "fig-a"
    # An in-note #toasts link still reaches the heading.
    assert _in(page, ident, """(() => {
        let hit = null;
        const orig = Element.prototype.scrollIntoView;
        Element.prototype.scrollIntoView = function () { hit = this; };
        try { scrollToHeading(r, 'toasts'); } finally { Element.prototype.scrollIntoView = orig; }
        return hit && hit.tagName; })()""") == "H2"


def test_page_ids_do_not_use_note_prefixes():
    """noteId leaves ids with these prefixes alone, so no page id may use them."""
    prefix = re.compile(r"^(?:user-content-|h-|fig[-:]|tbl[-:]|fn-|fnref-)")
    ids = set()
    for f in WEBUI.glob("*.html"):
        ids |= set(re.findall(r'\bid="([^"$]+)"', f.read_text()))
    for f in WEBUI.glob("*.js"):
        if f.name.startswith(("vendor", "plotly")):
            continue
        ids |= set(re.findall(r'getElementById\("([^"]+)"\)', f.read_text()))
        ids |= set(re.findall(r'\$\("([A-Za-z][\w-]*)"\)', f.read_text()))
    assert ids and not [i for i in ids if prefix.match(i)]


def test_caption_id_strip_keeps_markup_whole(mgr, page):
    _notes(mgr, page)
    ident = _render(page, '![[fig.png]]\nFigure: <span title="{#">odd</span> tail {#fig-z}\n')
    assert _in(page, ident, "r.querySelector('figure.note-fig').id") == "fig-z"
    assert _in(page, ident, "r.querySelector('figcaption span[title]').getAttribute('title')") == "{#"
    cap = _in(page, ident, "r.querySelector('figcaption').textContent")
    assert cap.startswith("Figure 1.") and "odd tail" in cap and "{#fig-z}" not in cap


def test_callout_marker_line_removed_through_the_dom(mgr, page):
    _notes(mgr, page)
    ident = _render(page, "> [!note] Title **bold**\n> Body <span title=\"a<b\">text</span>\n")
    assert _in(page, ident, "r.querySelector('.callout-title').textContent").endswith("Title bold")
    body = _in(page, ident, "r.querySelector('.callout p').textContent")
    assert body.strip() == "Body text"
    assert _in(page, ident, "r.querySelector('.callout p span').title") == "a<b"


# ── 5, 7. export page ──────────────────────────────────────────────────────

def test_export_poll_retries_after_a_failure(mgr, page):
    page.goto(static_url(mgr, "export.html"))
    page.wait_for("typeof pollExports === 'function'")
    page.eval("""(() => {
        const original = apiFetch;
        window.__polls = 0;
        apiFetch = (url, opts) => {
            if (url !== '/api/exports') return original(url, opts);
            window.__polls++;
            return window.__polls === 1 ? Promise.reject(new TypeError('offline')) : original(url, opts);
        };
    })()""")
    page.eval("pollExports()")
    page.wait_for("window.__polls === 1 && pollTimer !== null")
    page.wait_for("window.__polls === 2", timeout=6)
    # The retry worked and nothing is running, so polling stops.
    page.wait_for("pollTimer === null && pollFailures === 0")


def test_export_links_only_open_http(mgr, page):
    page.goto(static_url(mgr, "export.html"))
    page.wait_for("typeof renderExports === 'function'")
    got = page.eval("""(() => {
        renderExports([{ export_id: 'x', entity: '', project: 'p', scope: 'experiment', scope_label: 's',
          status: 'done', done: 2, total: 2, runs: [
            { run_id: 'a', experiment: 'e', status: 'done', url: 'javascript:alert(1)' },
            { run_id: 'b', experiment: 'e', status: 'done', url: 'https://wandb.ai/x' }] }]);
        return [...document.querySelectorAll('#export-list a')].map(a => a.getAttribute('href'));
    })()""")
    assert got == ["https://wandb.ai/x"]
    assert page.eval("[webURL('JavaScript:x'), webURL('http://a'), webURL(null)]") == [False, True, False]


# ── 6. logs page ───────────────────────────────────────────────────────────

LOG_STUB = """
window.__logText = Array.from({length: 150000}, (_, i) => 'line ' + i).join('\\n') + '\\n';
window.__logFetches = 0;
window.__sockets = [];
const realFetch = window.fetch;
window.fetch = (url, opts) => {
  if (String(url).includes('/jobs/r1/logs')) {
    window.__logFetches++;
    return Promise.resolve(new Response(window.__logText, { headers: { 'X-Log-Seq': '0' } }));
  }
  return realFetch(url, opts);
};
const RealWS = window.WebSocket;
window.WebSocket = function (...a) { const s = new RealWS(...a); window.__sockets.push(s); return s; };
window.WebSocket.prototype = RealWS.prototype;
"""


def test_long_log_shows_its_tail_and_resumes_on_reconnect(mgr, page):
    eid = _experiment(mgr, ["r1"])
    page.call("Page.addScriptToEvaluateOnNewDocument", source=LOG_STUB)
    page.goto(static_url(mgr, "logs.html", experiment=eid, run="r1"))
    page.wait_for("!!document.querySelector('#log-output .log-trunc')")
    page.wait_for("window.__sockets.length > 0 && window.__sockets.at(-1).readyState === 1")
    page.wait_for("window.__logFetches >= 2")   # the socket's open reloads once
    shown = page.eval("document.getElementById('log-output').textContent")
    assert len(shown) < 1_100_000
    assert "line 149999" in shown and "line 0\n" not in shown
    assert "Show all" in page.eval("document.querySelector('.log-trunc').textContent")

    # A reconnect fetches again but only appends what is new.
    page.eval("document.querySelector('.log-trunc').__mark = 1; "
              "window.__logText += 'after reconnect\\n'; window.__sockets.at(-1).close()")
    fetches = page.eval("window.__logFetches")
    page.wait_for(f"window.__logFetches > {fetches}", timeout=10)
    page.wait_for("document.getElementById('log-output').textContent.includes('after reconnect')")
    assert page.eval("document.querySelector('.log-trunc').__mark") == 1
    assert page.eval("document.getElementById('log-output').textContent.split('line 149999').length") == 2

    # Collapse JSON redraws only the kept tail.
    page.eval("const c = document.getElementById('collapse-json'); c.click();")
    time.sleep(0.3)
    assert len(page.eval("document.getElementById('log-output').textContent")) < 1_100_000


# ── 8. experiments page row ids ────────────────────────────────────────────

def test_job_detail_lookup_is_unambiguous(mgr, page):
    page.goto(static_url(mgr, "experiments.html"))
    page.wait_for("typeof toggleJobDetail === 'function' && typeof runsHtml === 'function'")
    got = page.eval("""(() => {
        jobsCache['a-b'] = [{ experiment_id: 'a-b', run_id: 'c', status: 'done', priority: 0, retry_count: 0, max_retries: 0 }];
        jobsCache['a'] = [{ experiment_id: 'a', run_id: 'b-c', status: 'done', priority: 0, retry_count: 0, max_retries: 0 }];
        const tb = document.getElementById('exp-tbody');
        tb.insertAdjacentHTML('beforeend', runsHtml('a-b') + runsHtml('a'));
        toggleJobDetail('a', 'b-c');
        const row = (e, r) => tb.querySelector(`tr.job-detail-row[data-exp-id="${e}"][data-run-id="${r}"]`);
        return [row('a-b', 'c').style.display, row('a', 'b-c').style.display];
    })()""")
    assert got == ["none", ""]


# ── 9. context menu keyboard ───────────────────────────────────────────────

def test_context_menu_takes_focus_and_arrows_move(mgr, page):
    page.goto(static_url(mgr, "export.html"))
    page.wait_for("typeof mlMenuAt === 'function'")
    key = "(k => document.activeElement.dispatchEvent(new KeyboardEvent('keydown', {key: k, bubbles: true, cancelable: true})))"
    focused = "document.activeElement.textContent"
    page.eval("""(() => {
        const b = document.createElement('button'); b.id = 'rf-opener'; b.textContent = 'opener';
        document.body.append(b); b.focus();
        window.__ran = null;
        mlMenuAt(20, 20, [{ title: 'T' }, { label: 'A', run: () => { window.__ran = 'A'; } },
          { label: 'B', disabled: true }, '-', { label: 'C', run: () => { window.__ran = 'C'; } }]);
    })()""")
    assert page.eval(focused) == "A"
    page.eval(f"{key}('ArrowDown')")
    assert page.eval(focused) == "C"   # the disabled item is skipped
    page.eval(f"{key}('ArrowDown')")
    assert page.eval(focused) == "A"   # wraps
    page.eval(f"{key}('End')")
    assert page.eval(focused) == "C"
    page.eval(f"{key}('Home')")
    assert page.eval(focused) == "A"
    page.eval(f"{key}('ArrowUp')")
    assert page.eval(focused) == "C"
    page.eval(f"{key}('Enter')")
    assert page.eval("window.__ran") == "C"
    assert page.eval("!document.querySelector('.ml-ctx') && document.activeElement.id") == "rf-opener"

    page.eval("mlMenuAt(20, 20, [{ label: 'A', run: () => {} }])")
    assert page.eval(focused) == "A"
    page.eval(f"{key}('Escape')")
    assert page.eval("!document.querySelector('.ml-ctx') && document.activeElement.id") == "rf-opener"


# ── evidence numbers read the same way as the lint ─────────────────────────

def test_evidence_claims_match_the_lint(mgr, page):
    from mlsweep._notes_lint import _claimed_number
    _notes(mgr, page)
    cases = ["1.2M", "5k", "42%", "0.42", "1,234", "~3.5", "\u22122.0", "1e-3", "2.3x", "about 3", "", "1.5 B"]
    got = page.eval(f"{json.dumps(cases)}.map(t => nbClaimed(t))")
    for text, js in zip(cases, got):
        py = _claimed_number(text)
        if py is None:
            assert js is None, text
        else:
            assert js is not None, text
            assert js["values"] == pytest.approx(list(py[0])) and js["half"] == pytest.approx(py[1]), text
    checks = page.eval("""[['1.2M', 1234567], ['1.2M', 1300000], ['42%', 0.42], ['42%', 42.1],
        ['42%', 0.5], ['5k', 5004]].map(([t, v]) => nbClaimMatches(nbClaimed(t), v))""")
    assert checks == [True, False, True, True, False, True]
