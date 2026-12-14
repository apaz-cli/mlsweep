"""Right-click menus across the dashboard, driven through headless Chromium.

Every list a person works through has a right-click menu: experiment and run
rows, workers, GPU tiles and run chips, the Logs and Artifacts sidebars, traces
and their events, and the notes panels and tables.  Each offers what the row's
own buttons and clicks do.  A run or experiment named anywhere else (a page
header, a highlighted run, a chip) has a menu of its pages.  A right-click on a
link inside a row keeps the browser's menu (open in new tab, copy link).

Skipped when no Chromium-family browser is installed (set MLSWEEP_TEST_CHROME
to point at one).
"""

import json
import sqlite3

import pytest

from browser import Browser, find_chromium
from campaign_helpers import TOKEN, call, ok, shared_manager, static_url, uid
from mlsweep._snapshot import scan_tree
from mlsweep.run_sweep import upload_snapshot

CHROME = find_chromium()
pytestmark = pytest.mark.skipif(CHROME is None, reason="no Chromium-family browser installed")


@pytest.fixture(scope="module")
def mgr(tmp_path_factory):
    yield from shared_manager(tmp_path_factory, "context_menus")


@pytest.fixture
def page():
    b = Browser(CHROME)
    yield b
    b.close()


def _experiment(mgr, runs, *, status="done"):
    eid = uid("ctx")
    ok(mgr, "POST", "/api/experiments", {"campaign": "test", "experiment_id": eid, "name": eid})
    for rid in runs:
        ok(mgr, "POST", "/api/jobs", {"experiment_id": eid, "run_id": rid, "command": ["echo"]})
        ok(mgr, "PUT", f"/api/jobs/{rid}/status", {"experiment_id": eid, "status": status, "exit_code": 0})
    return eid


def _right_click(page, selector):
    """Dispatch a contextmenu on *selector*; return whether the page took it."""
    return page.eval(f"""(() => {{ const e = document.querySelector({json.dumps(selector)});
        const r = e.getBoundingClientRect();
        const ev = new MouseEvent('contextmenu', {{bubbles: true, cancelable: true,
            clientX: r.x + Math.min(8, r.width / 2), clientY: r.y + Math.min(8, r.height / 2)}});
        e.dispatchEvent(ev); return ev.defaultPrevented; }})()""")


def _row_menu(page):
    page.wait_for("!!document.querySelector('.row-menu')")
    return page.eval("[...document.querySelectorAll('.row-menu-item .mi-label')].map(x => x.textContent)")


def _ctx_menu(page):
    page.wait_for("!!document.querySelector('.ml-ctx')")
    return page.eval("[...document.querySelectorAll('.ml-ctx-item .l')].map(x => x.textContent)")


_notes_menu = _ctx_menu  # the notes page uses the same menu as every other page


def _escape(page):
    page.eval("document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape'}))")


def test_experiment_and_run_rows(mgr, page):
    eid = _experiment(mgr, ["run_a"])
    page.goto(static_url(mgr, "experiments.html", campaign="*"))
    page.wait_for(f"!!document.getElementById('exp-row-{eid}')")

    # The experiment row: its View menu, then Copy ID and its Manage menu.
    assert _right_click(page, f"#exp-row-{eid} .count-cell")
    labels = _row_menu(page)
    assert labels[:4] == ["Results", "Logs", "Artifacts", "Code"], labels
    assert labels[-5:] == ["Copy experiment ID", "Rename…", "Edit description…", "Move to campaign…", "Delete…"], labels
    # It opens at the pointer, not under the row's buttons.
    left = page.eval("parseFloat(document.querySelector('.row-menu').style.left)")
    cell = page.eval(f"document.querySelector('#exp-row-{eid} .count-cell').getBoundingClientRect().x")
    assert abs(left - (cell + 8)) < 2, (left, cell)
    # The button menus are unchanged.
    _escape(page)
    page.eval(f"document.querySelector('#exp-row-{eid} .btn-manage').click()")
    page.wait_for("!!document.querySelector('.row-menu')")
    assert _row_menu(page) == ["Rename…", "Edit description…", "Move to campaign…", "Delete…"]
    _escape(page)

    # A run row, and the details row under it, give the run's menu.
    page.eval(f"toggleExpand({json.dumps(eid)})")
    page.wait_for(f"!!document.querySelector('.run-row[data-exp-id=\"{eid}\"][data-run-id=\"run_a\"]')")
    assert _right_click(page, f'.run-row[data-run-id="run_a"][data-exp-id="{eid}"] .combo-cell')
    labels = _row_menu(page)
    assert labels[:4] == ["Results", "Artifacts", "Logs", "Code"], labels
    assert "Copy run ID" in labels and labels[-1] == "Delete…", labels
    hrefs = page.eval("[...document.querySelectorAll('.row-menu a')].map(a => a.getAttribute('href'))")
    assert any(f"logs.html?experiment={eid}" in h and "run=run_a" in h for h in hrefs), hrefs
    # A Manage verb runs from the right-click menu like from the button.
    page.eval("[...document.querySelectorAll('.row-menu-item')].find(b => b.textContent.includes('Rename')).click()")
    page.wait_for("!!document.querySelector('.ml-dialog input')")
    page.eval("document.querySelector('.ml-dialog input').value = 'renamed'; "
              "document.querySelector('.ml-dialog input').dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', bubbles: true}))")
    page.wait_for(f"(jobsCache[{json.dumps(eid)}] || []).some(j => j.label === 'renamed')")

    # A right-click on a link in a row keeps the browser's menu.
    link = page.eval(f"!!document.querySelector('#exp-row-{eid} a[href]')")
    if link:
        assert not _right_click(page, f"#exp-row-{eid} a[href]")


def test_code_entry_counts_the_snapshot_files(mgr, page, tmp_path):
    """View's Code entry says how many files the code has: the experiment's
    latest code for the experiment, each run's own for a run."""
    eid = uid("ctx_code")
    for i, n in enumerate((2, 3)):
        (tmp_path / f"f{n}.py").write_text("x = 1\n")  # 2 files, then 3
        if i == 0:
            (tmp_path / "train.py").write_text("print(1)\n")
        sid = upload_snapshot(mgr.url, TOKEN, scan_tree(tmp_path))[0]
        status, _ = call(mgr, "POST", f"/api/experiments/{eid}/jobs/bulk", {
            "campaign": "test", "code": {"snapshot": sid},
            "jobs": [{"run_id": f"run{n}", "command": ["true"], "artifact_id": sid}]})
        assert status == 201
    exp = next(e for e in ok(mgr, "GET", "/api/experiments") if e["experiment_id"] == eid)
    assert exp["code_files"] == 3
    jobs = {j["run_id"]: j["code_files"] for j in ok(mgr, "GET", f"/api/experiments/{eid}/jobs")}
    assert jobs == {"run2": 2, "run3": 3}

    def code_count():
        page.wait_for("!!document.querySelector('.row-menu')")
        return page.eval("""[...document.querySelectorAll('.row-menu-item')]
            .find(x => x.querySelector('.mi-label').textContent === 'Code').querySelector('.mi-count')?.textContent""")

    page.goto(static_url(mgr, "experiments.html", campaign="*"))
    page.wait_for(f"!!document.getElementById('exp-row-{eid}')")
    # The row's Code icon carries the count; a right-click lists the same.
    page.wait_for(f"document.querySelector('#exp-row-{eid} .vi[data-page=code]')?.dataset.count === '3'")
    page.eval(f"toggleExpand({json.dumps(eid)})")
    page.wait_for(f"!!document.querySelector('.run-row[data-exp-id=\"{eid}\"][data-run-id=\"run2\"]')")
    assert page.eval(f"document.querySelector('.run-row[data-exp-id=\"{eid}\"][data-run-id=\"run2\"] .vi[data-page=code]').dataset.count") == "2"
    _right_click(page, f'.run-row[data-exp-id="{eid}"][data-run-id="run3"] .combo-cell')
    assert code_count() == "3"


def test_system_page_rows(mgr, page):
    # No worker connects in this test, so nothing really runs: draw an
    # in-flight run and a worker the way /api/jobs and /api/workers report them.
    eid = _experiment(mgr, ["live_r"])
    page.goto(static_url(mgr, "system.html"))
    page.wait_for("typeof renderInFlight === 'function' && !!document.querySelector('#inflight-tbody tr')")
    job = {"experiment_id": eid, "run_id": "live_r", "status": "running", "worker_id": "gpu1:7000",
           "dispatched_gpu_ids": "[0]", "start_time": "2026-11-23T00:00:00Z"}
    page.eval(f"renderInFlight([{json.dumps(job)}])")
    assert _right_click(page, '#inflight-tbody tr[data-run-id="live_r"] td')
    labels = _row_menu(page)
    assert labels[:3] == ["Results", "Artifacts", "Logs"] and labels[-3:] == ["Copy run ID", "Rename…", "Cancel"], labels
    _escape(page)

    worker = {"worker_id": "gpu1:7000", "host": "gpu1", "status": "connected", "gpus": [0, 1],
              "gpu_runs": {"0": [{"experiment_id": eid, "run_id": "live_r"}]}, "max_jobs_per_gpu": 0}
    page.eval(f"renderInFlight([{json.dumps(job)}]); renderWorkers([{json.dumps(worker)}])")
    assert _right_click(page, '.run-chip[data-run="live_r"] .rc-meta')
    labels = _row_menu(page)
    # The run's View items, as on its in-flight row; moving it is a drag.
    assert labels[:5] == ["Requeue anywhere", "Copy run ID", "Results", "Artifacts", "Logs"], labels
    assert labels[-1] == "Cancel run", labels
    assert not any(x.startswith("Move to") for x in labels), labels
    assert page.eval("!!document.querySelector('.run-chip.menu-open')")
    _escape(page)
    page.wait_for("!document.querySelector('.run-chip.menu-open')")

    page.eval(f"renderInFlight([{json.dumps(job)}]); renderWorkers([{json.dumps(worker)}])")
    assert _right_click(page, '.gpu-tile[data-gpu="1"] .gt-bars')
    assert _row_menu(page) == ["Drain GPU 1", "Remove GPU 1 now", "Select"]
    _escape(page)

    page.eval(f"renderInFlight([{json.dumps(job)}]); renderWorkers([{json.dumps(worker)}])")
    assert _right_click(page, ".worker-card .worker-detail")
    assert _row_menu(page) == ["Pause scheduling here", "Drain all GPUs", "Disconnect", "Copy worker ID"]
    _escape(page)


def test_job_queue(mgr, page):
    # No worker connects, so pending runs stay queued.  A paused experiment's
    # runs are listed as held and take no place in the queue order.
    def queued(runs):
        eid = uid("queue")
        ok(mgr, "POST", "/api/experiments", {"campaign": "test", "experiment_id": eid, "name": eid})
        for rid in runs:
            ok(mgr, "POST", "/api/jobs", {"experiment_id": eid, "run_id": rid, "command": ["echo"]})
        return eid
    eid, held = queued(["q_a", "q_b"]), queued(["q_held"])
    ok(mgr, "PUT", f"/api/experiments/{held}/status", {"status": "paused"})
    page.goto(static_url(mgr, "system.html"))
    row = '#queue-tbody tr[data-run-id="{}"]'
    page.wait_for(f"!!document.querySelector({json.dumps(row.format('q_held'))})")
    assert page.eval(f"document.querySelector({json.dumps(row.format('q_held'))}).classList.contains('held')")
    assert page.eval(f"document.querySelector({json.dumps(row.format('q_held'))}).cells[0].textContent") == "—"
    pos = [page.eval(f"+document.querySelector({json.dumps(row.format(r))}).cells[0].textContent") for r in ("q_a", "q_b")]
    assert pos[0] >= 1 and pos[1] == pos[0] + 1, pos
    assert _right_click(page, row.format("q_b") + " td")
    labels = _row_menu(page)
    assert labels[-3:] == ["Copy run ID", "Rename…", "Cancel"], labels
    _escape(page)

    # Cancel takes the run off the queue.
    page.eval(f"void cancelQueued({json.dumps(eid)}, 'q_b')")
    page.wait_for("!!document.querySelector('.ml-dialog .ml-btn-danger')")
    page.eval("document.querySelector('.ml-dialog .ml-btn-danger').click()")
    page.wait_for(f"!document.querySelector({json.dumps(row.format('q_b'))})")
    ok(mgr, "PUT", f"/api/experiments/{held}/status", {"status": "aborted"})
    ok(mgr, "POST", f"/api/jobs/q_a/cancel?experiment_id={eid}")


def test_logs_run_list(mgr, page):
    eid = _experiment(mgr, ["r1", "r2"])
    page.goto(static_url(mgr, "logs.html", experiment=eid))
    page.wait_for("document.querySelectorAll('.job-item').length === 2")
    assert _right_click(page, '.job-item[data-run-id="r2"]')
    labels = _ctx_menu(page)
    # The run's View items as on the Experiments tab, less Logs (this page).
    assert labels[:3] == ["Show logs", "Download log", "Rename…"], labels
    assert labels[3:6] == ["Results", "Artifacts", "Code"], labels
    assert labels[-1] == "Copy run ID", labels
    page.eval("[...document.querySelectorAll('.ml-ctx-item')].find(b => b.textContent === 'Show logs').click()")
    page.wait_for("document.querySelector('.job-item.selected')?.dataset.runId === 'r2'")


def test_artifacts_sidebar_files_and_cards(mgr, page):
    eid = _experiment(mgr, ["r1", "r2"])
    for rid in ("r1", "r2"):
        art = mgr.mlsweep_dir / "experiments" / eid / rid / "artifacts"
        art.mkdir(parents=True)
        (art / "out.txt").write_text(f"from {rid}")
    page.goto(static_url(mgr, "files.html", experiment=eid))
    page.wait_for("document.querySelectorAll('.run-item').length === 2")
    assert _right_click(page, '.run-item[data-run-id="r1"] .run-info')
    # Every run starts in the comparison; the menu takes one out and puts it back.
    labels = _ctx_menu(page)
    assert labels[:3] == ["Browse files", "Leave out of the comparison", "Download all files (.zip)"], labels
    page.eval("[...document.querySelectorAll('.ml-ctx-item')].find(b => b.textContent.startsWith('Leave out')).click()")
    page.wait_for("!checkedRuns.has('r1') && !document.querySelector('.run-item[data-run-id=\"r1\"] input').checked")
    _right_click(page, '.run-item[data-run-id="r1"] .run-info')
    assert "Add to the comparison" in _ctx_menu(page)
    page.eval("[...document.querySelectorAll('.ml-ctx-item')].find(b => b.textContent.startsWith('Add to')).click()")
    page.wait_for("checkedRuns.has('r1')")
    _right_click(page, '.run-item[data-run-id="r1"] .run-info')
    _ctx_menu(page)
    page.eval("[...document.querySelectorAll('.ml-ctx-item')].find(b => b.textContent === 'Browse files').click()")
    page.wait_for("!!document.querySelector('#file-tree .file-row[data-path=\"out.txt\"]')")

    assert _right_click(page, '#file-tree .file-row[data-path="out.txt"]')
    assert _ctx_menu(page) == ["Preview", "Download", "Open in a new tab", "Compare across runs", "Copy path"]
    # Compare across runs shows the file for each checked run.
    page.eval("[...document.querySelectorAll('.ml-ctx-item')].find(b => b.textContent === 'Compare across runs').click()")
    page.wait_for("document.querySelectorAll('#compare-grid .run-card').length === 2")
    assert page.eval("document.getElementById('file-path-sel').value") == "out.txt"
    assert _right_click(page, '#compare-grid .run-card[data-run-id="r2"] .card-header')
    labels = _ctx_menu(page)
    assert labels[:2] == ["Download this file", "Open this file in a new tab"], labels
    assert "Leave out of the comparison" in labels


def test_trace_list_and_events(mgr, page):
    keep, drop = uid("tr"), uid("tr")
    for sid in (keep, drop):
        ok(mgr, "POST", "/api/capture/sessions", {"session": {
            "session_id": sid, "agent": "claude_code", "title": sid, "state": "active"},
            "events": [{"seq": 1, "ts": 1.0, "kind": "user", "text": "first prompt"},
                       {"seq": 2, "ts": 2.0, "kind": "assistant", "text": "an answer"}]})
    page.goto(static_url(mgr, "traces.html", session=keep))
    page.wait_for(f"!!document.querySelector('.session-item[data-session=\"{drop}\"]')")
    page.eval(f"openSession({json.dumps(keep)})")
    page.wait_for("document.querySelectorAll('#ledger tr.event').length === 2")

    # An event: inspect it or copy a way back to it.
    assert _right_click(page, '#ledger tr.event[data-seq="2"] .content-col')
    assert _ctx_menu(page) == ["Inspect", "Copy text", "Copy note link", "Copy note reference", "Copy as embed"]
    page.eval("[...document.querySelectorAll('.ml-ctx-item')].find(b => b.textContent.startsWith('Inspect')).click()")
    page.wait_for("document.getElementById('inspector').classList.contains('open')")

    # A trace that is not open: the ⋯ menu's entries for it, and deleting it
    # leaves the open trace alone.
    assert _right_click(page, f'.session-item[data-session="{drop}"]')
    labels = _ctx_menu(page)
    assert labels == ["Open", "Copy note reference", "Copy trace id", "Download transcript", "Download as ATIF",
                      "Delete trace"], labels
    page.eval("[...document.querySelectorAll('.ml-ctx-item')].find(b => b.textContent === 'Delete trace').click()")
    page.wait_for("!!document.querySelector('.ml-dialog')")
    page.eval("[...document.querySelectorAll('.ml-dialog button')].find(b => b.textContent === 'Confirm').click()")
    page.wait_for(f"!document.querySelector('.session-item[data-session=\"{drop}\"]')")
    assert page.eval("current && current.session_id") == keep
    assert page.eval("document.querySelectorAll('#ledger tr.event').length") == 2


def _insert_metrics(server, experiment, run, points):
    con = sqlite3.connect(server.mlsweep_dir.parent / "manager.db")
    try:
        job_key, attempt = con.execute(
            "SELECT job_key, attempt FROM jobs WHERE experiment_id = ? AND run_id = ?",
            (experiment, run)).fetchone()
        for step, data in points:
            con.execute("INSERT OR REPLACE INTO metrics (job_key, attempt, step, data) VALUES (?, ?, ?, ?)",
                        (job_key, attempt, step, json.dumps(data)))
        con.commit()
    finally:
        con.close()


def test_notes_panels_and_tables(mgr, page):
    eid = _experiment(mgr, ["r0"])
    _insert_metrics(mgr, eid, "r0", [(1, {"loss": 1.0}), (2, {"loss": 0.25})])
    word = uid("zebra")
    ok(mgr, "PUT", "/api/notes/file", {"path": "ctx/target.md", "content": f"# Target\n\n{word}\n", "base_hash": None})
    ok(mgr, "PUT", "/api/notes/file", {"path": "ctx/source.md", "base_hash": None, "content":
        f"# Source\n\nSee [[target]].\n\n```mlsweep-table\nexperiments: {eid}\nmetrics: [loss]\n```\n"})

    # A search hit.
    page.goto(static_url(mgr, "notes.html"))
    page.wait_for("typeof switchPane === 'function' && S.fileMap.has('ctx/target.md')")
    page.eval(f"searchFor({json.dumps(word)})")
    page.wait_for("!!document.querySelector('#search-results .sr, .sr')")
    assert _right_click(page, ".sr .sr-path")
    labels = _notes_menu(page)
    assert labels == ["Open in new tab", "Open to the side", "Reveal in file tree", "Copy path", "Copy wikilink"], labels

    # A backlink in the right panel.
    page.eval("mlCloseContextMenu(); openFile('ctx/target.md')")
    page.wait_for("[...document.querySelectorAll('.ritem')].some(r => r.title === 'ctx/source.md')")
    page.eval("""(() => { const t = [...document.querySelectorAll('.ritem')].find(r => r.title === 'ctx/source.md');
        t.id = 'backlink-under-test'; })()""")
    assert _right_click(page, "#backlink-under-test")
    assert _notes_menu(page)[0] == "Open in new tab"
    page.eval("[...document.querySelectorAll('.ml-ctx-item')].find(r => r.querySelector('.l').textContent === 'Open in new tab').click()")
    page.wait_for("S.tabs.filter(t => t.path === 'ctx/source.md').length === 1")

    # A run in a table block: its pages, and on a metric cell an evidence link.
    page.wait_for("!!document.querySelector('.nb-table td[data-metric=\"loss\"]')", timeout=20)
    assert _right_click(page, '.nb-table td[data-metric="loss"]')
    labels = _notes_menu(page)
    assert labels[:4] == ["Results", "Artifacts", "Logs", "Code"], labels
    assert labels[-2:] == ["Copy value", "Copy evidence link"], labels
    # The run's own link keeps the browser's menu.
    page.eval("mlCloseContextMenu()")
    assert not _right_click(page, ".nb-table a.nb-run")


def test_run_and_experiment_references(mgr, page):
    """A run or experiment named outside a list (a page header, a highlighted
    run, a chip) has the same menu of its pages, without the page it is on."""
    eid = _experiment(mgr, ["r1"])
    _insert_metrics(mgr, eid, "r1", [(1, {"loss": 1.0}), (2, {"loss": 0.5})])

    # Results: the experiment's name, and the highlighted run's name.
    page.goto(static_url(mgr, "results.html", experiment=eid))
    page.wait_for(f"document.getElementById('exp-name').dataset.mlExp === {json.dumps(eid)}")
    assert _right_click(page, "#exp-name")
    labels = _ctx_menu(page)
    # The experiment's View items, in the Experiments tab's order and with its
    # counts, less Results (this page).
    page.wait_for("!!document.querySelector('.ml-ctx-item .c')")
    items = page.eval("[...document.querySelectorAll('.ml-ctx-item')].map(b => "
                      "[b.querySelector('.l').textContent, b.querySelector('.c')?.textContent ?? null, !!b.querySelector('.i svg')])")
    assert [i[0] for i in items[:3]] == ["Logs", "Artifacts", "Code"], items
    assert items[0][1] == "1" and items[0][2], items
    assert "Results" not in [i[0] for i in items], items
    assert labels[-1] == "Copy experiment ID" and "Export" in labels, labels
    page.eval("mlCloseContextMenu(); setSelectedRun('r1')")
    page.wait_for("!!document.querySelector('#run-bar .rb-name')")
    assert _right_click(page, "#run-bar .rb-name")
    labels = _ctx_menu(page)
    assert labels[:3] == ["Artifacts", "Logs", "Code"] and "Results" not in labels, labels
    assert labels[-2:] == ["Copy run ID", "Copy experiment ID"], labels
    # A page entry is a link, so a middle-click opens it in a tab.
    assert page.eval("[...document.querySelectorAll('a.ml-ctx-item')].some(a => a.textContent === 'Logs')")
    page.eval("[...document.querySelectorAll('.ml-ctx-item')].find(b => b.textContent === 'Logs').click()")
    page.wait_for("location.pathname.endsWith('logs.html')")
    assert page.eval("new URLSearchParams(location.search).get('run')") == "r1"
    assert page.eval("new URLSearchParams(location.search).get('experiment')") == eid

    # Logs: the open run's name in the header.
    page.wait_for("document.getElementById('log-run-id').dataset.mlRun === 'r1'")
    assert _right_click(page, "#log-run-id")
    labels = _ctx_menu(page)
    assert labels[:2] == ["Results", "Artifacts"] and "Logs" not in labels, labels

    # Traces: a linked experiment's chip is a link, so the menu opens it in a
    # new tab too.
    sid = uid("tr")
    ok(mgr, "POST", "/api/capture/sessions", {"session": {
        "session_id": sid, "agent": "claude_code", "title": sid, "state": "active"},
        "events": [{"seq": 1, "ts": 1.0, "kind": "user", "text": "hi"}]})
    linked = uid("ctx")
    ok(mgr, "POST", "/api/experiments", {"campaign": "test", "experiment_id": linked, "name": linked,
                                         "capture_session": sid})
    eid = linked
    page.goto(static_url(mgr, "traces.html", session=sid))
    page.wait_for(f"!!document.querySelector('.link-chip[data-ml-exp=\"{eid}\"]')")
    assert _right_click(page, ".link-chip")
    labels = _ctx_menu(page)
    assert labels[0] == "Open link in a new tab" and "Traces" not in labels, labels
    assert labels[1:4] == ["Results", "Logs", "Artifacts"], labels

    # A page's own menu wins over the shared one: a tagged element inside a
    # row that has a menu gets the row's.
    page.eval("""(() => { const s = document.querySelector('.session-item');
        const t = document.createElement('span'); t.id = 'tagged-in-row'; t.textContent = 'x';
        mlTagEntity(t, 'e', 'r'); s.append(t); })()""")
    page.eval("mlCloseContextMenu()")
    assert _right_click(page, "#tagged-in-row")
    assert "Copy trace id" in _ctx_menu(page)


def test_code_download_button_never_pops_in(mgr, page, tmp_path):
    """The Code page's zip button shows from the first frame when there is code, and
    links to nothing until the code loads; with no code it hides."""
    eid = uid("zip")
    (tmp_path / "train.py").write_text("print(1)\n")
    sid = upload_snapshot(mgr.url, TOKEN, scan_tree(tmp_path))[0]
    status, _ = call(mgr, "POST", f"/api/experiments/{eid}/jobs/bulk", {
        "campaign": "test", "code": {"snapshot": sid},
        "jobs": [{"run_id": "r", "command": ["true"], "artifact_id": sid}]})
    assert status == 201
    page.call("Page.enable")
    page.call("Page.addScriptToEvaluateOnNewDocument", source="""window.zipStates = [];
      const rec = () => {
        const z = document.getElementById('zip-link');
        if (z) { const v = getComputedStyle(z).visibility; if (zipStates[zipStates.length - 1] !== v) zipStates.push(v); }
        requestAnimationFrame(rec);
      };
      requestAnimationFrame(rec);""")
    page.goto(static_url(mgr, "code.html", experiment=eid))
    page.wait_for("document.getElementById('zip-link').getAttribute('href').includes('archive.zip')")
    assert page.eval("zipStates") == ["visible"]

    bare = uid("zip_none")
    ok(mgr, "POST", "/api/experiments", {"campaign": "test", "experiment_id": bare, "name": bare})
    ok(mgr, "POST", "/api/jobs", {"experiment_id": bare, "run_id": "r", "command": ["true"]})
    page.goto(static_url(mgr, "code.html", experiment=bare))
    page.wait_for("getComputedStyle(document.getElementById('zip-link')).visibility === 'hidden'")
    assert page.eval("document.getElementById('zip-link').getAttribute('href')") == "#"
