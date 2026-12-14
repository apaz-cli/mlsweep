"""Layout of the experiments page, driven through headless Chromium.

Runs are rows of the experiments table, so they share its columns.  Action
cells must stay real table cells.  As flex boxes they stopped stretching to
their row, so any row taller than its buttons drew a stepped bottom border
under Actions.  A long run ID wraps rather than widening the Name column.

Skipped when no Chromium-family browser is installed (set MLSWEEP_TEST_CHROME
to point at one).
"""

import json

import pytest

from browser import Browser, find_chromium
from campaign_helpers import ok, shared_manager, static_url, uid
from conftest import _start_manager, _teardown_manager
from mlsweep import _notes_git

CHROME = find_chromium()
pytestmark = pytest.mark.skipif(CHROME is None, reason="no Chromium-family browser installed")


@pytest.fixture(scope="module")
def mgr(tmp_path_factory):
    yield from shared_manager(tmp_path_factory, "experiments_webui")


def _experiment(mgr, run_ids, status, name=None, capture_session=None, note=None):
    eid = uid("layout")
    body = {"campaign": "test", "experiment_id": eid, "name": name or eid}
    if capture_session:
        body["capture_session"] = capture_session  # the agent session that submitted it
    if note:
        body["note"] = note
    ok(mgr, "POST", "/api/experiments", body)
    for rid in run_ids:
        ok(mgr, "POST", "/api/jobs", {"experiment_id": eid, "run_id": rid, "command": ["echo"]})
        ok(mgr, "PUT", f"/api/jobs/{rid}/status", {"experiment_id": eid, "status": "done", "exit_code": 0})
    ok(mgr, "PUT", f"/api/experiments/{eid}/status", {"status": status})
    return eid


@pytest.mark.parametrize("width", [1300, 900])
def test_runs_share_the_experiment_columns(mgr, width):
    eids = [
        # A name that wraps makes its row taller than the buttons in Actions.
        _experiment(mgr, ["short"], "completed",
                    name="tokenizer ablation with a name long enough to wrap onto a second line " * 2),
        _experiment(mgr, ["a_much_longer_run_id_lr0.0003_bs512_seed1", "r2"], "running"),
    ]
    b = Browser(CHROME)
    try:
        b.call("Emulation.setDeviceMetricsOverride", width=width, height=900,
               deviceScaleFactor=1, mobile=False)
        b.goto(static_url(mgr, "experiments.html"))
        width_js = "Math.round(document.getElementById('exp-table').getBoundingClientRect().width)"
        b.wait_for(f"!!document.querySelector('.exp-row[data-exp-id={json.dumps(eids[-1])}]')")
        for eid in eids:
            b.eval(f"toggleExpand({json.dumps(eid)})")
            b.wait_for(f"runRowsOf({json.dumps(eid)}).some(r => r.classList.contains('run-row'))")

        # Every cell of a row ends on the same line, so its bottom border is unbroken.
        stepped = b.eval("""[...document.querySelectorAll('.exp-row, .run-row')]
            .filter(r => new Set([...r.cells].map(c => Math.round(c.getBoundingClientRect().bottom))).size > 1)
            .map(r => r.textContent.trim().slice(0, 40))""")
        assert stepped == []
        assert b.eval("[...document.querySelectorAll('td.actions-cell')]"
                      ".every(c => getComputedStyle(c).display === 'table-cell')")

        # A run's Status and Actions sit under its experiment's, in one table.
        assert b.eval("document.querySelectorAll('#exp-table table').length") == 0
        lefts = b.eval("""[...document.querySelectorAll('.exp-row, .run-row')].map(r => {
            const xs = [...r.cells].map(c => Math.round(c.getBoundingClientRect().left));
            return [xs[1], xs[xs.length - 1]];
        })""")
        assert b.eval("document.querySelectorAll('.run-row').length") == 3
        assert len({tuple(x) for x in lefts}) == 1, lefts

        # Run rows never widen the table, and no run ID spills out of its cell.
        assert b.eval("[...document.querySelectorAll('.run-row td:first-child')]"
                      ".every(c => c.scrollWidth <= c.clientWidth)")
        with_runs = b.eval(width_js)
        b.eval("document.querySelectorAll('#exp-tbody tr[data-runs-of]').forEach(r => r.remove())")
        assert b.eval(width_js) == with_runs
    finally:
        b.close()


def test_note_is_a_hover_description(mgr):
    """The note is no longer text in the row; hovering the name shows it large."""
    note = ("A description long enough to need several lines in the tooltip, so it stays "
            "readable instead of squeezing the experiment name and the count columns.")
    eid = _experiment(mgr, ["run_a"], "completed", name="noted_experiment", note=note)
    b = Browser(CHROME)
    try:
        b.call("Emulation.setDeviceMetricsOverride", width=1300, height=900,
               deviceScaleFactor=1, mobile=False)
        b.goto(static_url(mgr, "experiments.html"))
        b.wait_for(f"!!document.getElementById('exp-row-{eid}')")

        # The row carries the name but not the description text.
        row_text = b.eval(f"document.getElementById('exp-row-{eid}').textContent")
        assert "noted_experiment" in row_text and note not in row_text
        assert b.eval(f"!document.getElementById('exp-row-{eid}').querySelector('.exp-note')")
        assert b.eval(f"document.querySelector('#exp-row-{eid} .exp-name').dataset.note") == note

        # Hovering the name opens a large, wrapping tooltip with the whole note.
        b.eval(f"""(() => {{ const el = document.querySelector('#exp-row-{eid} .exp-name');
            el.dispatchEvent(new PointerEvent('pointerover', {{bubbles: true}})); }})()""")
        b.wait_for("document.querySelector('.exp-note-tip').hidden === false")
        tip = b.eval("""(() => { const t = document.querySelector('.exp-note-tip');
            const s = getComputedStyle(t), r = t.getBoundingClientRect();
            return [t.textContent, s.fontSize, s.whiteSpace, r.left, r.right, innerWidth]; })()""")
        assert tip[0] == note
        assert float(tip[1].removesuffix("px")) >= 14, tip
        assert tip[2] == "normal", tip
        assert tip[3] >= 0 and tip[4] <= tip[5], tip

        # Leaving the name closes it.
        b.eval(f"""(() => {{ const el = document.querySelector('#exp-row-{eid} .exp-name');
            el.dispatchEvent(new PointerEvent('pointerout', {{bubbles: true, relatedTarget: document.body}})); }})()""")
        b.wait_for("document.querySelector('.exp-note-tip').hidden === true")
    finally:
        b.close()


def test_select_several_and_manage_them(mgr):
    """Ctrl-click experiments (Shift-click for a range); a selected row's menu acts on them all."""
    tag = uid("bulk")

    def running(name):
        # One run still pending keeps it running.
        eid = uid("layout")
        ok(mgr, "POST", "/api/experiments", {"campaign": "test", "experiment_id": eid, "name": name})
        ok(mgr, "POST", "/api/jobs", {"experiment_id": eid, "run_id": "r1", "command": ["echo"]})
        return eid

    run_a = running(f"{tag} alpha")
    run_b = running(f"{tag} beta")
    done_c = _experiment(mgr, ["r1"], "completed", name=f"{tag} gamma")
    ids = [run_a, run_b, done_c]
    b = Browser(CHROME)

    def exp(eid):
        return next(e for e in ok(mgr, "GET", "/api/experiments") if e["experiment_id"] == eid)

    def search(text):
        b.eval(f"document.getElementById('exp-search').value = {json.dumps(text)}; "
               "document.getElementById('exp-search').dispatchEvent(new Event('input'))")

    def click(i, **mods):
        # On a count cell: a plain spot of the row, with no control of its own.
        b.eval(f"""[...document.querySelectorAll('#exp-tbody .exp-row')][{i}].querySelector('.count-cell')
            .dispatchEvent(new MouseEvent('click', {{ bubbles: true, cancelable: true, ...{json.dumps(mods)} }}))""")

    def menu():
        b.wait_for("!!document.querySelector('.row-menu')")
        labels = b.eval("[...document.querySelectorAll('.row-menu .mi-label')].map(e => e.textContent)")
        b.eval("document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }))")
        return labels

    try:
        b.goto(static_url(mgr, "experiments.html", campaign="test"))
        search(tag)
        b.wait_for("shownExpIds.length === 3")
        # Rows come newest first: gamma, beta, alpha.
        assert b.eval("shownExpIds") == [done_c, run_b, run_a]

        # A plain click selects nothing; Ctrl-click one, then Shift-click for the range.
        click(0)
        assert b.eval("selectedExps.size") == 0
        click(0, ctrlKey=True)
        click(2, shiftKey=True)
        assert sorted(b.eval("[...selectedExps]")) == sorted(ids)
        assert b.eval("document.querySelectorAll('#exp-tbody .exp-row.selected').length") == 3
        assert b.eval("document.getElementById('exp-selected').textContent") == "3 selected"
        # Ctrl-click again drops one.
        click(0, ctrlKey=True)
        assert sorted(b.eval("[...selectedExps]")) == sorted([run_a, run_b])

        # A selected row's ⋯ opens the selection's menu, only with verbs that apply.
        b.eval(f"document.querySelector('#exp-row-{run_a} .vi-manage').click()")
        assert menu() == ["2 experiments selected", "Pause 2", "Stop 2…", "Move to campaign…",
                          "Delete 2 experiments…", "Clear selection"]
        # An unselected row keeps its own menu.
        b.eval(f"document.querySelector('#exp-row-{done_c} .vi-manage').click()")
        assert menu()[0] == "Rename\u2026"

        b.eval(f"document.querySelector('#exp-row-{run_a} .vi-manage').click()")
        b.wait_for("!!document.querySelector('.row-menu')")
        b.eval("[...document.querySelectorAll('.row-menu-item')].find(e => e.textContent === 'Pause 2').click()")
        b.wait_for(f"(experiments.find(e => e.experiment_id === {json.dumps(run_b)}) || {{}}).status === 'paused'", timeout=10)
        assert exp(run_a)["status"] == "paused" and exp(done_c)["status"] == "completed"

        # Narrowing the search drops what it hides from the selection; Esc clears the rest.
        search(tag + " alpha")
        assert b.eval("[...selectedExps]") == [run_a]
        b.eval("document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }))")
        assert b.eval("selectedExps.size") == 0
        assert b.eval("document.getElementById('exp-selected').textContent") == ""

        # Move and Delete take the whole selection, from a right-click.
        search(tag)
        b.wait_for("shownExpIds.length === 3")
        click(0, ctrlKey=True)
        click(2, shiftKey=True)
        b.eval(f"window.mlPick = async () => {json.dumps(tag + '_moved')}")
        b.eval(f"""document.querySelector('#exp-row-{run_b} .count-cell').dispatchEvent(
            new MouseEvent('contextmenu', {{ bubbles: true, cancelable: true, clientX: 50, clientY: 50 }}))""")
        b.wait_for("!!document.querySelector('.row-menu')")
        b.eval("[...document.querySelectorAll('.row-menu-item')].find(e => e.textContent === 'Move to campaign…').click()")
        b.wait_for("shownExpIds.length === 0", timeout=10)
        assert {exp(e)["campaign"] for e in ids} == {tag + "_moved"}

        b.goto(static_url(mgr, "experiments.html", campaign=tag + "_moved"))
        b.wait_for("shownExpIds.length === 3")
        click(0, ctrlKey=True)
        click(2, shiftKey=True)
        b.eval("window.confirmed = []; window.mlConfirm = async m => (confirmed.push(m), true)")
        b.eval("bulkDelete()")
        b.wait_for("document.querySelectorAll('#exp-tbody .exp-row').length === 0", timeout=10)
        asked = b.eval("confirmed")
        assert len(asked) == 1 and asked[0].startswith("Delete 3 experiments"), asked
        assert not {e["experiment_id"] for e in ok(mgr, "GET", "/api/experiments")} & set(ids)
        assert b.eval("selectedExps.size") == 0
    finally:
        b.close()


@pytest.fixture(scope="module")
def notes_mgr(tmp_path_factory):
    """A manager whose notes cite one experiment and one of its runs."""
    root = tmp_path_factory.mktemp("experiments_notes")
    notes = root / "notes"
    _notes_git.init_repo(notes, name="dash", email="d@x")
    proc, server, _ = _start_manager(root, extra_args=("--notes", str(notes)))
    yield server, notes
    _teardown_manager(proc)


def _view_icons(b, row):
    """[label, count] for a row's view icons; count is None where the icon has none."""
    return b.eval(f"""[...document.querySelector({json.dumps(row)}).querySelectorAll('.view-icons .vi:not(.vi-manage)')].map(x =>
        [x.getAttribute('aria-label').replace(/^\\d+ /, ''), x.dataset.count ?? null])""")


def _view_hrefs(b, row):
    return b.eval(f"[...document.querySelector({json.dumps(row)}).querySelectorAll('.view-icons a')].map(a => a.getAttribute('href'))")


def _menu_items(b):
    """[label, count] for the open menu; count is None where the entry has none."""
    return b.eval("""[...document.querySelectorAll('.row-menu-item')].map(x => {
        const count = x.querySelector('.mi-count');
        return [x.querySelector('.mi-label').textContent, count ? count.textContent : null];
    })""")


def test_menus_and_citation_counts(notes_mgr):
    mgr, notes = notes_mgr
    # Run IDs are words the notes index can recognise: at least three characters.
    # One agent session submitted eid.
    trace = uid("trace")
    ok(mgr, "POST", "/api/capture/sessions", {"session": {
        "session_id": trace, "agent": "claude_code", "title": "t", "state": "active"},
        "events": [{"seq": 1, "ts": 1.0, "kind": "user", "text": "go"}]})
    eid = _experiment(mgr, ["run_a", "run_b"], "completed", name="cited_one", capture_session=trace)
    other = _experiment(mgr, ["run_a"], "completed", name="uncited_one")
    # run_b is unique to eid; run_a is shared with `other`, so the note naming
    # eid is what attributes it.
    (notes / "a.md").write_text(f"{eid} improved run_b\nrun_a too\n")
    b = Browser(CHROME)
    try:
        b.call("Emulation.setDeviceMetricsOverride", width=1300, height=900,
               deviceScaleFactor=1, mobile=False)
        b.goto(static_url(mgr, "experiments.html", campaign="*"))
        b.wait_for(f"!!document.getElementById('exp-row-{eid}')")

        # Counts live in the menus, not in the row.
        assert b.eval("document.querySelectorAll('.doc-count').length") == 0

        # View holds the pages with what each leads to, the experiment (and
        # campaign) carried along: two finished runs, two logs, no artifacts.
        b.wait_for("MLViews.state.traceCounts !== null")

        # The Refs column holds the notes badge over the traces badge: the icon
        # and count of the sessions that submitted the experiment, linking to them.
        b.wait_for(f"!!document.querySelector('#exp-row-{eid} .refs-cell .trace-ref')")
        chip = b.eval(f"""(() => {{ const a = document.querySelector('#exp-row-{eid} .refs-cell a.trace-ref');
            return [a.textContent, a.getAttribute('href'), !!a.querySelector('svg')]; }})()""")
        assert chip[0] == "1" and chip[2], chip
        assert f"traces.html?experiment={eid}" in chip[1], chip
        # Both badges always show; a zero is red and links nowhere.
        zero = b.eval(f"""(() => {{ const t = document.querySelector('#exp-row-{other} .refs-cell .trace-ref');
            return [t.tagName, t.textContent, t.classList.contains('zero')]; }})()""")
        assert zero == ["SPAN", "0", True], zero
        headers = b.eval("[...document.querySelectorAll('#exp-table th')].map(th => th.textContent)")
        assert "Refs" in headers and "Notes" not in headers and "Traces" not in headers, headers
        # Each page is an icon button on the row, less Notes and Traces, which the
        # Refs badges link to already.  Hovering one shows its count and name.
        assert _view_icons(b, f"#exp-row-{eid}") == [["Results", "2"], ["Logs", "2"], ["Artifacts", "0"],
                                                      ["Code", None], ["Export", "2"]]
        b.eval(f"""document.querySelector('#exp-row-{eid} .vi[data-page=results]')
            .dispatchEvent(new PointerEvent('pointerover', {{ bubbles: true }}))""")
        tip = b.eval("(() => { const t = document.querySelector('.ml-hover-tip:not([hidden])'); return t && t.textContent; })()")
        assert tip == "2 Results", tip
        # The Refs badges say the same of theirs.
        b.eval(f"""document.querySelector('#exp-row-{eid} .refs-cell .trace-ref')
            .dispatchEvent(new PointerEvent('pointerover', {{ bubbles: true }}))""")
        tip = b.eval("(() => { const t = document.querySelector('.ml-hover-tip:not([hidden])'); return t && t.textContent; })()")
        assert tip == "1 Traces", tip
        hrefs = _view_hrefs(b, f"#exp-row-{eid}")
        assert any("results.html?experiment=" + eid in h for h in hrefs), hrefs
        assert any("logs.html?experiment=" + eid in h for h in hrefs), hrefs
        assert any("files.html?experiment=" + eid in h for h in hrefs), hrefs
        assert any("export.html?experiment=" + eid in h for h in hrefs), hrefs

        # Manage is the last icon (⋯); it holds the verbs, Delete behind a divider.
        assert b.eval(f"document.querySelector('#exp-row-{eid} .view-icons').lastElementChild.classList.contains('vi-manage')")
        b.eval(f"document.querySelector('#exp-row-{eid} .btn-manage').click()")
        b.wait_for("!!document.querySelector('.row-menu')")
        assert _menu_items(b) == [["Rename\u2026", None], ["Edit description\u2026", None],
                                  ["Move to campaign\u2026", None], ["Delete\u2026", None]]
        assert b.eval("document.querySelectorAll('.row-menu hr').length") == 1

        assert _view_icons(b, f"#exp-row-{other}") == [["Results", "1"], ["Logs", "1"], ["Artifacts", "0"],
                                                        ["Code", None], ["Export", "1"]]

        # Runs get the same icons, less Export, and their own Manage menu.
        b.eval(f"toggleExpand({json.dumps(eid)})")
        b.wait_for(f"(jobsCache[{json.dumps(eid)}] || []).length === 2")
        b.wait_for(f"runRowsOf({json.dumps(eid)}).some(r => r.classList.contains('run-row'))")
        run_row = f"#exp-tbody tr.run-row[data-runs-of={eid}]"
        # In the experiment's order, so each icon sits under its experiment's.
        assert _view_icons(b, run_row) == [["Results", None], ["Logs", None], ["Artifacts", None], ["Code", None]]
        run_hrefs = _view_hrefs(b, run_row)
        # Results goes to the run's experiment; the other pages carry the run.
        results_hrefs = [h for h in run_hrefs if h.startswith("results.html")]
        assert len(results_hrefs) == 1 and "run=" not in results_hrefs[0], run_hrefs
        assert f"experiment={eid}" in results_hrefs[0], run_hrefs
        assert all("run=" in h for h in run_hrefs
                   if not h.startswith(("results.html", "notes.html", "traces.html"))), run_hrefs
        # The run's Refs badge counts and links its own citations.
        run_note = b.eval(f"""(() => {{ const a = document.querySelector('{run_row} .refs-cell a.note-ref');
            return a && [a.textContent, a.getAttribute('href')]; }})()""")
        assert run_note and run_note[0] == "1" and "notes.html?mentions=run_a" in run_note[1], run_note
        b.eval(f"document.querySelector('#exp-tbody tr[data-runs-of={eid}] .btn-manage').click()")
        b.wait_for("!!document.querySelector('.row-menu')")
        assert _menu_items(b) == [["Rename\u2026", None], ["Move to experiment\u2026", None],
                                  ["Delete\u2026", None]]
    finally:
        b.close()


def test_note_trace_links_are_checked(notes_mgr):
    """A note's mlsweep:trace/ links open the trace; a short id works, a missing one shows ⚠."""
    mgr, notes = notes_mgr
    trace = "7e57ab1e-" + uid("t").replace("_", "-")[-12:]
    ok(mgr, "POST", "/api/capture/sessions", {"session": {
        "session_id": trace, "agent": "pi", "title": "Warmup idea", "state": "active"},
        "events": [{"seq": 1, "ts": 1.0, "kind": "user", "text": "try warmup"}]})
    (notes / "traces.md").write_text(
        f"[full](mlsweep:trace/{trace}) [short](mlsweep:trace/{trace[:8]}) "
        "[gone](mlsweep:trace/00000000-dead-beef-0000-000000000000) "
        f"[event](mlsweep:trace/{trace[:8]}?kind=user#E1) [no event](mlsweep:trace/{trace}#E9)\n")
    b = Browser(CHROME)
    try:
        b.goto(static_url(mgr, "notes.html", path="traces.md"))
        b.wait_for("[...document.querySelectorAll('a.trace-ev')].length === 5 && "
                   "[...document.querySelectorAll('a.trace-ev')].every(a => "
                   "a.classList.contains('trace-ok') || a.classList.contains('trace-bad'))")
        links = b.eval("""[...document.querySelectorAll('a.trace-ev')].map(a =>
            [a.textContent, a.classList.contains('trace-ok'), a.getAttribute('href'), a.title])""")
        full, short, gone, event, no_event = links
        assert full[1] and f"session={trace}" in full[2] and "Warmup idea" in full[3], full
        # The short id opens the full one.
        assert short[1] and short[2] == full[2], short
        assert not gone[1] and gone[0].endswith("⚠") and "no such trace" in gone[3], gone
        # A link to one event opens the trace there, filtered as it says, and
        # names the event; an event the trace lacks shows ⚠.
        assert event[1] and f"session={trace}" in event[2], event
        assert "kind=user" in event[2] and "event=1" in event[2], event
        assert "user event 1" in event[3] and "try warmup" in event[3], event
        assert not no_event[1] and "no event 9" in no_event[3], no_event
        # Following it lands on that event with the inspector open.
        b.goto(static_url(mgr, "traces.html", session=trace, kind="user", event="1"))
        b.wait_for("document.getElementById('inspector').classList.contains('open')")
        assert b.eval("document.querySelector('#ledger tbody tr.selected').dataset.seq") == "1"
        assert b.eval("document.querySelector('#kind-chips button.active').dataset.kind") == "user"
        link = b.eval("eventNoteLink(eventsBySeq.get(1))")
        assert link == f"[“try warmup”](mlsweep:trace/{trace}#E1)", link
    finally:
        b.close()
