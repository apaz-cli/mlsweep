"""``mlsweep-trace`` blocks: part of a session trace, shown live in a note.

The spec is parsed without a manager (the lint uses that).  The block itself is
built by a real manager from an uploaded trace, and drawn by the Notes tab; the
Traces tab writes the block for a picked event or range.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from browser import Browser, find_chromium
from campaign_helpers import call, ok, shared_manager, static_url, uid

from mlsweep import _notes_lint, _notes_trace
from mlsweep._notes_blocks import SpecError

# A prompt, thinking, a reply, an mlsweep call, a failing read, a second
# prompt and a long call whose result comes much later.
EVENTS = [
    {"seq": 1, "ts": 1700000000.0, "kind": "user", "text": "Sweep the learning rate"},
    {"seq": 2, "ts": 1700000001.0, "kind": "thinking", "text": "Three rates should do."},
    {"seq": 3, "ts": 1700000001.0, "kind": "assistant", "text": "I'll validate the sweep first."},
    {"seq": 4, "ts": 1700000002.0, "kind": "tool", "name": "bash", "tool_id": "c1",
     "text": "mlsweep run sweeps/lr.py --validate"},
    {"seq": 5, "ts": 1700000003.0, "kind": "tool_result", "name": "bash", "tool_id": "c1", "ok": True,
     "duration_ms": 1500},
    {"seq": 6, "ts": 1700000004.0, "kind": "tool", "name": "read", "tool_id": "c2", "text": "path=sweeps/lr.py"},
    {"seq": 7, "ts": 1700000004.5, "kind": "tool_result", "name": "read", "tool_id": "c2", "ok": False},
    {"seq": 8, "ts": 1700000005.0, "kind": "thinking", "text": ""},
    {"seq": 9, "ts": 1700000006.0, "kind": "user", "text": "Now submit it"},
    {"seq": 10, "ts": 1700000007.0, "kind": "tool", "name": "bash", "tool_id": "c3", "text": "sleep 60"},
    {"seq": 11, "ts": 1700000008.0, "kind": "assistant", "text": "Waiting."},
    {"seq": 12, "ts": 1700000067.0, "kind": "tool_result", "name": "bash", "tool_id": "c3", "ok": True,
     "duration_ms": 60000},
]


# ── the spec, without a manager ───────────────────────────────────────────────


def test_spec_forms() -> None:
    spec, warnings = _notes_trace.trace_block_spec("trace: 9f6c0e22\nevents: E410-E415\nkind: user, assistant\n")
    assert spec == {"trace": "9f6c0e22", "start": 410, "end": 415, "kinds": ["user", "assistant"], "title": ""}
    assert warnings == []
    assert _notes_trace.trace_block_spec("trace: 9f6c0e22\nevent: 412")[0]["start"] == 412
    assert _notes_trace.parse_events("E7 – E9") == (7, 9)
    # A link copied from the Traces tab works as it is, its event and kind included.
    spec, _ = _notes_trace.trace_block_spec("trace: mlsweep:trace/9f6c0e22?kind=tools#E412")
    assert (spec["start"], spec["end"], spec["kinds"]) == (412, 412, ["tools"])
    # An id that reads as a number stays the id.
    assert _notes_trace.trace_block_spec("trace: 1234e567\nevents: E1")[0]["trace"] == "1234e567"
    assert _notes_trace.trace_block_spec(json.dumps({"trace": "9f6c0e22", "events": "E3"}))[0]["start"] == 3


@pytest.mark.parametrize("body,error", [
    ("events: E1", "`trace` is required"),
    ("trace: 9f6c0e22", "`events` is required"),
    ("trace: 9f6c0e22\nevents: lots", "names no events"),
    ("trace: 9f6c0e22\nevents: E9-E3", "ends before it starts"),
    ("trace: 9f6c0e22\nevents: E1\nkind: chatter", "not a kind"),
    ("trace: 9f6c0e22#E4\nevents: E1", "already names an event"),
    ("trace: 9f6c0e22\nevents: E1\nevent: E2", "not both"),
])
def test_spec_errors(body: str, error: str) -> None:
    with pytest.raises(SpecError, match=error):
        _notes_trace.trace_block_spec(body)


def test_long_ranges_are_cut_and_refs_name_both_ends() -> None:
    _, warnings = _notes_trace.trace_block_spec("trace: 9f6c0e22\nevents: E1-E1000\ncolour: red")
    assert any("unknown key `colour`" in w for w in warnings)
    assert any("stops at E200" in w for w in warnings)
    assert _notes_trace.trace_block_refs("trace: 9f6c0e22\nevents: E1-E1000") == \
        ["trace/9f6c0e22#E1", "trace/9f6c0e22#E200"]
    assert _notes_trace.trace_block_refs("trace: 9f6c0e22\nevents: E5") == ["trace/9f6c0e22#E5"]


def test_lint_checks_trace_blocks(tmp_path: Path) -> None:
    good = "01a2047e-e683-706c-8e4d-58c9e737378e"
    text = (f"```mlsweep-trace\ntrace: {good}\nevents: E1-E99\n```\n\n"
            "```mlsweep-trace\nevents: E1\n```\n")
    evidence = {
        f"trace/{good}#E1": {"ok": True},
        f"trace/{good}#E99": {"ok": False, "error": "trace 01a2047e has no event 99"},
    }
    findings: list[_notes_lint.Finding] = []
    assert _notes_lint._check_blocks("a.md", text, None, None, evidence, findings) == 2
    messages = [f.message for f in findings]
    assert any("has no event 99" in m for m in messages)
    assert any("`trace` is required" in m for m in messages)

    from mlsweep import _notes, _notes_git
    root = tmp_path / "notes"
    _notes_git.init_repo(root, name="t", email="t@x")
    (root / "a.md").write_text(text)
    refs = _notes_lint.evidence_refs(_notes.build_index(root), root)
    assert f"trace/{good}#E1" in refs and f"trace/{good}#E99" in refs


# ── built by a manager ────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def mgr(tmp_path_factory):  # type: ignore[no-untyped-def]
    yield from shared_manager(tmp_path_factory, "notes_trace")


@pytest.fixture(scope="module")
def sid(mgr) -> str:  # type: ignore[no-untyped-def]
    sid = uid("sess")
    ok(mgr, "POST", "/api/capture/sessions", {"session": {
        "session_id": sid, "agent": "claude_code", "title": "lr sweep", "cwd": "/x",
        "state": "active", "model": "m"}, "events": EVENTS})
    return sid


def _block(mgr, spec: str):  # type: ignore[no-untyped-def]
    return call(mgr, "POST", "/api/notes/block", {"kind": "trace", "spec": spec})


def test_a_range_shows_the_ledger_rows(mgr, sid) -> None:  # type: ignore[no-untyped-def]
    status, data = _block(mgr, f"trace: {sid}\nevents: E2-E8")
    assert status == 200, data
    rows = [(r["seq"], r["label"], r.get("ok")) for r in data["rows"]]
    # Results fold into their calls, and redacted thinking (E8) is left out.
    assert rows == [(2, "thinking", None), (3, "assistant", None), (4, "mlsweep", True), (6, "read", False)]
    assert data["rows"][2]["duration_ms"] == 1500 and data["rows"][2]["mlsweep"]
    assert data["title"] == "lr sweep · E2–E8" and data["session_id"] == sid
    assert data["ref"] == f"trace/{sid}#E2"


def test_a_call_carries_a_result_from_after_the_range(mgr, sid) -> None:  # type: ignore[no-untyped-def]
    status, data = _block(mgr, f"trace: {sid[:12]}\nevents: E10\ntitle: The long wait")
    assert status == 200, data
    (row,) = data["rows"]
    assert (row["seq"], row["text"], row["ok"], row["duration_ms"]) == (10, "sleep 60", True, 60000)
    assert data["title"] == "The long wait"


def test_kinds_filter_and_count_the_rest(mgr, sid) -> None:  # type: ignore[no-untyped-def]
    _, data = _block(mgr, f"trace: {sid}\nevents: E1-E12\nkind: user")
    assert [r["seq"] for r in data["rows"]] == [1, 9] and data["hidden"] == 6
    _, data = _block(mgr, f"trace: mlsweep:trace/{sid}?kind=mlsweep#E4")
    assert [r["seq"] for r in data["rows"]] == [4] and data["ref"] == f"trace/{sid}?kind=mlsweep#E4"


def test_missing_traces_and_events(mgr, sid) -> None:  # type: ignore[no-untyped-def]
    status, data = _block(mgr, "trace: nosuch-trace-0001\nevents: E1")
    assert status == 400 and "no such trace" in data["error"]
    status, data = _block(mgr, f"trace: {sid}\nevents: E50-E60")
    assert status == 400 and "has no event 50 through 60" in data["error"]
    status, data = _block(mgr, f"trace: {sid}\nevents: E11-E20")
    assert status == 200 and any("ends at E12" in w for w in data["warnings"])


def test_lint_resolves_a_blocks_events(mgr, sid) -> None:  # type: ignore[no-untyped-def]
    refs = _notes_trace.trace_block_refs(f"trace: {sid}\nevents: E3-E40")
    _, body = call(mgr, "POST", "/api/notes/evidence", {"refs": refs})
    got = body["results"]
    assert got[refs[0]]["ok"] and not got[refs[1]]["ok"] and "no event 40" in got[refs[1]]["error"]


# ── in the browser ────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def page():  # type: ignore[no-untyped-def]
    chrome = find_chromium()
    if chrome is None:
        pytest.skip("no Chromium")
    b = Browser(chrome)
    yield b
    b.close()


def test_a_note_draws_the_block(mgr, sid, page) -> None:  # type: ignore[no-untyped-def]
    notes = Path(mgr.mlsweep_dir) / "notes"
    (notes / "trace-block.md").write_text(
        f"# Why\n\n```mlsweep-trace\ntrace: {sid}\nevents: E3-E7\ncaption: How it began\n```\n")
    page.goto(static_url(mgr, "notes.html", path="trace-block.md"))
    page.wait_for("document.querySelectorAll('.nb-tev').length === 3")
    got = page.eval("""(() => {
      const rows = [...document.querySelectorAll('.nb-tev')];
      return {
        seqs: rows.map(r => r.querySelector('.nb-tev-seq').textContent),
        tags: rows.map(r => r.querySelector('.nb-tev-tag').textContent),
        status: rows.map(r => r.querySelector('.nb-tev-status')?.textContent || ''),
        href: rows[1].querySelector('.nb-tev-seq').getAttribute('href'),
        open: document.querySelector('.nb-trace .nb-open').getAttribute('href'),
        caption: document.querySelector('figcaption').textContent,
      };
    })()""")
    assert got["seqs"] == ["E3", "E4", "E6"] and got["tags"] == ["assistant", "mlsweep", "read"]
    assert got["status"] == ["", "✓ 1.5 s", "✗"]
    assert f"session={sid}" in got["href"] and "event=4" in got["href"]
    assert "event=3" in got["open"]
    assert got["caption"] == "Figure 1. How it began"


def test_the_traces_tab_copies_a_block_for_a_range(mgr, sid, page) -> None:  # type: ignore[no-untyped-def]
    page.goto(static_url(mgr, "traces.html", session=sid))
    page.wait_for("document.querySelectorAll('#ledger tbody tr').length > 0")
    got = page.eval("""(() => {
      const row = seq => document.querySelector(`#ledger tr[data-seq="${seq}"]`);
      row(3).click();
      const one = embedBlock(...rangeBounds());
      row(6).dispatchEvent(new MouseEvent('click', { bubbles: true, shiftKey: true }));
      return {
        one, range: embedBlock(...rangeBounds()),
        marked: [...document.querySelectorAll('#ledger tr.in-range')].map(r => r.dataset.seq),
        button: document.getElementById('inspector-embed').textContent,
      };
    })()""")
    assert got["one"] == f"```mlsweep-trace\ntrace: {sid}\nevents: E3\n```\n"
    assert got["range"] == f"```mlsweep-trace\ntrace: {sid}\nevents: E3-E6\n```\n"
    assert got["marked"] == ["3", "4", "6"]
    assert got["button"] == "Copy as embed (E3–E6)"
