"""``mlsweep-trace`` blocks: part of a session trace, shown in a note.

```mlsweep-trace
trace: 9f6c0e22
events: E410-E415
kind: user, assistant
```

``trace`` names the trace by its id or a unique prefix of one, and also takes
a trace link as the Traces tab copies it (``mlsweep:trace/<id>#E412``).
``events`` is one event (``E412``) or a range (``E410-E415``); a link's
``#E412`` counts as one.  ``kind`` keeps only some kinds of event, with the
names the Traces tab's kind buttons use.  ``title`` and ``caption`` work as in
the other blocks.

The block is drawn live from the manager's captures and nothing from the trace
is copied into the note.  The rows are the Traces tab's: a tool call carries
its result, wherever in the trace the result is.

Parsing is pure (``trace_block_spec``), so ``mlsweep notes lint`` checks a
block without a manager and, with one, resolves its two ends like trace links
(``trace_block_refs``).
"""

from __future__ import annotations

import re
from typing import Any

from aiosqlite import Connection

from mlsweep._manager_db import (
    find_capture_session,
    get_capture_events,
    get_capture_tool_results,
)
from mlsweep._notes_blocks import SpecError, parse_spec
from mlsweep._trace_view import TRACE_LINK_KINDS, Ledger, parse_trace_ref, trace_ref

TRACE_KEYS = {"trace", "events", "event", "kind", "title", "caption"}
MAX_TRACE_EVENTS = 200          # events one block shows; a longer range shows its start
MAX_ROW_CHARS = 20_000          # of one event's text
_EVENTS_RE = re.compile(r"E?(\d{1,12})(?:\s*[-–]\s*E?(\d{1,12}))?", re.IGNORECASE)


def _spec_strings(raw: str | dict[str, Any]) -> dict[str, str]:
    """The block's keys and their values as written.

    ``parse_spec`` would turn ``1234e567`` into a number, and a trace id can
    look like that, so values are kept as text.
    """
    spec = parse_spec(raw, coerce=False) if isinstance(raw, str) else raw
    return {str(k).strip().lower().replace("-", "_"): str(v) for k, v in spec.items() if v is not None}


def parse_events(text: str) -> tuple[int, int]:
    """``E412`` -> (412, 412); ``E410-E415`` -> (410, 415)."""
    m = _EVENTS_RE.fullmatch(text.strip())
    if m is None:
        raise SpecError(f"`events: {text}` names no events; write one event (E412) or a range (E410-E415)")
    start = int(m.group(1))
    end = int(m.group(2)) if m.group(2) else start
    if end < start:
        raise SpecError(f"`events: {text}` ends before it starts")
    return start, end


def trace_block_spec(raw: str | dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """``{trace, start, end, kinds, title}`` for a block, and warnings.  Pure, for lint.
    ``end`` is where the block stops: at most ``MAX_TRACE_EVENTS`` after ``start``."""
    spec = _spec_strings(raw)
    warnings = [f"unknown key `{k}` (a trace block takes {', '.join(sorted(TRACE_KEYS))})"
                for k in sorted(set(spec) - TRACE_KEYS)]
    target = spec.get("trace", "").strip()
    if not target:
        raise SpecError("`trace` is required: the trace's id, or a link to it from the Traces tab")
    try:
        session_id, link_kind, link_seq = parse_trace_ref(target)
    except ValueError as exc:
        raise SpecError(f"trace: {exc}") from None
    if "events" in spec and "event" in spec:
        raise SpecError("write `events` or `event`, not both")
    events = spec.get("events", spec.get("event", "")).strip()
    if events and link_seq is not None:
        raise SpecError("the trace link already names an event; drop its #E or the `events` line")
    if events:
        start, end = parse_events(events)
    elif link_seq is not None:
        start = end = link_seq
    else:
        raise SpecError("`events` is required: one event (E412) or a range (E410-E415)")
    if end - start + 1 > MAX_TRACE_EVENTS:
        end = start + MAX_TRACE_EVENTS - 1
        warnings.append(f"a trace block shows at most {MAX_TRACE_EVENTS} events, "
                        f"so this one stops at E{end}")
    kinds: list[str] = []
    for part in re.split(r"[,\s]+", spec.get("kind", "").strip()):
        if not part:
            continue
        if part not in TRACE_LINK_KINDS:
            raise SpecError(f"kind: `{part}` is not a kind; use {', '.join(TRACE_LINK_KINDS)}")
        if part not in kinds:
            kinds.append(part)
    if not kinds and link_kind:
        kinds = [link_kind]
    return ({"trace": session_id, "start": start, "end": end, "kinds": kinds,
             "title": spec.get("title", "").strip()}, warnings)


def trace_block_refs(raw: str | dict[str, Any]) -> list[str]:
    """The trace references a block depends on: its first and last event.
    Raises :class:`SpecError` like ``trace_block_spec``."""
    spec, _ = trace_block_spec(raw)
    start, end = spec["start"], spec["end"]
    first = trace_ref(spec["trace"], start).removeprefix("mlsweep:")
    return [first] if end == start else [first, trace_ref(spec["trace"], end).removeprefix("mlsweep:")]


def _row_kind_matches(row: dict[str, Any], kinds: list[str]) -> bool:
    """Whether a ledger row shows under any of the kind buttons *kinds*."""
    if not kinds:
        return True
    for kind in kinds:
        if kind == "mlsweep" and row.get("mlsweep"):
            return True
        if kind == "tools" and row["kind"] in ("tool", "tool_result"):
            return True
        if kind == row["kind"]:
            return True
    return False


async def build_trace_block(db: Connection, raw: str | dict[str, Any]) -> dict[str, Any]:
    """The rows a ``mlsweep-trace`` block shows."""
    spec, warnings = trace_block_spec(raw)
    session, error = await find_capture_session(db, spec["trace"])
    if session is None:
        raise SpecError(f"trace {spec['trace']}: {error or 'no such trace'}")
    session_id = str(session["session_id"])
    start, end = spec["start"], spec["end"]
    events = [e for e in await get_capture_events(db, session_id, from_seq=start, limit=end - start + 1)
              if int(e.get("seq", -1)) <= end]
    if not events:
        raise SpecError(f"trace {session_id[:8]} has no event {start}"
                        + (f" through {end}" if end != start else ""))
    last = int(events[-1]["seq"])
    if last < end:
        warnings.append(f"trace {session_id[:8]} ends at E{last}")
    # A call's result can come after the range; the row shows how it ended all the same.
    seen = {e.get("tool_id") for e in events if e.get("kind") == "tool_result"}
    waiting = [str(e["tool_id"]) for e in events
               if e.get("kind") == "tool" and e.get("tool_id") and e.get("tool_id") not in seen]
    later = await get_capture_tool_results(db, session_id, waiting, after_seq=end)
    ledger = Ledger()
    ledger.add(events + later)
    rows = [r for r in ledger.rows if int(r.get("seq") or 0) <= end]
    shown = [r for r in rows if _row_kind_matches(r, spec["kinds"])]
    for row in shown:
        text = row["text"]
        if len(text) > MAX_ROW_CHARS:
            row["text"] = text[:MAX_ROW_CHARS]
            row["truncated"] = len(text)
    if rows and not shown:
        warnings.append(f"none of these events is {' or '.join(spec['kinds'])}")
    span = f"E{start}" if end == start else f"E{start}–E{end}"
    name = str(session.get("title") or "").strip() or f"{session.get('agent') or 'agent'} trace {session_id[:8]}"
    return {
        "spec": spec, "warnings": warnings, "rows": shown, "hidden": len(rows) - len(shown),
        "session_id": session_id, "agent": session.get("agent"), "trace_title": session.get("title") or "",
        "start": start, "end": end,
        "ref": trace_ref(session_id, start, spec["kinds"][0] if len(spec["kinds"]) == 1 else "")
               .removeprefix("mlsweep:"),
        "title": spec["title"] or f"{name} · {span}",
    }
