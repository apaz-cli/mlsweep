"""Keeping workers on this manager's worker code.

A worker runs other code than the manager's when its fingerprint differs from
the worker modules on disk here (see ``worker_outdated``).  It is updated in
one of two ways:

* **switch**: a worker whose hello says ``can_switch`` gets MsgUpgrade with the
  manager's bundle and changes its code in place.  Its runs keep going (see
  ``worker._switch_thread``).  It takes no new runs for the second or so the
  switch takes.
* **restart**: an older worker cannot switch.  It is shut down and launched
  again, which puts the new code on its host.  Its runs would have to be
  requeued, so by default it first drains: it takes no new runs, and restarts
  once the ones it has are done.  ``now`` restarts it at once instead.

With automatic updates on (the default), ``fleet_loop`` does this by itself
once the worker code on disk has stayed the same for ``_SETTLE`` seconds, so a
file being edited is not shipped half written.  It switches every worker that
can switch, ``_PARALLEL`` at a time, and restarts older workers only while
they are idle, so it never stops a run and never drains a busy worker.
"""

import asyncio
import base64
import os
import time
import traceback

import aiosqlite

from mlsweep import _worker_bundle
from mlsweep._manager_db import get_worker
from mlsweep._manager_state import ManagerState, WorkerConn
from mlsweep._manager_workers import (
    _send,
    declare_worker_dead,
    update_worker,
    worker_outdated,
)
from mlsweep._shared import _CYAN, _RED, _RESET, MsgUpgrade, code_fingerprint

_TICK = 2.0
# Seconds the worker code on disk stays unchanged before an automatic update.
_SETTLE = float(os.environ.get("MLSWEEP_UPDATE_SETTLE", "10"))
_PARALLEL = 8           # switches under way at once
# A switch is given up (the worker goes on with its old code) at the deadline
# the worker names when it says "switching" (see MsgUpgradeStatus), or this long
# after it began when it named none: staging takes at most 2 minutes.
_UPDATE_TIMEOUT = 300.0
# A failed automatic update is tried again after this long: the cause may have
# passed (a manager restart in the middle of it), and a retry stops no run.
_RETRY_AFTER = 600.0


_upgrades: dict[str, MsgUpgrade] = {}  # the MsgUpgrade of the latest bundle, by bundle id


class UpdateRefused(ValueError):
    """The update cannot be done; the message says why."""


async def start_switch(state: ManagerState, wc: WorkerConn, target: str | None = None) -> None:
    """Send *wc* the manager's worker code to switch to in place."""
    target = target or code_fingerprint()
    if wc.host == "localhost":
        # It runs this manager's interpreter: restarting its own command reads the code on disk.
        msg = MsgUpgrade()
    else:
        bundle = await asyncio.to_thread(_worker_bundle.build)
        msg = _upgrades.get(bundle.id) or MsgUpgrade(bundle=bundle.id, data=base64.b64encode(bundle.data).decode())
        _upgrades.clear()
        _upgrades[bundle.id] = msg  # the next workers switched to it get the same, encoded once
    async with state.lock:
        if wc.status != "connected" or wc.updating or state.workers.get(wc.worker_id) is not wc:
            return
        wc.update, wc.update_since, wc.update_target, wc.update_error = "staging", time.monotonic(), target, ""
        wc.update_deadline = 0.0
        _send(wc, msg)
    print(f"  {_CYAN}UPDATE{_RESET} {wc.host}: switching to {msg.bundle or 'the code on disk'}", flush=True)


async def restart_worker(db: aiosqlite.Connection, state: ManagerState, worker_id: str) -> None:
    """Shut *worker_id* down (requeueing its runs without spending retries) and launch it
    again, which installs the manager's worker code.  Raises UpdateRefused, after
    which the worker is not marked restarting (it takes runs again)."""
    try:
        await _restart_worker(db, state, worker_id)
    except UpdateRefused:
        async with state.lock:
            wc = state.workers.get(worker_id)
            if wc is not None and wc.update == "restarting":
                wc.update, wc.update_since = "", 0.0
        raise


async def _restart_worker(db: aiosqlite.Connection, state: ManagerState, worker_id: str) -> None:
    record = await get_worker(db, worker_id)
    if record is None:
        raise UpdateRefused(f"no worker {worker_id}")
    if record.status == "disconnected":
        raise UpdateRefused(f"worker {worker_id} is disconnected; connect it again instead")
    async with state.lock:
        wc = state.workers.get(worker_id)
        if worker_id in state.launching:
            raise UpdateRefused(f"worker {worker_id} is already launching")
        live = wc is not None and wc.status != "dead"
        if wc is not None:
            wc.update, wc.update_since = "restarting", time.monotonic()
    if live:
        await declare_worker_dead(db, state, worker_id, "", shutdown=True)
    async with state.lock:
        if not state.reserve_worker_id(worker_id):
            # Another launch of it is under way, and it brings the new code too.
            raise UpdateRefused(f"worker {worker_id} is already launching")
    # Before the task starts, so the page shows the update right away.
    await state.db_writer.update_worker_status(worker_id, "updating")
    asyncio.create_task(update_worker(db, state, worker_id))


async def request_update(db: aiosqlite.Connection, state: ManagerState, worker_id: str, *,
                         now: bool = False) -> str:
    """Update *worker_id* as the module docstring says.  Returns what it does:
    ``switching``, ``draining``, ``restarting`` or ``current``.  Raises UpdateRefused."""
    record = await get_worker(db, worker_id)
    if record is None:
        raise UpdateRefused(f"no worker {worker_id}")
    async with state.lock:
        wc = state.workers.get(worker_id)
        live = wc is not None and wc.status == "connected"
        if wc is not None:
            wc.update_error = ""
        if live and wc is not None and wc.switch_under_way:
            return "switching"
        busy = live and wc is not None and bool(state.runs_on(worker_id))
    if live and wc is not None and wc.can_switch:
        await start_switch(state, wc)
        return "switching"
    if live and wc is not None and busy and not now:
        async with state.lock:
            wc.update, wc.update_since = "draining", time.monotonic()
        print(f"  {_CYAN}UPDATE{_RESET} {wc.host}: too old to switch in place; "
              "restarting it once its runs are done", flush=True)
        state.request_schedule()
        return "draining"
    await restart_worker(db, state, worker_id)
    return "restarting"


async def update_all(db: aiosqlite.Connection, state: ManagerState, *, now: bool = False) -> dict[str, str]:
    """``request_update`` for every live worker that runs other code than the manager's."""
    on_disk = await asyncio.to_thread(code_fingerprint)
    async with state.lock:
        ids = [w.worker_id for w in state.workers.values()
               if w.status == "connected" and worker_outdated(state, w.worker_id, on_disk)]
    out: dict[str, str] = {}
    for wid in ids:
        try:
            out[wid] = await request_update(db, state, wid, now=now)
        except UpdateRefused as e:
            out[wid] = f"refused: {e}"
    return out


async def _tick(db: aiosqlite.Connection, state: ManagerState, on_disk: str, settled: bool) -> None:
    restart: list[str] = []
    switch: list[WorkerConn] = []
    async with state.lock:
        now = time.monotonic()
        for wc in state.workers.values():
            if wc.switch_under_way and now > (wc.update_deadline or wc.update_since + _UPDATE_TIMEOUT):
                wc.update_failed(f"the switch did not finish in {now - wc.update_since:.0f}s")
                state.request_schedule()
            elif wc.update == "draining":
                if wc.status != "connected":
                    wc.update = ""  # it went away; a relaunch brings the new code anyway
                elif not state.runs_on(wc.worker_id):
                    wc.update, wc.update_since = "restarting", now
                    restart.append(wc.worker_id)
        if state.auto_update and settled:
            active = sum(w.switch_under_way for w in state.workers.values())
            for wc in state.workers.values():
                if wc.status != "connected" or wc.update or wc.code == on_disk:
                    continue
                if (wc.update_error and wc.update_target == on_disk
                        and now - wc.update_failed_at < _RETRY_AFTER):
                    continue  # it failed for this code lately; a manual update tries at once
                if wc.can_switch:
                    if active < _PARALLEL:
                        switch.append(wc)
                        active += 1
                elif not state.runs_on(wc.worker_id):
                    # Too old to switch, but idle: a restart costs nothing.
                    wc.update, wc.update_since, wc.update_target = "restarting", now, on_disk
                    restart.append(wc.worker_id)
    for wc in switch:
        await start_switch(state, wc, on_disk)
    for wid in restart:
        print(f"  {_CYAN}UPDATE{_RESET} {wid}: restarting it with the new code", flush=True)
        try:
            await restart_worker(db, state, wid)
        except UpdateRefused as e:
            print(f"  {_RED}FAIL{_RESET}  Updating {wid}: {e}", flush=True)


async def fleet_loop(db: aiosqlite.Connection, state: ManagerState, *, tick: float = _TICK,
                     settle: float = _SETTLE) -> None:
    """Carry out pending updates, and automatic ones (see the module docstring)."""
    last: str | None = None
    changed_at = time.monotonic()
    while True:
        await asyncio.sleep(tick)
        try:
            on_disk = await asyncio.to_thread(code_fingerprint)
            if on_disk != last:
                last, changed_at = on_disk, time.monotonic()
            await _tick(db, state, on_disk, settled=time.monotonic() - changed_at >= settle)
        except Exception as e:
            print(f"  {_RED}ERROR{_RESET} fleet update pass failed: {e!r}")
            traceback.print_exc()
