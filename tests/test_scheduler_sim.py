"""The real scheduling pass, run thousands of times against random worlds.

Each seed builds a random cluster (workers, GPU pools, per-GPU caps, GPU
names) and random sweeps (WORKERS, GPU_TYPE, EXCLUSIVE, priorities, caps,
multi-GPU and multi-node jobs) in a real SQLite database.  Between passes it
changes things the way the API and the workers do: runs finish, jobs arrive,
controls, priorities, pauses, pools and connections change, and jobs get
pinned.  After every pass each new dispatch is checked against the rules,
recomputed here independently of the scheduler.  At the end every rule that
could leave a job unplaceable is lifted, and every job must then run.

No processes or sockets: the workers are WorkerConns whose send queues fill
up unread.
"""

from __future__ import annotations

import asyncio
import random
from typing import Any

import aiosqlite
import pytest

from mlsweep._manager_db import (
    DbWriter,
    create_experiment,
    finish_job,
    get_experiment,
    get_job,
    init_db,
    insert_job,
    list_jobs_by_experiment,
    update_experiment_controls,
    update_experiment_status,
    update_job_priority,
    upsert_worker,
)
from mlsweep._manager_state import ManagerState, Pin, WorkerConn
from mlsweep._manager_workers import _schedule_pass_locked, enforce_controls_locked
from mlsweep._sweep import run_on_gpus

NAMES = ("NVIDIA GeForce RTX 5090", "NVIDIA GeForce RTX 4070")


class World:
    def __init__(self, db: aiosqlite.Connection, state: ManagerState, rng: random.Random):
        self.db, self.state, self.rng = db, state, rng
        self.eids: list[str] = []
        self.n_jobs = 0
        self.dispatches = 0
        self.exclusive_dispatches = 0

    # ── building ───────────────────────────────────────────────────────────

    async def add_worker(self, i: int, n_gpus: int | None = None) -> None:
        r = self.rng
        wid = f"h{i}:{7000 + i}"
        wc = WorkerConn(worker_id=wid, host=f"h{i}", port=7000 + i, status="connected",
                        gpus=list(range(n_gpus if n_gpus is not None else r.randint(1, 4))),
                        max_jobs_per_gpu=r.choice([0, 1, 1, 2, 3]))
        wc.gpu_stats = {g: {"gpu": g, "name": r.choice(NAMES)} for g in wc.gpus}
        self.state.workers[wid] = wc
        await upsert_worker(self.db, worker_id=wid, host=wc.host, remote_dir="/tmp", port=wc.port)

    def random_controls(self) -> dict[str, Any] | None:
        r = self.rng
        out: dict[str, Any] = {}
        if r.random() < 0.4:
            run_on: dict[str, list[int] | None] = {}
            for wc in r.sample(list(self.state.workers.values()), r.randint(1, len(self.state.workers))):
                pattern = r.choice([wc.worker_id, wc.host, "h*"])
                run_on[pattern] = None if r.random() < 0.4 else sorted(r.sample(range(4), r.randint(1, 3)))
            out["run_on"] = run_on
        if r.random() < 0.25:
            out["gpu_type"] = r.choice(["5090", "4070", "rtx"])
        if r.random() < 0.45:
            out["exclusive"] = True
        return out or None

    async def add_experiment(self) -> None:
        eid = f"e{len(self.eids)}"
        await create_experiment(self.db, experiment_id=eid, name=eid, campaign="test",
                                controls=self.random_controls(),
                                max_concurrent=self.rng.choice([0, 0, 0, 1, 2, 3]))
        self.eids.append(eid)

    async def add_jobs(self, n: int) -> None:
        r = self.rng
        for _ in range(n):
            await insert_job(self.db, run_id=f"r{self.n_jobs}", experiment_id=r.choice(self.eids),
                             command=["true"], priority=r.randint(-2, 3),
                             gpus_per_run=r.choice([0, 1, 1, 1, 2]), nodes_per_run=r.choice([1, 1, 1, 1, 2]))
            self.n_jobs += 1

    # ── changing things between passes ─────────────────────────────────────

    async def finish(self, key) -> None:
        await finish_job(self.db, key[1], key[0], success=True, exit_code=0, elapsed=1.0)
        del self.state.runs[key]

    async def set_controls(self, eid: str, controls: dict[str, Any] | None) -> None:
        """What PATCH /controls does."""
        await update_experiment_controls(self.db, eid, controls or {})
        exp = await get_experiment(self.db, eid)
        if exp.status in ("running", "paused"):
            self.state.controls[eid] = controls or {}

    async def mutate(self) -> None:
        r, state = self.rng, self.state
        for _ in range(r.randint(0, 4)):
            what = r.randrange(11)
            if what <= 2 and state.runs:
                for key in r.sample(list(state.runs), r.randint(1, len(state.runs))):
                    await self.finish(key)
            elif what == 3:
                await self.add_jobs(r.randint(1, 4))
            elif what == 4:
                await self.set_controls(r.choice(self.eids), self.random_controls())
            elif what == 5:
                await update_experiment_status(self.db, r.choice(self.eids), r.choice(["paused", "running", "running"]))
            elif what == 6:
                wc = r.choice(list(state.workers.values()))
                wc.status = r.choice(["connected", "connected", "reconnecting"])
            elif what == 7:
                if r.random() < 0.3:
                    state.paused = not state.paused
                else:
                    wid = r.choice(list(state.workers))
                    state.paused_workers ^= {wid}
            elif what == 8:
                wc = r.choice(list(state.workers.values()))
                if r.random() < 0.5:
                    wc.gpus = sorted(r.sample(range(4), r.randint(1, 4)))
                    wc.gpu_stats = {g: {"gpu": g, "name": r.choice(NAMES)} for g in wc.gpus
                                    if r.random() < 0.9}  # a GPU whose stats have not come yet
                else:
                    wc.max_jobs_per_gpu = r.choice([0, 1, 2, 3])
            elif what == 9:
                jobs = await list_jobs_by_experiment(self.db, r.choice(self.eids))
                if jobs:
                    j = r.choice(jobs)
                    await update_job_priority(self.db, j.run_id, j.experiment_id, r.randint(-2, 5))
            else:
                jobs = [j for j in await list_jobs_by_experiment(self.db, r.choice(self.eids))
                        if j.status == "pending"]
                if jobs:
                    j = r.choice(jobs)
                    wc = r.choice(list(state.workers.values()))
                    if wc.gpus and j.gpus_per_run <= len(wc.gpus):
                        state.pins[(j.experiment_id, j.run_id)] = Pin(
                            wc.worker_id, sorted(r.sample(wc.gpus, j.gpus_per_run)))

    # ── one pass, checked ──────────────────────────────────────────────────

    async def scheduling_pass(self) -> None:
        state = self.state
        before = set(state.runs)
        pins_before = dict(state.pins)
        paused, paused_workers = state.paused, set(state.paused_workers)
        workers = {wid: (wc.status, list(wc.usable_gpus), wc.max_jobs_per_gpu, dict(wc.gpu_stats))
                   for wid, wc in state.workers.items()}
        exps = {eid: await get_experiment(self.db, eid) for eid in self.eids}
        async with state.lock:
            await enforce_controls_locked(self.db, state)
            await _schedule_pass_locked(self.db, state)
        new = [k for k in state.runs if k not in before]
        if not new:
            return
        self.dispatches += len(new)
        controls = {eid: _json(e.controls) for eid, e in exps.items()}
        exclusive = {eid for eid, c in controls.items() if c.get("exclusive")}
        on_gpu: dict[tuple[str, int], list] = {}
        for key, run in state.runs.items():
            for wid, gpus in run.nodes.items():
                for g in gpus:
                    on_gpu.setdefault((wid, g), []).append(key)
        # A pin that no longer fits is dropped and its job placed as usual.
        pinned = {k for k in new if k in pins_before
                  and state.runs[k].nodes == {pins_before[k].worker_id: pins_before[k].gpus}}
        pinned_gpus = {(w, g) for k in pinned for w, gs in state.runs[k].nodes.items() for g in gs}
        assert not paused, f"{new} started while scheduling was paused"
        for key in new:
            eid = key[0]
            job = await get_job(self.db, key[1], eid)
            run = state.runs[key]
            where = f"{key} on {run.nodes}"
            assert exps[eid].status not in ("paused", "aborted"), f"{where}: its experiment is {exps[eid].status}"
            assert len(run.nodes) == max(1, job.nodes_per_run), where
            cap = exps[eid].max_concurrent
            assert not cap or sum(1 for k in state.runs if k[0] == eid) <= cap, f"{where}: past max_concurrent {cap}"
            for wid, gpus in run.nodes.items():
                status, usable, per_gpu, stats = workers[wid]
                assert status == "connected" and wid not in paused_workers, f"{where}: {wid} is {status}/paused"
                assert len(gpus) == job.gpus_per_run and set(gpus) <= set(usable), f"{where}: not its pool {usable}"
                if key in pinned:
                    continue
                lim = controls[eid]
                if lim.get("run_on"):
                    allowed = run_on_gpus(lim["run_on"], wid, state.workers[wid].host, usable)
                    assert allowed is not None and set(gpus) <= set(allowed), f"{where}: outside WORKERS"
                if lim.get("gpu_type"):
                    for g in gpus:
                        assert lim["gpu_type"].lower() in stats.get(g, {}).get("name", "").lower(), \
                            f"{where}: GPU {g} is not a {lim['gpu_type']}"
                for g in gpus:
                    if (wid, g) in pinned_gpus:
                        continue  # a pin may share a GPU with anything
                    here = on_gpu[(wid, g)]
                    assert not per_gpu or len(here) <= per_gpu, f"{where}: GPU {g} over its cap {per_gpu}: {here}"
                    if eid in exclusive:
                        assert here == [key], f"{where}: exclusive, but GPU {g} also has {here}"
                    held = [k for k in here if k != key and k[0] in exclusive]
                    assert not held, f"{where}: GPU {g} belongs to exclusive {held}"
            if eid in exclusive and job.gpus_per_run:
                self.exclusive_dispatches += 1

    # ── the end: lift what could strand a job, then everything must run ────

    async def drain(self) -> None:
        state = self.state
        state.paused, state.paused_workers = False, set()
        state.pins.clear()
        if len(state.workers) < 2:
            await self.add_worker(len(state.workers))
        for wc in state.workers.values():
            wc.status, wc.gpus = "connected", [0, 1, 2, 3]
            wc.gpu_stats = {g: {"gpu": g, "name": NAMES[0]} for g in wc.gpus}
        for eid in self.eids:
            await update_experiment_status(self.db, eid, "running")
            exp = await get_experiment(self.db, eid)
            kept = {k: v for k, v in _json(exp.controls).items() if k == "exclusive"}
            await self.set_controls(eid, kept or None)
        for _ in range(400):
            await self.scheduling_pass()
            for key in list(state.runs):
                if self.rng.random() < 0.5:
                    await self.finish(key)
            pending = [j for eid in self.eids for j in await list_jobs_by_experiment(self.db, eid)
                       if j.status == "pending"]
            if not pending and not state.runs:
                return
        raise AssertionError(f"stranded: {[(j.experiment_id, j.run_id, j.gpus_per_run, j.nodes_per_run, j.priority) for j in pending]}")


def _json(raw: str | None) -> dict[str, Any]:
    import json
    return json.loads(raw) if raw else {}


async def _simulate(tmp_path, seed: int, steps: int) -> World:
    rng = random.Random(seed)
    db = await aiosqlite.connect(tmp_path / f"sim{seed}.db")
    await init_db(db)
    writer = DbWriter(db)
    writer_task = asyncio.create_task(writer.run())
    try:
        state = ManagerState()
        state.db_writer = writer
        world = World(db, state, rng)
        for i in range(rng.randint(1, 3)):
            await world.add_worker(i)
        for _ in range(rng.randint(1, 4)):
            await world.add_experiment()
        await world.add_jobs(rng.randint(5, 25))
        for _ in range(steps):
            await world.scheduling_pass()
            await world.mutate()
        await world.drain()
        return world
    finally:
        writer_task.cancel()
        await db.close()


@pytest.mark.parametrize("block", range(8))
def test_random_worlds_keep_every_scheduling_rule(tmp_path, block):
    dispatches = exclusive = 0
    for seed in range(block * 25, block * 25 + 25):
        world = asyncio.run(_simulate(tmp_path, seed, steps=120))
        dispatches += world.dispatches
        exclusive += world.exclusive_dispatches
    assert dispatches > 500 and exclusive > 50  # the worlds did exercise the rules


def test_an_exclusive_job_of_higher_priority_is_not_starved(tmp_path):
    """Lower-priority work arrives every pass and runs end at random.  The
    reservation lets the exclusive job's GPU drain, so it starts soon."""

    async def body() -> int:
        db = await aiosqlite.connect(tmp_path / "starve.db")
        await init_db(db)
        writer = DbWriter(db)
        writer_task = asyncio.create_task(writer.run())
        try:
            state = ManagerState()
            state.db_writer = writer
            world = World(db, state, random.Random(7))
            await world.add_worker(0, n_gpus=2)
            state.workers["h0:7000"].max_jobs_per_gpu = 3
            await create_experiment(db, experiment_id="busy", name="busy", campaign="test")
            await create_experiment(db, experiment_id="timing", name="timing", campaign="test",
                                    controls={"exclusive": True})
            n = 0
            for step in range(300):
                for _ in range(3):
                    await insert_job(db, run_id=f"b{n}", experiment_id="busy", command=["true"])
                    n += 1
                if step == 5:
                    await insert_job(db, run_id="t", experiment_id="timing", command=["true"], priority=1)
                async with state.lock:
                    await enforce_controls_locked(db, state)
                    await _schedule_pass_locked(db, state)
                if ("timing", "t") in state.runs:
                    return step
                for key in list(state.runs):
                    if world.rng.random() < 0.3:
                        await world.finish(key)
            raise AssertionError("the exclusive job never started")
        finally:
            writer_task.cancel()
            await db.close()

    assert asyncio.run(body()) < 40
