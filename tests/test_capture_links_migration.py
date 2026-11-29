"""Upgrading a manager database whose ``capture_links`` still references ``capture_sessions``.

The first capture schema made each link point at its session.  An experiment
submitted from an agent session the manager had not stored yet then failed
the foreign key.  ``init_db`` drops that key, keeping the links whose
experiment still exists.
"""

import asyncio
import sqlite3

import aiosqlite
import pytest

from mlsweep._manager_db import create_experiment, delete_experiment, init_db

# capture_links as bb18312 ("Add trace capture and traces tab") created it.
_OLD_CAPTURE_LINKS = """
    CREATE TABLE capture_links (
        session_id    TEXT NOT NULL REFERENCES capture_sessions(session_id) ON DELETE CASCADE,
        experiment_id TEXT NOT NULL REFERENCES experiments(experiment_id) ON DELETE CASCADE,
        source        TEXT NOT NULL DEFAULT 'auto',
        created_at    REAL NOT NULL,
        PRIMARY KEY (session_id, experiment_id)
    )
"""


async def _old_database(path):
    """A database at today's schema except for the old capture_links, holding three links."""
    db = await aiosqlite.connect(path)
    try:
        await _fill_old_database(db)
    except BaseException:
        await db.close()
        raise
    return db


async def _fill_old_database(db):
    await init_db(db)
    for eid in ("e1", "e2"):
        await create_experiment(db, experiment_id=eid, name=eid, campaign="test")
    await db.execute("INSERT INTO capture_sessions (session_id, agent) VALUES ('stored', 'claude')")
    await db.commit()  # the pragma is ignored inside a transaction
    await db.execute("PRAGMA foreign_keys=OFF")
    await db.execute("DROP TABLE capture_links")
    await db.execute(_OLD_CAPTURE_LINKS)
    await db.executemany(
        "INSERT INTO capture_links VALUES (?, ?, ?, ?)",
        [("stored", "e1", "auto", 1.0),
         ("stored", "e2", "manual", 2.0),
         ("stored", "gone", "auto", 3.0)])  # its experiment was deleted with the keys off
    await db.commit()
    await db.execute("PRAGMA foreign_keys=ON")


async def _links(db):
    cursor = await db.execute("SELECT * FROM capture_links ORDER BY created_at")
    return [tuple(r) for r in await cursor.fetchall()]


async def _schema(db):
    cursor = await db.execute("SELECT sql FROM sqlite_master WHERE name = 'capture_links'")
    return (await cursor.fetchone())[0]


def test_the_old_schema_refuses_a_link_to_an_unstored_session(tmp_path):
    # What the migration is for.
    async def body():
        db = await _old_database(tmp_path / "m.db")
        try:
            with pytest.raises(sqlite3.IntegrityError):
                await create_experiment(db, experiment_id="e3", name="e3", campaign="test",
                                        capture_session="not-stored-yet")
        finally:
            await db.close()
    asyncio.run(body())


def test_init_db_drops_the_session_key_and_keeps_live_links(tmp_path):
    async def body():
        db = await _old_database(tmp_path / "m.db")
        try:
            assert "capture_sessions" in await _schema(db)
            await init_db(db)
            assert "capture_sessions" not in await _schema(db)
            assert await _links(db) == [("stored", "e1", "auto", 1.0), ("stored", "e2", "manual", 2.0)]
            cursor = await db.execute("SELECT name FROM sqlite_master WHERE name = 'capture_links_old'")
            assert await cursor.fetchone() is None

            # A session the manager has not stored can now be linked.
            await create_experiment(db, experiment_id="e3", name="e3", campaign="test",
                                    capture_session="not-stored-yet")
            assert ("not-stored-yet", "e3") in [(r[0], r[1]) for r in await _links(db)]
            # The experiment key still cascades.
            await delete_experiment(db, "e1")
            assert [r[1] for r in await _links(db)] == ["e2", "e3"]

            # Running it again changes nothing.
            before = await _links(db)
            await init_db(db)
            assert await _links(db) == before
        finally:
            await db.close()
    asyncio.run(body())


def test_the_migration_survives_a_reopen(tmp_path):
    async def body():
        db = await _old_database(tmp_path / "m.db")
        await init_db(db)
        await db.close()
        db = await aiosqlite.connect(tmp_path / "m.db")
        try:
            await init_db(db)
            assert "capture_sessions" not in await _schema(db)
            assert len(await _links(db)) == 2
        finally:
            await db.close()
    asyncio.run(body())
