"""The manager stops promptly, even with dashboard tabs open.

A tab keeps an event-stream WebSocket open for as long as it is open.  The
HTTP server waited for those to finish (aiohttp's 60s shutdown timeout), so
every stop of a manager someone was watching took a minute or more.
"""

import asyncio
import os
import signal
import subprocess
import sys
import time

import aiohttp

from conftest import _find_free_port
from test_reconnect import _wait


def test_the_manager_stops_at_once_with_event_streams_open(tmp_path):
    port = _find_free_port()
    manager = subprocess.Popen(
        [sys.executable, "-m", "mlsweep.manager", "--port", str(port), "--db", str(tmp_path / "m.db"),
         "--mlsweep-dir", str(tmp_path / "out"), "--token", "t", "--scratch-dir", str(tmp_path / "s"),
         "--no-terminals"],
        stdout=open(tmp_path / "m.log", "w"), stderr=subprocess.STDOUT,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1"})
    try:
        _wait(lambda: "ready" in (tmp_path / "m.log").read_text(), 30, "the manager to start")

        async def watch_then_stop() -> tuple[float, int | None]:
            async with aiohttp.ClientSession() as s:
                streams = [await s.ws_connect(f"http://127.0.0.1:{port}/ws/experiments/e{i}?token=t")
                           for i in range(3)]
                t0 = time.monotonic()
                manager.send_signal(signal.SIGTERM)
                closes = [await ws.receive(timeout=20) for ws in streams]
                await asyncio.to_thread(manager.wait, 30)
                return time.monotonic() - t0, closes[0].data

        took, code = asyncio.run(watch_then_stop())
        assert took < 5, f"took {took:.1f}s to stop"
        assert code == aiohttp.WSCloseCode.GOING_AWAY
    finally:
        if manager.poll() is None:
            manager.kill()
