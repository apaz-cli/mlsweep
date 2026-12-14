"""A minimal headless-Chromium driver for dashboard tests.

Speaks the Chrome DevTools Protocol over the stdlib WebSocket client in
``mlsweep.run_sweep``, so the tests need no extra packages.  ``find_chromium``
returns None when no browser is installed; callers skip in that case.

With ``$MLSWEEP_JS_COVERAGE`` set to a directory, each browser records V8's
precise coverage of the dashboard's JavaScript and writes it there before
every ``goto`` and on ``close``, since a page's scripts are gone once it
navigates.  ``tests/js_coverage.py`` merges the files into a report.
"""

import itertools
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
import urllib.request

from conftest import _find_free_port
from mlsweep.run_sweep import _WS_OP_TEXT, _WebSocket

_CANDIDATES = ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable", "chrome")


def find_chromium():
    """Path to a Chromium-family browser ($MLSWEEP_TEST_CHROME first), or None."""
    env = os.environ.get("MLSWEEP_TEST_CHROME")
    if env:
        return env
    for name in _CANDIDATES:
        path = shutil.which(name)
        if path:
            return path
    return None


_coverage_seq = itertools.count()


class Browser:
    """One headless browser with one page, driven synchronously.

    *coverage_dir* (default ``$MLSWEEP_JS_COVERAGE``) turns on JS coverage.
    """

    def __init__(self, binary, coverage_dir=None):
        self._coverage_dir = coverage_dir or os.environ.get("MLSWEEP_JS_COVERAGE") or None
        self._profile = tempfile.mkdtemp(prefix="mlsweep-chrome-")
        port = _find_free_port()
        self._proc = subprocess.Popen(
            [binary, "--headless=new", "--no-sandbox", "--disable-gpu",
             "--no-first-run", "--no-default-browser-check",
             f"--remote-debugging-port={port}", f"--user-data-dir={self._profile}",
             "--window-size=1300,800", "about:blank"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            # Its own group, so close() stops its helpers too (see there).
            start_new_session=True,
        )
        base = f"http://127.0.0.1:{port}"
        deadline = time.time() + 20
        while True:
            try:
                req = urllib.request.Request(f"{base}/json/new?about:blank", method="PUT")
                with urllib.request.urlopen(req, timeout=2) as resp:
                    target = json.loads(resp.read())
                break
            except Exception:
                if time.time() > deadline:
                    self.close()
                    raise RuntimeError("Chromium did not start")
                time.sleep(0.2)
        self._ws = _WebSocket(target["webSocketDebuggerUrl"], token="", timeout=30.0)
        self._ws.connect()
        self._ids = itertools.count(1)
        self.call("Page.enable")
        self.call("Runtime.enable")
        if self._coverage_dir:
            self.call("Profiler.enable")
            self.call("Profiler.startPreciseCoverage", callCount=True, detailed=True)

    def save_coverage(self):
        """Write the coverage since the last save (V8 resets its counts on each take)."""
        if not self._coverage_dir:
            return
        try:
            scripts = self.call("Profiler.takePreciseCoverage")["result"]
        except RuntimeError:
            return
        scripts = [s for s in scripts if s["url"].startswith("http")]
        if not scripts:
            return
        os.makedirs(self._coverage_dir, exist_ok=True)
        path = os.path.join(self._coverage_dir, f"{os.getpid()}-{next(_coverage_seq)}.json")
        with open(path, "w") as f:
            json.dump(scripts, f)

    def call(self, method, **params):
        """Send one CDP command and return its result (events are skipped)."""
        msg_id = next(self._ids)
        self._ws.send_frame(_WS_OP_TEXT, json.dumps(
            {"id": msg_id, "method": method, "params": params}).encode())
        while True:
            frame = self._ws.recv_frame()
            if frame is None:
                raise RuntimeError("DevTools connection closed")
            opcode, payload = frame
            if opcode != _WS_OP_TEXT:
                continue
            msg = json.loads(payload)
            if msg.get("id") == msg_id:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    def eval(self, expr):
        """Evaluate *expr* in the page (awaiting promises) and return its value."""
        res = self.call("Runtime.evaluate", expression=expr,
                        awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS error in {expr!r}: {res['exceptionDetails']}")
        return res["result"].get("value")

    def wait_for(self, expr, timeout=15.0, interval=0.1):
        """Poll *expr* until it is truthy; return its value or raise TimeoutError."""
        deadline = time.time() + timeout
        last = None
        while time.time() < deadline:
            try:
                last = self.eval(expr)
            except RuntimeError:
                last = None
            if last:
                return last
            time.sleep(interval)
        raise TimeoutError(f"timed out waiting for {expr!r} (last value {last!r})")

    def goto(self, url):
        """Load *url* and wait for the new document to finish loading.

        The old document is marked first, so going to the page already open
        waits for its replacement rather than returning on the old one.
        """
        try:
            self.eval("window.__mlsweepOldPage = true")
        except RuntimeError:
            pass
        self.save_coverage()
        self.call("Page.navigate", url=url)
        self.wait_for(f"!window.__mlsweepOldPage && location.href.startsWith({json.dumps(url.split('?')[0])}) "
                      "&& document.readyState === 'complete'")

    def close(self):
        try:
            self.save_coverage()
        except Exception:
            pass
        try:
            self._ws.close()
        except Exception:
            pass
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        # Chromium's helpers (network service, zygote) outlive the browser
        # process: they wrote into the profile after it was deleted, leaving
        # thousands of profiles in /tmp, and some lived on for weeks.  Stop the
        # whole group, then delete the profile.
        try:
            os.killpg(self._proc.pid, signal.SIGKILL)
        except OSError:
            pass
        for _ in range(20):
            shutil.rmtree(self._profile, ignore_errors=True)
            if not os.path.exists(self._profile):
                break
            time.sleep(0.05)
