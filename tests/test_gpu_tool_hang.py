"""A GPU tool that hangs must not hang the worker.

On a tray with a stuck GPU driver, nvidia-smi sat in uninterruptible sleep.
The worker ran it in every manager hello and waited, so it stopped answering.
Here a fake nvidia-smi (first on PATH) answers once, then hangs, in a fresh
process with its own environment.
"""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

FAKE = """#!/bin/sh
echo started >> "{calls}"
if [ -f "{hang}" ]; then exec sleep 60; fi
echo 0; echo 1
"""

CHECK = textwrap.dedent("""
    import json, subprocess, sys, time
    from mlsweep import _topology
    _topology.run_tool.__defaults__ = (1.0,)  # a short deadline for the test
    first = _topology.visible_devices()
    open(sys.argv[1], "w").close()  # from now on the tool hangs
    t = time.monotonic(); second = _topology.visible_devices(); took = time.monotonic() - t
    # A call stuck in the driver survives SIGKILL; a fake one does not.  A live
    # process we leave alone stands in for it.
    _topology._hung["nvidia-smi"] = subprocess.Popen(["sleep", "30"])
    t = time.monotonic(); third = _topology.visible_devices(); took3 = time.monotonic() - t
    _topology._hung["nvidia-smi"].kill()
    print(json.dumps({"first": first, "second": second, "third": third, "took": took, "took3": took3}))
""")


def test_a_hung_nvidia_smi_costs_one_timeout_and_keeps_the_gpus_it_listed(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls, hang = tmp_path / "calls", tmp_path / "hang"
    (bin_dir / "nvidia-smi").write_text(FAKE.format(calls=calls, hang=hang))
    (bin_dir / "nvidia-smi").chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")}
    env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
    r = subprocess.run([sys.executable, "-c", CHECK, str(hang)], env=env, capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["first"] == [0, 1]
    assert out["second"] == [0, 1] and out["took"] < 5   # the last GPUs it listed, after one timeout
    assert out["third"] == [0, 1] and out["took3"] < 0.5  # no new call while the first still hangs
    assert calls.read_text().count("started") == 2
    assert "did not answer" in r.stderr


def test_a_hung_cuda_probe_is_left_behind_not_waited_for(tmp_path):
    """A probe stuck in the driver cannot be killed; waiting for it hung the probe thread."""
    from mlsweep import _topology

    class Stuck:
        """A probe that never ends, even when killed."""
        def communicate(self, timeout=None):
            raise subprocess.TimeoutExpired("probe", timeout)
        def kill(self):
            pass
        def poll(self):
            return None

    started = []

    def popen(*args, **kwargs):
        started.append(args)
        return Stuck()

    out = _topology.probe_devices([7], timeout=0.1, popen=popen)
    assert "timed out" in out[7]
    again = _topology.probe_devices([7], timeout=0.1, popen=popen)
    assert "still has not returned" in again[7] and len(started) == 1
    _topology._stuck_probes.pop(7, None)
