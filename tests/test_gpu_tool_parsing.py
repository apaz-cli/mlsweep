"""Reading nvidia-smi, amd-smi and rocm-smi output: visible devices, topology, GPU stats.

Each case runs the function in a child process whose PATH holds only fake
tools that print canned output, so no GPU (or vendor) is needed.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mlsweep._topology import _amd_topo_score, _parse_amd_topo_output, closest_gpu_group

REPO_ROOT = Path(__file__).parent.parent


def _fake_tools(tmp_path, tools):
    """A bin dir with one script per {name: (stdout, exit code)}."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    for name, (out, code) in tools.items():
        (bin_dir / f"{name}.out").write_text(out)
        script = bin_dir / name
        script.write_text(f"#!/bin/sh\n/bin/cat '{bin_dir / name}.out'\nexit {code}\n")  # PATH has no cat
        script.chmod(0o755)
    return bin_dir


def _call(tmp_path, expr, tools, **env):
    """Evaluate *expr* in a child with only *tools* on PATH; return its JSON result."""
    bin_dir = _fake_tools(tmp_path, tools)
    child_env = {k: v for k, v in os.environ.items()
                 if k not in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES")}
    child_env.update(PATH=str(bin_dir), **env)
    code = ("import json; from mlsweep import _topology, worker\n"
            f"print(json.dumps({expr}))")
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, env=child_env,
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


# ── amd-smi topology ─────────────────────────────────────────────────────────

_AMD_TOPO = json.dumps([
    {"gpu": 0, "links": [
        {"gpu": 0, "link_type": "SELF", "num_hops": 0},
        {"gpu": 1, "link_type": "XGMI", "num_hops": 1},
        {"gpu": 2, "link_type": "XGMI", "num_hops": 2},
        {"gpu": 3, "link_type": "PCIE", "num_hops": 3},
    ]},
    {"gpu": 1, "links": [{"gpu": 0, "link_type": "XGMI", "num_hops": 1},
                         {"gpu": 3, "link_type": "MYSTERY"}]},
    {"links": [{"gpu": 0, "link_type": "XGMI"}]},  # no gpu of its own: skipped
    {"gpu": 3, "links": [{"link_type": "PCIE"}]},   # a link with no gpu: skipped
])


def test_amd_topology_scores_links_and_skips_self_and_incomplete_entries():
    assert _parse_amd_topo_output(_AMD_TOPO) == {
        (0, 1): 100, (0, 2): 90, (0, 3): 30,
        (1, 0): 100, (1, 3): 10,
    }


def test_amd_topology_that_is_not_json_is_empty():
    assert _parse_amd_topo_output("amd-smi: command failed") == {}


@pytest.mark.parametrize("link,hops,score", [
    ("XGMI", 1, 100), ("XGMI", 6, 50), ("XGMI", 20, 50),
    ("PCIE", 1, 50), ("PCIX", 2, 40), ("PCIE", 10, 10), ("other", 1, 10),
])
def test_amd_link_scores_fall_with_hops_to_a_floor(link, hops, score):
    assert _amd_topo_score(link, hops) == score


def test_closest_group_prefers_xgmi_neighbours():
    topo = _parse_amd_topo_output(_AMD_TOPO)
    assert closest_gpu_group([3, 2, 1, 0], 2, topo) == [1, 0]
    assert closest_gpu_group([3, 2, 1, 0], 3, topo) == [1, 0, 2]


def test_gpu_topology_falls_back_to_amd_smi(tmp_path):
    result = _call(tmp_path, "sorted(map(list, _topology._gpu_topology().items()))", {
        "nvidia-smi": ("NVIDIA-SMI has failed", 9),
        "amd-smi": (_AMD_TOPO, 0),
    })
    assert result == [[[0, 1], 100], [[0, 2], 90], [[0, 3], 30], [[1, 0], 100], [[1, 3], 10]]


def test_gpu_topology_with_no_tools_is_empty(tmp_path):
    assert _call(tmp_path, "_topology._gpu_topology()", {}) == {}


# ── visible devices ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("var", ["CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"])
def test_visible_devices_from_the_environment_expands_ranges(tmp_path, var):
    assert _call(tmp_path, "_topology.visible_devices()", {}, **{var: "0, 2-4,7"}) == [0, 2, 3, 4, 7]


def test_visible_devices_asks_nvidia_smi_then_amd_smi(tmp_path):
    assert _call(tmp_path, "_topology.visible_devices()", {"nvidia-smi": ("0\n1\n\n3\n", 0)}) == [0, 1, 3]
    assert _call(tmp_path / "amd", "_topology.visible_devices()", {
        "nvidia-smi": ("", 9), "amd-smi": (_AMD_TOPO, 0),
    }) == [0, 1, 3]


def test_visible_devices_with_nothing_to_ask_is_empty(tmp_path):
    assert _call(tmp_path, "_topology.visible_devices()", {}) == []


# ── worker GPU stats ─────────────────────────────────────────────────────────


def test_gpu_stats_from_nvidia_smi(tmp_path):
    out = ("0, 87, 40000, 81920, NVIDIA H100 80GB HBM3\n"
           "1, 0, 5, 81920, NVIDIA A100, PCIe, 80GB\n"   # a comma in the name
           "2, [N/A], 0, 81920, NVIDIA H100\n"            # unreadable: left out
           "garbage\n")
    assert _call(tmp_path, "worker._query_gpu_stats()", {"nvidia-smi": (out, 0)}) == [
        {"gpu": 0, "util_pct": 87, "mem_used_mb": 40000, "mem_total_mb": 81920,
         "name": "NVIDIA H100 80GB HBM3"},
        {"gpu": 1, "util_pct": 0, "mem_used_mb": 5, "mem_total_mb": 81920,
         "name": "NVIDIA A100, PCIe, 80GB"},
    ]


def test_gpu_stats_from_rocm_smi_when_nvidia_smi_fails(tmp_path):
    rocm = json.dumps({
        "card1": {"GPU use (%)": "12", "VRAM Total Used Memory (B)": str(2 * 1024**3),
                  "VRAM Total Memory (B)": str(64 * 1024**3), "Card Series": "AMD Instinct MI250X"},
        "card0": {"GPU use (%)": "99.0", "VRAM Total Used Memory (B)": "0",
                  "VRAM Total Memory (B)": str(64 * 1024**3), "Card series": "MI250X"},
        "card2": {"GPU use (%)": "N/A"},  # unreadable: left out
        "system": "not a card",
    })
    assert _call(tmp_path, "worker._query_gpu_stats()", {
        "nvidia-smi": ("", 9), "rocm-smi": (rocm, 0),
    }) == [
        {"gpu": 0, "util_pct": 99, "mem_used_mb": 0, "mem_total_mb": 65536, "name": "MI250X"},
        {"gpu": 1, "util_pct": 12, "mem_used_mb": 2048, "mem_total_mb": 65536, "name": "AMD Instinct MI250X"},
    ]


def test_gpu_stats_with_no_tools_or_bad_output_is_empty(tmp_path):
    assert _call(tmp_path, "worker._query_gpu_stats()", {}) == []
    assert _call(tmp_path / "bad", "worker._query_gpu_stats()", {"rocm-smi": ("{not json", 0)}) == []


def test_an_empty_cuda_visible_devices_hides_every_gpu(tmp_path):
    assert _call(tmp_path, "_topology.visible_devices()", {"nvidia-smi": ("0\n1\n", 0)},
                 CUDA_VISIBLE_DEVICES="") == []


def test_gpu_uuids_map_to_indices_and_mig_ids_are_skipped(tmp_path):
    uuids = "0, GPU-aaaa\n1, GPU-bbbb\n"
    assert _call(tmp_path, "_topology.visible_devices()", {"nvidia-smi": (uuids, 0)},
                 CUDA_VISIBLE_DEVICES="GPU-bbbb,MIG-cccc/1/0,0") == [1, 0]
