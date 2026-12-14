"""HTTP REST API tests for the mlsweep manager.

All tests run against a real manager subprocess (``manager_server`` fixture
from conftest.py).  They cover experiment / job / worker / artifact /
auth / health endpoints.
"""

import io
import json
import urllib.error
import urllib.request

import pytest

from conftest import (
    _api_get,
    _api_post,
    _api_request,
    _wait_for_job,
)
from mlsweep.manager import _parse_args

_TOKEN = "test-token"


def test_terminals_are_on_by_default_and_no_terminals_turns_them_off():
    assert _parse_args([]).terminals is True
    assert _parse_args(["--terminals"]).terminals is True
    assert _parse_args(["--no-terminals"]).terminals is False


def _api_put(url, token, path, data=None):
    return _api_request(url, token, "PUT", path, data)


def _api_delete(url, token, path, data=None):
    return _api_request(url, token, "DELETE", path, data)


def _api_head(url, token, path):
    req = urllib.request.Request(
        f"{url}{path}", headers={"Authorization": f"Bearer {token}"}, method="HEAD",
    )
    return urllib.request.urlopen(req, timeout=10)


# ── Health / Auth ───────────────────────────────────────────────────────────────


def test_health_endpoint_requires_auth(manager_server):
    """Health endpoint should require authentication."""
    _, url = manager_server
    # Without auth token → 401
    req_no_auth = urllib.request.Request(f"{url}/api/health")
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req_no_auth, timeout=10)
    assert exc.value.code == 401

    # With valid token → 200
    req = urllib.request.Request(
        f"{url}/api/health",
        headers={"Authorization": f"Bearer {_TOKEN}"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read())
    assert data["status"] == "ok"
    assert "workers_connected" in data
    assert "jobs_pending" in data
    assert "jobs_in_flight" in data


@pytest.mark.parametrize("headers,expected_code", [
    ({}, 401),
    ({"Authorization": "Bearer wrong-token"}, 401),
    ({"Authorization": f"Bearer {_TOKEN}"}, 200),
])
def test_auth_scenarios(manager_server, headers, expected_code):
    _, url = manager_server
    req = urllib.request.Request(f"{url}/api/experiments", headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=10)
        assert resp.status == expected_code
    except urllib.error.HTTPError as e:
        assert e.code == expected_code


# ── Experiments ─────────────────────────────────────────────────────────────────


def test_create_and_get_experiment(manager_server):
    _, url = manager_server
    data = _api_post(url, _TOKEN, "/api/experiments",
                     {"campaign": "test", "experiment_id": "e1", "name": "my_exp",
                      "note": "testing", "expected_jobs": 5})

    assert data["experiment_id"] == "e1"
    assert data["name"] == "my_exp"
    assert data["status"] == "running"
    assert data["note"] == "testing"

    # GET
    exp = _api_get(url, _TOKEN, "/api/experiments/e1")
    assert exp["experiment_id"] == "e1"


@pytest.mark.parametrize("body,expected_status", [
    (b"{bad json", 400),
    ({}, 400),
    ({"experiment_id": "invalid/id!"}, 400),
    ({"experiment_id": "a" * 129}, 400),
])
def test_create_experiment_errors(manager_server, body, expected_status):
    _, url = manager_server
    if isinstance(body, bytes):
        headers = {"Authorization": f"Bearer {_TOKEN}",
                   "Content-Type": "application/json"}
        req = urllib.request.Request(
            f"{url}/api/experiments", data=body, headers=headers, method="POST",
        )
    else:
        body_str = json.dumps(body).encode()
        headers = {"Authorization": f"Bearer {_TOKEN}",
                   "Content-Type": "application/json"}
        req = urllib.request.Request(
            f"{url}/api/experiments", data=body_str, headers=headers,
            method="POST",
        )
    try:
        urllib.request.urlopen(req, timeout=10)
        pytest.fail("expected HTTP error")
    except urllib.error.HTTPError as e:
        assert e.code == expected_status


def test_update_experiment_status(manager_server):
    _, url = manager_server
    _api_post(url, _TOKEN, "/api/experiments", {"campaign": "test", "experiment_id": "e1"})

    updated = _api_put(url, _TOKEN, "/api/experiments/e1/status",
                       {"status": "completed"})
    assert updated["status"] == "completed"


def test_update_experiment_status_rejects_bad_value(manager_server):
    _, url = manager_server
    _api_post(url, _TOKEN, "/api/experiments", {"campaign": "test", "experiment_id": "e_bad"})
    try:
        _api_put(url, _TOKEN, "/api/experiments/e_bad/status", {"status": "bogus"})
        pytest.fail("expected 400 for invalid status")
    except urllib.error.HTTPError as e:
        assert e.code == 400


def test_pause_and_resume_experiment_status(manager_server):
    _, url = manager_server
    _api_post(url, _TOKEN, "/api/experiments", {"campaign": "test", "experiment_id": "e_pause"})
    paused = _api_put(url, _TOKEN, "/api/experiments/e_pause/status", {"status": "paused"})
    assert paused["status"] == "paused"
    resumed = _api_put(url, _TOKEN, "/api/experiments/e_pause/status", {"status": "running"})
    assert resumed["status"] == "running"


def test_experiment_max_concurrent_create_and_update(manager_server):
    _, url = manager_server
    created = _api_post(url, _TOKEN, "/api/experiments",
                        {"campaign": "test", "experiment_id": "e_cap", "max_concurrent": 4})
    assert created["max_concurrent"] == 4

    updated = _api_put(url, _TOKEN, "/api/experiments/e_cap/max_concurrent",
                       {"max_concurrent": 2})
    assert updated["max_concurrent"] == 2

    # Negative is rejected.
    try:
        _api_put(url, _TOKEN, "/api/experiments/e_cap/max_concurrent",
                 {"max_concurrent": -1})
        pytest.fail("expected 400 for negative max_concurrent")
    except urllib.error.HTTPError as e:
        assert e.code == 400


def test_scheduler_placement_get_and_set(manager_server):
    _, url = manager_server
    unpaused = {"paused": False, "paused_workers": [], "auto_update": True}
    assert _api_get(url, _TOKEN, "/api/scheduler") == {"placement": "pack", **unpaused}
    assert _api_request(url, _TOKEN, "PATCH", "/api/scheduler",
                        {"placement": "spread"}) == {"placement": "spread"}
    assert _api_get(url, _TOKEN, "/api/scheduler") == {"placement": "spread", **unpaused}

    with pytest.raises(urllib.error.HTTPError) as exc:
        _api_request(url, _TOKEN, "PATCH", "/api/scheduler", {"placement": "random"})
    assert exc.value.code == 400
    assert _api_get(url, _TOKEN, "/api/scheduler")["placement"] == "spread"


def test_delete_experiment(manager_server):
    _, url = manager_server
    _api_post(url, _TOKEN, "/api/experiments", {"campaign": "test", "experiment_id": "e_to_del"})

    resp = _api_delete(url, _TOKEN, "/api/experiments/e_to_del")
    assert resp["deleted"] == "e_to_del"

    # 404 on re-delete
    try:
        _api_delete(url, _TOKEN, "/api/experiments/e_to_del")
        pytest.fail("expected 404")
    except urllib.error.HTTPError as e:
        assert e.code == 404


def test_list_experiments(manager_server):
    _, url = manager_server
    _api_post(url, _TOKEN, "/api/experiments", {"campaign": "test", "experiment_id": "ea"})
    _api_post(url, _TOKEN, "/api/experiments", {"campaign": "test", "experiment_id": "eb",
                                                  "status": "completed"})

    all_exp = _api_get(url, _TOKEN, "/api/experiments")
    assert len(all_exp) >= 2

    completed = _api_get(url, _TOKEN, "/api/experiments?status=completed")
    assert all(e["status"] == "completed" for e in completed)


def test_experiment_not_found(manager_server):
    _, url = manager_server
    try:
        _api_get(url, _TOKEN, "/api/experiments/nonexistent")
        pytest.fail("expected 404")
    except urllib.error.HTTPError as e:
        assert e.code == 404


def test_experiment_summary(manager_server):
    _, url = manager_server
    _api_post(url, _TOKEN, "/api/experiments",
              {"campaign": "test", "experiment_id": "e_summ", "name": "summary_test"})

    summary = _api_get(url, _TOKEN, "/api/experiments/e_summ/summary")
    assert summary["name"] == "summary_test"
    assert "job_counts" in summary


def test_create_experiment_stores_metric_and_goal(manager_server):
    _, url = manager_server
    data = _api_post(url, _TOKEN, "/api/experiments",
                     {"campaign": "test", "experiment_id": "e_rank", "metric": "val_acc", "goal": "maximize"})
    assert data["metric"] == "val_acc"
    assert data["goal"] == "maximize"

    exp = _api_get(url, _TOKEN, "/api/experiments/e_rank")
    assert (exp["metric"], exp["goal"]) == ("val_acc", "maximize")

    summary = _api_get(url, _TOKEN, "/api/experiments/e_rank/summary")
    assert (summary["metric"], summary["goal"]) == ("val_acc", "maximize")
    assert summary["stalled_jobs"] == 0

    # The jobs listing stays valid alongside the summary output.
    assert _api_get(url, _TOKEN, "/api/experiments/e_rank/jobs") == []


def test_create_experiment_rejects_bad_goal(manager_server):
    _, url = manager_server
    try:
        _api_post(url, _TOKEN, "/api/experiments",
                  {"campaign": "test", "experiment_id": "e_bad_goal", "goal": "sideways"})
        pytest.fail("expected 400")
    except urllib.error.HTTPError as e:
        assert e.code == 400


def test_note_step_keeps_newest_step_and_logger_timing():
    from mlsweep._manager_state import InFlightRun

    run = InFlightRun(experiment_id="e", run_id="r", job_key=1, attempt=0, primary="w")
    run.note_step(10, None, 100.0)
    assert (run.last_step, run.last_step_time, run.step_seconds) == (10, 100.0, None)
    run.note_step(10, None, 104.0)      # a second log() at the same step
    assert run.last_step_time == 100.0
    run.note_step(12, 2.5, 106.0)
    assert (run.last_step, run.last_step_time, run.step_seconds) == (12, 106.0, 2.5)
    run.note_step(5, None, 200.0)       # never goes backwards, keeps the last timing
    assert (run.last_step, run.step_seconds) == (12, 2.5)


def test_stall_helpers_use_last_progress():
    from types import SimpleNamespace

    from mlsweep._manager_http import (
        MANAGER_STALL_THRESHOLD_SECONDS,
        _experiment_runs,
        _stall_seconds,
    )
    from mlsweep._manager_state import ManagerState

    run = SimpleNamespace(experiment_id="e", last_progress=1000.0)
    assert _stall_seconds(run, 1005.0) == 5.0
    assert _stall_seconds(run, 1000.0 + MANAGER_STALL_THRESHOLD_SECONDS + 1) \
        > MANAGER_STALL_THRESHOLD_SECONDS
    # Unknown progress never counts as stalled.
    assert _stall_seconds(SimpleNamespace(last_progress=0.0), 1e9) == 0.0

    state = ManagerState()
    state.runs[("e", "r1")] = run  # type: ignore[index]
    state.runs[("other", "r2")] = SimpleNamespace(experiment_id="other")  # type: ignore[index]
    assert [r.experiment_id for r in _experiment_runs(state, "e")] == ["e"]


# ── Jobs ────────────────────────────────────────────────────────────────────────


def test_insert_job(manager_server):
    _, url = manager_server
    _api_post(url, _TOKEN, "/api/experiments", {"campaign": "test", "experiment_id": "e_j"})

    data = _api_post(url, _TOKEN, "/api/jobs", {
        "run_id": "r1", "experiment_id": "e_j",
        "command": ["echo", "hello"],
    })
    assert data["run_id"] == "r1"
    assert data["status"] == "pending"


def test_find_runs_searches_every_status_and_campaign(manager_server):
    _, url = manager_server
    for eid, campaign in (("e_run_a", "alpha"), ("e_run_b", "beta")):
        _api_post(url, _TOKEN, "/api/experiments", {"campaign": campaign, "experiment_id": eid})
        _api_post(url, _TOKEN, "/api/jobs", {
            "run_id": "shared", "experiment_id": eid, "command": ["echo"],
        })
    _api_put(url, _TOKEN, "/api/jobs/shared/status", {
        "experiment_id": "e_run_b", "status": "done", "exit_code": 0,
    })

    # Run IDs repeat across experiments, so the lookup names every holder, including
    # a finished one (the default pending filter does not apply with run_id).
    both = _api_get(url, _TOKEN, "/api/runs?run_id=shared")
    assert {j["experiment_id"] for j in both} == {"e_run_a", "e_run_b"}

    alpha = _api_get(url, _TOKEN, "/api/runs?run_id=shared&campaign=alpha")
    assert [j["experiment_id"] for j in alpha] == ["e_run_a"]
    one = _api_get(url, _TOKEN, "/api/runs?run_id=shared&experiment_id=e_run_b")
    assert [j["experiment_id"] for j in one] == ["e_run_b"]
    assert _api_get(url, _TOKEN, "/api/runs?run_id=missing") == []


def test_insert_jobs_bulk(manager_server):
    _, url = manager_server
    _api_post(url, _TOKEN, "/api/experiments", {"campaign": "test", "experiment_id": "e_bulk"})

    jobs = [
        {"run_id": "ra", "experiment_id": "e_bulk", "command": ["echo", "a"]},
        {"run_id": "rb", "experiment_id": "e_bulk", "command": ["echo", "b"]},
    ]
    data = _api_post(url, _TOKEN, "/api/jobs/bulk", jobs)
    assert len(data) == 2
    assert {j["run_id"] for j in data} == {"ra", "rb"}


def test_create_experiment_with_jobs_atomic(manager_server):
    _, url = manager_server
    body = {
        "name": "sweep",
        "campaign": "test",
        "jobs": [
            {"run_id": "r1", "command": ["echo", "a"]},
            {"run_id": "r2", "command": ["echo", "b"]},
        ],
    }
    data = _api_post(url, _TOKEN, "/api/experiments/e_atomic/jobs/bulk", body)
    assert data["experiment"]["experiment_id"] == "e_atomic"
    assert {j["run_id"] for j in data["jobs"]} == {"r1", "r2"}
    assert len(_api_get(url, _TOKEN, "/api/experiments/e_atomic/jobs")) == 2


def test_create_experiment_with_jobs_rejects_duplicate_run_id(manager_server):
    _, url = manager_server
    body = {
        "name": "sweep",
        "campaign": "test",
        "jobs": [
            {"run_id": "dup", "command": ["echo", "a"]},
            {"run_id": "dup", "command": ["echo", "b"]},
        ],
    }
    try:
        _api_post(url, _TOKEN, "/api/experiments/e_dup/jobs/bulk", body)
        pytest.fail("expected 409")
    except urllib.error.HTTPError as e:
        assert e.code == 409
    # The failed submission must not leave a half-created experiment behind.
    try:
        _api_get(url, _TOKEN, "/api/experiments/e_dup")
        pytest.fail("expected 404")
    except urllib.error.HTTPError as e:
        assert e.code == 404


def test_get_job_not_found(manager_server):
    _, url = manager_server
    try:
        _api_get(url, _TOKEN, "/api/jobs/nonexist?experiment_id=e")
        pytest.fail("expected 404")
    except urllib.error.HTTPError as e:
        assert e.code == 404


def test_update_job_status(manager_server):
    _, url = manager_server
    _api_post(url, _TOKEN, "/api/experiments", {"campaign": "test", "experiment_id": "e_status"})
    _api_post(url, _TOKEN, "/api/jobs", {
        "run_id": "r_status", "experiment_id": "e_status",
        "command": ["echo"],
    })
    job = _api_put(url, _TOKEN, "/api/jobs/r_status/status", {
        "experiment_id": "e_status", "status": "done", "exit_code": 0,
    })
    assert job["status"] == "done"
    assert job["exit_code"] == 0


def test_update_job_priority(manager_server):
    _, url = manager_server
    _api_post(url, _TOKEN, "/api/experiments", {"campaign": "test", "experiment_id": "e_pri"})
    _api_post(url, _TOKEN, "/api/jobs", {
        "run_id": "r_pri", "experiment_id": "e_pri",
        "command": ["echo"],
    })
    job = _api_put(url, _TOKEN, "/api/jobs/r_pri/priority", {
        "experiment_id": "e_pri", "priority": 99,
    })
    assert job["priority"] == 99


def test_update_job_label(manager_server):
    _, url = manager_server
    for eid in ("e_lab", "e_lab2"):
        _api_post(url, _TOKEN, "/api/experiments", {"campaign": "test", "experiment_id": eid})
        _api_post(url, _TOKEN, "/api/jobs", {"run_id": "r1", "experiment_id": eid, "command": ["echo"]})

    def label(eid):
        return _api_get(url, _TOKEN, f"/api/jobs/r1?experiment_id={eid}")["label"]

    job = _api_put(url, _TOKEN, "/api/jobs/r1/label", {"experiment_id": "e_lab", "label": "  base  "})
    assert job["label"] == "base"
    # Run IDs repeat across experiments, so the rename touches only the one named.
    assert label("e_lab2") is None

    _api_put(url, _TOKEN, "/api/jobs/r1/label", {"experiment_id": "e_lab", "label": " "})
    assert label("e_lab") is None
    _api_put(url, _TOKEN, "/api/jobs/r1/label", {"experiment_id": "e_lab", "label": "again"})
    _api_put(url, _TOKEN, "/api/jobs/r1/label", {"experiment_id": "e_lab", "label": None})
    assert label("e_lab") is None


@pytest.mark.parametrize("path, body, expected_status", [
    ("/api/jobs/r1/label", {"experiment_id": "e_lab_err", "label": 5}, 400),
    ("/api/jobs/r1/label", {"label": "x"}, 400),
    ("/api/jobs/nope/label", {"experiment_id": "e_lab_err", "label": "x"}, 404),
])
def test_update_job_label_errors(manager_server, path, body, expected_status):
    _, url = manager_server
    _api_post(url, _TOKEN, "/api/experiments", {"campaign": "test", "experiment_id": "e_lab_err"})
    _api_post(url, _TOKEN, "/api/jobs", {"run_id": "r1", "experiment_id": "e_lab_err", "command": ["echo"]})
    with pytest.raises(urllib.error.HTTPError) as exc:
        _api_put(url, _TOKEN, path, body)
    assert exc.value.code == expected_status


def test_cancel_job(manager_server):
    _, url = manager_server
    _api_post(url, _TOKEN, "/api/experiments", {"campaign": "test", "experiment_id": "e_cancel"})
    _api_post(url, _TOKEN, "/api/jobs", {
        "run_id": "r_cancel", "experiment_id": "e_cancel",
        "command": ["echo"],
    })
    job = _api_post(url, _TOKEN, "/api/jobs/r_cancel/cancel"
                    "?experiment_id=e_cancel")
    assert job["status"] == "cancelled"


def test_retry_job(manager_server):
    _, url = manager_server
    _api_post(url, _TOKEN, "/api/experiments", {"campaign": "test", "experiment_id": "e_retry"})
    # Create then fail a job
    _api_post(url, _TOKEN, "/api/jobs", {
        "run_id": "r_retry", "experiment_id": "e_retry",
        "command": ["echo"],
    })
    _api_put(url, _TOKEN, "/api/jobs/r_retry/status", {
        "experiment_id": "e_retry", "status": "failed", "exit_code": 1,
    })
    job = _api_post(url, _TOKEN, "/api/jobs/r_retry/retry"
                    "?experiment_id=e_retry")
    assert job["status"] == "pending"
    assert job["retry_count"] == 0


def test_retry_job_not_terminal_rejected(manager_server):
    _, url = manager_server
    _api_post(url, _TOKEN, "/api/experiments", {"campaign": "test", "experiment_id": "e_retry2"})
    _api_post(url, _TOKEN, "/api/jobs", {
        "run_id": "r_retry2", "experiment_id": "e_retry2",
        "command": ["echo"],
    })
    # Job is still pending → should 409
    try:
        _api_post(url, _TOKEN, "/api/jobs/r_retry2/retry?experiment_id=e_retry2")
        pytest.fail("expected 409")
    except urllib.error.HTTPError as e:
        assert e.code == 409


def test_list_pending_jobs(manager_server):
    _, url = manager_server
    _api_post(url, _TOKEN, "/api/experiments", {"campaign": "test", "experiment_id": "e_pen"})
    _api_post(url, _TOKEN, "/api/jobs/bulk", [
        {"run_id": "rp", "experiment_id": "e_pen", "command": ["echo"]},
        {"run_id": "rd", "experiment_id": "e_pen", "command": ["echo"]},
    ])
    # The rd job gets dispatched; pending list should include it until worker
    # picks it up.  Just check the endpoint returns valid JSON.
    pending = _api_get(url, _TOKEN, "/api/jobs/pending")
    assert isinstance(pending, list)


# ── Workers ─────────────────────────────────────────────────────────────────────


def test_add_and_get_worker(manager_server):
    _, url = manager_server
    worker = _api_post(url, _TOKEN, "/api/workers", {
        "worker_id": "w1", "host": "127.0.0.1", "remote_dir": "/tmp",
    })
    assert worker["worker_id"] == "w1"
    assert worker["host"] == "127.0.0.1"

    fetched = _api_get(url, _TOKEN, "/api/workers/w1")
    assert fetched["worker_id"] == "w1"



def test_disconnect_and_forget_a_worker_that_cannot_start(manager_server):
    """A worker whose launch failed can still be disconnected.  It leaves the
    pool but stays listed, so the Connect dialog can offer it again.
    Forgetting it drops it from the list.  Adding it again brings it back."""
    import time
    _, url = manager_server
    _api_post(url, _TOKEN, "/api/workers", {"worker_id": "gone", "host": "user@nosuchhost.invalid"})
    deadline = time.monotonic() + 60
    while _api_get(url, _TOKEN, "/api/workers/gone")["status"] != "dead":
        assert time.monotonic() < deadline, "the launch never failed"
        time.sleep(0.2)

    def listed():
        return {w["worker_id"]: w["status"] for w in _api_get(url, _TOKEN, "/api/workers")}

    def code(method, path):
        with pytest.raises(urllib.error.HTTPError) as exc:
            _api_request(url, _TOKEN, method, path, {} if method == "POST" else None)
        return exc.value.code

    assert _api_delete(url, _TOKEN, "/api/workers/gone")["status"] == "disconnected"
    assert listed()["gone"] == "disconnected"
    assert code("POST", "/api/workers/gone/update") == 409

    assert _api_delete(url, _TOKEN, "/api/workers/gone?forget=1")["status"] == "removed"
    assert "gone" not in listed()
    for method, path in (("GET", "/api/workers/gone"), ("DELETE", "/api/workers/gone"),
                         ("POST", "/api/workers/gone/update")):
        assert code(method, path) == 404, (method, path)

    _api_post(url, _TOKEN, "/api/workers", {"worker_id": "gone", "host": "user@nosuchhost.invalid"})
    assert "gone" in listed()

# ── Artifacts ───────────────────────────────────────────────────────────────────


def test_artifact_register(manager_server):
    _, url = manager_server
    art = _api_post(url, _TOKEN, "/api/artifacts", {
        "artifact_id": "sha256:abc123", "size_bytes": 1024,
    })
    assert art["artifact_id"] == "sha256:abc123"

    art2 = _api_post(url, _TOKEN, "/api/artifacts", {
        "artifact_id": "sha256:abc123", "size_bytes": 2048,
    })
    assert art2["size_bytes"] == 2048


def test_artifact_head(manager_server):
    _, url = manager_server
    # Not registered → 404
    try:
        _api_head(url, _TOKEN, "/api/artifacts/sha256:noexist")
        pytest.fail("expected 404")
    except urllib.error.HTTPError as e:
        assert e.code == 404

    # Registered but not uploaded → still 404
    _api_post(url, _TOKEN, "/api/artifacts",
              {"artifact_id": "sha256:headtest"})
    try:
        _api_head(url, _TOKEN, "/api/artifacts/sha256:headtest")
        pytest.fail("expected 404 (registered but file missing)")
    except urllib.error.HTTPError as e:
        assert e.code == 404

    # Upload data → HEAD 200
    _api_put_raw(url, _TOKEN, "/api/artifacts/sha256:headtest/data",
                 b"fake tarball bytes")
    resp = _api_head(url, _TOKEN, "/api/artifacts/sha256:headtest")
    assert resp.status == 200


def test_artifact_upload_and_download(manager_server):
    _, url = manager_server
    _api_post(url, _TOKEN, "/api/artifacts",
              {"artifact_id": "sha256:updown"})

    payload = b"binary artifact content here"
    resp = _api_put_raw(url, _TOKEN, "/api/artifacts/sha256:updown/data", payload)
    data = json.loads(resp.read())
    assert data["artifact_id"] == "sha256:updown"
    assert data["size_bytes"] == len(payload)

    # Download and verify
    req = urllib.request.Request(
        f"{url}/api/artifacts/sha256:updown",
        headers={"Authorization": f"Bearer {_TOKEN}"},
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        assert r.read() == payload


def test_artifact_meta(manager_server):
    _, url = manager_server
    _api_post(url, _TOKEN, "/api/artifacts",
              {"artifact_id": "sha256:metatest", "size_bytes": 42})

    meta = _api_get(url, _TOKEN, "/api/artifacts/sha256:metatest/meta")
    assert meta["artifact_id"] == "sha256:metatest"
    assert meta["size_bytes"] == 42

    # Non-existent → 404
    try:
        _api_get(url, _TOKEN, "/api/artifacts/sha256:nope/meta")
        pytest.fail("expected 404")
    except urllib.error.HTTPError as e:
        assert e.code == 404


def _api_put_raw(url, token, path, body):
    headers = {"Authorization": f"Bearer {token}",
               "Content-Type": "application/octet-stream"}
    req = urllib.request.Request(
        f"{url}{path}", data=body, headers=headers, method="PUT",
    )
    return urllib.request.urlopen(req, timeout=10)


def test_live_progress_adds_a_running_jobs_eta():
    from datetime import datetime, timezone

    from mlsweep._manager_db import JobRecord
    from mlsweep._manager_http import _add_live_progress
    from mlsweep._manager_state import InFlightRun, ManagerState

    state = ManagerState()
    run = InFlightRun(experiment_id="e", run_id="r", job_key=1, attempt=0, primary="w",
                      last_progress=100.0, total_steps=100)
    run.note_step(0, None, 100.0)
    run.note_step(10, None, 120.0)  # 2 s a step, 90 steps left
    state.runs[("e", "r")] = run
    job = JobRecord(run_id="r", experiment_id="e", priority=0, submit_time=datetime.now(timezone.utc),
                    command="[]", status="running")
    d: dict = {}
    _add_live_progress(d, job, state, 130.0)
    assert (d["last_step"], d["total_steps"], d["eta_seconds"]) == (10, 100, 170.0)

    # Jobs that are not running, or that the manager has no run for, get nothing.
    for other in (JobRecord(run_id="r", experiment_id="e", priority=0, submit_time=job.submit_time,
                            command="[]", status="pending"),
                  JobRecord(run_id="x", experiment_id="e", priority=0, submit_time=job.submit_time,
                            command="[]", status="running")):
        d = {}
        _add_live_progress(d, other, state, 130.0)
        assert d == {}


# ── Input checks and nested run IDs (2026-12 review) ────────────────────────────


@pytest.mark.parametrize("job", [
    {"status": "running"}, {"status": "dispatched"}, {"command": []}, {"command": ""},
    {"nodes_per_run": 0}, {"return_files": ["ok", 3]}, {"env": {"A": 1}},
])
def test_a_job_no_manager_path_could_run_is_refused(manager_server, job):
    from conftest import _api_status
    _, url = manager_server
    _api_post(url, _TOKEN, "/api/experiments", {"campaign": "test", "experiment_id": "e_bad_job"})
    status, _ = _api_status(url, _TOKEN, "POST", "/api/jobs",
                            {"run_id": "r", "experiment_id": "e_bad_job", "command": ["echo"], **job})
    assert status == 400


def test_an_experiment_field_of_the_wrong_type_is_refused(manager_server):
    from conftest import _api_status
    _, url = manager_server
    status, body = _api_status(url, _TOKEN, "POST", "/api/experiments",
                               {"campaign": "test", "experiment_id": "e_cap_bad", "max_concurrent": "many"})
    assert status == 400 and "max_concurrent" in body["error"]


def test_a_run_id_with_a_slash_works_through_the_client(manager_server):
    from mlsweep.run_sweep import manager_cancel_job, manager_get_job_logs
    _, url = manager_server
    _api_post(url, _TOKEN, "/api/experiments", {"campaign": "test", "experiment_id": "e_nested"})
    _api_post(url, _TOKEN, "/api/jobs", {"run_id": "lr/0.1 x", "experiment_id": "e_nested", "command": ["echo"]})
    manager_get_job_logs(url, _TOKEN, "e_nested", "lr/0.1 x", campaign="test")
    assert manager_cancel_job(url, _TOKEN, "lr/0.1 x", "e_nested", campaign="test") is not None
    job = _api_get(url, _TOKEN, "/api/experiments/e_nested/jobs")[0]
    assert (job["run_id"], job["status"]) == ("lr/0.1 x", "cancelled")
    assert job["finish_time"] is not None


def test_a_run_that_logged_nothing_yet_is_not_a_404(manager_server):
    _, url = manager_server
    _api_post(url, _TOKEN, "/api/experiments", {"campaign": "test", "experiment_id": "e_quiet"})
    _api_post(url, _TOKEN, "/api/jobs", {"run_id": "r", "experiment_id": "e_quiet", "command": ["echo"]})
    for what in ("logs", "metrics"):
        with _api_head_get(url, f"/api/experiments/e_quiet/jobs/r/{what}") as resp:
            assert resp.status == 200 and resp.read() == b""
            assert "logged yet" in resp.headers["X-Mlsweep-Note"]
        with pytest.raises(urllib.error.HTTPError) as err:
            _api_head_get(url, f"/api/experiments/e_quiet/jobs/nope/{what}")
        assert err.value.code == 404


def _api_head_get(url, path):
    req = urllib.request.Request(f"{url}{path}", headers={"Authorization": f"Bearer {_TOKEN}"})
    return urllib.request.urlopen(req, timeout=10)
