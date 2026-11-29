"""POST /api/jobs/{run_id}/reschedule: which GPUs a pin takes, and what it refuses.

test_gpu_pool.py covers moving a run to another worker and a pin past the
jobs-per-GPU cap.  Here a running run is pinned back to its own worker, where
its own GPUs count as free, and the request's validation is checked.
"""

import json

import pytest

from cluster_harness import Cluster, wait_until


@pytest.fixture
def cluster(tmp_path):
    made = []

    def make(workers):
        c = Cluster(tmp_path, workers)
        made.append(c)
        return c

    yield make
    for c in made:
        c.close()


def _gpus(c, eid, rid):
    return json.loads(c.job(eid, rid)["dispatched_gpu_ids"])


def _reschedule(c, eid, rid, body):
    return c.status_code("POST", f"/api/jobs/{rid}/reschedule?experiment_id={eid}", body)


def test_a_run_pinned_to_its_own_worker_counts_its_own_gpus_as_free(cluster):
    c = cluster([{"devices": [0, 1], "jobs": 1}])
    wid = c.worker_ids[0]
    eid = c.experiment("own")
    c.submit(eid, "other", 30, gpus=1)
    wait_until(lambda: c.job(eid, "other")["status"] == "running", 15, "other to start")
    c.submit(eid, "r", 30, gpus=1)
    wait_until(lambda: c.job(eid, "r")["status"] == "running", 15, "r to start")
    assert (_gpus(c, eid, "other"), _gpus(c, eid, "r")) == ([0], [1])

    # No GPUs named: the pin fills with the least busy.  GPU 1 is busy only with
    # r itself, which is about to be requeued, so it is the free one.
    resp = c.post(f"/api/jobs/r/reschedule?experiment_id={eid}", {"worker_id": wid})
    assert resp["requeued"] and resp["pinned"] == {"worker_id": wid, "gpus": [1]}
    wait_until(lambda: c.starts(eid)["r"] == 2 and c.job(eid, "r")["status"] == "running", 15,
               "r to restart")
    assert _gpus(c, eid, "r") == [1]
    for rid in ("other", "r"):
        c.cancel(eid, rid)


def test_reschedule_validates_its_request(cluster):
    c = cluster([{"devices": [0], "jobs": 1}])
    wid = c.worker_ids[0]
    eid = c.experiment("bad")
    c.submit(eid, "r", 30, gpus=1)
    c.submit(eid, "two", 30, gpus=2)
    c.submit(eid, "multi", 30, gpus=1, nodes_per_run=2)

    assert _reschedule(c, eid, "r", {"worker_id": 7}) == 400
    assert _reschedule(c, eid, "r", {"worker_id": wid, "gpus": "0"}) == 400
    assert _reschedule(c, eid, "r", {"worker_id": wid, "gpus": [True]}) == 400
    assert _reschedule(c, eid, "r", {"gpus": [0]}) == 400  # GPUs need a worker
    assert _reschedule(c, eid, "nope", {}) == 404
    assert _reschedule(c, eid, "multi", {"worker_id": wid}) == 400
    assert _reschedule(c, eid, "r", {"worker_id": wid, "gpus": [5]}) == 400  # not in the pool
    # The worker has one GPU, and "two" needs two.
    assert _reschedule(c, eid, "two", {"worker_id": wid}) == 400
    assert _reschedule(c, eid, "r", {"worker_id": wid, "gpus": [0, 0]}) == 200  # duplicates collapse
    for rid in ("r", "two", "multi"):
        c.cancel(eid, rid)
