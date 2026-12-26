"""``mlsweep gc --downloads``: local downloads of experiments the manager no longer has.

It deletes directories under ~/.mlsweep/downloads, so what it leaves alone
matters as much as what it removes.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

from conftest import _api_get, _api_post

from mlsweep.run_sweep import DOWNLOAD_MARK

TOKEN = "test-token"
REPO_ROOT = Path(__file__).parent.parent


def _gc(url, client_dir, *args):
    env = {**os.environ, "MLSWEEP_DIR": str(client_dir)}
    return subprocess.run([sys.executable, "-m", "mlsweep", "gc", "--manager", url, "--token", TOKEN,
                           "--downloads", *args],
                          cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=60)


def _layout(tmp_path, url):
    """Downloads of a live experiment, a deleted one, a symlink and a stray file."""
    _api_post(url, TOKEN, "/api/experiments", {"campaign": "test", "experiment_id": "kept"})
    _api_post(url, TOKEN, "/api/experiments", {"campaign": "other", "experiment_id": "elsewhere"})
    client = tmp_path / "client"
    downloads = client / "downloads"
    ident = _api_get(url, TOKEN, "/api/health")["mlsweep_dir_id"]
    for name, source in (("kept", ident), ("elsewhere", ident), ("deleted", ident),
                         ("other-manager", "someone-else"), ("unmarked", None)):
        (downloads / name / "run1").mkdir(parents=True)
        (downloads / name / "run1" / "metrics.jsonl").write_text("{}\n" * 100)
        if source is not None:
            (downloads / name / DOWNLOAD_MARK).write_text(json.dumps({"manager_dir_id": source}))
    outside = tmp_path / "outside"
    (outside / "data").mkdir(parents=True)
    (downloads / "linked").symlink_to(outside)  # not the manager's: never followed
    (downloads / "notes.txt").write_text("mine")
    return client, downloads, outside


def test_downloads_dry_run_lists_only_deleted_experiments(manager_server, tmp_path):
    server, url = manager_server
    client, downloads, outside = _layout(tmp_path, url)
    r = _gc(url, client, "--json")
    assert r.returncode == 0, r.stderr
    plan = json.loads(r.stdout)
    # "elsewhere" is in another campaign, which the manager still has.
    assert [d["path"] for d in plan["local_downloads"]] == [str(downloads / "deleted")]
    assert plan["local_downloads"][0]["bytes"] == (
        len("{}\n" * 100) + (downloads / "deleted" / DOWNLOAD_MARK).stat().st_size)
    assert (downloads / "deleted").is_dir()  # a dry run deletes nothing

    text = _gc(url, client)
    assert text.returncode == 0, text.stderr
    assert "Would delete" in text.stdout and "download of a deleted experiment" in text.stdout


def test_downloads_yes_deletes_them_and_leaves_the_rest(manager_server, tmp_path):
    server, url = manager_server
    client, downloads, outside = _layout(tmp_path, url)
    r = _gc(url, client, "--yes")
    assert r.returncode == 0, r.stderr
    assert "Deleted" in r.stdout
    # Another manager's download, and one from before downloads were marked, stay.
    assert sorted(p.name for p in downloads.iterdir()) == [
        "elsewhere", "kept", "linked", "notes.txt", "other-manager", "unmarked"]
    assert (outside / "data").is_dir()
    assert (downloads / "kept" / "run1" / "metrics.jsonl").exists()


def test_downloads_without_a_downloads_dir_is_fine(manager_server, tmp_path):
    server, url = manager_server
    r = _gc(url, tmp_path / "empty-client", "--json")
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["local_downloads"] == []
