"""Regression tests for the CLI review fixes (run, watch, fetch --wait, ctl, sweeps, lint, completion)."""

import contextlib
import http.server
import io
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from campaign_helpers import TOKEN, ok, seed, shared_manager, uid

from mlsweep import ctl, run_sweep
from mlsweep._sweep import generate_variations, validate_options
from mlsweep._sweep_eval import _load_here

REPO_ROOT = Path(__file__).parent.parent
_ENV = {k: v for k, v in os.environ.items() if k not in ("MLSWEEP_CAMPAIGN", "MLSWEEP_CONTEXT")}


@pytest.fixture(scope="module")
def mgr(tmp_path_factory):
    yield from shared_manager(tmp_path_factory, "review_cli")


def _cli(*argv, env=None, cwd=REPO_ROOT, timeout=120):
    return subprocess.run([sys.executable, "-m", "mlsweep", *argv], capture_output=True, text=True, check=False,
                          cwd=cwd, timeout=timeout, env={**_ENV, **(env or {})})


def _conn(server):
    return ["--manager", server.url, "--token", TOKEN, "--campaign", "test"]


def _sweep_file(tmp_path, options='{".lr": {"values": [1, 2], "flags": "--lr"}}'):
    path = tmp_path / "s.py"
    path.write_text(f'DESCRIPTION = "t"\nCOMMAND = ["echo"]\nOPTIONS = {options}\n')
    return path


# ── 1. run: only args after -- reach the runs; unknown flags are errors ──────


def test_run_refuses_an_unknown_flag_before_the_double_dash(tmp_path):
    sweep = _sweep_file(tmp_path)
    r = _cli("run", str(sweep), "--dryrun", "--campaign", "test", "--", "--lr", "1",
             env={"MLSWEEP_DIR": str(tmp_path / "home")})
    assert r.returncode == 2, r.stdout + r.stderr
    assert "--dryrun" in r.stderr


def test_run_passes_only_what_follows_the_double_dash(tmp_path):
    sweep = _sweep_file(tmp_path)
    r = _cli("run", str(sweep), "--dry-run", "--json", "--campaign", "test", "--", "--steps", "5",
             env={"MLSWEEP_DIR": str(tmp_path / "home")})
    assert r.returncode == 0, r.stderr
    runs = json.loads(r.stdout)["runs"]
    assert [run["command"] for run in runs] == [["echo", "--lr", "1", "--steps", "5"],
                                                ["echo", "--lr", "2", "--steps", "5"]]


# ── 4. live writer flags need --stream ──────────────────────────────────────


@pytest.mark.parametrize("flag", [["--wandb-project", "p"], ["--wandb-entity", "e"], ["--tensorboard-dir", "tb"]])
def test_writer_flags_without_stream_are_refused(tmp_path, flag):
    sweep = _sweep_file(tmp_path)
    r = _cli("run", str(sweep), "--dry-run", "--campaign", "test", *flag,
             env={"MLSWEEP_DIR": str(tmp_path / "home")})
    assert r.returncode == 2
    assert "--stream" in r.stderr and "mlsweep export" in r.stderr


# ── 2. repeated subdim keys with skip rules ─────────────────────────────────


def test_repeated_monotonic_subdim_with_different_values_is_refused():
    opts = {".opt": {".adam": {".lr": {"values": [1, 2], "flags": "--lr", "monotonic": "increasing"}},
                     ".sgd": {".lr": {"values": [3, 4], "flags": "--lr", "monotonic": "increasing"}}}}
    with pytest.raises(ValueError, match=r"\.lr appears at \.opt\.adam\.lr and \.opt\.sgd\.lr"):
        validate_options(opts)


def test_repeated_subdim_is_fine_without_rules_or_with_the_same_rule():
    plain = {".opt": {".adam": {".lr": {"values": [1, 2], "flags": "--lr"}},
                      ".sgd": {".lr": {"values": [3, 4], "flags": "--lr"}}}}
    validate_options(plain)
    same = {".opt": {".adam": {".lr": {"values": [1, 2], "flags": "--lr", "monotonic": "increasing"}},
                     ".sgd": {".lr": {"values": [1, 2], "flags": "--lr", "monotonic": "increasing"}}}}
    validate_options(same)


def test_lint_reports_the_repeated_rule(tmp_path):
    sweep = _sweep_file(tmp_path, '{".opt": {".a": {".lr": {"values": [1], "flags": "--lr", "singular": True}}, '
                                  '".b": {".lr": {"values": [2], "flags": "--lr"}}}}')
    r = _cli("lint", str(sweep))
    assert r.returncode != 0
    assert "appears at .opt.a.lr and .opt.b.lr" in r.stdout + r.stderr


# ── 9. int_uniform samples without replacement ──────────────────────────────


def test_int_uniform_never_repeats_a_value():
    for _ in range(20):
        opts = {".n": {"distribution": "int_uniform", "min": 1, "max": 3, "samples": 3, "flags": "--n"}}
        validate_options(opts)
        assert sorted(opts[".n"]["_values"]) == [1, 2, 3]


def test_int_uniform_with_more_samples_than_values_is_refused(tmp_path):
    opts = {".n": {"distribution": "int_uniform", "min": 1, "max": 3, "samples": 4, "flags": "--n"}}
    with pytest.raises(ValueError, match="only 3 distinct values"):
        validate_options(opts)
    sweep = _sweep_file(tmp_path, '{".n": {"distribution": "int_uniform", "min": 1, "max": 3, '
                                  '"samples": 4, "flags": "--n"}}')
    r = _cli("lint", str(sweep))
    assert r.returncode != 0 and "only 3 distinct values" in r.stdout + r.stderr


# ── 10. child name tokens go to the parent that introduced them ─────────────


def test_child_tokens_attach_to_their_own_parent():
    opts = {".a": {".x": {".lr": {"values": [1], "flags": "--lr"}}, ".y": {}},
            ".b": {".p": {".wd": {"values": [3], "flags": "--wd"}}}}
    validate_options(opts)
    names = [v["name"] for v in generate_variations("s", opts)]
    assert names == ["s_ax.lr1_bp.wd3", "s_ay_bp.wd3"]


def test_single_parent_names_are_unchanged():
    opts = {".opt": {".adam": {".lr": {"values": [1, 2], "flags": "--lr"}}, ".sgd": {}},
            ".bs": {"values": [8], "flags": "--bs"}}
    validate_options(opts)
    assert [v["name"] for v in generate_variations("s", opts)] == [
        "s_optadam.lr1_bs8", "s_optadam.lr2_bs8", "s_optsgd_bs8"]


# ── 3. fetch --wait / best --wait stop on what `mlsweep wait` stops on ──────


def test_fetch_wait_stops_when_the_manager_is_unreachable(tmp_path):
    r = _cli("fetch", "--experiment", "e", "--wait", "--manager", "http://127.0.0.1:9", "--token", "t",
             "--campaign", "test", env={"MLSWEEP_DIR": str(tmp_path)}, timeout=60)
    assert r.returncode == 1


def test_best_wait_stops_on_a_refused_token(mgr, tmp_path):
    eid = seed(mgr, "test")
    r = _cli("best", "--experiment", eid, "--wait", "--manager", mgr.url, "--token", "wrong",
             "--campaign", "test", env={"MLSWEEP_DIR": str(tmp_path)}, timeout=60)
    assert r.returncode == 1


def _json_server(routes):
    """A local HTTP server answering GET *path* (query dropped) with ``routes[path]``, else 404."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = routes.get(self.path.split("?", 1)[0])
            payload = json.dumps(body if body is not None else {"error": "not found"}).encode()
            self.send_response(200 if body is not None else 404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def test_wait_until_settled_returns_on_a_manager_pause():
    server, url = _json_server({
        "/api/experiments/e/jobs": [{"run_id": "r1", "status": "pending"}],
        "/api/experiments/e": {"experiment_id": "e", "status": "paused",
                               "controls": {"note": "METRIC_CHECK: loss is NaN"}},
    })
    try:
        with contextlib.redirect_stderr(io.StringIO()) as err:
            assert run_sweep._wait_until_settled(url, "t", "e", interval=0) is True
    finally:
        server.shutdown()
    assert "loss is NaN" in err.getvalue()


# ── 5. a timed-out submit is checked before it is called a failure ──────────


def test_confirm_submitted_finds_a_sweep_that_landed(mgr):
    eid = seed(mgr, "test")
    exp = run_sweep.confirm_submitted(mgr.url, TOKEN, eid, "test", ["r1", "r2"], tries=1, delay=0)
    assert exp and exp["experiment_id"] == eid
    assert run_sweep.confirm_submitted(mgr.url, TOKEN, eid, "test", ["r1", "r9"], tries=2, delay=0) is None
    assert run_sweep.confirm_submitted(mgr.url, TOKEN, uid("none"), "test", [], tries=1, delay=0) is None


# ── 6. watch: only failures fail; a cut-off stream is an error ──────────────


class _FakeStream:
    def __init__(self, events):
        self._events = events

    def __call__(self, url, token, timeout=None):
        return self

    def connect(self):
        pass

    def iter_events(self):
        yield from self._events

    def close(self):
        pass


def _watch(mgr, eid, events):
    with pytest.raises(SystemExit) as exc, contextlib.redirect_stdout(io.StringIO()):
        run_sweep._watch_cmd([eid, *_conn(mgr)], connect=_FakeStream(events))
        raise SystemExit(0)
    return exc.value.code


def test_watch_does_not_count_pruned_or_cancelled_runs_as_failures(mgr):
    eid = seed(mgr, "test")
    events = [{"type": "job_done", "run_id": "a", "success": False, "status": "pruned"},
              {"type": "job_done", "run_id": "b", "success": False, "status": "cancelled"},
              {"type": "job_done", "run_id": "c", "success": False, "status": "xfailed"},
              {"type": "experiment_done"}]
    assert _watch(mgr, eid, events) == 0
    assert _watch(mgr, eid, [{"type": "job_done", "run_id": "a", "success": False},
                             {"type": "experiment_done"}]) == 1


def test_watch_fails_when_the_stream_ends_early(mgr):
    eid = seed(mgr, "test")
    assert _watch(mgr, eid, [{"type": "job_started", "run_id": "a"}]) == 1


# ── 7. the --json contract for move/purge and code ──────────────────────────


def test_move_refused_by_the_manager_is_one_error_object(mgr, tmp_path):
    eid = seed(mgr, "test")
    r = _cli("move", eid, "r2", "--to", uid("absent"), "--json", *_conn(mgr), env={"MLSWEEP_DIR": str(tmp_path)})
    assert r.returncode == 1
    out = json.loads(r.stdout)
    assert out["exit_code"] == 1 and out["error"]


@pytest.mark.parametrize("argv", [["code", "diff", "a", "b"], ["code", "e", "--uncommitted"],
                                  ["code", "e", "train.py"]], ids=" ".join)
def test_code_verbs_without_json_refuse_json_up_front(argv, tmp_path):
    r = _cli(*argv, "--json", "--manager", "http://127.0.0.1:9", "--token", "t",
             env={"MLSWEEP_DIR": str(tmp_path)})
    assert r.returncode == 2
    out = json.loads(r.stdout)
    assert out["exit_code"] == 2 and "JSON" in out["error"]


# ── 11. cancel / retry with unknown run IDs ─────────────────────────────────


@pytest.mark.parametrize("verb", ["cancel", "retry"])
def test_unknown_run_ids_fail_before_anything_changes(mgr, tmp_path, verb):
    eid = seed(mgr, "test")
    r = _cli(verb, eid, "r1", "nope", *_conn(mgr), env={"MLSWEEP_DIR": str(tmp_path)})
    assert r.returncode == 1
    assert "nope" in r.stdout + r.stderr
    jobs = {j["run_id"]: j["status"] for j in ok(mgr, "GET", f"/api/experiments/{eid}/jobs?campaign=test")}
    assert jobs["r1"] == "pending"


# ── 12. export wandb stops polling a manager that forgot the export ─────────


def _export_server():
    class Handler(http.server.BaseHTTPRequestHandler):
        def _send(self, status, body):
            payload = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self._send(202, {"export_id": "x1", "total": 1, "scope_label": "e"})

        def do_GET(self):
            self._send(404, {"error": "no such export"})

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_export_wandb_gives_up_on_a_404(tmp_path):
    server = _export_server()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        r = _cli("export", "wandb", "--experiment", "e", "--project", "p", "--manager", url, "--token", "t",
                 env={"MLSWEEP_DIR": str(tmp_path)}, timeout=60)
    finally:
        server.shutdown()
    assert r.returncode == 1
    assert "no longer knows" in r.stdout + r.stderr


# ── 13. logs --follow notices a log that started over ───────────────────────


def test_follow_log_prints_growth_and_marks_a_restart():
    assert ctl.follow_log("a\nb\n", "a\nb\nc\n") == "c\n"
    assert ctl.follow_log("a\nb\n", "a\nb\n") == ""
    restarted = ctl.follow_log("old line one\nold line two\n", "new\n")
    assert restarted.endswith("new\n") and "started over" in restarted
    # Same length or longer, but different: still a restart.
    assert "started over" in ctl.follow_log("aaaa\n", "bbbbbbbb\n")
    assert ctl.follow_log("", "x\n") == "x\n"


# ── 14. lint of several folders doesn't reuse a sibling helper ──────────────


def test_each_folder_gets_its_own_helper_module(tmp_path):
    paths = []
    for name in ("a", "b"):
        d = tmp_path / name
        d.mkdir()
        (d / "_reviewfix_common.py").write_text(f"V = {name!r}\n")
        (d / "s.py").write_text('from _reviewfix_common import V\nDESCRIPTION = "x"\nCOMMAND = ["echo"]\n'
                                'OPTIONS = {".v": {"values": [V], "flags": "--v"}}\n')
        paths.append(str(d / "s.py"))
    try:
        loaded = _load_here(paths, True)
        assert [x.module.V for x in loaded] == ["a", "b"]
    finally:
        sys.modules.pop("_reviewfix_common", None)
        for p in paths:
            folder = str(Path(p).parent)
            while folder in sys.path:
                sys.path.remove(folder)


# ── 15. completion's subcommands match the real commands ────────────────────


def _help(cmd):
    from mlsweep.cli import main

    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        try:
            main([cmd, "--help"])
        except SystemExit:
            pass
    return out.getvalue()


def _real_subcommands(cmd):
    text = _help(cmd)
    if cmd == "notes":
        found = []
        for line in text.splitlines():
            for part in line.split(" | ") if line.startswith("  ") and not line.startswith("   ") else []:
                if m := re.match(r"\s*([a-z][a-z-]*)\b", part):
                    found.append(m.group(1))
        return set(found)
    usage = text.split("\n\n", 1)[0]
    usage = re.sub(r"--?[\w-]+ \{[^}]*\}", "", usage)  # an option's choices are not subcommands
    m = re.search(r"\{([\w,-]+)\}", usage)
    if not m:
        return set()
    aliases = {a.strip() for group in re.findall(r"^\s{4}[\w-]+ \(([^)]*)\)", text, re.MULTILINE) for a in group.split(",")}
    return set(m.group(1).split(",")) - aliases


def test_completion_subcommands_match_the_commands():
    from mlsweep._completion import _SUBCOMMANDS, COMMANDS

    for cmd in COMMANDS:
        if cmd in ("help", "docs"):
            continue
        real = _real_subcommands(cmd)
        if cmd in _SUBCOMMANDS or real:
            assert set(_SUBCOMMANDS.get(cmd, ())) == real, cmd
