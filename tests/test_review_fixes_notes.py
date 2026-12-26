"""Regression tests for the notes, terminals and themes review fixes."""

from __future__ import annotations

import http.server
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import ClassVar

import pytest
from campaign_helpers import call
from conftest import _start_manager, _teardown_manager

from mlsweep import _notes, _notes_blocks, _notes_git, _notes_lint, _sessions, _themes
from mlsweep.notes_cli import _rel_in

PNG = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4"
       b"\x89\x00\x00\x00\rIDATx\x9cc\xf8\xcf\xc0\xf0\x1f\x00\x05\x00\x01\xff\x89\x99=\x1d\x00\x00\x00\x00IEND"
       b"\xaeB`\x82")


def _git(repo: Path, *args: str, env: dict[str, str] | None = None, check: bool = True,
         stdin: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                          check=check, env=env, input=stdin)


def _isolated_env(tmp: Path) -> dict[str, str]:
    """git with no global or system config, so the user's own helpers stay out."""
    empty = tmp / "empty-gitconfig"
    empty.write_text("")
    return {**os.environ, "GIT_CONFIG_GLOBAL": str(empty), "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_TERMINAL_PROMPT": "0"}


def _fake_clone(ws: Path, url: str) -> Path:
    dest = ws / "notes"
    dest.mkdir(parents=True)
    _git(dest, "init", "-q")
    _git(dest, "remote", "add", "origin", url)
    return dest


URL = "http://127.0.0.1:1/notes.git"


# ── 1. the token file and .git/config are never followed out of the workspace ──


def test_a_symlinked_token_file_is_replaced_not_followed(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    dest = _fake_clone(ws, URL)
    victim = tmp_path / "authorized_keys"
    victim.write_text("ssh-ed25519 KEEP\n")
    (dest / ".git" / _notes_git.TOKEN_FILE).symlink_to(victim)
    assert _notes_git.update_clone(dest, URL, token="tok", within=ws)
    assert victim.read_text() == "ssh-ed25519 KEEP\n"
    tok = dest / ".git" / _notes_git.TOKEN_FILE
    assert not tok.is_symlink() and tok.read_text() == "tok"
    assert (tok.stat().st_mode & 0o777) == 0o600
    assert not [p for p in (dest / ".git").iterdir() if p.name.endswith(".tmp")]


def test_a_symlinked_git_dir_or_config_is_refused(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    real = _fake_clone(tmp_path / "elsewhere", URL)
    ws.mkdir()
    (ws / "notes").symlink_to(real)
    assert not _notes_git.update_clone(ws / "notes", URL, token="tok", within=ws)
    assert not (real / ".git" / _notes_git.TOKEN_FILE).exists()

    dest = _fake_clone(tmp_path / "ws2", URL)
    outside = tmp_path / "outside-config"
    outside.write_text((dest / ".git" / "config").read_text())
    (dest / ".git" / "config").unlink()
    (dest / ".git" / "config").symlink_to(outside)
    before = outside.read_text()
    assert not _notes_git.update_clone(dest, URL, token="tok", within=tmp_path / "ws2")
    assert outside.read_text() == before


def test_a_new_clone_is_made_privately_and_renamed_in(tmp_path: Path) -> None:
    src = tmp_path / "src"
    _notes_git.init_repo(src, name="me", email="m@x")
    ws, staging = tmp_path / "mlsweep" / "workspace", tmp_path / "mlsweep"
    ws.mkdir(parents=True)
    # A stray link where the clone goes is replaced, and its target left alone.
    target = tmp_path / "target"
    target.mkdir()
    (ws / "notes").symlink_to(target)
    _notes_git.clone_repo(str(src), ws / "notes", token="tok", name="sandbox", within=ws, staging=staging)
    assert not (ws / "notes").is_symlink() and (ws / "notes" / "README.md").is_file()
    assert list(target.iterdir()) == []
    assert (ws / "notes" / ".git" / _notes_git.TOKEN_FILE).read_text() == "tok"
    assert not [p for p in staging.iterdir() if p.name.startswith(".notes-clone-")]


# ── 2. the credential helper answers only for the manager ──────────────────────


def test_the_credential_helper_is_scoped_and_old_entries_migrate(tmp_path: Path) -> None:
    env = _isolated_env(tmp_path)
    ws = tmp_path / "workspace"
    dest = _fake_clone(ws, URL)
    # What earlier versions wrote: helpers for every URL.
    _git(dest, "config", "--add", "credential.helper", "")
    _git(dest, "config", "--add", "credential.helper", _notes_git._CREDENTIAL_HELPER)
    _git(dest, "config", "--add", "credential.helper", "mine")
    assert _notes_git.update_clone(dest, URL, token="s3cret", within=ws)
    assert _git(dest, "config", "--get-all", "credential.helper", env=env).stdout.split() == ["mine"]
    _git(dest, "config", "--unset-all", "credential.helper", env=env)

    def fill(url: str) -> str:
        return _git(dest, "credential", "fill", env=env, check=False, stdin=f"url={url}\n\n").stdout

    assert "password=s3cret" in fill(URL)
    assert "s3cret" not in fill("https://github.com/someone/notes.git")
    # Running it again leaves one scoped pair.
    assert _notes_git.update_clone(dest, URL, token="s3cret", within=ws)
    assert _git(dest, "config", "--get-all", _notes_git.credential_scope(URL), env=env).stdout.count("\n") == 2


# ── 3. a tools link never binds the whole home or mlsweep dir ──────────────────


def test_a_tools_link_into_a_protected_folder_binds_only_the_file(tmp_path: Path) -> None:
    mdir = tmp_path / "home" / ".mlsweep"
    mdir.mkdir(parents=True)
    script = tmp_path / "home" / "foo.sh"
    script.write_text("#!/bin/sh\n")
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "foo").symlink_to(script)
    (tools / "token").symlink_to(mdir)
    pl = _sessions.plan(_sessions.Config(tools=[str(tools)]), mlsweep_dir=mdir)
    assert str(tmp_path / "home") not in pl.binds and str(mdir) not in pl.binds
    assert str(script) in pl.binds
    assert any("foo" in p and "only" in p for p in pl.problems)
    assert any(str(mdir) in p for p in pl.problems)


def test_a_tools_link_to_a_file_in_the_real_home_binds_only_that_file(tmp_path: Path) -> None:
    # A child with its own HOME, so the real home is never involved.
    home = tmp_path / "h"
    (home / ".local" / "bin").mkdir(parents=True)
    (home / "foo.sh").write_text("#!/bin/sh\n")
    (home / ".local" / "bin" / "foo").symlink_to(home / "foo.sh")
    code = ("import json; from mlsweep import _sessions as s; "
            f"p = s.plan(s.Config(tools=[{str(home / '.local' / 'bin')!r}])); "
            "print(json.dumps([p.binds, p.problems]))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env={**os.environ, "HOME": str(home)}).stdout
    binds, probs = json.loads(out)
    assert str(home) not in binds and "/" not in binds
    assert str(home / "foo.sh") in binds and probs


def test_the_bashrc_is_not_written_through_a_link(tmp_path: Path) -> None:
    target = tmp_path / "host-profile"
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / ".bashrc").symlink_to(target)
    _sessions._write_bashrc(tmp_path / "ws")
    assert not target.exists()


# ── 4. a theme whose var()s explode is refused quickly ─────────────────────────


def _exploding_theme(levels: int = 30) -> str:
    lines = [":root {"]
    lines += [f"  --v{i}: var(--v{i + 1}) var(--v{i + 1});" for i in range(levels)]
    lines.append(f"  --v{levels}: #fff; --text: var(--v0); }}")
    return "\n".join(lines)


def test_a_pathological_theme_is_refused_quickly() -> None:
    css = _exploding_theme()
    t = time.monotonic()
    found = _themes.problems(css)
    with pytest.raises(_themes.ThemeError):
        _themes.check(css)
    assert time.monotonic() - t < 1.0
    assert any("var()" in p for p in found)


def test_var_resolution_still_follows_fallbacks_and_cycles() -> None:
    v = {"--a": "var(--b)", "--b": "var(--missing, #123456)", "--c": "var(--d)", "--d": "var(--c, red)"}
    assert _themes._resolve("var(--a)", v) == "#123456"
    assert _themes._resolve("var(--c, blue)", v) in ("red", "blue")


# ── 5 and 6. theme checks: no probing of unsaved images; readable whites ──────


class _Redirector(http.server.BaseHTTPRequestHandler):
    hits: ClassVar[list[str]] = []

    def do_GET(self):
        self.hits.append(self.path)
        if self.path == "/away":
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/a.png")
            self.end_headers()
            return
        self.send_response(200 if self.path == "/a.png" else 404)
        self.end_headers()
        self.wfile.write(PNG if self.path == "/a.png" else b"")

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def mgr(tmp_path_factory):
    root = tmp_path_factory.mktemp("themes-fix")
    proc, server, _ = _start_manager(root)
    try:
        yield server
    finally:
        _teardown_manager(proc)


def test_checking_unsaved_images_tells_nothing_and_fetches_nothing(mgr, tmp_path) -> None:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Redirector)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        site = f"http://127.0.0.1:{server.server_port}"
        real = tmp_path / "real.png"
        real.write_bytes(PNG)
        css = (f'a {{ background: url("{tmp_path}/none.png"), url("{real}"), url("/etc/shadow"), '
               f'url({site}/a.png); }}')
        status, body = call(mgr, "POST", "/api/themes/check", {"css": css})
        assert status == 200 and len(body["image_problems"]) == 4
        assert {p.split(": ", 1)[1] for p in body["image_problems"]} == {_manager_themes_unsaved()}
        assert _Redirector.hits == []

        # A saved theme's images are fetched, and a redirect to loopback is refused.
        css = f"a {{ background: url({site}/away); }}"
        status, body = call(mgr, "PUT", "/api/themes/redir", {"css": css})
        assert status == 200 and "private address" in body["image_problems"][0]
        assert _Redirector.hits == ["/away"]
        status, body = call(mgr, "POST", "/api/themes/check", {"name": "redir"})
        assert "private address" in body["image_problems"][0]

        status, body = call(mgr, "POST", "/api/themes/check", {"css": _exploding_theme()})
        assert status == 200 and body["problems"] and body["contrast"] == []
        assert call(mgr, "PUT", "/api/themes/boom", {"css": _exploding_theme()})[0] == 400
    finally:
        server.shutdown()
        server.server_close()


def _manager_themes_unsaved() -> str:
    from mlsweep._manager_themes import UNSAVED_IMAGE
    return UNSAVED_IMAGE


def test_ansi_whites_are_checked_and_every_bundled_theme_passes() -> None:
    checked = {fg for fg, *_ in _themes.PAIRS}
    assert {"--ansi-white", "--ansi-bright-white"} <= checked
    for path in sorted(_themes.BUILTIN_DIR.glob("*.css")):
        bad = [(c.appearance, c.fg, c.ratio) for c in _themes.check(path.read_text()) if not c.ok]
        assert bad == [], path.name


# ── 8. CLI paths are relative to where you are ─────────────────────────────────


def test_paths_from_a_subfolder_are_relative_to_it(tmp_path: Path) -> None:
    root = tmp_path / "notes"
    (root / "proj").mkdir(parents=True)
    (root / "proj" / "a.md").write_text("x")
    here = root / "proj"
    assert _rel_in(root, "a.md", here) == "proj/a.md"
    assert _rel_in(root, "b.md", here) == "proj/b.md"          # does not exist yet
    assert _rel_in(root, "../top.md", here) == "top.md"
    assert _rel_in(root, ".hidden/x.md", here) == "proj/.hidden/x.md"
    assert _rel_in(root, "proj/b.md", tmp_path) == "proj/b.md"  # outside: relative to the root
    assert _rel_in(root, str(root / "proj" / "c.md"), tmp_path) == "proj/c.md"


# ── 9. relative links survive any file name ─────────────────────────────────────


@pytest.mark.parametrize("name", ["C# tips.md", "what?.md", "100% done.md", "my note.md",
                                  "résumé 日本.md", "x%20y.md", "(a) [b].md"])
def test_relative_href_round_trips(name: str) -> None:
    href = _notes.relative_href("dir/src.md", f"other/{name}")
    assert _notes.parse_href(href) == (f"../other/{name}", "")


# ── 10. a chart's x key is never mixed with steps ──────────────────────────────


def test_rows_without_the_x_key_are_skipped() -> None:
    rows = [{"step": 1, "loss": 1.0}, {"step": 2, "loss": 0.9, "tokens": 5000}, {"step": 3, "loss": 0.8}]
    assert _notes_blocks._extract(rows, "tokens", "loss", None, None) == [(5000.0, 0.9)]
    assert _notes_blocks._extract(rows[:1], "tokens", "loss", None, None) == []
    assert len(_notes_blocks._extract(rows, "step", "loss", None, None)) == 3


# ── 11. metric names may hold @ ────────────────────────────────────────────────


def test_metric_names_with_at_can_be_cited() -> None:
    p = _notes_blocks.parse_evidence_ref
    assert p("mlsweep:e/r/val/nll@r5") == ("e", "r", "val/nll@r5", "final")
    assert p("e/r/val/nll@r5@200") == ("e", "r", "val/nll@r5", "200")
    assert p("e/r/loss@50%") == ("e", "r", "loss", "50%")
    assert p("e/r/loss@MAX") == ("e", "r", "loss", "max")


# ── 12. lint reads 1.2M, 5k and 42% ─────────────────────────────────────────────


@pytest.mark.parametrize("text, logged, stale", [
    ("1.2M", 1_234_567, False), ("1.2M", 2_000_000, True), ("5k", 5012, False), ("5k", 9000, True),
    ("42%", 0.42, False), ("42%", 42.0, False), ("42%", 0.61, True), ("0.42", 0.4234, False),
    ("2.3x", 9.0, False), ("about 3", 9.0, False),
])
def test_lint_reads_suffixed_and_percent_numbers(tmp_path: Path, text: str, logged: float, stale: bool) -> None:
    ref = "real/run_a/loss@2"
    (tmp_path / "n.md").write_text(f"See [{text}](mlsweep:{ref}).\n")
    res = _notes_lint.lint(tmp_path, known_experiments={"real"}, known_runs={"run_a": ["real"]},
                           evidence={ref: {"ok": True, "ref": ref, "value": logged, "step": 2}})
    found = [f for f in res["findings"] if f["kind"] == "stale-evidence"]
    assert bool(found) == stale


def test_the_review_prompt_does_not_contradict_itself(tmp_path: Path) -> None:
    (tmp_path / "n.md").write_text("hi\n")
    text = _notes_lint.review_prompt(tmp_path, _notes_lint.lint(tmp_path), "2026-01-01")
    assert "lint does not check numbers" not in text
    assert "evidence numbers not checked" in text
