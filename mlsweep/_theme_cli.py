"""`mlsweep theme`: the dashboard's themes on the manager.

    mlsweep theme [ls]               the themes, and which one the manager uses
    mlsweep theme guide              what a theme can set, and how
    mlsweep theme show NAME          a theme's CSS
    mlsweep theme save NAME FILE     save FILE (- for stdin) as theme NAME
    mlsweep theme image NAME FILE    upload a background image for saved theme NAME (--rm removes it)
    mlsweep theme check NAME|FILE    contrast of text and lines under a theme
    mlsweep theme set NAME           make NAME the manager's theme
    mlsweep theme rm NAME            delete saved theme NAME

See ``_themes`` for what a theme is.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote

_NO_ROUTE = "this manager runs an older mlsweep without themes"
_ACTIONS = ("ls", "guide", "show", "save", "image", "check", "set", "rm")


def _print_contrast(rows: list[dict[str, Any]], only_low: bool) -> None:
    from mlsweep._colors import _DIM, _GREEN, _RED, _RESET

    for appearance in ("light", "dark"):
        mine = [r for r in rows if r["appearance"] == appearance and (not only_low or not r["ok"])]
        if not mine:
            continue
        print(f"{appearance}:")
        for r in mine:
            ratio = "  ?  " if r["ratio"] is None else f"{r['ratio']:5.2f}"
            mark = f"{_GREEN}ok {_RESET}" if r["ok"] else f"{_RED}LOW{_RESET}"
            print(f"  {mark} {ratio} (need {r['need']:g})  {r['fg']} on {r['bg']}  {_DIM}{r['what']}{_RESET}")


def main(argv: list[str]) -> None:
    from mlsweep._jsonout import emit
    from mlsweep.run_sweep import (
        _add_connection_args,
        _http_request,
        _manager_token,
        check_response,
    )

    ap = argparse.ArgumentParser(
        prog="mlsweep theme",
        description="The dashboard's themes: list, save, check and choose them. "
                    "`mlsweep theme guide` says what a theme can set.")
    ap.add_argument("action", nargs="?", default="ls", choices=_ACTIONS)
    ap.add_argument("name", nargs="?", help="a theme name (for check, a theme name or a CSS file)")
    ap.add_argument("file", nargs="?", help="for save: a CSS file, or - for stdin; for image: an image file")
    ap.add_argument("--rm", action="store_true", help="with image: remove the theme's image")
    ap.add_argument("--json", action="store_true", dest="as_json")
    _add_connection_args(ap)
    args = ap.parse_args(argv)

    if args.action == "guide":
        from mlsweep._themes import guide
        print(guide(), end="")
        return
    if args.action not in ("ls",) and not args.name:
        ap.error(f"{args.action} needs a theme name")

    manager, token = _manager_token(args)

    def call(method: str, path: str, **kw: Any) -> Any:
        status, resp = _http_request(method, f"{manager}{path}", token, quiet=True, **kw)
        check_response(status, resp, manager, missing=_NO_ROUTE)
        return resp

    name = quote(args.name or "", safe="")
    if args.action == "ls":
        resp = call("GET", "/api/themes")
        if args.as_json:
            emit(resp)
            return
        for t in resp["themes"]:
            mark = "*" if t["name"] == resp["active"] else " "
            notes = [w for w, on in (("built-in", t["builtin"]), ("image", t.get("image"))) if on]
            print(f"  {mark} {t['name']}" + (f"  ({', '.join(notes)})" if notes else ""))
        print(f"  (* = the manager's theme; saved themes are in {resp['dir']} on the manager)")
        return

    if args.action == "show":
        resp = call("GET", f"/api/themes/{name}")
        if args.as_json:
            emit(resp)
        else:
            print(resp["css"], end="" if resp["css"].endswith("\n") else "\n")
        return

    if args.action == "save":
        if not args.file:
            ap.error("save needs a CSS file (or - for stdin)")
        css = sys.stdin.read() if args.file == "-" else Path(args.file).read_text(encoding="utf-8")
        resp = call("PUT", f"/api/themes/{name}", json_data={"css": css})
        if args.as_json:
            emit(resp)
            return
        print(f"Saved theme {args.name}.  `mlsweep theme set {args.name}` switches the manager to it.")
        for p in resp.get("image_problems", []):
            print(f"Image not shown: {p}")
        if resp.get("low_contrast"):
            print("Low contrast (`mlsweep theme check` lists every pair):")
            _print_contrast(resp["low_contrast"], only_low=True)
        return

    if args.action == "image":
        if args.rm:
            resp = call("DELETE", f"/api/themes/{name}/image")
            if args.as_json:
                emit(resp)
            else:
                print(f"Removed theme {args.name}'s image.")
            return
        if not args.file:
            ap.error("image needs an image file (or --rm)")
        with open(args.file, "rb") as f:
            data = f.read()
        resp = call("PUT", f"/api/themes/{name}/image", data=data, timeout=120)
        if args.as_json:
            emit(resp)
            return
        print(f"Theme {args.name} has a {resp['image']} image ({resp['bytes']:,} bytes).  "
              "Its CSS shows it with var(--theme-background-image).")
        return

    if args.action == "check":
        body = ({"css": Path(args.name).read_text(encoding="utf-8")}
                if os.path.isfile(args.name) else {"name": args.name})
        resp = call("POST", "/api/themes/check", json_data=body)
        if args.as_json:
            emit(resp)
        else:
            for p in resp["problems"]:
                print(f"Cannot be saved: {p}")
            for p in resp.get("image_problems", []):
                print(f"Image not shown: {p}")
            _print_contrast(resp["contrast"], only_low=False)
        if resp["problems"] or resp.get("image_problems") or not all(r["ok"] for r in resp["contrast"]):
            raise SystemExit(1)
        return

    if args.action == "set":
        resp = call("PUT", "/api/themes", json_data={"active": args.name})
        if args.as_json:
            emit(resp)
        else:
            print(f"The manager's theme is now {args.name}.  Open pages switch within a few seconds.")
        return

    if args.action == "rm":
        resp = call("DELETE", f"/api/themes/{name}")
        if args.as_json:
            emit(resp)
        else:
            print(f"Deleted theme {args.name}.")
        return
