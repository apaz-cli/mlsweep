"""Line coverage of the dashboard's JavaScript from the browser tests.

    MLSWEEP_JS_COVERAGE=/tmp/jscov pytest -n 16 tests/   # every Browser records
    python tests/js_coverage.py /tmp/jscov                # per-file table
    python tests/js_coverage.py /tmp/jscov --functions 30 # and the biggest unrun functions

Each file in the directory is one ``Profiler.takePreciseCoverage`` result (see
tests/browser.py).  V8 gives byte ranges with execution counts, nested so that
the innermost range wins.  A line counts as run if any code on it ran, and as
missed if code on it was compiled and never ran.  Vendored files are left out.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

WEBUI = Path(__file__).resolve().parent.parent / "mlsweep" / "webui"
_VENDORED = ("vendor-", "cm-", "plotly", "katex/", "ansi_up")


def _source_for(url):
    path = urlparse(url).path
    if not path.startswith("/static/") or not path.endswith(".js"):
        return None
    rel = path[len("/static/"):]
    if rel.startswith(_VENDORED):
        return None
    src = WEBUI / rel
    return src if src.is_file() else None


def _paint(functions, size):
    """Per-character execution counts (None where V8 reported nothing)."""
    counts = [None] * size
    ranges = [r for f in functions for r in f["ranges"]]
    # Outer ranges first, so the nested ones painted after them win.
    for r in sorted(ranges, key=lambda r: (r["startOffset"], -r["endOffset"])):
        for i in range(r["startOffset"], min(r["endOffset"], size)):
            counts[i] = r["count"]
    return counts


def collect(cov_dir):
    """{source path: (text, ran bitmap, seen bitmap, {function start: name})} over all snapshots."""
    merged = {}
    for snap in sorted(Path(cov_dir).glob("*.json")):
        for script in json.loads(snap.read_text()):
            src = _source_for(script["url"])
            if src is None:
                continue
            if src not in merged:
                text = src.read_text()
                merged[src] = (text, bytearray(len(text)), bytearray(len(text)), {})
            text, ran, seen, names = merged[src]
            counts = _paint(script["functions"], len(text))
            for i, c in enumerate(counts):
                if c is not None:
                    seen[i] = 1
                    if c > 0:
                        ran[i] = 1
            for f in script["functions"]:
                if f["functionName"]:
                    r = f["ranges"][0]
                    names[(r["startOffset"], r["endOffset"])] = f["functionName"]
    return merged


def line_stats(text, ran, seen):
    """(lines run, lines missed, missed line numbers)."""
    hit = miss = 0
    missed = []
    pos = 0
    for lineno, line in enumerate(text.split("\n"), 1):
        code = [pos + i for i, ch in enumerate(line) if not ch.isspace()]
        pos += len(line) + 1
        if not code or line.strip().startswith("//"):
            continue
        if any(ran[i] for i in code):
            hit += 1
        elif any(seen[i] for i in code):
            miss += 1
            missed.append(lineno)
    return hit, miss, missed


def unrun_functions(text, ran, names):
    """[(lines, name, first line)] of named functions none of whose code ran."""
    out = []
    for (start, end), name in names.items():
        if not any(ran[start:end]):
            first = text.count("\n", 0, start) + 1
            out.append((text.count("\n", start, end) + 1, name, first))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cov_dir")
    parser.add_argument("--functions", type=int, default=0, help="List the N largest functions that never ran")
    args = parser.parse_args(argv)
    merged = collect(args.cov_dir)
    if not merged:
        print(f"no dashboard coverage in {args.cov_dir}", file=sys.stderr)
        return 1
    loaded = {p.name for p in merged}
    rows, unrun = [], []
    total_hit = total_miss = 0
    for src, (text, ran, seen, names) in merged.items():
        hit, miss, _ = line_stats(text, ran, seen)
        total_hit += hit
        total_miss += miss
        rows.append((hit / (hit + miss) if hit + miss else 1.0, src.relative_to(WEBUI), hit, miss))
        unrun += [(n, f"{src.relative_to(WEBUI)}:{line}", name) for n, name, line in unrun_functions(text, ran, names)]
    print(f"{'file':<28} {'run':>6} {'missed':>7} {'cover':>6}")
    for cover, rel, hit, miss in sorted(rows):
        print(f"{str(rel):<28} {hit:>6} {miss:>7} {cover:>6.0%}")
    total = total_hit + total_miss
    print(f"{'TOTAL':<28} {total_hit:>6} {total_miss:>7} {total_hit / total if total else 1:>6.0%}")
    never = sorted(p.name for p in WEBUI.glob("*.js") if p.name not in loaded and not p.name.startswith(_VENDORED))
    if never:
        print(f"\nnever loaded by any test: {', '.join(never)}")
    if args.functions:
        print(f"\nlargest functions that never ran:")
        for n, loc, name in sorted(unrun, reverse=True)[:args.functions]:
            print(f"  {n:>4} lines  {loc:<34} {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
