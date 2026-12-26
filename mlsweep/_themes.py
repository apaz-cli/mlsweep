"""Dashboard themes: stylesheets that recolor the web UI.

A theme is one CSS file.  Mostly it sets the variables of the token blocks at
the top of ``webui/common.css`` (``TOKENS`` below describes each one), and it
can add any other rules.  Every page links it last, as ``theme.css``, so its
rules win over the page's own.

Built-in themes ship in ``webui/themes/``.  Themes saved on the manager live in
``<mlsweep_dir>/themes/<name>.css``, and ``<mlsweep_dir>/themes/active`` names
the manager's theme.  An agent or a person can write those files directly on
the manager or go through the API (``mlsweep theme``).  Pages notice a change
within a couple of seconds either way (``ThemeStore.version``).

A theme's CSS can show images with ``url()``: a file on the manager's disk
(``/…``, ``~/…``, ``file://…``, or a name relative to the themes folder) or a
web address.  Browsers never see those addresses.  ``served`` points each one
at the manager's ``theme-image`` route, which reads the file or downloads the
web image once and keeps a copy (``cached_image``).  Only real images up to
16 MB are sent.  ``--theme-background-image`` is the one shown behind the page.
An uploaded image beside the theme, ``<name>.png`` (or .jpg, .webp, .gif,
.avif), sets it too.

A theme cannot load anything else (``problems``): no ``@import``,
``image-set()`` or ``src()``.

``check`` measures text contrast under a theme, from the same token blocks the
browser uses, so an agent that cannot see the page still learns whether text
is readable.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import tempfile
import urllib.parse
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

NAME_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,47}")
DEFAULT = "default"
MAX_BYTES = 200_000
APPEARANCES = ("light", "dark")
MAX_IMAGE_BYTES = 16 * 1024 * 1024
# An image's extension, and the bytes it starts with.
IMAGE_TYPES = {"png": "image/png", "jpg": "image/jpeg", "webp": "image/webp",
               "gif": "image/gif", "avif": "image/avif"}


def image_kind(head: bytes) -> str | None:
    """The extension for an image starting with *head*, or None if it is not one a theme takes."""
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if head[4:8] == b"ftyp" and head[8:12] in (b"avif", b"avis"):
        return "avif"
    return None

WEBUI_DIR = Path(__file__).resolve().parent / "webui"
BUILTIN_DIR = WEBUI_DIR / "themes"
# The token blocks end at this comment in common.css.
_TOKENS_END = "/* ── End of the theme tokens."


# ── what a theme can set ──────────────────────────────────────────────────────

# Every variable in common.css's token blocks, and what it colors.
# tests/test_themes.py checks that this list and common.css agree.
TOKENS: dict[str, str] = {
    "--bg": "page background, behind panels",
    "--chrome": "top navigation bar",
    "--surface": "panels, tables, menus, dialogs",
    "--surface-2": "slightly raised surface, for table headers and previews",
    "--surface-3": "more raised surface, for code and progress tracks",
    "--text": "body text",
    "--text-strong": "titles and emphasized text",
    "--text-label": "labels and secondary text",
    "--text-dim": "section headings, icons, quieter text",
    "--text-muted": "hints, placeholders, timestamps",
    "--accent": "links, focus rings, highlights, the primary color",
    "--accent-hover": "accent under the pointer",
    "--accent-soft": "background of selected rows and chips",
    "--accent-border": "border of selected rows and chips",
    "--accent-text": "text on --accent-soft, and links in notes",
    "--ok": "running and connected; success",
    "--warn": "paused and reconnecting; warnings",
    "--bad": "failed and disconnected; errors and destructive actions",
    "--info": "completed runs; information",
    "--violet": "an extra hue for question and example callouts in notes",
    "--border": "panel and table borders",
    "--border-strong": "borders that need to stand out",
    "--border-input": "borders of buttons, inputs and menus",
    "--btn-bg": "button background",
    "--btn-hover": "button under the pointer",
    "--btn-text": "button text",
    "--radio-bg": "unselected segmented controls",
    "--radio-checked-bg": "background of the selected tab, chip or menu item",
    "--radio-checked-border": "its border",
    "--radio-checked-color": "its text",
    "--plot-bg": "chart background",
    "--plot-grid": "chart grid lines",
    "--plot-text": "chart axis labels and legends",
    "--swatch-border": "outline of color swatches",
    "--series-1": "first chart line; --series-2 to --series-20 follow, as many as are set",
    "--seq-lo": "low end of the heat map when runs are colored by a metric",
    "--seq-hi": "high end of that heat map",
    "--graph-exp": "experiment nodes in the notes graph",
    "--log-bg": "background of logs and terminals",
    "--log-text": "text of logs",
    "--ansi-black": "the 16 ANSI colors of logs and terminals, "
                    "--ansi-{black,red,green,yellow,blue,magenta,cyan,white} and --ansi-bright-…",
    "--code-bg": "code blocks",
    "--tok-kw": "keywords in code",
    "--tok-str": "strings in code",
    "--tok-num": "numbers in code",
    "--tok-com": "comments in code",
    "--tok-def": "definitions in code",
    "--tok-head": "headings in a note's source",
    "--tok-link": "links in a note's source",
    "--tok-foot": "footnotes in a note's source",
    "--tok-tag": "tags in a note's source",
    "--tok-evidence": "evidence blocks in a note's source",
    "--tok-table": "table pipes in a note's source",
    "--add-bg": "background of an added line in a diff",
    "--add-fg": "text of an added line",
    "--del-bg": "background of a removed line",
    "--del-fg": "text of a removed line",
    "--mark-bg": "search matches",
    "--backdrop": "the dimmed page behind dialogs",
    "--shadow-md": "shadow of menus, dialogs and popovers (a box-shadow value)",
    "--theme-background-image": "the image behind the page, as url(\"~/Pictures/a.jpg\") or a web address; none by default",
    "--bg-opacity": "how much of the image each page's main area and its log text cover, 0% to 100%",
    "--panel-opacity": "how much sidebars, panels, cards and the nav cover, 0% to 100%",
    "--bar-opacity": "how much headers, toolbars and tab strips on a main area add to it, 0% to 100%",
    "--chart-opacity": "how much charts cover, 0% to 100%",
    "--bg-fill": "what paints main areas: --bg at --bg-opacity",
    "--panel-fill": "what paints panels: --surface at --panel-opacity",
    "--chrome-fill": "what paints the nav: --chrome at --panel-opacity",
    "--bar-fill": "what paints those bars: --surface at --bar-opacity",
    "--log-fill": "what paints log text: --log-bg at --bg-opacity",
    "--plot-fill": "what paints charts: --plot-bg at --chart-opacity",
    "--radius-sm": "corners of highlights, swatches and small tags (a length; 0 is square)",
    "--radius-md": "corners of buttons, inputs and tiles",
    "--radius-lg": "corners of panels, cards, menus and dialogs",
    "--radius-pill": "ends of badges, counts and round chips",
    "--control-accent": "checkboxes and sliders",
    "--scrollbar": "scrollbars, as a scrollbar-color value such as `#a43 transparent`, or auto",
    "--font-sans": "the interface font (a font-family value)",
    "--font-heading": "the font of page and note titles (the interface font by default)",
    "--font-reading": "the font of rendered notes (the interface font by default)",
    "--font-mono": "the font of names, IDs, numbers and terminals (a font-family value)",
    "--font-code": "the font of code, logs and commands (a font-family value)",
}
# Variables TOKENS covers with one entry: the numbered series and the ANSI colors.
_ANSI = [f"--ansi-{b}{c}" for b in ("", "bright-")
         for c in ("black", "red", "green", "yellow", "blue", "magenta", "cyan", "white")]
COVERED_BY = {**{f"--series-{i}": "--series-1" for i in range(2, 21)}, **{a: "--ansi-black" for a in _ANSI}}

# Selectors that themes can rely on.  Other ids and classes can change.
# tests/test_themes.py checks that each one is still in the web UI's source.
HOOKS: dict[str, str] = {
    "html[data-page=NAME]": "one page (experiments, results, logs, files, code, notes, traces, export or system)",
    "html[data-theme=light], html[data-theme=dark]": "one appearance",
    "nav": "the top navigation bar",
    ".nav-link, .nav-link.active": "its page tabs",
    "#sidebar": "the left sidebar of Results, Logs, Artifacts, Code and Traces",
    "#main": "the area right of that sidebar",
    "#content": "the scrolling body of Experiments, Export and System",
    "#exp-table": "the experiments table",
    "#log-output": "a run's log text",
    "#workers-grid": "the worker cards on System",
    ".doc": "a rendered note",
    ".CodeMirror": "a code or note editor",
    ".badge": "status badges; .badge-running, .badge-failed and so on for one status",
    ".chip, .chip.active": "small toggle buttons",
    ".btn-sm, .btn-link, .icon-btn, .ghost-btn": "buttons",
    ".tnode": "a row in a file tree",
    ".row-menu, .ml-ctx": "menus",
    ".ml-dialog": "dialogs",
    ".palette": "the search palette",
    ".step-timer": "a run's step and time display",
}

GUIDE = """\
A theme recolors the mlsweep dashboard.  It is one CSS file, linked after every
page's own styles.

Variables.  Set them in `:root { … }` for both appearances, or in
`[data-theme=light] { … }` and `[data-theme=dark] { … }` for one.  The base
colors are --bg, --chrome, --surface, --text, --text-strong, --accent, --ok,
--warn, --bad, --info and --violet.  Most of the rest are mixed from those by
default, so setting the base colors alone gives a whole theme.  Any variable
can still be set on its own.

{tokens}

Selectors that stay stable between versions.  Other ids and classes can
change, and a rule using them can stop matching.

{hooks}

Background image.  Set --theme-background-image to a file on the manager's
machine or to a web address:
  :root { --theme-background-image: url("~/Pictures/sunset.jpg"); }
  :root { --theme-background-image: url("https://example.com/sunset.jpg"); }
A path can be absolute, start with ~, or be relative to {themes_dir}/.  Any
other url() in the theme works the same way.  Images are PNG, JPEG, WebP, GIF
or AVIF, up to 16 MB.  The manager downloads a web image once and serves its
own copy.  `mlsweep theme image` uploads a file from another machine instead.
The page shows the image behind everything.  These variables set how much
shows through, from 0% (clear) to 100% (solid):
  --bg-opacity     each page's main area, and its log text
  --panel-opacity  sidebars, panels, cards and the nav
  --bar-opacity    headers, toolbars and tab strips drawn on a main area
  --chart-opacity  charts, also drawn on a main area
A theme with an image starts at 65%, 72%, 15% and 20%.  Bars and charts sit
on a main area, so their coverage adds to it: 20% over 65% covers about 72%.
Set them in the theme to change that, per appearance or per page if you like
(`html[data-page=system] { --bg-opacity: 0%; }`).  A notes terminal shows
the note area behind it, at --panel-opacity.  Menus and dialogs stay solid.
To place the image elsewhere, override `body { background: … }`.  `check`
says when an image cannot be used.  It measures text against the solid colors,
so keep --bg and --surface close to the image's main tone.

Rules:
- The theme cannot load anything but images: no @import, image-set() or web
  fonts.  Saving one that uses @import or image-set() is refused.
- Its rules come after the page's.  A rule with no effect is less specific
  than the page's own: add a selector, or !important.
- At most {max_kb} KB.

Commands:
  mlsweep theme ls                 the themes and which one the manager uses
  mlsweep theme show NAME          print a theme's CSS (start from a built-in)
  mlsweep theme save NAME FILE     save a theme on the manager (- reads stdin)
  mlsweep theme check NAME|FILE    contrast of text and lines under a theme
  mlsweep theme image NAME FILE    upload a background image for a saved theme (--rm removes it)
  mlsweep theme set NAME           make it the manager's theme
  mlsweep theme rm NAME            delete a saved theme

Saving a theme does not switch to it: `set` does.  A browser can also pick a
theme for itself, and ?theme=NAME on a dashboard address shows NAME on that
page only.  Open pages pick up changes within a few seconds.  Themes on the
manager are files in {themes_dir}/; writing one there directly works too.

You cannot see the result.  Run `check` after each change, make small
changes, and ask the user how it looks.  `set default` undoes everything.
"""


def guide(themes_dir: str = "~/.mlsweep/themes") -> str:
    """The text `mlsweep theme guide` prints: variables, selectors, rules and commands."""
    width = max(len(k) for k in TOKENS)
    tokens = "\n".join(f"  {k.ljust(width)}  {v}" for k, v in TOKENS.items())
    hw = max(len(k) for k in HOOKS)
    hooks = "\n".join(f"  {k.ljust(hw)}  {v}" for k, v in HOOKS.items())
    out = GUIDE
    for key, value in (("tokens", tokens), ("hooks", hooks), ("max_kb", str(MAX_BYTES // 1000)),
                       ("themes_dir", themes_dir)):
        out = out.replace("{" + key + "}", value)
    return out


# ── what a theme may not do ───────────────────────────────────────────────────


_URL = re.compile(r"url\(\s*", re.IGNORECASE)


def _string_end(css: str, i: int) -> int:
    """The index just past the string that opens at *i* (a newline also ends it)."""
    j = i + 1
    while j < len(css) and css[j] != css[i] and css[j] != "\n":
        j += 2 if css[j] == "\\" else 1
    return min(j + 1, len(css))


def _scan(css: str) -> Iterator[tuple[str, str]]:
    """``(kind, text)`` pieces of *css*: "comment", "string", "url" (a whole ``url(…)``) or "code"."""
    i = start = 0
    while i < len(css):
        kind = ""
        if css.startswith("/*", i):
            kind, end = "comment", css.find("*/", i + 2) + 2
            if end < 2:
                end = len(css)
        elif css[i] in "\"'":
            kind, end = "string", _string_end(css, i)
        elif css[i] in "uU" and not (i and re.match(r"[\w\\-]", css[i - 1])) and (m := _URL.match(css, i)):
            at = m.end()
            if at < len(css) and css[at] in "\"'":
                at = _string_end(css, at)
            close = css.find(")", at)
            kind, end = "url", len(css) if close < 0 else close + 1
        if not kind:
            i += 1
            continue
        if i > start:
            yield "code", css[start:i]
        yield kind, css[i:end]
        i = start = end
    if start < len(css):
        yield "code", css[start:]


def _newlines(css: str) -> str:
    """*css* with the line ends CSS treats as newlines made newlines, as a browser does first."""
    return css.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")


def _address(url: str) -> str | None:
    """What ``url(…)`` points at, or None if it is malformed."""
    m = re.fullmatch(r"url\(\s*(.*?)\s*\)", url, re.IGNORECASE | re.DOTALL)
    if not m:
        return None
    inner = m.group(1)
    if inner[:1] in ("'", '"'):
        if len(inner) < 2 or _string_end(inner, 0) != len(inner) or inner[-1] != inner[0] or "\n" in inner:
            return None
        def unescape(e: re.Match[str]) -> str:
            code = int(e.group(1), 16) if e.group(1) else 0
            return e.group(2) or (chr(code) if 0 < code < 0x110000 else "\ufffd")
        return re.sub(r"\\(?:([0-9a-fA-F]{1,6})\s?|(.))", unescape, inner[1:-1])
    return None if "\\" in inner or "\n" in inner else inner


def _inline(address: str) -> bool:
    """Whether *address* loads nothing: ``data:``, ``#id`` or empty."""
    return not address or address.lower().startswith(("data:", "#"))


def is_web(address: str) -> bool:
    return address.lower().startswith(("https://", "http://"))


def image_addresses(css: str) -> list[str]:
    """The files and web addresses *css*'s ``url()``s name, each once."""
    found = (_address(t) for k, t in _scan(_newlines(css)) if k == "url")
    return list(dict.fromkeys(a for a in found if a is not None and not _inline(a)))


def problems(css: str) -> list[str]:
    """Why *css* cannot be a theme: it is too big or loads more than images.  [] if it can."""
    out: list[str] = []
    if len(css.encode("utf-8")) > MAX_BYTES:
        out.append(f"it is over {MAX_BYTES // 1000} KB")
    for kind, text in _scan(_newlines(css)):
        if kind == "url":
            address = _address(text)
            if address is None:
                out.append("it has a malformed url(); put the address in quotes")
            elif not (_inline(address) or is_web(address)) and (
                    address.startswith("//")
                    or re.match(r"[a-z][a-z0-9+.-]+:", address, re.IGNORECASE) and not address.lower().startswith("file:")):
                out.append(f"it uses url() with an address that is neither a file nor http(s): {address[:80]}")
        if kind != "code":
            continue
        low = text.lower()
        if "\\" in text:
            out.append("it has a backslash escape outside a string (escapes can hide url())")
        if "@import" in low:
            out.append("it uses @import")
        if re.search(r"(image-set|(?<![\w-])src)\s*\(", low):
            out.append("it uses image-set() or src(); use url()")
    if not out:
        deep = complexity_problem(css)
        if deep:
            out.append(deep)
    return sorted(set(out))


# ── storage ───────────────────────────────────────────────────────────────────


class ThemeError(ValueError):
    """A theme name or file the store refuses; the message says why."""


def image_key(address: str) -> str:
    """What stands for *address* in the addresses pages see."""
    return hashlib.sha256(address.encode("utf-8", "surrogatepass")).hexdigest()[:20]


def check_image(path: Path, called: str) -> str:
    """The extension for the image at *path*; a ThemeError naming it *called* if it cannot be used."""
    try:
        if not path.is_file():
            raise ThemeError(f"{called}: there is no such file on the manager's machine")
        if path.stat().st_size > MAX_IMAGE_BYTES:
            raise ThemeError(f"{called}: the image is over {MAX_IMAGE_BYTES // (1024 * 1024)} MB")
        with path.open("rb") as f:
            ext = image_kind(f.read(16))
    except (OSError, ValueError) as e:
        if isinstance(e, ThemeError):
            raise
        raise ThemeError(f"{called}: the manager cannot read it ({getattr(e, 'strerror', None) or e})") from e
    if ext is None:
        raise ThemeError(f"{called}: not a PNG, JPEG, WebP, GIF or AVIF image")
    return ext


@lru_cache(maxsize=256)
def _addresses_in(path: str, mtime_ns: int, size: int) -> tuple[str, ...]:
    """``image_addresses`` of the theme file at *path*, remembered until it changes."""
    return tuple(image_addresses(Path(path).read_text(encoding="utf-8", errors="replace")))


class ThemeStore:
    """The built-in themes and the ones saved on the manager.

    *root* is ``<mlsweep_dir>/themes``; it is made when a theme is first saved.
    """

    def __init__(self, root: Path, builtin: Path = BUILTIN_DIR) -> None:
        self.root = root
        self.builtin = builtin

    def _builtin_names(self) -> list[str]:
        return sorted(p.stem for p in self.builtin.glob("*.css") if NAME_RE.fullmatch(p.stem))

    def _saved_names(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return sorted(p.stem for p in self.root.glob("*.css")
                      if NAME_RE.fullmatch(p.stem) and p.stem not in self._builtin_names())

    def list(self) -> list[dict[str, object]]:
        """Each theme: ``{"name", "builtin", "image"}``, the built-ins first."""
        return [{"name": n, "builtin": builtin, "image": self.image(n) is not None or bool(self.addresses(n))}
                for builtin, names in ((True, self._builtin_names()), (False, self._saved_names())) for n in names]

    def addresses(self, name: str) -> tuple[str, ...]:
        """The files and web addresses theme *name*'s CSS names in ``url()``."""
        p = self._path(name)
        if p is None:
            return ()
        try:
            st = p.stat()
            return _addresses_in(str(p), st.st_mtime_ns, st.st_size)
        except OSError:
            return ()

    def file_at(self, address: str) -> Path:
        """Where *address*, a file or a web address, is or will be on this machine's disk."""
        if is_web(address):
            return self.root / ".web" / image_key(address)
        if address.lower().startswith("file:"):
            address = urllib.parse.unquote(urllib.parse.urlsplit(address).path)
        return self.root / os.path.expanduser(address)   # an absolute path replaces root

    def address_for(self, name: str, key: str) -> str | None:
        """The address theme *name* names whose ``image_key`` is *key*.  Nothing else is served."""
        return next((a for a in self.addresses(name) if image_key(a) == key), None)

    def keep_web_image(self, address: str, data: bytes) -> None:
        """Keep *data* as the copy of web image *address*, dropping copies no theme names now."""
        path = self.file_at(address)
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(path, data)
        named = {image_key(a) for t in self._saved_names() for a in self.addresses(t)} | {path.name}
        for old in path.parent.iterdir():
            if old.name not in named and not old.name.startswith("."):
                old.unlink(missing_ok=True)

    def image(self, name: str) -> Path | None:
        """Theme *name*'s background image, if it has one."""
        if not NAME_RE.fullmatch(name):
            return None
        for d in (self.builtin, self.root):
            for ext in IMAGE_TYPES:
                p = d / f"{name}.{ext}"
                if p.is_file():
                    return p
        return None

    def save_image(self, name: str, data: bytes) -> str:
        """Make *data* saved theme *name*'s image, replacing any; returns its extension."""
        if name in self._builtin_names() or self._path(name) is None:
            raise ThemeError(f"{name} is not a saved theme; save the theme first" if name not in self._builtin_names()
                             else f"{name} is a built-in theme; save a copy under another name")
        if len(data) > MAX_IMAGE_BYTES:
            raise ThemeError(f"the image is over {MAX_IMAGE_BYTES // (1024 * 1024)} MB")
        ext = image_kind(data[:16])
        if ext is None:
            raise ThemeError("that is not a PNG, JPEG, WebP, GIF or AVIF image")
        self.delete_image(name)
        _write_atomic(self.root / f"{name}.{ext}", data)
        return ext

    def delete_image(self, name: str) -> bool:
        """Remove saved theme *name*'s image; False if it had none."""
        if not NAME_RE.fullmatch(name) or name in self._builtin_names():
            return False
        gone = False
        for ext in IMAGE_TYPES:
            p = self.root / f"{name}.{ext}"
            if p.is_file():
                p.unlink()
                gone = True
        return gone

    def _path(self, name: str) -> Path | None:
        if not NAME_RE.fullmatch(name):
            return None
        for p in (self.builtin / f"{name}.css", self.root / f"{name}.css"):
            if p.is_file():
                return p
        return None

    def css(self, name: str) -> str | None:
        """Theme *name*'s CSS, or None if there is no such theme."""
        p = self._path(name)
        if p is None:
            return None
        try:
            return p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

    def save(self, name: str, css: str) -> None:
        """Save *css* as theme *name*, replacing a saved one of that name."""
        if not NAME_RE.fullmatch(name):
            raise ThemeError("a theme name is lowercase letters, digits, - and _ (up to 48), "
                             "starting with a letter or digit")
        if name in self._builtin_names():
            raise ThemeError(f"{name} is a built-in theme; save yours under another name")
        bad = problems(css)
        if bad:
            raise ThemeError("this theme cannot be saved: " + "; ".join(bad))
        self.root.mkdir(parents=True, exist_ok=True)
        _write_atomic(self.root / f"{name}.css", css)

    def delete(self, name: str) -> bool:
        """Delete saved theme *name*.  The manager goes back to the default if it was in use."""
        if name in self._builtin_names():
            raise ThemeError(f"{name} is a built-in theme")
        p = self.root / f"{name}.css"
        if not NAME_RE.fullmatch(name) or not p.is_file():
            return False
        p.unlink()
        self.delete_image(name)
        if self._active_name() == name:
            self.set_active(DEFAULT)
        return True

    def _active_name(self) -> str:
        try:
            return (self.root / "active").read_text(encoding="utf-8").strip()
        except OSError:
            return ""

    def active(self) -> str:
        """The manager's theme: the one ``set_active`` chose, if it still exists."""
        name = self._active_name()
        return name if name and self._path(name) else DEFAULT

    def set_active(self, name: str) -> None:
        if self._path(name) is None:
            raise ThemeError(f"no theme named {name!r}")
        self.root.mkdir(parents=True, exist_ok=True)
        _write_atomic(self.root / "active", name + "\n")

    def version(self) -> str:
        """Changes whenever a theme file or the manager's choice changes."""
        h = hashlib.sha256(self._active_name().encode())
        for d in (self.builtin, self.root):
            if not d.is_dir():
                continue
            for p in sorted(q for q in d.iterdir() if q.suffix == ".css" or q.suffix[1:] in IMAGE_TYPES):
                try:
                    st = p.stat()
                except OSError:
                    continue
                h.update(f"{p}\0{st.st_mtime_ns}\0{st.st_size}\n".encode())
        # An image on disk can change without its theme changing.
        for name in self._saved_names():
            for address in self.addresses(name):
                h.update(f"{address}\0{self._image_version(address)}\n".encode("utf-8", "surrogatepass"))
        return h.hexdigest()[:16]

    def _image_version(self, address: str) -> int:
        if is_web(address):
            return 0
        try:
            return self.file_at(address).stat().st_mtime_ns
        except (OSError, ValueError):
            return 0

    def served(self, name: str | None) -> str:
        """What ``theme.css`` holds for *name* (the manager's theme if None).

        Every ``url()`` that names a file or a web address points at the
        manager's ``theme-image`` route instead.  A theme with a background
        image starts with a rule that sets how much of it shows through.
        """
        name = name or self.active()
        css = self.css(name)
        if css is None:
            return f"/* There is no theme named {name}. */\n"
        bad = problems(css)
        if bad:
            why = "; ".join(bad).replace("*/", "* /")
            return f"/* Theme {name} is not used: {why}. */\n"
        out, sets_image = [], False
        for kind, text in _scan(_newlines(css)):
            address = _address(text) if kind == "url" else None
            if address is not None and not _inline(address):
                text = f'url("theme-image?name={name}&at={image_key(address)}&v={self._image_version(address)}")'
            elif kind == "code" and re.search(r"--theme-background-image\s*:", text):
                sets_image = True
            out.append(text)
        css = "".join(out)
        img, rule = self.image(name), ""
        if img is not None:
            try:
                rule = f'--theme-background-image: url("theme-image?name={name}&v={img.stat().st_mtime_ns}"); '
            except OSError:
                pass
        if not rule and not sets_image:
            return css
        return (f"/* Added by the manager: theme {name}'s image, and how much shows through.\n"
                f"   The theme's own settings below win over these. */\n"
                f":root {{ {rule}--bg-opacity: 65%; --panel-opacity: 72%;\n"
                f"        --bar-opacity: 15%; --chart-opacity: 20%; }}\n\n" + css)


def _write_atomic(path: Path, data: str | bytes) -> None:
    """Write *data* to *path* through a temporary file, so no reader sees half of it."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data.encode("utf-8") if isinstance(data, str) else data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# ── contrast ──────────────────────────────────────────────────────────────────

RGBA = tuple[float, float, float, float]   # 0–1 each, not premultiplied

_NAMED: dict[str, str] = {
    "black": "#000000", "white": "#ffffff", "gray": "#808080", "grey": "#808080",
    "silver": "#c0c0c0", "red": "#ff0000", "maroon": "#800000", "orange": "#ffa500",
    "yellow": "#ffff00", "olive": "#808000", "lime": "#00ff00", "green": "#008000",
    "aqua": "#00ffff", "cyan": "#00ffff", "teal": "#008080", "blue": "#0000ff",
    "navy": "#000080", "fuchsia": "#ff00ff", "magenta": "#ff00ff", "purple": "#800080",
    "pink": "#ffc0cb", "gold": "#ffd700", "brown": "#a52a2a", "indigo": "#4b0082",
    "violet": "#ee82ee", "coral": "#ff7f50", "salmon": "#fa8072", "tomato": "#ff6347",
    "crimson": "#dc143c", "khaki": "#f0e68c", "beige": "#f5f5dc", "ivory": "#fffff0",
    "linen": "#faf0e6", "snow": "#fffafa", "whitesmoke": "#f5f5f5", "gainsboro": "#dcdcdc",
    "lightgray": "#d3d3d3", "lightgrey": "#d3d3d3", "darkgray": "#a9a9a9", "darkgrey": "#a9a9a9",
    "dimgray": "#696969", "dimgrey": "#696969", "slategray": "#708090", "darkslategray": "#2f4f4f",
    "midnightblue": "#191970", "royalblue": "#4169e1", "steelblue": "#4682b4",
    "skyblue": "#87ceeb", "turquoise": "#40e0d0", "seagreen": "#2e8b57", "forestgreen": "#228b22",
    "darkgreen": "#006400", "darkred": "#8b0000", "darkorange": "#ff8c00", "goldenrod": "#daa520",
    "chocolate": "#d2691e", "sienna": "#a0522d", "tan": "#d2b48c", "orchid": "#da70d6",
    "plum": "#dda0dd", "lavender": "#e6e6fa", "hotpink": "#ff69b4", "deeppink": "#ff1493",
    "mintcream": "#f5fffa", "honeydew": "#f0fff0", "aliceblue": "#f0f8ff", "ghostwhite": "#f8f8ff",
    "seashell": "#fff5ee", "oldlace": "#fdf5e6", "floralwhite": "#fffaf0", "cornsilk": "#fff8dc",
}


def _split_top(text: str, sep: str) -> list[str]:
    """*text* split at *sep* outside parentheses."""
    out: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == sep and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return out


def _rules(css: str) -> Iterator[tuple[str, str]]:
    """``(selector, body)`` of *css*'s top-level rules, comments removed."""
    code = "".join(t for k, t in _scan(css) if k != "comment")
    i, n = 0, len(code)
    while i < n:
        brace = code.find("{", i)
        if brace < 0:
            return
        selector = code[i:brace].strip()
        depth, j = 1, brace + 1
        while j < n and depth:
            depth += {"{": 1, "}": -1}.get(code[j], 0)
            j += 1
        yield selector, code[brace + 1:j - 1]
        i = j


def _applies(selector: str, appearance: str) -> bool:
    """Whether a rule for *selector* sets variables on the root element in *appearance*."""
    for part in selector.split(","):
        p = re.sub(r"\s+|[\"']", "", part).lower()
        if p in (":root", "html", ":root:root"):
            return True
        m = re.fullmatch(r"(?::root|html)?\[data-theme=(light|dark)\]", p)
        if m and m.group(1) == appearance:
            return True
        m = re.fullmatch(r"(?::root|html):not\(\[data-theme=(light|dark)\]\)", p)
        if m and m.group(1) != appearance:
            return True
    return False


def variables(css_sources: list[str], appearance: str) -> dict[str, str]:
    """The root element's variables in *appearance*, the later sources winning."""
    out: dict[str, str] = {}
    for css in css_sources:
        for selector, body in _rules(css):
            if selector.startswith("@") or not _applies(selector, appearance):
                continue
            for decl in _split_top(body, ";"):
                name, colon, value = decl.partition(":")
                name = name.strip()
                if colon and name.startswith("--"):
                    out[name] = value.strip().removesuffix("!important").strip()
    return out


# var() can refer to var()s that refer to more, so a small theme can ask for an
# enormous value.  Real values are short; past these limits a theme is refused.
MAX_RESOLVED_CHARS = 4096
MAX_SUBSTITUTIONS = 20_000
_VAR_RE = re.compile(r"var\(([^()]*(?:\([^()]*\)[^()]*)*)\)")


class _Resolver:
    """Resolves var() references against one set of variables, each name once."""

    def __init__(self, vars_: dict[str, str]) -> None:
        self.vars = vars_
        self.memo: dict[str, str] = {}
        self.active: set[str] = set()
        self.subs = 0

    def name(self, name: str) -> str | None:
        """The resolved value of variable *name*; None if it is unset or part of a cycle."""
        if name in self.memo:
            return self.memo[name]
        if name not in self.vars or name in self.active:
            return None
        self.active.add(name)
        try:
            out = self.value(self.vars[name])
        finally:
            self.active.discard(name)
        self.memo[name] = out
        return out

    def value(self, value: str) -> str:
        out: list[str] = []
        size = 0
        i = 0
        for m in _VAR_RE.finditer(value):
            self.subs += 1
            if self.subs > MAX_SUBSTITUTIONS:
                raise ThemeError(f"its var() references go more than {MAX_SUBSTITUTIONS} deep")
            name, _, fallback = m.group(1).partition(",")
            got = self.name(name.strip())
            if got is None:
                got = self.value(fallback.strip())
            out += [value[i:m.start()], got]
            size += m.start() - i + len(got)
            if size > MAX_RESOLVED_CHARS:
                raise ThemeError(f"a value built from its var() references is over {MAX_RESOLVED_CHARS} characters")
            i = m.end()
        out.append(value[i:])
        return "".join(out)


def _resolve(value: str, vars_: dict[str, str], resolver: _Resolver | None = None) -> str:
    """*value* with its var() references replaced.  A ThemeError if it grows past the limits."""
    return (resolver or _Resolver(vars_)).value(value)


def complexity_problem(theme_css: str, base: str | None = None) -> str | None:
    """Why resolving *theme_css*'s variables would take too long, or None."""
    return _complexity_problem(theme_css, base_css() if base is None else base)


@lru_cache(maxsize=64)
def _complexity_problem(theme_css: str, base: str) -> str | None:
    try:
        for appearance in APPEARANCES:
            r = _Resolver(variables([base, theme_css], appearance))
            for name in r.vars:
                r.name(name)
    except ThemeError as e:
        return str(e)
    return None


def _num(tok: str, scale: float = 1.0) -> float:
    tok = tok.strip()
    if tok.endswith("%"):
        return float(tok[:-1]) / 100 * scale
    if tok == "none":
        return 0.0
    return float(tok)


def _func_args(body: str) -> tuple[list[str], str | None]:
    """A color function's channels and its alpha, comma or space syntax."""
    if "," in body:
        parts = [p.strip() for p in body.split(",")]
        return parts[:3], (parts[3] if len(parts) > 3 else None)
    main, _, alpha = body.partition("/")
    return main.split(), (alpha.strip() or None)


def _srgb_from_linear(c: float) -> float:
    return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055


def _linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _oklab_to_srgb(L: float, a: float, b: float) -> tuple[float, float, float]:
    l_ = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m_ = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s_ = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    r = 4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_
    g = -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_
    bb = -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_
    return tuple(min(1.0, max(0.0, _srgb_from_linear(x))) for x in (r, g, bb))  # type: ignore[return-value]


def _srgb_to_oklab(r: float, g: float, b: float) -> tuple[float, float, float]:
    r, g, b = _linear(r), _linear(g), _linear(b)
    l_ = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m_ = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s_ = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
            1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
            0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_)


def _hsl(h: float, s: float, l: float) -> tuple[float, float, float]:
    def f(n: float) -> float:
        k = (n + h / 30) % 12
        return l - s * min(l, 1 - l) * max(-1, min(k - 3, 9 - k, 1))
    return f(0), f(8), f(4)


def parse_color(value: str) -> RGBA | None:
    """*value* (with var() already resolved) as RGBA, or None if it is not a color this reads."""
    v = value.strip().lower()
    if not v:
        return None
    if v == "transparent":
        return (0.0, 0.0, 0.0, 0.0)
    v = _NAMED.get(v, v)
    if v.startswith("#"):
        h = v[1:]
        if len(h) in (3, 4):
            h = "".join(c * 2 for c in h)
        if len(h) not in (6, 8) or not re.fullmatch(r"[0-9a-f]+", h):
            return None
        r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
        return (r, g, b, int(h[6:8], 16) / 255 if len(h) == 8 else 1.0)
    m = re.fullmatch(r"([a-z-]+)\((.*)\)", v, re.DOTALL)
    if not m:
        return None
    fn, body = m.groups()
    try:
        if fn == "color-mix":
            return _color_mix(body)
        chans, alpha_tok = _func_args(body)
        alpha = _num(alpha_tok) if alpha_tok else 1.0
        if fn in ("rgb", "rgba"):
            r, g, b = (_num(c, 255) / 255 for c in chans)
        elif fn in ("hsl", "hsla"):
            hue = float(chans[0].removesuffix("deg"))
            r, g, b = _hsl(hue, _num(chans[1]) if chans[1].endswith("%") else float(chans[1]) / 100,
                           _num(chans[2]) if chans[2].endswith("%") else float(chans[2]) / 100)
        elif fn == "oklab":
            r, g, b = _oklab_to_srgb(_num(chans[0]), _num(chans[1], 0.4), _num(chans[2], 0.4))
        elif fn == "oklch":
            L, C, hue = _num(chans[0]), _num(chans[1], 0.4), float(chans[2].removesuffix("deg") or 0)
            r, g, b = _oklab_to_srgb(L, C * math.cos(math.radians(hue)), C * math.sin(math.radians(hue)))
        else:
            return None
    except (ValueError, IndexError):
        return None
    return (min(1.0, max(0.0, r)), min(1.0, max(0.0, g)), min(1.0, max(0.0, b)), min(1.0, max(0.0, alpha)))


def _color_mix(body: str) -> RGBA | None:
    """``color-mix(in SPACE, A p%, B q%)``, in srgb or oklab (other spaces as oklab)."""
    parts = _split_top(body, ",")
    if len(parts) != 3:
        return None
    space = parts[0].strip().removeprefix("in").strip().split()[0]
    colors, weights = [], []
    for part in parts[1:]:
        part = part.strip()
        m = re.search(r"\s(\d+(?:\.\d+)?)%$", part)
        weights.append(float(m.group(1)) / 100 if m else None)
        c = parse_color(part[:m.start()] if m else part)
        if c is None:
            return None
        colors.append(c)
    p1, p2 = weights
    if p1 is None and p2 is None:
        p1 = p2 = 0.5
    elif p1 is None:
        p1 = 1 - p2  # type: ignore[operator]
    elif p2 is None:
        p2 = 1 - p1
    total = p1 + p2  # type: ignore[operator]
    if total <= 0:
        return None
    w1, w2 = p1 / total, p2 / total  # type: ignore[operator]
    (r1, g1, b1, a1), (r2, g2, b2, a2) = colors
    if space != "srgb":
        (r1, g1, b1), (r2, g2, b2) = _srgb_to_oklab(r1, g1, b1), _srgb_to_oklab(r2, g2, b2)
    alpha = a1 * w1 + a2 * w2
    if alpha <= 0:
        return (0.0, 0.0, 0.0, 0.0)
    ch = [(x1 * a1 * w1 + x2 * a2 * w2) / alpha for x1, x2 in ((r1, r2), (g1, g2), (b1, b2))]
    if space != "srgb":
        ch = list(_oklab_to_srgb(*ch))
    return (ch[0], ch[1], ch[2], alpha * min(1.0, total))


def _over(top: RGBA, bottom: RGBA) -> RGBA:
    """*top* drawn on an opaque *bottom*."""
    a = top[3]
    return (top[0] * a + bottom[0] * (1 - a), top[1] * a + bottom[1] * (1 - a),
            top[2] * a + bottom[2] * (1 - a), 1.0)


def _luminance(c: RGBA) -> float:
    r, g, b = (_linear(x) for x in c[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(fg: RGBA, bg: RGBA) -> float:
    """The WCAG contrast ratio of *fg* on *bg* (1 to 21)."""
    l1, l2 = _luminance(fg), _luminance(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


# (foreground, background, minimum ratio, what it is).  4.5 is WCAG's level
# for body text; 3 is its level for large text and for icons and lines.
PAIRS: list[tuple[str, str, float, str]] = [
    ("--text", "--bg", 4.5, "body text on the page"),
    ("--text", "--surface", 4.5, "body text on panels"),
    ("--text-strong", "--surface", 4.5, "titles"),
    ("--text-label", "--surface", 4.5, "labels"),
    ("--text-dim", "--surface", 3.0, "headings and quieter text"),
    ("--text-muted", "--surface", 3.0, "hints and timestamps"),
    ("--text-label", "--chrome", 4.5, "navigation tabs"),
    ("--btn-text", "--btn-bg", 4.5, "button text"),
    ("--accent-text", "--surface", 4.5, "links"),
    ("--radio-checked-color", "--radio-checked-bg", 4.5, "selected tab or chip"),
    ("--accent", "--surface", 3.0, "accent marks and focus rings"),
    ("--ok", "--surface", 3.0, "success color"),
    ("--warn", "--surface", 3.0, "warning color"),
    ("--bad", "--surface", 3.0, "error color"),
    ("--info", "--surface", 3.0, "information color"),
    ("--log-text", "--log-bg", 4.5, "log text"),
    ("--plot-text", "--plot-bg", 4.5, "chart labels"),
    ("--tok-kw", "--code-bg", 3.0, "code keywords"),
    ("--tok-str", "--code-bg", 3.0, "code strings"),
    ("--tok-com", "--code-bg", 3.0, "code comments"),
]
for _i in range(1, 11):
    PAIRS.append((f"--series-{_i}", "--plot-bg", 1.5, f"chart line {_i}"))
for _c in ("red", "green", "yellow", "blue", "magenta", "cyan", "white", "bright-white"):
    PAIRS.append((f"--ansi-{_c}", "--log-bg", 2.5, f"log text in ANSI {_c}"))


@dataclass
class Contrast:
    appearance: str
    fg: str
    bg: str
    ratio: float | None   # None: a color this could not read
    need: float
    what: str

    @property
    def ok(self) -> bool:
        return self.ratio is None or self.ratio >= self.need

    def as_dict(self) -> dict[str, object]:
        return {"appearance": self.appearance, "fg": self.fg, "bg": self.bg, "what": self.what,
                "ratio": None if self.ratio is None else round(self.ratio, 2),
                "need": self.need, "ok": self.ok}


def base_css() -> str:
    """The token blocks of the web UI's common.css."""
    text = (WEBUI_DIR / "common.css").read_text(encoding="utf-8")
    end = text.find(_TOKENS_END)
    return text if end < 0 else text[:end]


def check(theme_css: str, base: str | None = None) -> list[Contrast]:
    """Contrast of each pair in ``PAIRS`` under *theme_css*, in both appearances.

    A ThemeError if its var() references expand past the limits (``complexity_problem``).
    """
    base = base_css() if base is None else base
    out = []
    for appearance in APPEARANCES:
        vars_ = variables([base, theme_css], appearance)
        r = _Resolver(vars_)
        page = parse_color(_resolve(vars_.get("--bg", "#ffffff"), vars_, r)) or (1.0, 1.0, 1.0, 1.0)
        page = _over(page, (1.0, 1.0, 1.0, 1.0))
        for fg_name, bg_name, need, what in PAIRS:
            fg = parse_color(_resolve(vars_.get(fg_name, ""), vars_, r))
            bg = parse_color(_resolve(vars_.get(bg_name, ""), vars_, r))
            ratio = None
            if fg is not None and bg is not None:
                solid_bg = _over(bg, page)
                ratio = contrast(_over(fg, solid_bg), solid_bg)
            out.append(Contrast(appearance, fg_name, bg_name, ratio, need, what))
    return out
