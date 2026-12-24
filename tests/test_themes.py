"""Dashboard themes: what a theme may hold, its contrast check, the manager's
theme routes, and a page picking up a theme.

The browser tests are skipped when no Chromium-family browser is installed
(set MLSWEEP_TEST_CHROME to point at one).
"""

import http.server
import json
import re
import threading
import time
from pathlib import Path
from typing import ClassVar

import pytest
from browser import Browser, find_chromium
from campaign_helpers import call, static_url
from conftest import _start_manager, _teardown_manager

from mlsweep import _themes
from mlsweep._themes import ThemeError, ThemeStore, check, problems, variables

WEBUI = Path(_themes.__file__).parent / "webui"
CHROME = find_chromium()
PNG = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4"
       b"\x89\x00\x00\x00\rIDATx\x9cc\xf8\xcf\xc0\xf0\x1f\x00\x05\x00\x01\xff\x89\x99=\x1d\x00\x00\x00\x00IEND"
       b"\xaeB`\x82")


# ── the contract with theme authors ───────────────────────────────────────────


def _token_names():
    names = set()
    for appearance in _themes.APPEARANCES:
        names |= set(variables([_themes.base_css()], appearance))
    return names


def test_every_token_in_common_css_is_described_and_every_description_is_a_token():
    defined = _token_names()
    described = set(_themes.TOKENS) | set(_themes.COVERED_BY)
    assert defined - described == set(), "describe these in _themes.TOKENS"
    assert {t for t in _themes.TOKENS if t not in defined} == set(), "these are not in common.css"


def _own_lines():
    """(where, line) of the web UI's own pages, scripts and styles, without the token blocks."""
    for path in sorted([*WEBUI.glob("*.html"), *WEBUI.glob("*.js"), *WEBUI.glob("*.css")]):
        if path.name.startswith(("vendor", "plotly", "ansi_up", "cm-")):
            continue
        text, skipped = path.read_text(), 0
        if path.name == "common.css":
            end = text.index("/* ── End of the theme tokens.")
            text, skipped = text[end:], text[:end].count("\n")
        for n, line in enumerate(text.splitlines(), skipped + 1):
            yield f"{path.name}:{n}", line


@pytest.mark.parametrize("literal,instead", [
    (r"#(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{6}|[0-9a-fA-F]{3,4})\b|rgba?\(\s*\d",
     "a color variable, or say 'fixed color' on the line and why"),
    (r"monospace|system-ui|sans-serif", "--font-sans, --font-heading, --font-reading, --font-mono or --font-code"),
    (r"border(?:-\w+)*-radius: *[^;}\"`]*?(?<![\w.])(?!0(?![\d.])|50%)\.?\d|borderRadius *= *[\"'`]\d",
     "--radius-sm, --radius-md, --radius-lg or --radius-pill (0 and 50% are fine)"),
    (r"accent-color: *(?!var\(--control-accent\))\S", "nothing: --control-accent already colors it"),
], ids=["color", "font", "radius", "control"])
def test_what_a_theme_sets_is_not_written_out_elsewhere(literal, instead):
    """New UI follows the theme only if it uses the variables (`mlsweep theme guide` lists them)."""
    offenders = [f"{where}: {line.strip()[:120]}" for where, line in _own_lines()
                 if re.search(literal, line.replace("&#", "")) and "fixed color" not in line]
    assert offenders == [], f"use {instead}"


def test_every_variable_the_web_ui_uses_exists():
    """A misspelled variable falls back silently, so the page would ignore the theme there."""
    source = "\n".join(line for _, line in _own_lines()) + _themes.base_css()
    defined = set(re.findall(r"(--[\w-]+)\s*:", source)) | set(re.findall(r"setProperty\(\s*[\"'`](--[\w-]+)", source))
    used = set(re.findall(r"var\(\s*(--[\w-]+)\s*\)", source))
    used |= set(re.findall(r"(?:color|cssVar|CssVar|value|css)\([\"'](--[\w-]+)[\"']", source))
    assert used - defined == set()


def test_every_stable_selector_is_still_in_the_web_ui():
    source = "\n".join(p.read_text() for p in WEBUI.glob("*.*") if p.suffix in (".html", ".js", ".css")
                       and not p.name.startswith(("vendor", "plotly")))
    for hook in _themes.HOOKS:
        for part in hook.split(","):
            part = part.strip()
            ids = re.findall(r"#([\w-]+)", part)
            classes = re.findall(r"\.([\w-]+)", part)
            attrs = re.findall(r"\[(data-[\w-]+)", part)
            tags = re.findall(r"^([a-z]+)\b", part)
            for i in ids:
                assert f'id="{i}"' in source or f'id: "{i}"' in source or f"#{i}" in source, hook
            for c in classes:
                assert c in source, hook
            for a in attrs:
                assert a in source, hook
            for t in tags:
                assert f"<{t}" in source or f'"{t}"' in source, hook


def test_every_page_links_the_theme_after_its_own_styles():
    for page in WEBUI.glob("*.html"):
        if page.name == "index.html":
            continue
        html = page.read_text()
        assert '<link rel="stylesheet" id="ml-theme" href="theme.css">' in html, page.name
        assert html.index('id="ml-theme"') > html.rindex("</style>"), page.name


def test_the_built_in_themes_are_valid_and_readable():
    for path in sorted((WEBUI / "themes").glob("*.css")):
        css = path.read_text()
        assert problems(css) == [], path.name
        low = [c.as_dict() for c in check(css) if not c.ok or c.ratio is None]
        assert low == [], path.name


# ── what a theme may hold ─────────────────────────────────────────────────────


@pytest.mark.parametrize("css", [
    "a { background: URL('//example.com/x.png'); }",
    "a { background: url(ftp://example.com/x.png); }",
    '@import "https://example.com/x.css";',
    "@import url(https://example.com/x.css);",
    "a { background: image-set('x.png' 1x); }",
    r"a { background: u\72l(https://example.com/x.png); }",
    'a { background: url("https://example.com/x.png" x); }',
    'a { background: url("https://example.com/x.png\n"); }',
])
def test_a_theme_cannot_load_more_than_images(css):
    assert problems(css)


@pytest.mark.parametrize("css,addresses", [
    (":root { --bg: #000; }", []),
    ('a::before { content: "\\2192 url(https://not.loaded) @import"; }', []),
    ("a { background: url(data:image/png;base64,AAAA); }", []),
    ('a { fill: url("#grad"); }', []),
    ("/* url(https://example.com) in a comment */ a { color: red; }", []),
    ("a { background: url(https://example.com/x.png) } b { background: URL( '~/My \"b\" (1).jpg' ) }",
     ["https://example.com/x.png", '~/My "b" (1).jpg']),
    ('a { background: url("/a\\"b.png") } b { background: url(file:///x.png) }', ['/a"b.png', "file:///x.png"]),
])
def test_what_a_theme_can_hold(css, addresses):
    assert problems(css) == []
    assert _themes.image_addresses(css) == addresses


def test_no_address_outside_the_manager_reaches_the_browser(tmp_path):
    """Including one behind a line end that CSS reads as closing a string."""
    store = ThemeStore(tmp_path)
    for n, css in enumerate(["a { background: url(https://example.com/x.png) }",
                             'a { content: "x\f } b { background: url(https://example.com/x.png) } c { content: "" }',
                             "a { background: url(/etc/x.png), url('https://example.com/*') }"]):
        store.save(f"t{n}", css)
        served = store.served(f"t{n}")
        assert "theme-image?name=" in served and "example.com" not in served and "/etc" not in served


def test_a_theme_too_big_is_refused():
    assert problems("a{}" + " " * _themes.MAX_BYTES)


# ── contrast ──────────────────────────────────────────────────────────────────


def test_contrast_follows_the_theme_and_its_mixes():
    dim = ":root { --text: #777777; --surface: #888888; --bg: #888888; }"
    low = {(c.appearance, c.fg) for c in check(dim) if not c.ok}
    assert ("light", "--text") in low and ("dark", "--text") in low
    # Mixed variables follow the base colors they mix.
    assert ("light", "--text-muted") in low

    only_dark = "[data-theme=dark] { --text: #202020; }"
    low = {(c.appearance, c.fg) for c in check(only_dark) if not c.ok}
    assert ("dark", "--text") in low and ("light", "--text") not in low


@pytest.mark.parametrize("value,expected", [
    ("#ff0000", (1, 0, 0, 1)),
    ("rgb(0 128 255 / 50%)", (0, 128 / 255, 1, 0.5)),
    ("rgba(0, 0, 0, .25)", (0, 0, 0, 0.25)),
    ("hsl(120, 100%, 50%)", (0, 1, 0, 1)),
    ("white", (1, 1, 1, 1)),
    ("color-mix(in srgb, #ff0000 50%, #0000ff)", (0.5, 0, 0.5, 1)),
    ("color-mix(in srgb, #ff0000 40%, transparent)", (1, 0, 0, 0.4)),
    ("oklch(1 0 0)", (1, 1, 1, 1)),
])
def test_colors_read_as_the_browser_reads_them(value, expected):
    got = _themes.parse_color(value)
    assert got is not None and all(abs(a - b) < 0.01 for a, b in zip(got, expected)), got


# ── the store ─────────────────────────────────────────────────────────────────


def test_the_store_saves_switches_and_deletes(tmp_path):
    store = ThemeStore(tmp_path / "themes")
    assert store.active() == "default"
    with pytest.raises(ThemeError):
        store.save("nord", ":root{}")             # a built-in's name
    with pytest.raises(ThemeError):
        store.save("Bad Name", ":root{}")
    with pytest.raises(ThemeError):
        store.save("mine", "@import 'x.css';")
    v0 = store.version()
    store.save("mine", ":root { --bg: #101010; }")
    assert store.version() != v0
    store.set_active("mine")
    assert store.active() == "mine" and "--bg: #101010" in store.served(None)

    with pytest.raises(ThemeError):
        store.save_image("mine", b"not an image")
    assert store.save_image("mine", PNG) == "png"
    served = store.served("mine")
    assert 'url("theme-image?name=mine&v=' in served
    # An image shows through by default; the theme's own opacities come after and win.
    assert served.index("--bar-opacity: 15%") < served.index("--bg: #101010")

    # A file edited on the manager behind the API, so it now imports something, is not served.
    (tmp_path / "themes" / "mine.css").write_text("@import 'x.css';")
    assert "is not used" in store.served("mine")

    assert store.delete("mine")
    assert store.active() == "default" and store.image("mine") is None


# ── the manager ───────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def mgr(tmp_path_factory):
    root = tmp_path_factory.mktemp("themes")
    proc, server, _ = _start_manager(root)
    server.themes_dir = root / "mlsweep" / "themes"
    try:
        yield server
    finally:
        _teardown_manager(proc)


def _get(server, path):
    import urllib.request
    with urllib.request.urlopen(server.url + path, timeout=10) as resp:
        return resp.status, resp.headers.get_content_type(), resp.read()


def test_the_api_saves_checks_and_switches_themes(mgr):
    status, body = call(mgr, "GET", "/api/themes")
    assert status == 200 and body["active"] == "default"
    assert {"default", "nord", "solarized"} <= {t["name"] for t in body["themes"]}

    status, body = call(mgr, "PUT", "/api/themes/api-test", {"css": ":root { --text: #fafafa; }"})
    assert status == 200
    assert any(c["fg"] == "--text" and c["appearance"] == "light" for c in body["low_contrast"])

    status, body = call(mgr, "PUT", "/api/themes/api-test", {"css": "@import 'x.css';"})
    assert status == 400 and "@import" in body["error"]

    status, body = call(mgr, "POST", "/api/themes/check", {"name": "nord"})
    assert status == 200 and body["problems"] == [] and all(c["ok"] for c in body["contrast"])

    assert call(mgr, "PUT", "/api/themes", {"active": "api-test"})[0] == 200
    status, ctype, css = _get(mgr, "/static/theme.css")    # no token: a stylesheet link sends none
    assert status == 200 and ctype == "text/css" and b"#fafafa" in css
    assert b"--surface" in _get(mgr, "/static/theme.css?name=nord")[2]

    status, body = call(mgr, "PUT", "/api/themes/api-test/image", raw=PNG)
    assert status == 200 and body["image"] == "png"
    status, ctype, data = _get(mgr, "/static/theme-image?name=api-test")
    assert status == 200 and ctype == "image/png" and data == PNG
    assert b"--theme-background-image" in _get(mgr, "/static/theme.css")[2]
    assert call(mgr, "PUT", "/api/themes/nord/image", raw=PNG)[0] == 400

    assert call(mgr, "DELETE", "/api/themes/api-test")[0] == 200
    assert call(mgr, "GET", "/api/themes")[1]["active"] == "default"
    assert call(mgr, "DELETE", "/api/themes/nord")[0] == 400


class _Site(http.server.BaseHTTPRequestHandler):
    hits: ClassVar[list[str]] = []

    def do_GET(self):
        self.hits.append(self.path)
        data = {"/a.png": PNG, "/page": b"<html>"}.get(self.path)
        self.send_response(200 if data else 404)
        self.end_headers()
        self.wfile.write(data or b"")

    def log_message(self, *args):
        pass


@pytest.fixture
def site():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Site)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def _images_of(server, name):
    """(status, body) of each image theme *name*'s stylesheet points at."""
    css = _get(server, f"/static/theme.css?name={name}")[2].decode()
    return [call(server, "GET", "/static/" + u) for u in re.findall(r'url\("(theme-image[^"]+)"\)', css)]


def test_a_theme_can_name_files_on_disk_and_images_on_the_web(mgr, site, tmp_path):
    picture, secret = tmp_path / "my picture (1).png", tmp_path / "secret.png"
    picture.write_bytes(PNG)
    secret.write_text("token=abc")
    css = f':root {{ --theme-background-image: url("{picture}"); }} nav {{ background: url({site}/a.png); }}'
    status, body = call(mgr, "PUT", "/api/themes/named", {"css": css})
    assert (status, body["image_problems"]) == (200, [])
    assert _images_of(mgr, "named") == [(200, PNG), (200, PNG)]
    assert _Site.hits.count("/a.png") == 1     # downloaded once, then the manager's own copy
    assert b"--bg-opacity: 65%" in _get(mgr, "/static/theme.css?name=named")[2]

    # What is not an image is never sent, and the author is told.
    css = f"a {{ background: url({secret}), url({tmp_path}/none.png), url({site}/page), url({site}/gone); }}"
    status, body = call(mgr, "PUT", "/api/themes/named", {"css": css})
    assert status == 200 and len(body["image_problems"]) == 4
    assert [s for s, _ in _images_of(mgr, "named")] == [404] * 4
    assert call(mgr, "POST", "/api/themes/check", {"name": "named"})[1]["image_problems"] == body["image_problems"]

    # Only what a theme names is served.
    key = _themes.image_key(str(picture))
    assert call(mgr, "GET", f"/static/theme-image?name=named&at={key}")[0] == 404
    call(mgr, "DELETE", "/api/themes/named")


# ── a page ────────────────────────────────────────────────────────────────────


@pytest.fixture
def page():
    if CHROME is None:
        pytest.skip("no Chromium-family browser installed")
    b = Browser(CHROME)
    yield b
    b.close()


def _bg(page):
    return page.eval("getComputedStyle(document.body).backgroundColor")


def test_a_page_shows_the_managers_theme_and_follows_changes(mgr, page):
    page.goto(static_url(mgr, "logs.html"))
    page.wait_for("typeof MLTheme === 'object' && document.readyState === 'complete'")
    stock = _bg(page)

    call(mgr, "PUT", "/api/themes/live", {"css": ":root { --bg: #102030; }"})
    call(mgr, "PUT", "/api/themes", {"active": "live"})
    page.wait_for(f"getComputedStyle(document.body).backgroundColor !== {json.dumps(stock)}", timeout=15)
    assert _bg(page) == "rgb(16, 32, 48)"

    # An edit to the file on the manager, behind the API's back, reaches the page too.
    (mgr.themes_dir / "live.css").write_text(":root { --bg: #203040; }")
    page.wait_for("getComputedStyle(document.body).backgroundColor === 'rgb(32, 48, 64)'", timeout=15)

    # Charts read the theme's colors through MLTheme, whatever form the variable takes.
    assert page.eval("MLTheme.color('--bg')") == "rgb(32, 48, 64)"
    assert re.fullmatch(r"rgb\(\d+, \d+, \d+\)", page.eval("MLTheme.color('--border')"))
    assert page.eval("MLTheme.series().length") == 15
    call(mgr, "PUT", "/api/themes", {"active": "default"})
    call(mgr, "DELETE", "/api/themes/live")


def test_a_browser_can_pick_its_own_theme_and_an_address_can_try_one(mgr, page):
    page.goto(static_url(mgr, "experiments.html", theme="high-contrast"))
    page.wait_for("document.readyState === 'complete'")
    page.eval("document.documentElement.setAttribute('data-theme', 'dark')")
    assert _bg(page) == "rgb(0, 0, 0)"
    assert page.eval("document.documentElement.dataset.page") == "experiments"

    page.goto(static_url(mgr, "experiments.html"))
    page.wait_for("typeof MLTheme === 'object'")
    page.eval("MLTheme.pick('solarized')")
    page.wait_for("document.getElementById('ml-theme').getAttribute('href').includes('solarized')")
    time.sleep(0.3)
    page.eval("document.documentElement.setAttribute('data-theme', 'dark')")
    assert _bg(page) == "rgb(0, 43, 54)"
    page.eval("MLTheme.pick('')")


def test_the_theme_menu_lists_the_managers_themes(mgr, page):
    page.goto(static_url(mgr, "system.html"))
    page.wait_for("document.getElementById('theme-pick') !== null")
    page.eval("document.getElementById('theme-pick').click()")
    page.wait_for("document.querySelector('.ml-ctx') !== null")
    labels = page.eval("[...document.querySelectorAll('.ml-ctx-item .l')].map(e => e.textContent)")
    assert labels[0] == "The manager's (default)" and {"nord", "paper", "solarized"} <= set(labels)
    page.eval("[...document.querySelectorAll('.ml-ctx-item')].find(e => e.textContent.startsWith('nord')).click()")
    page.wait_for("document.getElementById('ml-theme').getAttribute('href').includes('name=nord')")
    page.eval("MLTheme.pick('')")


def test_opacity_lets_the_image_through_panels_but_not_menus(mgr, page):
    call(mgr, "PUT", "/api/themes/glass", {"css": ":root { --panel-opacity: 50%; }"})
    page.goto(static_url(mgr, "logs.html", theme="glass"))
    page.wait_for("document.readyState === 'complete'")
    page.eval("document.documentElement.setAttribute('data-theme', 'dark')")
    alpha = "c => (c.match(/[\\d.]+/g)[3] ?? '1')"
    assert page.eval(f"({alpha})(getComputedStyle(document.getElementById('sidebar')).backgroundColor)") == "0.5"
    page.eval("mlMenuAt(10, 10, [{label: 'x'}])")
    assert page.eval(f"({alpha})(getComputedStyle(document.querySelector('.ml-ctx')).backgroundColor)") == "1"
    call(mgr, "DELETE", "/api/themes/glass")


def test_a_page_shows_a_picture_from_disk_and_notices_a_new_one(mgr, page, tmp_path):
    picture = tmp_path / "wall.png"
    picture.write_bytes(PNG)
    css = f':root {{ --theme-background-image: url("{picture}"); }}'
    call(mgr, "PUT", "/api/themes/wall", {"css": css})
    page.goto(static_url(mgr, "logs.html", theme="wall"))
    page.wait_for("document.readyState === 'complete'")
    background = "getComputedStyle(document.body).backgroundImage"
    before = page.eval(background)
    assert "/static/theme-image?name=wall" in before
    loads = f"new Promise(r => {{ const i = new Image(); i.onload = () => r(i.naturalWidth); " \
            f"i.onerror = () => r(0); i.src = {background}.slice(5, -2); }})"
    assert page.eval(loads) == 1
    time.sleep(2)
    picture.write_bytes(PNG + b"\0")
    page.wait_for(f"{background} !== {json.dumps(before)}", timeout=15)
    call(mgr, "DELETE", "/api/themes/wall")


def test_shape_and_font_variables_reach_the_page(mgr, page):
    """Buttons and checkboxes too, which browsers otherwise draw their own way."""
    css = (":root { --radius-md: 0px; --radius-lg: 11px; --font-sans: Alpha; --font-heading: Beta; --font-reading: Gamma;"
           " --control-accent: #010203; --scrollbar: #040506 transparent; }")
    call(mgr, "PUT", "/api/themes/shape", {"css": css})
    page.goto(static_url(mgr, "experiments.html", theme="shape"))
    page.wait_for("document.readyState === 'complete' && document.querySelector('h2') !== null")
    page.eval("mlMenuAt(10, 10, [{label: 'x'}]);"
              " document.body.insertAdjacentHTML('beforeend', '<button class=btn-sm>b</button><input type=checkbox>')")
    look = lambda sel, prop: page.eval(f"getComputedStyle(document.querySelector('{sel}')).{prop}")
    assert (look(".btn-sm", "borderRadius"), look(".ml-ctx", "borderRadius")) == ("0px", "11px")
    assert (look(".btn-sm", "fontFamily"), look("h2", "fontFamily")) == ("Alpha", "Beta")
    assert look("input[type=checkbox]", "accentColor") == "rgb(1, 2, 3)"
    assert look("body", "scrollbarColor") == "rgb(4, 5, 6) rgba(0, 0, 0, 0)"
    call(mgr, "DELETE", "/api/themes/shape")
