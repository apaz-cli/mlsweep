"""The manager's theme routes (see ``_themes`` for what a theme is).

Pages load ``/static/theme.css`` and ``/static/theme-image``, which need no
token like the rest of ``/static/``: a stylesheet link cannot send one.  The
API under ``/api/themes`` lists, saves and checks themes, and ``/ws/theme``
tells open pages when anything changed.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import time
from typing import Any

import aiohttp
import yarl
from aiohttp import web

from mlsweep._manager_http import (
    DIR_KEY,
    SOCKETS_KEY,
    STATE_KEY,
    _error_response,
    _json_response,
)
from mlsweep._manager_state import ManagerState
from mlsweep._themes import (
    IMAGE_TYPES,
    MAX_IMAGE_BYTES,
    ThemeError,
    ThemeStore,
    check,
    check_image,
    image_addresses,
    image_kind,
    is_web,
    problems,
)

theme_routes = web.RouteTableDef()

# How often an open page's socket looks for changed theme files.  Files can
# change behind the API's back (an agent on the manager writes them), so the
# socket looks at the files rather than waiting for API calls.
_POLL_SECONDS = 1.5


def _themes(request: web.Request) -> ThemeStore:
    return ThemeStore(request.config_dict[DIR_KEY] / "themes")


def _io(request: web.Request, fn: Any, *args: Any) -> asyncio.Future[Any]:
    state: ManagerState = request.config_dict[STATE_KEY]
    return state.run_io(fn, *args)


_MAX_REDIRECTS = 5


async def _public_web_address(url: str) -> bool:
    """True if *url* is http(s) and its host is only ever a public internet address.

    A theme's own address can be anything its author chose, but a site it names
    must not redirect the manager to loopback or the private network.
    """
    parts = yarl.URL(url)
    if parts.scheme not in ("http", "https") or not parts.host:
        return False
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(parts.host, parts.port or 443)
    except OSError:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%", 1)[0])
        if not ip.is_global or ip.is_multicast:
            return False
    return bool(infos)


class _WebImages:
    """Downloads the web images themes name, each once at a time.

    ``/static/theme-image`` needs no token, so a failed download is remembered
    for a minute rather than tried again on every request.
    """

    def __init__(self) -> None:
        self.locks: dict[str, asyncio.Lock] = {}
        self.failed: dict[str, tuple[float, str]] = {}

    async def fetch(self, request: web.Request, address: str) -> None:
        """Make sure the copy of *address* is on disk; a ThemeError if it cannot be had."""
        store = _themes(request)
        async with self.locks.setdefault(address, asyncio.Lock()):
            if await _io(request, store.file_at(address).is_file):
                return
            when, why = self.failed.get(address, (0.0, ""))
            if why and time.monotonic() - when < 60:
                raise ThemeError(why)
            try:
                data = await self._download(address)
            except ThemeError as e:
                self.failed[address] = (time.monotonic(), str(e))
                raise
            self.failed.pop(address, None)
            await _io(request, store.keep_web_image, address, data)

    async def _download(self, address: str) -> bytes:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; mlsweep)", "Accept": "image/*"}
        data = bytearray()
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30), headers=headers) as session:
                url = address
                for _ in range(_MAX_REDIRECTS + 1):
                    async with session.get(url, allow_redirects=False) as resp:
                        if resp.status in (301, 302, 303, 307, 308) and "Location" in resp.headers:
                            url = str(resp.url.join(yarl.URL(resp.headers["Location"])))
                            if not await _public_web_address(url):
                                raise ThemeError(f"{address}: the site redirected to a private address")
                            continue
                        if resp.status != 200:
                            raise ThemeError(f"{address}: the site answered HTTP {resp.status}")
                        async for chunk in resp.content.iter_chunked(1 << 16):
                            data += chunk
                            if len(data) > MAX_IMAGE_BYTES:
                                raise ThemeError(f"{address}: the image is over {MAX_IMAGE_BYTES // (1024 * 1024)} MB")
                        break
                else:
                    raise ThemeError(f"{address}: the site redirected more than {_MAX_REDIRECTS} times")
        except ThemeError:
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as e:
            raise ThemeError(f"{address}: could not download it ({str(e) or type(e).__name__})") from e
        if image_kind(bytes(data[:16])) is None:
            raise ThemeError(f"{address}: not a PNG, JPEG, WebP, GIF or AVIF image "
                             "(link to the picture itself, not the page it is on)")
        return bytes(data)


WEB_IMAGES_KEY: web.AppKey[_WebImages] = web.AppKey("mlsweep_theme_web_images", _WebImages)


def add_theme_routes(app: web.Application) -> None:
    app[WEB_IMAGES_KEY] = _WebImages()
    app.add_routes(theme_routes)


async def _usable(request: web.Request, address: str) -> web.FileResponse:
    """The image at *address*, downloaded if need be; a ThemeError if it cannot be used."""
    if is_web(address):
        await request.config_dict[WEB_IMAGES_KEY].fetch(request, address)
    path = _themes(request).file_at(address)
    ext = await _io(request, check_image, path, address)
    return web.FileResponse(path, headers={"Content-Type": IMAGE_TYPES[ext]})


UNSAVED_IMAGE = "cannot use this image until a saved theme names it; save the theme to see why"


def _saved_addresses(store: ThemeStore) -> set[str]:
    """Every image address a theme on the manager names."""
    return {a for t in store.list() for a in store.addresses(str(t["name"]))}


async def _image_problems(request: web.Request, css: str, *, saved_only: bool = False) -> list[str]:
    """Why each image *css* names cannot be shown; [] if all can.

    With *saved_only*, an address no saved theme names is neither fetched nor
    opened, and gets one message whatever is there, so checking a theme cannot
    probe the manager's network or disk.
    """
    out = []
    saved = await _io(request, _saved_addresses, _themes(request)) if saved_only else set()
    for address in image_addresses(css):
        if saved_only and address not in saved:
            out.append(f"{address[:200]}: {UNSAVED_IMAGE}")
            continue
        try:
            await _usable(request, address)
        except ThemeError as e:
            out.append(str(e))
    return out


def _low_contrast(css: str) -> list[dict[str, object]]:
    return [c.as_dict() for c in check(css) if not c.ok]


@theme_routes.get("/static/theme.css")
async def handle_theme_css(request: web.Request) -> web.Response:
    """The stylesheet pages link last: the manager's theme, or ``?name=``'s."""
    css = await _io(request, _themes(request).served, request.query.get("name") or None)
    return web.Response(text=css, content_type="text/css")


@theme_routes.get("/static/theme-image")
async def handle_theme_image(request: web.Request) -> web.StreamResponse:
    """An image of theme ``?name=``: the one its CSS names that ``?at=`` stands for, or its uploaded one."""
    name, at = request.query.get("name", ""), request.query.get("at")
    store = _themes(request)
    if at is not None:
        address = await _io(request, store.address_for, name, at)
        try:
            if address is not None:
                return await _usable(request, address)
        except ThemeError:
            pass   # `mlsweep theme check` says why; this route is open to anyone
        return _error_response("this theme has no such image", status=404)
    path = await _io(request, store.image, name)
    if path is None:
        return _error_response("this theme has no image", status=404)
    return web.FileResponse(path, headers={"Content-Type": IMAGE_TYPES[path.suffix[1:]]})


@theme_routes.get("/api/themes")
async def handle_list_themes(request: web.Request) -> web.Response:
    """``{"active", "themes": [{"name", "builtin", "image"}], "dir"}``."""
    store = _themes(request)
    active, themes = await _io(request, lambda: (store.active(), store.list()))
    return _json_response({"active": active, "themes": themes, "dir": str(store.root)})


@theme_routes.put("/api/themes")
async def handle_set_active_theme(request: web.Request) -> web.Response:
    """Body ``{"active": NAME}``: make NAME the manager's theme."""
    try:
        body = await request.json()
        name = body["active"]
        assert isinstance(name, str)
    except (ValueError, KeyError, TypeError, AssertionError):
        return _error_response('send {"active": "<theme name>"}')
    try:
        await _io(request, _themes(request).set_active, name)
    except ThemeError as e:
        return _error_response(str(e), status=404)
    return _json_response({"active": name})


@theme_routes.post("/api/themes/check")
async def handle_check_theme(request: web.Request) -> web.Response:
    """Body ``{"css"}`` or ``{"name"}``: what saving it would refuse, and its contrast."""
    try:
        body = await request.json()
        assert isinstance(body, dict)
    except (ValueError, AssertionError):
        return _error_response('send {"css": "..."} or {"name": "..."}')
    css = body.get("css")
    if css is None and isinstance(body.get("name"), str):
        css = await _io(request, _themes(request).css, body["name"])
        if css is None:
            return _error_response(f"no theme named {body['name']!r}", status=404)
    if not isinstance(css, str):
        return _error_response('send {"css": "..."} or {"name": "..."}')
    bad = await _io(request, problems, css)
    try:
        results = await _io(request, check, css)
    except ThemeError:
        results = []   # its var()s expand too far, which problems() reports
    images = [] if bad else await _image_problems(request, css, saved_only=True)
    return _json_response({"problems": bad, "image_problems": images, "contrast": [c.as_dict() for c in results]})


@theme_routes.get("/api/themes/{name}")
async def handle_get_theme(request: web.Request) -> web.Response:
    """``{"name", "builtin", "css", "image"}`` of one theme."""
    name = request.match_info["name"]
    store = _themes(request)
    css = await _io(request, store.css, name)
    if css is None:
        return _error_response(f"no theme named {name!r}", status=404)
    builtin = any(t["name"] == name and t["builtin"] for t in await _io(request, store.list))
    image = await _io(request, store.image, name)
    return _json_response({"name": name, "builtin": builtin, "css": css, "image": image is not None})


@theme_routes.put("/api/themes/{name}")
async def handle_save_theme(request: web.Request) -> web.Response:
    """Body ``{"css"}``: save it as theme *name*.  The reply lists low-contrast pairs and unusable images."""
    name = request.match_info["name"]
    try:
        css = (await request.json())["css"]
        assert isinstance(css, str)
    except (ValueError, KeyError, TypeError, AssertionError):
        return _error_response('send {"css": "<the theme\'s CSS>"}')
    try:
        await _io(request, _themes(request).save, name, css)
    except ThemeError as e:
        return _error_response(str(e))
    return _json_response({"name": name, "low_contrast": await _io(request, _low_contrast, css),
                           "image_problems": await _image_problems(request, css)})


@theme_routes.delete("/api/themes/{name}")
async def handle_delete_theme(request: web.Request) -> web.Response:
    name = request.match_info["name"]
    try:
        gone = await _io(request, _themes(request).delete, name)
    except ThemeError as e:
        return _error_response(str(e))
    if not gone:
        return _error_response(f"no saved theme named {name!r}", status=404)
    return _json_response({"deleted": name})


@theme_routes.put("/api/themes/{name}/image")
async def handle_put_theme_image(request: web.Request) -> web.Response:
    """The body (a PNG, JPEG, WebP, GIF or AVIF file) becomes theme *name*'s image."""
    name = request.match_info["name"]
    too_big = f"the image is over {MAX_IMAGE_BYTES // (1024 * 1024)} MB"
    if request.content_length is not None and request.content_length > MAX_IMAGE_BYTES:
        return _error_response(too_big, status=413)
    data = bytearray()
    async for chunk in request.content.iter_chunked(1 << 20):
        data += chunk
        if len(data) > MAX_IMAGE_BYTES:
            return _error_response(too_big, status=413)
    try:
        ext = await _io(request, _themes(request).save_image, name, bytes(data))
    except ThemeError as e:
        return _error_response(str(e))
    return _json_response({"name": name, "image": ext, "bytes": len(data)})


@theme_routes.delete("/api/themes/{name}/image")
async def handle_delete_theme_image(request: web.Request) -> web.Response:
    name = request.match_info["name"]
    if not await _io(request, _themes(request).delete_image, name):
        return _error_response(f"theme {name!r} has no image of its own", status=404)
    return _json_response({"name": name, "image": None})


@theme_routes.get("/ws/theme")
async def handle_ws_theme(request: web.Request) -> web.StreamResponse:
    """Sends ``{"version"}`` on connecting and again whenever a theme changes."""
    ws = web.WebSocketResponse(heartbeat=30)
    await ws.prepare(request)
    request.config_dict[SOCKETS_KEY].add(ws)
    store = _themes(request)
    sent = None
    try:
        while not ws.closed:
            version = await _io(request, store.version)
            if version != sent:
                await ws.send_str(json.dumps({"version": version}))
                sent = version
            try:
                msg = await ws.receive(timeout=_POLL_SECONDS)
            except asyncio.TimeoutError:
                continue
            if msg.type in (web.WSMsgType.CLOSE, web.WSMsgType.CLOSING, web.WSMsgType.CLOSED,
                            web.WSMsgType.ERROR):
                break
    except (ConnectionError, asyncio.CancelledError):
        pass
    return ws
