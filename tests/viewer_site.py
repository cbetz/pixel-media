"""What the viewer's browser tests stand on. Not a test module.

A site is a temporary folder laid out like a host would hold the project:

    <site>/viewer            -> the repository's viewer/ (a link: the files under test)
    <site>/output/media/tiles/<version>/{map.json, map.dzi, map_files/}

served on 127.0.0.1 at a free port (other checks may be running servers of
their own, so no port is assumed). The map is a synthetic test pattern made
here: a grid with frame names on Media's frame lattice, cut with the same
Deep Zoom settings as scripts/16_build_tiles.py, with a map.json that holds
what the viewer reads. It needs neither the network nor any downloaded data
(not even the borough line: the outline here is a made-up shape with a hole,
so the tests can tell a point in the outline from a point in a box).

The lon/lat -> pixel fit written into map.json is fitted here, and the tests
compare what the page does with it against the projection itself
(true_px), so the fit, viewer/projection.js and the page check each other.

Browsers started with launch() cannot resolve any host but 127.0.0.1: a test
that tried to reach the real geocoder would fail instead of sending anything.
The geocoder's answers come from tests/fixtures/geocoder/recorded.json.
"""

from __future__ import annotations

import contextlib
import functools
import http.server
import json
import shutil
import threading
import urllib.parse
from pathlib import Path

import numpy as np

from pixelmedia.projection import REPO_ROOT, IsoCamera, load_config, local_frame

VIEWER = REPO_ROOT / "viewer"
RECORDED = json.loads((REPO_ROOT / "tests" / "fixtures" / "geocoder" / "recorded.json").read_text())

# Media's frames: config/media_borough.json keeps 28 of its lattice rectangle's
# frames, columns 2 to 9 and rows 2 to 6 (tests/test_viewer.py checks this
# list against the config where the borough line is on disk). (col, row):
MEDIA_FRAMES = [
    (2, 2), (3, 2), (4, 2), (5, 2), (6, 2), (7, 2),
    (2, 3), (3, 3), (4, 3), (5, 3), (6, 3), (7, 3), (8, 3), (9, 3),
    (2, 4), (3, 4), (4, 4), (5, 4), (6, 4), (7, 4), (8, 4),
    (3, 5), (4, 5), (5, 5), (6, 5), (7, 5),
    (4, 6), (5, 6),
]
CELL = 1024
RECT_ORIGIN = (-5120, -4096)   # screen px of the rectangle's frame (0, 0)
# The map is the union of the kept frames: its pixel (0, 0) is the corner of
# the leftmost column and the top row that have a frame
COL0, ROW0 = min(c for c, _ in MEDIA_FRAMES), min(r for _, r in MEDIA_FRAMES)
ORIGIN = (RECT_ORIGIN[0] + COL0 * CELL, RECT_ORIGIN[1] + ROW0 * CELL)   # (-3072, -2048)
COLS = max(c for c, _ in MEDIA_FRAMES) - COL0 + 1
ROWS = max(r for _, r in MEDIA_FRAMES) - ROW0 + 1
WIDTH, HEIGHT = COLS * CELL, ROWS * CELL   # 8192 x 5120

# The box the fit covers: the ground Media's frames show, plus a margin
BOUNDS = [-75.4036, 39.9093, -75.3740, 39.9323]
# A made-up outline (lon, lat), well inside BOUNDS, with a hole in it
OUTLINE = [(-75.3990, 39.9135), (-75.3800, 39.9130), (-75.3795, 39.9285), (-75.3985, 39.9290)]
HOLE = [(-75.3859, 39.9241), (-75.3847, 39.9241), (-75.3847, 39.9249), (-75.3859, 39.9249)]
IN_HOLE = (-75.3853, 39.9245)            # inside the outline's box, in its hole
WEST_OF_OUTLINE = (-75.4020, 39.9200)    # inside BOUNDS, outside the outline

BACKGROUND = (204, 214, 227)
ORIGIN_CREDIT = ("Code and method: Pixel Philly by Stephen Stirling (MIT licence), "
                 "which in turn credits isometric-nyc and tiny.london.")
DATA_CREDITS = ["Aerial imagery: a made-up source for this test (2021)", "Lidar: another made-up source (2024)",
                "© OpenStreetMap contributors"]


@functools.cache
def _camera():
    cfg = load_config("media_borough")
    return local_frame(cfg), IsoCamera.from_config(cfg)


def true_px(lon, lat, origin=ORIGIN):
    """Map pixels of lon/lat at ground level by the projection itself (local
    metres, then the isometric camera), not by any fit. Accepts arrays."""
    frame, cam = _camera()
    e, n = frame.to_local(np.asarray(lon, float), np.asarray(lat, float))
    sx, sy = cam.world_to_screen(e, n, 0.0)
    return sx - origin[0], sy - origin[1]


def cubic_fit(bounds=BOUNDS, origin=ORIGIN, samples=40) -> dict:
    """map.json "fit": a cubic in lon/lat, least squares on a grid over
    `bounds`, in the term order viewer/projection.js evaluates."""
    west, south, east, north = bounds
    lon0, lat0, su, sv = (west + east) / 2, (south + north) / 2, (east - west) / 2, (north - south) / 2
    lon, lat = np.meshgrid(np.linspace(west, east, samples), np.linspace(south, north, samples))
    lon, lat = lon.ravel(), lat.ravel()
    px, py = true_px(lon, lat, origin)
    u, v = (lon - lon0) / su, (lat - lat0) / sv
    terms = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v, u**3, u * u * v, u * v * v, v**3], axis=-1)
    cx, *_ = np.linalg.lstsq(terms, px, rcond=None)
    cy, *_ = np.linalg.lstsq(terms, py, rcond=None)
    err = float(np.max(np.hypot(terms @ cx - px, terms @ cy - py)))
    assert err < 0.01, err
    return {"lon0": lon0, "lat0": lat0, "su": su, "sv": sv, "cx": cx.tolist(), "cy": cy.tolist(),
            "max_error_px": err, "bounds_wgs84": [west, south, east, north]}


def ring_px(lonlat, origin=ORIGIN) -> list[float]:
    """A lon/lat ring as map.json writes rings: [x0, y0, x1, y1, ...], one decimal."""
    x, y = true_px([p[0] for p in lonlat], [p[1] for p in lonlat], origin)
    return [round(float(v), 1) for pair in zip(x, y) for v in pair]


def _cell_image(col, row):
    """One frame of the test pattern: a tone, a grid every 128 px, a border and its name."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (CELL, CELL), ((236, 240, 244), (220, 227, 236))[(col + row) % 2])
    d = ImageDraw.Draw(img)
    for g in range(0, CELL, 128):
        d.line([(g, 0), (g, CELL - 1)], fill=(196, 204, 214))
        d.line([(0, g), (CELL - 1, g)], fill=(196, 204, 214))
    d.rectangle([0, 0, CELL - 1, CELL - 1], outline=(36, 52, 84), width=3)
    try:
        font = ImageFont.load_default(size=72)
    except (TypeError, OSError):  # Pillow without FreeType
        font = ImageFont.load_default()
    d.text((CELL / 2, CELL / 2), f"frame_{col:02d}_{row:02d}", fill=(24, 32, 48), font=font, anchor="mm")
    return img


def write_map(root: Path, version: str, *, name: str = "media", boundary: bool = True, **override) -> dict:
    """Cut the synthetic map into <root>/output/<name>/tiles/<version>/ and
    return its map.json. `override` replaces or (with None) removes keys."""
    import pyvips

    out = Path(root) / "output" / name / "tiles" / version
    out.mkdir(parents=True)
    blank = pyvips.Image.black(CELL, CELL, bands=3).copy(interpretation="srgb") + list(BACKGROUND)
    kept = {(c - COL0, r - ROW0): (c, r) for c, r in MEDIA_FRAMES}
    tiles = []
    for r in range(ROWS):
        for c in range(COLS):
            if (c, r) not in kept:
                tiles.append(blank.cast("uchar"))
                continue
            a = np.asarray(_cell_image(*kept[(c, r)]))
            tiles.append(pyvips.Image.new_from_memory(a.tobytes(), CELL, CELL, 3, "uchar").copy(interpretation="srgb"))
    # The builder's settings: 512 px tiles, no overlap, lossless WebP
    pyvips.Image.arrayjoin(tiles, across=COLS).dzsave(str(out / "map"), tile_size=512, overlap=0, layout="dz",
                                                      suffix=".webp[lossless]")
    description = "Synthetic test pattern made by the viewer's tests. Not a map."
    meta = {
        "area": name,
        "label": "Media Borough, Pennsylvania (viewer test pattern)",
        "areas": [{"area": "media_borough", "label": "Media Borough, Pennsylvania", "cells": len(MEDIA_FRAMES)}],
        "version": version,
        "stage": "synthetic",
        "preview": True,
        "description": description,
        "dzi": "map.dzi",
        "layers": {"illustration": "map.dzi"},
        "width": WIDTH,
        "height": HEIGHT,
        "tile_size": 512,
        "background": "#%02x%02x%02x" % BACKGROUND,
        "fit": cubic_fit(),
        "lattice_origin_px": list(ORIGIN),
        "boundary": {"rings": [ring_px(OUTLINE), ring_px(HOLE)]},
        "frames": {"count": len(MEDIA_FRAMES), "sha256": "0123456789abcdef" * 4},
        "built": "2026-11-24",
        "built_at": "2026-11-24T12:00:00Z",
        "build_id": "b1d2c3a4e5f6",
        "credits": f"{description} Data: {' · '.join(DATA_CREDITS)}. {ORIGIN_CREDIT}",
        "data_credits": DATA_CREDITS,
        "data_sources": [{"credit": c, "licenses": [f"Made-up terms for source {i}."], "files": [f"file_{i}"]}
                         for i, c in enumerate(DATA_CREDITS)],
        "origin_credit": ORIGIN_CREDIT,
    }
    if not boundary:
        del meta["boundary"]
    for key, value in override.items():
        if value is None:
            meta.pop(key, None)
        else:
            meta[key] = value
    (out / "map.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def link_viewer(root: Path) -> None:
    """<root>/viewer -> the repository's viewer/ (copied where links can't be made)."""
    try:
        (Path(root) / "viewer").symlink_to(VIEWER, target_is_directory=True)
    except OSError:
        shutil.copytree(VIEWER, Path(root) / "viewer")


class _Handler(http.server.SimpleHTTPRequestHandler):
    # What a static host would send, whatever this machine's own type table says
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript",
                      ".json": "application/json", ".dzi": "application/xml", ".webp": "image/webp",
                      ".css": "text/css", ".html": "text/html"}

    def log_message(self, *args):  # quiet
        pass


class _Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    # Connections the system holds until this (Python) server gets round to
    # accepting them. The standard library's 5 is fewer than the 6 a browser
    # opens to one host at once, and every tile is a connection of its own
    # here: on a busy machine the overflow was refused, and the page's tile
    # requests failed with net::ERR_SOCKET_NOT_CONNECTED (6 runs of 8, Nov. 24).
    request_queue_size = 128

    def handle_error(self, request, client_address):
        # A browser that closes a page mid-download is not an error worth a traceback
        import sys

        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


@contextlib.contextmanager
def serve(root: Path):
    """Serve `root` on 127.0.0.1 at a free port; yields "http://127.0.0.1:<port>"."""
    handler = functools.partial(_Handler, directory=str(root))
    server = _Server(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def launch(playwright):
    """Chromium that can resolve no host but 127.0.0.1."""
    return playwright.chromium.launch(args=["--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1"])


# --- the geocoder, answered from the recording ------------------------------------

CENSUS = "https://geocoding.geo.census.gov/**"
DELCO = "https://gis.delcopa.gov/**"


def census_answer(address: str) -> dict:
    """The recorded answer for exactly this address text (KeyError if none was recorded)."""
    return RECORDED["census"]["answers"][address]


def matches(*places) -> dict:
    """A made-up answer in the geocoder's shape: places are (lon, lat, "MATCHED ADDRESS")."""
    return {"result": {"input": {}, "addressMatches": [
        {"coordinates": {"x": lon, "y": lat}, "matchedAddress": label} for lon, lat, label in places]}}


def answer_census(target, answer=None, *, script=None, status=200, seen=None):
    """Route the Census geocoder on a page or context. `answer`: a dict to
    answer every request with, or None to answer from the recording by the
    address sent. `script`: a whole response body instead (for a hostile
    one). `seen` collects {"url", "address", "callback", "headers"} per request."""
    def handle(route):
        req = route.request
        q = urllib.parse.parse_qs(urllib.parse.urlparse(req.url).query)
        address, callback = (q.get("address") or [""])[0], (q.get("callback") or [""])[0]
        if seen is not None:
            seen.append({"url": req.url, "address": address, "callback": callback, "query": q,
                         "headers": req.all_headers(), "resource_type": req.resource_type})
        if status != 200:
            route.fulfill(status=status, content_type="text/plain", body="error")
            return
        if script is not None:
            body = script.replace("CALLBACK", callback)
        else:
            body = f"/**/{callback}({json.dumps(answer if answer is not None else census_answer(address))});"
        route.fulfill(status=200, content_type="application/javascript", body=body)

    target.route(CENSUS, handle)


def wait_for_map(page, timeout=15000, tiles=True):
    """Until OpenSeadragon has opened the image and (tiles=True) stopped loading tiles."""
    page.wait_for_function(
        "(tiles) => { const v = window.OpenSeadragon && OpenSeadragon.getViewer(document.getElementById('map'));"
        " const it = v && v.world.getItemAt(0); return !!it && (!tiles || it.getFullyLoaded()); }", arg=tiles, timeout=timeout)


# In the page: the view's center and zoom in map pixels, and where the pin is
VIEW = """() => { const v = OpenSeadragon.getViewer(document.getElementById('map')), it = v.world.getItemAt(0);
  const c = it.viewportToImageCoordinates(v.viewport.getCenter(true));
  return { x: c.x, y: c.y, z: it.viewportToImageZoom(v.viewport.getZoom(true)) }; }"""
PIN = """() => { const pin = document.querySelector('.pin'); if (!pin) return null;
  const v = OpenSeadragon.getViewer(document.getElementById('map')), it = v.world.getItemAt(0);
  const r = pin.getBoundingClientRect(), m = document.getElementById('map').getBoundingClientRect();
  const at = it.viewerElementToImageCoordinates(new OpenSeadragon.Point(r.left - m.left, r.top - m.top));
  return { x: parseFloat(pin.dataset.x), y: parseFloat(pin.dataset.y), screen: [r.left, r.top], under: [at.x, at.y] }; }"""


# --- the places of the test map (viewer/places.js) ---------------------------------------------------
# Made up here, in the form scripts/36b_build_places.py writes: three "buildings" (their own px, cell 1)
# and three "grounds" (on a 4 px grid, no line). The hall has a notch in its right half, so a test can
# click inside its box and beside the place; the square lies under the spot where the tests' trolley
# stands; the theatre and the edge park are out of the opening view.
HALL_NOTCH = (80, 50, 160, 70)        # x0, y0, x1, y1 in the hall's own box: not the hall's


def places_doc(version: str) -> dict:
    from pixelmedia import places as pl

    def building(pid, name, kind, box, notch=None, **more):
        x0, y0, x1, y1 = box
        mask = np.ones((y1 - y0, x1 - x0), bool)
        if notch:
            mask[notch[1]:notch[3], notch[0]:notch[2]] = False
        return {"id": pid, "name": name, "kind": kind, "group": "civic", "cell": 1, "box": list(box),
                "at": [(x0 + x1) // 2, y0], **more, "runs": pl.runs(mask)}

    def ground(pid, name, kind, box, **more):
        x0, y0, x1, y1 = box
        return {"id": pid, "name": name, "kind": kind, "group": "park", "cell": 4, "box": list(box),
                "at": [(x0 + x1) // 2, (y0 + y1) // 2], **more, "outline": False,
                "runs": pl.runs(np.ones(((y1 - y0) // 4, (x1 - x0) // 4), bool))}

    return {"map_version": version, "width": COLS * CELL, "height": ROWS * CELL,
            "note": "Made-up places of the tests' map.", "places": [
                building("test-hall", "Test Hall", "Courthouse", (3600, 2500, 3760, 2620), HALL_NOTCH,
                         also=["court house", "town hall"]),
                building("test-theatre", "Test Theatre", "Theatre", (5200, 1200, 5300, 1280),
                         line="Opened in 1927.", also=["theater"]),
                building("first-church", "First Church", "Church", (4200, 3000, 4260, 3060)),
                ground("test-square", "Test Square", "Square", (3460, 2780, 3580, 2860)),
                ground("cherry-street-field", "Cherry Street Field", "Playing field", (2600, 3100, 2800, 3200),
                       also=["sports field"]),
                ground("edge-park", "Edge Park", "Park", (7600, 4800, 8000, 5000))]}


def write_places(root: Path, version: str, *, name: str = "media") -> dict:
    """The made-up places of the test map as <root>/output/<name>/places/<version>/places.json."""
    doc = places_doc(version)
    out = Path(root) / "output" / name / "places" / version
    out.mkdir(parents=True)
    (out / "places.json").write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    return doc
