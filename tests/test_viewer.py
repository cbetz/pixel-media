"""The viewer (viewer/): projection, the pages, what they request, address search,
and the two live layers (SEPTA's vehicles and the weather).

Three kinds of test:
- the lon/lat -> pixel fit and the outline test in JavaScript against Python
  (the generator's projection);
- what the files say (no analytics, no other site's resources, nothing left
  of the Philadelphia pages, placeholders for the images);
- the pages in headless Chromium, served from 127.0.0.1 beside a synthetic
  map (tests/viewer_site.py): they load and pan, ask no host but the one that
  serves them until a search is submitted, and a search drops its pin on the
  right pixel. The live layers are on where their files are, read only those
  files, and are off where they are not or where they are switched off.

The test site is laid out as a site is: the map at the default version is a
cut with vehicle files (a site is given v1, and v1 has them), so its page
shows both layers and asks for both layers' files. Beside it stand a second
cut that viewer.js names, with vehicle files of its own, and a cut that
viewer.js does not name, which has none and whose page asks for none.

Nothing here leaves the machine. The browser cannot resolve any host but
127.0.0.1, and the geocoder is answered from its recorded answers
(tests/fixtures/geocoder/recorded.json). No feed is asked: the vehicle and
weather files are made up here.
"""

import json
import re
import subprocess
import sys
import time
import tomllib
import urllib.parse
from types import SimpleNamespace

import numpy as np
import pytest

import viewer_site as vs
import viewer_site_images
from pixelmedia import projection
from pixelmedia.projection import REPO_ROOT, area_setup, load_config
from pixelmedia.viewer_geo import fit_lonlat_to_px

VIEWER = REPO_ROOT / "viewer"
needs_boundary = pytest.mark.skipif(not projection.CITY_LIMITS.exists(),
                                    reason="the borough boundary is not on this machine (04l)")

# The county courthouse, by name, as a landmark, and what the Census geocoder
# answered for its address, 201 West Front Street (63 m away: the recording)
COURTHOUSE = (-75.3917, 39.9197)
COURTHOUSE_ANSWER = vs.census_answer("201 w front st, Media, PA")["result"]["addressMatches"][0]


def _js_const(name, file="mapfile.js"):
    """A string constant from a viewer module, e.g. DEFAULT_VERSION."""
    m = re.search(rf'export const {name} = "([^"]*)"', (VIEWER / file).read_text())
    assert m, f"{name} not found in {file}"
    return m.group(1)


def _const(name, file="viewer.js"):
    """A string constant a viewer module keeps to itself, e.g. WEATHER_CREDIT."""
    m = re.search(rf'^const {name} = "([^"]*)";', (VIEWER / file).read_text(), re.M)
    assert m, f"{name} not found in {file}"
    return m.group(1)


DEFAULT_AREA = _js_const("DEFAULT_AREA")
DEFAULT_VERSION = _js_const("DEFAULT_VERSION")

# The files a visitor's browser can be given: everything in viewer/ except the
# vendored library. The live layers' files are among them: a page loads them
# where a layer is on (test_live_layers_load_only_behind_their_gates), so every
# rule below holds for them too.
GIVEN = sorted(p for p in VIEWER.iterdir() if p.suffix in {".html", ".js", ".css"})
LAYER_FILES = {"transit.js", "transit_core.js", "weather.js", "live.css"}

# The cuts whose vehicle files have been built, as viewer.js names them (TRANSIT_CUTS, one line of the file),
# and the folder of the timetable release the layer reads (transit.js). The default version is one of them: a
# site is given v1 with its vehicle files (test_the_default_version_is_a_named_cut_and_the_tests_cuts_are_what_they_say)
TRANSIT_CUTS = re.findall(r'\["([^"]+)", \{', re.search(r"^const TRANSIT_CUTS = new Map\(\[(.*)\]\);$",
                                                        (VIEWER / "viewer.js").read_text(), re.M).group(1))
# The tests' second cut with vehicle files: a cut viewer.js names that is NOT the default version, so that a
# test can tell whose masks a page asked for. It is picked by name and not by its place in the line: where the
# default version stands in that line, first or last, is nobody's promise, and no test may hang on it. (Were
# the default version the only cut named, this would be the default version too, and the tests of a second
# cut would say of it what the tests of the default version say already.)
CUT = min((name for name in TRANSIT_CUTS if name != DEFAULT_VERSION), default=DEFAULT_VERSION)
# A cut viewer.js does not name: it has no vehicle files, and its page shows the map as it was before there
# was a vehicle layer
UNNAMED = "cut-not-named"
GTFS = _js_const("GTFS_RELEASE", "transit.js")
TRANSIT_CREDIT, WEATHER_CREDIT = _const("TRANSIT_CREDIT"), _const("WEATHER_CREDIT")
# What a page asks for where a layer is on, beyond the map's own files
WEATHER_FILES = ["/viewer/live.css", "/viewer/weather.js", "/output/live/weather.json"]
# ... and once a visitor has moved a mouse over the map, touched it or typed into the search box (places.js)
PLACES_FILES = ["/viewer/places.css", "/viewer/places.js", f"/output/{DEFAULT_AREA}/places/{DEFAULT_VERSION}/places.json"]


def _vehicle_files(version=DEFAULT_VERSION):
    """What a page of the cut `version` asks for where the vehicle layer is on, beyond the map's own files,
    while nobody is in the feed: the layer's code and style rules, the feed's file, the routes' index, the
    sprites, the cut's own mask index, and the track of the one rail line (read at the start: a train may be
    on any line's track). A route's shapes and the mask's tiles are asked for only once a vehicle is there."""
    transit = f"/output/{DEFAULT_AREA}/transit"
    return ["/viewer/live.css", "/viewer/transit.js", "/viewer/transit_core.js", "/output/live/vehicles.json",
            f"{transit}/{GTFS}/routes.json", f"{transit}/sprites.json", f"{transit}/sprites.png",
            f"/output/{DEFAULT_AREA}/overlays/{version}/occlusion.json", f"{transit}/{GTFS}/routes/MED.json"]


# --- fixtures ---------------------------------------------------------------------

@pytest.fixture(scope="module")
def browser():
    # One Playwright for the whole module: a second sync_playwright() inside
    # the first one fails
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        b = vs.launch(p)
        yield b
        b.close()


# --- the live layers' files in the test site ---------------------------------------------------
# All of it is made up here: no feed is asked and no built file is read.

# A weather report with nothing in it: no rain, no snow, and a temperature that failed the weather service's
# own check. With it the site's pages look as they did without the weather layer (nothing falls, no badge),
# so the tests of the map page stand as they were; a test of the weather answers the request itself (_live).
# The vehicles have no such silence: where their layer is on, its line under the search box always says
# something. The site's own feed file is a good one with nobody in it (write_quiet_feed), and the line says so.
QUIET = {"fetched": 0, "observed": 0, "station": "KPHL", "kind": None, "intensity": None, "text": "", "temp_c": None,
         "night": None, "thunder": False}
RAIN = {"station": "KPHL", "kind": "rain", "intensity": "moderate", "text": "Rain", "temp_c": 7.2, "night": False, "thunder": False}

# The camera's ground matrix (map px = A @ (east m, north m)), as scripts/37_vehicle_sprites.py writes it
GROUND_TO_PX = [[2.00609301123711, -2.761150151450333], [-1.9524279959647928, -1.418521971936701]]
# One flat-coloured box per kind, so a test can tell from a pixel what was drawn there: 48 x 24 px, its
# ground point in the middle, the same box for every heading
SPRITE = {"trolley": (224, 32, 32), "bus": (32, 64, 224), "rail": (32, 176, 64)}
# Routes of the test site, in map px. The trolley's two shapes run through the middle of the start view
# (map px 3517, 2823), 6 px apart; the train's track lies below it, the bus's street above
START = (3517, 2823)
ROUTES = {
    "D1": ("trolley", [("east", [2600, 2823, 4400, 2823]), ("west", [4400, 2829, 2600, 2829])]),
    "110": ("bus", [("bus-east", [3000, 2500, 4200, 2500])]),
    "MED": ("rail", [("rail-east", [2600, 3000, 4400, 3000])]),
}
# A building the mask knows of: a vehicle under it is behind it. Map px (x0, y0, x1, y1), on a 4 px grid
# so that the three levels of the mask pyramid show the same rectangle
MASKED = (3800, 2700, 4000, 2900)
MASK_LEVELS = [11, 12, 13]
OFF_GROUND = (7700, 300)      # the canvas's top right corner: no frame covers it


def lonlat_of(x, y):
    """lon, lat of a map pixel at ground level, by the projection itself (the inverse of vs.true_px)."""
    frame, cam = vs._camera()
    lon, lat = frame.to_wgs84(*cam.screen_to_ground(x + vs.ORIGIN[0], y + vs.ORIGIN[1]))
    return round(float(lon), 6), round(float(lat), 6)


def drawn_ground():
    """routes.json "city": the outline of the lattice cells that have a frame, map px, one flat ring."""
    from shapely.geometry import box
    from shapely.ops import unary_union

    cells = unary_union([box((c - vs.COL0) * vs.CELL, (r - vs.ROW0) * vs.CELL, (c - vs.COL0 + 1) * vs.CELL,
                             (r - vs.ROW0 + 1) * vs.CELL) for c, r in vs.MEDIA_FRAMES])
    return [int(v) for xy in list(cells.simplify(0).exterior.coords)[:-1] for v in xy]     # corners only


def vehicle(source, route, vid, at, *, heading=90, late=0, dest="Media", ts=None, cars=None):
    """One record of the feed's file (scripts/38_live_feed.py normalize): `at` is a map pixel."""
    lon, lat = lonlat_of(*at)
    return [source, route, str(vid), lon, lat, None if source == "rr" else heading, late, dest, ts or int(time.time()), cars]


def feed(*vehicles, age=0, **more):
    """The feed's file as of `age` seconds ago (or with the "fetched" given)."""
    return {"fetched": int(time.time()) - age, "vehicles": list(vehicles), **more}


def clock_text(unix_s):
    """"9:41 p.m.": a time as the status line says it, in the town's time."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    t = datetime.fromtimestamp(unix_s, ZoneInfo("America/New_York"))
    return f"{t.hour % 12 or 12}:{t.minute:02d} {'a.m.' if t.hour < 12 else 'p.m.'}"


def write_quiet_feed(root):
    """output/live/vehicles.json of the site at `root` as the feed would have written it this second: a good
    file with nobody in it (D9). The page of a cut that has vehicle files then says that no vehicle is on
    the map, and asks for no route's shapes and no mask tile; a test of the vehicles answers the request
    itself (_live). Returns the file's "fetched".

    Written anew for every page (open_page), as the feed writes it every 15 s: read two minutes later, the
    same file is a feed that has stopped, and the line says that instead."""
    data = feed()
    path = root / "output" / "live" / "vehicles.json"
    new = path.with_name("vehicles.json.new")
    new.write_text(json.dumps(data))
    new.replace(path)      # in one step: the server never reads half a file
    return data["fetched"]


def write_layers(root, cuts):
    """The two layers' files as scripts 35, 36 and 37 lay them out, beside the maps of the site at `root`:
    a quiet weather report and a feed file with nobody in it, the routes and the sprites (one set for the
    area, whichever cut is shown), and for each cut of `cuts` its own building mask. `cuts`: the names of
    the cuts, or one name (tests/test_site.py makes a site of one cut with this)."""
    from PIL import Image, ImageDraw

    cuts = [cuts] if isinstance(cuts, str) else list(cuts)
    out = root / "output"
    (out / "live").mkdir(parents=True)
    (out / "live" / "weather.json").write_text(json.dumps(QUIET))
    write_quiet_feed(root)
    transit = out / DEFAULT_AREA / "transit"
    (transit / GTFS / "routes").mkdir(parents=True)
    # "map_version": the cut the routes were built on (scripts/35_build_transit.py); the page does not read it
    index = {"gtfs_release": GTFS, "map_version": cuts[0], "rail_lines": {"Media/Wawa": "MED"}, "city": drawn_ground(),
             "routes": {rid: {"kind": kind, "color": "#DC2E6B", "name": rid, "short": rid} for rid, (kind, _) in ROUTES.items()},
             "credit": "Made up by the viewer's tests."}
    (transit / GTFS / "routes.json").write_text(json.dumps(index))
    for rid, (_, shapes) in ROUTES.items():
        (transit / GTFS / "routes" / f"{rid}.json").write_text(json.dumps(
            {"route": rid, "shapes": [{"id": sid, "pts": pts, "tunnels": []} for sid, pts in shapes]}))
    sheet = Image.new("RGBA", (48 * len(SPRITE), 24), (0, 0, 0, 0))
    kinds = {}
    for i, (kind, color) in enumerate(SPRITE.items()):
        sheet.paste(Image.new("RGBA", (48, 24), color + (255,)), (48 * i, 0))
        kinds[kind] = {"cars": 4 if kind == "rail" else 1, "length_m": 15.0, "gap_m": 1.0, "trucks": [0.2, 0.8],
                       "sprites": [{"bearing": b, "angle": 0, "len_px": 44, "x": 48 * i, "y": 0, "w": 48, "h": 24,
                                    "ax": 24, "ay": 12} for b in (0, 90, 180, 270)]}
    sheet.save(transit / "sprites.png")
    (transit / "sprites.json").write_text(json.dumps({"meters_per_pixel": 0.293, "ground_to_px": GROUND_TO_PX, "kinds": kinds}))
    # The mask pyramid of each cut: every tile of its three levels, black but for the one building
    for cut in cuts:
        overlay = out / DEFAULT_AREA / "overlays" / cut
        for level in MASK_LEVELS:
            shrink = 2 ** (max(MASK_LEVELS) - level)
            folder = overlay / "occlusion_files" / str(level)
            folder.mkdir(parents=True)
            for ty in range(-(-vs.HEIGHT // shrink // 512)):
                for tx in range(-(-vs.WIDTH // shrink // 512)):
                    tile = Image.new("1", (min(512, vs.WIDTH // shrink - 512 * tx), min(512, vs.HEIGHT // shrink - 512 * ty)), 0)
                    x0, y0, x1, y1 = (v // shrink for v in MASKED)
                    ImageDraw.Draw(tile).rectangle([x0 - 512 * tx, y0 - 512 * ty, x1 - 512 * tx - 1, y1 - 512 * ty - 1], fill=1)
                    tile.save(folder / f"{tx}_{ty}.png")
        (overlay / "occlusion.json").write_text(json.dumps({"map_version": cut, "dzi": "occlusion.dzi", "levels": MASK_LEVELS,
                                                             "tile_size": 512, "width": vs.WIDTH, "height": vs.HEIGHT}))
    return index


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """The viewer beside a synthetic map, on a free loopback port, laid out as a site is. The map at the
    default area and version is a cut with vehicle files, made up here (write_layers), with a quiet weather
    report and a feed file with nobody in it. Beside it, as other versions of the same map: the tests' second
    cut that viewer.js names (CUT), with a building mask of its own; a cut that viewer.js does not name
    (UNNAMED), which has no vehicle files; and an older map.json without an outline, not named either.
    site.maps: the map.json of each of the first three, by version."""
    root = tmp_path_factory.mktemp("viewer_site")
    vs.link_viewer(root)
    meta = vs.write_map(root, DEFAULT_VERSION, name=DEFAULT_AREA)
    # A second version without an outline, as an older map.json would be
    vs.write_map(root, "v-no-outline", name=DEFAULT_AREA, boundary=False, data_credits=None, data_sources=None,
                 credits="Data: something. No origin line here.", stage=None, preview=None, description=None,
                 label="An older map", build_id=None, built_at=None, frames=None)
    # The same map as the default version's, under a name viewer.js does not know: what differs is the name alone
    unnamed = vs.write_map(root, UNNAMED, name=DEFAULT_AREA, label="A cut that viewer.js does not name")
    cut = meta if CUT == DEFAULT_VERSION else vs.write_map(root, CUT, name=DEFAULT_AREA, label="A cut with vehicle files")
    write_layers(root, list(dict.fromkeys([DEFAULT_VERSION, CUT])))
    # The default version's places (viewer/places.js; tests/test_places_page.py), made up like the rest
    vs.write_places(root, DEFAULT_VERSION, name=DEFAULT_AREA)
    # The second cut once more under another area's name (its tiles are a link): a map that is not this town's
    (root / "output" / "elsewhere" / "tiles").mkdir(parents=True)
    (root / "output" / "elsewhere" / "tiles" / CUT).symlink_to(root / "output" / DEFAULT_AREA / "tiles" / CUT, target_is_directory=True)
    with vs.serve(root) as base:
        yield SimpleNamespace(root=root, base=base, meta=meta, map=f"{base}/viewer/index.html", cut=cut, unnamed=unnamed,
                              maps={DEFAULT_VERSION: meta, CUT: cut, UNNAMED: unnamed},
                              about=f"{base}/viewer/about.html", host=urllib.parse.urlparse(base).netloc)


# In the page: has its vehicle layer, where it shows one, had its first answer? viewer.js adds the layers'
# style rules in the turn in which it makes the map (so the link is there, or is not, before the map is open),
# and makes the vehicles' line before the weather's (test_live_layers_load_only_behind_their_gates holds that
# order): a page that has the weather's line and no vehicles' line shows no vehicles
SETTLED = """() => { if (!document.querySelector('link[href="live.css"]')) return true;
  const t = document.getElementById('transit-status'), w = document.getElementById('weather-status');
  return t ? !['', 'Loading live transit…'].includes(t.textContent) : w !== null; }"""


def _wait(page, tiles=True):
    """Until the map is open (vs.wait_for_map) and the page's vehicle layer, where it shows one, has had its
    first answer: its files and the feed's have been asked for by then, and its line under the search box
    says what it found. The default map shows vehicles, so without this a test that lists what a page asked
    for, or measures the bar, would do so while the layer is still starting."""
    vs.wait_for_map(page, tiles=tiles)
    page.wait_for_function(SETTLED)


def _no_vehicles_line(site):
    """What the vehicle layer says of the site's own feed file: a good file with nobody in it (D9)."""
    fetched = json.loads((site.root / "output" / "live" / "vehicles.json").read_text())["fetched"]
    return f"No SEPTA vehicles on the map right now; updated at {clock_text(fetched)}"


@pytest.fixture
def open_page(browser, site):
    """open_page(url=..., **context options) -> page, with every request,
    console message and page error recorded on page.seen. Reduced motion by
    default, so the map jumps instead of gliding and positions are exact.
    The site's feed file is written anew first (write_quiet_feed)."""
    contexts = []

    def make(url=None, *, wait=True, answers="recorded", **options):
        options.setdefault("viewport", {"width": 1280, "height": 800})
        options.setdefault("reduced_motion", "reduce")
        while contexts:  # one page at a time: an earlier one still drawing tiles slows the next
            contexts.pop().close()
        ctx = browser.new_context(**options)
        contexts.append(ctx)
        page = ctx.new_page()
        page.seen = SimpleNamespace(requests=[], failed=[], console=[], errors=[], census=[], bad=[])
        ctx.on("request", lambda r: page.seen.requests.append(r.url))
        # A tile the viewer stopped waiting for (the view moved on) is dropped
        # by the viewer itself; that is not a failed request
        ctx.on("requestfailed", lambda r: None if "/map_files/" in r.url and "ERR_ABORTED" in (r.failure or "")
               else page.seen.failed.append((r.url, r.failure)))
        ctx.on("response", lambda r: page.seen.bad.append((r.status, r.url)) if r.status >= 400 else None)
        page.on("console", lambda m: page.seen.console.append((m.type, m.text)))
        page.on("pageerror", lambda e: page.seen.errors.append(str(e)))
        if answers == "recorded":
            vs.answer_census(ctx, seen=page.seen.census)
        write_quiet_feed(site.root)
        page.goto(url or site.map)
        if wait:
            _wait(page, tiles=wait != "open")  # wait="open": the image is open, its tiles may still be loading
        return page

    yield make
    for ctx in contexts:
        ctx.close()


def _outside(page, site):
    return [u for u in page.seen.requests if urllib.parse.urlparse(u).netloc != site.host]


def _asked(page, tiles=False):
    """The paths the page asked for, each once, sorted; without the map's tiles and the mask's unless `tiles`."""
    paths = {urllib.parse.urlparse(u).path for u in page.seen.requests}
    return sorted(p for p in paths if tiles or not ("/map_files/" in p or "/occlusion_files/" in p))


def _live(open_page, url, *, weather=None, vehicles=None, map_json=None, offline=False, clock=None, wait=True, **options):
    """The page at `url` with the feed's two files answered here: a dict is sent as the file, a number as
    that status with no file, a string as the body as it is; None leaves the site's own file (or its lack).
    page.live can be changed while the page is open: the next request gets the new answer.
    map_json: every map.json is answered with this. offline: the page is the offline copy's (its mark on
    <html>, as scripts/27_offline_copy.py sets it). clock: called with the page's clock before the page loads."""
    page = open_page("about:blank", wait=False, **options)
    page.live = {"weather": weather, "vehicles": vehicles}
    if map_json is not None:
        page.route("**/map.json", lambda route: route.fulfill(status=200, content_type="application/json", body=json.dumps(map_json)))
    if offline:
        html = (VIEWER / "index.html").read_text().replace('<html lang="en">', '<html lang="en" data-offline="1">', 1)
        page.route("**/viewer/index.html*", lambda route: route.fulfill(status=200, content_type="text/html", body=html))
    if clock:
        clock(page.clock)

    def answer(name):
        def handle(route):
            what = page.live[name]
            if what is None:
                route.continue_()
            elif isinstance(what, int):
                route.fulfill(status=what, content_type="text/plain", body="nothing here")
            else:
                route.fulfill(status=200, content_type="application/json", body=what if isinstance(what, str) else json.dumps(what))
        return handle

    page.route("**/output/live/weather.json", answer("weather"))
    page.route("**/output/live/vehicles.json", answer("vehicles"))
    page.goto(url)
    if wait:
        _wait(page, tiles=wait != "open")
    return page


def _report(**fields):
    """A weather report observed ten minutes ago: RAIN, with `fields` changed."""
    now = int(time.time())
    return {**RAIN, "fetched": now, "observed": now - 600, **fields}


# In the page: how much of the weather canvas is painted, and what the vehicle layer drew
PAINTED = """() => { const c = document.querySelector('.weather-layer'); if (!c || !c.width) return 0;
  const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let n = 0;
  for (let i = 3; i < d.length; i += 4) if (d[i] > 0) n++;
  return n / (c.width * c.height); }"""
# ... its particles: how many pixels are nearly opaque, and a sum that changes when they move
STREAKS = """() => { const c = document.querySelector('.weather-layer');
  const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let n = 0, sum = 0;
  for (let i = 3; i < d.length; i += 4) if (d[i] > 150) { n++; sum = (sum + i) % 1000003; }
  return [n, sum]; }"""
VEHICLES = """() => (document.querySelector('.transit-layer')?.transitItems ?? []).map((it) =>
  ({ id: it.v.id, kind: it.v.kind, x: it.mx, y: it.my, sx: it.sx, sy: it.sy, ts: it.v.ts }))"""
# ... and the colour the vehicle layer shows at a screen point: [r, g, b, alpha]
PIXEL = """([x, y]) => { const c = document.querySelector('.transit-layer'), k = window.devicePixelRatio || 1;
  return [...c.getContext('2d').getImageData(Math.round(x * k), Math.round(y * k), 1, 1).data]; }"""
# The tab is hidden and shown again: both layers read their file at once instead of at their next turn
READ_NOW = """() => { for (const hidden of [true, false]) {
  Object.defineProperty(document, 'hidden', { configurable: true, get: () => hidden });
  document.dispatchEvent(new Event('visibilitychange')); } }"""


def _search(page, text):
    page.fill("#q", text)
    page.click("#search button")
    page.wait_for_function("document.getElementById('status').textContent !== 'Searching…'")
    return page.locator("#status").inner_text()


# --- projection: JavaScript against Python -----------------------------------------

@needs_boundary
def test_media_lattice_is_the_one_the_tests_draw():
    # 28 frames, columns 2 to 9, rows 2 to 6; the map's pixel (0, 0) is the
    # corner of the frames that are kept (the union path, also for one area)
    from pixelmedia.regions import union_lattice

    cfg = load_config("media_borough")
    _, _, frames = area_setup(cfg)
    assert sorted((f.col, f.row) for f in frames) == sorted(vs.MEDIA_FRAMES)
    assert len(frames) == 28 and cfg["camera"]["frame_px"] == vs.CELL
    u = union_lattice([(cfg["name"], frames)])
    assert (u["x0"], u["y0"]) == vs.ORIGIN and (u["cols"] * vs.CELL, u["rows"] * vs.CELL) == (vs.WIDTH, vs.HEIGHT)


@needs_boundary
def test_python_fit_matches_projection():
    cfg = load_config("media_borough")
    fit = fit_lonlat_to_px(cfg)
    assert fit["max_error_px"] < 0.5


@needs_boundary
def test_javascript_matches_python_projection(browser):
    cfg = load_config("media_borough")
    fit = fit_lonlat_to_px(cfg)
    frame, cam, frames = area_setup(cfg)
    size = cfg["camera"]["frame_px"]
    x_origin = min(f.x0 - f.col * size for f in frames)
    y_origin = min(f.y0 - f.row * size for f in frames)
    rng = np.random.default_rng(0)
    w, s, e, n = cfg["bbox_wgs84"]
    pts = list(zip(rng.uniform(w, e, 20), rng.uniform(s, n, 20)))
    pts.append(COURTHOUSE)
    le, ln = frame.to_local([p[0] for p in pts], [p[1] for p in pts])
    sx, sy = cam.world_to_screen(le, ln, 0.0)
    expected = np.column_stack([sx - x_origin, sy - y_origin])

    js = (VIEWER / "projection.js").read_text().replace("export ", "")
    page = browser.new_page()
    page.set_content(f"<script>{js}</script>")
    got = page.evaluate("([fit, pts]) => pts.map(([lon, lat]) => lonLatToPx(fit, lon, lat))",
                        [json.loads(json.dumps(fit)), [list(map(float, p)) for p in pts]])
    page.close()
    err = np.hypot(*(np.asarray(got) - expected).T)
    assert err.max() < 0.5, err.max()


def test_javascript_fit_matches_the_projection_without_the_boundary_file(browser):
    # The same check on the test map's own fit (tests/viewer_site.py), which
    # needs no downloaded file: points all over the fit's box, and the courthouse
    fit = vs.cubic_fit()
    rng = np.random.default_rng(2)
    w, s, e, n = vs.BOUNDS
    pts = [(float(a), float(b)) for a, b in zip(rng.uniform(w, e, 40), rng.uniform(s, n, 40))] + [COURTHOUSE]
    js = (VIEWER / "projection.js").read_text().replace("export ", "")
    page = browser.new_page()
    page.set_content(f"<script>{js}</script>")
    got = page.evaluate("([fit, pts]) => pts.map(([lon, lat]) => [...lonLatToPx(fit, lon, lat), inBounds(fit, lon, lat)])",
                        [fit, [list(p) for p in pts]])
    out = page.evaluate("([fit]) => [inBounds(fit, -75.16, 39.95), inBounds(fit, -93.98, 32.87)]", [fit])
    page.close()
    tx, ty = vs.true_px([p[0] for p in pts], [p[1] for p in pts])
    err = np.hypot(np.array([g[0] for g in got]) - tx, np.array([g[1] for g in got]) - ty)
    assert err.max() < 0.01, err.max()
    assert all(g[2] for g in got) and out == [False, False]  # Philadelphia and Louisiana are not on this map


def test_union_fit_matches_each_area_fit_plus_its_offset():
    # One map from Media and a made-up neighbour on the same lattice: a point
    # in either area lands on that area's own pixel, shifted by where its
    # lattice sits in the union. (Neither is clipped to a boundary here, so
    # no downloaded file is needed; Media's real lattice is checked above.)
    from pixelmedia.regions import check_same_space, union_lattice
    from pixelmedia.viewer_geo import fit_lonlat_to_px_union, lonlat_to_px

    media = {**load_config("media_borough"), "clip_to_city": False}
    w, s, e, n = media["bbox_wgs84"]
    next_door = {**media, "name": "next_door", "label": "Next door", "bbox_wgs84": [e, s, e + (e - w), n]}
    cfgs = [media, next_door]
    check_same_space(cfgs)
    u = union_lattice([(c["name"], area_setup(c)[2]) for c in cfgs])
    ufit = fit_lonlat_to_px_union(cfgs, u["x0"], u["y0"])
    assert ufit["max_error_px"] < 0.5
    for cfg in cfgs:
        _, _, frames = area_setup(cfg)
        size = cfg["camera"]["frame_px"]
        ox = min(f.x0 - f.col * size for f in frames) - u["x0"]
        oy = min(f.y0 - f.row * size for f in frames) - u["y0"]
        fit = fit_lonlat_to_px(cfg)
        w, s, e, n = cfg["bbox_wgs84"]
        rng = np.random.default_rng(1)
        lon, lat = rng.uniform(w, e, 25), rng.uniform(s, n, 25)
        ax, ay = lonlat_to_px(fit, lon, lat)
        ux, uy = lonlat_to_px(ufit, lon, lat)
        assert np.max(np.hypot(ux - (ax + ox), uy - (ay + oy))) < 0.5


def test_outline_test_in_javascript_matches_python(browser):
    # "Outside this map" is decided against the map's outline in map pixels,
    # even-odd over every ring (a hole is just another ring). Checked against
    # shapely on the outline with its hole, and against the tile builder's own
    # reference where it has one.
    from shapely.geometry import Point, Polygon

    rings = [vs.ring_px(vs.OUTLINE), vs.ring_px(vs.HOLE)]
    shape = Polygon(list(zip(rings[0][0::2], rings[0][1::2])), [list(zip(rings[1][0::2], rings[1][1::2]))])
    rng = np.random.default_rng(3)
    minx, miny, maxx, maxy = shape.bounds
    pts = [(float(x), float(y)) for x, y in zip(rng.uniform(minx - 300, maxx + 300, 600), rng.uniform(miny - 300, maxy + 300, 600))]
    hole = [float(v) for v in vs.true_px(*vs.IN_HOLE)]
    west = [float(v) for v in vs.true_px(*vs.WEST_OF_OUTLINE)]
    court = [float(v) for v in vs.true_px(*COURTHOUSE)]
    js = (VIEWER / "projection.js").read_text().replace("export ", "")
    page = browser.new_page()
    page.set_content(f"<script>{js}</script>")
    got = page.evaluate("([rings, pts]) => pts.map(([x, y]) => pointInRings(rings, x, y))", [rings, pts + [hole, west, court]])
    read = page.evaluate("""() => [boundaryRings({boundary: {rings: [[0, 0, 4, 0, 4, 4], [1, 1], "x", [0, 0, 1, NaN, 2, 2]]}}),
                                   boundaryRings({}), boundaryRings({boundary: {rings: []}}), boundaryRings(null)]""")
    page.close()
    assert got[-3:] == [False, False, True]  # in the hole, west of the outline, the courthouse
    assert got[:-3] == [shape.contains(Point(p)) for p in pts]
    assert sum(got[:-3]) > 100 and sum(not g for g in got[:-3]) > 100
    assert read == [[[0, 0, 4, 0, 4, 4]], None, None, None]  # only whole rings of numbers count
    try:
        from pixelmedia.viewer_geo import point_in_rings
    except ImportError:
        return
    assert got[:-3] == [point_in_rings(rings, x, y) for x, y in pts]


# --- what the files say ---------------------------------------------------------------

def test_defaults_are_media():
    assert (DEFAULT_AREA, DEFAULT_VERSION) == ("media", "v1")
    src = (VIEWER / "viewer.js").read_text()
    start = re.search(r"const START_VIEW = \{ lon: (-?[\d.]+), lat: (-?[\d.]+), dy: (-?\d+), z: ([\d.]+) \}", src)
    lon, lat = float(start.group(1)), float(start.group(2))
    # State Street, within 300 m of the courthouse, and on the map
    from pyproj import Geod
    assert Geod(ellps="WGS84").inv(lon, lat, *COURTHOUSE)[2] < 300
    w, s, e, n = load_config("media_borough")["bbox_wgs84"]
    assert w < lon < e and s < lat < n
    assert "Pixel Media" in (VIEWER / "index.html").read_text()


# What no file a visitor is given may hold, in any spelling: what was the other city's (its counter, its
# site, its map version (D8), its elevated line and that line's timetable (D2)) and how its site was
# published (D7: the pages say what a visitor's browser asks and of whom, never on what kind of service
# the site runs). scripts/45_build_site.py looks for the same words in the folder it assembles, and
# tests/test_site.py holds its list to this one.
GONE_FROM_PAGES = ("goatcounter", "zgo.at", "pixelphilly.sstirling.com", "pixelmedia.invalid", "phila.gov",
                   "neighborhoods", "city hall", "center city", "jfk", "worker", "v18", "cloudflare", "bucket",
                   "el_schedule", "market-frankford", "broad street", "suburban station", "30th street", "live=local")
# ... and what the about page's own words may not say (test_about_page_shows_this_maps_credits_...)
NOT_ON_ABOUT_PAGE = ("Worker", "bucket", "Cloudflare", "hosted", "El train", "Market-Frankford")
# What the files said while nothing was published. A comment is read by anybody with "view source", on
# this machine and on a site alike: these must not come back
SAID_BEFORE_PUBLISHING = ("nothing is published", "no host is chosen", "is not published", "not deployed",
                          "the computer that serves these pages", "to be replaced by crops", "will be v1")


def test_nothing_left_of_the_philadelphia_site_or_its_counter():
    # The live layers' files are read here like the rest (they were set aside while the layers were off).
    # SEPTA is this town's operator too and is named; what was the other city's is not (GONE_FROM_PAGES)
    for path in GIVEN:
        text = path.read_text()
        low = text.lower()
        for gone in GONE_FROM_PAGES:
            assert gone not in low, f"{path.name} still has {gone!r}"
        # Link previews need the site's absolute address, which these files do not know: the tags are
        # written into the copies a site is assembled from (scripts/45_build_site.py, tests/test_site.py)
        assert not re.search(r"<meta[^>]+(og:url|og:image|twitter:)", low), path.name
        assert 'rel="canonical"' not in low, path.name
        # "Philly" only as the name of the project this one comes from
        for m in re.finditer("philly", low):
            assert re.search(r"pixel[ -]philly", low[max(0, m.start() - 6):m.end()]), f"{path.name}: {text[m.start() - 30:m.end() + 10]!r}"
        # "Philadelphia" only in the about page's credit to that project, and in the name of the airport the
        # weather reading comes from (D3: the station stays the airport, and every wording says so)
        for line in text.splitlines():
            if "Philadelphia" in line.replace("Philadelphia International Airport", ""):
                assert path.name == "about.html" and "Pixel Philly" in line, f"{path.name}: {line.strip()[:80]!r}"
    said = [p.name for p in GIVEN if "Philadelphia International Airport" in p.read_text()]
    assert said == ["about.html", "viewer.js", "weather.js"], said
    for gone in ("neighborhoods.html", "neighborhoods.js", "neighborhoods.css", "about-hero.webp"):
        assert not (VIEWER / gone).exists(), gone
    # scripts/27_offline_copy.py edits this tag to switch search off
    assert '<html lang="en">' in (VIEWER / "index.html").read_text()


def test_pages_load_nothing_from_other_sites():
    # Every script, stylesheet, image or frame in the pages is a file beside
    # them; links to other sites exist only on the about page, to the projects
    # credited there
    allowed_links = {"https://github.com/sstirling/pixel-philly", "https://isometric.nyc", "https://tiny.london"}
    for name in ("index.html", "about.html"):
        html = (VIEWER / name).read_text()
        loads = r"<(script|link|img|iframe|source|video|audio|embed|object)\b[^>]*?\b(src|href|data)=\"([^\"]*)\""
        for tag, attr, url in re.findall(loads, html):
            assert not re.match(r"^([a-z][a-z0-9+.-]*:|//)", url, re.I), f"{name}: <{tag} {attr}={url!r}>"
            assert (VIEWER / url).exists(), f"{name}: {url} is missing"
        links = set(re.findall(r"<a\b[^>]*?\bhref=\"([a-z][a-z0-9+.-]*:[^\"]*)\"", html, re.I))
        assert links <= (allowed_links if name == "about.html" else set()), links
        assert "<base" not in html.lower() and "http-equiv" not in html.lower()
    # In the scripts: the two geocoders (one of them off) and the licence link
    # the Open Database License asks for, and nothing else that is asked for.
    # The fourth is a name, not an address anything is fetched from: the SVG
    # namespace the temperature badge's pixels are made in (weather.js)
    urls = {u.rstrip(".,;)") for p in GIVEN if p.suffix == ".js" for u in re.findall(r"https?://[^\s\"'`<>]+", p.read_text())}
    assert urls == {"https://geocoding.geo.census.gov/geocoder/locations/onelineaddress",
                    "https://gis.delcopa.gov/arcgis/rest/services/Locator/delcolocator/GeocodeServer/findAddressCandidates",
                    "https://www.openstreetmap.org/copyright", "http://www.w3.org/2000/svg"}, urls
    weather = (VIEWER / "weather.js").read_text()
    assert weather.count("http://www.w3.org/2000/svg") == 1 and 'const SVG_NS = "http://www.w3.org/2000/svg";' in weather
    # No feed's address is in any file a browser is given: SEPTA and the weather service are asked by a
    # script on the server's side (D6), and every fetch of a layer is of a path beside the pages
    for path in GIVEN:
        assert not re.search(r"septa\.org|weather\.gov|api\.", path.read_text(), re.I), path.name
    for name in ("transit.js", "weather.js"):
        for target in re.findall(r"fetch\(([^)]*)\)", (VIEWER / name).read_text()):
            assert re.match(r"(url|liveUrl|staticBase \+|overlayBase \+|`\$\{(staticBase|base)\})", target.strip()), (name, target)
    assert not re.findall(r"url\(|@import", "".join(p.read_text() for p in GIVEN if p.suffix == ".css"))


# What no script a visitor's browser is given may use: a store in the browser, a beacon, or a call that turns
# text into markup or into code
NOT_IN_SCRIPTS = ("localStorage", "sessionStorage", "indexedDB", "document.cookie", "sendBeacon", "innerHTML", "outerHTML",
                  "insertAdjacentHTML", "document.write", "eval(", "new Function")


def _forbidden_uses(folder=VIEWER):
    """["<file> uses <word>"] for every script a page in `folder` is given: its .js files, and the pages
    themselves, read whole, so that a script written into a page and an on... attribute are read like a
    file of their own. The live layers' modules are among them, as in GIVEN."""
    files = sorted(p for p in folder.iterdir() if p.suffix in {".html", ".js"})
    return [f"{p.name} uses {word}" for p in files for word in NOT_IN_SCRIPTS if word in p.read_text()]


def _inline_scripts(html):
    """(attributes, text) of every script written into a page (a <script> without src)."""
    return [(attrs.strip(), " ".join(body.split())) for attrs, body in re.findall(r"<script\b([^>]*)>(.*?)</script>", html, re.S)
            if "src=" not in attrs]


def test_scripts_store_nothing_and_write_no_markup(tmp_path):
    assert _forbidden_uses() == []
    # The guard reads what it says it reads. It used to read the .js files only, and the map page filled
    # its note badge from a script of its own: innerHTML there passed every test (review of C2, R-cp-08)
    (tmp_path / "page.html").write_text('<span id="note"></span>\n<script type="module">\n'
                                        '  document.getElementById("note").innerHTML = note;\n</script>\n')
    (tmp_path / "attribute.html").write_text('<button onclick="this.outerHTML = name">x</button>\n')
    (tmp_path / "module.js").write_text("badge.insertAdjacentHTML('beforeend', note);\nlocalStorage.setItem('a', 1);\n")
    (tmp_path / "text.html").write_text('<script>document.getElementById("status").textContent = "said as text";</script>\n')
    # A live layer's module is read like any other: while the layers were off it was left out, and a
    # vehicle's destination or a weather report's words are a file's text
    (tmp_path / "transit.js").write_text("tip.innerHTML = vehicle.dest;\n")
    assert _forbidden_uses(tmp_path) == ["attribute.html uses outerHTML", "module.js uses localStorage",
                                         "module.js uses insertAdjacentHTML", "page.html uses innerHTML",
                                         "transit.js uses innerHTML"]


def test_what_a_page_does_is_in_its_script_files():
    # What a page does with a map.json is in the .js files, where the tests of this module read it. Written
    # into the map page are two notices for a browser that will not run those files (the page opened as a
    # file; a browser without modules), each one fixed sentence put on the page as text. The about page has none
    assert _inline_scripts((VIEWER / "about.html").read_text()) == []
    inline = _inline_scripts((VIEWER / "index.html").read_text())
    assert [attrs for attrs, _ in inline] == ["", "nomodule"]
    for _, body in inline:
        assert body.count('document.getElementById("status").textContent = "') == 1 and body.count(" = ") == 1, body
        assert not re.search(r"\b(import|fetch|loadMap|mapNote)\b|getElementById\(\"note\"\)", body), body
    # and no element is styled or given a handler in the page: the rules are in the .css files
    for name in ("index.html", "about.html"):
        found = re.findall(r"<[a-z][^>]*\s(style|on[a-z]+)\s*=", (VIEWER / name).read_text(), re.I)
        assert found == [], f"{name}: {found}"


def test_nothing_personal_in_the_viewer():
    # The project's own author is "the Pixel Media project" in anything a
    # visitor is given. The name and address in pyproject.toml are read here,
    # not written here.
    authors = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"].get("authors", [])
    words = {w.lower() for a in authors for w in (a.get("name"), a.get("email"), (a.get("email") or "").split("@")[0]) if w}
    for path in VIEWER.rglob("*"):
        if path.is_file() and path.suffix in {".html", ".js", ".css", ".txt"}:
            low = path.read_text(errors="replace").lower()
            for w in words:
                assert w not in low, f"{path.relative_to(REPO_ROOT)} names the author"
            assert not re.search(r"[\w.+-]+@[\w-]+\.[a-z]{2,}", low) or path.parent.name == "vendor", path.name
    assert "the Pixel Media project" in (VIEWER / "about.html").read_text()


def test_the_served_licence_carries_both_notices_and_names_no_person_of_this_project():
    # The licence asks that "the above copyright notice and this permission notice shall be included in all
    # copies": the copy served with the pages carries the original's copyright line and the permission
    # notice of the repository's LICENSE word for word. The line after the original's is this project's,
    # and names the project (the repository's own line is not read here; test_nothing_personal_in_the_viewer
    # reads every .txt under viewer/, this one among them)
    lines = (REPO_ROOT / "LICENSE").read_text().splitlines()
    served = (VIEWER / "LICENSE.txt").read_text()
    original = next(line for line in lines if line.startswith("Copyright (c)"))
    assert original.startswith("Copyright (c) 2026 Stephen Stirling") and original in served.splitlines()
    start, end = lines.index("Permission is hereby granted, free of charge, to any person obtaining a copy"), lines.index("SOFTWARE.")
    assert end - start == 16 and "\n".join(lines[start:end + 1]) in served
    assert served.splitlines()[0] == "MIT License"
    ours = served.splitlines()[served.splitlines().index(original) + 1]
    assert ours == "Copyright (c) 2026 the Pixel Media project (the changes made for Media Borough, Pennsylvania)"
    assert [line for line in served.splitlines() if line.startswith("Copyright")] == [original, ours]
    # ... and the about page links it
    assert '<a href="LICENSE.txt">The licence text</a>' in (VIEWER / "about.html").read_text()


def test_the_about_page_says_how_the_style_was_made_as_the_readme_does():
    # The README says how the pixel-art look came about (a style file trained for the town on pairs of its own
    # renders and redraws of them made by another image model). The page a visitor reads says the same, in
    # words that hold for the published map and for no other copy
    page = (VIEWER / "about.html").read_text()
    assert ("The published map&rsquo;s look comes from a style file, a small add-on model trained for this town on "
            "pairs of the borough&rsquo;s own renders and redraws of them made by Google&rsquo;s Gemini 3 Pro Image.") in page
    readme = (REPO_ROOT / "README.md").read_text()
    assert "redraws of them made by Google's Gemini 3 Pro Image" in readme and "trained for this town" in readme


def test_comments_are_true_on_this_machine_and_on_a_site():
    # A comment in a page or a script is read by anybody with "view source". While nothing was published
    # they said so, and said that a script on "the machine that serves the pages" asks SEPTA; on a site a
    # function of the site does, on demand. They now say both, and none says what was true only before
    for path in GIVEN:
        low = " ".join(path.read_text().lower().split())
        for gone in SAID_BEFORE_PUBLISHING:
            assert gone not in low, f"{path.name} still says {gone!r}"
    for name in ("viewer.js", "transit.js", "weather.js", "about.html"):
        text = " ".join(re.sub(r"\s*//\s?|<!--|-->", " ", (VIEWER / name).read_text()).split())
        assert "scripts/38_live_feed.py" in text and "function of the site" in text, name
    # The pages name the script that puts a site together where they leave something to it
    assert "scripts/45_build_site.py --site-url" in (VIEWER / "index.html").read_text()
    for name in ("index.html", "about.html"):
        html = (VIEWER / name).read_text()
        # ... and each has the one comment that script writes the link-preview tags after
        assert len(re.findall(r"<!-- Link previews:.*?-->\n", html, re.S)) == 1, name
        assert "placeholders" in html and "scripts/34_site_images.py" in html, name


def test_live_layers_load_only_behind_their_gates():
    # The two layers are on where they belong and their files come only then. What decides it is read here;
    # that the page asks for exactly what it should, in each case, is checked in the browser below.
    src = (VIEWER / "viewer.js").read_text()
    # No file a page always loads brings a layer's module or its style rules with it
    for path in GIVEN:
        if path.name in LAYER_FILES:
            continue
        text = path.read_text()
        statics = re.findall(r"^\s*import\b[^;]*?from\s+\"([^\"]+)\"", text, re.M) + re.findall(r"<script[^>]*src=\"([^\"]+)\"", text)
        assert not {s.rsplit("/", 1)[-1] for s in statics} & LAYER_FILES, path.name
        linked = re.findall(r"<link[^>]*href=\"([^\"]+)\"", text) + re.findall(r"@import[^;]*", text)
        assert not any("live.css" in s for s in linked), path.name
    # ... and the layers' modules bring in nothing but each other and the projection
    assert set(re.findall(r"from \"\./([\w.]+)\"", (VIEWER / "transit.js").read_text())) == {"projection.js", "transit_core.js"}
    assert "import" not in re.sub(r"//.*", "", (VIEWER / "transit_core.js").read_text() + (VIEWER / "weather.js").read_text())
    # viewer.js fetches each module in one place, inside the test of its own gate, both inside the one for
    # the style rules; no switch in the file is a plain true or false any more
    assert set(re.findall(r"import\(\"\./([\w.]+)\"\)", src)) == {"transit.js", "weather.js", "places.js"}
    assert len(re.findall(r"await import\(", src)) == 3 and "_ENABLED" not in src
    # The places' module and its style rules come later still: not when the page loads, but when a visitor
    # first asks (wakePlaces), and only where the page has places at all: this town's map, a cut named in
    # PLACES_CUTS by its own map.json's version, never the offline copy, with its switch
    assert 'const placesOn = ours && !!fit && params.get("places") !== "off" && PLACES_CUTS.has(meta.version);' in src
    woken = src.index("    const loadPlaces = async () => {")
    assert src.index("  if (placesOn) {\n    let waking = null;") < woken < src.index('await import("./places.js")')
    assert [m.start() > woken for m in re.finditer(r"places\.css\"", src)] == [True, True]
    # The list of cuts is read through the module and never imported by name, here and on the About page: a
    # browser may hold these files beside an earlier mapfile.js for a few minutes round an upload, and a name
    # that a module does not export stops every script of the page
    for name in ("viewer.js", "about.js"):
        text = (VIEWER / name).read_text()
        assert not re.search(r"import \{[^}]*PLACES_CUTS[^}]*\}", text) and "mapfile.PLACES_CUTS ?? new Set()" in text, name
    assert not re.search(r"<link[^>]*places\.css|<script[^>]*places\.js", (VIEWER / "index.html").read_text())
    gate = src.index("  if (cut || weatherOn) {")
    transit, weather = src.index("    if (cut) {\n      const { createTransitLayer } = await import(\"./transit.js\");"), \
        src.index("    if (weatherOn) {\n      const { createWeatherLayer } = await import(\"./weather.js\");")
    assert gate < transit < weather
    assert [m.start() > gate for m in re.finditer(r"live\.css\"", src)] == [True]
    # The gates themselves: this town's map only, never the offline copy, each with its switch; vehicles
    # only for a cut named in TRANSIT_CUTS (a Map: a version called "constructor" finds nothing), and only
    # by the version the cut's own map.json gives (D8)
    assert "const ours = found.area === DEFAULT_AREA && !offline;" in src
    assert re.search(r"const cut = ours && fit && params\.get\(\"live\"\) !== \"off\" && typeof meta\.version === \"string\"\s+"
                     r"\? TRANSIT_CUTS\.get\(meta\.version\) \?\? null : null;", src)
    assert "const weatherOn = ours && params.get(\"weather\") !== \"off\";" in src
    assert TRANSIT_CUTS and all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,39}", name) for name in TRANSIT_CUTS)
    layer = (VIEWER / "transit.js").read_text()
    assert "const overlayBase = `${base}overlays/${encodeURIComponent(meta.version)}/`;" in layer
    # A forced kind of weather is honoured on this machine's own names only (D4)
    assert 'const force = ["localhost", "127.0.0.1"].includes(location.hostname) && ["snow", "rain", "mix", "storm"].includes(asked)' in src
    # Their style rules are a file of their own; the stylesheet every visitor loads has none of them
    assert (VIEWER / "live.css").exists()
    shared = re.sub(r"/\*.*?\*/", "", (VIEWER / "viewer.css").read_text(), flags=re.S)
    own = set(re.findall(r"[.#](?:temp|transit|weather)[\w-]*", (VIEWER / "live.css").read_text()))
    assert own == {".transit-layer", ".weather-layer", "#weather-status", ".temp", ".temp-stack", ".temp-where", ".transit-tip"}
    for rule in own:
        assert rule not in shared, f"viewer.css has a rule for {rule}"
    # The cuts named here have their files where this machine has built them: a cut named without its
    # masks would show "unavailable", one built and not named would show nothing. So the default version
    # is named wherever its masks are on this machine. (A fresh clone has no output/ at all and has built
    # nothing: there the line is held by what follows this test, and by the pages of the test site.)
    built = REPO_ROOT / "output" / DEFAULT_AREA / "overlays"
    if built.is_dir():
        assert sorted(p.name for p in built.iterdir() if (p / "occlusion.json").exists()) == sorted(TRANSIT_CUTS)


def test_the_default_version_is_a_named_cut_and_the_tests_cuts_are_what_they_say():
    # A site is given the default version and its vehicle files with it, so viewer.js names it among the
    # cuts that have them: on this machine, on a site, and on a fresh clone alike. Where in the line it
    # stands is nobody's promise: the line makes a Map, and it is read here as a set of names
    src = (VIEWER / "viewer.js").read_text()
    line = re.findall(r"^const TRANSIT_CUTS = .*$", src, re.M)
    assert len(line) == 1 and line[0].endswith("]);"), "one line: scripts/45_build_site.py and the tests read it as one"
    assert line[0].count('["') == len(TRANSIT_CUTS) == len(set(TRANSIT_CUTS)), "every entry is read, and no cut is named twice"
    # The whole line has the one form the tests and scripts/45_build_site.py read, entry by entry: a cut named
    # in another way (in single quotes, say) would be a cut for the page and none for them ...
    entry = r'\["[A-Za-z0-9][A-Za-z0-9._-]{0,39}", \{ trees: (?:true|false) \}\]'
    assert re.fullmatch(rf"const TRANSIT_CUTS = new Map\(\[{entry}(?:, {entry})*\]\);", line[0]), \
        'every entry of the line is written ["<name>", { trees: true|false }], the entries joined by ", "'
    # ... and no other statement adds a cut to it: the code names it twice, in that line and where the gate looks a version up
    code = "\n".join(re.sub(r"(^|\s)//.*$", "", ln) for ln in src.split("\n"))
    assert code.count("TRANSIT_CUTS") == 2 and "TRANSIT_CUTS.get(meta.version)" in code
    assert DEFAULT_VERSION in TRANSIT_CUTS
    # The tests' second cut with vehicle files is another one than the default version, never the default
    # version by accident of the line's order (it is the default version only where no other cut is named)
    assert CUT in TRANSIT_CUTS and (CUT != DEFAULT_VERSION or TRANSIT_CUTS == [DEFAULT_VERSION])
    assert WITH_VEHICLES == ([DEFAULT_VERSION, CUT] if CUT != DEFAULT_VERSION else [DEFAULT_VERSION])
    # ... and the two cuts the test site takes for cuts without vehicle files are not named. (The preview
    # the tile builder's own test pattern is cut as is not named either: test_tile_builders_test_pattern_in_the_page)
    assert not {UNNAMED, "v-no-outline"} & set(TRANSIT_CUTS)
    assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,39}", UNNAMED), "a name the pages take from ?v="


def test_geocoder_default_is_the_census_and_the_county_locator_is_off():
    assert _js_const("GEOCODER", "geocode.js") == "census"


def test_site_images_are_the_generated_placeholders():
    # Not pictures of Philadelphia (or of anything): what tests/viewer_site_images.py draws
    from PIL import Image

    made = viewer_site_images.encoded()
    assert set(made) == {"favicon.ico", "apple-touch-icon.png", "og-image.jpg"}
    ico = Image.open(VIEWER / "favicon.ico")
    assert ico.info["sizes"] == {(16, 16), (32, 32), (48, 48)}
    for frame, size in zip(viewer_site_images.favicon_frames(), (16, 32, 48)):
        have = Image.open(VIEWER / "favicon.ico")
        have.size = (size, size)
        assert np.array_equal(np.asarray(have.convert("RGBA")), np.asarray(frame)), size
    touch = Image.open(VIEWER / "apple-touch-icon.png")
    assert touch.size == (180, 180) and np.array_equal(np.asarray(touch.convert("RGB")), np.asarray(viewer_site_images.touch_icon()))
    card = Image.open(VIEWER / "og-image.jpg")
    assert card.size == (1200, 630)
    diff = np.abs(np.asarray(card.convert("RGB")).astype(int) - np.asarray(viewer_site_images.social_card()).astype(int))
    assert diff.mean() < 3, diff.mean()  # JPEG: close, not equal


# --- the map page in a browser ----------------------------------------------------------

def test_page_loads_pans_and_asks_only_its_own_server(open_page, site):
    page = open_page()
    assert page.title() == f"Pixel Media: {site.meta['label']}"
    assert page.locator("#kind").inner_text().lower() == "test pattern"  # the map says it is one
    assert page.locator("#credits-summary").inner_text() == "Test pattern · credits"
    # The default version is a cut with vehicle files: the credits name both layers' sources
    assert page.locator("#credits").text_content() == f"{site.meta['credits']} {TRANSIT_CREDIT} {WEATHER_CREDIT}"
    # Opens on State Street, at 2 map px per screen px, and writes the view into the address
    start = page.evaluate(vs.VIEW)
    sx, sy = vs.true_px(-75.39104, 39.91815)
    assert abs(start["x"] - sx) < 1 and abs(start["y"] - sy) < 1 and start["z"] == pytest.approx(0.5)
    page.wait_for_function("location.hash.startsWith('#x=')")
    assert page.evaluate("location.hash") == f"#x={round(float(sx))}&y={round(float(sy))}&z=0.500"

    # Until here nobody has touched the page: nothing of the places has been asked for
    assert not [u for u in page.seen.requests if "places" in u]
    # Pan: drag the map 200 px left and 100 px up; the view center moves the other way
    page.mouse.move(640, 500)
    page.mouse.down()
    page.mouse.move(440, 400, steps=10)
    page.mouse.up()
    page.wait_for_function(f"({vs.VIEW})().x > {start['x'] + 300}")
    vs.wait_for_map(page)
    moved = page.evaluate(vs.VIEW)
    assert moved["x"] - start["x"] == pytest.approx(400, abs=2) and moved["y"] - start["y"] == pytest.approx(200, abs=2)
    page.click("#zoom-in")
    page.wait_for_function(f"({vs.VIEW})().z > 0.79")
    vs.wait_for_map(page)
    # The keyboard: the map itself takes focus, says what it is, and the arrow keys pan it
    page.focus("#q")
    for _ in range(2):
        page.keyboard.press("Tab")
    canvas = page.evaluate("(() => { const a = document.activeElement;"
                           " return [a.className, a.getAttribute('role'), a.getAttribute('aria-label')]; })()")
    assert canvas[:2] == ["openseadragon-canvas", "application"] and "Arrow keys" in canvas[2]
    before = page.evaluate(vs.VIEW)
    page.keyboard.press("ArrowRight")
    page.wait_for_function(f"({vs.VIEW})().x > {before['x'] + 10}")
    page.click("#home")
    page.wait_for_function(f"({vs.VIEW})().z < 0.3")
    vs.wait_for_map(page)

    # Everything it asked for came from the server that served it, and it is
    # exactly these files plus tiles: no counter, no font, and of the live
    # layers the weather's three (its code, the layers' style rules and the
    # report) and the vehicles' (their code, the feed's file, and what was
    # built for the map and for this cut: _vehicle_files). Nobody is in the
    # feed, so no route's shapes and not one tile of the building mask. The
    # mouse has been over the map, so the places' three files have come too
    assert _outside(page, site) == []
    assert page.seen.failed == [], page.seen.failed
    assert page.seen.errors == [], page.seen.errors
    assert page.seen.bad == [] and [c for c in page.seen.console if c[0] == "error"] == [], (page.seen.bad, page.seen.console)
    paths = [urllib.parse.urlparse(u).path for u in page.seen.requests]
    tiles = [p for p in paths if "/map_files/" in p]
    base = f"/output/{DEFAULT_AREA}/tiles/{DEFAULT_VERSION}"
    assert sorted(set(paths) - set(tiles)) == sorted({
        "/viewer/index.html", "/viewer/viewer.css", "/viewer/vendor/openseadragon.min.js", "/viewer/viewer.js",
        "/viewer/mapfile.js", "/viewer/projection.js", "/viewer/geocode.js", "/viewer/inertia.js",
        f"{base}/map.json", f"{base}/map.dzi", *WEATHER_FILES, *_vehicle_files(), *PLACES_FILES})
    assert _vehicle_files() == [
        "/viewer/live.css", "/viewer/transit.js", "/viewer/transit_core.js", "/output/live/vehicles.json",
        f"/output/{DEFAULT_AREA}/transit/{GTFS}/routes.json", f"/output/{DEFAULT_AREA}/transit/sprites.json",
        f"/output/{DEFAULT_AREA}/transit/sprites.png", f"/output/{DEFAULT_AREA}/overlays/{DEFAULT_VERSION}/occlusion.json",
        f"/output/{DEFAULT_AREA}/transit/{GTFS}/routes/MED.json"]
    # The vehicles' layer is there and its line says what the feed's file says: nobody on the map
    assert page.locator(".transit-layer").count() == 1 and page.locator(".transit-tip").is_hidden()
    assert page.locator("#transit-status").text_content() == _no_vehicles_line(site)
    assert page.locator("#transit-status").get_attribute("aria-live") == "polite" and page.evaluate(VEHICLES) == []
    assert page.locator("#weather-status").text_content() == "" and page.locator("#temp").is_hidden()
    assert len(tiles) > 20 and all(p.startswith(f"{base}/map_files/") and p.endswith(".webp") for p in tiles)
    # Tile addresses carry a stamp of the build, so a preview cut again in
    # place is not mixed with the browser's cached tiles of the old one
    stamped = [u for u in page.seen.requests if "/map_files/" in u or u.split("?")[0].endswith(".dzi")]
    assert all(urllib.parse.urlparse(u).query == f"b={site.meta['build_id']}" for u in stamped), stamped[:3]
    assert page.evaluate("[document.cookie, Object.keys(localStorage).length, Object.keys(sessionStorage).length]") == ["", 0, 0]
    assert page.frames == [page.main_frame]


def test_search_drops_the_pin_on_the_right_pixel(open_page, site):
    page = open_page()
    before = len(page.seen.requests)
    # Typing sends nothing to anybody: the first letter asks the page's own server for the places' three files
    # (a place's name is answered on the page), and the address service hears nothing until Enter
    page.click("#q")
    assert len(page.seen.requests) == before
    page.keyboard.type("201 w front st", delay=15)
    page.wait_for_timeout(400)
    assert sorted(urllib.parse.urlparse(u).path for u in page.seen.requests[before:]) == sorted(PLACES_FILES)
    assert page.seen.census == []
    page.keyboard.press("Enter")
    page.wait_for_selector(".pin", state="attached")
    page.wait_for_function("document.getElementById('status').textContent !== 'Searching…'")

    # One request, to the Census geocoder, with the typed text plus the town, and nothing about this page
    outside = _outside(page, site)
    assert len(outside) == 1 and len(page.seen.census) == 1
    asked = page.seen.census[0]
    u = urllib.parse.urlparse(asked["url"])
    assert (u.scheme, u.netloc, u.path) == ("https", "geocoding.geo.census.gov", "/geocoder/locations/onelineaddress")
    assert {k: v[0] for k, v in asked["query"].items()} == {
        "address": "201 w front st, Media, PA", "benchmark": "Public_AR_Current", "format": "jsonp",
        "callback": asked["callback"]}
    assert asked["resource_type"] == "script"
    assert not {"referer", "origin", "cookie"} & set(asked["headers"]), asked["headers"]

    # The pin: on the pixel the projection itself gives for the geocoder's answer
    lon, lat = COURTHOUSE_ANSWER["coordinates"]["x"], COURTHOUSE_ANSWER["coordinates"]["y"]
    tx, ty = (float(v) for v in vs.true_px(lon, lat))
    page.wait_for_function(f"Math.abs(({vs.VIEW})().x - {tx}) < 1")
    vs.wait_for_map(page)
    pin = page.evaluate(vs.PIN)
    assert abs(pin["x"] - tx) < 0.5 and abs(pin["y"] - ty) < 0.5, (pin, tx, ty)
    # ... and it is drawn there: the pin's point on screen lies over that map pixel,
    assert abs(pin["under"][0] - tx) < 0.75 and abs(pin["under"][1] - ty) < 0.75, pin
    # the view has gone there at 1:1,
    view = page.evaluate(vs.VIEW)
    assert abs(view["x"] - tx) < 1 and abs(view["y"] - ty) < 1 and view["z"] == pytest.approx(1)
    # and the drawn drop's tip is on the point (the white tip of its border in a screenshot)
    ax, ay = pin["screen"]
    shot = _screenshot(page)
    box = shot[int(ay) - 26:int(ay) + 5, int(ax) - 14:int(ax) + 15].astype(int)
    white = np.argwhere(box.min(axis=2) >= 250)  # the border's pure white (it is thin and turned 45 degrees: few pixels)
    assert len(white) > 15, "no pin drawn"
    tip_row = white[:, 0].max()
    tip_cols = white[white[:, 0] == tip_row][:, 1]
    assert abs((int(ay) - 26 + tip_row + 0.5) - ay) <= 2 and abs((int(ax) - 14 + tip_cols.mean() + 0.5) - ax) <= 1.5
    red = np.argwhere((np.abs(box - np.array([209, 52, 47])).max(axis=2) < 12))
    assert len(red) > 60

    status = page.locator("#status").inner_text()
    assert status == "201 W Front St, Media, PA, 19063: approximate location, at street level."
    assert page.locator("#status").get_attribute("aria-live") == "polite"
    # The sandbox frame is gone again, and the page is as it was
    assert page.frames == [page.main_frame] and page.seen.errors == []
    assert page.title() == f"Pixel Media: {site.meta['label']}"

    # An empty search takes the pin away and asks nobody
    page.fill("#q", "")
    page.keyboard.press("Enter")
    page.wait_for_selector(".pin", state="detached")
    assert page.locator("#status").inner_text() == "" and len(page.seen.census) == 1


def _screenshot(page):
    import io

    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(page.screenshot())).convert("RGB"))


def test_search_says_outside_no_match_and_unavailable(open_page, site):
    page = open_page()
    assert _search(page, "201 w front st") == "201 W Front St, Media, PA, 19063: approximate location, at street level."
    # A full address elsewhere is sent as typed and is not on the map
    # (the recording's answer to "201 W Front St" alone: Louisiana and Tennessee)
    vs.answer_census(page, vs.census_answer("201 W Front St"), seen=page.seen.census)
    assert _search(page, "201 N W Front St, Vivian, LA") == "201 N W Front St, Vivian, LA, 71082 is outside this map."
    assert page.seen.census[-1]["address"] == "201 N W Front St, Vivian, LA"  # names a state: sent as typed
    assert page.locator(".pin").count() == 1  # the earlier pin stays where it was

    # Inside the fit's box but outside the outline: the outline decides, not the box
    for place in (vs.WEST_OF_OUTLINE, vs.IN_HOLE):
        page.unroute(vs.CENSUS)
        vs.answer_census(page, vs.matches((*place, "1 SOMEWHERE RD, MEDIA, PA, 19063")))
        assert page.evaluate("([fit, lon, lat]) => import('./projection.js').then((p) => p.inBounds(fit, lon, lat))",
                             [site.meta["fit"], *place])
        assert _search(page, "1 Somewhere Rd") == "1 Somewhere Rd, Media, PA, 19063 is outside this map."

    # Several matches: the first one on the map is taken
    page.unroute(vs.CENSUS)
    vs.answer_census(page, vs.matches((-93.985, 32.873, "201 N W FRONT ST, VIVIAN, LA, 71082"),
                                      (*vs.WEST_OF_OUTLINE, "5 WEST RD, MEDIA, PA, 19063"),
                                      (*COURTHOUSE, "201 W FRONT ST, MEDIA, PA, 19063"),
                                      (-75.3900, 39.9200, "9 OTHER ST, MEDIA, PA, 19063")))
    assert _search(page, "201 w front").startswith("201 W Front St, Media, PA, 19063: approximate")
    pin = page.evaluate(vs.PIN)
    cx, cy = (float(v) for v in vs.true_px(*COURTHOUSE))
    assert abs(pin["x"] - cx) < 0.5 and abs(pin["y"] - cy) < 0.5

    # No match (the recording's answer to a place name), with the pin left alone
    page.unroute(vs.CENSUS)
    vs.answer_census(page, vs.census_answer("Delaware County Courthouse, Media, PA"))
    said = _search(page, "Delaware County Courthouse")
    assert said.startswith("No address matched “Delaware County Courthouse”.") and "intersection" in said

    # An answer that isn't one, a server error, a script that never calls back: unavailable.
    # A match without usable coordinates is no match.
    unavailable = "Search is unavailable right now."
    nothing = "No address matched “201 w front st”. Try a street address or an intersection, such as 201 W Front St."
    for kwargs, expected in (({"answer": {"errors": ["nope"]}}, unavailable), ({"status": 500}, unavailable),
                             ({"script": "window.nothing = 1;"}, unavailable),
                             ({"answer": {"result": {"addressMatches": [{"coordinates": {"x": "east", "y": None}}]}}}, nothing)):
        page.unroute(vs.CENSUS)
        vs.answer_census(page, **kwargs)
        assert _search(page, "201 w front st") == expected, kwargs
    assert page.seen.errors == [] and page.frames == [page.main_frame]


def test_geocoder_script_runs_in_a_sandbox(open_page, site):
    # JSONP is a script from another site. It must not be able to touch the
    # page, and what it says must only ever be shown as text.
    hostile = """
      try { parent.document.title = "owned"; } catch (e) {}
      try { parent.document.body.setAttribute("data-owned", "1"); } catch (e) {}
      try { top.location.href = "https://example.invalid/"; } catch (e) {}
      try { parent.localStorage.setItem("owned", "1"); } catch (e) {}
      try { window.open("https://example.invalid/"); } catch (e) {}
      var reach = "no"; try { reach = String(parent.location.href); } catch (e) {}
      /**/CALLBACK({"result": {"addressMatches": [{"coordinates": {"x": -75.3917, "y": 39.9197},
        "matchedAddress": "<img src=x onerror=\\"document.title='owned'\\"> " + reach}]}});
    """
    page = open_page(answers=None)
    vs.answer_census(page, script=hostile)
    said = _search(page, "201 w front st")
    page.wait_for_selector(".pin", state="attached")
    assert said.startswith('<img src=x onerror="document.title=\'owned\'"> no: approximate')  # text, and no page address
    assert page.locator("#status img").count() == 0
    assert page.title() == f"Pixel Media: {site.meta['label']}"
    assert page.evaluate("[document.body.dataset.owned ?? null, localStorage.getItem('owned'), location.origin + location.pathname]") \
        == [None, None, site.map]
    assert len(page.context.pages) == 1 and page.frames == [page.main_frame]
    assert _outside(page, site) == [u for u in page.seen.requests if "geocoding.geo.census.gov" in u] and len(_outside(page, site)) == 1

    # Nor can it read this page's address, with its ?v= and its #x/y/z view, from where it runs.
    # (A frame made with srcdoc hands the whole address over as document.baseURI; the frame is
    # opened from a data: address for that reason.)
    peek = """
      var all = [document.baseURI, document.URL, document.referrer, location.href].join(" ");
      var saw = ["index.html", "v=v1", "x=3000"].filter(function (w) { return all.indexOf(w) >= 0; });
      /**/CALLBACK({"result": {"addressMatches": [{"coordinates": {"x": -75.3917, "y": 39.9197},
        "matchedAddress": "saw [" + saw.join(",") + "] from " + self.origin}]}});
    """
    page = open_page(f"{site.map}?v={DEFAULT_VERSION}#x=3000&y=2700&z=1.000", answers=None)
    assert "index.html?v=v1#x=3000" in page.url
    vs.answer_census(page, script=peek)
    assert _search(page, "201 w front st") == "saw [] from null: approximate location, at street level."


def test_share_links(open_page, site):
    # A link holds the view in map pixels; opening it shows that view
    page = open_page(f"{site.map}#x=5000&y=2600&z=1.000", wait="open")
    assert page.evaluate(vs.VIEW) == pytest.approx({"x": 5000, "y": 2600, "z": 1.0}, abs=0.01)
    # Pasting another link into the same tab moves the map
    page.evaluate("location.hash = '#x=2500&y=3000&z=2.000'")
    page.wait_for_function(f"Math.abs(({vs.VIEW})().x - 2500) < 0.5")
    assert page.evaluate(vs.VIEW) == pytest.approx({"x": 2500, "y": 3000, "z": 2.0}, abs=0.01)
    # ... and the page keeps the address in step with what is shown
    page.click("#zoom-out")
    page.wait_for_function("location.hash === '#x=2500&y=3000&z=1.250'")
    # A link pasted while the map is still settling: the page's own rewrite of
    # the address (when an animation ends) can land before the page hears of
    # the paste. Done here in that order, in one task; the pasted link wins.
    # (Without that, this test's first paste failed now and then on a busy machine.)
    page.evaluate("location.hash = '#x=6000&y=1500&z=1.000'; history.replaceState(null, '', '#x=2500&y=3000&z=1.250');")
    page.wait_for_function(f"Math.abs(({vs.VIEW})().x - 6000) < 0.5")
    assert page.evaluate(vs.VIEW) == pytest.approx({"x": 6000, "y": 1500, "z": 1.0}, abs=0.01)
    page.wait_for_function("location.hash === '#x=6000&y=1500&z=1.000'")
    page.evaluate("location.hash = '#x=2500&y=3000&z=1.250'")
    page.wait_for_function(f"Math.abs(({vs.VIEW})().x - 2500) < 0.5")
    page.wait_for_function("location.hash === '#x=2500&y=3000&z=1.250'")
    # A link that isn't three sane numbers is ignored: the map stays where it is
    bad = ["#x=abc&y=1&z=1", "#x=100&y=100&z=0", "#x=100&y=100&z=-3", "#x=1e12&y=100&z=1", "#z=1", "#x=NaN&y=NaN&z=NaN",
           "#x=100&y=100&z=Infinity", "#x=100&y=-99999&z=1", "#", "#x=100&y=100&z=65"]
    for link in bad:
        page.evaluate("(h) => { location.hash = h; }", link)
        page.wait_for_timeout(60)
        assert page.evaluate(vs.VIEW) == pytest.approx({"x": 2500, "y": 3000, "z": 1.25}, abs=0.01), link
    # ... and opened fresh, it gives the start view instead of a broken one
    sx, sy = vs.true_px(-75.39104, 39.91815)
    page = open_page(site.map + bad[1], wait="open")
    view = page.evaluate(vs.VIEW)
    assert abs(view["x"] - sx) < 1 and abs(view["y"] - sy) < 1 and view["z"] == pytest.approx(0.5)
    assert page.seen.errors == []


def test_a_tile_that_fails_once_is_asked_for_again_and_drawn(open_page, site):
    # A request that fails in passing (a busy local server, a weak connection)
    # must not leave a blurred patch for good. OpenSeadragon gives a failed tile
    # up unless told to retry, and after a retry goes on drawing the level
    # below until the view moves; the page sees to both. Here every full-size
    # tile fails its first request. Afterwards the screen must show the
    # full-size picture: the very pixels of the frame the test map was cut from.
    page = open_page("about:blank", wait=False)
    asked = {}

    def fails_once(route):
        asked[route.request.url] = asked.get(route.request.url, 0) + 1
        if asked[route.request.url] == 1:
            route.abort("connectionreset")
        else:
            route.continue_()

    page.route("**/map_files/13/*", fails_once)   # level 13 is full size for an 8192 px map
    page.goto(f"{site.map}#x=3000&y=2700&z=1.000")
    vs.wait_for_map(page, tiles=False)
    # Screen px (sx, sy) of the 1280 x 800 page shows map px (3000 - 640 + sx, 2700 - 400 + sy).
    # This window lies inside frame_04_04 (map px 2048 to 3072 both ways), clear of the page's panels.
    frame = np.asarray(vs._cell_image(4, 4)).astype(int)
    want = frame[2450 - 2048:2750 - 2048, 2460 - 2048:2960 - 2048]
    same = 0.0
    for _ in range(40):   # up to 20 s: the tiles of the window can be back before the last of the others is
        page.wait_for_timeout(500)
        got = _screenshot(page)[150:450, 100:600].astype(int)
        same = float((np.abs(got - want).max(axis=2) <= 6).mean())
        if same > 0.999 and asked and min(asked.values()) >= 2:
            break
    assert asked and min(asked.values()) >= 2, asked   # each one failed, and was asked for again
    assert same > 0.999, f"only {same:.1%} of the window shows the full-size tiles"
    assert page.seen.errors == []


def test_unknown_version_falls_back_with_a_note_and_names_are_checked(open_page, site):
    page = open_page(f"{site.map}?v=v999", wait="open")
    assert page.locator("#status").inner_text() == f"That map version isn't available here, so this is {site.meta['label']}."
    assert page.title() == f"Pixel Media: {site.meta['label']}"
    # What the address asked for is never printed: a link cannot put its words on the page
    page = open_page(f"{site.map}?v=SOMEBODYS-WORDS&area=MORE.WORDS", wait="open")
    assert page.locator("#status").inner_text() == f"That map version isn't available here, so this is {site.meta['label']}."
    shown = page.evaluate("document.documentElement.outerHTML + ' ' + document.title")
    assert "SOMEBODYS" not in shown and "MORE.WORDS" not in shown
    assert page.get_attribute("#about-link", "href") == f"about.html?area={DEFAULT_AREA}&v={DEFAULT_VERSION}"
    # An existing other version is shown as asked, with no note
    page = open_page(f"{site.map}?v=v-no-outline", wait="open")
    assert page.title() == "Pixel Media: An older map" and page.locator("#status").inner_text() == ""
    assert page.get_attribute("#about-link", "href") == "about.html?area=media&v=v-no-outline"

    # ?area= and ?v= become part of a path: anything but a plain name is not
    # used at all, and what was asked for is not handed on to be shown.
    # (mapfile.js loadMap, as both pages call it.)
    default = f"/output/{DEFAULT_AREA}/tiles/{DEFAULT_VERSION}/map.json"
    keys = "area,base,dzi,meta,missing,version"
    for query in ("?area=../../viewer&v=v1", "?v=..%2F..%2Fviewer", "?area=//example.invalid/x", "?v=https://example.invalid/",
                  "?area=media%00&v=v1", "?v=" + "a" * 200, "?area=.hidden", "?v=a/b", "?v=", "?area=media&v=v1&v=../x"):
        del page.seen.requests[:]
        got = page.evaluate("(q) => import('./mapfile.js').then((m) => m.loadMap(q))"
                            ".then((f) => [f.area, f.version, f.missing, Object.keys(f).sort().join()])", query)
        asked = [urllib.parse.urlparse(u).path for u in page.seen.requests if u.endswith("map.json")]
        if query == "?area=media&v=v1&v=../x":  # the first value counts, and it is a plain name
            assert got == [DEFAULT_AREA, DEFAULT_VERSION, False, keys] and asked == [default]
            continue
        assert got == [DEFAULT_AREA, DEFAULT_VERSION, True, keys], (query, got)
        assert asked == [default] and _outside(page, site) == [], (query, asked)
    names = page.evaluate("""(ns) => import('./mapfile.js').then((m) => ns.map((n) => m.safeName(n)))""",
                          ["media", "v0-synthetic", "r1", "a.b_c-1", "", "..", "a..b", "-x", "a/b", "a\\b", "a b", "a%2e",
                           None, 7, "x" * 41])
    assert names == ["media", "v0-synthetic", "r1", "a.b_c-1", None, None, None, None, None, None, None, None, None, None, None]


def test_a_map_without_outline_or_kind_still_works(open_page, site):
    # An older map.json: no "boundary", no "preview"/"stage", no origin line in its credits
    page = open_page(f"{site.map}?v=v-no-outline")
    assert page.locator("#kind").is_hidden()
    assert page.locator("#credits-summary").inner_text() == "Credits and sources"
    assert page.locator("#credits").text_content() == f"Data: something. No origin line here. {vs.ORIGIN_CREDIT} {WEATHER_CREDIT}"
    # No build id either: the tiles are stamped with the build date instead
    stamped = [u for u in page.seen.requests if "/map_files/" in u]
    assert stamped and all(urllib.parse.urlparse(u).query == "b=20261124" for u in stamped)
    # Without an outline the image's own rectangle decides: the place west of
    # the made-up outline is on this map, Louisiana is not
    page.unroute(vs.CENSUS)
    vs.answer_census(page, vs.matches((*vs.WEST_OF_OUTLINE, "5 WEST RD, MEDIA, PA, 19063")))
    assert _search(page, "5 West Rd").startswith("5 West Rd, Media, PA, 19063: approximate")
    page.unroute(vs.CENSUS)
    vs.answer_census(page, vs.census_answer("201 W Front St"))
    assert _search(page, "201 N W Front St, Vivian, LA").endswith("is outside this map.")


def test_no_map_built_yet_says_so(browser, tmp_path):
    vs.link_viewer(tmp_path)
    with vs.serve(tmp_path) as base:
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"{base}/viewer/index.html")
        page.wait_for_function("document.getElementById('status').textContent !== ''")
        assert page.locator("#status").inner_text().startswith("No map has been built here yet.")
        assert page.locator("#credits").text_content() == vs.ORIGIN_CREDIT  # credit is shown whatever happens
        assert page.locator("#q").is_disabled() and page.locator("#zoom-in").is_disabled()
        assert errors == []
        page.goto(f"{base}/viewer/about.html")
        page.wait_for_function("document.getElementById('map-what').textContent.startsWith('No map')")
        assert errors == []
        page.close()

    # On a published site (any host but this machine) the note does not show the project's
    # scripts and folders to a visitor. The made-up host is answered here from the files; it is never looked up.
    def files(route):
        path = urllib.parse.urlparse(route.request.url).path
        f = VIEWER / path.removeprefix("/viewer/")
        if path.startswith("/viewer/") and f.is_file():
            kind = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}.get(f.suffix, "application/octet-stream")
            route.fulfill(status=200, content_type=kind, body=f.read_bytes())
        else:
            route.fulfill(status=404, content_type="text/plain", body="not found")

    ctx = browser.new_context()
    ctx.route("http://map.invalid/**", files)
    page = ctx.new_page()
    page.goto("http://map.invalid/viewer/index.html")
    page.wait_for_function("document.getElementById('status').textContent !== ''")
    assert page.locator("#status").inner_text() == "No map has been published here yet."
    assert page.locator("#credits").text_content() == vs.ORIGIN_CREDIT and page.locator("#q").is_disabled()
    ctx.close()


def test_offline_copy_never_searches(open_page, site):
    # scripts/27_offline_copy.py marks its copy of the page; there a search must not leave the machine
    def offline(route):
        html = (VIEWER / "index.html").read_text()
        route.fulfill(status=200, content_type="text/html", body=html.replace('<html lang="en">', '<html lang="en" data-offline="1">', 1))

    page = open_page("about:blank", wait=False)
    page.route("**/viewer/index.html", offline)
    page.goto(site.map)
    vs.wait_for_map(page)
    assert _search(page, "201 w front st") == "Address search needs the internet; it is off in this offline copy."
    page.wait_for_timeout(300)
    assert _outside(page, site) == [] and page.seen.census == [] and page.locator(".pin").count() == 0


def test_phone_layout_keeps_everything_on_screen(open_page, site):
    page = open_page(viewport={"width": 390, "height": 844}, device_scale_factor=3, is_mobile=True, has_touch=True)
    # The vehicles' line is one of the bar's now (the default map shows vehicles), under the search field
    boxes = {sel: page.locator(sel).bounding_box() for sel in (".bar", "#q", "#search button", ".controls", ".credits", "#zoom-in",
                                                               "#transit-status")}
    for sel, b in boxes.items():
        assert b and b["x"] >= 0 and b["y"] >= 0 and b["x"] + b["width"] <= 390 and b["y"] + b["height"] <= 844, (sel, b)
    assert page.locator("#transit-status").text_content() == _no_vehicles_line(site)
    assert _within(boxes["#transit-status"], boxes[".bar"]) and boxes["#transit-status"]["y"] >= boxes["#q"]["y"] + boxes["#q"]["height"]
    assert boxes["#zoom-in"]["width"] >= 40 and boxes["#search button"]["height"] >= 32  # big enough to tap
    # The bar, the buttons and the credits don't cover one another
    def overlap(a, b):
        return not (a["x"] + a["width"] <= b["x"] or b["x"] + b["width"] <= a["x"]
                    or a["y"] + a["height"] <= b["y"] or b["y"] + b["height"] <= a["y"])
    assert not overlap(boxes[".bar"], boxes[".controls"]) and not overlap(boxes[".controls"], boxes[".credits"])
    assert float(page.evaluate("getComputedStyle(document.getElementById('q')).fontSize").rstrip("px")) >= 16  # no zoom on focus
    assert page.evaluate("document.documentElement.scrollWidth") <= 390
    # With the credits open, and a long status line, still on screen
    page.click("#credits-summary")
    _search(page, "201 w front st")
    for sel in (".bar", ".credits"):
        b = page.locator(sel).bounding_box()
        assert b["y"] >= 0 and b["y"] + b["height"] <= 844 and b["x"] + b["width"] <= 390, (sel, b)


# --- the note a cut was given (map.json "note"), beside the title -------------------------

PHONE = {"viewport": {"width": 390, "height": 844}, "is_mobile": True, "has_touch": True}
# A note nobody should write, and anybody can: a map.json is a file. Were it written as markup, the picture
# that cannot load would run its handler and the tab would be named RAN
MARKUP_NOTE = '<img src=x onerror="document.title=\'RAN\'"> & <script>alert(1)</script>'


def _with_map_json(open_page, site, url=None, **options):
    """with_map(**changes) -> the page (the map page, or `url`) shown with the site's map.json changed so."""
    def with_map(wait=True, **changes):
        meta = {**site.meta, **changes}
        page = open_page("about:blank", wait=False, **options)
        page.route(f"**/tiles/{DEFAULT_VERSION}/map.json",
                   lambda route: route.fulfill(status=200, content_type="application/json", body=json.dumps(meta)))
        page.dialogs = []
        page.on("dialog", lambda d: (page.dialogs.append(d.message), d.dismiss()))
        page.goto(url or site.map)
        if wait:
            _wait(page)
        return page

    return with_map


@pytest.mark.parametrize("options", [{}, PHONE], ids=["desktop", "phone"])
def test_a_note_with_markup_is_shown_as_text(open_page, site, options):
    # R-cp-08: the badge was filled by a script in the page, which the test against markup-writing
    # calls did not read, and no page was ever given such a note
    label = f"{site.meta['label']} ({MARKUP_NOTE})"    # the tile builder ends the label with the note
    page = _with_map_json(open_page, site, **options)(note=MARKUP_NOTE, label=label)
    badge = page.locator("#note")
    assert badge.is_visible() and badge.text_content() == MARKUP_NOTE
    # no element was made of it, anywhere on the page, and nothing in it ran or was asked for
    scripts = len(re.findall(r"<script\b", (VIEWER / "index.html").read_text()))
    assert page.evaluate("[document.querySelectorAll('#note *').length, document.querySelectorAll('.bar img, .bar script').length,"
                         " document.scripts.length]") == [0, 0, scripts]
    assert page.title() == f"Pixel Media: {label}" and page.dialogs == []
    assert page.locator("#kind").inner_text().lower() == "test pattern"   # the page is otherwise as it was
    # ... which is the default map with both layers: the map's files, the weather's three and the vehicles'
    # (nobody is in the feed), by name, and not one more
    asked = {urllib.parse.urlparse(u).path.rsplit("/", 1)[-1] for u in page.seen.requests if "/map_files/" not in u}
    assert asked == {"index.html", "viewer.css", "openseadragon.min.js", "viewer.js", "mapfile.js", "projection.js",
                     "geocode.js", "inertia.js", "map.json", "map.dzi", "live.css", "weather.js", "weather.json",
                     "transit.js", "transit_core.js", "vehicles.json", "routes.json", "MED.json", "sprites.json",
                     "sprites.png", "occlusion.json"}
    assert asked == {p.rsplit("/", 1)[-1] for p in (*_map_files(), *WEATHER_FILES, *_vehicle_files())}
    assert page.locator("#transit-status").text_content() == _no_vehicles_line(site)
    assert _outside(page, site) == [] and page.seen.errors == [] and page.seen.bad == [] and page.seen.failed == []
    box, bar = badge.bounding_box(), page.locator(".bar").bounding_box()
    assert bar["x"] <= box["x"] and box["x"] + box["width"] <= bar["x"] + bar["width"]
    assert page.evaluate("document.documentElement.scrollWidth") <= page.viewport_size["width"]


def test_the_about_page_shows_a_label_with_markup_as_text(open_page, site):
    # The same map.json on the other page: its label ends with the note
    label = f"{site.meta['label']} ({MARKUP_NOTE})"
    page = _with_map_json(open_page, site, url=site.about)(wait=False, note=MARKUP_NOTE, label=label)
    page.wait_for_function("document.getElementById('map-what').textContent.includes('RAN')")
    assert page.locator("#map-what").inner_text() == f"{label}. {site.meta['description']}"
    assert page.evaluate("[document.querySelectorAll('main img, main script').length, document.title === 'RAN']") == [0, False]
    assert page.dialogs == [] and page.seen.errors == [] and page.seen.bad == [] and _outside(page, site) == []


def test_in_a_narrow_bar_a_note_goes_under_the_title_when_it_does_not_fit_beside_it(open_page, site):
    # R-cp-12: on a phone a preview's note stood beside the title and the kind badge, squeezed into a
    # column 113 px wide, three lines of two words
    def boxes(page):
        return {sel: page.locator(sel).bounding_box() for sel in (".bar", "h1", "#kind", "#note", "#q")}

    def one_line(b):   # the kind badge never wraps: a note as high as it is one line
        return b["#note"]["height"] == pytest.approx(b["#kind"]["height"], abs=1)

    def inside_the_bar(b):
        bar = b[".bar"]
        return all(bar["x"] <= b[s]["x"] and b[s]["x"] + b[s]["width"] <= bar["x"] + bar["width"]
                   and bar["y"] <= b[s]["y"] and b[s]["y"] + b[s]["height"] <= bar["y"] + bar["height"]
                   for s in ("h1", "#kind", "#note", "#q"))

    phone = _with_map_json(open_page, site, **PHONE)
    preview = "render of Nov. 25, before any drawing"
    page = phone(stage="render", note=preview)
    b = boxes(page)
    assert page.locator("#kind").inner_text().lower() == "3d render preview" and page.locator("#note").text_content() == preview
    assert b["#kind"]["y"] < b["h1"]["y"] + b["h1"]["height"], "the kind badge stays on the title's line"
    assert b["#note"]["y"] >= b["#kind"]["y"] + b["#kind"]["height"], "the note is under the title's line"
    assert b["#note"]["x"] == pytest.approx(b["h1"]["x"], abs=1) and one_line(b), "from the bar's left edge, in one line"
    assert b["#q"]["y"] >= b["#note"]["y"] + b["#note"]["height"] and inside_the_bar(b)
    assert b[".bar"]["y"] + b[".bar"]["height"] < 844 / 4 and page.evaluate("document.documentElement.scrollWidth") <= 390

    # the longest note the builder allows: under the title, wrapped inside the bar
    longest = "test drawing of the whole borough, plain model, no style file, eight steps, seed"
    assert len(longest) == 80
    page = phone(stage="render", note=longest)
    b = boxes(page)
    assert page.locator("#note").text_content() == longest
    assert b["#note"]["y"] >= b["#kind"]["y"] + b["#kind"]["height"] and not one_line(b) and inside_the_bar(b)
    assert b["#note"]["height"] < 3.5 * b["#kind"]["height"], "two or three lines, not a column of words"
    assert b[".bar"]["y"] + b[".bar"]["height"] < 844 / 4 and page.evaluate("document.documentElement.scrollWidth") <= 390

    # a note that fits beside the title stays there
    page = phone(stage="render", note="trial")
    b = boxes(page)
    assert b["#note"]["y"] == pytest.approx(b["#kind"]["y"], abs=1) and b["#note"]["x"] > b["#kind"]["x"] and one_line(b)

    # one word as long as a note may be (no builder writes one, a map.json made by hand can hold it): broken, not sticking out
    page = phone(stage="render", note="x" * 80)
    b = boxes(page)
    assert page.locator("#note").text_content() == "x" * 80 and inside_the_bar(b) and not one_line(b)

    # a wide bar is as it was: the note beside the title, the search field under them when they leave it no room
    wide = _with_map_json(open_page, site)
    page = wide(stage="render", note=preview)
    b = boxes(page)
    assert b["#note"]["y"] == pytest.approx(b["#kind"]["y"], abs=1) and b["#note"]["x"] > b["#kind"]["x"] and one_line(b)
    assert inside_the_bar(b)
    assert inside_the_bar(boxes(wide(stage="render", note="x" * 80)))


# --- the about page ---------------------------------------------------------------------

def test_about_page_shows_this_maps_credits_and_asks_only_its_own_server(open_page, site):
    page = open_page(site.about, wait=False)
    page.wait_for_function("document.querySelectorAll('#data-credits li').length > 0")
    assert [li.split("\n")[0] for li in page.locator("#data-credits li").all_inner_texts()] == site.meta["data_credits"]
    assert page.locator("#credits-missing").is_hidden()
    # Each source carries the terms the download log recorded for it, folded away
    terms = page.locator("#data-credits li details")
    assert terms.count() == len(site.meta["data_sources"]) and not terms.first.evaluate("(d) => d.open")
    assert terms.first.locator("p").text_content() == "Made-up terms for source 0."
    assert page.locator("#kind").inner_text().lower() == "test pattern"
    assert page.locator("#map-what").inner_text() == f"{site.meta['label']}. {site.meta['description']}"
    assert page.locator("#map-version").inner_text() == f"Map version {DEFAULT_VERSION}, built {site.meta['built']}."
    # A test pattern shows none of the data whose credits it carries, and the page says so
    assert page.locator("#sources-note").inner_text() == ("This copy is a test pattern and shows none of this data: "
                                                          "the list is that of the map it stands in for.")
    text = page.locator("main").inner_text()
    for said in ("Wall colours and window patterns are typical, not surveyed", "Pixel Philly", "Stephen Stirling", "MIT licence",
                 "isometric-nyc", "tiny.london", "Only when you press Go or Enter", "geocoding.geo.census.gov",
                 "the U.S. Census Bureau", "Results are approximate", "the Pixel Media project", "The ground is flat",
                 "The request does not say which page or site it comes from", "in a sealed frame",
                 "your internet address and the kind of browser you use"):
        assert said in text, said
    # D7: a short section for each live layer: what is shown, where it comes from, how often it is asked,
    # and that the page asks only its own server. D3: the weather is the airport's, and the page says so
    # How often: the sources are asked on demand. A page asks its own server for a small file; the server
    # asks SEPTA or the weather service only when it is asked and its copy is older than 15 seconds or
    # five minutes; with no map open nobody is asked. (That is the site's function; the sentences that
    # stood here before, of a computer asking on a timer, were the local feed script's.)
    for said in ("Live vehicles", "the trolley on State Street (route D1, long known as Route 101)",
                 "SEPTA’s public TransitView and TrainView feeds", "Only when somebody is looking",
                 "asks the server that sent the page for a small file of vehicle positions, every 15 seconds while its tab is in front",
                 "If the server’s copy of that file is at least 15 seconds old, it asks SEPTA and keeps the new answer",
                 "With no map open, nobody asks, and SEPTA is not asked either",
                 "Your browser never talks to SEPTA", "they pass behind buildings",
                 "says so when there are none", "When it rains or snows at Philadelphia International Airport",
                 "(station KPHL), about 9 miles east-southeast of Media", "It is not a reading taken in Media",
                 "for the latest report, as a small file, when it opens and every five minutes while its tab is in front",
                 "If the server’s copy of that file is at least five minutes old, it asks the weather service and keeps the new answer",
                 "With no map open, nobody asks, and the weather service is not asked either",
                 "Your browser never talks to the weather service",
                 "A report more than two hours old is not shown", "nothing falls and nothing glides",
                 "and the vehicle, weather and places files described above) comes from the same server as the pages"):
        assert said in text, said
    # The places (viewer/places.js; tests/test_places_page.py holds what the list of links shows): which
    # answer, that a home has no details, where the names come from, and what a browser asks for
    for said in ("the town’s public places answer", "Nothing marks a place beforehand", "A short list kept by hand",
                 "Shops and restaurants are not on it", "A click on a house does nothing, the same nothing as a click on a lawn or a street",
                 "The file of places holds the listed places and nothing else: it has no word about any home",
                 "or when you open a link that names a place", "This page asks for the same file, for the list below",
                 "© OpenStreetMap contributors",
                 "Choosing a place sends nothing to anybody", "it says nothing about private homes",
                 "is answered on the page and is not sent at all",
                 "The geocoder knows street addresses and intersections, not the names of places"):
        assert said in text, said
    for gone in ("asks SEPTA every 15 seconds", "asks the weather service every five minutes",
                 "The computer that serves these pages"):
        assert gone not in text, gone
    assert text.count("Only that file, from the same server as the page.") == 2
    assert page.locator("main h2").all_inner_texts() == [
        "THIS COPY OF THE MAP", "How the map is made", "What to keep in mind", "Live vehicles", "Weather", "Places",
        "Address search and your privacy", "Data sources", "Where the code comes from"]
    # ... and nothing of how the parent's site was published, nor of what kind of service this one runs on
    for gone in NOT_ON_ABOUT_PAGE:
        assert gone not in text, gone
    links = page.eval_on_selector_all("a[href]", "els => els.map((a) => a.href)")
    outside = sorted({u for u in links if urllib.parse.urlparse(u).netloc != site.host})
    assert outside == ["https://github.com/sstirling/pixel-philly", "https://isometric.nyc/", "https://tiny.london/",
                       "https://www.openstreetmap.org/copyright"]
    assert page.get_attribute("#back", "href") == "index.html"
    # The licence text is linked where the page says whose code this is, in the paragraph on this project's changes
    where = page.locator("main h2", has_text="Where the code comes from").locator("xpath=following-sibling::p[2]")
    assert where.inner_text().startswith("The changes made for Media, by the Pixel Media project, are under the same MIT licence.")
    assert where.locator("a").evaluate_all("els => els.map((a) => [a.getAttribute('href'), a.textContent])") == [["LICENSE.txt", "The licence text"]]
    assert _outside(page, site) == [] and page.seen.errors == [] and page.seen.failed == []
    assert sorted({urllib.parse.urlparse(u).path for u in page.seen.requests}) == sorted([
        "/viewer/about.html", "/viewer/about.css", "/viewer/about.js", "/viewer/mapfile.js", "/viewer/geocode.js",
        f"/output/{DEFAULT_AREA}/tiles/{DEFAULT_VERSION}/map.json", PLACES_FILES[-1]])      # ... and this cut's places, for its list of links
    # The licence texts it links to are really there: the viewer library's, and the code's own
    assert page.request.get(f"{site.base}/viewer/vendor/LICENSE-openseadragon.txt").ok
    served = page.request.get(f"{site.base}/viewer/LICENSE.txt")
    assert served.ok and served.text() == (VIEWER / "LICENSE.txt").read_text()

    # A map.json with the credits but not their terms: the credits alone. This one
    # says it is a render preview, which does show the data: the list is its own
    def credits_only(route):
        meta = {**{k: v for k, v in site.meta.items() if k != "data_sources"}, "stage": "render"}
        route.fulfill(status=200, content_type="application/json", body=json.dumps(meta))

    page = open_page("about:blank", wait=False)
    page.route(f"**/tiles/{DEFAULT_VERSION}/map.json", credits_only)
    page.goto(site.about)
    page.wait_for_function("document.querySelectorAll('#data-credits li').length > 0")
    assert page.locator("#data-credits li").all_inner_texts()[:2] == site.meta["data_credits"][:2]
    assert page.locator("#data-credits li details").count() == 0
    assert page.locator("#kind").inner_text().lower() == "3d render preview"
    assert page.locator("#sources-note").inner_text() == "This is the list for the map described above."

    # For an older map.json with only the one-line credits, that line is shown
    page = open_page(f"{site.about}?v=v-no-outline", wait=False)
    page.wait_for_function("document.getElementById('credits-missing').textContent.startsWith('Data: something')")
    assert page.locator("#data-credits li").count() == 0 and page.locator("#kind").is_hidden()
    assert page.get_attribute("#back", "href") == "index.html?area=media&v=v-no-outline"


# --- the live layers in the page: the weather ------------------------------------------------------
# D3, D4, D6, D7. The site's own report is quiet (QUIET); a test that wants weather answers the request.

AIRPORT_WORDS = "reported at Philadelphia International Airport, about 9 miles from Media."
MOVING = {"reduced_motion": "no-preference"}
MAP_FILES = ["/viewer/index.html", "/viewer/viewer.css", "/viewer/vendor/openseadragon.min.js", "/viewer/viewer.js",
             "/viewer/mapfile.js", "/viewer/projection.js", "/viewer/geocode.js", "/viewer/inertia.js"]


def _map_files(version=DEFAULT_VERSION, area=DEFAULT_AREA):
    return [*MAP_FILES, f"/output/{area}/tiles/{version}/map.json", f"/output/{area}/tiles/{version}/map.dzi"]


def _box(page, selector):
    return page.locator(selector).bounding_box()


def _apart(a, b):
    return (a["x"] + a["width"] <= b["x"] or b["x"] + b["width"] <= a["x"]
            or a["y"] + a["height"] <= b["y"] or b["y"] + b["height"] <= a["y"])


def _within(inner, outer):
    return (outer["x"] <= inner["x"] and inner["x"] + inner["width"] <= outer["x"] + outer["width"]
            and outer["y"] <= inner["y"] and inner["y"] + inner["height"] <= outer["y"] + outer["height"])


def test_rain_falls_when_the_report_says_so_and_the_words_name_the_airport(open_page, site):
    page = _live(open_page, site.map, weather=_report(), **MOVING)
    page.wait_for_function(f"({PAINTED})() > 0.99")          # the wash covers the map; the streaks are in it
    assert page.locator("#weather-status").text_content() == f"Rain {AIRPORT_WORDS}"
    assert page.locator("#weather-status").get_attribute("aria-live") == "polite"
    # The badge: 7.2 C is 45 F, with the airport's letters, its words for a screen reader and a pointer
    badge = page.locator("#temp")
    words = "45°F, rain, at Philadelphia International Airport, about 9 miles from Media"
    assert badge.is_visible() and badge.get_attribute("title") == words and badge.get_attribute("data-icon") == "rain"
    assert badge.locator(".visually-hidden").text_content() == words and badge.locator("svg").count() == 3
    assert badge.locator(".temp-where").is_visible(), "the letters PHL: the number is not the town's own"
    # top right, clear of the bar and of the buttons
    box, bar = _box(page, "#temp"), _box(page, ".bar")
    assert box["y"] == 12 and box["x"] + box["width"] == 1280 - 12 and _apart(box, bar) and _apart(box, _box(page, ".controls"))
    assert page.evaluate("document.getElementById('temp').parentElement.tagName") == "BODY"
    # The source is credited (after the vehicles': this is the default map, which shows both layers), the
    # page asked its own server only, and of the weather for its three files. The vehicles' line stands
    # beside the weather's, each a line of its own in the bar
    assert page.locator("#credits").text_content() == f"{site.meta['credits']} {TRANSIT_CREDIT} {WEATHER_CREDIT}"
    assert "National Weather Service" in WEATHER_CREDIT and "Philadelphia International Airport" in WEATHER_CREDIT
    assert _asked(page) == sorted({*_map_files(), *WEATHER_FILES, *_vehicle_files()})
    assert [p for p in _asked(page) if "weather" in p] == ["/output/live/weather.json", "/viewer/weather.js"]
    assert page.locator("#transit-status").text_content() == _no_vehicles_line(site)
    assert _apart(_box(page, "#transit-status"), _box(page, "#weather-status")) and _within(_box(page, "#weather-status"), bar)
    assert _outside(page, site) == [] and page.seen.bad == [] and page.seen.failed == [] and page.seen.errors == []
    assert [c for c in page.seen.console if c[0] == "error"] == []
    # It falls: the streaks (the canvas's nearly opaque pixels, over the faint wash) are many, and a
    # third of a second later they are elsewhere
    first = page.evaluate(STREAKS)
    page.wait_for_timeout(350)
    second = page.evaluate(STREAKS)
    assert first[0] > 1000 and second[0] > 1000 and first[1] != second[1], (first, second)


@pytest.mark.parametrize("report,line,icon", [
    ({"kind": "snow", "intensity": "light", "text": "Light Snow", "temp_c": -1.7}, f"Light snow {AIRPORT_WORDS}", "snow"),
    ({"kind": "mix", "intensity": "heavy", "text": "Rain and Snow"}, f"Heavy rain and snow {AIRPORT_WORDS}", "snow"),
    ({"kind": "rain", "intensity": "heavy", "thunder": True, "text": "Thunderstorm"}, f"Heavy rain and thunder {AIRPORT_WORDS}", "storm"),
    ({"kind": None, "intensity": None, "text": "Mostly Cloudy"}, "", "cloud"),      # dry: a badge, and nothing falls
], ids=["snow", "mix", "storm", "dry"])
def test_each_kind_of_report_in_the_page(open_page, site, report, line, icon):
    page = _live(open_page, site.map, weather=_report(**report), **MOVING)
    page.wait_for_selector("#temp:not([hidden])")
    assert page.locator("#weather-status").text_content() == line
    assert page.locator("#temp").get_attribute("data-icon") == icon
    if line:
        page.wait_for_function(f"({PAINTED})() > 0.99")
    else:
        page.wait_for_timeout(400)
        assert page.evaluate(PAINTED) == 0 and page.locator("#weather-status").is_hidden()
    assert page.seen.errors == [] and page.seen.bad == []


def test_with_reduced_motion_the_weather_is_said_and_nothing_falls(open_page, site):
    page = _live(open_page, site.map, weather=_report())       # open_page asks for reduced motion
    page.wait_for_selector("#temp:not([hidden])")
    assert page.locator("#weather-status").text_content() == f"Rain {AIRPORT_WORDS}"
    page.wait_for_timeout(600)
    assert page.evaluate(PAINTED) == 0
    assert page.evaluate("document.querySelectorAll('.weather-layer').length") == 1


def test_on_a_narrow_screen_the_badge_sits_in_the_title_row(open_page, site):
    # F1 found it over the end of the bar at 390 px: the badge's own box, top right, where the bar is.
    # In a narrow window it is part of the bar's title row, after the title and the kind badge
    note = "test drawing 2: windows inside the frames; plain model, no style file"
    page = _live(open_page, site.map, weather=_report(), map_json={**site.meta, "stage": "render", "note": note}, **PHONE)
    page.wait_for_selector("#temp:not([hidden])")
    assert page.evaluate("[...document.querySelector('.bar .title').children].map((el) => el.id || el.tagName)") \
        == ["H1", "kind", "temp", "note"]
    # (the vehicles' line is in the bar too: this is the default map, which shows both layers)
    b = {sel: _box(page, sel) for sel in (".bar", "h1", "#kind", "#note", "#q", "#temp", "#weather-status", "#transit-status")}
    assert all(_within(b[sel], b[".bar"]) for sel in b if sel != ".bar"), b
    assert all(_apart(b["#temp"], b[sel]) for sel in ("h1", "#kind", "#note", "#q", "#weather-status", "#transit-status")), b
    assert _apart(b["#weather-status"], b["#transit-status"]), b
    assert b["#temp"]["y"] < b["h1"]["y"] + b["h1"]["height"] and b["#temp"]["x"] > b["#kind"]["x"], "on the title's line"
    assert b["#temp"]["x"] + b["#temp"]["width"] == pytest.approx(b[".bar"]["x"] + b[".bar"]["width"] - 9, abs=1.5), "at its right end"
    assert b["#note"]["y"] >= b["#temp"]["y"] + b["#temp"]["height"], "the note goes under the title's line, as without a badge"
    # no box of its own, two-thirds size, and the airport's letters still there, beside the number
    style = page.evaluate("(() => { const s = getComputedStyle(document.getElementById('temp'));"
                          " return [s.position, s.borderTopWidth, s.backgroundColor]; })()")
    assert style == ["static", "0px", "rgba(0, 0, 0, 0)"]
    where, number = _box(page, "#temp .temp-where"), _box(page, "#temp .temp-stack svg:first-child")
    assert page.locator("#temp .temp-where").is_visible() and where["x"] >= number["x"] + number["width"]
    assert b["#temp"]["height"] <= b["h1"]["height"] + 1, "the row grows no taller for it"
    assert b[".bar"]["y"] + b[".bar"]["height"] < 844 / 3 and page.evaluate("document.documentElement.scrollWidth") <= 390
    for sel in (".controls", ".credits"):
        assert _apart(b[".bar"], _box(page, sel))
    # Made wide, the window has room top right and the badge goes there; made narrow again, back into the bar
    page.set_viewport_size({"width": 1280, "height": 800})
    page.wait_for_function("document.getElementById('temp').parentElement === document.body")
    assert _apart(_box(page, "#temp"), _box(page, ".bar")) and _box(page, "#temp")["x"] > 1100
    page.set_viewport_size({"width": 900, "height": 700})         # under the width where the corner is free
    page.wait_for_function("document.getElementById('temp').parentElement.className === 'title'")
    assert _within(_box(page, "#temp"), _box(page, ".bar"))
    assert page.seen.errors == []


@pytest.mark.parametrize("width", [921, 1000, 1280])
def test_in_a_wide_window_the_badge_is_clear_of_the_bar(open_page, site, width):
    # The widest reading the badge can show (three digits or a minus), at the narrowest window that keeps
    # it top right: it does not touch the bar
    page = _live(open_page, site.map, weather=_report(temp_c=-30, kind=None, text="Clear"), viewport={"width": width, "height": 700})
    page.wait_for_selector("#temp:not([hidden])")
    assert page.locator("#temp").get_attribute("title").startswith("-22°F, clear, at Philadelphia International Airport")
    assert page.evaluate("document.getElementById('temp').parentElement.tagName") == "BODY"
    assert _apart(_box(page, "#temp"), _box(page, ".bar")), (width, _box(page, "#temp"), _box(page, ".bar"))


def test_a_missing_weather_file_draws_nothing_and_leaves_one_console_line_a_poll(open_page, site):
    # No report at all (the feed is not running): nothing falls, no badge, no words, nothing breaks. What
    # cannot be avoided is the browser's own line for a request that found nothing: one for each time the
    # file is asked for, which is at the start and every five minutes while the tab is shown
    page = _live(open_page, site.map, weather=404, clock=lambda clock: clock.install(), **MOVING)
    page.wait_for_function("document.querySelector('.weather-layer') !== null")
    page.wait_for_timeout(300)
    asked = lambda: [u for u in page.seen.requests if u.endswith("/output/live/weather.json")]   # noqa: E731
    errors = lambda: [text for kind, text in page.seen.console if kind == "error"]               # noqa: E731
    assert len(asked()) == 1 and page.seen.bad == [(404, f"{site.base}/output/live/weather.json")]
    assert errors() == ["Failed to load resource: the server responded with a status of 404 (Not Found)"]
    assert page.seen.errors == [] and page.seen.failed == []
    assert page.evaluate(PAINTED) == 0 and page.locator("#temp").is_hidden() and page.locator("#weather-status").text_content() == ""
    assert page.locator("#weather-status").is_hidden() and page.title() == f"Pixel Media: {site.meta['label']}"
    # five minutes on: asked once more
    page.clock.fast_forward(5 * 60 * 1000)
    page.wait_for_timeout(200)
    assert len(asked()) == 2 and len(errors()) == 2
    # a hidden tab does not ask (the line would be written every five minutes for as long as it is left open)
    page.evaluate("() => { Object.defineProperty(document, 'hidden', { configurable: true, get: () => true });"
                  " document.dispatchEvent(new Event('visibilitychange')); }")
    page.clock.fast_forward(30 * 60 * 1000)
    page.wait_for_timeout(200)
    assert len(asked()) == 2
    # shown again, it asks at once, and the report that has come in the meantime is shown
    page.live["weather"] = _report(kind="snow", intensity="light", text="Light Snow", temp_c=-1.7,
                                   observed=page.evaluate("Date.now() / 1000") - 600)
    page.evaluate("() => { Object.defineProperty(document, 'hidden', { configurable: true, get: () => false });"
                  " document.dispatchEvent(new Event('visibilitychange')); }")
    page.wait_for_selector("#temp:not([hidden])")
    assert len(asked()) == 3 and len(errors()) == 2
    assert page.locator("#weather-status").text_content() == f"Light snow {AIRPORT_WORDS}"


@pytest.mark.parametrize("answer", ["stale", "not a file", "not a report", "from the future"])
def test_a_stale_or_unreadable_weather_file_draws_nothing_and_says_nothing(open_page, site, answer):
    now = int(time.time())
    weather = {"stale": _report(observed=now - 2 * 3600 - 60), "not a file": "<html>not found</html>",
               "not a report": '["rain", "snow"]', "from the future": _report(observed=4102444800)}[answer]
    page = _live(open_page, site.map, weather=weather, **MOVING)
    page.wait_for_function("document.querySelector('.weather-layer') !== null")
    page.wait_for_timeout(500)
    if answer == "from the future":      # a clock that is behind does not hide the weather: only an old report is dropped
        assert page.locator("#weather-status").text_content() == f"Rain {AIRPORT_WORDS}"
    else:
        assert page.evaluate(PAINTED) == 0 and page.locator("#temp").is_hidden()
        assert page.locator("#weather-status").text_content() == ""
    assert page.seen.console == [] or [c for c in page.seen.console if c[0] == "error"] == []
    assert page.seen.errors == [] and page.seen.bad == []


def _as_another_host(page, site, host="map.invalid"):
    """Answer http://<host>/... on `page` from the site's files: a host name that is not this machine's.
    It is never looked up (the browser can resolve nothing but 127.0.0.1)."""
    kinds = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json",
             ".dzi": "application/xml", ".webp": "image/webp", ".png": "image/png"}

    def files(route):
        f = site.root / urllib.parse.unquote(urllib.parse.urlparse(route.request.url).path).lstrip("/")
        if f.is_file():
            route.fulfill(status=200, content_type=kinds.get(f.suffix, "application/octet-stream"), body=f.read_bytes())
        else:
            route.fulfill(status=404, content_type="text/plain", body="not found")

    page.route(f"http://{host}/**", files)
    return f"http://{host}/viewer/index.html"


def test_a_kind_of_weather_can_be_switched_on_by_hand_on_this_machine_only(open_page, site):
    # The parent's try-out switch, restored: ?weather=snow|rain|mix|storm, &intensity=light|heavy. The
    # report here is quiet, so whatever falls was switched on; the line says that it is no report
    tried = {"?weather=snow": "Snow, switched on for a try-out: not a weather report.",
             "?weather=rain&intensity=heavy": "Heavy rain, switched on for a try-out: not a weather report.",
             "?weather=mix&intensity=light": "Light rain and snow, switched on for a try-out: not a weather report.",
             "?weather=storm&intensity=sideways": "Rain and thunder, switched on for a try-out: not a weather report."}
    for query, line in tried.items():
        page = _live(open_page, site.map + query, wait="open", **MOVING)
        page.wait_for_function(f"({PAINTED})() > 0.99")
        assert page.locator("#weather-status").text_content() == line, query
        assert page.locator("#temp").is_hidden(), "the badge still shows the report, and the report has no temperature"
        # a kind switched on asks for nothing more than the default map asks for anyway: both layers' files
        assert _asked(page) == sorted({*_map_files(), *WEATHER_FILES, *_vehicle_files()}) and page.seen.errors == []
        assert page.seen.bad == [] and page.locator("#transit-status").text_content() == _no_vehicles_line(site)
    # the badge of a forced kind is the real report's
    page = _live(open_page, site.map + "?weather=snow", weather=_report(kind=None, text="Clear", temp_c=20), **MOVING)
    page.wait_for_selector("#temp:not([hidden])")
    assert page.locator("#temp").get_attribute("title").startswith("68°F, clear, at Philadelphia International Airport")
    assert page.locator("#weather-status").text_content() == tried["?weather=snow"]
    # a value that is no kind forces nothing: the report decides (here: nothing)
    for query in ("?weather=frogs", "?weather=", "?weather=SNOW", "?intensity=heavy"):
        page = _live(open_page, site.map + query, wait="open", **MOVING)
        page.wait_for_function("document.querySelector('.weather-layer') !== null")
        page.wait_for_timeout(300)
        assert page.evaluate(PAINTED) == 0 and page.locator("#weather-status").text_content() == "", query
    # Under any other host name the switch is not honoured: a link cannot make a visitor's map rain.
    # The layer is there and shows what the report says: here nothing, then rain
    page = open_page("about:blank", wait=False, **MOVING)
    other = _as_another_host(page, site)
    page.goto(other + "?weather=snow&intensity=heavy")
    _wait(page)
    page.wait_for_function("document.querySelector('.weather-layer') !== null")
    page.wait_for_timeout(400)
    assert page.evaluate("location.hostname") == "map.invalid"
    assert page.evaluate(PAINTED) == 0 and page.locator("#weather-status").text_content() == ""
    assert {urllib.parse.urlparse(u).netloc for u in page.seen.requests} == {"map.invalid"} and page.seen.errors == []
    assert "/output/live/weather.json" in _asked(page)
    # (the map there is the default one, with its vehicles' line, and nothing of it failed under that name)
    assert page.locator("#transit-status").text_content() == _no_vehicles_line(site) and page.seen.bad == []


def test_weather_off_asks_for_nothing_of_the_weather(open_page, site):
    weather = "[document.querySelectorAll('.weather-layer, #temp, #weather-status').length," \
              " document.querySelectorAll('link[rel=stylesheet]').length]"
    # On the default map, which shows vehicles: no weather code and no report. What is left of the layers
    # is the vehicles' (their style rules are the file the weather's are in), and the credits name no
    # weather source
    page = _live(open_page, site.map + "?weather=off", weather=_report(), **MOVING)
    page.wait_for_timeout(500)
    assert _asked(page) == sorted({*_map_files(), *_vehicle_files()})
    assert not [p for p in _asked(page, tiles=True) if "weather" in p]
    assert page.evaluate(weather) == [0, 2]
    assert page.locator("#credits").text_content() == f"{site.meta['credits']} {TRANSIT_CREDIT}"
    assert page.locator("#transit-status").text_content() == _no_vehicles_line(site)
    assert page.seen.errors == [] and page.seen.bad == [] and _outside(page, site) == []
    # On a cut that has no vehicle layer nothing of either layer is left: no code, no style rules, no
    # report; the page is the map as it was, and the credits are the map's own
    page = _live(open_page, f"{site.map}?v={UNNAMED}&weather=off", weather=_report(), **MOVING)
    page.wait_for_timeout(500)
    assert _asked(page) == sorted(_map_files(UNNAMED))
    assert page.evaluate(weather) == [0, 1]
    assert page.locator("#credits").text_content() == site.unnamed["credits"]
    assert page.seen.errors == [] and page.seen.bad == [] and _outside(page, site) == []


def test_the_badge_takes_sunrise_and_sunset_at_the_maps_own_place(open_page, site):
    # The sun sets on Media about half a minute after it sets on the airport. At a moment in between, a
    # clear report shows a sun over this map, and a moon over a map whose middle were the airport
    page = open_page(site.about, wait=False)
    at_media, at_airport = page.evaluate("""(noon) => import('./weather.js').then((w) => {
      const sunset = (lat, lon) => { let a = noon, b = noon + 8 * 3600;
        while (b - a > 0.5) { const m = (a + b) / 2; if (w.sunIsDown(m, lat, lon)) b = m; else a = m; } return b; };
      return [sunset(w.MEDIA.lat, w.MEDIA.lon), sunset(39.8721, -75.2411)]; })""", 1_795_021_200)   # noon on Nov. 18, 2026
    assert 25 < at_media - at_airport < 50
    between = (at_media + at_airport) / 2
    clear = {**RAIN, "kind": None, "intensity": None, "text": "Clear", "temp_c": 10, "fetched": int(between), "observed": int(between) - 600}
    fixed = lambda clock: clock.set_fixed_time(between)       # noqa: E731
    fit = site.meta["fit"]
    assert abs(fit["lon0"] - -75.3888) < 0.001 and abs(fit["lat0"] - 39.9208) < 0.001, "the middle of this map"
    page = _live(open_page, site.map, weather=clear, clock=fixed, wait="open")
    page.wait_for_selector("#temp:not([hidden])")
    assert page.locator("#temp").get_attribute("data-icon") == "sun"
    moved = {**site.meta, "fit": {**fit, "lon0": -75.2411, "lat0": 39.8721}}
    page = _live(open_page, site.map, weather=clear, map_json=moved, clock=fixed, wait="open")
    page.wait_for_selector("#temp:not([hidden])")
    assert page.locator("#temp").get_attribute("data-icon") == "moon"
    # half a minute later the sun is down over this map too
    later = lambda clock: clock.set_fixed_time(between + 60)  # noqa: E731
    page = _live(open_page, site.map, weather=clear, clock=later, wait="open")
    page.wait_for_selector("#temp:not([hidden])")
    assert page.locator("#temp").get_attribute("data-icon") == "moon"



# --- the live layers in the page: SEPTA's vehicles --------------------------------------------------
# D1, D2, D4, D5, D8, D9. Two cuts of the test site have made-up vehicle files (write_layers): the default
# version and the tests' second cut, CUT. Flat coloured boxes for sprites, three routes through the start
# view, and in each cut's own mask one masked building. What the layer does is tried on the second cut;
# that the default version shows its vehicles, with its own masks, is tried beside it
# (test_a_cut_with_its_files_shows_the_vehicles_and_asks_only_for_those_files).

HOSTILE = '<img src=x onerror="document.title=\'RAN\'">'
RED, BLUE, GREEN = ([*SPRITE[kind], 255] for kind in ("trolley", "bus", "rail"))
# The cuts of the test site that have vehicle files: the default version first, then the second cut
WITH_VEHICLES = list(dict.fromkeys([DEFAULT_VERSION, CUT]))


def _which(version):
    return "the default version" if version == DEFAULT_VERSION else "another named cut"


def _cut(site, query="", at=START, z=1, version=CUT):
    """The address of a cut that has vehicle files (the tests' second cut, or `version`), looking at map
    pixel `at`. The default version is asked for as a visitor asks for it: by no name at all."""
    asked = ([] if version == DEFAULT_VERSION else [f"v={version}"]) + [part for part in query.split("&") if part]
    return f"{site.map}{'?' + '&'.join(asked) if asked else ''}#x={at[0]}&y={at[1]}&z={z:.3f}"


def _on_screen(x, y, at=START, z=1, size=(1280, 800)):
    """Where map pixel (x, y) is on the screen of a page opened with _cut(at=at, z=z)."""
    return [size[0] / 2 + (x - at[0]) * z, size[1] / 2 + (y - at[1]) * z]


def _town():
    """A feed with one of everything: [records], and the ids that are on the map."""
    return [vehicle("tv", "D1", 101, START, late=-1, dest="Media"),                       # the trolley, mid-street
            vehicle("tv", "D1", 102, (3900, 2823), dest="Media"),                          # one behind the masked building
            vehicle("tv", "999", 77, (3300, 2600), heading=45, late=None, dest=HOSTILE),   # a route the files do not know
            vehicle("tv", "110", 55, OFF_GROUND, dest="Nowhere"),                          # in the feed's box, off drawn ground
            vehicle("rr", "Media/Wawa", 3723, (3400, 3000), late=2, dest="Wawa", cars=2),  # a train of two cars
            vehicle("rr", "Elsewhere", 9, (3600, 3000), dest="Elsewhere", cars=2)]         # a train of a line that is not here


@pytest.mark.parametrize("version", WITH_VEHICLES, ids=_which)
def test_a_cut_with_its_files_shows_the_vehicles_and_asks_only_for_those_files(open_page, site, version):
    # The default version, at the address a visitor is given (no ?v=), and the second cut that viewer.js
    # names: each shows the vehicles, behind the buildings of its own mask
    data = feed(*_town())
    page = _live(open_page, _cut(site, version=version), vehicles=data)
    assert ("?v=" in page.url) == (version != DEFAULT_VERSION) and page.title() == f"Pixel Media: {site.maps[version]['label']}"
    page.wait_for_function(f"({VEHICLES})().length === 5")
    got = {(v["id"], v["kind"]): (round(v["x"]), round(v["y"])) for v in page.evaluate(VEHICLES)}
    # each on its route's line at the reported point; the unknown route's bus where it was reported;
    # nothing of the bus off drawn ground or of the train whose line has no track here
    assert got[("101", "trolley")] == START and got[("102", "trolley")] == (3900, 2823) and got[("77", "bus")] == (3300, 2600)
    assert ("3723", "rail") in got and len(got) == 4, got       # the train's two cars share its id
    cars = sorted(v["x"] for v in page.evaluate(VEHICLES) if v["kind"] == "rail")
    assert len(cars) == 2 and 30 < cars[1] - cars[0] < 70 and cars[1] == pytest.approx(3400, abs=0.5)
    # what is drawn, pixel by pixel: the boxes of the test's sprite sheet, at the map's own scale
    assert page.evaluate(PIXEL, _on_screen(*START)) == RED
    assert page.evaluate(PIXEL, _on_screen(START[0] + 22, START[1] + 10)) == RED     # 48 x 24 px around its ground point
    assert page.evaluate(PIXEL, _on_screen(START[0] + 27, START[1]))[3] == 0
    assert page.evaluate(PIXEL, _on_screen(3300, 2600)) == BLUE and page.evaluate(PIXEL, _on_screen(3400, 3000)) == GREEN
    # ... and the trolley under the building is erased by the mask: it is behind it
    page.wait_for_function(f"({PIXEL})({json.dumps(_on_screen(3900, 2823))})[3] === 0")
    for dx, dy in ((0, 0), (-20, -8), (20, 8)):
        assert page.evaluate(PIXEL, _on_screen(3900 + dx, 2823 + dy))[3] == 0
    # The status line counts what is on the map (four: the hidden trolley is on it, the two others are not)
    assert page.locator("#transit-status").text_content() == f"Four SEPTA vehicles on the map; updated at {clock_text(data['fetched'])}"
    assert page.locator("#transit-status").get_attribute("aria-live") == "polite"
    assert page.locator("#credits").text_content() == f"{site.maps[version]['credits']} {TRANSIT_CREDIT} {WEATHER_CREDIT}"
    assert "SEPTA" in TRANSIT_CREDIT
    # Everything it asked for: the map's files, the two layers' code, the cut's vehicle files, and of the
    # routes the train's (read at the start) and those the feed names and the files know. Not the unknown
    # route's, not a tree mask, nothing of the parent's elevated line
    routes = f"/output/{DEFAULT_AREA}/transit/{GTFS}/routes"
    assert _asked(page) == sorted({*_map_files(version), *WEATHER_FILES, *_vehicle_files(version), f"{routes}/D1.json",
                                   f"{routes}/110.json"})
    # ... and the mask is this cut's own, index and tiles: nothing of another cut's was asked for
    masks = [p for p in _asked(page, tiles=True) if "/overlays/" in p]
    assert f"/output/{DEFAULT_AREA}/overlays/{version}/occlusion.json" in masks and len(masks) > 1
    assert all(re.fullmatch(rf"/output/{DEFAULT_AREA}/overlays/{re.escape(version)}/(occlusion\.json|occlusion_files/13/\d+_\d+\.png)", p)
               for p in masks), masks
    assert _outside(page, site) == [] and page.seen.bad == [] and page.seen.failed == [] and page.seen.errors == []
    assert [c for c in page.seen.console if c[0] == "error"] == []
    assert page.evaluate("[document.cookie, Object.keys(localStorage).length]") == ["", 0] and page.frames == [page.main_frame]


def test_a_click_on_a_vehicle_says_what_it_is_and_a_feeds_words_stay_text(open_page, site):
    page = _live(open_page, _cut(site), vehicles=feed(*_town()))
    page.wait_for_function(f"({VEHICLES})().length === 5")
    page.wait_for_function(f"({PIXEL})({json.dumps(_on_screen(3900, 2823))})[3] === 0")
    tip = page.locator(".transit-tip")
    assert tip.is_hidden()
    page.mouse.click(*_on_screen(*START))
    page.wait_for_selector(".transit-tip:not([hidden])")
    assert tip.text_content() == "Route D1 trolley to Media, 1 min. early"
    page.mouse.click(*_on_screen(3400, 3000))
    page.wait_for_function("document.querySelector('.transit-tip').textContent.includes('train')")
    assert tip.text_content() == "Media/Wawa Line train 3723 to Wawa, 2 min. late"
    # A destination is the feed's text. As markup it would make an element whose handler renames the tab
    page.mouse.click(*_on_screen(3300, 2600))
    page.wait_for_function("document.querySelector('.transit-tip').textContent.includes('999')")
    assert tip.text_content() == f"Route 999 bus to {HOSTILE}"
    assert page.evaluate("[document.querySelectorAll('.transit-tip *').length, document.images.length]") == [0, 0]
    assert page.title() == f"Pixel Media: {site.cut['label']}"
    # a vehicle behind a building cannot be clicked, and a click on bare street takes the words away
    page.mouse.click(*_on_screen(3900, 2823))
    page.wait_for_selector(".transit-tip", state="hidden")
    assert page.seen.errors == [] and page.seen.bad == []
    # A destination of one long word (a feed's text can be anything) breaks inside the tip, not out of it
    page.live["vehicles"] = feed(vehicle("tv", "999", 77, (3300, 2600), dest="W" * 120), fetched=int(time.time()) + 30)
    page.evaluate(READ_NOW)
    page.wait_for_function(f"({VEHICLES})().length === 1")
    page.mouse.click(*_on_screen(3300, 2600))
    page.wait_for_function("document.querySelector('.transit-tip').textContent.includes('WWWW')")
    assert page.evaluate("(() => { const t = document.querySelector('.transit-tip'); return [t.scrollWidth <= t.clientWidth, t.offsetWidth <= 260]; })()") \
        == [True, True]


@pytest.mark.parametrize("state", ["empty town", "one trolley", "stale", "missing", "not a feed", "made up", "made up and stopped"])
def test_the_status_line_in_each_state_of_the_feed(open_page, site, state):
    now = int(time.time())
    trolley = vehicle("tv", "D1", 101, START)
    answer, said = {
        # D9: a good file with nobody in it is the town as it often is, and reads as such
        "empty town": (feed(), f"No SEPTA vehicles on the map right now; updated at {clock_text(now)}"),
        "one trolley": (feed(trolley, vehicle("tv", "110", 55, OFF_GROUND)), f"One SEPTA vehicle on the map; updated at {clock_text(now)}"),
        "stale": (feed(trolley, age=600), f"SEPTA's live data hasn't updated since {clock_text(now - 600)}; vehicles may be out of date."),
        "missing": (404, "Live transit is unavailable right now."),
        # a file that is no feed (its time is no number) is not read as one: no "updated at Invalid Date"
        "not a feed": ('{"fetched": "just now", "vehicles": []}', "Live transit is unavailable right now."),
        "made up": (feed(trolley, made_up=True), f"Made-up vehicles for a try-out, not SEPTA's: one on the map; updated at {clock_text(now)}"),
        "made up and stopped": (feed(trolley, age=600, made_up=True),
                                f"Made-up vehicles for a try-out, not SEPTA's: the replay has not moved since {clock_text(now - 600)}"),
    }[state]
    page = _live(open_page, _cut(site), vehicles=answer)
    page.wait_for_function("!['', 'Loading live transit…'].includes(document.getElementById('transit-status').textContent)")
    line = page.locator("#transit-status").text_content()
    # the minute can turn between the test's clock and the feed's
    assert line in (said, said.replace(clock_text(now), clock_text(now + 60))), line
    drawn = len(page.evaluate(VEHICLES))
    assert drawn == (0 if state in ("empty town", "missing", "not a feed") else 1)
    if state.startswith("made up"):
        page.mouse.click(*_on_screen(*START))
        page.wait_for_selector(".transit-tip:not([hidden])")
        assert page.locator(".transit-tip").text_content() == "Route D1 trolley to Media, on time (made up for a try-out, not a real vehicle)"
    bad = [(404, f"{site.base}/output/live/vehicles.json")] if state == "missing" else []
    assert page.seen.bad == bad and page.seen.errors == []
    assert len([c for c in page.seen.console if c[0] == "error"]) == len(bad)


def _second_report(page, first_fetched, to):
    """The feed's next file comes in: the trolley is reported at map pixel `to`."""
    later = int(time.time()) + 15
    page.live["vehicles"] = {"fetched": first_fetched + 15, "vehicles": [vehicle("tv", "D1", 101, to, ts=later)]}
    page.evaluate(READ_NOW)
    page.wait_for_function(f"({VEHICLES})().some((v) => v.ts === {later})")
    return page.evaluate(VEHICLES)[0]["x"]


def test_a_vehicle_glides_to_its_next_report_and_stands_with_reduced_motion(open_page, site):
    first = feed(vehicle("tv", "D1", 101, START))
    # Motion allowed: from where it is drawn it moves along its route toward the new report, over the 15 s
    # until the next one. It has not arrived at once, and it is further a second later
    page = _live(open_page, _cut(site), vehicles=first, **MOVING)
    page.wait_for_function(f"({VEHICLES})().length === 1")
    x0 = _second_report(page, first["fetched"], (START[0] + 300, START[1]))
    assert START[0] <= x0 < START[0] + 60, x0
    page.wait_for_timeout(1000)
    x1 = page.evaluate(VEHICLES)[0]["x"]
    assert x0 + 10 < x1 < START[0] + 120 and page.evaluate(VEHICLES)[0]["y"] == pytest.approx(START[1], abs=0.5), (x0, x1)
    # Reduced motion: nothing glides. The vehicle stands where it was last reported, and on the next
    # report it is at the new place at once
    page = _live(open_page, _cut(site), vehicles=first)            # open_page asks for reduced motion
    page.wait_for_function(f"({VEHICLES})().length === 1")
    assert page.evaluate(VEHICLES)[0]["x"] == pytest.approx(START[0], abs=0.5)
    page.wait_for_timeout(300)
    assert page.evaluate(VEHICLES)[0]["x"] == pytest.approx(START[0], abs=0.5)
    assert _second_report(page, first["fetched"], (START[0] + 300, START[1])) == pytest.approx(START[0] + 300, abs=0.5)
    assert page.seen.errors == []


def test_vehicles_are_drawn_from_the_whole_map_view_of_a_desktop_window(open_page, site):
    # D5. The parent drew nothing below 0.12 screen px a map px. This map is 8,192 px wide: the whole of it
    # in a window 1,024 px wide is 0.125, and one or two vehicles should be found there. The number is 0.1
    assert re.search(r"^const MIN_SCALE = 0\.1;$", (VIEWER / "transit.js").read_text(), re.M)
    data = feed(vehicle("tv", "D1", 101, START))
    small = (640, 480)      # a window in which the map can be zoomed out past the number
    for z, drawn, size in ((0.5, 1, (1280, 800)), (0.157, 1, (1280, 800)), (0.105, 1, small), (0.095, 0, small)):
        page = _live(open_page, _cut(site, z=z), vehicles=data, viewport={"width": size[0], "height": size[1]})
        page.wait_for_function("document.getElementById('transit-status').textContent.startsWith('One SEPTA vehicle')")
        page.wait_for_timeout(250)
        assert page.evaluate(vs.VIEW)["z"] == pytest.approx(z, abs=0.0005)
        assert len(page.evaluate(VEHICLES)) == drawn, z
        assert page.evaluate("document.querySelector('.transit-layer').dataset.drawn") == str(drawn)
        if drawn:   # a mark of the trolley's colour at its place, however small
            at = _on_screen(*START, z=z, size=size)
            page.wait_for_function(f"({PIXEL})({json.dumps(at)})[3] > 0")
            r, g, b, _ = page.evaluate(PIXEL, at)
            assert r > 150 and g < 110 and b < 110, (z, r, g, b)
    # the opening view (the page's bare address: no link, and no version, so the default one) is 0.5: the
    # trolley on the main street is there, in the middle of the window
    page = _live(open_page, site.map, vehicles=data)
    page.wait_for_function(f"({VEHICLES})().length === 1")
    view = page.evaluate(vs.VIEW)
    assert view["z"] == pytest.approx(0.5) and abs(view["x"] - START[0]) < 2 and abs(view["y"] - START[1]) < 2
    assert page.evaluate(PIXEL, [640, 400])[:3] == RED[:3]


def test_live_off_and_the_offline_copy_ask_for_nothing_of_the_layers(open_page, site):
    data, rain = feed(*_town()), _report()
    quiet = "[document.querySelectorAll('.transit-layer, .weather-layer, .transit-tip, #temp, #transit-status, #weather-status').length," \
            " document.querySelectorAll('link[rel=stylesheet]').length]"
    # ?live=off: the vehicles' code and files are not asked for; the weather is
    page = _live(open_page, _cut(site, "&live=off"), vehicles=data, weather=rain)
    page.wait_for_selector("#temp:not([hidden])")
    assert _asked(page) == sorted([*_map_files(CUT), *WEATHER_FILES])
    assert not [p for p in _asked(page, tiles=True) if "/occlusion_files/" in p or "/transit/" in p]
    assert page.locator("#credits").text_content() == f"{site.cut['credits']} {WEATHER_CREDIT}"
    assert page.locator("#transit-status").count() == 0 and page.locator(".transit-layer").count() == 0
    # ?weather=off: the other way round
    page = _live(open_page, _cut(site, "&weather=off"), vehicles=data, weather=rain)
    page.wait_for_function(f"({VEHICLES})().length === 5")
    assert not [p for p in _asked(page) if "weather" in p] and "/viewer/transit.js" in _asked(page)
    assert page.locator("#credits").text_content() == f"{site.cut['credits']} {TRANSIT_CREDIT}"
    # both off: the map as it was before there were layers
    page = _live(open_page, _cut(site, "&live=off&weather=off"), vehicles=data, weather=rain)
    page.wait_for_timeout(500)
    assert _asked(page) == sorted(_map_files(CUT)) and page.evaluate(quiet) == [0, 1]
    assert page.locator("#credits").text_content() == site.cut["credits"]
    # The offline copy loads neither, whatever its address says
    for query in ("", "&weather=snow", "&live=on"):
        page = _live(open_page, _cut(site, query), vehicles=data, weather=rain, offline=True, wait="open")
        page.wait_for_timeout(700)
        assert page.evaluate("document.documentElement.dataset.offline") == "1"
        assert _asked(page) == sorted(_map_files(CUT)) and page.evaluate(quiet) == [0, 1], query
        assert page.locator("#credits").text_content() == site.cut["credits"]
        assert page.seen.errors == [] and page.seen.bad == [] and _outside(page, site) == []


def test_a_cut_without_vehicle_files_and_another_areas_map_ask_for_none(open_page, site):
    # D4: the page cannot ask whether a cut has the files (a request for a missing file is a failed
    # request), so it shows vehicles only for the cuts viewer.js names. The site's cut UNNAMED is not one.
    # It is the default version's map under another name; a feed lies ready, and the vehicle files of two
    # other cuts are one folder away. Its page shows the map as it was before there was a vehicle layer:
    # it asks for nothing of the vehicles, nothing failed, and nothing is said
    data = feed(*_town())
    mask = lambda version: f"/output/{DEFAULT_AREA}/overlays/{version}/occlusion.json"    # noqa: E731
    page = _live(open_page, f"{site.map}?v={UNNAMED}", vehicles=data)
    page.wait_for_function("document.querySelector('.weather-layer') !== null")
    page.wait_for_timeout(400)
    assert page.title() == f"Pixel Media: {site.unnamed['label']}" and page.locator("#kind").inner_text().lower() == "test pattern"
    assert _asked(page) == sorted([*_map_files(UNNAMED), *WEATHER_FILES])
    assert not [p for p in _asked(page, tiles=True) if "/overlays/" in p or "/transit" in p or p.endswith("vehicles.json")]
    assert page.locator("#transit-status").count() == 0 and page.locator(".transit-layer").count() == 0
    assert page.locator("#status").text_content() == "" and page.locator(".bar .status:not(:empty)").count() == 0
    assert page.locator("#credits").text_content() == f"{site.unnamed['credits']} {WEATHER_CREDIT}"
    assert page.seen.bad == [] and page.seen.failed == [] and page.seen.errors == []
    assert [c for c in page.seen.console if c[0] == "error"] == []
    # The cut is known by the name its own map.json gives (D8), not by the address. Under the default
    # address, a map.json that names the second cut gets that cut's masks, and not the default version's;
    # under the address of the cut that is not named, a map.json that names the default version gets the
    # default version's
    page = _live(open_page, site.map, vehicles=data, map_json={**site.meta, "version": CUT})
    page.wait_for_function(f"({VEHICLES})().length === 5")
    assert [p for p in _asked(page) if "/overlays/" in p] == [mask(CUT)] and page.seen.bad == []
    page = _live(open_page, f"{site.map}?v={UNNAMED}", vehicles=data, map_json={**site.unnamed, "version": DEFAULT_VERSION})
    page.wait_for_function(f"({VEHICLES})().length === 5")
    assert [p for p in _asked(page) if "/overlays/" in p] == [mask(DEFAULT_VERSION)] and page.seen.bad == []
    # ... and a map.json that names no cut gets none, under the default address too, whatever every object
    # answers to and however near the name is to one that is named
    nameless = ["constructor", "__proto__", "toString", "hasOwnProperty", UNNAMED, 7, None,
                *(v for cut in WITH_VEHICLES for v in (f"{cut} ", cut.upper(), [cut]))]
    nameless = [v for v in nameless if not (isinstance(v, str) and v in TRANSIT_CUTS)]    # (a name that has no small letters)
    assert len(nameless) >= 7 + 2 * len(WITH_VEHICLES)
    for version in nameless:
        page = _live(open_page, site.map, vehicles=data, map_json={**site.meta, "version": version}, wait="open")
        page.wait_for_function("document.querySelector('.weather-layer') !== null")
        page.wait_for_timeout(300)
        assert _asked(page) == sorted([*_map_files(), *WEATHER_FILES]), version
        assert page.locator("#transit-status").count() == 0, version
        assert page.seen.errors == [] and page.seen.bad == []
    # Both layers are this town's. The same cut under another area's name shows neither: no vehicles (its
    # folder has none) and no weather of an airport that is not that area's
    page = _live(open_page, f"{site.map}?area=elsewhere&v={CUT}", vehicles=data, weather=_report())
    page.wait_for_timeout(400)
    assert _asked(page) == sorted(_map_files(CUT, "elsewhere"))
    assert page.locator("#credits").text_content() == site.cut["credits"] and page.seen.bad == [] and page.seen.errors == []


def test_the_test_sites_drawn_ground_is_medias_frames():
    # routes.json "city" as the build writes it (D1): the outline of the 28 cells that have a frame
    ring = drawn_ground()
    from shapely.geometry import Point, Polygon

    ground = Polygon(list(zip(ring[0::2], ring[1::2])))
    assert ground.area == 28 * vs.CELL ** 2 and len(ring) == 32
    for col in range(vs.COLS):
        for row in range(vs.ROWS):
            inside = ground.contains(Point((col + 0.5) * vs.CELL, (row + 0.5) * vs.CELL))
            assert inside == ((col + vs.COL0, row + vs.ROW0) in vs.MEDIA_FRAMES), (col, row)
    assert ground.contains(Point(*START)) and not ground.contains(Point(*OFF_GROUND))
    # ... and the pixels the tests name are where the projection puts them
    assert vs.true_px(*lonlat_of(*START)) == pytest.approx(START, abs=0.2)
    assert tuple(round(float(v)) for v in vs.true_px(-75.39104, 39.91815)) == START


def test_a_train_coming_in_shows_only_the_cars_on_drawn_ground(open_page, site):
    # D1, car by car. Below map y 4096 the fifth column of frames has none. A train coming up that column
    # is drawn from the edge of drawn ground on: its last cars not yet, and none over the bare background.
    # (The build cuts the shapes at that edge; a route file that reaches past it must not undo the rule.)
    track = {"route": "MED", "shapes": [{"id": "in", "pts": [4600, 4500, 4600, 3500], "tunnels": []}]}
    for lead_y, shown in ((4060, 1), (4000, 3), (3900, 4), (4150, 0)):
        report = feed(vehicle("rr", "Media/Wawa", 3723, (4600, lead_y), cars=4))
        page = _live(open_page, "about:blank", vehicles=report, wait=False)
        page.route("**/routes/MED.json", lambda route: route.fulfill(status=200, content_type="application/json", body=json.dumps(track)))
        page.goto(_cut(site, at=(4600, 4060)))
        vs.wait_for_map(page)
        page.wait_for_function("document.getElementById('transit-status').textContent.includes('on the map')")
        page.wait_for_function(f"({VEHICLES})().length === {shown}")
        said = page.locator("#transit-status").text_content()
        assert said.startswith("One SEPTA vehicle on the map;" if shown else "No SEPTA vehicles on the map right now;"), (lead_y, said)
        ys = sorted(v["y"] for v in page.evaluate(VEHICLES))
        assert all(y < 4096 for y in ys) and (not ys or ys[0] == pytest.approx(lead_y, abs=0.5)), (lead_y, ys)
        # 16 m from car to car (15 m and a gap of 1 m), which is 38.6 px up this column of the map
        assert all(b - a == pytest.approx(38.6, abs=0.3) for a, b in zip(ys, ys[1:])), ys
        assert page.seen.errors == [] and page.seen.bad == []


# The cuts this machine has built vehicle files for, if it has: the real tiles, routes, sprites and masks
_MEDIA = REPO_ROOT / "output" / DEFAULT_AREA


def _built(cut):
    """Has this machine built the cut `cut` and its vehicle files (scripts 16 and 35 to 37)? A fresh clone
    has no output/ at all, and has built none."""
    return all((_MEDIA / p).exists() for p in (f"tiles/{cut}/map.json", f"overlays/{cut}/occlusion.json",
                                               f"transit/{GTFS}/routes/D1.json", "transit/sprites.json", "transit/sprites.png"))


@pytest.mark.parametrize("cut", [pytest.param(c, id=_which(c), marks=pytest.mark.skipif(
    not _built(c), reason=f"the vehicle files of {c} have not been built on this machine (scripts 35 to 37)")) for c in WITH_VEHICLES])
def test_the_built_cut_shows_a_trolley_on_its_built_route(browser, tmp_path, cut):
    # The files scripts 35, 36 and 37 made, in the real page: a trolley reported at a point of the built D1
    # line is drawn there, as the built sprite, and the page asks its own server only, with nothing failed.
    # The feed's file is made up here, in the test's own folder: output/live of the project is not touched.
    # Tried on the default version, the map a site is given, at the address a visitor is given (no ?v=),
    # and on the tests' second cut by its name
    shapes = json.loads((_MEDIA / "transit" / GTFS / "routes" / "D1.json").read_text())["shapes"]
    pts = max(shapes, key=lambda sh: len(sh["pts"]))["pts"]
    mid = len(pts) // 4 * 2
    at = ((pts[mid - 2] + pts[mid]) / 2, (pts[mid - 1] + pts[mid + 1]) / 2)      # halfway along one of its segments
    vs.link_viewer(tmp_path)
    (tmp_path / "output" / "live").mkdir(parents=True)
    (tmp_path / "output" / DEFAULT_AREA).symlink_to(_MEDIA, target_is_directory=True)
    (tmp_path / "output" / "live" / "weather.json").write_text(json.dumps(QUIET))
    report = feed(vehicle("tv", "D1", 101, at, late=3, dest="Media"), vehicle("tv", "D1", 102, OFF_GROUND))
    (tmp_path / "output" / "live" / "vehicles.json").write_text(json.dumps(report))
    with vs.serve(tmp_path) as base:
        host = urllib.parse.urlparse(base).netloc
        ctx = browser.new_context(viewport={"width": 1280, "height": 800}, reduced_motion="reduce")
        requests, bad, errors = [], [], []
        ctx.on("request", lambda r: requests.append(r.url))
        ctx.on("response", lambda r: bad.append((r.status, r.url)) if r.status >= 400 else None)
        page = ctx.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        named = "" if cut == DEFAULT_VERSION else f"?v={cut}"
        page.goto(f"{base}/viewer/index.html{named}#x={round(at[0])}&y={round(at[1])}&z=1.000")
        vs.wait_for_map(page)
        # the map shown is this cut's own, found at the first asking (no other version was tried in its place)
        assert page.title() == f"Pixel Media: {json.loads((_MEDIA / 'tiles' / cut / 'map.json').read_text())['label']}"
        assert [urllib.parse.urlparse(u).path for u in requests if u.split("?")[0].endswith("/map.json")] \
            == [f"/output/{DEFAULT_AREA}/tiles/{cut}/map.json"]
        page.wait_for_function(f"({VEHICLES})().length === 1")
        v, = page.evaluate(VEHICLES)
        assert (v["id"], v["kind"]) == ("101", "trolley") and abs(v["x"] - at[0]) < 1.5 and abs(v["y"] - at[1]) < 1.5, (v, at)
        assert page.locator("#transit-status").text_content().startswith("One SEPTA vehicle on the map; updated at ")
        # drawn: opaque pixels of the built sprite around its ground point (it may stand partly behind a building)
        page.wait_for_timeout(500)
        painted = page.evaluate("""([x, y]) => { const c = document.querySelector('.transit-layer');
          const d = c.getContext('2d').getImageData(x - 40, y - 40, 80, 80).data; let n = 0;
          for (let i = 3; i < d.length; i += 4) if (d[i] > 200) n++; return n; }""", [round(v["sx"]), round(v["sy"])])
        assert painted > 150, painted
        paths = {urllib.parse.urlparse(u).path for u in requests}
        layer = sorted(p for p in paths if "/transit/" in p or "/overlays/" in p and "occlusion_files" not in p)
        assert layer == sorted([f"/output/{DEFAULT_AREA}/transit/{GTFS}/routes.json", f"/output/{DEFAULT_AREA}/transit/sprites.json",
                                f"/output/{DEFAULT_AREA}/transit/sprites.png", f"/output/{DEFAULT_AREA}/overlays/{cut}/occlusion.json",
                                f"/output/{DEFAULT_AREA}/transit/{GTFS}/routes/D1.json",
                                *(f"/output/{DEFAULT_AREA}/transit/{GTFS}/routes/{rid}.json"
                                  for rid in json.loads((_MEDIA / "transit" / GTFS / "routes.json").read_text())["rail_lines"].values())])
        assert all(urllib.parse.urlparse(u).netloc == host for u in requests) and bad == [] and errors == []
        ctx.close()



# --- geocode.js on its own ------------------------------------------------------------------

def test_search_text_gets_the_town_only_when_it_names_no_state_or_zip(open_page, site):
    page = open_page(site.about, wait=False)
    cases = {
        "201 w front st": "201 w front st, Media, PA",
        "  201   W Front St , ": "201 W Front St, Media, PA",
        "201 W Front St, Media": "201 W Front St, Media, PA",
        "201 w front st media": "201 w front st media, PA",
        "201 W Front St, Media, PA": "201 W Front St, Media, PA",
        "201 w front st media pa": "201 w front st media pa",
        "201 W Front St, Media, Pennsylvania": "201 W Front St, Media, Pennsylvania",
        "201 W Front St 19063": "201 W Front St 19063",
        "201 W Front St, Media, PA 19063-1234": "201 W Front St, Media, PA 19063-1234",
        "1 Main St, Wilmington, DE": "1 Main St, Wilmington, DE",
        "12 Nowhere Ct": "12 Nowhere Ct, Media, PA",          # a court, not Connecticut
        "State St & Jackson St": "State St & Jackson St, Media, PA",
        "": "", "   ": "", ",": "",
        "x" * 300: "x" * 120 + ", Media, PA",
    }
    got = page.evaluate("(qs) => import('./geocode.js').then((g) => qs.map((q) => g.withTown(q)))", list(cases))
    assert dict(zip(cases, got)) == cases
    labels = {"201 W FRONT ST, MEDIA, PA, 19063": "201 W Front St, Media, PA, 19063",
              "W STATE ST & S JACKSON ST, MEDIA, PA, 19063": "W State St & S Jackson St, Media, PA, 19063",
              "100 NE 4TH ST, SOMEWHERE, DE, 19801": "100 NE 4th St, Somewhere, DE, 19801",
              "201 West Front Street, Media, PA, 19063": "201 West Front Street, Media, PA, 19063",
              "A\u0000B\n C": "A B C"}
    got = page.evaluate("(ls) => import('./geocode.js').then((g) => ls.map((l) => g.tidyLabel(l))"
                        ".concat([g.tidyLabel(null), g.tidyLabel('x'.repeat(500)).length]))", list(labels))
    assert got == list(labels.values()) + ["", 120]
    # The recorded answers, read as the page reads them
    parsed = page.evaluate("(a) => import('./geocode.js').then((g) => a.map((x) => g.parseCensus(x)))",
                           [vs.census_answer(k) for k in ("201 w front st, Media, PA", "99999 W Front St, Media, PA", "201 W Front St")])
    assert parsed[0] == [{"lon": -75.391329446778, "lat": 39.91920995027, "label": "201 W Front St, Media, PA, 19063", "approximate": True}]
    assert parsed[1] == []
    assert [p["label"] for p in parsed[2]] == ["201 N W Front St, Vivian, LA, 71082", "201 S West Front St, Rutherford, TN, 38369"]


def test_county_locator_code_reads_its_recorded_answer(open_page, site):
    # The second provider is off (GEOCODER above) and was never called while
    # this was written; its code is exercised against one saved answer only
    page = open_page(site.about, wait=False)
    sent = []

    def locator(route):
        sent.append((route.request.url, route.request.all_headers()))
        route.fulfill(status=200, content_type="application/json", headers={"access-control-allow-origin": "*"},
                      body=json.dumps(vs.RECORDED["delco"]["answers"]["201 W Front St, Media, PA 19063"]))

    page.route(vs.DELCO, locator)
    got = page.evaluate("(b) => import('./geocode.js').then((g) => g.geocode('201 W Front St', {provider: 'delco', bounds: b}))", vs.BOUNDS)
    assert got == {"lon": -75.391758042255, "lat": 39.919505463654, "label": "201 West Front Street, Media, PA, 19063",
                   "approximate": False}
    (url, headers), = sent
    q = {k: v[0] for k, v in urllib.parse.parse_qs(urllib.parse.urlparse(url).query).items()}
    assert url.startswith("https://gis.delcopa.gov/arcgis/rest/services/Locator/delcolocator/GeocodeServer/findAddressCandidates?")
    assert q["SingleLine"] == "201 W Front St, Media, PA" and q["outSR"] == "4326" and q["f"] == "json"
    assert json.loads(q["searchExtent"]) == {"xmin": vs.BOUNDS[0], "ymin": vs.BOUNDS[1], "xmax": vs.BOUNDS[2], "ymax": vs.BOUNDS[3],
                                             "spatialReference": {"wkid": 4326}}
    assert "referer" not in headers and "cookie" not in headers
    assert page.seen.census == []  # and the default provider was not asked


# --- the map the tile builder made, where there is one -------------------------------------

_TILES = REPO_ROOT / "output" / DEFAULT_AREA / "tiles"
BUILT = sorted(_TILES.glob("*/map.json")) if _TILES.is_dir() else []


@pytest.mark.skipif(not BUILT, reason="no map has been built under output/media/tiles/ on this machine")
@pytest.mark.parametrize("path", BUILT, ids=lambda p: p.parent.name)
def test_built_map_has_what_the_viewer_reads(path):
    meta = json.loads(path.read_text())
    assert re.fullmatch(r"[A-Za-z0-9._-]+\.dzi", meta.get("layers", {}).get("illustration") or meta["dzi"])
    assert (path.parent / (meta.get("layers", {}).get("illustration") or meta["dzi"])).exists()
    assert isinstance(meta["label"], str) and meta["label"] and re.fullmatch(r"#[0-9a-f]{6}", meta["background"])
    fit = meta["fit"]
    assert len(fit["cx"]) == len(fit["cy"]) == 10 and len(fit["bounds_wgs84"]) == 4 and fit["max_error_px"] < 0.5
    # The fit against the projection itself, at the courthouse and the corners of the config's box
    ox, oy = meta["lattice_origin_px"]
    w, s, e, n = load_config("media_borough")["bbox_wgs84"]
    for lon, lat in [COURTHOUSE, (w, s), (e, n), (w, n), (e, s)]:
        u, v = (lon - fit["lon0"]) / fit["su"], (lat - fit["lat0"]) / fit["sv"]
        t = [1, u, v, u * u, u * v, v * v, u**3, u * u * v, u * v * v, v**3]
        x, y = sum(c * k for c, k in zip(fit["cx"], t)), sum(c * k for c, k in zip(fit["cy"], t))
        tx, ty = vs.true_px(lon, lat, (ox, oy))
        assert abs(x - tx) < 0.5 and abs(y - ty) < 0.5
    cx, cy = vs.true_px(*COURTHOUSE, (ox, oy))
    assert 0 < cx < meta["width"] and 0 < cy < meta["height"]
    # Credits: the data's, and the line for the project the code comes from
    assert "Pixel Philly" in meta["credits"] and "Stephen Stirling" in meta["credits"]
    assert "Philadelphia" not in meta["credits"]
    if "data_credits" in meta:
        assert all(isinstance(c, str) and c for c in meta["data_credits"])
    # The outline: rings of numbers, with the courthouse inside
    if "boundary" in meta:
        rings = meta["boundary"]["rings"]
        assert rings and all(len(r) >= 6 and len(r) % 2 == 0 for r in rings)
        from shapely.geometry import Point, Polygon
        assert any(Polygon(list(zip(r[0::2], r[1::2]))).contains(Point(float(cx), float(cy))) for r in rings)
    if meta.get("preview"):
        assert meta.get("stage") in {"render", "synthetic"} and meta.get("description")


@pytest.mark.skipif(not BUILT, reason="no map has been built under output/media/tiles/ on this machine")
def test_built_map_opens_and_a_search_lands_on_its_pixel(browser, tmp_path):
    # The real tile builder's output in the real page: tiles load, and the
    # courthouse's recorded answer is pinned where the projection puts it
    path = BUILT[-1]
    meta = json.loads(path.read_text())
    vs.link_viewer(tmp_path)
    (tmp_path / "output" / "live").mkdir(parents=True)
    (tmp_path / "output" / DEFAULT_AREA).symlink_to(REPO_ROOT / "output" / DEFAULT_AREA, target_is_directory=True)
    # The two live files, made up in the test's own folder as a site answers them (a quiet report, a feed with
    # nobody in it): the page's layers start as they do for a visitor. output/live of the project is not touched
    (tmp_path / "output" / "live" / "weather.json").write_text(json.dumps(QUIET))
    write_quiet_feed(tmp_path)
    with vs.serve(tmp_path) as base:
        host = urllib.parse.urlparse(base).netloc
        ctx = browser.new_context(viewport={"width": 1280, "height": 800}, reduced_motion="reduce")
        requests, bad, said, errors = [], [], [], []
        ctx.on("request", lambda r: requests.append(r.url))
        ctx.on("response", lambda r: bad.append((r.status, r.url)) if r.status >= 400 else None)
        vs.answer_census(ctx)
        page = ctx.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: said.append(m.text) if m.type == "error" else None)
        page.goto(f"{base}/viewer/index.html?v={meta['version']}")
        _wait(page)       # the map is open, and the vehicle layer, where this cut's page shows one, has had its first answer
        assert page.title() == f"Pixel Media: {meta['label']}"
        assert all(urllib.parse.urlparse(u).netloc == host for u in requests)
        assert sum(urllib.parse.urlparse(u).path.endswith(".webp") for u in requests) > 10
        page.fill("#q", "201 w front st")
        page.click("#search button")
        page.wait_for_selector(".pin", state="attached")
        tx, ty = (float(v) for v in vs.true_px(COURTHOUSE_ANSWER["coordinates"]["x"], COURTHOUSE_ANSWER["coordinates"]["y"],
                                               tuple(meta["lattice_origin_px"])))
        page.wait_for_function(f"Math.abs(({vs.VIEW})().x - {tx}) < 1")
        pin = page.evaluate(vs.PIN)
        assert abs(pin["x"] - tx) < 0.5 and abs(pin["y"] - ty) < 0.5 and abs(pin["under"][0] - tx) < 0.75
        assert errors == []
        # The page was whole while it did that: nothing it asked for failed, and it wrote no error into the
        # console. (A cut viewer.js names whose vehicle files this machine has not built cannot be whole: its
        # page says that live transit is unavailable, and test_live_layers_load_only_behind_their_gates and
        # test_the_built_cut_shows_a_trolley_on_its_built_route say what is missing)
        if meta["version"] not in TRANSIT_CUTS or _built(meta["version"]):
            assert bad == [] and said == [], "the built map's page was in a failed state while the search was tried"
        ctx.close()


@needs_boundary
def test_tile_builders_test_pattern_in_the_page(browser, tmp_path):
    # End to end with the real tile builder, as it is run by hand: its test
    # pattern on Media's real frame lattice, cut into a temporary folder, then
    # the page from a loopback server. With no v1 and no r1 there, the page
    # falls back to the test pattern and says what it is; it pans, asks no host
    # but its own until a search is submitted, and the search's pin lands on
    # the pixel the projection gives.
    made = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "16_build_tiles.py"), "--stage", "synthetic",
                           "--version", "v0-synthetic", "--root", str(tmp_path)], capture_output=True, text=True, cwd=REPO_ROOT)
    assert made.returncode == 0, made.stdout + made.stderr
    meta = json.loads((tmp_path / "output" / DEFAULT_AREA / "tiles" / "v0-synthetic" / "map.json").read_text())
    assert (meta["width"], meta["height"], tuple(meta["lattice_origin_px"])) == (vs.WIDTH, vs.HEIGHT, vs.ORIGIN)
    vs.link_viewer(tmp_path)
    with vs.serve(tmp_path) as base:
        host = urllib.parse.urlparse(base).netloc
        ctx = browser.new_context(viewport={"width": 1280, "height": 800}, reduced_motion="reduce")
        requests, errors, asked = [], [], []
        ctx.on("request", lambda r: requests.append(r.url))
        vs.answer_census(ctx, seen=asked)
        page = ctx.new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"{base}/viewer/")
        vs.wait_for_map(page)
        assert page.title() == f"Pixel Media: {meta['label']}" and "test pattern" in meta["label"]
        assert page.locator("#kind").inner_text().lower() == "test pattern" and page.locator("#status").inner_text() == ""
        assert page.locator("#credits").text_content() == f"{meta['credits']} {WEATHER_CREDIT}"
        tried = [urllib.parse.urlparse(u).path.split("/tiles/")[1] for u in requests if u.split("?")[0].endswith("map.json")]
        assert tried == ["v1/map.json", "r1/map.json", "v0-synthetic/map.json"]
        # The opening view is State Street, on this map's own pixels
        start = page.evaluate(vs.VIEW)
        sx, sy = vs.true_px(-75.39104, 39.91815, tuple(meta["lattice_origin_px"]))
        assert abs(start["x"] - sx) < 1 and abs(start["y"] - sy) < 1
        page.mouse.move(640, 500)
        page.mouse.down()
        page.mouse.move(540, 450, steps=5)
        page.mouse.up()
        page.wait_for_function(f"({vs.VIEW})().x > {start['x'] + 150}")
        vs.wait_for_map(page)
        assert all(urllib.parse.urlparse(u).netloc == host for u in requests) and not asked
        assert sum(urllib.parse.urlparse(u).path.endswith(".webp") for u in requests) > 20
        assert all(urllib.parse.urlparse(u).query == f"b={meta['build_id']}" for u in requests if "/map_files/" in u)

        page.fill("#q", "201 w front st")
        page.click("#search button")
        page.wait_for_selector(".pin", state="attached")
        tx, ty = (float(v) for v in vs.true_px(COURTHOUSE_ANSWER["coordinates"]["x"], COURTHOUSE_ANSWER["coordinates"]["y"],
                                               tuple(meta["lattice_origin_px"])))
        page.wait_for_function(f"Math.abs(({vs.VIEW})().x - {tx}) < 1")
        pin = page.evaluate(vs.PIN)
        assert abs(pin["x"] - tx) < 0.5 and abs(pin["y"] - ty) < 0.5 and abs(pin["under"][0] - tx) < 0.75
        assert len(asked) == 1 and [u for u in requests if urllib.parse.urlparse(u).netloc != host] == [asked[0]["url"]]
        # 214 map px (63 m) from the builder's own mark for the courthouse: the geocoder's error, not the page's
        cx, cy = vs.true_px(*COURTHOUSE, tuple(meta["lattice_origin_px"]))
        assert 200 < float(np.hypot(pin["x"] - cx, pin["y"] - cy)) < 230

        # The real borough line: a place just west of it is inside the fit's box and outside the map
        page.unroute(vs.CENSUS)
        vs.answer_census(page, vs.matches((*vs.WEST_OF_OUTLINE, "1 WEST OF TOWN RD, MEDIA, PA, 19063")))
        assert _search(page, "1 West of Town Rd") == "1 West Of Town Rd, Media, PA, 19063 is outside this map."
        assert errors == []
        ctx.close()

