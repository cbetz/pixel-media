"""Crisp pixels at exactly 1:1: the map, the vehicles' sprites and their building mask.

The page draws its pixel art crisp at 1:1 and closer, and smooths it when zoomed out so that the shrunken
picture does not shimmer (viewer/viewer.js updateSmoothing for the map; viewer/transit.js frame for the
sprites and the mask). Each decides it by comparing a zoom with 1, and a zoom that is meant to be exactly 1
does not come back as 1 from the library's arithmetic:

- the map's zoom reads 0.9999999999999999 at a link's z=1.000 in every window whose width w makes
  (w / W) * (1 / (w / W)) fall below 1 in floating point (W: the map's width; the test map is 8,192 px wide,
  as the published one is): 233 of the widths 320 to 2,560, among them 412, 428 and 834;
- the vehicle layer's scale, worked out from two screen positions, reads 0.9999999999999996 to
  1.0000000000000004, by the window's width and by where the view is; and at the opening view's 0.5 it reads
  0.5000000000000002 in other windows (393 px among them), where the mask level's own size is 0.5.

Compared bare ("z < 1"), the map was smoothed at exactly 1:1 in those windows, and on a screen with more than
one device px per px the pixel art was drawn blurred until the visitor zoomed (found by the check of the page
before it was published, Nov. 26, 2026). The rule is "clearly below 1" now: ZOOM_SLACK, in both files. The
lowest zoom at which vehicles are drawn (0.1) is compared the same way: a link's z=0.100 reads a hair short
of it in some views, and showed no vehicle there.

One more way to a blurred map closer than 1:1 was found when that mend was reviewed, and is held here too.
Where the library draws on its 2D canvas and does not take the device for an iPhone or iPad (a touch device
that names itself a Mac, as an iPad's browser does; any browser without WebGL), it drew through a second
canvas above zoom 1.1, whose smoothing the page's rule did not reach: it kept what the rule said when that
canvas was made, or when the window last changed size. One step from a zoom below 1 to one above 1.1, or a
tablet turned while zoomed out, and the map was blurred at every zoom above 1.1 from then on. The page
switches that canvas off (viewer.js smoothTileEdgesMinZoom): its own rule is all that decides the smoothing.

What is held here is what a visitor sees, not a flag:
- the map: a screenshot in device px against the tiles' own pixels (the frames the test map is cut from).
  A device px is a BLEND when it shows none of the nine map px around the one under it. Drawn crisp, no px
  is one; smoothed, every edge of the picture is made of them (2 to 4 % of this test pattern's px, which is
  mostly flat; a fifth of the drawn map's);
- the vehicles: the layer's own pixels around a trolley whose sprite is a checkerboard of two colours. Drawn
  crisp, every px is one of the two; smoothed, most are mixtures. Where the trolley goes behind a building
  the mask cuts it with a hard edge when crisp, and leaves half-transparent px along the cut when smoothed.

Every case that stands for the fault also reads the zoom back in the page, as the page's own rule reads it,
and holds that it is NOT exactly what was asked: were the library's arithmetic to change, the case would say
that it no longer tries the fault, instead of passing for nothing.

The viewer under test is the one of the checkout the package is installed from (tests/viewer_site.py). In a
copy of the repository, PYTHONPATH=<the copy>/src makes it the copy's.

One case needs WebGL in the tests' browser, the 412 px phone's link at 1:1, which is there to try the
library's WebGL drawer: in a browser without WebGL it is skipped and says so. Everything else is drawn by
whichever drawer the library takes, and holds for it.

    PM_AREA=media_borough .venv/bin/python -m pytest tests/test_viewer_crisp.py -q
"""

import io
import json
import re
import urllib.parse
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import test_viewer as tv
import viewer_site as vs
from test_viewer import browser, open_page, site  # noqa: F401  (the fixtures: a test site and its pages)

# --- the windows ----------------------------------------------------------------------------------
# A phone or a tablet has more than one device px per px, and names itself. The library draws with WebGL,
# and with the 2D canvas on a touch device that calls itself an iPhone, an iPad or a Mac: both are tried.
# Of the latter it takes only one that says iPhone or iPad for such a device. On one that says Mac (an
# iPad's browser does by default) it drew in a third way, through a second canvas: tried further down
# (TABLET_AS_MAC).
ANDROID = "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Mobile Safari/537.36"
IPHONE = ("Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) "
          "Version/18.0 Mobile/15E148 Safari/604.1")
IPAD = ("Mozilla/5.0 (iPad; CPU OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) "
        "Version/18.0 Mobile/15E148 Safari/604.1")
IPAD_AS_MAC = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15"


def _device(width, height, per_px, name):
    return {"viewport": {"width": width, "height": height}, "device_scale_factor": per_px, "is_mobile": True,
            "has_touch": True, "user_agent": name}


# name: (the window, the library's drawer there, whether the map's zoom reads short of 1 at a link's z=1.000)
WINDOWS = {
    "412 x 915": (_device(412, 915, 3, ANDROID), "webgl", True),
    "428 x 926": (_device(428, 926, 3, IPHONE), "canvas", True),
    "834 x 1194": (_device(834, 1194, 2, IPAD), "canvas", True),
    "390 x 844": (_device(390, 844, 3, IPHONE), "canvas", False),     # exactly 1 here: crisp before and after
}
PHONE_412 = WINDOWS["412 x 915"][0]
TABLET_AS_MAC = _device(820, 1180, 2, IPAD_AS_MAC)

# In the page: the two numbers the page's rules compare, worked out as the page works them out (viewer.js
# updateSmoothing; transit.js frame), as text so that not one digit is lost on the way here
READ = """() => { const v = OpenSeadragon.getViewer(document.getElementById('map')), it = v.world.getItemAt(0);
  const p0 = it.imageToViewerElementCoordinates(new OpenSeadragon.Point(0, 0));
  const p1 = it.imageToViewerElementCoordinates(new OpenSeadragon.Point(1000, 0));
  return { drawer: v.drawer.getType(), z: String(it.viewportToImageZoom(v.viewport.getZoom(true))),
           scale: String((p1.x - p0.x) / 1000) }; }"""
# ... how the library draws there: its drawer, and whether it takes the device for an iPhone or iPad
DRAWS = """() => { const v = OpenSeadragon.getViewer(document.getElementById('map'));
  return { drawer: v.drawer.getType(), as_an_iphone: v.world.getItemAt(0).iOSDevice }; }"""
HAS_WEBGL = "() => { const c = document.createElement('canvas'); return !!(c.getContext('webgl2') || c.getContext('webgl')); }"
FRAMES = "() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))"
# The page's panels lie over the map, and so do the two layers and a search's pin: out of the picture
MAP_ONLY = ".bar, .controls, .credits, #temp, .transit-layer, .weather-layer, .transit-tip, .pin { visibility: hidden !important; }"

TILE = 512         # the tile builder's tile size, map px (tests/viewer_site.py write_map cuts the same)
CRISP = 0.0        # share of device px that are blends: none at all
SMOOTHED = 0.01    # ... and at least this many where the picture is smoothed (measured: 0.022 to 0.038)


def _link(site, x, y, z):
    return f"{site.map}#x={x}&y={y}&z={z:.3f}"


def _paste(page, x, y, z):
    """A link pasted into the tab that already shows the map: the page goes there (at once with reduced
    motion; where motion is allowed, this waits until the glide has arrived)."""
    page.evaluate("(h) => { location.hash = h; }", f"#x={x}&y={y}&z={z:.3f}")
    page.wait_for_function(f"(() => {{ const v = ({vs.VIEW})(); return Math.abs(v.x - {x}) < 0.01 && Math.abs(v.z - {z}) < 1e-9; }})()")
    _settle(page)


def _settle(page):
    """Until the tiles of the view are loaded and drawn."""
    page.evaluate(FRAMES)
    vs.wait_for_map(page)
    page.evaluate(FRAMES)


# --- the measure: blends in a screenshot ----------------------------------------------------------

@cache
def _frame(col, row):
    if (col, row) in vs.MEDIA_FRAMES:
        return np.asarray(vs._cell_image(col, row))
    return np.full((vs.CELL, vs.CELL, 3), vs.BACKGROUND, np.uint8)


def map_px(x0, y0, x1, y1):
    """The tiles' own pixels: map px [x0, x1) x [y0, y1) of the test map, from the frames it is cut from."""
    out = np.empty((y1 - y0, x1 - x0, 3), np.uint8)
    for cy in range(y0 // vs.CELL, (y1 - 1) // vs.CELL + 1):
        for cx in range(x0 // vs.CELL, (x1 - 1) // vs.CELL + 1):
            ax0, ay0, ax1, ay1 = max(x0, cx * vs.CELL), max(y0, cy * vs.CELL), min(x1, (cx + 1) * vs.CELL), min(y1, (cy + 1) * vs.CELL)
            out[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] = _frame(cx + vs.COL0, cy + vs.ROW0)[
                ay0 - cy * vs.CELL:ay1 - cy * vs.CELL, ax0 - cx * vs.CELL:ax1 - cx * vs.CELL]
    return out


def _across_a_seam(start, n, per_map_px):
    """Of `n` device px in a line that starts at map px `start`: which ones lie across a seam of the
    full-size tiles (every 512 map px), their middle on one tile and their edge on the next."""
    across = np.zeros(n, bool)
    for seam in range(int(np.ceil(start / TILE)), int((start + n / per_map_px) // TILE) + 1):
        at = (seam * TILE - start) * per_map_px
        if 0 <= at < n and abs(at - round(at)) > 1e-6:
            across[int(at)] = True
    return across


def blends(page, z):
    """The share of the window's device px that are blends: px that show none of the nine map px around the
    map px under them (each channel within 2 levels: a screen's colour handling may move a value by one).
    `z`: the zoom the view was asked for; where the view is, the page says itself.

    Not counted: a row or column of device px that lies across a seam between two tiles. A window 915 px
    high at 3 device px per px puts the view half a device px off, and a seam with it; the library's WebGL
    drawer then mixes the two tiles in that one row of 2,745, smoothed or not. The test map's tiles are cut
    without overlap, so the two differ there (the published map's, cut with 1 px of overlap, do not)."""
    view, size = page.evaluate(vs.VIEW), page.viewport_size
    shot = np.asarray(Image.open(io.BytesIO(page.screenshot())).convert("RGB")).astype(np.int16)
    per_px = shot.shape[1] / size["width"]
    assert per_px > 1, "the screenshot is not in device px"
    left, top = view["x"] - size["width"] / (2 * z), view["y"] - size["height"] / (2 * z)
    mx = np.floor(left + (np.arange(shot.shape[1]) + 0.5) / (z * per_px)).astype(int)
    my = np.floor(top + (np.arange(shot.shape[0]) + 0.5) / (z * per_px)).astype(int)
    x0, y0 = mx.min() - 1, my.min() - 1
    own = map_px(x0, y0, mx.max() + 2, my.max() + 2).astype(np.int16)
    shown = np.zeros(shot.shape[:2], bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            shown |= (np.abs(shot - own[np.ix_(my - y0 + dy, mx - x0 + dx)]) <= 2).all(axis=2)
    counted = ~(_across_a_seam(top, shot.shape[0], z * per_px)[:, None] | _across_a_seam(left, shot.shape[1], z * per_px)[None, :])
    return float((~shown & counted).sum() / counted.sum())


def crisp(page, z):
    """blends() of the page once its picture has come to rest: the lowest of up to five looks. (A tile may
    still be drawn from the level below for a moment after the last one has loaded.)"""
    share = blends(page, z)
    for _ in range(4):
        if share == CRISP:
            break
        page.wait_for_timeout(250)
        share = blends(page, z)
    return share


# --- the map ----------------------------------------------------------------------------------------

def test_the_viewer_under_test_is_the_one_beside_these_tests():
    # The pages are served from the checkout the package is installed from. Run from a copy of the
    # repository without PYTHONPATH=<the copy>/src, these tests would try another checkout's JavaScript
    # and say nothing of it
    assert tv.VIEWER == Path(__file__).resolve().parents[1] / "viewer", \
        f"the viewer under test is {tv.VIEWER}, not the one beside this file: set PYTHONPATH to this checkout's src/"


def test_both_files_hold_the_same_slack():
    # One rule, written in the two files that draw (transit.js is fetched only where vehicles are shown, and
    # brings in nothing of viewer.js): the number is the same in both, and each comparison uses it
    slack = {name: re.findall(r"^const ZOOM_SLACK = (\S+);$", (tv.VIEWER / name).read_text(), re.M) for name in ("viewer.js", "transit.js")}
    assert slack == {"viewer.js": ["1e-6"], "transit.js": ["1e-6"]}, slack
    assert "setImageSmoothingEnabled(z < 1 - ZOOM_SLACK)" in (tv.VIEWER / "viewer.js").read_text()
    layer = (tv.VIEWER / "transit.js").read_text()
    assert re.findall(r"imageSmoothingEnabled = ([^;]+);", layer) == ["scale < 1 - ZOOM_SLACK", "scale * 2 ** drop < 1 - ZOOM_SLACK"]
    assert "Math.floor(Math.log2(1 / scale) + ZOOM_SLACK)" in layer
    assert "if (scale < MIN_SCALE - ZOOM_SLACK) {" in layer


@pytest.mark.parametrize("name", list(WINDOWS))
def test_a_link_at_one_to_one_shows_the_tiles_own_pixels(open_page, site, name):
    window, drawer, short = WINDOWS[name]
    page = open_page(_link(site, *tv.START, 1), **window)
    page.add_style_tag(content=MAP_ONLY)
    _settle(page)
    read = page.evaluate(READ)
    if drawer == "webgl" and read["drawer"] != "webgl" and not page.evaluate(HAS_WEBGL):
        pytest.skip("this browser has no WebGL: the library's WebGL drawer, which this window is here to try, cannot be tried")
    assert read["drawer"] == drawer, f"this window was to try the library's {drawer} drawer"
    # The case stands for the fault: what was asked for is 1, and what the page's rule reads is a hair short
    # of it in the three windows of the finding (and exactly 1 in the fourth, which was crisp all along)
    assert read["z"] == ("0.9999999999999999" if short else "1"), read
    share = crisp(page, 1)
    assert share == CRISP, f"{share:.2%} of the device px are blends: the map is smoothed at exactly 1:1"
    assert page.seen.errors == []


def test_zoomed_out_is_still_smoothed_and_one_to_one_and_closer_are_crisp(open_page, site):
    # The other half of the rule, in one tab of the 412 px phone, by links pasted one after another: a zoom
    # clearly below 1 is smoothed (0.75; 0.99, which a slack of a hundredth would take for 1; and 0.999, the
    # nearest zoom below 1 that a link the page writes can hold), and the picture is crisp again each time
    # the next link is 1:1 or closer
    x, y = tv.START
    page = open_page(_link(site, x, y, 0.75), **PHONE_412)
    page.add_style_tag(content=MAP_ONLY)
    _settle(page)
    assert page.evaluate(READ)["z"] == "0.75"
    seen = [(0.75, blends(page, 0.75))]
    for z in (1, 0.99, 2, 0.999, 1):
        x += 1                           # one px on: the address must change for the page to hear of it
        _paste(page, x, y, z)
        seen.append((z, crisp(page, z) if z >= 1 else blends(page, z)))
    for z, share in seen:
        assert (share == CRISP) if z >= 1 else (share > SMOOTHED), \
            f"z={z}: {share:.2%} of the device px are blends, in turn {[(a, round(b, 4)) for a, b in seen]}"
    assert page.seen.errors == []


def test_a_search_arrives_at_one_to_one_and_the_picture_there_is_crisp(open_page, site):
    # A search goes to 1:1 through the same call as a link. Motion is allowed here, so the map glides from
    # the opening view (0.5, smoothed) up to 1 and the rule is read on the way and at the end. The geocoder
    # is answered from its recording (open_page): nothing leaves this machine
    page = open_page(**PHONE_412, reduced_motion="no-preference")
    assert page.evaluate(vs.VIEW)["z"] == pytest.approx(0.5)
    assert tv._search(page, "201 w front st").startswith("201 W Front St, Media, PA, 19063")
    page.wait_for_function("location.hash.endsWith('&z=1.000')")       # written when the glide has ended
    page.add_style_tag(content=MAP_ONLY)
    _settle(page)
    lon, lat = tv.COURTHOUSE_ANSWER["coordinates"]["x"], tv.COURTHOUSE_ANSWER["coordinates"]["y"]
    view = page.evaluate(vs.VIEW)
    assert view == pytest.approx({"x": float(vs.true_px(lon, lat)[0]), "y": float(vs.true_px(lon, lat)[1]), "z": 1}, abs=0.01)
    assert page.evaluate(READ)["z"] == "0.9999999999999999"
    share = crisp(page, 1)
    assert share == CRISP, f"{share:.2%} of the device px are blends: a search's 1:1 is smoothed"
    # Out with the page's own button and in again: smoothed at 0.625, and crisp once more when the glide
    # has come back up to 1:1 (the buttons are under MAP_ONLY by now: clicked as the page's script would)
    for button, written, z in (("zoom-out", "0.625", 0.625), ("zoom-in", "1.000", 1)):
        page.evaluate("(id) => document.getElementById(id).click()", button)
        page.wait_for_function(f"location.hash.endsWith('&z={written}')")
        _settle(page)
        share = crisp(page, z) if z == 1 else blends(page, z)
        assert (share == CRISP) if z == 1 else (share > SMOOTHED), f"after {button}, z={z}: {share:.2%} of the device px are blends"
    assert float(page.evaluate(READ)["z"]) != 1, "back at 1:1 the zoom was to read a hair off 1 again"
    assert [u for u in page.seen.requests if urllib.parse.urlparse(u).netloc != site.host] == [c["url"] for c in page.seen.census]
    assert len(page.seen.census) == 1 and page.seen.errors == []


# --- the library's second canvas --------------------------------------------------------------------

def _on_the_plain_canvas(page, x, y, z):
    """The case stands for the fault: the library draws on its 2D canvas here and does not take the device
    for an iPhone or iPad, and more than one tile is in view. Those are its own conditions for drawing
    through its second canvas above zoom 1.1."""
    draws = page.evaluate(DRAWS)
    assert draws == {"drawer": "canvas", "as_an_iphone": False}, \
        f"this window was to try the library's 2D canvas on a device it does not take for an iPhone: {draws}"
    size = page.viewport_size
    across = (x - size["width"] / (2 * z)) // TILE != (x + size["width"] / (2 * z)) // TILE
    down = (y - size["height"] / (2 * z)) // TILE != (y + size["height"] / (2 * z)) // TILE
    assert across or down, f"at z={z} this view was to show more than one tile"


def test_one_step_from_zoomed_out_to_closer_than_one_to_one_is_crisp_on_a_tablet_named_a_mac(open_page, site):
    # Reduced motion, so each pasted link is ONE step. From a zoom below 1 (smoothed) straight to one above
    # 1.1, the library made its second canvas in the frame it drew before the page's rule was read again,
    # with the smoothing of the zoom left behind, and kept it. Each step closer than 1:1 starts below 1 here:
    # to 2 (as it was found); to 1.28, where the second press of the zoom-in button ends from the opening
    # view (0.5, 0.8, 1.28), 2.56 device px per map px; and to 4, the closest the page zooms
    x, y = tv.START
    page = open_page(_link(site, x, y, 0.75), **TABLET_AS_MAC)
    page.add_style_tag(content=MAP_ONLY)
    _settle(page)
    seen = [(0.75, blends(page, 0.75))]
    for z in (2, 0.75, 1.28, 0.99, 4):
        x += 1
        _paste(page, x, y, z)
        if z > 1:
            _on_the_plain_canvas(page, x, y, z)
        seen.append((z, crisp(page, z) if z >= 1 else blends(page, z)))
    for z, share in seen:
        assert (share == CRISP) if z >= 1 else (share > SMOOTHED), \
            f"z={z}: {share:.2%} of the device px are blends, in turn {[(a, round(b, 4)) for a, b in seen]}"
    assert page.seen.errors == []


def test_a_tablet_turned_while_zoomed_out_is_crisp_when_zoomed_in_again(open_page, site):
    # The other way to the same blur, and this one with motion allowed (every zoom here is a glide). The
    # library gave its second canvas, once it had one, the page's smoothing anew whenever the window changed
    # size. So: closer than 1:1 (the canvas is made, crisp), out again, the tablet turned on its side while
    # zoomed out, and in again: blurred above 1.1 from then on
    x, y = tv.START
    page = open_page(_link(site, x, y, 2), **TABLET_AS_MAC, reduced_motion="no-preference")
    page.add_style_tag(content=MAP_ONLY)
    _settle(page)
    _on_the_plain_canvas(page, x, y, 2)
    # not smoothed before the turn. (Through the second canvas one row and one column of device px, along
    # its edges, were blends even then: a thousandth of the picture, where a smoothed one has twenty times that.)
    assert crisp(page, 2) < SMOOTHED / 5
    _paste(page, x + 1, y, 0.75)
    size = page.viewport_size
    page.set_viewport_size({"width": size["height"], "height": size["width"]})
    page.wait_for_function(f"innerWidth === {size['height']}")
    _settle(page)
    # a turn keeps the zoom (the window's diagonal is what the library keeps the picture's size by)
    assert page.evaluate(vs.VIEW) == pytest.approx({"x": x + 1, "y": y, "z": 0.75}, abs=0.01)
    assert blends(page, 0.75) > SMOOTHED
    _paste(page, x + 2, y, 2)
    _on_the_plain_canvas(page, x + 2, y, 2)
    share = crisp(page, 2)
    assert share == CRISP, f"{share:.2%} of the device px are blends: zoomed in again after the turn, the map is smoothed"
    assert page.seen.errors == []


# --- the vehicles and their mask --------------------------------------------------------------------

# The test site's sprites are flat boxes, and a flat box looks the same smoothed or not. These are the
# same boxes (48 x 24 px, the ground point in the middle) as a checkerboard of 1 px squares
CHECKS = {kind: (colour, (250, 240, 200)) for kind, colour in tv.SPRITE.items()}
RED_OR_CREAM = [list(c) for c in CHECKS["trolley"]]
STREET = tv.START[1]                    # the trolley's street, map px y
BUILDING = tv.MASKED[0]                 # the masked building's west wall, map px x: the street runs under it


@cache
def _checkered_sheet():
    sheet = np.zeros((24, 48 * len(CHECKS), 3), np.uint8)
    odd = (np.add.outer(np.arange(24), np.arange(48)) % 2).astype(bool)
    for i, (first, second) in enumerate(CHECKS.values()):
        sheet[:, 48 * i:48 * (i + 1)] = np.where(odd[..., None], second, first)
    png = io.BytesIO()
    Image.fromarray(sheet).convert("RGBA").save(png, "PNG")
    return png.getvalue()


def _with_trolleys(open_page, url, at, shown=True, **window):
    """The page at `url` with a trolley standing at each map px x of `at` on its street, drawn from the
    checkered sheet. Both files are answered here: no feed is asked. shown=False: the feed has been read,
    and whether the layer draws the trolleys is for the test to say."""
    data = tv.feed(*(tv.vehicle("tv", "D1", 100 + i, (x, STREET)) for i, x in enumerate(at)))
    page = open_page("about:blank", wait=False, **window)
    page.route("**/transit/sprites.png", lambda route: route.fulfill(status=200, content_type="image/png", body=_checkered_sheet()))
    page.route("**/output/live/vehicles.json", lambda route: route.fulfill(status=200, content_type="application/json", body=json.dumps(data)))
    page.goto(url)
    tv._wait(page)
    if shown:
        page.wait_for_function(f"({tv.VEHICLES})().length === {len(at)}")
    return page


def _boxes(page, at, z):
    """Where each trolley's sprite is on screen: {x: [x0, y0, x1, y1]}, with 2 px around it."""
    found = {round(v["x"]): v for v in page.evaluate(tv.VEHICLES)}
    assert sorted(found) == sorted(at), found
    return {x: [v["sx"] - 24 * z - 2, v["sy"] - 12 * z - 2, v["sx"] + 24 * z + 2, v["sy"] + 12 * z + 2] for x, v in found.items()}


# In the page: the vehicle layer's own pixels in a box of screen px. pure: opaque and exactly one of the
# colours given; mixed: opaque and another colour; soft: neither clear nor opaque
DRAWN = """([box, colours]) => { const c = document.querySelector('.transit-layer'), k = window.devicePixelRatio || 1;
  const x = Math.floor(box[0] * k), y = Math.floor(box[1] * k);
  const d = c.getContext('2d').getImageData(x, y, Math.ceil(box[2] * k) - x, Math.ceil(box[3] * k) - y).data;
  const n = { pure: 0, mixed: 0, soft: 0 };
  for (let i = 0; i < d.length; i += 4) {
    if (d[i + 3] === 0) continue;
    if (d[i + 3] < 255) n.soft++;
    else if (colours.some(([r, g, b]) => d[i] === r && d[i + 1] === g && d[i + 2] === b)) n.pure++;
    else n.mixed++;
  }
  return n; }"""


def _cut_by_the_building(page, box, z):
    """Until the mask's tile is there: the east half of the trolley at the building's wall is erased."""
    east = [(box[0] + box[2]) / 2 + 12 * z, (box[1] + box[3]) / 2]
    page.wait_for_function(f"({tv.PIXEL})({json.dumps(east)})[3] === 0")
    page.evaluate(FRAMES)


# name: (the window, where the view is, where the trolleys stand, what the layer's scale reads at z=1.000)
STREETS = {
    # the layer's scale reads short of 1 where the view's two ends fall in different powers of two of screen
    # px: for the 412 px window west of map px 3254, for the 834 px one west of 3465
    "412 x 915, a trolley in the open": (PHONE_412, 3200, (3200,), "0.9999999999999998"),
    "834 x 1194, one in the open and one under the building": (WINDOWS["834 x 1194"][0], 3440, (3500, BUILDING), "0.9999999999999998"),
    # exactly 1: crisp before and after, and smoothed by a rule that took 1 itself for zoomed out
    "390 x 844, exactly 1": (WINDOWS["390 x 844"][0], 3760, (3700, BUILDING), "1"),
}


@pytest.mark.parametrize("name", list(STREETS))
def test_at_one_to_one_a_trolley_is_drawn_crisp_and_cut_hard_by_a_building(open_page, site, name):
    window, x, at, reads = STREETS[name]
    page = _with_trolleys(open_page, _link(site, x, STREET, 1), at, **window)
    assert page.evaluate(READ)["scale"] == reads, "this view was to try a scale that reads so"
    boxes = _boxes(page, at, 1)
    per_px = window["device_scale_factor"]
    whole = 48 * 24 * per_px ** 2
    # In the open: the whole sprite, every device px one of its two colours
    drawn = page.evaluate(DRAWN, [boxes[at[0]], RED_OR_CREAM])
    assert drawn == {"pure": whole, "mixed": 0, "soft": 0}, f"the trolley's sprite is smoothed at 1:1: {drawn} of {whole} px"
    if BUILDING in at:
        # Under the building: its west half is left, cut along the wall with a hard edge
        _cut_by_the_building(page, boxes[BUILDING], 1)
        cut = page.evaluate(DRAWN, [boxes[BUILDING], RED_OR_CREAM])
        assert cut["soft"] == 0 and cut["mixed"] == 0, f"the mask is smoothed at 1:1: {cut}"
        assert 0.45 * whole < cut["pure"] < 0.55 * whole, cut
        # ... and a zoom clearly below 1 smooths both, as before (0.99: a slack of a hundredth would not)
        _paste(page, x + 1, STREET, 0.99)
        page.evaluate(FRAMES)
        boxes = _boxes(page, at, 0.99)
        drawn, cut = (page.evaluate(DRAWN, [boxes[a], RED_OR_CREAM]) for a in at)
        assert drawn["mixed"] > 0.5 * whole and cut["soft"] > 0, f"at 0.99 the sprite or the mask is no longer smoothed: {drawn}, {cut}"
    assert page.seen.errors == [] and page.seen.bad == []


# name: (the window, the view's map px x, what the layer's scale reads at a link's z=0.500)
AT_HALF_SIZE = {
    # a hair above 0.5: taken bare, the level above was asked for and shrunk (smoothed)
    "393 x 852, a hair above": (_device(393, 852, 3, IPHONE), 3760, "0.5000000000000002"),
    # a hair below 0.5 (this window with the view at map px 3,412 to 3,472): the right level, but taken
    # bare it counted as shrunk and was smoothed
    "428 x 926, a hair below": (WINDOWS["428 x 926"][0], 3442, "0.4999999999999999"),
}


def _mask_levels_asked(page):
    return {urllib.parse.urlparse(u).path.split("/")[-2] for u in page.seen.requests if "/occlusion_files/" in u}


@pytest.mark.parametrize("name", list(AT_HALF_SIZE))
def test_at_the_opening_zoom_the_mask_is_its_own_level_with_hard_edges(open_page, site, name):
    # The opening view is 0.5, and the mask has a level of exactly that size: that level is asked for and
    # erases pixel for pixel, with a hard cut along the building's wall, whichever side of 0.5 the layer's
    # scale reads in the window
    window, x, reads = AT_HALF_SIZE[name]
    page = _with_trolleys(open_page, _link(site, x, STREET, 0.5), (BUILDING,), **window)
    assert page.evaluate(READ)["scale"] == reads, "this view was to try a scale that reads so"
    box = _boxes(page, (BUILDING,), 0.5)[BUILDING]
    _cut_by_the_building(page, box, 0.5)
    levels = _mask_levels_asked(page)
    assert levels == {str(max(tv.MASK_LEVELS) - 1)}, f"the mask was asked for at level {levels}"
    cut = page.evaluate(DRAWN, [box, RED_OR_CREAM])
    whole = 24 * 12 * window["device_scale_factor"] ** 2
    assert cut["soft"] == 0 and 0.4 * whole < cut["pure"] + cut["mixed"] < 0.6 * whole, cut
    # the sprite itself is at half size, and smoothed as before
    assert cut["mixed"] > 0.2 * whole, cut
    assert page.seen.errors == [] and page.seen.bad == []


def test_between_two_of_its_sizes_the_mask_is_the_larger_level_shrunk(open_page, site):
    # 0.6 lies between the half-size level (0.5) and the full-size one (1): the full-size one is asked for
    # and shrunk, smoothed, as before. (A rule that took the nearest level, or took a level's own size with
    # a slack of tenths, would ask for the half-size one here and enlarge it.)
    window = _device(393, 852, 3, IPHONE)
    page = _with_trolleys(open_page, _link(site, 3760, STREET, 0.6), (BUILDING,), **window)
    assert float(page.evaluate(READ)["scale"]) == pytest.approx(0.6, abs=1e-12)
    box = _boxes(page, (BUILDING,), 0.6)[BUILDING]
    _cut_by_the_building(page, box, 0.6)
    levels = _mask_levels_asked(page)
    assert levels == {str(max(tv.MASK_LEVELS))}, f"the mask was asked for at level {levels}"
    cut = page.evaluate(DRAWN, [box, RED_OR_CREAM])
    assert cut["soft"] > 0, f"shrunk, the mask's cut is no longer smoothed: {cut}"
    assert page.seen.errors == [] and page.seen.bad == []


# --- the lowest zoom at which vehicles are drawn ----------------------------------------------------

# In the page: how many vehicles the layer says it drew, once that is `n`, or what it says after 120 frames
# of waiting for it (the layer counts anew every frame, and a frame may come before the feed was read)
DRAWS_SO_MANY = """(n) => new Promise((done) => { let left = 120; const look = () => {
  const drew = document.querySelector('.transit-layer').dataset.drawn;
  if (drew === String(n) || --left === 0) done(drew); else requestAnimationFrame(look); }; look(); })"""


def test_a_link_at_the_lowest_zoom_that_shows_vehicles_shows_them_in_every_view(open_page, site):
    # Below 0.1 screen px a map px no vehicle is drawn (transit.js MIN_SCALE; tests/test_viewer.py holds the
    # number and both sides of it, 0.105 and 0.095). At a link's z=0.100 itself the layer's scale reads a
    # hair short of 0.1 in some views and 0.1 or a hair over in others: in a window 730 px wide, short of it
    # with the view at map px 1,800. Taken bare, the trolley in view there was not drawn
    window = {"viewport": {"width": 730, "height": 900}, "device_scale_factor": 2}
    page = _with_trolleys(open_page, _link(site, 1800, STREET, 0.1), (tv.START[0],), shown=False, **window)
    assert page.evaluate(READ)["scale"] == "0.09999999999999998", "this view was to try a scale that reads so"
    assert page.evaluate(DRAWS_SO_MANY, 1) == "1", "a link's z=0.100 shows no vehicle in this view"
    trolley = page.evaluate(tv.VEHICLES)[0]
    page.wait_for_function(f"({tv.PIXEL})({json.dumps([trolley['sx'], trolley['sy']])})[3] > 0")      # a mark at its place
    # ... and a zoom clearly below the number shows none, as before
    _paste(page, 1801, STREET, 0.099)
    assert page.evaluate(DRAWS_SO_MANY, 0) == "0" and page.evaluate(tv.VEHICLES) == []
    assert page.seen.errors == [] and page.seen.bad == []
