"""The map keeps its shape and its limits: the library's keys, the + and - buttons, links and the address.

Found by a look at the published page as a visitor (Nov. 26, 2026), and by reading the library for the mend:

- OpenSeadragon's own keys were all left on. On a map that has the keyboard, f mirrored the whole map and r
  turned it by a quarter turn (R the other way); neither the home button nor the address undid it and nothing
  on the page said so. And k, the library's "next image of a sequence", closed the one map the page shows for
  good ("The map's tiles could not be loaded."), with j the same after it. A visitor who typed while the map,
  not the search box, had the keyboard did that to the town.
- The + and - buttons kept none of the limits the wheel and the keys keep: twelve presses of + gave one flat
  colour (zoom 141), twelve of - an empty page (zoom 0.002).
- A link was taken as far as z=64 and as far as one map width off the picture: a hand-made link opened one
  flat colour, or a view with no map in it.

The page's limits are the library's, as viewer.js sets them, and no number is made up here: from the whole map
at 0.9 of the window (OpenSeadragon's minZoomImageRatio) to 4 screen px per map px (maxZoomPixelRatio), with the
map over at least half of the window (visibilityRatio; half of the map where the map is the smaller). The
buttons and a link are now held to them as the wheel and a drag are, and four of the library's keys are taken
from it. What is held here is what a visitor sees: where the view is, what the address says, and the picture.

A zoom that is meant to be exactly a limit can read back a hair off it (4 reads 3.9999999999999996 in a window
412 px wide), so zooms are compared to a billionth; "stays there" is held to the last digit and to the px.

Two cases pass on the page as it was, and hold that nothing else moved: a link the page itself wrote opens at
exactly the view it names, and the start view and a search are where they were.

The viewer under test is the one of the checkout the package is installed from (tests/viewer_site.py). In a
copy of the repository, PYTHONPATH=<the copy>/src makes it the copy's.

    PM_AREA=media_borough .venv/bin/python -m pytest tests/test_viewer_limits.py -q
"""

import io
import math
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import test_viewer as tv
import viewer_site as vs
from test_viewer import browser, open_page, site  # noqa: F401  (the fixtures: a test site and its pages)

W, H = vs.WIDTH, vs.HEIGHT          # the test map: 8,192 x 5,120 px, as the published one
DESKTOP = (1280, 800)               # open_page's own window
PHONE = (tv.PHONE["viewport"]["width"], tv.PHONE["viewport"]["height"])
CENTRE = (3400, 2900)               # a place in the middle of the map, for the links


def limits(window):
    """The page's smallest and largest zoom (screen px per map px) in a window (w, h) px: the whole map at
    0.9 of the window, and 4. The map fills the window (viewer.css), so the window's size is the map's."""
    return 0.9 * min(window[0] / W, window[1] / H), 4.0


# In the page: where the view is, how the map lies, and the limits the library keeps for this window
VIEW = """() => { const v = OpenSeadragon.getViewer(document.getElementById('map')), it = v.world.getItemAt(0), vp = v.viewport;
  const out = { open: v.world.getItemCount(), mirrored: vp.getFlip(), turned: vp.getRotation(),
                said: document.getElementById('status').textContent };
  if (!it) return out;
  const c = it.viewportToImageCoordinates(vp.getCenter(true));
  return { ...out, x: c.x, y: c.y, z: it.viewportToImageZoom(vp.getZoom(true)),
           least: it.viewportToImageZoom(vp.getMinZoom()), most: it.viewportToImageZoom(vp.getMaxZoom()) }; }"""
# ... until the map has stood still for three frames
AT_REST = """() => new Promise((done) => { const v = OpenSeadragon.getViewer(document.getElementById('map'));
  let still = 0; const look = () => { still = v.isAnimating() ? 0 : still + 1; still > 2 ? done() : requestAnimationFrame(look); };
  requestAnimationFrame(look); })"""
# ... every frame's view from now on, in window.watched: [x, y, z]
WATCH = """() => { const v = OpenSeadragon.getViewer(document.getElementById('map')), it = v.world.getItemAt(0);
  window.watched = [];
  const look = () => { const c = it.viewportToImageCoordinates(v.viewport.getCenter(true));
    window.watched.push([c.x, c.y, it.viewportToImageZoom(v.viewport.getZoom(true))]); requestAnimationFrame(look); };
  look(); }"""
# ... the same from the first frame in which the map is there: a script the page runs before its own
FROM_THE_FIRST_FRAME = """(() => { window.watched = [];
  const look = () => { try { const v = OpenSeadragon.getViewer(document.getElementById('map')), it = v.world.getItemAt(0);
      const c = it.viewportToImageCoordinates(v.viewport.getCenter(true));
      window.watched.push([c.x, c.y, it.viewportToImageZoom(v.viewport.getZoom(true))]);
    } catch { /* no map yet */ }
    requestAnimationFrame(look); };
  requestAnimationFrame(look); })()"""
# ... presses of a button in one turn of the page, in which no frame is drawn: the zoom on the screen right
# after them, and the zoom the map is on its way to
PRESSED = """([button, times]) => { const v = OpenSeadragon.getViewer(document.getElementById('map')), it = v.world.getItemAt(0);
  for (let n = 0; n < times; n++) document.getElementById(button).click();
  return [it.viewportToImageZoom(v.viewport.getZoom(true)), it.viewportToImageZoom(v.viewport.getZoom())]; }"""
# ... a key of another keyboard, pressed on what has the keyboard: the event says which key it is three times
# over (four with charCode), and a keyboard that types other letters says it differently in each (the test's
# own keyboard is a US one)
OTHER_KEYBOARD = """([key, code, keyCode, charCode = 0]) => { for (const type of ['keydown', 'keyup'])
  document.activeElement.dispatchEvent(new KeyboardEvent(type, { key, code, keyCode, charCode, which: keyCode || charCode,
                                                                 bubbles: true, cancelable: true })); }"""
# ... a place as the page itself puts it on the map (projection.js, with the fit of this map's map.json)
OWN_PX = "async ([fit, lon, lat]) => { const { lonLatToPx } = await import('./projection.js'); return lonLatToPx(fit, lon, lat); }"
# The page's panels lie over the map, and so do the two layers and a search's pin: out of the picture
MAP_ONLY = ".bar, .controls, .credits, #temp, .transit-layer, .weather-layer, .transit-tip, .pin { visibility: hidden !important; }"
# ... or, where the buttons are to be pressed: the part of a desktop window that no panel lies over
CLEAR = {"x": 100, "y": 180, "width": 1080, "height": 520}


def _rest(page):
    page.evaluate(AT_REST)
    return page.evaluate(VIEW)


def _settle(page):
    """Until the map stands still and the tiles of the view are loaded and drawn."""
    page.evaluate(AT_REST)
    vs.wait_for_map(page)
    page.evaluate(AT_REST)


def _picture(page, clip=None):
    return np.asarray(Image.open(io.BytesIO(page.screenshot(clip=clip))).convert("RGB")).astype(np.int16)


def _changed(a, b):
    """How many px of two pictures of the page differ."""
    return int((np.abs(a - b).max(axis=2) > 0).sum()) if a.shape == b.shape else a.shape[0] * a.shape[1]


def _map_share(picture):
    """The share of a picture's px that show the map, not the page's ground behind it (the test map's empty
    frames are of that colour too)."""
    return float((np.abs(picture - np.array(vs.BACKGROUND)).max(axis=2) > 2).mean())


def _flat(picture):
    """The share of a picture's px that have its commonest colour: 1.0 is one flat colour."""
    px = picture.astype(np.int64)
    return float(np.unique(px[..., 0] << 16 | px[..., 1] << 8 | px[..., 2], return_counts=True)[1].max() / px[..., 0].size)


def _in_view(view, window):
    """The share of the map's area that is in the window."""
    w, h = window[0] / view["z"], window[1] / view["z"]
    across = min(view["x"] + w / 2, W) - max(view["x"] - w / 2, 0)
    down = min(view["y"] + h / 2, H) - max(view["y"] - h / 2, 0)
    return max(across, 0) * max(down, 0) / (W * H)


def _written(x, y, z):
    """A view as the page writes it into its address (Math.round, toFixed(3))."""
    return f"#x={math.floor(x + 0.5)}&y={math.floor(y + 0.5)}&z={z:.3f}"


def _address(page, wanted):
    """The page's address once it says `wanted`, or what it says after two seconds."""
    from playwright.sync_api import TimeoutError

    try:
        page.wait_for_function("(h) => location.hash === h", arg=wanted, timeout=2000)
    except TimeoutError:
        pass
    return page.evaluate("location.hash")


def _paste(page, link):
    """A link pasted into the tab that already shows the map; back when the page has heard of it and the
    map stands still. (An address that says the same already is no paste: the page hears of nothing.)"""
    page.evaluate("""(h) => new Promise((done) => { if (location.hash === h) return done();
      addEventListener('hashchange', () => setTimeout(done, 0), { once: true }); location.hash = h; })""", link)
    return _rest(page)


def _at(view, x, y, z):
    return (view["x"], view["y"]) == pytest.approx((x, y), abs=1e-6) and view["z"] == pytest.approx(z, rel=1e-9)


def _seen_on_the_way(frames, a, b):
    """Whether a watch saw a glide from view a to view b: one of its frames [x, y, z] shows the map between
    the two, gone from the one and not yet at the other, and its last frame shows it at b. How many frames a
    glide has is the machine's business, not the page's (a busy machine draws few), so they are not counted."""
    f = np.array(frames, dtype=float).reshape(-1, 3)
    gone = [(np.abs(f[:, :2] - (v["x"], v["y"])) > 1e-3).any(axis=1) | (np.abs(f[:, 2] / v["z"] - 1) > 1e-6) for v in (a, b)]
    return bool(len(f) and (gone[0] & gone[1]).any() and not gone[1][-1])


def test_the_viewer_under_test_is_the_one_beside_these_tests():
    # The pages are served from the checkout the package is installed from. Run from a copy of the
    # repository without PYTHONPATH=<the copy>/src, these tests would try another checkout's JavaScript
    # and say nothing of it
    assert tv.VIEWER == Path(__file__).resolve().parents[1] / "viewer", \
        f"the viewer under test is {tv.VIEWER}, not the one beside this file: set PYTHONPATH to this checkout's src/"


# --- the keys ---------------------------------------------------------------------------------------

# The library's keys that are taken from it, as a visitor types them, and two of them on other keyboards:
# the library knows f and r by keyCode, and the key that carries 70 or 82 types another letter there. Where
# an event has no keyCode the library reads its charCode: no keyboard is known to send such a key, and the
# page takes it all the same
TAKEN = [
    ("f", lambda page: page.keyboard.press("f")),
    ("F (Shift+f)", lambda page: page.keyboard.press("Shift+F")),
    ("r", lambda page: page.keyboard.press("r")),
    ("R (Shift+r)", lambda page: page.keyboard.press("Shift+R")),
    ("the F key of a Russian keyboard (it types а)", lambda page: page.evaluate(OTHER_KEYBOARD, ["а", "KeyF", 70])),
    ("the key that types r on a Dvorak keyboard (it is the O key)", lambda page: page.evaluate(OTHER_KEYBOARD, ["r", "KeyO", 82])),
    ("a key that says f by its charCode alone", lambda page: page.evaluate(OTHER_KEYBOARD, ["f", "KeyF", 0, 70])),
    ("a key that says r by its charCode alone", lambda page: page.evaluate(OTHER_KEYBOARD, ["r", "KeyR", 0, 82])),
    ("j", lambda page: page.keyboard.press("j")),
    ("k", lambda page: page.keyboard.press("k")),
    ("j after k", lambda page: page.keyboard.press("j")),
]


def test_typing_on_the_map_neither_mirrors_nor_turns_nor_closes_it_and_the_keys_it_names_still_work(open_page, site):
    page = open_page()
    hidden = page.add_style_tag(content=MAP_ONLY)
    _settle(page)
    page.mouse.click(640, 500)              # a click on the map: from now on it has the keyboard
    assert page.evaluate("document.activeElement.className") == "openseadragon-canvas"
    start, picture = _rest(page), _picture(page)
    assert (start["open"], start["mirrored"], start["turned"], start["said"]) == (1, False, 0, "")
    assert _map_share(picture) > 0.9, "the start view was to be full of map"
    # Each key by itself, against how the map lay before it: f and F undo one another, and so do r and R
    did = []
    for name, press in TAKEN:
        before, was = page.evaluate(VIEW), picture
        press(page)
        after, picture = _rest(page), _picture(page)
        if after != before:
            did.append(f"{name}: " + ", ".join(f"{k} {before.get(k)!r} -> {after.get(k)!r}" for k in before if after.get(k) != before[k]))
        elif _changed(was, picture):
            did.append(f"{name}: {_changed(was, picture)} px of the picture changed")
    assert did == [], f"a key of the library's still acts on the map: {did}"
    assert page.evaluate(VIEW) == start and page.seen.bad == []

    # The keys the canvas's label names, and the library's others that fit a map, do what they did: an arrow
    # and a letter pan, + and - zoom, 0 shows the whole map. (A tap of a key runs for a few frames.)
    def tap(key):
        before = page.evaluate(VIEW)
        page.keyboard.press(key)
        return before, _rest(page)

    for key in ("ArrowRight", "d"):
        before, after = tap(key)
        assert after["x"] - before["x"] > 20 and after["y"] == before["y"] and after["z"] == before["z"], (key, before, after)
    before, after = tap("ArrowUp")
    assert before["y"] - after["y"] > 20 and after["x"] == before["x"] and after["z"] == before["z"], (before, after)
    for key, more in (("+", True), ("-", False)):
        before, after = tap(key)
        assert (1.05 < after["z"] / before["z"] < 1.2) if more else (1.05 < before["z"] / after["z"] < 1.2), (key, before, after)
        assert (after["x"], after["y"]) == pytest.approx((before["x"], before["y"]), abs=1e-6), (key, before, after)
    _, after = tap("0")
    assert _at(after, W / 2, H / 2, min(DESKTOP[0] / W, DESKTOP[1] / H)), after
    assert (after["open"], after["mirrored"], after["turned"]) == (1, False, 0)

    # In the search box the same letters are letters: they are typed, and the map is not touched. (Nothing
    # is sent by typing; a search would be answered from the recording.)
    hidden.evaluate("(style) => style.remove()")
    before = page.evaluate(VIEW)
    page.click("#q")
    page.keyboard.type("frjk FR 0")
    assert page.input_value("#q") == "frjk FR 0" and page.evaluate(VIEW) == before
    assert page.seen.census == [] and page.seen.errors == [] and page.seen.bad == []


# --- the buttons ------------------------------------------------------------------------------------

@pytest.mark.parametrize("window", [DESKTOP, PHONE], ids=["a desktop window", "a phone"])
@pytest.mark.parametrize("button,factor", [("zoom-in", 1.6), ("zoom-out", 1 / 1.6)], ids=["+", "-"])
def test_twelve_presses_of_a_button_stop_at_the_pages_limit_and_stay_there(open_page, site, window, button, factor):
    # One press after another, each seen to its end (reduced motion: the map jumps). On the phone a finger taps
    phone = window == PHONE
    page = open_page(**(tv.PHONE if phone else {}))
    press = page.tap if phone else page.click
    least, most = limits(window)
    start = _rest(page)
    # The limits are the library's, as they are set: were one of them changed, this says so before anything else
    assert (start["least"], start["most"]) == pytest.approx((least, most), rel=1e-12), \
        f"the page's limits in this window are {start['least']} to {start['most']}, not the whole map at 0.9 of the window to 4"
    z, views, pictures = start["z"], [], {}
    for n in range(1, 13):
        press(f"#{button}")
        now = _rest(page)
        z = min(max(z * factor, least), most)
        assert now["z"] == pytest.approx(z, rel=1e-9), \
            f"after {n} presses of {button} the zoom is {now['z']:.6g}: the page's limits are {least:.6g} to {most:.6g}"
        # A button zooms about the middle of the window: the place there stays
        assert (now["x"], now["y"]) == pytest.approx((start["x"], start["y"]), abs=1e-6), (n, now)
        views.append(now)
        if n in (10, 12) and not phone:
            _settle(page)
            pictures[n] = _picture(page, CLEAR)
    limit = most if factor > 1 else least
    assert views[-1]["z"] == pytest.approx(limit, rel=1e-9) and views[-1]["open"] == 1
    # ... and it stays there: the last presses changed nothing, not the zoom's last digit and not one px
    assert views[9] == views[10] == views[11], views[9:]
    if not phone:
        assert _changed(pictures[10], pictures[12]) == 0
    # At the smallest zoom the view is the whole map (all of it but a strip at one side: a button keeps the
    # place in the middle of the window where the visitor had it), and at the largest it is still the map
    if factor < 1:
        assert _in_view(views[-1], window) > 0.95, _in_view(views[-1], window)
        if not phone:
            assert _map_share(pictures[12]) > 0.4, "no map to see after twelve presses of -"
    elif not phone:
        assert _flat(pictures[12]) < 0.99, "one flat colour after twelve presses of +"
    # The address says where the view is
    assert _address(page, _written(start["x"], start["y"], limit)) == _written(start["x"], start["y"], limit)
    assert page.seen.errors == []


@pytest.mark.parametrize("button", ["zoom-in", "zoom-out"], ids=["+", "-"])
def test_pressed_fast_while_the_map_glides_the_zoom_never_passes_a_limit(open_page, site, button):
    # With motion: a dozen presses in about a second, each while the map is still gliding from the ones
    # before. Every frame on the way is looked at: the zoom goes one way, stops at the limit, and never
    # passes it and comes back
    page = open_page(reduced_motion="no-preference", wait="open")
    least, most = limits(DESKTOP)
    start = _rest(page)
    page.evaluate(WATCH)
    for _ in range(12):
        page.click(f"#{button}")
    end = _rest(page)
    watched = page.evaluate("window.watched")
    zooms = np.array([z for _, _, z in watched])
    assert zooms[0] == start["z"] and _seen_on_the_way(watched, start, end), "the glide was not watched"
    assert zooms.min() >= least * (1 - 1e-9) and zooms.max() <= most * (1 + 1e-9), \
        f"on the way the zoom went from {zooms.min():.6g} to {zooms.max():.6g}: the page's limits are {least:.6g} to {most:.6g}"
    steps = np.diff(zooms) if button == "zoom-in" else -np.diff(zooms)
    assert (steps >= -1e-9).all(), "the zoom went back on the way"
    limit = most if button == "zoom-in" else least
    assert _at(end, start["x"], start["y"], limit), end
    assert _address(page, _written(start["x"], start["y"], limit)) == _written(start["x"], start["y"], limit)
    # The step that reaches the limit is a glide like every other step, not a jump: after one press back, two
    # presses on in one turn of the page aim at the limit, and the map on the screen has not moved yet
    page.click("#zoom-out" if button == "zoom-in" else "#zoom-in")
    back = _rest(page)
    assert back["z"] == pytest.approx(limit / 1.6 if button == "zoom-in" else limit * 1.6, rel=1e-9), back
    on_screen, aim = page.evaluate(PRESSED, [button, 2])
    assert on_screen == back["z"] and aim == pytest.approx(limit, rel=1e-9), \
        f"two presses of {button} at z={back['z']:.6g}: at once the map shows z={on_screen:.6g}, on its way to z={aim:.6g}"
    assert _at(_rest(page), start["x"], start["y"], limit)
    assert page.seen.errors == []


# --- links ------------------------------------------------------------------------------------------

# name: (the link, where it opens in a desktop window: the nearest view the page allows, and what share of
# the picture is map there, at least)
LEAST, MOST = limits(DESKTOP)
LINKS = {
    "z=64": ("#x=3400&y=2900&z=64", (*CENTRE, MOST), 0.9),
    "z=0.001": ("#x=3400&y=2900&z=0.001", (*CENTRE, LEAST), 0.4),
    # a centre far off the picture: the map's corner comes to the middle of the window, as far as a drag goes
    "a centre far off the picture": ("#x=-3000&y=-2000&z=1.000", (0, 0, 1.0), 0.2),
    # (the test map's last frame at that corner is an empty one: there is map ground, of the page's colour)
    "far off the other way, and z=64": ("#x=16000&y=10000&z=64", (W, H, MOST), 0.0),
}


@pytest.mark.parametrize("name", list(LINKS))
def test_a_link_beyond_the_pages_limits_opens_at_the_nearest_view_inside_them(open_page, site, name):
    link, (x, y, z), share = LINKS[name]
    page = open_page(site.map + link, wait="open")
    view = _rest(page)
    assert _at(view, x, y, z), f"the link {link} opened at x={view['x']:.6g}, y={view['y']:.6g}, z={view['z']:.6g}"
    # The address says where the view is, not what the link asked for
    assert _address(page, _written(x, y, z)) == _written(x, y, z)
    # What is to see there: the map, and not one flat colour
    page.add_style_tag(content=MAP_ONLY)
    _settle(page)
    picture = _picture(page)
    assert _map_share(picture) >= share, f"{_map_share(picture):.1%} of the window shows the map"
    if share:
        assert _flat(picture) < 0.99, "one flat colour"
    # ... and it is where a drag would have stopped: dragged on the same way (the map 200 px toward the
    # middle of the picture's far side), the view does not move
    if (x, y) in ((0, 0), (W, H)):
        way = 1 if x == 0 else -1
        page.mouse.move(640, 400)
        page.mouse.down()
        page.mouse.move(640 + 200 * way, 400 + 200 * way, steps=5)
        page.mouse.up()
        assert _at(_rest(page), x, y, z)
    assert page.seen.errors == []


def test_a_link_pasted_into_the_open_tab_is_held_to_the_limits_and_the_address_says_where_the_view_is(open_page, site):
    x, y = CENTRE
    least, most = limits(DESKTOP)
    page = open_page(f"{site.map}#x={x}&y={y}&z=1.000", wait="open")
    for link, at in [(f"#x={x}&y={y}&z=64", (x, y, most)),
                     # the same once more: the view is there already and nothing moves, and the address
                     # must still not go on saying z=64
                     (f"#x={x}&y={y}&z=64", (x, y, most)),
                     (f"#x={x}&y={y}&z=64.0", (x, y, most)),
                     ("#x=-3000&y=-2000&z=1.000", (0, 0, 1.0)),
                     ("#x=-3000&y=-2000&z=1.000", (0, 0, 1.0)),
                     (f"#x={x}&y={y}&z=0.001", (x, y, least)),
                     (f"#x={x}&y={y}&z=0.001", (x, y, least)),
                     ("#x=16000&y=10000&z=64", (W, H, most)),
                     # ... and a link inside the limits goes where it says, as before
                     ("#x=5000&y=2600&z=1.250", (5000, 2600, 1.25))]:
        view = _paste(page, link)
        assert _at(view, *at), f"the pasted link {link} went to x={view['x']:.6g}, y={view['y']:.6g}, z={view['z']:.6g}"
        assert _address(page, _written(*at)) == _written(*at), f"after the pasted link {link}"
    assert page.seen.errors == []


def test_a_pasted_link_glides_to_the_limit_and_not_beyond(open_page, site):
    # With motion: the map glides to where a pasted link is taken. Every frame on the way is looked at: the
    # zoom never passes a limit, and on the way to a corner the middle of the window never leaves the picture
    x, y = CENTRE
    least, most = limits(DESKTOP)
    page = open_page(f"{site.map}#x={x}&y={y}&z=1.000", reduced_motion="no-preference", wait="open")
    was = _rest(page)
    page.evaluate(WATCH)
    for link, at in [(f"#x={x}&y={y}&z=64", (x, y, most)), ("#x=-3000&y=-2000&z=64", (0, 0, most)),
                     ("#x=16000&y=10000&z=0.001", None)]:
        before = len(page.evaluate("window.watched"))
        view = _paste(page, link)
        seen = np.array(page.evaluate("window.watched"))
        assert _seen_on_the_way(seen[before:], was, view), f"the glide to {link} was not watched"
        if at:
            assert _at(view, *at), f"the pasted link {link} went to x={view['x']:.6g}, y={view['y']:.6g}, z={view['z']:.6g}"
            assert (seen[:, :2] >= -1e-6).all() and (seen[:, :2] <= (W + 1e-6, H + 1e-6)).all(), f"on the way to {link}"
        else:
            # At the smallest zoom the map is smaller than the window: half of it stays in the window, each way
            assert view["z"] == pytest.approx(least, rel=1e-9) and _in_view(view, DESKTOP) == pytest.approx(0.25, abs=1e-6), view
        assert _address(page, _written(view["x"], view["y"], view["z"])) == _written(view["x"], view["y"], view["z"])
        was = view
    assert seen[:, 2].min() >= least * (1 - 1e-9) and seen[:, 2].max() <= most * (1 + 1e-9), (seen[:, 2].min(), seen[:, 2].max())
    assert page.seen.errors == []


def test_with_motion_a_link_beyond_the_limits_stands_at_the_limit_from_the_first_frame(open_page, site):
    # With motion a pasted link glides to where it is taken. A link opened fresh does not glide: the first
    # frame that shows the map shows it at the nearest view inside the limits, and so does every frame after.
    # (It must not open beyond a limit and glide back.)
    for name in ("z=64", "z=0.001", "a centre far off the picture"):
        link, (x, y, z), _ = LINKS[name]
        page = open_page("about:blank", wait=False, reduced_motion="no-preference")
        page.add_init_script(FROM_THE_FIRST_FRAME)
        page.goto(site.map + link)
        vs.wait_for_map(page, tiles=False)
        view = _rest(page)
        assert _at(view, x, y, z), f"the link {link} opened at x={view['x']:.6g}, y={view['y']:.6g}, z={view['z']:.6g}"
        frames = page.evaluate("window.watched")
        elsewhere = [frame for frame in frames if not _at(dict(zip("xyz", frame)), x, y, z)]
        assert frames and not elsewhere, f"the link {link} first showed the map at x, y, z = {elsewhere[:1]}"
        assert page.seen.errors == []


# --- what did not move ------------------------------------------------------------------------------

def test_a_link_the_page_wrote_opens_at_exactly_the_view_it_names(open_page, site):
    # Written by the page after a press of + and a drag ...
    page = open_page(wait="open")
    page.click("#zoom-in")
    _rest(page)
    page.mouse.move(640, 500)
    page.mouse.down()
    page.mouse.move(440, 400, steps=5)
    page.mouse.up()
    was = _rest(page)
    link = _address(page, _written(was["x"], was["y"], was["z"]))
    assert re.fullmatch(r"#x=\d+&y=\d+&z=0\.800", link) and link != "#x=3517&y=2823&z=0.800", link
    # ... and those the page writes at its limits: twelve presses of + or of - from the start view, the
    # map's two corners in the middle of the window, and the nearest zoom below 1:1 that a link can hold.
    # Each opens at the numbers it names, to the billionth of a px, and the page writes the same link back:
    # opened again and again, it does not creep
    for link in (link, "#x=3517&y=2823&z=4.000", "#x=3517&y=2823&z=0.141", "#x=0&y=0&z=1.000", f"#x={W}&y={H}&z=4.000",
                 "#x=5000&y=2600&z=0.999"):
        x, y, z = (float(v) for v in re.fullmatch(r"#x=(\d+)&y=(\d+)&z=([\d.]+)", link).groups())
        page = open_page(site.map + link, wait="open")
        view = _rest(page)
        assert (view["x"], view["y"]) == pytest.approx((x, y), abs=1e-9) and view["z"] == pytest.approx(z, rel=1e-12), (link, view)
        page.wait_for_timeout(100)
        assert page.evaluate("location.hash") == link
        assert page.seen.errors == []
    # ... and to the last digit, where the window's arithmetic is exact
    page = open_page(site.map + "#x=5000&y=2600&z=1.250", wait="open")
    view = _rest(page)
    assert (view["x"], view["y"], view["z"]) == (5000, 2600, 1.25), view


def test_the_start_view_and_a_search_are_where_they_were(open_page, site):
    # The start view: State Street, by the page's own arithmetic, at 2 map px per screen px
    lon, lat, dy, z = (float(v) for v in re.search(
        r"^const START_VIEW = \{ lon: (-?[\d.]+), lat: (-?[\d.]+), dy: (-?[\d.]+), z: ([\d.]+) \};$",
        (tv.VIEWER / "viewer.js").read_text(), re.M).groups())
    page = open_page(wait="open")
    x, y = page.evaluate(OWN_PX, [site.meta["fit"], lon, lat])
    view = _rest(page)
    assert (view["x"], view["y"]) == pytest.approx((x, y + dy), abs=1e-9) and view["z"] == pytest.approx(z, rel=1e-12), view
    assert (round(x), round(y + dy), z) == (*tv.START, 0.5) and _address(page, "#x=3517&y=2823&z=0.500") == "#x=3517&y=2823&z=0.500"
    # A search (answered from the recording: nothing leaves this machine) goes to the answer's own px at 1:1
    assert tv._search(page, "201 w front st").startswith("201 W Front St, Media, PA, 19063")
    x, y = page.evaluate(OWN_PX, [site.meta["fit"], tv.COURTHOUSE_ANSWER["coordinates"]["x"], tv.COURTHOUSE_ANSWER["coordinates"]["y"]])
    view = _rest(page)
    assert (view["x"], view["y"]) == pytest.approx((x, y), abs=1e-9) and view["z"] == pytest.approx(1, rel=1e-12), view
    assert _address(page, _written(x, y, 1)) == _written(x, y, 1)
    assert len(page.seen.census) == 1 and page.seen.errors == []
