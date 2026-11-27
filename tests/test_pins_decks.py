"""Round VR4, pins on the decks: what the vehicle layer's frame does around a bridge (viewer/transit.js
frame, layersOf, maskTile) and how near two covers may lie (pixelmedia.decks apart, APART_PX).

The review of round VR2 (review-settled) planted wrong versions of these lines that every test passed.
Each is held here, the first three by what a visitor would see of them on the test site of
tests/test_decks_viewer.py (its masks, decks and helpers are used: flat boxes for sprites, the train's
track along map px y 3,000):

- the scratch canvas was never cleared. Each layer of a frame is drawn on it, erased there and laid on
  the page's canvas; left as it was, it keeps every earlier frame's and every earlier layer's vehicles.
  A vehicle that stands is drawn over itself and nothing shows, so the tests, whose vehicles all stand,
  passed. Held: a vehicle that has moved leaves no pixel at its old place (between frames), and a vehicle
  drawn with those under a busy deck is erased and laid on the canvas once (between layers: the
  half-clear px a smoothed mask leaves along a building's wall stay as the mask leaves them);
- a deck was busy for a vehicle of ANY kind at it. A deck is busy while a vehicle of the kinds it hides has
  a car at it, and only then are those kinds drawn below the others. Held: a bus on a bridge that hides
  trains does not put a train elsewhere below a bus that the rows put behind it;
- white was taken for a deck as well: a second canvas (a megabyte of pixels) for every tile that holds a
  building. At 1:1 nothing of it can be seen, a building's white is erased either way. Held twice: by what
  shows zoomed out (a place whose box lies over a building's wall cuts no more than the wall does), and by
  a count: see test_a_tile_has_a_second_canvas_only_for_its_decks_blue for what that leans on;
- APART_PX 0. Covers of different kinds must lie 24 px apart; tests/test_decks.py asks with the module's
  own number, whatever it is. Held: 23 px apart is refused and 24 px passes.

Nothing here leans on what other lanes of this round change (trackCars and carLayout, the destination's
words, the lines of viewer/transit.js that choose a record's route and kind): every vehicle is one car that
stands where it is reported, a train on its track away from its ends, a bus of route 110 off its street.
"""

import json
import time

import pytest

import test_decks_viewer as dv
import test_viewer as tv
import test_viewer_crisp as crisp
from test_decks_viewer import masks  # noqa: F401  (the fixture: the site's masks, plain and with two decks painted in)
from test_viewer import browser, open_page, site  # noqa: F401  (the fixtures: a test site and its pages)

TRACK, GREEN, BLUE = dv.TRACK, dv.GREEN, dv.BLUE
NOTHING = {"pure": 0, "mixed": 0, "soft": 0}


def _train(vid, at, ts=None):
    return tv.vehicle("rr", "Media/Wawa", vid, at, cars=1, ts=ts)


def _bus(vid, at, ts=None):
    return tv.vehicle("tv", "110", vid, at, ts=ts)


def _next_report(page, vehicles, turn=1):
    """The feed's next file, read by the page at once (its tab is hidden and shown again): the answer of
    tests/test_decks_viewer.py _page stands for the page's first file only, this one for those after."""
    data = tv.feed(*vehicles, fetched=int(time.time()) + 15 * turn)
    page.route("**/output/live/vehicles.json", lambda route: route.fulfill(status=200, content_type="application/json", body=json.dumps(data)))
    page.evaluate(tv.READ_NOW)


def _found(page):
    return {v["id"]: v for v in page.evaluate(tv.VEHICLES)}


def _box(v, z=1):
    """The screen box of a vehicle's sprite (48 x 24 map px around its ground point) and 2 px around it."""
    return [v["sx"] - 24 * z - 2, v["sy"] - 12 * z - 2, v["sx"] + 24 * z + 2, v["sy"] + 12 * z + 2]


def _tiles_are_there(page):
    """Until the mask's tiles in view have been asked for and had time to come (where no deck cuts anything
    that could be waited for), as tests/test_decks_viewer.py waits."""
    page.wait_for_function("() => performance.getEntriesByType('resource').filter((e) => e.name.includes('/occlusion_files/')).length > 0")
    page.wait_for_timeout(300)
    page.evaluate(crisp.FRAMES)


# --- the scratch canvas is cleared between frames and between layers -----------------------------

# Two vehicles that move, [where each is first, where it is next]: a train car on its track and a bus, both
# clear of the decks, of the masked building and of one another, at either place
MOVES = {"T2": [(3200, TRACK), (3330, TRACK)], "B": [(3300, TRACK - 100), (3440, TRACK - 90)]}


@pytest.mark.parametrize("frame", ["one layer", "two layers"])
def test_a_vehicle_that_has_moved_leaves_no_pixel_at_its_old_place(open_page, site, masks, frame):  # noqa: F811
    # A train car stands at the road's deck all the while. Where the masks name the deck it is busy, and the
    # frame has two layers: the trains under it, then the bus (a vehicle of another kind in view). Where they
    # name none (masks of before) the same vehicles are one layer. A second train car and the bus then move
    # (the page asks for reduced motion: each is at its new place at once)
    def vehicles(step, ts):
        return [_train("T", dv.TRAIN, ts=ts[0]), _train("T2", MOVES["T2"][step], ts=ts[step]), _bus("B", MOVES["B"][step], ts=ts[step])]

    ts = [int(time.time()), int(time.time()) + 15]
    page = dv._page(open_page, masks, crisp._link(site, dv.TRAIN[0], TRACK, 1), under=dv.PLACES[:1] if frame == "two layers" else None,
                    vehicles=vehicles(0, ts))
    first = _found(page)
    assert {vid: (round(v["x"]), round(v["y"])) for vid, v in first.items()} == {"T": dv.TRAIN, "T2": MOVES["T2"][0], "B": MOVES["B"][0]}
    if frame == "two layers":
        dv._deck_is_there(page, first["T"])        # the car at the deck is cut by it: the deck is busy
    else:
        _tiles_are_there(page)
        assert page.evaluate(crisp.DRAWN, [_box(first["T"]), [GREEN]]) == {"pure": dv.BOX, "mixed": 0, "soft": 0}
    assert page.evaluate(crisp.DRAWN, [_box(first["T2"]), [GREEN]]) == {"pure": dv.BOX, "mixed": 0, "soft": 0}
    assert page.evaluate(crisp.DRAWN, [_box(first["B"]), [BLUE]]) == {"pure": dv.BOX, "mixed": 0, "soft": 0}
    _next_report(page, vehicles(1, ts))
    page.wait_for_function(f"({tv.VEHICLES})().filter((v) => v.ts === {ts[1]}).length === 2")
    page.evaluate(crisp.FRAMES)
    then = _found(page)
    assert {vid: (round(v["x"]), round(v["y"])) for vid, v in then.items()} == {"T": dv.TRAIN, "T2": MOVES["T2"][1], "B": MOVES["B"][1]}
    # each is whole at its new place ...
    assert page.evaluate(crisp.DRAWN, [_box(then["T2"]), [GREEN]]) == {"pure": dv.BOX, "mixed": 0, "soft": 0}
    assert page.evaluate(crisp.DRAWN, [_box(then["B"]), [BLUE]]) == {"pure": dv.BOX, "mixed": 0, "soft": 0}
    # ... and not a pixel of it is left where it was: neither of the train car (drawn with the vehicles
    # under the deck) nor of the bus (drawn over them)
    left = {vid: page.evaluate(crisp.DRAWN, [_box(first[vid]), [GREEN, BLUE]]) for vid in MOVES}
    assert left == {"T2": NOTHING, "B": NOTHING}, f"a vehicle that has moved is still drawn at its old place: {left}"
    # the car that stands is as it was
    if frame == "two layers":
        assert [dv._alpha(page, then["T"], (x, TRACK))[3] for x in (3539, 3540)] == [0, 255]
    assert page.seen.errors == [] and page.seen.bad == [] and page.seen.failed == []


# Zoomed out between two levels of the mask (0.75) the mask is shrunk and smoothed, and what it cuts has a
# soft edge: a vehicle half behind the masked building keeps half-clear px along the wall. That is where
# erasing twice, or laying a layer on the canvas twice, shows
SOFT = 0.75
WALL, STREET = tv.MASKED[0], tv.START[1]      # the masked building's west wall (map px x) and the trolley's street (y)
VIEW = (3650, 2900)                           # a view that holds the wall, the road's deck and the track


def _row(page, vehicle, z):
    """The layer's pixels across a vehicle's sprite, along its middle row: [[r, g, b, alpha]], one per
    screen px from 3 px before its box to 3 px after it."""
    return [page.evaluate(tv.PIXEL, [vehicle["sx"] + dx, vehicle["sy"]]) for dx in range(int(-24 * z) - 3, int(24 * z) + 4)]


def _half_behind_the_wall(page, vid="D", behind=1, z=SOFT):
    """Until the building's tile is there (the vehicle at the wall has lost its pixel 10 map px behind it:
    east of its middle for the trolley at the west wall, behind=1; west of it at the east wall, behind=-1);
    then the vehicle's row, which must hold a half-clear px: the case tries something."""
    vehicle = _found(page)[vid]
    page.wait_for_function(f"({tv.PIXEL})({json.dumps([vehicle['sx'] + behind * 10 * z, vehicle['sy']])})[3] === 0")
    page.evaluate(crisp.FRAMES)
    row = _row(page, vehicle, z)
    alpha = [p[3] for p in row]
    assert alpha[0] == 0 and alpha[-1] == 0 and 255 in alpha and [a for a in alpha if 0 < a < 255], f"{vid}: no soft px along the wall's cut: {alpha}"
    return row


def test_a_vehicle_under_a_busy_deck_is_erased_and_laid_on_the_canvas_once(open_page, site, masks):  # noqa: F811
    # A trolley half behind the masked building's west wall and a bus half behind its east wall; the road's
    # deck (said here to hide trains and trolleys) is not busy: one layer. Then a train car stands at the
    # deck: two layers, the trolley in the lower one with the car, the bus in the upper. Neither has moved,
    # and each must look as it did, to the pixel. A layer left on the scratch canvas is erased again with the
    # next one and laid on the page's canvas again: the half-clear px along a wall's cut come out otherwise
    # than the mask leaves them
    ts = int(time.time())
    trolley, bus = tv.vehicle("tv", "D1", "D", (WALL, STREET), ts=ts), _bus("B", (tv.MASKED[2], STREET - 23), ts=ts)
    page = dv._page(open_page, masks, crisp._link(site, *VIEW, SOFT), under=[{**dv.PLACES[0], "kinds": ["rail", "trolley"]}],
                    vehicles=[trolley, bus])
    alone = _found(page)
    assert alone["D"]["kind"] == "trolley" and (round(alone["D"]["x"]), round(alone["D"]["y"])) == (WALL, STREET)
    row, bus_row = _half_behind_the_wall(page), _half_behind_the_wall(page, "B", behind=-1)
    _next_report(page, [trolley, bus, _train("T", dv.TRAIN, ts=ts)])
    page.wait_for_function(f"({tv.VEHICLES})().length === 3")
    both = _found(page)
    # the deck is busy: the car at it has lost what lies under the road (map x 3,532 is under it)
    page.wait_for_function(f"({tv.PIXEL})({json.dumps([both['T']['sx'] + (3532 - both['T']['x']) * SOFT, both['T']['sy']])})[3] === 0")
    page.evaluate(crisp.FRAMES)
    assert (both["D"]["sx"], both["D"]["sy"]) == (alone["D"]["sx"], alone["D"]["sy"])
    assert _row(page, both["D"], SOFT) == row, "a vehicle drawn with those under a busy deck is erased or laid on the canvas more than once"
    assert _row(page, both["B"], SOFT) == bus_row, "a vehicle drawn over those under a busy deck is erased or laid on the canvas more than once"
    assert page.seen.errors == [] and page.seen.bad == [] and page.seen.failed == []


# --- a deck is busy only for a vehicle of a kind it hides ----------------------------------------

def test_a_bus_at_a_deck_that_hides_trains_does_not_put_a_train_elsewhere_below_a_bus(open_page, site, masks):  # noqa: F811
    # tests/test_decks_viewer.py has a train car east of the road's deck and a bus 6 px higher on the screen
    # that overlaps it: no vehicle is at the deck, and by the order of their rows the car lies on top. Here
    # a second bus stands ON the bridge, its sprite inside the deck's box. A bus does not pass under that
    # deck (it hides trains), so the deck is still not busy and the rows decide as ever. Were it busy, all
    # trains would be drawn below all buses, the car east of the bridge below the bus behind it
    car, behind, on_deck = (3640, TRACK), (3652, TRACK - 6), dv.BUS_ON_ROAD
    assert dv.ROAD[0] < on_deck[0] - 24 + 48 and on_deck[0] - 24 < dv.ROAD[2] and dv.ROAD[1] < on_deck[1] + 12 and on_deck[1] - 12 < dv.ROAD[3]
    assert dv.PLACES[0]["kinds"] == ["rail"] and car[0] - 24 > dv.ROAD[2]          # the bus is at the deck, the car is not
    page = dv._page(open_page, masks, crisp._link(site, car[0], TRACK, 1), under=dv.PLACES[:1],
                    vehicles=[_train("T", car), _bus("B1", behind), _bus("B0", on_deck)])
    found = _found(page)
    assert {vid: (round(v["x"]), round(v["y"])) for vid, v in found.items()} == {"T": car, "B1": behind, "B0": on_deck}
    _tiles_are_there(page)
    # the two overlap from x 3,628 to 3,664 and y TRACK - 12 to TRACK + 6: there the car is drawn, the bus
    # around it
    assert dv._alpha(page, found["T"], (3640, TRACK)) == GREEN + [255], "a bus on the bridge has put the train car below the bus behind it"
    assert dv._alpha(page, found["T"], (3660, TRACK + 5)) == GREEN + [255] and dv._alpha(page, found["T"], (3630, TRACK - 11)) == GREEN + [255]
    assert dv._alpha(page, found["T"], (3640, TRACK - 15)) == BLUE + [255] and dv._alpha(page, found["T"], (3670, TRACK)) == BLUE + [255]
    assert page.evaluate(crisp.DRAWN, [_box(found["T"]), [GREEN]])["pure"] == dv.BOX              # the whole car, on top
    assert page.evaluate(crisp.DRAWN, [_box(found["B0"]), [BLUE]]) == {"pure": dv.BOX, "mixed": 0, "soft": 0}   # and the bus on the bridge is whole
    assert page.seen.errors == [] and page.seen.bad == [] and page.seen.failed == []


# --- white is not taken for a deck ---------------------------------------------------------------

@pytest.mark.parametrize("tiles", ["painted", "plain"])
def test_a_place_whose_box_lies_over_a_buildings_wall_cuts_no_more_than_the_wall_does(open_page, site, masks, tiles):  # noqa: F811
    # What a visitor would see of white taken for a deck. A deck is erased inside its place's box, a second
    # time after the buildings. A place is made up whose box lies over the masked building's west wall and
    # which hides trolleys; the tiles hold no blue there, so it covers nothing. A trolley half behind the
    # building is at it (the place is busy) and must look, to the pixel, as on a page whose masks name no
    # place at all: cut by the wall, once. With white in a tile's second picture the wall was erased twice
    # inside the box, and the half-clear px along its cut came out clearer than the mask leaves them.
    # (painted: the building's tile holds a deck elsewhere and has a second picture; plain: no tile has)
    place = {"name": "a bridge beside a building", "kinds": ["trolley"], "box": [WALL - 40, STREET - 30, WALL + 40, STREET + 30]}
    trolley, bus = tv.vehicle("tv", "D1", "D", (WALL, STREET)), _bus("B", (3300, TRACK - 100))
    rows = []
    for under in (None, [place]):
        page = dv._page(open_page, masks, crisp._link(site, *VIEW, SOFT), under=under, tiles=tiles, vehicles=[trolley, bus])
        rows.append(_half_behind_the_wall(page))
        assert page.seen.errors == [] and page.seen.bad == [] and page.seen.failed == []
    assert rows[1] == rows[0], "a place that covers nothing has cut more of a vehicle than the building's wall does"


# Before the page's scripts run: every canvas the page makes is kept in a list. The browser's own
# document.createElement is wrapped; nothing of the page is changed for it
KEEP_CANVASES = """(() => { const made = window.__canvasesMade = [], make = document.createElement;
  document.createElement = function (name, ...rest) { const el = make.call(this, name, ...rest);
    if (String(name).toLowerCase() === 'canvas') made.push(el);
    return el; }; })()"""
# The second canvases of the mask's tiles, [[width, height, px that are not clear]]: a tile's canvas carries
# the picture of its decks as its property `deck` (viewer/transit.js maskTile)
SECOND_CANVASES = """() => window.__canvasesMade.filter((c) => c.deck).map((c) => {
  const d = c.deck.getContext('2d').getImageData(0, 0, c.deck.width, c.deck.height).data; let n = 0;
  for (let i = 3; i < d.length; i += 4) if (d[i] > 0) n++;
  return [c.deck.width, c.deck.height, n]; }).sort((a, b) => a[2] - b[2])"""
BUILDING = (tv.MASKED[2] - tv.MASKED[0]) * (tv.MASKED[3] - tv.MASKED[1])    # the masked building, px (white in one tile)


@pytest.mark.parametrize("tiles, second", [
    # masks that hold a building and no deck (built before there were decks, or for a town without a bridge)
    ("plain", []),
    # the two decks painted in: the road's 40 x 80 px and 32 px of the other's width in one tile, the other's
    # last 8 px in the next, which is also the tile that holds the building
    ("painted", [[512, 512, 8 * 80], [512, 512, 40 * 80 + 32 * 80]]),
])
def test_a_tile_has_a_second_canvas_only_for_its_decks_blue(open_page, site, masks, tiles, second):  # noqa: F811
    # What this leans on, beyond what a visitor sees: the page makes its canvases with
    # document.createElement, and a mask tile's canvas carries its decks as `.deck`. A page that kept them
    # otherwise would need this test written anew; no hook in the page is used or needed.
    # A train car at the road's deck (the tile that holds the road's deck) and a trolley under the masked
    # building (the tile that holds the building): once the car is cut, where the tiles hold a deck, and the
    # trolley is gone behind the building, both tiles are there
    def keeping(*args, **options):
        page = open_page(*args, **options)          # the blank page _page starts from, before it goes to the map
        page.add_init_script(KEEP_CANVASES)
        return page

    page = dv._page(keeping, masks, crisp._link(site, dv.TRAIN[0], TRACK, 1), tiles=tiles,
                    vehicles=[_train("T", dv.TRAIN), tv.vehicle("tv", "D1", "D", (3900, tv.START[1]))])
    found = _found(page)
    assert found["D"]["kind"] == "trolley" and tv.MASKED[0] < found["D"]["x"] - 24 and found["D"]["x"] + 24 < tv.MASKED[2]
    page.wait_for_function(f"({tv.PIXEL})({json.dumps([found['D']['sx'], found['D']['sy']])})[3] === 0")   # behind the building
    if tiles == "painted":
        dv._deck_is_there(page, found["T"])
    else:
        _tiles_are_there(page)
        assert page.evaluate(crisp.DRAWN, [_box(found["T"]), [GREEN]]) == {"pure": dv.BOX, "mixed": 0, "soft": 0}
    page.evaluate(crisp.FRAMES)
    got = page.evaluate(SECOND_CANVASES)
    assert got == second, (f"the mask's tiles have second canvases of {got} px [width, height, px held]; "
                           f"the building's {BUILDING:,} px of white are no deck")
    # the list is a list of the page's canvases: the layer's own is in it, and no canvas but a tile's has a deck
    assert page.evaluate("() => [window.__canvasesMade.includes(document.querySelector('.transit-layer')),"
                         " window.__canvasesMade.filter((c) => c.deck && (c.isConnected || c.width !== 512)).length]") == [True, 0]
    assert page.seen.errors == [] and page.seen.bad == [] and page.seen.failed == []


# --- covers of different kinds lie apart -----------------------------------------------------------

def test_covers_of_different_kinds_23_px_apart_are_refused_and_24_px_apart_pass():
    from pixelmedia import decks

    road = {"name": "A Street", "ways": [1], "kinds": ["rail"], "box": [100, 100, 200, 180]}      # x1, y1 past the last px

    def other(gx, gy, kinds=("bus",)):
        """A cover 80 x 60 px with gx clear px between it and the road's cover across (negative: on its
        left) and gy clear px down (negative: above it); None: level with it on that axis."""
        x0 = 120 if gx is None else 200 + gx if gx >= 0 else 100 + gx - 80
        y0 = 110 if gy is None else 180 + gy if gy >= 0 else 100 + gy - 60
        return {"name": None, "ways": [2], "kinds": list(kinds), "box": [x0, y0, x0 + 80, y0 + 60]}

    refused = "their covers lie less than .* px apart .*one colour"
    # beside, above and below one another, in either order: 23 px of clear ground between them is too little
    for gx, gy in ((23, None), (-23, None), (None, 23), (None, -23), (23, 23), (-23, -23), (0, None), (10, None), (None, 0)):
        for pair in ([road, other(gx, gy)], [other(gx, gy), road]):
            with pytest.raises(ValueError, match=refused):
                decks.apart(pair)
    # ... 24 px is enough: two screen px around a deck's box at the smallest scale a vehicle is drawn at
    # (20 map px) and one px of the mask's coarsest level (viewer/transit.js frame)
    for gx, gy in ((24, None), (-24, None), (None, 24), (None, -24), (24, 0), (0, 24), (23, 24), (24, 23), (-24, -23), (300, 300)):
        decks.apart([road, other(gx, gy)]), decks.apart([other(gx, gy), road])
    # covers of the same kinds may lie as near as they like, whatever the number
    decks.apart([road, other(0, None, kinds=("rail",))]), decks.apart([road, other(None, None, kinds=("rail",))])
    with pytest.raises(ValueError, match=refused):
        decks.apart([road, other(None, None)])                                  # one on the other
    assert decks.APART_PX == 24                                                  # the number the message names
