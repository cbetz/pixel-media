"""viewer/transit.js: a vehicle that passes under a deck loses what lies under it, pixel for pixel as a
vehicle behind a building does, and a vehicle that drives on the deck loses nothing.

The page under test is the test site of tests/test_viewer.py (its fixtures and helpers are taken from
there, and the measures of tests/test_viewer_crisp.py): flat boxes for sprites, a train's track along map
px y 3,000. Two decks are made up here and written into copies of the site's mask tiles as
scripts/36_build_occlusion.py writes them (blue, in 2-bit tiles of three colours), with the description
that names them: a road's bridge over the railway (trains pass under it) and, right beside it, a bridge
that buses pass under and trains run over. No feed is asked and no built file is read."""

import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import test_viewer as tv
import test_viewer_crisp as crisp
from test_viewer import browser, open_page, site  # noqa: F401  (the fixtures: a test site and its pages)

TRACK = tv.ROUTES["MED"][1][0][1][1]          # the train's track, map px y (3,000)
ROAD = (3500, TRACK - 40, 3540, TRACK + 40)   # a road's deck across the track: trains pass under
RAILWAY = (3552, TRACK - 40, 3592, TRACK + 40)   # a deck buses pass under; a train is on top of it
PLACES = [{"name": "a road over the railway", "kinds": ["rail"], "box": list(ROAD)},
          {"name": "a railway over a street", "kinds": ["bus"], "box": list(RAILWAY)}]
TRAIN, BUS_ON_ROAD, BUS_UNDER = (3546, TRACK), (3520, TRACK - 28), (3572, TRACK + 28)
GREEN, BLUE, RED = (list(tv.SPRITE[kind]) for kind in ("rail", "bus", "trolley"))
BOX = 48 * 24                                  # a sprite of the test site, px


def _paint(folder, boxes):
    """A deck's blue into the mask tiles under `folder`, at every level (the boxes lie on a 4 px grid, so
    every level shows the same rectangles): the tile is written again with black, white and blue, 2 bits."""
    for level in tv.MASK_LEVELS:
        step = 2 ** (max(tv.MASK_LEVELS) - level)
        for x0, y0, x1, y1 in ([v // step for v in box] for box in boxes):
            for tx in range(x0 // 512, (x1 - 1) // 512 + 1):
                for ty in range(y0 // 512, (y1 - 1) // 512 + 1):
                    path = folder / "occlusion_files" / str(level) / f"{tx}_{ty}.png"
                    rgb = np.asarray(Image.open(path).convert("RGB"))
                    index = np.where(rgb[..., 0] > 127, 1, np.where(rgb[..., 2] > 127, 2, 0)).astype(np.uint8)
                    part = index[max(0, y0 - 512 * ty):max(0, y1 - 512 * ty), max(0, x0 - 512 * tx):max(0, x1 - 512 * tx)]
                    part[part == 0] = 2
                    tile = Image.frombytes("P", (index.shape[1], index.shape[0]), index.tobytes())
                    tile.putpalette([0, 0, 0, 255, 255, 255, 0, 0, 255, 0, 0, 0])
                    tile.save(path, format="PNG", bits=2)


@pytest.fixture(scope="module")
def masks(site, tmp_path_factory):  # noqa: F811
    """The site's own masks (plain), a copy with the two decks painted in (painted), and the description."""
    plain = site.root / "output" / tv.DEFAULT_AREA / "overlays" / tv.DEFAULT_VERSION
    painted = tmp_path_factory.mktemp("decks") / "overlay"
    shutil.copytree(plain, painted)
    _paint(painted, [ROAD, RAILWAY])
    return SimpleNamespace(plain=plain, painted=painted, info=json.loads((plain / "occlusion.json").read_text()))


def _page(open_page, masks, url, *, under=PLACES, tiles="painted", vehicles=None, shown=None, **window):  # noqa: F811
    """The page at `url` with a train car standing half under the road's deck and half on the other one, a
    bus on the road's deck and a bus under the other deck. under: what the masks' description says of the
    decks (None: nothing, a description written before there were decks); tiles: which tiles are sent;
    shown: how many cars the layer draws, where that is not one a vehicle."""
    data = tv.feed(*(vehicles or [tv.vehicle("rr", "Media/Wawa", "T", TRAIN, cars=1), tv.vehicle("tv", "110", "B1", BUS_ON_ROAD),
                                  tv.vehicle("tv", "110", "B2", BUS_UNDER)]))
    info = {**masks.info, **({} if under is None else {"under": {"places": under}})}
    folder = getattr(masks, tiles)
    page = open_page("about:blank", wait=False, **window)
    page.route("**/output/live/vehicles.json", lambda route: route.fulfill(status=200, content_type="application/json", body=json.dumps(data)))
    page.route(f"**/overlays/{tv.DEFAULT_VERSION}/occlusion.json", lambda route: route.fulfill(status=200, content_type="application/json", body=json.dumps(info)))
    page.route(f"**/overlays/{tv.DEFAULT_VERSION}/occlusion_files/**", lambda route: route.fulfill(
        status=200, content_type="image/png", body=(folder / "occlusion_files" / "/".join(route.request.url.split("/")[-2:])).read_bytes()))
    page.goto(url)
    tv._wait(page)
    page.wait_for_function(f"({tv.VEHICLES})().length === {shown or len(data['vehicles'])}")
    return page


def _drawn(page, z, colour):
    """{vehicle id: what the layer shows of its sprite, by tests/test_viewer_crisp.py's count} once the
    mask's tiles are there (the bus under its deck has lost its middle), in the given colours."""
    found = {v["id"]: v for v in page.evaluate(tv.VEHICLES)}
    if "B2" in found:
        page.wait_for_function(f"({tv.PIXEL})({json.dumps([found['B2']['sx'], found['B2']['sy']])})[3] === 0")
    page.evaluate(crisp.FRAMES)
    return {vid: page.evaluate(crisp.DRAWN, [[v["sx"] - 24 * z - 2, v["sy"] - 12 * z - 2, v["sx"] + 24 * z + 2, v["sy"] + 12 * z + 2],
                                             [colour[v["kind"]]]]) for vid, v in found.items()}, found


def _alpha(page, vehicle, at, z=1):
    """What the layer shows at a map pixel, [r, g, b, alpha], reckoned from where it drew `vehicle`."""
    return page.evaluate(tv.PIXEL, [vehicle["sx"] + (at[0] - vehicle["x"]) * z, vehicle["sy"] + (at[1] - vehicle["y"]) * z])


def test_a_train_is_cut_at_the_decks_edge_and_a_bus_on_the_deck_is_whole(open_page, site, masks):  # noqa: F811
    page = _page(open_page, masks, crisp._link(site, TRAIN[0], TRACK, 1))
    drawn, found = _drawn(page, 1, {"rail": GREEN, "bus": BLUE})
    assert sorted((v["id"], v["kind"]) for v in found.values()) == [("B1", "bus"), ("B2", "bus"), ("T", "rail")]
    # The train car stands from x 3,522 to 3,570. Under the road's deck (to 3,540) it is gone, to the pixel
    # and with a hard edge; past it the car is whole, also where the other deck lies (3,552 on): a train
    # runs over that one, it is a bus's cover
    assert drawn["T"] == {"pure": (3570 - 3540) * 24, "mixed": 0, "soft": 0}, drawn["T"]
    train = found["T"]
    assert [_alpha(page, train, (x, TRACK))[3] for x in (3522, 3539, 3540, 3569)] == [0, 0, 255, 255]
    assert _alpha(page, train, (3560, TRACK))[:3] == GREEN
    assert [_alpha(page, train, (3530, TRACK + dy))[3] for dy in (-12, 0, 11)] == [0, 0, 0]      # over the car's whole height
    # A bus on the road's deck is not a train: nothing of it is erased
    assert drawn["B1"] == {"pure": BOX, "mixed": 0, "soft": 0}, drawn["B1"]
    # ... and a bus under the other deck has lost what lies under it (40 of its 48 px across)
    assert drawn["B2"] == {"pure": 8 * 24, "mixed": 0, "soft": 0}, drawn["B2"]
    assert page.seen.errors == [] and page.seen.bad == [] and page.seen.failed == []


def test_at_the_opening_zoom_a_deck_cuts_with_the_masks_own_level_and_a_hard_edge(open_page, site, masks):  # noqa: F811
    # The view half a screen px off the map's px lattice: a level drawn at its own size and smoothed would
    # leave half-erased px along the cut
    page = _page(open_page, masks, crisp._link(site, TRAIN[0] + 1, TRACK, 0.5))
    drawn, found = _drawn(page, 0.5, {"rail": GREEN, "bus": BLUE})
    assert crisp._mask_levels_asked(page) == {str(max(tv.MASK_LEVELS) - 1)}
    train = found["T"]
    row = [_alpha(page, train, (x, TRACK), 0.5)[3] for x in range(3524, 3568, 2)]
    assert set(row) == {0, 255} and row == sorted(row), f"the deck's cut is not one hard edge at the opening zoom: {row}"
    assert row.count(0) == 8 and row.count(255) == 14, row       # gone to x 3,540, there from then on
    assert 0.9 * BOX / 4 < sum(drawn["B1"].values()) <= BOX / 4 + 40 and sum(drawn["B2"].values()) < 0.3 * BOX / 4
    assert page.seen.errors == [] and page.seen.bad == [] and page.seen.failed == []


def test_vehicles_under_a_deck_lie_below_a_bus_that_drives_past_on_it(open_page, site, masks):  # noqa: F811
    # A bus 6 px higher on the screen than the train car it overlaps: by the order of the rows alone the
    # train would be drawn after it and over it. A train at a deck is under the bridge: the bus is on top.
    # (Only the road's deck is named here: the bus is under nothing)
    bus = (3558, TRACK - 6)
    page = _page(open_page, masks, crisp._link(site, TRAIN[0], TRACK, 1), under=PLACES[:1],
                 vehicles=[tv.vehicle("rr", "Media/Wawa", "T", TRAIN, cars=1), tv.vehicle("tv", "110", "B1", bus)])
    found = {v["id"]: v for v in page.evaluate(tv.VEHICLES)}
    page.wait_for_function(f"({tv.PIXEL})({json.dumps([found['T']['sx'] - 14, found['T']['sy']])})[3] === 0")   # the deck's tile is there
    assert _alpha(page, found["T"], (3560, TRACK))[:3] == BLUE and _alpha(page, found["T"], (3560, TRACK + 8))[:3] == GREEN
    assert page.seen.errors == [] and page.seen.bad == []


def _deck_is_there(page, train):
    """Until the tile that holds the road's deck is there: the train car has lost its pixel at map x 3,532."""
    page.wait_for_function(f"({tv.PIXEL})({json.dumps([train['sx'] + 3532 - train['x'], train['sy']])})[3] === 0")
    page.evaluate(crisp.FRAMES)


def test_two_vehicles_that_pass_under_a_deck_keep_the_order_of_their_rows(open_page, site, masks):  # noqa: F811
    # Two trains side by side at the station, the near one with its head car at the bridge: here a train
    # car at the deck and, beside it and 6 px higher on the screen, a vehicle that is not at the deck and
    # passes under it too. (A trolley: the test site's trains are all one green box, and which of two
    # green boxes lies on top cannot be seen; the deck is said to hide both kinds.) The rows say the car
    # lower on the screen is nearer and lies on top. Being at the deck must not put it below the other
    far = (3590, TRACK - 6)
    page = _page(open_page, masks, crisp._link(site, TRAIN[0], TRACK, 1), under=[{**PLACES[0], "kinds": ["rail", "trolley"]}],
                 vehicles=[tv.vehicle("rr", "Media/Wawa", "T", TRAIN, cars=1), tv.vehicle("tv", "D1", "D", far)])
    found = {v["id"]: v for v in page.evaluate(tv.VEHICLES)}
    assert found["D"]["kind"] == "trolley" and abs(found["D"]["x"] - far[0]) < 1 and abs(found["D"]["y"] - far[1]) < 1
    train = found["T"]
    _deck_is_there(page, train)
    # the two overlap from x 3,566 to 3,570: there the train car is drawn, the trolley around it
    assert _alpha(page, train, (3568, TRACK)) == GREEN + [255], "the car at the deck lies below the one beside it"
    assert _alpha(page, train, (3568, TRACK - 15)) == RED + [255] and _alpha(page, train, (3580, TRACK)) == RED + [255]
    # ... and the car at the deck is cut by it as ever, the other one whole
    assert [_alpha(page, train, (x, TRACK))[3] for x in (3539, 3540)] == [0, 255]
    box = [found["D"]["sx"] - 26, found["D"]["sy"] - 14, found["D"]["sx"] + 26, found["D"]["sy"] + 14]
    assert page.evaluate(crisp.DRAWN, [box, [RED]])["pure"] == BOX - (3570 - 3566) * (TRACK + 6 - (TRACK - 12))
    assert page.seen.errors == [] and page.seen.bad == []


def test_a_train_at_two_decks_at_once_is_cut_under_both(open_page, site, masks):  # noqa: F811
    # Two road bridges 12 px apart, both over the railway: the car that stands at both (x 3,522 to 3,570)
    # loses what lies under either (to 3,540, and from 3,552 on), not under the first one only
    both = [PLACES[0], {"name": "a second road over the railway", "kinds": ["rail"], "box": list(RAILWAY)}]
    page = _page(open_page, masks, crisp._link(site, TRAIN[0], TRACK, 1), under=both,
                 vehicles=[tv.vehicle("rr", "Media/Wawa", "T", TRAIN, cars=1), tv.vehicle("tv", "110", "B1", BUS_ON_ROAD)])
    _deck_is_there(page, next(v for v in page.evaluate(tv.VEHICLES) if v["id"] == "T"))
    drawn, found = _drawn(page, 1, {"rail": GREEN, "bus": BLUE})
    assert drawn["T"] == {"pure": (3552 - 3540) * 24, "mixed": 0, "soft": 0}, drawn["T"]
    assert [_alpha(page, found["T"], (x, TRACK))[3] for x in (3539, 3540, 3551, 3552)] == [0, 255, 255, 0]
    assert drawn["B1"] == {"pure": BOX, "mixed": 0, "soft": 0}, drawn["B1"]        # the bus on the first bridge
    assert page.seen.errors == [] and page.seen.bad == []


def test_of_a_train_of_two_cars_only_the_car_at_the_deck_is_cut(open_page, site, masks):  # noqa: F811
    # A train whose head car has passed the bridge and whose second car stands at it: both cars are drawn
    # with the vehicles under the deck, and the head car, which is at no deck, loses nothing
    page = _page(open_page, masks, crisp._link(site, TRAIN[0] + 30, TRACK, 1), under=PLACES[:1], shown=2,
                 vehicles=[tv.vehicle("rr", "Media/Wawa", "T", (TRAIN[0] + 54, TRACK), cars=2)])
    second, head = sorted(page.evaluate(tv.VEHICLES), key=lambda v: v["x"])
    assert (second["id"], head["id"]) == ("T", "T") and second["x"] - 24 < ROAD[2] < second["x"] + 24 < head["x"] - 24
    _deck_is_there(page, second)
    assert [_alpha(page, second, (x, TRACK + dy))[3] for x in (3530, 3539, 3540, 3560) for dy in (-10, 10)] == [0, 0, 0, 0, 255, 255, 255, 255]
    box = [head["sx"] - 26, head["sy"] - 14, head["sx"] + 26, head["sy"] + 14]
    assert page.evaluate(crisp.DRAWN, [box, [GREEN]]) == {"pure": BOX, "mixed": 0, "soft": 0}
    assert page.seen.errors == [] and page.seen.bad == []


def test_away_from_every_deck_the_rows_decide_as_ever(open_page, site, masks):  # noqa: F811
    # No vehicle is at the road's deck: a train car east of it and a bus 6 px higher on the screen that
    # overlaps it are drawn in the order of their rows, the car on top. Trains are below the others only
    # while one of them is at a deck
    car, bus = (3640, TRACK), (3652, TRACK - 6)
    page = _page(open_page, masks, crisp._link(site, car[0], TRACK, 1), under=PLACES[:1],
                 vehicles=[tv.vehicle("rr", "Media/Wawa", "T", car, cars=1), tv.vehicle("tv", "110", "B1", bus)])
    found = {v["id"]: v for v in page.evaluate(tv.VEHICLES)}
    page.wait_for_function("() => performance.getEntriesByType('resource').filter((e) => e.name.includes('/occlusion_files/')).length > 0")
    page.wait_for_timeout(300)
    page.evaluate(crisp.FRAMES)
    assert _alpha(page, found["T"], (3640, TRACK)) == GREEN + [255] and _alpha(page, found["T"], (3640, TRACK - 15)) == BLUE + [255]
    assert page.seen.errors == [] and page.seen.bad == []


@pytest.mark.parametrize("under, tiles", [
    (None, "painted"),                 # a description written before there were decks, with tiles that hold them
    (PLACES, "plain"),                 # a description that names decks, with tiles written before there were any
    ([], "painted"), ("a road", "painted"), ([None, {"kinds": "rail", "box": list(ROAD)}, {"kinds": ["rail"]}], "painted"),
])
def test_masks_of_before_and_descriptions_that_say_nothing_cut_nothing_and_fault_nothing(open_page, site, masks, under, tiles):  # noqa: F811
    page = _page(open_page, masks, crisp._link(site, TRAIN[0], TRACK, 1), under=under, tiles=tiles,
                 vehicles=[tv.vehicle("rr", "Media/Wawa", "T", TRAIN, cars=1), tv.vehicle("tv", "110", "B1", BUS_ON_ROAD)])
    for _ in range(3):
        page.evaluate(crisp.FRAMES)
    page.wait_for_function("() => performance.getEntriesByType('resource').filter((e) => e.name.includes('/occlusion_files/')).length > 0")
    page.wait_for_timeout(300)
    drawn, _ = _drawn(page, 1, {"rail": GREEN, "bus": BLUE})
    assert drawn == {"T": {"pure": BOX, "mixed": 0, "soft": 0}, "B1": {"pure": BOX, "mixed": 0, "soft": 0}}, drawn
    assert page.seen.errors == [] and page.seen.bad == [] and page.seen.failed == []
