"""Round VR4 in the page itself: a vehicle the feed reports on the trolley's route with a bus's number is
drawn as a bus, on the shapes of the bus route routes.json names for that line (viewer/transit.js routeOf;
viewer/transit_core.js numberedFrom), and a bus that stands where that route turns round is drawn
(viewer/transit.js routeShapes tells a bus route's shapes the outline of drawn ground; transit_core.js
trackCars).

tests/test_transit_shuttle.py holds the rules; this holds that the page uses them: the feed's record
[src, route, id, lon, lat, heading, late, dest, ts, cars] is read as before, and its `id` decides, where
routes.json says so of the record's route, which route's file, kind and sprite the vehicle is drawn by.
The site, the browser and the made-up feed are tests/test_viewer.py's; the page helpers are
tests/test_transit_way_page.py's.
"""

import json

import pytest

import viewer_site as vs
from test_transit_way_page import _then
from test_viewer import (DEFAULT_AREA, GTFS, MOVING, PIXEL, SPRITE, VEHICLES, _cut, _live, _on_screen, browser, feed, open_page,  # noqa: F401
                         site, vehicle)

# The bus route of the trolley's line on the test site, 33 px above the trolley's two shapes (y 2823 and 2829): it
# comes in westward along y 2776, turns and ends heading east at (3200, 2790), in the middle of drawn ground,
# where the shape that runs back out begins. Neither shape says which way it leads (no bus shape does)
SHUTTLE = {"route": "D1_BUS", "shapes": [
    {"id": "in", "pts": [4400, 2776, 3000, 2776, 3000, 2790, 3200, 2790], "tunnels": []},
    {"id": "out", "pts": [3200, 2790, 4400, 2790], "tunnels": []}]}
# A bus route that comes in at the outline of drawn ground (the test site's top side, y 0)
FROM_THE_EDGE = {"route": "110", "shapes": [{"id": "edge", "pts": [3500, 0, 3500, 900], "tunnels": []}]}
# ... and a second shape of that route, which begins in the middle of drawn ground (round VR5: no trolley route's
# entry names route 110, and a bus that stands where ITS shape begins is drawn all the same)
FROM_INSIDE = {"id": "inside", "pts": [3600, 1500, 3600, 2300], "tunnels": []}
BUS_ROUTE = {"kind": "bus", "color": "#DC2E6B", "name": "Route 101 Bus", "short": "D1 Bus"}
EAST, WEST = 144, 324          # the test site's camera: a heading of 144 runs east along a street, 324 west
FACES = """() => Object.fromEntries((document.querySelector('.transit-layer')?.transitItems ?? []).map((it) => [it.v.id, it.sprite.bearing]))"""
RED, BLUE = [*SPRITE["trolley"], 255], [*SPRITE["bus"], 255]       # the test site's trolley and its bus


def _index(site, bus={"route": "D1_BUS", "from": 1000}, bus_route=True):  # noqa: B006
    """The test site's routes.json as this round's build would write it for a map that has the bus route: the
    route D1_BUS, and in the trolley route's entry which bus route its buses run and from which number on."""
    index = json.loads((site.root / "output" / DEFAULT_AREA / "transit" / GTFS / "routes.json").read_text())
    if bus_route:
        index["routes"]["D1_BUS"] = dict(BUS_ROUTE)
    if bus is not None:
        index["routes"]["D1"]["bus"] = bus
    return index


def _page(open_page, site, report, at, index=None, files=None, z=1, **options):  # noqa: F811
    """The page of the cut with vehicle files, looking at map px `at`, with `report` as the feed's file,
    `index` as routes.json (None: the site's own) and `files` ({route: its file, or a status}) answered here."""
    page = _live(open_page, "about:blank", vehicles=report, wait=False, **options)
    answer = lambda body: lambda route: (route.fulfill(status=body, content_type="text/plain", body="nothing here") if isinstance(body, int)
                                         else route.fulfill(status=200, content_type="application/json", body=json.dumps(body)))
    if index is not None:
        page.route("**/routes.json", answer(index))
    for rid, body in (files or {}).items():
        page.route(f"**/routes/{rid}.json", answer(body))
    page.goto(_cut(site, at=at, z=z))
    vs.wait_for_map(page)
    page.wait_for_function("document.getElementById('transit-status').textContent.includes('on the map')")
    return page


def _drawn(page):
    """{id: (kind, x, y)} of what the layer drew, to the map px (a report's place is given to a third of a px)."""
    return {c["id"]: (c["kind"], round(c["x"]), round(c["y"])) for c in page.evaluate(VEHICLES)}


def _asked(page, rid):
    return [u for u in page.seen.requests if f"/routes/{rid}.json" in u]


def test_a_vehicle_of_the_trolleys_route_with_a_buss_number_is_drawn_as_a_bus_on_the_bus_routes_shapes(open_page, site):  # noqa: F811
    at = (3400, 2800)
    report = feed(
        # 10 px from the bus route's shape that runs east and 23 px from the trolley's: a bus by its number
        vehicle("tv", "D1", 3684, (3500, 2800), heading=EAST, late=9, dest="69th St Transit Center"),
        # 4 px from that shape and 10 px from the one that runs west, heading west: a bus's rule, the shape of its heading
        vehicle("tv", "D1", 3702, (3650, 2786), heading=WEST, dest="Media"),
        # the trolleys of that answer, numbers below the limit, and what is no number at all: on the trolley's track
        vehicle("tv", "D1", 125, (3300, 2800), heading=EAST, dest="69th St Transit Center"),
        vehicle("tv", "D1", "0999", (3200, 2800), heading=EAST, dest="69th St Transit Center"),
        vehicle("tv", "D1", "3684a", (3100, 2800), heading=EAST, dest="69th St Transit Center"),
        vehicle("tv", "D1", "", (3000, 2800), heading=EAST, dest="69th St Transit Center"),
        # (round VR5) what Number() would read as 3684 and as 1000 and the page's own rule does not: a blank before
        # the digits, a power of ten. A page that told a bus by Number(id) >= from drew these two as buses
        vehicle("tv", "D1", " 3684", (3400, 2800), heading=EAST, dest="69th St Transit Center"),
        vehicle("tv", "D1", "1e3", (3600, 2800), heading=EAST, dest="69th St Transit Center"),
        # a bus of a bus route: its route's, whatever the file says in that route's entry (only a trolley route's counts)
        vehicle("tv", "110", 3459, (3300, 2504), heading=EAST))
    index = _index(site)
    index["routes"]["110"]["bus"] = {"route": "D1_BUS", "from": 1000}
    page = _page(open_page, site, report, at, index, {"D1_BUS": SHUTTLE})
    page.wait_for_function(f"({VEHICLES})().length === 9")
    # From its first report on: the bus route's file was read before the first frame
    assert _drawn(page) == {"3684": ("bus", 3500, 2790), "3702": ("bus", 3650, 2776), "125": ("trolley", 3300, 2823),
                            "0999": ("trolley", 3200, 2823), "3684a": ("trolley", 3100, 2823), "": ("trolley", 3000, 2823),
                            " 3684": ("trolley", 3400, 2823), "1e3": ("trolley", 3600, 2823), "3459": ("bus", 3300, 2500)}
    faces = page.evaluate(FACES)
    assert faces["3684"] == 180 and faces["3702"] == 0  # each bus faces the way it reports (of the site's four pictures)
    # The bus's picture, not the trolley's
    page.wait_for_function(f"({PIXEL})({json.dumps(_on_screen(3500, 2790, at))})[3] === 255")
    assert page.evaluate(PIXEL, _on_screen(3500, 2790, at)) == BLUE and page.evaluate(PIXEL, _on_screen(3650, 2776, at)) == BLUE
    assert page.evaluate(PIXEL, _on_screen(3300, 2823, at)) == RED
    assert page.evaluate(PIXEL, _on_screen(3400, 2823, at)) == RED and page.evaluate(PIXEL, _on_screen(3600, 2823, at)) == RED
    # A tap says a bus, of the route the feed names
    tip = page.locator(".transit-tip")
    page.mouse.click(*_on_screen(3500, 2790, at))
    page.wait_for_selector(".transit-tip:not([hidden])")
    assert tip.text_content() == "Route D1 bus to 69th St Transit Center, 9 min. late"
    page.mouse.click(*_on_screen(3300, 2823, at))
    page.wait_for_function("document.querySelector('.transit-tip').textContent.includes('trolley')")
    assert tip.text_content() == "Route D1 trolley to 69th St Transit Center, on time"
    assert page.locator("#transit-status").text_content().startswith("Nine SEPTA vehicles on the map;")
    assert len(_asked(page, "D1_BUS")) == 1 and len(_asked(page, "D1")) == 1
    # It stands, then drives on: it stays the bus it is, on its shape (a bus keeps to no track and has no `way`)
    bus = lambda at_, heading: vehicle("tv", "D1", 3684, at_, heading=heading, late=9, dest="69th St Transit Center")
    _then(page, report, 1, bus((3504, 2803), None))
    assert _drawn(page) == {"3684": ("bus", 3504, 2790)}
    _then(page, report, 2, bus((3620, 2794), EAST))
    assert _drawn(page) == {"3684": ("bus", 3620, 2790)}
    assert page.evaluate("document.querySelector('.transit-layer').transitItems[0].v.way") is None
    assert page.seen.errors == [] and page.seen.bad == []


@pytest.mark.parametrize("said", ["nothing (a file of before this round)", "nothing, though the bus route is on the map", "a route that is none of the file",
                                  "a route that is no bus route", "no number", "a limit above the bus's number"])
def test_where_routes_json_names_no_bus_route_for_the_trolleys_route_everything_is_as_it_was(open_page, site, said):  # noqa: F811
    index = {"nothing (a file of before this round)": None,
             "nothing, though the bus route is on the map": _index(site, bus=None),
             "a route that is none of the file": _index(site, bus={"route": "D1_BUS", "from": 1000}, bus_route=False),
             "a route that is no bus route": _index(site, bus={"route": "MED", "from": 1000}),
             "no number": _index(site, bus={"route": "D1_BUS"}),
             "a limit above the bus's number": _index(site, bus={"route": "D1_BUS", "from": 4000})}[said]
    at = (3400, 2800)
    report = feed(vehicle("tv", "D1", 3684, (3500, 2800), heading=EAST, late=9, dest="69th St Transit Center"),
                  vehicle("tv", "110", 7, (3300, 2504), heading=EAST))
    page = _page(open_page, site, report, at, index, {"D1_BUS": SHUTTLE})
    page.wait_for_function(f"({VEHICLES})().length === 2")
    # A trolley on the trolley's shape, as the page drew every vehicle of that route before
    assert _drawn(page) == {"3684": ("trolley", 3500, 2823), "7": ("bus", 3300, 2500)}
    page.wait_for_function(f"({PIXEL})({json.dumps(_on_screen(3500, 2823, at))})[3] === 255")
    assert page.evaluate(PIXEL, _on_screen(3500, 2823, at)) == RED
    assert _asked(page, "D1_BUS") == []  # ... and the bus route's file is not asked for
    assert page.seen.errors == [] and page.seen.bad == []


@pytest.mark.parametrize("answer", [404, {"route": "D1_BUS", "shapes": []}, {"route": "D1_BUS"}, "not a route file"])
def test_a_bus_route_whose_file_cannot_be_read_leaves_the_bus_a_bus_and_the_other_vehicles_where_they_are(open_page, site, answer):  # noqa: F811
    at = (3400, 2800)
    report = feed(vehicle("tv", "D1", 3684, (3500, 2800), heading=EAST, late=9, dest="69th St Transit Center"),
                  vehicle("tv", "D1", 125, (3300, 2800), heading=EAST, dest="69th St Transit Center"),
                  vehicle("tv", "110", 7, (3300, 2504), heading=EAST),
                  vehicle("rr", "Media/Wawa", 3723, (3400, 3000), dest="Wawa", cars=2))
    page = _page(open_page, site, report, at, _index(site), {"D1_BUS": answer})
    page.wait_for_function(f"({VEHICLES})().length === 5")
    drawn = _drawn(page)
    # Its number says that it is a bus whatever the file: the bus's picture at its reported place, facing its
    # heading, as a bus of any route without shapes is drawn. It is not laid on the trolley's track
    assert drawn["3684"][0] == "bus" and drawn["3684"][1:] == pytest.approx((3500, 2800), abs=1)
    assert page.evaluate(FACES)["3684"] == 180
    page.wait_for_function(f"({PIXEL})({json.dumps(_on_screen(3500, 2800, at))})[3] === 255")
    assert page.evaluate(PIXEL, _on_screen(3500, 2800, at)) == BLUE
    # ... and no other vehicle of that answer is lost
    assert drawn["125"] == ("trolley", 3300, 2823) and drawn["7"] == ("bus", 3300, 2500) and drawn["3723"][0] == "rail"
    assert page.locator("#transit-status").text_content().startswith("Four SEPTA vehicles on the map;")
    page.mouse.click(*_on_screen(3500, 2800, at))
    page.wait_for_selector(".transit-tip:not([hidden])")
    assert page.locator(".transit-tip").text_content() == "Route D1 bus to 69th St Transit Center, 9 min. late"
    # The next answer is read as well
    _then(page, report, 1, vehicle("tv", "D1", 3684, (3560, 2797), heading=EAST, late=9, dest="69th St Transit Center"),
          vehicle("tv", "D1", 125, (3340, 2800), heading=EAST, dest="69th St Transit Center"))
    assert _drawn(page)["125"] == ("trolley", 3340, 2823) and _drawn(page)["3684"][0] == "bus"
    assert page.seen.errors == []
    assert [status for status, _ in page.seen.bad] == ([404] if answer == 404 else [])


def test_a_bus_that_stands_where_its_route_turns_round_is_drawn_and_one_at_the_maps_edge_comes_in_as_before(open_page, site):  # noqa: F811
    # The whole town in the window (a quarter of the map's size): the place where the bus route turns round, in the
    # middle of drawn ground, and the place where route 110's shape comes in at the outline
    at, z = (3400, 1400), 0.25
    report = feed(
        # 5 px past the start of the shape that leads out (a bus is 51 px long on this site): its rear axle would lie
        # 10 px before the shape's start. Before, it was not drawn at all
        vehicle("tv", "D1", 3684, (3205, 2792), heading=EAST, dest="69th St Transit Center"),
        # 3 px before the end of the shape that comes in: before, drawn 9 px short of its place
        vehicle("tv", "D1", 3690, (3197, 2788), heading=EAST, dest="69th St Transit Center"),
        # the same under the bus route's own name (the feed never used it)
        vehicle("tv", "D1_BUS", 3700, (3212, 2789), heading=EAST, dest="69th St Transit Center"),
        # 5 px past the start of a shape that begins on the outline: a bus that is coming onto the map, as before
        vehicle("tv", "110", 8, (3500, 5), heading=234),
        vehicle("tv", "110", 9, (3500, 40), heading=234),
        # (round VR5) a bus of route 110, which no trolley route's entry names, 5 px past the start of a shape that
        # begins in the middle of drawn ground: drawn at its place, as the bus of the trolley's line is. A page that
        # told the outline of drawn ground only to the bus route a trolley's entry names did not draw it
        vehicle("tv", "110", 10, (3600, 1505), heading=234),
        # a TROLLEY 5 px past the start of a shape that says nothing of its direction (the test site's own file, as
        # the published route files are): not a bus's shape, so as before, though it begins inside drawn ground
        vehicle("tv", "D1", 125, (2605, 2824), heading=EAST, dest="69th St Transit Center"))
    route_110 = {**FROM_THE_EDGE, "shapes": FROM_THE_EDGE["shapes"] + [FROM_INSIDE]}
    page = _page(open_page, site, report, at, _index(site), {"D1_BUS": SHUTTLE, "110": route_110}, z=z)
    page.wait_for_function(f"({VEHICLES})().length >= 4")      # one answer's vehicles are drawn in one frame
    assert _drawn(page) == {"3684": ("bus", 3205, 2790), "3690": ("bus", 3197, 2790), "3700": ("bus", 3212, 2790), "9": ("bus", 3500, 40),
                            "10": ("bus", 3600, 1505)}
    assert page.evaluate(FACES) == {"3684": 180, "3690": 180, "3700": 180, "9": 270, "10": 270}     # east along its street; route 110's buses down theirs
    # The status line counted the bus that was not drawn, and counts the one at the edge that is not drawn yet
    assert page.locator("#transit-status").text_content().startswith("Seven SEPTA vehicles on the map;")
    # The bus at the edge comes in: drawn once its rear axle is on the map
    _then(page, report, 1, vehicle("tv", "110", 8, (3500, 30), heading=234), vehicle("tv", "D1", 3684, (3206, 2791), heading=None, dest="69th St Transit Center"))
    assert _drawn(page) == {"3684": ("bus", 3206, 2790), "8": ("bus", 3500, 30)}
    assert page.seen.errors == [] and page.seen.bad == []
