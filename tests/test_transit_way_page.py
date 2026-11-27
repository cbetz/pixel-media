"""Round VR1 in the page itself: viewer/transit.js hands a report's words to the snapping
(viewer/transit_core.js snap), so a train or a trolley is drawn on the track of its direction.

tests/test_transit_way.py holds the rules; this holds that the page uses them: the feed's record
[src, route, id, lon, lat, heading, late, dest, ts, cars] is read as before, its `dest` and `heading`
decide the shape where the route file says which way its shapes lead, and nothing changes where it
does not. The site, the browser and the made-up feed are tests/test_viewer.py's.
"""

import json
import math
import time

import pytest

import viewer_site as vs
from test_viewer import GROUND_TO_PX, MOVING, READ_NOW, VEHICLES, _cut, _live, browser, feed, open_page, site, vehicle  # noqa: F401

# The test site's railway (one shape along y 3000) as a build of round VR1 writes it: each direction on
# its own track, 9 px apart, and each shape says which way it leads
TWO_TRACKS = {"route": "MED", "shapes": [
    {"id": "out", "pts": [4400, 3000, 2600, 3000], "tunnels": [], "dir": "1", "to": ["Media", "Wawa"]},
    {"id": "in", "pts": [2600, 3009, 4400, 3009], "tunnels": [], "dir": "0", "to": ["Center City Philadelphia", "Doylestown"]}]}
# ... and its trolley's two shapes, 6 px apart as the site has them
TROLLEY = {"route": "D1", "shapes": [
    {"id": "east", "pts": [2600, 2823, 4400, 2823], "tunnels": [], "dir": "1", "to": ["69th St Transit Center"]},
    {"id": "west", "pts": [4400, 2829, 2600, 2829], "tunnels": [], "dir": "0", "to": ["Media"]}]}
# A bus route's file never says which way its shapes lead (scripts/35_build_transit.py). One that did:
# two shapes 6 px apart on the test site's bus street
BUS_THAT_SAYS = {"route": "110", "shapes": [
    {"id": "bus-east", "pts": [3000, 2500, 4200, 2500], "tunnels": [], "dir": "1", "to": ["Springfield"]},
    {"id": "bus-west", "pts": [4200, 2506, 3000, 2506], "tunnels": [], "dir": "0", "to": ["Media"]}]}
# The trolley's one track where it ENDS inside the map (the west end of the line, at x 3000): the shape
# that leads in ends there, the one that leads out begins there
TRACK_END = {"route": "D1", "shapes": [
    {"id": "west", "pts": [4400, 2826, 3000, 2826], "tunnels": [], "dir": "0", "to": ["Media"]},
    {"id": "east", "pts": [3000, 2826, 4400, 2826], "tunnels": [], "dir": "1", "to": ["69th St Transit Center"]}]}
# Half the length of the test site's vehicles (15 m: tests/test_viewer.py write_layers) in map px along x
HALF_CAR = 7.5 * abs(GROUND_TO_PX[0][0] * GROUND_TO_PX[1][1] - GROUND_TO_PX[0][1] * GROUND_TO_PX[1][0]) / math.hypot(GROUND_TO_PX[1][1], GROUND_TO_PX[1][0])
# The page's clock, to be pushed on: a move of 15 s is then at its end at once (set before the page loads)
SKEW = "(() => { const real = performance.now.bind(performance); window.__skew = 0; performance.now = () => real() + window.__skew; })()"


def _page(open_page, site, report, at, files, clock=False, **options):  # noqa: F811
    """The page of the cut with vehicle files, looking at map px `at`, with `files` ({route: its file})
    answered here and `report` as the feed's file. clock: the page's clock can be pushed on (_then)."""
    page = _live(open_page, "about:blank", vehicles=report, wait=False, **options)
    if clock:
        page.add_init_script(SKEW)
    answer = lambda body: lambda route: route.fulfill(status=200, content_type="application/json", body=json.dumps(body))
    for rid, body in files.items():
        page.route(f"**/routes/{rid}.json", answer(body))
    page.goto(_cut(site, at=at))
    vs.wait_for_map(page)
    page.wait_for_function("document.getElementById('transit-status').textContent.includes('on the map')")
    return page


def _next(page, report, *records):
    """The feed's next file: `records`, 15 s later. Returns what is drawn once the page has read it."""
    later = int(time.time()) + 15
    page.live["vehicles"] = {"fetched": report["fetched"] + 15, "vehicles": [r[:8] + [later] + r[9:] for r in records]}
    page.evaluate(READ_NOW)
    page.wait_for_function(f"({VEHICLES})().length > 0 && ({VEHICLES})().every((v) => v.ts === {later})")
    return page.evaluate(VEHICLES)


def _then(page, report, step, *records, glide=False, drawn=True):
    """The feed's file number `step` after `report` (15 s apart): `records`. Returns what is drawn once the
    page has read it; glide: once the 15 s of its moves have passed as well (a page opened with clock=True);
    drawn=False: a file after which nothing is expected on the layer."""
    ts = report["vehicles"][0][8] + 15 * step
    page.live["vehicles"] = {"fetched": report["fetched"] + 15 * step, "vehicles": [r[:8] + [ts] + r[9:] for r in records]}
    page.evaluate(READ_NOW)
    if drawn:
        page.wait_for_function(f"({VEHICLES})().length > 0 && ({VEHICLES})().every((v) => v.ts === {ts})")
    if glide:
        page.evaluate("() => { window.__skew += 15100; }")
        page.wait_for_timeout(150)
    return page.evaluate(VEHICLES)


def test_a_train_is_drawn_on_the_track_its_destination_names_and_stays_there(open_page, site):  # noqa: F811
    # Two trains reported between the tracks, each nearer the OTHER direction's track
    report = feed(vehicle("rr", "Media/Wawa", 3500, (3300, 3002), dest="Doylestown", cars=2),
                  vehicle("rr", "Media/Wawa", 3723, (3700, 3007), dest="Wawa", cars=2))
    page = _page(open_page, site, report, (3500, 3004), {"MED": TWO_TRACKS})
    page.wait_for_function(f"({VEHICLES})().length === 4")
    cars = page.evaluate(VEHICLES)
    assert {c["y"] for c in cars if c["id"] == "3500"} == {3009} and {c["y"] for c in cars if c["id"] == "3723"} == {3000}
    # Its cars lie behind it on its own track: the inbound train's to the west, the outbound one's to the east
    assert max(c["x"] for c in cars if c["id"] == "3500") == pytest.approx(3300, abs=0.5)
    assert min(c["x"] for c in cars if c["id"] == "3723") == pytest.approx(3700, abs=0.5)
    # The next reports are off by 10 m, across the other track and back along it: each train keeps its track
    cars = _next(page, report, vehicle("rr", "Media/Wawa", 3500, (3270, 2996), dest="Doylestown", cars=2),
                 vehicle("rr", "Media/Wawa", 3723, (3730, 3014), dest="Wawa", cars=2))
    assert {c["y"] for c in cars if c["id"] == "3500"} == {3009} and {c["y"] for c in cars if c["id"] == "3723"} == {3000}
    assert page.locator("#transit-status").text_content().startswith("Two SEPTA vehicles on the map;")
    assert page.seen.errors == [] and page.seen.bad == []


def test_a_train_that_is_reported_behind_itself_holds_still_on_its_track(open_page, site):  # noqa: F811
    # Motion allowed: a report 30 px behind the train (9 m) and across the other track does not send it
    # back, onto the other track or round
    report = feed(vehicle("rr", "Media/Wawa", 3500, (3300, 3002), dest="Doylestown", cars=2))
    page = _page(open_page, site, report, (3500, 3004), {"MED": TWO_TRACKS}, **MOVING)
    page.wait_for_function(f"({VEHICLES})().length === 2")
    cars = _next(page, report, vehicle("rr", "Media/Wawa", 3500, (3270, 2996), dest="Doylestown", cars=2))
    page.wait_for_timeout(600)
    cars = page.evaluate(VEHICLES)
    assert {c["y"] for c in cars} == {3009} and max(c["x"] for c in cars) == pytest.approx(3300, abs=0.5)
    assert page.seen.errors == []


def test_a_trolley_takes_the_shape_of_its_destination_and_a_bus_its_nearest_as_before(open_page, site):  # noqa: F811
    # Reported 2 px from the eastbound shape and 4 px from the westbound one, bound for Media (west), with a
    # heading that lies across the street: the destination decides
    report = feed(vehicle("tv", "D1", 101, (3500, 2825), heading=54, dest="Media"),
                  vehicle("tv", "D1", 102, (3300, 2827), heading=54, dest="69th St Transit Center"),
                  # no destination, 2 px from the eastbound shape and 4 px from the westbound one: its heading (west)
                  vehicle("tv", "D1", 103, (3100, 2825), heading=324, dest=""),
                  # a bus 2 px from one shape of its route and 4 px from the other, which leads where it is
                  # bound and runs the way it is heading: a bus is given no direction, it takes the nearer
                  vehicle("tv", "110", 7, (3400, 2502), heading=324, dest="Media"))
    page = _page(open_page, site, report, (3400, 2700), {"D1": TROLLEY, "110": BUS_THAT_SAYS})
    page.wait_for_function(f"({VEHICLES})().length === 4")
    ys = {c["id"]: c["y"] for c in page.evaluate(VEHICLES)}
    assert ys == {"101": 2829, "102": 2823, "103": 2829, "7": 2500}
    assert page.seen.errors == [] and page.seen.bad == []


def test_with_route_files_of_before_the_mend_a_vehicle_is_put_where_it_was(open_page, site):  # noqa: F811
    # P6: the site's own files say nothing of directions (as the published ones). The trolley takes the
    # nearer of its two shapes whatever its destination, and the train its one track
    report = feed(vehicle("tv", "D1", 101, (3500, 2825), heading=54, dest="Media"),
                  vehicle("rr", "Media/Wawa", 3500, (3300, 3002), dest="Doylestown", cars=2))
    page = _page(open_page, site, report, (3400, 2900), {})
    page.wait_for_function(f"({VEHICLES})().length === 3")
    cars = page.evaluate(VEHICLES)
    assert {c["y"] for c in cars if c["id"] == "101"} == {2823} and {c["y"] for c in cars if c["id"] == "3500"} == {3000}
    assert page.seen.errors == [] and page.seen.bad == []


# --- round VR1, settled after the review -------------------------------------------------------

def test_a_trolley_standing_at_the_end_of_its_track_is_drawn_whatever_its_sign(open_page, site):  # noqa: F811
    # The HIGH of the review: once its sign named the other end of the line, a trolley standing at the track's
    # end was not drawn at all, and the status line still counted it. Three stand there: one reported 25 px
    # past the track's end with the new sign, one at the end with the new sign, one 8 px before it with the old
    report = feed(vehicle("tv", "D1", 201, (2975, 2828), heading=324, dest="69th St Transit Center"),
                  vehicle("tv", "D1", 202, (3000, 2826), heading=324, dest="69th St Transit Center"),
                  vehicle("tv", "D1", 203, (3008, 2825), heading=324, dest="Media"))
    page = _page(open_page, site, report, (3200, 2826), {"D1": TRACK_END})
    page.wait_for_function(f"({VEHICLES})().length === 3")
    cars = page.evaluate(VEHICLES)
    # each is one car with its whole length on the track: its middle half a car from the track's end
    assert sorted(c["id"] for c in cars) == ["201", "202", "203"]
    assert all(c["x"] == pytest.approx(3000 + HALF_CAR, abs=0.01) and c["y"] == 2826 for c in cars), cars
    assert page.locator("#transit-status").text_content().startswith("Three SEPTA vehicles on the map;")
    assert page.seen.errors == [] and page.seen.bad == []


def test_a_trolley_comes_in_stands_changes_its_sign_and_leaves_and_is_drawn_all_the_while(open_page, site):  # noqa: F811
    report = feed(vehicle("tv", "D1", 101, (3200, 2826), heading=324, dest="Media"))
    page = _page(open_page, site, report, (3200, 2826), {"D1": TRACK_END})
    page.wait_for_function(f"({VEHICLES})().length === 1")
    seen = [page.evaluate(VEHICLES)]
    for step, (at, heading, dest) in enumerate([((2990, 2827), 324, "Media"), ((2986, 2824), 324, "Media"),
                                                ((2992, 2825), 324, "69th St Transit Center"), ((2988, 2828), 144, "69th St Transit Center"),
                                                ((3100, 2826), 144, "69th St Transit Center")], start=1):
        seen.append(_then(page, report, step, vehicle("tv", "D1", 101, at, heading=heading, dest=dest)))
    assert [len(cars) for cars in seen] == [1] * 6
    # where it is reported, then four reports long at the track's end (whole on the track), then out again
    assert [cars[0]["x"] for cars in seen] == pytest.approx([3200, *[3000 + HALF_CAR] * 4, 3100], abs=0.5)
    assert [cars[0]["x"] for cars in seen[1:5]] == pytest.approx([3000 + HALF_CAR] * 4, abs=0.01)
    assert {cars[0]["y"] for cars in seen} == {2826}
    assert page.seen.errors == [] and page.seen.bad == []


def test_the_page_remembers_which_way_a_train_has_moved(open_page, site):  # noqa: F811
    # A train of no destination the timetable knows, first seen nearer the outbound track: put there. It runs
    # east: more than 60 m on, and then farther on still, it is an inbound train. Then it is reported
    # nearer the outbound track again and stays an inbound one: the page keeps what it knows of a vehicle
    # from report to report (viewer/transit.js hands the same memory to every snap)
    train = lambda at: vehicle("rr", "Media/Wawa", 3500, at, dest="Somewhere", cars=2)
    report = feed(train((3300, 3002)))
    page = _page(open_page, site, report, (3500, 3004), {"MED": TWO_TRACKS})
    page.wait_for_function(f"({VEHICLES})().length === 2")
    ys = [{c["y"] for c in page.evaluate(VEHICLES)}]
    for step, at in enumerate([(3550, 3002), (3800, 3002), (3810, 3001)], start=1):
        ys.append({c["y"] for c in _then(page, report, step, train(at))})
    assert ys == [{3000}, {3000}, {3009}, {3009}]
    assert page.seen.errors == [] and page.seen.bad == []


def test_one_report_far_ahead_of_a_standing_train_and_it_is_back_at_its_place_on_its_track(open_page, site):  # noqa: F811
    # The MEDIUM of the review, in the page with motion allowed: a train to Doylestown stands at x 3300; ONE
    # report has it 200 m (683 px) ahead. It glides there, holds through the next report and is put back with
    # the one after; it is on the inbound track facing east all the while (its lead car is its easternmost)
    train = lambda at: vehicle("rr", "Media/Wawa", 3500, at, dest="Doylestown", cars=2)
    report = feed(train((3300, 3007)))
    page = _page(open_page, site, report, (3600, 3004), {"MED": TWO_TRACKS}, clock=True, **MOVING)
    page.wait_for_function(f"({VEHICLES})().length === 2")
    seen = [_then(page, report, step, train(at), glide=True) for step, at in enumerate([(3983, 3007), (3302, 3007), (3303, 3007), (3304, 3007)], start=1)]
    assert [{c["y"] for c in cars} for cars in seen] == [{3009}] * 4
    assert [round(max(c["x"] for c in cars)) for cars in seen] == [3983, 3983, 3303, 3304]
    assert page.seen.errors == [] and page.seen.bad == []
