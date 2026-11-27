"""Round VR2 in the page itself: viewer/transit.js hands a bus's reported heading to the snapping
(viewer/transit_core.js snap), so a bus is drawn on the shape of its route that runs its way from its
first report on, and stays as it was put while it stands.

tests/test_transit_bus_heading.py holds the rule; this holds that the page uses it: the feed's record
[src, route, id, lon, lat, heading, late, dest, ts, cars] is read as before, and its `heading` decides
which of the two directions of a bus route a bus is first put on. The site, the browser and the made-up
feed are tests/test_viewer.py's; the page helpers are tests/test_transit_way_page.py's.
"""

import pytest

from test_transit_way_page import _page, _then
from test_viewer import MOVING, VEHICLES, browser, feed, open_page, site, vehicle  # noqa: F401

# The test site's bus street with both directions of the route on it, as a real route file has them: the
# eastbound shape along y 2500 and the westbound one 6 px below it, so that a test can tell from a drawn
# car's y which shape it is on. Neither says which way it leads (no bus shape does). With the site's camera a
# heading of 144 runs east along the street and one of 324 west; 54 lies across it
ONE_STREET = {"route": "110", "shapes": [
    {"id": "bus-east", "pts": [3000, 2500, 4200, 2500], "tunnels": []},
    {"id": "bus-west", "pts": [4200, 2506, 3000, 2506], "tunnels": []}]}
EAST, WEST, ACROSS = 144, 324, 54
# ... and what a car faces, of the test site's four pictures of a bus (0, 90, 180, 270): 180 when it runs east,
# 0 when it runs west
FACES = """() => Object.fromEntries((document.querySelector('.transit-layer')?.transitItems ?? []).map((it) => [it.v.id, it.sprite.bearing]))"""


def _ys(cars):
    return {c["id"]: c["y"] for c in cars}


def test_a_bus_is_drawn_on_the_shape_that_runs_the_way_it_reports_from_its_first_report(open_page, site):  # noqa: F811
    report = feed(
        # 1 px from the eastbound shape and 5 px from the westbound one, heading west: the westbound shape
        vehicle("tv", "110", 1, (3300, 2501), heading=WEST, dest="Penn State"),
        # 1 px from the westbound shape, heading east: the eastbound one
        vehicle("tv", "110", 2, (3500, 2505), heading=EAST, dest="69th St Transit Center"),
        # headings that say nothing (across the street, exactly 0, none at all): the nearer shape, as before
        vehicle("tv", "110", 3, (3700, 2501), heading=ACROSS),
        vehicle("tv", "110", 4, (3850, 2501), heading=0),      # 0 would speak against the eastbound shape
        vehicle("tv", "110", 5, (4000, 2505), heading=None))
    page = _page(open_page, site, report, (3600, 2600), {"110": ONE_STREET})
    page.wait_for_function(f"({VEHICLES})().length === 5")
    assert _ys(page.evaluate(VEHICLES)) == {"1": 2506, "2": 2500, "3": 2500, "4": 2500, "5": 2506}
    faces = page.evaluate(FACES)
    assert faces["1"] == 0 and faces["2"] == 180  # each faces the way it reports
    assert page.locator("#transit-status").text_content().startswith("Five SEPTA vehicles on the map;")
    assert page.seen.errors == [] and page.seen.bad == []


def test_a_bus_that_stands_stays_as_it_was_put_and_its_movement_turns_it_as_before(open_page, site):  # noqa: F811
    # Motion allowed. First seen heading west, 1 px from the eastbound shape: on the westbound one
    bus = lambda at, heading: vehicle("tv", "110", 7, at, heading=heading, dest="Penn State")
    report = feed(bus((3600, 2501), WEST))
    page = _page(open_page, site, report, (3600, 2600), {"110": ONE_STREET}, **MOVING)
    page.wait_for_function(f"({VEHICLES})().length === 1")
    seen = [_ys(page.evaluate(VEHICLES))["7"]]
    # It stands: reports a few px off, with the same heading, with none, with one that points the other way (a
    # heading that hangs): it stays on the westbound shape, facing west
    for step, (at, heading) in enumerate([((3604, 2500), WEST), ((3597, 2502), None), ((3602, 2501), EAST)], start=1):
        seen.append(_ys(_then(page, report, step, bus(at, heading)))["7"])
        assert page.evaluate(FACES)["7"] == 0
    assert seen == [2506] * 4
    # Then it is reported 120 px to the east, a step backward on the westbound shape: its movement says that it
    # runs east, whatever its heading still says, and it is put on the eastbound shape as before the mend
    cars = _then(page, report, 4, bus((3720, 2504), WEST))
    assert _ys(cars)["7"] == 2500 and page.evaluate(FACES)["7"] == 180
    assert page.seen.errors == [] and page.seen.bad == []


def test_a_bus_that_comes_onto_its_route_is_put_by_its_heading_and_one_off_it_faces_it(open_page, site):  # noqa: F811
    # 150 px off its route (a detour): drawn where it is reported, facing its heading, as before
    bus = lambda at, heading: vehicle("tv", "110", 9, at, heading=heading, dest="69th St Transit Center")
    report = feed(bus((3600, 2350), EAST))
    page = _page(open_page, site, report, (3600, 2500), {"110": ONE_STREET})
    page.wait_for_function(f"({VEHICLES})().length === 1")
    car = page.evaluate(VEHICLES)[0]
    assert (car["x"], car["y"]) == pytest.approx((3600, 2350), abs=1) and page.evaluate(FACES)["9"] == 180
    # It comes back onto its route nearer the westbound shape, heading east: the eastbound one
    assert _ys(_then(page, report, 1, bus((3700, 2505), EAST)))["9"] == 2500
    assert page.seen.errors == [] and page.seen.bad == []
