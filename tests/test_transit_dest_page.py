"""Round VR3 in the page itself: a train whose destination no timetable lists is drawn on the track of
its direction (viewer/transit.js hands the report's words to viewer/transit_core.js snap, as since round VR1).

tests/test_transit_dest.py holds the rules and the build; this holds that the page uses them with a route
file that says "*" for the direction that runs on, and reads a file that does not say so as before. The
site, the browser and the made-up feed are tests/test_viewer.py's, the page with its route files
tests/test_transit_way_page.py's.
"""

from test_transit_way_page import TWO_TRACKS, _page
from test_viewer import VEHICLES, browser, feed, open_page, site, vehicle  # noqa: F401  (browser, open_page, site: fixtures)

# The test site's railway as this round's build writes it (tests/test_transit_way_page.py TWO_TRACKS is
# the same place as round VR1 wrote it)
TRACKS_THAT_SAY = {"route": "MED", "shapes": [
    {"id": "out", "pts": [4400, 3000, 2600, 3000], "tunnels": [], "dir": "1", "to": ["Elwyn", "Media", "Wawa"]},
    {"id": "in", "pts": [2600, 3009, 4400, 3009], "tunnels": [], "dir": "0",
     "to": ["*", "Center City Philadelphia", "Doylestown", "Norristown Transit Center"]}]}


def test_in_the_page_a_train_is_drawn_on_the_track_of_a_destination_no_timetable_lists(open_page, site):  # noqa: F811
    # Three trains, each reported 2 px from the OTHER direction's track: the real "Norristown TC" of
    # Nov. 27, a far end the timetable does not list, and a train that ends short of the line's end
    trains = (vehicle("rr", "Media/Wawa", 3282, (3300, 3002), dest="Norristown TC", cars=2),
              vehicle("rr", "Media/Wawa", 3600, (3500, 3002), dest="North Wales", cars=2),
              vehicle("rr", "Media/Wawa", 5303, (3700, 3007), dest="Elwyn", cars=2))
    page = _page(open_page, site, feed(*trains), (3500, 3004), {"MED": TRACKS_THAT_SAY})
    page.wait_for_function(f"({VEHICLES})().length === 6")
    cars = page.evaluate(VEHICLES)
    ys = lambda vid: {c["y"] for c in cars if c["id"] == vid}
    assert (ys("3282"), ys("3600"), ys("5303")) == ({3009}, {3009}, {3000})
    assert page.seen.errors == [] and page.seen.bad == []
    # With the route file of round VR1 the same three: the short form is read now, the other two decide
    # nothing (the file does not say so) and take the nearer track, as they did
    page = _page(open_page, site, feed(*trains), (3500, 3004), {"MED": {**TWO_TRACKS, "shapes": [
        TWO_TRACKS["shapes"][0], {**TWO_TRACKS["shapes"][1], "to": ["Center City Philadelphia", "Norristown Transit Center"]}]}})
    page.wait_for_function(f"({VEHICLES})().length === 6")
    cars = page.evaluate(VEHICLES)
    assert (ys("3282"), ys("3600"), ys("5303")) == ({3009}, {3000}, {3009})
    assert page.seen.errors == [] and page.seen.bad == []
