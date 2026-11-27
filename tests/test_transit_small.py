"""Round VR4, lane SMALL: three small notes of the reviews of Nov. 27, 2026, in the rules by which a train or
a trolley is put on the track of its direction (viewer/transit_core.js boundFor, plain, words, wayOf) and in
the page.

- A destination too short to be a place. Since round VR3 a destination that no shape of the route names
  leads the way whose list holds "*" (the direction that runs on: tests/test_transit_dest.py). A text of
  fewer than four letters or digits ("N/A", "TBD", "0", "101", "Med") is no place anybody could read: it
  decides nothing, as before that round, and the nearer track is taken. Every text the feed has given
  decides as it did (the shortest: "Wawa").
- A text that flickers. What the page remembers of a vehicle was forgotten whenever its destination's text
  changed, also between two texts that decide nothing: a train first put on the wrong track whose text
  was null in one report and "" in the next was never turned by where it ran. Now a new text is a new
  errand only where the old one or the new one decides a direction.
- A destination that is no text. A list, a number, true or an object in the place of the text was made
  into one: ["Wawa"] led to Wawa, 1015 led the way that runs on, and an object whose toString is no
  function threw inside snap(), which cost the page every vehicle of that answer. Anything that is not a
  text is now an empty one.

The rules run in Chromium as in tests/test_transit_way.py and tests/test_transit_dest.py, whose tracks and
runs are used here; in this file they run in a page of the page tests' own browser (tests/test_viewer.py
browser: one Playwright a module), so that the last test can open the page itself.
"""

import pytest

from test_transit_dest import SAYS
from test_transit_dest_page import TRACKS_THAT_SAY
from test_transit_viewer import CORE, A
from test_transit_way import M_PER_PX, TRACKS
from test_transit_way_page import _page
from test_viewer import VEHICLES, browser, feed, open_page, site, vehicle  # noqa: F401  (browser, open_page, site: fixtures)

NAMES = "prepareShape, snap, positionOf, planMove, motionAt, onRoute, invert2, RAIL_SNAP_PX, MAX_SNAP_PX, leadsTo"


@pytest.fixture(scope="module")
def js(browser):  # noqa: F811
    page = browser.new_page()
    page.set_content("<html></html>")
    page.add_script_tag(content=f"{CORE.read_text()}\nwindow.T = {{ {NAMES} }}; window.__ready = true;", type="module")
    page.wait_for_function("window.__ready === true")
    yield lambda expr, arg=None: page.evaluate(f"(arg) => {{ const T = window.T; {expr} }}", arg)
    page.context.close()


def _old(js, body, **arg):
    """With tests/test_transit_way.py's tracks: `out` and `inb`, a route file that does not say "*"."""
    return js(TRACKS + body, {"A": A, **arg})


def _says(js, body, **arg):
    """With tests/test_transit_dest.py's as well: `outS` and `inS`, whose inbound list holds "*"."""
    return js(SAYS + body, {"A": A, **arg})


# Each text asked of a train first seen 2 px from the outbound track and of one 2 px from the inbound track
BOTH = "return arg.dests.map((d) => [first([outS, inS], railS, 1002, d), first([outS, inS], railS, 1007, d)]);"
NEARER = ["OUT", "IN"]   # nothing is decided: the nearer track
px = lambda meters: meters / M_PER_PX


# --- a destination too short to be a place (review-dest, finding 1) ----------------------------------------

def test_a_text_of_under_four_letters_or_digits_does_not_lead_the_way_that_runs_on(js):
    short = ["N/A", "TBD", "0", "101", "Med", "Waw", "Elw", "n.a.", "- 7 -", "a b c", "N/A x", "X"]
    assert _says(js, BOTH, dests=short) == [NEARER] * len(short)
    # Four letters or digits are a destination: it leads the way that runs on, whichever track is nearer
    assert _says(js, BOTH, dests=["1015", "TBD1", "Bala", "None", "a b c d", "N/A to"]) == [["IN", "IN"]] * 6
    # A short text that a shape NAMES is that name, and what is not the whole of it is nothing
    named = ("const o3 = T.prepareShape({id: 'OUT', pts: [3000, 1000, 0, 1000], tunnels: [], dir: '1', to: ['Ivy', 'Wawa']}, inv);"
             "const r3 = (way, dest, heading = null) => ({maxPx: T.RAIL_SNAP_PX, others: [o3, inS], track: true, way, dest, heading});"
             "return arg.dests.map((d) => [first([o3, inS], r3, 1002, d), first([o3, inS], r3, 1007, d)]);")
    assert _says(js, named, dests=["Ivy", "ivy.", "Iv", "Ivx"]) == [["OUT", "OUT"], ["OUT", "OUT"], NEARER, NEARER]


def test_every_text_the_feed_has_given_decides_as_it_did(js):
    # Nov. 27's recording and the recorded feed of all lines (tests/fixtures/septa/trainview.json): the
    # shortest is "Wawa". Outbound trains say Wawa; every other text is the far end of an inbound train's run
    inbound = ["Temple U", "Glenside", "Chestnut H East", "Norristown TC", "Doylestown", "Airport", "Chestnut H West", "Jefferson",
               "Malvern", "Norristown", "North Wales", "Thorndale", "Trenton", "Warminster", "West Trenton", "Wilmington"]
    assert min(len("".join(c for c in d.lower() if c.isalnum())) for d in inbound + ["Wawa"]) == 4
    assert _says(js, BOTH, dests=inbound) == [["IN", "IN"]] * len(inbound)
    assert _says(js, BOTH, dests=["Wawa", "Media", "Elwyn"]) == [["OUT", "OUT"]] * 3
    assert _says(js, BOTH, dests=["", None, " ", "?"]) == [NEARER] * 4


def test_an_outbound_train_whose_text_is_too_short_runs_with_its_reports_from_the_first(js):
    # It runs west, 100 m a report, first seen 2 px from the outbound track. As found it was taken for an
    # inbound train and stood on the inbound track facing east for three reports, until 300 m overruled that
    reports = [[2000 - px(m), 1002, "TBD"] for m in (0, 100, 200, 300)]
    seen = _says(js, "return run([outS, inS], arg.reports, railS);", reports=reports)
    assert [s[0] for s in seen] == ["OUT"] * 4 and [s[2] for s in seen] == [round(2000 - px(m)) for m in (0, 100, 200, 300)]
    # ... as one with no text at all does; a text that could be a place still leads inbound until it has run
    # (tests/test_transit_dest.py test_where_it_goes_still_overrules_a_destination_nobody_could_read)
    assert _says(js, "return run([outS, inS], arg.reports, railS);", reports=[[x, y, ""] for x, y, _ in reports]) == seen
    far = _says(js, "return run([outS, inS], arg.reports, railS);", reports=[[x, y, "West End"] for x, y, _ in reports])
    assert [s[0] for s in far] == ["IN", "IN", "IN", "OUT"]


# --- a text that flickers (review-settled, "way.dest !== dest") ---------------------------------------------

# A train first seen 2 px from the outbound track that runs EAST, as an inbound train does: 0, 30, 70, 120 m,
# back to 100 (jitter) and on to 200. With one text that decides nothing it is turned by where it runs at
# the fourth report (tests/test_transit_way.py test_without_a_known_destination_the_movement_decides_and_then_holds)
EAST = (0, 30, 70, 120, 100, 200)
TURNED = ["OUT", "OUT", "OUT", "IN", "IN", "IN"]


def test_a_text_that_flickers_between_two_that_decide_nothing_is_no_new_errand(js):
    steady = _old(js, "return run([out, inb], arg.reports, rail);", reports=[[1000 + px(m), 1002, "Somewhere"] for m in EAST])
    assert [s[0] for s in steady] == TURNED and [s[2] for s in steady][3:] == [round(1000 + px(120)), round(1000 + px(120)), round(1000 + px(200))]
    # As found, each change of the text forgot the watch, and the train stayed on the outbound track, by
    # turns held behind its reports and put back by a jump
    for pair in ([None, ""], ["", None], ["", " "], ["Somewhere", "Elsewhere"], ["?", None]):
        reports = [[1000 + px(m), 1002, pair[i % 2]] for i, m in enumerate(EAST)]
        assert _old(js, "return run([out, inb], arg.reports, rail);", reports=reports) == steady, pair
    # The same with a route file whose inbound list holds "*": no text, and texts too short to be a place
    for pair in ([None, ""], ["N/A", ""], ["TBD", "N/A"], [None, None]):
        reports = [[1000 + px(m), 1002, pair[i % 2]] for i, m in enumerate(EAST)]
        assert _says(js, "return run([outS, inS], arg.reports, railS);", reports=reports) == steady, pair
    # ONE change between two such texts in the middle of a watch: turned at the third report (70 m, then
    # 50 m farther on), as with one text
    once = [[1000, 1002, "A place"], [1000 + px(70), 1002, "A place"], [1000 + px(120), 1002, "B place"], [1000 + px(121), 1002, "B place"]]
    seen = _old(js, "return run([out, inb], arg.reports, rail);", reports=once)
    assert seen == _old(js, "return run([out, inb], arg.reports, rail);", reports=[[x, y, "A place"] for x, y, _ in once])
    assert [s[0] for s in seen] == ["OUT", "OUT", "IN", "IN"] and {s[1] for s in seen[1:]} == {"along"}
    # After a first report whose text DID decide (round VR5; review-small, finding 1): Wawa once, then a text that
    # is null and empty in turn while the train runs east. The errand to Wawa ends with the first text that
    # decides nothing, and the flicker after it is no new one: as with an empty text for good, the train is
    # turned at its sixth report. What is remembered is the direction the LAST report's text decided (way.bound),
    # not the last direction any text decided: kept so, every flicker was a new errand again and the train stood
    # on the outbound track for good
    after = lambda texts: _old(js, "return run([out, inb], arg.reports, rail);",
                               reports=[[1000, 1002, "Wawa"]] + [[1000 + px(m), 1002, texts[i % 2]] for i, m in enumerate(EAST[1:])])
    for_good = after(["", ""])
    assert [s[0] for s in for_good] == ["OUT"] * 5 + ["IN"] and for_good[-1][2] == round(1000 + px(200))
    for pair in ([None, ""], ["", None], [" ", ""], [None, None]):
        assert after(pair) == for_good, pair
    # ... and while the text still says Wawa the same run is an outbound train's for those six reports
    assert [s[0] for s in after(["Wawa", "Wawa"])] == ["OUT"] * 6


TRAM = ("const w = T.prepareShape({id: 'W', pts: [3000, 500, 0, 500], tunnels: [], dir: '0', to: ['Media']}, inv);"
        "const e = T.prepareShape({id: 'E', pts: [0, 500, 3000, 500], tunnels: [], dir: '1', to: ['69th St Transit Center']}, inv);"
        "const tram = (way, dest, heading) => ({maxPx: T.MAX_SNAP_PX, way, dest, heading});")


def test_a_trolley_whose_sign_flickers_between_two_nobody_knows_is_turned_by_where_it_runs(js):
    # The trolley's file never says "*": a sign that names neither end decides nothing. No heading; first
    # put on the westbound shape (the first in the file), it runs east
    steady = _old(js, TRAM + "return run([w, e], arg.reports, tram);", reports=[[1000 + px(m), 503, "Somewhere", None] for m in EAST])
    assert [s[0] for s in steady] == ["W", "W", "W", "E", "E", "E"]
    flicker = [[1000 + px(m), 503, "Woodland Avenue" if i % 2 else "Somewhere", None] for i, m in enumerate(EAST)]
    assert _old(js, TRAM + "return run([w, e], arg.reports, tram);", reports=flicker) == steady


def test_a_text_that_decides_is_still_a_new_errand_when_it_comes_and_when_it_goes(js):
    # The NEW text decides. A train of no known destination has run east and is an inbound train; then its
    # report says Wawa: believed at once, the outbound track (what it did before is forgotten)
    reports = [[1000 + px(m), 1002, ""] for m in EAST] + [[1000 + px(200), 1002, "Wawa"], [1000 + px(201), 1002, "Wawa"]]
    seen = _old(js, "return run([out, inb], arg.reports, rail);", reports=reports)
    assert [s[0] for s in seen] == TURNED + ["OUT", "OUT"]
    # The OLD text decided. A trolley comes in westward with the sign Media and a true heading (screen-left is
    # compass bearing 324), stands at the end, and its sign goes blank while its heading turns east (144):
    # a new errand, so the heading is believed at once and not the way it came
    came = [[1000, 500, "Media", 324], [700, 500, "Media", 324], [400, 500, "Media", 324], [100, 500, "Media", 324]]
    seen = _old(js, TRAM + "return run([w, e], arg.reports, tram);", reports=came + [[0, 503, "", 144], [3, 500, "", 144]])
    assert [s[0] for s in seen] == ["W"] * 4 + ["E", "E"]
    # ... and with a blank sign from the start the way it came holds against the heading (no new errand)
    blank = [[x, y, "", h] for x, y, _, h in came] + [[0, 503, "", 144], [3, 500, "", 144]]
    assert [s[0] for s in _old(js, TRAM + "return run([w, e], arg.reports, tram);", reports=blank)] == ["W"] * 6
    # Both decide, the test of round VR1: a train to Wawa that ran east 300 m is an inbound train until its
    # text becomes Media
    east = [[1500 + px(d), 1002, "Wawa"] for d in (0, 100, 200, 300)]
    seen = _old(js, "return run([out, inb], arg.reports, rail);", reports=east + [[1500 + px(300), 1002, "Media"]])
    assert [s[0] for s in seen] == ["OUT", "OUT", "OUT", "IN", "OUT"]
    # A text that comes and goes beside an empty one (review-dest's runs): a standing train 2 px from the
    # outbound track stays on the inbound one, and one whose text names another direction changes with it
    texts = lambda *dests: [s[0] for s in _says(js, "return run([outS, inS], arg.reports, railS);", reports=[[1500, 1002, d] for d in dests])]
    assert texts("Norristown TC", "", "Norristown TC", "", "Norristown", "North Wales") == ["IN"] * 6
    assert texts("", "", "North Wales", "North Wales", "", "Wawa", "Wawa", "North Wales") == ["OUT", "OUT", "IN", "IN", "IN", "OUT", "OUT", "IN"]
    # What a new errand does NOT forget: the track the vehicle is on, where nothing else decides. Tracks 30 px
    # apart (as in the yard: more than the 15 px by which any vehicle prefers the shape it is on): a train to
    # Wawa whose text goes blank while it is reported 3 px from the other track stays on its own
    yard = ("const o2 = T.prepareShape({id: 'OUT', pts: [3000, 1000, 0, 1000], tunnels: [], dir: '1', to: ['Media', 'Wawa']}, inv);"
            "const i2 = T.prepareShape({id: 'IN', pts: [0, 1030, 3000, 1030], tunnels: [], dir: '0', to: ['Doylestown']}, inv);"
            "const r2 = (way, dest, heading = null) => ({maxPx: T.RAIL_SNAP_PX, others: [o2, i2], track: true, way, dest, heading});")
    seen = _old(js, yard + "return run([o2, i2], arg.reports, r2);", reports=[[1500, 1005, "Wawa"], [1500, 1027, ""], [1500, 1027, None]])
    assert [s[0] for s in seen] == ["OUT"] * 3


def test_a_new_errand_starts_from_the_report_that_brings_it(js):
    # What a new errand forgets is all of it: the watch that was running, and the place noted before. A
    # trolley runs west with the sign Media and a true heading (324); 88 m on, a watch for the way west has
    # begun. Then its sign goes blank (a new errand), it runs 85 m farther and stops, and its heading turns
    # east (144). The 85 m are the FIRST report of a new watch, not the second of the old one: the way west
    # is not yet believed, and the heading decides at once
    seen = _old(js, TRAM + "return run([w, e], arg.reports, tram);",
                reports=[[1000, 500, "Media", 324], [700, 500, "Media", 324], [690, 500, "", 324], [400, 500, "", 324], [395, 503, "", 144]])
    assert [s[0] for s in seen] == ["W", "W", "W", "W", "E"]
    # ... and it stands where the blank sign found it: the 91 m it had run before that count for nothing
    # (measured from the place noted at first, two such reports would make the way west believed)
    seen = _old(js, TRAM + "return run([w, e], arg.reports, tram);",
                reports=[[1000, 500, "Media", 324], [700, 500, "Media", 324], [690, 500, "", 324], [688, 502, "", 324], [690, 500, "", 324],
                         [689, 500, "", 144]])
    assert [s[0] for s in seen] == ["W", "W", "W", "W", "W", "E"]


# --- a destination that is no text (review-settled, "a destination that is an object") --------------------

# What a live file could hold in the place of the text. The site's own function always writes a text
NO_TEXT = [{"toString": 1}, {"toString": 1, "valueOf": 1}, {}, [], ["Media"], ["Wawa"], [["Wawa"]], 5, 0, 1015, True, False]


def test_a_destination_that_is_no_text_is_an_empty_one(js):
    # Nothing throws, and nothing is decided: the nearer track. As found the first two threw, ["Wawa"] led
    # outbound, and a number or true led the way that runs on
    assert _says(js, BOTH, dests=NO_TEXT) == [NEARER] * len(NO_TEXT)
    assert _says(js, "return arg.dests.map((d) => [T.leadsTo(outS, d), T.leadsTo(inS, d)]);", dests=NO_TEXT) == [[False, False]] * len(NO_TEXT)
    assert _says(js, BOTH, dests=["Wawa", "1015"]) == [["OUT", "OUT"], ["IN", "IN"]]   # the same as texts
    # Without a route file that says "*" and for a trolley with a heading: nothing is decided either
    assert _old(js, "return arg.dests.map((d) => T.snap([out, inb], 1500, 1007, null, rail({}, d)).shape.id);", dests=NO_TEXT) == ["IN"] * len(NO_TEXT)
    got = _old(js, TRAM + "return arg.dests.map((d) => T.snap([w, e], 1500, 503, null, tram({}, d, 144)).shape.id);", dests=NO_TEXT)
    assert got == ["E"] * len(NO_TEXT)
    # A whole run of such reports is the run of a train without a destination, report by report
    for odd in ({"toString": 1}, ["Wawa"], 1015, True):
        reports = [[1000 + px(m), 1002, odd] for m in EAST]
        seen = _says(js, "return run([outS, inS], arg.reports, railS);", reports=reports)
        assert seen == _says(js, "return run([outS, inS], arg.reports, railS);", reports=[[x, y, None] for x, y, _ in reports]), odd
        assert [s[0] for s in seen] == TURNED, odd


def test_a_name_in_a_shapes_list_that_is_no_text_names_nothing(js):
    # A route file of odd make: the list holds a number, null, true, an object and a list beside a name
    got = _says(js, "const s = T.prepareShape({id: 'S', pts: [0, 0, 10, 0], tunnels: [], dir: '0',"
                    " to: [5, null, true, {toString: 1}, ['Wawa'], 'Doylestown']}, inv);"
                    "return arg.dests.map((d) => T.leadsTo(s, d));", dests=["5", "true", "null", "Wawa", "Doylestown", 5, None])
    assert got == [False, False, False, False, True, False, False]


def test_in_the_page_a_report_whose_destination_is_no_text_costs_no_vehicle(open_page, site):  # noqa: F811
    # The feed's file with a train whose destination is an object that cannot be made into a text, and after
    # it in the file a train with a real destination and one whose text is too short to be a place. As found
    # the page drew nothing of this answer and its line said that no vehicle was on the map
    trains = (vehicle("rr", "Media/Wawa", 3282, (3300, 3002), dest={"toString": 1}, cars=2),
              vehicle("rr", "Media/Wawa", 3600, (3500, 3002), dest="North Wales", cars=2),
              vehicle("rr", "Media/Wawa", 5303, (3700, 3002), dest="N/A", cars=2),
              vehicle("rr", "Media/Wawa", 9312, (3100, 3007), dest=["Wawa"], cars=2))
    page = _page(open_page, site, feed(*trains), (3400, 3004), {"MED": TRACKS_THAT_SAY})
    page.wait_for_function(f"({VEHICLES})().length === 8", timeout=15000)
    cars = page.evaluate(VEHICLES)
    ys = lambda vid: {c["y"] for c in cars if c["id"] == vid}
    # the nearer track for the three that say nothing (2 px from the outbound one; the last 2 px from the
    # inbound one), the inbound track for North Wales
    assert (ys("3282"), ys("3600"), ys("5303"), ys("9312")) == ({3000}, {3009}, {3000}, {3009})
    assert page.locator("#transit-status").inner_text().startswith("Four SEPTA vehicles on the map")
    assert page.seen.errors == [] and page.seen.bad == []
