"""Round VR1: a train or a trolley is put on the track of ITS direction and stays there
(viewer/transit_core.js snap, planMove; viewer/transit.js hands them the report's words).

The first live train photographed on the published page (Nov. 27, 2026) stood on the one path both
directions shared, and with the path of each direction on its own track a position alone cannot tell
which one a train is on: the two tracks lie 9 px apart and a reported position is off by more. So a shape
of a rail or trolley route says which way it leads ("dir", "to": scripts/35_build_transit.py), and the
page decides a vehicle's direction from what its report says, else from where it has moved, and keeps it.

The module runs in Chromium as in tests/test_transit_viewer.py, whose camera matrix and sprite kind are
used here; the fixture is this file's own because that one lists the functions it hands out.
"""

import json
import math

import pytest

from test_transit_viewer import CORE, A, _kind

NAMES = ("prepareShape, pointAt, projectOnto, snap, positionOf, planMove, motionAt, onRoute, trackCars, invert2, pxToGround,"
         " pxToM, mToPx, RAIL_SNAP_PX, MAX_SNAP_PX")
# What the mend adds; on the code as found the module has none of these and the tests below fail
NEW = "leadsTo, MOVE_M, OVERRULE_M, GO_ON_M, HEADING_DEG"


@pytest.fixture(scope="module")
def js():
    from playwright.sync_api import sync_playwright

    src = CORE.read_text()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.set_content("<html></html>")
        # typeof: a name the module does not have is left undefined instead of stopping the page's script
        new = ", ".join(f"{n}: typeof {n} === 'undefined' ? undefined : {n}" for n in NEW.split(", "))
        page.add_script_tag(content=f"{src}\nwindow.T = {{ {NAMES}, {new} }}; window.__ready = true;", type="module")
        page.wait_for_function("window.__ready === true")

        def run(expr, arg=None):
            return page.evaluate(f"(arg) => {{ const T = window.T; {expr} }}", arg)

        yield run
        browser.close()


# A line of two tracks 9 px apart as the build lays it out, in map px with the map's own camera (A): the
# outbound track from east to west, the inbound one 9 px below it from west to east. `old` is the same
# place as a route file of before the mend: both directions on the upper line, and no word of where they lead
TRACKS = ("const inv = T.invert2(arg.A);"
          "const out = T.prepareShape({id: 'OUT', pts: [3000, 1000, 0, 1000], tunnels: [], dir: '1', to: ['Media', 'Wawa']}, inv);"
          "const inb = T.prepareShape({id: 'IN', pts: [0, 1009, 3000, 1009], tunnels: [],"
          " dir: '0', to: ['Center City Philadelphia', 'Doylestown', 'Temple University']}, inv);"
          "const old = [T.prepareShape({id: 'OUT', pts: [3000, 1000, 0, 1000], tunnels: []}, inv),"
          "             T.prepareShape({id: 'IN', pts: [0, 1000, 3000, 1000], tunnels: []}, inv)];"
          "const rail = (way, dest, heading = null) => ({maxPx: T.RAIL_SNAP_PX, others: [out, inb], track: true, way, dest, heading});"
          # one report after another, as viewer/transit.js apply() takes them: [[x, y, dest]] -> what was drawn
          "const run = (shapes, reports, options) => { let prev = null, way = {}; const seen = [];"
          "  for (const [x, y, dest, heading] of reports) {"
          "    const o = options(way, dest, heading);"
          "    const target = T.positionOf(T.snap(shapes, x, y, prev, o), x, y, 0);"
          "    const move = prev ? T.planMove(prev, target, inv, o) : {kind: 'jump', end: target};"
          "    prev = T.onRoute(T.motionAt(move, 1), move, o.maxPx);"
          "    seen.push([prev.shape ? prev.shape.id : null, move.kind, Math.round(prev.x), Math.round(prev.y)]); }"
          "  return seen; };")


# Meters on the ground of one map px along the tracks above (screen x): 0.293
M_PER_PX = math.hypot(A[1][1], A[1][0]) / abs(A[0][0] * A[1][1] - A[0][1] * A[1][0])


def _run(js, body, **arg):
    return js(TRACKS + body, {"A": A, **arg})


def test_a_shape_keeps_what_its_file_says_of_its_direction(js):
    got = _run(js, "return [out.dir, out.to, inb.dir, old[0].dir === undefined, old[0].to];")
    assert got == ["1", ["Media", "Wawa"], "0", True, []]


def test_the_destination_names_the_direction_as_the_timetable_or_the_feed_writes_it(js):
    # The feed shortens some names (recorded: "Temple U", "Norristown"); a name both ways lead to, an
    # unknown one and an empty one decide nothing
    got = _run(js, "return arg.said.map(([d, s]) => T.leadsTo(s === 'in' ? inb : out, d));",
               said=[["Doylestown", "in"], ["doylestown ", "in"], ["Temple U", "in"], ["Center City", "in"], ["Wawa", "out"],
                     ["Wawa", "in"], ["Doylestown", "out"], ["", "in"], [None, "in"], ["Tem", "in"], ["Elwyn", "out"]])
    assert got == [True, True, True, True, True, False, False, False, False, False, False]


def test_a_train_first_seen_starts_on_the_track_of_its_destination(js):
    # Reported 2 px from the outbound track and 7 px from the inbound one: the place says outbound
    got = _run(js, "return arg.dests.map((d) => T.snap([out, inb], 1500, 1002, null, rail({}, d)).shape.id);",
               dests=["Doylestown", "Temple U", "Wawa", "Media", "", "Somewhere Else"])
    assert got == ["IN", "IN", "OUT", "OUT", "OUT", "OUT"]  # the last two: nothing is known, the nearest
    # ... and 2 px from the inbound track a train to Wawa is still an outbound one
    assert _run(js, "return T.snap([out, inb], 1500, 1007, null, rail({}, 'Wawa')).shape.id;") == "OUT"


@pytest.mark.parametrize("noise_m", [5, 10, 20])
@pytest.mark.parametrize("dest, track, y", [("Doylestown", "IN", 1009), ("Wawa", "OUT", 1000), ("", None, None)])
def test_a_standing_train_stays_on_its_track_and_does_not_turn_round(js, noise_m, dest, track, y):
    # 300 reports of a train that stands between the two tracks, each off by up to noise_m in any
    # direction (20 m is 68 px along this track and the tracks lie 9 px apart)
    import random

    rng, reports = random.Random(noise_m), []
    for _ in range(300):
        r, a = noise_m * math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
        e, n = r * math.sin(a), r * math.cos(a)
        reports.append([1500 + A[0][0] * e + A[0][1] * n, 1004.5 + A[1][0] * e + A[1][1] * n, dest])
    seen = _run(js, "return run([out, inb], arg.reports, rail);", reports=reports)
    ids, kinds = {s[0] for s in seen}, {s[1] for s in seen[1:]}
    assert len(ids) == 1 and kinds == {"along"}, (ids, kinds)        # one shape, never a jump
    assert track is None or (ids == {track} and {s[3] for s in seen} == {y})
    # it never runs backward: forward is x falling on OUT, x rising on IN
    xs = [s[2] for s in seen]
    steps = [b - a for a, b in zip(xs, xs[1:])]
    assert all(d <= 0 for d in steps) if ids == {"OUT"} else all(d >= 0 for d in steps), steps
    assert abs(xs[-1] - xs[0]) <= 2 * noise_m / M_PER_PX + 2  # and stays within the jitter of where it stands


def test_with_a_route_file_of_before_the_mend_everything_is_as_it_was(js):
    # P6: the new scripts read the old route files as today. The same reports with and without the new
    # options give the same shapes and moves on shapes that say nothing of their direction
    import random

    rng = random.Random(4)
    reports = [[1500 + rng.uniform(-60, 60), 1000 + rng.uniform(-8, 8), "Doylestown"] for _ in range(120)]
    got = _run(js, "return [run(old, arg.reports, (way, dest, heading) => ({maxPx: T.RAIL_SNAP_PX, others: old, track: true, way, dest, heading})),"
                   " run(old, arg.reports, () => ({maxPx: T.RAIL_SNAP_PX, others: old, track: true}))];", reports=reports)
    assert got[0] == got[1] and {s[0] for s in got[0]} == {"OUT", "IN"}  # as found it turns round with the jitter
    # ... and a bus, which is given no `way`, is put on shapes that say their direction as it always was
    bus = _run(js, "return [run([out, inb], arg.reports, () => ({maxPx: T.MAX_SNAP_PX})), run(old.map((s, i) => "
                   "T.prepareShape({id: s.id, pts: i ? [0, 1009, 3000, 1009] : s.pts, tunnels: []}, inv)), arg.reports, () => ({maxPx: T.MAX_SNAP_PX}))];",
               reports=reports)
    assert bus[0] == bus[1]


def test_two_trains_that_meet_pass_on_their_own_tracks(js):
    # Both reported on the line between the tracks, 300 px a report toward each other
    got = _run(js, "const a = [], b = []; for (let i = 0; i < 9; i++) { a.push([2700 - 300 * i, 1004.5, 'Wawa']); b.push([300 + 300 * i, 1004.5, 'Doylestown']); }"
                   "return [run([out, inb], a, rail), run([out, inb], b, rail)];")
    west, east = got
    assert {s[0] for s in west} == {"OUT"} and {s[3] for s in west} == {1000} and [s[2] for s in west] == [2700 - 300 * i for i in range(9)]
    assert {s[0] for s in east} == {"IN"} and {s[3] for s in east} == {1009} and [s[2] for s in east] == [300 + 300 * i for i in range(9)]
    assert {s[1] for s in west[1:] + east[1:]} == {"along"}


def test_without_a_known_destination_the_movement_decides_and_then_holds(js):
    # First seen nearer the outbound track with a destination no timetable knows: put there (nothing is
    # known). It runs east: once it is reported more than MOVE_M (60 m) on and then GO_ON_M (45 m) farther
    # still, it is an inbound train, and jitter back does not undo that
    px = lambda meters: meters / M_PER_PX
    reports = [[1000 + px(m), 1002, "Somewhere"] for m in (0, 30, 70, 120, 100, 200)]
    seen = _run(js, "return [run([out, inb], arg.reports, rail), T.MOVE_M, T.OVERRULE_M, T.GO_ON_M];", reports=reports)
    assert seen[1:] == [60, 150, 45]
    assert [s[0] for s in seen[0]] == ["OUT", "OUT", "OUT", "IN", "IN", "IN"]
    # held still on the outbound track (east is backward there), on to its place once it is an inbound
    # train, held still through the step back, then on
    assert [s[2] for s in seen[0]] == [1000, 1000, 1000, round(1000 + px(120)), round(1000 + px(120)), round(1000 + px(200))]
    # A slow one is believed as well, some reports later: 25 m a report, past 60 m at the fourth and 45 m
    # farther on at the sixth
    slow = _run(js, "return run([out, inb], arg.reports, rail);", reports=[[1000 + px(25 * k), 1002, "Somewhere"] for k in range(8)])
    assert [s[0] for s in slow] == ["OUT"] * 5 + ["IN"] * 3
    # ... farther on than the NEAREST report of the watch: 70 m, 62 m, then 110 m (48 m on from 62)
    seen = _run(js, "return run([out, inb], arg.reports, rail);", reports=[[1000 + px(m), 1002, "Somewhere"] for m in (0, 70, 62, 110)])
    assert [s[0] for s in seen] == ["OUT", "OUT", "OUT", "IN"]


def test_one_report_far_off_does_not_turn_a_train_round_but_a_real_run_the_other_way_does(js):
    # A train to Wawa (outbound: x falls). One report 100 m behind it: it stands. Reports that keep going
    # east, past OVERRULE_M (150 m) in all: what it does overrules what its report says
    px = lambda meters: meters / M_PER_PX
    glitch = [[1500, 1002, "Wawa"], [1500 + px(100), 1002, "Wawa"], [1500 - px(20), 1002, "Wawa"]]
    seen = _run(js, "return run([out, inb], arg.reports, rail);", reports=glitch)
    assert [s[0] for s in seen] == ["OUT"] * 3 and seen[1][2] == 1500
    runs_east = [[1500 + px(d), 1002, "Wawa"] for d in (0, 100, 200, 300)]
    seen = _run(js, "return run([out, inb], arg.reports, rail);", reports=runs_east)
    # 100 m: held still. 200 m: the first report past OVERRULE_M, held still (it is not put back along its
    # own track while the next report may turn it round). 300 m: it goes on: an inbound train
    assert [s[0] for s in seen] == ["OUT", "OUT", "OUT", "IN"]
    assert [s[2] for s in seen] == [1500, 1500, 1500, round(1500 + px(300))]
    assert {s[1] for s in seen[1:]} == {"along"}  # it never jumps
    # ... until its destination changes: a new errand is believed again
    seen = _run(js, "return run([out, inb], arg.reports, rail);", reports=runs_east + [[1500 + px(300), 1002, "Media"]])
    assert seen[-1][0] == "OUT"


def test_a_trolley_takes_its_heading_where_its_destination_says_nothing_and_turns_at_the_end_of_its_line(js):
    # One track, both directions on it (State Street): west along x falling. Screen-left on this map is
    # compass bearing 324, screen-right 144
    one = ("const w = T.prepareShape({id: 'W', pts: [3000, 500, 0, 500], tunnels: [], dir: '0', to: ['Media']}, inv);"
           "const e = T.prepareShape({id: 'E', pts: [0, 500, 3000, 500], tunnels: [], dir: '1', to: ['69th St Transit Center']}, inv);"
           "const tram = (way, dest, heading) => ({maxPx: T.MAX_SNAP_PX, way, dest, heading});")
    got = _run(js, one + "return [T.pointAt(w, 10).bearing, T.pointAt(e, 10).bearing,"
                         " ...arg.said.map(([d, h]) => T.snap([w, e], 1500, 503, null, tram({}, d, h)).shape.id)];",
               said=[["Media", 144], ["69th St Transit Center", 324], ["", 324], ["", 150], ["", 0], ["", 54], ["", None]])
    assert got[0] == pytest.approx(324, abs=1) and got[1] == pytest.approx(144, abs=1)
    # the destination before the heading; a heading across the track (54 is 90 off both) or none: the first shape
    assert got[2:] == ["W", "E", "W", "E", "W", "W", "W"]
    # At the west end it stands with jitter, then its sign changes and it leaves eastward
    reports = [[400, 500, "Media", 324], [100, 500, "Media", 324], [0, 503, "Media", 324], [12, 497, "Media", 324],
               [3, 500, "69th St Transit Center", 324], [200, 500, "69th St Transit Center", 144]]
    seen = _run(js, one + "return run([w, e], arg.reports, tram);", reports=reports)
    assert [s[0] for s in seen] == ["W", "W", "W", "W", "E", "E"] and [s[2] for s in seen] == [400, 100, 0, 0, 3, 200]


def test_a_vehicle_off_every_shape_is_off_its_route_as_before(js):
    got = _run(js, "const way = {}; return [T.snap([out, inb], 1500, 1400, null, rail(way, 'Wawa')), way.dir === undefined,"
                   " T.snap([out, inb], 1500, 1100, null, rail(way, 'Wawa')).shape.id];")
    assert got == [None, True, "OUT"]
    # ... and where only the OTHER direction's track is in reach (115 px from the outbound track, 124 from
    # its own): on no track, not on that one facing the wrong way. 10 px nearer it is on its own; a train of
    # which nothing is known takes the track in reach
    got = _run(js, "return [T.snap([out, inb], 1500, 885, null, rail({}, 'Doylestown')), T.snap([out, inb], 1500, 895, null, rail({}, 'Doylestown')).shape.id,"
                   " T.snap([out, inb], 1500, 885, null, rail({}, '')).shape.id];")
    assert got == [None, "IN", "OUT"]


def test_cars_of_a_train_lie_on_its_own_track(js):
    got = _run(js, "const cars = (s, x) => T.trackCars(T.positionOf(T.snap([out, inb], x, 1004, null, rail({}, s))), arg.kind, 4, inv);"
                   "return [cars('Wawa', 1500), cars('Doylestown', 1500)].map((list) => list.map((c) => [Math.round(c.x), Math.round(c.y)]));",
               kind=_kind(length=25.9, gap=1.0))
    west, east = got
    assert {y for _, y in west} == {1000} and {y for _, y in east} == {1009}
    assert [x for x, _ in west] == sorted(x for x, _ in west) and west[0][0] == 1500        # the lead car west, the rest behind it east
    assert [x for x, _ in east] == sorted((x for x, _ in east), reverse=True) and east[0][0] == 1500


# --- round VR1, settled after the review -------------------------------------------------------

def test_one_report_far_from_a_standing_train_leaves_it_on_its_track_and_it_is_back_at_its_place(js):
    # A train to Doylestown stands at x 1500 on the inbound track (forward is x rising). ONE report 100, 200
    # or 400 m AHEAD of it: it is drawn there, held through the next report and put back with the one after
    # (two in a row more than MOVE_M behind where it is drawn); it is never turned round. As found by the
    # review it stayed there for the rest of its stop (100 m) or was turned onto the other track (200, 400 m)
    px = lambda meters: meters / M_PER_PX
    for off in (100, 200, 400):
        reports = [[1500, 1007, "Doylestown"]] * 3 + [[1500 + px(off), 1007, "Doylestown"]] + [[1500 + k, 1007, "Doylestown"] for k in (1, 2, 3)]
        seen = _run(js, "return run([out, inb], arg.reports, rail);", reports=reports)
        assert [s[0] for s in seen] == ["IN"] * 7, off
        assert [s[2] for s in seen] == [1500, 1500, 1500, round(1500 + px(off)), round(1500 + px(off)), 1502, 1503], off
        assert [s[1] for s in seen[1:]] == ["along", "along", "along", "along", "jump", "along"], off
    # ONE report as far BEHIND it: it does not move and is not turned round, not even for that report
    for off in (100, 200, 400):
        reports = [[1500, 1007, "Doylestown"]] * 3 + [[1500 - px(off), 1007, "Doylestown"]] + [[1500 + k, 1007, "Doylestown"] for k in (1, 2, 3)]
        seen = _run(js, "return run([out, inb], arg.reports, rail);", reports=reports)
        assert [s[0] for s in seen] == ["IN"] * 7 and [s[2] for s in seen] == [1500, 1500, 1500, 1500, 1501, 1502, 1503], off
        assert {s[1] for s in seen[1:]} == {"along"}, off


def test_a_far_place_given_twice_or_a_train_first_seen_where_it_is_not_turns_nothing_round(js):
    # The train feed gives a train's place again until it has a new one: a place 200 m behind a train to
    # Doylestown, given twice (or two places near one another), is not a train that goes on that way
    px = lambda meters: meters / M_PER_PX
    for second in (0, 12):
        reports = ([[1500, 1007, "Doylestown"]] * 2 + [[1500 - px(200), 1007, "Doylestown"], [1500 - px(200 + second), 1007, "Doylestown"]]
                   + [[1501, 1007, "Doylestown"]])
        seen = _run(js, "return run([out, inb], arg.reports, rail);", reports=reports)
        assert [s[0] for s in seen] == ["IN"] * 5 and [s[2] for s in seen] == [1500, 1500, 1500, 1500, 1501], second
    # A train to Doylestown first seen 200 or 400 m AHEAD of where it stands (its first report is the one far
    # off): the reports that follow lie far behind the place it was noted at, but it does not go on that way.
    # It stays an inbound train and is put back at its place with the fourth report (not during the first
    # two reports of the watch); reports that differ by 20 m, now ahead and now behind, change nothing
    for off in (200, 400):
        reports = [[1500 + px(off), 1007, "Doylestown"]] + [[1500 + px(m), 1007, "Doylestown"] for m in (0, 20, -20, 15, -20, 20, 0)]
        seen = _run(js, "return run([out, inb], arg.reports, rail);", reports=reports)
        assert [s[0] for s in seen] == ["IN"] * 8, off
        assert [s[2] for s in seen][:3] == [round(1500 + px(off))] * 3 and [s[1] for s in seen][3] == "jump", off
        assert [s[2] for s in seen][3:] == [round(1500 + px(-20)), round(1500 + px(15)), round(1500 + px(15)), round(1500 + px(20)), round(1500 + px(20))], off


def test_a_train_of_which_nothing_is_known_stays_on_the_track_it_was_put_on(js):
    # The direction it was put on before is kept (the third of the rules). Tracks 30 px apart, as in the
    # yard: more than the 15 px by which any vehicle prefers the shape it is on, so only that rule holds a
    # train of no known destination that stands between them, its reports off by up to 20 m
    import random

    far = ("const o2 = T.prepareShape({id: 'OUT', pts: [3000, 1000, 0, 1000], tunnels: [], dir: '1', to: ['Media', 'Wawa']}, inv);"
           "const i2 = T.prepareShape({id: 'IN', pts: [0, 1030, 3000, 1030], tunnels: [], dir: '0', to: ['Doylestown']}, inv);")
    rng, reports = random.Random(3), []
    for _ in range(300):
        r, a = 20 * math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
        e, n = r * math.sin(a), r * math.cos(a)
        reports.append([1500 + A[0][0] * e + A[0][1] * n, 1015 + A[1][0] * e + A[1][1] * n, ""])
    seen = _run(js, far + "return [run([o2, i2], arg.reports, (way, dest, heading) => ({maxPx: T.RAIL_SNAP_PX, others: [o2, i2], track: true, way, dest, heading})),"
                          " run([o2, i2], arg.reports, () => ({maxPx: T.RAIL_SNAP_PX, others: [o2, i2], track: true}))];", reports=reports)
    assert len({s[0] for s in seen[0]}) == 1 and {s[1] for s in seen[0][1:]} == {"along"}
    assert {s[0] for s in seen[1]} == {"OUT", "IN"}  # the same reports without the memory, as a bus is put: it hops


SHORT_TURN = ("const turn = T.prepareShape({id: 'TURN', pts: [3000, 500, 1500, 500], tunnels: [], dir: '0', to: ['Providence Road']}, inv);"
              "const whole = T.prepareShape({id: 'WHOLE', pts: [3000, 500, 0, 500], tunnels: [], dir: '0', to: ['Media']}, inv);"
              "const east = T.prepareShape({id: 'E', pts: [0, 500, 3000, 500], tunnels: [], dir: '1', to: ['69th St Transit Center']}, inv);"
              "const tram = (way, dest, heading) => ({maxPx: T.MAX_SNAP_PX, way, dest, heading});")


def test_of_two_shapes_of_one_direction_the_one_that_leads_to_the_destination_is_taken_and_kept(js):
    # The trolley's short turn and its whole line lie on one track. First seen where both lie: the shape its
    # destination names, whichever comes first in the file
    got = _run(js, SHORT_TURN + "return [['Media', [turn, whole, east]], ['Media', [whole, turn, east]], ['Providence Road', [whole, turn, east]],"
                                " ['Providence Road', [turn, whole, east]]].map(([d, list]) => T.snap(list, 2500, 502, null, tram({}, d, 324)).shape.id);")
    assert got == ["WHOLE", "WHOLE", "TURN", "TURN"]
    # A report 50 px behind it (more than the 40 px a step back may be before a bus is taken for one of the
    # other direction): it stays on its shape and holds still
    seen = _run(js, SHORT_TURN + "return run([turn, whole, east], arg.reports, tram);",
                reports=[[2500, 500, "Media", 324], [2550, 500, "Media", 324], [2400, 500, "Media", 324]])
    assert [s[0] for s in seen] == ["WHOLE"] * 3 and [s[2] for s in seen] == [2500, 2500, 2400]


def test_a_heading_counts_only_near_a_tracks_direction(js):
    # Two tracks 6 px apart, the report 1 px from the eastbound one and no destination. Screen-left is
    # compass bearing 324, screen-right 144. Within HEADING_DEG (45) of one track's direction the heading
    # decides; 60 degrees off it decides nothing and the nearer track is taken
    pair = ("const w = T.prepareShape({id: 'W', pts: [3000, 500, 0, 500], tunnels: [], dir: '0', to: ['Media']}, inv);"
            "const e = T.prepareShape({id: 'E', pts: [0, 506, 3000, 506], tunnels: [], dir: '1', to: ['69th St Transit Center']}, inv);"
            "const tram = (way, dest, heading) => ({maxPx: T.MAX_SNAP_PX, way, dest, heading});")
    got = _run(js, pair + "return [T.HEADING_DEG, ...arg.h.map((h) => T.snap([w, e], 1500, 505, null, tram({}, '', h)).shape.id)];",
               h=[324, 4, 24, 104, 204, None])
    assert got == [45, "W", "W", "E", "E", "E", "E"]


def test_a_trolley_that_leaves_with_its_old_sign_is_turned_by_its_heading_and_60_m(js):
    # It stands at the west end (x 0) with the sign Media and leaves eastward before the sign changes. With
    # a heading that points east, MOVE_M is enough against the sign: turned at the second report past 60 m
    px = lambda meters: meters / M_PER_PX
    one = ("const w = T.prepareShape({id: 'W', pts: [3000, 500, 0, 500], tunnels: [], dir: '0', to: ['Media']}, inv);"
           "const e = T.prepareShape({id: 'E', pts: [0, 500, 3000, 500], tunnels: [], dir: '1', to: ['69th St Transit Center']}, inv);"
           "const tram = (way, dest, heading) => ({maxPx: T.MAX_SNAP_PX, way, dest, heading});")
    seen = _run(js, one + "return run([w, e], arg.reports, tram);",
                reports=[[0, 500, "Media", 324]] + [[px(m), 500, "Media", 144] for m in (30, 80, 130)])
    assert [s[0] for s in seen] == ["W", "W", "W", "E"] and [s[2] for s in seen] == [0, 0, 0, round(px(130))]
    # With a heading that still points west (or none) it takes OVERRULE_M: held, put back along its own
    # shape (two reports in a row more than MOVE_M behind where it is drawn), turned at the second past 150 m
    for heading in (324, None):
        seen = _run(js, one + "return run([w, e], arg.reports, tram);",
                    reports=[[0, 500, "Media", heading]] + [[px(m), 500, "Media", heading] for m in (80, 130, 180, 230)])
        assert [s[0] for s in seen] == ["W", "W", "W", "W", "E"], heading
        assert [s[2] for s in seen] == [0, 0, round(px(130)), round(px(130)), round(px(230))], heading
    # The place a vehicle was noted at follows it as it runs on: it comes in from 1000 px out (300 m) in
    # steps of 300 px, stands at the end, and leaves; the 60 m count from the end, not from where it was
    # first seen (from there it would be 280 m)
    came = [[x, 500, "Media", 324] for x in (1000, 700, 400, 100, 0, 3, 0)]
    seen = _run(js, one + "return run([w, e], arg.reports, tram);", reports=came + [[px(m), 500, "Media", 144] for m in (30, 80, 130)])
    assert [s[0] for s in seen] == ["W"] * 9 + ["E"] and seen[-1][2] == round(px(130))


def test_the_feeds_short_names_are_read_word_by_word(js):
    # The train feed writes "Chestnut H East" for the timetable's "Chestnut Hill East" (recorded:
    # tests/fixtures/septa/trainview.json): each of its words is the beginning of the timetable's
    got = _run(js, "const s = T.prepareShape({id: 'S', pts: [0, 0, 10, 0], tunnels: [], dir: '0',"
                   " to: ['Chestnut Hill East', 'Norristown Transit Center', 'Temple University']}, inv);"
                   "return arg.names.map((d) => T.leadsTo(s, d));",
               names=["Chestnut H East", "Norristown", "Temple U", "Chestnut Hill East", "chestnut h. east",
                      "Chestnut H West", "Chestnut Hill West", "C H E", "North Wales", "Transit Center", "East"])
    assert got == [True, True, True, True, True, False, False, False, False, False, False]


def _trolley(length=15.2):
    # The trolley as output/media/transit/sprites.json has it: 15.2 m, trucks at 0.2 and 0.8 of its length
    return {"length_m": length, "gap_m": 1.0, "trucks": [0.2, 0.8], "sprites": [{"bearing": i * 5, "id": i} for i in range(72)]}


def test_a_trolley_at_the_end_of_its_track_is_drawn_whole_on_it_whatever_its_sign(js):
    # The HIGH of the review. One track that ends at x 0 (the west end of the line): the shape that leads in
    # ends there and the one that leads out begins there. A trolley standing there is reported where the
    # timetable's line ends (30 px past the track's end), at the track's end, or 5 and 10 px before it. As
    # found by the review it was not drawn at all once its sign named the other end (no car is laid out
    # nearer a shape's start than 0.3 of its length), and hung over the rails' end with the old sign.
    # Now: one car, its whole length on the track (its middle half a length from the end), with either sign
    one = ("const w = T.prepareShape({id: 'W', pts: [3000, 500, 0, 500], tunnels: [], dir: '0', to: ['Media']}, inv);"
           "const e = T.prepareShape({id: 'E', pts: [0, 500, 3000, 500], tunnels: [], dir: '1', to: ['69th St Transit Center']}, inv);"
           "const tram = (way, dest, heading) => ({maxPx: T.MAX_SNAP_PX, way, dest, heading});"
           "const cars = (x, d) => T.trackCars(T.positionOf(T.snap([w, e], x, 500, null, tram({}, d, 324))), arg.kind, 1, inv)"
           "  .map((c) => [c.x, c.y, c.sprite.bearing]);")
    signs = ["69th St Transit Center", "Media", ""]
    got = _run(js, one + "return arg.at.map((x) => arg.signs.map((d) => cars(x, d)));", at=[-30, 0, 5, 10, 2990, 3000],
               signs=signs, kind=_trolley())
    half = 15.2 / 2 / M_PER_PX   # 25.9 px
    for x, by_sign in zip([-30, 0, 5, 10, 2990, 3000], got):
        for sign, cars in zip(signs, by_sign):
            assert len(cars) == 1, (x, sign)
            assert cars[0][0] == pytest.approx(half if x < 100 else 3000 - half, abs=0.01) and cars[0][1] == 500, (x, sign)
            assert cars[0][2] == (145 if sign.startswith("69th") else 325), (x, sign)   # facing out again, or in
    # Away from the ends nothing is held: the car is where its report is
    assert _run(js, one + "return cars(1500, 'Media')[0][0];", kind=_trolley()) == pytest.approx(1500, abs=1e-6)
    # A train coming in at the edge of the map (a shape's start): its lead car whole on the shape, the cars
    # behind it one by one as before
    got = _run(js, "const cars = (x) => T.trackCars(T.positionOf(T.snap([out, inb], x, 1009, null, rail({}, 'Doylestown'))), arg.kind, 4, inv)"
                   ".map((c) => Math.round(c.x)); return [cars(0), cars(10), cars(200)];", kind=_kind(length=25.9, gap=1.0))
    assert got[0] == got[1] == [round(25.9 / 2 / M_PER_PX)] and got[2] == [200, round(200 - 26.9 / M_PER_PX)]
    # A shape that says nothing of its direction (an older route file, a bus): as before, no car where its
    # rear truck is not yet on the shape, and at the end its front truck held there
    got = _run(js, "const cars = (along) => T.trackCars(T.positionOf({shape: old[1], along}), arg.kind, 1, inv).map((c) => c.x);"
                   "return [cars(0), cars(3000)];", kind=_trolley())
    assert got[0] == [] and got[1][0] == pytest.approx(3000 - 0.15 * 15.2 / M_PER_PX, abs=0.01)


# --- the built files, where this machine has built them -----------------------------------------

def test_built_route_files_say_which_way_each_rail_and_trolley_shape_leads():
    from test_transit_viewer import TRANSIT

    folder = TRANSIT / "v202611010"
    if not (folder / "routes.json").exists():
        pytest.skip("transit files not built on this machine")
    index = json.loads((folder / "routes.json").read_text())
    if "datum_shift_m" not in index:
        pytest.skip("the route files on this machine are of a build before round VR1 (the page reads them as it did)")
    for rid, route in index["routes"].items():
        shapes = json.loads((folder / "routes" / f"{rid}.json").read_text())["shapes"]
        for shape in shapes:
            if route["kind"] == "bus":
                assert set(shape) == {"id", "pts", "tunnels"}, (rid, shape["id"])
            else:
                assert set(shape) == {"id", "pts", "tunnels", "dir", "to"} and shape["dir"] in ("0", "1") and shape["to"], (rid, shape["id"])
        if route["kind"] != "bus":
            assert {s["dir"] for s in shapes} == {"0", "1"}, rid
