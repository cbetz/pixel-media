"""Round VR2: a bus is put on the shape of its route that runs ITS way from its first report on
(viewer/transit_core.js snap, runsAgainst; viewer/transit.js hands a bus's reported heading to it).

The two directions of a bus route lie on one line along most streets (route 118: all of it), and a bus
keeps to no track: it is told apart by the shape it is already moving along. When it is first put on a
shape there is no movement yet. The nearer shape was taken, which on one line is either, and the first
real buses seen on the published page (Nov. 27, 2026) stood facing backward until their next report: a
bus of route 118 bound for Chester with a reported heading of 188 was drawn facing 10. A bus's report
says which way it faces, so a shape that runs against the reported heading is not taken while another
is in reach; from the second report on its movement decides, as ever.

The module runs in Chromium as in tests/test_transit_viewer.py, whose camera matrix is used here; the
page itself is tried in tests/test_transit_bus_heading_page.py.
"""

import json
import random

import pytest

from test_transit_viewer import CORE, A

NAMES = "prepareShape, pointAt, projectOnto, snap, positionOf, planMove, motionAt, onRoute, invert2, MAX_SNAP_PX, RAIL_SNAP_PX"
# What the mend adds; on the code as found the module has none of it and the test of it fails
NEW = "AGAINST_DEG"

# Route 118 as the build of Nov. 27 lays it out (map px): one line, the same points in both orders. The
# northbound shape (to Newtown Square) is the first in its file, as here
LINE_118 = [6499, 3072, 6131, 2604, 6114, 2609, 6097, 2602, 6045, 2561, 5706, 2317, 5312, 2024, 4546, 2543, 4148, 2804, 4005, 2695,
            3732, 2497, 3403, 2247, 2630, 1684, 3027, 1421, 2636, 1131, 1976, 650, 665, 396, 186, 298, 0, 275]
# Route 110: one line along State Street, two roadways up to 40 px apart in the south-west
WEST_110 = [7000, 1024, 6851, 1117, 6734, 1183, 6272, 1406, 6072, 1506, 6038, 1526, 5312, 2024, 4546, 2543, 4148, 2804, 3498, 3250,
            2674, 3809, 2629, 3839, 2613, 3842, 2573, 3866, 2504, 3916, 2479, 3939, 2455, 3972, 2434, 4023, 2428, 4047, 2426, 4069,
            2430, 4372, 2427, 4411, 2419, 4443, 2401, 4493, 2385, 4526, 2335, 4589, 2048, 4839]
EAST_110 = [2048, 4877, 2268, 4694, 2352, 4615, 2381, 4583, 2427, 4516, 2453, 4457, 2462, 4423, 2467, 4386, 2470, 4327, 2459, 4178,
            2455, 4043, 2462, 4012, 2473, 3986, 2488, 3962, 2508, 3939, 2538, 3911, 2623, 3851, 2629, 3839, 3498, 3250, 4148, 2804,
            4546, 2543, 5312, 2024, 6038, 1526, 6072, 1506, 6272, 1406, 6734, 1183, 6851, 1117, 7000, 1024]


def _reversed(line):
    pairs = [line[i:i + 2] for i in range(0, len(line), 2)]
    return [v for pair in reversed(pairs) for v in pair]


@pytest.fixture(scope="module")
def js():
    from playwright.sync_api import sync_playwright

    src = CORE.read_text()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.set_content("<html></html>")
        new = ", ".join(f"{n}: typeof {n} === 'undefined' ? undefined : {n}" for n in NEW.split(", "))
        page.add_script_tag(content=f"{src}\nwindow.T = {{ {NAMES}, {new} }}; window.__ready = true;", type="module")
        page.wait_for_function("window.__ready === true")

        def run(expr, arg=None):
            return page.evaluate(f"(arg) => {{ const T = window.T; {expr} }}", arg)

        yield run
        browser.close()


# The shapes of the routes above with the map's own camera, and a bus's reports one after another as
# viewer/transit.js apply() takes them: [[x, y, heading]] -> [shape, move, x, y, the bearing it faces]
SETUP = ("const inv = T.invert2(arg.A);"
         "const shape = (id, pts, more = {}) => T.prepareShape({id, pts, tunnels: [], ...more}, inv);"
         "const north = shape('N', arg.line118), south = shape('S', arg.line118south);"
         "const west = shape('W', arg.west110), east = shape('E', arg.east110);"
         "const bus = (heading) => ({maxPx: T.MAX_SNAP_PX, heading});"
         "const facing = (s, x, y) => T.pointAt(s, T.projectOnto(s, x, y).along).bearing;"
         "const off = (a, b) => { const d = Math.abs(a - b) % 360; return Math.min(d, 360 - d); };"
         "const run = (shapes, reports, options = bus) => { let prev = null; const seen = [];"
         "  for (const [x, y, heading] of reports) {"
         "    const o = options(heading);"
         "    const target = T.positionOf(T.snap(shapes, x, y, prev, o), x, y, Number.isFinite(heading) ? heading : 0);"
         "    const move = prev ? T.planMove(prev, target, inv, o) : {kind: 'jump', end: target};"
         "    prev = T.onRoute(T.motionAt(move, 1), move, o.maxPx);"
         "    seen.push([prev.shape ? prev.shape.id : null, move.kind, Math.round(prev.x), Math.round(prev.y), Math.round(prev.bearing)]); }"
         "  return seen; };")


def _run(js, body, **arg):
    return js(SETUP + body, {"A": A, "line118": LINE_118, "line118south": _reversed(LINE_118), "west110": WEST_110, "east110": EAST_110, **arg})


def test_the_first_real_buses_seen_face_the_way_they_report(js):
    # The reports of Nov. 27 as the page read them (map px, the feed's heading): route 118 to Chester at
    # 6:19 and 7:02 a.m., drawn facing 10 on the published page; one to Newtown Square at 7:21; route 110 to
    # 69th Street at 7:02, drawn facing 280, and one to Penn State at 7:17
    got = _run(js, "const at = (shapes, x, y, h) => { const s = T.snap(shapes, x, y, null, bus(h)); return [s.shape.id, Math.round(off(facing(s.shape, x, y), h))]; };"
                   "return [at([north, south], 3014, 1967, 188), at([north, south], 2394, 960, 191), at([north, south], 5737, 2343, 11),"
                   "        at([west, east], 4229, 2752, 101), at([west, east], 6854, 1078, 282)];")
    assert [g[0] for g in got] == ["S", "S", "N", "E", "W"]
    assert all(g[1] <= 3 for g in got), got  # each faces within 3 degrees of what it reports


@pytest.mark.parametrize("order", ["as in the file", "the other way round"])
def test_a_bus_first_seen_anywhere_on_its_route_is_put_on_the_shape_that_runs_its_way(js, order):
    # Every 23 px along route 118 (377 places, its six corners among them) and along route 110, reported up to
    # 12 px beside the line: with the heading of either direction, the shape of that direction. The order
    # of the shapes in the file does not matter (as found it decided: the first of two on one line)
    rng = random.Random(8)
    noise = [[rng.uniform(-12, 12), rng.uniform(-12, 12)] for _ in range(400)]
    got = _run(js, "const wrong = []; let n = 0;"
                   "for (const [a, b] of [[north, south], [west, east]]) for (let along = 5, k = 0; along < a.length; along += 23, k++) {"
                   "  const p = T.pointAt(a, along), [dx, dy] = arg.noise[k % arg.noise.length], x = p.x + dx, y = p.y + dy;"
                   "  for (const d of [a, b]) { n++;"
                   "    const s = T.snap(arg.flip ? [b, a] : [a, b], x, y, null, bus(facing(d, x, y)));"
                   "    if (!s || s.shape.id !== d.id) wrong.push([d.id, Math.round(x), Math.round(y)]); } }"
                   "return [n, wrong];", noise=noise, flip=order != "as in the file")
    assert got[0] > 1200 and got[1] == []


def test_it_stays_as_it_was_put_while_it_stands_whatever_its_later_reports_say(js):
    # A bus to Chester first seen standing on Providence Road: put on the southbound shape, and it stays
    # there through ten reports that differ by up to 12 px, whether their heading is the same, is missing,
    # is 0, lies across the street or points the other way (a stale or a broken one): from the second report
    # on only its movement can turn it, as ever
    rng = random.Random(3)
    later = [[3014 + rng.uniform(-12, 12), 1967 + rng.uniform(-12, 12), h] for h in [188, 190, None, 0, 100, 8, 8, 8, 188, None]]
    got = _run(js, "return run([north, south], [[3014, 1967, 188], ...arg.later]);", later=later)
    assert {g[0] for g in got} == {"S"} and all(abs(g[4] - 190) <= 1 for g in got), got
    # ... and it does not creep: it holds within the jitter of where it was put
    assert max(abs(g[2] - got[0][2]) for g in got) <= 24 and max(abs(g[3] - got[0][3]) for g in got) <= 24


def test_a_heading_that_says_nothing_leaves_the_choice_as_it_was(js):
    # Missing, not a number, exactly 0 (a feed's word for "not known") or across the street (within 60
    # degrees of a right angle to it): the nearer shape, as before the mend. Two shapes 6 px apart
    got = _run(js, "const e = shape('E', [0, 0, 3000, 0]), w = shape('W', [3000, 6, 0, 6]);"
                   "const along = facing(e, 500, 0);"
                   "const say = (y, h) => T.snap([e, w], 500, y, null, h === 'none' ? {maxPx: T.MAX_SNAP_PX} : bus(h)).shape.id;"
                   "const hs = ['none', null, undefined, NaN, '324', 0, along + 90, along + 61, along + 119, along - 90];"
                   "return [hs.map((h) => say(1, h)), hs.map((h) => say(5, h)), say(1, along + 180), say(5, along), say(5, along + 59), say(1, along + 121)];")
    assert got[0] == ["E"] * 10 and got[1] == ["W"] * 10
    assert got[2:] == ["W", "E", "E", "W"]  # ... and one that does say it decides, against the nearer shape too


def test_at_a_street_corner_the_old_streets_heading_and_the_new_ones_tell_the_same(js):
    # Where route 118 turns from Providence Road (north, 10 degrees) into the cross street (east, 101): a bus
    # reported 15 px before the corner or 15 px past it, with the heading of the street it comes from, of the
    # one it turns into or between the two, is northbound; with those of the way back it is southbound
    got = _run(js, "const c = T.projectOnto(north, 2630, 1684).along; const out = [];"
                   "for (const d of [-15, 15]) { const p = T.pointAt(north, c + d);"
                   "  for (const h of [10, 55, 101, 281, 235, 190]) out.push(T.snap([north, south], p.x, p.y, null, bus(h)).shape.id); }"
                   "return out;")
    assert got == ["N", "N", "N", "S", "S", "S"] * 2


def test_on_a_divided_road_the_roadway_of_its_heading_is_taken_though_the_other_is_nearer(js):
    # Route 110 in the south-west: two roadways 38 px apart. A bus reported 8 px from the other direction's
    # (a position is off by more than that) is put on its own; without a heading on the nearer, as before
    got = _run(js, "const p = T.pointAt(west, T.projectOnto(west, 2430, 4220).along), q = T.pointAt(east, T.projectOnto(east, p.x, p.y).along);"
                   "const x = p.x + (q.x - p.x) * 0.8, y = p.y + (q.y - p.y) * 0.8;"
                   "const say = (o) => { const s = T.snap([west, east], x, y, null, o); return [s.shape.id, Math.round(s.dist)]; };"
                   "return [Math.round(Math.hypot(q.x - p.x, q.y - p.y)), say(bus(facing(west, x, y))), say(bus(facing(east, x, y))), say({maxPx: T.MAX_SNAP_PX})];")
    assert got[0] >= 30
    assert got[1][0] == "W" and got[1][1] >= 24 and got[2][0] == "E" and got[3][0] == "E"


def test_a_shape_that_runs_against_its_heading_is_still_taken_where_no_other_is_in_reach(js):
    # A one-way street, or a bus that backs up: the only shape in reach is its route's, and it is drawn there
    got = _run(js, "const e = shape('E', [0, 0, 3000, 0]), far = shape('W', [3000, 200, 0, 200]);"
                   "const s = T.snap([e, far], 500, 4, null, bus(facing(far, 500, 200))); return [s.shape.id, s.dist];")
    assert got == ["E", 4]


def test_from_its_second_report_on_a_bus_is_put_as_before_the_mend(js):
    # Runs along route 118 either way, with stops, steps back and positions off by up to 15 px: the first
    # report without a heading, the later ones with headings of every kind (true, 180 degrees off, random,
    # 0). Each run report by report as the same run without any heading: on a shape, the heading is not asked
    rng = random.Random(11)
    runs = []
    for k in range(24):
        along, step, out = rng.uniform(400, 8000), rng.choice([-1, 1]) * rng.uniform(60, 500), []
        for i in range(30):
            along = min(8600, max(60, along + (0 if rng.random() < 0.3 else step) + rng.uniform(-50, 50)))
            out.append([along, rng.uniform(-15, 15), rng.uniform(-15, 15), None if i == 0 else rng.choice([0, 1, 2, 3])])
        runs.append(out)
    got = _run(js, "let differ = 0, n = 0; const ids = new Set();"
                   "for (const r of arg.runs) {"
                   "  const pts = r.map(([along, dx, dy, kind]) => { const p = T.pointAt(north, along), true_ = p.bearing;"
                   "    return [p.x + dx, p.y + dy, kind === null ? null : [true_, true_ + 180, (along * 7) % 360, 0][kind]]; });"
                   "  const a = run([north, south], pts), b = run([north, south], pts, () => ({maxPx: T.MAX_SNAP_PX}));"
                   "  n += a.length; a.forEach((row, i) => { ids.add(row[0]); if (JSON.stringify(row) !== JSON.stringify(b[i])) differ++; }); }"
                   "return [n, differ, [...ids].sort()];", runs=runs)
    assert got == [720, 0, ["N", "S"]]


def test_trains_trolleys_and_shapes_that_say_their_direction_are_put_as_before(js):
    # A train or a trolley is given `way` and its heading (viewer/transit.js): on shapes that say nothing (the
    # published route files) the heading still decides nothing for them, as with the published scripts ...
    rng = random.Random(5)
    reports = [[1500 + rng.uniform(-300, 300), rng.uniform(-8, 14), rng.choice([None, 0, 54, 144, 324])] for _ in range(200)]
    got = _run(js, "const e = shape('E', [0, 0, 3000, 0]), w = shape('W', [3000, 6, 0, 6]);"
                   "const first = (o) => arg.reports.map(([x, y, h]) => T.snap([e, w], x, y, null, o(h)).shape.id);"
                   "const told = [shape('E', [0, 0, 3000, 0], {dir: '1', to: ['East']}), shape('W', [3000, 6, 0, 6], {dir: '0', to: ['West']})];"
                   "return [first((h) => ({maxPx: T.MAX_SNAP_PX, way: {}, dest: 'Media', heading: h})), first(() => ({maxPx: T.MAX_SNAP_PX})),"
                   "        run([e, w], arg.reports, (h) => ({maxPx: T.RAIL_SNAP_PX, track: true, way: {}, dest: 'Media', heading: h})),"
                   "        run([e, w], arg.reports, () => ({maxPx: T.RAIL_SNAP_PX, track: true})),"
                   # ... and a bus on shapes that do say which way they lead (no route file has such) takes the nearer
                   "        arg.reports.map(([x, y, h]) => T.snap(told, x, y, null, bus(h)).shape.id), arg.reports.map(([x, y]) => T.snap(told, x, y, null, {maxPx: T.MAX_SNAP_PX}).shape.id)];",
               reports=reports)
    assert got[0] == got[1] and set(got[0]) == {"E", "W"}
    assert got[2] == got[3]
    assert got[4] == got[5] and set(got[4]) == {"E", "W"}


def test_the_number_and_the_page_that_hands_the_heading_on(js):
    assert js("return T.AGAINST_DEG;") == 120
    # viewer/transit.js gives a bus's reported heading to the snapping, and no `way` (a bus keeps to no track)
    src = (CORE.parent / "transit.js").read_text()
    assert "else opts.heading = heading;" in src and 'const way = kind === "bus" ? null : v?.way || {};' in src
