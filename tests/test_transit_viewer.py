"""viewer/transit_core.js: snapping, motion, sprite choice, the status line's words.

Runs the module in Chromium (Playwright), as tests/test_viewer.py does for
projection.js. The layer in the page (viewer/transit.js: what it asks for,
what it draws, where it is on) is tested in tests/test_viewer.py."""

import json
import re

import pytest

from pixelmedia.projection import REPO_ROOT

CORE = REPO_ROOT / "viewer" / "transit_core.js"


@pytest.fixture(scope="module")
def js():
    from playwright.sync_api import sync_playwright

    src = CORE.read_text()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.set_content("<html></html>")
        page.add_script_tag(content=src + "\nwindow.T = { prepareShape, pointAt, projectOnto, snap, inTunnel, positionOf,"
                                          " planMove, motionAt, pickByBearing, carLayout,"
                                          " pointInPolygon, describe, invert2, pxToGround, bearingOf, mToPx, pxToM, lengthM, onRoute,"
                                          " RAIL_SNAP_PX, trackCars, extendBack, hiddenByTree, statusText, clockText, STALE_S };"
                                          " window.__ready = true;", type="module")
        page.wait_for_function("window.__ready === true")

        def run(expr, arg=None):
            return page.evaluate(f"(arg) => {{ const T = window.T; {expr} }}", arg)

        yield run
        browser.close()


# Two directions of one street: eastbound along y = 0, westbound along y = 6
SHAPES = ("const east = T.prepareShape({id: 'E', pts: [0, 0, 1000, 0], tunnels: [[400, 600]]});"
          "const west = T.prepareShape({id: 'W', pts: [1000, 6, 0, 6], tunnels: []});")


def test_point_at_and_projection(js):
    got = js(SHAPES + "return [T.pointAt(east, 250), T.projectOnto(west, 300, 10)];")
    assert got[0]["x"] == pytest.approx(250) and got[0]["y"] == pytest.approx(0)
    assert got[1]["along"] == pytest.approx(700) and got[1]["dist"] == pytest.approx(4)


def test_snap_keeps_a_vehicle_on_its_direction(js):
    # Halfway between the two shapes, a vehicle that was moving east stays on the eastbound shape
    got = js(SHAPES + "const prev = {shape: east, along: 200};"
                      "const s = T.snap([west, east], 260, 3.2, prev); return [s.shape.id, s.along];")
    assert got == ["E", pytest.approx(260)]
    # Without history the nearer shape wins
    assert js(SHAPES + "return T.snap([east, west], 260, 4).shape.id;") == "W"
    # Far from every shape: off-route
    assert js(SHAPES + "return T.snap([east, west], 260, 200);") is None


def test_backward_jump_on_same_shape_is_penalized(js):
    got = js(SHAPES + "const prev = {shape: east, along: 600};"
                      "return T.snap([east, west], 300, 3.4, prev).shape.id;")
    assert got == "W"  # moving 300 px backward on E is unlikely; W is going that way


def test_tunnel(js):
    assert js(SHAPES + "return [T.inTunnel(east, 500), T.inTunnel(east, 700)];") == [True, False]


def test_glide_follows_the_shape_around_a_corner(js):
    got = js("const s = T.prepareShape({id: 'L', pts: [0, 0, 100, 0, 100, 100], tunnels: []});"
             "const a = T.positionOf({shape: s, along: 50}), b = T.positionOf({shape: s, along: 150});"
             "const m = T.planMove(a, b); return [m.kind, T.motionAt(m, 0.5), T.motionAt(m, 1)];")
    assert got[0] == "along"
    assert got[1]["x"] == pytest.approx(100) and got[1]["y"] == pytest.approx(0)  # at the corner, not cutting it
    assert got[2]["x"] == pytest.approx(100) and got[2]["y"] == pytest.approx(50)


def test_long_moves_jump(js):
    got = js("return T.planMove({x: 0, y: 0, angle: 0}, {x: 9000, y: 0, angle: 0}).kind;")
    assert got == "jump"


def test_point_in_polygon(js):
    sq = [0, 0, 10, 0, 10, 10, 0, 10]
    assert js("return [T.pointInPolygon(arg, 5, 5), T.pointInPolygon(arg, 15, 5)];", sq) == [True, False]


def test_describe(js):
    got = js("return [T.describe({kind: 'bus', route: '110', dest: '69th St Transit Center', late: 3}),"
             " T.describe({kind: 'trolley', route: 'D1', dest: 'Media', late: -1}),"
             " T.describe({kind: 'rail', line: 'Media/Wawa', id: '3723', dest: 'Wawa', late: 0}),"
             " T.describe({kind: 'bus', route: '118', dest: '', late: null})];")
    assert got == ["Route 110 bus to 69th St Transit Center, 3 min. late", "Route D1 trolley to Media, 1 min. early",
                   "Media/Wawa Line train 3723 to Wawa, on time", "Route 118 bus"]
    # A vehicle of the made-up replay says that it is one, after the same words. And no kind has words of
    # its own any more: the parent's elevated line had a sentence that named it (D2: this town has none)
    got = js("return [T.describe({kind: 'trolley', route: 'D1', dest: 'Media', late: 4}, true),"
             " T.describe({kind: 'el', route: 'L1', dest: '', late: null})];")
    assert got == ["Route D1 trolley to Media, 4 min. late (made up for a try-out, not a real vehicle)", "Route L1 bus"]


def test_nothing_of_the_parents_elevated_line_or_its_timetable_is_left():
    # D2. The timetable trains, their clock and the placeholder point of the parent's downtown station are
    # gone from the module, not switched off in it
    src = CORE.read_text()
    exported = set(re.findall(r"^export (?:function|const) (\w+)", src, re.M))
    assert not exported & {"elTrains", "servicesFor", "nyClock", "isPlaceholder", "PLACEHOLDER"}, exported
    for gone in ("el_schedule", "Market-Frankford", "scheduled position", "Suburban Station", "30th Street"):
        assert gone not in src, gone
    layer = (REPO_ROOT / "viewer" / "transit.js").read_text()
    for gone in ("el_schedule", "elTrains", "\"L1\"", "kinds.el", "isPlaceholder", "schedule"):
        assert gone not in layer, gone


# --- the status line (D9: a town with one trolley, and sometimes none) ---------------------------
# 9:41:20 p.m. EST on Nov. 25, 2026
FETCHED = 1795660880


def _status(js, **state):
    return js("return T.statusText(arg);", {"nowS": FETCHED + 20, **state})


def test_status_line_counts_the_vehicles_on_the_map_and_says_when_there_are_none(js):
    assert js("return [T.clockText(arg), T.clockText(arg - 12 * 3600), T.STALE_S];", FETCHED) == ["9:41 p.m.", "9:41 a.m.", 120]
    # the empty town: a good file with nobody in it reads as a sentence, not as a fault
    assert _status(js, fetched=FETCHED, count=0) == "No SEPTA vehicles on the map right now; updated at 9:41 p.m."
    assert _status(js, fetched=FETCHED, count=1) == "One SEPTA vehicle on the map; updated at 9:41 p.m."
    assert _status(js, fetched=FETCHED, count=4) == "Four SEPTA vehicles on the map; updated at 9:41 p.m."
    assert _status(js, fetched=FETCHED, count=12) == "12 SEPTA vehicles on the map; updated at 9:41 p.m."
    # no seconds (the line is read out when it changes, and a file comes every 15 s), no second period
    # after "p.m.", and no word of the parent's timetable trains
    for count in (0, 1, 4):
        said = _status(js, fetched=FETCHED, count=count)
        assert said.endswith("p.m.") and not said.endswith("..") and ":20" not in said and "El " not in said


def test_status_line_before_the_first_file_when_it_is_missing_and_when_it_is_stale(js):
    assert _status(js, fetched=0) == "Loading live transit…"
    assert _status(js, fetched=0, failed=True) == "Live transit is unavailable right now."
    # a file older than two minutes: the count is not given, the vehicles may be anywhere by now
    stale = "SEPTA's live data hasn't updated since 9:41 p.m.; vehicles may be out of date."
    assert _status(js, fetched=FETCHED, count=3, nowS=FETCHED + 121) == stale
    assert _status(js, fetched=FETCHED, count=3, nowS=FETCHED + 120) == "Three SEPTA vehicles on the map; updated at 9:41 p.m."
    # the file went missing after it had been read: the last one stands until it is stale
    assert _status(js, fetched=FETCHED, count=3, failed=True) == "Three SEPTA vehicles on the map; updated at 9:41 p.m."
    assert _status(js, fetched=FETCHED, count=3, failed=True, nowS=FETCHED + 500) == stale


def test_status_line_says_that_made_up_vehicles_are_made_up(js):
    # scripts/38b_live_replay.py marks its file; the line never calls those vehicles SEPTA's
    said = [_status(js, fetched=FETCHED, count=4, madeUp=True), _status(js, fetched=FETCHED, count=0, madeUp=True),
            _status(js, fetched=FETCHED, count=4, madeUp=True, nowS=FETCHED + 300)]
    assert said == ["Made-up vehicles for a try-out, not SEPTA's: four on the map; updated at 9:41 p.m.",
                    "Made-up vehicles for a try-out, not SEPTA's: none on the map right now; updated at 9:41 p.m.",
                    "Made-up vehicles for a try-out, not SEPTA's: the replay has not moved since 9:41 p.m."]
    assert not [s for s in said if "SEPTA vehicle" in s or "SEPTA's live data" in s]


# --- the files the layer reads, where they have been built on this machine --------------------------
TRANSIT = REPO_ROOT / "output" / "media" / "transit"


def test_built_files_have_what_the_layer_reads(js):
    release = re.search(r'export const GTFS_RELEASE = "([^"]+)"', (REPO_ROOT / "viewer" / "transit.js").read_text()).group(1)
    if not (TRANSIT / release / "routes.json").exists() or not (TRANSIT / "sprites.json").exists():
        pytest.skip("transit files not built on this machine")
    index = json.loads((TRANSIT / release / "routes.json").read_text())
    sprites = json.loads((TRANSIT / "sprites.json").read_text())
    kinds = {r["kind"] for r in index["routes"].values()}
    assert kinds <= {"bus", "trolley", "rail"} and "D1" in index["routes"] and index["routes"]["D1"]["kind"] == "trolley"
    assert kinds | {"bus"} <= set(sprites["kinds"]) and "el" not in sprites["kinds"]     # an unknown route is drawn as a bus
    assert set(index["rail_lines"].values()) <= {r for r, v in index["routes"].items() if v["kind"] == "rail"}
    for rid in index["routes"]:
        shapes = json.loads((TRANSIT / release / "routes" / f"{rid}.json").read_text())["shapes"]
        assert shapes and all(len(sh["pts"]) >= 4 and len(sh["pts"]) % 2 == 0 for sh in shapes), rid
        assert all(sh.get("tunnels", []) == [] for sh in shapes), "this town has no tunnel"
    assert not (TRANSIT / release / "el_schedule.json").exists() and not (TRANSIT / release / "routes" / "L1.json").exists()
    # "city" is drawn ground (D1): the main street's middle and the rail station are on it, the corner of
    # the canvas no frame covers is not
    assert len(index["city"]) >= 6 and len(index["city"]) % 2 == 0
    got = js("return arg.pts.map(([x, y]) => T.pointInPolygon(arg.city, x, y));",
             {"city": index["city"], "pts": [[3517, 2823], [3976, 4068], [7700, 300], [300, 4800]]})
    assert got == [True, True, False, False]
    assert sprites["ground_to_px"] == [pytest.approx(r, abs=1e-6) for r in A]


# --- natural layout (Nov. 14 fix: vehicles looked slanted, train cars uneven on curves) ---------
# The map camera foreshortens: 1 m of ground is 2.4-3.4 map px depending on direction
# (scripts/37_vehicle_sprites.py "ground_to_px"). Layout must happen in meters.
A = [[2.00609301, -2.76115015], [-1.952428, -1.41852197]]  # px = A @ (east, north), the map's camera


def _kind(n=72, length=16.8, gap=1.0):
    return {"length_m": length, "gap_m": gap, "trucks": [0.15, 0.85],
            "sprites": [{"bearing": i * 360 / n, "id": i} for i in range(n)]}


def _ground_shape(js_points_m):
    # A track given in ground meters, turned into map px with the camera matrix
    return ("const A = arg.A; const toPx = ([e, n]) => [A[0][0] * e + A[0][1] * n, A[1][0] * e + A[1][1] * n];"
            "const pts = arg.pts.flatMap(toPx); const inv = T.invert2(A);"
            "const s = T.prepareShape({id: 'S', pts, tunnels: []}, inv);")


def test_cars_are_evenly_spaced_in_meters_whatever_the_direction(js):
    # Due north then due east: the two legs have different px per meter on screen
    pts = [[0, 0], [0, 300], [300, 300]]
    got = js(_ground_shape(pts) + "const cars = T.carLayout(s, T.mToPx(s, 290), arg.kind, 6, inv);"
             "return cars.map(c => T.pxToGround(inv, c.x, c.y).concat([c.sprite.bearing]));",
             {"A": A, "pts": pts, "kind": _kind()})
    assert len(got) == 6
    # Centers 17.8 m apart along the track (car length + gap)
    import math
    for a, b in zip(got, got[1:]):
        if a[0] < 1 and b[0] < 1:  # both on the straight north leg
            assert math.dist(a[:2], b[:2]) == pytest.approx(17.8, abs=0.05)
    # On the straight north leg every car points due north, with the same sprite
    north = [c for c in got if c[1] < 280]
    assert north and all(c[2] == 0 for c in north)


def test_car_on_a_curve_sits_on_the_chord_between_its_trucks(js):
    import math
    # A 90-degree arc of radius 50 m (a tight curve), north then turning east
    arc = [[50 - 50 * math.cos(math.radians(t)), 50 * math.sin(math.radians(t))] for t in range(0, 91, 3)]
    pts = [[0, -100]] + arc + [[150, 50]]
    got = js(_ground_shape(pts) + "const L = T.lengthM(s); const cars = T.carLayout(s, T.mToPx(s, 100 + 39), arg.kind, 1, inv);"
             "const c = cars[0]; return [T.pxToGround(inv, c.x, c.y), c.sprite.bearing, c.bearing];",
             {"A": A, "pts": pts, "kind": _kind()})
    (e, n), sprite_bearing, bearing = got
    # Halfway around the arc the car points about 45 degrees (north-east), not 0 or 90
    assert 35 < bearing < 55
    assert abs(sprite_bearing - bearing) <= 2.5  # 72 headings: within half a 5-degree step
    # The car's center is inside the curve (on the chord), not on the rail
    assert math.hypot(e - 50, n - 0) < 50


def test_pick_by_bearing_wraps(js):
    sprites = _kind(n=8)["sprites"]
    assert js("return T.pickByBearing(arg, 350).bearing;", sprites) == 0
    assert js("return T.pickByBearing(arg, 100).bearing;", sprites) == 90


def test_glide_is_steady_in_meters(js):
    # Along an L whose legs differ in px per meter, halfway in time is halfway in meters
    pts = [[0, 0], [0, 100], [100, 100]]
    got = js(_ground_shape(pts) + "const a = T.positionOf({shape: s, along: T.mToPx(s, 50)}, 0, 0, 0, inv);"
             "const b = T.positionOf({shape: s, along: T.mToPx(s, 150)}, 0, 0, 0, inv);"
             "const m = T.planMove(a, b, inv); const p = T.motionAt(m, 0.5); return T.pxToM(s, p.along);",
             {"A": A, "pts": pts})
    assert got == pytest.approx(100, abs=0.1)


def test_snapping_onto_the_road_does_not_turn_the_vehicle_sideways(js):
    # A bus 6 px beside its eastbound shape, heading east, snaps onto it: the short
    # sideways hop must not become its heading
    pts = [[0, 0], [300, 0]]
    got = js(_ground_shape(pts) + "const p = T.mToPx(s, 100); const at = T.pointAt(s, p);"
             "const from = {x: at.x, y: at.y - 6, bearing: 90};"
             "const to = T.positionOf({shape: s, along: p}, 0, 0, 0, inv);"
             "const m = T.planMove(from, to, inv); return [T.motionAt(m, 0.3).bearing, to.bearing];",
             {"A": A, "pts": pts})
    assert got[0] == pytest.approx(90, abs=1) and got[1] == pytest.approx(90, abs=1)


def test_a_vehicle_caught_mid_move_onto_its_route_keeps_gliding_along_it(js):
    # Update 1 hops a bus onto its route (a straight "line" move). Update 2 arrives
    # just before that move ends: the bus must glide along the route from there,
    # not fall back to a straight line forever (Nov. 14: no vehicle ever glided)
    pts = [[0, 0], [300, 0]]
    got = js(_ground_shape(pts) + "const p1 = T.mToPx(s, 100), p2 = T.mToPx(s, 140); const at = T.pointAt(s, p1);"
             "const m1 = T.planMove({x: at.x, y: at.y - 6, bearing: 90}, T.positionOf({shape: s, along: p1}), inv);"
             "const mid = T.onRoute(T.motionAt(m1, 0.98), m1);"
             "const m2 = T.planMove(mid, T.positionOf({shape: s, along: p2}), inv); return m2.kind;",
             {"A": A, "pts": pts})
    assert got == "along"


# --- train physics (Nov. 18: trains turned sideways, lost cars, misbehaved by the river) ---------
# A replay of 33 live updates through the viewer found 60% of train frames drawn as a single
# car on a straight-line move: trains only snapped to their own line, only within 60 px, and
# any change of shape (or a step backward) fell back to a straight line.

def test_rail_snaps_to_another_lines_track_but_prefers_its_own(js):
    got = js(SHAPES + "const other = T.prepareShape({id: 'O', pts: [0, 40, 1000, 40], tunnels: []});"
             # On another line's track only: snaps there
             "const a = T.snap([east], 500, 42, null, {others: [other], maxPx: T.RAIL_SNAP_PX});"
             # Shared corridor, own line 10 px off and the other 2 px off: own line wins
             "const b = T.snap([east], 500, 10, null, {others: [T.prepareShape({id: 'O2', pts: [0, 12, 1000, 12], tunnels: []})],"
             " maxPx: T.RAIL_SNAP_PX});"
             "return [a && a.shape.id, b && b.shape.id];")
    assert got == ["O", "E"]


def test_rail_snaps_farther_off_the_track_than_a_bus(js):
    got = js(SHAPES + "return [T.snap([east], 500, -90), T.snap([east], 500, -90, null, {maxPx: T.RAIL_SNAP_PX}) !== null];")
    assert got == [None, True]


def test_a_move_onto_an_overlapping_shape_glides_along_it(js):
    # Two shapes on the same track (e.g. two lines through one corridor): the train moves
    # from A to B and must glide on the track, not collapse into a straight-line move
    got = js("const a = T.prepareShape({id: 'A', pts: [0, 0, 1000, 0], tunnels: []});"
             "const b = T.prepareShape({id: 'B', pts: [200, 3, 1000, 3, 1000, 800], tunnels: []});"
             "const from = T.positionOf({shape: a, along: 300}), to = T.positionOf({shape: b, along: 900});"
             "const m = T.planMove(from, to, undefined, {maxPx: T.RAIL_SNAP_PX, track: true});"
             "const mid = T.motionAt(m, 0.5); return [m.kind, m.shape && m.shape.id, !!mid.shape, Math.round(mid.y)];")
    assert got[:3] == ["along", "B", True]


def test_a_small_step_backward_holds_still(js):
    got = js(SHAPES + "const from = T.positionOf({shape: east, along: 500}), to = T.positionOf({shape: east, along: 480});"
             "const m = T.planMove(from, to, undefined, {track: true}); const p = T.motionAt(m, 0.5), e = T.motionAt(m, 1);"
             "return [m.kind, Math.round(p.along), Math.round(e.along), !!e.shape];")
    assert got == ["along", 500, 500, True]


def test_a_train_is_never_drawn_on_a_straight_line(js):
    # Off every track, or coming onto the track from off it: a jump, never a "line" move
    got = js(SHAPES + "const on = T.positionOf({shape: east, along: 500});"
             "return [T.planMove({x: 500, y: 300, bearing: 0}, on, undefined, {track: true}).kind,"
             " T.planMove(on, {x: 520, y: 300, bearing: 0}, undefined, {track: true}).kind];")
    assert got == ["jump", "jump"]


def test_a_train_entering_a_tunnel_loses_only_the_cars_inside(js):
    # Tunnel on E from 400 to 600 px; lead car's middle at 430 px: cars of 100 px. The lead
    # is underground, the cars behind it are still outside and must stay drawn
    got = js(SHAPES + "const kind = {length_m: 100, gap_m: 0, trucks: [0.15, 0.85], sprites: [{bearing: 90}]};"
             "const cars = T.trackCars(T.positionOf({shape: east, along: 430}), kind, 3, undefined, true);"
             "return cars.map((c) => Math.round(c.along));")
    assert got == [330, 230]


def test_a_train_at_the_start_of_its_shape_keeps_its_trailing_cars(js):
    # A shape can start in the middle of the network. A train there sat at its shape's very start
    # and only the lead car was drawn. The shape is extended back along the track that
    # leads into it (another line's shape through the same point, same direction).
    got = js("const lead = T.prepareShape({id: 'IN', pts: [-500, 2, 600, 2], tunnels: [[300, 400]]});"
             "const back = T.prepareShape({id: 'BACK', pts: [600, 0, -500, 0], tunnels: []});"  # opposite direction
             "const s = T.prepareShape({id: 'S', pts: [0, 0, 1000, 0], tunnels: []});"
             "T.extendBack(s, [back, lead]);"
             "const kind = {length_m: 100, gap_m: 0, trucks: [0.15, 0.85], sprites: [{bearing: 90}]};"
             "const all = T.trackCars(T.positionOf({shape: s, along: 50}), kind, 4);"
             "const shown = T.trackCars(T.positionOf({shape: s, along: 50}), kind, 4, undefined, true);"
             "return [s.ext && s.ext.from, all.map((c) => Math.round(c.x)), shown.length];")
    assert got[0] == "IN"
    assert got[1] == [50, -50, -150, -250]  # every car, the trailing ones on the track behind
    assert got[2] == 3  # IN's tunnel (along 300-400, x -200 to -100) hides the car at -150


def test_a_tree_hides_a_vehicle_behind_it_but_not_one_in_front(js):
    # A canopy pixel at map y 100 whose trunk stands 20 px lower (y 120)
    got = js("return [T.hiddenByTree(20, 100, 110), T.hiddenByTree(20, 100, 120), T.hiddenByTree(20, 100, 130),"
             " T.hiddenByTree(0, 100, 50)];")
    # Bus at y 110 (behind the trunk, under the canopy): hidden. Level with it: hidden.
    # At y 130 (in front, nearer the viewer): drawn over the tree. No tree: drawn.
    assert got == [True, True, False, False]
