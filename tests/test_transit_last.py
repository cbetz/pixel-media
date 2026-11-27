"""Round VR5, lane LAST: a spur of a bus route's line, and the last small notes of round VR4's reviews.

- THE SPUR (src/pixelmedia/transit.py spurs, remove_spurs; scripts/35_build_transit.py). Where the bus that
  runs the trolley's line leaves the trolley's street, the timetable's own line bears 27 degrees left off
  the street for 13.4 m and there turns 89 degrees right onto the cross street. The real bus of Nov. 27,
  2026 turned without going there, and the page drew it on that stretch, 87 degrees off its heading. The
  build leaves such a stretch out of a BUS shape, never out of a rail or trolley shape, and says which
  points it left out of which shape.
- A tap (viewer/transit_core.js describe): what a live file hands over is said only where it is a text (a
  route, a line and a train's number: a text or a number). A tap on a vehicle whose destination was an
  object that cannot be made into a text threw.
- One record of odd make (viewer/transit.js apply): it costs the page that record and no other. The object
  {"toString": 1} as src, as id or as cars threw inside apply(), and every vehicle of that answer was lost.
- What the site's check says of a stamp that is no stamp (scripts/45_build_site.py stamps): that the page
  puts it into the addresses only where the page's own rule takes it for one.

The rule of the spur runs in Python on made-up lines in ground meters (x east, y north). The page's rules
run in Chromium, in a page of the page tests' own browser (tests/test_viewer.py browser: one Playwright a
module), so that the page tests can live in this file; the site and the made-up feed are tests/test_viewer.py's,
the page with its route files tests/test_transit_way_page.py's.
"""

import json
import math
import re

import numpy as np
import pytest
from shapely.geometry import Point, box

import test_transit as tt
import viewer_site as vs
from pixelmedia import transit as tr
from pixelmedia.projection import REPO_ROOT
from test_transit_viewer import CORE
from test_transit_way_page import _page
from test_viewer import READ_NOW, VEHICLES, _on_screen, browser, feed, open_page, site, vehicle  # noqa: F401  (browser, open_page, site: fixtures)


# --- the spur: the rule on made-up lines -------------------------------------------------------------------

def _walk(*legs, heading=0.0, start=(0.0, 0.0)):
    """A line in meters: from `start` heading east, each leg (a turn to the LEFT in degrees, then so many
    meters). The line's point 0 is `start`; the turn of leg k is made at point k - 1."""
    pts, (x, y) = [start], start
    for turn, length in legs:
        heading += turn
        x, y = x + length * math.cos(math.radians(heading)), y + length * math.sin(math.radians(heading))
        pts.append((x, y))
    return pts


def _left_out(points, near=None):
    """Which points of a line the rule leaves out (indices), and the line that is left."""
    x, y = np.asarray(points, float).T
    rx, ry, gone = tr.remove_spurs(x, y, near)
    out = sorted(i for g in gone for i in g["points"])
    assert [tuple(p) for p in np.column_stack([rx, ry])] == [tuple(map(float, p)) for i, p in enumerate(points) if i not in out]
    assert tr.spurs(rx, ry) == [] or near is not None     # what comes out has no spur by the same rule
    return out


# The spur of Nov. 27, 2026 as the timetable has it: the street, 27.3 degrees left for 13.4 m, 89 degrees
# right, and on (points 19, 20, 21 of shape 319621 are points 1, 2, 3 here)
SPUR = [(0, 100), (27.3, 13.4), (-89.0, 30.5), (0, 100)]
# ... and with a bend after it, so that each of its five points is one a route file keeps
BENT = SPUR[:3] + [(-12, 100)]
flip = lambda legs: [(-turn, length) for turn, length in legs]


def test_the_constants_are_in_ground_meters_and_degrees_and_say_what_was_found():
    assert (tr.SPUR_MAX_M, tr.SPUR_TURN_DEG, tr.SPUR_BACK_DEG, tr.SPUR_ASIDE_DEG, tr.SPUR_CORNER_DEG) == (15.0, 60.0, 150.0, 20.0, 30.0)
    # The stretch found is 13.4 m in the timetable's own line: longer than a bus (12.2 m), shorter than the limit
    assert 12.2 < 13.4 < tr.SPUR_MAX_M


def test_a_step_aside_and_sharply_on_shorter_than_the_limit_is_left_out():
    assert _left_out(_walk(*SPUR)) == [2]
    (spur,) = tr.spurs(*np.asarray(_walk(*SPUR), float).T)
    assert spur["tip"] == 2 and spur["points"] == [2]
    assert (round(spur["aside_m"], 1), round(spur["turn_deg"], 1), round(spur["aside_deg"], 1), round(spur["corner_deg"], 1)) == (13.4, 89.0, 27.3, 61.7)
    # To either side, and the same point of the same line run the other way (the route's other direction)
    assert _left_out(_walk(*flip(SPUR))) == [2]
    assert _left_out(_walk(*SPUR)[::-1]) == [2] and _left_out(_walk(*flip(SPUR))[::-1]) == [2]
    # The line then runs straight from the point before the tip to the point after it: one bend at each,
    # to one side, and no sharp turn is left
    x, y = np.asarray(_walk(*SPUR), float).T
    rx, ry, _ = tr.remove_spurs(x, y)
    seg = np.diff(np.column_stack([rx, ry]), axis=0)
    turns = [math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1])) for a, b in zip(seg, seg[1:])]
    assert [round(t, 1) for t in turns] == [-38.1, -23.6] and round(sum(turns), 1) == -61.7
    # Whatever the way in and the way on are drawn in: many short pieces turn nowhere
    pieces = [(0, 7)] * 14 + [(27.3, 13.4), (-89.0, 6)] + [(1, 6), (-1, 6)] * 8
    assert _left_out(_walk(*pieces)) == [15]
    # A stretch that is itself drawn in pieces goes with its tip
    assert _left_out(_walk((0, 100), (27, 5), (2, 4), (-2, 4), (-89, 30), (0, 100))) == [2, 3, 4]
    assert _left_out(_walk((0, 100), (27, 5), (2, 4), (-2, 4), (-89, 30), (0, 100))[::-1]) == [2, 3, 4]
    # ... in ONE look (with the tip alone left out, the point before a tip of 62 degrees turns too little to be the
    # next tip, and the stretch would stay)
    pieces = _walk((0, 100), (25, 5), (1, 4), (-1, 4), (-62, 30), (0, 100))
    assert [spur["points"] for spur in tr.spurs(*np.asarray(pieces, float).T)] == [[2, 3, 4]] and _left_out(pieces) == [2, 3, 4]
    # Other corners and other steps: a right angle, a step of 5 m, 40 degrees aside
    assert _left_out(_walk((0, 100), (30, 10), (-120, 100))) == [2]
    assert _left_out(_walk((0, 100), (-40, 5), (100, 100))) == [2]
    # The corner drawn as two steps (one bus route of the timetable does: 90 left, 13 m, 88 right, 12 m, 92 left)
    assert _left_out(_walk((0, 100), (89.8, 13.4), (-88.3, 12.0), (91.9, 100))) == [1, 3]


@pytest.mark.parametrize("name, legs", [
    ("a street corner: one turn of 90 degrees between long legs", [(0, 100), (90, 100)]),
    ("a block gone round: four such turns", [(0, 100), (90, 60), (90, 70), (90, 100), (90, 170)]),
    ("the block's sides drawn in short pieces", [(0, 7)] * 9 + [(90, 6)] * 1 + [(0, 6)] * 9 + [(90, 5)] + [(0, 5)] * 12 + [(90, 8)] + [(0, 8)] * 9),
    ("a block with sides of 16 m", [(0, 100), (-90, 16), (90, 16), (90, 16), (-90, 100)]),
    ("a hairpin of long legs, one point", [(0, 100), (177, 100)]),
    ("a hairpin of long legs, two points 10 m apart", [(0, 100), (90, 10), (90, 100)]),
    ("a hairpin that swings out first", [(0, 100), (-25, 10), (100, 8), (105, 100)]),
    ("a hairpin of one point that swings out first", [(0, 100), (-25, 10), (175, 100)]),
    ("a turning loop at a line's end, round a small block", [(0, 100), (90, 12), (90, 12), (90, 12)]),
    ("a turning loop at a line's end that swings out first", [(0, 100), (-27, 9), (72, 11), (90, 11), (90, 11), (63, 9)]),
    ("a turning loop of gentle turns", [(0, 100), (-30, 10)] + [(45, 11.5)] * 7),
    ("a gentle S-bend", [(0, 100), (30, 5), (-30, 100)]),
    ("a change of lane as bus route 110 has one", [(0, 100), (-31.4, 4.6), (28.1, 100)]),
    ("a long S-bend of sharp turns", [(0, 100), (70, 40), (-70, 100)]),
    ("a step aside onto a way beside its own, as bus route 118 has one",
     [(0, 100), (86.9, 2.9), (-3.8, 1.5), (-27.9, 1.2), (-3.7, 1.1), (-14.8, 1.6), (-15.6, 3.1), (-8.8, 11.5), (-1.3, 100)]),
    ("a step aside and on in the same direction (two sharp turns that undo one another)", [(0, 100), (90, 10), (-90, 100)]),
    ("a line that begins with a short stretch", [(0, 5), (90, 100)]),
    ("a line that ends with a short stretch", [(0, 100), (90, 5)]),
    ("a line that begins at the place where it would leave its way", [(27.3, 13.4), (-89.0, 100)]),
    ("a line that ends on the stretch", [(0, 100), (27.3, 13.4)]),
    ("a line of two points", [(0, 100)]),
    ("a line of three points", [(0, 100), (90, 5)]),
])
def test_what_a_street_does_is_kept(name, legs):
    for line in (_walk(*legs), _walk(*flip(legs)), _walk(*legs)[::-1]):
        assert _left_out(line) == [], name


@pytest.mark.parametrize("what, legs, out", [
    # the stretch: shorter than SPUR_MAX_M
    ("14.5 m aside", [(0, 100), (27, 14.5), (-89, 100)], [2]), ("15.5 m aside", [(0, 100), (27, 15.5), (-89, 100)], []),
    # the tip: SPUR_TURN_DEG to SPUR_BACK_DEG
    ("a tip of 60.5", [(0, 100), (25, 10), (-60.5, 100)], [2]), ("a tip of 59.5", [(0, 100), (25, 10), (-59.5, 100)], []),
    ("a tip of 149.5", [(0, 100), (25, 10), (-149.5, 100)], [2]), ("a tip of 150.5", [(0, 100), (25, 10), (-150.5, 100)], []),
    # the other end: SPUR_ASIDE_DEG or more, the other way
    ("20.5 aside", [(0, 100), (20.5, 10), (-89, 100)], [2]), ("19.5 aside", [(0, 100), (19.5, 10), (-89, 100)], []),
    ("the same way", [(0, 100), (-27, 10), (-89, 100)], []),
    # the corner: SPUR_CORNER_DEG or more between the way in and the way on
    ("a corner of 30.5", [(0, 100), (40, 10), (-70.5, 100)], [2]), ("a corner of 29.5", [(0, 100), (40, 10), (-69.5, 100)], []),
    # the way on is the line's direction SPUR_MAX_M past the stretch: a bend sooner than that counts, one later does not
    ("round again within 10 m", [(0, 100), (87, 5), (-28, 10), (-45, 100)], []),
    ("round again after 20 m", [(0, 100), (87, 5), (-28, 20), (-45, 100)], [1]),
])
def test_the_edges_of_the_constants(what, legs, out):
    assert _left_out(_walk(*legs)) == out, what
    assert _left_out(_walk(*flip(legs))) == out, what
    n = len(legs)
    assert _left_out(_walk(*legs)[::-1]) == [n - i for i in out][::-1], what


def test_points_given_twice_two_spurs_in_a_row_and_a_spur_beside_a_lines_end():
    line = _walk(*SPUR)
    # A point given twice in a row is one point: the tip goes with its copies, and no other point does
    twice = [line[0], line[1], line[1], line[2], line[2], line[2], line[3], line[3], line[4]]
    assert _left_out(twice) == [3, 4, 5]
    (spur,) = tr.remove_spurs(*np.asarray(twice, float).T)[2]       # one spur, and its tip is the first copy
    assert (spur["tip"], spur["points"], len(spur["at"])) == (3, [3, 4, 5], 3)
    assert _left_out([line[0], line[0], line[1], line[2], line[3], line[4], line[4]]) == [3]
    # Two spurs in a row, 10 m and 40 m apart: both
    assert _left_out(_walk((0, 100), (27, 13), (-89, 10), (27, 13), (-89, 100))) == [2, 4]
    assert _left_out(_walk((0, 100), (27, 13), (-89, 40), (-27, 13), (89, 100))) == [2, 4]
    # A hook that curls (two turns to one side, then sharply to the other): one look names its tip, and the line that
    # is left has a spur again, one point farther back; it is looked at until it has none
    curl = _walk((0, 100), (25, 10), (27, 13), (-117, 100))
    assert [spur["points"] for spur in tr.spurs(*np.asarray(curl, float).T)] == [[3]] and _left_out(curl) == [2, 3]
    assert _left_out(curl[::-1]) == [1, 2]
    # A spur whose way in is the line's first 3 m, and one whose way on is its last 3 m: left out; the line's first
    # and last point are never
    assert _left_out(_walk((0, 3), (27, 13), (-89, 100))) == [2]
    assert _left_out(_walk((0, 100), (27, 13), (-89, 3))) == [2]
    for line in (_walk((0, 3), (27, 13), (-89, 100)), _walk(*SPUR), _walk((0, 100), (89.8, 13.4), (-88.3, 12.0), (91.9, 100))):
        x, y = np.asarray(line, float).T
        rx, ry, _ = tr.remove_spurs(x, y)
        assert (rx[0], ry[0], rx[-1], ry[-1]) == (*line[0], *line[-1])
        # ... and the same line again loses nothing more
        assert tr.remove_spurs(rx, ry)[2] == []


def test_only_spurs_on_or_beside_the_map_are_left_out_and_said():
    line = _walk(*SPUR)          # the tip at about (112, 6)
    here, far = box(0, -50, 200, 50), box(1000, 1000, 2000, 2000)
    assert _left_out(line, here) == [2] and _left_out(line, far) == []
    # ... within SPUR_MAX_M of the map counts (a part of the stretch may be on it), farther does not
    tip = Point(line[2])
    assert _left_out(line, tip.buffer(1).envelope) == [2]
    assert _left_out(line, box(tip.x + 14.5, tip.y - 1, tip.x + 20, tip.y + 1)) == [2]
    assert _left_out(line, box(tip.x + 15.5, tip.y - 1, tip.x + 20, tip.y + 1)) == []


# --- the spur: in the pieces of a shape and in the build ---------------------------------------------------

def _lonlat_of(points, at=(3000.0, 1500.0)):
    """A line given in meters around map px `at` of the viewer tests' map, as the lon/lat arrays a timetable has."""
    lon, lat = tr.px_to_lonlat(vs.cubic_fit(), at[0], at[1])
    x0, y0 = tr.local_m(lon, lat)
    x, y = np.asarray(points, float).T
    return tr.lonlat_from_local(x + float(x0), y + float(y0))


def test_a_bus_shape_loses_its_spur_and_a_rail_or_trolley_shape_never_does():
    fit = vs.cubic_fit()
    lon, lat = _lonlat_of(_walk(*BENT))
    gone = []
    (bus,) = tr.shape_pieces(lon, lat, fit, fit["bounds_wgs84"], "bus", None, left_out=gone)
    (tram,) = tr.shape_pieces(lon, lat, fit, fit["bounds_wgs84"], "trolley", None)
    (rail,) = tr.shape_pieces(lon, lat, fit, fit["bounds_wgs84"], "rail", None)
    assert len(tram["pts"]) == len(rail["pts"]) == 10 and tram == rail      # the timetable's five points
    assert len(bus["pts"]) == 8 and bus["pts"] == tram["pts"][:4] + tram["pts"][6:]   # the same line without its third
    # What was left out, as the build prints it: the point by its number in the timetable's line, where it is
    (said,) = gone
    assert (said["point"], said["of"], said["aside_m"], said["turn_deg"]) == (3, 5, 13.4, 89)
    assert said["px"] == tram["pts"][4:6] and (said["lon"], said["lat"]) == (float(lon[2]), float(lat[2]))
    # Nothing is said where nothing is asked, and a rail or trolley shape is given nothing to say
    for kind in ("trolley", "rail"):
        none = []
        tr.shape_pieces(lon, lat, fit, fit["bounds_wgs84"], kind, None, left_out=none)
        assert none == []
    # A spur far from the map is the timetable's own business: the line is cut to the map as it stands
    lon2, lat2 = _lonlat_of([(x - 30000, y) for x, y in _walk(*SPUR)] + [(-200, 0), (0, 0), (300, 0)])
    gone = []
    (piece,) = tr.shape_pieces(lon2, lat2, fit, fit["bounds_wgs84"], "bus", None, left_out=gone)
    assert gone == []


def _rows(sid, lon, lat):
    return [{"shape_id": sid, "shape_pt_lat": repr(float(b)), "shape_pt_lon": repr(float(a)), "shape_pt_sequence": str(i + 1)}
            for i, (a, b) in enumerate(zip(lon, lat))]


def _spur_gtfs(path, spur=True):
    """tests/test_transit.py's town with a bus route whose two shapes have the spur of Nov. 27 (one line run both
    ways), a third shape that is the first one again, a trolley route drawn on the same line, and a bus route
    that has none."""
    route = lambda rid, kind: {"route_id": rid, "route_type": kind, "route_short_name": rid, "route_long_name": "", "route_color": "DC2E6B"}
    line = _walk(*BENT) if spur else _walk((0, 100), (-61.7, 130))
    out, back = _lonlat_of(line), _lonlat_of(line[::-1])
    bus = {"routes": [route("ZB", "3"), route("T1", "0"), route("110", "3")],
           "trips": [{"route_id": "ZB", "shape_id": "out"}, {"route_id": "ZB", "shape_id": "back"}, {"route_id": "ZB", "shape_id": "out2"},
                     {"route_id": "T1", "shape_id": "tram"}, {"route_id": "110", "shape_id": "bus"}],
           "shapes": (_rows("out", *out) + _rows("back", *back) + _rows("out2", *out) + _rows("tram", *out)
                      + tt._shape_rows("bus", [(1000, 1000), (3000, 1000), (3000, 2000)]))}
    rail = {"routes": [{**route("MED", "2"), "route_long_name": "Media/Wawa Line"}], "trips": [{"route_id": "MED", "shape_id": "rail"}],
            "shapes": tt._shape_rows("rail", [(2700, 5000), (4000, 4100), (6000, 4000)])}
    return tt._gtfs_zip(path, bus, rail)


def test_the_build_leaves_the_spur_out_of_the_bus_shapes_and_says_which_points(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tr, "map_lattice", lambda meta: tt._lattice())
    tt._write_map(tmp_path, "t9")
    build = tt._script("35_build_transit.py")
    out = tmp_path / "output" / "media" / "transit" / "v202611010"
    build.main(["--version", "t9", "--root", str(tmp_path), "--gtfs", str(_spur_gtfs(tmp_path / "gtfs.zip")), "--no-tracks"])
    said, files = [line.strip() for line in capsys.readouterr().out.splitlines()], tt._files(out)
    shapes = lambda rid: {s["id"]: s["pts"] for s in json.loads(files[f"routes/{rid}.json"])["shapes"]}
    tram, zb = shapes("T1")["tram"], shapes("ZB")
    # The trolley's shape is the timetable's five points; each of the bus route's two is that line without its tip
    assert len(tram) == 10 and set(zb) == {"out", "back"}
    assert zb["out"] == tram[:4] + tram[6:] and zb["back"] == [v for i in range(6, -2, -2) for v in zb["out"][i:i + 2]]
    # Said for each shape that is written, with the point's number in the timetable's line and its place; the third
    # shape, which is the first one again, is neither written nor spoken of
    tip = f"map px ({tram[4]}, {tram[5]})): a spur, 13.4 m aside and a turn of 89 degrees on"
    assert [line for line in said if "left out" in line] == [
        line for line in said if line.startswith("ZB shape back: left out point 3 of 5 (lon ") and line.endswith(tip)] + [
        line for line in said if line.startswith("ZB shape out: left out point 3 of 5 (lon ") and line.endswith(tip)] + [
        "spurs left out of bus shapes (pixelmedia.transit.spurs): 2 points: ZB shape back point 3, ZB shape out point 3"]
    assert len([line for line in said if "left out point" in line]) == 2
    # The stamp is of the files as they are written
    index = json.loads(files["routes.json"])
    assert index["stamp"] == tr.stamp({name: data for name, data in files.items() if name != "routes.json"})
    # A timetable without it: nothing is left out, and that is said too; every other route file has the same bytes
    for old in out.rglob("*.json"):
        old.unlink()
    build.main(["--version", "t9", "--root", str(tmp_path), "--gtfs", str(_spur_gtfs(tmp_path / "gtfs2.zip", spur=False)), "--no-tracks"])
    said2, files2 = [line.strip() for line in capsys.readouterr().out.splitlines()], tt._files(out)
    assert [line for line in said2 if "left out" in line] == ["spurs left out of bus shapes (pixelmedia.transit.spurs): 0 points"]
    assert files2["routes/110.json"] == files["routes/110.json"] and files2["routes/MED.json"] == files["routes/MED.json"]


# The map's lon/lat box (map.json "bounds_wgs84" of the cut v1) and the place of the spur
TOWN = (-75.40359197513985, 39.90929926133656, -75.37398819929687, 39.932300687244854)


def test_the_real_timetable_loses_one_point_of_each_of_the_two_shapes_and_nothing_else_in_the_town():
    gtfs = REPO_ROOT / "data" / "raw" / "septa_gtfs_v202611010.zip"
    if not gtfs.exists():
        pytest.skip("the timetable zip is not on this machine (04r)")
    feed_ = tr.read_gtfs(gtfs)["bus"]
    shapes = tr.shapes_by_id(feed_["shapes"])
    town = box(*(float(v) for v in (*tr.local_m(TOWN[0], TOWN[1]), *tr.local_m(TOWN[2], TOWN[3]))))
    lost = {}
    for route in ("110", "111", "118", "D1_BUS"):
        for sid in sorted({t["shape_id"] for t in feed_["trips"] if t["route_id"] == route}):
            lon, lat = shapes[sid]
            _, _, gone = tr.remove_spurs(*tr.remove_spikes(*tr.local_m(lon, lat)), town)
            if gone:
                lost[(route, sid)] = [(i + 1, round(g["aside_m"], 1), round(g["turn_deg"])) for g in gone for i in g["points"]]
    # Shape_pt_sequence 20 of 319621 and 422 of 319617, one place: lon -75.38104, lat 39.916829
    assert lost == {("D1_BUS", "319617"): [(422, 13.4, 89)], ("D1_BUS", "319621"): [(20, 13.4, 89)]}
    for sid, i in (("319621", 19), ("319617", 421)):
        assert (shapes[sid][0][i], shapes[sid][1][i]) == (-75.38104, 39.916829)


# --- a tap: what is said of a vehicle (viewer/transit_core.js describe) ---------------------------------

@pytest.fixture(scope="module")
def js(browser):  # noqa: F811
    page = browser.new_page()
    page.set_content("<html></html>")
    page.add_script_tag(content=f"{CORE.read_text()}\nwindow.T = {{ describe }}; window.__ready = true;", type="module")
    page.wait_for_function("window.__ready === true")
    yield lambda expr, arg=None: page.evaluate(f"(arg) => {{ const T = window.T; {expr} }}", arg)
    page.context.close()


# What a live file could hold in the place of a text or a number. The site's own function writes texts and numbers
NO_TEXT = [{"toString": 1}, {"toString": 1, "valueOf": 1}, {}, [], ["Media"], [["Wawa"]], [{"toString": 1}], True, False, None]


def test_a_destination_is_said_only_where_it_is_a_text(js):
    said = js("return arg.map((d) => [T.describe({kind: 'rail', line: 'Media/Wawa', id: '3723', dest: d, late: 2}),"
              "                       T.describe({kind: 'bus', route: '110', dest: d, late: 0}),"
              "                       T.describe({kind: 'trolley', route: 'D1', dest: d, late: null}, true)]);", NO_TEXT + [5, 0, 1015, 2.5])
    # No "to ..." and nothing thrown. As found: the first two and the seventh threw, a list was said as "to Media", a
    # number as "to 5", true as "to true", an empty object as "to [object Object]"
    assert said == [["Media/Wawa Line train 3723, 2 min. late", "Route 110 bus, on time",
                     "Route D1 trolley (made up for a try-out, not a real vehicle)"]] * (len(NO_TEXT) + 4)
    # A text is said as it stands, whatever it holds
    texts = ["Media", "69th St Transit Center", "5", "<b>x</b>", "W" * 10000, " "]
    assert js("return arg.map((d) => T.describe({kind: 'bus', route: '110', dest: d, late: 0}));", texts) \
        == [f"Route 110 bus to {d}, on time" for d in texts]
    assert js("return T.describe({kind: 'bus', route: '110', dest: '', late: 0});") == "Route 110 bus, on time"


def test_a_route_a_line_and_a_trains_number_are_said_where_they_are_a_text_or_a_number(js):
    # As found, the object that cannot be made into a text threw in each of these places too
    bus = js("return arg.map((r) => T.describe({kind: 'bus', route: r, dest: 'Media', late: 0}));", NO_TEXT + ["", "110", 110, 0])
    assert bus == ["Bus to Media, on time"] * (len(NO_TEXT) + 1) + ["Route 110 bus to Media, on time"] * 2 + ["Route 0 bus to Media, on time"]
    assert js("return arg.map((r) => T.describe({kind: 'trolley', route: r, dest: '', late: null}));", NO_TEXT) == ["Trolley"] * len(NO_TEXT)
    line = js("return arg.map((l) => T.describe({kind: 'rail', line: l, id: '3723', dest: 'Wawa', late: -1}));", NO_TEXT + ["Media/Wawa"])
    assert line == ["Train 3723 to Wawa, 1 min. early"] * len(NO_TEXT) + ["Media/Wawa Line train 3723 to Wawa, 1 min. early"]
    number = js("return arg.map((i) => T.describe({kind: 'rail', line: 'Media/Wawa', id: i, dest: 'Wawa', late: 0}));", NO_TEXT + [3723, "0125"])
    assert number == ["Media/Wawa Line train to Wawa, on time"] * len(NO_TEXT) + ["Media/Wawa Line train 3723 to Wawa, on time",
                                                                                   "Media/Wawa Line train 0125 to Wawa, on time"]
    # A lateness is said where it is a number (the page hands over a number or null)
    late = js("return arg.map((m) => T.describe({kind: 'bus', route: '110', dest: '', late: m}));", NO_TEXT + ["3", 3, -2, 0])
    assert late == ["Route 110 bus"] * (len(NO_TEXT) + 1) + ["Route 110 bus, 3 min. late", "Route 110 bus, 2 min. early", "Route 110 bus, on time"]
    assert js("return [NaN, Infinity, undefined].map((m) => T.describe({kind: 'bus', route: '110', late: m}));") == ["Route 110 bus"] * 3


FRAMES = "() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))"


def _read(page, report, step, *records, sound="101"):
    """The feed's file number `step` after `report` (15 s apart): `records`, as tests/test_transit_way_page.py _then gives
    it. What is drawn two frames after the page has read it; that it has is told by the vehicle `sound`, whose record
    is a sound one in every file of these tests."""
    ts = report["vehicles"][0][8] + 15 * step
    page.live["vehicles"] = {"fetched": report["fetched"] + 15 * step, "vehicles": [r[:8] + [ts] + r[9:] for r in records]}
    page.evaluate(READ_NOW)
    page.wait_for_function(f"(ts) => ({VEHICLES})().some((v) => v.id === {json.dumps(sound)} && v.ts === ts)", arg=ts)
    page.evaluate(FRAMES)
    return page.evaluate(VEHICLES)


def _odd(record, **fields):
    """A record of the feed's file with fields of odd make: src, route, id, heading, late, dest, ts, cars by name."""
    at = {"src": 0, "route": 1, "id": 2, "lon": 3, "lat": 4, "heading": 5, "late": 6, "dest": 7, "ts": 8, "cars": 9}
    record = list(record)
    for name, value in fields.items():
        record[at[name]] = value
    return record


def test_in_the_page_a_tap_on_a_vehicle_whose_words_are_no_text_says_what_it_can_and_throws_nothing(open_page, site):  # noqa: F811
    at = (3400, 2800)
    report = feed(
        # a train whose destination is an object that cannot be made into a text (drawn since round VR4; the tap threw)
        vehicle("rr", "Media/Wawa", 3282, (3300, 3000), dest={"toString": 1}, late=2, cars=2),
        # a trolley whose destination is a number, a bus whose destination is a list
        vehicle("tv", "D1", 101, (3517, 2823), late=-1, dest=5),
        vehicle("tv", "110", 55, (3300, 2500), dest=["Media", "x"]),
        # a bus whose ROUTE is such an object: no route of the files, so a bus at its reported place
        _odd(vehicle("tv", "999", 77, (3300, 2650), heading=45, late=None, dest="Nowhere"), route={"toString": 1}),
        # ... and one whose route is a list
        _odd(vehicle("tv", "999", 78, (3500, 2650), heading=45, late=3, dest=True), route=["110"]))
    page = _page(open_page, site, report, at, {})
    page.evaluate(FRAMES)
    assert sorted(c["id"] for c in page.evaluate(VEHICLES)) == ["101", "3282", "3282", "55", "77", "78"]
    tip = page.locator(".transit-tip")
    for place, words in (((3300, 3000), "Media/Wawa Line train 3282, 2 min. late"), ((3517, 2823), "Route D1 trolley, 1 min. early"),
                         ((3300, 2500), "Route 110 bus, on time"), ((3300, 2650), "Bus to Nowhere"), ((3500, 2650), "Bus, 3 min. late")):
        page.mouse.click(*_on_screen(*place, at))
        page.wait_for_function("(words) => { const t = document.querySelector('.transit-tip'); return !t.hidden && t.textContent === words; }", arg=words,
                               timeout=5000)
        assert tip.text_content() == words
    assert page.locator("#transit-status").inner_text().startswith("Five SEPTA vehicles on the map")
    assert page.seen.errors == [] and page.seen.bad == []


# --- one record of odd make costs the page that record (viewer/transit.js apply) ------------------------

def test_in_the_page_a_record_that_makes_apply_throw_costs_that_record_and_no_other_vehicle(open_page, site):  # noqa: F811
    at = (3400, 2800)
    odd = {"toString": 1}
    sound = [vehicle("tv", "D1", 101, (3517, 2823), dest="Media"), vehicle("rr", "Media/Wawa", 3723, (3400, 3000), dest="Wawa", cars=2),
             vehicle("tv", "110", 55, (3300, 2500), dest="Springfield")]
    # Three records of odd make stand FIRST in the file, each on drawn ground: no text can be made of its src or of
    # its id for the vehicle's key, or its count of cars cannot be compared with a number. As found, apply() threw at
    # the first of them: nothing of the answer was drawn and the line said that no vehicle was on the map
    broken = [_odd(vehicle("tv", "110", 61, (3600, 2500)), src=odd), _odd(vehicle("tv", "110", 62, (3700, 2500)), id=odd),
              _odd(vehicle("rr", "Media/Wawa", 3900, (3800, 3000), dest="Wawa"), cars=odd)]
    report = feed(*broken, *sound)
    page = _page(open_page, site, report, at, {})
    page.evaluate(FRAMES)
    assert sorted(c["id"] for c in page.evaluate(VEHICLES)) == ["101", "3723", "3723", "55"]      # the train's two cars
    # The status line counts what is drawn
    assert page.locator("#transit-status").inner_text().startswith("Three SEPTA vehicles on the map")
    # A vehicle that IS drawn and whose next record is of odd make is taken off, as one that has left the file is
    # (it does not stand where the last sound record had it), and the others go on
    cars = _read(page, report, 1, *broken, _odd(sound[1], cars=odd), vehicle("tv", "D1", 101, (3560, 2823), dest="Media"), sound[2])
    assert sorted({c["id"] for c in cars}) == ["101", "55"] and {round(c["x"]) for c in cars if c["id"] == "101"} == {3560}
    assert page.locator("#transit-status").inner_text().startswith("Two SEPTA vehicles on the map")
    # ... and it is drawn again with its next sound record
    cars = _read(page, report, 2, *broken, sound[1], vehicle("tv", "D1", 101, (3600, 2823), dest="Media"), sound[2])
    assert sorted({c["id"] for c in cars}) == ["101", "3723", "55"]
    assert page.locator("#transit-status").inner_text().startswith("Three SEPTA vehicles on the map")
    # A heading, a lateness or a destination of odd make never threw and does not now: such a vehicle is drawn (what
    # a tap says of it: the test above)
    fine = [_odd(vehicle("tv", "110", 70 + i, (3000 + 60 * i, 2500)), **{name: odd}) for i, name in enumerate(("heading", "late", "dest"))]
    cars = _read(page, report, 3, *fine, *sound)
    assert sorted({c["id"] for c in cars}) == ["101", "3723", "55", "70", "71", "72"]
    assert page.seen.errors == [] and page.seen.bad == []


# --- what the site's check says of a stamp that is no stamp (scripts/45_build_site.py stamps) ----------

# Words in the place of a description's stamp that are not what the build writes (16 hex digits)
WORDS = ["v2", "0123456789ABCDEF", "a.b-c_d", "x" * 64, "0", "x" * 65, "", "1&x=<b>", "c16073ff312b3e52\n", " v2", "v 2", "v2 ", "é", "ｖ２", "a/b", "a?b",
         5, 1234567890123456, 0, True, False, ["v2"], {"v": 2}]


def test_the_check_says_that_the_page_puts_a_word_into_the_addresses_only_where_the_pages_own_rule_takes_it(js, tmp_path):
    # The page's rule, read from the page's script and run as it stands: a text that the pattern takes
    source = re.search(r'const stamped = \(d\) => \(typeof d\?\.stamp === "string" && /(.+?)/\.test\(d\.stamp\)', (CORE.parent / "transit.js").read_text())
    takes = js("return arg.words.map((w) => typeof w === 'string' && new RegExp(arg.rule).test(w));", {"rule": source.group(1), "words": WORDS})
    assert takes == [True] * 5 + [False] * (len(WORDS) - 5)
    build = tt._script("45_build_site.py")
    p = {"area": "media", "version": "v1", "facts": {"gtfs": "g1"}, "routes": ["A"], "mask": {"width": 512, "height": 512, "tile_size": 512, "levels": [9]}}
    transit, overlay = tmp_path / "output" / "media" / "transit" / "g1", tmp_path / "output" / "media" / "overlays" / "v1"
    transit.mkdir(parents=True)
    overlay.mkdir(parents=True)
    for word, taken in zip(WORDS, takes):
        (transit / "routes.json").write_text(json.dumps({"stamp": word}))
        (overlay / "occlusion.json").write_text(json.dumps({"stamp": word}))
        findings, notes = build.stamps(tmp_path, p)
        assert len(findings) == 2 and notes["route files"]["stamp"] is None and notes["mask tiles"]["stamp"] is None, word
        for finding, what, kept in zip(findings, ("route files", "mask tiles"), ("an hour", "a day")):
            assert ": its stamp is not what the build writes (16 hex digits), and the page " in finding, word
            puts = f"puts it into the address of every one of its {what}. Build them again" in finding
            plain = (f"does not take it for a stamp at all (to the page a stamp is a text of 1 to 64 letters, digits, dots, dashes or underscores): "
                     f"it asks for its {what} by their plain names, and a browser that has an earlier upload's would keep drawing with those for "
                     f"up to {kept}. Build them again") in finding
            assert (puts, plain) == (taken, not taken), (word, finding)
            # ... and the word itself is not repeated (it is whatever somebody wrote into the file)
            assert not isinstance(word, str) or len(word) < 2 or word not in finding
    # A description without a stamp, and one with a stamp of the build's make that is not its files' own, are said as they were
    (transit / "routes.json").write_text(json.dumps({}))
    (overlay / "occlusion.json").write_text(json.dumps({"stamp": "0123456789abcdef"}))
    findings, _ = build.stamps(tmp_path, p)
    assert "carries no stamp of its route files: the page would ask for them by their plain names" in findings[0]
    assert "carries the stamp 0123456789abcdef, and the 1 mask tiles beside it are not all there" in findings[1]
