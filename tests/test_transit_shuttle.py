"""Round VR4: a bus that runs the trolley's route is drawn as the bus it is.

The first vehicle the live feed ever showed on route "D1" inside the map (Nov. 27, 2026, no. 3684) was a
bus: the trolleys turned back 4 km east of the map that day and buses ran the rest of the line under
the trolley's route name. The page drew a trolley, on the rails where the street is the same and across
the blocks where the bus left it. Only the vehicle's number tells the two apart, and the limit is the
build's to say, not the page's:

- scripts/35_build_transit.py writes into routes.json, in the entry of a trolley route for which it also
  writes a bus route named after it (D1 and D1_BUS), from which number on a vehicle is a bus and which
  bus route it runs (pixelmedia.transit.bus_under, BUS_NUMBERS_FROM);
- viewer/transit_core.js numberedFrom tells whether a vehicle's `id` is such a number;
- viewer/transit_core.js trackCars draws a bus that stands where its shape begins or ends INSIDE drawn
  ground (the bus route ends its way in and begins its way out at one place in the town); before, a bus
  within the first 3 m of the shape that leads out was not drawn at all.

The module runs in Chromium as in tests/test_transit_viewer.py, whose camera matrix is used here; the
page itself is tried in tests/test_transit_shuttle_page.py.
"""

import json

import pytest

import test_transit as tt
from pixelmedia import transit as tr
from test_transit_viewer import CORE, A

NAMES = "prepareShape, pointAt, projectOnto, trackCars, carLayout, invert2, pxToGround, mToPx, pxToM, lengthM"
# What the mend adds; on the code as found the module has none of it and the tests of it fail
NEW = "numberedFrom, EDGE_PX"

# The bus route of the trolley's line as the build of Nov. 27 lays it out (map px): the shape that comes in
# ends in the middle of the town, heading east, where the shape that runs back out begins
IN_END = [2981, 3599, 2835, 3496, 2687, 3384, 2918, 3233]      # the last three legs of shape 319617
OUT = [2918, 3233, 3534, 2820, 3700, 2704, 3874, 2589, 4682, 2040, 5285, 1641, 5627, 1393, 5641, 1362, 6036, 1442, 6137, 1467,
       6307, 1388, 6765, 1166, 6844, 1121, 6998, 1024]       # shape 319621, to the edge of the map
# routes.json "city" of that build: the outline of drawn ground
GROUND = [0, 3072, 1024, 3072, 1024, 4096, 2048, 4096, 2048, 5120, 4096, 5120, 4096, 4096, 6144, 4096, 6144, 3072, 7168, 3072,
          7168, 2048, 8192, 2048, 8192, 1024, 6144, 1024, 6144, 0, 0, 0]
# A bus as output/media/transit/sprites.json has it (a picture every 5 degrees), and a trolley
BUS = {"length_m": 12.2, "gap_m": 1.0, "trucks": [0.2, 0.75], "sprites": [{"bearing": b} for b in range(0, 360, 5)]}
TROLLEY = {"length_m": 15.2, "gap_m": 1.0, "trucks": [0.2, 0.8], "sprites": [{"bearing": b} for b in range(0, 360, 5)]}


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


# The two shapes with the map's own camera, each told the outline of drawn ground as viewer/transit.js tells a
# bus route's shapes (shape.ground), and the same lines WITHOUT it and running straight on past the place
# where they meet: what a bus is laid out on if the street simply goes on. cars(shape, px along it) -> what
# trackCars gives, rounded to a thousandth of a px
SETUP = ("const inv = T.invert2(arg.A);"
         "const shape = (id, pts, more = {}) => Object.assign(T.prepareShape({id, pts, tunnels: []}, inv), more);"
         "const ground = arg.ground;"
         "const inn = shape('in', arg.inEnd, {ground}), out = shape('out', arg.out, {ground});"
         "const on = (s, k, t) => [s.pts[2 * k] + (s.pts[2 * k + 2] - s.pts[2 * k]) * t, s.pts[2 * k + 1] + (s.pts[2 * k + 3] - s.pts[2 * k + 1]) * t];"
         # the street 100 px farther back than `out` begins, and 100 px farther on than `in` ends
         "const back = on(out, 0, -100 / Math.hypot(out.pts[2] - out.pts[0], out.pts[3] - out.pts[1]));"
         "const k = inn.pts.length / 2 - 2, fwd = on(inn, k, 1 + 100 / Math.hypot(inn.pts[2 * k + 2] - inn.pts[2 * k], inn.pts[2 * k + 3] - inn.pts[2 * k + 1]));"
         "const outLong = shape('out+', [...back, ...arg.out]), innLong = shape('in+', [...arg.inEnd.slice(0, -2), ...fwd]);"
         "const r = (v) => Math.round(v * 1000) / 1000;"
         "const cars = (s, along, kind = arg.bus, n = 1) => T.trackCars({shape: s, along, ...T.pointAt(s, along)}, kind, n, inv)"
         "  .map((c) => [r(c.x), r(c.y), r(c.bearing), c.sprite.bearing]);")


def _run(js, body, **arg):
    return js(SETUP + body, {"A": A, "inEnd": IN_END, "out": OUT, "ground": GROUND, "bus": BUS, "trolley": TROLLEY, **arg})


IDS_OF_BUSES = ["3684", "1000", "1001", "9999", "01000", "0003684", "12345", "9" * 10000, "0" * 9996 + "1000", 1000, 3684, 2 ** 53 - 1]
IDS_OF_NO_BUS = ["999", "0999", "00999", "000125", "125", "100", "0", "000", "0" * 10000, 999, 0, 125,
                 # no whole number written in digits: nothing, a word, digits with something else
                 "", None, "bus", "3684a", "a3684", " 3684", "3684 ", "36 84", "3684\n", "-5", "+5", "-3684", "+3684", "1e3", "1E4",
                 "1000.0", "3684.5", "3,684", "0x1000", "١٢٣٤", "３６８４", 1000.5, -3684, -0.0, 1e21, 1.5e300, True, False, [3684], ["3684"], {"n": 3684}]


def test_a_vehicle_numbered_from_the_limit_on_is_a_bus_and_what_is_no_number_is_none(js):
    got = js("const tell = (ids) => ids.map((id) => T.numberedFrom(id, 1000));"
             "return [tell(arg.buses), tell(arg.others), T.numberedFrom(undefined, 1000), T.numberedFrom(NaN, 1000), T.numberedFrom(Infinity, 1000),"
             "        T.numberedFrom(-Infinity, 1000), T.numberedFrom(3684n, 1000)];", {"buses": IDS_OF_BUSES, "others": IDS_OF_NO_BUS})
    assert got[0] == [True] * len(IDS_OF_BUSES)
    assert got[1] == [False] * len(IDS_OF_NO_BUS), [i for i, yes in zip(IDS_OF_NO_BUS, got[1]) if yes]
    assert got[2:] == [False] * 5
    # The limit is the file's: another one is taken as it stands, digit for digit ...
    assert js("return [['128', 129], ['129', 129], ['0129', 129], ['130', 129], ['1000', 129], ['99', 129], ['0', 0], ['7', 0], ['', 0],"
              "        ['9007199254740993', 9007199254740991], ['9007199254740990', 9007199254740991]].map(([id, from]) => T.numberedFrom(id, from));") \
        == [False, True, True, True, True, False, True, True, False, True, False]
    # ... and where the file gives none that is a whole number from 0 up, no vehicle is a bus by its number
    assert js("return [undefined, null, '1000', 1000.5, -1, NaN, Infinity, 2 ** 53, [1000], {}, true].map((from) => T.numberedFrom('3684', from));") == [False] * 11


def test_a_bus_standing_where_its_shape_begins_inside_drawn_ground_is_drawn_at_its_place(js):
    # Every px over the first 40 px of the shape that leads out. Before: no car at all within the first 9 px
    # (3 m: the rear axle lay before the shape's start). Now one car at every place, laid out as on the same
    # street going on behind it: the same place and the same facing, to a thousandth of a px
    got = _run(js, "const a0 = T.projectOnto(outLong, out.pts[0], out.pts[1]).along; const rows = [];"
                   "for (let a = 0; a <= 40; a += 1) rows.push([cars(out, a), cars(outLong, a0 + a)]);"
                   "return [rows, T.pointAt(out, 0).bearing, T.mToPx(out, arg.bus.length_m * 0.25)];")
    rows, street, three_meters = got
    assert 8.5 < three_meters < 9.5
    assert all(len(here) == 1 for here, _ in rows), [i for i, (here, _) in enumerate(rows) if len(here) != 1]
    assert all(here == there for here, there in rows)
    # ... facing along the street, east, and at its place: the car's middle is 0.3 m (1 px) ahead of where it is reported
    assert all(abs(here[0][2] - street) < 0.01 and here[0][3] == 100 for here, _ in rows)
    first = rows[0][0][0]
    assert (first[0] - OUT[0], first[1] - OUT[1]) == pytest.approx((0.8, -0.5), abs=0.2)


def test_a_bus_standing_where_its_shape_ends_inside_drawn_ground_keeps_its_place_too(js):
    # The last 40 px of the shape that comes in. Before, the front axle of a bus within the last 11 px (3.7 m) was
    # pulled back to the shape's end and the bus drawn up to 4.6 px short of its place
    got = _run(js, "const plain = shape('in', arg.inEnd), rows = [];"
                   "for (let a = 0; a <= 40; a += 1) rows.push([cars(inn, inn.length - a), cars(innLong, inn.length - a), cars(plain, inn.length - a)]);"
                   "return rows;")
    assert all(len(here) == 1 and here == there for here, there, _ in got)
    short = [abs(here[0][0] - was[0][0]) + abs(here[0][1] - was[0][1]) for here, _, was in got]
    assert short[0] > 4 and all(s > 0 for s in short[:11]) and all(s == 0 for s in short[12:])


def test_where_a_shape_begins_or_ends_on_the_outline_of_drawn_ground_a_bus_comes_and_goes_as_before(js):
    # The shape that leads out ends on the map's east side (y 1024, on the outline) and the one that comes in begins
    # there. There a bus comes in bit by bit: no car while its rear axle is not on the map, and its front axle
    # stays at the edge when it leaves. Told the ground or not, the layout is the same, every px of the first and
    # the last 40 px
    got = _run(js, "const rev = [];"
                   "for (let i = arg.out.length - 2; i >= 0; i -= 2) rev.push(arg.out[i], arg.out[i + 1]);"
                   "const cameIn = shape('came in', rev, {ground}), plainIn = shape('came in', rev), plainOut = shape('out', arg.out);"
                   "const rows = [];"
                   "for (let a = 0; a <= 40; a += 1) rows.push([cars(cameIn, a), cars(plainIn, a), cars(out, out.length - a), cars(plainOut, out.length - a)]);"
                   "return rows;")
    assert all(a == b and c == d for a, b, c, d in got)
    assert [len(a) for a, _, _, _ in got] == [0] * 10 + [1] * 31       # not drawn within its first 9 px, as ever
    assert all(len(c) == 1 for _, _, c, _ in got)


def test_how_far_inside_an_end_must_lie_and_which_shapes_are_meant(js):
    # A shape that begins 5 px inside the outline was cut there (a cut end lies within a px of it): as before.
    # One that begins 12 px inside it begins in a street
    got = _run(js, "const at = (y) => cars(shape('s', [3000, y, 3000, y + 600], {ground}), 3).length;"
                   "const sq = [0, 0, 1000, 0, 1000, 1000, 0, 1000];"
                   "const corner = (x, y) => cars(shape('c', [x, y, x + 200, y + 150], {ground: sq}), 3).length;"
                   "return [T.EDGE_PX, [0, 1, 5, 7, 9, 12, 100].map(at), [corner(500, 500), corner(3, 500), corner(500, 3), corner(9, 9), corner(7, 9), corner(9, 7)]];")
    assert got == [8, [0, 0, 0, 0, 1, 1, 1], [1, 0, 0, 1, 0, 0]]
    # A shape that says which way it leads (a trolley's, a train's) is not meant, told the ground or not: its car is
    # held with its whole length on the track, as round VR1 left it. Nor is a shape that was told nothing, or
    # something that is no outline
    got = _run(js, "const told = (more) => shape('t', arg.out, {dir: '1', to: ['69th St Transit Center'], ...more});"
                   "const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);"
                   "const half = T.mToPx(out, arg.trolley.length_m / 2);"
                   "return [[0, 3, 9, 20, 40].map((a) => same(cars(told({ground}), a, arg.trolley), cars(told({}), a, arg.trolley))),"
                   "        cars(told({ground}), 0, arg.trolley).length, same(cars(told({ground}), 0, arg.trolley), cars(told({}), half, arg.trolley)),"
                   # ... and its second car comes in when its rear truck is on the track, as ever (2 px before that: one car)
                   "        [-2, 2].map((d) => cars(told({ground}), T.mToPx(out, arg.trolley.length_m * 1.3 + arg.trolley.gap_m) + d, arg.trolley, 2).length),"
                   "        [undefined, null, 'ground', 7, {}].map((g) => cars(shape('s', arg.out, {ground: g}), 3).length), cars(shape('s', arg.out, {ground: []}), 3).length];")
    assert got == [[True] * 5, 1, True, [1, 2], [0] * 5, 0]


def test_a_car_whose_middle_is_not_on_the_shape_is_not_laid_out_behind_an_open_start(js):
    # carLayout's own rule: behind an open start a car is laid out while its MIDDLE is on the shape. A second
    # car (no bus has one) would stand a whole length back, on a street that is only taken to be straight for the
    # length of a car: it comes in when its middle does. And nothing is open unless trackCars says so
    got = _run(js, "const two = {...arg.bus}; const at = (a, open) => T.carLayout(out, a, two, 2, inv, open).length;"
                   "const second = T.mToPx(out, two.length_m + two.gap_m);"
                   "return [at(3), at(3, null), at(3, [false, false]), at(3, [false, true]), at(3, [true, false]), at(3, [true, true]),"
                   "        at(second - 2, [true, false]), at(second + 2, [true, false]), at(second + 2)];")
    assert got == [0, 0, 0, 0, 1, 1, 1, 2, 1]


# --- the build ---------------------------------------------------------------------------------------------

def test_the_limit_and_what_the_build_says_of_a_trolley_route_whose_buses_run_under_its_name():
    assert tr.BUS_NUMBERS_FROM == 1000  # SEPTA's cars of this kind of line: 100 to 128; its buses: four digits (Nov. 27, 2026)
    said = tr.bus_under("D1", {"D1": "trolley", "D1_BUS": "bus", "110": "bus"})
    assert said["bus"] == {"route": "D1_BUS", "from": 1000} and set(said) == {"bus", "bus_about"}
    assert '"from"' in said["bus_about"] and '"route"' in said["bus_about"] and "digits" in said["bus_about"]
    # Only a TROLLEY route that has a BUS route of that name among the routes that got a file
    for rid, kinds in [("D1", {"D1": "trolley"}), ("D1", {"D1": "trolley", "D1_BUS": "trolley"}), ("D1", {"D1": "bus", "D1_BUS": "bus"}),
                       ("D1", {"D1": "trolley", "D1_BUS": None}), ("MED", {"MED": "rail", "MED_BUS": "bus"}), ("D1_BUS", {"D1": "trolley", "D1_BUS": "bus"}),
                       ("D1_BUS", {"D1_BUS": "trolley", "D1_BUS_BUS": "trolley"}), ("110", {"110": "bus", "110_BUS": "bus"}), ("D2", {"D1": "trolley", "D1_BUS": "bus"}),
                       ("D1", {"D1": "trolley", "d1_bus": "bus", "D1BUS": "bus", "D1_BUS ": "bus"}), ("D1", {})]:
        assert tr.bus_under(rid, kinds) == {}, (rid, kinds)


def _shuttle_gtfs(path, bus_route=True):
    """tests/test_transit.py's town with the trolley's bus route (D1_BUS, as SEPTA's timetable names it), a second
    trolley route that has none (D2), one whose bus route never touches drawn ground (T9, T9_BUS), a bus route
    named like one that belongs to no trolley (ZZ_BUS) and a railway with a bus route named after it."""
    route = lambda rid, kind, long="", color="DC2E6B": {"route_id": rid, "route_type": kind, "route_short_name": rid,
                                                        "route_long_name": long, "route_color": color}
    bus = {"routes": [route("D1", "0", "Route 101"), route("110", "3", "", ""), route("D2", "0", "Route 102"), route("T9", "0"),
                      route("T9_BUS", "3"), route("ZZ_BUS", "3"), route("MED_BUS", "3")] + ([route("D1_BUS", "3", "Route 101 Bus")] if bus_route else []),
           "trips": [{"route_id": "D1", "shape_id": "out"}, {"route_id": "D1", "shape_id": "back"}, {"route_id": "110", "shape_id": "bus"},
                     {"route_id": "D2", "shape_id": "two"}, {"route_id": "T9", "shape_id": "nine"}, {"route_id": "T9_BUS", "shape_id": "corner"},
                     {"route_id": "ZZ_BUS", "shape_id": "zz"}, {"route_id": "MED_BUS", "shape_id": "zz"}]
                    + ([{"route_id": "D1_BUS", "shape_id": "shuttle_in"}, {"route_id": "D1_BUS", "shape_id": "shuttle_out"}] if bus_route else []),
           "shapes": (tt._shape_rows("out", [(2900, 3250), (5000, 1800), (6500, 800)]) + tt._shape_rows("back", [(6500, 800), (5000, 1800), (2900, 3250)])
                      + tt._shape_rows("bus", [(1000, 1000), (3000, 1000), (3000, 2000)]) + tt._shape_rows("two", [(1000, 2000), (2000, 2000)])
                      + tt._shape_rows("nine", [(1000, 2500), (2000, 2500)]) + tt._shape_rows("corner", [(6500, 100), (8000, 900)])
                      + tt._shape_rows("zz", [(1000, 1500), (2000, 1500)])
                      + tt._shape_rows("shuttle_in", [(6500, 800), (5000, 1800), (3100, 3100), (3400, 3300), (2700, 3400), (2900, 3250)])
                      + tt._shape_rows("shuttle_out", [(2900, 3250), (5000, 1800), (6500, 800)]))}
    rail = {"routes": [route("MED", "2", "Media/Wawa Line", "4F758B")], "trips": [{"route_id": "MED", "shape_id": "rail"}],
            "shapes": tt._shape_rows("rail", [(2700, 5000), (4000, 4100), (6000, 4000)])}
    return tt._gtfs_zip(path, bus, rail)


def test_the_build_writes_the_limit_into_the_trolley_routes_entry_and_nowhere_else(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tr, "map_lattice", lambda meta: tt._lattice())
    tt._write_map(tmp_path, "t9")
    build = tt._script("35_build_transit.py")
    out = tmp_path / "output" / "media" / "transit" / "v202611010"
    build.main(["--version", "t9", "--root", str(tmp_path), "--gtfs", str(_shuttle_gtfs(tmp_path / "gtfs.zip")), "--no-tracks"])
    said, files = capsys.readouterr().out, tt._files(out)
    index = json.loads(files["routes.json"])
    assert set(index["routes"]) == {"D1", "D1_BUS", "110", "D2", "T9", "ZZ_BUS", "MED_BUS", "MED"}
    # The trolley route whose bus route is on the map: which route its buses run, and from which number on
    d1 = index["routes"]["D1"]
    assert d1["bus"] == {"route": "D1_BUS", "from": 1000} and d1["kind"] == "trolley"
    assert list(d1) == ["kind", "color", "name", "short", "bus", "bus_about"]
    # ... said in the file itself, beside the key, as "city" and "stamp" are
    assert '"from" or higher' in d1["bus_about"] and "bus route" in d1["bus_about"] and "Nov. 27, 2026" in d1["bus_about"]
    assert "D1 a vehicle numbered 1000 or higher is a bus of D1_BUS" in [line.strip() for line in said.splitlines()]
    # No other entry says so: the bus route itself, a trolley route without one (D2), one whose bus route got no
    # file because it never touches drawn ground (T9), a bus route of such a name without its trolley, the railway
    for rid, entry in index["routes"].items():
        assert rid == "D1" or list(entry) == ["kind", "color", "name", "short"], rid
    assert index["routes"]["D1_BUS"] == {"kind": "bus", "color": "#DC2E6B", "name": "Route 101 Bus", "short": "D1_BUS"}
    assert "T9_BUS" in said.split("never on drawn ground")[1] and said.count("or higher is a bus of") == 1
    # The route files do not change with it: the stamp is of them, and the bus route's shapes say nothing new
    assert index["stamp"] == tr.stamp({name: data for name, data in files.items() if name != "routes.json"})
    assert all(set(s) == {"id", "pts", "tunnels"} for s in json.loads(files["routes/D1_BUS.json"])["shapes"])
    # A timetable without that bus route: the trolley's entry is as it always was, and no line of routes.json says "bus"
    for old in out.rglob("*.json"):
        old.unlink()
    build.main(["--version", "t9", "--root", str(tmp_path), "--gtfs", str(_shuttle_gtfs(tmp_path / "gtfs2.zip", bus_route=False)), "--no-tracks"])
    without = json.loads((out / "routes.json").read_text())
    assert without["routes"]["D1"] == {"kind": "trolley", "color": "#DC2E6B", "name": "Route 101", "short": "D1"}
    assert all("bus" not in entry for entry in without["routes"].values()) and "or higher is a bus of" not in capsys.readouterr().out
    # ... and every route file that both builds wrote has the same bytes
    again = tt._files(out)
    assert {name: data for name, data in again.items() if name != "routes.json"} == {name: data for name, data in files.items()
                                                                                         if name not in ("routes.json", "routes/D1_BUS.json")}


def test_the_built_files_of_this_map_say_it_where_they_are_on_disk():
    # The repository's own route files, where they are on this machine and were built with this round's script
    folder = tr.REPO_ROOT / "output" / "media" / "transit" / "v202611010"
    if not (folder / "routes.json").exists():
        pytest.skip("no route files built on this machine")
    routes = json.loads((folder / "routes.json").read_text())["routes"]
    if "D1_BUS" not in routes or "bus" not in routes.get("D1", {}):
        pytest.skip("the route files on this machine were built before round VR4 (scripts/35_build_transit.py writes the key)")
    assert routes["D1"]["bus"] == {"route": "D1_BUS", "from": tr.BUS_NUMBERS_FROM} and routes["D1_BUS"]["kind"] == "bus"
