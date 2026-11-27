"""Round VR3: every destination the real feed gives tells a train which way it goes
(src/pixelmedia/transit.py shape_runs, stops_ahead; scripts/35_build_transit.py; viewer/transit_core.js
leadsTo, boundFor).

Seen in the real feed on Nov. 27, 2026: Media/Wawa trains bound for "Norristown TC" and "Chestnut H East",
earlier "Doylestown" and "Lansdale". SEPTA's trains run on through Center City onto other lines and the feed
names the far end of the run, in its own short forms; which far ends a day's runs have is not the timetable's
list. A train whose destination the page could not read was put on the nearer track, facing either way, until
it had moved: at the station, for its whole stop. Three things mend it, and each is tested here:

- the list of a shape of the direction that runs on HOLDS the entry "*" (every other place; no name, and
  first in the sorted list the build writes), and only where the build also knows every station the OTHER
  direction can end at from the map on: those go into that direction's list (a train that ends short of the
  line's end is bound for one of them: "Elwyn");
- the page takes a destination that no shape of the route names for the direction that says "*"; an empty
  destination, or one of fewer than four letters or digits (round VR4: "N/A", "101"; tests/test_transit_small.py),
  decides nothing, and a file that does not say so (an older one, the trolley's) is read as before;
- the feed's short forms: "Norristown TC" is "Norristown Transit Center" (a word that is the first letters
  of the name's next words), and a name with words after it is still that name.

The helpers are tests/test_transit.py's (its town, its made-up timetables) and tests/test_transit_way.py's
(the two tracks in map px and the run of reports). The page itself: tests/test_transit_dest_page.py (a file of
its own: the page's browser and this file's cannot run in one module).
"""

import json
import math

import numpy as np
import pytest

import test_transit as tt
import viewer_site as vs
from pixelmedia import projection
from pixelmedia import transit as tr
from pixelmedia.projection import REPO_ROOT
from test_transit import town  # noqa: F401  (a fixture)
from test_transit_viewer import CORE, A
from test_transit_way import M_PER_PX, TRACKS

SHIFT = (0.4, -1.02)


# --- the timetable: which direction runs on, and the other one's stations (shape_runs) -------------------

def _trip(route, shape, way, sign, block="", service="S"):
    return {"route_id": route, "service_id": service, "trip_headsign": sign, "direction_id": way, "block_id": block, "shape_id": shape}


TRIPS = [_trip("MED", "in", "0", "Center City Philadelphia", "3500"), _trip("LAN", "lan_out", "0", "Doylestown", "3500"),
         _trip("LAN", "lan_in", "1", "Center City Philadelphia", "3501"), _trip("MED", "out", "1", "Wawa", "3501"),
         _trip("MED", "out", "1", "Media", "9"), _trip("MED", "in", "0", "Temple University", "3501", "T")]
DIRECTIONS = [{"route_id": "MED", "direction_id": "0", "direction": "Inbound"}, {"route_id": "MED", "direction_id": "1", "direction": "Outbound"},
              {"route_id": "LAN", "direction_id": "0", "direction": "Outbound"}, {"route_id": "LAN", "direction_id": "1", "direction": "Inbound"}]
AHEAD = {"out": ["Elwyn", "Media", "Wawa"], "in": ["Media", "Moylan-Rose Valley", "Suburban Station"], "lan_out": ["Doylestown"], "lan_in": ["Lansdale"]}


def test_the_direction_that_runs_on_says_every_other_place_and_the_other_names_its_stations():
    assert tr.ANYWHERE == "*"
    runs = tr.shape_runs(TRIPS, DIRECTIONS, AHEAD)
    # Media/Wawa: the inbound train runs on as a Doylestown trip. Its shape says "*"; the outbound shape
    # gains the stations a train on the map can still end at. The inbound shape gains none of its own
    # stations: "Media" is on its way too, and must stay the outbound direction's name alone
    assert runs["in"] == {"dir": "0", "to": ["*", "Center City Philadelphia", "Doylestown", "Temple University"]}
    assert runs["out"] == {"dir": "1", "to": ["Elwyn", "Media", "Wawa"]}
    # The other line here: its inbound trip's train runs on as a Media/Wawa trip to Wawa
    assert runs["lan_in"]["to"] == ["*", "Center City Philadelphia", "Wawa"] and runs["lan_out"]["to"] == ["Doylestown"]
    # Without the stations nothing more is said, as before this round
    old = tr.shape_runs(TRIPS, DIRECTIONS)
    assert old["in"] == {"dir": "0", "to": ["Center City Philadelphia", "Doylestown", "Temple University"]}
    assert old["out"] == {"dir": "1", "to": ["Media", "Wawa"]}
    assert tr.shape_runs(TRIPS, DIRECTIONS, None) == old


def test_nothing_more_is_said_where_it_would_not_be_safe():
    old = tr.shape_runs(TRIPS, DIRECTIONS)
    # The stations of the OTHER direction's shape are not known: a train bound for one of them that the
    # headsigns do not name would be sent the wrong way, so the route says nothing more (the other route does)
    part = tr.shape_runs(TRIPS, DIRECTIONS, {k: v for k, v in AHEAD.items() if k != "out"})
    assert part["in"] == old["in"] and part["out"] == old["out"] and "*" in part["lan_in"]["to"]
    # ... a shape of the other direction that is known to have NO station from the map on is known
    assert "*" in tr.shape_runs(TRIPS, DIRECTIONS, {**AHEAD, "out": []})["in"]["to"]
    # EVERY shape of the other direction: a second outbound shape whose stations `ahead` does not hold, beside
    # the one it holds. The route says what a build of round VR1 said (the page would send a train on that
    # second shape bound for one of ITS stations inbound), and the other route says more as before; with the
    # second shape's stations known, this route says more again
    second = TRIPS + [_trip("MED", "out2", "1", "Wawa", "12")]
    got, was = tr.shape_runs(second, DIRECTIONS, AHEAD), tr.shape_runs(second, DIRECTIONS)
    assert {sid: got[sid] for sid in ("in", "out", "out2")} == {sid: was[sid] for sid in ("in", "out", "out2")}
    assert "*" not in got["in"]["to"] and (got["out"]["to"], got["out2"]["to"]) == (["Media", "Wawa"], ["Wawa"])
    assert "*" in got["lan_in"]["to"]
    known = tr.shape_runs(second, DIRECTIONS, {**AHEAD, "out2": ["Wawa"]})
    assert "*" in known["in"]["to"] and known["out"]["to"] == ["Elwyn", "Media", "Wawa"] and known["out2"]["to"] == ["Wawa"]
    # A route none of whose directions runs on: a trolley (each direction ends at its own end; its
    # directions are not called inbound and outbound), and a railway whose trains stay on the line
    d1 = [_trip("D1", "west", "0", "Media", "4102"), _trip("D1", "east", "1", "69th St Transit Center", "4102"),
          _trip("D2", "d2", "0", "Sharon Hill", "4102")]
    said = [{"route_id": "D1", "direction_id": "0", "direction": "Southbound"}, {"route_id": "D1", "direction_id": "1", "direction": "Northbound"},
            {"route_id": "D2", "direction_id": "0", "direction": "Southbound"}]
    got = tr.shape_runs(d1, said, {"west": ["Media", "Orange St"], "east": ["69th St Transit Center"], "d2": []})
    assert got["west"]["to"] == ["Media"] and got["east"]["to"] == ["69th St Transit Center"]
    alone = [t for t in TRIPS if t["route_id"] == "MED"]
    got = tr.shape_runs(alone, DIRECTIONS, AHEAD)
    assert got["in"]["to"] == ["Center City Philadelphia", "Temple University"] and got["out"]["to"] == ["Media", "Wawa"]
    # Both directions run on (a line through the middle, called inbound both ways): nothing more
    both = TRIPS + [_trip("MED", "out", "1", "Wawa", "77"), _trip("LAN", "lan_out", "0", "Doylestown", "77")]
    odd = [{**d, "direction": "Inbound"} if d["route_id"] == "MED" else {**d, "direction": "Outbound"} for d in DIRECTIONS]
    got = tr.shape_runs(both, odd, AHEAD)
    assert "*" not in got["in"]["to"] and "*" not in got["out"]["to"] and "Elwyn" not in got["out"]["to"]
    # Trips that say no direction beside inbound ones that run on: two groups of trips, one of which runs on,
    # but which way the other one goes the timetable does not say. What a build of round VR1 said
    unsaid = [{**t, "direction_id": ""} if t["shape_id"] == "out" else t for t in TRIPS]
    got, was = tr.shape_runs(unsaid, DIRECTIONS, AHEAD), tr.shape_runs(unsaid, DIRECTIONS)
    assert {sid: got[sid] for sid in ("in", "out")} == {sid: was[sid] for sid in ("in", "out")}
    assert got["in"] == {"dir": "0", "to": ["Center City Philadelphia", "Doylestown", "Temple University"]}
    assert got["out"] == {"dir": None, "to": ["Media", "Wawa"]}
    # A shape run both ways, a route with one direction, a timetable without the columns: nothing more
    mixed = tr.shape_runs(TRIPS + [_trip("MED", "in", "1", "Wawa", "8")], DIRECTIONS, AHEAD)
    assert mixed["in"]["dir"] is None and "*" not in mixed["in"]["to"] and mixed["out"]["to"] == ["Media", "Wawa"]
    one = tr.shape_runs([t for t in TRIPS if t["shape_id"] != "out"], DIRECTIONS, AHEAD)
    assert one["in"]["to"] == ["Center City Philadelphia", "Doylestown", "Temple University"]
    assert tr.shape_runs([{"route_id": "D1", "shape_id": "x"}], (), {"x": ["Media"]}) == {"x": {"dir": None, "to": []}}


# --- the stations from the map on (stops_ahead) -----------------------------------------------------------

# A railway through the viewer tests' town: it comes onto drawn ground at x 6144 (row 3 has no frame east
# of it) and leaves at the bottom edge (y 5120). Its stations: two before the map (seen from an outbound
# train), one on it, two after it
LINE = [(7000, 3930), (6000, 3960), (4000, 4060), (2700, 5000), (2400, 5300)]
STATIONS = {"S": ("Swarthmore", (6990, 3930)), "V": ("Moylan-Rose Valley", (6300, 3951)), "M": ("Media", (4000, 4075)),
            "E": ("Elwyn", (2500, 5200)), "W": ("Wawa", (2400, 5300))}


def _stops_gtfs(path, rail_stop_times="all"):
    """tests/test_transit_tracks.py's timetable with stations: a trolley and a railway each way and a bus;
    the inbound rail trip's train runs on as another line's. The bus feed's stop_times.txt is no text:
    reading it would raise. rail_stop_times: "all", "inbound" (the outbound trips have none), None (no table)."""
    route = lambda rid, kind, long="": {"route_id": rid, "route_type": kind, "route_short_name": rid, "route_long_name": long,
                                         "route_color": "DC2E6B"}
    trip = lambda tid, rid, sid, way, sign, block="": {"trip_id": tid, "route_id": rid, "service_id": "S", "shape_id": sid,
                                                       "direction_id": way, "trip_headsign": sign, "block_id": block}
    stop = lambda sid, name, at: dict(zip(("stop_id", "stop_name", "stop_lon", "stop_lat"),
                                          (sid, name, *(repr(float(v[0])) for v in tt._lonlat([at])))))
    calls = lambda tid, ids: [{"trip_id": tid, "stop_id": s, "stop_sequence": str(i + 1)} for i, s in enumerate(ids)]
    bus = {"routes": [route("D1", "0", "Route 101"), route("110", "3")],
           "trips": [trip("d1", "D1", "out", "1", "69th St Transit Center", "4102"), trip("d2", "D1", "back", "0", "Media", "4102"),
                     trip("b1", "110", "bus", "0", "Somewhere")],
           "shapes": (tt._shape_rows("out", [(2900, 3250), (5000, 1800), (6500, 800)])
                      + tt._shape_rows("back", [(6500, 800), (5000, 1800), (2900, 3250)])
                      + tt._shape_rows("bus", [(1000, 1000), (3000, 1000), (3000, 2000)])),
           "directions": [{"route_id": "D1", "direction_id": "0", "direction": "Southbound"},
                          {"route_id": "D1", "direction_id": "1", "direction": "Northbound"}],
           "stops": [stop("T", "Orange St", (2900, 3250))], "stop_times": b"\xff\xfe\x00 never read"}
    times = (calls("m_out", "SVMEW") + calls("m_short", "SVM") if rail_stop_times == "all" else []) + calls("m_in", "WEMVS") + calls("far", "SV")
    rail = {"routes": [route("MED", "2", "Media/Wawa Line"), route("LAN", "2", "Lansdale/Doylestown Line")],
            "trips": [trip("m_in", "MED", "in", "0", "Center City Philadelphia", "3500"), trip("m_out", "MED", "out", "1", "Wawa", "3501"),
                      trip("m_short", "MED", "out", "1", "Media", "9"), trip("l_out", "LAN", "elsewhere", "0", "Doylestown", "3500"),
                      trip("far", "LAN", "far", "0", "Doylestown", "3500")],
            "shapes": tt._shape_rows("in", LINE[::-1]) + tt._shape_rows("out", LINE) + tt._shape_rows("far", [(6990, 3930), (6300, 3951)]),
            "directions": [{"route_id": "MED", "direction_id": "0", "direction": "Inbound"},
                           {"route_id": "MED", "direction_id": "1", "direction": "Outbound"},
                           {"route_id": "LAN", "direction_id": "0", "direction": "Outbound"}],
            "stops": [stop(sid, name, at) for sid, (name, at) in STATIONS.items()]}
    if rail_stop_times:
        rail["stop_times"] = times
    return tt._gtfs_zip(path, bus, rail)


def _map():
    fit = vs.cubic_fit()
    return fit, tr.ground_local(fit, tr.drawn_ground(tt._cells(), vs.CELL))


def test_the_stations_ahead_are_a_shapes_stops_from_the_map_on(tmp_path):
    fit, cut_to = _map()
    gtfs = _stops_gtfs(tmp_path / "gtfs.zip")
    rail = tr.read_gtfs(gtfs, tables=("trips", "shapes"))["rail"]
    lines = tr.shapes_by_id(rail["shapes"])
    ahead = tr.stops_ahead(gtfs, "rail", rail["trips"], lines, fit["bounds_wgs84"], cut_to, SHIFT)
    # Outbound: the two stations before the map are passed when a train comes onto it; the one on the map
    # and the two after it are where it can still end (the trip that ends at Media among them). Inbound: its
    # own. A shape that never comes onto the map has none; a shape without a line (LAN "elsewhere") is not known
    assert ahead == {"out": ["Elwyn", "Media", "Wawa"], "in": ["Media", "Moylan-Rose Valley", "Swarthmore"], "far": []}
    assert tr.stops_ahead(gtfs, "rail", rail["trips"], lines, fit["bounds_wgs84"], cut_to) == ahead   # the shift is 1 m
    # Without drawn ground the map is its lon/lat box, which holds the station just east of drawn ground too
    assert tr.stops_ahead(gtfs, "rail", rail["trips"], lines, fit["bounds_wgs84"])["out"] == ["Elwyn", "Media", "Moylan-Rose Valley", "Wawa"]
    # Trips without stop times are not known; a timetable without the tables gives nothing at all
    part = _stops_gtfs(tmp_path / "part.zip", "inbound")
    assert set(tr.stops_ahead(part, "rail", rail["trips"], lines, fit["bounds_wgs84"], cut_to)) == {"in", "far"}
    assert tr.stops_ahead(_stops_gtfs(tmp_path / "none.zip", None), "rail", rail["trips"], lines, fit["bounds_wgs84"], cut_to) == {}
    # The bus feed's stop times (134 MB in SEPTA's zip; here no text at all) are not for this
    with pytest.raises(UnicodeDecodeError):
        tr.stops_ahead(gtfs, "bus", rail["trips"], lines, fit["bounds_wgs84"], cut_to)


# --- scripts/35_build_transit.py ----------------------------------------------------------------------------

def _built(root, gtfs):
    build = tt._script("35_build_transit.py")
    build.main(["--version", "t9", "--root", str(root), "--gtfs", str(gtfs), "--no-tracks"])
    out = root / "output" / "media" / "transit" / "v202611010"
    shapes = lambda rid: {s["id"]: s for s in json.loads((out / "routes" / f"{rid}.json").read_text())["shapes"]}
    return out, shapes


def test_build_says_which_direction_of_a_railway_runs_on_and_names_the_other_ones_stations(town):  # noqa: F811
    root, _ = town
    out, shapes = _built(root, _stops_gtfs(root / "stations.zip"))
    rail = shapes("MED")
    assert (rail["out"]["dir"], rail["out"]["to"]) == ("1", ["Elwyn", "Media", "Wawa"])
    assert (rail["in"]["dir"], rail["in"]["to"]) == ("0", ["*", "Center City Philadelphia", "Doylestown"])
    assert set(rail["in"]) == set(rail["out"]) == {"id", "pts", "tunnels", "dir", "to"}   # no new key: the page reads "to"
    # The trolley's file says what it said (its blocks run on as another route's too, but neither of its
    # directions is the way into the middle of a network: each ends at its own end), and the bus's nothing
    d1 = shapes("D1")
    assert (d1["back"]["to"], d1["out"]["to"]) == (["Media"], ["69th St Transit Center"])
    assert set(shapes("110")["bus"]) == {"id", "pts", "tunnels"}
    first = tt._files(out)
    _built(root, root / "stations.zip")
    assert tt._files(out) == first   # twice the same bytes
    # A timetable without stop times, or without the outbound trips' stop times: the railway's file says
    # what a build of round VR1 said, and everything else is the same bytes
    for name, rail_stop_times in (("none.zip", None), ("part.zip", "inbound")):
        other, shapes = _built(root, _stops_gtfs(root / name, rail_stop_times))
        assert (shapes("MED")["out"]["to"], shapes("MED")["in"]["to"]) == (["Media", "Wawa"], ["Center City Philadelphia", "Doylestown"]), name
        assert {k: v for k, v in tt._files(other).items() if k not in ("routes.json", "routes/MED.json")} \
            == {k: v for k, v in first.items() if k not in ("routes.json", "routes/MED.json")}, name


RAW = REPO_ROOT / "data" / "raw"
REAL = [RAW / "septa_gtfs_v202611010.zip", RAW / "media_borough_rail_overpass.json", RAW / "media_borough_rail.geojson",
        projection.CITY_LIMITS, REPO_ROOT / "output" / "media" / "tiles" / "v1" / "map.json"]


@pytest.mark.skipif(not all(p.exists() for p in REAL), reason="the timetable, the rail files or the v1 cut are not on this machine")
def test_medias_railway_says_so_and_its_trolley_does_not(tmp_path):
    (tmp_path / "output" / "media" / "tiles" / "v1").mkdir(parents=True)
    (tmp_path / "output" / "media" / "tiles" / "v1" / "map.json").write_text(REAL[-1].read_text())
    tt._script("35_build_transit.py").main(["--version", "v1", "--root", str(tmp_path)])
    folder = tmp_path / "output" / "media" / "transit" / "v202611010"
    shapes = lambda rid: {s["id"]: s for s in json.loads((folder / "routes" / f"{rid}.json").read_text())["shapes"]}
    med = shapes("MED")
    # Outbound: the headsigns (Media, Wawa) and the stations from the map on (Media, Elwyn, Wawa). Not
    # Moylan-Rose Valley, the last station before the map: no train on the map is bound for it going west
    assert med["007300"]["to"] == ["Elwyn", "Media", "Wawa"]
    assert med["300007"]["to"] == ["*", "Center City Philadelphia", "Chestnut Hill East", "Doylestown", "Fox Chase", "Glenside",
                                   "Lansdale", "Norristown Transit Center", "Temple University"]
    d1 = shapes("D1")
    assert {s["id"]: s["to"] for s in d1.values()} == {"319610": ["Providence Road"], "319611": ["Media"],
                                                      "319613": ["69th St Transit Center"], "319615": ["69th St Transit Center"]}
    for rid in ("110", "118", "D1_BUS"):
        assert all(set(s) == {"id", "pts", "tunnels"} for s in shapes(rid).values()), rid


# --- viewer/transit_core.js: what a destination says ------------------------------------------------------

NAMES = "prepareShape, snap, positionOf, planMove, motionAt, onRoute, invert2, RAIL_SNAP_PX, MAX_SNAP_PX, leadsTo"


@pytest.fixture(scope="module")
def js():
    from playwright.sync_api import sync_playwright

    src = CORE.read_text()
    with sync_playwright() as p:
        chromium = p.chromium.launch()
        page = chromium.new_page()
        page.set_content("<html></html>")
        # typeof: a name the module does not have (as found) is left undefined instead of stopping the script
        page.add_script_tag(content=f"{src}\nwindow.T = {{ {NAMES}, ANYWHERE: typeof ANYWHERE === 'undefined' ? undefined : ANYWHERE }};"
                                    " window.__ready = true;", type="module")
        page.wait_for_function("window.__ready === true")
        yield lambda expr, arg=None: page.evaluate(f"(arg) => {{ const T = window.T; {expr} }}", arg)
        chromium.close()


# tests/test_transit_way.py's two tracks (TRACKS: `out` to Media and Wawa along y 1000, `inb` along y 1009,
# neither says more) and, on the same lines, the shapes as this round's build writes them
SAYS = (TRACKS + "const outS = T.prepareShape({id: 'OUT', pts: [3000, 1000, 0, 1000], tunnels: [], dir: '1', to: ['Elwyn', 'Media', 'Wawa']}, inv);"
                 "const inS = T.prepareShape({id: 'IN', pts: [0, 1009, 3000, 1009], tunnels: [],"
                 " dir: '0', to: ['*', 'Center City Philadelphia', 'Doylestown', 'Norristown Transit Center', 'Temple University']}, inv);"
                 "const railS = (way, dest, heading = null) => ({maxPx: T.RAIL_SNAP_PX, others: [outS, inS], track: true, way, dest, heading});"
                 "const first = (shapes, options, y, d) => { const s = T.snap(shapes, 1500, y, null, options({}, d)); return s ? s.shape.id : null; };")


def _run(js, body, **arg):
    return js(SAYS + body, {"A": A, **arg})


def test_the_feeds_initials_and_longer_forms_are_read(js):
    got = _run(js, "const s = T.prepareShape({id: 'S', pts: [0, 0, 10, 0], tunnels: [], dir: '0',"
                   " to: ['Center City Philadelphia', 'Chestnut Hill East', 'Norristown Transit Center', 'Temple University',"
                   "      '69th St Transit Center', 'Wawa', 'Ivy']}, inv);"
                   "return arg.names.map((d) => T.leadsTo(s, d));",
               names=["Norristown TC", "69th St TC", "Norristown T C", "norristown tc.", "Chestnut HE", "Wawa Station", "WAWA (Track 1)", "Ivy",
                      # ... and what is none of them: other letters, initials alone or for the first word, a word too
                      # many, the middle of a name, a longer word that begins like a name, a name under four letters
                      # with words after it
                      "Norristown TX", "Norristown TCX", "TC", "NTC", "N T C", "CC Philadelphia", "Transit Center", "Norristown Center",
                      "Waw Station", "Station Wawa", "Wawaville Station", "Ivy Ridge"])
    assert got == [True] * 8 + [False] * 12
    # "*" in a list is no name, whatever the report says
    got = _run(js, "return arg.names.map((d) => T.leadsTo(inS, d));", names=["*", "North Wales", "", None, "Doylestown"])
    assert got == [False, False, False, False, True]


def test_a_destination_no_shape_names_leads_the_way_that_runs_on(js):
    assert _run(js, "return T.ANYWHERE;") == tr.ANYWHERE   # the build's word and the page's are one
    # Every train is first seen 2 px from the OUTBOUND track (7 px from the inbound one). Real texts of
    # Nov. 27 and of the recorded feeds, and the line's own stations east of the map
    # (the last one is made up: four digits; three, "101", decide nothing since round VR4: tests/test_transit_small.py)
    east = ["Norristown TC", "Chestnut H East", "North Wales", "Warminster", "30th St", "Airport", "West Trenton", "Secane", "Moylan-Rose Valley", "1015"]
    assert _run(js, "return arg.dests.map((d) => first([outS, inS], railS, 1002, d));", dests=east) == ["IN"] * len(east)
    # ... and 2 px from the INBOUND track, the stations an outbound train can end at lead outbound
    west = ["Wawa", "Media", "Elwyn", "elwyn", "Elwyn Station"]
    assert _run(js, "return arg.dests.map((d) => first([outS, inS], railS, 1007, d));", dests=west) == ["OUT"] * len(west)
    # No destination (the feed has given an empty one), or nothing to read in it: nothing is known, the nearer track
    none = ["", None, " ", "?", "*"]
    assert _run(js, "return arg.dests.map((d) => [first([outS, inS], railS, 1002, d), first([outS, inS], railS, 1007, d)]);",
                dests=none) == [["OUT", "IN"]] * len(none)
    # A shape that says no direction says nothing with "*" either (it is not asked: a third shape, out of reach)
    got = _run(js, "const x = T.prepareShape({id: 'X', pts: [0, 1200, 3000, 1200], tunnels: [], to: ['Doylestown', '*']}, inv);"
                   "return first([outS, inS, x], railS, 1002, 'North Wales');")
    assert got == "IN"


def test_a_file_that_does_not_say_so_is_read_as_before(js):
    # The route files of round VR1 (no "*", the outbound list without the stations): a destination that no
    # shape names decides nothing, and the nearer track is taken
    unknown = ["North Wales", "Warminster", "Elwyn", "Somewhere Else", ""]
    got = _run(js, "return arg.dests.map((d) => [first([out, inb], rail, 1002, d), first([out, inb], rail, 1007, d)]);", dests=unknown)
    assert got == [["OUT", "IN"]] * len(unknown)
    # A shape that says no direction is not asked where a vehicle is bound, whatever its list holds (a third
    # shape of the route, out of reach, as an older file's)
    got = _run(js, "const x = T.prepareShape({id: 'X', pts: [0, 1200, 3000, 1200], tunnels: [], to: ['Doylestown', '*']}, inv);"
                   "return first([out, inb, x], rail, 1002, 'Doylestown');")
    assert got == "IN"
    # The trolley's file never says so: with a destination nobody knows its heading decides (screen-left is
    # compass bearing 324, screen-right 144), and without a heading the nearer track
    tram = ("const w = T.prepareShape({id: 'W', pts: [3000, 500, 0, 500], tunnels: [], dir: '0', to: ['Media']}, inv);"
            "const e = T.prepareShape({id: 'E', pts: [0, 506, 3000, 506], tunnels: [], dir: '1', to: ['69th St Transit Center']}, inv);"
            "const at = (y, d, h) => T.snap([w, e], 1500, y, null, {maxPx: T.MAX_SNAP_PX, way: {}, dest: d, heading: h}).shape.id;")
    got = _run(js, tram + "return [at(505, 'Woodland Avenue', 324), at(501, 'Woodland Avenue', 144), at(505, 'Woodland Avenue', null),"
                          " at(501, 'Woodland Avenue', null), at(505, 'Media', null), at(501, '69th St Transit Center', null)];")
    assert got == ["W", "E", "E", "W", "W", "E"]


def test_a_standing_train_bound_for_a_place_no_shape_names_stands_on_the_inbound_track(js):
    # First seen 1 px from the outbound track, then 300 reports off by up to 10 m in any direction (34 px
    # along this track; the tracks lie 9 px apart). As found it was put on the nearer track and kept there
    import random

    for dest in ("Norristown TC", "North Wales"):
        rng, reports = random.Random(7), [[1500, 1001, dest]]
        for _ in range(300):
            r, a = 10 * math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
            e, n = r * math.sin(a), r * math.cos(a)
            reports.append([1500 + A[0][0] * e + A[0][1] * n, 1004.5 + A[1][0] * e + A[1][1] * n, dest])
        seen = _run(js, "return run([outS, inS], arg.reports, railS);", reports=reports)
        assert {s[0] for s in seen} == {"IN"} and {s[3] for s in seen} == {1009}, dest
        xs = [s[2] for s in seen]
        assert all(b >= a for a, b in zip(xs, xs[1:])) and {s[1] for s in seen[1:]} == {"along"}, dest   # never backward, never a jump


def test_a_train_that_ends_at_the_station_and_goes_back_changes_its_track_with_its_destination(js):
    # An outbound train bound for Media comes in from the east (x falls), stands, and its report then names
    # the far end of its next run, in the feed's short form: a new errand, the inbound track, at once
    reports = [[2400, 1004, "Media"], [1900, 1004, "Media"], [1500, 1004, "Media"], [1503, 1005, "Media"],
               [1501, 1004, "Norristown TC"], [1499, 1003, "Norristown TC"], [1700, 1004, "Norristown TC"]]
    seen = _run(js, "return run([outS, inS], arg.reports, railS);", reports=reports)
    assert [s[0] for s in seen] == ["OUT"] * 4 + ["IN"] * 3
    assert [s[2] for s in seen] == [2400, 1900, 1500, 1500, 1501, 1501, 1700]
    # ... and one that has no destination for a while keeps the track it is on
    seen = _run(js, "return run([outS, inS], arg.reports, railS);", reports=[[1500, 1002, "Wawa"], [1490, 1008, ""], [1480, 1008, None]])
    assert [s[0] for s in seen] == ["OUT"] * 3


def test_where_it_goes_still_overrules_a_destination_nobody_could_read(js):
    # An outbound train whose report names a place this page cannot read ("West End") is taken for an
    # inbound one. It runs west all the same: past OVERRULE_M (150 m) and GO_ON_M farther, what it does
    # overrules what its report was taken to say, as it does for a destination that IS read
    px = lambda meters: meters / M_PER_PX
    seen = _run(js, "return run([outS, inS], arg.reports, railS);", reports=[[2000 - px(m), 1002, "West End"] for m in (0, 100, 200, 300)])
    assert [s[0] for s in seen] == ["IN", "IN", "IN", "OUT"] and seen[-1][2] == round(2000 - px(300))
