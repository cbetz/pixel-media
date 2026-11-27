"""Round VR1: the vehicles' shapes lie on the drawn track, each direction on its own
(src/pixelmedia/transit.py, scripts/35_build_transit.py).

Seen on the published page on Nov. 27, 2026: a train stood beside its track, both directions of the
railway shared the upper track, and the trolley's shape was the timetable's own line, beside the rails
and 30 px past their end. Three things mend it, and each is tested here: the datum shift (every shape
is moved as the track paint moves the mapped lines), one track for each direction (by the mapped ways'
tags, else the one to the right), and the mapped tram line for the trolley. A shape also says which way
it leads, for the page (tests/test_transit_way.py).

The helpers are tests/test_transit.py's: its linear fit and box, its made-up ways and timetables, its
town (the viewer tests' map of Media's lattice). The last test reads the real files where this machine
has them, and measures against the track paint's own lines.
"""

import json

import numpy as np
import pytest
from shapely.geometry import LineString, Point

import test_transit as tt
import viewer_site as vs
from pixelmedia import datum, projection, railpaint
from pixelmedia import transit as tr
from pixelmedia.projection import REPO_ROOT
from pixelmedia.viewer_geo import lonlat_to_px
from test_transit import BOX, FIT, town  # noqa: F401  (town: a fixture)

SHIFT = (0.4, -1.02)   # config/media_borough.json "wgs84_to_nad83_m": 0.40 m east, 1.02 m south
SHIFT_PX = (3.62, 0.67)  # ... on Media's map


def _px(local, fit=FIT):
    """Local meters -> map px of a fit."""
    lon, lat = tr.lonlat_from_local(*np.asarray(local, float).T)
    return np.column_stack(lonlat_to_px(fit, lon, lat))


def _pts(piece):
    return np.reshape(piece["pts"], (-1, 2))


def _off(piece, line_px):
    """How far the points of a built piece lie from a line in map px, at most."""
    line = LineString(line_px)
    return max(line.distance(Point(p)) for p in LineString(_pts(piece)).segmentize(5.0).coords)


# --- the datum shift ----------------------------------------------------------------------------

def test_the_shift_is_the_one_of_the_maps_areas(monkeypatch):
    assert tr.datum_shift(tt._meta()) == SHIFT
    two = {"version": "t9", "areas": [{"area": "a"}, {"area": "b"}]}
    monkeypatch.setattr(tr, "load_config", lambda name: {"wgs84_to_nad83_m": [0.4, -1.02]})
    assert tr.datum_shift(two) == SHIFT
    monkeypatch.setattr(tr, "load_config", lambda name: {})
    assert tr.datum_shift(two) is None  # a config without the key moves nothing
    monkeypatch.setattr(tr, "load_config", lambda name: {"wgs84_to_nad83_m": [0.4, -1.02]} if name == "a" else {})
    with pytest.raises(ValueError, match="map version t9 move WGS84 coordinates by different amounts"):
        tr.datum_shift(two)


def test_a_shape_is_moved_by_the_shift_before_it_is_projected_and_cut():
    fit = vs.cubic_fit()
    lon, lat = tt._lonlat([(1000, 1000), (3000, 1000), (3000, 2000)])
    [plain] = tr.shape_pieces(lon, lat, fit, fit["bounds_wgs84"], "bus", None)
    [moved] = tr.shape_pieces(lon, lat, fit, fit["bounds_wgs84"], "bus", None, None, None, SHIFT)
    assert plain["pts"] == [1000, 1000, 3000, 1000, 3000, 2000]
    # 0.40 m east and 1.02 m south are 3.62 px right and 0.67 px down on this map: not left, not up
    assert moved["pts"] == [1004, 1001, 3004, 1001, 3004, 2001] and set(moved) == {"pts", "tunnels"}
    # The ground it is cut to is the map's own and stays: a shape that leaves drawn ground still ends on
    # the cell's edge, where the moved line crosses it
    cut_to = tr.ground_local(fit, tr.drawn_ground(tt._cells(), vs.CELL))
    lon, lat = tt._lonlat([(5000, 500), (7000, 600)])
    [plain] = tr.shape_pieces(lon, lat, fit, fit["bounds_wgs84"], "bus", None, cut_to)
    [moved] = tr.shape_pieces(lon, lat, fit, fit["bounds_wgs84"], "bus", None, cut_to, None, SHIFT)
    assert plain["pts"] == [5000, 500, 6144, 557] and moved["pts"] == [5004, 501, 6144, 558]


# --- one track for each direction ---------------------------------------------------------------

def _line_east():
    lon, lat = tt._straight_shape()
    return lon, lat, tt._local(lon, lat)[0]


def test_each_direction_of_a_railway_takes_the_track_to_its_right():
    lon, lat, (x0, y0) = _line_east()
    # Two main tracks 4 m apart north of the timetable's line, mapped in opposite directions, no tags
    north = tt._way([(x0 - 200, y0 + 12), (x0 + 1200, y0 + 12)], railway="rail", usage="main")
    south = tt._way([(x0 + 1200, y0 + 8), (x0 - 200, y0 + 8)], railway="rail", usage="main")
    tracks = tr.Tracks({"elements": [north, south]})
    [plain] = tr.shape_pieces(lon, lat, FIT, BOX, "rail", None)
    [east] = tr.shape_pieces(lon, lat, FIT, BOX, "rail", None, None, tracks)
    [west] = tr.shape_pieces(lon[::-1], lat[::-1], FIT, BOX, "rail", None, None, tracks)
    up = lambda piece: plain["pts"][1] - piece["pts"][1]   # px above the timetable's line; a meter north is 0.905 px
    assert up(east) == pytest.approx(8 * 0.905, abs=0.15)   # eastbound: the south track is on its right
    assert up(west) == pytest.approx(12 * 0.905, abs=0.15)  # westbound: the north one
    assert east["pts"][0] < east["pts"][-2] and west["pts"][0] > west["pts"][-2]  # each in its own direction
    # A track is kept to a tenth of a pixel; the timetable's own line stays in whole pixels
    assert any(v != int(v) for v in east["pts"] + west["pts"]) and all(isinstance(v, int) for v in plain["pts"])


def test_the_mapped_ways_tags_say_which_track_before_the_rule_does():
    lon, lat, (x0, y0) = _line_east()
    # railway:preferred_direction: the north track is run eastward (forward along a way mapped west to
    # east), the south one westward: left-hand running, against the rule
    north = tt._way([(x0 - 200, y0 + 12), (x0 + 1200, y0 + 12)], railway="rail", usage="main",
                    **{"railway:preferred_direction": "forward"})
    south = tt._way([(x0 - 200, y0 + 8), (x0 + 1200, y0 + 8)], railway="rail", usage="main",
                    **{"railway:preferred_direction": "backward"})
    tracks = tr.Tracks({"elements": [north, south]})
    [plain] = tr.shape_pieces(lon, lat, FIT, BOX, "rail", None)
    [east] = tr.shape_pieces(lon, lat, FIT, BOX, "rail", None, None, tracks)
    [west] = tr.shape_pieces(lon[::-1], lat[::-1], FIT, BOX, "rail", None, None, tracks)
    assert plain["pts"][1] - east["pts"][1] == pytest.approx(12 * 0.905, abs=0.15)
    assert plain["pts"][1] - west["pts"][1] == pytest.approx(8 * 0.905, abs=0.15)


def test_tracks_are_moved_by_the_shift_and_rounded_as_the_paint_rounds_them():
    lon, lat, (x0, y0) = _line_east()
    # A main track with one corner of 10 degrees, 5 m north of the timetable's line where they meet
    bend = [(x0 - 200, y0 + 5), (x0 + 500, y0 + 5), (x0 + 1200, y0 + 5 + 700 * np.tan(np.radians(10)))]
    way = tt._way(bend, railway="rail", usage="main")
    [sharp] = tr.Tracks({"elements": [way]}).lines
    # The paint's own rounding (railpaint._rounded): 15 m to each side of the corner, 0.65 m inside it
    assert np.asarray(sharp.coords) == pytest.approx(np.asarray(railpaint._rounded(LineString(bend)).coords), abs=1e-6)
    assert sharp.distance(Point(bend[1])) == pytest.approx(15 * np.sin(np.radians(5)) / 2, abs=0.01)
    [moved] = tr.Tracks({"elements": [way]}, SHIFT).lines
    # (the module's local meters are a plain grid of degrees, half a percent short north to south: 1.015 for 1.02)
    assert np.asarray(moved.coords) - np.asarray(sharp.coords) == pytest.approx(np.tile(SHIFT, (len(sharp.coords), 1)), abs=0.006)
    # ... and a shape laid on it stays within a quarter of a pixel of that line, corner and all
    lon, lat = tr.lonlat_from_local(*np.asarray([(x0, y0), (x0 + 500, y0), (x0 + 1000, y0 + 500 * np.tan(np.radians(10)))]).T)
    [piece] = tr.shape_pieces(lon, lat, FIT, BOX, "rail", None, None, tr.Tracks({"elements": [way]}, SHIFT), SHIFT)
    assert _off(piece, _px(moved.coords)) <= 0.3
    assert _off(piece, _px(bend)) > 0.9  # not on the line as mapped: 1.1 m beside it is 1.2 px here


# --- the trolley on the mapped tram line --------------------------------------------------------

def _tram_ways(x0, y0, tags=True):
    """Media's trolley track in small: one track from its west end to a switch A at 600 m, two tracks
    east of it (the eastbound one straight on, the westbound one 3.3 m north of it, joined to A by a
    crossover from B), and a spur that runs on west from B beside the single track."""
    said = {"railway:preferred_direction": "forward"} if tags else {}
    a, b = (x0 + 600, y0), (x0 + 640, y0 + 3.3)
    return {"single": tt._way([(x0, y0), a], railway="tram"),
            "eastbound": tt._way([a, (x0 + 1400, y0)], railway="tram", **said),
            "westbound": tt._way([(x0 + 1400, y0 + 3.3), b], railway="tram", **said),
            "crossover": tt._way([b, a], railway="tram", service="crossover", **said),
            "spur": tt._way([b, (x0 + 585, y0 + 3.3)], railway="tram", service="spur")}


@pytest.mark.parametrize("tags", [True, False], ids=["by the ways' tags", "by the rule: the track to the right"])
def test_a_trolley_shape_takes_the_mapped_line_of_its_direction_and_ends_where_the_track_ends(tags):
    lon, lat, (x0, y0) = _line_east()
    ways = _tram_ways(x0, y0, tags)
    tracks = tr.Tracks({"elements": list(ways.values())})
    assert tracks.lines == [] and len(tracks.ways) == 5
    # The timetable's line: between the two tracks, from 10 m west of the track's end to 1300 m
    m = lambda d: lon[0] + d / tr.M_PER_DEG_LON
    line = (np.array([m(-10), m(1300)]), np.full(2, lat[0] + 1.5 / tr.M_PER_DEG_LAT))
    [east] = tr.shape_pieces(*line, FIT, BOX, "trolley", None, None, tracks)
    [west] = tr.shape_pieces(line[0][::-1], line[1][::-1], FIT, BOX, "trolley", None, None, tracks)
    a, b = (x0 + 600, y0), (x0 + 640, y0 + 3.3)
    # Eastbound: the single track from its end, through the switch, along the eastbound track
    assert _off(east, _px([(x0, y0), a, (x0 + 1300, y0)])) <= 0.3
    assert _pts(east)[0] == pytest.approx(_px([(x0, y0)])[0], abs=0.06)          # at the track's end, not 10 m before it
    assert _pts(east)[-1] == pytest.approx(_px([(x0 + 1300, y0)])[0], abs=0.06)   # abreast of the shape's own end
    # Westbound: the other track, over the crossover (its two corners rounded: up to 0.3 m off the
    # mapped corners), and the single track to its end
    assert _off(west, _px([(x0 + 1300, y0 + 3.3), b, a, (x0, y0)])) <= 0.4
    assert _pts(west)[0] == pytest.approx(_px([(x0 + 1300, y0 + 3.3)])[0], abs=0.06)
    assert _pts(west)[-1] == pytest.approx(_px([(x0, y0)])[0], abs=0.06)
    # The two directions: 3.3 m (3 px here) apart on the double track, one line on the single track
    far, near = _px([(x0 + 1000, y0 + 3.3), (x0 + 1000, y0)]), _px([(x0 + 300, y0)])
    assert LineString(_pts(west)).distance(Point(far[0])) < 0.1 and LineString(_pts(east)).distance(Point(far[1])) < 0.1
    assert LineString(_pts(west)).distance(Point(near[0])) < 0.1 and LineString(_pts(east)).distance(Point(near[0])) < 0.1
    # A short turn that ends just west of the switch ends there on the running track, not on the spur beside it
    short = (np.array([m(1300), m(590)]), line[1])
    [turn] = tr.shape_pieces(*short, FIT, BOX, "trolley", None, None, tracks)
    assert _pts(turn)[-1] == pytest.approx(_px([(x0 + 590, y0)])[0], abs=0.06)
    assert _off(turn, _px([(x0 + 1300, y0 + 3.3), b, a, (x0 + 590, y0)])) <= 0.4


def test_a_trolley_with_no_tram_way_beside_it_stays_the_timetables_line():
    lon, lat, (x0, y0) = _line_east()
    [plain] = tr.shape_pieces(lon, lat, FIT, BOX, "trolley", None)
    for ways in ([tt._way([(x0 - 200, y0 + 60), (x0 + 1200, y0 + 60)], railway="tram")],     # 60 m away all along
                 [tt._way([(x0 - 200, y0 + 5), (x0 + 500, y0 + 5)], railway="tram")],        # beside it half the way
                 [tt._way([(x0 - 200, y0 + 5), (x0 + 1200, y0 + 5)], railway="rail", usage="main")]):  # a railway
        assert tr.shape_pieces(lon, lat, FIT, BOX, "trolley", None, None, tr.Tracks({"elements": ways})) == [plain]


# --- which way a shape leads ----------------------------------------------------------------------

TRIPS = [
    {"route_id": "MED", "service_id": "S", "trip_headsign": "Center City Philadelphia", "direction_id": "0", "block_id": "3500", "shape_id": "in"},
    {"route_id": "LAN", "service_id": "S", "trip_headsign": "Doylestown", "direction_id": "0", "block_id": "3500", "shape_id": "lan_out"},
    {"route_id": "LAN", "service_id": "S", "trip_headsign": "Center City Philadelphia", "direction_id": "1", "block_id": "3501", "shape_id": "lan_in"},
    {"route_id": "MED", "service_id": "S", "trip_headsign": "Wawa", "direction_id": "1", "block_id": "3501", "shape_id": "out"},
    {"route_id": "MED", "service_id": "S", "trip_headsign": "Media", "direction_id": "1", "block_id": "9", "shape_id": "out"},
    {"route_id": "MED", "service_id": "T", "trip_headsign": "Temple University", "direction_id": "0", "block_id": "3501", "shape_id": "in"},
]
DIRECTIONS = [{"route_id": "MED", "direction_id": "0", "direction": "Inbound"}, {"route_id": "MED", "direction_id": "1", "direction": "Outbound"},
              {"route_id": "LAN", "direction_id": "0", "direction": "Outbound"}, {"route_id": "LAN", "direction_id": "1", "direction": "Inbound"}]


def test_a_shape_leads_where_its_trips_go_and_where_their_trains_run_on_to():
    runs = tr.shape_runs(TRIPS, DIRECTIONS)
    # The inbound trip's train runs on as a Doylestown trip (one block): the live feed says "Doylestown"
    # of it while it is in Media. The outbound trip's train came in as another line's trip to the
    # middle: that is not where the outbound one leads. A block of another day's service is another train
    assert runs["in"] == {"dir": "0", "to": ["Center City Philadelphia", "Doylestown", "Temple University"]}
    assert runs["out"] == {"dir": "1", "to": ["Media", "Wawa"]}
    assert tr.shape_runs(TRIPS)["in"] == {"dir": "0", "to": ["Center City Philadelphia", "Temple University"]}
    # A timetable without the columns, and a shape run both ways, say no direction
    assert tr.shape_runs([{"route_id": "D1", "shape_id": "x"}]) == {"x": {"dir": None, "to": []}}
    assert tr.shape_runs([{**TRIPS[0], "shape_id": "s"}, {**TRIPS[3], "shape_id": "s"}])["s"]["dir"] is None


# --- scripts/35_build_transit.py ------------------------------------------------------------------

NORTH = [(2400, 5290), (2720, 5020), (4020, 4080), (6500, 3955)]   # a railway's two main tracks, 10 px apart,
SOUTH = [(2400, 5300), (2720, 5030), (4020, 4090), (6500, 3965)]   # on drawn ground from the bottom edge to x 6144
TRAM = [(2925, 3237), (5000, 1804), (6500, 804)]                   # the trolley's track: ends 25 px short of the timetable's line


def _directed_gtfs(path):
    """tests/test_transit.py's town with a timetable that says which way its trips go: a trolley and a
    railway each way, a bus, and the train of the inbound rail trip running on as another line's."""
    route = lambda rid, kind, long="": {"route_id": rid, "route_type": kind, "route_short_name": rid, "route_long_name": long,
                                         "route_color": "DC2E6B"}
    trip = lambda rid, sid, way, sign, block="": {"route_id": rid, "service_id": "S", "shape_id": sid, "direction_id": way,
                                                  "trip_headsign": sign, "block_id": block}
    bus = {"routes": [route("D1", "0", "Route 101"), route("110", "3")],
           "trips": [trip("D1", "out", "1", "69th St Transit Center"), trip("D1", "back", "0", "Media"),
                     trip("110", "bus", "0", "Somewhere")],
           "shapes": (tt._shape_rows("out", [(2900, 3250), (5000, 1800), (6500, 800)])
                      + tt._shape_rows("back", [(6500, 800), (5000, 1800), (2900, 3250)])
                      + tt._shape_rows("bus", [(1000, 1000), (3000, 1000), (3000, 2000)]))}
    rail = {"routes": [route("MED", "2", "Media/Wawa Line"), route("LAN", "2", "Lansdale/Doylestown Line")],
            "trips": [trip("MED", "in", "0", "Center City Philadelphia", "3500"), trip("MED", "out", "1", "Wawa", "3501"),
                      trip("LAN", "elsewhere", "0", "Doylestown", "3500")],
            "shapes": (tt._shape_rows("in", [(2700, 5000), (4000, 4060), (6000, 3960)])
                       + tt._shape_rows("out", [(6000, 3960), (4000, 4060), (2700, 5000)])),
            "directions": [{"route_id": "MED", "direction_id": "0", "direction": "Inbound"},
                           {"route_id": "MED", "direction_id": "1", "direction": "Outbound"},
                           {"route_id": "LAN", "direction_id": "0", "direction": "Outbound"}]}
    return tt._gtfs_zip(path, bus, rail)


def _mapped(points_px, rounded=True):
    """A track mapped along `points_px` (map px of the viewer tests' map) as the build lays a shape on it:
    moved by the datum shift, its corners rounded, in map px."""
    lon, lat = datum.wgs84_to_working(*tt._lonlat(points_px), shift_m=SHIFT)
    line = LineString(np.column_stack(tr.local_m(lon, lat)))
    return _px((railpaint._rounded(line) if rounded else line).coords, vs.cubic_fit())


def test_build_lays_each_direction_on_its_own_track_and_says_which_way_it_leads(town):  # noqa: F811
    root, _ = town
    gtfs = _directed_gtfs(root / "directed.zip")
    tracks = root / "rail_overpass.json"
    tracks.write_text(json.dumps({"elements": [
        tt._way(tt._local(*tt._lonlat(NORTH)), railway="rail", usage="main", **{"railway:track_ref": "1"}),
        tt._way(tt._local(*tt._lonlat(SOUTH)), railway="rail", usage="main", **{"railway:track_ref": "2"}),
        tt._way(tt._local(*tt._lonlat(TRAM)), railway="tram")]}))
    build = tt._script("35_build_transit.py")
    build.main(["--version", "t9", "--root", str(root), "--gtfs", str(gtfs), "--tracks", str(tracks)])
    out = root / "output" / "media" / "transit" / "v202611010"
    index = json.loads((out / "routes.json").read_text())
    assert index["datum_shift_m"] == [0.4, -1.02] and set(index["routes"]) == {"D1", "110", "MED"}
    # The railway: two shapes, the inbound one (rightward on the map) on the lower track, which is the one
    # to its right, the outbound one on the upper; each within a quarter of a pixel of its track as moved
    # by the datum shift and rounded
    rail = {s["id"]: s for s in json.loads((out / "routes" / "MED.json").read_text())["shapes"]}
    assert set(rail) == {"in", "out"}
    assert {k: rail["in"][k] for k in ("dir", "to")} == {"dir": "0", "to": ["Center City Philadelphia", "Doylestown"]}
    assert {k: rail["out"][k] for k in ("dir", "to")} == {"dir": "1", "to": ["Wawa"]}
    assert _off(rail["in"], _mapped(SOUTH)) <= 0.3 and _off(rail["out"], _mapped(NORTH)) <= 0.3
    assert rail["in"]["pts"][0] < rail["in"]["pts"][-2] and rail["out"]["pts"][0] > rail["out"]["pts"][-2]
    # ... which is not the track as mapped (the shift is 3.7 px), and away from the corners it is the
    # mapped line moved 3.62 px right and 0.67 px down, whatever rounds the corners
    assert _off(rail["in"], _mapped(SOUTH, rounded=False)) > 3 and _off(rail["in"], np.asarray(SOUTH, float) + SHIFT_PX) > 3
    straight = [p for p in _pts(rail["in"]) if all(np.hypot(*(p - np.asarray(c))) > 80 for c in SOUTH[1:3])]
    moved = LineString(np.asarray(SOUTH, float) + SHIFT_PX)
    assert len(straight) >= 2 and max(moved.distance(Point(p)) for p in straight) <= 0.3
    # The trolley: both directions on the one mapped track, each other's reverse, to the track's own end
    d1 = {s["id"]: s for s in json.loads((out / "routes" / "D1.json").read_text())["shapes"]}
    assert (d1["back"]["dir"], d1["back"]["to"], d1["out"]["dir"], d1["out"]["to"]) == ("0", ["Media"], "1", ["69th St Transit Center"])
    assert _off(d1["back"], _mapped(TRAM)) <= 0.3 and _off(d1["out"], _mapped(TRAM)) <= 0.3
    assert _pts(d1["back"])[-1] == pytest.approx(_mapped(TRAM)[0], abs=0.06) and d1["out"]["pts"][:2] == d1["back"]["pts"][-2:]
    assert _pts(d1["out"])[-1][1] == 1024 and _pts(d1["back"])[0][1] == 1024       # and to the edge of drawn ground
    # The bus: the timetable's line moved by the shift and nothing else, in whole pixels, no new word
    [bus] = json.loads((out / "routes" / "110.json").read_text())["shapes"]
    assert bus == {"id": "bus", "pts": [1004, 1001, 3004, 1001, 3004, 2001], "tunnels": []}
    # Twice the same bytes
    first = tt._files(out)
    build.main(["--version", "t9", "--root", str(root), "--gtfs", str(gtfs), "--tracks", str(tracks)])
    assert tt._files(out) == first


def test_build_without_tracks_moves_the_timetables_lines_by_the_shift_and_still_says_their_direction(town, capsys):  # noqa: F811
    root, _ = town
    gtfs = _directed_gtfs(root / "directed.zip")
    build = tt._script("35_build_transit.py")
    build.main(["--version", "t9", "--root", str(root), "--gtfs", str(gtfs), "--no-tracks"])
    out = root / "output" / "media" / "transit" / "v202611010"
    d1 = {s["id"]: s for s in json.loads((out / "routes" / "D1.json").read_text())["shapes"]}
    assert d1["out"]["pts"][:2] == [2904, 3251] and d1["back"]["pts"][-2:] == [2904, 3251]
    assert d1["out"]["dir"] == "1" and d1["back"]["to"] == ["Media"]
    rail = {s["id"]: s for s in json.loads((out / "routes" / "MED.json").read_text())["shapes"]}
    assert sorted(rail) == ["in", "out"] and _pts(rail["in"]).tolist() == _pts(rail["out"])[::-1].tolist()  # one line, as before
    assert "rail and trolley shapes left as the timetable draws them (--no-tracks): D1 shape back, D1 shape out, MED shape in, MED shape out" \
        in capsys.readouterr().out


# --- the real files, where this machine has them ---------------------------------------------------

RAW = REPO_ROOT / "data" / "raw"
REAL = [RAW / "septa_gtfs_v202611010.zip", RAW / "media_borough_rail_overpass.json", RAW / "media_borough_rail.geojson",
        projection.CITY_LIMITS, REPO_ROOT / "output" / "media" / "tiles" / "v1" / "map.json"]


def _painted(meta):
    """The lines the track paint lays its rails along (railpaint.layout: the ways of one gauge joined into
    routes, corners rounded), in map px of the cut: [(kind, labels of its ways, LineString)]."""
    cfg = projection.load_config("media_borough")
    cam, ox, oy = projection.IsoCamera.from_config(cfg), *meta["lattice_origin_px"]
    lines = railpaint.area_lines(cfg)["tracks"]
    out = []
    for kind in ("rail", "tram"):
        of = [t for t in lines if (t.get("railway") == "tram") == (kind == "tram")]
        for route in railpaint._routes([t["line"] for t in of], [t.get("track") for t in of]):
            labels = {t["track"] for t in of if t["track"] and route.distance(t["line"].interpolate(0.5, normalized=True)) < 0.01}
            sx, sy = cam.world_to_screen(*np.asarray(railpaint._rounded(route).coords).T, 0.0)
            out.append((kind, labels, LineString(np.column_stack([sx - ox, sy - oy]))))
    return out


@pytest.mark.skipif(not all(p.exists() for p in REAL), reason="the timetable, the rail files or the v1 cut are not on this machine")
def test_medias_built_shapes_lie_on_the_painted_track_each_direction_on_its_own(tmp_path, monkeypatch):
    import shapely

    meta = json.loads(REAL[-1].read_text())
    build = tt._script("35_build_transit.py")

    def built(root):
        (root / "output" / "media" / "tiles" / "v1").mkdir(parents=True)
        (root / "output" / "media" / "tiles" / "v1" / "map.json").write_text(REAL[-1].read_text())
        build.main(["--version", "v1", "--root", str(root)])
        folder = root / "output" / "media" / "transit" / "v202611010"
        return {rid: {s["id"]: s for s in json.loads((folder / "routes" / f"{rid}.json").read_text())["shapes"]}
                for rid in json.loads((folder / "routes.json").read_text())["routes"]}

    new = built(tmp_path / "new")
    painted = _painted(meta)
    track = lambda ref: next(line for kind, labels, line in painted if kind == "rail" and any(l[2] == "main" and l[3] == ref for l in labels))
    off = lambda shape, line: shapely.distance(shapely.points(np.asarray(LineString(_pts(shape)).segmentize(2.0).coords)), line)
    # The railway. Outbound (to Wawa: westward) on the track OpenStreetMap numbers 1, inbound on track 2,
    # each within half a pixel of the painted centre line all the way (it was 1.4 px in the median and
    # 4.3 px at the worst, both directions on track 1)
    out, inb = new["MED"]["007300"], new["MED"]["300007"]
    assert (out["dir"], inb["dir"]) == ("1", "0") and "Wawa" in out["to"] and "Doylestown" in inb["to"] and "Wawa" not in inb["to"]
    assert off(out, track("1")).max() <= 0.5 and off(inb, track("2")).max() <= 0.5
    assert np.median(off(out, track("2"))) > 8 and np.median(off(inb, track("1"))) > 8
    # ... which is the track to the right of each: seen from the outbound shape the inbound one lies to
    # the left (map px, y down: a point to the left of a direction has a negative cross product)
    p = np.asarray(LineString(_pts(out)).segmentize(50.0).coords)
    q = np.asarray([LineString(_pts(inb)).interpolate(LineString(_pts(inb)).project(Point(a))).coords[0] for a in p[:-1]])
    t = np.diff(p, axis=0)
    assert ((t[:, 0] * (q - p[:-1])[:, 1] - t[:, 1] * (q - p[:-1])[:, 0]) < 0).all()
    # The trolley: on the painted tram lines (through the switch its line is a curve between two of
    # them: under a pixel), each direction on its own track where there are two, one line where there is
    # one, and to the mapped track's west end, where the timetable's line ran 30 px past it
    trams = shapely.union_all([line for kind, _, line in painted if kind == "tram"])
    west, east = new["D1"]["319611"], new["D1"]["319615"]
    assert (west["dir"], west["to"], east["dir"], east["to"]) == ("0", ["Media"], "1", ["69th St Transit Center"])
    assert off(west, trams).max() <= 1.0 and off(east, trams).max() <= 0.5 and np.median(off(west, trams)) <= 0.1
    w, e = LineString(_pts(west)), LineString(_pts(east))
    apart = [w.distance(e.interpolate(d)) for d in np.arange(0, e.length, 10.0)]
    xs = [e.interpolate(d).x for d in np.arange(0, e.length, 10.0)]
    assert max(a for a, x in zip(apart, xs) if x < 5650) <= 0.3 and min(a for a, x in zip(apart, xs) if x > 5950) >= 8
    end = min((Point(line.coords[i]) for kind, _, line in painted if kind == "tram" for i in (0, -1)), key=lambda pt: pt.x)
    assert Point(_pts(west)[-1]).distance(end) <= 0.1 and Point(_pts(east)[0]).distance(end) <= 0.1
    # The buses: the same shapes as a build without the shift, every point 3 or 4 px right and 0 or 1 px
    # down (3.62 and 0.67 before rounding); a point on the edge of drawn ground stays on that edge
    monkeypatch.setattr(tr, "datum_shift", lambda meta: None)
    old = built(tmp_path / "old")
    for rid in ("110", "118", "D1_BUS"):
        assert set(new[rid]) == set(old[rid])
        for sid, shape in new[rid].items():
            assert set(shape) == {"id", "pts", "tunnels"}
            a, b = _pts(old[rid][sid]), _pts(shape)
            assert a.shape == b.shape, (rid, sid)
            for (x0, y0), (x1, y1) in zip(a, b):
                on_edge = x0 % 1024 == 0 or y0 % 1024 == 0
                assert (x1 - x0 in (3, 4) and y1 - y0 in (0, 1)) or (on_edge and abs(x1 - x0) <= 5 and abs(y1 - y0) <= 5), (rid, sid, x0, y0, x1, y1)
