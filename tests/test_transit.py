"""src/pixelmedia/transit.py and the scripts that feed it and are fed by it
(04r_fetch_transit.py, 35_build_transit.py): static files for the live
transit layer.

Nothing here needs the network, the timetable zip or a built map: the
timetables are small zips made here, the map.json is the viewer tests' own
(tests/viewer_site.py: Media's lattice and a fit of the real projection),
and everything is written under tmp_path. One test reads the real timetable
where it is on disk."""

import csv
import importlib.util
import io
import json
import zipfile

import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon

import viewer_site as vs
from pixelmedia import projection
from pixelmedia import transit as tr
from pixelmedia.projection import REPO_ROOT

# A linear lon/lat -> px fit: 1 px per 1e-5 degree, y down (north is up)
FIT = {"lon0": -75.15, "lat0": 39.95, "su": 0.01, "sv": 0.01,
       "cx": [5000.0, 1000.0, 0, 0, 0, 0, 0, 0, 0, 0], "cy": [5000.0, 0, -1000.0, 0, 0, 0, 0, 0, 0, 0]}
BOX = [-75.2, 39.9, -75.1, 40.0]

needs_boundary = pytest.mark.skipif(not projection.CITY_LIMITS.exists(),
                                    reason="the borough boundary is not on this machine (04l)")


def _script(name):
    spec = importlib.util.spec_from_file_location(name.split("_", 1)[1].removesuffix(".py"), REPO_ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_route_kinds():
    assert tr.route_kind("MED", "2") == "rail"
    assert tr.route_kind("D1", "0") == "trolley"
    assert tr.route_kind("M1", "1") == "trolley"  # the Norristown line, a light metro
    assert tr.route_kind("110", "3") == "bus"
    assert tr.route_kind("66", "11") == "bus"  # trackless trolley
    # The two subway lines are never drawn: the El is in no live feed, the Broad Street Line is
    # underground. The original project's "el" kind (trains placed from the timetable) is gone
    assert tr.route_kind("L1", "1") is None
    assert tr.route_kind("B1", "1") is None
    assert "el" not in tr.TUNNEL_TYPES


def test_the_timetable_half_is_gone():
    # Nothing can build el_schedule.json any more (decision D2: this town has no El)
    for name in ("el_schedule", "services_by_date", "gtfs_seconds", "project_along"):
        assert not hasattr(tr, name), name


def test_runs_of_share_boundaries():
    assert tr.runs_of([0, 0, 1, 1, 0]) == [(0, 2, False), (2, 4, True), (4, 4, False)]


# --- reading the timetable -----------------------------------------------------------------------

def _table(rows):
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    return out.getvalue()


def _gtfs_zip(path, bus, rail):
    """A gtfs_public.zip as SEPTA packs it: google_bus.zip and google_rail.zip, each a zip of
    <table>.txt. bus, rail: {table: [row dicts] or the file's bytes}."""
    with zipfile.ZipFile(path, "w") as outer:
        for name, tables in (("google_bus.zip", bus), ("google_rail.zip", rail)):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as inner:
                for table, rows in tables.items():
                    inner.writestr(f"{table}.txt", rows if isinstance(rows, bytes) else _table(rows))
            outer.writestr(name, buf.getvalue())
    return path


def test_read_gtfs_opens_only_the_tables_it_is_asked_for(tmp_path):
    # stop_times.txt is 134 MB unpacked in SEPTA's bus feed and only the El's timetable read it.
    # Here it is not even text: reading it would raise
    feed = {"routes": [{"route_id": "D1", "route_type": "0"}], "trips": [{"route_id": "D1", "shape_id": "S"}],
            "shapes": [{"shape_id": "S", "shape_pt_lat": "39.92", "shape_pt_lon": "-75.39", "shape_pt_sequence": "1"}],
            "stops": [{"stop_id": "A", "stop_lon": "-75.39", "stop_lat": "39.92"}], "stop_times": b"\xff\xfe\x00 not a table"}
    path = _gtfs_zip(tmp_path / "gtfs.zip", feed, feed)
    feeds = tr.read_gtfs(path)
    assert set(feeds) == {"bus", "rail"}
    assert set(feeds["bus"]) == set(feeds["rail"]) == {"routes", "trips", "shapes"}
    assert feeds["bus"]["routes"] == [{"route_id": "D1", "route_type": "0"}]
    assert set(tr.read_gtfs(path, tables=("stops", "calendar"))["rail"]) == {"stops"}  # a table the feed lacks is left out
    with pytest.raises(UnicodeDecodeError):
        tr.read_gtfs(path, tables=("stop_times",))


# --- tunnels (optional: Media has none, the build passes tunnels=None) ---------------------------------

def _straight_shape():
    # 1 km due east along lat 39.95, from lon -75.16 to about -75.148
    lon = np.linspace(-75.16, -75.16 + 1000 / tr.M_PER_DEG_LON, 50)
    lat = np.full_like(lon, 39.95)
    return lon, lat


def _osm(ways, **tags):
    return {"elements": [{"type": "way", "tags": {"railway": t, **tags},
                          "geometry": [{"lon": lo, "lat": la} for lo, la in pts]} for t, pts in ways]}


def test_tunnel_along_half_the_route_is_flagged():
    lon, lat = _straight_shape()
    mid = lon[0] + 500 / tr.M_PER_DEG_LON
    tunnels = tr.Tunnels(_osm([("subway", [(mid, 39.95), (lon[-1] + 0.001, 39.95)])]))
    [piece] = tr.shape_pieces(lon, lat, FIT, BOX, "trolley", tunnels)
    [[d0, d1]] = piece["tunnels"]
    total = tr.cumulative(np.asarray(piece["pts"], float).reshape(-1, 2))[-1]
    assert d0 == pytest.approx(total / 2, abs=total * 0.02)  # starts at the portal, within one 5 m step
    assert d1 == pytest.approx(total, abs=1)


def test_crossing_tunnel_or_wrong_type_is_not_flagged():
    lon, lat = _straight_shape()
    mid = lon[0] + 500 / tr.M_PER_DEG_LON
    crossing = ("subway", [(mid, 39.94), (mid, 39.96)])  # runs north-south under the route
    beside = ("rail", [(lon[0], 39.95), (lon[-1], 39.95)])  # a Regional Rail tunnel isn't a trolley's
    tunnels = tr.Tunnels(_osm([crossing, beside]))
    [piece] = tr.shape_pieces(lon, lat, FIT, BOX, "trolley", tunnels)
    assert piece["tunnels"] == []
    [bus] = tr.shape_pieces(lon, lat, FIT, BOX, "bus", tr.Tunnels(_osm([("subway", [(lon[0], 39.95), (lon[-1], 39.95)])])))
    assert bus["tunnels"] == []  # buses are never hidden


def test_without_tunnels_every_shape_keeps_an_empty_tunnels_list():
    # The viewer reads shape.tunnels (transit_core.js prepareShape): the key stays though the town has none
    [piece] = tr.shape_pieces(*_straight_shape(), FIT, BOX, "rail", None)
    assert piece["tunnels"] == [] and set(piece) == {"pts", "tunnels"}


def test_shape_leaving_the_map_splits_into_pieces():
    lon = np.array([-75.15, -75.25, -75.25, -75.15])  # out past the west edge and back
    lat = np.array([39.95, 39.95, 39.96, 39.96])
    pieces = tr.shape_pieces(lon, lat, FIT, BOX, "bus", None)
    assert len(pieces) == 2
    # Ends on the map edge (lon -75.2 -> x = 5000 + 1000 * -5 = 0)
    assert min(pieces[0]["pts"][0::2]) == 0


# --- out-and-back spikes (Nov. 18) -------------------------------------------------------------
# SEPTA's Wilmington/Newark shape 007201 goes out and back over about 20 m near University
# City (points 84-88). Clipping split it into 4 pieces, and trains lost cars there.

def test_out_and_back_spike_is_removed():
    x = np.array([0.0, 250, 270, 250, 500])
    y = np.zeros(5)
    rx, ry = tr.remove_spikes(x, y)
    assert list(rx) == [0, 250, 500] and list(ry) == [0, 0, 0]


def test_retraced_spike_with_overlapping_points_is_removed():
    # The 007201 pattern: A, B, back to near A, A again, B again, then on
    x = np.array([0.0, 100, 120, 102, 100, 120, 300])
    y = np.array([0.0, 0, 5, 0.5, 0, 5, 50])
    rx, ry = tr.remove_spikes(x, y)
    seg = np.diff(np.column_stack([rx, ry]), axis=0)
    cos = (seg[:-1] * seg[1:]).sum(1) / np.hypot(*seg.T)[:-1] / np.hypot(*seg.T)[1:]
    assert (cos > -0.94).all()  # no reversal left
    assert (rx[0], rx[-1]) == (0, 300)


def test_real_turnarounds_are_kept():
    # Around a block: 90-degree turns, not a reversal
    block = (np.array([0.0, 100, 100, 0, 0]), np.array([0.0, 0, 60, 60, 120]))
    # A U-turn onto a parallel street 10 m away: reverses, but doesn't retrace
    uturn = (np.array([0.0, 100, 100, 0]), np.array([0.0, 0, 10, 10]))
    # A long out-and-back (a 200 m spur to a terminal and back) is a real route
    spur = (np.array([0.0, 100, 300, 100, 100]), np.array([0.0, 0, 0, 0, 200]))
    for x, y in (block, uturn, spur):
        rx, ry = tr.remove_spikes(x, y)
        assert list(rx) == list(x) and list(ry) == list(y)


def test_wilmington_shape_is_one_piece():
    # The real shape, on this file's own fit and box (they hold University City): no map is needed
    gtfs = REPO_ROOT / "data" / "raw" / "septa_gtfs_v202611010.zip"
    if not gtfs.exists():
        pytest.skip("the timetable zip is not on this machine (04r)")
    shapes = tr.shapes_by_id(tr.read_gtfs(gtfs)["rail"]["shapes"])
    pieces = tr.shape_pieces(*shapes["007201"], FIT, BOX, "rail", None)
    assert len(pieces) == 1


def test_short_gap_between_tunnels_is_underground():
    # OSM tags the Center City tunnel in stretches with gaps at the underground stations
    # (Suburban, Jefferson): a train stopped there showed a car between skyscrapers.
    # A gap under TUNNEL_GAP_M between two tunnels is underground too; a longer one isn't.
    lon, lat = _straight_shape()
    m = lambda d: lon[0] + d / tr.M_PER_DEG_LON
    near = tr.Tunnels(_osm([("rail", [(m(100), 39.95), (m(400), 39.95)]), ("rail", [(m(500), 39.95), (m(900), 39.95)])]))
    [piece] = tr.shape_pieces(lon, lat, FIT, BOX, "rail", near)
    assert len(piece["tunnels"]) == 1
    far = tr.Tunnels(_osm([("rail", [(m(100), 39.95), (m(300), 39.95)]), ("rail", [(m(700), 39.95), (m(900), 39.95)])]))
    [piece] = tr.shape_pieces(lon, lat, FIT, BOX, "rail", far)
    assert len(piece["tunnels"]) == 2


# --- drawn ground (decision D1: vehicles are shown on every cell that has a frame) ---------------------

def _cells():
    """Media's 28 frames as cells of the map's canvas (tests/viewer_site.py)."""
    return [(c - vs.COL0, r - vs.ROW0) for c, r in vs.MEDIA_FRAMES]


def _lattice():
    """What tr.map_lattice gives for Media, made from the viewer tests' frame list, so that the
    tests need no borough line on disk (the real one clips the lattice to it)."""
    cells = {(c - vs.COL0, r - vs.ROW0): ("media_borough", projection.Frame(
        c, r, vs.RECT_ORIGIN[0] + c * vs.CELL, vs.RECT_ORIGIN[1] + r * vs.CELL, vs.CELL)) for c, r in vs.MEDIA_FRAMES}
    return {"cells": cells, "cols": vs.COLS, "rows": vs.ROWS, "counts": {"media_borough": len(cells)},
            "x0": vs.ORIGIN[0], "y0": vs.ORIGIN[1]}, vs.CELL


def _meta(version="t9"):
    """The fields of a cut's map.json that the transit builds read."""
    return {"version": version, "areas": [{"area": "media_borough", "label": "Media Borough, Pennsylvania",
                                           "cells": len(vs.MEDIA_FRAMES)}],
            "width": vs.WIDTH, "height": vs.HEIGHT, "lattice_origin_px": list(vs.ORIGIN), "fit": vs.cubic_fit()}


def _write_map(root, version="t9", **override):
    path = root / "output" / "media" / "tiles" / version
    path.mkdir(parents=True)
    (path / "map.json").write_text(json.dumps({**_meta(version), **override}))


def test_px_to_lonlat_runs_the_fit_backward():
    fit = vs.cubic_fit()
    rng = np.random.default_rng(3)
    x, y = rng.uniform(0, vs.WIDTH, 200), rng.uniform(0, vs.HEIGHT, 200)
    lon, lat = tr.px_to_lonlat(fit, x, y)
    # Against the projection itself, not the fit: where the map really puts that lon/lat
    tx, ty = vs.true_px(lon, lat)
    assert np.max(np.hypot(tx - x, ty - y)) < 1e-3
    lon1, lat1 = tr.px_to_lonlat(fit, 4096.0, 2560.0)  # a single point works like an array
    assert vs.true_px(float(lon1), float(lat1)) == pytest.approx((4096.0, 2560.0), abs=1e-3)


def test_drawn_ground_is_the_cells_that_have_a_frame():
    ground = tr.drawn_ground(_cells(), vs.CELL)
    assert ground.area == 28 * vs.CELL ** 2
    ring = tr.ground_ring(ground)
    # One ring of whole pixels, not closed, corners only: Media's 28 cells make a stair of 16
    assert len(ring) == 32 and all(isinstance(v, int) for v in ring) and ring[:2] != ring[-2:]
    assert Polygon(np.reshape(ring, (-1, 2))).equals(ground)
    # A drawn cell's middle is inside; the bare corners of the canvas are not
    assert ground.contains(Point(512, 512)) and ground.contains(Point(7700, 1500))
    assert not ground.contains(Point(7700, 500)) and not ground.contains(Point(500, 4600))


def test_ground_in_parts_or_with_a_hole_is_refused():
    # The viewer's test takes one ring (transit_core.js pointInPolygon): rather no file than a wrong one
    with pytest.raises(ValueError, match="one ring"):
        tr.ground_ring(tr.drawn_ground([(0, 0), (2, 0)], 100))
    ring_of_cells = [(c, r) for c in range(3) for r in range(3) if (c, r) != (1, 1)]
    with pytest.raises(ValueError, match="one ring"):
        tr.ground_ring(tr.drawn_ground(ring_of_cells, 100))


def _lonlat(points):
    """Map px of the viewer tests' map -> the lon/lat arrays a GTFS shape has."""
    x, y = np.asarray(points, float).T
    return tr.px_to_lonlat(vs.cubic_fit(), x, y)


def test_shapes_are_cut_to_drawn_ground():
    fit = vs.cubic_fit()
    ground = tr.drawn_ground(_cells(), vs.CELL)
    cut_to = tr.ground_local(fit, ground)
    # Along the top row from a drawn cell into the bare corner (cells 6 and 7 of row 0 have no frame),
    # down into row 1, which is drawn, and back west
    lon, lat = _lonlat([(5000, 500), (7000, 500), (7000, 1500), (5000, 1500)])
    whole = tr.shape_pieces(lon, lat, fit, fit["bounds_wgs84"], "bus", None)
    assert len(whole) == 1 and max(whole[0]["pts"][0::2]) == 7000  # the lon/lat box alone keeps the bare stretch
    first, second = tr.shape_pieces(lon, lat, fit, fit["bounds_wgs84"], "bus", None, cut_to)
    assert first["pts"] == [5000, 500, 6144, 500]          # ends on the cell's edge, to the pixel
    assert second["pts"] == [7000, 1024, 7000, 1500, 5000, 1500]
    # Nothing built lies off drawn ground (whole pixels: an end may sit on the edge itself)
    for piece in (first, second):
        for x, y in np.reshape(piece["pts"], (-1, 2)):
            assert ground.distance(Point(x, y)) == 0
    # A shape that only crosses bare canvas gives nothing
    lon, lat = _lonlat([(6500, 100), (8000, 900)])
    assert tr.shape_pieces(lon, lat, fit, fit["bounds_wgs84"], "bus", None, cut_to) == []


@needs_boundary
def test_map_lattice_is_the_canvas_map_json_describes():
    u, size = tr.map_lattice(_meta())
    assert size == vs.CELL and sorted(u["cells"]) == sorted(_cells())
    assert {f.name for _, f in u["cells"].values()} == {f"frame_{c:02d}_{r:02d}" for c, r in vs.MEDIA_FRAMES}
    # A cut made on another lattice is refused: what is built would not line up with its tiles
    for wrong in ({"lattice_origin_px": [0, 0]}, {"width": vs.WIDTH + vs.CELL},
                  {"areas": [{"area": "media_borough", "label": "", "cells": 27}]}, {"areas": []}):
        with pytest.raises(ValueError, match="map version t9"):
            tr.map_lattice({**_meta(), **wrong})


def test_read_map_names_the_cut_that_is_missing(tmp_path):
    _write_map(tmp_path, "t9")
    assert tr.read_map("t9", tmp_path)["version"] == "t9"
    with pytest.raises(ValueError, match="tiles/v18/map.json is missing"):
        tr.read_map("v18", tmp_path)


# --- rail shapes on the mapped track -------------------------------------------------------------------
# SEPTA's Media/Wawa shape runs up to 60 px beside the drawn rails (Nov. 25); OpenStreetMap's
# main track lies on them.

def _way(points, **tags):
    lon, lat = tr.lonlat_from_local(*np.asarray(points, float).T)
    return {"type": "way", "tags": tags, "geometry": [{"lon": float(a), "lat": float(b)} for a, b in zip(lon, lat)]}


def _local(lon, lat):
    return np.column_stack(tr.local_m(lon, lat))


def test_rail_shape_takes_the_main_track_beside_it():
    lon, lat = _straight_shape()
    x0, y0 = _local(lon, lat)[0]
    # Main track 15 m north of the shape, in two ways that meet end to end and run the other way;
    # a siding 5 m north, which is nearer, and another railway 100 m south
    main = [_way([(x0 + 1200, y0 + 15), (x0 + 400, y0 + 15)], railway="rail", usage="main"),
            _way([(x0 + 400, y0 + 15), (x0 - 200, y0 + 15)], railway="rail", usage="main")]
    siding = _way([(x0 - 200, y0 + 5), (x0 + 1200, y0 + 5)], railway="rail", service="yard")
    far = _way([(x0 - 200, y0 - 100), (x0 + 1200, y0 - 100)], railway="rail", usage="main")
    tracks = tr.Tracks({"elements": main + [siding, far]})
    assert len(tracks.lines) == 2  # the two ways of one track are joined; the siding is left out
    [plain] = tr.shape_pieces(lon, lat, FIT, BOX, "rail", None)
    [moved] = tr.shape_pieces(lon, lat, FIT, BOX, "rail", None, None, tracks)
    # 15 m north is 15 / 110,540 degrees of latitude = 13.6 px up on this fit; the whole line moved there
    ys = np.asarray(moved["pts"][1::2])
    assert (ys == ys[0]).all() and plain["pts"][1] - ys[0] == pytest.approx(13.6, abs=1)
    # It keeps the shape's direction (west to east) although the mapped ways run east to west,
    # and it is the track's own stretch inside the box: longer than the shape, to the box's edges
    xs = moved["pts"][0::2]
    assert xs[0] < xs[-1] and xs[0] < plain["pts"][0] and xs[-1] > plain["pts"][-2]
    # Only rail shapes move
    assert tr.shape_pieces(lon, lat, FIT, BOX, "trolley", None, None, tracks) == [plain]


def test_rail_shape_with_no_track_beside_it_stays():
    lon, lat = _straight_shape()
    x0, y0 = _local(lon, lat)[0]
    [plain] = tr.shape_pieces(lon, lat, FIT, BOX, "rail", None)
    # Too far all along; beside it for the first half only; and no main track at all
    for ways in ([_way([(x0 - 200, y0 + 60), (x0 + 1200, y0 + 60)], railway="rail", usage="main")],
                 [_way([(x0 - 200, y0 + 10), (x0 + 500, y0 + 10)], railway="rail", usage="main")],
                 [_way([(x0 - 200, y0 + 10), (x0 + 1200, y0 + 10)], railway="tram", usage="main")],
                 []):
        assert tr.shape_pieces(lon, lat, FIT, BOX, "rail", None, None, tr.Tracks({"elements": ways})) == [plain]


def test_moved_rail_shape_ends_where_the_track_leaves_drawn_ground():
    fit = vs.cubic_fit()
    ground = tr.drawn_ground(_cells(), vs.CELL)
    cut_to = tr.ground_local(fit, ground)
    # A shape and, 40 px below it, its track: both run east out of the last drawn cell of row 3
    shape = _lonlat([(4500, 3500), (6800, 3500)])
    track = _local(*_lonlat([(4000, 3540), (7000, 3540)]))
    tracks = tr.Tracks({"elements": [_way(track, railway="rail", usage="main")]})
    [moved] = tr.shape_pieces(*shape, fit, fit["bounds_wgs84"], "rail", None, cut_to, tracks)
    assert moved["pts"][-2:] == [6144, 3540]  # on the ground's edge, on the track's line
    assert moved["pts"][:2] == [4000, 3540]   # and west as far as the mapped track goes on drawn ground


def test_track_that_crosses_drawn_ground_twice_gives_the_stretch_beside_the_shape():
    fit = vs.cubic_fit()
    cut_to = tr.ground_local(fit, tr.drawn_ground(_cells(), vs.CELL))
    # One track: east along row 0 into the bare corner, down into row 1 and back west (two stretches on
    # drawn ground). One shape runs 30 px above its first stretch, another 30 px below its second
    track = _local(*_lonlat([(4800, 500), (7000, 500), (7000, 1500), (4800, 1500)]))
    tracks = tr.Tracks({"elements": [_way(track, railway="rail", usage="main")]})
    [first] = tr.shape_pieces(*_lonlat([(5000, 470), (6500, 470)]), fit, fit["bounds_wgs84"], "rail", None, cut_to, tracks)
    assert first["pts"] == [4800, 500, 6144, 500]
    [second] = tr.shape_pieces(*_lonlat([(6800, 1530), (5000, 1530)]), fit, fit["bounds_wgs84"], "rail", None, cut_to, tracks)
    assert second["pts"] == [7000, 1024, 7000, 1500, 4800, 1500]


# --- scripts/35_build_transit.py ---------------------------------------------------------------------------

def _shape_rows(sid, points):
    lon, lat = _lonlat(points)
    return [{"shape_id": sid, "shape_pt_lat": repr(float(b)), "shape_pt_lon": repr(float(a)), "shape_pt_sequence": str(i)}
            for i, (a, b) in enumerate(zip(lon, lat))]


def _town_gtfs(path):
    """A small timetable on the viewer tests' map: a trolley that leaves drawn ground, a bus,
    a bus that only crosses a bare corner, an El inside the map, and a rail line."""
    route = lambda rid, kind, long="", color="DC2E6B": {"route_id": rid, "route_type": kind, "route_short_name": rid,
                                                        "route_long_name": long, "route_color": color}
    bus = {"routes": [route("D1", "0", "Route 101"), route("110", "3", "", ""), route("111", "3"), route("L1", "1")],
           "trips": [{"route_id": "D1", "shape_id": "out"}, {"route_id": "D1", "shape_id": "back"},
                     {"route_id": "D1", "shape_id": "out_again"}, {"route_id": "110", "shape_id": "bus"},
                     {"route_id": "111", "shape_id": "corner"}, {"route_id": "L1", "shape_id": "el"}],
           "shapes": (_shape_rows("out", [(2900, 3250), (5000, 1800), (6500, 800)])
                      + _shape_rows("out_again", [(2900, 3250), (5000, 1800), (6500, 800)])
                      + _shape_rows("back", [(6500, 800), (5000, 1800), (2900, 3250)])
                      + _shape_rows("bus", [(1000, 1000), (3000, 1000), (3000, 2000)])
                      + _shape_rows("corner", [(6500, 100), (8000, 900)])
                      + _shape_rows("el", [(1000, 500), (3000, 500)])),
           "stop_times": b"\xff\xfe\x00 never read"}
    rail = {"routes": [route("MED", "2", "Media/Wawa Line", "4F758B")],
            "trips": [{"route_id": "MED", "shape_id": "rail"}],
            "shapes": _shape_rows("rail", [(2700, 5000), (4000, 4100), (6000, 4000)])}
    return _gtfs_zip(path, bus, rail)


@pytest.fixture
def town(tmp_path, monkeypatch):
    """A root with one cut (t9) and a timetable zip; the lattice is Media's, without the borough line."""
    monkeypatch.setattr(tr, "map_lattice", lambda meta: _lattice())
    _write_map(tmp_path, "t9")
    return tmp_path, _town_gtfs(tmp_path / "gtfs.zip")


def _files(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def test_build_writes_routes_cut_to_drawn_ground(town, capsys):
    root, gtfs = town
    build = _script("35_build_transit.py")
    build.main(["--version", "t9", "--root", str(root), "--gtfs", str(gtfs), "--no-tracks"])
    out = root / "output" / "media" / "transit" / "v202611010"
    files = _files(out)
    # No El timetable, no file for the El, none for the bus that never touches a frame
    assert set(files) == {"routes.json", "routes/D1.json", "routes/110.json", "routes/MED.json"}
    index = json.loads(files["routes.json"])
    assert index["gtfs_release"] == "v202611010" and index["map_version"] == "t9"
    assert set(index["routes"]) == {"D1", "110", "MED"}
    assert index["routes"]["D1"] == {"kind": "trolley", "color": "#DC2E6B", "name": "Route 101", "short": "D1"}
    assert index["routes"]["110"] == {"kind": "bus", "color": "#666666", "name": "110", "short": "110"}
    assert index["routes"]["MED"]["kind"] == "rail" and index["rail_lines"] == {"Media/Wawa": "MED"}
    # "city" is what viewer/transit.js tests a report against: drawn ground, not the borough line
    ground = tr.drawn_ground(_cells(), vs.CELL)
    assert index["city"] == tr.ground_ring(ground) and "Drawn ground" in index["city_about"]
    assert index["rail_track"] == [] and index["credit"] == "Vehicle positions and route shapes: SEPTA."
    # Reproducible: the zip is named by its hash, and no date is written
    import hashlib
    assert index["gtfs_sha256"] == hashlib.sha256(gtfs.read_bytes()).hexdigest() and "built" not in index
    d1 = json.loads(files["routes/D1.json"])
    assert d1["route"] == "D1" and [s["id"] for s in d1["shapes"]] == ["back", "out"]  # "out_again" is the same line
    for s in d1["shapes"]:
        assert set(s) == {"id", "pts", "tunnels"} and s["tunnels"] == []
    # The trolley runs up into the bare corner (row 0 has no frame east of x 6144): its shape ends where
    # it crosses the top of row 1 there, on the edge of drawn ground, not at the map's lon/lat box
    # (Round VR1: every shape is moved by the datum shift before it is projected, 3.62 px right and 0.67 px
    # down on this map: the line drawn from (2900, 3250) starts at (2904, 3251) and crosses y 1024 at x 6169)
    out_shape = np.reshape(d1["shapes"][1]["pts"], (-1, 2))
    assert tuple(out_shape[0]) == (2904, 3251) and tuple(out_shape[-1]) == (6169, 1024)
    for name in ("routes/D1.json", "routes/110.json", "routes/MED.json"):
        for s in json.loads(files[name])["shapes"]:
            assert all(ground.distance(Point(x, y)) == 0 for x, y in np.reshape(s["pts"], (-1, 2))), name
    assert "never on drawn ground, so without a file: 111" in capsys.readouterr().out


def test_a_second_build_works_and_gives_the_same_bytes(town):
    root, gtfs = town
    build = _script("35_build_transit.py")
    args = ["--version", "t9", "--root", str(root), "--gtfs", str(gtfs), "--no-tracks"]
    build.main(args)
    out = root / "output" / "media" / "transit" / "v202611010"
    first = _files(out)
    # What an earlier build left and this one does not make: the original project's El timetable, a route
    # that has left the map, a half-written file
    (out / "el_schedule.json").write_text("{}")
    (out / "routes" / "L1.json").write_text("{}")
    (out / "routes" / "D1.json").write_text("{")
    build.main(args)  # the original refused: "each release is built once"
    assert _files(out) == first


def test_build_moves_the_rail_shape_onto_the_mapped_track(town):
    root, gtfs = town
    build = _script("35_build_transit.py")
    tracks = root / "rail_overpass.json"
    # The mapped main track runs 30 px below the timetable's line near the station
    track = _local(*_lonlat([(2400, 5300), (2720, 5030), (4020, 4130), (6500, 4005)]))
    tracks.write_text(json.dumps({"elements": [_way(track, railway="rail", usage="main")]}))
    build.main(["--version", "t9", "--root", str(root), "--gtfs", str(gtfs), "--tracks", str(tracks)])
    out = root / "output" / "media" / "transit" / "v202611010"
    index = json.loads((out / "routes.json").read_text())
    assert index["rail_track"] == ["rail_overpass.json"] and "OpenStreetMap" in index["credit"]
    # Round VR1: every line is moved by the datum shift before it is projected (3.62 px right, 0.67 px down on
    # this map), and a track's corners are rounded as the track paint rounds them (the corner of 32 degrees at
    # (4020, 4130) by up to 5.7 px). Moved so, the timetable's line leaves drawn ground for 1.6 px at the corner
    # (4096, 4096) of the lattice: it is two parts, each on the track's stretch beside it, two shapes for one
    shapes = json.loads((out / "routes" / "MED.json").read_text())["shapes"]
    assert [s["id"] for s in shapes] == ["rail", "rail.1"]
    mapped = LineString(np.asarray([(2400, 5300), (2720, 5030), (4020, 4130), (6500, 4005)]) + (3.62, 0.67))
    for shape in shapes:
        line = LineString(np.reshape(shape["pts"], (-1, 2)))
        far = [p for p in line.coords if Point(p).distance(Point(4020, 4130)) > 80]  # away from the rounded corner
        assert max(mapped.distance(Point(p)) for p in far) < 1.5               # on the track
        assert max(mapped.distance(Point(p)) for p in line.coords) < 6         # ... and round its corner
        assert line.distance(Point(4000, 4100)) > 20                            # not where the timetable drew it
        assert shape["pts"][0] < shape["pts"][-2]                               # still west to east, as the shape runs
    # The trolley is SEPTA's line, moved by the datum shift like every line (no tram way is mapped here)
    d1 = json.loads((out / "routes" / "D1.json").read_text())["shapes"]
    assert d1[1]["pts"][:2] == [2904, 3251]


def test_build_refuses_a_cut_that_is_not_there(town):
    root, gtfs = town
    build = _script("35_build_transit.py")
    with pytest.raises(SystemExit, match="tiles/v18/map.json is missing"):
        build.main(["--version", "v18", "--root", str(root), "--gtfs", str(gtfs)])
    with pytest.raises(SystemExit, match="04r_fetch_transit.py downloads it"):
        build.main(["--version", "t9", "--root", str(root), "--gtfs", str(root / "absent.zip")])
    with pytest.raises(SystemExit, match="no such file: .*absent.json"):
        build.main(["--version", "t9", "--root", str(root), "--gtfs", str(gtfs), "--tracks", str(root / "absent.json")])
    assert not (root / "output" / "media" / "transit").exists()
    with pytest.raises(SystemExit):  # the cut is an argument now: no map of another city is assumed
        build.main(["--root", str(root), "--gtfs", str(gtfs)])


# --- scripts/04r_fetch_transit.py -------------------------------------------------------------------------

def test_fetch_asks_for_the_timetable_and_nothing_else(tmp_path, monkeypatch, capsys):
    fetch = _script("04r_fetch_transit.py")
    # The tunnel half is gone: this map has no rail tunnel, so OpenStreetMap is not asked
    assert not hasattr(fetch, "fetch_tunnels") and not hasattr(fetch, "fetch_overpass")
    asked, recorded = [], {}

    class Reply:
        content = b"a zip"

    monkeypatch.setattr(fetch, "RAW", tmp_path)
    monkeypatch.setattr(fetch, "get_with_retry", lambda url, **kw: asked.append(url) or Reply())
    monkeypatch.setattr(fetch, "record", lambda name, entry: recorded.update({name: entry}))
    fetch.fetch_gtfs()
    assert asked == ["https://github.com/septadev/GTFS/releases/download/v202611010/gtfs_public.zip"]
    assert (tmp_path / "septa_gtfs_v202611010.zip").read_bytes() == b"a zip"
    entry = recorded["septa_gtfs_v202611010.zip"]
    assert entry["query_url"] == asked[0] and entry["bytes"] == 5 and entry["credit"] == "SEPTA"
    # With the zip on disk a run asks nobody
    fetch.fetch_gtfs()
    assert len(asked) == 1 and "already downloaded" in capsys.readouterr().out
