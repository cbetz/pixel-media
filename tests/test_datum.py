"""The working coordinate frame (pixelmedia.datum).

A mistake here costs about a metre, three to four map pixels: NAD83 sources
must be unprojected with no datum operation, and true WGS84 sources moved by
the measured east/north offset, in the right direction."""

import math

import numpy as np
import pytest
import rasterio.crs
import rasterio.warp
from pyproj import CRS, Geod, Transformer
from shapely.geometry import MultiPolygon, Point, Polygon

from pixelmedia import datum
from pixelmedia.projection import LocalFrame

# Around Media Borough, in US survey feet (the two State Plane CRSs share one
# projection, so the same numbers are valid in both)
X = np.array([2620000.0, 2629902.0, 2631250.5, 2640000.0])
Y = np.array([220000.0, 222416.0, 221100.25, 230000.0])
LON, LAT = -75.3889, 39.9208  # the area's projection origin
SHIFT = (0.40, -1.02)  # config "wgs84_to_nad83_m": metres east, metres north


def _metres(dlon, dlat, lat=LAT):
    """Degree differences as metres on the ground (east, north)."""
    per_lon, per_lat = datum.metres_to_degrees(1.0, 1.0, lat)
    return np.asarray(dlon) / per_lon, np.asarray(dlat) / per_lat


# ------------------------------------------------------------ pure projection


@pytest.mark.parametrize("crs", ["EPSG:6565", "EPSG:3365"])
def test_round_trip(crs):
    lon, lat = datum.to_lonlat(X, Y, crs)
    assert (-75.5 < lon).all() and (lon < -75.3).all() and (39.9 < lat).all() and (lat < 40.0).all()
    x, y = datum.from_lonlat(lon, lat, crs)
    assert np.abs(x - X).max() < 1e-6 and np.abs(y - Y).max() < 1e-6  # feet: under a micrometre
    lon2, lat2 = datum.to_lonlat(x, y, crs)
    assert np.abs(lon2 - lon).max() < 1e-12 and np.abs(lat2 - lat).max() < 1e-12


def test_to_lonlat_is_pyproj_6565_to_its_own_geographic_crs():
    # EPSG:6318 is NAD83(2011), the geographic CRS EPSG:6565 is built on
    expect = Transformer.from_crs("EPSG:6565", "EPSG:6318", always_xy=True).transform(X, Y)
    got = datum.to_lonlat(X, Y, "EPSG:6565")
    assert np.array_equal(got[0], expect[0]) and np.array_equal(got[1], expect[1])
    back = Transformer.from_crs("EPSG:6318", "EPSG:6565", always_xy=True).transform(*expect)
    again = datum.from_lonlat(*expect, "EPSG:6565")
    assert np.array_equal(again[0], back[0]) and np.array_equal(again[1], back[1])


def test_harn_goes_to_harn_not_through_a_wgs84_transformation():
    # EPSG:3365 is NAD83(HARN). Its own geographic CRS is EPSG:4152; PROJ's
    # "EPSG:3365 -> EPSG:4326" applies a Helmert shift of about 0.9 m here
    expect = Transformer.from_crs("EPSG:3365", "EPSG:4152", always_xy=True).transform(X, Y)
    got = datum.to_lonlat(X, Y, "EPSG:3365")
    assert np.array_equal(got[0], expect[0]) and np.array_equal(got[1], expect[1])
    # The two State Plane CRSs are one projection on one ellipsoid: the same
    # feet give the same degrees, which is the whole point of the working frame
    same = datum.to_lonlat(X, Y, "EPSG:6565")
    assert np.abs(got[0] - same[0]).max() < 1e-12 and np.abs(got[1] - same[1]).max() < 1e-12


@pytest.mark.parametrize("crs", ["EPSG:6565", "EPSG:3365", "EPSG:2272", "EPSG:26918", "ESRI:102039"])
def test_the_operation_is_a_map_projection_and_nothing_else(crs):
    for transformer in datum._resolve(crs)[2:]:
        steps = transformer.definition
        assert "proj=" in steps
        for datum_step in ("helmert", "gridshift", "nadgrids", "towgs84", "molodensky", "deformation"):
            assert datum_step not in steps, steps


def test_geographic_crs():
    assert datum.geographic_crs("EPSG:6565").to_epsg() == 6318  # NAD83(2011)
    assert datum.geographic_crs("EPSG:3365").to_epsg() == 4152  # NAD83(HARN)
    assert datum.geographic_crs(2272).to_epsg() == 4269  # NAD83
    assert datum.geographic_crs("EPSG:26918").to_epsg() == 4269
    assert datum.geographic_crs("EPSG:4269").to_epsg() == 4269  # already geographic
    assert isinstance(datum.geographic_crs("EPSG:6565"), CRS)


def test_compound_and_foreign_crs_objects_are_accepted():
    # The 2024 LAZ tiles declare State Plane + NAVD88 as one compound CRS
    compound = CRS.from_user_input("EPSG:6565+6360")
    assert compound.is_compound and datum.geographic_crs(compound).to_epsg() == 6318
    a, b = datum.to_lonlat(X, Y, compound), datum.to_lonlat(X, Y, "EPSG:6565")
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    # rasterio hands over its own CRS class
    c = datum.to_lonlat(X, Y, rasterio.crs.CRS.from_epsg(3365))
    assert np.abs(c[0] - b[0]).max() < 1e-12 and np.abs(c[1] - b[1]).max() < 1e-12
    with pytest.raises(ValueError):
        datum.to_lonlat(1.0, 2.0, "EPSG:4978")  # geocentric: no lon/lat to unproject to


def test_a_geographic_crs_is_left_alone():
    lon, lat = np.array([-75.39, -75.38]), np.array([39.92, 39.93])
    out = datum.to_lonlat(lon, lat, "EPSG:4269")
    assert np.array_equal(out[0], lon) and np.array_equal(out[1], lat)
    assert out[0] is not lon  # a copy: the caller's array is never handed back
    assert datum.from_lonlat(-75.39, 39.92, "EPSG:4269") == (-75.39, 39.92)


def test_scalars_arrays_and_shapes():
    lon, lat = datum.to_lonlat(2629902.0, 222416.0, "EPSG:6565")
    assert isinstance(lon, float) and isinstance(lat, float)
    grid_x, grid_y = np.meshgrid(X, Y)
    glon, glat = datum.to_lonlat(grid_x, grid_y, "EPSG:6565")
    assert glon.shape == (4, 4) and glat.dtype == np.float64
    assert glon[1, 1] == lon and glat[1, 1] == lat
    llon, llat = datum.to_lonlat([2629902.0], [222416.0], 6565)  # lists, and an int code
    assert isinstance(llon, np.ndarray) and llon[0] == lon and llat[0] == lat


# --------------------------------------------- the same projection on WGS84


def test_working_datum_crs_keeps_projection_and_units():
    src = CRS.from_user_input("EPSG:3365")
    crs = datum.projected_crs_on_working_datum("EPSG:3365")
    assert isinstance(crs, CRS) and crs.is_projected
    assert crs.geodetic_crs.to_epsg() == 4326
    assert [a.unit_name for a in crs.axis_info] == ["US survey foot", "US survey foot"]
    assert crs.coordinate_operation.method_name == src.coordinate_operation.method_name
    mine = {p.name: (p.value, p.unit_name) for p in crs.coordinate_operation.params}
    theirs = {p.name: (p.value, p.unit_name) for p in src.coordinate_operation.params}
    assert sorted(mine) == sorted(theirs) and len(mine) == 6
    for name, (value, unit) in theirs.items():
        # PROJ writes parameters with 15 significant digits (39 deg 20 min as
        # 39.3333333333333): a difference of nanometres on the ground
        assert mine[name][1] == unit and mine[name][0] == pytest.approx(value, rel=1e-13, abs=1e-13)
    assert datum.projected_crs_on_working_datum("EPSG:4269").to_epsg() == 4326


def test_pyproj_applies_no_datum_shift_from_the_working_datum_crs():
    crs = datum.projected_crs_on_working_datum("EPSG:3365")
    lon, lat = datum.to_lonlat(X, Y, "EPSG:3365")
    transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    plon, plat = transformer.transform(X, Y)
    east, north = _metres(plon - lon, plat - lat)
    assert np.abs(east).max() < 0.001 and np.abs(north).max() < 0.001  # better than 1 mm
    assert "helmert" not in transformer.definition
    # ... and into the Web Mercator of the imagery tiles
    mx, my = Transformer.from_crs(crs, "EPSG:3857", always_xy=True).transform(X, Y)
    ex, ey = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True).transform(lon, lat)
    assert np.abs(mx - ex).max() < 0.001 and np.abs(my - ey).max() < 0.001


def test_rasterio_applies_no_datum_shift_from_the_working_datum_crs():
    # rasterio carries its own PROJ inside GDAL: the claim must hold there too
    crs = rasterio.crs.CRS.from_wkt(datum.projected_crs_on_working_datum("EPSG:3365").to_wkt())
    lon, lat = datum.to_lonlat(X, Y, "EPSG:3365")
    rlon, rlat = rasterio.warp.transform(crs, "EPSG:4326", X.tolist(), Y.tolist())
    east, north = _metres(np.array(rlon) - lon, np.array(rlat) - lat)
    assert np.abs(east).max() < 0.001 and np.abs(north).max() < 0.001  # better than 1 mm
    mx, my = rasterio.warp.transform(crs, "EPSG:3857", X.tolist(), Y.tolist())
    ex, ey = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True).transform(lon, lat)
    assert np.abs(np.array(mx) - ex).max() < 0.001 and np.abs(np.array(my) - ey).max() < 0.001


# ------------------------------------------------------ the WGS84 offset


def test_metres_to_degrees_matches_the_geodesic():
    geod = Geod(ellps="GRS80")
    dlon, dlat = datum.metres_to_degrees(1.0, 1.0, 39.92)
    east_lon, east_lat, _ = geod.fwd(LON, 39.92, 90.0, 1.0)
    north_lon, north_lat, _ = geod.fwd(LON, 39.92, 0.0, 1.0)
    assert dlon == pytest.approx(east_lon - LON, rel=1e-6)
    assert dlat == pytest.approx(north_lat - 39.92, rel=1e-6)
    assert isinstance(dlon, float)
    # arrays broadcast; a degree of longitude shrinks toward the pole
    a, b = datum.metres_to_degrees(1.0, 1.0, np.array([0.0, 39.92, 60.0]))
    assert a.shape == b.shape == (3,) and a[0] < a[1] < a[2] and a[1] == dlon


def test_wgs84_to_working_sign_and_size_at_media():
    # (0.40, -1.02): a WGS84 position moves 0.40 m EAST and 1.02 m SOUTH to
    # sit where the NAD83 data (LiDAR, imagery) has it
    lat0 = 39.92
    lon, lat = datum.wgs84_to_working(LON, lat0, shift_m=SHIFT)
    assert lon > LON and lat < lat0
    assert lon - LON == pytest.approx(4.6787e-06, rel=1e-3)
    assert lat - lat0 == pytest.approx(-9.1865e-06, rel=1e-3)
    # measured on the ground two independent ways: the geodesic...
    azimuth, _, distance = Geod(ellps="GRS80").inv(LON, lat0, lon, lat)
    assert distance == pytest.approx(math.hypot(0.40, 1.02), abs=0.001)  # 1.0956 m
    assert azimuth == pytest.approx(math.degrees(math.atan2(0.40, -1.02)), abs=0.05)  # 158.6 deg: south-south-east
    # ... and the pipeline's own local east/north metres
    east, north = _local(LON, lat0, lon, lat)
    assert east == pytest.approx(0.40, abs=0.001) and north == pytest.approx(-1.02, abs=0.001)


def _local(lon0, lat0, lon, lat):
    """Local east/north metres around (lon0, lat0), as projection.LocalFrame gives them."""
    frame = LocalFrame([lon0 - 0.01, lat0 - 0.01, lon0 + 0.01, lat0 + 0.01], origin=(lon0, lat0))
    return frame.to_local(lon, lat)


def test_offset_comes_from_shift_m_then_the_config_then_nothing():
    cfg = {"wgs84_to_nad83_m": [0.40, -1.02]}
    explicit = datum.wgs84_to_working(LON, LAT, shift_m=SHIFT)
    assert datum.wgs84_to_working(LON, LAT, cfg) == explicit
    assert datum.wgs84_to_working(LON, LAT, cfg=cfg) == explicit
    # shift_m wins over the config
    assert datum.wgs84_to_working(LON, LAT, cfg, shift_m=(0.0, 0.0)) == (LON, LAT)
    # configs without the key (every Philadelphia area): untouched, bit for bit
    assert datum.wgs84_to_working(LON, LAT) == (LON, LAT)
    assert datum.wgs84_to_working(LON, LAT, {"name": "oldcity"}) == (LON, LAT)
    assert datum.working_to_wgs84(LON, LAT, {}) == (LON, LAT)


def test_working_to_wgs84_inverts():
    rng = np.random.default_rng(1)
    lon = LON + rng.uniform(-0.02, 0.02, 200)
    lat = LAT + rng.uniform(-0.02, 0.02, 200)
    wlon, wlat = datum.wgs84_to_working(lon, lat, shift_m=SHIFT)
    assert (wlon > lon).all() and (wlat < lat).all()
    blon, blat = datum.working_to_wgs84(wlon, wlat, shift_m=SHIFT)
    assert np.abs(blon - lon).max() < 1e-12 and np.abs(blat - lat).max() < 1e-12
    # the same east/north metres everywhere in the area
    east, north = _local(LON, LAT, wlon, wlat)
    east0, north0 = _local(LON, LAT, lon, lat)
    assert np.abs((east - east0) - 0.40).max() < 0.001 and np.abs((north - north0) + 1.02).max() < 0.001


def test_shift_geometry():
    shell = [(LON, LAT), (LON + 0.001, LAT), (LON + 0.001, LAT + 0.001), (LON, LAT + 0.001), (LON, LAT)]
    hole = [(LON + 0.0002, LAT + 0.0002), (LON + 0.0004, LAT + 0.0002), (LON + 0.0004, LAT + 0.0004),
            (LON + 0.0002, LAT + 0.0002)]
    poly = Polygon(shell, [hole])
    moved = datum.shift_geometry(poly, SHIFT)
    assert moved.geom_type == "Polygon" and len(moved.interiors) == 1
    for (a, b), (c, d) in zip(list(poly.exterior.coords) + list(poly.interiors[0].coords),
                              list(moved.exterior.coords) + list(moved.interiors[0].coords)):
        assert (c, d) == datum.wgs84_to_working(a, b, shift_m=SHIFT)
    # shape and size survive (a translation of a metre): area to 1e-9 relative
    assert moved.area == pytest.approx(poly.area, rel=1e-9)
    # the negated offset takes it back
    back = datum.shift_geometry(moved, (-SHIFT[0], -SHIFT[1]))
    assert np.abs(np.array(back.exterior.coords) - np.array(poly.exterior.coords)).max() < 1e-12
    # other geometry types, 3-D input (z dropped), empties and a zero offset
    multi = datum.shift_geometry(MultiPolygon([poly, Polygon([(c[0] + 0.01, c[1]) for c in shell])]), SHIFT)
    assert multi.geom_type == "MultiPolygon" and len(multi.geoms) == 2
    point = datum.shift_geometry(Point(LON, LAT, 30.0), SHIFT)
    assert not point.has_z and (point.x, point.y) == datum.wgs84_to_working(LON, LAT, shift_m=SHIFT)
    assert datum.shift_geometry(Polygon(), SHIFT).is_empty
    assert datum.shift_geometry(poly, (0.0, 0.0)).equals_exact(poly, 0.0)
    # cfg.get("wgs84_to_nad83_m") on a config without the key
    assert datum.shift_geometry(poly, None).equals_exact(poly, 0.0)
    assert datum.shift_geometry(poly, [0.40, -1.02]).equals_exact(moved, 0.0)  # a list straight from JSON


# ------------------------------------------------------------ GeoJSON


def test_unproject_geometry_every_type():
    ring = [[float(x), float(y)] for x, y in zip(X, Y)] + [[float(X[0]), float(Y[0])]]
    lon, lat = datum.to_lonlat(X, Y, "EPSG:6565")
    expect = [[round(float(a), 8), round(float(b), 8)] for a, b in zip(lon, lat)]
    expect_ring = expect + [expect[0]]

    assert datum.unproject_geometry({"type": "Point", "coordinates": ring[1]}, "EPSG:6565") == {
        "type": "Point", "coordinates": expect[1]}
    assert datum.unproject_geometry({"type": "LineString", "coordinates": ring[:3]}, 6565) == {
        "type": "LineString", "coordinates": expect[:3]}
    assert datum.unproject_geometry({"type": "MultiPoint", "coordinates": ring[:2]}, 6565)["coordinates"] == expect[:2]
    assert datum.unproject_geometry({"type": "MultiLineString", "coordinates": [ring[:2], ring[2:4]]}, 6565)[
        "coordinates"] == [expect[:2], expect[2:4]]
    poly = datum.unproject_geometry({"type": "Polygon", "coordinates": [ring, ring[::-1]]}, 6565)
    assert poly == {"type": "Polygon", "coordinates": [expect_ring, expect_ring[::-1]]}
    multi = datum.unproject_geometry({"type": "MultiPolygon", "coordinates": [[ring], [ring, ring[::-1]]]}, 6565)
    assert multi == {"type": "MultiPolygon", "coordinates": [[expect_ring], [expect_ring, expect_ring[::-1]]]}
    coll = datum.unproject_geometry({"type": "GeometryCollection", "geometries": [
        {"type": "Point", "coordinates": ring[0]}, {"type": "LineString", "coordinates": ring[:2]}]}, 6565)
    assert coll == {"type": "GeometryCollection", "geometries": [
        {"type": "Point", "coordinates": expect[0]}, {"type": "LineString", "coordinates": expect[:2]}]}


def test_unproject_geometry_rounds_keeps_z_and_drops_stale_members():
    g = datum.unproject_geometry({"type": "Point", "coordinates": [2629902.0, 222416.0, 301.5],
                                  "bbox": [2629902.0, 222416.0, 2629902.0, 222416.0],
                                  "crs": {"type": "name", "properties": {"name": "EPSG:6565"}}}, "EPSG:6565")
    assert g == {"type": "Point", "coordinates": [-75.39171102, 39.91964155, 301.5]}
    assert datum.DECIMALS == 8
    # within half a unit of the last decimal of the exact value: about half a millimetre
    lon, lat = datum.to_lonlat(2629902.0, 222416.0, "EPSG:6565")
    assert abs(g["coordinates"][0] - lon) <= 0.5e-8 and abs(g["coordinates"][1] - lat) <= 0.5e-8
    # every number is a plain float that JSON writes with at most 8 decimals
    ring = datum.unproject_geometry({"type": "LineString", "coordinates": [[x, y] for x, y in zip(X, Y)]}, 6565)
    for position in ring["coordinates"]:
        assert all(type(v) is float and len(repr(v).split(".")[1]) <= 8 for v in position)


def test_unproject_geometry_edge_cases():
    assert datum.unproject_geometry(None, 6565) is None  # a feature without geometry
    for kind in ("Polygon", "Point"):  # empty geometries stay empty
        assert datum.unproject_geometry({"type": kind, "coordinates": []}, 6565) == {"type": kind, "coordinates": []}
    with pytest.raises(ValueError):
        datum.unproject_geometry({"type": "Circle", "coordinates": [0, 0]}, 6565)
