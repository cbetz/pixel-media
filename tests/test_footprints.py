"""Building footprints (pixelmedia.footprints, scripts/01 and 01b): the
Microsoft release-file helpers, the merge rule, the splitter, the ids and
the two scripts end to end.

Everything is synthetic: boxes in local metres, a few metres across, laid
out like the cases the real data has (a block face cut into shops, a row of
which OSM draws one end, twins with ground behind them, a building two base
polygons share). No network: the one download is faked."""

import gzip
import hashlib
import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import shapely
from shapely import affinity
from shapely.geometry import MultiPolygon, Polygon, box, shape

from pixelmedia import datum, footprints, sources
from pixelmedia.footprints import Cutter, Footprint
from pixelmedia.projection import REPO_ROOT, LocalFrame

ORIGIN = (-75.3889, 39.9180)  # State Street
FRAME = LocalFrame([-75.40, 39.91, -75.38, 39.93], ORIGIN)
SHIFT = [0.40, -1.02]


def _script(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), REPO_ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def same(a, b, tol=1e-6):
    """Do two geometries cover the same ground?"""
    return a.symmetric_difference(b).area < tol


def tiles(units, base):
    """Units cover `base` exactly once: no gap, no overlap, nothing outside."""
    polygons = [u[0] if isinstance(u, tuple) else u for u in units]
    assert all(p.geom_type == "Polygon" and p.is_valid for p in polygons)
    assert abs(sum(p.area for p in polygons) - base.area) < 1e-6
    assert same(shapely.union_all(polygons), base)
    assert footprints.worst_overlap(polygons) < 1e-9
    return True


def lonlat(geom, wgs84=False):
    """A local-metre polygon as a GeoJSON geometry: in the working frame, or
    (wgs84=True) where a true-WGS84 source would publish it."""
    out = footprints.lonlat_geometry(geom, FRAME)
    if wgs84:
        out = datum.shift_geometry(out, [-SHIFT[0], -SHIFT[1]])
    return shapely.geometry.mapping(out)


# ---------------------------------------------------------------- Microsoft release files


def test_quadkey_follows_the_bing_tile_system():
    assert footprints.quadkey(3, 5, 3) == "213"  # the example in Microsoft's documentation
    assert footprints.quadkey(0, 0, 1) == "0" and footprints.quadkey(1, 1, 1) == "3"
    # The two tiles that hold Media; the leading zero is part of the key
    assert footprints.quadkey(148, 193, 9) == "032010102"
    assert footprints.quadkey(148, 194, 9) == "032010120"
    with pytest.raises(ValueError):
        footprints.quadkey(512, 0, 9)


def test_quadkeys_are_computed_from_the_extent():
    # The tile edge runs at latitude 39.9097, through Media's fetch extent
    extent = box(-75.4036, 39.9093, -75.3740, 39.9323)
    assert footprints.quadkeys_for(extent) == ["032010102", "032010120"]
    north = box(-75.40, 39.9110, -75.38, 39.93)
    assert footprints.quadkeys_for(north) == ["032010102"]
    # ... but a building filed under the next tile can reach in: the margin fetches that tile too
    assert footprints.quadkeys_for(north, margin_deg=0.003) == ["032010102", "032010120"]
    # A shape that misses a tile inside its bounding box does not ask for it:
    # an L over the tile to the east (x 149) in the north and the tile to the
    # south (y 194) in the west, but not the tile that is both
    ell = box(-75.40, 39.915, -75.20, 39.93).union(box(-75.40, 39.90, -75.38, 39.93))
    assert footprints.quadkeys_for(box(*ell.bounds)) == ["032010102", "032010103", "032010120", "032010121"]
    assert footprints.quadkeys_for(ell) == ["032010102", "032010103", "032010120"]


INDEX = """Location,QuadKey,Url,Size,UploadDate
NorthAmerica,032010102,https://bfppub.z5.web.core.windows.net/2026-11-12/x/RegionName=NorthAmerica/quadkey=032010102/part-9.csv.gz,4.3KB,2026-11-12
UnitedStates,032010120,https://bfppub.z5.web.core.windows.net/2026-11-12/x/RegionName=UnitedStates/quadkey=032010120/part-2.csv.gz,33.8MB,2026-11-12
UnitedStates,032010102,https://bfppub.z5.web.core.windows.net/2026-11-12/x/RegionName=UnitedStates/quadkey=032010102/part-1.csv.gz,47.3MB,2026-11-12
UnitedStates,032010103,https://bfppub.z5.web.core.windows.net/2026-11-12/x/RegionName=UnitedStates/quadkey=032010103/part-3.csv.gz,72.2MB,2026-11-12
"""


def test_index_rows_are_picked_by_location_and_quadkey():
    rows = footprints.index_rows(INDEX, ["032010102", "032010120", "032010999"], "UnitedStates")
    assert [r["quadkey"] for r in rows] == ["032010102", "032010120"]  # sorted; the absent key is just absent
    assert rows[0]["url"].endswith("RegionName=UnitedStates/quadkey=032010102/part-1.csv.gz")
    assert rows[0]["size"] == "47.3MB" and rows[0]["upload_date"] == "2026-11-12"
    # The same quadkey under another location is another file
    (other,) = footprints.index_rows(INDEX, ["032010102"], "NorthAmerica")
    assert "RegionName=NorthAmerica" in other["url"]


@pytest.mark.parametrize("url", [
    "http://bfppub.z5.web.core.windows.net/a.csv.gz",  # not https
    "https://example.test/a.csv.gz",  # another host
    "https://bfppub.z5.web.core.windows.net.example.test/a.csv.gz",
    "",
])
def test_index_rows_refuse_urls_that_are_not_microsofts(url):
    text = f"Location,QuadKey,Url,Size,UploadDate\nUnitedStates,032010102,{url},1KB,2026-11-12\n"
    with pytest.raises(ValueError, match="unexpected URL"):
        footprints.index_rows(text, ["032010102"], "UnitedStates")


def test_index_rows_refuse_a_quadkey_listed_twice():
    line = "UnitedStates,032010102,https://bfppub.z5.web.core.windows.net/a.csv.gz,1KB,2026-11-12\n"
    with pytest.raises(ValueError, match="twice"):
        footprints.index_rows("Location,QuadKey,Url,Size,UploadDate\n" + line + line, ["032010102"], "UnitedStates")


def _line(lon, lat, size=0.0001, spacing=" ", height="5.5"):
    """A line as Microsoft writes them (their spacing is not json.dumps')."""
    ring = [[lon, lat], [lon + size, lat], [lon + size, lat + size], [lon, lat + size], [lon, lat]]
    coords = "[[" + ", ".join(f"[{x}, {y}]" for x, y in ring) + "]]"
    return ('{"type": "Feature", "properties": {' + spacing + f'"height": {height}, "confidence": null}},'
            f'"geometry": {{"type": "Polygon","coordinates": {coords}}}}}')


def test_lines_intersecting_returns_the_published_text_untouched():
    region = box(-75.40, 39.91, -75.38, 39.93)
    inside = _line(-75.39, 39.92)
    straddling = _line(-75.38005, 39.92)  # half in, half out
    outside = _line(-75.30, 39.92)
    # A bow-tie: invalid as a polygon, but it is on the region and must not be lost or crash the filter
    bowtie = ('{"type":"Feature","properties":{},"geometry":{"type":"Polygon","coordinates":'
              "[[[-75.39,39.92],[-75.389,39.921],[-75.389,39.92],[-75.39,39.921],[-75.39,39.92]]]}}")
    lines = [inside + "\n", "\n", outside + "\r\n", "this is not json\n", straddling + "\n", bowtie]
    kept, stats = footprints.lines_intersecting(lines, region, chunk=2)  # several chunks
    assert kept == [inside, straddling, bowtie]
    assert stats == {"lines": 5, "unreadable": 1}


# ---------------------------------------------------------------- loading the sources


def test_microsoft_id_is_a_hash_of_the_coordinates_as_published():
    a = {"type": "Polygon", "coordinates": [[[-75.39, 39.92], [-75.389, 39.92], [-75.389, 39.921], [-75.39, 39.92]]]}
    b = json.loads(json.dumps(a))
    b["coordinates"][0][1][0] = -75.3890000001
    assert footprints.microsoft_id(a) == footprints.microsoft_id(json.loads(json.dumps(a)))
    assert footprints.microsoft_id(a) != footprints.microsoft_id(b)
    assert len(footprints.microsoft_id(a)) == 12 and int(footprints.microsoft_id(a), 16) >= 0
    assert footprints.microsoft_id(a) == hashlib.sha1(
        b"[[[-75.39,39.92],[-75.389,39.92],[-75.389,39.921],[-75.39,39.92]]]").hexdigest()[:12]


def test_microsoft_is_shifted_into_the_working_frame_and_dvrpc_is_not():
    square = box(10, 20, 20, 30)
    published = lonlat(square)  # the same numbers, read once as WGS84 and once as working-frame
    ms = {"features": [{"type": "Feature", "geometry": published, "properties": {"height": 6.257, "confidence": None}},
                       {"type": "Feature", "geometry": lonlat(box(40, 0, 50, 10)), "properties": {"height": None}},
                       {"type": "Feature", "geometry": lonlat(box(60, 0, 70, 10)), "properties": {"height": -1.0}}]}
    a, b, c = footprints.microsoft_footprints(ms, FRAME, SHIFT)
    assert a.source == "microsoft" and a.src_id == footprints.microsoft_id(published) and a.part == 0
    # 0.40 m east and 1.02 m south of where the unshifted numbers put it
    assert np.allclose(a.geom.bounds, (10.40, 18.98, 20.40, 28.98), atol=1e-3)
    assert a.height_m == 6.26 and b.height_m is None and c.height_m is None
    (unshifted,) = footprints.microsoft_footprints({"features": ms["features"][:1]}, FRAME, None)
    assert np.allclose(unshifted.geom.bounds, square.bounds, atol=1e-6)

    dv = {"features": [{"type": "Feature", "id": 7, "geometry": published,
                        "properties": {"objectid": 148806, "class": "Building", "height_estimate": 23,
                                       "height_std": 2.7}}]}
    (d,) = footprints.dvrpc_footprints(dv, FRAME)
    assert (d.source, d.src_id) == ("dvrpc", "148806")
    assert np.allclose(d.geom.bounds, square.bounds, atol=1e-6)
    assert d.height_m == 7.01  # 23 feet


def test_a_polygon_published_twice_is_loaded_once_and_broken_outlines_are_repaired():
    square = lonlat(box(0, 0, 10, 10))
    bowtie = {"type": "Polygon", "coordinates": [[list(FRAME.to_wgs84(x, y)) for x, y in
                                                  [(20, 0), (30, 10), (30, 0), (20, 10), (20, 0)]]]}
    loaded = footprints.microsoft_footprints({"features": [
        {"type": "Feature", "geometry": square, "properties": {}},
        {"type": "Feature", "geometry": square, "properties": {}},
        {"type": "Feature", "geometry": bowtie, "properties": {}},
        {"type": "Feature", "geometry": None, "properties": {}},
    ]}, FRAME)
    assert len(loaded) == 3  # the square once, the bow-tie as its two triangles
    assert [f.part for f in loaded] == [0, 1, 2] and loaded[1].src_id == loaded[2].src_id
    assert all(f.geom.is_valid and f.geom.geom_type == "Polygon" for f in loaded)


def _way(way_id, geom, **tags):
    ring = shapely.geometry.mapping(datum.shift_geometry(footprints.lonlat_geometry(geom, FRAME),
                                                         [-SHIFT[0], -SHIFT[1]]))["coordinates"][0]
    return {"type": "way", "id": way_id, "tags": {"building": "yes", **tags},
            "geometry": [{"lon": x, "lat": y} for x, y in ring]}


def test_osm_cutters_are_shifted_and_relations_keep_their_holes():
    outer, well = box(0, 0, 40, 20), box(10, 5, 22, 15)
    members = []
    for role, geom in (("outer", outer), ("inner", well)):
        members.append({"type": "way", "ref": 1, "role": role, "geometry": _way(0, geom)["geometry"]})
    body = {"elements": [
        _way(22, box(50, 0, 60, 10), name="Shop"),
        {"type": "relation", "id": 2816554, "tags": {"type": "multipolygon", "building": "yes",
                                                     "name": "Courthouse"}, "members": members},
        {"type": "way", "id": 23, "tags": {"highway": "service"}, "geometry": _way(0, box(0, 0, 5, 5))["geometry"]},
    ]}
    cutters = footprints.osm_cutters(body, FRAME, SHIFT)
    assert [c.key for c in cutters] == ["way/22", "relation/2816554"]  # no building tag, no cutter
    assert same(cutters[0].geom, box(50, 0, 60, 10), 1e-3) and cutters[0].tags["name"] == "Shop"
    assert same(cutters[1].geom, outer.difference(well), 1e-3)
    # Unshifted, OSM would sit 0.40 m west and 1.02 m north of the working frame
    (raw, *_) = footprints.osm_cutters(body, FRAME, None)
    assert np.allclose(raw.geom.bounds, (49.6, 1.02, 59.6, 11.02), atol=1e-3)


def test_relations_fetched_without_members_are_named_in_a_warning():
    body = {"elements": [{"type": "relation", "id": 9, "tags": {"type": "multipolygon", "building": "yes"},
                          "bounds": {}}]}
    with pytest.warns(UserWarning, match="out geom"):
        assert footprints.osm_cutters(body, FRAME) == []


# ---------------------------------------------------------------- the merge rule


def fp(geom, source="microsoft", src_id="a", **kw):
    return Footprint(geom, source, src_id, **kw)


def test_fill_in_adds_only_what_the_base_lacks():
    base = [fp(box(0, 0, 20, 20), src_id="base")]
    lacking = fp(box(100, 0, 110, 10), "dvrpc", "1")  # nothing there in the base
    touching = fp(box(19, 30, 29, 40).union(box(19, 19, 29, 31)), "dvrpc", "2")  # laps 1 m2 over the base
    same_building = fp(box(-1, -1, 21, 21), "dvrpc", "3")  # the base's building, drawn a metre larger
    shifted = fp(box(6, 20.5, 16, 26), "dvrpc", "4")  # no overlap at all: a shed behind it
    added, stats = footprints.fill_in(base, [lacking, touching, same_building, shifted])
    by_id = {f.src_id: f for f in added}
    assert sorted(by_id) == ["1", "2", "4"]
    assert by_id["1"].geom.equals(lacking.geom)
    assert abs(by_id["2"].geom.area - (touching.geom.area - 1.0)) < 1e-9  # minus the overlap
    assert all(not f.geom.intersects(base[0].geom) or f.geom.intersection(base[0].geom).area < 1e-9 for f in added)
    # The rim of a building the base already has is not a building
    assert stats["whole"] == 3 and stats["covered"] == 1 and stats["pieces"] == 0


def test_fill_in_adds_the_solid_part_of_a_building_the_base_drew_half_of():
    # A parking deck 60 x 40 m; the base has its west third and a notch more
    deck = fp(box(0, 0, 60, 40), "dvrpc", "169513", height_m=9.0)
    base = [fp(box(-1, -1, 20, 41).union(box(20, 30, 35, 41)), src_id="base")]
    added, stats = footprints.fill_in(base, [deck])
    (piece,) = added
    assert (piece.source, piece.src_id, piece.height_m) == ("dvrpc", "169513", 9.0)
    assert same(piece.geom, box(20, 0, 60, 40).difference(box(20, 30, 35, 41)))
    assert piece.geom.intersection(base[0].geom).area < 1e-9
    assert (stats["pieces"], stats["pieces_from"], stats["whole"]) == (1, 1, 0)
    # Too small or too narrow to be a building: left out
    small, _ = footprints.fill_in([fp(box(0, 0, 20, 20))], [fp(box(0, 0, 29, 20), "dvrpc", "5")])  # 9 x 20 = 180 m2
    assert len(small) == 1
    small, _ = footprints.fill_in([fp(box(0, 0, 20, 20))], [fp(box(0, 0, 24.5, 20), "dvrpc", "5")])  # 90 m2
    assert small == []
    narrow, _ = footprints.fill_in([fp(box(0, 0, 20, 60))], [fp(box(0, 0, 23.5, 60), "dvrpc", "6")])  # 3.5 x 60 m
    assert narrow == []
    off, _ = footprints.fill_in(base, [deck], piece_min_m2=None)
    assert off == []


def test_fill_in_threshold_sits_between_missing_and_drawn_differently():
    base = [fp(box(0, 0, 10, 10))]
    for covered, expect in ((0.1, 1), (0.19, 1), (0.21, 0), (0.6, 0)):
        candidate = fp(box(10 - 10 * covered, 0, 20 - 10 * covered, 10), "dvrpc", "1")
        added, _ = footprints.fill_in(base, [candidate])
        assert len(added) == expect, covered


def test_remove_overlaps_lets_the_larger_polygon_keep_its_outline():
    big, neighbour = fp(box(0, 0, 20, 20), src_id="big"), fp(box(19, 0, 30, 10), src_id="neighbour")
    twice = fp(box(2, 2, 12, 8), src_id="twice")  # a second drawing inside the big one
    kept, dropped = footprints.remove_overlaps([neighbour, twice, big])
    assert [f.src_id for f in kept] == ["neighbour", "big"] and [f.src_id for f in dropped] == ["twice"]
    assert kept[1].geom.equals(big.geom)
    assert same(kept[0].geom, box(20, 0, 30, 10))
    assert footprints.worst_overlap([f.geom for f in kept]) < 1e-12
    # Polygons that only share a wall are left exactly as they are
    a, b = fp(box(0, 0, 10, 10), src_id="a"), fp(box(10, 0, 20, 10), src_id="b")
    kept, _ = footprints.remove_overlaps([a, b])
    assert kept[0] is a and kept[1] is b


def test_pieces_of_one_source_polygon_are_numbered_largest_first():
    # A polygon cut in two by a larger one across its middle
    bar = fp(box(0, 4, 40, 6).union(box(0, 0, 4, 10)), src_id="bar")
    wall = fp(box(15, -20, 25, 30), src_id="wall")
    kept, _ = footprints.remove_overlaps([bar, wall])
    parts = [f for f in kept if f.src_id == "bar"]
    assert sorted(f.part for f in parts) == [1, 2]
    assert max(parts, key=lambda f: f.geom.area).part == 1
    assert len({f.key for f in kept}) == len(kept)
    assert [f.part for f in kept if f.src_id == "wall"] == [0]


# ---------------------------------------------------------------- the splitter

BLOCK = box(0, 0, 30, 12)
# Three shops drawn a metre inside the block's outline, sharing walls at x = 10 and 20
SHOPS = [box(1, 1, 10, 11), box(10, 1, 20, 11), box(20, 1, 29, 11)]


def test_a_block_of_three_units_is_cut_along_the_shared_walls():
    units = footprints.split_polygon(BLOCK, SHOPS)
    assert [index for _, index in units] == [0, 1, 2]
    # The walls are OSM's (x = 10, x = 20), continued across the metre to
    # the block's outline; the outline is the block's own
    for (unit, _), expect in zip(units, [box(0, 0, 10, 12), box(10, 0, 20, 12), box(20, 0, 30, 12)]):
        assert same(unit, expect)
    assert tiles(units, BLOCK)
    assert same(shapely.union_all([u.exterior for u, _ in units]).intersection(BLOCK.exterior), BLOCK.exterior)


def test_cutters_larger_than_the_block_change_nothing_about_its_outline():
    # OSM draws the shops 2 m deeper than the block, front and back
    deep = [box(0, -2, 10, 14), box(10, -2, 20, 14), box(20, -2, 30, 14)]
    units = footprints.split_polygon(BLOCK, deep)
    assert [same(u, e) for (u, _), e in zip(units, [box(0, 0, 10, 12), box(10, 0, 20, 12), box(20, 0, 30, 12)])] \
        == [True] * 3
    assert tiles(units, BLOCK)


def test_where_osm_draws_only_one_end_the_rest_stays_one_unit():
    row = box(0, 0, 60, 12)
    units = footprints.split_polygon(row, [box(40, 1, 50, 11), box(50, 1, 59, 11)])
    assert [index for _, index in units] == [0, 1, None]
    assert same(units[0][0], box(40, 0, 50, 12)) and same(units[1][0], box(50, 0, 60, 12))
    assert same(units[2][0], box(0, 0, 40, 12))  # the six unmapped lots, in one piece
    assert tiles(units, row)


def test_one_building_or_none_never_cuts():
    assert footprints.split_polygon(BLOCK, []) == [(BLOCK, None)]
    assert footprints.split_polygon(BLOCK, [])[0][0] is BLOCK
    assert footprints.split_polygon(BLOCK, [SHOPS[0]]) == [(BLOCK, None)]  # one shop of a block: not cut
    assert footprints.split_polygon(BLOCK, [box(-5, -5, 35, 17)]) == [(BLOCK, None)]  # one outline over all
    # The same building drawn twice is still one building
    assert footprints.split_polygon(BLOCK, [SHOPS[0], SHOPS[0]]) == [(BLOCK, None)]


def test_a_neighbour_lapping_over_the_edge_never_cuts():
    house = box(0, 0, 10, 12)
    own = box(0.5, 0.5, 9.5, 11.5)
    # The house next door, drawn 1.5 m too far west: 18 m2 on this polygon
    next_door = box(8.5, 0, 20, 12)
    assert footprints.split_polygon(house, [own, next_door]) == [(house, None)]
    # Even a larger lap is neither most of that building nor a quarter of this one
    assert footprints.split_polygon(house, [own, box(7.8, 0, 20, 12)]) == [(house, None)]
    # A shed drawn inside the outline is a second building, if it is big enough to be one
    assert footprints.split_polygon(house, [box(0, 0, 10, 8), box(0, 8, 4, 12)]) == [(house, None)]  # 16 m2
    assert len(footprints.split_polygon(house, [box(0, 0, 10, 7), box(0, 7, 5, 12)])) == 2  # 25 m2


def test_a_building_over_two_base_polygons_divides_each():
    # Microsoft parts the row at x = 20 (with half a metre between its two
    # polygons); OSM draws three buildings, the middle one across that line
    west, east = box(0, 0, 20, 10), box(20.5, 0, 40, 10)
    y, x, z = box(0, 0, 12, 10), box(12, 0, 29, 10), box(29, 0, 40, 10)
    cutters = [Cutter("way/1", y, {"building": "yes"}), Cutter("way/2", x, {"building": "yes", "name": "X"}),
               Cutter("way/3", z, {"building": "yes"})]
    out, stats = footprints.split_footprints([fp(west, src_id="west"), fp(east, src_id="east")], cutters)
    assert [(f.src_id, f.unit) for f in out] == [("west", "way/1"), ("west", "way/2"), ("east", "way/2"),
                                                 ("east", "way/3")]
    assert [same(f.geom, e) for f, e in zip(out, [box(0, 0, 12, 10), box(12, 0, 20, 10), box(20.5, 0, 29, 10),
                                                  box(29, 0, 40, 10)])] == [True] * 4
    assert tiles([f.geom for f in out[:2]], west) and tiles([f.geom for f in out[2:]], east)
    assert footprints.worst_overlap([f.geom for f in out]) < 1e-12
    assert out[1].cutter is cutters[1] and out[2].cutter is cutters[1]  # both halves know their building
    assert len({f.key for f in out}) == 4
    assert (stats["split"], stats["units"], stats["cutter_units"], stats["rest_units"]) == (2, 4, 4, 0)
    # With only the straddling building drawn, neither polygon has two buildings on it
    out, stats = footprints.split_footprints([fp(west, src_id="west"), fp(east, src_id="east")], cutters[1:2])
    assert [f.unit for f in out] == ["", ""] and stats["split"] == 0


def test_cutters_that_do_not_share_a_wall_are_parted_in_the_gap():
    lot = box(0, 0, 20, 12)
    units = footprints.split_polygon(lot, [box(1, 1, 9.8, 11), box(10.2, 1, 19, 11)])
    assert len(units) == 2 and tiles(units, lot)
    wall = units[0][0].intersection(units[1][0])
    assert wall.length == pytest.approx(12.0) and 9.8 - 1e-9 <= wall.bounds[0] <= wall.bounds[2] <= 10.2 + 1e-9


def test_overlapping_cutters_do_not_make_overlapping_units():
    lot = box(0, 0, 20, 12)
    units = footprints.split_polygon(lot, [box(0, 0, 10.4, 12), box(9.6, 0, 20, 12)])
    assert len(units) == 2 and tiles(units, lot)


def test_ground_behind_twins_is_divided_where_the_party_wall_would_run():
    # Microsoft's outline reaches 6 m behind the two houses OSM draws
    lot = box(0, 0, 12, 16)
    units = footprints.split_polygon(lot, [box(0, 6, 6, 16), box(6, 6, 12, 16)])
    assert [same(u, e) for (u, _), e in zip(units, [box(0, 0, 6, 16), box(6, 0, 12, 16)])] == [True, True]
    # ... also when one house is deeper than the other: the wall between
    # them is continued, not the back wall of the deeper one
    for left, right in ((box(0, 4, 6, 16), box(6, 7, 12, 16)), (box(0, 3, 6, 16), box(6, 8, 12, 16)),
                        (box(0, 8, 6, 16), box(6, 3, 12, 16))):
        units = footprints.split_polygon(lot, [left, right])
        assert [same(u, e) for (u, _), e in zip(units, [box(0, 0, 6, 16), box(6, 0, 12, 16)])] == [True, True]
        assert tiles(units, lot)


def test_ground_the_size_of_a_building_is_a_unit_of_its_own():
    # 8 m behind the houses: 96 m2, wider than a rowhouse, so not theirs
    lot = box(0, 0, 12, 18)
    units = footprints.split_polygon(lot, [box(0, 8, 6, 18), box(6, 8, 12, 18)])
    assert [index for _, index in units] == [0, 1, None]
    assert same(units[2][0], box(0, 0, 12, 8)) and tiles(units, lot)
    # A long strip is still a strip: 3.5 x 40 m behind eight shops belongs to the shops
    row = box(0, -3.5, 40, 10)
    shops = [box(5 * k, 0, 5 * k + 5, 10) for k in range(8)]
    units = footprints.split_polygon(row, shops)
    assert [index for _, index in units] == list(range(8))
    assert all(same(u, box(5 * k, -3.5, 5 * k + 5, 10)) for k, (u, _) in enumerate(units))


def test_courtyards_and_light_wells():
    # The base polygon has a courtyard: no unit may fill it
    ring = box(0, 0, 30, 30).difference(box(10, 10, 20, 20))
    units = footprints.split_polygon(ring, [box(0, 0, 30, 10), box(0, 10, 10, 30), box(10, 20, 30, 30),
                                            box(20, 10, 30, 20)])
    assert len(units) == 4 and tiles(units, ring)
    assert all(not u.intersects(box(11, 11, 19, 19)) for u, _ in units)
    # OSM draws a light well the base polygon lacks (the courthouse has four):
    # it becomes a unit with no building, and the building around it gets the hole
    hall = box(0, 0, 40, 30)
    well = box(10, 5, 22, 15)
    units = footprints.split_polygon(hall, [box(0, 0, 40, 20).difference(well), box(0, 20, 40, 30)])
    assert [index for _, index in units] == [0, 1, None]
    assert same(units[0][0], box(0, 0, 40, 20).difference(well)) and len(units[0][0].interiors) == 1
    assert same(units[2][0], well) and tiles(units, hall)


def test_a_cutter_in_several_parts_gives_a_unit_for_each():
    lot = box(0, 0, 30, 10)
    wings = MultiPolygon([box(0, 0, 10, 10), box(20, 0, 30, 10)])  # one relation, two outer rings
    units = footprints.split_polygon(lot, [wings, box(10, 0, 20, 10)])
    assert [index for _, index in units] == [0, 0, 1] and tiles(units, lot)
    out, _ = footprints.split_footprints([fp(lot)], [Cutter("relation/5", wings, {}),
                                                     Cutter("way/6", box(10, 0, 20, 10), {})])
    assert sorted(f.unit for f in out) == ["relation/5", "relation/5#2", "way/6"]


def test_slivers_join_a_neighbour():
    lot = box(0, 0, 21.5, 14)
    # An alley 1.5 m wide drawn as a building between two houses
    units = footprints.split_polygon(lot, [box(0, 0, 10, 14), box(10, 0, 11.5, 14), box(11.5, 0, 21.5, 14)])
    assert sorted(index for _, index in units) == [0, 2] and tiles(units, lot)
    assert sorted(round(u.area) for u, _ in units) == [140, 161]


def test_the_cutter_layer_can_be_parcels():
    # Parcels are far larger than the building: only the share of the
    # building on each parcel can say whether it stands on two
    twin = box(0, 0, 20, 10)
    parcels = [box(-10, -20, 10, 40), box(10, -20, 30, 40)]
    units = footprints.split_polygon(twin, parcels, min_cutter_share=None, min_base_share=0.15)
    assert [same(u, e) for (u, _), e in zip(units, [box(0, 0, 10, 10), box(10, 0, 20, 10)])] == [True, True]
    # A house 1.2 m over the lot line is on one parcel
    house = box(0, 0, 11.2, 10)
    assert footprints.split_polygon(house, parcels, min_cutter_share=None, min_base_share=0.15) == [(house, None)]


def _random_block(seed):
    """A row of buildings as mappers draw it against a machine-made outline:
    walls a little off, fronts and backs a little in or out, sometimes a
    building missing, all turned to an arbitrary angle."""
    rng = np.random.default_rng(seed)
    widths = rng.uniform(4.5, 9.0, rng.integers(3, 9))
    edges = np.concatenate([[0.0], np.cumsum(widths)])
    depth = rng.uniform(10.0, 16.0)
    block = box(-rng.uniform(0, 2), 0, edges[-1] + rng.uniform(0, 2), depth)
    if rng.random() < 0.5:  # a notch in the back of the block
        block = block.difference(box(edges[1], depth - 3, edges[2], depth + 1))
    cutters = []
    for k in range(len(widths)):
        if rng.random() < 0.2:
            continue
        cutters.append(box(edges[k] + rng.uniform(-0.2, 0.2), rng.uniform(-1.5, 1.5),
                           edges[k + 1] + rng.uniform(-0.2, 0.2), depth + rng.uniform(-1.5, 1.5)))
    angle = rng.uniform(0, 180)
    turn = lambda g: affinity.translate(affinity.rotate(g, angle, origin=(0, 0)), 317.3, -211.9)  # noqa: E731
    return turn(block), [turn(c) for c in cutters]


@pytest.mark.parametrize("seed", range(40))
def test_units_always_tile_the_base_polygon(seed):
    block, cutters = _random_block(seed)
    units = footprints.split_polygon(block, cutters)
    assert tiles(units, block)
    if len(cutters) < 2:
        assert units == [(block, None)]
    if len(units) > 1:
        assert sum(1 for _, index in units if index is not None) >= 2
        assert all(u.area >= footprints.SPLIT_MIN_UNIT_M2 for u, _ in units)
        # Every vertex on a wall two units share is a vertex of both: rounding cannot open a gap
        assert shapely.coverage_is_valid(np.array([u for u, _ in units], dtype=object))
    again = footprints.split_polygon(block, cutters)
    assert [(u.wkb, i) for u, i in units] == [(u.wkb, i) for u, i in again]


# A speck: a face of the arrangement with no area, left by rounding where
# lines all but meet in a point. It shares no wall with any other face, so no
# unit can take it, and it used to come back as a unit of its own.


def _add_speck(monkeypatch, x, y):
    """Have the polygonizer hand back one face more: a triangle 1e-13 m
    across at (x, y), the size of the specks GEOS has been seen to leave."""
    real = shapely.polygonize
    speck = Polygon([(x, y), (x + 1e-13, y), (x, y + 1e-13)])
    assert 0 < speck.area < 1e-20 and speck.is_valid

    def polygonize(lines):
        return shapely.GeometryCollection([*shapely.get_parts(real(lines)).tolist(), speck])

    monkeypatch.setattr(shapely, "polygonize", polygonize)


@pytest.mark.parametrize("where, x, y", [
    ("in the first shop", 5, 6), ("in the last shop", 25, 6), ("on a wall two shops share", 10, 6),
    ("in the margin no shop covers", 0.5, 6)])
def test_a_speck_of_no_area_is_not_a_unit(monkeypatch, where, x, y):
    plain = footprints.split_polygon(BLOCK, SHOPS)
    _add_speck(monkeypatch, x, y)
    units = footprints.split_polygon(BLOCK, SHOPS)
    # It came back as a fourth unit, labelled with the shop it lay in (or with none)
    assert [(u.wkb, i) for u, i in units] == [(u.wkb, i) for u, i in plain]
    assert [index for _, index in units] == [0, 1, 2] and tiles(units, BLOCK)
    assert min(u.area for u, _ in units) >= footprints.SPLIT_MIN_UNIT_M2


def test_a_speck_does_not_make_a_polygon_count_as_cut(monkeypatch):
    # A house and an alley 1.5 m wide drawn as a building: the alley is a
    # sliver and joins the house, one unit is left, so nothing is cut
    lot = box(0, 0, 11.5, 14)
    house, alley = box(0, 0, 10, 14), box(10, 0, 11.5, 14)
    assert footprints.split_polygon(lot, [house, alley]) == [(lot, None)]
    # With a speck inside the alley's outline there were "two units of two
    # cutters": the lot came back cut into itself and a unit of no area
    _add_speck(monkeypatch, 11, 7)
    units = footprints.split_polygon(lot, [house, alley])
    assert units == [(lot, None)] and units[0][0] is lot
    fps = [Footprint(lot, "microsoft", "a")]
    out, stats = footprints.split_footprints(fps, [Cutter("way/1", house, {}), Cutter("way/2", alley, {})])
    assert out == fps and (stats["split"], stats["units"], stats["cutter_units"], stats["rest_units"]) == (0, 0, 0, 0)


def test_a_hairline_face_between_two_units_is_kept_and_joins_one_of_them():
    # Two houses whose shared wall is drawn twice, a nanometre apart. The
    # face between them has no area either, but it has a neighbour on each
    # side: it is what joins the two, and its ground has to end up in a unit.
    # Dropping every face without area would leave the houses a hair apart
    twins = box(0, 0, 20, 10)
    gap = 1e-9
    units = footprints.split_polygon(twins, [box(0, 0, 10, 10), box(10 + gap, 0, 20, 10)])
    assert 0 < gap * 10 <= footprints._EPS_AREA  # the face between them is below the "no area" limit
    assert [index for _, index in units] == [0, 1]
    assert shapely.union_all([u for u, _ in units]).equals(twins)  # one polygon, no slit of any width
    assert sum(u.area for u, _ in units) == pytest.approx(200.0, abs=1e-12)
    assert units[0][0].intersection(units[1][0]).length == pytest.approx(10.0)  # they share a wall


def test_the_block_that_gave_a_unit_of_no_area():
    # A real case, not a made-up face: one of 3,000 random blocks cut during
    # the Phase A review. With GEOS 3.14.1 the arrangement has a speck of
    # 1.3e-26 m2 inside the third outline, and six units came back, one of
    # them that speck. (Another GEOS may round differently and never make
    # the speck; what is asserted holds either way.)
    case = json.loads((REPO_ROOT / "tests" / "fixtures" / "footprints" / "split_speck.json").read_text())
    base, cutters = shapely.from_wkt(case["base"]), [shapely.from_wkt(c) for c in case["cutters"]]
    units = footprints.split_polygon(base, cutters)
    assert tiles(units, base)
    assert [index for _, index in units] == [0, 1, 2, None, None]
    assert min(u.area for u, _ in units) >= footprints.SPLIT_MIN_UNIT_M2
    assert [round(u.area, 1) for u, _ in units] == [46.4, 212.9, 127.6, 291.1, 252.2]


# ---------------------------------------------------------------- the composite


def _town():
    """A base layer, a fill-in layer and cutters, as loaded from raw files."""
    microsoft = [
        fp(BLOCK, src_id="b10c", height_m=9.4),  # the block of three shops
        fp(box(50, 0, 60, 10), src_id="aaaa", height_m=7.0),  # a house OSM draws as one building
        fp(box(70, 0, 80, 10), src_id="cccc"),  # a house OSM does not draw
        fp(box(90, 0, 93, 3), src_id="tiny"),  # 9 m2
        fp(box(500, 0, 510, 10), src_id="away"),  # outside the fetch extent
    ]
    dvrpc = [
        fp(box(-1, -1, 31, 13), "dvrpc", "1", height_m=10.0),  # the block again: Microsoft's outline wins
        fp(box(70, 20, 76, 26), "dvrpc", "2", height_m=3.0),  # a garage Microsoft lacks
        fp(box(89, -1, 95, 5), "dvrpc", "10", height_m=2.4),  # where Microsoft's 9 m2 scrap was
    ]
    cutters = [Cutter(f"way/{k + 1}", shop, {"building": "retail", "name": name, "addr:housenumber": "12",
                                              "phone": "+1 610 555 0100", "building:levels": "3"})
               for k, (shop, name) in enumerate(zip(SHOPS, ["Deli", "Books", None]))]
    cutters[2].tags.pop("name")
    cutters.append(Cutter("way/9", box(49.5, -0.5, 60.5, 10.5), {"building": "house", "amenity": "library"}))
    return microsoft, dvrpc, cutters


REGION = box(-100, -100, 300, 100)


def test_composite_end_to_end():
    microsoft, dvrpc, cutters = _town()
    made = footprints.compose([("microsoft", microsoft), ("dvrpc", dvrpc)], cutters, region=REGION)
    result = made.footprints
    assert [(f.source, f.src_id, f.unit) for f in result] == [
        ("microsoft", "aaaa", ""), ("microsoft", "b10c", "way/1"), ("microsoft", "b10c", "way/2"),
        ("microsoft", "b10c", "way/3"), ("microsoft", "cccc", ""), ("dvrpc", "2", ""), ("dvrpc", "10", "")]
    assert tiles([f.geom for f in result if f.src_id == "b10c"], BLOCK)
    assert footprints.worst_overlap([f.geom for f in result]) < 1e-12
    assert [f.src_id for f in made.base] == ["aaaa", "b10c", "cccc", "2", "10"]  # before cutting
    assert made.stats["layers"]["microsoft"] == {"read": 5, "in_region": 4, "too_small": 1,
                                                 "dropped_as_duplicates": 0}
    assert made.stats["fill"]["dvrpc"]["whole"] == 2 and made.stats["fill"]["dvrpc"]["covered"] == 1
    assert made.stats["split"]["split"] == 1 and made.stats["split"]["units"] == 3

    features = footprints.features(result, FRAME)
    props = [f["properties"] for f in features]
    assert all(isinstance(p["objectid"], int) and 10**8 <= p["objectid"] < 10**9 for p in props)
    assert len({p["objectid"] for p in props}) == len(props)
    assert [f["id"] for f in features] == [p["objectid"] for p in props]
    assert props[0] == {"objectid": props[0]["objectid"], "source": "microsoft", "src_id": "aaaa", "split": False,
                        "height_attr_m": 7.0, "osm_id": "way/9", "osm_building": "house", "osm_amenity": "library"}
    assert props[1] == {"objectid": props[1]["objectid"], "source": "microsoft", "src_id": "b10c", "split": True,
                        "height_attr_m": 9.4, "osm_id": "way/1", "osm_building": "retail", "osm_name": "Deli",
                        "osm_levels": 3}
    assert "osm_name" not in props[3] and props[3]["osm_id"] == "way/3"
    assert props[4] == {"objectid": props[4]["objectid"], "source": "microsoft", "src_id": "cccc", "split": False,
                        "height_attr_m": None}
    assert props[5]["source"] == "dvrpc" and props[5]["src_id"] == "2" and props[5]["height_attr_m"] == 3.0
    # Nothing of an address or a phone number comes along
    assert not any("addr" in key or "phone" in key for p in props for key in p)
    # The geometry is lon/lat in the working frame, closed, exterior ring counter-clockwise
    ring = features[1]["geometry"]["coordinates"][0]
    assert ring[0] == ring[-1] and Polygon(ring).exterior.is_ccw
    back = footprints.local_geometry(shape(features[1]["geometry"]), FRAME)
    assert same(back, box(0, 0, 10, 12), 1e-3)


def test_without_cutters_nothing_is_cut_and_nothing_is_tagged():
    microsoft, dvrpc, _ = _town()
    made = footprints.compose([("microsoft", microsoft), ("dvrpc", dvrpc)], None, region=REGION)
    assert [f.unit for f in made.footprints] == [""] * 5 and made.stats["split"] is None
    assert all(f.cutter is None for f in made.footprints)
    assert not any(key.startswith("osm_") for f in footprints.features(made.footprints, FRAME)
                   for key in f["properties"])


def test_footprints_touching_the_extent_are_kept_whole_and_the_rest_left_out():
    edge = fp(box(290, 0, 310, 10), src_id="edge")  # half inside
    made = footprints.compose([("microsoft", [edge, fp(box(400, 0, 410, 10), src_id="out")])], region=REGION)
    assert [f.src_id for f in made.footprints] == ["edge"]
    assert made.footprints[0].geom.equals(edge.geom)


def test_a_single_layer_or_another_order_of_preference():
    microsoft, dvrpc, cutters = _town()
    only = footprints.compose([("dvrpc", dvrpc)], region=REGION)
    assert [f.src_id for f in only.footprints] == ["1", "2", "10"]
    swapped = footprints.compose([("dvrpc", dvrpc), ("microsoft", microsoft)], cutters, region=REGION)
    assert {f.source for f in swapped.footprints if f.src_id in ("aaaa", "cccc")} == {"microsoft"}
    assert not any(f.src_id == "b10c" for f in swapped.footprints)  # DVRPC has the block: its outline wins now
    assert sum(1 for f in swapped.footprints if f.src_id == "1" and f.unit) == 3


# ---------------------------------------------------------------- ids


def test_ids_are_the_same_on_every_run_and_in_any_input_order():
    microsoft, dvrpc, cutters = _town()
    first = footprints.features(
        footprints.compose([("microsoft", microsoft), ("dvrpc", dvrpc)], cutters, region=REGION).footprints, FRAME)
    again = footprints.features(
        footprints.compose([("microsoft", microsoft[::-1]), ("dvrpc", dvrpc[::-1])], cutters[::-1],
                           region=REGION).footprints, FRAME)
    assert json.dumps(first) == json.dumps(again)  # same ids, same order, same coordinates


def test_a_building_keeps_its_id_when_others_come_and_go():
    microsoft, dvrpc, cutters = _town()

    def ids(ms, dv, cut):
        made = footprints.compose([("microsoft", ms), ("dvrpc", dv)], cut, region=REGION)
        return {f.key: i for f, i in zip(made.footprints, footprints.object_ids(f.key for f in made.footprints))}

    full = ids(microsoft, dvrpc, cutters)
    fewer = ids(microsoft[:2], dvrpc[:2], cutters)  # two houses and a garage gone
    more = ids(microsoft + [fp(box(120, 0, 130, 10), src_id="new1")], dvrpc, cutters)
    assert all(full[key] == value for key, value in fewer.items()) and 0 < len(fewer) < len(full)
    assert all(more[key] == value for key, value in full.items()) and len(more) == len(full) + 1
    # Another block being cut does not renumber this one
    other = ids(microsoft, dvrpc, cutters + [Cutter("way/50", box(70, 0, 75, 10), {}),
                                             Cutter("way/51", box(75, 0, 80, 10), {})])
    assert all(other[key] == value for key, value in full.items() if "cccc" not in key)
    assert {key for key in other if "cccc" in key} == {"microsoft:cccc:0:way/50", "microsoft:cccc:0:way/51"}


def test_object_ids_are_nine_digit_integers_from_the_key_alone():
    keys = ["microsoft:1f877a06:0:", "dvrpc:148806:0:", "microsoft:79d6d467:0:way/611271559"]
    ids = footprints.object_ids(keys)
    assert all(isinstance(i, int) and str(i).isdigit() and len(str(i)) == 9 and i < 2**31 for i in ids)
    assert footprints.object_ids(keys[::-1]) == ids[::-1]
    assert footprints.object_ids(keys[:1]) == ids[:1]
    assert ids[0] == 100_000_000 + int(hashlib.sha1(keys[0].encode()).hexdigest()[:15], 16) % 900_000_000
    with pytest.raises(ValueError):
        footprints.object_ids(["a", "a"])


def test_two_keys_with_one_hash_still_get_two_ids():
    def plain(key):
        return 100_000_000 + int(hashlib.sha1(key.encode()).hexdigest()[:15], 16) % 900_000_000

    seen, pair = {}, None
    for k in range(200_000):  # about 22 pairs are expected to collide among so many
        key = f"dvrpc:{k}:0:"
        if plain(key) in seen:
            pair = (seen[plain(key)], key)
            break
        seen[plain(key)] = key
    assert pair is not None
    first, second = sorted(pair)
    a, b = footprints.object_ids([second, first])
    assert a != b and b == plain(first)  # the first in sorted order keeps the plain hash
    assert 10**8 <= a < 10**9
    assert footprints.object_ids([second]) == [plain(second)]


def test_osm_properties_are_a_short_whitelist():
    tags = {"building": "yes", "name": "Media Theatre", "amenity": "theatre", "building:levels": "2",
            "addr:street": "East State Street", "addr:housenumber": "104", "phone": "+1 610 555 0100",
            "website": "https://example.test", "opening_hours": "Mo-Su", "osm_type": "way", "osm_id": 5}
    assert footprints.osm_properties(tags, "way/5") == {"osm_id": "way/5", "osm_building": "yes",
                                                        "osm_name": "Media Theatre", "osm_amenity": "theatre",
                                                        "osm_levels": 2}
    assert footprints.osm_properties({"building:levels": "2.5"}, "way/6") == {"osm_id": "way/6", "osm_levels": 2.5}
    assert footprints.osm_properties({"building:levels": "two"}, "way/7")["osm_levels"] == "two"


# ---------------------------------------------------------------- config


def test_buildings_path_follows_the_footprints_key(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "RAW", tmp_path / "raw")
    monkeypatch.setattr(footprints, "PROCESSED", tmp_path / "processed")
    media = {"name": "media_borough", "footprints": {"sources": ["microsoft", "dvrpc"], "split_with_osm": True}}
    assert footprints.buildings_path(media) == tmp_path / "processed" / "media_borough_buildings.geojson"
    assert footprints.buildings_path({"name": "media_borough", "footprints": {}}) == \
        tmp_path / "processed" / "media_borough_buildings.geojson"
    # No key: the single downloaded layer, as the pipeline always read it
    assert footprints.buildings_path({"name": "oldcity"}) == tmp_path / "raw" / "oldcity_buildings.geojson"
    assert footprints.buildings_path({"name": "oldcity", "footprints": None}) == \
        tmp_path / "raw" / "oldcity_buildings.geojson"


def test_media_config_names_the_composite():
    from pixelmedia.projection import load_config

    cfg = load_config("media_borough")
    assert footprints.buildings_path(cfg) == REPO_ROOT / "data" / "processed" / "media_borough_buildings.geojson"
    assert set(footprints.parameters(cfg)) == set(footprints.DEFAULTS)
    assert cfg["footprints"]["sources"][0] == "microsoft" and len(cfg["wgs84_to_nad83_m"]) == 2
    assert footprints.buildings_path(load_config("oldcity")).parent == sources.RAW


def test_parameters_can_be_overridden_but_not_misspelled():
    cfg = {"name": "t", "footprints": {"params": {"split_reach_m": 2.0}}}
    assert footprints.parameters(cfg)["split_reach_m"] == 2.0
    assert footprints.parameters(cfg)["min_area_m2"] == footprints.MIN_AREA_M2
    with pytest.raises(ValueError, match="unknown"):
        footprints.parameters({"name": "t", "footprints": {"params": {"split_reach": 2.0}}})


# ---------------------------------------------------------------- other readers of the footprint file
#
# Two scripts after the scene build read footprints too. They opened
# data/raw/<area>_buildings.geojson, which Media has not got: the courtyard
# reader then found nothing without saying so, the training-set planner
# stopped. Both now take the path from buildings_path, like the scene build.

CAMERA = {"view_bearing_deg": 54, "elevation_deg": 45, "meters_per_pixel": 0.293, "frame_px": 1024}
WITH_KEY = {"name": "t", "camera": CAMERA, "footprints": {"sources": ["microsoft", "dvrpc"]}}
WITHOUT_KEY = {"name": "t", "camera": CAMERA}
# One square metre of ground is this many screen px (the camera looks down at 45 degrees)
PX_PER_M2 = np.sin(np.radians(45)) / 0.293 ** 2


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """Temporary data/raw and data/processed: (raw, processed)."""
    raw, processed = tmp_path / "raw", tmp_path / "processed"
    raw.mkdir()
    processed.mkdir()
    monkeypatch.setattr(sources, "RAW", raw)
    monkeypatch.setattr(footprints, "PROCESSED", processed)
    return raw, processed


def _collection(path, features):
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": lonlat(geom), "properties": props} for geom, props in features]}))


def _camera():
    from pixelmedia.projection import IsoCamera

    return IsoCamera.from_config(WITH_KEY)


def test_courtyards_are_read_from_the_file_the_scene_build_reads(folders):
    raw, processed = folders
    repaint = _script("10_repaint_water.py")
    cam = _camera()
    # Nothing on disk: no courtyards, no error
    assert repaint.courtyard_geometry(WITH_KEY, FRAME, cam, 0.0, 0.0).is_empty
    block = box(0, 0, 40, 40).difference(box(10, 10, 20, 20))  # a 100 m2 courtyard
    house = box(60, 0, 70, 10)
    _collection(processed / "t_buildings.geojson", [(block, {"objectid": 111111111, "source": "microsoft"}),
                                                     (house, {"objectid": 222222222, "source": "dvrpc"})])
    yards = repaint.courtyard_geometry(WITH_KEY, FRAME, cam, 0.0, 0.0)
    assert yards.area == pytest.approx(100 * PX_PER_M2, rel=1e-3)
    # in mosaic px: where the camera puts the courtyard's centre, less the origin given
    sx, sy = cam.world_to_screen(np.array([15.0]), np.array([15.0]), 0.0)
    assert (yards.centroid.x, yards.centroid.y) == pytest.approx((float(sx[0]), float(sy[0])), abs=0.01)
    moved = repaint.courtyard_geometry(WITH_KEY, FRAME, cam, 100.0, 50.0)
    assert (moved.centroid.x, moved.centroid.y) == pytest.approx((float(sx[0]) - 100, float(sy[0]) - 50), abs=0.01)
    # A single downloaded layer lying beside it is not what a config with "footprints" reads ...
    other = box(0, 0, 40, 40).difference(box(10, 10, 30, 30))  # 400 m2
    _collection(raw / "t_buildings.geojson", [(other, {"objectid": 5, "address": "1 STATE ST"})])
    assert repaint.courtyard_geometry(WITH_KEY, FRAME, cam, 0.0, 0.0).area == pytest.approx(100 * PX_PER_M2, rel=1e-3)
    # ... and is what a config without the key reads, as it always was
    plain = repaint.courtyard_geometry(WITHOUT_KEY, FRAME, cam, 0.0, 0.0)
    assert plain.area == pytest.approx(400 * PX_PER_M2, rel=1e-3)


def test_training_set_features_come_from_the_composites_own_fields(folders):
    raw, processed = folders
    trainset = _script("23_build_clean_trainset.py")
    cam = _camera()
    hall, shed, bare = box(0, 0, 20, 10), box(40, 0, 44, 5), box(60, 0, 70, 10)
    _collection(processed / "t_buildings.geojson", [
        (hall, {"objectid": 111111111, "source": "dvrpc", "src_id": "7", "height_attr_m": 7.5}),
        (shed, {"objectid": 222222222, "source": "microsoft", "src_id": "ab", "height_attr_m": 2.4}),
        (bare, {"objectid": 333333333, "source": "microsoft", "src_id": "cd", "height_attr_m": None})])
    x, y, area, height = trainset.footprints_screen(WITH_KEY, FRAME, cam, 100.0, 50.0)
    # No Shape__Area in the composite: the area is the outline's, in local metres
    assert area == pytest.approx([200.0, 20.0, 100.0], abs=1e-3)
    # No approx_hgt in feet either: height_attr_m is metres already, and absent is 0
    assert height.tolist() == [7.5, 2.4, 0.0]
    sx, sy = cam.world_to_screen(np.array([10.0, 42.0, 65.0]), np.array([5.0, 2.5, 5.0]), 0.0)
    assert x == pytest.approx(np.asarray(sx) - 100.0, abs=0.01) and y == pytest.approx(np.asarray(sy) - 50.0, abs=0.01)


def test_training_set_features_from_a_city_layer_are_computed_as_before(folders):
    raw, _ = folders
    trainset = _script("23_build_clean_trainset.py")
    # The City's layer: Shape__Area in Web Mercator m2 and approx_hgt in feet
    _collection(raw / "t_buildings.geojson", [
        (box(0, 0, 20, 10), {"objectid": 1, "Shape__Area": 340.0, "approx_hgt": 30, "address": "1 STATE ST"}),
        (box(40, 0, 44, 5), {"objectid": 2, "Shape__Area": None, "approx_hgt": None}),
        (box(60, 0, 70, 10), {"objectid": 3, "Shape__Area": 170.0, "approx_hgt": -1})])
    _, _, area, height = trainset.footprints_screen(WITHOUT_KEY, FRAME, _camera(), 0.0, 0.0)
    lat = np.radians(ORIGIN[1])
    assert area == pytest.approx([340.0 * np.cos(lat) ** 2, 0.0, 170.0 * np.cos(lat) ** 2], rel=1e-4)
    assert height == pytest.approx([30 * 0.3048, 0.0, 0.0])
    # a config with "footprints" does not look at this file at all
    with pytest.raises(FileNotFoundError):
        trainset.footprints_screen(WITH_KEY, FRAME, _camera(), 0.0, 0.0)


# ---------------------------------------------------------------- the scripts


@pytest.fixture
def raw(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "RAW", tmp_path / "raw")
    monkeypatch.setattr(sources, "MANIFEST", tmp_path / "raw" / "MANIFEST.json")
    monkeypatch.setattr(footprints, "PROCESSED", tmp_path / "processed")
    (tmp_path / "raw").mkdir()
    return tmp_path / "raw"


def test_fetch_microsoft_finds_filters_and_records(raw, monkeypatch):
    fetch = _script("01_fetch_buildings.py")
    region = box(-75.40, 39.905, -75.38, 39.93)  # across the tile edge at 39.9097
    monkeypatch.setattr(fetch, "render_ground_polygon", lambda cfg: region)
    north = [_line(-75.39, 39.92), _line(-75.30, 39.92), _line(-75.385, 39.915, spacing="  ")]
    south = [_line(-75.39, 39.9060), _line(-75.39, 39.80)]
    urls = {r["quadkey"]: r["url"] for r in footprints.index_rows(INDEX, ["032010102", "032010120"], "UnitedStates")}
    served = {fetch.MS_INDEX: INDEX.encode(),
              urls["032010102"]: gzip.compress("\n".join(north).encode() + b"\n"),
              urls["032010120"]: gzip.compress("\n".join(south).encode())}
    asked = []

    def download(url, dest, **kwargs):
        asked.append(url)
        assert kwargs.get("expect_content_type")
        if Path(dest).exists():
            return False
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_bytes(served[url])
        return True

    monkeypatch.setattr(sources, "download", download)
    fetch.fetch_microsoft({"name": "t"})

    out = raw / "t_buildings_microsoft.geojson"
    lines = out.read_text().split("\n")
    assert lines[0] == '{"type":"FeatureCollection","features":[' and lines[-2:] == ["]}", ""]
    # The three buildings on the region, each exactly as published, north tile first
    assert [line.rstrip(",") for line in lines[1:-2]] == [north[0], north[2], south[0]]
    assert len(json.loads(out.read_text())["features"]) == 3
    assert asked == [fetch.MS_INDEX, urls["032010102"], urls["032010120"]]  # the NorthAmerica file is not touched

    manifest = json.loads((raw / "MANIFEST.json").read_text())
    cache = "cache/microsoft_buildings/2026-11-12_UnitedStates_032010102.csv.gz"
    tile = served[urls["032010102"]]
    assert manifest[cache]["url"] == urls["032010102"] and manifest[cache]["bytes"] == len(tile)
    assert manifest[cache]["sha256"] == hashlib.sha256(tile).hexdigest()
    assert "CDLA-Permissive-2.0" in manifest[cache]["license"]
    assert manifest[cache]["license_text"].startswith("https://")
    entry = manifest["t_buildings_microsoft.geojson"]
    assert entry["feature_count"] == 3 and entry["bbox_wgs84"] == list(region.bounds)
    assert [(t["quadkey"], t["lines"], t["kept"]) for t in entry["source_files"]] == [("032010102", 3, 2),
                                                                                    ("032010120", 2, 1)]
    assert entry["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert entry["credit"] and "CDLA-Permissive-2.0" in entry["license"] and "WGS84" in entry["coordinates"]

    # Raw files are written once: a second run asks for nothing ...
    asked.clear()
    before = out.read_bytes()
    fetch.fetch_microsoft({"name": "t"})
    assert asked == [] and out.read_bytes() == before
    # ... and a file fetched for another extent is not passed off as this one's
    monkeypatch.setattr(fetch, "render_ground_polygon", lambda cfg: box(-75.41, 39.905, -75.38, 39.93))
    with pytest.raises(SystemExit, match="fetched for bbox"):
        fetch.fetch_microsoft({"name": "t"})


def test_fetch_asks_for_what_the_composite_needs(raw, monkeypatch):
    fetch = _script("01_fetch_buildings.py")
    calls = {}
    monkeypatch.setattr(sources, "fetch_area_features", lambda cfg, *a, **kw: calls.update(dvrpc=(a, kw)))
    monkeypatch.setattr(sources, "fetch_overpass", lambda *a, **kw: calls.update(osm=a))
    monkeypatch.setattr(fetch, "render_extent_wgs84", lambda cfg: [-75.40, 39.91, -75.38, 39.93])
    fetch.fetch_dvrpc({"name": "t"})
    fetch.fetch_osm({"name": "t"})
    (service, layer, suffix, _), kw = calls["dvrpc"]
    assert (service, layer, suffix) == ("structures/impervious_2015_delaware", 0, "buildings_dvrpc")
    assert kw["where"] == "class='Building'" and kw["out_sr"] == 6565 and kw["clip"] is True
    assert kw["paging"] == "oid" and kw["count_check"] == "warn"
    assert kw["out_fields"] == ["objectid", "class", "height_estimate", "height_std"]
    assert "DVRPC" in kw["credit"] and "dvrpc_data_license" in kw["license"]
    query, bbox, name, _ = calls["osm"]
    assert name == "t_buildings_osm.json" and bbox == [-75.40, 39.91, -75.38, 39.93]
    assert 'way["building"](39.91,-75.4,39.93,-75.38)' in query and 'relation["building"]' in query
    # Relations need their members (the courthouse is one), and nobody's user name is wanted
    assert query.endswith("out geom;") and "tags geom" not in query and "meta" not in query


def _write_town(raw):
    """Raw files for a block of three shops, a house and a garage, around State Street."""
    block, garage = box(-15, -6, 15, 6), box(40, 0, 46, 6)
    shops = [box(-14, -5, -5, 5), box(-5, -5, 5, 5), box(5, -5, 14, 5)]
    microsoft = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": lonlat(block, wgs84=True), "properties": {"height": 9.4, "confidence": None}},
        {"type": "Feature", "geometry": lonlat(box(60, 0, 70, 10), wgs84=True), "properties": {"height": None}}]}
    dvrpc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "id": 1, "geometry": lonlat(block.buffer(0.5, join_style="mitre")),
         "properties": {"objectid": 1, "class": "Building", "height_estimate": 30, "height_std": 1.0}},
        {"type": "Feature", "id": 2, "geometry": lonlat(garage),
         "properties": {"objectid": 2, "class": "Building", "height_estimate": 10, "height_std": 0.5}}]}
    osm = {"version": 0.6, "elements": [_way(k + 1, s, name=n, **{"addr:housenumber": "1"})
                                        for k, (s, n) in enumerate(zip(shops, ["Deli", "Books", "Bank"]))]}
    (raw / "t_buildings_microsoft.geojson").write_text(json.dumps(microsoft))
    (raw / "t_buildings_dvrpc.geojson").write_text(json.dumps(dvrpc))
    (raw / "t_buildings_osm.json").write_text(json.dumps(osm))
    (raw / "MANIFEST.json").write_text(json.dumps({
        "t_buildings_microsoft.geojson": {"license": "CDLA-Permissive-2.0", "credit": "Microsoft"},
        "t_buildings_dvrpc.geojson": {"license": "DVRPC Data License", "credit": "DVRPC"},
        "t_buildings_osm.json": {"license": "ODbL 1.0", "credit": "OpenStreetMap contributors"}}))
    return block


def _merge(raw, monkeypatch, split=True):
    merge = _script("01b_merge_footprints.py")
    cfg = {"name": "t", "label": "Test town", "bbox_wgs84": [-75.40, 39.91, -75.38, 39.93],
           "projection_origin": list(ORIGIN), "wgs84_to_nad83_m": SHIFT,
           "footprints": {"sources": ["microsoft", "dvrpc"], "split_with_osm": split}}
    monkeypatch.setattr(merge, "load_config", lambda: cfg)
    monkeypatch.setattr(merge, "render_ground_polygon",
                        lambda c: footprints.lonlat_geometry(box(-200, -150, 200, 150), FRAME))
    monkeypatch.setattr(merge, "area_dir", lambda c, *parts: raw.parent.joinpath("output", c["name"], *parts))
    merge.main()
    return raw.parent / "processed" / "t_buildings.geojson", raw.parent / "output" / "t" / "audit"


def test_merge_script_writes_the_composite_its_report_and_pictures(raw, monkeypatch, capsys):
    block = _write_town(raw)
    out, audit = _merge(raw, monkeypatch)
    collection = json.loads(out.read_text())
    props = [f["properties"] for f in collection["features"]]
    assert [(p["source"], p["split"], p.get("osm_name")) for p in props] == [
        ("microsoft", False, None), ("microsoft", True, "Deli"), ("microsoft", True, "Books"),
        ("microsoft", True, "Bank"), ("dvrpc", False, None)]
    assert props[4]["height_attr_m"] == 3.05 and props[1]["height_attr_m"] == 9.4
    assert out.read_text().count("\n") == len(props) + 2  # one feature per line
    assert "addr" not in out.read_text()
    units = [footprints.local_geometry(shape(f["geometry"]), FRAME) for f in collection["features"][1:4]]
    assert same(shapely.union_all(units), block, 1e-3) and footprints.worst_overlap(units) < 1e-3
    meta = collection["metadata"]
    assert [i["file"] for i in meta["inputs"]] == ["data/raw/t_buildings_microsoft.geojson",
                                                  "data/raw/t_buildings_dvrpc.geojson",
                                                  "data/raw/t_buildings_osm.json"]
    assert meta["inputs"][0]["sha256"] == hashlib.sha256(
        (raw / "t_buildings_microsoft.geojson").read_bytes()).hexdigest()
    assert meta["inputs"][2]["license"] == "ODbL 1.0" and "ODbL" in meta["license_note"]
    assert meta["parameters"] == footprints.DEFAULTS and meta["wgs84_to_nad83_m"] == SHIFT

    report = json.loads((audit / "footprints_report.json").read_text())
    assert report["footprints"] == 5 and report["by_source"] == {"microsoft": 4, "dvrpc": 1}
    assert report["split"]["split"] == 1 and report["split"]["units"] == 3
    assert report["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert set(report["pictures"]) == {"footprints_state_street.png", "footprints_overview.png"}
    from PIL import Image

    with Image.open(audit / "footprints_state_street.png") as picture:
        assert picture.width > 2 * 1400 and picture.height > 1000  # two panels of 250 x 170 m at 6 px/m
        assert len(picture.getcolors(maxcolors=1 << 20)) > 50  # something is drawn
    assert "1 polygons into 3 units" in capsys.readouterr().out

    # The same inputs give the same file, byte for byte
    first = out.read_bytes()
    _merge(raw, monkeypatch)
    assert out.read_bytes() == first


def test_merge_script_records_the_ground_it_was_cut_to(raw, monkeypatch):
    # The runner compares this record with the ground of today's frames (region_runner._merge_done): a
    # config whose frames have moved gets its footprints merged again (review of the fix round, R-infra-06)
    _write_town(raw)
    out, _ = _merge(raw, monkeypatch)
    meta = json.loads(out.read_text())["metadata"]
    ground = footprints.lonlat_geometry(box(-200, -150, 200, 150), FRAME)
    assert meta["ground_sha256"] == sources.ground_sha256(ground) and len(meta["ground_sha256"]) == 64
    assert meta["ground_bounds_wgs84"] == [round(v, 6) for v in ground.bounds]
    # cut to other ground, the file says so; the metadata stays free of anything that changes from run to run
    merge = _script("01b_merge_footprints.py")
    monkeypatch.setattr(merge, "load_config", lambda: {
        "name": "t", "label": "Test town", "bbox_wgs84": [-75.40, 39.91, -75.38, 39.93],
        "projection_origin": list(ORIGIN), "wgs84_to_nad83_m": SHIFT,
        "footprints": {"sources": ["microsoft", "dvrpc"], "split_with_osm": True}})
    wider = footprints.lonlat_geometry(box(-200, -150, 220, 150), FRAME)
    monkeypatch.setattr(merge, "render_ground_polygon", lambda c: wider)
    monkeypatch.setattr(merge, "area_dir", lambda c, *parts: raw.parent.joinpath("output", c["name"], *parts))
    merge.main()
    other = json.loads(out.read_text())["metadata"]
    assert other["ground_sha256"] == sources.ground_sha256(wider) != meta["ground_sha256"]
    assert {k: v for k, v in other.items() if not k.startswith("ground_")} == \
        {k: v for k, v in meta.items() if not k.startswith("ground_")}


def test_merge_script_cuts_where_the_shifted_osm_walls_are(raw, monkeypatch):
    # OpenStreetMap is true WGS84 like Microsoft, so the script has to move
    # the cutters into the working frame too. The shops' party walls stand at
    # x = -5 and x = 5; cutters left unshifted would cut 0.4 m west of that
    _write_town(raw)
    out, _ = _merge(raw, monkeypatch)
    units = [footprints.local_geometry(shape(f["geometry"]), FRAME)
             for f in json.loads(out.read_text())["features"] if f["properties"]["split"]]
    west_to_east = sorted(units, key=lambda u: u.bounds[0])
    assert [round(u.bounds[0], 2) for u in west_to_east] == [-15.0, -5.0, 5.0]
    assert [round(u.bounds[2], 2) for u in west_to_east] == [-5.0, 5.0, 15.0]


def test_merge_script_without_osm_carries_nothing_from_osm(raw, monkeypatch):
    _write_town(raw)
    out, _ = _merge(raw, monkeypatch, split=False)
    collection = json.loads(out.read_text())
    assert [f["properties"]["split"] for f in collection["features"]] == [False, False, False]
    text = out.read_text()
    assert "osm_" not in text and "ODbL" not in text and "t_buildings_osm.json" not in text


def test_merge_script_needs_a_footprints_config(raw, monkeypatch):
    merge = _script("01b_merge_footprints.py")
    monkeypatch.setattr(merge, "load_config", lambda: {"name": "oldcity"})
    with pytest.raises(SystemExit, match="footprints"):
        merge.main()


def test_no_warnings_from_the_geometry_code():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for seed in range(5):
            footprints.split_polygon(*_random_block(seed))
        footprints.fill_in([fp(box(0, 0, 20, 20))], [fp(box(0, 0, 60, 40), "dvrpc", "1")])
