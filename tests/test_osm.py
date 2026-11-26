"""Overpass JSON -> GeoJSON (pixelmedia.osm), on small hand-written bodies
shaped like `out tags geom;` output."""

import warnings

import pytest
from shapely.geometry import shape

from pixelmedia import osm


def _pt(lon, lat):
    return {"lat": lat, "lon": lon}


def _line(*lonlat):
    return [_pt(lon, lat) for lon, lat in lonlat]


SQUARE = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)]

NODE = {"type": "node", "id": 11, "lat": 39.92, "lon": -75.39, "tags": {"leisure": "swimming_pool"}}
OPEN_WAY = {"type": "way", "id": 21, "tags": {"highway": "residential", "name": "State Street"},
            "geometry": _line((-75.39, 39.918), (-75.389, 39.918), (-75.388, 39.9181))}
CLOSED_WAY = {"type": "way", "id": 22, "tags": {"building": "yes", "building:levels": "3"},
              "bounds": {"minlat": 0, "minlon": 0, "maxlat": 1, "maxlon": 1}, "nodes": [1, 2, 3, 4, 1],
              "geometry": _line(*SQUARE)}
ROUNDABOUT = {"type": "way", "id": 23, "tags": {"highway": "tertiary", "junction": "roundabout"},
              "geometry": _line(*SQUARE)}


def _by_id(features):
    return {f["properties"]["osm_id"]: f for f in features}


def test_node_becomes_a_point_with_tags_and_ids():
    (f,) = osm.features({"elements": [NODE]})
    assert f["type"] == "Feature" and f["id"] == "node/11"
    assert f["geometry"] == {"type": "Point", "coordinates": [-75.39, 39.92]}
    assert f["properties"] == {"leisure": "swimming_pool", "osm_type": "node", "osm_id": 11}


def test_open_way_is_a_line_in_input_order():
    (f,) = osm.features({"elements": [OPEN_WAY]})
    assert f["geometry"] == {"type": "LineString",
                             "coordinates": [[-75.39, 39.918], [-75.389, 39.918], [-75.388, 39.9181]]}
    assert f["properties"] == {"highway": "residential", "name": "State Street", "osm_type": "way", "osm_id": 21}
    assert f["id"] == "way/21"


def test_closed_way_is_a_polygon():
    (f,) = osm.features({"elements": [CLOSED_WAY]})
    assert f["geometry"] == {"type": "Polygon", "coordinates": [[list(map(float, p)) for p in SQUARE]]}
    assert shape(f["geometry"]).area == 1.0
    assert f["properties"]["building:levels"] == "3" and f["properties"]["osm_type"] == "way"


def test_closed_roads_tracks_and_fences_stay_lines_unless_area_yes():
    def kind(tags):
        (f,) = osm.features({"elements": [{"type": "way", "id": 1, "tags": tags, "geometry": _line(*SQUARE)}]})
        return f["geometry"]["type"]

    assert kind({"highway": "tertiary", "junction": "roundabout"}) == "LineString"
    assert kind({"railway": "rail"}) == "LineString"
    assert kind({"barrier": "fence"}) == "LineString"
    assert kind({"highway": "pedestrian", "area": "yes"}) == "Polygon"  # a plaza
    assert kind({"leisure": "park", "area": "no"}) == "LineString"
    assert kind({"leisure": "park"}) == "Polygon"
    assert kind({}) == "Polygon"
    assert osm.area_like({"building": "yes"}) and not osm.area_like({"barrier": "wall"})


def test_as_polygon_replaces_the_area_rule():
    body = {"elements": [CLOSED_WAY, ROUNDABOUT, OPEN_WAY]}
    assert [f["geometry"]["type"] for f in osm.features(body)] == ["Polygon", "LineString", "LineString"]
    # a plain bool for every closed way; an open way can never be a polygon
    assert [f["geometry"]["type"] for f in osm.features(body, as_polygon=False)] == ["LineString"] * 3
    assert [f["geometry"]["type"] for f in osm.features(body, as_polygon=True)] == ["Polygon", "Polygon", "LineString"]
    # or a rule on the tags
    only_buildings = osm.features(body, as_polygon=lambda tags: "building" in tags)
    assert [f["geometry"]["type"] for f in only_buildings] == ["Polygon", "LineString", "LineString"]
    junctions = osm.features(body, as_polygon=lambda tags: tags.get("junction") == "roundabout")
    assert [f["geometry"]["type"] for f in junctions] == ["LineString", "Polygon", "LineString"]


# A courthouse-like building with a light well: the outer ring arrives as two
# ways (the second one drawn the other way round), the inner as one closed way
OUTER_A = _line((0, 0), (4, 0), (4, 4))
OUTER_B = _line((0, 0), (0, 4), (4, 4))  # shares both end nodes with OUTER_A, opposite direction
HOLE = _line((1, 1), (2, 1), (2, 2), (1, 2), (1, 1))
MULTIPOLYGON = {
    "type": "relation", "id": 31, "tags": {"type": "multipolygon", "building": "courthouse", "name": "Courthouse"},
    "members": [
        {"type": "way", "ref": 301, "role": "outer", "geometry": OUTER_A},
        {"type": "way", "ref": 302, "role": "outer", "geometry": OUTER_B},
        {"type": "way", "ref": 303, "role": "inner", "geometry": HOLE},
        {"type": "node", "ref": 304, "role": "entrance", "lat": 0.0, "lon": 2.0},
    ],
}


def test_multipolygon_with_a_hole_is_assembled_from_its_member_ways():
    (f,) = osm.features({"elements": [MULTIPOLYGON]})
    assert f["id"] == "relation/31" and f["properties"]["osm_type"] == "relation" and f["properties"]["osm_id"] == 31
    assert f["properties"]["name"] == "Courthouse" and f["properties"]["type"] == "multipolygon"
    g = f["geometry"]
    assert g["type"] == "Polygon" and len(g["coordinates"]) == 2
    assert g["coordinates"][0][0] == g["coordinates"][0][-1]  # the stitched ring is closed
    poly = shape(g)
    assert poly.is_valid and poly.area == 16.0 - 1.0
    assert len(poly.interiors) == 1 and poly.interiors[0].bounds == (1.0, 1.0, 2.0, 2.0)


def test_two_outer_rings_make_a_multipolygon_and_holes_go_to_their_own_shell():
    far = _line((10, 0), (14, 0), (14, 4), (10, 4), (10, 0))
    far_hole = _line((11, 1), (12, 1), (12, 2), (11, 2), (11, 1))
    rel = {"type": "relation", "id": 32, "tags": {"type": "multipolygon", "landuse": "cemetery"}, "members": [
        {"type": "way", "ref": 1, "role": "outer", "geometry": OUTER_A},
        {"type": "way", "ref": 2, "role": "", "geometry": OUTER_B},  # no role: an outer way in old data
        {"type": "way", "ref": 3, "role": "outer", "geometry": far},
        {"type": "way", "ref": 4, "role": "inner", "geometry": far_hole},
    ]}
    (f,) = osm.features({"elements": [rel]})
    g = shape(f["geometry"])
    assert f["geometry"]["type"] == "MultiPolygon" and len(g.geoms) == 2 and g.is_valid
    by_x = sorted(g.geoms, key=lambda p: p.bounds[0])
    assert by_x[0].area == 16.0 and len(by_x[0].interiors) == 0
    assert by_x[1].area == 15.0 and len(by_x[1].interiors) == 1


def test_an_island_in_a_lake_does_not_take_the_lake_as_its_hole():
    def square(x0, size):
        return _line((x0, x0), (x0 + size, x0), (x0 + size, x0 + size), (x0, x0 + size), (x0, x0))

    # Land 100 wide with a lake 80 wide in it; in the lake an island 60 wide
    # with a pond 10 wide. The lake's middle lies on the island, so a single
    # point of the lake cannot tell which shell it is a hole of
    rel = {"type": "relation", "id": 34, "tags": {"type": "multipolygon", "natural": "wood"}, "members": [
        {"type": "way", "ref": 1, "role": "outer", "geometry": square(0, 100)},
        {"type": "way", "ref": 2, "role": "inner", "geometry": square(10, 80)},
        {"type": "way", "ref": 3, "role": "outer", "geometry": square(20, 60)},
        {"type": "way", "ref": 4, "role": "inner", "geometry": square(30, 10)},
    ]}
    (f,) = osm.features({"elements": [rel]})
    g = shape(f["geometry"])
    assert f["geometry"]["type"] == "MultiPolygon" and g.is_valid
    land, island = sorted(g.geoms, key=lambda p: -p.exterior.envelope.area)
    assert land.area == 100 * 100 - 80 * 80 and land.interiors[0].bounds == (10.0, 10.0, 90.0, 90.0)
    assert island.area == 60 * 60 - 10 * 10 and island.interiors[0].bounds == (30.0, 30.0, 40.0, 40.0)


def test_a_hole_drawn_across_its_shell_still_goes_to_that_shell():
    # Sloppy mapping: the inner ring pokes 0.5 past the outer outline. No
    # shell covers it whole, so the shell holding a point of it takes it
    poking = _line((3, 1), (4.5, 1), (4.5, 2), (3, 2), (3, 1))
    rel = {"type": "relation", "id": 35, "tags": {"type": "multipolygon", "building": "yes"}, "members": [
        {"type": "way", "ref": 1, "role": "outer", "geometry": OUTER_A},
        {"type": "way", "ref": 2, "role": "outer", "geometry": OUTER_B},
        {"type": "way", "ref": 3, "role": "inner", "geometry": poking},
    ]}
    (f,) = osm.features({"elements": [rel]})
    assert f["geometry"]["type"] == "Polygon" and len(f["geometry"]["coordinates"]) == 2


def test_boundary_relations_are_polygons_too():
    rel = {"type": "relation", "id": 33, "tags": {"type": "boundary", "boundary": "administrative"},
           "members": [{"type": "way", "ref": 1, "role": "outer", "geometry": _line(*SQUARE)},
                       {"type": "node", "ref": 2, "role": "admin_centre", "lat": 0.5, "lon": 0.5},
                       {"type": "relation", "ref": 3, "role": "subarea"}]}
    (f,) = osm.features({"elements": [rel]})
    assert f["geometry"]["type"] == "Polygon" and shape(f["geometry"]).area == 1.0


def test_a_broken_relation_is_dropped_not_guessed():
    # the second half of the outline is missing: the ring cannot be closed
    open_ring = {"type": "relation", "id": 41, "tags": {"type": "multipolygon", "building": "yes"},
                 "members": [{"type": "way", "ref": 1, "role": "outer", "geometry": OUTER_A}]}
    # a member way that came without coordinates
    no_geometry = {"type": "relation", "id": 42, "tags": {"type": "multipolygon", "building": "yes"},
                   "members": [{"type": "way", "ref": 1, "role": "outer", "geometry": _line(*SQUARE)},
                               {"type": "way", "ref": 2, "role": "outer"}]}
    # an inner ring that does not close
    open_hole = {"type": "relation", "id": 43, "tags": {"type": "multipolygon", "building": "yes"},
                 "members": [{"type": "way", "ref": 1, "role": "outer", "geometry": _line(*SQUARE)},
                             {"type": "way", "ref": 2, "role": "inner", "geometry": _line((0.2, 0.2), (0.4, 0.2))}]}
    # pieces that do not meet
    gap = {"type": "relation", "id": 44, "tags": {"type": "multipolygon"},
           "members": [{"type": "way", "ref": 1, "role": "outer", "geometry": OUTER_A},
                       {"type": "way", "ref": 2, "role": "outer", "geometry": _line((0, 0.5), (0, 4), (4, 4))}]}
    no_outer = {"type": "relation", "id": 45, "tags": {"type": "multipolygon"},
                "members": [{"type": "way", "ref": 1, "role": "inner", "geometry": _line(*SQUARE)}]}
    body = {"elements": [open_ring, no_geometry, open_hole, gap, no_outer, MULTIPOLYGON]}
    assert [f["properties"]["osm_id"] for f in osm.features(body)] == [31]


def test_relations_fetched_without_members_are_reported():
    # What `out tags geom;` returns for a relation (overpass-api.de, Nov. 24,
    # 2026): tags and bounds, no members. Nothing to build an outline from,
    # and silently losing the courthouse would be worse than saying so
    as_tags_geom = {"type": "relation", "id": 2816554,
                    "bounds": {"minlat": 39.9195, "minlon": -75.3922, "maxlat": 39.9201, "maxlon": -75.3912},
                    "tags": {"amenity": "courthouse", "building": "yes", "name": "Delaware County Courthouse",
                             "type": "multipolygon"}}
    with pytest.warns(UserWarning, match=r"1 multipolygon relation.*2816554.*out geom;"):
        assert osm.features({"elements": [as_tags_geom, CLOSED_WAY]}) == osm.features({"elements": [CLOSED_WAY]})
    with pytest.warns(UserWarning, match="out geom;"):
        assert osm.feature_collection({"elements": [as_tags_geom]})["features"] == []
    # With `out geom;` the same relation has its members: one outer ring and four light wells
    wells = [_line((x, 1), (x + 1, 1), (x + 1, 2), (x, 2), (x, 1)) for x in (1, 3, 5, 7)]
    as_geom = {**as_tags_geom, "members": [
        {"type": "way", "ref": 209743775, "role": "outer", "geometry": _line((0, 0), (9, 0), (9, 3), (0, 3), (0, 0))},
        *({"type": "way", "ref": 209743776 + i, "role": "inner", "geometry": w} for i, w in enumerate(wells))]}
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no warning now, nor for relations that are not areas
        (f,) = osm.features({"elements": [as_geom, {"type": "relation", "id": 9, "tags": {"type": "route"}}]})
    courthouse = shape(f["geometry"])
    assert f["properties"]["name"] == "Delaware County Courthouse" and f["geometry"]["type"] == "Polygon"
    assert len(courthouse.interiors) == 4 and courthouse.area == 27.0 - 4.0 and courthouse.is_valid


def test_other_relations_and_elements_without_geometry_are_skipped():
    route = {"type": "relation", "id": 51, "tags": {"type": "route", "route": "bus"},
             "members": [{"type": "way", "ref": 1, "role": "", "geometry": _line(*SQUARE)}]}
    untyped = {"type": "relation", "id": 52, "tags": {"building": "yes"},
               "members": [{"type": "way", "ref": 1, "role": "outer", "geometry": _line(*SQUARE)}]}
    tags_only = {"type": "way", "id": 53, "tags": {"building": "yes"}}  # `out tags;` without geom
    centre_only = {"type": "way", "id": 54, "tags": {"building": "yes"}, "center": _pt(0.5, 0.5)}
    one_point = {"type": "way", "id": 55, "tags": {"highway": "path"}, "geometry": _line((0, 0))}
    assert osm.features({"elements": [route, untyped, tags_only, centre_only, one_point]}) == []


def test_nodes_cut_off_by_a_bounding_box_are_skipped():
    # `out geom(bbox)` writes null for the nodes outside the box
    way = {"type": "way", "id": 61, "tags": {"highway": "service"},
           "geometry": [None, _pt(0.0, 0.0), _pt(1.0, 0.0), None]}
    (f,) = osm.features({"elements": [way]})
    assert f["geometry"] == {"type": "LineString", "coordinates": [[0.0, 0.0], [1.0, 0.0]]}


def _quiet(body, **kw):
    """osm.features, failing on any warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return osm.features(body, **kw)


def test_a_building_with_a_node_cut_off_is_dropped_not_drawn_smaller():
    # `out geom(bbox)`: the corner outside the box is null. Skipping it, as
    # for a line, closed the square into a triangle of half its area, a
    # valid polygon that is wrong
    nodes = _line(*SQUARE)
    cut = {"type": "way", "id": 62, "tags": {"building": "yes"}, "geometry": [*nodes[:2], None, *nodes[3:]]}
    left = [[p["lon"], p["lat"]] for p in cut["geometry"] if p]
    assert left[0] == left[-1] and len(left) == 4  # what is left still closes: that was the trap
    with pytest.warns(UserWarning, match=r"1 area\(s\) have nodes missing.*\(way/62\).*out geom\(bbox\)"):
        assert osm.features({"elements": [cut, CLOSED_WAY]}) == osm.features({"elements": [CLOSED_WAY]})
    # as_polygon decides what an area is here too
    with pytest.warns(UserWarning, match="way/62"):
        assert osm.features([cut], as_polygon=lambda tags: "building" in tags) == []
    (line,) = _quiet([cut], as_polygon=False)  # asked for as a line, it is a line of the nodes that are there
    assert line["geometry"] == {"type": "LineString", "coordinates": left}


def test_a_ring_whose_closing_node_is_cut_off_is_known_by_its_node_ids():
    # The node a closed way starts and ends on is outside the box: what is
    # left does not close. `out geom;` prints the node ids, which still say
    # it is a ring; `out tags geom;` does not, and the way then cannot be
    # told from an open one (a stream crossing the box looks the same)
    nodes = _line(*SQUARE)
    geometry = [None, *nodes[1:4], None]
    with_ids = {"type": "way", "id": 63, "tags": {"leisure": "park"}, "nodes": [1, 2, 3, 4, 1], "geometry": geometry}
    with pytest.warns(UserWarning, match=r"\(way/63\)"):
        assert osm.features([with_ids]) == []
    without_ids = {"type": "way", "id": 64, "tags": {"leisure": "park"}, "geometry": geometry}
    (f,) = _quiet([without_ids])
    assert f["geometry"] == {"type": "LineString", "coordinates": [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]}
    # nothing of an area inside the box but one node: still reported, not silently gone
    speck = {"type": "way", "id": 65, "tags": {"building": "yes"}, "nodes": [1, 2, 3, 4, 1],
             "geometry": [None, nodes[1], None, None, None]}
    with pytest.warns(UserWarning, match=r"\(way/65\)"):
        assert osm.features([speck]) == []


def test_lines_with_nodes_cut_off_keep_the_nodes_they_have():
    nodes = _line(*SQUARE)
    cut = [*nodes[:2], None, *nodes[3:]]
    roundabout = {"type": "way", "id": 66, "tags": {"highway": "tertiary", "junction": "roundabout"},
                  "nodes": [1, 2, 3, 4, 1], "geometry": cut}
    stream = {"type": "way", "id": 67, "tags": {"waterway": "stream"}, "nodes": [5, 6, 7, 8],
              "geometry": [None, _pt(0.0, 0.0), _pt(1.0, 0.5), None]}  # area-like by its tags, but not closed
    a, b = _quiet([roundabout, stream])
    assert a["geometry"]["type"] == "LineString" and len(a["geometry"]["coordinates"]) == 4
    assert b["geometry"] == {"type": "LineString", "coordinates": [[0.0, 0.0], [1.0, 0.5]]}
    # ... unless the caller says closed ways are areas
    with pytest.warns(UserWarning, match=r"\(way/66\)"):
        assert [f["id"] for f in osm.features([roundabout, stream], as_polygon=True)] == ["way/67"]


@pytest.mark.parametrize("role", ["outer", "inner", ""])
def test_a_relation_with_a_node_cut_off_in_its_outline_is_dropped(role):
    # A member ring with one corner missing still closed, as a triangle: the
    # relation came out valid and half the size (or with a smaller hole)
    whole = _line((0, 0), (9, 0), (9, 9), (0, 9), (0, 0))
    well = _line((1, 1), (2, 1), (2, 2), (1, 2), (1, 1))
    members = {"outer": whole, "inner": well}
    damaged = "inner" if role == "inner" else "outer"
    ring = members[damaged]
    members[damaged] = [*ring[:2], None, *ring[3:]]
    rel = {"type": "relation", "id": 36, "tags": {"type": "multipolygon", "building": "yes"}, "members": [
        {"type": "way", "ref": 1, "role": role if damaged == "outer" else "outer", "geometry": members["outer"]},
        {"type": "way", "ref": 2, "role": "inner", "geometry": members["inner"]}]}
    with pytest.warns(UserWarning, match=r"1 area\(s\) have nodes missing.*\(relation/36\)"):
        assert osm.features({"elements": [rel, MULTIPOLYGON]}) == osm.features({"elements": [MULTIPOLYGON]})


def test_a_cut_off_member_that_is_not_part_of_the_outline_does_not_matter():
    rel = {"type": "relation", "id": 37, "tags": {"type": "multipolygon", "landuse": "cemetery"}, "members": [
        {"type": "way", "ref": 1, "role": "outer", "geometry": _line(*SQUARE)},
        {"type": "way", "ref": 2, "role": "path", "geometry": [None, _pt(0.5, 0.5), None]}]}
    (f,) = _quiet([rel])
    assert f["geometry"]["type"] == "Polygon" and shape(f["geometry"]).area == 1.0


def test_the_warning_counts_every_area_left_out_and_names_the_first_five():
    nodes = _line(*SQUARE)
    cut = [{"type": "way", "id": 100 + i, "tags": {"building": "yes"}, "geometry": [*nodes[:2], None, *nodes[3:]]}
           for i in range(7)]
    with pytest.warns(UserWarning) as caught:
        assert osm.features([*cut, NODE, OPEN_WAY]) == osm.features([NODE, OPEN_WAY])
    (warning,) = caught
    assert str(warning.message).startswith(
        "7 area(s) have nodes missing from their outline and were left out "
        "(way/100, way/101, way/102, way/103, way/104, ...)")


def test_elements_without_tags_and_a_bare_element_list():
    way = {"type": "way", "id": 71, "geometry": _line((0, 0), (1, 1))}
    (f,) = osm.features([way])  # the element list itself is accepted
    assert f["properties"] == {"osm_type": "way", "osm_id": 71}


def test_feature_collection_and_keep():
    body = {"version": 0.6, "osm3s": {"copyright": "ODbL"}, "elements": [NODE, OPEN_WAY, CLOSED_WAY, MULTIPOLYGON]}
    fc = osm.feature_collection(body)
    assert fc["type"] == "FeatureCollection" and list(fc) == ["type", "features"]
    assert [f["id"] for f in fc["features"]] == ["node/11", "way/21", "way/22", "relation/31"]  # input order
    areas = osm.feature_collection(body, keep=lambda f: f["geometry"]["type"] in ("Polygon", "MultiPolygon"))
    assert sorted(_by_id(areas["features"])) == [22, 31]
    named = osm.feature_collection(body, keep=lambda f: "name" in f["properties"])
    assert sorted(_by_id(named["features"])) == [21, 31]
    # keyword arguments reach features()
    lines = osm.feature_collection(body, keep=lambda f: f["properties"]["osm_type"] == "way", as_polygon=False)
    assert [f["geometry"]["type"] for f in lines["features"]] == ["LineString", "LineString"]
    assert osm.feature_collection({"elements": []}) == {"type": "FeatureCollection", "features": []}


def test_the_input_is_not_modified():
    import copy

    body = {"elements": [NODE, OPEN_WAY, CLOSED_WAY, MULTIPOLYGON]}
    before = copy.deepcopy(body)
    feats = osm.features(body)
    feats[1]["properties"]["name"] = "changed"
    feats[2]["geometry"]["coordinates"][0][0][0] = 99.0
    assert body == before
