"""The context-layer fetches: OpenStreetMap streets, expressways and rail as
line layers (scripts/04h, 04d, 04e), the colour-tag query (04g), and the
property attributes (pixelmedia.property_attrs, scripts/04f).

No network: Overpass, ArcGIS and the NSI API are small fakes in front of
sources.get_with_retry, and data/raw is a temporary folder. The files the
fetches write are also read back by the scene build's own loaders
(scripts/05_build_scene.py), since satisfying those is the point."""

import hashlib
import importlib.util
import json
import math
import re

import pytest
import requests
from shapely.geometry import Point, Polygon, shape

from pixelmedia import datum, facades, privacy, property_attrs, sources
from pixelmedia.projection import REPO_ROOT, local_frame, render_extent_wgs84, render_ground_polygon


def _script(name):
    spec = importlib.util.spec_from_file_location("ctx_" + name.removesuffix(".py"), REPO_ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


streets = _script("04h_fetch_streets.py")
highways = _script("04d_fetch_highways.py")
rail = _script("04e_fetch_rail.py")
osm_tags = _script("04g_fetch_osm.py")
prop_script = _script("04f_fetch_property.py")

# A small area around State Street; no city-limits clip, so no file is needed
CFG = {"name": "t", "bbox_wgs84": [-75.392, 39.917, -75.388, 39.920],
       "camera": {"view_bearing_deg": 54, "elevation_deg": 45, "meters_per_pixel": 0.293, "frame_px": 1024},
       "max_height_m": 30}
CLIPPED = {**CFG, "clip_frames_to_area": True}
BBOX = render_extent_wgs84(CFG)
FRAME = local_frame(CFG)


class _Resp:
    def __init__(self, body):
        self._body = body

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


@pytest.fixture
def raw(tmp_path, monkeypatch):
    """A temporary data/raw; no sleeping."""
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)
    monkeypatch.setattr(sources, "RAW", tmp_path)
    monkeypatch.setattr(sources, "MANIFEST", tmp_path / "MANIFEST.json")
    return tmp_path


_loaded = {}


@pytest.fixture
def build_scene(raw, monkeypatch):
    """scripts/05_build_scene.py reading the temporary data/raw. Loaded on first use, so only the tests
    that go through the scene build depend on that script importing."""
    if "module" not in _loaded:
        _loaded["module"] = _script("05_build_scene.py")
    monkeypatch.setattr(_loaded["module"], "RAW", raw)
    return _loaded["module"]


def _manifest(raw):
    return json.loads((raw / "MANIFEST.json").read_text())


def _read(path):
    return json.loads(path.read_text())


def _files(raw):
    return sorted(p.name for p in raw.iterdir() if p.name != "MANIFEST.lock")


@pytest.fixture
def overpass(monkeypatch):
    """Answer Overpass queries from a list of bodies; returns the queries asked."""

    def install(*bodies):
        bodies, asked = list(bodies), []

        def fake(url, params=None, **kw):
            assert url == sources.OVERPASS and kw.get("post") is True
            asked.append(params["data"])
            return _Resp(bodies.pop(0))

        monkeypatch.setattr(sources, "get_with_retry", fake)
        return asked

    return install


# ---------------------------------------------------------------- Overpass ways -> lines


def _local_way(way_id, tags, *en):
    """An Overpass way (as `out tags geom;` prints it) through local east/north points in metres."""
    lon, lat = FRAME.to_wgs84([p[0] for p in en], [p[1] for p in en])
    return {"type": "way", "id": way_id, "bounds": {"minlat": min(lat), "minlon": min(lon), "maxlat": max(lat),
                                                     "maxlon": max(lon)},
            "tags": tags, "geometry": [{"lat": float(b), "lon": float(a)} for a, b in zip(lon, lat)]}


def _reply(*elements):
    return {"version": 0.6, "generator": "Overpass API", "osm3s": {"timestamp_osm_base": "2026-11-24T08:20:19Z"},
            "elements": list(elements)}


STATE = {"type": "way", "id": 21, "tags": {"highway": "residential", "name": "East State Street", "oneway": "yes",
                                            "tiger:cfcc": "A41"},
         "geometry": [{"lat": 39.918, "lon": -75.39}, {"lat": 39.9179, "lon": -75.389},
                      {"lat": 39.9178, "lon": -75.388}]}
LOOP = {"type": "way", "id": 22, "tags": {"highway": "service", "service": "driveway"},
        "geometry": [{"lat": 0.0, "lon": 0.0}, {"lat": 0.0, "lon": 1.0}, {"lat": 1.0, "lon": 1.0},
                     {"lat": 0.0, "lon": 0.0}]}
PLAZA = {"type": "way", "id": 23, "tags": {"highway": "pedestrian", "area": "yes"}, "geometry": LOOP["geometry"]}
PLANNED = {"type": "way", "id": 24, "tags": {"highway": "proposed", "proposed": "residential"},
           "geometry": STATE["geometry"]}
STUB = {"type": "way", "id": 25, "tags": {"highway": "footway"}, "geometry": [{"lat": 39.918, "lon": -75.39}]}
NODE = {"type": "node", "id": 26, "lat": 39.918, "lon": -75.39, "tags": {"highway": "crossing"}}
RELATION = {"type": "relation", "id": 27, "tags": {"type": "route", "route": "bus"}}


def test_street_classes_are_what_a_car_a_bus_or_a_walker_can_use():
    for value in ("motorway", "trunk_link", "primary", "residential", "living_street", "unclassified", "service",
                  "track", "busway", "pedestrian", "footway", "path", "steps", "cycleway"):
        assert value in streets.STREET_CLASSES
    # not built yet, or not a way to travel along
    for value in ("proposed", "construction", "platform", "corridor", "rest_area", "services", "raceway",
                  "elevator", "bus_stop"):
        assert value not in streets.STREET_CLASSES
    assert len(set(streets.STREET_CLASSES)) == len(streets.STREET_CLASSES)
    assert streets.STREET_CLASSES == streets.ROADS + streets.ACCESS + streets.FOOT
    # ROADS is what a building's front faces: no driveways, no sidewalks
    assert not {"service", "track", "footway", "path", "steps"} & set(streets.ROADS)


def test_ways_query_asks_for_exact_values_in_overpass_box_order():
    q = streets.ways_query("railway", ("rail", "tram"), [-75.4, 39.9, -75.3, 40.0])
    # anchored, so "rail" does not also take "light_rail" or "monorail"; south,west,north,east
    assert q == '[out:json][timeout:180];way["railway"~"^(rail|tram)$"](39.9,-75.4,40.0,-75.3);out tags geom;'


def test_overpass_way_becomes_a_linestring_with_what_the_scene_build_reads():
    features, left_out = streets.line_features(_reply(STATE, LOOP, PLAZA, PLANNED, STUB, NODE, RELATION),
                                               streets.street_properties)
    assert features[0] == {
        "type": "Feature", "id": "way/21",
        "geometry": {"type": "LineString", "coordinates": [[-75.39, 39.918], [-75.389, 39.9179], [-75.388, 39.9178]]},
        "properties": {"highway": "residential", "name": "East State Street", "osm_id": 21},
    }
    # a closed way is a line too (a loop of driveway is not an area); no name is null, not a missing key
    assert features[1]["geometry"]["type"] == "LineString" and len(features[1]["geometry"]["coordinates"]) == 4
    assert features[1]["properties"] == {"highway": "service", "name": None, "osm_id": 22}
    # left out: the square drawn as an outline, the street that is only planned, the way with one node.
    # The node and the relation are not ways at all
    assert [f["id"] for f in features] == ["way/21", "way/22"] and left_out == 3
    assert all(len(pos) == 2 for f in features for pos in f["geometry"]["coordinates"])  # 05 unpacks lon, lat
    # Whatever a way's tags say, it comes out as a line: the scene build reads .coords, which a
    # polygon does not have
    (outline,), _ = streets.line_features(_reply(PLAZA), lambda tags: {"highway": tags["highway"]})
    assert outline["geometry"]["type"] == "LineString" and outline["properties"] == {"highway": "pedestrian",
                                                                                     "osm_id": 23}


def test_highway_class_is_what_highway_mask_reads():
    assert highways.HIGHWAY_CLASS == {"motorway": 1, "trunk": 1, "motorway_link": 9, "trunk_link": 9}
    assert highways.highway_properties({"highway": "motorway", "name": "Media Bypass", "ref": "US 1"}) == {
        "class": 1, "highway": "motorway", "name": "Media Bypass"}
    assert highways.highway_properties({"highway": "trunk"}) == {"class": 1, "highway": "trunk", "name": None}
    for link in ("motorway_link", "trunk_link"):
        assert highways.highway_properties({"highway": link})["class"] == 9
    # highway_mask compares with the integer 1; "1" would silently get the ramp width
    assert all(type(c) is int for c in highways.HIGHWAY_CLASS.values())
    for other in ("primary", "primary_link", "residential", "service", "construction", None):
        assert highways.highway_properties({"highway": other}) is None
    assert highways.highway_properties({}) is None


def test_rail_keeps_surface_track_only():
    assert rail.RAILWAYS == ("rail", "light_rail", "tram")
    assert rail.rail_properties({"railway": "tram", "name": "Media Line", "operator": "SEPTA"}) == {
        "railway": "tram", "name": "Media Line"}
    assert rail.rail_properties({"railway": "rail", "service": "yard"}) == {"railway": "rail", "name": None}
    for other in ("subway", "abandoned", "disused", "platform", "monorail"):
        assert rail.rail_properties({"railway": other}) is None


def test_highways_fetch_keeps_the_reply_and_writes_classed_lines(raw, overpass, monkeypatch, build_scene):
    mainline = _local_way(1, {"highway": "motorway", "name": "Media Bypass", "ref": "US 1", "lanes": "2"},
                          (0, 0), (100, 0))
    other_way = _local_way(2, {"highway": "trunk"}, (0, 40), (100, 40))
    ramp = _local_way(3, {"highway": "motorway_link"}, (0, 200), (60, 200))
    body = _reply(mainline, other_way, ramp)
    asked = overpass(body)
    monkeypatch.setattr(highways, "load_config", lambda: CFG)
    highways.main()

    west, south, east, north = BBOX
    assert asked == ['[out:json][timeout:180];way["highway"~"^(motorway|trunk|motorway_link|trunk_link)$"]'
                     f"({south},{west},{north},{east});out tags geom;"]
    assert _files(raw) == ["MANIFEST.json", "t_highways.geojson", "t_highways_overpass.json"]
    assert _read(raw / "t_highways_overpass.json") == body  # the reply as received, every tag
    lines = _read(raw / "t_highways.geojson")
    assert lines["type"] == "FeatureCollection"
    assert [f["properties"] for f in lines["features"]] == [
        {"class": 1, "highway": "motorway", "name": "Media Bypass", "osm_id": 1},
        {"class": 1, "highway": "trunk", "name": None, "osm_id": 2},
        {"class": 9, "highway": "motorway_link", "name": None, "osm_id": 3},
    ]
    assert lines["features"][0]["geometry"] == {
        "type": "LineString", "coordinates": [[p["lon"], p["lat"]] for p in mainline["geometry"]]}

    manifest = _manifest(raw)
    source, entry = manifest["t_highways_overpass.json"], manifest["t_highways.geojson"]
    assert source["feature_count"] == 3 and source["query"] == asked[0]
    assert entry["derived_from"] == {
        "file": "t_highways_overpass.json",
        "sha256": hashlib.sha256((raw / "t_highways_overpass.json").read_bytes()).hexdigest()}
    assert entry["query"] == asked[0] and entry["query_url"] == sources.OVERPASS
    assert entry["bbox_wgs84"] == BBOX and entry["feature_count"] == 3 and entry["ways_left_out"] == 0
    assert entry["counts_by_class"] == {"1": 2, "9": 1}
    assert entry["osm_base"] == "2026-11-24T08:20:19Z"
    assert "04d_fetch_highways.py" in entry["conversion"] and "not shifted" in entry["coordinates"]
    for e in (source, entry):
        assert "ODbL" in e["license"] and e["credit"] == "© OpenStreetMap contributors"

    # The scene build's own mask: 14 m each side of a mainline, 7 m of a ramp
    mask = build_scene.highway_mask(CFG, FRAME)
    assert len(mask) == 3
    for poly, (length, width) in zip(mask, [(100, 14), (100, 14), (60, 7)]):
        assert poly.area == pytest.approx(2 * width * length + math.pi * width**2, rel=0.01)
    assert mask[0].contains(Point(50, 13.5)) and not mask[0].contains(Point(50, 14.5))
    assert mask[2].contains(Point(30, 206.5)) and not mask[2].contains(Point(30, 207.5))


def test_lines_are_fetched_and_derived_once(raw, overpass, monkeypatch):
    asked = overpass(_reply(_local_way(1, {"highway": "motorway"}, (0, 0), (100, 0))))
    monkeypatch.setattr(highways, "load_config", lambda: CFG)
    highways.main()
    before = {name: (raw / name).stat().st_mtime_ns for name in _files(raw)}
    highways.main()  # the fake has no second reply: asking again would fail
    assert len(asked) == 1
    assert {name: (raw / name).stat().st_mtime_ns for name in _files(raw)} == before


def test_a_reply_fetched_with_another_query_is_refused(raw, overpass, monkeypatch):
    overpass(_reply(_local_way(1, {"highway": "motorway"}, (0, 0), (100, 0))))
    monkeypatch.setattr(highways, "load_config", lambda: CFG)
    highways.main()
    (raw / "t_highways.geojson").unlink()
    # The class list changed after the reply was fetched: deriving from the old reply would silently
    # miss the new class
    monkeypatch.setitem(highways.HIGHWAY_CLASS, "primary", 1)
    with pytest.raises(SystemExit, match="was fetched with another query"):
        highways.main()
    assert not (raw / "t_highways.geojson").exists()


def test_lines_derived_from_another_reply_are_refused(raw, overpass, monkeypatch):
    overpass(_reply(_local_way(1, {"highway": "motorway"}, (0, 0), (100, 0))))
    monkeypatch.setattr(highways, "load_config", lambda: CFG)
    highways.main()
    # The reply was deleted and fetched again (OpenStreetMap had changed), the lines were not
    (raw / "t_highways_overpass.json").write_text(json.dumps(_reply()))
    with pytest.raises(SystemExit, match="derived from another copy"):
        highways.main()


def test_an_area_without_expressways_gets_an_empty_file(raw, overpass, monkeypatch, build_scene):
    overpass(_reply())
    monkeypatch.setattr(highways, "load_config", lambda: CFG)
    highways.main()
    assert _read(raw / "t_highways.geojson") == {"type": "FeatureCollection", "features": []}
    entry = _manifest(raw)["t_highways.geojson"]
    assert entry["feature_count"] == 0 and entry["counts_by_class"] == {}
    # "there are none" (an empty mask), not "never fetched" (None, which makes 05 print a warning)
    assert build_scene.highway_mask(CFG, FRAME) == []
    (raw / "t_highways.geojson").unlink()
    assert build_scene.highway_mask(CFG, FRAME) is None


def test_rail_file_alone_satisfies_the_rail_mask(raw, overpass, monkeypatch, build_scene):
    main_track = _local_way(1, {"railway": "rail", "name": "West Chester Line", "usage": "main"}, (0, 0), (200, 0))
    trolley = _local_way(2, {"railway": "tram", "name": "Media Line"}, (0, 100), (80, 100))
    yard = _local_way(3, {"railway": "rail", "service": "yard"}, (0, 8), (50, 8))
    asked = overpass(_reply(main_track, trolley, yard))
    monkeypatch.setattr(rail, "load_config", lambda: CFG)
    assert build_scene.rail_mask(CFG, FRAME) is None  # nothing fetched yet
    rail.main()
    assert 'way["railway"~"^(rail|light_rail|tram)$"]' in asked[0]
    assert _files(raw) == ["MANIFEST.json", "t_rail.geojson", "t_rail_overpass.json"]  # no t_rail_el.geojson
    assert [f["properties"] for f in _read(raw / "t_rail.geojson")["features"]] == [
        {"railway": "rail", "name": "West Chester Line", "osm_id": 1},
        {"railway": "tram", "name": "Media Line", "osm_id": 2},
        {"railway": "rail", "name": None, "osm_id": 3},
    ]
    assert _manifest(raw)["t_rail.geojson"]["counts_by_railway"] == {"rail": 2, "tram": 1}
    mask = build_scene.rail_mask(CFG, FRAME)  # 5 m each side of every track
    assert len(mask) == 3
    assert mask[0].area == pytest.approx(2 * 5 * 200 + math.pi * 25, rel=0.01)
    assert mask[1].contains(Point(40, 104.5)) and not mask[1].contains(Point(40, 105.5))


def test_streets_file_feeds_load_streets_and_front_dirs(raw, overpass, monkeypatch, build_scene):
    street = _local_way(1, {"highway": "residential", "name": "East State Street"}, (-50, -5), (60, -5))
    driveway = _local_way(2, {"highway": "service", "service": "driveway"}, (14, -5), (14, 30))
    sidewalk = _local_way(3, {"highway": "footway", "footway": "sidewalk"}, (-50, 2), (60, 2))
    asked = overpass(_reply(street, driveway, sidewalk, _local_way(4, {"highway": "construction"}, (0, 50), (9, 50))))
    monkeypatch.setattr(streets, "load_config", lambda: CFG)
    streets.main()
    assert f'way["highway"~"^({"|".join(streets.STREET_CLASSES)})$"]' in asked[0] and "construction" not in asked[0]
    features = _read(raw / "t_streets.geojson")["features"]
    assert [f["properties"] for f in features] == [
        {"highway": "residential", "name": "East State Street", "osm_id": 1},
        {"highway": "service", "name": None, "osm_id": 2},
        {"highway": "footway", "name": None, "osm_id": 3},
    ]
    entry = _manifest(raw)["t_streets.geojson"]
    assert entry["counts_by_highway"] == {"footway": 1, "residential": 1, "service": 1} and entry["ways_left_out"] == 1

    lines = build_scene.load_streets(CFG, FRAME)  # geometry only, in local metres
    assert len(lines) == 3
    assert list(lines[0].coords) == [pytest.approx((-50, -5), abs=1e-6), pytest.approx((60, -5), abs=1e-6)]
    # A house 10 m back from the street, with the driveway 4 m from its east wall
    house = Polygon([(0, 5), (10, 5), (10, 15), (0, 15)])
    by_class = {f["properties"]["highway"]: line for f, line in zip(features, lines)}
    assert facades.front_dirs(house, [by_class["residential"]]) == [(0.0, -1.0)]  # it faces the street
    # ... but with every line in the file the driveway joins in as a second "street front": a reader that
    # wants fronts has to keep the ROADS classes only (the file carries `highway` for that)
    assert facades.front_dirs(house, lines) == [(0.0, -1.0), (1.0, 0.0)]
    roads = [line for f, line in zip(features, lines) if f["properties"]["highway"] in streets.ROADS]
    assert facades.front_dirs(house, roads) == [(0.0, -1.0)]


# ---------------------------------------------------------------- 04g: buildings with a colour or material tag


def test_colour_query_selects_tagged_buildings_with_their_members():
    q = osm_tags.query([-75.4, 39.9, -75.3, 40.0])
    box = "(39.9,-75.4,40.0,-75.3)"
    selectors = [f'{kind}["{tag}"]{box};' for kind in ('way["building"]', 'way["building:part"]',
                                                         'relation["building"]', 'relation["building:part"]')
                 for tag in ("building:colour", "building:material")]
    assert q == f'[out:json][timeout:180];({"".join(selectors)});out geom;'
    assert "out tags geom" not in q  # that prints relations without the members load_osm needs


RING = [{"lat": 39.9190, "lon": -75.3900}, {"lat": 39.9190, "lon": -75.3895}, {"lat": 39.9194, "lon": -75.3895},
        {"lat": 39.9194, "lon": -75.3900}, {"lat": 39.9190, "lon": -75.3900}]
COURTHOUSE_TAGS = {"type": "multipolygon", "building": "yes", "building:colour": "#d8d0c0"}


def test_no_tagged_building_is_an_empty_file_not_an_error(raw, overpass, monkeypatch, build_scene):
    asked = overpass({"version": 0.6, "elements": []})
    monkeypatch.setattr(osm_tags, "load_config", lambda: CFG)
    osm_tags.main()
    assert asked == [osm_tags.query(BBOX)]
    assert _read(raw / "t_osm.json")["elements"] == []
    entry = _manifest(raw)["t_osm.json"]
    assert entry["feature_count"] == 0 and entry["credit"] == "© OpenStreetMap contributors"
    assert build_scene.load_osm(CFG, FRAME) == []


def test_a_tagged_relation_needs_its_members_to_reach_the_facades(raw, build_scene):
    # What `out geom;` returns for a multipolygon: the member ways with their coordinates
    with_members = {"type": "relation", "id": 2816554, "tags": COURTHOUSE_TAGS,
                    "members": [{"type": "way", "ref": 1, "role": "outer", "geometry": RING}]}
    (raw / "t_osm.json").write_text(json.dumps({"elements": [with_members]}))
    (item,) = build_scene.load_osm(CFG, FRAME)
    assert item["tags"]["building:colour"] == "#d8d0c0" and item["geom"].area == pytest.approx(42.7 * 44.4, rel=0.02)
    # What `out tags geom;` returns: tags and bounds only, so the scene build has no outline to match
    without = {"type": "relation", "id": 2816554, "tags": COURTHOUSE_TAGS,
               "bounds": {"minlat": 39.9190, "minlon": -75.3900, "maxlat": 39.9194, "maxlon": -75.3895}}
    (raw / "t_osm.json").write_text(json.dumps({"elements": [without]}))
    assert build_scene.load_osm(CFG, FRAME) == []


# ---------------------------------------------------------------- property attributes: field lists


def test_field_lists_are_the_physical_fields_and_nothing_else():
    assert property_attrs.LANDUSE_FIELDS == ("objectid", "lu23cat", "lu23catn", "lu23sub", "lu23subn", "lu23dev",
                                             "mixeduse", "mun_name", "acres")
    assert property_attrs.NSI_FIELDS == (
        "fd_id", "bid", "occtype", "st_damcat", "bldgtype", "found_type", "found_ht", "num_story", "sqft",
        "bldheight", "ftprntid", "ftprntsrc", "ftprntsqft", "usastrucid", "source", "med_yr_blt", "resunits",
        "ground_elv")
    assert property_attrs.USA_STRUCTURES_FIELDS == (
        "BUILD_ID", "OCC_CLS", "PRIM_OCC", "SEC_OCC", "OUTBLDG", "HEIGHT", "SQMETERS", "SOURCE", "IMAGE_DATE",
        "PROD_DATE", "VAL_METHOD", "B_CODE", "UUID")
    # district, district name, label, municipality, the two categories, and the layer's id
    assert property_attrs.ZONING_FIELDS == ("OBJECTID_1", "Zoning_Dis", "Legend_Inf", "LABEL", "MUNI_NAME",
                                            "OVERALL_CA", "Group_Cate")
    for fields in (property_attrs.LANDUSE_FIELDS, property_attrs.ZONING_FIELDS, property_attrs.NSI_FIELDS,
                   property_attrs.USA_STRUCTURES_FIELDS):
        assert privacy.forbidden(fields) == [] and "*" not in fields
    # the editor fields of PASDA's zoning copy, cut to ten characters by the shapefile
    assert not {"created_us", "last_edite"} & {f.lower() for f in property_attrs.ZONING_FIELDS}


# ---------------------------------------------------------------- property attributes: the ArcGIS layers


def _square(lon, lat, props, fid=None, d=0.0002):
    ring = [[lon - d, lat - d], [lon + d, lat - d], [lon + d, lat + d], [lon - d, lat + d], [lon - d, lat - d]]
    f = {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]}, "properties": dict(props)}
    if fid is not None:
        f["id"] = fid
    return f


class _Layer:
    """Stands in for sources.get_with_retry in front of one ArcGIS layer: one page of features in the
    spatial reference asked for, the count, and "<field> > N" for paging by object id."""

    def __init__(self, features):
        self.features, self.requests = features, []

    @property
    def pages(self):
        return [r for r in self.requests if "returnCountOnly" not in r[1]]

    def __call__(self, url, params=None, **kw):
        p = dict(params or {})
        self.requests.append((url, p, kw))
        rows = list(self.features)
        after = re.search(r"(\w+) > (-?\d+)", p["where"])
        if after:
            rows = [f for f in rows if f["properties"][after.group(1)] > int(after.group(2))]
        if p.get("returnCountOnly") == "true":
            return _Resp({"count": len(rows)})
        body = {"type": "FeatureCollection", "features": rows}
        if str(p["outSR"]) != "4326":
            crs = f"EPSG:{p['outSR']}"
            body["crs"] = {"type": "name", "properties": {"name": crs}}
            body["features"] = [{**f, "geometry": {"type": "Polygon", "coordinates": [
                [list(datum.from_lonlat(x, y, crs)) for x, y in f["geometry"]["coordinates"][0]]]}} for f in rows]
        return _Resp(body)


@pytest.fixture
def layer(monkeypatch):
    def install(features):
        fake = _Layer(features)
        monkeypatch.setattr(sources, "get_with_retry", fake)
        return fake

    return install


LANDUSE_ROW = {"objectid": 1001, "lu23cat": "01", "lu23catn": "Residential", "lu23sub": "01000",
               "lu23subn": "Residential: Single-Family Detached", "lu23dev": "Residential", "mixeduse": "N",
               "mun_name": "Media Borough", "acres": 0.5}
ZONING_ROW = {"OBJECTID_1": 306, "Zoning_Dis": "25-ROA", "Legend_Inf": "ROA - Retail, Office, Apartment District",
              "LABEL": "ROA", "MUNI_NAME": "Media Borough", "OVERALL_CA": "APARTMENT/OFFICE", "Group_Cate": " "}
STRUCTURE_ROW = {"BUILD_ID": 10000001, "OCC_CLS": "Residential", "PRIM_OCC": "Multi - Family Dwelling",
                 "SEC_OCC": None, "OUTBLDG": None, "HEIGHT": None, "SQMETERS": 150.25, "SOURCE": "ORNL",
                 "IMAGE_DATE": 1672531200000, "PROD_DATE": 1735689600000, "VAL_METHOD": "Manual", "B_CODE": None,
                 "UUID": "00000000-0000-4000-8000-000000000001"}


def _lonlat(feature):
    return feature["geometry"]["coordinates"][0][0]


def test_landuse_fetch_names_its_fields_and_unprojects_state_plane_feet(raw, layer):
    fake = layer([_square(-75.39, 39.9185, LANDUSE_ROW, fid=1001)])
    out = property_attrs.fetch_landuse(CFG)
    assert out == raw / "t_landuse.geojson"
    url, page, _ = fake.pages[0]
    assert url == "https://arcgis.dvrpc.org/portal/rest/services/planning/dvrpc_landuse_2023/FeatureServer/0/query"
    assert page["outFields"] == "objectid,lu23cat,lu23catn,lu23sub,lu23subn,lu23dev,mixeduse,mun_name,acres"
    # NAD83 state-plane feet from the server, lon/lat made here: never the server's own outSR=4326
    assert page["outSR"] == 6565 and page["where"] == "(1=1) AND objectid > -1"
    (f,) = _read(out)["features"]
    assert f["properties"] == LANDUSE_ROW and f["id"] == 1001
    assert _lonlat(f) == pytest.approx([-75.3902, 39.9183], abs=1e-7)  # back where it was, to a centimetre
    entry = _manifest(raw)["t_landuse.geojson"]
    assert entry["out_sr"] == 6565 and "no datum transformation" in entry["coordinates"]
    assert entry["count_check"] == "warn" and "clip" in entry and entry["feature_count"] == 1
    assert "credit DVRPC as the source" in entry["license"]
    assert entry["credit"] == "Delaware Valley Regional Planning Commission (DVRPC)"


def test_zoning_fetch_names_its_fields_on_the_pasda_copy(raw, layer):
    fake = layer([_square(-75.39, 39.9185, ZONING_ROW, fid=306)])
    out = property_attrs.fetch_zoning(CFG)
    url, page, _ = fake.pages[0]
    assert url == "https://mapservices.pasda.psu.edu/server/rest/services/pasda/DelawareCounty/MapServer/5/query"
    assert "delcopa" not in url  # the county's own server states no licence
    assert page["outFields"] == "OBJECTID_1,Zoning_Dis,Legend_Inf,LABEL,MUNI_NAME,OVERALL_CA,Group_Cate"
    assert page["outSR"] == 6565 and page["orderByFields"] == "OBJECTID_1"
    (f,) = _read(out)["features"]
    assert f["properties"] == ZONING_ROW and _lonlat(f) == pytest.approx([-75.3902, 39.9183], abs=1e-7)
    entry = _manifest(raw)["t_zoning.geojson"]
    assert "Use_Constraints: None" in entry["license"]
    assert entry["credit"] == "Delaware County, Pennsylvania, via PASDA"
    assert "count_check" not in entry  # strict: the count has to equal what was downloaded


def test_usa_structures_fetch_names_its_fields_and_keeps_the_servers_lonlat(raw, layer):
    fake = layer([_square(-75.39, 39.9185, STRUCTURE_ROW)])  # no feature id, like the real server
    out = property_attrs.fetch_usa_structures(CFG)
    url, page, _ = fake.pages[0]
    assert url == ("https://services2.arcgis.com/FiaPA4ga0iQKduv3/arcgis/rest/services/USA_Structures_View/"
                   "FeatureServer/0/query")
    assert page["outFields"] == ("BUILD_ID,OCC_CLS,PRIM_OCC,SEC_OCC,OUTBLDG,HEIGHT,SQMETERS,SOURCE,IMAGE_DATE,"
                                 "PROD_DATE,VAL_METHOD,B_CODE,UUID")
    assert page["outSR"] == 4326 and page["orderByFields"] == "OBJECTID"
    (f,) = _read(out)["features"]
    assert f["properties"] == STRUCTURE_ROW and _lonlat(f) == pytest.approx([-75.3902, 39.9183], abs=1e-12)
    entry = _manifest(raw)["t_structures_usa.geojson"]
    assert "CC BY 4.0" in entry["license"]
    assert entry["credit"] == "USA Structures: ORNL; FEMA Geospatial Response Office"
    assert "out_sr" not in entry and "coordinates" not in entry


def test_the_same_structure_arriving_twice_is_refused(raw, layer):
    # USA Structures' GeoJSON has no feature id, so the fetch is told that BUILD_ID is what identifies a
    # building; pages that overlap must not write the same outline twice
    layer([_square(-75.39, 39.9185, STRUCTURE_ROW), _square(-75.39, 39.9185, STRUCTURE_ROW)])
    with pytest.raises(RuntimeError, match="10000001 was returned twice"):
        property_attrs.fetch_usa_structures(CFG)
    assert _files(raw) == []


def test_a_clipped_area_is_queried_by_its_ground_polygon(raw, layer):
    ground = render_ground_polygon(CLIPPED)
    inside = ground.representative_point()
    west, south, east, north = ground.bounds
    # in the corner of the bounding box, 30 m and more outside the ground the frames see
    assert ground.distance(Point(west + 0.0004, south + 0.0004)) > 0.0003
    fake = layer([_square(inside.x, inside.y, LANDUSE_ROW, fid=1001),
                  _square(west + 0.0004, south + 0.0004, {**LANDUSE_ROW, "objectid": 1002}, fid=1002, d=0.0001)])
    out = property_attrs.fetch_landuse(CLIPPED)
    url, page, kw = fake.pages[0]
    assert kw == {"post": True} and page["geometryType"] == "esriGeometryPolygon"
    assert json.loads(page["geometry"])["spatialReference"] == {"wkid": 4326}
    # the DVRPC server returns features outside what was asked; the corner one is dropped here
    assert [f["id"] for f in _read(out)["features"]] == [1001]
    entry = _manifest(raw)["t_landuse.geojson"]
    assert entry["feature_count"] == 1 and entry["downloaded_count"] == 2 and entry["bbox_wgs84"] == list(ground.bounds)


@pytest.mark.parametrize("fetch, row, name", [
    (property_attrs.fetch_landuse, {**LANDUSE_ROW, "co_name": "Delaware"}, "t_landuse.geojson"),
    # the layer's link to the ordinance and its free-text source note: harmless, but not asked for
    (property_attrs.fetch_zoning, {**ZONING_ROW, "Zoning_Cod": "https://example.test/ordinance", "Source": "x"},
     "t_zoning.geojson"),
    (property_attrs.fetch_usa_structures, {**STRUCTURE_ROW, "REMARKS": "free text"}, "t_structures_usa.geojson"),
])
def test_a_field_that_was_not_asked_for_is_not_kept(raw, layer, fetch, row, name):
    # None of these names is on the forbidden list (privacy matches names it knows), so the download
    # itself goes through; the field list is what refuses the file
    assert privacy.forbidden(row) == []
    layer([_square(-75.39, 39.9185, row, fid=1)])
    with pytest.raises(RuntimeError, match="fields that were not asked for"):
        fetch(CFG)
    assert not (raw / name).exists() and not list(raw.glob("*.part"))


def test_a_file_from_an_earlier_run_with_an_unexpected_field_stops_the_fetch_but_stays(raw, layer):
    fake = layer([_square(-75.39, 39.9185, ZONING_ROW, fid=306)])
    out = property_attrs.fetch_zoning(CFG)
    asked = len(fake.requests)
    data = _read(out)
    data["features"][0]["properties"]["last_edite"] = "jdoe"
    out.write_text(json.dumps(data))  # as if an earlier version of the fetch had asked for it
    with pytest.raises(RuntimeError, match=r"last_edite.*Delete it to fetch it again"):
        property_attrs.fetch_zoning(CFG)
    assert out.exists() and len(fake.requests) == asked  # not ours to delete; nothing was asked again


@pytest.mark.parametrize("fetch, row, name", [
    (property_attrs.fetch_usa_structures, {**STRUCTURE_ROW, "PROP_ADDR": "1 W STATE ST"}, "t_structures_usa.geojson"),
    (property_attrs.fetch_usa_structures, {**STRUCTURE_ROW, "POP_MEDIAN": 3}, "t_structures_usa.geojson"),
    (property_attrs.fetch_zoning, {**ZONING_ROW, "last_edited_user": "jdoe"}, "t_zoning.geojson"),
    # the same staff user names as PASDA's layer spells them (cut to ten characters)
    (property_attrs.fetch_zoning, {**ZONING_ROW, "created_us": "x", "last_edite": "jdoe"}, "t_zoning.geojson"),
])
def test_a_forbidden_field_from_the_server_never_reaches_disk(raw, layer, fetch, row, name):
    layer([_square(-75.39, 39.9185, row, fid=1)])
    with pytest.raises(ValueError, match="forbidden"):
        fetch(CFG)
    assert _files(raw) == []


def test_check_fields_ignores_case_and_names_the_extras(tmp_path):
    path = tmp_path / "x.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": None, "properties": {"OBJECTID": 1, "lu23cat": "01"}},
        {"type": "Feature", "geometry": None, "properties": {"OBJECTID": 2, "Shape__Area": 3.5}}]}))
    assert property_attrs.property_names(path) == ["OBJECTID", "Shape__Area", "lu23cat"]
    property_attrs.check_fields(path, ["objectid", "LU23CAT", "shape__area"])  # servers disagree on case
    with pytest.raises(RuntimeError, match=r"\['Shape__Area'\]"):
        property_attrs.check_fields(path, ["objectid", "lu23cat"])
    assert path.exists()


# ---------------------------------------------------------------- property attributes: the NSI


# One structure as the NSI 2026 API returns it: every public field (names from the live reply of
# Nov. 24, 2026; the values here are made up)
NSI_RECORD = {
    "fd_id": 10000002, "bid": "87F60000+000-0-0-0-0", "occtype": "RES1-2SWB", "st_damcat": "RES", "bldgtype": "W",
    "found_type": "B", "found_ht": 2, "num_story": 2, "sqft": 1800, "bldheight": 5.0, "ftprntid": "00000_00001",
    "ftprntsrc": "NGA", "ftprntsqft": 1000, "usastrucid": "0000001", "source": "P", "med_yr_blt": 1950,
    "resunits": 1, "ground_elv": 300.0,
    # everything below must go
    "val_struct": 111111.0, "val_cont": 55555.0, "val_vehic": 27000, "fullrep": 222222.0, "depindex": 0.5,
    "pop2amu65": 3, "pop2amo65": 1, "pop2pmu65": 1, "pop2pmo65": 1, "students": 0, "o65disable": 0.25,
    "u65disable": 0.05, "creprcnt": 12.5, "crerank": 0.4, "novehprob": 0.1, "vehperunit": 1.7, "pctlowclr": 0.5,
    "firmzone": "X", "zone_sub": "AREA OF MINIMAL FLOOD HAZARD", "static_bfe": -9999, "cbfips": "990009999009999",
    "grnd_elv_m": 91.44, "x": -75.39, "y": 39.9185,
}
NSI_DROPPED = sorted(set(NSI_RECORD) - set(property_attrs.NSI_FIELDS))


def _structure(lon, lat, **props):
    return {"type": "Feature", "id": "ignored", "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {**NSI_RECORD, **props}}


def test_nsi_trim_keeps_the_physical_fields_only():
    received = [_structure(-75.39, 39.9185), _structure(-75.3891, 39.9186, fd_id=2)]
    del received[1]["properties"]["found_ht"]
    with pytest.raises(ValueError, match="forbidden"):
        privacy.assert_no_pii(received)  # the reply as it comes is not fit to store
    features, dropped = property_attrs.trim(received, property_attrs.NSI_FIELDS)
    assert [list(f["properties"]) for f in features] == [list(property_attrs.NSI_FIELDS)] * 2
    assert features[0] == {"type": "Feature", "geometry": {"type": "Point", "coordinates": [-75.39, 39.9185]},
                           "properties": {k: NSI_RECORD[k] for k in property_attrs.NSI_FIELDS}}
    assert features[1]["properties"]["fd_id"] == 2 and features[1]["properties"]["found_ht"] is None
    assert dropped == NSI_DROPPED
    # dollar values, people, students, vehicles, flood zones: all named as dropped, none left
    for name in ("val_struct", "val_cont", "val_vehic", "fullrep", "pop2amu65", "pop2pmo65", "students",
                 "u65disable", "vehperunit", "novehprob", "pctlowclr", "firmzone", "zone_sub", "static_bfe"):
        assert name in dropped and name not in json.dumps(features)
    privacy.assert_no_pii(features)
    assert received[0]["properties"]["val_struct"] == 111111.0  # the input is not edited in place


@pytest.mark.parametrize("name", ["val_struct", "pop2amu65", "students", "fullrep", "PROP_ADDR", "owner_name"])
def test_a_forbidden_name_cannot_be_put_on_a_keep_list(name):
    with pytest.raises(ValueError, match="forbidden"):
        property_attrs.trim([_structure(-75.39, 39.9185)], [*property_attrs.NSI_FIELDS, name])


def test_nsi_ring_is_the_closed_box():
    assert property_attrs.nsi_ring([-75.4, 39.9, -75.3, 40.0]) == (
        "-75.4,39.9,-75.4,40.0,-75.3,40.0,-75.3,39.9,-75.4,39.9")


@pytest.fixture
def nsi(monkeypatch):
    def install(body):
        calls = []

        def fake(url, params=None, **kw):
            calls.append((url, dict(params or {}), kw))
            return _Resp(body)

        monkeypatch.setattr(sources, "get_with_retry", fake)
        return calls

    return install


def test_nsi_fetch_writes_trimmed_points_inside_the_ground_polygon(raw, nsi):
    ground = render_ground_polygon(CLIPPED)
    bbox = list(ground.bounds)
    inside = ground.representative_point()
    corner = (bbox[0] + 0.0002, bbox[1] + 0.0002)  # in the box the API is asked for, outside the frames' ground
    assert not ground.covers(Point(corner))
    calls = nsi({"type": "FeatureCollection", "features": [
        _structure(inside.x, inside.y, fd_id=1), _structure(*corner, fd_id=2),
        _structure(inside.x + 0.0001, inside.y, fd_id=3)]})
    out = property_attrs.fetch_nsi(CLIPPED)

    assert out == raw / "t_nsi.geojson" and _files(raw) == ["MANIFEST.json", "t_nsi.geojson"]
    ((url, params, kw),) = calls
    assert url == "https://nsi.sec.usace.army.mil/nsiapi/structures"
    assert params == {"bbox": property_attrs.nsi_ring(bbox), "fmt": "fc"}
    data = _read(out)
    assert [f["properties"]["fd_id"] for f in data["features"]] == [1, 3]
    assert all(list(f["properties"]) == list(property_attrs.NSI_FIELDS) for f in data["features"])
    assert all(list(f) == ["type", "geometry", "properties"] for f in data["features"])
    text = out.read_text()
    for name in NSI_DROPPED:
        assert f'"{name}"' not in text
    assert "111111" not in text and "990009999009999" not in text
    privacy.assert_no_pii(data)

    entry = _manifest(raw)["t_nsi.geojson"]
    assert entry["feature_count"] == 2 and entry["downloaded_count"] == 3 and entry["bbox_wgs84"] == bbox
    assert entry["fields_kept"] == list(property_attrs.NSI_FIELDS) and entry["fields_dropped"] == NSI_DROPPED
    assert entry["query_url"] == f"https://nsi.sec.usace.army.mil/nsiapi/structures?bbox={params['bbox']}&fmt=fc"
    assert "render_ground_polygon" in entry["clip"] and "fields_absent" not in entry
    assert "U.S. federal agency" in entry["license"]
    assert entry["credit"] == "U.S. Army Corps of Engineers, National Structure Inventory 2026"

    # immutable: the second run asks nothing
    assert property_attrs.fetch_nsi(CLIPPED) == out and len(calls) == 1


def test_nsi_fetch_for_an_unclipped_area_keeps_the_whole_box(raw, nsi):
    calls = nsi({"type": "FeatureCollection", "features": [_structure(BBOX[0] + 0.0001, BBOX[1] + 0.0001)]})
    out = property_attrs.fetch_nsi(CFG)
    assert calls[0][1]["bbox"] == property_attrs.nsi_ring(BBOX)
    assert len(_read(out)["features"]) == 1
    entry = _manifest(raw)["t_nsi.geojson"]
    assert "clip" not in entry and entry["feature_count"] == entry["downloaded_count"] == 1


def test_nsi_field_the_api_stopped_sending_is_reported(raw, nsi, capsys):
    structure = _structure(BBOX[0] + 0.0001, BBOX[1] + 0.0001)
    del structure["properties"]["bldheight"]
    nsi({"type": "FeatureCollection", "features": [structure]})
    out = property_attrs.fetch_nsi(CFG)
    assert _read(out)["features"][0]["properties"]["bldheight"] is None
    assert _manifest(raw)["t_nsi.geojson"]["fields_absent"] == ["bldheight"]
    assert "no longer sends ['bldheight']" in capsys.readouterr().out


@pytest.mark.parametrize("body, message", [
    ({"type": "FeatureCollection", "features": []}, "no structures in the reply"),
    ({"message": "Internal Server Error"}, "no structures in the reply"),
    ([], "no structures in the reply"),
    (requests.exceptions.JSONDecodeError("Expecting value", "<html>busy</html>", 0), "not JSON"),
])
def test_nsi_reply_without_structures_writes_nothing(raw, nsi, body, message):
    # An empty file would be skipped as "already downloaded" ever after
    nsi(body)
    with pytest.raises(RuntimeError, match=message):
        property_attrs.fetch_nsi(CFG)
    assert _files(raw) == []


def test_nsi_guard_refuses_what_a_broken_trim_lets_through(raw, nsi, monkeypatch):
    # The keep-list is the first line of defence and the privacy check the second: if the trimming
    # ever stopped trimming, the dollar values and head counts must still not reach the disk
    nsi({"type": "FeatureCollection", "features": [_structure(BBOX[0] + 0.0001, BBOX[1] + 0.0001)]})
    monkeypatch.setattr(property_attrs, "trim", lambda features, keep: (features, []))
    with pytest.raises(ValueError, match="forbidden.*val_struct"):
        property_attrs.fetch_nsi(CFG)
    assert _files(raw) == []


def test_nsi_reply_with_nothing_in_the_area_writes_nothing(raw, nsi):
    ground = render_ground_polygon(CLIPPED)
    nsi({"type": "FeatureCollection", "features": [_structure(ground.bounds[0] + 0.0002, ground.bounds[1] + 0.0002)]})
    with pytest.raises(RuntimeError, match="none of the 1 structures lies in the area"):
        property_attrs.fetch_nsi(CLIPPED)
    assert _files(raw) == []


def test_nsi_file_on_disk_is_checked_before_it_is_reused(raw, nsi):
    calls = nsi({"type": "FeatureCollection", "features": [_structure(BBOX[0] + 0.0001, BBOX[1] + 0.0001)]})
    out = property_attrs.fetch_nsi(CFG)
    data = _read(out)
    data["features"][0]["properties"]["cbfips"] = "990009999009999"
    out.write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match=r"\['cbfips'\]"):
        property_attrs.fetch_nsi(CFG)
    assert len(calls) == 1


# ---------------------------------------------------------------- scripts/04f_fetch_property.py


def test_property_script_runs_the_four_fetches():
    assert [name for name, _ in prop_script.FETCHES] == ["landuse", "zoning", "nsi", "structures_usa"]
    assert [fetch for _, fetch in prop_script.FETCHES] == [
        property_attrs.fetch_landuse, property_attrs.fetch_zoning, property_attrs.fetch_nsi,
        property_attrs.fetch_usa_structures]
    assert not (REPO_ROOT / "scripts" / "04f_fetch_opa.py").exists()  # replaced by 04f_fetch_property.py


def test_one_source_being_down_does_not_stop_the_others(monkeypatch, capsys):
    ran = []

    def down(cfg):
        raise requests.ConnectionError("no route to host")

    def refused(cfg):
        raise SystemExit("t_nsi.geojson was fetched for bbox [...]")

    monkeypatch.setattr(prop_script, "load_config", lambda: CFG)
    monkeypatch.setattr(prop_script, "FETCHES", (("landuse", down), ("zoning", lambda cfg: ran.append("zoning")),
                                                  ("nsi", refused), ("structures_usa", lambda cfg: ran.append("usa"))))
    assert prop_script.main() == 1
    assert ran == ["zoning", "usa"]
    err = capsys.readouterr().err
    assert "t_landuse.geojson: FAILED: ConnectionError: no route to host" in err
    assert "t_nsi.geojson: FAILED: SystemExit" in err and "not fetched: landuse, nsi" in err
    monkeypatch.setattr(prop_script, "FETCHES", (("zoning", lambda cfg: ran.append("again")),))
    assert prop_script.main() == 0


def test_a_structure_polygon_is_still_a_polygon_after_the_round_trip(raw, layer):
    # the unprojected outline keeps its shape and size (a 34 m by 44 m square at this latitude)
    layer([_square(-75.39, 39.9185, ZONING_ROW, fid=306)])
    (f,) = _read(property_attrs.fetch_zoning(CFG))["features"]
    lon, lat = zip(*f["geometry"]["coordinates"][0])
    e, n = FRAME.to_local(lon, lat)
    assert shape(f["geometry"]).is_valid and Polygon(zip(e, n)).area == pytest.approx(34.15 * 44.41, rel=0.01)
