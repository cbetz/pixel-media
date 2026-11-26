"""Property-record facades: the OPA fetch's PII guard, the join, and the
facade spec mapped from real OPA strings."""

import pytest
from shapely.geometry import LineString, Point, Polygon, box

from pixelmedia import facades
from pixelmedia.opa import FORBIDDEN_PATTERNS, OPA_COLUMNS, PWD_COLUMNS, assert_no_pii, check_columns, opa_sql, pwd_sql

BBOX = [-75.150, 39.948, -75.140, 39.952]


# --- PII guard ---------------------------------------------------------------

@pytest.mark.parametrize("col", ["owner_1", "owner_2", "mailing_street", "mailing_address_1", "sale_price", "sale_date",
                                 "taxable_land", "exempt_building", "market_value", "homestead_exemption",
                                 "exterior_condition", "book_and_page", "registry_number", "cross_reference",
                                 "recording_date", "OWNER_1"])
def test_forbidden_columns_are_refused(col):
    with pytest.raises(ValueError, match="forbidden"):
        check_columns(["parcel_number", col])


def test_the_fetch_requests_only_explicit_allowed_columns():
    check_columns(OPA_COLUMNS)
    check_columns(PWD_COLUMNS)
    assert PWD_COLUMNS == ["parcelid", "brt_id"]
    for sql in (opa_sql(BBOX), pwd_sql(BBOX)):
        assert "*" not in sql.split("FROM")[0], "never SELECT *"
        lowered = sql.lower()
        assert not any(p.rstrip("*") in lowered for p in FORBIDDEN_PATTERNS if p != "market_value"), sql
        assert "market_value" not in lowered and "exterior_condition" not in lowered


def test_a_raw_file_with_pii_is_rejected():
    ok = {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": None,
                                                     "properties": {"parcel_number": "1", "location": "1 A ST"}}]}
    assert_no_pii(ok)
    bad = {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": None,
                                                      "properties": {"parcel_number": "1", "owner_1": "SMITH"}}]}
    with pytest.raises(ValueError, match="forbidden"):
        assert_no_pii(bad)


# --- parsing real OPA strings --------------------------------------------------

@pytest.mark.parametrize("desc,kind,stories,material", [
    ("ROW 2 STY MASONRY", "row", 2, "brick"),
    ("ROW B/GAR 2 STY MASONRY", "row", 2, "brick"),
    ("SEMI/DET 2 STY MASONRY", "twin", 2, "brick"),
    ("APT 2-4 UNITS 2 STY MASON", "apartment", 2, "brick"),
    ("IND WAREHOUSE MASONRY", "industrial", None, "brick"),
    ("OFF BLD N/COM W/PKG MASON", "office", None, "brick"),
    ("DET W/GAR 2 STY FRAME", "detached", 2, "frame"),
    ("ROW 3 STY MAS+OTHER", "row", 3, "brick"),
    ("DET 2 STY STONE", "detached", 2, "stone"),
    ("IND WAREHOUSE METAL", "industrial", None, "metal"),
])
def test_building_code_description_is_parsed(desc, kind, stories, material):
    assert facades.parse_building_code(desc) == (kind, stories, material)


@pytest.mark.parametrize("new,old,category,style", [
    ("ROW PORCH FRONT", "ROW 2 STY MASONRY", "SINGLE FAMILY", "row_porch"),
    ("ROW TYPICAL", "ROW 2 STY MASONRY", "SINGLE FAMILY", "row_typical"),
    ("ROW OLD STYLE", "ROW 3 STY MASONRY", "SINGLE FAMILY", "row_typical"),
    ("ROW POST WAR", "ROW B/GAR 2 STY MASONRY", "SINGLE FAMILY", "row_postwar"),
    ("ROW MODERN", "ROW 3 STY MASONRY", "SINGLE FAMILY", "row_modern"),
    ("ROW RIVER ROW", "ROW 2 STY MASONRY", "SINGLE FAMILY", "river_row"),
    ("TWIN CONVENTIONAL", "SEMI/DET 2 STY MASONRY", "SINGLE FAMILY", "twin"),
    ("TWIN POST WAR", "SEMI/DET 2 STY MASONRY", "SINGLE FAMILY", "twin"),
    ("TWIN RANCH", "SEMI/DET 1 STY MASONRY", "SINGLE FAMILY", "twin"),
    ("ROW MIXED-COM/RES", "ROW CONV/APT 3 STY MASON", "MIXED USE", "mixed_storefront"),
    ("APARTMENTS - LOW RISE", "APT 2-4 UNITS 2 STY MASON", "MULTI FAMILY", "apartment_low"),
    ("WAREHOUSE", "IND WAREHOUSE MASONRY", "INDUSTRIAL", "warehouse"),
    ("DOWNTOWN ROW TYPE", "ROW 4 STY MASONRY", "COMMERCIAL", "row_typical"),
    ("RELIGIOUS", "CHURCH MASONRY", "COMMERCIAL", "institutional"),
    ("OFFICE BLDNG - High Rise", "OFF BLD N/COM W/PKG MASON", "COMMERCIAL", "office_tower"),
    (None, "DET W/GAR 2 STY FRAME", "SINGLE FAMILY", "detached"),
    (None, "ROW 2 STY MASONRY", "SINGLE FAMILY", "row_typical"),  # codes 41-47: no new description
    (None, None, None, "other"),
])
def test_style_from_real_codes(new, old, category, style):
    rec = {"building_code_description_new": new, "building_code_description": old,
           "category_code_description": category}
    assert facades.style_of(rec, height_m=10.0) == style


def test_facade_spec_fields():
    rec = {"building_code_description_new": "ROW PORCH FRONT", "building_code_description": "ROW 2 STY MASONRY",
           "category_code_description": "SINGLE FAMILY", "number_stories": 2, "year_built": "1925",
           "general_construction": "A"}
    s = facades.facade_spec(rec, 8.4, box(0, 0, 5, 15), "123")
    assert (s["style"], s["material"], s["stories"]) == ("row_porch", "brick", 2)
    assert s["floor_h"] == pytest.approx(4.2)
    assert s["porch"] and s["cornice"] and not s["storefront"]
    assert all(0 <= c <= 255 for c in s["wall_rgb"] + s["window_rgb"])
    # Stories from height when the record has none (or none at all)
    s2 = facades.facade_spec({**rec, "number_stories": None}, 9.6, box(0, 0, 5, 15), "123")
    assert s2["stories"] == 3 and s2["floor_h"] == pytest.approx(3.2)


def test_mixed_use_gets_a_storefront_and_towers_get_glass():
    mixed = {"building_code_description_new": "ROW MIXED-COM/RES", "building_code_description": "ROW CONV/APT 3 STY MASON",
             "category_code_description": "MIXED USE", "number_stories": 3}
    assert facades.facade_spec(mixed, 11.0, box(0, 0, 6, 18), "1")["storefront"]
    tower = {"building_code_description_new": "OFFICE BLDNG - High Rise", "building_code_description": "OFF BLD N/COM W/PKG MASON",
             "category_code_description": "COMMERCIAL", "number_stories": None, "year_built": "1987"}
    spec = facades.facade_spec(tower, 150.0, box(0, 0, 40, 40), "2")
    assert spec["style"] == "office_tower" and spec["material"] == "glass"
    # An old masonry high-rise stays masonry
    old = {**tower, "year_built": "1931"}
    assert facades.facade_spec(old, 150.0, box(0, 0, 40, 40), "3")["material"] == "brick"


def test_general_construction_is_only_a_weak_fallback():
    rec = {"building_code_description": "STORE 1 STY", "general_construction": "C"}
    assert facades.facade_spec(rec, 4.0, box(0, 0, 8, 10), "1")["material"] == "frame"
    rec = {"building_code_description": "ROW 2 STY MASONRY", "general_construction": "C"}
    assert facades.facade_spec(rec, 8.0, box(0, 0, 5, 15), "1")["material"] == "brick", "the code's material wins"


def test_color_jitter_is_deterministic_per_building():
    rec = {"building_code_description": "ROW 2 STY MASONRY", "building_code_description_new": "ROW TYPICAL"}
    a = facades.facade_spec(rec, 8.0, box(0, 0, 5, 15), "4410")
    b = facades.facade_spec(rec, 8.0, box(0, 0, 5, 15), "4410")
    c = facades.facade_spec(rec, 8.0, box(0, 0, 5, 15), "4411")
    assert a["wall_rgb"] == b["wall_rgb"]
    assert a["wall_rgb"] != c["wall_rgb"], "neighbors in a row differ slightly"
    assert max(abs(x - y) for x, y in zip(a["wall_rgb"], c["wall_rgb"])) <= 40


def test_typology_default_for_unmatched_footprints():
    narrow = facades.facade_spec(None, 9.0, box(0, 0, 5, 16), "1")
    assert narrow["style"] == "row_typical" and narrow["material"] == "brick"
    assert facades.facade_spec(None, 9.0, box(0, 0, 80, 60), "1")["style"] == "warehouse"
    assert facades.facade_spec(None, 80.0, box(0, 0, 40, 40), "1")["style"] == "office_tower"


def test_compact_is_small_and_complete():
    spec = facades.facade_spec(None, 9.0, box(0, 0, 5, 16), "1")
    c = facades.compact(spec)
    assert set(c) == {"s", "w", "g", "f", "p", "b"}
    assert c["s"] == facades.STYLE_IDS["row_typical"]
    assert c["b"] & facades.BAND_CORNICE and not c["b"] & facades.BAND_STOREFRONT


# --- join --------------------------------------------------------------------

def _opa(parcel, location, new, x, y, old="ROW 2 STY MASONRY"):
    return {"parcel_number": parcel, "location": location, "building_code_description_new": new,
            "building_code_description": old, "_pt": Point(x, y)}


def test_join_precedence_parcel_then_address_then_point():
    fps = [
        {"id": 1, "parcel_id_num": "10", "address": "1 A ST", "geom": box(0, 0, 5, 15)},
        {"id": 2, "parcel_id_num": "99", "address": "3 A ST", "geom": box(5, 0, 10, 15)},  # no PWD parcel 99
        {"id": 3, "parcel_id_num": None, "address": "UNKNOWN", "geom": box(10, 0, 15, 15)},
        {"id": 4, "parcel_id_num": None, "address": None, "geom": box(100, 100, 110, 110)},
    ]
    pwd = {"10": "100000001"}
    opa = [
        _opa("100000001", "1 A ST", "ROW TYPICAL", 50, 50),  # parcel match, even though its point is elsewhere
        _opa("100000002", "1 A ST", "ROW PORCH FRONT", 2, 2),  # same address, lower precedence
        _opa("100000003", "3 A ST", "ROW POST WAR", 50, 50),  # address match for footprint 2
        _opa("100000004", "5 A ST", "TWIN CONVENTIONAL", 12, 5),  # inside footprint 3
    ]
    res = facades.join(fps, opa, pwd)
    assert res[1][1] == "parcel" and res[1][0]["building_code_description_new"] == "ROW TYPICAL"
    assert res[2][1] == "address" and res[2][0]["building_code_description_new"] == "ROW POST WAR"
    assert res[3][1] == "point" and res[3][0]["building_code_description_new"] == "TWIN CONVENTIONAL"
    assert res[4] == (None, None)


def test_condo_address_duplicates_take_the_majority_style():
    fps = [{"id": 1, "parcel_id_num": None, "address": "200 N 3RD ST", "geom": box(0, 0, 20, 20)}]
    opa = [_opa(f"88800{i}", "200 N 3RD ST", "APARTMENTS - LOW RISE", 50, 50, "APT 2-4 UNITS 2 STY MASON")
           for i in range(3)] + [_opa("888009", "200 N 3RD ST", "ROW MIXED-COM/RES", 50, 50)]
    rec, how = facades.join(fps, opa, {})[1]
    assert how == "address" and rec["building_code_description_new"] == "APARTMENTS - LOW RISE"


def test_address_ranges_match_their_first_number():
    fps = [{"id": 1, "parcel_id_num": None, "address": "100-16 S INDEPENDENCE MALL W", "geom": box(0, 0, 20, 20)}]
    opa = [_opa("1", "100 S INDEPENDENCE MALL W", "OFFICE BLDNG - High Rise", 50, 50)]
    assert facades.join(fps, opa, {})[1][1] == "address"


@pytest.mark.parametrize("old,height,style", [
    ("RES CONDO 4 STY MASONRY", 14.0, "apartment_low"),
    ("RES CONDO 5+ STY MASONRY", 30.0, "apartment_low"),
    ("RES CONDO 5+ STY MAS+OTH", 120.0, "office_tower"),
])
def test_condos_are_apartments_or_towers(old, height, style):
    # Downtown: most records with no new code are condos (3,234 "RES CONDO 5+
    # STY MASONRY" rows near Independence Hall), and fell through to "other"
    assert facades.style_of({"building_code_description": old}, height) == style
    assert facades.parse_building_code(old)[2] == "brick"


# --- street-facing walls -------------------------------------------------------

def test_front_is_the_wall_facing_the_street():
    from shapely.geometry import LineString

    lot = box(0, 0, 5, 15)  # a rowhouse lot, street along its south (short) side
    street = LineString([(-50, -6), (50, -6)])
    dirs = facades.front_dirs(lot, [street])
    assert len(dirs) == 1 and dirs[0] == pytest.approx((0.0, -1.0), abs=1e-6)
    # An alley behind isn't in the street layer, so the back isn't a front
    corner = facades.front_dirs(box(0, 0, 5, 15), [street, LineString([(11, -50), (11, 50)])])
    assert len(corner) == 2 and (1.0, 0.0) in [tuple(round(v, 6) for v in d) for d in corner]
    assert facades.front_dirs(lot, []) == []
    assert facades.front_dirs(lot, [LineString([(500, 500), (600, 500)])]) == [], "no street nearby"


# --- OSM tags (track 2) ----------------------------------------------------------

@pytest.mark.parametrize("value,rgb", [
    ("#b05030", (176, 80, 48)), ("#fff", (255, 255, 255)), ("tan", (210, 180, 140)), ("Beige", (245, 245, 220)),
    ("light grey", None), ("", None), (None, None), ("#12345", None),
])
def test_osm_colour_parsing(value, rgb):
    assert facades.parse_colour(value) == rgb


@pytest.mark.parametrize("tag,material", [("brick", "brick"), ("stone", "stone"), ("limestone", "stone"),
                                          ("sandstone", "stone"), ("concrete", "stone"), ("glass", "glass"),
                                          ("metal", "metal"), ("wood", "frame"), ("plaster", "stone"), ("vinyl", None)])
def test_osm_material_mapping(tag, material):
    assert facades.osm_material(tag) == material


def _osm(geom, tags, part=False):
    return {"geom": geom, "tags": tags, "part": part}


def test_osm_precedence_part_then_building_then_opa():
    rec = {"building_code_description": "OFF BLD N/COM W/PKG MASON", "building_code_description_new": "OFFICE BLDNG - High Rise",
           "year_built": "1931"}
    tower = box(0, 0, 40, 40)
    building = _osm(box(0, 0, 40, 40), {"building": "yes", "building:colour": "#c8b89a"})
    part = _osm(box(10, 10, 30, 30), {"building:part": "yes", "building:colour": "#203040"}, part=True)
    # The whole tower: the building's colour
    spec = facades.facade_spec(rec, 150.0, tower, "1", osm=facades.osm_match(tower, [building, part]))
    assert spec["wall_rgb"] == [200, 184, 154] and spec["color_source"] == "osm"
    # Its top part (a LiDAR part matching the OSM part): the part's colour
    top = box(11, 11, 29, 29)
    spec = facades.facade_spec(rec, 150.0, top, "1", osm=facades.osm_match(top, [building, part]))
    assert spec["wall_rgb"] == [32, 48, 64]
    # Material only: the material's palette, no roof sampling
    stone = _osm(box(0, 0, 40, 40), {"building": "yes", "building:material": "limestone"})
    spec = facades.facade_spec(rec, 150.0, tower, "1", osm=facades.osm_match(tower, [stone]))
    assert spec["material"] == "stone" and not spec["roof_color"]
    # A small overlap doesn't count
    assert facades.osm_match(tower, [_osm(box(35, 35, 60, 60), {"building:colour": "red"})]) == {}


@pytest.mark.parametrize("old,new,height,stories,roof", [
    ("OFF BLD N/COM W/PKG MASON", "OFFICE BLDNG - High Rise", 150.0, None, True),  # pale stone towers stay pale
    ("RES CONDO 5+ STY MASONRY", None, 40.0, None, True),
    ("APT 2-4 UNITS 2 STY MASON", "APARTMENTS - LOW RISE", 8.0, 2, False),  # low: brick is right
    ("ROW CONV/APT 3 STY MASON", "ROW MIXED-COM/RES", 11.0, 3, False),
    ("ROW CONV/APT 3 STY MASON", "ROW MIXED-COM/RES", 24.0, 6, True),
    ("ROW 4 STY MASONRY", "DOWNTOWN ROW TYPE", 22.0, 4, False),  # rowhouse styles keep brick
])
def test_tall_masonry_buildings_take_their_own_aerial_color(old, new, height, stories, roof):
    # OPA's "MASONRY" covers limestone and terra cotta as well as brick; at
    # City Hall pale towers turned red. Non-rowhouse buildings above 20 m or 4
    # floors with no OSM colour use their own roof colour from the aerial
    rec = {"building_code_description": old, "building_code_description_new": new, "number_stories": stories,
           "year_built": "1930"}
    spec = facades.facade_spec(rec, height, box(0, 0, 30, 30), "1")
    assert spec["roof_color"] is roof
    assert ("u" in facades.compact(spec)) is roof


def test_compact_carries_front_directions():
    spec = facades.facade_spec(None, 9.0, box(0, 0, 5, 16), "1")
    assert "d" not in facades.compact(spec)
    c = facades.compact({**spec, "front": [(0.0, -1.0), (1.0, 0.0)]})
    assert c["d"] == [0.0, -1.0, 1.0, 0.0]
    assert facades.compact({**spec, "front": [(0.0, -1.0)]})["d"] == [0.0, -1.0, 0.0, 0.0]


# --- glass only on evidence -------------------------------------------------------
# Real OPA rows, copied from data/raw/atlas_cityhall_fac_opa.geojson (Oct. 25)
CITY_HALL = {"location": "1400 JOHN F KENNEDY BLVD", "category_code_description": "COMMERCIAL",
             "building_code_description": "OFF BLD N/PKG N/COM MASON",
             "building_code_description_new": "GOV'T MUNICIPAL/STATE/FEDERAL", "year_built": "2015",
             "year_built_estimate": None, "number_stories": None}
COMCAST_CENTER = {"location": "1701 JOHN F KENNEDY BLVD", "category_code_description": "OFFICES",
                  "building_code_description": "OFF BLD N/COM W/PKG MASON",
                  "building_code_description_new": "OFFICE BLDNG - High Rise", "year_built": "2007",
                  "year_built_estimate": None, "number_stories": 58}
ACADEMY_HOUSE = {"location": "1500-14 LOCUST ST", "category_code_description": "MULTI FAMILY",
                 "building_code_description": "APTS 100+ UNITS MASONRY",
                 "building_code_description_new": "APTS - HIGH RISE", "year_built": "1972",
                 "year_built_estimate": None, "number_stories": 45}


def test_city_hall_is_not_glass():
    # OPA gives City Hall year_built 2015; it's a government building in stone
    spec = facades.facade_spec(CITY_HALL, 167.0, box(0, 0, 150, 140), "489522")
    assert spec["material"] != "glass" and not spec["glass"]
    assert spec["style"] == "institutional" and spec["roof_color"], "its own aerial colour"


def test_comcast_center_is_glass():
    spec = facades.facade_spec(COMCAST_CENTER, 297.0, box(0, 0, 60, 60), "1")
    assert spec["material"] == "glass" and spec["glass"]


@pytest.mark.parametrize("rec,why", [
    (ACADEMY_HOUSE, "an apartment tower from 1972"),
    ({**COMCAST_CENTER, "year_built": "1965", "year_built_estimate": "Y"}, "an estimated 1960s year"),
    ({**COMCAST_CENTER, "year_built": "1968"}, "before 1975"),
    ({**COMCAST_CENTER, "year_built_estimate": "Y"}, "an estimated year"),
    ({**COMCAST_CENTER, "category_code_description": "GOVERNMENT"}, "a government building"),
    ({**COMCAST_CENTER, "building_code_description_new": "HOTEL - HI RISE"}, "not an office building"),
])
def test_no_glass_without_evidence(rec, why):
    spec = facades.facade_spec(rec, 150.0, box(0, 0, 40, 40), "1")
    assert spec["material"] != "glass", why
    assert spec["roof_color"], why  # falls through to the tall-building rule


def test_short_modern_office_is_not_glass():
    assert facades.facade_spec(COMCAST_CENTER, 30.0, box(0, 0, 40, 40), "1")["material"] != "glass"


def test_osm_glass_overrides():
    m = facades.osm_match(box(0, 0, 40, 40), [{"geom": box(0, 0, 40, 40), "tags": {"building:material": "glass"},
                                               "part": False}])
    spec = facades.facade_spec(ACADEMY_HOUSE, 150.0, box(0, 0, 40, 40), "1", osm=m)
    assert spec["material"] == "glass" and spec["glass"]
    blue = facades.osm_match(box(0, 0, 40, 40), [{"geom": box(0, 0, 40, 40), "tags": {"building:colour": "#4a6f8a"},
                                                  "part": False}])
    assert facades.facade_spec(ACADEMY_HOUSE, 150.0, box(0, 0, 40, 40), "1", osm=blue)["glass"]
    tan = facades.osm_match(box(0, 0, 40, 40), [{"geom": box(0, 0, 40, 40), "tags": {"building:colour": "tan"},
                                                 "part": False}])
    assert not facades.facade_spec(COMCAST_CENTER, 297.0, box(0, 0, 40, 40), "1", osm=tan)["glass"]


def test_unmatched_tall_footprints_are_not_assumed_glass():
    spec = facades.facade_spec(None, 80.0, box(0, 0, 40, 40), "1")
    assert spec["material"] != "glass" and spec["roof_color"]


def test_mid_rise_offices_are_not_glass():
    # 1625 Chestnut St: "OFFICE BLDNG - Mid Rise", 1990, 57 m; masonry
    rec = {**COMCAST_CENTER, "location": "1625 CHESTNUT ST", "building_code_description_new": "OFFICE BLDNG - Mid Rise",
           "year_built": "1990", "number_stories": None}
    assert facades.facade_spec(rec, 57.3, box(0, 0, 40, 40), "70278")["material"] != "glass"


def test_osm_match_with_a_spatial_index_gives_the_same_result():
    # South Philly: 873 OSM shapes x ~116k footprints and ~233k LiDAR parts
    # took hours without an index
    import random

    from shapely import STRtree

    rng = random.Random(0)
    items = []
    for i in range(300):
        x, y = rng.uniform(0, 1000), rng.uniform(0, 1000)
        tags = {"building:colour": rng.choice(["#c8b89a", "tan", "#203040"])} if i % 2 else {"building:material": "brick"}
        items.append({"geom": box(x, y, x + rng.uniform(5, 60), y + rng.uniform(5, 60)), "tags": tags,
                      "part": rng.random() < 0.3})
    index = facades.osm_index(items)
    assert isinstance(index["tree"], STRtree)
    for _ in range(400):
        x, y = rng.uniform(0, 1000), rng.uniform(0, 1000)
        g = box(x, y, x + rng.uniform(4, 50), y + rng.uniform(4, 50))
        assert facades.osm_match(g, items) == facades.osm_match(g, index)


# --- the Philadelphia path is frozen -------------------------------------------
#
# pixelmedia.facade_attrs (Media Borough: no property records) added styles,
# materials and a second kind of record to this module. Nothing a Philadelphia
# scene reads may have moved: its palettes, style ids and bay spacings, and
# the facade of an OPA record.

def test_the_original_palettes_styles_and_spacings_are_unchanged():
    assert facades.STYLES[:13] == ["row_porch", "row_typical", "row_postwar", "row_modern", "river_row", "twin",
                                   "detached", "apartment_low", "mixed_storefront", "warehouse", "office_tower",
                                   "institutional", "other"]
    assert [facades.STYLE_IDS[s] for s in facades.STYLES[:13]] == list(range(1, 14))
    assert facades.PALETTES["brick"] == [(152, 74, 58), (140, 66, 52), (165, 86, 66), (128, 62, 50), (158, 96, 74),
                                         (146, 80, 62)]
    assert facades.PALETTES["stone"] == [(176, 168, 150), (160, 156, 146), (190, 180, 160)]
    assert facades.PALETTES["frame"] == [(196, 192, 178), (170, 180, 186), (205, 198, 170), (150, 160, 150)]
    assert facades.PALETTES["metal"] == [(150, 154, 158), (130, 136, 140)]
    assert facades.PALETTES["glass"] == [(96, 120, 138), (80, 104, 124), (112, 132, 146)]
    assert {k: facades.SPACING_M[k] for k in facades.STYLES[:13]} == {
        "row_porch": 1.8, "row_typical": 1.8, "row_postwar": 2.0, "row_modern": 2.0, "river_row": 1.8, "twin": 2.0,
        "detached": 2.4, "apartment_low": 2.6, "mixed_storefront": 1.8, "warehouse": 4.5, "office_tower": 1.6,
        "institutional": 3.0, "other": 2.6}
    assert (facades.JITTER, facades.FRONT_RAY_M, facades.TALL_M, facades.DEFAULT_FLOOR_M) == (12, 25.0, 20.0, 3.2)
    assert facades.WINDOW_RGB["default"] == (52, 60, 70) and facades.WINDOW_RGB["glass"] == (44, 58, 72)


@pytest.mark.parametrize("rec,height,footprint,bid,osm,front,compact", [
    # computed with the module as it was before the synthesised records were added
    ({"building_code_description_new": "ROW PORCH FRONT", "building_code_description": "ROW 2 STY MASONRY",
      "number_stories": 2}, 8.4, box(0, 0, 5, 15), "123", None, [(0.0, -1.0)],
     {"s": 1, "w": [160, 93, 64], "g": [52, 60, 70], "f": 4.2, "p": 1.8, "b": 6, "d": [0.0, -1.0, 0.0, 0.0]}),
    ({"building_code_description_new": "ROW MIXED-COM/RES", "building_code_description": "ROW CONV/APT 3 STY MASON",
      "category_code_description": "MIXED USE", "number_stories": 3}, 11.0, box(0, 0, 6, 18), 4410, None, None,
     {"s": 9, "w": [125, 50, 52], "g": [52, 60, 70], "f": 3.67, "p": 1.8, "b": 5}),
    ({"building_code_description": "DET W/GAR 2 STY FRAME"}, 7.0, box(0, 0, 9, 11), 77, None, None,
     {"s": 7, "w": [208, 207, 177], "g": [52, 60, 70], "f": 3.5, "p": 2.4, "b": 0}),
    (None, 9.0, box(0, 0, 80, 60), 5, None, None,
     {"s": 10, "w": [131, 72, 49], "g": [52, 60, 70], "f": 3.0, "p": 4.5, "b": 0}),
    ({"building_code_description_new": "OFFICE BLDNG - High Rise",
      "building_code_description": "OFF BLD N/COM W/PKG MASON", "year_built": "1931"}, 150.0, box(0, 0, 40, 40), 3,
     None, None,
     {"s": 11, "w": [139, 57, 40], "g": [52, 60, 70], "f": 3.19, "p": 1.6, "b": 0, "u": 1}),
    ({"building_code_description": "ROW 2 STY MASONRY", "building_code_description_new": "ROW TYPICAL"}, 8.0,
     box(0, 0, 5, 15), 9, {"material": "stone"}, None,
     {"s": 2, "w": [183, 177, 153], "g": [52, 60, 70], "f": 4.0, "p": 1.8, "b": 4}),
])
def test_opa_facades_are_what_they_were(rec, height, footprint, bid, osm, front, compact):
    spec = facades.facade_spec(rec, height, footprint, bid, osm=osm, front=front)
    assert facades.compact(spec) == compact
    assert set(spec) == {"color_source", "roof_color", "front", "style", "material", "stories", "floor_h", "wall_rgb",
                         "window_rgb", "spacing_m", "storefront", "porch", "cornice", "glass"}


def test_an_opa_record_is_not_taken_for_a_synthesised_one():
    # OPA columns never include "style"; a record with an unknown or
    # non-text style is parsed as an OPA record all the same
    assert not facades.synthesised({"building_code_description": "ROW 2 STY MASONRY"})
    assert not facades.synthesised({"style": "gothic"}) and not facades.synthesised({"style": 3})
    assert not facades.synthesised(None) and not facades.synthesised({})
    assert facades.synthesised({"style": "twin"})
    rec = {"style": "gothic", "building_code_description": "DET 2 STY STONE", "building_code_description_new": "SINGLE"}
    assert facades.facade_spec(rec, 7.0, box(0, 0, 9, 11), 1)["style"] == "detached"


# --- synthesised records (facade_attrs) -----------------------------------------

def _synth(**over):
    return {"style": "twin", "material": "brick", "number_stories": 2, **over}


def test_a_synthesised_record_states_style_material_stories_and_bands():
    spec = facades.facade_spec(_synth(porch=True), 6.4, box(0, 0, 11, 12), 42, front=[(0.0, -1.0)])
    assert (spec["style"], spec["material"], spec["stories"], spec["floor_h"]) == ("twin", "brick", 2, 3.2)
    assert spec["porch"] and not spec["storefront"] and not spec["cornice"] and not spec["glass"]
    assert spec["color_source"] == "palette" and spec["roof_color"] is False
    c = facades.compact(spec)
    assert c["s"] == facades.STYLE_IDS["twin"] and c["b"] == facades.BAND_PORCH and c["d"] == [0.0, -1.0, 0.0, 0.0]
    # The bands are the record's, not the style's: OPA's row_porch always has
    # a porch and a cornice, a synthesised one only what it says
    row = facades.facade_spec(_synth(style="row_porch"), 6.4, box(0, 0, 5, 12), 42)
    assert not row["porch"] and not row["cornice"]
    mixed = facades.facade_spec(_synth(style="mixed_storefront", storefront=True, cornice=True), 8.0,
                                box(0, 0, 6, 18), 1)
    assert facades.compact(mixed)["b"] == facades.BAND_STOREFRONT | facades.BAND_CORNICE


def test_stories_default_to_the_height_and_floor_and_spacing_can_be_set():
    assert facades.facade_spec(_synth(number_stories=0), 9.6, box(0, 0, 9, 9), 1)["stories"] == 3
    spec = facades.facade_spec(_synth(number_stories=1, floor_m=7.5, spacing_m=3.3), 7.5, box(0, 0, 9, 9), 1)
    assert spec["floor_h"] == 7.5 and spec["spacing_m"] == 3.3, "a nave's one tall story is not clamped to 5 m"


def test_new_materials_have_palettes_and_an_unknown_one_is_refused():
    for material in ("stucco", "siding", "fieldstone", "greystone", "marble", "white", "painted", "concrete", "buff"):
        spec = facades.facade_spec(_synth(material=material), 6.4, box(0, 0, 9, 9), 7)
        assert spec["material"] == material and all(0 <= c <= 255 for c in spec["wall_rgb"])
        base = min(facades.PALETTES[material], key=lambda rgb: sum(abs(a - b) for a, b in zip(rgb, spec["wall_rgb"])))
        assert max(abs(a - b) for a, b in zip(base, spec["wall_rgb"])) <= facades.TONE + facades.TINT
    with pytest.raises(ValueError, match="unknown material"):
        facades.facade_spec(_synth(material="thatch"), 6.4, box(0, 0, 9, 9), 7)


def test_synthesised_colors_vary_in_tone_not_in_hue():
    # _jitter moves each channel on its own: fine on brick, but it turns
    # white marble pink. A synthesised record's color moves all channels together
    seen = set()
    for bid in range(200):
        wall = facades.facade_spec(_synth(material="marble", color_key="k"), 9.0, box(0, 0, 30, 30), bid)["wall_rgb"]
        base = facades._pick(facades.PALETTES["marble"], "k")
        shifts = [w - b for w, b in zip(wall, base) if w < 255]
        assert max(shifts) - min(shifts) <= 2 * facades.TINT, (wall, base)
        seen.add(tuple(wall))
    assert len(seen) > 20, "buildings still differ from one another"
    a = facades.facade_spec(_synth(), 6.4, box(0, 0, 9, 9), 4410)
    assert a["wall_rgb"] == facades.facade_spec(_synth(), 6.4, box(0, 0, 9, 9), 4410)["wall_rgb"]


def test_color_key_shares_one_palette_color_between_buildings():
    # The two halves of a twin: the same brick (palette entry), each with its
    # own slight tone
    picks = set()
    for key in ("a", "b", "c", "d", "e", "f", "g", "h"):
        left = facades.facade_spec(_synth(color_key=key), 6.4, box(0, 0, 5, 12), 1)["wall_rgb"]
        right = facades.facade_spec(_synth(color_key=key), 6.4, box(5, 0, 10, 12), 2)["wall_rgb"]
        assert max(abs(a - b) for a, b in zip(left, right)) <= 2 * (facades.TONE + facades.TINT)
        picks.add(facades._pick(facades.PALETTES["brick"], key))
    assert len(picks) > 2, "different keys reach different palette entries"


def test_a_neutral_record_never_draws_the_strong_colors_of_its_palette():
    # L-09: "painted" holds a sage green and a slate blue beside three neutral colors. They suit a
    # shopfront; on a shopping center of 3,764 m2 they do not. A record that says "neutral" keeps the
    # color it would have had when that is a neutral one, and draws again among the neutral ones otherwise
    sage, slate = (154, 168, 152), (124, 140, 156)
    neutral = facades.NEUTRAL["painted"]
    assert set(neutral) == set(facades.PALETTES["painted"]) - {sage, slate} and len(neutral) == 3
    seen = {"strong": 0, "kept": 0}
    for k in range(200):
        key = f"k{k}"
        base = facades._pick(facades.PALETTES["painted"], key)
        usual = facades.facade_spec(_synth(material="painted", color_key=key), 9.0, box(0, 0, 30, 30), k)["wall_rgb"]
        calm = facades.facade_spec(_synth(material="painted", color_key=key, neutral=True), 9.0, box(0, 0, 30, 30), k)
        near = min(facades.PALETTES["painted"], key=lambda rgb: sum(abs(a - b) for a, b in zip(rgb, calm["wall_rgb"])))
        assert near in neutral, (key, calm["wall_rgb"])
        assert max(abs(a - b) for a, b in zip(near, calm["wall_rgb"])) <= facades.TONE + facades.TINT
        if base in (sage, slate):
            seen["strong"] += 1
            assert near == facades._pick(neutral, key) and calm["wall_rgb"] != usual
        else:
            seen["kept"] += 1
            assert calm["wall_rgb"] == usual, "a neutral color is left as it was"
        assert calm["color_source"] == "palette" and calm["material"] == "painted"
    assert seen["strong"] > 40 and seen["kept"] > 80
    # a palette with no neutral subset is not touched by the flag; a pinned color still comes first
    for material in ("brick", "siding", "stucco", "concrete"):
        assert material not in facades.NEUTRAL
        plain = facades.facade_spec(_synth(material=material), 9.0, box(0, 0, 30, 30), 5)["wall_rgb"]
        calm = facades.facade_spec(_synth(material=material, neutral=True), 9.0, box(0, 0, 30, 30), 5)["wall_rgb"]
        assert calm == plain
    pinned = facades.facade_spec(_synth(material="painted", neutral=True, wall_rgb=[154, 168, 152]), 9.0,
                                 box(0, 0, 30, 30), 5)
    assert pinned["wall_rgb"] == [154, 168, 152] and pinned["color_source"] == "record"


def test_pinned_colors_and_osm_precedence_for_synthesised_records():
    pinned = facades.facade_spec(_synth(wall_rgb=[240, 238, 232], window_rgb=[10, 20, 30]), 9.0, box(0, 0, 9, 9), 1)
    assert pinned["wall_rgb"] == [240, 238, 232] and pinned["window_rgb"] == [10, 20, 30]
    assert pinned["color_source"] == "record"
    # OSM still comes first, as for OPA records
    osm = facades.facade_spec(_synth(wall_rgb=[240, 238, 232]), 9.0, box(0, 0, 9, 9), 1, osm={"colour": (10, 60, 200)})
    assert osm["wall_rgb"] == [10, 60, 200] and osm["color_source"] == "osm"
    mat = facades.facade_spec(_synth(), 9.0, box(0, 0, 9, 9), 1, osm={"material": "stone"})
    assert mat["material"] == "stone" and mat["color_source"] == "osm_material"


def test_a_synthesised_record_never_takes_the_aerial_color_or_assumes_glass():
    # OPA "MASONRY" above 20 m takes its roof's color; a synthesised record
    # has said what its wall is
    tall = facades.facade_spec(_synth(style="apartment_low"), 24.0, box(0, 0, 60, 80), 1)
    assert tall["roof_color"] is False and "u" not in facades.compact(tall)
    tower = facades.facade_spec(_synth(style="office_tower", year_built="1990"), 80.0, box(0, 0, 40, 40), 1)
    assert tower["material"] == "brick" and not tower["glass"]


def test_plain_walls_have_style_id_zero_and_no_bands():
    spec = facades.facade_spec(_synth(style=facades.PLAIN_STYLE, material="siding", porch=True, storefront=True,
                                      cornice=True, wide=True), 3.0, box(0, 0, 4, 6), 9, front=[(1.0, 0.0)])
    c = facades.compact(spec)
    assert c["s"] == 0 and c["b"] == 0 and "d" not in c, "render.js paints nothing where the style id is 0"
    assert c["w"] == spec["wall_rgb"] and set(c) == {"s", "w", "g", "f", "p", "b"}
    assert facades.PLAIN_STYLE not in facades.STYLES and all(i >= 1 for s, i in facades.STYLE_IDS.items()
                                                             if s != facades.PLAIN_STYLE)


def test_a_parking_deck_has_wide_dark_openings():
    spec = facades.facade_spec(_synth(style="parking", material="concrete", wide=True), 6.0, box(0, 0, 40, 30), 3)
    c = facades.compact(spec)
    assert c["b"] == facades.BAND_GLASS and c["g"] == list(facades.WINDOW_RGB["void"])
    assert spec["material"] == "concrete" and not spec["glass"], "the band is the wide-pane one; the wall is not glass"
    assert c["s"] == facades.STYLE_IDS["parking"] > 13


# --- street fronts: reach and what stands in between ----------------------------

def test_front_hits_are_sorted_by_distance():
    house = box(0, 0, 10, 8)
    streets = [LineString([(-50, -12), (50, -12)]), LineString([(24, -50), (24, 50)])]
    hits = facades.front_hits(house, streets)
    assert [(round(d, 1), n) for d, n in hits] == [(12.0, (0.0, -1.0)), (14.0, (1.0, 0.0))]
    assert facades.front_hits(house, []) == [] and facades.front_hits(house, [LineString([(0, 200), (9, 200)])]) == []


def test_reach_can_be_extended():
    house = box(0, 0, 10, 8)
    far = [LineString([(-50, -30), (50, -30)])]
    assert facades.front_dirs(house, far) == [] and facades.front_dirs(house, far, ray_m=35.0) == [(0.0, -1.0)]


def test_a_building_between_wall_and_street_blocks_the_front():
    street = [LineString([(-50, -20), (50, -20)])]
    house, garage = box(0, -10, 10, 0), box(2, 6, 8, 12)  # the garage stands behind the house
    assert facades.front_dirs(garage, street, ray_m=40.0) == [(0.0, -1.0)], "without blockers the ray passes through"
    assert facades.front_dirs(garage, street, ray_m=40.0, blockers=[house]) == []
    assert facades.front_dirs(house, street, ray_m=40.0, blockers=[garage]) == [(0.0, -1.0)]
    # The footprint itself may be in the list, as the same object or a copy
    assert facades.front_dirs(house, street, blockers=[house, box(0, -10, 10, 0), garage]) == [(0.0, -1.0)]
    # also when its outline has a jog the ray starts inside (jogs under 0.3 m are simplified away)
    bay = Polygon([(0, 0), (4, 0), (4, -0.2), (6, -0.2), (6, 0), (10, 0), (10, 8), (0, 8)])
    south = [LineString([(-50, -20), (50, -20)])]
    assert facades.front_dirs(bay, south, blockers=[Polygon(bay.exterior.coords)]) == [(0.0, -1.0)]


def test_party_walls_face_no_street():
    # Three houses in a row; a cross street runs past the row's east end
    row = [box(0, 0, 5, 10), box(5, 0, 10, 10), box(10, 0, 15, 10)]
    streets = [LineString([(-40, -12), (60, -12)]), LineString([(28, -40), (28, 40)])]
    for unit in row:
        assert facades.front_dirs(unit, streets) == [(0.0, -1.0), (1.0, 0.0)], "unblocked: every unit is a corner"
    assert facades.front_dirs(row[0], streets, blockers=row) == [(0.0, -1.0)]
    assert facades.front_dirs(row[1], streets, blockers=row) == [(0.0, -1.0)]
    assert facades.front_dirs(row[2], streets, blockers=row) == [(0.0, -1.0), (1.0, 0.0)], "the end house is one"


def test_a_courtyard_wall_does_not_face_the_street_through_its_own_building():
    # A U open to the north; the street runs along the south side. The inner
    # wall at the bottom of the U faces north; a street to the north is seen
    # through the open end, a street to the south only through the building
    u = Polygon([(0, 0), (30, 0), (30, 20), (22, 20), (22, 8), (8, 8), (8, 20), (0, 20)])
    south = [LineString([(-40, -10), (70, -10)])]
    assert facades.front_dirs(u, south, blockers=[]) == [(0.0, -1.0)]
    north = [LineString([(-40, 32), (70, 32)])]
    hits = facades.front_hits(u, north, blockers=[])
    assert {n for _, n in hits} == {(0.0, 1.0)} and len(hits) == 3, "both arms and the yard's back wall see it"
    # A street along the east side: the east arm's outer wall faces it; the
    # west arm's inner wall faces east too, but through the east arm
    east = [LineString([(42, -40), (42, 60)])]
    assert [n for _, n in facades.front_hits(u, east, ray_m=40.0, blockers=[])] == [(1.0, 0.0)]
    assert len(facades.front_hits(u, east, ray_m=40.0)) == 2, "without blockers the ray passes through the building"
