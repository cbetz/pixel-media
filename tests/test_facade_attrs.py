"""Facade records without property records (pixelmedia.facade_attrs): what
each source says, how they are weighed, and the records a small synthetic
town gets. Nothing here needs the network; the tests on Media's real files
skip when those are absent."""

import importlib.util
import json
import random

import pytest
from shapely.geometry import LineString, Point, Polygon, box

from pixelmedia import facade_attrs as fa
from pixelmedia import facades
from pixelmedia.projection import REPO_ROOT, load_config, local_frame

P = fa.DEFAULTS


# --- constants -----------------------------------------------------------------

def test_road_classes_are_the_fetch_scripts_roads():
    # The streets file holds every usable way; a building's front faces a
    # street proper. The list lives in the fetch script; this copy must not drift
    spec = importlib.util.spec_from_file_location("fetch_streets", REPO_ROOT / "scripts" / "04h_fetch_streets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert fa.ROAD_CLASSES == module.ROADS
    assert "service" not in fa.ROAD_CLASSES and "footway" not in fa.ROAD_CLASSES


def test_every_use_has_a_family_a_material_mix_and_a_style():
    for use in fa.FAMILY:
        if use in ("house", "residential"):
            continue
        assert use in fa.MATERIAL_MIX, use
        assert fa.USE_STYLE[use] in facades.STYLE_IDS, use
    for mix in fa.MATERIAL_MIX.values():
        assert all(material in facades.PALETTES and weight > 0 for material, weight in mix)
    assert set(fa.HOUSE_STYLES.values()) <= set(facades.STYLE_IDS)


def test_params_come_from_the_config_and_unknown_keys_are_refused():
    assert fa.params() == fa.DEFAULTS and fa.params({}) == fa.DEFAULTS
    p = fa.params({"facade_attrs": {"front_reach_m": 40, "core_zones": [["Town", "MS"]]}}, floor_m=3.0)
    assert (p["front_reach_m"], p["core_zones"], p["floor_m"]) == (40, [["Town", "MS"]], 3.0)
    assert p["shed_area_m2"] == fa.DEFAULTS["shed_area_m2"]
    with pytest.raises(ValueError, match="unknown facade_attrs keys"):
        fa.params({"facade_attrs": {"front_reach": 40}})


# --- what each source says -----------------------------------------------------

@pytest.mark.parametrize("cat,sub,mixed,use,parking", [
    ("Residential", "Residential: Single-Family Detached", False, "house", False),
    ("Residential", "Residential: Multifamily", False, "residential", False),
    ("Commercial", "Commercial: Mixed-Use", True, "mixed", False),
    ("Commercial", "Commercial: General", False, "commercial", False),
    ("Commercial", "Commercial: Regional and Community Retail Center", False, "retail", False),
    ("Commercial", "Commercial: Office", False, "office", False),
    ("Commercial", "Commercial: Hotel/Motel", False, "lodging", False),
    ("Institutional", "Institutional: Religious", False, "worship", False),
    ("Institutional", "Institutional: Education", False, "school", False),
    ("Institutional", "Institutional: Medical", False, "medical", False),
    ("Institutional", "Institutional: General", False, "civic", False),
    ("Institutional", "Institutional: Cemetery", False, "institutional", False),
    ("Industrial", "Industrial: Warehousing/Distribution/Open Storage", False, "industrial", False),
    ("Utility", "Utility: Wastewater Treatment", False, "utility", False),
    ("Recreation", "Recreation: General", False, "recreation", False),
    ("Transportation", "Transportation: Facility", False, "civic", False),
    ("Transportation", "Transportation: Roadway", False, None, False),
    ("Wooded", "Wooded", False, None, False),
    ("Undeveloped", "Undeveloped: General", False, None, False),
    ("Water", "Water", False, None, False),
    # the parking lot of a use: the same use, flagged
    ("Commercial", "Parking - Commercial: General", False, "commercial", True),
    ("Residential", "Parking - Residential: Multifamily", False, "residential", True),
    ("Institutional", "Parking - Institutional: Religious", False, "worship", True),
    ("Commercial", "Parking - Commercial: Mixed-Use", True, "mixed", True),
    ("Undeveloped", "Parking - Undeveloped: Undetermined Use", False, None, True),
])
def test_land_use_names_a_use(cat, sub, mixed, use, parking):
    assert fa.landuse_vote(cat, sub, mixed) == (use, parking)


@pytest.mark.parametrize("occ,use", [
    ("RES1-2SWB", "house"), ("RES1-1SNB", "house"), ("RES3A", "house"), ("RES3B", "house"), ("RES3C", "apartment"),
    ("RES3F", "apartment"), ("RES4", "lodging"), ("RES6", "medical"), ("COM1", "retail"), ("COM2", "industrial"),
    ("COM4", "office"), ("COM5", "retail"), ("COM7", "office"), ("COM8", "retail"), ("COM10", "parking"),
    ("IND2", "industrial"), ("IND5", "industrial"), ("REL1", "worship"), ("GOV1", "civic"), ("GOV2", "civic"),
    ("EDU1", "school"), ("AGR1", "industrial"), ("", None), ("XYZ9", None),
])
def test_nsi_occupancy_names_a_use(occ, use):
    assert fa.nsi_use(occ) == use


def test_nsi_points_in_one_footprint_are_combined():
    assert fa.nsi_vote([]) is None and fa.nsi_vote(["??"]) is None
    assert fa.nsi_vote(["RES1-2SWB", "RES1-2SWB"]) == "house"
    assert fa.nsi_vote(["COM1", "RES3A"]) == "mixed", "a shop with dwellings"
    assert fa.nsi_vote(["COM4", "RES1-2SWB"]) == "office", "an office with a dwelling is no storefront"
    assert fa.nsi_vote(["COM4", "REL1"]) == "worship"
    assert fa.nsi_vote(["IND2", "COM8"]) == "industrial"


@pytest.mark.parametrize("cls,prim,use", [
    ("Residential", "Single Family Dwelling", "house"), ("Residential", "Multi - Family Dwelling", "residential"),
    ("Residential", "Temporary Lodging", "lodging"), ("Residential", "Nursing Home", "medical"),
    ("Commercial", "Retail Trade", "retail"), ("Commercial", "Professional/Technical Services", "office"),
    ("Commercial", "Parking", "parking"), ("Assembly", "Religious", "worship"),
    ("Government", "General Services", "civic"), ("Education", "Pre-K - 12 Schools", "school"),
    ("Industrial", "Light", "industrial"), ("Residential", "Unclassified", "residential"),
    ("Unclassified", "Unclassified", None), ("", "", None),
])
def test_usa_structures_occupancy_names_a_use(cls, prim, use):
    assert fa.usa_vote(cls, prim) == use


@pytest.mark.parametrize("tags,use", [
    ({"building": "yes"}, None), ({}, None), (None, None),
    ({"building": "house"}, "house"), ({"building": "terrace"}, "house"), ({"building": "apartments"}, "apartment"),
    ({"building": "garage"}, "outbuilding"), ({"building": "roof"}, "outbuilding"),
    ({"building": "church"}, "worship"), ({"building": "school"}, "school"),
    ({"building": "yes", "amenity": "bank"}, "retail"), ({"building": "yes", "amenity": "courthouse"}, "civic"),
    ({"building": "commercial", "amenity": "cafe"}, "retail"), ({"building": "yes", "shop": "florist"}, "retail"),
    ({"building": "yes", "shop": "vacant"}, None), ({"building": "yes", "office": "lawyer"}, "office"),
    ({"building": "yes", "tourism": "motel"}, "lodging"), ({"building": "parking", "amenity": "parking"}, "parking"),
    ({"building": "yes", "parking": "multi-storey"}, "parking"),
    ({"building": "house", "amenity": "place_of_worship"}, "worship"),  # the amenity says more than the shell
])
def test_osm_tags_name_a_use(tags, use):
    assert fa.osm_vote(tags) == use


def test_zoning_is_a_last_resort_vote():
    assert fa.zoning_vote("RESIDENTIAL") == "house" and fa.zoning_vote("Residential") == "house"
    assert fa.zoning_vote("COMMERCIAL") == "commercial" and fa.zoning_vote("APARTMENT/OFFICE") == "mixed"
    assert fa.zoning_vote("RECREATION/OPEN SPACE") is None and fa.zoning_vote("") is None


# --- deciding the use ------------------------------------------------------------

def _ev(sub=None, cat=None, mixed=False, zone=None, core=False, nsi=(), usa=None, osm=None, landmark=None,
        own=True):
    return {
        "landuse": {"cat": cat or (sub or "").split(":")[0], "sub": sub, "mixed": mixed, "share": 1.0, "index": 0}
        if sub else None,
        "zone": {"muni": "Town", "label": "Z", "category": zone, "core": core} if zone else None,
        "nsi": [{"occ": o, "stories": 2} for o in nsi],
        "usa": {"cls": usa[0], "prim": usa[1], "own": own} if usa else None,
        "osm": osm or {}, "landmark": landmark,
    }


def _use(area=150.0, **kw):
    extra = {k: kw.pop(k) for k in ("unit", "largest_on_lot") if k in kw}
    d = fa.decide_use(_ev(**kw), area, P, **extra)
    return d["use"], d["source"]


def test_land_use_decides_where_it_names_a_use():
    assert _use(sub="Residential: Single-Family Detached") == ("house", "landuse")
    assert _use(sub="Residential: Multifamily") == ("house", "landuse"), "twins and rows, not apartment blocks"
    assert _use(sub="Commercial: Mixed-Use", mixed=True) == ("mixed", "landuse")
    assert _use(sub="Institutional: Education") == ("school", "landuse")
    assert _use(sub="Utility: Other Facility") == ("utility", "landuse")
    # and is not overruled by the inventories: NSI calls Media's fire house
    # "retail" and its water tanks "offices"
    assert _use(sub="Residential: Single-Family Detached", nsi=["COM4"], usa=("Commercial", "Retail Trade")) == \
        ("house", "landuse")
    assert _use(sub="Institutional: General", area=800, nsi=["COM1", "RES3A"]) == ("civic", "landuse")
    assert _use(sub="Utility: Other Facility", area=300, nsi=["GOV1"]) == ("utility", "landuse")


def test_a_big_residential_block_is_flats_unless_it_is_a_row_of_houses():
    mf = "Residential: Multifamily"
    assert _use(sub=mf, area=900) == ("apartment", "landuse")
    assert _use(sub=mf, area=900, nsi=["RES1-2SWB"] * 5) == ("house", "landuse"), "a row drawn as one polygon"
    assert _use(sub=mf, area=900, unit=True) == ("house", "landuse"), "a unit of a cut row"
    assert _use(sub=mf, area=300, nsi=["RES3E"]) == ("apartment", "landuse")
    assert _use(sub=mf, area=150, nsi=["RES3E"]) == ("house", "landuse"), "too small for the 20 units NSI records"
    assert _use(sub=mf, area=150, osm={"building": "apartments"}) == ("apartment", "osm")


def test_commercial_general_is_refined_by_nsi_then_usa_structures():
    cg = "Commercial: General"
    assert _use(sub=cg, nsi=["COM1"]) == ("retail", "landuse")
    assert _use(sub=cg, nsi=["COM4"], usa=("Commercial", "Retail Trade")) == ("office", "landuse"), "NSI first"
    assert _use(sub=cg, usa=("Commercial", "Retail Trade")) == ("retail", "landuse")
    assert _use(sub=cg, nsi=["RES1-2SWB"]) == ("house", "landuse"), "a house on commercial land gets no shopfront"
    assert _use(sub=cg) == ("commercial", "landuse"), "nothing more known: windows, no bands"
    assert _use(sub=cg, zone="INDUSTRIAL") == ("industrial", "landuse")
    # NSI's "light industry" needs a big footprint or an industrial zone
    assert _use(sub=cg, nsi=["IND2"]) == ("commercial", "landuse")
    assert _use(sub=cg, nsi=["IND2"], area=600) == ("industrial", "landuse")
    assert _use(sub=cg, nsi=["IND2"], zone="INDUSTRIAL") == ("industrial", "landuse")
    # a church or school from the inventories needs a footprint that could be one
    assert _use(sub=cg, nsi=["REL1"]) == ("commercial", "landuse")
    assert _use(sub=cg, nsi=["REL1"], area=600) == ("worship", "landuse")


def test_in_the_core_commercial_buildings_are_shops_below_flats():
    cg = "Commercial: General"
    for nsi in ([], ["COM4"], ["RES1-2SWB"], ["IND3", "RES3C"]):
        assert _use(sub=cg, zone="APARTMENT/OFFICE", core=True, nsi=nsi, area=600) == ("mixed", "landuse"), nsi
    # but a public building stays one
    assert _use(sub=cg, zone="APARTMENT/OFFICE", core=True, nsi=["GOV1"], area=600) == ("civic", "landuse")
    assert _use(sub=cg, zone="APARTMENT/OFFICE", core=True, osm={"amenity": "bank"}) == ("mixed", "osm")
    assert _use(sub=cg, zone="COMMERCIAL", osm={"amenity": "bank"}) == ("retail", "osm")


def test_a_block_level_usa_outline_does_not_make_every_unit_a_public_building():
    cg = "Commercial: General"
    gov = ("Government", "General Services")
    assert _use(sub=cg, usa=gov, area=800, own=True) == ("civic", "landuse")
    assert _use(sub=cg, usa=gov, area=800, own=False) == ("commercial", "landuse")
    assert _use(sub=cg, usa=gov, area=800, own=False, zone="APARTMENT/OFFICE", core=True) == ("mixed", "landuse")
    # a plain use is taken from a block-level outline all the same
    assert _use(sub=cg, usa=("Commercial", "Retail Trade"), own=False) == ("retail", "landuse")


def test_on_a_church_lot_the_largest_building_is_the_church():
    rel = "Institutional: Religious"
    assert _use(sub=rel, area=900) == ("worship", "landuse")
    assert _use(sub=rel, area=120, largest_on_lot=False, nsi=["RES1-2SWB"]) == ("house", "landuse"), "the rectory"
    assert _use(sub=rel, area=500, largest_on_lot=False, nsi=["EDU1"]) == ("school", "landuse")
    assert _use(sub=rel, area=500, largest_on_lot=False, nsi=["REL1"]) == ("worship", "landuse")
    assert _use(sub=rel, area=120, largest_on_lot=False) == ("institutional", "landuse")


def test_parking_lots_and_land_without_a_use_fall_to_the_other_sources():
    lot = "Parking - Commercial: General"
    assert _use(sub=lot, area=1200) == ("parking", "landuse"), "a large unexplained building on a parking lot"
    assert _use(sub=lot, area=1200, nsi=["COM1"]) == ("retail", "landuse"), "explained: not a deck"
    assert _use(sub=lot, area=500, nsi=["COM10"]) == ("parking", "nsi")
    assert _use(sub=lot, area=60, usa=("Commercial", "Parking")) == ("parking", "usa")
    assert _use(sub=lot, area=80) == ("commercial", "landuse")
    # On land that is not a parking lot, an inventory's "parking garage" is believed only for a building of
    # deck size: an ordinary building beside a car park must not be drawn as a box of open bays
    shops = "Commercial: General"
    assert _use(sub=shops, area=350, nsi=["COM10"]) == ("commercial", "landuse")
    assert _use(sub=shops, area=350, usa=("Commercial", "Parking")) == ("commercial", "landuse")
    assert _use(sub=shops, area=350, nsi=["COM10"], usa=("Commercial", "Retail Trade")) == ("retail", "landuse")
    assert _use(sub=shops, area=1200, nsi=["COM10"]) == ("parking", "landuse")
    assert _use(sub=shops, area=1200, usa=("Commercial", "Parking"), own=False) == ("commercial", "landuse")
    assert _use(sub="Wooded", area=350, usa=("Commercial", "Parking")) == ("house", "default")
    assert _use(sub="Wooded", area=1200, usa=("Commercial", "Parking")) == ("parking", "usa")
    assert _use(sub="Wooded", nsi=["RES1-2SWB"]) == ("house", "nsi")
    assert _use(sub="Wooded", usa=("Commercial", "Retail Trade")) == ("retail", "usa")
    assert _use(sub="Wooded", zone="RESIDENTIAL") == ("house", "zoning")
    assert _use(sub="Wooded") == ("house", "default")
    assert _use(sub="Wooded", area=900) == ("commercial", "default")
    assert _use() == ("house", "default"), "no layer at all"


def test_a_landmark_or_a_specific_osm_tag_comes_first():
    mark = {"name": "Old Hall", "use": "civic"}
    assert _use(sub="Residential: Multifamily", osm={"amenity": "cafe"}, landmark=mark) == ("civic", "landmark")
    assert _use(sub="Residential: Multifamily", landmark={"name": "A stone house", "material": "fieldstone"}) == \
        ("house", "landuse"), "a pin without a use leaves the use to the sources"
    assert _use(sub="Residential: Multifamily", osm={"amenity": "place_of_worship"}) == ("worship", "osm")
    assert _use(sub="Commercial: General", osm={"building": "house"}) == ("house", "osm")
    assert _use(sub="Commercial: General", osm={"building": "yes"}, nsi=["COM1"]) == ("retail", "landuse")
    # OSM's garage is not a use: the lot's use stands, and is_outbuilding takes it from there
    assert _use(sub="Residential: Multifamily", osm={"building": "garage"}) == ("house", "landuse")


def test_disagreements_are_reported_by_family():
    d = fa.decide_use(_ev(sub="Residential: Multifamily", nsi=["COM4"], usa=("Residential", "Single Family Dwelling"),
                          zone="COMMERCIAL"), 150.0, P)
    assert d["votes"] == {"osm": None, "landuse": "residential", "nsi": "office", "usa": "house",
                          "zoning": "commercial"}
    assert d["use"] == "house" and d["disagree"] == ["nsi", "zoning"]
    d = fa.decide_use(_ev(sub="Commercial: Mixed-Use", mixed=True, nsi=["COM1"], zone="COMMERCIAL"), 150.0, P)
    assert d["disagree"] == [], "mixed, retail and commercial are one family"


# --- outbuildings ----------------------------------------------------------------

@pytest.mark.parametrize("area,h,eave,has_nsi,fronted,expected", [
    (24, 3.0, None, False, True, True),      # a shed, even at the street
    (24, 7.0, None, True, True, True),       # under 30 m2 nothing is a house
    (41, 7.5, None, False, True, False),     # small but two stories and on the street: an old house
    (41, 7.5, None, False, False, True),     # the same behind another building
    (41, 3.5, None, True, True, True),       # low: a garage, whatever NSI put there
    (60, 3.6, None, False, True, True),      # a two-car garage
    (60, 3.6, None, True, True, False),      # a cottage NSI records
    (60, 6.5, None, False, False, False),    # a small two-story house
    (95, 4.0, None, False, False, True),     # a large garage behind a house
    (95, 4.0, None, False, True, False),     # the same at the street: a small building
    (95, 4.0, None, True, False, False),
    (95, 5.0, None, False, False, False),
    (150, 3.0, None, False, False, False),   # never by height alone...
    (150, 1.8, None, True, True, True),      # ...until the wall has no room for a window
    (150, 6.0, 2.0, True, True, True),
    # with an eave height the eave decides, not the ridge
    (60, 5.9, 2.6, False, True, True),
    (60, 5.0, 4.6, False, True, False),
    (95, 5.0, 3.0, False, False, True),
])
def test_sheds_and_garages_by_size(area, h, eave, has_nsi, fronted, expected):
    assert fa.is_outbuilding(area, h, eave, has_nsi=has_nsi, fronted=fronted, p=P) is expected


def test_outbuilding_exceptions():
    kw = dict(has_nsi=False, fronted=False, p=P)
    assert fa.is_outbuilding(300, 9.0, None, osm_use="outbuilding", **kw), "OSM says garage"
    assert not fa.is_outbuilding(40, 3.0, None, unit=True, **kw), "a small shop in a cut row is a shop"
    assert not fa.is_outbuilding(20, 3.0, None, pinned=True, **kw), "a landmark is never a shed"
    assert fa.is_outbuilding(40, 1.5, None, unit=True, **kw), "but a 1.5 m wall has no window, whose ever it is"
    assert not fa.is_outbuilding(40, 3.0, None, osm_use="retail", **kw), "an ice-cream stand OSM knows"
    assert fa.is_outbuilding(20, 3.0, None, osm_use="apartment", **kw), "a scrap of a tagged building is still a scrap"


@pytest.mark.parametrize("area,h,eave,expected", [
    # leaning on a larger building, the height is looked at before the size (RG-05)
    (20, 18.0, 18.0, False),    # a strip of the neighbour's roof, 18 m up: Media's worst
    (20, 7.0, 4.2, False),      # from the outbuilding eave up it is part of the building
    (20, 7.0, 4.1, True),       # lower: a lean-to, an attached shed
    (40, 9.0, 6.0, False),      # shed-sized and behind the house, but two stories
    (40, 9.0, 3.0, True),
    (20, 5.5, None, False),     # no eave height known: the roof height, from outbuilding_height_m
    (20, 5.4, None, True),
    (20, 9.0, 2.0, True),       # under window_wall_m no wall has a window, leaning or not
])
def test_a_piece_leaning_on_a_larger_building_is_a_shed_only_when_it_is_low(area, h, eave, expected):
    kw = dict(has_nsi=False, fronted=False, p=P)
    assert fa.is_outbuilding(area, h, eave, leaning=True, **kw) is expected
    assert fa.is_outbuilding(area, h, eave, **kw), "standing free it is a shed by its size, whatever its height reads"
    assert fa.is_outbuilding(area, h, eave, leaning=True, osm_use="outbuilding", **kw), "OSM's garage stays a garage"


# --- stories ----------------------------------------------------------------------

@pytest.mark.parametrize("wall,kind,stories", [
    # houses: two stories from 4.8 m of wall, three from 9.0 m (Media's eaves), then one per 3.2 m
    (3.3, "house", 1), (4.7, "house", 1), (4.8, "house", 2), (6.4, "house", 2), (8.9, "house", 2), (9.0, "house", 3),
    (12.1, "house", 3), (12.2, "house", 4), (0.5, "house", 1),
    # other buildings: the wall divided into floors of 3.2 m, rounded
    (4.7, "apartment", 1), (8.1, "apartment", 3), (13.0, "apartment", 4),
    # a shop's tall ground floor and parapet: State Street's one-story shops stand about 5 m
    (5.0, "mixed", 1), (5.9, "retail", 1), (7.5, "mixed", 2), (11.0, "mixed", 3), (5.0, "office", 2),
    (7.0, "school", 2), (15.5, "civic", 4), (7.0, "industrial", 1), (8.0, "industrial", 2),
    (6.0, "parking", 2), (3.9, "parking", 1), (7.0, "worship", 1), (12.3, "worship", 2),
])
def test_stories_from_the_wall_height(wall, kind, stories):
    assert fa.stories_of(wall, kind, p=P) == (stories, "height")


def test_levels_are_taken_when_they_give_believable_floors():
    assert fa.stories_of(24.4, "apartment", levels=5, p=P) == (5, "levels")
    assert fa.stories_of(24.4, "apartment", levels="5", p=P) == (5, "levels")
    # two Media shops are tagged one level and stand 10 and 12 m
    assert fa.stories_of(10.2, "mixed", levels=1, p=P) == (3, "height")
    assert fa.stories_of(6.8, "parking", levels=3, p=P) == (2, "height"), "2.3 m floors: the roof deck was counted"
    assert fa.stories_of(8.0, "house", levels="many", p=P) == (2, "height")
    # a reviewed count stands, however tall its floors
    assert fa.stories_of(13.7, "civic", levels=2, p=P, reviewed=True) == (2, "levels")
    assert fa.stories_of(13.7, "civic", levels=2, p=P) == (3, "height")
    assert fa.stories_of(7.0, "school", levels=3, p=P, reviewed=True) == (2, "height"), "but not 2.3 m ones"


def test_nsi_decides_only_where_the_height_leaves_it_open():
    # a house's count changes from two to three at 9.0 m of wall
    assert fa.stories_of(8.8, "house", nsi=2, p=P) == (2, "nsi")
    assert fa.stories_of(8.8, "house", nsi=3, p=P) == (3, "nsi")
    assert fa.stories_of(9.2, "house", nsi=2, p=P) == (2, "nsi")
    assert fa.stories_of(8.8, "house", nsi=5, p=P) == (2, "height"), "not one of the two candidates"
    assert fa.stories_of(6.4, "house", nsi=3, p=P) == (2, "height"), "6.4 m is two floors, whatever NSI says"
    assert fa.stories_of(9.6, "house", nsi=2, p=P) == (3, "height"), "more than half a meter past the change"
    # other kinds: at 8.0 m, two and a half floors of 3.2 m
    assert fa.stories_of(8.2, "apartment", nsi=2, p=P) == (2, "nsi")
    assert fa.stories_of(7.8, "apartment", nsi=3, p=P) == (3, "nsi")
    assert fa.stories_of(4.8, "house", nsi=1, p=P) == (1, "nsi")
    assert fa.stories_of(4.8, "house", nsi=2, p=P) == (2, "nsi")
    assert fa.stories_of(4.5, "house", nsi=2, p=P) == (1, "height"), "two floors of 2.25 m: NSI is not believed"
    assert fa.stories_of(8.8, "house", nsi=3, p={**P, "nsi_band_m": 0.0}) == (2, "height")


def test_house_form():
    assert fa.house_form(150, 2, "pitched", P) and fa.house_form(150, 1, "mixed", P)
    assert not fa.house_form(150, 2, "flat", P)
    assert fa.house_form(150, 2, None, P) and not fa.house_form(150, 1, None, P)
    assert not fa.house_form(400, 2, "pitched", P)


# --- a base that stands higher than the one the rules were fitted on ("eave_offset_m") ---------

RAISED = {**P, "eave_offset_m": 0.5}


def test_the_story_rule_counts_on_the_eave_plus_the_offset():
    # R-roofs-02. The story rule was fitted on eaves above the low side of the site. With the roofs'
    # base at the walls the camera sees, 1,481 of Media's bases stand higher and the eaves read 0.53 m
    # lower at the median: the rule counted fewer stories on 267 buildings and erred to one side against
    # the NSI (equal 1,615, more 164, fewer 345). "eave_offset_m" is added to a wall's height before the
    # height is judged; with 0.5 the same buildings count equal 1,652, more 245, fewer 230
    assert fa.stories_of(4.6, "house", p=P) == (1, "height"), "5.1 m above the low side of its site: two then"
    assert fa.stories_of(4.6, "house", p=RAISED) == (2, "height")
    for wall, kind, stories in ((4.25, "house", 1), (4.35, "house", 2), (8.45, "house", 2), (8.55, "house", 3),
                                (4.25, "apartment", 1), (4.35, "apartment", 2), (5.45, "mixed", 1), (5.55, "mixed", 2),
                                (6.95, "industrial", 1), (7.05, "industrial", 2), (8.45, "worship", 1),
                                (8.55, "worship", 2), (3.9, "parking", 1), (4.05, "parking", 2)):
        assert fa.stories_of(wall, kind, p=RAISED) == (stories, "height"), (wall, kind)
        assert fa.stories_of(wall, kind, p=RAISED) == fa.stories_of(wall + 0.5, kind, p=P), "a wall 0.5 m higher"
    # a level count is believed for the floors the judged height gives it, and NSI decides near the
    # judged height's changes
    assert fa.stories_of(4.6, "apartment", levels=2, p=P) == (1, "height"), "floors of 2.3 m: not believed"
    assert fa.stories_of(4.6, "apartment", levels=2, p=RAISED) == (2, "levels")
    assert fa.stories_of(4.4, "house", nsi=1, p=P) == (1, "height"), "0.4 m under the change at 4.8 m: no question"
    assert fa.stories_of(4.4, "house", nsi=1, p=RAISED) == (1, "nsi"), "judged at 4.9 m: within the band, NSI decides"
    assert fa.stories_of(4.4, "house", p=RAISED) == (2, "height")
    # a wall with no height is not lifted
    assert fa.stories_of(0.0, "house", p=RAISED) == fa.stories_of(0.0, "house", p=P) == (1, "height")


def test_sheds_are_judged_on_the_eave_plus_the_offset():
    kw = dict(has_nsi=True, fronted=True)
    # a wall with room for a window: 2.0 m above the visible walls' ground is 2.5 m above the low side
    assert fa.is_outbuilding(150, 6.0, 2.0, p=P, **kw) and not fa.is_outbuilding(150, 6.0, 2.0, p=RAISED, **kw)
    assert fa.is_outbuilding(150, 6.0, 1.85, p=RAISED, **kw), "under window_wall_m all the same"
    # low (outbuilding_eave_m 4.2) and lower (garage_eave_m 3.5)
    kw = dict(has_nsi=False, fronted=False)
    assert fa.is_outbuilding(60, 5.9, 3.8, p=P, **kw) and not fa.is_outbuilding(60, 5.9, 3.8, p=RAISED, **kw)
    assert fa.is_outbuilding(60, 5.9, 3.65, p=RAISED, **kw)
    assert fa.is_outbuilding(95, 5.0, 3.1, p=P, **kw) and not fa.is_outbuilding(95, 5.0, 3.1, p=RAISED, **kw)
    assert fa.is_outbuilding(95, 5.0, 2.95, p=RAISED, **kw)
    # with no eave height the roof height is the wall judged (outbuilding_height_m 5.5)
    assert fa.is_outbuilding(60, 5.2, None, p=P, **kw) and not fa.is_outbuilding(60, 5.2, None, p=RAISED, **kw)
    assert fa.is_outbuilding(60, 4.9, None, p=RAISED, **kw)
    # a piece that leans on a building: part of it from the (judged) outbuilding eave up
    assert fa.is_outbuilding(20, 7.0, 3.8, leaning=True, p=P, **kw)
    assert not fa.is_outbuilding(20, 7.0, 3.8, leaning=True, p=RAISED, **kw)
    # a footprint without any height is no slab: nothing is lifted, nothing changes
    for area in (20, 60, 150):
        assert fa.is_outbuilding(area, 0.0, None, p=RAISED, **kw) == fa.is_outbuilding(area, 0.0, None, p=P, **kw)
    # every case of the size table at the offset is the case 0.5 m higher without it
    for area in (24, 41, 60, 95, 150):
        for wall in (1.7, 2.2, 2.9, 3.3, 3.8, 4.4, 5.2, 6.0):
            for has_nsi in (False, True):
                for fronted in (False, True):
                    kw = dict(has_nsi=has_nsi, fronted=fronted)
                    assert fa.is_outbuilding(area, wall + 2.0, wall, p=RAISED, **kw) == \
                        fa.is_outbuilding(area, wall + 2.5, wall + 0.5, p=P, **kw), (area, wall, kw)
                    assert fa.is_outbuilding(area, wall, None, p=RAISED, **kw) == \
                        fa.is_outbuilding(area, wall + 0.5, None, p=P, **kw), (area, wall, kw)


def test_the_offset_is_a_number_of_meters_and_nothing_by_default():
    assert fa.DEFAULTS["eave_offset_m"] == 0.0
    assert fa.params({"facade_attrs": {"eave_offset_m": 0.5}})["eave_offset_m"] == 0.5
    items, layers = _town()
    plain = fa.records(items, layers, fa.params(core_zones=[["Town", "MS"]]))
    assert fa.records(items, layers, fa.params(core_zones=[["Town", "MS"]], eave_offset_m=0)) == plain
    assert fa.records(items, layers, {**fa.params(core_zones=[["Town", "MS"]]), "eave_offset_m": None}) == plain
    for bad in (True, "0.5", -0.5, float("nan"), float("inf"), [0.5]):
        with pytest.raises(ValueError, match="eave_offset_m"):
            fa.records(items, layers, fa.params(eave_offset_m=bad))
        with pytest.raises(ValueError, match="eave_offset_m"):
            fa.stories_of(6.0, "house", p=fa.params(eave_offset_m=bad))
        with pytest.raises(ValueError, match="eave_offset_m"):
            fa.is_outbuilding(60, 5.0, 3.0, has_nsi=False, fronted=False, p=fa.params(eave_offset_m=bad))
        with pytest.raises(ValueError, match="eave_offset_m"):
            fa.scene_fields(plain[0], "body", h=5.0, p=fa.params(eave_offset_m=bad))


# --- joins ---------------------------------------------------------------------------

def test_footprints_that_share_a_wall_are_one_structure():
    geoms = [box(0, 0, 5, 10), box(5, 0, 10, 10), box(10, 0, 15, 10),      # a row: walls of 10 m
             box(15, 10, 20, 15),                                           # meets the row at a corner only
             box(40, 0, 50, 10), box(50.2, 4, 53, 6.5),                     # a 2.5 m contact across a 0.2 m gap
             box(80, 0, 90, 10), box(90, 0, 95, 1.5)]                       # a 1.5 m contact: too short
    group, shared = fa.structures(geoms, 2.0)
    assert group == [0, 0, 0, 3, 4, 4, 6, 7]
    assert shared[(0, 1)] == pytest.approx(10.0, abs=0.05) and (0, 2) not in shared
    assert (4, 5) in shared and (6, 7) not in shared
    assert fa.structures([], 2.0) == ([], {})


def _layers(**over):
    base = {"landuse": [], "zoning": [], "nsi": [], "usa": [], "roads": [], "osm_tags": {}, "landmarks": [],
            "missing": []}
    base.update(over)
    return base


def test_structures_do_not_depend_on_the_order_of_the_footprints():
    # RG-09: a lean-to 2.4 m wide, drawn 0.26 m off the house's east wall. The house's outline runs 2.70 m
    # inside the lean-to's 0.3 m buffer, the lean-to's only 2.48 m inside the house's: less 0.6 m, 2.10 m
    # one way and 1.88 m the other, either side of the 2 m a shared wall needs. Measured on the outline of
    # whichever came first, the pair was one structure in one order and two in the other (2 of Media's
    # 3,012 records changed when the list was reversed)
    house, lean = box(0, 0, 10, 8), box(10.26, 3.0, 13.0, 5.4)
    forth, back = fa.structures([house, lean]), fa.structures([lean, house])
    assert forth[0] == [0, 0] and back[0] == [0, 0], "one structure, in either order"
    assert forth[1][(0, 1)] == pytest.approx(2.10, abs=0.01) and back[1] == forth[1], "the longer of the two measures"
    items = [{"id": 1, "geom": house, "props": {}, "h": 7.0}, {"id": 2, "geom": lean, "props": {}, "h": 3.0}]
    one = {r["id"]: r for r in fa.records(items, _layers())}
    two = {r["id"]: r for r in fa.records(items[::-1], _layers())}
    assert one == two and one[2]["piece_of"] == 1 and one[2]["color"] == one[1]["color"]
    # a contact that is too short both ways joins nothing, in either order
    stub = box(10.26, 3.0, 13.0, 5.1)   # 2.1 m wide: 1.80 m and 1.58 m
    assert fa.structures([house, stub])[0] == [0, 1] and fa.structures([stub, house])[0] == [0, 1]


def test_evidence_joins_each_layer_by_geometry():
    items = [{"id": 1, "geom": box(0, 0, 10, 10), "props": {"osm_id": "way/7", "osm_building": "yes",
                                                              "osm_levels": 3}},
             {"id": 2, "geom": box(30, 0, 40, 10), "props": {}},
             {"id": 3, "geom": box(100, 0, 110, 10), "props": {}}]
    layers = _layers(
        landuse=[{"geom": box(-5, -5, 3, 15), "cat": "Residential", "sub": "Residential: Multifamily", "mixed": False},
                 {"geom": box(3, -5, 20, 15), "cat": "Commercial", "sub": "Commercial: Mixed-Use", "mixed": True}],
        zoning=[{"geom": box(-50, -50, 20, 50), "muni": "Town", "label": "MS", "category": "APARTMENT/OFFICE"},
                {"geom": box(20, -50, 90, 50), "muni": "Town", "label": "R-1", "category": "RESIDENTIAL"}],
        nsi=[{"geom": Point(5, 5), "occ": "COM1", "stories": 2},
             {"geom": Point(11.5, 5), "occ": "RES3A", "stories": 2},      # 1.5 m outside footprint 1: snapped
             {"geom": Point(20, 5), "occ": "REL1", "stories": 1}],        # 10 m from both: nobody's
        usa=[{"geom": box(0, 0, 10, 4), "cls": "Commercial", "prim": "Retail Trade"},       # 40 % of footprint 1
             {"geom": box(30, 0, 80, 10), "cls": "Government", "prim": "General Services"},  # a whole block
             {"geom": box(30, 8, 40, 10), "cls": "Residential", "prim": "Single Family Dwelling"},  # 20 %
             {"geom": box(100, 8, 130, 10), "cls": "Commercial", "prim": "Retail Trade"}],  # 20 % of footprint 3
        osm_tags={"way/7": {"building": "retail", "shop": "florist"}},
        landmarks=[{"name": "Corner Shop", "points": [(5.0, 5.0)], "source": "x", "material": "stone"},
                   {"name": "Near Miss", "points": [(44.0, 5.0)], "source": "x", "use": "civic"},   # 4 m off: snapped
                   {"name": "Nowhere", "points": [(200.0, 200.0)], "source": "x", "use": "civic"}],
    )
    p = fa.params(core_zones=[["Town", "MS"]])
    one, two, three = fa.evidence(items, layers, p)
    assert three["usa"] is None, "an outline over a fifth of the footprint describes something else"
    assert one["landuse"]["sub"] == "Commercial: Mixed-Use" and one["landuse"]["share"] == pytest.approx(0.7)
    assert one["zone"] == {"muni": "Town", "label": "MS", "category": "APARTMENT/OFFICE", "core": True}
    assert [x["occ"] for x in one["nsi"]] == ["COM1", "RES3A"]
    assert one["usa"] == {"cls": "Commercial", "prim": "Retail Trade", "own": True}
    assert one["osm"] == {"building": "retail", "shop": "florist", "building:levels": "3"}
    assert one["landmark"]["name"] == "Corner Shop"
    assert two["landuse"] is None and two["zone"]["core"] is False and two["nsi"] == []
    assert two["usa"] == {"cls": "Government", "prim": "General Services", "own": False}
    assert two["osm"] == {} and two["landmark"]["name"] == "Near Miss"
    assert fa.evidence([], layers, p) == []
    # A point two footprints could claim goes to the one whose id sorts
    # first, whatever order they are passed in
    pair = [{"id": 20, "geom": box(0, 0, 10, 10), "props": {}}, {"id": 10, "geom": box(5, 0, 15, 10), "props": {}}]
    shared = _layers(nsi=[{"geom": Point(7, 5), "occ": "RES1", "stories": 2},      # inside both
                          {"geom": Point(7.5, 11), "occ": "COM1", "stories": 1}],   # 1 m from both
                     landmarks=[{"name": "Both", "points": [(7.0, 5.0)], "source": "x", "use": "civic"}])
    for order in (pair, pair[::-1]):
        got = {it["id"]: e for it, e in zip(order, fa.evidence(order, shared, p))}
        assert [x["occ"] for x in got[10]["nsi"]] == ["RES1", "COM1"] and got[20]["nsi"] == []
        assert got[10]["landmark"]["name"] == "Both" and got[20]["landmark"] is None


def test_a_landmark_entry_may_say_how_far_its_point_reaches():
    # An entry for a building the footprint file lacks (a court the LiDAR found inside a block) must not
    # land on the block around it when the court is not among the buildings: "snap_m": 0 marks only a
    # building its point lies in. Media's smaller court is pinned 5 m from the walls around it, inside
    # the 8 m every other entry may reach
    block, court = box(0, 0, 30, 20).difference(box(10, 5, 20, 20)), box(10, 5, 20, 20)
    items = [{"id": 1, "geom": block, "props": {}}, {"id": 2, "geom": court, "props": {}}]
    pin = {"name": "The Court", "points": [(15.0, 12.0)], "source": "x", "use": "outbuilding", "snap_m": 0}
    loose = {k: v for k, v in pin.items() if k != "snap_m"}
    for mark in (pin, loose):
        one, two = fa.evidence(items, _layers(landmarks=[mark]))
        assert one["landmark"] is None and two["landmark"]["name"] == "The Court", "the building the point lies in"
    (alone,) = fa.evidence(items[:1], _layers(landmarks=[loose]))
    assert alone["landmark"]["name"] == "The Court", "5 m off: within the usual reach, the block takes the entry"
    (alone,) = fa.evidence(items[:1], _layers(landmarks=[pin]))
    assert alone["landmark"] is None, "with no reach it marks nothing when the court is not there"
    (near,) = fa.evidence(items[:1], _layers(landmarks=[{**pin, "snap_m": 6.0}]))
    (far,) = fa.evidence(items[:1], _layers(landmarks=[{**pin, "snap_m": 4.0}]))
    assert near["landmark"] is not None and far["landmark"] is None, "an entry's own reach, in meters"


def test_a_landmark_pins_an_addition_plain_whatever_the_rule_says():
    # The rule that tells a court from a wing rests on thin margins (annex_wall_share, DEFAULTS). A
    # reviewed entry backs it: use "outbuilding" with the block's wall color is a plain piece in that
    # color whether the court comes out as high as the eaves, apart from the block or with another id
    yard = box(308, 68, 322, 82)
    u_plan = box(300, 60, 330, 90).difference(box(308, 68, 322, 90))
    items, layers = _town()
    block = {"id": 961, "geom": u_plan, "h": 12.0, "eave": 12.0, "form": "flat", "props": {}}
    layers["landmarks"] = [{"name": "The Court", "points": [(315.0, 75.0)], "source": "the photo", "use": "outbuilding",
                            "material": "brick", "wall_rgb": [164, 104, 82], "snap_m": 0}]
    for bid, geom, eave in ((964, yard, 8.0), (7, yard, 11.9), (964, box(309.5, 69.5, 320.5, 80.5), 8.0)):
        by, _ = _records(items + [block, _addition(bid, geom, eave)], layers, lidar_additions=True)
        court = by[bid]
        assert court["landmark"] == "The Court" and (court["use"], court["use_source"]) == ("outbuilding", "landmark")
        assert court["style"] == facades.PLAIN_STYLE and court["facade"]["s"] == 0 and court["facade"]["b"] == 0
        assert court["color"] == [164, 104, 82] and court["material"] == "brick" and court["piece_of"] is None
        assert all(f["facade"]["s"] == 0 for f in fa.building_fields(court, [_part("body", 308, 68, 322, 82, eave)]))
        assert by[961]["landmark"] is None and by[961]["facade"]["s"] != 0, "the block keeps its windows"
    # without the court among the buildings the entry marks nothing: the block is not made plain
    by, _ = _records(items + [block], layers, lidar_additions=True)
    assert by[961]["landmark"] is None and by[961]["facade"]["s"] != 0


# --- a small town --------------------------------------------------------------------
#
# Main Street runs east-west along y = 0, Cross Street north-south along
# x = 100. Everything stands north of Main Street, so fronts face south
# (0, -1).

MF, SFD, CG = "Residential: Multifamily", "Residential: Single-Family Detached", "Commercial: General"


def _town():
    def b(bid, geom, h, split=False, **props):
        return {"id": bid, "geom": geom, "h": h, "props": {"split": split, **props}}

    items = [
        b(101, box(-150, 12, -144, 24), 6.4, True), b(102, box(-144, 12, -138, 24), 6.4, True),            # a twin
        b(111, box(-120, 12, -115, 22), 11.0, True), b(112, box(-115, 12, -110, 22), 11.0, True),
        b(113, box(-110, 12, -105, 22), 11.0, True),                                                         # a row
        b(201, box(-80, 15, -70, 27), 6.4),                    # a detached house...
        b(202, box(-68, 36, -64, 42), 3.0),                    # ...its shed, 24 m2...
        b(203, box(-79, 34, -71, 41.5), 3.6),                  # ...and its garage, 60 m2, behind it
        b(301, box(-40, 8, -34, 26), 7.5, True), b(302, box(-34, 8, -28, 26), 5.0, True),   # two shops in the core
        b(401, box(0, 10, 25, 30), 5.0),                       # a one-story store
        b(402, box(5, 40, 20, 52), 6.4),                       # a building behind it
        b(403, box(40, 12, 52, 24), 6.4),                      # an office in a house
        b(501, box(130, 20, 160, 50), 9.5),                    # a church...
        b(502, box(165, 20, 175, 30), 6.4),                    # ...and its rectory
        b(601, box(200, 15, 240, 45), 6.0, osm_id="way/9", osm_building="parking"),          # a parking deck
        b(701, box(-96, 120, -86, 132), 6.4),                  # a house far up a drive
        b(801, box(-200, 15, -190, 27), 6.4),                  # one roof in two polygons...
        b(802, box(-190, 17, -186, 25), 6.4),                  # ...the smaller leans on the larger
        b(901, box(-250, 60, -240, 72), 6.4),                  # on woodland, known to no layer
    ]
    layers = _layers(
        landuse=[
            {"geom": box(-160, 5, -100, 60), "cat": "Residential", "sub": MF, "mixed": False},
            {"geom": box(-100, 5, -55, 60), "cat": "Residential", "sub": SFD, "mixed": False},
            {"geom": box(-50, 2, -20, 30), "cat": "Commercial", "sub": "Commercial: Mixed-Use", "mixed": True},
            {"geom": box(-10, 2, 60, 60), "cat": "Commercial", "sub": CG, "mixed": False},
            {"geom": box(120, 5, 180, 60), "cat": "Institutional", "sub": "Institutional: Religious", "mixed": False},
            {"geom": box(190, 5, 250, 60), "cat": "Commercial", "sub": "Parking - " + CG, "mixed": False},
            {"geom": box(-100, 100, -80, 150), "cat": "Residential", "sub": SFD, "mixed": False},
            {"geom": box(-210, 5, -180, 40), "cat": "Residential", "sub": SFD, "mixed": False},
            {"geom": box(-260, 50, -230, 80), "cat": "Wooded", "sub": "Wooded", "mixed": False},
        ],
        zoning=[
            {"geom": box(-50, 0, -20, 30), "muni": "Town", "label": "MS", "category": "APARTMENT/OFFICE"},
            {"geom": box(-20, 0, 60, 60), "muni": "Town", "label": "C", "category": "COMMERCIAL"},
        ],
        nsi=[
            {"geom": Point(-75, 20), "occ": "RES1-2SWB", "stories": 2},
            {"geom": Point(12, 20), "occ": "COM1", "stories": 1},
            {"geom": Point(46, 18), "occ": "COM4", "stories": 2},
            {"geom": Point(170, 25), "occ": "RES1-2SWB", "stories": 2},
            {"geom": Point(-195, 20), "occ": "RES1-2SWB", "stories": 2},
        ],
        roads=[LineString([(-300, 0), (300, 0)]), LineString([(100, -200), (100, 200)])],
    )
    return items, layers


def _records(items=None, layers=None, **over):
    town_items, town_layers = _town()
    items = town_items if items is None else items
    layers = town_layers if layers is None else layers
    recs = fa.records(items, layers, fa.params(core_zones=[["Town", "MS"]], **over))
    return {r["id"]: r for r in recs}, recs


SOUTH = [[0.0, -1.0]]


def test_a_twin_cut_in_two_units():
    by, _ = _records()
    left, right = by[101], by[102]
    for r in (left, right):
        assert (r["use"], r["use_source"], r["style"]) == ("house", "landuse", "twin")
        assert (r["attachment"], r["attachment_source"], r["units"]) == ("twin", "units", 2)
        # 6.4 m of roof height: counted as 5.2 m of wall under a pitched roof, two stories
        assert r["stories"] == 2 and r["record"]["floor_m"] == 3.2 and r["wall_m"] == 6.4
        assert r["front"] == SOUTH and r["front_m"] == 12.0, "the party wall faces no street"
        assert r["spec"]["porch"] and not r["spec"]["storefront"] and not r["spec"]["cornice"]
        assert r["facade"]["b"] == facades.BAND_PORCH and r["facade"]["d"] == [0.0, -1.0, 0.0, 0.0]
        assert not r["outbuilding"] and r["piece_of"] is None
    # one brick for both halves, each in its own tone
    assert left["material"] == right["material"] and left["record"]["color_key"] == right["record"]["color_key"]
    assert left["structure"] == right["structure"] == 101
    assert max(abs(a - b) for a, b in zip(left["color"], right["color"])) <= 2 * (facades.TONE + facades.TINT)


def test_a_row_of_three_units():
    by, _ = _records()
    for bid in (111, 112, 113):
        r = by[bid]
        assert (r["style"], r["attachment"], r["attachment_source"], r["units"]) == ("row_porch", "row", "units", 3)
        assert r["stories"] == 3 and r["front"] == SOUTH
        assert r["spec"]["porch"] and not r["spec"]["cornice"], "Media's rows have porches, not Philadelphia's cornices"
    assert len({by[i]["material"] for i in (111, 112, 113)}) == 1


def test_a_house_its_shed_and_its_garage():
    by, _ = _records()
    house, shed, garage = by[201], by[202], by[203]
    assert (house["style"], house["attachment"], house["attachment_source"]) == ("detached", "detached", "landuse")
    assert house["spec"]["porch"] and house["front"] == SOUTH and house["nsi_stories"] == 2
    for r in (shed, garage):
        assert r["outbuilding"] and r["style"] == facades.PLAIN_STYLE
        assert r["facade"]["s"] == 0 and r["facade"]["b"] == 0 and "d" not in r["facade"], "plain walls"
        assert r["color"] == r["facade"]["w"] and r["front"] == []
        assert r["attachment"] is None
    assert garage["front_m"] is None, "the house stands between the garage and the street"


def test_shops_in_the_core_get_storefronts_and_a_cornice():
    by, _ = _records()
    tall, low = by[301], by[302]
    for r in (tall, low):
        assert (r["use"], r["style"], r["use_source"]) == ("mixed", "mixed_storefront", "landuse")
        assert r["spec"]["storefront"] and r["spec"]["cornice"] and not r["spec"]["porch"]
        assert r["facade"]["b"] == facades.BAND_STOREFRONT | facades.BAND_CORNICE
        assert r["front"] == SOUTH and r["facade"]["d"] == [0.0, -1.0, 0.0, 0.0]
    assert (tall["stories"], low["stories"]) == (2, 1), "a 5 m shop is one story with a parapet"
    # shop glass: lighter than a plain window, or render.js's shopfront comes out black
    assert tall["facade"]["g"] == low["facade"]["g"] == fa.DEFAULTS["shop_window_rgb"]
    assert by[201]["facade"]["g"] == list(facades.WINDOW_RGB["default"]), "a house keeps the usual window"
    dark, _ = _records(shop_window_rgb=None)
    assert dark[301]["facade"]["g"] == list(facades.WINDOW_RGB["default"])
    # The shopfront band fills its floor. On a one-story shop the floor stops
    # short of the wall's top, which stays a parapet in the wall color (and
    # low enough that no second row of windows starts in it)
    assert tall["facade"]["f"] == 3.75 and low["facade"]["f"] == 3.91
    assert low["wall_m"] - low["facade"]["f"] < 0.3 * low["facade"]["f"]
    assert tall["record"]["color_key"] != low["record"]["color_key"], "each front its own color"


def test_a_store_an_office_in_a_house_and_a_building_behind():
    by, _ = _records()
    store, behind, office = by[401], by[402], by[403]
    assert (store["use"], store["style"], store["stories"]) == ("retail", "commercial", 1)
    assert store["spec"]["storefront"] and store["spec"]["cornice"]
    assert store["facade"]["s"] == facades.STYLE_IDS["commercial"]
    # Only NSI says it is a shop; the shops in the core are shops by their zone
    assert store["storefront_by"] == "inventory" and by[301]["storefront_by"] == "core"
    assert office["storefront_by"] is None
    cautious, _ = _records(inventory_storefronts=False)
    assert not cautious[401]["spec"]["storefront"] and cautious[401]["spec"]["cornice"]
    assert cautious[401]["facade"]["s"] == facades.STYLE_IDS["commercial"] and "d" not in cautious[401]["facade"]
    assert cautious[301]["spec"]["storefront"], "the core keeps its shopfronts"
    assert cautious[401]["storefront_by"] is None, "no band, nothing to account for"
    # a cafe OSM knows is a shop by OSM, switch or no switch
    items, layers = _town()
    next(it for it in items if it["id"] == 401)["props"].update(osm_building="yes", osm_amenity="cafe")
    tagged, _ = _records(items, layers, inventory_storefronts=False)
    assert tagged[401]["spec"]["storefront"] and tagged[401]["storefront_by"] == "osm"
    assert (office["use"], office["style"]) == ("office", "detached"), "an office in an old house keeps its front"
    assert office["spec"]["porch"] and not office["spec"]["storefront"]
    assert behind["use"] == "commercial" and behind["style"] == "other"
    assert behind["front_m"] is None and behind["front"] == [] and "d" not in behind["facade"]
    assert behind["facade"]["b"] == 0 and behind["facade"]["s"] > 0, "windows, no bands"
    # with the roof form known, a flat-roofed office is a small office building
    items, layers = _town()
    for it in items:
        it["form"] = "flat"
    flat, _ = _records(items, layers)
    assert flat[403]["style"] == "other" and not flat[403]["spec"]["porch"]


def test_inventory_only_shopfronts_can_be_kept_to_flat_roofs():
    # L-11, decision D12: where only the modelled inventories say "shop", the band goes on flat-roofed
    # buildings only (of Media's 63, the 17 under pitched or mixed roofs include house-like buildings in
    # lawns) and never on a building the LiDAR found alone (one was an entrance canopy)
    def town(form, **extra):
        items, layers = _town()
        store = next(it for it in items if it["id"] == 401)
        store["form"] = form
        store.update(extra)
        for it in items:
            if it["id"] in (301, 302):
                it["form"] = "pitched"   # shops by their zone, whatever their roofs
        return items, layers

    for form, band in (("flat", True), ("pitched", False), ("mixed", False), (None, False)):
        by, _ = _records(*town(form), inventory_storefronts="flat")
        store = by[401]
        assert store["spec"]["storefront"] is band, form
        assert store["storefront_by"] == ("inventory" if band else None)
        assert (store["use"], store["style"]) == ("retail", "commercial") and store["spec"]["cornice"], "still a store"
        assert ("d" in store["facade"]) is band, "no band, no street direction (it would mean every wall)"
        assert by[301]["spec"]["storefront"] and by[301]["storefront_by"] == "core"
        assert by[302]["spec"]["storefront"], "the core keeps its shopfronts under any roof"
    lidar, _ = _records(*town("flat", source="lidar"), inventory_storefronts="flat")
    assert not lidar[401]["spec"]["storefront"] and lidar[401]["storefront_by"] is None, "flat, but found by LiDAR"
    # the default is what it was: every inventory shop, under any roof and on any building
    for items, layers in (town("pitched"), town("flat", source="lidar"), town(None)):
        assert _records(items, layers)[0][401]["storefront_by"] == "inventory"
        assert _records(items, layers, inventory_storefronts=False)[0][401]["storefront_by"] is None
    # a cafe OpenStreetMap knows is a shop by OSM under any roof and in any mode
    items, layers = town("pitched")
    next(it for it in items if it["id"] == 401)["props"].update(osm_building="yes", osm_amenity="cafe")
    assert _records(items, layers, inventory_storefronts="flat")[0][401]["storefront_by"] == "osm"
    # a mistyped mode must not pass for "all of them"
    with pytest.raises(ValueError, match="inventory_storefronts"):
        _records(*town("flat"), inventory_storefronts="flats")


def test_large_painted_buildings_draw_from_the_neutral_paint_colors():
    # L-09: sage-green and slate-blue walls on a shopping center, a four-story block, a drugstore. With
    # "neutral_paint_m2" a painted building of that size or more says "neutral" in its record
    # (facades.NEUTRAL), and so do its pieces; small shopfronts keep every color
    sage, slate = (154, 168, 152), (124, 140, 156)
    items, layers = _town()
    layers["landuse"].append({"geom": box(990, 2, 3500, 60), "cat": "Commercial", "sub": CG, "mixed": False})
    layers["roads"].append(LineString([(900, 0), (3600, 0)]))
    extra = []
    for k in range(80):   # along the street: 40 stores of 400 m2, 40 of 120 m2, each with an NSI shop point
        e0, big = 1000 + 30 * k, k % 2 == 0
        geom = box(e0, 10, e0 + 20, 30) if big else box(e0, 10, e0 + 10, 22)
        extra.append({"id": 7000 + k, "geom": geom, "h": 5.0, "form": "flat", "props": {}})
        layers["nsi"].append({"geom": geom.representative_point(), "occ": "COM1", "stories": 1})
    def base(rec):
        pal = facades.PALETTES[rec["material"]]
        return min(pal, key=lambda rgb: sum(abs(a - b) for a, b in zip(rgb, rec["color"])))

    # the rear piece of a large store that was sage or slate: the same roof drawn again
    first, _ = _records(items + extra, layers)
    lead = next(it for it in extra if it["geom"].area > 300 and first[it["id"]]["material"] == "painted"
                and base(first[it["id"]]) in (sage, slate))
    lead_id, e0 = lead["id"], lead["geom"].bounds[0]
    rear = {"id": 7900, "geom": box(e0, 30, e0 + 12, 36), "h": 5.0, "eave": 5.0, "form": "flat", "props": {}}
    by, _ = _records(items + extra + [rear], layers, neutral_paint_m2=300.0)
    old, _ = _records(items + extra + [rear], layers)
    painted = [it for it in extra if by[it["id"]]["material"] == "painted"]
    large = [it for it in painted if it["geom"].area >= 300]
    small = [it for it in painted if it["geom"].area < 300]
    assert len(large) >= 5 and len(small) >= 5, "enough of both to see the rule"
    assert {by[it["id"]]["use"] for it in extra} == {"retail"}
    for it in extra:
        r = by[it["id"]]
        assert bool(r["record"].get("neutral")) == (r["material"] == "painted" and it["geom"].area >= 300), it["id"]
        assert "neutral" not in old[it["id"]]["record"], "without the option no record says it"
    assert all(base(by[it["id"]]) in facades.NEUTRAL["painted"] for it in large)
    assert any(base(old[it["id"]]) in (sage, slate) for it in large), "some of them were sage or slate before"
    assert any(base(by[it["id"]]) in (sage, slate) for it in small), "small shopfronts keep the strong colors"
    assert all(by[it["id"]]["color"] == old[it["id"]]["color"] for it in small)
    assert all(by[it["id"]]["color"] == old[it["id"]]["color"] for it in extra if it not in painted)
    kept = [it for it in large if base(old[it["id"]]) not in (sage, slate)]
    assert kept and all(by[it["id"]]["color"] == old[it["id"]]["color"] for it in kept), "a neutral one is left alone"
    # the piece (72 m2: under the size on its own) wears its lead's wall, in the lead's neutral color
    assert by[7900]["piece_of"] == lead_id and by[7900]["color"] == by[lead_id]["color"] != old[lead_id]["color"]
    assert by[7900]["record"].get("neutral") is True and base(by[7900]) in facades.NEUTRAL["painted"]
    assert old[7900]["color"] == old[lead_id]["color"] and base(old[7900]) in (sage, slate)
    # the size is a parameter
    huge, _ = _records(items + extra + [rear], layers, neutral_paint_m2=5000.0)
    assert all(huge[it["id"]]["color"] == old[it["id"]]["color"] for it in extra)


def test_a_church_and_its_rectory():
    by, _ = _records()
    church, rectory = by[501], by[502]
    assert (church["use"], church["style"], church["stories"]) == ("worship", "institutional", 2)
    assert church["facade"]["b"] == 0 and church["material"] in {m for m, _ in fa.MATERIAL_MIX["worship"]}
    assert (rectory["use"], rectory["style"]) == ("house", "detached")
    # a lower nave is one tall story of windows, not clamped to 5 m floors
    items, layers = _town()
    next(it for it in items if it["id"] == 501)["h"] = 7.0
    low, _ = _records(items, layers)
    assert low[501]["stories"] == 1 and low[501]["facade"]["f"] == 7.0


def test_a_parking_deck_and_a_corner():
    by, _ = _records()
    deck = by[601]
    assert (deck["use"], deck["use_source"], deck["style"]) == ("parking", "osm", "parking")
    assert deck["spec"].get("wide") and deck["facade"]["b"] == facades.BAND_GLASS
    assert deck["facade"]["g"] == list(facades.WINDOW_RGB["void"]) and deck["material"] == "concrete"
    assert deck["stories"] == 2 and deck["facade"]["f"] == 3.0
    # The church stands at the corner of Cross Street but has no front bands; a
    # shop there would wrap the corner, a house would not
    items, layers = _town()
    corner = {"id": 950, "geom": box(105, 8, 117, 20), "h": 7.5, "props": {}}
    layers["landuse"].append({"geom": box(102, 2, 119, 22), "cat": "Commercial", "sub": "Commercial: Mixed-Use",
                              "mixed": True})
    by, _ = _records(items + [corner], layers)
    assert by[950]["front"] == [[-1.0, 0.0], [0.0, -1.0]] and by[950]["facade"]["d"] == [-1.0, 0.0, 0.0, -1.0]
    assert by[950]["storefront_by"] == "landuse", "mixed-use land outside the core zone"
    layers["landuse"][-1] = {"geom": box(102, 2, 119, 22), "cat": "Residential", "sub": SFD, "mixed": False}
    by, _ = _records(items + [corner], layers)
    assert by[950]["front"] == [[-1.0, 0.0]], "a house has one front: the nearer street"
    # and so has a free-standing store (here one only NSI knows): one shopfront, not two dark walls
    layers["landuse"][-1] = {"geom": box(102, 2, 119, 22), "cat": "Commercial", "sub": CG, "mixed": False}
    layers["nsi"].append({"geom": Point(110, 14), "occ": "COM1", "stories": 1})
    corner["h"] = 5.0
    by, _ = _records(items + [corner], layers)
    assert (by[950]["use"], by[950]["style"]) == ("retail", "commercial")
    assert by[950]["spec"]["storefront"] and by[950]["front"] == [[-1.0, 0.0]]


def test_a_back_street_is_not_a_second_front():
    # A shop that runs through the block: Main Street in front, a back street
    # behind. The corner rule takes a side street (a wall at right angles),
    # not the rear wall
    items, layers = _town()
    layers["roads"].append(LineString([(-300, 40), (60, 40)]))
    by, _ = _records(items, layers)
    assert by[301]["front_m"] == 8.0 and by[301]["front"] == SOUTH
    assert by[301]["facade"]["d"] == [0.0, -1.0, 0.0, 0.0]


def test_a_house_that_sees_no_street_gets_no_porch_band():
    # compact() without "d" means every wall: a porch on all four sides. So
    # the band is dropped, not the direction
    by, _ = _records()
    far = by[701]
    assert far["use"] == "house" and far["front_m"] is None and far["front"] == []
    assert not far["spec"]["porch"] and far["facade"]["b"] == 0 and "d" not in far["facade"]
    assert far["facade"]["s"] == facades.STYLE_IDS["detached"], "still a house with windows"
    reach, _ = _records(front_reach_m=130.0)
    assert reach[701]["spec"]["porch"] and reach[701]["front"] == SOUTH


def test_a_piece_wears_the_wall_of_the_footprint_it_leans_on():
    by, _ = _records()
    lead, piece = by[801], by[802]
    assert piece["piece_of"] == 801 and lead["piece_of"] is None
    assert piece["color"] == lead["color"] and piece["material"] == lead["material"]
    assert piece["use"] == lead["use"] == "house" and piece["style"] == lead["style"]
    assert piece["seed"] == lead["seed"] == 801
    assert not piece["outbuilding"]


def test_a_piece_takes_the_use_of_its_lead_whatever_land_it_stands_on():
    # The smaller polygon of the pair lies across the lot line, on land the
    # land-use layer calls commercial: it is still part of the house
    items, layers = _town()
    layers["landuse"].insert(0, {"geom": box(-190.5, 10, -185, 30), "cat": "Commercial", "sub": CG, "mixed": False})
    by, _ = _records(items, layers)
    lead, piece = by[801], by[802]
    assert piece["votes"]["landuse"] == "commercial" and lead["votes"]["landuse"] == "house"
    assert (piece["use"], piece["use_source"], piece["style"]) == ("house", "landuse", lead["style"])
    assert piece["disagree"] == ["landuse"], "its own land use names another family than the use it was given"
    assert piece["color"] == lead["color"]


def _strip_behind_the_house(eave=6.0, h=7.0, **props):
    """The town with eave heights on the house 801 and its piece 802, plus a strip of 25 m2 along the
    house's rear wall: the same roof drawn again by a second source, too small to be a house."""
    items, layers = _town()
    for it in items:
        if it["id"] in (801, 802):
            it["eave"] = 6.0
    strip = {"id": 803, "geom": box(-200, 27, -190, 29.5), "h": h, "props": dict(props)}
    if eave is not None:
        strip["eave"] = eave
    return items + [strip], layers


def test_a_tall_piece_leaning_on_a_larger_building_wears_its_windows():
    # RG-05: 18 of Media's buildings were windowless bays in a wall of windows, up to 18 m tall: a strip
    # under tiny_area_m2 was a shed whatever its height read
    by, _ = _records(*_strip_behind_the_house())
    lead, piece = by[801], by[803]
    assert piece["piece_of"] == 801 and not piece["outbuilding"]
    assert (piece["use"], piece["use_source"], piece["style"]) == (lead["use"], lead["use_source"], lead["style"])
    assert piece["facade"]["s"] == lead["facade"]["s"] == facades.STYLE_IDS["detached"], "windows, like the house"
    assert (piece["color"], piece["material"], piece["seed"]) == (lead["color"], lead["material"], lead["seed"])
    assert (piece["attachment"], piece["stories"], piece["facade"]["f"]) == ("detached", 2, 3.0)
    assert piece["front"] == [] and piece["facade"]["b"] == 0, "the house stands between it and the street: no porch"
    # the lead itself and the piece 802 are what they were
    plain, _ = _records(*_town())
    assert {k: v for k, v in by[801].items() if k not in ("wall_m", "record", "spec", "facade")} == \
        {k: v for k, v in plain[801].items() if k not in ("wall_m", "record", "spec", "facade")}
    # with the roof height alone (no eave): tall from outbuilding_height_m
    by, _ = _records(*_strip_behind_the_house(eave=None, h=7.0))
    assert not by[803]["outbuilding"] and by[803]["style"] == by[801]["style"]


def test_a_low_piece_leaning_on_a_larger_building_stays_a_shed_in_its_wall_color():
    by, _ = _records(*_strip_behind_the_house(eave=3.0, h=3.6))
    lead, piece = by[801], by[803]
    assert piece["outbuilding"] and piece["style"] == facades.PLAIN_STYLE and piece["facade"]["s"] == 0
    assert piece["piece_of"] == 801 and piece["color"] == lead["color"], "an attached shed wears the house's wall"
    by, _ = _records(*_strip_behind_the_house(eave=None, h=5.0))
    assert by[803]["outbuilding"]
    # a garage OpenStreetMap knows is a garage at any height
    by, _ = _records(*_strip_behind_the_house(osm_building="garage"))
    assert by[803]["outbuilding"] and by[803]["facade"]["s"] == 0


def test_a_tall_piece_leaning_on_a_garage_is_still_a_shed():
    # The rule is for a strip of a building's own roof. Beside a garage (203: 60 m2, 3.6 m) a tall scrap
    # is a crown over a shed, and stays what its size says
    items, layers = _town()
    scrap = {"id": 204, "geom": box(-79, 41.5, -71, 44.0), "h": 7.0, "eave": 6.0, "props": {}}   # 20 m2 behind it
    by, _ = _records(items + [scrap], layers)
    assert by[203]["outbuilding"] and by[204]["outbuilding"] and by[204]["facade"]["s"] == 0
    assert by[204]["piece_of"] == 203


def test_a_piece_takes_the_whole_look_of_its_lead_not_one_of_its_own():
    # An office block of 350 m2 with a flat roof (style "other") and a strip of its roof drawn by a second
    # source. By its own size and pitched roof the strip would be "an office in a house": a detached house
    # with a porch, glued to an office block
    items, layers = _town()
    block = {"id": 451, "geom": box(26, 62, 51, 76), "h": 9.0, "eave": 9.0, "form": "flat", "props": {}}
    strip = {"id": 452, "geom": box(51, 62, 54, 76), "h": 9.0, "eave": 8.5, "form": "pitched", "props": {}}
    layers["landuse"].append({"geom": box(20, 60.5, 60, 80), "cat": "Commercial", "sub": "Commercial: Office",
                              "mixed": False})
    layers["roads"].append(LineString([(-300, 90), (300, 90)]))   # a street behind: both see it
    by, _ = _records(items + [block, strip], layers)
    lead, piece = by[451], by[452]
    assert (lead["use"], lead["style"]) == ("office", "other")
    assert piece["piece_of"] == 451 and (piece["use"], piece["style"]) == ("office", "other")
    assert not piece["spec"]["porch"] and piece["facade"]["s"] == lead["facade"]["s"]
    assert piece["stories"] == lead["stories"] == 3, "counted like its lead: 3.2 m floors, not a house's steps"
    alone, _ = _records(items + [strip], layers)
    assert alone[452]["style"] == "detached" and alone[452]["spec"]["porch"], "on its own it is a house-sized office"


def _addition(bid, geom, eave, top=None):
    """A building the LiDAR found alone, as pixelmedia.roofs hands it over: no properties at all."""
    return {"id": bid, "geom": geom, "top_m": eave + 1.0 if top is None else top, "eave_m": eave, "source": "lidar"}


def _house_with(*additions, **over):
    """The town's house 801 (120 m2) with an eave height of 6.0 m (two floors of 3.0 m), its piece 802,
    and buildings the LiDAR found alone; records with "lidar_additions" on."""
    items, layers = _town()
    for it in items:
        if it["id"] in (801, 802):
            it["eave"] = 6.0
    return _records(items + list(additions), layers, lidar_additions=True, **over)[0]


def test_a_lidar_only_piece_along_a_footprint_building_takes_its_record():
    # L-06: a wing, an addition or a court the footprint file lacks is part of the building it lies along.
    # In Media 22 of the 96 such pieces stood for themselves and 10 wore another wall color (West End
    # Flats' court: buff apartment walls with windows inside a brick block)
    wing = _addition(811, box(-200, 27, -187, 39), 5.8)   # 156 m2 along the rear wall: larger than the house
    by = _house_with(wing)
    house, piece = by[801], by[811]
    assert piece["piece_of"] == 801 and house["piece_of"] is None, "the addition leans on the building, not the reverse"
    assert (piece["use"], piece["use_source"], piece["style"]) == (house["use"], house["use_source"], house["style"])
    assert (piece["color"], piece["material"], piece["seed"]) == (house["color"], house["material"], 801)
    assert not piece["outbuilding"] and piece["facade"]["s"] == house["facade"]["s"] != 0
    assert piece["stories"] == 2, "5.8 m against the house's 6.0 m: as high as its eaves, the same floors"
    assert by[802]["piece_of"] == 801, "and the footprint piece is what it was"
    # without the option: as it was. The larger roof is the lead, and the house is a piece of the addition
    items, layers = _town()
    old, _ = _records(items + [wing], layers)
    assert old[801]["piece_of"] == 811 and old[811]["piece_of"] is None
    # The addition does not stand between the house and a larger footprint it leans on: with a neighbour
    # of 138 m2 on its west wall (larger than the house, smaller than the wing) the house is that
    # neighbour's piece, as it would be without the wing, and the wing follows
    larger = {"id": 836, "geom": box(-211.5, 15, -200, 27), "h": 7.0, "eave": 6.0, "props": {}}
    by = _house_with(wing, larger)
    assert by[836]["piece_of"] is None and by[801]["piece_of"] == 836 and by[811]["piece_of"] == 836
    assert by[811]["color"] == by[801]["color"] == by[836]["color"]


def test_a_lidar_only_piece_lower_than_the_eaves_it_lies_along_is_plain():
    # A deck, a porch roof, a garage: under the building's roofline and low, in its wall color
    low = _addition(812, box(-200, 27, -187, 39), 4.0)   # 156 m2, 4.0 m: one of the house's two floors
    by = _house_with(low)
    house, piece = by[801], by[812]
    assert piece["piece_of"] == 801 and piece["outbuilding"] and piece["style"] == facades.PLAIN_STYLE
    assert piece["facade"]["s"] == 0 and piece["facade"]["b"] == 0 and piece["color"] == house["color"]
    items, layers = _town()
    for it in items:
        if it["id"] in (801, 802):
            it["eave"] = 6.0
    off, _ = _records(items + [low], layers)
    assert not off[812]["outbuilding"] and off[812]["facade"]["s"] != 0, "by its size alone it was a house of its own"
    # "lower" is half a floor of the building or more: 4.6 m still holds the house's two floors of 3.0 m,
    # and is no annex whatever else is true of it (here: with every wall share a podium)
    assert not _house_with(_addition(813, box(-200, 27, -187, 39), 4.6), annex_wall_share=1.0)[813]["outbuilding"]
    assert _house_with(_addition(813, box(-200, 27, -187, 39), 4.4), annex_wall_share=1.0)[813]["outbuilding"]
    # a strip as high as the eaves is the building's own roof, however small
    strip = _house_with(_addition(814, box(-200, 27, -190, 29), 6.1))[814]   # 20 m2
    assert not strip["outbuilding"] and strip["style"] == house["style"] and strip["piece_of"] == 801
    # and one with no height at all is plain
    assert _house_with({"id": 815, "geom": box(-200, 27, -190, 29), "source": "lidar"})[815]["outbuilding"]


def _block_with(*additions, plan=None, **over):
    """A block of 900 m2 that no layer knows (commercial by its size: four floors of 3.0 m under eaves of
    12.0 m) at 300..330 east, 60..90 north, with buildings the LiDAR found alone; records with
    "lidar_additions" on. plan: another outline for the block (a ring, a U or an L around a court)."""
    items, layers = _town()
    block = {"id": 961, "geom": box(300, 60, 330, 90) if plan is None else plan, "h": 12.0, "eave": 12.0,
             "form": "flat", "props": {}}
    return _records(items + [block, *additions], layers, lidar_additions=True, **over)[0]


def test_a_lower_addition_is_plain_only_when_it_is_low_a_podium_or_a_court():
    # R-facades-trees-01: "holds fewer of the building's floors than the building" alone made wings
    # windowless blocks beside windowed walls. Of the 17 additions of 5.5 m or more it made plain in
    # Media, 11 are wings by the photo, the LiDAR and the render (151 m2 and 9.3 m against a block of
    # 12.1 m; a new house of 174 m2). A lower addition is an annex only when it is also low (under the
    # eave of an outbuilding), a podium (under half the building's wall) or a court (the building stands
    # around it)
    east = lambda bid, eave: _addition(bid, box(330, 62, 342, 75), eave)   # noqa: E731  156 m2 on the east wall
    by = _block_with(east(962, 9.3))
    block, wing = by[961], by[962]
    assert (block["use"], block["style"], block["wall_m"], block["stories"]) == ("commercial", "other", 12.0, 4)
    assert wing["piece_of"] == 961 and not wing["outbuilding"], "9.3 m against 12.0 m: three of its four floors, a wing"
    assert (wing["style"], wing["color"], wing["stories"]) == (block["style"], block["color"], 3)
    assert wing["facade"]["s"] == block["facade"]["s"] != 0 and wing["facade"]["f"] == 3.1, "windows, on its own floors"
    # a podium: under half the building's wall
    assert _block_with(east(962, 5.9))[962]["outbuilding"], "5.9 m against 12.0 m"
    low = _block_with(east(962, 6.1))[962]
    assert not low["outbuilding"] and low["facade"]["s"] != 0, "6.1 m: over half, a low wing with windows"
    assert _block_with(east(962, 6.1), annex_wall_share=0.6)[962]["outbuilding"], "the share is a parameter"
    # low: under the eave of an outbuilding, against a house of 6.0 m (half of it is 3.0 m)
    rear = lambda bid, eave: _addition(bid, box(-200, 27, -187, 39), eave)   # noqa: E731
    assert _house_with(rear(963, 4.1))[963]["outbuilding"]
    wing = _house_with(rear(963, 4.3))
    assert not wing[963]["outbuilding"] and wing[963]["style"] == wing[801]["style"], "4.3 m: a one-story wing"
    assert (wing[963]["stories"], wing[963]["color"]) == (1, wing[801]["color"])
    assert _house_with(rear(963, 4.3), outbuilding_eave_m=4.5)[963]["outbuilding"], "the module's own measure of low"
    # a court: the building stands around it. A ring, then a U (three sides), then an L (two)
    yard = box(308, 68, 322, 82)
    ring = box(300, 60, 330, 90).difference(yard)
    u_plan = box(300, 60, 330, 90).difference(box(308, 68, 322, 90))
    l_plan = box(300, 60, 330, 90).difference(box(308, 68, 330, 90))
    for plan, share in ((ring, 1.0), (u_plan, 44 / 56), (l_plan, 30 / 56)):
        assert fa._enclosed(yard, plan, 1.0) == pytest.approx(share, abs=0.005)
    for plan in (ring, u_plan):
        court = _block_with(_addition(964, yard, 8.0), plan=plan)
        assert court[964]["outbuilding"] and court[964]["facade"]["s"] == 0, "8.0 m of 12.0 m, enclosed: a court"
        assert court[964]["piece_of"] == 961 and court[964]["color"] == court[961]["color"]
        high = _block_with(_addition(964, yard, 10.6), plan=plan)[964]
        assert not high["outbuilding"] and high["facade"]["s"] != 0, "as high as the eaves around it: the block's roof"
    open_ = _block_with(_addition(964, yard, 8.0), plan=l_plan)
    assert not open_[964]["outbuilding"] and open_[964]["facade"]["s"] != 0, "walls on two sides: a wing in the corner"
    assert _block_with(_addition(964, yard, 8.0), plan=l_plan, annex_enclosed_share=0.5)[964]["outbuilding"]
    # a court traced a cell off the walls around it is a court all the same: its outline lies within
    # annex_reach_m of them
    inner = box(308.4, 68.4, 321.6, 81.6)
    assert fa._enclosed(inner, ring, 1.0) == pytest.approx(1.0) and fa._enclosed(inner, ring, 0.3) == 0.0
    assert _block_with(_addition(964, inner, 8.0), plan=ring)[964]["outbuilding"]
    assert not _block_with(_addition(964, inner, 8.0), plan=ring, annex_reach_m=0.3)[964]["outbuilding"]


def test_which_building_a_lidar_only_piece_lies_along():
    # Between two footprint buildings it belongs to the larger, as a footprint piece does; a piece that
    # touches none stands for itself, as before
    link = _addition(816, box(-206, 23, -200, 31), 5.0)        # 4 m of the house's west wall, 6 m of the hall's
    hall = {"id": 820, "geom": box(-206, 31, -196, 39), "h": 9.0, "eave": 8.0, "props": {}}   # 80 m2: the smaller
    by = _house_with(link, hall)
    assert by[816]["piece_of"] == 801 and by[816]["color"] == by[801]["color"] != by[820]["color"]
    assert not by[816]["outbuilding"], "5.0 m against the house's 6.0 m (two floors of 3.0 m): its two floors"
    assert by[820]["piece_of"] is None and by[801]["piece_of"] is None, "the two buildings stay two"
    assert _house_with(_addition(816, box(-206, 23, -200, 31), 4.0), hall)[816]["outbuilding"]
    # A third polygon behind an addition belongs, through it, to the building the addition lies along
    # (in Media a 47 m2 footprint behind a 151 m2 addition of a 787 m2 block): one wall color for all three
    wing = _addition(811, box(-200, 27, -187, 39), 5.8)
    behind = {"id": 827, "geom": box(-200, 39, -194, 46), "h": 6.5, "eave": 6.0, "props": {}}   # 42 m2 on the wing only
    by = _house_with(wing, behind)
    assert by[811]["piece_of"] == 801 and by[827]["piece_of"] == 801 and by[801]["piece_of"] is None
    assert by[827]["color"] == by[811]["color"] == by[801]["color"]
    free = _house_with(_addition(817, box(-230, 60, -222, 70), 6.0))[817]
    assert free["piece_of"] is None and free["use_source"] == "default" and not free["outbuilding"]
    # two additions that touch only each other: the smaller leans on the larger, as footprints do
    pair = _house_with(_addition(818, box(-230, 60, -220, 70), 6.0), _addition(819, box(-220, 62, -216, 68), 6.0))
    assert pair[819]["piece_of"] == 818 and pair[818]["piece_of"] is None
    # ...and is a piece like any other: no annex of it, however low. Only a footprint building has annexes
    # (120 m2 and 4.0 m beside a new building of 200 m2 and three floors: its wing, with its windows)
    pair = _house_with(_addition(818, box(-235, 80, -215, 90), 9.0), _addition(819, box(-215, 80, -203, 90), 4.0))
    assert pair[818]["stories"] == 3 and pair[819]["piece_of"] == 818 and not pair[819]["outbuilding"]
    assert pair[819]["facade"]["s"] == pair[818]["facade"]["s"] != 0 and pair[819]["color"] == pair[818]["color"]
    # beside a garage (203: a shed) an addition is judged on its own, like any piece
    by = _house_with(_addition(821, box(-79, 41.5, -69, 52), 6.0))
    assert by[203]["outbuilding"] and not by[821]["outbuilding"] and by[821]["piece_of"] is None
    # a landmark found by the LiDAR alone keeps its own record
    items, layers = _town()
    layers["landmarks"] = [{"name": "Round Tank", "points": [(-195.0, 30.0)], "source": "the photo", "use": "utility",
                            "wall_rgb": [230, 230, 226]}]
    by, _ = _records(items + [_addition(822, box(-200, 27, -190, 33), 6.0)], layers, lidar_additions=True)
    assert by[822]["landmark"] == "Round Tank" and by[822]["piece_of"] is None and by[822]["color"] == [230, 230, 226]
    # ...also one that ends under its neighbour's eaves: it is what its entry says, not an annex
    layers["landmarks"] = [{"name": "Old Hall", "points": [(-195.0, 30.0)], "source": "a plaque", "use": "civic"}]
    by, _ = _records(items + [_addition(822, box(-200, 27, -190, 33), 3.0)], layers, lidar_additions=True)
    assert (by[822]["use"], by[822]["style"], by[822]["outbuilding"]) == ("civic", "institutional", False)
    # An addition between a footprint building and a larger addition that belongs to another building
    # goes with the footprint building it touches, not through the other addition to that one's host
    lean = _addition(829, box(-204, 21, -200, 33), 6.0)         # 48 m2: 6 m of the house's west wall
    other = _addition(828, box(-204, 33, -190, 45), 7.6)        # 168 m2: touches `lean` and the hall, not the house
    hall = {"id": 820, "geom": box(-190, 33, -180, 45), "h": 9.0, "eave": 8.0, "props": {}}
    by = _house_with(lean, other, hall)
    assert by[828]["piece_of"] == 820 and by[829]["piece_of"] == 801
    assert by[829]["color"] == by[801]["color"] != by[820]["color"] == by[828]["color"]


def test_an_addition_is_judged_against_the_building_it_lies_along():
    # R-facades-trees-05: the annex test read the record of the addition's lead followed up to the root,
    # not of the building it lies along. A house of three floors (9.6 m), its rear wing (a footprint of
    # 48 m2 and 4.6 m, a piece of the house) and an addition the LiDAR found, as high as the wing and
    # touching the wing only: judged against the house six meters away it was a plain annex beside a wing
    # with windows
    house = {"id": 851, "geom": box(500, 0, 512, 10), "props": {}, "h": 11.0, "eave": 9.6, "form": "pitched"}
    wing = {"id": 852, "geom": box(512, 1, 518, 9), "props": {}, "h": 5.2, "eave": 4.6, "form": "pitched"}
    added = _addition(853, box(518, 1, 526, 9), 4.6, top=5.2)
    by = _house_with(house, wing, added)
    assert (by[851]["stories"], by[851]["piece_of"]) == (3, None) and by[852]["piece_of"] == 851
    assert not by[852]["outbuilding"] and by[852]["facade"]["s"] != 0 and by[852]["stories"] == 1, "the wing: windows"
    assert by[853]["piece_of"] == 851, "its use and colors are the root's, as before"
    assert not by[853]["outbuilding"], "as high as the wing it lies along: no annex of it"
    assert (by[853]["facade"], by[853]["color"], by[853]["style"], by[853]["stories"]) == \
        (by[852]["facade"], by[852]["color"], by[852]["style"], by[852]["stories"]), "it looks like the wing"
    # with the wing two floors high (6.0 m) under a house of 12.6 m: an addition of 6.0 m is under half
    # the house's wall, and no lower than the wing
    tall = {**house, "h": 14.0, "eave": 12.6}
    high = {**wing, "h": 6.6, "eave": 6.0}
    by = _house_with(tall, high, _addition(853, box(518, 1, 526, 9), 6.0))
    assert (by[851]["stories"], by[852]["stories"]) == (3, 2) and not by[853]["outbuilding"] and by[853]["stories"] == 2
    # ...and one that is low beside that wing is the wing's annex, in the house's wall color
    by = _house_with(tall, high, _addition(853, box(518, 1, 526, 9), 4.0))
    assert by[853]["outbuilding"] and by[853]["facade"]["s"] == 0 and by[853]["color"] == by[851]["color"]
    # Each number of the test is the wing's, none the house's. Its floors: 4.4 m holds one of the wing's
    # two and is no podium of a wing of 6.0 m (of the house of 12.6 m it would be)
    by = _house_with(tall, high, _addition(853, box(518, 1, 526, 9), 4.4))
    assert not by[853]["outbuilding"] and by[853]["facade"]["s"] != 0
    # its count of floors: beside a wing of one floor (3.8 m, 80 m2) an addition as high holds that floor,
    # though the house has three
    one = {"id": 852, "geom": box(512, 0, 520, 10), "props": {}, "h": 4.4, "eave": 3.8, "form": "pitched"}
    by = _house_with(house, one, _addition(853, box(520, 0, 528, 10), 3.8))
    assert (by[851]["stories"], by[852]["stories"], by[852]["piece_of"]) == (3, 1, 851)
    assert not by[853]["outbuilding"] and by[853]["facade"]["s"] != 0 and by[853]["piece_of"] == 851
    # the enclosure is measured on the building it lies along too: a yard between the wing's two arms,
    # 4.4 m high (not low, no podium of the wing of 6.0 m or of a house of 8.6 m, and far from the house)
    mid = {**house, "h": 10.0, "eave": 8.6}
    arms = {**high, "geom": box(512, 1, 530, 9).difference(box(518, 3, 530, 7))}
    yard = _addition(853, box(518, 3, 530, 7), 4.4)
    assert fa._enclosed(yard["geom"], arms["geom"], 1.0) > 0.8 > 0.3 > fa._enclosed(yard["geom"], mid["geom"], 1.0)
    by = _house_with(mid, arms, yard)
    assert (by[851]["stories"], by[852]["stories"]) == (2, 2)
    assert by[853]["outbuilding"] and by[853]["piece_of"] == 851, "a court of the wing"
    # and its story: 4.6 m holds the wing's two floors of 3.0 m (of the house's floors of 4.3 m, one): no
    # court but the wing's own roof between its arms
    by = _house_with(mid, arms, _addition(853, box(518, 3, 530, 7), 4.6))
    assert not by[853]["outbuilding"] and by[853]["facade"]["s"] != 0


def test_piece_of_says_whose_wall_a_piece_wears_and_nothing_about_the_photo():
    # R-facades-trees-02: "piece_of" was offered for letting an addition wear the aerial photo on its roof
    # ("unless that building is new too"). It is set for 52 of Media's 54 additions that the roofs module
    # flags as built since the photo, wings on what was lawn and car park in 2021 among them: it tells
    # whose wall a piece wears, whatever the photo shows. The roofs module's flag is not even read here
    wing = _addition(811, box(-200, 27, -187, 39), 5.8)
    old, new = _house_with(wing), _house_with({**wing, "flags": {"new_since_photo": True}})
    assert old[811]["piece_of"] == new[811]["piece_of"] == 801 and old == new, "the flag changes no record"
    text = " ".join(fa.records.__doc__.split())
    about = text[text.index('"piece_of"'):text.index('"style", "material"')]
    assert "nothing about the photo" in about and "new_since_photo" in about, "and the docstring says so"


def test_a_ring_of_additions_and_footprints_around_a_court_has_one_lead():
    # An addition may lean on a smaller building, so "who leans on whom" can run in a circle where
    # buildings, additions and a garage stand in a ring: addition a (100 m2) on building f (50), f on the
    # larger addition a2 (200), a2 on building g (60), g on the larger garage x (90), x on the larger a.
    # The ring's largest footprint building is then the lead of all five, whatever order they come in
    a = _addition(831, box(1000, 0, 1010, 10), 6.0)
    f = {"id": 832, "geom": box(1010, 0, 1020, 5), "h": 7.0, "eave": 6.0, "props": {}}
    a2 = _addition(833, box(1020, 0, 1030, 20), 6.0)
    g = {"id": 834, "geom": box(1000, 20, 1030, 22), "h": 7.0, "eave": 6.0, "props": {}}
    x = {"id": 835, "geom": box(1000, 10, 1009, 20), "h": 3.4, "eave": 3.0, "props": {}}
    ring = [a, f, a2, g, x]
    items, layers = _town()
    by, _ = _records(items + ring, layers, lidar_additions=True)
    assert by[835]["outbuilding"] and not by[832]["outbuilding"] and not by[834]["outbuilding"]
    assert by[834]["piece_of"] is None, "the larger of the two buildings leans on nothing"
    assert [by[k]["piece_of"] for k in (831, 832, 833, 835)] == [834] * 4
    assert len({tuple(by[k]["color"]) for k in (831, 832, 833, 834, 835)}) == 1, "one wall color round the court"
    for order in (ring[::-1], [g, x, a, f, a2], [a2, a, x, g, f]):
        again, _ = _records(items + order, layers, lidar_additions=True)
        assert {k: again[k] for k in (831, 832, 833, 834, 835)} == {k: by[k] for k in (831, 832, 833, 834, 835)}
    # without the option nothing leans on a smaller one, and there is no ring
    off, _ = _records(items + ring, layers)
    assert off[833]["piece_of"] is None and off[832]["piece_of"] == 833


def test_an_addition_traced_a_cell_off_the_footprint_still_lies_along_it():
    # The LiDAR's roofs are traced on 0.5 m cells and cut against the footprints: West End Flats' court
    # stands 0.35 m off the block around it, further than the 0.3 m two footprints may be apart. The reach
    # is two cells: with one (0.5 m) that court, the case the rule was made for, had 0.15 m to spare while
    # its outline was being traced again, and at 0.3 m it fell out of the rule without a word
    # (R-facades-trees-03)
    court = _addition(823, box(-200, 27.4, -187, 39), 5.8)
    assert _house_with(court)[823]["piece_of"] == 801
    assert _house_with(_addition(823, box(-200, 27.6, -187, 39), 5.8))[823]["piece_of"] == 801, "0.6 m: over one cell"
    assert _house_with(_addition(823, box(-200, 27.9, -187, 39), 5.8))[823]["piece_of"] == 801, "0.9 m: within two"
    assert _house_with(_addition(823, box(-200, 28.1, -187, 39), 5.8))[823]["piece_of"] is None, "1.1 m: apart"
    assert fa.DEFAULTS["addition_gap_m"] == 1.0 == 2 * 0.5, "two cells of the LiDAR grid"
    assert _house_with(court, addition_gap_m=0.3)[823]["piece_of"] is None, "the reach is a parameter"
    # The reach is for an addition that touches no building. One that stands on a house's wall stays that
    # house's, though a larger neighbour stands within the reach across a gap of 0.8 m (in Media a 58 m2
    # addition along 7.7 m of a 73 m2 house, 0.76 m from a neighbour of 123 m2)
    small = {"id": 841, "geom": box(400, 0, 408, 9), "h": 7.0, "eave": 6.0, "props": {}}           # 72 m2
    large = {"id": 842, "geom": box(408.8, 2, 420, 16), "h": 7.0, "eave": 6.0, "props": {}}        # 157 m2, 0.8 m east
    rear = _addition(843, box(400, 9, 408, 16), 5.8)                                               # on the small one
    by = _house_with(small, large, rear)
    assert by[843]["piece_of"] == 841 and by[843]["color"] == by[841]["color"] != by[842]["color"]
    assert by[841]["piece_of"] is None and by[842]["piece_of"] is None
    alone = _house_with(large, rear)
    assert alone[843]["piece_of"] == 842, "with no building on its wall, the one within reach"
    assert _house_with(large, rear, addition_gap_m=0.5)[843]["piece_of"] is None
    # a footprint that far off is no piece, with the option or without
    items, layers = _town()
    far = {"id": 824, "geom": box(-200, 27.4, -190, 30), "h": 6.4, "props": {}}
    for over in ({}, {"lidar_additions": True}):
        assert _records(items + [far], layers, **over)[0][824]["piece_of"] is None


def test_a_sliver_of_footprint_beside_a_larger_addition_is_its_piece_not_its_lead():
    # The other way round: a new house the footprint file lacks, with a 13 m2 scrap of footprint against
    # its wall (five of the tall "sheds" of RG-05 lean on a building the LiDAR found). The scrap is no
    # building for the house to be an addition of; it takes the house's record, as before
    new = _addition(825, box(-230, 60, -220, 72), 6.4)                                   # 120 m2, standing free
    scrap = {"id": 826, "geom": box(-220, 62, -218, 68.5), "h": 6.5, "eave": 6.2, "props": {}}   # 13 m2
    by = _house_with(new, scrap)
    assert by[825]["piece_of"] is None and not by[825]["outbuilding"]
    assert by[826]["piece_of"] == 825 and not by[826]["outbuilding"] and by[826]["style"] == by[825]["style"]
    assert by[826]["color"] == by[825]["color"]
    items, layers = _town()
    off, _ = _records(items + [new, scrap], layers)
    assert {k: off[k]["piece_of"] for k in (825, 826)} == {825: None, 826: 825}, "as without the option"
    # a low scrap is a shed against the new house, in its wall color
    low = {"id": 826, "geom": box(-220, 62, -218, 68.5), "h": 3.0, "eave": 2.6, "props": {}}
    by = _house_with(new, low)
    assert by[826]["outbuilding"] and by[826]["piece_of"] == 825 and by[826]["color"] == by[825]["color"]


def test_a_building_no_source_knows_takes_the_default_and_lowers_the_match_rate():
    by, recs = _records()
    lost = by[901]
    assert (lost["use"], lost["use_source"]) == ("house", "default") and lost["votes"]["landuse"] is None
    qa = fa.summary(recs)
    assert qa["facade_buildings"] == 20 and qa["facade_outbuildings"] == 2
    assert qa["facade_use_source"] == {"landuse": 16, "default": 1, "osm": 1}
    assert qa["facade_match_rate"] == round(17 / 18, 3), "outbuildings are left out of the rate"
    assert qa["facade_styles"]["plain"] == 2 and qa["facade_bands"]["storefront"] == 3
    assert qa["facade_storefront_by"] == {"core": 2, "inventory": 1}
    assert qa["facade_attachment"] == {"detached": 6, "row": 3, "twin": 2}
    assert qa["facade_street_fronts"] == 15, "all but the building behind the store, the far house and the lost one"
    assert sum(qa["facade_materials"].values()) == 20
    # the rectory, a house (NSI) on a lot whose land use is a church's, and
    # the deck (OSM) on the parking lot of a commercial property
    assert qa["facade_disagreements"] == {"osm": 0, "landuse": 2, "nsi": 0, "usa": 0, "zoning": 0}
    assert by[502]["disagree"] == ["landuse"] and by[601]["disagree"] == ["landuse"]


def test_eave_heights_set_the_stories_and_the_floor_height():
    items, layers = _town()
    for it in items:
        if it["id"] in (101, 102):
            it["h"], it["eave"] = 9.6, 6.6   # ridge and eaves
    by, _ = _records(items, layers)
    for bid in (101, 102):
        r = by[bid]
        assert r["wall_m"] == 6.6 and r["stories"] == 2 and r["record"]["floor_m"] == 3.3
        assert r["facade"]["f"] == 3.3, "two whole rows of windows under the eaves"
    # Without the eave, the stories are counted 1.2 m below the roof height
    # (a pitched roof's middle), and the rows of windows fill the whole box
    for it in items:
        it.pop("eave", None)
    box_only = _records(items, layers)[0][101]
    assert (box_only["wall_m"], box_only["stories"], box_only["record"]["floor_m"]) == (9.6, 2, 4.8)
    for it in items:
        if it["id"] in (101, 102):
            it["h"] = 10.4   # 9.2 m once the allowance is off: three
    assert _records(items, layers)[0][101]["stories"] == 3
    for it in items:
        it["form"] = "flat"  # a flat roof has no allowance to take off
        if it["id"] in (101, 102):
            it["h"] = 8.6
    assert _records(items, layers)[0][101]["stories"] == 2
    for it in items:
        if it["id"] in (101, 102):
            it["h"] = 9.1
    assert _records(items, layers)[0][101]["stories"] == 3


def test_the_roofs_modules_buildings_can_be_passed_as_they_are():
    items, layers = _town()
    for it in items:
        it["eave"] = it["h"] - 1.0
    expected, _ = _records(items, layers)
    as_roofs = [{"id": it["id"], "geom": it["geom"], "props": it["props"], "top_m": it["h"], "eave_m": it["eave"],
                 "form": None, "parts": [], "flags": {}} for it in items]
    assert _records(as_roofs, layers)[0] == expected
    # and a building the LiDAR added has no properties at all
    added = {"id": 900000001, "geom": box(-80, 70, -74, 76), "top_m": 3.4, "eave_m": 2.6, "source": "lidar"}
    by, _ = _records(as_roofs + [added], layers)
    assert by[900000001]["outbuilding"] and by[900000001]["facade"]["s"] == 0


def test_a_house_has_at_most_three_rows_of_windows():
    items, layers = _town()
    house = next(it for it in items if it["id"] == 201)
    house["h"], house["eave"] = 15.0, 13.0  # a house on a steep site: four stories by its downhill wall
    by, _ = _records(items, layers)
    assert (by[201]["stories"], by[201]["stories_source"]) == (3, "cap") and by[201]["facade"]["f"] == 4.33
    # unless three rows would mean floors of more than 4.6 m
    house["h"], house["eave"] = 19.0, 17.0
    by, _ = _records(items, layers)
    assert (by[201]["stories"], by[201]["stories_source"]) == (4, "cap") and by[201]["facade"]["f"] == 4.25
    house["h"], house["eave"] = 11.0, 9.6
    by, _ = _records(items, layers)
    assert (by[201]["stories"], by[201]["stories_source"]) == (3, "height")


def test_records_judge_the_lifted_eave_and_draw_the_real_wall():
    # R-roofs-02: with "eave_offset_m" every judgment made on a wall's height is made 0.5 m higher (the
    # stories, a house's cap, shed or building, annex or wing), and what is drawn keeps the real height:
    # the record's wall, the floor height that divides it into the stories counted
    items, layers = _town()
    by_id = {it["id"]: it for it in items}
    for bid, h, eave in ((101, 7.0, 4.6), (102, 7.0, 4.6), (201, 10.4, 8.9), (203, 5.0, 3.9), (403, 7.5, 4.4)):
        by_id[bid]["h"], by_id[bid]["eave"] = h, eave
    was, _ = _records(items, layers)
    now, _ = _records(items, layers, eave_offset_m=0.5)
    twin, twin_was = now[101], was[101]
    assert (twin_was["stories"], twin_was["wall_m"], twin_was["facade"]["f"]) == (1, 4.6, 4.6), "one story, as counted"
    assert (twin["stories"], twin["stories_source"]) == (2, "height"), "judged at 5.1 m, where its eaves stood"
    assert (twin["wall_m"], twin["record"]["floor_m"], twin["facade"]["f"]) == (4.6, 2.3, 2.3), "the wall as it is"
    assert twin["spec"] == facades.facade_spec(twin["record"], 4.6, by_id[101]["geom"], twin["seed"],
                                               front=twin["front"])
    assert _rows(twin["facade"], 4.6) == (2, 0), "two whole rows on the 4.6 m that are drawn"
    assert (was[201]["stories"], now[201]["stories"], now[201]["wall_m"], now[201]["facade"]["f"]) == (2, 3, 8.9, 2.97)
    # an office in a house-sized building is counted by a house's steps, lifted too; with two stories it
    # stands in a house and wears a house's front
    assert (was[403]["stories"], was[403]["style"]) == (1, "other")
    assert (now[403]["stories"], now[403]["style"]) == (2, "detached")
    # the garage behind the house, 60 m2 with eaves at 3.9 m: a shed while that is low, a small house above
    assert was[203]["outbuilding"] and was[203]["style"] == facades.PLAIN_STYLE
    assert not now[203]["outbuilding"] and now[203]["style"] == "detached" and now[203]["wall_m"] == 3.9
    by_id[203]["eave"] = 3.65
    assert _records(items, layers, eave_offset_m=0.5)[0][203]["outbuilding"], "4.15 m judged: low"
    # the offset is added once: eaves at 4.1 m are judged at 4.6 m, one story still
    by_id[101]["eave"] = by_id[102]["eave"] = 4.1
    again = _records(items, layers, eave_offset_m=0.5)[0][101]
    assert (again["stories"], again["wall_m"], again["facade"]["f"]) == (1, 4.1, 4.1)
    # a house on a steep site: its rows are capped on the judged height too (floors of 4.6 m at most)
    by_id[201]["h"], by_id[201]["eave"] = 15.6, 13.6
    steep = _records(items, layers)[0][201]
    assert (steep["stories"], steep["stories_source"], steep["facade"]["f"]) == (3, "cap", 4.53)
    steep = _records(items, layers, eave_offset_m=0.5)[0][201]
    assert (steep["stories"], steep["stories_source"], steep["facade"]["f"]) == (4, "height", 3.4), \
        "14.1 m judged: three floors would be over 4.6 m each"
    by_id[201]["eave"] = 13.0
    steep = _records(items, layers, eave_offset_m=0.5)[0][201]
    assert (steep["stories"], steep["stories_source"], steep["facade"]["f"]) == (3, "cap", 4.33)


def test_with_the_offset_every_judgment_is_that_of_a_wall_as_much_higher():
    # The whole town, additions and odd buildings with it: the records made with "eave_offset_m" 0.5 are
    # the records of the same buildings with every height 0.5 m higher, but for what is drawn (the wall,
    # the floor height). That is how the review measured the repair, by handing in eave + 0.5 m
    items, layers = _town()
    by_id = {it["id"]: it for it in items}
    # walls that stand under a height at which a judgment changes, by less than the offset: eaves...
    for bid, eave in {101: 4.5, 102: 4.5, 111: 8.7, 112: 8.7, 113: 8.7, 201: 8.9, 203: 3.9, 301: 5.7, 403: 4.4,
                      501: 8.7, 601: 4.2, 701: 12.0, 801: 6.2}.items():
        by_id[bid]["h"], by_id[bid]["eave"] = eave + 1.5, eave
    for bid, h in {302: 5.7, 402: 4.5, 502: 5.7, 901: 5.8}.items():   # ...and roof heights alone
        by_id[bid]["h"] = h
    extra = [
        {"id": 961, "geom": box(300, 60, 330, 90), "h": 10.9, "eave": 10.9, "form": "flat", "props": {}},
        _addition(962, box(330, 62, 342, 75), 5.0), _addition(963, box(318, 90, 330, 102), 5.3),   # two podiums
        _addition(811, box(-200, 27, -187, 39), 3.8), _addition(812, box(-150, 24, -138, 30), 4.3),
        {"id": 954, "geom": box(-40, 70, -30, 82), "props": {}},                                    # no height at all
        _addition(816, box(-30, 70, -22, 82), 1.2),                                                 # ...an addition on it
        {"id": 955, "geom": box(-20, 70, -10, 82), "h": 2.1, "props": {}},
        {"id": 956, "geom": box(0, 70, 10, 82), "h": 6.0, "eave": 1.95, "props": {}},
    ]
    town = items + extra
    def key(it):
        """Which of an item's heights is its wall's: the eave where it has one, else the roof height."""
        return "eave" if it.get("eave") is not None else "eave_m" if it.get("eave_m") is not None else "h"

    higher = [{**it, key(it): round(it[key(it)] + 0.5, 2)} if it.get(key(it)) else it for it in town]
    drawn = ("wall_m", "record", "spec", "facade")
    look = lambda r: (r["stories"], r["stories_source"], r["style"], r["outbuilding"])  # noqa: E731
    for options, changes in (({}, 20), ({"lidar_additions": True}, 23)):
        as_higher, _ = _records(higher, layers, **options)
        lifted, _ = _records(town, layers, eave_offset_m=0.5, **options)
        plain, _ = _records(town, layers, **options)
        for it in town:
            a, b = as_higher[it["id"]], lifted[it["id"]]
            assert {k: v for k, v in a.items() if k not in drawn} == \
                {k: v for k, v in b.items() if k not in drawn}, it["id"]
            real = it.get(key(it)) or fa.DEFAULTS["floor_m"]
            assert b["wall_m"] == real and a["wall_m"] == (round(real + 0.5, 2) if it.get(key(it)) else real)
            assert {k: v for k, v in a["record"].items() if k != "floor_m"} == \
                {k: v for k, v in b["record"].items() if k != "floor_m"}
            parapet = 1.0 + fa.SHOP_PARAPET if b["record"]["storefront"] and b["stories"] == 1 else 1.0
            assert b["record"]["floor_m"] == round(real / b["stories"] / parapet, 2), it["id"]
            assert b["facade"] == {**a["facade"], "f": b["facade"]["f"]} and b["facade"]["f"] == b["spec"]["floor_h"]
        assert sum(look(lifted[it["id"]]) != look(plain[it["id"]]) for it in town) == changes, \
            "and that is another town than the one judged as measured"
    assert lifted[954] == plain[954], "a building with no height at all is what it was"
    assert _records(town, layers, eave_offset_m=3.0, lidar_additions=True)[0][954] == plain[954], \
        "whatever the offset: one story of floor_m, a stand-in that is not lifted"
    assert plain[956]["outbuilding"] and not lifted[956]["outbuilding"], "1.95 m of wall: 2.45 m judged"
    assert plain[811]["outbuilding"] and not lifted[811]["outbuilding"], "an addition of 3.8 m: no longer low"
    assert (plain[701]["stories_source"], lifted[701]["stories_source"]) == ("height", "cap"), "three rows either way"
    # the share of a podium is asked of the two walls as they are judged
    assert plain[962]["outbuilding"] and lifted[962]["outbuilding"], "5.0 m against 10.9 m, 5.5 m against 11.4 m"
    assert plain[963]["outbuilding"] and not lifted[963]["outbuilding"], \
        "5.3 m is under half of 10.9 m, 5.8 m not of 11.4 m"


def test_a_landmark_pins_use_material_stories_and_bands():
    items, layers = _town()
    layers["landmarks"] = [
        {"name": "The Old Bank", "points": [(-37.0, 17.0)], "source": "a photograph", "material": "greystone",
         "storefront": False, "stories": 1},
        {"name": "Meeting House", "points": [(46.0, 18.0)], "source": "a book", "use": "worship", "material": "white"},
        {"name": "Stone Cottage", "points": [(-66.0, 39.0)], "source": "a plaque", "use": "house",
         "material": "fieldstone", "wall_rgb": [150, 140, 130]},
    ]
    by, recs = _records(items, layers)
    bank, meeting, cottage = by[301], by[403], by[202]
    assert (bank["landmark"], bank["material"], bank["material_source"]) == ("The Old Bank", "greystone", "landmark")
    assert bank["use"] == "mixed" and not bank["spec"]["storefront"] and bank["spec"]["cornice"]
    assert (bank["stories"], bank["stories_source"]) == (1, "landmark") and "d" not in bank["facade"]
    assert (meeting["use"], meeting["use_source"], meeting["style"]) == ("worship", "landmark", "institutional")
    assert meeting["material"] == "white" and not meeting["spec"]["porch"]
    assert not cottage["outbuilding"] and cottage["style"] == "detached", "a 24 m2 landmark is not a shed"
    assert cottage["color"] == [150, 140, 130] and cottage["spec"]["color_source"] == "record"
    assert fa.summary(recs)["facade_landmarks"] == ["Meeting House", "Stone Cottage", "The Old Bank"]


def test_records_are_what_facade_spec_and_compact_make_of_them():
    items, layers = _town()
    by_item = {it["id"]: it for it in items}
    _, recs = _records(items, layers)
    for r in recs:
        spec = facades.facade_spec(r["record"], r["wall_m"], by_item[r["id"]]["geom"], r["seed"], front=r["front"])
        assert spec == r["spec"] and facades.compact(spec) == r["facade"]
        assert facades.synthesised(r["record"])
        assert fa.scene_fields(r) == {"facade": r["facade"], "color": r["color"]}
        assert fa.scene_fields(r, "block") == fa.scene_fields(r) and fa.scene_fields(r, "roof") == {}
        gable = fa.scene_fields(r, "gable")
        assert gable["color"] == r["color"] and gable["facade"]["w"] == r["facade"]["w"], "the wall color"
        assert gable["facade"]["s"] == 0 and gable["facade"]["b"] == 0 and "d" not in gable["facade"], "no window grid"
        assert r["facade"] == facades.compact(r["spec"]), "and the record's own facade is left as it was"
        assert r["style"] in facades.STYLE_IDS and r["material"] in facades.PALETTES
        assert all(isinstance(c, int) and 0 <= c <= 255 for c in r["color"])
        json.dumps(r)  # every record can go into a QA file


# --- the parts of one building (scene_fields with the part's size; building_fields) ------------

def _rows(facade, h, z0=0.0, two=True):
    """(whole, cut): the window rows painted on a wall part from z0 to h that lie wholly in it, and those
    its top or base cuts. Floors are counted from world height 0, whatever the part: floors of "f", or,
    for a facade that carries the two heights, a ground floor "f0" high under floors of "fu", as
    render.js paints them. two=False: as a renderer paints that reads "f" alone."""
    lo, hi = fa.WIDE_ROW if facade["b"] & facades.BAND_GLASS else fa.WINDOW_ROW
    first, rest = (facade["f0"], facade["fu"]) if two and "f0" in facade else (facade["f"], facade["f"])
    whole, cut, base, height = 0, 0, 0.0, first
    while base < h - 1e-9:
        w0, w1 = base + lo * height, base + hi * height
        if w0 >= z0 - 1e-6 and w1 <= h + 1e-6:
            whole += 1
        elif min(w1, h) - max(w0, z0) > 1e-6:
            cut += 1
        base, height = base + height, rest
    return whole, cut


def _band_m(facade):
    """The height the porch or shopfront band is painted with: the ground floor's."""
    return facade.get("f0", facade["f"])


def test_the_window_rows_are_where_render_js_paints_them():
    # scene_fields fits floors to parts by the share of a floor the shader paints as window. The numbers
    # live in render/render.js; these copies must not drift
    import re

    shader = (REPO_ROOT / "render" / "render.js").read_text()
    lo, hi = fa.WINDOW_ROW
    assert re.search(rf"w0\s*=\s*{lo:g}\s*\*\s*fh\s*,\s*w1\s*=\s*{hi:g}\s*\*\s*fh", shader), \
        "render.js no longer paints window rows from 0.3 to 0.75 of a floor: update facade_attrs.WINDOW_ROW"
    lo, hi = fa.WIDE_ROW
    assert re.search(rf"yf\s*>\s*{lo:g}\s*\*\s*fh\s*&&\s*yf\s*<\s*{hi:g}\s*\*\s*fh", shader), \
        "render.js no longer paints wide openings from 0.12 to 0.92 of a floor: update facade_attrs.WIDE_ROW"
    assert re.search(r"fl\s*=\s*floor\(\s*y\s*/\s*fh\s*\)", shader), "floors are no longer counted from world height 0"
    # ...and where a facade carries them, of two heights: the ground floor "f0", the floors above it "fu"
    # (_rows above, and every count of whole and cut rows, read the facade the same way)
    assert re.search(r"two\s*=\s*f\.f0\s*>\s*0\s*&&\s*f\.fu\s*>\s*0", shader) and \
        re.search(r"wallUp\.push\(\s*two \? f\.f0 : 0\s*,\s*two \? f\.fu : 0\s*\)", shader), \
        "render.js no longer reads the two floor heights f0 and fu of a facade"
    assert re.search(r"if\s*\(\s*y\s*<\s*vFacadeUp\.x\s*\)", shader) and \
        re.search(r"fl\s*=\s*1\.0\s*\+\s*floor\(\s*\(\s*y\s*-\s*vFacadeUp\.x\s*\)\s*/\s*vFacadeUp\.y\s*\)", shader), \
        "render.js no longer counts a ground floor of f0 under floors of fu"


def test_a_small_block_is_plain_unless_it_is_its_buildings_largest_part():
    # L-08: stair heads, penthouses and steeple stems carried window rows (139 blocks under 20 m2 in Media)
    by, _ = _records()
    rec = by[201]
    assert rec["facade"]["s"] != 0 and rec["facade"]["b"] != 0 and "d" in rec["facade"]
    small = fa.scene_fields(rec, "block", area_m2=12.0)
    assert small["facade"]["s"] == 0 and small["facade"]["b"] == 0 and "d" not in small["facade"], "no windows or bands"
    assert small["color"] == rec["color"] and small["facade"]["w"] == rec["facade"]["w"], "in the wall color"
    assert small == fa.scene_fields(rec, "gable"), "the same plain variant a gable slab gets"
    assert fa.scene_fields(rec, "block", area_m2=19.9)["facade"]["s"] == 0
    for same in (fa.scene_fields(rec, "block", area_m2=20.0),               # from small_block_m2 up
                 fa.scene_fields(rec, "block", area_m2=12.0, largest=True),  # a small building that is one block
                 fa.scene_fields(rec, "body", area_m2=12.0),                 # a bay or a porch is no rooftop unit
                 fa.scene_fields(rec, "block")):                             # no size given: as before
        assert same == {"facade": rec["facade"], "color": rec["color"]}
    wide = fa.scene_fields(rec, "block", area_m2=12.0, p=fa.params(small_block_m2=10.0))
    assert wide["facade"] == rec["facade"], "the limit is a parameter"
    assert rec["facade"]["s"] != 0, "and the record itself is never touched"
    # a steeple's prisms (pixelmedia.roofs kind "spire") are plain at any size
    spire = fa.scene_fields(rec, "spire", area_m2=40.0, h=25.0)
    assert spire["facade"]["s"] == 0 and spire["facade"]["b"] == 0 and spire["color"] == rec["color"]


def test_a_ground_standing_part_gets_floors_by_the_modules_story_rule():
    # RG-08: one floor height per building cut the window rows at the top of every lower wing and taller
    # block (338 prisms in Media), so a part gets floors that divide its own height. How many, the module's
    # own story rule says (R-facades-trees-04): counted on the building's story (wall / stories), a 6.2 m
    # wing of a two-story house with eaves at 8.6 m was one floor with windows 2.8 m high, and Media had
    # 295 parts with floors over 5 m (79 before) and 21 with floors under 2.4 m
    items, layers = _town()
    for it in items:
        if it["id"] == 701:   # the house far up a drive: it sees no street, so it has no porch band
            it["h"], it["eave"] = 10.4, 8.6
    by, _ = _records(items, layers)
    rec = by[701]
    assert (rec["wall_m"], rec["stories"], rec["facade"]["f"], rec["facade"]["b"]) == (8.6, 2, 4.3, 0)
    assert fa.scene_fields(rec, "body", h=8.6) == fa.scene_fields(rec), "the part the record was fitted to"
    for h, floors, f in ((4.0, 1, 4.0), (4.8, 2, 2.4), (6.2, 2, 3.1), (8.3, 2, 4.15), (8.9, 2, 4.45), (9.0, 3, 3.0),
                         (13.0, 3, 4.33), (14.0, 4, 3.5), (2.4, 1, 2.4)):
        part = fa.scene_fields(rec, "body", h=h)
        assert part["facade"]["f"] == f and part["color"] == rec["color"], h
        assert {k: v for k, v in part["facade"].items() if k != "f"} == \
            {k: v for k, v in rec["facade"].items() if k != "f"}, "only the floor height is the part's own"
        assert _rows(part["facade"], h) == (floors, 0), f"{h} m: whole rows only"
    assert _rows(rec["facade"], 6.2) == (1, 1), "cut, with the building's floor"
    assert fa.scene_fields(rec, "block", h=6.2, area_m2=30.0)["facade"]["f"] == 3.1, "a block of size alike"
    # a house's rows are capped as the record's are (13.0 m: three, not the four of 3.25 m the steps give)
    assert fa.stories_of(13.0, "house")[0] == 4
    # a wall under window_wall_m has no room for a window, whose part ever it is
    low = fa.scene_fields(rec, "body", h=2.3)
    assert low["facade"]["s"] == 0 and low["facade"]["b"] == 0 and low["color"] == rec["color"]
    assert fa.scene_fields(rec, "body", h=2.3, p=fa.params(window_wall_m=2.0))["facade"]["f"] == 2.3
    # gables and roof tiers are what they were, whatever is passed
    assert fa.scene_fields(rec, "gable", h=7.1, area_m2=3.0) == fa.scene_fields(rec, "gable")
    assert fa.scene_fields(rec, "roof", h=7.1, area_m2=30.0) == {}
    # a plain record stays plain
    shed = by[202]
    assert fa.scene_fields(shed, "body", h=5.0, area_m2=24.0) == fa.scene_fields(shed)
    # every kind of building by its own rule: a nave is one story under 9 m, a deck has decks of 3 m
    church, deck = by[501], by[601]
    assert (church["stories"], church["facade"]["f"], deck["stories"], deck["facade"]["f"]) == (2, 4.75, 2, 3.0)
    assert fa.scene_fields(church, "body", h=8.0)["facade"]["f"] == 8.0
    assert [fa.scene_fields(deck, "body", h=h)["facade"]["f"] for h in (4.6, 9.0)] == [2.3, 3.0]
    # the record says which rule its stories were counted with
    assert [by[k]["stories_kind"] for k in (101, 301, 403, 202, 501, 601, 701)] == \
        ["house", "mixed", "house", "outbuilding", "worship", "parking", "house"]


def test_the_parts_of_a_reviewed_building_share_its_story():
    # A landmark's story count is reviewed: a hall of three tall stories is what the reviewer wrote down.
    # Its wings share those floors (the nearest whole number of them), not the lower ones the height rule
    # would guess for a public building
    items, layers = _town()
    hall = {"id": 981, "geom": box(400, 100, 430, 130), "h": 15.0, "eave": 15.0, "form": "flat", "props": {}}
    layers["landmarks"] = [{"name": "The Hall", "points": [(415.0, 115.0)], "source": "a plaque", "use": "civic",
                            "stories": 3}]
    by, _ = _records(items + [hall], layers)
    rec = by[981]
    assert (rec["stories"], rec["stories_source"], rec["facade"]["f"]) == (3, "landmark", 5.0)
    assert rec["stories_kind"] == "civic"
    assert fa.stories_of(10.0, "civic")[0] == 3 and fa.stories_of(15.0, "civic")[0] == 4, "by height: floors of 4 m"
    for h, f in ((10.0, 5.0), (4.0, 4.0), (20.0, 5.0), (12.0, 6.0), (2.5, 2.5)):
        assert fa.scene_fields(rec, "body", h=h)["facade"]["f"] == f, h
    # without the reviewed count the same hall and its wings go by height
    by, _ = _records(items + [hall], {**layers, "landmarks": [{**layers["landmarks"][0], "stories": None}]})
    assert (by[981]["stories"], by[981]["stories_source"]) == (4, "height")
    assert fa.scene_fields(by[981], "body", h=10.0)["facade"]["f"] == 3.33


def test_a_parts_floors_are_counted_on_its_lifted_height():
    # R-roofs-02: a part's top is measured from the same base as the building's eaves, so its floors are
    # counted with the same "eave_offset_m" as the building's stories, and divide the height it is drawn with
    items, layers = _town()
    for it in items:
        if it["id"] == 701:   # the house far up a drive: no porch band
            it["h"], it["eave"] = 10.0, 8.1
    raised = fa.params(core_zones=[["Town", "MS"]], eave_offset_m=0.5)
    rec = {r["id"]: r for r in fa.records(items, layers, raised)}[701]
    assert (rec["wall_m"], rec["stories"], rec["facade"]["f"], rec["facade"]["b"]) == (8.1, 2, 4.05, 0)
    assert fa.scene_fields(rec, "body", h=8.1, p=raised) == fa.scene_fields(rec), "the part the record was fitted to"
    for h, floors, f in ((3.9, 1, 3.9), (4.2, 1, 4.2), (4.4, 2, 2.2), (6.0, 2, 3.0), (8.4, 2, 4.2), (8.6, 3, 2.87),
                         (11.6, 3, 3.87), (12.6, 3, 4.2), (13.6, 4, 3.4)):
        part = fa.scene_fields(rec, "body", h=h, p=raised)
        assert part["facade"]["f"] == f, h
        assert _rows(part["facade"], h) == (floors, 0), f"{h} m: whole rows only"
    # the same parts judged as measured: one floor under 4.8 m, two under 9.0 m, three rows up to 13.8 m
    assert [fa.scene_fields(rec, "body", h=h)["facade"]["f"] for h in (4.4, 8.6, 13.6)] == [4.4, 4.3, 4.53]
    # on a building with a band the lifted count sets the floors above the band's line
    for it in items:
        if it["id"] in (101, 102):
            it["h"], it["eave"] = 9.6, 6.6
    twin = {r["id"]: r for r in fa.records(items, layers, raised)}[101]
    assert (twin["stories"], twin["facade"]["f"], twin["facade"]["b"]) == (2, 3.3, facades.BAND_PORCH)
    wing = fa.scene_fields(twin, "body", h=8.6, p=raised)["facade"]      # 9.1 m judged: three stories
    assert (wing["f0"], wing["fu"]) == (3.3, 2.65) and _rows(wing, 8.6) == (3, 0)
    wing = fa.scene_fields(twin, "body", h=8.6)["facade"]                # as measured: two
    assert (wing["f0"], wing["fu"]) == (3.3, 5.3) and _rows(wing, 8.6) == (2, 0)
    # whether a wall has room for a window is asked of the wall as it is drawn, with or without the offset
    low = fa.scene_fields(rec, "body", h=2.3, p=raised)
    assert low["facade"]["s"] == 0 and low["facade"]["b"] == 0


def test_a_low_wall_of_a_house_can_carry_one_row_of_windows():
    # R-roofs-02, the walls that hold no window row. With the roofs' base at the ground of the walls the
    # camera sees, a wall is as high as it shows: the uphill side of a house, a porch or a one-story wing
    # stand 1.9 to 2.4 m where they stood 2.4 to 2.9 m above the low side of the site, and a wall under
    # window_wall_m is plain. Of Media's houses 23 show the camera such a blank wall (2 before the base
    # rose). "house_window_wall_m" asks a house's walls at another height: from there up to window_wall_m
    # a wall carries one row of windows on a floor as high as itself
    items, layers = _town()
    for it in items:
        if it["id"] == 701:        # the house far up a drive: no porch band
            it["h"], it["eave"] = 10.4, 8.6
        if it["id"] in (101, 102):  # the twin: a porch on its street front
            it["h"], it["eave"] = 9.6, 6.6
    by, _ = _records(items, layers)
    rec, twin = by[701], by[101]
    low = {**P, "house_window_wall_m": 1.9}
    for h in (1.9, 2.0, 2.3, 2.39):
        assert fa.scene_fields(rec, "body", h=h)["facade"]["s"] == 0, f"{h} m: plain without the option"
        part = fa.scene_fields(rec, "body", h=h, p=low)
        assert part["facade"] == {**rec["facade"], "f": h} and part["color"] == rec["color"], h
        assert _rows(part["facade"], h) == (1, 0), f"{h} m: one whole row"
    for h in (1.89, 1.2, 0.4):
        lower = fa.scene_fields(rec, "body", h=h, p=low)
        assert lower["facade"]["s"] == 0 and lower["facade"]["b"] == 0, f"{h} m: a deck, a stoop: plain"
    for h in (2.4, 4.0, 6.2):
        assert fa.scene_fields(rec, "body", h=h, p=low) == fa.scene_fields(rec, "body", h=h), \
            "from window_wall_m up: as it was"
    # on a house with a porch the low wall carries the row and no band: painted by the wall's own floor
    # the porch would be a second, lower line beside the building's
    assert twin["facade"]["b"] == facades.BAND_PORCH and "d" in twin["facade"]
    wing = fa.scene_fields(twin, "body", h=2.2, p=low)["facade"]
    assert (wing["s"], wing["f"], wing["b"]) == (twin["facade"]["s"], 2.2, 0) and "d" not in wing and "f0" not in wing
    assert {k: v for k, v in wing.items() if k not in ("f", "b")} == \
        {k: v for k, v in twin["facade"].items() if k not in ("f", "b", "d")}
    assert fa.scene_fields(twin, "body", h=2.4, p=low)["facade"]["b"] == facades.BAND_PORCH, \
        "2.4 m: as before, band and all"
    # ...whatever the building's floors: on a house with floors of 2.6 m (eaves at 5.2 m) the record's own
    # row would fit a wall of 2.2 m, but its porch roof would not
    for it in items:
        if it["id"] in (101, 102):
            it["h"], it["eave"] = 8.0, 5.2
    lower = _records(items, layers)[0][101]
    assert (lower["facade"]["f"], lower["facade"]["b"]) == (2.6, facades.BAND_PORCH)
    wing = fa.scene_fields(lower, "body", h=2.2, p=low)["facade"]
    assert (wing["f"], wing["b"]) == (2.2, 0) and "d" not in wing
    # only the street bands go: a reviewed house with a cornice keeps the cornice on its low wall
    marked = {**layers, "landmarks": [{"name": "The Manse", "points": [(-75.0, 21.0)], "source": "a plaque", "cornice": True}]}
    manse = _records(items, marked)[0][201]
    assert manse["facade"]["b"] == facades.BAND_PORCH | facades.BAND_CORNICE
    assert fa.scene_fields(manse, "body", h=2.2, p=low)["facade"]["b"] == facades.BAND_CORNICE
    # a wall of two prisms is one wall: 1.6 m and a raised block to 2.2 m
    two = fa.building_fields(rec, [_part("body", 0, 0, 10, 12, 1.6), _part("block", 0, 0, 10, 11, 2.2, z0=1.6)], low)
    assert two[0]["facade"] == two[1]["facade"] == {**rec["facade"], "f": 2.2}
    # the house itself, when its own eaves are that low (the uphill side of a house whose base stands at
    # its visible walls: its record counts one story where the offset judges it a building at all)
    for it in items:
        if it["id"] in (101, 102):
            it["h"], it["eave"] = 5.6, 2.2
    raised = fa.params(core_zones=[["Town", "MS"]], eave_offset_m=0.5)
    house = {r["id"]: r for r in fa.records(items, layers, raised)}[101]
    assert (house["outbuilding"], house["stories"], house["wall_m"], house["facade"]["f"]) == (False, 1, 2.2, 2.2)
    assert fa.scene_fields(house, "body", h=2.2, p=raised)["facade"]["s"] == 0, "a house's record on a blank box"
    assert fa.scene_fields(house, "body", h=2.2, p={**raised, "house_window_wall_m": 1.9}) == fa.scene_fields(house), \
        "the wall the record was fitted to: the record, its porch with it"
    # only houses: the low wing of a church, a store or a deck is plain as before; an office in a house is a house
    for bid in (501, 401, 601, 301):
        assert by[bid]["style"] not in fa.HOUSE_STYLES.values()
        assert fa.scene_fields(by[bid], "body", h=2.3, p=low)["facade"]["s"] == 0, bid
    assert by[403]["style"] == "detached" and by[403]["use"] == "office"
    assert fa.scene_fields(by[403], "body", h=2.3, p=low)["facade"]["f"] == 2.3
    # raised blocks, gables, roofs and plain records are what they were
    assert fa.scene_fields(rec, "gable", h=2.2, p=low) == fa.scene_fields(rec, "gable")
    assert fa.scene_fields(by[202], "body", h=2.2, p=low) == fa.scene_fields(by[202])
    # the height is a number of meters, None by default (window_wall_m for every building, as it was); it
    # may also be set above window_wall_m, and then a house's walls are plain up to it
    assert fa.DEFAULTS["house_window_wall_m"] is None and fa.params(house_window_wall_m=1.9) == low
    assert fa.scene_fields(rec, "body", h=2.6, p=fa.params(house_window_wall_m=3.0))["facade"]["s"] == 0
    assert fa.scene_fields(rec, "body", h=3.0, p=fa.params(house_window_wall_m=3.0))["facade"]["f"] == 3.0
    assert fa.scene_fields(rec, "body", h=1.0, p=fa.params(house_window_wall_m=0))["facade"]["f"] == 1.0
    for bad in (True, "1.9", -1.0, float("nan"), [1.9]):
        with pytest.raises(ValueError, match="house_window_wall_m"):
            fa.scene_fields(rec, "body", h=2.2, p=fa.params(house_window_wall_m=bad))


def test_a_porch_or_shopfront_keeps_one_line_along_the_building():
    # R-facades-trees-04, the bands. render.js paints a porch or a shopfront on the ground floor, by the
    # prism's floor height. With every part's floors its own, the band stepped along one street front on
    # 633 of Media's 2,058 buildings with a band (by 0.5 m or more on 527; never before, when one floor
    # height served the building). The lead's choice is one line: every part that can carry the band keeps
    # the record's floor height, and the facade says how the rows above the band fit the part
    items, layers = _town()
    for it in items:
        if it["id"] in (101, 102):
            it["h"], it["eave"] = 9.6, 6.6
    by, _ = _records(items, layers)
    rec = by[101]   # a twin with a porch: two floors of 3.3 m; rows at 0.99 to 2.475, 4.29 to 5.775, 7.59 to 9.075 m
    assert (rec["wall_m"], rec["stories"], rec["facade"]["f"], rec["facade"]["b"]) == (6.6, 2, 3.3, facades.BAND_PORCH)
    assert fa.scene_fields(rec, "body", h=6.6) == fa.scene_fields(rec)
    # the record's floors fit: the part is the record, band and all, with a blank strip under its top
    for h, rows in ((2.6, 1), (4.0, 1), (7.0, 2), (9.5, 3), (13.0, 4)):
        part = fa.scene_fields(rec, "body", h=h)
        assert part == fa.scene_fields(rec) and _rows(part["facade"], h) == (rows, 0), h
    # They do not: a row of the record's floors would be cut at the part's top. The band keeps its line
    # all the same: "f", the one floor height render.js reads, is the record's. And the facade carries two
    # more: "f0", the ground floor, and "fu", the floors above it, with which a renderer that reads two
    # heights per prism paints the same band under whole rows
    for h, above, rows in ((5.0, 1.7, 2), (8.4, 5.1, 2), (11.5, 4.1, 3)):
        assert _rows(rec["facade"], h)[1] == 1, f"{h} m: cut, with the record's floors"
        facade = fa.scene_fields(rec, "body", h=h)["facade"]
        assert (facade["f"], facade["f0"], facade["fu"]) == (3.3, 3.3, above), h
        assert {k: v for k, v in facade.items() if k not in ("f0", "fu")} == rec["facade"], "the record, two heights"
        assert _band_m(facade) == 3.3 and _rows(facade, h) == (rows, 0), f"{h} m: whole rows above the ground floor"
        assert _rows(facade, h, two=False)[1] == 1, f"{h} m: the row render.js cuts, reading one height"
    # the floors above the band are the story rule's count less the ground floor, each at least a half
    # story (half of floor_min_m: a knee wall with low windows); with less room the wall above is blank
    knee = fa.scene_fields(rec, "body", h=5.0, p=fa.params(floor_min_m=3.6))["facade"]
    assert (knee["f"], knee["f0"], knee["fu"]) == (3.3, 3.3, 5.67), "1.7 m above the band: under a half story of 1.8 m"
    assert _rows(knee, 5.0) == (1, 0) and 3.3 + fa.WINDOW_ROW[0] * knee["fu"] >= 5.0, "no row starts above the band"
    # ...and none is taller than floor_max_m: 8.92 m is two stories by a house's rule, 5.62 m above the band
    tall = fa.scene_fields(rec, "body", h=8.92)["facade"]
    assert (tall["f"], tall["f0"], tall["fu"]) == (3.3, 3.3, 2.81) and _rows(tall, 8.92) == (3, 0)
    # A strip of window too low to be seen under the eave is no cut row, nor is one that lacks a hand's
    # breadth ("row_cut_m": what shows, what is missing)
    assert fa.scene_fields(rec, "body", h=4.6) == fa.scene_fields(rec), "0.31 m of the second row: unseen"
    assert fa.scene_fields(rec, "body", h=5.7) == fa.scene_fields(rec), "0.075 m short of the whole row"
    seen = fa.scene_fields(rec, "body", h=4.6, p=fa.params(row_cut_m=[0.25, 0.15]))["facade"]
    assert (seen["f"], seen["f0"], seen["fu"]) == (3.3, 3.3, 4.34) and _rows(seen, 4.6) == (1, 0)
    # a part lower than the band itself (its top would cut the ground floor's row) keeps its own floors
    wing = fa.scene_fields(rec, "body", h=2.4)["facade"]
    assert wing["f"] == 2.4 and "f0" not in wing and _rows(wing, 2.4) == (1, 0)
    # "band_line": "rows" turns the choice round where one floor height cannot give both: whole rows, and
    # the band as near its line as they allow. "f" is then the floor height nearest to the record's that
    # shows the story rule's rows whole (nearer than the part's own floors: 2.5, 4.2 and 3.83 m here);
    # the two heights are the same either way
    whole = fa.params(band_line="rows")
    for h, f, above, rows in ((5.0, 2.85, 1.7, 2), (8.4, 3.66, 5.1, 2), (11.5, 3.49, 4.1, 3)):
        facade = fa.scene_fields(rec, "body", h=h, p=whole)["facade"]
        assert (facade["f"], facade["f0"], facade["fu"]) == (f, 3.3, above), h
        assert _rows(facade, h, two=False) == (rows, 0) and _rows(facade, h) == (rows, 0), f"{h} m: whole rows"
        assert abs(f - 3.3) < abs(round(h / rows, 2) - 3.3), "nearer the building's line than the part's own floors"
    assert fa.scene_fields(rec, "body", h=7.0, p=whole) == fa.scene_fields(rec), "the record's floors fit: no choice"
    assert fa.scene_fields(rec, "body", h=2.4, p=whole)["facade"]["f"] == 2.4, "nor for a part lower than the band"
    assert fa.DEFAULTS["band_line"] == "line" and fa.BAND_LINES == ("line", "rows")
    with pytest.raises(ValueError, match="band_line"):
        fa.scene_fields(rec, "body", h=5.0, p=fa.params(band_line=True))
    # a block of size is fitted like a body; a building without a band has no line to keep
    assert fa.scene_fields(rec, "block", h=5.0, area_m2=30.0) == fa.scene_fields(rec, "body", h=5.0)
    assert "f0" not in fa.scene_fields(by[701], "body", h=5.0)["facade"]
    assert "f0" not in rec["facade"] and "fu" not in rec["facade"], "the record itself carries one floor height"


def test_a_one_story_shop_keeps_its_parapet_on_every_part():
    by, _ = _records()
    shop, tall = by[302], by[301]
    assert (shop["wall_m"], shop["stories"], shop["facade"]["f"]) == (5.0, 1, 3.91)
    assert fa.scene_fields(shop, "body", h=5.0) == fa.scene_fields(shop)
    # the shopfront keeps the record's line: on a lower wing the parapet is what is left above it
    wing = fa.scene_fields(shop, "body", h=4.0)
    assert wing == fa.scene_fields(shop) and 4.0 - 3.91 < fa.WINDOW_ROW[0] * 3.91, "no second row starts in the parapet"
    assert fa.scene_fields(shop, "block", h=9.0, area_m2=40.0) == fa.scene_fields(shop), "a second floor of 3.91 m fits"
    # where the record's floors would cut a row the shopfront keeps its line too, with the two heights: one
    # story by the shop's rule is a parapet above the band, two are a floor above it
    one = fa.scene_fields(shop, "block", h=5.7, area_m2=40.0)["facade"]
    assert (one["f"], one["f0"], one["fu"]) == (3.91, 3.91, 5.97) and _rows(one, 5.7) == (1, 0)
    two = fa.scene_fields(shop, "block", h=6.5, area_m2=40.0)["facade"]
    assert (two["f"], two["f0"], two["fu"]) == (3.91, 3.91, 2.59) and _rows(two, 6.5) == (2, 0)
    # with "band_line": "rows": a one-story part is a one-story shop of its own (one floor and a parapet:
    # a floor as high as the wall would be all shopfront); two floors need none, and stay near the line
    whole = fa.params(band_line="rows")
    one = fa.scene_fields(shop, "block", h=5.7, area_m2=40.0, p=whole)["facade"]
    assert (one["f"], one["f0"], one["fu"]) == (4.45, 3.91, 5.97), "one story by the shop's rule: a parapet above"
    assert 5.7 - one["f"] < fa.WINDOW_ROW[0] * one["f"] and _rows(one, 5.7, two=False) == (1, 0)
    two = fa.scene_fields(shop, "block", h=6.5, area_m2=40.0, p=whole)["facade"]
    assert (two["f"], two["f0"], two["fu"]) == (3.71, 3.91, 2.59) and _rows(two, 6.5, two=False) == (2, 0)
    # a part lower than the shopfront itself is a one-story shop of its own
    assert fa.scene_fields(shop, "body", h=2.5)["facade"]["f"] == 1.95
    # (the parapet is a one-story part's: where the story rule counts two floors in so low a part, as it
    # does with floors of 1.8 m, they divide the wall)
    low = fa.params(floor_m=1.8, commercial_extra_m=0.0)
    assert fa.scene_fields(shop, "body", h=2.8, p=low)["facade"]["f"] == 1.4
    # a two-story front (7.5 m, floors of 3.75 m): its one-story wing carries the shopfront at the same height
    assert (tall["stories"], tall["facade"]["f"]) == (2, 3.75)
    assert fa.scene_fields(tall, "body", h=4.6) == fa.scene_fields(tall)
    assert fa.scene_fields(by[201], "body", h=4.0) == fa.scene_fields(by[201]), "a porch likewise"


def test_a_raised_block_keeps_the_floors_of_the_wall_below_or_is_plain():
    # An upright tier of a pitched roof: the wall between the eaves the stories were counted on and the
    # true eaves, 0.5 to 3 m high. It continues the wall under it, so it keeps the building's floors, and
    # carries windows only when a whole row fits in it (88 of Media's 225 showed a cut row and no whole one)
    items, layers = _town()
    for it in items:
        if it["id"] in (101, 102):
            it["h"], it["eave"] = 9.6, 6.6
    by, _ = _records(items, layers)
    rec = by[101]   # floors of 3.3 m: the third row of windows would run from 7.59 to 9.075 m
    short = fa.scene_fields(rec, "block", h=8.2, z0=6.6, area_m2=60.0)
    assert short["facade"]["s"] == 0 and short["color"] == rec["color"], "1.6 m of wall: the row would be cut"
    assert _rows(rec["facade"], 8.2, 6.6) == (0, 1)
    room = fa.scene_fields(rec, "block", h=9.2, z0=6.6, area_m2=60.0)
    assert room == fa.scene_fields(rec) and _rows(rec["facade"], 9.2, 6.6) == (1, 0), "a whole row fits: same floors"
    assert fa.scene_fields(rec, "block", h=9.2, z0=7.8, area_m2=60.0)["facade"]["s"] == 0, "its base cuts the row"
    assert fa.scene_fields(rec, "block", h=7.2, z0=6.6, area_m2=60.0)["facade"]["s"] == 0, "no row at all: plain wall"
    # a small one is plain by its size before anything else
    assert fa.scene_fields(rec, "block", h=9.2, z0=6.6, area_m2=8.0)["facade"]["s"] == 0
    # a parking deck's openings are wider than a window (0.12 to 0.92 of a floor): a raised block of a deck
    # with decks of 3.0 m holds the third only from 8.76 m up, where a row of windows would fit from 8.25 m
    deck = by[601]
    assert (deck["facade"]["f"], deck["facade"]["b"]) == (3.0, facades.BAND_GLASS)
    assert fa.scene_fields(deck, "block", h=8.5, z0=6.0, area_m2=60.0)["facade"]["s"] == 0, "the opening would be cut"
    assert fa.scene_fields(deck, "block", h=8.8, z0=6.0, area_m2=60.0) == fa.scene_fields(deck)
    assert _rows(deck["facade"], 8.5, 6.0) == (0, 1) and _rows(deck["facade"], 8.8, 6.0) == (1, 0)


def _part(kind, e0, n0, e1, n1, h, z0=0.0, hole=None, segment=1):
    """A part as pixelmedia.roofs makes them: a rectangle (with a hole) from z0 to h."""
    rings = [[[e0, n0], [e1, n0], [e1, n1], [e0, n1]]] + ([hole] if hole else [])
    out = {"polys": [rings], "h": h, "z0": z0, "kind": kind}
    if segment is not None:
        out["segment"] = segment
    return out


def test_a_raised_block_flush_on_its_body_is_one_wall_with_it():
    # pixelmedia.roofs draws the wall between a roof's lowest eaves (where the body ends) and its true
    # eaves as a raised block standing flush on the body. Fitted prism by prism, 45 of Media's 141 such
    # walls would show a row of windows fewer than they hold (a two-story house drawn with one row and a
    # blank band); fitted as one wall they are what they were, and a row runs across the joint
    items, layers = _town()
    for it in items:
        if it["id"] in (101, 102):
            it["h"], it["eave"] = 9.6, 6.6
    by, _ = _records(items, layers)
    rec = by[101]   # the eave height, 6.6 m, is the block's top: two floors of 3.3 m
    body, block = _part("body", 0, 0, 10, 12, 4.9), _part("block", 0.2, 0.2, 9.8, 11.8, 6.6, z0=4.9)
    tiers = [_part("roof", 1, 1, 9, 11, 7.1, z0=6.6), _part("gable", 0, 0, 0.3, 12, 7.1, z0=6.6)]
    got = fa.building_fields(rec, [body, block, *tiers])
    assert got[0] == got[1] == fa.scene_fields(rec), "the record's own floors on both prisms"
    assert _rows(rec["facade"], 6.6) == (2, 0) and _rows(rec["facade"], 4.9) == (1, 1), \
        "whole rows on the wall as one; the second (4.29 to 5.78 m) crosses the joint at 4.9 m"
    alone = fa.scene_fields(rec, "body", h=4.9)["facade"], fa.scene_fields(rec, "block", h=6.6, z0=4.9, area_m2=111.0)
    assert alone[0]["f"] == 3.3 and alone[1]["facade"]["s"] == 0, "prism by prism: a row cut at 4.9 m, a blank band"
    assert (alone[0]["f0"], alone[0]["fu"]) == (3.3, 1.6), "(or, read with two heights, a low floor above the band)"
    assert got[2] == {} and got[3] == fa.scene_fields(rec, "gable")
    # a wall that ends elsewhere than the building's eaves is fitted as one wall too: here the record's
    # floors would cut a row at 8.4 m, so both prisms carry the band's line and the wall's two heights
    wing = fa.building_fields(rec, [_part("body", 0, 0, 10, 12, 6.9), _part("block", 0, 0, 10, 11, 8.4, z0=6.9)])
    assert wing[0]["facade"] == wing[1]["facade"] and wing[0]["facade"]["f"] == 3.3
    assert (wing[0]["facade"]["f0"], wing[0]["facade"]["fu"]) == (3.3, 5.1)
    assert _rows(wing[0]["facade"], 8.4) == (2, 0) and _rows(wing[0]["facade"], 8.4, two=False) == (2, 1)
    assert wing[1] == fa.scene_fields(rec, "block", h=8.4, z0=6.9, wall_top=8.4, area_m2=110.0)
    assert wing[0] == fa.scene_fields(rec, "body", h=6.9, wall_top=8.4, area_m2=120.0, largest=True)
    # a small block that continues a small body's wall is no rooftop unit
    small = fa.building_fields(rec, [_part("body", 0, 0, 4, 4.5, 4.9), _part("block", 0, 0, 3.8, 4.3, 6.6, z0=4.9)])
    assert small[0] == small[1] == fa.scene_fields(rec)
    # and a wall under window_wall_m is plain on both prisms
    low = fa.building_fields(rec, [_part("body", 0, 0, 10, 12, 1.6), _part("block", 0, 0, 10, 11, 2.2, z0=1.6)])
    assert low[0]["facade"]["s"] == low[1]["facade"]["s"] == 0
    # a block over more than half the body is one wall with it: 0.6 of it here (in Media 0.82 to 0.92)
    most = fa.building_fields(rec, [body, _part("block", 0, 0, 10, 7.2, 6.6, z0=4.9)])
    assert most[0] == most[1] == fa.scene_fields(rec)
    # of two blocks that stand on one body, the higher is the wall's top
    stack = fa.building_fields(rec, [body, _part("block", 0, 0, 10, 12, 6.6, z0=4.9),
                                     _part("block", 0, 0, 10, 8, 8.4, z0=4.9)])
    assert stack[0]["facade"] == stack[1]["facade"] == stack[2]["facade"] == wing[0]["facade"], "the wall of 8.4 m"
    # No wall of two prisms: a block over half the body or less, one that starts above the body's top (it
    # stands on roof tiers), one of another roof segment, parts that name no segment
    for other in (_part("block", 0, 0, 10, 6, 6.6, z0=4.9), _part("block", 0.2, 0.2, 9.8, 11.8, 6.6, z0=5.4),
                  _part("block", 0.2, 0.2, 9.8, 11.8, 6.6, z0=4.9, segment=2)):
        apart = fa.building_fields(rec, [body, other])
        assert apart[0]["facade"] == alone[0] and apart[1]["facade"]["s"] == 0, other
    bare = fa.building_fields(rec, [_part("body", 0, 0, 10, 12, 4.9, segment=None),
                                    _part("block", 0.2, 0.2, 9.8, 11.8, 6.6, z0=4.9, segment=None)])
    assert bare[0]["facade"] == alone[0] and bare[1]["facade"]["s"] == 0


def test_building_fields_gives_every_part_of_a_building_its_fields():
    by, _ = _records()
    rec = by[201]   # a detached house: wall 6.4 m, two floors of 3.2 m
    part = _part

    parts = [part("body", 0, 0, 10, 12, 6.4),                       # 120 m2: the house
             part("body", 10, 0, 14, 6, 4.1),                       # a wing of 24 m2, 4.1 m
             part("block", 2, 2, 5, 5, 8.0),                        # a 9 m2 stair head
             part("block", 0, 6, 10, 12, 9.6, hole=[[2, 8], [4, 8], [4, 10], [2, 10]]),   # 56 m2, three floors
             part("roof", 1, 1, 9, 11, 6.9, z0=6.4),
             part("gable", 0, 0, 0.3, 12, 6.9, z0=6.4),
             part("block", 0, 0, 10, 12, 7.4, z0=6.9)]              # an upright tier: 0.5 m of wall
    got = fa.building_fields(rec, parts)
    assert len(got) == len(parts)
    assert got[0] == fa.scene_fields(rec) and got[0]["facade"]["f"] == 3.2
    assert got[1] == fa.scene_fields(rec), "the wing's porch on the house's line: the house's floors fit 4.1 m"
    assert got[2]["facade"]["s"] == 0, "the small block"
    assert got[3]["facade"]["f"] == 3.2 and got[3]["facade"]["s"] != 0, "9.6 m: three floors of 3.2 m"
    assert got[4] == {} and got[5] == fa.scene_fields(rec, "gable")
    assert got[6]["facade"]["s"] == 0, "no whole row between 6.9 and 7.4 m"
    for k, p_ in enumerate(parts):
        if got[k] and got[k]["facade"]["s"]:
            assert _rows(got[k]["facade"], p_["h"], p_["z0"])[1] == 0, f"part {k}: no cut row"
    assert got == [fa.scene_fields(rec, p_["kind"], area_m2=a, h=p_["h"], z0=p_["z0"], largest=(k == 0))
                   for k, (p_, a) in enumerate(zip(parts, (120.0, 24.0, 9.0, 56.0, None, None, 120.0)))]
    # a building that is one small block keeps its windows: it is its own largest part
    alone = fa.building_fields(rec, [part("block", 0, 0, 4, 4, 6.4), part("roof", 0, 0, 4, 4, 6.9, z0=6.4)])
    assert alone[0] == fa.scene_fields(rec)
    # of two parts of one size the first is the largest; parameters reach every part
    twins = fa.building_fields(rec, [part("block", 0, 0, 4, 4, 6.4), part("block", 4, 0, 8, 4, 6.4)])
    assert twins[0]["facade"]["s"] != 0 and twins[1]["facade"]["s"] == 0
    assert fa.building_fields(rec, parts, fa.params(small_block_m2=5.0))[2]["facade"]["s"] != 0
    assert fa.building_fields(rec, []) == []
    # a part's area is its plan without its holes: a ring of 25 m2 around a 9 m2 shaft is a small block
    ring = part("block", 12, 0, 17, 5, 8.0, hole=[[13, 1], [16, 1], [16, 4], [13, 4]])
    solid = part("block", 12, 0, 17, 5, 8.0)
    assert fa.building_fields(rec, [parts[0], ring])[1]["facade"]["s"] == 0
    assert fa.building_fields(rec, [parts[0], solid])[1]["facade"]["s"] != 0


def test_records_do_not_depend_on_the_order_of_the_buildings():
    items, layers = _town()
    by, recs = _records(items, layers)
    assert [r["id"] for r in recs] == [it["id"] for it in items], "one record per item, in the items' order"
    shuffled = list(items)
    random.Random(5).shuffle(shuffled)
    again, recs2 = _records(shuffled, layers)
    assert [r["id"] for r in recs2] == [it["id"] for it in shuffled]
    assert again == by
    assert _records(items, layers)[0] == by, "and are the same on every call"


def test_odd_shapes_and_missing_heights_do_not_break_anything():
    from shapely.geometry import MultiPolygon

    items, layers = _town()
    odd = [
        {"id": 951, "geom": MultiPolygon([box(-200, 60, -190, 70), box(-186, 60, -180, 66)]), "h": 6.4, "props": {}},
        {"id": 952, "geom": Polygon([(260, 10), (290, 10), (290, 40), (260, 40)],
                                    [[(270, 20), (280, 20), (280, 30), (270, 30)]]), "h": 9.0, "props": {}},  # a court
        {"id": 953, "geom": box(-60, 70, -50, 82), "h": float("nan"), "props": None},
        {"id": 954, "geom": box(-40, 70, -30, 82), "props": {}},                     # no height at all
        {"id": "L7", "geom": box(-20, 70, -10, 82), "h": 6.4, "eave": -1.0},         # a text id, a nonsense eave
    ]
    by, recs = _records(items + odd, layers)
    assert len(recs) == len(items) + 5
    for bid in (951, 952, 953, 954, "L7"):
        r = by[bid]
        assert r["facade"]["f"] > 0 and r["facade"]["f"] == r["facade"]["f"], "a finite floor height"
        json.dumps(r, allow_nan=False)
    assert by[953]["wall_m"] == by[954]["wall_m"] == fa.DEFAULTS["floor_m"] and by[953]["stories"] == 1
    assert by["L7"]["wall_m"] == 6.4, "a nonsense eave is no eave"
    # the town's own records are untouched by the newcomers
    alone, _ = _records(items, layers)
    assert all(by[k] == v for k, v in alone.items())


def test_records_with_no_layers_at_all():
    # Another town before its layers are fetched: every use is the default,
    # nothing has a band, nothing fails
    items, _ = _town()
    recs = fa.records(items, _layers())
    assert len(recs) == len(items)
    assert {r["use_source"] for r in recs} == {"default", "osm"}
    assert all(r["front"] == [] and not r["spec"]["porch"] and not r["spec"]["storefront"] for r in recs)
    assert fa.summary(recs)["facade_match_rate"] < 0.1
    assert fa.records([], _layers()) == [] and fa.summary([])["facade_match_rate"] == 0.0


# --- loading ------------------------------------------------------------------------

CFG = {"name": "testville", "bbox_wgs84": [-75.40, 39.91, -75.38, 39.93], "projection_origin": [-75.39, 39.92]}


def _lonlat_ring(frame, coords):
    return [[float(v) for v in frame.to_wgs84(e, n)] for e, n in coords]


def _write(raw, name, features):
    (raw / f"testville_{name}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))


def _poly(frame, coords, **props):
    ring = _lonlat_ring(frame, coords)
    return {"type": "Feature", "properties": props, "geometry": {"type": "Polygon", "coordinates": [ring + ring[:1]]}}


@pytest.fixture()
def raw(tmp_path):
    frame = local_frame(CFG)
    square = [(0, 0), (100, 0), (100, 100), (0, 100)]
    bowtie = [(0, 0), (100, 100), (100, 0), (0, 100)]  # self-intersecting, like one zoning polygon as published
    _write(tmp_path, "landuse", [_poly(frame, square, lu23catn="Residential", lu23subn="Residential: Multifamily",
                                       mixeduse="N", mun_name="Testville", acres=2.4, objectid=5)])
    _write(tmp_path, "zoning", [_poly(frame, bowtie, MUNI_NAME="Testville", LABEL="MS", OVERALL_CA="Commercial",
                                      Zoning_Dis="9-MS", Legend_Inf="Main Street")])
    _write(tmp_path, "nsi", [{"type": "Feature", "properties": {"occtype": "res1-2swb", "num_story": 2, "sqft": 1500,
                                                                 "bldgtype": "W"},
                              "geometry": {"type": "Point", "coordinates": _lonlat_ring(frame, [(10, 10)])[0]}}])
    _write(tmp_path, "structures_usa", [_poly(frame, square, BUILD_ID=1, OCC_CLS="Residential",
                                              PRIM_OCC="Single Family Dwelling", HEIGHT=None)])
    line = _lonlat_ring(frame, [(-50, -10), (150, -10)])
    _write(tmp_path, "streets", [
        {"type": "Feature", "properties": {"highway": h, "name": "x", "osm_id": i},
         "geometry": {"type": "LineString", "coordinates": line}}
        for i, h in enumerate(["residential", "service", "footway", "primary", "path", "living_street"])])
    (tmp_path / "testville_buildings_osm.json").write_text(json.dumps({"elements": [
        {"type": "way", "id": 7, "tags": {"building": "yes", "shop": "florist", "name": "Petals", "phone": "555",
                                          "addr:street": "Main St", "building:levels": "2"}},
        {"type": "way", "id": 8, "tags": {"name": "nothing kept"}}]}))
    return tmp_path


def test_layers_are_read_into_local_meters_with_named_properties_only(raw):
    layers = fa.load_layers(CFG, raw=raw)
    assert layers["missing"] == [] and layers["landmarks"] == []
    (lu,) = layers["landuse"]
    assert set(lu) == {"geom", "cat", "sub", "mixed"} and lu["sub"] == "Residential: Multifamily" and not lu["mixed"]
    assert lu["geom"].bounds == pytest.approx((0, 0, 100, 100), abs=0.01)
    (zone,) = layers["zoning"]
    assert (zone["muni"], zone["label"], zone["category"]) == ("Testville", "MS", "COMMERCIAL")
    assert zone["geom"].is_valid and zone["geom"].area == pytest.approx(5000, rel=0.01), "the bow tie was repaired"
    (point,) = layers["nsi"]
    assert set(point) == {"geom", "occ", "stories"} and (point["occ"], point["stories"]) == ("RES1-2SWB", 2)
    assert (point["geom"].x, point["geom"].y) == pytest.approx((10, 10), abs=0.01)
    assert layers["usa"][0]["prim"] == "Single Family Dwelling" and set(layers["usa"][0]) == {"geom", "cls", "prim"}
    assert len(layers["roads"]) == 3, "residential, primary and living_street; not the driveway or the paths"
    assert layers["osm_tags"] == {"way/7": {"building": "yes", "shop": "florist", "building:levels": "2"}}, \
        "no name, phone or address"


def test_missing_files_are_reported_not_fatal(tmp_path):
    layers = fa.load_layers(CFG, raw=tmp_path)
    assert layers["missing"] == [f"testville_{n}" for n in ("landuse.geojson", "zoning.geojson", "nsi.geojson",
                                                            "structures_usa.geojson", "streets.geojson",
                                                            "buildings_osm.json")]
    assert all(layers[k] == [] for k in ("landuse", "zoning", "nsi", "usa", "roads")) and layers["osm_tags"] == {}


def test_a_strict_load_stops_on_a_missing_layer_file(raw, tmp_path):
    # RI-13: a missing layer changes the whole map and no gate notices. Without the streets file every
    # porch and shopfront of Media goes (1,872 and 208 to 0) while facade_match_rate stays 1.000. A build
    # that must not go on with half its layers asks for strict
    assert fa.load_layers(CFG, raw=raw, strict=True) == fa.load_layers(CFG, raw=raw), "nothing missing: the same layers"
    (raw / "testville_streets.geojson").unlink()
    (raw / "testville_nsi.geojson").unlink()
    assert fa.load_layers(CFG, raw=raw)["missing"] == ["testville_nsi.geojson", "testville_streets.geojson"]
    with pytest.raises(FileNotFoundError) as caught:
        fa.load_layers(CFG, raw=raw, strict=True)
    assert "testville_streets.geojson" in str(caught.value) and "testville_nsi.geojson" in str(caught.value)
    assert "testville_landuse.geojson" not in str(caught.value) and str(raw) in str(caught.value)
    (raw / "testville_buildings_osm.json").unlink()
    with pytest.raises(FileNotFoundError, match="testville_buildings_osm.json"):
        fa.load_layers(CFG, raw=raw, strict=True)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="testville_landuse.geojson"):
        fa.load_layers(CFG, raw=empty, strict=True)


def test_buildings_are_loaded_from_the_footprint_file(tmp_path):
    frame = local_frame(CFG)
    path = tmp_path / "buildings.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [
        _poly(frame, [(0, 0), (10, 0), (10, 8), (0, 8)], objectid=123456789, source="microsoft", split=True,
              osm_id="way/7", osm_building="yes")]}))
    (item,) = fa.load_buildings(CFG, path)
    assert item["id"] == 123456789 and item["props"]["split"] is True and item["props"]["osm_id"] == "way/7"
    assert item["geom"].area == pytest.approx(80, rel=1e-3)


def test_the_landmark_file_is_checked_when_it_is_read(tmp_path):
    frame = local_frame(CFG)
    path = tmp_path / "landmarks.json"

    def load(entry):
        path.write_text(json.dumps({"landmarks": [entry]}))
        return fa.load_landmarks(path, frame)

    lon, lat = (float(v) for v in frame.to_wgs84(10.0, 20.0))
    lon2, lat2 = (float(v) for v in frame.to_wgs84(30.0, 20.0))
    ok = {"name": "Hall", "lon": lon, "lat": lat, "also": [[lon2, lat2]], "source": "a plaque", "use": "civic",
          "material": "marble", "stories": 3, "storefront": False, "note": "ignored"}
    (mark,) = load(ok)
    assert mark["points"] == [pytest.approx((10.0, 20.0), abs=1e-6), pytest.approx((30.0, 20.0), abs=1e-6)]
    assert {k: mark[k] for k in ("name", "use", "material", "stories", "storefront")} == \
        {"name": "Hall", "use": "civic", "material": "marble", "stories": 3, "storefront": False}
    assert "note" not in mark
    with pytest.raises(ValueError, match="source"):
        load({**ok, "source": " "})
    with pytest.raises(ValueError, match="lon, lat"):
        load({k: v for k, v in ok.items() if k != "lat"})
    with pytest.raises(ValueError, match="unknown use"):
        load({**ok, "use": "castle"})
    with pytest.raises(ValueError, match="unknown material"):
        load({**ok, "material": "granite"})
    # RG-11: "residential" is what a land-use polygon says before a size makes it a house or flats. It
    # has no style of its own: accepted when read, it stopped records() with KeyError('residential')
    with pytest.raises(ValueError, match="unknown use 'residential'"):
        load({**ok, "use": "residential"})
    assert "residential" not in fa.LANDMARK_USES and "house" in fa.LANDMARK_USES and "apartment" in fa.LANDMARK_USES
    # an entry's own reach: a number of meters, 0 for "only the building the point lies in"
    assert "snap_m" not in mark, "none given: the usual reach (landmark_snap_m)"
    assert load({**ok, "snap_m": 0})[0]["snap_m"] == 0.0 and load({**ok, "snap_m": 2.5})[0]["snap_m"] == 2.5
    for bad in (-1, True, "8", [8], float("nan")):
        with pytest.raises(ValueError, match="snap_m"):
            load({**ok, "snap_m": bad})
    # through load_layers: by argument, or by the config key (relative to the repository)
    path.write_text(json.dumps({"landmarks": [ok]}))
    assert fa.load_layers(CFG, raw=tmp_path, landmarks=path)["landmarks"][0]["name"] == "Hall"


@pytest.mark.parametrize("use", sorted(fa.FAMILY))
def test_every_use_a_landmark_may_name_can_be_drawn(use, tmp_path):
    # what the loader lets through, records() must be able to draw: the two lists cannot drift apart
    frame = local_frame(CFG)
    lon, lat = (float(v) for v in frame.to_wgs84(5.0, 4.0))
    path = tmp_path / "landmarks.json"
    path.write_text(json.dumps({"landmarks": [{"name": "A place", "lon": lon, "lat": lat, "source": "a test",
                                               "use": use}]}))
    items = [{"id": 1, "geom": box(0, 0, 10, 8), "props": {}, "h": 7.0}]
    if use not in fa.LANDMARK_USES:
        with pytest.raises(ValueError, match="unknown use"):
            fa.load_landmarks(path, frame)
        return
    (rec,) = fa.records(items, _layers(landmarks=fa.load_landmarks(path, frame)))
    assert (rec["use"], rec["use_source"], rec["landmark"]) == (use, "landmark", "A place")
    assert rec["style"] in facades.STYLE_IDS and rec["material"] in facades.PALETTES
    assert fa.scene_fields(rec)["facade"]["s"] == facades.STYLE_IDS[rec["style"]]


def _landmark(frame, name, east, north, **more):
    lon, lat = (float(v) for v in frame.to_wgs84(east, north))
    return {"name": name, "lon": lon, "lat": lat, "source": "made up for this test", **more}


def test_landmarks_kept_out_of_git_follow_the_tracked_ones(tmp_path, monkeypatch):
    # R-prod-08: an entry that a published list must not hold is kept in the folder
    # "local" beside the tracked file, which git ignores, and the build still gets one list in one order
    frame = local_frame(CFG)
    path = tmp_path / "config" / "town_landmarks.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"landmarks": [_landmark(frame, "Hall", 10.0, 20.0, use="civic"),
                                              _landmark(frame, "Depot", 50.0, 20.0, stories=1)]}))
    local = fa.local_landmark_file(path)
    assert local == tmp_path / "config" / "local" / "town_landmarks.json"
    tracked = fa.load_landmarks(path, frame)
    assert [m["name"] for m in tracked] == ["Hall", "Depot"]
    assert fa.load_layers(CFG, raw=tmp_path, landmarks=path)["landmarks"] == tracked, "no local file: the tracked list"
    local.parent.mkdir()
    local.write_text(json.dumps({"about": "not read", "landmarks": [
        _landmark(frame, "Corner house", 90.0, 20.0, material="white"),
        _landmark(frame, "Annex", 10.0, 60.0, use="office")]}))
    merged = fa.load_landmarks(path, frame, local=True)
    assert [m["name"] for m in merged] == ["Hall", "Depot", "Corner house", "Annex"] and merged[:2] == tracked
    assert merged[2]["points"] == [pytest.approx((90.0, 20.0), abs=1e-6)] and merged[2]["material"] == "white"
    assert fa.load_landmarks(path, frame) == tracked, "asked for by itself, the tracked file is read alone"
    # the build's two ways in: a path handed over, and the config's key (relative to the repository)
    assert fa.load_layers(CFG, raw=tmp_path, landmarks=path)["landmarks"] == merged
    monkeypatch.setattr(fa, "REPO_ROOT", tmp_path)
    cfg = {**CFG, "facade_attrs": {"landmarks": "config/town_landmarks.json"}}
    assert fa.load_layers(cfg, raw=tmp_path)["landmarks"] == merged
    # a local entry does its work like any other
    items = [{"id": 1, "geom": box(85, 15, 95, 25), "props": {}, "h": 7.0}]
    (rec,) = fa.records(items, _layers(landmarks=merged))
    assert (rec["landmark"], rec["material"], rec["material_source"]) == ("Corner house", "white", "landmark")


@pytest.mark.parametrize("text, said", [
    ("{not json", "not JSON"),
    ("", "not JSON"),
    ("[]", "a landmark file is"),
    ('{"landmarks": {"name": "Lost"}}', "a landmark file is"),
    ('{"landmarks": ["Lost"]}', "a landmark file is"),
    ('{"landmarks": [{"name": "Lost", "lon": -75.39, "lat": 39.92}]}', "needs a name, lon, lat and a source"),
    ('{"landmarks": [{"name": "Lost", "lon": "west", "lat": 39.92, "source": "made up"}]}', "must be numbers"),
    ('{"landmarks": [{"name": "Lost", "lon": -75.39, "lat": 39.92, "also": [[1]], "source": "made up"}]}',
     "must be numbers"),
    ('{"landmarks": [{"name": "Lost", "lon": -75.39, "lat": 39.92, "source": "made up", "material": ["white"]}]}',
     "unknown material"),
])
def test_a_broken_local_landmark_file_stops_the_load_and_is_named(tmp_path, text, said):
    frame = local_frame(CFG)
    path = tmp_path / "landmarks.json"
    path.write_text(json.dumps({"landmarks": [_landmark(frame, "Hall", 10.0, 20.0, use="civic")]}))
    local = fa.local_landmark_file(path)
    local.parent.mkdir()
    local.write_text(text)
    for load in (lambda: fa.load_landmarks(path, frame, local=True),
                 lambda: fa.load_layers(CFG, raw=tmp_path, landmarks=path)):
        with pytest.raises(ValueError) as caught:
            load()
        assert str(local) in str(caught.value) and said in str(caught.value), str(caught.value)
    assert [m["name"] for m in fa.load_landmarks(path, frame)] == ["Hall"], "the tracked file is not at fault"


def test_landmark_errors_name_their_file_and_a_name_cannot_be_in_both(tmp_path):
    frame = local_frame(CFG)
    path = tmp_path / "landmarks.json"
    path.write_text("{}")
    assert fa.load_landmarks(path, frame, local=True) == [], "a file without a list is an empty list, as before"
    path.write_text(json.dumps({"landmarks": [_landmark(frame, "Hall", 10.0, 20.0, use="castle")]}))
    with pytest.raises(ValueError, match="unknown use 'castle'") as caught:
        fa.load_landmarks(path, frame)
    assert str(caught.value).startswith(f"{path}: "), "with two files, an error says which one"
    # A local entry is added to the list. One that bore a tracked entry's name could be taken for it in
    # the QA's lists (facade_landmarks, facade_landmarks_missing go by name)
    path.write_text(json.dumps({"landmarks": [_landmark(frame, "Hall", 10.0, 20.0, use="civic")]}))
    local = fa.local_landmark_file(path)
    local.parent.mkdir()
    local.write_text(json.dumps({"landmarks": [_landmark(frame, "Hall", 90.0, 20.0, material="white")]}))
    with pytest.raises(ValueError, match="does not replace") as caught:
        fa.load_landmarks(path, frame, local=True)
    assert str(local) in str(caught.value) and str(path) in str(caught.value) and "'Hall'" in str(caught.value)


# --- Media's reviewed landmark file -----------------------------------------------------

LANDMARKS = REPO_ROOT / "config" / "media_landmarks.json"


def test_medias_landmark_file_is_well_formed():
    cfg = load_config("media_borough")
    marks = fa.load_landmarks(LANDMARKS, local_frame(cfg))  # raises on a missing source, unknown use or material
    assert 10 <= len(marks) <= 40, "a small reviewed file"
    assert len({m["name"] for m in marks}) == len(marks)
    by = {m["name"]: m for m in marks}
    assert by["Delaware County Courthouse"]["material"] == "marble"
    assert by["Media Armory"]["material"] == "greystone" and by["Media Armory"]["storefront"] is False
    for m in marks:
        assert any(k in m for k in ("use", "material", "stories")), m["name"]
        for e, n in m["points"]:
            assert abs(e) < 1500 and abs(n) < 1500, f"{m['name']} is not in Media"
    body = json.loads(LANDMARKS.read_text())
    assert all(len(e["source"]) > 20 and "\n" not in e["source"] for e in body["landmarks"]), "one line each"
    # L-01, D-05: the three water tanks (two of them the tallest things on the map) and the treatment
    # plant's round tank are pinned as what the photo shows: pale drums without a window
    tanks = [m for m in marks if "tank" in m["name"].lower()]
    assert len(tanks) == 4 and sum("water tank" in m["name"].lower() for m in tanks) == 3
    for m in tanks:
        assert m["use"] == "utility" and fa.USE_STYLE[m["use"]] == facades.PLAIN_STYLE, m["name"]
        assert min(m["wall_rgb"]) >= 190 and max(m["wall_rgb"]) - min(m["wall_rgb"]) <= 12, "white to light grey"
        assert m["material"] in ("white", "concrete")
    # R-facades-trees-01: the two courts of West End Flats, buildings the LiDAR found alone, are pinned
    # plain in the block's brick by place (their ids change whenever the roofs are traced again), each
    # with no reach beyond the building its point lies in
    courts = [m for m in marks if "court" in m["name"].lower() and m.get("use") == "outbuilding"]
    assert sorted(m["name"] for m in courts) == ["West End Flats court (east)", "West End Flats court (west)"]
    for m in courts:
        assert m["snap_m"] == 0 and len(m["points"]) == 1 and fa.USE_STYLE[m["use"]] == facades.PLAIN_STYLE
        assert m["material"] == "brick" and m["wall_rgb"] == courts[0]["wall_rgb"], "one brick for both"
    assert [m["name"] for m in marks if "snap_m" in m] == [m["name"] for m in courts], "no other entry sets a reach"


def test_medias_local_landmarks_are_kept_out_of_git():
    # R-prod-08: entries that stay on this machine are in config/local/, and what
    # keeps that folder out of a commit is one line of .gitignore
    import shutil
    import subprocess

    assert fa.local_landmark_file(LANDMARKS) == REPO_ROOT / "config" / "local" / "media_landmarks.json"
    rules = [ln.strip() for ln in (REPO_ROOT / ".gitignore").read_text().splitlines()]
    assert "config/local/" in rules and not [ln for ln in rules if ln.startswith("!") and "config/local" in ln]
    if shutil.which("git") is None or not (REPO_ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    paths = ["config/local/media_landmarks.json", "config/local/another_list.json"]
    asked = subprocess.run(["git", "check-ignore", *paths], cwd=REPO_ROOT, capture_output=True, text=True)
    assert asked.stdout.split() == paths
    held = subprocess.run(["git", "ls-files", "config/local"], cwd=REPO_ROOT, capture_output=True, text=True)
    assert held.stdout.strip() == "", "nothing in config/local/ is tracked"
    # the reviewed list itself stays tracked
    other = subprocess.run(["git", "check-ignore", "config/media_landmarks.json"], cwd=REPO_ROOT, capture_output=True,
                           text=True)
    assert other.stdout.strip() == ""


def test_medias_local_landmarks_follow_the_rules_of_the_tracked_ones():
    # Skipped where there are none (a fresh clone). The entries are private: every check here counts,
    # so that a failure prints a number and nothing of an entry
    local = fa.local_landmark_file(LANDMARKS)
    if not local.exists():
        pytest.skip("no local landmark entries on this machine")
    frame = local_frame(load_config("media_borough"))
    tracked = fa.load_landmarks(LANDMARKS, frame)
    try:
        merged = fa.load_landmarks(LANDMARKS, frame, local=True)
    except ValueError:
        merged = None
    assert merged is not None, "config/local/media_landmarks.json cannot be loaded: load it by hand to see why"
    more = merged[len(tracked):]
    assert merged[:len(tracked)] == tracked and len(more) >= 1
    assert sum(1 for m in more if not any(k in m for k in ("use", "material", "stories"))) == 0
    assert sum(1 for m in more for e, n in m["points"] if not (abs(e) < 1500 and abs(n) < 1500)) == 0, "all in Media"
    body = json.loads(local.read_text())
    assert sum(1 for e in body["landmarks"] if len(e["source"]) <= 20 or "\n" in e["source"]) == 0, "one line each"


def test_for_area_reads_the_footprint_file_and_the_layers(tmp_path, monkeypatch):
    from pixelmedia import footprints

    frame = local_frame(CFG)
    path = tmp_path / "buildings.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [
        _poly(frame, [(0, 0), (10, 0), (10, 12), (0, 12)], objectid=1),
        _poly(frame, [(20, 0), (24, 0), (24, 5), (20, 5)], objectid=2)]}))
    monkeypatch.setattr(footprints, "buildings_path", lambda cfg: path)
    cfg = {**CFG, "default_building_height_m": 7.0}
    recs = fa.for_area(cfg, {1: 6.4}, raw=tmp_path, floor_m=3.0)   # no layer on disk: defaults all round
    assert [r["id"] for r in recs] == [1, 2] and recs[0]["wall_m"] == 6.4 and recs[1]["wall_m"] == 7.0
    assert recs[0]["record"]["floor_m"] == 3.2 and recs[0]["use_source"] == "default"
    assert recs[1]["outbuilding"], "20 m2"
    eaves = fa.for_area(cfg, {1: 9.0, 2: 3.0}, {1: 6.0}, {1: "pitched"}, raw=tmp_path)
    assert eaves[0]["wall_m"] == 6.0 and eaves[0]["stories"] == 2


# --- on Media's real files (skipped where they are absent) -------------------------------

def _media():
    from pixelmedia import footprints, sources

    cfg = {**load_config("media_borough"),
           "facade_attrs": {"core_zones": [["Media Borough", "ROA"]], "landmarks": "config/media_landmarks.json"}}
    needed = [footprints.buildings_path(cfg)] + [sources.RAW / f"media_borough_{n}.geojson"
                                                 for n in ("landuse", "zoning", "nsi", "structures_usa", "streets")]
    if not all(p.exists() for p in needed):
        pytest.skip("Media's footprints and property layers are not on disk")
    return cfg


@pytest.fixture(scope="module")
def media():
    cfg = _media()
    # A flat 7 m for every footprint: no LiDAR needed, and the use does not depend on it
    heights = {it["id"]: 7.0 for it in fa.load_buildings(cfg)}
    layers = fa.load_layers(cfg)
    items = fa.load_buildings(cfg)
    for it in items:
        it["h"] = heights[it["id"]]
    p = fa.params(cfg)
    return cfg, items, layers, fa.records(items, layers, p), fa.evidence(items, layers, p)


def test_media_every_building_gets_a_drawable_facade(media):
    from pixelmedia import preview

    cfg, items, layers, recs, ev = media
    assert len(recs) == len(items) > 2000 and layers["missing"] == []
    scene = [{"id": r["id"], "h": 7.0, "polys": [[[[0, 0], [9, 0], [9, 9], [0, 9]]]], **fa.scene_fields(r)}
             for r in recs]
    preview.check_items(scene, [])  # what the renderer would refuse


def test_media_uses_come_from_sources(media):
    cfg, items, layers, recs, ev = media
    qa = fa.summary(recs)
    assert qa["facade_match_rate"] >= 0.99, "the land use layer covers every footprint"
    assert qa["facade_confirmed_rate"] >= 0.9
    assert qa["facade_use_source"]["landuse"] > 2000
    assert qa["facade_uses"]["house"] > 1500 and qa["facade_styles"]["twin"] > 300
    # brick leads, but the town is not one color
    materials = qa["facade_materials"]
    assert max(materials, key=materials.get) == "brick" and materials["brick"] < 0.6 * len(recs)
    assert min(materials.get(m, 0) for m in ("siding", "stucco", "fieldstone")) > 100


def test_media_state_street_has_storefronts_and_no_blank_walls(media):
    cfg, items, layers, recs, ev = media
    core = [(it, r) for it, r, e in zip(items, recs, ev) if e["zone"] and e["zone"]["core"]]
    assert len(core) >= 90
    shops = [r for it, r in core if r["spec"]["storefront"]]
    assert len(shops) >= 0.8 * len(core)
    blank = [r["id"] for it, r in core
             if r["style"] == facades.PLAIN_STYLE and it["geom"].area >= fa.DEFAULTS["tiny_area_m2"]]
    assert blank == [], "no windowless building in the main-street core"
    assert all(r["style"] not in fa.HOUSE_STYLES.values() for it, r in core), "no porches on State Street"


def test_media_no_storefront_on_a_house_and_no_band_without_a_street(media):
    cfg, items, layers, recs, ev = media
    for r in recs:
        if r["use"] == "house":
            assert not r["spec"]["storefront"], r["id"]
        if r["spec"]["storefront"] or r["spec"]["porch"]:
            assert r["front"] and "d" in r["facade"], r["id"]
        if r["outbuilding"]:
            assert r["facade"]["s"] == 0 and r["facade"]["b"] == 0


def test_media_every_landmark_lands_on_a_footprint(media):
    cfg, items, layers, recs, ev = media
    applied = {r["landmark"] for r in recs if r["landmark"]}
    # all but the two courts: buildings the footprint file lacks, pinned with no reach (tested below)
    courts = {m["name"] for m in layers["landmarks"] if m.get("snap_m") == 0}
    assert applied == {m["name"] for m in layers["landmarks"]} - courts and len(courts) == 2
    by = {r["landmark"]: r for r in recs if r["landmark"]}
    assert by["Delaware County Courthouse"]["material"] == "marble"
    assert min(by["Delaware County Courthouse"]["color"]) >= 215, "white marble"
    assert by["Media Armory"]["material"] == "greystone" and not by["Media Armory"]["spec"]["storefront"]
    assert by["Minshall House"]["outbuilding"] is False
    assert by["Government Center Garage"]["style"] == "parking"
    # the water tanks and the treatment plant's tank: plain pale walls, each on a footprint of its own
    tanks = {r["id"]: r for r in recs if r["landmark"] and "tank" in r["landmark"].lower()}
    assert {211665957, 139941975, 458049892} <= set(tanks) and len({r["landmark"] for r in tanks.values()}) == 4
    for r in tanks.values():
        assert (r["use"], r["use_source"], r["style"]) == ("utility", "landmark", facades.PLAIN_STYLE)
        assert r["facade"]["s"] == 0 and r["facade"]["b"] == 0 and not r["outbuilding"]
        assert min(r["color"]) >= 190 and r["spec"]["color_source"] == "record", "the pinned pale wall, not a guess"
    assert tanks[211665957]["color"] == tanks[139941975]["color"] == tanks[458049892]["color"], "one paint for all"


def test_media_the_courts_of_west_end_flats_are_pinned_by_place(media):
    # R-facades-trees-01. On the footprints alone the two pins mark nothing and the block around them
    # keeps its windows; a building the LiDAR finds at a pin is plain in the block's brick, whatever its
    # id, its height and its outline
    cfg, items, layers, recs, ev = media
    courts = [m for m in layers["landmarks"] if m.get("snap_m") == 0]
    pins = [Point(*m["points"][0]) for m in courts]
    assert len(pins) == 2 and not any(it["geom"].contains(pin) for it in items for pin in pins), \
        "no footprint holds a court's pin"
    around = [min(range(len(items)), key=lambda i: items[i]["geom"].distance(pin)) for pin in pins]
    assert around[0] == around[1], "one block around both"
    block = recs[around[0]]
    assert block["landmark"] is None and block["facade"]["s"] != 0 and block["style"] == "apartment_low"
    assert all(m["wall_rgb"] == block["color"] for m in courts), "pinned in the block's own wall color"
    assert min(items[around[0]]["geom"].distance(pin) for pin in pins) < fa.DEFAULTS["landmark_snap_m"], \
        "one pin lies within the usual reach of the block: without snap_m 0 the block itself would be made plain"
    # the LiDAR's courts, as squares of 6 m around the pins with made-up ids and heights
    found = [{"id": 900000001 + k, "geom": pin.buffer(3.0, cap_style="square"), "top_m": 30.0, "eave_m": 30.0,
              "source": "lidar"} for k, pin in enumerate(pins)]
    near = [it for it in items if it["geom"].distance(pins[0]) < 150]
    by = {r["id"]: r for r in fa.records(near + found, layers, fa.params(cfg, lidar_additions=True))}
    for k, m in enumerate(courts):
        r = by[900000001 + k]
        assert (r["landmark"], r["style"], r["facade"]["s"]) == (m["name"], facades.PLAIN_STYLE, 0)
        assert r["color"] == m["wall_rgb"]
    assert by[items[around[0]]["id"]]["facade"]["s"] != 0 and by[items[around[0]]["id"]]["landmark"] is None


# --- through the real renderer -------------------------------------------------------------
#
# Two things the records rely on that only render/render.js can confirm:
# a facade with style id 0 is a plain wall in the facade's wall color, and
# the "wide" band of a parking deck paints dark openings.

SIZE = 256


@pytest.fixture(scope="module")
def stage(request):
    """A folder of this run's own under output/ (the renderer serves the
    repository), with a flat grey ground image and a scene skeleton around
    one 20 x 20 x 9 m building."""
    import shutil
    import tempfile

    import numpy as np
    from PIL import Image

    pytest.importorskip("playwright.sync_api")
    from pixelmedia.projection import IsoCamera

    (REPO_ROOT / "output").mkdir(exist_ok=True)
    root = __import__("pathlib").Path(tempfile.mkdtemp(prefix="_test_facade_attrs_", dir=REPO_ROOT / "output"))
    request.addfinalizer(lambda: shutil.rmtree(root, ignore_errors=True))
    rel = root.relative_to(REPO_ROOT).as_posix()
    Image.new("RGB", (64, 64), (128, 128, 128)).save(root / "ground.png")
    cfg = load_config("media_borough")
    cam = IsoCamera.from_config(cfg)
    sx, sy = cam.world_to_screen(np.array([0.0]), np.array([0.0]), 4.5)
    mpp = cam.meters_per_pixel
    frame = {"name": "f", "col": 0, "row": 0,
             "left": (float(sx[0]) - SIZE / 2) * mpp, "right": (float(sx[0]) + SIZE / 2) * mpp,
             "top": -(float(sy[0]) - SIZE / 2) * mpp, "bottom": -(float(sy[0]) + SIZE / 2) * mpp}
    scene = {"name": "t", "camera": cam.three_js_params(3000.0), "meters_per_pixel": mpp, "frame_px": SIZE,
             "frames": [frame], "trees": [],
             "ground": {"image": f"{rel}/ground.png", "extent_m": [-100, -100, 100, 100],
                        "uv_poly": {"u": [0.005, 0, 0.5, 0, 0, 0], "v": [0, 0.005, 0.5, 0, 0, 0]}}}
    ring = [[-10, -10], [10, -10], [10, 10], [-10, 10]]

    def render(name, building, mode="color"):
        import numpy as np

        from pixelmedia.browser_render import Renderer

        (root / f"{name}.json").write_text(json.dumps({**scene, "buildings": [
            {"id": 1, "h": 9.0, "polys": [[ring]], **building}]}))
        with Renderer(f"{rel}/{name}.json", SIZE) as r:
            return np.asarray(r.frame(0, mode)).astype(int)

    return render


def _one_record(**over):
    """The record of one building of the synthetic town, by id."""
    items, layers = _town()
    by, _ = _records(items, layers)
    return by[over["bid"]]


def _painted(rec, rgb):
    """The record's scene fields in a wall color that stands out from the grey ground."""
    return {"facade": {**rec["facade"], "w": list(rgb)}, "color": list(rgb)}


def test_a_shed_renders_as_a_plain_wall_in_its_color(stage):
    import numpy as np

    red = [200, 80, 60]
    shed = _one_record(bid=203)
    assert shed["facade"]["s"] == 0
    with_facade = stage("shed", _painted(shed, red))
    bare = stage("bare", {"color": red})
    assert np.array_equal(with_facade, bare), "style id 0: no windows, no bands, the wall color"
    walls = np.abs(bare - 128).max(axis=2) > 6
    assert walls.sum() > 1500
    # a house in the same color is not plain: its windows are darker
    house = _one_record(bid=201)
    windows = stage("house", _painted(house, red))
    changed = np.abs(windows - bare).max(axis=2) > 6
    assert 0.05 < changed[walls].mean() < 0.7 and not changed[~walls].any()


def test_a_parking_deck_renders_dark_open_bays(stage):
    import numpy as np

    pale = [245, 245, 245]
    deck = _one_record(bid=601)
    shot = stage("deck", _painted(deck, pale))
    plain = stage("deck_plain", {"color": pale})
    walls = np.abs(plain - 128).max(axis=2) > 6
    dark = shot.mean(axis=2) < plain.mean(axis=2) - 40
    assert dark[walls].mean() > 0.4, "most of each wall is opening"
    assert np.array_equal(stage("deck", _painted(deck, pale), "mask"), stage("deck_plain", {"color": pale}, "mask"))
