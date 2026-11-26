"""Reviewed data corrections applied in the scene build
(pixelmedia.reviewed): height overrides for footprints whose recorded height
is a data error, footprints excluded from the stadium (seating-row) rule,
structures and roof parts dropped at reviewed points; the other reviewed
lists in config/ (QA exceptions, invented-water holds); and the three lists
of reviewed places (roof shapes, ground fills, photo overrides).

The lists in config/ are empty for Media. Pixel Philly's entries, reviewed
against Philadelphia's data, are the test data here
(tests/fixtures/reviewed/): real entries of every kind, which the lists in
config/ must never hold again, because their ids and places are another
map's."""

import importlib.util
import json
import shutil

import pytest

from pixelmedia import footprints, region_runner, reviewed
from pixelmedia.projection import CITY_LIMITS, REPO_ROOT, load_config
from pixelmedia.qa_scan import find_needles

FIXTURES = REPO_ROOT / "tests" / "fixtures" / "reviewed"
CONFIG = REPO_ROOT / "config"
# Lists of {"about", "entries"}: what every entry must say besides its id
ENTRY_LISTS = {
    "height_overrides.json": ("reason", "source", "reviewed", "mode"),
    "stadium_exclusions.json": ("reason", "source", "reviewed"),
    "structure_exclusions.json": ("reason", "source", "reviewed", "lonlat"),
    "part_caps.json": ("reason", "source", "reviewed", "lonlat", "area", "radius_m", "max_m"),
}
# Lists of reviewed places, {"about", "entries"} too: every entry says id, area,
# lonlat, reason, source and reviewed, and what its list needs besides
# (pixelmedia.reviewed.entry_problems)
PLACE_LISTS = ("roof_shapes.json", "ground_fills.json", "photo_overrides.json")
ALL_LISTS = (*ENTRY_LISTS, "qa_exceptions.json", "invented_water_holds.json", *PLACE_LISTS)


def _sq(x, y, s):
    return [[[x, y], [x + s, y], [x + s, y + s], [x, y + s], [x, y]]]


def _scrapyard():
    """A 6 x 6 m 'tank' recorded at 42 m among 6-10 m sheds and a 9 m
    warehouse (5458 Tacony St: 38 m², City record 138 ft)."""
    bs = [{"id": 478499, "h": 42.06, "polys": [_sq(0, 0, 6)], "ceiling_m": 42.5, "typical_m": 42.06}]
    for k, (x, y, h) in enumerate([(12, 0, 6.0), (-16, 0, 8.0), (0, 14, 10.0), (0, -20, 9.0)]):
        bs.append({"id": 1000 + k, "h": h, "polys": [_sq(x, y, 8)], "ceiling_m": h, "typical_m": h})
    bs.append({"id": 2000, "h": 30.0, "polys": [_sq(300, 300, 20)]})  # far away: not a neighbor
    return bs


OVR = {"478499": {"id": 478499, "mode": "neighbor", "reason": "r", "source": "s", "reviewed": "2026-11-02"}}


def test_neighbor_override_takes_the_surroundings_height():
    bs = _scrapyard()
    qa = reviewed.apply_height_overrides(bs, OVR, default_m=10.0)
    b = bs[0]
    assert b["h"] == pytest.approx(8.5)  # median of 6, 8, 9, 10 (within NEIGHBOR_RADIUS_M)
    # LiDAR shaping and its noise ceiling mustn't bring the bad height back
    assert b["height_override"] and b["ceiling_m"] is None and b["typical_m"] is None
    assert qa == [{"id": 478499, "mode": "neighbor", "from_m": 42.06, "to_m": 8.5, "neighbors": 4}]
    assert [x["h"] for x in bs[1:]] == [6.0, 8.0, 10.0, 9.0, 30.0]


def test_needle_scan_passes_on_the_fixed_data():
    bs = _scrapyard()
    assert [n["id"] for n in find_needles(bs)] == [478499]
    reviewed.apply_height_overrides(bs, OVR, default_m=10.0)
    assert find_needles(bs) == []


def test_meters_override_and_fallback_without_neighbors():
    bs = _scrapyard()
    reviewed.apply_height_overrides(bs, {"2000": {"id": 2000, "mode": "meters", "meters": 12.0}}, default_m=10.0)
    assert bs[-1]["h"] == 12.0
    lone = [{"id": 5, "h": 50.0, "polys": [_sq(0, 0, 5)]}]
    qa = reviewed.apply_height_overrides(lone, {"5": {"id": 5, "mode": "neighbor"}}, default_m=10.0)
    assert lone[0]["h"] == 10.0 and qa[0]["neighbors"] == 0


def test_no_overrides_changes_nothing():
    bs = _scrapyard()
    before = json.dumps(bs)
    assert reviewed.apply_height_overrides(bs, {}, default_m=10.0) == []
    assert json.dumps(bs) == before


def test_bad_mode_is_refused():
    with pytest.raises(ValueError):
        reviewed.apply_height_overrides(_scrapyard(), {"478499": {"id": 478499, "mode": "guess"}}, default_m=10.0)


def test_load_keys_by_string_id(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"entries": [{"id": 478499, "mode": "neighbor"}, {"id": "s12", "mode": "meters",
                                                                               "meters": 5}]}))
    got = reviewed.load(p)
    assert set(got) == {"478499", "s12"}
    assert reviewed.load(tmp_path / "missing.json") == {}


def test_stadium_exclusion():
    ex = {"386385": {"id": 386385}}
    assert reviewed.stadium_excluded(386385, ex) and reviewed.stadium_excluded("386385", ex)
    assert not reviewed.stadium_excluded(1262, ex)


def _undocumented(name, data) -> list:
    """Entries of a {"about", "entries"} list that do not say what was
    checked, where and when (and what the list's kind needs besides)."""
    return [e for e in data["entries"]
            if not e.get("id") or any(e.get(key) in (None, "") for key in ENTRY_LISTS[name])
            or (name == "height_overrides.json" and e["mode"] not in reviewed.MODES)]


@pytest.mark.parametrize("name", sorted(ENTRY_LISTS))
def test_pixel_phillys_reviewed_entries_are_documented(name):
    # Every entry says what was checked, where, and when
    data = json.loads((FIXTURES / name).read_text())
    assert data["entries"] and data["about"]
    assert _undocumented(name, data) == []
    # ... and the check has teeth
    broken = {"about": "x", "entries": [{**data["entries"][0], "reviewed": ""}]}
    assert _undocumented(name, broken) == broken["entries"]


# ---------------------------------------------------------------- the lists in config/ belong to this map


def _regions():
    return {name: load_config(name) for name in region_runner.CITY_REGIONS}


def _on_the_map(lonlat, regions, margin_deg=0.02) -> bool:
    """Is a point within about 2 km of one of the map's areas? (The frames
    see a few hundred metres past an area's bbox; the nearest place of
    another map is tens of kilometres off.)"""
    lon, lat = lonlat
    return any(w - margin_deg <= lon <= e + margin_deg and s - margin_deg <= lat <= n + margin_deg
               for w, s, e, n in (cfg["bbox_wgs84"] for cfg in regions.values()))


def _foreign(name, data, regions, footprint_ids=None) -> list:
    """What in a reviewed list cannot be about this map: an area that is not
    one of its regions, a point far from every region, a footprint id that
    is not in its footprint file (checked when `footprint_ids` is given)."""
    out = []
    if name == "invented_water_holds.json":
        return [f"area {key}" for key in data if key != "_about" and key not in regions]
    if name == "qa_exceptions.json":
        for e in data["needles"]:
            out += [f"needle {e['id']}: area {a}" for a in e.get("areas", []) if a not in regions]
            if e.get("lonlat") and not _on_the_map(e["lonlat"], regions):
                out.append(f"needle {e['id']}: {e['lonlat']} is not on this map")
        return out + [f"alignment: area {e['area']}" for e in data["alignment"] if e.get("area") not in regions]
    for e in data["entries"]:
        if "area" in e and e["area"] not in regions:
            out.append(f"{e['id']}: area {e['area']}")
        if "lonlat" in e and not _on_the_map(e["lonlat"], regions):
            out.append(f"{e['id']}: {e['lonlat']} is not on this map")
        if name in ("height_overrides.json", "stadium_exclusions.json") and footprint_ids is not None \
                and str(e["id"]) not in footprint_ids:
            out.append(f"{e['id']}: no such footprint")
        if name == "ground_fills.json":
            if "footprint" in e and footprint_ids is not None and str(e["footprint"]) not in footprint_ids:
                out.append(f"{e['id']}: no such footprint {e['footprint']}")
            out += [f"{e['id']}: polygon point {pt} is not on this map" for pt in e.get("polygon", [])
                    if not _on_the_map(pt, regions)]
    return out


def _footprint_ids(regions):
    """The objectids of the map's footprint files as text, or None if a file
    is not on this machine (it is built from downloads, not tracked)."""
    ids = set()
    for cfg in regions.values():
        path = footprints.buildings_path(cfg)
        if not path.exists():
            return None
        ids |= {str(f["properties"]["objectid"]) for f in json.loads(path.read_text())["features"]}
    return ids


@pytest.mark.parametrize("name", ALL_LISTS)
def test_the_lists_in_config_hold_nothing_from_another_map(name):
    data = json.loads((CONFIG / name).read_text())
    regions = _regions()
    # the shape every reader expects, entries or none
    if name in ENTRY_LISTS:
        assert set(data) == {"about", "entries"} and isinstance(data["entries"], list) and data["about"]
        assert _undocumented(name, data) == []
        assert reviewed.load(CONFIG / name) == {str(e["id"]): e for e in data["entries"]}
    elif name in PLACE_LISTS:
        assert set(data) == {"about", "entries"} and isinstance(data["entries"], list) and data["about"]
        kind = name.removesuffix(".json")
        assert [p for e in data["entries"] for p in reviewed.entry_problems(kind, e)] == []
        # the loader the scene build uses reads the same file, area by area
        assert getattr(reviewed, kind.upper()) == CONFIG / name
        loaded = [e for area in regions for e in getattr(reviewed, kind)(area)]
        assert sorted(e["id"] for e in loaded) == sorted(e["id"] for e in data["entries"])
    elif name == "qa_exceptions.json":
        assert set(data) == {"about", "match_m", "match_h_m", "needles", "alignment"}
        assert (data["match_m"], data["match_h_m"]) == (3.0, 2.0)
        assert isinstance(data["needles"], list) and isinstance(data["alignment"], list)
    else:
        assert data["_about"] and all(isinstance(v, list) for k, v in data.items() if k != "_about")
    ids = _footprint_ids(regions) if name in ("height_overrides.json", "stadium_exclusions.json",
                                              "ground_fills.json") else None
    assert _foreign(name, data, regions, ids) == []


@pytest.mark.parametrize("name, found", [
    ("height_overrides.json", ["478499: no such footprint"]),
    ("stadium_exclusions.json", ["386385: no such footprint", "1262: no such footprint"]),
    ("structure_exclusions.json", ["manayunk_canal_rubble: area roxborough",
                                   "manayunk_canal_rubble: [-75.23824, 40.03373] is not on this map"]),
    ("part_caps.json", ["walt_whitman_pa_cranes: area south_lidar",
                        "walt_whitman_pa_cranes: [-75.13335, 39.90505] is not on this map"]),
    ("qa_exceptions.json", ["needle 310603-9: area downtown_lidar", "needle 310603-9: area south_lidar",
                            "needle 310603-9: [-75.156289, 39.948598] is not on this map"]),
    ("invented_water_holds.json", ["area south_lidar", "area north_lidar"]),
])
def test_pixel_phillys_entries_are_recognised_as_another_maps(name, found):
    # What the lists in config/ held until they were emptied: every one of
    # them is caught, so the test above would fail if they came back
    data = json.loads((FIXTURES / name).read_text())
    media_ids = {"291770230", "662330760", "469933234"}  # nine-digit ids, as Media's footprint file has them
    assert _foreign(name, data, _regions(), media_ids)[:len(found)] == found


def test_the_fixtures_are_what_config_held():
    # 1 override, 10 non-stadiums, 2 structures, 1 part cap, 4 needles, 53 hold boxes in 11 areas
    count = {name: len(json.loads((FIXTURES / name).read_text())["entries"]) for name in ENTRY_LISTS}
    assert count == {"height_overrides.json": 1, "stadium_exclusions.json": 10, "structure_exclusions.json": 2,
                     "part_caps.json": 1}
    assert len(json.loads((FIXTURES / "qa_exceptions.json").read_text())["needles"]) == 4
    holds = json.loads((FIXTURES / "invented_water_holds.json").read_text())
    assert len(holds) - 1 == 11 and sum(len(v) for k, v in holds.items() if k != "_about") == 53
    # the names of the people who approved them stayed behind
    for path in FIXTURES.glob("*.json"):
        assert "approved_by" not in path.read_text()


# ---------------------------------------------------------------- the mechanism, on real entries


def test_a_loaded_height_override_fixes_the_footprint_it_names():
    overrides = reviewed.load(FIXTURES / "height_overrides.json")
    assert list(overrides) == ["478499"] and overrides["478499"]["mode"] == "neighbor"
    bs = _scrapyard()
    qa = reviewed.apply_height_overrides(bs, overrides, default_m=10.0)
    assert bs[0]["h"] == pytest.approx(8.5) and qa[0]["id"] == 478499
    # the list in config/ names nothing, so nothing changes
    bs, before = _scrapyard(), json.dumps(_scrapyard())
    assert reviewed.apply_height_overrides(bs, reviewed.load(reviewed.HEIGHT_OVERRIDES), default_m=10.0) == []
    assert json.dumps(bs) == before


def test_loaded_stadium_exclusions_name_footprints_by_id():
    excluded = reviewed.load(FIXTURES / "stadium_exclusions.json")
    assert reviewed.stadium_excluded(386385, excluded) and reviewed.stadium_excluded("1262", excluded)
    assert not reviewed.stadium_excluded(291770230, excluded)
    assert not reviewed.stadium_excluded(386385, reviewed.load(reviewed.STADIUM_EXCLUSIONS))  # config/: none


def test_loaded_structure_exclusions_and_part_caps_work_by_place():
    # metres east and north of the first entry's point
    to_local = lambda lon, lat: ((lon + 75.23824) * 85000.0, (lat - 40.03373) * 111000.0)  # noqa: E731
    structures = [{"region": 0, "h": 21.0, "polys": [_sq(-50, -50, 100)]},   # the rubble field: the point is inside
                  {"region": 1, "h": 5.0, "polys": [_sq(500, 500, 20)]}]
    exclusions = reviewed.load(FIXTURES / "structure_exclusions.json")
    kept, dropped = reviewed.drop_excluded_structures(structures, exclusions, to_local)
    assert [p["region"] for p in kept] == [1] and dropped == ["manayunk_canal_rubble"]
    assert reviewed.drop_excluded_structures(structures, reviewed.load(reviewed.STRUCTURE_EXCLUSIONS), to_local) == (
        structures, [])
    # The scene build keeps the caps of its own area (scripts/05_build_scene.py); this one is south_lidar's
    caps = {k: e for k, e in reviewed.load(FIXTURES / "part_caps.json").items() if e.get("area") == "south_lidar"}
    assert list(caps) == ["walt_whitman_pa_cranes"] and caps["walt_whitman_pa_cranes"]["max_m"] == 13.0
    at_crane = lambda lon, lat: ((lon + 75.13335) * 85000.0, (lat - 39.90505) * 111000.0)  # noqa: E731
    parts = [{"id": "14875-60", "h": 45.0, "polys": [_sq(0, 0, 5)]},     # a crane shaped into the roof
             {"id": "14875-1", "h": 10.9, "polys": [_sq(5, 5, 20)]},     # the warehouse roof, under the cap
             {"id": "14875-61", "h": 46.0, "polys": [_sq(100, 0, 5)]}]   # tall, but 100 m from the point
    kept, hit = reviewed.drop_capped_parts(parts, caps, at_crane)
    assert [p["id"] for p in kept] == ["14875-1", "14875-61"] and hit == {"walt_whitman_pa_cranes": ["14875-60"]}
    assert reviewed.drop_capped_parts(parts, reviewed.load(reviewed.PART_CAPS), at_crane) == (parts, {})


def test_qa_exceptions_cover_a_needle_by_id_in_its_area_or_by_place_anywhere():
    exceptions = json.loads((FIXTURES / "qa_exceptions.json").read_text())
    walnut = {"id": "310603-9", "h_m": 51.29}
    assert region_runner.needle_reviewed(walnut, "downtown_lidar", None, exceptions)["address"] == "905-11 WALNUT ST"
    # another area renumbers its parts: the same needle is known by where it stands and how tall it is
    assert region_runner.needle_reviewed({"id": "88-2", "h_m": 50.4}, "centercity", (-75.156290, 39.948600), exceptions)
    far = (-75.1570, 39.9486)  # 60 m west
    assert region_runner.needle_reviewed({"id": "88-2", "h_m": 50.4}, "centercity", far, exceptions) is None
    assert region_runner.needle_reviewed(walnut, "media_borough", None, exceptions) is None  # the id alone, elsewhere
    # config/: nothing is reviewed for Media yet, so every needle stops the run
    current = json.loads((CONFIG / "qa_exceptions.json").read_text())
    assert region_runner.needle_reviewed(walnut, "downtown_lidar", (-75.156289, 39.948598), current) is None


def test_invented_water_holds_are_read_per_area(tmp_path, monkeypatch):
    from pixelmedia import invented_water as iw

    spec = importlib.util.spec_from_file_location("repaint_holds", REPO_ROOT / "scripts" / "10_repaint_water.py")
    repaint = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(repaint)
    # config/: no area has a hold
    assert repaint.load_holds({"name": "media_borough"}) == [] and repaint.load_holds({"name": "south_lidar"}) == []
    # a list with entries, read through the same function
    (tmp_path / "config").mkdir()
    shutil.copy(FIXTURES / "invented_water_holds.json", tmp_path / "config" / "invented_water_holds.json")
    monkeypatch.setattr(repaint, "REPO_ROOT", tmp_path)
    holds = repaint.load_holds({"name": "south_lidar"})
    assert len(holds) == 3 and holds[0]["bbox"] == [20600, 22500, 22900, 23950]
    assert repaint.load_holds({"name": "media_borough"}) == []
    # a blob centred in a hold box is left as drawn; one outside is not
    blobs = [{"bbox": [100, 100, 140, 140], "exempt": None}, {"bbox": [5000, 100, 5040, 140], "exempt": None}]
    held, free = iw.apply_holds(blobs, 21000, 23000, holds)
    assert held["exempt"].startswith("held: lower South Philly basins") and free["exempt"] is None


def test_structure_exclusion_drops_the_region_at_a_reviewed_point():
    # LiDAR structures have no stable ids (renumbered per build and area), so
    # a reviewed exclusion is a point: the region containing it is dropped
    # (roxborough s858: a 2022 object on a lot that is rubble in the 2024 aerial)
    parts = [{"region": 0, "h": 21.0, "polys": [_sq(0, 0, 100)]},
             {"region": 0, "h": 15.0, "polys": [_sq(100, 0, 50)]},
             {"region": 1, "h": 5.0, "polys": [_sq(500, 500, 20)]}]
    ex = {"rubble": {"id": "rubble", "lonlat": [0.0, 0.0]}}
    to_local = lambda lon, lat: (60.0, 40.0)  # noqa: E731  the point lands inside region 0's first part
    kept, dropped = reviewed.drop_excluded_structures(parts, ex, to_local)
    assert [p["region"] for p in kept] == [1] and dropped == ["rubble"]
    far = lambda lon, lat: (300.0, 300.0)  # noqa: E731
    kept, dropped = reviewed.drop_excluded_structures(parts, ex, far)
    assert len(kept) == 3 and dropped == []
    assert reviewed.drop_excluded_structures(parts, {}, far) == (parts, [])


# Reviewed part caps (config/part_caps.json, Nov. 9): LiDAR-shaped parts of
# any footprint within radius_m of a reviewed point and taller than max_m are
# dropped; the footprint's other parts stay. First entry: the Packer Ave
# warehouse beside the Walt Whitman Bridge's PA tower, where the 2022 LiDAR
# caught two container cranes (35-57 m) and shaped them into the roof.
def test_part_caps_drop_tall_parts_near_the_point_and_keep_the_rest():
    to_local = lambda lon, lat: (lon, lat)  # points given in local m here
    caps = {"crane": {"id": "crane", "lonlat": [0.0, 0.0], "radius_m": 30.0, "max_m": 25.0}}
    parts = [
        {"id": "14875-60", "h": 45.0, "polys": [_sq(0, 0, 5)]},     # crane in the roof: dropped
        {"id": "14875-1", "h": 12.0, "polys": [_sq(5, 5, 20)]},     # the warehouse roof: kept
        {"id": "14875-61", "h": 46.0, "polys": [_sq(100, 0, 5)]},   # tall but far from the point: kept
        {"id": 900, "h": 40.0, "polys": [_sq(2, 2, 5)]},            # single-height footprint: kept
        {"id": "s12-0", "h": 50.0, "polys": [_sq(1, 1, 5)]},        # structure (other list): kept
    ]
    kept, hit = reviewed.drop_capped_parts(parts, caps, to_local)
    assert [p["id"] for p in kept] == ["14875-1", "14875-61", 900, "s12-0"]
    assert hit == {"crane": ["14875-60"]}


def test_part_caps_change_nothing_without_entries():
    parts = [{"id": "1-0", "h": 80.0, "polys": [_sq(0, 0, 5)]}]
    assert reviewed.drop_capped_parts(parts, {}, lambda lon, lat: (lon, lat)) == (parts, {})


# ---------------------------------------------------------------- reviewed places
#
# Three lists for single places no rule gets right: a round tank or a spire
# (roof_shapes), the roof picture of a building that is gone (ground_fills), a
# building wrongly taken for newer or older than the photo (photo_overrides).
# The entries below are examples of each kind, at places on Media's map.

DOC = {"area": "media_borough", "reason": "what the photo shows", "source": "the 2021 photo and the 2024 LiDAR",
       "reviewed": "2026-11-24"}
TANK = {"id": "a_water_tank", **DOC, "lonlat": [-75.3853, 39.9246], "kind": "round", "diameter_m": 20.3}
SPIRE = {"id": "a_steeple", **DOC, "lonlat": [-75.38884, 39.916488], "kind": "spire", "radius_m": 3.0, "levels": 4}
FILL_FOOTPRINT = {"id": "a_house_that_is_gone", **DOC, "lonlat": [-75.390075, 39.924642], "buffer_m": 1.5,
                  "footprint": 291770230}
FILL_POLYGON = {"id": "an_old_roof", **DOC, "lonlat": [-75.3902, 39.9247], "buffer_m": 0,
                "polygon": [[-75.3903, 39.9246], [-75.3901, 39.9246], [-75.3901, 39.9248], [-75.3903, 39.9248]]}
OLD_GARAGE = {"id": "an_old_garage", **DOC, "lonlat": [-75.389, 39.92], "new_since_photo": False}
NEW_WING = {"id": "a_new_wing", **DOC, "lonlat": [-75.388, 39.921], "new_since_photo": True}
EXAMPLES = {"roof_shapes": [TANK, SPIRE], "ground_fills": [FILL_FOOTPRINT, FILL_POLYGON],
            "photo_overrides": [OLD_GARAGE, NEW_WING]}


def _local(lon, lat):
    """Metres east and north of (-75.39, 39.92), near enough for a test."""
    return ((lon + 75.39) * 85000.0, (lat - 39.92) * 111000.0)


@pytest.mark.parametrize("kind", sorted(EXAMPLES))
def test_the_example_entries_are_complete(kind):
    for entry in EXAMPLES[kind]:
        assert reviewed.entry_problems(kind, entry) == []
    with pytest.raises(ValueError, match="unknown reviewed list"):
        reviewed.entry_problems("roof_forms", TANK)


@pytest.mark.parametrize("kind, entry, said", [
    # what was checked, where and when: the same for every list
    ("roof_shapes", {**TANK, "reason": ""}, "reason"),
    ("ground_fills", {k: v for k, v in FILL_POLYGON.items() if k != "source"}, "source"),
    ("photo_overrides", {**NEW_WING, "reviewed": None}, "reviewed"),
    ("photo_overrides", {**NEW_WING, "id": ""}, "id"),
    ("roof_shapes", {k: v for k, v in TANK.items() if k != "area"}, "area"),
    ("roof_shapes", {**TANK, "lonlat": [-75.3853]}, "lonlat"),
    ("roof_shapes", {**TANK, "lonlat": ["-75.3853", "39.9246"]}, "lonlat"),
    # the shape a roof shape needs
    ("roof_shapes", {**TANK, "kind": "dome"}, "kind"),
    ("roof_shapes", {k: v for k, v in TANK.items() if k != "diameter_m"}, "diameter_m"),
    ("roof_shapes", {**TANK, "diameter_m": 0}, "diameter_m"),
    ("roof_shapes", {**TANK, "diameter_m": "20"}, "diameter_m"),
    ("roof_shapes", {k: v for k, v in SPIRE.items() if k != "radius_m"}, "radius_m"),
    ("roof_shapes", {**SPIRE, "radius_m": -3}, "radius_m"),
    ("roof_shapes", {k: v for k, v in SPIRE.items() if k != "levels"}, "levels"),
    ("roof_shapes", {**SPIRE, "levels": 2.5}, "levels"),
    ("roof_shapes", {**SPIRE, "levels": 0}, "levels"),
    ("roof_shapes", {**SPIRE, "levels": True}, "levels"),
    # a ground fill names one footprint or draws one polygon
    ("ground_fills", {k: v for k, v in FILL_POLYGON.items() if k != "buffer_m"}, "buffer_m"),
    ("ground_fills", {**FILL_POLYGON, "buffer_m": -1}, "buffer_m"),
    ("ground_fills", {**FILL_POLYGON, "footprint": 291770230}, "either"),
    ("ground_fills", {k: v for k, v in FILL_FOOTPRINT.items() if k != "footprint"}, "either"),
    ("ground_fills", {**FILL_POLYGON, "polygon": FILL_POLYGON["polygon"][:2]}, "polygon"),
    ("ground_fills", {**FILL_POLYGON, "polygon": [[1, 2, 3]] * 4}, "polygon"),
    ("ground_fills", {**FILL_FOOTPRINT, "footprint": ""}, "footprint"),
    # new or not: nothing else
    ("photo_overrides", {k: v for k, v in NEW_WING.items() if k != "new_since_photo"}, "new_since_photo"),
    ("photo_overrides", {**NEW_WING, "new_since_photo": "yes"}, "new_since_photo"),
    ("photo_overrides", {**NEW_WING, "new_since_photo": 1}, "new_since_photo"),
    # the paperwork says something: a blank is not a reason, false is not a date (R-infra-03)
    ("roof_shapes", {**TANK, "reason": " "}, "reason"),
    ("roof_shapes", {**TANK, "source": 5}, "source"),
    ("roof_shapes", {**TANK, "reviewed": False}, "reviewed"),
    ("roof_shapes", {**TANK, "reviewed": True}, "reviewed"),
    ("roof_shapes", {**TANK, "reviewed": "yes"}, "reviewed"),
    ("roof_shapes", {**TANK, "reviewed": "24.11.2026"}, "reviewed"),
    ("roof_shapes", {**TANK, "reviewed": "2026-13-01"}, "reviewed"),
    ("roof_shapes", {**TANK, "reviewed": 20261124}, "reviewed"),
    ("roof_shapes", {**TANK, "area": ["media_borough"]}, "area"),
    ("roof_shapes", {**TANK, "id": ["a", "b"]}, "id"),
    # a place is a longitude and a latitude, not metres and not degrees past the pole
    ("roof_shapes", {**TANK, "lonlat": [306.1, 426.9]}, "lonlat"),
    ("roof_shapes", {**TANK, "lonlat": [200, 39.9]}, "lonlat"),
    ("roof_shapes", {**TANK, "lonlat": [-75.39, 95]}, "lonlat"),
    # sizes have bounds: metres written as millimetres, a spire of thousands of prisms
    ("roof_shapes", {**TANK, "diameter_m": 20000}, "diameter_m"),
    ("roof_shapes", {**TANK, "diameter_m": 150.5}, "diameter_m"),
    ("roof_shapes", {**SPIRE, "radius_m": 400}, "radius_m"),
    ("roof_shapes", {**SPIRE, "levels": 5000}, "levels"),
    ("ground_fills", {**FILL_POLYGON, "buffer_m": 5000}, "buffer_m"),
])
def test_an_incomplete_entry_is_named_with_what_it_lacks(kind, entry, said):
    problems = reviewed.entry_problems(kind, entry)
    assert len(problems) == 1 and said in problems[0], problems


def test_the_largest_sizes_an_entry_may_ask_for():
    assert (reviewed.MAX_DIAMETER_M, reviewed.MAX_SPIRE_RADIUS_M, reviewed.MAX_SPIRE_LEVELS,
            reviewed.MAX_BUFFER_M) == (150.0, 20.0, 20, 20.0)
    largest = [("roof_shapes", {**TANK, "diameter_m": 150.0}), ("roof_shapes", {**SPIRE, "radius_m": 20, "levels": 20}),
               ("ground_fills", {**FILL_POLYGON, "buffer_m": 20})]
    assert [reviewed.entry_problems(kind, entry) for kind, entry in largest] == [[], [], []]
    assert reviewed.entry_problems("roof_shapes", {**SPIRE, "levels": 21}) != []
    assert reviewed.entry_problems("roof_shapes", {**SPIRE, "radius_m": 20.5}) != []
    assert reviewed.entry_problems("ground_fills", {**FILL_POLYGON, "buffer_m": 20.5}) != []


needs_boundary = pytest.mark.skipif(not CITY_LIMITS.exists(), reason="the borough boundary is not on this machine "
                                    "(04l): the ground of Media's frames cannot be drawn")
# The same kinds of entry at a place of another area of this repository (config/oldcity.json): Independence Hall
ELSEWHERE = {"area": "oldcity", "lonlat": [-75.1500, 39.9489]}


@needs_boundary
@pytest.mark.parametrize("kind", sorted(EXAMPLES))
def test_loaders_return_the_entries_of_one_area(tmp_path, kind):
    load = getattr(reviewed, kind)
    assert load("media_borough", tmp_path / "missing.json") == []
    elsewhere = {**EXAMPLES[kind][0], "id": "next_door", **ELSEWHERE}
    path = tmp_path / f"{kind}.json"
    path.write_text(json.dumps({"about": "x", "entries": [EXAMPLES[kind][1], elsewhere, EXAMPLES[kind][0]]}))
    # the area's own entries, in the order of the file
    assert load("media_borough", path) == [EXAMPLES[kind][1], EXAMPLES[kind][0]]
    assert load("oldcity", path) == [elsewhere] and load("nowhere", path) == []
    # the config itself serves as well as its name
    assert load(load_config("media_borough"), path) == [EXAMPLES[kind][1], EXAMPLES[kind][0]]
    # an entry that cannot be applied stops the load, whatever area it is for, and is named
    broken = {k: v for k, v in elsewhere.items() if k != "reviewed"}
    path.write_text(json.dumps({"about": "x", "entries": [EXAMPLES[kind][0], broken]}))
    with pytest.raises(ValueError, match=rf"{kind}\.json.*next_door.*reviewed"):
        load("media_borough", path)
    # two entries under one name cannot be told apart in a QA record
    path.write_text(json.dumps({"about": "x", "entries": [EXAMPLES[kind][0], EXAMPLES[kind][0]]}))
    with pytest.raises(ValueError, match="twice"):
        load("media_borough", path)
    # the file must be a list of entries
    path.write_text(json.dumps({"about": "x", "entry": []}))
    with pytest.raises(ValueError, match="entries"):
        load("media_borough", path)


@needs_boundary
@pytest.mark.parametrize("area", ["media_boro", "Media_Borough", "upper_providence", "retired/oldcity", "roof_shapes",
                                  "../config/media_borough", ""])
def test_an_entry_for_an_area_that_is_no_config_stops_the_load(tmp_path, area):
    # A misspelt area used to be filtered out without a word: the list loaded, the entry did nothing
    # (R-infra-03). Whatever area is being loaded: the list belongs to one map
    path = tmp_path / "roof_shapes.json"
    path.write_text(json.dumps({"about": "x", "entries": [TANK, {**SPIRE, "area": area}]}))
    for loaded in ("media_borough", "oldcity", area):
        with pytest.raises(ValueError, match="roof_shapes.json.*a_steeple.*area"):
            reviewed.roof_shapes(loaded, path)


@needs_boundary
def test_a_config_that_is_no_file_may_have_entries_when_it_is_handed_over(tmp_path):
    # A build of an area that has no file under config/ (a test's area) hands its config over: entries that
    # name it are its own, and their places are judged on its frames
    cfg = {**load_config("media_borough"), "name": "media_copy"}
    path = tmp_path / "roof_shapes.json"
    path.write_text(json.dumps({"about": "x", "entries": [{**TANK, "area": "media_copy"}]}))
    assert reviewed.roof_shapes(cfg, path) == [{**TANK, "area": "media_copy"}]
    with pytest.raises(ValueError, match="area 'media_copy'"):
        reviewed.roof_shapes("media_copy", path)
    with pytest.raises(ValueError, match="area 'media_copy'"):
        reviewed.roof_shapes("media_borough", path)
    elsewhere = {**TANK, "area": "media_copy", "lonlat": [-75.15, 39.9489]}
    path.write_text(json.dumps({"about": "x", "entries": [elsewhere]}))
    with pytest.raises(ValueError, match="a_water_tank.*not on the ground"):
        reviewed.roof_shapes(cfg, path)


SWAPPED = [39.9246, -75.3853]       # latitude first: a pair of numbers like any other, 14,960 km away
NO_MINUS = [75.3853, 39.9246]       # the longitude without its sign
PHILADELPHIA = [-75.1635, 39.9526]  # another map's place
JUST_OFF = [-75.3700, 39.9200]      # 350 m east of the last frame's ground, inside no frame
ON_ONE_LINE = [[-75.3903, 39.9247], [-75.3902, 39.9247], [-75.3901, 39.9247]]
BOW_TIE = [[-75.3903, 39.9246], [-75.3901, 39.9248], [-75.3901, 39.9246], [-75.3903, 39.9248]]
# a ring on the map, 530 m from the entry it is put into
FAR_RING = [[-75.3953, 39.9216], [-75.3951, 39.9216], [-75.3951, 39.9218], [-75.3953, 39.9218]]


@needs_boundary
@pytest.mark.parametrize("kind, entry, said", [
    ("roof_shapes", {**TANK, "lonlat": SWAPPED}, "not on the ground"),
    ("roof_shapes", {**SPIRE, "lonlat": NO_MINUS}, "not on the ground"),
    ("photo_overrides", {**OLD_GARAGE, "lonlat": PHILADELPHIA}, "not on the ground"),
    ("photo_overrides", {**NEW_WING, "lonlat": JUST_OFF}, "not on the ground"),
    ("ground_fills", {**FILL_FOOTPRINT, "lonlat": PHILADELPHIA}, "not on the ground"),
    ("ground_fills", {**FILL_POLYGON, "polygon": [PHILADELPHIA, *FILL_POLYGON["polygon"][1:]]}, "polygon point"),
    ("ground_fills", {**FILL_POLYGON, "polygon": [pt[::-1] for pt in FILL_POLYGON["polygon"]]}, "polygon point"),
    ("ground_fills", {**FILL_POLYGON, "polygon": ON_ONE_LINE}, "nothing to fill"),
    ("ground_fills", {**FILL_POLYGON, "polygon": BOW_TIE}, "crosses itself"),
    ("ground_fills", {**FILL_POLYGON, "polygon": FAR_RING}, "from the entry's lonlat"),
])
def test_a_place_that_is_not_on_the_areas_ground_stops_the_load(tmp_path, kind, entry, said):
    # Each of these loaded, and did nothing or the wrong thing: a roof shape 14,960 km away, a fill of 0 m2,
    # a crossed polygon filled by half (R-infra-03)
    path = tmp_path / f"{kind}.json"
    entry = {**entry, "id": "the_wrong_one"}
    path.write_text(json.dumps({"about": "x", "entries": [*EXAMPLES[kind], entry]}))
    with pytest.raises(ValueError) as stop:
        getattr(reviewed, kind)("media_borough", path)
    assert f"{kind}.json" in str(stop.value) and "'the_wrong_one'" in str(stop.value) and said in str(stop.value)
    # the examples themselves load, and a place is judged when its own area is loaded, not before
    path.write_text(json.dumps({"about": "x", "entries": EXAMPLES[kind]}))
    assert getattr(reviewed, kind)("media_borough", path) == EXAMPLES[kind]
    path.write_text(json.dumps({"about": "x", "entries": [*EXAMPLES[kind], entry]}))
    assert getattr(reviewed, kind)("oldcity", path) == []


@needs_boundary
def test_place_problems_says_what_is_wrong_with_a_place():
    cfg = load_config("media_borough")
    for kind, entries in EXAMPLES.items():
        assert [reviewed.place_problems(kind, e, cfg) for e in entries] == [[], []]
    (said,) = reviewed.place_problems("roof_shapes", {**TANK, "lonlat": SWAPPED}, cfg)
    assert "[39.9246, -75.3853]" in said and "media_borough" in said
    # a polygon with one point off the map is not measured further: one problem, the first point named
    (said,) = reviewed.place_problems("ground_fills", {**FILL_POLYGON, "polygon": [PHILADELPHIA, *BOW_TIE]}, cfg)
    assert "polygon point [-75.1635, 39.9526]" in said


def test_roof_shapes_become_the_options_the_roofs_take():
    # options["shapes"] of pixelmedia.roofs: the shape in local metres, without the paperwork
    shapes = reviewed.roof_shape_options([TANK, SPIRE], _local)
    e, n = _local(*TANK["lonlat"])
    assert shapes[0] == {"kind": "round", "e": pytest.approx(e), "n": pytest.approx(n), "diameter_m": 20.3}
    e, n = _local(*SPIRE["lonlat"])
    assert shapes[1] == {"kind": "spire", "e": pytest.approx(e), "n": pytest.approx(n), "radius_m": 3.0, "levels": 4}
    assert all(set(s) == ({"kind", "e", "n", "diameter_m"} if s["kind"] == "round"
                          else {"kind", "e", "n", "radius_m", "levels"}) for s in shapes)
    # a field the list does not know is handed on: the roofs module decides what it means
    taller = reviewed.roof_shape_options([{**SPIRE, "top_m": 31.8}], _local)
    assert taller[0]["top_m"] == 31.8
    # ... but never in the place of what is computed here: a note named n is not the northing (R-infra-03)
    noted = reviewed.roof_shape_options([{**TANK, "n": 3, "e": "east side"}, {**SPIRE, "kind": "spire", "n": 0}],
                                        _local)
    assert noted == reviewed.roof_shape_options([TANK, SPIRE], _local)
    assert reviewed.roof_shape_options([], _local) == []
    with pytest.raises(ValueError, match="kind"):
        reviewed.roof_shape_options([{**TANK, "kind": "dome"}], _local)


def test_ground_fills_become_shapes_in_local_metres():
    from shapely.geometry import Polygon, box

    house = box(-12.0, 510.0, 0.0, 520.0)  # the footprint named by the first entry, in local metres, around its lonlat
    by_footprint, by_polygon = reviewed.ground_fill_shapes([FILL_FOOTPRINT, FILL_POLYGON], _local,
                                                           {"291770230": house})
    # the footprint grown by buffer_m: the eaves and the lean of the roof's picture
    assert by_footprint.contains(house) and by_footprint.area == pytest.approx(house.buffer(1.5).area)
    ring = Polygon([_local(*pt) for pt in FILL_POLYGON["polygon"]])
    assert by_polygon.equals(ring) and by_polygon.area == pytest.approx(17.0 * 22.2, rel=1e-6)
    # a polygon grows too
    (grown,) = reviewed.ground_fill_shapes([{**FILL_POLYGON, "buffer_m": 2}], _local)
    assert grown.contains(ring) and grown.area > ring.area
    # a footprint the file does not have cannot be filled: say so instead of painting nothing
    with pytest.raises(ValueError, match="a_house_that_is_gone.*291770230"):
        reviewed.ground_fill_shapes([FILL_FOOTPRINT], _local, {"1": house})
    with pytest.raises(ValueError, match="a_house_that_is_gone.*291770230"):
        reviewed.ground_fill_shapes([FILL_FOOTPRINT], _local)
    assert reviewed.ground_fill_shapes([], _local) == []


def test_a_ground_fill_that_would_paint_nothing_or_the_wrong_place_is_refused():
    from shapely.geometry import box

    # a polygon on one line fills 0 m2; one that crosses itself was filled by half (R-infra-03)
    with pytest.raises(ValueError, match="an_old_roof.*nothing to fill"):
        reviewed.ground_fill_shapes([{**FILL_POLYGON, "polygon": ON_ONE_LINE}], _local)
    with pytest.raises(ValueError, match="an_old_roof.*crosses itself"):
        reviewed.ground_fill_shapes([{**FILL_POLYGON, "polygon": BOW_TIE}], _local)
    # a sliver under a square metre is nothing either (MIN_FILL_M2)
    sliver = [[-75.3903, 39.9247], [-75.3901, 39.9247], [-75.3902, 39.92470005]]
    with pytest.raises(ValueError, match="nothing to fill"):
        reviewed.ground_fill_shapes([{**FILL_POLYGON, "polygon": sliver}], _local)
    # the shape belongs to the entry's place: a polygon, or a footprint, far from the entry's lonlat is another
    # building's (a wrong objectid that happens to exist; SHAPE_NEAR_M)
    with pytest.raises(ValueError, match="an_old_roof.*526 m from the entry's lonlat"):
        reviewed.ground_fill_shapes([{**FILL_POLYGON, "polygon": FAR_RING}], _local)
    with pytest.raises(ValueError, match="a_house_that_is_gone.*footprint 291770230.*from the entry's lonlat"):
        reviewed.ground_fill_shapes([FILL_FOOTPRINT], _local, {"291770230": box(100.0, 510.0, 112.0, 520.0)})
    near = box(10.0, 510.0, 22.0, 520.0)  # 16 m from the lonlat: the neighbour's lot line, still this entry's
    assert reviewed.ground_fill_shapes([{**FILL_FOOTPRINT, "buffer_m": 0}], _local, {"291770230": near}) == [near]
    assert (reviewed.MIN_FILL_M2, reviewed.SHAPE_NEAR_M) == (1.0, 25.0)


def test_photo_overrides_become_points_with_a_verdict():
    points = reviewed.photo_override_points([OLD_GARAGE, NEW_WING], _local)
    assert points == [{"id": "an_old_garage", "e": pytest.approx(85.0), "n": pytest.approx(0.0),
                       "new_since_photo": False},
                      {"id": "a_new_wing", "e": pytest.approx(170.0), "n": pytest.approx(111.0),
                       "new_since_photo": True}]
    assert all(type(p["new_since_photo"]) is bool for p in points)
    with pytest.raises(ValueError, match="new_since_photo"):
        reviewed.photo_override_points([{**NEW_WING, "new_since_photo": "yes"}], _local)


@pytest.mark.parametrize("name, entry, found", [
    ("roof_shapes.json", {**TANK, "area": "south_lidar"}, ["a_water_tank: area south_lidar"]),
    ("roof_shapes.json", {**SPIRE, "lonlat": [-75.1636, 39.9523]},
     ["a_steeple: [-75.1636, 39.9523] is not on this map"]),
    # latitude first is a pair of numbers like any other: only the map can tell
    ("roof_shapes.json", {**TANK, "lonlat": [39.9246, -75.3853]},
     ["a_water_tank: [39.9246, -75.3853] is not on this map"]),
    ("ground_fills.json", FILL_FOOTPRINT, ["a_house_that_is_gone: no such footprint 291770230"]),
    ("ground_fills.json", {**FILL_POLYGON, "polygon": [[-75.16, 39.95], *FILL_POLYGON["polygon"][1:]]},
     ["an_old_roof: polygon point [-75.16, 39.95] is not on this map"]),
    ("photo_overrides.json", {**NEW_WING, "area": "roxborough", "lonlat": [-75.23824, 40.03373]},
     ["a_new_wing: area roxborough", "a_new_wing: [-75.23824, 40.03373] is not on this map"]),
])
def test_a_place_of_another_map_is_recognised(name, entry, found):
    # the check that guards config/ would catch an entry copied from another map
    media_ids = {"662330760", "469933234"}  # footprints of this map; 291770230 is not among them here
    assert _foreign(name, {"about": "x", "entries": [entry]}, _regions(), media_ids) == found
    assert _foreign(name, {"about": "x", "entries": EXAMPLES[name.removesuffix(".json")]}, _regions(),
                    media_ids | {"291770230"}) == []
