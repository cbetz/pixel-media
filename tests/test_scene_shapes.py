"""The buildings' side of the fix round as scripts/05_build_scene.py and scripts/18_qa_scan.py wire it (the
second half of Nov. 25): the reviewed roof shapes handed to the roofs through their key, the photo overrides
(the new-since-photo flag set by a reviewed place), the structure exclusion and the part caps on the roofs
path, one facade call per building, a spire's kind in the scene, a roof that wears the photo unless its
building is newer than the photo, what the roofs decided counted in the QA and in the scan, and the keys and
lists of Media's own config.

Each test starts from one wiring: what the roofs are handed, that a key changes when its input changes and
only then, that an entry does what its author meant or stops the build, and that an area without an entry or
a new key is built as it always was. The whole builds run on the stand-ins of tests/test_scene_glue.py (the
fixture `site`); the single functions on the script as tests/test_scene.py loads it.
"""

import json

import pytest
from shapely.geometry import Polygon

from pixelmedia.projection import CITY_LIMITS, REPO_ROOT, local_frame
from test_qa_scan import COMPOSITE, _run_scan, rect
from test_scene import GRID_CFG, _photo, _state, _the_package_as_it_is_now, build_scene  # noqa: F401
from test_scene import _grid as _unit_grid
from test_scene_glue import ALL_STEPS, CFG, HOUSE, IDS, NEW, SHED, SPIRE, _grid, _keys, _outputs, _roofs_result, site  # noqa: F401

AFTER_ROOFS = ["trees", "read", "true_ortho", "shadows", "tone", "lawns"]  # what follows the buildings
needs_boundary = pytest.mark.skipif(not CITY_LIMITS.exists(), reason="the borough boundary is not on this machine (04l)")


def _lonlat(c, r):
    """[lon, lat] of the photo pixel (c, r) of the glue tests' area."""
    e, n = _grid().px_to_local(c, r)
    lon, lat = local_frame(CFG).to_wgs84(float(e), float(n))
    return [float(lon), float(lat)]


def _place(name, c, r, **more):
    """A reviewed place of the glue tests' area at the photo pixel (c, r), with its paperwork."""
    return {"id": name, "area": "t_glue", "lonlat": _lonlat(c, r), "reason": "what the rules leave wrong there",
            "source": "the photo and the LiDAR, looked at for this test", "reviewed": "2026-11-25", **more}


def _give(site, kind, entries):
    """Put entries into one of the reviewed lists the build reads (by the list's file name without .json)."""
    (site.lists / f"{kind}.json").write_text(json.dumps({"about": "test", "entries": entries}))


# ---------------------------------------------------------------- reviewed roof shapes (C3, C9, E12, E14)


def test_the_reviewed_roof_shapes_reach_the_roofs_and_are_part_of_their_key(site):
    plain, _ = site.build()
    assert site.seen["roofs_shapes"] is None and "roofs_shapes" not in plain
    del site.calls[:]
    # a steeple on the house's block: the list is read with the config, the entry becomes a shape in local metres
    # with its entry's name, and the roofs are shaped again with it (and everything after them)
    steeple = _place("steeple", 290, 190, kind="spire", radius_m=4.5, levels=3)
    _give(site, "roof_shapes", [steeple])
    qa, scene = site.build()
    assert site.calls == ALL_STEPS
    e, n = (float(v) for v in local_frame(CFG).to_local(*steeple["lonlat"]))
    assert site.seen["roofs_shapes"] == [{"kind": "spire", "e": e, "n": n, "radius_m": 4.5, "levels": 3, "name": "steeple"}]
    assert _keys(qa)["roofs"] != _keys(plain)["roofs"]
    # the QA says what became of each shape: applied, on which building, and the roofs' own measures of it
    assert qa["roofs_shapes"] == [{"name": "steeple", "kind": "spire", "e": e, "n": n, "radius_m": 4.5, "levels": 3,
                                   "applied": True, "building": str(HOUSE), "foot_m": 9.0, "peak_m": 14.0,
                                   "tower_m": None, "peak_off_m": 0.25}]
    assert qa["roofs_parts_by_kind"]["spire"] == 1 and qa["roofs_flags"]["shape"] == 1
    assert [b["id"] for b in scene["buildings"]] == [*IDS[:5], f"{HOUSE}-5", *IDS[5:]]
    # the same list again: nothing is computed
    del site.calls[:]
    again, _ = site.build()
    assert site.calls == [] and _keys(again) == _keys(qa)
    # the entry's paperwork is not handed to the roofs: another reason, another source, another date change no key
    _give(site, "roof_shapes", [{**steeple, "reason": "seen again", "source": "another look", "reviewed": "2026-11-26"}])
    worded, _ = site.build()
    assert site.calls == [] and _keys(worded) == _keys(qa)
    # an entry for another area of this map is none of this area's
    elsewhere = {**steeple, "id": "a tank elsewhere", "area": "media_borough", "lonlat": [-75.3853194, 39.9246447],
                 "kind": "round", "diameter_m": 20.3}
    for key in ("radius_m", "levels"):
        del elsewhere[key]
    _give(site, "roof_shapes", [steeple, elsewhere])
    site.build()
    assert site.calls == [] and len(site.seen["roofs_shapes"]) == 1
    # a changed measure of the entry is another shape: the roofs are shaped again
    _give(site, "roof_shapes", [{**steeple, "radius_m": 5.0}])
    wider, _ = site.build()
    assert site.calls == ALL_STEPS and site.seen["roofs_shapes"][0]["radius_m"] == 5.0
    assert _keys(wider)["roofs"] not in (_keys(qa)["roofs"], _keys(plain)["roofs"])
    # ... and so is another name: the roofs quote it when a shape cannot be applied
    _give(site, "roof_shapes", [{**steeple, "radius_m": 5.0, "id": "the steeple"}])
    named, _ = site.build()
    assert _keys(named)["roofs"] != _keys(wider)["roofs"] and named["roofs_shapes"][0]["name"] == "the steeple"
    # without the entry the question is the first build's again
    _give(site, "roof_shapes", [])
    back, _ = site.build()
    assert _keys(back) == _keys(plain) and site.seen["roofs_shapes"] is None and "roofs_shapes" not in back


def test_a_reviewed_round_plan_is_reported_with_how_much_of_it_stands(site):
    # the round plan of a tank on the shed the LiDAR found: applied to that building, named as the scene names it
    _give(site, "roof_shapes", [_place("tank", 400, 350, kind="round", diameter_m=12.0)])
    qa, _ = site.build()
    (shape,) = qa["roofs_shapes"]
    assert shape["name"] == "tank" and shape["applied"] is True and shape["building"] == f"s{SHED}"
    assert shape["standing"] == 0.98 and shape["plans_joined"] == [SHED] and shape["diameter_m"] == 12.0


def test_a_reviewed_shape_the_roofs_do_not_apply_stops_the_build(site):
    # E14: an entry that loads and does nothing is the thing the reviewed lists must not do. A spire whose point
    # lies on no plan is reported by the roofs as not applied, and nothing more: the build stops and names it
    site.build()
    before = _outputs(site)
    _give(site, "roof_shapes", [_place("steeple", 290, 190, kind="spire", radius_m=4.5, levels=3),
                                _place("steeple on the lawn", 480, 480, kind="spire", radius_m=4.5, levels=3)])
    with pytest.raises(ValueError, match="roof_shapes.json.*'steeple on the lawn'.*not applied"):
        site.build()
    assert _outputs(site) == before
    # the roofs module's own refusal (a round plan that is off) reaches the caller as it is, with the entry's name
    from pixelmedia import roofs

    def refuse(cfg, *, shapes=None):
        raise ValueError(f"the reviewed round plan {shapes[0]['name']!r} at (1.0, 2.0), 20 m across: 0.61 of the "
                         "circle stands as high as half its top, 0.9 is needed: its place or its diameter is off")

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(roofs, "for_area", refuse)
        _give(site, "roof_shapes", [_place("tank beside its tank", 400, 350, kind="round", diameter_m=20.0)])
        with pytest.raises(ValueError, match="'tank beside its tank'.*0.61 of the circle"):
            site.build()
    assert _outputs(site) == before
    # a list the loader refuses stops the build as well (a place the map does not draw)
    _give(site, "roof_shapes", [{**_place("far away", 290, 190, kind="spire", radius_m=4.5, levels=3),
                                 "lonlat": [-75.0, 40.5]}])
    with pytest.raises(ValueError, match="far away.*not on the ground"):
        site.build()
    assert _outputs(site) == before


def test_a_reviewed_spire_is_in_the_scene_with_its_kind(site):
    from pixelmedia import qa_scan

    cfg = {**CFG, "facades": "attributes"}
    _give(site, "roof_shapes", [_place("steeple", 290, 190, kind="spire", radius_m=4.5, levels=3)])
    qa, scene = site.build(cfg)
    parts = {b["id"]: b for b in scene["buildings"]}
    spire = parts[f"{HOUSE}-5"]
    # the prism says what it is, stands on its building's id, and has plain walls in the building's color
    assert spire["kind"] == "spire" and spire["z0"] == 9.0 and spire["h"] == 14.0
    assert spire["facade"]["s"] == 0 and spire["facade"]["b"] == 0 and spire["facade"]["w"] == [150, 60, 50]
    assert [b["id"] for b in scene["buildings"] if "kind" in b] == [f"{HOUSE}-5"]
    assert site.seen["building_fields"][0] == ["body", "roof", "roof", "gable", "block", "spire"]
    # the true-ortho step's ceiling for the house is the spire's top: its picture is not cut off at the roof
    assert site.seen["heights"] == ([6.0, 3.0, 8.0], [14.0, 3.5, 8.0])
    # the needle scan reads the kind from the scene
    hits = qa_scan.find_needles(scene["buildings"], min_h_m=10, min_jump_m=4, max_m2=40, min_ratio=1)
    assert [h["id"] for h in hits] == [f"{HOUSE}-5"]


# ---------------------------------------------------------------- photo overrides (C9, E14)


def _toned(bs, rgb, t, rise):
    """The flat roof colour of a building newer than the photo at the eaves (t = -1) or the ridge (t = +1) of a
    roof built of tiers that rises `rise` metres from its eaves to its ridge (roof_parts: the swing of the tones
    follows the roof's rise)."""
    share = bs.ROOF_TONE_SHARE * min(1.0, rise / bs.ROOF_TONE_FULL_RISE_M)
    return [int(v * (1.0 + share * t) + 0.5) for v in rgb]


def test_a_photo_override_flips_the_flag_of_the_building_at_its_place_and_of_no_other(site):
    from pixelmedia import roofs

    bs = site.bs
    plain, first = site.build()
    assert site.seen["true_ortho"][1] == [False, False, True] and plain["roofs_new_since_photo"] == 1
    del site.calls[:]
    # the shed the LiDAR found, which the rule takes for old: a reviewed look says it is newer than the photo
    _give(site, "photo_overrides", [_place("shed", 400, 350, new_since_photo=True)])
    qa, scene = site.build()
    # the roofs are the cached ones; everything that reads the buildings or the flag runs again
    assert site.calls == AFTER_ROOFS
    assert site.seen["true_ortho"][1] == [False, True, True]
    changed = sorted(k for k in _keys(qa) if _keys(qa)[k] != _keys(plain)[k])
    assert changed == ["buildings", "ground", "lawns", "shadows", "tone", "trees", "true_ortho"]
    assert qa["roofs_photo_overrides"] == {"shed": {"building": f"s{SHED}", "was": False, "now": True}}
    assert qa["roofs_new_since_photo"] == 2 and qa["roofs_new_since_photo_by_rule"] == 1
    assert "roofs_new_since_photo_by_rule" not in plain
    # what it wears now: the typical roof (the house's mean) on every part, not the picture of what lay there;
    # its roof is built of a tier, so the typical colour by height: the eaves' tone under the tier, the ridge's on
    # it, as far apart as a roof that rises half a metre shows it
    parts = {b["id"]: b for b in scene["buildings"]}
    final, grid = site.final(), site.grid
    built = _roofs_result()
    house_mean, shed_mean, new_mean = bs.polygon_means(final, grid, [roofs.rings(b["geom"]) for b in built["buildings"]])
    eaves, ridge = _toned(bs, house_mean, -1, 0.5), _toned(bs, house_mean, +1, 0.5)
    assert parts[f"s{SHED}-0"]["roof_rgb"] == eaves != house_mean and parts[f"s{SHED}-1"]["roof_rgb"] == ridge
    assert parts[f"s{SHED}-1"]["color"] == roofs.riser_color(ridge)
    assert [b["id"] for b in scene["buildings"] if "roof_rgb" in b] == [f"s{SHED}-0", f"s{SHED}-1", f"s{NEW}-0"]
    assert qa["roofs_flat_roofs"] == 2
    # the other way: the building the rule flags is in the photo. It wears the photo, like a footprint building
    _give(site, "photo_overrides", [_place("shed", 400, 350, new_since_photo=True),
                                    _place("old after all", 100, 370, new_since_photo=False)])
    qa, scene = site.build()
    assert site.seen["true_ortho"][1] == [False, True, False]
    assert qa["roofs_photo_overrides"]["old after all"] == {"building": f"s{NEW}", "was": True, "now": False}
    assert qa["roofs_new_since_photo"] == 1 and qa["roofs_new_since_photo_by_rule"] == 1
    assert [b["id"] for b in scene["buildings"] if "roof_rgb" in b] == [f"s{SHED}-0", f"s{SHED}-1"]
    # a footprint building can be flagged too (what is left of a demolished building under a newer roof)
    _give(site, "photo_overrides", [_place("under a newer roof", 200, 150, new_since_photo=True)])
    qa, scene = site.build()
    assert site.seen["true_ortho"][1] == [True, False, True]
    assert qa["roofs_photo_overrides"] == {"under a newer roof": {"building": str(HOUSE), "was": False, "now": True}}
    flat = {b["id"]: b["roof_rgb"] for b in scene["buildings"] if "roof_rgb" in b}
    fallback = bs.ROOF_FALLBACK_RGB  # no footprint building is left that the photo shows
    assert list(flat) == [*IDS[:5], f"s{NEW}-0"]
    # the flat building beside it one colour; the house's two tiers by height, from the eaves under them to the
    # ridge a metre above (the first tier and its gable slab half way up, the block beside the roof as it is)
    assert flat[f"s{NEW}-0"] == fallback == flat[IDS[1]] == flat[IDS[3]] == flat[IDS[4]]
    assert flat[IDS[0]] == _toned(bs, fallback, -1, 1.0) and flat[IDS[2]] == _toned(bs, fallback, +1, 1.0)
    # an entry that says what the rule says changes no building, and is on record as doing nothing
    _give(site, "photo_overrides", [_place("as the rule says", 400, 350, new_since_photo=False)])
    del site.calls[:]
    qa, scene = site.build()
    assert qa["roofs_photo_overrides"] == {"as the rule says": {"building": f"s{SHED}", "was": False, "now": False}}
    assert scene["buildings"] == first["buildings"] and "roofs" not in site.calls
    # without entries the build is the first one's again
    _give(site, "photo_overrides", [])
    back, restored = site.build()
    assert _keys(back) == _keys(plain) and restored["buildings"] == first["buildings"]
    assert "roofs_photo_overrides" not in back


def test_a_photo_override_that_names_no_building_stops_the_build(site):
    site.build()
    before = _outputs(site)
    _give(site, "photo_overrides", [_place("nothing stands here", 480, 480, new_since_photo=True)])
    with pytest.raises(ValueError, match="photo_overrides.json.*'nothing stands here'.*no building"):
        site.build()
    assert _outputs(site) == before
    # a building a reviewed exclusion takes out cannot be overridden: the two lists contradict each other
    e, n = _lonlat(400, 350)
    _give(site, "structure_exclusions", [{"id": "hedge", "lonlat": [e, n], "reason": "t", "source": "t",
                                          "reviewed": "2026-11-25"}])
    _give(site, "photo_overrides", [_place("the hedge", 400, 350, new_since_photo=True)])
    with pytest.raises(ValueError, match="'the hedge'.*no building"):
        site.build()
    assert _outputs(site) == before


def test_photo_overrides_set_the_flag_on_copies_and_say_what_each_entry_did(tmp_path, monkeypatch):
    from pixelmedia import reviewed

    grid = _unit_grid()
    frame = local_frame(GRID_CFG)
    buildings = _state(grid)["built"]["buildings"]
    for name in ("STRUCTURE_EXCLUSIONS", "PART_CAPS", "HEIGHT_OVERRIDES", "STADIUM_EXCLUSIONS", "PHOTO_OVERRIDES"):
        monkeypatch.setattr(reviewed, name, tmp_path / f"{name.lower()}.json")
    entries, asked, said = [], [], []

    def photo_overrides(cfg, path=None):  # (the loader's own checks need the area's ground: tests/test_reviewed.py)
        asked.append(cfg)
        return [e for e in entries if e["area"] == cfg["name"]]

    monkeypatch.setattr(reviewed, "photo_overrides", photo_overrides)
    cfg = {"name": "t_scene"}

    def entry(name, c, r, new, area="t_scene"):
        e, n = grid.px_to_local(c, r)
        lon, lat = frame.to_wgs84(float(e), float(n))
        return {"id": name, "area": area, "lonlat": [float(lon), float(lat)], "new_since_photo": new, "reason": "t",
                "source": "t", "reviewed": "2026-11-25"}

    # no entry: the buildings as they are; the list is asked with the config, not the area's name
    assert build_scene.reviewed_roofs(cfg, frame, buildings, log=said.append) == (buildings, {})
    assert asked == [cfg]
    # the building the LiDAR found alone, at a point inside its plan
    entries[:] = [entry("shed", 450, 300, True), entry("another map's", 450, 300, False, area="t_other")]
    kept, qa = build_scene.reviewed_roofs(cfg, frame, buildings, log=said.append)
    house, shed = kept
    assert house is buildings[0] and shed is not buildings[1]
    assert shed["flags"] == {"new_since_photo": True} and buildings[1]["flags"] == {"new_since_photo": False}
    assert {k: v for k, v in shed.items() if k != "flags"} == {k: v for k, v in buildings[1].items() if k != "flags"}
    assert qa == {"roofs_photo_overrides": {"shed": {"building": "s448949774", "was": False, "now": True}}}
    assert any("shed" in line and "s448949774" in line for line in said)
    assert build_scene.building_plans(kept)[1] == [False, True]
    # two entries on one building that agree are both on record; two that disagree stop the build
    entries[:] = [entry("shed", 450, 300, True), entry("shed again", 440, 310, True)]
    _, qa = build_scene.reviewed_roofs(cfg, frame, buildings, log=said.append)
    assert qa["roofs_photo_overrides"]["shed again"] == {"building": "s448949774", "was": False, "now": True}
    entries[:] = [entry("shed", 450, 300, True), entry("shed is old", 440, 310, False)]
    with pytest.raises(ValueError, match="'shed is old'.*'shed'.*s448949774"):
        build_scene.reviewed_roofs(cfg, frame, buildings, log=said.append)
    # a point on no plan
    entries[:] = [entry("lawn", 550, 50, True)]
    with pytest.raises(ValueError, match="'lawn'.*no building"):
        build_scene.reviewed_roofs(cfg, frame, buildings, log=said.append)
    # the list is among the files of the buildings' key
    assert reviewed.PHOTO_OVERRIDES in build_scene.reviewed_roofs_files()
    assert reviewed.ROOF_SHAPES not in build_scene.reviewed_roofs_files()  # the shapes reach the roofs' key as handed


# ---------------------------------------------------------------- the exclusion and the caps on the roofs path


def test_a_part_cap_cuts_a_part_of_any_building_within_its_radius(site):
    plain, first = site.build()
    del site.calls[:]
    # the tier of the shed the LiDAR found (3.0 to 3.5 m) is cut down to 3.2 m; its body (3.0 m) is under the cap
    _give(site, "part_caps", [{"id": "on the shed", "area": "t_glue", "lonlat": _lonlat(400, 350), "radius_m": 3.0,
                               "max_m": 3.2, "reason": "t", "source": "t", "reviewed": "2026-11-25"}])
    qa, scene = site.build()
    assert site.calls == AFTER_ROOFS  # the roofs are the cached ones
    assert qa["roofs_parts_capped_reviewed"] == {"on the shed": 1}
    parts = {b["id"]: b for b in scene["buildings"]}
    assert parts[f"s{SHED}-1"]["h"] == 3.2 and parts[f"s{SHED}-1"]["z0"] == 3.0 and parts[f"s{SHED}-0"]["h"] == 3.0
    assert {i: b["h"] for i, b in parts.items() if not i.startswith(f"s{SHED}")} == {
        b["id"]: b["h"] for b in first["buildings"] if not b["id"].startswith(f"s{SHED}")}
    # the top the true-ortho step is handed for the shed follows
    assert site.seen["heights"] == ([6.0, 3.0, 8.0], [9.0, 3.2, 8.0])
    # a cap at the house's block, with a radius that does not reach its roof tiers: the 9 m block alone comes down
    _give(site, "part_caps", [{"id": "tower", "area": "t_glue", "lonlat": _lonlat(298, 198), "radius_m": 1.0,
                               "max_m": 6.2, "reason": "t", "source": "t", "reviewed": "2026-11-25"}])
    qa, scene = site.build()
    assert qa["roofs_parts_capped_reviewed"] == {"tower": 1}
    assert {b["id"]: b["h"] for b in scene["buildings"]}[f"{HOUSE}-4"] == 6.2
    assert site.seen["heights"][1] == [7.0, 3.5, 8.0]
    # an entry for another area does nothing here
    _give(site, "part_caps", [{"id": "tower", "area": "media_borough", "lonlat": _lonlat(298, 198), "radius_m": 1.0,
                               "max_m": 6.2, "reason": "t", "source": "t", "reviewed": "2026-11-25"}])
    qa, scene = site.build()
    assert "roofs_parts_capped_reviewed" not in qa and scene["buildings"] == first["buildings"]


# ---------------------------------------------------------------- facades: the layers, the landmarks


def test_a_landmark_that_marks_no_building_is_said_in_the_qa(site, monkeypatch, capsys):
    # The landmark file pins facades by place (two courts the LiDAR found, a white-painted house). A pin whose
    # building the roofs no longer give marks nothing: the QA names it, where nothing said so before
    from pixelmedia import facade_attrs

    cfg = {**CFG, "facades": "attributes"}
    qa, _ = site.build(cfg)
    assert "facade_landmarks_missing" not in qa and "WARNING" not in capsys.readouterr().out
    made = facade_attrs.records
    monkeypatch.setattr(facade_attrs, "load_layers", lambda cfg, *, strict: {
        "missing": [], "landmarks": [{"name": "Town hall"}, {"name": "A court on a deck"}, {"name": "The mill"}]})

    def records(items, layers, params):
        out = made(items, {"missing": []}, params)
        out[0]["landmark"] = "Town hall"
        return out

    monkeypatch.setattr(facade_attrs, "records", records)
    qa, _ = site.build(cfg)
    assert qa["facade_landmarks_missing"] == ["A court on a deck", "The mill"]
    said = capsys.readouterr().out
    assert "WARNING" in said and "A court on a deck, The mill" in said


# ---------------------------------------------------------------- scripts/18_qa_scan.py


ROOFS_QA = {
    "building_shapes": "roofs", "roofs_buildings": 3, "roofs_parts_by_kind": {"gable": 2, "body": 3, "spire": 1},
    "roofs_base_from": {"walls": 2, "ring": 1}, "roofs_dropped_why": {"no roof evidence": 4, "a tree, no roof": 1},
    "roofs_rejected_why": {"evergreen": 2}, "roofs_flags": {"crowns": 1, "lowered": 0, "needles": 0, "shape": 1},
    "roofs_new_since_photo": 2, "roofs_new_since_photo_by_rule": 1,
    "roofs_shapes": [{"name": "steeple", "kind": "spire", "applied": True, "building": "662330760", "tower_m": 20.4,
                      "peak_off_m": 0.01}],
    # the second entry says what the rule says: it is an override, and it is not one against the rule
    "roofs_photo_overrides": {"a garage": {"building": "s7", "was": True, "now": False},
                              "a house": {"building": "12", "was": True, "now": True}},
    "roofs_dropped_reviewed": {"hedge": [448949774]}, "roofs_parts_capped_reviewed": {"blade": 1},
    "lidar_fallback_single_height": 0,
}


def test_the_scan_reports_what_the_roofs_decided(tmp_path, monkeypatch, capsys):
    cfg = {"name": "t", "footprints": {"sources": ["dvrpc"]}, "qa": {"needle_min_h_m": 10, "needle_min_jump_m": 5,
                                                                    "needle_max_m2": 40, "needle_min_ratio": 1}}
    buildings = [rect("662330760-0", 0, 0, 12, 30, 9.0), rect("662330760-1", 4, 0, 8, 4, 20.0, z0=9.0, kind="spire")]
    qa = {**ROOFS_QA, "shadows_strips_without_enough_shadows": [1]}
    report = _run_scan(tmp_path, monkeypatch, cfg, "data/processed/t_buildings.geojson", [COMPOSITE], buildings, qa)
    assert report["roofs"] == {k: v for k, v in ROOFS_QA.items() if k.startswith("roofs_")}
    assert report["shadows_strips_without_enough_shadows"] == [1]
    said = capsys.readouterr().out
    assert "roofs: 3 buildings; parts body 3, gable 2, spire 1; base from walls 2, ring 1" in said
    assert "left out: no roof evidence 4, a tree, no roof 1; pieces of roof not added: evergreen 2" in said
    assert "levels on 1 building(s) absorbed as crowns, 0 brought down, 0 removed as needles" in said
    assert "new since the photo: 2 (1 by the rule alone)" in said
    assert ("reviewed: 1 of 1 roof shape(s) applied; 2 photo override(s), 1 against the rule; 1 building(s) left "
            "out by an exclusion; 1 part(s) cut by a cap") in said
    assert "spire steeple: building 662330760, tower_m 20.4, peak_off_m 0.01" in said
    assert "photo override a garage: building s7 in the photo (the rule: newer)" in said
    assert "photo override a house: building 12 newer than the photo (the rule: newer)" in said
    assert "WARNING: the shadow step could not tell the sun of strip(s) 1" in said
    assert "1 needle(s)" in said  # the scan itself is as it was


def test_the_scan_of_a_scene_without_the_roofs_reports_what_it_always_did(tmp_path, monkeypatch, capsys):
    cfg = {"name": "t", "footprints": {"sources": ["dvrpc"]}}
    report = _run_scan(tmp_path, monkeypatch, cfg, "data/processed/t_buildings.geojson", [COMPOSITE],
                       [rect("662330760-0", 0, 0, 12, 30, 9.0)], {"lidar_fallback_single_height": 3})
    assert set(report) == {"area", "parts", "needle_thresholds", "needles", "stadiums", "lidar_fallback_single_height",
                           "lidar_terrace_parts", "structures"}
    said = capsys.readouterr().out
    assert "roofs:" not in said and "WARNING" not in said and "3 LiDAR fallbacks" in said


# ---------------------------------------------------------------- Media's own config and lists


def test_medias_config_sets_the_shape_keys_of_this_round():
    from pixelmedia import facade_attrs, projection, qa_scan, roofs, trees

    cfg = projection.load_config("media_borough")
    # E12: the roofs' options; the bearing is the camera's, written once
    assert cfg["roofs"] == {"base": "visible_walls", "shared_base": True, "straight_added": True,
                            "straight_levels": True, "pitched_groups": True}
    assert set(cfg["roofs"]) <= set(roofs.OPTIONS) and cfg["camera"]["view_bearing_deg"] == 54
    # E11: the facades' and the trees' keys (the offset belongs with the base at the visible walls; the sheds
    # keep their measured judgment; a low wall of a house from 1.9 m carries a row of windows)
    p = facade_attrs.params(cfg)
    assert (p["lidar_additions"], p["inventory_storefronts"], p["neutral_paint_m2"]) == (True, "flat", 300)
    assert (p["eave_offset_m"], p["outbuilding_eave_m"], p["garage_eave_m"], p["house_window_wall_m"]) == (0.5, 4.7, 4.0, 1.9)
    assert p["house_story_walls_m"] == facade_attrs.DEFAULTS["house_story_walls_m"] and p["band_line"] == "line"
    assert p["core_zones"] == [["Media Borough", "ROA"]] and p["landmarks"] == "config/media_landmarks.json"
    # (round R2: the trolley's track is kept in sight too, where it runs on ground of its own, 2.5 m to each side)
    assert cfg["trees_lidar"] == {"rail_visible_m": 2.0, "tram_visible_m": 2.5}
    assert {"rail_visible_m", "tram_visible_m"} <= set(trees.DEFAULTS)
    # E2, E10: the town's needle thresholds, and valid polygons asked of the build
    assert qa_scan.needle_thresholds(cfg) == {"min_h_m": 10.0, "min_jump_m": 5.0, "max_m2": 40.0, "min_ratio": 1.0}
    assert cfg["check_valid_polygons"] is True


@needs_boundary
def test_medias_reviewed_lists_load_and_every_entry_names_what_was_looked_at():
    # The loaders check every place against the ground the frames show, which the borough's boundary clips
    from pixelmedia import projection, reviewed

    cfg = projection.load_config("media_borough")
    # C9: eight reviewed roof shapes, the spires at one radius; every list entry names what was looked at
    shapes = reviewed.roof_shapes(cfg)
    assert [s["kind"] for s in shapes] == ["round"] * 4 + ["spire"] * 4
    assert {s["radius_m"] for s in shapes if s["kind"] == "spire"} == {4.5}
    handed = build_scene.reviewed_roof_shapes(cfg, local_frame(cfg))
    assert [s["name"] for s in handed] == [s["id"] for s in shapes] and all(abs(s["e"]) < 1500 for s in handed)
    overrides = reviewed.photo_overrides(cfg)
    assert overrides and all(type(e["new_since_photo"]) is bool for e in overrides)
    lists = {"roof_shapes": shapes, "photo_overrides": overrides,
             "structure_exclusions": list(reviewed.load(reviewed.STRUCTURE_EXCLUSIONS).values()),
             "part_caps": list(reviewed.load(reviewed.PART_CAPS).values())}
    assert len(lists["structure_exclusions"]) == 1 and len(lists["part_caps"]) == 1
    for name, entries in lists.items():
        for e in entries:
            assert "photo" in e["source"] and "LiDAR" in e["source"], f"{name}: {e['id']} names what was looked at"
            assert e["reason"].strip() and e["reviewed"] >= "2026-11-24", f"{name}: {e['id']}"


@needs_boundary
def test_medias_last_build_applied_every_reviewed_entry():
    # The build this machine holds (data/processed is not in git): what the QA says of the reviewed entries
    from pixelmedia import projection, reviewed

    qa_path = REPO_ROOT / "data" / "processed" / "media_borough_qa.json"
    if not qa_path.exists():
        pytest.skip("Media's scene is not built on this machine")
    qa = json.loads(qa_path.read_text())
    if "roofs_shapes" not in qa:
        pytest.skip("Media's scene was built before the reviewed shapes were wired")
    cfg = projection.load_config("media_borough")
    shapes = {s["name"]: s for s in qa["roofs_shapes"]}
    assert list(shapes) == [s["id"] for s in reviewed.roof_shapes(cfg)] and all(s["applied"] for s in shapes.values())
    assert all(s["standing"] >= 0.9 for s in shapes.values() if s["kind"] == "round")
    assert all(s["peak_off_m"] <= 1.0 for s in shapes.values() if s["kind"] == "spire")
    # every photo override hit a building and changed its flag (an entry the rule agrees with is not needed)
    overrides = qa["roofs_photo_overrides"]
    assert set(overrides) == {str(e["id"]) for e in reviewed.photo_overrides(cfg)}
    assert all(hit["was"] != hit["now"] for hit in overrides.values())
    # the exclusion took one building out, the cap cut one part
    assert [len(v) for v in qa["roofs_dropped_reviewed"].values()] == [1]
    assert list(qa["roofs_parts_capped_reviewed"].values()) == [1]
    # the pinned courts and every other landmark stand on a building
    assert "facade_landmarks_missing" not in qa and len(qa["facade_landmarks"]) == 25
