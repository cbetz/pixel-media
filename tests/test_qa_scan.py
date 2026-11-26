"""Needle scan: small parts, and stacks of small prisms, far taller than
everything around them; the thresholds an area's config may set; and the QA
report of scripts/18_qa_scan.py for both kinds of footprint file."""

import importlib.util
import json

import pytest

from pixelmedia import footprints, qa_scan, scenes, sources
from pixelmedia.projection import REPO_ROOT
from pixelmedia.qa_scan import (describe_footprint, find_needles, footprint_id, footprint_label, needle_thresholds,
                                scan_report)


def rect(pid, x0, y0, x1, y1, h, **more):
    return {"id": pid, "h": h, "polys": [[[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]], **more}


def test_needle_on_a_low_roof_is_found():
    # The City Hall wing cluster: ~9 m² at 145 m beside a 48 m roof
    parts = [rect("1-0", 0, 0, 40, 40, 48.0), rect("1-1", 40, 10, 43, 13, 145.7)]
    hits = find_needles(parts)
    assert [h["id"] for h in hits] == ["1-1"]
    assert hits[0]["neighbor_max_m"] == 48.0


def test_tower_top_and_statue_are_not_needles():
    # William Penn: a small part 17 m above the tower top beside it
    parts = [rect("2-0", 0, 0, 30, 30, 150.0), rect("2-1", 30, 14, 32, 16, 166.8)]
    assert find_needles(parts) == []


def test_large_or_low_parts_are_ignored():
    parts = [
        rect("3-0", 0, 0, 40, 40, 10.0),
        rect("3-1", 40, 0, 50, 10, 90.0),  # 100 m²: a real tower, not a needle
        rect("3-2", 60, 0, 62, 2, 30.0),  # isolated but under 40 m tall
    ]
    assert find_needles(parts) == []


def test_isolated_tall_sliver_with_no_neighbors_is_found():
    parts = [rect("4-0", 0, 0, 2, 2, 60.0)]
    assert [h["id"] for h in find_needles(parts)] == ["4-0"]


def test_footprint_id_of_parts_whole_buildings_and_structures():
    # Whole (unshaped) buildings keep the City's integer objectid; LiDAR parts
    # are "<objectid>-<part>" and structures "s<region>-<part>"
    # (east_riverfront's first scan crashed on an int id, Nov. 2)
    assert footprint_id(310603) == "310603"
    assert footprint_id("310603-9") == "310603"
    assert footprint_id("s1459-0") == "s1459"


# ---------------------------------------------------------------- thresholds from the config


def test_thresholds_default_to_the_ones_the_scan_always_had():
    assert needle_thresholds({}) == needle_thresholds(None) == needle_thresholds({"qa": {}}) == {
        "min_h_m": 40.0, "min_jump_m": 20.0, "max_m2": 40.0, "min_ratio": 2.0}
    assert (qa_scan.NEEDLE_MIN_H_M, qa_scan.NEEDLE_MIN_JUMP_M, qa_scan.NEEDLE_MAX_M2) == (40.0, 20.0, 40.0)
    assert qa_scan.NEEDLE_MIN_RATIO == 2.0  # "more than twice everything around it", as always
    # ... and scanning with them is scanning without arguments
    parts = [rect("1-0", 0, 0, 40, 40, 48.0), rect("1-1", 40, 10, 43, 13, 145.7), rect("4-0", 90, 0, 92, 2, 60.0)]
    assert find_needles(parts, **needle_thresholds({})) == find_needles(parts)


def test_a_config_sets_any_of_the_four_and_keeps_the_rest():
    assert needle_thresholds({"qa": {"needle_min_h_m": 18, "needle_min_jump_m": 8}}) == {
        "min_h_m": 18.0, "min_jump_m": 8.0, "max_m2": 40.0, "min_ratio": 2.0}
    assert needle_thresholds({"qa": {"needle_max_m2": 25.5}}) == {"min_h_m": 40.0, "min_jump_m": 20.0, "max_m2": 25.5,
                                                                 "min_ratio": 2.0}
    # a town drops "twice": a ratio of 1 leaves the jump as the only test of how far a top stands out
    assert needle_thresholds({"qa": {"needle_min_ratio": 1}})["min_ratio"] == 1.0
    # "qa" may hold the settings of other checks
    assert needle_thresholds({"qa": {"alignment_min_iou": 0.9, "needle_min_h_m": 30}})["min_h_m"] == 30.0


@pytest.mark.parametrize("block, message", [
    ({"needle_min_height_m": 18}, "unknown needle settings.*needle_min_height_m"),  # a misspelling
    ({"needle_min_h_m": "18"}, "needle_min_h_m must be a positive number"),
    ({"needle_min_jump_m": 0}, "needle_min_jump_m must be a positive number"),
    ({"needle_max_m2": -40}, "needle_max_m2 must be a positive number"),
    ({"needle_max_m2": True}, "needle_max_m2 must be a positive number"),
    ({"needle_min_h_m": None}, "needle_min_h_m must be a positive number"),
    ({"needle_min_ratio": 0.5}, "needle_min_ratio must be 1 or more"),  # under 1 the test would say nothing
    ({"needle_min_ratio": "2"}, "needle_min_ratio must be a positive number"),
    ({"needle_twice": False}, "unknown needle settings.*needle_twice"),
    ([18, 8, 40], '"qa" must be an object'),
])
def test_a_threshold_that_cannot_be_meant_is_refused(block, message):
    # Falling back to the default would let the gate pass for the wrong reason
    with pytest.raises(ValueError, match=message):
        needle_thresholds({"qa": block})


def test_a_small_town_needle_needs_small_town_thresholds():
    # A 6 m2 sliver at 21 m on a 9 m roof: a branch over a house. Nothing for
    # a skyline's thresholds; a needle with thresholds set for two storeys
    parts = [rect("7-0", 0, 0, 10, 12, 9.0), rect("7-1", 4, 4, 6, 7, 21.0)]
    assert find_needles(parts) == []
    town = needle_thresholds({"qa": {"needle_min_h_m": 18, "needle_min_jump_m": 8}})
    (hit,) = find_needles(parts, **town)
    assert hit["id"] == "7-1" and hit["h_m"] == 21.0 and hit["neighbor_max_m"] == 9.0 and hit["area_m2"] == 6.0
    # each threshold does its own work
    assert find_needles(parts, **{**town, "min_h_m": 22}) == []  # not tall enough
    assert find_needles(parts, **{**town, "min_jump_m": 12}) == []  # 12 m above its roof is not "over 12"
    assert find_needles(parts, **{**town, "max_m2": 6}) == []  # 6 m2 is not under 6
    # twice the roof is a setting of its own: 17.9 m on 9 m is not a needle until the ratio is lowered
    low = [parts[0], rect("7-1", 4, 4, 6, 7, 17.9)]
    assert find_needles(low, min_h_m=10, min_jump_m=8) == []
    assert [h["id"] for h in find_needles(low, min_h_m=10, min_jump_m=8, min_ratio=1.0)] == ["7-1"]
    assert find_needles(low, min_h_m=10, min_jump_m=8, min_ratio=1.99) == []


# ---------------------------------------------------------------- prisms with z0


TOWN = {"min_h_m": 18.0, "min_jump_m": 8.0, "max_m2": 40.0}


def _church():
    """A church as stacked prisms: walls to the eaves, a pitched roof in 1 m
    tiers each nested in the one below, and a steeple that narrows in steps
    (16, 4 and 1 m2) from 9 m to 31 m."""
    church = [rect("9-0", 0, 0, 12, 30, 9.0)]
    church += [rect(f"9-{k}", k, 0, 12 - k, 30, 9.0 + k, z0=8.0 + k) for k in range(1, 6)]  # the roof, to 14 m
    church += [rect("9-6", 4, 0, 8, 4, 20.0, z0=9.0), rect("9-7", 5, 1, 7, 3, 26.0, z0=20.0),
               rect("9-8", 5.5, 1.5, 6.5, 2.5, 31.0, z0=26.0)]
    return church


def _old_rule(parts, min_h_m=40.0, min_jump_m=20.0, max_m2=40.0):
    """The scan as it was before it knew stacks (bd42b21): every part by
    itself against every part within 3 m, those stacked on it included."""
    from shapely.geometry import Polygon

    geoms = [Polygon(p["polys"][0][0], p["polys"][0][1:]) for p in parts]
    hits = []
    for j, (part, g) in enumerate(zip(parts, geoms)):
        if g.area >= max_m2 or part["h"] < min_h_m:
            continue
        top = max((q["h"] for k, q in enumerate(parts) if k != j and geoms[k].distance(g) <= 3.0), default=0.0)
        if part["h"] > 2 * top and part["h"] - top > min_jump_m:
            c = g.centroid
            hits.append({"id": part["id"], "h_m": part["h"], "neighbor_max_m": top, "area_m2": round(g.area, 1),
                         "local_xy": [round(c.x, 1), round(c.y, 1)], **({"z0_m": part["z0"]} if "z0" in part else {})})
    return hits


def test_the_tiers_of_a_roof_are_not_needles():
    # Every tier is a small step above the one it stands on, and the one below it is "around" it
    roof = _church()[:6]
    assert find_needles(roof, **TOWN) == []
    # ... and a small house is one stack of small prisms from the ground up, 5.5 m at its ridge: nothing for a
    # town's thresholds, one object (not six) for thresholds low enough to find it
    hut = [rect("3-0", 0, 0, 6, 6, 3.0)] + [rect(f"3-{k}", k / 2, 0, 6 - k / 2, 6, 3.0 + k / 2, z0=2.5 + k / 2)
                                             for k in range(1, 6)]
    assert find_needles(hut, **TOWN) == []
    (low,) = find_needles(hut, min_h_m=5.0, min_jump_m=4.0, min_ratio=1.0)
    assert (low["id"], low["h_m"], low["neighbor_max_m"], low["area_m2"], low["prisms"]) == ("3-5", 5.5, 0.0, 36.0, 6)


def test_a_steeple_of_stacked_prisms_is_one_needle():
    # The gate could not see a spire built up in steps: each prism had the one
    # below it for a neighbor as tall as itself (review of Nov. 24, RI-06: 0
    # hits in Media's scene, 1 by stacks at the same thresholds)
    church = _church()
    assert _old_rule(church, **TOWN) == []
    (hit,) = find_needles(church, **TOWN)
    # one hit for the whole steeple: its top, what is around it (the ridge, 14 m), its plan (the 16 m2 base)
    assert hit == {"id": "9-8", "h_m": 31.0, "neighbor_max_m": 14.0, "area_m2": 16.0, "local_xy": [6.0, 2.0],
                   "z0_m": 26.0, "prisms": 3}
    # the same spire as one prism was always a needle, and still is, as before
    one = church[:6] + [rect("9-6", 4, 0, 8, 4, 31.0, z0=9.0)]
    assert find_needles(one, **TOWN) == _old_rule(one, **TOWN) != []


def test_a_spire_cut_in_two_is_found_like_the_spire_in_one_piece():
    house = rect("1-0", 0, 0, 10, 10, 10.0)
    whole = [house, rect("1-1", 3, 3, 7, 7, 40.0)]
    halves = [house, rect("1-1", 3, 3, 7, 7, 20.0), rect("1-2", 3, 3, 7, 7, 40.0, z0=20.0)]
    (a,), (b,) = find_needles(whole, **TOWN), find_needles(halves, **TOWN)
    same = (40.0, 10.0, 16.0)
    assert (a["h_m"], a["neighbor_max_m"], a["area_m2"]) == (b["h_m"], b["neighbor_max_m"], b["area_m2"]) == same
    assert b["id"] == "1-2" and b["prisms"] == 2 and "prisms" not in a
    # alone on open ground, with nothing around it
    (alone,) = find_needles([rect("2-0", 0, 0, 4, 4, 20.0), rect("2-1", 0, 0, 4, 4, 40.0, z0=20.0)], **TOWN)
    assert alone["neighbor_max_m"] == 0.0 and alone["prisms"] == 2


def test_a_town_drops_the_twice_rule():
    # A 31 m spire on a 16 m nave is not twice the nave. In a town of two and
    # three storeys it is still what the gate should show a person once
    nave = rect("5-0", 0, 0, 12, 30, 16.0)
    spire = [rect("5-1", 4, 0, 8, 4, 24.0, z0=16.0), rect("5-2", 5, 1, 7, 3, 31.0, z0=24.0)]
    assert find_needles([nave, *spire], **TOWN) == []
    (hit,) = find_needles([nave, *spire], **{**TOWN, "min_ratio": 1.0})
    assert (hit["id"], hit["h_m"], hit["neighbor_max_m"], hit["prisms"]) == ("5-2", 31.0, 16.0, 2)
    # the jump still has to be there
    assert find_needles([nave, *spire], **{**TOWN, "min_ratio": 1.0, "min_jump_m": 15.0}) == []


def test_a_stack_is_small_prisms_of_one_building_that_overlap():
    # Side by side is not stacked: two small parts that only touch are each
    # other's surroundings, as they always were
    side = [rect("6-0", 0, 0, 5, 5, 30.0), rect("6-1", 5, 0, 10, 5, 30.0)]
    assert find_needles(side, **TOWN) == _old_rule(side, **TOWN) == []
    # ... and so are overlapping parts of two different buildings
    two = [rect("6-0", 0, 0, 5, 5, 30.0), rect("7-0", 1, 0, 6, 5, 30.0)]
    assert find_needles(two, **TOWN) == _old_rule(two, **TOWN) == []
    # a prism larger than the size cap is never part of a stack: a tower body
    # of 60 m2 with a spire on it is what is around the spire
    tower = [rect("8-0", 0, 0, 10, 6, 20.0), rect("8-1", 3, 1, 7, 5, 26.0, z0=20.0),
             rect("8-2", 4, 2, 6, 4, 33.0, z0=26.0)]
    (hit,) = find_needles(tower, **{**TOWN, "min_ratio": 1.0})
    assert (hit["id"], hit["neighbor_max_m"], hit["area_m2"], hit["prisms"]) == ("8-2", 20.0, 16.0, 2)
    # two 30 m2 prisms, half over each other, cover 45 m2: under a cap of 46 m2 they are one stack, 60 m with
    # nothing around it; at 40 m2 the upper one is judged with the lower one around it (see the next tests),
    # and 60 m is not more than twice 30 m
    wide = [rect("9-0", 0, 0, 6, 5, 30.0), rect("9-1", 3, 0, 9, 5, 60.0, z0=30.0)]
    assert find_needles(wide, **TOWN) == _old_rule(wide, **TOWN) == []
    assert [h["area_m2"] for h in find_needles(wide, **{**TOWN, "max_m2": 46.0})] == [45.0]
    (upper,) = find_needles(wide, **{**TOWN, "min_ratio": 1.0})
    assert (upper["id"], upper["neighbor_max_m"], upper["area_m2"]) == ("9-1", 30.0, 30.0) and "prisms" not in upper


def test_two_prisms_that_share_a_tenth_of_their_plan_are_judged_apart():
    # Stacked means more than a quarter of the smaller plan (STACK_OVERLAP): two parts of one building that
    # lap over each other by a tenth are each other's surroundings
    lap = [rect("6-0", 0, 0, 4, 4, 30.0), rect("6-1", 3.6, 0, 7.6, 4, 60.0, z0=30.0)]
    (hit,) = find_needles(lap, **{**TOWN, "min_ratio": 1.0})
    assert (hit["id"], hit["neighbor_max_m"], hit["area_m2"]) == ("6-1", 30.0, 16.0) and "prisms" not in hit
    assert find_needles(lap, **TOWN) == []  # 60 m is not more than twice the 30 m beside it
    # a third of the plan is a stack: one object of 26.7 m2 with nothing around it
    third = [lap[0], rect("6-1", 2.67, 0, 6.67, 4, 60.0, z0=30.0)]
    (hit,) = find_needles(third, **TOWN)
    assert (hit["neighbor_max_m"], hit["area_m2"], hit["prisms"]) == (0.0, 26.7, 2)


def test_what_is_around_a_stack_is_around_every_prism_of_it():
    # A stepped tower whose base stands beside a taller block: the block is 3.5 m from the tower's top prism
    # and 1.5 m from its base. It is around the tower all the same
    tower = [rect("3-0", 0, 0, 6, 6, 20.0), rect("3-1", 2, 2, 4, 4, 45.0, z0=20.0)]
    block = rect("4-0", 7.5, 0, 20, 12, 50.0)
    assert [h["id"] for h in find_needles(tower)] == ["3-1"]
    assert find_needles([*tower, block]) == []
    (hit,) = find_needles([*tower, rect("4-0", 7.5, 0, 20, 12, 12.0)])
    assert (hit["id"], hit["neighbor_max_m"], hit["prisms"]) == ("3-1", 12.0, 2)


# ---------------------------------------------------------------- stacks that reach the size cap
#
# A stack whose plans together reach the cap was never judged (review of the fix round, R-infra-02: on
# Media 390 of 4,851 stacks of more than one prism). It is not always a tower: a spike that hangs over the
# edge of a roof tier is stacked with the tier, and the two cover more than either.


HOUSE = [rect("7-0", 0, 0, 12, 10, 6.0), rect("7-1", 1, 1, 7.5, 7, 9.0, z0=6.0)]  # the body and a tier of 39 m2


def test_a_spike_that_hangs_over_the_edge_of_a_tier_is_still_a_needle():
    # wholly on the tier: one stack of 39 m2
    (on,) = find_needles([*HOUSE, rect("7-2", 3, 3, 5, 5, 45.0, z0=9.0)])
    assert (on["id"], on["neighbor_max_m"], on["area_m2"], on["prisms"]) == ("7-2", 6.0, 39.0, 2)
    # 70 % of it past the tier's edge: stacked with the tier all the same (it shares 30 % of itself), and
    # the two cover 41.8 m2. The spike is judged with the tier around it, as it was before stacks
    over = [*HOUSE, rect("7-2", 6.9, 3, 8.9, 5, 45.0, z0=9.0)]
    (hit,) = find_needles(over)
    assert hit == {"id": "7-2", "h_m": 45.0, "neighbor_max_m": 9.0, "area_m2": 4.0, "local_xy": [7.9, 4.0],
                   "z0_m": 9.0}
    assert [h["id"] for h in _old_rule(over)] == ["7-2"]


def test_the_column_of_the_highest_prism_is_what_it_stands_on_up_to_the_cap():
    # A steeple in steps on a 39 m2 tier, and a dormer of the same roof that laps a third of itself over the
    # tier: together 45 m2. The steeple's column (top, step and tier, each in the one below) is 39 m2 and is
    # judged as one object; the dormer is around it
    body = rect("9-0", 0, 0, 12, 12, 9.0)
    tier = rect("9-1", 1, 1, 7.5, 7, 12.0, z0=9.0)
    steeple = [rect("9-2", 2, 2, 6, 6, 20.0, z0=12.0), rect("9-3", 3, 3, 5, 5, 31.0, z0=20.0)]
    dormer = rect("9-4", 6.5, 1, 9.5, 4, 12.5, z0=9.0)
    (hit,) = find_needles([body, tier, *steeple, dormer], **TOWN)
    assert hit == {"id": "9-3", "h_m": 31.0, "neighbor_max_m": 12.5, "area_m2": 39.0, "local_xy": [4.0, 4.0],
                   "z0_m": 20.0, "prisms": 3}
    # a column stops where the plan would reach the cap: on a tier of 39 m2 that the step overhangs (the two
    # cover 41 m2) the steeple is top and step, 16 m2, and the tier is what is around it
    wider = [body, tier, rect("9-2", 3.5, 0.5, 7.5, 4.5, 20.0, z0=12.0), rect("9-3", 5, 2, 7, 4, 31.0, z0=20.0), dormer]
    (hit,) = find_needles(wider, **TOWN)
    assert (hit["id"], hit["neighbor_max_m"], hit["area_m2"], hit["prisms"]) == ("9-3", 12.5, 16.0, 2)
    assert find_needles(wider, **{**TOWN, "min_jump_m": 19.0}) == []  # 18.5 m over the dormer beside it


def test_a_prism_stands_on_what_holds_more_than_half_of_it():
    # Three quarters of the top on its step: the step is under it, part of the column (COLUMN_OVERLAP)
    step, top = rect("7-2", 2, 2, 6, 6, 20.0, z0=9.0), rect("7-3", 4.5, 3, 6.5, 5, 45.0, z0=20.0)
    dormer = rect("7-4", 6.5, 1, 9.5, 4, 9.5, z0=6.0)  # laps over the tier: the stack covers 45 m2
    (hit,) = find_needles([*HOUSE, step, top, dormer])
    assert (hit["id"], hit["neighbor_max_m"], hit["area_m2"], hit["prisms"]) == ("7-3", 9.5, 39.0, 3)
    # two fifths of the top on a prism: that prism is beside it, and around it. (The three cover 40.4 m2)
    beside = [rect("8-0", 1, 1, 6, 5, 30.0), rect("8-1", 5.2, 2, 7.2, 4, 45.0, z0=30.0),
              rect("8-2", -3.5, 1, 3.1, 5, 12.0)]
    (hit,) = find_needles(beside, **{**TOWN, "min_ratio": 1.0})
    assert (hit["id"], hit["neighbor_max_m"], hit["area_m2"]) == ("8-1", 30.0, 4.0) and "prisms" not in hit


def test_a_wide_stack_is_no_needle_when_its_highest_prism_has_its_like_beside_it():
    # Three slivers of one flat roof, each lapping a third over the next: 46.7 m2 together. The highest has
    # the others around it, as tall as itself
    flat = [rect(f"5-{k}", 2.67 * k, 0, 2.67 * k + 4, 5, 30.0, z0=20.0) for k in range(3)]
    assert find_needles(flat, **{**TOWN, "min_ratio": 1.0}) == []
    # a real tower: wide tiers under a small top. The top's column takes the tiers that fit under the cap,
    # and the widest one, 5 m lower, is around it: not twice, and no jump
    tower = [rect("6-0", 0, 0, 6.2, 6.2, 40.0), rect("6-1", 0.4, 0.4, 5.8, 5.8, 45.0, z0=40.0),
             rect("6-2", 2, 2, 4, 4, 50.0, z0=45.0), rect("6-3", 5.4, 5.4, 7.6, 7.6, 41.0, z0=38.0)]
    assert find_needles(tower) == [] and find_needles(tower, **{**TOWN, "min_ratio": 1.0, "min_jump_m": 10.0}) == []


def test_what_is_left_of_a_stack_beside_the_column_is_judged_too():
    # Two spikes over the two edges of one tier: one stack of three, 44.6 m2. Each spike is a needle, as
    # each was before stacks; the tier between them is not
    two = [*HOUSE, rect("7-2", 6.9, 3, 8.9, 5, 45.0, z0=9.0), rect("7-3", -0.4, 3, 1.6, 5, 44.0, z0=9.0)]
    hits = find_needles(two)
    assert [(h["id"], h["neighbor_max_m"], h["area_m2"]) for h in hits] == [("7-2", 9.0, 4.0), ("7-3", 9.0, 4.0)]
    assert [h["id"] for h in _old_rule(two)] == ["7-2", "7-3"]
    assert all("prisms" not in h for h in hits)


# ---------------------------------------------------------------- a spire joins one building


NEIGHBOURS = [rect("11-0", 0, 0, 8, 10, 6.0), rect("11-1", 1, 1, 7, 6, 8.0, z0=6.0),      # a house and its 30 m2 tier
              rect("12-0", 8, 0, 16, 10, 6.0), rect("12-1", 9, 1, 15, 6, 8.0, z0=6.0)]    # its neighbour, 2 m on


def test_a_spire_set_across_two_houses_joins_one_of_them():
    # A reviewed spire set down at the wrong place, across the tiers of two neighbours: it joined both, the
    # three covered more than the cap and the gate never saw it (R-infra-02)
    spire = rect("roofshape-0", 5.9, 2, 10.1, 4, 45.0, z0=8.0, kind="spire")
    (hit,) = find_needles([*NEIGHBOURS, spire])
    assert (hit["id"], hit["h_m"], hit["neighbor_max_m"], hit["prisms"]) == ("roofshape-0", 45.0, 8.0, 2)
    assert hit["area_m2"] == pytest.approx(36.2, abs=0.05)  # the spire and one tier: 30 + 8.4 - 2.2 m2
    assert [h["id"] for h in _old_rule([*NEIGHBOURS, spire])] == ["roofshape-0"]

    def stacks(parts):
        return [members for members, _ in qa_scan._stacks(parts, [qa_scan._polygon(p) for p in parts], 40.0)]

    # shared alike (2.2 m2 with each tier): the house that comes first in the scene
    assert stacks([*NEIGHBOURS, spire]) == [[1, 4], [3]]
    # the building it shares more of its plan with is the one it stands on: 2.4 and 2.8 m2 of a spire of
    # 9.2 m2, both more than a quarter of it
    assert stacks([*NEIGHBOURS, rect("roofshape-0", 5.8, 2, 10.4, 4, 45.0, z0=8.0, kind="spire")]) == [[1], [3, 4]]
    assert stacks([*NEIGHBOURS, rect("roofshape-0", 5.6, 2, 10.2, 4, 45.0, z0=8.0, kind="spire")]) == [[1, 4], [3]]
    # and a tier it shares less than a quarter of itself with is not under it at all
    assert stacks([*NEIGHBOURS, rect("roofshape-0", 6.5, 2, 10.7, 4, 45.0, z0=8.0, kind="spire")]) == [[1], [3, 4]]


def test_a_spire_of_several_prisms_joins_one_building_as_a_whole():
    # Its levels are one object whatever their ids: all of it on the house it shares most with
    levels = [rect("spire-a", 5.9, 1.5, 10.5, 4.5, 30.0, z0=8.0, kind="spire"),    # 13.8 m2, more of it on 12-1
              rect("spire-b", 6.2, 2, 8.2, 4, 45.0, z0=30.0, kind="spire")]        # its top, over 11-1's edge
    parts = [*NEIGHBOURS, *levels]
    geoms = [qa_scan._polygon(p) for p in parts]
    assert [members for members, _ in qa_scan._stacks(parts, geoms, 40.0)] == [[1], [3, 4, 5]]
    (hit,) = find_needles(parts)
    assert (hit["id"], hit["neighbor_max_m"], hit["prisms"]) == ("spire-b", 8.0, 3)


def test_a_spire_that_has_a_building_of_its_own_joins_no_other():
    # kind "spire" is for prisms whose id does not say where they stand. One that carries a building's id
    # belongs to that building, whatever else it laps over
    own = rect("11-7", 5.9, 2, 10.1, 4, 45.0, z0=8.0, kind="spire")
    parts = [*NEIGHBOURS, own]
    geoms = [qa_scan._polygon(p) for p in parts]
    assert [members for members, _ in qa_scan._stacks(parts, geoms, 40.0)] == [[1, 4], [3]]
    # ... also when what it stands on is too large to be in any stack (a tower body under the spire)
    big = [rect("11-0", 0, 0, 8, 10, 20.0), rect("12-0", 8, 0, 16, 10, 6.0), rect("12-1", 8.2, 1, 13, 6, 8.0, z0=6.0),
           rect("11-7", 5.5, 2, 9.5, 4, 45.0, z0=20.0, kind="spire")]
    geoms = [qa_scan._polygon(p) for p in big]
    assert [members for members, _ in qa_scan._stacks(big, geoms, 40.0)] == [[2], [3]]
    (hit,) = find_needles(big)
    assert (hit["id"], hit["neighbor_max_m"], hit["area_m2"]) == ("11-7", 20.0, 8.0) and "prisms" not in hit


def test_spire_prisms_belong_to_the_stack_they_stand_on():
    # Prisms of kind "spire" (pixelmedia.roofs, a reviewed roof shape) are part
    # of the stack under them whatever id they carry: one needle, one exception
    body = rect("4-0", 0, 0, 12, 12, 12.0)
    stem = rect("4-1", 4, 4, 8, 8, 18.0, z0=12.0)
    spire = [rect("spire-a-0", 4.5, 4.5, 7.5, 7.5, 24.0, z0=18.0, kind="spire"),
             rect("spire-a-1", 5.5, 5.5, 6.5, 6.5, 30.0, z0=24.0, kind="spire")]
    (hit,) = find_needles([body, stem, *spire], **TOWN)
    assert (hit["id"], hit["h_m"], hit["neighbor_max_m"], hit["prisms"]) == ("spire-a-1", 30.0, 12.0, 3)
    # without the kind, prisms under another id are another building's
    plain = [{k: v for k, v in p.items() if k != "kind"} for p in spire]
    assert [h["prisms"] for h in find_needles([body, stem, *plain], **{**TOWN, "min_ratio": 1.0})] == [2]


def test_scenes_without_stacked_prisms_scan_as_they_always_did():
    # Philadelphia's parts lie side by side (no "z0", nothing over anything):
    # every hit is the record the scan always wrote
    layouts = [
        [rect("1-0", 0, 0, 40, 40, 48.0), rect("1-1", 40, 10, 43, 13, 145.7)],
        [rect("2-0", 0, 0, 30, 30, 150.0), rect("2-1", 30, 14, 32, 16, 166.8)],
        [rect("3-0", 0, 0, 40, 40, 10.0), rect("3-1", 40, 0, 50, 10, 90.0), rect("3-2", 60, 0, 62, 2, 30.0)],
        [rect("4-0", 0, 0, 2, 2, 60.0)],
        [rect(310603, 0, 0, 40, 40, 13.0), rect("310603-9", 40, 10, 42, 13, 51.3),
         rect("s1459-0", 500, 0, 505, 6, 40.9), rect("s1459-1", 505, 0, 509, 6, 12.0),
         rect("s77-0", 700, 0, 703, 3, 44.0), rect("s77-1", 703, 0, 706, 3, 43.0)],
    ]
    for parts in layouts:
        assert find_needles(parts) == _old_rule(parts)
        assert find_needles(parts, **TOWN) == _old_rule(parts, **TOWN)
    assert sum(len(find_needles(parts)) for parts in layouts) == 4


def test_a_prism_that_crosses_itself_does_not_stop_the_scan():
    # Half of Media's roof tiers crossed themselves after rounding (RI-08);
    # the overlap test repairs what it compares
    from shapely.geometry import Polygon

    spike = [[4, 4], [8, 4], [8, 8], [5, 8], [4.9, 8.4], [5.1, 8.4], [4.9, 8], [4, 8]]  # a square with a crossed spike
    assert not Polygon(spike).is_valid
    crossed = {"id": "5-1", "h": 20.0, "z0": 9.0, "polys": [[spike]]}
    parts = [rect("5-0", 0, 0, 12, 12, 9.0), crossed, rect("5-2", 5, 5, 7, 7, 30.0, z0=20.0)]
    (hit,) = find_needles(parts, **TOWN)
    assert (hit["id"], hit["h_m"], hit["neighbor_max_m"], hit["prisms"]) == ("5-2", 30.0, 9.0, 2)
    assert hit["area_m2"] == pytest.approx(16.0, abs=0.1)


def test_a_prism_floating_far_above_its_building_is_a_needle_and_says_where_it_starts():
    # Returns from a crane's cable or a bird: 4 m2 between 27 and 30 m over a 9 m house
    parts = [rect("8-0", 0, 0, 10, 10, 9.0), rect("8-1", 4, 4, 6, 6, 30.0, z0=27.0)]
    (hit,) = find_needles(parts, **TOWN)
    assert hit == {"id": "8-1", "h_m": 30.0, "neighbor_max_m": 9.0, "area_m2": 4.0, "local_xy": [5.0, 5.0],
                   "z0_m": 27.0}
    # judged by its top, so the same sliver standing on the ground is the same needle ...
    (grounded,) = find_needles([parts[0], rect("8-1", 4, 4, 6, 6, 30.0)], **TOWN)
    # ... and a part without "z0" reports none: scenes without prisms scan to the same records as ever
    assert grounded == {k: v for k, v in hit.items() if k != "z0_m"}


def test_footprint_id_finds_the_footprint_of_a_part_with_a_longer_suffix():
    known = {"291770230": {}, "662330760": {}}
    assert footprint_id("291770230", known) == "291770230"  # a whole building
    assert footprint_id(291770230, known) == "291770230"
    assert footprint_id("291770230-4", known) == "291770230"
    assert footprint_id("291770230-roof-12", known) == "291770230"  # however many suffixes the scene build adds
    # an id the file does not have: the old rule, one suffix off
    assert footprint_id("s12-0", known) == "s12" and footprint_id("L7-roof-2", known) == "L7-roof"
    assert footprint_id("999", known) == "999"


# ---------------------------------------------------------------- describing footprints


COMPOSITE = {"objectid": 662330760, "source": "dvrpc", "src_id": "205619", "split": False, "height_attr_m": 9.14}
NAMED = {"objectid": 291770230, "source": "microsoft", "src_id": "001e13e5e8bb", "split": True, "height_attr_m": 5.09,
         "osm_id": "relation/2816554", "osm_building": "yes", "osm_amenity": "courthouse",
         "osm_name": "Delaware County Courthouse", "osm_levels": "3"}
CITY = {"objectid": 310603, "address": "905-11 WALNUT ST", "approx_hgt": 161, "max_hgt": 168, "parcel_id_num": "x"}


def test_a_composite_footprint_is_described_by_its_source_and_osm_name():
    assert describe_footprint(COMPOSITE, composite=True) == {
        "source": "dvrpc", "src_id": "205619", "height_attr_m": 9.14, "osm_id": None, "osm_name": None,
        "osm_building": None}
    assert describe_footprint(NAMED, composite=True) == {
        "source": "microsoft", "src_id": "001e13e5e8bb", "height_attr_m": 5.09, "osm_id": "relation/2816554",
        "osm_name": "Delaware County Courthouse", "osm_building": "yes"}
    # no address field exists in the composite, and none is reported
    assert "address" not in describe_footprint(NAMED, composite=True)
    assert footprint_label(describe_footprint(COMPOSITE, True)) == "dvrpc 205619"
    assert footprint_label(describe_footprint(NAMED, True)) == "Delaware County Courthouse"


def test_a_city_footprint_is_described_as_before():
    assert describe_footprint(CITY, composite=False) == {
        "address": "905-11 WALNUT ST", "approx_hgt_ft": 161, "max_hgt_ft": 168}
    assert footprint_label(describe_footprint(CITY, False)) == "905-11 WALNUT ST"


@pytest.mark.parametrize("composite, keys", [
    (True, ["source", "src_id", "height_attr_m", "osm_id", "osm_name", "osm_building"]),
    (False, ["address", "approx_hgt_ft", "max_hgt_ft"]),
])
def test_an_unknown_footprint_is_described_with_nothing(composite, keys):
    for missing in (None, {}):
        described = describe_footprint(missing, composite)
        assert list(described) == keys and set(described.values()) == {None}
        assert footprint_label(described) == "unknown footprint"


# ---------------------------------------------------------------- the report


def _parts(*buildings):
    return {str(b["id"]): b for b in buildings}


def test_report_on_composite_footprints():
    parts = _parts(rect("662330760-0", 0, 0, 10, 12, 9.0), rect("662330760-1", 4, 4, 6, 7, 21.0, z0=9.0),
                   rect(291770230, 100, 0, 130, 30, 17.4),  # a whole building, id as a number
                   rect("s3-0", 200, 0, 210, 10, 6.0), rect("s3-1", 210, 0, 215, 10, 8.0),
                   rect("s9-0", 300, 0, 302, 2, 3.0))
    props = {"662330760": COMPOSITE, "291770230": NAMED}
    report = scan_report("media_borough", parts, props, {"lidar_stadiums": [291770230], "lidar_terrace_parts": 4},
                         {"min_h_m": 18.0, "min_jump_m": 8.0, "max_m2": 40.0}, composite=True)
    assert list(report) == ["area", "parts", "needle_thresholds", "needles", "stadiums",
                            "lidar_fallback_single_height", "lidar_terrace_parts", "structures"]
    assert report["area"] == "media_borough" and report["parts"] == 6
    assert report["needle_thresholds"] == {"min_h_m": 18.0, "min_jump_m": 8.0, "max_m2": 40.0, "min_ratio": 2.0,
                                           "near_m": 3.0}
    assert report["needles"] == [{
        "id": "662330760-1", "h_m": 21.0, "neighbor_max_m": 9.0, "area_m2": 6.0, "local_xy": [5.0, 5.5], "z0_m": 9.0,
        "source": "dvrpc", "src_id": "205619", "height_attr_m": 9.14, "osm_id": None, "osm_name": None,
        "osm_building": None}]
    assert report["stadiums"] == [{"id": 291770230, "source": "microsoft", "src_id": "001e13e5e8bb",
                                   "height_attr_m": 5.09, "osm_id": "relation/2816554",
                                   "osm_name": "Delaware County Courthouse", "osm_building": "yes"}]
    assert report["lidar_fallback_single_height"] is None and report["lidar_terrace_parts"] == 4
    assert report["structures"] == {"count": 2, "top_by_area": [
        {"id": "s3", "h_m": 8.0, "area_m2": 150.0, "local_xy": [207.5, 5.0]},
        {"id": "s9", "h_m": 3.0, "area_m2": 4.0, "local_xy": [301.0, 1.0]}]}
    json.dumps(report)  # everything in it can be written


def test_report_names_a_stack_by_its_top_prism_and_its_footprint():
    parts = _parts(*[{**p, "id": p["id"].replace("9-", "662330760-")} for p in _church()])
    report = scan_report("media_borough", parts, {"662330760": COMPOSITE}, {},
                         {"min_h_m": 18.0, "min_jump_m": 8.0, "max_m2": 40.0, "min_ratio": 1.0}, composite=True)
    assert report["needle_thresholds"]["min_ratio"] == 1.0
    (needle,) = report["needles"]
    assert needle["id"] == "662330760-8" and needle["prisms"] == 3 and needle["h_m"] == 31.0
    assert needle["source"] == "dvrpc" and needle["src_id"] == "205619"  # described from its footprint


def test_report_on_city_footprints_reads_as_it_always_did():
    # The Philadelphia layout: default thresholds, address and heights in feet
    parts = _parts(rect("310603-0", 0, 0, 40, 40, 13.0), rect("310603-9", 40, 10, 42, 13, 51.3),
                   rect("s1459-0", 500, 0, 505, 6, 40.9))
    report = scan_report("south_lidar", parts, {"310603": CITY}, {"lidar_stadiums": [310603, 7]})
    assert report["needle_thresholds"] == {"min_h_m": 40.0, "min_jump_m": 20.0, "max_m2": 40.0, "min_ratio": 2.0,
                                           "near_m": 3.0}
    walnut, crane = report["needles"]
    assert walnut == {"id": "310603-9", "h_m": 51.3, "neighbor_max_m": 13.0, "area_m2": 6.0, "local_xy": [41.0, 11.5],
                      "address": "905-11 WALNUT ST", "approx_hgt_ft": 161, "max_hgt_ft": 168}
    # a structure has no footprint: described with nothing, as before
    assert crane["id"] == "s1459-0" and (crane["address"], crane["approx_hgt_ft"], crane["max_hgt_ft"]) == (None,) * 3
    assert report["stadiums"] == [
        {"id": 310603, "address": "905-11 WALNUT ST", "approx_hgt_ft": 161, "max_hgt_ft": 168},
        {"id": 7, "address": None, "approx_hgt_ft": None, "max_hgt_ft": None}]


# ---------------------------------------------------------------- scripts/18_qa_scan.py


def _run_scan(tmp_path, monkeypatch, cfg, footprint_file, features, buildings, scene_qa=None):
    """Lay out one area under tmp_path the way the scene build leaves it and
    run the script's main(). Returns (the report it wrote, what it printed
    is left to capsys)."""
    name = cfg["name"]
    processed, raw = tmp_path / "data" / "processed", tmp_path / "data" / "raw"
    processed.mkdir(parents=True)
    raw.mkdir(parents=True)
    (processed / f"{name}_scene.json").write_text(json.dumps({"buildings": buildings}))
    (processed / f"{name}_qa.json").write_text(json.dumps(scene_qa or {}))
    (tmp_path / footprint_file).write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": None, "properties": p} for p in features]}))
    spec = importlib.util.spec_from_file_location("qa_scan_script", REPO_ROOT / "scripts" / "18_qa_scan.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script, "load_config", lambda: cfg)
    monkeypatch.setattr(script, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(script, "area_dir", lambda c, *parts: tmp_path.joinpath("output", c["name"], *parts))
    monkeypatch.setattr(scenes, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(footprints, "PROCESSED", processed)
    monkeypatch.setattr(sources, "RAW", raw)
    script.main()
    return json.loads((tmp_path / "output" / name / "qa_scan.json").read_text())


BUILDINGS = [rect("662330760-0", 0, 0, 10, 12, 9.0), rect("662330760-1", 4, 4, 6, 7, 21.0, z0=9.0),
             rect(291770230, 100, 0, 130, 30, 17.4)]


def test_script_reads_the_composite_and_the_configs_thresholds(tmp_path, monkeypatch, capsys):
    # Media: "footprints" in the config, so the footprint file is the
    # composite in data/processed. The script used to open
    # data/raw/<area>_buildings.geojson, which no Media script writes
    cfg = {"name": "t", "footprints": {"sources": ["microsoft", "dvrpc"]},
           "qa": {"needle_min_h_m": 18, "needle_min_jump_m": 8}}
    report = _run_scan(tmp_path, monkeypatch, cfg, "data/processed/t_buildings.geojson", [COMPOSITE, NAMED], BUILDINGS,
                       {"lidar_stadiums": [], "lidar_fallback_single_height": 3})
    assert not (tmp_path / "data" / "raw" / "t_buildings.geojson").exists()
    assert report["needle_thresholds"] == {"min_h_m": 18.0, "min_jump_m": 8.0, "max_m2": 40.0, "min_ratio": 2.0,
                                           "near_m": 3.0}
    (needle,) = report["needles"]
    assert needle["id"] == "662330760-1" and needle["source"] == "dvrpc" and needle["src_id"] == "205619"
    assert needle["z0_m"] == 9.0 and "address" not in needle
    said = capsys.readouterr().out
    assert ("3 parts; 1 needle(s) (under 40 m², 18 m or taller, 8 m over what is around and more than 2 times "
            "as tall)") in said
    # a part by itself is a needle of one prism: nothing is said of prisms
    assert "needle 662330760-1 dvrpc 205619: 21.0 m beside 9.0 m, 6.0 m²\n" in said and "3 LiDAR fallbacks" in said


def test_script_without_a_qa_block_uses_the_defaults(tmp_path, monkeypatch, capsys):
    cfg = {"name": "t", "footprints": {"sources": ["microsoft"]}}
    report = _run_scan(tmp_path, monkeypatch, cfg, "data/processed/t_buildings.geojson", [COMPOSITE, NAMED], BUILDINGS)
    assert report["needles"] == [] and report["needle_thresholds"]["min_h_m"] == 40.0  # 21 m is no needle downtown
    assert ("0 needle(s) (under 40 m², 40 m or taller, 20 m over what is around and more than 2 times as tall)"
            in capsys.readouterr().out)


def test_script_prints_the_ratio_it_scanned_with_and_the_prisms_of_a_stack(tmp_path, monkeypatch, capsys):
    # The summary named three of the four thresholds, and a steeple of three prisms read like one sliver:
    # whoever checks a hit against the aerial is told what was judged
    cfg = {"name": "t", "footprints": {"sources": ["microsoft"]},
           "qa": {"needle_min_h_m": 18, "needle_min_jump_m": 8, "needle_min_ratio": 1.5}}
    church = [dict(p, id=str(p["id"]).replace("9-", "662330760-")) for p in _church()]
    report = _run_scan(tmp_path, monkeypatch, cfg, "data/processed/t_buildings.geojson", [COMPOSITE], church)
    (needle,) = report["needles"]
    assert needle["prisms"] == 3 and report["needle_thresholds"]["min_ratio"] == 1.5
    said = capsys.readouterr().out
    assert "(under 40 m², 18 m or taller, 8 m over what is around and more than 1.5 times as tall)" in said
    assert "needle 662330760-8 dvrpc 205619: 31.0 m beside 14.0 m, 16.0 m², a stack of 3 prisms\n" in said


def test_script_says_when_the_ratio_is_switched_off(tmp_path, monkeypatch, capsys):
    cfg = {"name": "t", "footprints": {"sources": ["microsoft"]},
           "qa": {"needle_min_h_m": 18, "needle_min_jump_m": 8, "needle_min_ratio": 1}}
    _run_scan(tmp_path, monkeypatch, cfg, "data/processed/t_buildings.geojson", [COMPOSITE, NAMED], BUILDINGS)
    assert "(under 40 m², 18 m or taller, 8 m over what is around; no ratio asked)" in capsys.readouterr().out


def test_script_still_reads_a_single_downloaded_layer(tmp_path, monkeypatch, capsys):
    # A config without "footprints" (the Philadelphia ones): data/raw/<area>_buildings.geojson,
    # described by address and the City's heights
    buildings = [rect("310603-0", 0, 0, 40, 40, 13.0), rect("310603-9", 40, 10, 42, 13, 51.3)]
    report = _run_scan(tmp_path, monkeypatch, {"name": "t"}, "data/raw/t_buildings.geojson", [CITY], buildings,
                       {"lidar_stadiums": [310603]})
    (needle,) = report["needles"]
    assert (needle["address"], needle["approx_hgt_ft"], needle["max_hgt_ft"]) == ("905-11 WALNUT ST", 161, 168)
    assert "source" not in needle and report["stadiums"][0]["address"] == "905-11 WALNUT ST"
    said = capsys.readouterr().out
    assert "needle 310603-9 905-11 WALNUT ST: 51.3 m beside 13.0 m, 6.0 m²" in said
    assert "stadiums: 905-11 WALNUT ST" in said


def test_script_refuses_a_misspelled_threshold_before_writing_anything(tmp_path, monkeypatch):
    cfg = {"name": "t", "footprints": {}, "qa": {"needle_min_height_m": 18}}
    with pytest.raises(ValueError, match="unknown needle settings"):
        _run_scan(tmp_path, monkeypatch, cfg, "data/processed/t_buildings.geojson", [COMPOSITE], BUILDINGS)
    assert not (tmp_path / "output").exists()
