"""Stepped building parts from a LiDAR height grid (synthetic shapes)."""

import numpy as np
import pytest
from shapely.geometry import Point, Polygon, box, shape

from pixelmedia.lidar import building_parts, tier_step

RES = 0.5
SIZE = 600  # grid cells: 300 m square, local meters from -150 to +150
ORIGIN = (-150.0, 150.0)  # west edge, north edge


def grid_coords():
    c = (np.arange(SIZE) + 0.5) * RES
    e = ORIGIN[0] + c
    n = ORIGIN[1] - c
    return np.meshgrid(e, n)  # E varies along columns, N along rows (north at row 0)


def parts_union(parts):
    from shapely.ops import unary_union

    return unary_union([Polygon(p[0], p[1:]) for part in parts for p in part["polys"]])


def test_tier_step_scales_with_height():
    assert tier_step(10) == 2.0
    assert tier_step(150) == pytest.approx(9.0)


def test_dome_becomes_nested_terraces():
    E, N = grid_coords()
    r = np.hypot(E, N)
    R = 20.0
    ndsm = np.where(r < R, 30 * np.sqrt(np.clip(1 - (r / R) ** 2, 0, 1)), 0.0)
    parts = building_parts(Point(0, 0).buffer(R), ndsm, ORIGIN, RES)
    heights = sorted({p["h"] for p in parts})
    assert len(heights) >= 4, heights
    assert max(heights) == pytest.approx(30, abs=2.5)
    # Higher terraces sit inside lower ones: the tallest part is near the center
    top = max(parts, key=lambda p: p["h"])
    assert Polygon(top["polys"][0][0]).distance(Point(0, 0)) < 5


def test_stadium_field_stays_open_and_stands_form_a_ring():
    E, N = grid_coords()
    r = np.hypot(E, N)
    ndsm = np.where(r < 40, 0.3, np.where(r < 95, np.interp(r, [45, 95], [2, 30]), 0.0))
    parts = building_parts(Point(0, 0).buffer(100), ndsm, ORIGIN, RES)
    u = parts_union(parts)
    assert not u.contains(Point(0, 0)), "the field must be open ground"
    assert u.contains(Point(70, 0)) and u.contains(Point(0, -70)), "the stands must be built"
    assert max(p["h"] for p in parts) == pytest.approx(30, abs=3)


def test_tower_on_a_base_becomes_a_tall_thin_part():
    E, N = grid_coords()
    ndsm = np.where((abs(E) < 20) & (abs(N) < 20), 15.0, 0.0)
    ndsm = np.where((abs(E) < 4) & (abs(N) < 4), 150.0, ndsm)
    parts = building_parts(box(-20, -20, 20, 20), ndsm, ORIGIN, RES)
    tall = [p for p in parts if p["h"] > 140]
    assert tall, parts
    area = parts_union(tall).area
    assert 30 < area < 90, area  # about 8 x 8 m, less the 0.5 m inset
    assert any(abs(p["h"] - 15) < 2 for p in parts)


def test_isolated_spikes_do_not_become_parts():
    E, N = grid_coords()
    ndsm = np.where((abs(E) < 30) & (abs(N) < 30), 12.0, 0.0)
    rng = np.random.default_rng(0)
    for _ in range(40):  # single-cell spikes, like antennas or stray returns
        i, j = rng.integers(250, 350, 2)
        ndsm[i, j] = 60.0
    parts = building_parts(box(-30, -30, 30, 30), ndsm, ORIGIN, RES)
    assert all(p["h"] < 20 for p in parts), sorted(p["h"] for p in parts)
    for p in parts:
        assert Polygon(p["polys"][0][0], p["polys"][0][1:]).area >= 6.0


def test_no_coverage_returns_none():
    ndsm = np.full((SIZE, SIZE), np.nan)
    assert building_parts(box(-10, -10, 10, 10), ndsm, ORIGIN, RES) is None


def _write_las(path, x, y, z, cls):
    import laspy

    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = [0.01, 0.01, 0.01]
    header.offsets = [float(np.min(x)), float(np.min(y)), 0.0]
    las = laspy.LasData(header)
    las.x, las.y, las.z = x, y, z
    las.classification = cls
    las.write(path)


def test_dsm_from_las_grids_max_and_ground_and_ignores_outside_points(tmp_path):
    from pyproj import Transformer

    from pixelmedia.lidar import LAS_CRS, US_FT_TO_M, dsm_from_las
    from pixelmedia.projection import LocalFrame

    bbox = [-75.1650, 39.9515, -75.1620, 39.9530]
    frame = LocalFrame(bbox)
    to_sp = Transformer.from_crs("EPSG:4326", LAS_CRS, always_xy=True)
    # Two points in the same cell at local (0, 0): roof 100 ft and 50 ft;
    # one ground point at local (5, 0); one point far outside the area
    lon, lat = frame.to_wgs84([0.1, 0.2, 5.1, 2000.0], [0.1, 0.2, 0.1, 2000.0])
    x, y = to_sp.transform(lon, lat)
    z = np.array([100.0, 50.0, 30.0, 999.0])
    cls = np.array([1, 1, 2, 1], dtype=np.uint8)
    inside = tmp_path / "inside.las"
    _write_las(inside, np.asarray(x), np.asarray(y), z, cls)
    # A tile whose points all fall outside the area must not break gridding
    lon2, lat2 = frame.to_wgs84([3000.0, 3001.0], [3000.0, 3001.0])
    x2, y2 = to_sp.transform(lon2, lat2)
    outside = tmp_path / "outside.las"
    _write_las(outside, np.asarray(x2), np.asarray(y2), np.array([10.0, 20.0]), np.array([1, 2], dtype=np.uint8))

    dsm, ground, origin = dsm_from_las([outside, inside], frame, (-10, -10, 10, 10), 0.5)
    col, row = int((0.1 - origin[0]) / 0.5), int((origin[1] - 0.1) / 0.5)
    assert dsm[row, col] == pytest.approx(100 * US_FT_TO_M, abs=0.02)
    gcol = int((5.1 - origin[0]) / 0.5)
    assert ground[row, gcol] == pytest.approx(30 * US_FT_TO_M, abs=0.02)
    assert np.nanmax(dsm) < 999 * US_FT_TO_M  # the far point was ignored


def test_noise_above_the_city_ceiling_is_dropped_and_filled():
    # Real case: ~1,200 class-1 returns 80-110 m above the Ritz-Carlton
    # residences roof, all from one flight line. The footprint's L&I
    # max_hgt is the ceiling; cells above it are noise, refilled from the roof
    E, N = grid_coords()
    ndsm = np.where((abs(E) < 15) & (abs(N) < 15), 150.0, 0.0)
    ndsm = np.where((abs(E - 3) < 3) & (abs(N - 3) < 3), 260.0, ndsm)  # 36 m² blob
    parts = building_parts(box(-15, -15, 15, 15), ndsm, ORIGIN, RES, ceiling=160.0)
    assert max(p["h"] for p in parts) < 163, sorted(p["h"] for p in parts)
    u = parts_union(parts)
    assert u.contains(Point(3, 3)), "noise cells are refilled, not left as a hole"
    tall = [p for p in parts if p["h"] > 140]
    assert parts_union(tall).area > 0.9 * 29 * 29


def test_ceiling_keeps_real_shapes_below_it():
    E, N = grid_coords()
    ndsm = np.where((abs(E) < 20) & (abs(N) < 20), 15.0, 0.0)
    ndsm = np.where((abs(E) < 4) & (abs(N) < 4), 150.0, ndsm)
    with_ceiling = building_parts(box(-20, -20, 20, 20), ndsm, ORIGIN, RES, ceiling=152.0)
    assert with_ceiling == building_parts(box(-20, -20, 20, 20), ndsm, ORIGIN, RES)


def test_small_spike_far_above_its_roof_is_dropped_even_under_the_ceiling():
    # Real case: City Hall's ceiling is 170 m (the tower), so a 19 m² cluster
    # of stray returns at 150 m on the ~50 m east wing passed the ceiling and
    # rendered as a needle spire. A real tower in the same footprint stays
    E, N = grid_coords()
    ndsm = np.where((abs(E) < 60) & (abs(N) < 60), 50.0, 0.0)
    ndsm = np.where((abs(E + 30) < 10) & (abs(N + 30) < 10), 150.0, ndsm)  # real tower, 400 m²
    ndsm = np.where((abs(E - 35) < 2.25) & (abs(N - 30) < 2.25), 150.0, ndsm)  # spike, ~20 m²
    parts = building_parts(box(-60, -60, 60, 60), ndsm, ORIGIN, RES, ceiling=170.0)
    tall = parts_union([p for p in parts if p["h"] > 100])
    assert tall.contains(Point(-30, -30)), "the real tower is kept"
    assert not tall.intersects(Point(35, 30).buffer(3)), "the spike is flattened into the roof"
    assert parts_union(parts).contains(Point(35, 30)), "and filled, not left as a hole"


def test_tapered_steeple_is_kept():
    # Real steeples taper: Independence Hall's runs continuously from its
    # tower body (~25-30 m) to ~42 m. Each step up is small, so a steeple
    # isn't a spike even with no City record
    E, N = grid_coords()
    ndsm = np.where((abs(E) < 20) & (abs(N) < 8), 15.0, 0.0)  # nave
    ndsm = np.where((abs(E - 12) < 4) & (abs(N) < 4), 30.0, ndsm)  # tower, 64 m²
    ndsm = np.where((abs(E - 12) < 2) & (abs(N) < 2), 42.0, ndsm)  # belfry, 16 m²
    ndsm = np.where((abs(E - 12) < 1) & (abs(N) < 1), 52.0, ndsm)  # spire, 4 m²
    parts = building_parts(box(-20, -8, 20, 8), ndsm, ORIGIN, RES)
    assert any(p["h"] > 40 for p in parts), sorted(p["h"] for p in parts)
    assert any(25 < p["h"] < 35 for p in parts)


def test_spike_matching_an_inflated_city_record_is_still_dropped():
    # Real case: 226-30 N 2nd St, an 18 m rowhouse block with max_hgt 203 ft
    # (62 m). The City's max_hgt is its highest LiDAR return, so the same
    # stray cluster set it; matching the record proves nothing. The 2024
    # aerial shows no tower and no shadow
    E, N = grid_coords()
    ndsm = np.where((abs(E) < 15) & (abs(N) < 10), 18.0, 0.0)
    ndsm = np.where((abs(E - 5) < 2) & (abs(N) < 2), 62.0, ndsm)  # 16 m²
    parts = building_parts(box(-15, -10, 15, 10), ndsm, ORIGIN, RES, ceiling=62.0)
    assert max(p["h"] for p in parts) < 25, sorted(p["h"] for p in parts)


def test_cityhall_downtown_grid_has_no_stray_spire():
    # Real data: City Hall (footprint 489522) cut from the downtown_lidar grid.
    # The atlas grid flattened both wing clusters, but on the downtown grid's
    # cell alignment the west one (145.7 m, 8.9 m², ~60 m from the tower)
    # survived. Only the tower may rise above 100 m; William Penn stays
    from pathlib import Path

    from shapely import wkt

    z = np.load(Path(__file__).parent / "fixtures" / "cityhall_downtown_grid.npz")
    fp = wkt.loads(str(z["footprint_wkt"]))
    parts = building_parts(fp, z["dsm"], tuple(z["origin"]), RES, base=float(z["base"]), ceiling=float(z["ceiling"]))
    top = max(parts, key=lambda p: p["h"])
    assert top["h"] == pytest.approx(167, abs=3)
    tower = Polygon(top["polys"][0][0]).centroid
    far_tall = [(p["h"], Polygon(p["polys"][0][0]).centroid.distance(tower)) for p in parts
                if p["h"] > 100 and Polygon(p["polys"][0][0]).centroid.distance(tower) > 25]
    assert not far_tall, far_tall


def test_separate_regions_in_one_tier_keep_their_own_heights():
    # Two blocks at 140 m and 148 m fall in the same tier (step 12 m under a
    # 200 m tower); each part must carry its own measured height, not the
    # tier-wide median (why both City Hall spikes read exactly 150.35 m)
    E, N = grid_coords()
    ndsm = np.where((abs(E) < 40) & (abs(N) < 15), 20.0, 0.0)
    ndsm = np.where((abs(E + 25) < 5) & (abs(N) < 5), 140.0, ndsm)
    ndsm = np.where((abs(E) < 5) & (abs(N) < 5), 148.0, ndsm)
    ndsm = np.where((abs(E - 25) < 5) & (abs(N) < 5), 200.0, ndsm)
    parts = building_parts(box(-40, -15, 40, 15), ndsm, ORIGIN, RES)

    def h_at(x):
        return max(p["h"] for p in parts if any(Polygon(r[0], r[1:]).contains(Point(x, 0)) for r in p["polys"]))

    assert h_at(-25) == pytest.approx(140, abs=1)
    assert h_at(0) == pytest.approx(148, abs=1)


def test_statue_confirmed_by_city_record_is_kept():
    # William Penn: ~2 x 2 m at 167 m on City Hall's ~150 m tower top. The
    # LiDAR has it, but the median filter and 6 m² speck merge erased it.
    # The City record (170 m) confirms it, so it stays
    E, N = grid_coords()
    ndsm = np.where((abs(E) < 10) & (abs(N) < 10), 150.0, 0.0)
    ndsm = np.where((abs(E) < 1) & (abs(N) < 1), 167.0, ndsm)
    parts = building_parts(box(-10, -10, 10, 10), ndsm, ORIGIN, RES, ceiling=170.0)
    assert max(p["h"] for p in parts) >= 165, sorted(p["h"] for p in parts)


def test_small_tall_region_without_a_record_still_merges():
    # Without a City record nothing confirms the cluster, so stray points can't
    # become parts on their own
    E, N = grid_coords()
    ndsm = np.where((abs(E) < 10) & (abs(N) < 10), 150.0, 0.0)
    ndsm = np.where((abs(E) < 1) & (abs(N) < 1), 167.0, ndsm)
    parts = building_parts(box(-10, -10, 10, 10), ndsm, ORIGIN, RES)
    assert max(p["h"] for p in parts) < 155


def test_spike_is_dropped_when_the_building_has_no_city_record():
    # Real case: footprint 545892 next to the Cathedral Basilica has no City
    # height; two 7 m² clusters at 160-180 m on its 74 m roof drew as spires.
    # With no record, nothing confirms a spire, so the spike rule still applies
    E, N = grid_coords()
    ndsm = np.where((abs(E) < 20) & (abs(N) < 20), 74.0, 0.0)
    ndsm = np.where((abs(E - 8) < 1.5) & (abs(N - 8) < 1.5), 179.0, ndsm)  # 9 m²
    ndsm = np.where((abs(E + 8) < 1.5) & (abs(N + 8) < 1.5), 160.0, ndsm)
    parts = building_parts(box(-20, -20, 20, 20), ndsm, ORIGIN, RES)
    assert max(p["h"] for p in parts) < 80, sorted(p["h"] for p in parts)
    u = parts_union(parts)
    assert u.contains(Point(8, 8)) and u.contains(Point(-8, -8)), "filled, not holes"


def test_region_matching_the_typical_city_height_is_kept():
    # Real case: 1224 Chestnut St, typical height (approx_hgt) 134 ft / 41 m;
    # a 25 m² part at 41.5 m stands over 17 m surroundings. approx_hgt is the
    # City's typical height, which stray returns don't move (unlike max_hgt,
    # the highest return), so a region at that height is the building itself.
    # Same for the Linc's canopy pieces (typical 55 m) on near-ground cells
    E, N = grid_coords()
    ndsm = np.where((abs(E) < 15) & (abs(N) < 10), 17.0, 0.0)
    ndsm = np.where((abs(E - 5) < 2.5) & (abs(N) < 2.5), 41.5, ndsm)  # 25 m²
    parts = building_parts(box(-15, -10, 15, 10), ndsm, ORIGIN, RES, ceiling=42.4, typical=40.8)
    assert any(p["h"] > 38 for p in parts), sorted(p["h"] for p in parts)
    # The same region over a building whose typical height is the low roof is a spike
    parts = building_parts(box(-15, -10, 15, 10), ndsm, ORIGIN, RES, ceiling=42.4, typical=17.0)
    assert max(p["h"] for p in parts) < 25


def test_franklin_field_upper_deck_keeps_its_cascade_and_open_field():
    # Real data: Franklin Field (footprint 106422), ~1.2 ha. Two bugs:
    # 1. The base came from ground in a ring outside the footprint, which
    #    dips into the rail cut to the east: base 7.0 m vs. the field at
    #    ~11.7 m, so the field drew as a 4.7 m slab and every part sat 4.7 m
    #    high. A stadium has ground returns of its own (the field), and they
    #    give the true base.
    # 2. LiDAR shows the upper deck rising in rows from ~15 m to ~25 m above
    #    the field, but the 60-part cap coarsened the tiers until those rows
    #    vanished (parts jumped 10.9 -> 19.6 m) and the stand drew as a
    #    flat-roofed building. The cap stops small buildings fragmenting; it
    #    shouldn't flatten a stadium's seating.
    from pathlib import Path

    from shapely import wkt

    from pixelmedia.lidar import footprint_base

    z = np.load(Path(__file__).parent / "fixtures" / "franklinfield_grid.npz")
    fp = wkt.loads(str(z["footprint_wkt"]))
    origin = tuple(z["origin"])
    base = footprint_base(fp, z["ground"], origin, RES)
    parts = building_parts(fp, z["dsm"], origin, RES, base=base,
                           ceiling=float(z["ceiling"]), typical=float(z["typical"]))
    assert not parts_union(parts).contains(Point(*z["field_center"])), "the field is open ground"
    deck = sorted({round(p["h"]) for p in parts if 13 <= p["h"] <= 27})
    assert len(deck) >= 5, deck
    assert any(13 <= p["h"] <= 17 for p in parts), "the upper deck's front rows"


def _rect(x0, y0, x1, y1, h):
    return {"h": h, "polys": [[[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]]}


def test_seating_rows_are_terraces():
    # Franklin Field's upper deck: 2 m steps, each row a ~3 m strip. The
    # faces between rows are seat risers, not façades, so they shouldn't get
    # the brick wall tint (the drawing turned them into brick with windows)
    from pixelmedia.lidar import terrace_parts

    rows = [_rect(0, 3 * k, 100, 3 * k + 3, 14 + 2 * k) for k in range(6)]  # 14..24 m
    assert terrace_parts(rows) == {1, 2, 3, 4}  # the front row and the rim are not mid-cascade


def test_tower_setbacks_and_main_roofs_are_not_terraces():
    from pixelmedia.lidar import terrace_parts

    # A tower with 9 m setbacks (steps too big for seats)
    tower = [_rect(0, 0, 40, 40, 100), _rect(5, 5, 35, 35, 109), _rect(10, 10, 30, 30, 118)]
    assert terrace_parts(tower) == set()
    # A main roof between a 2 m penthouse and a 3 m-lower wing: not a strip
    block = [_rect(0, 0, 30, 30, 20), _rect(10, 10, 16, 16, 22.5), _rect(30, 0, 40, 30, 17)]
    assert terrace_parts(block) == set()


def test_only_footprints_around_a_field_are_stadiums():
    # Seating-row coloring applies only to footprints that wrap a playing
    # field. A pitched roof drawn in 2 m tiers looks just like a seating
    # cascade (163 ordinary buildings matched), but no ordinary building
    # encloses ~5,000 m² of open ground; a football field alone is ~5,350 m²
    from shapely.geometry import Point, box

    from pixelmedia.lidar import encloses_field

    horseshoe = box(-100, -60, 100, 60).difference(box(-80, -40, 120, 40))  # Franklin Field-like, open at one end
    assert encloses_field(horseshoe)
    bowl = Point(0, 0).buffer(110).difference(Point(0, 0).buffer(70))  # the Linc-like ring
    assert encloses_field(bowl)
    u_building = box(0, 0, 60, 40).difference(box(15, 10, 45, 40))  # U with a 900 m² courtyard
    assert not encloses_field(u_building)
    assert not encloses_field(box(0, 0, 100, 30))  # a long warehouse


def _fixture_parts(name):
    from pathlib import Path

    from shapely import wkt

    from pixelmedia.lidar import footprint_base

    z = np.load(Path(__file__).parent / "fixtures" / name)
    fp = wkt.loads(str(z["footprint_wkt"]))
    origin = tuple(z["origin"])
    base = footprint_base(fp, z["ground"], origin, RES)
    parts = building_parts(fp, z["dsm"], origin, RES, base=base,
                           ceiling=float(z["ceiling"]), typical=float(z["typical"]))
    return fp, parts


def test_penn_quad_is_not_a_stadium_but_franklin_field_is():
    # Real data: Penn's Quadrangle (3600 Spruce St) wraps lawns over
    # 5,000 m², so it passed the field test, and two pitched-roof strips were
    # colored as seat risers: its brick east wing drew gray and striped
    # (downtown_lidar v3). A seating bowl has dozens of rows (Franklin Field
    # 32, the Linc 42, CBP 34); the Quad has 2
    from pixelmedia.lidar import stand_terraces

    fp, parts = _fixture_parts("penn_quad_grid.npz")
    assert stand_terraces(fp, parts) == set()
    fp, parts = _fixture_parts("franklinfield_grid.npz")
    assert len(stand_terraces(fp, parts)) >= 10


# --- LiDAR structures: ships, cranes, containers (objects with no footprint) ---

def _struct_grids():
    """Class-1 surface (structures and trees) over flat ground at 0 m."""
    struct = np.full((SIZE, SIZE), np.nan)
    ground = np.zeros((SIZE, SIZE))
    return struct, ground


def test_flat_container_block_becomes_a_structure():
    # Packer Ave terminal: container stacks ~4 m, flat (roughness ~0.02),
    # with no L&I footprint, so they rendered as flat photo texture and the
    # model drew the aerial's container sides as little brick buildings
    from pixelmedia.lidar import structures

    E, N = grid_coords()
    struct, ground = _struct_grids()
    struct[(abs(E) < 15) & (abs(N) < 6)] = 4.0  # 360 m²
    parts = structures(struct, ground, ORIGIN, RES, footprints=[])
    assert parts and all(3 < p["h"] < 5 for p in parts)
    assert parts_union(parts).contains(Point(0, 0))


def test_tree_canopy_is_not_a_structure():
    # Washington Square: canopy roughness 1.4-1.9 vs. 0.02-0.06 for
    # containers, ships and roofs. Trees are drawn from the tree inventory
    from pixelmedia.lidar import structures

    E, N = grid_coords()
    struct, ground = _struct_grids()
    rng = np.random.default_rng(1)
    canopy = (abs(E) < 20) & (abs(N) < 20)
    struct[canopy] = rng.uniform(8, 18, canopy.sum())
    assert structures(struct, ground, ORIGIN, RES, footprints=[]) == []


def test_vehicle_sized_object_is_ignored():
    from pixelmedia.lidar import structures

    E, N = grid_coords()
    struct, ground = _struct_grids()
    struct[(abs(E) < 6) & (abs(N) < 1.25)] = 3.5  # a 30 m² bus
    assert structures(struct, ground, ORIGIN, RES, footprints=[]) == []


def test_structures_stay_off_footprints():
    # A building's own returns belong to its footprint parts, not a structure
    from pixelmedia.lidar import structures

    E, N = grid_coords()
    struct, ground = _struct_grids()
    struct[(abs(E) < 30) & (abs(N) < 10)] = 12.0
    fp = box(-30, -10, 0, 10)
    parts = structures(struct, ground, ORIGIN, RES, footprints=[fp])
    u = parts_union(parts)
    assert not u.intersects(fp.buffer(1.0)), "nothing within 1.5 m of the footprint"
    assert u.contains(Point(15, 0))


def test_ship_over_water_is_a_structure():
    # Navy Yard basin: no ground returns on water, so the base comes from the
    # water level; a ship's hull and superstructure step up from it
    from pixelmedia.lidar import structures

    E, N = grid_coords()
    struct, ground = _struct_grids()
    ground[:] = np.nan  # all water
    hull = (abs(E) < 60) & (abs(N) < 9)
    struct[hull] = 9.0
    struct[(abs(E - 10) < 8) & (abs(N) < 6)] = 24.0  # superstructure
    parts = structures(struct, ground, ORIGIN, RES, footprints=[], water_level=0.0)
    assert any(20 < p["h"] < 26 for p in parts)
    assert parts_union(parts).contains(Point(-40, 0))


def test_structures_skip_masked_highways():
    # I-95's decks are mostly class 1, not bridge class 17 (one ramp: 186,515
    # class-1 points vs. 12 class-17), so they came through as structures.
    # The City street centerlines (CLASS 1 expressway, 9/10 ramps), buffered,
    # mask them out
    from pixelmedia.lidar import structures

    E, N = grid_coords()
    struct, ground = _struct_grids()
    struct[(abs(N) < 8) & (abs(E) < 140)] = 12.0  # a 280 m viaduct deck
    struct[(abs(E - 60) < 10) & (abs(N - 60) < 6)] = 4.0  # a container block
    deck = box(-140, -8, 140, 8)
    parts = structures(struct, ground, ORIGIN, RES, footprints=[], exclude=[deck.buffer(2)])
    u = parts_union(parts)
    assert not u.intersects(deck), "no structure on the masked deck"
    assert u.contains(Point(60, 60)), "the container block is kept"


def test_photo_must_agree_a_structure_is_there():
    # The LiDAR (2022) and the aerial (2024) disagree where things moved: a
    # ship moored in 2022 is gone in 2024, and container stacks shift. Keep a
    # structure only if the photo shows something there
    from pixelmedia.lidar import photo_agrees

    rng = np.random.default_rng(0)
    water = np.tile(np.array([62, 78, 70], np.uint8), (400, 1)) + rng.integers(0, 4, (400, 3)).astype(np.uint8)
    pavement = np.tile(np.array([128, 126, 122], np.uint8), (400, 1)) + rng.integers(0, 5, (400, 3)).astype(np.uint8)
    ship = rng.integers(60, 230, (400, 3)).astype(np.uint8)  # decks, superstructure, shadows
    containers = np.concatenate([np.tile(c, (100, 1)) for c in ([170, 60, 50], [40, 80, 150], [220, 220, 215], [90, 110, 60])]).astype(np.uint8)
    assert not photo_agrees(water, over_water=True)
    assert photo_agrees(ship, over_water=True)
    assert not photo_agrees(pavement, over_water=False)
    assert photo_agrees(containers, over_water=False)


def _north_fixture(name):
    """Real-data window from the north_lidar grid (heights stored as int16
    multiples of unit_m above offset_m; -32768 = no return)."""
    from pathlib import Path

    from shapely import wkt

    z = np.load(Path(__file__).parent / "fixtures" / f"{name}.npz")

    def grid(q):
        return np.where(q == -32768, np.nan, q.astype(np.float32) * float(z["unit_m"]) + float(z["offset_m"]))

    return (grid(z["struct_q"]), grid(z["ground_q"]), tuple(z["origin"]),
            [wkt.loads(str(s)) for s in z["footprints"]], wkt.loads(str(z["region"])))


def _structure_cover(name):
    from pixelmedia.lidar import structures

    struct, ground, origin, fps, region = _north_fixture(name)
    parts = structures(struct, ground, origin, RES, fps, water_level=0.0)
    return (parts_union(parts).intersection(region).area / region.area) if parts else 0.0


@pytest.mark.parametrize("name", ["north_cemetery_trees", "north_roadside_trees", "north_field_ring_trees"])
def test_tree_clusters_that_pass_the_roughness_test_are_not_structures(name):
    # North Philly: tree clusters in a cemetery near Laurel Hill, along an
    # elevated roadway's edge, and ringing a dirt field came through as
    # 7-16 m "structures" (1,500-2,100 m²). Their cells that pass the
    # flatness test are locally flat, but they're scattered fragments
    assert _structure_cover(name) < 0.1


@pytest.mark.parametrize("name", ["north_reservoir_tank", "north_flat_roof"])
def test_solid_structures_without_footprints_are_kept(name):
    # East Park Reservoir's covered tanks (~11 m, ~12,000 m² each) and a
    # flat-roofed building at 39.9934, -75.1353, neither in the footprint layer
    assert _structure_cover(name) > 0.5
