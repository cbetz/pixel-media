"""pixelmedia.trees: every tree from the LiDAR canopy.

The tests build a small leaf-off scene by hand: flat ground with ground
returns, bare crowns (a speckle of branch returns at several heights with
the ground showing through), a gabled house, a pole with its wires, a
solid tent, a road, a viaduct. The scene uses no random numbers: the
speckle is a hash of the cell index, so it is the same on every machine.
One test reads Media's real data and skips when it is not there."""

import json

import numpy as np
import pytest
from shapely.geometry import Point, box

from pixelmedia import landcover, lidar, sources, trees

RES = 0.5
ROWS = COLS = 280  # 140 m x 140 m
ORIGIN = (0.0, ROWS * RES)  # west edge, north edge
GROUND = 50.0


def _centers():
    east = ORIGIN[0] + (np.arange(COLS) + 0.5) * RES
    north = ORIGIN[1] - (np.arange(ROWS) + 0.5) * RES
    return np.meshgrid(east, north)


def _hash(salt=0):
    """A fixed pseudo-random number in 0..99 per cell."""
    r, c = np.indices((ROWS, COLS))
    return ((r * 73856093) ^ (c * 19349663) ^ (salt * 83492791)) % 100


class Scene:
    def __init__(self):
        self.ground = np.full((ROWS, COLS), GROUND, dtype=np.float32)
        self.dsm = self.ground.copy()
        self.low = np.full((ROWS, COLS), np.nan, dtype=np.float32)
        self.classes = np.full((ROWS, COLS), landcover.LOW_VEGETATION, dtype=np.uint8)
        self.is_solid = np.zeros((ROWS, COLS), dtype=bool)
        self.e, self.n = _centers()

    def tree(self, e, n, radius, height, canopy=True, density=60):
        """A bare crown: a dome of branch returns in `density` percent of
        its cells, most of them with a lower return too, ground returns
        under three cells in four. canopy: the land cover shows it, half a
        meter to the south-east like the real one."""
        d = np.hypot(self.e - e, self.n - n)
        crown = d <= radius
        returns = crown & (_hash(1) < density)
        top = height * np.maximum(np.sqrt(np.clip(1 - (d / radius) ** 2, 0, 1)), 0.5) - 0.02 * _hash(2)
        lower = np.maximum(top - 1.5 - 0.04 * _hash(3), 1.0)
        over_roof = returns & self.is_solid  # there the roof stays the lowest return, and nothing is below it
        self.dsm[over_roof] = np.maximum(self.dsm[over_roof], GROUND + top[over_roof])
        returns &= ~self.is_solid
        self.dsm[returns] = GROUND + top[returns]
        self.low[returns] = GROUND + np.where(_hash(4) < 70, lower, top)[returns]
        self.ground[returns & (_hash(5) < 25)] = np.nan
        if canopy:
            self.classes[np.hypot(self.e - (e + 0.5), self.n - (n - 0.5)) <= radius + 0.5] = landcover.TREE_CANOPY

    def solid(self, shape, height, smooth=True, cls=None):
        """Something the laser does not get through: no ground return and
        one return height per cell. shape: a shapely geometry; height: a
        number or an array of heights above ground."""
        inside = trees.rasterize([shape], (ROWS, COLS), ORIGIN, RES)
        h = np.broadcast_to(np.asarray(height, dtype=np.float32), (ROWS, COLS))
        if not smooth:
            h = h + 0.012 * _hash(6)
        self.dsm[inside] = GROUND + h[inside]
        self.low[inside] = self.dsm[inside]
        self.ground[inside] = np.nan
        self.is_solid |= inside
        if cls is not None:
            self.classes[inside] = cls
        return inside

    def house(self, e0, n0, e1, n1, eave=5.0, pitch=0.6):
        """A gabled house with its ridge along the east-west middle."""
        outline = box(e0, n0, e1, n1)
        self.solid(outline, eave + pitch * np.minimum(self.n - n0, n1 - self.n), cls=landcover.STRUCTURES)
        return outline

    def pole_and_wires(self, e, n0, n1):
        """Three wires side by side along a meridian, each hit in half of
        its cells, with a pole at their southern end; the ground is seen
        under all of it."""
        col = int((e - ORIGIN[0]) / RES)
        rows = np.arange(int((ORIGIN[1] - n1) / RES), int((ORIGIN[1] - n0) / RES))
        for c in (col - 1, col, col + 1):
            hit = rows[_hash(7)[rows, c] < 50]
            self.dsm[hit, c] = self.low[hit, c] = GROUND + 9.0
        self.dsm[rows[-1] - 1:rows[-1] + 1, col:col + 2] = GROUND + 11.0
        self.low[rows[-1] - 1:rows[-1] + 1, col:col + 2] = GROUND + 6.0

    def place(self, **kw):
        kw.setdefault("classes", self.classes)
        kw.setdefault("low", self.low)
        return trees.place(self.dsm, self.ground, ORIGIN, RES, **kw)


def _near(found, e, n, within):
    return [t for t in found if np.hypot(t[0] - e, t[1] - n) <= within]


@pytest.fixture(scope="module")
def town():
    """A scene with one of everything, and what place() makes of it."""
    s = Scene()
    s.tree(25, 115, 5.0, 15.0)  # a lone tree the land cover shows
    s.tree(60, 115, 2.5, 7.0, canopy=False, density=85)  # a small street tree it misses
    s.pole_and_wires(90.25, 95, 130)
    s.solid(box(105, 108, 112, 115), 5.0, smooth=False)  # a tent: rough, solid, 5 m
    house = s.house(20, 60, 32, 70)
    s.tree(34.5, 65, 5.5, 13.0)  # 2.5 m from the house's east wall: its crown reaches over the roof
    s.tree(77.5, 65, 5.0, 14.0)  # a street tree whose top is over the edge of...
    road = (s.e >= 75) & (s.e < 85)  # ...a road 10 m wide along the meridian e = 80
    s.classes[road] = np.where(s.classes[road] == landcover.TREE_CANOPY, landcover.CANOPY_OVER_ROADS, landcover.ROADS)
    for i, (e, n) in enumerate((e, n) for n in range(8, 44, 7) for e in range(100, 136, 7)):  # woods, 36 crowns
        s.tree(e + (i * 37 % 5) - 2, n + (i * 53 % 5) - 2, 4.5, 20.0 + i % 7)
    found, detail = s.place(buildings=[house], detail=True)
    return s, house, found, detail


def test_road_classes_are_the_fetch_scripts_roads_without_pedestrian_streets():
    # The list of roadway classes lives in the fetch script (review RG-15: three copies, one of them
    # tested). This copy leaves out "pedestrian": trees stand in a pedestrian street. It must not drift
    import importlib.util

    from pixelmedia.projection import REPO_ROOT

    spec = importlib.util.spec_from_file_location("fetch_streets", REPO_ROOT / "scripts" / "04h_fetch_streets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert trees.ROAD_CLASSES == tuple(c for c in module.ROADS if c != "pedestrian")
    assert "pedestrian" in module.ROADS and "service" not in trees.ROAD_CLASSES


def test_parameters_take_overrides_and_reject_unknown_keys():
    assert trees.parameters() == trees.DEFAULTS
    cfg = {"trees_lidar": {"radius_max_m": 5.0}}
    p = trees.parameters(cfg, fill_rounds=0)
    assert p["radius_max_m"] == 5.0 and p["fill_rounds"] == 0 and p["min_height_m"] == trees.DEFAULTS["min_height_m"]
    assert trees.DEFAULTS["radius_max_m"] == 6.5  # the defaults themselves are not touched
    with pytest.raises(KeyError, match="radius_maximum"):
        trees.parameters({"trees_lidar": {"radius_maximum": 5.0}})


@pytest.mark.parametrize("radius", [1.0, 1.5, 2.5, 3.0, 5.0])
def test_disc_filter_and_disc_count_match_plain_counting(radius):
    rng = np.random.default_rng(3)
    a = rng.random((30, 41)).astype(np.float32)
    mask = a > 0.6
    reach = int(radius)
    want_max = np.full_like(a, -np.inf)
    want_count = np.zeros(a.shape, dtype=int)
    cells = 0
    for dr in range(-reach, reach + 1):
        for dc in range(-reach, reach + 1):
            if dr * dr + dc * dc <= radius * radius + 1e-9:
                cells += 1
                want_max = np.maximum(want_max, trees._shift(a, dr, dc, -np.inf))
                want_count += trees._shift(mask, dr, dc, False)
    assert np.array_equal(trees._disc_filter(a, radius, np.maximum, -np.inf), want_max)
    assert np.array_equal(trees._dilate(mask, radius), want_count > 0)
    assert np.array_equal(trees._erode(mask, radius), ~trees._dilate(~mask, radius))
    rows, cols = np.indices(a.shape)
    got = trees._DiscCount(mask).at(rows.ravel(), cols.ravel(), radius).reshape(a.shape)
    assert np.array_equal(got, want_count)
    assert trees.disc_cells(radius) == cells
    # outside the grid nothing is counted, and nothing fails
    assert trees._DiscCount(mask).at(np.array([-9, 500]), np.array([3, -40]), radius).tolist() == [0, 0]


def test_plane_fit_is_zero_on_a_plane_and_matches_the_3x3_residual():
    rows, cols = np.indices((20, 24))
    plane = (0.3 * rows - 0.2 * cols + 7).astype(np.float32)
    r, c = np.nonzero(np.ones_like(plane, dtype=bool))
    fit = trees._plane_fit_at(plane, r, c, 2).reshape(plane.shape)
    assert np.all(fit[2:-2, 2:-2] < 1e-4) and np.all(np.isinf(fit[:2])) and np.all(np.isinf(fit[:, -2:]))
    rough = plane + np.random.default_rng(1).normal(0, 0.5, plane.shape).astype(np.float32)
    rough[5, 5] = np.nan
    small = trees._plane_fit_at(rough, r, c, 1).reshape(plane.shape)
    whole = trees._plane_residual(rough)
    inner = np.isfinite(whole)
    assert np.allclose(small[inner], whole[inner], atol=1e-4)
    assert np.all(np.isinf(small[4:7, 4:7]))  # a NaN in the neighbourhood: no plane


def test_roof_mask_takes_the_house_and_leaves_crowns_and_evergreens(town):
    s, house, _, _ = town
    scene = Scene()
    scene.dsm, scene.ground, scene.low, scene.is_solid = s.dsm.copy(), s.ground.copy(), s.low.copy(), s.is_solid.copy()
    # a dense evergreen: solid to the laser and smooth, but a cone, not a plane
    cone = Point(60, 30).buffer(4.0)
    scene.solid(cone, np.maximum(12.0 - 2.5 * np.hypot(scene.e - 60, scene.n - 30), 2.0))
    # a flat shed of 2 m x 2 m: smooth, but under ROOF_MIN_PIECE_M2
    scene.solid(box(50, 50, 52, 52), 2.6)
    roof = trees.roof_mask(scene.dsm, scene.low, scene.ground, res=RES)
    on_house = trees.rasterize([house], roof.shape, ORIGIN, RES)
    assert roof[on_house].mean() > 0.95
    assert roof[trees.rasterize([cone], roof.shape, ORIGIN, RES)].mean() < 0.05
    assert not roof[trees.rasterize([box(50, 50, 52, 52)], roof.shape, ORIGIN, RES)].any()
    tall = s.dsm - GROUND > 3
    assert roof[tall & ~trees._dilate(on_house, 4.0)].mean() < 0.03  # bare crowns are not roofs...
    assert (tall & ~on_house & trees._dilate(roof, 2.0)).sum() < 0.02 * tall.sum()  # ...nor next to one
    # the lowest returns are what finds the roof under the neighbour's crown
    top_only = trees.roof_mask(scene.dsm, None, scene.ground, res=RES)
    assert 0.85 < top_only[on_house].mean() < roof[on_house].mean()
    assert not top_only[on_house & (scene.e > 30.5)].all() and roof[on_house & (scene.e > 30.5)].mean() > 0.9


def test_a_lone_tree_is_one_ball_of_its_crowns_size(town):
    _, _, found, detail = town
    ball = _near(found, 25, 115, 5.0)
    assert len(ball) == 1
    e, n, r = ball[0]
    assert np.hypot(e - 25, n - 115) < 2.0 and 4.5 <= r <= 6.0  # a 5 m crown, drawn a tenth larger
    i = found.index(ball[0])
    assert detail["why"][i] == trees.LANDCOVER and 13 < detail["height"][i] <= 15


def test_a_street_tree_the_land_cover_misses_is_kept_on_the_lidar_alone(town):
    s, _, found, detail = town
    ball = _near(found, 60, 115, 2.5)
    assert len(ball) == 1 and 2.0 <= ball[0][2] <= 3.5
    assert detail["why"][found.index(ball[0])] == trees.CLEAR
    assert s.classes[int((ORIGIN[1] - 115) / RES), int(60 / RES)] == landcover.LOW_VEGETATION


def test_poles_wires_and_solid_things_are_not_trees(town):
    _, _, found, detail = town
    assert not [t for t in found if abs(t[0] - 90.25) < 4 and 90 < t[1] < 135]  # the wire and its pole
    assert not _near(found, 108.5, 111.5, 8.0)  # the tent
    reasons = dict(zip(*np.unique(detail["rejected"]["reason"], return_counts=True)))
    assert reasons.get("sparse", 0) >= 1 and reasons.get("solid", 0) >= 1
    assert detail["counts"]["dropped_sparse"] == reasons["sparse"]
    assert detail["counts"]["dropped_solid"] == reasons["solid"]


def test_a_pole_under_the_land_covers_canopy_is_still_not_a_tree():
    s = Scene()
    s.pole_and_wires(40.25, 30, 70)
    s.classes[:] = landcover.TREE_CANOPY  # a crown hangs over all of it, the land cover says
    s.tree(100, 100, 4.0, 12.0)
    found, detail = s.place(detail=True)
    assert len(found) == 1 and np.hypot(found[0][0] - 100, found[0][1] - 100) < 2
    assert detail["counts"]["dropped_thin"] >= 1 and set(detail["rejected"]["reason"]) == {"thin"}


def test_no_ball_stands_in_a_house_or_swallows_it(town):
    _, house, found, detail = town
    p = trees.DEFAULTS
    by_house = _near(found, 34.5, 65, 5.5)
    assert len(by_house) == 1  # the tree beside the house is kept...
    e, n, r = by_house[0]
    gap = house.distance(Point(e, n))
    assert e > 33.5 and p["radius_min_m"] <= r < 5.0  # ...smaller than its 5.5 m crown...
    assert r == pytest.approx((gap - p["clear0_m"]) / p["clear_k"], abs=0.02)  # ...as its distance from the wall allows
    assert detail["counts"]["shrunk"] >= 1
    for e, n, r in found:
        gap = house.distance(Point(e, n))
        assert gap >= p["clear0_m"] + p["clear_k"] * r - 0.02
    # a house nobody mapped is a roof to the roof test, and balls keep as clear of it
    unmapped, info = town[0].place(buildings=[], detail=True)
    e, n, r = _near(unmapped, 34.5, 65, 5.5)[0]
    assert house.distance(Point(e, n)) >= p["clear0_m"] + p["clear_k"] * r - 0.3 and r < 5.0  # to half a cell
    assert info["counts"]["shrunk"] >= 1
    # with a wider clearance the same tree is dropped rather than drawn under the smallest size
    strict, info = trees.place(town[0].dsm, town[0].ground, ORIGIN, RES, low=town[0].low, classes=town[0].classes,
                               buildings=[house], params=trees.parameters(clear0_m=4.0), detail=True)
    assert not _near(strict, 34.5, 65, 5.5) and info["counts"]["dropped_at_building"] >= 1


def test_buildings_may_be_scene_dicts(town):
    s, house, found, _ = town
    ring = [list(xy) for xy in house.exterior.coords[:-1]]
    assert s.place(buildings=[{"id": 1, "h": 7.0, "polys": [[ring]]}]) == found


def test_a_crown_over_a_road_gets_a_ball_beside_it(town):
    s, _, found, detail = town
    ball = _near(found, 77.5, 65, 6.0)
    assert len(ball) == 1
    e, _, r = ball[0]
    assert e < 75.0 and r > 3.0  # west of the road's edge at e = 75, still a full-size ball
    assert detail["counts"]["on_forbidden_ground"] >= 1 and detail["counts"]["moved"] >= 1
    rows = ((ORIGIN[1] - np.array([t[1] for t in found])) / RES).astype(int)
    cols = ((np.array([t[0] for t in found]) - ORIGIN[0]) / RES).astype(int)
    assert not np.isin(s.classes[rows, cols], (landcover.ROADS, landcover.CANOPY_OVER_ROADS)).any()
    assert not detail["nogo"][rows, cols].any()


def test_road_beside_a_building_is_sidewalk():
    classes = np.full((40, 60), landcover.ROADS, dtype=np.uint8)
    classes[:, :10] = landcover.STRUCTURES
    built = np.zeros(classes.shape, dtype=bool)
    built[:, 50:] = True
    road = trees.road_surface(classes, built, RES, 4.0)
    assert not road[:, :18].any() and road[:, 18:42].all() and not road[:, 42:].any()
    assert trees.road_surface(classes, None, RES, 4.0)[:, 18:50].all()


def test_woods_are_filled_with_balls_of_sane_size(town):
    _, _, found, detail = town
    woods = box(97, 5, 138, 46)
    balls = [t for t in found if woods.contains(Point(t[0], t[1]))]
    radii = np.array([t[2] for t in balls])
    assert 25 <= len(balls) <= 60  # 36 crowns were planted; balls also fill what they leave
    assert radii.min() >= 1.5 and radii.max() <= 6.5 and 2.5 < np.median(radii) < 5.5
    canopy = detail["canopy"] & trees.rasterize([woods], detail["canopy"].shape, ORIGIN, RES)
    rows = ((ORIGIN[1] - np.array([t[1] for t in balls])) / RES).astype(int)
    cols = ((np.array([t[0] for t in balls]) - ORIGIN[0]) / RES).astype(int)
    covered = trees._stamp(canopy.shape, rows, cols, radii / RES)
    assert (canopy & covered).sum() / canopy.sum() > 0.9
    # not a lattice: the gaps between neighbours differ
    xy = np.array([t[:2] for t in balls])
    d = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
    np.fill_diagonal(d, np.inf)
    assert np.ptp(d.min(axis=1)) > 1.0


def test_a_crown_wider_than_the_largest_ball_gets_more_balls():
    s = Scene()
    s.tree(70, 70, 14.0, 26.0)
    found, detail = s.place(detail=True)
    assert len(found) >= 4 and all(np.hypot(t[0] - 70, t[1] - 70) <= 14.0 for t in found)
    assert max(t[2] for t in found) <= 6.5
    fills = detail["why"] == trees.FILL
    assert 1 <= fills.sum() <= detail["counts"]["filled"]
    rows, cols = detail["rows"], detail["cols"]
    covered = trees._stamp(s.dsm.shape, rows, cols, detail["r"] / RES)
    assert (detail["canopy"] & covered).sum() / detail["canopy"].sum() > 0.85
    one_ball = s.place(params=trees.parameters(fill_rounds=0))
    assert len(one_ball) < len(found)


def test_a_bridge_deck_over_a_railway_is_not_canopy():
    """A viaduct 12 m above a valley whose ground the laser saw from the
    side under its eastern half: no roof to the roof test there, and the
    land cover calls it canopy (trees hang over it)."""
    s = Scene()
    deck = box(30, 67, 110, 73)
    inside = s.solid(deck, 12.0)
    s.ground[inside & (s.e > 70)] = GROUND  # ground returns beneath the eastern half
    s.classes[trees.rasterize([deck.buffer(3)], s.dsm.shape, ORIGIN, RES)] = landcover.CANOPY_OVER_OTHER_IMPERVIOUS
    s.tree(90, 84, 5.0, 16.0)  # a real tree beside it
    rail = box(30, 65, 110, 75)  # the track, widened
    assert not trees.roof_mask(s.dsm, s.low, s.ground, res=RES)[inside & (s.e > 74)].any()
    unaware = s.place()
    assert [t for t in unaware if deck.contains(Point(t[0], t[1]))]  # balls on the deck
    found, detail = s.place(forbidden=[rail], detail=True)
    assert len(found) == 1 and np.hypot(found[0][0] - 90, found[0][1] - 84) < 2.5  # the tree, and nothing from the deck
    assert detail["counts"]["deck_m2"] > 150 and detail["blocked"][inside].all()
    assert not trees.decks(s.dsm, np.zeros(s.dsm.shape, dtype=bool), RES).any()
    # a bare crown over the same ground is no deck
    crown = Scene()
    crown.tree(70, 70, 6.0, 15.0)
    assert not trees.decks(crown.dsm, crown.dsm - GROUND > 3, RES).any()


def test_result_is_ordered_rounded_and_the_same_every_time(town):
    s, house, found, detail = town
    assert s.place(buildings=[house]) == found
    assert found == [[round(v, 2) for v in t] for t in found] and all(len(t) == 3 for t in found)
    assert all(isinstance(v, float) for t in found for v in t)
    keys = [(-t[1], t[0]) for t in found]  # north to south, then west to east
    assert keys == sorted(keys)
    assert json.loads(json.dumps(found)) == found
    assert len(found) == detail["counts"]["trees"] == len(detail["e"]) == len(detail["why"])
    assert np.allclose([t[2] for t in found], detail["r"], atol=0.006)


def test_region_and_forbidden_ground(town):
    s, house, found, _ = town
    half = box(0, 0, 70, 140)
    west = s.place(buildings=[house], region=half)
    assert west == [t for t in found if t[0] < 70] and 0 < len(west) < len(found)
    woods = box(97, 5, 138, 46)
    as_shapes, info = s.place(buildings=[house], forbidden=[woods.buffer(8)], detail=True)
    assert not [t for t in as_shapes if woods.buffer(8).contains(Point(t[0], t[1]))]
    assert len(_near(as_shapes, 25, 115, 5.0)) == 1 and info["counts"]["dropped_no_ground"] >= 1
    grid = trees.rasterize([woods.buffer(8)], s.dsm.shape, ORIGIN, RES, all_touched=True)
    assert s.place(buildings=[house], forbidden=grid) == as_shapes


# --- rules a broken copy of the module used to pass (review RG-04: five surviving mutations) -----

def test_ball_centers_are_cell_centers_in_the_grids_own_frame(town):
    # The synthetic grid's west edge is at 0, so an origin that is ignored went unnoticed without Media's
    # data. The same scene on a grid whose corner is elsewhere: every ball moves with it, by whole meters
    s, house, found, _ = town
    from shapely.affinity import translate

    moved = trees.place(s.dsm, s.ground, (ORIGIN[0] + 1000.0, ORIGIN[1] + 2000.0), RES, low=s.low, classes=s.classes,
                        buildings=[translate(house, 1000.0, 2000.0)])
    assert moved == [[round(e + 1000.0, 2), round(n + 2000.0, 2), r] for e, n, r in found]
    for e, n, _ in found:   # a ball stands on the center of its top's cell, not on a corner
        assert (e - ORIGIN[0]) / RES % 1 == pytest.approx(0.5) and (ORIGIN[1] - n) / RES % 1 == pytest.approx(0.5)


def _lone_top():
    """A thin crown the LiDAR alone does not vouch for (too few tall cells for a clear clump), and the
    cell of its top: only the land cover can make it a tree."""
    s = Scene()
    s.tree(70, 70, 4.0, 12.0, density=45)
    s.classes[:] = landcover.TREE_CANOPY
    found, detail = s.place(detail=True)
    assert len(found) == 1 and detail["why"][0] == trees.LANDCOVER
    s.classes[:] = landcover.LOW_VEGETATION
    assert s.place() == [], "without the land cover's canopy it is no tree"
    return s, int(detail["rows"][0]), int(detail["cols"][0])


def test_the_land_covers_canopy_is_read_half_a_meter_south_east_of_the_crown():
    # The canopy classes sit 0.5 m east and 0.5 m south of the LiDAR crowns (the registration audit), so a
    # top is confirmed by the canopy one cell south-east of it. Canopy that begins one cell south-east
    # of the top fills over a quarter of the 2 m disc read there; read the other way it fills a sixteenth
    s, row, col = _lone_top()

    def at_the_top(arrays):
        return np.nonzero((arrays["rows"] == row) & (arrays["cols"] == col))[0]

    s.classes[row + 1:, col + 1:] = landcover.TREE_CANOPY       # south and east of the top
    _, detail = s.place(detail=True)
    (i,) = at_the_top(detail)
    assert detail["why"][i] == trees.LANDCOVER and detail["canopy_share"][i] == pytest.approx(17 / 49)
    s.classes[:] = landcover.LOW_VEGETATION
    s.classes[:row, :col] = landcover.TREE_CANOPY               # the mirror image: north and west of it
    _, detail = s.place(detail=True)
    assert len(at_the_top(detail)) == 0, "no tree on that top"
    (j,) = at_the_top(detail["rejected"])
    rejected = detail["rejected"]
    assert rejected["canopy_share"][j] == pytest.approx(3 / 49) and rejected["reason"][j] == "sparse"


def test_a_top_over_water_moves_to_the_bank():
    # no ball centers on the land cover's water: a crown over a pond belongs to a trunk on its bank
    s = Scene()
    s.tree(70, 70, 5.0, 14.0, canopy=False, density=85)
    dry, _ = s.place(detail=True)
    assert len(dry) == 1 and dry[0][0] > 68.5
    s.classes[:, int(68.5 / RES):] = landcover.WATER             # a pond from e = 68.5 eastward
    found, detail = s.place(detail=True)
    assert len(found) == 1 and found[0][0] < 68.5 - trees.DEFAULTS["move_margin_m"] + RES
    assert detail["counts"]["on_forbidden_ground"] == 1 and detail["counts"]["moved"] == 1
    rows = ((ORIGIN[1] - np.array([t[1] for t in found])) / RES).astype(int)
    cols = ((np.array([t[0] for t in found]) - ORIGIN[0]) / RES).astype(int)
    assert not (s.classes[rows, cols] == landcover.WATER).any() and detail["nogo"][:, int(70 / RES)].all()
    # all water and nowhere to go: no tree
    s.classes[:] = landcover.WATER
    assert s.place() == []


def test_a_top_with_too_small_a_share_of_the_canopy_is_no_crown(town):
    # "min_crown_m2": a top whose share of the canopy is under it is dropped (never in Media at 3 m2: no
    # top passes the earlier tests with fewer than 12 cells of crown; the parameter is what is tested)
    s, house, found, detail = town
    assert detail["counts"]["dropped_no_crown"] == 0 and len(_near(found, 60, 115, 2.5)) == 1
    strict, info = s.place(buildings=[house], params=trees.parameters(min_crown_m2=30.0), detail=True)
    assert _near(strict, 60, 115, 2.5) == [], "the street tree's 2.5 m crown is 20 m2"
    assert len(_near(strict, 25, 115, 5.0)) == 1, "the 5 m crown is 78 m2"
    assert info["counts"]["dropped_no_crown"] >= 1 and len(strict) < len(found)


def test_a_top_moved_off_forbidden_ground_does_not_land_at_a_building():
    # A crown over a track that runs along a building's wall. The nearest ground off the track is the
    # strip along the wall, where no canopy counts and no ball fits; the tree goes to the open side
    s = Scene()
    house = s.house(64, 60, 72, 70)
    s.tree(75, 65, 2.5, 7.0, density=85)
    track = box(73.5, 0, 78.0, 140)       # from the building's margin (1.5 m) to 78 m
    further = trees.parameters(move_extra_m=2.0)
    found, detail = s.place(buildings=[house], forbidden=[track], params=further, detail=True)
    assert len(found) == 1 and found[0][0] > 78.0 + trees.DEFAULTS["move_margin_m"] - RES, "east of the track"
    assert detail["counts"]["moved"] == 1 and detail["counts"]["dropped_at_building"] == 0
    row, col = int((ORIGIN[1] - found[0][1]) / RES), int((found[0][0] - ORIGIN[0]) / RES)
    assert not detail["blocked"][row, col] and not detail["nogo"][row, col]
    # with nowhere but the wall's strip in reach it is dropped where it stood, not moved against the wall
    wide = box(73.5, 0, 90.0, 140)
    none, info = s.place(buildings=[house], forbidden=[wide], params=further, detail=True)
    assert none == [] and info["counts"]["dropped_no_ground"] == 1 and info["counts"]["moved"] == 0


def test_canopy_under_tree_height_gets_no_fill_balls():
    # A mass of shrubs 3 to 4 m high is canopy to the land cover and to the height rule (3 m), but nothing
    # in it reaches a tree's 4 m: no top, and no ball to fill the canopy that tops left uncovered either
    s = Scene()
    s.tree(70, 70, 10.0, 3.95, density=90)
    found, detail = s.place(detail=True)
    assert detail["canopy"].sum() * RES * RES > 60, "canopy enough for several fill balls"
    assert found == [] and detail["counts"]["filled"] == 0 and detail["counts"]["candidates"] == 0
    tall = Scene()
    tall.tree(70, 70, 10.0, 5.2, density=90)   # the same mass a little higher: trees
    assert len(tall.place()) >= 1


def test_a_cell_as_near_to_two_tops_goes_to_the_one_it_lies_north_or_west_of():
    # _shares, the rule its docstring states (review RG-15: it used to say south and east)
    canopy = np.ones((30, 30), dtype=bool)
    area, label = trees._shares(np.array([10, 14]), np.array([10, 10]), canopy, 6.0)   # two tops on a meridian
    assert label[12, 10] == 1, "the cell between them lies north of the southern top"
    assert label[11, 10] == 0 and label[13, 10] == 1
    area, label = trees._shares(np.array([10, 10]), np.array([10, 14]), canopy, 6.0)   # two tops on a parallel
    assert label[10, 12] == 1, "the cell between them lies west of the eastern top"
    assert label[10, 11] == 0 and label[10, 13] == 1
    assert area.sum() == (label >= 0).sum() and label[0, 29] == -1, "out of reach is nobody's"


# --- in sight: no ball hides the railway from the camera (D-08) --------------------------------

VIEW = (54.0, 45.0)  # Media's camera: looking north-east, 45 degrees down


def _hidden_cells(found, seen, view=VIEW, origin=ORIGIN):
    """How many True cells of `seen` lie behind a ball, by the area camera's own projection
    (projection.IsoCamera), not by the module's ground geometry: a ball [e, n, r] is drawn r wide and
    0.9 r high around a center 1.5 + 1.1 r above the ground (render/render.js). origin: the grid's
    (west edge, north edge), when it is not the scene's own."""
    from pixelmedia.projection import IsoCamera

    cam = IsoCamera(view[0], view[1], 1.0)  # one meter per pixel: screen units are meters
    t = np.radians(view[1])
    squash = np.sqrt(np.sin(t) ** 2 + 0.81 * np.cos(t) ** 2)
    rows, cols = np.nonzero(seen)
    gx, gy = cam.world_to_screen(origin[0] + (cols + 0.5) * RES, origin[1] - (rows + 0.5) * RES, 0.0)
    behind = np.zeros(len(rows), dtype=bool)
    for e, n, r in found:
        cx, cy = cam.world_to_screen(e, n, 1.5 + 1.1 * r)
        behind |= ((gx - cx) / r) ** 2 + ((gy - cy) / (squash * r)) ** 2 <= 1.0
    return int(behind.sum())


@pytest.fixture(scope="module")
def cutting():
    """A railway along the parallel n = 102 with three trees: one 9 m south of the track (on the camera's
    side: the camera looks north-east), one 4 m south of it, one 12 m north of it."""
    s = Scene()
    for e, n in ((40, 93), (85, 98), (100, 114)):
        s.tree(e, n, 5.0, 15.0)
    bed = box(0, 100, 140, 104)   # the track and 2 m to each side
    return s, bed, trees.rasterize([bed], s.dsm.shape, ORIGIN, RES)


def test_no_ball_hides_ground_that_must_stay_in_sight(cutting):
    # D-08: half the railway east of the station was behind tree balls (54 % of the track band in one
    # frame). A ball floats above its trunk and hides the ground beyond it, as the camera sees it
    s, bed, seen = cutting
    usual, was = s.place(detail=True)
    assert len(usual) == 3 and min(t[2] for t in usual) > 4.5
    assert _hidden_cells(usual, seen) > 100, "two balls of 5.5 m south of the track cover it"
    found, detail = s.place(keep_visible=[bed], view=VIEW, detail=True)
    assert _hidden_cells(found, seen) == 0, "the whole bed is in sight"
    south, near, north = (_near(found, e, n, 3.0) for e, n in ((40, 93), (85, 98), (100, 114)))
    assert len(south) == 1 and 1.5 <= south[0][2] < 4.0, "9 m off: a smaller ball"
    assert near == [], "4 m off: no ball of 1.5 m fits, the tree is left out"
    assert north == _near(usual, 100, 114, 3.0), "beyond the track nothing changes"
    assert (detail["counts"]["shrunk_for_view"], detail["counts"]["dropped_for_view"]) == (1, 1)
    assert "shrunk_for_view" not in was["counts"], "without the rule the counts are what they were"
    # the ball is as large as fits: a decimeter more and it would cover a cell of the bed
    e, n, r = south[0]
    assert _hidden_cells([[e, n, r + 0.1]], seen) > 0
    assert south[0][:2] == _near(usual, 40, 93, 3.0)[0][:2], "it stands where it stood"
    # a grid does what shapes do; a camera looking the other way spares the two and takes the third
    assert s.place(keep_visible=seen, view=VIEW) == found
    # Shapes are kept by the cells whose centers lie in them, as a grid made with rasterize() is: a strip
    # whose edges cut cells (0.3 m inside the bed on both sides) keeps one row of cells fewer on each
    # side than the cells it touches, and the balls are fitted to those
    cut = box(0, 100.3, 140, 103.7)
    centers, touched = (trees.rasterize([cut], s.dsm.shape, ORIGIN, RES, all_touched=t) for t in (False, True))
    assert centers.sum() == seen.sum() * 6 // 8 and np.array_equal(touched, seen)
    by_shape = s.place(keep_visible=[cut], view=VIEW)
    assert by_shape == s.place(keep_visible=centers, view=VIEW) != found
    assert _near(by_shape, 40, 93, 3.0)[0][2] > south[0][2], "less ground to keep: a larger ball"
    back = s.place(keep_visible=[bed], view=(234.0, 45.0))
    for e, n in ((40, 93), (85, 98)):
        assert _near(back, e, n, 3.0) == _near(usual, e, n, 3.0)
    assert _near(back, 100, 114, 3.0)[0][2] < _near(usual, 100, 114, 3.0)[0][2]
    assert _hidden_cells(back, seen, (234.0, 45.0)) == 0
    # from straight above a ball hides what is under it; steeper than 45 degrees it reaches less far
    steep = s.place(keep_visible=[bed], view=(54.0, 75.0))
    assert _hidden_cells(steep, seen, (54.0, 75.0)) == 0
    assert _near(steep, 40, 93, 3.0)[0][2] > south[0][2]


def test_no_listed_ball_hides_kept_ground_on_a_grid_off_the_centimeter(cutting):
    # R-facades-trees-06: the fit was made at the cell center of the trunk and floored to a centimeter,
    # so that rounding could not bring a cell back behind the ball. But the list holds the position
    # rounded to a centimeter too, and a grid's corner is no multiple of one (Media's lies at -1256.1362,
    # 1276.9599): every trunk is listed up to 5 mm from where it was fitted, and the listed ball could be
    # a centimeter too large (5 of the 61,034 kept cells of Media's railway, seen from bearing 234)
    s, bed, seen = cutting
    for view in (VIEW, (234.0, 45.0)):
        for k in range(12):
            origin = (ORIGIN[0] + 0.0001 * (37 * k % 100), ORIGIN[1] + 0.0001 * (61 * k % 100))
            args = dict(low=s.low, classes=s.classes)
            found, detail = trees.place(s.dsm, s.ground, origin, RES, keep_visible=seen, view=view, detail=True, **args)
            assert _hidden_cells(found, seen, view, origin) == 0, (view, origin)
            # still the largest that fits, as listed: a centimeter and a half more hides a cell
            shrunk = [t for t in found if t not in trees.place(s.dsm, s.ground, origin, RES, **args)]
            assert len(shrunk) == detail["counts"]["shrunk_for_view"] >= 1
            assert all(_hidden_cells([[e, n, r + 0.015]], seen, view, origin) > 0 for e, n, r in shrunk)
    # a ball the rule leaves alone keeps its radius to the last digit, and its place in the list
    usual, was = s.place(detail=True)
    found, detail = s.place(keep_visible=[bed], view=VIEW, detail=True)
    north = [i for i, t in enumerate(found) if t[1] > 110]
    (i,), (j,) = north, [i for i, t in enumerate(usual) if t[1] > 110]
    assert detail["r"][i] == was["r"][j] and found[i] == usual[j]


def test_a_ball_that_would_keep_under_half_its_radius_is_dropped_not_left_as_a_stub():
    # R-facades-trees-08: 22 of the 80 balls shrunk along Media's railway ended under 2.5 m (3 under 2 m,
    # the smallest 1.59 m, from 4.9 m at the median): a row of small balls along the camera's side of the
    # cutting, and two lone stubs on the bank. A ball that would keep less than half its radius is left out
    bed = box(0, 100, 140, 104)
    s = Scene()
    for e, n in ((30, 93.0), (70, 95.0), (110, 96.0)):   # 7.0, 5.0 and 4.0 m south of the bed
        s.tree(e, n, 5.0, 15.0)
    usual = s.place()
    assert len(usual) == 3 and min(t[2] for t in usual) > 5.0
    whole = trees.parameters(view_min_share=0.0)   # as it was: whatever is left of a ball, from radius_min_m up
    stubs, was = s.place(keep_visible=[bed], view=VIEW, params=whole, detail=True)
    assert [t[:2] for t in stubs] == [t[:2] for t in usual] and was["counts"]["shrunk_for_view"] == 3
    share = [after[2] / before[2] for after, before in zip(stubs, usual)]
    by_e = sorted(zip([t[0] for t in usual], share))
    assert by_e[0][1] > 0.5 > by_e[1][1] > by_e[2][1] > 0.25, "the nearer the track, the less is left"
    found, detail = s.place(keep_visible=[bed], view=VIEW, detail=True)
    assert found == [t for t, k in zip(stubs, share) if k >= 0.5] and len(found) == 1, "the two stubs are left out"
    counts = detail["counts"]
    assert (counts["shrunk_for_view"], counts["dropped_for_view"], counts["dropped_as_stub"]) == (1, 2, 2)
    assert was["counts"]["dropped_as_stub"] == 0 and trees.DEFAULTS["view_min_share"] == 0.5
    # the share is a parameter: at 0.4 the middle one (0.43 of its radius) stays
    some = s.place(keep_visible=[bed], view=VIEW, params=trees.parameters(view_min_share=0.4))
    assert some == [t for t, k in zip(stubs, share) if k >= 0.4] and len(some) == 2
    # a ball too small for the smallest size is dropped as before, and is no stub in the count
    near = Scene()
    near.tree(70, 97.0, 5.0, 15.0)
    none, info = near.place(keep_visible=[bed], view=VIEW, detail=True)
    assert none == [] and (info["counts"]["dropped_for_view"], info["counts"]["dropped_as_stub"]) == (1, 0)


def test_the_view_rule_needs_a_camera_it_can_answer_for(cutting):
    s, bed, _ = cutting
    with pytest.raises(ValueError, match="keep_visible needs the camera"):
        s.place(keep_visible=[bed])
    with pytest.raises(ValueError, match="bearing_deg, elevation_deg"):
        s.place(keep_visible=[bed], view="north-east")
    # Under about 32 degrees a small ball can hide ground that a larger, higher one would not: the rule
    # "shrink until it fits" has no answer, and says so instead of giving a wrong one
    with pytest.raises(ValueError, match="elevation"):
        s.place(keep_visible=[bed], view=(54.0, 30.0))
    assert s.place(keep_visible=None, view=VIEW) == s.place(), "nothing to keep in sight: nothing changes"
    assert s.place(keep_visible=[], view=VIEW) == s.place()


def test_area_trees_keeps_the_railway_in_sight_and_not_the_tram(cutting, tmp_path, monkeypatch):
    s, bed, seen = cutting
    cfg = {"name": "t_rail", "bbox_wgs84": [-75.40, 39.91, -75.38, 39.93], "projection_origin": [-75.39, 39.92],
           "camera": {"view_bearing_deg": 54, "elevation_deg": 45, "meters_per_pixel": 0.293}}
    from pixelmedia.projection import local_frame

    frame = local_frame(cfg)

    def line(e0, n0, e1, n1):
        lon, lat = frame.to_wgs84(np.array([e0, e1], float), np.array([n0, n1], float))
        return [[float(a), float(b)] for a, b in zip(lon, lat)]

    (tmp_path / "t_rail_rail.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"railway": "rail"},
         "geometry": {"type": "LineString", "coordinates": line(0, 102, 140, 102)}},
        {"type": "Feature", "properties": {"railway": "tram"},      # a trolley past the northern tree
         "geometry": {"type": "LineString", "coordinates": line(0, 124, 140, 124)}}]}))
    monkeypatch.setattr(sources, "RAW", tmp_path)
    monkeypatch.setattr(landcover, "path", lambda c: tmp_path / "landcover.tif")
    (tmp_path / "landcover.tif").write_bytes(b"")
    monkeypatch.setattr(landcover, "class_grid_local", lambda c, res, bounds: s.classes)
    monkeypatch.setattr(lidar, "load_layers", lambda c, members: {"dsm": s.dsm, "ground": s.ground, "low": s.low,
                                                                  "origin": ORIGIN, "res": RES})
    usual, qa0 = trees.area_trees(cfg, buildings=[], region=None)
    assert trees.area_visible(cfg) == [] and "shrunk_for_view" not in qa0, "off unless the config asks"
    on = {**cfg, "trees_lidar": {"rail_visible_m": 2.0}}
    found, qa = trees.area_trees(on, buildings=[], region=None)
    (strip,) = trees.area_visible(on)
    assert strip.bounds == pytest.approx((-2, 100, 142, 104), abs=0.02), "the railway's track, 2 m to each side"
    # OpenStreetMap's track is in true WGS84: the kept strip is moved into the working frame like the
    # ground no ball may stand on (0.4 m east, 1.0 m south here; Media's shift is 1.1 m), so the two
    # strips lie about one line. Unmoved, 62 of Media's balls came out otherwise and half a percent of
    # the true track bed stayed hidden
    moved = {**on, "wgs84_to_nad83_m": [0.4, -1.0]}
    (shifted,) = trees.area_visible(moved)
    assert shifted.bounds == pytest.approx((-1.6, 99, 142.4, 103), abs=0.02)
    no_go = [g for g in trees.area_forbidden(moved) if g.bounds[3] - g.bounds[1] > 9]     # the railway, 5 m each way
    assert len(no_go) == 1 and no_go[0].centroid.distance(shifted.centroid) < 0.01
    assert found == s.place(buildings=[], forbidden=trees.area_forbidden(on), keep_visible=[strip], view=VIEW,
                            params=trees.parameters(on))
    # (the tree 4 m off the track stands on the strip no ball may center on: it is moved a little south
    # first, where a ball of the smallest size just fits)
    assert qa["shrunk_for_view"] + qa["dropped_for_view"] == 2 and qa["trees"] == len(found) <= 3
    assert _hidden_cells(found, seen) == 0 and _hidden_cells(usual, seen) > 100
    tram = trees.rasterize([box(0, 122, 140, 126)], s.dsm.shape, ORIGIN, RES)
    assert _hidden_cells(found, tram) == _hidden_cells(usual, tram) > 0, "the trolley's trees are left as they were"
    assert _near(found, 100, 114, 3.0) == _near(usual, 100, 114, 3.0)
    assert json.loads(json.dumps(qa)) == qa
    # no camera in the config: the rule cannot be applied, and the build must not go on without it
    with pytest.raises(ValueError, match="camera"):
        trees.area_trees({k: v for k, v in on.items() if k != "camera"}, buildings=[], region=None)

    # R-facades-trees-07: set and silently off. With the option set and nothing to keep in sight the
    # trees came back unshrunk, with no "shrunk_for_view" in the QA and no word of it
    def rail_file(*features):
        (tmp_path / "t_rail_rail.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"railway": kind},
             "geometry": {"type": "LineString", "coordinates": line(*at)}}
            for kind, at in features]}))

    rail_file(("tram", (0, 124, 140, 124)))
    with pytest.raises(ValueError, match="no railway"):
        trees.area_visible(on)                      # a trolley alone is nothing to keep in sight
    with pytest.raises(ValueError, match="no railway"):
        trees.area_trees(on, buildings=[], region=None)
    assert "shrunk_for_view" not in trees.area_trees(cfg, buildings=[], region=None)[1], "no option: no rule, no error"
    rail_file(("rail", (0, 5102, 140, 5102)))       # a railway five kilometers north of the grid
    assert len(trees.area_visible(on)) == 1
    with pytest.raises(ValueError, match="no cell"):
        trees.area_trees(on, buildings=[], region=None)
    (tmp_path / "t_rail_rail.geojson").unlink()
    with pytest.raises(FileNotFoundError, match="t_rail_rail.geojson"):
        trees.area_visible(on)
    assert trees.area_visible(cfg) == [], "off, and no file asked for"
    # the value: a number of meters, no less than a LiDAR cell (a thinner strip, rasterized by cell
    # centers, is a broken line that guards part of the track), or None for off. true was taken as 1.0 m
    rail_file(("rail", (0, 102, 140, 102)))
    for bad in (True, False, 0, 0.0, -1, 0.3, 0.49, "2", [2], float("nan"), float("inf")):
        with pytest.raises(ValueError, match="rail_visible_m"):
            trees.area_visible({**cfg, "trees_lidar": {"rail_visible_m": bad}})
    (cell,) = trees.area_visible({**cfg, "trees_lidar": {"rail_visible_m": lidar.RES_M}})
    assert cell.bounds == pytest.approx((-0.5, 101.5, 140.5, 102.5), abs=0.02), "one cell to each side is the least"
    assert trees.area_visible({**cfg, "trees_lidar": {"rail_visible_m": None}}) == []


# --- in sight: a trolley's track where it runs on ground of its own (round R2) ------------------


@pytest.fixture()
def trolley(tmp_path, monkeypatch):
    """An area on disk for area_trees. A trolley along the parallel n = 102: west of e = 70 it runs in a
    street (the street's centre line is the track's: a roadway 5 m to each side), east of it on ground of
    its own. A railway along n = 30. Four trees on the camera's side of a track (it looks north-east): at
    e = 40 beside the street, at e = 100 nine meters south of the trolley's own ground, at e = 125 four
    meters south of it, at e = 60 nine meters south of the railway. Returns the scene, the config and
    write(name, features): data/raw's <area>_<name>, lines given in local meters."""
    from pixelmedia.projection import local_frame

    s = Scene()
    for e, n in ((40, 93), (100, 93), (125, 98), (60, 21)):
        s.tree(e, n, 5.0, 15.0)
    cfg = {"name": "t_tram", "bbox_wgs84": [-75.40, 39.91, -75.38, 39.93], "projection_origin": [-75.39, 39.92],
           "camera": {"view_bearing_deg": 54, "elevation_deg": 45, "meters_per_pixel": 0.293}}
    frame = local_frame(cfg)

    def write(name, features):
        """features: [(properties, [(e, n), ...])] for a GeoJSON file of lines; anything else is written as JSON."""
        if not name.endswith(".geojson"):
            (tmp_path / f"t_tram_{name}").write_text(features if isinstance(features, str) else json.dumps(features))
            return
        out = []
        for props, points in features:
            lon, lat = frame.to_wgs84(np.array([q[0] for q in points], float), np.array([q[1] for q in points], float))
            out.append({"type": "Feature", "properties": props,
                        "geometry": {"type": "LineString", "coordinates": [[float(a), float(b)] for a, b in zip(lon, lat)]}})
        (tmp_path / f"t_tram_{name}").write_text(json.dumps({"type": "FeatureCollection", "features": out}))

    write("rail.geojson", TROLLEY_RAIL)
    write("streets.geojson", TROLLEY_STREETS)
    monkeypatch.setattr(sources, "RAW", tmp_path)
    monkeypatch.setattr(landcover, "path", lambda c: tmp_path / "landcover.tif")
    (tmp_path / "landcover.tif").write_bytes(b"")
    monkeypatch.setattr(landcover, "class_grid_local", lambda c, res, bounds: s.classes)
    monkeypatch.setattr(lidar, "load_layers", lambda c, members: {"dsm": s.dsm, "ground": s.ground, "low": s.low,
                                                                  "origin": ORIGIN, "res": RES})
    return s, cfg, write


TROLLEY_RAIL = [({"railway": "tram", "osm_id": 1}, [(0, 102), (140, 102)]),
                ({"railway": "rail", "osm_id": 2}, [(0, 30), (140, 30)])]
TROLLEY_STREETS = [({"highway": "residential", "osm_id": 11}, [(-10, 102), (70, 102)])]
TROLLEY_TREES = ((40, 93), (100, 93), (125, 98), (60, 21))  # by the street, by the bed, close to the bed, by the railway


def _cells(s, e0, n0, e1, n1):
    return trees.rasterize([box(e0, n0, e1, n1)], s.dsm.shape, ORIGIN, RES)


def test_area_trees_keeps_a_trolleys_own_ground_in_sight_and_not_its_street(trolley):
    # Round R2: with the tracks painted into the ground, balls stood on the bed of Media's trolley east of
    # Providence Road and hid its double track. "rail_visible_m" leaves tram tracks out, because a trolley
    # runs in a street between the street trees: right in the street, wrong where it has ground of its own
    s, cfg, _ = trolley
    usual, qa0 = trees.area_trees(cfg, buildings=[], region=None)
    assert len(usual) == 4 and min(t[2] for t in usual) > 4.5
    assert "shrunk_for_view" not in qa0 and "kept_in_sight" not in qa0, "off unless the config asks"
    own, street, railway = _cells(s, 70, 100, 140, 104), _cells(s, 0, 100, 70, 104), _cells(s, 0, 28, 140, 32)
    assert _hidden_cells(usual, own) > 100 and _hidden_cells(usual, street) > 100 and _hidden_cells(usual, railway) > 100
    on = {**cfg, "trees_lidar": {"tram_visible_m": 2.0}}
    found, qa = trees.area_trees(on, buildings=[], region=None)
    # what is kept: the track from the street's end on, 2 m to each side, square where it leaves the roadway
    # and where it ends (the railway's strip has round ends: a track does not end in a street)
    kept = trees.kept_in_sight(on)
    (strip,) = kept["tram_visible_m"]
    assert list(kept) == ["tram_visible_m"] and strip.bounds == pytest.approx((70, 100, 140, 104), abs=0.02)
    assert strip.area == pytest.approx(70 * 4, abs=0.1) and [g.wkb for g in trees.area_visible(on)] == [strip.wkb]
    assert _hidden_cells(found, own) == 0, "the trolley's own ground is in sight"
    assert _hidden_cells(found, street) == _hidden_cells(usual, street), "in the street nothing changes"
    assert _hidden_cells(found, railway) == _hidden_cells(usual, railway), "nor along the railway: that is another option"
    by_street, by_bed, close, by_railway = (_near(found, e, n, 3.0) for e, n in TROLLEY_TREES)
    was_by_street, was_by_bed, _, was_by_railway = (_near(usual, e, n, 3.0) for e, n in TROLLEY_TREES)
    assert by_street == was_by_street and by_railway == was_by_railway
    assert len(by_bed) == 1 and 1.5 <= by_bed[0][2] < 4.0 and by_bed[0][:2] == was_by_bed[0][:2], "9 m off: smaller"
    assert close == [], "4 m off: no ball of 1.5 m fits"
    assert found == s.place(buildings=[], forbidden=trees.area_forbidden(on), keep_visible=[strip], view=VIEW,
                            params=trees.parameters(on))
    # the QA says what the option did
    assert qa["kept_in_sight"] == {"tram_visible_m": {
        "half_width_m": 2.0, "cells": int(own.sum()), "shrunk": 1, "dropped": 1, "shrunk_in_region": 1,
        "dropped_in_region": 1}}
    assert (qa["shrunk_for_view"], qa["dropped_for_view"], qa["trees"]) == (1, 1, 3) and json.loads(json.dumps(qa)) == qa
    # ... also of the balls the list holds, when a region cuts it: the tree that was dropped stood outside
    cut, cut_qa = trees.area_trees(on, buildings=[], region=box(0, 0, 110, 140))
    assert cut == [t for t in found if t[0] < 110] and len(cut) == 3
    assert cut_qa["kept_in_sight"]["tram_visible_m"] == {
        "half_width_m": 2.0, "cells": int(own.sum()), "shrunk": 1, "dropped": 1, "shrunk_in_region": 1,
        "dropped_in_region": 0}
    # ... and the other way round: a region east of the tree that shrank holds the dropped one alone (review
    # of round R2b: with the shrunk tree inside every region tried, "shrunk_in_region" could count the grid)
    east, east_qa = trees.area_trees(on, buildings=[], region=box(110, 0, 140, 140))
    assert east == [] and east_qa["trees"] == 0
    assert east_qa["kept_in_sight"]["tram_visible_m"] == {
        "half_width_m": 2.0, "cells": int(own.sum()), "shrunk": 1, "dropped": 1, "shrunk_in_region": 0,
        "dropped_in_region": 1}
    # a wider strip, a smaller ball; the camera on the other side spares the trees south of the track
    wide = trees.area_trees({**cfg, "trees_lidar": {"tram_visible_m": 3.0}}, buildings=[], region=None)[0]
    assert _near(wide, 100, 93, 3.0)[0][2] < by_bed[0][2]
    back = trees.area_trees({**on, "camera": {**cfg["camera"], "view_bearing_deg": 234}}, buildings=[], region=None)[0]
    assert back == usual


def test_the_railways_and_the_trolleys_ground_are_kept_together_and_each_alone(trolley):
    s, cfg, _ = trolley
    usual, _ = trees.area_trees(cfg, buildings=[], region=None)
    tram, tram_qa = trees.area_trees({**cfg, "trees_lidar": {"tram_visible_m": 2.0}}, buildings=[], region=None)
    rail, rail_qa = trees.area_trees({**cfg, "trees_lidar": {"rail_visible_m": 2.0}}, buildings=[], region=None)
    both_cfg = {**cfg, "trees_lidar": {"rail_visible_m": 2.0, "tram_visible_m": 2.0}}
    both, qa = trees.area_trees(both_cfg, buildings=[], region=None)
    kept = trees.kept_in_sight(both_cfg)
    assert list(kept) == ["rail_visible_m", "tram_visible_m"] and [len(v) for v in kept.values()] == [1, 1]
    assert kept["rail_visible_m"][0].bounds == pytest.approx((-2, 28, 142, 32), abs=0.02)
    assert len(trees.area_visible(both_cfg)) == 2
    by_railway = lambda found: _near(found, 60, 21, 3.0)  # noqa: E731
    by_trolley = lambda found: [t for t in found if t[1] > 60]  # noqa: E731
    # each option does to its own track's trees what it does alone, and leaves the other's
    assert by_railway(both) == by_railway(rail) != by_railway(usual) and by_railway(tram) == by_railway(usual)
    assert by_trolley(both) == by_trolley(tram) != by_trolley(usual) and by_trolley(rail) == by_trolley(usual)
    for cells in (_cells(s, 70, 100, 140, 104), _cells(s, 0, 28, 140, 32)):
        assert _hidden_cells(both, cells) == 0
    did = qa["kept_in_sight"]
    assert list(did) == ["rail_visible_m", "tram_visible_m"]
    assert (did["rail_visible_m"]["shrunk"], did["rail_visible_m"]["dropped"]) == (1, 0)
    assert did["tram_visible_m"] == tram_qa["kept_in_sight"]["tram_visible_m"]
    assert (qa["shrunk_for_view"], qa["dropped_for_view"]) == (2, 1)
    # each option's width stands under its own name: the trolley's strip half a meter wider than the railway's
    # (review of round R2b: with both at 2.0 the QA could give the railway's width under both names)
    wider = trees.area_trees({**cfg, "trees_lidar": {"rail_visible_m": 2.0, "tram_visible_m": 2.5}}, buildings=[],
                             region=None)[1]["kept_in_sight"]
    assert [(name, ground["half_width_m"]) for name, ground in wider.items()] == [("rail_visible_m", 2.0),
                                                                                  ("tram_visible_m", 2.5)]
    assert wider["rail_visible_m"] == did["rail_visible_m"]
    assert wider["tram_visible_m"]["cells"] == int(_cells(s, 70, 99.5, 140, 104.5).sum())
    assert wider["tram_visible_m"]["cells"] > did["tram_visible_m"]["cells"]
    # the railway's option alone: its QA is the one it always was, without the names
    assert "kept_in_sight" not in rail_qa and (rail_qa["shrunk_for_view"], rail_qa["dropped_for_view"]) == (1, 0)
    # place() with named ground: the trees of the same ground without names, and the counts by name
    strips = {name: _cells(s, *at) for name, at in (("a", (70, 100, 140, 104)), ("b", (0, 28, 140, 32)))}
    args = dict(buildings=[], forbidden=trees.area_forbidden(both_cfg), view=VIEW, detail=True)
    named, info = s.place(keep_visible=strips, **args)
    plain, was = s.place(keep_visible=strips["a"] | strips["b"], **args)
    assert named == plain == both and "kept_in_sight" not in was["counts"]
    assert {k: v for k, v in info["counts"].items() if k != "kept_in_sight"} == was["counts"]
    assert info["counts"]["kept_in_sight"] == {
        "a": {"cells": int(strips["a"].sum()), "shrunk": 1, "dropped": 1, "shrunk_in_region": 1, "dropped_in_region": 1},
        "b": {"cells": int(strips["b"].sum()), "shrunk": 1, "dropped": 0, "shrunk_in_region": 1, "dropped_in_region": 0}}
    assert s.place(keep_visible={}, **args)[0] == usual, "no ground under any name: no rule"
    # a ball that hides ground of two names counts under both
    twice = s.place(keep_visible={"a": strips["a"], "again": strips["a"]}, **args)[1]["counts"]["kept_in_sight"]
    assert twice["a"] == twice["again"] and twice["a"]["shrunk"] == 1
    # on a grid without a tree the counts still name each ground, with its cells and nothing done for it
    none, bare = Scene().place(keep_visible=strips, view=VIEW, detail=True)
    assert none == [] and (bare["counts"]["shrunk_for_view"], bare["counts"]["dropped_for_view"]) == (0, 0)
    assert bare["counts"]["kept_in_sight"] == {
        name: {"cells": int(cells.sum()), "shrunk": 0, "dropped": 0, "shrunk_in_region": 0, "dropped_in_region": 0}
        for name, cells in strips.items()}


def test_a_light_rail_track_is_kept_in_sight_as_a_trams_is(trolley):
    # STREET_RAIL is tram and light_rail: neither is the railway's ("rail_visible_m" leaves both out), and where
    # either runs on ground of its own "tram_visible_m" keeps it in sight (review of round R2b: no test had a
    # light_rail way, and the option could have asked the rail paint for the tram's ground alone)
    s, cfg, write = trolley
    on = {**cfg, "trees_lidar": {"tram_visible_m": 2.0}}
    as_tram = trees.area_trees(on, buildings=[], region=None)
    (tram_strip,) = trees.kept_in_sight(on)["tram_visible_m"]
    write("rail.geojson", [({"railway": "light_rail", "osm_id": 1}, [(0, 102), (140, 102)]), TROLLEY_RAIL[1]])
    (strip,) = trees.kept_in_sight(on)["tram_visible_m"]
    assert strip.bounds == pytest.approx((70, 100, 140, 104), abs=0.02) and strip.equals_exact(tram_strip, 1e-6)
    assert trees.area_trees(on, buildings=[], region=None) == as_tram
    assert _hidden_cells(as_tram[0], _cells(s, 70, 100, 140, 104)) == 0
    # a line whose tag changes on its way: a tram way that goes on as a light_rail way is kept to its end
    write("rail.geojson", [({"railway": "tram", "osm_id": 1}, [(0, 102), (100, 102)]),
                           ({"railway": "light_rail", "osm_id": 3}, [(100, 102), (140, 102)]), TROLLEY_RAIL[1]])
    (strip,) = trees.kept_in_sight(on)["tram_visible_m"]
    assert strip.bounds == pytest.approx((70, 100, 140, 104), abs=0.02) and strip.area == pytest.approx(70 * 4, abs=0.1)
    assert trees.area_trees(on, buildings=[], region=None) == as_tram
    # and the railway's option keeps neither kind
    rail_only = trees.kept_in_sight({**cfg, "trees_lidar": {"rail_visible_m": 2.0}})["rail_visible_m"]
    assert [g.bounds for g in rail_only] == [pytest.approx((-2, 28, 142, 32), abs=0.02)]


def test_without_the_trolleys_option_the_trees_need_nothing_of_the_rail_paint(trolley, monkeypatch):
    import sys

    s, cfg, write = trolley
    usual, qa0 = trees.area_trees(cfg, buildings=[], region=None)
    rail_only = {**cfg, "trees_lidar": {"rail_visible_m": 2.0}}
    rail, rail_qa = trees.area_trees(rail_only, buildings=[], region=None)
    # the rail paint cannot be imported, and the replies it would read are not what was fetched: nothing minds
    assert not hasattr(trees, "railpaint"), "the module does not import the rail paint"
    import pixelmedia

    monkeypatch.setitem(sys.modules, "pixelmedia.railpaint", None)
    monkeypatch.delattr(pixelmedia, "railpaint", raising=False)  # as in a process that never imported it
    for name in ("rail_overpass.json", "streets_overpass.json"):
        write(name, "<html>not what was fetched</html>")
    for off in ({}, {"tram_visible_m": None}, {"tram_visible_m": None, "radius_max_m": 6.5}):
        config = {**cfg, "trees_lidar": off}
        assert trees.area_trees(config, buildings=[], region=None) == (usual, qa0)
        assert trees.kept_in_sight(config) == {} and trees.area_visible(config) == []
    assert trees.area_trees(rail_only, buildings=[], region=None) == (rail, rail_qa), "the railway's option neither"
    assert trees.area_trees({**rail_only, "trees_lidar": {"rail_visible_m": 2.0, "tram_visible_m": None}},
                            buildings=[], region=None) == (rail, rail_qa)
    assert trees.DEFAULTS["tram_visible_m"] is None
    # set, it asks the rail paint where a roadway is (and does not make up an answer without it)
    with pytest.raises(ImportError):
        trees.kept_in_sight({**cfg, "trees_lidar": {"tram_visible_m": 2.0}})


def test_under_a_bridge_and_in_a_crossing_the_trolley_is_not_kept_in_sight(trolley):
    # Where a track is on ground of its own is the rail paint's rule (railpaint.own_ground): a road crossed at
    # grade is a roadway, a way of the streets file that the Overpass reply tags as a bridge is a deck over
    # the track, a path at grade is neither
    s, cfg, write = trolley
    on = {**cfg, "trees_lidar": {"tram_visible_m": 2.0}}
    path = ({"highway": "footway", "osm_id": 12}, [(110, 60), (110, 130)])
    write("streets.geojson", [*TROLLEY_STREETS, path])
    (strip,) = trees.kept_in_sight(on)["tram_visible_m"]
    assert strip.bounds == pytest.approx((70, 100, 140, 104), abs=0.02), "a footpath across the track: no roadway"
    write("streets_overpass.json", {"elements": [{"type": "way", "id": 12, "tags": {"bridge": "yes"}}]})
    west, east = sorted(trees.kept_in_sight(on)["tram_visible_m"], key=lambda g: g.bounds[0])
    assert west.bounds == pytest.approx((70, 100, 108, 104), abs=0.02), "a footbridge: 2 m of deck to each side"
    assert east.bounds == pytest.approx((112, 100, 140, 104), abs=0.02)
    write("streets_overpass.json", {"elements": [{"type": "way", "id": 12, "tags": {}}]})
    assert len(trees.kept_in_sight(on)["tram_visible_m"]) == 1
    # a road across the track: its roadway (5 m to each side) is no ground of the track's own
    write("streets.geojson", [*TROLLEY_STREETS, ({"highway": "residential", "osm_id": 13}, [(110, 60), (110, 130)])])
    west, east = sorted(trees.kept_in_sight(on)["tram_visible_m"], key=lambda g: g.bounds[0])
    assert west.bounds == pytest.approx((70, 100, 105, 104), abs=0.02) and east.bounds == pytest.approx((115, 100, 140, 104), abs=0.02)
    # and the trees follow the ground that is kept: with the street all along the track's own ground gone...
    write("streets.geojson", [])
    (strip,) = trees.kept_in_sight(on)["tram_visible_m"]
    assert strip.bounds == pytest.approx((0, 100, 140, 104), abs=0.02), "no street: the whole track is on its own ground"
    found, _ = trees.area_trees(on, buildings=[], region=None)
    usual, _ = trees.area_trees(cfg, buildings=[], region=None)
    assert _near(found, 40, 93, 3.0) != _near(usual, 40, 93, 3.0), "the tree that stood by the street now hides kept ground"
    assert _hidden_cells(found, _cells(s, 0, 100, 140, 104)) == 0
    # a tram track in a tunnel is not in sight at all (the rail file's reply says which way is one)
    write("rail_overpass.json", {"elements": [{"type": "way", "id": 1, "tags": {"tunnel": "yes"}}]})
    with pytest.raises(ValueError, match="tram_visible_m.*holds no tram track"):
        trees.kept_in_sight(on)


def test_a_trolley_option_that_cannot_act_is_refused_by_its_name(trolley, tmp_path):
    s, cfg, write = trolley
    on = {**cfg, "trees_lidar": {"tram_visible_m": 2.0}}
    quiet = dict(buildings=[], region=None)
    # the value: a number of meters, no less than a LiDAR cell, or None for off
    for bad in (True, False, 0, 0.0, -1, 0.3, 0.49, "2", [2], float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tram_visible_m"):
            trees.kept_in_sight({**cfg, "trees_lidar": {"tram_visible_m": bad}})
        with pytest.raises(ValueError, match="tram_visible_m"):
            trees.area_trees({**cfg, "trees_lidar": {"tram_visible_m": bad}}, **quiet)
    (cell,) = trees.area_visible({**cfg, "trees_lidar": {"tram_visible_m": lidar.RES_M}})
    assert cell.bounds == pytest.approx((70, 101.5, 140, 102.5), abs=0.02), "one cell to each side is the least"
    # a bad value of the one option is named as that option's, whatever the other holds
    with pytest.raises(ValueError, match="tram_visible_m"):
        trees.kept_in_sight({**cfg, "trees_lidar": {"rail_visible_m": 2.0, "tram_visible_m": True}})
    with pytest.raises(ValueError, match="rail_visible_m"):
        trees.kept_in_sight({**cfg, "trees_lidar": {"rail_visible_m": True, "tram_visible_m": 2.0}})
    # no camera: what a ball hides depends on where it is seen from
    with pytest.raises(ValueError, match="tram_visible_m.*camera"):
        trees.area_trees({k: v for k, v in on.items() if k != "camera"}, **quiet)
    # a file of the rail paint's that cannot be read
    write("streets_overpass.json", "<html>not what was fetched</html>")
    with pytest.raises(ValueError, match="tram_visible_m.*t_tram_streets_overpass.json"):
        trees.area_trees(on, **quiet)
    (tmp_path / "t_tram_streets_overpass.json").unlink()
    # the whole trolley in a street: nothing of it on ground of its own
    write("streets.geojson", [({"highway": "residential", "osm_id": 11}, [(-10, 102), (150, 102)])])
    with pytest.raises(ValueError, match="tram_visible_m.*ground of its own"):
        trees.kept_in_sight(on)
    with pytest.raises(ValueError, match="tram_visible_m.*ground of its own"):
        trees.area_trees(on, **quiet)
    assert "shrunk_for_view" not in trees.area_trees(cfg, **quiet)[1], "no option: no rule, no error"
    write("streets.geojson", TROLLEY_STREETS)
    # no trolley in the file (said as that, not as a trolley that never leaves its street)
    write("rail.geojson", TROLLEY_RAIL[1:])
    with pytest.raises(ValueError, match="tram_visible_m.*holds no tram track"):
        trees.kept_in_sight(on)
    with pytest.raises(ValueError, match="tram_visible_m.*holds no tram track"):
        trees.area_trees(on, **quiet)
    # ... and with both options set the message names the one that cannot act
    both = {**cfg, "trees_lidar": {"rail_visible_m": 2.0, "tram_visible_m": 2.0}}
    with pytest.raises(ValueError, match="tram_visible_m.*holds no tram track"):
        trees.area_trees(both, **quiet)
    write("rail.geojson", TROLLEY_RAIL[:1])
    with pytest.raises(ValueError, match="rail_visible_m.*no railway"):
        trees.area_trees(both, **quiet)
    assert len(trees.area_trees(on, **quiet)[0]) == 3, "the trolley's option alone needs no railway"
    # a trolley five kilometers north of the grid: the rule would do nothing
    write("rail.geojson", [({"railway": "tram", "osm_id": 1}, [(0, 5102), (140, 5102)]), TROLLEY_RAIL[1]])
    assert len(trees.kept_in_sight(on)["tram_visible_m"]) == 1
    with pytest.raises(ValueError, match="tram_visible_m.*no cell"):
        trees.area_trees(on, **quiet)
    with pytest.raises(ValueError, match="tram_visible_m.*no cell"):
        trees.area_trees(both, **quiet)
    # no rail file at all
    (tmp_path / "t_tram_rail.geojson").unlink()
    with pytest.raises(FileNotFoundError, match="tram_visible_m.*t_tram_rail.geojson"):
        trees.kept_in_sight(on)
    with pytest.raises(FileNotFoundError, match="rail_visible_m.*t_tram_rail.geojson"):
        trees.kept_in_sight(both)
    assert trees.kept_in_sight(cfg) == {}, "off, and no file asked for"


def test_real_media_keeps_the_trolleys_own_bed_in_sight_and_not_state_street():
    """Media's own files (skips without them): the trolley runs in State
    Street for 1.1 km, where its street trees stay, and on a bed of its
    own east of Providence Road, where its two tracks are kept in sight."""
    import shapely

    from pixelmedia import railpaint
    from pixelmedia.projection import REPO_ROOT, load_config

    if not (REPO_ROOT / "config" / "media_borough.json").exists():
        pytest.skip("no Media config")
    cfg = load_config("media_borough")
    if not all((sources.RAW / f"media_borough_{name}").exists() for name in (
            "rail.geojson", "streets.geojson", "rail_overpass.json", "streets_overpass.json")):
        pytest.skip("Media's rail and streets files or their Overpass replies are not on this machine")
    kept = trees.kept_in_sight({**cfg, "trees_lidar": {"rail_visible_m": 2.0, "tram_visible_m": 2.5}})
    assert list(kept) == ["rail_visible_m", "tram_visible_m"]
    ground = shapely.union_all(kept["tram_visible_m"])
    by_id = {t["id"]: t["line"] for t in railpaint.area_lines(cfg)["tracks"]}
    own = by_id[327695672].interpolate(80.0)  # east of Providence Road, on its own bed
    assert ground.contains(own) and ground.contains(own.buffer(2.4)) and not ground.contains(own.buffer(6.0))
    state_street = by_id[12143296]  # the trolley's single track in the street
    assert not any(ground.intersects(state_street.interpolate(at).buffer(1.0)) for at in (100.0, 400.0, 700.0, 1000.0))
    # the two options keep different ground: no railway track lies in the trolley's
    assert not any(ground.intersects(t["line"]) for t in railpaint.area_lines(cfg)["tracks"] if t["railway"] == "rail")


def test_without_land_cover_or_lowest_returns(town):
    s, house, _, _ = town
    lidar_only = s.place(buildings=[house], classes=None)
    assert len(_near(lidar_only, 25, 115, 5.0)) == 1 and len(_near(lidar_only, 60, 115, 2.5)) == 1
    assert not [t for t in lidar_only if abs(t[0] - 90.25) < 4 and 90 < t[1] < 135]
    assert not _near(lidar_only, 108.5, 111.5, 8.0)  # the tent is solid: one return height
    no_low = s.place(buildings=[house], low=None)
    assert len(_near(no_low, 25, 115, 5.0)) == 1
    assert _near(no_low, 108.5, 111.5, 8.0)  # nothing tells the tent from a crown now


def test_an_empty_scene_has_no_trees():
    s = Scene()
    found, detail = s.place(detail=True)
    assert found == [] and detail["counts"]["trees"] == 0 and trees.summary(found) == {"trees": 0}
    s.house(20, 20, 40, 34)
    assert s.place(buildings=[box(20, 20, 40, 34)]) == []
    assert s.place() == []  # an unmapped house is a roof to the built-in test


def test_summary_counts_every_tree_once(town):
    _, _, found, _ = town
    info = trees.summary(found)
    assert info["trees"] == len(found) == sum(info["radius_hist"].values())
    assert info["radius_m"]["min"] >= 1.5 and info["radius_m"]["max"] <= 6.5
    assert info["crown_area_m2"] == pytest.approx(sum(np.pi * t[2] ** 2 for t in found), abs=1.0)


def test_area_forbidden_reads_roads_rail_and_water(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "RAW", tmp_path)
    cfg = {"name": "t_trees", "bbox_wgs84": [-75.40, 39.91, -75.38, 39.93], "projection_origin": [-75.39, 39.92],
           "wgs84_to_nad83_m": [0.4, -1.0]}
    from pixelmedia.projection import local_frame

    frame = local_frame(cfg)

    def lonlat(points):
        lon, lat = frame.to_wgs84(np.array([p[0] for p in points], float), np.array([p[1] for p in points], float))
        return [[float(a), float(b)] for a, b in zip(lon, lat)]

    def write(name, features):
        (tmp_path / f"t_trees_{name}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": props, "geometry": {"type": kind, "coordinates": coords}}
            for props, kind, coords in features]}))

    write("streets", [({"highway": "residential"}, "LineString", lonlat([(0, 0), (100, 0)])),
                      ({"highway": "footway"}, "LineString", lonlat([(0, 50), (100, 50)])),
                      ({"highway": "service"}, "LineString", lonlat([(0, 80), (100, 80)]))])
    write("rail", [({"railway": "rail"}, "LineString", lonlat([(0, -40), (100, -40)])),
                   ({"railway": "tram"}, "LineString", lonlat([(0, -80), (100, -80)]))])
    write("water", [({}, "Polygon", [lonlat([(200, 0), (220, 0), (220, 20), (200, 20), (200, 0)])])])
    shapes = trees.area_forbidden(cfg)
    assert len(shapes) == 4  # the footway and the driveway are not roadway
    road, tram, rail, water = shapes
    # OpenStreetMap's lines are moved into the working frame (0.4 m east, 1.0 m south); a road and a tram
    # track are widened by 2.5 m, a railway by 5 m
    assert road.bounds == pytest.approx((-2.1, -3.5, 102.9, 1.5), abs=0.02)
    assert tram.bounds == pytest.approx((-2.1, -83.5, 102.9, -78.5), abs=0.02)
    assert rail.bounds == pytest.approx((-4.6, -46.0, 105.4, -36.0), abs=0.02)
    assert water.bounds == pytest.approx((200, 0, 220, 20), abs=0.02)  # the water file is in the working frame already
    wide = trees.area_forbidden(cfg, trees.parameters(road_half_width_m=5.0, rail_half_width_m=0))
    assert len(wide) == 3 and wide[0].bounds == pytest.approx((-4.6, -6.0, 105.4, 4.0), abs=0.02)
    assert trees.area_forbidden({**cfg, "name": "nothing_here"}) == []


def test_area_trees_puts_the_areas_files_together(town, tmp_path, monkeypatch):
    s, house, _, _ = town
    cfg = {"name": "t_trees", "bbox_wgs84": [-75.40, 39.91, -75.38, 39.93], "projection_origin": [-75.39, 39.92],
           "trees_lidar": {"radius_max_m": 5.0}}
    from pixelmedia.projection import local_frame

    frame = local_frame(cfg)
    lon, lat = frame.to_wgs84(np.array([20.0, 20.0]), np.array([100.0, 130.0]))  # a road past the lone tree's west side
    (tmp_path / "t_trees_streets.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"highway": "residential"},
         "geometry": {"type": "LineString", "coordinates": [[float(a), float(b)] for a, b in zip(lon, lat)]}}]}))
    (tmp_path / "landcover.tif").write_bytes(b"")
    monkeypatch.setattr(sources, "RAW", tmp_path)
    asked = []

    def load_layers(c, members):
        asked.append(tuple(members))
        return {"dsm": s.dsm, "ground": s.ground, "low": s.low, "origin": ORIGIN, "res": RES}

    monkeypatch.setattr(lidar, "load_layers", load_layers)
    monkeypatch.setattr(landcover, "path", lambda c: tmp_path / "landcover.tif")
    monkeypatch.setattr(landcover, "class_grid_local", lambda c, res, bounds: s.classes)
    found, qa = trees.area_trees(cfg, buildings=[house], region=None)
    assert asked == [("dsm", "ground", "low")]
    params = trees.parameters(cfg)
    road = trees.area_forbidden(cfg, params)
    assert len(road) == 1 and road[0].bounds == pytest.approx((17.5, 97.5, 22.5, 132.5), abs=0.01)
    assert found == s.place(buildings=[house], forbidden=road, params=params)
    assert max(t[2] for t in found) == 5.0  # the config's "trees_lidar" override
    assert not [t for t in found if road[0].contains(Point(t[0], t[1]))]
    assert qa["trees"] == len(found) == sum(qa["radius_hist"].values()) and qa["moved"] >= 1
    assert json.loads(json.dumps(qa)) == qa  # the QA goes into a JSON file as it is
    again, _, detail = trees.area_trees(cfg, buildings=[house], region=box(0, 0, 70, 140), detail=True)
    assert again == [t for t in found if t[0] < 70] and len(detail["why"]) == len(again)
    with pytest.raises(ValueError, match="region"):
        trees.area_trees(cfg, buildings=[house], region="frames")
    with pytest.raises(ValueError, match="roof mask"):
        trees.area_trees(cfg, buildings=[house], roof=np.zeros((3, 3), dtype=bool), region=None)
    # the roofs module's mask replaces the built-in test: with nothing marked as roof and no building given,
    # the house is a clump of tall cells like any other... but a solid one, so still no tree
    bare, _ = trees.area_trees(cfg, buildings=[], roof=np.zeros(s.dsm.shape, dtype=bool), region=None)
    assert not [t for t in bare if house.contains(Point(t[0], t[1]))]


def test_area_trees_works_without_the_lowest_returns(town, tmp_path, monkeypatch):
    s, house, _, _ = town
    cfg = {"name": "t_old_cache", "bbox_wgs84": [-75.40, 39.91, -75.38, 39.93], "projection_origin": [-75.39, 39.92]}
    monkeypatch.setattr(sources, "RAW", tmp_path)
    monkeypatch.setattr(landcover, "path", lambda c: tmp_path / "absent.tif")

    def load_layers(c, members):
        if "low" in members:
            raise ValueError("the cache has no low grid")
        return {"dsm": s.dsm, "ground": s.ground, "origin": ORIGIN, "res": RES}

    monkeypatch.setattr(lidar, "load_layers", load_layers)
    found, qa = trees.area_trees(cfg, buildings=[house], region=None)
    assert found == s.place(buildings=[house], classes=None, low=None) and qa["confirmed"] == 0


def test_real_media_block():
    """A 300 m block of Media's real data: sane counts, nothing in a house,
    nothing on a road. Skips without the LiDAR cache and the land cover."""
    from pixelmedia import footprints, preview
    from pixelmedia.projection import REPO_ROOT, load_config

    if not (REPO_ROOT / "config" / "media_borough.json").exists():
        pytest.skip("no Media config")
    cfg = load_config("media_borough")
    if not (lidar.grid_cache_path(cfg).exists() and landcover.path(cfg).exists()
            and footprints.buildings_path(cfg).exists()):
        pytest.skip("Media's LiDAR grid, land cover or footprints are not on disk")
    layers = lidar.load_layers(cfg, ("dsm", "ground", "low"))
    filled = lidar.filled_ground(layers["ground"])
    origin, res = layers["origin"], layers["res"]
    e0, n1 = -550.0, 310.0  # the leafy north-west: North Lemon Street
    c0, r0, size = int((e0 - origin[0]) / res), int((origin[1] - n1) / res), 600
    win = (slice(r0, r0 + size), slice(c0, c0 + size))
    w_origin = (origin[0] + c0 * res, origin[1] - r0 * res)
    bounds = (w_origin[0], w_origin[1] - size * res, w_origin[0] + size * res, w_origin[1])
    classes = landcover.class_grid_local(cfg, res, bounds)
    block = box(*bounds)
    houses = [g for _, g in preview.load_footprints(cfg) if g.intersects(block)]
    args = dict(low=layers["low"][win], filled=filled[win], classes=classes, buildings=houses, detail=True)
    found, detail = trees.place(layers["dsm"][win], layers["ground"][win], w_origin, res, **args)
    assert trees.place(layers["dsm"][win], layers["ground"][win], w_origin, res, **args)[0] == found
    assert 300 < len(found) < 1500  # 9 ha, half of it under canopy
    radii = np.array([t[2] for t in found])
    assert radii.min() >= 1.5 and radii.max() <= 6.5
    import shapely

    gap = shapely.distance(shapely.points([t[:2] for t in found]), shapely.union_all(houses))
    assert np.all(gap >= 0.5 + 0.75 * radii - 0.02)
    rows = ((w_origin[1] - np.array([t[1] for t in found])) / res).astype(int)
    cols = ((np.array([t[0] for t in found]) - w_origin[0]) / res).astype(int)
    assert not detail["nogo"][rows, cols].any()
