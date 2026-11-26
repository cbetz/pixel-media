"""Dormant lawns in the leaf-off aerial: shift brown grass toward green inside
park polygons, nothing else."""

import numpy as np
import pytest

from pixelmedia import lawns
from pixelmedia.invented_water import _hsv

# Measured cluster colors from the 2024 aerial (atlas_indhall_fac ground)
GRASS = (148, 137, 98)  # Washington Square lawn: H 46, S 0.34, V 0.58
GRASS_DARK = (126, 115, 80)  # the same lawn in part shade: V 0.49
PATH = (191, 184, 158)  # Mall paths: S 0.17, V 0.75
PALE = (236, 236, 222)  # paving: S 0.06, V 0.93
SHADOW = (42, 43, 44)
CLAY = (182, 112, 72)  # a ball-field infield: H 22
ROOF = (148, 137, 98)  # a roof the same color as the lawn (outside the region: excluded footprint)


def _tile(colors):
    return np.array([colors], np.uint8)


def test_dormant_grass_turns_green_and_keeps_its_texture():
    px = _tile([GRASS, GRASS_DARK])
    out = lawns.correct(px, np.ones(px.shape[:2], bool))
    h, s, v = _hsv(out[0])
    assert all(75 <= x <= 100 for x in h), h
    assert out[0, 0, 1] > out[0, 0, 0], "greener than red"
    v0 = _hsv(px[0])[2]
    assert np.allclose(v, v0, atol=0.01), "brightness (texture) kept"
    assert v[0] > v[1], "light and shaded grass stay distinct"


def test_paths_paving_shadows_and_clay_are_unchanged():
    px = _tile([PATH, PALE, SHADOW, CLAY])
    out = lawns.correct(px, np.ones(px.shape[:2], bool))
    assert np.array_equal(out, px)


def test_nothing_changes_outside_the_park_polygons():
    px = _tile([GRASS, ROOF])
    region = np.array([[True, False]])
    out = lawns.correct(px, region)
    assert not np.array_equal(out[0, 0], px[0, 0]) and np.array_equal(out[0, 1], px[0, 1])


def test_band_edges_are_soft():
    # A pixel just inside the band edge (S 0.224, between path and grass) moves
    # less than full grass, so there's no hard seam between lawn and path
    edge = _tile([(165, 155, 128), GRASS])
    out = lawns.correct(edge, np.ones(edge.shape[:2], bool))
    shift = np.abs(_hsv(out[0])[0] - _hsv(edge[0])[0])
    assert 0 < shift[0] < shift[1]


# ------------------------------------------------------------------ woods
# Leaf-off woods: the forest floor (leaf litter) reads as dormant grass in the
# March aerial, and the correction tinted 42% of atlas_wissahickon_fac's park
# pixels green. Woods are told apart from lawns under trees by LiDAR canopy
# cover around each point (cells > CANOPY_H_M above ground, within
# WOODS_RADIUS_M). Fixtures: 200 x 200 m patches of height above ground
# (0.5 m cells; NaN = no ground return or a building) from the area grids.

from pathlib import Path  # noqa: E402

FIX = Path(__file__).parent / "fixtures"


def _patch(name):
    return np.load(FIX / f"lawn_woods_{name}.npz")["h"].astype(np.float32)


def _center(weight):
    # The middle 100 m, where the 30 m window lies wholly inside the patch
    n = weight.shape[0]
    return weight[n // 4: 3 * n // 4, n // 4: 3 * n // 4]


def test_wissahickon_woods_are_woods():
    w, block = lawns.woods_grid(_patch("wissahickon"), 0.5)
    assert block == lawns.WOODS_BLOCK_M
    assert _center(w).mean() > 0.6


def test_lawns_under_city_trees_are_not_woods():
    # Washington Square and Clark Park: big trees over dormant lawns, which
    # the correction is meant to green
    for name in ("washington_sq", "clark_park"):
        assert _center(lawns.woods_grid(_patch(name), 0.5)[0]).mean() < 0.1, name


def test_woods_grid_on_synthetic_heights():
    rng = np.random.default_rng(0)
    h = np.zeros((400, 400), np.float32)
    h[:, :200] = np.where(rng.random((400, 200)) < 0.85, 18.0, 0.2)  # forest, west half
    yy, xx = np.mgrid[:400, :400]
    for cy, cx in ((100, 300), (300, 260), (200, 360)):  # three 12 m trees on the east lawn
        h[(yy - cy) ** 2 + (xx - cx) ** 2 < 12**2] = 15.0
    w, block = lawns.woods_grid(h, 0.5)
    k = int(block / 0.5)
    assert w[:, : 120 // k].mean() > 0.95  # deep in the forest
    assert w[:, 300 // k:].max() == 0.0  # lawn with scattered trees
    # No data counts as neither canopy nor ground
    h2 = h.copy()
    h2[:, 200:] = np.nan
    assert np.isfinite(lawns.woods_grid(h2, 0.5)[0]).all()


def test_sample_grid_nearest_and_outside():
    w = np.array([[0.0, 1.0], [0.5, 0.25]], np.float32)
    origin = (100.0, 50.0)  # west edge, north edge, local m
    e = np.array([100.5, 103.9, 101.0, 103.0, 99.0, 106.0])
    n = np.array([49.0, 49.0, 46.5, 46.5, 49.0, 49.0])
    got = lawns.sample_grid(w, origin, 2.0, e, n)
    assert np.allclose(got, [0.0, 1.0, 0.5, 0.25, 0.0, 0.0])


def test_float_region_scales_the_correction():
    px = _tile([GRASS, GRASS, GRASS])
    full = lawns.correct(px, np.ones(px.shape[:2], bool))
    out = lawns.correct(px, np.array([[1.0, 0.0, 0.5]]))
    assert np.array_equal(out[0, 0], full[0, 0])
    assert np.array_equal(out[0, 1], px[0, 1])
    h = _hsv(out[0])[0]
    assert _hsv(px[0])[0][2] < h[2] < h[0]


# ------------------------------------------------------------------ forest
# "lawn_woods_mode": "forest": leaf-off woods drawn as woods (forest green),
# not left as the brown aerial (the model drew those dark brown to black at
# the north|west_north join, seam median 3.44). Fixtures: 160 px crops of the
# 2024 aerial (5 px median, as on the ground texture) inside woods.

from PIL import Image  # noqa: E402


def _aerial(name):
    return np.asarray(Image.open(FIX / f"lawn_forest_{name}_aerial.png").convert("RGB"))


def test_forest_target_comes_from_the_rendered_tree_canopy():
    # render/render.js tints canopies HSL h 0.27-0.33, s 0.35-0.50, l 0.30-0.38
    h, s, v = lawns.FOREST["h"], lawns.FOREST["s"], np.mean(lawns.FOREST["v"])
    assert 0.27 * 360 <= h <= 0.33 * 360
    assert abs(h - lawns.TARGET_HUE) >= 15, "woods must read apart from mowed lawn"
    assert 0.3 <= v <= 0.6 and s >= 0.4


@pytest.mark.parametrize("name", ["wissahickon", "westfairmount"])
def test_woods_turn_forest_green_with_texture_and_no_dark_patches(name):
    rgb = _aerial(name)
    out = lawns.forest(rgb, np.ones(rgb.shape[:2], np.float32))
    h, s, v = _hsv(out)
    h0, s0, v0 = _hsv(rgb)
    paving = lawns.paving(rgb)
    assert paving.mean() < 0.05
    woods = ~paving
    lo, hi = lawns.FOREST_HUE_BAND
    assert ((h[woods] >= lo) & (h[woods] <= hi)).all()
    assert v[woods].min() >= lawns.FOREST["v"][0] - 0.01, "no black patches"
    assert v[woods].max() <= lawns.FOREST["v"][1] + 0.01
    # Texture kept: brightness keeps its order and some spread
    assert np.corrcoef(v0[woods], v[woods])[0, 1] > 0.95
    assert v[woods].std() > 0.03


def test_forest_leaves_lawns_alone_where_there_are_no_woods():
    rgb = _aerial("washington_sq")
    assert np.array_equal(lawns.forest(rgb, np.zeros(rgb.shape[:2], np.float32)), rgb)
    # Lawns under big city trees are almost never woods: the same 30 m share
    # and 0.65-0.75 fade as lawn_skip_woods, so a few blocks get a small
    # weight (Washington Square: 11% of blocks, mean 0.17) and almost none
    # are mostly woods
    for name, most in (("washington_sq", 0.01), ("clark_park", 0.03)):
        c = _center(lawns.woods_grid(_patch(name), 0.5)[0])
        assert (c > 0.5).mean() < most and c.mean() < 0.05, name


def test_forest_skips_paving_and_fades_with_weight():
    px = np.array([[(128, 128, 126), (120, 96, 70), (120, 96, 70)]], np.uint8)  # path, leaf litter x2
    out = lawns.forest(px, np.array([[1.0, 1.0, 0.5]], np.float32))
    assert np.array_equal(out[0, 0], px[0, 0])
    h = _hsv(out[0])[0]
    assert lawns.FOREST_HUE_BAND[0] <= h[1] <= lawns.FOREST_HUE_BAND[1]
    assert _hsv(px[0])[0][2] < h[2] < h[1]


def test_woods_edge_is_feathered_over_10_to_20_m():
    # A hard forest edge (the north|west_north crop, Nov. 3): the weight must
    # rise from 0.1 to 0.9 over 10-20 m, not within one 2 m block
    rng = np.random.default_rng(1)
    h = np.zeros((400, 400), np.float32)
    h[:, :200] = np.where(rng.random((400, 200)) < 0.9, 18.0, 0.2)
    w, block = lawns.woods_grid(h, 0.5, feather_m=lawns.WOODS_FEATHER_M)
    prof = w[40:60].mean(axis=0)
    i10 = int(np.argmax(prof < 0.9))
    i90 = int(np.argmax(prof < 0.1))
    assert 10.0 <= (i90 - i10) * block <= 20.0, (i10, i90, prof[i10 - 2:i90 + 2])


def test_feather_is_off_by_default_so_v9_scenes_reproduce():
    rng = np.random.default_rng(1)
    h = np.zeros((400, 400), np.float32)
    h[:, :200] = np.where(rng.random((400, 200)) < 0.9, 18.0, 0.2)
    w, block = lawns.woods_grid(h, 0.5)
    prof = w[40:60].mean(axis=0)
    i10, i90 = int(np.argmax(prof < 0.9)), int(np.argmax(prof < 0.1))
    assert (i90 - i10) * block <= 6.0


# ------------------------------------------------------------- woods trees
# Experiment (Nov. 3): woods drawn as rendered tree canopies at LiDAR
# treetops instead of a ground tint (forest mode invented lakes).


def test_canopy_trees_one_per_block_in_woods_only():
    rng = np.random.default_rng(2)
    h = np.zeros((400, 400), np.float32)
    h[:, :200] = np.where(rng.random((400, 200)) < 0.9, rng.uniform(8, 25, (400, 200)), 0.2)
    w, block = lawns.woods_grid(h, 0.5)
    origin = (0.0, 200.0)  # west, north edge (local m)
    trees = lawns.canopy_trees(h, 0.5, origin, w, block)
    assert trees, "woods get trees"
    xs = np.array([t[0] for t in trees]); ys = np.array([t[1] for t in trees])
    assert xs.max() < 100.0 + lawns.TREE_SPACING_M, "none on the open half"
    # About one per TREE_SPACING_M block over the wooded half (~100 x 200 m)
    n_blocks = (100 / lawns.TREE_SPACING_M) * (200 / lawns.TREE_SPACING_M)
    assert 0.6 * n_blocks <= len(trees) <= 1.05 * n_blocks
    assert all(lawns.TREE_RADIUS_M[0] <= t[2] <= lawns.TREE_RADIUS_M[1] for t in trees)
    # Treetops sit on high cells
    for x, y, _ in trees[:50]:
        c, r = int((x - origin[0]) / 0.5), int((origin[1] - y) / 0.5)
        assert h[r, c] > lawns.TREE_MIN_H_M


def test_canopy_trees_skip_nodata_and_lawns():
    h = np.full((200, 200), np.nan, np.float32)
    w = np.ones((50, 50), np.float32)
    assert lawns.canopy_trees(h, 0.5, (0.0, 100.0), w, 2.0) == []
    h = np.full((200, 200), 15.0, np.float32)
    assert lawns.canopy_trees(h, 0.5, (0.0, 100.0), np.zeros((50, 50), np.float32), 2.0) == []


def test_canopy_thins_toward_the_woods_edge():
    # Trees end in a wall at the woods-mask edge without thinning (test spot,
    # Nov. 3): density must rise from sparse at the edge to full ~15 m in
    rng = np.random.default_rng(3)
    h = np.zeros((600, 600), np.float32)
    h[:, :300] = np.where(rng.random((600, 300)) < 0.95, rng.uniform(10, 25, (600, 300)), 0.2)
    w, block = lawns.woods_grid(h, 0.5)
    trees = lawns.canopy_trees(h, 0.5, (0.0, 300.0), w, block)
    xs = np.array([t[0] for t in trees])
    edge = float(np.max(xs))  # outermost tree, near the woods edge (~150 m)
    outer = ((xs > edge - 10.0)).sum()  # last 10 m
    inner = ((xs > edge - 60.0) & (xs <= edge - 50.0)).sum()  # 10 m strip well inside
    assert inner > 0 and outer <= 0.6 * inner, (outer, inner)
    # Deterministic
    assert trees == lawns.canopy_trees(h, 0.5, (0.0, 300.0), w, block)


def test_neighbor_canopies_fill_in_beyond_the_own_lidar_box():
    # Germantown's frames at the Wissahickon reach past its LiDAR box, so its
    # scene had no treetops there while roxborough's did (Nov. 4). Treetops
    # from a neighbor's grid are added only outside the own box and inside
    # the area's rendered extent.
    from shapely.geometry import box

    own = [(10.0, 10.0, 4.0)]
    own_box = box(0, 0, 100, 100)
    extent = box(-50, -50, 150, 150)
    neighbor = [(20.0, 20.0, 4.0), (120.0, 20.0, 4.0), (300.0, 20.0, 4.0)]
    got = lawns.merge_canopy_trees(own, own_box, [neighbor], extent)
    assert got == [(10.0, 10.0, 4.0), (120.0, 20.0, 4.0)]



# ------------------------------------------------------------ land cover
# "lawn_correct": "landcover" (Media): the lawn mask is the land cover's
# Low Vegetation class, the colors are measured on the photo handed in, and
# grass in the sun and in the shade must come out as one green, without
# painting pavement, sand, tarps, brick or a pond. Synthetic yards; the
# last test reads Media's real data and skips without it.

import json  # noqa: E402

from pixelmedia import landcover as lc  # noqa: E402
from pixelmedia import phototone  # noqa: E402

YARD_GRASS = np.array([128.0, 118.0, 92.0])  # sunlit dormant lawn after the tone step: hue 43, S 0.28
CONCRETE = np.array([152.0, 151.0, 149.0])
SAND = np.array([195.0, 174.0, 142.0])  # a ball-field infield
TARP = np.array([60.0, 90.0, 170.0])
BRICK = np.array([150.0, 82.0, 62.0])
POND = np.array([34.0, 37.0, 33.0])  # Glen Providence Park's pond in the shade of its trees
YARD_SHADE = 0.36  # what a building's shadow leaves of the light
SUN, SHADE = slice(170, 300), slice(0, 130)  # rows; the shadow's edge is at row 150
BOXES = {  # name: (rows, cols) of things that lie inside the lawn mask
    "path": (slice(0, 300), slice(200, 212)),
    "sand": (slice(180, 220), slice(260, 300)),
    "tarp": (slice(240, 262), slice(310, 332)),
    "brick": (slice(240, 262), slice(230, 252)),
}


def _yard(seed=0, pond=False, cast=False, car_park=False):
    """(rgb, classes): a 300 x 500 px yard. Left 150 px a street, right 100
    px roofs from dark to white, between them a lawn (Low Vegetation) with
    a concrete path the land cover does not know, a sand patch, a tarp and
    a brick patio. The top half lies in a building's shadow, darker and
    bluer. With `pond`, a dark smooth pond in the shaded lawn. With `cast`,
    the camera's floor and gains of the untoned photo are put on top. With
    `car_park`, the lawn's right 150 px are asphalt that the land cover
    still calls Low Vegetation."""
    rng = np.random.default_rng(seed)
    h, w = 300, 500
    classes = np.full((h, w), lc.LOW_VEGETATION, np.uint8)
    classes[:, :150] = lc.ROADS
    classes[:, 400:] = lc.STRUCTURES
    scene = np.empty((h, w, 3))
    scene[:, :150] = (135.0 + rng.normal(0, 6.0, (h, 150)))[..., None]
    scene[:, 400:] = (np.linspace(55.0, 240.0, 100)[None, :] + rng.normal(0, 3.0, (h, 100)))[..., None]
    stripes = 1.0 + 0.05 * np.sin(np.arange(250) / 6.0)[None, :]  # mowing
    texture = np.exp(rng.normal(0, 0.06, (h, 250))) * stripes
    scene[:, 150:400] = YARD_GRASS * texture[..., None]
    for name, color in (("path", CONCRETE), ("sand", SAND), ("tarp", TARP), ("brick", BRICK)):
        rows, cols = BOXES[name]
        scene[rows, cols] = color + rng.normal(0, 2.0, scene[rows, cols].shape[:2] + (1,))
    if car_park:
        scene[:, 250:400] = (118.0 + rng.normal(0, 5.0, (h, 150)))[..., None]
    light = np.ones((h, w, 3))
    ramp = np.clip((150 - np.arange(h)) / 3.0 + 0.5, 0, 1)[:, None, None]  # 3 px of penumbra
    light = 1.0 - ramp * (1.0 - YARD_SHADE * np.array([0.97, 1.0, 1.10]))  # skylight: a little bluer
    lit = scene * light
    lit[:, 400:] = scene[:, 400:]  # the roofs stand in the sun
    if pond:
        lit[30:110, 280:380] = POND + rng.normal(0, 1.2, (80, 100, 1))
    if cast:
        lit = np.array([20.0, 26.0, 40.0]) + np.array([0.80, 0.84, 0.78]) * lit
    return np.clip(np.rint(lit), 0, 255).astype(np.uint8), classes


def _lawn_only(rows):
    """Lawn pixels of the given rows, clear of the things lying on it."""
    m = np.zeros((300, 500), bool)
    m[rows, 156:394] = True
    for r, c in BOXES.values():
        m[max(r.start - 6, 0):r.stop + 6, c.start - 6:c.stop + 6] = False
    return m


def _painted(rgb, classes, strict=None, exclude=None, **kw):
    model = lawns.lawn_model(rgb, classes, step=1, **kw)
    region = lawns.landcover_region(classes, exclude)
    return lawns.correct_landcover(rgb, region, model, strict), model


def _luma(a):
    return a.astype(float) @ np.array([0.299, 0.587, 0.114])


def test_grass_in_the_sun_and_in_the_shade_comes_out_one_green():
    rgb, classes = _yard()
    out, model = _painted(rgb, classes)
    sun, shade = _lawn_only(SUN), _lawn_only(SHADE)
    before = np.median(_luma(rgb[shade])) / np.median(_luma(rgb[sun]))
    assert before < 0.45, "the shadow is deep to begin with"
    a, b = np.median(out[sun].astype(float), axis=0), np.median(out[shade].astype(float), axis=0)
    after = _luma(b) / _luma(a)
    assert 0.85 <= after <= 1.0, f"shade is {after:.2f} of sun"
    for color in (a, b):
        h, s, v = _hsv(color)
        assert 80 <= float(h) <= 98 and 0.28 <= float(s) <= 0.40 and 0.40 <= float(v) <= 0.60, color
    assert np.abs(a - b).max() <= 18
    assert np.abs(a - np.asarray(model["green"])).max() <= 4, "the sunlit lawn is the model's green"
    # no dark or bright line where the shadow's edge was
    rows = np.median(_luma(out[130:170, 160:195]), axis=1)
    assert rows.min() >= 0.93 * _luma(b) and rows.max() <= 1.06 * _luma(a), (rows.min(), rows.max(), _luma(b), _luma(a))


def test_the_lawn_keeps_its_texture():
    rgb, classes = _yard()
    out, _ = _painted(rgb, classes)
    for rows in (SUN, SHADE):
        m = _lawn_only(rows)
        before, after = np.log(_luma(rgb[m])), np.log(_luma(out[m]))
        assert np.corrcoef(before, after)[0, 1] > 0.85
        assert 0.5 * before.std() <= after.std() <= 1.1 * before.std(), "not a flat fill, and not amplified"


def test_path_sand_tarp_and_brick_inside_the_mask_keep_their_color():
    rgb, classes = _yard()
    out, _ = _painted(rgb, classes)
    for name, (rows, cols) in BOXES.items():
        inner = (slice(rows.start + 4, rows.stop - 4) if name != "path" else SUN, slice(cols.start + 4, cols.stop - 4))
        diff = np.abs(out[inner].astype(int) - rgb[inner].astype(int))
        assert diff.max() <= 2, (name, int(diff.max()))


def test_in_full_shade_the_land_cover_alone_decides():
    # Tan grass under blue skylight is grey: Barrall Park's outfield in the
    # shadow of its evergreens has a saturation of 0.01 to 0.08. A lawn that
    # dark must still come out green, and then so does a path the land cover
    # does not know, where it lies in the shade: the two cannot be told apart
    rgb, classes = _yard()
    grey_grass = (slice(20, 100), slice(300, 380))
    # a grey thing in the yard's shade (which is a little blue, like everything in it)
    rgb[grey_grass] = np.array([55, 57, 62]) + np.random.default_rng(1).integers(-3, 4, (80, 80, 1))
    out, model = _painted(rgb, classes)
    inner = (slice(30, 90), slice(310, 370))
    after = np.median(out[inner].reshape(-1, 3).astype(float), axis=0)
    assert after[1] > after[0] > after[2] and _luma(after) > 0.8 * _luma(np.asarray(model["green"]))
    shaded_path = (slice(0, 130), slice(204, 208))
    assert (out[shaded_path] != rgb[shaded_path]).any(axis=2).mean() > 0.9
    sunlit_path = (SUN, slice(204, 208))
    assert np.array_equal(out[sunlit_path], rgb[sunlit_path]), "in the sun the path is kept"
    # the trust can be switched off: grey ground in the shade is then left alone
    off, _ = _painted(rgb, classes, deep_shade_trust=False)
    assert np.array_equal(off[inner], rgb[inner]) and np.array_equal(off[shaded_path], rgb[shaded_path])
    assert (off != rgb).any(axis=2)[_lawn_only(SUN)].mean() > 0.99


def test_a_blue_pond_in_the_open_is_not_a_lawn_in_the_shade():
    # A garden pond that the land cover takes for lawn and no inventory knows: dark like a lawn in full shade,
    # but it mirrors the sky. One among Media's apartment blocks is (38, 36, 48) on the toned photo, where
    # grey things in the shade are grey; this yard's shade is itself a little blue, (37, 38, 42) at that
    # brightness, and its pond bluer by as much
    rgb, classes = _yard()
    pond = (slice(190, 250), slice(160, 196))  # in the sunlit lawn
    rgb[pond] = np.array([37, 38, 56]) + np.random.default_rng(5).integers(-2, 3, (60, 36, 1))
    out, _ = _painted(rgb, classes)
    inner = (slice(196, 244), slice(166, 190))
    assert np.array_equal(out[inner], rgb[inner])
    # the same patch without the extra blue is grey ground in full shade, and is painted
    rgb[pond] = np.array([37, 38, 42]) + np.random.default_rng(5).integers(-2, 3, (60, 36, 1))
    grey, _ = _painted(rgb, classes)
    assert (grey[inner] != rgb[inner]).any(axis=2).mean() > 0.95


def _car_park():
    """(rgb, classes): a yard whose right 150 px are a car park that the
    land cover takes for Low Vegetation: asphalt, in the sun and in the
    shade of the building north of the shadow line (row 150)."""
    return _yard(seed=3, car_park=True)


def test_near_pavement_the_land_cover_missed_dark_ground_is_not_painted():
    # Media's land cover takes a 1,000 m2 car park between apartment blocks
    # for a lawn. In the sun the color gate keeps it grey. In the shade
    # nothing does, unless the street map knows a way there
    rgb, classes = _car_park()
    shaded_lot, sunlit_lot = (slice(10, 130), slice(262, 392)), (slice(170, 290), slice(262, 392))
    blind, _ = _painted(rgb, classes)
    assert np.array_equal(blind[sunlit_lot], rgb[sunlit_lot]), "grey in the sun: kept"
    assert (blind[shaded_lot] != rgb[shaded_lot]).any(axis=2).mean() > 0.9, "this is the failure"
    unsure = np.zeros(classes.shape, bool)
    unsure[:, 240:] = True
    model = lawns.lawn_model(rgb, classes, step=1)
    region = lawns.landcover_region(classes)
    out = lawns.correct_landcover(rgb, region, model, unsure=unsure)
    assert (out[shaded_lot] != rgb[shaded_lot]).any(axis=2).mean() < 0.01, "the car park stays as it is"
    shaded_lawn = np.zeros(classes.shape, bool)
    shaded_lawn[10:130, 160:195] = True
    assert (out != rgb).any(axis=2)[shaded_lawn].mean() > 0.99, "lawn in the shade, outside the zone: green"
    # inside the zone a sunlit lawn is still painted; a lawn in full shade is not, colored or not
    rgb2, _ = _yard(seed=3)
    out2 = lawns.correct_landcover(rgb2, region, lawns.lawn_model(rgb2, classes, step=1), unsure=unsure)
    changed = (out2 != rgb2).any(axis=2)
    assert changed[_lawn_only(SUN) & unsure].mean() > 0.99
    assert changed[_lawn_only(SHADE) & unsure].mean() < 0.01
    assert changed[_lawn_only(SHADE) & ~unsure].mean() > 0.99


def test_the_optional_vote_of_the_mask_keeps_a_grey_lot_grey():
    rgb, classes = _car_park()
    shaded_lot = (slice(10, 130), slice(300, 392))  # more than deep_vote_px from the lawn
    out, model = _painted(rgb, classes, deep_vote=(0.35, 0.55))
    assert model["settings"]["deep_vote"] == [0.35, 0.55]
    assert (out[shaded_lot] != rgb[shaded_lot]).any(axis=2).mean() < 0.05
    shaded_lawn = np.zeros(classes.shape, bool)
    shaded_lawn[10:130, 160:190] = True
    assert (out != rgb).any(axis=2)[shaded_lawn].mean() > 0.95, "the lawn around vouches for its own shade"


def test_unseen_pavement_is_where_a_way_runs_over_the_land_covers_vegetation():
    from shapely.geometry import LineString, Point

    cells = np.full((60, 120), lc.OTHER_IMPERVIOUS, np.uint8)  # 1 m cells; origin (0, 60): north edge at n = 60
    cells[:, 40:70] = lc.LOW_VEGETATION  # 30 m of "lawn" across the way
    cells[:, 90:94] = lc.TREE_CANOPY  # a 4 m crown over it: too short to count
    cells[:, 100:110] = lc.CANOPY_OVER_OTHER_IMPERVIOUS  # a crown over pavement the land cover knows
    way = LineString([(2.0, 30.0), (118.0, 30.0)])
    zones = lawns.unseen_pavement([way], cells, (0.0, 60.0))
    assert len(zones) == 1
    zone = zones[0]
    assert zone.contains(Point(55.0, 30.0)) and zone.contains(Point(55.0, 38.0)) and not zone.contains(Point(55.0, 41.0))
    assert not zone.contains(Point(20.0, 30.0)) and not zone.contains(Point(92.0, 30.0)) and not zone.contains(Point(105.0, 30.0))
    assert zone.bounds[0] == pytest.approx(31.0, abs=2.0) and zone.bounds[2] == pytest.approx(79.0, abs=2.0), \
        "the 30 m stretch (east 40 to 70), grown by 9 m"
    wide = lawns.unseen_pavement([way], cells, (0.0, 60.0), reach_m=15.0)[0]
    assert wide.contains(Point(55.0, 44.0))
    assert lawns.unseen_pavement([way], cells, (0.0, 60.0), min_run_m=40.0) == []
    crown = cells.copy()
    crown[:, 40:70] = lc.TREE_CANOPY  # a drive under trees the land cover takes for unpaved ground
    assert len(lawns.unseen_pavement([way], crown, (0.0, 60.0))) == 1
    assert lawns.unseen_pavement([], cells, (0.0, 60.0)) == []
    assert lawns.unseen_pavement([LineString([(200.0, 30.0), (300.0, 30.0)])], cells, (0.0, 60.0)) == [], "off the grid"


def test_vehicle_ways_are_streets_and_drives_not_footpaths(tmp_path, monkeypatch):
    from pixelmedia import sources
    from pixelmedia.projection import LocalFrame

    monkeypatch.setattr(sources, "RAW", tmp_path)
    cfg = {"name": "nowhere", "bbox_wgs84": [-75.40, 39.91, -75.38, 39.93]}
    assert lawns.vehicle_ways(cfg) == []
    line = [[-75.391, 39.920], [-75.390, 39.920]]
    features = [{"type": "Feature", "properties": {"highway": kind}, "geometry": {"type": "LineString", "coordinates": line}}
                for kind in ("service", "residential", "footway", "path", "steps")]
    (tmp_path / "nowhere_streets.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    ways = lawns.vehicle_ways(cfg)
    assert len(ways) == 2
    e, n = LocalFrame(cfg["bbox_wgs84"]).to_local(-75.3905, 39.920)
    assert ways[0].distance(__import__("shapely").geometry.Point(e, n)) < 0.01 and 84 < ways[0].length < 87, "local meters"
    assert len(lawns.vehicle_ways(cfg, classes=("footway",))) == 1


def test_nothing_changes_off_the_lawn_or_on_buildings():
    rgb, classes = _yard()
    exclude = np.zeros(classes.shape, bool)
    exclude[200:300, 340:400] = True  # a building and its 1 m rim, standing on Low Vegetation
    out, _ = _painted(rgb, classes, exclude=exclude)
    assert np.array_equal(out[:, :146], rgb[:, :146]) and np.array_equal(out[:, 404:], rgb[:, 404:])
    assert np.array_equal(out[exclude], rgb[exclude])
    assert (out != rgb).any(axis=2)[_lawn_only(SUN) & ~exclude].mean() > 0.99


def test_the_model_is_measured_on_the_photo():
    rgb, classes = _yard()
    model = lawns.lawn_model(rgb, classes, step=1)
    json.dumps(model)
    assert model["sat_floor_from"] == "measured" and 0.03 <= model["sat_floor"] <= 0.15
    assert abs(model["lawn_level"] - _luma(YARD_GRASS)) < 6, "sunlit lawn, not the shaded half"
    assert _luma(YARD_GRASS) * 1.1 < model["luma_ceiling"] < _luma(SAND)
    assert abs(model["pavement_level"] - 135) < 4
    scale = model["pavement_level"] / lawns.LANDCOVER["pavement_reference"]
    assert np.allclose(model["green"], np.array(lawns.LANDCOVER["green"]) * scale, atol=0.01)
    fixed = lawns.lawn_model(rgb, classes, step=1, sat_floor=0.2, lawn_level=90.0, green=(90.0, 120.0, 70.0), shade=0.3)
    assert fixed["sat_floor"] == 0.2 and fixed["sat_floor_from"] == "config" and fixed["lawn_level"] == 90.0
    assert fixed["settings"]["shade"] == 0.3 and fixed["settings"]["green"] == [90.0, 120.0, 70.0]
    assert np.allclose(fixed["green"], np.array([90.0, 120.0, 70.0]) * scale, atol=0.01)
    with pytest.raises(ValueError, match="greenness"):
        lawns.lawn_model(rgb, classes, step=1, greenness=2)


def test_an_untoned_photo_with_blue_shadows_gets_the_same_lawns():
    # The lawn step alone, on the photo as fetched: floors of 20/26/40 make
    # shaded grass blue (hue over 200), outside any fixed grass band. The
    # model reads colors on the photo's own neutral scale
    rgb, classes = _yard(cast=True)
    shade = _lawn_only(SHADE)
    h, _, _ = _hsv(np.median(rgb[shade].astype(float), axis=0))
    assert float(h) > 160, "shaded grass is blue in the untoned photo"
    out, model = _painted(rgb, classes)
    a, b = np.median(out[_lawn_only(SUN)].astype(float), axis=0), np.median(out[shade].astype(float), axis=0)
    assert 0.85 <= _luma(b) / _luma(a) <= 1.0
    assert a[1] > a[0] > a[2] and b[1] > b[0] > b[2], "green"
    assert np.abs(a - np.asarray(model["green"])).max() <= 4
    assert np.abs(out[BOXES["sand"][0], BOXES["sand"][1]][5:-5, 5:-5].astype(int)
                  - rgb[BOXES["sand"][0], BOXES["sand"][1]][5:-5, 5:-5].astype(int)).max() <= 2


def test_dark_ground_near_hinted_water_is_left_alone():
    # The pond is Low Vegetation in the land cover and looks like a lawn in
    # the shade: without a hint it is painted
    rgb, classes = _yard(pond=True)
    pond = (slice(40, 100), slice(290, 370))
    blind, _ = _painted(rgb, classes)
    assert (blind[pond] != rgb[pond]).any(axis=2).mean() > 0.5, "this is why the hint is needed"
    strict = np.zeros(classes.shape, bool)
    strict[:, 220:] = True  # the inventory's outline, grown by 30 m: it reaches into the sunlit lawn too
    out, _ = _painted(rgb, classes, strict=strict)
    assert np.array_equal(out[pond], rgb[pond])
    sunlit_near = _lawn_only(SUN) & strict
    assert (out != rgb).any(axis=2)[sunlit_near].mean() > 0.99, "a sunlit lawn near a hint is still painted"


def test_woods_are_canopy_masses_not_single_crowns():
    cells = np.full((80, 120), lc.LOW_VEGETATION, np.uint8)
    cells[10:60, 10:60] = lc.TREE_CANOPY  # 50 m of woods
    cells[20:29, 80:89] = lc.TREE_CANOPY  # one 9 m crown
    cells[40:46, 70:118] = lc.TREE_CANOPY  # a 6 m row of street trees
    cells[30:35, 30:36] = lc.CANOPY_OVER_ROADS  # a road under the woods' crowns is still woods
    woods = lawns.landcover_woods(cells, 15)
    assert woods[10:60, 10:60].min() == 1.0, "woods to their very edge"
    assert woods[20:29, 80:89].max() == 0.0 and woods[40:46, 70:118].max() == 0.0
    assert woods[cells == lc.LOW_VEGETATION].max() == 0.0
    soft = lawns.landcover_woods(cells, 15, 3)
    assert soft[35, 35] == 1.0 and 0.2 < soft[35, 10] < 0.8 and soft[35, 2] == 0.0
    assert lawns.landcover_woods(np.full((30, 30), lc.TREE_CANOPY, np.uint8), 15).min() == 1.0


def test_region_is_lawn_plus_yard_trees_minus_woods_and_buildings():
    classes = np.full((40, 60), lc.ROADS, np.uint8)
    classes[:, 10:30] = lc.LOW_VEGETATION
    classes[:, 30:50] = lc.TREE_CANOPY
    plain = lawns.landcover_region(classes, feather_px=0)
    assert plain[:, 10:30].min() == 1.0 and plain[:, 30:].max() == 0.0 and plain[:, :10].max() == 0.0
    woods = np.zeros(classes.shape, np.float32)
    woods[:, 40:] = 1.0
    woods[:, 38:40] = 0.5
    under = lawns.landcover_region(classes, woods=woods, feather_px=0)
    assert under[:, 10:38].min() == 1.0 and np.allclose(under[:, 38:40], 0.5) and under[:, 40:].max() == 0.0
    soft = lawns.landcover_region(classes, feather_px=3)
    assert soft[20, 20] == 1.0 and 0.3 < soft[20, 10] < 0.7 and soft[20, 5] == 0.0
    exclude = np.zeros(classes.shape, bool)
    exclude[10:20, 15:25] = True
    cut = lawns.landcover_region(classes, exclude, feather_px=3)
    assert cut[exclude].max() == 0.0 and cut[30, 20] == 1.0
    # a creek two pixels wide through the lawn: never lawn itself, and with a margin its banks are kept out too
    creek = classes.copy()
    creek[:, 19:21] = lc.WATER
    bare = lawns.landcover_region(creek, feather_px=3)
    assert bare[20, 19] == 0.0 and bare[20, 20] == 0.0 and bare[20, 17] > 0.5
    banks = lawns.landcover_region(creek, feather_px=3, water_px=4)
    assert banks[:, 15:25].max() == 0.0 and banks[20, 13] > 0.5 and banks[20, 26] > 0.5


def _grid(width=300, height=300):
    from pixelmedia.photogrid import MosaicGrid, merc_px
    from pixelmedia.projection import LocalFrame

    frame = LocalFrame([-75.40, 39.91, -75.38, 39.93])
    x, y = merc_px(-75.39, 39.92, 19)
    return MosaicGrid(19, int(x) - width // 2, int(y) - height // 2, width, height, frame)


def test_geometry_mask_follows_local_meters():
    from shapely.geometry import box

    grid = _grid()
    e, n = grid.px_to_local(150.0, 150.0)
    dx, dy = grid.pixel_size_m
    square = box(float(e) - 10, float(n) - 10, float(e) + 10, float(n) + 10)
    mask = lawns.geometry_mask([square], grid)
    assert mask[150, 150] and not mask[0, 0]
    assert abs(mask.sum() - 400 / (dx * dy)) < 0.02 * 400 / (dx * dy)
    grown = lawns.geometry_mask([square], grid, grow_m=1.0)
    assert (grown & ~mask).sum() > 0 and (mask & ~grown).sum() == 0
    assert abs(grown.any(axis=0).sum() - 22 / dx) <= 2, "1 m on each side"
    far = box(float(e) + 5000, float(n), float(e) + 5010, float(n) + 10)
    assert not lawns.geometry_mask([far], grid).any() and not lawns.geometry_mask([], grid).any()
    # scene buildings: rings in local meters, holes kept
    ring = [[float(e) - 10, float(n) - 10], [float(e) + 10, float(n) - 10], [float(e) + 10, float(n) + 10],
            [float(e) - 10, float(n) + 10]]
    hole = [[float(e) - 4, float(n) - 4], [float(e) + 4, float(n) - 4], [float(e) + 4, float(n) + 4],
            [float(e) - 4, float(n) + 4]]
    geoms = lawns.building_geometries([{"id": 1, "h": 7.0, "polys": [[ring, hole]]}, square])
    assert len(geoms) == 2 and geoms[0].area == pytest.approx(400 - 64)
    assert not lawns.geometry_mask(geoms[:1], grid)[150, 150]


def _same_picture(a, b):
    """Two results of the same painting cut into different blocks: equal,
    but for a rounding that may fall the other way at a rare pixel (the
    box filters are running sums in floating point, and a sum depends in
    its last bit on where the block starts). On Media's whole photo: 1
    pixel in 8 million, by one level."""
    d = np.abs(a.astype(int) - b.astype(int)).max(axis=2)
    return d.max() <= 1 and (d > 0).mean() <= 1e-4


def test_lawn_photo_does_not_depend_on_its_blocks():
    rgb, classes = _yard()
    big = np.tile(rgb, (1, 1, 1))[:300, :300].copy()
    grid = _grid(500, 300)
    valid = np.ones(classes.shape, bool)
    kw = dict(valid=valid, hints=(), under_trees=False, step=1)
    whole, qa = lawns.lawn_photo({"name": "nowhere"}, rgb, grid, classes, block_px=4096, **kw)
    assert qa["lawn_corrected_px"] > 30000 and qa["lawn_mask_px"] >= qa["lawn_corrected_px"] * 0.9
    assert "neutral" not in qa["lawn_model"] and qa["lawn_hint_px"] == 0
    json.dumps(qa)
    for block in (64, 100, 257):
        blocks, _ = lawns.lawn_photo({"name": "nowhere"}, rgb, grid, classes, block_px=block, **kw)
        assert _same_picture(blocks, whole), block
    work = rgb.copy()
    same, _ = lawns.lawn_photo({"name": "nowhere"}, work, grid, classes, block_px=64, in_place=True, **kw)
    assert same is work and _same_picture(work, whole), "in place, each block still reads the photo as handed in"
    # a window painted with the whole photo's model is the whole photo's window
    model = lawns.lawn_model(rgb, classes, valid, step=1, under_trees=False)
    window = grid.window(120, 40, 300, 220)
    rows, cols = window.slices_in(grid)
    part, _ = lawns.lawn_photo({"name": "nowhere"}, np.ascontiguousarray(rgb[rows, cols]), window,
                               np.ascontiguousarray(classes[rows, cols]), valid=valid[rows, cols], hints=(),
                               model=model)
    m = lawns.LANDCOVER_MARGIN_PX
    assert _same_picture(part[m:-m, m:-m], whole[rows, cols][m:-m, m:-m])
    with pytest.raises(ValueError):
        lawns.lawn_photo({"name": "nowhere"}, rgb, grid, classes, model=model, shade=0.5, valid=valid, hints=())
    del big


def test_lawn_photo_does_not_believe_the_land_cover_along_a_way_it_missed(tmp_path, monkeypatch):
    from shapely.geometry import LineString

    from pixelmedia import landcover as lc_module

    rgb, classes = _car_park()
    grid = _grid(500, 300)
    # the area's land cover on a 1 m local grid, as lawn_photo asks for it: here the photo's classes resampled
    def cells_for(cfg, res_m, bounds, lc=None):
        rows, cols = lc_module.grid_shape(bounds, res_m)
        east = bounds[0] + (np.arange(cols) + 0.5) * res_m
        north = bounds[3] - (np.arange(rows) + 0.5) * res_m
        x, y = grid.local_to_px(*np.meshgrid(east, north))
        r, c = np.clip(np.floor(y).astype(int), 0, 299), np.clip(np.floor(x).astype(int), 0, 499)
        return classes[r, c]

    monkeypatch.setattr(lc_module, "class_grid_local", cells_for)
    e, n = grid.px_to_local([325.0, 325.0], [5.0, 295.0])  # the aisle down the middle of the car park
    aisle = LineString([(float(e[0]), float(n[0])), (float(e[1]), float(n[1]))])
    valid = np.ones(classes.shape, bool)
    kw = dict(valid=valid, hints=(), under_trees=False, step=1)
    shaded_lot = (slice(10, 130), slice(262, 392))
    blind, qa0 = lawns.lawn_photo({"name": "nowhere"}, rgb, grid, classes, ways=(), **kw)
    assert qa0["lawn_unsure_px"] == 0 and (blind[shaded_lot] != rgb[shaded_lot]).any(axis=2).mean() > 0.9
    out, qa = lawns.lawn_photo({"name": "nowhere"}, rgb, grid, classes, ways=[aisle], **kw)
    assert qa["lawn_unsure_px"] > 300 * 60
    beside_aisle = (slice(10, 130), slice(292, 358))  # 9 m either side of the aisle: 18 m of car park
    assert (out[beside_aisle] != rgb[beside_aisle]).any(axis=2).mean() < 0.01
    beyond = (slice(10, 130), slice(262, 280))  # this car park is wider than the zone: the rest is still painted
    assert (out[beyond] != rgb[beyond]).any(axis=2).mean() > 0.9
    shaded_lawn = np.zeros(classes.shape, bool)
    shaded_lawn[10:130, 160:195] = True
    assert (out != rgb).any(axis=2)[shaded_lawn].mean() > 0.99
    again, _ = lawns.lawn_photo({"name": "nowhere"}, rgb, grid, classes, ways=[aisle], block_px=64, **kw)
    assert _same_picture(again, out)


def test_lawn_photo_keeps_buildings_and_hinted_ponds():
    from shapely.geometry import box

    rgb, classes = _yard(pond=True)
    grid = _grid(500, 300)

    def local_box(c0, r0, c1, r1):
        e, n = grid.px_to_local([c0, c1], [r0, r1])
        return box(float(min(e)), float(min(n)), float(max(e)), float(max(n)))

    house = local_box(330, 200, 390, 290)
    pond_outline = local_box(300, 50, 360, 90)  # the inventory's outline: smaller than the pond, and off it
    out, qa = lawns.lawn_photo({"name": "nowhere"}, rgb, grid, classes, buildings=[house], hints=[pond_outline],
                               hint_margin_m=8.0, valid=np.ones(classes.shape, bool), under_trees=False, step=1)
    assert np.array_equal(out[200:290, 330:390], rgb[200:290, 330:390]), "the building"
    assert np.array_equal(out[196:200, 330:390], rgb[196:200, 330:390]), "and its 1 m rim"
    assert np.array_equal(out[40:100, 290:370], rgb[40:100, 290:370]), "the pond"
    assert qa["lawn_hint_px"] > 60 * 40
    assert (out != rgb).any(axis=2)[_lawn_only(SUN)][:2000].mean() > 0.99


def test_pond_hints_come_from_the_wetland_inventory(tmp_path, monkeypatch):
    from pixelmedia import sources
    from pixelmedia.projection import LocalFrame

    monkeypatch.setattr(sources, "RAW", tmp_path)
    cfg = {"name": "nowhere", "bbox_wgs84": [-75.40, 39.91, -75.38, 39.93]}
    assert lawns.pond_hints(cfg) == []
    ring = [[-75.391, 39.920], [-75.390, 39.920], [-75.390, 39.921], [-75.391, 39.921], [-75.391, 39.920]]
    features = [{"type": "Feature", "properties": {"WETLAND_TYPE": kind},
                 "geometry": {"type": "Polygon", "coordinates": [ring]}} for kind in ("Freshwater Pond", "Riverine")]
    (tmp_path / "nowhere_wetlands.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    hints = lawns.pond_hints(cfg)
    assert len(hints) == 1, "ponds and lakes, not creeks"
    frame = LocalFrame(cfg["bbox_wgs84"])
    e, n = frame.to_local(-75.3905, 39.9205)
    assert hints[0].contains(__import__("shapely").geometry.Point(e, n))
    assert 80 * 105 < hints[0].area < 90 * 115, "in local meters"


def test_landcover_lawn_config():
    assert lawns.landcover_lawn_config({}) is None
    assert lawns.landcover_lawn_config({"lawn_correct": True}) is None, "the park-polygon mode stays as it was"
    assert lawns.landcover_lawn_config({"lawn_correct": "landcover"}) == {}
    cfg = {"lawn_correct": "landcover", "lawn_landcover": {"shade": 0.2, "sat_floor": 0.08}}
    assert lawns.landcover_lawn_config(cfg) == {"shade": 0.2, "sat_floor": 0.08}
    with pytest.raises(ValueError, match="colour"):
        lawns.landcover_lawn_config({"lawn_correct": "landcover", "lawn_landcover": {"colour": 1}})


def test_the_park_polygon_mode_is_untouched():
    # Philadelphia's constants and functions are what they were: the land
    # cover mode adds names, it changes none
    assert lawns.DORMANT_BAND == {"h": (35.0, 65.0), "s": (0.22, 0.60), "v": (0.30, 0.72)}
    assert (lawns.TARGET_HUE, lawns.MIN_SAT, lawns.STRENGTH) == (88.0, 0.30, 0.9)
    px = _tile([GRASS, PATH])
    out = lawns.correct(px, np.ones(px.shape[:2], bool))
    assert out[0, 0].tolist() == [128, 148, 98] and np.array_equal(out[0, 1], px[0, 1])


def test_media_ball_field_turns_green_and_keeps_its_infields():
    from pixelmedia import imagery, sources
    from pixelmedia.photogrid import MosaicGrid
    from pixelmedia.projection import load_config

    try:
        cfg = load_config("media_borough")
        manifest = json.loads((sources.RAW / "MANIFEST.json").read_text())
        if not lc.path(cfg).exists() or imagery.manifest_key(cfg) not in manifest:
            pytest.skip("Media's data is not on disk")
        win = MosaicGrid.for_area(cfg).window_around(-75.38475, 39.91775, 420.0)  # Barrall Community Park
    except (FileNotFoundError, KeyError):
        pytest.skip("Media's data is not on disk")
    if not phototone.tile_mask(win).all():
        pytest.skip("Media's imagery tiles are not on disk")
    rgb = win.read()
    classes = phototone.landcover_on_grid(cfg, win)
    rgb = phototone.apply(rgb, phototone.fit(phototone.measure(rgb, classes, step=2)))
    model = lawns.lawn_model(rgb, classes, step=2)
    out = lawns.correct_landcover(rgb, lawns.landcover_region(classes), model)
    x, y = win.lonlat_to_px(-75.38475, 39.91775)
    x, y = int(x), int(y)
    outfield = (slice(y - 30, y + 30), slice(x - 30, x + 30))
    before, after = np.median(rgb[outfield].reshape(-1, 3), axis=0), np.median(out[outfield].reshape(-1, 3), axis=0)
    assert before[0] > before[1], "the outfield is brown in January"
    assert after[1] > after[0] > after[2] and 78 <= float(_hsv(after)[0]) <= 100
    infield = classes == lc.BARREN
    assert infield.sum() > 5000
    core = infield.copy()
    core[:1], core[-1:], core[:, :1], core[:, -1:] = False, False, False, False
    for _ in range(8):  # away from the mask's feather (3 px, corners included)
        core[1:-1, 1:-1] &= core[:-2, 1:-1] & core[2:, 1:-1] & core[1:-1, :-2] & core[1:-1, 2:]
    assert core.sum() > 2000 and np.array_equal(out[core], rgb[core]), "infields are Barren: not in the mask"


# ------------------------------------------------------------ near-infrared
# The photo's fourth band (pixelmedia.ndvi, on the LiDAR lattice) tells
# vegetation from pavement in the sun and in the shade, which color cannot.
# With it (lawn_photo's ndvi=...): nothing is painted where nothing grows,
# the land cover's word alone no longer paints a shadow, and a patch without
# a signal is pavement whatever the light. Without it, or where it is
# unknown, the step paints exactly as before. Synthetic yards; the last test
# of the section reads Media's real data and skips without it.

LAWN_NDVI, PAVED_NDVI = 0.32, 0.04  # Media's medians: low vegetation 0.30 to 0.32, roads and roofs 0.03 to 0.04


def _lattice(grid, res=0.5):
    """(origin, shape) of a lattice like the LiDAR's (`res` m cells, row 0
    at the north edge, origin = west and north edge in local meters) that
    covers a grid's ground with a meter to spare."""
    e0, n0, e1, n1 = grid.bounds_local()
    origin = (float(np.floor(e0)) - 1.0, float(np.ceil(n1)) + 1.0)
    shape = (int(np.ceil((origin[1] - n0 + 1.0) / res)), int(np.ceil((e1 + 1.0 - origin[0]) / res)))
    return origin, shape


def _cells(px, grid, origin, shape, method="bilinear"):
    """A raster on the photo's pixels, on the lattice (NaN, or 0 for a
    mask, where the photo does not reach)."""
    from pixelmedia.photogrid import mosaic_to_lidar

    return mosaic_to_lidar(np.asarray(px), grid, origin, shape, method=method)


def _cell_box(grid, origin, rows, cols, res=0.5):
    """The lattice cells whose centers lie inside a box of the photo's
    pixels (rows, cols slices): (row slice, column slice)."""
    e, n = grid.px_to_local([cols.start, cols.stop], [rows.start, rows.stop])
    c0, c1 = sorted(((float(e[0]) - origin[0]) / res, (float(e[1]) - origin[0]) / res))
    r0, r1 = sorted(((origin[1] - float(n[0])) / res, (origin[1] - float(n[1])) / res))
    return slice(int(np.ceil(r0 - 0.5)), int(np.floor(r1 - 0.5)) + 1), slice(int(np.ceil(c0 - 0.5)), int(np.floor(c1 - 0.5)) + 1)


def _yard_ndvi(classes, car_park=False, seed=0):
    """What the infrared band shows of a _yard, per pixel: grass where the
    land cover has Low Vegetation, except on the things lying on it and on
    the car park the land cover takes for lawn."""
    rng = np.random.default_rng(100 + seed)
    nd = np.where(classes == lc.LOW_VEGETATION, LAWN_NDVI, PAVED_NDVI)
    for rows, cols in BOXES.values():
        nd[rows, cols] = PAVED_NDVI
    if car_park:
        nd[:, 250:400] = PAVED_NDVI - 0.01
    return (nd + rng.normal(0, 0.015, nd.shape)).astype(np.float32)


def _photo(rgb, classes, grid, **kw):
    args = dict(valid=np.ones(classes.shape, bool), hints=(), ways=(), under_trees=False, step=1)
    args.update(kw)
    if args.get("ndvi") is not None:
        args.setdefault("filled", False)  # with the band the step must be told: these yards have no made-up ground
    return lawns.lawn_photo({"name": "nowhere"}, rgb, grid, classes, **args)


def _changed(a, b):
    return (a != b).any(axis=2)


def test_without_the_new_inputs_the_lawn_step_paints_as_before():
    # tests/fixtures/lawns/car_park_bd42b21.png is what lawn_photo painted on this yard before the round
    # that gave it the infrared band, bare crowns, hedges and fill texture: every new input is off by default
    from PIL import Image

    rgb, classes = _car_park()
    before = np.asarray(Image.open(FIX / "lawns" / "car_park_bd42b21.png").convert("RGB"))
    out, qa = _photo(rgb, classes, _grid(500, 300))
    assert _same_picture(out, before)
    assert qa["lawn_corrected_px"] == pytest.approx(52418, abs=10)
    explicit, _ = _photo(rgb, classes, _grid(500, 300), ndvi=None, ndvi_ok=None, open_ground=None, canopy_h=None,
                         keep=None, filled=None)
    assert np.array_equal(explicit, out)


def test_the_infrared_band_keeps_a_shaded_car_park_grey():
    # S-03 and V-verify-ground-01: Media's land cover calls whole car parks low vegetation, and in the shade,
    # where asphalt and grass have one color, the lawn step painted them with their cars on
    rgb, classes = _car_park()
    grid = _grid(500, 300)
    origin, shape = _lattice(grid)
    ndvi = _cells(_yard_ndvi(classes, car_park=True), grid, origin, shape)
    shaded_lot, sunlit_lot = (slice(10, 130), slice(262, 392)), (slice(170, 290), slice(262, 392))
    blind, _ = _photo(rgb, classes, grid)
    assert _changed(blind, rgb)[shaded_lot].mean() > 0.9, "the land cover's word alone paints the car park"
    out, qa = _photo(rgb, classes, grid, ndvi=ndvi, lattice_origin=origin)
    assert _changed(out, rgb)[shaded_lot].mean() < 0.01, "no vegetation signal: left as it is"
    assert np.array_equal(out[sunlit_lot], rgb[sunlit_lot])
    shaded_lawn, sunlit_lawn = np.zeros(classes.shape, bool), np.zeros(classes.shape, bool)
    shaded_lawn[10:130, 160:195], sunlit_lawn[170:290, 160:195] = True, True
    assert _changed(out, rgb)[shaded_lawn].mean() > 0.99 and _changed(out, rgb)[sunlit_lawn].mean() > 0.99
    # a lawn with a signal is painted as before, but for what the shading filter makes of its new neighbours
    for lawn in (shaded_lawn, sunlit_lawn):
        assert np.abs(out[lawn].astype(int) - blind[lawn].astype(int)).max() <= 4
    shaded_path = (slice(4, 130), slice(204, 208))  # concrete the land cover does not know: was painted in the shade
    assert _changed(blind, rgb)[shaded_path].mean() > 0.9 and not _changed(out, rgb)[shaded_path].any()
    assert qa["lawn_ndvi"]["cells"] > 0 and qa["lawn_corrected_px"] < 0.8 * 52418
    json.dumps(qa)
    # the same picture whatever the blocks
    again, _ = _photo(rgb, classes, grid, ndvi=ndvi, lattice_origin=origin, block_px=64)
    assert _same_picture(again, out)


def test_in_full_shade_the_land_cover_needs_a_vegetation_signal():
    rgb, classes = _yard()
    grid = _grid(500, 300)
    origin, shape = _lattice(grid)
    grey = (slice(20, 100), slice(300, 380))  # colorless ground in the building's shadow: lawn or asphalt
    rgb[grey] = np.array([55, 57, 62]) + np.random.default_rng(1).integers(-3, 4, (80, 80, 1))
    inner = (slice(30, 90), slice(310, 370))
    truth = _yard_ndvi(classes)
    lawn_there, _ = _photo(rgb, classes, grid, ndvi=_cells(truth, grid, origin, shape), lattice_origin=origin)
    assert _changed(lawn_there, rgb)[inner].mean() > 0.99, "a signal of 0.32: a lawn in the shade, painted"
    after = np.median(lawn_there[inner].reshape(-1, 3).astype(float), axis=0)
    assert after[1] > after[0] > after[2]
    for value, painted in ((0.12, False), (0.17, True), (0.22, True)):
        weak = truth.copy()
        weak[grey] = value
        out, _ = _photo(rgb, classes, grid, ndvi=_cells(weak, grid, origin, shape), lattice_origin=origin)
        assert (_changed(out, rgb)[inner].mean() > 0.9) == painted, value
    # Media's weakest judged lawn in full shade reads 0.21, its painted pavement 0.14: full paint from 0.19
    full = truth.copy()
    full[grey] = 0.20
    out, _ = _photo(rgb, classes, grid, ndvi=_cells(full, grid, origin, shape), lattice_origin=origin)
    assert np.array_equal(out[inner], lawn_there[inner])
    # in the sun color decides as before, but not against the band: ground of a lawn's color with a signal of
    # 0.12 (worn turf, mulch) is half painted, with none it is left alone
    sunlit = np.zeros(classes.shape, bool)
    sunlit[200:280, 300:380] = True
    sunlit &= _lawn_only(SUN)
    full_shift = lawn_there[sunlit].astype(float) - rgb[sunlit].astype(float)
    for value, lo, hi in ((0.12, 0.3, 0.7), (0.05, -0.01, 0.01), (0.14, 0.95, 1.01)):
        weak = truth.copy()
        weak[190:290, 290:390] = value
        out, _ = _photo(rgb, classes, grid, ndvi=_cells(weak, grid, origin, shape), lattice_origin=origin)
        shift = out[sunlit].astype(float) - rgb[sunlit].astype(float)
        share = float((shift * full_shift).sum() / (full_shift * full_shift).sum())
        assert lo <= share <= hi, (value, share)


def test_a_patch_without_a_signal_is_pavement_whatever_the_light():
    # A gravel yard has a lawn's color in the sun (Media's treatment plant: 1,300 m2 painted). Cell by cell its
    # signal is noise around nothing, and a third of its cells read 0.10 to 0.14, where single cells are half
    # painted; judged as one patch by its median it is not painted at all
    rgb, classes = _yard()
    grid = _grid(500, 300)
    origin, shape = _lattice(grid)
    yard = (slice(226, 292), slice(296, 396))  # sunlit, 15 m x 23 m, clear of the sand and the patio
    rgb[yard] = np.clip(YARD_GRASS * np.exp(np.random.default_rng(2).normal(0, 0.05, (66, 100)))[..., None], 0, 255)
    ndvi = _cells(_yard_ndvi(classes), grid, origin, shape)
    rows, cols = _cell_box(grid, origin, yard[0], yard[1])
    rng = np.random.default_rng(3)
    patch = np.where(rng.random((rows.stop - rows.start, cols.stop - cols.start)) < 0.33, 0.125, 0.04)
    inner = (slice(234, 284), slice(306, 386))

    def painted(values, **kw):
        nd = ndvi.copy()
        nd[rows, cols] = values
        out, qa = _photo(rgb, classes, grid, ndvi=nd, lattice_origin=origin, **kw)
        return float(_changed(out, rgb)[inner].mean()), qa

    _, lawn = painted(np.full(patch.shape, LAWN_NDVI))  # the yard as a lawn: the path, the sand and the patio remain
    n0, m0 = lawn["lawn_ndvi"]["bare_patches"], lawn["lawn_ndvi"]["bare_m2"]
    cell_by_cell, _ = painted(patch, ndvi_patch=None)
    assert cell_by_cell > 0.15, "single cells of 0.125 are half painted: green specks on the gravel"
    as_patch, qa = painted(patch)
    assert as_patch < 0.01 and qa["lawn_ndvi"]["bare_patches"] == n0 + 1
    assert qa["lawn_ndvi"]["bare_m2"] - m0 == pytest.approx(15.1 * 22.9, rel=0.15)
    # worn turf reads 0.125 in every cell: its median is over 0.08, it is no pavement, and stays half painted
    turf, qa = painted(np.full(patch.shape, 0.125))
    assert turf > 0.95 and qa["lawn_ndvi"]["bare_patches"] == n0
    # a patch smaller than a parking stall is not judged as one
    small = np.full(patch.shape, LAWN_NDVI)
    small[10:14, 10:16] = patch[10:14, 10:16]  # 2 m x 3 m
    _, qa = painted(small)
    assert qa["lawn_ndvi"]["bare_patches"] == n0


def test_where_the_band_is_unknown_the_old_rule_stands():
    rgb, classes = _car_park()
    grid = _grid(500, 300)
    origin, shape = _lattice(grid)
    ndvi = _cells(_yard_ndvi(classes, car_park=True), grid, origin, shape)
    blind, _ = _photo(rgb, classes, grid)
    nothing, _ = _photo(rgb, classes, grid, ndvi=np.full(shape, np.nan, np.float32), lattice_origin=origin)
    assert np.array_equal(nothing, blind)
    shaded_lot = (slice(10, 130), slice(262, 392))
    inner = (slice(46, 94), slice(298, 356))  # further inside than the shading filter reaches (2 x 16 px)
    # the true-ortho step's made-up ground: the band shows the roof that hid it, not the ground
    filled = np.zeros(classes.shape, bool)
    filled[shaded_lot] = True
    out, _ = _photo(rgb, classes, grid, ndvi=ndvi, lattice_origin=origin, filled=filled, fill_texture=False)
    assert np.array_equal(out[inner], blind[inner]), "filled ground is painted on the land cover's word, as before"
    ok = np.ones(shape, bool)
    rows, cols = _cell_box(grid, origin, shaded_lot[0], shaded_lot[1])
    ok[rows, cols] = False
    out, _ = _photo(rgb, classes, grid, ndvi=ndvi, ndvi_ok=ok, lattice_origin=origin)
    assert np.array_equal(out[inner], blind[inner])
    sunlit_lot = (slice(170, 290), slice(262, 392))
    assert np.array_equal(out[sunlit_lot], rgb[sunlit_lot])


def test_lattice_rasters_need_an_origin_and_one_shape():
    rgb, classes = _yard()
    grid = _grid(500, 300)
    origin, shape = _lattice(grid)
    ndvi = np.full(shape, LAWN_NDVI, np.float32)
    with pytest.raises(ValueError, match="lattice_origin"):
        _photo(rgb, classes, grid, ndvi=ndvi)
    with pytest.raises(ValueError, match="shape"):
        _photo(rgb, classes, grid, ndvi=ndvi, ndvi_ok=np.ones((shape[0] + 1, shape[1]), bool), lattice_origin=origin)
    with pytest.raises(ValueError, match="filled"):
        _photo(rgb, classes, grid, ndvi=ndvi, lattice_origin=origin, filled=np.zeros((10, 10), bool))


def test_nir_gates_on_a_lattice():
    lawn = np.ones((60, 80), bool)
    ndvi = np.full((60, 80), 0.32, np.float32)
    ndvi[:, 40:] = 0.03  # 20 m of pavement the land cover takes for lawn
    ndvi[10:14, 5:9] = 0.12  # a weak spot in the lawn, 2 m x 2 m
    ndvi[30:40, 10:20] = np.nan  # unknown
    g = lawns.nir_gates(ndvi, lawn)
    assert g["paint"][20, 30] == 1.0 and g["paint"][20, 60] == 0.0 and g["trust"][20, 60] == 0.0
    assert 0.4 < g["paint"][12, 7] < 0.6 and g["trust"][12, 7] < 0.5, "0.12: half paint in the sun, no trust in the shade"
    assert g["paint"][35, 15] == 1.0 and g["trust"][35, 15] == 1.0, "unknown: today's rule"
    assert g["bare"][:, 42:].all() and not g["bare"][:, :38].any() and g["qa"]["bare_patches"] == 1
    assert g["qa"]["cells"] == 60 * 80 - 100
    # the patch is judged among the cells the lawn step may paint: pavement the land cover knows is no patch
    known = lawn.copy()
    known[:, 40:] = False
    assert not lawns.nir_gates(ndvi, known)["bare"].any()
    # settings: the ramps and the patch rule
    wide = lawns.nir_gates(ndvi, lawn, {**lawns.LANDCOVER, "ndvi_paint": (0.02, 0.04), "ndvi_patch": None})
    assert wide["paint"][20, 60] == pytest.approx(0.5, abs=0.05) and not wide["bare"].any()
    ok = np.ones(lawn.shape, bool)
    ok[:, 40:] = False
    off = lawns.nir_gates(ndvi, lawn, ok=ok)
    assert off["paint"][20, 60] == 1.0 and off["trust"][20, 60] == 1.0 and not off["bare"].any()


# ------------------------------------------------------------ bare crowns
# The land cover is from a summer: a yard under a big crown is Tree Canopy
# in it, and a canopy mass 15 m wide counts as woods, so the lawn step left
# a brown island under every large yard tree (S-03). With the infrared band
# and the LiDAR's open ground, canopy in a mass narrower than real woods is
# lawn where grass shows through the bare branches.

CROWN, WOODS, SPRUCE, GLADE = "crown", "woods", "spruce", "glade"
GROVE_BOXES = {  # (rows, cols) px; a pixel is 0.229 m
    CROWN: (slice(40, 130), slice(40, 130)),  # one bare crown, 20.6 m across, over a lawn
    SPRUCE: (slice(40, 130), slice(190, 280)),  # an evergreen as wide
    WOODS: (slice(170, 440), slice(40, 340)),  # 62 m x 69 m of woods, leaf litter under bare crowns
    GLADE: (slice(260, 350), slice(120, 210)),  # a mown clearing inside the woods that the land cover does not show
}
LITTER = np.array([118.0, 102.0, 84.0])


def _grove(seed=0):
    """(rgb, classes, ndvi per pixel, share of open LiDAR ground per
    pixel): a 480 x 380 px lawn (Low Vegetation) beside a street, with the
    land cover's Tree Canopy over a bare yard crown, an evergreen, and woods
    with a glade."""
    rng = np.random.default_rng(seed)
    h, w = 480, 380
    classes = np.full((h, w), lc.LOW_VEGETATION, np.uint8)
    grass = YARD_GRASS * np.exp(rng.normal(0, 0.05, (h, w)))[..., None]
    rgb = grass.copy()
    ndvi = np.full((h, w), LAWN_NDVI, np.float32)
    opened = np.full((h, w), 0.97, np.float32)
    for name in (CROWN, SPRUCE, WOODS):
        classes[GROVE_BOXES[name]] = lc.TREE_CANOPY
    rows, cols = GROVE_BOXES[CROWN]  # grass seen through branches: their shadows as dark streaks
    streaks = 1.0 - 0.35 * (rng.random((rows.stop - rows.start, cols.stop - cols.start)) < 0.25)
    rgb[rows, cols] = grass[rows, cols] * streaks[..., None]
    opened[rows, cols] = 0.40
    rows, cols = GROVE_BOXES[SPRUCE]
    rgb[rows, cols] = np.array([52.0, 66.0, 48.0]) * np.exp(rng.normal(0, 0.08, (90, 90)))[..., None]
    ndvi[rows, cols], opened[rows, cols] = 0.55, 0.05
    rows, cols = GROVE_BOXES[WOODS]
    rgb[rows, cols] = LITTER * np.exp(rng.normal(0, 0.10, (270, 300)))[..., None]
    ndvi[rows, cols], opened[rows, cols] = 0.29, 0.30  # leaf litter reads like a lawn; bare crowns let the laser through
    rows, cols = GROVE_BOXES[GLADE]
    rgb[rows, cols] = grass[rows, cols]
    ndvi[rows, cols], opened[rows, cols] = 0.36, 0.92
    classes[:, 352:] = lc.ROADS  # a street along the east side: the photo's exposure is read on it
    rgb[:, 352:] = (135.0 + rng.normal(0, 6.0, (h, w - 352)))[..., None]
    ndvi[:, 352:] = PAVED_NDVI
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8), classes, ndvi, opened


def _grove_inputs(monkeypatch, seed=0):
    """The grove on a grid, with its rasters on a lattice and the land
    cover served at 1 m as lawn_photo asks for it."""
    from pixelmedia import landcover as lc_module

    rgb, classes, ndvi_px, open_px = _grove(seed)
    grid = _grid(380, 480)
    origin, shape = _lattice(grid)

    def cells_for(cfg, res_m, bounds, lc=None):
        rows, cols = lc_module.grid_shape(bounds, res_m)
        east = bounds[0] + (np.arange(cols) + 0.5) * res_m
        north = bounds[3] - (np.arange(rows) + 0.5) * res_m
        x, y = grid.local_to_px(*np.meshgrid(east, north))
        r, c = np.floor(y).astype(int), np.floor(x).astype(int)
        inside = (r >= 0) & (r < 480) & (c >= 0) & (c < 380)
        out = np.full(r.shape, lc_module.LOW_VEGETATION, np.uint8)
        out[inside] = classes[r[inside], c[inside]]
        return out

    monkeypatch.setattr(lc_module, "class_grid_local", cells_for)
    ndvi = _cells(ndvi_px, grid, origin, shape)
    share = np.nan_to_num(_cells(open_px, grid, origin, shape), nan=1.0)
    open_ground = np.random.default_rng(seed + 7).random(shape) < share
    return rgb, classes, grid, origin, ndvi, open_ground


def _inner(name, margin=20):  # clear of the woods' softened edge (3 m) and the mask's feather
    rows, cols = GROVE_BOXES[name]
    return slice(rows.start + margin, rows.stop - margin), slice(cols.start + margin, cols.stop - margin)


def _grove_photo(rgb, classes, grid, **kw):
    if kw.get("ndvi") is not None:
        kw.setdefault("filled", False)  # no made-up ground in the grove unless a test says so
    return lawns.lawn_photo({"name": "nowhere"}, rgb, grid, classes, valid=np.ones(classes.shape, bool), hints=(), ways=(),
                            step=1, **kw)


def test_a_lawn_under_a_bare_yard_crown_is_painted_and_woods_are_not(monkeypatch):
    rgb, classes, grid, origin, ndvi, open_ground = _grove_inputs(monkeypatch)
    woods_only = np.zeros(classes.shape, bool)  # the woods' inside, clear of their rim and of the glade
    woods_only[_inner(WOODS)] = True
    woods_only[GROVE_BOXES[GLADE][0].start - 30:GROVE_BOXES[GLADE][0].stop + 30,
               GROVE_BOXES[GLADE][1].start - 30:GROVE_BOXES[GLADE][1].stop + 30] = False
    before, _ = _grove_photo(rgb, classes, grid)
    assert _changed(before, rgb)[_inner(CROWN)].mean() < 0.01, "S-03: a canopy mass 20 m wide is woods to the land cover"
    assert _changed(before, rgb)[_inner(GLADE)].mean() < 0.01 and _changed(before, rgb)[woods_only].mean() < 0.01
    out, qa = _grove_photo(rgb, classes, grid, ndvi=ndvi, open_ground=open_ground, lattice_origin=origin)
    crown = _changed(out, rgb)[_inner(CROWN)]
    assert crown.mean() > 0.97, "grass shows through the bare branches: lawn"
    after = np.median(out[_inner(CROWN)].reshape(-1, 3).astype(float), axis=0)
    assert after[1] > after[0] > after[2] and np.abs(after - np.asarray(qa["lawn_model"]["green"])).max() < 12
    assert _changed(out, rgb)[woods_only].mean() < 0.01, "62 m of canopy: real woods, although the litter reads like a lawn"
    assert _changed(out, rgb)[_inner(SPRUCE)].mean() < 0.01, "an evergreen's crown is no open ground"
    assert _changed(out, rgb)[_inner(GLADE)].mean() > 0.97, "a clearing the LiDAR shows, inside the woods"
    assert qa["lawn_crown_px"] > 0.8 * 90 * 90
    # every part of the rule is needed: without the band, or without the LiDAR, the mask is the land cover's
    for kw in (dict(ndvi=ndvi, lattice_origin=origin), dict(open_ground=open_ground, lattice_origin=origin),
               dict(ndvi=ndvi, open_ground=open_ground, lattice_origin=origin, bare_crowns=False)):
        off, qa_off = _grove_photo(rgb, classes, grid, **kw)
        assert _changed(off, rgb)[_inner(CROWN)].mean() < 0.01 and _changed(off, rgb)[_inner(GLADE)].mean() < 0.01
        assert qa_off.get("lawn_crown_px", 0) == 0
    # bare soil or a drive under the crown (no signal) stays as it is
    bare = ndvi.copy()
    rows, cols = _cell_box(grid, origin, *GROVE_BOXES[CROWN])
    bare[rows, cols] = 0.10
    out, _ = _grove_photo(rgb, classes, grid, ndvi=bare, open_ground=open_ground, lattice_origin=origin)
    assert _changed(out, rgb)[_inner(CROWN)].mean() < 0.01
    # under a closed crown the photo shows the crown, not the ground
    closed = open_ground.copy()
    closed[rows, cols] = np.random.default_rng(9).random(closed[rows, cols].shape) < 0.05
    out, _ = _grove_photo(rgb, classes, grid, ndvi=ndvi, open_ground=closed, lattice_origin=origin)
    assert _changed(out, rgb)[_inner(CROWN, 30)].mean() < 0.05


def test_real_woods_are_canopy_masses_wider_than_the_setting(monkeypatch):
    rgb, classes, grid, origin, ndvi, open_ground = _grove_inputs(monkeypatch)
    kw = dict(ndvi=ndvi, open_ground=open_ground, lattice_origin=origin)
    narrow, _ = _grove_photo(rgb, classes, grid, crown_woods_m=19.0, **kw)
    assert _changed(narrow, rgb)[_inner(CROWN)].mean() < 0.01, "a mass 20 m wide is real woods when 19 m make woods"
    wide, _ = _grove_photo(rgb, classes, grid, crown_woods_m=80.0, **kw)
    assert _changed(wide, rgb)[_inner(WOODS, 30)].mean() > 0.9, "and 62 m of litter are a yard when it takes 80 m"


def test_lidar_cover_is_open_ground_and_height_above_it():
    ground = np.full((40, 60), 100.0, np.float32)
    ground[:, 30:] += np.linspace(0, 6, 30)[None, :]  # a slope
    dsm = ground.copy()
    dsm[5:15, 5:15] += 12.0  # a crown: the highest return is a branch, the ground is seen through it
    dsm[20:30, 5:15] += 1.2  # a hedge, a car
    dsm[5:15, 40:50] += 9.0
    ground[5:15, 40:50] = np.nan  # a roof or an evergreen: no ground return under it
    dsm[30:35, 30:40], ground[30:35, 30:40] = np.nan, np.nan  # water: nothing came back
    open_ground, canopy_h = lawns.lidar_cover(dsm, ground)
    assert open_ground.dtype == bool and canopy_h.dtype == np.float32
    assert open_ground[2, 2] and open_ground[25, 10] and not open_ground[10, 10] and not open_ground[10, 45]
    assert not open_ground[32, 35], "no return is not open ground"
    assert canopy_h[10, 10] == pytest.approx(12.0, abs=0.01) and canopy_h[25, 10] == pytest.approx(1.2, abs=0.01)
    assert canopy_h[10, 45] == pytest.approx(9.0, abs=0.6), "above the ground filled in under it"
    assert canopy_h[2, 2] == 0.0 and np.isnan(canopy_h[32, 35])


def test_an_evergreens_dark_picture_is_painted_hedge_green_not_left_black(monkeypatch):
    # S-04: an evergreen's crown is dark in the January photo and its picture lies on the ground under its tree
    # ball: 113 near-black blobs in Media's frames. The band tells foliage (NDVI 0.45 or more), the LiDAR that a
    # crown stands there
    rgb, classes, grid, origin, ndvi, open_ground = _grove_inputs(monkeypatch)
    rows, cols = GROVE_BOXES[SPRUCE]
    rng = np.random.default_rng(11)
    rgb[rows, cols] = np.clip(np.array([33.0, 40.0, 30.0]) * np.exp(rng.normal(0, 0.12, (90, 90)))[..., None], 0, 255)
    canopy_h = np.zeros(ndvi.shape, np.float32)
    cells = _cell_box(grid, origin, rows, cols)
    canopy_h[cells] = 11.0
    crown_cells = _cell_box(grid, origin, *GROVE_BOXES[CROWN])
    canopy_h[crown_cells] = 14.0  # the bare yard crown is as tall, and its lawn must stay a lawn
    kw = dict(ndvi=ndvi, open_ground=open_ground, lattice_origin=origin)
    inner = _inner(SPRUCE)
    without, qa0 = _grove_photo(rgb, classes, grid, **kw)
    assert _changed(without, rgb)[inner].mean() < 0.01 and _luma(without[inner]).mean() < 45, "left near black"
    assert "lawn_hedge_px" not in qa0
    out, qa = _grove_photo(rgb, classes, grid, canopy_h=canopy_h, **kw)
    assert _changed(out, rgb)[inner].mean() > 0.97
    after = np.median(out[inner].reshape(-1, 3).astype(float), axis=0)
    lawn_green = np.asarray(qa["lawn_model"]["green"])
    assert after[1] > after[0] > after[2], "green"
    assert 60 <= _luma(after) <= 0.75 * _luma(lawn_green), "dark, but no longer a black blob (frames count luma under 55)"
    assert np.percentile(_luma(out[inner]), 1) >= 55
    assert np.std(_luma(out[inner])) > 2.0, "not one flat color either"
    assert qa["lawn_hedge_px"] > 0.8 * 90 * 90
    # the lawn under the bare crown is painted as a lawn, exactly as without the heights
    assert np.array_equal(out[_inner(CROWN)], without[_inner(CROWN)])
    # the woods' litter (0.29) and the lawn (0.32) are no evergreens, dark or not: nothing else changes
    rest = np.ones(classes.shape, bool)
    rest[max(rows.start - 40, 0):rows.stop + 40, cols.start - 40:cols.stop + 40] = False
    assert np.array_equal(out[rest], without[rest])
    # each part of the rule is needed
    low = canopy_h.copy()
    low[cells] = 1.5  # a dark shrub bed, no crown
    off, _ = _grove_photo(rgb, classes, grid, canopy_h=low, **kw)
    assert _changed(off, rgb)[inner].mean() < 0.01
    bare = ndvi.copy()
    bare[cells] = 0.30  # dark ground without the signal of foliage: shade on litter
    off, _ = _grove_photo(rgb, classes, grid, canopy_h=canopy_h, **{**kw, "ndvi": bare})
    assert _changed(off, rgb)[inner].mean() < 0.01
    off, qa_off = _grove_photo(rgb, classes, grid, canopy_h=canopy_h, hedges=False, **kw)
    assert _changed(off, rgb)[inner].mean() < 0.01 and "lawn_hedge_px" not in qa_off
    off, _ = _grove_photo(rgb, classes, grid, canopy_h=canopy_h, lattice_origin=origin)  # no band: no rule
    assert _changed(off, rgb)[inner].mean() < 0.01
    # a sunlit evergreen (not dark) keeps its own picture
    lit = rgb.copy()
    lit[rows, cols] = np.clip(np.array([70.0, 92.0, 62.0]) * 1.25 * np.exp(rng.normal(0, 0.08, (90, 90)))[..., None], 0, 255)
    out, _ = _grove_photo(lit, classes, grid, canopy_h=canopy_h, **kw)
    assert _changed(out, lit)[inner].mean() < 0.05


def test_a_dark_lawn_under_a_crown_stays_a_lawn(monkeypatch):
    # A lawn in a building's shadow reads 0.45 and more in the band as often as not, and bare branches above it
    # are LiDAR canopy: where the lawn rule paints, the hedge rule does not
    rgb, classes, grid, origin, ndvi, open_ground = _grove_inputs(monkeypatch)
    shaded = (slice(140, 165), slice(40, 340))  # a strip of plain lawn (Low Vegetation), in full shade
    rgb[shaded] = np.clip(rgb[shaded].astype(float) * 0.36, 0, 255).astype(np.uint8)
    cells = _cell_box(grid, origin, *shaded)
    strong = ndvi.copy()
    strong[cells] = 0.55
    canopy_h = np.zeros(ndvi.shape, np.float32)
    canopy_h[cells] = 9.0
    kw = dict(open_ground=open_ground, lattice_origin=origin)
    lawn, _ = _grove_photo(rgb, classes, grid, ndvi=strong, **kw)
    both, qa = _grove_photo(rgb, classes, grid, ndvi=strong, canopy_h=canopy_h, **kw)
    inner = (slice(146, 159), slice(60, 320))
    assert _changed(lawn, rgb)[inner].mean() > 0.99
    assert np.array_equal(both[inner], lawn[inner]) and qa["lawn_hedge_px"] < 200


def test_kept_ground_is_never_painted(monkeypatch):
    # D-07: the drained Broomall's Lake is low vegetation in the land cover and was painted as a smooth lawn
    # inside a wetland inventory's pond; the scene build names such ground
    from shapely.geometry import box

    rgb, classes, grid, origin, ndvi, open_ground = _grove_inputs(monkeypatch)
    bed = (slice(40, 130), slice(290, 340))  # plain lawn east of the evergreen
    inner = (slice(46, 124), slice(296, 334))
    plain, _ = _grove_photo(rgb, classes, grid)
    assert _changed(plain, rgb)[inner].mean() > 0.99
    keep = np.zeros(ndvi.shape, bool)
    keep[_cell_box(grid, origin, *bed)] = True
    out, qa = _grove_photo(rgb, classes, grid, keep=keep, lattice_origin=origin)
    assert np.array_equal(out[inner], rgb[inner]) and qa["lawn_keep_px"] == pytest.approx(90 * 50, rel=0.1)
    assert _changed(out, rgb)[_inner(GLADE)].mean() < 0.01 and _changed(out, rgb)[140:165, 60:320].mean() > 0.99
    e, n = grid.px_to_local([bed[1].start, bed[1].stop], [bed[0].start, bed[0].stop])
    shape = box(float(min(e)), float(min(n)), float(max(e)), float(max(n)))
    as_shape, qa2 = _grove_photo(rgb, classes, grid, keep=[shape])
    assert np.array_equal(as_shape[inner], rgb[inner]) and qa2["lawn_keep_px"] == pytest.approx(90 * 50, rel=0.1)
    far = (slice(140, 165), slice(60, 250))  # further from the bed than the shading filter reaches
    assert np.array_equal(as_shape[far], plain[far]) and np.array_equal(out[far], plain[far])
    # no rule paints kept ground: not the crowns', not the hedges'
    canopy_h = np.full(ndvi.shape, 12.0, np.float32)
    everything = np.ones(ndvi.shape, bool)
    out, qa3 = _grove_photo(rgb, classes, grid, keep=everything, ndvi=ndvi, open_ground=open_ground, canopy_h=canopy_h,
                            lattice_origin=origin)
    assert np.array_equal(out, rgb) and qa3["lawn_corrected_px"] == 0
    with pytest.raises(ValueError, match="lattice_origin"):
        _grove_photo(rgb, classes, grid, keep=keep)
    # a raster and shapes together: the lake bed's outline and, say, the roof cells of the true-ortho step
    strip = np.zeros(ndvi.shape, bool)
    strip[_cell_box(grid, origin, slice(140, 165), slice(60, 250))] = True
    both, qa4 = _grove_photo(rgb, classes, grid, keep=[shape, strip], lattice_origin=origin)
    assert np.array_equal(both[inner], rgb[inner]) and np.array_equal(both[146:159, 70:240], rgb[146:159, 70:240])
    assert qa4["lawn_keep_px"] == pytest.approx(90 * 50 + 25 * 190, rel=0.1)
    two, _ = _grove_photo(rgb, classes, grid, keep=[keep, strip], lattice_origin=origin)
    assert np.array_equal(two[inner], rgb[inner]) and np.array_equal(two[146:159, 70:240], rgb[146:159, 70:240])
    with pytest.raises(ValueError, match="one shape"):
        _grove_photo(rgb, classes, grid, keep=[keep, np.zeros((3, 3), bool)], lattice_origin=origin)


# ------------------------------------------------------------ texture
# D-02 and RP-10: a smooth, even green was drawn as a lake by the image
# model. The lawn keeps the photo's texture, but the ground the true-ortho
# step made up beside every building has none to keep.


def _local_sd(a, k=9):
    """Median over all k x k windows of the standard deviation inside the
    window (the review's texture measure)."""
    a = np.asarray(a, float)
    r = k // 2
    ones = lawns._box_sum(np.ones(a.shape), r)
    m1, m2 = lawns._box_sum(a, r) / ones, lawns._box_sum(a * a, r) / ones
    return float(np.median(np.sqrt(np.maximum(m2 - m1 * m1, 0.0))[r:-r, r:-r]))


def _filled_yard():
    """(rgb, classes, filled): a _yard whose lawn holds a strip of made-up
    ground beside its roofs, 24 px wide (5.5 m): the mean color of the
    lawn around it, smooth, as the true-ortho step's fill is."""
    rgb, classes = _yard()
    filled = np.zeros(classes.shape, bool)
    filled[160:300, 372:396] = True  # sunlit, against the roofs at column 400
    smooth = np.median(rgb[170:290, 320:370].reshape(-1, 3).astype(float), axis=0)
    rgb[filled] = np.clip(np.rint(smooth + np.random.default_rng(4).normal(0, 0.8, (int(filled.sum()), 1))), 0, 255)
    return rgb, classes, filled


def test_painted_fill_takes_the_texture_of_the_lawn_beside_it():
    rgb, classes, filled = _filled_yard()
    grid = _grid(500, 300)
    strip = (slice(170, 290), slice(376, 392))  # inside the fill
    lawn = (slice(170, 290), slice(330, 368))  # real lawn beside it, clear of the sand
    flat, _ = _photo(rgb, classes, grid, filled=filled, fill_texture=False)
    same, _ = _photo(rgb, classes, grid)
    assert np.array_equal(flat, same), "with the setting off the fill is painted with what it has, as before"
    real = _local_sd(_luma(flat[lawn]))
    assert _local_sd(_luma(flat[strip])) < 0.35 * real, "RP-10: painted fill is nearly textureless green"
    out, qa = _photo(rgb, classes, grid, filled=filled)
    got = _local_sd(_luma(out[strip]))
    assert 0.75 * real <= got <= 1.25 * real, (got, real)
    assert qa["lawn_fill_px"] == pytest.approx(140 * 24, rel=0.05)
    # a lawn's texture, not a smear: as much change from one pixel to the next along the strip as across it
    y = _luma(out[strip])
    lawn_y = _luma(out[lawn])
    for axis in (0, 1):
        assert np.abs(np.diff(y, axis=axis)).mean() > 0.7 * np.abs(np.diff(lawn_y, axis=axis)).mean()
    # one green at one brightness still: the strip is neither darker nor lighter than the lawn
    assert abs(np.median(y) - np.median(lawn_y)) < 4
    # everything that is not painted fill is what it was
    assert np.array_equal(out[~filled], flat[~filled])
    # the same picture whatever the blocks
    again, _ = _photo(rgb, classes, grid, filled=filled, block_px=64)
    assert _same_picture(again, out)
    # ...also where the lawn that gives the texture lies two steps away, beyond a block's usual margin
    wide = filled.copy()
    wide[160:300, 300:396] = True  # 96 px of fill: its east half finds lawn only at the second step, 96 px west
    whole, _ = _photo(rgb, classes, grid, filled=wide)
    for block in (64, 100):
        blocks, _ = _photo(rgb, classes, grid, filled=wide, block_px=block)
        assert _same_picture(blocks, whole), block


def test_fill_with_no_painted_lawn_in_reach_keeps_its_own_texture():
    rgb, classes, filled = _filled_yard()
    filled[:] = False
    # the whole lawn made up: nowhere to take a texture from
    lawn = classes == lc.LOW_VEGETATION
    filled[lawn] = True
    out, _ = _photo(rgb, classes, _grid(500, 300), filled=filled)
    plain, _ = _photo(rgb, classes, _grid(500, 300))
    assert np.array_equal(out, plain)
    residual = np.zeros((40, 60), np.float32)
    residual[:, :30] = np.random.default_rng(0).normal(0, 0.1, (40, 30))
    need = np.zeros((40, 60), bool)
    need[10:30, 40:50] = True
    kept, served = lawns._fill_texture(residual, need, np.zeros((40, 60), bool))
    assert np.array_equal(kept, residual) and not served.any()
    donor = np.zeros((120, 160), bool)
    donor[:, :60] = True  # lawn to the west
    wide = np.zeros((120, 160), np.float32)
    wide[:, :60] = np.random.default_rng(0).normal(0, 0.1, (120, 60))
    need = np.zeros((120, 160), bool)
    need[40:80, 70:90] = True  # a patch of fill 10 px east of it
    out, served = lawns._fill_texture(wide, need, donor)
    assert served[need].all() and np.array_equal(out[40:80, 70:90], wide[40:80, 22:42]), "the lawn 48 px to the west"
    assert np.array_equal(out[~need], wide[~need])


def test_more_texture_without_dark_patches():
    # D-02: the review measured 2.8 levels of local contrast inside Media's lawns and asked for 5 or more.
    # "shade" and "texture" raise it; "shade_range" and "texture_range" bound what a pixel may become, so that
    # a branch's shadow, amplified, does not come back as a dark patch
    rgb, classes = _yard()
    streaks = np.zeros((300, 500), bool)  # shadows of bare branches over the sunlit lawn, 2 px wide, 60 % dark
    for col in (232, 262, 292, 322):  # (the shading filter's 5 px guide takes wider ones for shade, not texture)
        streaks[170:300, col:col + 2] = True
    rgb[streaks] = np.clip(rgb[streaks].astype(float) * 0.6, 0, 255).astype(np.uint8)
    lawn = _lawn_only(SUN)
    plain, model = _painted(rgb, classes)
    assert model["settings"]["shade_range"] == [0.7, 1.3] and model["settings"]["texture_range"] == [0.55, 1.6]
    explicit, _ = _painted(rgb, classes, shade_range=(0.7, 1.3), texture_range=(0.55, 1.6))
    assert np.array_equal(explicit, plain), "the defaults are the bounds the step always had"
    base_sd = _local_sd(_luma(plain[SUN, 160:196]))  # lawn without streaks
    more, _ = _painted(rgb, classes, shade=0.35, texture=2.5)
    assert _local_sd(_luma(more[SUN, 160:196])) > 2.0 * base_sd, "two and a half times the texture"
    green = _luma(np.asarray(model["green"]))
    assert np.median(_luma(more[lawn & streaks])) < 0.62 * green, "and the branch shadows come back near black"
    bounded, m2 = _painted(rgb, classes, shade=0.35, texture=2.5, shade_range=(0.85, 1.2), texture_range=(0.75, 1.45))
    assert m2["settings"]["texture_range"] == [0.75, 1.45]
    assert _local_sd(_luma(bounded[SUN, 160:196])) > 1.8 * base_sd
    inner = lawn.copy()
    inner[:, :160], inner[:, 392:] = False, False
    assert _luma(bounded[inner]).min() >= 0.85 * 0.75 * green - 2, "no pixel under the floor the two ranges set"
    assert np.median(_luma(bounded[lawn & streaks])) >= 0.7 * green


# ------------------------------------------------------------ the rules' parts


def test_a_single_cell_without_a_signal_is_not_painted_but_its_lawn_is_still_trusted():
    lawn = np.ones((20, 20), bool)
    ndvi = np.full((20, 20), 0.32, np.float32)
    ndvi[10, 10] = 0.05  # a stepping stone: the cell rule, on the cell itself
    g = lawns.nir_gates(ndvi, lawn)
    assert g["paint"][10, 10] == 0.0 and g["paint"][10, 11] == 1.0
    assert g["trust"][10, 10] == 1.0, "the trust reads the 3 x 3 cells around: (8 x 0.32 + 0.05) / 9 = 0.29"
    assert g["signal"][10, 10] == pytest.approx(0.29, abs=0.005) and not g["bare"].any()


def test_no_pixel_of_a_cell_without_a_signal_is_painted():
    # Between two cells the weights are blended; a pixel in a cell that may not be painted takes none of its
    # neighbour's weight, or the rim of every car park would be a third painted
    rgb, classes = _car_park()
    grid = _grid(500, 300)
    origin, shape = _lattice(grid)
    ndvi = _cells(_yard_ndvi(classes, car_park=True), grid, origin, shape)
    out, _ = _photo(rgb, classes, grid, ndvi=ndvi, lattice_origin=origin)
    e, n = grid.centers_local()
    col, row = np.floor((e - origin[0]) / 0.5).astype(int), np.floor((origin[1] - n) / 0.5).astype(int)
    own = ndvi[row, col]
    bare = own < 0.10
    assert bare.sum() > 50000 and not _changed(out, rgb)[bare].any()
    rim = bare & ~np.roll(bare, 3, axis=1)  # the first pixels of the car park beside the lawn
    assert rim[10:290].sum() > 200


def test_crown_gates_on_a_lattice():
    canopy = np.zeros((80, 120), bool)
    canopy[10:70, 10:110] = True
    signal = np.full((80, 120), 0.32, np.float32)
    rng = np.random.default_rng(0)
    open_ground = np.ones((80, 120), bool)
    open_ground[10:70, 10:60] = rng.random((60, 50)) < 0.40  # bare crowns
    open_ground[10:70, 60:110] = rng.random((60, 50)) < 0.04  # closed crowns
    g = lawns.crown_gates(signal, open_ground, canopy)
    assert g.dtype == np.float32 and g[~canopy].max() == 0.0, "only canopy cells are asked"
    assert g[20:60, 20:50].min() == 1.0 and g[20:60, 70:100].max() == 0.0
    # in real woods the same ground is not lawn; a clearing is
    woods = np.ones((80, 120), np.float32)
    assert lawns.crown_gates(signal, open_ground, canopy, woods).max() == 0.0
    glade = open_ground.copy()
    glade[15:65, 15:55] = rng.random((50, 40)) < 0.9
    g = lawns.crown_gates(signal, glade, canopy, woods)
    assert g[30:50, 25:45].min() == 1.0 and g[20:60, 75:100].max() == 0.0
    half = lawns.crown_gates(signal, open_ground, canopy, np.full((80, 120), 0.5, np.float32))
    assert half[20:60, 20:50].max() == pytest.approx(0.5)
    # the band: no signal, no lawn; unknown, no rule
    weak = signal.copy()
    weak[20:40, 20:50] = 0.15
    weak[40:60, 20:50] = np.nan
    g = lawns.crown_gates(weak, open_ground, canopy)
    assert g[20:60, 20:50].max() == 0.0
    mid = lawns.crown_gates(np.full((80, 120), 0.25, np.float32), open_ground, canopy)
    assert mid[40, 35] == pytest.approx(0.5, abs=0.01), "crown_ndvi 0.22 to 0.28"
    # the open share is taken among canopy cells: an evergreen beside an open lawn does not borrow the lawn's
    lone = np.zeros((80, 120), bool)
    lone[30:50, 30:50] = True
    closed = np.ones((80, 120), bool)
    closed[30:50, 30:50] = False
    assert lawns.crown_gates(signal, closed, lone).max() == 0.0


def test_hedge_gates_on_a_lattice():
    canopy_h = np.zeros((60, 80), np.float32)
    canopy_h[20:40, 20:40] = 12.0
    canopy_h[20:40, 60:70] = 2.0  # a shrub
    canopy_h[50, 50] = np.nan
    signal = np.full((60, 80), 0.55, np.float32)
    g = lawns.hedge_gates(signal, canopy_h)
    assert g[30, 30] == 1.0 and g[30, 65] == 0.0 and g[50, 50] == 0.0
    assert g[30, 43] == 1.0 and g[30, 44] == 0.0, "within 2 m (four cells) of the crown"
    assert lawns.hedge_gates(signal, canopy_h, {**lawns.LANDCOVER, "hedge_reach_m": 0.0})[30, 41] == 0.0
    assert lawns.hedge_gates(signal, canopy_h, {**lawns.LANDCOVER, "hedge_canopy_m": 1.5})[30, 65] == 1.0
    for value, weight in ((0.39, 0.0), (0.45, 0.5), (0.50, 1.0)):
        assert lawns.hedge_gates(np.full((60, 80), value, np.float32), canopy_h)[30, 30] == pytest.approx(weight, abs=0.01)
    unknown = signal.copy()
    unknown[30, 30] = np.nan
    assert lawns.hedge_gates(unknown, canopy_h)[30, 30] == 0.0


def test_box_share_counts_cells_exactly():
    m = np.zeros((9, 9), bool)
    m[4, 4] = True
    s = lawns._box_share(m, 1)
    assert s[4, 4] == pytest.approx(1 / 9) and s[3, 3] == pytest.approx(1 / 9) and s[2, 2] == 0.0
    full = lawns._box_share(np.ones((9, 9), bool), 2)
    assert full[4, 4] == 1.0 and full[0, 0] == pytest.approx(9 / 25), "cells outside the raster count as not set"
    assert np.array_equal(lawns._box_share(m, 0), m.astype(np.float32))


def test_the_lattices_are_located_on_each_other_to_a_thousandth_of_a_cell():
    from pixelmedia.photogrid import mosaic_to_lidar

    grid = _grid(700, 500)
    e, n = grid.centers_local()
    fast_e, fast_n = lawns._local_coords(grid)
    assert np.abs(fast_e - e).max() < 5e-4 and np.abs(fast_n - n).max() < 5e-4, "meters: a thousandth of a 0.5 m cell"
    origin, shape = _lattice(grid)
    image = np.random.default_rng(0).integers(0, 255, grid.shape).astype(np.uint8)
    mask = image > 100
    a, b = lawns._on_lattice(grid, origin, shape, 0.5, image, mask)
    assert a.dtype == np.uint8 and b.dtype == bool
    exact = mosaic_to_lidar(image, grid, origin, shape, method="nearest", fill=0)
    assert (a != exact).mean() < 1e-3 and np.array_equal(b, a > 100)
    tiny = grid.window(10, 10, 2, 2)
    te, tn = lawns._local_coords(tiny)
    assert np.allclose(te, e[10:12, 10:12]) and np.allclose(tn, n[10:12, 10:12])
    # the mesh is the mosaic's own: a pixel gets one position, whichever window (block) asks for it
    a, b = grid.window(37, 91, 300, 200), grid.window(100, 50, 400, 300)
    (ae, an), (be, bn) = lawns._local_coords(a), lawns._local_coords(b)
    assert np.abs(ae[:, 63:] - be[41:241, :237]).max() < 1e-9 and np.abs(an[:, 63:] - bn[41:241, :237]).max() < 1e-9


def test_media_car_park_stays_grey_with_the_infrared_band():
    # V-verify-ground-01: a car park of 2,200 m2 with about 40 cars that the land cover calls low vegetation
    # (frame_03_04 at 193, 344), two fifths of it painted. Reads Media's tiles, land cover and band cache
    from pixelmedia import imagery, ndvi, sources
    from pixelmedia.photogrid import MosaicGrid, lidar_to_mosaic
    from pixelmedia.projection import load_config

    try:
        cfg = load_config("media_borough")
        manifest = json.loads((sources.RAW / "MANIFEST.json").read_text())
        if not lc.path(cfg).exists() or imagery.manifest_key(cfg) not in manifest:
            pytest.skip("Media's data is not on disk")
        win = MosaicGrid.for_area(cfg).window_around(-75.393986, 39.924006, 420.0)  # wide enough to measure a model
        bands = ndvi.load_cached(cfg)
    except (FileNotFoundError, KeyError):
        pytest.skip("Media's data is not on disk")
    if bands is None or not phototone.tile_mask(win).all():
        pytest.skip("Media's band cache or imagery tiles are not on disk")
    rgb = win.read()
    classes = phototone.landcover_on_grid(cfg, win)
    rgb = phototone.apply(rgb, phototone.fit(phototone.measure(rgb, classes, step=2)))
    model = lawns.lawn_model(rgb, classes, step=2)
    kw = dict(valid=np.ones(classes.shape, bool), model=model)
    blind, _ = lawns.lawn_photo(cfg, rgb, win, classes, **kw)
    out, qa = lawns.lawn_photo(cfg, rgb, win, classes, ndvi=bands.ndvi, lattice_origin=bands.origin,
                               lattice_res=bands.res, filled=False, **kw)  # the photo as fetched: nothing is made up
    signal = lidar_to_mosaic(bands.ndvi, bands.origin, win, method="bilinear", res=bands.res)
    lawn_class = classes == lc.LOW_VEGETATION
    paved, grass = lawn_class & (signal < 0.06), lawn_class & (signal > 0.30)
    assert paved.sum() > 20000 and grass.sum() > 20000
    assert _changed(blind, rgb)[paved].mean() > 0.2, "the land cover's word paints the car parks, street map or not"
    assert _changed(out, rgb)[paved].mean() < 0.02
    assert _changed(out, rgb)[grass].mean() > _changed(blind, rgb)[grass].mean() - 0.03, "the lawns around keep their paint"
    assert qa["lawn_ndvi"]["bare_patches"] >= 1


def test_the_band_settles_what_the_street_map_made_doubtful(tmp_path, monkeypatch):
    # Where a mapped way runs over the land cover's vegetation nothing in full shade is painted nearby: it keeps a
    # car park grey that the land cover takes for lawn, and leaves real lawns beside drives dark (10 of the 24
    # largest such patches on Media). The band knows which is which
    from shapely.geometry import LineString

    from pixelmedia import landcover as lc_module

    rgb, classes = _car_park()
    grid = _grid(500, 300)

    def cells_for(cfg, res_m, bounds, lc=None):
        rows, cols = lc_module.grid_shape(bounds, res_m)
        east = bounds[0] + (np.arange(cols) + 0.5) * res_m
        north = bounds[3] - (np.arange(rows) + 0.5) * res_m
        x, y = grid.local_to_px(*np.meshgrid(east, north))
        r, c = np.clip(np.floor(y).astype(int), 0, 299), np.clip(np.floor(x).astype(int), 0, 499)
        return classes[r, c]

    monkeypatch.setattr(lc_module, "class_grid_local", cells_for)
    e, n = grid.px_to_local([232.0, 232.0], [5.0, 295.0])  # a drive along the lawn's east side, 4 m from the car park
    drive = LineString([(float(e[0]), float(n[0])), (float(e[1]), float(n[1]))])
    origin, shape = _lattice(grid)
    ndvi = _cells(_yard_ndvi(classes, car_park=True), grid, origin, shape)
    shaded_lawn = (slice(20, 120), slice(215, 240))  # real lawn in the zone, clear of the path
    shaded_lot = (slice(20, 120), slice(256, 268))  # the car park's edge in the zone
    doubted, qa = _photo(rgb, classes, grid, ways=[drive])
    assert qa["lawn_unsure_px"] > 0
    assert _changed(doubted, rgb)[shaded_lawn].mean() < 0.01 and _changed(doubted, rgb)[shaded_lot].mean() < 0.01
    out, _ = _photo(rgb, classes, grid, ways=[drive], ndvi=ndvi, lattice_origin=origin)
    assert _changed(out, rgb)[shaded_lawn].mean() > 0.99, "a signal of 0.32: a lawn, painted although a way is near"
    assert _changed(out, rgb)[shaded_lot].mean() < 0.01, "no signal: pavement, as the street map suspected"
    # where the band is unknown the street map's doubt stands
    unknown = ndvi.copy()
    unknown[:] = np.nan
    same, _ = _photo(rgb, classes, grid, ways=[drive], ndvi=unknown, lattice_origin=origin)
    assert np.array_equal(same, doubted)
    kept, _ = _photo(rgb, classes, grid, ways=[drive], ndvi=ndvi, lattice_origin=origin, ndvi_settles_ways=False)
    assert _changed(kept, rgb)[shaded_lawn].mean() < 0.01


def test_a_roofs_picture_on_made_up_ground_is_no_bare_patch():
    # In the band a leaning roof's picture lies on the ground the true-ortho step made up: no signal, and nothing
    # to do with the ground. Counted as a patch without a signal it would take the worn turf beside it with it
    rgb, classes = _yard()
    grid = _grid(500, 300)
    origin, shape = _lattice(grid)
    truth = _yard_ndvi(classes)
    truth[170:300, 352:372] = 0.125  # a strip of worn turf, sunlit, 4.6 m wide: no pavement by its median, half painted
    truth[170:300, 372:396] = 0.03  # ...and beside it, wider, the band shows a roof's picture
    filled = np.zeros(classes.shape, bool)
    filled[170:300, 372:396] = True  # which lies on made-up ground
    ndvi = _cells(truth, grid, origin, shape)
    turf = (slice(180, 290), slice(356, 368))
    out, qa = _photo(rgb, classes, grid, ndvi=ndvi, lattice_origin=origin, filled=filled, fill_texture=False)
    assert _changed(out, rgb)[turf].mean() > 0.95, "the turf is judged by its own median"
    without, qa0 = _photo(rgb, classes, grid, ndvi=ndvi, lattice_origin=origin)
    assert _changed(without, rgb)[turf].mean() < 0.05, "this is what the mask is for: one patch with the roof's picture"
    assert qa["lawn_ndvi"]["bare_m2"] < qa0["lawn_ndvi"]["bare_m2"] - 100
    assert qa["lawn_ndvi"]["cells"] < qa0["lawn_ndvi"]["cells"]


def test_a_hedge_keeps_its_texture_within_bounds(monkeypatch):
    rgb, classes, grid, origin, ndvi, open_ground = _grove_inputs(monkeypatch)
    rows, cols = GROVE_BOXES[SPRUCE]
    rng = np.random.default_rng(12)
    crown = np.array([33.0, 40.0, 30.0]) * np.exp(rng.normal(0, 0.05, (90, 90)))[..., None]
    crown[rng.random((90, 90)) < 0.08] *= 0.45  # deep holes between the boughs
    crown[rng.random((90, 90)) < 0.08] *= 1.9  # and lit tips
    rgb[rows, cols] = np.clip(crown, 0, 255)
    canopy_h = np.zeros(ndvi.shape, np.float32)
    canopy_h[_cell_box(grid, origin, rows, cols)] = 11.0
    out, qa = _grove_photo(rgb, classes, grid, ndvi=ndvi, open_ground=open_ground, canopy_h=canopy_h, lattice_origin=origin)
    inner = _inner(SPRUCE)
    scale = qa["lawn_model"]["pavement_level"] / lawns.LANDCOVER["pavement_reference"]
    hedge = _luma(np.asarray(lawns.LANDCOVER["hedge_green"]) * scale)
    y = _luma(out[inner])
    lo, hi = lawns.HEDGE_TEXTURE
    assert y.min() >= lo * hedge - 1.5 and y.max() <= hi * hedge + 1.5, (y.min(), y.max(), hedge)
    assert (y < 0.9 * hedge).mean() > 0.03 and (y > 1.1 * hedge).mean() > 0.03, "the holes and the tips are still there"
    assert lo * hedge > 55, "no painted pixel under the level the review counted as a dark blob"


def test_the_shade_range_bounds_how_dark_a_shadow_stays():
    rgb, classes = _yard()  # the lawn's north half lies in a building's shadow, 0.36 of the light
    sun, shade = _lawn_only(SUN), _lawn_only(SHADE)
    deep, _ = _painted(rgb, classes, shade=0.5)
    ratio = np.median(_luma(deep[shade])) / np.median(_luma(deep[sun]))
    assert 0.66 <= ratio <= 0.76, f"half of the shading kept, down to the default floor of 0.7: {ratio:.2f}"
    held, _ = _painted(rgb, classes, shade=0.5, shade_range=(0.9, 1.1))
    ratio = np.median(_luma(held[shade])) / np.median(_luma(held[sun]))
    assert 0.87 <= ratio <= 0.95, f"the range's floor: {ratio:.2f}"


# ------------------------------------------------------------ what the step must be told
# The repairs after the review of the round above (R-lawns-01 to -12). The step is wired by hand into a build
# that may start from any of its caches: what it cannot find out for itself it must be told, and what it is
# told must be what it says it is.


def _band_args(grid, ndvi, origin, **kw):
    args = dict(valid=np.ones(grid.shape, bool), hints=(), ways=(), under_trees=False, step=1, ndvi=ndvi,
                lattice_origin=origin)
    args.update(kw)
    return args


def test_with_the_band_the_step_must_be_told_about_made_up_ground():
    # R-lawns-04: lawn_photo cannot know that a true-ortho mask exists. Called with the band and without the
    # mask (a build that starts from a later cache and does not read it back) it believed the band on made-up
    # ground, where the band shows the roof that leaned over it: on Media the painted share of the fill beside
    # buildings fell from 82 % to 51 % without a word, and a warm build made another lawns photo than a cold one
    rgb, classes = _yard()
    grid = _grid(500, 300)
    origin, shape = _lattice(grid)
    truth = _yard_ndvi(classes)
    strip = (slice(170, 300), slice(352, 396))  # sunlit lawn against the roofs, 10 m wide
    truth[strip] = 0.03  # in the band a roof's picture lies on it
    filled = np.zeros(classes.shape, bool)
    filled[strip] = True  # in the photo the true-ortho step has made the ground up
    ndvi = _cells(truth, grid, origin, shape)
    inner = (slice(180, 290), slice(360, 388))
    cfg = {"name": "nowhere"}
    with pytest.raises(ValueError, match="filled"):
        lawns.lawn_photo(cfg, rgb, grid, classes, **_band_args(grid, ndvi, origin))
    with pytest.raises(ValueError, match="filled"):
        lawns.lawn_photo(cfg, rgb, grid, classes, **_band_args(grid, ndvi, origin, filled=None))
    told, qa = lawns.lawn_photo(cfg, rgb, grid, classes, **_band_args(grid, ndvi, origin, filled=filled,
                                                                      fill_texture=False))
    assert _changed(told, rgb)[inner].mean() > 0.95, "made-up ground: the band is unknown, the land cover's word paints"
    assert "lawn_fill_px" in qa
    # an area whose photo has no made-up ground says so outright: the band is then believed everywhere
    none, qa0 = lawns.lawn_photo(cfg, rgb, grid, classes, **_band_args(grid, ndvi, origin, filled=False))
    assert _changed(none, rgb)[inner].mean() < 0.05 and "lawn_fill_px" not in qa0
    lawn = (slice(180, 290), slice(160, 195))
    assert _changed(none, rgb)[lawn].mean() > 0.99 and _changed(told, rgb)[lawn].mean() > 0.99
    # without the band there is nothing to say: None is the step as it was, and False says the same
    plain, _ = _photo(rgb, classes, grid)
    for value in (None, False):
        same, qa1 = _photo(rgb, classes, grid, filled=value)
        assert np.array_equal(same, plain) and "lawn_fill_px" not in qa1
    # ...and a mask is a bool raster on the photo's pixels, nothing else
    for bad in (True, filled.astype(np.uint8), filled.astype(np.float32), filled[:10]):
        with pytest.raises(ValueError, match="filled"):
            _photo(rgb, classes, grid, filled=bad)


def test_a_mask_on_the_lattice_must_be_a_mask(monkeypatch):
    # R-lawns-05: every raster that is meant as a mask was cast with astype(bool), and NaN is True: a height
    # raster with NaN off the roofs, handed over as `keep`, kept the whole photo. Nothing was painted and nothing
    # was said (QA lawn_corrected_px 0)
    rgb, classes, grid, origin, ndvi, open_ground = _grove_inputs(monkeypatch)
    bed = (slice(40, 130), slice(290, 340))  # plain lawn east of the evergreen: say, a porch roof's picture
    inner = (slice(46, 124), slice(296, 334))
    lawn = (slice(140, 165), slice(60, 250))
    roof = np.zeros(ndvi.shape, bool)
    roof[_cell_box(grid, origin, *bed)] = True
    heights = np.where(roof, 5.0, np.nan).astype(np.float32)  # as a height model has it
    with pytest.raises(ValueError, match="keep.*bool"):
        _grove_photo(rgb, classes, grid, keep=heights, lattice_origin=origin)
    with pytest.raises(ValueError, match="keep.*bool"):
        _grove_photo(rgb, classes, grid, keep=[roof, heights], lattice_origin=origin)
    with pytest.raises(ValueError, match="keep.*bool"):
        _grove_photo(rgb, classes, grid, keep=np.where(roof, 5.0, 0.0).astype(np.float32), lattice_origin=origin)
    # said as a mask, the same raster keeps the roof and nothing else
    out, qa = _grove_photo(rgb, classes, grid, keep=np.isfinite(heights) & (heights > 0), lattice_origin=origin)
    assert np.array_equal(out[inner], rgb[inner]) and _changed(out, rgb)[lawn].mean() > 0.99
    assert qa["lawn_keep_px"] == pytest.approx(90 * 50, rel=0.1)
    # the other two masks of the lattice
    kw = dict(ndvi=ndvi, lattice_origin=origin)
    with pytest.raises(ValueError, match="open_ground.*bool"):
        _grove_photo(rgb, classes, grid, open_ground=open_ground.astype(np.uint8), **kw)
    with pytest.raises(ValueError, match="open_ground.*bool"):
        _grove_photo(rgb, classes, grid, open_ground=np.where(open_ground, 1.0, np.nan), **kw)
    with pytest.raises(ValueError, match="ndvi_ok.*bool"):
        _grove_photo(rgb, classes, grid, ndvi_ok=np.ones(ndvi.shape, np.float32), **kw)
    # ...and of the gates' own functions
    with pytest.raises(ValueError, match="lawn.*bool"):
        lawns.nir_gates(ndvi, np.ones(ndvi.shape, np.uint8))
    with pytest.raises(ValueError, match="ok.*bool"):
        lawns.nir_gates(ndvi, np.ones(ndvi.shape, bool), ok=np.full(ndvi.shape, np.nan, np.float32))
    signal = np.full(ndvi.shape, 0.3, np.float32)
    with pytest.raises(ValueError, match="open_ground.*bool"):
        lawns.crown_gates(signal, open_ground.astype(np.float32), np.ones(ndvi.shape, bool))
    with pytest.raises(ValueError, match="canopy.*bool"):
        lawns.crown_gates(signal, open_ground, np.ones(ndvi.shape, np.uint8))
    # numbers stay numbers: heights and the band are floats of any width
    a, _ = _grove_photo(rgb, classes, grid, open_ground=open_ground, canopy_h=np.full(ndvi.shape, 9.0, np.float64),
                        ndvi=ndvi.astype(np.float64), lattice_origin=origin)
    b, _ = _grove_photo(rgb, classes, grid, open_ground=open_ground, canopy_h=np.full(ndvi.shape, 9.0, np.float32),
                        ndvi=ndvi, lattice_origin=origin)
    assert np.array_equal(a, b)


def test_the_roof_keep_is_the_roof_surface_without_its_foliage(monkeypatch):
    # R-lawns-01: the true-ortho step's roof surface kept whole also keeps what it takes for a roof beside the
    # houses: shrubs, hedges, low crowns. Kept, an evergreen's dark picture is painted by no rule and the shadow
    # step leaves roof cells unlit: near black under its tree ball (Media, a 900 m window: 853 m2 of foliage left
    # darker than 60). The band tells the two apart: a roof reads 0.04, foliage 0.45 and more
    rgb, classes, grid, origin, ndvi, open_ground = _grove_inputs(monkeypatch)
    rows, cols = GROVE_BOXES[SPRUCE]
    rng = np.random.default_rng(11)
    rgb[rows, cols] = np.clip(np.array([33.0, 40.0, 30.0]) * np.exp(rng.normal(0, 0.12, (90, 90)))[..., None], 0, 255)
    canopy_h = np.zeros(ndvi.shape, np.float32)
    spruce_cells = _cell_box(grid, origin, rows, cols)
    canopy_h[spruce_cells] = 4.5
    porch = (slice(40, 130), slice(290, 340))  # plain lawn in the land cover and in the band (0.32)...
    rgb[porch] = np.array([55, 57, 62]) + rng.integers(-3, 4, (90, 50, 1))  # ...under a dark porch roof's picture
    porch_cells = _cell_box(grid, origin, *porch)
    surface = np.zeros(ndvi.shape, np.float32)  # the true-ortho step's roof surface: heights, 0 off the roofs
    surface[porch_cells] = 3.0
    surface[spruce_cells] = 4.5  # the evergreen beside the house, taken for a roof
    inner, shrub = (slice(46, 124), slice(296, 334)), _inner(SPRUCE)
    kw = dict(ndvi=ndvi, open_ground=open_ground, canopy_h=canopy_h, lattice_origin=origin)
    free, _ = _grove_photo(rgb, classes, grid, **kw)
    assert _changed(free, rgb)[inner].mean() > 0.9, "the band shows the lawn that leaned over the porch: a roof painted"
    assert _changed(free, rgb)[shrub].mean() > 0.97 and np.percentile(_luma(free[shrub]), 1) >= 55, "hedge green"
    whole, _ = _grove_photo(rgb, classes, grid, keep=surface > 0, **kw)
    assert np.array_equal(whole[inner], rgb[inner])
    assert np.array_equal(whole[shrub], rgb[shrub]) and _luma(whole[shrub]).mean() < 45, "the finding: left near black"
    keep = lawns.roof_keep(surface, ndvi)
    assert keep.dtype == bool and keep.shape == ndvi.shape
    out, qa = _grove_photo(rgb, classes, grid, keep=keep, **kw)
    assert np.array_equal(out[inner], rgb[inner]), "the roof is kept"
    assert np.array_equal(out[shrub], free[shrub]), "the foliage in the surface is painted as if nothing were kept"
    assert qa["lawn_keep_px"] == pytest.approx(90 * 50, rel=0.1)
    # the rule on the lattice: surface cells whose 3 x 3 signal is under 0.40, or unknown; nothing off the surface
    assert keep[porch_cells].all() and not keep[spruce_cells][2:-2, 2:-2].any() and not keep[surface <= 0].any()
    assert np.array_equal(lawns.roof_keep(surface > 0, ndvi), keep), "a mask of the surface serves as well"
    with_nan = np.where(surface > 0, surface, np.nan)
    assert np.array_equal(lawns.roof_keep(with_nan, ndvi), keep), "heights with NaN off the roofs: finite and over 0"
    roof = np.ones((7, 7), np.float32)
    nd = np.full((7, 7), 0.39, np.float32)
    assert lawns.roof_keep(roof, nd).all()
    nd[:] = 0.41
    assert not lawns.roof_keep(roof, nd).any()
    nd[3, 3] = 0.05  # one cell of roof in foliage: the 3 x 3 cells say foliage, (8 x 0.41 + 0.05) / 9 = 0.37 does not
    assert lawns.roof_keep(roof, nd)[3, 3] and not lawns.roof_keep(roof, nd)[0, 0]
    nd[:] = 0.05
    nd[3, 3] = 0.45  # one bright cell on a roof (noise, a skylight): (0.45 + 8 x 0.05) / 9 = 0.09 is no foliage
    assert lawns.roof_keep(roof, nd).all()
    nd[:] = 0.55
    nd[3, 3] = 0.10  # ...and one dull cell in a hedge is no roof: (8 x 0.55 + 0.10) / 9 = 0.50
    assert not lawns.roof_keep(roof, nd).any()
    nd[:] = 0.55
    nd[1, 1] = np.nan
    unknown = lawns.roof_keep(roof, nd)
    assert unknown[1, 1] and unknown.sum() == 1, "where the band is unknown the roof stays kept"
    ok = np.ones((7, 7), bool)
    ok[4:, :] = False
    assert np.array_equal(lawns.roof_keep(roof, np.full((7, 7), 0.55, np.float32), ndvi_ok=ok), ~ok)
    assert lawns.roof_keep(roof, np.full((7, 7), 0.55, np.float32), foliage_ndvi=0.6).all()
    with pytest.raises(ValueError, match="shape"):
        lawns.roof_keep(roof, np.zeros((7, 8), np.float32))
    with pytest.raises(ValueError, match="ndvi_ok.*bool"):
        lawns.roof_keep(roof, nd, ndvi_ok=np.ones((7, 7), np.uint8))


REEDS = np.array([146.0, 128.0, 98.0])  # dead reeds of a drained lake in January: a lawn's color, half its signal
BED_NDVI = 0.18  # Media's drained lake: 0.13 to 0.32 inside the mapped polygon, median 0.20; the lawns around 0.30 and more


def _meadow(seed=0):
    """(rgb, classes, ndvi per pixel, bed mask): a 400 x 500 px lawn (Low
    Vegetation everywhere, a street along its east side) in which the bed
    of a drained pond lies: an ellipse of dead reeds 55 m x 69 m around
    (row 200, col 200), which the land cover takes for lawn like the rest."""
    rng = np.random.default_rng(seed)
    h, w = 400, 500
    classes = np.full((h, w), lc.LOW_VEGETATION, np.uint8)
    rgb = YARD_GRASS * np.exp(rng.normal(0, 0.05, (h, w)))[..., None]
    ndvi = np.full((h, w), LAWN_NDVI, np.float32)
    rows, cols = np.mgrid[0:h, 0:w]
    bed = ((rows - 200) / 120.0) ** 2 + ((cols - 200) / 150.0) ** 2 <= 1.0
    rgb[bed] = (REEDS * np.exp(rng.normal(0, 0.07, (h, w)))[..., None])[bed]
    ndvi[bed] = BED_NDVI
    classes[:, 470:] = lc.ROADS
    rgb[:, 470:] = (135.0 + rng.normal(0, 6.0, (h, w - 470)))[..., None]
    ndvi[:, 470:] = PAVED_NDVI
    ndvi += rng.normal(0, 0.01, (h, w)).astype(np.float32)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8), classes, ndvi, bed


def _px_box(grid, rows, cols):
    """A box of the photo's pixels as a shapely polygon in local meters."""
    from shapely.geometry import box

    e, n = grid.px_to_local([cols.start, cols.stop], [rows.start, rows.stop])
    return box(float(min(e)), float(min(n)), float(max(e)), float(max(n)))


def test_a_dried_ponds_bed_is_its_weak_signal_ground_not_the_mapped_outline():
    # R-lawns-03: the wetland inventory's outline of Media's drained lake is not the bed's. Kept as it is drawn,
    # 1,346 m2 of lawn inside it lost their paint and 2,916 m2 of the bed's reeds outside it kept theirs: two
    # straight edges in frame_03_04. The band draws the bed: its reeds read under 0.25 where a lawn reads 0.30
    rgb, classes, ndvi_px, bed = _meadow()
    grid = _grid(500, 400)
    origin, shape = _lattice(grid)
    ndvi = _cells(ndvi_px, grid, origin, shape)
    mapped = _px_box(grid, slice(100, 300), slice(220, 420))  # the inventory's outline: 46 m square, 10 m too far east
    lawn_inside = (slice(110, 290), slice(365, 410))  # lawn that the outline takes for the pond
    bed_inside = (slice(150, 250), slice(230, 330))
    bed_beside = (slice(150, 250), slice(165, 212))  # the bed west of the outline, within 15 m (65 px) of it
    bed_beyond = (slice(170, 230), slice(70, 140))  # ...and further off
    kw = dict(ndvi=ndvi, lattice_origin=origin)
    free, _ = _photo(rgb, classes, grid, **kw)
    for part in (lawn_inside, bed_inside, bed_beside, bed_beyond):
        assert _changed(free, rgb)[part].mean() > 0.97, "D-07: the reeds have a lawn's color, the bed is painted as one"
    drawn, _ = _photo(rgb, classes, grid, keep=[mapped], **kw)
    assert not _changed(drawn, rgb)[lawn_inside].any(), "the finding: the lawn inside the outline loses its paint"
    assert _changed(drawn, rgb)[bed_beside].mean() > 0.97, "...and the bed beside it keeps its own"
    keep = lawns.pond_bed(mapped, ndvi, origin)
    assert keep.dtype == bool and keep.shape == ndvi.shape
    out, qa = _photo(rgb, classes, grid, keep=keep, **kw)
    assert not _changed(out, rgb)[bed_inside].any() and not _changed(out, rgb)[bed_beside].any(), "the bed is kept"
    assert _changed(out, rgb)[lawn_inside].mean() > 0.99, "the lawn inside the outline is painted"
    # ...as if nothing were kept, but for what the shading filter makes of its new neighbour, the unpainted bed
    assert np.abs(out[lawn_inside].astype(int) - free[lawn_inside].astype(int)).max() <= 4
    assert _changed(out, rgb)[bed_beyond].mean() > 0.97, "weak ground more than 15 m off the outline is not taken for the bed"
    assert qa["lawn_keep_px"] == pytest.approx(int(keep.sum()) * (0.5 / grid.pixel_m) ** 2, rel=0.05)
    # the rule on the lattice
    signal = lawns.nir_gates(ndvi, np.ones(shape, bool))["signal"]
    inside = _cells(lawns.geometry_mask([mapped], grid), grid, origin, shape, "nearest").astype(bool)
    near = _cells(lawns.geometry_mask([mapped], grid, 15.0), grid, origin, shape, "nearest").astype(bool)
    rim = _cells(lawns.geometry_mask([mapped.exterior.buffer(1.0), mapped.buffer(15.0).exterior.buffer(1.0)], grid),
                 grid, origin, shape, "nearest").astype(bool)  # cells whose side of a line the two rasterizers may call apart
    assert not keep[signal >= 0.30].any(), "nothing that reads as a lawn"
    assert keep[inside & ~rim & (signal < 0.30)].all(), "inside the outline: all that is not clearly lawn"
    whole_bed = _cells(bed, grid, origin, shape, "nearest").astype(bool)
    assert keep[near & ~inside & ~rim & whole_bed & (signal < 0.25)].all() and not keep[~near & ~rim].any()
    street = near & ~inside & ~rim & (signal < 0.10)  # the street east of the outline: weak, within reach, not joined
    assert street.sum() > 500 and not keep[street].any()
    far = lawns.pond_bed(mapped, ndvi, origin, reach_m=45.0)
    assert (far & whole_bed).sum() > 0.97 * whole_bed.sum() and far[whole_bed].mean() > keep[whole_bed].mean() + 0.2
    # joined: weak ground near the outline that the bed does not reach is something else (worn turf, a path)
    apart = ndvi_px.copy()
    apart[330:360, 380:440] = BED_NDVI  # 7 m south of the outline, 9 m from the bed's rim
    cells = _cells(apart, grid, origin, shape)
    patch = _cell_box(grid, origin, slice(334, 356), slice(384, 436))
    assert not lawns.pond_bed(mapped, cells, origin)[patch].any()
    joined = apart.copy()
    joined[300:345, 395:425] = BED_NDVI  # the same patch with a neck of weak ground into the outline...
    joined[250:300, 330:425] = BED_NDVI  # ...and on to the bed
    assert lawns.pond_bed(mapped, _cells(joined, grid, origin, shape), origin)[patch].all()
    # between the two levels (0.27) ground is bed inside the outline, where the map says pond, and not outside it
    between = ndvi_px.copy()
    between[bed & (np.mgrid[0:400, 0:500][1] < 330)] = 0.27  # the bed's west part and middle
    got = lawns.pond_bed(mapped, _cells(between, grid, origin, shape), origin)
    assert got[_cell_box(grid, origin, *bed_inside)].all() and not got[_cell_box(grid, origin, *bed_beside)].any()
    assert lawns.pond_bed(mapped, _cells(between, grid, origin, shape), origin, bed_ndvi=0.29)[
        _cell_box(grid, origin, *bed_beside)].all()
    assert not lawns.pond_bed(mapped, _cells(between, grid, origin, shape), origin, lawn_ndvi=0.26)[
        _cell_box(grid, origin, slice(150, 250), slice(240, 310))].any()
    # where the band is unknown the map's word stands inside the outline, and nothing is added outside it
    blind = lawns.pond_bed(mapped, np.full(shape, np.nan, np.float32), origin)
    assert blind[inside & ~rim].all() and not blind[~inside & ~rim].any()
    ok = np.ones(shape, bool)
    ok[_cell_box(grid, origin, *lawn_inside)] = False
    assert lawns.pond_bed(mapped, ndvi, origin, ndvi_ok=ok)[_cell_box(grid, origin, *lawn_inside)].all()
    # several ponds, one raster; a pond off the lattice adds nothing
    other = _px_box(grid, slice(20, 60), slice(20, 60))  # on plain lawn: mapped, but nothing of a bed is there
    both = lawns.pond_bed([mapped, other, _px_box(grid, slice(-900, -800), slice(0, 50))], ndvi, origin)
    assert np.array_equal(both, keep)
    assert not lawns.pond_bed([], ndvi, origin).any()
    with pytest.raises(ValueError, match="ndvi_ok.*bool"):
        lawns.pond_bed(mapped, ndvi, origin, ndvi_ok=np.ones(shape, np.uint8))
    with pytest.raises(ValueError, match="bed_ndvi"):
        lawns.pond_bed(mapped, ndvi, origin, bed_ndvi=0.35)


def test_pond_hints_can_be_asked_for_the_ponds_at_given_points(tmp_path, monkeypatch):
    # the ponds a config names as dry (by a point on each) are the outlines pond_bed follows
    from pixelmedia import sources

    monkeypatch.setattr(sources, "RAW", tmp_path)
    cfg = {"name": "nowhere", "bbox_wgs84": [-75.40, 39.91, -75.38, 39.93]}

    def pond(lon, lat):
        ring = [[lon, lat], [lon + 0.001, lat], [lon + 0.001, lat + 0.001], [lon, lat + 0.001], [lon, lat]]
        return {"type": "Feature", "properties": {"WETLAND_TYPE": "Freshwater Pond"},
                "geometry": {"type": "Polygon", "coordinates": [ring]}}

    features = [pond(-75.391, 39.920), pond(-75.396, 39.925)]
    (tmp_path / "nowhere_wetlands.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    every = lawns.pond_hints(cfg)
    assert len(every) == 2
    dry = lawns.pond_hints(cfg, at=[(-75.3955, 39.9255)])
    assert len(dry) == 1 and dry[0].equals(every[1])
    assert lawns.pond_hints(cfg, at=[]) == [] and lawns.pond_hints(cfg, at=[(-75.385, 39.915)]) == []
    assert len(lawns.pond_hints(cfg, at=[(-75.3955, 39.9255), (-75.3905, 39.9205), (-75.3906, 39.9206)])) == 2


def test_a_clearing_in_real_woods_is_lawn_only_where_the_photo_shows_one(monkeypatch):
    # R-lawns-10 with R-lawns-02: the clearing rule is the only way into real woods, and the LiDAR it reads was
    # flown three years after the photo. Where trees stood in the photo and none stand in the LiDAR (Media,
    # frame_02_04 at 72, 576: a strip of 1,400 m2) it called the woods' dark floor a clearing and painted it a
    # mottled lawn. A clearing is asked for twice now: open in the LiDAR, and not darker than a lawn in the photo
    rgb, classes, grid, origin, ndvi, open_ground = _grove_inputs(monkeypatch)
    glade, woods_px = _inner(GLADE), _inner(WOODS, 30)
    kw = dict(ndvi=ndvi, open_ground=open_ground, lattice_origin=origin)
    lawn, _ = _grove_photo(rgb, classes, grid, **kw)
    assert _changed(lawn, rgb)[glade].mean() > 0.97, "a mown clearing: lawn in the photo, open in the LiDAR"
    felled = rgb.copy()  # the same LiDAR over a photo in which the trees still stand: their floor in their shade
    rows, cols = GROVE_BOXES[GLADE]
    rng = np.random.default_rng(21)
    floor = LITTER * 0.5 * np.exp(rng.normal(0, 0.15, (rows.stop - rows.start, cols.stop - cols.start)))[..., None]
    felled[rows, cols] = np.clip(np.rint(floor), 0, 255)
    core = _inner(GLADE, 30)  # the brightness is a mean over 8 m: the strip's rim shares the light of what lies beside it
    out, qa = _grove_photo(felled, classes, grid, **kw)
    assert not _changed(out, felled)[core].any(), "the finding: a dark woods floor painted as a lawn"
    assert _changed(out, felled)[glade].mean() < 0.05
    assert _changed(out, felled)[_inner(CROWN)].mean() > 0.97, "the yard crown's lawn is asked nothing new"
    old, _ = _grove_photo(felled, classes, grid, crown_clearing_light=None, **kw)
    assert _changed(old, felled)[glade].mean() > 0.9, "the setting off: the rule as it was, the LiDAR's word alone"
    # where the photo holds no picture (beyond its tiles) there is no brightness to count: the lit half of a
    # clearing at the photo's rim is judged by what is seen of it, not darkened by the half that is not
    rim = np.ones(classes.shape, bool)
    rim[:, GROVE_BOXES[GLADE][1].start + 45:] = False  # no picture east of the glade's middle
    model = lawns.lawn_model(rgb, classes, np.ones(classes.shape, bool), step=1)  # the whole photo's, street included
    out, _ = lawns.lawn_photo({"name": "nowhere"}, rgb, grid, classes, valid=rim, hints=(), ways=(), model=model,
                              filled=False, **kw)
    seen = (slice(glade[0].start, glade[0].stop), slice(glade[1].start, GROVE_BOXES[GLADE][1].start + 40))
    assert _changed(out, rgb)[seen].mean() > 0.97 and not _changed(out, rgb)[:, GROVE_BOXES[GLADE][1].start + 45:].any()
    # a lawn under a bare yard crown in a building's shadow is still a lawn: the light is asked of clearings only
    shaded = rgb.copy()
    rows, cols = GROVE_BOXES[CROWN]
    shaded[rows.start - 30:rows.stop + 30, cols.start - 30:cols.stop + 30] = np.clip(
        shaded[rows.start - 30:rows.stop + 30, cols.start - 30:cols.stop + 30].astype(float) * 0.4, 0, 255).astype(np.uint8)
    out, _ = _grove_photo(shaded, classes, grid, **kw)
    assert _changed(out, shaded)[_inner(CROWN)].mean() > 0.97
    # a clearing must be the size of a crown (crown_clearing_m 8: open ground among the canopy within 8 m): a gap
    # 5 m across between bare crowns is not one
    small = open_ground.copy()
    wr, wc = _cell_box(grid, origin, *GROVE_BOXES[WOODS])
    small[wr, wc] = np.random.default_rng(22).random(small[wr, wc].shape) < 0.30  # the woods without their glade
    gap = _cell_box(grid, origin, slice(294, 316), slice(154, 176))  # 5 m x 5 m in the middle of the woods
    small[gap] = True
    grass = rgb.copy()
    mown = YARD_GRASS * np.exp(np.random.default_rng(23).normal(0, 0.05, (270, 300)))[..., None]
    grass[GROVE_BOXES[WOODS]] = np.clip(np.rint(mown), 0, 255)
    out, _ = _grove_photo(grass, classes, grid, ndvi=ndvi, open_ground=small, lattice_origin=origin)
    assert _changed(out, grass)[296:314, 156:174].mean() < 0.05 and _changed(out, grass)[woods_px].mean() < 0.02
    wide, _ = _grove_photo(grass, classes, grid, ndvi=ndvi, open_ground=small, lattice_origin=origin, crown_clearing_m=3.0)
    assert _changed(wide, grass)[296:314, 156:174].mean() > 0.9, "within 3 m the same gap would count as a clearing"


def test_box_total_sums_a_window_exactly():
    rng = np.random.default_rng(3)
    values = rng.integers(0, 256, (23, 17)).astype(np.uint8)
    for r in (1, 2, 5):
        padded = np.pad(values.astype(np.int64), r)
        want = np.array([[padded[i:i + 2 * r + 1, j:j + 2 * r + 1].sum() for j in range(17)] for i in range(23)])
        got = lawns._box_total(values, r)
        assert got.dtype == np.int32 and np.array_equal(got, want), r
    mask = values > 128
    assert np.array_equal(lawns._box_total(mask, 0), mask.astype(np.int32))
    assert lawns._box_total(np.ones((40, 60), bool), 16)[20, 30] == 33 * 33, "a clearing's window: 8 m either way"
    assert lawns._box_total(np.full((40, 60), 255, np.uint8), 16).max() == 255 * 33 * 33


def test_crown_gates_ask_the_photo_about_a_clearing():
    canopy = np.zeros((120, 160), bool)
    canopy[10:110, 10:150] = True
    signal = np.full((120, 160), 0.32, np.float32)
    rng = np.random.default_rng(0)
    open_ground = np.ones((120, 160), bool)
    open_ground[10:110, 10:150] = rng.random((100, 140)) < 0.10  # closed woods...
    open_ground[35:85, 20:60] = rng.random((50, 40)) < 0.92  # ...with a clearing 25 m x 20 m in the west
    open_ground[35:85, 100:140] = rng.random((50, 40)) < 0.92  # ...and one in the east
    woods = np.ones((120, 160), np.float32)
    light = np.full((120, 160), 0.85, np.float32)  # the photo's brightness there, as a share of a sunlit lawn's
    light[:, 80:] = 0.50  # the east clearing lies dark in the photo: the trees stood when it was taken
    blind = lawns.crown_gates(signal, open_ground, canopy, woods)
    assert blind[50:70, 30:50].min() == 1.0 and blind[50:70, 110:130].min() == 1.0, "without the photo: the LiDAR's word"
    g = lawns.crown_gates(signal, open_ground, canopy, woods, light=light)
    assert g.dtype == np.float32 and g[50:70, 30:50].min() == 1.0 and g[50:70, 110:130].max() == 0.0
    # the levels: Media's felled strip reads 0.51 to 0.60, its ninth lawn point 0.77: nothing under 0.62, all from 0.72
    for value, weight in ((0.60, 0.0), (0.67, 0.5), (0.72, 1.0), (0.77, 1.0)):
        got = lawns.crown_gates(signal, open_ground, canopy, woods, light=np.full((120, 160), value, np.float32))
        assert got[60, 40] == pytest.approx(weight, abs=0.02), value
    assert lawns.LANDCOVER["crown_clearing_light"] == (0.62, 0.72)
    wide = lawns.crown_gates(signal, open_ground, canopy, woods, {**lawns.LANDCOVER, "crown_clearing_light": (0.4, 0.45)},
                             light=light)
    assert wide[50:70, 110:130].min() == 1.0
    off = lawns.crown_gates(signal, open_ground, canopy, woods, {**lawns.LANDCOVER, "crown_clearing_light": None},
                            light=light)
    assert np.array_equal(off, blind)
    # the brightness is the clearing's, the mean over the canopy cells within crown_clearing_m: a branch's shadow
    # across a lawn (a dark cell or two) does not close it, and one bright cell does not open the dark strip
    streaked = light.copy()
    streaked[58:62, 20:60] = 0.30
    lone = light.copy()
    lone[60, 120] = 1.5
    assert lawns.crown_gates(signal, open_ground, canopy, woods, light=streaked)[60, 40] == 1.0
    assert lawns.crown_gates(signal, open_ground, canopy, woods, light=lone)[60, 120] == 0.0
    # ...and only theirs: bright ground beside the woods (a road, a lawn) lends the woods' rim nothing
    road = np.full((120, 160), 0.50, np.float32)
    road[~canopy] = 1.6
    assert lawns.crown_gates(signal, np.ones((120, 160), bool), canopy, woods, light=road).max() == 0.0
    # where the photo is unknown a clearing is not shown: no paint without a picture
    unknown = light.copy()
    unknown[:, :80] = np.nan
    assert lawns.crown_gates(signal, open_ground, canopy, woods, light=unknown)[50:70, 30:50].max() == 0.0
    # outside real woods the photo is not asked: the bare-crown rule is the LiDAR's and the band's
    dark = np.full((120, 160), 0.30, np.float32)
    yard = rng.random((120, 160)) < 0.40
    assert lawns.crown_gates(signal, yard, canopy, 0.0, light=dark)[20:100, 20:140].min() == 1.0
    with pytest.raises(ValueError, match="light"):
        lawns.crown_gates(signal, open_ground, canopy, woods, light=np.zeros((3, 3), np.float32))


def test_without_the_new_inputs_the_qa_record_is_that_of_before(monkeypatch):
    # R-lawns-08: with no new input the picture was bd42b21's and the QA record was not: lawn_model.settings held
    # the 20 settings of the optional inputs, so the QA file of an area that asks for nothing new changed. A
    # setting is written only when the input it belongs to is given. tests/fixtures/lawns/car_park_bd42b21_qa.json
    # is the record bd42b21 wrote for this yard (phaseB2d/repair-lawns/scripts/p12_fixture_qa.py)
    rgb, classes = _car_park()
    grid = _grid(500, 300)
    before = json.loads((FIX / "lawns" / "car_park_bd42b21_qa.json").read_text())
    out, qa = _photo(rgb, classes, grid)
    record = json.loads(json.dumps(qa))
    assert list(record) == list(before) and list(record["lawn_model"]) == list(before["lawn_model"])
    assert record["lawn_model"]["settings"] == before["lawn_model"]["settings"]
    assert list(record["lawn_model"]["settings"]) == list(before["lawn_model"]["settings"]), "in bd42b21's order: its bytes"
    for key in ("lawn_corrected_px", "lawn_mask_px", "lawn_hint_px", "lawn_unsure_px"):
        assert record[key] == pytest.approx(before[key], abs=10), key
    for key, value in before["lawn_model"].items():
        if key != "settings":
            assert record["lawn_model"][key] == (pytest.approx(value, rel=1e-3) if isinstance(value, float) else value), key
    old = set(before["lawn_model"]["settings"])
    # every setting that is not bd42b21's belongs to an input, or is one of the two bounds of the paint
    assert set(lawns.LANDCOVER) - old == set(lawns.SETTING_INPUTS) | set(lawns.PAINT_BOUNDS)
    assert set(lawns.PAINT_BOUNDS) == {"shade_range", "texture_range"}

    def added(**kw):
        return set(_photo(rgb, classes, grid, **kw)[1]["lawn_model"]["settings"]) - old

    origin, shape = _lattice(grid)
    ndvi = _cells(_yard_ndvi(classes, car_park=True), grid, origin, shape)
    band = {"ndvi_paint", "ndvi_trust", "ndvi_patch", "ndvi_patch_m2", "ndvi_settles_ways"}
    crowns = {"bare_crowns", "crown_ndvi", "crown_open", "crown_open_m", "crown_clearing", "crown_clearing_m",
              "crown_clearing_light", "crown_woods_m"}
    hedges = {"hedges", "hedge_ndvi", "hedge_canopy_m", "hedge_reach_m", "hedge_green"}
    at = dict(lattice_origin=origin)
    assert added(ndvi=ndvi, **at) == band
    assert added(ndvi=ndvi, open_ground=np.ones(shape, bool), **at) == band | crowns
    assert added(ndvi=ndvi, canopy_h=np.zeros(shape, np.float32), **at) == band | hedges
    filled = np.zeros(classes.shape, bool)
    assert added(filled=filled) == {"fill_texture"}
    assert added(ndvi=ndvi, open_ground=np.ones(shape, bool), canopy_h=np.zeros(shape, np.float32), filled=filled,
                 **at) == band | crowns | hedges | {"fill_texture"}
    # the LiDAR's rasters and a keep without the band switch no rule on: nothing to record
    assert added(open_ground=np.ones(shape, bool), canopy_h=np.zeros(shape, np.float32), keep=np.zeros(shape, bool),
                 **at) == set()
    # a setting given without its input does nothing and is not recorded; with it, its value is
    assert added(ndvi_paint=(0.12, 0.16), hedge_reach_m=3.0, fill_texture=False) == set()
    _, qa = _photo(rgb, classes, grid, ndvi=ndvi, ndvi_paint=(0.12, 0.16), **at)
    assert qa["lawn_model"]["settings"]["ndvi_paint"] == [0.12, 0.16]
    # the two bounds of the paint need no input: they are recorded when they are not the bounds the step always had
    assert added(shade_range=(0.7, 1.3), texture_range=(0.55, 1.6)) == set()
    assert added(shade_range=(0.85, 1.2)) == {"shade_range"}
    assert added(shade=0.35, texture=2.5, shade_range=(0.85, 1.2), texture_range=(0.75, 1.45)) == {"shade_range", "texture_range"}
    # a model measured before the round holds none of the new settings: the record says what the rules ran with
    model = lawns.lawn_model(rgb, classes, np.ones(classes.shape, bool), step=1, under_trees=False)
    assert set(model["settings"]) == set(lawns.LANDCOVER), "the model itself holds every setting: it says how to paint"
    aged = {**model, "settings": {k: v for k, v in model["settings"].items() if k in old}}
    _, qa = lawns.lawn_photo({"name": "nowhere"}, rgb, grid, classes, valid=np.ones(classes.shape, bool), hints=(), ways=(),
                             model=aged, ndvi=ndvi, filled=False, **at)
    assert set(qa["lawn_model"]["settings"]) - old == band and qa["lawn_model"]["settings"]["ndvi_trust"] == [0.15, 0.19]
    assert set(aged["settings"]) == old, "the model handed in is not written to"


PAIRS = ("ndvi_paint", "ndvi_trust", "crown_ndvi", "crown_open", "crown_clearing", "crown_clearing_light", "hedge_ndvi",
         "shade_range", "texture_range")


def test_a_pair_setting_must_rise():
    # R-lawns-12: "ndvi_paint": [0.14, 0.10] in a config inverted the gate without a word (the painted share of a
    # real window of Media fell from 0.458 to 0.096), and equal ends divide by nothing
    def config(**settings):
        return lawns.landcover_lawn_config({"lawn_correct": "landcover", "lawn_landcover": settings})

    for key in PAIRS:
        lo, hi = lawns.LANDCOVER[key]
        assert config(**{key: [lo, hi]}) == {key: [lo, hi]}
        for bad in ([hi, lo], [lo, lo], [lo], [lo, hi, hi], lo, "0.1, 0.2", "12", [lo, float("nan")], [None, hi]):
            with pytest.raises(ValueError, match=key):
                config(**{key: bad})
    assert config(crown_clearing_light=None) == {"crown_clearing_light": None}, "the one pair that can be switched off"
    for key in set(PAIRS) - {"crown_clearing_light"}:
        with pytest.raises(ValueError, match=key):
            config(**{key: None})
    assert config(ndvi_patch=None, shade=0.35) == {"ndvi_patch": None, "shade": 0.35}, "the other settings are not pairs"
    # the settings reach the step three ways: the config, overrides, a model handed in. None lets a pair fall
    rgb, classes = _yard()
    with pytest.raises(ValueError, match="ndvi_paint"):
        lawns.lawn_model(rgb, classes, step=1, ndvi_paint=(0.14, 0.10))
    with pytest.raises(ValueError, match="hedge_ndvi"):
        _photo(rgb, classes, _grid(500, 300), hedge_ndvi=(0.5, 0.5))
    model = lawns.lawn_model(rgb, classes, step=1, under_trees=False)
    turned = {**model, "settings": {**model["settings"], "ndvi_trust": [0.19, 0.15]}}
    with pytest.raises(ValueError, match="ndvi_trust"):
        lawns.lawn_photo({"name": "nowhere"}, rgb, _grid(500, 300), classes, valid=np.ones(classes.shape, bool), hints=(),
                         ways=(), model=turned)
    aged = {**model, "settings": {k: v for k, v in model["settings"].items() if k not in PAIRS}}
    lawns.lawn_photo({"name": "nowhere"}, rgb, _grid(500, 300), classes, valid=np.ones(classes.shape, bool), hints=(),
                     ways=(), model=aged)  # a model from before the pairs existed holds none and is fine


def test_a_lattice_smaller_than_a_patch():
    # R-lawns-11: on a lattice of fewer cells than a patch (50 cells of 0.5 m) rasterio's sieve refused the size
    # and nir_gates, and lawn_photo with it, raised
    for shape in ((1, 1), (2, 2), (7, 7)):
        g = lawns.nir_gates(np.full(shape, 0.02, np.float32), np.ones(shape, bool))
        assert not g["bare"].any() and g["qa"]["bare_patches"] == 0, "49 cells at most: no patch the size of a stall"
        assert (g["paint"] == 0.0).all() and (g["trust"] == 0.0).all(), "the cell rule holds all the same"
    exact = lawns.nir_gates(np.full((5, 10), 0.02, np.float32), np.ones((5, 10), bool))
    assert exact["bare"].all() and exact["qa"]["bare_patches"] == 1, "50 cells: one patch"
    labels, count = lawns._patches(np.ones((3, 3), bool), 50)
    assert count == 0 and labels.shape == (3, 3) and not labels.any()
    # lawn_photo on a lattice of 2 x 2 cells in the middle of a car park: its cells are not painted, the rest is
    # painted as without the band
    rgb, classes = _car_park()
    grid = _grid(500, 300)
    e, n = grid.px_to_local(320.0, 60.0)  # in the shaded car park
    origin = (float(e), float(n))
    blind, _ = _photo(rgb, classes, grid)
    out, _ = _photo(rgb, classes, grid, ndvi=np.full((2, 2), PAVED_NDVI, np.float32), lattice_origin=origin)
    own = np.zeros(classes.shape, bool)
    own[60:65, 320:325] = True  # 1 m x 1 m: 4.4 px square
    assert _changed(blind, rgb)[own].mean() > 0.9 and not _changed(out, rgb)[61:64, 321:324].any()
    far = np.ones(classes.shape, bool)
    far[:65 + 90, 320 - 90:325 + 90] = False  # beyond the reach of the shading filter
    assert np.array_equal(out[far], blind[far])
    one, _ = _photo(rgb, classes, grid, ndvi=np.full((1, 1), PAVED_NDVI, np.float32), lattice_origin=origin)
    assert np.array_equal(one[far], blind[far]) and not _changed(one, rgb)[61, 321]


# ------------------------------------------------------------ what the tests let through
# R-lawns-07: one-line mutants of the round's rules that passed every test above. The first is what the build is
# told to call.


def test_lidar_inputs_hands_the_two_layers_over_as_they_are(monkeypatch):
    # Swapped, 99.7 % of Media's canopy cells count as open ground and no cell is 3 m high: groves and woods open
    # and the hedges go
    import inspect

    from pixelmedia import lidar

    ground = np.full((40, 60), 100.0, np.float32)
    ground[:, 30:] += np.linspace(0, 6, 30)[None, :]
    dsm = ground.copy()
    dsm[5:15, 5:15] += 12.0  # a crown
    dsm[20:30, 5:15] += 1.2  # a hedge
    asked = {}

    def layers(cfg, members=("dsm", "ground", "struct", "low"), **kw):
        asked["cfg"], asked["members"] = cfg, tuple(members)
        return {**{name: {"dsm": dsm, "ground": ground}[name] for name in members}, "origin": (-250.5, 480.25), "res": 0.5}

    monkeypatch.setattr(lidar, "load_layers", layers)
    cfg = {"name": "nowhere"}
    got = lawns.lidar_inputs(cfg)
    assert asked["cfg"] is cfg and set(asked["members"]) == {"dsm", "ground"}, "only the two layers it uses: 103 MB each"
    assert set(got) == {"open_ground", "canopy_h", "lattice_origin", "lattice_res"}
    assert set(got) <= set(inspect.signature(lawns.lawn_photo).parameters), "to pass as **lidar_inputs(cfg)"
    assert got["lattice_origin"] == (-250.5, 480.25) and got["lattice_res"] == 0.5
    open_ground, canopy_h = got["open_ground"], got["canopy_h"]
    assert open_ground.dtype == bool and canopy_h.dtype == np.float32 and open_ground.shape == canopy_h.shape == (40, 60)
    assert open_ground[2, 2] and open_ground[25, 10] and not open_ground[10, 10], "a crown is no open ground"
    assert canopy_h[10, 10] == pytest.approx(12.0, abs=0.01) and canopy_h[25, 10] == pytest.approx(1.2, abs=0.01)
    assert canopy_h[2, 2] == 0.0 and (canopy_h >= 3.0).sum() == 100
    want_open, want_h = lawns.lidar_cover(dsm, ground)
    assert np.array_equal(open_ground, want_open) and np.array_equal(canopy_h, want_h)


def test_the_signal_is_the_mean_of_the_cells_that_are_known():
    # beside ground the band does not know (a NaN block, made-up ground, the lattice's rim) the 3 x 3 signal is
    # the mean of the known cells: counted as zeros, the unknown would halve the trust in every lawn beside a house
    lawn = np.ones((30, 40), bool)
    ndvi = np.full((30, 40), 0.17, np.float32)  # a weak lawn: half trusted in full shade (0.15 to 0.19)
    ndvi[10:20, 15:25] = np.nan
    g = lawns.nir_gates(ndvi, lawn)
    beside = np.zeros((30, 40), bool)
    beside[9:21, 14:26] = True
    beside[10:20, 15:25] = False  # the ring of cells round the unknown block
    assert np.allclose(g["signal"][beside], 0.17, atol=1e-6) and np.allclose(g["trust"][beside], g["trust"][2, 2])
    assert g["trust"][2, 2] == pytest.approx(0.5, abs=0.01)
    assert g["signal"][0, 0] == pytest.approx(0.17, abs=1e-6) and g["trust"][0, 0] == pytest.approx(0.5, abs=0.01), "the rim"
    assert np.isnan(g["signal"][15, 20]) and g["trust"][15, 20] == 1.0 and g["paint"][15, 20] == 1.0
    ok = np.ones((30, 40), bool)
    ok[:, 30:] = False  # the band is not to be believed east of here (made-up ground)
    g = lawns.nir_gates(ndvi, lawn, ok=ok)
    assert np.allclose(g["signal"][:8, 29], 0.17, atol=1e-6) and np.allclose(g["trust"][:8, 29], g["trust"][2, 2])


def test_off_the_lattice_the_step_paints_as_without_the_band():
    # a lattice that ends in the middle of the photo: beyond it the band is unknown, not "nothing grows"
    rgb, classes = _car_park()
    grid = _grid(500, 300)
    origin, shape = _lattice(grid)
    ndvi = _cells(_yard_ndvi(classes, car_park=True), grid, origin, shape)
    blind, _ = _photo(rgb, classes, grid)
    whole, _ = _photo(rgb, classes, grid, ndvi=ndvi, lattice_origin=origin)
    e, _ = grid.px_to_local([300.0], [150.0])
    cols = int((float(e[0]) - origin[0]) / 0.5)  # the lattice's columns west of pixel column 300
    half, _ = _photo(rgb, classes, grid, ndvi=ndvi[:, :cols], lattice_origin=origin)
    assert np.array_equal(half[:, 390:], blind[:, 390:]) and _changed(half, rgb)[10:130, 392:398].mean() > 0.9, \
        "off the lattice: the old rule, which paints the shaded car park"
    assert np.array_equal(half[:, :210], whole[:, :210]), "on it: the band's picture"
    assert not _changed(half, rgb)[10:130, 262:290].any(), "the car park on the lattice stays grey"


def _pixels_no_cell_reads(grid, origin, shape):
    """The photo's pixels that lie under no lattice cell's center (four in
    five): a mask on them is seen by no cell."""
    index = np.arange(grid.height * grid.width, dtype=np.int64).reshape(grid.shape)
    read, = lawns._on_lattice(grid, origin, shape, 0.5, index)
    seen = np.zeros(grid.shape, bool)
    seen.flat[read.ravel()] = True
    return ~seen


def test_made_up_ground_is_unknown_pixel_by_pixel():
    # The fill mask is on the photo's pixels and a cell reads one pixel of it: a pixel of made-up ground in a cell
    # whose own pixel is real ground must still not be judged by the band, which shows a roof there
    rgb, classes = _yard()
    grid = _grid(500, 300)
    origin, shape = _lattice(grid)
    truth = _yard_ndvi(classes)
    strip = (slice(170, 300), slice(352, 396))
    truth[strip] = 0.03  # the band shows a roof's picture on this lawn
    ndvi = _cells(truth, grid, origin, shape)
    unread = _pixels_no_cell_reads(grid, origin, shape)
    assert 0.7 < unread.mean() < 0.9
    filled = np.zeros(classes.shape, bool)
    filled[strip] = unread[strip]  # made-up ground that no cell's center lies on
    made_up_cells, = lawns._on_lattice(grid, origin, shape, 0.5, filled)
    assert not made_up_cells.any(), "the lattice does not see it"
    out, _ = _photo(rgb, classes, grid, ndvi=ndvi, lattice_origin=origin, filled=filled, fill_texture=False)
    inner = np.zeros(classes.shape, bool)
    inner[180:290, 360:388] = True
    assert _changed(out, rgb)[inner & filled].mean() > 0.95, "made-up pixels: painted on the land cover's word"
    assert _changed(out, rgb)[inner & ~filled].mean() < 0.05, "real ground beside them: no signal, a bare patch"


def test_no_crown_or_hedge_is_read_off_the_band_on_made_up_ground(monkeypatch):
    # where the band is unknown its other two readings stand aside as well: the lawn under a bare crown and the
    # evergreen's picture are the band's word, and on made-up ground the band shows the roof that leaned there
    rgb, classes, grid, origin, ndvi, open_ground = _grove_inputs(monkeypatch)
    rows, cols = GROVE_BOXES[SPRUCE]
    dark = np.array([33.0, 40.0, 30.0]) * np.exp(np.random.default_rng(11).normal(0, 0.12, (90, 90)))[..., None]
    rgb[rows, cols] = np.clip(dark, 0, 255)
    canopy_h = np.zeros(ndvi.shape, np.float32)
    canopy_h[_cell_box(grid, origin, rows, cols)] = 11.0
    kw = dict(ndvi=ndvi, open_ground=open_ground, canopy_h=canopy_h, lattice_origin=origin)
    free, _ = _grove_photo(rgb, classes, grid, **kw)
    crown, spruce = np.zeros(classes.shape, bool), np.zeros(classes.shape, bool)
    crown[_inner(CROWN)], spruce[_inner(SPRUCE)] = True, True
    assert _changed(free, rgb)[crown].mean() > 0.97 and _changed(free, rgb)[spruce].mean() > 0.97
    unread = _pixels_no_cell_reads(grid, origin, ndvi.shape)
    filled = np.zeros(classes.shape, bool)
    for box in (GROVE_BOXES[CROWN], GROVE_BOXES[SPRUCE]):
        filled[box] = unread[box]
    out, _ = _grove_photo(rgb, classes, grid, filled=filled, fill_texture=False, **kw)
    assert not _changed(out, rgb)[spruce & filled].any(), "no hedge green on made-up ground"
    assert _changed(out, rgb)[spruce & ~filled].mean() > 0.5, "...but on the real ground between"

    def share(part):  # how much of the full paint a part of the picture got
        full = free[part].astype(float) - rgb[part].astype(float)
        return float(((out[part].astype(float) - rgb[part].astype(float)) * full).sum() / (full * full).sum())

    # under the crown the made-up pixels get what the mask's feather (3 px) hands them from the real fifth between
    # them, no more: a fifth of the paint, where the band's word would have painted them whole
    assert share(crown & filled) < 0.4 and share(crown & ~filled) < 0.4


def test_ndvi_ok_and_the_fill_each_make_the_band_unknown():
    # both given: the band is known where it is ok and the ground is not made up, not where either holds
    rgb, classes = _yard()
    grid = _grid(500, 300)
    origin, shape = _lattice(grid)
    truth = _yard_ndvi(classes)
    doubted, made_up = (slice(170, 300), slice(352, 396)), (slice(170, 300), slice(156, 196))
    truth[doubted], truth[made_up] = 0.03, 0.03  # two strips of lawn on which the band shows something else
    ndvi = _cells(truth, grid, origin, shape)
    ok = np.ones(shape, bool)
    ok[_cell_box(grid, origin, *doubted)] = False
    filled = np.zeros(classes.shape, bool)
    filled[made_up] = True
    out, qa = _photo(rgb, classes, grid, ndvi=ndvi, ndvi_ok=ok, filled=filled, lattice_origin=origin, fill_texture=False)
    assert _changed(out, rgb)[180:290, 360:388].mean() > 0.95, "ndvi_ok False: the old rule, the lawn is painted"
    assert _changed(out, rgb)[180:290, 164:190].mean() > 0.95, "made-up ground: the old rule too"
    believed, qa0 = _photo(rgb, classes, grid, ndvi=ndvi, filled=filled, lattice_origin=origin, fill_texture=False)
    assert _changed(believed, rgb)[180:290, 360:388].mean() < 0.05, "this is what ndvi_ok is for"
    # the doubted strip (30 m x 10 m) is no bare patch, and its cells are not among the known ones
    assert qa["lawn_ndvi"]["bare_m2"] < qa0["lawn_ndvi"]["bare_m2"] - 200
    assert qa["lawn_ndvi"]["cells"] < qa0["lawn_ndvi"]["cells"] - 1000


def test_a_patch_is_grown_from_the_signal_around_not_from_single_cells():
    # a gravel yard's cells scatter around nothing: one in nine reads over the trust level on its own. The patch
    # is what the 3 x 3 signal joins, so those cells belong to it and are not left as green specks on the gravel
    lawn = np.ones((60, 80), bool)
    ndvi = np.full((60, 80), 0.32, np.float32)
    yard = (slice(15, 45), slice(20, 60))  # 15 m x 20 m
    rows, cols = np.mgrid[0:30, 0:40]
    ndvi[yard] = np.where((rows % 3 == 1) & (cols % 3 == 1), 0.21, 0.04)  # every 3 x 3 cells: (0.21 + 8 x 0.04) / 9 = 0.06
    g = lawns.nir_gates(ndvi, lawn)
    inner = (slice(17, 43), slice(22, 58))
    assert (ndvi[inner] > 0.15).sum() > 50, "cells that read as a lawn on their own"
    assert g["bare"][inner].all() and (g["paint"][inner] == 0.0).all() and g["qa"]["bare_patches"] == 1


def test_the_defaults_that_no_case_pinned(monkeypatch):
    # ndvi_patch 0.08: a patch whose median is 0.105 is worn turf, not pavement (it would be at 0.12)
    lawn = np.ones((40, 60), bool)
    ndvi = np.full((40, 60), 0.32, np.float32)
    ndvi[10:30, 10:40] = 0.105
    g = lawns.nir_gates(ndvi, lawn)
    assert not g["bare"].any() and g["paint"][20, 25] == pytest.approx(0.125, abs=0.01)
    assert lawns.nir_gates(ndvi, lawn, {**lawns.LANDCOVER, "ndvi_patch": 0.12})["bare"][12:28, 12:38].all()
    ndvi[10:30, 10:40] = 0.07
    assert lawns.nir_gates(ndvi, lawn)["bare"][12:28, 12:38].all()
    # crown_woods_m 33: a grove 30 m wide is a yard's (two mature crowns side by side), not real woods (it would
    # be at 25): its lawn under bare crowns is painted
    rgb, classes, grid, origin, ndvi, open_ground = _grove_inputs(monkeypatch)
    grove = (slice(20, 151), slice(20, 151))  # 131 px: 30.0 m
    rng = np.random.default_rng(31)
    classes[grove] = lc.TREE_CANOPY
    streaks = 1.0 - 0.35 * (rng.random((131, 131)) < 0.25)
    rgb[grove] = np.clip(np.rint(YARD_GRASS * np.exp(rng.normal(0, 0.05, (131, 131)))[..., None] * streaks[..., None]), 0, 255)
    cells = _cell_box(grid, origin, *grove)
    ndvi[cells] = LAWN_NDVI
    open_ground[cells] = rng.random(open_ground[cells].shape) < 0.40
    inner = (slice(45, 126), slice(45, 126))
    out, _ = _grove_photo(rgb, classes, grid, ndvi=ndvi, open_ground=open_ground, lattice_origin=origin)
    assert _changed(out, rgb)[inner].mean() > 0.97
    woods, _ = _grove_photo(rgb, classes, grid, ndvi=ndvi, open_ground=open_ground, lattice_origin=origin, crown_woods_m=25.0)
    assert _changed(woods, rgb)[inner].mean() < 0.05, "at 25 m the same grove is real woods, and no clearing"
    defaults = lawns.LANDCOVER
    assert (defaults["crown_woods_m"], defaults["ndvi_patch"], defaults["crown_clearing_m"]) == (33.0, 0.08, 8.0)


def test_a_one_meter_lattice_is_located_by_its_cell_size():
    # lattice_res is the cell size of every raster handed in: a band averaged to 1 m paints as the 0.5 m band does
    from pixelmedia.photogrid import mosaic_to_lidar

    rgb, classes = _car_park()
    grid = _grid(500, 300)
    origin, shape = _lattice(grid, res=1.0)
    ndvi = mosaic_to_lidar(_yard_ndvi(classes, car_park=True), grid, origin, shape, method="bilinear", res=1.0)
    out, qa = _photo(rgb, classes, grid, ndvi=ndvi, lattice_origin=origin, lattice_res=1.0)
    shaded_lot, shaded_lawn = (slice(10, 130), slice(262, 392)), (slice(10, 130), slice(160, 195))
    assert _changed(out, rgb)[shaded_lot].mean() < 0.01 and _changed(out, rgb)[shaded_lawn].mean() > 0.99
    assert qa["lawn_ndvi"]["bare_m2"] == pytest.approx(69 * 34, rel=0.15), "the car park in square meters, not in cells"
    fine_origin, fine_shape = _lattice(grid)
    fine, _ = _photo(rgb, classes, grid, ndvi=_cells(_yard_ndvi(classes, car_park=True), grid, fine_origin, fine_shape),
                     lattice_origin=fine_origin)
    assert (_changed(out, rgb) != _changed(fine, rgb)).mean() < 0.02


def test_hedge_green_follows_the_photos_exposure(monkeypatch):
    # hedge_green is the color where sunlit road pavement is at pavement_reference, like the lawn's green: on a
    # darker photo it is darker by as much
    rgb, classes, grid, origin, ndvi, open_ground = _grove_inputs(monkeypatch)
    rows, cols = GROVE_BOXES[SPRUCE]
    dark = np.array([33.0, 40.0, 30.0]) * np.exp(np.random.default_rng(11).normal(0, 0.12, (90, 90)))[..., None]
    rgb[rows, cols] = np.clip(dark, 0, 255)
    canopy_h = np.zeros(ndvi.shape, np.float32)
    canopy_h[_cell_box(grid, origin, rows, cols)] = 11.0
    dim = np.clip(np.rint(rgb.astype(float) * 0.7), 0, 255).astype(np.uint8)  # the same yard, exposed at 0.7
    inner = _inner(SPRUCE)
    medians = []
    for photo in (rgb, dim):
        out, qa = _grove_photo(photo, classes, grid, ndvi=ndvi, open_ground=open_ground, canopy_h=canopy_h, lattice_origin=origin)
        assert _changed(out, photo)[inner].mean() > 0.97
        scale = qa["lawn_model"]["pavement_level"] / lawns.LANDCOVER["pavement_reference"]
        median = np.median(out[inner].reshape(-1, 3).astype(float), axis=0)
        assert np.abs(median - np.asarray(lawns.LANDCOVER["hedge_green"]) * scale).max() < 4.0, (median, scale)
        medians.append(_luma(median))
    assert medians[1] == pytest.approx(0.7 * medians[0], rel=0.06)


def test_a_band_unknown_everywhere_is_the_step_without_it_to_a_level(monkeypatch):
    # R-lawns-09: with a lattice raster given the pixels are located on a mesh, without one exactly, and under the
    # land cover's canopy the woods weight is read at that position: the two pictures agree to within one level
    # at a rare pixel there (5 of 2.25 million on a window of Media) and to the bit everywhere else
    rgb, classes, grid, origin, ndvi, open_ground = _grove_inputs(monkeypatch)
    blind, _ = _grove_photo(rgb, classes, grid)
    nothing, _ = _grove_photo(rgb, classes, grid, ndvi=np.full(ndvi.shape, np.nan, np.float32), open_ground=open_ground,
                              canopy_h=np.full(ndvi.shape, 9.0, np.float32), lattice_origin=origin)
    assert _same_picture(nothing, blind)
    far = np.ones(classes.shape, bool)  # further from any canopy than the mask's feather and the shading filter reach
    for name in (CROWN, SPRUCE, WOODS):
        rows, cols = GROVE_BOXES[name]
        far[max(rows.start - 48, 0):rows.stop + 48, max(cols.start - 48, 0):cols.stop + 48] = False
    far[:, 352:] = False  # the lawn, not the street
    assert far.sum() > 2000 and _changed(blind, rgb)[far].mean() > 0.99 and np.array_equal(nothing[far], blind[far])
    # half the lattice: the half of the photo off it is the picture without the band
    e, _ = grid.px_to_local([190.0], [100.0])
    cols = int((float(e[0]) - origin[0]) / 0.5)
    half, _ = _grove_photo(rgb, classes, grid, ndvi=ndvi[:, :cols], open_ground=open_ground[:, :cols], lattice_origin=origin)
    assert _same_picture(half[:, 290:], blind[:, 290:])
