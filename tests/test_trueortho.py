"""pixelmedia.trueortho: put every roof's picture on its roof.

Everything but the last test runs on synthetic rasters. The photo of a
synthetic town is made by the same geometry the module undoes: a surface
point h meters up is shown h * (ke, kn) away, a higher point hides a lower
one, and a building's wall is shown between its foot and its roof."""

import math

import numpy as np
import pytest

from pixelmedia import trueortho
from pixelmedia.photogrid import MosaicGrid, lidar_to_mosaic, sample
from pixelmedia.projection import local_frame
from pixelmedia.trueortho import LeanModel

Z = 19
CFG = {"name": "t_ortho", "bbox_wgs84": [-75.399685, 39.911963, -75.378087, 39.929568],
       "projection_origin": [-75.3889, 39.9208], "imagery_zoom": Z}
FRAME = local_frame(CFG)
RES = 0.5
# The global pixel of the projection origin (local 0, 0) at zoom 19
X_ORIGIN, Y_ORIGIN = 39001845, 50850558
WALL = (200, 0, 200)
GROUND = (60, 120, 70)


def town(width, height, west_m=0.0, north_m=0.0):
    """(grid, origin, shape): a mosaic grid whose top-left corner lies about
    (west_m, north_m) from the projection origin, and a 0.5 m lattice that
    covers it with a margin, off the pixel lattice."""
    grid = MosaicGrid(Z, X_ORIGIN + int(round(west_m / 0.2293)), Y_ORIGIN - int(round(north_m / 0.2284)), width, height,
                      FRAME, tiles_dir=None)
    e0, n0, e1, n1 = grid.bounds_local()
    origin = (math.floor(e0) - 6.13, math.ceil(n1) + 6.21)
    shape = (int((origin[1] - n0 + 6) / RES), int((e1 + 6 - origin[0]) / RES))
    return grid, origin, shape


def block(raster, origin, e, n, w, d, value):
    """Set the cells whose centers lie in the w x d meter rectangle with south-west corner (e, n)."""
    c0, c1 = math.ceil((e - origin[0]) / RES - 0.5), math.ceil((e + w - origin[0]) / RES - 0.5)
    r0, r1 = math.ceil((origin[1] - (n + d)) / RES - 0.5), math.ceil((origin[1] - n) / RES - 0.5)
    raster[r0:r1, c0:c1] = value


def flat_ground(grid, colour=GROUND):
    out = np.empty((grid.height, grid.width, 3), np.uint8)
    out[:] = colour
    return out


def leaning_photo(grid, height, origin, model, ground, colours):
    """What a camera with the model's lean shows of flat-roofed boxes: the
    ground, then for each roof piece (lowest first) its wall (WALL) from
    its foot to its top and its roof (colours[i], by piece in scan order)
    h * (ke, kn) away. A roof is one pixel wider than its cells all round,
    as real roofs are (the cell a roof's edge runs through has a ground
    return and is no roof cell)."""
    labels, count = trueortho._label(height > 0)
    lab = lidar_to_mosaic(labels, origin, grid)
    hp = lidar_to_mosaic(height, origin, grid)
    strips = lidar_to_mosaic(trueortho.strip_raster(model, height, origin), origin, grid)
    e, n = grid.centers_local()
    px_e, px_n = grid.pixel_size_m
    yy, xx = np.mgrid[0:grid.height, 0:grid.width]
    photo = ground.copy()
    pieces = []
    for i in range(1, count + 1):
        m = lab == i
        if m.any():
            pieces.append((float(hp[m].max()), i, trueortho._dilate(m, 1)))
    for h, i, m in sorted(pieces, key=lambda t: t[:2]):
        ke, kn = model.lean(float(e[m].mean()), float(n[m].mean()), int(np.bincount(strips[m]).argmax()))
        dx, dy = h * float(ke) / px_e, -h * float(kn) / px_n
        steps = int(math.ceil(max(abs(dx), abs(dy)))) + 1
        seen = np.zeros(m.shape, bool)
        for t in np.linspace(0.0, 1.0, steps + 1):
            seen |= sample(m, xx + 0.5 - t * dx, yy + 0.5 - t * dy)
        photo[seen] = WALL
        photo[sample(m, xx + 0.5 - dx, yy + 0.5 - dy)] = colours[(i - 1) % len(colours)]
    return photo


def one_strip(ke, kn=0.0):
    return LeanModel([{"a": ke, "b": 0.0, "kn": kn}])


# ------------------------------------------------------------------ the photo surface


def lidar_scene():
    """dsm, ground, low on a 120 x 100 cell lattice: a 6 m house with a chimney and a courtyard, a house under a
    bare crown, a tree, a shed-sized speck, and a second house."""
    rng = np.random.default_rng(3)
    shape = (100, 120)
    ground = np.full(shape, 50.0, np.float32) + rng.normal(0, 0.02, shape).astype(np.float32)
    dsm = ground.copy()
    low = np.full(shape, np.nan, np.float32)

    def roof(r0, r1, c0, c1, h):
        dsm[r0:r1, c0:c1] = 50.0 + h
        low[r0:r1, c0:c1] = 50.0 + h
        ground[r0:r1, c0:c1] = np.nan

    roof(10, 40, 10, 50, 6.0)  # the house: 15 x 20 m
    dsm[20:22, 20:22] = 58.5  # a chimney: 1 m2, 2.5 m above the roof
    dsm[14, 30] = 60.0  # an aerial
    dsm[25:33, 34:42] = 50.0  # a courtyard, open to the ground: 16 m2
    low[25:33, 34:42] = np.nan
    ground[25:33, 34:42] = 50.0
    roof(60, 80, 10, 40, 5.0)  # a house under a bare crown: the highest return is a twig on a third of its cells
    twigs = rng.random((20, 30)) < 0.35
    dsm[60:80, 10:40][twigs] = 50.0 + rng.uniform(9, 15, int(twigs.sum()))
    crown = rng.random((25, 25)) < 0.6  # a tree over open ground: twigs, with ground returns under them
    dsm[55:80, 70:95][crown] = 50.0 + rng.uniform(4, 14, int(crown.sum()))
    low[55:80, 70:95][crown] = 50.0 + rng.uniform(2, 6, int(crown.sum()))
    roof(90, 94, 100, 104, 3.0)  # a speck: 2 x 2 m
    roof(10, 30, 80, 110, 7.0)  # the second house
    return dsm, ground, low


def test_photo_surface_roofs_trees_holes_and_specks():
    dsm, ground, low = lidar_scene()
    h = trueortho.photo_surface(dsm, ground, low)
    assert h.dtype == np.float32 and h.shape == dsm.shape and np.isfinite(h).all()
    # the house is a roof at its height; the chimney and the aerial are roof at the roof's height, not steps
    assert np.allclose(h[12:38, 12:32], 6.0, atol=0.1)
    assert np.allclose(h[20:22, 20:22], 6.0, atol=0.1) and abs(h[14, 30] - 6.0) < 0.1
    # the courtyard has ground returns and nothing above them: it stays ground
    assert (h[26:32, 35:41] == 0).all()
    # the house under the crown takes the lowest return, on every cell
    assert np.allclose(h[61:79, 11:39], 5.0, atol=0.1)
    # the tree is ground, and so is everything else
    assert (h[55:80, 70:95] == 0).all()
    assert (h[90:94, 100:104] == 0).all()  # 4 m2: under ROOF_MIN_PIECE_M2
    assert (h[45:55, :] == 0).all()
    assert np.allclose(h[12:28, 82:108], 7.0, atol=0.1)


def test_photo_surface_without_low_misses_the_roof_under_the_crown():
    dsm, ground, low = lidar_scene()
    h = trueortho.photo_surface(dsm, ground)
    assert np.allclose(h[12:38, 12:32], 6.0, atol=0.1)
    under = h[61:79, 11:39]
    assert (under == 0).mean() > 0.2  # the twig cells are no roof without the lowest return


def test_photo_surface_confirm_drops_what_nothing_else_knows():
    dsm, ground, low = lidar_scene()
    confirm = np.zeros(dsm.shape, bool)
    confirm[8:42, 8:52] = True  # the first house only
    confirm[60:80, 10:18] = True  # a quarter of the house under the crown: under ROOF_MIN_CONFIRMED
    h = trueortho.photo_surface(dsm, ground, low, confirm=confirm)
    assert np.allclose(h[12:38, 12:32], 6.0, atol=0.1)
    assert (h[60:80, 10:40] == 0).all() and (h[10:30, 80:110] == 0).all()
    with pytest.raises(ValueError):
        trueortho.photo_surface(dsm, ground, low, confirm=confirm[:-1])
    # a large hole is not filled, a small one is, unless max_hole_m2 says otherwise
    ground2 = ground.copy()
    ground2[25:33, 34:42] = np.nan  # the courtyard without ground returns: a 16 m2 hole of unknown kind
    dsm2 = dsm.copy()
    dsm2[25:33, 34:42] = 51.0
    assert (trueortho.photo_surface(dsm2, ground2, low)[27:31, 36:40] == 0).all()
    assert np.allclose(trueortho.photo_surface(dsm2, ground2, low, max_hole_m2=20.0)[27:31, 36:40], 6.0, atol=0.1)


def test_clean_surface_makes_any_roof_raster_fit():
    h = np.zeros((60, 80), np.float32)
    h[10:40, 10:50] = 6.0  # a house ...
    h[20:22, 20:22] = np.nan  # ... with a hole (a chimney nobody measured)
    h[14, 30] = 11.0  # ... and a spike
    h[26:30, 36:40] = 0.0  # ... and a small yard, open to the ground
    h[50:53, 60:63] = 4.0  # a speck of 2.25 m2
    h[5:25, 60:75] = 9.0  # something nothing else knows of
    confirm = np.zeros(h.shape, bool)
    confirm[8:42, 8:52] = True
    yard = np.zeros(h.shape, bool)
    yard[26:30, 36:40] = True
    out = trueortho.clean_surface(h, confirm=confirm, open_ground=yard)
    assert out.dtype == np.float32 and np.isfinite(out).all()
    assert np.allclose(out[10:40, 10:36], 6.0) and out[21, 21] == 6.0 and out[14, 30] == 6.0
    assert (out[26:30, 36:40] == 0).all() and (out[50:53, 60:63] == 0).all() and (out[5:25, 60:75] == 0).all()
    plain = trueortho.clean_surface(h)
    assert np.allclose(plain[5:25, 60:75], 9.0) and (plain[26:30, 36:40] == 6.0).all()  # unconfirmed stays; the yard is a hole
    assert (trueortho.clean_surface(np.zeros((5, 5))) == 0).all()
    with pytest.raises(ValueError):
        trueortho.clean_surface(h, confirm=confirm[:, :-1])


def rect(e0, n0, e1, n1, hole=None):
    from shapely.geometry import box

    plan = box(e0, n0, e1, n1)
    return plan.difference(box(*hole)) if hole else plan


def test_plan_surface_gives_every_cell_of_a_plan_a_height():
    origin = (100.0, 200.0)
    h = np.zeros((120, 160), np.float32)
    seen = np.full(h.shape, np.nan, np.float32)

    def cells(e0, n0, e1, n1):
        """The cells whose centers lie in the rectangle, as slices."""
        return (slice(math.ceil((origin[1] - n1) / RES - 0.5), math.ceil((origin[1] - n0) / RES - 0.5)),
                slice(math.ceil((e0 - origin[0]) / RES - 0.5), math.ceil((e1 - origin[0]) / RES - 0.5)))

    # A: a 20 x 12 m plan; the smooth roof (7 m) stops a cell short of the outline, and its east third is rough:
    #    the LiDAR saw something solid on half of those cells (at 7.2 m, one spike at 15), nothing on the others
    a = rect(105, 180, 125, 192)
    h[cells(105.5, 180.5, 118, 191.5)] = 7.0
    rough = cells(118, 180, 125, 192)
    part = np.zeros(h.shape, bool)
    part[rough] = True
    part &= (np.add.outer(np.arange(h.shape[0]), np.arange(h.shape[1])) % 2 == 0)
    seen[part] = 7.2
    seen[cells(121, 185, 121.5, 185.5)] = 15.0
    # B: an 8 m house (smooth) with a low wing of 3 m that the LiDAR saw but found rough, adjoining A's east wall
    b = rect(125, 180, 141, 192)
    h[cells(125, 180, 133, 192)] = 8.0
    seen[cells(133, 180, 141, 192)] = 3.0
    # C: a building newer than the photo: left as it is
    c = rect(150, 180, 160, 192)
    h[cells(150, 180, 155, 192)] = 6.0
    # D: a plan the LiDAR has nothing for (a dark roof): the fallback, or the ground
    d = rect(105, 150, 115, 160)
    # E: a plan with a courtyard: the hole in the plan stays ground
    e = rect(125, 145, 145, 165, hole=(131, 151, 139, 159))
    h[cells(126, 146, 131, 164)] = 9.0
    plans, new = [a, b, c, d, e], [False, False, True, False, False]
    info = {}
    out = trueortho.plan_surface(h, origin, plans, seen=seen, skip=new, fallback_m=[None, None, None, 5.5, None],
                                 info=info)
    assert out.dtype == np.float32 and out.shape == h.shape and np.isfinite(out).all()
    assert np.array_equal(out[h > 0], h[h > 0])  # the roof surface where the mask has it
    # A: every cell of the plan has a height, the roof's; the spike is no step
    assert (out[cells(105, 180, 125, 192)] > 0).all()
    assert np.abs(out[cells(105, 180, 125, 192)] - 7.0).max() <= 0.21
    # B: the wing keeps the height the LiDAR saw, not the house's; and A's rim did not take B's height
    assert np.abs(out[cells(134, 181, 140, 191)] - 3.0).max() <= 0.01
    assert out[cells(124.5, 181, 125, 191)].max() <= 7.21 and out[cells(125, 181, 125.5, 191)].min() == 8.0
    # C is new: nothing added; D takes its fallback; without one it stays ground
    assert np.array_equal(out[cells(150, 180, 160, 192)], h[cells(150, 180, 160, 192)])
    assert (out[cells(105, 150, 115, 160)] == 5.5).all()
    plain = trueortho.plan_surface(h, origin, plans, seen=seen, skip=new)
    assert (plain[cells(105, 150, 115, 160)] == 0).all()
    # E: the plan's cells east of the smooth roof take its height, the courtyard stays ground
    assert (out[cells(131.5, 151.5, 138.5, 158.5)] == 0).all()
    assert (out[cells(125, 145, 131, 165)] == 9.0).all() and (out[cells(139, 145, 145, 165)] == 9.0).all()
    # nothing outside the plans changes
    inside = np.zeros(h.shape, bool)
    for box_ in ((105, 180, 141, 192), (150, 180, 160, 192), (105, 150, 115, 160), (125, 145, 145, 165)):
        inside[cells(*box_)] = True
    assert np.array_equal(out[~inside], h[~inside])
    assert info["plan_cells"] == int(inside.sum()) - 16 * 16 - 20 * 24  # less the courtyard and C
    assert info["seen_cells"] > 0 and info["neighbour_cells"] > 0 and info["fallback_cells"] == 20 * 20
    assert info["left_cells"] == 0 and trueortho.plan_surface(h, origin, []).tolist() == h.tolist()
    # without `seen` the wing and the rough third take the roof beside them
    blind = trueortho.plan_surface(h, origin, plans, skip=new)
    assert np.abs(blind[cells(134, 181, 140, 191)] - 8.0).max() <= 0.01
    with pytest.raises(ValueError):
        trueortho.plan_surface(h, origin, plans, skip=[False])
    with pytest.raises(ValueError):
        trueortho.plan_surface(h, origin, plans, seen=seen[:-1])


def plan_lattice():
    """(origin, cells): a 120 x 160 cell lattice for plan_surface's tests, and the cells whose centers lie in
    a rectangle of local meters, as slices."""
    origin = (100.0, 200.0)

    def cells(e0, n0, e1, n1):
        return (slice(math.ceil((origin[1] - n1) / RES - 0.5), math.ceil((origin[1] - n0) / RES - 0.5)),
                slice(math.ceil((e0 - origin[0]) / RES - 0.5), math.ceil((e1 - origin[0]) / RES - 0.5)))

    return origin, cells


def test_plan_surface_does_not_take_a_branch_for_the_roof():
    """R-trueortho-02: under branches the lowest thing the LiDAR saw is a branch, not the roof. A plan cell
    must not take it: a column of 16 m on a house of 9 m hides the roof behind it, which then comes out in
    streaks."""
    origin, cells = plan_lattice()
    h = np.zeros((120, 160), np.float32)
    seen = np.full(h.shape, np.nan, np.float32)
    # D: a dark roof of 20 x 12 m that returned no pulse, but for 2 m2 of a branch 16 m up at one corner: 16 of
    #    its 960 cells have a value. The plan's fallback (its eave, 7 m) says more about the roof than they do
    d = rect(105, 150, 125, 162)
    seen[cells(105, 160, 107, 162)] = 16.0
    info = {}
    out = trueortho.plan_surface(h, origin, [d], seen=seen, fallback_m=[7.0], info=info)
    inside = out[cells(105, 150, 125, 162)]
    assert (inside > 15).mean() == 0.0  # it was 1.0: the whole plan at the branch's height
    assert (inside == 7.0).all() and info["fallback_cells"] == 960 and info["seen_cells"] == 0
    assert info["sparse_plans"] == 1 and info["left_cells"] == 0
    # ... but a tenth of the cells and more is a roof: the values spread, as before
    seen[cells(105, 158, 125, 162)] = 6.0
    seen[cells(105, 160, 107, 162)] = 6.5
    info = {}
    out = trueortho.plan_surface(h, origin, [d], seen=seen, fallback_m=[7.0], info=info)
    inside = out[cells(105, 150, 125, 162)]
    assert info["sparse_plans"] == 0 and info["seen_cells"] == 40 * 8 and info["fallback_cells"] == 0
    assert inside.min() == 6.0 and inside.max() <= 6.5 and (inside == 6.0).mean() > 0.95
    # without a fallback the few cells are all there is to go by
    seen[:] = np.nan
    seen[cells(105, 160, 107, 162)] = 16.0
    assert (trueortho.plan_surface(h, origin, [d], seen=seen)[cells(105, 150, 125, 162)] == 16.0).all()

    # A: a house of 20 x 12 m, 7 m at its eaves and 9.4 m at its top. The roof rule has its west 13 m; over the
    #    east 7 m hang branches: the lowest return there is 16 m up on 60 % of the cells, the rest has nothing
    a = rect(105, 180, 125, 192)
    h[cells(105.5, 180.5, 118, 191.5)] = 7.0
    east = np.zeros(h.shape, bool)
    east[cells(118, 180, 125, 192)] = True
    branches = east & (np.add.outer(np.arange(h.shape[0]), 2 * np.arange(h.shape[1])) % 5 < 3)
    seen[:] = np.nan
    seen[branches] = 16.0
    # B: a church whose steeple the roof rule does not take (rough): the LiDAR saw it at 23 m, amid a nave of
    #    11 m. The building's top is 31 m: the steeple is the building, and keeps its height
    b = rect(130, 170, 150, 192)
    h[cells(130.5, 170.5, 149.5, 191.5)] = 11.0
    steeple = cells(137, 180, 143, 186)
    h[steeple] = 0.0
    seen[steeple] = 23.0
    plans = [a, b, d]
    tops = [9.4, 31.2, None]
    info = {}
    out = trueortho.plan_surface(h, origin, plans, seen=seen, fallback_m=[7.0, 11.0, 7.0], top_m=tops, info=info)
    assert np.array_equal(out[h > 0], h[h > 0])
    assert (out[cells(118, 180, 125, 192)] == 7.0).all()  # the roof beside them; no cell at 16 m
    assert info["over_top_cells"] == int(branches.sum()) > 150 and info["seen_cells"] == 144
    assert (out[cells(137.5, 180.5, 142.5, 185.5)] == 23.0).all()  # the steeple stands
    assert (out[steeple] == 23.0).sum() >= 140  # (its four corner cells take the median of the roof around them)
    # the ceiling is the building's top and a meter: a value just under it is taken, just over it is not
    for value, taken in ((10.3, True), (10.5, False)):
        seen[branches] = value
        got = trueortho.plan_surface(h, origin, plans, seen=seen, fallback_m=[7.0, 11.0, 7.0], top_m=tops)
        assert (got[cells(118, 180, 125, 192)].max() > 10.0) == taken
    # without the tops nothing says that 16 m is not the house: as it was (the caller hands them over)
    seen[branches] = 16.0
    blind = trueortho.plan_surface(h, origin, plans, seen=seen, fallback_m=[7.0, 11.0, 7.0])
    assert (blind[cells(118, 180, 125, 192)] >= 15.0).mean() > 0.8
    assert (trueortho.plan_surface(h, origin, plans, seen=seen, top_m=[np.nan, None, 0.0])[cells(118, 180, 125, 192)]
            >= 15.0).mean() > 0.8  # a top that is no number is no ceiling
    with pytest.raises(ValueError):
        trueortho.plan_surface(h, origin, plans, seen=seen, top_m=[9.4])


def test_plan_surface_reads_what_was_seen_in_the_cell_itself():
    """R-trueortho-06: `seen` is read at the plan cell, not a cell beside it; and a roof that lies outside every
    plan gives nothing to the plan beside it."""
    origin, cells = plan_lattice()
    h = np.zeros((120, 160), np.float32)
    # a plan the roof rule has nothing for; the LiDAR saw a surface that rises 0.04 m a cell eastward and
    # 0.1 m a cell southward: every cell has a value of its own
    plan = rect(105, 180, 125, 192)
    rows, cols = np.mgrid[0:120, 0:160]
    ramp = (3.0 + 0.04 * cols + 0.1 * rows).astype(np.float32)
    box_ = cells(105, 180, 125, 192)
    seen = np.full(h.shape, np.nan, np.float32)
    seen[box_] = ramp[box_]
    out = trueortho.plan_surface(h, origin, [plan], seen=seen)
    # inside the plan a cell's 3 x 3 median is the cell's own value (on its rim the neighbourhood is cut)
    inner = (slice(box_[0].start + 1, box_[0].stop - 1), slice(box_[1].start + 1, box_[1].stop - 1))
    assert np.allclose(out[inner], ramp[inner], atol=1e-4)
    assert (out[box_] > 0).all() and np.abs(out[box_] - ramp[box_]).max() < 0.08
    # a roof right beside the plan, outside every plan (a neighbour without a footprint): the plan's cells
    # along it do not take its height, with or without a fallback
    h[cells(125, 180, 131, 192)] = 12.0
    alone = trueortho.plan_surface(h, origin, [plan])
    assert (alone[box_] == 0).all() and np.array_equal(alone, h)
    assert (trueortho.plan_surface(h, origin, [plan], fallback_m=[5.5])[box_] == 5.5).all()
    assert np.abs(trueortho.plan_surface(h, origin, [plan], seen=seen)[inner] - ramp[inner]).max() < 1e-4


def test_a_roof_the_surface_knows_in_part_is_moved_whole_with_plan_surface():
    """S-07: the smooth part of a roof hid the rest of its own plan, which was then filled as ground."""
    grid, origin, shape = town(700, 600)
    truth = np.zeros(shape, np.float32)
    block(truth, origin, 60, -70, 20, 16, 8.0)  # the roof as it stands: 20 x 16 m, 8 m up
    plan = rect(60, -70, 80, -54)
    height = truth.copy()  # the surface as the LiDAR's roof rule has it: the west 12 m only; the rest is rough
    east = np.zeros(shape, bool)
    block(east, origin, 72, -70, 8, 16, True)
    height[east] = 0
    model = one_strip(0.3)
    # the roof's colour changes evenly across it (8 levels a meter, red eastward and blue northward): a
    # picture 2.4 m out of place is 19 levels off. The photo shows it 2.4 m east, and the east wall under it
    e, n = grid.centers_local()
    paint = np.stack([40 + 8 * (e - 60), np.full(e.shape, 90.0), 40 + 8 * (n + 70)], axis=-1)
    paint = np.clip(np.rint(paint), 0, 255).astype(np.uint8)
    hp = lidar_to_mosaic(truth, origin, grid)
    roof = hp > 0
    yy, xx = np.mgrid[0:grid.height, 0:grid.width]
    dx = 8.0 * 0.3 / grid.pixel_size_m[0]
    photo = flat_ground(grid)
    for t in np.linspace(0, 1, int(dx) + 2):
        photo[sample(roof, xx + 0.5 - t * dx, yy + 0.5)] = WALL
    shown = sample(roof, xx + 0.5 - dx, yy + 0.5)
    photo[shown] = sample(paint, xx + 0.5 - dx, yy + 0.5)[shown]
    inner = trueortho._erode(roof, 2)
    wrong = lambda out: float((np.abs(out[inner].astype(int) - paint[inner]).max(axis=1) > 8).mean())
    # as it was: the rough part counts as ground. An eighth of the plan or more is made-up fill, and the
    # rest of the rough part keeps its picture where the photo has it, 2.4 m off
    before, filled = trueortho.true_ortho(photo, grid, height, origin, model)
    assert filled[inner].mean() > 0.12 and wrong(before) > 0.25
    # with every cell of the plan at the roof's height the roof moves as one and nothing in it is made up
    full = trueortho.plan_surface(height, origin, [plan])
    assert (full[truth > 0] == 8.0).all() and (full[truth == 0] == 0).all()
    after, filled = trueortho.true_ortho(photo, grid, full, origin, model)
    assert filled[inner].mean() < 0.015 and wrong(after) < 0.02
    # correct_photo measures the lean on the clean surface and corrects with the full one
    same, same_filled, report = trueortho.correct_photo(photo, grid, height, origin, model=model, surface=full)
    assert np.array_equal(same, after) and np.array_equal(same_filled, filled)
    assert report["surface_cells_added"] == int((full > 0).sum() - (height > 0).sum()) > 0
    with pytest.raises(ValueError):
        trueortho.correct_photo(photo, grid, height, origin, model=model, surface=full[:-1])


def test_roof_pieces_are_numbered_from_the_north_west():
    h = np.zeros((80, 100), np.float32)
    origin = (100.0, 200.0)
    h[50:70, 10:40] = 5.0  # south-west, 150 m2
    h[10:30, 60:90] = 8.0  # north-east, 150 m2
    h[10:20, 10:20] = 4.0  # north-west, 25 m2: under the limit
    labels, pieces = trueortho.roof_pieces(h, origin)
    assert [p["id"] for p in pieces] == [1, 2]
    assert pieces[0]["window"] == (10, 30, 60, 90) and pieces[0]["h_median"] == 8.0
    assert pieces[0]["area_m2"] == 150.0 and pieces[1]["window"] == (50, 70, 10, 40)
    assert (labels[10:30, 60:90] == 1).all() and (labels[50:70, 10:40] == 2).all() and labels[15, 15] == 0
    assert 100 + 60 * RES < pieces[0]["e"] < 100 + 90 * RES and 200 - 30 * RES < pieces[0]["n"] < 200 - 10 * RES
    assert trueortho.roof_pieces(np.zeros((10, 10)), origin)[1] == []


# ------------------------------------------------------------------ the lean model


def test_lean_model_strips_votes_and_round_trip():
    anchors = [[-100, n, 0] for n in range(-200, 201, 50)] + [[100, n, 1] for n in range(-200, 201, 50)]
    anchors.append([-90, 0, 1])  # one roof of the east strip among the west strip's
    model = LeanModel([{"a": 0.2, "b": 0.5}, {"a": -0.8, "b": 0.6, "kn": -0.02}], anchors, neighbours=3)
    assert list(model.strip_at([-150.0, 150.0, -20.0, 20.0], [0.0, 0.0, 180.0, -180.0])) == [0, 1, 0, 1]
    assert model.strip_at(np.zeros((2, 3)), np.zeros((2, 3))).shape == (2, 3)
    ke, kn = model.lean(np.array([200.0, 200.0]), np.zeros(2), np.array([0, 1]))
    assert np.allclose(ke, [0.3, -0.68]) and np.allclose(kn, [0.0, -0.02])
    ke, kn = model.lean(np.array([-150.0]), np.array([0.0]))  # the strip found by the vote
    assert np.allclose(ke, [0.2 - 0.075])
    ke, kn = model.lean(200.0, 0.0, 1)  # plain numbers work too
    assert float(ke) == pytest.approx(-0.68) and float(kn) == pytest.approx(-0.02)
    again = LeanModel.from_dict(model.to_dict())
    assert again.to_dict() == model.to_dict() and "2 strips" in repr(again)
    # the seam runs between the two columns of anchors
    d = model.seam_distance(np.array([-100.0, 0.0, 100.0]), np.array([150.0, 150.0, 150.0]))
    assert d[1] < 15 and 80 < d[0] < 120 and 80 < d[2] < 120


def test_lean_model_with_one_strip_and_bad_input():
    model = one_strip(0.3, -0.01)
    assert (model.strip_at(np.arange(5.0), np.arange(5.0)) == 0).all()
    assert np.isinf(model.seam_distance(np.array([0.0]), np.array([0.0]))).all()
    assert (trueortho.strip_raster(model, np.ones((4, 5)), (0.0, 0.0)) == 0).all()
    with pytest.raises(ValueError):
        LeanModel([])
    with pytest.raises(ValueError):
        LeanModel([{"a": 0.1}])
    with pytest.raises(ValueError):
        LeanModel([{"a": 0.1, "b": 0.5}], [[0, 0, 1]])


def test_strip_raster_keeps_every_roof_in_one_strip():
    anchors = [[-60, n, 0] for n in range(-60, 61, 20)] + [[60, n, 1] for n in range(-60, 61, 20)]
    anchors.append([-45, 35, 1])  # a roof of the east strip that its western neighbours outvote
    model = LeanModel([{"a": 0.2, "b": 0.5}, {"a": -0.8, "b": 0.6}], anchors, neighbours=3)
    origin = (-80.0, 80.0)
    h = np.zeros((320, 320), np.float32)
    block(h, origin, -30, -10, 50, 10, 6.0)  # a long roof across the seam: 30 m west of it, 20 m east
    block(h, origin, -50, 30, 10, 10, 6.0)  # the roof that holds the outvoted anchor
    block(h, origin, 40, -50, 10, 10, 6.0)
    s = trueortho.strip_raster(model, h, origin)
    assert s.dtype == np.uint8 and s.shape == h.shape
    assert s[2, 2] == 0 and s[2, -3] == 1  # the ground follows the vote
    long_roof = s[(h > 0) & (np.arange(320)[:, None] > 160) & (np.arange(320)[:, None] < 190)]
    assert len(np.unique(long_roof)) == 1 and long_roof[0] == 0  # one strip, the one most of it lies in
    own = s[int((80 - 35) / RES), int((-45 + 80) / RES)]
    assert own == 1 and model.strip_at(np.array([-45.0]), np.array([35.0]))[0] == 0  # its own anchor wins
    assert s[int((80 + 45) / RES), int((45 + 80) / RES)] == 1


def synthetic_rows(n=400, seed=5, noise=0.03):
    """Rows as measure_roofs gives them for two strips with an irregular seam, plus false matches."""
    rng = np.random.default_rng(seed)
    lines = [(0.2, 0.5), (-0.75, 0.55)]
    ke_grid = np.arange(-90, 91) * 0.01
    rows = []
    for i in range(n):
        e, nn = float(rng.uniform(-900, 900)), float(rng.uniform(-900, 900))
        strip = int(e > 150 + 80 * math.sin(nn / 200.0))
        a, b = lines[strip]
        truth = a + b * e / 1000
        false_match = rng.random() < 0.15
        ke = float(rng.uniform(-0.85, 0.85)) if false_match else float(np.clip(truth + rng.normal(0, noise), -0.88, 0.88))
        profile = 1.0 + 0.1 * rng.random(len(ke_grid))
        profile += 0.9 * np.exp(-0.5 * ((ke_grid - np.clip(truth, -0.9, 0.9)) / 0.03) ** 2)  # the roof's own edge
        if false_match:
            profile += 1.2 * np.exp(-0.5 * ((ke_grid - ke) / 0.03) ** 2)  # something else, stronger
        rows.append({"id": i + 1, "e": e, "n": nn, "area_m2": 120.0, "h_median": 7.0, "h_outline": 6.0, "ke": ke,
                     "kn": float(rng.normal(-0.015, 0.02)), "contrast": float(profile.max() / np.median(profile)),
                     "contrast_at_zero": 1.0, "on_edge": False, "points": 100, "strip": strip,
                     "profile": [round(float(v), 3) for v in profile]})
    return rows, lines


def test_fit_lean_finds_the_strips_and_the_seam():
    rows, lines = synthetic_rows()
    model = trueortho.fit_lean(rows)
    assert len(model.strips) == 2
    for strip, (a, b) in zip(model.strips, lines):  # sorted west to east by center line
        assert abs(strip["a"] - a) < 0.02 and abs(strip["b"] - b) < 0.04
        assert abs(strip["kn"] + 0.015) < 0.01 and strip["rows"] > 50 and strip["scatter"] < 0.06
        assert abs(strip["center_e"] + a / b * 1000) < 40 and abs(strip["flying_height_m"] - 1000 / b) < 150
    # the anchors: nearly every roof, each in its own strip, false matches included (their own edge is still there)
    truth = {(round(r["e"], 1), round(r["n"], 1)): r["strip"] for r in rows}
    got = [(int(s), truth[(round(e, 1), round(n, 1))]) for e, n, s in model.anchors]
    assert len(got) > 0.9 * len(rows) and sum(s != t for s, t in got) <= 2
    # the model gives a roof it never saw the strip of the roofs around it
    e = np.array([r["e"] for r in rows])
    n = np.array([r["n"] for r in rows])
    truth_strip = np.array([r["strip"] for r in rows])
    half = trueortho.fit_lean([r for r in rows if r["id"] % 2 == 0])
    odd = np.array([r["id"] % 2 == 1 for r in rows])
    assert (half.strip_at(e[odd], n[odd]) == truth_strip[odd]).mean() > 0.93
    assert trueortho.fit_lean(rows).to_dict() == model.to_dict()  # the same again
    # the model read back from its dictionary is the model, to the bit: every place gets the same strip from both
    back = LeanModel.from_dict(__import__("json").loads(__import__("json").dumps(model.to_dict())))
    assert np.array_equal(back.anchors, model.anchors)
    ge, gn = np.meshgrid(np.arange(-300.0, 300.0, 3.0), np.arange(-900.0, 900.0, 3.0))
    assert np.array_equal(back.strip_at(ge, gn), model.strip_at(ge, gn))


def test_fit_lean_prior_one_strip_and_too_few_rows():
    rows, lines = synthetic_rows(seed=9)
    west = [r for r in rows if r["strip"] == 0]
    model = trueortho.fit_lean(west)
    assert len(model.strips) == 1 and len(model.anchors) == 0 and abs(model.strips[0]["a"] - 0.2) < 0.02
    primed = trueortho.fit_lean(rows, prior=[(0.15, 0.4), (-0.6, 0.4)])
    assert len(primed.strips) == 2 and abs(primed.strips[0]["b"] - 0.5) < 0.04 and abs(primed.strips[1]["a"] + 0.75) < 0.03
    with pytest.raises(ValueError):
        trueortho.fit_lean(rows[:10])
    scattered = [dict(r, ke=float(k)) for r, k in zip(rows, np.random.default_rng(1).uniform(-0.85, 0.85, len(rows)))]
    with pytest.raises(ValueError):
        trueortho.fit_lean(scattered)


SEAM_LINES = [(0.2, 0.5), (-0.75, 0.55)]  # ke = a + b * e / 1000 of a west and an east strip


def seam_row(i, e, n, strip, clear=0.9, other=0.0):
    """A measured roof at (e, n) whose outline scores 1 + clear at `strip`'s lean and 1 + other at the other
    strip's; its measured lean is `strip`'s."""
    ke_grid = np.arange(-90, 91) * 0.01
    profile = np.ones(len(ke_grid))
    for s, amount in ((strip, clear), (1 - strip, other)):
        a, b = SEAM_LINES[s]
        profile += amount * np.exp(-0.5 * ((ke_grid - (a + b * e / 1000)) / 0.02) ** 2)
    a, b = SEAM_LINES[strip]
    return {"id": i, "e": float(e), "n": float(n), "area_m2": 100.0, "h_median": 6.0, "h_outline": 6.0,
            "ke": a + b * e / 1000, "kn": 0.0, "contrast": 1.9, "contrast_at_zero": 1.0, "on_edge": False,
            "points": 100, "profile": [round(float(v), 3) for v in profile]}


def crooked_seam():
    """(rows, height, origin, named): a town photographed by two strips whose seam is crooked: it runs along
    e = 0, but one roof east of it, at (10, 0), belongs to the east strip although its three nearest clear roofs
    are the west strip's. named: the cells [row, col] of the roofs the tests ask about."""
    rows, i = [], 0
    for n in range(-200, 201, 40):
        for e in (-140, -100, -60):
            rows.append(seam_row(i := i + 1, e, n, 0))
        for e in (60, 100, 140):
            rows.append(seam_row(i := i + 1, e, n, 1))
    for e, n in ((-14, 0), (-12, 22), (-12, -22)):  # three clear roofs of the west strip right beside the seam
        rows.append(seam_row(i := i + 1, e, n, 0))
    for e, n in ((36, 0), (36, 30)):  # and the east strip's nearest
        rows.append(seam_row(i := i + 1, e, n, 1))
    named = {
        # east of the crook: its own outline prefers the east strip 1.5 : 1.25, a margin of 1.2
        "beside": seam_row(i := i + 1, 10, 0, 1, clear=0.5, other=0.25),
        # deep in the west strip, the same weak preference for the east strip: a false match
        "false": seam_row(i := i + 1, -100, 20, 1, clear=0.5, other=0.25),
        # deep in the west strip, a clear preference for the east strip: an anchor alone among the other strip's
        "alone": seam_row(i := i + 1, -100, -20, 1),
        # beside the seam with next to no preference (1.05): its neighbours decide
        "unsure": seam_row(i := i + 1, 8, -40, 1, clear=0.26, other=0.2),
    }
    rows += list(named.values())
    # two roofs of 49 m2, too small to be measured with the rest: one east of the crook that its western
    # neighbours outvote, one deep in the west strip; the outline of each is clearly for the east strip
    small = {"small": dict(seam_row(i := i + 1, 10, 40, 1), area_m2=49.0),
             "small_far": dict(seam_row(i := i + 1, -100, 60, 1), area_m2=49.0)}
    named.update(small)
    origin = (-170.0, 230.0)
    height = np.zeros((920, 680), np.float32)
    cells = {}
    for r in rows:
        block(height, origin, r["e"] - 4, r["n"] - 4, 8, 8, 6.0)
    for r in small.values():
        block(height, origin, r["e"] - 3.5, r["n"] - 3.5, 7, 7, 6.0)
    for key, r in named.items():
        cells[key] = (int((origin[1] - r["n"]) / RES), int((r["e"] - origin[0]) / RES))
    return rows, height, origin, cells, list(small.values())


def test_a_roof_beside_a_crooked_seam_takes_the_strip_its_own_outline_prefers():
    rows, height, origin, cells, small = crooked_seam()
    # as fitted until now: only clear roofs (margin 1.3) say anything, the rest take their neighbours' strip
    plain = trueortho.fit_lean(rows, prior=SEAM_LINES, min_strip_rows=10)
    assert len(plain.strips) == 2 and "own" not in plain.to_dict() and len(plain.own) == 0
    before = trueortho.strip_raster(plain, height, origin)
    assert before[cells["beside"]] == 0  # outvoted by the three west roofs beside it: moved the wrong way
    assert plain.strip_at(np.array([10.0]), np.array([0.0]))[0] == 0
    # with own_margin a roof whose outline prefers a strip 1.1 times or more settles its own strip, where a
    # clear roof of that strip is among its nearest
    model = trueortho.fit_lean(rows, prior=SEAM_LINES, min_strip_rows=10, own_margin=trueortho.OWN_MARGIN)
    assert trueortho.OWN_MARGIN == 1.1 and len(model.anchors) == len(plain.anchors)
    assert np.array_equal(model.anchors, plain.anchors)  # the roofs that vote are the same
    strips = trueortho.strip_raster(model, height, origin)
    assert strips[cells["beside"]] == 1
    assert [10.0, 0.0, 1.0] in model.own.tolist()
    # it has no vote: the ground around it, and the roofs without evidence, stay with the clear roofs' vote
    assert model.strip_at(np.array([10.0]), np.array([0.0]))[0] == 0
    assert strips[cells["unsure"]] == before[cells["unsure"]] == 0
    ground = height == 0
    assert np.array_equal(strips[ground], before[ground])
    # the same weak preference far from the other strip is a false match: nothing near it is of that strip
    assert strips[cells["false"]] == 0 and [-100.0, 20.0, 1.0] not in model.own.tolist()
    # every other roof keeps its strip
    changed = (strips != before) & (height > 0)
    r, c = cells["beside"]
    assert changed.sum() == changed[r - 10:r + 10, c - 10:c + 10].sum() > 0
    # roofs under 60 m2 are not measured with the rest (their outline is too short to fit the lean on); handed
    # in as own_rows they settle their own strip by the same rule, and nothing else
    assert before[cells["small"]] == 0 and strips[cells["small"]] == 0
    more = trueortho.fit_lean(rows, prior=SEAM_LINES, min_strip_rows=10, own_margin=trueortho.OWN_MARGIN,
                              own_rows=small)
    assert np.array_equal(more.anchors, model.anchors) and more.strips[0]["a"] == model.strips[0]["a"]
    assert len(more.own) == len(model.own) + 1 and [10.0, 40.0, 1.0] in more.own.tolist()
    with_small = trueortho.strip_raster(more, height, origin)
    assert with_small[cells["small"]] == 1 and with_small[cells["small_far"]] == 0
    assert np.array_equal(with_small[ground], before[ground])
    # without own_margin they say nothing
    assert len(trueortho.fit_lean(rows, prior=SEAM_LINES, min_strip_rows=10, own_rows=small).own) == 0
    # the model survives its dictionary, the roofs with a strip of their own included
    again = LeanModel.from_dict(__import__("json").loads(__import__("json").dumps(model.to_dict())))
    assert again.to_dict() == model.to_dict() and len(again.own) == len(model.own) > 0
    assert np.array_equal(trueortho.strip_raster(again, height, origin), strips)
    assert sum(s["own"] for s in model.strips) == len(model.own)


def test_a_roof_needs_a_score_and_a_margin_to_settle_its_own_strip():
    """R-trueortho-06: beside the crooked seam, three roofs whose outline says east while their neighbours vote
    west, none clearly enough to go against the vote: a measured roof and a small one that score 1.10 against
    0.95 (the margin is there, but 1.10 is under the 1.15 a match needs), and a small one that scores 1.50
    against 1.45 (a match, but no margin)."""
    rows, height, origin, cells, small = crooked_seam()
    weak = seam_row(900, 10, 20, 1, clear=0.10, other=-0.05)
    small_no_margin = dict(seam_row(901, 10, -20, 1, clear=0.50, other=0.45), area_m2=49.0)
    small_low = dict(seam_row(902, -2, 31, 1, clear=0.10, other=-0.05), area_m2=49.0)
    height = height.copy()
    block(height, origin, 6, 16, 8, 8, 6.0)
    block(height, origin, 6.5, -23.5, 7, 7, 6.0)
    block(height, origin, -5.5, 27.5, 7, 7, 6.0)
    where = {name: (int((origin[1] - r["n"]) / RES), int((r["e"] - origin[0]) / RES))
             for name, r in (("weak", weak), ("small_no_margin", small_no_margin), ("small_low", small_low))}
    options = dict(prior=SEAM_LINES, min_strip_rows=10, own_margin=trueortho.OWN_MARGIN)
    model = trueortho.fit_lean(rows + [weak], own_rows=small + [small_no_margin, small_low], **options)
    plain = trueortho.fit_lean(rows, own_rows=small, **options)
    assert np.array_equal(model.anchors, plain.anchors) and model.own.tolist() == plain.own.tolist()
    strips = trueortho.strip_raster(model, height, origin)
    for name, cell in where.items():
        assert height[cell] > 0 and strips[cell] == 0, name  # the neighbours' vote stands
    # each of them, with the score and the margin the rule asks for, would settle its own strip there
    strong = trueortho.fit_lean(rows + [seam_row(900, 10, 20, 1, clear=0.5, other=0.25)],
                                own_rows=small + [dict(seam_row(901, 10, -20, 1, clear=0.5, other=0.25), area_m2=49.0),
                                                  dict(seam_row(902, -2, 31, 1, clear=0.5, other=0.25), area_m2=49.0)],
                                **options)
    assert len(strong.own) == len(plain.own) + 3
    again = trueortho.strip_raster(strong, height, origin)
    assert all(again[cell] == 1 for cell in where.values())


def test_an_anchor_alone_among_the_other_strips_is_dropped():
    rows, height, origin, cells, _ = crooked_seam()
    for options in ({}, {"own_margin": trueortho.OWN_MARGIN}):
        model = trueortho.fit_lean(rows, prior=SEAM_LINES, min_strip_rows=10, **options)
        # the clear roof of the east strip 160 m inside the west strip is a false match: it is no anchor ...
        assert [-100.0, -20.0] not in model.anchors[:, :2].tolist()
        assert [-100.0, -20.0] not in model.own[:, :2].tolist()
        # ... so neither it nor the ground around it is moved with the east strip
        strips = trueortho.strip_raster(model, height, origin)
        assert strips[cells["alone"]] == 0
        assert (model.strip_at(np.array([-100.0, -90.0, -110.0]), np.array([-20.0, -30.0, -10.0])) == 0).all()
    assert (model.anchors[:, 2] == 0).sum() == 36 and (model.anchors[:, 2] == 1).sum() == 35


def test_strip_raster_lets_a_clear_roof_outweigh_roofs_with_only_a_strip_of_their_own():
    anchors = [[-60, n, 0] for n in range(-60, 61, 20)] + [[60, n, 1] for n in range(-60, 61, 20)]
    origin = (-80.0, 80.0)
    h = np.zeros((320, 320), np.float32)
    block(h, origin, -30, -10, 50, 10, 6.0)  # one long roof: 30 m west of the seam, 20 m east of it
    lines = [{"a": 0.2, "b": 0.5}, {"a": -0.8, "b": 0.6}]
    cell = (int((80 + 5) / RES), int((-10 + 80) / RES))
    assert trueortho.strip_raster(LeanModel(lines, anchors), h, origin)[cell] == 0
    # two roofs of that piece have a strip of their own: the piece follows them, against most of its cells
    own = [[5, -5, 1], [15, -5, 1]]
    assert trueortho.strip_raster(LeanModel(lines, anchors, own=own), h, origin)[cell] == 1
    # one clear roof in the piece outweighs any number of them
    clear = anchors + [[-25, -5, 0]]
    s = trueortho.strip_raster(LeanModel(lines, clear, own=own), h, origin)
    assert s[cell] == 0 and len(np.unique(s[h > 0])) == 1
    with pytest.raises(ValueError):
        LeanModel(lines, anchors, own=[[0, 0, 2]])


def test_strip_evidence_reads_each_strips_lean_and_nothing_beyond_the_search():
    ke_grid = np.arange(-90, 91) * 0.01
    profile = 1.0 + np.exp(-0.5 * ((ke_grid - 0.3) / 0.02) ** 2)
    rows = [{"e": 200.0, "n": 0.0, "profile": list(profile)}, {"e": -1000.0, "n": 0.0, "profile": list(profile)}]
    model = LeanModel([{"a": 0.2, "b": 0.5}, {"a": -0.75, "b": 0.55}])
    ev = trueortho.strip_evidence(rows, model)
    assert ev.shape == (2, 2)
    assert ev[0, 0] == pytest.approx(2.0, abs=0.01) and ev[0, 1] == pytest.approx(1.0, abs=0.01)
    assert ev[1, 1] == 0.0  # -0.75 - 0.55 = -1.3: no camera leans that far
    assert trueortho.strip_evidence([], model).shape == (0, 2)


def test_lean_model_wander_bends_a_strips_line_by_northing():
    model = LeanModel([{"a": 0.2, "b": 0.5, "wander": [[-100, -0.04], [0, 0.0], [100, 0.02]]}, {"a": -0.8, "b": 0.6}])
    ke, _ = model.lean(np.zeros(5), np.array([-500.0, -100.0, -50.0, 50.0, 400.0]), 0)
    assert np.allclose(ke, [0.16, 0.16, 0.18, 0.21, 0.22])  # linear between knots, flat beyond them
    ke, _ = model.lean(np.zeros(2), np.array([-100.0, 100.0]), 1)
    assert np.allclose(ke, [-0.8, -0.8])  # the other strip has none
    assert LeanModel.from_dict(model.to_dict()).to_dict() == model.to_dict()
    with pytest.raises(ValueError):
        LeanModel([{"a": 0.2, "b": 0.5, "wander": [[100, 0.0], [0, 0.1]]}])


def test_fit_lean_finds_a_strips_wander():
    rng = np.random.default_rng(8)
    ke_grid = np.arange(-90, 91) * 0.01
    rows = []
    for i in range(500):
        e, nn = float(rng.uniform(-900, 300)), float(rng.uniform(-900, 900))
        truth = 0.2 + 0.5 * e / 1000 + 0.05 * math.sin(nn / 300.0)  # the aircraft weaves by 0.05
        ke = truth + float(rng.normal(0, 0.03))
        profile = 1.0 + 0.1 * rng.random(len(ke_grid)) + 0.9 * np.exp(-0.5 * ((ke_grid - truth) / 0.03) ** 2)
        rows.append({"id": i + 1, "e": e, "n": nn, "area_m2": 120.0, "h_median": 7.0, "h_outline": 6.0, "ke": ke,
                     "kn": 0.0, "contrast": 1.9, "contrast_at_zero": 1.0, "on_edge": False, "points": 100,
                     "profile": [round(float(v), 3) for v in profile]})
    model = trueortho.fit_lean(rows)
    assert len(model.strips) == 1 and len(model.strips[0]["wander"]) >= 15
    nn = np.linspace(-800, 800, 33)
    got, _ = model.lean(np.zeros(33), nn, 0)
    assert np.abs(got - (0.2 + 0.05 * np.sin(nn / 300.0))).max() < 0.025
    straight = trueortho.fit_lean(rows, wander=False)
    assert "wander" not in straight.strips[0]
    plain, _ = straight.lean(np.zeros(33), nn, 0)
    assert np.abs(plain - (0.2 + 0.05 * np.sin(nn / 300.0))).max() > 0.04
    assert model.strips[0]["scatter"] < straight.strips[0]["scatter"]


def test_roof_displacement_before_after_and_what_a_model_leaves():
    rows, lines = synthetic_rows(seed=13, noise=0.02)
    model = trueortho.fit_lean(rows)
    before = trueortho.roof_displacement(rows, model)
    assert set(before) == {"all", "strip_0", "strip_1", "within_seam", "beyond_seam"}
    assert set(before["all"]) == {"n", "median_m", "p75_m", "p90_m", "share_within_0p5_m", "share_within_1_m"}
    assert before["all"]["n"] == len(trueortho.believed(rows)) == before["strip_0"]["n"] + before["strip_1"]["n"]
    assert before["all"]["n"] == before["within_seam"]["n"] + before["beyond_seam"]["n"] and before["within_seam"]["n"] > 5
    assert before["all"]["median_m"] > 1.0  # 6 m roofs leaning 0.2 and more
    left = trueortho.roof_displacement(rows, model, residual=True)
    assert left["all"]["median_m"] < 0.2 and left["strip_1"]["median_m"] < 0.2  # 0.02 of noise on 6 m
    assert left["all"]["share_within_0p5_m"] > 0.8  # the false matches stay off
    # only the named roofs, believed or not; and without a model, only "all"
    some = trueortho.roof_displacement(rows, ids=[1, 2, 3])
    assert set(some) == {"all"} and some["all"]["n"] == 3
    assert trueortho.roof_displacement([], model)["all"] == {"n": 0}
    with pytest.raises(ValueError):
        trueortho.roof_displacement(rows, residual=True)
    # a strip raster decides a roof's strip when it is given
    strips = np.ones((10, 10), np.uint8)
    forced = trueortho.roof_displacement(rows, model, strips=strips, origin=(-5000.0, 5000.0), res=1000.0)
    assert forced["strip_0"] == {"n": 0} and forced["strip_1"]["n"] == before["all"]["n"]


def test_believed_wants_a_clear_peak_and_no_north_lean():
    base = {"on_edge": False, "contrast": 1.5, "kn": 0.02}
    rows = [base, dict(base, on_edge=True), dict(base, contrast=1.2), dict(base, kn=-0.2)]
    assert trueortho.believed(rows) == [base]
    assert len(trueortho.believed(rows, min_contrast=1.1, max_kn=0.3)) == 3


# ------------------------------------------------------------------ measuring


def measured_town():
    """A town of 60 flat-roofed houses in three rows, photographed by two strips with a crooked seam."""
    grid, origin, shape = town(2200, 700, west_m=-250.0, north_m=80.0)
    height = np.zeros(shape, np.float32)
    rng = np.random.default_rng(11)
    truth = {}
    for row, north in enumerate((40.0, 0.0, -45.0)):
        for col in range(20):
            e = -240.0 + col * 24.0 + float(rng.uniform(0, 3))
            w, d, h = float(rng.uniform(9, 13)), float(rng.uniform(8, 11)), float(rng.uniform(4.5, 9))
            block(height, origin, e, north, w, d, h)
            truth[(row, col)] = (e + w / 2, north + d / 2, h)
    seam = (20.0, -40.0, 45.0)  # the seam's easting in each row
    anchors = [[e, n, int(e > seam[row])] for (row, _), (e, n, _) in truth.items()]
    model = LeanModel([{"a": 0.2, "b": 0.5, "kn": -0.02}, {"a": -0.55, "b": 0.6, "kn": 0.0}], anchors, neighbours=1)
    rng = np.random.default_rng(12)
    ground = flat_ground(grid)
    ground += rng.integers(0, 25, ground.shape, dtype=np.uint8)  # texture: edges everywhere, weak ones
    # roofs lighter or darker than the ground and the walls: a roof of the ground's brightness has no edge to find
    colours = [(215, 215, 220), (235, 120, 90), (30, 30, 35), (190, 170, 130)]
    return grid, origin, height, model, leaning_photo(grid, height, origin, model, ground, colours), truth, seam


@pytest.fixture(scope="module")
def measured():
    grid, origin, height, model, photo, truth, seam = measured_town()
    rows = trueortho.measure_roofs(photo, grid, height, origin)
    return grid, origin, height, model, photo, truth, seam, rows


def test_measure_roofs_finds_each_roofs_lean(measured):
    grid, origin, height, model, photo, truth, seam, rows = measured
    assert len(rows) >= 54  # the houses at the photo's edge have no room for the search
    keys = {"id", "e", "n", "area_m2", "h_median", "h_outline", "ke", "kn", "contrast", "contrast_at_zero", "on_edge",
            "points", "profile"}
    assert set(rows[0]) == keys and len(rows[0]["profile"]) == 181
    good = trueortho.believed(rows)
    assert len(good) >= 0.9 * len(rows)
    e = np.array([r["e"] for r in good])
    n = np.array([r["n"] for r in good])
    want_ke, want_kn = model.lean(e, n)
    assert np.median(np.abs(np.array([r["ke"] for r in good]) - want_ke)) < 0.02
    assert (np.abs(np.array([r["ke"] for r in good]) - want_ke) < 0.06).mean() > 0.9
    assert np.abs(np.array([r["kn"] for r in good]) - want_kn).max() <= 0.06
    assert all(abs(r["h_outline"] - r["h_median"]) < 0.01 for r in rows)  # flat roofs


def test_fit_lean_on_measured_roofs_recovers_the_model(measured):
    grid, origin, height, model, photo, truth, seam, rows = measured
    fitted = trueortho.fit_lean(rows, min_strip_rows=10)
    assert len(fitted.strips) == 2
    for got, want in zip(fitted.strips, model.strips):
        assert abs(got["a"] - want["a"]) < 0.03 and abs(got["b"] - want["b"]) < 0.15
        assert abs(got["a"] + got["b"] * 0.1 - want["a"] - want["b"] * 0.1) < 0.02  # the lean itself, mid-town
    wrong = sum(int(fitted.strip_at(np.array([e]), np.array([n]))[0]) != int(e > seam[row])
                for (row, _), (e, n, _) in truth.items())
    assert wrong <= 2


def test_correct_photo_does_the_whole_step(measured):
    grid, origin, height, model, photo, truth, seam, rows = measured
    lines = []
    out, filled, report = trueortho.correct_photo(photo, grid, height, origin, fit={"min_strip_rows": 10},
                                                  log=lines.append)
    assert out.shape == photo.shape and out.dtype == np.uint8 and filled.shape == grid.shape
    assert set(report) == {"model", "roofs_measured", "roofs_believed", "displacement_before",
                           "displacement_left_by_model", "filled_share", "unseen_roof_share", "pixels"}
    assert report["roofs_measured"] == len(rows) and len(report["model"]["strips"]) == 2 and lines
    assert report["displacement_before"]["all"]["median_m"] > 1.0
    assert report["displacement_left_by_model"]["all"]["median_m"] < 0.25
    assert 0.01 < report["filled_share"] == round(float(filled.mean()), 5) and report["pixels"]["roof_px"] > 0
    import json
    kept = LeanModel.from_dict(json.loads(json.dumps(report["model"])))  # the model survives a config or a cache
    again, again_filled, _ = trueortho.correct_photo(photo, grid, height, origin, model=kept)
    assert np.array_equal(again, out) and np.array_equal(again_filled, filled)
    # the roofs are back on their houses: measured again, the lean is gone
    after = trueortho.believed(trueortho.measure_roofs(out, grid, height, origin))
    assert len(after) >= 50 and np.median([abs(r["ke"]) * r["h_outline"] for r in after]) < 0.25
    # a town with nothing to measure comes back as it was
    empty = np.zeros_like(height)
    masks = {}
    same, none, report = trueortho.correct_photo(photo, grid, empty, origin, masks=masks)
    assert np.array_equal(same, photo) and not none.any() and report["model"] is None and report["roofs_measured"] == 0
    assert report["unseen_roof_share"] == 0.0 and not masks["unseen_roof"].any()


def test_correct_photo_lets_small_roofs_settle_their_own_strip(measured):
    grid, origin, height, model, photo, truth, seam, rows = measured
    # a house of 49 m2 north of the west strip's row: too small to be measured with the rest
    small = np.zeros_like(height)
    block(small, origin, -100, 60, 7, 7, 8.0)
    photo = leaning_photo(grid, small, origin, model, photo, [(240, 240, 120)])
    height = np.maximum(height, small)
    options = {"min_strip_rows": 10, "own_margin": trueortho.OWN_MARGIN}
    _, _, plain = trueortho.correct_photo(photo, grid, height, origin, fit=options)
    _, _, report = trueortho.correct_photo(photo, grid, height, origin, fit=options,
                                           own_min_piece_m2=trueortho.OWN_MIN_PIECE_M2)
    assert trueortho.OWN_MIN_PIECE_M2 == 40.0 and report["roofs_measured"] == plain["roofs_measured"] == len(rows)
    assert report["roofs_measured_small"] == 1 and "roofs_measured_small" not in plain
    assert report["model"]["anchors"] == plain["model"]["anchors"]  # the lines and the votes are the same
    inside = lambda own: [p for p in own if -100 < p[0] < -93 and 60 < p[1] < 67]
    assert not inside(plain["model"].get("own", [])) and len(inside(report["model"]["own"])) == 1
    assert inside(report["model"]["own"])[0][2] == 0  # the west strip, as its outline says


def test_measure_roofs_skips_what_it_cannot_measure():
    grid, origin, shape = town(600, 500)
    height = np.zeros(shape, np.float32)
    block(height, origin, 40, -60, 12, 10, 6.0)
    block(height, origin, 80, -60, 12, 10, 2.0)  # too low to tell a lean
    block(height, origin, 3, -30, 12, 10, 6.0)  # at the photo's west edge: no room for the search
    photo = leaning_photo(grid, height, origin, one_strip(0.3), flat_ground(grid), [(220, 220, 220)])
    rows = trueortho.measure_roofs(photo, grid, height, origin)
    assert len(rows) == 1 and abs(rows[0]["ke"] - 0.3) < 0.03 and rows[0]["contrast"] > 2
    assert trueortho.measure_roofs(flat_ground(grid), grid, height, origin) == []  # a photo without an edge
    with pytest.raises(ValueError):
        trueortho.measure_roofs(photo, grid, height, origin, feature="corners")


def test_measure_roofs_by_creases_finds_a_ridge():
    grid, origin, shape = town(600, 500)
    height = np.zeros(shape, np.float32)
    block(height, origin, 40, -70, 14, 24, 1.0)
    cols = np.flatnonzero(height.max(axis=0) > 0)
    rows_ = np.flatnonzero(height.max(axis=1) > 0)
    ridge = (cols[0] + cols[-1]) / 2.0
    profile = 9.0 - 0.6 * np.abs(cols - ridge) * RES  # a gable, ridge north-south, eaves at 4.8 m
    height[rows_[0]:rows_[-1] + 1, cols[0]:cols[-1] + 1] = profile[None, :]
    # the photo: the west slope lit, the east slope dark, shown where a lean of 0.3 puts them
    model = one_strip(0.3)
    hp = lidar_to_mosaic(height, origin, grid)
    e, n = grid.centers_local()
    photo = flat_ground(grid)
    ys, xs = np.nonzero(hp > 0)
    sx, sy = grid.local_to_px(e[ys, xs] + hp[ys, xs] * 0.3, n[ys, xs])
    west = e[ys, xs] < origin[0] + (ridge + 0.5) * RES
    photo[np.floor(sy).astype(int), np.floor(sx).astype(int)] = np.where(west[:, None], (210, 210, 210), (70, 70, 80))
    rows = trueortho.measure_roofs(photo, grid, height, origin, feature="creases")
    assert len(rows) == 1 and abs(rows[0]["ke"] - 0.3) < 0.04 and rows[0]["h_outline"] > 8.0


def test_plan_evidence_says_whether_the_photo_shows_a_roof_under_a_plan():
    """S-11: a building newer than the photo stands on what the photo shows as a lot. Its plan's outline finds
    no more edge in the photo than anywhere; a roof the photo shows finds its own."""
    grid, origin, shape = town(900, 600)
    height = np.zeros(shape, np.float32)
    block(height, origin, 60, -60, 12, 10, 7.0)  # two houses the photo shows ...
    block(height, origin, 100, -90, 14, 12, 9.0)
    model = one_strip(0.3)
    rng = np.random.default_rng(12)
    ground = flat_ground(grid)
    ground += rng.integers(0, 25, ground.shape, dtype=np.uint8)
    photo = leaning_photo(grid, height, origin, model, ground, [(215, 215, 220), (235, 120, 90)])
    block(height, origin, 140, -50, 12, 10, 8.0)  # ... one that was built after it: the photo shows its lot ...
    block(height, origin, 60, -100, 12, 10, 2.0)  # ... and a shed too low to tell a lean
    plans = [rect(60, -60, 72, -50), rect(100, -90, 114, -78), rect(140, -50, 152, -40), rect(60, -100, 72, -90),
             rect(30, -30, 40, -20)]  # the last has no height at all in the surface
    found = trueortho.plan_evidence(photo, grid, height, origin, plans, model)
    assert len(found) == 5 and found[3] is None and found[4] is None
    for i in (0, 1, 2):
        assert set(found[i]) == {"score", "strip", "scores", "h_outline", "points", "area_m2"}
        assert found[i]["strip"] == 0 and found[i]["scores"] == [found[i]["score"]]
    assert found[0]["score"] > 1.5 and found[1]["score"] > 1.5  # a roof where a roof would be shown
    assert found[2]["score"] < 1.2  # nothing there: no more edge than anywhere
    assert found[2]["h_outline"] == pytest.approx(8.0) and found[0]["area_m2"] == pytest.approx(120.0, abs=1.0)
    # with two strips: the score at each strip's lean, and the plan's own strip's first
    anchors = [[e, n, int(e > 90)] for e in (40, 60, 80, 100, 120, 140) for n in (-100, -60, -20)]
    two = LeanModel([{"a": 0.3, "b": 0.0}, {"a": -0.3, "b": 0.0}], anchors, neighbours=1)
    both = trueortho.plan_evidence(photo, grid, height, origin, plans, two)
    assert both[0]["strip"] == 0 and both[1]["strip"] == 1 and len(both[0]["scores"]) == 2
    assert both[0]["score"] == both[0]["scores"][0] > 1.5  # the west house, at its own strip's lean
    # the east house lies in the other strip, whose lean is not the photo's: "score" is that strip's, and the
    # lean the photo has scores more (not nothing: the edges that run along the lean are found at any lean)
    assert both[1]["score"] == both[1]["scores"][1] < 0.75 * both[1]["scores"][0]
    assert both[2]["scores"][0] < 1.2 and both[2]["scores"][1] < 1.2  # the new building: nothing at either
    assert trueortho.plan_evidence(photo, grid, height, origin, [], model) == []


def test_the_evidence_rules_say_what_the_data_says():
    """R-trueortho-04 and -08: a plan's score is evidence for a list of places to look at, not proof of a roof;
    and a piece of 40 to 60 m2 prefers the wrong strip seven times in a hundred, which the option's users must
    read where they switch it on. The limits themselves stay."""
    doc = " ".join(trueortho.plan_evidence.__doc__.split())
    assert "proves" not in doc and "Evidence, not proof" in doc
    assert "do not flag or un-flag a building by its score" in doc
    assert "1 in 14" in " ".join(trueortho.correct_photo.__doc__.split())
    assert "1 piece in 14" in " ".join(trueortho.fit_lean.__doc__.split())
    assert trueortho.OWN_MIN_PIECE_M2 == 40.0 and trueortho.OWN_MARGIN == 1.1 and trueortho.ANCHOR_MARGIN == 1.3


# ------------------------------------------------------------------ the corrected photo


def test_true_ortho_puts_roofs_back_and_fills_what_was_hidden():
    grid, origin, shape = town(900, 700)
    height = np.zeros(shape, np.float32)
    block(height, origin, 60, -60, 12, 16, 9.0)  # leans east by 2.7 m
    block(height, origin, 110, -110, 20, 10, 5.0)  # by 1.5 m
    model = one_strip(0.3)
    ground = flat_ground(grid)
    e, n = grid.centers_local()
    ground[e > 100] = (95, 95, 100)  # lawn in the west, pavement in the east
    red, white = (200, 40, 40), (230, 230, 235)
    photo = leaning_photo(grid, height, origin, model, ground, [red, white])
    assert (photo == WALL).all(axis=2).sum() > 500  # the photo shows walls
    info = {}
    out, filled = trueortho.true_ortho(photo, grid, height, origin, model, info=info)
    assert out.dtype == np.uint8 and out.shape == photo.shape and filled.dtype == bool and filled.shape == grid.shape
    hp = lidar_to_mosaic(height, origin, grid)
    for h, colour in ((9.0, red), (5.0, white)):
        roof = hp == h
        inner = trueortho._erode(roof, 2)
        assert inner.sum() > 1000 and (np.abs(out[inner].astype(int) - colour).max(axis=1) <= 2).mean() > 0.995
        # the roof is a pixel wider than its cells (TRUE_RIM_PX): that ring wears the roof too, not the wall
        # the photo shows beside the roof on the camera's side (without the rim a third of it does, or a half)
        ring = trueortho._dilate(roof, 1) & ~roof
        assert (np.abs(out[ring].astype(int) - colour).max(axis=1) <= 2).mean() > 0.65
    # off the roofs (and their one-pixel rim) nothing shows a roof or a wall any more: the ground is ground
    off = ~trueortho._dilate(hp > 0, 2)
    lawn, pavement = np.array(GROUND), np.array([95, 95, 100])
    near_ground = np.minimum(np.abs(out[off].astype(int) - lawn).max(axis=1),
                             np.abs(out[off].astype(int) - pavement).max(axis=1))
    assert (np.abs(photo[off].astype(int) - lawn).max(axis=1) > 60).sum() > 800  # before: roof and wall on the ground
    assert near_ground.max() <= 45 and (near_ground > 12).mean() < 0.002
    # the hidden strip east of the tall house is filled, with the colour of the lawn beside it
    r, c = np.nonzero(hp == 9.0)
    strip = (slice(r.min() + 6, r.max() - 6), slice(c.max() + 3, c.max() + 10))
    assert filled[strip].all() and np.abs(out[strip].astype(int) - lawn).max() <= 6
    assert not filled[trueortho._erode(hp > 0, 3)].any()
    # ground the photo shows is untouched, to the bit
    same = ~filled & off
    assert np.array_equal(out[same], photo[same]) and same.mean() > 0.85
    assert info["roof_px"] > 0 and info["filled_ground_px"] >= filled.sum() - 10 and info.get("unfilled_ground_px", 0) == 0


def test_true_ortho_leans_west_and_south_too():
    grid, origin, shape = town(700, 600)
    height = np.zeros(shape, np.float32)
    block(height, origin, 60, -70, 14, 12, 8.0)
    model = one_strip(-0.4, -0.1)  # the picture is 3.2 m west and 0.8 m south of the roof
    blue = (40, 60, 200)
    photo = leaning_photo(grid, height, origin, model, flat_ground(grid), [blue])
    out, filled = trueortho.true_ortho(photo, grid, height, origin, model)
    hp = lidar_to_mosaic(height, origin, grid)
    inner = trueortho._erode(hp > 0, 2)
    assert (np.abs(out[inner].astype(int) - blue).max(axis=1) <= 2).mean() > 0.995
    off = ~trueortho._dilate(hp > 0, 2)
    assert np.abs(out[off].astype(int) - GROUND).max() <= 8
    r, c = np.nonzero(hp > 0)
    assert filled[r.min() + 6:r.max() - 6, c.min() - 9:c.min() - 3].all()  # west of the house
    assert not filled[r.min() + 6:r.max() - 6, c.max() + 4:c.max() + 20].any()  # not east of it


def test_true_ortho_fills_a_hidden_roof_from_its_own_level():
    grid, origin, shape = town(700, 600)
    height = np.zeros(shape, np.float32)
    block(height, origin, 60, -70, 10, 14, 12.0)  # a tall house ...
    block(height, origin, 70, -70, 10, 14, 4.0)  # ... with a low wing on the side the camera cannot see
    model = one_strip(0.4)  # the tall roof's picture lies 4.8 m east: over the wing's first 3.2 m
    red, blue = (200, 40, 40), (40, 60, 200)
    labels, _ = trueortho._label(height > 0)
    assert labels.max() == 1  # one piece of two levels: paint it by hand
    hp = lidar_to_mosaic(height, origin, grid)
    e, n = grid.centers_local()
    photo = flat_ground(grid)
    px_e = grid.pixel_size_m[0]
    yy, xx = np.mgrid[0:grid.height, 0:grid.width]
    for h, colour in ((4.0, blue), (12.0, red)):  # the lower level first; the higher hides it
        m = hp == h
        dx = h * 0.4 / px_e
        for t in np.linspace(0, 1, int(dx) + 2):
            photo[sample(m, xx + 0.5 - t * dx, yy + 0.5)] = WALL
        photo[sample(m, xx + 0.5 - dx, yy + 0.5)] = colour
    out, filled = trueortho.true_ortho(photo, grid, height, origin, model)
    wing = trueortho._erode(hp == 4.0, 2)
    tall = trueortho._erode(hp == 12.0, 2)
    assert (np.abs(out[tall].astype(int) - red).max(axis=1) <= 2).mean() > 0.995
    assert (np.abs(out[wing].astype(int) - blue).max(axis=1) <= 2).mean() > 0.99  # none of it red or wall
    r, c = np.nonzero(hp == 4.0)
    hidden = (slice(r.min() + 6, r.max() - 6), slice(c.min() + 3, c.min() + 10))
    assert filled[hidden].all()  # the wing's hidden part is marked as made up


def stepped_photo(grid, origin, height, model_ke, colours):
    """The photo of flat roofs of several heights that lean east: for each height in `colours` (lowest
    first) its wall, then its roof in that colour, h * ke east of where it stands."""
    hp = lidar_to_mosaic(height, origin, grid)
    photo = flat_ground(grid)
    px_e = grid.pixel_size_m[0]
    yy, xx = np.mgrid[0:grid.height, 0:grid.width]
    for h, colour in sorted(colours.items()):
        m = hp == h
        dx = h * model_ke / px_e
        for t in np.linspace(0, 1, int(dx) + 2):
            photo[sample(m, xx + 0.5 - t * dx, yy + 0.5)] = WALL
        photo[sample(m, xx + 0.5 - dx, yy + 0.5)] = colour
    return photo, hp


def test_a_hidden_roof_is_not_filled_from_another_roof_across_open_ground():
    """RP-19: a wing that the photo does not show at all (its house's picture lies over all of it) has no
    visible roof of its own to be filled from. The walk for one must end at the wing's own edge: it used to go
    on across the yard and take the colour of the next roof of that height, up to 28 m away."""
    grid, origin, shape = town(700, 600)
    height = np.zeros(shape, np.float32)
    block(height, origin, 60, -70, 10, 14, 12.0)  # a tall house ...
    block(height, origin, 70, -70, 2, 14, 4.0)  # ... with a wing 2 m wide behind it: all of it hidden (3.2 m are)
    block(height, origin, 80, -70, 8, 14, 4.0)  # and, 8 m of yard further on, a garage of the wing's height
    red, green = (200, 40, 40), (40, 170, 60)  # the wing's own colour is nowhere in the photo
    photo, hp = stepped_photo(grid, origin, height, 0.4, {12.0: red})
    r, c = np.nonzero(hp == 12.0)
    garage = hp == 4.0
    garage[:, :c.max() + 30] = False
    wing = (hp == 4.0) & ~garage
    dx = 4.0 * 0.4 / grid.pixel_size_m[0]
    yy, xx = np.mgrid[0:grid.height, 0:grid.width]
    shown = sample(garage, xx + 0.5 - dx, yy + 0.5)
    photo[shown & ~(photo == red).all(axis=2) & ~(photo == WALL).all(axis=2)] = green  # the garage's roof, in sight
    out, filled = trueortho.true_ortho(photo, grid, height, origin, one_strip(0.4))
    inner = trueortho._erode(wing, 1)
    assert inner.sum() > 300
    greenish = (out[..., 1].astype(int) - out[..., 0] > 60) & (out[..., 1].astype(int) - out[..., 2] > 60)
    assert greenish[trueortho._erode(garage, 2)].mean() > 0.99  # the garage wears its own roof
    # the wing keeps what it fetched (the house's roof, which is what the photo shows there): nothing of the
    # garage or of the yard in front of the garage, and it is not called made up
    assert (np.abs(out[inner].astype(int) - red).max(axis=1) <= 2).mean() > 0.97
    assert not filled[inner].any()


def test_a_hidden_roof_is_not_filled_from_its_roofs_rim():
    """R-trueortho-06: the walk for a hidden roof's source ends at the roof's own edge. The pixel beyond the
    edge (the rim: ground at the roof's height) shows the soft edge of the roof's picture; a wing whose part in
    sight is no wider than the hidden zone's growth has no source, and is roof nobody saw."""
    grid, origin, shape = town(700, 600)
    filled_rows = unseen_rows = 0
    for lean in np.arange(0.34, 0.461, 0.01):  # the hidden zone's end moves a pixel every 0.03 of lean
        height = np.zeros(shape, np.float32)
        block(height, origin, 60, -70, 10, 14, 12.0)  # a tall house ...
        block(height, origin, 70, -70, 3.5, 14, 4.0)  # ... with a wing 3.5 m wide: 2.7 to 3.7 m of it are hidden
        photo, hp = stepped_photo(grid, origin, height, float(lean), {4.0: (40, 60, 200), 12.0: (200, 40, 40)})
        masks = {}
        out, filled = trueortho.true_ortho(photo, grid, height, origin, one_strip(float(lean)), masks=masks)
        wing = hp == 4.0
        for r in np.flatnonzero(trueortho._erode(wing, 3).any(axis=1)):
            cols = np.flatnonzero(wing[r])
            made_up = filled[r, cols]
            if made_up.any():
                # the colour it was filled with is the colour of a pixel of the wing that the photo shows, and
                # that is still there to see beside it
                own = {tuple(c) for c in out[r, cols][~made_up].tolist()}
                assert own and all(tuple(c) in own for c in out[r, cols][made_up].tolist()), (lean, r)
                filled_rows += 1
            else:
                assert masks["unseen_roof"][r, cols].sum() >= len(cols) - trueortho.TRUE_ROOF_GROW_PX
                unseen_rows += 1
    assert filled_rows > 100 and unseen_rows > 100  # both kinds of rows were there to be judged


def test_a_hidden_roof_is_filled_from_its_own_level_past_a_higher_part():
    grid, origin, shape = town(700, 600)
    height = np.zeros(shape, np.float32)
    block(height, origin, 60, -70, 10, 14, 12.0)  # a tall house ...
    block(height, origin, 70, -70, 12, 14, 4.0)  # ... with a wing behind it, 12 m wide ...
    block(height, origin, 73, -70, 2, 14, 9.0)  # ... on which, where the hidden part ends, stands a 9 m part
    red, blue, white = (200, 40, 40), (40, 60, 200), (235, 235, 240)
    photo, hp = stepped_photo(grid, origin, height, 0.4, {4.0: blue, 9.0: white, 12.0: red})
    out, filled = trueortho.true_ortho(photo, grid, height, origin, one_strip(0.4))
    r, c = np.nonzero(hp == 12.0)
    # the wing's first 2.5 m behind the house are hidden. The first roof beyond them is the 9 m part, which is
    # not of their level: they are filled from the wing beyond it, in the wing's blue
    near = (slice(r.min() + 8, r.max() - 8), slice(c.max() + 3, c.max() + 11))
    assert (hp[near] == 4.0).all() and filled[near].all()
    bluish = (out[..., 2].astype(int) - out[..., 0] > 100) & (out[..., 2].astype(int) - out[..., 1] > 100)
    assert bluish[near].mean() > 0.97
    assert (np.abs(out[near].astype(int) - white).max(axis=2) < 40).mean() < 0.01  # nothing of the higher part
    # the higher part is in sight: the hidden zone's growth along the lean stops at it (it grows onto roof of
    # its own level only), so none of it is called made up
    assert not filled[hp == 9.0].any()
    masks = {}
    trueortho.true_ortho(photo, grid, height, origin, one_strip(0.4), masks=masks)
    assert not masks["unseen_roof"][hp == 9.0].any()


def hidden_wing():
    """(grid, origin, height, photo, hp, model, colours): a tall house whose roof's picture lies over all of
    the 2 m wing behind it; the wing goes on 6 m north of the house, where the photo shows it."""
    grid, origin, shape = town(700, 600)
    height = np.zeros(shape, np.float32)
    block(height, origin, 60, -70, 10, 14, 12.0)  # a tall house ...
    block(height, origin, 70, -70, 2, 20, 4.0)  # ... and its wing: 2 m wide (3.2 m are hidden), 20 m long
    red, blue = (200, 40, 40), (40, 60, 200)
    photo, hp = stepped_photo(grid, origin, height, 0.4, {4.0: blue, 12.0: red})
    return grid, origin, height, photo, hp, one_strip(0.4), (red, blue)


def test_a_hidden_roof_without_a_source_is_counted_and_can_take_its_roofs_colour():
    """R-trueortho-03: a hidden roof pixel that finds no roof of its own level along the lean keeps what it
    fetched, the picture of what hides it. That is no picture of its own: it must be counted as such (a mask
    of its own), and can be given the colour of the roof it belongs to instead."""
    grid, origin, height, photo, hp, model, (red, blue) = hidden_wing()
    e, n = grid.centers_local()
    wing = trueortho._erode(hp == 4.0, 1)
    behind = wing & (n < -57.0)  # the part behind the house: all of it hidden
    beside = wing & (n > -55.0)  # the part north of the house: in sight
    assert behind.sum() > 300 and beside.sum() > 100
    info = {}
    plain, filled = trueortho.true_ortho(photo, grid, height, origin, model, info=info)
    assert not filled[behind].any() and (np.abs(plain[behind].astype(int) - red).max(axis=1) <= 2).mean() > 0.97
    assert info.get("unfilled_roof_px", 0) >= behind.sum()  # counted (it was not, anywhere)
    masks = {}
    out, same = trueortho.true_ortho(photo, grid, height, origin, model, masks=masks)
    unseen = masks["unseen_roof"]
    assert np.array_equal(out, plain) and np.array_equal(same, filled)  # asking for the mask changes no pixel
    assert unseen.dtype == bool and unseen.shape == grid.shape
    assert unseen[behind].all() and not unseen[beside].any() and not (unseen & filled).any()
    assert not unseen[~trueortho._dilate(hp > 0, 1)].any() and not unseen[hp == 12.0].any()  # roof, and only the wing
    # with unseen_roof="flat" it takes the colour of the visible roof of its own level within 11 m: the wing's
    # own blue where the visible part is that near, and the house's red (its roof at another level) beyond
    told, flat_masks = {}, {}
    flat, flat_filled = trueortho.true_ortho(photo, grid, height, origin, model, unseen_roof="flat", info=told,
                                             masks=flat_masks)
    assert np.array_equal(flat_filled, filled) and np.array_equal(flat_masks["unseen_roof"], unseen)
    assert np.array_equal(flat[~unseen], plain[~unseen])
    near, far = behind & (n > -64.0), behind & (n < -69.0)  # within 8 m of the part in sight, and 13 m and more
    assert near.sum() > 100 and far.sum() > 10
    assert (np.abs(flat[near].astype(int) - blue).max(axis=1) <= 2).all()
    assert (np.abs(flat[far].astype(int) - red).max(axis=1) <= 2).all()
    assert told["flat_roof_px"] == unseen.sum() <= told["unfilled_roof_px"]  # every one of them found a colour
    # correct_photo hands the mask out, and its share
    step_masks = {}
    again, _, report = trueortho.correct_photo(photo, grid, height, origin, model=model, unseen_roof="flat",
                                               masks=step_masks)
    assert np.array_equal(again, flat) and np.array_equal(step_masks["unseen_roof"], unseen)
    assert report["unseen_roof_share"] == round(float(unseen.mean()), 5) > 0
    assert report["pixels"]["unfilled_roof_px"] >= unseen.sum()
    with pytest.raises(ValueError):
        trueortho.true_ortho(photo, grid, height, origin, model, unseen_roof="blur")


def test_unseen_roof_gives_the_same_pixels_in_a_window_and_in_any_blocks():
    """A town of houses with low wings on both sides, photographed by two strips: each strip hides the wings on
    its far side. Mask and colours must not depend on the blocks or the window they are worked in."""
    grid, origin, shape = town(1400, 1200, west_m=-40.0, north_m=30.0)
    rng = np.random.default_rng(41)
    height = np.zeros(shape, np.float32)
    anchors = []
    for i in range(6):
        for j in range(5):
            e, n = -30.0 + i * 50.0 + float(rng.uniform(0, 8)), 20.0 - j * 50.0 - float(rng.uniform(0, 8))
            w, d, h = float(rng.uniform(9, 13)), float(rng.uniform(10, 16)), float(rng.uniform(8, 14))
            block(height, origin, e, n - d, w, d, h)
            for side in (e - 3.0, e + w):  # a wing 3 m wide on either side, 3 to 5 m high, longer than the house
                block(height, origin, side, n - d - float(rng.uniform(0, 6)), 3.0, d + 6.0, float(rng.uniform(3, 5)))
            anchors.append([e + w / 2, n - d / 2, int(e + w / 2 > 110 + 15 * math.sin(j))])
    model = LeanModel([{"a": 0.3, "b": 0.5, "kn": -0.02}, {"a": -0.6, "b": 0.6, "kn": 0.01}], anchors, neighbours=1)
    photo = rng.integers(0, 256, (grid.height, grid.width, 3), dtype=np.uint8)
    masks, info = {}, {}
    whole, filled = trueortho.true_ortho(photo, grid, height, origin, model, unseen_roof="flat", masks=masks, info=info)
    unseen = masks["unseen_roof"]
    kept, _ = trueortho.true_ortho(photo, grid, height, origin, model)
    assert unseen.sum() > 3000 and info["flat_roof_px"] > 3000 and not (unseen & filled).any()
    assert (whole != kept).any(axis=2)[unseen].mean() > 0.95 and np.array_equal(whole[~unseen], kept[~unseen])
    # a flat colour: the median of some hundred pixels of noise, the same for a pixel and its neighbour
    assert np.abs(whole[unseen].astype(int) - 127).max() < 40
    small_masks = {}
    small, small_filled = trueortho.true_ortho(photo, grid, height, origin, model, unseen_roof="flat", block_px=512,
                                               masks=small_masks)
    assert np.array_equal(small, whole) and np.array_equal(small_filled, filled)
    assert np.array_equal(small_masks["unseen_roof"], unseen)
    margin = trueortho.block_margin_px(grid)
    win = grid.window(110, 60, 1150, 1050)
    rs, cs = win.slices_in(grid)
    part_masks = {}
    part, part_filled = trueortho.true_ortho(np.ascontiguousarray(photo[rs, cs]), win, height, origin, model,
                                             unseen_roof="flat", masks=part_masks)
    inner = (slice(margin, win.height - margin), slice(margin, win.width - margin))
    assert unseen[rs, cs][inner].sum() > 300
    assert np.array_equal(part[inner], whole[rs, cs][inner])
    assert np.array_equal(part_masks["unseen_roof"][inner], unseen[rs, cs][inner])


def test_roof_colour_is_the_median_of_the_visible_roof_of_its_own_piece_and_level():
    image = np.zeros((60, 80, 3), np.uint8)
    visible = np.zeros((60, 80), bool)
    piece = np.zeros((60, 80), np.int32)
    hpix = np.zeros((60, 80), np.float32)
    piece[10:50, 10:40], hpix[10:50, 10:40] = 1, 4.0  # a low roof ...
    piece[10:50, 40:60], hpix[10:50, 40:60] = 1, 9.0  # ... joined to a higher one
    piece[10:50, 62:78], hpix[10:50, 62:78] = 2, 4.0  # a neighbour of the low roof's height
    image[10:50, 10:40], image[10:50, 40:60], image[10:50, 62:78] = (10, 60, 200), (200, 40, 40), (20, 220, 20)
    image[30:34, 20:23] = (255, 255, 255)  # a skylight: a few pixels do not move a median
    visible[10:50, 10:25] = visible[10:50, 44:60] = visible[10:50, 62:78] = True
    ys, xs = np.array([30, 30, 30, 5]), np.array([30, 38, 41, 5])
    got, how = trueortho._roof_colour(image, visible, piece, hpix, ys, xs, reach=12, min_px=20)
    assert got.dtype == np.float32 and got.shape == (4, 3) and how.tolist() == [1, 2, 1, 0]
    assert got[0].tolist() == [10, 60, 200]  # the low roof's own colour, 6 px and more to the west
    assert got[1].tolist() == [200, 40, 40]  # no low roof in sight within 12 px: its piece's roof at another level
    assert got[2].tolist() == [200, 40, 40]  # a pixel of the high roof takes the high roof's
    assert np.isnan(got[3]).all()  # off every piece: nothing
    # the neighbour's roof, of the same height and nearer, gives nothing: a pixel of the low roof's east end,
    # hidden, would take it if pieces did not count
    hpix[10:50, 40:60] = 4.0
    visible[10:50, 44:60] = False
    alone, how = trueortho._roof_colour(image, visible, piece, hpix, np.array([30]), np.array([58]), 12, 20)
    assert how.tolist() == [0] and np.isnan(alone).all()
    piece[10:50, 62:78] = 1
    joined, how = trueortho._roof_colour(image, visible, piece, hpix, np.array([30]), np.array([58]), 12, 20)
    assert how.tolist() == [1] and joined[0].tolist() == [20, 220, 20]
    # too few pixels in sight are no colour
    few = np.zeros_like(visible)
    few[30:33, 20:25] = True
    assert trueortho._roof_colour(image, few, piece, hpix, ys[:1], xs[:1], reach=12, min_px=20)[1].tolist() == [0]
    assert trueortho._roof_colour(image, visible, piece, hpix, ys[:0], xs[:0])[0].shape == (0, 3)


def test_a_columns_pixels_do_not_depend_on_where_the_window_starts():
    """RP-17: a walk of t * d pixels from a pixel's center ends in the same pixel whatever the pixel's index in
    its window. Added to the index before the floor, a product that falls an ulp short of a half-integer rounds
    up when the index is large and not when it is small: blocks of 1,024 and 768 px gave different pictures."""
    j, reach = next((j, a) for a in range(2, 200, 2) for j in range(1, a, 2) if (j / a) * (a / 2) < j / 2)
    t, d = j / reach, reach / 2  # the column's long way is `reach` pixels east, its short way half of that
    assert t * d < j / 2 and t * d == np.nextafter(j / 2, 0)  # an ulp short of the half pixel
    old = lambda index: np.floor(index + 0.5 + t * d) - index
    assert old(0.0) != old(4096.0)  # as it was computed: one row apart
    index = np.array([0, 1, 7, 100, 767, 1024, 4096, 11000])
    walk = trueortho._steps_px(np.full(len(index), t), np.full(len(index), d))
    assert walk.dtype == np.intp and (walk == walk[0]).all() and walk[0] == math.floor(0.5 + t * d)
    assert trueortho._steps_px(np.array([0.5, 0.5, 1.0]), np.array([3.0, -3.0, -7.2])).tolist() == [2, -1, -7]


def test_roof_heights_run_evenly_within_a_roof_and_step_at_walls_and_edges():
    """A sloping roof's height is interpolated between its cells (each 2.2 pixels wide: taken cell by cell,
    its picture would be fetched in steps); a wall between two levels and the roof's edge stay steps."""
    h = np.full((6, 12), np.nan, np.float32)
    h[1:5, 2:10] = 4.0 + 0.6 * np.arange(8, dtype=np.float32)  # rising east, 0.6 m a cell: 4.0 in column 2
    h[1:5, 10] = 12.0  # a part 3.8 m higher: a wall
    cx = np.array([4.5, 4.75, 5.0, 5.25, 9.75, 10.2, 2.2])
    got = trueortho._level_heights(h, cx, np.full(len(cx), 2.5))
    # from the center of column 4 (5.2 m) a quarter cell at a time toward column 5 (5.8 m)
    assert np.allclose(got[:4], [5.2, 5.35, 5.5, 5.65], atol=1e-5)
    assert got[4] == pytest.approx(8.2) and got[5] == pytest.approx(12.0)  # beside the wall: each its own level
    assert got[6] == pytest.approx(4.0)  # at the roof's edge the ground takes no part
    assert got.dtype == np.float32


def test_true_ortho_fills_an_alley_from_the_ground_at_its_ends():
    grid, origin, shape = town(700, 600)
    height = np.zeros(shape, np.float32)
    block(height, origin, 50, -80, 12, 20, 9.0)
    block(height, origin, 64, -80, 12, 20, 9.0)  # 2 m east of the first: the alley is wholly hidden (2.7 m lean)
    model = one_strip(0.3)
    photo = leaning_photo(grid, height, origin, model, flat_ground(grid), [(200, 40, 40), (230, 230, 235)])
    out, filled = trueortho.true_ortho(photo, grid, height, origin, model)
    hp = lidar_to_mosaic(height, origin, grid)
    r, c = np.nonzero(hp > 0)
    mid = (c.min() + c.max()) // 2
    alley = (slice(r.min() + 8, r.max() - 8), slice(mid - 2, mid + 2))
    assert (hp[alley] == 0).all() and filled[alley].all()
    assert np.abs(out[alley].astype(int) - GROUND).max() <= 10  # ground colour, from the alley's ends


def test_true_ortho_leaves_a_flat_town_alone():
    grid, origin, shape = town(400, 300)
    rng = np.random.default_rng(2)
    photo = rng.integers(0, 256, (grid.height, grid.width, 3), dtype=np.uint8)
    height = np.zeros(shape, np.float32)
    height[5, 5] = np.nan
    out, filled = trueortho.true_ortho(photo, grid, height, origin, one_strip(0.4))
    assert np.array_equal(out, photo) and not filled.any() and out is not photo
    block(height, origin, 30, -40, 10, 10, 6.0)
    out, filled = trueortho.true_ortho(photo, grid, height, origin, one_strip(0.0))  # roofs, but no lean
    assert np.array_equal(out, photo) and not filled.any()


def test_true_ortho_rejects_a_photo_that_is_not_on_its_grid():
    grid, origin, shape = town(300, 200)
    height = np.zeros(shape, np.float32)
    with pytest.raises(ValueError):
        trueortho.true_ortho(np.zeros((200, 301, 3), np.uint8), grid, height, origin, one_strip(0.3))
    with pytest.raises(ValueError):
        trueortho.true_ortho(np.zeros((200, 300, 3), np.float32), grid, height, origin, one_strip(0.3))
    with pytest.raises(ValueError):
        trueortho.true_ortho(np.zeros((200, 300, 3), np.uint8), grid, height, origin, one_strip(0.3),
                             strips=np.zeros((3, 3), np.uint8))


def test_true_ortho_cuts_a_move_beyond_the_limit():
    grid, origin, shape = town(700, 500)
    height = np.zeros(shape, np.float32)
    block(height, origin, 60, -60, 12, 12, 30.0)
    photo = flat_ground(grid)
    info = {}
    trueortho.true_ortho(photo, grid, height, origin, one_strip(0.5), max_shift_m=6.0, info=info)
    assert info["cut_px"] > 2000  # 15 m wanted, 6 m allowed


@pytest.fixture(scope="module")
def big_town():
    grid, origin, shape = town(1500, 1300, west_m=-60.0, north_m=40.0)
    rng = np.random.default_rng(21)
    height = np.zeros(shape, np.float32)
    anchors = []
    for i in range(9):
        for j in range(8):
            e, n = -50.0 + i * 36.0 + float(rng.uniform(0, 6)), 20.0 - j * 34.0 - float(rng.uniform(0, 6))
            w, d, h = float(rng.uniform(8, 16)), float(rng.uniform(8, 16)), float(rng.uniform(3, 14))
            block(height, origin, e, n - d, w, d, h)
            anchors.append([e + w / 2, n - d / 2, int(e + w / 2 > 110 + 15 * math.sin(j))])
    model = LeanModel([{"a": 0.2, "b": 0.5, "kn": -0.02}, {"a": -0.6, "b": 0.6, "kn": 0.01}], anchors, neighbours=1)
    photo = rng.integers(0, 256, (grid.height, grid.width, 3), dtype=np.uint8)  # noise: any difference shows
    return grid, origin, height, model, photo


def test_true_ortho_gives_the_same_pixels_in_a_window_and_in_any_blocks(big_town):
    grid, origin, height, model, photo = big_town
    whole, whole_filled = trueortho.true_ortho(photo, grid, height, origin, model)
    assert whole_filled.mean() > 0.02 and (whole != photo).any(axis=2).mean() > 0.1
    # smaller blocks, laid elsewhere: the same picture (no seam can show between blocks)
    small, small_filled = trueortho.true_ortho(photo, grid, height, origin, model, block_px=512)
    assert np.array_equal(small, whole) and np.array_equal(small_filled, whole_filled)
    # a window worked on its own: the same pixels, except within the margin of its own edge
    margin = trueortho.block_margin_px(grid)
    assert margin % 64 == 0 and 256 <= margin <= 384
    win = grid.window(170, 90, 1150, 1100)
    rs, cs = win.slices_in(grid)
    part, part_filled = trueortho.true_ortho(np.ascontiguousarray(photo[rs, cs]), win, height, origin, model)
    inner = (slice(margin, win.height - margin), slice(margin, win.width - margin))
    assert part[inner].size > 100_000
    assert np.array_equal(part[inner], whole[rs, cs][inner])
    assert np.array_equal(part_filled[inner], whole_filled[rs, cs][inner])
    # and twice the same
    again, again_filled = trueortho.true_ortho(photo, grid, height, origin, model)
    assert np.array_equal(again, whole) and np.array_equal(again_filled, whole_filled)


def test_true_ortho_does_not_use_a_windows_own_pixel_size(big_town, monkeypatch):
    """RP-17: MosaicGrid.pixel_size_m is taken at a window's own center and changes by 0.03 % across Media.
    Used inside a block, it made a column's reach in whole pixels (and with it the hidden ground) come out
    differently in blocks of 1,024 and of 768 px. One pixel size, the area's, must serve every block."""
    grid, origin, height, model, photo = big_town
    size = trueortho._pixel_size_m(grid)
    for window in (grid.window(170, 90, 1150, 1100), grid.window(7, 1200, 64, 64)):
        assert trueortho._pixel_size_m(window) == size  # to the bit
    assert grid.pixel_size_m != grid.window(170, 90, 1150, 1100).pixel_size_m  # the property differs by window
    assert np.allclose(size, grid.pixel_size_m, rtol=1e-3) and size[0] > size[1]
    whole, whole_filled = trueortho.true_ortho(photo, grid, height, origin, model)
    # the property's change from window to window, made large enough to show in a town of 340 m: up to 10 %
    real = MosaicGrid.pixel_size_m.fget
    monkeypatch.setattr(MosaicGrid, "pixel_size_m",
                        property(lambda self: tuple(v * (1 + 0.1 * ((self.x0 + self.y0) % 7) / 7) for v in real(self))))
    small, small_filled = trueortho.true_ortho(photo, grid, height, origin, model, block_px=512)
    assert np.array_equal(small, whole) and np.array_equal(small_filled, whole_filled)


def test_true_ortho_takes_a_strip_raster_and_nan_heights(big_town):
    grid, origin, height, model, photo = big_town
    win = grid.window(0, 0, 700, 600)
    src = np.ascontiguousarray(photo[:600, :700])
    strips = trueortho.strip_raster(model, height, origin)
    assert set(np.unique(strips)) == {0, 1}
    a, fa = trueortho.true_ortho(src, win, height, origin, model)
    b, fb = trueortho.true_ortho(src, win, np.where(height > 0, height, np.nan), origin, model, strips=strips)
    assert np.array_equal(a, b) and np.array_equal(fa, fb)
    before = src.copy()
    trueortho.true_ortho(src, win, height, origin, model)
    assert np.array_equal(src, before)  # the photo handed in is not changed


def test_pyramid_fill_is_local_and_never_invents_a_colour():
    rng = np.random.default_rng(4)
    image = rng.integers(40, 200, (200, 260, 3)).astype(np.float32)
    weight = np.ones((200, 260), np.float32)
    weight[60:140, 80:120] = 0  # a hole
    weight[:, 200:] = 0  # and everything east of column 200
    ys, xs = np.nonzero(weight[:, :200] == 0)
    got = trueortho._pyramid_fill(image, weight, ys, xs, 39001845, 50850558, 6)
    assert np.isfinite(got).all() and got.min() >= 40 and got.max() <= 199
    # shifted to another window of the same global pixels: the same colours, two top-level cells (128 px of the
    # global lattice, here from row 98 and column 107) and more from the edge that was cut off
    again = trueortho._pyramid_fill(image[10:, 20:], weight[10:, 20:], ys - 10, xs - 20, 39001845 + 20, 50850558 + 10, 6)
    inner = (ys > 100) & (ys < 138) & (xs > 108) & (xs < 119)
    assert inner.sum() > 300 and np.array_equal(got[inner], again[inner])
    # no source at all within reach: no colour
    none = trueortho._pyramid_fill(image, np.zeros_like(weight), ys[:5], xs[:5], 0, 0, 6)
    assert np.isnan(none).all()
    # the nearest counts most: a strip between two grounds takes each one's colour at its side
    two = np.zeros((128, 192, 3), np.float32)
    two[:, :90], two[:, 90:] = 60.0, 180.0
    weight = np.ones((128, 192), np.float32)
    weight[:, 84:96] = 0
    ys, xs = np.nonzero(weight == 0)
    strip = trueortho._pyramid_fill(two, weight, ys, xs, 0, 0, 6)[:, 0].reshape(128, 12)[64]
    assert strip[0] < 75 and strip[-1] > 165 and (np.diff(strip) > 0).all()
    # a patch 170 px across (wider than two top-level squares) is filled to its middle, from a square and a half
    # away; the middle of one 500 px across is beyond any ground and gets no colour
    for size, whole in ((170, True), (500, False)):
        image = np.full((700, 700, 3), 90.0, np.float32)
        weight = np.ones((700, 700), np.float32)
        weight[100:100 + size, 100:100 + size] = 0
        ys, xs = np.nonzero(weight == 0)
        got = trueortho._pyramid_fill(image, weight, ys, xs, 5, 9, 6)
        assert np.isfinite(got[:, 0]).all() == whole and np.nanmax(np.abs(got - 90.0)) < 1e-3
        assert np.isfinite(got[:, 0]).mean() > 0.5  # the rim of the large one, 96 px deep and more
    # ... from the squares one further out on every side: a band 170 px wide right across the image has ground
    # above and below it only, and none in its own row of squares
    image = np.full((400, 300, 3), 90.0, np.float32)
    weight = np.ones((400, 300), np.float32)
    weight[100:270] = 0
    ys, xs = np.nonzero(weight == 0)
    got = trueortho._pyramid_fill(image, weight, ys, xs, 5, 9, 6)
    assert np.isfinite(got).all() and np.abs(got - 90.0).max() < 1e-3


def test_ground_beside_a_hidden_strip_counts_little_on_every_edge():
    """RP-16: ground right beside a hidden strip often shows the soft edge of the roof's picture. Such a bright
    sliver must tint the fill little, wherever the strip's edge falls on the pyramid's cells."""
    nearest, means = [], []
    for x0 in range(64, 72):  # the strip's east edge on every column of the 2, 4 and 8 px cells
        image = np.full((128, 192, 3), 100.0, np.float32)
        hidden = np.zeros((128, 192), bool)
        hidden[:, x0 - 12:x0] = True
        image[:, x0] = 250.0  # the sliver: the first visible column east of the strip
        ys, xs = np.nonzero(hidden)
        weight = trueortho._source_weights(hidden)
        assert weight[64, x0 - 1] == 0 and np.allclose(weight[64, x0:x0 + 4], (*trueortho.TRUE_SOURCE_RAMP, 1.0))
        row = trueortho._pyramid_fill(image, weight, ys, xs, 0, 0, trueortho.TRUE_PYRAMID_LEVELS)[:, 0]
        row = row.reshape(128, 12)[64]
        nearest.append(float(row[-1]))
        means.append(float(row.mean()))
        # counted in full (no ramp), the sliver would colour the fill beside it
        full = trueortho._pyramid_fill(image, (~hidden).astype(np.float32), ys, xs, 0, 0, 6)[:, 0].reshape(128, 12)[64]
        assert full[-1] > row[-1] + 25
    # the sliver is 150 levels above the ground: the fill pixel next to it takes under a fifth of that, the strip
    # as a whole under a twentieth, on every edge
    assert max(nearest) < 130 and max(means) < 107.5 and min(nearest) >= 100


def textured_ground(grid, seed=7):
    """A lawn with grain and with mottling a meter or two across, and what is finer than 1.8 m of any image
    (the image less its mean over 8 px squares)."""
    rng = np.random.default_rng(seed)
    h, w = grid.shape
    coarse = rng.normal(0, 1, (h // 6 + 2, w // 6 + 2))
    mottle = np.kron(coarse, np.ones((6, 6)))[:h, :w]
    mottle = trueortho._blur(mottle, 2.0)
    grain = rng.normal(0, 1, (h, w))
    base = np.array([96.0, 122.0, 78.0])
    img = base[None, None, :] + (14 * mottle + 7 * grain)[..., None] * np.array([1.0, 1.1, 0.8])
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def fine(img):
    """What is finer than 8 px in the green channel: each pixel less the mean of its 8 px square."""
    g = img[..., 1].astype(np.float32)
    h, w = (g.shape[0] // 8) * 8, (g.shape[1] // 8) * 8
    means = g[:h, :w].reshape(h // 8, 8, w // 8, 8).mean(axis=(1, 3))
    out = np.zeros_like(g)
    out[:h, :w] = g[:h, :w] - np.kron(means, np.ones((8, 8), np.float32))
    return out


def test_true_ortho_can_give_hidden_ground_the_texture_of_the_ground_beside_it():
    """S-08, RP-10: the fill is smooth where real ground is not. With texture=True it takes the fine detail of
    real ground a few meters to the side; the filled mask is the same."""
    grid, origin, shape = town(900, 700)
    height = np.zeros(shape, np.float32)
    block(height, origin, 60, -70, 12, 20, 9.0)  # leans east by 2.7 m
    block(height, origin, 120, -110, 14, 12, 12.0)  # by 3.6 m
    model = one_strip(0.3)
    # a lawn with grain, and a wave across it: a level a pixel up for 80 px, then down
    yy, xx = np.mgrid[0:grid.height, 0:grid.width]
    lawn = textured_ground(grid, seed=5).astype(np.float32) + (np.abs((xx % 160) - 80) - 40.0)[..., None]
    lawn = np.clip(lawn, 0, 255).astype(np.uint8)
    red, white = (200, 40, 40), (230, 230, 235)
    photo = leaning_photo(grid, height, origin, model, lawn, [red, white])
    plain, filled = trueortho.true_ortho(photo, grid, height, origin, model)
    info = {}
    out, filled_too = trueortho.true_ortho(photo, grid, height, origin, model, texture=True, info=info)
    assert np.array_equal(filled_too, filled) and np.array_equal(out[~filled], plain[~filled])
    hp = lidar_to_mosaic(height, origin, grid)
    strip = filled & ~trueortho._dilate(hp > 0, 3)  # the made-up ground, off the roofs' rims
    real = ~filled & ~trueortho._dilate(hp > 0, 12) & trueortho._dilate(filled, 60)
    assert strip.sum() > 2000

    def grain(img, where):
        """The standard deviation of the step from each pixel to the next one east, both inside `where`."""
        g = img[..., 1].astype(np.float32)
        both = where[:, 1:] & where[:, :-1]
        return float((g[:, 1:] - g[:, :-1])[both].std())

    detail = grain(lawn, real)
    assert grain(plain, strip) < 0.3 * detail  # as it was: smooth
    assert 0.7 < grain(out, strip) / detail < 1.3  # with the texture: as the lawn beside it
    # ... and of the smooth fill's colour: only what is fine comes from the ground to the side, which lies 8 to
    # 20 px on along the wave and is that many levels lighter or darker
    assert np.abs(out[strip].mean(axis=0) - plain[strip].mean(axis=0)).max() < 3
    assert info["textured_ground_px"] > 0.9 * strip.sum()
    # nothing of the roofs or the walls gets into it
    for colour in (red, white, WALL):
        assert (np.abs(out[strip].astype(int) - colour).max(axis=1) < 60).mean() < 0.002
    # correct_photo passes it on
    same, _, _ = trueortho.correct_photo(photo, grid, height, origin, model=model, texture=True)
    assert np.array_equal(same, out)


def test_texture_takes_a_second_shift_for_what_the_first_leaves():
    grid, origin, shape = town(900, 700)
    height = np.zeros(shape, np.float32)
    block(height, origin, 60, -90, 12, 40, 9.0)
    block(height, origin, 79, -90, 12, 40, 9.0)  # 7 m east of the first: the hidden strip lies in a narrow yard
    model = one_strip(0.3)
    photo = leaning_photo(grid, height, origin, model, textured_ground(grid, seed=5), [(200, 40, 40), (230, 230, 235)])
    info = {}
    trueortho.true_ortho(photo, grid, height, origin, model, texture=True, info=info)
    # no one shift puts the yard's hidden strip on clean ground (the house beyond is in the way): the pixels the
    # best shift leaves take the next best. One shift alone textures 83 % here, three 95 %
    assert info["textured_ground_px"] > 0.9 * info["filled_ground_px"]


def step_std(img, where):
    """The grain of an image: the standard deviation of the step from each pixel to the next one east, in the
    green channel, both pixels inside `where`."""
    g = img[..., 1].astype(np.float32)
    both = where[:, 1:] & where[:, :-1]
    return float((g[:, 1:] - g[:, :-1])[both].std())


def house_on(ground, grid, origin, shape):
    """(photo, height, model, hp): a 9 m house of 12 x 20 m that leans 2.7 m east, on the ground handed in."""
    height = np.zeros(shape, np.float32)
    block(height, origin, 60, -70, 12, 20, 9.0)
    model = one_strip(0.3)
    photo = leaning_photo(grid, height, origin, model, ground, [(200, 40, 40)])
    return photo, height, model, lidar_to_mosaic(height, origin, grid)


def test_texture_is_the_grain_of_the_ground_not_what_is_painted_on_it():
    """R-trueortho-01: the texture took everything finer than 1.8 m from its source: road markings, the edges
    of cars. A second set of stall lines lay in the made-up ground beside a building."""
    grid, origin, shape = town(900, 700)
    rng = np.random.default_rng(31)
    height = np.zeros(shape, np.float32)
    block(height, origin, 60, -100, 12, 50, 9.0)  # a building 50 m long: the middle of its hidden strip is
    model = one_strip(0.3)  # further from the strip's ends than the texture reaches, so its ground lies east
    hp = lidar_to_mosaic(height, origin, grid)
    wall = int(np.nonzero(hp > 0)[1].max()) + 1  # the first column east of the building
    asphalt = np.array([121.0, 126.0, 124.0]) + rng.normal(0, 4, grid.shape)[..., None]
    lines = np.zeros(grid.shape, bool)  # white stall lines 2 px wide every 24 px, from 26 px east of the wall
    lines[::24, wall + 26:wall + 110] = True
    lines[1::24, wall + 26:wall + 110] = True
    soft = np.zeros(grid.shape, bool)  # ... each with a soft shoulder of a pixel on either side
    soft[2::24, wall + 26:wall + 110] = True
    soft[23::24, wall + 26:wall + 110] = True
    worn = np.zeros(grid.shape, bool)  # ... and across them worn yellow lines: faint, but coloured
    for k in range(5):
        worn[:, wall + 30 + 16 * k:wall + 32 + 16 * k] = True
    asphalt[soft] += 22.0
    asphalt[worn & ~lines & ~soft] += (14.0, 12.0, -8.0)
    asphalt[lines] += 80.0
    marked = lines | soft | worn
    ground = np.clip(np.rint(asphalt), 0, 255).astype(np.uint8)
    photo = leaning_photo(grid, height, origin, model, ground, [(200, 40, 40)])
    plain, filled = trueortho.true_ortho(photo, grid, height, origin, model)
    out, same = trueortho.true_ortho(photo, grid, height, origin, model, texture=True)
    assert np.array_equal(same, filled) and np.array_equal(out[~filled], plain[~filled])
    strip = filled & ~trueortho._dilate(hp > 0, 3)
    rows = np.flatnonzero(strip.any(axis=1))
    strip[:rows[0] + 60] = strip[rows[-1] - 59:] = False  # its middle: no unmarked ground within reach
    assert strip.sum() > 1200 and not (strip & trueortho._dilate(marked, 6)).any()  # no line touches the strip

    def added(image):
        """What the texture adds to the smooth fill in the strip: (how much lighter the lightest channel is, how
        much more red than blue, the largest change in any channel), per pixel."""
        d = image.astype(int)[strip] - plain.astype(int)[strip]
        return d.max(axis=1), d[:, 0] - d[:, 2], np.abs(d).max(axis=1), d

    lighter, yellower, change, d = added(out)
    # no pixel of the made-up ground is a marking (as it was, 30 to 85 levels lighter than the smooth fill: the
    # stall lines, copied from 5 m to the east) ...
    assert (lighter >= 30).sum() == 0 and change.max() <= trueortho.FILL_DETAIL_CLIP
    # ... nor the shoulder of one (20 levels: under the limit, but beside a marking), nor a worn yellow line
    # (14 levels, but coloured: grain is grey) ...
    assert (lighter >= 13).mean() < 0.01 and (yellower >= 10).sum() == 0
    # ... nor is the asphalt beside a marking taken for dark (the mean it is judged against leaves the marking
    # and its shoulder out): what the texture adds is nothing on average
    assert abs(float(d.mean())) < 0.5
    # ... and it has the asphalt's grain all the same: a pixel whose source is a marking takes another shift
    real = ~filled & ~trueortho._dilate(hp > 0, 12) & ~trueortho._dilate(marked, 3) & trueortho._dilate(filled, 60)
    assert 0.7 < step_std(out, strip) / step_std(photo, real) < 1.2
    assert (change > 0).mean() > 0.9
    # the amounts are settings. With the cut and the refusals off the lines are copied as they were
    raw, _ = trueortho.true_ortho(photo, grid, height, origin, model, texture={
        "detail_max": None, "detail_chroma": None, "detail_clip": None, "guard_px": 0})
    lighter, yellower, change, _ = added(raw)
    assert (lighter >= 30).mean() > 0.04 and (yellower >= 10).mean() > 0.05 and change.max() > 60
    # the cut alone: no pixel differs from the smooth fill by more than the cut, but the lines are there, faint
    cut, _ = trueortho.true_ortho(photo, grid, height, origin, model, texture={
        "detail_max": None, "detail_chroma": None, "detail_clip": 12, "guard_px": 0})
    lighter, yellower, change, _ = added(cut)
    assert change.max() <= 12 and (lighter >= 11).mean() > 0.04 and (yellower >= 10).mean() > 0.05
    # each refusal does its part: strong detail, coloured detail, and the pixels beside either
    for setting, off in (("detail_max", None), ("detail_chroma", None), ("guard_px", 0)):
        loose, _ = trueortho.true_ortho(photo, grid, height, origin, model, texture={setting: off})
        lighter, yellower, _, _ = added(loose)
        assert (lighter >= 13).mean() > 0.02 or (yellower >= 10).sum() > 100, setting
    with pytest.raises(ValueError):
        trueortho.true_ortho(photo, grid, height, origin, model, texture={"clip": 12})


def test_texture_is_not_taken_from_the_ground_right_beside_a_roof():
    """R-trueortho-06: the first pixels beside a roof show its wall or the soft edge of its picture; they count
    little for the fill's colour (the ramp) and not at all as a source of texture. A bright sliver at a
    neighbour's foot must not appear in the made-up ground, whatever else the texture is allowed to copy."""
    grid, origin, shape = town(900, 700)
    rng = np.random.default_rng(34)
    height = np.zeros(shape, np.float32)
    block(height, origin, 60, -70, 12, 20, 9.0)  # the house whose hidden strip is to be textured ...
    block(height, origin, 80, -70, 10, 20, 9.0)  # ... and a neighbour whose west wall stands 3.5 m beyond the strip
    model = one_strip(0.3)
    ground = np.clip(np.array([121.0, 126.0, 124.0]) + rng.normal(0, 3, grid.shape)[..., None], 0, 255).astype(np.uint8)
    hp = lidar_to_mosaic(height, origin, grid)
    e, _ = grid.centers_local()
    foot = trueortho._dilate(hp > 0, 4) & ~(hp > 0) & (e > 76) & (e < 81)  # the 4 px at the neighbour's west foot
    ground[foot] = (250, 250, 250)
    photo = leaning_photo(grid, height, origin, model, ground, [(200, 40, 40), (40, 60, 200)])
    assert (photo[foot] == 250).all(axis=1).mean() > 0.7  # the sliver is in the photo, on the ground at the wall's foot
    plain, filled = trueortho.true_ortho(photo, grid, height, origin, model)
    # everything allowed: no cut, no refusal of strong or coloured detail. Only the rule that a source counts in
    # full keeps the sliver out
    anything = {"detail_max": None, "detail_chroma": None, "detail_clip": None, "guard_px": 0, "soften_px": 0}
    out, _ = trueortho.true_ortho(photo, grid, height, origin, model, texture=anything)
    strip = filled & ~trueortho._dilate(hp > 0, 3) & (e > 72) & (e < 77)  # the first house's hidden strip
    assert strip.sum() > 1000
    lighter = (out.astype(int) - plain.astype(int)).max(axis=2)[strip]
    assert (lighter > 40).sum() == 0 and (out != plain).any(axis=2)[strip].mean() > 0.3


def test_texture_softens_the_seam_between_two_pieces_of_copied_ground():
    """R-trueortho-01: neighbours in a photo are alike; where two pieces of copied ground meet, strangers stand
    side by side and the step between them showed as a hard edge on the 64 px lattice. Beside a seam a pixel
    takes some of what the other piece's shift gives it."""
    rng = np.random.default_rng(35)
    h, w = 300, 704
    field = 32.0 * trueortho._blur(rng.normal(0, 1, (h, w)), 1.5)  # ground whose neighbours are alike
    src = np.clip(110.0 + field, 0, 255).astype(np.float32)[..., None].repeat(3, axis=2)
    hidden = np.zeros((h, w), bool)
    hidden[140:160, 32:672] = True  # a hidden band across ten squares of the lattice
    blocked = np.zeros((h, w), bool)
    for k in range(w // 64):  # a roof north of every other square and south of the rest: each square's ground
        blocked[(slice(60, 130) if k % 2 == 0 else slice(170, 240)), 64 * k:64 * k + 64] = True  # lies elsewhere
    weight = trueortho._source_weights(hidden | blocked)
    ys, xs = np.nonzero(hidden)
    plain, _ = trueortho._textured_fill(src, weight, ys, xs, 0, 0, 6)
    seam = np.zeros(w - 1, bool)
    seam[63::64] = True  # the steps from a square's last column to the next square's first
    cols = np.arange(32, 672)
    beside = cols[np.minimum(cols % 64, 63 - cols % 64) < trueortho.FILL_SOFTEN_PX]  # the columns beside a seam

    def steps(soften):
        settings = trueortho.texture_settings({"soften_px": soften})
        colour, textured = trueortho._textured_fill(src, weight, ys, xs, 0, 0, 6, settings, 48, group_px=64, rounds=5)
        assert textured.all()
        detail = np.zeros((h, w), np.float32)
        detail[ys, xs] = (colour - plain)[:, 1]
        step = np.abs(np.diff(detail[140:160], axis=1))
        return float(step[:, seam].mean()), float(step[:, ~seam].mean()), float(detail[140:160][:, beside].std())

    across, inside, strength = steps(0)
    assert across > 1.8 * inside  # as it was: twice the step, and more
    soft_across, soft_inside, soft_strength = steps(trueortho.FILL_SOFTEN_PX)
    assert soft_across < 1.35 * soft_inside and soft_across < 0.6 * across
    # ... and no weaker for it: two grains mixed half and half would have seven tenths of the strength of one
    assert abs(soft_inside - inside) < 0.1 * inside and soft_strength > 0.92 * strength


def test_texture_carries_no_tone_from_its_source():
    """R-trueortho-01: made-up ground takes the fine detail of its source, not its tone. The detail used to be
    the source less the whole pyramid from 2 m up, and so held part of what the source's surroundings at 4 to
    15 m differ from it by: beside something dark the source counted as light, and the made-up ground it gave
    its detail to came out lighter. Groups of made-up pixels beside each other, each with a source of another
    surrounding, came out as blocks of other tone."""
    grid, origin, shape = town(900, 700)
    rng = np.random.default_rng(32)
    _, height, _, hp = house_on(flat_ground(grid), grid, origin, shape)
    wall = int(np.nonzero(hp > 0)[1].max()) + 1
    ground = np.array([150.0, 155.0, 152.0]) + rng.normal(0, 3, grid.shape)[..., None]
    ground[:, wall + 60:] = (30.0, 32.0, 30.0)  # 14 m east of the house the ground is dark (a wood's shade)
    ground = np.clip(np.rint(ground), 0, 255).astype(np.uint8)
    photo, height, model, hp = house_on(ground, grid, origin, shape)
    plain, filled = trueortho.true_ortho(photo, grid, height, origin, model)
    info = {}
    out, _ = trueortho.true_ortho(photo, grid, height, origin, model, texture=True, info=info)
    strip = filled & ~trueortho._dilate(hp > 0, 3)
    assert info["textured_ground_px"] > 0.95 * strip.sum()
    # the sources lie 4 to 9 m from the dark: what they give has their grain and no tone (it was 2.6 levels
    # lighter than the smooth fill, on average over the strip)
    lighter = (out.astype(np.float32) - plain.astype(np.float32))[strip].mean(axis=0)
    assert np.abs(lighter).max() < 1.0
    assert 0.7 < step_std(out, strip) / 4.24 < 1.2  # the grain is there: steps of 3 * sqrt(2) levels


def test_texture_judges_the_kind_of_ground_by_the_land_cover_when_it_has_it():
    """R-trueortho-01: a shaded front yard has asphalt's tone, and took the street's texture. With the land
    cover's classes handed over, made-up ground takes texture from ground of its own class only."""
    grid, origin, shape = town(900, 700)
    rng = np.random.default_rng(33)
    e, n = grid.centers_local()
    street = e > 78.5  # the yard is 6.5 m deep east of the building: 2.5 m of it are in sight beyond the strip
    ground = np.where(street[..., None], np.array([74.0, 79.0, 78.0]), np.array([72.0, 80.0, 74.0]))
    ground = ground + (np.where(street, 8.0, 1.5) * rng.normal(0, 1, grid.shape))[..., None]
    ground = np.clip(np.rint(ground), 0, 255).astype(np.uint8)
    height = np.zeros(shape, np.float32)
    block(height, origin, 60, -100, 12, 50, 9.0)  # 50 m long: the middle of its hidden strip has the yard's
    model = one_strip(0.3)  # narrow band and the street to take from, nothing else
    photo = leaning_photo(grid, height, origin, model, ground, [(200, 40, 40)])
    hp = lidar_to_mosaic(height, origin, grid)
    kinds = np.full(shape, 5, np.uint8)  # low vegetation ...
    kinds[:, int((78.5 - origin[0]) / RES):] = 9  # ... and the road
    block(kinds, origin, 60, -100, 12, 50, 7)  # the building: a structure
    plain, filled = trueortho.true_ortho(photo, grid, height, origin, model)
    strip = filled & ~trueortho._dilate(hp > 0, 3)
    rows = np.flatnonzero(strip.any(axis=1))
    strip[:rows[0] + 60] = strip[rows[-1] - 59:] = False  # the strip's middle
    road = street & ~trueortho._dilate(~street, 4)
    yard = ~street & ~filled & ~trueortho._dilate(hp > 0, 12) & ~trueortho._dilate(street, 4)
    assert strip.sum() > 1200 and step_std(photo, road) > 4 * step_std(photo, yard)
    # by tone alone the road is the yard's kind, and the nearest ground wide enough a shift away: its grain is taken
    by_tone, _ = trueortho.true_ortho(photo, grid, height, origin, model, texture=True)
    assert step_std(by_tone, strip) > 0.6 * step_std(photo, road)
    # with the classes the yard's made-up ground has the yard's grain, or none where no yard is within reach
    out, same = trueortho.true_ortho(photo, grid, height, origin, model, texture=True, kinds=kinds)
    assert np.array_equal(same, filled) and np.array_equal(out[~filled], plain[~filled])
    assert step_std(out, strip) < 1.5 * step_std(photo, yard) and (out != plain).any(axis=2)[strip].mean() > 0.2
    # a class that is no kind of ground (a structure: the land cover's building overhangs ours by 2.5 m) says
    # nothing: such a cell goes by the kind of the ground nearest to it, the yard's
    block(kinds, origin, 72, -100, 2.5, 50, 7)
    over, _ = trueortho.true_ortho(photo, grid, height, origin, model, texture=True, kinds=kinds)
    assert step_std(over, strip) < 1.5 * step_std(photo, yard)
    # ... as far as 3 m. With all of the yard a structure in the land cover, the strip's cells have the road
    # for their nearest ground or none at all, and the road's grain is back
    block(kinds, origin, 72, -100, 6.5, 50, 7)
    far, _ = trueortho.true_ortho(photo, grid, height, origin, model, texture=True, kinds=kinds)
    assert step_std(far, strip) > 2 * step_std(over, strip)
    # correct_photo passes the classes on; a raster of another shape, or of anything but whole numbers, is refused
    again, _, _ = trueortho.correct_photo(photo, grid, height, origin, model=model, texture=True, kinds=kinds)
    assert np.array_equal(again, far)
    with pytest.raises(ValueError):
        trueortho.true_ortho(photo, grid, height, origin, model, texture=True, kinds=kinds[:-1])
    with pytest.raises(ValueError):
        trueortho.true_ortho(photo, grid, height, origin, model, texture=True, kinds=kinds.astype(np.float32))


def test_true_ortho_with_texture_gives_the_same_pixels_in_a_window_and_in_any_blocks(big_town):
    grid, origin, height, model, noise = big_town
    kinds = (np.add.outer(np.arange(height.shape[0]) // 37, np.arange(height.shape[1]) // 53) % 6 + 3).astype(np.uint8)
    # the town's photo is noise over all 256 levels: every pixel a "thing" by the texture's rules, so those are
    # switched off for it; and a second photo of 16 levels of grey noise with a thing on one pixel in 256, where
    # the rules pick and choose, with the land cover's classes in patches of 18 x 26 m
    raw = {"detail_max": None, "detail_chroma": None, "detail_clip": None}
    quiet = np.repeat(noise[..., :1] // 16 + 112, 3, axis=2)
    quiet[noise[..., 1] == 7] = (200, 180, 60)
    for photo, texture, classes in ((noise, raw, None), (quiet, True, kinds)):
        whole, whole_filled = trueortho.true_ortho(photo, grid, height, origin, model, texture=texture, kinds=classes)
        plain, plain_filled = trueortho.true_ortho(photo, grid, height, origin, model)
        assert np.array_equal(whole_filled, plain_filled) and (whole != plain).any(axis=2).mean() > 0.005
        small, small_filled = trueortho.true_ortho(photo, grid, height, origin, model, block_px=512, texture=texture,
                                                   kinds=classes)
        assert np.array_equal(small, whole) and np.array_equal(small_filled, whole_filled)
        margin = trueortho.block_margin_px(grid, texture=texture)
        assert margin == trueortho.block_margin_px(grid) == 384
        win = grid.window(170, 90, 1150, 1100)
        rs, cs = win.slices_in(grid)
        part, _ = trueortho.true_ortho(np.ascontiguousarray(photo[rs, cs]), win, height, origin, model,
                                       texture=texture, kinds=classes)
        inner = (slice(margin, win.height - margin), slice(margin, win.width - margin))
        assert np.array_equal(part[inner], whole[rs, cs][inner])
    # a longer reach, or softer seams over more pixels, need more room around a block
    assert trueortho.block_margin_px(grid, texture={"reach_px": 96}) == 448
    assert trueortho.block_margin_px(grid, texture={"soften_px": 16}) == 448


def test_fill_ground_paints_a_gone_roof_out_with_the_ground_around_it():
    """D6: the roof picture of a building that is gone lies flat on the ground. Painted from the ground around
    it, with that ground's texture, it disappears."""
    grid, _, _ = town(700, 600)
    lawn = textured_ground(grid)
    photo = lawn.copy()
    photo[200:270, 250:420] = (176, 190, 204)  # a pale blue roof's picture, 39 x 16 m, lying on the lawn
    photo[150:330, 440:520] = (200, 40, 40)  # a red roof beside it that stands (blocked)
    mask = np.zeros(grid.shape, bool)
    mask[194:276, 244:426] = True  # the reviewed outline, buffered
    blocked = np.zeros(grid.shape, bool)
    blocked[150:330, 440:520] = True
    out, painted = trueortho.fill_ground(photo, grid, mask, blocked=blocked)
    assert out.dtype == np.uint8 and out.shape == photo.shape and out is not photo
    assert np.array_equal(painted, mask & ~blocked) and np.array_equal(out[~painted], photo[~painted])
    patch = np.zeros(grid.shape, bool)
    patch[200:270, 250:420] = True
    around = trueortho._dilate(mask, 40) & ~trueortho._dilate(mask, 4) & ~trueortho._dilate(blocked, 4)
    # the pale rectangle is gone: the patch has the lawn's colour, and nothing of the red roof beside it
    assert np.abs(photo[patch].mean(axis=0) - lawn[around].mean(axis=0)).max() > 70
    assert np.abs(out[patch].mean(axis=0) - lawn[around].mean(axis=0)).max() < 6
    assert (out[painted][:, 0].astype(int) - out[painted][:, 1] > 40).mean() < 0.001
    assert np.abs(out[painted].astype(int) - (176, 190, 204)).max(axis=1).min() > 20
    # ... and the lawn's texture: as much fine detail as the lawn around it has, and as much mottling
    detail_in, detail_out = fine(out)[patch].std(), fine(lawn)[around].std()
    assert 0.75 < detail_in / detail_out < 1.25
    assert 0.6 < out[patch][:, 1].std() / lawn[around][:, 1].std() < 1.4
    # without the texture it is the smooth colour of the ground around
    smooth, _ = trueortho.fill_ground(photo, grid, mask, blocked=blocked, texture=False)
    assert fine(smooth)[patch].std() < 0.25 * detail_out
    assert np.abs(smooth[patch].mean(axis=0) - lawn[around].mean(axis=0)).max() < 6
    # the photo handed in is not changed unless asked; twice gives the same picture
    assert (photo[patch] == (176, 190, 204)).all()
    again, _ = trueortho.fill_ground(photo, grid, mask, blocked=blocked)
    assert np.array_equal(again, out)
    same, _ = trueortho.fill_ground(photo, grid, mask, blocked=blocked, in_place=True)
    assert same is photo and np.array_equal(photo, out)


def test_fill_ground_takes_masks_on_the_lidar_lattice_and_needs_ground_to_paint_from():
    grid, origin, shape = town(500, 400)
    lawn = textured_ground(grid, seed=9)
    photo = lawn.copy()
    gone = np.zeros(shape, bool)
    block(gone, origin, 40, -50, 14, 10, True)  # the old outline, in local meters
    standing = np.zeros(shape, bool)
    block(standing, origin, 30, -50, 10, 10, True)  # a building that stands against it
    on_grid = lidar_to_mosaic(gone, origin, grid)
    photo[on_grid] = (230, 230, 235)
    out, painted = trueortho.fill_ground(photo, grid, gone, blocked=standing, origin=origin)
    assert np.array_equal(painted, on_grid & ~lidar_to_mosaic(standing, origin, grid))
    assert np.abs(out[painted].mean(axis=0) - lawn[~on_grid].mean(axis=0)).max() < 8
    assert np.array_equal(out[~painted], photo[~painted])
    # nothing to paint: the photo comes back as it is
    none, painted = trueortho.fill_ground(photo, grid, np.zeros(grid.shape, bool))
    assert np.array_equal(none, photo) and not painted.any()
    # no ground at all to paint from: the pixels are left and not reported as painted
    lost, painted = trueortho.fill_ground(photo, grid, np.ones(grid.shape, bool))
    assert np.array_equal(lost, photo) and not painted.any()
    with pytest.raises(ValueError):
        trueortho.fill_ground(photo, grid, np.zeros((3, 3), bool))
    with pytest.raises(ValueError):
        trueortho.fill_ground(photo, grid, gone, blocked=standing[:-1], origin=origin)
    with pytest.raises(ValueError):
        trueortho.fill_ground(photo[:-1], grid, on_grid)


def test_fill_ground_leaves_a_standing_roof_inside_its_mask_alone():
    """R-trueortho-05: where a building went and others were built, the gone footprint holds standing roofs.
    They are neither painted nor painted from, also when mask and roofs come on the LiDAR lattice (origin=),
    which is how the build calls it."""
    grid, origin, shape = town(500, 400)
    lawn = textured_ground(grid, seed=9)
    gone = np.zeros(shape, bool)
    block(gone, origin, 30, -62, 34, 22, True)  # the old outline, 34 x 22 m ...
    standing = np.zeros(shape, bool)
    block(standing, origin, 44, -56, 9, 9, True)  # ... and a building that stands inside it now
    block(standing, origin, 60, -70, 12, 6, True)  # ... and one that stands half inside it
    on_grid, roof = lidar_to_mosaic(gone, origin, grid), lidar_to_mosaic(standing, origin, grid)
    photo = lawn.copy()
    photo[on_grid] = (176, 190, 204)  # the gone roof's picture
    photo[roof] = (250, 20, 250)  # the standing roofs: a colour found nowhere else
    info = {}
    out, painted = trueortho.fill_ground(photo, grid, gone, blocked=standing, origin=origin, info=info)
    assert (on_grid & roof).sum() > 1500 and np.array_equal(painted, on_grid & ~roof)
    assert np.array_equal(out[roof], photo[roof]) and np.array_equal(out[~painted], photo[~painted])
    assert info["painted_px"] == painted.sum() and info["left_px"] == 0 and info["places"] == 1
    # nothing of the standing roofs' colour in the patch, nor of the old roof's: it is lawn
    assert np.abs(out[painted].astype(int) - (250, 20, 250)).max(axis=1).min() > 80
    assert np.abs(out[painted].astype(int) - (176, 190, 204)).max(axis=1).min() > 20
    assert np.abs(out[painted].mean(axis=0) - lawn[~on_grid & ~roof].mean(axis=0)).max() < 8
    # the same with both masks on the photo's grid
    again, painted_too = trueortho.fill_ground(photo, grid, on_grid, blocked=roof)
    assert np.array_equal(again, out) and np.array_equal(painted_too, painted)
    # two places that touch at a corner are one place: painted together, from the ground around both
    corner = np.zeros(grid.shape, bool)
    corner[60:100, 60:100] = corner[100:140, 100:140] = True
    info = {}
    _, both = trueortho.fill_ground(lawn, grid, corner, texture=False, info=info)
    assert info["places"] == 1 and np.array_equal(both, corner)


def test_fill_ground_leaves_what_lies_deeper_than_its_limit_and_says_so():
    """R-trueortho-07: a place deeper than 256 px (59 m) is no gone building: a reviewed polygon that is wrong
    by a block must not be painted over without a word. What lies deeper stays as it is and is reported."""
    grid, _, _ = town(900, 900)
    rng = np.random.default_rng(2)
    lawn = np.clip(np.array([96.0, 122.0, 78.0]) + rng.normal(0, 8, grid.shape + (1,)), 0, 255).astype(np.uint8)
    mask = np.zeros(grid.shape, bool)
    mask[150:750, 150:750] = True  # 600 px across: 300 px (69 m) from its edge to its middle
    photo = lawn.copy()
    photo[mask] = (200, 40, 40)
    deep = np.zeros(grid.shape, bool)
    deep[150 + 256:750 - 256, 150 + 256:750 - 256] = True  # the 88 x 88 px that lie deeper than 256 px
    info = {}
    out, painted = trueortho.fill_ground(photo, grid, mask, texture=False, info=info)
    assert np.array_equal(painted, mask & ~deep)  # it was the whole mask, painted to its middle
    assert trueortho.FILL_MAX_DEPTH_PX == 256
    assert np.array_equal(out[deep], photo[deep]) and np.array_equal(out[~mask], photo[~mask])
    assert info == {"places": 1, "painted_px": int(mask.sum()) - 88 * 88, "textured_px": 0, "left_px": 88 * 88,
                    "deep_px": 88 * 88}
    assert np.abs(out[painted].mean(axis=0) - (96, 122, 78)).max() < 3  # the rim is lawn
    # a place of exactly the limit's depth is painted whole
    whole = np.zeros(grid.shape, bool)
    whole[150:662, 150:662] = True  # 512 px across
    info = {}
    _, painted = trueortho.fill_ground(photo, grid, whole, texture=False, info=info)
    assert np.array_equal(painted, whole) and info["left_px"] == 0 and info["deep_px"] == 0


def test_fill_ground_gives_the_same_pixels_in_a_window_and_paints_each_place_on_its_own():
    grid, _, _ = town(1300, 900)
    photo = textured_ground(grid, seed=3)
    photo[400:430, 500:620] = (176, 190, 204)
    photo[150:160, 1100:1130] = (230, 230, 235)
    mask = np.zeros(grid.shape, bool)
    mask[397:433, 497:623] = True
    far = np.zeros(grid.shape, bool)
    far[147:163, 1097:1133] = True  # a second place, 500 px away
    whole, painted = trueortho.fill_ground(photo, grid, mask | far)
    assert np.array_equal(painted, mask | far)
    # a window that holds the first place with room around it: the same pixels
    win = grid.window(150, 100, 900, 700)
    rs, cs = win.slices_in(grid)
    part, part_painted = trueortho.fill_ground(np.ascontiguousarray(photo[rs, cs]), win, mask[rs, cs])
    assert np.array_equal(part_painted, mask[rs, cs]) and np.array_equal(part, whole[rs, cs])
    # each place is painted from its own surroundings: alone, it comes out the same
    alone, _ = trueortho.fill_ground(photo, grid, mask)
    assert np.array_equal(alone[mask], whole[mask]) and np.array_equal(alone[far], photo[far])


def test_gone_roof_outline_is_the_plan_swept_to_its_roofs_picture():
    """R-trueortho-09: a gone roof's picture lies its height times the lean off its plan."""
    from shapely.geometry import MultiPolygon, Point, Polygon

    model = LeanModel([{"a": -0.5, "b": 0.0, "kn": -0.02}, {"a": 0.4, "b": 0.0, "kn": 0.0}],
                      [[-50.0, 0.0, 0], [50.0, 0.0, 1]], neighbours=1)
    plan = rect(-40, 0, -30, 8)  # in the west strip: 6 m of height lean 3 m west and 0.12 m south
    swept = trueortho.gone_roof_outline(plan, 6.0, model)
    assert swept.bounds == pytest.approx((-43.0, -0.12, -30.0, 8.0))
    assert swept.area == pytest.approx(80 + 3 * 8 + 0.12 * 10)  # the plan, and what its edges pass over
    assert swept.contains(plan) and swept.contains(rect(-43, -0.12, -33, 7.88).buffer(-1e-6))
    assert not swept.contains(Point(-42.9, 7.99))  # the corner the sweep leaves out
    # the other strip leans the other way; a strip can be named
    east = rect(30, 0, 40, 8)
    assert trueortho.gone_roof_outline(east, 6.0, model).bounds == pytest.approx((30.0, 0.0, 42.4, 8.0))
    assert trueortho.gone_roof_outline(east, 6.0, model, strip=0).bounds == pytest.approx((27.0, -0.12, 40.0, 8.0))
    # no height, or none known: the plan; the buffer grows either
    for height in (None, 0.0, float("nan")):
        assert trueortho.gone_roof_outline(plan, height, model).equals(plan)
    grown = trueortho.gone_roof_outline(plan, 6.0, model, buffer_m=2.0)
    assert grown.bounds == pytest.approx((-45.0, -2.12, -28.0, 10.0)) and grown.area > swept.area + 2 * swept.length
    # a courtyard is swept too: its far side fills, as far as the lean reaches; several parts each on their own
    yard = Polygon(plan.exterior.coords, [[(-38, 2), (-32, 2), (-32, 6), (-38, 6)]])
    over = trueortho.gone_roof_outline(yard, 6.0, model)
    assert over.contains(Point(-33, 4)) and not over.contains(Point(-37, 4)) and over.contains(Point(-42, 4))
    two = trueortho.gone_roof_outline(MultiPolygon([plan, rect(-40, 20, -30, 28)]), 6.0, model)
    assert two.area == pytest.approx(2 * swept.area) and len(two.geoms) == 2


def test_gone_roof_mask_covers_the_roofs_picture_where_a_grown_plan_does_not():
    """R-trueortho-09: the mask for a gone building must cover its roof's picture. The plan grown by 2.5 m does
    not, 3.5 m from a house's plan; a patch painted from ground that still shows the roof comes out tinted."""
    grid, origin, shape = town(600, 500)
    lawn = textured_ground(grid, seed=11)
    gone = np.zeros(shape, np.float32)
    block(gone, origin, 60, -70, 12, 16, 7.0)  # the house that stood when the photo was taken: 7 m high
    model = one_strip(-0.5)  # the photo shows its roof 3.5 m west of where it stood
    roof_colour = (176, 190, 204)
    photo = leaning_photo(grid, gone, origin, model, lawn, [roof_colour])
    plan = rect(60, -70, 72, -54)
    standing = np.zeros(shape, bool)  # the house is gone: nothing stands there now
    shown = (np.abs(photo.astype(int) - roof_colour).max(axis=2) < 20) | (photo == WALL).all(axis=2)
    e, _ = grid.centers_local()
    assert shown.sum() > 3000 and e[shown].min() < 57.0  # the picture reaches 3.5 m west of the plan

    def painted_out(mask):
        info = {}
        out, painted = trueortho.fill_ground(photo, grid, mask, blocked=standing, origin=origin, info=info)
        left = (shown & ~painted).sum()  # of the house's picture, what the mask does not cover
        tint = np.abs(out[painted].mean(axis=0) - lawn[~trueortho._dilate(shown, 8)].mean(axis=0)).max()
        return int(left), float(tint), painted

    # the plan grown by 2.5 m, as it was done: a meter of the roof's picture is left, and the patch is tinted
    from rasterio.features import rasterize

    grown = rasterize([(plan.buffer(2.5), 1)], out_shape=shape, transform=trueortho._transform(origin, RES),
                      fill=0, dtype="uint8").astype(bool)
    left, tint, wide = painted_out(grown)
    assert left > 150 and tint > 4
    # the plan swept along the lean for the house's height, and 2 m more: the picture is covered, the patch lawn
    mask = trueortho.gone_roof_mask([plan], [7.0], model, origin, shape)
    assert mask.dtype == bool and mask.shape == shape
    left, tint, narrow = painted_out(mask)
    assert left == 0 and tint < 2
    # ... although it paints less ground on the three sides the house did not lean to than a plan grown to 4 m
    wider = rasterize([(plan.buffer(4.0), 1)], out_shape=shape, transform=trueortho._transform(origin, RES),
                      fill=0, dtype="uint8").astype(bool)
    assert mask.sum() < wider.sum() and (mask & ~wider).sum() > 0
    # the strip can come from the strip raster; heights and plans must pair; nothing to do is no mask
    strips = np.zeros(shape, np.uint8)
    assert np.array_equal(trueortho.gone_roof_mask([plan], [7.0], model, origin, shape, strips=strips), mask)
    assert trueortho.gone_roof_mask([plan], [None], model, origin, shape, buffer_m=0.0).sum() == 12 * 16 * 4
    assert not trueortho.gone_roof_mask([], [], model, origin, shape).any()
    with pytest.raises(ValueError):
        trueortho.gone_roof_mask([plan], [7.0, 6.0], model, origin, shape)
    with pytest.raises(ValueError):
        trueortho.gone_roof_mask([plan], [7.0], model, origin, shape, strips=strips[:-1])


def test_centers_local_matches_the_exact_conversion():
    grid, _, _ = town(700, 500, west_m=900.0, north_m=-700.0)
    e, n = trueortho._centers_local(grid)
    ee, nn = grid.centers_local()
    assert np.abs(e - ee).max() < 1e-4 and np.abs(n - nn).max() < 1e-4
    win = grid.window(123, 77, 300, 200)
    we, wn = trueortho._centers_local(win)
    assert np.array_equal(we, e[77:277, 123:423]) and np.array_equal(wn, n[77:277, 123:423])


def test_edge_map_marks_edges():
    rgb = np.zeros((40, 60, 3), np.uint8)
    rgb[:, 30:] = 200
    edges = trueortho.edge_map(rgb)
    assert edges.shape == (40, 60) and edges.dtype == np.float32
    assert edges[:, 29:31].min() > 20 * edges[:, :20].max() + 1 and edges[:, 45:].max() < 1e-3


# ------------------------------------------------------------------ Media's real data


def test_media_twins_lean_west_until_corrected():
    """East State Street's twins, 580 m east of the origin: the photo shows their roofs 2 to 3 m west. Skips
    unless Media's LiDAR grid and photo tiles are on disk."""
    from pixelmedia import lidar
    from pixelmedia.projection import load_config

    try:
        cfg = load_config("media_borough")
        grid = MosaicGrid.for_area(cfg)
        if not lidar.grid_cache_path(cfg).exists():
            raise FileNotFoundError("no LiDAR grid")
        win = grid.window_around(-75.38210, 39.91670, 360)
        photo = win.read()
        if (photo == 128).all(axis=2).mean() > 0.5:
            raise FileNotFoundError("no photo tiles")
        layers = lidar.load_layers(cfg, ("dsm", "ground", "low"))
    except (FileNotFoundError, KeyError, OSError) as error:
        pytest.skip(f"Media's data is not on disk: {error}")
    filled_ground = lidar.filled_ground(layers["ground"])
    e0, n0, e1, n1 = win.bounds_local()
    origin = layers["origin"]
    c0, c1 = int((e0 - 30 - origin[0]) / RES), int((e1 + 30 - origin[0]) / RES)
    r0, r1 = int((origin[1] - n1 - 30) / RES), int((origin[1] - n0 + 30) / RES)
    cut = (slice(r0, r1), slice(c0, c1))
    here = (origin[0] + c0 * RES, origin[1] - r0 * RES)
    height = trueortho.photo_surface(layers["dsm"][cut], layers["ground"][cut], layers["low"][cut],
                                     ground_filled=filled_ground[cut])
    del layers, filled_ground
    rows = trueortho.believed(trueortho.measure_roofs(photo, win, height, here))
    assert len(rows) >= 15
    lean = np.median([r["ke"] for r in rows])
    assert -0.6 < lean < -0.3  # the east strip here: -0.765 + 0.568 * 0.58 = -0.44
    out, filled = trueortho.true_ortho(photo, win, height, here, one_strip(float(lean), -0.013))
    assert 0.02 < filled.mean() < 0.2
    after = {r["id"]: r for r in trueortho.measure_roofs(out, win, height, here)}
    moved = [abs(after[r["id"]]["ke"]) * r["h_outline"] for r in rows if r["id"] in after]
    before = [abs(r["ke"]) * r["h_outline"] for r in rows]
    assert np.median(before) > 1.5 and np.median(moved) < 0.5
