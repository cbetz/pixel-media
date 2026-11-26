"""pixelmedia.roofs: the roof mask and surface, snapping footprints onto their
roofs, keeping or dropping them, roofs no footprint covers, the base a
building stands on, and the shape of a building.

Synthetic grids and outlines (0.5 m cells): a town on the grid's own axes
with flat ground at 50 m (Town), buildings turned by any angle on a grid
whose origin is not 0 (_turned_gable, _turned_hall) and sloping ground
(Hill); and small pieces of Media's real data kept as fixtures
(tests/fixtures/roofs: _real_shape, _real_window). The last test reads
Media's LiDAR cache and footprint file and skips without them."""

import json

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Polygon, box

from pixelmedia import footprints, lidar, roofs
from pixelmedia.projection import load_config

RES = 0.5
GROUND = 50.0


# ------------------------------------------------------------------ a synthetic town


class Town:
    """A LiDAR grid of flat ground with a ground return in every cell, on which roofs and trees
    are put. Cell (r, c) spans east c * RES to (c + 1) * RES and north (rows - r - 1) * RES to
    (rows - r) * RES, counted from the grid's south-west corner: (0, 0) unless `origin` (west,
    north) puts the grid somewhere else."""

    def __init__(self, rows=200, cols=240, origin=None):
        self.rows, self.cols = rows, cols
        self.origin = (0.0, rows * RES) if origin is None else (float(origin[0]), float(origin[1]))
        self.ground = np.full((rows, cols), GROUND, np.float32)
        self.dsm = self.ground.copy()
        self.low = np.full((rows, cols), np.nan, np.float32)

    def box(self, r0, r1, c0, c1):
        """The outline of cells [r0:r1, c0:c1] in local metres."""
        west, north = self.origin
        return box(west + c0 * RES, north - r1 * RES, west + c1 * RES, north - r0 * RES)

    def roof(self, r0, r1, c0, c1, height):
        """A solid roof over cells [r0:r1, c0:c1]: `height` metres above the ground (a number, or
        an array of that shape). No ground return under it; one surface."""
        z = (GROUND + np.broadcast_to(np.asarray(height, np.float32), (r1 - r0, c1 - c0))).astype(np.float32)
        self.dsm[r0:r1, c0:c1] = z
        self.low[r0:r1, c0:c1] = z
        self.ground[r0:r1, c0:c1] = np.nan
        return self.box(r0, r1, c0, c1)

    def gable(self, r0, r1, c0, c1, eave=6.0, pitch=0.6):
        """A gabled roof, ridge running east-west: `pitch` metres of rise per metre."""
        rows = np.arange(r0, r1)
        rise = pitch * np.minimum(rows - r0 + 0.5, r1 - rows - 0.5) * RES
        return self.roof(r0, r1, c0, c1, (eave + rise)[:, None])

    def layers(self):
        return roofs.roof_layers(self.dsm, self.low, self.ground, RES)


class Hill(Town):
    """A town on sloping ground: the ground rises `north` metres per metre northward and `east`
    per metre eastward from GROUND at the grid's south-west corner. Roofs are put at an elevation,
    over any outline."""

    def __init__(self, rows=200, cols=240, origin=None, north=0.0, east=0.0):
        super().__init__(rows, cols, origin)
        r, c = np.mgrid[0:rows, 0:cols]
        self.ground = (GROUND + north * (rows - r - 0.5) * RES + east * (c + 0.5) * RES).astype(np.float32)
        self.dsm = self.ground.copy()
        self.north, self.east = north, east

    def ground_at(self, e, n):
        """The ground's elevation at a local point."""
        return GROUND + self.north * (n - (self.origin[1] - self.rows * RES)) + self.east * (e - self.origin[0])

    def cover(self, outline, elevation):
        """A solid roof at `elevation` (a number, or an array of the grid's shape) over the cells
        whose centre lies inside `outline` (any shapely polygon). Returns the outline."""
        inside = roofs._inside(outline, self.origin, RES, self.dsm.shape)
        z = np.broadcast_to(np.asarray(elevation, np.float32), self.dsm.shape)
        self.dsm[inside] = z[inside]
        self.low[inside] = z[inside]
        self.ground[inside] = np.nan
        return outline


def _rng(seed=7):
    return np.random.default_rng(seed)


def _poly(rings):
    return Polygon(rings[0], rings[1:])


def _part_area(part):
    return sum(_poly(r).area for r in part["polys"])


# ------------------------------------------------------------------ turned buildings, a grid away from 0
#
# Town's buildings follow the grid, and its grid starts at east 0. A real area has neither: most of
# Media's walls run 5 to 10 degrees off the grid, the rest at every other angle, and its LiDAR grid
# starts at east -1,256 m. These helpers make a window of heights for a building turned by any
# angle, on a grid whose origin is not 0.

FAR = (1210.0, -340.0)      # (west, north) of a window somewhere inside an area


def _axes(shape, origin, centre, angle_deg):
    """(u, v): every cell centre of a window in the axes of a building turned by `angle_deg`
    (counter-clockwise from east) about `centre`: u along it, v across."""
    rows, cols = np.mgrid[0:shape[0], 0:shape[1]]
    e = origin[0] + (cols + 0.5) * RES - centre[0]
    n = origin[1] - (rows + 0.5) * RES - centre[1]
    a = np.radians(angle_deg)
    return e * np.cos(a) + n * np.sin(a), -e * np.sin(a) + n * np.cos(a)


def _turned(geom, angle_deg, centre):
    """A shape drawn about (0, 0) in a building's own axes, turned and moved to `centre`."""
    from shapely import affinity

    return affinity.translate(affinity.rotate(geom, angle_deg, origin=(0, 0)), *centre)


def _turned_gable(angle_deg, eave=6.0, pitch=0.6, size=(12.0, 10.0), shape=(80, 80), origin=FAR):
    """(plan, height window, origin) of a gabled house, ridge along its long side."""
    w, d = size
    centre = (origin[0] + shape[1] * RES / 2, origin[1] - shape[0] * RES / 2)
    u, v = _axes(shape, origin, centre, angle_deg)
    inside = (np.abs(u) <= w / 2) & (np.abs(v) <= d / 2)
    height = np.where(inside, eave + pitch * (d / 2 - np.abs(v)), np.nan).astype(np.float32)
    return _turned(box(-w / 2, -d / 2, w / 2, d / 2), angle_deg, centre), height, origin


def _turned_hall(angle_deg, shape=(120, 120), origin=FAR):
    """(plan, height window, origin) of a flat hall of 24 x 16 m at 6 m, with a wing one level
    higher (8.2 m) and a tower of 6 x 6 m (14 m)."""
    centre = (origin[0] + shape[1] * RES / 2, origin[1] - shape[0] * RES / 2)
    u, v = _axes(shape, origin, centre, angle_deg)
    inside = (np.abs(u) <= 12) & (np.abs(v) <= 8)
    height = np.full(shape, np.nan, np.float32)
    height[inside] = 6.0
    height[inside & (u > 2)] = 8.2
    height[inside & (np.abs(u + 5) <= 3) & (np.abs(v) <= 3)] = 14.0
    return _turned(box(-12, -8, 12, 8), angle_deg, centre), height, origin


def _uncovered(plan, parts, min_m2=0.02):
    """The pieces of a plan under no prism that stands on the ground, away from the plan's edge:
    cracks between prisms (shapely polygons)."""
    ground = [_poly(p["polys"][0]) for p in parts if p["z0"] == 0]
    left = plan.difference(shapely.union_all(ground))
    return [g for g in shapely.get_parts(left).tolist()
            if g.geom_type == "Polygon" and g.area > min_m2 and g.distance(plan.boundary) > 0.02]


# ------------------------------------------------------------------ step 1: roof mask and surface


def test_plane_fit_gives_the_slopes_of_a_plane_and_no_residual():
    rows, cols = np.mgrid[0:12, 0:15]
    z = (10 + 0.3 * cols - 0.2 * rows).astype(np.float32)
    d_col, d_row, resid = roofs.plane_fit(z)
    inner = (slice(1, -1), slice(1, -1))
    assert np.allclose(d_col[inner], 0.3, atol=1e-4) and np.allclose(d_row[inner], -0.2, atol=1e-4)
    assert np.all(resid[inner] < 1e-3)
    # the rim has no full neighbourhood, and a NaN spoils the nine cells around it
    assert np.isnan(resid[0]).all() and np.isnan(resid[:, -1]).all()
    z[5, 7] = np.nan
    assert np.isnan(roofs.plane_fit(z)[2][4:7, 6:9]).all()
    # a rough surface leaves decimetres
    rough = _rng().uniform(0, 3, (12, 15)).astype(np.float32)
    assert np.nanmedian(roofs.plane_fit(rough)[2]) > 0.3


def test_roof_mask_holds_the_house_and_not_the_tree_the_car_or_the_speck():
    town = Town(120, 160)
    town.gable(20, 40, 20, 44)
    town.roof(70, 74, 30, 34, 4.0)                     # 2 x 2 m: under the 6 m2 a piece needs
    town.roof(70, 80, 60, 70, 1.5)                     # a van: under 2 m
    rng = _rng()
    crown = rng.uniform(4, 12, (30, 30)).astype(np.float32)
    town.dsm[80:110, 100:130] = GROUND + crown         # a bare crown: rough, and the ground shows through
    town.low[80:110, 100:130] = GROUND + crown - rng.uniform(0, 3, (30, 30))
    holes = rng.random((30, 30)) < 0.5
    town.ground[80:110, 100:130][~holes] = np.nan
    layers = town.layers()
    roof, source, surface = layers["roof"], layers["source"], layers["surface"]
    assert roof[20:40, 20:44].all(), "every cell of the house"
    assert not roof[60:120].any(), "no speck, no van, no tree"
    assert roof.sum() == 20 * 24
    assert np.array_equal(surface[20:40, 20:44], town.dsm[20:40, 20:44])
    inner = source[22:38, 22:42]
    assert np.isin(inner, (roofs.SRC_TOP, roofs.SRC_TOP_EDGE)).all()   # the ridge is an edge between two planes
    assert (inner == roofs.SRC_TOP).mean() > 0.8
    # the speck is solid, so it has a surface, but it is not on the mask; the van and open ground have none
    assert np.isfinite(surface[70:74, 30:34]).all() and (source[70:74, 30:34] != roofs.SRC_NONE).all()
    assert np.isnan(surface[70:80, 60:70]).all() and np.isnan(surface[0:10, 0:10]).all()
    assert layers["filled"].shape == roof.shape and not np.isnan(layers["filled"]).any()


def test_under_bare_branches_the_lowest_return_is_the_roof():
    town = Town(100, 120)
    town.roof(20, 60, 20, 80, 7.0)
    branches = _rng().uniform(3, 9, (20, 30)).astype(np.float32)
    town.dsm[30:50, 40:70] += branches                 # twigs over part of the roof; the roof is still hit
    layers = town.layers()
    under = (slice(32, 48), slice(42, 68))
    assert layers["roof"][20:60, 20:80].all()
    assert (layers["source"][under] == roofs.SRC_LOW).all()
    assert np.allclose(layers["surface"][20:60, 20:80], GROUND + 7.0), "one flat roof, no lump"
    assert layers["thick"][under].all() and not layers["thick"][22:28, 22:38].any()
    # the highest return alone would have drawn the branches
    assert (town.dsm[under] - GROUND).min() > 9.5


def test_a_smooth_crown_top_over_a_roof_does_not_become_the_roof():
    town = Town(100, 120)
    town.roof(20, 60, 20, 80, 7.0)
    town.dsm[30:42, 40:52] = GROUND + 16.0             # a flat-topped evergreen: smooth, 9 m above the roof below
    layers = town.layers()
    assert np.allclose(layers["surface"][20:60, 20:80], GROUND + 7.0)
    assert (layers["source"][32:40, 42:50] == roofs.SRC_LOW).all()


def test_an_upper_roof_is_kept_where_nothing_smooth_lies_under_it():
    town = Town(100, 120)
    town.roof(20, 60, 20, 80, 6.0)
    town.roof(30, 46, 40, 56, 14.0)                    # a tower: one surface, nothing below it
    layers = town.layers()
    assert np.allclose(layers["surface"][31:45, 41:55], GROUND + 14.0)
    assert np.allclose(layers["surface"][22:28, 22:38], GROUND + 6.0)
    # the tower's outermost cells have both roofs in their neighbourhood: no plane fits, and each
    # takes the return that continues the smooth roof beside it
    rim = np.zeros(town.dsm.shape, bool)
    rim[30:46, 40:56] = True
    rim[31:45, 41:55] = False
    assert (layers["source"][rim] == roofs.SRC_TOP_EDGE).all() and np.allclose(layers["surface"][rim], GROUND + 14.0)
    below = np.zeros(town.dsm.shape, bool)
    below[29:47, 39:57] = True
    below[30:46, 40:56] = False
    assert (layers["source"][below] == roofs.SRC_TOP_EDGE).all() and np.allclose(layers["surface"][below], GROUND + 6.0)
    assert layers["roof"][20:60, 20:80].all()


def test_roof_layers_rejects_grids_of_different_shapes():
    town = Town(20, 30)
    with pytest.raises(ValueError, match="one shape"):
        roofs.roof_layers(town.dsm, town.low[:, :-1], town.ground)


# ------------------------------------------------------------------ step 3: snap


def _mask_of(town, outlines):
    mask = np.zeros((town.rows, town.cols), bool)
    for g in outlines:
        mask |= roofs._inside(g, town.origin, RES, mask.shape)
    return mask


def test_structure_groups_join_what_touches_and_what_shares_a_key():
    a, b = box(0, 0, 5, 5), box(5.1, 0, 10, 5)            # 0.1 m apart: one structure
    c, d = box(30, 0, 35, 5), box(60, 0, 65, 5)
    assert roofs.structure_groups([a, b, c, d]) == [[0, 1], [2], [3]]
    assert roofs.structure_groups([a, b, c, d], keys=[None, None, "k", "k"]) == [[0, 1], [2, 3]]
    assert roofs.structure_groups([]) == []


def test_snap_moves_a_displaced_outline_onto_its_roof():
    town = Town(120, 160)
    roof_outline = town.box(40, 64, 50, 86)               # 12 x 18 m
    mask = _mask_of(town, [roof_outline])
    from shapely.affinity import translate

    moved = translate(roof_outline, 0.75, -0.5)           # the outline sits 0.75 m east and 0.5 m south of its roof
    (entry,) = roofs.snap_offsets([moved], mask, town.origin, RES, sources=["microsoft"])
    assert entry["moved"] and entry["own"] and entry["why"] == ""
    assert abs(entry["east_m"] + 0.75) <= 0.13 and abs(entry["north_m"] - 0.5) <= 0.13
    assert entry["cover_after"] > entry["cover"] and entry["gain"] > 0
    (back,) = roofs.snapped([moved], [entry])
    assert back.symmetric_difference(roof_outline).area < 0.08 * roof_outline.area
    # an outline already on its roof stays exactly where it is
    (still,) = roofs.snap_offsets([roof_outline], mask, town.origin, RES, sources=["microsoft"])
    assert not still["moved"] and still["why"] == "in place" and (still["east_m"], still["north_m"]) == (0.0, 0.0)
    assert roofs.snapped([roof_outline], [still])[0] is roof_outline


def test_snap_limit_depends_on_the_source():
    town = Town(120, 160)
    roof_outline = town.box(40, 64, 50, 86)
    mask = _mask_of(town, [roof_outline])
    from shapely.affinity import translate

    far = translate(roof_outline, 2.0, 0.0)
    (ms,) = roofs.snap_offsets([far], mask, town.origin, RES, sources=["microsoft"])
    assert not ms["moved"] and ms["why"] == "best shift is beyond the limit" and ms["limit_m"] == 1.0
    (dv,) = roofs.snap_offsets([far], mask, town.origin, RES, sources=["dvrpc"])
    assert dv["moved"] and abs(dv["east_m"] + 2.0) <= 0.13 and dv["limit_m"] == 3.0
    (wide,) = roofs.snap_offsets([far], mask, town.origin, RES, sources=["microsoft"], limits={"microsoft": 2.5})
    assert wide["moved"] and abs(wide["east_m"] + 2.0) <= 0.13


def test_an_outline_shorter_than_its_roof_does_not_slide_along_it():
    town = Town(120, 160)
    mask = _mask_of(town, [town.box(40, 56, 40, 80)])     # the roof: 8 x 20 m
    house = town.box(40, 56, 40, 64)                      # the outline has the west 12 m: drawn without its wing
    (entry,) = roofs.snap_offsets([house], mask, town.origin, RES, sources=["microsoft"])
    assert not entry["moved"], "every place along the roof scores the same within the limit"


def test_a_speck_beside_the_roof_does_not_pull_the_outline_sideways():
    town = Town(140, 180)
    mask = _mask_of(town, [town.box(50, 66, 60, 84),       # the roof: 8 x 12 m
                           town.box(57, 59, 86, 88)])      # and 1 m2 of something else, 1 m east of it
    from shapely.affinity import translate

    house = translate(town.box(50, 66, 58, 86), 0.0, 0.75)  # drawn 1 m longer at each end, and 0.75 m too far north
    (entry,) = roofs.snap_offsets([house], mask, town.origin, RES, sources=["dvrpc"])
    assert entry["moved"] and entry["own"] and abs(entry["north_m"] + 0.75) <= 0.13
    assert entry["east_m"] == 0.0, "swallowing the speck would score 2 % more: within the plateau, so it stays"
    # the best-scoring shift itself is the one that takes the speck in
    (greedy,) = roofs.snap_offsets([house], mask, town.origin, RES, sources=["dvrpc"], plateau=0.0)
    assert greedy["east_m"] >= 0.75 and abs(greedy["north_m"] + 0.75) <= 0.13
    assert entry["measured_east_m"] == greedy["east_m"], "what is measured is the best shift; what is applied is the modest one"


def test_units_of_a_structure_move_as_one_and_neighbours_share_the_regional_shift():
    town = Town(260, 400)
    from shapely.affinity import translate

    true_outlines, units, keys = [], [], []
    for i in range(3):
        for j in range(4):
            r0, c0 = 20 + 80 * i, 20 + 95 * j
            left, right = town.box(r0, r0 + 24, c0, c0 + 18), town.box(r0, r0 + 24, c0 + 18, c0 + 36)   # a twin
            true_outlines += [left, right]
            units += [translate(left, 0.5, 0.25), translate(right, 0.5, 0.25)]
            keys += [None, None]
    mask = _mask_of(town, true_outlines)
    offsets = roofs.snap_offsets(units, mask, town.origin, RES, sources=["microsoft"] * len(units), keys=keys)
    assert len(offsets) == 12 and all(len(o["members"]) == 2 for o in offsets)
    for o in offsets:
        assert abs(o["regional_east_m"] + 0.5) <= 0.13 and abs(o["regional_north_m"] + 0.25) <= 0.13
        assert abs(o["east_m"] + 0.5) <= 0.13 and abs(o["north_m"] + 0.25) <= 0.13
        assert not o["own"], "the regional shift already puts it on its roof"
    back = roofs.snapped(units, offsets)
    for moved, true in zip(back, true_outlines):
        assert moved.symmetric_difference(true).area < 0.08 * true.area
    # units still share their wall exactly
    assert back[0].intersection(back[1]).length == pytest.approx(12.0, abs=1e-6)
    # neighbours=0 turns the regional shift off; each structure is then placed on its own evidence
    alone = roofs.snap_offsets(units, mask, town.origin, RES, sources=["microsoft"] * len(units), neighbours=0)
    assert all(o["regional_east_m"] == 0.0 and o["own"] for o in alone)


def test_a_small_or_roofless_structure_is_left_alone():
    town = Town(160, 160)
    mask = _mask_of(town, [town.box(40, 64, 50, 86)])
    shed = town.box(20, 26, 20, 26)                       # 9 m2
    lot = town.box(90, 120, 30, 70)                       # nothing stands on it
    rim = town.box(2, 30, 100, 150)                       # too near the grid's edge for the search
    small, empty, edge = roofs.snap_offsets([shed, lot, rim], mask, town.origin, RES, sources=["dvrpc"] * 3)
    assert small["why"] == "too small" and not small["moved"]
    assert not empty["moved"] and empty["cover"] == 0.0 and empty["measured_east_m"] is None
    assert edge["why"] == "at the edge of the grid" and not edge["moved"]


# ------------------------------------------------------------------ step 2: keep or drop, the roofed part


def test_roof_evidence_keeps_a_shed_and_drops_a_slab():
    town = Town(140, 160)
    house = town.gable(20, 40, 20, 44)
    shed = town.roof(60, 68, 30, 38, 2.6)                 # 4 x 4 m, one storey
    slab = town.box(80, 120, 20, 80)                      # bare ground
    hedge_lot = town.box(80, 120, 100, 150)
    rng = _rng()
    town.dsm[80:120, 100:150] = GROUND + rng.uniform(0.5, 6, (40, 50))   # shrubs and a tree: ground returns below
    town.low[80:120, 100:150] = GROUND + 0.5
    evidence = roofs.roof_evidence([house, shed, slab, hedge_lot], town.layers(), town.origin, RES)
    assert [e["keep"] for e in evidence] == [True, True, False, False]
    assert evidence[0]["solid"] == 1.0 and evidence[1]["solid"] == 1.0 and evidence[2]["solid"] == 0.0
    assert evidence[1]["cells"] == 64 and evidence[1]["roof_m2"] == 16.0
    assert evidence[3]["solid"] == 0.0, "something stands on it, but nothing solid"


def test_the_solid_share_is_taken_over_the_cells_that_were_measured():
    # A roof that swallowed the pulse on 70 of its 100 cells; of the 30 that returned something, 5 are
    # roof and 25 ground seen beside it. A sixth of what was measured is solid: kept. (Over all the
    # cells it would be a twentieth, under KEEP_MIN_SOLID.)
    town = Town(80, 100)
    outline = town.box(20, 30, 20, 30)
    for grid in (town.dsm, town.ground):
        grid[20:30, 20:27] = np.nan
    town.roof(20, 25, 27, 28, 3.0)
    (e,) = roofs.roof_evidence([outline], town.layers(), town.origin, RES)
    assert e["measured"] == 0.3 and e["empty"] == 0.7 and e["measured"] >= roofs.KEEP_MIN_MEASURED
    assert e["solid"] == pytest.approx(5 / 30, abs=0.001) and e["keep"]
    assert 5 / 100 < roofs.KEEP_MIN_SOLID <= e["solid"]


def test_a_footprint_the_lidar_did_not_measure_is_kept():
    town = Town(100, 120)
    dark = town.box(20, 60, 20, 80)
    for grid in (town.dsm, town.ground):
        grid[20:60, 20:80] = np.nan                        # a roof that swallowed every pulse
    (e,) = roofs.roof_evidence([dark], town.layers(), town.origin, RES)
    assert e["keep"] and e["measured"] == 0.0 and e["empty"] == 1.0


def test_roofed_part_cuts_out_a_courtyard_and_keeps_a_misfit_edge():
    town = Town(140, 160)
    town.roof(20, 80, 20, 100, 9.0)                       # 30 x 40 m
    for grid in (town.dsm, town.ground):
        grid[40:60, 50:70] = GROUND                        # a 10 x 10 m light well: open to the ground
    town.low[40:60, 50:70] = np.nan
    outline = town.box(20, 80, 20, 102)                    # the outline reaches 1 m past the roof on its east side
    L = town.layers()
    plan, surface, info = roofs.roofed_part(outline, L["surface"], L["source"], L["empty"], town.origin, RES,
                                            thick=L["thick"])
    assert info["partial"] and 80 <= info["open_m2"] <= 125
    assert len(plan.interiors) == 1
    hole = Polygon(plan.interiors[0])
    assert hole.symmetric_difference(town.box(40, 60, 50, 70)).area < 30
    assert plan.contains(town.box(20, 80, 100, 102).centroid), "a 1 m strip without roof is the outline's misfit"
    # a courtyard too small to cut is left; so is everything when cutting is off
    untouched, _, off = roofs.roofed_part(outline, L["surface"], L["source"], L["empty"], town.origin, RES,
                                          thick=L["thick"], min_open_m2=float("inf"))
    assert untouched.equals(outline) and not off["partial"] and off["open_m2"] == 0.0


def test_roofed_part_of_bare_ground_is_empty():
    town = Town(80, 100)
    L = town.layers()
    plan, _, info = roofs.roofed_part(town.box(20, 60, 20, 80), L["surface"], L["source"], L["empty"], town.origin, RES)
    assert plan.is_empty and info["partial"] and info["open_m2"] == pytest.approx(600.0)


def _house_under_a_dense_crown(spread):
    """A flat-roofed house whose south-east corner lies under a crown so dense that no pulse
    reached the roof or the yard below: the lowest return is a branch 2 to 5 m above the roof,
    the highest `spread` (lo, hi) metres above that."""
    town = Town(120, 140)
    house = town.roof(30, 60, 30, 70, 7.0)
    rng = _rng(3)
    crown = (slice(50, 72), slice(60, 84))
    town.low[crown] = GROUND + rng.uniform(9, 12, (22, 24))
    town.dsm[crown] = town.low[crown] + rng.uniform(*spread, (22, 24))
    town.ground[crown] = np.nan
    return town, house, crown


def test_a_crown_over_the_corner_of_a_roof_is_taken_off_the_surface():
    town, house, crown = _house_under_a_dense_crown((2.5, 6.0))
    L = town.layers()
    inside = roofs._inside(house, town.origin, RES, town.dsm.shape)
    assert np.nanmax(L["surface"][inside]) > GROUND + 9.0, "the roof surface itself still carries the crown"
    lc = np.full(town.dsm.shape, 5, np.uint8)
    lc[crown] = 3                                          # the land cover maps the crown as tree canopy
    plan, surface, info = roofs.roofed_part(house, L["surface"], L["source"], L["empty"], town.origin, RES,
                                            thick=L["thick"], landcover=lc)
    assert np.nanmax(surface[inside]) <= GROUND + 7.01, "nothing of the crown is left on the roof"
    assert info["tree_m2"] == pytest.approx(25.0, abs=1.0) and np.isnan(surface[50:60, 60:70]).all()
    assert plan.equals(house) and not info["partial"], "the corner is still part of the building"
    # shaping fills the corner from the roof around it
    shaped = roofs.shape_building(plan, surface - np.float32(GROUND), town.origin, RES)
    assert [p["kind"] for p in shaped["parts"]] == ["body"] and shaped["parts"][0]["h"] == pytest.approx(7.0, abs=0.05)
    # without the second return nothing tells the lump from a tower, and it stays
    _, kept, _ = roofs.roofed_part(house, L["surface"], L["source"], L["empty"], town.origin, RES)
    assert np.nanmax(kept[inside]) > GROUND + 9.0


def test_each_sign_of_a_tree_is_enough_with_its_partner():
    # half the cells hold two things, and the patch reaches out over the yard: no land cover needed
    town, house, crown = _house_under_a_dense_crown((0.0, 5.0))
    L = town.layers()
    inside = roofs._inside(house, town.origin, RES, town.dsm.shape)
    assert 0.4 < L["thick"][crown].mean() < 0.8
    _, surface, info = roofs.roofed_part(house, L["surface"], L["source"], L["empty"], town.origin, RES, thick=L["thick"])
    assert np.nanmax(surface[inside]) <= GROUND + 7.01 and info["tree_m2"] > 20
    # a crown no pulse passed at all (one return per cell): the land cover's canopy settles it
    town, house, crown = _house_under_a_dense_crown((0.0, 0.5))
    L = town.layers()
    assert not L["thick"][crown].any()
    lc = np.full(town.dsm.shape, 7, np.uint8)
    _, as_structure, _ = roofs.roofed_part(house, L["surface"], L["source"], L["empty"], town.origin, RES,
                                           thick=L["thick"], landcover=lc)
    assert np.nanmax(as_structure[inside]) > GROUND + 9.0, "rough, solid and mapped as a structure: it stays"
    lc[crown] = 3
    _, as_canopy, _ = roofs.roofed_part(house, L["surface"], L["source"], L["empty"], town.origin, RES,
                                        thick=L["thick"], landcover=lc)
    assert np.nanmax(as_canopy[inside]) <= GROUND + 7.01


def test_a_crown_that_goes_on_past_the_outline_is_known_by_the_highest_return():
    town = Town(120, 140)
    house = town.roof(30, 60, 30, 70, 7.0)
    rng = _rng(4)
    crown = (slice(50, 72), slice(60, 84))                  # a dense evergreen over the south-east corner ...
    height = GROUND + rng.uniform(11, 14, (22, 24))
    town.dsm[crown] = height
    town.low[50:60, 60:70] = height[:10, :10] - 0.3         # ... one return per cell over the roof,
    town.low[60:72, 60:84] = GROUND + 0.4                   # and beside the house the ground shows through it
    town.low[50:60, 70:84] = GROUND + 0.4
    L = town.layers()
    inside = roofs._inside(house, town.origin, RES, town.dsm.shape)
    assert np.isnan(L["surface"][62:70, 62:82]).all(), "no roof surface beside the house"
    assert not L["thick"][50:60, 60:70].any()
    args = (house, L["surface"], L["source"], L["empty"], town.origin, RES)
    _, blind, _ = roofs.roofed_part(*args, thick=L["thick"])
    assert np.nanmax(blind[inside]) > GROUND + 10.0, "one return, no land cover, nothing past the outline: it stays"
    _, seen, info = roofs.roofed_part(*args, thick=L["thick"], top=L["top"])
    assert np.nanmax(seen[inside]) <= GROUND + 7.01 and info["tree_m2"] == pytest.approx(25.0, abs=1.5)
    # a rough tower on the same corner has a wall beside it, and then the ground: it stays
    tower = Town(120, 140)
    hall = tower.roof(30, 60, 30, 70, 7.0)
    tower.roof(50, 60, 60, 70, 7.0 + rng.uniform(4, 7, (10, 10)))
    T = tower.layers()
    _, kept, info = roofs.roofed_part(hall, T["surface"], T["source"], T["empty"], tower.origin, RES,
                                      thick=T["thick"], top=T["top"])
    assert info["tree_m2"] == 0.0 and np.nanmin(kept[50:60, 60:70]) >= GROUND + 10.9


def test_a_tower_inside_its_outline_is_not_taken_for_a_tree():
    town = Town(120, 140)
    hall = town.roof(30, 70, 30, 90, 6.0)
    rng = _rng(5)
    town.roof(40, 52, 40, 52, 6.0 + rng.uniform(8, 16, (12, 12)))   # a steeple: rough, one surface, 6 x 6 m
    L = town.layers()
    lc = np.full(town.dsm.shape, 7, np.uint8)
    _, surface, info = roofs.roofed_part(hall, L["surface"], L["source"], L["empty"], town.origin, RES,
                                         thick=L["thick"], landcover=lc)
    assert info["tree_m2"] == 0.0
    assert np.isfinite(surface[40:52, 40:52]).all() and surface[40:52, 40:52].min() >= GROUND + 13.9


# ------------------------------------------------------------------ a crown, and no roof
#
# The review's finding RG-01 (repro_RG01_crown_as_building.py): an outline on bare ground under a dense
# evergreen was kept and drawn as a building of the crown's height, because the crown is solid and the
# tree test needs a smooth roof under the same outline to compare with.


def _evergreen(town, row, col, radius_m=5.0, height_m=9.0, seed=1, rough=0.6):
    """A dense evergreen about cell (row, col): a dome that no pulse gets through (no ground return
    under it, one return per cell), rough by `rough` metres either way. Returns its cells (bool)."""
    rng = _rng(seed)
    rr, cc = np.mgrid[0:town.rows, 0:town.cols]
    d = np.hypot(rr - row, cc - col) * RES
    crown = d <= radius_m
    height = height_m * np.sqrt(np.clip(1 - (d / (radius_m * 1.1)) ** 2, 0, 1)) + rng.uniform(-rough, rough, d.shape)
    town.dsm[crown] = town.ground[crown] + height[crown]
    town.low[crown] = town.dsm[crown] - rng.uniform(0.0, 0.4, int(crown.sum()))
    town.ground[crown] = np.nan
    return crown


def _garden_with_a_crown(origin=None):
    """(town, outline, crown cells, land cover): a 5 x 6 m outline, where a shed once stood or never
    did, on bare ground under a 9 m evergreen that the land cover maps as tree canopy."""
    town = Town(120, 120, origin=origin)
    crown = _evergreen(town, 60, 60)
    lc = np.full(town.dsm.shape, 5, np.uint8)               # low vegetation
    lc[crown] = 3                                           # tree canopy
    return town, town.box(54, 66, 55, 65), crown, lc


def test_an_outline_under_nothing_but_a_crown_is_a_tree_and_not_a_building():
    town, outline, crown, lc = _garden_with_a_crown(origin=(-812.0, 431.5))
    items = [{"id": 1, "geom": outline, "source": "dvrpc", "group": None}]
    layers = town.layers()
    inside = roofs._inside(outline, town.origin, RES, town.dsm.shape)
    assert np.isfinite(layers["surface"][inside]).all(), "solid all over: the crown lets no pulse through"
    assert (layers["source"][inside] == roofs.SRC_ROUGH).mean() > 0.7, "and rough: no plane fits it"

    def built(landcover, **options):
        return roofs.build(items, layers, town.ground, town.origin, RES, landcover=landcover,
                           options={"snap": False, "add": False, **options})

    result = built(lc)
    assert result["buildings"] == [], "a tree crown over an empty outline is no building"
    (gone,) = result["dropped"]
    assert gone["id"] == 1 and gone["why"] == "a tree, no roof" and gone["solid"] == 1.0
    # what the land cover calls a structure is a rough roof (a steeple, roof equipment, a dark roof), and stays
    (kept,) = built(np.full(town.dsm.shape, 7, np.uint8))["buildings"]
    assert kept["top_m"] > 7.0 and built(np.full(town.dsm.shape, 7, np.uint8))["dropped"] == []
    # canopy over a structure (class 10) is a structure too
    assert len(built(np.where(lc == 3, 10, lc).astype(np.uint8))["buildings"]) == 1
    # without land cover nothing says it is a tree, and with dropping switched off nothing is dropped
    assert len(built(None)["buildings"]) == 1
    assert len(built(lc, drop=False)["buildings"]) == 1


def test_roof_evidence_tells_a_crown_from_a_roof_under_a_crown():
    town, outline, crown, lc = _garden_with_a_crown()
    shed = town.roof(20, 30, 20, 32, 2.8)                   # a real shed of 5 x 6 m ...
    town.dsm[16:34, 16:36] += _rng(2).uniform(3, 8, (18, 20)).astype(np.float32)   # ... under bare branches
    lc[14:36, 14:38] = 3                                    # (leaf-on, the land cover sees the crown and no shed)
    dark = town.box(90, 110, 20, 60)                        # a dark roof: no return but along one rough edge
    for grid in (town.dsm, town.ground):
        grid[90:110, 20:60] = np.nan
    town.low[90:93, 20:60] = town.dsm[90:93, 20:60] = GROUND + 5.0 + _rng(4).uniform(0, 3, (3, 40))
    lc[88:112, 18:62] = 3
    layers = town.layers()
    tree, roofed, unseen = roofs.roof_evidence([outline, shed, dark], layers, town.origin, RES, landcover=lc)
    assert tree["keep"] and tree["crown"], "solid, so there is evidence; but the evidence is a tree's"
    assert tree["smooth"] < 0.3 and tree["canopy"] == 1.0 and tree["structure"] == 0.0
    assert roofed["keep"] and not roofed["crown"] and roofed["smooth"] > 0.9 and roofed["canopy"] == 1.0, \
        "a smooth roof shows through the branches: a building, whatever the land cover saw in summer"
    assert unseen["keep"] and not unseen["crown"] and unseen["empty"] > 0.8, \
        "the cells without a return may be roof: a rough edge under canopy does not make the rest a tree"
    assert unseen["smooth"] < 0.3, "(though the cells that were measured are as rough as a crown)"
    # without land cover no footprint is a crown, and the shares are unknown
    for e in roofs.roof_evidence([outline, shed, dark], layers, town.origin, RES):
        assert e["keep"] and not e["crown"] and e["canopy"] is None and e["structure"] is None
    # a crown mapped half as canopy and half as lawn is not sure enough
    half = lc.copy()
    half[:, 60:] = np.where(half[:, 60:] == 3, 5, half[:, 60:])
    (unsure,) = roofs.roof_evidence([outline], layers, town.origin, RES, landcover=half)
    assert 0.3 < unsure["canopy"] < 0.7 and not unsure["crown"]


# ------------------------------------------------------------------ step 4: missed roofs


def _is_rectilinear(poly, tol_deg=1.0):
    xy = np.asarray(poly.exterior.coords)
    d = np.diff(xy, axis=0)
    d = d[np.hypot(d[:, 0], d[:, 1]) > 0.05]
    angles = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 90.0
    spread = np.minimum(np.abs(angles - angles[0]), 90.0 - np.abs(angles - angles[0]))
    return bool(np.all(spread < tol_deg))


def test_squared_gives_right_angles():
    rect = roofs.squared(box(0, 0, 9.5, 6).buffer(0.2), RES)
    assert len(rect.exterior.coords) == 5 and rect.area == pytest.approx(box(0, 0, 9.5, 6).buffer(0.2).area, rel=1e-6)
    from shapely.affinity import rotate

    ell = box(0, 0, 12, 5).union(box(0, 0, 5, 11))         # an L, turned 30 degrees
    turned = rotate(ell, 30, origin=(0, 0))
    out = roofs.squared(turned.buffer(0.3).simplify(0.2), RES)
    assert out.geom_type == "Polygon" and _is_rectilinear(out)
    assert out.symmetric_difference(turned).area < 0.2 * turned.area
    assert 6 <= len(out.exterior.coords) - 1 <= 10, "an L has six corners; a notch or two may stay"
    assert roofs.axis_angle(turned) == pytest.approx(30.0, abs=0.5)
    assert roofs.axis_angle(box(0, 0, 3, 8)) == pytest.approx(0.0, abs=1e-6)


def test_a_roof_without_a_footprint_is_added_with_square_corners():
    town = Town(160, 200)
    house = town.gable(20, 40, 20, 44)
    town.roof(80, 110, 60, 100, 6.5)                       # 15 x 20 m, no footprint
    lc = np.full(town.dsm.shape, 5, np.uint8)
    added, rejected = roofs.missed_roofs(town.layers(), town.origin, [house], RES, landcover=lc)
    assert rejected == [] and len(added) == 1
    piece = added[0]
    assert piece["area_m2"] == pytest.approx(300.0, abs=1.0) and piece["height_m"] == pytest.approx(6.5, abs=0.05)
    assert piece["geom"].symmetric_difference(town.box(80, 110, 60, 100)).area < 25
    assert len(piece["geom"].exterior.coords) == 5 and _is_rectilinear(piece["geom"])
    assert piece["new_since_photo"] and piece["lc_structure"] == 0.0 and not piece["attached"]
    lc[80:110, 60:100] = 7                                  # the land cover shows it, but a free-standing roof of
    (known,), _ = roofs.missed_roofs(town.layers(), town.origin, [house], RES, landcover=lc)   # 300 m2 is new all the same
    assert known["new_since_photo"] and known["lc_structure"] == 1.0
    (bare,), _ = roofs.missed_roofs(town.layers(), town.origin, [house], RES)
    assert bare["lc_structure"] is None and bare["new_since_photo"]
    # the house has its footprint: nothing is added for it, and nothing at all once the piece has one too
    assert roofs.missed_roofs(town.layers(), town.origin, [house, town.box(80, 110, 60, 100)], RES) == ([], [])
    # outside the region nothing is looked at
    assert roofs.missed_roofs(town.layers(), town.origin, [house], RES, region=town.box(0, 60, 0, 200)) == ([], [])


def test_an_extension_is_added_against_its_building():
    town = Town(140, 160)
    town.roof(30, 60, 30, 70, 7.0)
    town.roof(30, 60, 70, 100, 4.0)                        # a lower wing of 15 x 15 m the footprint leaves out
    house = town.box(30, 60, 30, 70)
    (wing,), _ = roofs.missed_roofs(town.layers(), town.origin, [house], RES)
    assert wing["attached"] and wing["area_m2"] == pytest.approx(225.0, abs=1.0)
    assert not wing["new_since_photo"], "without land cover nothing says an extension is new"
    lc = np.full(town.dsm.shape, 7, np.uint8)
    lc[30:60, 70:100] = 5
    assert roofs.missed_roofs(town.layers(), town.origin, [house], RES, landcover=lc)[0][0]["new_since_photo"]
    assert wing["geom"].intersection(house).area < 1e-6, "it never overlaps a footprint"
    assert wing["geom"].distance(house) < 0.3
    assert wing["geom"].symmetric_difference(town.box(30, 60, 70, 100)).area < 30


def test_bridges_vehicles_hedges_and_small_low_things_are_not_buildings():
    town = Town(200, 300)
    town.roof(20, 44, 20, 120, 6.0)                        # a bridge deck: 12 x 50 m over a road
    road = LineString([(0, (200 - 32) * RES), (150, (200 - 32) * RES)])
    town.roof(70, 76, 30, 60, 3.0)                         # a bus: 3 x 15 m
    town.roof(100, 110, 30, 100, 3.5)                      # a clipped hedge: 5 x 35 m
    town.roof(130, 140, 30, 42, 2.6)                       # a box van: 5 x 6 m
    town.roof(160, 190, 30, 70, 5.0)                       # a building: 15 x 20 m
    lc = np.full(town.dsm.shape, 5, np.uint8)
    added, rejected = roofs.missed_roofs(town.layers(), town.origin, [], RES, landcover=lc,
                                         exclude=roofs.barriers([road]))
    assert [round(a["area_m2"]) for a in added] == [300]
    assert sorted(r["why"] for r in rejected) == ["hedge", "narrow", "on a road or railway", "small and low"]
    by_why = {r["why"]: r for r in rejected}
    assert by_why["on a road or railway"]["on_barrier"] > 0.5 and by_why["narrow"]["width_m"] < 4.0
    # where the land cover shows a structure, the long low piece is a shed row and the small one a garage
    lc[100:110, 30:100] = 7
    lc[130:140, 30:42] = 7
    added, rejected = roofs.missed_roofs(town.layers(), town.origin, [], RES, landcover=lc,
                                         exclude=roofs.barriers([road]))
    assert sorted(round(a["area_m2"]) for a in added) == [30, 175, 300]
    assert sorted(r["why"] for r in rejected) == ["narrow", "on a road or railway"]


def test_a_dome_is_not_a_roof_but_a_pyramid_is():
    rows, cols = np.mgrid[0:20, 0:20]
    dist = np.hypot(rows - 9.5, cols - 9.5) * RES
    dome = (9.0 - dist ** 2 / 6.0).astype(np.float32)       # the crown of a dense evergreen, 10 m across
    pyramid = (9.0 - 0.6 * np.maximum(np.abs(rows - 9.5), np.abs(cols - 9.5)) * RES).astype(np.float32)
    everywhere = np.ones((20, 20), bool)
    assert roofs.plane_share(dome, everywhere) < roofs.ADD_MIN_PLANE_SHARE
    assert roofs.plane_share(pyramid, everywhere) > roofs.ADD_MIN_PLANE_SHARE
    assert roofs.plane_share(np.full((20, 20), 5.0, np.float32), everywhere) == 1.0
    town = Town(120, 160)
    town.roof(30, 50, 30, 50, dome)
    town.roof(30, 50, 90, 110, pyramid)
    added, rejected = roofs.missed_roofs(town.layers(), town.origin, [], RES)
    assert len(added) == 1 and added[0]["e"] > 40
    assert [r["why"] for r in rejected] == ["not planar"]


def test_crown_tops_are_rejected_each_by_its_own_sign():
    town = Town(200, 260)
    # a hedge top with a twig sticking up every 2 m: 12 x 12 m at 5 m. Solid, level, but under half its
    # cells lie on a plane themselves
    rows, cols = np.mgrid[0:24, 0:24]
    town.roof(20, 44, 20, 44, 5.0 + np.where((rows % 4 == 0) & (cols % 4 == 0), 0.7, 0.0))
    # the smooth patches of a crown: 12 x 12 m at 6 m, the ground showing through a hole of 1.5 m every 4 m
    town.roof(20, 44, 80, 104, 6.0)
    for r in range(22, 44, 8):
        for c in range(82, 104, 8):
            town.dsm[r:r + 3, c:c + 3] = town.ground[r:r + 3, c:c + 3] = GROUND
            town.low[r:r + 3, c:c + 3] = np.nan
    # the flat top of a conifer: 5.5 x 5.5 m, 15 m up
    town.roof(20, 31, 140, 151, 15.0)
    # and a house of 12 x 20 m
    town.roof(100, 124, 20, 60, 6.0)
    added, rejected = roofs.missed_roofs(town.layers(), town.origin, [], RES)
    assert [round(a["area_m2"]) for a in added] == [240]
    by_why = {r["why"]: r for r in rejected}
    assert sorted(by_why) == ["not smooth", "ragged", "tall for its size"]
    hedge, lace, top = by_why["not smooth"], by_why["ragged"], by_why["tall for its size"]
    assert hedge["core"] < roofs.ADD_MIN_CORE <= lace["core"] and hedge["fill"] >= roofs.ADD_MIN_FILL, \
        "the hedge fails on smoothness alone"
    assert lace["fill"] < roofs.ADD_MIN_FILL <= top["fill"] and lace["width_m"] >= roofs.ADD_MIN_WIDTH_M
    assert top["core"] >= roofs.ADD_MIN_CORE and top["height_m"] > roofs.ADD_MAX_ASPECT * np.sqrt(top["area_m2"])
    assert added[0]["height_m"] < roofs.ADD_MAX_ASPECT * np.sqrt(added[0]["area_m2"])


def _conifer(town, r0, c0, n=13, top=7.0, slope=1.2):
    """A dense conifer over cells [r0:r0 + n, c0:c0 + n]: four smooth faces rising `slope` metres per
    metre to `top` metres. To the LiDAR alone it is a shed with a pyramid roof (Media's four: 28 to
    38 m2, 0.53 to 0.64 of their cells smooth, 0.54 to 0.72 on their two best planes)."""
    rows, cols = np.mgrid[0:n, 0:n]
    middle = (n - 1) / 2
    return town.roof(r0, r0 + n, c0, c0 + n, top - slope * np.maximum(np.abs(rows - middle), np.abs(cols - middle)) * RES)


def _lot_with_a_conifer():
    """(town, house, winter NDVI): a house with an extension the footprint leaves out, a conifer and a
    shed of the conifer's very shape in its garden, and next door a house of 9 x 10 m built since the
    photo where evergreens stood. In the photo the conifer, the wood next door and a bough over the
    extension are green."""
    town = Town(160, 240)
    house = town.roof(20, 50, 20, 60, 7.0)
    town.roof(20, 50, 60, 84, 4.0)                          # the extension: 12 x 15 m
    _conifer(town, 90, 30)
    _conifer(town, 90, 100)                                 # the shed
    town.roof(100, 118, 160, 180, 6.5)                      # the new house: 90 m2
    ndvi = np.full(town.dsm.shape, 0.04, np.float32)        # roofs and pavement in January
    ndvi[86:107, 26:47] = 0.62                              # the conifer
    ndvi[90:130, 150:190] = 0.58                            # the wood that stood where the new house is
    ndvi[20:50, 60:84] = 0.6                                # the bough over the extension
    return town, house, ndvi


def test_a_small_free_standing_piece_that_is_green_in_the_winter_photo_is_an_evergreen():
    town, house, ndvi = _lot_with_a_conifer()
    layers = town.layers()
    blind, none = roofs.missed_roofs(layers, town.origin, [house], RES)
    assert none == [] and sorted(round(a["area_m2"]) for a in blind) == [41, 41, 90, 180], \
        "to the LiDAR the conifer is a shed: smooth, solid, on four planes"
    assert all(a["ndvi"] is None for a in blind)
    added, rejected = roofs.missed_roofs(layers, town.origin, [house], RES, ndvi=ndvi)
    (tree,) = rejected
    assert tree["why"] == "evergreen" and tree["ndvi"] == pytest.approx(0.62, abs=0.01) and tree["e"] < 30
    assert tree["core"] >= roofs.ADD_MIN_CORE and tree["plane_share"] >= roofs.ADD_MIN_PLANE_SHARE and not tree["attached"]
    assert sorted(round(a["area_m2"]) for a in added) == [41, 90, 180]
    by_size = {round(a["area_m2"]): a for a in added}
    assert by_size[41]["ndvi"] == pytest.approx(0.04, abs=0.01) and by_size[41]["e"] > 40, "the shed is grey in the photo"
    assert by_size[90]["ndvi"] == pytest.approx(0.58, abs=0.01) and not by_size[90]["attached"], \
        "a house of 90 m2 on a lot that was green is a new house: a single crown that passes for a roof is small"
    assert by_size[180]["ndvi"] == pytest.approx(0.6, abs=0.01) and by_size[180]["attached"], \
        "what stands against a building is its extension, whatever hangs over it"
    # a photo that says nothing there (no data) leaves the LiDAR's word
    unknown = np.full_like(ndvi, np.nan)
    assert len(roofs.missed_roofs(layers, town.origin, [house], RES, ndvi=unknown)[0]) == 4
    # just under the limit it stays
    pale = np.where(ndvi > 0.61, roofs.ADD_CROWN_NDVI - 0.02, ndvi).astype(np.float32)
    assert len(roofs.missed_roofs(layers, town.origin, [house], RES, ndvi=pale)[0]) == 4
    # a bough over one corner of the shed does not make the shed a tree: the median of its cells counts
    bough = ndvi.copy()
    bough[90:96, 100:106] = 0.7
    with_bough, _ = roofs.missed_roofs(layers, town.origin, [house], RES, ndvi=bough)
    assert sorted(round(a["area_m2"]) for a in with_bough) == [41, 90, 180]
    assert max(a["ndvi"] for a in with_bough if round(a["area_m2"]) == 41) < 0.1


def _street_of_added_roofs():
    """(town, house, land cover, winter NDVI, {name: point}): a house with its footprint and ten roofs
    without one, each flat at 5 m. What the land cover (summer) and the photo (winter) show of them:
      garage      6 x 8 m under a crown: canopy in summer, a roof through bare branches in winter
      wooded      9 x 10 m built since the photo on a wooded lot: canopy, green in winter too
      terrace     12 x 15 m against the house: a deck the land cover calls pavement but for an eighth
                  of it that it knows as a structure, grey in the photo
      stalls      16 x 8 m against the house, built since on a car park: pavement to the land cover
                  and no structure anywhere on it, grey in the photo
      wing        10 x 12 m against the house, built since on its lawn: lawn in both
      shed        6 x 8 m the land cover knows for a structure
      hall        15 x 20 m the land cover knows, standing free: the houses built between the photo and
                  the land cover look like this
      half        6 x 10 m: two fifths under a crown, a third a structure, the rest mapped as lawn
      site        12 x 16 m against the house, where the land cover saw the bare soil of a building site
      cover       6 x 10 m: two fifths canopy over a structure (a structure the land cover knows), the
                  rest mapped as lawn"""
    town = Town(200, 320)
    house = town.roof(20, 50, 100, 140, 7.0)
    lc = np.full(town.dsm.shape, 5, np.uint8)               # lawn
    ndvi = np.full(town.dsm.shape, 0.30, np.float32)        # a lawn in January
    lc[20:50, 100:140], ndvi[20:50, 100:140] = 7, 0.04
    spots = {}

    def put(name, r0, r1, c0, c1, classes, green):
        town.roof(r0, r1, c0, c1, 5.0)
        lc[r0:r1, c0:c1] = classes
        ndvi[r0:r1, c0:c1] = green
        spots[name] = town.box(r0, r1, c0, c1).centroid

    put("garage", 100, 112, 20, 36, 3, 0.15)
    put("wooded", 100, 118, 60, 80, 3, 0.45)
    put("terrace", 20, 50, 140, 164, 8, 0.07)
    lc[20:50, 140:143] = 7                                  # the land cover knows an eighth of the deck
    put("stalls", 4, 20, 104, 136, 8, 0.05)
    put("wing", 20, 44, 80, 100, 5, 0.40)
    put("shed", 100, 112, 120, 136, 7, 0.04)
    put("hall", 130, 160, 200, 240, 7, 0.05)
    put("half", 140, 152, 20, 40, 7, 0.10)
    lc[140:152, 20:28] = 3                                  # the west two fifths of "half" under a crown,
    lc[140:152, 35:40] = 5                                  # the east quarter mapped as lawn: 35 % structure
    put("site", 50, 74, 104, 136, 6, 0.08)                  # against the house, on the bare soil of a building site
    put("cover", 170, 182, 20, 40, 5, 0.10)                 # two fifths canopy over a structure, the rest lawn
    lc[170:182, 20:28] = 10
    return town, house, lc, ndvi, spots


def _flags(added, spots):
    """{name: new_since_photo} of the added pieces, by the place each stands at."""
    out = {}
    for name, point in spots.items():
        (piece,) = [a for a in added if a["geom"].buffer(1.0).contains(point)]
        out[name] = piece["new_since_photo"]
    return out


def test_the_new_flag_asks_the_winter_photo_where_a_crown_hid_the_roof_or_the_piece_is_an_extension():
    town, house, lc, ndvi, spots = _street_of_added_roofs()
    layers = town.layers()
    today, none = roofs.missed_roofs(layers, town.origin, [house], RES, landcover=lc)
    assert none == [] and len(today) == 10
    assert _flags(today, spots) == {"garage": True, "wooded": True, "terrace": True, "stalls": True, "wing": True,
                                    "shed": False, "hall": True, "half": True, "site": True, "cover": True}, \
        "the land cover alone: all but the shed are new"
    added, _ = roofs.missed_roofs(layers, town.origin, [house], RES, landcover=lc, ndvi=ndvi)
    assert _flags(added, spots) == {
        "garage": False,    # a roof showed through the bare branches: it is in the photo
        "wooded": True,     # green under the branches: the wood that stood there
        "terrace": False,   # against its building and grey in the photo: it was there, whatever the land cover calls it
        "stalls": True,     # ... but 128 m2 with no structure at all: a car park is grey in the photo too
        "wing": True,       # against its building, on what was lawn
        "shed": False,
        "hall": True,       # the land cover's word does not clear a large free-standing roof (ADD_NEW_FREE_M2)
        "half": False,      # of the cells the land cover could see, more than half are structure
        "site": True,       # against its building, but on what was bare soil: a building site, whatever the photo shows
        "cover": True,      # canopy over a structure hides nothing: two fifths structure, the rest lawn
    }
    by_name = {name: next(a for a in added if a["geom"].buffer(1.0).contains(p)) for name, p in spots.items()}
    assert by_name["garage"]["lc_canopy"] == 1.0 and by_name["garage"]["lc_structure"] == 0.0
    assert by_name["wing"]["lc_ground"] == 1.0 and by_name["terrace"]["lc_ground"] == 0.0
    assert by_name["site"]["lc_ground"] == 1.0 and by_name["site"]["attached"] and by_name["site"]["ndvi"] < 0.1
    assert by_name["cover"]["lc_canopy"] == 0.0 and by_name["cover"]["lc_structure"] == pytest.approx(0.4, abs=0.02)
    assert by_name["half"]["lc_canopy"] == pytest.approx(0.4, abs=0.02)
    assert by_name["half"]["lc_structure"] == pytest.approx(0.35, abs=0.02)
    assert by_name["terrace"]["attached"] and by_name["wing"]["attached"] and not by_name["garage"]["attached"]
    assert by_name["terrace"]["lc_structure"] == pytest.approx(0.125, abs=0.01) and by_name["terrace"]["area_m2"] == 180.0
    assert by_name["stalls"]["attached"] and by_name["stalls"]["lc_structure"] == 0.0 and by_name["stalls"]["area_m2"] == 128.0
    assert by_name["stalls"]["lc_ground"] == 0.0 and by_name["stalls"]["ndvi"] < 0.1, "(nothing else speaks for it)"
    # where the photo has no data the land cover's word stands, as before
    blank = roofs.missed_roofs(layers, town.origin, [house], RES, landcover=lc, ndvi=np.full_like(ndvi, np.nan))[0]
    assert _flags(blank, spots) == _flags(today, spots)
    # the limit: at 0.3 a lawn was there
    lawn = np.where(ndvi == np.float32(0.15), roofs.ADD_NEW_NDVI + 0.01, ndvi).astype(np.float32)
    assert _flags(roofs.missed_roofs(layers, town.origin, [house], RES, landcover=lc, ndvi=lawn)[0], spots)["garage"]
    # without land cover the photo alone clears nothing and flags nothing (only the large free-standing roof)
    bare = roofs.missed_roofs(layers, town.origin, [house], RES, ndvi=ndvi)[0]
    assert _flags(bare, spots) == _flags(roofs.missed_roofs(layers, town.origin, [house], RES)[0], spots)
    assert [name for name, new in _flags(bare, spots).items() if new] == ["hall"]


def test_new_since_photo_weighs_the_land_cover_and_the_winter_photo():
    new = roofs.new_since_photo
    # the land cover alone, as before: the structure share, and the size of a free-standing roof
    assert new(0.2, False, 40.0) and not new(0.8, False, 40.0)
    assert new(0.8, False, 150.0) and not new(0.8, True, 150.0), "large and free-standing, whatever the land cover says"
    assert not new(None, True, 40.0) and new(None, False, 150.0), "no land cover: only the size speaks"
    assert new(0.2, True, 40.0, hidden=0.0, ground=0.1), "without the photo's band the new signs are not used"
    # ... and NaN is "unknown" like None: where the photo has no data the rule is the one of before
    nan = float("nan")
    assert new(0.0, False, 30.0, 0.9, 0.0, nan) and new(0.0, False, 30.0, 0.9, 0.0, None), "under a crown, no photo"
    assert new(0.1, True, 60.0, hidden=0.0, ground=0.3, ndvi=nan) and new(0.1, True, 60.0, hidden=0.0, ground=0.3)
    assert not new(0.8, False, 40.0, hidden=0.1, ground=0.0, ndvi=nan) and new(0.8, False, 150.0, hidden=0.1, ground=0.0, ndvi=nan)
    assert new(0.2, True, 40.0, hidden=0.0, ground=0.1, ndvi=np.float32("nan"))
    # canopy over half of it: the land cover saw the crown, and the photo decides alone
    assert not new(0.0, False, 40.0, hidden=1.0, ground=0.0, ndvi=0.18), "a roof through bare branches"
    assert new(0.0, False, 40.0, hidden=1.0, ground=0.0, ndvi=0.45)
    assert new(0.0, False, 40.0, hidden=0.5, ground=0.5, ndvi=roofs.ADD_NEW_NDVI)
    assert not new(0.2, False, 150.0, hidden=0.6, ground=0.2, ndvi=0.2), "... also of a large one: it is in the photo"
    # what the land cover knows for a structure is never flagged by the photo (branches are green in it)
    assert not new(0.9, False, 40.0, hidden=0.05, ground=0.0, ndvi=0.4)
    assert not new(0.6, True, 60.0, hidden=0.3, ground=0.1, ndvi=0.4)
    assert not new(0.5, False, 40.0, hidden=0.5, ground=0.0, ndvi=0.4), "canopy over a structure is a structure"
    # free-standing and seen: the structure share over the cells the land cover could see
    assert not new(0.35, False, 40.0, hidden=0.4, ground=0.25, ndvi=0.1)
    assert new(0.25, False, 40.0, hidden=0.4, ground=0.35, ndvi=0.1)
    assert new(0.9, False, 150.0, hidden=0.0, ground=0.0, ndvi=0.05), "the size still speaks"
    # against a footprint building: new where open ground was, or vegetation
    assert new(0.0, True, 60.0, hidden=0.0, ground=0.9, ndvi=0.22), "a wing on a lawn that was dormant in January"
    assert new(0.0, True, 60.0, hidden=0.0, ground=0.95, ndvi=0.08), "... or on the bare soil of a building site"
    assert not new(0.1, True, 60.0, hidden=0.0, ground=0.3, ndvi=0.07), "a deck: pavement to the land cover"
    assert not new(0.09, True, 800.0, hidden=0.0, ground=0.28, ndvi=0.07), "however large"
    assert new(0.1, True, 60.0, hidden=0.0, ground=0.1, ndvi=0.4), "pavement by summer 2022, green in the photo"
    assert new(0.0, True, 60.0, hidden=0.4, ground=0.35, ndvi=0.25), "over the cells the land cover could see"
    assert not new(0.0, True, 60.0, hidden=0.4, ground=0.25, ndvi=0.25)
    # A piece of a building's size on which the land cover shows no structure at all stays new, whatever
    # the photo's band says and attached or not: pavement and a bare wood floor are as grey as a roof.
    # (Media's five, as measured: two car parks, two wooded lots, a yard)
    assert new(0.01, True, 236.2, hidden=0.0, ground=0.37, ndvi=-0.008), "a car park with marked stalls"
    assert new(0.01, True, 136.8, hidden=0.0, ground=0.0, ndvi=-0.011), "a car park with two cars"
    assert new(0.0, True, 195.5, hidden=0.99, ground=0.01, ndvi=0.261), "a house on a bare wooded lot"
    assert new(0.0, False, 125.2, hidden=1.0, ground=0.0, ndvi=0.205), "woodland floor"
    assert new(0.0, True, 100.5, hidden=0.78, ground=0.22, ndvi=0.162)
    assert new(0.0, True, 800.0, hidden=0.0, ground=0.28, ndvi=0.07), "however large"
    # ... but not a smaller one, nor one of which the land cover knows a twentieth as a structure
    assert not new(0.0, False, 81.8, hidden=1.0, ground=0.0, ndvi=0.116), "a garage under trees"
    assert not new(0.04, True, 68.8, hidden=0.0, ground=0.13, ndvi=0.0), "a low roof against its building"
    assert not new(0.0, True, roofs.ADD_NEW_FREE_M2 - 0.5, hidden=0.0, ground=0.2, ndvi=0.05)
    assert new(0.0, True, roofs.ADD_NEW_FREE_M2, hidden=0.0, ground=0.2, ndvi=0.05)
    assert roofs.ADD_NEW_NO_STRUCTURE == 0.05
    assert not new(0.05, True, 102.0, hidden=0.72, ground=0.23, ndvi=0.25), "0.05 is a structure seen"
    assert not new(0.08, True, 125.5, hidden=0.34, ground=0.04, ndvi=0.297), "half a house whose footprint is too small"
    assert not new(0.12, True, 789.0, hidden=0.0, ground=0.25, ndvi=0.07), "a deck with a pool: 12 % structure"


def test_build_takes_the_winter_photo_and_leaves_the_evergreen_out():
    town, house, ndvi = _lot_with_a_conifer()
    items = [{"id": 5, "geom": house, "source": "microsoft", "group": None}]
    layers = town.layers()
    today = roofs.build(items, layers, town.ground, town.origin, RES, options={"snap": False})
    assert len(today["buildings"]) == 5 and today["rejected"] == []
    result = roofs.build(items, layers, town.ground, town.origin, RES, ndvi=ndvi, options={"snap": False})
    assert len(result["buildings"]) == 4 and [r["why"] for r in result["rejected"]] == ["evergreen"]
    assert sorted(round(a["area_m2"]) for a in result["added"]) == [41, 90, 180]
    assert all(a["ndvi"] is not None for a in result["added"])
    json.dumps(_json_ready(result))
    with pytest.raises(ValueError, match="ndvi"):
        roofs.build(items, layers, town.ground, town.origin, RES, ndvi=ndvi[:, :-1], options={"snap": False})


def _corners(geom):
    return sum(len(g.exterior.coords) - 1 + sum(len(r.coords) - 1 for r in g.interiors)
               for g in getattr(geom, "geoms", [geom]))


def _iou(a, b):
    return a.intersection(b).area / a.union(b).area


def _square_to(geom, angle_deg, tol_deg=1.0, min_m=0.05):
    """Every edge of an outline (of `min_m` or more) runs along one of the two axes at `angle_deg`."""
    xy = np.asarray(geom.exterior.coords)
    d = np.diff(xy, axis=0)
    d = d[np.hypot(d[:, 0], d[:, 1]) > min_m]
    off = (np.degrees(np.arctan2(d[:, 1], d[:, 0])) - angle_deg) % 90.0
    return bool(np.all(np.minimum(off, 90.0 - off) < tol_deg))


def _cell_outline(geom, origin=FAR, shape=(120, 120)):
    """The outline of the cells whose centre lies inside a geometry: what the roof mask shows of it."""
    mask = roofs._inside(geom, origin, RES, shape)
    return shapely.union_all(roofs._mask_polygons(mask, origin, RES))


@pytest.mark.parametrize("angle", (0, 9, 23, 45, 62))
def test_straight_walls_redraws_a_cell_outline_with_right_angles(angle):
    centre = (FAR[0] + 30.0, FAR[1] - 30.0)
    ell = _turned(box(-6, -5, 6, 0).union(box(-6, -5, -1, 6)), angle, centre)      # an L of 12 x 11 m, 90 m2
    cells = _cell_outline(ell)
    assert _corners(cells) > 20 or angle == 0, "the grid's steps"
    got = roofs.straight_walls(cells, angle)
    assert got.geom_type == "Polygon" and _corners(got) == 6 and _square_to(got, angle)
    assert _iou(got, ell) > 0.9 and got.area == pytest.approx(90.0, rel=0.04), "the walls lie where the cells' steps do"
    # A jog of half a metre is the grid's, and goes; a wing of 4 by 3 m is the building's, and stays
    notched = ell.difference(_turned(box(2, -0.5, 4, 0), angle, centre))
    assert _corners(roofs.straight_walls(_cell_outline(notched), angle)) == 6
    winged = ell.union(_turned(box(2, 0, 6, 3), angle, centre))
    got = roofs.straight_walls(_cell_outline(winged), angle)
    assert _corners(got) == 8 and _square_to(got, angle) and _iou(got, winged) > 0.9
    # On axes that are not the building's nothing is squared, but every wall is still one straight line
    askew = roofs.straight_walls(cells, angle + 25.0)
    assert askew.is_valid and _corners(askew) <= 8 and _iou(askew, ell) > 0.85
    assert not _square_to(askew, angle + 25.0)


def test_straight_walls_keeps_a_canted_wall_and_a_courtyard():
    centre = (FAR[0] + 30.0, FAR[1] - 30.0)
    # a hall of 16 x 10 m with one corner cut off at 45 degrees (a 4 m chamfer), turned 15 degrees
    hall = _turned(Polygon([(-8, -5), (8, -5), (8, 1), (4, 5), (-8, 5)]), 15, centre)
    got = roofs.straight_walls(_cell_outline(hall), 15)
    assert _corners(got) == 5 and _iou(got, hall) > 0.93, "four walls on the axes and the canted one between its ends"
    # a ring with a courtyard of 6 x 4 m: the hole is redrawn too
    ring = _turned(box(-9, -7, 9, 7).difference(box(-3, -2, 3, 2)), 15, centre)
    got = roofs.straight_walls(_cell_outline(ring), 15)
    assert len(got.interiors) == 1 and _corners(got) == 8 and _iou(got, ring) > 0.9
    # a spur half a metre wide is cut off, and what is nowhere a metre wide is nothing
    spur = _turned(box(-8, -5, 8, 5).union(box(8, -0.25, 12, 0.25)), 0, centre)
    assert _corners(roofs.straight_walls(_cell_outline(spur), 0)) == 4
    assert roofs.straight_walls(_cell_outline(_turned(box(-8, -0.25, 8, 0.25), 0, centre)), 0).is_empty
    assert roofs.straight_walls(Polygon(), 0).is_empty


def test_a_wall_lies_where_the_middle_of_its_stretch_lies():
    # The roof mask rounds the corners of a building by a cell or two. Fitted through all its steps, each
    # wall would be drawn in by what its two ends lost; the wall is the middle of its stretch, and the
    # corners are where two walls meet
    mask = np.zeros((40, 50), bool)
    mask[10:26, 10:34] = True                                       # 12 x 8 m
    for r, c, dr, dc in ((10, 10, 1, 1), (10, 33, 1, -1), (25, 10, -1, 1), (25, 33, -1, -1)):
        mask[r, c] = mask[r + dr, c] = mask[r, c + dc] = False      # three cells off each corner
    cells = shapely.union_all(roofs._mask_polygons(mask, FAR, RES))
    assert _corners(cells) == 20 and cells.area == pytest.approx(96.0 - 4 * 0.75)
    got = roofs.straight_walls(cells, 0.0)
    whole = box(FAR[0] + 5.0, FAR[1] - 13.0, FAR[0] + 17.0, FAR[1] - 5.0)
    assert _corners(got) == 4 and got.symmetric_difference(whole).area < 0.05, "the rectangle, to the centimetre"


def test_one_pass_of_straight_walls_joins_walls_that_lie_within_the_tolerance():
    # A wall of 20 m with a lump 1 m wide and 1.3 m deep in its middle: the lump's two sides are walls of
    # one axis within the tolerance of each other, become one, and the lump is gone with them
    lump = Polygon([(0, 0), (9.5, 0), (9.5, -1.3), (10.5, -1.3), (10.5, 0), (20, 0), (20, 8), (0, 8)])
    got, share = roofs._straight(lump, 0.0, 1.0)
    assert _corners(got) == 4 and share == pytest.approx(1.0) and got.symmetric_difference(box(0, 0, 20, 8)).area < 0.01
    # 3 m wide and 2.5 m deep, it is a wing, and its sides are two walls
    wing = Polygon([(0, 0), (8.5, 0), (8.5, -2.5), (11.5, -2.5), (11.5, 0), (20, 0), (20, 8), (0, 8)])
    assert roofs._straight(wing, 0.0, 1.0)[0].equals(wing)
    # the share of the outline along the axes: all of a rectangle on its own axes, none of it 30 degrees off
    assert roofs._straight(box(0, 0, 20, 8), 30.0, 1.0)[1] == 0.0
    assert roofs._straight(Polygon(), 0.0, 1.0)[1] == 0.0


def _lot(angle=23.0):
    """(hill, house, ell): a level lot on a grid away from 0 with a house that has a footprint and,
    6 m from it, an L-shaped building of 90 m2 that has none; both turned `angle` degrees."""
    hill = Hill(200, 240, origin=(-812.0, 431.5))
    centre = (hill.origin[0] + 40.0, hill.origin[1] - 50.0)
    house = hill.cover(_turned(box(-7, -5, 7, 5), angle, centre), GROUND + 6.5)
    ell = hill.cover(_turned(box(13, -5, 25, 0).union(box(13, -5, 18, 6)), angle, centre), GROUND + 5.0)
    return hill, house, ell


def test_an_added_building_gets_straight_walls_on_its_neighbours_axes():
    hill, house, ell = _lot()
    layers = hill.layers()
    (today,), _ = roofs.missed_roofs(layers, hill.origin, [house], RES)
    assert _corners(today["geom"]) > 20, "squared on its own rectangle's axes: the grid's steps along every wall"
    (piece,), rejected = roofs.missed_roofs(layers, hill.origin, [house], RES, straight=True)
    assert rejected == [] and piece["area_m2"] == today["area_m2"] and (piece["e"], piece["n"]) == (today["e"], today["n"])
    got = piece["geom"]
    assert _corners(got) == 6 and _square_to(got, 23.0), "an L with its six corners, square to the house beside it"
    assert _iou(got, ell) > 0.9 and _iou(got, ell) > _iou(today["geom"], ell)
    assert got.intersection(house).area == 0.0 and not piece["attached"]
    # with no footprint near it the walls follow the piece's own rectangle
    (alone,), _ = roofs.missed_roofs(layers, hill.origin, [], RES, region=ell.buffer(3.0), straight=True)
    assert _corners(alone["geom"]) == 6 and _iou(alone["geom"], ell) > 0.9
    # a house 6 m away that is turned another way is offered first and loses: on its axes no wall of the
    # piece is square, on the piece's own rectangle all six are
    hill = Hill(200, 320, origin=(-812.0, 431.5))
    other = hill.cover(_turned(box(-7, -5, 7, 5), 61.0, (hill.origin[0] + 58.0, hill.origin[1] - 50.0)), GROUND + 6.5)
    ell = hill.cover(_turned(box(-6, -5, 6, 0).union(box(-6, -5, -1, 6)), 23.0, (hill.origin[0] + 80.0, hill.origin[1] - 50.0)),
                     GROUND + 5.0)
    assert 5.0 < other.distance(ell) < roofs.ADD_AXIS_REACH_M
    (piece,), _ = roofs.missed_roofs(hill.layers(), hill.origin, [other], RES, straight=True)
    assert _corners(piece["geom"]) == 6 and _square_to(piece["geom"], 23.0) and _iou(piece["geom"], ell) > 0.95


def test_the_nearest_footprints_walls_are_trusted_before_a_pieces_own_rectangle():
    # A shed of 6 x 6 m turned 23 degrees. The grid rounds the corners of so small a square, and the
    # rectangle around its cells comes out 10 degrees off: walls can be drawn on those axes as well as on
    # the right ones. The house 6 m away knows better, so its axes are tried first and keep the tie.
    def lot(gap_m):
        hill = Hill(200, 320, origin=(-812.0, 431.5))
        centre = (hill.origin[0] + 40.0, hill.origin[1] - 50.0)
        house = hill.cover(_turned(box(-7, -5, 7, 5), 23.0, centre), GROUND + 6.5)
        shed = hill.cover(_turned(box(7 + gap_m, -3, 13 + gap_m, 3), 23.0, centre), GROUND + 5.0)
        (alone,), _ = roofs.missed_roofs(hill.layers(), hill.origin, [], RES, region=shed.buffer(3.0), straight=True)
        (piece,), _ = roofs.missed_roofs(hill.layers(), hill.origin, [house], RES, straight=True)
        return shed, alone["geom"], piece["geom"]

    shed, alone, piece = lot(6.0)
    assert _corners(alone) == 4 and not _square_to(alone, 23.0, tol_deg=5.0), "its own rectangle is off"
    assert _corners(piece) == 4 and _square_to(piece, 23.0) and _iou(piece, shed) > 0.9
    assert _iou(piece, shed) > _iou(alone, shed) + 0.05
    # the same house 40 m away has no say (ADD_AXIS_REACH_M): the shed is drawn as if it stood alone
    shed, alone, piece = lot(40.0)
    assert not _square_to(alone, 23.0, tol_deg=0.5) and piece.equals(alone)


def test_a_slot_one_cell_wide_does_not_notch_a_straightened_outline():
    # The L of 90 m2 again, with a slot half a metre wide and 4 m deep where the mask lost a row of cells
    # (branches over the roof): the cells are closed over it before the walls are drawn
    hill, house, ell = _lot()
    centre = (hill.origin[0] + 40.0, hill.origin[1] - 50.0)
    slot = roofs._inside(_turned(box(20.0, -5.5, 20.5, -1.0), 23.0, centre), hill.origin, RES, hill.dsm.shape)
    assert 6 <= slot.sum() <= 20
    hill.dsm[slot] = hill.ground_at(0, 0)                    # ground shows through there
    hill.low[slot] = np.nan
    hill.ground[slot] = hill.ground_at(0, 0)
    (piece,), _ = roofs.missed_roofs(hill.layers(), hill.origin, [house], RES, straight=True)
    assert piece["area_m2"] < 89.0, "the slot is no roof"
    assert _corners(piece["geom"]) == 6 and _square_to(piece["geom"], 23.0) and _iou(piece["geom"], ell) > 0.9
    # (the mask itself is closed by a square of three cells: slots of two cells go, a courtyard does not)
    mask = np.ones((12, 12), bool)
    mask[3:9, 5:7] = False
    assert roofs._closed_cells(mask).all()
    mask[3:9, 4:7] = False
    assert not roofs._closed_cells(mask)[3:9, 4:7].any() and roofs._closed_cells(mask).sum() == mask.sum()


def test_a_straightened_extension_stands_against_its_building():
    hill = Hill(200, 240, origin=(-812.0, 431.5))
    centre = (hill.origin[0] + 50.0, hill.origin[1] - 50.0)
    house = hill.cover(_turned(box(-10, -6, 0, 6), 23.0, centre), GROUND + 7.0)
    wing = hill.cover(_turned(box(0, -6, 9, 4), 23.0, centre), GROUND + 4.0)       # against the house's east wall
    (piece,), _ = roofs.missed_roofs(hill.layers(), hill.origin, [house], RES, straight=True)
    got = piece["geom"]
    assert piece["attached"] and _corners(got) <= 6 and _iou(got, wing) > 0.9
    assert got.intersection(house).area < 1e-6, "it never overlaps a footprint"
    shared = got.boundary.intersection(house.buffer(0.01)).length
    assert shared == pytest.approx(10.0, abs=1.0), "no slot between the two: the extension shares the house's wall"
    # A footprint's wall is seldom one line: with a corner 8 mm out of line in the shared wall, tidying the
    # extension's outline to a centimetre would lay it 8 mm over the house. It is cut once more after.
    bent = _turned(Polygon([(-10, -6), (0, -6), (0.008, -1), (0, 6), (-10, 6)]), 23.0, centre)
    (piece,), _ = roofs.missed_roofs(hill.layers(), hill.origin, [bent], RES, straight=True)
    assert piece["geom"].intersection(bent).area < 1e-6 and _iou(piece["geom"], wing) > 0.9
    # the whole build passes the option on
    items = [{"id": 31, "geom": house, "source": "microsoft", "group": None}]
    plain = roofs.build(items, hill.layers(), hill.ground, hill.origin, RES, options={"snap": False})["buildings"]
    straight = roofs.build(items, hill.layers(), hill.ground, hill.origin, RES,
                           options={"snap": False, "straight_added": True})["buildings"]
    assert straight[1]["source"] == "lidar" and straight[1]["geom"].equals(got)
    assert not plain[1]["geom"].equals(got) and plain[1]["id"] == straight[1]["id"], "the id comes from the cells"


def test_two_added_pieces_never_overlap():
    # A footprint with roof beyond it on its west and on its south side; the two strips do not touch, but
    # both grow back toward the footprint over the same cells of roof at its corner
    def town_with(west, south):
        town = Town(200, 260, origin=(3120.0, -40.0))
        footprint = town.roof(60, 100, 100, 140, 9.0)               # 20 x 20 m
        if west:
            town.roof(40, 98, 80, 100, 9.0)                         # 10 m wide, down to 1 m short of the corner
        if south:
            town.roof(100, 120, 102, 200, 9.0)                      # from 1 m east of the corner; the larger of the two
        town.roof(97, 103, 97, 103, 9.0)                            # the corner: roof within 1.5 m of the footprint
        return town, footprint

    town, footprint = town_with(True, False)
    ((west_alone,), _) = roofs.missed_roofs(town.layers(), town.origin, [footprint], RES)
    town, footprint = town_with(False, True)
    ((south_alone,), _) = roofs.missed_roofs(town.layers(), town.origin, [footprint], RES)
    assert south_alone["area_m2"] > west_alone["area_m2"]
    town, footprint = town_with(True, True)
    for straight in (False, True):
        added, _ = roofs.missed_roofs(town.layers(), town.origin, [footprint], RES, straight=straight)
        assert len(added) == 2
        first, second = (a["geom"] for a in added)
        assert first.intersection(second).area < 1e-6, "one roof cell, one building"
        assert first.intersection(footprint).area < 1e-6 and second.intersection(footprint).area < 1e-6
        # the cells both reach go to the larger piece, whichever the grid lists first
        assert added[0]["area_m2"] == south_alone["area_m2"] and added[1]["area_m2"] < west_alone["area_m2"]


def test_a_piece_its_larger_neighbour_leaves_a_remnant_of_is_not_added():
    # A roof of 30 x 16 m with a corner of 9 x 7 m missing fills 87 % of its rectangle and is drawn as that
    # rectangle, shrunk to the roof's area (ADD_BOX_FILL). A second roof of 35 m2 stands in the missing
    # corner, 2 m from the first: cut against the larger piece's plan, a strip of some 9 m2 along two of
    # its sides is left, under half the least size of an added building
    def town_with(small):
        town = Town(140, 180, origin=(3120.0, -40.0))
        town.roof(40, 72, 40, 82, 8.0)
        town.roof(54, 72, 82, 100, 8.0)
        if small:
            town.roof(40, 50, 86, 100, 5.0)
        return town

    (big,), rejected = roofs.missed_roofs(town_with(False).layers(), (3120.0, -40.0), [], RES)
    assert rejected == [] and big["area_m2"] == pytest.approx(417.0, abs=8.0)
    assert _corners(big["geom"]) == 4 and big["geom"].area == pytest.approx(big["area_m2"], rel=0.05)
    small = Town(140, 180, origin=(3120.0, -40.0)).box(40, 50, 86, 100)
    assert 35.0 - roofs.ADD_MIN_M2 / 2 < big["geom"].intersection(small).area < 33.0, "most of the second roof's place"
    added, rejected = roofs.missed_roofs(town_with(True).layers(), (3120.0, -40.0), [], RES)
    assert [a["area_m2"] for a in added] == [big["area_m2"]] and rejected == []
    # (drawn with straight walls the larger roof keeps its missing corner, and the second roof its place)
    added, _ = roofs.missed_roofs(town_with(True).layers(), (3120.0, -40.0), [], RES, straight=True)
    assert len(added) == 2 and _corners(added[0]["geom"]) == 6 and added[1]["geom"].area == pytest.approx(35.0, abs=3.0)
    assert added[0]["geom"].intersection(added[1]["geom"]).area < 1e-6


def test_lidar_ids_are_stable_nine_digit_numbers():
    a = roofs.lidar_id(123.4, -56.7)
    assert a == roofs.lidar_id(123.2, -56.9) and 100_000_000 <= a <= 999_999_999
    assert roofs.lidar_id(123.4, -56.7, taken={a}) != a
    assert roofs.lidar_id(124.6, -56.7) != a


# ------------------------------------------------------------------ step 5: shape


def _shape(town, outline, **kw):
    surface = town.layers()["surface"] - np.float32(GROUND)
    return roofs.shape_building(outline, surface, town.origin, RES, **kw)


def test_a_gabled_house_is_a_body_to_the_eaves_and_nested_tiers():
    town = Town(80, 100)
    house = town.gable(20, 40, 20, 44, eave=6.0, pitch=0.6)   # 10 x 12 m, ridge at 8.85 m
    shaped = _shape(town, house)
    kinds = [p["kind"] for p in shaped["parts"]]
    assert kinds[0] == "body" and kinds.count("body") == 1 and "block" not in kinds
    body = shaped["parts"][0]
    assert body["z0"] == 0.0 and 6.1 <= body["h"] <= 6.7, "the walls stop at the eaves"
    assert _poly(body["polys"][0]).equals_exact(house, 0.02) or _part_area(body) == pytest.approx(120.0, abs=0.5)
    tiers = [p for p in shaped["parts"] if p["kind"] == "roof"]
    assert 4 <= len(tiers) <= 6 and shaped["segments"][0]["tiers"] == len(tiers)
    assert tiers[0]["z0"] == body["h"]
    for below, above in zip(tiers, tiers[1:]):
        assert above["z0"] == below["h"] and above["h"] > below["h"], "each tier stands on the one below"
        assert 0.3 <= above["h"] - above["z0"] <= 0.7
    assert 8.5 <= tiers[-1]["h"] <= 8.9 and shaped["top_m"] == tiers[-1]["h"]
    # tiers narrow toward the ridge, which runs east-west along the middle
    widths = []
    for tier, gable in [(t, [g for g in shaped["parts"] if g["kind"] == "gable" and g["z0"] == t["z0"]]) for t in tiers]:
        whole = shapely.union_all([_poly(tier["polys"][0]), *[_poly(r) for g in gable for r in g["polys"]]])
        minx, miny, maxx, maxy = whole.bounds
        widths.append(maxy - miny)
        assert abs((miny + maxy) / 2 - house.centroid.y) < 0.6
        assert whole.buffer(-0.05).within(house.buffer(0.05))
    assert all(a > b for a, b in zip(widths, widths[1:])) and widths[0] <= 10.0 and widths[-1] < 3.0
    # a tier is where the roof reaches the tier's mid height: the roof rises 0.6 m per metre from 6.0 m at
    # either eave, so tier k is this wide (half a tier lower, each would be 0.8 m wider)
    for tier, width in zip(tiers, widths):
        middle = (tier["z0"] + tier["h"]) / 2
        assert width == pytest.approx(10.0 - 2 * (middle - 6.0) / 0.6, abs=0.3)
    assert shaped["form"] == "pitched" and shaped["eave_m"] == body["h"] and shaped["roof_m2"] == 120.0
    assert shaped["measured"] == 1.0 and shaped["needles"] == 0


def test_gable_ends_get_wall_slabs_and_the_eaves_do_not():
    town = Town(80, 100)
    house = town.gable(20, 40, 20, 44)
    shaped = _shape(town, house)
    gables = [p for p in shaped["parts"] if p["kind"] == "gable"]
    assert gables, "the two end walls rise with the roof"
    assert all(len(p["polys"]) == 1 for p in shaped["parts"]), "one polygon to a part"
    lowest = [g for g in gables if g["z0"] == min(g["z0"] for g in gables)]
    assert len(lowest) == 2, "one slab at the west end and one at the east end"
    west, east = house.bounds[0], house.bounds[2]
    for g in gables:
        for rings in g["polys"]:
            p = _poly(rings)
            minx, miny, maxx, maxy = p.bounds
            assert maxx - minx <= roofs.SHAPE_GABLE_M + 0.06, "a thin slab"
            assert abs(minx - west) < 0.05 or abs(maxx - east) < 0.05, "on an end wall, not along the eaves"
    # every slab has its roof tier beside it, at the same heights, and the two do not overlap
    tiers = {(p["z0"], p["h"]): p for p in shaped["parts"] if p["kind"] == "roof"}
    for g in gables:
        tier = tiers[(g["z0"], g["h"])]
        assert _poly(tier["polys"][0]).intersection(_poly(g["polys"][0])).area < 1e-3
    # without slabs the tiers reach the end walls themselves
    plain = _shape(town, house, gable_m=0.0)
    assert not [p for p in plain["parts"] if p["kind"] == "gable"]
    first = next(p for p in plain["parts"] if p["kind"] == "roof")
    assert _poly(first["polys"][0]).bounds[0] == pytest.approx(west, abs=0.05)
    assert len(plain["parts"]) < len(shaped["parts"])


def test_a_gable_end_against_a_taller_wall_gets_no_slab():
    town = Town(100, 140)
    town.roof(20, 60, 20, 60, 12.0)                         # a block of 20 x 20 m, 12 m high
    town.gable(30, 50, 60, 100, eave=5.0, pitch=0.6)        # a gabled wing against its east wall, ridge east-west
    outline = town.box(20, 60, 20, 60).union(town.box(30, 50, 60, 100))
    shaped = _shape(town, outline)
    slabs = [_poly(p["polys"][0]) for p in shaped["parts"] if p["kind"] == "gable"]
    assert slabs and shaped["form"] == "mixed"
    wall_x, end_x = town.box(30, 50, 60, 100).bounds[0], town.box(30, 50, 60, 100).bounds[2]
    assert all(g.bounds[0] > wall_x + 1.0 for g in slabs), "the wing's west end is out of sight behind the block's wall"
    assert any(abs(g.bounds[2] - end_x) < 0.05 for g in slabs), "its east end is a gable wall"
    # every tier lies within the one below it
    tiers = {}
    for part in shaped["parts"]:
        if part["kind"] in ("roof", "gable"):
            tiers.setdefault(part["z0"], []).append(_poly(part["polys"][0]))
    levels = [shapely.union_all(tiers[z]) for z in sorted(tiers)]
    assert len(levels) >= 4
    for below, above in zip(levels, levels[1:]):
        assert above.buffer(-0.03).within(below.buffer(0.03))


def test_a_flat_roof_with_a_parapet_is_one_body():
    town = Town(80, 100)
    outline = town.roof(20, 50, 20, 70, 7.0)
    for edge in ((slice(20, 21), slice(20, 70)), (slice(49, 50), slice(20, 70)),
                 (slice(20, 50), slice(20, 21)), (slice(20, 50), slice(69, 70))):
        town.dsm[edge] += 0.8
        town.low[edge] += 0.8
    town.dsm[30:33, 40:43] += 1.6                           # a roof unit of 2 m2
    town.low[30:33, 40:43] += 1.6
    shaped = _shape(town, outline)
    assert [p["kind"] for p in shaped["parts"]] == ["body"]
    assert shaped["parts"][0]["h"] == pytest.approx(7.0, abs=0.1) and shaped["form"] == "flat"
    assert shaped["eave_m"] == shaped["top_m"] == shaped["parts"][0]["h"]


def test_a_tower_on_a_hall_is_a_block_with_its_own_walls():
    town = Town(100, 120)
    hall = town.roof(20, 60, 20, 100, 6.0)
    town.roof(30, 46, 40, 56, 14.0)
    shaped = _shape(town, hall)
    assert [p["kind"] for p in shaped["parts"]] == ["body", "block"]
    body, tower = shaped["parts"]
    assert body["h"] == pytest.approx(6.0, abs=0.05) and tower["h"] == pytest.approx(14.0, abs=0.05)
    assert body["z0"] == 0.0 and tower["z0"] == 0.0, "both stand on the ground: the tower's walls are walls"
    assert _poly(tower["polys"][0]).symmetric_difference(town.box(30, 46, 40, 56)).area < 6
    # the hall's prism reaches a little under the tower, so no crack can open between them
    assert _poly(body["polys"][0]).union(_poly(tower["polys"][0])).symmetric_difference(hall).area < 1.0
    assert _poly(body["polys"][0]).intersection(_poly(tower["polys"][0])).area > 1.0
    assert shaped["form"] == "flat" and shaped["eave_m"] == body["h"] and shaped["top_m"] == tower["h"]


def _wall_inside(plan, low, high):
    """The length of a lower prism's wall along the plan's edge that stands inside a taller prism
    of the same building: two walls in one plane."""
    return low.boundary.intersection(plan.boundary.buffer(0.02)).intersection(high.buffer(0.02)).length


@pytest.mark.parametrize("angle", (0, 10, 15, 20, 23, 30, 40, 45, 60))
def test_no_crack_opens_between_the_prisms_of_a_turned_hall(angle):
    plan, height, origin = _turned_hall(angle)
    shaped = roofs.shape_building(plan, height, origin, RES)
    assert sorted(round(p["h"], 1) for p in shaped["parts"]) == [6.0, 8.2, 14.0]
    assert sorted(p["kind"] for p in shaped["parts"]) == ["block", "block", "body"]
    cracks = _uncovered(plan, shaped["parts"])
    assert cracks == [], (f"turned {angle} degrees: {len(cracks)} pieces of the plan, "
                          f"{sum(g.area for g in cracks):.2f} m2, are under no prism")
    # what closes a crack is the lower prism: the tower and the wing keep their size
    areas = {round(p["h"], 1): _part_area(p) for p in shaped["parts"]}
    assert areas[14.0] == pytest.approx(36.0, abs=3.0) and areas[8.2] == pytest.approx(160.0, abs=6.0)
    for p in shaped["parts"]:
        assert _poly(p["polys"][0]).is_valid and _poly(p["polys"][0]).buffer(-0.02).within(plan.buffer(0.02))
    # The hall's prism reaches under the wing along the step between the two (half a metre at each end of
    # it shows at the plan's edge) and nowhere else. A crack that ends at the plan's edge must not carry
    # the hall's prism along that edge, under the whole wing: its wall would stand in the plane of the wing's
    hall, wing = (next(_poly(p["polys"][0]) for p in shaped["parts"] if round(p["h"], 1) == h) for h in (6.0, 8.2))
    assert _wall_inside(plan, hall, wing) < 1.5
    assert hall.intersection(wing).area == pytest.approx(0.5 * 16.0, abs=2.5)


def test_a_crack_goes_to_the_lowest_prism_it_lies_along():
    plan = box(0, 0, 8, 8)
    low = box(0, 0, 4, 4)                                           # 3 m high
    high = shapely.union_all([box(4, 0, 8, 4), box(0, 4, 4, 8), box(4, 5, 8, 8)])   # 6 m high, round a strip of 4 x 1 m
    walls = {1: 3.0, 2: 6.0}
    got = roofs._without_cracks(plan, {1: low, 2: high}, [], lambda k: (walls[k], k))
    # the strip lies along the high prism on three sides and touches the low one at a corner: it goes to the high one
    assert got[1].equals(low) and got[2].area == pytest.approx(48.0, abs=0.01)
    assert plan.difference(shapely.union_all(list(got.values()))).area < 1e-3
    # between two prisms it goes to the lower
    got = roofs._without_cracks(plan, {1: box(0, 0, 3.8, 8), 2: box(4, 0, 8, 8)}, [], lambda k: (walls[k], k))
    assert got[1].area == pytest.approx(32.0, abs=0.01) and got[2].equals(box(4, 0, 8, 8))
    got = roofs._without_cracks(plan, {1: box(4, 0, 8, 8), 2: box(0, 0, 3.8, 8)}, [], lambda k: (walls[k], k))
    assert got[1].area == pytest.approx(33.6, abs=0.01) and got[2].equals(box(0, 0, 3.8, 8))
    # what is left open on purpose stays open, and so does what lies against no prism
    deck = box(0, 0, 3.8, 8)
    got = roofs._without_cracks(plan, {2: box(4, 0, 8, 8)}, [deck], lambda k: (walls[k], k))
    assert got[2].area == pytest.approx(33.6, abs=0.01), "the slit between the deck and the prism is the prism's"
    assert roofs._without_cracks(plan, {2: box(5, 5, 8, 8)}, [box(0, 0, 8, 8).difference(box(4.5, 4.5, 8, 8))],
                                 lambda k: (walls[k], k))[2].area == pytest.approx(12.25, abs=0.01)
    assert roofs._without_cracks(plan, {}, [], lambda k: k) == {}


def _step_line(parts, low_h, high_h):
    """(length in metres, corners per 10 m) of the line a viewer sees between two levels of a
    roof: the outline of the higher prism where the lower one lies against it."""
    from shapely.ops import linemerge

    low = next(_poly(p["polys"][0]) for p in parts if round(p["h"], 1) == low_h)
    high = next(_poly(p["polys"][0]) for p in parts if round(p["h"], 1) == high_h)
    line = high.boundary.intersection(low.buffer(0.6))
    line = linemerge(line) if line.geom_type != "LineString" else line
    longest = max(getattr(line, "geoms", [line]), key=lambda g: g.length)
    return longest.length, len(longest.coords) / longest.length * 10


@pytest.mark.parametrize("angle", (10, 20, 30, 40, 45))
def test_the_line_between_two_levels_is_straight_on_the_buildings_axis(angle):
    plan, height, origin = _turned_hall(angle)
    traced = roofs.shape_building(plan, height, origin, RES)
    length, steps = _step_line(traced["parts"], 6.0, 8.2)
    # traced from the cells: a corner every metre and a half of a 16 m line (but at 45 degrees, where the
    # grid's steps lie on one line, and nearly so at 10)
    assert length > 14 and (steps >= 6 or angle in (10, 45))
    shaped = roofs.shape_building(plan, height, origin, RES, straight_levels=True)
    assert sorted(round(p["h"], 1) for p in shaped["parts"]) == [6.0, 8.2, 14.0]
    length, per_10m = _step_line(shaped["parts"], 6.0, 8.2)
    assert length > 14 and per_10m < 3 and (per_10m < steps or angle == 45), "one straight wall across the hall"
    # the tower is a square of 6 x 6 m, square to the hall
    tower = next(_poly(p["polys"][0]) for p in shaped["parts"] if round(p["h"], 1) == 14.0)
    assert _corners(tower) == 4 and _square_to(tower, angle) and tower.area == pytest.approx(36.0, abs=4.0)
    before = next(_poly(p["polys"][0]) for p in traced["parts"] if round(p["h"], 1) == 14.0)
    assert _corners(before) >= 8
    # nothing opens between the straightened prisms, and nothing leaves the plan
    assert _uncovered(plan, shaped["parts"]) == []
    for p in shaped["parts"]:
        g = _poly(p["polys"][0])
        assert g.is_valid and g.buffer(-0.02).within(plan.buffer(0.02))
    assert {k: shaped[k] for k in ("eave_m", "top_m", "form")} == {k: traced[k] for k in ("eave_m", "top_m", "form")}


def test_nearest_labels_go_by_the_straight_line_between_cells():
    labels = np.zeros((9, 12), np.int32)
    labels[4, 2], labels[1, 7] = 1, 2
    got = roofs._nearest_labels(labels, 3)
    assert got[4, 2] == 1 and got[1, 7] == 2 and labels[4, 5] == 0, "the labels given stay, the input is not written to"
    assert got[4, 5] == 1, "3 cells from 1 and 3.6 from 2"
    assert got[3, 5] == 2, "2.8 cells from 2; 1 is 3.2 away, past the reach"
    assert got[2, 4] == 1, "2.8 cells from 1 and 3.2 from 2, though the grid lists 2 first"
    assert got[4, 6] == 0 and got[7, 5] == 0, "3.2 and 4.2 cells from the nearest: the reach is a circle"
    assert roofs._nearest_labels(np.zeros((4, 4), np.int32), 3).sum() == 0


@pytest.mark.parametrize("angle", (5, 10, 15, 21, 22, 23, 26, 35, 50, 67, 80))
def test_a_straightened_level_is_square_to_the_building_at_any_angle(angle):
    # Past the plan's edge the regions of two levels are grown on, so that a straightened outline covers
    # the plan to its edge. Grown along the grid, the line between two regions veers off out there by the
    # building's own angle, and the wall fitted to the whole line turns with it (6 degrees on this hall at
    # 23): each cell past the edge takes the nearest region instead, and the line runs on straight
    plan, height, origin = _turned_hall(angle)
    shaped = roofs.shape_building(plan, height, origin, RES, straight_levels=True)
    wing = next(_poly(p["polys"][0]) for p in shaped["parts"] if round(p["h"], 1) == 8.2)
    assert _corners(wing) == 4 and _square_to(wing, angle), "the wing is a rectangle of 10 x 16 m, square to the hall"
    assert wing.area == pytest.approx(160.0, abs=4.0)
    # the hall's own prism: the plan less the wing and the tower, with a lap under each
    hall = next(_poly(p["polys"][0]) for p in shaped["parts"] if round(p["h"], 1) == 6.0)
    # (its lap ends in an edge of half a metre, drawn on the centimetre grid: a degree or two off by rounding)
    assert _square_to(hall, angle, min_m=1.0) and hall.area == pytest.approx(208.0, abs=6.0)
    assert _corners(hall.simplify(0.02)) == 8, "a rectangle (its lap under the wing included) round the tower's square"
    assert _wall_inside(plan, hall, wing) < 1.5
    assert _uncovered(plan, shaped["parts"]) == []


@pytest.mark.parametrize("angle", (0, 23))
def test_a_slot_one_cell_wide_does_not_notch_a_straightened_level(angle):
    # The hall again. A strip of its higher wing, half a metre wide and 5 m long from the step inward, reads
    # at the lower level's height (a gutter, a row of returns off the wall of the wing): the wing's cells
    # are closed over it before its walls are drawn, or the strip would be a wedge cut into the wing
    plan, height, origin = _turned_hall(angle)
    u, v = _axes(height.shape, origin, (origin[0] + 30.0, origin[1] - 30.0), angle)
    slot = (u > 2.0) & (u < 7.0) & (np.abs(v - 3.0) <= 0.25)
    assert 8 <= slot.sum() <= 22
    height[slot] = 6.0
    traced = roofs.shape_building(plan, height, origin, RES)
    assert _corners(next(_poly(p["polys"][0]) for p in traced["parts"] if round(p["h"], 1) == 8.2)) > 10
    shaped = roofs.shape_building(plan, height, origin, RES, straight_levels=True)
    assert sorted(round(p["h"], 1) for p in shaped["parts"]) == [6.0, 8.2, 14.0]
    wing = next(_poly(p["polys"][0]) for p in shaped["parts"] if round(p["h"], 1) == 8.2)
    assert _corners(wing) == 4 and _square_to(wing, angle) and wing.area == pytest.approx(160.0, abs=3.0)
    assert _uncovered(plan, shaped["parts"]) == []


def test_straight_levels_leave_a_one_roof_building_and_pitched_roofs_alone():
    plan, height, origin = _turned_gable(23)
    assert roofs.shape_building(plan, height, origin, RES, straight_levels=True) == \
        roofs.shape_building(plan, height, origin, RES)
    # a flat roof with a pitched porch: the porch's tiers are as they were, the flat part's outline is its own
    town = Town(100, 120)
    town.roof(20, 50, 20, 80, 7.0)
    rows = np.arange(50, 62)
    town.roof(50, 62, 20, 80, (4.9 - 0.4 * (rows - 50 + 0.5) * RES)[:, None])
    outline = town.box(20, 62, 20, 80)
    plain, straight = _shape(town, outline), _shape(town, outline, straight_levels=True)
    assert [p["kind"] for p in straight["parts"]] == [p["kind"] for p in plain["parts"]], "on the grid's own axes nothing moves"
    for a, b in zip(plain["parts"], straight["parts"]):
        assert (a["h"], a["z0"]) == (b["h"], b["z0"])
        assert _poly(a["polys"][0]).symmetric_difference(_poly(b["polys"][0])).area < 0.5
    assert straight["form"] == "mixed" and _uncovered(outline, straight["parts"]) == []


def test_a_flat_roof_with_a_pitched_porch_is_mixed():
    town = Town(100, 120)
    town.roof(20, 50, 20, 80, 7.0)
    rows = np.arange(50, 62)
    town.roof(50, 62, 20, 80, (4.9 - 0.4 * (rows - 50 + 0.5) * RES)[:, None])   # falls from 4.8 to 2.6 m
    outline = town.box(20, 62, 20, 80)
    shaped = _shape(town, outline)
    kinds = [p["kind"] for p in shaped["parts"]]
    assert kinds.count("body") + kinds.count("block") == 2 and "roof" in kinds
    assert shaped["form"] == "mixed"
    forms = {s["form"]: s for s in shaped["segments"]}
    assert forms["flat"]["wall_m"] == pytest.approx(7.0, abs=0.05) and forms["flat"]["tiers"] == 0
    assert forms["pitched"]["tiers"] >= 2 and 2.5 <= forms["pitched"]["wall_m"] <= 3.2
    porch = town.box(50, 62, 20, 80)
    for p in shaped["parts"]:
        if p["kind"] in ("roof", "gable"):
            assert all(_poly(r).buffer(-0.05).within(porch.buffer(0.3)) for r in p["polys"]), "tiers on the porch only"
    assert shaped["eave_m"] == pytest.approx(7.0, abs=0.05), "storeys are counted on the main roof"


def test_a_mast_on_a_roof_is_removed_and_a_stepped_spire_is_kept():
    town = Town(100, 120)
    hall = town.roof(20, 60, 20, 100, 6.0)
    town.roof(30, 36, 30, 36, 20.0)                         # 3 x 3 m, 14 m above the roof: a mast
    shaped = _shape(town, hall)
    assert shaped["needles"] == 1 and [p["kind"] for p in shaped["parts"]] == ["body"]
    assert shaped["top_m"] == pytest.approx(6.0, abs=0.05)
    town.roof(30, 46, 60, 76, 13.0)                         # a tower of 8 x 8 m ...
    town.roof(34, 42, 64, 72, 20.0)                         # ... carrying a spire stage of 4 x 4 m, 7 m above it
    shaped = _shape(town, hall)
    assert shaped["needles"] == 1 and shaped["top_m"] == pytest.approx(20.0, abs=0.05)
    assert sorted(round(p["h"]) for p in shaped["parts"]) == [6, 13, 20]


def _deck_with_cars(seed=11):
    """(town, outline): a parking deck of 30 x 50 m at 6 m with three rows of parked cars: saloons,
    vans and small cars 2 m wide and 4 to 4.5 m long, a metre apart, parked either way round,
    some bays empty. Bonnets and windscreens slope, and the rows hang together."""
    deck = Town(120, 160)
    plan = deck.roof(20, 80, 20, 120, 6.0)
    rng = _rng(seed)
    shapes = [np.array([0.7, 1.0, 1.3, 1.5, 1.5, 1.5, 1.3, 1.0, 0.8], np.float32),
              np.array([0.9, 1.3, 1.8, 1.8, 1.8, 1.8, 1.8, 1.7, 1.2], np.float32),
              np.array([0.6, 0.9, 1.2, 1.4, 1.4, 1.2, 0.9, 0.7], np.float32)]
    for r0 in (26, 44, 62):
        c = 24
        while c < 112:
            if rng.random() >= 0.15:
                profile = shapes[int(rng.integers(0, 3))]
                profile = profile[::-1] if rng.random() < 0.5 else profile
                top = r0 + int(rng.integers(0, 3))
                deck.roof(top, top + len(profile), c, c + 4,
                          6.0 + profile[:, None] * np.array([0.85, 1.0, 1.0, 0.85], np.float32)[None, :])
            c += 6
    return deck, plan


def test_a_pitched_roof_inside_a_flat_segment_is_a_pitched_roof_of_its_own():
    # A flat roof of 20 x 30 m at 6 m, and in its middle the pyramid roof of a pavilion, 12 x 12 m, that
    # rises from 6.3 m at its rim to 9.2 m: no step of a metre divides the two, so they are one segment,
    # and the pyramid is a quarter of it
    town = Town(100, 120)
    hall = town.roof(20, 60, 20, 80, 6.0)
    rows, cols = np.mgrid[28:52, 38:62]
    out = np.maximum(np.abs(rows - 39.5), np.abs(cols - 49.5)) * RES
    town.roof(28, 52, 38, 62, 6.3 + 0.5 * (6.0 - out))
    pavilion = town.box(28, 52, 38, 62)
    today = _shape(town, hall)
    assert _walls(today) == [(6.0, 600.0)] and today["form"] == "flat" and today["top_m"] == 6.0, \
        "levelled with the roof around it: 3 m of roof gone"
    shaped = _shape(town, hall, pitched_groups=True)
    assert shaped["form"] == "mixed" and shaped["top_m"] == pytest.approx(9.0, abs=0.25)
    pitched = [seg for seg in shaped["segments"] if seg["form"] == "pitched"]
    assert len(pitched) == 1 and pitched[0]["tiers"] >= 5 and pitched[0]["area_m2"] == pytest.approx(144.0, abs=30.0)
    tiers = [p for p in shaped["parts"] if p["kind"] == "roof"]
    assert len(tiers) == pitched[0]["tiers"] and not [p for p in shaped["parts"] if p["kind"] == "gable"], \
        "a pyramid has no gable end"
    for below, above in zip(tiers, tiers[1:]):
        assert above["z0"] == below["h"]
        assert _poly(above["polys"][0]).buffer(-0.05).within(_poly(below["polys"][0]).buffer(0.05))
    assert all(_poly(t["polys"][0]).buffer(-0.3).within(pavilion.buffer(0.6)) for t in tiers)
    assert _poly(tiers[-1]["polys"][0]).centroid.distance(pavilion.centroid) < 0.5, "it rises to the pavilion's middle"
    flat = [seg for seg in shaped["segments"] if seg["form"] == "flat"]
    assert [seg["wall_m"] for seg in flat] == [6.0] and flat[0]["area_m2"] == pytest.approx(456.0, abs=30.0)
    assert shaped["eave_m"] == 6.0 and _uncovered(hall, shaped["parts"]) == []
    # What a pitched roof cuts off from every level plane of the segment lies at its rim, and is roof of its:
    # a roof over the east third of a hall, ridge along the middle, whose easternmost metre is a gutter and
    # what lies in it (no plane). Levelled with the rest of the segment it would be a strip of the hall's
    # deck beyond the roof
    town = Town(100, 120)
    hall = town.roof(20, 60, 20, 80, 6.0)
    rise = 0.5 * np.minimum(np.arange(20, 60) - 19.5, 59.5 - np.arange(20, 60)) * RES
    town.roof(20, 60, 60, 80, (6.3 + rise)[:, None] * np.ones((1, 20), np.float32))
    rows, cols = np.mgrid[20:60, 74:80]
    clutter = np.where((rows + cols) % 2 == 0, 6.5, 7.2).astype(np.float32)
    town.roof(20, 60, 78, 80, clutter[:, 4:])
    shaped = _shape(town, hall, pitched_groups=True)
    assert sorted((seg["form"], seg["area_m2"]) for seg in shaped["segments"]) == [("flat", 397.5), ("pitched", 202.5)]
    assert _walls(shaped)[0] == (6.0, pytest.approx(400.0, abs=10.0)) and len(_walls(shaped)) == 2
    assert _uncovered(hall, shaped["parts"]) == []
    # three metres of it are no rim: a piece of a roof's size is a part of the building of its own
    town.roof(20, 60, 74, 80, clutter)
    wide = _shape(town, hall, pitched_groups=True)
    assert sorted((seg["form"], round(seg["area_m2"], -1)) for seg in wide["segments"]) == \
        [("flat", 50.0), ("flat", 400.0), ("pitched", 150.0)]
    # a skylight of 3 x 4 m slopes too, but holds no plane of a roof's size: it stays part of the flat roof
    small = Town(100, 120)
    roof = small.roof(20, 60, 20, 80, 6.0)
    small.roof(30, 36, 40, 48, (6.3 + 0.5 * np.arange(6) * RES)[:, None])
    assert _walls(_shape(small, roof, pitched_groups=True)) == [(6.0, 600.0)]


def test_branches_over_a_flat_roof_are_not_a_pitched_roof():
    # The pavilion's pyramid again (12 x 12 m, 6.3 to 9.2 m, on a flat roof at 6 m). As a roof, each of its
    # cells holds one thing
    town = Town(100, 120)
    hall = town.roof(20, 60, 20, 80, 6.0)
    rows, cols = np.mgrid[28:52, 38:62]
    town.roof(28, 52, 38, 62, 6.3 + 0.5 * (6.0 - np.maximum(np.abs(rows - 39.5), np.abs(cols - 49.5)) * RES))
    surface = town.layers()["surface"] - np.float32(GROUND)
    one = np.zeros(surface.shape, bool)
    flat = roofs.shape_building(hall, surface, town.origin, RES, thick=one)
    roof = roofs.shape_building(hall, surface, town.origin, RES, thick=one, pitched_groups=True)
    assert flat["form"] == "flat" and roof["form"] == "mixed" and roof["top_m"] == pytest.approx(9.0, abs=0.25)
    # The same surface as the lowest returns under a crown: branches hang over a flat roof, the lowest of them
    # make a lump, and half the lump's cells hold the branches above as well. That is no roof
    two = one.copy()
    two[28:52, 38:50] = True
    shaped = roofs.shape_building(hall, surface, town.origin, RES, thick=two, pitched_groups=True)
    assert shaped["parts"] == flat["parts"] and shaped["form"] == "flat" and shaped["top_m"] == 6.0
    # Two things in a third of a roof's cells do not take it away (a steep rim holds its own edge and the wall
    # under it): the limit lies at two fifths. The group counts 672 cells, the pyramid's 576 and its rim: 11
    # columns of 24 cells are 0.39 of it, 12 are 0.43
    for columns, kept in ((8, True), (11, True), (12, False), (16, False)):
        partly = one.copy()
        partly[28:52, 38:38 + columns] = True
        shaped = roofs.shape_building(hall, surface, town.origin, RES, thick=partly, pitched_groups=True)
        assert (shaped["form"] == "mixed") is kept, f"two things in {columns} of its 24 columns"
    assert roofs.SHAPE_GROUP_TWO == 0.4
    # without that layer nothing is said: the group is a roof, as it was
    assert roofs.shape_building(hall, surface, town.origin, RES, pitched_groups=True)["parts"] == roof["parts"]
    with pytest.raises(ValueError, match="thick"):
        roofs.shape_building(hall, surface, town.origin, RES, thick=two[:, :-1])


def test_cars_parked_on_a_deck_are_not_a_pitched_roof():
    deck, plan = _deck_with_cars()
    today = _shape(deck, plan)
    assert _walls(today) == [(6.0, 1500.0)] and today["form"] == "flat"
    shaped = _shape(deck, plan, pitched_groups=True)
    assert shaped["parts"] == today["parts"] and shaped["form"] == "flat", \
        "bonnets and windscreens slope and hang together along a row, but none is a plane of 20 m2"
    cars = deck.layers()["surface"][20:80, 20:120] - np.float32(GROUND)
    assert (cars > 6.5).mean() > 0.12, "(a seventh of the deck stands half a metre over it)"
    # nor is a solar array: three rows of panels, each 3 x 20 m and tilted to rise 0.9 m. Planes of 60 m2,
    # but under three tiers high
    array = Town(100, 120)
    roof = array.roof(20, 70, 20, 100, 6.0)
    for r0 in (28, 40, 52):
        array.roof(r0, r0 + 6, 30, 70, (6.2 + 0.3 * (np.arange(6) + 0.5) * RES)[:, None])
    plain = _shape(array, roof)
    panels = _shape(array, roof, pitched_groups=True)
    assert panels["parts"] == plain["parts"] and panels["form"] == "flat"
    # tilted to rise 2 m they would be three shed roofs
    for r0 in (28, 40, 52):
        array.roof(r0, r0 + 6, 30, 70, (6.2 + 0.7 * (np.arange(6) + 0.5) * RES)[:, None])
    sheds = _shape(array, roof, pitched_groups=True)
    assert len([seg for seg in sheds["segments"] if seg["form"] == "pitched"]) == 3 and sheds["top_m"] > 7.5
    # nor a run of roof lights: six glazed teeth of 3 x 5.5 m side by side, each rising 3.6 m. Steep, more
    # than three tiers high, and the run hangs together, but no face of it is a plane of a roof's size
    works = Town(100, 120)
    shop = works.roof(20, 70, 20, 100, 6.0)
    for c0 in range(30, 66, 6):
        works.roof(34, 45, c0, c0 + 6, (6.3 + 1.2 * (np.arange(6) + 0.5) * RES)[None, :])
    assert _shape(works, shop, pitched_groups=True)["parts"] == _shape(works, shop)["parts"]


def _walls(shaped):
    """[(height, area)] of the parts that stand on the ground, lowest first."""
    return sorted((p["h"], round(_part_area(p), 1)) for p in shaped["parts"] if p["kind"] in ("body", "block"))


def test_what_is_left_of_a_crown_on_a_roof_is_absorbed_when_the_photo_shows_it_green():
    town = Town(100, 120)
    hall = town.roof(20, 60, 20, 100, 6.0)
    town.roof(30, 36, 30, 36, 11.0)                         # 3 x 3 m, 5 m above the roof: under the needle's 9 m
    lump = (slice(30, 36), slice(30, 36))
    grey = np.full(town.dsm.shape, 0.04, np.float32)        # a roof in January
    green = grey.copy()
    green[lump] = 0.55
    today = _shape(town, hall)
    assert _walls(today) == [(6.0, pytest.approx(797.0, abs=1.0)), (11.0, pytest.approx(8.0, abs=1.0))], \
        "to the LiDAR alone the lump is a lift head"
    assert today["crowns"] == 0 and today["needles"] == 0
    shaped = _shape(town, hall, ndvi=green)
    assert _walls(shaped) == [(6.0, 800.0)] and shaped["crowns"] == 1 and shaped["top_m"] == pytest.approx(6.0, abs=0.05)
    # a lift head is grey in the photo, and where the photo has nothing to say the lump stays
    assert _walls(_shape(town, hall, ndvi=grey)) == _walls(today)
    assert _walls(_shape(town, hall, ndvi=np.full_like(grey, np.nan))) == _walls(today)
    # just under the limit it stays
    pale = np.where(green > 0.5, roofs.SHAPE_CROWN_NDVI - 0.02, green).astype(np.float32)
    assert _shape(town, hall, ndvi=pale)["crowns"] == 0
    # a green level of 6 x 8 m is a roof garden, not what is left of a crown
    town.roof(30, 42, 60, 76, 11.0)
    green[30:42, 60:76] = 0.55
    garden = _shape(town, hall, ndvi=green)
    assert garden["crowns"] == 1 and [a for h, a in _walls(garden) if h == 11.0] == [pytest.approx(48.0, abs=1.5)]
    # and one that stands 1.5 m above the roof is a planter on it
    low = Town(100, 120)
    deck = low.roof(20, 60, 20, 100, 6.0)
    low.roof(30, 36, 30, 36, 7.5)
    assert _shape(low, deck, ndvi=green)["crowns"] == 0 and len(_walls(_shape(low, deck, ndvi=green))) == 2
    # The rise is measured against the highest cell around it: a green level at 9 m between a roof at 6 m and
    # a wing at 7.5 m stands 3 m over the one and 1.5 m over the other, and is no crown remnant (a planted
    # roof deck beside the stair it is reached by)
    step = Town(100, 120)
    two = step.roof(20, 60, 20, 100, 6.0)
    step.roof(20, 60, 36, 100, 7.5)
    step.roof(30, 36, 30, 36, 9.0)
    assert _shape(step, two, ndvi=green)["crowns"] == 0 and [h for h, _ in _walls(_shape(step, two, ndvi=green))] == [6.0, 7.5, 9.0]
    step.roof(30, 36, 30, 36, 10.1)
    assert _shape(step, two, ndvi=green)["crowns"] == 1, "2.6 m over the wing as well"
    with pytest.raises(ValueError, match="ndvi"):
        _shape(town, hall, ndvi=green[:, :-1])


def test_a_crown_remnant_is_known_by_the_land_cover_and_measured_against_what_it_touches():
    # A gabled house (eaves 5 m, ridge 8 m) with a porch at 3 m on its south side, and over the porch's end
    # what is left of a bare crown: 6 m2 at 7.5 m. It stands 4.5 m above the porch it touches, though
    # under the ridge at the other end of the house. Bare in the photo; canopy in the summer's land cover.
    town = Town(100, 120)
    house = town.gable(20, 40, 20, 44, eave=5.0, pitch=0.6)
    porch = town.roof(40, 48, 20, 30, 3.0)
    town.roof(44, 48, 20, 26, 7.5)
    outline = house.union(porch)
    lump = (slice(44, 48), slice(20, 26))
    today = _shape(town, outline)
    assert [h for h, _ in _walls(today)] == [3.0, pytest.approx(5.4, abs=0.2), 7.5]
    assert max(s["top_m"] for s in today["segments"]) > 7.5, "the ridge is higher than the lump"
    lc = np.full(town.dsm.shape, 7, np.uint8)               # a structure, as the house is
    assert _walls(_shape(town, outline, landcover=lc)) == _walls(today)
    lc[lump] = 10                                           # canopy over a structure: still a structure
    assert _shape(town, outline, landcover=lc)["crowns"] == 0
    lc[lump] = 3                                            # tree canopy
    shaped = _shape(town, outline, landcover=lc)
    assert shaped["crowns"] == 1 and [h for h, _ in _walls(shaped)] == [3.0, pytest.approx(5.4, abs=0.2)]
    assert _walls(shaped)[0][1] == pytest.approx(_walls(today)[0][1] + 4.0, abs=1.5), "the porch has its end back"
    # the photo's word is not needed, and a grey photo does not overrule the land cover
    assert _shape(town, outline, landcover=lc, ndvi=np.full(town.dsm.shape, 0.2, np.float32))["crowns"] == 1


def _house_with_a_lean_to():
    """(plan, height, highest return): a house of 8 x 10 m at 4.2 m with a lean-to of 2.5 x 5 m against
    its south wall. The lean-to's roof lies 2.9 m above the base and under the 2 m that make a roof
    surface over the ground there, so its cells have no height; along its east edge the outline takes
    in one column of cells of the neighbour's roof, at 8.6 m."""
    shape = (60, 60)
    height = np.full(shape, np.nan, np.float32)
    height[10:26, 10:30] = 4.2
    height[26:36, 23] = 8.6
    plan = box(FAR[0] + 5.0, FAR[1] - 13.0, FAR[0] + 15.0, FAR[1] - 5.0).union(
        box(FAR[0] + 9.0, FAR[1] - 18.0, FAR[0] + 12.0, FAR[1] - 13.0))
    top = height.copy()
    top[26:36, 18:23] = 2.9
    return plan, height, top


def test_a_level_far_above_every_return_under_it_comes_down_to_them():
    plan, height, top = _house_with_a_lean_to()
    today = roofs.shape_building(plan, height, FAR, RES)
    assert _walls(today) == [(4.2, pytest.approx(85.6, abs=1.0)), (8.6, pytest.approx(11.2, abs=1.0))], \
        "the lean-to's cells are filled from the one column beside them: a slab at the neighbour's height"
    shaped = roofs.shape_building(plan, height, FAR, RES, top=top)
    assert shaped["lowered"] == 1 and shaped["top_m"] == pytest.approx(4.2, abs=0.05)
    assert _walls(shaped) == [(2.9, pytest.approx(13.0, abs=1.5)), (4.2, pytest.approx(84.0, abs=2.0))], \
        "the lean-to at its own height"
    assert _uncovered(plan, shaped["parts"]) == []
    # where the ground shows under the fill, nothing is built there
    open_ground = top.copy()
    open_ground[26:36, 18:23] = 0.1
    bare = roofs.shape_building(plan, height, FAR, RES, top=open_ground)
    assert bare["lowered"] == 1 and _walls(bare) == [(4.2, pytest.approx(84.0, abs=2.0))]
    left = plan.difference(_poly(bare["parts"][0]["polys"][0]))
    assert left.area == pytest.approx(11.0, abs=1.5) and left.centroid.y < FAR[1] - 13.0, "the strip is open"
    # cells without any return say nothing (a dark roof): the fill stays
    dark = top.copy()
    dark[26:36, 18:23] = np.nan
    assert _walls(roofs.shape_building(plan, height, FAR, RES, top=dark)) == _walls(today)
    # and a level stays where the returns reach it on more than half its cells
    half = top.copy()
    half[26:36, 18:21] = 8.4
    assert roofs.shape_building(plan, height, FAR, RES, top=half)["lowered"] == 0
    # a tower that stands is not touched
    town = Town(100, 120)
    hall = town.roof(20, 60, 20, 100, 6.0)
    town.roof(30, 46, 40, 56, 14.0)
    L = town.layers()
    surface, returns = L["surface"] - np.float32(GROUND), L["top"] - np.float32(GROUND)
    tower = roofs.shape_building(hall, surface, town.origin, RES, top=returns)
    assert tower["lowered"] == 0 and [h for h, _ in _walls(tower)] == [6.0, 14.0]
    # ... nor one whose returns are missing from two fifths of its level: over 6 of its 16 columns the highest
    # return is the hall's roof, 8 m under it (a level stands while returns reach it on over half its cells)
    thin = returns.copy()
    thin[30:46, 40:46] = 6.0
    kept = roofs.shape_building(hall, surface, town.origin, RES, top=thin)
    assert kept["lowered"] == 0 and _walls(kept) == _walls(tower), "a tower level with returns on 0.625 of its cells stays"
    # at half it comes down: the half the returns do not reach, to what they show
    thin[30:46, 40:48] = 6.0
    halved = roofs.shape_building(hall, surface, town.origin, RES, top=thin)
    assert halved["lowered"] == 1 and _walls(halved)[-1] == (14.0, pytest.approx(34.0, abs=3.0)), "8 of its 16 columns stand"
    thin[30:46, 40:47] = 6.0
    thin[30:46, 47] = returns[30:46, 47]
    assert roofs.shape_building(hall, surface, town.origin, RES, top=thin)["lowered"] == 0, "7 of 16 columns: under half"
    assert roofs.SHAPE_UNSUPPORTED_SHARE == 0.5
    # A level whose returns lie 1.5 m under it stays as well: the surface and the highest return differ by
    # that much wherever a roof is rough or was filled, and only 2.5 m and more say that nothing stands there
    near = returns.copy()
    near[30:46, 40:56] = 12.5
    assert roofs.shape_building(hall, surface, town.origin, RES, top=near)["lowered"] == 0
    near[30:46, 40:56] = 14.0 - roofs.SHAPE_UNSUPPORTED_M + 0.1
    assert roofs.shape_building(hall, surface, town.origin, RES, top=near)["lowered"] == 0, "2.4 m under it"
    near[30:46, 40:56] = 14.0 - roofs.SHAPE_UNSUPPORTED_M - 0.1
    low = roofs.shape_building(hall, surface, town.origin, RES, top=near)
    assert low["lowered"] == 1 and [h for h, _ in _walls(low)] == [6.0, 11.4], "2.6 m under it: down to the returns"
    assert roofs.SHAPE_UNSUPPORTED_M == 2.5


def test_low_decks_are_not_built_on_and_no_height_gives_no_parts():
    town = Town(80, 100)
    town.roof(20, 40, 20, 60, 6.0)
    surface = town.layers()["surface"] - np.float32(GROUND)
    deck = np.full_like(surface, np.nan)
    deck[40:50, 20:60] = 0.9                                # a deck against the house, under 1.5 m
    shaped = roofs.shape_building(town.box(20, 50, 20, 60), np.where(np.isfinite(surface), surface, deck),
                                  town.origin, RES)
    assert [p["kind"] for p in shaped["parts"]] == ["body"] and shaped["parts"][0]["h"] == pytest.approx(6.0, abs=0.05)
    assert _part_area(shaped["parts"][0]) == pytest.approx(200.0, abs=8.0)
    nothing = roofs.shape_building(town.box(60, 70, 20, 60), surface, town.origin, RES)
    assert nothing["parts"] == [] and nothing["eave_m"] is None and nothing["measured"] == 0.0
    assert roofs.shape_building(Polygon(), surface, town.origin, RES)["parts"] == []


def test_cells_without_a_surface_are_filled_from_the_roof_around_them():
    town = Town(80, 100)
    house = town.gable(20, 40, 20, 44)
    surface = town.layers()["surface"] - np.float32(GROUND)
    whole = roofs.shape_building(house, surface, town.origin, RES)
    surface[26:30, 28:34] = np.nan                           # a solar panel that returned nothing
    patched = roofs.shape_building(house, surface, town.origin, RES)
    assert patched["measured"] == pytest.approx(1 - 24 / 480, abs=1e-3)
    assert patched["top_m"] == pytest.approx(whole["top_m"], abs=0.2)
    assert len([p for p in patched["parts"] if p["kind"] == "roof"]) == len([p for p in whole["parts"] if p["kind"] == "roof"])


def test_rings_are_unclosed_and_rounded_to_centimetres():
    ring = roofs.rings(box(0.123456, 1, 5, 6.987654))
    assert len(ring) == 1 and len(ring[0]) == 1 and len(ring[0][0]) == 4
    assert all(round(v, 2) == v for pt in ring[0][0] for v in pt)
    assert sorted({v for pt in ring[0][0] for v in pt}) == [0.12, 1.0, 5.0, 6.99], "centimetres, not decimetres"
    coarse = roofs.rings(box(0.123456, 1, 5, 6.987654), decimals=1)
    assert sorted({v for pt in coarse[0][0] for v in pt}) == [0.1, 1.0, 5.0, 7.0]
    holed = roofs.rings(box(0, 0, 10, 10).difference(box(4, 4, 6, 6)))
    assert len(holed[0]) == 2 and len(holed[0][1]) == 4
    assert roofs.rings(Polygon()) == []


def test_rings_are_valid_polygons_on_the_centimetre_grid():
    # A whisker 4 mm wide, as a cut leaves them: valid as it stands, but each coordinate rounded on
    # its own folds it onto itself
    whisker = Polygon([(0, 0), (10, 0), (10, 5), (6.004, 5), (6.003, 8.0), (5.996, 5), (0, 5)])
    assert whisker.is_valid
    folded = Polygon(np.round(np.asarray(whisker.exterior.coords)[:-1], 2))
    assert not folded.is_valid, "what rounding alone gives"
    (ring,) = roofs.rings(whisker)
    got = _poly(ring)
    assert got.is_valid and got.equals(box(0, 0, 10, 5)), "the whisker is gone, the rest is whole"
    # a neck narrower than a centimetre parts the polygon in two; a sliver thinner than that vanishes
    necked = box(0, 0, 4, 4).union(box(4, 1.998, 6, 2.002)).union(box(6, 0, 10, 4))
    two = roofs.rings(necked)
    assert sorted(round(_poly(r).area, 2) for r in two) == [16.0, 16.0]
    assert roofs.rings(box(0, 0, 5, 0.004)) == []
    # a hole that touches its shell stays one valid polygon
    touching = box(0, 0, 10, 10).difference(Polygon([(0, 5), (3, 3), (3, 7)]))
    assert all(_poly(r).is_valid for r in roofs.rings(touching))


@pytest.mark.parametrize("angle", (0, 7, 15, 23, 31, 38, 45))
def test_every_part_of_a_turned_gabled_house_is_a_valid_polygon(angle):
    plan, height, origin = _turned_gable(angle)
    shaped = roofs.shape_building(plan, height, origin, RES)
    assert shaped["form"] == "pitched" and {"body", "roof", "gable"} <= {p["kind"] for p in shaped["parts"]}
    assert 8.3 <= shaped["top_m"] <= 9.0 and 6.0 <= shaped["eave_m"] <= 6.8
    for k, part in enumerate(shaped["parts"]):
        g = _poly(part["polys"][0])
        assert g.is_valid, f"part {k} ({part['kind']}) of the house turned {angle} degrees: {shapely.is_valid_reason(g)}"
        assert g.buffer(-0.02).within(plan.buffer(0.02))


def test_riser_color_makes_up_for_the_renderers_lights():
    assert roofs.riser_color([0, 0, 0]) == [0, 0, 0]
    lighter = roofs.riser_color([100, 110, 120])
    assert all(a > b for a, b in zip(lighter, [100, 110, 120])) and lighter[0] < lighter[1] < lighter[2]
    assert roofs.riser_color([250, 250, 250]) == [255, 255, 255], "clipped, not wrapped"
    assert roofs.riser_color([100, 100, 100], gain=1.0) == [100, 100, 100]

    def linear(v):
        v = v / 255
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    assert linear(lighter[0]) / linear(100) == pytest.approx(1 / roofs.RISER_GAIN, rel=0.03)


# ------------------------------------------------------------------ the base a building stands on


def _house_on_a_slope(roof=65.0):
    """(hill, outline): a flat-roofed house of 12 x 10 m on ground that rises 15 cm per metre to
    the north, on a grid away from 0. The ground is at 56.0 m along its south wall and at 57.5 m
    along its north wall; the roof is level at `roof` metres."""
    hill = Hill(160, 160, origin=(-812.0, 431.5), north=0.15)
    outline = hill.cover(hill.box(60, 80, 68, 92), roof)
    south, north = outline.bounds[1], outline.bounds[3]
    assert hill.ground_at(0, south) == pytest.approx(56.0) and hill.ground_at(0, north) == pytest.approx(57.5)
    return hill, outline


def test_wall_ground_is_the_ground_outside_the_walls_the_camera_sees():
    hill, outline = _house_on_a_slope()
    free = np.zeros(hill.ground.shape, bool)
    args = (outline, hill.ground, free, hill.origin, RES)
    # looking south the camera sees the north wall; the ground return nearest it, in the cell 1 to 1.5 m
    # outside, lies 0.19 m higher than its foot
    assert roofs.wall_ground(*args, 180.0) == pytest.approx(57.5 + 0.1875, abs=0.01)
    assert roofs.wall_ground(*args, 0.0) == pytest.approx(56.0 - 0.1875, abs=0.01), "looking north: the south wall"
    assert roofs.wall_ground(*args, 90.0) == pytest.approx(56.75, abs=0.02), "looking east: the west wall, half way up"
    assert roofs.wall_ground(*args, 270.0) == pytest.approx(56.75, abs=0.02)
    # looking south-east: the north wall (12 m) and the west wall (10 m), which runs down the slope below
    # it. The ground in the middle of the 22 m is the north wall's
    both = roofs.wall_ground(*args, 135.0)
    assert both == pytest.approx(57.5 + 0.1875, abs=0.01)
    # a wall seen edge-on does not count: 5 degrees off east the south wall is in view, but as a line
    assert roofs.wall_ground(*args, 85.0) == roofs.wall_ground(*args, 90.0)
    assert roofs.wall_ground(*args, 60.0) < roofs.wall_ground(*args, 90.0), "30 degrees off, it counts"
    # ground under another plan is not read: with the nearest 3 m outside the wall taken, the nearest return
    # is the one 3 to 3.5 m out
    taken = free.copy()
    r_wall = int(round((hill.origin[1] - outline.bounds[3]) / RES))      # the row just north of the north wall is r_wall - 1
    taken[r_wall - 6:r_wall] = True
    assert roofs.wall_ground(outline, hill.ground, taken, hill.origin, RES, 180.0) == pytest.approx(57.5 + 0.4875, abs=0.01)
    # and with too few ground returns left there is nothing to say
    taken[r_wall - 8:r_wall] = True
    taken[r_wall - 8, 70:75] = False
    assert roofs.wall_ground(outline, hill.ground, taken, hill.origin, RES, 180.0) is None
    taken[r_wall - 8, 70:76] = False
    assert roofs.wall_ground(outline, hill.ground, taken, hill.origin, RES, 180.0) == pytest.approx(57.5 + 0.5625, abs=0.01), \
        "six cells with a return"
    assert roofs.wall_ground(outline, hill.ground, taken, hill.origin, RES, 180.0, min_cells=7) is None
    assert roofs.wall_ground(outline, np.full_like(hill.ground, np.nan), free, hill.origin, RES, 180.0) is None
    assert roofs.wall_ground(outline, hill.ground, None, hill.origin, RES, 180.0) == roofs.wall_ground(*args, 180.0)


def test_wall_ground_weighs_the_ground_by_the_length_of_wall_it_lies_at():
    # A building of 20 x 10 m whose south wall the camera sees. Along 12 m of that wall runs the street, at
    # 50 m, with cars parked on it: the survey reached the ground in one row of cells only. Along the other
    # 8 m lies a terrace 2 m higher, open, with a ground return in every cell. Counted by cells the terrace
    # outweighs the street four to one; the wall stands at the street for three fifths of its length
    town = Town(120, 160, origin=(-812.0, 431.5))
    outline = town.roof(40, 60, 60, 100, 9.0)
    town.ground[60:68, 60:84] = np.nan                      # under the parked cars: no ground return ...
    town.ground[62, 60:84] = GROUND                         # ... but in one row, 1 to 1.5 m from the wall
    town.ground[60:68, 84:100] = town.dsm[60:68, 84:100] = GROUND + 2.0     # the terrace
    free = np.zeros(town.ground.shape, bool)
    assert roofs.wall_ground(outline, town.ground, free, town.origin, RES, 0.0) == GROUND, \
        "the street: 12 of the 20 m of wall"
    # with the terrace along 12 m and the street along 8 m it is the terrace
    town.ground[60:68, 76:84] = town.dsm[60:68, 76:84] = GROUND + 2.0
    assert roofs.wall_ground(outline, town.ground, free, town.origin, RES, 0.0) == GROUND + 2.0
    # The ground at a wall is the ground nearest it: where a bank rises 2 m from the wall, the wall's foot is
    # the level between the two, not the bank's top (of the band 1 to 4 m out, two thirds lie on the bank)
    town = Town(120, 160, origin=(-812.0, 431.5))
    outline = town.roof(40, 60, 60, 100, 9.0)
    town.ground[64:, :] = town.dsm[64:, :] = GROUND + 3.0
    assert roofs.wall_ground(outline, town.ground, free, town.origin, RES, 0.0) == GROUND
    built = roofs.build([{"id": 5, "geom": outline, "source": "microsoft", "group": None}], town.layers(), town.ground,
                        town.origin, RES, options={"snap": False, "base": "visible_walls", "view_bearing_deg": 0})
    assert built["buildings"][0]["base_m"] == GROUND and built["buildings"][0]["parts"][0]["h"] == pytest.approx(9.0, abs=0.01), \
        "the south wall stands 9 m over its foot, and is drawn so"
    # a wall counts by its length, not by its corners: the south wall again, its 8 m at a terrace drawn as
    # 160 edges of 5 cm and its 12 m at the street as one
    west, south, east, north = outline.bounds
    fine = Polygon([(west, south)] + [(x, south) for x in np.linspace(west + 12.0, east, 161)] + [(east, north), (west, north)])
    town = Town(120, 160, origin=(-812.0, 431.5))
    town.roof(40, 60, 60, 100, 9.0)
    town.ground[60:68, 84:100] = town.dsm[60:68, 84:100] = GROUND + 2.0
    assert roofs.wall_ground(fine, town.ground, free, town.origin, RES, 0.0) == GROUND
    assert roofs.wall_ground(outline, town.ground, free, town.origin, RES, 0.0) == GROUND


def test_the_base_rises_to_the_ground_at_the_walls_the_camera_sees():
    hill, outline = _house_on_a_slope()
    items = [{"id": 5, "geom": outline, "source": "microsoft", "group": None}]
    layers = hill.layers()

    def built(**options):
        (b,) = roofs.build(items, layers, hill.ground, hill.origin, RES, options={"snap": False, **options})["buildings"]
        return b

    ring = lidar.footprint_base(outline, hill.ground, hill.origin, RES)
    assert 54.5 < ring < 55.2, "the low side of the site: 0.8 to 1.5 m under the ground at the south wall"
    today = built()
    assert today["base_m"] == pytest.approx(ring, abs=0.005) and today["base_from"] == "ring"
    assert today["parts"][0]["h"] == pytest.approx(65.0 - ring, abs=0.02), "9.9 m of wall, seen from any side"
    assert built(base="ring", view_bearing_deg=180)["base_m"] == today["base_m"], "the bearing alone changes nothing"
    # camera uphill of the house, looking south at its north wall: 7.5 m of wall stand above that ground
    # (the ground return nearest the wall lies 1.25 m out, at 57.69 m)
    uphill = built(base="visible_walls", view_bearing_deg=180)
    assert uphill["base_from"] == "walls"
    assert uphill["base_m"] == pytest.approx(57.6875 - roofs.BASE_WALL_DROP_M, abs=0.02)
    assert uphill["parts"][0]["h"] == pytest.approx(65.0 - 57.6875 + roofs.BASE_WALL_DROP_M, abs=0.03)
    assert uphill["eave_m"] == uphill["top_m"] == uphill["parts"][0]["h"]
    assert today["parts"][0]["h"] - uphill["parts"][0]["h"] == pytest.approx(56.8875 - ring, abs=0.03)
    # camera downhill, looking north at the south wall: that is the low side, and the base stays
    downhill = built(base="visible_walls", view_bearing_deg=0)
    assert downhill["base_m"] == pytest.approx(ring, abs=0.15) and downhill["base_m"] >= today["base_m"]
    # from the side the wall runs down the slope, and the base lies between the two
    side = built(base="visible_walls", view_bearing_deg=90)
    assert downhill["base_m"] < side["base_m"] < uphill["base_m"]
    assert side["base_m"] == pytest.approx(56.75 - roofs.BASE_WALL_DROP_M, abs=0.03)
    for b in (today, uphill, downhill, side):
        assert not b["flags"]["default_height"] and [p["kind"] for p in b["parts"]] == ["body"]
    with pytest.raises(ValueError, match="view_bearing_deg"):
        built(base="visible_walls")
    with pytest.raises(ValueError, match="base"):
        built(base="walls")
    # a bearing that is no direction is refused: with NaN no wall would face away from the camera, and the
    # ground at every wall would be read
    for nothing in (float("nan"), float("inf"), -float("inf"), "north"):
        with pytest.raises(ValueError, match="view_bearing_deg"):
            built(base="visible_walls", view_bearing_deg=nothing)
    with pytest.raises(ValueError, match="view_bearing_deg"):
        built(view_bearing_deg=float("nan"))
    assert built(base="visible_walls", view_bearing_deg=540)["base_m"] == uphill["base_m"], "540 degrees is south"


def test_a_base_never_rises_so_far_that_the_building_is_gone():
    options = {"snap": False, "base": "visible_walls", "view_bearing_deg": 180}

    def both(roof):
        """A building on level ground at 50 m under a bank: one metre behind its north wall the
        ground stands 3 m higher. Built with today's base and with the base at its north wall."""
        town = Town(160, 160, origin=(-812.0, 431.5))
        town.ground[:58] = town.dsm[:58] = GROUND + 3.0
        outline = town.roof(60, 80, 68, 92, roof)
        items = [{"id": 5, "geom": outline, "source": "microsoft", "group": None}]
        layers = town.layers()
        (today,) = roofs.build(items, layers, town.ground, town.origin, RES, options={"snap": False})["buildings"]
        result = roofs.build(items, layers, town.ground, town.origin, RES, options=options)
        assert result["dropped"] == [] and not result["buildings"][0]["flags"]["default_height"]
        assert today["base_m"] == pytest.approx(GROUND, abs=0.01) and today["parts"][0]["h"] == pytest.approx(roof, abs=0.02)
        return today, result["buildings"][0]

    # A roof 3.4 m over its own ground, 0.4 m over the bank: from the bank's side 1.2 m of it stand
    # over the raised base. That is under SHAPE_MIN_HEIGHT_M, but it is a roof, and it is drawn
    today, low = both(3.4)
    assert low["base_from"] == "walls" and low["base_m"] == pytest.approx(GROUND + 3.0 - roofs.BASE_WALL_DROP_M, abs=0.02)
    assert [p["kind"] for p in low["parts"]] == ["body"] and low["parts"][0]["h"] == pytest.approx(1.2, abs=0.03)
    # A roof 0.4 m under the bank's top: over the raised base there is nothing of it to draw
    # (0.4 m, less than a tier), and it stands on today's base
    today, kept = both(2.6)
    assert kept["base_m"] == today["base_m"] and kept["base_from"] == "ring"
    assert kept["parts"][0]["h"] == today["parts"][0]["h"]
    # with one prism to a building the same holds
    town = Town(160, 160)
    town.ground[:58] = town.dsm[:58] = GROUND + 3.0
    items = [{"id": 5, "geom": town.roof(60, 80, 68, 92, 2.6), "source": "microsoft", "group": None}]
    (box_,) = roofs.build(items, town.layers(), town.ground, town.origin, RES, options={**options, "shape": False})["buildings"]
    assert box_["base_from"] == "ring" and box_["parts"][0]["h"] == pytest.approx(2.6, abs=0.02)


def test_the_default_height_is_only_for_a_roof_the_lidar_does_not_show():
    # A low building on the floor of a pit: the ring that gives its base lies on the rim, 0.5 m
    # above its roof. It is measured, so it is not a 7 m box on the rim: it stands on the ground
    # under it.
    town = Town(120, 120)
    town.ground[49:71, 49:71] = 46.0                        # the pit: 4 m deep, 11 x 11 m
    town.dsm[49:71, 49:71] = 46.0
    for grid in (town.dsm, town.low):
        grid[55:65, 55:65] = 49.5                           # a roof 3.5 m above the pit's floor
    town.ground[55:65, 55:65] = np.nan
    items = [{"id": 1, "geom": town.box(55, 65, 55, 65), "source": "microsoft", "group": None}]
    result = roofs.build(items, town.layers(), town.ground, town.origin, RES, options={"snap": False, "add": False})
    (b,) = result["buildings"]
    assert not b["flags"]["default_height"] and b["flags"]["measured"] == 1.0
    assert b["base_from"] == "filled" and b["base_m"] == pytest.approx(46.0, abs=0.2), "the pit's floor, not its rim"
    assert [p["kind"] for p in b["parts"]] == ["body"] and b["parts"][0]["h"] == pytest.approx(49.5 - b["base_m"], abs=0.02)
    # a roof that returned no pulse is still drawn at the default height
    dark = Town(100, 120)
    for grid in (dark.dsm, dark.ground):
        grid[20:60, 20:80] = np.nan
    (d,) = roofs.build([{"id": 2, "geom": dark.box(20, 60, 20, 80), "source": "microsoft", "group": None}],
                       dark.layers(), dark.ground, dark.origin, RES, options={"snap": False})["buildings"]
    assert d["flags"]["default_height"] and d["flags"]["measured"] == 0.0 and d["parts"][0]["h"] == 7.0


def _row_on_a_slope(roofs_m, east=0.2, width=20):
    """(hill, items): houses of 10 m by 12 m side by side, west to east, on ground that rises
    `east` metres per metre eastward (2 m from one party wall to the next at 0.2); house k has a
    flat roof at roofs_m[k] metres. Each is a footprint of its own; they share their party walls."""
    hill = Hill(160, 60 + width * len(roofs_m) + 60, origin=(3120.0, -40.0), east=east)
    items = []
    for k, level in enumerate(roofs_m):
        outline = hill.cover(hill.box(60, 84, 60 + width * k, 60 + width * (k + 1)), level)
        items.append({"id": 11 + k, "geom": outline, "source": "microsoft", "group": ("microsoft", str(k))})
    return hill, items


def _built(hill, items, **options):
    result = roofs.build(items, hill.layers(), hill.ground, hill.origin, RES, options={"snap": False, **options})
    return {b["id"]: b for b in result["buildings"]}


def test_adjoining_finds_shared_walls_and_the_step_between_the_roofs():
    hill, items = _row_on_a_slope([70.0, 70.3, 74.0])
    plans = [it["geom"] for it in items]
    from shapely.affinity import translate

    plans.append(translate(plans[0], -10.3, 0.0))              # a fourth, 0.3 m west of the first: one wall, drawn twice
    plans.append(translate(plans[0], -5.0, -12.0))             # a fifth, south of the first and the fourth
    plans.append(translate(plans[2], 10.0, 11.0))              # a sixth, touching the third along 1 m only
    layers = hill.layers()
    pairs = roofs.adjoining(plans, layers["top"], layers["surface"], hill.origin, RES)
    found = {(p["a"], p["b"]): p for p in pairs}
    assert sorted(found) == [(0, 1), (0, 3), (0, 4), (1, 2), (3, 4)], "1 m of wall is a corner, not a shared wall"
    assert found[(0, 1)]["shared_m"] == pytest.approx(12.0, abs=0.01)
    assert found[(0, 1)]["step_m"] == pytest.approx(-0.3, abs=0.01)
    assert found[(1, 2)]["step_m"] == pytest.approx(-3.7, abs=0.01), "roof of the first minus roof of the second"
    # the fourth and the fifth lie on open ground: against a roof the highest return there is a step of a house
    assert found[(0, 3)]["shared_m"] == pytest.approx(12.0, abs=0.7) and found[(0, 3)]["step_m"] > 10.0
    assert found[(0, 4)]["shared_m"] == pytest.approx(5.0, abs=0.7) and found[(0, 4)]["step_m"] > 10.0
    # where neither grid holds a height on one side (a roof that returned no pulse) there is no step to give
    dark = np.where(roofs._inside(plans[0], hill.origin, RES, hill.dsm.shape), np.nan, layers["top"])
    unseen = roofs.adjoining(plans[:2], dark, np.where(np.isnan(dark), np.nan, layers["surface"]), hill.origin, RES)
    assert unseen[0]["step_m"] is None
    assert roofs.adjoining(plans[:1], layers["top"], layers["surface"], hill.origin, RES) == []
    # without the highest return the roof surface alone is compared
    assert roofs.adjoining(plans[:2], None, layers["surface"], hill.origin, RES)[0]["step_m"] == pytest.approx(-0.3, abs=0.01)
    # The second outline holds 1.5 m of the first building's roof, over its own roof 2.5 m lower: the
    # cells there hold both, the roof surface takes the lower one and the highest return the upper
    hill, items = _row_on_a_slope([70.0, 67.5])
    hill.dsm[60:84, 80:83] = 70.0
    layers = hill.layers()
    plans = [it["geom"] for it in items]
    assert roofs.adjoining(plans, None, layers["surface"], hill.origin, RES)[0]["step_m"] == pytest.approx(2.5, abs=0.01)
    both = roofs.adjoining(plans, layers["top"], layers["surface"], hill.origin, RES)
    assert both[0]["step_m"] == pytest.approx(0.0, abs=0.01)


def test_level_groups_join_one_roof_and_not_a_row_that_steps():
    def pairs(steps):
        return [{"a": k, "b": k + 1, "shared_m": 12.0, "step_m": s} for k, s in enumerate(steps)]

    assert roofs.level_groups(3, pairs([0.1, -0.2])) == [[0, 1, 2]]
    assert roofs.level_groups(3, pairs([0.1, 1.4])) == [[0, 1]], "a step of 1.4 m is a step"
    assert roofs.level_groups(3, pairs([None, 0.0])) == [[1, 2]], "no measure, no group"
    assert roofs.level_groups(2, pairs([0.61])) == [] and roofs.level_groups(2, pairs([0.59])) == [[0, 1]]
    # four houses stepping 0.4 m each down a street: every pair is level, the row is not (1.2 m end to end)
    assert roofs.level_groups(4, pairs([0.4, 0.4, 0.4])) == [[0, 1], [2, 3]]
    # the most level pairs join first, whatever their order
    assert roofs.level_groups(4, pairs([0.4, 0.1, 0.4])) == [[0, 1, 2]], "0.5 m end to end, and the fourth 0.4 m lower"
    assert roofs.level_groups(4, pairs([0.4, 0.1, 0.4]), rank=[9, 5, 5, 1]) == [[1, 2, 3]]
    assert roofs.level_groups(4, pairs([0.5, 0.1, -0.5])) == [[0, 1, 2, 3]], "0.5 up and 0.5 down: one level within 0.6"
    # of equally level pairs the one with the lower ranks joins first: the groups follow the ranks, not the order
    assert roofs.level_groups(3, pairs([0.4, 0.4])) == [[0, 1]]
    assert roofs.level_groups(3, pairs([0.4, 0.4]), rank=[9, 5, 1]) == [[1, 2]]
    assert roofs.level_groups(0, []) == []


def test_adjoining_buildings_under_one_roof_stand_on_one_base():
    # Two units under one deck at 70.0 m on ground that rises 2 m from party wall to party wall, and a
    # third whose roof is a storey higher
    hill, items = _row_on_a_slope([70.0, 70.0, 73.2])
    own = _built(hill, items)
    assert own[12]["base_m"] - own[11]["base_m"] > 1.0, "each on the low side of its own site"
    assert own[11]["parts"][0]["h"] - own[12]["parts"][0]["h"] > 1.0, "one deck, drawn as a step of over a metre"
    assert {b["base_from"] for b in own.values()} == {"ring"}
    one = _built(hill, items, shared_base=True)
    assert one[11]["base_m"] == one[12]["base_m"], "one deck, one base"
    assert one[11]["parts"][0]["h"] == one[12]["parts"][0]["h"] == pytest.approx(70.0 - one[11]["base_m"], abs=0.02)
    assert one[12]["base_from"] == "shared" and one[11]["base_from"] in ("shared", "ring")
    # the base is that of the two plans taken as one building
    together = shapely.union_all([items[0]["geom"], items[1]["geom"]])
    assert one[11]["base_m"] == pytest.approx(lidar.footprint_base(together, hill.ground, hill.origin, RES), abs=0.005)
    # the third really steps up: it keeps its own base
    assert one[13]["base_m"] == own[13]["base_m"] and one[13]["base_from"] == "ring"
    # with the base at the visible walls the two units are raised as one building too
    seen = _built(hill, items, shared_base=True, base="visible_walls", view_bearing_deg=0)     # looking north: the south walls
    assert seen[11]["base_m"] == seen[12]["base_m"] > one[11]["base_m"] and seen[12]["base_from"] == "shared"
    south = together.bounds[1] - 2.5
    middle = hill.ground_at((together.bounds[0] + together.bounds[2]) / 2, south)
    assert seen[11]["base_m"] == pytest.approx(middle - roofs.BASE_WALL_DROP_M, abs=0.06), "the ground along both south walls"
    alone = _built(hill, items, base="visible_walls", view_bearing_deg=0)
    assert alone[12]["base_m"] - alone[11]["base_m"] == pytest.approx(2.0, abs=0.06), "each raised to its own wall"


def test_a_row_that_steps_down_a_street_keeps_its_bases():
    hill, items = _row_on_a_slope([70.0, 72.0, 74.0, 76.0])      # the roofs step 2 m with the ground
    own = _built(hill, items)
    shared = _built(hill, items, shared_base=True)
    for k in own:
        assert shared[k]["base_m"] == own[k]["base_m"] and shared[k]["base_from"] == "ring"
        assert shared[k]["parts"] == own[k]["parts"]


def test_an_added_piece_takes_the_base_of_the_building_it_stands_against():
    # A house with a footprint, and against its east wall a lower wing that has none, on ground that
    # rises eastward: the wing's own site lies higher than the house's
    hill = Hill(160, 200, origin=(3120.0, -40.0), east=0.2)
    house = hill.cover(hill.box(60, 84, 60, 84), 72.0)
    hill.cover(hill.box(60, 84, 84, 108), 68.5)                  # the wing: 3.5 m lower
    items = [{"id": 21, "geom": house, "source": "microsoft", "group": None}]
    own = roofs.build(items, hill.layers(), hill.ground, hill.origin, RES, options={"snap": False})["buildings"]
    assert [b["source"] for b in own] == ["microsoft", "lidar"]
    step_own = own[0]["parts"][0]["h"] - own[1]["parts"][0]["h"]
    assert own[1]["base_m"] - own[0]["base_m"] > 1.0 and step_own > 4.5, "3.5 m of step drawn as over 4.5 m"
    one = roofs.build(items, hill.layers(), hill.ground, hill.origin, RES,
                      options={"snap": False, "shared_base": True})["buildings"]
    assert one[1]["base_m"] == one[0]["base_m"] == own[0]["base_m"] and one[1]["base_from"] == "attached"
    assert one[0]["base_from"] == "ring" and one[0]["parts"] == own[0]["parts"], "the house is as it was"
    assert one[0]["parts"][0]["h"] - one[1]["parts"][0]["h"] == pytest.approx(3.5, abs=0.02), "the step as it is"


def _house_and_piece_at_a_bank(west_ground, east_ground, bank_col, house_roof, piece_roof):
    """(town, items): a house of 12 x 12 m with a footprint (columns 60 to 84), and against its east wall a
    roof of 10 x 12 m without one (columns 84 to 104). West of column `bank_col` the ground lies at
    `west_ground`, east of it at `east_ground`: a bank that runs north to south. Roofs in metres of elevation."""
    town = Town(160, 220, origin=(3120.0, -40.0))
    town.ground[:] = town.dsm[:] = west_ground
    town.ground[:, bank_col:] = town.dsm[:, bank_col:] = east_ground
    house = town.roof(60, 84, 60, 84, house_roof - GROUND)
    town.roof(60, 84, 84, 104, piece_roof - GROUND)
    return town, [{"id": 31, "geom": house, "source": "microsoft", "group": None}]


def test_an_added_piece_keeps_its_own_base_where_its_buildings_would_take_or_double_its_walls():
    def built(*levels, **options):
        town, items = _house_and_piece_at_a_bank(*levels)
        house, piece = roofs.build(items, town.layers(), town.ground, town.origin, RES,
                                   options={"snap": False, **options})["buildings"]
        assert (house["source"], piece["source"]) == ("microsoft", "lidar")
        return house, piece

    # A low roof against a house, on a bank that falls 8 m under its far wall: its own site is the bank's
    # foot, and 9 m of wall stand there under its roof. On the house's base, 8 m higher, 1 m would be left
    house, own = built(58.0, 50.0, 104, 66.0, 59.0)
    assert house["base_m"] == pytest.approx(58.0, abs=0.05) and own["base_m"] == pytest.approx(50.0, abs=0.05)
    assert own["parts"][0]["h"] == pytest.approx(9.0, abs=0.06)
    house, piece = built(58.0, 50.0, 104, 66.0, 59.0, shared_base=True)
    assert piece["base_m"] == own["base_m"] and piece["base_from"] == own["base_from"] == "ring", \
        "under half its own wall: it keeps its own base"
    assert piece["parts"] == own["parts"]
    # the same piece with its roof at 64 m stands 14 m on its own base and 6 m on the house's: under half
    # still, by a metre. At 67 m (17 m and 9 m) it is over half, and takes the house's base: the step between
    # the two roofs is then drawn as it is
    house, piece = built(58.0, 50.0, 104, 70.0, 64.0, shared_base=True)
    assert piece["base_from"] == "ring" and piece["base_m"] == pytest.approx(50.0, abs=0.05)
    house, piece = built(58.0, 50.0, 104, 70.0, 67.0, shared_base=True)
    assert piece["base_from"] == "attached" and piece["base_m"] == house["base_m"] == pytest.approx(58.0, abs=0.05)
    assert house["parts"][0]["h"] - piece["parts"][0]["h"] == pytest.approx(3.0, abs=0.02)
    # The other way round: a house at the foot of a bank (which runs under its west end) and a low roof on
    # the bank above it. On the house's base, 8 m lower, its 3.5 m of wall would be drawn 11.5 m high
    house, own = built(50.0, 58.0, 64, 66.0, 61.5)
    assert own["base_m"] == pytest.approx(58.0, abs=0.05) and own["parts"][0]["h"] == pytest.approx(3.5, abs=0.06)
    house, piece = built(50.0, 58.0, 64, 66.0, 61.5, shared_base=True)
    assert piece["base_m"] == own["base_m"] and piece["base_from"] == "ring", "over one and a half times its own wall"
    assert house["base_m"] == pytest.approx(50.0, abs=0.05)
    # 16 m of wall on its own base and 24 m on the house's are one and a half times: it takes the house's
    house, piece = built(50.0, 58.0, 64, 80.0, 74.0, shared_base=True)
    assert piece["base_from"] == "attached" and piece["base_m"] == house["base_m"]
    house, piece = built(50.0, 58.0, 64, 80.0, 73.0, shared_base=True)
    assert piece["base_from"] == "ring", "15 m and 23 m: over one and a half times"
    assert (roofs.BASE_ATTACH_MIN, roofs.BASE_ATTACH_MAX) == (0.5, 1.5)


def test_a_piece_under_its_buildings_roof_keeps_that_base_beside_a_taller_neighbour():
    # A house with a footprint, a piece without one that carries the house's roof on to the east, and east of
    # the piece a taller building with a footprint that shares the longer wall with it. The piece is one
    # building with the house (one level roof), and does not take the taller neighbour's base
    hill = Hill(160, 220, origin=(3120.0, -40.0), east=0.2)
    house = hill.cover(hill.box(64, 80, 60, 84), 72.0)            # 12 x 8 m
    hill.cover(hill.box(60, 84, 84, 104), 72.0)                   # the piece: 10 x 12 m, the same roof
    tall = hill.cover(hill.box(60, 84, 104, 128), 78.0)           # 12 x 12 m, 6 m higher
    items = [{"id": 61, "geom": house, "source": "microsoft", "group": None},
             {"id": 62, "geom": tall, "source": "microsoft", "group": None}]
    built = roofs.build(items, hill.layers(), hill.ground, hill.origin, RES, options={"snap": False, "shared_base": True})
    by_source = {(b["source"], b["id"] if b["source"] != "lidar" else 0): b for b in built["buildings"]}
    piece = by_source[("lidar", 0)]
    assert piece["base_from"] == "shared" and piece["base_m"] == by_source[("microsoft", 61)]["base_m"]
    assert by_source[("microsoft", 62)]["base_from"] == "ring" and by_source[("microsoft", 62)]["base_m"] != piece["base_m"]
    assert piece["parts"][0]["h"] == by_source[("microsoft", 61)]["parts"][0]["h"], "one roof, drawn level"


def test_an_added_piece_between_two_buildings_takes_the_base_of_the_one_it_shares_its_longer_wall_with():
    # A deck without a footprint between two houses, on ground that rises eastward: the west house shares 8 m
    # of wall with it, the east house 3 m. Both stand a storey over the deck (no roof is level with it)
    hill = Hill(160, 240, origin=(3120.0, -40.0), east=0.1)
    west = hill.cover(hill.box(60, 84, 60, 84), 70.0)             # 12 x 12 m
    hill.cover(hill.box(62, 78, 84, 108), 66.0)                   # the deck: 12 m long, 8 m against the west house
    east = hill.cover(hill.box(72, 96, 108, 132), 71.0)           # 12 x 12 m: rows 72 to 78 against the deck, 3 m
    items = [{"id": 81, "geom": west, "source": "microsoft", "group": None},
             {"id": 82, "geom": east, "source": "microsoft", "group": None}]
    for order in (items, items[::-1]):
        built = roofs.build(order, hill.layers(), hill.ground, hill.origin, RES, options={"snap": False, "shared_base": True})
        by = {b["id"] if b["source"] != "lidar" else "deck": b for b in built["buildings"]}
        assert by[81]["base_m"] < by[82]["base_m"] - 1.0, "(the two houses stand on bases over a metre apart)"
        assert by["deck"]["base_from"] == "attached" and by["deck"]["base_m"] == by[81]["base_m"], "the west house: 8 m of wall"
    pairs = roofs.adjoining([west, hill.box(62, 78, 84, 108), east], hill.layers()["top"], hill.layers()["surface"], hill.origin, RES)
    assert [(p["a"], p["b"], round(p["shared_m"])) for p in pairs] == [(0, 1, 8), (1, 2, 3)]
    # with the east house against 10 m of it and the west house against 7 m, it is the east house's
    hill = Hill(160, 240, origin=(3120.0, -40.0), east=0.1)
    west = hill.cover(hill.box(60, 76, 60, 84), 70.0)             # rows 62 to 76 against the deck: 7 m
    hill.cover(hill.box(62, 82, 84, 108), 66.0)                   # the deck: 10 m deep now, all of it against the east house
    east = hill.cover(hill.box(56, 96, 108, 132), 71.0)
    built = roofs.build([{"id": 81, "geom": west, "source": "microsoft", "group": None},
                         {"id": 82, "geom": east, "source": "microsoft", "group": None}],
                        hill.layers(), hill.ground, hill.origin, RES, options={"snap": False, "shared_base": True})
    by = {b["id"] if b["source"] != "lidar" else "deck": b for b in built["buildings"]}
    assert by["deck"]["base_from"] == "attached" and by["deck"]["base_m"] == by[82]["base_m"] != by[81]["base_m"]


def test_two_added_pieces_against_each_other_keep_their_own_bases():
    # Two roofs without a footprint, one against the other and 3 m apart in height, on ground that rises
    # eastward; no building with a footprint stands near. Neither is the other's building: an added piece
    # takes the base of a footprint building only
    hill = Hill(160, 240, origin=(3120.0, -40.0), east=0.2)
    hill.cover(hill.box(60, 84, 60, 84), 70.0)
    hill.cover(hill.box(60, 84, 85, 109), 67.0)                   # (half a metre on: two pieces of roof)
    own = roofs.build([], hill.layers(), hill.ground, hill.origin, RES, options={"snap": False})["buildings"]
    assert [b["source"] for b in own] == ["lidar", "lidar"] and abs(own[0]["base_m"] - own[1]["base_m"]) > 1.0
    both = roofs.build([], hill.layers(), hill.ground, hill.origin, RES, options={"snap": False, "shared_base": True})["buildings"]
    assert [(b["base_m"], b["base_from"]) for b in both] == [(b["base_m"], "ring") for b in own]
    assert [b["parts"] for b in both] == [b["parts"] for b in own]
    # ... also where a house with a footprint stands against one of the two: that one takes the house's base,
    # the other keeps its own (it does not take the base of the piece beside it)
    house = hill.cover(hill.box(60, 84, 36, 60), 74.0)
    three = roofs.build([{"id": 91, "geom": house, "source": "microsoft", "group": None}], hill.layers(), hill.ground,
                        hill.origin, RES, options={"snap": False, "shared_base": True})["buildings"]
    by_e = sorted(three, key=lambda b: b["geom"].centroid.x)
    assert [b["source"] for b in by_e] == ["microsoft", "lidar", "lidar"]
    assert by_e[1]["base_from"] == "attached" and by_e[1]["base_m"] == by_e[0]["base_m"]
    assert by_e[2]["base_from"] == "ring" and by_e[2]["base_m"] == pytest.approx(max(b["base_m"] for b in own), abs=0.05)


def test_two_added_pieces_under_one_roof_take_the_base_of_their_building_together():
    # A house with a footprint; against its east wall a lower wing without one, and east of that, behind a
    # gap of half a metre in the roof, more of the same wing: two pieces of roof, level with each other
    hill = Hill(160, 240, origin=(3120.0, -40.0), east=0.2)
    house = hill.cover(hill.box(60, 84, 60, 84), 74.0)
    hill.cover(hill.box(60, 84, 84, 104), 69.0)                   # first piece: against the house, 5 m lower
    hill.cover(hill.box(60, 84, 105, 125), 69.0)                  # second piece: the same roof, 0.5 m on
    items = [{"id": 71, "geom": house, "source": "microsoft", "group": None}]
    own = roofs.build(items, hill.layers(), hill.ground, hill.origin, RES, options={"snap": False})["buildings"]
    one = roofs.build(items, hill.layers(), hill.ground, hill.origin, RES,
                      options={"snap": False, "shared_base": True})["buildings"]
    assert [b["source"] for b in one] == ["microsoft", "lidar", "lidar"] and len({b["base_m"] for b in own}) == 3
    assert {b["base_m"] for b in one} == {own[0]["base_m"]}, "the house's base, for both"
    assert [b["base_from"] for b in one] == ["ring", "attached", "attached"]
    assert one[1]["parts"][0]["h"] == one[2]["parts"][0]["h"] == pytest.approx(one[0]["parts"][0]["h"] - 5.0, abs=0.02)


def test_on_level_ground_the_visible_walls_leave_the_base_alone():
    # The ground at the walls less BASE_WALL_DROP_M lies under the ring's base: the base is never lowered
    town = Town(120, 140, origin=(-812.0, 431.5))
    items = [{"id": 5, "geom": town.roof(40, 60, 50, 74, 6.0), "source": "microsoft", "group": None}]
    for bearing in (0, 54, 180, 270):
        (b,) = roofs.build(items, town.layers(), town.ground, town.origin, RES,
                           options={"snap": False, "base": "visible_walls", "view_bearing_deg": bearing})["buildings"]
        assert b["base_m"] == GROUND and b["base_from"] == "ring" and b["parts"][0]["h"] == pytest.approx(6.0, abs=0.01)
    # two units under one deck are one building to that rule, and stay on the ring's base as well
    town = Town(120, 160, origin=(-812.0, 431.5))
    pair = [{"id": 5 + k, "geom": town.roof(40, 60, 50 + 24 * k, 74 + 24 * k, 6.0), "source": "microsoft", "group": None}
            for k in (0, 1)]
    for b in roofs.build(pair, town.layers(), town.ground, town.origin, RES, options={
            "snap": False, "base": "visible_walls", "view_bearing_deg": 54, "shared_base": True})["buildings"]:
        assert b["base_m"] == GROUND and b["base_from"] == "ring" and b["parts"][0]["h"] == pytest.approx(6.0, abs=0.01)


# ------------------------------------------------------------------ the whole pipeline


def _town_with_everything():
    town = Town(200, 280)
    from shapely.affinity import translate

    house = town.gable(20, 40, 20, 44)                      # its outline sits 0.5 m east of it
    hall = town.roof(60, 90, 30, 70, 9.0)
    shed = town.roof(100, 108, 30, 38, 2.6)
    lot = town.box(120, 150, 30, 90)                        # nothing stands here
    town.roof(120, 150, 150, 190, 5.0)                      # no footprint
    items = [{"id": 101, "geom": translate(house, 0.5, 0.0), "source": "microsoft", "group": ("microsoft", "a")},
             {"id": 102, "geom": hall, "source": "microsoft", "group": ("microsoft", "b")},
             {"id": 103, "geom": shed, "source": "dvrpc", "group": ("dvrpc", "c")},
             {"id": 104, "geom": lot, "source": "dvrpc", "group": ("dvrpc", "d")}]
    return town, items, house


def _json_ready(value):
    """A result with its geometries as WKT and nothing else changed: json.dumps of it fails on a
    numpy number or boolean that a rule let through."""
    if hasattr(value, "wkt"):
        return value.wkt
    if isinstance(value, dict):
        return {k: _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    return value


def _plain(result):
    """A result as JSON text, geometries as WKT."""
    def clean(v):
        if hasattr(v, "wkt"):
            return v.wkt
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        if isinstance(v, np.generic):
            return v.item()
        return v

    return json.dumps(clean(result), sort_keys=True)


def test_build_snaps_drops_adds_and_shapes():
    town, items, house = _town_with_everything()
    layers = town.layers()
    lc = np.full(town.dsm.shape, 5, np.uint8)
    result = roofs.build(items, layers, town.ground, town.origin, RES, landcover=lc)
    kept = {b["id"]: b for b in result["buildings"]}
    assert [b["id"] for b in result["buildings"]][:3] == [101, 102, 103], "file order, added ones last"
    assert [d["id"] for d in result["dropped"]] == [104] and result["dropped"][0]["why"] == "no roof evidence"
    (new,) = [b for b in result["buildings"] if b["source"] == "lidar"]
    (piece,) = result["added"]
    assert new["id"] == piece["id"] == roofs.lidar_id(piece["e"], piece["n"]), "from the point of the piece's cells"
    assert 100_000_000 <= new["id"] <= 999_999_999 and new["id"] not in (101, 102, 103, 104)
    assert new["flags"]["new_since_photo"] and new["roof_m2"] == pytest.approx(300.0, abs=12.0)
    assert [a["id"] for a in result["added"]] == [new["id"]] and result["added"][0]["height_m"] == pytest.approx(5.0, abs=0.05)
    # the house was moved back onto its roof and shaped as a gable
    assert kept[101]["flags"]["snapped_m"] == pytest.approx([-0.5, 0.0], abs=0.13)
    assert kept[101]["geom"].symmetric_difference(house).area < 0.08 * house.area
    assert kept[101]["form"] == "pitched" and {"body", "roof", "gable"} <= {p["kind"] for p in kept[101]["parts"]}
    assert kept[101]["base_m"] == pytest.approx(GROUND, abs=0.01) and kept[101]["base_from"] == "ring"
    assert 6.1 <= kept[101]["eave_m"] <= 6.7 and 8.4 <= kept[101]["top_m"] <= 8.9
    assert kept[102]["form"] == "flat" and [p["kind"] for p in kept[102]["parts"]] == ["body"]
    assert kept[102]["parts"][0]["h"] == pytest.approx(9.0, abs=0.05) and kept[102]["flags"]["snapped_m"] is None
    assert kept[103]["parts"][0]["h"] == pytest.approx(2.6, abs=0.05), "a 16 m2 shed of one storey survives"
    for b in result["buildings"]:
        assert not b["flags"]["default_height"] and not b["flags"]["partial"]
        for p in b["parts"]:
            assert set(p) == {"polys", "h", "z0", "kind", "segment"} and p["h"] > p["z0"] >= 0.0
            assert p["kind"] in ("body", "block", "roof", "gable")
            assert len(p["polys"]) == 1, "a part is one polygon, as lidar.building_parts makes them"
    # the same input gives the same output
    again = roofs.build(items, layers, town.ground, town.origin, RES, landcover=lc)
    assert _plain(again) == _plain(result)


def test_every_step_of_build_can_be_switched_off():
    town, items, _ = _town_with_everything()
    layers = town.layers()

    def run(**options):
        return roofs.build(items, layers, town.ground, town.origin, RES, options=options)

    no_snap = {b["id"]: b for b in run(snap=False)["buildings"]}
    assert no_snap[101]["flags"]["snapped_m"] is None and no_snap[101]["geom"].equals(items[0]["geom"])
    assert run(snap=False)["snap"] == []
    no_drop = run(drop=False)
    assert no_drop["dropped"] == [] and 104 in {b["id"] for b in no_drop["buildings"]}
    lot = next(b for b in no_drop["buildings"] if b["id"] == 104)
    assert lot["flags"]["default_height"] and lot["parts"][0]["h"] == 7.0 and lot["form"] == "flat"
    assert run(drop=False, default_height_m=5.5)["buildings"][3]["parts"][0]["h"] == 5.5
    no_add = run(add=False)
    assert all(b["source"] != "lidar" for b in no_add["buildings"]) and no_add["added"] == []
    boxes = run(shape=False)
    assert all(len(b["parts"]) == 1 and b["parts"][0]["kind"] == "body" for b in boxes["buildings"])
    gable_box = next(b for b in boxes["buildings"] if b["id"] == 101)
    assert 7.0 <= gable_box["parts"][0]["h"] <= 8.0, "one prism at the median of the roof"
    coarse = next(b for b in run(tier_m=1.5, gable_m=0.0)["buildings"] if b["id"] == 101)
    fine = next(b for b in run()["buildings"] if b["id"] == 101)
    assert len(coarse["parts"]) < len(fine["parts"]) and not [p for p in coarse["parts"] if p["kind"] == "gable"]
    with pytest.raises(ValueError, match="unknown roofs options"):
        run(tiers=3)


def test_build_passes_straight_levels_on_to_the_shapes():
    hill = Hill(200, 200, origin=(-812.0, 431.5))
    centre = (hill.origin[0] + 50.0, hill.origin[1] - 50.0)
    hall = hill.cover(_turned(box(-12, -8, 12, 8), 20.0, centre), GROUND + 6.0)
    hill.cover(_turned(box(-8, -3, -2, 3), 20.0, centre), GROUND + 14.0)          # a tower of 6 x 6 m on it
    items = [{"id": 8, "geom": hall, "source": "microsoft", "group": None}]

    def tower(**options):
        (b,) = roofs.build(items, hill.layers(), hill.ground, hill.origin, RES, options={"snap": False, **options})["buildings"]
        return _poly(next(p for p in b["parts"] if round(p["h"]) == 14)["polys"][0])

    assert _corners(tower()) >= 8, "traced from the cells"
    square = tower(straight_levels=True)
    assert _corners(square) == 4 and _square_to(square, 20.0) and square.area == pytest.approx(36.0, abs=4.0)


def test_build_hands_the_highest_return_the_photo_and_the_land_cover_to_the_shapes():
    # a hall with what is left of a crown on its roof, and a house whose outline takes in a low deck
    # (0.9 m: no roof surface) and one column of the neighbour's roof beside it
    town = Town(140, 160, origin=(-812.0, 431.5))
    hall = town.roof(20, 60, 20, 100, 6.0)
    town.roof(30, 36, 30, 36, 11.0)
    house = town.roof(80, 96, 20, 40, 4.2)
    town.dsm[96:106, 28:33] = GROUND + 0.9
    town.roof(96, 106, 33, 34, 8.6)
    items = [{"id": 1, "geom": hall, "source": "microsoft", "group": None},
             {"id": 2, "geom": house.union(town.box(96, 106, 28, 34)), "source": "microsoft", "group": None}]
    layers = town.layers()
    green = np.full(town.dsm.shape, 0.04, np.float32)
    green[30:36, 30:36] = 0.55
    canopy = np.full(town.dsm.shape, 7, np.uint8)
    canopy[30:36, 30:36] = 3

    def built(layers=layers, **kw):
        result = roofs.build(items, layers, town.ground, town.origin, RES, options={"snap": False, "add": False}, **kw)
        return {b["id"]: b for b in result["buildings"]}

    plain = built()
    assert [h for h, _ in _walls(plain[1])] == [6.0, 11.0] and plain[1]["flags"]["crowns"] == 0
    assert _walls(plain[2]) == [(4.2, pytest.approx(84.0, abs=2.0))] and plain[2]["flags"]["lowered"] == 1, \
        "the highest return is one of the layers: nothing stands on the deck"
    assert plain[1]["flags"]["lowered"] == 0 and plain[1]["flags"]["needles"] == 0
    blind = built(layers={k: v for k, v in layers.items() if k != "top"})
    assert [h for h, _ in _walls(blind[2])] == [4.2, 8.6] and blind[2]["flags"]["lowered"] == 0, \
        "without that layer the deck is filled from the neighbour's roof edge, as it was"
    for kw in ({"ndvi": green}, {"landcover": canopy}, {"ndvi": green, "landcover": canopy}):
        seen = built(**kw)
        assert _walls(seen[1]) == [(6.0, 800.0)] and seen[1]["flags"]["crowns"] == 1 and seen[1]["top_m"] == 6.0
        assert _walls(seen[2]) == _walls(plain[2])


# ------------------------------------------------------------------ reviewed shapes: round plans and spires


def _tank(diameter=20.0, wall=28.0, dome=2.5):
    """(town, centre, square footprint): a round tank of `diameter` metres on a grid away from 0,
    its wall `wall` metres high under a dome that rises `dome` metres more, and the square of
    17.5 m that the footprint file draws around it."""
    town = Hill(160, 200, origin=(-812.0, 431.5))
    e, n = town.origin[0] + 50.0, town.origin[1] - 40.0
    rows, cols = np.mgrid[0:town.rows, 0:town.cols]
    d = np.hypot(town.origin[0] + (cols + 0.5) * RES - e, town.origin[1] - (rows + 0.5) * RES - n)
    from shapely.geometry import Point

    town.cover(Point(e, n).buffer(diameter / 2, 32), GROUND + wall + dome * (1 - (2 * d / diameter) ** 2))
    return town, (e, n), box(e - 8.75, n - 8.75, e + 8.75, n + 8.75)


def test_a_reviewed_round_plan_replaces_the_square_footprint_of_a_tank():
    town, (e, n), square = _tank()
    items = [{"id": 7, "geom": square, "source": "microsoft", "group": None}]
    layers = town.layers()

    def built(**options):
        return roofs.build(items, layers, town.ground, town.origin, RES, options={"snap": False, **options})

    (today,) = built()["buildings"]
    assert _corners(today["geom"]) == 4 and today["geom"].area == pytest.approx(306.25, abs=0.1), "a square tower"
    result = built(shapes=[{"kind": "round", "e": e, "n": n, "diameter_m": 20.0, "name": "the tank"}])
    (tank,) = result["buildings"]
    assert (tank["id"], tank["source"]) == (7, "microsoft") and tank["flags"]["shape"] == "round"
    assert _corners(tank["geom"]) == roofs.ROUND_SIDES == 24
    assert tank["geom"].area == pytest.approx(np.pi * 100.0, abs=0.05), "the circle's own area"
    radii = [np.hypot(x - e, y - n) for x, y in tank["geom"].exterior.coords]
    assert max(radii) - min(radii) < 1e-6 and 10.0 < radii[0] < 10.1, "a regular polygon about the reviewed centre"
    body, *tiers = tank["parts"]
    assert body["kind"] == "body" and _part_area(body) == pytest.approx(tank["geom"].area, abs=0.2)
    assert body["h"] == pytest.approx(today["eave_m"], abs=0.3) and tank["top_m"] == pytest.approx(today["top_m"], abs=0.1)
    assert len(tiers) >= 3 and all(t["kind"] == "roof" for t in tiers), "the dome in tiers, and no gable slab on a round wall"
    for below, above in zip([body] + tiers, tiers):
        assert _poly(above["polys"][0]).buffer(-0.05).within(_poly(below["polys"][0]).buffer(0.05))
        assert _corners(_poly(above["polys"][0])) >= 12, "round tiers"
    assert result["shapes"] == [{"kind": "round", "e": e, "n": n, "diameter_m": 20.0, "name": "the tank",
                                 "applied": True, "building": 7, "plans_joined": [7], "standing": pytest.approx(1.0, abs=0.02)}]
    # A reviewed circle is set by eye. One that is a metre off still lies on the tank; one that is 3 m off
    # would stand 30 m tall over open ground along one side, and say nothing of it: the build stops instead
    near = built(shapes=[{"kind": "round", "e": e + 1.0, "n": n, "diameter_m": 20.0}])
    assert near["shapes"][0]["applied"] and 0.9 <= near["shapes"][0]["standing"] < 0.97
    for off, size in (((3.0, 0.0), 20.0), ((0.0, -6.0), 20.0), ((10.0, 0.0), 20.0), ((0.0, 0.0), 26.0)):
        with pytest.raises(ValueError, match="stands as high as half its top"):
            built(shapes=[{"kind": "round", "e": e + off[0], "n": n + off[1], "diameter_m": size, "name": "the tank"}])
    with pytest.raises(ValueError, match="the tank"):
        built(shapes=[{"kind": "round", "e": e + 3.0, "n": n, "diameter_m": 20.0, "name": "the tank"}])
    with pytest.raises(ValueError, match="0.00 of the circle stands as high as half its top"):
        built(shapes=[{"kind": "round", "e": e + 30.0, "n": n, "diameter_m": 20.0}])          # over open ground
    with pytest.raises(ValueError, match="no plan lies half inside"):
        built(shapes=[{"kind": "round", "e": e + 80.0, "n": n, "diameter_m": 20.0}])          # off the grid
    assert roofs.ROUND_MIN_STANDING == 0.9
    # standing_share: what stands of a plan, by the highest return over the ground
    height = layers["top"] - layers["filled"]
    assert roofs.standing_share(roofs.round_plan(e, n, 20.0), height, town.origin, RES) == pytest.approx(1.0, abs=0.02)
    assert roofs.standing_share(roofs.round_plan(e + 5.0, n, 20.0), height, town.origin, RES) == pytest.approx(0.69, abs=0.03)
    assert roofs.standing_share(roofs.round_plan(e + 30.0, n, 20.0), height, town.origin, RES) == 0.0
    assert roofs.standing_share(roofs.round_plan(e + 80.0, n, 20.0), height, town.origin, RES) is None
    mast = height.copy()
    mast[80, 100] += 40.0                                   # a mast on the dome is not its top
    assert roofs.standing_share(roofs.round_plan(e, n, 20.0), mast, town.origin, RES) == pytest.approx(1.0, abs=0.02)
    dark = np.where(roofs._inside(roofs.round_plan(e, n, 16.0), town.origin, RES, height.shape), np.nan, height)
    assert roofs.standing_share(roofs.round_plan(e, n, 16.0), dark, town.origin, RES) is None, "no return: nothing to say"
    # the result is plain data but for its geometries: it goes into a JSON cache as it is
    json.dumps(_json_ready(result))
    assert result["dropped"] == [] and not tank["flags"]["partial"]
    # the options given are not touched, and come back as they were
    assert result["options"]["shapes"] == ({"kind": "round", "e": e, "n": n, "diameter_m": 20.0, "name": "the tank"},)
    # the reviewed outline is the plan, also where the survey saw no roof over a part of it: with a twelfth
    # of the dome at its east rim open to the ground, the plan drawn from the roof alone would lose that bite
    open_rim = (slice(72, 88), slice(113, 120))
    assert np.isnan(town.ground[open_rim]).sum() > 90, "(the bite lies on the tank)"
    town.dsm[open_rim] = town.low[open_rim] = town.ground[open_rim] = GROUND
    layers = town.layers()
    (bitten,) = built()["buildings"]
    assert bitten["geom"].area < 300.0 and bitten["flags"]["partial"], "(the square footprint is trimmed)"
    bite = built(shapes=[{"kind": "round", "e": e, "n": n, "diameter_m": 20.0}])
    (whole,) = bite["buildings"]
    assert _corners(whole["geom"]) == 24 and whole["geom"].area == pytest.approx(np.pi * 100.0, abs=0.05)
    assert not whole["flags"]["partial"] and 0.9 < bite["shapes"][0]["standing"] < 0.94
    # a shape that says nothing usable stops the build by name
    for bad, word in (({"kind": "dome", "e": e, "n": n}, "kind"), ({"kind": "round", "e": e, "n": n}, "diameter_m"),
                      ({"kind": "round", "e": e, "n": n, "diameter_m": 0}, "positive"),
                      ({"kind": "spire", "e": e, "n": n, "radius_m": 3.0, "levels": 2.5}, "levels")):
        with pytest.raises(ValueError, match=word):
            built(shapes=[bad])


def test_a_round_plan_takes_in_every_plan_inside_it_and_cuts_its_neighbours():
    # A digester dome of 14 m: the footprint file has a piece of 4 x 5 m over one side of it, the rest is
    # found as a roof without a footprint. A shed's outline reaches 1.5 m into the circle.
    from shapely.geometry import Point

    town, (e, n), _ = _tank(diameter=14.0, wall=5.0, dome=1.2)
    piece = box(e - 4.5, n - 2.5, e - 0.5, n + 2.5)
    shed = box(e - 3.0, n + 5.5, e + 3.0, n + 11.5)
    town.cover(shed.difference(Point(e, n).buffer(7.0, 32)), GROUND + 3.2)
    items = [{"id": 3, "geom": piece, "source": "dvrpc", "group": None},
             {"id": 4, "geom": shed, "source": "microsoft", "group": None}]
    layers = town.layers()

    def built(**options):
        return roofs.build(items, layers, town.ground, town.origin, RES, options={"snap": False, **options})

    today = built()
    assert sorted(b["source"] for b in today["buildings"]) == ["dvrpc", "lidar", "microsoft"], "one dome in two halves"
    result = built(shapes=[{"kind": "round", "e": e, "n": n, "diameter_m": 14.0}])
    dome, hut = result["buildings"]
    assert (dome["id"], dome["source"]) == (3, "dvrpc"), "the footprint's building stands for the dome"
    assert _corners(dome["geom"]) == 24 and dome["geom"].area == pytest.approx(np.pi * 49.0, abs=0.05)
    assert not dome["flags"]["new_since_photo"] and dome["top_m"] == pytest.approx(6.1, abs=0.2)
    assert [p["kind"] for p in dome["parts"]][:2] == ["body", "roof"]
    assert _part_area(dome["parts"][0]) == pytest.approx(dome["geom"].area, abs=0.2)
    (gone,) = result["dropped"]
    assert gone["why"] == "inside a reviewed round plan" and gone["source"] == "lidar"
    (report,) = result["shapes"]
    assert report["applied"] and report["building"] == 3 and report["plans_joined"] == [3, gone["id"]]
    assert hut["id"] == 4 and hut["geom"].intersection(dome["geom"]).area < 1e-6, "the shed gives way to the circle"
    assert hut["geom"].area == pytest.approx(shed.area - shed.intersection(dome["geom"]).area, abs=0.05)
    assert hut["geom"].area < shed.area - 5
    assert report["standing"] == pytest.approx(1.0, abs=0.03)
    # A circle in which no plan lies (half of one or more) is no building of its own: the roof there has
    # neither a footprint nor was it found as a roof without one, or the circle is a part of a larger plan.
    # The build stops and says so (a circle 10 m off its tank used to be a new building beside the tank)
    circle = {"kind": "round", "e": e, "n": n, "diameter_m": 14.0}
    with pytest.raises(ValueError, match="no plan lies half inside"):
        roofs.build([], layers, town.ground, town.origin, RES, options={"snap": False, "add": False, "shapes": [circle]})
    # found as a roof without a footprint, it is a plan, and the circle is its building
    (found,) = roofs.build([], layers, town.ground, town.origin, RES, options={"snap": False, "shapes": [circle]})["buildings"][:1]
    assert found["source"] == "lidar" and _corners(found["geom"]) == 24 and found["flags"]["shape"] == "round"
    # what is reported does not depend on the order of the footprints: a second piece of the footprint file
    # on the dome, as large as the first
    twin = {"id": 5, "geom": box(e + 0.5, n - 2.5, e + 4.5, n + 2.5), "source": "microsoft", "group": None}
    one, other = (roofs.build(order, layers, town.ground, town.origin, RES, options={"snap": False, "shapes": [circle]})
                  for order in (items + [twin], [twin] + items[::-1]))
    assert one["shapes"] == other["shapes"] and one["shapes"][0]["plans_joined"][:2] == [3, 5]
    assert [b["id"] for b in one["buildings"]] == [3, 4] and one["shapes"][0]["building"] == 3
    assert sorted(b["id"] for b in other["buildings"]) == [3, 4]


def _church():
    """(town, hall, the spire's place): a hall at 6 m with a tower of 6 x 6 m that rises as a
    pyramid from 14 m at its rim to 25 m at its middle: four cells a metre, steeper than
    shape_building takes for one roof."""
    town = Town(120, 140, origin=(-812.0, 431.5))
    hall = town.roof(20, 60, 20, 100, 6.0)
    rows, cols = np.mgrid[30:42, 40:52]
    out = np.maximum(np.abs(rows - 35.5), np.abs(cols - 45.5)) * RES     # 0.25 to 2.75 m from the tower's middle
    town.roof(30, 42, 40, 52, 14.0 + 12.0 * (1 - out / 3.0))
    return town, hall, (town.origin[0] + 46 * RES, town.origin[1] - 36 * RES)


def test_spire_prisms_follow_the_raw_surface_from_its_foot_to_its_peak():
    town, hall, (e, n) = _church()
    top = town.layers()["top"] - np.float32(GROUND)
    foot, peak, prisms = roofs.spire_prisms(hall, top, town.origin, RES, e, n, 5.0, 4)
    assert peak == pytest.approx(25.0)
    assert foot == pytest.approx(6.5), "the whole tower lies within 5 m; under 6.5 m it is the hall"
    assert [round(z0, 2) for z0, _, _ in prisms] == [6.5, 11.12, 15.75, 20.38] and prisms[-1][1] == peak
    assert all(a[1] == b[0] for a, b in zip(prisms, prisms[1:])), "each prism on the one below"
    areas = [square.area for _, _, square in prisms]
    assert areas == pytest.approx([36.0, 36.0, 16.0, 4.0]), "as wide as the raw surface at each prism's mid height"
    for (_, _, below), (_, _, above) in zip(prisms, prisms[1:]):
        assert above.buffer(-0.01).within(below) and _corners(above) == 4
    assert all(square.centroid.distance(shapely.Point(e, n)) < 0.01 for _, _, square in prisms)
    # The radius is measured from the peak that was found, not from the point given: a point that is off by
    # less than the radius finds the same peak, and gives the same spire
    for de, dn in ((0.5, 0.0), (0.0, -1.5), (-2.0, 2.0), (3.0, 0.0), (-3.0, -3.0)):
        off_foot, off_peak, off_prisms = roofs.spire_prisms(hall, top, town.origin, RES, e + de, n + dn, 5.0, 4)
        assert (off_foot, off_peak) == (foot, peak), f"the point {de}, {dn} m off"
        assert all(a.equals(b) for (_, _, a), (_, _, b) in zip(prisms, off_prisms))
    # a smaller radius takes the tip alone: from where the pyramid is narrower than the radius
    foot, peak, prisms = roofs.spire_prisms(hall, top, town.origin, RES, e, n, 2.5, 4)
    assert foot == pytest.approx(17.5) and [square.area for _, _, square in prisms] == pytest.approx([16.0, 9.0, 4.0, 1.0])
    assert roofs.spire_prisms(hall, top, town.origin, RES, e, n, 2.5, 1)[2][0][2].area == pytest.approx(4.0), \
        "one prism: as wide as the pyramid half way up"
    # where nothing rises over the roof there is no spire
    assert roofs.spire_prisms(hall, top, town.origin, RES, e + 20.0, n, 5.0, 4) is None
    # on a building turned against the grid the prisms are square to the building
    hill = Hill(160, 160, origin=FAR)
    centre = (FAR[0] + 40.0, FAR[1] - 40.0)
    nave = hill.cover(_turned(box(-15, -8, 15, 8), 30.0, centre), GROUND + 6.0)
    u, v = _axes(hill.dsm.shape, hill.origin, centre, 30.0)
    out = np.maximum(np.abs(u), np.abs(v))
    hill.cover(_turned(box(-3, -3, 3, 3), 30.0, centre), GROUND + 14.0 + 12.0 * (1 - out / 3.0))
    _, _, turned = roofs.spire_prisms(nave, hill.layers()["top"] - np.float32(GROUND), hill.origin, RES, *centre, 5.0, 3)
    assert all(_square_to(square, 30.0) for _, _, square in turned) and turned[0][2].area == pytest.approx(36.0, abs=4.0)


def test_a_reviewed_spire_stands_on_the_building_and_reaches_the_peak():
    town, hall, (e, n) = _church()
    items = [{"id": 9, "geom": hall, "source": "microsoft", "group": None}]
    layers = town.layers()

    def built(*shapes):
        return roofs.build(items, layers, town.ground, town.origin, RES, options={"snap": False, "shapes": list(shapes)})

    (today,) = built()["buildings"]
    assert today["top_m"] == pytest.approx(6.0, abs=0.05), "the steeple is too steep for a roof and too thin for a level: gone"
    spire = {"kind": "spire", "e": e, "n": n, "radius_m": 5.0, "levels": 4}
    result = built(spire)
    (church,) = result["buildings"]
    assert church["top_m"] == pytest.approx(25.0, abs=0.01) and church["eave_m"] == today["eave_m"]
    assert church["flags"]["shape"] == "spire" and "shape" not in today["flags"]
    # Up to 15.75 m the steeple is as wide as at its foot: that is a tower, with walls. It is a block from
    # the ground like any tower (it wears the facade); only what tapers above it is spire
    (tower,) = [p for p in church["parts"] if p["kind"] == "block"]
    assert (tower["z0"], tower["h"], tower["segment"]) == (0.0, 15.75, 0) and _part_area(tower) == pytest.approx(36.0, abs=0.05)
    stages = [p for p in church["parts"] if p["kind"] == "spire"]
    assert len(stages) == 2 and [p["segment"] for p in stages] == [0, 0]
    assert stages[0]["z0"] == tower["h"], "on the tower: it does not float above it"
    assert all(a["h"] == b["z0"] for a, b in zip(stages, stages[1:])) and stages[-1]["h"] == church["top_m"]
    assert [_part_area(p) for p in stages] == pytest.approx([16.0, 4.0], abs=0.05)
    assert [p for p in church["parts"] if p["kind"] not in ("spire", "block")] == today["parts"], "the hall is as it was"
    (report,) = result["shapes"]
    assert report == {**spire, "applied": True, "building": 9, "foot_m": 6.5, "peak_m": 25.0, "tower_m": 15.75,
                      "peak_off_m": 0.0}, "the point given is the middle of the four highest cells"
    json.dumps(_json_ready(result))
    # a spire where no building stands, and one where nothing rises, say so and change nothing
    for nowhere in ({**spire, "e": e + 200.0}, {**spire, "e": e + 20.0}):
        missed = built(nowhere)
        assert missed["shapes"][0]["applied"] is False and missed["buildings"][0]["parts"] == today["parts"]
    assert built({**spire, "e": e + 200.0})["shapes"][0]["building"] is None
    assert built({**spire, "e": e + 20.0})["shapes"][0]["building"] == 9
    # the reports come in the order of the reviewed shapes, whatever the order of the footprints: a second
    # church 25 m south of the first
    chapel = town.roof(70, 110, 20, 100, 6.0)
    rows, cols = np.mgrid[80:92, 40:52]
    town.roof(80, 92, 40, 52, 14.0 + 12.0 * (1 - np.maximum(np.abs(rows - 85.5), np.abs(cols - 45.5)) * RES / 3.0))
    two = items + [{"id": 5, "geom": chapel, "source": "microsoft", "group": None}]
    layers = town.layers()
    for order in (two, two[::-1]):
        both = roofs.build(order, layers, town.ground, town.origin, RES,
                           options={"snap": False, "shapes": [{**spire, "n": n - 25.0}, spire]})
        assert [r["building"] for r in both["shapes"]] == [5, 9] and all(r["applied"] for r in both["shapes"])


def test_a_spire_takes_the_place_of_what_was_drawn_above_its_foot():
    # A hall with a tower of 8 x 8 m at 14 m, and on it a spire stage of 4 x 4 m at 21 m: shape_building
    # draws both as blocks. A reviewed spire within 3.5 m of the middle begins where the stage stands alone
    town = Town(120, 140)
    hall = town.roof(20, 60, 20, 100, 6.0)
    town.roof(30, 46, 40, 56, 14.0)
    town.roof(34, 42, 44, 52, 21.0)
    town.dsm[37:39, 47:49] = town.low[37:39, 47:49] = GROUND + 27.0     # the cross on top: one metre square
    L = town.layers()
    height, top = L["surface"] - np.float32(GROUND), L["top"] - np.float32(GROUND)
    shaped = roofs.shape_building(hall, height, town.origin, RES, top=top)
    assert [h for h, _ in _walls(shaped)] == [6.0, 14.0, 21.0] and shaped["top_m"] == 21.0, "the cross is a speck"
    e, n = town.origin[0] + 48 * RES, town.origin[1] - 38 * RES
    spired = roofs.with_spire(shaped, hall, top, town.origin, RES, {"e": e, "n": n, "radius_m": 3.5, "levels": 3})
    assert spired["top_m"] == pytest.approx(27.0) and spired["eave_m"] == shaped["eave_m"]
    # The stage shape_building drew is inside the spire: it goes, and what takes its place is a wall like it,
    # a block from the ground with the facade (not a plain prism: the tower would lose its windows), as high
    # as the steeple keeps its width
    assert _walls(spired) == [(6.0, pytest.approx(751.8, abs=1.0)), (14.0, pytest.approx(54.8, abs=1.0)), (22.83, 16.0)]
    stage = next(p for p in spired["parts"] if p["kind"] == "block" and p["h"] == 22.83)
    assert stage["z0"] == 0.0, "it took the stage's place inside the tower's walls, and stands where the stage stood"
    assert stage not in shaped["parts"] and _poly(stage["polys"][0]).equals(box(e - 2, n - 2, e + 2, n + 2))
    stages = [p for p in spired["parts"] if p["kind"] == "spire"]
    assert [round(_part_area(p)) for p in stages] == [1] and (stages[0]["z0"], stages[0]["h"]) == (22.83, 27.0)
    assert _uncovered(hall, spired["parts"]) == [], "no ground shows where the stage was"
    assert spired["spire"] == {"foot_m": 14.5, "peak_m": 27.0, "tower_m": 22.83, "peak_off_m": 0.0}
    assert roofs.with_spire(shaped, hall, top, town.origin, RES, {"e": e + 20, "n": n, "radius_m": 3.5, "levels": 3}) is None
    # a point that is 2 m off gives the same building
    for de, dn in ((2.0, 0.0), (-1.5, 1.5)):
        moved = roofs.with_spire(shaped, hall, top, town.origin, RES, {"e": e + de, "n": n + dn, "radius_m": 3.5, "levels": 3})
        assert moved["parts"] == spired["parts"] and moved["spire"]["peak_off_m"] > 1.5
    # a wider radius takes the tower too: nothing of it is left standing inside the spire. The lowest prism
    # stands in the tower's place, so it is the tower; the stage on it is a quarter as large: spire
    whole = roofs.with_spire(shaped, hall, top, town.origin, RES, {"e": e, "n": n, "radius_m": 6.5, "levels": 4})
    assert _walls(whole) == [(6.0, pytest.approx(751.8, abs=1.0)), (11.62, 64.0)] and whole["top_m"] == pytest.approx(27.0)
    assert [round(_part_area(p)) for p in whole["parts"] if p["kind"] == "spire"] == [16, 16, 1]
    assert next(p for p in whole["parts"] if p["kind"] == "spire")["z0"] == 11.62 and _uncovered(hall, whole["parts"]) == []
    assert whole["spire"]["tower_m"] == 11.62
    # a spire that stands on a roof stands on it: the hall's body covers the whole of its lowest prism
    town.roof(30, 46, 70, 86, 6.0 + 9.0 * (1 - np.maximum(np.abs(np.mgrid[30:46, 70:86][0] - 37.5),
                                                          np.abs(np.mgrid[30:46, 70:86][1] - 77.5)) * RES / 4.0))
    L = town.layers()
    height, top = L["surface"] - np.float32(GROUND), L["top"] - np.float32(GROUND)
    plain = roofs.shape_building(hall, height, town.origin, RES, top=top)
    fleche = roofs.with_spire(plain, hall, top, town.origin, RES,
                              {"e": town.origin[0] + 78 * RES, "n": town.origin[1] - 38 * RES, "radius_m": 4.0, "levels": 3})
    first = next(p for p in fleche["parts"] if p["kind"] == "spire")
    assert first["z0"] == pytest.approx(6.0, abs=0.01) and fleche["top_m"] > 14.0
    # ... and tapers from there: nothing of it is a tower, and no wall is added
    assert fleche["spire"]["tower_m"] is None and _walls(fleche) == _walls(plain)
    assert len([p for p in fleche["parts"] if p["kind"] == "spire"]) == 3


def test_the_lowest_prism_of_a_spire_stands_on_the_roof_that_carries_it_and_does_not_hang_over_a_lower_one():
    # A hall at 6 m with a higher block at 10 m over its west part, and astride the step between the two a
    # fleche of 8 x 8 m that tapers from 12 m to 20 m: too steep for shape_building, which draws the two
    # levels alone. The fleche's lowest prism is 5 x 5 m; a third of it lies over the block at 10 m, the rest
    # over the roof at 6 m. It stands on the roof that carries it: on the block's level, 4 m of it would hang
    # in the air over the lower roof
    town = Town(120, 140)
    hall = town.roof(20, 60, 20, 100, 6.0)
    town.roof(20, 60, 20, 58, 10.0)
    rows, cols = np.mgrid[32:48, 54:70]
    town.roof(32, 48, 54, 70, 12.0 + 9.0 * (1 - np.maximum(np.abs(rows - 39.5), np.abs(cols - 61.5)) * RES / 4.0))
    L = town.layers()
    height, top = L["surface"] - np.float32(GROUND), L["top"] - np.float32(GROUND)
    plain = roofs.shape_building(hall, height, town.origin, RES, top=top)
    assert [h for h, _ in _walls(plain)] == [6.0, 10.0] and plain["top_m"] == 10.0
    entry = {"e": town.origin[0] + 62 * RES, "n": town.origin[1] - 40 * RES, "radius_m": 4.0, "levels": 3}
    fleche = roofs.with_spire(plain, hall, top, town.origin, RES, entry)
    stages = [p for p in fleche["parts"] if p["kind"] == "spire"]
    assert [round(_part_area(p)) for p in stages] == [25, 9, 1] and fleche["spire"]["tower_m"] is None, "it tapers: no tower"
    square = _poly(stages[0]["polys"][0])
    high = _poly(max((p for p in plain["parts"] if p["h"] == 10.0), key=_part_area)["polys"][0])
    assert 0.2 < square.intersection(high).area / square.area < 0.5, "(the block at 10 m carries under half of it)"
    assert stages[0]["z0"] == 6.0, "on the roof at 6 m, which carries it whole"
    assert fleche["spire"]["foot_m"] == pytest.approx(13.94, abs=0.01) and stages[0]["h"] > fleche["spire"]["foot_m"]
    assert _walls(fleche) == _walls(plain) and fleche["top_m"] == pytest.approx(20.44, abs=0.01)
    # moved two metres west, the block carries over half of the lowest prism, and it stands on the block
    town = Town(120, 140)
    hall = town.roof(20, 60, 20, 100, 6.0)
    town.roof(20, 60, 20, 62, 10.0)
    town.roof(32, 48, 54, 70, 12.0 + 9.0 * (1 - np.maximum(np.abs(rows - 39.5), np.abs(cols - 61.5)) * RES / 4.0))
    L = town.layers()
    height, top = L["surface"] - np.float32(GROUND), L["top"] - np.float32(GROUND)
    plain = roofs.shape_building(hall, height, town.origin, RES, top=top)
    carried = roofs.with_spire(plain, hall, top, town.origin, RES, entry)
    first = next(p for p in carried["parts"] if p["kind"] == "spire")
    assert first["z0"] == 10.0 and round(_part_area(first)) == 25


def test_a_steeple_at_the_corner_of_its_plan_stays_inside_the_plan():
    # A hall with a tower of 8 x 8 m in its north-east corner, 14 m high under a tip, and a plan whose
    # corner is cut off across the tower (3 m either way). The tower's prism is a square as large as the
    # tower's cells inside the plan; drawn whole it would stand 3 m2 outside the plan, a wall from the ground
    town = Town(120, 140)
    hall = town.roof(20, 60, 20, 100, 6.0)
    town.roof(20, 36, 84, 100, 14.0)
    town.roof(27, 29, 91, 93, 20.0)
    west, south, east, north = hall.bounds
    plan = Polygon([(west, south), (east, south), (east, north - 3.0), (east - 3.0, north), (west, north)])
    L = town.layers()
    height, top = L["surface"] - np.float32(GROUND), L["top"] - np.float32(GROUND)
    shaped = roofs.shape_building(plan, height, town.origin, RES, top=top)
    entry = {"e": town.origin[0] + 92 * RES, "n": town.origin[1] - 28 * RES, "radius_m": 6.5, "levels": 4}
    whole = roofs.spire_prisms(plan, top, town.origin, RES, entry["e"], entry["n"], 6.5, 4)[2][0][2]
    assert whole.difference(plan).area > 2.0, "(the square of the lowest prism reaches past the cut corner)"
    spired = roofs.with_spire(shaped, plan, top, town.origin, RES, entry)
    made = [p for p in spired["parts"] if p not in shaped["parts"]]
    assert [p["kind"] for p in made][:1] == ["block"] and made[0]["z0"] == 0.0 and spired["spire"]["tower_m"] is not None
    for part in made:
        outline = _poly(part["polys"][0])
        assert outline.difference(plan.buffer(0.02)).area < 0.01, f"a {part['kind']} of the steeple stands outside the plan"
    tower = _poly(made[0]["polys"][0])
    assert tower.area == pytest.approx(whole.intersection(plan).area, abs=0.05) and _corners(tower) == 5, "the square, cut by the plan"
    assert _uncovered(plan, spired["parts"]) == []


def _tower(second_cells):
    """(hall, shape_building's result, highest return, origin, the tip's place): a hall at 6 m with a tower
    in stages about one middle: 8 x 8 m up to 14 m, a square of `second_cells` cells up to 19 m, 5 x 5 m up
    to 24 m and a tip of 1 x 1 m up to 29 m."""
    town = Town(120, 140)
    hall = town.roof(20, 60, 20, 100, 6.0)
    for cells, level in ((16, 14.0), (second_cells, 19.0), (10, 24.0), (2, 29.0)):
        r0, c0 = 40 - cells // 2, 50 - cells // 2
        town.roof(r0, r0 + cells, c0, c0 + cells, level)
    L = town.layers()
    top = L["top"] - np.float32(GROUND)
    shaped = roofs.shape_building(hall, L["surface"] - np.float32(GROUND), town.origin, RES, top=top)
    return hall, shaped, top, town.origin, (town.origin[0] + 50 * RES, town.origin[1] - 40 * RES)


def test_a_tower_under_a_spire_is_a_block_with_walls_and_only_what_tapers_is_spire():
    # Nine prisms of 2.5 m from the hall's roof to the tip. The tower's second stage is 7 x 7 m (14 cells):
    # 0.77 of the first, a spire's first step in. The tower is the first stage, a block from the ground
    hall, shaped, top, origin, (e, n) = _tower(14)
    assert [h for h, _ in _walls(shaped)] == [6.0, 24.0], "(shape_building: one block; the stages' rims are a cell wide)"
    entry = {"e": e, "n": n, "radius_m": 6.5, "levels": 9}
    spired = roofs.with_spire(shaped, hall, top, origin, RES, entry)
    assert _walls(spired)[0][0] == 6.0 and _walls(spired)[1:] == [(14.0, 64.0)], "one block, as high as the first stage"
    stages = [p for p in spired["parts"] if p["kind"] == "spire"]
    assert [(p["z0"], p["h"], round(_part_area(p))) for p in stages] == [
        (14.0, 16.5, 49), (16.5, 19.0, 49), (19.0, 21.5, 25), (21.5, 24.0, 25), (24.0, 26.5, 1), (26.5, 29.0, 1)]
    assert spired["spire"] == {"foot_m": 6.5, "peak_m": 29.0, "tower_m": 14.0, "peak_off_m": 0.0}
    assert spired["top_m"] == 29.0 and spired["eave_m"] == shaped["eave_m"]
    assert _uncovered(hall, spired["parts"]) == []
    # a second stage of 7.5 x 7.5 m (15 cells) is 0.88 of the first: the tower goes on, in two blocks from the ground,
    # the narrower one inside the wider; the third stage (0.44 of the second) is the spire's first
    hall, shaped, top, origin, (e, n) = _tower(15)
    spired = roofs.with_spire(shaped, hall, top, origin, RES, entry)
    assert _walls(spired)[0][0] == 6.0 and _walls(spired)[1:] == [(14.0, 64.0), (19.0, pytest.approx(56.2, abs=0.1))]
    assert all(p["z0"] == 0.0 for p in spired["parts"] if p["kind"] == "block")
    stages = [p for p in spired["parts"] if p["kind"] == "spire"]
    assert [(p["z0"], p["h"], round(_part_area(p))) for p in stages] == [
        (19.0, 21.5, 25), (21.5, 24.0, 25), (24.0, 26.5, 1), (26.5, 29.0, 1)]
    assert spired["spire"]["tower_m"] == 19.0 and roofs.SPIRE_TOWER_SHARE == 0.85
    # the top of the building is the top of everything on it, the spire included
    assert spired["top_m"] == max(p["h"] for p in spired["parts"]) == 29.0


def test_a_real_church_gets_its_spire_back():
    plan, height, origin = _real_shape("503323058")
    top = _real_extras("503323058")["top"]
    shaped = roofs.shape_building(plan, height, origin, RES, top=top)
    assert shaped["top_m"] == 31.21, "3.2 m short of the highest return"
    entry = {"e": 56.6, "n": -539.8, "radius_m": 4.5, "levels": 5}
    spired = roofs.with_spire(shaped, plan, top, origin, RES, entry)
    assert spired["top_m"] == pytest.approx(float(np.nanmax(top)), abs=0.01)
    assert spired["top_m"] == pytest.approx(34.37, abs=0.01)
    # The tower: 25 m2 from where it leaves the roof (14.4 m) to 22.4 m, as the highest returns show it. It is
    # a block from the ground, with walls for the facade; the stem shape_building drew (8 m2, to 31 m) is gone
    foot = spired["spire"]["foot_m"]
    (tower,) = [p for p in spired["parts"] if p["kind"] == "block" and p not in shaped["parts"] and p["h"] > foot]
    tower_top = spired["spire"]["tower_m"]
    assert foot == pytest.approx(14.4, abs=0.3) and tower_top == pytest.approx(22.4, abs=0.3)
    assert (tower["z0"], tower["h"]) == (0.0, tower_top) and _part_area(tower) == pytest.approx(24.2, abs=0.3), \
        "5 x 5 m, less the corner of it that lies outside the plan"
    assert _poly(tower["polys"][0]).difference(plan.buffer(0.02)).area < 0.01
    assert max(h for h, _ in _walls(spired)) == tower_top, "nothing of shape_building's stands higher"
    # only what tapers above it is spire
    stages = [p for p in spired["parts"] if p["kind"] == "spire"]
    areas = [_part_area(p) for p in stages]
    assert areas == pytest.approx([13.7, 6.8, 1.0], abs=0.4) and stages[0]["z0"] == tower_top
    assert all(a["h"] == b["z0"] for a, b in zip(stages, stages[1:])) and stages[-1]["h"] == spired["top_m"]
    assert _uncovered(plan, spired["parts"]) == [], "and no ground shows where the stem stood"
    assert all(_poly(p["polys"][0]).is_valid and p["h"] > p["z0"] for p in spired["parts"])
    tiers = [[p for p in result["parts"] if p["kind"] in ("roof", "gable")] for result in (spired, shaped)]
    assert len(tiers[0]) == len(tiers[1]), "the roofs of the church are as they were"
    # the point of the reviewed entry may be a few metres off the peak: the building is the same
    for de, dn in ((1.0, 0.0), (0.0, -2.0), (-2.0, 2.0), (3.0, 0.0)):
        moved = roofs.with_spire(shaped, plan, top, origin, RES, {**entry, "e": 56.6 + de, "n": -539.8 + dn})
        assert moved["parts"] == spired["parts"], f"the point {de}, {dn} m off"
    # and a radius of 4 to 6 m: the tower stands alone from the roof up, whatever is asked beyond it
    for radius in (4.0, 5.0, 6.0):
        other = roofs.with_spire(shaped, plan, top, origin, RES, {**entry, "radius_m": radius})
        assert other["parts"] == spired["parts"]


def test_a_real_tower_in_two_stages_is_a_block_under_its_spire():
    # Media's finding R-roofs-03: a church tower of 41 m2 up to 19.5 m and 26 m2 up to 23.5 m under a spire
    # of 8 m. With the stem shape_building draws for it gone, the tower was one plain column
    plan, height, origin = _real_shape("447806091")
    extras = _real_extras("447806091")
    top = extras["top"]
    shaped = roofs.shape_building(plan, height, origin, RES, top=top, ndvi=extras["ndvi"], landcover=extras["landcover"],
                                  straight_levels=True, pitched_groups=True)
    stem = max(_walls(shaped))
    assert stem == (25.87, pytest.approx(18.4, abs=0.5)), "a block of 18 m2 to 25.9 m, 5.9 m short of the highest return"
    entry = {"e": 5.1, "n": -478.8, "radius_m": 4.5, "levels": 5}
    spired = roofs.with_spire(shaped, plan, top, origin, RES, entry)
    assert spired["top_m"] == pytest.approx(float(np.nanmax(top)), abs=0.01) and spired["top_m"] == pytest.approx(31.78, abs=0.01)
    (tower,) = [p for p in spired["parts"] if p["kind"] == "block" and p not in shaped["parts"]]
    assert spired["spire"] == {"foot_m": 12.78, "peak_m": 31.78, "tower_m": 20.38, "peak_off_m": pytest.approx(0.0, abs=0.1)}
    assert (tower["z0"], tower["h"]) == (0.0, 20.38) and _part_area(tower) == pytest.approx(40.8, abs=0.3), \
        "the lower stage, as wide as the highest returns show it, from the ground: a wall for the facade"
    assert max(_walls(spired)) == (20.38, pytest.approx(40.8, abs=0.3)), "the stem is gone"
    stages = [p for p in spired["parts"] if p["kind"] == "spire"]
    assert [(p["z0"], p["h"]) for p in stages] == [(20.38, 24.18), (24.18, 27.98), (27.98, 31.78)]
    assert [_part_area(p) for p in stages] == pytest.approx([25.5, 7.5, 0.25], abs=0.3), "the upper stage, then the spire"
    assert _uncovered(plan, spired["parts"]) == []
    kept = [p for p in spired["parts"] if p["kind"] in ("roof", "gable")]
    gone = [p for p in shaped["parts"] if p["kind"] in ("roof", "gable") and p not in kept]
    assert all(p["z0"] >= 25.8 for p in gone), "of the church's roofs only the cap of the stem goes with it"
    # the fixer's radius of 3.5 m cut the lower stage off (it reaches 4 m from the peak): two blocks then,
    # 25 m2 wide, and never a plain column from the ground
    narrow = roofs.with_spire(shaped, plan, top, origin, RES, {**entry, "radius_m": 3.5})
    assert narrow["spire"]["foot_m"] == 19.78 and not [p for p in narrow["parts"] if p["kind"] == "spire" and p["z0"] == 0]
    assert max(_walls(narrow))[0] == narrow["spire"]["tower_m"] == 24.58
    for de, dn in ((1.0, 0.0), (0.0, -2.0), (-2.0, 2.0)):
        moved = roofs.with_spire(shaped, plan, top, origin, RES, {**entry, "e": 5.1 + de, "n": -478.8 + dn})
        assert moved["parts"] == spired["parts"], f"the point {de}, {dn} m off"


def test_build_passes_pitched_groups_on_to_the_shapes():
    town = Town(100, 120)
    hall = town.roof(20, 60, 20, 80, 6.0)
    rows, cols = np.mgrid[28:52, 38:62]
    town.roof(28, 52, 38, 62, 6.3 + 0.5 * (6.0 - np.maximum(np.abs(rows - 39.5), np.abs(cols - 49.5)) * RES))
    items = [{"id": 6, "geom": hall, "source": "microsoft", "group": None}]
    layers = town.layers()
    (flat,) = roofs.build(items, layers, town.ground, town.origin, RES, options={"snap": False})["buildings"]
    (mixed,) = roofs.build(items, layers, town.ground, town.origin, RES,
                           options={"snap": False, "pitched_groups": True})["buildings"]
    assert flat["form"] == "flat" and flat["top_m"] == 6.0 and mixed["form"] == "mixed" and mixed["top_m"] > 8.5
    assert mixed["eave_m"] == flat["eave_m"] == 6.0
    # build hands on which cells hold two things: with branches 4 m over the west half of the pyramid (the
    # highest return there; the lowest is the surface as before) it is no roof
    town.dsm[28:52, 38:50] += 4.0
    layers = town.layers()
    assert layers["thick"][28:52, 38:50].all() and np.allclose(layers["surface"][28:52, 38:62], town.low[28:52, 38:62])
    (under,) = roofs.build(items, layers, town.ground, town.origin, RES,
                           options={"snap": False, "pitched_groups": True})["buildings"]
    assert under["form"] == "flat" and under["top_m"] == 6.0 and under["parts"] == flat["parts"]


def test_build_trims_open_ground_and_reports_it():
    town = Town(160, 200)
    town.roof(20, 80, 20, 100, 9.0)
    for grid in (town.dsm, town.ground):
        grid[40:60, 50:70] = GROUND
    town.low[40:60, 50:70] = np.nan
    items = [{"id": 7, "geom": town.box(20, 80, 20, 100), "source": "microsoft", "group": None}]
    layers = town.layers()
    (b,) = roofs.build(items, layers, town.ground, town.origin, RES)["buildings"]
    assert b["flags"]["partial"] and 80 <= b["flags"]["open_m2"] <= 125 and len(b["geom"].interiors) == 1
    assert len(b["parts"]) == 1 and len(b["parts"][0]["polys"][0]) == 2, "the body has the light well as a hole"
    (whole,) = roofs.build(items, layers, town.ground, town.origin, RES, options={"trim": False})["buildings"]
    assert not whole["flags"]["partial"] and len(whole["geom"].interiors) == 0


def test_a_footprint_off_the_grid_is_dropped_by_name():
    # the grid covers east 100..140, north 100..140; one footprint lies 30 m west of it, one north-east of it
    town = Town(80, 80, origin=(100.0, 140.0))
    house = town.roof(20, 40, 20, 44, 6.0)
    for far in (box(60, 110, 70, 120), box(150, 150, 160, 160), box(110, 141, 120, 150)):
        r0, r1, c0, c1 = roofs._cells(far.bounds, town.origin, RES, town.dsm.shape)
        assert (r1 - r0) * (c1 - c0) == 0 and 0 <= r0 <= r1 <= 80 and 0 <= c0 <= c1 <= 80, "an empty window, not a negative one"
    assert roofs._cells(house.bounds, town.origin, RES, town.dsm.shape) == (20, 40, 20, 44)
    assert roofs._cells(box(95, 135, 105, 145).bounds, town.origin, RES, town.dsm.shape, pad=2) == (0, 12, 0, 12)
    items = [{"id": 1, "geom": house, "source": "microsoft", "group": None},
             {"id": 2, "geom": box(60, 110, 70, 120), "source": "microsoft", "group": None},
             {"id": 3, "geom": box(150, 150, 160, 160), "source": "dvrpc", "group": None}]
    layers = town.layers()
    result = roofs.build(items, layers, town.ground, town.origin, RES)
    assert [b["id"] for b in result["buildings"]] == [1]
    assert [(d["id"], d["why"]) for d in result["dropped"]] == [(2, "off the LiDAR grid"), (3, "off the LiDAR grid")]
    assert len(result["snap"]) == 3 and not any(s["moved"] for s in result["snap"])
    # with dropping switched off it is kept, at the default height and with no base to stand on
    kept = roofs.build(items, layers, town.ground, town.origin, RES, options={"drop": False})["buildings"]
    assert [b["id"] for b in kept] == [1, 2, 3]
    assert kept[1]["base_m"] is None and kept[1]["flags"]["default_height"] and kept[1]["parts"][0]["h"] == 7.0
    assert kept[0]["parts"][0]["h"] == pytest.approx(6.0, abs=0.05)


def test_a_grid_without_ground_gives_no_ground_level():
    town = Town(80, 100)
    house = town.roof(20, 40, 20, 44, 6.0)
    ground = np.full_like(town.ground, np.nan)                 # no ground return anywhere: nothing to stand on
    layers = roofs.roof_layers(town.dsm, town.low, ground, RES, filled=np.full_like(town.ground, np.nan))
    layers["surface"][20:40, 20:44] = GROUND + 6.0             # (a roof all the same)
    items = [{"id": 1, "geom": house, "source": "microsoft", "group": None}]
    result = roofs.build(items, layers, ground, town.origin, RES, options={"snap": False, "add": False})
    assert result["buildings"] == [] and [(d["id"], d["why"]) for d in result["dropped"]] == [(1, "no ground level")]


def test_a_walled_in_unit_stands_on_the_base_of_its_structure():
    # Nine units of 12 x 12 m in a block of three by three, 0.5 m apart (so they do not touch), cut from one
    # source polygon, on ground that rises to the east. Around the middle unit there is no ground to be seen
    # within 10 m: it stands on the base of the whole block
    hill = Hill(200, 200, origin=(3120.0, -40.0), east=0.1)
    items = []
    for i in range(3):
        for j in range(3):
            outline = hill.cover(hill.box(60 + 25 * i, 84 + 25 * i, 60 + 25 * j, 84 + 25 * j), GROUND + 16.0)
            items.append({"id": 40 + 3 * i + j, "geom": outline, "source": "microsoft", "group": ("microsoft", "block")})
    for a, b in ((84, 85), (109, 110)):                        # the gaps between the units: roof too (no ground shows)
        hill.dsm[60:134, a:b] = hill.low[60:134, a:b] = GROUND + 16.0
        hill.dsm[a:b, 60:134] = hill.low[a:b, 60:134] = GROUND + 16.0
        hill.ground[60:134, a:b] = hill.ground[a:b, 60:134] = np.nan
    built = {b["id"]: b for b in roofs.build(items, hill.layers(), hill.ground, hill.origin, RES,
                                             options={"snap": False, "add": False})["buildings"]}
    assert lidar.footprint_base(items[4]["geom"], hill.ground, hill.origin, RES) is None
    block = shapely.union_all([it["geom"] for it in items])
    middle = built[44]
    assert middle["base_from"] == "structure"
    assert middle["base_m"] == pytest.approx(lidar.footprint_base(block, hill.ground, hill.origin, RES), abs=0.005)
    assert middle["base_m"] < built[45]["base_m"] and built[45]["base_from"] == "ring", "its eastern neighbour sees ground"
    # a unit that belongs to no structure has only the ground under itself
    alone = [{**it, "group": None} for it in items]
    loose = {b["id"]: b for b in roofs.build(alone, hill.layers(), hill.ground, hill.origin, RES,
                                             options={"snap": False, "add": False})["buildings"]}
    assert loose[44]["base_from"] == "filled" and loose[44]["base_m"] > middle["base_m"] + 1.0


def test_a_footprint_in_several_pieces_keeps_its_largest():
    from shapely.geometry import MultiPolygon

    shed_and_house = MultiPolygon([box(0, 0, 3, 3), box(10, 0, 22, 9)])                 # 9 m2 first, 108 m2 second
    assert roofs._largest_piece(shed_and_house).equals(box(10, 0, 22, 9))
    figure_eight = Polygon([(0, 0), (4, 0), (4, 4), (14, 4), (14, 14), (4, 14), (4, 4), (0, 4)])   # touches itself
    assert not figure_eight.is_valid and roofs._largest_piece(figure_eight).area == pytest.approx(100.0)
    assert roofs._largest_piece(box(0, 0, 5, 5)).equals(box(0, 0, 5, 5))
    assert roofs._largest_piece(Polygon()) is None and roofs._largest_piece(LineString([(0, 0), (1, 1)])) is None


def _area_on_disk(tmp_path, monkeypatch, town, classes, bands="none"):
    """An area whose files are in a temporary raw folder and whose grids are a Town's: (config,
    what the readers were asked for). The footprint file has a house, and a footprint in two
    pieces (a shed of 9 m2 first, the house of 108 m2 second) without a source id."""
    from shapely.geometry import MultiPolygon, mapping

    from pixelmedia import landcover, ndvi, projection, sources

    cfg = {"name": "t_roofs", "bbox_wgs84": [-75.40, 39.91, -75.38, 39.93], "projection_origin": [-75.39, 39.92],
           "wgs84_to_nad83_m": [0.4, -1.0]}
    frame = projection.local_frame(cfg)

    def lonlat(geom):
        return shapely.transform(geom, lambda c: np.column_stack(frame.to_wgs84(c[:, 0], c[:, 1])))

    def write(name, features):
        (tmp_path / f"t_roofs_{name}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": props, "geometry": None if geom is None else mapping(lonlat(geom))}
            for props, geom in features]}))

    house = town.box(20, 40, 20, 44)
    twin = MultiPolygon([box(60.0, 10.0, 63.0, 13.0), box(70.0, 10.0, 82.0, 19.0)])
    write("buildings", [({"objectid": 501, "source": "microsoft", "src_id": "ms-7"}, house),
                        ({"objectid": 502, "source": "dvrpc"}, twin),
                        ({"objectid": 503, "source": "dvrpc"}, None)])
    write("streets", [({"highway": "residential"}, LineString([(0, 30), (100, 30)])),
                      ({"highway": "footway"}, LineString([(0, 50), (100, 50)])),
                      ({"highway": "service"}, LineString([(0, 70), (100, 70)])),
                      ({"highway": "residential"}, None)])
    write("rail", [({"railway": "rail"}, LineString([(0, -40), (100, -40)]))])
    (tmp_path / "t_roofs_landcover.tif").write_bytes(b"")
    asked = {}

    def load_layers(c, members):
        asked["members"] = tuple(members)
        return {"dsm": town.dsm, "ground": town.ground, "low": town.low, "origin": town.origin, "res": RES}

    def class_grid_local(c, res, bounds):
        asked["landcover"] = (res, tuple(bounds))
        return classes

    def bands_for_area(c):
        asked["bands"] = c["name"]
        return None if isinstance(bands, str) else bands

    monkeypatch.setattr(sources, "RAW", tmp_path)
    monkeypatch.setattr(lidar, "load_layers", load_layers)
    monkeypatch.setattr(landcover, "class_grid_local", class_grid_local)
    monkeypatch.setattr(projection, "render_ground_polygon", lambda c: lonlat(box(-10.0, -10.0, 90.0, 80.0)))
    monkeypatch.setattr(ndvi, "for_area", bands_for_area)
    return cfg, asked


def test_area_inputs_reads_the_areas_files(tmp_path, monkeypatch):
    from types import SimpleNamespace

    town = Town(200, 240)
    town.gable(20, 40, 20, 44)
    classes = np.full(town.dsm.shape, 5, np.uint8)
    green = np.full(town.dsm.shape, 0.3, np.float32)
    bands = SimpleNamespace(shape=town.dsm.shape, origin=town.origin, res=RES, ndvi=green)
    cfg, asked = _area_on_disk(tmp_path, monkeypatch, town, classes, bands)
    inputs = roofs.area_inputs(cfg)
    assert sorted(inputs) == ["exclude", "footprints", "ground", "landcover", "layers", "ndvi", "origin", "region", "res"]
    # the grids: the three members the roof layers are made of, and the layers made of them
    assert asked["members"] == ("dsm", "ground", "low") and inputs["origin"] == town.origin and inputs["res"] == RES
    assert inputs["ground"] is town.ground and np.array_equal(inputs["layers"]["roof"], town.layers()["roof"])
    # the footprints, in local metres: a feature without a geometry is left out, and of a footprint in
    # two pieces the larger is kept
    first, second = inputs["footprints"]
    assert (first["id"], first["source"], first["group"]) == (501, "microsoft", ("microsoft", "ms-7"))
    assert first["geom"].equals_exact(town.box(20, 40, 20, 44), 0.01)
    assert (second["id"], second["source"], second["group"]) == (502, "dvrpc", None)
    assert second["geom"].equals_exact(box(70.0, 10.0, 82.0, 19.0), 0.01), "the house, not the shed that comes first"
    # the land cover is asked for on the grid's own lattice: its bounds are the grid's
    assert inputs["landcover"] is classes
    assert asked["landcover"] == (RES, (0.0, 0.0, 240 * RES, 200 * RES))
    # no building stands on a road or a railway: the roads of the street file (a footway and a driveway
    # are none), widened by 5 m, and the tracks by 4 m. OpenStreetMap's lines are moved into the working
    # frame first (0.4 m east, 1.0 m south)
    road, track = inputs["exclude"]
    assert road.bounds == pytest.approx((0.4, 24.0, 100.4, 34.0), abs=0.02)
    assert track.bounds == pytest.approx((0.4, -45.0, 100.4, -37.0), abs=0.02)
    assert inputs["region"].bounds == pytest.approx((-10.0, -10.0, 90.0, 80.0), abs=0.01)
    # the photo's NDVI, when the area has the band and it is on the grid's lattice
    assert asked["bands"] == "t_roofs" and inputs["ndvi"].dtype == np.float32 and np.array_equal(inputs["ndvi"], green)
    for wrong in (SimpleNamespace(shape=(200, 239), origin=town.origin, res=RES, ndvi=green[:, :-1]),
                  SimpleNamespace(shape=town.dsm.shape, origin=(town.origin[0] + 0.5, town.origin[1]), res=RES, ndvi=green)):
        _area_on_disk(tmp_path, monkeypatch, town, classes, wrong)
        with pytest.raises(ValueError, match="lattice"):
            roofs.area_inputs(cfg)
    # an area with nothing but its grid and its footprints: no land cover, no barriers, no band
    _area_on_disk(tmp_path, monkeypatch, town, classes)
    for name in ("streets.geojson", "rail.geojson", "landcover.tif"):
        (tmp_path / f"t_roofs_{name}").unlink()
    bare = roofs.area_inputs(cfg)
    assert bare["landcover"] is None and bare["exclude"] == [] and bare["ndvi"] is None and len(bare["footprints"]) == 2


def test_for_area_builds_from_the_files_and_hands_the_photo_on(tmp_path, monkeypatch):
    from types import SimpleNamespace

    town, house, green = _lot_with_a_conifer()
    classes = np.full(town.dsm.shape, 5, np.uint8)
    bands = SimpleNamespace(shape=town.dsm.shape, origin=town.origin, res=RES, ndvi=green)
    cfg, _ = _area_on_disk(tmp_path, monkeypatch, town, classes, bands)
    (tmp_path / "t_roofs_streets.geojson").unlink()            # (that street would run through this garden)
    result = roofs.for_area({**cfg, "roofs": {"snap": False, "drop": False}})
    assert [r["why"] for r in result["rejected"]] == ["evergreen"], "the conifer in the garden, known by the photo"
    assert sorted(b["id"] for b in result["buildings"] if b["source"] != "lidar") == [501, 502]
    _area_on_disk(tmp_path, monkeypatch, town, classes)        # the same area without the band
    (tmp_path / "t_roofs_streets.geojson").unlink()
    blind = roofs.for_area({**cfg, "roofs": {"snap": False, "drop": False}})
    assert blind["rejected"] == [] and len(blind["buildings"]) == len(result["buildings"]) + 1


def test_for_area_takes_its_options_from_the_config(monkeypatch):
    town, items, _ = _town_with_everything()
    inputs = {"footprints": items, "layers": town.layers(), "ground": town.ground, "origin": town.origin, "res": RES,
              "landcover": None, "exclude": [], "region": None}
    monkeypatch.setattr(roofs, "area_inputs", lambda cfg: inputs)
    plain = roofs.for_area({"name": "nowhere"})
    assert plain["options"] == roofs.OPTIONS and len(plain["buildings"]) == 4
    assert roofs.for_area({"roofs": True})["options"] == roofs.OPTIONS
    assert roofs.for_area({"roofs": False})["options"] == roofs.OPTIONS, "whether roofs are built is not this key's business"
    tuned = roofs.for_area({"roofs": {"add": False, "tier_m": 1.0}, "default_building_height_m": 5.5})
    assert tuned["options"]["add"] is False and tuned["options"]["tier_m"] == 1.0
    assert tuned["options"]["default_height_m"] == 5.5
    assert len(tuned["buildings"]) == 3 and all(b["source"] != "lidar" for b in tuned["buildings"])
    given = roofs.for_area({"roofs": {"default_height_m": 9.0}, "default_building_height_m": 5.5})
    assert given["options"]["default_height_m"] == 9.0
    # the argument, when given, replaces the config's key
    assert roofs.for_area({"roofs": {"add": False}}, options={"snap": False})["options"]["add"] is True
    # base "visible_walls" takes the camera's bearing from the config, unless the options name one
    cfg = {"roofs": {"base": "visible_walls"}, "camera": {"view_bearing_deg": 54}}
    assert roofs.for_area(cfg)["options"]["view_bearing_deg"] == 54.0
    cfg["roofs"]["view_bearing_deg"] = 200
    assert roofs.for_area(cfg)["options"]["view_bearing_deg"] == 200
    with pytest.raises(ValueError, match="view_bearing_deg"):
        roofs.for_area({"roofs": {"base": "visible_walls"}})
    with pytest.raises(ValueError, match="unknown roofs options"):
        roofs.for_area({"roofs": {"bases": "ring"}})
    # the reviewed shapes come beside the config's options, whichever way those are given
    spire = {"kind": "spire", "e": 1.0, "n": 2.0, "radius_m": 3.0, "levels": 2}
    assert roofs.for_area({"roofs": {"add": False}}, shapes=[spire])["options"]["shapes"] == (spire,)
    listed = roofs.for_area({"roofs": {"add": False}}, options={"snap": False}, shapes=[spire])
    assert listed["options"]["shapes"] == (spire,) and listed["options"]["snap"] is False
    assert listed["shapes"] == [{**spire, "applied": False, "building": None}], "no building stands there"
    assert roofs.for_area({"roofs": {"add": False}}, shapes=[])["options"]["shapes"] == ()


# ------------------------------------------------------------------ pieces of Media's real data (tests/fixtures/roofs)

FIXTURES = __import__("pathlib").Path(__file__).parent / "fixtures" / "roofs"


def _real_shape(name):
    """(plan, height window, origin): what shape_building is given for one of Media's buildings."""
    from shapely import wkt

    with np.load(FIXTURES / f"shape_{name}.npz") as z:
        return wkt.loads(str(z["plan"])), z["height"], (float(z["origin"][0]), float(z["origin"][1]))


def test_a_real_hipped_house_is_valid_and_whole():
    plan, height, origin = _real_shape("291770230")
    assert abs(origin[0]) > 100 and 5 < roofs.axis_angle(plan) < 85, "away from 0, and 7 degrees off the grid"
    shaped = roofs.shape_building(plan, height, origin, RES)
    assert shaped["form"] == "pitched" and len(shaped["parts"]) > 10
    for k, part in enumerate(shaped["parts"]):
        g = _poly(part["polys"][0])
        assert g.is_valid, f"part {k} ({part['kind']}): {shapely.is_valid_reason(g)}"
        assert g.buffer(-0.02).within(plan.buffer(0.02))
    assert _uncovered(plan, shaped["parts"]) == []
    # every tier of a roof lies within the tier below it
    tiers = {}
    for part in shaped["parts"]:
        if part["kind"] in ("roof", "gable"):
            tiers.setdefault(part["segment"], {}).setdefault(part["z0"], []).append(_poly(part["polys"][0]))
    for levels in tiers.values():
        stack = [shapely.union_all(levels[z]) for z in sorted(levels)]
        for below, above in zip(stack, stack[1:]):
            assert above.buffer(-0.03).within(below.buffer(0.03))


def test_a_real_roof_in_five_levels_has_no_crack():
    # One of its cracks touches the lowest prism at a corner only: it belongs to the prism it lies along
    plan, height, origin = _real_shape("269672381")
    for straight in (False, True):
        shaped = roofs.shape_building(plan, height, origin, RES, straight_levels=straight)
        assert len([p for p in shaped["parts"] if p["z0"] == 0]) >= 5 and shaped["form"] in ("flat", "mixed")
        assert _uncovered(plan, shaped["parts"]) == []
        assert all(_poly(p["polys"][0]).is_valid for p in shaped["parts"])
        if not straight:
            # traced, the crack lies along the prism of 4.92 m and touches the one of 2.81 m at a corner
            from shapely.geometry import Point

            there = Point(374.25, -1136.2)
            over = [p["h"] for p in shaped["parts"] if p["z0"] == 0 and _poly(p["polys"][0]).contains(there)]
            assert max(over) == pytest.approx(4.92, abs=0.02)


def test_a_real_roof_tier_leaves_no_sliver_beside_its_gable_slab():
    plan, height, origin = _real_shape("318218728")
    shaped = roofs.shape_building(plan, height, origin, RES)
    tiers = [_part_area(p) for p in shaped["parts"] if p["kind"] == "roof"]
    assert tiers and min(tiers) >= roofs.SHAPE_MIN_GABLE_M2, "0.02 m2 of tier between two slabs is no part of its own"
    assert all(_poly(p["polys"][0]).is_valid for p in shaped["parts"])
    whole = roofs.shape_building(plan, height, origin, RES, gable_m=0.0)
    assert min(_part_area(p) for p in whole["parts"] if p["kind"] == "roof") >= roofs.SHAPE_MIN_TIER_M2


def test_a_real_roof_tier_keeps_its_whole_area_when_its_slabs_are_cut_off():
    plan, height, origin = _real_shape("497430318")
    slabbed = roofs.shape_building(plan, height, origin, RES)
    whole = roofs.shape_building(plan, height, origin, RES, gable_m=0.0)

    def tiers(result):
        """{(segment, base height): area of the tier's roof part with its gable slabs}"""
        found = {}
        for part in result["parts"]:
            if part["kind"] in ("roof", "gable"):
                found.setdefault((part["segment"], part["z0"]), []).append(_poly(part["polys"][0]))
        return {k: shapely.union_all(v).area for k, v in found.items()}

    with_slabs, without = tiers(slabbed), tiers(whole)
    assert sorted(with_slabs) == sorted(without) and len(without) == 3
    for level, area in without.items():
        assert with_slabs[level] == pytest.approx(area, abs=0.05), "the slab takes the sliver it leaves; nothing is lost"
    assert min(_part_area(p) for p in slabbed["parts"] if p["kind"] == "roof") >= roofs.SHAPE_MIN_GABLE_M2


def test_real_straight_levels_do_not_draw_the_plans_edge_inward():
    # Two low parts along the edge of a flat roof, on a plan 12 degrees off the grid. Straightened, the high
    # roof must still reach the plan's edge: its rim outside the plan is a guess, and has room to move
    plan, height, origin = _real_shape("136659583")
    traced = roofs.shape_building(plan, height, origin, RES)
    shaped = roofs.shape_building(plan, height, origin, RES, straight_levels=True)

    def ground(result):
        return sorted((p["h"], _poly(p["polys"][0])) for p in result["parts"] if p["z0"] == 0)

    assert [h for h, _ in ground(shaped)] == [h for h, _ in ground(traced)] and len(ground(shaped)) == 3
    for (_, before), (_, after) in zip(ground(traced), ground(shaped)):
        assert after.area <= before.area + 1.0, "no part gains a band along the plan's edge"
        assert 2 * after.area / after.length > 1.0, "and none is a band"
    assert _uncovered(plan, shaped["parts"]) == []


def test_a_real_wing_gives_way_where_two_straightened_outlines_overlap():
    # A house of 92 m2 with a lower wing, 24 degrees off the grid. Straightened one by one, the outlines of
    # the two overlap by up to a metre. The ground under both is the taller prism's, whose wall is the one
    # that shows; the lower prism reaches under it by the lap alone, as it does when the outlines are traced
    plan, height, origin = _real_shape("502521986")

    def low_and_high(**kw):
        shaped = roofs.shape_building(plan, height, origin, RES, **kw)
        assert _uncovered(plan, shaped["parts"]) == []
        ground = sorted(((p["h"], _poly(p["polys"][0])) for p in shaped["parts"]
                         if p["kind"] in ("body", "block") and p["z0"] == 0), key=lambda x: x[0])
        assert len(ground) == 2
        return ground[0][1], ground[1][1]

    low, high = low_and_high()
    traced = _wall_inside(plan, low, high)
    assert 0.9 < traced < 1.6, "half a metre at each end of the step between them"
    low, high = low_and_high(straight_levels=True)
    assert _wall_inside(plan, low, high) < traced + 0.3
    assert low.union(high).symmetric_difference(plan).area < 0.5


def test_real_roof_levels_get_straight_walls():
    plan, height, origin = _real_shape("878207145")            # a flat roof in three levels and a roof unit
    traced = roofs.shape_building(plan, height, origin, RES)
    shaped = roofs.shape_building(plan, height, origin, RES, straight_levels=True)

    def walls(result):
        return [_poly(p["polys"][0]) for p in result["parts"] if p["kind"] in ("body", "block")]

    def inner_corners(geom):
        """Corners that are not the plan's own: those on the lines between the levels."""
        from shapely.geometry import Point

        return sum(1 for c in list(geom.exterior.coords)[:-1] if Point(c).distance(plan.boundary) > 0.05)

    assert len(walls(traced)) == len(walls(shaped)) == 4
    # the three raised parts: traced from the cells 27 corners inside the plan, with straight walls 7
    before = [inner_corners(g) for g in sorted(walls(traced), key=lambda g: g.area)[:3]]
    after = [inner_corners(g) for g in sorted(walls(shaped), key=lambda g: g.area)[:3]]
    assert sum(before) > 20 and sum(after) <= 8 and after[0] == 4, "the roof unit is a rectangle"
    assert _uncovered(plan, shaped["parts"]) == [] and all(g.is_valid for g in walls(shaped))
    assert sorted(round(p["h"], 1) for p in shaped["parts"]) == sorted(round(p["h"], 1) for p in traced["parts"])
    assert shaped["eave_m"] == traced["eave_m"] and shaped["top_m"] == traced["top_m"]


def _real_extras(name):
    """What goes with _real_shape(name) on the same cells: {"top": the highest return in metres
    above the base, "ndvi": the winter photo's, "landcover": the classes}."""
    with np.load(FIXTURES / f"shape_{name}.npz") as z:
        return {k: z[k] for k in ("top", "ndvi", "landcover")}


def test_real_crown_remnants_go_and_a_real_spire_stays():
    # a garage with what is left of a crown 10.7 m above its roof: green in the winter photo, canopy in the land cover
    plan, height, origin = _real_shape("802002050")
    extras = _real_extras("802002050")
    today = roofs.shape_building(plan, height, origin, RES)
    assert _walls(today)[-1] == (14.65, pytest.approx(8.1, abs=0.2)) and today["top_m"] == 14.65
    for kw in ({"ndvi": extras["ndvi"]}, {"landcover": extras["landcover"]}, extras):
        shaped = roofs.shape_building(plan, height, origin, RES, **kw)
        assert shaped["crowns"] == 1 and shaped["top_m"] < 6.0 and shaped["eave_m"] == today["eave_m"]
        assert _walls(shaped) == [(today["eave_m"], pytest.approx(plan.area, abs=0.1))], "one garage, whole"
    assert roofs.shape_building(plan, height, origin, RES, top=extras["top"])["top_m"] == 14.65, \
        "the crown is there to the LiDAR: the highest return does not give it away"
    # a house with what is left of a bare crown over its porch: not green in January (0.33), but canopy
    plan, height, origin = _real_shape("844146021")
    extras = _real_extras("844146021")
    today = roofs.shape_building(plan, height, origin, RES)
    assert _walls(today)[-1] == (8.08, pytest.approx(4.2, abs=0.2))
    assert roofs.shape_building(plan, height, origin, RES, ndvi=extras["ndvi"])["crowns"] == 0
    shaped = roofs.shape_building(plan, height, origin, RES, **extras)
    assert shaped["crowns"] == 1 and len(_walls(shaped)) == 1 and _walls(shaped)[0][0] == today["eave_m"]
    assert shaped["top_m"] == pytest.approx(8.05, abs=0.05), "the ridge of the house, which is real"
    # a church: the tower's stages and the spire on it are structure, grey in the photo, and stand on their returns
    plan, height, origin = _real_shape("503323058")
    today = roofs.shape_building(plan, height, origin, RES)
    assert _walls(today)[-2:] == [(23.44, pytest.approx(23.4, abs=0.3)), (31.21, pytest.approx(8.1, abs=0.3))]
    shaped = roofs.shape_building(plan, height, origin, RES, **_real_extras("503323058"))
    assert (shaped["crowns"], shaped["lowered"], shaped["needles"]) == (0, 0, 0)
    assert _walls(shaped) == _walls(today) and len(shaped["parts"]) == len(today["parts"])


def test_a_real_lean_to_is_not_filled_from_the_neighbours_roof_edge():
    # a small house with a lean-to: its cells have no roof surface and were filled from one column of cells
    # of the neighbour's roof inside the outline, a slab of 8.5 m2 at 8.57 m beside walls of 4.16 m
    plan, height, origin = _real_shape("850093510")
    extras = _real_extras("850093510")
    today = roofs.shape_building(plan, height, origin, RES)
    assert _walls(today) == [(4.16, pytest.approx(38.7, abs=0.3)), (8.57, pytest.approx(8.5, abs=0.3))]
    shaped = roofs.shape_building(plan, height, origin, RES, **extras)
    assert shaped["lowered"] == 1 and shaped["crowns"] == 0 and shaped["top_m"] < 5.5
    low, house = _walls(shaped)
    assert low == (pytest.approx(2.83, abs=0.05), pytest.approx(10.6, abs=1.0)), "the lean-to at the height its returns show"
    assert house[0] == 4.16 and _uncovered(plan, shaped["parts"]) == []
    assert all(_poly(p["polys"][0]).is_valid for p in shaped["parts"])
    # a house whose outline reaches over open ground at one gable end, with a branch above it: a block of
    # 4.4 m2 at 10.12 m. Its cells go back to the house (under 3 m2 of them: no part of their own)
    plan, height, origin = _real_shape("843967633")
    today = roofs.shape_building(plan, height, origin, RES)
    assert _walls(today)[-1] == (10.12, pytest.approx(4.4, abs=0.2))
    shaped = roofs.shape_building(plan, height, origin, RES, **_real_extras("843967633"))
    assert shaped["lowered"] == 1 and _walls(shaped) == [(7.49, pytest.approx(plan.area, abs=0.1))]
    assert shaped["top_m"] == pytest.approx(9.6, abs=0.1), "the ridge"


def test_real_pitched_roofs_inside_flat_segments_get_their_tiers_and_a_real_car_deck_stays_flat():
    # the pyramid roof of a corner pavilion, 14 x 14 m, on a flat-roofed building: drawn flat at 5.65 m
    plan, height, origin = _real_shape("538487343")
    today = roofs.shape_building(plan, height, origin, RES)
    assert today["form"] == "flat" and today["top_m"] == 7.35 and not [p for p in today["parts"] if p["kind"] == "roof"]
    shaped = roofs.shape_building(plan, height, origin, RES, pitched_groups=True)
    (pyramid,) = [seg for seg in shaped["segments"] if seg["form"] == "pitched"]
    assert pyramid["tiers"] >= 4 and 180 < pyramid["area_m2"] < 260 and shaped["top_m"] == pytest.approx(10.0, abs=0.3)
    assert shaped["form"] == "mixed" and shaped["eave_m"] == today["eave_m"], "storeys are still counted on the flat roof"
    assert _uncovered(plan, shaped["parts"]) == [] and all(_poly(p["polys"][0]).is_valid for p in shaped["parts"])
    # a hipped one-storey building with dormers: a flat box of 4 m
    plan, height, origin = _real_shape("911201355")
    today = roofs.shape_building(plan, height, origin, RES)
    assert today["form"] == "flat" and today["top_m"] == pytest.approx(5.24, abs=0.01)
    shaped = roofs.shape_building(plan, height, origin, RES, pitched_groups=True)
    assert shaped["top_m"] == pytest.approx(9.4, abs=0.3) and len([p for p in shaped["parts"] if p["kind"] == "roof"]) >= 6
    assert _uncovered(plan, shaped["parts"]) == [] and all(_poly(p["polys"][0]).is_valid for p in shaped["parts"])
    # What the plane test leaves open along the rim of the roof belongs to the roof. The pieces it cuts off
    # from the flat roof around it: levelled with that, they are 25 m2 of flat roof in slivers inside the
    # hipped one. And the slots of a cell or two that the flat roof reaches into it: left open, the walls
    # under the eaves have 33 corners in place of 25 and the lowest tier 142 in place of 126
    (hipped,) = [seg for seg in shaped["segments"] if seg["form"] == "pitched"]
    assert hipped["area_m2"] == pytest.approx(166.9, abs=0.3) and len(shaped["parts"]) <= 26
    (eaves,) = [p for p in shaped["parts"] if p["kind"] in ("body", "block") and p["h"] == hipped["wall_m"]]
    lowest = min((p for p in shaped["parts"] if p["kind"] == "roof"), key=lambda p: p["z0"])
    assert len(eaves["polys"][0][0]) <= 28 and len(lowest["polys"][0][0]) <= 134
    # the top deck of a parking garage, with the cars that stood on it when the LiDAR flew
    plan, height, origin = _real_shape("891303717")
    today = roofs.shape_building(plan, height, origin, RES)
    assert [p["kind"] for p in today["parts"]] == ["body"]
    assert roofs.shape_building(plan, height, origin, RES, pitched_groups=True)["parts"] == today["parts"]


def test_real_slopes_under_branches_and_beside_a_parapet_are_no_roofs_and_a_real_mansard_rim_is_one():
    # Media's finding R-roofs-05, three of the 36 groups the option finds there. What tells them apart is how
    # many of a group's cells hold two things (the highest return over 2 m above the lowest):
    #   245133991  branches over a flat roof: a hipped lump of 95 m2, drawn 3.8 m over the roof (0.47)
    #   899672278  the strip along a parapet, and a rooftop unit: five tiers up to 17 m (0.44)
    #   435132505  the sloping rim of a mansard, 247 m2: a roof, and the nearest to the limit (0.36)
    def shaped(name, **kw):
        plan, height, origin = _real_shape(name)
        extras = _real_extras(name)
        return roofs.shape_building(plan, height, origin, RES, top=extras["top"], ndvi=extras["ndvi"],
                                    landcover=extras["landcover"], straight_levels=True, **kw)

    def two_things(name):
        with np.load(FIXTURES / f"shape_{name}.npz") as z:
            return z["thick"]

    for name, lump_top, flat_top in (("245133991", 10.47, 6.72), ("899672278", 16.95, 15.97)):
        flat = shaped(name)
        unseen = shaped(name, pitched_groups=True)
        assert unseen["top_m"] == lump_top and len(unseen["parts"]) > len(flat["parts"]) + 10, "(to the roof surface alone it is a roof)"
        ruled = shaped(name, pitched_groups=True, thick=two_things(name))
        assert ruled["parts"] == flat["parts"] and ruled["top_m"] == flat_top, "no roof: as without the option"
    flat = shaped("435132505")
    rim = shaped("435132505", pitched_groups=True, thick=two_things("435132505"))
    assert rim["parts"] == shaped("435132505", pitched_groups=True)["parts"], "the mansard keeps its rim"
    (mansard,) = [seg for seg in rim["segments"] if seg["form"] == "pitched" and seg["tiers"]]
    assert mansard["tiers"] == 5 and mansard["area_m2"] == pytest.approx(246.8, abs=1.0) and len(rim["parts"]) == 31
    assert len(flat["parts"]) == 2 and rim["top_m"] == flat["top_m"] == 14.56


def _real_window(name):
    """(footprints, layers, ground, origin, landcover) of a window of Media's LiDAR grid."""
    from shapely import wkt

    with np.load(FIXTURES / f"window_{name}.npz") as z:
        fps = [{"id": f["id"], "geom": wkt.loads(f["wkt"]), "source": f["source"], "group": None}
               for f in json.loads(str(z["footprints"]))]
        layers = roofs.roof_layers(z["dsm"], z["low"], z["ground"], RES)
        return fps, layers, z["ground"], (float(z["origin"][0]), float(z["origin"][1])), z["landcover"]


def test_real_houses_without_footprints_get_straight_walls():
    fps, layers, ground, origin, landcover = _real_window("new_houses")
    centre = box(origin[0] + 15, origin[1] - 85, origin[0] + 85, origin[1] - 15)

    def added(**options):
        result = roofs.build(fps, layers, ground, origin, RES, landcover=landcover, region=centre,
                             options={"snap": False, **options})
        return [b for b in result["buildings"] if b["source"] == "lidar"], result

    lumps, _ = added()
    houses, result = added(straight_added=True)
    assert len(lumps) == len(houses) == 4 and [b["id"] for b in lumps] == [b["id"] for b in houses]
    assert min(_corners(b["geom"]) for b in lumps) > 30 and max(_corners(b["geom"]) for b in lumps) > 100, \
        "every step of the grid along every wall"
    assert max(_corners(b["geom"]) for b in houses) <= 16 and sorted(_corners(b["geom"]) for b in houses)[1] <= 8
    for lump, house in zip(lumps, houses):
        assert house["geom"].is_valid and _iou(house["geom"], lump["geom"]) > 0.8
        assert house["top_m"] == pytest.approx(lump["top_m"], abs=0.6)
        assert all(_poly(p["polys"][0]).is_valid for p in house["parts"])
    plans = [b["geom"] for b in result["buildings"]]
    for i, a in enumerate(plans):
        for b in plans[i + 1:]:
            assert a.intersection(b).area < 0.05, "no plan overlaps another"


def test_build_of_nothing_is_nothing():
    town = Town(40, 50)
    result = roofs.build([], town.layers(), town.ground, town.origin, RES)
    assert result["buildings"] == [] and result["dropped"] == [] and result["added"] == [] and result["snap"] == []


# ------------------------------------------------------------------ Media's real data


def test_media_courthouse_block():
    """The blocks around the courthouse from Media's LiDAR cache: skipped when the data is not
    on this machine."""
    cfg = load_config("media_borough")
    if not lidar.grid_cache_path(cfg).exists() or not footprints.buildings_path(cfg).exists():
        pytest.skip("Media's LiDAR grid or footprint file is not on this machine")
    import shapely
    from shapely.geometry import shape

    from pixelmedia.projection import local_frame

    frame = local_frame(cfg)
    e, n = (float(v) for v in frame.to_local(-75.39170, 39.91965))
    grids = lidar.load_layers(cfg, ("dsm", "ground", "low"))
    origin, res = grids["origin"], grids["res"]
    half = 260.0
    r0, r1, c0, c1 = roofs._cells((e - half, n - half, e + half, n + half), origin, res, grids["dsm"].shape)
    win_origin = (origin[0] + c0 * res, origin[1] - r0 * res)
    crop = {k: np.array(grids[k][r0:r1, c0:c1]) for k in ("dsm", "ground", "low")}
    del grids
    layers = roofs.roof_layers(crop["dsm"], crop["low"], crop["ground"], res)
    near = box(e - 170, n - 170, e + 170, n + 170)
    items = []
    for feature in json.loads(footprints.buildings_path(cfg).read_text())["features"]:
        geom = shapely.transform(shape(feature["geometry"]),
                                 lambda c: np.column_stack(frame.to_local(c[:, 0], c[:, 1])))
        if geom.intersects(near):
            p = feature["properties"]
            items.append({"id": p["objectid"], "geom": geom, "source": p["source"], "group": (p["source"], p["src_id"])})
    assert len(items) > 100
    result = roofs.build(items, layers, crop["ground"], win_origin, res, region=near)
    kept = {b["id"]: b for b in result["buildings"]}
    dropped = {d["id"]: d for d in result["dropped"]}
    assert 662330760 in dropped and dropped[662330760]["area_m2"] > 5000, "the demolished block is gone"
    courthouse = kept[469933234]
    assert 13.5 <= courthouse["eave_m"] <= 17.0, "the county's estimate is 49 ft (14.9 m)"
    assert 20.0 <= courthouse["top_m"] <= 28.0 and courthouse["form"] in ("pitched", "mixed")
    assert {"body", "roof"} <= {p["kind"] for p in courthouse["parts"]}
    heights = np.array([b["eave_m"] for b in result["buildings"]])
    assert 5.0 <= np.median(heights) <= 10.0 and heights.max() < 30.0
    for b in result["buildings"]:
        for p in b["parts"]:
            assert p["h"] > p["z0"] >= 0.0 and p["polys"]
