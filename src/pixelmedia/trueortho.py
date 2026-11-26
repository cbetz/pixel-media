"""True-ortho: put every roof's picture on its roof.

The aerial photo is rectified to the ground, not to the roofs. Anything
above the ground is pushed away from the point under the camera in
proportion to its height ("lean"): a surface point at local (e, n) that
stands h meters above the ground is shown by the photo at

    (e + h * ke, n + h * kn)

where (ke, kn), the lean in meters per meter of height, depends on where
the point is (which flight strip photographed it, and how far it is from
that strip's center line). The renderer drapes the photo straight down, so
without a correction every roof wears a strip of its neighbour's yard and
a strip of roof lies on the ground beside each building.

The steps, each a public function:

    height = photo_surface(dsm, ground, low, confirm=mask)   # what the photo shows, and how high it is
    rows = measure_roofs(rgb, grid, height, origin)          # where the photo shows each roof's outline
    model = fit_lean(rows)                                   # (ke, kn) everywhere: strips, wander, seam
    out, filled = true_ortho(rgb, grid, height, origin, model)

or the last three in one call: out, filled, report = correct_photo(rgb, grid,
height, origin). The model is measured on the photo that is handed in; no
constant of any photo is built in.

true_ortho resamples the photo so that every surface cell shows its own
picture, tests visibility (a surface the camera could not see behind a
higher one gets no picture), and fills what the photo cannot show from the
visible surface of the same kind next to it: hidden ground from visible
ground, never from a roof. roof_displacement says how far roofs' pictures
are from their roofs, before or after.

Around those steps, for a scene built from buildings' plans:

    full = plan_surface(height, origin, plans, seen=..., skip=new, fallback_m=eaves, top_m=tops)
    out, filled, report = correct_photo(rgb, grid, height, origin, surface=full, masks=masks)
    gone = gone_roof_mask(old_plans, old_heights, model, origin, full.shape)
    out, painted = fill_ground(out, grid, gone, blocked=full > 0, origin=origin)
    found = plan_evidence(rgb, grid, full_all, origin, plans, model)

(every cell of a plan at a height; the photo corrected with that surface,
with the mask of the roof nobody saw; the roof pictures of buildings that
have gone since, painted out; and a score for each plan: how much the
photo speaks for a roof under it.)

The lean is measured on `height`, the roofs the LiDAR is sure of; the photo
is corrected with `full`, in which no cell of a standing building's plan
is ground.

Conventions (pixelmedia.photogrid): a raster "on the LiDAR lattice" is
[row, col], row 0 at the north edge, cells of `res` meters, `origin` =
(west edge, north edge) in local meters; an image "on a grid" is
(grid.height, grid.width[, 3]) for a photogrid.MosaicGrid, which may be the
whole area or any window of it.

The height raster is an argument everywhere: meters above the ground of the
surface *the photo shows*, 0 or NaN where that is the ground. Trees are
ground here on purpose: the photo is leaf-off, a bare crown is see-through,
and what the photo shows at a tree is the ground under it, in place.
photo_surface is this module's simple version of that raster; a better roof
surface (pixelmedia.roofs) can be passed instead, through clean_surface.

Nothing here needs scipy; numpy and rasterio only.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from .lidar import RES_M, filled_ground
from .photogrid import MosaicGrid, lidar_to_mosaic, sample

# --- the photo surface (photo_surface) ---
# The audit's roof rule (output/media_borough/audit/scripts/a02_roofmask.py):
# no ground return, 2 m or more above the filled ground, and a plane through
# the 3 x 3 neighbourhood fits within 0.15 m (or the cell adjoins such a
# cell); pieces under 6 m2 are dropped.
ROOF_MIN_HEIGHT_M = 2.0
ROOF_MAX_PLANE_RESID_M = 0.15
ROOF_MIN_PIECE_M2 = 6.0
# A piece of roof is kept when this share of its cells is confirmed by
# another source (photo_surface's `confirm`). On Media, with the land
# cover's structure classes grown by 1 m: 5,901 pieces (668,700 m2) have
# 30 % or more, 4,869 (68,400 m2) less; of the pieces of 150 m2 or more,
# 43 of 1,661 have less (buildings newer than the 2022 land cover)
ROOF_MIN_CONFIRMED = 0.3
# Holes in a roof up to this size are roof (a chimney is 1 m2, a dormer's
# cheeks 2 to 4 m2). The courthouse's light wells are 60 m2 and more
ROOF_MAX_HOLE_M2 = 12.0

# --- measuring the lean (measure_roofs) ---
# Roof pieces smaller than this have too short an outline to be found in
# the photo (the audit's value)
MEASURE_MIN_PIECE_M2 = 60.0
# A piece whose outline is lower than this moves by less than a pixel or two
# for any plausible lean: it cannot say which strip it is in
MEASURE_MIN_HEIGHT_M = 3.0
# The lean searched, meters per meter of height, east and north. Media's
# strips reach 0.55 east; the north component is under 0.1
MEASURE_KE_MAX = 0.9
MEASURE_KN_MAX = 0.3
MEASURE_KE_STEP = 0.01
MEASURE_KN_STEP = 0.02
# The photo's edges: gradient of the luminance after a Gaussian of this
# many pixels
EDGE_SIGMA_PX = 1.0
# Each row keeps the score of every east lean searched (the best over
# north leans within this), so that the strips can be compared roof by
# roof once their lines are known
PROFILE_MAX_KN = 0.06
# Fewer cells than this make no outline
MEASURE_MIN_POINTS = 24
# A roof bends (ridge, hip, valley) where a plane through 3 x 3 cells
# misfits by this much: more than a flat or evenly sloping roof's few cm,
# less than a step
CREASE_RESID_M = (0.06, 0.5)

LUMA = np.array([0.299, 0.587, 0.114], np.float32)


# ---------------------------------------------------------------- small array tools


def _dilate(mask: np.ndarray, r: int = 1) -> np.ndarray:
    """Binary dilation with a (2r + 1) square (False outside the array)."""
    out = np.asarray(mask, bool)
    for _ in range(int(r)):
        p = np.pad(out, 1)
        acc = np.zeros_like(out)
        for i in range(3):
            for j in range(3):
                acc |= p[i:i + out.shape[0], j:j + out.shape[1]]
        out = acc
    return out


def _erode(mask: np.ndarray, r: int = 1) -> np.ndarray:
    """Binary erosion with a (2r + 1) square (False outside the array)."""
    return ~_dilate(~np.asarray(mask, bool), r) if r else np.asarray(mask, bool)


def _gauss_kernel(sigma: float) -> np.ndarray:
    r = max(1, int(math.ceil(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return (k / k.sum()).astype(np.float32)


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur of a 2-D array, edges repeated; float32."""
    a = np.asarray(a, np.float32)
    k = _gauss_kernel(sigma)
    r = len(k) // 2
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        p = np.pad(a, pad, mode="edge")
        out = np.zeros_like(a)
        for i, w in enumerate(k):
            out += w * (p[i:i + a.shape[0], :] if axis == 0 else p[:, i:i + a.shape[1]])
        a = out
    return a


def _luma(rgb: np.ndarray) -> np.ndarray:
    return np.asarray(rgb, np.float32) @ LUMA


def edge_map(rgb: np.ndarray, sigma_px: float = EDGE_SIGMA_PX) -> np.ndarray:
    """The photo's edges: gradient magnitude of the luminance after a
    Gaussian blur of `sigma_px` pixels, float32, the shape of the image."""
    gy, gx = np.gradient(_blur(_luma(rgb), sigma_px))
    return np.hypot(gx, gy)


def _plane_resid(z: np.ndarray) -> np.ndarray:
    """RMS residual (m) of the least-squares plane through each cell's 3 x 3
    neighbourhood; NaN where any of the nine cells is NaN. A flat or evenly
    sloping roof gives a few cm, a bare tree crown decimeters to meters."""
    z = np.asarray(z, np.float32)
    h, w = z.shape
    p = np.pad(z, 1, constant_values=np.nan)
    nb = [[p[i:i + h, j:j + w] for j in range(3)] for i in range(3)]
    mean = sum(nb[i][j] for i in range(3) for j in range(3)) / 9.0
    bx = (sum(nb[i][2] for i in range(3)) - sum(nb[i][0] for i in range(3))) / 6.0
    by = (sum(nb[2][j] for j in range(3)) - sum(nb[0][j] for j in range(3))) / 6.0
    ss = np.zeros_like(z)
    for i in range(3):
        for j in range(3):
            r = nb[i][j] - (mean + bx * (j - 1) + by * (i - 1))
            ss += r * r
    return np.sqrt(ss / 9.0)


def _transform(origin, res):
    from rasterio.transform import Affine

    return Affine(res, 0, origin[0], 0, -res, origin[1])


# ---------------------------------------------------------------- the photo surface


def _label(mask: np.ndarray, connectivity: int = 4):
    """(labels, count): the connected regions of a boolean raster (4-
    connected, or 8 with `connectivity`), as an int32 raster holding
    1..count inside them and 0 elsewhere, numbered in scan order."""
    from rasterio.features import rasterize, shapes
    from rasterio.transform import Affine

    if not mask.any():
        return np.zeros(mask.shape, np.int32), 0
    mask = np.ascontiguousarray(mask)
    tf = Affine(1, 0, 0, 0, -1, 0)
    geoms = [(g, i + 1) for i, (g, _) in enumerate(shapes(mask.astype(np.uint8), mask=mask, transform=tf,
                                                          connectivity=connectivity))]
    labels = rasterize(geoms, out_shape=mask.shape, transform=tf, fill=0, dtype="int32")
    if connectivity != 4:
        labels[~mask] = 0  # the outline of an 8-connected region can pass over a cell that is not in it
    return labels, len(geoms)


def _median3_at(a: np.ndarray, where: np.ndarray) -> np.ndarray:
    """The median of the finite values in the 3 x 3 neighbourhood of every
    cell of `where`, as a 1-D array in np.nonzero(where) order."""
    rr, cc = np.nonzero(where)
    p = np.pad(a, 1, constant_values=np.nan)
    out = np.empty(len(rr), np.float32)
    step = 2_000_000
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a cell with no finite neighbour: NaN
        for i in range(0, len(rr), step):
            r, c = rr[i:i + step], cc[i:i + step]
            out[i:i + step] = np.nanmedian(np.stack([p[r + dy, c + dx] for dy in range(3) for dx in range(3)]),
                                           axis=0)
    return out


def photo_surface(dsm: np.ndarray, ground: np.ndarray, low: np.ndarray | None = None, *, res: float = RES_M,
                  ground_filled: np.ndarray | None = None, confirm: np.ndarray | None = None,
                  min_height_m: float = ROOF_MIN_HEIGHT_M, max_plane_resid_m: float = ROOF_MAX_PLANE_RESID_M,
                  min_piece_m2: float = ROOF_MIN_PIECE_M2, min_confirmed: float = ROOF_MIN_CONFIRMED,
                  max_hole_m2: float = ROOF_MAX_HOLE_M2) -> np.ndarray:
    """Height above the ground of the surface the photo shows, on the LiDAR
    lattice: float32, 0 where that surface is the ground. This module's
    simple version of the raster every function here takes as `height`.

    dsm, ground and low are the grids of lidar.load_layers (highest return,
    lowest ground return, lowest class-1 return; NaN where empty).
    ground_filled is lidar.filled_ground(ground), computed here if absent.

    What gets a height, and which:
    - A roof seen by the highest return (no ground return in the cell,
      `min_height_m` or more above the filled ground, and a plane through
      its 3 x 3 neighbourhood fits within `max_plane_resid_m`, or the cell
      adjoins such a cell): the highest return. This is the audit's roof
      rule (a02_roofmask.py).
    - A roof under bare branches (the same rule holds for the lowest
      class-1 return but not for the highest, which is a twig): the lowest
      class-1 return. The photo shows the roof through the branches.
    - Everything else is 0: open ground, cars, hedges, and trees. A bare
      crown is see-through in a leaf-off photo: what the photo shows at a
      tree is the ground under it, where it is. Giving trees their height
      would drag that ground sideways and mark the ground behind every
      tree as hidden.
    Then, piece by piece (4-connected):
    - Pieces under `min_piece_m2` are dropped.
    - `confirm`, a boolean raster on the lattice, says where something else
      knows of a building that stood when the photo was taken (the land
      cover's structure classes, footprints). A piece with under
      `min_confirmed` of its cells confirmed is dropped. The roof rule
      alone also takes dense evergreen crowns and thick branches for
      roofs (on Media 4,869 pieces, 68,000 m2, 9 % of all "roof", have no
      structure in the land cover; nearly all lie under its canopy), and
      moving a 20 m treetop's picture 9 m smears the woods. It also finds
      buildings newer than the photo, whose picture must not be moved
      either. Without `confirm` nothing is dropped for this reason.
    - Holes of up to `max_hole_m2` enclosed by roof (chimneys, dormer
      cheeks, vents, twigs over a roof) become roof at the height of the
      roof around them, unless the cell is open ground (it has a ground
      return and nothing `min_height_m` above it): a hole left in a roof
      would be "ground hidden behind the roof" and be filled with the
      colour of the yard.
    - Each roof cell takes the median of the roof cells in its 3 x 3
      neighbourhood: a chimney or an aerial is not a step in the roof."""
    dsm = np.asarray(dsm, np.float32)
    ground = np.asarray(ground, np.float32)
    g = filled_ground(ground, res) if ground_filled is None else np.asarray(ground_filled, np.float32)
    no_ground = np.isnan(ground)
    out = np.zeros(dsm.shape, np.float32)
    for surf in (low, dsm):  # the highest return last: it wins where both see a roof
        if surf is None:
            continue
        surf = np.asarray(surf, np.float32)
        with np.errstate(invalid="ignore"):
            hag = surf - g
            elevated = np.isfinite(surf) & no_ground & (hag >= min_height_m)
            core = elevated & (_plane_resid(surf) < max_plane_resid_m)
        mask = elevated & _dilate(core, 1)
        out[mask] = hag[mask]
        del hag, elevated, core, mask
    with np.errstate(invalid="ignore"):
        open_ground = ~no_ground & ~(dsm - g >= min_height_m)
    return clean_surface(out, confirm=confirm, open_ground=open_ground, res=res, min_piece_m2=min_piece_m2,
                         min_confirmed=min_confirmed, max_hole_m2=max_hole_m2)


def clean_surface(height: np.ndarray, *, confirm: np.ndarray | None = None, open_ground: np.ndarray | None = None,
                  res: float = RES_M, min_piece_m2: float = ROOF_MIN_PIECE_M2,
                  min_confirmed: float = ROOF_MIN_CONFIRMED, max_hole_m2: float = ROOF_MAX_HOLE_M2) -> np.ndarray:
    """Any roof-height raster made fit for true_ortho: float32 on the same
    lattice, 0 off the roofs. photo_surface ends with it; use it on a roof
    surface from elsewhere (pixelmedia.roofs: surface minus filled ground)
    to get the same guarantees.

    height is meters above the ground, 0 or NaN where there is no roof.
    Piece by piece (4-connected):
    - pieces under `min_piece_m2` go;
    - with `confirm` (boolean, on the lattice: where another source knows
      of a building that stood when the photo was taken), pieces with
      under `min_confirmed` of their cells confirmed go;
    - holes of up to `max_hole_m2` enclosed by roof become roof at the
      height of the roof around them, except cells of `open_ground`
      (boolean: a ground return and nothing standing on it), which stay
      ground;
    - each roof cell takes the median of the roof cells in its 3 x 3
      neighbourhood.
    Why each matters is in photo_surface."""
    out = _clean_height(height)
    roof = out > 0
    labels, count = _label(roof)
    if count:
        cells = np.bincount(labels[roof], minlength=count + 1)
        keep = cells * res * res >= min_piece_m2 - 1e-9
        if confirm is not None:
            confirm = np.asarray(confirm, bool)
            if confirm.shape != roof.shape:
                raise ValueError(f"confirm is {confirm.shape}, the height grid is {roof.shape}")
            sure = np.bincount(labels[roof], weights=confirm[roof], minlength=count + 1)
            keep &= sure >= min_confirmed * cells
        keep[0] = False
        roof &= keep[labels]
    del labels
    out[~roof] = 0.0
    if not roof.any():
        return out
    if max_hole_m2 > 0:  # holes enclosed by roof
        from rasterio.features import sieve

        hole_cells = int(max_hole_m2 / (res * res))
        hole = (sieve(roof.astype(np.uint8), size=hole_cells + 1, connectivity=4).astype(bool) | roof) & ~roof
        if open_ground is not None:
            hole &= ~np.asarray(open_ground, bool)
        values = np.where(roof, out, np.float32(np.nan))
        for _ in range(hole_cells):  # from the rim inward: each pass fills the hole cells that touch a value
            todo = hole & np.isnan(values)
            if not todo.any():
                break
            fill = _median3_at(values, todo)
            values[todo] = fill
            if not np.isfinite(fill).any():
                break
        got = hole & np.isfinite(values)
        out[got] = values[got]
        roof |= got
        del values, hole, got
    out[roof] = _median3_at(np.where(roof, out, np.float32(np.nan)), roof)
    return out


# --- the plan surface (plan_surface) ---
# What the LiDAR saw in a plan cell (`seen`) is not the building when it
# stands more than this above the building's own top (`top_m`): under a tree
# the lowest return is a branch. On Media 2,505 seen cells (626 m2) in 351
# plans stand more than 1 m above their building's top; at one house of
# 126 m2 (top 9.4 m) 54 m2 of the plan stood at 16 m, and that false column
# hid a quarter of the roof behind it, which came out in streaks. Media's
# two steeples (seen at 23 and 21 m, tops 31 and 26 m) and its roof units
# stand under their building's top and stay
PLAN_SEEN_OVER_TOP_M = 1.0
# In a plan where under this share of the cells has a value (a roof cell, or
# something seen) those few say less about the roof than the building's own
# eave: the plan's other cells take its fallback height. Without the rule
# 2 m2 of branch over a corner of a dark roof of 240 m2 set all of it to the
# branch's height. On Media one standing plan is that sparse (37 seen cells
# of 653, a flat roof: 7.4 m by its eave, 5.9 m by the cells)
PLAN_MIN_VALUED_SHARE = 0.1


def plan_surface(height: np.ndarray, origin, plans, *, res: float = RES_M, seen: np.ndarray | None = None,
                 skip=None, fallback_m=None, top_m=None, over_top_m: float = PLAN_SEEN_OVER_TOP_M,
                 min_valued: float = PLAN_MIN_VALUED_SHARE, info: dict | None = None) -> np.ndarray:
    """The surface with every cell inside a building's plan at a height:
    float32 on the lattice, `height` where it has a roof, and a height for
    the plan cells it has none for. For true_ortho, after the lean has been
    measured on `height` itself (correct_photo's `surface`).

    Why. The roof rule (photo_surface, pixelmedia.roofs) knows smooth roof
    only. On Media 11 % of the cells inside the plans of standing buildings
    are no roof to it: the cell the roof's edge runs through (half of the
    outermost ring), rough and dark roofs (a membrane that returns no
    pulse, roof equipment), low wings. To true_ortho such a cell is ground:
    its picture is not moved with the roof, and where the smooth part of
    its own roof hides it, it is painted over with the colour of the yard.
    88 roofs in Media's frames were a fifth or more made-up colour, 60 of
    them a fifth or more painted as ground.

    height    the roof surface (clean_surface): meters above the ground, 0
              or NaN off the roofs. Its roof cells come back unchanged.
    plans     one polygon per building (shapely, local meters). A cell
              belongs to the plan that holds its center.
    seen      optional float raster on the lattice: meters above the ground
              of whatever solid thing the LiDAR saw in a cell that is no
              roof in `height`, NaN or 0 where it saw nothing solid (the
              roofs module's surface minus the filled ground, wherever it
              has one, on its mask or off it).
    skip      optional, one flag per plan: True leaves the plan's cells as
              they are (a building newer than the photo: the photo shows
              the lot, and the lot's picture must stay where it is).
    fallback_m  optional, one height per plan (or None): the building's
              eave above the ground, for a plan in which `height` and
              `seen` have next to nothing (see below). Without it such a
              plan goes by its few cells, or stays ground if it has none.
    top_m     optional, one height per plan (or None): the building's
              highest point above its ground, anything that stands on it
              included (a spire, a tower). What was `seen` more than
              `over_top_m` (PLAN_SEEN_OVER_TOP_M, 1 m) above it is not the
              building, and counts as not seen. Without it `seen` is taken
              as it comes.
    info      a dict that receives the counts "plan_cells" (cells in plans
              that are not skipped), "roof_cells" (already roof),
              "seen_cells", "neighbour_cells", "fallback_cells" and
              "left_cells" (still ground), which add up to the plan cells
              that were no roof; "over_top_cells" (seen, but above the
              building's top: among the cells that then took a neighbour's
              height or the fallback) and "sparse_plans" (plans whose few
              values gave way to the fallback).

    A plan cell without a roof takes, in this order:
    - what the LiDAR saw there (`seen`, if no higher than the building's
      top allows), then the median of its plan's values in the 3 x 3 cells
      around it, so that one vent is no step. A low wing keeps its own
      height: at the house's height its picture would be fetched a
      storey's lean away.
    - else the median of its plan's values in the 3 x 3 cells around it,
      from the cells that have a value outward: the rim takes the height
      of the roof beside it, a dark roof the heights of the cells that
      returned a pulse.
    - else, in a plan without any value, the plan's `fallback_m`.
    But in a plan where under `min_valued` (PLAN_MIN_VALUED_SHARE, a tenth)
    of the cells has a value, roof and seen together, and that has a
    fallback, the fallback wins: every cell that is no roof takes it,
    whatever was seen there.
    Values never cross from one plan into its neighbour (a party wall
    between two heights stays a step; a roof outside every plan gives
    nothing to the plan beside it), and cells outside every plan are not
    touched. On Media 84 % of the cells without a roof lie within 1.5 m of
    one in their own plan (92 % within 4 m); open ground deeper inside a
    plan than 1 m comes to 33 m2 in pieces of 10 m2 or more, so a plan's
    courtyard must be a hole in its polygon, as the roofs module draws
    them."""
    from rasterio.features import rasterize

    out = _clean_height(height)
    plans = list(plans)
    skip = [False] * len(plans) if skip is None else [bool(s) for s in skip]
    if len(skip) != len(plans):
        raise ValueError(f"{len(skip)} skip flags for {len(plans)} plans")
    if fallback_m is not None and len(fallback_m) != len(plans):
        raise ValueError(f"{len(fallback_m)} fallback heights for {len(plans)} plans")
    if top_m is not None and len(top_m) != len(plans):
        raise ValueError(f"{len(top_m)} top heights for {len(plans)} plans")
    if seen is not None and np.shape(seen) != out.shape:
        raise ValueError(f"seen is {np.shape(seen)}, the height grid is {out.shape}")
    counts = {"plan_cells": 0, "roof_cells": 0, "seen_cells": 0, "neighbour_cells": 0, "fallback_cells": 0,
              "left_cells": 0, "over_top_cells": 0, "sparse_plans": 0}
    if info is not None:
        info.update(counts)
    shapes = [(g, i + 1) for i, (g, s) in enumerate(zip(plans, skip)) if not s and not g.is_empty]
    if not shapes:
        return out

    def per_plan(heights, none):
        """One value per plan index (0 is no plan): the given heights, `none` where there is no usable one."""
        table = np.full(len(plans) + 1, none, np.float32)
        for i, value in enumerate([] if heights is None else heights):
            if value is not None and np.isfinite(value) and value > 0:
                table[i + 1] = min(float(value), MAX_HEIGHT_M)
        return table

    wanted = per_plan(fallback_m, 0.0)
    rows, cols = out.shape
    # one cell of padding all round: no neighbourhood below needs an edge case
    plan = np.zeros((rows + 2, cols + 2), np.int32)
    plan[1:-1, 1:-1] = rasterize(shapes, out_shape=out.shape, transform=_transform(origin, res), fill=0, dtype="int32")
    values = np.full((rows + 2, cols + 2), np.nan, np.float32)
    values[1:-1, 1:-1] = np.where(out > 0, out, np.float32(np.nan))
    rr, cc = np.nonzero((plan > 0) & np.isnan(values))  # the plan cells without a roof, in the padded lattice
    counts["plan_cells"] = int((plan > 0).sum())
    counts["roof_cells"] = counts["plan_cells"] - len(rr)

    def around(r, c):
        """The median of the values of the cell's own plan in its 3 x 3 neighbourhood (NaN if there is none).
        Only its own plan's: a neighbour's roof, or a roof outside every plan, gives it nothing."""
        if not len(r):
            return np.zeros(0, np.float32)
        own = plan[r, c]
        stack = np.stack([np.where(plan[r + dy, c + dx] == own, values[r + dy, c + dx], np.float32(np.nan))
                          for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a cell with no value around it: NaN
            return np.nanmedian(stack, axis=0).astype(np.float32)

    s = np.zeros(len(rr), np.float32)  # what was seen in each of those cells, 0 for nothing
    if seen is not None and len(rr):
        s = _clean_height(seen, MAX_HEIGHT_M)[rr - 1, cc - 1]
        if top_m is not None:  # above the building's own top: a branch, not the building
            over = s > per_plan(top_m, np.inf)[plan[rr, cc]] + np.float32(over_top_m)
            counts["over_top_cells"] = int(over.sum())
            s[over] = 0.0
    if len(rr) and wanted.any():  # a plan with a value in only a few of its cells goes by its fallback
        own = plan[rr, cc]
        cells = np.bincount(plan[plan > 0], minlength=len(plans) + 1)
        valued = cells - np.bincount(own, minlength=len(plans) + 1) + np.bincount(own[s > 0],
                                                                                  minlength=len(plans) + 1)
        sparse = (wanted > 0) & (valued < min_valued * cells)
        counts["sparse_plans"] = int((sparse & (valued > 0)).sum())
        got = sparse[own]
        values[rr[got], cc[got]] = wanted[own[got]]
        counts["fallback_cells"] += int(got.sum())
        rr, cc, s = rr[~got], cc[~got], s[~got]
    if len(rr):
        got = s > 0
        values[rr[got], cc[got]] = s[got]
        values[rr[got], cc[got]] = around(rr[got], cc[got])  # every seen cell from the values as seen: no order
        counts["seen_cells"] = int(got.sum())
        rr, cc = rr[~got], cc[~got]
    step = 2_000_000
    while len(rr):  # from the cells with a value outward, a ring of cells a round
        fill = np.concatenate([around(rr[i:i + step], cc[i:i + step]) for i in range(0, len(rr), step)])
        got = np.isfinite(fill)
        if not got.any():
            break
        values[rr[got], cc[got]] = fill[got]
        counts["neighbour_cells"] += int(got.sum())
        rr, cc = rr[~got], cc[~got]
    if len(rr):  # what no value reached: a part of a plan that touches no cell with a value
        fill = wanted[plan[rr, cc]]
        got = fill > 0
        values[rr[got], cc[got]] = fill[got]
        counts["fallback_cells"] += int(got.sum())
        rr, cc = rr[~got], cc[~got]
    counts["left_cells"] = int(len(rr))
    inside = plan[1:-1, 1:-1] > 0
    out[inside] = np.nan_to_num(values[1:-1, 1:-1][inside], nan=0.0)
    if info is not None:
        info.update(counts)
    return out


def _clean_height(height: np.ndarray, max_height_m: float | None = None) -> np.ndarray:
    """The height raster as this module uses it: float32, NaN and negative
    values 0, capped at max_height_m."""
    h = np.nan_to_num(np.asarray(height, np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    np.maximum(h, 0.0, out=h)
    if max_height_m is not None:
        np.minimum(h, np.float32(max_height_m), out=h)
    return h


# ---------------------------------------------------------------- roof pieces


def roof_pieces(height: np.ndarray, origin, *, res: float = RES_M, min_piece_m2: float = MEASURE_MIN_PIECE_M2,
                connectivity: int = 4):
    """The connected pieces of roof (height > 0) of at least `min_piece_m2`.

    Returns (labels, pieces): `labels` is an int32 raster on the lattice,
    0 where no piece is and the piece's id (1, 2, ...) inside it; `pieces`
    is a list, in id order, of {"id", "area_m2", "e", "n" (a point inside
    the piece, local meters), "window": (r0, r1, c0, c1) the cells of its
    bounding box, "h_median"}. Ids run from the north-west: by the north
    edge of the bounding box, then its west edge, then area."""
    from rasterio.features import rasterize, shapes
    from shapely.geometry import shape as to_shape

    h = _clean_height(height)
    mask = h > 0
    found = []
    if mask.any():
        for geom, _ in shapes(mask.astype(np.uint8), mask=mask, transform=_transform(origin, res),
                              connectivity=connectivity):
            p = to_shape(geom)
            if p.area >= min_piece_m2 - 1e-9:
                found.append(p)
    found.sort(key=lambda p: (-round(p.bounds[3], 3), round(p.bounds[0], 3), -p.area))
    labels = np.zeros(h.shape, np.int32)
    if found:
        labels = rasterize([(p, i + 1) for i, p in enumerate(found)], out_shape=h.shape,
                           transform=_transform(origin, res), fill=0, dtype="int32")
    pieces = []
    for i, p in enumerate(found):
        minx, miny, maxx, maxy = p.bounds
        c0, c1 = int(round((minx - origin[0]) / res)), int(round((maxx - origin[0]) / res))
        r0, r1 = int(round((origin[1] - maxy) / res)), int(round((origin[1] - miny) / res))
        inside = labels[r0:r1, c0:c1] == i + 1
        c = p.representative_point()
        pieces.append({"id": i + 1, "area_m2": float(p.area), "e": float(c.x), "n": float(c.y),
                       "window": (r0, r1, c0, c1), "h_median": float(np.median(h[r0:r1, c0:c1][inside]))})
    return labels, pieces


# ---------------------------------------------------------------- measuring the lean, roof by roof


def _outline_points(inside: np.ndarray, h: np.ndarray):
    """(rows, cols, heights) of the cells along a piece's outline: the ring
    of cells just outside the piece, each with the roof's height beside it
    (the median of the piece's cells in its 3 x 3 neighbourhood, so one odd
    edge cell does not set it).

    Why the ring outside: a cell is roof only if it has no ground return,
    so a cell the roof's edge runs through is usually not roof, and the
    true edge lies a quarter of a cell outside the piece on average. On
    Media (2,340 roofs the photo covers, on the unconfirmed surface) this
    ring finds 1,598 roofs clearly with a scatter of 0.07 in the lean; the
    piece's own outermost cells find 1,050 with 0.13, both rings together
    1,254 with 0.06, the two rings outside 1,111 with 0.09."""
    outer = _dilate(inside, 1) & ~inside
    hp = np.pad(np.where(inside, h, np.nan), 1, constant_values=np.nan)
    rr, cc = np.nonzero(outer)
    stack = np.stack([hp[rr + i, cc + j] for i in range(3) for j in range(3)])
    return rr, cc, np.nanmedian(stack, axis=0).astype(np.float32)


def _peak(score: np.ndarray):
    """Sub-step position of the maximum of a score surface: (row, col,
    value, on_edge), row and col fractional. A quadratic is fitted to the
    3 x 3 cells around the maximum."""
    j, i = np.unravel_index(int(np.argmax(score)), score.shape)
    on_edge = j < 1 or i < 1 or j > score.shape[0] - 2 or i > score.shape[1] - 2
    if on_edge:
        return float(j), float(i), float(score[j, i]), True
    z = score[j - 1:j + 2, i - 1:i + 2].astype(float)
    yy, xx = np.mgrid[-1:2, -1:2]
    x, y = xx.ravel().astype(float), yy.ravel().astype(float)
    a = np.column_stack([np.ones(9), x, y, x * x, x * y, y * y])
    c, *_ = np.linalg.lstsq(a, z.ravel(), rcond=None)
    hm = np.array([[2 * c[3], c[4]], [c[4], 2 * c[5]]])
    try:
        d = -np.linalg.solve(hm, c[1:3])
        ok = bool(np.all(np.linalg.eigvalsh(hm) < 0) and np.all(np.abs(d) <= 1.0))
    except np.linalg.LinAlgError:
        ok = False
    if not ok:
        d = np.zeros(2)
    val = float(c[0] + c[1] * d[0] + c[2] * d[1] + c[3] * d[0] ** 2 + c[4] * d[0] * d[1] + c[5] * d[1] ** 2)
    return j + float(d[1]), i + float(d[0]), val, False


def _crease_points(inside: np.ndarray, h: np.ndarray):
    """(rows, cols, heights) of the cells where a roof bends: ridges, hips
    and valleys, two cells or more inside the piece's outline. A plane
    through such a cell's 3 x 3 neighbourhood misfits by CREASE_RESID_M
    (6 cm to half a meter; a step higher than that is a wall, which hides
    what is behind it). In the photo a crease is the line where the lit
    slope meets the shaded one."""
    resid = _plane_resid(np.where(inside, h, np.nan))
    with np.errstate(invalid="ignore"):
        crease = _erode(inside, 2) & (resid >= CREASE_RESID_M[0]) & (resid < CREASE_RESID_M[1])
    rr, cc = np.nonzero(crease)
    return rr, cc, h[rr, cc].astype(np.float32)


def measure_roofs(rgb: np.ndarray, grid: MosaicGrid, height: np.ndarray, origin, *, res: float = RES_M,
                  min_piece_m2: float = MEASURE_MIN_PIECE_M2, min_height_m: float = MEASURE_MIN_HEIGHT_M,
                  ke_max: float = MEASURE_KE_MAX, kn_max: float = MEASURE_KN_MAX,
                  ke_step: float = MEASURE_KE_STEP, kn_step: float = MEASURE_KN_STEP,
                  feature: str = "outline", pieces=None) -> list[dict]:
    """Where the photo shows each roof: the lean of every roof piece,
    measured on the picture itself.

    For each connected piece of roof of `min_piece_m2` or more whose
    outline stands `min_height_m` or more above the ground, the piece's
    outline is laid over the photo's edges (edge_map) for every lean
    (ke, kn) within +-`ke_max`, +-`kn_max`: each outline cell is moved by
    its own height times the lean, so the eaves move less than the gable
    peak, as they do in the photo. The lean with the most edge under the
    outline is where the photo shows that roof.

    feature="creases" uses the roof's ridges, hips and valleys instead of
    its outline (_crease_points). They lie inside the roof, where true_ortho
    leaves no edge of its own making, so they check a corrected photo
    without flattering it. One roof's creases are a poor match (a ridge
    running east-west says nothing about an east-west lean: on Media a
    third of the roofs match clearly, with twice the outline's error);
    use them summed over many roofs (the "profile" of every row).

    rgb is the photo on `grid` (the whole area or a window); height is the
    photo-surface raster on the LiDAR lattice at `origin`. Pieces that are
    not wholly inside the grid, with room for the search, are skipped, and
    so are pieces where the photo has no edge at all (ground that was never
    fetched). `pieces` may be the result of roof_pieces(height, origin), to
    reuse it.

    Returns one dict per measured piece, in piece order: "id", "e", "n",
    "area_m2", "h_median", "h_outline" (median height of the cells used),
    "ke", "kn" (the lean found, meters per meter of height; positive ke =
    the picture is east of the roof), "contrast" (the peak over the median
    of the search: 1 = no match at all), "contrast_at_zero" (the same for
    no lean), "on_edge" (the peak is at the limit of the search: no match),
    "points" (cells used), and "profile": the score of every east lean
    searched, -ke_max to ke_max in steps of ke_step, over the median (the
    best over north leans within PROFILE_MAX_KN), from which fit_lean tells
    the strips apart roof by roof."""
    if feature not in ("outline", "creases"):
        raise ValueError(f"feature must be 'outline' or 'creases', not {feature!r}")
    points_of = _outline_points if feature == "outline" else _crease_points
    h = _clean_height(height)
    labels, plist = pieces if pieces is not None else roof_pieces(h, origin, res=res, min_piece_m2=min_piece_m2)
    px_e, px_n = grid.pixel_size_m
    ke = np.arange(-round(ke_max / ke_step), round(ke_max / ke_step) + 1) * ke_step
    kn = np.arange(-round(kn_max / kn_step), round(kn_max / kn_step) + 1) * kn_step
    zero = (len(kn) // 2, len(ke) // 2)
    near_zero = np.abs(kn) <= PROFILE_MAX_KN + 1e-9
    rows = []
    for p in plist:
        r0, r1, c0, c1 = p["window"]
        r0, r1, c0, c1 = max(r0 - 2, 0), min(r1 + 2, h.shape[0]), max(c0 - 2, 0), min(c1 + 2, h.shape[1])
        inside = labels[r0:r1, c0:c1] == p["id"]
        rr, cc, hh = points_of(inside, h[r0:r1, c0:c1])
        if len(rr) < MEASURE_MIN_POINTS or not np.isfinite(hh).all():
            continue
        h_outline = float(np.median(hh))
        if h_outline < min_height_m:
            continue
        e = origin[0] + (c0 + cc + 0.5) * res
        n = origin[1] - (r0 + rr + 0.5) * res
        reach_e, reach_n = float(hh.max()) * ke_max + 2.0, float(hh.max()) * kn_max + 2.0
        try:
            win = grid.window_of_bounds((e.min() - reach_e, n.min() - reach_n, e.max() + reach_e, n.max() + reach_n),
                                        clip=False)
            rs, cs = win.slices_in(grid)
        except ValueError:
            continue  # the search would leave the photo
        edges = edge_map(rgb[rs, cs])
        x, y = win.local_to_px(e, n)
        ix = np.floor(x[:, None] + hh[:, None] * (ke[None, :] / px_e)).astype(np.intp)
        iy = np.floor(y[:, None] - hh[:, None] * (kn[None, :] / px_n)).astype(np.intp)
        np.clip(ix, 0, win.width - 1, out=ix)
        np.clip(iy, 0, win.height - 1, out=iy)
        score = edges[iy[:, :, None], ix[:, None, :]].mean(axis=0)  # [kn, ke]
        med = float(np.median(score))
        if not med > 1e-3:
            continue  # no photo here
        j, i, val, on_edge = _peak(score)
        rows.append({"id": p["id"], "e": p["e"], "n": p["n"], "area_m2": p["area_m2"], "h_median": p["h_median"],
                     "h_outline": h_outline, "ke": float(ke[0] + i * ke_step), "kn": float(kn[0] + j * kn_step),
                     "contrast": val / med, "contrast_at_zero": float(score[zero]) / med, "on_edge": bool(on_edge),
                     "points": int(len(rr)),
                     "profile": [round(float(v), 3) for v in score[near_zero].max(axis=0) / med]})
    return rows


# ---------------------------------------------------------------- the lean model


# Which measured roofs the fit believes: a clear peak (the audit's value),
# and next to no north-south lean. Media's strips were flown north-south
# with a sensor that looks straight down along the track, so a roof that
# seems to lean 0.1 north or south has been matched to something else
# (a shadow edge, the neighbour's roof)
FIT_MIN_CONTRAST = 1.35
FIT_MAX_KN = 0.10
# A roof belongs to a strip when its lean is within this of the strip's
# line. The scatter of good matches is 0.07; the strips are 0.9 apart
FIT_TOL = 0.12
# A strip needs this many roofs and this share of all believed roofs
FIT_MIN_STRIP_ROWS = 30
FIT_MIN_STRIP_SHARE = 0.04
# ... and four times the roofs that a window of leans would hold if the
# roofs lay anywhere (false matches do). Media's strips hold 5.8 and 7.7
# times that; the best line through the roofs on neither strip 3.3 times
# (50 roofs, 3 % of all, matched 0.9 m short of their strip's lean); 400
# or 1,600 roofs with random leans 1.2 to 1.8 times
FIT_OVER_CHANCE = 4.0
# 1 / flying height above the ground, per km: 1,000 m to 5,000 m
FIT_SLOPE_RANGE_PER_KM = (0.2, 1.0)
# Telling the strips apart roof by roof (strip_evidence): a roof is an
# anchor of the strip at whose lean its outline scores this many times the
# other strips' best, and at least ANCHOR_MIN_SCORE times the median of its
# search. Measured on Media 200 m or more from the seam, where the strip is
# known: a margin of 1.3 decides 78 % of roofs and is wrong for 0.7 % of
# them; 1.15 decides 90 % and is wrong for 1.5 %; under 1.1 it is wrong for
# a third
ANCHOR_MARGIN = 1.3
ANCHOR_MIN_SCORE = 1.15
EVIDENCE_WINDOW = 0.04  # the score at a strip's lean is the best within this of its line
ANCHOR_CHECK_NEIGHBOURS = 5
# A roof whose outline prefers a strip by less than ANCHOR_MARGIN can still
# settle its own strip (fit_lean's own_margin; it gets no vote on the roofs
# around it). On Media's 2,311 measured roofs, 200 m or more from the seam,
# where the strip is known: a margin of 1.1 to 1.2 is wrong for 1 roof of
# 56, 1.2 to 1.3 for 4 of 68, 1.0 to 1.1 for 10 of 32. Within reach of the
# seam the neighbours' vote is worth less than that: of the roofs there
# whose outline prefers the other strip by 1.1 or more, all three are on
# the strip their outline says, by eye (748, 176 and 98 m2; the largest was
# moved 10 m the wrong way). Away from the seam the same weak preference
# is a false match (three of three looked at), so it counts only where a
# clear anchor of that strip is among the roof's ANCHOR_CHECK_NEIGHBOURS
# nearest: the rule that drops an anchor alone among the other strip's
OWN_MARGIN = 1.1
# Roofs smaller than MEASURE_MIN_PIECE_M2 are not measured for the fit, but
# their outline can still be asked which of two known strips shows them
# (fit_lean's own_rows, correct_photo's own_min_piece_m2: off unless asked
# for). It answers less well than a larger roof's. On Media, 200 m or more
# from the seam and where both strips' leans lie inside the search (a piece
# elsewhere cannot be turned the wrong way at all, and must not be counted
# as right): of the 42 measured pieces of 40 to 60 m2, 3 would be turned
# to the wrong strip if a seam ran by: 7 % (9 % of the 35 that prefer a
# strip by OWN_MARGIN), against 5 of 830 roofs of 60 m2 and more, 0.6 %.
# The three prefer the wrong strip 1.45, 1.47 and 1.66 times: no margin
# keeps them out. Smaller is worse: 2 of 17 pieces of 30 to 40 m2 and 6 of
# 12 pieces of 20 to 30 m2, so never lower this. Beside Media's seam the
# option turns three pieces of 53 and 54 m2 (two row houses that were moved
# 7 m the wrong way, right by eye, and a shed under branches that cannot
# be told), where 0.43 wrong turns are to be expected: look at what it
# turned after a build that uses it
OWN_MIN_PIECE_M2 = 40.0
# A strip's wander off its line (fit_lean): a knot every WANDER_STEP_M of
# northing, from the roofs within WANDER_REACH_M of it, if there are
# WANDER_MIN_ROWS of them. One roof's lean scatters 0.06 about the model,
# so 20 roofs give a knot to 0.017
WANDER_STEP_M = 100.0
WANDER_REACH_M = 150.0
WANDER_MIN_ROWS = 20
# How many of the nearest anchors vote on a place's strip. Leaving one
# anchor out and asking the others gets 1 in 20 wrong within 100 m of
# Media's seam whether one, three or five vote; three cannot be turned by a
# single false anchor
STRIP_NEIGHBOURS = 3


class LeanModel:
    """Where the photo shows a point h meters above the ground: at
    (e + h * ke, n + h * kn), with (ke, kn) from the flight strip that
    photographed the place.

    strips    a list of {"a", "b", "kn", "wander", ...}: in strip i the
              lean is ke = a + b * e / 1000 + wander(n) (e, n = local
              easting and northing in meters; b is 1,000 over the flying
              height, -a / b * 1000 the easting of the strip's center
              line) and kn is constant. "wander", optional, is a list of
              [n, d] knots, linear in between and flat beyond the ends:
              how far the aircraft was off its line when it passed
              northing n, as a lean. Sorted west to east by center line.
    anchors   an (m, 3) array of e, n, strip index: the measured roofs that
              say which strip photographed where. A place belongs to the
              strip that most of its `neighbours` nearest anchors belong
              to; the seam between strips is wherever that vote changes.
              With no anchors every place is in strip 0.
    own       an (m, 3) array like anchors: measured roofs that settle
              their own strip but have no vote on the places around them
              (fit_lean's own_margin). strip_at does not see them;
              strip_raster gives the roof that holds one its strip.
              Empty unless asked for.

    Build one with fit_lean, or from a dict (from_dict) kept in a config or
    a cache; to_dict gives that dict."""

    def __init__(self, strips, anchors=None, neighbours: int = STRIP_NEIGHBOURS, own=None):
        self.strips = [dict(s) for s in strips]
        if not self.strips:
            raise ValueError("a LeanModel needs at least one strip")
        for s in self.strips:
            if "a" not in s or "b" not in s:
                raise ValueError(f"a strip needs 'a' and 'b' (ke = a + b * e / 1000), got {s!r}")
            s.setdefault("kn", 0.0)
        a = np.zeros((0, 3)) if anchors is None else np.asarray(anchors, float).reshape(-1, 3)
        if len(a) and (a[:, 2].min() < 0 or a[:, 2].max() >= len(self.strips)):
            raise ValueError("an anchor names a strip the model does not have")
        self.anchors = a
        o = np.zeros((0, 3)) if own is None else np.asarray(own, float).reshape(-1, 3)
        if len(o) and (o[:, 2].min() < 0 or o[:, 2].max() >= len(self.strips)):
            raise ValueError("a roof with a strip of its own names a strip the model does not have")
        self.own = o
        self.neighbours = int(neighbours)
        self._a = np.array([s["a"] for s in self.strips], float)
        self._b = np.array([s["b"] for s in self.strips], float)
        self._kn = np.array([s["kn"] for s in self.strips], float)
        self._wander = []
        for s in self.strips:
            knots = np.asarray(s.get("wander") or [], float).reshape(-1, 2)
            if len(knots) and np.any(np.diff(knots[:, 0]) <= 0):
                raise ValueError("a strip's wander knots must be in ascending order of northing")
            self._wander.append(knots if len(knots) and np.any(knots[:, 1]) else None)
        self._seam = None

    def __repr__(self):
        lines = ", ".join(f"ke = {s['a']:+.3f} {s['b']:+.3f} e/km, kn = {s['kn']:+.3f}" for s in self.strips)
        own = f", {len(self.own)} roofs with a strip of their own" if len(self.own) else ""
        return f"LeanModel({len(self.strips)} strips: {lines}; {len(self.anchors)} anchors{own})"

    def to_dict(self) -> dict:
        """The model as JSON-able data: {"strips", "anchors", "neighbours"},
        and "own" when the model has roofs with a strip of their own."""
        out = {"strips": [dict(s) for s in self.strips], "neighbours": self.neighbours,
               "anchors": [[round(float(e), 1), round(float(n), 1), int(s)] for e, n, s in self.anchors]}
        if len(self.own):
            out["own"] = [[round(float(e), 1), round(float(n), 1), int(s)] for e, n, s in self.own]
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "LeanModel":
        return cls(data["strips"], data.get("anchors"), data.get("neighbours", STRIP_NEIGHBOURS), data.get("own"))

    def strip_at(self, e, n) -> np.ndarray:
        """The index of the strip that photographed each point: the vote of
        the `neighbours` nearest anchors (the nearest one breaks a tie).
        Arrays of one shape in, an intp array of that shape out."""
        e, n = np.asarray(e, float), np.asarray(n, float)
        out = np.zeros(e.shape, np.intp)
        if len(self.strips) == 1 or not len(self.anchors):
            return out
        qe, qn = e.ravel(), n.ravel()
        ae, an, lab = self.anchors[:, 0], self.anchors[:, 1], self.anchors[:, 2].astype(np.intp)
        k = min(self.neighbours, len(ae))
        flat = out.ravel()
        step = max(1, 4_000_000 // len(ae))
        for i in range(0, len(qe), step):
            d2 = (qe[i:i + step, None] - ae[None, :]) ** 2 + (qn[i:i + step, None] - an[None, :]) ** 2
            near = np.argpartition(d2, k - 1, axis=1)[:, :k] if k < len(ae) else np.tile(np.arange(k), (len(d2), 1))
            votes = np.zeros((len(d2), len(self.strips)))
            for s in range(len(self.strips)):
                votes[:, s] = (lab[near] == s).sum(axis=1)
            votes[np.arange(len(d2)), lab[np.argmin(d2, axis=1)]] += 0.5
            flat[i:i + step] = np.argmax(votes, axis=1)
        return out

    def lean(self, e, n, strip=None):
        """(ke, kn) at the points (e, n), in meters per meter of height,
        for the given strip index (an int, or an array like e), or for the
        strip that strip_at(e, n) finds when `strip` is None. Arrays of one
        shape in, two float arrays of that shape out."""
        e, n = np.broadcast_arrays(np.asarray(e, float), np.asarray(n, float))
        shape = e.shape
        e, n = e.ravel(), n.ravel()
        strip = self.strip_at(e, n) if strip is None else np.broadcast_to(np.asarray(strip, np.intp), shape).ravel()
        ke = self._a[strip] + self._b[strip] * e / 1000.0
        for i, knots in enumerate(self._wander):
            if knots is not None:
                here = strip == i
                if here.any():
                    ke[here] += np.interp(n[here], knots[:, 0], knots[:, 1])
        return ke.reshape(shape), self._kn[strip].astype(float).reshape(shape)

    def _seam_points(self, cell_m: float = 10.0):
        """Points on the seams between strips: midpoints of neighbouring
        cells of a coarse lattice whose strips differ."""
        if self._seam is None:
            pts = np.zeros((0, 2))
            if len(self.strips) > 1 and len(self.anchors):
                e0, n0 = self.anchors[:, :2].min(axis=0) - 300.0
                e1, n1 = self.anchors[:, :2].max(axis=0) + 300.0
                ee = np.arange(e0, e1 + cell_m, cell_m)
                nn = np.arange(n0, n1 + cell_m, cell_m)
                ge, gn = np.meshgrid(ee, nn)
                lab = self.strip_at(ge, gn)
                dx = lab[:, 1:] != lab[:, :-1]
                dy = lab[1:, :] != lab[:-1, :]
                pts = np.concatenate([np.column_stack([ge[:, :-1][dx] + cell_m / 2, gn[:, :-1][dx]]),
                                      np.column_stack([ge[:-1, :][dy], gn[:-1, :][dy] + cell_m / 2])])
            self._seam = pts
        return self._seam

    def seam_distance(self, e, n) -> np.ndarray:
        """Distance in meters from each point to the nearest seam between
        two strips, to about 10 m; infinite for a one-strip model."""
        e, n = np.asarray(e, float), np.asarray(n, float)
        pts = self._seam_points()
        out = np.full(e.shape, np.inf)
        if not len(pts):
            return out
        flat, qe, qn = out.ravel(), e.ravel(), n.ravel()
        step = max(1, 4_000_000 // len(pts))
        for i in range(0, len(qe), step):
            d2 = (qe[i:i + step, None] - pts[None, :, 0]) ** 2 + (qn[i:i + step, None] - pts[None, :, 1]) ** 2
            flat[i:i + step] = np.sqrt(d2.min(axis=1))
        return out


def believed(rows, *, min_contrast: float = FIT_MIN_CONTRAST, max_kn: float = FIT_MAX_KN) -> list[dict]:
    """The rows of measure_roofs that count as a clear match: the peak is
    not at the limit of the search, stands `min_contrast` over the median,
    and the north-south lean is within `max_kn`."""
    return [r for r in rows if not r["on_edge"] and r["contrast"] >= min_contrast and abs(r["kn"]) <= max_kn]


def _weighted_median(values, weights) -> float:
    order = np.argsort(values, kind="stable")
    v, w = np.asarray(values, float)[order], np.asarray(weights, float)[order]
    c = np.cumsum(w)
    return float(v[min(int(np.searchsorted(c, c[-1] / 2.0)), len(v) - 1)])


def _line_fit(e, ke, w):
    a = np.column_stack([np.ones(len(e)), e / 1000.0])
    c, *_ = np.linalg.lstsq(a * w[:, None], ke * w, rcond=None)
    return float(c[0]), float(c[1])


def _find_lines(e, ke, w, tol, min_rows, min_share, slope_range, max_strips):
    """Lines ke = a + b * e / 1000 that many points lie on, most populous
    first: for every slope b, the intercepts ke - b * e / 1000 are counted
    in windows; the best (a, b) is taken, its points removed, and again.
    A line must hold `min_rows` points, `min_share` of all points, and
    FIT_OVER_CHANCE times what a window would hold if the points left lay
    anywhere in the range of leans searched."""
    left = np.ones(len(e), bool)
    lines = []
    slopes = np.arange(slope_range[0], slope_range[1] + 1e-9, 0.01)
    bins = np.arange(-4.0, 4.0 + 1e-9, 0.01)
    half = max(1, int(round(tol / 2 / 0.01)))  # count within half the tolerance: the core of a line
    kernel = np.ones(2 * half + 1)
    need = max(min_rows, min_share * len(e))
    span = max(float(ke.max() - ke.min()), 2 * MEASURE_KE_MAX)  # false matches fall anywhere in the search
    while len(lines) < max_strips and left.sum() >= need:
        best = (0.0, 0.0, 0.0)
        for b in slopes:
            c = ke[left] - b * e[left] / 1000.0
            hist, _ = np.histogram(c, bins=bins, weights=w[left])
            score = np.convolve(hist, kernel, mode="same")
            i = int(np.argmax(score))
            if score[i] > best[0]:
                best = (float(score[i]), float(bins[i] + 0.005), float(b))
        peak, a, b = best
        if peak < FIT_OVER_CHANCE * w[left].sum() * len(kernel) * 0.01 / span:
            break  # no more than scattered points would give
        near = left & (np.abs(ke - (a + b * e / 1000.0)) < tol / 2)
        if near.sum() < need:
            break
        for _ in range(3):  # least squares on the line's core
            a, b = _line_fit(e[near], ke[near], w[near])
            near = left & (np.abs(ke - (a + b * e / 1000.0)) < tol / 2)
        if near.sum() < need:
            break
        lines.append((a, b))
        left &= np.abs(ke - (a + b * e / 1000.0)) >= tol
    return lines


def strip_evidence(rows, model: LeanModel, *, ke_max: float = MEASURE_KE_MAX, ke_step: float = MEASURE_KE_STEP,
                   window: float = EVIDENCE_WINDOW) -> np.ndarray:
    """How much edge each roof's outline finds at each strip's lean: an
    (rows, strips) array of scores over the median of the roof's search
    (1 = no more than anywhere). For row r and strip i it is the best of
    the row's "profile" within `window` of the model's lean for strip i at
    the roof. Where a strip's lean is outside the search (beyond `ke_max`:
    42 degrees off the vertical, further than any aerial camera looks) the
    strip cannot have photographed the roof and scores 0."""
    out = np.zeros((len(rows), len(model.strips)))
    if not len(rows):
        return out
    prof = np.array([r["profile"] for r in rows], float)
    e = np.array([r["e"] for r in rows], float)
    n = np.array([r["n"] for r in rows], float)
    half = int(round(window / ke_step))
    idx = np.arange(len(rows))
    for s in range(len(model.strips)):
        k, _ = model.lean(e, n, s)
        i = np.rint((k + ke_max) / ke_step).astype(np.intp)
        for d in range(-half, half + 1):
            out[:, s] = np.maximum(out[:, s], prof[idx, np.clip(i + d, 0, prof.shape[1] - 1)])
        out[np.abs(k) > ke_max - window, s] = 0.0
    return out


def plan_evidence(rgb: np.ndarray, grid: MosaicGrid, surface: np.ndarray, origin, plans, model: LeanModel, *,
                  res: float = RES_M, min_height_m: float = MEASURE_MIN_HEIGHT_M) -> list:
    """How much the photo speaks for a roof under each building's plan: a
    score for making a list of buildings to look at (newer than the photo,
    or flagged so wrongly). Evidence, not proof: no rule should rest on it.

    A building built after the photo stands on what the photo shows as a
    lot, a lawn or a wood. true_ortho would move that ground's picture
    like a roof's, and the scene would wear it as a roof. The photo itself
    has something to say about which plans these are: the outline of a
    roof it shows finds the roof's edge where the strip's lean puts it
    (measure_roofs); the outline of a plan with nothing under it mostly
    finds no more edge there than anywhere.

    rgb, grid   the photo as fetched (not corrected) and its grid
    surface     heights above the ground on the LiDAR lattice at `origin`,
                with a height in every plan to be judged (plan_surface
                with no plan skipped)
    plans       one polygon per building (shapely, local meters)
    model       the LeanModel of the photo (fit_lean)

    Returns one entry per plan, None for a plan that cannot be measured
    (no height in the surface, an outline lower than `min_height_m` or
    shorter than MEASURE_MIN_POINTS cells, or off the photo), else
    {"score", "strip", "scores", "h_outline", "points", "area_m2"}:
    "scores" is the edge under the plan's outline at each strip's lean
    over the median of the search (strip_evidence: 1 = no more than
    anywhere), "strip" the strip the plan lies in (model.strip_at) and
    "score" the score at that strip's lean.

    How to read "score", from Media: 2,648 footprint buildings the roofs
    module takes to stand since before the photo, against 964 plans moved
    37 m east and 23 m north onto streets, yards and woods, where the
    photo shows no roof under them (3,422 plans moved by four other
    vectors onto ground with no roof within 4 m give the same: 2.5 % at
    1.5 or more, 0.6 % at 1.8 or more):

        score     roofs     no roof
        >= 1.8    36 %      0.5 %
        >= 1.5    65 %      3.1 %
        >= 1.3    84 %      10.7 %
        <  1.05   2.4 %     36.6 %

    Those are shares of many plans. For one building the score is
    evidence and no more, either way. A high score says that an edge lies
    where a roof's edge would: usually a roof's, but the edge of a slab, a
    kerb or the neighbour's roof scores alike. Of the 29 LiDAR-only
    buildings flagged as new on Media that score 1.5 or more (plans with
    no roof would give 4), a roof shows under about 18, 9 cannot be told
    by eye, and 2 show none: one stands on a bare concrete pad and one on
    dark woods floor, both at 1.58. A low score says as little: of the
    four buildings the review found to be newer than the photo one scores
    0.93 and the other three 1.14, 1.21 and 1.51, because the woods floor
    they stand on is full of edges, and a dark roof on dark ground scores
    low too. Use the scores to order a list of places to look at (with a
    second sign where there is one: the plan's picture is vegetation or
    bare earth); do not flag or un-flag a building by its score."""
    from rasterio.features import rasterize

    plans = list(plans)
    out = [None] * len(plans)
    shapes = [(g, i + 1) for i, g in enumerate(plans) if not g.is_empty]
    if not shapes:
        return out
    h = _clean_height(surface)
    labels = rasterize(shapes, out_shape=h.shape, transform=_transform(origin, res), fill=0, dtype="int32")
    labels[h <= 0] = 0
    rr, cc = np.nonzero(labels)
    if not len(rr):
        return out
    lab = labels[rr, cc]
    count = np.bincount(lab, minlength=len(plans) + 1)
    r0 = np.full(len(plans) + 1, h.shape[0], np.intp)
    r1 = np.zeros(len(plans) + 1, np.intp)
    c0 = np.full(len(plans) + 1, h.shape[1], np.intp)
    c1 = np.zeros(len(plans) + 1, np.intp)
    np.minimum.at(r0, lab, rr)
    np.maximum.at(r1, lab, rr + 1)
    np.minimum.at(c0, lab, cc)
    np.maximum.at(c1, lab, cc + 1)
    sum_r = np.bincount(lab, weights=rr, minlength=len(plans) + 1)
    sum_c = np.bincount(lab, weights=cc, minlength=len(plans) + 1)
    pieces = []
    for i in np.flatnonzero(count):
        window = (int(r0[i]), int(r1[i]), int(c0[i]), int(c1[i]))
        inside = labels[window[0]:window[1], window[2]:window[3]] == i
        pieces.append({"id": int(i), "area_m2": float(count[i] * res * res),
                       "e": float(origin[0] + (sum_c[i] / count[i] + 0.5) * res),
                       "n": float(origin[1] - (sum_r[i] / count[i] + 0.5) * res), "window": window,
                       "h_median": float(np.median(h[window[0]:window[1], window[2]:window[3]][inside]))})
    rows = measure_roofs(rgb, grid, h, origin, res=res, min_height_m=min_height_m, pieces=(labels, pieces))
    scores = strip_evidence(rows, model)
    for row, found in zip(rows, scores):
        strip = int(model.strip_at(np.array([row["e"]]), np.array([row["n"]]))[0])
        out[row["id"] - 1] = {"score": round(float(found[strip]), 3), "strip": strip,
                              "scores": [round(float(v), 3) for v in found], "h_outline": round(row["h_outline"], 2),
                              "points": row["points"], "area_m2": round(row["area_m2"], 1)}
    return out


def _wander(n, resid, w, tol, step_m=WANDER_STEP_M, reach_m=WANDER_REACH_M, min_rows=WANDER_MIN_ROWS):
    """A strip's wander: [[n, d], ...] knots every `step_m` of northing,
    each the weighted median of the lean residuals of the roofs within
    `reach_m` north or south of it; a knot with fewer than `min_rows` roofs
    takes the nearest knot that has them. None when no knot has enough."""
    use = np.abs(resid) < tol
    if use.sum() < min_rows:
        return None
    lo, hi = math.floor(n[use].min() / step_m) * step_m, math.ceil(n[use].max() / step_m) * step_m
    knots = np.arange(lo, hi + step_m / 2, step_m)
    values = np.full(len(knots), np.nan)
    for i, k in enumerate(knots):
        near = use & (np.abs(n - k) <= reach_m)
        if near.sum() >= min_rows:
            values[i] = _weighted_median(resid[near], w[near])
    good = np.flatnonzero(np.isfinite(values))
    if not len(good):
        return None
    values = values[good[np.argmin(np.abs(np.arange(len(knots))[:, None] - good[None, :]), axis=1)]]
    return [[float(k), round(float(v), 4)] for k, v in zip(knots, values)]


def fit_lean(rows, *, prior=None, wander: bool = True, min_contrast: float = FIT_MIN_CONTRAST,
             max_kn: float = FIT_MAX_KN, tol: float = FIT_TOL, min_strip_rows: int = FIT_MIN_STRIP_ROWS,
             min_strip_share: float = FIT_MIN_STRIP_SHARE, slope_range_per_km=FIT_SLOPE_RANGE_PER_KM,
             max_strips: int = 4, anchor_margin: float = ANCHOR_MARGIN, anchor_min_score: float = ANCHOR_MIN_SCORE,
             neighbours: int = STRIP_NEIGHBOURS, own_margin: float | None = None, own_rows=None) -> LeanModel:
    """The lean model that the measured roofs describe: one line
    ke = a + b * e / 1000 per flight strip, how each strip wanders off its
    line, each strip's constant north-south lean, and which strip
    photographed where.

    rows are measure_roofs' results.

    The lines. Only clear matches count (believed). The strips are found
    in the data (no constants of any photo are built in): the lines most
    roofs lie on, with a slope in `slope_range_per_km` and at least
    `min_strip_rows` roofs and `min_strip_share` of all believed roofs
    each. `prior`, a list of (a, b) pairs, names the lines to start from
    instead. Each line is then refitted by least squares on the roofs
    within `tol` of it, weighted by outline height (a higher roof moves
    further, so its lean is measured better).

    The wander. An aircraft does not hold its line to the meter, and every
    50 m it is off shifts the lean of everything it photographs there by
    0.026. With `wander`, each strip gets a correction by northing (the
    strips are flown north-south): the median residual of its roofs within
    WANDER_REACH_M of a knot every WANDER_STEP_M. On Media it runs from
    -0.035 to +0.03 in the west strip (the same in the strip's western
    and eastern halves) and from -0.02 to +0.035 in the east strip: up to
    0.25 m on a house. It tightens the roofs' scatter about the model
    from 0.060 to 0.055 and from 0.057 to 0.051.

    Which strip where. With the lines known, every measured roof is asked
    one question: at which strip's lean does its outline find more edge
    (strip_evidence)? A roof whose best strip scores `anchor_margin` times
    the next, and at least `anchor_min_score`, becomes an anchor of that
    strip. On Media that decides four roofs in five and is wrong for 1 in
    140 (judged where the strip is known, 200 m or more from the seam);
    waiting for a clear peak of the whole search would decide only three
    in five. An anchor none of whose `ANCHOR_CHECK_NEIGHBOURS` nearest
    anchors agree with it is dropped. The model then gives every place the
    strip of its `neighbours` nearest anchors, so the seam follows the
    buildings.

    Roofs beside the seam. The seam of a mosaic zigzags between buildings
    30 to 40 m apart, finer than a vote of the nearest anchors can follow,
    and a roof on the far side of a crook is moved twice its lean the
    wrong way. With `own_margin` (OWN_MARGIN; None, the default, leaves it
    out) a measured roof that is no anchor but whose best strip scores
    `own_margin` times the next, and at least `anchor_min_score`, settles
    its own strip where that strip is in play: where at least one of its
    `ANCHOR_CHECK_NEIGHBOURS` nearest anchors is of it. Such a roof goes
    into the model's `own` list: strip_raster gives its roof that strip,
    and it has no vote on anything else, so the ground and the roofs
    without evidence keep the anchors' vote. Far from the other strip the
    same weak preference is a false match and is ignored. `own_rows` are
    more measured roofs that may settle their own strip by this rule and
    do nothing else, however clear they are: pieces smaller than the ones
    the lines are fitted on (measure_roofs with a smaller min_piece_m2).
    Their outline is short and says less: where it could be checked on
    Media, 1 piece in 14 of 40 to 60 m2 prefers the wrong strip, against
    1 roof in 170 of 60 m2 and more (see OWN_MIN_PIECE_M2). They are
    ignored without `own_margin`.

    Each strip of the result also carries "rows" (believed roofs on its
    line), "anchors", "scatter" (the spread of the lean about the model,
    1.4826 * MAD), "center_e" and "flying_height_m", and with `own_margin`
    "own" (roofs with a strip of their own). Raises ValueError when no
    strip can be found."""
    good = believed(rows, min_contrast=min_contrast, max_kn=max_kn)
    if len(good) < min_strip_rows:
        raise ValueError(f"only {len(good)} roofs were matched clearly: too few to fit the lean "
                         f"({min_strip_rows} needed)")
    e = np.array([r["e"] for r in good], float)
    n = np.array([r["n"] for r in good], float)
    ke = np.array([r["ke"] for r in good], float)
    kn = np.array([r["kn"] for r in good], float)
    w = np.minimum(np.array([r["h_outline"] for r in good], float), 12.0)
    lines = [tuple(map(float, p)) for p in prior] if prior else \
        _find_lines(e, ke, w, tol, min_strip_rows, min_strip_share, slope_range_per_km, max_strips)
    if not lines:
        raise ValueError("no flight strip found: the measured leans lie on no line ke = a + b * e")
    bend = [np.zeros(len(e)) for _ in lines]  # each strip's wander at every roof's northing
    knots = [None] * len(lines)
    for round_ in range(8):
        res = np.stack([ke - (a + b * e / 1000.0) - bend[s] for s, (a, b) in enumerate(lines)])
        lab = np.argmin(np.abs(res), axis=0)
        own = res[lab, np.arange(len(e))]
        for s, (a, b) in enumerate(lines):
            sel = (lab == s) & (np.abs(own) < tol)
            if sel.sum() >= 3:
                lines[s] = _line_fit(e[sel], ke[sel] - bend[s][sel], w[sel])
            if wander and round_ >= 2:  # once the lines have settled
                a, b = lines[s]
                mine = lab == s
                knots[s] = _wander(n[mine], (ke - (a + b * e / 1000.0))[mine], w[mine], tol)
                bend[s] = np.interp(n, *np.array(knots[s]).T) if knots[s] else np.zeros(len(e))
    order = sorted(range(len(lines)), key=lambda s: -lines[s][0] / lines[s][1] if lines[s][1] else 0.0)
    lines, bend, knots = [lines[s] for s in order], [bend[s] for s in order], [knots[s] for s in order]
    res = np.stack([ke - (a + b * e / 1000.0) - bend[s] for s, (a, b) in enumerate(lines)])
    lab = np.argmin(np.abs(res), axis=0)
    own = res[lab, np.arange(len(e))]
    on_line = np.abs(own) < tol
    strips = []
    for s, (a, b) in enumerate(lines):
        sel = on_line & (lab == s)
        r = own[sel]
        strip = {"a": round(a, 5), "b": round(b, 5),
                 "kn": round(_weighted_median(kn[sel], w[sel]), 4) if sel.any() else 0.0,
                 "rows": int(sel.sum()), "anchors": 0,
                 "scatter": round(float(1.4826 * np.median(np.abs(r - np.median(r)))), 4) if sel.any() else None,
                 "center_e": round(-a / b * 1000.0, 1) if b else None,
                 "flying_height_m": round(1000.0 / b, 0) if b else None}
        if knots[s]:
            strip["wander"] = knots[s]
        strips.append(strip)
    if len(lines) == 1:
        return LeanModel(strips, None, neighbours)

    # anchors: every measured roof that tells the strips apart
    ev = strip_evidence(rows, LeanModel(strips))
    best = np.argmax(ev, axis=1)
    top = ev[np.arange(len(rows)), best]
    ev[np.arange(len(rows)), best] = -1.0
    second = ev.max(axis=1)
    keep = (top >= anchor_min_score) & (top >= anchor_margin * np.maximum(second, 1e-6))
    # to the decimeter, as to_dict writes them: the model read back from its dictionary then is this model, and
    # gives every place the same strip (a vote can turn on 4 cm at a cell beside the seam)
    re = np.array([round(float(r["e"]), 1) for r in rows], float)
    rn = np.array([round(float(r["n"]), 1) for r in rows], float)
    ae, an, al = re[keep], rn[keep], best[keep]
    k = ANCHOR_CHECK_NEIGHBOURS
    if len(ae) > k:  # an anchor alone among the other strip's is a false match
        d2 = (ae[:, None] - ae[None, :]) ** 2 + (an[:, None] - an[None, :]) ** 2
        np.fill_diagonal(d2, np.inf)
        near = np.argpartition(d2, k - 1, axis=1)[:, :k]
        alone = (al[near] == al[:, None]).sum(axis=1) == 0
        ae, an, al = ae[~alone], an[~alone], al[~alone]
    for s, strip in enumerate(strips):
        strip["anchors"] = int((al == s).sum())
    own = None
    if own_margin is not None:
        # a weaker preference settles the roof itself, where an anchor of that strip is near (see OWN_MARGIN)
        weak = np.flatnonzero(~keep & (top >= anchor_min_score) & (top >= own_margin * np.maximum(second, 1e-6)))
        if len(weak) and len(ae):
            d2 = (re[weak, None] - ae[None, :]) ** 2 + (rn[weak, None] - an[None, :]) ** 2
            near = np.argpartition(d2, k - 1, axis=1)[:, :k] if len(ae) > k else np.tile(np.arange(len(ae)),
                                                                                         (len(weak), 1))
            weak = weak[(al[near] == best[weak][:, None]).any(axis=1)]
        else:
            weak = weak[:0]
        own = np.column_stack([re[weak], rn[weak], best[weak]])
        if own_rows and len(ae):  # smaller roofs: the same rule, whatever their margin; never an anchor
            ev = strip_evidence(own_rows, LeanModel(strips))
            sb = np.argmax(ev, axis=1)
            st = ev[np.arange(len(own_rows)), sb]
            ev[np.arange(len(own_rows)), sb] = -1.0
            se = np.array([round(float(r["e"]), 1) for r in own_rows], float)
            sn = np.array([round(float(r["n"]), 1) for r in own_rows], float)
            some = np.flatnonzero((st >= anchor_min_score) & (st >= own_margin * np.maximum(ev.max(axis=1), 1e-6)))
            d2 = (se[some, None] - ae[None, :]) ** 2 + (sn[some, None] - an[None, :]) ** 2
            near = np.argpartition(d2, k - 1, axis=1)[:, :k] if len(ae) > k else np.tile(np.arange(len(ae)),
                                                                                         (len(some), 1))
            some = some[(al[near] == sb[some][:, None]).any(axis=1)]
            own = np.concatenate([own, np.column_stack([se[some], sn[some], sb[some]])])
        for s, strip in enumerate(strips):
            strip["own"] = int((own[:, 2] == s).sum())
    return LeanModel(strips, np.column_stack([ae, an, al]), neighbours, own)


def strip_raster(model: LeanModel, height: np.ndarray, origin, *, res: float = RES_M,
                 coarse_m: float = 8.0) -> np.ndarray:
    """The strip index of every cell of the LiDAR lattice, uint8: the
    model's strip_at on a lattice of `coarse_m` cells, then made whole per
    roof: every connected piece of roof (height > 0) gets one strip, so
    that no seam cuts a roof in two (two halves of one roof moved opposite
    ways). A piece that holds an anchor of the model gets that anchor's
    strip (the most common one if it holds several); else, if it holds a
    roof with a strip of its own (the model's `own`), that strip; any
    other piece the strip most of its cells are in. true_ortho computes it
    when it is not handed one; build it once to reuse it.

    The ground's cells keep the vote, so the raster also says which strip
    photographed the ground: the one strip map for the steps after
    true_ortho (which sun casts the shadows, which strip's exposure)."""
    h = _clean_height(height)
    rows, cols = h.shape
    out = np.zeros((rows, cols), np.uint8)
    if len(model.strips) == 1 or not len(model.anchors):
        return out
    f = max(1, int(round(coarse_m / res)))
    ce = origin[0] + (np.arange(-(-cols // f)) + 0.5) * f * res
    cn = origin[1] - (np.arange(-(-rows // f)) + 0.5) * f * res
    coarse = model.strip_at(*np.meshgrid(ce, cn)).astype(np.uint8)
    out = np.repeat(np.repeat(coarse, f, axis=0), f, axis=1)[:rows, :cols].copy()
    mask = h > 0
    piece, count = _label(mask)
    if not count:
        return out
    s = len(model.strips)
    counts = np.bincount(piece[mask].astype(np.int64) * s + out[mask], minlength=(count + 1) * s).reshape(-1, s)
    # a roof that is itself an anchor keeps its own strip, whatever its neighbours say; a roof with only a strip
    # of its own likewise, but one anchor in the piece outweighs any number of those
    for points, weight in ((model.anchors, h.size * (len(model.own) + 1)), (model.own, h.size)):
        ac = np.floor((points[:, 0] - origin[0]) / res).astype(np.intp)
        ar = np.floor((origin[1] - points[:, 1]) / res).astype(np.intp)
        ok = (ac >= 0) & (ac < cols) & (ar >= 0) & (ar < rows)
        own = piece[ar[ok], ac[ok]]
        hit = own > 0
        np.add.at(counts, (own[hit], points[ok, 2].astype(np.intp)[hit]), weight)
    major = counts.argmax(axis=1).astype(np.uint8)
    out[mask] = major[piece[mask]]
    return out


def roof_displacement(rows, model: LeanModel | None = None, *, residual: bool = False, ids=None,
                      strips: np.ndarray | None = None, origin=None, res: float = RES_M,
                      seam_m: float = 100.0) -> dict:
    """How far the photo shows roofs from where they stand: the measure of
    this module, before and after.

    rows are measure_roofs' results for a photo (raw or corrected). A
    roof's displacement is the lean found for it times the height of its
    outline, in meters. Only clear matches count (believed), or exactly
    the roofs whose "id" is in `ids`: pass the ids believed on the raw
    photo to judge the same roofs on the corrected one.

    With `residual` the model's lean is subtracted first: what the model
    leaves of a raw photo's displacement. Judge a model fitted on half the
    roofs on the other half this way; it involves no corrected photo, so no
    edge of true_ortho's making can flatter it.

    Returns {"all": stats} and, given a model, "strip_<i>" for each strip
    and, with two strips or more, "within_seam" and "beyond_seam" (roofs
    within `seam_m` of a seam, and the rest). stats is {"n", "median_m",
    "p75_m", "p90_m", "share_within_0p5_m", "share_within_1_m"}. A roof's
    strip is read from `strips` (strip_raster, with `origin`) if given,
    which is the strip true_ortho used for it, else from model.strip_at."""
    if residual and model is None:
        raise ValueError("residual=True needs the model whose lean is to be subtracted")
    if ids is None:
        chosen = believed(rows)
    else:
        wanted = set(ids)
        chosen = [r for r in rows if r["id"] in wanted]
    e = np.array([r["e"] for r in chosen], float)
    n = np.array([r["n"] for r in chosen], float)
    ke = np.array([r["ke"] for r in chosen], float)
    kn = np.array([r["kn"] for r in chosen], float)
    h = np.array([r["h_outline"] for r in chosen], float)
    strip = None
    if model is not None:
        if strips is not None and origin is not None:
            rr = np.clip(np.floor((origin[1] - n) / res).astype(np.intp), 0, strips.shape[0] - 1)
            cc = np.clip(np.floor((e - origin[0]) / res).astype(np.intp), 0, strips.shape[1] - 1)
            strip = strips[rr, cc].astype(np.intp)
        else:
            strip = model.strip_at(e, n)
        if residual:
            mke, mkn = model.lean(e, n, strip)
            ke, kn = ke - mke, kn - mkn
    d = np.hypot(ke, kn) * h

    def stats(sel):
        v = d[sel]
        if not len(v):
            return {"n": 0}
        return {"n": int(len(v)), "median_m": round(float(np.median(v)), 3),
                "p75_m": round(float(np.percentile(v, 75)), 3), "p90_m": round(float(np.percentile(v, 90)), 3),
                "share_within_0p5_m": round(float(np.mean(v <= 0.5)), 3),
                "share_within_1_m": round(float(np.mean(v <= 1.0)), 3)}

    out = {"all": stats(np.ones(len(d), bool))}
    if model is not None:
        for i in range(len(model.strips)):
            out[f"strip_{i}"] = stats(strip == i)
        if len(model.strips) > 1:
            near = model.seam_distance(e, n) <= seam_m
            out["within_seam"] = stats(near)
            out["beyond_seam"] = stats(~near)
    return out


# ---------------------------------------------------------------- the corrected photo


# The largest move of a roof's picture that is corrected, meters. Media's
# largest is 11.3 m (a 30 m water tank 310 m east of its strip's center
# line); a move beyond this is cut to it
TRUE_MAX_SHIFT_M = 24.0
# Heights above this are cut to it (the config's max_height_m for Media;
# its tallest roof is 39 m above the filled ground)
MAX_HEIGHT_M = 60.0
# The roof is taken one pixel (0.23 m) wider than its cells: a cell the
# roof's edge runs through has a ground return and is not roof, so the true
# edge lies a quarter of a cell outside the roof cells on average (see
# _outline_points)
TRUE_RIM_PX = 1
# The hidden ground is grown by this many pixels (0.7 m) before it is
# filled. The model leaves a median 0.36 m of a roof's picture out of
# place, and the photo's roof edges are a pixel or two soft: without the
# growth a bright sliver of roof stays beside the fill and tints it
TRUE_GROW_PX = 3
# ... and along the lean by this much per meter of the roof's height: one
# roof's lean scatters 0.06 about the model, which is 0.4 m on a house and
# 1.8 m on a 30 m water tank
TRUE_GROW_LEAN = 0.06
TRUE_BEYOND_M = 0.1  # the height a column counts for beyond its top: it hides ground, never a roof
# One roof hides another only across a step of at least this height (a
# pitched roof's own slope must not hide its far side)
TRUE_ROOF_STEP_M = 1.0
# Hidden roof is filled from visible roof within this height of it
TRUE_ROOF_MATCH_M = 1.5
# ... and it too is grown, by this many pixels along the lean
TRUE_ROOF_GROW_PX = 2
# Hidden roof that finds no roof of its own level along the lean (a porch
# no wider than its house's picture reaches) is roof nobody saw. It keeps
# what it fetched, the picture of what hides it, or with true_ortho's
# unseen_roof="flat" takes one colour: the median of the visible roof of
# its own piece of roof within this many pixels (11 m) that is of its
# level, or failing that of any level, if there are at least
# TRUE_FLAT_MIN_PX such pixels (a square meter)
TRUE_FLAT_REACH_PX = 48
TRUE_FLAT_MIN_PX = 20
# Hidden ground is filled from the visible ground around it by a pyramid of
# this many levels: cells of up to 2 ** 6 = 64 pixels, 15 m
TRUE_PYRAMID_LEVELS = 6
# Visible ground counts less the nearer it is to a roof or to hidden
# ground: the weights of the first, second, ... pixel out. Ground at a
# wall's foot often shows the wall, and ground beside a hidden strip the
# soft edge of the roof's picture
TRUE_SOURCE_RAMP = (0.1, 0.4, 0.7)
# What a level of the fill's pyramid counts for against the level below it
# (_pyramid_fill): a source d pixels away then weighs about 1 / d ** 3. With
# 1 / 4 (1 / d ** 2) the far ground outweighs the near (a strip between a
# lawn of 60 and pavement of 95 came out 68 to 86, not reaching either);
# with 1 / 16 one pixel of weight 0.1 right beside a strip still coloured
# the fill next to it by 43 %; with 1 / 8 by 5 to 16 %, on every edge, and
# the strip runs from 62 to 92
TRUE_LEVEL_FACTOR = 0.125
BLOCK_PX = 2048


def _source_weights(blocked: np.ndarray) -> np.ndarray:
    """What each pixel counts for as a source of fill colour, float32: 0
    where `blocked` (roofs, and what is to be filled), TRUE_SOURCE_RAMP on
    the first pixels out from there, 1 beyond."""
    blocked = np.asarray(blocked, bool)
    weight = (~blocked).astype(np.float32)
    ring = blocked
    for wgt in TRUE_SOURCE_RAMP:
        wider = _dilate(ring, 1)
        weight[wider & ~ring] = wgt
        ring = wider
    return weight


def _pyramid_sums(image: np.ndarray, weight: np.ndarray, x0: int, y0: int, levels: int):
    """([(colour sums, weight sums), ...] for levels 1 to `levels`, (px,
    py)): the weighted sums of the pixels of every 2 ** k square, the
    squares laid on the global pixel lattice ((x0, y0) is this array's
    corner on it), and the padding that was put before the array's first
    column and row to get there. float32."""
    h, w = weight.shape
    size = 1 << levels
    px, py = x0 % size, y0 % size  # pad so that level cells sit on global multiples of their size
    hh, ww = -(-(h + py) // size) * size, -(-(w + px) // size) * size
    wgt = np.zeros((hh, ww), np.float32)
    wgt[py:py + h, px:px + w] = weight
    total = np.zeros((hh, ww, 3), np.float32)
    total[py:py + h, px:px + w] = image * weight[..., None]
    sums = []
    for _ in range(levels):
        total = total.reshape(total.shape[0] // 2, 2, total.shape[1] // 2, 2, 3).sum(axis=(1, 3))
        wgt = wgt.reshape(wgt.shape[0] // 2, 2, wgt.shape[1] // 2, 2).sum(axis=(1, 3))
        sums.append((total, wgt))
    return sums, (px, py)


def _pyramid_at(sums, pad, ys: np.ndarray, xs: np.ndarray, first: int = 1):
    """(colour, weight) at the pixels (ys, xs) from the sums of
    _pyramid_sums, levels `first` and up: each level's sums interpolated at
    the pixel, times TRUE_LEVEL_FACTOR per level, added up. float64
    (points, 3) and (points,); the fill colour is colour / weight."""
    px, py = pad
    gy, gx = ys + py, xs + px
    num = np.zeros((len(ys), 3), np.float64)
    den = np.zeros(len(ys), np.float64)
    for k, (total, wgt) in enumerate(sums, start=1):
        if k < first:
            continue
        cell = 1 << k
        cy, cx = (gy + 0.5) / cell - 0.5, (gx + 0.5) / cell - 0.5
        r0, c0 = np.floor(cy).astype(np.intp), np.floor(cx).astype(np.intp)
        fy, fx = cy - r0, cx - c0
        factor = TRUE_LEVEL_FACTOR ** k
        for dy, wy in ((0, 1 - fy), (1, fy)):
            rr = np.clip(r0 + dy, 0, wgt.shape[0] - 1)
            for dx, wx in ((0, 1 - fx), (1, fx)):
                cc = np.clip(c0 + dx, 0, wgt.shape[1] - 1)
                part = factor * wy * wx
                num += total[rr, cc] * part[:, None]
                den += wgt[rr, cc] * part
    # a pixel with nothing in the squares around it at any level (the middle of a hidden patch more than a
    # top-level square across): the top level's squares one further out, all nine alike
    lost = np.flatnonzero(den <= 0)
    if len(lost):
        total, wgt = sums[-1]
        cell = 1 << len(sums)
        r0, c0 = gy[lost] // cell, gx[lost] // cell
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                rr, cc = r0 + dy, c0 + dx
                ok = (rr >= 0) & (rr < wgt.shape[0]) & (cc >= 0) & (cc < wgt.shape[1])
                num[lost[ok]] += total[rr[ok], cc[ok]]
                den[lost[ok]] += wgt[rr[ok], cc[ok]]
    return num, den


def _pyramid_fill(image: np.ndarray, weight: np.ndarray, ys: np.ndarray, xs: np.ndarray, x0: int, y0: int,
                  levels: int) -> np.ndarray:
    """Colours for the pixels (ys, xs) from the weighted pixels around them
    on all sides: one weighted mean over a pyramid. Level k holds the
    weighted sums (of colour, and of weight) of the pixels of every 2 ** k
    square; a pixel takes every level's sums, interpolated between the
    squares around it, and adds them up with the level counting
    TRUE_LEVEL_FACTOR ** k: the colour sum over the weight sum is its
    colour. A pixel of the photo d pixels away so weighs about its own
    weight over d ** 3: the nearest count most, and where the fine levels
    hold nothing the coarse ones are all there is. A pixel that has
    nothing around it even at the top level (`levels`) takes the weighted
    mean of the nine top-level squares around its own, which reaches a
    square and a half; beyond that there is no colour: NaN. float32
    (points, 3). `weight` is float32 (rows, cols), 0 for a pixel that must
    not be used.

    A small weight counts little wherever the pixel lies. (A pyramid of
    weighted means that is filled downward from its coarser levels does
    not do that: inside a cell that holds one weighted pixel the weight
    cancels out, and a bright sliver of weight 0.1 beside a hidden strip
    coloured the fill next to it in full on half of the edges.)

    The squares are laid on the global pixel lattice ((x0, y0) is this
    array's corner on it), so a pixel gets the same colour whichever
    window it is computed in, two top-level squares and more from the
    window's edge."""
    sums, pad = _pyramid_sums(image, weight, x0, y0, levels)
    num, den = _pyramid_at(sums, pad, ys, xs)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den[:, None] > 0, num / den[:, None], np.nan).astype(np.float32)


# --- the texture of made-up ground (_textured_fill; true_ortho's `texture`, fill_ground) ---
# The fill of _pyramid_fill is the colour of the ground around, smooth. Real
# ground is not smooth: by the review's count Media's fill had a standard
# deviation of 2.8 levels in 5 px blocks where painted lawn has 7.8, and a
# smooth patch beside every house is drawn as a slab. The texture of ground
# is what is finer than this pyramid level in it: 2 ** 3 = 8 px, 1.8 m
# (grass mottling, the grain of asphalt, cracks)
FILL_TEXTURE_LEVEL = 3
# Made-up ground takes that texture from real ground a shift away: every
# group of made-up pixels (true_ortho: the pixels of a 64 px square of the
# global lattice; fill_ground: a whole place) is laid over the photo this
# many pixels at most to the side (true_ortho: 11 m; a house's hidden strip
# is 2 to 3 m wide, a water tank's 11 m), in one of 16 directions, and takes
# the shift that puts most of it on clean ground. A patch of real ground,
# moved whole: mirrored about the patch's edge the texture came out hatched
# wherever the edge ran aslant, and copied from the first ground beyond each
# pixel it comes out in streaks
TRUE_TEXTURE_REACH_PX = 48
FILL_SHIFT_STEP_PX = 4
FILL_SHIFT_DIRECTIONS = 16
# What a shift leaves is tried again with the next best one, this often
# (three until a source had to be grain: in a window of 3,600 px of Media's
# center 77 % of the made-up ground found a source in three rounds, 82 % in
# five; the rest has no ground of its kind within reach)
FILL_SHIFT_ROUNDS = 5
# ... and only ground of the same kind gives its texture: its smooth colour
# within this many levels of the made-up pixel's in every channel. Media's
# low vegetation and roads are 39 levels apart in their widest channel (the
# class medians of the photo as fetched: 90/95/84 against 121/126/124), and
# shaded ground is further from the same ground in the sun. Chosen from
# those medians, not fitted. A pixel that finds no source stays smooth
FILL_KIND_TOL = 32.0
# Tone alone cannot tell a shaded front yard from asphalt. When the caller
# hands over the land cover's classes (`kinds`), a made-up pixel takes its
# texture only from ground whose class is in the same group as its own.
# The groups, in pixelmedia.landcover's codes: what grows (tree canopy,
# which a leaf-off photo sees through, scrub, low vegetation), bare earth,
# what is paved (other impervious, roads, and canopy over either), water.
# A class in no group (structures: the land cover's buildings lean their
# own way and overhang ours) is no kind of ground; a cell of such a class
# takes the kind of the nearest cell that has one, up to this many cells
# away (3 m), and failing that goes by tone alone
FILL_KIND_GROUPS = ((3, 4, 5), (6,), (8, 9, 11, 12), (1,))
FILL_KIND_SPREAD_CELLS = 6
# What is copied must be the ground's grain, not what stands or is painted
# on it. The detail of a source pixel is its colour less the mean of the
# ground around it at the texture level (8 px squares). On the ground of
# a window of Media's center it is within 9 levels for half of the pixels
# and within 17 for three quarters, and its three channels are within 3
# levels of each other for half and within 12 for 94 in 100: grain is
# grey. A road marking, the edge of a car or a sliver of roof is 40 to 90
# levels; a worn yellow center line is 13 levels and 19 apart in its
# channels. So: a source pixel whose detail is over FILL_DETAIL_MAX levels
# in any channel, or whose channels are more than FILL_DETAIL_CHROMA
# apart, gives nothing, nor does a pixel within FILL_DETAIL_GUARD_PX of
# one (the soft shoulder of a painted line); and what is copied is cut to
# FILL_DETAIL_CLIP levels (the whole detail is scaled, so that its hue
# stays). Before, 268,536 of Media's 3.4 million textured pixels took
# detail of 30 levels and more, in 6,554 blobs of 10 px and more: a second
# center line beside a street, stall lines in a painted lot, ghost cars in
# an alley
FILL_DETAIL_MAX = 24.0
FILL_DETAIL_CHROMA = 12.0
FILL_DETAIL_GUARD_PX = 2
FILL_DETAIL_CLIP = 14.0
# Two pieces of copied ground that meet (two groups, or what two shifts of
# one group left each other) meet at a seam: neighbours in the photo are
# alike, neighbours across a seam are strangers, and the step between them
# was three times the step inside a piece. Within this many pixels of a
# seam a pixel takes some of what the other piece's shift gives it too:
# half at the seam, less with every pixel away from it
FILL_SOFTEN_PX = 4
# fill_ground's pyramid has as many levels as the patch is deep, up to this
# (cells of 512 px, 117 m)
FILL_MAX_LEVELS = 9
# ... and fill_ground paints a place this deep and no deeper, counted in
# pixels from its edge (59 m: a place 117 m across is painted whole). The
# largest building gone from Media is 46 m long and 17 m wide, 45 px deep
# with its mask; a place deeper than this is a mistake in the list of
# places, and what lies deeper is left as it is and reported
FILL_MAX_DEPTH_PX = 256
# ... and a place of fill_ground may take its texture from this many shifts
FILL_PLACE_ROUNDS = 6
# The settings of the texture: what `texture` may hold when it is a dict
# (true_ortho, correct_photo, fill_ground; True is all of these as they
# stand, and a dict need name only what it changes). "reach_px" is
# true_ortho's (fill_ground reaches twice a place's depth); "rounds" None
# is the caller's own (FILL_SHIFT_ROUNDS, FILL_PLACE_ROUNDS); "detail_max",
# "detail_chroma" and "detail_clip" None, and "guard_px" and "soften_px" 0,
# switch that rule off; "kind_groups" and "kind_spread_cells" say how the
# classes of `kinds` are read (true_ortho)
TEXTURE_SETTINGS = {"reach_px": TRUE_TEXTURE_REACH_PX, "rounds": None, "kind_tol": FILL_KIND_TOL,
                    "kind_groups": FILL_KIND_GROUPS, "kind_spread_cells": FILL_KIND_SPREAD_CELLS,
                    "detail_max": FILL_DETAIL_MAX, "detail_chroma": FILL_DETAIL_CHROMA,
                    "guard_px": FILL_DETAIL_GUARD_PX, "detail_clip": FILL_DETAIL_CLIP, "soften_px": FILL_SOFTEN_PX}


def texture_settings(texture) -> dict | None:
    """The texture's settings from what a caller passed as `texture`: None
    for no texture (False, None), TEXTURE_SETTINGS for True, and for a dict
    TEXTURE_SETTINGS with its entries in place. An entry that is no setting
    is an error (a misspelt key would silently change nothing)."""
    if texture is None or texture is False:
        return None
    out = dict(TEXTURE_SETTINGS)
    if isinstance(texture, dict):
        unknown = sorted(set(texture) - set(out))
        if unknown:
            raise ValueError(f"unknown texture settings {unknown} (known: {sorted(out)})")
        out.update(texture)
    elif texture is not True:
        raise ValueError(f"texture must be True, False or a dict of settings, not {texture!r}")
    return out


def _kind_raster(kinds: np.ndarray, settings: dict) -> np.ndarray:
    """The kind of ground of every cell of a class raster, uint8: 1, 2, ...
    for the classes of the first, second, ... of the settings' kind groups,
    0 for a class in no group; then a cell without a kind takes that of the
    nearest cell with one, up to "kind_spread_cells" cells away (by rounds
    of the four neighbours, north, south, west, east in that order)."""
    codes = np.asarray(kinds)
    if codes.dtype.kind not in "iub":
        raise ValueError(f"kinds must be a raster of whole-number class codes, not {codes.dtype}")
    groups = settings["kind_groups"]
    top = max([int(c) for g in groups for c in g] + [0])
    table = np.zeros(top + 2, np.uint8)
    for i, group in enumerate(groups):
        table[[int(c) for c in group]] = i + 1
    kind = table[np.clip(codes, 0, top + 1).astype(np.intp)]
    rows, cols = kind.shape
    for _ in range(int(settings["kind_spread_cells"])):
        todo = kind == 0
        if not todo.any():
            break
        p = np.pad(kind, 1)
        best = np.zeros_like(kind)
        for dy, dx in ((0, 1), (2, 1), (1, 0), (1, 2)):
            np.copyto(best, p[dy:dy + rows, dx:dx + cols], where=best == 0)
        np.copyto(kind, best, where=todo)
    return kind


def _shift_offsets(reach: int, first: int = 2 * len(TRUE_SOURCE_RAMP) + 2):
    """The shifts tried for a texture source, as (dy, dx) pixel offsets:
    FILL_SHIFT_DIRECTIONS directions, clockwise from north, at every
    FILL_SHIFT_STEP_PX from `first` (past the ramp on both sides of a
    patch's edge) to `reach`; the shortest first."""
    out = []
    for d in range(int(first), int(reach) + 1, FILL_SHIFT_STEP_PX):
        for a in range(FILL_SHIFT_DIRECTIONS):
            angle = a * 2 * math.pi / FILL_SHIFT_DIRECTIONS
            offset = (int(round(-d * math.cos(angle))), int(round(d * math.sin(angle))))
            if offset not in out:
                out.append(offset)
    return out


def _shifted_sources(ys: np.ndarray, xs: np.ndarray, group: np.ndarray, usable, offsets, rounds: int):
    """For made-up pixels (ys, xs), each in a group (int index per pixel):
    (found, qy, qx, shift), a source pixel for each a shift away. Every
    group takes, of `offsets`, the one for which most of its pixels land on
    a usable source (`usable(index, qy, qx)` -> bool per pixel; the first
    of the list on a tie, which is the shortest); the pixels it leaves take
    the group's next best, `rounds` times in all. `found` indexes the
    pixels that have a source; qy, qx are for those, and `shift` is which
    of the offsets each took."""
    n = len(ys)
    qy = np.zeros(n, np.intp)
    qx = np.zeros(n, np.intp)
    shift = np.full(n, -1, np.int32)
    groups = int(group.max()) + 1 if n else 0
    oy = np.array([o[0] for o in offsets], np.intp)
    ox = np.array([o[1] for o in offsets], np.intp)
    left = np.arange(n)
    for _ in range(int(rounds)):
        if not len(left):
            break
        counts = np.zeros((groups, len(offsets)), np.int64)
        for k, (dy, dx) in enumerate(offsets):
            ok = usable(left, ys[left] + dy, xs[left] + dx)
            counts[:, k] = np.bincount(group[left][ok], minlength=groups)
        best = counts.argmax(axis=1)[group[left]]
        ok = usable(left, ys[left] + oy[best], xs[left] + ox[best])
        if not ok.any():
            break
        got = left[ok]
        qy[got], qx[got] = ys[got] + oy[best[ok]], xs[got] + ox[best[ok]]
        shift[got] = best[ok]
        left = left[~ok]
    found = np.flatnonzero(shift >= 0)
    return found, qy[found], qx[found], shift[found]


def _other_shift(ys: np.ndarray, xs: np.ndarray, shift: np.ndarray, shape, reach: int):
    """For textured pixels (ys, xs) that each took a shift (an index): (alt,
    steps), the shift of the nearest pixel that took another one, and how
    many steps away it is (north, south, west or east, through textured
    pixels), for the pixels that have one within `reach` steps; alt is -1
    for the others. These are the pixels beside a seam between two pieces
    of copied ground. Of several neighbours at one distance the first
    counts, north, south, west, east."""
    h, w = shape
    index = np.full((h + 2, w + 2), -1, np.int32)  # padded: a pixel at the window's edge has no neighbour there
    index[ys + 1, xs + 1] = np.arange(len(ys), dtype=np.int32)
    beside = [index[ys + 1 + dy, xs + 1 + dx] for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1))]
    del index
    alt = np.full(len(ys), -1, np.int32)
    steps = np.zeros(len(ys), np.int32)
    for k in range(1, int(reach) + 1):
        fresh = alt.copy()  # what this round finds must not feed this round
        for other in beside:
            has = np.flatnonzero((other >= 0) & (fresh < 0))
            if k == 1:
                cand = shift[other[has]]
            else:
                cand = np.where(steps[other[has]] == k - 1, alt[other[has]], -1)
            take = (cand >= 0) & (cand != shift[has])
            fresh[has[take]] = cand[take]
        steps[(alt < 0) & (fresh >= 0)] = k
        alt = fresh
    return alt, steps


def _level_detail(src: np.ndarray, sums, pad, level: int, band: int = 512) -> np.ndarray:
    """What every pixel of `src` has that is finer than pyramid level
    `level`: its colour less the weighted mean of the pixels around it at
    that level (the level's sums of _pyramid_sums, interpolated between the
    squares around the pixel, colour over weight). float32 (rows, cols, 3);
    0 where there is no weight around. The values depend on the global
    pixel only (the squares lie on the global lattice), so they are the
    same in every window, away from its edge."""
    total, wgt = sums[level - 1]
    px, py = pad
    h, w = src.shape[:2]
    cell = 1 << level
    stack = np.concatenate([total, wgt[..., None]], axis=2)  # (squares down, squares across, 4)

    def along(n, p, size):
        c = (np.arange(n) + p + 0.5) / cell - 0.5
        i0 = np.floor(c).astype(np.intp)
        f = (c - i0).astype(np.float32)
        return np.clip(i0, 0, size - 1), np.clip(i0 + 1, 0, size - 1), f

    r0, r1, fy = along(h, py, stack.shape[0])
    c0, c1, fx = along(w, px, stack.shape[1])
    out = np.empty((h, w, 3), np.float32)
    for a in range(0, h, band):
        b = min(a + band, h)
        rows = stack[r0[a:b]] * (1 - fy[a:b])[:, None, None] + stack[r1[a:b]] * fy[a:b][:, None, None]
        near = rows[:, c0] * (1 - fx)[None, :, None] + rows[:, c1] * fx[None, :, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = near[..., :3] / near[..., 3:]
        out[a:b] = np.where(near[..., 3:] > 0, src[a:b] - mean, 0.0)
    return out


def _textured_fill(src: np.ndarray, weight: np.ndarray, ys: np.ndarray, xs: np.ndarray, x0: int, y0: int,
                   levels: int, settings: dict | None = None, reach: int = 0, group_px: int | None = None,
                   rounds: int = FILL_SHIFT_ROUNDS, kind: np.ndarray | None = None):
    """(colours, textured): colours for the made-up pixels (ys, xs) of the
    image `src` (rows, cols, 3) whose sources weigh `weight`
    (_source_weights): the smooth colour of _pyramid_fill and, with
    `settings` (texture_settings) and `reach` > 0, the texture of real
    ground up to `reach` pixels to the side (_shifted_sources). float32
    (points, 3), NaN where there is no ground within the pyramid's reach;
    `textured` says which pixels got a texture. The pixels are grouped by
    the `group_px` square of the global pixel lattice they lie in ((x0, y0)
    is the array's corner on it), or are one group without it. `kind`,
    optional, is the kind of ground of every pixel of `src` (uint8, 0 for
    none: _kind_raster on the window).

    A pixel p with a source q is

        smooth(p) + detail(q)

    smooth is the fill's own colour (_pyramid_fill). detail is what q has
    that is finer than FILL_TEXTURE_LEVEL: its colour less the mean of the
    ground around it at that level alone (_level_detail; the things on the
    ground, see below, and the pixels beside them are left out of that
    mean), cut to the settings' "detail_clip". It holds no tone: taken against the whole pyramid from
    that level up it held nearly half of what the source's surroundings at
    4 to 15 m differ from it by, and groups of made-up pixels beside each
    other came out as blocks of other tone.

    q must count in full as a source (weight 1: real ground, off the ramp
    beside roofs and made-up patches), be grain and not a thing (its detail
    within "detail_max" and its channels within "detail_chroma" of each
    other, and no pixel within "guard_px" of it that is not), and be of
    p's kind: of p's kind of ground where `kind` says so for p, and
    smooth within "kind_tol" of p's in every channel, judged on the squares
    of that pyramid level. The made-up patch then has the fine statistics
    of the ground beside it, because that is where they come from. Beside
    a seam between two pieces of copied ground a pixel takes some of what
    the other piece's shift would give it ("soften_px", _other_shift)."""
    sums, pad = _pyramid_sums(src, weight, x0, y0, levels)
    num, den = _pyramid_at(sums, pad, ys, xs)
    with np.errstate(invalid="ignore", divide="ignore"):
        colour = np.where(den[:, None] > 0, num / den[:, None], np.nan).astype(np.float32)
    textured = np.zeros(len(ys), bool)
    if settings is None or reach <= 0 or not len(ys):
        return colour, textured
    h, w = weight.shape

    def things(detail):
        """The pixels whose detail is too strong or too coloured to be the ground's grain."""
        out = np.zeros((h, w), bool)
        if settings["detail_max"] is not None:
            out |= np.abs(detail).max(axis=2) > settings["detail_max"]
        if settings["detail_chroma"] is not None:
            out |= detail.max(axis=2) - detail.min(axis=2) > settings["detail_chroma"]
        return out & (weight > 0)

    guard = int(settings["guard_px"])
    detail = _level_detail(src, sums, pad, FILL_TEXTURE_LEVEL)
    strong = things(detail)
    if strong.any():
        # a thing lifts the mean of the ground around it, and that ground then counts as dark beside it (a
        # painted line gave the made-up ground a dark band 2 m wide): the mean again, without the things and
        # the pixels beside them
        without, at = _pyramid_sums(src, np.where(_dilate(strong, guard), np.float32(0), weight), x0, y0,
                                    FILL_TEXTURE_LEVEL)
        detail = _level_detail(src, without, at, FILL_TEXTURE_LEVEL)
        del without
        strong |= things(detail)
    # what may be a source, and of which kind of ground it is: 255 for a pixel that is none
    clean = (weight >= 1.0) & ~_dilate(strong, guard)
    del strong
    source = np.full(h * w, 255, np.uint8)
    source[clean.ravel()] = 0 if kind is None else kind.ravel()[clean.ravel()]
    del clean
    own_kind = None if kind is None else kind[ys, xs]
    # the smooth colour on the squares of the texture level, for the test of kind: at each square's center
    cell = 1 << FILL_TEXTURE_LEVEL
    px, py = pad
    rows, cols = sums[FILL_TEXTURE_LEVEL - 1][1].shape
    gy, gx = np.meshgrid(np.arange(rows) * cell + cell // 2 - py, np.arange(cols) * cell + cell // 2 - px,
                         indexing="ij")
    cn, cd = _pyramid_at(sums, pad, gy.ravel(), gx.ravel(), first=FILL_TEXTURE_LEVEL)
    with np.errstate(invalid="ignore", divide="ignore"):
        tone = np.where(cd[:, None] > 0, cn / cd[:, None], np.nan).astype(np.float32)  # (squares, 3), row by row
    tones = [np.ascontiguousarray(tone[:, c]) for c in range(3)]
    square = ((ys + py) // cell) * cols + (xs + px) // cell
    own = [t[square] for t in tones]
    tol = np.float32(settings["kind_tol"])

    def usable(index, qy, qx):
        ok = np.flatnonzero((qy >= 0) & (qy < h) & (qx >= 0) & (qx < w))
        found = source[qy[ok] * w + qx[ok]]
        if own_kind is None:
            ok = ok[found != 255]
        else:  # of the pixel's own kind of ground, where it has one
            mine = own_kind[index[ok]]
            ok = ok[(found != 255) & ((mine == 0) | (found == mine))]
        there = ((qy[ok] + py) // cell) * cols + (qx[ok] + px) // cell
        with np.errstate(invalid="ignore"):
            for t, mine in zip(tones, own):  # False for NaN: no smooth colour to compare
                keep = np.abs(t[there] - mine[index[ok]]) <= tol
                ok, there = ok[keep], there[keep]
        out = np.zeros(len(qy), bool)
        out[ok] = True
        return out

    if group_px:
        gcols = (w + (x0 % group_px)) // group_px + 1
        group = ((ys + (y0 % group_px)) // group_px) * gcols + (xs + (x0 % group_px)) // group_px
        group = np.unique(group, return_inverse=True)[1]
    else:
        group = np.zeros(len(ys), np.intp)
    offsets = _shift_offsets(reach)
    found, qy, qx, shift = _shifted_sources(ys, xs, group, usable, offsets, rounds)
    good = np.isfinite(colour[found, 0])
    found, qy, qx, shift = found[good], qy[good], qx[good], shift[good]
    if not len(found):
        return colour, textured
    clip = settings["detail_clip"]

    def cut(fine):
        """Detail no stronger than the settings allow, its hue kept."""
        if clip is None:
            return fine
        size = np.abs(fine).max(axis=1)
        return fine * np.minimum(1.0, float(clip) / np.maximum(size, 1e-6))[:, None]

    fine = cut(detail[qy, qx])
    soften = int(settings["soften_px"] or 0)
    if soften > 0:  # beside a seam between two pieces of copied ground, some of what the other piece's shift gives
        alt, steps = _other_shift(ys[found], xs[found], shift, (h, w), soften)
        near = np.flatnonzero(alt >= 0)
        oy = np.array([o[0] for o in offsets], np.intp)[alt[near]]
        ox = np.array([o[1] for o in offsets], np.intp)[alt[near]]
        ry, rx = ys[found[near]] + oy, xs[found[near]] + ox
        ok = usable(found[near], ry, rx)
        near, ry, rx = near[ok], ry[ok], rx[ok]
        share = (0.5 * (1.0 - (steps[near] - 0.5) / soften)).astype(np.float32)[:, None]
        # two grains mixed are weaker than either: the mix is brought back to the strength of one
        mixed = ((1.0 - share) * fine[near] + share * cut(detail[ry, rx])) / np.sqrt((1.0 - share) ** 2 + share ** 2)
        fine[near] = cut(mixed)
    colour[found] += fine
    textured[found] = True
    return colour, textured


def fill_ground(rgb: np.ndarray, grid: MosaicGrid, mask: np.ndarray, *, blocked: np.ndarray | None = None,
                origin=None, res: float = RES_M, texture: bool | dict = True, in_place: bool = False,
                info: dict | None = None):
    """Ground that the photo shows wrongly, painted from the ground around
    it: (out, painted). For the roof picture of a building that has gone
    since the photo was taken: it lies flat on the lot, and whatever stands
    there now stands in it.

    rgb       the photo, uint8 (grid.height, grid.width, 3) on `grid` (the
              whole area or a window), after true_ortho
    mask      bool: the ground to paint (the old outline with what the old
              roof's picture leaned: gone_roof_mask)
    blocked   bool, optional: what is not ground (the roofs that stand: the
              surface true_ortho worked on, > 0). It is neither painted nor
              painted from.
    origin    None: mask and blocked are on `grid`, (grid.height,
              grid.width). Given: they are on the LiDAR lattice at
              `origin`, cells of `res` meters, and are brought onto the
              grid here (the cell each pixel's center falls in).
    out       uint8 like rgb (rgb itself with `in_place`)
    painted   bool (grid.height, grid.width): the pixels that were painted.
              Add them to true_ortho's filled mask for the steps that must
              know which pixels are made up.

    Each connected place of the mask is painted on its own, from the
    ground within reach of it: the smooth colour of that ground, the
    nearest counting most and ground right beside a roof or the place
    itself counting little (_pyramid_fill, as true_ortho fills hidden
    ground), and with `texture` the texture of real ground of the same
    kind beside the place: the place is laid over the photo a shift to the
    side, and what that shift leaves over, another (_textured_fill; up to
    FILL_PLACE_ROUNDS shifts, each up to twice the place's depth). The
    texture is the ground's grain: no marking, car or roof edge is copied
    (`texture` may be a dict of settings, see TEXTURE_SETTINGS). Never
    from a roof, and never from another place of the mask. A place deeper
    than FILL_MAX_DEPTH_PX (256 px, 59 m) from its edge to its middle is
    too large: the part that lies deeper stays as it is, and is not in
    `painted`; so does a place with no ground around it.

    The result at a pixel depends on the photo within a few times the
    place's depth, so a window that holds a place with that much room
    around it gives the pixels the whole area gives. `info`, a dict,
    receives "places", "painted_px", "textured_px", "left_px" (pixels of
    the mask, off the blocked roofs, that were not painted) and "deep_px"
    (those of them that lie deeper than the limit: if it is not 0, look at
    the mask)."""
    rgb = np.asarray(rgb)
    if rgb.shape != (grid.height, grid.width, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"the photo must be a ({grid.height}, {grid.width}, 3) uint8 array on its grid, got "
                         f"{rgb.dtype} {rgb.shape}")
    mask = np.asarray(mask, bool)
    if blocked is not None:
        blocked = np.asarray(blocked, bool)
        if blocked.shape != mask.shape:
            raise ValueError(f"blocked is {blocked.shape}, the mask {mask.shape}")
    if origin is not None:
        mask = lidar_to_mosaic(mask, origin, grid, res=res)
        blocked = None if blocked is None else lidar_to_mosaic(blocked, origin, grid, res=res)
    elif mask.shape != grid.shape:
        raise ValueError(f"the mask is {mask.shape}, the grid ({grid.height}, {grid.width}): pass origin= for a "
                         "mask on the LiDAR lattice")
    blocked = np.zeros(grid.shape, bool) if blocked is None else blocked
    settings = texture_settings(texture)
    todo = mask & ~blocked
    out = rgb if in_place else rgb.copy()
    painted = np.zeros(grid.shape, bool)
    counts = {"places": 0, "painted_px": 0, "textured_px": 0, "left_px": 0, "deep_px": 0}
    if info is not None:
        info.update(counts)
    if not todo.any():
        return out, painted
    no_source = mask | blocked
    rr, cc = np.nonzero(todo.any(axis=1))[0], np.nonzero(todo.any(axis=0))[0]
    r_lo, r_hi, c_lo, c_hi = int(rr[0]), int(rr[-1]) + 1, int(cc[0]), int(cc[-1]) + 1
    labels, count = _label(todo[r_lo:r_hi, c_lo:c_hi], connectivity=8)
    for k in range(1, count + 1):
        ys, xs = np.nonzero(labels == k)
        r0, r1, c0, c1 = r_lo + int(ys.min()), r_lo + int(ys.max()) + 1, c_lo + int(xs.min()), c_lo + int(xs.max()) + 1
        # how deep the place is: erosions until nothing is left, in a frame of its own
        place = np.zeros((r1 - r0 + 2, c1 - c0 + 2), bool)
        place[ys + r_lo - r0 + 1, xs + c_lo - c0 + 1] = True
        depth, core = 0, place
        while core.any() and depth < FILL_MAX_DEPTH_PX:
            core = _erode(core, 1)
            depth += 1
        if core.any():  # deeper than the limit: that part is left (it stays no source of colour for the rest)
            shallow = ~core[ys + r_lo - r0 + 1, xs + c_lo - c0 + 1]
            counts["left_px"] += int((~shallow).sum())
            counts["deep_px"] += int((~shallow).sum())
            ys, xs = ys[shallow], xs[shallow]
        levels = int(min(max(TRUE_PYRAMID_LEVELS, math.ceil(math.log2(2 * depth + 2))), FILL_MAX_LEVELS))
        reach = 2 * depth + 2 * len(TRUE_SOURCE_RAMP) + 2 * FILL_SHIFT_STEP_PX  # past the place and both ramps
        margin = 2 * (1 << levels) + reach + 8
        w0, w1 = max(r0 - margin, 0), min(r1 + margin, grid.height)
        v0, v1 = max(c0 - margin, 0), min(c1 + margin, grid.width)
        src = rgb[w0:w1, v0:v1].astype(np.float32)
        weight = _source_weights(no_source[w0:w1, v0:v1])
        py, px = ys + r_lo - w0, xs + c_lo - v0
        colour, textured = _textured_fill(src, weight, py, px, grid.x0 + v0, grid.y0 + w0, levels, settings, reach,
                                          rounds=(settings or {}).get("rounds") or FILL_PLACE_ROUNDS)
        done = np.isfinite(colour[:, 0])
        gy, gx = py[done] + w0, px[done] + v0
        out[gy, gx] = np.clip(np.rint(colour[done]), 0, 255).astype(np.uint8)
        painted[gy, gx] = True
        counts["places"] += 1
        counts["painted_px"] += int(done.sum())
        counts["textured_px"] += int(textured[done].sum())
        counts["left_px"] += int((~done).sum())
    if info is not None:
        info.update(counts)
    return out, painted


# A gone building's mask is its plan, swept to where its roof's picture
# lies, and this much more all round (gone_roof_mask): the model's lean is
# 0.06 off for one roof (0.5 m on a house), eaves overhang the plan by
# 0.3 to 0.6 m, the photo's edges are a pixel or two soft, and a mask
# 0.9 m short of the picture left the painted patch tinted with the roof
GONE_ROOF_BUFFER_M = 2.0


def gone_roof_outline(plan, height_m, model: LeanModel, *, strip: int | None = None, buffer_m: float = 0.0):
    """The ground on which the photo shows a building: its plan, its roof's
    picture, which lies `height_m` times the lean off the plan, and the
    wall's picture between the two; grown by `buffer_m`. A shapely polygon
    in local meters. For the mask of fill_ground when the building has gone
    since the photo: the plan alone, however it is grown, misses the roof's
    picture on the side the building leaned to, or takes ground on the
    other three sides that the photo shows as it is (far from a strip's
    center line a two-storey house leans 4 m).

    plan       the gone building's outline (shapely, local meters)
    height_m   how high it stood: its top above the ground. The building
               is gone, so nothing measures it now: a reviewed height, or
               an eave height and a storey for the roof. Too high paints a
               little more ground than needed; too low leaves a rim of the
               roof's picture, which then tints the painted patch. None or
               0 leaves the plan as it is.
    model      the photo's LeanModel (fit_lean, or LeanModel.from_dict of
               correct_photo's report["model"])
    strip      the strip that photographed the place, if known (a cell of
               the strip raster); by default the model's own vote at the
               plan (model.strip_at)."""
    from shapely.affinity import translate
    from shapely.geometry import MultiPoint
    from shapely.ops import unary_union

    out = plan
    if height_m is not None and np.isfinite(height_m) and height_m > 0 and not plan.is_empty:
        at = plan.representative_point()
        ke, kn = model.lean(at.x, at.y, strip)
        de, dn = float(height_m) * float(ke), float(height_m) * float(kn)
        if abs(de) > 1e-9 or abs(dn) > 1e-9:
            # the plan moved along the lean sweeps the plan, the plan at the roof's picture, and what each of
            # its edges passes over on the way
            parts = [plan, translate(plan, de, dn)]
            for part in getattr(plan, "geoms", [plan]):
                for ring in (part.exterior, *part.interiors):
                    xy = np.asarray(ring.coords)[:, :2]
                    for (x0, y0), (x1, y1) in zip(xy[:-1], xy[1:]):
                        swept = MultiPoint([(x0, y0), (x1, y1), (x1 + de, y1 + dn), (x0 + de, y0 + dn)]).convex_hull
                        if swept.geom_type == "Polygon":  # an edge that runs along the lean sweeps a line
                            parts.append(swept)
            out = unary_union(parts)
    return out.buffer(buffer_m) if buffer_m else out


def gone_roof_mask(plans, heights_m, model: LeanModel, origin, shape, *, res: float = RES_M,
                   buffer_m: float = GONE_ROOF_BUFFER_M, strips: np.ndarray | None = None) -> np.ndarray:
    """The mask of fill_ground for buildings that have gone since the
    photo: bool on the LiDAR lattice (`shape` = (rows, cols) at `origin`,
    cells of `res` meters), True in the cells whose center lies on the
    ground where the photo shows one of them (gone_roof_outline: the plan,
    the roof's picture `height_m` times the lean away and the wall between,
    grown by `buffer_m`).

    plans      one outline per gone building (shapely, local meters)
    heights_m  one height per building: its top above the ground when it
               stood (None for unknown: that plan is grown by `buffer_m`
               only)
    strips     optional, strip_raster(model, surface, origin): each
               building's strip is read from it at a point inside its plan
               (the strip true_ortho used for the ground there); without
               it the model's vote decides.

    Use: out, painted = fill_ground(out, grid, mask, blocked=surface > 0,
    origin=origin, res=res) after true_ortho, with the surface true_ortho
    worked on."""
    from rasterio.features import rasterize

    plans = list(plans)
    heights = list(heights_m)
    if len(heights) != len(plans):
        raise ValueError(f"{len(heights)} heights for {len(plans)} plans")
    rows, cols = int(shape[0]), int(shape[1])
    if strips is not None and np.shape(strips) != (rows, cols):
        raise ValueError(f"the strip raster is {np.shape(strips)}, the lattice ({rows}, {cols})")
    outlines = []
    for plan, height in zip(plans, heights):
        if plan.is_empty:
            continue
        strip = None
        if strips is not None:
            at = plan.representative_point()
            r, c = int(math.floor((origin[1] - at.y) / res)), int(math.floor((at.x - origin[0]) / res))
            if 0 <= r < rows and 0 <= c < cols:
                strip = int(strips[r, c])
        outlines.append(gone_roof_outline(plan, height, model, strip=strip, buffer_m=buffer_m))
    if not outlines:
        return np.zeros((rows, cols), bool)
    return rasterize([(g, 1) for g in outlines if not g.is_empty], out_shape=(rows, cols),
                     transform=_transform(origin, res), fill=0, dtype="uint8").astype(bool)


def _pixel_size_m(grid: MosaicGrid) -> tuple[float, float]:
    """(east-west, north-south) size in meters of a pixel of the grid's
    lattice at the origin of the area's local frame: one value for the
    area, the same to the bit for every window of it.

    MosaicGrid.pixel_size_m is taken at a window's own center and changes
    by 0.03 % across Media. true_ortho works in blocks, each in a window
    of its own: with the window's pixel size a column's reach in whole
    pixels came out a pixel longer in one block than in another (the
    growth of the hidden zone is a length in meters), and blocks of 1,024
    and of 768 px gave pictures that differed at 463 of 18.9 million
    pixels. What turns on a rounding must not depend on the window."""
    x, y = grid.local_to_px([0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
    return 1.0 / math.hypot(x[1] - x[0], y[1] - y[0]), 1.0 / math.hypot(x[2] - x[0], y[2] - y[0])


def _steps_px(t, d) -> np.ndarray:
    """How many whole pixels a walk of t * d pixels from a pixel's center
    leads, as intp: floor(0.5 + t * d). Add it to the pixel's index; never
    take the floor of index + 0.5 + t * d. The product often falls an ulp
    short of a half pixel (a column that runs 14 px east and 7 px south is
    1.5 px south after 3 of its 14 steps, and 3 / 14 * 7 is
    1.4999999999999998): added to a large index that ulp is rounded away
    and the walk ends a pixel further than from a small index, so the same
    column can be traced differently in windows that start at different
    pixels. (Not what made Media's blocks differ, which was the pixel
    size, see _pixel_size_m; but the same kind of thing, and free.)"""
    return np.floor(0.5 + np.asarray(t, float) * np.asarray(d, float)).astype(np.intp)


def _centers_local(win: MosaicGrid, step: int = 64):
    """(east, north) of every pixel center of `win`, like
    MosaicGrid.centers_local but five times as fast: the exact conversion
    at the corners of every `step`-pixel square of the global pixel
    lattice, bilinear in between. Over 64 pixels (15 m) the exact mapping
    bends by micrometers. The values depend on the global pixel only, so
    they are the same in every window, to the bit."""
    gx0, gy0 = (win.x0 // step) * step, (win.y0 // step) * step
    nx = -(-(win.x0 + win.width - gx0) // step) + 1
    ny = -(-(win.y0 + win.height - gy0) // step) + 1
    xs = gx0 + step * np.arange(nx) - win.x0
    ys = gy0 + step * np.arange(ny) - win.y0
    ne, nn = win.px_to_local(*np.meshgrid(xs.astype(float), ys.astype(float)))
    px = win.x0 + np.arange(win.width) + 0.5 - gx0
    py = win.y0 + np.arange(win.height) + 0.5 - gy0
    ix, iy = (px // step).astype(np.intp), (py // step).astype(np.intp)
    fx, fy = (px - ix * step) / step, (py - iy * step) / step
    out = []
    for nodes in (ne, nn):
        rows = nodes[:, ix] * (1.0 - fx) + nodes[:, ix + 1] * fx  # (ny, width)
        out.append(rows[iy] * (1.0 - fy)[:, None] + rows[iy + 1] * fy[:, None])
    return out[0], out[1]


def _level_heights(hnan: np.ndarray, cx: np.ndarray, cy: np.ndarray) -> np.ndarray:
    """The roof height at continuous lattice coordinates (cx, cy) that fall
    in roof cells: bilinear between the four cells around each point, but
    only those that are roof and within TRUE_ROOF_STEP_M of the point's own
    cell. A sloping roof is smooth; a step between two roof levels, or the
    roof's edge, stays a step, as walls are."""
    rows, cols = hnan.shape
    own = hnan[np.floor(cy).astype(np.intp), np.floor(cx).astype(np.intp)]
    xi, yi = cx - 0.5, cy - 0.5
    c0, r0 = np.floor(xi).astype(np.intp), np.floor(yi).astype(np.intp)
    fx, fy = (xi - c0).astype(np.float32), (yi - r0).astype(np.float32)
    total = np.zeros(len(cx), np.float32)
    weight = np.zeros(len(cx), np.float32)
    for dr, wy in ((0, 1 - fy), (1, fy)):
        for dc, wx in ((0, 1 - fx), (1, fx)):
            v = hnan[np.clip(r0 + dr, 0, rows - 1), np.clip(c0 + dc, 0, cols - 1)]
            with np.errstate(invalid="ignore"):
                ok = np.abs(v - own) <= TRUE_ROOF_STEP_M  # False for NaN: no roof there
            total += np.where(ok, v, 0) * (wy * wx)
            weight += ok * (wy * wx)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(weight > 1e-6, total / weight, own).astype(np.float32)


def _roof_colour(image: np.ndarray, visible: np.ndarray, piece: np.ndarray, hpix: np.ndarray, ys: np.ndarray,
                 xs: np.ndarray, reach: int = TRUE_FLAT_REACH_PX, min_px: int = TRUE_FLAT_MIN_PX):
    """(colours, how): one colour for each roof pixel (ys, xs) that the photo
    does not show: the median, channel by channel, of the pixels of `image`
    within `reach` pixels (a square) that are `visible` roof of the pixel's
    own piece (`piece`: an int per pixel, 0 for none) and of its level
    (`hpix` within TRUE_ROOF_MATCH_M); where there are fewer than `min_px`
    of those, of the visible roof of its piece at any level. float32
    (points, 3), NaN where there are too few of either; `how` is 1 for a
    colour from the pixel's own level, 2 from any level, 0 for none.
    Neighbours take nearly the same pixels, so a patch comes out flat; a
    pixel's colour depends on nothing further than `reach` from it."""
    h, w = visible.shape
    out = np.full((len(ys), 3), np.nan, np.float32)
    how = np.zeros(len(ys), np.uint8)
    d = np.arange(-int(reach), int(reach) + 1)
    step = max(1, 2_000_000 // (len(d) * len(d)))
    for a in range(0, len(ys), step):
        y, x = ys[a:a + step], xs[a:a + step]
        qy, qx = y[:, None, None] + d[None, :, None], x[:, None, None] + d[None, None, :]
        inside = (qy >= 0) & (qy < h) & (qx >= 0) & (qx < w)
        qy, qx = np.clip(qy, 0, h - 1), np.clip(qx, 0, w - 1)
        own = piece[y, x][:, None, None]
        same = inside & visible[qy, qx] & (piece[qy, qx] == own) & (own > 0)
        level = same & (np.abs(hpix[qy, qx] - hpix[y, x][:, None, None]) <= TRUE_ROOF_MATCH_M)
        todo = np.ones(len(y), bool)
        for stage, which in ((1, level), (2, same)):
            n = which.reshape(len(y), -1).sum(axis=1)
            use = np.flatnonzero(todo & (n >= min_px))
            if len(use):
                values = np.where(which[use][..., None], image[qy[use], qx[use]], np.float32(np.inf))
                values = np.sort(values.reshape(len(use), -1, 3), axis=1)  # the pixels that count first
                at = np.arange(len(use))
                out[a + use] = (values[at, (n[use] - 1) // 2] + values[at, n[use] // 2]) / 2.0
                how[a + use] = stage
                todo[use] = False
    return out, how


def _ortho_window(src: np.ndarray, win: MosaicGrid, hnan: np.ndarray, strips: np.ndarray, origin, res: float,
                  model: LeanModel, max_shift_m: float, rim_px: int, grow_px: int, info: dict,
                  texture: dict | None = None, kinds: np.ndarray | None = None,
                  pieces: np.ndarray | None = None, core=None):
    """true_ortho for one window: (out, filled, unseen) for all of `win`;
    only the part further than the margin from the window's edge is final.
    `texture` is the texture's settings (texture_settings) or None, `kinds`
    the kind of ground of every cell of the lattice (_kind_raster) or None,
    `pieces` the piece of roof every cell of the lattice belongs to (int32,
    0 off the roofs) when unseen roof is to take its roof's colour, else
    None; `core` = (row0, row1, col0, col1) is the part of the window that
    will be kept, if not all of it (unseen roof is coloured there only:
    nothing else depends on that colour)."""
    hgt, wid = win.shape
    px_e, px_n = _pixel_size_m(win)  # the area's, not this window's own
    max_px = int(math.ceil(max_shift_m / min(px_e, px_n))) + 1
    e, n = _centers_local(win)
    cx, cy = (e - origin[0]) / res, (origin[1] - n) / res
    roof = np.isfinite(sample(hnan, cx, cy, "nearest"))
    sidx = sample(strips, cx, cy, "nearest", fill=0)
    kind = sample(kinds, cx, cy, "nearest", fill=0) if kinds is not None and texture is not None else None
    piece = sample(pieces, cx, cy, "nearest", fill=0) if pieces is not None else None
    out = np.array(src, dtype=np.uint8)
    filled = np.zeros((hgt, wid), bool)
    unseen = np.zeros((hgt, wid), bool)

    def count(key, value):
        info[key] = info.get(key, 0) + int(value)

    if not roof.any():
        return out, filled, unseen
    hpix = np.zeros((hgt, wid), np.float32)  # the height of every roof pixel, 0 on the ground
    ry, rx = np.nonzero(roof)
    hpix[ry, rx] = _level_heights(hnan, cx[ry, rx], cy[ry, rx])
    del cx, cy
    real = roof  # the roof's own pixels, without the rim that is added next
    if rim_px:  # the roof's rim: the ground pixels beside it, at the height (and in the strip) of the roof there
        gy, gx = np.nonzero(_dilate(roof, rim_px) & ~roof)
        best = np.zeros(len(gy), np.float32)
        strip = sidx[gy, gx]
        part = None if piece is None else piece[gy, gx]
        for dy in range(-rim_px, rim_px + 1):
            yy = np.clip(gy + dy, 0, hgt - 1)
            for dx in range(-rim_px, rim_px + 1):
                xx = np.clip(gx + dx, 0, wid - 1)
                z = np.where(roof[yy, xx], hpix[yy, xx], 0.0)
                better = z > best
                strip[better] = sidx[yy[better], xx[better]]
                if part is not None:
                    part[better] = piece[yy[better], xx[better]]
                best = np.maximum(best, z)
        hpix[gy, gx] = best
        sidx[gy, gx] = strip
        if part is not None:
            piece[gy, gx] = part
        roof = hpix > 0
        ry, rx = np.nonzero(roof)
    hh = hpix[ry, rx]
    count("roof_px", len(ry))
    er, nr = e[ry, rx], n[ry, rx]
    rs = sidx[ry, rx].astype(np.intp)
    ke, kn = model.lean(er, nr, rs)
    de, dn = hh * ke, hh * kn  # where the photo shows the roof pixel, meters from it
    far = np.hypot(de, dn)
    over = far > max_shift_m
    if over.any():
        count("cut_px", over.sum())
        scale = np.where(over, max_shift_m / np.maximum(far, 1e-9), 1.0)
        de, dn = de * scale, dn * scale
    sx, sy = win.local_to_px(er + de, nr + dn)
    sx, sy = np.round(sx * 64.0) / 64.0, np.round(sy * 64.0) / 64.0  # the same in every window, to the bit
    del er, nr, far, de, dn

    # every roof pixel wears the photo from where the photo shows it
    vals = sample(src, sx, sy, "bilinear")
    got = np.isfinite(vals[:, 0])
    out[ry[got], rx[got]] = np.clip(np.rint(vals[got]), 0, 255).astype(np.uint8)
    count("outside_px", (~got).sum())
    del vals

    # visibility. A roof pixel's column (the wall under it and the roof pixel itself) covers the photo from
    # its foot to where its top is shown. zbuf: the highest point of any column shown at each photo pixel
    ddx, ddy = sx - (rx + 0.5), sy - (ry + 0.5)
    reach = np.maximum(np.abs(ddx), np.abs(ddy))
    # ... and a little further, by what the model may be short for a roof of this height (TRUE_GROW_LEAN)
    beyond = np.where(reach >= 1.0, TRUE_GROW_LEAN * hh / min(px_e, px_n), 0.0)
    steps = np.ceil(reach + beyond).astype(np.int32)
    zbuf = np.zeros((len(model.strips), hgt, wid), np.float32)
    live = np.flatnonzero(steps >= 1)
    j = 1
    while len(live):
        t = np.minimum(j / reach[live], 1.0 + beyond[live] / np.maximum(reach[live], 1e-9))
        qx = rx[live] + _steps_px(t, ddx[live])
        qy = ry[live] + _steps_px(t, ddy[live])
        ok = (qx >= 0) & (qx < wid) & (qy >= 0) & (qy < hgt)
        # up to its top a column is as high as the point shown; beyond it, just enough to hide the ground
        z = np.where(t <= 1.0, t * hh[live], TRUE_BEYOND_M).astype(np.float32)
        np.maximum.at(zbuf, (rs[live][ok], qy[ok], qx[ok]), z[ok])
        j += 1
        live = live[steps[live] >= j]
    zmax = zbuf.max(axis=0)
    zarg = zbuf.argmax(axis=0).astype(np.uint8)
    del zbuf

    # ground the photo cannot see: a column stands between it and the camera
    hidden_ground = ~roof & (zmax > TRUE_BEYOND_M / 2)
    if grow_px:
        hidden_ground = _dilate(hidden_ground, grow_px) & ~roof
    # roof the photo cannot see: a column at least a step higher is shown where this roof pixel would be
    qx = np.floor(sx).astype(np.intp)
    qy = np.floor(sy).astype(np.intp)
    inside = (qx >= 0) & (qx < wid) & (qy >= 0) & (qy < hgt)
    hidden_pt = np.zeros(len(ry), bool)
    hidden_pt[inside] = zmax[qy[inside], qx[inside]] > hh[inside] + TRUE_ROOF_STEP_M
    by_strip = np.zeros(len(ry), np.intp)
    by_strip[inside] = zarg[qy[inside], qx[inside]]
    hidden_roof = np.zeros((hgt, wid), bool)
    hidden_roof[ry[hidden_pt], rx[hidden_pt]] = True
    count("hidden_ground_px", hidden_ground.sum())
    count("hidden_roof_px", hidden_pt.sum())
    del zmax, zarg, qx, qy

    # hidden ground: from the visible ground around it, the nearest first; never from a roof
    gy, gx = np.nonzero(hidden_ground)
    if len(gy):
        weight = _source_weights(roof | hidden_ground)
        colour, textured = _textured_fill(src, weight, gy, gx, win.x0, win.y0, TRUE_PYRAMID_LEVELS, texture,
                                          int(texture["reach_px"]) if texture else 0,
                                          group_px=1 << TRUE_PYRAMID_LEVELS,
                                          rounds=(texture or {}).get("rounds") or FILL_SHIFT_ROUNDS, kind=kind)
        done = np.isfinite(colour[:, 0])
        out[gy[done], gx[done]] = np.clip(np.rint(colour[done]), 0, 255).astype(np.uint8)
        filled[gy[done], gx[done]] = True
        count("filled_ground_px", done.sum())
        count("unfilled_ground_px", (~done).sum())
        if texture is not None:
            count("textured_ground_px", textured[done].sum())
    # hidden roof: from the first visible roof of its own level beyond it, along the lean of what hides it
    idx = np.flatnonzero(hidden_pt)
    if len(idx):
        ys, xs = ry[idx], rx[idx]
        k_e, k_n = model.lean(e[ys, xs], n[ys, xs], by_strip[idx])
        ux, uy = k_e / px_e, -k_n / px_n
        norm = np.maximum(np.maximum(np.abs(ux), np.abs(uy)), 1e-9)
        ux, uy = ux / norm, uy / norm

        def ahead(members, step):
            """(members, qy, qx, level): the pixel `step` pixels along the lean from each member that is still
            on a roof there, and whether that roof is of the member's level. A member whose walk has left the
            roofs (the pixel is ground, a roof's rim, or off the window) is not returned."""
            qx = xs[members] + _steps_px(step, ux[members])
            qy = ys[members] + _steps_px(step, uy[members])
            ok = (qx >= 0) & (qx < wid) & (qy >= 0) & (qy < hgt)
            ok[ok] = real[qy[ok], qx[ok]]
            members, qx, qy = members[ok], qx[ok], qy[ok]
            level = np.abs(hpix[qy, qx] - hpix[ys[members], xs[members]]) <= TRUE_ROOF_MATCH_M
            return members, qy, qx, level

        # the photo's edges are soft and the model is not exact: the first pixels beyond count as hidden too
        soft = hidden_roof.copy()
        more = [(ys, xs, ux, uy)]
        for step in range(1, TRUE_ROOF_GROW_PX + 1):
            members, qy, qx, level = ahead(np.arange(len(ys)), step)
            members, qy, qx = members[level], qy[level], qx[level]
            fresh = ~soft[qy, qx]
            _, first = np.unique(qy[fresh] * wid + qx[fresh], return_index=True)
            pick = np.flatnonzero(fresh)[first]
            soft[qy[pick], qx[pick]] = True
            more.append((qy[pick], qx[pick], ux[members[pick]], uy[members[pick]]))
        ys, xs, ux, uy = (np.concatenate(parts) for parts in zip(*more))
        resampled = out.copy()
        pending = np.arange(len(ys))
        found = np.zeros(len(ys), bool)
        column_px = max_px + int(math.ceil(TRUE_GROW_LEAN * MAX_HEIGHT_M / min(px_e, px_n)))
        for step in range(1, column_px + TRUE_ROOF_GROW_PX + 2):
            if not len(pending):
                break
            # a walk that leaves the roofs has come to the end of its own roof: the member is dropped and keeps
            # what it fetched. (It used to go on, across a yard, to the next roof of its height up to 28 m on.)
            members, qy, qx, level = ahead(pending, step)
            hit = level & ~soft[qy, qx]
            out[ys[members[hit]], xs[members[hit]]] = resampled[qy[hit], qx[hit]]
            filled[ys[members[hit]], xs[members[hit]]] = True
            found[members[hit]] = True
            count("filled_roof_px", hit.sum())
            pending = members[~hit]
        # roof nobody saw: hidden, and no roof of its own level along the lean to be filled from. It is counted,
        # and takes the colour of its own roof if asked to (the picture of what hides it otherwise)
        ys, xs = ys[~found], xs[~found]
        unseen[ys, xs] = True
        count("unfilled_roof_px", len(ys))
        if piece is not None and core is not None:
            kept = (ys >= core[0]) & (ys < core[1]) & (xs >= core[2]) & (xs < core[3])
            ys, xs = ys[kept], xs[kept]
        if piece is not None and len(ys):
            colour, how = _roof_colour(resampled, real & ~soft, piece, hpix, ys, xs)
            got = how > 0
            out[ys[got], xs[got]] = np.clip(np.rint(colour[got]), 0, 255).astype(np.uint8)
            count("flat_roof_px", got.sum())
            count("flat_roof_own_level_px", (how == 1).sum())
    return out, filled, unseen


def true_ortho(rgb: np.ndarray, grid: MosaicGrid, height: np.ndarray, origin, model: LeanModel, *,
               res: float = RES_M, strips: np.ndarray | None = None, max_shift_m: float = TRUE_MAX_SHIFT_M,
               rim_px: int = TRUE_RIM_PX, grow_px: int = TRUE_GROW_PX, block_px: int = BLOCK_PX,
               texture: bool | dict = False, kinds: np.ndarray | None = None, unseen_roof: str = "keep",
               masks: dict | None = None, info: dict | None = None, log=None):
    """The photo with every roof's picture on its roof: (out, filled).

    rgb      the photo, uint8 (grid.height, grid.width, 3), on `grid` (the
             whole area or any window). It is not changed.
    height   the photo surface on the LiDAR lattice at `origin`, cells of
             `res` meters: meters above the ground, 0 or NaN where the
             photo shows the ground (photo_surface, or a better roof
             surface)
    model    the LeanModel (fit_lean)
    strips   strip_raster(model, height, origin), to reuse one
    texture  False, True, or a dict of the texture's settings (see below)
    kinds    optional, for the texture: a raster of whole numbers on the
             LiDAR lattice like `height`, the land cover's class of every
             cell (landcover.class_grid_local at `res`)
    out      uint8 like rgb
    filled   bool (grid.height, grid.width): the pixels whose colour is
             made up from the same kind of surface beside them, because
             the photo does not show what is there
    masks    a dict that receives "unseen_roof", bool like `filled`: the
             roof pixels the photo does not show for which there was
             nothing to make a colour up from (see hidden roof, below).
             Made up or not, they do not show their own picture: count
             them with `filled` wherever made-up roof is counted.

    What happens to a pixel:
    - A roof pixel (height h > 0, or within `rim_px` pixels of one: see
      TRUE_RIM_PX) takes the photo's colour from where the photo shows it,
      h * (ke, kn) away (bilinear). Inside a roof the height is
      interpolated between cells; at its edge it stops dead, so no wall's
      picture is pulled onto the roof or the ground.
    - Visibility: each roof pixel's column, from its foot to its top, hides
      whatever the photo shows behind it. Ground behind a column is hidden;
      a roof pixel is hidden when a column at least TRUE_ROOF_STEP_M higher
      stands in front of it. Where two surface points claim one photo
      pixel, the higher owns it.
    - Hidden ground, grown by `grow_px` pixels all round and by
      TRUE_GROW_LEAN of the hiding roof's height along the lean, is filled
      from the visible ground around it, the nearest counting most (a
      pyramid of weighted means, _pyramid_fill), and ground right beside a
      roof or a hidden strip counting little (TRUE_SOURCE_RAMP). Never
      from a roof. The fill is smooth: it carries the colour of the ground
      beside it, not its texture. With `texture` (off by default) it also
      takes the texture: the grain of real ground of the same kind up to
      11 m to the side, which is what that ground has finer than 1.8 m,
      without what is painted or parked on it (_textured_fill; the
      amounts are settings, TEXTURE_SETTINGS: pass a dict to change any).
      The kind of ground is judged by tone, and with `kinds` by the land
      cover's class too: a shaded lawn takes no asphalt's grain. `filled`
      is the same either way.
    - Hidden roof (a porch behind its house), grown by TRUE_ROOF_GROW_PX
      pixels along the lean, is filled from the first visible roof of its
      own level (within TRUE_ROOF_MATCH_M) beyond it, as far as roofs go
      on in that direction: a higher or lower part is passed over, the
      roof's own edge ends the search. If there is none it is roof nobody
      saw: it is in masks["unseen_roof"], not in `filled`, and keeps what
      it fetched (the picture of what hides it: its own house's higher
      roof or wall, a second time). With unseen_roof="flat" it takes one
      colour instead: the median of the visible roof of its own piece of
      roof within 11 m that is of its level, or failing that of any level
      (TRUE_FLAT_REACH_PX, TRUE_FLAT_MIN_PX); where there is neither it
      keeps what it fetched.
    - Ground the photo shows stays exactly as it is. Trees are ground
      (see photo_surface): nothing under or beside a tree is moved.
    A roof's picture moved by more than `max_shift_m` is moved by that.

    The work is done in blocks of `block_px` pixels laid on the global
    pixel lattice, each with a margin wide enough for everything a pixel
    depends on (block_margin_px: 384 pixels, 88 m), so a window of the
    area gives the same pixels as the whole area does, except within that
    margin of the window's own edge, where the photo beyond it is missing,
    and no seam shows between blocks. Memory: the result, plus about 1 GB
    while a block is worked. Media's 11,264 px mosaic takes 40 s on a
    quiet machine and 140 s on a busy one; with `texture` about three
    times that (the search for each group's shift), 230 s on a busy one.

    `info`, a dict, is filled with pixel counts ("roof_px",
    "hidden_ground_px", "filled_ground_px", "unfilled_ground_px",
    "hidden_roof_px", "filled_roof_px", "unfilled_roof_px" (unseen roof),
    "cut_px", "outside_px", and with `texture` "textured_ground_px"),
    counted over the blocks with their margins, so each is somewhat too
    high; and with unseen_roof="flat" "flat_roof_px", the unseen roof
    pixels that were given their roof's colour, and of those
    "flat_roof_own_level_px", from roof of their own level: counted once.
    `log` is called with a line per block."""
    rgb = np.asarray(rgb)
    if rgb.shape != (grid.height, grid.width, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"the photo must be a ({grid.height}, {grid.width}, 3) uint8 array on its grid, got "
                         f"{rgb.dtype} {rgb.shape}")
    h = _clean_height(height, MAX_HEIGHT_M)
    if strips is None:
        strips = strip_raster(model, h, origin, res=res)
    if strips.shape != h.shape:
        raise ValueError(f"the strip raster is {strips.shape}, the height raster {h.shape}")
    hnan = np.where(h > 0, h, np.float32(np.nan))
    settings = texture_settings(texture)
    if kinds is not None and np.shape(kinds) != h.shape:
        raise ValueError(f"kinds is {np.shape(kinds)}, the height raster {h.shape}")
    kinds = _kind_raster(kinds, settings) if kinds is not None and settings is not None else None
    if unseen_roof not in ("keep", "flat"):
        raise ValueError(f"unseen_roof must be 'keep' or 'flat', not {unseen_roof!r}")
    pieces = _label(h > 0)[0] if unseen_roof == "flat" else None
    del h
    info = {} if info is None else info
    margin = block_margin_px(grid, max_shift_m, rim_px, grow_px, texture)
    out = np.empty_like(rgb)
    filled = np.zeros(grid.shape, bool)
    unseen = np.zeros(grid.shape, bool)
    c_first = -(grid.x0 % block_px)
    r_first = -(grid.y0 % block_px)
    blocks = [(r, c) for r in range(r_first, grid.height, block_px) for c in range(c_first, grid.width, block_px)]
    for i, (r, c) in enumerate(blocks):
        r0, r1 = max(r, 0), min(r + block_px, grid.height)
        c0, c1 = max(c, 0), min(c + block_px, grid.width)
        wr0, wr1 = max(r0 - margin, 0), min(r1 + margin, grid.height)
        wc0, wc1 = max(c0 - margin, 0), min(c1 + margin, grid.width)
        win = grid.window(wc0, wr0, wc1 - wc0, wr1 - wr0)
        o, f, u = _ortho_window(rgb[wr0:wr1, wc0:wc1], win, hnan, strips, origin, res, model, max_shift_m, rim_px,
                                grow_px, info, settings, kinds, pieces, (r0 - wr0, r1 - wr0, c0 - wc0, c1 - wc0))
        out[r0:r1, c0:c1] = o[r0 - wr0:r1 - wr0, c0 - wc0:c1 - wc0]
        filled[r0:r1, c0:c1] = f[r0 - wr0:r1 - wr0, c0 - wc0:c1 - wc0]
        unseen[r0:r1, c0:c1] = u[r0 - wr0:r1 - wr0, c0 - wc0:c1 - wc0]
        del o, f, u
        if log is not None:
            log(f"  true-ortho block {i + 1} of {len(blocks)}")
    if masks is not None:
        masks["unseen_roof"] = unseen
    return out, filled


def block_margin_px(grid: MosaicGrid, max_shift_m: float = TRUE_MAX_SHIFT_M, rim_px: int = TRUE_RIM_PX,
                    grow_px: int = TRUE_GROW_PX, texture: bool | dict = False) -> int:
    """How far, in pixels, a pixel of true_ortho's result can depend on the
    photo and the heights around it: the margin its blocks are worked
    with, and the width of the rim of a window's result that may differ
    from the whole area's (384 pixels, 88 m, with the defaults).

    A column of roof reaches `max_shift_m`, and its growth, across the
    photo. A hidden ground pixel is filled from ground up to two and a
    half top-level pyramid cells away, whose own visibility depends on
    columns a reach further. With `texture` it also takes the texture of
    ground up to the texture's reach to the side (TRUE_TEXTURE_REACH_PX,
    or the "reach_px" of a dict of settings), judged by the pyramid two
    top-level cells around that; the shift is chosen for the pixels of
    one top-level cell together, which a margin of whole cells keeps
    together. A hidden roof pixel is filled from a roof pixel up to a
    column's reach away, which fetched its colour up to the largest move
    further and is visible or not by columns a reach beyond that. The
    largest of these, in whole pyramid cells."""
    size = 1 << TRUE_PYRAMID_LEVELS
    px = min(_pixel_size_m(grid))
    shift = int(math.ceil(max_shift_m / px)) + 1
    column = shift + int(math.ceil(TRUE_GROW_LEAN * MAX_HEIGHT_M / px))
    seen = len(TRUE_SOURCE_RAMP) + grow_px + column + rim_px  # what decides whether a pixel is a source
    ground = (5 * size) // 2 + seen
    settings = texture_settings(texture)
    if settings is not None:
        # ... a pixel beside a seam goes by the shift of a group whose pixels lie up to "soften_px" further off
        ground = max(ground, int(settings["soften_px"] or 0) + size + int(settings["reach_px"])
                     + int(settings["guard_px"]) + 2 * size + seen)
    roof = (column + TRUE_ROOF_GROW_PX + 2) + shift + column + rim_px
    return -(-max(ground, roof) // size) * size


def correct_photo(rgb: np.ndarray, grid: MosaicGrid, height: np.ndarray, origin, *, model: LeanModel | None = None,
                  fit: dict | None = None, res: float = RES_M, max_shift_m: float = TRUE_MAX_SHIFT_M,
                  rim_px: int = TRUE_RIM_PX, grow_px: int = TRUE_GROW_PX, surface: np.ndarray | None = None,
                  texture: bool | dict = False, kinds: np.ndarray | None = None, unseen_roof: str = "keep",
                  masks: dict | None = None, own_min_piece_m2: float | None = None, log=None):
    """The whole step in one call, for the scene build: (out, filled,
    report).

    Measures the lean on the photo handed in (measure_roofs), fits the
    model (fit_lean, with the keyword options in `fit`, if any) unless
    `model` is given (a LeanModel kept from an earlier run:
    LeanModel.from_dict), and returns true_ortho's corrected photo and
    filled mask. `report` is JSON-able: {"model": the model as
    a dict (keep it to skip the fit next time), "roofs_measured",
    "roofs_believed", "displacement_before": roof_displacement of the
    photo as handed in, "displacement_left_by_model": the same with the
    model's lean taken off (what the correction cannot reach, measured
    without the corrected photo), "filled_share", "unseen_roof_share" (the
    share of all pixels that is roof nobody saw: masks["unseen_roof"]),
    "pixels": true_ortho's counts}.

    `texture`, `kinds`, `unseen_roof` and `masks` are true_ortho's:
    texture for the made-up ground (True, or a dict of TEXTURE_SETTINGS),
    with the land cover's classes on the LiDAR lattice to judge the kind
    of ground by; "flat" to give roof nobody saw the colour of its own
    roof; and a dict that receives the mask of that roof, "unseen_roof",
    which the made-up share of a roof must count with `filled`.

    `surface`, a raster like `height`, is what the photo is corrected
    with when that is more than what the lean is measured on: `height`
    should hold the roofs the LiDAR is sure of (their outlines are what
    the photo's edges are matched to), `surface` every cell that stands
    above the ground (plan_surface(height, ...)). The strips of the
    correction are strip_raster(model, surface, origin): build the same
    raster from the report's model for the steps that follow. The report
    then also has "surface_cells_added", the cells that are roof in
    `surface` only.

    `own_min_piece_m2` (OWN_MIN_PIECE_M2; None leaves it out) also measures
    the roofs from that size up to the MEASURE_MIN_PIECE_M2 the model is
    fitted on, and hands them to fit_lean as own_rows: with "own_margin"
    among the `fit` options they settle their own strip beside the seam.
    About 1 in 14 of such pieces prefers the wrong strip (OWN_MIN_PIECE_M2):
    look at what it turned. The report then has "roofs_measured_small". It
    does nothing when `model` is given.

    rgb, grid, height and origin as for true_ortho; nothing is read from
    disk. If too few roofs can be measured to fit a model (fit_lean raises
    ValueError: no buildings, or a photo with no lean to find), the photo
    comes back unchanged with nothing filled and report["model"] is None.
    Media: 11 to 30 s to measure, under a second to fit, 40 to 140 s to
    correct (80 to 300 s with texture), depending on what else the machine
    is doing."""
    say = log if log is not None else (lambda line: None)
    if surface is not None and np.shape(surface) != np.shape(height):
        raise ValueError(f"the surface is {np.shape(surface)}, the height raster {np.shape(height)}")
    small = None
    if own_min_piece_m2 is not None and model is None and own_min_piece_m2 < MEASURE_MIN_PIECE_M2:
        pieces = roof_pieces(height, origin, res=res, min_piece_m2=own_min_piece_m2)
        rows = measure_roofs(rgb, grid, height, origin, res=res, pieces=pieces)
        small = [r for r in rows if r["area_m2"] < MEASURE_MIN_PIECE_M2 - 1e-9]
        rows = [r for r in rows if r["area_m2"] >= MEASURE_MIN_PIECE_M2 - 1e-9]
    else:
        pieces = roof_pieces(height, origin, res=res)
        rows = measure_roofs(rgb, grid, height, origin, res=res, pieces=pieces)
    report = {"model": None, "roofs_measured": len(rows), "roofs_believed": len(believed(rows))}
    if small is not None:
        report["roofs_measured_small"] = len(small)
    say(f"  true-ortho: {len(rows)} roofs measured, {report['roofs_believed']} matched clearly")
    if model is None:
        try:
            model = fit_lean(rows, **{**(fit or {}), **({"own_rows": small} if small else {})})
        except ValueError as error:
            say(f"  true-ortho: no lean model ({error}); the photo is left as it is")
            report.update(displacement_before=roof_displacement(rows), displacement_left_by_model=None,
                          filled_share=0.0, unseen_roof_share=0.0, pixels={})
            if masks is not None:
                masks["unseen_roof"] = np.zeros(grid.shape, bool)
            return np.array(rgb, dtype=np.uint8), np.zeros(grid.shape, bool), report
    if surface is not None:
        report["surface_cells_added"] = int((_clean_height(surface) > 0).sum() - (_clean_height(height) > 0).sum())
        height = surface
    strips = strip_raster(model, height, origin, res=res)
    report["model"] = model.to_dict()
    report["displacement_before"] = roof_displacement(rows, model, strips=strips, origin=origin, res=res)
    report["displacement_left_by_model"] = roof_displacement(rows, model, residual=True, strips=strips,
                                                             origin=origin, res=res)
    say(f"  true-ortho: {model!r}")
    info = {}
    masks = {} if masks is None else masks
    out, filled = true_ortho(rgb, grid, height, origin, model, res=res, strips=strips, max_shift_m=max_shift_m,
                             rim_px=rim_px, grow_px=grow_px, texture=texture, kinds=kinds, unseen_roof=unseen_roof,
                             masks=masks, info=info, log=log)
    report["filled_share"] = round(float(filled.mean()), 5)
    report["unseen_roof_share"] = round(float(masks["unseen_roof"].mean()), 5)
    report["pixels"] = info
    return out, filled, report
